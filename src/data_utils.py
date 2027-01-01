"""
Unified data loading, physics-derived feature engineering, anti-leakage scaling,
and profile-level GPU batching for PMSM Thermal Soft-Sensing.

Strictly enforces the 3 physical red lines from PROJECT_PLAN.md:
1. Split strictly by complete profile_id (loaded from configs/splits.json).
2. All 6 temperature columns share the EXACT same constant TEMP_SCALE = 200.0.
   Non-temperature input features are scaled using training-split stats ONLY.
3. Validation/test evaluation runs full-length Open-Loop Rollout initialized only at t=0.
"""

import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch

TEMP_SCALE = 200.0
DT = 0.5

TEMP_COLS = ["ambient", "coolant", "pm", "stator_yoke", "stator_tooth", "stator_winding"]
BOUNDARY_COLS = ["ambient", "coolant"]
TARGET_COLS = ["pm", "stator_yoke", "stator_tooth", "stator_winding"]
RAW_INPUT_COLS = ["u_d", "u_q", "i_d", "i_q", "motor_speed", "torque"]
DERIVED_COLS = ["i_s", "i_s_sq", "u_s", "p_elec", "p_mech", "abs_speed"]
INPUT_FEAT_COLS = RAW_INPUT_COLS + DERIVED_COLS  # 12 non-temp physics features


@dataclass
class ProfileDataset:
    """Padded GPU-resident sequence dataset for fast TBPTT training & exact open-loop eval."""
    profile_ids: List[int]
    lengths: torch.Tensor        # (N,) int64
    u: torch.Tensor              # (T_max, N, F_u) float32 (scaled non-temp features)
    e: torch.Tensor              # (T_max, N, 2) float32 (ambient, coolant / 200.0)
    y: torch.Tensor              # (T_max, N, 4) float32 (pm, yoke, tooth, winding / 200.0)
    mask: torch.Tensor           # (T_max, N) bool
    domain_ids: torch.Tensor     # (N,) int64 (-1 if not assigned)
    raw_u: torch.Tensor          # (T_max, N, F_u) float32 (unscaled physics features for physics loss)

    def to(self, device: torch.device) -> "ProfileDataset":
        return ProfileDataset(
            profile_ids=self.profile_ids,
            lengths=self.lengths.to(device),
            u=self.u.to(device),
            e=self.e.to(device),
            y=self.y.to(device),
            mask=self.mask.to(device),
            domain_ids=self.domain_ids.to(device),
            raw_u=self.raw_u.to(device),
        )


def add_physics_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add zero-cost physics-derived electromechanical features."""
    out = df.copy()
    i_d = out["i_d"].values
    i_q = out["i_q"].values
    u_d = out["u_d"].values
    u_q = out["u_q"].values
    spd = out["motor_speed"].values
    trq = out["torque"].values

    i_s_sq = i_d ** 2 + i_q ** 2
    out["i_s"] = np.sqrt(i_s_sq)
    out["i_s_sq"] = i_s_sq
    out["u_s"] = np.sqrt(u_d ** 2 + u_q ** 2)
    out["p_elec"] = u_d * i_d + u_q * i_q
    out["p_mech"] = spd * trq * (2.0 * np.pi / 60.0)  # mechanical power [W]
    out["abs_speed"] = np.abs(spd)
    return out


def _pack_profiles(
    groups: Dict[int, pd.DataFrame],
    profile_ids: List[int],
    feat_scales: np.ndarray,
    domain_map: Optional[Dict[int, int]] = None,
) -> ProfileDataset:
    lengths_list = [len(groups[pid]) for pid in profile_ids]
    t_max = max(lengths_list)
    n_prof = len(profile_ids)
    n_feat = len(INPUT_FEAT_COLS)

    u_arr = np.zeros((t_max, n_prof, n_feat), dtype=np.float32)
    raw_u_arr = np.zeros((t_max, n_prof, n_feat), dtype=np.float32)
    e_arr = np.zeros((t_max, n_prof, len(BOUNDARY_COLS)), dtype=np.float32)
    y_arr = np.zeros((t_max, n_prof, len(TARGET_COLS)), dtype=np.float32)
    mask_arr = np.zeros((t_max, n_prof), dtype=bool)
    dom_arr = np.full((n_prof,), -1, dtype=np.int64)

    for idx, pid in enumerate(profile_ids):
        g = groups[pid]
        L = len(g)
        raw_feat = g[INPUT_FEAT_COLS].values.astype(np.float32)
        raw_u_arr[:L, idx, :] = raw_feat
        u_arr[:L, idx, :] = raw_feat / feat_scales[None, :]
        # Red Line 2: uniform TEMP_SCALE = 200.0 for ALL temperature columns
        e_arr[:L, idx, :] = g[BOUNDARY_COLS].values.astype(np.float32) / TEMP_SCALE
        y_arr[:L, idx, :] = g[TARGET_COLS].values.astype(np.float32) / TEMP_SCALE
        mask_arr[:L, idx] = True
        if domain_map is not None and pid in domain_map:
            dom_arr[idx] = domain_map[pid]

    return ProfileDataset(
        profile_ids=list(profile_ids),
        lengths=torch.tensor(lengths_list, dtype=torch.long),
        u=torch.from_numpy(u_arr),
        e=torch.from_numpy(e_arr),
        y=torch.from_numpy(y_arr),
        mask=torch.from_numpy(mask_arr),
        domain_ids=torch.from_numpy(dom_arr),
        raw_u=torch.from_numpy(raw_u_arr),
    )


def load_track_datasets(
    csv_path: str,
    splits_path: str,
    track: str = "track_a_standard",
    device: Optional[torch.device] = None,
) -> Tuple[ProfileDataset, ProfileDataset, ProfileDataset, Dict]:
    """
    Load train, val, and test ProfileDatasets for a solidified benchmark track.

    Args:
        csv_path: Path to measures_v2.csv
        splits_path: Path to configs/splits.json
        track: "track_a_standard" or "track_b_ood_extreme"
        device: Optional torch.device to move tensors onto (e.g. cuda)
    """
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)

    assert track in splits, f"Unknown track: {track}"
    track_cfg = splits[track]
    train_ids = track_cfg["train_profiles"]
    val_ids = track_cfg["val_profiles"]
    test_ids = track_cfg["test_profiles"]

    # Zero-leakage sanity check
    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)

    df = pd.read_csv(csv_path)
    df = add_physics_features(df)
    groups = {int(pid): g.reset_index(drop=True) for pid, g in df.groupby("profile_id", sort=True)}

    # Fit max-abs scaling STRICTLY on training profiles only (preserves physical zeros!)
    train_concat = pd.concat([groups[pid][INPUT_FEAT_COLS] for pid in train_ids], axis=0)
    feat_scales = np.maximum(np.abs(train_concat.values).max(axis=0), 1e-6).astype(np.float32)

    domain_map = None
    if "source_domains" in track_cfg:
        domain_map = {}
        for d_idx, d_name in enumerate(["D1", "D2", "D3"]):
            for pid in track_cfg["source_domains"][d_name]:
                domain_map[int(pid)] = d_idx

    train_ds = _pack_profiles(groups, train_ids, feat_scales, domain_map=domain_map)
    val_ds = _pack_profiles(groups, val_ids, feat_scales, domain_map=None)
    test_ds = _pack_profiles(groups, test_ids, feat_scales, domain_map=None)

    if device is not None:
        train_ds = train_ds.to(device)
        val_ds = val_ds.to(device)
        test_ds = test_ds.to(device)

    meta = {
        "track": track,
        "temp_scale": TEMP_SCALE,
        "dt": DT,
        "input_feat_cols": INPUT_FEAT_COLS,
        "boundary_cols": BOUNDARY_COLS,
        "target_cols": TARGET_COLS,
        "feat_scales": feat_scales.tolist(),
        "train_n_profiles": len(train_ids),
        "val_n_profiles": len(val_ids),
        "test_n_profiles": len(test_ids),
    }
    return train_ds, val_ds, test_ds, meta


def downsample_dataset(ds: ProfileDataset, stride: int = 4) -> ProfileDataset:
    """
    Energy-preserving anti-aliased block-average downsampling for fast ODE training.
    Averages input features/boundaries across each block of `stride` steps so integral
    heat power input is strictly conserved; targets are sampled at block midpoint/mean.
    Validation and final test MUST ALWAYS use the un-subsampled full 2 Hz dataset.
    """
    if stride <= 1:
        return ds
    t_max, n_prof, f_u = ds.u.shape
    t_new = t_max // stride
    t_use = t_new * stride

    def _pool(x: torch.Tensor) -> torch.Tensor:
        return x[:t_use].view(t_new, stride, n_prof, x.shape[-1]).mean(dim=1)

    m_new = ds.mask[:t_use].view(t_new, stride, n_prof).all(dim=1)
    len_new = m_new.sum(dim=0)
    return ProfileDataset(
        profile_ids=ds.profile_ids,
        lengths=len_new,
        u=_pool(ds.u),
        e=_pool(ds.e),
        y=_pool(ds.y),
        mask=m_new,
        domain_ids=ds.domain_ids.clone(),
        raw_u=_pool(ds.raw_u),
    )


def compute_metrics_celsius(
    preds_norm: torch.Tensor,
    targets_norm: torch.Tensor,
    mask: torch.Tensor,
    profile_ids: List[int],
) -> Dict:
    """
    Compute exact physical metrics in Celsius (℃) on masked valid timesteps.
    Returns overall summary, per-node metrics, and per-profile metrics for `pm`.
    """
    preds_c = preds_norm.detach().cpu().numpy() * TEMP_SCALE
    targs_c = targets_norm.detach().cpu().numpy() * TEMP_SCALE
    m = mask.detach().cpu().numpy()  # (T, N)

    diff = preds_c - targs_c  # (T, N, 4)

    # Per-node global metrics over all valid steps
    per_node = {}
    for j, name in enumerate(TARGET_COLS):
        d = diff[:, :, j][m]
        # Thermal jerk / smoothness difference over valid consecutive pairs
        dp_pred = np.diff(preds_c[:, :, j], axis=0)
        dp_true = np.diff(targs_c[:, :, j], axis=0)
        m_pair = m[:-1, :] & m[1:, :]
        jerk = float(np.abs(dp_pred[m_pair] - dp_true[m_pair]).mean())
        per_node[name] = {
            "mse": float(np.mean(d ** 2)),
            "rmse": float(np.sqrt(np.mean(d ** 2))),
            "mae": float(np.mean(np.abs(d))),
            "max_ae": float(np.max(np.abs(d))),
            "jerk": jerk,
        }

    # Mean across 4 nodes
    node_mean = {
        k: float(np.mean([per_node[n][k] for n in TARGET_COLS]))
        for k in ["mse", "rmse", "mae", "max_ae", "jerk"]
    }

    # Per-profile metrics for primary target `pm` (index 0)
    per_profile_pm = {}
    for i, pid in enumerate(profile_ids):
        valid = m[:, i]
        d = diff[valid, i, 0]
        per_profile_pm[int(pid)] = {
            "n_steps": int(valid.sum()),
            "mse": float(np.mean(d ** 2)),
            "rmse": float(np.sqrt(np.mean(d ** 2))),
            "mae": float(np.mean(np.abs(d))),
            "max_ae": float(np.max(np.abs(d))),
        }

    return {
        "pm": per_node["pm"],
        "node_mean": node_mean,
        "per_node": per_node,
        "per_profile_pm": per_profile_pm,
    }
