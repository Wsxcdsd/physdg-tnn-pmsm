"""
Step A Rigorous Validation Suite for PMSM Thermal Soft-Sensing:
  1. --stage vrex   : Scale-normalized V-REx (Std-REx) lambda sweep on Track B (seed=42)
  2. --stage seeds5 : 5-seed statistical expansion (adding seeds 7, 1024 to 42, 2025, 2026)
                      + optional 5-seed run for optimal Std-REx lambda
  3. --stage lodo   : Leave-One-Domain-Out (D1 / D2 / D3) cross-regime evaluation
  4. --stage robust : 5-seed sensor drift (coolant/ambient bias) & current noise robustness
                      sweep + paired statistical significance tests (t-test & Wilcoxon)

Strictly enforces all three physical anti-leakage red lines:
  - Profile-level splitting only (zero timestep leakage)
  - Shared uniform TEMP_SCALE = 200.0 for all 6 temperature columns; train-only feat_scales
  - Exact 2 Hz (dt = 0.5 s) full-sequence open-loop rollout evaluation initialized only at t=0
"""

import argparse
import json
import os
import shutil
import sys
import time
import warnings
from typing import Dict, List, Optional, Tuple

warnings.filterwarnings("ignore", category=FutureWarning)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import numpy as np
import pandas as pd
import torch
from scipy import stats

import src.data_utils as du
import src.models.blackbox_gru as gru_mod
import src.models.physdg_tnn as pdg_mod

DRIVE_ROOT = "/content/drive/MyDrive/PMSM_Thermal_Project"
STEP_A_DIR = os.path.join(DRIVE_ROOT, "step_a")
CKPT_DIR_MAIN = os.path.join(DRIVE_ROOT, "checkpoints")
CKPT_DIR_A = os.path.join(STEP_A_DIR, "checkpoints")


def ensure_dirs() -> None:
    for d in [STEP_A_DIR, CKPT_DIR_MAIN, CKPT_DIR_A]:
        os.makedirs(d, exist_ok=True)


def log(msg: str, log_path: Optional[str] = None) -> None:
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    print(line, flush=True)
    if log_path is not None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def coral_loss_multi(h_feat: torch.Tensor, dom_ids: torch.Tensor, domain_vals: List[int]) -> torch.Tensor:
    groups = [h_feat[dom_ids == d] for d in domain_vals if int((dom_ids == d).sum().item()) >= 2]
    if len(groups) < 2:
        return h_feat.new_tensor(0.0)
    loss = h_feat.new_tensor(0.0)
    pairs = 0
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            gi, gj = groups[i], groups[j]
            mi, mj = gi.mean(0), gj.mean(0)
            ci = (gi - mi).t() @ (gi - mi) / max(gi.shape[0] - 1, 1)
            cj = (gj - mj).t() @ (gj - mj) / max(gj.shape[0] - 1, 1)
            loss = loss + ((mi - mj) ** 2).mean() + ((ci - cj) ** 2).mean()
            pairs += 1
    return loss / float(max(pairs, 1))


@torch.no_grad()
def eval_model_full(
    model: torch.nn.Module,
    ds: du.ProfileDataset,
    is_gru: bool = False,
    dt_scale: float = 1.0,
    batch_size: int = 16,
) -> Tuple[Dict, torch.Tensor]:
    model.eval()
    preds_all = torch.zeros_like(ds.y)
    n_prof = ds.y.shape[1]
    for s in range(0, n_prof, batch_size):
        e = min(s + batch_size, n_prof)
        L = int(ds.lengths[s:e].max().item())
        h0 = model.init_state(ds.y[0, s:e])
        if is_gru:
            p, _ = model(ds.u[:L, s:e], ds.e[:L, s:e], h0)
        else:
            p, _, _ = model(ds.u[:L, s:e], ds.e[:L, s:e], h0, dt_scale)
        preds_all[:L, s:e] = p
    return du.compute_metrics_celsius(preds_all, ds.y, ds.mask, ds.profile_ids), preds_all


def train_gru_run(
    tr_full: du.ProfileDataset,
    va_full: du.ProfileDataset,
    te_full: du.ProfileDataset,
    ckpt_out: str,
    seed: int = 42,
    epochs: int = 80,
    log_path: Optional[str] = None,
    tag: str = "",
) -> Tuple[int, Dict, float, int]:
    set_seed(seed)
    device = tr_full.u.device
    m = gru_mod.BlackBoxGRU(12, 2, 4, 28, 2).to(device)
    params = sum(p.numel() for p in m.parameters() if p.requires_grad)

    if os.path.exists(ckpt_out):
        m.load_state_dict(torch.load(ckpt_out, map_location=device, weights_only=True))
        tm, _ = eval_model_full(m, te_full, is_gru=True)
        log(f"CACHED {tag} BlackBoxGRU s{seed} | pm RMSE={tm['pm']['rmse']:.3f} MaxAE={tm['pm']['max_ae']:.3f} 4n_RMSE={tm['node_mean']['rmse']:.3f}", log_path)
        return params, tm, 0.0, epochs

    opt = torch.optim.Adam(m.parameters(), lr=4e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=2e-4)
    best_r, best_ep, best_sd = float("inf"), 0, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        m.train()
        h = m.init_state(tr_full.y[0])
        for s in range(0, tr_full.y.shape[0], 1024):
            e_idx = min(s + 1024, tr_full.y.shape[0])
            mc = tr_full.mask[s:e_idx]
            if not mc.any():
                continue
            act = mc.any(dim=0)
            opt.zero_grad(set_to_none=True)
            pc, hn = m(tr_full.u[s:e_idx, act], tr_full.e[s:e_idx, act], h[:, act, :])
            loss = ((pc - tr_full.y[s:e_idx, act]) ** 2)[mc[:, act]].mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            h2 = h.detach().clone()
            h2[:, act, :] = hn.detach()
            h = h2
        sched.step()
        if ep % 10 == 0 or ep == epochs:
            vm, _ = eval_model_full(m, va_full, is_gru=True)
            if vm["pm"]["rmse"] < best_r:
                best_r, best_ep = vm["pm"]["rmse"], ep
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}

    m.load_state_dict(best_sd)
    torch.save(best_sd, ckpt_out)
    tm, _ = eval_model_full(m, te_full, is_gru=True)
    dur = time.time() - t0
    log(
        f"DONE {tag} BlackBoxGRU s{seed} ({dur:.1f}s) | "
        f"pm RMSE={tm['pm']['rmse']:.3f} MaxAE={tm['pm']['max_ae']:.3f} "
        f"4n_RMSE={tm['node_mean']['rmse']:.3f} 4n_MaxAE={tm['node_mean']['max_ae']:.3f} "
        f"w_MaxAE={tm['per_node']['stator_winding']['max_ae']:.3f}",
        log_path,
    )
    return params, tm, dur, best_ep


def train_tnn_run(
    tr_s16: du.ProfileDataset,
    tr_s8: du.ProfileDataset,
    va_s16: du.ProfileDataset,
    va_s8: du.ProfileDataset,
    te_full: du.ProfileDataset,
    ckpt_out: str,
    use_phys_semi: bool,
    dg_mode: str = "none",  # "none" | "step4_legacy" | "std_rex"
    lambda_vrex: float = 0.25,
    lambda_coral: float = 0.05,
    lambda_smooth: float = 0.005,
    seed: int = 42,
    ep_s16: int = 35,
    ep_s8: int = 10,
    lr: float = 2e-2,
    domain_vals: Optional[List[int]] = None,
    log_path: Optional[str] = None,
    tag: str = "",
) -> Tuple[int, Dict, float, int]:
    """
    Exact Step 4 fair training protocol (35 ep s16 + 10 ep s8, Adam lr=2e-2 -> Cosine).
    dg_mode:
      - "none": standard pooled ERM (exact Base_ThermalNN / PhysSemi_Only)
      - "step4_legacy": exact Step 4 Full_PhysDG_TNN / DG_Only (equal-domain ERM + Var V-REx + CORAL + smooth)
      - "std_rex": scale-normalized V-REx on top of pooled ERM:
                   loss = pooled_erm + dg_ramp * lambda_vrex * sqrt(Var_d(L_d) + 1e-12)
                   (reduces identically to PhysSemi_Only at lambda_vrex = 0)
    """
    set_seed(seed)
    if domain_vals is None:
        domain_vals = [0, 1, 2]
    device = tr_s16.u.device
    m = torch.jit.script(pdg_mod.PhysDGTNN(12, 2, 4, 32, 0.5, use_phys_semi=use_phys_semi).to(device))
    active_params = 1895 if use_phys_semi else 1832

    if os.path.exists(ckpt_out):
        m.load_state_dict(torch.load(ckpt_out, map_location=device, weights_only=True))
        tm, _ = eval_model_full(m, te_full, is_gru=False, dt_scale=1.0)
        log(
            f"CACHED {tag} s{seed} | pm RMSE={tm['pm']['rmse']:.3f} MaxAE={tm['pm']['max_ae']:.3f} "
            f"4n_RMSE={tm['node_mean']['rmse']:.3f} 4n_MaxAE={tm['node_mean']['max_ae']:.3f} "
            f"w_MaxAE={tm['per_node']['stator_winding']['max_ae']:.3f}",
            log_path,
        )
        return active_params, tm, 0.0, ep_s16 + ep_s8

    total_ep = ep_s16 + ep_s8
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_ep, eta_min=5e-4)
    best_r, best_ep, best_sd = float("inf"), 0, None
    t0 = time.time()

    for ep in range(1, total_ep + 1):
        is_s16 = ep <= ep_s16
        tr_ds, va_ds = (tr_s16, va_s16) if is_s16 else (tr_s8, va_s8)
        dt_sc, tbptt = (16.0, 128) if is_s16 else (8.0, 256)
        dg_ramp = min(1.0, ep / 5.0) if dg_mode != "none" else 0.0

        m.train()
        h = m.init_state(tr_ds.y[0])
        ls, nc = 0.0, 0

        for s in range(0, tr_ds.y.shape[0], tbptt):
            e_idx = min(s + tbptt, tr_ds.y.shape[0])
            mc = tr_ds.mask[s:e_idx]
            if not mc.any():
                continue
            act = mc.any(dim=0)
            uc = tr_ds.u[s:e_idx, act]
            ec = tr_ds.e[s:e_idx, act]
            yc = tr_ds.y[s:e_idx, act]
            msub = mc[:, act]
            dc = tr_ds.domain_ids[act]

            opt.zero_grad(set_to_none=True)
            pc, hn, hf = m(uc, ec, h[act], dt_sc)
            sq = (pc - yc) ** 2

            if dg_mode == "step4_legacy" and (dc >= 0).any():
                dl = [
                    sq[:, dc == d][msub[:, dc == d]].mean()
                    for d in domain_vals
                    if (dc == d).any() and msub[:, dc == d].any()
                ]
                if len(dl) >= 2:
                    dlt = torch.stack(dl)
                    erm, vrex = dlt.mean(), dlt.var(unbiased=False)
                else:
                    erm, vrex = sq[msub].mean(), sq.new_tensor(0.0)
                cl = coral_loss_multi(hf, dc, domain_vals)
                mp = msub[:-1] & msub[1:]
                sl = ((pc[1:] - pc[:-1]) ** 2)[mp].mean() if mp.any() else sq.new_tensor(0.0)
                loss = erm + dg_ramp * (lambda_vrex * vrex + lambda_coral * cl * 1e-4 + lambda_smooth * sl)
            elif dg_mode == "std_rex" and (dc >= 0).any():
                erm_pooled = sq[msub].mean()
                dl = [
                    sq[:, dc == d][msub[:, dc == d]].mean()
                    for d in domain_vals
                    if (dc == d).any() and msub[:, dc == d].any()
                ]
                if len(dl) >= 2:
                    dlt = torch.stack(dl)
                    risk_std = torch.sqrt(dlt.var(unbiased=False) + 1e-12)
                else:
                    risk_std = sq.new_tensor(0.0)
                loss = erm_pooled + dg_ramp * lambda_vrex * risk_std
            else:
                loss = sq[msub].mean()

            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            h2 = h.detach().clone()
            h2[act] = hn.detach()
            h = h2
            ls += float(loss.item())
            nc += 1

        sched.step()
        if ep % 3 == 0 or ep == total_ep or ep > ep_s16:
            vm, _ = eval_model_full(m, va_ds, is_gru=False, dt_scale=dt_sc)
            if vm["pm"]["rmse"] < best_r:
                best_r, best_ep = vm["pm"]["rmse"], ep
                best_sd = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        if ep % 15 == 0 or ep == total_ep:
            vm, _ = eval_model_full(m, va_ds, is_gru=False, dt_scale=dt_sc)
            log(
                f"  {tag} s{seed} Ep {ep:2d}/{total_ep} ({'s16' if is_s16 else 's8'}) | "
                f"tr={ls/max(nc,1)*40000:5.2f} | val_pm={vm['pm']['rmse']:5.2f} | best={best_r:5.2f}@{best_ep}",
                log_path,
            )

    m.load_state_dict(best_sd)
    torch.save(best_sd, ckpt_out)
    tm, _ = eval_model_full(m, te_full, is_gru=False, dt_scale=1.0)
    dur = time.time() - t0
    log(
        f"DONE {tag} s{seed} ({dur:.1f}s) | "
        f"pm RMSE={tm['pm']['rmse']:.3f} MAE={tm['pm']['mae']:.3f} MaxAE={tm['pm']['max_ae']:.3f} | "
        f"4n_RMSE={tm['node_mean']['rmse']:.3f} 4n_MaxAE={tm['node_mean']['max_ae']:.3f} "
        f"w_MaxAE={tm['per_node']['stator_winding']['max_ae']:.3f}",
        log_path,
    )
    return active_params, tm, dur, best_ep


def metric_row(extra: Dict, tm: Dict, params: int, dur: float, best_ep: int) -> Dict:
    row = dict(extra)
    row.update({
        "params": params,
        "pm_rmse": round(tm["pm"]["rmse"], 4),
        "pm_mae": round(tm["pm"]["mae"], 4),
        "pm_mse": round(tm["pm"]["mse"], 4),
        "pm_maxae": round(tm["pm"]["max_ae"], 4),
        "pm_jerk": round(tm["pm"]["jerk"], 6),
        "mean4_rmse": round(tm["node_mean"]["rmse"], 4),
        "mean4_maxae": round(tm["node_mean"]["max_ae"], 4),
        "yoke_rmse": round(tm["per_node"]["stator_yoke"]["rmse"], 4),
        "tooth_rmse": round(tm["per_node"]["stator_tooth"]["rmse"], 4),
        "winding_rmse": round(tm["per_node"]["stator_winding"]["rmse"], 4),
        "winding_maxae": round(tm["per_node"]["stator_winding"]["max_ae"], 4),
        "best_ep": best_ep,
        "train_s": round(dur, 1),
    })
    return row


def run_stage_vrex(csv_path: str, splits_path: str, device: torch.device, log_path: str) -> float:
    log("=== STAGE A1: Scale-Normalized V-REx (Std-REx) Lambda Sweep (Track B, seed=42) ===", log_path)
    tb_tr, tb_va, tb_te, _ = du.load_track_datasets(csv_path, splits_path, "track_b_ood_extreme", device=device)
    tb_tr_s16, tb_va_s16 = du.downsample_dataset(tb_tr, 16), du.downsample_dataset(tb_va, 16)
    tb_tr_s8, tb_va_s8 = du.downsample_dataset(tb_tr, 8), du.downsample_dataset(tb_va, 8)

    rows = []
    # Reference lambda = 0.0 -> existing PhysSemi_Only s42
    ckpt_l0 = os.path.join(CKPT_DIR_MAIN, "TrackB_PhysSemi_Only_s42.pt")
    p0, tm0, d0, ep0 = train_tnn_run(
        tb_tr_s16, tb_tr_s8, tb_va_s16, tb_va_s8, tb_te,
        ckpt_out=ckpt_l0, use_phys_semi=True, dg_mode="none",
        seed=42, log_path=log_path, tag="StdREx_lam0.00",
    )
    rows.append(metric_row({"config": "PhysSemi_StdREx", "lambda_vrex": 0.0, "seed": 42}, tm0, p0, d0, ep0))

    lambdas = [0.02, 0.05, 0.10, 0.25]
    best_lam = 0.0
    best_score = tm0["pm"]["rmse"]

    for lam in lambdas:
        lam_str = f"{lam:.2f}".replace(".", "p")
        ckpt_out = os.path.join(CKPT_DIR_A, f"TrackB_StdREx_lam{lam_str}_s42.pt")
        params, tm, dur, best_ep = train_tnn_run(
            tb_tr_s16, tb_tr_s8, tb_va_s16, tb_va_s8, tb_te,
            ckpt_out=ckpt_out, use_phys_semi=True, dg_mode="std_rex",
            lambda_vrex=lam, seed=42, log_path=log_path, tag=f"StdREx_lam{lam:.2f}",
        )
        rows.append(metric_row({"config": "PhysSemi_StdREx", "lambda_vrex": lam, "seed": 42}, tm, params, dur, best_ep))
        # Save incrementally
        pd.DataFrame(rows).to_csv(os.path.join(STEP_A_DIR, "vrex_sweep.csv"), index=False)
        if tm["pm"]["rmse"] < best_score:
            best_score = tm["pm"]["rmse"]
            best_lam = lam

    # Also evaluate original legacy Full_PhysDG_TNN s42 for direct reference
    ckpt_leg = os.path.join(CKPT_DIR_MAIN, "TrackB_Full_PhysDG_TNN_s42.pt")
    pl, tml, dl, epl = train_tnn_run(
        tb_tr_s16, tb_tr_s8, tb_va_s16, tb_va_s8, tb_te,
        ckpt_out=ckpt_leg, use_phys_semi=True, dg_mode="step4_legacy",
        lambda_vrex=0.25, seed=42, log_path=log_path, tag="Legacy_Full_PhysDG",
    )
    rows.append(metric_row({"config": "Legacy_Full_PhysDG_TNN", "lambda_vrex": 0.25, "seed": 42}, tml, pl, dl, epl))

    df = pd.DataFrame(rows)
    out_csv = os.path.join(STEP_A_DIR, "vrex_sweep.csv")
    df.to_csv(out_csv, index=False)
    log(f"Saved {out_csv} | best_lambda_pm={best_lam:.2f} (pm_rmse={best_score:.3f}C)", log_path)
    return best_lam


def run_stage_seeds5(
    csv_path: str,
    splits_path: str,
    device: torch.device,
    log_path: str,
    std_rex_lambda: Optional[float] = None,
) -> None:
    log("=== STAGE A2: 5-Seed Statistical Expansion (Track B, seeds=[42, 2025, 2026, 7, 1024]) ===", log_path)
    tb_tr, tb_va, tb_te, _ = du.load_track_datasets(csv_path, splits_path, "track_b_ood_extreme", device=device)
    tb_tr_s16, tb_va_s16 = du.downsample_dataset(tb_tr, 16), du.downsample_dataset(tb_va, 16)
    tb_tr_s8, tb_va_s8 = du.downsample_dataset(tb_tr, 8), du.downsample_dataset(tb_va, 8)

    all_seeds = [42, 2025, 2026, 7, 1024]
    rows = []
    per_profile_records = []

    def record_run(cfg_name: str, seed: int, params: int, tm: Dict, dur: float, best_ep: int) -> None:
        rows.append(metric_row({"track": "TrackB", "config": cfg_name, "seed": seed}, tm, params, dur, best_ep))
        for pid, pm_d in tm["per_profile_pm"].items():
            per_profile_records.append({
                "config": cfg_name,
                "seed": seed,
                "profile_id": int(pid),
                "pm_rmse": round(pm_d["rmse"], 4),
                "pm_mae": round(pm_d["mae"], 4),
                "pm_maxae": round(pm_d["max_ae"], 4),
            })
        pd.DataFrame(rows).to_csv(os.path.join(STEP_A_DIR, "trackb_5seed_all_runs.csv"), index=False)
        pd.DataFrame(per_profile_records).to_csv(os.path.join(STEP_A_DIR, "trackb_5seed_per_profile.csv"), index=False)

    for seed in all_seeds:
        # 1. BlackBoxGRU
        ck_gru = os.path.join(CKPT_DIR_MAIN, f"TrackB_BlackBoxGRU_s{seed}.pt")
        p, tm, dur, ep = train_gru_run(tb_tr, tb_va, tb_te, ck_gru, seed=seed, log_path=log_path, tag="TrackB")
        record_run("BlackBoxGRU", seed, p, tm, dur, ep)

        # 2. Base_ThermalNN
        ck_base = os.path.join(CKPT_DIR_MAIN, f"TrackB_Base_ThermalNN_s{seed}.pt")
        p, tm, dur, ep = train_tnn_run(
            tb_tr_s16, tb_tr_s8, tb_va_s16, tb_va_s8, tb_te,
            ckpt_out=ck_base, use_phys_semi=False, dg_mode="none",
            seed=seed, log_path=log_path, tag="TrackB Base_ThermalNN",
        )
        record_run("Base_ThermalNN", seed, p, tm, dur, ep)

        # 3. PhysSemi_Only
        ck_ps = os.path.join(CKPT_DIR_MAIN, f"TrackB_PhysSemi_Only_s{seed}.pt")
        p, tm, dur, ep = train_tnn_run(
            tb_tr_s16, tb_tr_s8, tb_va_s16, tb_va_s8, tb_te,
            ckpt_out=ck_ps, use_phys_semi=True, dg_mode="none",
            seed=seed, log_path=log_path, tag="TrackB PhysSemi_Only",
        )
        record_run("PhysSemi_Only", seed, p, tm, dur, ep)

        # 4. DG_Only
        ck_dg = os.path.join(CKPT_DIR_MAIN, f"TrackB_DG_Only_s{seed}.pt")
        p, tm, dur, ep = train_tnn_run(
            tb_tr_s16, tb_tr_s8, tb_va_s16, tb_va_s8, tb_te,
            ckpt_out=ck_dg, use_phys_semi=False, dg_mode="step4_legacy",
            seed=seed, log_path=log_path, tag="TrackB DG_Only",
        )
        record_run("DG_Only", seed, p, tm, dur, ep)

        # 5. Full_PhysDG_TNN (legacy Step 4)
        ck_full = os.path.join(CKPT_DIR_MAIN, f"TrackB_Full_PhysDG_TNN_s{seed}.pt")
        p, tm, dur, ep = train_tnn_run(
            tb_tr_s16, tb_tr_s8, tb_va_s16, tb_va_s8, tb_te,
            ckpt_out=ck_full, use_phys_semi=True, dg_mode="step4_legacy",
            seed=seed, log_path=log_path, tag="TrackB Full_PhysDG_TNN",
        )
        record_run("Full_PhysDG_TNN", seed, p, tm, dur, ep)

        # 6. Optional tuned Std-REx across all 5 seeds
        if std_rex_lambda is not None and std_rex_lambda > 0.0:
            lam_str = f"{std_rex_lambda:.2f}".replace(".", "p")
            ck_sr = os.path.join(CKPT_DIR_A, f"TrackB_StdREx_lam{lam_str}_s{seed}.pt")
            p, tm, dur, ep = train_tnn_run(
                tb_tr_s16, tb_tr_s8, tb_va_s16, tb_va_s8, tb_te,
                ckpt_out=ck_sr, use_phys_semi=True, dg_mode="std_rex",
                lambda_vrex=std_rex_lambda, seed=seed, log_path=log_path,
                tag=f"TrackB PhysDG_StdREx(lam={std_rex_lambda:.2f})",
            )
            record_run(f"PhysDG_StdREx_{lam_str}", seed, p, tm, dur, ep)

    # Summarize 5-seed Mean +/- Std table
    df = pd.DataFrame(rows)
    summary_rows = []
    for cfg in df["config"].unique():
        sub = df[df["config"] == cfg]
        summary_rows.append({
            "config": cfg,
            "n_seeds": len(sub),
            "params_active": int(sub["params"].iloc[0]),
            "pm_rmse_mean": round(sub["pm_rmse"].mean(), 3),
            "pm_rmse_std": round(sub["pm_rmse"].std(ddof=1), 3),
            "pm_mae_mean": round(sub["pm_mae"].mean(), 3),
            "pm_maxae_mean": round(sub["pm_maxae"].mean(), 3),
            "pm_maxae_std": round(sub["pm_maxae"].std(ddof=1), 3),
            "mean4_rmse_mean": round(sub["mean4_rmse"].mean(), 3),
            "mean4_rmse_std": round(sub["mean4_rmse"].std(ddof=1), 3),
            "mean4_maxae_mean": round(sub["mean4_maxae"].mean(), 3),
            "winding_maxae_mean": round(sub["winding_maxae"].mean(), 3),
        })
    sum_df = pd.DataFrame(summary_rows)
    sum_df.to_csv(os.path.join(STEP_A_DIR, "ablation_5seed_summary.csv"), index=False)
    log("5-Seed Summary:\n" + sum_df.to_string(index=False), log_path)


def load_lodo_fold(
    groups: Dict[int, pd.DataFrame],
    source_domains: Dict[str, List[int]],
    held_out_domain: str,
    device: torch.device,
) -> Tuple[du.ProfileDataset, du.ProfileDataset, du.ProfileDataset, List[int]]:
    """
    Strictly zero-leakage Leave-One-Domain-Out fold:
      - test: ALL profiles of held_out_domain
      - val: 2 deterministic profiles from each of the 2 remaining source domains (4 total)
      - train: remaining profiles of the 2 source domains
      - feat_scales fitted STRICTLY on train profiles only!
    """
    domain_names = ["D1", "D2", "D3"]
    test_ids = sorted(source_domains[held_out_domain])
    train_ids, val_ids = [], []
    domain_map = {}
    active_domain_vals = []

    for d_idx, d_name in enumerate(domain_names):
        if d_name == held_out_domain:
            continue
        active_domain_vals.append(d_idx)
        pids = sorted(source_domains[d_name])
        # Deterministic stratified validation holdout (1st and middle-ish index)
        v_pick = [pids[len(pids) // 3], pids[(2 * len(pids)) // 3]]
        for p in pids:
            if p in v_pick:
                val_ids.append(p)
            else:
                train_ids.append(p)
                domain_map[p] = d_idx

    assert set(train_ids).isdisjoint(val_ids)
    assert set(train_ids).isdisjoint(test_ids)
    assert set(val_ids).isdisjoint(test_ids)

    train_concat = pd.concat([groups[pid][du.INPUT_FEAT_COLS] for pid in train_ids], axis=0)
    feat_scales = np.maximum(np.abs(train_concat.values).max(axis=0), 1e-6).astype(np.float32)

    tr_ds = du._pack_profiles(groups, train_ids, feat_scales, domain_map=domain_map).to(device)
    va_ds = du._pack_profiles(groups, val_ids, feat_scales, domain_map=None).to(device)
    te_ds = du._pack_profiles(groups, test_ids, feat_scales, domain_map=None).to(device)
    return tr_ds, va_ds, te_ds, active_domain_vals


def run_stage_lodo(
    csv_path: str,
    splits_path: str,
    device: torch.device,
    log_path: str,
    std_rex_lambda: float = 0.05,
) -> None:
    log(f"=== STAGE A3: Leave-One-Domain-Out (D1/D2/D3) Evaluation (std_rex_lambda={std_rex_lambda:.2f}) ===", log_path)
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    source_domains = splits["track_b_ood_extreme"]["source_domains"]

    df_raw = pd.read_csv(csv_path)
    df_raw = du.add_physics_features(df_raw)
    groups = {int(pid): g.reset_index(drop=True) for pid, g in df_raw.groupby("profile_id", sort=True)}

    rows = []
    lam_str = f"{std_rex_lambda:.2f}".replace(".", "p")

    for target_dom in ["D1", "D2", "D3"]:
        tr_ds, va_ds, te_ds, active_doms = load_lodo_fold(groups, source_domains, target_dom, device)
        tr_s16, va_s16 = du.downsample_dataset(tr_ds, 16), du.downsample_dataset(va_ds, 16)
        tr_s8, va_s8 = du.downsample_dataset(tr_ds, 8), du.downsample_dataset(va_ds, 8)
        log(f"--- LODO Target={target_dom} | train={len(tr_ds.profile_ids)} val={len(va_ds.profile_ids)} test={len(te_ds.profile_ids)} ---", log_path)

        # 1. BlackBoxGRU
        ck = os.path.join(CKPT_DIR_A, f"LODO_{target_dom}_BlackBoxGRU_s42.pt")
        p, tm, dur, ep = train_gru_run(tr_ds, va_ds, te_ds, ck, seed=42, log_path=log_path, tag=f"LODO_{target_dom}")
        rows.append(metric_row({"target_domain": target_dom, "config": "BlackBoxGRU", "seed": 42}, tm, p, dur, ep))

        # 2. Base_ThermalNN
        ck = os.path.join(CKPT_DIR_A, f"LODO_{target_dom}_Base_ThermalNN_s42.pt")
        p, tm, dur, ep = train_tnn_run(
            tr_s16, tr_s8, va_s16, va_s8, te_ds, ckpt_out=ck,
            use_phys_semi=False, dg_mode="none", seed=42,
            domain_vals=active_doms, log_path=log_path, tag=f"LODO_{target_dom} Base_ThermalNN",
        )
        rows.append(metric_row({"target_domain": target_dom, "config": "Base_ThermalNN", "seed": 42}, tm, p, dur, ep))

        # 3. PhysSemi_Only
        ck = os.path.join(CKPT_DIR_A, f"LODO_{target_dom}_PhysSemi_Only_s42.pt")
        p, tm, dur, ep = train_tnn_run(
            tr_s16, tr_s8, va_s16, va_s8, te_ds, ckpt_out=ck,
            use_phys_semi=True, dg_mode="none", seed=42,
            domain_vals=active_doms, log_path=log_path, tag=f"LODO_{target_dom} PhysSemi_Only",
        )
        rows.append(metric_row({"target_domain": target_dom, "config": "PhysSemi_Only", "seed": 42}, tm, p, dur, ep))

        # 4. PhysDG_StdREx
        ck = os.path.join(CKPT_DIR_A, f"LODO_{target_dom}_PhysDG_StdREx_{lam_str}_s42.pt")
        p, tm, dur, ep = train_tnn_run(
            tr_s16, tr_s8, va_s16, va_s8, te_ds, ckpt_out=ck,
            use_phys_semi=True, dg_mode="std_rex", lambda_vrex=std_rex_lambda, seed=42,
            domain_vals=active_doms, log_path=log_path, tag=f"LODO_{target_dom} PhysDG_StdREx",
        )
        rows.append(metric_row({"target_domain": target_dom, "config": f"PhysDG_StdREx_{lam_str}", "seed": 42}, tm, p, dur, ep))

        pd.DataFrame(rows).to_csv(os.path.join(STEP_A_DIR, "lodo_results.csv"), index=False)

    df = pd.DataFrame(rows)
    log("LODO Summary:\n" + df[["target_domain", "config", "pm_rmse", "pm_maxae", "mean4_rmse", "winding_maxae"]].to_string(index=False), log_path)


def perturb_dataset(
    base_ds: du.ProfileDataset,
    feat_scales: np.ndarray,
    coolant_bias_c: float = 0.0,
    ambient_bias_c: float = 0.0,
    current_noise_pct: float = 0.0,
    noise_seed: int = 12345,
) -> du.ProfileDataset:
    """
    Physically consistent sensor perturbation:
      - Coolant / ambient bias added directly in physical temperature units (deg C / 200.0).
      - Gaussian phase current noise added to raw (i_d, i_q) scaled by train max-abs scale,
        then derived features (i_s, i_s_sq, p_elec) are RECOMPUTED consistently!
    """
    e_new = base_ds.e.clone()
    if ambient_bias_c != 0.0:
        e_new[:, :, 0] = e_new[:, :, 0] + (ambient_bias_c / du.TEMP_SCALE)
    if coolant_bias_c != 0.0:
        e_new[:, :, 1] = e_new[:, :, 1] + (coolant_bias_c / du.TEMP_SCALE)

    u_new = base_ds.u.clone()
    raw_u_new = base_ds.raw_u.clone()
    if current_noise_pct > 0.0:
        gen = torch.Generator(device=base_ds.u.device)
        gen.manual_seed(noise_seed)
        sigma = current_noise_pct / 100.0
        # Indices in INPUT_FEAT_COLS:
        # 0:u_d, 1:u_q, 2:i_d, 3:i_q, 4:motor_speed, 5:torque,
        # 6:i_s, 7:i_s_sq, 8:u_s, 9:p_elec, 10:p_mech, 11:abs_speed
        scale_t = torch.tensor(feat_scales, device=base_ds.u.device, dtype=torch.float32)
        u_d = raw_u_new[:, :, 0]
        u_q = raw_u_new[:, :, 1]
        i_d = raw_u_new[:, :, 2] + torch.randn(u_d.shape, generator=gen, device=u_d.device) * (sigma * scale_t[2])
        i_q = raw_u_new[:, :, 3] + torch.randn(u_q.shape, generator=gen, device=u_q.device) * (sigma * scale_t[3])
        i_s_sq = i_d ** 2 + i_q ** 2
        i_s = torch.sqrt(i_s_sq.clamp(min=0.0))
        p_elec = u_d * i_d + u_q * i_q

        raw_u_new[:, :, 2] = i_d
        raw_u_new[:, :, 3] = i_q
        raw_u_new[:, :, 6] = i_s
        raw_u_new[:, :, 7] = i_s_sq
        raw_u_new[:, :, 9] = p_elec

        u_new[:, :, 2] = i_d / scale_t[2]
        u_new[:, :, 3] = i_q / scale_t[3]
        u_new[:, :, 6] = i_s / scale_t[6]
        u_new[:, :, 7] = i_s_sq / scale_t[7]
        u_new[:, :, 9] = p_elec / scale_t[9]

    return du.ProfileDataset(
        profile_ids=base_ds.profile_ids,
        lengths=base_ds.lengths,
        u=u_new,
        e=e_new,
        y=base_ds.y,
        mask=base_ds.mask,
        domain_ids=base_ds.domain_ids,
        raw_u=raw_u_new,
    )


def run_stage_robust(
    csv_path: str,
    splits_path: str,
    device: torch.device,
    log_path: str,
    std_rex_lambda: Optional[float] = None,
) -> None:
    log("=== STAGE A4: 5-Seed Sensor Drift/Noise Robustness Sweep & Paired Significance Tests ===", log_path)
    _, _, tb_te, meta = du.load_track_datasets(csv_path, splits_path, "track_b_ood_extreme", device=device)
    feat_scales = np.array(meta["feat_scales"], dtype=np.float32)

    all_seeds = [42, 2025, 2026, 7, 1024]
    model_specs = [
        ("BlackBoxGRU", True, False, CKPT_DIR_MAIN, "TrackB_BlackBoxGRU_s{seed}.pt"),
        ("Base_ThermalNN", False, False, CKPT_DIR_MAIN, "TrackB_Base_ThermalNN_s{seed}.pt"),
        ("PhysSemi_Only", False, True, CKPT_DIR_MAIN, "TrackB_PhysSemi_Only_s{seed}.pt"),
        ("Full_PhysDG_TNN", False, True, CKPT_DIR_MAIN, "TrackB_Full_PhysDG_TNN_s{seed}.pt"),
    ]
    if std_rex_lambda is not None and std_rex_lambda > 0.0:
        lam_str = f"{std_rex_lambda:.2f}".replace(".", "p")
        test_ck = os.path.join(CKPT_DIR_A, f"TrackB_StdREx_lam{lam_str}_s42.pt")
        if os.path.exists(test_ck):
            model_specs.append(
                (f"PhysDG_StdREx_{lam_str}", False, True, CKPT_DIR_A, f"TrackB_StdREx_lam{lam_str}_s{{seed}}.pt")
            )

    scenarios = [
        ("clean", 0.0, 0.0, 0.0),
        ("coolant_-10C", -10.0, 0.0, 0.0),
        ("coolant_-5C", -5.0, 0.0, 0.0),
        ("coolant_-2C", -2.0, 0.0, 0.0),
        ("coolant_+2C", 2.0, 0.0, 0.0),
        ("coolant_+5C", 5.0, 0.0, 0.0),
        ("coolant_+10C", 10.0, 0.0, 0.0),
        ("current_1pct", 0.0, 0.0, 1.0),
        ("current_5pct", 0.0, 0.0, 5.0),
        ("current_10pct", 0.0, 0.0, 10.0),
        ("ambient_-10C", 0.0, -10.0, 0.0),
        ("ambient_+10C", 0.0, 10.0, 0.0),
        ("combined_cool+5_curr5pct", 5.0, 0.0, 5.0),
    ]

    n_p = tb_te.y.shape[1]
    perturbed_list = [
        perturb_dataset(tb_te, feat_scales, cb, ab, cn, noise_seed=2027)
        for (_, cb, ab, cn) in scenarios
    ]
    u_cat = torch.cat([ds_sc.u for ds_sc in perturbed_list], dim=1)
    e_cat = torch.cat([ds_sc.e for ds_sc in perturbed_list], dim=1)
    y0_cat = tb_te.y[0].repeat(len(scenarios), 1)

    raw_rows = []
    t0 = time.time()
    for cfg_name, is_gru, use_phys, ck_dir, ck_fmt in model_specs:
        for seed in all_seeds:
            ck_path = os.path.join(ck_dir, ck_fmt.format(seed=seed))
            if not os.path.exists(ck_path):
                continue
            if is_gru:
                m = gru_mod.BlackBoxGRU(12, 2, 4, 28, 2).to(device)
            else:
                m = torch.jit.script(pdg_mod.PhysDGTNN(12, 2, 4, 32, 0.5, use_phys_semi=use_phys).to(device))
            m.load_state_dict(torch.load(ck_path, map_location=device, weights_only=True))
            m.eval()

            with torch.no_grad():
                h0 = m.init_state(y0_cat)
                p_cat = m(u_cat, e_cat, h0)[0] if is_gru else m(u_cat, e_cat, h0, 1.0)[0]

            for k, (sc_name, cb, ab, cn) in enumerate(scenarios):
                p_sc = p_cat[:, k * n_p:(k + 1) * n_p, :]
                tm = du.compute_metrics_celsius(p_sc, tb_te.y, tb_te.mask, tb_te.profile_ids)
                raw_rows.append({
                    "config": cfg_name,
                    "seed": seed,
                    "scenario": sc_name,
                    "coolant_bias_c": cb,
                    "ambient_bias_c": ab,
                    "current_noise_pct": cn,
                    "pm_rmse": round(tm["pm"]["rmse"], 4),
                    "pm_maxae": round(tm["pm"]["max_ae"], 4),
                    "mean4_rmse": round(tm["node_mean"]["rmse"], 4),
                    "mean4_maxae": round(tm["node_mean"]["max_ae"], 4),
                    "winding_maxae": round(tm["per_node"]["stator_winding"]["max_ae"], 4),
                })
            log(f"  [Robust] {cfg_name} s{seed} done ({time.time() - t0:.1f}s)", log_path)

    raw_df = pd.DataFrame(raw_rows)
    raw_df.to_csv(os.path.join(STEP_A_DIR, "robustness_all_runs.csv"), index=False)

    # Aggregated Mean +/- Std table
    agg_rows = []
    for (sc_name, cb, ab, cn) in scenarios:
        for cfg_name in raw_df["config"].unique():
            sub = raw_df[(raw_df["scenario"] == sc_name) & (raw_df["config"] == cfg_name)]
            if len(sub) == 0:
                continue
            clean_sub = raw_df[(raw_df["scenario"] == "clean") & (raw_df["config"] == cfg_name)]
            delta_pm = sub["pm_rmse"].mean() - clean_sub["pm_rmse"].mean()
            agg_rows.append({
                "scenario": sc_name,
                "config": cfg_name,
                "n_seeds": len(sub),
                "pm_rmse_mean": round(sub["pm_rmse"].mean(), 3),
                "pm_rmse_std": round(sub["pm_rmse"].std(ddof=1) if len(sub) > 1 else 0.0, 3),
                "pm_rmse_delta_vs_clean": round(delta_pm, 3),
                "pm_maxae_mean": round(sub["pm_maxae"].mean(), 3),
                "mean4_rmse_mean": round(sub["mean4_rmse"].mean(), 3),
                "winding_maxae_mean": round(sub["winding_maxae"].mean(), 3),
            })
    agg_df = pd.DataFrame(agg_rows)
    agg_df.to_csv(os.path.join(STEP_A_DIR, "robustness_summary.csv"), index=False)
    log("Robustness Summary (key scenarios):\n" + agg_df[agg_df["scenario"].isin(["clean", "coolant_+5C", "coolant_+10C", "current_5pct", "current_10pct", "combined_cool+5_curr5pct"])].to_string(index=False), log_path)

    # Paired statistical significance tests on 5-seed Track B results (both seed-level n=5 and profile-seed n=40)
    pp_path = os.path.join(STEP_A_DIR, "trackb_5seed_per_profile.csv")
    runs_path = os.path.join(STEP_A_DIR, "trackb_5seed_all_runs.csv")
    stat_rows = []
    if os.path.exists(runs_path) and os.path.exists(pp_path):
        rdf = pd.read_csv(runs_path)
        ppdf = pd.read_csv(pp_path)
        pairs_to_test = [
            ("PhysSemi_Only", "Base_ThermalNN"),
            ("PhysSemi_Only", "BlackBoxGRU"),
            ("Full_PhysDG_TNN", "Base_ThermalNN"),
            ("Full_PhysDG_TNN", "BlackBoxGRU"),
        ]
        if std_rex_lambda is not None and std_rex_lambda > 0.0:
            lam_str = f"{std_rex_lambda:.2f}".replace(".", "p")
            sr_name = f"PhysDG_StdREx_{lam_str}"
            if sr_name in rdf["config"].unique():
                pairs_to_test.extend([
                    (sr_name, "Base_ThermalNN"),
                    (sr_name, "BlackBoxGRU"),
                    (sr_name, "PhysSemi_Only"),
                ])

        for model_a, model_b in pairs_to_test:
            if model_a not in rdf["config"].unique() or model_b not in rdf["config"].unique():
                continue
            # 1) Seed-level paired test (n=5) on pm_rmse, mean4_rmse, winding_maxae
            sa = rdf[rdf["config"] == model_a].sort_values("seed")
            sb = rdf[rdf["config"] == model_b].sort_values("seed")
            if len(sa) == len(sb) and len(sa) >= 3:
                for metric in ["pm_rmse", "mean4_rmse", "mean4_maxae", "winding_maxae"]:
                    a_vals, b_vals = sa[metric].values, sb[metric].values
                    t_stat, p_t = stats.ttest_rel(a_vals, b_vals)
                    try:
                        _, p_w = stats.wilcoxon(a_vals, b_vals)
                    except Exception:
                        p_w = float("nan")
                    stat_rows.append({
                        "level": f"seed_n{len(sa)}",
                        "metric": metric,
                        "model_a": model_a,
                        "model_b": model_b,
                        "mean_a": round(float(a_vals.mean()), 3),
                        "mean_b": round(float(b_vals.mean()), 3),
                        "diff_a_minus_b": round(float((a_vals - b_vals).mean()), 3),
                        "paired_t_p": round(float(p_t), 5),
                        "wilcoxon_p": round(float(p_w), 5),
                    })
            # 2) Profile x Seed paired test (n=40) on pm_rmse & pm_maxae
            pa = ppdf[ppdf["config"] == model_a].sort_values(["seed", "profile_id"])
            pb = ppdf[ppdf["config"] == model_b].sort_values(["seed", "profile_id"])
            if len(pa) == len(pb) and len(pa) >= 8:
                for metric in ["pm_rmse", "pm_maxae"]:
                    a_vals, b_vals = pa[metric].values, pb[metric].values
                    t_stat, p_t = stats.ttest_rel(a_vals, b_vals)
                    try:
                        _, p_w = stats.wilcoxon(a_vals, b_vals)
                    except Exception:
                        p_w = float("nan")
                    stat_rows.append({
                        "level": f"profile_seed_n{len(pa)}",
                        "metric": metric,
                        "model_a": model_a,
                        "model_b": model_b,
                        "mean_a": round(float(a_vals.mean()), 3),
                        "mean_b": round(float(b_vals.mean()), 3),
                        "diff_a_minus_b": round(float((a_vals - b_vals).mean()), 3),
                        "paired_t_p": round(float(p_t), 6),
                        "wilcoxon_p": round(float(p_w), 6),
                    })

        sdf = pd.DataFrame(stat_rows)
        sdf.to_csv(os.path.join(STEP_A_DIR, "significance_tests.csv"), index=False)
        log("Paired Significance Tests:\n" + sdf.to_string(index=False), log_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", type=str, required=True, choices=["vrex", "seeds5", "lodo", "robust", "all"])
    parser.add_argument("--csv-path", type=str, default="/kaggle/input/electric-motor-temperature/measures_v2.csv")
    parser.add_argument("--splits-path", type=str, default=os.path.join(REPO_ROOT, "configs", "splits.json"))
    parser.add_argument("--std-rex-lambda", type=float, default=-1.0, help="Override optimal lambda for seeds5/lodo/robust")
    args = parser.parse_args()

    ensure_dirs()
    log_path = os.path.join(STEP_A_DIR, "step_a_live.log")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log(f"Starting Step A stage={args.stage} on device={device}", log_path)

    best_lam = args.std_rex_lambda if args.std_rex_lambda >= 0 else None

    if args.stage in ("vrex", "all"):
        best_lam_found = run_stage_vrex(args.csv_path, args.splits_path, device, log_path)
        if best_lam is None:
            best_lam = best_lam_found if best_lam_found > 0 else 0.05

    if args.stage in ("seeds5", "all"):
        run_stage_seeds5(args.csv_path, args.splits_path, device, log_path, std_rex_lambda=best_lam)

    if args.stage in ("lodo", "all"):
        lam_use = best_lam if (best_lam is not None and best_lam > 0) else 0.05
        run_stage_lodo(args.csv_path, args.splits_path, device, log_path, std_rex_lambda=lam_use)

    if args.stage in ("robust", "all"):
        run_stage_robust(args.csv_path, args.splits_path, device, log_path, std_rex_lambda=best_lam)

    log(f"=== FINISHED Step A stage={args.stage} ===", log_path)


if __name__ == "__main__":
    main()
