"""
Heterogeneous-Plant Cross-Verification for Closed-Loop Active Thermal Derating.

Addresses the "inverse crime" critique (homogeneous observer/plant coupling) by
evaluating the EXACT SAME 2.17 KB INT8-W8A16 (Q12 + FP32 state) PhysSemi-TNN
observer controlling THREE structurally distinct closed-loop thermal plants on
extreme OOD profiles P24 (125 min heat soak) and P27 (295 min endurance):

  1. Homogeneous Plant       : FP32 PhysSemi-TNN (1,895 params, isolates quantization)
  2. Cross-Regime Plant      : FP32 Full_PhysDG_TNN (independently trained w/ DG reg.)
  3. Heterogeneous Architecture: BlackBox-GRU (8,964 params, 2-layer recurrent RNN,
                               completely different model family!)

Outputs:
  - control/heterogeneous_derating_metrics.csv
  - control/fig9_heterogeneous_plant_derating.png (300 DPI)
"""

import io
import json
import os
import sys

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from control.thermal_derating_sim import (
    TEMP_SCALE,
    _quant_row_i8,
    _step_model,
    scale_current_command,
)
from src.models.blackbox_gru import BlackBoxGRU
from src.models.physdg_tnn import PhysDGTNN

CTRL_DIR = os.path.join(ROOT, "control")


def extract_phys_buffers(ckpt_path: str) -> dict:
    """Extract numpy step weights directly from a PhysDGTNN checkpoint."""
    m = PhysDGTNN(12, 2, 4, 32, 0.5, use_phys_semi=True).eval()
    m.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
    with torch.no_grad():
        g_w1 = m.g_fc1.weight.detach().numpy()
        g_b1 = m.g_fc1.bias.detach().numpy()
        g_w2 = m.g_fc2.weight.detach().numpy()
        g_b2 = m.g_fc2.bias.detach().numpy()
        p_w1 = m.p_fc1.weight.detach().numpy()
        p_b1 = m.p_fc1.bias.detach().numpy()
        p_w2 = m.p_fc2.weight.detach().numpy()
        p_b2 = (m.p_fc2.bias - 2.0).detach().numpy()
        w = {
            "g_w1": g_w1, "g_b1": g_b1, "g_w2": g_w2, "g_b2": g_b2,
            "p_w1": p_w1, "p_b1": p_b1, "p_w2": p_w2, "p_b2": p_b2,
            "g_scale": torch.exp(m.log_g_scale.clamp(-4.0, 2.0)).numpy(),
            "p_scale": torch.exp(m.log_p_scale.clamp(-4.0, 2.0)).numpy(),
            "dt_inv_cap": (0.5 * torch.exp(m.log_inv_cap.clamp(-12.0, -1.0))).numpy(),
            "k_phys": torch.nn.functional.softplus(m.raw_k_phys).numpy(),
            "alpha_cu": (1.5 * torch.sigmoid(m.raw_alpha_cu)).numpy(),
            "g_bias": m.g_bias.detach().numpy(),
            "g_spd": torch.nn.functional.softplus(m.raw_g_spd).numpy(),
            "res_p_scale": torch.nn.functional.softplus(m.raw_res_p_scale).numpy(),
            "res_g_scale": torch.nn.functional.softplus(m.raw_res_g_scale).numpy(),
            "edge_i": m.edge_i.numpy(),
            "edge_j": m.edge_j.numpy(),
            "inc_matrix": m.inc_matrix.numpy(),
            "abs_inc_matrix": m.abs_inc_matrix.numpy(),
        }
        w["_gw1_f32"], w["_gw2_f32"] = g_w1.T, g_w2.T
        w["_pw1_f32"], w["_pw2_f32"] = p_w1.T, p_w2.T
        w["_gw1_i8"], w["_gw2_i8"] = _quant_row_i8(g_w1).T, _quant_row_i8(g_w2).T
        w["_pw1_i8"], w["_pw2_i8"] = _quant_row_i8(p_w1).T, _quant_row_i8(p_w2).T
    return w


class GRUPlantStepper:
    """Single-step numpy-fast wrapper around trained 2-layer BlackBoxGRU (8,964 params)."""

    def __init__(self, ckpt_path: str, feat_scales: np.ndarray):
        self.model = BlackBoxGRU(12, 2, 4, hidden_size=28, num_layers=2).eval()
        self.model.load_state_dict(torch.load(ckpt_path, map_location="cpu", weights_only=True))
        self.feat_scales = feat_scales.astype(np.float32)
        self.h = None

    def reset(self, x0_c: np.ndarray) -> None:
        with torch.no_grad():
            x0_t = torch.from_numpy((x0_c / TEMP_SCALE).astype(np.float32)).unsqueeze(0)
            self.h = self.model.init_state(x0_t)

    def step(self, raw_u_t: np.ndarray, e_c_t: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            u_n = torch.from_numpy((raw_u_t / self.feat_scales).astype(np.float32)).view(1, 1, -1)
            e_n = torch.from_numpy((e_c_t / TEMP_SCALE).astype(np.float32)).view(1, 1, -1)
            y_n, self.h = self.model(u_n, e_n, self.h)
            return (y_n[0, 0].numpy() * TEMP_SCALE).astype(np.float32)


def simulate_heterogeneous(
    plant_kind: str,
    plant_obj,
    w_obs: dict,
    feat_scales: np.ndarray,
    raw_u_seq: np.ndarray,
    e_c_seq: np.ndarray,
    x0_c: np.ndarray,
    mode: str = "active",
    t_start: float = 88.0,
    t_limit: float = 98.0,
    s_min: float = 0.30,
    fixed_cap: float = 0.75,
    safety_limit: float = 100.0,
) -> dict:
    T = raw_u_seq.shape[0]
    x_obs = x0_c.astype(np.float32).copy()
    if plant_kind == "gru":
        plant_obj.reset(x0_c)
    else:
        x_plant = x0_c.astype(np.float32).copy()

    pm_plant = np.empty(T, dtype=np.float32)
    pm_obs = np.empty(T, dtype=np.float32)
    derate_s = np.empty(T, dtype=np.float32)
    trq_cmd_abs = np.abs(raw_u_seq[:, 5])
    trq_act_abs = np.empty(T, dtype=np.float32)

    s_filt = 1.0
    for t in range(T):
        if mode == "none":
            s_target = 1.0
        elif mode == "static":
            s_target = fixed_cap
        elif mode == "active":
            t_hat = float(x_obs[0])
            if t_hat <= t_start:
                s_target = 1.0
            elif t_hat >= t_limit:
                s_target = s_min
            else:
                s_target = 1.0 - (1.0 - s_min) * (t_hat - t_start) / (t_limit - t_start)
        else:
            raise ValueError(mode)

        s_filt = 0.80 * s_filt + 0.20 * s_target
        u_app = scale_current_command(raw_u_seq[t], s_filt)

        if plant_kind == "gru":
            x_p = plant_obj.step(u_app, e_c_seq[t])
        else:
            x_plant = _step_model(plant_obj, feat_scales, u_app, e_c_seq[t], x_plant, int8_q12=False)
            x_p = x_plant

        # Observer is ALWAYS the exact same 2.17 KB INT8-W8A16 Q12 + FP32-state PhysSemi-TNN
        x_obs = _step_model(w_obs, feat_scales, u_app, e_c_seq[t], x_obs, int8_q12=True)

        pm_plant[t] = x_p[0]
        pm_obs[t] = x_obs[0]
        derate_s[t] = s_filt
        trq_act_abs[t] = abs(u_app[5])

    return {
        "pm_plant": pm_plant,
        "pm_obs": pm_obs,
        "derate_s": derate_s,
        "peak_pm": float(pm_plant.max()),
        "time_over_min": float(np.sum(pm_plant > safety_limit) * 0.5 / 60.0),
        "trq_retention_pct": float(np.sum(trq_act_abs) / max(np.sum(trq_cmd_abs), 1e-6) * 100.0),
        "obs_vs_plant_rmse": float(np.sqrt(np.mean((pm_obs - pm_plant) ** 2))),
    }


def main() -> None:
    meta_path = os.path.join(ROOT, "deploy", "benchmark_meta.json")
    ts_path = os.path.join(ROOT, "deploy", "models", "physsemi_step_fp32.pt")
    gt_path = os.path.join(ROOT, "deploy", "_work", "trackb_test_gt.npz")
    gru_ckpt = os.path.join(ROOT, "deploy", "_work", "TrackB_BlackBoxGRU_s42.pt")
    dg_ckpt = os.path.join(ROOT, "deploy", "_work", "TrackB_Full_PhysDG_TNN_s42.pt")

    with open(meta_path, "r", encoding="utf-8") as f:
        feat_scales = np.array(json.load(f)["feat_scales"], dtype=np.float32)

    with open(ts_path, "rb") as f:
        step_model = torch.jit.load(io.BytesIO(f.read()), map_location="cpu").eval()
    w_obs = {k: v.detach().cpu().numpy() for k, v in step_model.named_buffers()}
    w_obs["_gw1_f32"], w_obs["_gw2_f32"] = w_obs["g_w1"].T, w_obs["g_w2"].T
    w_obs["_pw1_f32"], w_obs["_pw2_f32"] = w_obs["p_w1"].T, w_obs["p_w2"].T
    w_obs["_gw1_i8"], w_obs["_gw2_i8"] = _quant_row_i8(w_obs["g_w1"]).T, _quant_row_i8(w_obs["g_w2"]).T
    w_obs["_pw1_i8"], w_obs["_pw2_i8"] = _quant_row_i8(w_obs["p_w1"]).T, _quant_row_i8(w_obs["p_w2"]).T

    w_dg_plant = extract_phys_buffers(dg_ckpt)
    gru_plant = GRUPlantStepper(gru_ckpt, feat_scales)

    plants = [
        ("Homogeneous_FP32_PhysSemi", "tnn", w_obs),
        ("CrossParam_FP32_FullPhysDG", "tnn", w_dg_plant),
        ("Heterogeneous_BlackBoxGRU", "gru", gru_plant),
    ]

    gt = np.load(gt_path)
    pids = [int(p) for p in gt["profile_ids"]]

    rows = []
    traces = {}
    for target_pid in [24, 27]:
        idx = pids.index(target_pid)
        v = gt["mask"][:, idx]
        raw_u = gt["raw_u"][v, idx]
        e_c = gt["e_c"][v, idx]
        x0_c = gt["y_c"][0, idx]
        traces[target_pid] = {}

        for plant_name, p_kind, p_obj in plants:
            traces[target_pid][plant_name] = {}
            for mode, strat in [
                ("none", "No Protection"),
                ("static", "Static 75% Cap"),
                ("active", "Active INT8 Derating"),
            ]:
                res = simulate_heterogeneous(
                    p_kind, p_obj, w_obs, feat_scales, raw_u, e_c, x0_c, mode=mode
                )
                traces[target_pid][plant_name][mode] = res
                rows.append({
                    "profile_id": target_pid,
                    "plant_model": plant_name,
                    "strategy": strat,
                    "peak_pm_c": round(res["peak_pm"], 2),
                    "time_over_100c_min": round(res["time_over_min"], 2),
                    "torque_retention_pct": round(res["trq_retention_pct"], 2),
                    "obs_vs_plant_rmse_c": round(res["obs_vs_plant_rmse"], 3),
                })

    df = pd.DataFrame(rows)
    out_csv = os.path.join(CTRL_DIR, "heterogeneous_derating_metrics.csv")
    df.to_csv(out_csv, index=False)
    print("=== HETEROGENEOUS-PLANT CLOSED-LOOP CROSS-VERIFICATION ===")
    print(df.to_string(index=False))

    # Plot crisp 3-panel 300 DPI cross-plant verification figure
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.5,
        "axes.titlesize": 10.5, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.28, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))

    t24 = np.arange(len(traces[24]["Heterogeneous_BlackBoxGRU"]["none"]["pm_plant"])) * 0.5 / 60.0
    t27 = np.arange(len(traces[27]["Heterogeneous_BlackBoxGRU"]["none"]["pm_plant"])) * 0.5 / 60.0

    # Panel (a): P24 controlled on Heterogeneous BlackBox-GRU Plant!
    ax = axes[0]
    g24 = traces[24]["Heterogeneous_BlackBoxGRU"]
    ax.axhline(100.0, color="#DC2626", ls="-.", lw=1.2, label="Red Line (100 °C)")
    ax.axhspan(100.0, 122.0, color="#EF4444", alpha=0.09)
    ax.plot(t24, g24["none"]["pm_plant"], color="#6B7280", lw=1.5, ls="--",
            label=f"No Prot. ({g24['none']['peak_pm']:.1f}°C, >100°C: {g24['none']['time_over_min']:.1f}m)")
    ax.plot(t24, g24["static"]["pm_plant"], color="#0284C7", lw=1.4, ls=":",
            label=f"Static 75% ({g24['static']['peak_pm']:.1f}°C, 75.0%)")
    ax.plot(t24, g24["active"]["pm_plant"], color="#1b9e77", lw=1.9,
            label=f"INT8 Obs -> GRU Plant ({g24['active']['peak_pm']:.1f}°C, {g24['active']['trq_retention_pct']:.1f}%)")
    ax.plot(t24, g24["active"]["pm_obs"], color="#DC2626", lw=1.1, ls="--", alpha=0.75,
            label=f"INT8 Observer Est. (RMSE={g24['active']['obs_vs_plant_rmse']:.2f}°C)")
    ax.set_title("(a) Heterogeneous GRU Plant — P24 Heat Soak")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Plant Rotor Temp $T_{pm}$ (°C)")
    ax.set_ylim(20, 122)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (b): P27 controlled on Heterogeneous BlackBox-GRU Plant!
    ax = axes[1]
    g27 = traces[27]["Heterogeneous_BlackBoxGRU"]
    ax.axhline(100.0, color="#DC2626", ls="-.", lw=1.2, label="Red Line (100 °C)")
    ax.axhspan(100.0, 122.0, color="#EF4444", alpha=0.09)
    ax.plot(t27, g27["none"]["pm_plant"], color="#6B7280", lw=1.5, ls="--",
            label=f"No Prot. ({g27['none']['peak_pm']:.1f}°C, >100°C: {g27['none']['time_over_min']:.1f}m)")
    ax.plot(t27, g27["static"]["pm_plant"], color="#0284C7", lw=1.4, ls=":",
            label=f"Static 75% ({g27['static']['peak_pm']:.1f}°C, 75.0%)")
    ax.plot(t27, g27["active"]["pm_plant"], color="#1b9e77", lw=1.9,
            label=f"INT8 Obs -> GRU Plant ({g27['active']['peak_pm']:.1f}°C, {g27['active']['trq_retention_pct']:.1f}%)")
    ax.plot(t27, g27["active"]["pm_obs"], color="#DC2626", lw=1.1, ls="--", alpha=0.75,
            label=f"INT8 Observer Est. (RMSE={g27['active']['obs_vs_plant_rmse']:.2f}°C)")
    ax.set_title("(b) Heterogeneous GRU Plant — P27 Endurance")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Plant Rotor Temp $T_{pm}$ (°C)")
    ax.set_ylim(20, 122)
    ax.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=7.4)

    # Panel (c): Cross-Plant Peak Temp Safety Summary across ALL 3 Plants (P24 & P27)
    ax = axes[2]
    p_labels = ["Homog.\nPhysSemi", "Cross-Param\nFullPhysDG", "Heterog.\nGRU (8.96k)"]
    p_keys = ["Homogeneous_FP32_PhysSemi", "CrossParam_FP32_FullPhysDG", "Heterogeneous_BlackBoxGRU"]
    x = np.arange(len(p_keys))
    w = 0.24
    ax.axhline(100.0, color="#DC2626", ls="-.", lw=1.2, label="100 °C Limit")
    for ki, (mode, col, nm) in enumerate([
        ("none", "#6B7280", "No Protection (P24)"),
        ("static", "#0284C7", "Static 75% (P24)"),
        ("active", "#1b9e77", "Active INT8 (P24)"),
    ]):
        vals = [traces[24][pk][mode]["peak_pm"] for pk in p_keys]
        bars = ax.bar(x + (ki - 1) * w, vals, w, color=col, edgecolor="black", linewidth=0.5, label=nm)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.0, f"{v:.1f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold" if mode == "active" else "normal")
    ax.set_xticks(x)
    ax.set_xticklabels(p_labels)
    ax.set_ylim(60, 125)
    ax.set_ylabel("Peak Plant Rotor Temp on P24 (°C)")
    ax.set_title("(c) Cross-Plant Peak Safety Consistency")
    ax.legend(loc="upper right", frameon=True, framealpha=0.92, fontsize=7.5)

    plt.tight_layout(pad=1.2)
    out_fig = os.path.join(CTRL_DIR, "fig9_heterogeneous_plant_derating.png")
    fig.savefig(out_fig)
    plt.close(fig)
    print("Saved figure:", out_fig)


if __name__ == "__main__":
    main()
