"""
Closed-Loop Active Thermal Derating Control Simulation for PMSM Drives.

Connects the quantized MCU-grade soft-sensor (`INT8-W8A16 Q12 + FP32 state`,
2.17 KB Flash, 1,900 MACs/step) directly into a real-time torque/current derating
control loop on extreme unseen load profiles (P24 & P27, native 2 Hz, dt = 0.5 s):

  1. No Protection        : open-loop command (100% current demand)
  2. Static Fixed Cap     : blind constant 75% current limit (over-conservative)
  3. Active Soft-Sensor   : INT8 PhysSemi-TNN drives linear thermal derating
                            only when predicted rotor pm approaches T_start..T_limit

Outputs:
  - control/derating_metrics.csv
  - control/fig6_thermal_derating_loop.png (300 DPI)
"""

import io
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CTRL_DIR = os.path.join(ROOT, "control")
os.makedirs(CTRL_DIR, exist_ok=True)
TEMP_SCALE = 200.0


def _softplus(z):
    return np.where(z > 20.0, z, np.log1p(np.exp(np.clip(z, -40.0, 20.0))))


def _quant_row_i8(W):
    mx = np.maximum(np.max(np.abs(W), axis=-1, keepdims=True), 1e-8)
    s = mx / 127.0
    return (np.clip(np.round(W / s), -127, 127).astype(np.float32) * s).astype(np.float32)


def _step_model(w, feat_scales, raw_u_t, e_c_t, x_prev_c, int8_q12=False):
    """Exact single-step thermal update (plant=FP32, observer=INT8-W8A16 Q12 + FP32 state)."""
    if int8_q12:
        g_w1, g_w2 = w["_gw1_i8"], w["_gw2_i8"]
        p_w1, p_w2 = w["_pw1_i8"], w["_pw2_i8"]
        qa = lambda z: np.clip(np.round(z * 4096.0), -32767, 32767).astype(np.float32) / 4096.0
    else:
        g_w1, g_w2 = w["_gw1_f32"], w["_gw2_f32"]
        p_w1, p_w2 = w["_pw1_f32"], w["_pw2_f32"]
        qa = lambda z: z

    u_n = qa((raw_u_t / feat_scales).astype(np.float32))
    e_n = qa((e_c_t / TEMP_SCALE).astype(np.float32))
    x_n = (x_prev_c / TEMP_SCALE).astype(np.float32)
    feat = np.concatenate([u_n, e_n, x_n], axis=-1)

    g_h = qa(np.tanh(qa(feat @ g_w1 + w["g_b1"])))
    p_h = qa(np.tanh(qa(feat @ p_w1 + w["p_b1"])))

    i_s_sq_n = max(float(u_n[7]), 0.0)
    u_s_n = max(float(u_n[8]), 0.0)
    abs_spd = max(float(u_n[11]), 0.0)

    g_res = w["res_g_scale"] * np.tanh(qa(g_h @ g_w2 + w["g_b2"]))
    g_vals = _softplus(w["g_bias"] + abs_spd * w["g_spd"] + g_res) * w["g_scale"]

    t_w_corr = float(np.clip(1.0 + float(w["alpha_cu"]) * (float(x_n[3]) - 0.125), 0.5, 2.5))
    p_cu = (i_s_sq_n * t_w_corr) * w["k_phys"][0]
    p_noncu = (
        (abs_spd * u_s_n) * w["k_phys"][1]
        + (abs_spd * abs_spd) * w["k_phys"][2]
        + (abs_spd * i_s_sq_n) * w["k_phys"][3]
    )
    p_res = w["res_p_scale"] * _softplus(qa(p_h @ p_w2 + w["p_b2"]))
    p_vals = (p_cu + p_noncu + p_res) * w["p_scale"]

    temps = np.concatenate([x_n, e_n])
    dT = temps[w["edge_j"]] - temps[w["edge_i"]]
    flux = (g_vals * dT) @ w["inc_matrix"]
    diag_g = g_vals @ w["abs_inc_matrix"]
    # Keep 4-element ODE state accumulator in FP32 (16 B RAM)
    x_next = x_n + (w["dt_inv_cap"] * (p_vals + flux)) / (1.0 + w["dt_inv_cap"] * diag_g)
    return x_next * TEMP_SCALE


def scale_current_command(raw_u_cmd, s):
    """Apply physically consistent current derating factor s in [s_min, 1.0]."""
    u = raw_u_cmd.copy()
    u[2] *= s           # i_d
    u[3] *= s           # i_q
    u[5] *= s           # torque ~ s * tau_cmd
    u[6] *= s           # i_s
    u[7] *= (s * s)     # i_s_sq (copper loss scales quadratically!)
    u[9] = u[0] * u[2] + u[1] * u[3]  # p_elec
    u[10] = u[4] * u[5] * (2.0 * np.pi / 60.0)  # p_mech
    return u


def simulate_profile(w, feat_scales, raw_u_seq, e_c_seq, x0_c, mode="active",
                     t_start=88.0, t_limit=98.0, s_min=0.30, fixed_cap=0.75,
                     safety_limit=100.0):
    T = raw_u_seq.shape[0]
    x_plant = x0_c.astype(np.float32).copy()
    x_obs = x0_c.astype(np.float32).copy()

    pm_plant = np.empty(T, dtype=np.float32)
    pm_obs = np.empty(T, dtype=np.float32)
    derate_s = np.empty(T, dtype=np.float32)
    trq_cmd_abs = np.abs(raw_u_seq[:, 5])
    trq_act_abs = np.empty(T, dtype=np.float32)
    is_act = np.empty(T, dtype=np.float32)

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

        # Gentle 1st-order slew smoothing (realistic inverter torque ramp filter, tau ~ 2.5 s)
        s_filt = 0.80 * s_filt + 0.20 * s_target
        u_app = scale_current_command(raw_u_seq[t], s_filt)

        # Step thermal plant (FP32) and MCU soft-sensor observer (INT8-W8A16 Q12 + FP32 state)
        x_plant = _step_model(w, feat_scales, u_app, e_c_seq[t], x_plant, int8_q12=False)
        x_obs = _step_model(w, feat_scales, u_app, e_c_seq[t], x_obs, int8_q12=True)

        pm_plant[t] = x_plant[0]
        pm_obs[t] = x_obs[0]
        derate_s[t] = s_filt
        trq_act_abs[t] = abs(u_app[5])
        is_act[t] = u_app[6]

    trq_retention = float(np.sum(trq_act_abs) / max(np.sum(trq_cmd_abs), 1e-6) * 100.0)
    time_over_min = float(np.sum(pm_plant > safety_limit) * 0.5 / 60.0)
    obs_rmse = float(np.sqrt(np.mean((pm_obs - pm_plant) ** 2)))
    return {
        "pm_plant": pm_plant, "pm_obs": pm_obs, "derate_s": derate_s, "is_act": is_act,
        "peak_pm": float(pm_plant.max()),
        "time_over_min": time_over_min,
        "trq_retention_pct": trq_retention,
        "obs_vs_plant_rmse": obs_rmse,
    }


def main():
    meta_path = os.path.join(ROOT, "deploy", "benchmark_meta.json")
    ts_path = os.path.join(ROOT, "deploy", "models", "physsemi_step_fp32.pt")
    gt_path = os.path.join(ROOT, "deploy", "_work", "trackb_test_gt.npz")

    with open(meta_path, "r", encoding="utf-8") as f:
        feat_scales = np.array(json.load(f)["feat_scales"], dtype=np.float32)
    with open(ts_path, "rb") as f:
        step_model = torch.jit.load(io.BytesIO(f.read()), map_location="cpu").eval()
    w = {k: v.detach().cpu().numpy() for k, v in step_model.named_buffers()}
    w["_gw1_f32"], w["_gw2_f32"] = w["g_w1"].T, w["g_w2"].T
    w["_pw1_f32"], w["_pw2_f32"] = w["p_w1"].T, w["p_w2"].T
    w["_gw1_i8"], w["_gw2_i8"] = _quant_row_i8(w["g_w1"]).T, _quant_row_i8(w["g_w2"]).T
    w["_pw1_i8"], w["_pw2_i8"] = _quant_row_i8(w["p_w1"]).T, _quant_row_i8(w["p_w2"]).T

    gt = np.load(gt_path)
    pids = [int(p) for p in gt["profile_ids"]]

    rows = []
    sims = {}
    for target_pid in [24, 27]:
        idx = pids.index(target_pid)
        v = gt["mask"][:, idx]
        raw_u = gt["raw_u"][v, idx]
        e_c = gt["e_c"][v, idx]
        x0_c = gt["y_c"][0, idx]
        sims[target_pid] = {}
        for mode, label in [
            ("none", "No Protection (100% cmd)"),
            ("static", "Static Fixed Cap (75%)"),
            ("active", "Active Derating (INT8 Soft-Sensor)"),
        ]:
            res = simulate_profile(
                w, feat_scales, raw_u, e_c, x0_c, mode=mode,
                t_start=88.0, t_limit=98.0, s_min=0.30, fixed_cap=0.75, safety_limit=100.0
            )
            sims[target_pid][mode] = res
            rows.append({
                "profile_id": target_pid,
                "strategy": label,
                "peak_pm_c": round(res["peak_pm"], 2),
                "time_over_100c_min": round(res["time_over_min"], 2),
                "torque_retention_pct": round(res["trq_retention_pct"], 2),
                "int8_obs_rmse_c": round(res["obs_vs_plant_rmse"], 4),
            })

    df = pd.DataFrame(rows)
    csv_path = os.path.join(CTRL_DIR, "derating_metrics.csv")
    df.to_csv(csv_path, index=False)
    print("=== CLOSED-LOOP ACTIVE THERMAL DERATING RESULTS ===")
    print(df.to_string(index=False))

    # Plot 3-panel publication-grade 300 DPI closed-loop figure (P24 detailed + P24/P27 summary bars)
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.28, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    fig = plt.figure(figsize=(12.4, 7.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], width_ratios=[1.45, 1.0])
    ax_temp = fig.add_subplot(gs[0, :])
    ax_ctrl = fig.add_subplot(gs[1, 0])
    ax_bar = fig.add_subplot(gs[1, 1])

    s24 = sims[24]
    t_min = np.arange(len(s24["none"]["pm_plant"])) * 0.5 / 60.0

    ax_temp.axhline(100.0, color="#DC2626", ls="-.", lw=1.2, label="Demagnetization Red Line (100 °C)")
    ax_temp.axhspan(100.0, 118.0, color="#EF4444", alpha=0.09)
    ax_temp.plot(t_min, s24["none"]["pm_plant"], color="#6B7280", lw=1.5, ls="--",
                 label=f"No Protection [Peak={s24['none']['peak_pm']:.1f}°C, >100°C: {s24['none']['time_over_min']:.1f} min]")
    ax_temp.plot(t_min, s24["static"]["pm_plant"], color="#0284C7", lw=1.45, ls=":",
                 label=f"Static 75% Cap [Peak={s24['static']['peak_pm']:.1f}°C, Trq={s24['static']['trq_retention_pct']:.1f}%]")
    ax_temp.plot(t_min, s24["active"]["pm_plant"], color="#DC2626", lw=1.75,
                 label=f"Active Derating w/ INT8 Soft-Sensor [Peak={s24['active']['peak_pm']:.1f}°C, Trq={s24['active']['trq_retention_pct']:.1f}%]")
    ax_temp.set_title("Closed-Loop Active Thermal Derating on Extreme Heat-Soak Profile P24 (5,495 rpm)")
    ax_temp.set_ylabel("Rotor Magnet Temp $T_{pm}$ (°C)")
    ax_temp.set_xlabel("Time (min)")
    ax_temp.set_ylim(20, 118)
    ax_temp.legend(loc="lower right", frameon=True, framealpha=0.92, fontsize=8.4)

    # Bottom-left: Derating factor & active stator current on P24
    ax_ctrl.plot(t_min, s24["active"]["derate_s"] * 100.0, color="#DC2626", lw=1.6, label="Active Derating Factor $s(t)$")
    ax_ctrl.axhline(75.0, color="#0284C7", ls=":", lw=1.3, label="Static Fixed Cap (75%)")
    ax_ctrl.set_ylabel("Current Command Scale (%)", color="#DC2626")
    ax_ctrl.set_xlabel("Time (min)")
    ax_ctrl.set_ylim(20, 108)
    ax_ctrl.set_title("Active Current Throttle Command (P24)")
    ax_c2 = ax_ctrl.twinx()
    ax_c2.plot(t_min, s24["active"]["is_act"], color="#059669", lw=0.85, alpha=0.65, label="Actual $I_s(t)$")
    ax_c2.set_ylabel("Actual Current $I_s$ (A)", color="#059669")
    ax_c2.spines["top"].set_visible(False)
    ax_ctrl.legend(loc="lower left", frameon=True, fontsize=8.0)

    # Bottom-right: Torque retention vs peak temp summary (P24 & P27)
    x = np.arange(2)
    w_bar = 0.25
    for ki, (mode, col, nm) in enumerate([
        ("none", "#6B7280", "No Protection"),
        ("static", "#0284C7", "Static 75% Cap"),
        ("active", "#DC2626", "Active INT8 Derating"),
    ]):
        vals = [sims[24][mode]["trq_retention_pct"], sims[27][mode]["trq_retention_pct"]]
        bars = ax_bar.bar(x + (ki - 1) * w_bar, vals, width=w_bar, color=col, edgecolor="white", label=nm)
        for b, val in zip(bars, vals):
            ax_bar.text(b.get_x() + b.get_width() / 2, val + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels(["P24\n(125 min)", "P27\n(295 min)"])
    ax_bar.set_ylim(0, 118)
    ax_bar.set_ylabel("Average Torque Throughput (%)")
    ax_bar.set_title("Torque Retention vs. Safe Thermal Limit")
    ax_bar.legend(loc="lower right", frameon=True, fontsize=7.7)

    fig.tight_layout()
    fig_path = os.path.join(CTRL_DIR, "fig6_thermal_derating_loop.png")
    fig.savefig(fig_path)
    plt.close(fig)
    print("Saved figure:", fig_path)


if __name__ == "__main__":
    main()
