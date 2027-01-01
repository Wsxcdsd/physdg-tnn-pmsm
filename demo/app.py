"""
Interactive PMSM Thermal Digital-Twin Dashboard (Gradio).
Works out-of-the-box on Google Colab (with --share), local PC, and HuggingFace Spaces.
Pure CPU inference using the pre-folded PhysSemi-TNN model (1,895 params).
"""

import argparse
import io
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
TEMP_SCALE = 200.0
TARGET_NAMES = ["Rotor PM (pm)", "Stator Yoke", "Stator Tooth", "Stator Winding"]
NODE_COLORS = ["#DC2626", "#0284C7", "#D97706", "#059669"]

PROFILE_LABELS = {
    23: "P23 — Sustained High-Current (183.9 A, 3491 rpm, max 96.8°C)",
    24: "P24 — Hottest Extreme Heat-Soak (175.1 A, 5495 rpm, max 113.6°C)",
    26: "P26 — Peak RMS Current (188.7 A, 3497 rpm, max 95.5°C)",
    27: "P27 — Long Endurance Run (295 min, 164.4 A, max 109.3°C)",
    29: "P29 — Heavy Load Run (181.1 A, 2875 rpm, max 98.1°C)",
    31: "P31 — High-Speed Endurance (165.4 A, 5054 rpm, max 102.1°C)",
    51: "P51 — Most Violent Transient (87 rpm/s, coolant 61°C, max 84.6°C)",
    55: "P55 — High-Transient Warm Coolant (71 rpm/s, coolant 46°C, max 80.2°C)",
}

PRECISION_INFO = {
    "FP32 (7.40 KB Flash)": ("fp32", 7.40, 416),
    "FP16 + FP32 state (3.70 KB Flash)": ("fp16_fp32state", 3.70, 216),
    "INT8-W8A32 per-row (2.66 KB Flash)": ("w8a32", 2.66, 416),
    "INT8-W8A16 Q12 + FP32 state (2.17 KB Flash)": ("w8a16_fp32state", 2.17, 216),
    "FP16 naive (3.70 KB — underflow demo)": ("fp16_naive", 3.70, 208),
}


def _find_first(candidates):
    for p in candidates:
        if p and os.path.exists(p):
            return p
    return None


def _auto_build_gt_npz(out_path):
    """Automatically build Track B test npz from public Kaggle dataset (no personal Drive needed!)."""
    import kagglehub
    import pandas as pd
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from src.data_utils import add_physics_features, INPUT_FEAT_COLS, BOUNDARY_COLS, TARGET_COLS

    splits_path = os.path.join(repo_root, "configs", "splits.json")
    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    test_ids = [int(p) for p in splits["track_b_ood_extreme"]["test_profiles"]]

    data_dir = kagglehub.dataset_download("wkirgsn/electric-motor-temperature")
    csv_path = os.path.join(data_dir, "measures_v2.csv")
    df = pd.read_csv(csv_path)
    df = df[df["profile_id"].isin(test_ids)].copy()
    df = add_physics_features(df)
    groups = {int(pid): g.reset_index(drop=True) for pid, g in df.groupby("profile_id", sort=True)}

    lengths = [len(groups[p]) for p in test_ids]
    t_max, n_p = max(lengths), len(test_ids)
    raw_u = np.zeros((t_max, n_p, len(INPUT_FEAT_COLS)), dtype=np.float32)
    e_c = np.zeros((t_max, n_p, 2), dtype=np.float32)
    y_c = np.zeros((t_max, n_p, 4), dtype=np.float32)
    mask = np.zeros((t_max, n_p), dtype=bool)
    for idx, pid in enumerate(test_ids):
        g = groups[pid]
        L = len(g)
        raw_u[:L, idx] = g[INPUT_FEAT_COLS].values.astype(np.float32)
        e_c[:L, idx] = g[BOUNDARY_COLS].values.astype(np.float32)
        y_c[:L, idx] = g[TARGET_COLS].values.astype(np.float32)
        mask[:L, idx] = True

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, y_c=y_c, mask=mask, profile_ids=np.array(test_ids, dtype=np.int32), raw_u=raw_u, e_c=e_c)
    return out_path


def load_artifacts():
    meta_path = _find_first([
        os.path.join(ROOT, "deploy", "benchmark_meta.json"),
        "/content/physdg-tnn-pmsm/deploy/benchmark_meta.json",
    ])
    ts_path = _find_first([
        os.path.join(ROOT, "deploy", "models", "physsemi_step_fp32.pt"),
        "/content/physdg-tnn-pmsm/deploy/models/physsemi_step_fp32.pt",
    ])
    gt_path = _find_first([
        os.path.join(ROOT, "deploy", "_work", "trackb_test_gt.npz"),
        "/content/drive/MyDrive/PMSM_Thermal_Project/results/trackb_test_gt.npz",
        "/content/project/results/trackb_test_gt.npz",
        os.path.join(ROOT, "demo", "trackb_test_gt.npz"),
    ])

    if meta_path is None or ts_path is None:
        raise FileNotFoundError("Missing deploy/benchmark_meta.json or deploy/models/physsemi_step_fp32.pt")
    if gt_path is None:
        print("trackb_test_gt.npz not found locally — downloading public UPB-LEA dataset via kagglehub...")
        gt_path = _auto_build_gt_npz(os.path.join(ROOT, "demo", "trackb_test_gt.npz"))

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    feat_scales = np.array(meta["feat_scales"], dtype=np.float32)

    # Load TorchScript single-step model via BytesIO (handles non-ASCII Windows paths cleanly)
    with open(ts_path, "rb") as f:
        step_model = torch.jit.load(io.BytesIO(f.read()), map_location="cpu").eval()
    w = {k: v.detach().cpu().numpy() for k, v in step_model.named_buffers()}

    gt = np.load(gt_path)
    data = {
        "y_c": gt["y_c"],
        "mask": gt["mask"],
        "profile_ids": [int(p) for p in gt["profile_ids"]],
        "raw_u": gt["raw_u"],
        "e_c": gt["e_c"],
        "feat_scales": feat_scales,
        "w": w,
        "gt_path": gt_path,
    }
    return data


def _softplus(z):
    return np.where(z > 20.0, z, np.log1p(np.exp(np.clip(z, -40.0, 20.0))))


def _quant_row_i8(W):
    mx = np.maximum(np.max(np.abs(W), axis=-1, keepdims=True), 1e-8)
    s = mx / 127.0
    return (np.clip(np.round(W / s), -127, 127).astype(np.float32) * s).astype(np.float32)


def rollout_profile(w, feat_scales, raw_u_seq, e_c_seq, x0_c, mode="fp32"):
    """Fast NumPy open-loop rollout (native 2 Hz, dt = 0.5 s) for a single profile."""
    if mode in ("w8a32", "w8a16_fp32state"):
        g_w1, g_w2 = _quant_row_i8(w["g_w1"]).T, _quant_row_i8(w["g_w2"]).T
        p_w1, p_w2 = _quant_row_i8(w["p_w1"]).T, _quant_row_i8(w["p_w2"]).T
        g_b1, g_b2, p_b1, p_b2 = w["g_b1"], w["g_b2"], w["p_b1"], w["p_b2"]
    elif mode in ("fp16_fp32state", "fp16_naive"):
        f16 = lambda a: a.astype(np.float16).astype(np.float32)
        g_w1, g_w2 = f16(w["g_w1"]).T, f16(w["g_w2"]).T
        p_w1, p_w2 = f16(w["p_w1"]).T, f16(w["p_w2"]).T
        g_b1, g_b2, p_b1, p_b2 = f16(w["g_b1"]), f16(w["g_b2"]), f16(w["p_b1"]), f16(w["p_b2"])
    else:
        g_w1, g_w2 = w["g_w1"].T, w["g_w2"].T
        p_w1, p_w2 = w["p_w1"].T, w["p_w2"].T
        g_b1, g_b2, p_b1, p_b2 = w["g_b1"], w["g_b2"], w["p_b1"], w["p_b2"]

    def qa(z):
        if mode in ("fp16_fp32state", "fp16_naive"):
            return z.astype(np.float16).astype(np.float32)
        if mode == "w8a16_fp32state":
            return np.clip(np.round(z * 4096.0), -32767, 32767).astype(np.float32) / 4096.0
        return z

    use_fp16_state = (mode == "fp16_naive")
    edge_i, edge_j = w["edge_i"], w["edge_j"]
    inc_m, abs_inc = w["inc_matrix"], w["abs_inc_matrix"]
    g_scale, p_scale = w["g_scale"], w["p_scale"]
    dt_inv_cap, k_phys = w["dt_inv_cap"], w["k_phys"]
    alpha_cu = float(w["alpha_cu"])
    g_bias, g_spd = w["g_bias"], w["g_spd"]
    res_p_scale, res_g_scale = w["res_p_scale"], w["res_g_scale"]

    u_all = (raw_u_seq / feat_scales[None, :]).astype(np.float32)
    e_all = (e_c_seq / TEMP_SCALE).astype(np.float32)
    T = u_all.shape[0]
    preds = np.empty((T, 4), dtype=np.float32)
    x = (x0_c / TEMP_SCALE).astype(np.float32).copy()

    # Precompute static physics inputs outside loop
    feat_static = np.concatenate([u_all, e_all], axis=-1)
    g_ue = feat_static @ g_w1[:14] + g_b1
    p_ue = feat_static @ p_w1[:14] + p_b1
    g_w1_x, p_w1_x = g_w1[14:], p_w1[14:]

    is2_arr = np.maximum(u_all[:, 7], 0.0)
    us_arr = np.maximum(u_all[:, 8], 0.0)
    spd_arr = np.maximum(u_all[:, 11], 0.0)
    p_noncu_arr = (
        (spd_arr * us_arr)[:, None] * k_phys[1:2]
        + (spd_arr * spd_arr)[:, None] * k_phys[2:3]
        + (spd_arr * is2_arr)[:, None] * k_phys[3:4]
    )
    g_prior_arr = g_bias[None, :] + spd_arr[:, None] * g_spd[None, :]

    for t in range(T):
        g_h = qa(np.tanh(qa(g_ue[t] + x @ g_w1_x)))
        p_h = qa(np.tanh(qa(p_ue[t] + x @ p_w1_x)))
        g_res = res_g_scale * np.tanh(qa(g_h @ g_w2 + g_b2))
        g_vals = _softplus(g_prior_arr[t] + g_res) * g_scale
        t_w_corr = float(np.clip(1.0 + alpha_cu * (x[3] - 0.125), 0.5, 2.5))
        p_cu = (is2_arr[t] * t_w_corr) * k_phys[0]
        p_res = res_p_scale * _softplus(qa(p_h @ p_w2 + p_b2))
        p_vals = (p_cu + p_noncu_arr[t] + p_res) * p_scale

        temps = np.concatenate([x, e_all[t]])
        dT = temps[edge_j] - temps[edge_i]
        flux = (g_vals * dT) @ inc_m
        diag_g = g_vals @ abs_inc
        x_next = x + (dt_inv_cap * (p_vals + flux)) / (1.0 + dt_inv_cap * diag_g)
        x = x_next.astype(np.float16).astype(np.float32) if use_fp16_state else x_next
        preds[t] = x
    return preds * TEMP_SCALE


def build_app(data):
    import gradio as gr

    choices = [PROFILE_LABELS.get(p, f"P{p}") for p in data["profile_ids"]]
    label_to_pid = {PROFILE_LABELS.get(p, f"P{p}"): p for p in data["profile_ids"]}
    default_choice = PROFILE_LABELS.get(24, choices[0])

    def run_sim(profile_label, prec_label, view_mode, alarm_thresh, coolant_bias, curr_noise_pct, show_underflow):
        t0 = time.perf_counter()
        pid = label_to_pid[profile_label]
        idx = data["profile_ids"].index(pid)
        v = data["mask"][:, idx]
        raw_u = data["raw_u"][v, idx].copy()
        e_c = data["e_c"][v, idx].copy()
        y_c = data["y_c"][v, idx]

        # Inject controlled sensor disturbances
        if coolant_bias != 0.0:
            e_c[:, 1] = e_c[:, 1] + float(coolant_bias)
        if curr_noise_pct > 0.0:
            rng = np.random.default_rng(42)
            scale = float(curr_noise_pct) / 100.0
            i_d = raw_u[:, 2] * (1.0 + rng.normal(0.0, scale, size=raw_u.shape[0]))
            i_q = raw_u[:, 3] * (1.0 + rng.normal(0.0, scale, size=raw_u.shape[0]))
            i_s2 = i_d ** 2 + i_q ** 2
            raw_u[:, 2], raw_u[:, 3] = i_d, i_q
            raw_u[:, 6], raw_u[:, 7] = np.sqrt(i_s2), i_s2
            raw_u[:, 9] = raw_u[:, 0] * i_d + raw_u[:, 1] * i_q

        mode, flash_kb, ram_b = PRECISION_INFO[prec_label]
        preds_c = rollout_profile(data["w"], data["feat_scales"], raw_u, e_c, y_c[0], mode=mode)
        pred_naive = None
        if show_underflow and mode != "fp16_naive":
            pred_naive = rollout_profile(data["w"], data["feat_scales"], raw_u, e_c, y_c[0], mode="fp16_naive")
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        t_min = np.arange(len(y_c)) * 0.5 / 60.0
        err_pm = preds_c[:, 0] - y_c[:, 0]
        pm_rmse = float(np.sqrt(np.mean(err_pm ** 2)))
        pm_mae = float(np.mean(np.abs(err_pm)))
        pm_maxae = float(np.max(np.abs(err_pm)))
        n4_rmse = float(np.mean([np.sqrt(np.mean((preds_c[:, j] - y_c[:, j]) ** 2)) for j in range(4)]))

        gt_alarm_min = float(np.sum(y_c[:, 0] >= alarm_thresh) * 0.5 / 60.0)
        pr_alarm_min = float(np.sum(preds_c[:, 0] >= alarm_thresh) * 0.5 / 60.0)

        # Render 3-panel plot
        plt.rcParams.update({
            "font.family": "DejaVu Sans", "font.size": 9.5,
            "axes.titlesize": 10.8, "axes.titleweight": "bold",
            "axes.grid": True, "grid.alpha": 0.28, "grid.linestyle": "--",
            "axes.spines.top": False, "axes.spines.right": False,
        })
        fig, axes = plt.subplots(3, 1, figsize=(10.2, 7.2), sharex=True, gridspec_kw={"height_ratios": [0.95, 1.95, 1.15]})

        # Panel 1: Current & Speed inputs
        ax0 = axes[0]
        ax0.plot(t_min, raw_u[:, 6], color="#2563EB", lw=0.9)
        ax0.set_ylabel("Current $I_s$ (A)", color="#2563EB")
        ax0.tick_params(axis="y", labelcolor="#2563EB")
        ax0r = ax0.twinx()
        ax0r.plot(t_min, np.abs(raw_u[:, 4]), color="#059669", lw=0.9, alpha=0.8)
        ax0r.set_ylabel("Speed (rpm)", color="#059669")
        ax0r.tick_params(axis="y", labelcolor="#059669")
        ax0r.spines["top"].set_visible(False)
        ax0.set_title(f"{profile_label}  |  {prec_label}")

        # Panel 2: Temperatures + Demagnetization warning threshold
        ax1 = axes[1]
        if view_mode == "Rotor PM (pm) Focus":
            ax1.axhline(alarm_thresh, color="#EF4444", lw=1.1, ls="-.", label=f"Over-Temp Threshold ({alarm_thresh:.0f}°C)")
            ax1.fill_between(t_min, alarm_thresh, np.maximum(y_c[:, 0], alarm_thresh),
                             color="#EF4444", alpha=0.14, label="GT Over-Temp Zone")
            ax1.plot(t_min, y_c[:, 0], color="#111827", lw=1.6, label="Ground Truth ($T_{pm}$)")
            ax1.plot(t_min, preds_c[:, 0], color="#DC2626", lw=1.5, ls="--",
                     label=f"PhysSemi-TNN ({mode})  [RMSE={pm_rmse:.2f}°C, MaxAE={pm_maxae:.2f}°C]")
            if pred_naive is not None:
                n_rmse = float(np.sqrt(np.mean((pred_naive[:, 0] - y_c[:, 0]) ** 2)))
                ax1.plot(t_min, pred_naive[:, 0], color="#6B7280", lw=1.2, ls=":",
                         label=f"Naive FP16 underflow [RMSE={n_rmse:.2f}°C]")
            ax1.set_ylabel("Rotor Magnet Temp (°C)")
        else:
            for j, name in enumerate(TARGET_NAMES):
                ax1.plot(t_min, y_c[:, j], color=NODE_COLORS[j], lw=1.35, alpha=0.9, label=f"{name} (GT)")
                ax1.plot(t_min, preds_c[:, j], color=NODE_COLORS[j], lw=1.2, ls="--", alpha=0.75)
            ax1.set_ylabel("Temperature (°C)")
        ax1.legend(loc="best", frameon=True, framealpha=0.92, fontsize=8.1, ncol=2 if view_mode != "Rotor PM (pm) Focus" else 1)

        # Panel 3: Residuals
        ax2 = axes[2]
        ax2.axhspan(-5, 5, color="#10B981", alpha=0.10, label="±5 °C band")
        ax2.axhline(0, color="#374151", lw=0.8)
        if view_mode == "Rotor PM (pm) Focus":
            ax2.plot(t_min, err_pm, color="#DC2626", lw=1.2, label="pm Residual (pred − true)")
        else:
            for j, name in enumerate(TARGET_NAMES):
                ax2.plot(t_min, preds_c[:, j] - y_c[:, j], color=NODE_COLORS[j], lw=0.95, label=name)
        ax2.set_ylabel("Residual (°C)")
        ax2.set_xlabel("Time (min)")
        ax2.legend(loc="best", ncol=3, frameon=True, framealpha=0.9, fontsize=7.8)
        fig.tight_layout()

        status = "ALARM TRIGGERED" if pr_alarm_min > 0 else "SAFE"
        metrics_md = (
            f"### Open-Loop Rollout Telemetry (`{len(y_c):,}` steps @ 2 Hz, `{elapsed_ms:.1f} ms` CPU)\n\n"
            f"| Metric | Value | Notes |\n| :--- | :---: | :--- |\n"
            f"| **Rotor `pm` RMSE** | **`{pm_rmse:.3f} °C`** | MAE `{pm_mae:.3f} °C` |\n"
            f"| **Rotor `pm` MaxAE** | **`{pm_maxae:.3f} °C`** | Peak safety error |\n"
            f"| **4-Node Mean RMSE** | `{n4_rmse:.3f} °C` | PM / Yoke / Tooth / Winding |\n"
            f"| **Over-Temp Alarm (`≥{alarm_thresh:.0f}°C`)** | **{status}** | GT `{gt_alarm_min:.1f} min` vs Pred `{pr_alarm_min:.1f} min` |\n"
            f"| **MCU Footprint** | **`{flash_kb:.2f} KB` Flash / `{ram_b} B` RAM** | `1,900 MACs/step` |\n"
        )
        return fig, metrics_md

    with gr.Blocks(title="PhysSemi-TNN PMSM Thermal Digital Twin") as demo:
        gr.Markdown(
            "# PhysSemi-TNN — PMSM Thermal Digital-Twin Simulator\n"
            "Lightweight grey-box neural state-space thermal observer (**1,895 active params**, **2.17 KB INT8 Flash**, **1,900 MACs/step**). "
            "All simulations run strict **native 2 Hz full-sequence open-loop rollout** on unseen extreme OOD profiles."
        )
        with gr.Row():
            with gr.Column(scale=1):
                dd_prof = gr.Dropdown(choices=choices, value=default_choice, label="Unseen Extreme Profile (Track B)")
                dd_prec = gr.Dropdown(choices=list(PRECISION_INFO.keys()), value="INT8-W8A16 Q12 + FP32 state (2.17 KB Flash)", label="MCU Deployment Precision")
                rd_view = gr.Radio(["Rotor PM (pm) Focus", "All 4 Thermal Nodes"], value="Rotor PM (pm) Focus", label="Plot View")
                sl_alarm = gr.Slider(80, 115, value=100, step=1, label="Magnet Over-Temp Threshold (°C)")
                sl_cool = gr.Slider(-10, 10, value=0, step=0.5, label="Coolant Sensor Bias Fault (°C)")
                sl_noise = gr.Slider(0, 15, value=0, step=1, label="Stator Current Noise (%)")
                cb_uf = gr.Checkbox(value=True, label="Overlay Naive FP16 State-Underflow Failure")
                btn_run = gr.Button("Run 2 Hz Open-Loop Simulation", variant="primary")
            with gr.Column(scale=2):
                out_plot = gr.Plot(label="Thermal Digital-Twin Telemetry")
                out_md = gr.Markdown()

        inputs = [dd_prof, dd_prec, rd_view, sl_alarm, sl_cool, sl_noise, cb_uf]
        outputs = [out_plot, out_md]
        btn_run.click(fn=run_sim, inputs=inputs, outputs=outputs)
        for comp in [dd_prof, dd_prec, rd_view, sl_alarm, sl_cool, sl_noise, cb_uf]:
            comp.change(fn=run_sim, inputs=inputs, outputs=outputs)
        demo.load(fn=run_sim, inputs=inputs, outputs=outputs)

    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--share", action="store_true", help="Create a public temporary Gradio link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    data = load_artifacts()
    print(f"Loaded artifacts cleanly (gt={data['gt_path']}, profiles={data['profile_ids']})")
    demo = build_app(data)
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
