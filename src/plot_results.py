"""
Step 5: Generate 4 publication-grade 300 DPI figures for PMSM PhysDG-TNN.
Runs directly on Colab using saved Google Drive checkpoints & .npy predictions.
"""

import json
import os
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

# Clean publication styling
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 11.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "legend.fontsize": 9,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "GT": "#111827",
    "BlackBoxGRU": "#D97706",
    "Base_ThermalNN": "#6B7280",
    "PhysSemi_Only": "#0EA5E9",
    "DG_Only": "#8B5CF6",
    "Full_PhysDG_TNN": "#DC2626",
}

def plot_all(local_root="/content/project", drive_root="/content/drive/MyDrive/PMSM_Thermal_Project"):
    res_dir = f"{local_root}/results"
    fig_dir = f"{res_dir}/figures"
    drv_fig_dir = f"{drive_root}/results/figures"
    os.makedirs(fig_dir, exist_ok=True)
    if os.path.exists("/content/drive/MyDrive"):
        os.makedirs(drv_fig_dir, exist_ok=True)

    gt = np.load(f"{res_dir}/trackb_test_gt.npz")
    y_c = gt["y_c"]          # (T, 8, 4)
    mask = gt["mask"]        # (T, 8)
    pids = gt["profile_ids"] # (8,)
    raw_u = gt["raw_u"]      # (T, 8, 12)

    preds = {}
    for key in ["BlackBoxGRU", "Base_ThermalNN", "Full_PhysDG_TNN"]:
        p_path = f"{res_dir}/preds_TrackB_{key}_s42.npy"
        if os.path.exists(p_path):
            preds[key] = np.load(p_path)

    # ------------------------------------------------------------------
    # Fig 1: Long-Sequence Tracking & Residual on Extreme Profile 51 & 24
    # ------------------------------------------------------------------
    for target_pid, tag_title in [
        (24, "Profile 24 (Hottest Extreme Heat-Soak: 5495 rpm, pm max=113.6 °C)"),
        (51, "Profile 51 (Most Violent Transient: 87 rpm/s, Warm Coolant 61 °C)"),
    ]:
        if target_pid not in pids:
            continue
        idx = int(np.where(pids == target_pid)[0][0])
        v = mask[:, idx]
        t_min = np.arange(v.sum()) * 0.5 / 60.0
        spd = np.abs(raw_u[v, idx, 4])
        i_s = raw_u[v, idx, 6]
        gt_pm = y_c[v, idx, 0]

        fig, axes = plt.subplots(3, 1, figsize=(10.5, 7.6), sharex=True, gridspec_kw={"height_ratios": [1.0, 1.8, 1.2]})
        # Panel 1: Operating inputs
        ax0 = axes[0]
        ax0.plot(t_min, i_s, color="#2563EB", lw=0.9, label="Stator Current $I_s$ (A)")
        ax0.set_ylabel("Current $I_s$ (A)", color="#2563EB")
        ax0.tick_params(axis="y", labelcolor="#2563EB")
        ax0r = ax0.twinx()
        ax0r.plot(t_min, spd, color="#059669", lw=0.9, alpha=0.8, label="Speed $|\\omega|$ (rpm)")
        ax0r.set_ylabel("Speed (rpm)", color="#059669")
        ax0r.tick_params(axis="y", labelcolor="#059669")
        ax0r.spines["top"].set_visible(False)
        ax0.set_title(f"Zero-Shot Open-Loop Rollout on Unseen Extreme {tag_title}")

        # Panel 2: pm tracking curves
        ax1 = axes[1]
        ax1.plot(t_min, gt_pm, color=PALETTE["GT"], lw=1.6, label="Ground Truth ($T_{pm}$)", zorder=5)
        label_map = {
            "BlackBoxGRU": "BlackBox-GRU (8.96K)",
            "Base_ThermalNN": "Base Thermal-NN (1.83K)",
            "Full_PhysDG_TNN": "PhysDG-TNN Ours (1.90K)",
        }
        for k, p in preds.items():
            pm_p = p[v, idx, 0]
            rmse = np.sqrt(np.mean((pm_p - gt_pm) ** 2))
            mxae = np.max(np.abs(pm_p - gt_pm))
            ls = "-" if k == "Full_PhysDG_TNN" else ("--" if k == "Base_ThermalNN" else ":")
            lw = 1.6 if k == "Full_PhysDG_TNN" else 1.25
            ax1.plot(t_min, pm_p, color=PALETTE[k], lw=lw, ls=ls,
                     label=f"{label_map[k]}  [RMSE={rmse:.2f}°C, MaxAE={mxae:.2f}°C]")
        ax1.set_ylabel("Rotor Magnet Temp (°C)")
        ax1.legend(loc="best", frameon=True, framealpha=0.9)

        # Panel 3: Residual curves
        ax2 = axes[2]
        ax2.axhspan(-5, 5, color="#10B981", alpha=0.10, label="±5 °C safety band")
        ax2.axhline(0, color="#374151", lw=0.8)
        for k, p in preds.items():
            err = p[v, idx, 0] - gt_pm
            ls = "-" if k == "Full_PhysDG_TNN" else ("--" if k == "Base_ThermalNN" else ":")
            lw = 1.35 if k == "Full_PhysDG_TNN" else 1.0
            ax2.plot(t_min, err, color=PALETTE[k], lw=lw, ls=ls, label=label_map[k])
        ax2.set_ylabel("Residual $\\hat{T}-T$ (°C)")
        ax2.set_xlabel("Time (min)")
        ax2.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9, fontsize=8.2)

        fig.tight_layout()
        fname = f"fig1_tracking_profile_{target_pid}.png"
        fig.savefig(f"{fig_dir}/{fname}")
        if os.path.exists(drv_fig_dir):
            shutil.copy2(f"{fig_dir}/{fname}", f"{drv_fig_dir}/{fname}")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 2: Per-Profile RMSE & MaxAE Grouped Bar Comparison (Top 8 OOD)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6))
    x = np.arange(len(pids))
    keys_order = [k for k in ["BlackBoxGRU", "Base_ThermalNN", "Full_PhysDG_TNN"] if k in preds]
    w = 0.26
    nice_names = {
        "BlackBoxGRU": "BlackBox-GRU",
        "Base_ThermalNN": "Base Thermal-NN",
        "Full_PhysDG_TNN": "PhysDG-TNN (Ours)",
    }
    for ki, k in enumerate(keys_order):
        rmses, maxaes = [], []
        for idx in range(len(pids)):
            v = mask[:, idx]
            d = preds[k][v, idx, 0] - y_c[v, idx, 0]
            rmses.append(np.sqrt(np.mean(d ** 2)))
            maxaes.append(np.max(np.abs(d)))
        offset = (ki - (len(keys_order) - 1) / 2.0) * w
        axes[0].bar(x + offset, rmses, width=w, color=PALETTE[k], label=nice_names[k], edgecolor="white", lw=0.6)
        axes[1].bar(x + offset, maxaes, width=w, color=PALETTE[k], label=nice_names[k], edgecolor="white", lw=0.6)

    axes[0].set_title("Per-Profile Rotor $pm$ RMSE (°C) — Unseen Extreme Test")
    axes[0].set_ylabel("RMSE (°C)")
    axes[0].set_xticks(x); axes[0].set_xticklabels([f"P{p}" for p in pids])
    axes[0].legend(frameon=True)

    axes[1].set_title("Per-Profile Rotor $pm$ MaxAE (°C) — Peak Safety Error")
    axes[1].set_ylabel("MaxAE (°C)")
    axes[1].set_xticks(x); axes[1].set_xticklabels([f"P{p}" for p in pids])
    axes[1].legend(frameon=True)

    fig.tight_layout()
    fig.savefig(f"{fig_dir}/fig2_per_profile_comparison.png")
    if os.path.exists(drv_fig_dir):
        shutil.copy2(f"{fig_dir}/fig2_per_profile_comparison.png", f"{drv_fig_dir}/fig2_per_profile_comparison.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 3: Controlled Fair Ablation Study (Mean ± Std across seeds)
    # ------------------------------------------------------------------
    agg_path = f"{res_dir}/ablation_table.csv"
    if os.path.exists(agg_path):
        df_agg = pd.read_csv(agg_path)
        order_cfg = ["BlackBoxGRU", "Base_ThermalNN", "PhysSemi_Only", "DG_Only", "Full_PhysDG_TNN"]
        df_agg = df_agg.set_index("config").reindex([c for c in order_cfg if c in df_agg["config"].values]).reset_index()
        labels = [
            {"BlackBoxGRU": "GRU\n(8.96K)", "Base_ThermalNN": "Base TNN\n(1.83K)",
             "PhysSemi_Only": "+Phys &\nSemi-Imp", "DG_Only": "+V-REx\n& CORAL",
             "Full_PhysDG_TNN": "PhysDG-TNN\n(Ours)"}[c]
            for c in df_agg["config"]
        ]
        colors = [PALETTE[c] for c in df_agg["config"]]
        xc = np.arange(len(df_agg))

        fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
        # Panel A: Rotor pm RMSE & MaxAE
        b1 = axes[0].bar(xc - 0.18, df_agg["pm_rmse_mean"], yerr=df_agg["pm_rmse_std"], width=0.35,
                         color=colors, alpha=0.92, capsize=4, edgecolor="white", label="pm RMSE")
        b2 = axes[0].bar(xc + 0.18, df_agg["pm_maxae_mean"], yerr=df_agg["pm_maxae_std"], width=0.35,
                         color=colors, alpha=0.45, hatch="//", capsize=4, edgecolor="#1F2937", lw=0.6, label="pm MaxAE")
        axes[0].set_title("Fair Ablation: Rotor $pm$ Error (Mean ± Std, 3 seeds)")
        axes[0].set_ylabel("Temperature Error (°C)")
        axes[0].set_xticks(xc); axes[0].set_xticklabels(labels)
        axes[0].legend(frameon=True)
        for rect, val in zip(b1, df_agg["pm_rmse_mean"]):
            axes[0].text(rect.get_x() + rect.get_width()/2, val + 0.15, f"{val:.2f}", ha="center", va="bottom", fontsize=7.8)

        # Panel B: 4-Node Mean RMSE & Winding MaxAE
        axes[1].bar(xc - 0.18, df_agg["mean4_rmse_mean"], width=0.35, color=colors, alpha=0.92, edgecolor="white", label="4-Node RMSE")
        axes[1].bar(xc + 0.18, df_agg["mean4_maxae_mean"], width=0.35, color=colors, alpha=0.45, hatch="//", edgecolor="#1F2937", lw=0.6, label="4-Node MaxAE")
        axes[1].set_title("Fair Ablation: 4-Node System Error (Mean, 3 seeds)")
        axes[1].set_ylabel("Temperature Error (°C)")
        axes[1].set_xticks(xc); axes[1].set_xticklabels(labels)
        axes[1].legend(frameon=True)

        fig.tight_layout()
        fig.savefig(f"{fig_dir}/fig3_ablation_contribution.png")
        if os.path.exists(drv_fig_dir):
            shutil.copy2(f"{fig_dir}/fig3_ablation_contribution.png", f"{drv_fig_dir}/fig3_ablation_contribution.png")
        plt.close(fig)

    # ------------------------------------------------------------------
    # Fig 4: Physics Interpretability — Learned 6-Node Conductance G_ij & Loss Decomposition
    # ------------------------------------------------------------------
    ckpt_pdg = f"{local_root}/checkpoints/TrackB_Full_PhysDG_TNN_s42.pt"
    if os.path.exists(ckpt_pdg):
        sd = torch.load(ckpt_pdg, map_location="cpu")
        node_names = ["PM", "Yoke", "Tooth", "Winding", "Ambient", "Coolant"]
        # Reconstruct 6x6 symmetric conductance matrix at LOW (|w|=0.1) vs HIGH (|w|=0.9) speed prior
        g_scale = torch.exp(sd["log_g_scale"].clamp(-4.0, 2.0)).numpy()
        g_bias = sd["g_bias"].numpy()
        g_spd = F.softplus(sd["raw_g_spd"]).numpy()
        g_low = (np.log1p(np.exp(g_bias + 0.1 * g_spd))) * g_scale
        g_high = (np.log1p(np.exp(g_bias + 0.9 * g_spd))) * g_scale
        rows, cols = [], []
        for i in range(4):
            for j in range(i + 1, 6):
                rows.append(i); cols.append(j)
        G_high = np.zeros((6, 6))
        G_diff = np.zeros((6, 6))
        for k, (i, j) in enumerate(zip(rows, cols)):
            G_high[i, j] = G_high[j, i] = g_high[k]
            G_diff[i, j] = G_diff[j, i] = g_high[k] - g_low[k]

        fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.2))
        # Panel A: Conductance matrix heatmap at high speed
        im = axes[0].imshow(G_high, cmap="YlOrRd")
        axes[0].set_xticks(range(6)); axes[0].set_xticklabels(node_names, rotation=30, ha="right")
        axes[0].set_yticks(range(6)); axes[0].set_yticklabels(node_names)
        axes[0].set_title("Learned 6-Node Conductance $G_{ij}$ (High Speed)")
        for i in range(6):
            for j in range(6):
                if G_high[i, j] > 0:
                    axes[0].text(j, i, f"{G_high[i,j]:.2f}", ha="center", va="center", fontsize=7.5, color="#111827")
        fig.colorbar(im, ax=axes[0], shrink=0.82)

        # Panel B: Physics-Decomposed Loss Basis Matrix k_phys (4 x 4)
        k_phys = F.softplus(sd["raw_k_phys"]).numpy()
        basis_names = ["$I_s^2(1+\\alpha\\Delta T_w)$", "$|\\omega|U_s$", "$\\omega^2$", "$|\\omega|I_s^2$"]
        im2 = axes[1].imshow(k_phys, cmap="Blues", aspect="auto")
        axes[1].set_xticks(range(4)); axes[1].set_xticklabels(node_names[:4])
        axes[1].set_yticks(range(4)); axes[1].set_yticklabels(basis_names)
        axes[1].set_title("Learned Loss Decomposition $K_{\\mathrm{phys}}$")
        for i in range(4):
            for j in range(4):
                axes[1].text(j, i, f"{k_phys[i,j]:.3f}", ha="center", va="center", fontsize=8.2, color="#111827")
        fig.colorbar(im2, ax=axes[1], shrink=0.82)

        # Panel C: Multi-scale inverse thermal capacities + alpha_Cu comparison
        inv_cap = torch.exp(sd["log_inv_cap"]).numpy() * 0.5 * 1000.0  # x10^-3 at dt=0.5s
        alpha_cu_pct = float(1.5 * torch.sigmoid(sd["raw_alpha_cu"]).item()) / 200.0 * 100.0
        bars = axes[2].bar(node_names[:4], inv_cap, color=["#DC2626", "#0EA5E9", "#F59E0B", "#10B981"], edgecolor="white")
        axes[2].set_ylabel("Inverse Capacity $\\Delta t/C_i$ ($\\times 10^{-3}$)")
        axes[2].set_title(f"Multi-Scale $\\Delta t/C_i$  |  Learned $\\alpha_{{Cu}}$={alpha_cu_pct:.3f}%/K\n(Textbook Cu = 0.393%/K)")
        for b, val in zip(bars, inv_cap):
            axes[2].text(b.get_x() + b.get_width()/2, val + 0.08, f"{val:.2f}", ha="center", va="bottom", fontsize=8.5)

        fig.tight_layout()
        fig.savefig(f"{fig_dir}/fig4_physics_interpretability.png")
        if os.path.exists(drv_fig_dir):
            shutil.copy2(f"{fig_dir}/fig4_physics_interpretability.png", f"{drv_fig_dir}/fig4_physics_interpretability.png")
        plt.close(fig)

    print("Saved figures:", sorted(os.listdir(fig_dir)))


if __name__ == "__main__":
    plot_all()
