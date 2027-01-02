"""
Generate unified 300 DPI figure for Step B (GRU/LSTM/Wide-TCN/TNN 5-seed + LODO)
and Step C (Native C99 gcc -O3 & ONNXRuntime measured latency):
  - results/figures/fig10_baselines_and_c99_bench.png
"""

import json
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
FIG_DIR = os.path.join(REPO_ROOT, "results", "figures")
os.makedirs(FIG_DIR, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 10.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "legend.fontsize": 7.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linestyle": "--",
})


def main() -> None:
    b5 = pd.read_csv(os.path.join(REPO_ROOT, "results", "step_b", "benchmark_5seed_full.csv"))
    lodo = pd.read_csv(os.path.join(REPO_ROOT, "results", "step_b", "lodo_full.csv"))
    with open(os.path.join(REPO_ROOT, "deploy", "c99_onnx_benchmark.json"), "r", encoding="utf-8") as f:
        c_rep = json.load(f)

    fig, axes = plt.subplots(1, 3, figsize=(16.0, 4.7), dpi=300)

    # --- Panel (a): 6-Architecture 5-Seed Track B OOD Pareto (pm RMSE vs pm MaxAE, bubble size ~ params) ---
    ax = axes[0]
    models_a = [
        ("BlackBoxGRU", "BlackBox-GRU\n(8.96k)", "#5c6b73", "s", (0.14, 1.0)),
        ("BlackBoxLSTM", "BlackBox-LSTM\n(9.22k)", "#8d5b4c", "D", (0.14, 1.2)),
        ("BlackBoxTCN", "Wide-TCN\n(8.75k, 63m RF)", "#b56576", "v", (0.14, -2.5)),
        ("Base_ThermalNN", "Base Thermal-NN\n(1.83k)", "#e07a5f", "^", (0.12, -1.7)),
        ("PhysSemi_Only", "PhysSemi-TNN\n(1.90k)", "#3d85c6", "P", (0.12, 0.9)),
        ("PhysDG_StdREx_0p02", "PhysDG-StdREx\n(1.90k, Ours)", "#1b9e77", "*", (-0.15, -2.4)),
    ]
    sub_b5 = b5.set_index("config")
    for cfg, lbl, col, mk, (dx, dy) in models_a:
        row = sub_b5.loc[cfg]
        x, y = row["pm_rmse_mean"], row["pm_maxae_mean"]
        xe, ye = row["pm_rmse_std"], row["pm_maxae_std"]
        ms = 14 if cfg == "PhysDG_StdREx_0p02" else 8.5
        ax.errorbar(x, y, xerr=xe, yerr=ye, fmt=mk, color=col, markersize=ms,
                    capsize=3, elinewidth=1.1, markeredgecolor="black", markeredgewidth=0.6, zorder=4)
        ax.annotate(lbl, xy=(x, y), xytext=(x + dx, y + dy), fontsize=7.6,
                    fontweight="bold" if cfg == "PhysDG_StdREx_0p02" else "normal",
                    color="#136f53" if cfg == "PhysDG_StdREx_0p02" else "#222222")

    ax.annotate("Pareto Optimal\n(4.7× smaller)", xy=(2.87, 9.59), xytext=(2.22, 13.8),
                fontsize=8.0, fontweight="bold", color="#136f53",
                arrowprops=dict(arrowstyle="->", color="#136f53", lw=1.3))
    ax.set_xlabel("Track B OOD Rotor PM RMSE (℃, 5-Seed Mean±Std)")
    ax.set_ylabel("Track B OOD Rotor PM MaxAE (℃)")
    ax.set_xlim(2.05, 5.75)
    ax.set_ylim(6.0, 27.5)
    ax.set_title("(a) 6-Architecture OOD Pareto Frontier (N=5)")

    # --- Panel (b): LODO Cross-Regime Peak Safety across 5 Architectures ---
    ax = axes[1]
    doms = ["D1", "D2", "D3"]
    dom_lbls = ["D1\n(Cruise)", "D2\n(Hi-Trq)", "D3\n(Hi-Dyn)"]
    lodo_cfg = [
        ("BlackBoxGRU", "GRU (8.96k)", "#5c6b73"),
        ("BlackBoxLSTM", "LSTM (9.22k)", "#8d5b4c"),
        ("BlackBoxTCN", "TCN (8.75k)", "#b56576"),
        ("Base_ThermalNN", "Base TNN", "#e07a5f"),
        ("PhysDG_StdREx_0p02", "PhysDG-StdREx", "#1b9e77"),
    ]
    x = np.arange(len(doms))
    w = 0.16
    for idx, (cfg, lbl, col) in enumerate(lodo_cfg):
        vals = [float(lodo[(lodo["target_domain"] == d) & (lodo["config"] == cfg)]["pm_maxae"].iloc[0]) for d in doms]
        bars = ax.bar(x + (idx - 2.0) * w, vals, w, color=col, edgecolor="black", linewidth=0.45, label=lbl)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.9, f"{v:.1f}", ha="center", va="bottom", fontsize=6.5, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(dom_lbls)
    ax.set_ylabel("Unseen-Regime Rotor PM MaxAE (℃)")
    ax.set_ylim(0, 78)
    ax.set_title("(b) LODO Peak Safety Bound (All 5 Families)")
    ax.legend(loc="upper left", ncol=2, frameon=True, framealpha=0.93, fontsize=7.0)

    # --- Panel (c): Measured Single-Step CPU Latency (Log Scale) ---
    ax = axes[2]
    backends = [
        "PyTorch FP32\n(Colab Xeon)",
        "ONNXRuntime\n(14.25 KB ONNX)",
        "Pure C99 INT8\n(2.17 KB Flash)",
        "Pure C99 FP32\n(gcc -O3)",
    ]
    lat_us = [
        c_rep["onnx"]["pt_cpu_us_per_step_colab"],
        c_rep["onnx"]["ort_cpu_us_per_step"],
        c_rep["c99"]["c99_int8_us_per_step_median"],
        c_rep["c99"]["c99_fp32_us_per_step_median"],
    ]
    colors = ["#7f8c8d", "#3d85c6", "#1b9e77", "#0f766e"]
    y_pos = np.arange(len(backends))
    bars = ax.barh(y_pos, lat_us, height=0.55, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_xscale("log")
    ax.set_xlim(1.0, 2.2e4)
    for b, v in zip(bars, lat_us):
        spd = lat_us[0] / v
        tag = f"{v:.2f} µs" if v < 100 else f"{v:.1f} µs"
        if spd > 1.5:
            tag += f" ({spd:.0f}×)"
        ax.text(v * 1.18, b.get_y() + b.get_height() / 2, tag, va="center", ha="left", fontsize=8.0, fontweight="bold")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(backends)
    ax.invert_yaxis()
    ax.set_xlabel("Single-Step Inference Latency (µs, log scale)")
    ax.set_title("(c) Measured Edge Runtime Speed (2 Hz = 500,000 µs)")
    ax.text(
        0.97, 0.08,
        "ELF .bss = 0 B (Zero static RAM)\n100k-step FP32/INT8 drift = 0.022 °C\nONNX parity error = 0.000 °C",
        transform=ax.transAxes, ha="right", va="bottom", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#eefaf5", edgecolor="#1b9e77", alpha=0.92),
    )

    plt.tight_layout(pad=1.2)
    out = os.path.join(FIG_DIR, "fig10_baselines_and_c99_bench.png")
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("Saved", out)


if __name__ == "__main__":
    main()
