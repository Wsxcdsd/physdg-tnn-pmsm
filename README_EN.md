# PhysDG-TNN: Physics-Guided Thermal Neural Networks for Cross-Regime PMSM Rotor Temperature Estimation

[简体中文](README.md) | **English**

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Wsxcdsd/physdg-tnn-pmsm/blob/main/demo/colab_demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A lightweight grey-box neural state-space framework (**1,895 trainable parameters**) for **zero-shot cross-regime Permanent Magnet Synchronous Motor (PMSM) temperature soft-sensing** under strict full-sequence open-loop rollout.

---

## Overview

Accurate estimation of rotor permanent magnet temperature (`pm`) is critical for preventing irreversible demagnetization in PMSMs, yet direct rotor instrumentation is impractical in production drives. Purely data-driven sequence models (e.g., GRUs) suffer from large peak errors and high seed variance under out-of-distribution (OOD) high-load regimes, while vanilla Thermal Neural Networks (`Thermal-NN`, *EAAI 2023*) rely on bounded `tanh` loss MLPs and explicit Euler stepping that can under-extrapolate or oscillate across stiff thermal time constants.

**Key technical contributions:**
1. **Physics-Decomposed Electromechanical Loss & Temperature Feedback**: Replaces saturating pure-MLP heat generation with non-negative physical basis terms coupled with a learnable copper resistance positive temperature coefficient:
   $$P_{\mathrm{phys}, i} = k_{\mathrm{Cu}, i}\,I_s^2\bigl(1 + \alpha_{\mathrm{Cu}}(T_{\mathrm{winding}} - T_{\mathrm{ref}})\bigr) + k_{1, i}|\omega|U_s + k_{2, i}\omega^2 + k_{3, i}|\omega|I_s^2 + \Delta p_{\mathrm{MLP}, i}$$
2. **Speed-Aware Convective Conductance & Semi-Implicit Stiff Integration**: Uses unbounded positive `Softplus` conductances with a linear-$|\omega|$ convective prior and an exact closed-form semi-implicit update (zero matrix inversion overhead, unconditionally stable for arbitrary $\Delta t / C_i$):
   $$x_{i, t+1} = x_{i, t} + \frac{\frac{\Delta t}{C_i}\bigl(p_i + \sum_{j \neq i} G_{ij}(T_{j,t} - x_{i,t})\bigr)}{1 + \frac{\Delta t}{C_i}\sum_{j \neq i} G_{ij}}$$
3. **Cross-Regime Domain Generalization (`V-REx + CORAL`)**: Balances risk across physically clustered source operating regimes ($\{D_1, D_2, D_3\}$) while penalizing cross-domain risk variance and bottleneck feature covariance shift.

---

## Benchmark Protocol & Anti-Leakage Design

Experiments use the public Paderborn University (**UPB-LEA**) PMSM test-bench dataset ([Electric Motor Temperature, `measures_v2.csv`](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)): **1,330,816 rows × 13 columns** at **2 Hz** ($\Delta t = 0.5\text{ s}$), spanning **69 independent measurement profiles** (~184.8 hours, 0 missing values).

Three strict physical constraints are enforced across all experiments:
1. **Profile-level splits only**: Train, validation, and test sets are strictly disjoint by complete `profile_id` ([`configs/splits.json`](configs/splits.json)).
2. **Shared physical temperature scaling**: All 6 temperature channels (`ambient`, `coolant`, `pm`, `stator_yoke`, `stator_tooth`, `stator_winding`) are scaled by the same constant `TEMP_SCALE = 200.0` to preserve physical temperature gradients $T_j - T_i$. Non-temperature inputs use zero-anchored max-abs scaling fit strictly on the training split.
3. **Full-sequence open-loop rollout (2 Hz)**: At validation and test time, states are initialized once at $t = 0$ and rolled out autonomously at full native 2 Hz resolution without teacher forcing.

### Dual-Track Splits
- **Track A (Standard Alignment)**: Matches the classic `wkirgsn/thermal-nn` test split `[60, 62, 74]`; validation `[58, 65, 71, 72]`; 62 training profiles.
- **Track B (Extreme Cross-Regime OOD)**: Holds out the **Top 8** most severe dynamic/thermal profiles `[23, 24, 26, 27, 29, 31, 51, 55]` (mean speed `3592 rpm`, RMS current `173.6 A`, mean peak `pm` `97.5 °C`, max `113.6 °C`). The remaining 56 training profiles are clustered via K-Means ($K=3$) into three physical source domains (`D1`: steady mild cruise, `D2`: low-speed high-torque, `D3`: high-transient warm-coolant), with 5 stratified validation profiles `[12, 21, 41, 76, 81]`.

---

## Experimental Results (Exact 2 Hz Open-Loop Rollout, °C)

### Track B: Controlled 3-Seed Fair Ablation (`Mean ± Std`, seeds `[42, 2025, 2026]`)

All LPTN variants share the exact same training budget (`35 ep` anti-aliased `dt=8.0s` $\to$ `10 ep` `dt=4.0s`, `Adam lr=2e-2` with cosine decay) and are evaluated at native **2 Hz (`dt=0.5s`)**.

| Model / Variant | Active Params | `pm` RMSE (°C) | `pm` MAE (°C) | `pm` MSE (°C²) | `pm` MaxAE (°C) | 4-Node RMSE (°C) | 4-Node MaxAE (°C) | Winding MaxAE (°C) | Jerk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BlackBox-GRU` (80 ep, 2 Hz) | 8,964 | 3.446 ± 0.775 | 2.572 | 12.275 | 12.970 ± 1.654 | 2.269 | 13.813 | 15.469 | 0.03359 |
| `Base_ThermalNN` (`EAAI 2023`) | 1,832\* | 3.344 ± 0.192 | 2.621 | 11.210 | 10.678 ± 0.849 | 2.502 | 10.190 | 15.340 | **0.03250** |
| **`PhysSemi_Only`** (Contrib. 1) | **1,895** | **2.997 ± 0.479** | **2.318** | **9.132** | 10.723 ± 1.264 | 2.301 | 8.252 | 9.579 | 0.03256 |
| `DG_Only` (Contrib. 2 only) | 1,832\* | 3.641 ± 0.189 | 2.911 | 13.277 | **9.507 ± 2.358** | 2.755 | 9.334 | 14.390 | 0.03252 |
| **`Full_PhysDG_TNN`** (1 + 2) | **1,895** | 3.367 ± 0.428 | 2.541 | 11.459 | 11.951 ± 1.402 | **2.203** | **7.782** | **7.542** | 0.03256 |

*\*In the unified ablation class, inactive physics parameters are excluded from the forward graph; effective active parameter count is 1,832.*

- **Extended fine-tuning (`80 ep`, `s8 → s4`, `seed=42`)**: `Full_PhysDG_TNN` reaches **`pm RMSE = 2.675 °C`**, **`pm MaxAE = 9.967 °C`**, **`4-Node RMSE = 1.689 °C`**, **`4-Node MaxAE = 6.677 °C`**, and **`stator_winding MaxAE = 6.85 °C`**.

### Track A: Standard Alignment (`seed=42`, exact 2 Hz)

| Model | Active Params | `pm` RMSE (°C) | `pm` MAE (°C) | `pm` MaxAE (°C) | 4-Node RMSE (°C) | 4-Node MaxAE (°C) | Winding MaxAE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BlackBox-GRU` | 8,964 | **1.923** | **1.516** | 25.855 | **1.488** | 26.532 | 39.800 |
| `Base_ThermalNN` | 1,832 | 2.061 | 1.521 | 6.865 | 1.901 | 6.507 | 8.125 |
| **`PhysDG-TNN`** | **1,895** | 2.464 | 2.074 | **6.681** | **1.760** | **6.053** | **6.985** |

---

## Visualizations

### 1. Zero-Shot Long-Sequence Tracking & Residuals
![Tracking Profile 24](results/figures/fig1_tracking_profile_24.png)
![Tracking Profile 51](results/figures/fig1_tracking_profile_51.png)

### 2. Per-Profile RMSE & MaxAE Comparison (Top 8 Extreme OOD)
![Per-Profile Comparison](results/figures/fig2_per_profile_comparison.png)

### 3. Controlled 3-Seed Fair Ablation (`Mean ± Std`)
![Ablation Contribution](results/figures/fig3_ablation_contribution.png)

### 4. Physics Interpretability (Conductance, Loss Decomposition & Multi-Scale Capacities)
![Physics Interpretability](results/figures/fig4_physics_interpretability.png)

### 5. MCU Mixed-Precision Quantization & Pure-C99 Deployment
See [`deploy/README.md`](deploy/README.md) and [`deploy/c_inference/`](deploy/c_inference/) (zero-`malloc` ANSI C99 `FP32` / `INT8` kernels). Across all **132,911 native 2 Hz steps**, `INT8-W8A16 (Q12 + FP32 state)` compresses weights to **`2.17 KB` Flash (`16.1×` smaller than `BlackBox-GRU`)**, **`1,900 MACs/step` (`4.39×` reduction)**, and **`216 B` scratch RAM** with zero accuracy loss (**`2.561 °C`, $\Delta = -0.004$ °C**).

![Quantization Pareto Frontier and ODE State Underflow Fix](deploy/fig5_quantization_pareto.png)

### 6. Closed-Loop Active Thermal Derating Control Simulation
See [`control/README.md`](control/README.md). Coupling the **`INT8-W8A16` (`2.17 KB`)** observer directly into a linear torque/current derating loop (`88–98 °C`) eliminates **`46.77 min` → `0.00 min`** over-temp (`>100 °C`) on extreme heat-soak profile `P24` (`80.10%` torque retention, **`+5.1%`** vs static 75% cap), and eliminates **`21.89 min` → `0.00 min`** on endurance profile `P27` while preserving **`97.21%`** torque throughput (**`+22.2%`** vs static cap). Closed-loop `INT8` vs `FP32` plant tracking error is **`0.008–0.011 °C`**.

![Closed-Loop Active Thermal Derating Simulation](control/fig6_thermal_derating_loop.png)

---

## Key Takeaways & Learned Physical Parameters
- **Physics prior outperforms naive DG**: `PhysSemi_Only` achieves the lowest rotor `pm` RMSE (`2.997 °C`, `-10.4%` vs `Base_ThermalNN`, `-13.0%` vs `BlackBox-GRU`), whereas applying `V-REx + CORAL` to a saturating black-box MLP (`DG_Only`) degrades RMSE (`3.641 °C`).
- **System-level peak error suppression**: `Full_PhysDG_TNN` achieves the best 4-node RMSE (`2.203 °C`), best 4-node MaxAE (`7.782 °C`, `-43.7%` vs `GRU`), and cuts stator winding MaxAE roughly in half (`7.542 °C` vs `15.340 °C` / `15.469 °C`).
- **Physically interpretable parameters**: End-to-end training automatically recovers:
  - Copper resistance temperature coefficient $\alpha_{\mathrm{Cu}} = 0.359\%/\mathrm{K}$ (textbook value: $0.393\%/\mathrm{K}$);
  - Multi-scale inverse thermal capacities $\Delta t / C_i \times 10^{-3}$: `PM (0.510) < Yoke (1.104) < Tooth (1.515) < Winding (2.223)`;
  - Loss decomposition matrix $K_{\mathrm{phys}}$ assigning highest $I_s^2$ weight to `Winding` (`0.480`) and highest $\omega^2$ / $|\omega|I_s^2$ weights to rotor `PM` (`0.172` / `0.481`).

---

## Repository Structure

```text
.
├── configs/
│   └── splits.json                # Solidified Track A & Track B profile-level splits
├── src/
│   ├── data_utils.py              # Feature engineering, TEMP_SCALE=200.0, GPU packing & metrics
│   ├── engine.py                  # ERM TBPTT trainer & strict open-loop rollout evaluator
│   ├── plot_results.py            # 300 DPI plotting utilities (tracking, bars, ablation, physics)
│   └── models/
│       ├── blackbox_gru.py        # Baseline 1: 2-layer GRU (8,964 params)
│       ├── thermal_nn.py          # Baseline 2: Fast vectorized Thermal-NN (1,832 params)
│       └── physdg_tnn.py          # PhysDG-TNN: physics loss + semi-implicit Euler + DG ablation flag
├── results/
│   ├── figures/                   # 5 high-resolution (300 DPI) plots
│   ├── ablation_table.csv         # 3-seed Mean ± Std Track B ablation summary
│   ├── baseline_metrics.csv       # Initial Track A & B baseline metrics
│   ├── step3_metrics.csv          # Extended-budget PhysDG-TNN Track B comparison
│   └── step4_all_runs.csv         # Full 18-run experiment log
├── requirements.txt
├── README.md                      # Chinese README (main)
└── README_EN.md                   # English README
```

---

## Quick Start

```bash
pip install -r requirements.txt
```

```python
import kagglehub, os, torch
from src.data_utils import load_track_datasets, downsample_dataset
from src.models.physdg_tnn import PhysDGTNN

data_dir = kagglehub.dataset_download("wkirgsn/electric-motor-temperature")
csv_path = os.path.join(data_dir, "measures_v2.csv")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tr_ds, va_ds, te_ds, meta = load_track_datasets(csv_path, "configs/splits.json", track="track_b_ood_extreme", device=device)

model = torch.jit.script(PhysDGTNN(n_u=12, n_e=2, n_x=4, hidden_size=32, dt=0.5, use_phys_semi=True).to(device))
```

*(Training uses `downsample_dataset(tr_ds, stride=16)` / `stride=8` energy-preserving block averages for fast ODE optimization, while validation/testing runs full native 2 Hz `dt_scale=1.0` open-loop rollout.)*

---

## References
- Kirchgässner, W., Wallscheid, O., & Böcker, J. (2023). *Thermal neural networks: Lumped-parameter thermal modeling with state-space machine learning*. Engineering Applications of Artificial Intelligence, 117, 105537. (`wkirgsn/thermal-nn`)
- Krueger, D., et al. (2021). *Out-of-distribution generalization via risk extrapolation (REx)*. ICML.
- Sun, B., & Saenko, K. (2016). *Deep CORAL: Correlation alignment for deep domain adaptation*. ECCV Workshops.
