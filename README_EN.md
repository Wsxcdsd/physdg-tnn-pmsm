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
3. **Scale-Normalized Cross-Regime Domain Generalization (`Std-REx`)**: Resolves the $1/\mathrm{TEMP\_SCALE}^4$ variance collapse of naive V-REx by penalizing the unit-consistent cross-domain risk standard deviation $\lambda\sqrt{\mathrm{Var}_d(\mathcal{L}_d) + \varepsilon}$ across physically clustered source regimes $\{D_1, D_2, D_3\}$, jointly improving rotor accuracy and multi-node peak safety at $\lambda = 0.02$.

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

### Track B: Controlled 5-Seed Multi-Architecture Benchmark & Ablation (`Mean ± Std`, seeds `[42, 2025, 2026, 7, 1024]`)

All LPTN variants share the exact same training budget (`35 ep` anti-aliased `dt=8.0s` $\to$ `10 ep` `dt=4.0s`, `Adam lr=2e-2`), while all black-box baselines are carefully tuned (`BlackBox-LSTM` with `+2.0` forget-gate bias & `tbptt=512, 120 ep`; `BlackBox-TCN` with 7 strictly causal dilated blocks `dilations=[1..1024]`, `62.6-min` receptive field & `160 ep`) and evaluated at native **2 Hz (`dt=0.5s`)** (full logs in [`results/step_a/`](results/step_a/) and [`results/step_b/`](results/step_b/)).

| Model / Variant | Active Params | `pm` RMSE (°C) | `pm` MAE (°C) | `pm` MaxAE (°C) | 4-Node RMSE (°C) | 4-Node MaxAE (°C) | Winding MaxAE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BlackBox-GRU` (2-layer, 80 ep) | 8,964 | 3.138 ± 0.706 | 2.340 | 15.479 ± 7.887 | 2.145 ± 0.495 | 15.368 | 14.245 |
| `BlackBox-LSTM` (2-layer, `b_f=+2`) | 9,220 | 4.287 ± 0.722 | 3.182 | 20.334 ± 6.077 | 3.018 ± 0.379 | 20.246 | 27.509 |
| `BlackBox-TCN` (causal 62.6-min RF) | 8,754 | 4.477 ± 0.758 | 3.321 | 17.477 ± 1.515 | 2.308 ± 0.321 | 11.635 | 12.047 |
| `Base_ThermalNN` (`EAAI 2023`) | 1,832\* | 3.590 ± 0.375 | 2.877 | 10.398 ± 0.714 | 2.620 ± 0.215 | 9.992 | 15.051 |
| `PhysSemi_Only` (Contrib. 1) | 1,895 | 2.979 ± 0.340 | 2.273 | 10.020 ± 1.405 | 2.183 ± 0.236 | 7.986 | 9.337 |
| `DG_Only` (Contrib. 2 only) | 1,832\* | 3.717 ± 0.170 | 2.970 | 9.965 ± 1.893 | 2.791 ± 0.085 | 9.624 | 14.997 |
| `Full_PhysDG_TNN` (Legacy `λ=0.25`) | 1,895 | 3.383 ± 0.323 | 2.584 | 11.332 ± 1.333 | 2.198 ± 0.109 | 7.717 | **7.698** |
| **`PhysDG-StdREx` (Tuned `λ=0.02`)** | **1,895** | **2.869 ± 0.433** | **2.203** | **9.590 ± 1.434** | **2.097 ± 0.262** | **7.568** | 8.542 |

*\*In the unified ablation class, inactive physics parameters are excluded from the forward graph; effective active parameter count is 1,832.*

- **Paired statistical significance ([`significance_tests.csv`](results/step_a/significance_tests.csv) / [`significance_vs_lstm_tcn.csv`](results/step_b/significance_vs_lstm_tcn.csv))**:
  - vs `Base_ThermalNN`: `n=40` `pm RMSE` `-0.715 °C` (Wilcoxon $p = 0.00051$); `n=5` `4-Node MaxAE` `-2.424 °C` ($p = 0.00059$), `Winding MaxAE` `-6.508 °C` ($p = 0.00008$).
  - vs `BlackBox-GRU`: `n=40` `pm MaxAE` `-6.738 °C` (Wilcoxon $p < 10^{-6}$); `n=5` `4-Node MaxAE` `-7.800 °C` ($p = 0.010$).
  - vs `BlackBox-LSTM`: `n=5` `pm RMSE` `-1.418 °C` ($p = 0.015$), `pm MaxAE` `-10.744 °C` ($p = 0.023$), `4-Node MaxAE` `-12.678 °C` ($p = 0.00021$); `n=40` Wilcoxon `pm RMSE` $p = 7.2\times 10^{-5}$.
  - vs `BlackBox-TCN`: `n=5` `pm RMSE` `-1.609 °C` ($p = 0.0095$), `pm MaxAE` `-7.887 °C` ($p = 0.0032$); `n=40` Wilcoxon `pm RMSE` $p = 0.0026$, `pm MaxAE` $p = 0.00015$.
  - vs `PhysSemi_Only`: `n=40` `pm RMSE` `-0.094 °C` ($p = 0.015$) and `pm MaxAE` `-0.249 °C` (Wilcoxon $p = 8\times 10^{-6}$).
- **Extended fine-tuning (`80 ep`, `s8 → s4`, `seed=42`)**: `Full_PhysDG_TNN` reaches **`pm RMSE = 2.675 °C`**, **`pm MaxAE = 9.967 °C`**, **`4-Node RMSE = 1.689 °C`**, **`4-Node MaxAE = 6.677 °C`**, and **`stator_winding MaxAE = 6.85 °C`**.

### Track A: Standard Alignment (`seed=42`, exact 2 Hz)

| Model | Active Params | `pm` RMSE (°C) | `pm` MAE (°C) | `pm` MaxAE (°C) | 4-Node RMSE (°C) | 4-Node MaxAE (°C) | Winding MaxAE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BlackBox-GRU` | 8,964 | **1.923** | **1.516** | 25.855 | **1.488** | 26.532 | 39.800 |
| `BlackBox-LSTM` | 9,220 | 2.083 | 1.623 | 53.209 | 2.369 | 44.751 | 47.650 |
| `BlackBox-TCN` (62.6-min RF) | 8,754 | 2.649 | 2.170 | 10.667 | 1.872 | 10.462 | 9.213 |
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

### 7. `Std-REx` Sensitivity, 5-Seed Significance & Leave-One-Domain-Out (`D1 / D2 / D3`) Evaluation
- **`Std-REx` sweep** ([`vrex_sweep.csv`](results/step_a/vrex_sweep.csv)): Exhibits a textbook U-shaped curve across `λ ∈ {0.00, 0.02, 0.05, 0.10, 0.25}`, with `λ=0.02` simultaneously improving all metrics over `PhysSemi_Only` (`pm RMSE 2.572 → 2.541 °C`, `4-Node RMSE 2.039 → 2.007 °C`), while `λ ≥ 0.25` triggers over-regularization (`3.712 °C`).
- **Leave-One-Domain-Out (LODO)** ([`lodo_results.csv`](results/step_a/lodo_results.csv)): On held-out `D1` (steady cruise), `D2` (low-speed high-torque), and `D3` (high-transient warm-coolant), `BlackBox-GRU` suffers severe peak blowups (`pm MaxAE = 51.42 / 36.74 / 47.57 °C`, `winding MaxAE = 68.99 °C`). `PhysDG-StdREx (λ=0.02)` achieves the best overall performance on `D3` (`pm RMSE 2.291 °C`, `MaxAE 10.93 °C`, `4-Node RMSE 1.730 °C`, `winding MaxAE 9.10 °C`) and best 4-node accuracy (`2.335 °C`) & winding bound (`11.84 °C`) on `D2`.

![Std-REx Sweep, 5-Seed Ablation and LODO Evaluation](results/figures/fig7_vrex_lodo_5seed.png)

### 8. 5-Seed Sensor Drift & Current Noise Robustness Sweep
See [`robustness_summary.csv`](results/step_a/robustness_summary.csv) (25 trained models × 13 physically consistent fault scenarios = 325 full 2 Hz open-loop rollouts):
- **Coolant temperature drift (`-10 °C` to `+10 °C`)**: `PhysDG-StdREx (λ=0.02)` remains the top performer across `-5/-2/+2/+5/+10 °C` and combined stress (`coolant +5 °C & current 5%`: `3.595 °C` vs `GRU 3.945 °C` / `Base 4.364 °C`).
- **Phase current measurement noise (`1% / 5% / 10%`, consistently recomputing `i_s, i_s^2, p_elec`)**: Thermal-capacitance ODE integration naturally acts as a physical low-pass filter, limiting degradation to **`≤ +0.068 °C`** even under `10%` Gaussian phase current noise (`2.869 → 2.936 °C`).
- **Ambient boundary bias diagnostic (`ambient ±10 °C`)**: Perturbing ambient temperature reveals that unconstrained ambient-edge conductance priors cause `+3.5–4.0 °C` sensitivity under `±10 °C` ambient faults, motivating tighter upper bounds on housing-to-ambient natural convection edges in liquid-cooled drives.

![5-Seed Sensor Drift and Current Noise Robustness](results/figures/fig8_sensor_robustness.png)

### 9. Heterogeneous-Plant Closed-Loop Verification, Multi-Architecture Pareto & Native C99 / ONNX Benchmark
- **Heterogeneous-plant cross-verification** ([`control/heterogeneous_derating_metrics.csv`](control/heterogeneous_derating_metrics.csv)): Controlling an independent **`8,964`-param `BlackBox-GRU` plant** with the same `2.17 KB INT8-W8A16` observer maintains **`0.00 min` over-temperature** (`97.70 °C / 95.96 °C`, cooler than the static 75% cap) while delivering **`+5.1%` (P24)** and **`+22.2%` (P27)** higher torque retention.
- **Native C99 & ONNXRuntime latency** ([`deploy/c99_onnx_benchmark.json`](deploy/c99_onnx_benchmark.json)): Compiled with `gcc 13.3 -O3 -std=c99` on Intel Xeon 2.00 GHz, single-step latency reaches **`5.18 µs` (FP32) / `6.97 µs` (INT8)** (`299× / 222×` faster than PyTorch CPU, ELF `.bss = 0 B`, `0.022 °C` drift over 100,000 steps). The exported `14.25 KB` ONNX model achieves **`0.000 °C`** numerical parity and **`217.4 µs`** single-step `ONNXRuntime` latency.

![Heterogeneous-Plant Closed-Loop Verification](control/fig9_heterogeneous_plant_derating.png)
![6-Architecture Pareto Frontier, LODO Safety Bound and Measured C99/ONNX Speed](results/figures/fig10_baselines_and_c99_bench.png)

---

## Key Takeaways & Learned Physical Parameters
- **Physics decomposition + scale-normalized `Std-REx (λ=0.02)` leads across all primary and system metrics**: Across 5 seeds, `PhysDG-StdREx (λ=0.02)` delivers the lowest `pm RMSE` (**`2.869 °C`**, `-20.1%` vs `Base_ThermalNN` with Wilcoxon $p=0.00051$, `-8.6%` vs `BlackBox-GRU`), lowest `pm MaxAE` (**`9.590 °C`**, `-38.0%` vs `GRU`), lowest `4-Node RMSE` (**`2.097 °C`**), and lowest `4-Node MaxAE` (**`7.568 °C`**, `-50.8%` vs `GRU`).
- **Generic DG without physical inductive bias underfits**: Applying `V-REx + CORAL` directly to a saturating black-box MLP (`DG_Only`) degrades 5-seed `pm RMSE` to `3.717 °C`.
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
├── scripts/
│   ├── run_step_a.py              # Std-REx sweep, 5-seed expansion, LODO & sensor robustness runner
│   └── plot_step_a.py             # 300 DPI extended evaluation figure generator (fig7 / fig8)
├── deploy/                        # MCU mixed-precision quantization Pareto benchmark & pure-C99 library
├── control/                       # Closed-loop active thermal derating control simulation (INT8 observer)
├── demo/                          # Zero-Drive 1-click Colab & Gradio digital-twin dashboard
├── results/
│   ├── figures/                   # 7 high-resolution (300 DPI) evaluation & interpretability plots
│   ├── step_a/                    # Std-REx sweep, 5-seed ablation, LODO, robustness & significance CSVs
│   ├── ablation_table.csv         # Initial 3-seed Track B ablation summary
│   ├── baseline_metrics.csv       # Initial Track A & B baseline metrics
│   ├── step3_metrics.csv          # Extended-budget PhysDG-TNN Track B comparison
│   └── step4_all_runs.csv         # Initial 18-run experiment log
├── requirements.txt
├── LICENSE                        # MIT License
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
