# PhysDG-TNN: 面向跨工况永磁同步电机转子温度软测量的物理引导热神经网络

**简体中文** | [English](README_EN.md)

[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C.svg)](https://pytorch.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Wsxcdsd/physdg-tnn-pmsm/blob/main/demo/colab_demo.ipynb)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

面向 **永磁同步电机（PMSM）零样本跨工况温度软测量** 的超轻量灰盒神经状态空间模型（仅 **1,895 个可训练参数**），全部验证与测试均在原生 **2 Hz（$\Delta t = 0.5\text{ s}$）** 下以严格全序列开环递推（Open-Loop Rollout）执行。

---

## 项目简介

准确估计转子永磁体温度（`pm`）是防止永磁同步电机不可逆退磁的关键，但在量产高速旋转转子上直接部署有线测温传感器成本高昂且难以实现。纯数据驱动时序网络（如 GRU）在分布外（OOD）极限高负荷工况下易出现较大的峰值误差与显著的随机种子方差；而经典热神经网络（`Thermal-NN`, *EAAI 2023*）依赖有界 `tanh` 损耗 MLP 与显式欧拉积分，在极高电流/转速外推区与多时间尺度刚性热容耦合下容易发生欠外推或数值震荡。

### 核心技术设计

1. **机电损耗机理分解与铜阻温反馈**：以非负物理机理基项替代纯黑盒饱和 MLP，并耦合可学习的铜电阻正温度系数：
   $$P_{\mathrm{phys}, i} = k_{\mathrm{Cu}, i}\,I_s^2\bigl(1 + \alpha_{\mathrm{Cu}}(T_{\mathrm{winding}} - T_{\mathrm{ref}})\bigr) + k_{1, i}|\omega|U_s + k_{2, i}\omega^2 + k_{3, i}|\omega|I_s^2 + \Delta p_{\mathrm{MLP}, i}$$
2. **转速感知对流热导与无条件稳定半隐式积分**：采用无上界正值 `Softplus` 热导与线性 $|\omega|$ 对流先验，配合闭式半隐式时间步更新（无需矩阵求逆，对任意 $\Delta t / C_i$ 无条件数值稳定）：
   $$x_{i, t+1} = x_{i, t} + \frac{\frac{\Delta t}{C_i}\bigl(p_i + \sum_{j \neq i} G_{ij}(T_{j,t} - x_{i,t})\bigr)}{1 + \frac{\Delta t}{C_i}\sum_{j \neq i} G_{ij}}$$
3. **跨工况域泛化正则（`V-REx + CORAL`）**：在按物理运行区间聚类的源域 $\{D_1, D_2, D_3\}$ 上平衡各域风险，同时惩罚跨域风险方差与瓶颈特征协方差偏移。

---

## 评测协议与防泄漏物理约束

实验基于帕德博恩大学（**UPB-LEA**）公开 PMSM 台架实测数据集（[Electric Motor Temperature, `measures_v2.csv`](https://www.kaggle.com/datasets/wkirgsn/electric-motor-temperature)）：**1,330,816 行 × 13 列**，采样频率 **2 Hz（$\Delta t = 0.5\text{ s}$）**，包含 **69 条**相互独立的动态测试循环（约 184.8 小时，0 缺失值）。

所有实验严格遵守三条物理约束：
1. **严格按完整 `profile_id` 切分**：训练集、验证集、测试集在 `profile_id` 维度完全互斥（详见 [`configs/splits.json`](configs/splits.json)）。
2. **统一共享温度物理缩放**：全部 6 个温度通道（`ambient`、`coolant`、`pm`、`stator_yoke`、`stator_tooth`、`stator_winding`）统一除以同一常数 `TEMP_SCALE = 200.0`，严格保持热传导方程中的温差量纲 $T_j - T_i$；非温度输入仅使用训练集统计量做零点保持 Max-Abs 归一化。
3. **原生 2 Hz 全序列开环递推**：验证与测试仅在 $t = 0$ 使用初始温度状态初始化一次，随后整条序列完全自回归递推至结束，严禁喂入任何 $t > 0$ 的真实目标温度标签。

### 双轨划分基准
- **Track A（标准对齐基准）**：对齐 `wkirgsn/thermal-nn` 经典测试集 `[60, 62, 74]`；验证集 `[58, 65, 71, 72]`；训练集 62 条。
- **Track B（极限跨工况 OOD 基准）**：留出动态负载与温升最剧烈的 **Top 8 极限工况** `[23, 24, 26, 27, 29, 31, 51, 55]`（平均转速 `3592 rpm`、RMS 电流 `173.6 A`、峰值 `pm` 均值 `97.5 °C`、单条最高 `113.6 °C`）；其余 56 条训练工况经 K-Means（$K=3$）聚为 3 个物理源域（`D1` 温和稳态巡航、`D2` 低速大扭矩、`D3` 高动态变水温启停），分层验证集为 `[12, 21, 41, 76, 81]`。

---

## 实验结果（原生 2 Hz 全序列开环评测，单位：°C）

### Track B：公平 3 种子消融实验（`Mean ± Std`，种子 `[42, 2025, 2026]`）

所有热网络消融配置共享完全相同的训练预算（`35 ep` 能量守恒块平均 `dt=8.0s` $\to$ `10 ep` `dt=4.0s`，`Adam lr=2e-2` 余弦退火），最终统一在原生 **2 Hz（`dt=0.5s`）** 下评估。

| 模型 / 配置 | 有效参数量 | `pm` RMSE (°C) | `pm` MAE (°C) | `pm` MSE (°C²) | `pm` MaxAE (°C) | 4 节点 RMSE (°C) | 4 节点 MaxAE (°C) | 绕组 MaxAE (°C) | Jerk |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BlackBox-GRU`（80 ep, 2 Hz） | 8,964 | 3.446 ± 0.775 | 2.572 | 12.275 | 12.970 ± 1.654 | 2.269 | 13.813 | 15.469 | 0.03359 |
| `Base_ThermalNN`（`EAAI 2023`） | 1,832\* | 3.344 ± 0.192 | 2.621 | 11.210 | 10.678 ± 0.849 | 2.502 | 10.190 | 15.340 | **0.03250** |
| **`PhysSemi_Only`**（仅机制一） | **1,895** | **2.997 ± 0.479** | **2.318** | **9.132** | 10.723 ± 1.264 | 2.301 | 8.252 | 9.579 | 0.03256 |
| `DG_Only`（仅机制二） | 1,832\* | 3.641 ± 0.189 | 2.911 | 13.277 | **9.507 ± 2.358** | 2.755 | 9.334 | 14.390 | 0.03252 |
| **`Full_PhysDG_TNN`**（一 + 二） | **1,895** | 3.367 ± 0.428 | 2.541 | 11.459 | 11.951 ± 1.402 | **2.203** | **7.782** | **7.542** | 0.03256 |

*\*统一消融类中未激活的物理先验参数不参与前向图计算，实际有效参数量为 1,832。*

- **充分精调补充实验（`80 ep`, `s8 → s4`, `seed=42`）**：`Full_PhysDG_TNN` 进一步达到 **`pm RMSE = 2.675 °C`**、**`pm MaxAE = 9.967 °C`**、**`4 节点 RMSE = 1.689 °C`**、**`4 节点 MaxAE = 6.677 °C`**、**绕组 `MaxAE = 6.85 °C`**。

### Track A：标准对齐基准（`seed=42`，原生 2 Hz）

| 模型 | 有效参数量 | `pm` RMSE (°C) | `pm` MAE (°C) | `pm` MaxAE (°C) | 4 节点 RMSE (°C) | 4 节点 MaxAE (°C) | 绕组 MaxAE (°C) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BlackBox-GRU` | 8,964 | **1.923** | **1.516** | 25.855 | **1.488** | 26.532 | 39.800 |
| `Base_ThermalNN` | 1,832 | 2.061 | 1.521 | 6.865 | 1.901 | 6.507 | 8.125 |
| **`PhysDG-TNN`** | **1,895** | 2.464 | 2.074 | **6.681** | **1.760** | **6.053** | **6.985** |

---

## 实验可视化

### 1. 极限未见工况长序列开环跟踪与残差对比
![极限高温热浸透工况 Profile 24 跟踪与残差](results/figures/fig1_tracking_profile_24.png)
![剧烈变载启停工况 Profile 51 跟踪与残差](results/figures/fig1_tracking_profile_51.png)

### 2. Top 8 极限工况逐 Profile `RMSE` 与 `MaxAE` 对比
![Top 8 极限工况逐 Profile 对比](results/figures/fig2_per_profile_comparison.png)

### 3. 公平 3 种子消融实验各组件贡献对比（`Mean ± Std`）
![公平 3 种子消融实验贡献对比](results/figures/fig3_ablation_contribution.png)

### 4. 白盒物理可解释性（热导矩阵、损耗分解、多尺度热容与 $\alpha_{\mathrm{Cu}}$）
![物理热网络可解释性分析](results/figures/fig4_physics_interpretability.png)

### 5. MCU 端侧混合精度量化与零依赖 C99 部署
详见 [`deploy/README.md`](deploy/README.md) 与 [`deploy/c_inference/`](deploy/c_inference/)（含零 `malloc` ANSI C99 `FP32` / `INT8` 实现）。在全部 **132,911 步（原生 2 Hz）** 极限测试集上，`INT8-W8A16 (Q12 + FP32 state)` 仅占用 **`2.17 KB` Flash（较 `BlackBox-GRU` 压缩 `16.1×`）**、**`1,900 MACs/步`（压缩 `4.39×`）**、**`216 B` 临时 RAM**，且精度保持 **`2.561 °C`（$\Delta = -0.004$ °C 零损失）**。

![混合精度量化帕累托前沿与状态累加下溢修复](deploy/fig5_quantization_pareto.png)

### 6. 主动热降额（Active Thermal Derating）控制闭环仿真
详见 [`control/README.md`](control/README.md)。将 **`INT8-W8A16`（`2.17 KB`）** 观测器直接接入转矩/电流限幅闭环（`88~98 °C` 线性平滑降额）：在 `P24` 极限高温工况下将 `>100 °C` 危险时长从 **`46.77 min` 降至 `0.00 min`** 且转矩保持率达 **`80.10%`**（较静态 75% 限流 **`+5.1%`**）；在 `P27` 长时耐久工况下消除 **`21.89 min`** 超温危险并保留高达 **`97.21%`** 转矩吞吐（较静态限流 **`+22.2%`**），闭环内 `INT8` 观测误差仅 **`0.008~0.011 °C`**。

![主动热降额控制闭环仿真](control/fig6_thermal_derating_loop.png)

---

## 核心发现与物理可解释性

- **物理先验优于盲目通用 DG**：`PhysSemi_Only` 在公平预算下取得最低转子 `pm` RMSE（`2.997 °C`，较 `Base_ThermalNN` 降低 `10.4%`，较 `BlackBox-GRU` 降低 `13.0%`）；直接对饱和 `tanh` 黑盒施加 `V-REx + CORAL`（`DG_Only`）反而劣化至 `3.641 °C`。
- **系统级峰值误差抑制**：`Full_PhysDG_TNN` 取得最佳 4 节点 RMSE（`2.203 °C`）、最佳 4 节点 MaxAE（`7.782 °C`，较 `GRU` 降低 `43.7%`），并将定子绕组峰值误差压至 `7.542 °C`（较基线减半）。
- **端到端自发辨识物理参数**：
  - 铜电阻正温度系数 $\alpha_{\mathrm{Cu}} = 0.359\%/\mathrm{K}$（纯铜理论参考值：$0.393\%/\mathrm{K}$）；
  - 多尺度逆热容 $\Delta t / C_i \times 10^{-3}$：`PM (0.510) < Yoke (1.104) < Tooth (1.515) < Winding (2.223)`；
  - 损耗分解矩阵 $K_{\mathrm{phys}}$ 在 `Winding` 上给出最高 $I_s^2$ 铜耗权重（`0.480`），在转子 `PM` 上给出最高 $\omega^2$ / $|\omega|I_s^2$ 涡流与谐波损耗权重（`0.172` / `0.481`）。

---

## 仓库目录结构

```text
.
├── configs/
│   └── splits.json                # 固化的 Track A 与 Track B profile_id 划分配置
├── src/
│   ├── data_utils.py              # 物理特征构建、TEMP_SCALE=200.0、GPU 打包与评测指标
│   ├── engine.py                  # ERM TBPTT 训练与严格开环递推评测引擎
│   ├── plot_results.py            # 300 DPI 论文级绘图脚本
│   └── models/
│       ├── blackbox_gru.py        # Baseline 1: 2 层 GRU（8,964 参数）
│       ├── thermal_nn.py          # Baseline 2: 向量化 Thermal-NN（1,832 参数）
│       └── physdg_tnn.py          # PhysDG-TNN: 机理损耗分解 + 半隐式积分 + DG 消融开关
├── results/
│   ├── figures/                   # 5 张 300 DPI 实验与可解释性图表
│   ├── ablation_table.csv         # Track B 3 种子公平消融汇总表
│   ├── baseline_metrics.csv       # Track A 与 B 初始基线结果
│   ├── step3_metrics.csv          # 充分精调 PhysDG-TNN 对比结果
│   └── step4_all_runs.csv         # 全部 18 组运行明细日志
├── requirements.txt
├── README.md                      # 中文说明文档（主界面）
└── README_EN.md                   # English documentation
```

---

## 快速开始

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
tr_ds, va_ds, te_ds, meta = load_track_datasets(
    csv_path, "configs/splits.json", track="track_b_ood_extreme", device=device
)

model = torch.jit.script(
    PhysDGTNN(n_u=12, n_e=2, n_x=4, hidden_size=32, dt=0.5, use_phys_semi=True).to(device)
)
```

*训练阶段可使用 `downsample_dataset(tr_ds, stride=16)` / `stride=8` 进行能量守恒块平均加速，验证与测试严格在原生 2 Hz（`dt_scale=1.0`）下执行全序列开环递推。*

---

## 参考文献
- Kirchgässner, W., Wallscheid, O., & Böcker, J. (2023). *Thermal neural networks: Lumped-parameter thermal modeling with state-space machine learning*. Engineering Applications of Artificial Intelligence, 117, 105537. (`wkirgsn/thermal-nn`)
- Krueger, D., et al. (2021). *Out-of-distribution generalization via risk extrapolation (REx)*. ICML.
- Sun, B., & Saenko, K. (2016). *Deep CORAL: Correlation alignment for deep domain adaptation*. ECCV Workshops.
