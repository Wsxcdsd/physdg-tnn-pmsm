# Closed-Loop Active Thermal Derating Control Simulation

**简体中文** | [Back to main README](../README.md)

本目录演示如何将 **MCU 级混合精度软测量观测器（`INT8-W8A16 Q12 + FP32 state`, 2.17 KB Flash, 1,900 MACs/步）** 直接接入 **PMSM 主动热降额（Active Thermal Derating）控制闭环**，在无转子温度传感器条件下兼顾**防退磁安全红线（`100 °C`）**与**最大转矩输出利用率**。

## 1. 控制律设计
当软测量估计的转子永磁体温度 $\hat{T}_{\mathrm{pm}}$ 低于起始降额阈值 $T_{\mathrm{start}} = 88\,^\circ\mathrm{C}$ 时输出 100% 满额电流指令；进入保护区间后按线性斜率平滑限流，并配合一阶滤波模拟真实逆变器转矩斜坡约束：

$$s(\hat{T}_{\mathrm{pm}}) = \mathrm{clip}\!\left(1 - (1 - s_{\min})\frac{\hat{T}_{\mathrm{pm}} - T_{\mathrm{start}}}{T_{\mathrm{limit}} - T_{\mathrm{start}}},\; s_{\min},\; 1.0\right), \quad T_{\mathrm{start}}=88\,^\circ\mathrm{C},\; T_{\mathrm{limit}}=98\,^\circ\mathrm{C},\; s_{\min}=0.30$$

## 2. 闭环仿真结果（原生 2 Hz，`dt = 0.5 s`）

| 极限工况 | 控制策略 | 转子峰值 `pm` (°C) | 超 100 °C 危险时长 (min) | 平均转矩保持率 (%) | INT8 观测器 vs 对象 RMSE (°C) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **P24**（125 min, 5,495 rpm） | 无保护（100% 指令） | 111.05 | **46.77** | 100.00 | 0.0082 |
| **P24**（125 min, 5,495 rpm） | 静态固定限流（75%） | 94.24 | 0.00 | 75.00 | 0.0061 |
| **P24**（125 min, 5,495 rpm） | **主动热降额（INT8 软测量）** | **92.21** | **0.00** | **80.10（+5.1%）** | **0.0080** |
| **P27**（295 min, 耐久重载） | 无保护（100% 指令） | 108.66 | **21.89** | 100.00 | 0.0109 |
| **P27**（295 min, 耐久重载） | 静态固定限流（75%） | 91.73 | 0.00 | 75.00 | 0.0089 |
| **P27**（295 min, 耐久重载） | **主动热降额（INT8 软测量）** | **92.05** | **0.00** | **97.21（+22.2%）** | **0.0111** |

![主动热降额闭环仿真](fig6_thermal_derating_loop.png)

## 3. 异构被控对象（Heterogeneous Plant）交叉验证
为排除“同源观测器与被控对象自证（inverse crime）”偏差，[`heterogeneous_plant_validation.py`](heterogeneous_plant_validation.py) 使用同一套 **`2.17 KB INT8-W8A16`** 观测器分别闭环控制三类不同结构/参数的电机热对象（同源 `FP32 PhysSemi`、跨参数 `FullPhysDG` 及完全异构的 **`8,964` 参数 2 层 `BlackBox-GRU` Plant**，详见 [`heterogeneous_derating_metrics.csv`](heterogeneous_derating_metrics.csv)）：

| 工况 | 被控 Plant 架构 | 无保护峰值 / 超温 | 静态 75% 峰值 / 出力 | **主动 INT8 降额峰值 / 超温 / 出力** |
| :--- | :--- | :---: | :---: | :---: |
| **P24**（125 min） | `Homogeneous_FP32_PhysSemi` | 111.05 °C / 46.77 min | 94.24 °C / 75.00% | **92.21 °C / 0.00 min / 80.10%** |
| **P24**（125 min） | `CrossParam_FP32_FullPhysDG` | 108.41 °C / 43.42 min | 88.37 °C / 75.00% | **89.07 °C / 0.00 min / 80.10%** |
| **P24**（125 min） | **`Heterogeneous_BlackBoxGRU`** | 106.53 °C / 45.24 min | 98.77 °C / 75.00% | **97.70 °C / 0.00 min / 80.10%** |
| **P27**（295 min） | `Homogeneous_FP32_PhysSemi` | 108.66 °C / 21.89 min | 91.73 °C / 75.00% | **92.05 °C / 0.00 min / 97.21%** |
| **P27**（295 min） | `CrossParam_FP32_FullPhysDG` | 105.52 °C / 17.66 min | 85.68 °C / 75.00% | **89.01 °C / 0.00 min / 97.21%** |
| **P27**（295 min） | **`Heterogeneous_BlackBoxGRU`** | 103.69 °C / 17.54 min | 96.30 °C / 75.00% | **95.96 °C / 0.00 min / 97.21%** |

→ 在全部 6 组跨架构/跨参数闭环测试中，**超温时长均严格归零（`0.00 min`）**，且在异构 `BlackBox-GRU` Plant 上峰值温度低于静态 75% 限流的同时分别多释放 **`+5.1%`（P24）** 与 **`+22.2%`（P27）** 转矩吞吐。

![异构 Plant 闭环交叉验证](fig9_heterogeneous_plant_derating.png)

## 4. 运行与 Simulink 集成说明
```bash
python control/thermal_derating_sim.py
python control/heterogeneous_plant_validation.py
```
- `control/thermal_derating_sim.py` 可直接以 `deploy/c_inference/physsemi_tnn.c` 的 `physsemi_step_int8()` 封装为 **MATLAB/Simulink S-Function** 或嵌入式 FOC 电流环热保护子任务（控制周期 500 ms，无需动态内存分配）。
