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

## 3. 运行与 Simulink 集成说明
```bash
python control/thermal_derating_sim.py
```
- `control/thermal_derating_sim.py` 可直接以 `deploy/c_inference/physsemi_tnn.c` 的 `physsemi_step_int8()` 封装为 **MATLAB/Simulink S-Function** 或嵌入式 FOC 电流环热保护子任务（控制周期 500 ms，无需动态内存分配）。
