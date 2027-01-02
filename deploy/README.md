# MCU Deployment, Mixed-Precision Quantization & Pure-C99 Inference

**简体中文** | [Back to main README](../README.md)

本目录提供面向微控制器（STM32 / TI C2000 DSP 等）的 **PhysSemi-TNN 单步推理导出、FP32/FP16/INT8 量化基准评测与零依赖 ANSI C99 推理代码**，全部指标均在 **Track B 极限未见测试集（8 条工况、132,911 步、原生 2 Hz 全序列开环递推）** 上实测获得。

---

## 1. 量化与混合精度评测总表

| 模型 | 精度方案 | 参数量 | 权重 Flash (KB) | 临时 RAM (B) | MACs/步 | `pm` RMSE (°C) | $\Delta$RMSE (°C) | `pm` MaxAE (°C) | 4 节点 RMSE (°C) | 绕组 MaxAE (°C) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BlackBox-GRU` | FP32 | 8,964 | 35.02 | 672 | 8,344 | 2.579 | — | 13.395 | 1.684 | 20.456 |
| `PhysSemi-TNN` | **FP32** | 1,895 | 7.40 | 416 | **1,900** | 2.565 | +0.000 | 9.499 | 2.030 | 8.716 |
| `PhysSemi-TNN` | FP16（朴素全半精度） | 1,895 | 3.70 | 208 | 1,900 | 18.151 | **+15.586** | 36.361 | 9.519 | 22.552 |
| `PhysSemi-TNN` | **FP16 + FP32 状态累加** | 1,895 | 3.70 | 216 | 1,900 | **2.566** | **+0.001** | 9.505 | 2.030 | 8.713 |
| `PhysSemi-TNN` | **INT8-W8A32（per-row）** | 1,895 | **2.66** | 416 | 1,900 | **2.561** | **-0.004** | **9.486** | 2.030 | 8.695 |
| `PhysSemi-TNN` | **INT8-W8A32（per-tensor）** | 1,895 | **2.36** | 416 | 1,900 | **2.561** | **-0.005** | 9.543 | 2.031 | 8.735 |
| `PhysSemi-TNN` | INT8-W8A16（朴素 Q12） | 1,895 | 2.17 | 208 | 1,900 | 18.147 | **+15.582** | 36.647 | 9.964 | 17.180 |
| `PhysSemi-TNN` | **INT8-W8A16（Q12 + FP32 状态）** | 1,895 | **2.17** | **216** | **1,900** | **2.561** | **-0.004** | **9.485** | 2.031 | **8.691** |

- **实测推理延迟与内存开销（`gcc 13.3.0 -O3 -std=c99`，Intel Xeon 2.00 GHz，5 轮 × 100,000 步中位数，详见 [`c99_onnx_benchmark.json`](c99_onnx_benchmark.json)）**：
  - **纯 C99 `FP32`**：**`5.182 µs/步`**（较 Colab PyTorch CPU `1,549.5 µs` 提速 **`299×`**，较 2 Hz 周期快 **`96,488×`**）；
  - **纯 C99 `INT8-W8A16`**：**`6.968 µs/步`**（较 PyTorch CPU 提速 **`222×`**，连续递推 100,000 步与 FP32 偏差仅 **`0.022 °C`**）；
  - **ELF 目标段尺寸（`size physsemi_tnn.o`，含双内核 + 双份权重）**：`.text = 16,567 B`，**`.data = 0 B`**，**`.bss = 0 B`**（零静态 RAM、零堆分配）；
  - **ONNX 导出（`14.25 KB`）**：与 PyTorch 数值偏差 **`0.000000 °C`**，`ONNXRuntime 1.32.0` 单线程 CPU 延迟 **`217.38 µs/步`**（提速 `7.1×`）。
- **权重存储压缩**：最优混合精度方案 `INT8-W8A16 (FP32 state)` 权重仅 **`2.17 KB`**（较 FP32 压缩 **`3.4×`**，较 `BlackBox-GRU` 压缩 **`16.1×`**），**MACs/步** 仅 **`1,900`（较 GRU 压缩 `4.39×`）**，且 132,911 步开环精度**零损失**（`-0.004 °C`）。

---

## 2. 关键发现：长序列 ODE 状态累加下溢与混合精度修复

![量化帕累托前沿与 ODE 状态累加下溢修复对比](fig5_quantization_pareto.png)

在 $\Delta t = 0.5\text{ s}$ 的连续时间热微分递推中，转子永磁体单步温升增量通常仅 $\Delta x \approx 10^{-4}$（归一化温度空间，约 `0.02 °C/步`）。当采用**朴素 FP16**（在 $x \approx 0.4$ 处 ULP 间距为 $2^{-12} \approx 2.44 \times 10^{-4}$）或**朴素 Q12 定点**（LSB 为 $1/4096 \approx 2.44 \times 10^{-4}$）直接更新状态 $x_{t+1} = x_t + \Delta x$ 时，大量缓变温升步长被舍入为零，导致 35,361 步开环积分严重停滞（`pm RMSE` 劣化至 `18.15 °C`）。

**修复方案**：仅将 **4 维热状态累加器 `x` 保留为 FP32（额外仅增加 16 字节 RAM）**，权重与其余激活维持 `FP16 / INT8 / Q12`，即可将误差瞬间恢复至 **`2.561 °C`（`Δ = -0.004 °C`）**，在极端存储受限 MCU 上实现无损部署。

---

## 3. 目录说明与 C99 编译自检

```text
deploy/
├── export_and_quantize.py       # 单步折叠导出、量化基准评测与 C99 代码生成器
├── benchmark_results.csv        # 完整量化对比表
├── benchmark_meta.json          # 时延、MACs 与归一化缩放参数
├── c99_onnx_benchmark.json      # gcc -O3 原生 C99 ELF/时延与 ONNXRuntime 实测报告
├── fig5_quantization_pareto.png # 300 DPI 帕累托前沿与状态累加下溢修复图
├── models/
│   └── physsemi_step_fp32.pt    # 预折叠 TorchScript 单步部署模型 (16.99 KB)
└── c_inference/
    ├── physsemi_tnn_weights.h   # 自动生成的 FP32 与 INT8 权重及缩放常数
    ├── physsemi_tnn.h           # 零动态内存分配 C99 头文件 API
    ├── physsemi_tnn.c           # 零依赖 ANSI C99 FP32 / INT8 单步推理实现
    └── test_c_inference.c       # 独立基准自检程序
```

### 本地或交叉编译自检 C99 推理代码
```bash
gcc -O3 -std=c99 deploy/c_inference/physsemi_tnn.c deploy/c_inference/test_c_inference.c -lm -o test_ptnn
./test_ptnn
```

*(注：`physsemi_step_fp32.onnx` 可在安装 `onnx` 的环境中直接运行 `python deploy/export_and_quantize.py` 自动导出。)*
