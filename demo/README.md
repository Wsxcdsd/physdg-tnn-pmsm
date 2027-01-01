# Interactive PMSM Thermal Digital-Twin Demo (`Gradio`)

**简体中文** | [Back to main README](../README.md)

基于 **PhysSemi-TNN（1,895 参数 / 2.17 KB INT8 Flash）** 的纯 CPU 交互式数字孪生看板，支持在 **Google Colab（免网盘、零 GPU 消耗、一键生成公网分享链接）**、本地 PC 与 HuggingFace Spaces 上直接运行。

## 核心交互功能
1. **8 条极限未见工况（Track B）切换**：涵盖高温热浸透（`P24`, `113.6 °C`）、最大 RMS 电流（`P26`, `188.7 A`）与最剧烈变载启停（`P51`, `87 rpm/s`）。
2. **MCU 部署精度实时切换与下溢对照**：一键切换 `FP32` / `FP16 + FP32 state` / `INT8-W8A32` / `INT8-W8A16 (Q12 + FP32 state)`，并可叠加 **朴素 FP16 状态累加下溢失效曲线** 直观对比修复效果。
3. **过温退磁阈值滑块**：实时标红超温区域，统计真实超温时长与软测量告警时长。
4. **传感器故障/噪声注入**：支持注入冷却液测温零偏（`-10 ~ +10 °C`）与定子电流噪声（`0 ~ 15%`），实时观察 2 Hz 全序列开环抗扰动表现。

## 方式 A：Google Colab 零配置一键启动（推荐）
点击 [`colab_demo.ipynb`](colab_demo.ipynb) 或主页顶部 `Open In Colab` 徽章，直接运行第一个单元格即可自动拉取公开数据集并生成公网链接（`https://*.gradio.live`），**无需挂载个人 Google Drive，仅需免费 CPU 运行时**。

Notebook 第二个可选单元格还提供 `gcc -O3 -std=c99` 一键编译运行 `deploy/c_inference/` 的实测基准命令。

## 方式 B：本地启动
```bash
pip install gradio kagglehub
python demo/app.py
```
*(若本地未放置 `trackb_test_gt.npz`，程序会自动通过 `kagglehub` 下载公开数据集并在 `demo/` 下构建缓存。)*
