# Interactive PMSM Thermal Digital-Twin Demo (`Gradio`)

**简体中文** | [Back to main README](../README.md)

基于 **PhysSemi-TNN（1,895 参数 / 2.17 KB INT8 Flash）** 的纯 CPU 交互式数字孪生看板，支持在 **Google Colab（零 GPU 消耗 + 公网分享链接）**、本地 PC 与 HuggingFace Spaces 上一键运行。

## 核心交互功能
1. **8 条极限未见工况（Track B）切换**：涵盖高温热浸透（`P24`, `113.6 °C`）、最大 RMS 电流（`P26`, `188.7 A`）与最剧烈变载启停（`P51`, `87 rpm/s`）。
2. **MCU 部署精度实时切换与下溢对照**：一键切换 `FP32` / `FP16 + FP32 state` / `INT8-W8A32` / `INT8-W8A16 (Q12 + FP32 state)`，并可叠加 **朴素 FP16 状态累加下溢失效曲线** 直观对比修复效果。
3. **过温退磁阈值滑块**：实时标红超温区域，统计真实超温时长与软测量告警时长。
4. **传感器故障/噪声注入**：支持注入冷却液测温零偏（`-10 ~ +10 °C`）与定子电流噪声（`0 ~ 15%`），实时观察 2 Hz 全序列开环抗扰动表现。

## 方式 A：Google Colab 一键启动（推荐）
直接打开 [`colab_demo.ipynb`](colab_demo.ipynb) 并运行单个单元格即可生成公网访问链接（`https://*.gradio.live`），无需本地安装任何包，且**仅需 CPU 运行时**。

## 方式 B：本地启动
```bash
pip install gradio
python demo/app.py
```
*(需提前将 `trackb_test_gt.npz` 放在 `deploy/_work/` 或 `demo/` 目录下。)*
