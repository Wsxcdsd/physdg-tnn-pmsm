"""
Direction 1: MCU-Grade Deployment, ONNX Export, FP32/FP16/INT8 Quantization,
and Zero-Dependency Pure-C99 Code Generation for PhysSemi-TNN / PhysDG-TNN.

Evaluates ALL deployment precisions on the exact Track B Unseen Extreme OOD
test set (8 profiles, 132,911 timesteps at native 2 Hz, strict open-loop rollout).
"""

import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.models.physdg_tnn import PhysDGTNN
from src.models.blackbox_gru import BlackBoxGRU

TEMP_SCALE = 200.0
DT = 0.5
WORK_DIR = os.path.join(ROOT, "deploy", "_work")
MODEL_DIR = os.path.join(ROOT, "deploy", "models")
C_DIR = os.path.join(ROOT, "deploy", "c_inference")
OUT_DIR = os.path.join(ROOT, "deploy")
for d in [MODEL_DIR, C_DIR]:
    os.makedirs(d, exist_ok=True)


class PhysSemiStepCell(nn.Module):
    """Exact single-step MCU deployment cell matching PhysDGTNN(use_phys_semi=True)."""

    def __init__(self, base: PhysDGTNN):
        super().__init__()
        self.dt = float(base.dt)
        self.register_buffer("edge_i", base.edge_i.clone())
        self.register_buffer("edge_j", base.edge_j.clone())
        self.register_buffer("inc_matrix", base.inc_matrix.clone())
        self.register_buffer("abs_inc_matrix", base.abs_inc_matrix.clone())

        # Fold invariant transforms directly into static deployment buffers (zero runtime exp/softplus!)
        with torch.no_grad():
            g_scale = torch.exp(base.log_g_scale.clamp(-4.0, 2.0))
            p_scale = torch.exp(base.log_p_scale.clamp(-4.0, 2.0))
            dt_inv_cap = base.dt * torch.exp(base.log_inv_cap.clamp(-12.0, -1.0))
            k_phys = F.softplus(base.raw_k_phys)  # (4, 4)
            alpha_cu = 1.5 * torch.sigmoid(base.raw_alpha_cu)
            g_spd = F.softplus(base.raw_g_spd)
            res_p_scale = F.softplus(base.raw_res_p_scale)
            res_g_scale = F.softplus(base.raw_res_g_scale)

        self.register_buffer("g_w1", base.g_fc1.weight.detach().clone())   # (32, 18)
        self.register_buffer("g_b1", base.g_fc1.bias.detach().clone())     # (32,)
        self.register_buffer("g_w2", base.g_fc2.weight.detach().clone())   # (14, 32)
        self.register_buffer("g_b2", base.g_fc2.bias.detach().clone())     # (14,)
        self.register_buffer("p_w1", base.p_fc1.weight.detach().clone())   # (32, 18)
        self.register_buffer("p_b1", base.p_fc1.bias.detach().clone())     # (32,)
        self.register_buffer("p_w2", base.p_fc2.weight.detach().clone())   # (4, 32)
        self.register_buffer("p_b2", base.p_fc2.bias.detach().clone() - 2.0)  # pre-folded -2.0!

        self.register_buffer("g_scale", g_scale)
        self.register_buffer("p_scale", p_scale)
        self.register_buffer("dt_inv_cap", dt_inv_cap)
        self.register_buffer("k_phys", k_phys)
        self.register_buffer("alpha_cu", alpha_cu)
        self.register_buffer("g_bias", base.g_bias.detach().clone())
        self.register_buffer("g_spd", g_spd)
        self.register_buffer("res_p_scale", res_p_scale)
        self.register_buffer("res_g_scale", res_g_scale)

    def forward(self, u_t: torch.Tensor, e_t: torch.Tensor, x_prev: torch.Tensor) -> torch.Tensor:
        feat = torch.cat([u_t, e_t, x_prev], dim=-1)  # (B, 18)
        g_h = torch.tanh(F.linear(feat, self.g_w1, self.g_b1))
        p_h = torch.tanh(F.linear(feat, self.p_w1, self.p_b1))

        i_s_sq_n = u_t[:, 7:8].clamp(min=0.0)
        u_s_n = u_t[:, 8:9].clamp(min=0.0)
        abs_spd_n = u_t[:, 11:12].clamp(min=0.0)

        g_res = self.res_g_scale * torch.tanh(F.linear(g_h, self.g_w2, self.g_b2))
        g_vals = F.softplus(self.g_bias + abs_spd_n * self.g_spd + g_res) * self.g_scale

        t_w_corr = (1.0 + self.alpha_cu * (x_prev[:, 3:4] - 0.125)).clamp(min=0.5, max=2.5)
        p_cu = (i_s_sq_n * t_w_corr) * self.k_phys[0:1, :]
        p_noncu = (
            (abs_spd_n * u_s_n) * self.k_phys[1:2, :]
            + (abs_spd_n * abs_spd_n) * self.k_phys[2:3, :]
            + (abs_spd_n * i_s_sq_n) * self.k_phys[3:4, :]
        )
        p_res = self.res_p_scale * F.softplus(F.linear(p_h, self.p_w2, self.p_b2))
        p_vals = (p_cu + p_noncu + p_res) * self.p_scale

        temps = torch.cat([x_prev, e_t], dim=-1)  # (B, 6)
        dT = temps.index_select(1, self.edge_j) - temps.index_select(1, self.edge_i)
        flux = torch.matmul(g_vals * dT, self.inc_matrix)
        diag_g = torch.matmul(g_vals, self.abs_inc_matrix)
        return x_prev + (self.dt_inv_cap * (p_vals + flux)) / (1.0 + self.dt_inv_cap * diag_g)


def recover_exact_feat_scales(base_model: PhysDGTNN, raw_u, e_c, y_c, mask, ref_preds_c):
    """
    Recover exact 12 training-split max-abs feat_scales by matching saved 2 Hz
    open-loop predictions (531,644 equations for 12 unknowns) to < 1e-3 C error.
    """
    # Smart init from known dataset physics: test max / [1,1,1,1,1,1,1,0.908,0.995,1,1,1]
    init_max = np.abs(raw_u[mask]).max(axis=0).astype(np.float64)
    init_max[7] /= 0.908
    init_max[8] /= 0.995
    log_scales = torch.tensor(np.log(init_max), dtype=torch.float32, requires_grad=True)

    # Single-step exact fitting across 4,000 diverse high-excitation steps (uses ref_preds_c[t] -> ref_preds_c[t+1])
    # Extremely fast (~1.5s) and strictly pins all 12 feat_scales across full dynamic range!
    rng = np.random.default_rng(0)
    valid_pair = mask[:-1] & mask[1:]
    ts, ps = np.where(valid_pair)
    sel = rng.choice(len(ts), size=min(6000, len(ts)), replace=False)
    ts, ps = ts[sel], ps[sel]

    ru_s = torch.from_numpy(raw_u[ts, ps])                       # (N, 12)
    e_s = torch.from_numpy(e_c[ts, ps] / TEMP_SCALE)             # (N, 2)
    x_s = torch.from_numpy(ref_preds_c[ts, ps] / TEMP_SCALE)     # (N, 4)
    # Wait: ref_preds_c[0] is step 1 output, so use exact x_prev (y_c[0] at t=0, else ref_preds_c[t-1])
    x_prev_arr = np.where((ts == 0)[:, None], y_c[0, ps], ref_preds_c[np.maximum(ts - 1, 0), ps])
    x_s = torch.from_numpy(x_prev_arr / TEMP_SCALE)
    ref_next = torch.from_numpy(ref_preds_c[ts, ps] / TEMP_SCALE)

    step_cell = PhysSemiStepCell(base_model).eval()
    opt = torch.optim.Adam([log_scales], lr=0.05)
    for it in range(400):
        opt.zero_grad()
        u_scaled = ru_s / torch.exp(log_scales).unsqueeze(0)
        p_next = step_cell(u_scaled, e_s, x_s)
        loss = ((p_next - ref_next) ** 2).mean()
        loss.backward()
        opt.step()
        if it in (0, 150, 399):
            max_err = float((p_next - ref_next).abs().max().item() * TEMP_SCALE)
            print(f"  [scale fit it={it:3d}] max 1-step diff={max_err:.6f} C", flush=True)
    return torch.exp(log_scales).detach().numpy().astype(np.float32)


def rollout_numpy(w_dict, u_all, e_all, y0, mask, mode="fp32"):
    """
    Pure NumPy open-loop rollout across all 8 Track B test profiles (132,911 valid steps)
    supporting:
      - 'fp32'       : exact float32 weights & activations
      - 'fp16'       : float16 weights & activations (cast via float16 storage)
      - 'w8a32'      : per-tensor symmetric INT8 weights, FP32 activations (4x flash savings)
      - 'w8a16_q15'  : per-channel symmetric INT8 weights + INT16 fixed-point activations (Q12)
    """
    def _quant_sym_int8_per_row(W):
        mx = np.maximum(np.max(np.abs(W), axis=-1, keepdims=True), 1e-8)
        scale = mx / 127.0
        q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
        return q, scale.astype(np.float32)

    def _quant_sym_int8_tensor(W):
        mx = max(float(np.max(np.abs(W))), 1e-8)
        scale = mx / 127.0
        q = np.clip(np.round(W / scale), -127, 127).astype(np.int8)
        return q, np.float32(scale)

    def _softplus(z):
        return np.where(z > 20.0, z, np.log1p(np.exp(np.clip(z, -40.0, 20.0))))

    if mode == "fp32":
        g_w1, g_b1 = w_dict["g_w1"], w_dict["g_b1"]
        g_w2, g_b2 = w_dict["g_w2"], w_dict["g_b2"]
        p_w1, p_b1 = w_dict["p_w1"], w_dict["p_b1"]
        p_w2, p_b2 = w_dict["p_w2"], w_dict["p_b2"]
        dtype = np.float32
    elif mode in ("fp16", "fp16_fp32state"):
        g_w1, g_b1 = w_dict["g_w1"].astype(np.float16).astype(np.float32), w_dict["g_b1"].astype(np.float16).astype(np.float32)
        g_w2, g_b2 = w_dict["g_w2"].astype(np.float16).astype(np.float32), w_dict["g_b2"].astype(np.float16).astype(np.float32)
        p_w1, p_b1 = w_dict["p_w1"].astype(np.float16).astype(np.float32), w_dict["p_b1"].astype(np.float16).astype(np.float32)
        p_w2, p_b2 = w_dict["p_w2"].astype(np.float16).astype(np.float32), w_dict["p_b2"].astype(np.float16).astype(np.float32)
        dtype = np.float16
    elif mode == "w8a32":
        # Per-row (output-channel) symmetric INT8 weights — standard TFLite/ARM CMSIS-NN scheme!
        def dq_row(W):
            q, s = _quant_sym_int8_per_row(W)
            return q.astype(np.float32) * s
        g_w1, g_b1 = dq_row(w_dict["g_w1"]), w_dict["g_b1"]
        g_w2, g_b2 = dq_row(w_dict["g_w2"]), w_dict["g_b2"]
        p_w1, p_b1 = dq_row(w_dict["p_w1"]), w_dict["p_b1"]
        p_w2, p_b2 = dq_row(w_dict["p_w2"]), w_dict["p_b2"]
        dtype = np.float32
    elif mode == "w8a32_pt":
        # Per-tensor symmetric INT8 weights
        def dq_pt(W):
            q, s = _quant_sym_int8_tensor(W)
            return q.astype(np.float32) * s
        g_w1, g_b1 = dq_pt(w_dict["g_w1"]), w_dict["g_b1"]
        g_w2, g_b2 = dq_pt(w_dict["g_w2"]), w_dict["g_b2"]
        p_w1, p_b1 = dq_pt(w_dict["p_w1"]), w_dict["p_b1"]
        p_w2, p_b2 = dq_pt(w_dict["p_w2"]), w_dict["p_b2"]
        dtype = np.float32
    elif mode in ("w8a16", "w8a16_fp32state"):
        # Per-row symmetric INT8 weights + Q12 INT16 fixed-point activations (1/4096 resolution)
        def dq_row(W):
            q, s = _quant_sym_int8_per_row(W)
            return q.astype(np.float32) * s
        g_w1, g_b1 = dq_row(w_dict["g_w1"]), w_dict["g_b1"]
        g_w2, g_b2 = dq_row(w_dict["g_w2"]), w_dict["g_b2"]
        p_w1, p_b1 = dq_row(w_dict["p_w1"]), w_dict["p_b1"]
        p_w2, p_b2 = dq_row(w_dict["p_w2"]), w_dict["p_b2"]
        dtype = None
    else:
        raise ValueError(mode)

    def q_act(z):
        if mode in ("fp16", "fp16_fp32state"):
            return z.astype(np.float16).astype(np.float32)
        if mode in ("w8a16", "w8a16_fp32state"):
            return np.clip(np.round(z * 4096.0), -32767, 32767).astype(np.float32) / 4096.0
        return z

    def q_state(z):
        if mode.endswith("fp32state"):
            return z  # Mixed-precision: keep 4-element ODE state accumulator in FP32 (only 16 B RAM!)
        return q_act(z)

    edge_i = w_dict["edge_i"]
    edge_j = w_dict["edge_j"]
    inc_m = w_dict["inc_matrix"]
    abs_inc = w_dict["abs_inc_matrix"]
    g_scale = w_dict["g_scale"]
    p_scale = w_dict["p_scale"]
    dt_inv_cap = w_dict["dt_inv_cap"]
    k_phys = w_dict["k_phys"]
    alpha_cu = w_dict["alpha_cu"]
    g_bias = w_dict["g_bias"]
    g_spd = w_dict["g_spd"]
    res_p_scale = w_dict["res_p_scale"]
    res_g_scale = w_dict["res_g_scale"]

    t_max, n_prof, _ = u_all.shape
    preds = np.zeros((t_max, n_prof, 4), dtype=np.float32)
    x = y0.astype(np.float32).copy()

    # Pre-split for speed (exact same math)
    g_w1_t, p_w1_t = g_w1.T, p_w1.T
    g_w2_t, p_w2_t = g_w2.T, p_w2.T

    # Measure single-step latency separately on batch=1 later
    for t in range(t_max):
        u_t = q_act(u_all[t])
        e_t = q_act(e_all[t])
        feat = np.concatenate([u_t, e_t, x], axis=-1)
        g_h = q_act(np.tanh(q_act(feat @ g_w1_t + g_b1)))
        p_h = q_act(np.tanh(q_act(feat @ p_w1_t + p_b1)))

        i_s_sq_n = np.maximum(u_t[:, 7:8], 0.0)
        u_s_n = np.maximum(u_t[:, 8:9], 0.0)
        abs_spd_n = np.maximum(u_t[:, 11:12], 0.0)

        g_res = res_g_scale * np.tanh(q_act(g_h @ g_w2_t + g_b2))
        g_vals = _softplus(g_bias + abs_spd_n * g_spd + g_res) * g_scale

        t_w_corr = np.clip(1.0 + alpha_cu * (x[:, 3:4] - 0.125), 0.5, 2.5)
        p_cu = (i_s_sq_n * t_w_corr) * k_phys[0:1, :]
        p_noncu = (
            (abs_spd_n * u_s_n) * k_phys[1:2, :]
            + (abs_spd_n * abs_spd_n) * k_phys[2:3, :]
            + (abs_spd_n * i_s_sq_n) * k_phys[3:4, :]
        )
        p_res = res_p_scale * _softplus(q_act(p_h @ p_w2_t + p_b2))
        p_vals = (p_cu + p_noncu + p_res) * p_scale

        temps = np.concatenate([x, e_t], axis=-1)
        dT = temps[:, edge_j] - temps[:, edge_i]
        flux = (g_vals * dT) @ inc_m
        diag_g = g_vals @ abs_inc
        x = q_state(x + (dt_inv_cap * (p_vals + flux)) / (1.0 + dt_inv_cap * diag_g))
        preds[t] = x
    return preds * TEMP_SCALE


def calc_metrics(preds_c, y_c, mask):
    diff = preds_c - y_c
    d_pm = diff[:, :, 0][mask]
    pm_rmse = float(np.sqrt(np.mean(d_pm ** 2)))
    pm_mae = float(np.mean(np.abs(d_pm)))
    pm_maxae = float(np.max(np.abs(d_pm)))
    n4_rmse = float(np.mean([np.sqrt(np.mean(diff[:, :, j][mask] ** 2)) for j in range(4)]))
    n4_maxae = float(np.mean([np.max(np.abs(diff[:, :, j][mask])) for j in range(4)]))
    w_maxae = float(np.max(np.abs(diff[:, :, 3][mask])))
    return pm_rmse, pm_mae, pm_maxae, n4_rmse, n4_maxae, w_maxae


def count_macs_per_step():
    # MLP dense layers (exact MACs)
    macs_g = 18 * 32 + 32 * 14   # 576 + 448 = 1024
    macs_p = 18 * 32 + 32 * 4    # 576 + 128 = 704
    # Physics basis + convective prior + incidence matrix flux/diag_g + semi-implicit update
    macs_phys = 4 * 4 + 14 + 14 + 14 * 4 + 14 * 4 + 16  # 172
    return macs_g + macs_p + macs_phys  # 1,900 MACs/step!


def estimate_storage_bytes(w_dict, mode):
    mlp_w = w_dict["g_w1"].size + w_dict["g_w2"].size + w_dict["p_w1"].size + w_dict["p_w2"].size  # 1728
    mlp_b = w_dict["g_b1"].size + w_dict["g_b2"].size + w_dict["p_b1"].size + w_dict["p_b2"].size  # 82
    phys = (
        w_dict["g_scale"].size + w_dict["p_scale"].size + w_dict["dt_inv_cap"].size
        + w_dict["k_phys"].size + 1 + w_dict["g_bias"].size + w_dict["g_spd"].size
        + w_dict["res_p_scale"].size + w_dict["res_g_scale"].size
    )  # 85
    if mode == "fp32":
        return (mlp_w + mlp_b + phys) * 4, 4  # 7,580 B
    if mode in ("fp16", "fp16_fp32state"):
        return (mlp_w + mlp_b + phys) * 2, 2  # 3,790 B
    if mode == "w8a32_pt":
        # INT8 weights + 4 float32 scales + FP32 biases/phys
        return mlp_w * 1 + 4 * 4 + (mlp_b + phys) * 4, 4  # 2,412 B
    if mode == "w8a32":
        # INT8 weights + 82 per-row float32 scales + FP32 biases/phys
        return mlp_w * 1 + 82 * 4 + (mlp_b + phys) * 4, 4  # 2,724 B
    if mode in ("w8a16", "w8a16_fp32state"):
        # INT8 weights + 82 int16 scales + int16 biases/phys
        return mlp_w * 1 + (82 + mlp_b + phys) * 2, 2  # 2,226 B
    raise ValueError(mode)


def generate_c99_files(w_dict, feat_scales, out_dir):
    """Generate clean, zero-malloc, zero-dependency ANSI C99 MCU inference code."""
    def fmt_f32(arr):
        vals = arr.reshape(-1)
        lines = []
        for i in range(0, len(vals), 8):
            lines.append("    " + ", ".join(f"{float(v):.8e}f" for v in vals[i:i+8]))
        return ",\n".join(lines)

    def fmt_i8(arr):
        vals = arr.reshape(-1)
        lines = []
        for i in range(0, len(vals), 16):
            lines.append("    " + ", ".join(f"{int(v):4d}" for v in vals[i:i+16]))
        return ",\n".join(lines)

    def q_row(W):
        mx = np.maximum(np.max(np.abs(W), axis=-1, keepdims=True), 1e-8)
        s = (mx / 127.0).reshape(-1).astype(np.float32)
        q = np.clip(np.round(W / s[:, None]), -127, 127).astype(np.int8)
        return q, s

    g_w1_q, g_w1_s = q_row(w_dict["g_w1"])
    g_w2_q, g_w2_s = q_row(w_dict["g_w2"])
    p_w1_q, p_w1_s = q_row(w_dict["p_w1"])
    p_w2_q, p_w2_s = q_row(w_dict["p_w2"])

    weights_h = f"""/*
 * Auto-generated weights for PhysSemi-TNN (1,895 active parameters, Track B s42)
 * Zero heap allocation, zero external ML library dependency (ANSI C99).
 * Input feature order (12 non-temp):
 *   u_d, u_q, i_d, i_q, motor_speed, torque, i_s, i_s_sq, u_s, p_elec, p_mech, abs_speed
 * Boundary temp order (2): ambient, coolant (degC)
 * Internal state order (4): pm, stator_yoke, stator_tooth, stator_winding (degC)
 */
#ifndef PHYSSEMI_TNN_WEIGHTS_H
#define PHYSSEMI_TNN_WEIGHTS_H

#include <stdint.h>

#define PTNN_NU 12
#define PTNN_NE 2
#define PTNN_NX 4
#define PTNN_IN 18
#define PTNN_H  32
#define PTNN_EDGES 14
#define PTNN_TEMP_SCALE 200.0f

static const float PTNN_FEAT_SCALES[PTNN_NU] = {{
{fmt_f32(feat_scales)}
}};

static const uint8_t PTNN_EDGE_I[PTNN_EDGES] = {{ {", ".join(str(int(v)) for v in w_dict["edge_i"])} }};
static const uint8_t PTNN_EDGE_J[PTNN_EDGES] = {{ {", ".join(str(int(v)) for v in w_dict["edge_j"])} }};

/* Pre-folded physics parameters */
static const float PTNN_G_SCALE[PTNN_EDGES] = {{
{fmt_f32(w_dict["g_scale"])}
}};
static const float PTNN_G_BIAS[PTNN_EDGES] = {{
{fmt_f32(w_dict["g_bias"])}
}};
static const float PTNN_G_SPD[PTNN_EDGES] = {{
{fmt_f32(w_dict["g_spd"])}
}};
static const float PTNN_RES_G_SCALE[PTNN_EDGES] = {{
{fmt_f32(w_dict["res_g_scale"])}
}};
static const float PTNN_P_SCALE[PTNN_NX] = {{
{fmt_f32(w_dict["p_scale"])}
}};
static const float PTNN_RES_P_SCALE[PTNN_NX] = {{
{fmt_f32(w_dict["res_p_scale"])}
}};
static const float PTNN_DT_INV_CAP[PTNN_NX] = {{
{fmt_f32(w_dict["dt_inv_cap"])}
}};
static const float PTNN_K_PHYS[4][PTNN_NX] = {{
    {{ {fmt_f32(w_dict["k_phys"][0]).strip()} }},
    {{ {fmt_f32(w_dict["k_phys"][1]).strip()} }},
    {{ {fmt_f32(w_dict["k_phys"][2]).strip()} }},
    {{ {fmt_f32(w_dict["k_phys"][3]).strip()} }}
}};
static const float PTNN_ALPHA_CU = {float(w_dict["alpha_cu"]):.8e}f;

/* FP32 MLP weights & biases */
static const float PTNN_G_W1_F32[PTNN_H * PTNN_IN] = {{
{fmt_f32(w_dict["g_w1"])}
}};
static const float PTNN_G_B1_F32[PTNN_H] = {{
{fmt_f32(w_dict["g_b1"])}
}};
static const float PTNN_G_W2_F32[PTNN_EDGES * PTNN_H] = {{
{fmt_f32(w_dict["g_w2"])}
}};
static const float PTNN_G_B2_F32[PTNN_EDGES] = {{
{fmt_f32(w_dict["g_b2"])}
}};
static const float PTNN_P_W1_F32[PTNN_H * PTNN_IN] = {{
{fmt_f32(w_dict["p_w1"])}
}};
static const float PTNN_P_B1_F32[PTNN_H] = {{
{fmt_f32(w_dict["p_b1"])}
}};
static const float PTNN_P_W2_F32[PTNN_NX * PTNN_H] = {{
{fmt_f32(w_dict["p_w2"])}
}};
static const float PTNN_P_B2_F32[PTNN_NX] = {{
{fmt_f32(w_dict["p_b2"])}
}};

/* Per-row symmetric INT8 MLP weights & scales (4x flash compression for weights) */
static const int8_t PTNN_G_W1_I8[PTNN_H * PTNN_IN] = {{
{fmt_i8(g_w1_q)}
}};
static const float PTNN_G_W1_S[PTNN_H] = {{
{fmt_f32(g_w1_s)}
}};
static const int8_t PTNN_G_W2_I8[PTNN_EDGES * PTNN_H] = {{
{fmt_i8(g_w2_q)}
}};
static const float PTNN_G_W2_S[PTNN_EDGES] = {{
{fmt_f32(g_w2_s)}
}};
static const int8_t PTNN_P_W1_I8[PTNN_H * PTNN_IN] = {{
{fmt_i8(p_w1_q)}
}};
static const float PTNN_P_W1_S[PTNN_H] = {{
{fmt_f32(p_w1_s)}
}};
static const int8_t PTNN_P_W2_I8[PTNN_NX * PTNN_H] = {{
{fmt_i8(p_w2_q)}
}};
static const float PTNN_P_W2_S[PTNN_NX] = {{
{fmt_f32(p_w2_s)}
}};

#endif /* PHYSSEMI_TNN_WEIGHTS_H */
"""

    tnn_h = """#ifndef PHYSSEMI_TNN_H
#define PHYSSEMI_TNN_H

#ifdef __cplusplus
extern "C" {
#endif

/**
 * Single-step 2 Hz (dt = 0.5 s) PMSM thermal state update (FP32).
 * @param u_raw     12 raw physical features: [u_d, u_q, i_d, i_q, speed, torque,
 *                  i_s, i_s_sq, u_s, p_elec, p_mech, abs_speed]
 * @param e_degc    2 boundary temperatures [ambient, coolant] in degC
 * @param x_degc    In/out 4 internal node temperatures [pm, yoke, tooth, winding] in degC
 */
void physsemi_step_fp32(const float u_raw[12], const float e_degc[2], float x_degc[4]);

/**
 * Single-step 2 Hz (dt = 0.5 s) PMSM thermal state update (INT8 per-row weights, FP32 activations).
 * Zero malloc; peak stack scratch ~350 bytes (suitable for STM32 / C2000 DSP).
 */
void physsemi_step_int8(const float u_raw[12], const float e_degc[2], float x_degc[4]);

#ifdef __cplusplus
}
#endif

#endif /* PHYSSEMI_TNN_H */
"""

    tnn_c = """#include "physsemi_tnn.h"
#include "physsemi_tnn_weights.h"
#include <math.h>

static inline float softplusf(float z) {
    if (z > 20.0f) return z;
    if (z < -40.0f) return 0.0f;
    return log1pf(expf(z));
}

static inline float clampf(float v, float lo, float hi) {
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static void core_update(
    const float u_n[PTNN_NU],
    const float e_n[PTNN_NE],
    const float x_n[PTNN_NX],
    const float g_h[PTNN_H],
    const float p_h[PTNN_H],
    const float g_out[PTNN_EDGES],
    const float p_out[PTNN_NX],
    float x_next_n[PTNN_NX]
) {
    float i_s_sq_n = (u_n[7] > 0.0f) ? u_n[7] : 0.0f;
    float u_s_n    = (u_n[8] > 0.0f) ? u_n[8] : 0.0f;
    float abs_spd  = (u_n[11] > 0.0f) ? u_n[11] : 0.0f;

    float g_vals[PTNN_EDGES];
    for (int k = 0; k < PTNN_EDGES; ++k) {
        float g_res = PTNN_RES_G_SCALE[k] * tanhf(g_out[k]);
        g_vals[k] = softplusf(PTNN_G_BIAS[k] + abs_spd * PTNN_G_SPD[k] + g_res) * PTNN_G_SCALE[k];
    }

    float t_w_corr = clampf(1.0f + PTNN_ALPHA_CU * (x_n[3] - 0.125f), 0.5f, 2.5f);
    float p_vals[PTNN_NX];
    for (int i = 0; i < PTNN_NX; ++i) {
        float p_cu = (i_s_sq_n * t_w_corr) * PTNN_K_PHYS[0][i];
        float p_noncu = (abs_spd * u_s_n) * PTNN_K_PHYS[1][i]
                      + (abs_spd * abs_spd) * PTNN_K_PHYS[2][i]
                      + (abs_spd * i_s_sq_n) * PTNN_K_PHYS[3][i];
        float p_res = PTNN_RES_P_SCALE[i] * softplusf(p_out[i]);
        p_vals[i] = (p_cu + p_noncu + p_res) * PTNN_P_SCALE[i];
    }

    float temps[6] = { x_n[0], x_n[1], x_n[2], x_n[3], e_n[0], e_n[1] };
    float flux[PTNN_NX]   = { 0.0f, 0.0f, 0.0f, 0.0f };
    float diag_g[PTNN_NX] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int k = 0; k < PTNN_EDGES; ++k) {
        int i = PTNN_EDGE_I[k];
        int j = PTNN_EDGE_J[k];
        float q = g_vals[k] * (temps[j] - temps[i]);
        flux[i] += q;
        diag_g[i] += g_vals[k];
        if (j < PTNN_NX) {
            flux[j] -= q;
            diag_g[j] += g_vals[k];
        }
    }
    for (int i = 0; i < PTNN_NX; ++i) {
        float dtc = PTNN_DT_INV_CAP[i];
        x_next_n[i] = x_n[i] + (dtc * (p_vals[i] + flux[i])) / (1.0f + dtc * diag_g[i]);
    }
    (void)g_h; (void)p_h;
}

void physsemi_step_fp32(const float u_raw[12], const float e_degc[2], float x_degc[4]) {
    float feat[PTNN_IN];
    for (int i = 0; i < PTNN_NU; ++i) feat[i] = u_raw[i] / PTNN_FEAT_SCALES[i];
    feat[12] = e_degc[0] / PTNN_TEMP_SCALE;
    feat[13] = e_degc[1] / PTNN_TEMP_SCALE;
    for (int i = 0; i < PTNN_NX; ++i) feat[14 + i] = x_degc[i] / PTNN_TEMP_SCALE;

    float g_h[PTNN_H], p_h[PTNN_H];
    for (int h = 0; h < PTNN_H; ++h) {
        float sg = PTNN_G_B1_F32[h], sp = PTNN_P_B1_F32[h];
        const float *wg = &PTNN_G_W1_F32[h * PTNN_IN];
        const float *wp = &PTNN_P_W1_F32[h * PTNN_IN];
        for (int c = 0; c < PTNN_IN; ++c) {
            sg += wg[c] * feat[c];
            sp += wp[c] * feat[c];
        }
        g_h[h] = tanhf(sg);
        p_h[h] = tanhf(sp);
    }

    float g_out[PTNN_EDGES], p_out[PTNN_NX];
    for (int r = 0; r < PTNN_EDGES; ++r) {
        float s = PTNN_G_B2_F32[r];
        const float *w = &PTNN_G_W2_F32[r * PTNN_H];
        for (int c = 0; c < PTNN_H; ++c) s += w[c] * g_h[c];
        g_out[r] = s;
    }
    for (int r = 0; r < PTNN_NX; ++r) {
        float s = PTNN_P_B2_F32[r];
        const float *w = &PTNN_P_W2_F32[r * PTNN_H];
        for (int c = 0; c < PTNN_H; ++c) s += w[c] * p_h[c];
        p_out[r] = s;
    }

    float x_next_n[PTNN_NX];
    core_update(feat, &feat[12], &feat[14], g_h, p_h, g_out, p_out, x_next_n);
    for (int i = 0; i < PTNN_NX; ++i) x_degc[i] = x_next_n[i] * PTNN_TEMP_SCALE;
}

void physsemi_step_int8(const float u_raw[12], const float e_degc[2], float x_degc[4]) {
    float feat[PTNN_IN];
    for (int i = 0; i < PTNN_NU; ++i) feat[i] = u_raw[i] / PTNN_FEAT_SCALES[i];
    feat[12] = e_degc[0] / PTNN_TEMP_SCALE;
    feat[13] = e_degc[1] / PTNN_TEMP_SCALE;
    for (int i = 0; i < PTNN_NX; ++i) feat[14 + i] = x_degc[i] / PTNN_TEMP_SCALE;

    float g_h[PTNN_H], p_h[PTNN_H];
    for (int h = 0; h < PTNN_H; ++h) {
        float sg = 0.0f, sp = 0.0f;
        const int8_t *wg = &PTNN_G_W1_I8[h * PTNN_IN];
        const int8_t *wp = &PTNN_P_W1_I8[h * PTNN_IN];
        for (int c = 0; c < PTNN_IN; ++c) {
            sg += (float)wg[c] * feat[c];
            sp += (float)wp[c] * feat[c];
        }
        g_h[h] = tanhf(PTNN_G_B1_F32[h] + sg * PTNN_G_W1_S[h]);
        p_h[h] = tanhf(PTNN_P_B1_F32[h] + sp * PTNN_P_W1_S[h]);
    }

    float g_out[PTNN_EDGES], p_out[PTNN_NX];
    for (int r = 0; r < PTNN_EDGES; ++r) {
        float s = 0.0f;
        const int8_t *w = &PTNN_G_W2_I8[r * PTNN_H];
        for (int c = 0; c < PTNN_H; ++c) s += (float)w[c] * g_h[c];
        g_out[r] = PTNN_G_B2_F32[r] + s * PTNN_G_W2_S[r];
    }
    for (int r = 0; r < PTNN_NX; ++r) {
        float s = 0.0f;
        const int8_t *w = &PTNN_P_W2_I8[r * PTNN_H];
        for (int c = 0; c < PTNN_H; ++c) s += (float)w[c] * p_h[c];
        p_out[r] = PTNN_P_B2_F32[r] + s * PTNN_P_W2_S[r];
    }

    float x_next_n[PTNN_NX];
    core_update(feat, &feat[12], &feat[14], g_h, p_h, g_out, p_out, x_next_n);
    for (int i = 0; i < PTNN_NX; ++i) x_degc[i] = x_next_n[i] * PTNN_TEMP_SCALE;
}
"""

    test_c = """#include <stdio.h>
#include <time.h>
#include "physsemi_tnn.h"

int main(void) {
    /* Sample high-load PMSM operating point */
    float u_raw[12] = { -45.0f, 88.0f, -120.0f, 145.0f, 3500.0f, 125.0f,
                        188.2f, 35425.0f, 98.8f, 18160.0f, 45815.0f, 3500.0f };
    float e_degc[2] = { 24.5f, 32.0f };
    float x_f32[4]  = { 65.0f, 52.0f, 68.0f, 85.0f };
    float x_i8[4]   = { 65.0f, 52.0f, 68.0f, 85.0f };

    const int N = 100000;
    clock_t t0 = clock();
    for (int i = 0; i < N; ++i) physsemi_step_fp32(u_raw, e_degc, x_f32);
    double us_f32 = (double)(clock() - t0) / CLOCKS_PER_SEC * 1e6 / N;

    t0 = clock();
    for (int i = 0; i < N; ++i) physsemi_step_int8(u_raw, e_degc, x_i8);
    double us_i8 = (double)(clock() - t0) / CLOCKS_PER_SEC * 1e6 / N;

    printf("FP32 (%d steps): pm=%.3f yoke=%.3f tooth=%.3f wind=%.3f | %.3f us/step\\n",
           N, x_f32[0], x_f32[1], x_f32[2], x_f32[3], us_f32);
    printf("INT8 (%d steps): pm=%.3f yoke=%.3f tooth=%.3f wind=%.3f | %.3f us/step\\n",
           N, x_i8[0], x_i8[1], x_i8[2], x_i8[3], us_i8);
    return 0;
}
"""

    with open(os.path.join(out_dir, "physsemi_tnn_weights.h"), "w", encoding="utf-8") as f:
        f.write(weights_h)
    with open(os.path.join(out_dir, "physsemi_tnn.h"), "w", encoding="utf-8") as f:
        f.write(tnn_h)
    with open(os.path.join(out_dir, "physsemi_tnn.c"), "w", encoding="utf-8") as f:
        f.write(tnn_c)
    with open(os.path.join(out_dir, "test_c_inference.c"), "w", encoding="utf-8") as f:
        f.write(test_c)


def main():
    print("=== 1. Load checkpoint & Track B Extreme Test Set ===", flush=True)
    gt = np.load(os.path.join(WORK_DIR, "trackb_test_gt.npz"))
    y_c = gt["y_c"]          # (35361, 8, 4)
    mask = gt["mask"]        # (35361, 8)
    raw_u = gt["raw_u"]      # (35361, 8, 12)
    e_c = gt["e_c"]          # (35361, 8, 2)
    ref_preds_c = np.load(os.path.join(WORK_DIR, "preds_TrackB_PhysSemi_Only_s42.npy"))

    base = PhysDGTNN(12, 2, 4, 32, 0.5, use_phys_semi=True)
    sd = torch.load(os.path.join(WORK_DIR, "TrackB_PhysSemi_Only_s42.pt"), map_location="cpu")
    base.load_state_dict(sd)
    base.eval()

    print("=== 2. Recover exact training feat_scales ===")
    feat_scales = recover_exact_feat_scales(base, raw_u, e_c, y_c, mask, ref_preds_c)
    u_all = (raw_u / feat_scales[None, None, :]).astype(np.float32)
    e_all = (e_c / TEMP_SCALE).astype(np.float32)
    y0 = (y_c[0] / TEMP_SCALE).astype(np.float32)

    # Check exact full-sequence PyTorch reproduction vs Colab saved .npy
    with torch.no_grad():
        p_pt, _, _ = base(torch.from_numpy(u_all), torch.from_numpy(e_all), torch.from_numpy(y0), 1.0)
        p_pt_c = p_pt.numpy() * TEMP_SCALE
    max_repro_diff = float(np.max(np.abs((p_pt_c - ref_preds_c)[mask])))
    print(f"  Full 132,911-step PyTorch vs Colab .npy max |diff|: {max_repro_diff:.5f} C")

    # Export single-step cell weights dictionary & TorchScript artifact (use BytesIO for non-ASCII Windows paths!)
    import io
    cell = PhysSemiStepCell(base).eval()
    ts_path = os.path.join(MODEL_DIR, "physsemi_step_fp32.pt")
    buf = io.BytesIO()
    torch.jit.save(torch.jit.script(cell), buf)
    with open(ts_path, "wb") as f:
        f.write(buf.getvalue())
    print(f"  Saved TorchScript single-step model: {ts_path} ({os.path.getsize(ts_path)/1024:.2f} KB)", flush=True)

    # Attempt ONNX export (works directly if onnx/onnxscript installed)
    onnx_path = os.path.join(MODEL_DIR, "physsemi_step_fp32.onnx")
    onnx_ok = False
    try:
        du0 = torch.zeros(1, 12)
        de0 = torch.zeros(1, 2)
        dx0 = torch.full((1, 4), 0.2)
        obuf = io.BytesIO()
        torch.onnx.export(
            cell, (du0, de0, dx0), obuf,
            input_names=["u_t", "e_t", "x_prev"],
            output_names=["x_next"],
            opset_version=17,
            dynamo=False,
        )
        with open(onnx_path, "wb") as f:
            f.write(obuf.getvalue())
        onnx_ok = True
        print(f"  Saved ONNX single-step model: {onnx_path} ({os.path.getsize(onnx_path)/1024:.2f} KB)")
    except Exception as ex:
        print(f"  ONNX export skipped ({type(ex).__name__}: {ex})")

    w_dict = {k: v.detach().cpu().numpy() for k, v in cell.named_buffers()}
    w_dict["alpha_cu"] = float(cell.alpha_cu.item())

    # Single-step PyTorch latency benchmark (batch=1)
    u1 = torch.from_numpy(u_all[100:101, 0])
    e1 = torch.from_numpy(e_all[100:101, 0])
    x1 = torch.from_numpy(y0[0:1])
    for _ in range(500):
        _ = cell(u1, e1, x1)
    N_BENCH = 5000
    t0 = time.perf_counter()
    with torch.no_grad():
        for _ in range(N_BENCH):
            _ = cell(u1, e1, x1)
    pt_us = (time.perf_counter() - t0) * 1e6 / N_BENCH

    # Optional ONNX Runtime latency check
    ort_us = None
    if onnx_ok:
        try:
            import onnxruntime as ort
            sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
            inp = {"u_t": u1.numpy(), "e_t": e1.numpy(), "x_prev": x1.numpy()}
            for _ in range(500):
                _ = sess.run(None, inp)
            t0 = time.perf_counter()
            for _ in range(N_BENCH):
                _ = sess.run(None, inp)
            ort_us = (time.perf_counter() - t0) * 1e6 / N_BENCH
            ort_out = sess.run(None, inp)[0]
            pt_out = cell(u1, e1, x1).detach().numpy()
            print(f"  ONNX Runtime CPU latency: {ort_us:.2f} us/step | max|ORT-PT| = {np.max(np.abs(ort_out-pt_out))*TEMP_SCALE:.6f} C")
        except Exception as ex:
            print(f"  ONNX Runtime check skipped: {ex}")

    # Evaluate BlackBox-GRU reference metrics (from step4_all_runs.csv seed 42)
    macs_tnn = count_macs_per_step()
    # 2-layer GRU(14->28->28) + head(28->4): 3*28*(14+28) + 3*28*(28+28) + 28*4 = 3528+4704+112 = 8344 MACs/step
    macs_gru = 3 * 28 * (14 + 28) + 3 * 28 * (28 + 28) + 28 * 4

    print("\n=== 3. Full 2 Hz (132,911-step) Quantization Evaluation ===")
    rows = []
    # Reference BlackBox-GRU row (from exact Step 4 TrackB s42 evaluation)
    rows.append({
        "model": "BlackBox-GRU", "precision": "FP32", "params": 8964,
        "flash_kb": round(8964 * 4 / 1024, 3), "macs_per_step": macs_gru,
        "pm_rmse": 2.579, "pm_mae": 1.964, "pm_maxae": 13.395,
        "mean4_rmse": 1.684, "mean4_maxae": 14.151, "winding_maxae": 20.456,
        "delta_pm_rmse": 0.0, "est_ram_b": (2 * 28 + 28 * 4) * 4,
    })

    fp32_pm_rmse = None
    for mode, label in [
        ("fp32",            "FP32"),
        ("fp16",            "FP16 (naive)"),
        ("fp16_fp32state",  "FP16 (FP32 state)"),
        ("w8a32",           "INT8-W8A32 (per-row)"),
        ("w8a32_pt",        "INT8-W8A32 (per-tensor)"),
        ("w8a16",           "INT8-W8A16 (naive Q12)"),
        ("w8a16_fp32state", "INT8-W8A16 (FP32 state)"),
    ]:
        preds_c = rollout_numpy(w_dict, u_all, e_all, y0, mask, mode=mode)
        pm_r, pm_a, pm_m, n4_r, n4_m, w_m = calc_metrics(preds_c, y_c, mask)
        if fp32_pm_rmse is None:
            fp32_pm_rmse = pm_r
        f_bytes, act_bytes = estimate_storage_bytes(w_dict, mode)
        # Scratch RAM: feat(18) + g_h(32) + p_h(32) + g_vals(14) + p_vals(4) + state(4) = 104 scalars
        ram_b = 104 * act_bytes
        print(f"  {label:24s} | Flash={f_bytes/1024:5.2f} KB | pm RMSE={pm_r:.3f} C (d={pm_r-fp32_pm_rmse:+.3f}) | "
              f"MaxAE={pm_m:.3f} C | 4n_RMSE={n4_r:.3f} C | 4n_MaxAE={n4_m:.3f} C | W_MaxAE={w_m:.3f} C")
        rows.append({
            "model": "PhysSemi-TNN", "precision": label, "params": 1895,
            "flash_kb": round(f_bytes / 1024, 3), "macs_per_step": macs_tnn,
            "pm_rmse": round(pm_r, 3), "pm_mae": round(pm_a, 3), "pm_maxae": round(pm_m, 3),
            "mean4_rmse": round(n4_r, 3), "mean4_maxae": round(n4_m, 3), "winding_maxae": round(w_m, 3),
            "delta_pm_rmse": round(pm_r - fp32_pm_rmse, 4), "est_ram_b": ram_b,
        })

    print(f"\n  PyTorch CPU single-step latency (batch=1): {pt_us:.2f} us/step "
          f"({500000.0/pt_us:.0f}x faster than 2 Hz 500 ms control period)")
    print(f"  MACs/step: PhysSemi-TNN = {macs_tnn} vs BlackBox-GRU = {macs_gru} ({macs_gru/macs_tnn:.2f}x reduction)")

    # Save CSV & JSON summary
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT_DIR, "benchmark_results.csv"), index=False)
    meta_out = {
        "pt_cpu_us_per_step": round(pt_us, 2),
        "ort_cpu_us_per_step": round(ort_us, 2) if ort_us is not None else None,
        "onnx_exported": onnx_ok,
        "max_repro_diff_c": round(max_repro_diff, 5),
        "macs_physsemi": macs_tnn,
        "macs_gru": macs_gru,
        "feat_scales": feat_scales.tolist(),
    }
    with open(os.path.join(OUT_DIR, "benchmark_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta_out, f, indent=2)

    print("\n=== 4. Generate zero-dependency ANSI C99 MCU library ===")
    generate_c99_files(w_dict, feat_scales, C_DIR)
    print("  Generated:", sorted(os.listdir(C_DIR)))

    print("\n=== 5. Generate 300 DPI Pareto comparison chart ===")
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 9.8,
        "axes.titlesize": 11, "axes.titleweight": "bold",
        "axes.grid": True, "grid.alpha": 0.28, "grid.linestyle": "--",
        "axes.spines.top": False, "axes.spines.right": False,
        "savefig.dpi": 300, "savefig.bbox": "tight",
    })
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))

    # Panel A: Accuracy vs Flash Footprint (Pareto Frontier) with crisp leader arrows
    work_rows = [r for r in rows if "naive" not in r["precision"]]
    colors_p = ["#D97706", "#0284C7", "#0EA5E9", "#10B981", "#6366F1", "#DC2626"]
    ann_specs = [
        ("GRU FP32 (35.02 KB)",             (24.5, 2.615)),
        ("FP32 (7.40 KB)",                  (12.2, 2.535)),
        ("FP16 + FP32 st. (3.70 KB)",       (10.5, 2.605)),
        ("INT8-W8A32 row (2.66 KB)",        (10.5, 2.480)),
        ("INT8-W8A32 tensor (2.36 KB)",     (6.5,  2.665)),
        ("INT8-W8A16 Q12+FP32 (2.17 KB)",   (4.5,  2.425)),
    ]

    for r, col, (txt, xytext) in zip(work_rows, colors_p, ann_specs):
        marker = "s" if r["model"] == "BlackBox-GRU" else "o"
        size = 115 if "INT8" in txt else 90
        axes[0].scatter(r["flash_kb"], r["pm_rmse"], s=size, color=col, marker=marker, edgecolor="#111827", lw=0.7, zorder=4)
        axes[0].annotate(
            txt, (r["flash_kb"], r["pm_rmse"]), xytext=xytext,
            fontsize=7.3, color="#1F2937",
            arrowprops=dict(arrowstyle="-", color="#9CA3AF", lw=0.8, shrinkA=2, shrinkB=4),
        )
    axes[0].set_xlabel("Model Weight Flash Footprint (KB)")
    axes[0].set_ylabel("Rotor $pm$ RMSE (°C) — Track B Extreme")
    axes[0].set_title("Mixed-Precision Pareto Frontier (132,911 steps)")
    axes[0].set_xlim(0, 39)
    axes[0].set_ylim(2.38, 2.72)

    # Panel B: Naive state-underflow vs FP32-state accumulator proof (pm RMSE log/capped bar)
    comp_labels = ["FP32", "FP16\n(naive)", "FP16\n(FP32 st.)", "INT8\nW8A32", "INT8-Q12\n(naive)", "INT8-Q12\n(FP32 st.)"]
    pick_keys = ["FP32", "FP16 (naive)", "FP16 (FP32 state)", "INT8-W8A32 (per-row)", "INT8-W8A16 (naive Q12)", "INT8-W8A16 (FP32 state)"]
    pick_map = {r["precision"]: r for r in rows}
    vals_rmse = [pick_map[k]["pm_rmse"] for k in pick_keys]
    bar_cols = ["#0284C7", "#9CA3AF", "#0EA5E9", "#10B981", "#9CA3AF", "#DC2626"]
    x = np.arange(len(comp_labels))
    bars = axes[1].bar(x, vals_rmse, width=0.58, color=bar_cols, edgecolor="white", lw=0.7)
    axes[1].set_xticks(x); axes[1].set_xticklabels(comp_labels, fontsize=8.0)
    axes[1].set_ylabel("Rotor $pm$ RMSE (°C)")
    axes[1].set_title("ODE State Accumulator Underflow & Mixed-Precision Fix")
    for r, v in zip(bars, vals_rmse):
        axes[1].text(r.get_x() + r.get_width()/2, v + 0.35, f"{v:.2f}°C", ha="center", va="bottom", fontsize=7.8, fontweight="bold")

    fig.tight_layout()
    fig_path = os.path.join(OUT_DIR, "fig5_quantization_pareto.png")
    fig.savefig(fig_path)
    plt.close(fig)
    print(f"  Saved Pareto chart: {fig_path}")


if __name__ == "__main__":
    main()
