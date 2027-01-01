#include "physsemi_tnn.h"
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
