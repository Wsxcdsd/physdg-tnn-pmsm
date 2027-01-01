#ifndef PHYSSEMI_TNN_H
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
