#include <stdio.h>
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

    printf("FP32 (%d steps): pm=%.3f yoke=%.3f tooth=%.3f wind=%.3f | %.3f us/step\n",
           N, x_f32[0], x_f32[1], x_f32[2], x_f32[3], us_f32);
    printf("INT8 (%d steps): pm=%.3f yoke=%.3f tooth=%.3f wind=%.3f | %.3f us/step\n",
           N, x_i8[0], x_i8[1], x_i8[2], x_i8[3], us_i8);
    return 0;
}
