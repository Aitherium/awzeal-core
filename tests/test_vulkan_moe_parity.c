/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * test_vulkan_moe_parity.c -- Exact CPU-vs-Vulkan parity + batch=1 latency benchmark
 * for AitherZeal-35B / Qwen4-35B-A3B zero-SDK Vulkan 1.1+ MoE backend.
 */
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "vulkan/awzeal_qwen4_vulkan.h"

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec * 1e-6;
}

static uint32_t g_rng = 0x1337BEEFu;
static uint32_t xorshift32(void) {
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}
static float rand_sym(float scale) {
    return ((float)(xorshift32() & 0xFFFFu) / 32768.0f - 1.0f) * scale;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x00001000u) >> 13));
}

static float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) { out = s; }
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | ((e + 127 - 15) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline int32_t dp4a_cpu(uint32_t a, uint32_t b, int32_t acc) {
    int32_t s = acc;
    s += (int32_t)(int8_t)(a & 0xFFu)         * (int32_t)(int8_t)(b & 0xFFu);
    s += (int32_t)(int8_t)((a >> 8) & 0xFFu)  * (int32_t)(int8_t)((b >> 8) & 0xFFu);
    s += (int32_t)(int8_t)((a >> 16) & 0xFFu) * (int32_t)(int8_t)((b >> 16) & 0xFFu);
    s += (int32_t)(int8_t)((a >> 24) & 0xFFu) * (int32_t)(int8_t)((b >> 24) & 0xFFu);
    return s;
}

static inline uint32_t trits4_cpu(uint32_t ev, uint32_t od, uint32_t p3) {
    uint32_t e = ((ev * p3) & 0x00FF00FFu) * 3u;
    uint32_t o = ((od * p3) & 0x00FF00FFu) * 3u;
    uint32_t b0 = ((e >> 8) & 0xFFu) - 1u;
    uint32_t b1 = ((o >> 8) & 0xFFu) - 1u;
    uint32_t b2 = ((e >> 24) & 0xFFu) - 1u;
    uint32_t b3 = ((o >> 24) & 0xFFu) - 1u;
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
}

static void quant_act_cpu(const float *x, int rows, int K, uint16_t *ad, uint32_t *aq) {
    int n_q8 = K >> 5;
    int q_stride = K >> 2;
    for (int r = 0; r < rows; r++) {
        for (int b = 0; b < n_q8; b++) {
            const float *xb = x + (size_t)r * K + (size_t)b * 32;
            float amax = 0.0f;
            for (int i = 0; i < 32; i++) { float a = fabsf(xb[i]); if (a > amax) amax = a; }
            float d = amax / 127.0f;
            float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            ad[(size_t)r * n_q8 + b] = f32_to_f16(d);
            uint8_t q[32];
            for (int i = 0; i < 32; i++) {
                int v = (int)lrintf(xb[i] * inv);
                if (v > 127) v = 127;
                if (v < -127) v = -127;
                q[i] = (uint8_t)(int8_t)v;
            }
            memcpy(aq + (size_t)r * q_stride + (size_t)b * 8, q, 32);
        }
    }
}

static float dot_row_cpu(const void *w_base, uint32_t w_type, size_t row_global, int K,
                         const uint16_t *ad, const uint32_t *aq) {
    if (w_type == AWZEAL_VK_TYPE_PTQ1_0) {
        size_t n_blk = (size_t)K / 128u;
        const uint32_t *w_row = (const uint32_t *)w_base + row_global * n_blk * 7u;
        float acc = 0.0f;
        for (size_t i = 0; i < n_blk; i++) {
            const uint32_t *wb = w_row + i * 7u;
            float d0 = f16_to_f32((uint16_t)(wb[6] >> 16));
            uint32_t ev[6], od[6];
            for (int j = 0; j < 6; j++) {
                ev[j] = wb[j] & 0x00FF00FFu;
                od[j] = (wb[j] >> 8) & 0x00FF00FFu;
            }
            const uint32_t *a = aq + i * 32u;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < 4; j++) s0 = dp4a_cpu(trits4_cpu(ev[j], od[j], 1u),  a[j],      s0);
            for (int j = 0; j < 4; j++) s0 = dp4a_cpu(trits4_cpu(ev[j], od[j], 3u),  a[4 + j],  s0);
            for (int j = 0; j < 4; j++) s1 = dp4a_cpu(trits4_cpu(ev[j], od[j], 9u),  a[8 + j],  s1);
            for (int j = 0; j < 4; j++) s1 = dp4a_cpu(trits4_cpu(ev[j], od[j], 27u), a[12 + j], s1);
            for (int j = 0; j < 4; j++) s2 = dp4a_cpu(trits4_cpu(ev[j], od[j], 81u), a[16 + j], s2);
            s2 = dp4a_cpu(trits4_cpu(ev[4], od[4], 1u), a[20], s2);
            s2 = dp4a_cpu(trits4_cpu(ev[5], od[5], 1u), a[21], s2);
            s2 = dp4a_cpu(trits4_cpu(ev[4], od[4], 3u), a[22], s2);
            s2 = dp4a_cpu(trits4_cpu(ev[5], od[5], 3u), a[23], s2);
            s3 = dp4a_cpu(trits4_cpu(ev[4], od[4], 9u),  a[24], s3);
            s3 = dp4a_cpu(trits4_cpu(ev[5], od[5], 9u),  a[25], s3);
            s3 = dp4a_cpu(trits4_cpu(ev[4], od[4], 27u), a[26], s3);
            s3 = dp4a_cpu(trits4_cpu(ev[5], od[5], 27u), a[27], s3);
            s3 = dp4a_cpu(trits4_cpu(ev[4], od[4], 81u), a[28], s3);
            s3 = dp4a_cpu(trits4_cpu(ev[5], od[5], 81u), a[29], s3);
            uint32_t qh01 = ((wb[6] & 0xFFFFu) << 16) | (wb[6] & 0xFFFFu);
            uint32_t qev = qh01 & 0x00FF00FFu, qod = (qh01 >> 8) & 0x00FF00FFu;
            uint32_t qh_lo = (trits4_cpu(qev, qod, 1u) & 0xFFFFu) | ((trits4_cpu(qev, qod, 3u) & 0xFFFFu) << 16);
            uint32_t qh_hi = (trits4_cpu(qev, qod, 9u) & 0xFFFFu) | ((trits4_cpu(qev, qod, 27u) & 0xFFFFu) << 16);
            s3 = dp4a_cpu(qh_lo, a[30], s3);
            s3 = dp4a_cpu(qh_hi, a[31], s3);
            float blk = f16_to_f32(ad[i * 4 + 0]) * (float)s0
                      + f16_to_f32(ad[i * 4 + 1]) * (float)s1
                      + f16_to_f32(ad[i * 4 + 2]) * (float)s2
                      + f16_to_f32(ad[i * 4 + 3]) * (float)s3;
            acc += d0 * blk;
        }
        return acc;
    } else if (w_type == AWZEAL_VK_TYPE_PQ2_0) {
        size_t n_blk = (size_t)K / 128u;
        const uint8_t *w_row = (const uint8_t *)w_base + row_global * n_blk * 34u;
        float acc = 0.0f;
        for (size_t i = 0; i < n_blk; i++) {
            const uint8_t *wb = w_row + i * 34u;
            uint16_t dh; memcpy(&dh, wb, 2);
            float d0 = f16_to_f32(dh);
            float blk = 0.0f;
            for (int k = 0; k < 4; k++) {
                const uint8_t *qs = wb + 2 + k * 8;
                const uint32_t *a = aq + (i * 8u + (size_t)k * 2u) * 4u;
                int32_t s = 0;
                for (int j = 0; j < 8; j++) {
                    uint8_t b = qs[j];
                    uint32_t w4 = (((uint32_t)((b >> 0) & 3u) - 1u) & 0xFFu)
                                | ((((uint32_t)((b >> 2) & 3u) - 1u) & 0xFFu) << 8)
                                | ((((uint32_t)((b >> 4) & 3u) - 1u) & 0xFFu) << 16)
                                | ((((uint32_t)((b >> 6) & 3u) - 1u) & 0xFFu) << 24);
                    s = dp4a_cpu(w4, a[j], s);
                }
                blk += f16_to_f32(ad[i * 4 + (size_t)k]) * (float)s;
            }
            acc += d0 * blk;
        }
        return acc;
    } else { /* Q8_0 */
        size_t n_q8 = (size_t)K / 32u;
        const uint8_t *w_row = (const uint8_t *)w_base + row_global * n_q8 * 34u;
        float acc = 0.0f;
        for (size_t i = 0; i < n_q8; i++) {
            const uint8_t *wb = w_row + i * 34u;
            uint16_t dh; memcpy(&dh, wb, 2);
            float d0 = f16_to_f32(dh);
            uint32_t q[8]; memcpy(q, wb + 2, 32);
            int32_t s = 0;
            for (int j = 0; j < 8; j++) s = dp4a_cpu(q[j], aq[i * 8u + (size_t)j], s);
            acc += d0 * f16_to_f32(ad[i]) * (float)s;
        }
        return acc;
    }
}

static void moe_cpu_ref(
    const float *x, int B, int H, int inter, int top_k, uint32_t w_type,
    const int32_t *topk_ids, const float *topk_w,
    const void *wg, const void *wu, const void *wd,
    float *y_out, int accumulate
) {
    uint16_t *ad1 = (uint16_t *)malloc((size_t)B * (H >> 5) * sizeof(uint16_t));
    uint32_t *aq1 = (uint32_t *)malloc((size_t)B * (H >> 2) * sizeof(uint32_t));
    quant_act_cpu(x, B, H, ad1, aq1);

    int n_slots = B * top_k;
    float *mid = (float *)malloc((size_t)n_slots * inter * sizeof(float));
    for (int b = 0; b < B; b++) {
        for (int s = 0; s < top_k; s++) {
            int eid = topk_ids[b * top_k + s];
            for (int r = 0; r < inter; r++) {
                size_t rg = (size_t)eid * inter + (size_t)r;
                float g = dot_row_cpu(wg, w_type, rg, H, ad1 + (size_t)b * (H >> 5), aq1 + (size_t)b * (H >> 2));
                float u = dot_row_cpu(wu, w_type, rg, H, ad1 + (size_t)b * (H >> 5), aq1 + (size_t)b * (H >> 2));
                float silu = g / (1.0f + expf(-g));
                mid[(size_t)(b * top_k + s) * inter + r] = silu * u;
            }
        }
    }

    uint16_t *ad2 = (uint16_t *)malloc((size_t)n_slots * (inter >> 5) * sizeof(uint16_t));
    uint32_t *aq2 = (uint32_t *)malloc((size_t)n_slots * (inter >> 2) * sizeof(uint32_t));
    quant_act_cpu(mid, n_slots, inter, ad2, aq2);

    for (int b = 0; b < B; b++) {
        for (int r = 0; r < H; r++) {
            float total = accumulate ? y_out[(size_t)b * H + r] : 0.0f;
            for (int s = 0; s < top_k; s++) {
                int idx = b * top_k + s;
                int eid = topk_ids[idx];
                size_t rg = (size_t)eid * H + (size_t)r;
                float v = dot_row_cpu(wd, w_type, rg, inter,
                                      ad2 + (size_t)idx * (inter >> 5),
                                      aq2 + (size_t)idx * (inter >> 2));
                total += topk_w[idx] * v;
            }
            y_out[(size_t)b * H + r] = total;
        }
    }
    free(ad1); free(aq1); free(mid); free(ad2); free(aq2);
}

static void *alloc_random_weights(uint32_t w_type, int n_exp, int M, int K) {
    size_t row_b = (w_type == AWZEAL_VK_TYPE_PTQ1_0) ? ((size_t)K / 128u) * 28u
                 : (w_type == AWZEAL_VK_TYPE_PQ2_0)  ? ((size_t)K / 128u) * 34u
                                                     : ((size_t)K / 32u)  * 34u;
    size_t total = (size_t)n_exp * (size_t)M * row_b;
    uint8_t *buf = (uint8_t *)malloc(total);
    if (!buf) { fprintf(stderr, "OOM allocating %zu bytes\n", total); exit(1); }

    if (w_type == AWZEAL_VK_TYPE_PTQ1_0) {
        size_t n_blk = (size_t)n_exp * (size_t)M * ((size_t)K / 128u);
        uint32_t *w = (uint32_t *)buf;
        for (size_t b = 0; b < n_blk; b++) {
            uint8_t *bp = (uint8_t *)(w + b * 7u);
            for (int i = 0; i < 26; i++) bp[i] = (uint8_t)(xorshift32() % 243u);
            uint16_t d = f32_to_f16(0.015f + 0.01f * (float)(xorshift32() & 7u));
            bp[26] = (uint8_t)(d & 0xFFu);
            bp[27] = (uint8_t)(d >> 8);
        }
    } else if (w_type == AWZEAL_VK_TYPE_PQ2_0) {
        size_t n_blk = (size_t)n_exp * (size_t)M * ((size_t)K / 128u);
        for (size_t b = 0; b < n_blk; b++) {
            uint8_t *bp = buf + b * 34u;
            uint16_t d = f32_to_f16(0.015f + 0.01f * (float)(xorshift32() & 7u));
            bp[0] = (uint8_t)(d & 0xFFu);
            bp[1] = (uint8_t)(d >> 8);
            for (int i = 0; i < 32; i++) {
                uint8_t byte = 0;
                for (int t = 0; t < 4; t++) byte |= (uint8_t)((xorshift32() % 3u) << (t * 2));
                bp[2 + i] = byte;
            }
        }
    } else { /* Q8_0 */
        size_t n_blk = (size_t)n_exp * (size_t)M * ((size_t)K / 32u);
        for (size_t b = 0; b < n_blk; b++) {
            uint8_t *bp = buf + b * 34u;
            uint16_t d = f32_to_f16(0.002f + 0.001f * (float)(xorshift32() & 7u));
            bp[0] = (uint8_t)(d & 0xFFu);
            bp[1] = (uint8_t)(d >> 8);
            for (int i = 0; i < 32; i++) bp[2 + i] = (uint8_t)(int8_t)((int)(xorshift32() % 255u) - 127);
        }
    }
    return buf;
}

static int verify_eq4_router(void) {
    const int H = 2048, n_exp = 256;
    float *x  = (float *)malloc((size_t)H * sizeof(float));
    float *wr = (float *)malloc((size_t)n_exp * H * sizeof(float));
    float *ws = (float *)malloc((size_t)H * sizeof(float));
    for (int i = 0; i < H; i++) { x[i] = rand_sym(0.5f); ws[i] = rand_sym(0.05f); }
    for (int i = 0; i < n_exp * H; i++) wr[i] = rand_sym(0.04f);

    int32_t ids8[8], ids4[4], ids16[16];
    float   w8[8], w4[4], w16[16], sh_s = 0.0f;
    if (awzeal_vk_moe_route_f32(x, wr, ws, 1, H, n_exp, 8,  8, 0, ids8,  w8,  &sh_s) != 0) return -1;
    if (awzeal_vk_moe_route_f32(x, wr, ws, 1, H, n_exp, 4,  8, 1, ids4,  w4,  NULL)  != 0) return -1;
    if (awzeal_vk_moe_route_f32(x, wr, ws, 1, H, n_exp, 16, 8, 1, ids16, w16, NULL)  != 0) return -1;

    float s8 = 0, s4 = 0, s16 = 0;
    for (int i = 0; i < 8;  i++) s8  += w8[i];
    for (int i = 0; i < 4;  i++) { s4 += w4[i]; if (ids4[i] != ids8[i] || fabsf(w4[i] - w8[i]) > 1e-6f) return -1; }
    for (int i = 0; i < 16; i++) s16 += w16[i];
    for (int i = 0; i < 8;  i++) { if (ids16[i] != ids8[i] || fabsf(w16[i] - w8[i]) > 1e-6f) return -1; }

    printf("[ROUTER-EQ4] PASS | top8_sum=%.6f | eq4_k4_sum=%.6f (<1.0) | eq4_k16_sum=%.6f (>1.0) | sh_gate=%.4f\n",
           s8, s4, s16, sh_s);
    free(x); free(wr); free(ws);
    return (fabsf(s8 - 1.0f) < 1e-5f && s4 < 0.999f && s16 > 1.001f) ? 0 : -1;
}

static int run_format_case(const char *label, uint32_t w_type, int n_exp, int H, int inter, int top_k, int bench_iters) {
    float *x      = (float *)malloc((size_t)H * sizeof(float));
    float *wr     = (float *)malloc((size_t)n_exp * H * sizeof(float));
    float *ws     = (float *)malloc((size_t)H * sizeof(float));
    float *y_vk   = (float *)calloc((size_t)H, sizeof(float));
    float *y_cpu  = (float *)calloc((size_t)H, sizeof(float));

    for (int i = 0; i < H; i++) { x[i] = rand_sym(0.6f); ws[i] = rand_sym(0.05f); }
    for (int i = 0; i < n_exp * H; i++) wr[i] = rand_sym(0.04f);

    int32_t topk_ids[16];
    float   topk_w[16], sh_scale = 0.0f;
    if (awzeal_vk_moe_route_f32(x, wr, ws, 1, H, n_exp, top_k, 8, (top_k != 8), topk_ids, topk_w, &sh_scale) != 0) {
        fprintf(stderr, "[%s] route failed\n", label);
        return -1;
    }

    void *wg    = alloc_random_weights(w_type, n_exp, inter, H);
    void *wu    = alloc_random_weights(w_type, n_exp, inter, H);
    void *wd    = alloc_random_weights(w_type, n_exp, H, inter);
    void *wsh_g = alloc_random_weights(AWZEAL_VK_TYPE_Q8_0, 1, inter, H);
    void *wsh_u = alloc_random_weights(AWZEAL_VK_TYPE_Q8_0, 1, inter, H);
    void *wsh_d = alloc_random_weights(AWZEAL_VK_TYPE_Q8_0, 1, H, inter);

    /* Warmup / upload weights to persistent Vulkan cache */
    if (awzeal_vk_moe_forward_with_shared(x, 1, H, inter, n_exp, top_k, w_type,
            topk_ids, topk_w, wg, wu, wd,
            AWZEAL_VK_TYPE_Q8_0, inter, &sh_scale, wsh_g, wsh_u, wsh_d, y_vk) != 0) {
        fprintf(stderr, "[%s] Vulkan MoE forward failed\n", label);
        return -1;
    }

    /* CPU exact reference (routed + shared expert) */
    moe_cpu_ref(x, 1, H, inter, top_k, w_type, topk_ids, topk_w, wg, wu, wd, y_cpu, 0);
    int32_t sh_id = 0;
    moe_cpu_ref(x, 1, H, inter, 1, AWZEAL_VK_TYPE_Q8_0, &sh_id, &sh_scale, wsh_g, wsh_u, wsh_d, y_cpu, 1);

    float max_abs = 0.0f;
    double err2 = 0.0, ref2 = 0.0;
    for (int i = 0; i < H; i++) {
        float diff = fabsf(y_vk[i] - y_cpu[i]);
        if (diff > max_abs) max_abs = diff;
        err2 += (double)diff * diff;
        ref2 += (double)y_cpu[i] * y_cpu[i];
    }
    double rel_l2 = (ref2 > 0.0) ? sqrt(err2 / ref2) : 0.0;

    /* Cached batch=1 latency benchmark */
    double t0 = now_ms();
    for (int it = 0; it < bench_iters; it++) {
        if (awzeal_vk_moe_forward_with_shared(x, 1, H, inter, n_exp, top_k, w_type,
                topk_ids, topk_w, wg, wu, wd,
                AWZEAL_VK_TYPE_Q8_0, inter, &sh_scale, wsh_g, wsh_u, wsh_d, y_vk) != 0) {
            return -1;
        }
    }
    double ms_per_layer = (now_ms() - t0) / (double)bench_iters;

    /* 40-layer single-submit Vulkan Command-Buffer Graph benchmark (CUDA Graph equivalent!) */
    const void *wg_arr[1]  = { wg };
    const void *wu_arr[1]  = { wu };
    const void *wd_arr[1]  = { wd };
    const void *wsg_arr[1] = { wsh_g };
    const void *wsu_arr[1] = { wsh_u };
    const void *wsd_arr[1] = { wsh_d };
    double t1 = now_ms();
    int g_iters = 5;
    for (int it = 0; it < g_iters; it++) {
        if (awzeal_vk_moe_forward_graph(x, 1, H, inter, n_exp, top_k, w_type,
                topk_ids, topk_w, wg_arr, wu_arr, wd_arr,
                AWZEAL_VK_TYPE_Q8_0, inter, &sh_scale, wsg_arr, wsu_arr, wsd_arr,
                1, 40, y_vk) != 0) {
            return -1;
        }
    }
    double graph40_ms = (now_ms() - t1) / (double)g_iters;

    printf("[%-14s] E=%3d H=%4d I=%3d k=%2d | max_abs=%.2e rel_l2=%.2e | 1L=%.3f ms | 40L-Graph=%.2f ms (%.3f ms/L)\n",
           label, n_exp, H, inter, top_k, max_abs, rel_l2, ms_per_layer, graph40_ms, graph40_ms / 40.0);

    free(x); free(wr); free(ws); free(y_vk); free(y_cpu);
    free(wg); free(wu); free(wd); free(wsh_g); free(wsh_u); free(wsh_d);
    return (max_abs < 1e-3f && rel_l2 < 1e-4) ? 0 : -1;
}

int main(void) {
    if (awzeal_vk_moe_init() != 0) {
        fprintf(stderr, "awzeal_vk_moe_init failed\n");
        return 1;
    }
    printf("Vulkan MoE device: %s\n", awzeal_vk_moe_device_name());

    if (verify_eq4_router() != 0) {
        fprintf(stderr, "FAIL: Eq. 4 router verification\n");
        return 2;
    }

    int rc = 0;
    /* Full AitherZeal-35B / Qwen4-35B-A3B MoE geometry: 256 experts, H=2048, inter=512 */
    rc |= run_format_case("PTQ1_0-top8",  AWZEAL_VK_TYPE_PTQ1_0, 256, 2048, 512,  8, 20);
    rc |= run_format_case("PTQ1_0-top16", AWZEAL_VK_TYPE_PTQ1_0, 256, 2048, 512, 16, 10);
    rc |= run_format_case("PQ2_0-top8",   AWZEAL_VK_TYPE_PQ2_0,  256, 2048, 512,  8, 10);
    rc |= run_format_case("Q8_0-top8",    AWZEAL_VK_TYPE_Q8_0,    32, 2048, 512,  8, 10);

    uint64_t disp = 0, hits = 0, misses = 0, up_b = 0;
    awzeal_vk_moe_stats(&disp, &hits, &misses, &up_b);
    printf("Stats: dispatches=%llu cache_hits=%llu cache_misses=%llu uploaded=%.1f MiB\n",
           (unsigned long long)disp, (unsigned long long)hits,
           (unsigned long long)misses, (double)up_b / (1024.0 * 1024.0));

    awzeal_vk_moe_shutdown();
    if (rc != 0) {
        fprintf(stderr, "FAIL: Vulkan MoE parity check failed\n");
        return 3;
    }
    printf("ALL VULKAN MOE PARITY CHECKS PASSED\n");
    return 0;
}
