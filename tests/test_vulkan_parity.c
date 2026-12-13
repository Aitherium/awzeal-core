/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * test_vulkan_parity.c -- Live Vulkan Compute vs CPU reference parity across all 5 awzeal formats:
 *   PTQ1_0 (143), PQ2_0 (142), Q2_0 (42), Q1_0 (41), Q8_0 (8), plus subset lm_head scoring.
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "portable/bonsai.h"

extern int awzeal_vulkan_init(bz_gpu_hooks_t *out_hooks, uint32_t gpu_permille);
extern const char *awzeal_vulkan_device_name(void);
extern void awzeal_vulkan_stats(uint64_t *uploads, uint64_t *bytes_mb, uint64_t *calls, uint64_t *subset_calls);

static float f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | (0xFFu << 23) | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static uint16_t f32_to_f16(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    uint16_t s = (uint16_t)((bits >> 16) & 0x8000u);
    int32_t e = (int32_t)((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t m = bits & 0x7FFFFFu;
    if (e <= 0) return s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint16_t)e << 10) | (uint16_t)(m >> 13));
}

static uint32_t rng_state = 0x12345678u;
static uint32_t xorshift32(void) {
    uint32_t x = rng_state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    rng_state = x;
    return x;
}

static int32_t dp4a_ref(uint32_t a, uint32_t b) {
    int32_t s = 0;
    for (int i = 0; i < 4; i++) {
        int8_t va = (int8_t)((a >> (i * 8)) & 0xFFu);
        int8_t vb = (int8_t)((b >> (i * 8)) & 0xFFu);
        s += (int32_t)va * (int32_t)vb;
    }
    return s;
}

static uint32_t trits4_ref(uint32_t ev, uint32_t od, uint32_t p3) {
    uint32_t e = ((ev * p3) & 0x00FF00FFu) * 3u;
    uint32_t o = ((od * p3) & 0x00FF00FFu) * 3u;
    uint32_t b0 = ((e >> 8) & 0xFFu) - 1u;
    uint32_t b1 = ((o >> 8) & 0xFFu) - 1u;
    uint32_t b2 = ((e >> 24) & 0xFFu) - 1u;
    uint32_t b3 = ((o >> 24) & 0xFFu) - 1u;
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
}

static uint32_t pq2_ref(uint32_t b) {
    uint32_t w0 = ((b >> 0) & 3u) - 1u;
    uint32_t w1 = ((b >> 2) & 3u) - 1u;
    uint32_t w2 = ((b >> 4) & 3u) - 1u;
    uint32_t w3 = ((b >> 6) & 3u) - 1u;
    return (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w2 & 0xFFu) << 16) | ((w3 & 0xFFu) << 24);
}

static uint32_t q1_ref(uint32_t nib) {
    uint32_t w0 = (nib & 1u) ? 1u : 0xFFu;
    uint32_t w1 = (nib & 2u) ? 1u : 0xFFu;
    uint32_t w2 = (nib & 4u) ? 1u : 0xFFu;
    uint32_t w3 = (nib & 8u) ? 1u : 0xFFu;
    return w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
}

static float cpu_dot_row(const uint8_t *w_base, uint32_t w_type, uint32_t row, uint32_t K,
                         const uint32_t *ad, const uint32_t *aq) {
    uint32_t n_blk = K >> 7;
    uint32_t n_q8 = K >> 5;
    float acc = 0.0f;
    if (w_type == 143u) {
        const uint32_t *wr = (const uint32_t *)w_base + (size_t)row * n_blk * 7u;
        for (uint32_t i = 0; i < n_blk; i++) {
            const uint32_t *wb = wr + i * 7u;
            float d0 = f16_to_f32((uint16_t)(wb[6] >> 16));
            uint32_t ev[6], od[6];
            for (int j = 0; j < 6; j++) { ev[j] = wb[j] & 0x00FF00FFu; od[j] = (wb[j] >> 8) & 0x00FF00FFu; }
            const uint32_t *a = aq + i * 32u;
            int32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int j = 0; j < 4; j++) s0 += dp4a_ref(trits4_ref(ev[j], od[j], 1u), a[j]);
            for (int j = 0; j < 4; j++) s0 += dp4a_ref(trits4_ref(ev[j], od[j], 3u), a[4 + j]);
            for (int j = 0; j < 4; j++) s1 += dp4a_ref(trits4_ref(ev[j], od[j], 9u), a[8 + j]);
            for (int j = 0; j < 4; j++) s1 += dp4a_ref(trits4_ref(ev[j], od[j], 27u), a[12 + j]);
            for (int j = 0; j < 4; j++) s2 += dp4a_ref(trits4_ref(ev[j], od[j], 81u), a[16 + j]);
            s2 += dp4a_ref(trits4_ref(ev[4], od[4], 1u), a[20]);
            s2 += dp4a_ref(trits4_ref(ev[5], od[5], 1u), a[21]);
            s2 += dp4a_ref(trits4_ref(ev[4], od[4], 3u), a[22]);
            s2 += dp4a_ref(trits4_ref(ev[5], od[5], 3u), a[23]);
            s3 += dp4a_ref(trits4_ref(ev[4], od[4], 9u), a[24]);
            s3 += dp4a_ref(trits4_ref(ev[5], od[5], 9u), a[25]);
            s3 += dp4a_ref(trits4_ref(ev[4], od[4], 27u), a[26]);
            s3 += dp4a_ref(trits4_ref(ev[5], od[5], 27u), a[27]);
            s3 += dp4a_ref(trits4_ref(ev[4], od[4], 81u), a[28]);
            s3 += dp4a_ref(trits4_ref(ev[5], od[5], 81u), a[29]);
            uint32_t qh01 = ((wb[6] & 0xFFFFu) << 16) | (wb[6] & 0xFFFFu);
            uint32_t qev = qh01 & 0x00FF00FFu, qod = (qh01 >> 8) & 0x00FF00FFu;
            uint32_t t01 = trits4_ref(qev, qod, 1u), t11 = trits4_ref(qev, qod, 3u);
            uint32_t t21 = trits4_ref(qev, qod, 9u), t31 = trits4_ref(qev, qod, 27u);
            s3 += dp4a_ref((t01 & 0xFFFFu) | ((t11 & 0xFFFFu) << 16), a[30]);
            s3 += dp4a_ref((t21 & 0xFFFFu) | ((t31 & 0xFFFFu) << 16), a[31]);
            acc += d0 * (f16_to_f32((uint16_t)ad[i * 4 + 0]) * (float)s0
                       + f16_to_f32((uint16_t)ad[i * 4 + 1]) * (float)s1
                       + f16_to_f32((uint16_t)ad[i * 4 + 2]) * (float)s2
                       + f16_to_f32((uint16_t)ad[i * 4 + 3]) * (float)s3);
        }
    } else if (w_type == 142u || w_type == 42u) {
        const uint16_t *wr = (const uint16_t *)w_base + (size_t)row * n_blk * 17u;
        for (uint32_t i = 0; i < n_blk; i++) {
            const uint16_t *wb = wr + i * 17u;
            float d0 = f16_to_f32(wb[0]);
            const uint8_t *qs = (const uint8_t *)(wb + 1);
            float bs = 0.0f;
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t *a = aq + (i * 8u + k * 2u) * 4u;
                int32_t s = 0;
                for (int b = 0; b < 8; b++) s += dp4a_ref(pq2_ref(qs[k * 8 + b]), a[b]);
                bs += f16_to_f32((uint16_t)ad[i * 4 + k]) * (float)s;
            }
            acc += d0 * bs;
        }
    } else if (w_type == 41u) {
        const uint16_t *wr = (const uint16_t *)w_base + (size_t)row * n_blk * 9u;
        for (uint32_t i = 0; i < n_blk; i++) {
            const uint16_t *wb = wr + i * 9u;
            float d0 = f16_to_f32(wb[0]);
            const uint8_t *qs = (const uint8_t *)(wb + 1);
            float bs = 0.0f;
            for (uint32_t k = 0; k < 4; k++) {
                const uint32_t *a = aq + (i * 8u + k * 2u) * 4u;
                uint32_t q;
                memcpy(&q, qs + k * 4, 4);
                int32_t s = 0;
                for (int b = 0; b < 8; b++) s += dp4a_ref(q1_ref((q >> (b * 4)) & 0xFu), a[b]);
                bs += f16_to_f32((uint16_t)ad[i * 4 + k]) * (float)s;
            }
            acc += d0 * bs;
        }
    } else if (w_type == 8u) {
        const uint16_t *wr = (const uint16_t *)w_base + (size_t)row * n_q8 * 17u;
        for (uint32_t sbi = 0; sbi < n_q8; sbi++) {
            const uint16_t *sb = wr + sbi * 17u;
            const uint32_t *a = aq + sbi * 8u;
            int32_t s = 0;
            for (int b = 0; b < 8; b++) {
                uint32_t w32;
                memcpy(&w32, sb + 1 + b * 2, 4);
                s += dp4a_ref(w32, a[b]);
            }
            acc += f16_to_f32(sb[0]) * f16_to_f32((uint16_t)ad[sbi]) * (float)s;
        }
    }
    return acc;
}

static int run_type_check(const bz_gpu_hooks_t *h, uint32_t w_type, const char *name, size_t blk_bytes) {
    const uint32_t M = 64, K = 512, T = 4;
    const uint32_t n_blk = K >> 7, n_q8 = K >> 5;
    size_t w_bytes = (size_t)M * n_blk * blk_bytes;
    uint8_t *w = (uint8_t *)calloc(1, w_bytes);
    uint32_t *act_d = (uint32_t *)calloc((size_t)T * n_q8, sizeof(uint32_t));
    int8_t *act_qs = (int8_t *)calloc((size_t)T * K, 1);
    float *out_gpu = (float *)calloc((size_t)T * M, sizeof(float));

    for (size_t i = 0; i < w_bytes; i++) w[i] = (uint8_t)(xorshift32() & 0xFFu);
    /* Write clean finite f16 scales so no NaN/Inf from random bytes */
    for (uint32_t r = 0; r < M; r++) {
        if (w_type == 143u) {
            uint32_t *wr = (uint32_t *)w + (size_t)r * n_blk * 7u;
            for (uint32_t b = 0; b < n_blk; b++) {
                uint16_t sc = f32_to_f16(0.01f * (float)(1 + (xorshift32() % 9)));
                wr[b * 7 + 6] = (wr[b * 7 + 6] & 0xFFFFu) | ((uint32_t)sc << 16);
                /* Clamp base-3 packed bytes to 0..242 (valid 5-trit range) */
                uint8_t *tb = (uint8_t *)(wr + b * 7);
                for (int k = 0; k < 26; k++) tb[k] = (uint8_t)(tb[k] % 243u);
            }
        } else if (w_type == 8u) {
            uint16_t *wr = (uint16_t *)w + (size_t)r * n_q8 * 17u;
            for (uint32_t s = 0; s < n_q8; s++) wr[s * 17] = f32_to_f16(0.005f * (float)(1 + (xorshift32() % 7)));
        } else {
            uint32_t stride_h = (w_type == 41u) ? 9u : 17u;
            uint16_t *wr = (uint16_t *)w + (size_t)r * n_blk * stride_h;
            for (uint32_t b = 0; b < n_blk; b++) {
                wr[b * stride_h] = f32_to_f16(0.01f * (float)(1 + (xorshift32() % 9)));
                if (w_type == 142u || w_type == 42u) {
                    /* Clamp 2-bit trits to {0, 1, 2} -> {-1, 0, +1} */
                    uint8_t *qs = (uint8_t *)(wr + b * stride_h + 1);
                    for (int k = 0; k < 32; k++) {
                        uint8_t v = 0;
                        for (int j = 0; j < 4; j++) v |= (uint8_t)((xorshift32() % 3u) << (j * 2));
                        qs[k] = v;
                    }
                }
            }
        }
    }
    for (size_t i = 0; i < (size_t)T * n_q8; i++) act_d[i] = f32_to_f16(0.02f * (float)(1 + (xorshift32() % 5)));
    for (size_t i = 0; i < (size_t)T * K; i++) act_qs[i] = (int8_t)((int)(xorshift32() % 127u) - 63);

    int rc = h->matmul_submit(h->ctx, w, w_type, M, K, 0, M, act_d, act_qs, T, out_gpu, M);
    uint64_t gpu_us = 0;
    if (rc == 0) rc = h->matmul_sync(h->ctx, &gpu_us);
    if (rc != 0) {
        fprintf(stderr, "FAIL %s: submit/sync rc=%d\n", name, rc);
        return 1;
    }

    float max_diff = 0.0f;
    for (uint32_t t = 0; t < T; t++) {
        for (uint32_t r = 0; r < M; r++) {
            float ref = cpu_dot_row(w, w_type, r, K, act_d + (size_t)t * n_q8,
                                    (const uint32_t *)(act_qs + (size_t)t * K));
            float got = out_gpu[(size_t)t * M + r];
            float d = fabsf(ref - got);
            if (d > max_diff) max_diff = d;
        }
    }

    /* Also verify subset scoring on 6 arbitrary candidate rows */
    int32_t cands[6] = { 0, 7, 15, 31, 48, 63 };
    float sub_gpu[6] = { 0 };
    rc = h->matmul_subset(h->ctx, w, w_type, M, K, cands, 6, act_d, act_qs, sub_gpu);
    float max_sub_diff = 0.0f;
    for (int i = 0; i < 6; i++) {
        float ref = cpu_dot_row(w, w_type, (uint32_t)cands[i], K, act_d, (const uint32_t *)act_qs);
        float d = fabsf(ref - sub_gpu[i]);
        if (d > max_sub_diff) max_sub_diff = d;
    }

    printf("  %-8s (type=%3u): dense max|d|=%.2e subset max|d|=%.2e gpu_us=%llu %s\n",
           name, w_type, max_diff, max_sub_diff, (unsigned long long)gpu_us,
           (rc == 0 && max_diff < 1e-4f && max_sub_diff < 1e-4f) ? "PASS" : "FAIL");

    free(w); free(act_d); free(act_qs); free(out_gpu);
    return (rc == 0 && max_diff < 1e-4f && max_sub_diff < 1e-4f) ? 0 : 1;
}

int main(void) {
    bz_gpu_hooks_t h;
    int rc = awzeal_vulkan_init(&h, 1000);
    if (rc != 0) {
        fprintf(stderr, "awzeal_vulkan_init failed rc=%d\n", rc);
        return 2;
    }
    printf("[test_vulkan_parity] device=\"%s\"\n", awzeal_vulkan_device_name());
    int fail = 0;
    fail |= run_type_check(&h, 143u, "PTQ1_0", 28u);
    fail |= run_type_check(&h, 142u, "PQ2_0",  34u);
    fail |= run_type_check(&h, 42u,  "Q2_0",   34u);
    fail |= run_type_check(&h, 41u,  "Q1_0",   18u);
    fail |= run_type_check(&h, 8u,   "Q8_0",   136u);

    uint64_t up = 0, mb = 0, calls = 0, sub = 0;
    awzeal_vulkan_stats(&up, &mb, &calls, &sub);
    printf("[test_vulkan_parity] stats: uploads=%llu calls=%llu subset_calls=%llu => %s\n",
           (unsigned long long)up, (unsigned long long)calls, (unsigned long long)sub,
           fail == 0 ? "ALL 5 FORMATS EXACT PARITY PASS" : "FAILED");
    return fail;
}
