/* test_bonsai_q4k.c -- Focused C unit test for GGML_TYPE_Q4_K in src/portable/bonsai.c.
 *
 * Verifies:
 *   1. blk_bytes(TYPE_Q4_K) == 72, blk_nat(TYPE_Q4_K) == 2, Q4K_BLK == 144.
 *   2. get_scale_min_k4 bit-packing across all 8 sub-blocks (j=0..7, full 0..63 range).
 *   3. dequant_row(..., TYPE_Q4_K, K, ...) bit-exact match vs ggml reference for K=256 and K=512.
 *   4. mm_q4k_rows accuracy for T=1 (decode fast path), T=5 (batched prefill), partial row slices
 *      (r0..r1), and bz_eval_subset single-row (&tmp - row) addressing against fp64 oracles.
 *
 * Build & run both AVX2 and forced-scalar paths:
 *   cc -O3 -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-function -Isrc -Isrc/portable \
 *      tests/test_bonsai_q4k.c -lm -o build/test_bonsai_q4k_avx2 && ./build/test_bonsai_q4k_avx2
 *   cc -O3 -mavx2 -mfma -mf16c -DBZ_FORCE_SCALAR -Wall -Wextra -Wno-unused-function -Isrc -Isrc/portable \
 *      tests/test_bonsai_q4k.c -lm -o build/test_bonsai_q4k_scalar && ./build/test_bonsai_q4k_scalar
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "../src/portable/bonsai.c"

static uint64_t rng_state = 0x517cc1b727220a95ULL;
static uint32_t rng_u32(void) {
    rng_state ^= rng_state << 13;
    rng_state ^= rng_state >> 7;
    rng_state ^= rng_state << 17;
    return (uint32_t)(rng_state >> 32);
}
static float rng_f32(float lo, float hi) {
    float u = (float)(rng_u32() & 0x00FFFFFFu) / (float)0x01000000u;
    return lo + (hi - lo) * u;
}

/* Pack 8 6-bit scales + 8 6-bit mins into ggml Q4_K scales[12] layout */
static void pack_scales_k4(const uint8_t sc[8], const uint8_t mn[8], uint8_t out[12]) {
    for (int j = 0; j < 4; j++) {
        out[j]     = (uint8_t)((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        out[j + 4] = (uint8_t)((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
        out[j + 8] = (uint8_t)((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
    }
}

/* Reference ggml dequantize_row_q4_K (verbatim layout specification) */
static void ref_dequant_q4k_block(const uint8_t *blk, float out[256]) {
    const float d    = f16_to_f32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
    const float dmin = f16_to_f32((uint16_t)(blk[2] | ((uint16_t)blk[3] << 8)));
    const uint8_t *sc = blk + 4;
    const uint8_t *q  = blk + 16;
    float *y = out;
    int is = 0;
    for (int j = 0; j < 256; j += 64) {
        uint8_t s0, m0, s1, m1;
        if (is < 4) {
            s0 = sc[is] & 63u;
            m0 = sc[is + 4] & 63u;
        } else {
            s0 = (uint8_t)((sc[is + 4] & 0x0Fu) | ((sc[is - 4] >> 6) << 4));
            m0 = (uint8_t)((sc[is + 4] >> 4)    | ((sc[is]     >> 6) << 4));
        }
        int is1 = is + 1;
        if (is1 < 4) {
            s1 = sc[is1] & 63u;
            m1 = sc[is1 + 4] & 63u;
        } else {
            s1 = (uint8_t)((sc[is1 + 4] & 0x0Fu) | ((sc[is1 - 4] >> 6) << 4));
            m1 = (uint8_t)((sc[is1 + 4] >> 4)    | ((sc[is1]     >> 6) << 4));
        }
        const float d1 = d * (float)s0, mm1 = dmin * (float)m0;
        const float d2 = d * (float)s1, mm2 = dmin * (float)m1;
        for (int l = 0; l < 32; l++) *y++ = d1 * (float)(q[l] & 0x0Fu) - mm1;
        for (int l = 0; l < 32; l++) *y++ = d2 * (float)(q[l] >> 4)    - mm2;
        q += 32;
        is += 2;
    }
}

static void fill_random_q4k_block(uint8_t blk[144], int special_mode) {
    uint16_t dh  = f32_to_f16(special_mode == 1 ? 0.0f : rng_f32(0.002f, 0.08f));
    uint16_t dmh = f32_to_f16(special_mode == 1 ? 0.0f : rng_f32(0.001f, 0.06f));
    blk[0] = (uint8_t)(dh & 0xFFu);
    blk[1] = (uint8_t)(dh >> 8);
    blk[2] = (uint8_t)(dmh & 0xFFu);
    blk[3] = (uint8_t)(dmh >> 8);

    uint8_t sc[8], mn[8];
    for (int j = 0; j < 8; j++) {
        if (special_mode == 2) {
            /* Exercise high 2 bits (48..63) and zero values explicitly */
            sc[j] = (uint8_t)((j * 9 + 1) & 63);
            mn[j] = (uint8_t)((63 - j * 7) & 63);
        } else {
            sc[j] = (uint8_t)(rng_u32() & 63u);
            mn[j] = (uint8_t)(rng_u32() & 63u);
        }
    }
    pack_scales_k4(sc, mn, blk + 4);
    for (int i = 0; i < 128; i++) {
        blk[16 + i] = (uint8_t)(rng_u32() & 0xFFu);
    }
}

int main(void) {
    /* 1. Metadata / block geometry checks */
    if (TYPE_Q4_K != 12 || Q4K_BLK != 144 || blk_bytes(TYPE_Q4_K) != 72 || blk_nat(TYPE_Q4_K) != 2) {
        fprintf(stderr, "FAIL: geometry mismatch (type=%d blk=%d bytes=%lld nat=%d)\n",
                TYPE_Q4_K, Q4K_BLK, (long long)blk_bytes(TYPE_Q4_K), blk_nat(TYPE_Q4_K));
        return 1;
    }

    /* 2. Exhaustive scale/min packing round-trip across all 8 sub-blocks */
    for (int iter = 0; iter < 512; iter++) {
        uint8_t sc[8], mn[8], packed[12];
        for (int j = 0; j < 8; j++) {
            sc[j] = (uint8_t)((iter + j * 13) & 63);
            mn[j] = (uint8_t)((iter * 3 + j * 17) & 63);
        }
        pack_scales_k4(sc, mn, packed);
        for (int j = 0; j < 8; j++) {
            u8 d_out = 0, m_out = 0;
            get_scale_min_k4(j, packed, &d_out, &m_out);
            if (d_out != sc[j] || m_out != mn[j]) {
                fprintf(stderr, "FAIL: get_scale_min_k4 iter=%d j=%d got (%u,%u) exp (%u,%u)\n",
                        iter, j, d_out, m_out, sc[j], mn[j]);
                return 1;
            }
        }
    }

    /* 3. dequant_row exact parity for K=256 and K=512 (M=16 rows) */
    const int M_rows = 16;
    const int K = 512;
    const int nb256 = K / 256;
    uint8_t *w_raw = (uint8_t *)malloc((size_t)M_rows * (size_t)nb256 * Q4K_BLK);
    float *w_deq = (float *)malloc((size_t)M_rows * (size_t)K * sizeof(float));
    float *w_ref = (float *)malloc((size_t)M_rows * (size_t)K * sizeof(float));
    if (!w_raw || !w_deq || !w_ref) return 2;

    for (int r = 0; r < M_rows; r++) {
        for (int b = 0; b < nb256; b++) {
            int mode = (r == 0 && b == 0) ? 1 : (r == 1 ? 2 : 0);
            fill_random_q4k_block(w_raw + ((size_t)r * nb256 + b) * Q4K_BLK, mode);
            ref_dequant_q4k_block(w_raw + ((size_t)r * nb256 + b) * Q4K_BLK, w_ref + (size_t)r * K + b * 256);
        }
        dequant_row(w_raw + (size_t)r * nb256 * Q4K_BLK, TYPE_Q4_K, K, w_deq + (size_t)r * K);
        for (int k = 0; k < K; k++) {
            float err = fabsf(w_deq[r * K + k] - w_ref[r * K + k]);
            if (err > 1e-6f) {
                fprintf(stderr, "FAIL: dequant_row r=%d k=%d got=%g ref=%g err=%g\n",
                        r, k, w_deq[r * K + k], w_ref[r * K + k], err);
                return 1;
            }
        }
    }

    /* Also verify K=256 single super-block row */
    float row256_got[256], row256_ref[256];
    dequant_row(w_raw + Q4K_BLK, TYPE_Q4_K, 256, row256_got);
    ref_dequant_q4k_block(w_raw + Q4K_BLK, row256_ref);
    for (int k = 0; k < 256; k++) {
        if (fabsf(row256_got[k] - row256_ref[k]) > 1e-6f) {
            fprintf(stderr, "FAIL: dequant_row K=256 k=%d got=%g ref=%g\n", k, row256_got[k], row256_ref[k]);
            return 1;
        }
    }

    /* 4. mm_q4k_rows dot-product accuracy for T=1 and T=5 */
    const int T_cases[2] = { 1, 5 };
    wt_t wdesc = { w_raw, K, M_rows, TYPE_Q4_K, 0 };
    const i64 xstride = K / 128;

    for (int ci = 0; ci < 2; ci++) {
        int T = T_cases[ci];
        float x_fp32[5 * 512];
        qblk_t xq[5 * 4];
        float out[5 * 16];
        memset(out, 0, sizeof(out));

        for (int t = 0; t < T; t++) {
            for (int k = 0; k < K; k++) x_fp32[t * K + k] = rng_f32(-2.5f, 2.5f);
            quant_row_ex(x_fp32 + t * K, K, xq + t * xstride, blk_nat(TYPE_Q4_K), 0, 0);
        }

        mm_rows(&wdesc, xq, xstride, T, out, M_rows, 0, M_rows);

        double dot_ab = 0.0, norm_a = 0.0, norm_b = 0.0;
        double max_q8_err = 0.0;
        for (int t = 0; t < T; t++) {
            /* Dequantize the Q8_0 activations for exact quantized-kernel oracle */
            float x_q8[512];
            for (int b = 0; b < K / 128; b++) {
                const qblk_t *xb = &xq[t * xstride + b];
                for (int s = 0; s < 4; s++) {
                    for (int j = 0; j < 32; j++) {
                        x_q8[b * 128 + s * 32 + j] = (float)xb->q[s * 32 + j] * xb->sv[2 * s];
                    }
                }
            }
            for (int r = 0; r < M_rows; r++) {
                double ref_q8 = 0.0, ref_fp32 = 0.0;
                for (int k = 0; k < K; k++) {
                    ref_q8   += (double)w_ref[r * K + k] * (double)x_q8[k];
                    ref_fp32 += (double)w_ref[r * K + k] * (double)x_fp32[t * K + k];
                }
                double got = (double)out[t * M_rows + r];
                double q8_err = fabs(got - ref_q8);
                if (q8_err > max_q8_err) max_q8_err = q8_err;
                dot_ab += got * ref_fp32;
                norm_a += got * got;
                norm_b += ref_fp32 * ref_fp32;
            }
        }
        double cos_sim = dot_ab / (sqrt(norm_a) * sqrt(norm_b) + 1e-30);
        if (max_q8_err > 1e-3 || cos_sim < 0.9998) {
            fprintf(stderr, "FAIL: mm_q4k_rows T=%d max_q8_err=%g cos_sim=%.7f\n", T, max_q8_err, cos_sim);
            return 1;
        }
        printf("PASS mm_q4k_rows T=%d: max_q8_err=%.3e cos_sim=%.7f\n", T, max_q8_err, cos_sim);

        /* Verify partial row slicing (r0=3, r1=11) + bz_eval_subset (&tmp - row) */
        if (T == 1) {
            float slice_out[16];
            for (int r = 0; r < M_rows; r++) slice_out[r] = -9999.0f;
            mm_rows(&wdesc, xq, xstride, 1, slice_out, M_rows, 3, 11);
            for (int r = 0; r < M_rows; r++) {
                if (r >= 3 && r < 11) {
                    if (fabsf(slice_out[r] - out[r]) > 1e-6f) {
                        fprintf(stderr, "FAIL: slice r=%d got=%g exp=%g\n", r, slice_out[r], out[r]);
                        return 1;
                    }
                } else if (slice_out[r] != -9999.0f) {
                    fprintf(stderr, "FAIL: slice clobbered out-of-range row %d\n", r);
                    return 1;
                }
            }
            for (int r = 0; r < M_rows; r++) {
                float tmp = 0.0f;
                mm_rows(&wdesc, xq, xstride, 1, &tmp - r, M_rows, r, r + 1);
                if (fabsf(tmp - out[r]) > 1e-6f) {
                    fprintf(stderr, "FAIL: subset row=%d got=%g exp=%g\n", r, tmp, out[r]);
                    return 1;
                }
            }
            printf("PASS mm_q4k_rows row-slice & subset-row parity\n");
        }
    }

    free(w_raw);
    free(w_deq);
    free(w_ref);
#if defined(BZ_FORCE_SCALAR)
    printf("ALL Q4_K C UNIT TESTS PASSED [SCALAR]\n");
#elif defined(__x86_64__)
    printf("ALL Q4_K C UNIT TESTS PASSED [AVX2]\n");
#else
    printf("ALL Q4_K C UNIT TESTS PASSED [NATIVE]\n");
#endif
    return 0;
}
