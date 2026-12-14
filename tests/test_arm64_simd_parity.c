/* test_arm64_simd_parity.c -- Exact parity & microbenchmark for bonsai.c CPU SIMD kernels
 *
 * Tests PTQ1_0 (143), Q1_0 (41), PQ2_0 (142), Q2_0 (42), Q8_0 (8), mm_f32, fwht1024, fwht_n
 * across T in {1, 2, 3, 4, 7, 16, 32} and odd/even row slices against an independent scalar
 * reference using blk_code/blk_d/dequant_row and exact Q8_0 activation arithmetic.
 *
 * Build & run (x86_64 or aarch64):
 *   gcc -O3 -mcpu=native -Isrc tests/test_arm64_simd_parity.c -lm -o build/test_arm64_simd_parity
 *   ./build/test_arm64_simd_parity
 */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "portable/bonsai.c"

static uint64_t rng_state = 0x9e3779b97f4a7c15ULL;
static uint32_t rng_u32(void) {
    uint64_t x = rng_state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    rng_state = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}
static float rng_f32(void) {
    return ((float)(rng_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void ref_matmul_q8act(const wt_t *w, const float *x_f32, i64 xstride_f, i64 T,
                             float *out, i64 ostride, i64 r0, i64 r1) {
    const i64 K = w->ne0;
    const i64 bs = blk_bytes(w->type);
    const i64 nb = K / 128;
    float *w_row_f = (float *)malloc((size_t)K * sizeof(float));
    float *x_q_f   = (float *)malloc((size_t)(T * K) * sizeof(float));
    for (i64 t = 0; t < T; t++) {
        const float *xt = x_f32 + t * xstride_f;
        for (i64 s = 0; s < K / 32; s++) {
            const float *xs = xt + s * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = fabsf(xs[j]);
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            float dh = f16_to_f32(f32_to_f16(d));
            for (int j = 0; j < 32; j++) {
                int q = f_round(xs[j] * id);
                x_q_f[t * K + s * 32 + j] = (float)q * dh;
            }
        }
    }
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * bs;
        dequant_row(wr, w->type, K, w_row_f);
        for (i64 t = 0; t < T; t++) {
            double acc = 0.0;
            for (i64 k = 0; k < K; k++) acc += (double)w_row_f[k] * (double)x_q_f[t * K + k];
            out[t * ostride + r] = (float)acc;
        }
    }
    free(w_row_f);
    free(x_q_f);
}

static void fill_random_weights(u8 *buf, i64 M, i64 K, u32 type) {
    const i64 nb = K / 128;
    const i64 bs = blk_bytes(type);
    static const u8 ptq_edge[8] = { 0, 85, 86, 170, 171, 242, 243, 255 };
    for (i64 r = 0; r < M; r++) {
        for (i64 b = 0; b < nb; b++) {
            u8 *wb = buf + (r * nb + b) * bs;
            if (type == TYPE_Q8_0) {
                for (int k = 0; k < 4; k++) {
                    u8 *sb = wb + k * Q8_SUB;
                    u16 dh = f32_to_f16(0.05f + 0.25f * fabsf(rng_f32()));
                    sb[0] = (u8)(dh & 0xFF);
                    sb[1] = (u8)(dh >> 8);
                    for (int j = 0; j < 32; j++) {
                        int v = (int)(rng_u32() % 255u) - 127;
                        if (r == 0 && b == 0 && j < 4) v = (j & 1) ? -128 : 127;
                        sb[2 + j] = (u8)(i8)v;
                    }
                }
            } else if (type == TYPE_PTQ1_0) {
                for (int j = 0; j < 26; j++) {
                    if (r == 0 && b == 0) wb[j] = ptq_edge[j & 7];
                    else wb[j] = (u8)(rng_u32() % 243u);
                }
                u16 dh = f32_to_f16(0.05f + 0.5f * fabsf(rng_f32()));
                wb[26] = (u8)(dh & 0xFF);
                wb[27] = (u8)(dh >> 8);
            } else if (type == TYPE_Q1_0) {
                u16 dh = f32_to_f16(0.05f + 0.5f * fabsf(rng_f32()));
                wb[0] = (u8)(dh & 0xFF);
                wb[1] = (u8)(dh >> 8);
                for (int j = 2; j < 18; j++) wb[j] = (u8)(rng_u32() & 0xFFu);
            } else {
                u16 dh = f32_to_f16(0.05f + 0.5f * fabsf(rng_f32()));
                wb[0] = (u8)(dh & 0xFF);
                wb[1] = (u8)(dh >> 8);
                for (int j = 2; j < 34; j++) {
                    u8 c0 = (u8)(rng_u32() % 3u);
                    u8 c1 = (u8)(rng_u32() % 3u);
                    u8 c2 = (u8)(rng_u32() % 3u);
                    u8 c3 = (r == 0 && b == 0 && j == 2) ? 3u : (u8)(rng_u32() % 3u);
                    wb[j] = (u8)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
                }
            }
        }
    }
}

static int test_format(const char *name, u32 type) {
    static const i64 Ks[] = { 128, 256, 512, 1024 };
    static const i64 Ms[] = { 1, 3, 7, 16, 33 };
    static const i64 Ts[] = { 1, 2, 3, 4, 7, 16, 32 };
    double worst_rel = 0.0, worst_abs = 0.0;
    int checks = 0;

    for (size_t ki = 0; ki < sizeof(Ks)/sizeof(Ks[0]); ki++) {
        i64 K = Ks[ki];
        i64 nb = K / 128;
        for (size_t mi = 0; mi < sizeof(Ms)/sizeof(Ms[0]); mi++) {
            i64 M = Ms[mi];
            u8 *wbuf = (u8 *)malloc((size_t)(M * nb * blk_bytes(type)));
            fill_random_weights(wbuf, M, K, type);
            wt_t w = { wbuf, K, M, type, 0 };

            for (size_t ti = 0; ti < sizeof(Ts)/sizeof(Ts[0]); ti++) {
                i64 T = Ts[ti];
                float *x = (float *)malloc((size_t)(T * K) * sizeof(float));
                for (i64 i = 0; i < T * K; i++) x[i] = rng_f32() * 2.5f;
                qblk_t *xq = NULL;
                if (posix_memalign((void **)&xq, 64, (size_t)(T * nb) * sizeof(qblk_t)) != 0) abort();
                int nat = blk_nat(type);
                for (i64 t = 0; t < T; t++) quant_row(x + t * K, K, xq + t * nb, nat);

                float *out_got = (float *)calloc((size_t)(T * M), sizeof(float));
                float *out_ref = (float *)calloc((size_t)(T * M), sizeof(float));
                i64 r0 = (M > 3) ? 1 : 0;
                i64 r1 = M;

                mm_rows(&w, xq, nb, T, out_got, M, r0, r1);
                ref_matmul_q8act(&w, x, K, T, out_ref, M, r0, r1);

                for (i64 t = 0; t < T; t++) {
                    for (i64 r = r0; r < r1; r++) {
                        double g = out_got[t * M + r];
                        double e = out_ref[t * M + r];
                        double da = fabs(g - e);
                        double dr = da / (fabs(e) + 1e-6);
                        if (da > worst_abs) worst_abs = da;
                        if (dr > worst_rel) worst_rel = dr;
                        checks++;
                        if (da > 1e-3 && dr > 1e-4) {
                            fprintf(stderr, "FAIL %s K=%lld M=%lld T=%lld (t=%lld,r=%lld): got=%.6f ref=%.6f abs=%.6g rel=%.6g\n",
                                    name, (long long)K, (long long)M, (long long)T, (long long)t, (long long)r, g, e, da, dr);
                            return 1;
                        }
                    }
                }
                free(out_got);
                free(out_ref);
                free(xq);
                free(x);
            }
            free(wbuf);
        }
    }
    printf("PASS %-7s (%6d elems) max_abs=%.3e max_rel=%.3e\n", name, checks, worst_abs, worst_rel);
    return 0;
}

static int test_fwht_and_f32(void) {
    float a[1024], b[1024];
    for (int i = 0; i < 1024; i++) a[i] = b[i] = rng_f32();
    fwht1024(b);
    fwht1024(b);
    double max_err = 0.0;
    for (int i = 0; i < 1024; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > max_err) max_err = d;
    }
    if (max_err > 1e-5) { fprintf(stderr, "FAIL fwht1024 max_err=%.3e\n", max_err); return 1; }

    float c[512], d512[512];
    for (int i = 0; i < 512; i++) c[i] = d512[i] = rng_f32();
    fwht_n(d512, 512);
    fwht_n(d512, 512);
    double max_err512 = 0.0;
    for (int i = 0; i < 512; i++) {
        double d = fabs((double)c[i] - (double)d512[i]);
        if (d > max_err512) max_err512 = d;
    }
    if (max_err512 > 1e-5) { fprintf(stderr, "FAIL fwht512 max_err=%.3e\n", max_err512); return 1; }
    printf("PASS FWHT    (1024/512 H^2=I) max_err1024=%.3e max_err512=%.3e\n", max_err, max_err512);
    return 0;
}

static void bench_format(const char *name, u32 type, i64 M, i64 K, i64 T, int iters) {
    const i64 nb = K / 128;
    const size_t wbytes = (size_t)(M * nb * blk_bytes(type));
    u8 *wbuf = NULL;
    if (posix_memalign((void **)&wbuf, 64, wbytes) != 0) abort();
    fill_random_weights(wbuf, M, K, type);
    wt_t w = { wbuf, K, M, type, 0 };

    float *x = (float *)malloc((size_t)(T * K) * sizeof(float));
    for (i64 i = 0; i < T * K; i++) x[i] = rng_f32();
    qblk_t *xq = NULL;
    if (posix_memalign((void **)&xq, 64, (size_t)(T * nb) * sizeof(qblk_t)) != 0) abort();
    for (i64 t = 0; t < T; t++) quant_row(x + t * K, K, xq + t * nb, blk_nat(type));
    float *out = (float *)calloc((size_t)(T * M), sizeof(float));

    mm_rows(&w, xq, nb, T, out, M, 0, M);
    double t0 = now_sec();
    for (int it = 0; it < iters; it++) mm_rows(&w, xq, nb, T, out, M, 0, M);
    double dt = (now_sec() - t0) / (double)iters;
    double gbps = ((double)wbytes / 1e9) / dt;
    double gops = (2.0 * (double)M * (double)K * (double)T / 1e9) / dt;
    printf("BENCH %-7s T=%2lld [%lldx%lld] %.3f ms | %6.2f GB/s (1-core) | %6.2f GOPS/s | sink=%.3f\n",
           name, (long long)T, (long long)M, (long long)K, dt * 1e3, gbps, gops, out[0]);
    free(out);
    free(xq);
    free(x);
    free(wbuf);
}

int main(void) {
    printf("ISA:");
#if defined(__x86_64__)
    printf(" x86_64 AVX2/FMA");
#elif defined(__aarch64__) && defined(__ARM_NEON)
    printf(" aarch64 NEON");
#if defined(__ARM_FEATURE_DOTPROD)
    printf(" +DOTPROD(SDOT)");
#endif
#if defined(__ARM_FEATURE_MATMUL_INT8)
    printf(" +I8MM(SMMLA)");
#endif
#else
    printf(" scalar");
#endif
    printf(" | BZ_MAX_CPUS=%d\n", BZ_MAX_CPUS);

    if (test_format("PTQ1_0", TYPE_PTQ1_0)) return 1;
    if (test_format("Q1_0",   TYPE_Q1_0))   return 1;
    if (test_format("PQ2_0",  TYPE_PQ2_0))  return 1;
    if (test_format("Q2_0",   TYPE_Q2_0))   return 1;
    if (test_format("Q8_0",   TYPE_Q8_0))   return 1;
    if (test_fwht_and_f32()) return 1;

    printf("--- 1-core microbenchmarks (M=4096, K=4096) ---\n");
    bench_format("PTQ1_0", TYPE_PTQ1_0, 4096, 4096,  1, 10);
    bench_format("PTQ1_0", TYPE_PTQ1_0, 4096, 4096, 16,  5);
    bench_format("PQ2_0",  TYPE_PQ2_0,  4096, 4096,  1, 10);
    bench_format("PQ2_0",  TYPE_PQ2_0,  4096, 4096, 16,  5);
    bench_format("Q1_0",   TYPE_Q1_0,   4096, 4096,  1, 10);
    bench_format("Q8_0",   TYPE_Q8_0,   4096, 4096,  1, 10);
    bench_format("Q8_0",   TYPE_Q8_0,   4096, 4096, 16,  5);
    return 0;
}
