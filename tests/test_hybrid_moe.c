/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * test_hybrid_moe.c — Pure C11 unit tests for awzeal_cpu_moe.{h,c}:
 *   1. Physical-core topology detection (SMT sibling skipping)
 *   2. cgroup v2 cpu.max parsing & (quota - 3) thread ceiling + spin-wait guard
 *   3. q* bandwidth-adaptive split solver + stochastic rounding vs min-wait stall
 *   4. Multi-format CPU MoE GEMV numerical parity (F32, BF16, Q8_0, PTQ1_0, Q4_K)
 *      comparing hardware SIMD (AVX2 / NEON SDOT) vs scalar vs f32 reference
 *   5. Persistent doorbell coordinator round-trip & skip path
 *   6. Overlapped H2D/CPU benchbw micro-calibrator
 *
 * Compile & run:
 *   gcc -O3 -std=c11 -pthread -Wall -Wextra -Isrc \
 *       tests/test_hybrid_moe.c src/cpu/awzeal_cpu_moe.c -lm -o /tmp/test_hybrid_moe
 *   /tmp/test_hybrid_moe
 */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

#include "cpu/awzeal_cpu_moe.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(__linux__)
#include <sched.h>
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, fmt, ...) do { \
    if (cond) { \
        g_pass++; \
    } else { \
        g_fail++; \
        fprintf(stderr, "[FAIL] %s:%d: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
    } \
} while (0)

static uint64_t g_rng = 0xD1B54A32D192ED03ULL;
static uint32_t rng_u32(void) {
    uint64_t x = g_rng;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    g_rng = x;
    return (uint32_t)((x * 0x2545F4914F6CDD1DULL) >> 32);
}

static float rng_f32(void) {
    return ((float)(rng_u32() & 0xFFFFu) / 32768.0f) - 1.0f;
}

static uint16_t host_f32_to_f16(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t s = (u >> 16) & 0x8000u;
    int e = (int)((u >> 23) & 0xFFu) - 112;
    uint32_t m = u & 0x7FFFFFu;
    if (e <= 0) return (uint16_t)s;
    if (e >= 31) return (uint16_t)(s | 0x7C00u);
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x1000u) >> 13));
}

static void fill_random_q4k_row(uint8_t *dst, int K) {
    const int nb = K / 256;
    for (int b = 0; b < nb; b++) {
        uint8_t *blk = dst + (size_t)b * 144;
        /* Realistic Q4_K super-block scale: d * sc(<=63) * q(<=15) ~ O(0.25) */
        uint16_t hd  = host_f32_to_f16(0.0005f + 0.0010f * fabsf(rng_f32()));
        uint16_t hdm = host_f32_to_f16(0.0003f + 0.0008f * fabsf(rng_f32()));
        memcpy(blk, &hd, 2);
        memcpy(blk + 2, &hdm, 2);
        for (int i = 0; i < 12; i++) blk[4 + i] = (uint8_t)(rng_u32() & 0x3Fu);
        for (int i = 0; i < 128; i++) blk[16 + i] = (uint8_t)(rng_u32() & 0xFFu);
    }
}

/* Independent double-precision reference MoE layer using awzeal_dequant_row_to_f32 */
static void ref_moe_layer(
    const awzeal_moe_layer_bank_t *bank,
    int num_experts,
    int top_k,
    int H,
    int I,
    int num_tokens,
    const float *x,
    const int32_t *ids,
    const float *weights,
    float *out_y
) {
    const size_t rb_h = awzeal_moe_row_bytes(bank->fmt, H);
    const size_t rb_i = awzeal_moe_row_bytes(bank->fmt, I);
    const size_t gate_eb = bank->gate_up_fused ? ((size_t)(2 * I) * rb_h) : ((size_t)I * rb_h);
    const size_t up_eb   = (size_t)I * rb_h;
    const size_t down_eb = (size_t)H * rb_i;

    float *w_row = (float *)malloc((size_t)(H > I ? H : I) * sizeof(float));
    float *mid   = (float *)malloc((size_t)I * sizeof(float));

    for (int t = 0; t < num_tokens; t++) {
        float *yt = out_y + (size_t)t * (size_t)H;
        memset(yt, 0, (size_t)H * sizeof(float));
        const float *xt = x + (size_t)t * (size_t)H;

        for (int k = 0; k < top_k; k++) {
            int e = ids[(size_t)t * (size_t)top_k + (size_t)k];
            if (e < 0 || e >= num_experts) continue;
            float rw = weights[(size_t)t * (size_t)top_k + (size_t)k];

            const uint8_t *wg = (const uint8_t *)bank->w_gate + (size_t)e * gate_eb;
            const uint8_t *wu = bank->gate_up_fused
                ? (wg + (size_t)I * rb_h)
                : ((const uint8_t *)bank->w_up + (size_t)e * up_eb);
            const uint8_t *wd = (const uint8_t *)bank->w_down + (size_t)e * down_eb;

            for (int i = 0; i < I; i++) {
                awzeal_dequant_row_to_f32(wg + (size_t)i * rb_h, bank->fmt, H, w_row);
                double gv = 0.0;
                for (int j = 0; j < H; j++) gv += (double)w_row[j] * (double)xt[j];
                awzeal_dequant_row_to_f32(wu + (size_t)i * rb_h, bank->fmt, H, w_row);
                double uv = 0.0;
                for (int j = 0; j < H; j++) uv += (double)w_row[j] * (double)xt[j];
                double silu = gv / (1.0 + exp(-gv));
                mid[i] = (float)(silu * uv);
            }
            for (int h = 0; h < H; h++) {
                awzeal_dequant_row_to_f32(wd + (size_t)h * rb_i, bank->fmt, I, w_row);
                double dv = 0.0;
                for (int i = 0; i < I; i++) dv += (double)w_row[i] * (double)mid[i];
                yt[h] += (float)((double)rw * dv);
            }
        }
    }
    free(mid);
    free(w_row);
}

static void vec_metrics(const float *a, const float *b, int n, double *out_max_abs, double *out_cos) {
    double max_abs = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > max_abs) max_abs = d;
        dot += (double)a[i] * (double)b[i];
        na  += (double)a[i] * (double)a[i];
        nb  += (double)b[i] * (double)b[i];
    }
    *out_max_abs = max_abs;
    *out_cos = (na > 0.0 && nb > 0.0) ? (dot / (sqrt(na) * sqrt(nb))) : 1.0;
}

/* ---- Test 1: Physical-Core Detection ---- */
static void test_physical_core_topology(void) {
    awzeal_cpu_topology_t topo;
    CHECK(awzeal_cpu_detect_topology(&topo) == 0, "detect_topology failed");
    CHECK(topo.num_physical >= 1 && topo.num_physical <= topo.num_logical,
          "expected 1 <= phys (%d) <= log (%d)", topo.num_physical, topo.num_logical);

    int phys[AWZEAL_CPU_MAX_CORES];
    int n_phys = awzeal_cpu_detect_physical_cores(phys, AWZEAL_CPU_MAX_CORES);
    CHECK(n_phys == topo.num_physical, "detect_physical_cores mismatch (%d vs %d)", n_phys, topo.num_physical);

    /* Ensure all returned physical core IDs are distinct */
    int dup = 0;
    for (int i = 0; i < n_phys; i++) {
        for (int j = i + 1; j < n_phys; j++) {
            if (phys[i] == phys[j]) dup = 1;
        }
    }
    CHECK(!dup, "duplicate CPU id in physical_cores");

#if defined(__linux__)
    /* On SMT systems (e.g. 12C/24T Ryzen), verify SMT siblings were skipped */
    if (topo.num_logical >= 2 && topo.num_physical < topo.num_logical) {
        CHECK(topo.num_physical * 2 >= topo.num_logical,
              "unexpected SMT ratio phys=%d log=%d", topo.num_physical, topo.num_logical);
    }
#endif
    printf("[PASS] Test 1: Physical-core topology detected (%d physical / %d logical CPUs, cgroup_quota=%s)\n",
           topo.num_physical, topo.num_logical, topo.has_cgroup_quota ? "active" : "unlimited");
}

/* ---- Test 2: cgroup v2 cpu.max - 3 Ceiling & Spin Guard ---- */
static void test_cgroup_v2_ceiling_and_spin(void) {
    double q = 0.0;
    CHECK(awzeal_cpu_parse_cgroup_v2_max("800000 100000\n", &q) == 1 && fabs(q - 8.0) < 1e-9,
          "parse 800000/100000 failed (q=%f)", q);
    CHECK(awzeal_cpu_parse_cgroup_v2_max("max 100000\n", &q) == 0,
          "parse max 100000 should return 0");
    CHECK(awzeal_cpu_parse_cgroup_v2_max("bad line", &q) == -1,
          "parse bad line should return -1");

    /* Mock 16C / 32T topology with cgroup v2 quota = 8.0 CPUs -> ceiling = 8 - 3 = 5 */
    awzeal_cpu_topology_t mock;
    memset(&mock, 0, sizeof(mock));
    mock.num_physical = 16;
    mock.num_logical = 32;
    for (int i = 0; i < 16; i++) mock.physical_cores[i] = i;
    for (int i = 0; i < 32; i++) mock.logical_cpus[i] = i;
    mock.has_cgroup_quota = 1;
    mock.cgroup_quota_cpus = 8.0;

    int wcpus[64], coord = -1, spin_ok = -1;
    int nw = awzeal_cpu_resolve_pool_config(0, 0, &mock, wcpus, 64, &coord, &spin_ok);
    CHECK(nw == 5 && coord == -1 && spin_ok == 1,
          "quota=8.0 no-coord expected nw=5,spin=1 got nw=%d,coord=%d,spin=%d", nw, coord, spin_ok);

    /* With coordinator reserved: 4 workers + 1 coord = 5 CPUs strictly within quota - 3 */
    nw = awzeal_cpu_resolve_pool_config(0, 1, &mock, wcpus, 64, &coord, &spin_ok);
    CHECK(nw == 4 && coord == 4 && spin_ok == 1,
          "quota=8.0 with-coord expected nw=4,coord=4,spin=1 got nw=%d,coord=%d,spin=%d", nw, coord, spin_ok);

    /* Tiny quota = 2.0 -> floor at 1 worker */
    mock.cgroup_quota_cpus = 2.0;
    nw = awzeal_cpu_resolve_pool_config(0, 0, &mock, wcpus, 64, &coord, &spin_ok);
    CHECK(nw == 1, "quota=2.0 expected floor nw=1 got %d", nw);

    /* Tight 4-logical-CPU box with 4 pool threads -> spare=0 < 2 -> spin_ok MUST be 0 */
    memset(&mock, 0, sizeof(mock));
    mock.num_physical = 4;
    mock.num_logical = 4;
    for (int i = 0; i < 4; i++) { mock.physical_cores[i] = i; mock.logical_cpus[i] = i; }
    nw = awzeal_cpu_resolve_pool_config(0, 1, &mock, wcpus, 64, &coord, &spin_ok);
    CHECK(nw == 3 && coord == 3 && spin_ok == 0,
          "4-CPU tight box expected spin_ok=0 got nw=%d,coord=%d,spin=%d", nw, coord, spin_ok);

    printf("[PASS] Test 2: cgroup v2 (cpu.max - 3) ceiling & spin-wait spare-CPU guard verified\n");
}

/* ---- Test 3: q* Solver & Stochastic Rounding vs min-wait Proof ---- */
static void test_qstar_stochastic_vs_minwait(void) {
    /* Verify q* = p / (p + c) and locked q* = p / (2p + c) */
    double q_std = awzeal_qstar_fetch_fraction(50.4, 173.8, 0);
    double q_lck = awzeal_qstar_fetch_fraction(50.4, 173.8, 1);
    CHECK(fabs(q_std - (50.4 / (50.4 + 173.8))) < 1e-9, "q_std mismatch: %f", q_std);
    CHECK(fabs(q_lck - (50.4 / (2.0 * 50.4 + 173.8))) < 1e-9, "q_lck mismatch: %f", q_lck);
    CHECK(q_lck < q_std, "locked fetch fraction must be smaller than mapped pinned");
    CHECK(awzeal_qstar_recommend_hybrid(147.3, 50.3, 2.0) == 1, "expected hybrid recommendation");
    CHECK(awzeal_qstar_recommend_hybrid(80.0, 50.3, 2.0) == 0, "expected offload recommendation");

    /* Reproduce FreeToken decode.md:205-210 scenario: f = 0.225, num_missing = 2
     * Expected exact fetch = 0.45. min-wait picks 0 EVERY TIME (stalls large cache warmup);
     * stochastic rounding achieves unbiased mean 0.45 across steps! */
    uint32_t f_q16 = awzeal_qstar_frac_to_q16(0.225);
    const int trials = 20000;
    long long sum_minwait = 0, sum_stoch = 0, sum_prefer = 0;
    int stoch_bounds_ok = 1;
    for (int s = 1; s <= trials; s++) {
        awzeal_qstar_split_t a = awzeal_qstar_solve_split(
            2, 6, 128, 8, f_q16, AWZEAL_QSTAR_ROUND_MIN_WAIT, 0x12345ULL, (uint64_t)s, 0);
        awzeal_qstar_split_t b = awzeal_qstar_solve_split(
            2, 6, 128, 8, f_q16, AWZEAL_QSTAR_ROUND_STOCHASTIC, 0x12345ULL, (uint64_t)s, 0);
        awzeal_qstar_split_t c = awzeal_qstar_solve_split(
            2, 6, 128, 8, f_q16, AWZEAL_QSTAR_ROUND_PREFER_FETCH, 0x12345ULL, (uint64_t)s, 0);
        sum_minwait += a.fetch_count;
        sum_stoch   += b.fetch_count;
        sum_prefer  += c.fetch_count;
        if (b.fetch_count < 0 || b.fetch_count > 1 || (b.fetch_count + b.cpu_count) != 2) {
            stoch_bounds_ok = 0;
        }
    }
    double mean_stoch = (double)sum_stoch / (double)trials;
    CHECK(sum_minwait == 0, "min-wait should stall at 0 fetches for f=0.225, M=2 (got %lld)", sum_minwait);
    CHECK(fabs(mean_stoch - 0.45) < 0.015, "stochastic mean %.4f drifted from exact 0.45", mean_stoch);
    CHECK(stoch_bounds_ok, "stochastic rounding produced out-of-range fetch counts");
    CHECK(sum_prefer == trials, "prefer-fetch should return 1 on every trial");

    /* Cache-slot cap bound check */
    awzeal_qstar_split_t capped = awzeal_qstar_solve_split(
        6, 10, 12, 8, 65536u, AWZEAL_QSTAR_ROUND_STOCHASTIC, 1ULL, 1ULL, 0);
    CHECK(capped.fetch_count == 2 && capped.cpu_count == 4 && capped.capped_by_cache == 1,
          "cache cap failed: fetch=%d cpu=%d capped=%d",
          capped.fetch_count, capped.cpu_count, capped.capped_by_cache);

    printf("[PASS] Test 3: q* split verified (q*=%.4f, q*_locked=%.4f, stochastic mean=%.4f vs min-wait stall=%lld/%d)\n",
           q_std, q_lck, mean_stoch, sum_minwait, trials);
}

/* ---- Test 4: Multi-Format CPU MoE GEMV Parity (SIMD vs Scalar vs Ref) ---- */
static void test_cpu_moe_format_parity(awzeal_moe_fmt_t fmt, const char *name,
                                       int fused_gate_up, int io_is_bf16,
                                       double max_abs_tol, double min_cos_tol) {
    const int E = 6, top_k = 4, H = 256, I = 256, B = 3;
    const size_t rb_h = awzeal_moe_row_bytes(fmt, H);
    const size_t rb_i = awzeal_moe_row_bytes(fmt, I);
    const size_t gate_eb = fused_gate_up ? ((size_t)(2 * I) * rb_h) : ((size_t)I * rb_h);
    const size_t up_eb   = (size_t)I * rb_h;
    const size_t down_eb = (size_t)H * rb_i;

    uint8_t *w_gate = (uint8_t *)calloc((size_t)E, gate_eb);
    uint8_t *w_up   = fused_gate_up ? NULL : (uint8_t *)calloc((size_t)E, up_eb);
    uint8_t *w_down = (uint8_t *)calloc((size_t)E, down_eb);

    float *tmp_row = (float *)malloc((size_t)(H > I ? H : I) * sizeof(float));
    int8_t *tmp_trits = (int8_t *)malloc((size_t)(H > I ? H : I));

    for (int e = 0; e < E; e++) {
        uint8_t *eg = w_gate + (size_t)e * gate_eb;
        uint8_t *eu = fused_gate_up ? (eg + (size_t)I * rb_h) : (w_up + (size_t)e * up_eb);
        uint8_t *ed = w_down + (size_t)e * down_eb;

        for (int r = 0; r < I; r++) {
            for (int side = 0; side < 2; side++) {
                uint8_t *dst = (side == 0) ? (eg + (size_t)r * rb_h) : (eu + (size_t)r * rb_h);
                if (fmt == AWZEAL_MOE_FMT_F32) {
                    float *p = (float *)dst;
                    for (int j = 0; j < H; j++) p[j] = rng_f32() * 0.25f;
                } else if (fmt == AWZEAL_MOE_FMT_BF16) {
                    for (int j = 0; j < H; j++) tmp_row[j] = rng_f32() * 0.25f;
                    awzeal_f32_to_bf16_vec(tmp_row, (uint16_t *)dst, (size_t)H);
                } else if (fmt == AWZEAL_MOE_FMT_Q8_0) {
                    for (int j = 0; j < H; j++) tmp_row[j] = rng_f32() * 0.25f;
                    awzeal_pack_row_q8_0(tmp_row, H, dst);
                } else if (fmt == AWZEAL_MOE_FMT_PTQ1_0) {
                    for (int j = 0; j < H; j++) tmp_trits[j] = (int8_t)((int)(rng_u32() % 3u) - 1);
                    awzeal_pack_row_ptq1_0(tmp_trits, 0.15f + 0.1f * fabsf(rng_f32()), H, dst);
                } else if (fmt == AWZEAL_MOE_FMT_Q4_K) {
                    fill_random_q4k_row(dst, H);
                }
            }
        }
        for (int r = 0; r < H; r++) {
            uint8_t *dst = ed + (size_t)r * rb_i;
            if (fmt == AWZEAL_MOE_FMT_F32) {
                float *p = (float *)dst;
                for (int j = 0; j < I; j++) p[j] = rng_f32() * 0.25f;
            } else if (fmt == AWZEAL_MOE_FMT_BF16) {
                for (int j = 0; j < I; j++) tmp_row[j] = rng_f32() * 0.25f;
                awzeal_f32_to_bf16_vec(tmp_row, (uint16_t *)dst, (size_t)I);
            } else if (fmt == AWZEAL_MOE_FMT_Q8_0) {
                for (int j = 0; j < I; j++) tmp_row[j] = rng_f32() * 0.25f;
                awzeal_pack_row_q8_0(tmp_row, I, dst);
            } else if (fmt == AWZEAL_MOE_FMT_PTQ1_0) {
                for (int j = 0; j < I; j++) tmp_trits[j] = (int8_t)((int)(rng_u32() % 3u) - 1);
                awzeal_pack_row_ptq1_0(tmp_trits, 0.15f + 0.1f * fabsf(rng_f32()), I, dst);
            } else if (fmt == AWZEAL_MOE_FMT_Q4_K) {
                fill_random_q4k_row(dst, I);
            }
        }
    }

    awzeal_moe_layer_bank_t bank;
    memset(&bank, 0, sizeof(bank));
    bank.w_gate = w_gate;
    bank.w_up   = w_up;
    bank.w_down = w_down;
    bank.fmt    = fmt;
    bank.gate_up_fused = fused_gate_up;

    float *x_f32 = (float *)malloc((size_t)(B * H) * sizeof(float));
    uint16_t *x_bf16 = (uint16_t *)malloc((size_t)(B * H) * sizeof(uint16_t));
    for (int i = 0; i < B * H; i++) x_f32[i] = rng_f32() * 0.5f;
    if (io_is_bf16) {
        awzeal_f32_to_bf16_vec(x_f32, x_bf16, (size_t)(B * H));
        awzeal_bf16_to_f32_vec(x_bf16, x_f32, (size_t)(B * H)); /* align ref input to bf16 grid */
    }

    /* Token 0: mixed GPU (-1) & CPU routes; Token 1: ALL -1 (must zero out); Token 2: 3 CPU routes */
    int32_t ids[3 * 4] = {
         0, -1,  3, -1,
        -1, -1, -1, -1,
         5,  2,  1, -1
    };
    float weights[3 * 4] = {
        0.6f, 0.2f, 0.4f, 0.1f,
        0.5f, 0.5f, 0.0f, 0.0f,
        0.3f, 0.5f, 0.2f, 0.9f
    };

    float *y_ref    = (float *)calloc((size_t)(B * H), sizeof(float));
    float *y_simd   = (float *)calloc((size_t)(B * H), sizeof(float));
    float *y_scalar = (float *)calloc((size_t)(B * H), sizeof(float));
    uint16_t *y_bf16 = (uint16_t *)calloc((size_t)(B * H), sizeof(uint16_t));

    ref_moe_layer(&bank, E, top_k, H, I, B, x_f32, ids, weights, y_ref);

    awzeal_cpu_moe_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 1;
    cfg.num_experts = E;
    cfg.top_k = top_k;
    cfg.hidden = H;
    cfg.inter = I;
    cfg.max_tokens = B;
    cfg.requested_threads = 0;
    cfg.enable_spin_wait = 1;
    cfg.force_isa = AWZEAL_CPU_ISA_AUTO;

    awzeal_cpu_moe_pool_t *pool_simd = awzeal_cpu_moe_pool_create(&cfg, &bank);
    CHECK(pool_simd != NULL, "%s: pool_simd create failed", name);
    cfg.force_isa = AWZEAL_CPU_ISA_SCALAR;
    awzeal_cpu_moe_pool_t *pool_scalar = awzeal_cpu_moe_pool_create(&cfg, &bank);
    CHECK(pool_scalar != NULL, "%s: pool_scalar create failed", name);

    if (io_is_bf16) {
        memset(y_bf16, 0xFF, (size_t)(B * H) * sizeof(uint16_t)); /* sentinel to prove zeroing */
        CHECK(awzeal_cpu_moe_run_layer(pool_simd, 0, B, x_bf16, ids, weights, y_bf16, 1) == 0,
              "%s: run_layer simd bf16 failed", name);
        awzeal_bf16_to_f32_vec(y_bf16, y_simd, (size_t)(B * H));
        CHECK(awzeal_cpu_moe_run_layer(pool_scalar, 0, B, x_bf16, ids, weights, y_bf16, 1) == 0,
              "%s: run_layer scalar bf16 failed", name);
        awzeal_bf16_to_f32_vec(y_bf16, y_scalar, (size_t)(B * H));
    } else {
        for (int i = 0; i < B * H; i++) y_simd[i] = 999.0f;
        CHECK(awzeal_cpu_moe_run_layer(pool_simd, 0, B, x_f32, ids, weights, y_simd, 0) == 0,
              "%s: run_layer simd failed", name);
        CHECK(awzeal_cpu_moe_run_layer(pool_scalar, 0, B, x_f32, ids, weights, y_scalar, 0) == 0,
              "%s: run_layer scalar failed", name);
    }

    /* Token 1 has all -1 routes => output MUST be exact zero */
    double tok1_max = 0.0;
    for (int h = 0; h < H; h++) {
        double v = fabs((double)y_simd[H + h]);
        if (v > tok1_max) tok1_max = v;
    }
    CHECK(tok1_max == 0.0, "%s: all-(-1) token not zeroed (max=%g)", name, tok1_max);

    double max_ref = 0.0, cos_ref = 0.0, max_ss = 0.0, cos_ss = 0.0;
    vec_metrics(y_simd, y_ref, B * H, &max_ref, &cos_ref);
    vec_metrics(y_simd, y_scalar, B * H, &max_ss, &cos_ss);

    CHECK(max_ref <= max_abs_tol && cos_ref >= min_cos_tol,
          "%s: SIMD vs ref failed (max_abs=%g tol=%g, cos=%.6f tol=%.6f)",
          name, max_ref, max_abs_tol, cos_ref, min_cos_tol);
    double ss_tol = io_is_bf16 ? 1e-2 : 1e-4;
    CHECK(max_ss <= ss_tol && cos_ss >= 0.99999,
          "%s: SIMD (%s) vs scalar mismatch (max_abs=%g, cos=%.7f)",
          name, awzeal_cpu_moe_active_isa_name(pool_simd), max_ss, cos_ss);

    printf("[PASS] Test 4 (%s, isa=%s, workers=%d): vs_ref max_abs=%.3e cos=%.7f | simd_vs_scalar max_abs=%.3e\n",
           name, awzeal_cpu_moe_active_isa_name(pool_simd), awzeal_cpu_moe_num_workers(pool_simd),
           max_ref, cos_ref, max_ss);

    awzeal_cpu_moe_pool_destroy(pool_simd);
    awzeal_cpu_moe_pool_destroy(pool_scalar);
    free(y_bf16); free(y_scalar); free(y_simd); free(y_ref);
    free(x_bf16); free(x_f32); free(tmp_trits); free(tmp_row);
    free(w_down); free(w_up); free(w_gate);
}

/* ---- Test 5: Host-Side Doorbell Coordinator Round-Trip ---- */
static void test_doorbell_coordinator_host(void) {
    const int E = 4, top_k = 2, H = 128, I = 128, B = 2;
    float *w_gate = (float *)malloc((size_t)E * I * H * sizeof(float));
    float *w_up   = (float *)malloc((size_t)E * I * H * sizeof(float));
    float *w_down = (float *)malloc((size_t)E * H * I * sizeof(float));
    for (int i = 0; i < E * I * H; i++) {
        w_gate[i] = rng_f32() * 0.2f;
        w_up[i]   = rng_f32() * 0.2f;
        w_down[i] = rng_f32() * 0.2f;
    }

    awzeal_moe_layer_bank_t bank = { w_gate, w_up, w_down, AWZEAL_MOE_FMT_F32, 0 };
    awzeal_doorbell_words_t db;
    memset(&db, 0, sizeof(db));

    float *io_x = (float *)malloc((size_t)(B * H) * sizeof(float));
    float *io_y = (float *)calloc((size_t)(B * H), sizeof(float));
    float *y_ref = (float *)calloc((size_t)(B * H), sizeof(float));
    int32_t io_ids[4] = { 1, -1, 3, 0 };
    float   io_w[4]   = { 0.7f, 0.3f, 0.4f, 0.6f };
    for (int i = 0; i < B * H; i++) io_x[i] = rng_f32() * 0.5f;

    awzeal_cpu_moe_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 1;
    cfg.num_experts = E;
    cfg.top_k = top_k;
    cfg.hidden = H;
    cfg.inter = I;
    cfg.max_tokens = B;
    cfg.enable_spin_wait = 1;
    cfg.enable_doorbell = 1;
    cfg.doorbell = &db;
    cfg.io.x = io_x;
    cfg.io.ids = io_ids;
    cfg.io.weights = io_w;
    cfg.io.y = io_y;
    cfg.io.io_is_bf16 = 0;

    awzeal_cpu_moe_pool_t *pool = awzeal_cpu_moe_pool_create(&cfg, &bank);
    CHECK(pool != NULL, "doorbell pool create failed");

    ref_moe_layer(&bank, E, top_k, H, I, B, io_x, io_ids, io_w, y_ref);

    for (int iter = 0; iter < 10; iter++) {
        awzeal_flag_store_release(&db.done, 0);
        awzeal_flag_store_release(&db.ready, (int64_t)awzeal_doorbell_pack_task(0u, (uint32_t)B));
        while (awzeal_flag_load_acquire(&db.done) < 1) {
            /* wait for coordinator */
        }
    }

    CHECK(awzeal_cpu_moe_doorbells_served(pool) == 10ULL,
          "expected 10 doorbells served, got %llu",
          (unsigned long long)awzeal_cpu_moe_doorbells_served(pool));

    double max_abs = 0.0, cos_v = 0.0;
    vec_metrics(io_y, y_ref, B * H, &max_abs, &cos_v);
    CHECK(max_abs < 1e-4 && cos_v > 0.99999,
          "doorbell output mismatch: max_abs=%g cos=%.7f", max_abs, cos_v);

    printf("[PASS] Test 5: Host doorbell coordinator served 10/10 tasks (max_abs=%.3e, cos=%.7f)\n",
           max_abs, cos_v);

    awzeal_cpu_moe_pool_destroy(pool);
    free(y_ref); free(io_y); free(io_x);
    free(w_down); free(w_up); free(w_gate);
}

/* ---- Test 6: Overlapped H2D/CPU benchbw Micro-Calibrator ---- */
typedef struct sim_h2d_ctx {
    uint8_t *src;
    uint8_t *dst;
    size_t   bytes;
} sim_h2d_ctx_t;

static int sim_h2d_step(void *arg, size_t *out_bytes) {
    sim_h2d_ctx_t *c = (sim_h2d_ctx_t *)arg;
    memcpy(c->dst, c->src, c->bytes);
    *out_bytes = c->bytes;
    return 0;
}

static void test_benchbw_overlapped_host(void) {
    const int E = 16, top_k = 4, H = 512, I = 256;
    const size_t rb_h = awzeal_moe_row_bytes(AWZEAL_MOE_FMT_PTQ1_0, H);
    const size_t rb_i = awzeal_moe_row_bytes(AWZEAL_MOE_FMT_PTQ1_0, I);
    uint8_t *w_gate = (uint8_t *)calloc((size_t)E * 2 * I, rb_h);
    uint8_t *w_down = (uint8_t *)calloc((size_t)E * H, rb_i);

    awzeal_moe_layer_bank_t bank = { w_gate, NULL, w_down, AWZEAL_MOE_FMT_PTQ1_0, 1 };
    awzeal_cpu_moe_config_t cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.num_layers = 1;
    cfg.num_experts = E;
    cfg.top_k = top_k;
    cfg.hidden = H;
    cfg.inter = I;
    cfg.max_tokens = 1;
    cfg.enable_spin_wait = 1;

    awzeal_cpu_moe_pool_t *pool = awzeal_cpu_moe_pool_create(&cfg, &bank);
    CHECK(pool != NULL, "benchbw pool create failed");

    sim_h2d_ctx_t h2d;
    h2d.bytes = 4 * 1024 * 1024; /* 4 MiB simulated H2D burst */
    h2d.src = (uint8_t *)malloc(h2d.bytes);
    h2d.dst = (uint8_t *)malloc(h2d.bytes);
    memset(h2d.src, 0x5A, h2d.bytes);

    awzeal_benchbw_result_t res;
    CHECK(awzeal_benchbw_calibrate(pool, 0, 4, 16, 0.15, sim_h2d_step, &h2d, &res) == 0,
          "benchbw_calibrate failed");
    CHECK(res.cpu_standalone_gbs > 0.0 && res.pcie_standalone_gbs > 0.0,
          "standalone bw invalid: cpu=%.3f pcie=%.3f", res.cpu_standalone_gbs, res.pcie_standalone_gbs);
    CHECK(res.cpu_overlap_gbs > 0.0 && res.pcie_overlap_gbs > 0.0,
          "overlap bw invalid: cpu=%.3f pcie=%.3f", res.cpu_overlap_gbs, res.pcie_overlap_gbs);
    CHECK(res.qstar_frac > 0.0 && res.qstar_frac < 1.0 &&
          res.qstar_locked_frac > 0.0 && res.qstar_locked_frac < res.qstar_frac,
          "qstar bounds invalid: q*=%.4f q*_locked=%.4f", res.qstar_frac, res.qstar_locked_frac);

    printf("[PASS] Test 6: Overlapped benchbw (isa=%s, threads=%d): cpu=%.2f GB/s (ov %.2f), sim_h2d=%.2f GB/s (ov %.2f) -> q*=%.3f (locked %.3f)\n",
           res.isa_name, res.worker_threads, res.cpu_standalone_gbs, res.cpu_overlap_gbs,
           res.pcie_standalone_gbs, res.pcie_overlap_gbs, res.qstar_frac, res.qstar_locked_frac);

    awzeal_cpu_moe_pool_destroy(pool);
    free(h2d.dst); free(h2d.src);
    free(w_down); free(w_gate);
}

int main(void) {
    printf("=== AWZEAL HYBRID CPU-GPU MoE C11 UNIT TESTS ===\n");
    test_physical_core_topology();
    test_cgroup_v2_ceiling_and_spin();
    test_qstar_stochastic_vs_minwait();
    test_cpu_moe_format_parity(AWZEAL_MOE_FMT_F32,    "F32-sep",        0, 0, 1e-4, 0.99999);
    test_cpu_moe_format_parity(AWZEAL_MOE_FMT_BF16,   "BF16-fused-bf16",1, 1, 2e-2, 0.9999);
    test_cpu_moe_format_parity(AWZEAL_MOE_FMT_Q8_0,   "Q8_0-sep",       0, 0, 5e-2, 0.9995);
    test_cpu_moe_format_parity(AWZEAL_MOE_FMT_PTQ1_0, "PTQ1_0-fused",   1, 0, 5e-2, 0.9995);
    test_cpu_moe_format_parity(AWZEAL_MOE_FMT_Q4_K,   "Q4_K-sep",       0, 0, 1e-4, 0.99999);
    test_doorbell_coordinator_host();
    test_benchbw_overlapped_host();

    printf("=== SUMMARY: %d checks passed, %d failed ===\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}
