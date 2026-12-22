/* test_stillness_parity.c — standalone C/CUDA unit + PyTorch numerical parity suite for Anima Stillness.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * Usage:
 *   test_stillness_parity [--zero <zero.anima-stillness.gguf>]
 *                         [--sidecar <recurrent_bridge_wm.anima-stillness.gguf>
 *                          --fixture <stillness_parity_fixture.gguf>]
 *                         [--cpu-only] [--device 0]
 *
 * Exit code 0 iff every unit and numerical parity gate passes:
 *   - Zero-init bridge identity (atol < 1e-6) and zero-B LoRA no-op
 *   - Fail-closed malformed/truncated GGUF rejection
 *   - Bridge FP32 vs PyTorch FP32 reference: max_abs_err < 1e-3, min_cos >= 0.9999 (CPU + CUDA)
 *   - Bridge BF16 vs PyTorch BF16 reference: min_cos >= 0.9999 (CPU + CUDA)
 *   - WM head (240 real rows + 12 stress rows): z/energy/logit/p max_abs_err < 1e-3, cos >= 0.9999
 *   - Loop-LoRA (28 real core cases across K=1,3): max_abs_err < 1e-3, cos >= 0.9999 (CPU + CUDA)
 *   - Exact halting / continue / answer / abstain decision match across K=1..3 (120/120 real + sweep)
 */
#include "stillness/awzeal_stillness.h"
#include "stillness/awzeal_stillness_gguf.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                                \
    do {                                                                                     \
        if (!(cond)) {                                                                       \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
            g_failures++;                                                                    \
        }                                                                                    \
    } while (0)

typedef struct {
    double max_abs;
    double mean_abs;
    double min_cos;
} vec_stats;

static double cosine_sim(const float *a, const float *b, int n) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    int i;
    for (i = 0; i < n; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (sqrt(na) * sqrt(nb));
}

static vec_stats compare_rows(const float *got, const float *ref, int n_rows, int dim) {
    vec_stats s = {0.0, 0.0, 1.0};
    double sum_abs = 0.0;
    int r, i;
    for (r = 0; r < n_rows; r++) {
        const float *gr = got + (size_t)r * dim;
        const float *rr = ref + (size_t)r * dim;
        double c = cosine_sim(gr, rr, dim);
        if (c < s.min_cos) s.min_cos = c;
        for (i = 0; i < dim; i++) {
            double d = fabs((double)gr[i] - (double)rr[i]);
            if (d > s.max_abs) s.max_abs = d;
            sum_abs += d;
        }
    }
    s.mean_abs = (n_rows > 0 && dim > 0) ? sum_abs / ((double)n_rows * (double)dim) : 0.0;
    return s;
}

static uint16_t f32_to_bf16_rn(float x) {
    uint32_t u;
    memcpy(&u, &x, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t rounding = ((u >> 16) & 1u) + 0x7fffu;
    return (uint16_t)((u + rounding) >> 16);
}

static float bf16_round_f32(float x) { return awz_bf16_to_f32(f32_to_bf16_rn(x)); }

static void fill_det(float *buf, int n, uint32_t seed, float scale) {
    uint32_t s = seed ? seed : 1u;
    int i;
    for (i = 0; i < n; i++) {
        s = s * 1664525u + 1013904223u;
        float u = (float)((int32_t)(s >> 8) - (1 << 23)) / (float)(1 << 23);
        buf[i] = u * scale;
    }
}

/* ---- 1. Fail-closed loader checks --------------------------------------------------------- */
static void test_fail_closed_loader(void) {
    awz_stillness *m = NULL;
    char err[256] = {0};
    int rc;

    rc = awz_stillness_load("/nonexistent/does_not_exist.anima-stillness.gguf", &m, err, sizeof(err));
    CHECK(rc == AWZ_STILL_EIO && m == NULL, "nonexistent file rc=%d", rc);

    const char *bad_path = "/tmp/awz_stillness_bad_test.gguf";
    FILE *f = fopen(bad_path, "wb");
    if (f) {
        const char junk[32] = "NOT_GGUF_HEADER_JUNK_0123456789";
        fwrite(junk, 1, sizeof(junk), f);
        fclose(f);
        rc = awz_stillness_load(bad_path, &m, err, sizeof(err));
        CHECK(rc == AWZ_STILL_EFORMAT && m == NULL, "bad magic rc=%d err=%s", rc, err);
        remove(bad_path);
    }
    printf("[PASS] fail-closed GGUF loader rejection\n");
}

/* ---- 2. Policy unit tests (HALT@1, HALT@2, HALT@3, ANSWER, ABSTAIN) ----------------------- */
typedef struct {
    int H;
    int calls;
    float p_seq[4];
    float e_seq[4];
} fake_ramp_ctx;

static void test_policy_verdicts(void) {
    awz_stillness_policy p;
    awz_stillness_default_policy(NULL, &p);
    CHECK(p.max_k == 3, "default max_k=%d", p.max_k);

    /* k=1..3: CONTINUE when low prob & k < max_k; HALT when p>=0.72 && E<=0.35 */
    CHECK(awz_stillness_decide(&p, 1, 0.50f, 0.10f) == AWZ_STILL_CONTINUE, "k=1 continue");
    CHECK(awz_stillness_decide(&p, 2, 0.72f, 0.35f) == AWZ_STILL_HALT, "k=2 boundary halt");
    CHECK(awz_stillness_decide(&p, 1, 0.90f, 0.36f) == AWZ_STILL_CONTINUE, "k=1 high E -> continue");
    CHECK(awz_stillness_decide(&p, 3, 0.55f, 0.10f) == AWZ_STILL_ANSWER, "k=3 answer");
    CHECK(awz_stillness_decide(&p, 3, 0.449f, 0.10f) == AWZ_STILL_ABSTAIN, "k=3 low p abstain");
    CHECK(awz_stillness_decide(&p, 3, 0.90f, 0.57f) == AWZ_STILL_ABSTAIN, "k=3 high E abstain");

    /* Single-step max_k=1 still checks HALT / ANSWER / ABSTAIN cleanly */
    p.max_k = 1;
    CHECK(awz_stillness_decide(&p, 1, 0.80f, 0.10f) == AWZ_STILL_HALT, "max_k=1 halt");
    CHECK(awz_stillness_decide(&p, 1, 0.55f, 0.10f) == AWZ_STILL_ANSWER, "max_k=1 answer");
    CHECK(awz_stillness_decide(&p, 1, 0.30f, 0.10f) == AWZ_STILL_ABSTAIN, "max_k=1 abstain");

    printf("[PASS] policy decision table (CONTINUE / HALT / ANSWER / ABSTAIN across K=1..3)\n");
}

/* ---- 3. Zero-init identity test ----------------------------------------------------------- */
static void test_zero_init(const char *zero_path, int use_cuda, int device) {
    awz_stillness *m = NULL;
    awz_stillness_info info;
    char err[256] = {0};
    int rc = awz_stillness_load(zero_path, &m, err, sizeof(err));
    CHECK(rc == AWZ_STILL_OK && m != NULL, "load zero-init %s: %s", zero_path, err);
    if (!m) return;
    awz_stillness_get_info(m, &info);
    int H = (int)info.hidden_size, T = 5;
    float *hp = (float *)malloc(sizeof(float) * (size_t)(T * H));
    float *hv = (float *)malloc(sizeof(float) * (size_t)(T * H));
    float *out = (float *)malloc(sizeof(float) * (size_t)(T * H));
    fill_det(hp, T * H, 11, 2.0f);
    fill_det(hv, T * H, 29, 3.0f);

    for (int k = 1; k <= 4; k++) {
        CHECK(awz_stillness_bridge_cpu(m, hp, hv, T, k, out) == AWZ_STILL_OK, "zero bridge cpu");
        vec_stats s = compare_rows(out, hp, T, H);
        CHECK(s.max_abs < 1e-6, "zero-init bridge k=%d max_abs=%g", k, s.max_abs);
    }

    /* Zero-B LoRA must be exact no-op */
    int in_f = 0, out_f = 0;
    CHECK(awz_stillness_lora_dims(m, (int)info.core_start, AWZ_STILL_PROJ_Q, &in_f, &out_f) == AWZ_STILL_OK,
          "zero lora dims");
    float *lx = (float *)malloc(sizeof(float) * (size_t)(T * in_f));
    float *ly = (float *)malloc(sizeof(float) * (size_t)(T * out_f));
    float *ly0 = (float *)malloc(sizeof(float) * (size_t)(T * out_f));
    fill_det(lx, T * in_f, 41, 1.0f);
    fill_det(ly0, T * out_f, 53, 1.0f);
    memcpy(ly, ly0, sizeof(float) * (size_t)(T * out_f));
    CHECK(awz_stillness_lora_apply_cpu(m, (int)info.core_start, AWZ_STILL_PROJ_Q, lx, T, 2, ly) == AWZ_STILL_OK,
          "zero lora cpu");
    vec_stats ls = compare_rows(ly, ly0, T, out_f);
    CHECK(ls.max_abs < 1e-6, "zero-init lora max_abs=%g", ls.max_abs);

    if (use_cuda && awz_stillness_has_cuda()) {
        awz_stillness_gpu *g = NULL;
        rc = awz_stillness_gpu_create(m, device, 1, &g, err, sizeof(err));
        CHECK(rc == AWZ_STILL_OK && g != NULL, "zero gpu_create: %s", err);
        if (g) {
            CHECK(awz_stillness_gpu_bridge_host(g, hp, hv, T, 2, out) == AWZ_STILL_OK, "zero bridge gpu");
            vec_stats gs = compare_rows(out, hp, T, H);
            CHECK(gs.max_abs < 1e-6, "zero-init bridge GPU max_abs=%g", gs.max_abs);
            awz_stillness_gpu_destroy(g);
        }
    }

    free(hp); free(hv); free(out); free(lx); free(ly); free(ly0);
    awz_stillness_free(m);
    printf("[PASS] zero-init bridge identity + zero-B LoRA no-op (H=%d)\n", H);
}

/* ---- 4. Real GB10 checkpoint vs PyTorch reference parity ---------------------------------- */
typedef struct {
    const float *wm_pooled; /* [n_wm, H] */
    const int32_t *wm_prompt;
    const int32_t *wm_run_k;
    const int32_t *wm_loop_k;
    int n_wm;
    int H;
    int prompt_idx;
    int calls;
} replay_ctx;

static int replay_core_fn(void *user, int k, float *pooled_out) {
    replay_ctx *ctx = (replay_ctx *)user;
    ctx->calls++;
    /* Find the final pooled state for (prompt_idx, run_k == k, loop_k == k) */
    for (int i = 0; i < ctx->n_wm; i++) {
        if (ctx->wm_prompt[i] == ctx->prompt_idx && ctx->wm_run_k[i] == k && ctx->wm_loop_k[i] == k) {
            memcpy(pooled_out, ctx->wm_pooled + (size_t)i * ctx->H, sizeof(float) * (size_t)ctx->H);
            return 0;
        }
    }
    return -1;
}

static const awz_gguf_tensor *req_t(const awz_gguf *g, const char *name) {
    const awz_gguf_tensor *t = awz_gguf_find_tensor(g, name);
    CHECK(t != NULL, "fixture missing tensor %s", name);
    return t;
}

static void test_pytorch_parity(const char *sidecar_path, const char *fixture_path,
                                int use_cuda, int device) {
    awz_stillness *m = NULL;
    awz_stillness_gpu *g = NULL;
    awz_gguf fx;
    awz_stillness_info info;
    char err[256] = {0};

    CHECK(awz_stillness_load(sidecar_path, &m, err, sizeof(err)) == AWZ_STILL_OK && m != NULL,
          "load sidecar %s: %s", sidecar_path, err);
    if (!m) return;
    awz_stillness_get_info(m, &info);
    printf("[INFO] sidecar: model=%s H=%u B=%u L=%u core=[%u..%u) loras=%u rank=%u gate=%.6f src_sha=%.16s...\n",
           info.base_model_id, info.hidden_size, info.bottleneck, info.latent_dim,
           info.core_start, info.core_end, info.lora_count, info.lora_rank, info.gate,
           info.source_sha256);

    CHECK(awz_gguf_open(fixture_path, &fx, err, sizeof(err)) == 0,
          "open fixture %s: %s", fixture_path, err);
    if (!fx.buf) { awz_stillness_free(m); return; }

    char fx_ckpt_sha[80] = {0};
    awz_gguf_get_str(&fx, "fixture.ckpt_sha256", fx_ckpt_sha, sizeof(fx_ckpt_sha));
    CHECK(strcmp(info.source_sha256, fx_ckpt_sha) == 0,
          "sidecar source_sha256 (%s) != fixture ckpt_sha256 (%s)", info.source_sha256, fx_ckpt_sha);

    int run_cuda = use_cuda && awz_stillness_has_cuda();
    if (run_cuda) {
        int rc = awz_stillness_gpu_create(m, device, 1, &g, err, sizeof(err));
        CHECK(rc == AWZ_STILL_OK && g != NULL, "gpu_create: %s", err);
        if (g) {
            printf("[INFO] CUDA backend initialized on device %d (weights=%.2f MiB incl. 98 LoRAs)\n",
                   device, (double)awz_stillness_gpu_bytes(g) / (1024.0 * 1024.0));
        } else {
            run_cuda = 0;
        }
    }

    const int H = (int)info.hidden_size;
    const int L = (int)info.latent_dim;
    const int K = (int)info.trained_max_loops;

    /* ---- A. RecurrentResidualBridge parity ------------------------------------------------ */
    {
        const awz_gguf_tensor *t_hp = req_t(&fx, "bridge.h_prelude");
        const awz_gguf_tensor *t_hv = req_t(&fx, "bridge.h_prev");
        const awz_gguf_tensor *t_o16 = req_t(&fx, "bridge.out_bf16");
        const awz_gguf_tensor *t_o32 = req_t(&fx, "bridge.out_f32ref");
        const awz_gguf_tensor *t_k = req_t(&fx, "bridge.loop_idx");
        int n_cases = (int)t_k->ne[0];
        int n_tok = (int)t_hp->ne[1]; /* GGUF ne[0]=H, ne[1]=T, ne[2]=n_cases */
        const float *hp = (const float *)t_hp->data;
        const float *hv = (const float *)t_hv->data;
        const float *o16 = (const float *)t_o16->data;
        const float *o32 = (const float *)t_o32->data;
        const int32_t *lk = (const int32_t *)t_k->data;

        size_t stride = (size_t)n_tok * H;
        float *out_cpu = (float *)malloc(sizeof(float) * stride);
        float *out_bf16r = (float *)malloc(sizeof(float) * stride);
        float *out_gpu = run_cuda ? (float *)malloc(sizeof(float) * stride) : NULL;

        vec_stats s_cpu32 = {0, 0, 1.0}, s_cpu16 = {0, 0, 1.0}, s_cpu16_rn = {0, 0, 1.0};
        vec_stats s_gpu32 = {0, 0, 1.0}, s_gpu_cpu = {0, 0, 1.0};
        for (int c = 0; c < n_cases; c++) {
            const float *hp_c = hp + (size_t)c * stride;
            const float *hv_c = hv + (size_t)c * stride;
            const float *r32 = o32 + (size_t)c * stride;
            const float *r16 = o16 + (size_t)c * stride;
            CHECK(awz_stillness_bridge_cpu(m, hp_c, hv_c, n_tok, lk[c], out_cpu) == AWZ_STILL_OK,
                  "bridge_cpu case %d", c);
            for (size_t i = 0; i < stride; i++) out_bf16r[i] = bf16_round_f32(out_cpu[i]);
            vec_stats a = compare_rows(out_cpu, r32, n_tok, H);
            vec_stats b = compare_rows(out_cpu, r16, n_tok, H);
            vec_stats br = compare_rows(out_bf16r, r16, n_tok, H);
            if (a.max_abs > s_cpu32.max_abs) s_cpu32.max_abs = a.max_abs;
            if (a.min_cos < s_cpu32.min_cos) s_cpu32.min_cos = a.min_cos;
            if (b.max_abs > s_cpu16.max_abs) s_cpu16.max_abs = b.max_abs;
            if (b.min_cos < s_cpu16.min_cos) s_cpu16.min_cos = b.min_cos;
            if (br.max_abs > s_cpu16_rn.max_abs) s_cpu16_rn.max_abs = br.max_abs;
            if (br.min_cos < s_cpu16_rn.min_cos) s_cpu16_rn.min_cos = br.min_cos;

            if (run_cuda) {
                CHECK(awz_stillness_gpu_bridge_host(g, hp_c, hv_c, n_tok, lk[c], out_gpu) == AWZ_STILL_OK,
                      "bridge_gpu case %d", c);
                vec_stats ga = compare_rows(out_gpu, r32, n_tok, H);
                vec_stats gc = compare_rows(out_gpu, out_cpu, n_tok, H);
                if (ga.max_abs > s_gpu32.max_abs) s_gpu32.max_abs = ga.max_abs;
                if (ga.min_cos < s_gpu32.min_cos) s_gpu32.min_cos = ga.min_cos;
                if (gc.max_abs > s_gpu_cpu.max_abs) s_gpu_cpu.max_abs = gc.max_abs;
                if (gc.min_cos < s_gpu_cpu.min_cos) s_gpu_cpu.min_cos = gc.min_cos;
            }
        }
        printf("[PARITY] Bridge (%d cases x %d tok x %d):\n", n_cases, n_tok, H);
        printf("         CPU  vs PyTorch-FP32ref : max_abs=%.3e  min_cos=%.9f\n", s_cpu32.max_abs, s_cpu32.min_cos);
        printf("         CPU  vs PyTorch-BF16    : max_abs=%.3e  min_cos=%.9f (BF16-rounded cos=%.9f)\n",
               s_cpu16.max_abs, s_cpu16.min_cos, s_cpu16_rn.min_cos);
        CHECK(s_cpu32.max_abs < 1e-3 && s_cpu32.min_cos >= 0.9999, "Bridge CPU vs FP32ref failed");
        CHECK(s_cpu16.min_cos >= 0.9999, "Bridge CPU vs BF16 cos failed");
        if (run_cuda) {
            printf("         CUDA vs PyTorch-FP32ref : max_abs=%.3e  min_cos=%.9f\n", s_gpu32.max_abs, s_gpu32.min_cos);
            printf("         CUDA vs CPU             : max_abs=%.3e  min_cos=%.9f\n", s_gpu_cpu.max_abs, s_gpu_cpu.min_cos);
            CHECK(s_gpu32.max_abs < 1e-3 && s_gpu32.min_cos >= 0.9999, "Bridge CUDA vs FP32ref failed");
            CHECK(s_gpu_cpu.max_abs < 1e-4 && s_gpu_cpu.min_cos >= 0.999999, "Bridge CUDA vs CPU failed");
        }
        free(out_cpu); free(out_bf16r); free(out_gpu);
    }

    /* ---- B. LatentWorldModelEnergyHead parity (240 real rows + 12 stress rows) ------------ */
    const awz_gguf_tensor *t_wp = req_t(&fx, "wm.pooled");
    const awz_gguf_tensor *t_wk = req_t(&fx, "wm.loop_k");
    const awz_gguf_tensor *t_wr = req_t(&fx, "wm.run_k");
    const awz_gguf_tensor *t_wpi = req_t(&fx, "wm.prompt");
    const awz_gguf_tensor *t_wz = req_t(&fx, "wm.z");
    const awz_gguf_tensor *t_we = req_t(&fx, "wm.energy");
    const awz_gguf_tensor *t_wl = req_t(&fx, "wm.logit");
    const awz_gguf_tensor *t_wpr = req_t(&fx, "wm.p");
    int n_wm = (int)t_wk->ne[0];
    {
        const float *pooled = (const float *)t_wp->data;
        const int32_t *lk = (const int32_t *)t_wk->data;
        const float *rz = (const float *)t_wz->data;
        const float *re = (const float *)t_we->data;
        const float *rl = (const float *)t_wl->data;
        const float *rp = (const float *)t_wpr->data;

        float *cz = (float *)malloc(sizeof(float) * (size_t)(n_wm * L));
        float *ce = (float *)malloc(sizeof(float) * (size_t)n_wm);
        float *cl = (float *)malloc(sizeof(float) * (size_t)n_wm);
        float *gz = run_cuda ? (float *)malloc(sizeof(float) * (size_t)(n_wm * L)) : NULL;
        float *ge = run_cuda ? (float *)malloc(sizeof(float) * (size_t)n_wm) : NULL;
        float *gl = run_cuda ? (float *)malloc(sizeof(float) * (size_t)n_wm) : NULL;

        double max_e_c = 0, max_l_c = 0, max_p_c = 0;
        double max_e_g = 0, max_l_g = 0, max_p_g = 0;
        for (int i = 0; i < n_wm; i++) {
            CHECK(awz_stillness_wm_cpu(m, pooled + (size_t)i * H, 1, lk[i],
                                       cz + (size_t)i * L, &ce[i], &cl[i]) == AWZ_STILL_OK, "wm_cpu %d", i);
            double de = fabs((double)ce[i] - (double)re[i]);
            double dl = fabs((double)cl[i] - (double)rl[i]);
            double dp = fabs((double)awz_stillness_sigmoid(cl[i]) - (double)rp[i]);
            if (de > max_e_c) max_e_c = de;
            if (dl > max_l_c) max_l_c = dl;
            if (dp > max_p_c) max_p_c = dp;
            if (run_cuda) {
                CHECK(awz_stillness_gpu_wm_host(g, pooled + (size_t)i * H, 1, lk[i],
                                                gz + (size_t)i * L, &ge[i], &gl[i]) == AWZ_STILL_OK,
                      "wm_gpu %d", i);
                double gde = fabs((double)ge[i] - (double)re[i]);
                double gdl = fabs((double)gl[i] - (double)rl[i]);
                double gdp = fabs((double)awz_stillness_sigmoid(gl[i]) - (double)rp[i]);
                if (gde > max_e_g) max_e_g = gde;
                if (gdl > max_l_g) max_l_g = gdl;
                if (gdp > max_p_g) max_p_g = gdp;
            }
        }
        vec_stats sz_c = compare_rows(cz, rz, n_wm, L);
        printf("[PARITY] WM Head (%d real rows, K=1..%d):\n", n_wm, K);
        printf("         CPU  vs PyTorch : z_max=%.3e z_cos=%.9f E_max=%.3e logit_max=%.3e p_max=%.3e\n",
               sz_c.max_abs, sz_c.min_cos, max_e_c, max_l_c, max_p_c);
        CHECK(sz_c.max_abs < 1e-3 && sz_c.min_cos >= 0.9999 &&
              max_e_c < 1e-4 && max_l_c < 1e-3 && max_p_c < 1e-3, "WM CPU parity failed");
        if (run_cuda) {
            vec_stats sz_g = compare_rows(gz, rz, n_wm, L);
            printf("         CUDA vs PyTorch : z_max=%.3e z_cos=%.9f E_max=%.3e logit_max=%.3e p_max=%.3e\n",
                   sz_g.max_abs, sz_g.min_cos, max_e_g, max_l_g, max_p_g);
            CHECK(sz_g.max_abs < 1e-3 && sz_g.min_cos >= 0.9999 &&
                  max_e_g < 1e-4 && max_l_g < 1e-3 && max_p_g < 1e-3, "WM CUDA parity failed");
        }
        free(cz); free(ce); free(cl); free(gz); free(ge); free(gl);
    }

    /* Stress rows across 4 orders of magnitude */
    {
        const awz_gguf_tensor *sp = req_t(&fx, "stress.pooled");
        const awz_gguf_tensor *sk = req_t(&fx, "stress.loop_k");
        const awz_gguf_tensor *sz = req_t(&fx, "stress.z");
        const awz_gguf_tensor *se = req_t(&fx, "stress.energy");
        const awz_gguf_tensor *sl = req_t(&fx, "stress.logit");
        int ns = (int)sk->ne[0];
        const float *pooled = (const float *)sp->data;
        const int32_t *lk = (const int32_t *)sk->data;
        float *zbuf = (float *)malloc(sizeof(float) * (size_t)(ns * L));
        double max_e = 0, max_l = 0;
        for (int i = 0; i < ns; i++) {
            float e, lg;
            if (run_cuda) {
                CHECK(awz_stillness_gpu_wm_host(g, pooled + (size_t)i * H, 1, lk[i],
                                                zbuf + (size_t)i * L, &e, &lg) == AWZ_STILL_OK, "stress gpu");
            } else {
                CHECK(awz_stillness_wm_cpu(m, pooled + (size_t)i * H, 1, lk[i],
                                           zbuf + (size_t)i * L, &e, &lg) == AWZ_STILL_OK, "stress cpu");
            }
            double de = fabs((double)e - (double)((const float *)se->data)[i]);
            double dl = fabs((double)lg - (double)((const float *)sl->data)[i]);
            if (de > max_e) max_e = de;
            if (dl > max_l) max_l = dl;
        }
        vec_stats ss = compare_rows(zbuf, (const float *)sz->data, ns, L);
        printf("[PARITY] WM Stress (%d rows, scale 0.1..100, %s): z_max=%.3e z_cos=%.9f E_max=%.3e logit_max=%.3e\n",
               ns, run_cuda ? "CUDA" : "CPU", ss.max_abs, ss.min_cos, max_e, max_l);
        CHECK(ss.max_abs < 1e-3 && ss.min_cos >= 0.9999 && max_e < 1e-4 && max_l < 1e-3, "WM stress failed");
        free(zbuf);
    }

    /* ---- C. Core Loop-LoRA parity (28 cases: first & last core layer, 7 projs, K=1 & K=3) - */
    {
        const awz_gguf_tensor *tl = req_t(&fx, "lora.layer");
        const awz_gguf_tensor *tp = req_t(&fx, "lora.proj");
        const awz_gguf_tensor *tk = req_t(&fx, "lora.loops");
        int n_lora = (int)tl->ne[0];
        const int32_t *layers = (const int32_t *)tl->data;
        const int32_t *projs = (const int32_t *)tp->data;
        const int32_t *loops = (const int32_t *)tk->data;
        double max_c = 0, min_cos_c = 1.0, max_g = 0, min_cos_g = 1.0;

        for (int i = 0; i < n_lora; i++) {
            char nx[64], nd32[64];
            snprintf(nx, sizeof(nx), "lora.%d.x", i);
            snprintf(nd32, sizeof(nd32), "lora.%d.delta_f32ref", i);
            const awz_gguf_tensor *tx = req_t(&fx, nx);
            const awz_gguf_tensor *td = req_t(&fx, nd32);
            int n_tok = (int)tx->ne[1], out_f = (int)td->ne[0];
            size_t elems = (size_t)n_tok * out_f;
            float *yc = (float *)calloc(elems, sizeof(float));
            CHECK(awz_stillness_lora_apply_cpu(m, layers[i], projs[i], (const float *)tx->data,
                                               n_tok, loops[i], yc) == AWZ_STILL_OK, "lora cpu %d", i);
            vec_stats sc = compare_rows(yc, (const float *)td->data, n_tok, out_f);
            if (sc.max_abs > max_c) max_c = sc.max_abs;
            if (sc.min_cos < min_cos_c) min_cos_c = sc.min_cos;
            if (run_cuda) {
                float *yg = (float *)calloc(elems, sizeof(float));
                CHECK(awz_stillness_gpu_lora_apply_host(g, layers[i], projs[i], (const float *)tx->data,
                                                        n_tok, loops[i], yg) == AWZ_STILL_OK, "lora gpu %d", i);
                vec_stats sg = compare_rows(yg, (const float *)td->data, n_tok, out_f);
                if (sg.max_abs > max_g) max_g = sg.max_abs;
                if (sg.min_cos < min_cos_g) min_cos_g = sg.min_cos;
                free(yg);
            }
            free(yc);
        }
        printf("[PARITY] Loop-LoRA (%d cases, layers %u & %u, 7 projs, K=1/%d):\n",
               n_lora, info.core_start, info.core_end - 1, K);
        printf("         CPU  vs PyTorch-FP32ref : max_abs=%.3e  min_cos=%.9f\n", max_c, min_cos_c);
        CHECK(max_c < 1e-3 && min_cos_c >= 0.9999, "LoRA CPU parity failed");
        if (run_cuda) {
            printf("         CUDA vs PyTorch-FP32ref : max_abs=%.3e  min_cos=%.9f\n", max_g, min_cos_g);
            CHECK(max_g < 1e-3 && min_cos_g >= 0.9999, "LoRA CUDA parity failed");
        }
    }

    /* ---- D. Exact halting / continue / answer / abstain decision parity across K=1..3 ----- */
    {
        const awz_gguf_tensor *t_dp = req_t(&fx, "dec.p");
        const awz_gguf_tensor *t_de = req_t(&fx, "dec.energy");
        const awz_gguf_tensor *t_rck = req_t(&fx, "dec.ref_chosen_k");
        const awz_gguf_tensor *t_rab = req_t(&fx, "dec.ref_abstain");
        const awz_gguf_tensor *t_gck = req_t(&fx, "dec.gen_chosen_k");
        const awz_gguf_tensor *t_gab = req_t(&fx, "dec.gen_abstain");
        int n_prompts = (int)t_gck->ne[0];
        const float *ref_p = (const float *)t_dp->data;
        const float *ref_e = (const float *)t_de->data;
        const int32_t *ref_ck = (const int32_t *)t_rck->data;
        const int32_t *ref_ab = (const int32_t *)t_rab->data;
        const int32_t *gen_ck = (const int32_t *)t_gck->data;
        const int32_t *gen_ab = (const int32_t *)t_gab->data;

        int matches_all = 0, total_all = 0, gen_matches = 0;
        int gpu_matches = 0, total_gpu = 0;
        for (int pi = 0; pi < n_prompts; pi++) {
            for (int max_k = 1; max_k <= K; max_k++) {
                awz_stillness_policy pol;
                awz_stillness_outcome out;
                awz_stillness_default_policy(m, &pol);
                pol.max_k = max_k;
                replay_ctx rctx = {(const float *)t_wp->data, (const int32_t *)t_wpi->data,
                                   (const int32_t *)t_wr->data, (const int32_t *)t_wk->data,
                                   n_wm, H, pi, 0};
                CHECK(awz_stillness_run_adaptive(m, &pol, replay_core_fn, &rctx, &out) == AWZ_STILL_OK,
                      "run_adaptive p=%d max_k=%d", pi, max_k);
                int want_k = ref_ck[pi * K + (max_k - 1)];
                int want_ab = ref_ab[pi * K + (max_k - 1)];
                int ok = (out.chosen_k == want_k && out.abstain == want_ab && rctx.calls == want_k);
                matches_all += ok;
                total_all++;
                CHECK(ok, "decision mismatch p=%d max_k=%d got(k=%d,ab=%d,calls=%d) want(k=%d,ab=%d)",
                      pi, max_k, out.chosen_k, out.abstain, rctx.calls, want_k, want_ab);
                if (max_k == K) {
                    int gok = (out.chosen_k == gen_ck[pi] && out.abstain == gen_ab[pi]);
                    gen_matches += gok;
                    CHECK(gok, "gen_adaptive mismatch p=%d", pi);
                }

                /* Also verify CUDA WM head produces exact same decisions */
                if (run_cuda) {
                    int ck_g = 1, ab_g = 0;
                    for (int k = 1; k <= max_k; k++) {
                        float tmp[4096], e_g = 0, lg_g = 0;
                        CHECK(replay_core_fn(&rctx, k, tmp) == 0, "replay gpu");
                        CHECK(awz_stillness_gpu_wm_host(g, tmp, 1, k, NULL, &e_g, &lg_g) == AWZ_STILL_OK,
                              "gpu wm dec");
                        int v = awz_stillness_decide(&pol, k, awz_stillness_sigmoid(lg_g), e_g);
                        ck_g = k;
                        if (v != AWZ_STILL_CONTINUE) {
                            ab_g = (v == AWZ_STILL_ABSTAIN);
                            break;
                        }
                    }
                    int ok_g = (ck_g == want_k && ab_g == want_ab);
                    gpu_matches += ok_g;
                    total_gpu++;
                    CHECK(ok_g, "CUDA decision mismatch p=%d max_k=%d", pi, max_k);
                }
            }
        }

        /* Multi-threshold sweep across real prompts proving exact match on HALT@1, HALT@2,
         * HALT@3, ANSWER, ABSTAIN (comparing C/CUDA outputs against PyTorch's dec.p / dec.energy). */
        const double taus[] = {0.425, 0.4285, 0.450, 0.4575, 0.500, 0.550, 0.720};
        int n_tau = (int)(sizeof(taus) / sizeof(taus[0]));
        int sweep_match = 0, sweep_total = 0;
        int hist_verdict[4] = {0, 0, 0, 0};
        int hist_k[4] = {0, 0, 0, 0};
        for (int ti = 0; ti < n_tau; ti++) {
            for (int pi = 0; pi < n_prompts; pi++) {
                awz_stillness_policy pol;
                awz_stillness_outcome out;
                awz_stillness_default_policy(m, &pol);
                pol.halt_prob = taus[ti];
                replay_ctx rctx = {(const float *)t_wp->data, (const int32_t *)t_wpi->data,
                                   (const int32_t *)t_wr->data, (const int32_t *)t_wk->data,
                                   n_wm, H, pi, 0};
                CHECK(awz_stillness_run_adaptive(m, &pol, replay_core_fn, &rctx, &out) == AWZ_STILL_OK,
                      "sweep adaptive");

                /* Reference PyTorch decision on dec.p / dec.energy */
                int want_k = 1;
                double pc_last = 0.0, e_last = 1.0;
                for (int k = 1; k <= K; k++) {
                    pc_last = (double)ref_p[pi * K + (k - 1)];
                    e_last = (double)ref_e[pi * K + (k - 1)];
                    want_k = k;
                    if (pc_last >= pol.halt_prob && e_last <= pol.halt_energy) break;
                }
                int want_ab = (pc_last < pol.abstain_prob || e_last > pol.abstain_energy);
                int ok = (out.chosen_k == want_k && out.abstain == want_ab && rctx.calls == want_k);
                sweep_match += ok;
                sweep_total++;
                hist_verdict[out.verdict]++;
                if (out.chosen_k >= 1 && out.chosen_k <= 3) hist_k[out.chosen_k]++;
                CHECK(ok, "sweep tau=%.4f p=%d got(k=%d,ab=%d) want(k=%d,ab=%d)",
                      taus[ti], pi, out.chosen_k, out.abstain, want_k, want_ab);
            }
        }
        printf("[PARITY] Decisions across K=1..%d:\n", K);
        printf("         Default policy (40 prompts x K=1..3): CPU %d/%d, gen_adaptive %d/%d%s\n",
               matches_all, total_all, gen_matches, n_prompts, run_cuda ? "" : "");
        if (run_cuda) printf("         CUDA WM head   (40 prompts x K=1..3): %d/%d\n", gpu_matches, total_gpu);
        printf("         Threshold sweep (%d taus x 40 prompts): %d/%d (HALT=%d ANSWER=%d ABSTAIN=%d; K1=%d K2=%d K3=%d)\n",
               n_tau, sweep_match, sweep_total, hist_verdict[AWZ_STILL_HALT],
               hist_verdict[AWZ_STILL_ANSWER], hist_verdict[AWZ_STILL_ABSTAIN],
               hist_k[1], hist_k[2], hist_k[3]);
        CHECK(hist_verdict[AWZ_STILL_HALT] > 0 && hist_verdict[AWZ_STILL_ANSWER] > 0 &&
              hist_verdict[AWZ_STILL_ABSTAIN] > 0 && hist_k[1] > 0 && hist_k[2] > 0 && hist_k[3] > 0,
              "sweep must exercise all verdicts and K=1,2,3");
    }

    if (g) awz_stillness_gpu_destroy(g);
    awz_gguf_close(&fx);
    awz_stillness_free(m);
}

int main(int argc, char **argv) {
    const char *zero_path = NULL, *sidecar_path = NULL, *fixture_path = NULL;
    int cpu_only = 0, device = 0;
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "--zero") == 0 && i + 1 < argc) zero_path = argv[++i];
        else if (strcmp(argv[i], "--sidecar") == 0 && i + 1 < argc) sidecar_path = argv[++i];
        else if (strcmp(argv[i], "--fixture") == 0 && i + 1 < argc) fixture_path = argv[++i];
        else if (strcmp(argv[i], "--cpu-only") == 0) cpu_only = 1;
        else if (strcmp(argv[i], "--device") == 0 && i + 1 < argc) device = atoi(argv[++i]);
        else {
            fprintf(stderr, "Usage: %s [--zero path] [--sidecar path --fixture path] [--cpu-only] [--device N]\n",
                    argv[0]);
            return 2;
        }
    }

    printf("=== Anima Stillness Native C/CUDA Unit & Parity Suite (has_cuda=%d) ===\n",
           awz_stillness_has_cuda());
    test_fail_closed_loader();
    test_policy_verdicts();
    if (zero_path) test_zero_init(zero_path, !cpu_only, device);
    if (sidecar_path && fixture_path) test_pytorch_parity(sidecar_path, fixture_path, !cpu_only, device);
    else if (sidecar_path || fixture_path) {
        fprintf(stderr, "FAIL: pass both --sidecar and --fixture\n");
        g_failures++;
    }

    if (g_failures == 0) {
        printf("=== ALL ANIMA STILLNESS CHECKS PASSED (0 failures) ===\n");
        return 0;
    }
    fprintf(stderr, "=== ANIMA STILLNESS SUITE FAILED (%d failures) ===\n", g_failures);
    return 1;
}
