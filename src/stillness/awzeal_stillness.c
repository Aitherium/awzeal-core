/* awzeal_stillness.c — Anima Stillness sidecar loader, FP32 CPU reference kernels, halting policy
 * and adaptive driver. See awzeal_stillness.h for the exact reference semantics.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 */
#include "awzeal_stillness_internal.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *const k_proj_names[AWZ_STILL_N_PROJ] = {
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"};

const char *awz_stillness_strerror(int code) {
    switch (code) {
    case AWZ_STILL_OK: return "ok";
    case AWZ_STILL_EIO: return "i/o error";
    case AWZ_STILL_EFORMAT: return "invalid anima-stillness sidecar";
    case AWZ_STILL_EINVAL: return "invalid argument";
    case AWZ_STILL_ENOMEM: return "out of memory";
    case AWZ_STILL_ECUDA: return "cuda error / cuda backend unavailable";
    case AWZ_STILL_ECALLBACK: return "core callback failed";
    default: return "unknown error";
    }
}

float awz_stillness_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

static void set_err(char *err, size_t errlen, const char *msg, const char *detail) {
    if (err && errlen) snprintf(err, errlen, "%s%s%s", msg, detail ? ": " : "", detail ? detail : "");
}

/* Load tensor `name`, require exact row-major shape (rows, cols) (cols==0 -> 1-D of rows),
 * expand to freshly allocated FP32. */
static float *load_tensor(const awz_gguf *g, const char *name, uint64_t rows, uint64_t cols,
                          char *err, size_t errlen, int *rc) {
    const awz_gguf_tensor *t = awz_gguf_find_tensor(g, name);
    float *dst;
    int ok;
    if (!t) {
        set_err(err, errlen, "missing tensor", name);
        *rc = AWZ_STILL_EFORMAT;
        return NULL;
    }
    /* GGUF ne[0] is the innermost (column) dimension */
    if (cols == 0) ok = (t->n_elems == rows) && (t->n_dims == 1 || (t->n_dims == 2 && t->ne[1] == 1));
    else ok = t->n_dims == 2 && t->ne[0] == cols && t->ne[1] == rows;
    if (!ok) {
        set_err(err, errlen, "tensor shape mismatch", name);
        *rc = AWZ_STILL_EFORMAT;
        return NULL;
    }
    dst = (float *)malloc((size_t)t->n_elems * sizeof(float));
    if (!dst) {
        *rc = AWZ_STILL_ENOMEM;
        set_err(err, errlen, "out of memory", name);
        return NULL;
    }
    if (awz_gguf_tensor_to_f32(t, dst) != 0) {
        free(dst);
        set_err(err, errlen, "unsupported tensor dtype", name);
        *rc = AWZ_STILL_EFORMAT;
        return NULL;
    }
    return dst;
}

static int finite_all(const float *x, size_t n) {
    size_t i;
    for (i = 0; i < n; i++)
        if (!isfinite(x[i])) return 0;
    return 1;
}

void awz_stillness_free(awz_stillness *m) {
    int i;
    if (!m) return;
    free(m->norm_prev); free(m->norm_out); free(m->down); free(m->up); free(m->step);
    free(m->enc_norm); free(m->enc1_w); free(m->enc1_b); free(m->enc2_w); free(m->enc2_b);
    free(m->pred1_w); free(m->pred1_b); free(m->pred2_w); free(m->pred2_b);
    free(m->halt1_w); free(m->halt1_b); free(m->halt2_w); free(m->halt2_b);
    if (m->lora) {
        for (i = 0; i < m->n_lora; i++) {
            free(m->lora[i].a);
            free(m->lora[i].b);
        }
        free(m->lora);
    }
    free(m);
}

#define REQ_U32(key, field)                                                                  \
    do {                                                                                     \
        uint64_t v_;                                                                         \
        if (awz_gguf_get_u64(&g, "anima_stillness." key, &v_) != 0 || v_ > 0xffffffffull) { \
            set_err(err, errlen, "missing/invalid metadata", "anima_stillness." key);        \
            rc = AWZ_STILL_EFORMAT;                                                          \
            goto fail;                                                                       \
        }                                                                                    \
        info->field = (uint32_t)v_;                                                          \
    } while (0)
#define REQ_F64(key, field)                                                                  \
    do {                                                                                     \
        if (awz_gguf_get_f64(&g, "anima_stillness." key, &info->field) != 0) {               \
            set_err(err, errlen, "missing/invalid metadata", "anima_stillness." key);        \
            rc = AWZ_STILL_EFORMAT;                                                          \
            goto fail;                                                                       \
        }                                                                                    \
    } while (0)
#define LOAD(dst, name, r, c)                                       \
    do {                                                            \
        (dst) = load_tensor(&g, (name), (r), (c), err, errlen, &rc); \
        if (!(dst)) goto fail;                                      \
    } while (0)

int awz_stillness_load(const char *path, awz_stillness **out, char *err, size_t errlen) {
    awz_gguf g;
    awz_stillness *m;
    awz_stillness_info *info;
    char arch[64];
    double eps;
    float *gate_logit = NULL;
    int rc, li, pj;
    uint64_t H, B, L, HH, K;

    if (!path || !out) return AWZ_STILL_EINVAL;
    *out = NULL;
    rc = awz_gguf_open(path, &g, err, errlen);
    if (rc != 0) return rc == -1 ? AWZ_STILL_EIO : AWZ_STILL_EFORMAT;
    m = (awz_stillness *)calloc(1, sizeof(*m));
    if (!m) {
        awz_gguf_close(&g);
        return AWZ_STILL_ENOMEM;
    }
    info = &m->info;
    rc = AWZ_STILL_OK;
    if (awz_gguf_get_str(&g, "general.architecture", arch, sizeof(arch)) != 0 ||
        strcmp(arch, "anima-stillness") != 0) {
        set_err(err, errlen, "general.architecture != anima-stillness", path);
        rc = AWZ_STILL_EFORMAT;
        goto fail;
    }
    info->abi_version = AWZ_STILLNESS_ABI_VERSION;
    REQ_U32("format_version", format_version);
    if (info->format_version != 1) {
        set_err(err, errlen, "unsupported anima_stillness.format_version", NULL);
        rc = AWZ_STILL_EFORMAT;
        goto fail;
    }
    REQ_U32("hidden_size", hidden_size);
    REQ_U32("bridge_bottleneck", bottleneck);
    REQ_U32("wm_latent_dim", latent_dim);
    REQ_U32("halt_hidden", halt_hidden);
    REQ_U32("trained_max_loops", trained_max_loops);
    REQ_U32("core_start", core_start);
    REQ_U32("core_end", core_end);
    REQ_U32("num_layers", num_layers);
    REQ_U32("lora_rank", lora_rank);
    REQ_U32("lora_count", lora_count);
    REQ_F64("lora_alpha", lora_alpha);
    REQ_F64("halt_prob_threshold", halt_prob_threshold);
    REQ_F64("abstain_prob_threshold", abstain_prob_threshold);
    REQ_F64("jepa_energy_threshold", jepa_energy_threshold);
    REQ_F64("abstain_energy_mult", abstain_energy_mult);
    if (awz_gguf_get_f64(&g, "anima_stillness.bridge_rms_eps", &eps) != 0) {
        set_err(err, errlen, "missing metadata", "anima_stillness.bridge_rms_eps");
        rc = AWZ_STILL_EFORMAT;
        goto fail;
    }
    info->bridge_rms_eps = (float)eps;
    if (awz_gguf_get_f64(&g, "anima_stillness.wm_rms_eps", &eps) != 0) {
        set_err(err, errlen, "missing metadata", "anima_stillness.wm_rms_eps");
        rc = AWZ_STILL_EFORMAT;
        goto fail;
    }
    info->wm_rms_eps = (float)eps;
    awz_gguf_get_u64(&g, "anima_stillness.source.bytes", &info->source_bytes);
    awz_gguf_get_str(&g, "anima_stillness.base_model_id", info->base_model_id, sizeof(info->base_model_id));
    awz_gguf_get_str(&g, "anima_stillness.source.sha256", info->source_sha256, sizeof(info->source_sha256));
    awz_gguf_get_str(&g, "anima_stillness.bridge_dtype", info->bridge_dtype, sizeof(info->bridge_dtype));

    H = info->hidden_size;
    B = info->bottleneck;
    L = info->latent_dim;
    HH = info->halt_hidden;
    K = info->trained_max_loops;
    if (!H || !B || !L || !HH || !K || K > 64 || info->core_end <= info->core_start ||
        H > (1u << 20) || B > H * 4 || L > 65536 || HH > 65536) {
        set_err(err, errlen, "implausible anima_stillness dimensions", NULL);
        rc = AWZ_STILL_EFORMAT;
        goto fail;
    }
    LOAD(gate_logit, "stillness.bridge.gate_logit", 1, 0);
    m->gate_logit = gate_logit[0];
    info->gate = awz_stillness_sigmoid(gate_logit[0]);
    LOAD(m->norm_prev, "stillness.bridge.norm_prev.weight", H, 0);
    LOAD(m->norm_out, "stillness.bridge.norm_out.weight", H, 0);
    LOAD(m->down, "stillness.bridge.down.weight", B, H);
    LOAD(m->up, "stillness.bridge.up.weight", H, B);
    LOAD(m->step, "stillness.bridge.step_embed.weight", K + 1, H);
    LOAD(m->enc_norm, "stillness.wm.enc_norm.weight", H, 0);
    LOAD(m->enc1_w, "stillness.wm.enc1.weight", L, H);
    LOAD(m->enc1_b, "stillness.wm.enc1.bias", L, 0);
    LOAD(m->enc2_w, "stillness.wm.enc2.weight", L, L);
    LOAD(m->enc2_b, "stillness.wm.enc2.bias", L, 0);
    LOAD(m->pred1_w, "stillness.wm.pred1.weight", L, L);
    LOAD(m->pred1_b, "stillness.wm.pred1.bias", L, 0);
    LOAD(m->pred2_w, "stillness.wm.pred2.weight", L, L);
    LOAD(m->pred2_b, "stillness.wm.pred2.bias", L, 0);
    LOAD(m->halt1_w, "stillness.wm.halt1.weight", HH, L + 2);
    LOAD(m->halt1_b, "stillness.wm.halt1.bias", HH, 0);
    LOAD(m->halt2_w, "stillness.wm.halt2.weight", 1, HH);
    LOAD(m->halt2_b, "stillness.wm.halt2.bias", 1, 0);
    if (!finite_all(m->down, (size_t)(B * H)) || !finite_all(m->up, (size_t)(H * B)) ||
        !finite_all(m->step, (size_t)((K + 1) * H)) || !finite_all(m->enc1_w, (size_t)(L * H)) ||
        !finite_all(&m->gate_logit, 1)) {
        set_err(err, errlen, "non-finite weights in sidecar", NULL);
        rc = AWZ_STILL_EFORMAT;
        goto fail;
    }

    /* Loop-LoRA: core layers x 7 projections; dims inferred from tensors, rank must match. */
    if (info->core_end - info->core_start > 1024u) {
        set_err(err, errlen, "implausible core layer span", NULL);
        rc = AWZ_STILL_EFORMAT;
        goto fail;
    }
    m->n_core = (int)(info->core_end - info->core_start);
    m->n_lora = m->n_core * AWZ_STILL_N_PROJ;
    if ((uint32_t)m->n_lora != info->lora_count || info->lora_rank == 0 || info->lora_rank > 256u) {
        set_err(err, errlen, "lora_count != (core_end-core_start) * 7", NULL);
        rc = AWZ_STILL_EFORMAT;
        goto fail;
    }
    m->lora = (awz_stillness_lora *)calloc((size_t)m->n_lora, sizeof(awz_stillness_lora));
    if (!m->lora) { rc = AWZ_STILL_ENOMEM; goto fail; }
    for (li = 0; li < m->n_core; li++) {
        for (pj = 0; pj < AWZ_STILL_N_PROJ; pj++) {
            char na[96], nb[96];
            const awz_gguf_tensor *ta, *tb;
            awz_stillness_lora *lo = &m->lora[li * AWZ_STILL_N_PROJ + pj];
            snprintf(na, sizeof(na), "stillness.lora.%d.%s.a", (int)info->core_start + li, k_proj_names[pj]);
            snprintf(nb, sizeof(nb), "stillness.lora.%d.%s.b", (int)info->core_start + li, k_proj_names[pj]);
            ta = awz_gguf_find_tensor(&g, na);
            tb = awz_gguf_find_tensor(&g, nb);
            if (!ta || !tb || ta->n_dims != 2 || tb->n_dims != 2 || ta->ne[1] != info->lora_rank ||
                tb->ne[0] != info->lora_rank || ta->ne[0] == 0 || tb->ne[1] == 0 ||
                ta->ne[0] > (1u << 20) || tb->ne[1] > (1u << 20)) {
                set_err(err, errlen, "missing/malformed LoRA tensor", na);
                rc = AWZ_STILL_EFORMAT;
                goto fail;
            }
            lo->in_f = (int)ta->ne[0];
            lo->out_f = (int)tb->ne[1];
            LOAD(lo->a, na, info->lora_rank, (uint64_t)lo->in_f);
            LOAD(lo->b, nb, (uint64_t)lo->out_f, info->lora_rank);
        }
    }
    free(gate_logit);
    awz_gguf_close(&g);
    *out = m;
    return AWZ_STILL_OK;
fail:
    free(gate_logit);
    awz_gguf_close(&g);
    awz_stillness_free(m);
    return rc ? rc : AWZ_STILL_EFORMAT;
}

int awz_stillness_get_info(const awz_stillness *m, awz_stillness_info *info) {
    if (!m || !info) return AWZ_STILL_EINVAL;
    *info = m->info;
    return AWZ_STILL_OK;
}

/* ------------------------------------------------------------------------------- policy */
void awz_stillness_default_policy(const awz_stillness *m, awz_stillness_policy *p) {
    if (!p) return;
    if (!m) {
        p->max_k = 3;
        p->halt_prob = 0.72;
        p->halt_energy = 0.35;
        p->abstain_prob = 0.45;
        p->abstain_energy = 0.35 * 1.6;
        return;
    }
    p->max_k = (int)m->info.trained_max_loops;
    p->halt_prob = m->info.halt_prob_threshold;
    p->halt_energy = m->info.jepa_energy_threshold;
    p->abstain_prob = m->info.abstain_prob_threshold;
    p->abstain_energy = m->info.jepa_energy_threshold * m->info.abstain_energy_mult;
}

int awz_stillness_decide(const awz_stillness_policy *p, int k, float p_correct, float energy) {
    if (!p || !isfinite(p_correct) || !isfinite(energy)) return AWZ_STILL_ABSTAIN;
    /* Python compares float(tensor) (float32 widened to double) against double thresholds. */
    double pc = (double)p_correct, e = (double)energy;
    int halted = pc >= p->halt_prob && e <= p->halt_energy;
    if (!halted && k < p->max_k) return AWZ_STILL_CONTINUE;
    if (pc < p->abstain_prob || e > p->abstain_energy) return AWZ_STILL_ABSTAIN;
    return halted ? AWZ_STILL_HALT : AWZ_STILL_ANSWER;
}

/* ------------------------------------------------------------------------------- CPU math */
static float silu(float x) { return x / (1.0f + expf(-x)); }

/* y[o] = sum_i W[o, i] * x[i] (+ b[o]) with double accumulation */
static void matvec(const float *W, const float *b, const float *x, int n_out, int n_in, float *y) {
    int o, i;
    for (o = 0; o < n_out; o++) {
        const float *w = W + (size_t)o * n_in;
        double acc = b ? (double)b[o] : 0.0;
        for (i = 0; i < n_in; i++) acc += (double)w[i] * (double)x[i];
        y[o] = (float)acc;
    }
}

static void rmsnorm(const float *x, const float *w, int n, float eps, float *y) {
    double ss = 0.0;
    float inv;
    int i;
    for (i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    inv = (float)(1.0 / sqrt(ss / n + (double)eps));
    for (i = 0; i < n; i++) y[i] = x[i] * inv * w[i];
}

static void l2normalize(float *x, int n) {
    double ss = 0.0, nrm;
    int i;
    for (i = 0; i < n; i++) ss += (double)x[i] * (double)x[i];
    nrm = sqrt(ss);
    if (nrm < 1e-12) nrm = 1e-12; /* F.normalize eps */
    for (i = 0; i < n; i++) x[i] = (float)(x[i] / nrm);
}

int awz_stillness_bridge_cpu(const awz_stillness *m, const float *h_prelude, const float *h_prev,
                             int n_tokens, int loop_idx, float *out) {
    int H, B, t, i, step_id;
    float *xn, *a, *d;
    if (!m || !h_prelude || !h_prev || !out || n_tokens < 0 || loop_idx < 0) return AWZ_STILL_EINVAL;
    H = (int)m->info.hidden_size;
    B = (int)m->info.bottleneck;
    step_id = loop_idx < (int)m->info.trained_max_loops ? loop_idx : (int)m->info.trained_max_loops;
    xn = (float *)malloc(sizeof(float) * (size_t)(H + B + H));
    if (!xn) return AWZ_STILL_ENOMEM;
    a = xn + H;
    d = a + B;
    for (t = 0; t < n_tokens; t++) {
        const float *hp = h_prelude + (size_t)t * H, *hv = h_prev + (size_t)t * H;
        const float *st = m->step + (size_t)step_id * H;
        float *o = out + (size_t)t * H;
        rmsnorm(hv, m->norm_prev, H, m->info.bridge_rms_eps, xn);
        matvec(m->down, NULL, xn, B, H, a);
        for (i = 0; i < B; i++) a[i] = silu(a[i]);
        matvec(m->up, NULL, a, H, B, d);
        for (i = 0; i < H; i++) o[i] = hp[i] + m->info.gate * (d[i] + st[i]);
    }
    free(xn);
    return AWZ_STILL_OK;
}

int awz_stillness_wm_cpu(const awz_stillness *m, const float *pooled, int n, int loop_k,
                         float *z_out, float *energy, float *logit) {
    int H, L, HH, r, i;
    float *buf, *xn, *t1, *z, *t2, *zp, *feat, *hh;
    if (!m || !pooled || n < 0 || loop_k < 0 || !energy || !logit) return AWZ_STILL_EINVAL;
    H = (int)m->info.hidden_size;
    L = (int)m->info.latent_dim;
    HH = (int)m->info.halt_hidden;
    buf = (float *)malloc(sizeof(float) * (size_t)(H + 4 * L + (L + 2) + HH));
    if (!buf) return AWZ_STILL_ENOMEM;
    xn = buf;
    t1 = xn + H;
    z = t1 + L;
    t2 = z + L;
    zp = t2 + L;
    feat = zp + L;
    hh = feat + L + 2;
    for (r = 0; r < n; r++) {
        double e = 0.0, lg;
        rmsnorm(pooled + (size_t)r * H, m->enc_norm, H, m->info.wm_rms_eps, xn);
        matvec(m->enc1_w, m->enc1_b, xn, L, H, t1);
        for (i = 0; i < L; i++) t1[i] = silu(t1[i]);
        matvec(m->enc2_w, m->enc2_b, t1, L, L, z);
        l2normalize(z, L);
        matvec(m->pred1_w, m->pred1_b, z, L, L, t2);
        for (i = 0; i < L; i++) t2[i] = silu(t2[i]);
        matvec(m->pred2_w, m->pred2_b, t2, L, L, zp);
        l2normalize(zp, L);
        for (i = 0; i < L; i++) {
            double d = (double)zp[i] - (double)z[i];
            e += d * d;
        }
        e /= L;
        memcpy(feat, z, sizeof(float) * (size_t)L);
        feat[L] = (float)e;
        feat[L + 1] = (float)((double)loop_k / (double)m->info.trained_max_loops);
        matvec(m->halt1_w, m->halt1_b, feat, HH, L + 2, hh);
        for (i = 0; i < HH; i++) hh[i] = silu(hh[i]);
        lg = m->halt2_b[0];
        for (i = 0; i < HH; i++) lg += (double)m->halt2_w[i] * (double)hh[i];
        energy[r] = (float)e;
        logit[r] = (float)lg;
        if (z_out) memcpy(z_out + (size_t)r * L, z, sizeof(float) * (size_t)L);
    }
    free(buf);
    return AWZ_STILL_OK;
}

const awz_stillness_lora *awz_stillness_lora_get(const awz_stillness *m, int layer, int proj) {
    int li;
    if (!m || proj < 0 || proj >= AWZ_STILL_N_PROJ) return NULL;
    li = layer - (int)m->info.core_start;
    if (li < 0 || li >= m->n_core) return NULL;
    return &m->lora[li * AWZ_STILL_N_PROJ + proj];
}

int awz_stillness_lora_dims(const awz_stillness *m, int layer, int proj, int *in_f, int *out_f) {
    const awz_stillness_lora *lo = awz_stillness_lora_get(m, layer, proj);
    if (!lo) return AWZ_STILL_EINVAL;
    if (in_f) *in_f = lo->in_f;
    if (out_f) *out_f = lo->out_f;
    return AWZ_STILL_OK;
}

float awz_stillness_lora_scale(const awz_stillness *m, int num_loops) {
    double base, div;
    if (!m || m->info.lora_rank == 0) return 0.0f;
    base = m->info.lora_alpha / (double)m->info.lora_rank;
    div = num_loops > 1 ? (double)num_loops : 1.0;
    return (float)(base / div);
}

int awz_stillness_lora_apply_cpu(const awz_stillness *m, int layer, int proj, const float *x,
                                 int n_tokens, int num_loops, float *y) {
    const awz_stillness_lora *lo = awz_stillness_lora_get(m, layer, proj);
    int R, t, r, o, i;
    float scale, tmp[256];
    if (!lo || !x || !y || n_tokens < 0) return AWZ_STILL_EINVAL;
    R = (int)m->info.lora_rank;
    if (R > 256) return AWZ_STILL_EINVAL;
    scale = awz_stillness_lora_scale(m, num_loops);
    for (t = 0; t < n_tokens; t++) {
        const float *xt = x + (size_t)t * lo->in_f;
        float *yt = y + (size_t)t * lo->out_f;
        for (r = 0; r < R; r++) {
            double acc = 0.0;
            const float *ar = lo->a + (size_t)r * lo->in_f;
            for (i = 0; i < lo->in_f; i++) acc += (double)ar[i] * (double)xt[i];
            tmp[r] = (float)acc;
        }
        for (o = 0; o < lo->out_f; o++) {
            double acc = 0.0;
            const float *br = lo->b + (size_t)o * R;
            for (r = 0; r < R; r++) acc += (double)br[r] * (double)tmp[r];
            yt[o] += (float)(acc * scale);
        }
    }
    return AWZ_STILL_OK;
}

/* ------------------------------------------------------------------------------- driver */
int awz_stillness_run_adaptive(const awz_stillness *m, const awz_stillness_policy *p,
                               awz_stillness_core_fn core_fn, void *user,
                               awz_stillness_outcome *out) {
    int k, H, rc;
    float *pooled;
    if (!m || !p || !core_fn || !out || p->max_k < 1) return AWZ_STILL_EINVAL;
    H = (int)m->info.hidden_size;
    pooled = (float *)malloc(sizeof(float) * (size_t)H);
    if (!pooled) return AWZ_STILL_ENOMEM;
    memset(out, 0, sizeof(*out));
    for (k = 1; k <= p->max_k; k++) {
        float e, lg, pc;
        int v;
        if (core_fn(user, k, pooled) != 0) {
            free(pooled);
            return AWZ_STILL_ECALLBACK;
        }
        rc = awz_stillness_wm_cpu(m, pooled, 1, k, NULL, &e, &lg);
        if (rc != AWZ_STILL_OK) {
            free(pooled);
            return rc;
        }
        pc = awz_stillness_sigmoid(lg);
        v = awz_stillness_decide(p, k, pc, e);
        out->chosen_k = k;
        out->p_correct = pc;
        out->energy = e;
        out->logit = lg;
        if (v != AWZ_STILL_CONTINUE) {
            out->verdict = v;
            out->abstain = v == AWZ_STILL_ABSTAIN;
            break;
        }
    }
    free(pooled);
    return AWZ_STILL_OK;
}

#ifndef AWZ_STILLNESS_WITH_CUDA
/* CPU-only build: CUDA entry points fail closed. */
int awz_stillness_has_cuda(void) { return 0; }
int awz_stillness_gpu_create(const awz_stillness *m, int device, int upload_lora,
                             awz_stillness_gpu **out, char *err, size_t errlen) {
    (void)m; (void)device; (void)upload_lora;
    if (out) *out = NULL;
    set_err(err, errlen, "libawzeal_stillness_cpu built without CUDA", NULL);
    return AWZ_STILL_ECUDA;
}
void awz_stillness_gpu_destroy(awz_stillness_gpu *g) { (void)g; }
size_t awz_stillness_gpu_bytes(const awz_stillness_gpu *g) { (void)g; return 0; }
int awz_stillness_gpu_bridge(awz_stillness_gpu *g, const float *a, const float *b, int n, int k,
                             float *o, void *s) {
    (void)g; (void)a; (void)b; (void)n; (void)k; (void)o; (void)s;
    return AWZ_STILL_ECUDA;
}
int awz_stillness_gpu_bridge_bf16(awz_stillness_gpu *g, const uint16_t *a, const uint16_t *b,
                                  int n, int k, uint16_t *o, void *s) {
    (void)g; (void)a; (void)b; (void)n; (void)k; (void)o; (void)s;
    return AWZ_STILL_ECUDA;
}
int awz_stillness_gpu_wm(awz_stillness_gpu *g, const float *p, int n, int k, float *z, float *e,
                         float *l, void *s) {
    (void)g; (void)p; (void)n; (void)k; (void)z; (void)e; (void)l; (void)s;
    return AWZ_STILL_ECUDA;
}
int awz_stillness_gpu_lora_apply(awz_stillness_gpu *g, int layer, int proj, const float *x, int n,
                                 int loops, float *y, void *s) {
    (void)g; (void)layer; (void)proj; (void)x; (void)n; (void)loops; (void)y; (void)s;
    return AWZ_STILL_ECUDA;
}
int awz_stillness_gpu_bridge_host(awz_stillness_gpu *g, const float *a, const float *b, int n,
                                  int k, float *o) {
    (void)g; (void)a; (void)b; (void)n; (void)k; (void)o;
    return AWZ_STILL_ECUDA;
}
int awz_stillness_gpu_wm_host(awz_stillness_gpu *g, const float *p, int n, int k, float *z,
                              float *e, float *l) {
    (void)g; (void)p; (void)n; (void)k; (void)z; (void)e; (void)l;
    return AWZ_STILL_ECUDA;
}
int awz_stillness_gpu_lora_apply_host(awz_stillness_gpu *g, int layer, int proj, const float *x,
                                      int n, int loops, float *y) {
    (void)g; (void)layer; (void)proj; (void)x; (void)n; (void)loops; (void)y;
    return AWZ_STILL_ECUDA;
}
#endif
