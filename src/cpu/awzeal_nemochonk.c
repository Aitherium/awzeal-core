/* awzeal_nemochonk.c — native CPU engine for the `nemochonk` architecture (Mistral 5 MoE / AitherGale-95B)
 * with TYPE_LB2_BIN (ggml type 150) v3 mixed-format + Walsh-Hadamard H_128 routed experts.
 *
 * Clean-room C99 + OpenMP implementation matching upstream ggml-org/llama.cpp PR #35028
 * (`src/models/nemochonk.cpp`) math op-for-op, with AVX2/FMA/F16C fast paths.
 */
#define _POSIX_C_SOURCE 200809L

#include "cpu/awzeal_nemochonk.h"
#include "portable/unicode_flags.h"

#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define NC_HAVE_AVX2 1
#else
#define NC_HAVE_AVX2 0
#endif

#if defined(__F16C__)
#include <immintrin.h>
#define NC_HAVE_F16C 1
#else
#define NC_HAVE_F16C 0
#endif

/* =========================== Constants =========================== */

#define GGUF_MAGIC_U32 0x46554747u /* "GGUF" */

enum {
    GGUF_T_UINT8   = 0,
    GGUF_T_INT8    = 1,
    GGUF_T_UINT16  = 2,
    GGUF_T_INT16   = 3,
    GGUF_T_UINT32  = 4,
    GGUF_T_INT32   = 5,
    GGUF_T_FLOAT32 = 6,
    GGUF_T_BOOL    = 7,
    GGUF_T_STRING  = 8,
    GGUF_T_ARRAY   = 9,
    GGUF_T_UINT64  = 10,
    GGUF_T_INT64   = 11,
    GGUF_T_FLOAT64 = 12,
};

enum {
    GGML_T_F32    = 0,
    GGML_T_F16    = 1,
    GGML_T_Q8_0   = 8,
    GGML_T_Q6_K   = 14,
    GGML_T_BF16   = 30,
    GGML_T_MXFP4  = 39,
    GGML_T_PTQ1_0 = 143,
    GGML_T_LB2    = 150,
};

#define LB2_MAGIC             0x4232424Cu /* "LB2B" */
#define LB2_VER_V3            3u
#define LB2_FLAG_VAR_RANK     1u
#define LB2_FLAG_HYBRID_SP    2u
#define LB2_FLAG_MIXED_FMT    4u
#define LB2_FLAG_HADAMARD_128 8u
#define LB2_FMT_SHIFT         28u
#define LB2_RANK_MASK         0x0FFFFFFFu
#define LB2_FMT_LEGACY        0
#define LB2_FMT_PTQ1_0        1
#define LB2_FMT_PTQ2_0        2
#define LB2_FMT_MXFP4         3
#define LB2_FMT_PTQ2_A32      4

#define NC_MAX_LAYERS  128
#define NC_MAX_STREAMS 3
#define NC_RELU_CLAMP  16.0f
#define NC_PREFILL_BLK 32

typedef struct {
    uint32_t magic;
    uint32_t n_out;
    uint32_t n_in;
    uint32_t r_max;
    uint32_t n_experts;
    uint32_t off_offsets;
    uint32_t off_ranks;
    uint32_t off_records;
    uint32_t n_lb2_recs;
    uint32_t off_dense_slots;
    uint32_t version;
    uint32_t flags;
    uint64_t total_bytes;
    uint64_t off_ptq1_data;
} lb2_v3_dir_t;

typedef struct {
    const uint8_t *data;
    uint32_t       type;
    uint32_t       ndims;
    uint64_t       ne[4];
    uint64_t       nbytes;
} nc_tensor_t;

typedef struct {
    int is_recr;    /* 1 = GDP recurrent, 0 = MQA attention */
    int has_ffn;    /* 1 = has FFN (dense or MoE) */
    int is_moe;     /* 1 = MoE FFN, 0 = dense FFN */
    int n_ff;       /* dense FFN dim or 0 */
    int n_ff_exp;   /* MoE expert dim or 0 */
    int mqa_idx;    /* 0..n_mqa-1 if !is_recr else -1 */
    int gdp_idx;    /* 0..n_gdp-1 if is_recr else -1 */

    /* Hyper-connections (F32) */
    const float *hc_attn_read;  /* [3] */
    const float *hc_attn_write; /* [3] */
    const float *hc_attn_mix;   /* [3, 3] */
    const float *attn_norm;     /* [n_embd] */

    const float *hc_ffn_read;   /* [3] */
    const float *hc_ffn_write;  /* [3] */
    const float *hc_ffn_mix;    /* [3, 3] */
    const float *ffn_norm;      /* [n_embd] */
    const float *hc_moe_read;   /* [3] */
    const float *ffn_pre_exp_norm; /* [n_embd] */

    /* GDP weights */
    nc_tensor_t  wq, wk, wv, wo, wg;
    nc_tensor_t  ssm_alpha, ssm_beta;
    const float *ssm_a;         /* [h] */
    const float *ssm_dt_b;      /* [h] */
    const float *ssm_norm;      /* [d_inner] */
    const float *ssm_conv1d;    /* [4, channels] */

    /* MQA + DSA indexer weights */
    nc_tensor_t  idx_q_b, idx_k, idx_proj;
    const float *idx_q_norm, *idx_q_norm_b;
    const float *idx_k_norm, *idx_k_norm_b;

    /* Dense FFN weights */
    nc_tensor_t  ffn_up, ffn_down;

    /* MoE weights */
    nc_tensor_t  ffn_gate_inp;     /* [n_embd, n_expert] */
    const float *exp_probs_b;      /* [n_expert] */
    nc_tensor_t  ffn_latent_down;  /* [n_embd, d_latent] */
    nc_tensor_t  ffn_latent_up;    /* [d_latent, n_embd] */
    const float *ffn_routed_norm;  /* [d_latent] */
    nc_tensor_t  ffn_up_exps;      /* LB2_BIN or MXFP4 [d_latent, n_ff_exp, n_expert] */
    nc_tensor_t  ffn_down_exps;    /* LB2_BIN or MXFP4 [n_ff_exp, d_latent, n_expert] */
    nc_tensor_t  ffn_up_shexp;     /* [n_embd, n_ff_exp] */
    nc_tensor_t  ffn_down_shexp;   /* [n_ff_exp, n_embd] */
} nc_layer_t;

typedef struct {
    const char *ptr;
    uint32_t    len;
} nc_str_t;

typedef struct {
    uint64_t hash;
    uint32_t idx; /* 1-based; 0 = empty */
} nc_ht_entry_t;

typedef struct {
    int            n_vocab;
    int            n_merges;
    int            bos_id;
    int            eos_id;
    int            add_bos;
    nc_str_t      *tokens;      /* [n_vocab] into mmap */
    uint8_t       *tok_type;    /* [n_vocab] */
    nc_str_t      *merges;      /* [n_merges] into mmap */
    nc_ht_entry_t *vocab_ht;    /* power-of-2 hash table */
    uint32_t       vocab_mask;
    nc_ht_entry_t *merge_ht;    /* power-of-2 hash table (maps "a b" -> merge rank + 1) */
    uint32_t       merge_mask;
    uint8_t        b2u[256][2]; /* GPT-2 bytes_to_unicode UTF-8 bytes */
    uint8_t        b2u_len[256];
    int16_t        u2b[512];    /* inverse: unicode cp < 512 -> byte (0..255) or -1 */
    int           *special_ids; /* sorted longest-first special token ids (type==3) */
    int            n_special;
} nc_vocab_t;

struct awzeal_nc {
    /* mmap */
    int            fd;
    const uint8_t *map;
    uint64_t       file_size;

    /* hparams */
    int   n_layer_all;
    int   n_layer_nextn;
    int   n_layer;
    int   n_gdp;
    int   n_mqa;
    int   n_moe;
    int   n_dense_ffn;
    int   n_embd;
    int   n_vocab;
    int   n_head;
    int   d_head_k;
    int   d_head_v;
    int   n_expert;
    int   n_expert_used;
    int   d_latent;
    int   n_stream;
    int   idx_n_head;
    int   idx_d_head;
    int   idx_top_k;
    int   ssm_d_conv;
    int   ssm_h;
    int   ssm_d;
    int   ssm_v;
    int   ssm_d_inner;
    int   ssm_r;
    int   ssm_channels;
    float ssm_decay_min;
    float f_norm_rms_eps;
    float f_norm_eps;
    float expert_weights_scale;
    int   expert_weights_norm;
    int   router_bias_on_logits;
    int   n_ctx;
    int   pos;
    int   n_threads;

    /* LB2 summary stats */
    int64_t lb2_tensors;
    int64_t lb2_ptq1, lb2_ptq2, lb2_mxfp4, lb2_ptq2_a32;
    int     lb2_hadamard;
    int64_t lb2_all_tensors;
    int64_t lb2_all_ptq1, lb2_all_ptq2, lb2_all_mxfp4, lb2_all_ptq2_a32;

    /* Global tensors */
    nc_tensor_t  tok_embd;
    nc_tensor_t  output_w;
    const float *output_norm;
    const float *hc_head_read;
    nc_layer_t   layers[NC_MAX_LAYERS];

    /* Runtime state */
    float *gdp_conv_state; /* [n_gdp, ssm_channels, 3] */
    float *gdp_ssm_state;  /* [n_gdp, ssm_h, ssm_v, ssm_d] (exact: rows v..d-1 are always 0) */
    float *mqa_k_cache;    /* [n_mqa, n_ctx, d_head_k] */
    float *mqa_v_cache;    /* [n_mqa, n_ctx, d_head_v] */
    float *mqa_idx_k;      /* [n_mqa, n_ctx, idx_d_head] */

    /* Reusable scratch buffers */
    float *sc_streams;     /* [NC_PREFILL_BLK, n_embd * 3] */
    float *sc_cur;         /* [NC_PREFILL_BLK, n_embd] */
    float *sc_shortcut;    /* [NC_PREFILL_BLK, n_embd] */
    float *sc_upd;         /* [NC_PREFILL_BLK, n_embd] */
    float *sc_qkv;         /* [NC_PREFILL_BLK, ssm_channels] */
    float *sc_gate;        /* [NC_PREFILL_BLK, ssm_d_inner] */
    float *sc_alpha;       /* [NC_PREFILL_BLK, ssm_h] */
    float *sc_beta;        /* [NC_PREFILL_BLK, ssm_h * 3] */
    float *sc_gdp_out;     /* [NC_PREFILL_BLK, ssm_d_inner] */
    float *sc_mqa_q;       /* [NC_PREFILL_BLK, n_head * d_head_k] */
    float *sc_mqa_k;       /* [NC_PREFILL_BLK, d_head_k] */
    float *sc_mqa_v;       /* [NC_PREFILL_BLK, d_head_v] */
    float *sc_mqa_out;     /* [NC_PREFILL_BLK, n_head * d_head_v] */
    float *sc_idx_q;       /* [idx_n_head * idx_d_head] */
    float *sc_idx_k;       /* [NC_PREFILL_BLK, idx_d_head] */
    float *sc_idx_w;       /* [idx_n_head] */
    float *sc_idx_scores;  /* [n_ctx] */
    int   *sc_idx_order;   /* [n_ctx] */
    float *sc_attn_probs;  /* [n_ctx] */
    float *sc_ffn_mid;     /* [NC_PREFILL_BLK, 12288] */
    float *sc_router;      /* [NC_PREFILL_BLK, n_expert] */
    float *sc_latent;      /* [NC_PREFILL_BLK, d_latent] */
    float *sc_latent_rot;  /* [d_latent] */
    float *sc_latent_out;  /* [NC_PREFILL_BLK, d_latent] */
    float *sc_exp_mid;     /* [max_exp_ff] */
    float *sc_exp_out;     /* [d_latent] */
    float *sc_shared_mid;  /* [NC_PREFILL_BLK, max_exp_ff] */
    float *sc_shared_out;  /* [NC_PREFILL_BLK, n_embd] */
    float *sc_routed_out;  /* [NC_PREFILL_BLK, n_embd] */

    /* Timing (ms) */
    double prof[6];

    /* Tokenizer */
    nc_vocab_t vocab;
};

/* =========================== Small Utilities =========================== */

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e3 + (double)ts.tv_nsec * 1e-6;
}

static void set_err(char *err, int errlen, const char *fmt, ...) {
    if (!err || errlen <= 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, (size_t)errlen, fmt, ap);
    va_end(ap);
}

static inline float fp16_to_fp32(uint16_t h) {
#if NC_HAVE_F16C
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) bits = s;
        else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + (127u - 15u)) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
#endif
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits;
    if (x < 2) bits = 0x00200000u << x;
    else if (x == 255) bits = 0u;
    else bits = (uint32_t)(x - 1u) << 23;
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

static const float KVALUES_MXFP4[16] = {
    0.0f,  1.0f,  2.0f,  3.0f,  4.0f,  6.0f,  8.0f,  12.0f,
    0.0f, -1.0f, -2.0f, -3.0f, -4.0f, -6.0f, -8.0f, -12.0f
};

static int8_t g_ptq1_dec5[256][5];
static int    g_ptq1_lut_ready = 0;

static void init_ptq1_lut(void) {
    if (g_ptq1_lut_ready) return;
    for (int b = 0; b < 256; b++) {
        int m = 1;
        for (int n = 0; n < 5; n++) {
            g_ptq1_dec5[b][n] = (int8_t)(((((b * m) & 0xFF) * 3) >> 8) - 1);
            m *= 3;
        }
    }
    g_ptq1_lut_ready = 1;
}

static inline float nc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float nc_silu(float x) {
    return x / (1.0f + expf(-x));
}

static inline float nc_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static inline float nc_relu_clamp_sqr(float x) {
    if (x <= 0.0f) return 0.0f;
    float r = NC_RELU_CLAMP * tanhf(x * (1.0f / NC_RELU_CLAMP));
    return r * r;
}

/* Normalized blockwise Walsh-Hadamard transform H_128 (matches fwht_128_np bit-for-bit). */
static void fwht_128_inplace(float *v, int n) {
    const float inv_sqrt128 = 0.08838834764831844f; /* 1 / sqrt(128) */
    for (int base = 0; base < n; base += 128) {
        float *y = v + base;
        for (int h = 1; h < 128; h <<= 1) {
            for (int i = 0; i < 128; i += (h << 1)) {
                for (int j = 0; j < h; j++) {
                    float a = y[i + j];
                    float b = y[i + j + h];
                    y[i + j]     = a + b;
                    y[i + j + h] = a - b;
                }
            }
        }
        for (int i = 0; i < 128; i++) y[i] *= inv_sqrt128;
    }
}

/* =========================== SIMD Dot & Dequant Kernels =========================== */

#if NC_HAVE_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    s = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, s);
    s = _mm_add_ss(s, shuf);
    return _mm_cvtss_f32(s);
}
#endif

static inline float dot_f32(const float *a, const float *b, int n) {
#if NC_HAVE_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), acc0);
    }
    float s = hsum256_ps(acc0);
    for (; i < n; i++) s += a[i] * b[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += a[i] * b[i];
    return s;
#endif
}

static inline void mad_f32(float *dst, const float *src, float scale, int n) {
#if NC_HAVE_AVX2
    __m256 vs = _mm256_set1_ps(scale);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 d0 = _mm256_loadu_ps(dst + i);
        __m256 d1 = _mm256_loadu_ps(dst + i + 8);
        _mm256_storeu_ps(dst + i,     _mm256_fmadd_ps(_mm256_loadu_ps(src + i),     vs, d0));
        _mm256_storeu_ps(dst + i + 8, _mm256_fmadd_ps(_mm256_loadu_ps(src + i + 8), vs, d1));
    }
    for (; i + 8 <= n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(_mm256_loadu_ps(src + i), vs, _mm256_loadu_ps(dst + i)));
    }
    for (; i < n; i++) dst[i] += src[i] * scale;
#else
    for (int i = 0; i < n; i++) dst[i] += src[i] * scale;
#endif
}

static inline float dot_bf16_f32(const uint16_t *w, const float *x, int n) {
#if NC_HAVE_AVX2
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m128i h0 = _mm_loadu_si128((const __m128i *)(w + i));
        __m128i h1 = _mm_loadu_si128((const __m128i *)(w + i + 8));
        __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16));
        __m256 f1 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h1), 16));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i),     acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m128i h0 = _mm_loadu_si128((const __m128i *)(w + i));
        __m256 f0 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h0), 16));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i), acc0);
    }
    float s = hsum256_ps(acc0);
    for (; i < n; i++) s += bf16_to_fp32(w[i]) * x[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += bf16_to_fp32(w[i]) * x[i];
    return s;
#endif
}

static inline float dot_f16_f32(const uint16_t *w, const float *x, int n) {
#if NC_HAVE_AVX2 && NC_HAVE_F16C
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 f = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        acc = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + i), acc);
    }
    float s = hsum256_ps(acc);
    for (; i < n; i++) s += fp16_to_fp32(w[i]) * x[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += fp16_to_fp32(w[i]) * x[i];
    return s;
#endif
}

static inline float dot_q8_0_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 5;
#if NC_HAVE_AVX2
    __m256 total = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 34u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        __m256 vd = _mm256_set1_ps(fp16_to_fp32(dh));
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xb = x + (size_t)b * 32u;

        __m256 f0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 0))));
        __m256 f1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 8))));
        __m256 f2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 16))));
        __m256 f3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(qs + 24))));

        __m256 p0 = _mm256_mul_ps(f0, _mm256_loadu_ps(xb + 0));
        __m256 p1 = _mm256_mul_ps(f1, _mm256_loadu_ps(xb + 8));
        p0 = _mm256_fmadd_ps(f2, _mm256_loadu_ps(xb + 16), p0);
        p1 = _mm256_fmadd_ps(f3, _mm256_loadu_ps(xb + 24), p1);
        total = _mm256_fmadd_ps(vd, _mm256_add_ps(p0, p1), total);
    }
    return hsum256_ps(total);
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 34u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        float d = fp16_to_fp32(dh);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xb = x + (size_t)b * 32u;
        float s = 0.0f;
        for (int i = 0; i < 32; i++) s += (float)qs[i] * xb[i];
        sum += d * s;
    }
    return sum;
#endif
}

static void dequant_row_q6_k(const uint8_t *w, float *out, int n) {
    const int nb = n >> 8;
    for (int i = 0; i < nb; i++) {
        const uint8_t *blk = w + (size_t)i * 210u;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t  *sc = (const int8_t *)(blk + 192);
        uint16_t dh;
        memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        float *y = out + (size_t)i * 256u;

        for (int half = 0; half < 2; half++) {
            for (int l = 0; l < 32; l++) {
                int is = l >> 4;
                int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                y[l +  0] = d * (float)sc[is + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is + 6] * (float)q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
    }
}

static inline float dot_q6_k_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 8;
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t *blk = w + (size_t)i * 210u;
        const uint8_t *ql = blk;
        const uint8_t *qh = blk + 128;
        const int8_t  *sc = (const int8_t *)(blk + 192);
        uint16_t dh;
        memcpy(&dh, blk + 208, 2);
        const float d = fp16_to_fp32(dh);
        const float *xb = x + (size_t)i * 256u;
        float bsum = 0.0f;

        for (int half = 0; half < 2; half++) {
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            float s4 = 0.0f, s5 = 0.0f, s6 = 0.0f, s7 = 0.0f;
            for (int l = 0; l < 16; l++) {
                int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                s0 += (float)q1 * xb[l +  0];
                s2 += (float)q2 * xb[l + 32];
                s4 += (float)q3 * xb[l + 64];
                s6 += (float)q4 * xb[l + 96];
            }
            for (int l = 16; l < 32; l++) {
                int q1 = (int)((ql[l +  0] & 0xFu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xFu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
                int q3 = (int)((ql[l +  0] >> 4)   | (((qh[l] >> 4) & 3u) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3u) << 4)) - 32;
                s1 += (float)q1 * xb[l +  0];
                s3 += (float)q2 * xb[l + 32];
                s5 += (float)q3 * xb[l + 64];
                s7 += (float)q4 * xb[l + 96];
            }
            bsum += (float)sc[0] * s0 + (float)sc[1] * s1 +
                    (float)sc[2] * s2 + (float)sc[3] * s3 +
                    (float)sc[4] * s4 + (float)sc[5] * s5 +
                    (float)sc[6] * s6 + (float)sc[7] * s7;
            xb += 128;
            ql += 64;
            qh += 32;
            sc += 8;
        }
        sum += d * bsum;
    }
    return sum;
}

static inline float dot_mxfp4_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 5;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 17u;
        const float d = e8m0_to_fp32_half(blk[0]);
        const uint8_t *qs = blk + 1;
        const float *xb = x + (size_t)b * 32u;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            uint8_t u = qs[j];
            s += KVALUES_MXFP4[u & 0x0Fu] * xb[j] + KVALUES_MXFP4[u >> 4] * xb[j + 16];
        }
        sum += d * s;
    }
    return sum;
}

static inline float dot_ptq1_0_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 7;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 28u;
        uint16_t dh;
        memcpy(&dh, blk + 26, 2);
        const float d = fp16_to_fp32(dh);
        const float *xb = x + (size_t)b * 128u;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            const int8_t *t = g_ptq1_dec5[blk[j]];
            s += (float)t[0] * xb[j +  0] + (float)t[1] * xb[j + 16] +
                 (float)t[2] * xb[j + 32] + (float)t[3] * xb[j + 48] +
                 (float)t[4] * xb[j + 64];
        }
        for (int j = 0; j < 8; j++) {
            const int8_t *t = g_ptq1_dec5[blk[16 + j]];
            s += (float)t[0] * xb[80 + j +  0] + (float)t[1] * xb[80 + j +  8] +
                 (float)t[2] * xb[80 + j + 16] + (float)t[3] * xb[80 + j + 24] +
                 (float)t[4] * xb[80 + j + 32];
        }
        for (int j = 0; j < 2; j++) {
            const int8_t *t = g_ptq1_dec5[blk[24 + j]];
            s += (float)t[0] * xb[120 + j + 0] + (float)t[1] * xb[120 + j + 2] +
                 (float)t[2] * xb[120 + j + 4] + (float)t[3] * xb[120 + j + 6];
        }
        sum += d * s;
    }
    return sum;
}

static inline float dot_ptq2_0_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 7;
    static const float LUT[4] = { -3.0f, -1.0f, 1.0f, 3.0f };
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 34u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t *qs = blk + 2;
        const float *xb = x + (size_t)b * 128u;
#if NC_HAVE_AVX2
        __m256 acc0 = _mm256_setzero_ps();
        __m256 acc1 = _mm256_setzero_ps();
        const __m256i shf0  = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i shf1  = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i mask3 = _mm256_set1_epi32(3);
        const __m256  vtwo  = _mm256_set1_ps(2.0f);
        const __m256  vneg3 = _mm256_set1_ps(-3.0f);
        for (int i = 0; i < 32; i += 4) {
            uint32_t word;
            memcpy(&word, qs + i, 4);
            __m256i vw = _mm256_set1_epi32((int32_t)word);
            __m256i c0 = _mm256_and_si256(_mm256_srlv_epi32(vw, shf0), mask3);
            __m256i c1 = _mm256_and_si256(_mm256_srlv_epi32(vw, shf1), mask3);
            __m256  f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c0), vtwo, vneg3);
            __m256  f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(c1), vtwo, vneg3);
            acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(xb + i * 4),     acc0);
            acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(xb + i * 4 + 8), acc1);
        }
        sum += d * hsum256_ps(_mm256_add_ps(acc0, acc1));
#else
        float s = 0.0f;
        for (int i = 0; i < 32; i++) {
            uint8_t u = qs[i];
            s += LUT[(u >> 0) & 3] * xb[i * 4 + 0] +
                 LUT[(u >> 2) & 3] * xb[i * 4 + 1] +
                 LUT[(u >> 4) & 3] * xb[i * 4 + 2] +
                 LUT[(u >> 6) & 3] * xb[i * 4 + 3];
        }
        sum += d * s;
#endif
    }
    (void)LUT;
    return sum;
}

static inline float dot_ptq2_a32_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 7;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 40u;
        uint16_t dh, dmh;
        memcpy(&dh,  blk + 0, 2);
        memcpy(&dmh, blk + 2, 2);
        const float d  = fp16_to_fp32(dh)  * (1.0f / 15.0f);
        const float dm = fp16_to_fp32(dmh) * (1.0f / 15.0f);
        const uint8_t *sc_mn = blk + 4;
        const uint8_t *qs    = blk + 8;
        const float *xb = x + (size_t)b * 128u;
#if NC_HAVE_AVX2
        const __m256i shf0  = _mm256_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14);
        const __m256i shf1  = _mm256_setr_epi32(16, 18, 20, 22, 24, 26, 28, 30);
        const __m256i mask3 = _mm256_set1_epi32(3);
        for (int sb = 0; sb < 4; sb++) {
            const float sub_d = d  * (float)(sc_mn[sb] & 0x0Fu);
            const float sub_m = dm * (float)(sc_mn[sb] >> 4);
            const uint8_t *qsb = qs + sb * 8;
            const float *xs = xb + sb * 32;
            uint32_t w0, w1;
            memcpy(&w0, qsb + 0, 4);
            memcpy(&w1, qsb + 4, 4);
            __m256i vw0 = _mm256_set1_epi32((int32_t)w0);
            __m256i vw1 = _mm256_set1_epi32((int32_t)w1);
            __m256 x0 = _mm256_loadu_ps(xs + 0);
            __m256 x1 = _mm256_loadu_ps(xs + 8);
            __m256 x2 = _mm256_loadu_ps(xs + 16);
            __m256 x3 = _mm256_loadu_ps(xs + 24);
            __m256 vsx = _mm256_add_ps(_mm256_add_ps(x0, x1), _mm256_add_ps(x2, x3));
            __m256 vsq = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(vw0, shf0), mask3)), x0);
            vsq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(vw0, shf1), mask3)), x1, vsq);
            vsq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(vw1, shf0), mask3)), x2, vsq);
            vsq = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(_mm256_srlv_epi32(vw1, shf1), mask3)), x3, vsq);
            sum += sub_d * hsum256_ps(vsq) - sub_m * hsum256_ps(vsx);
        }
#else
        for (int sb = 0; sb < 4; sb++) {
            const float sub_d = d  * (float)(sc_mn[sb] & 0x0Fu);
            const float sub_m = dm * (float)(sc_mn[sb] >> 4);
            const uint8_t *qsb = qs + sb * 8;
            const float *xs = xb + sb * 32;
            float sqx = 0.0f, sx = 0.0f;
            for (int i = 0; i < 8; i++) {
                uint8_t u = qsb[i];
                float x0 = xs[i * 4 + 0], x1 = xs[i * 4 + 1], x2 = xs[i * 4 + 2], x3 = xs[i * 4 + 3];
                sx  += x0 + x1 + x2 + x3;
                sqx += (float)((u >> 0) & 3) * x0 + (float)((u >> 2) & 3) * x1 +
                       (float)((u >> 4) & 3) * x2 + (float)((u >> 6) & 3) * x3;
            }
            sum += sub_d * sqx - sub_m * sx;
        }
#endif
    }
    return sum;
}

/* Dequantizers for multi-token prefill reuse and self-test verification */
static void dequant_row_q8_0(const uint8_t *w, float *out, int n) {
    const int nb = n >> 5;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 34u;
        uint16_t dh; memcpy(&dh, blk, 2);
        float d = fp16_to_fp32(dh);
        const int8_t *qs = (const int8_t *)(blk + 2);
        for (int i = 0; i < 32; i++) out[b * 32 + i] = d * (float)qs[i];
    }
}

static void dequant_row_bf16(const uint16_t *w, float *out, int n) {
    for (int i = 0; i < n; i++) out[i] = bf16_to_fp32(w[i]);
}

static void dequant_row_f16(const uint16_t *w, float *out, int n) {
    for (int i = 0; i < n; i++) out[i] = fp16_to_fp32(w[i]);
}

static void dequant_row_mxfp4(const uint8_t *w, float *out, int n) {
    const int nb = n >> 5;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 17u;
        float d = e8m0_to_fp32_half(blk[0]);
        const uint8_t *qs = blk + 1;
        for (int j = 0; j < 16; j++) {
            out[b * 32 + j]      = KVALUES_MXFP4[qs[j] & 0x0Fu] * d;
            out[b * 32 + j + 16] = KVALUES_MXFP4[qs[j] >> 4]    * d;
        }
    }
}

static void dequant_row_ptq1_0(const uint8_t *w, float *out, int n) {
    const int nb = n >> 7;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 28u;
        uint16_t dh; memcpy(&dh, blk + 26, 2);
        float d = fp16_to_fp32(dh);
        float *y = out + (size_t)b * 128u;
        for (int j = 0; j < 16; j++) {
            const int8_t *t = g_ptq1_dec5[blk[j]];
            for (int k = 0; k < 5; k++) y[k * 16 + j] = (float)t[k] * d;
        }
        for (int j = 0; j < 8; j++) {
            const int8_t *t = g_ptq1_dec5[blk[16 + j]];
            for (int k = 0; k < 5; k++) y[80 + k * 8 + j] = (float)t[k] * d;
        }
        for (int j = 0; j < 2; j++) {
            const int8_t *t = g_ptq1_dec5[blk[24 + j]];
            for (int k = 0; k < 4; k++) y[120 + k * 2 + j] = (float)t[k] * d;
        }
    }
}

static void dequant_row_ptq2_0(const uint8_t *w, float *out, int n) {
    const int nb = n >> 7;
    static const float LUT[4] = { -3.0f, -1.0f, 1.0f, 3.0f };
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 34u;
        uint16_t dh; memcpy(&dh, blk, 2);
        float d = fp16_to_fp32(dh);
        const uint8_t *qs = blk + 2;
        float *y = out + (size_t)b * 128u;
        for (int i = 0; i < 32; i++) {
            uint8_t u = qs[i];
            y[i * 4 + 0] = LUT[(u >> 0) & 3] * d;
            y[i * 4 + 1] = LUT[(u >> 2) & 3] * d;
            y[i * 4 + 2] = LUT[(u >> 4) & 3] * d;
            y[i * 4 + 3] = LUT[(u >> 6) & 3] * d;
        }
    }
}

static void dequant_row_ptq2_a32(const uint8_t *w, float *out, int n) {
    const int nb = n >> 7;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 40u;
        uint16_t dh, dmh;
        memcpy(&dh, blk + 0, 2);
        memcpy(&dmh, blk + 2, 2);
        float d  = fp16_to_fp32(dh)  * (1.0f / 15.0f);
        float dm = fp16_to_fp32(dmh) * (1.0f / 15.0f);
        const uint8_t *sc_mn = blk + 4;
        const uint8_t *qs = blk + 8;
        float *y = out + (size_t)b * 128u;
        for (int sb = 0; sb < 4; sb++) {
            float sub_d = d  * (float)(sc_mn[sb] & 0x0Fu);
            float sub_m = dm * (float)(sc_mn[sb] >> 4);
            for (int i = 0; i < 8; i++) {
                uint8_t u = qs[sb * 8 + i];
                y[sb * 32 + i * 4 + 0] = sub_d * (float)((u >> 0) & 3) - sub_m;
                y[sb * 32 + i * 4 + 1] = sub_d * (float)((u >> 2) & 3) - sub_m;
                y[sb * 32 + i * 4 + 2] = sub_d * (float)((u >> 4) & 3) - sub_m;
                y[sb * 32 + i * 4 + 3] = sub_d * (float)((u >> 6) & 3) - sub_m;
            }
        }
    }
}

static size_t ggml_row_bytes(uint32_t type, int k) {
    switch (type) {
        case GGML_T_F32:    return (size_t)k * 4u;
        case GGML_T_F16:    return (size_t)k * 2u;
        case GGML_T_BF16:   return (size_t)k * 2u;
        case GGML_T_Q8_0:   return (size_t)(k >> 5) * 34u;
        case GGML_T_Q6_K:   return (size_t)(k >> 8) * 210u;
        case GGML_T_MXFP4:  return (size_t)(k >> 5) * 17u;
        case GGML_T_PTQ1_0: return (size_t)(k >> 7) * 28u;
        default:            return 0;
    }
}

static size_t lb2_fmt_row_bytes(int fmt, int k) {
    switch (fmt) {
        case LB2_FMT_PTQ1_0:   return (size_t)(k >> 7) * 28u;
        case LB2_FMT_PTQ2_0:   return (size_t)(k >> 7) * 34u;
        case LB2_FMT_MXFP4:    return (size_t)(k >> 5) * 17u;
        case LB2_FMT_PTQ2_A32: return (size_t)(k >> 7) * 40u;
        default:               return 0;
    }
}

static inline float dot_row_typed(const uint8_t *row, uint32_t type, const float *x, int k) {
    switch (type) {
        case GGML_T_F32:    return dot_f32((const float *)row, x, k);
        case GGML_T_BF16:   return dot_bf16_f32((const uint16_t *)row, x, k);
        case GGML_T_F16:    return dot_f16_f32((const uint16_t *)row, x, k);
        case GGML_T_Q8_0:   return dot_q8_0_f32(row, x, k);
        case GGML_T_Q6_K:   return dot_q6_k_f32(row, x, k);
        case GGML_T_MXFP4:  return dot_mxfp4_f32(row, x, k);
        case GGML_T_PTQ1_0: return dot_ptq1_0_f32(row, x, k);
        default:            return 0.0f;
    }
}

static void dequant_row_typed(const uint8_t *row, uint32_t type, float *out, int k) {
    switch (type) {
        case GGML_T_F32:    memcpy(out, row, (size_t)k * sizeof(float)); break;
        case GGML_T_BF16:   dequant_row_bf16((const uint16_t *)row, out, k); break;
        case GGML_T_F16:    dequant_row_f16((const uint16_t *)row, out, k); break;
        case GGML_T_Q8_0:   dequant_row_q8_0(row, out, k); break;
        case GGML_T_Q6_K:   dequant_row_q6_k(row, out, k); break;
        case GGML_T_MXFP4:  dequant_row_mxfp4(row, out, k); break;
        case GGML_T_PTQ1_0: dequant_row_ptq1_0(row, out, k); break;
        default:            memset(out, 0, (size_t)k * sizeof(float)); break;
    }
}

/* Linear projection Y[t, o] = sum_i W[o, i] * X[t, i] for T tokens.
 * W has GGML shape (ne0=K, ne1=M). Reads each weight row ONCE across all T tokens during prefill! */
static void nc_linear(const nc_tensor_t *W, const float *X, float *Y, int T) {
    const int K = (int)W->ne[0];
    const int M = (int)W->ne[1];
    const size_t rb = ggml_row_bytes(W->type, K);
    const uint8_t *base = W->data;
    const uint32_t wtype = W->type;

    if (T == 1) {
        if (M >= 64) {
            #pragma omp parallel for schedule(static)
            for (int o = 0; o < M; o++) {
                Y[o] = dot_row_typed(base + (size_t)o * rb, wtype, X, K);
            }
        } else {
            for (int o = 0; o < M; o++) {
                Y[o] = dot_row_typed(base + (size_t)o * rb, wtype, X, K);
            }
        }
        return;
    }

    /* Multi-token prefill: dequant each weight row ONCE into L1 stack buffer (K <= 12288 => <= 48 KiB) */
    #pragma omp parallel
    {
        float wrow_buf[12288];
        float *wrow = (K <= 12288) ? wrow_buf : (float *)malloc((size_t)K * sizeof(float));
        #pragma omp for schedule(static)
        for (int o = 0; o < M; o++) {
            const uint8_t *row = base + (size_t)o * rb;
            if (wtype == GGML_T_F32) {
                const float *wf = (const float *)row;
                for (int t = 0; t < T; t++) Y[(size_t)t * M + o] = dot_f32(wf, X + (size_t)t * K, K);
            } else {
                dequant_row_typed(row, wtype, wrow, K);
                for (int t = 0; t < T; t++) Y[(size_t)t * M + o] = dot_f32(wrow, X + (size_t)t * K, K);
            }
        }
        if (K > 12288) free(wrow);
    }
}

/* Resolve expert e's weight slab pointer, byte length, and format code. */
static int nc_expert_slice(const nc_tensor_t *W, int eid,
                           const uint8_t **out_base, size_t *out_bytes, int *out_h128) {
    if (W->type == GGML_T_LB2) {
        const lb2_v3_dir_t *dir = (const lb2_v3_dir_t *)W->data;
        const int M = (int)dir->n_out;
        const int K = (int)dir->n_in;
        const uint64_t *offs  = (const uint64_t *)(W->data + dir->off_offsets);
        const uint32_t *ranks = (const uint32_t *)(W->data + dir->off_ranks);
        const int is_mixed = (dir->flags & LB2_FLAG_MIXED_FMT) != 0;
        const int is_h128  = (dir->flags & LB2_FLAG_HADAMARD_128) != 0;
        int fmt = is_mixed ? (int)((ranks[eid] >> LB2_FMT_SHIFT) & 0xFu) : LB2_FMT_PTQ1_0;
        const uint8_t *ebase = NULL;
        if (is_mixed) {
            ebase = W->data + offs[eid];
        } else if (dir->flags & LB2_FLAG_HYBRID_SP) {
            const int32_t *dslots = (const int32_t *)(W->data + dir->off_dense_slots);
            int slot = dslots[eid];
            uint64_t pool = dir->off_ptq1_data ? dir->off_ptq1_data : dir->off_records;
            size_t esz = (size_t)M * lb2_fmt_row_bytes(LB2_FMT_PTQ1_0, K);
            ebase = W->data + pool + (size_t)slot * esz;
            fmt = LB2_FMT_PTQ1_0;
        } else {
            return -1;
        }
        *out_base  = ebase;
        *out_bytes = (size_t)M * lb2_fmt_row_bytes(fmt, K);
        *out_h128  = (is_h128 && fmt != LB2_FMT_MXFP4) ? 1 : 0;
        return fmt;
    }
    const int K = (int)W->ne[0];
    const int M = (int)W->ne[1];
    size_t esz = (size_t)M * ggml_row_bytes(W->type, K);
    *out_base  = W->data + (size_t)eid * esz;
    *out_bytes = esz;
    *out_h128  = 0;
    return (int)W->type;
}

static void nc_madvise_range(const void *ptr, size_t nbytes, int advice) {
    if (!ptr || nbytes == 0) return;
    uintptr_t a = (uintptr_t)ptr;
    uintptr_t pa = a & ~(uintptr_t)4095u;
    size_t len = (size_t)((a - pa) + nbytes);
    (void)posix_madvise((void *)pa, len, advice);
}

/* Single-thread routed expert matvec (used inside expert-parallel OpenMP loop). */
static int nc_expert_gemv_serial(const nc_tensor_t *W, int eid, const float *x, const float *x_rot, float *y) {
    const uint8_t *ebase = NULL;
    size_t ebytes = 0;
    int use_rot = 0;
    int fmt = nc_expert_slice(W, eid, &ebase, &ebytes, &use_rot);
    if (fmt < 0) return -1;

    if (W->type == GGML_T_LB2) {
        const lb2_v3_dir_t *dir = (const lb2_v3_dir_t *)W->data;
        const int M = (int)dir->n_out;
        const int K = (int)dir->n_in;
        const size_t rb = lb2_fmt_row_bytes(fmt, K);
        const float *xin = use_rot ? x_rot : x;
        for (int o = 0; o < M; o++) {
            const uint8_t *row = ebase + (size_t)o * rb;
            switch (fmt) {
                case LB2_FMT_PTQ1_0:   y[o] = dot_ptq1_0_f32(row, xin, K); break;
                case LB2_FMT_PTQ2_0:   y[o] = dot_ptq2_0_f32(row, xin, K); break;
                case LB2_FMT_MXFP4:    y[o] = dot_mxfp4_f32(row, xin, K);  break;
                case LB2_FMT_PTQ2_A32: y[o] = dot_ptq2_a32_f32(row, xin, K); break;
                default:               y[o] = 0.0f; break;
            }
        }
        return fmt;
    }

    const int K = (int)W->ne[0];
    const int M = (int)W->ne[1];
    const size_t rb = ggml_row_bytes(W->type, K);
    const uint32_t wtype = W->type;
    for (int o = 0; o < M; o++) {
        y[o] = dot_row_typed(ebase + (size_t)o * rb, wtype, x, K);
    }
    return fmt;
}

/* Routed expert matvec y = W_e @ x (row-parallel, used by awzeal_nc_expert_matvec test hook). */
static int nc_expert_gemv(const nc_tensor_t *W, int eid, const float *x, const float *x_rot, float *y) {
    const uint8_t *ebase = NULL;
    size_t ebytes = 0;
    int use_rot = 0;
    int fmt = nc_expert_slice(W, eid, &ebase, &ebytes, &use_rot);
    if (fmt < 0) return -1;

    if (W->type == GGML_T_LB2) {
        const lb2_v3_dir_t *dir = (const lb2_v3_dir_t *)W->data;
        const int M = (int)dir->n_out;
        const int K = (int)dir->n_in;
        const size_t rb = lb2_fmt_row_bytes(fmt, K);
        const float *xin = use_rot ? x_rot : x;
        #pragma omp parallel for schedule(static)
        for (int o = 0; o < M; o++) {
            const uint8_t *row = ebase + (size_t)o * rb;
            switch (fmt) {
                case LB2_FMT_PTQ1_0:   y[o] = dot_ptq1_0_f32(row, xin, K); break;
                case LB2_FMT_PTQ2_0:   y[o] = dot_ptq2_0_f32(row, xin, K); break;
                case LB2_FMT_MXFP4:    y[o] = dot_mxfp4_f32(row, xin, K);  break;
                case LB2_FMT_PTQ2_A32: y[o] = dot_ptq2_a32_f32(row, xin, K); break;
                default:               y[o] = 0.0f; break;
            }
        }
        return fmt;
    }

    const int K = (int)W->ne[0];
    const int M = (int)W->ne[1];
    const size_t rb = ggml_row_bytes(W->type, K);
    const uint32_t wtype = W->type;
    #pragma omp parallel for schedule(static)
    for (int o = 0; o < M; o++) {
        y[o] = dot_row_typed(ebase + (size_t)o * rb, wtype, x, K);
    }
    return fmt;
}

/* =========================== Norms & Hyper-Connections =========================== */

static void rms_norm(const float *x, const float *w, float *out, int n, float eps) {
    float ss = dot_f32(x, x, n);
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static void layer_norm(const float *x, const float *w, const float *b, float *out, int n, float eps) {
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += x[i];
    float mean = (float)(sum / (double)n);
    double var = 0.0;
    for (int i = 0; i < n; i++) {
        float d = x[i] - mean;
        var += (double)d * (double)d;
    }
    float inv = 1.0f / sqrtf((float)(var / (double)n) + eps);
    for (int i = 0; i < n; i++) {
        out[i] = (x[i] - mean) * inv * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
    }
}

/* build_gdn_l2_norm(x, eps=1e-6f): ggml_scale(ggml_rms_norm(x, eps/n), 1/sqrt(n)) == x / sqrt(sum(x^2) + eps) */
static void l2_norm_inplace(float *x, int n, float eps) {
    float ss = dot_f32(x, x, n);
    float inv = 1.0f / sqrtf(ss + eps);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

/* Hyper-connection read: sum_s w[s] * streams[t, i, s] -> RMSNorm(..., norm, eps) */
static void hc_read(const float *streams, const float *w, const float *norm,
                    float *out, int n_embd, int T, float eps) {
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    for (int t = 0; t < T; t++) {
        const float *S = streams + (size_t)t * (size_t)n_embd * 3u;
        float *o = out + (size_t)t * (size_t)n_embd;
        for (int i = 0; i < n_embd; i++) {
            o[i] = w0 * S[3 * i + 0] + w1 * S[3 * i + 1] + w2 * S[3 * i + 2];
        }
        rms_norm(o, norm, o, n_embd, eps);
    }
}

/* Hyper-connection write: S'[i, r] = sum_s mix[r*3 + s] * S[i, s] + w[r] * update[i] */
static void hc_write(float *streams, const float *mix, const float *w,
                     const float *update, int n_embd, int T) {
    const float m00 = mix[0], m01 = mix[1], m02 = mix[2];
    const float m10 = mix[3], m11 = mix[4], m12 = mix[5];
    const float m20 = mix[6], m21 = mix[7], m22 = mix[8];
    const float w0 = w[0], w1 = w[1], w2 = w[2];
    for (int t = 0; t < T; t++) {
        float *S = streams + (size_t)t * (size_t)n_embd * 3u;
        const float *u = update + (size_t)t * (size_t)n_embd;
        for (int i = 0; i < n_embd; i++) {
            float s0 = S[3 * i + 0], s1 = S[3 * i + 1], s2 = S[3 * i + 2];
            float ui = u[i];
            S[3 * i + 0] = m00 * s0 + m01 * s1 + m02 * s2 + w0 * ui;
            S[3 * i + 1] = m10 * s0 + m11 * s1 + m12 * s2 + w1 * ui;
            S[3 * i + 2] = m20 * s0 + m21 * s1 + m22 * s2 + w2 * ui;
        }
    }
}

/* =========================== GDP, MQA, MoE Layers =========================== */

static void run_gdp(awzeal_nc *m, const nc_layer_t *l, const float *x, float *out, int T) {
    const int h = m->ssm_h;             /* 24 */
    const int d = m->ssm_d;             /* 128 */
    const int v = m->ssm_v;             /* 64 */
    const int r = m->ssm_r;             /* 3 */
    const int hd = h * d;               /* 3072 */
    const int hdr = hd * r;             /* 9216 */
    const int hvr = h * v * r;          /* 4608 */
    const int ch = m->ssm_channels;     /* 16896 */
    const float q_scale = 1.0f / sqrtf((float)d); /* S_v = d = 128 in ggml_gated_delta_net */

    /* Projections: Q [T, 3072], K [T, 9216], V [T, 4608], gate [T, 1536], beta [T, 72], alpha [T, 24] */
    float *q_buf = m->sc_ffn_mid; /* reuse sc_ffn_mid temporarily: [T, 3072], [T, 9216], [T, 4608] */
    /* Actually sc_qkv has [T, 16896]; project Q, K, V into separate contiguous slices then interleave per token,
       or for T==1 write directly into sc_qkv offsets! */
    if (T == 1) {
        nc_linear(&l->wq, x, m->sc_qkv,            1);
        nc_linear(&l->wk, x, m->sc_qkv + hd,       1);
        nc_linear(&l->wv, x, m->sc_qkv + hd + hdr, 1);
    } else {
        float *tmp_q = (float *)malloc((size_t)T * (size_t)hd  * sizeof(float));
        float *tmp_k = (float *)malloc((size_t)T * (size_t)hdr * sizeof(float));
        float *tmp_v = (float *)malloc((size_t)T * (size_t)hvr * sizeof(float));
        nc_linear(&l->wq, x, tmp_q, T);
        nc_linear(&l->wk, x, tmp_k, T);
        nc_linear(&l->wv, x, tmp_v, T);
        for (int t = 0; t < T; t++) {
            float *dst = m->sc_qkv + (size_t)t * (size_t)ch;
            memcpy(dst,            tmp_q + (size_t)t * (size_t)hd,  (size_t)hd  * sizeof(float));
            memcpy(dst + hd,       tmp_k + (size_t)t * (size_t)hdr, (size_t)hdr * sizeof(float));
            memcpy(dst + hd + hdr, tmp_v + (size_t)t * (size_t)hvr, (size_t)hvr * sizeof(float));
        }
        free(tmp_q);
        free(tmp_k);
        free(tmp_v);
    }
    (void)q_buf;

    nc_linear(&l->wg,        x, m->sc_gate,  T);
    nc_linear(&l->ssm_beta,  x, m->sc_beta,  T);
    nc_linear(&l->ssm_alpha, x, m->sc_alpha, T);

    float *conv_st = m->gdp_conv_state + (size_t)l->gdp_idx * (size_t)ch * 3u;
    float *ssm_st  = m->gdp_ssm_state  + (size_t)l->gdp_idx * (size_t)h * (size_t)v * (size_t)d;
    const float *cw = l->ssm_conv1d;

    for (int t = 0; t < T; t++) {
        float *qkv = m->sc_qkv + (size_t)t * (size_t)ch;

        /* 1. Depthwise causal conv1d (k=4) + SiLU */
        #pragma omp parallel for schedule(static)
        for (int c = 0; c < ch; c++) {
            float *st = conv_st + (size_t)c * 3u;
            const float *wc = cw + (size_t)c * 4u;
            float in_c = qkv[c];
            float y = st[0] * wc[0] + st[1] * wc[1] + st[2] * wc[2] + in_c * wc[3];
            st[0] = st[1];
            st[1] = st[2];
            st[2] = in_c;
            qkv[c] = nc_silu(y);
        }

        const float *beta_raw  = m->sc_beta  + (size_t)t * (size_t)(h * r);
        const float *alpha_raw = m->sc_alpha + (size_t)t * (size_t)h;
        const float *gate_raw  = m->sc_gate  + (size_t)t * (size_t)(h * v);
        float *gdp_y = m->sc_gdp_out + (size_t)t * (size_t)(h * v);

        /* 2. Per-head 3-step Householder Gated Delta-Net + SiLU gate + per-head RMS norm */
        #pragma omp parallel for schedule(static)
        for (int ih = 0; ih < h; ih++) {
            /* Slice & L2-normalize q [d] and k[sr] [d] */
            float q_h[128];
            memcpy(q_h, qkv + ih * d, (size_t)d * sizeof(float));
            l2_norm_inplace(q_h, d, 1e-6f);

            float g0 = nc_softplus(alpha_raw[ih] + l->ssm_dt_b[ih]) * l->ssm_a[ih];
            if (m->ssm_decay_min < 0.0f) {
                if (g0 < m->ssm_decay_min) g0 = m->ssm_decay_min;
                if (g0 > 0.0f) g0 = 0.0f;
            }
            const float decay0 = expf(g0);

            float *M = ssm_st + (size_t)ih * (size_t)(v * d); /* M[j][0..d-1] for j=0..v-1 */

            /* Sub-step 0: decay applied */
            for (int idx = 0; idx < v * d; idx++) M[idx] *= decay0;

            for (int sr = 0; sr < r; sr++) {
                float k_h[128];
                const float *k_src = qkv + hd + (size_t)sr * (size_t)hd + (size_t)ih * (size_t)d;
                const float *v_src = qkv + hd * (1 + r) + (size_t)sr * (size_t)(h * v) + (size_t)ih * (size_t)v;
                memcpy(k_h, k_src, (size_t)d * sizeof(float));
                l2_norm_inplace(k_h, d, 1e-6f);

                const float beta_val = nc_sigmoid(beta_raw[sr * h + ih]);
                for (int j = 0; j < v; j++) {
                    float *Mj = M + j * d;
                    float pred = dot_f32(Mj, k_h, d);
                    float delta = (v_src[j] - pred) * beta_val;
                    mad_f32(Mj, k_h, delta, d);
                }
            }

            /* Read output on the last sub-step, apply SiLU gate, per-head RMS norm, and ssm_norm */
            float *oh = gdp_y + ih * v;
            const float *gh = gate_raw + ih * v;
            const float *nw = l->ssm_norm + ih * v;
            for (int j = 0; j < v; j++) {
                float val = dot_f32(M + j * d, q_h, d) * q_scale;
                oh[j] = val * nc_silu(gh[j]);
            }
            rms_norm(oh, nw, oh, v, m->f_norm_rms_eps);
        }
    }

    /* 3. Output projection W_o [T, 3072] */
    nc_linear(&l->wo, m->sc_gdp_out, out, T);
}

static void run_mqa(awzeal_nc *m, const nc_layer_t *l, const float *x, float *out, int T, int pos0) {
    const int n_head = m->n_head;      /* 16 */
    const int dh = m->d_head_k;        /* 256 */
    const int idh = m->idx_d_head;     /* 128 */
    const int inh = m->idx_n_head;     /* 4 */
    const int top_k = m->idx_top_k;    /* 2048 */
    const float kq_scale = 1.0f / sqrtf((float)dh);
    const float idx_scale = 1.0f / sqrtf((float)(idh * inh));

    nc_linear(&l->wq,    x, m->sc_mqa_q, T);
    nc_linear(&l->wk,    x, m->sc_mqa_k, T);
    nc_linear(&l->wv,    x, m->sc_mqa_v, T);
    nc_linear(&l->idx_k, x, m->sc_idx_k, T);

    float *kc  = m->mqa_k_cache + (size_t)l->mqa_idx * (size_t)m->n_ctx * (size_t)dh;
    float *vc  = m->mqa_v_cache + (size_t)l->mqa_idx * (size_t)m->n_ctx * (size_t)dh;
    float *ikc = m->mqa_idx_k   + (size_t)l->mqa_idx * (size_t)m->n_ctx * (size_t)idh;

    for (int t = 0; t < T; t++) {
        const int p = pos0 + t;
        memcpy(kc + (size_t)p * (size_t)dh, m->sc_mqa_k + (size_t)t * (size_t)dh, (size_t)dh * sizeof(float));
        memcpy(vc + (size_t)p * (size_t)dh, m->sc_mqa_v + (size_t)t * (size_t)dh, (size_t)dh * sizeof(float));
        layer_norm(m->sc_idx_k + (size_t)t * (size_t)idh,
                   l->idx_k_norm, l->idx_k_norm_b,
                   ikc + (size_t)p * (size_t)idh, idh, m->f_norm_eps);

        const int n_kv = p + 1;
        int n_sel = n_kv;
        int *sel = NULL;

        /* DSA lightning-indexer sparse mask (active only when n_kv > indexer_top_k) */
        if (n_kv > top_k) {
            float xq_norm[3072];
            float *xqn = (m->n_embd <= 3072) ? xq_norm : (float *)malloc((size_t)m->n_embd * sizeof(float));
            layer_norm(x + (size_t)t * (size_t)m->n_embd,
                       l->idx_q_norm, l->idx_q_norm_b, xqn, m->n_embd, m->f_norm_eps);
            nc_linear(&l->idx_q_b,  xqn, m->sc_idx_q, 1);
            nc_linear(&l->idx_proj, x + (size_t)t * (size_t)m->n_embd, m->sc_idx_w, 1);
            if (m->n_embd > 3072) free(xqn);
            for (int ih = 0; ih < inh; ih++) m->sc_idx_w[ih] *= idx_scale;

            #pragma omp parallel for schedule(static)
            for (int ik = 0; ik < n_kv; ik++) {
                const float *krow = ikc + (size_t)ik * (size_t)idh;
                float sc = 0.0f;
                for (int ih = 0; ih < inh; ih++) {
                    float qk = dot_f32(m->sc_idx_q + ih * idh, krow, idh);
                    if (qk > 0.0f) sc += qk * m->sc_idx_w[ih];
                }
                m->sc_idx_scores[ik] = sc;
                m->sc_idx_order[ik] = ik;
            }
            /* Partial selection of top_k positions */
            for (int i = 0; i < top_k; i++) {
                int best = i;
                float bs = m->sc_idx_scores[m->sc_idx_order[i]];
                for (int j = i + 1; j < n_kv; j++) {
                    float s = m->sc_idx_scores[m->sc_idx_order[j]];
                    if (s > bs) { bs = s; best = j; }
                }
                int tmp = m->sc_idx_order[i];
                m->sc_idx_order[i] = m->sc_idx_order[best];
                m->sc_idx_order[best] = tmp;
            }
            n_sel = top_k;
            sel = m->sc_idx_order;
        }

        const float *qt = m->sc_mqa_q + (size_t)t * (size_t)(n_head * dh);
        float *at = m->sc_mqa_out + (size_t)t * (size_t)(n_head * dh);

        #pragma omp parallel for schedule(static)
        for (int ih = 0; ih < n_head; ih++) {
            const float *qh = qt + ih * dh;
            float *ah = at + ih * dh;
            float local_scores[4096];
            float *scores = (n_sel <= 4096) ? local_scores : (float *)malloc((size_t)n_sel * sizeof(float));

            float smax = -1e30f;
            for (int s = 0; s < n_sel; s++) {
                int ik = sel ? sel[s] : s;
                float sc = dot_f32(qh, kc + (size_t)ik * (size_t)dh, dh) * kq_scale;
                scores[s] = sc;
                if (sc > smax) smax = sc;
            }
            float ssum = 0.0f;
            for (int s = 0; s < n_sel; s++) {
                float e = expf(scores[s] - smax);
                scores[s] = e;
                ssum += e;
            }
            float inv = 1.0f / ssum;
            memset(ah, 0, (size_t)dh * sizeof(float));
            for (int s = 0; s < n_sel; s++) {
                int ik = sel ? sel[s] : s;
                mad_f32(ah, vc + (size_t)ik * (size_t)dh, scores[s] * inv, dh);
            }
            if (n_sel > 4096) free(scores);
        }
    }

    nc_linear(&l->wo, m->sc_mqa_out, out, T);
}

static void run_dense_ffn(awzeal_nc *m, const nc_layer_t *l, const float *x, float *out, int T) {
    const int n_ff = l->n_ff;
    nc_linear(&l->ffn_up, x, m->sc_ffn_mid, T);
    const int total = T * n_ff;
    for (int i = 0; i < total; i++) m->sc_ffn_mid[i] = nc_relu_clamp_sqr(m->sc_ffn_mid[i]);
    nc_linear(&l->ffn_down, m->sc_ffn_mid, out, T);
}

static void run_moe(awzeal_nc *m, const nc_layer_t *l, const float *x, const float *routed, float *out, int T) {
    const int E = m->n_expert;
    const int K_used = m->n_expert_used;
    const int d_lat = m->d_latent;
    const int d_exp = l->n_ff_exp;

    /* 1. Shared expert on x */
    nc_linear(&l->ffn_up_shexp, x, m->sc_shared_mid, T);
    for (int i = 0; i < T * d_exp; i++) m->sc_shared_mid[i] = nc_relu_clamp_sqr(m->sc_shared_mid[i]);
    nc_linear(&l->ffn_down_shexp, m->sc_shared_mid, m->sc_shared_out, T);

    /* 2. Router + latent_down on routed (shortcut) */
    nc_linear(&l->ffn_gate_inp,    routed, m->sc_router, T);
    nc_linear(&l->ffn_latent_down, routed, m->sc_latent, T);

    const int up_h128 = (l->ffn_up_exps.type == GGML_T_LB2) &&
                        ((((const lb2_v3_dir_t *)l->ffn_up_exps.data)->flags & LB2_FLAG_HADAMARD_128) != 0);
    const int dn_h128 = (l->ffn_down_exps.type == GGML_T_LB2) &&
                        ((((const lb2_v3_dir_t *)l->ffn_down_exps.data)->flags & LB2_FLAG_HADAMARD_128) != 0);

    for (int t = 0; t < T; t++) {
        const float *logits = m->sc_router + (size_t)t * (size_t)E;
        const float *lat_in = m->sc_latent + (size_t)t * (size_t)d_lat;
        float *lat_out      = m->sc_latent_out + (size_t)t * (size_t)d_lat;

        /* Sigmoid probs + biased selection scores + top-K */
        float probs[512];
        int   topk_id[32];
        float topk_sel[32];
        for (int j = 0; j < K_used; j++) { topk_id[j] = -1; topk_sel[j] = -1e30f; }

        for (int e = 0; e < E; e++) {
            float p = nc_sigmoid(logits[e]);
            probs[e] = p;
            float sel = (m->router_bias_on_logits ? logits[e] : p) + l->exp_probs_b[e];
            if (sel > topk_sel[K_used - 1]) {
                int pos = K_used - 1;
                while (pos > 0 && sel > topk_sel[pos - 1]) {
                    topk_sel[pos] = topk_sel[pos - 1];
                    topk_id[pos]  = topk_id[pos - 1];
                    pos--;
                }
                topk_sel[pos] = sel;
                topk_id[pos]  = e;
            }
        }

        float topk_w[32];
        float wsum = 0.0f;
        for (int j = 0; j < K_used; j++) {
            topk_w[j] = probs[topk_id[j]];
            wsum += topk_w[j];
        }
        if (m->expert_weights_norm) {
            if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f; /* FP16 min normal, matches llama-graph.cpp */
            float inv = 1.0f / wsum;
            for (int j = 0; j < K_used; j++) topk_w[j] *= inv;
        }
        if (m->expert_weights_scale != 0.0f && m->expert_weights_scale != 1.0f) {
            for (int j = 0; j < K_used; j++) topk_w[j] *= m->expert_weights_scale;
        }

        if (up_h128) {
            memcpy(m->sc_latent_rot, lat_in, (size_t)d_lat * sizeof(float));
            fwht_128_inplace(m->sc_latent_rot, d_lat);
        }

        /* Issue async readahead for all K_used selected experts (up + down) at full NVMe queue depth */
        for (int j = 0; j < K_used; j++) {
            const uint8_t *eb = NULL;
            size_t esz = 0;
            int rot = 0;
            if (nc_expert_slice(&l->ffn_up_exps, topk_id[j], &eb, &esz, &rot) >= 0) {
                nc_madvise_range(eb, esz, POSIX_MADV_WILLNEED);
            }
            if (nc_expert_slice(&l->ffn_down_exps, topk_id[j], &eb, &esz, &rot) >= 0) {
                nc_madvise_range(eb, esz, POSIX_MADV_WILLNEED);
            }
        }

        /* Parallelize across the K_used active experts; deterministic reduction in j order afterwards */
        float exp_outs[32][768];
        float *exp_out_dyn = (d_lat <= 768 && K_used <= 32) ? NULL
                             : (float *)malloc((size_t)K_used * (size_t)d_lat * sizeof(float));

        #pragma omp parallel for schedule(dynamic, 1)
        for (int j = 0; j < K_used; j++) {
            int eid = topk_id[j];
            float mid_local[4096];
            float *mid = (d_exp <= 4096) ? mid_local : (float *)malloc((size_t)d_exp * sizeof(float));
            float *eo  = exp_out_dyn ? (exp_out_dyn + (size_t)j * (size_t)d_lat) : exp_outs[j];

            nc_expert_gemv_serial(&l->ffn_up_exps, eid, lat_in, m->sc_latent_rot, mid);
            for (int i = 0; i < d_exp; i++) mid[i] = nc_relu_clamp_sqr(mid[i]);

            int need_dn_rot = 0;
            if (dn_h128) {
                const uint8_t *eb = NULL;
                size_t esz = 0;
                nc_expert_slice(&l->ffn_down_exps, eid, &eb, &esz, &need_dn_rot);
            }
            if (need_dn_rot) fwht_128_inplace(mid, d_exp);

            nc_expert_gemv_serial(&l->ffn_down_exps, eid, mid, mid, eo);
            if (d_exp > 4096) free(mid);
        }

        memset(lat_out, 0, (size_t)d_lat * sizeof(float));
        for (int j = 0; j < K_used; j++) {
            const float *eo = exp_out_dyn ? (exp_out_dyn + (size_t)j * (size_t)d_lat) : exp_outs[j];
            mad_f32(lat_out, eo, topk_w[j], d_lat);
        }
        if (exp_out_dyn) free(exp_out_dyn);

        rms_norm(lat_out, l->ffn_routed_norm, lat_out, d_lat, m->f_norm_rms_eps);
    }

    /* 3. Latent up-projection + sum with shared expert */
    nc_linear(&l->ffn_latent_up, m->sc_latent_out, m->sc_routed_out, T);
    const int tot = T * m->n_embd;
    for (int i = 0; i < tot; i++) out[i] = m->sc_shared_out[i] + m->sc_routed_out[i];
}

/* =========================== Forward Pass =========================== */

int awzeal_nc_eval(awzeal_nc *m, const int32_t *ids, int n, float *logits) {
    if (!m || !ids || n <= 0) return -1;
    if (m->pos + n > m->n_ctx) return -2;
    for (int i = 0; i < n; i++) {
        if (ids[i] < 0 || ids[i] >= m->n_vocab) return -3;
    }

#ifdef _OPENMP
    if (m->n_threads > 0) omp_set_num_threads(m->n_threads);
#endif

    double t_all0 = now_ms();
    int off = 0;
    while (off < n) {
        int T = n - off;
        if (T > NC_PREFILL_BLK) T = NC_PREFILL_BLK;
        const int pos0 = m->pos;

        /* Embed tokens and broadcast to 3 hyper-connection streams */
        const size_t emb_rb = ggml_row_bytes(m->tok_embd.type, m->n_embd);
        for (int t = 0; t < T; t++) {
            float *xt = m->sc_cur + (size_t)t * (size_t)m->n_embd;
            dequant_row_typed(m->tok_embd.data + (size_t)ids[off + t] * emb_rb, m->tok_embd.type, xt, m->n_embd);
            float *S = m->sc_streams + (size_t)t * (size_t)m->n_embd * 3u;
            for (int i = 0; i < m->n_embd; i++) {
                float v = xt[i];
                S[3 * i + 0] = v;
                S[3 * i + 1] = v;
                S[3 * i + 2] = v;
            }
        }

        /* Trunk layers 0 .. n_layer - 1 (excludes trailing nextn_predict_layers!) */
        for (int il = 0; il < m->n_layer; il++) {
            const nc_layer_t *l = &m->layers[il];
            hc_read(m->sc_streams, l->hc_attn_read, l->attn_norm, m->sc_cur, m->n_embd, T, m->f_norm_rms_eps);
            if (l->is_moe) {
                hc_read(m->sc_streams, l->hc_moe_read, l->ffn_pre_exp_norm,
                        m->sc_shortcut, m->n_embd, T, m->f_norm_rms_eps);
            }

            double t0 = now_ms();
            if (l->is_recr) {
                run_gdp(m, l, m->sc_cur, m->sc_upd, T);
                m->prof[1] += now_ms() - t0;
            } else {
                run_mqa(m, l, m->sc_cur, m->sc_upd, T, pos0);
                m->prof[2] += now_ms() - t0;
            }
            hc_write(m->sc_streams, l->hc_attn_mix, l->hc_attn_write, m->sc_upd, m->n_embd, T);

            if (l->has_ffn) {
                hc_read(m->sc_streams, l->hc_ffn_read, l->ffn_norm, m->sc_cur, m->n_embd, T, m->f_norm_rms_eps);
                t0 = now_ms();
                if (l->is_moe) {
                    run_moe(m, l, m->sc_cur, m->sc_shortcut, m->sc_upd, T);
                    m->prof[3] += now_ms() - t0;
                } else {
                    run_dense_ffn(m, l, m->sc_cur, m->sc_upd, T);
                    m->prof[4] += now_ms() - t0;
                }
                hc_write(m->sc_streams, l->hc_ffn_mix, l->hc_ffn_write, m->sc_upd, m->n_embd, T);
            }
        }

        m->pos += T;
        off += T;

        /* Compute logits only for the final token of the final chunk */
        if (off == n && logits != NULL) {
            double t0 = now_ms();
            const float *last_S = m->sc_streams + (size_t)(T - 1) * (size_t)m->n_embd * 3u;
            hc_read(last_S, m->hc_head_read, m->output_norm, m->sc_cur, m->n_embd, 1, m->f_norm_rms_eps);
            nc_linear(&m->output_w, m->sc_cur, logits, 1);
            m->prof[5] += now_ms() - t0;
        }
    }

    m->prof[0] += now_ms() - t_all0;
    return 0;
}

/* =========================== Tokenizer & Chat Template =========================== */

static uint64_t fnv1a_bytes(const uint8_t *p, size_t n) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

static uint64_t fnv1a_pair(const uint8_t *a, size_t la, const uint8_t *b, size_t lb) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < la; i++) { h ^= a[i]; h *= 1099511628211ULL; }
    h ^= (uint8_t)' '; h *= 1099511628211ULL;
    for (size_t i = 0; i < lb; i++) { h ^= b[i]; h *= 1099511628211ULL; }
    return h ? h : 1ULL;
}

static int nc_utf8_encode(uint32_t cp, uint8_t *o) {
    if (cp < 0x80u) { o[0] = (uint8_t)cp; return 1; }
    if (cp < 0x800u) { o[0] = (uint8_t)(0xC0u | (cp >> 6)); o[1] = (uint8_t)(0x80u | (cp & 0x3Fu)); return 2; }
    if (cp < 0x10000u) {
        o[0] = (uint8_t)(0xE0u | (cp >> 12));
        o[1] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
        o[2] = (uint8_t)(0x80u | (cp & 0x3Fu));
        return 3;
    }
    o[0] = (uint8_t)(0xF0u | (cp >> 18));
    o[1] = (uint8_t)(0x80u | ((cp >> 12) & 0x3Fu));
    o[2] = (uint8_t)(0x80u | ((cp >> 6) & 0x3Fu));
    o[3] = (uint8_t)(0x80u | (cp & 0x3Fu));
    return 4;
}

static int nc_utf8_decode_one(const uint8_t *s, int n, uint32_t *cp_out) {
    uint8_t c = s[0];
    if (c < 0x80u) { *cp_out = c; return 1; }
    int len = ((c & 0xE0u) == 0xC0u) ? 2 : ((c & 0xF0u) == 0xE0u) ? 3 : ((c & 0xF8u) == 0xF0u) ? 4 : 1;
    if (len > n) { *cp_out = c; return 1; }
    uint32_t cp = (len == 2) ? (c & 0x1Fu) : (len == 3) ? (c & 0x0Fu) : (len == 4) ? (c & 0x07u) : c;
    for (int i = 1; i < len; i++) cp = (cp << 6) | (s[i] & 0x3Fu);
    *cp_out = cp;
    return len;
}

static void init_gpt2_byte_map(nc_vocab_t *v) {
    for (int i = 0; i < 512; i++) v->u2b[i] = -1;
    uint32_t next_cp = 256;
    for (int b = 0; b < 256; b++) {
        uint32_t cp;
        if ((b >= 33 && b <= 126) || (b >= 161 && b <= 172) || (b >= 174 && b <= 255)) {
            cp = (uint32_t)b;
        } else {
            cp = next_cp++;
        }
        v->b2u_len[b] = (uint8_t)nc_utf8_encode(cp, v->b2u[b]);
        if (cp < 512) v->u2b[cp] = (int16_t)b;
    }
}

static int vocab_find_bytes(const nc_vocab_t *v, const uint8_t *s, size_t len) {
    if (!v->vocab_ht) return -1;
    uint64_t h = fnv1a_bytes(s, len);
    uint32_t slot = (uint32_t)h & v->vocab_mask;
    for (;;) {
        uint32_t idx = v->vocab_ht[slot].idx;
        if (idx == 0) return -1;
        if (v->vocab_ht[slot].hash == h) {
            const nc_str_t *tok = &v->tokens[idx - 1];
            if (tok->len == len && memcmp(tok->ptr, s, len) == 0) return (int)(idx - 1);
        }
        slot = (slot + 1u) & v->vocab_mask;
    }
}

static int merge_find_rank(const nc_vocab_t *v, const uint8_t *a, size_t la, const uint8_t *b, size_t lb) {
    if (!v->merge_ht) return -1;
    uint64_t h = fnv1a_pair(a, la, b, lb);
    uint32_t slot = (uint32_t)h & v->merge_mask;
    for (;;) {
        uint32_t idx = v->merge_ht[slot].idx;
        if (idx == 0) return -1;
        if (v->merge_ht[slot].hash == h) {
            const nc_str_t *mg = &v->merges[idx - 1];
            if (mg->len == la + 1 + lb &&
                mg->ptr[la] == ' ' &&
                memcmp(mg->ptr, a, la) == 0 &&
                memcmp(mg->ptr + la + 1, b, lb) == 0) {
                return (int)(idx - 1);
            }
        }
        slot = (slot + 1u) & v->merge_mask;
    }
}

static const nc_vocab_t *g_sort_vocab = NULL;
static int cmp_special_len_desc(const void *pa, const void *pb) {
    int a = *(const int *)pa, b = *(const int *)pb;
    uint32_t la = g_sort_vocab->tokens[a].len;
    uint32_t lb = g_sort_vocab->tokens[b].len;
    if (la != lb) return (la > lb) ? -1 : 1;
    return a - b;
}

static int build_vocab_tables(nc_vocab_t *v) {
    init_gpt2_byte_map(v);

    uint32_t vcap = 1;
    while (vcap < (uint32_t)v->n_vocab * 2u) vcap <<= 1;
    v->vocab_ht = (nc_ht_entry_t *)calloc(vcap, sizeof(nc_ht_entry_t));
    if (!v->vocab_ht) return -1;
    v->vocab_mask = vcap - 1u;

    int n_spec = 0;
    for (int i = 0; i < v->n_vocab; i++) {
        uint64_t h = fnv1a_bytes((const uint8_t *)v->tokens[i].ptr, v->tokens[i].len);
        uint32_t slot = (uint32_t)h & v->vocab_mask;
        while (v->vocab_ht[slot].idx != 0) slot = (slot + 1u) & v->vocab_mask;
        v->vocab_ht[slot].hash = h;
        v->vocab_ht[slot].idx = (uint32_t)(i + 1);
        if (v->tok_type && v->tok_type[i] == 3 && v->tokens[i].len > 0) n_spec++;
    }

    if (v->n_merges > 0) {
        uint32_t mcap = 1;
        while (mcap < (uint32_t)v->n_merges * 2u) mcap <<= 1;
        v->merge_ht = (nc_ht_entry_t *)calloc(mcap, sizeof(nc_ht_entry_t));
        if (!v->merge_ht) return -1;
        v->merge_mask = mcap - 1u;
        for (int i = 0; i < v->n_merges; i++) {
            uint64_t h = fnv1a_bytes((const uint8_t *)v->merges[i].ptr, v->merges[i].len);
            uint32_t slot = (uint32_t)h & v->merge_mask;
            while (v->merge_ht[slot].idx != 0) slot = (slot + 1u) & v->merge_mask;
            v->merge_ht[slot].hash = h;
            v->merge_ht[slot].idx = (uint32_t)(i + 1);
        }
    }

    if (n_spec > 0) {
        v->special_ids = (int *)malloc((size_t)n_spec * sizeof(int));
        if (!v->special_ids) return -1;
        int k = 0;
        for (int i = 0; i < v->n_vocab; i++) {
            if (v->tok_type && v->tok_type[i] == 3 && v->tokens[i].len > 0) v->special_ids[k++] = i;
        }
        v->n_special = k;
        g_sort_vocab = v;
        qsort(v->special_ids, (size_t)k, sizeof(int), cmp_special_len_desc);
    }
    return 0;
}

int awzeal_nc_token_id(const awzeal_nc *m, const char *text) {
    if (!m || !text) return -1;
    return vocab_find_bytes(&m->vocab, (const uint8_t *)text, strlen(text));
}

int awzeal_nc_piece(const awzeal_nc *m, int32_t id, char *buf, int cap) {
    if (!m || id < 0 || id >= m->vocab.n_vocab || !buf || cap <= 0) return -1;
    const nc_str_t tok = m->vocab.tokens[id];
    if (m->vocab.tok_type && m->vocab.tok_type[id] == 3) {
        int n = (int)tok.len < cap - 1 ? (int)tok.len : cap - 1;
        memcpy(buf, tok.ptr, (size_t)n);
        buf[n] = '\0';
        return n;
    }
    int out = 0;
    int i = 0;
    const uint8_t *p = (const uint8_t *)tok.ptr;
    const int n = (int)tok.len;
    while (i < n && out < cap - 1) {
        uint32_t cp = 0;
        int len = nc_utf8_decode_one(p + i, n - i, &cp);
        if (cp < 512 && m->vocab.u2b[cp] >= 0) {
            buf[out++] = (char)(uint8_t)m->vocab.u2b[cp];
        } else {
            for (int j = 0; j < len && out < cap - 1; j++) buf[out++] = (char)p[i + j];
        }
        i += len;
    }
    buf[out] = '\0';
    return out;
}

static int bpe_encode_word(const nc_vocab_t *v, const uint32_t *cps, int a, int b, int32_t *out, int k, int cap) {
    int max_w = (b - a) * 8 + 16;
    uint8_t *wbuf = (uint8_t *)malloc((size_t)max_w);
    int *sym_off = (int *)malloc((size_t)max_w * sizeof(int));
    int *sym_len = (int *)malloc((size_t)max_w * sizeof(int));
    if (!wbuf || !sym_off || !sym_len) { free(wbuf); free(sym_off); free(sym_len); return k; }

    int wl = 0;
    for (int i = a; i < b; i++) {
        uint8_t tmp[4];
        int nb = nc_utf8_encode(cps[i], tmp);
        for (int j = 0; j < nb; j++) {
            uint8_t by = tmp[j];
            for (int z = 0; z < v->b2u_len[by]; z++) wbuf[wl++] = v->b2u[by][z];
        }
    }

    int ns = 0;
    for (int i = 0; i < wl; ) {
        uint8_t c = wbuf[i];
        int len = (c < 0x80u) ? 1 : ((c & 0xE0u) == 0xC0u) ? 2 : ((c & 0xF0u) == 0xE0u) ? 3 : 4;
        if (i + len > wl) len = wl - i;
        sym_off[ns] = i;
        sym_len[ns] = len;
        ns++;
        i += len;
    }

    for (;;) {
        int best = -1, best_rank = -1;
        for (int i = 0; i + 1 < ns; i++) {
            int r = merge_find_rank(v, wbuf + sym_off[i], (size_t)sym_len[i],
                                    wbuf + sym_off[i + 1], (size_t)sym_len[i + 1]);
            if (r >= 0 && (best < 0 || r < best_rank)) { best = i; best_rank = r; }
        }
        if (best < 0) break;
        sym_len[best] += sym_len[best + 1];
        for (int i = best + 1; i + 1 < ns; i++) {
            sym_off[i] = sym_off[i + 1];
            sym_len[i] = sym_len[i + 1];
        }
        ns--;
    }

    for (int i = 0; i < ns && k < cap; i++) {
        int id = vocab_find_bytes(v, wbuf + sym_off[i], (size_t)sym_len[i]);
        if (id >= 0) {
            out[k++] = (int32_t)id;
        } else {
            for (int j = 0; j < sym_len[i] && k < cap; j++) {
                int bid = vocab_find_bytes(v, wbuf + sym_off[i] + j, 1);
                if (bid >= 0) out[k++] = (int32_t)bid;
            }
        }
    }

    free(wbuf);
    free(sym_off);
    free(sym_len);
    return k;
}

static uint32_t nc_cpt_flags(uint32_t c) {
    /* uz_flags bits: 1=Number, 2=Letter, 4=Mark, 8=Whitespace, 16=Any */
    if (c >= 0x110000u) return 0u;
    int lo = 0, hi = UZ_N - 1;
    while (lo < hi) {
        int mid = (lo + hi + 1) >> 1;
        if (uz_start[mid] <= c) lo = mid;
        else hi = mid - 1;
    }
    return uz_flags[lo];
}

#define UFC_NUMBER     1u
#define UFC_LETTER     2u
#define UFC_MARK       4u
#define UFC_WHITESPACE 8u

static inline int is_lm(uint32_t f) { return (f & (UFC_LETTER | UFC_MARK)) != 0; }
static inline int is_not_az(uint32_t cp, uint32_t f) { return is_lm(f) && !(cp >= 'a' && cp <= 'z'); }
static inline int is_not_AZ(uint32_t cp, uint32_t f) { return is_lm(f) && !(cp >= 'A' && cp <= 'Z'); }
static inline int is_ws_cp(uint32_t cp, uint32_t f) { return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' || cp == '\v' || cp == '\f' || ((f & UFC_WHITESPACE) != 0); }

/* Exact tekken-num3 pre-tokenizer matching llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN_NUM3 */
static int tokenize_plain_tekken_num3(const nc_vocab_t *v, const uint8_t *text, int len,
                                      int32_t *out, int k, int cap) {
    if (len <= 0) return k;
    uint32_t *cps = (uint32_t *)malloc((size_t)(len + 1) * sizeof(uint32_t));
    uint32_t *flg = (uint32_t *)malloc((size_t)(len + 1) * sizeof(uint32_t));
    if (!cps || !flg) { free(cps); free(flg); return k; }

    int n = 0;
    for (int i = 0; i < len; ) {
        uint32_t cp = 0;
        int l = nc_utf8_decode_one(text + i, len - i, &cp);
        cps[n] = cp;
        flg[n] = nc_cpt_flags(cp);
        n++;
        i += l;
    }

    int pos = 0;
    while (pos < n && k < cap) {
        uint32_t c0 = cps[pos];
        uint32_t f0 = flg[pos];

        /* Branch 1 & 2: [^\r\n\p{L}\p{N}]? (non-a-z LM)* (non-A-Z LM)+ | ... (non-a-z LM)+ (non-A-Z LM)* */
        int can_prefix = (c0 != '\r' && c0 != '\n' && !(f0 & (UFC_LETTER | UFC_NUMBER)));
        int letter_start = -1;
        if (is_lm(f0)) {
            letter_start = pos;
        } else if (can_prefix && pos + 1 < n && is_lm(flg[pos + 1])) {
            letter_start = pos + 1;
        }
        if (letter_start >= 0) {
            int p = letter_start;
            int n_up = 0, n_lo = 0;
            while (p < n && is_not_az(cps[p], flg[p])) { p++; n_up++; }
            while (p < n && is_not_AZ(cps[p], flg[p])) { p++; n_lo++; }
            if (n_up > 0 || n_lo > 0) {
                k = bpe_encode_word(v, cps, pos, p, out, k, cap);
                pos = p;
                continue;
            }
        }

        /* Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2} (right-aligned groups of 3) */
        if (f0 & UFC_NUMBER) {
            int p = pos;
            while (p < n && (flg[p] & UFC_NUMBER)) p++;
            int total = p - pos;
            int rem = total % 3;
            int cur = pos;
            if (rem > 0) {
                k = bpe_encode_word(v, cps, cur, cur + rem, out, k, cap);
                cur += rem;
            }
            while (cur < p && k < cap) {
                k = bpe_encode_word(v, cps, cur, cur + 3, out, k, cap);
                cur += 3;
            }
            pos = p;
            continue;
        }

        /* Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
        int p5 = pos;
        if (c0 == ' ' && p5 + 1 < n) p5++;
        if (p5 < n && !is_ws_cp(cps[p5], flg[p5]) && !(flg[p5] & (UFC_LETTER | UFC_NUMBER))) {
            int p = p5;
            while (p < n && !is_ws_cp(cps[p], flg[p]) && !(flg[p] & (UFC_LETTER | UFC_NUMBER))) p++;
            while (p < n && (cps[p] == '\r' || cps[p] == '\n' || cps[p] == '/')) p++;
            k = bpe_encode_word(v, cps, pos, p, out, k, cap);
            pos = p;
            continue;
        }

        /* Branch 6: \s*[\r\n]+ */
        if (is_ws_cp(c0, f0)) {
            int p = pos;
            int last_nl = -1;
            while (p < n && is_ws_cp(cps[p], flg[p])) {
                if (cps[p] == '\r' || cps[p] == '\n') last_nl = p;
                p++;
            }
            if (last_nl >= pos) {
                k = bpe_encode_word(v, cps, pos, last_nl + 1, out, k, cap);
                pos = last_nl + 1;
                continue;
            }
            /* Branch 7: \s+(?!\S) */
            if (p < n && p - pos > 1) {
                k = bpe_encode_word(v, cps, pos, p - 1, out, k, cap);
                pos = p - 1;
                continue;
            }
            /* Branch 8: \s+ */
            k = bpe_encode_word(v, cps, pos, p, out, k, cap);
            pos = p;
            continue;
        }

        /* Fallback single codepoint */
        k = bpe_encode_word(v, cps, pos, pos + 1, out, k, cap);
        pos++;
    }

    free(cps);
    free(flg);
    return k;
}

int awzeal_nc_tokenize(const awzeal_nc *m, const char *text, int text_len,
                       int add_bos, int parse_special, int32_t *out, int cap) {
    if (!m || !text || !out || cap <= 0) return -1;
    if (text_len < 0) text_len = (int)strlen(text);
    int k = 0;
    if (add_bos && m->vocab.bos_id >= 0 && k < cap) {
        out[k++] = (int32_t)m->vocab.bos_id;
    }
    if (!parse_special || m->vocab.n_special == 0) {
        return tokenize_plain_tekken_num3(&m->vocab, (const uint8_t *)text, text_len, out, k, cap);
    }

    int seg_start = 0;
    int i = 0;
    while (i < text_len && k < cap) {
        int matched = -1;
        uint32_t mlen = 0;
        /* Only check special tokens when current byte can start one ('<' or '[') */
        if (text[i] == '[' || text[i] == '<') {
            for (int s = 0; s < m->vocab.n_special; s++) {
                int sid = m->vocab.special_ids[s];
                nc_str_t st = m->vocab.tokens[sid];
                if ((int)st.len <= text_len - i && memcmp(text + i, st.ptr, st.len) == 0) {
                    matched = sid;
                    mlen = st.len;
                    break;
                }
            }
        }
        if (matched >= 0) {
            if (i > seg_start) {
                k = tokenize_plain_tekken_num3(&m->vocab, (const uint8_t *)(text + seg_start), i - seg_start, out, k, cap);
            }
            if (k < cap) out[k++] = (int32_t)matched;
            i += (int)mlen;
            seg_start = i;
        } else {
            i++;
        }
    }
    if (seg_start < text_len && k < cap) {
        k = tokenize_plain_tekken_num3(&m->vocab, (const uint8_t *)(text + seg_start), text_len - seg_start, out, k, cap);
    }
    return k;
}

int awzeal_nc_format_chat(const awzeal_nc *m, const char *system_prompt,
                          const char *user_prompt, const char *reasoning_effort,
                          int32_t *out, int cap) {
    if (!m || !user_prompt || !out || cap <= 0) return -1;
    const char *eff = (reasoning_effort && reasoning_effort[0]) ? reasoning_effort : "low";
    if (strcmp(eff, "low") != 0 && strcmp(eff, "high") != 0 && strcmp(eff, "max") != 0) return -2;

    size_t sys_len = system_prompt ? strlen(system_prompt) : 0;
    size_t usr_len = strlen(user_prompt);
    size_t buf_cap = sys_len + usr_len + 256;
    char *buf = (char *)malloc(buf_cap);
    if (!buf) return -3;

    size_t n = 0;
    if (sys_len > 0) {
        n += (size_t)snprintf(buf + n, buf_cap - n, "[SYSTEM_PROMPT]%s[/SYSTEM_PROMPT]", system_prompt);
    }
    n += (size_t)snprintf(buf + n, buf_cap - n,
                          "[MODEL_SETTINGS]{\"reasoning_effort\": \"%s\"}[/MODEL_SETTINGS][INST]%s[/INST]",
                          eff, user_prompt);
    int ntok = awzeal_nc_tokenize(m, buf, (int)n, 1, 1, out, cap);
    free(buf);
    return ntok;
}

/* =========================== GGUF Reader & Loader =========================== */

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    int            err;
} gguf_rd_t;

static int rd_bytes(gguf_rd_t *r, void *dst, size_t n) {
    if ((size_t)(r->end - r->p) < n) { r->err = 1; return -1; }
    if (dst) memcpy(dst, r->p, n);
    r->p += n;
    return 0;
}

static uint32_t rd_u32(gguf_rd_t *r) { uint32_t v = 0; rd_bytes(r, &v, 4); return v; }
static int32_t  rd_i32(gguf_rd_t *r) { int32_t  v = 0; rd_bytes(r, &v, 4); return v; }
static uint64_t rd_u64(gguf_rd_t *r) { uint64_t v = 0; rd_bytes(r, &v, 8); return v; }
static float    rd_f32(gguf_rd_t *r) { float    v = 0; rd_bytes(r, &v, 4); return v; }
static uint8_t  rd_u8(gguf_rd_t *r)  { uint8_t  v = 0; rd_bytes(r, &v, 1); return v; }

static nc_str_t rd_str(gguf_rd_t *r) {
    nc_str_t s = { NULL, 0 };
    uint64_t n = rd_u64(r);
    if (r->err || (uint64_t)(r->end - r->p) < n) { r->err = 1; return s; }
    s.ptr = (const char *)r->p;
    s.len = (uint32_t)n;
    r->p += n;
    return s;
}

static int str_eq(nc_str_t s, const char *lit) {
    size_t n = strlen(lit);
    return s.len == n && memcmp(s.ptr, lit, n) == 0;
}

static void skip_val(gguf_rd_t *r, uint32_t t) {
    switch (t) {
        case GGUF_T_UINT8: case GGUF_T_INT8: case GGUF_T_BOOL: rd_bytes(r, NULL, 1); break;
        case GGUF_T_UINT16: case GGUF_T_INT16: rd_bytes(r, NULL, 2); break;
        case GGUF_T_UINT32: case GGUF_T_INT32: case GGUF_T_FLOAT32: rd_bytes(r, NULL, 4); break;
        case GGUF_T_UINT64: case GGUF_T_INT64: case GGUF_T_FLOAT64: rd_bytes(r, NULL, 8); break;
        case GGUF_T_STRING: (void)rd_str(r); break;
        case GGUF_T_ARRAY: {
            uint32_t et = rd_u32(r);
            uint64_t n  = rd_u64(r);
            for (uint64_t i = 0; i < n && !r->err; i++) skip_val(r, et);
            break;
        }
        default: r->err = 1; break;
    }
}

static int64_t rd_int_val(gguf_rd_t *r, uint32_t t) {
    switch (t) {
        case GGUF_T_UINT8:  return rd_u8(r);
        case GGUF_T_UINT32: return (int64_t)rd_u32(r);
        case GGUF_T_INT32:  return (int64_t)rd_i32(r);
        case GGUF_T_UINT64: return (int64_t)rd_u64(r);
        case GGUF_T_INT64:  return (int64_t)rd_u64(r);
        default: skip_val(r, t); return 0;
    }
}

static void rd_int_arr(gguf_rd_t *r, uint32_t t, int *dst, int cap) {
    if (t == GGUF_T_ARRAY) {
        uint32_t et = rd_u32(r);
        uint64_t n = rd_u64(r);
        for (uint64_t i = 0; i < n && !r->err; i++) {
            int64_t v = rd_int_val(r, et);
            if ((int)i < cap) dst[i] = (int)v;
        }
    } else {
        int64_t v = rd_int_val(r, t);
        for (int i = 0; i < cap; i++) dst[i] = (int)v;
    }
}

typedef struct {
    nc_str_t    name;
    nc_tensor_t t;
    uint64_t    rel_off;
} raw_tensor_t;

static int assign_layer_tensor(nc_layer_t *l, const char *sub, const nc_tensor_t *t) {
    if (strcmp(sub, "hc_attn_read.weight") == 0)     { l->hc_attn_read = (const float *)t->data; return 1; }
    if (strcmp(sub, "hc_attn_write.weight") == 0)    { l->hc_attn_write = (const float *)t->data; return 1; }
    if (strcmp(sub, "hc_attn_mix.weight") == 0)      { l->hc_attn_mix = (const float *)t->data; return 1; }
    if (strcmp(sub, "attn_norm.weight") == 0)        { l->attn_norm = (const float *)t->data; return 1; }
    if (strcmp(sub, "hc_ffn_read.weight") == 0)      { l->hc_ffn_read = (const float *)t->data; return 1; }
    if (strcmp(sub, "hc_ffn_write.weight") == 0)     { l->hc_ffn_write = (const float *)t->data; return 1; }
    if (strcmp(sub, "hc_ffn_mix.weight") == 0)       { l->hc_ffn_mix = (const float *)t->data; return 1; }
    if (strcmp(sub, "ffn_norm.weight") == 0)         { l->ffn_norm = (const float *)t->data; return 1; }
    if (strcmp(sub, "hc_moe_read.weight") == 0)      { l->hc_moe_read = (const float *)t->data; return 1; }
    if (strcmp(sub, "ffn_pre_exp_norm.weight") == 0) { l->ffn_pre_exp_norm = (const float *)t->data; return 1; }

    if (strcmp(sub, "attn_q.weight") == 0)           { l->wq = *t; return 1; }
    if (strcmp(sub, "attn_k.weight") == 0)           { l->wk = *t; return 1; }
    if (strcmp(sub, "attn_v.weight") == 0)           { l->wv = *t; return 1; }
    if (strcmp(sub, "attn_output.weight") == 0)      { l->wo = *t; return 1; }
    if (strcmp(sub, "attn_gate.weight") == 0)        { l->wg = *t; return 1; }

    if (strcmp(sub, "ssm_alpha.weight") == 0)        { l->ssm_alpha = *t; return 1; }
    if (strcmp(sub, "ssm_beta.weight") == 0)         { l->ssm_beta = *t; return 1; }
    if (strcmp(sub, "ssm_a.weight") == 0)            { l->ssm_a = (const float *)t->data; return 1; }
    if (strcmp(sub, "ssm_dt.bias") == 0)             { l->ssm_dt_b = (const float *)t->data; return 1; }
    if (strcmp(sub, "ssm_norm.weight") == 0)         { l->ssm_norm = (const float *)t->data; return 1; }
    if (strcmp(sub, "ssm_conv1d.weight") == 0)       { l->ssm_conv1d = (const float *)t->data; return 1; }

    if (strcmp(sub, "indexer.attn_q_b.weight") == 0) { l->idx_q_b = *t; return 1; }
    if (strcmp(sub, "indexer.attn_k.weight") == 0)   { l->idx_k = *t; return 1; }
    if (strcmp(sub, "indexer.proj.weight") == 0)     { l->idx_proj = *t; return 1; }
    if (strcmp(sub, "indexer.q_norm.weight") == 0)   { l->idx_q_norm = (const float *)t->data; return 1; }
    if (strcmp(sub, "indexer.q_norm.bias") == 0)     { l->idx_q_norm_b = (const float *)t->data; return 1; }
    if (strcmp(sub, "indexer.k_norm.weight") == 0)   { l->idx_k_norm = (const float *)t->data; return 1; }
    if (strcmp(sub, "indexer.k_norm.bias") == 0)     { l->idx_k_norm_b = (const float *)t->data; return 1; }

    if (strcmp(sub, "ffn_up.weight") == 0)           { l->ffn_up = *t; return 1; }
    if (strcmp(sub, "ffn_down.weight") == 0)         { l->ffn_down = *t; return 1; }

    if (strcmp(sub, "ffn_gate_inp.weight") == 0)     { l->ffn_gate_inp = *t; return 1; }
    if (strcmp(sub, "exp_probs_b.bias") == 0)        { l->exp_probs_b = (const float *)t->data; return 1; }
    if (strcmp(sub, "ffn_latent_down.weight") == 0)  { l->ffn_latent_down = *t; return 1; }
    if (strcmp(sub, "ffn_latent_up.weight") == 0)    { l->ffn_latent_up = *t; return 1; }
    if (strcmp(sub, "ffn_routed_norm.weight") == 0)  { l->ffn_routed_norm = (const float *)t->data; return 1; }
    if (strcmp(sub, "ffn_up_exps.weight") == 0)      { l->ffn_up_exps = *t; return 1; }
    if (strcmp(sub, "ffn_down_exps.weight") == 0)    { l->ffn_down_exps = *t; return 1; }
    if (strcmp(sub, "ffn_up_shexp.weight") == 0)     { l->ffn_up_shexp = *t; return 1; }
    if (strcmp(sub, "ffn_down_shexp.weight") == 0)   { l->ffn_down_shexp = *t; return 1; }
    return 0;
}

static int inspect_lb2_tensor(const nc_tensor_t *t, int expected_e,
                              int64_t *c_ptq1, int64_t *c_ptq2, int64_t *c_mxfp4, int64_t *c_a32, int *has_h128) {
    if (t->type != GGML_T_LB2 || t->ne[0] < sizeof(lb2_v3_dir_t)) return -1;
    const lb2_v3_dir_t *dir = (const lb2_v3_dir_t *)t->data;
    if (dir->magic != LB2_MAGIC || dir->version != LB2_VER_V3) return -2;
    if ((int)dir->n_experts != expected_e) return -3;
    if (dir->total_bytes > t->ne[0]) return -4;
    const uint32_t *ranks = (const uint32_t *)(t->data + dir->off_ranks);
    const int is_mixed = (dir->flags & LB2_FLAG_MIXED_FMT) != 0;
    if (has_h128) *has_h128 = ((dir->flags & LB2_FLAG_HADAMARD_128) != 0) ? 1 : 0;
    for (int e = 0; e < expected_e; e++) {
        int fmt = is_mixed ? (int)((ranks[e] >> LB2_FMT_SHIFT) & 0xFu) : LB2_FMT_PTQ1_0;
        if (fmt == LB2_FMT_PTQ1_0) (*c_ptq1)++;
        else if (fmt == LB2_FMT_PTQ2_0) (*c_ptq2)++;
        else if (fmt == LB2_FMT_MXFP4) (*c_mxfp4)++;
        else if (fmt == LB2_FMT_PTQ2_A32) (*c_a32)++;
        else return -5;
    }
    return 0;
}

awzeal_nc *awzeal_nc_load(const char *path, int n_ctx, int n_threads, char *err, int errlen) {
    init_ptq1_lut();
    if (!path) { set_err(err, errlen, "null model path"); return NULL; }
    if (n_ctx <= 0) n_ctx = 4096;

    int fd = open(path, O_RDONLY);
    if (fd < 0) { set_err(err, errlen, "open(%s): %s", path, strerror(errno)); return NULL; }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 64) {
        set_err(err, errlen, "fstat(%s) failed", path);
        close(fd);
        return NULL;
    }
    uint64_t fsz = (uint64_t)st.st_size;
    void *map = mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (map == MAP_FAILED) {
        set_err(err, errlen, "mmap(%s): %s", path, strerror(errno));
        close(fd);
        return NULL;
    }

    awzeal_nc *m = (awzeal_nc *)calloc(1, sizeof(awzeal_nc));
    if (!m) { munmap(map, fsz); close(fd); set_err(err, errlen, "oom"); return NULL; }
    m->fd = fd;
    m->map = (const uint8_t *)map;
    m->file_size = fsz;
    m->n_ctx = n_ctx;
    m->n_threads = n_threads;
#ifdef _OPENMP
    if (m->n_threads <= 0) m->n_threads = omp_get_max_threads();
#else
    if (m->n_threads <= 0) m->n_threads = 1;
#endif
    m->ssm_r = 3;
    m->vocab.bos_id = 1;
    m->vocab.eos_id = 2;
    m->vocab.add_bos = 1;

    gguf_rd_t r = { m->map, m->map + fsz, 0 };
    uint32_t magic = rd_u32(&r);
    uint32_t ver   = rd_u32(&r);
    uint64_t n_tensors = rd_u64(&r);
    uint64_t n_kv      = rd_u64(&r);
    if (r.err || magic != GGUF_MAGIC_U32 || ver < 2 || ver > 3) {
        set_err(err, errlen, "not a GGUF v2/v3 file (magic=0x%08x ver=%u)", magic, ver);
        awzeal_nc_free(m);
        return NULL;
    }

    int arch_ok = 0;
    uint64_t alignment = 32;
    int head_kv_arr[NC_MAX_LAYERS] = {0};
    int ff_arr[NC_MAX_LAYERS]      = {0};
    int ff_exp_arr[NC_MAX_LAYERS]  = {0};

    for (uint64_t i = 0; i < n_kv && !r.err; i++) {
        nc_str_t k = rd_str(&r);
        uint32_t t = rd_u32(&r);

        if (str_eq(k, "general.architecture")) {
            nc_str_t v = rd_str(&r);
            arch_ok = str_eq(v, "nemochonk");
        } else if (str_eq(k, "general.alignment")) {
            alignment = (uint64_t)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.block_count")) {
            m->n_layer_all = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.nextn_predict_layers")) {
            m->n_layer_nextn = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.embedding_length")) {
            m->n_embd = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.vocab_size")) {
            m->n_vocab = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.attention.head_count")) {
            m->n_head = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.attention.head_count_kv")) {
            rd_int_arr(&r, t, head_kv_arr, NC_MAX_LAYERS);
        } else if (str_eq(k, "nemochonk.feed_forward_length")) {
            rd_int_arr(&r, t, ff_arr, NC_MAX_LAYERS);
        } else if (str_eq(k, "nemochonk.expert_feed_forward_length")) {
            rd_int_arr(&r, t, ff_exp_arr, NC_MAX_LAYERS);
        } else if (str_eq(k, "nemochonk.attention.key_length")) {
            m->d_head_k = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.attention.value_length")) {
            m->d_head_v = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.attention.layer_norm_rms_epsilon")) {
            m->f_norm_rms_eps = rd_f32(&r);
        } else if (str_eq(k, "nemochonk.attention.layer_norm_epsilon")) {
            m->f_norm_eps = rd_f32(&r);
        } else if (str_eq(k, "nemochonk.attention.indexer.head_count")) {
            m->idx_n_head = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.attention.indexer.key_length")) {
            m->idx_d_head = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.attention.indexer.top_k")) {
            m->idx_top_k = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.ssm.conv_kernel")) {
            m->ssm_d_conv = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.ssm.group_count")) {
            m->ssm_h = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.ssm.state_size")) {
            m->ssm_d = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.ssm.inner_size")) {
            m->ssm_d_inner = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.ssm.decay_min")) {
            m->ssm_decay_min = rd_f32(&r);
        } else if (str_eq(k, "nemochonk.hyper_connection.count")) {
            m->n_stream = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.expert_count")) {
            m->n_expert = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.expert_used_count")) {
            m->n_expert_used = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.moe_latent_size")) {
            m->d_latent = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.expert_weights_scale")) {
            m->expert_weights_scale = rd_f32(&r);
        } else if (str_eq(k, "nemochonk.expert_weights_norm")) {
            m->expert_weights_norm = (t == GGUF_T_BOOL) ? (int)rd_u8(&r) : (int)rd_int_val(&r, t);
        } else if (str_eq(k, "nemochonk.router_bias_space")) {
            nc_str_t v = rd_str(&r);
            m->router_bias_on_logits = str_eq(v, "logit");
        } else if (str_eq(k, "tokenizer.ggml.bos_token_id")) {
            m->vocab.bos_id = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "tokenizer.ggml.eos_token_id")) {
            m->vocab.eos_id = (int)rd_int_val(&r, t);
        } else if (str_eq(k, "tokenizer.ggml.add_bos_token")) {
            m->vocab.add_bos = (int)rd_u8(&r);
        } else if (str_eq(k, "tokenizer.ggml.tokens") && t == GGUF_T_ARRAY) {
            uint32_t et = rd_u32(&r);
            uint64_t n = rd_u64(&r);
            if (et == GGUF_T_STRING && n > 0 && n <= 1048576) {
                m->vocab.n_vocab = (int)n;
                m->vocab.tokens = (nc_str_t *)malloc(n * sizeof(nc_str_t));
                for (uint64_t j = 0; j < n && !r.err; j++) m->vocab.tokens[j] = rd_str(&r);
            } else {
                for (uint64_t j = 0; j < n && !r.err; j++) skip_val(&r, et);
            }
        } else if (str_eq(k, "tokenizer.ggml.token_type") && t == GGUF_T_ARRAY) {
            uint32_t et = rd_u32(&r);
            uint64_t n = rd_u64(&r);
            if (n > 0 && n <= 1048576) {
                m->vocab.tok_type = (uint8_t *)malloc(n);
                for (uint64_t j = 0; j < n && !r.err; j++) m->vocab.tok_type[j] = (uint8_t)rd_int_val(&r, et);
            } else {
                for (uint64_t j = 0; j < n && !r.err; j++) skip_val(&r, et);
            }
        } else if (str_eq(k, "tokenizer.ggml.merges") && t == GGUF_T_ARRAY) {
            uint32_t et = rd_u32(&r);
            uint64_t n = rd_u64(&r);
            if (et == GGUF_T_STRING && n > 0 && n <= 4194304) {
                m->vocab.n_merges = (int)n;
                m->vocab.merges = (nc_str_t *)malloc(n * sizeof(nc_str_t));
                for (uint64_t j = 0; j < n && !r.err; j++) m->vocab.merges[j] = rd_str(&r);
            } else {
                for (uint64_t j = 0; j < n && !r.err; j++) skip_val(&r, et);
            }
        } else {
            skip_val(&r, t);
        }
    }

    if (r.err || !arch_ok) {
        set_err(err, errlen, "unsupported or corrupt GGUF (expected general.architecture=nemochonk)");
        awzeal_nc_free(m);
        return NULL;
    }

    /* CRITICAL: subtract nextn_predict_layers so MTP block(s) are NOT executed in the trunk! */
    if (m->n_layer_all <= 0 || m->n_layer_all > NC_MAX_LAYERS || m->n_layer_nextn < 0 ||
        m->n_layer_nextn >= m->n_layer_all) {
        set_err(err, errlen, "invalid block_count=%d nextn_predict_layers=%d", m->n_layer_all, m->n_layer_nextn);
        awzeal_nc_free(m);
        return NULL;
    }
    m->n_layer = m->n_layer_all - m->n_layer_nextn;
    if (m->n_vocab == 0) m->n_vocab = m->vocab.n_vocab;
    if (m->n_stream != NC_MAX_STREAMS || m->ssm_d != 128 || m->ssm_d_conv != 4 ||
        m->ssm_h <= 0 || m->ssm_d_inner != 64 * m->ssm_h || m->d_head_k != m->d_head_v) {
        set_err(err, errlen, "unsupported nemochonk dimensions (stream=%d ssm_d=%d ssm_h=%d inner=%d)",
                m->n_stream, m->ssm_d, m->ssm_h, m->ssm_d_inner);
        awzeal_nc_free(m);
        return NULL;
    }
    m->ssm_v = m->ssm_d_inner / m->ssm_h;
    m->ssm_channels = m->ssm_h * (m->ssm_d + m->ssm_r * (m->ssm_d + m->ssm_v));

    int max_exp_ff = 0;
    for (int il = 0; il < m->n_layer; il++) {
        nc_layer_t *l = &m->layers[il];
        l->is_recr  = (head_kv_arr[il] == 0) ? 1 : 0;
        l->n_ff     = ff_arr[il];
        l->n_ff_exp = ff_exp_arr[il];
        l->is_moe   = (l->n_ff_exp > 0) ? 1 : 0;
        l->has_ffn  = (l->n_ff > 0 || l->n_ff_exp > 0) ? 1 : 0;
        if (l->is_recr) { l->gdp_idx = m->n_gdp++; l->mqa_idx = -1; }
        else            { l->mqa_idx = m->n_mqa++; l->gdp_idx = -1; }
        if (l->is_moe) m->n_moe++;
        else if (l->has_ffn) m->n_dense_ffn++;
        if (l->n_ff_exp > max_exp_ff) max_exp_ff = l->n_ff_exp;
    }
    if (max_exp_ff < 4096) max_exp_ff = 4096;

    /* Read tensor directory */
    raw_tensor_t *rt = (raw_tensor_t *)calloc((size_t)n_tensors, sizeof(raw_tensor_t));
    if (!rt) { set_err(err, errlen, "oom tensor table"); awzeal_nc_free(m); return NULL; }

    for (uint64_t i = 0; i < n_tensors && !r.err; i++) {
        rt[i].name = rd_str(&r);
        rt[i].t.ndims = rd_u32(&r);
        for (uint32_t d = 0; d < rt[i].t.ndims; d++) {
            uint64_t dim = rd_u64(&r);
            if (d < 4) rt[i].t.ne[d] = dim;
        }
        rt[i].t.type = rd_u32(&r);
        rt[i].rel_off = rd_u64(&r);
    }
    if (r.err) {
        free(rt);
        set_err(err, errlen, "corrupt GGUF tensor directory");
        awzeal_nc_free(m);
        return NULL;
    }

    uint64_t hdr_pos = (uint64_t)(r.p - m->map);
    uint64_t data_off = (hdr_pos + alignment - 1u) / alignment * alignment;

    int all_trunk_h128 = 1;
    for (uint64_t i = 0; i < n_tensors; i++) {
        uint64_t off = data_off + rt[i].rel_off;
        if (off >= fsz) {
            free(rt);
            set_err(err, errlen, "tensor offset out of file bounds");
            awzeal_nc_free(m);
            return NULL;
        }
        rt[i].t.data = m->map + off;

        char name[256];
        size_t nl = rt[i].name.len < 255 ? rt[i].name.len : 255;
        memcpy(name, rt[i].name.ptr, nl);
        name[nl] = '\0';

        if (strcmp(name, "token_embd.weight") == 0)       m->tok_embd = rt[i].t;
        else if (strcmp(name, "output.weight") == 0)      m->output_w = rt[i].t;
        else if (strcmp(name, "output_norm.weight") == 0) m->output_norm = (const float *)rt[i].t.data;
        else if (strcmp(name, "hc_head_read.weight") == 0) m->hc_head_read = (const float *)rt[i].t.data;
        else if (strncmp(name, "blk.", 4) == 0) {
            char *dot = NULL;
            long blk = strtol(name + 4, &dot, 10);
            if (dot && *dot == '.' && blk >= 0 && blk < m->n_layer_all) {
                if (rt[i].t.type == GGML_T_LB2) {
                    int h128 = 0;
                    if (inspect_lb2_tensor(&rt[i].t, m->n_expert,
                                           &m->lb2_all_ptq1, &m->lb2_all_ptq2,
                                           &m->lb2_all_mxfp4, &m->lb2_all_ptq2_a32, &h128) != 0) {
                        free(rt);
                        set_err(err, errlen, "invalid LB2_BIN v3 tensor: %s", name);
                        awzeal_nc_free(m);
                        return NULL;
                    }
                    m->lb2_all_tensors++;
                }
                if (blk < m->n_layer) {
                    assign_layer_tensor(&m->layers[blk], dot + 1, &rt[i].t);
                    if (rt[i].t.type == GGML_T_LB2) {
                        int h128 = 0;
                        inspect_lb2_tensor(&rt[i].t, m->n_expert,
                                           &m->lb2_ptq1, &m->lb2_ptq2,
                                           &m->lb2_mxfp4, &m->lb2_ptq2_a32, &h128);
                        m->lb2_tensors++;
                        if (!h128) all_trunk_h128 = 0;
                        /* Routed experts are accessed sparsely (10/512): avoid sequential readahead thrashing */
                        nc_madvise_range(rt[i].t.data, (size_t)rt[i].t.ne[0], POSIX_MADV_RANDOM);
                    }
                }
                /* blk >= m->n_layer (e.g. blk.40.nextn.*) intentionally ignored in trunk */
            }
        }
    }
    free(rt);
    m->lb2_hadamard = (m->lb2_tensors > 0 && all_trunk_h128) ? 1 : 0;

    /* Validate essential trunk tensors */
    if (!m->tok_embd.data || !m->output_w.data || !m->output_norm || !m->hc_head_read) {
        set_err(err, errlen, "missing global trunk tensors (tok_embd/output/output_norm/hc_head_read)");
        awzeal_nc_free(m);
        return NULL;
    }
    for (int il = 0; il < m->n_layer; il++) {
        const nc_layer_t *l = &m->layers[il];
        if (!l->attn_norm || !l->hc_attn_read || !l->hc_attn_write || !l->hc_attn_mix ||
            !l->wq.data || !l->wk.data || !l->wv.data || !l->wo.data) {
            set_err(err, errlen, "missing attention/GDP weights at blk.%d", il);
            awzeal_nc_free(m);
            return NULL;
        }
        if (l->is_recr && (!l->wg.data || !l->ssm_alpha.data || !l->ssm_beta.data ||
                           !l->ssm_a || !l->ssm_dt_b || !l->ssm_norm || !l->ssm_conv1d)) {
            set_err(err, errlen, "missing GDP SSM weights at blk.%d", il);
            awzeal_nc_free(m);
            return NULL;
        }
        if (l->is_moe && (!l->ffn_up_exps.data || !l->ffn_down_exps.data || !l->ffn_gate_inp.data ||
                          !l->exp_probs_b || !l->ffn_latent_down.data || !l->ffn_latent_up.data ||
                          !l->ffn_routed_norm || !l->ffn_up_shexp.data || !l->ffn_down_shexp.data ||
                          !l->hc_moe_read || !l->ffn_pre_exp_norm)) {
            set_err(err, errlen, "missing MoE weights at blk.%d", il);
            awzeal_nc_free(m);
            return NULL;
        }
    }

    /* Build tokenizer hash tables */
    if (m->vocab.tokens && build_vocab_tables(&m->vocab) != 0) {
        set_err(err, errlen, "failed to build vocab tables");
        awzeal_nc_free(m);
        return NULL;
    }

    /* Allocate recurrent states, KV caches, and scratch buffers */
    m->gdp_conv_state = (float *)calloc((size_t)m->n_gdp * (size_t)m->ssm_channels * 3u, sizeof(float));
    m->gdp_ssm_state  = (float *)calloc((size_t)m->n_gdp * (size_t)m->ssm_h * (size_t)m->ssm_v * (size_t)m->ssm_d, sizeof(float));
    m->mqa_k_cache    = (float *)calloc((size_t)m->n_mqa * (size_t)m->n_ctx * (size_t)m->d_head_k, sizeof(float));
    m->mqa_v_cache    = (float *)calloc((size_t)m->n_mqa * (size_t)m->n_ctx * (size_t)m->d_head_v, sizeof(float));
    m->mqa_idx_k      = (float *)calloc((size_t)m->n_mqa * (size_t)m->n_ctx * (size_t)m->idx_d_head, sizeof(float));

    m->sc_streams    = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->n_embd * 3u * sizeof(float));
    m->sc_cur        = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
    m->sc_shortcut   = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
    m->sc_upd        = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
    m->sc_qkv        = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->ssm_channels * sizeof(float));
    m->sc_gate       = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->ssm_d_inner * sizeof(float));
    m->sc_alpha      = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->ssm_h * sizeof(float));
    m->sc_beta       = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)(m->ssm_h * m->ssm_r) * sizeof(float));
    m->sc_gdp_out    = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->ssm_d_inner * sizeof(float));
    m->sc_mqa_q      = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)(m->n_head * m->d_head_k) * sizeof(float));
    m->sc_mqa_k      = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->d_head_k * sizeof(float));
    m->sc_mqa_v      = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->d_head_v * sizeof(float));
    m->sc_mqa_out    = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)(m->n_head * m->d_head_v) * sizeof(float));
    m->sc_idx_q      = (float *)malloc((size_t)(m->idx_n_head * m->idx_d_head) * sizeof(float));
    m->sc_idx_k      = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->idx_d_head * sizeof(float));
    m->sc_idx_w      = (float *)malloc((size_t)m->idx_n_head * sizeof(float));
    m->sc_idx_scores = (float *)malloc((size_t)m->n_ctx * sizeof(float));
    m->sc_idx_order  = (int   *)malloc((size_t)m->n_ctx * sizeof(int));
    m->sc_attn_probs = (float *)malloc((size_t)m->n_ctx * sizeof(float));
    m->sc_ffn_mid    = (float *)malloc((size_t)NC_PREFILL_BLK * 12288u * sizeof(float));
    m->sc_router     = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->n_expert * sizeof(float));
    m->sc_latent     = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->d_latent * sizeof(float));
    m->sc_latent_rot = (float *)malloc((size_t)m->d_latent * sizeof(float));
    m->sc_latent_out = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->d_latent * sizeof(float));
    m->sc_exp_mid    = (float *)malloc((size_t)max_exp_ff * sizeof(float));
    m->sc_exp_out    = (float *)malloc((size_t)m->d_latent * sizeof(float));
    m->sc_shared_mid = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)max_exp_ff * sizeof(float));
    m->sc_shared_out = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
    m->sc_routed_out = (float *)malloc((size_t)NC_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));

    if (!m->gdp_conv_state || !m->gdp_ssm_state || !m->mqa_k_cache || !m->mqa_v_cache ||
        !m->mqa_idx_k || !m->sc_streams || !m->sc_qkv || !m->sc_ffn_mid || !m->sc_routed_out) {
        set_err(err, errlen, "oom allocating runtime buffers");
        awzeal_nc_free(m);
        return NULL;
    }

    return m;
}

void awzeal_nc_reset(awzeal_nc *m) {
    if (!m) return;
    m->pos = 0;
    memset(m->prof, 0, sizeof(m->prof));
    if (m->gdp_conv_state) memset(m->gdp_conv_state, 0, (size_t)m->n_gdp * (size_t)m->ssm_channels * 3u * sizeof(float));
    if (m->gdp_ssm_state)  memset(m->gdp_ssm_state,  0, (size_t)m->n_gdp * (size_t)m->ssm_h * (size_t)m->ssm_v * (size_t)m->ssm_d * sizeof(float));
}

void awzeal_nc_free(awzeal_nc *m) {
    if (!m) return;
    free(m->vocab.tokens);
    free(m->vocab.tok_type);
    free(m->vocab.merges);
    free(m->vocab.vocab_ht);
    free(m->vocab.merge_ht);
    free(m->vocab.special_ids);
    free(m->gdp_conv_state);
    free(m->gdp_ssm_state);
    free(m->mqa_k_cache);
    free(m->mqa_v_cache);
    free(m->mqa_idx_k);
    free(m->sc_streams);
    free(m->sc_cur);
    free(m->sc_shortcut);
    free(m->sc_upd);
    free(m->sc_qkv);
    free(m->sc_gate);
    free(m->sc_alpha);
    free(m->sc_beta);
    free(m->sc_gdp_out);
    free(m->sc_mqa_q);
    free(m->sc_mqa_k);
    free(m->sc_mqa_v);
    free(m->sc_mqa_out);
    free(m->sc_idx_q);
    free(m->sc_idx_k);
    free(m->sc_idx_w);
    free(m->sc_idx_scores);
    free(m->sc_idx_order);
    free(m->sc_attn_probs);
    free(m->sc_ffn_mid);
    free(m->sc_router);
    free(m->sc_latent);
    free(m->sc_latent_rot);
    free(m->sc_latent_out);
    free(m->sc_exp_mid);
    free(m->sc_exp_out);
    free(m->sc_shared_mid);
    free(m->sc_shared_out);
    free(m->sc_routed_out);
    if (m->map && m->map != MAP_FAILED) munmap((void *)m->map, m->file_size);
    if (m->fd >= 0) close(m->fd);
    free(m);
}

int64_t awzeal_nc_info(const awzeal_nc *m, int which) {
    if (!m) return -1;
    switch (which) {
        case AWZEAL_NC_INFO_N_VOCAB:         return m->n_vocab;
        case AWZEAL_NC_INFO_N_CTX:           return m->n_ctx;
        case AWZEAL_NC_INFO_POS:             return m->pos;
        case AWZEAL_NC_INFO_N_LAYER_ALL:     return m->n_layer_all;
        case AWZEAL_NC_INFO_N_LAYER_NEXTN:   return m->n_layer_nextn;
        case AWZEAL_NC_INFO_N_LAYER:         return m->n_layer;
        case AWZEAL_NC_INFO_N_GDP:           return m->n_gdp;
        case AWZEAL_NC_INFO_N_MQA:           return m->n_mqa;
        case AWZEAL_NC_INFO_N_MOE:           return m->n_moe;
        case AWZEAL_NC_INFO_N_DENSE_FFN:     return m->n_dense_ffn;
        case AWZEAL_NC_INFO_N_EMBD:          return m->n_embd;
        case AWZEAL_NC_INFO_N_EXPERT:        return m->n_expert;
        case AWZEAL_NC_INFO_N_EXPERT_USED:   return m->n_expert_used;
        case AWZEAL_NC_INFO_LB2_TENSORS:     return m->lb2_tensors;
        case AWZEAL_NC_INFO_LB2_PTQ1:        return m->lb2_ptq1;
        case AWZEAL_NC_INFO_LB2_PTQ2:        return m->lb2_ptq2;
        case AWZEAL_NC_INFO_LB2_MXFP4:       return m->lb2_mxfp4;
        case AWZEAL_NC_INFO_LB2_PTQ2_A32:    return m->lb2_ptq2_a32;
        case AWZEAL_NC_INFO_LB2_HADAMARD:    return m->lb2_hadamard;
        case AWZEAL_NC_INFO_THREADS:         return m->n_threads;
        case AWZEAL_NC_INFO_FILE_BYTES:      return (int64_t)m->file_size;
        case AWZEAL_NC_INFO_BOS:             return m->vocab.bos_id;
        case AWZEAL_NC_INFO_EOS:             return m->vocab.eos_id;
        case AWZEAL_NC_INFO_LB2_ALL_TENSORS: return m->lb2_all_tensors;
        case AWZEAL_NC_INFO_LB2_ALL_PTQ1:    return m->lb2_all_ptq1;
        case AWZEAL_NC_INFO_LB2_ALL_PTQ2:    return m->lb2_all_ptq2;
        case AWZEAL_NC_INFO_LB2_ALL_MXFP4:   return m->lb2_all_mxfp4;
        case AWZEAL_NC_INFO_LB2_ALL_PTQ2_A32:return m->lb2_all_ptq2_a32;
        default:                             return -1;
    }
}

double awzeal_nc_prof(const awzeal_nc *m, int which) {
    if (!m || which < 0 || which >= 6) return 0.0;
    return m->prof[which];
}

int awzeal_nc_expert_matvec(awzeal_nc *m, int il, int which, int expert, const float *x, float *y) {
    if (!m || il < 0 || il >= m->n_layer || !m->layers[il].is_moe || expert < 0 || expert >= m->n_expert) return -1;
    const nc_tensor_t *W = (which == 0) ? &m->layers[il].ffn_up_exps : &m->layers[il].ffn_down_exps;
    int K = (W->type == GGML_T_LB2) ? (int)((const lb2_v3_dir_t *)W->data)->n_in : (int)W->ne[0];
    float *xrot = (float *)malloc((size_t)K * sizeof(float));
    if (!xrot) return -2;
    memcpy(xrot, x, (size_t)K * sizeof(float));
    fwht_128_inplace(xrot, K);
    int rc = nc_expert_gemv(W, expert, x, xrot, y);
    free(xrot);
    return rc;
}

/* =========================== Kernel Self-Test =========================== */

static uint32_t xorshift32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x;
    return x;
}

static float rel_err(float a, float b) {
    float d = fabsf(a - b);
    float m = fabsf(b);
    return d / (m > 1.0f ? m : 1.0f);
}

int awzeal_nc_selftest(char *report, int cap) {
    init_ptq1_lut();
    uint32_t rng = 0x13579BDFu;
    const int K = 256;
    float x[256], ref_w[256];
    for (int i = 0; i < K; i++) x[i] = ((float)(xorshift32(&rng) & 1023u) - 512.0f) * 0.005f;

    /* 1. FWHT_128 involution + orthogonality: H_128(H_128(x)) == x */
    float xh[256], xhh[256];
    memcpy(xh, x, sizeof(x));
    fwht_128_inplace(xh, K);
    memcpy(xhh, xh, sizeof(x));
    fwht_128_inplace(xhh, K);
    float max_fwht = 0.0f;
    for (int i = 0; i < K; i++) {
        float e = fabsf(xhh[i] - x[i]);
        if (e > max_fwht) max_fwht = e;
    }

    /* 2. Q8_0 dot vs dequant */
    uint8_t q8[8 * 34];
    for (int b = 0; b < 8; b++) {
        uint16_t d = 0x3400; /* 0.25 */
        memcpy(q8 + b * 34, &d, 2);
        for (int j = 0; j < 32; j++) q8[b * 34 + 2 + j] = (uint8_t)(int8_t)((int)(xorshift32(&rng) % 251) - 125);
    }
    dequant_row_q8_0(q8, ref_w, K);
    float e_q8 = rel_err(dot_q8_0_f32(q8, x, K), dot_f32(ref_w, x, K));

    /* 3. Q6_K dot vs dequant */
    uint8_t q6[210];
    for (int i = 0; i < 208; i++) q6[i] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    uint16_t d6 = 0x2C00; /* 0.0625 */
    memcpy(q6 + 208, &d6, 2);
    dequant_row_q6_k(q6, ref_w, K);
    float e_q6 = rel_err(dot_q6_k_f32(q6, x, K), dot_f32(ref_w, x, K));

    /* 4. MXFP4 dot vs dequant */
    uint8_t mx[8 * 17];
    for (int b = 0; b < 8; b++) {
        mx[b * 17] = (uint8_t)(120 + (xorshift32(&rng) % 12));
        for (int j = 0; j < 16; j++) mx[b * 17 + 1 + j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    }
    dequant_row_mxfp4(mx, ref_w, K);
    float e_mx = rel_err(dot_mxfp4_f32(mx, x, K), dot_f32(ref_w, x, K));

    /* 5. PTQ1_0 dot vs dequant */
    uint8_t p1[2 * 28];
    for (int b = 0; b < 2; b++) {
        for (int j = 0; j < 26; j++) p1[b * 28 + j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
        uint16_t d1 = 0x3800; /* 0.5 */
        memcpy(p1 + b * 28 + 26, &d1, 2);
    }
    dequant_row_ptq1_0(p1, ref_w, K);
    float e_p1 = rel_err(dot_ptq1_0_f32(p1, x, K), dot_f32(ref_w, x, K));

    /* 6. PTQ2_0 dot vs dequant (plus Hadamard dot invariance) */
    uint8_t p2[2 * 34];
    for (int b = 0; b < 2; b++) {
        uint16_t d2 = 0x3400;
        memcpy(p2 + b * 34, &d2, 2);
        for (int j = 0; j < 32; j++) p2[b * 34 + 2 + j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    }
    dequant_row_ptq2_0(p2, ref_w, K);
    float e_p2 = rel_err(dot_ptq2_0_f32(p2, x, K), dot_f32(ref_w, x, K));
    float ref_w_unrot[256];
    memcpy(ref_w_unrot, ref_w, sizeof(ref_w));
    fwht_128_inplace(ref_w_unrot, K);
    float e_h128_dot = rel_err(dot_ptq2_0_f32(p2, xh, K), dot_f32(ref_w_unrot, x, K));

    /* 7. PTQ2_A32 dot vs dequant */
    uint8_t pa[2 * 40];
    for (int b = 0; b < 2; b++) {
        uint16_t da = 0x3800, dma = 0x3400;
        memcpy(pa + b * 40 + 0, &da, 2);
        memcpy(pa + b * 40 + 2, &dma, 2);
        for (int j = 4; j < 40; j++) pa[b * 40 + j] = (uint8_t)(xorshift32(&rng) & 0xFFu);
    }
    dequant_row_ptq2_a32(pa, ref_w, K);
    float e_pa = rel_err(dot_ptq2_a32_f32(pa, x, K), dot_f32(ref_w, x, K));

    int ok = (max_fwht < 1e-5f) && (e_q8 < 1e-5f) && (e_q6 < 1e-5f) &&
             (e_mx < 1e-5f) && (e_p1 < 1e-5f) && (e_p2 < 1e-5f) &&
             (e_h128_dot < 1e-5f) && (e_pa < 1e-5f);

    if (report && cap > 0) {
        snprintf(report, (size_t)cap,
                 "fwht=%.2e q8=%.2e q6k=%.2e mxfp4=%.2e ptq1=%.2e ptq2=%.2e ptq2_h128=%.2e ptq2_a32=%.2e avx2=%d",
                 max_fwht, e_q8, e_q6, e_mx, e_p1, e_p2, e_h128_dot, e_pa, NC_HAVE_AVX2);
    }
    return ok ? 0 : 1;
}
