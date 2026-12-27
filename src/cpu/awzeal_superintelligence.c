/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * awzeal_superintelligence.c — Native CPU inference engine for `superintelligence`
 * (Superintelligence-1..3: 72.9M / 151.6M / 349.1M; fail-closed on mhc_streams > 0).
 *
 * Zero PyTorch / zero ggml dependency: libc + libm + OpenMP only; AVX2/FMA/F16C fast paths.
 */
#define _POSIX_C_SOURCE 200809L

#include "cpu/awzeal_superintelligence.h"

#include <errno.h>
#include <math.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#define SI_HAVE_AVX2 1
#else
#define SI_HAVE_AVX2 0
#endif

#if defined(__F16C__)
#include <immintrin.h>
#define SI_HAVE_F16C 1
#else
#define SI_HAVE_F16C 0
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
    GGML_T_F32  = 0,
    GGML_T_F16  = 1,
    GGML_T_Q4_0 = 2,
    GGML_T_Q5_0 = 6,
    GGML_T_Q8_0 = 8,
    GGML_T_Q4_K = 12,
    GGML_T_Q6_K = 14,
    GGML_T_BF16 = 30,
};

#define SI_PREFILL_BLK 32

typedef struct {
    char          *name;
    const uint8_t *data;
    uint32_t       type;
    uint32_t       ndims;
    uint64_t       ne[4];
    uint64_t       offset;
    uint64_t       nbytes;
} si_tensor_t;

typedef struct {
    float       *attn_norm;           /* [n_embd] */
    float       *post_attention_norm; /* [n_embd], optional */
    float       *ffn_norm;            /* [n_embd] */
    float       *post_ffw_norm;       /* [n_embd], optional */
    float       *attn_q_norm;         /* [head_dim], optional */
    float       *attn_k_norm;         /* [head_dim], optional */
    float       *attn_res_query;      /* [n_embd], when attn_res_block_size > 0 */
    float       *ffn_res_query;       /* [n_embd], when attn_res_block_size > 0 */
    float        v_lambda;            /* scalar from attn_vres_lambda.weight */
    int          has_v_lambda;
    int          is_swa;

    const si_tensor_t *wq;
    const si_tensor_t *wk;
    const si_tensor_t *wv;
    const si_tensor_t *wo;
    const si_tensor_t *wgate;         /* optional [n_embd, n_head or n_embd_q] */
    const si_tensor_t *ffn_gate;
    const si_tensor_t *ffn_up;
    const si_tensor_t *ffn_down;
} si_layer_t;

typedef struct {
    uint16_t *k_cache;    /* [n_layer * max_ctx * n_kv_dim] */
    uint16_t *v_cache;    /* [n_layer * max_ctx * n_kv_dim] */
    int       pos;        /* current sequence length */
    float    *last_logits;/* [n_vocab] */
    int       has_logits;
} si_slot_t;

struct awzeal_si {
    /* mmap */
#ifdef _WIN32
    HANDLE         win_file;
    HANDLE         win_map;
#else
    int            fd;
#endif
    const uint8_t *map;
    uint64_t       file_size;

    /* hparams */
    int   n_vocab;
    int   n_embd;
    int   n_layer;
    int   n_head;
    int   n_head_kv;
    int   head_dim;
    int   n_rot;
    int   n_ff;
    int   n_ctx_train;
    int   max_ctx;
    int   n_slots;
    int   n_threads;
    int   sliding_window;
    int   attn_res_block_size;
    float rms_eps;
    float rope_freq_base;
    float rope_freq_base_swa;
    float logit_softcap;

    /* GGUF tensor directory */
    si_tensor_t *tensors;
    int          n_tensors;

    /* Model weights */
    const si_tensor_t *tok_embd;
    const si_tensor_t *output_w;
    float             *output_norm;
    float             *output_res_query;
    si_layer_t        *layers;

    /* Precomputed RoPE tables [max_ctx * (n_rot / 2)] */
    float *rope_cos_global;
    float *rope_sin_global;
    float *rope_cos_swa;
    float *rope_sin_swa;

    /* Per-slot KV caches */
    si_slot_t *slots;
    int        last_eval_slot;

    /* Reusable scratch buffers (sized for SI_PREFILL_BLK tokens) */
    int    max_proj_k;
    int    max_proj_m;
    float *sc_x;          /* [SI_PREFILL_BLK * n_embd] */
    float *sc_norm;       /* [SI_PREFILL_BLK * n_embd] */
    float *sc_q;          /* [SI_PREFILL_BLK * n_head * head_dim] */
    float *sc_k;          /* [SI_PREFILL_BLK * n_head_kv * head_dim] */
    float *sc_v;          /* [SI_PREFILL_BLK * n_head_kv * head_dim] */
    float *sc_v0;         /* [SI_PREFILL_BLK * n_head_kv * head_dim] */
    float *sc_attn_y;     /* [SI_PREFILL_BLK * n_head * head_dim] */
    float *sc_gate;       /* [SI_PREFILL_BLK * n_head * head_dim] */
    float *sc_proj;       /* [SI_PREFILL_BLK * n_embd] */
    float *sc_ffn_inp;    /* [SI_PREFILL_BLK * n_embd] */
    float *sc_ffn_g;      /* [SI_PREFILL_BLK * n_ff] */
    float *sc_ffn_u;      /* [SI_PREFILL_BLK * n_ff] */
    float *sc_attn_probs; /* [max_ctx] */
    float *sc_dequant;    /* [n_threads * max_proj_k] */
    /* Block AttnRes buffers (only allocated if attn_res_block_size > 0) */
    int    max_attn_blocks;
    float *sc_blocks;     /* [max_attn_blocks * SI_PREFILL_BLK * n_embd] */
    float *sc_partial;    /* [SI_PREFILL_BLK * n_embd] */
    float *sc_res_src;    /* [SI_PREFILL_BLK * n_embd] */
    float *sc_res_logits; /* [max_attn_blocks + 1] */
};

/* =========================== Helpers =========================== */

static void set_err(char *err, int cap, const char *fmt, ...) {
    if (!err || cap <= 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(err, (size_t)cap, fmt, ap);
    va_end(ap);
}

static inline float fp16_to_fp32(uint16_t h) {
#if SI_HAVE_F16C
    return _cvtsh_ss(h);
#else
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t out;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x03FFu;
            out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float f;
    memcpy(&f, &out, sizeof(f));
    return f;
#endif
}

static inline uint16_t fp32_to_fp16(float f) {
#if SI_HAVE_F16C
    return _cvtss_sh(f, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
#else
    uint32_t u;
    memcpy(&u, &f, sizeof(u));
    uint32_t sign = (u >> 16) & 0x8000u;
    int32_t  exp  = (int32_t)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return (uint16_t)(sign | ((mant + 0x1000u) >> 13));
    } else if (exp >= 31) {
        if (((u >> 23) & 0xFFu) == 0xFFu && mant != 0) {
            return (uint16_t)(sign | 0x7E00u | (mant >> 13));
        }
        return (uint16_t)(sign | 0x7C00u);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | ((mant + 0x1000u) >> 13));
#endif
}

static inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* =========================== SIMD / Scalar Dot & Dequant =========================== */

#if SI_HAVE_AVX2
static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}
#endif

static inline float dot_f32_f32(const float *a, const float *b, int n) {
#if SI_HAVE_AVX2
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

static inline float dot_f16_f32(const uint16_t *w, const float *x, int n) {
#if SI_HAVE_AVX2 && SI_HAVE_F16C
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256 f0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        __m256 f1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i + 8)));
        acc0 = _mm256_fmadd_ps(f0, _mm256_loadu_ps(x + i),     acc0);
        acc1 = _mm256_fmadd_ps(f1, _mm256_loadu_ps(x + i + 8), acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    for (; i + 8 <= n; i += 8) {
        __m256 f = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(w + i)));
        acc0 = _mm256_fmadd_ps(f, _mm256_loadu_ps(x + i), acc0);
    }
    float s = hsum256_ps(acc0);
    for (; i < n; i++) s += fp16_to_fp32(w[i]) * x[i];
    return s;
#else
    float s = 0.0f;
    for (int i = 0; i < n; i++) s += fp16_to_fp32(w[i]) * x[i];
    return s;
#endif
}

static inline float dot_bf16_f32(const uint16_t *w, const float *x, int n) {
#if SI_HAVE_AVX2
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

static inline float dot_q8_0_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 5;
#if SI_HAVE_AVX2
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

static inline float dot_q5_0_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 5;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 22u;
        uint16_t dh;
        uint32_t qh;
        memcpy(&dh, blk, 2);
        memcpy(&qh, blk + 2, 4);
        const float d = fp16_to_fp32(dh);
        const uint8_t *qs = blk + 6;
        const float *xb = x + (size_t)b * 32u;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            uint8_t xh_0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10u);
            int     x0   = (int)((qs[j] & 0x0Fu) | xh_0) - 16;
            uint8_t xh_1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
            int     x1   = (int)((qs[j] >> 4) | xh_1) - 16;
            s += (float)x0 * xb[j] + (float)x1 * xb[j + 16];
        }
        sum += d * s;
    }
    return sum;
}

static inline float dot_q4_0_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 5;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 18u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t *qs = blk + 2;
        const float *xb = x + (size_t)b * 32u;
        float s = 0.0f;
        for (int j = 0; j < 16; j++) {
            int x0 = (int)(qs[j] & 0x0Fu) - 8;
            int x1 = (int)(qs[j] >> 4) - 8;
            s += (float)x0 * xb[j] + (float)x1 * xb[j + 16];
        }
        sum += d * s;
    }
    return sum;
}

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *d, uint8_t *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

static inline float dot_q4_k_f32(const uint8_t *w, const float *x, int n) {
    const int nb = n >> 8;
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 144u;
        uint16_t dh, dmh;
        memcpy(&dh,  blk + 0, 2);
        memcpy(&dmh, blk + 2, 2);
        const float d    = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        const float *xb = x + (size_t)b * 256u;

        float bsum = 0.0f;
        for (int g = 0; g < 4; g++) {
            uint8_t s0, m0, s1, m1;
            get_scale_min_k4(2 * g + 0, sc, &s0, &m0);
            get_scale_min_k4(2 * g + 1, sc, &s1, &m1);
            const float d0 = d * (float)s0, mn0 = dmin * (float)m0;
            const float d1 = d * (float)s1, mn1 = dmin * (float)m1;
            const uint8_t *qg = qs + g * 32;
            const float *xg = xb + g * 64;
#if SI_HAVE_AVX2
            const __m256i low_mask = _mm256_set1_epi32(0x0F);
            const __m128i bytes0 = _mm_loadu_si128((const __m128i *)(qg + 0));
            const __m128i bytes1 = _mm_loadu_si128((const __m128i *)(qg + 16));
            __m256 acc_q0 = _mm256_setzero_ps(), acc_x0 = _mm256_setzero_ps();
            __m256 acc_q1 = _mm256_setzero_ps(), acc_x1 = _mm256_setzero_ps();

            /* first 16 bytes -> elements 0..15 and 32..47 */
            __m256i b0_lo = _mm256_cvtepu8_epi32(bytes0);
            __m256i b0_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(bytes0, 8));
            __m256 xv0 = _mm256_loadu_ps(xg + 0);
            __m256 xv1 = _mm256_loadu_ps(xg + 8);
            __m256 xv2 = _mm256_loadu_ps(xg + 32);
            __m256 xv3 = _mm256_loadu_ps(xg + 40);
            acc_x0 = _mm256_add_ps(xv0, xv1);
            acc_x1 = _mm256_add_ps(xv2, xv3);
            acc_q0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b0_lo, low_mask)), xv0, acc_q0);
            acc_q0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b0_hi, low_mask)), xv1, acc_q0);
            acc_q1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b0_lo, 4)), xv2, acc_q1);
            acc_q1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b0_hi, 4)), xv3, acc_q1);

            /* next 16 bytes -> elements 16..31 and 48..63 */
            __m256i b1_lo = _mm256_cvtepu8_epi32(bytes1);
            __m256i b1_hi = _mm256_cvtepu8_epi32(_mm_srli_si128(bytes1, 8));
            xv0 = _mm256_loadu_ps(xg + 16);
            xv1 = _mm256_loadu_ps(xg + 24);
            xv2 = _mm256_loadu_ps(xg + 48);
            xv3 = _mm256_loadu_ps(xg + 56);
            acc_x0 = _mm256_add_ps(acc_x0, _mm256_add_ps(xv0, xv1));
            acc_x1 = _mm256_add_ps(acc_x1, _mm256_add_ps(xv2, xv3));
            acc_q0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b1_lo, low_mask)), xv0, acc_q0);
            acc_q0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_and_si256(b1_hi, low_mask)), xv1, acc_q0);
            acc_q1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b1_lo, 4)), xv2, acc_q1);
            acc_q1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_srli_epi32(b1_hi, 4)), xv3, acc_q1);

            bsum += d0 * hsum256_ps(acc_q0) - mn0 * hsum256_ps(acc_x0)
                  + d1 * hsum256_ps(acc_q1) - mn1 * hsum256_ps(acc_x1);
#else
            float sq0 = 0.0f, sx0 = 0.0f, sq1 = 0.0f, sx1 = 0.0f;
            for (int l = 0; l < 32; l++) {
                float x0 = xg[l];
                float x1 = xg[l + 32];
                sx0 += x0;
                sx1 += x1;
                sq0 += (float)(qg[l] & 0x0Fu) * x0;
                sq1 += (float)(qg[l] >> 4)    * x1;
            }
            bsum += d0 * sq0 - mn0 * sx0 + d1 * sq1 - mn1 * sx1;
#endif
        }
        sum += bsum;
    }
    return sum;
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

static void dequant_row_f16(const uint16_t *w, float *out, int n) {
    for (int i = 0; i < n; i++) out[i] = fp16_to_fp32(w[i]);
}

static void dequant_row_bf16(const uint16_t *w, float *out, int n) {
    for (int i = 0; i < n; i++) out[i] = bf16_to_fp32(w[i]);
}

static void dequant_row_q4_0(const uint8_t *w, float *out, int n) {
    const int nb = n >> 5;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 18u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const uint8_t *qs = blk + 2;
        float *y = out + (size_t)b * 32u;
        for (int j = 0; j < 16; j++) {
            y[j]      = d * (float)((int)(qs[j] & 0x0Fu) - 8);
            y[j + 16] = d * (float)((int)(qs[j] >> 4)    - 8);
        }
    }
}

static void dequant_row_q5_0(const uint8_t *w, float *out, int n) {
    const int nb = n >> 5;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 22u;
        uint16_t dh;
        uint32_t qh;
        memcpy(&dh, blk, 2);
        memcpy(&qh, blk + 2, 4);
        const float d = fp16_to_fp32(dh);
        const uint8_t *qs = blk + 6;
        float *y = out + (size_t)b * 32u;
        for (int j = 0; j < 16; j++) {
            uint8_t xh_0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10u);
            int     x0   = (int)((qs[j] & 0x0Fu) | xh_0) - 16;
            uint8_t xh_1 = (uint8_t)((qh >> (j + 12)) & 0x10u);
            int     x1   = (int)((qs[j] >> 4) | xh_1) - 16;
            y[j]      = d * (float)x0;
            y[j + 16] = d * (float)x1;
        }
    }
}

static void dequant_row_q8_0(const uint8_t *w, float *out, int n) {
    const int nb = n >> 5;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 34u;
        uint16_t dh;
        memcpy(&dh, blk, 2);
        const float d = fp16_to_fp32(dh);
        const int8_t *qs = (const int8_t *)(blk + 2);
        float *y = out + (size_t)b * 32u;
        for (int i = 0; i < 32; i++) y[i] = d * (float)qs[i];
    }
}

static void dequant_row_q4_k(const uint8_t *w, float *out, int n) {
    const int nb = n >> 8;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = w + (size_t)b * 144u;
        uint16_t dh, dmh;
        memcpy(&dh,  blk + 0, 2);
        memcpy(&dmh, blk + 2, 2);
        const float d    = fp16_to_fp32(dh);
        const float dmin = fp16_to_fp32(dmh);
        const uint8_t *sc = blk + 4;
        const uint8_t *qs = blk + 16;
        for (int g = 0; g < 4; g++) {
            uint8_t s0, m0, s1, m1;
            get_scale_min_k4(2 * g + 0, sc, &s0, &m0);
            get_scale_min_k4(2 * g + 1, sc, &s1, &m1);
            const float d0 = d * (float)s0, mn0 = dmin * (float)m0;
            const float d1 = d * (float)s1, mn1 = dmin * (float)m1;
            const uint8_t *qg = qs + g * 32;
            float *dst = out + (size_t)b * 256u + g * 64;
            for (int l = 0; l < 32; l++) {
                dst[l]      = d0 * (float)(qg[l] & 0x0Fu) - mn0;
                dst[l + 32] = d1 * (float)(qg[l] >> 4)    - mn1;
            }
        }
    }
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

static size_t ggml_type_block_elems(uint32_t type) {
    switch (type) {
        case GGML_T_F32:  return 1;
        case GGML_T_F16:  return 1;
        case GGML_T_BF16: return 1;
        case GGML_T_Q4_0: return 32;
        case GGML_T_Q5_0: return 32;
        case GGML_T_Q8_0: return 32;
        case GGML_T_Q4_K: return 256;
        case GGML_T_Q6_K: return 256;
        default:          return 0;
    }
}

static size_t ggml_type_block_bytes(uint32_t type) {
    switch (type) {
        case GGML_T_F32:  return 4;
        case GGML_T_F16:  return 2;
        case GGML_T_BF16: return 2;
        case GGML_T_Q4_0: return 18;
        case GGML_T_Q5_0: return 22;
        case GGML_T_Q8_0: return 34;
        case GGML_T_Q4_K: return 144;
        case GGML_T_Q6_K: return 210;
        default:          return 0;
    }
}

static size_t ggml_row_bytes(uint32_t type, int k) {
    size_t be = ggml_type_block_elems(type);
    size_t bb = ggml_type_block_bytes(type);
    if (be == 0 || k <= 0 || ((size_t)k % be) != 0) return 0;
    return ((size_t)k / be) * bb;
}

static inline float dot_row_typed(const uint8_t *row, uint32_t type, const float *x, int k) {
    switch (type) {
        case GGML_T_F32:  return dot_f32_f32((const float *)row, x, k);
        case GGML_T_F16:  return dot_f16_f32((const uint16_t *)row, x, k);
        case GGML_T_BF16: return dot_bf16_f32((const uint16_t *)row, x, k);
        case GGML_T_Q4_0: return dot_q4_0_f32(row, x, k);
        case GGML_T_Q5_0: return dot_q5_0_f32(row, x, k);
        case GGML_T_Q8_0: return dot_q8_0_f32(row, x, k);
        case GGML_T_Q4_K: return dot_q4_k_f32(row, x, k);
        case GGML_T_Q6_K: return dot_q6_k_f32(row, x, k);
        default:          return 0.0f;
    }
}

static void dequant_row_typed(const uint8_t *row, uint32_t type, float *out, int k) {
    switch (type) {
        case GGML_T_F32:  memcpy(out, row, (size_t)k * sizeof(float)); break;
        case GGML_T_F16:  dequant_row_f16((const uint16_t *)row, out, k); break;
        case GGML_T_BF16: dequant_row_bf16((const uint16_t *)row, out, k); break;
        case GGML_T_Q4_0: dequant_row_q4_0(row, out, k); break;
        case GGML_T_Q5_0: dequant_row_q5_0(row, out, k); break;
        case GGML_T_Q8_0: dequant_row_q8_0(row, out, k); break;
        case GGML_T_Q4_K: dequant_row_q4_k(row, out, k); break;
        case GGML_T_Q6_K: dequant_row_q6_k(row, out, k); break;
        default:          memset(out, 0, (size_t)k * sizeof(float)); break;
    }
}

/* Linear projection: Y[t, r] = sum_k W[r, k] * X[t, k] for t in 0..T-1, r in 0..M-1. */
static void si_linear(awzeal_si *m, const si_tensor_t *W, const float *X, float *Y, int T) {
    const int K = (int)W->ne[0];
    const int M = (int)W->ne[1];
    const size_t rb = ggml_row_bytes(W->type, K);
    const uint8_t *base = W->data;
    const int nt = m->n_threads;
    const bool use_omp = (nt > 1) && ((int64_t)M * (int64_t)K * (int64_t)T >= 131072LL);

    if (T == 1) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt) if(use_omp)
#endif
        for (int r = 0; r < M; r++) {
            Y[r] = dot_row_typed(base + (size_t)r * rb, W->type, X, K);
        }
        return;
    }

    if (W->type == GGML_T_F32) {
#ifdef _OPENMP
        #pragma omp parallel for schedule(static) num_threads(nt) if(use_omp)
#endif
        for (int r = 0; r < M; r++) {
            const float *wr = (const float *)(base + (size_t)r * rb);
            for (int t = 0; t < T; t++) {
                Y[(size_t)t * (size_t)M + (size_t)r] = dot_f32_f32(wr, X + (size_t)t * (size_t)K, K);
            }
        }
        return;
    }

#ifdef _OPENMP
    #pragma omp parallel num_threads(nt) if(use_omp)
    {
        int tid = omp_get_thread_num();
        float *w_tmp = m->sc_dequant + (size_t)tid * (size_t)m->max_proj_k;
        #pragma omp for schedule(static)
        for (int r = 0; r < M; r++) {
            dequant_row_typed(base + (size_t)r * rb, W->type, w_tmp, K);
            for (int t = 0; t < T; t++) {
                Y[(size_t)t * (size_t)M + (size_t)r] = dot_f32_f32(w_tmp, X + (size_t)t * (size_t)K, K);
            }
        }
    }
#else
    float *w_tmp = m->sc_dequant;
    for (int r = 0; r < M; r++) {
        dequant_row_typed(base + (size_t)r * rb, W->type, w_tmp, K);
        for (int t = 0; t < T; t++) {
            Y[(size_t)t * (size_t)M + (size_t)r] = dot_f32_f32(w_tmp, X + (size_t)t * (size_t)K, K);
        }
    }
#endif
}

/* =========================== Math Primitives =========================== */

static void rms_norm_vec(const float *x, const float *w, float *out, int n, float eps) {
    float ss = 0.0f;
#if SI_HAVE_AVX2
    __m256 vss = _mm256_setzero_ps();
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        __m256 vx = _mm256_loadu_ps(x + i);
        vss = _mm256_fmadd_ps(vx, vx, vss);
    }
    ss = hsum256_ps(vss);
    for (; i < n; i++) ss += x[i] * x[i];
#else
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
#endif
    float inv = 1.0f / sqrtf(ss / (float)n + eps);
    if (w) {
#if SI_HAVE_AVX2
        __m256 vinv = _mm256_set1_ps(inv);
        int i = 0;
        for (; i + 8 <= n; i += 8) {
            __m256 vx = _mm256_loadu_ps(x + i);
            __m256 vw = _mm256_loadu_ps(w + i);
            _mm256_storeu_ps(out + i, _mm256_mul_ps(_mm256_mul_ps(vx, vinv), vw));
        }
        for (; i < n; i++) out[i] = x[i] * inv * w[i];
#else
        for (int i = 0; i < n; i++) out[i] = x[i] * inv * w[i];
#endif
    } else {
        for (int i = 0; i < n; i++) out[i] = x[i] * inv;
    }
}

static void rms_norm_rows(const float *x, const float *w, float *out, int T, int n, float eps) {
    for (int t = 0; t < T; t++) {
        rms_norm_vec(x + (size_t)t * (size_t)n, w, out + (size_t)t * (size_t)n, n, eps);
    }
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static inline float silu_f32(float x) {
    return x / (1.0f + expf(-x));
}

/* NeoX RoPE: pair (i, i + half) where half = n_rot / 2 */
static void apply_rope_neox(
    float       *vec,
    const float *cos_row,
    const float *sin_row,
    int          n_heads,
    int          head_dim,
    int          n_rot
) {
    const int half = n_rot / 2;
    for (int h = 0; h < n_heads; h++) {
        float *xh = vec + (size_t)h * (size_t)head_dim;
        for (int i = 0; i < half; i++) {
            float x0 = xh[i];
            float x1 = xh[i + half];
            float c  = cos_row[i];
            float s  = sin_row[i];
            xh[i]        = x0 * c - x1 * s;
            xh[i + half] = x1 * c + x0 * s;
        }
    }
}

/* Block AttnRes mixing across blocks[0..n_blocks-1] and optional partial. */
static const float *compute_attn_res(
    awzeal_si   *m,
    int          n_blocks,
    const float *partial,
    const float *query,
    int          T,
    float       *out
) {
    const int D = m->n_embd;
    const int n_src = n_blocks + (partial ? 1 : 0);
    if (n_src == 1) {
        return partial ? partial : m->sc_blocks;
    }

    float *logits = m->sc_res_logits;
    float *k_tmp  = m->sc_norm; /* [D] temporary per-source normed vector */

    for (int t = 0; t < T; t++) {
        float max_l = -1e30f;
        for (int s = 0; s < n_src; s++) {
            const float *src = (s < n_blocks)
                ? (m->sc_blocks + ((size_t)s * SI_PREFILL_BLK + (size_t)t) * (size_t)D)
                : (partial + (size_t)t * (size_t)D);
            rms_norm_vec(src, NULL, k_tmp, D, m->rms_eps);
            float l = dot_f32_f32(k_tmp, query, D);
            logits[s] = l;
            if (l > max_l) max_l = l;
        }
        float sum_e = 0.0f;
        for (int s = 0; s < n_src; s++) {
            float e = expf(logits[s] - max_l);
            logits[s] = e;
            sum_e += e;
        }
        float inv_e = 1.0f / sum_e;
        float *dst = out + (size_t)t * (size_t)D;
        memset(dst, 0, (size_t)D * sizeof(float));
        for (int s = 0; s < n_src; s++) {
            float a = logits[s] * inv_e;
            const float *src = (s < n_blocks)
                ? (m->sc_blocks + ((size_t)s * SI_PREFILL_BLK + (size_t)t) * (size_t)D)
                : (partial + (size_t)t * (size_t)D);
#if SI_HAVE_AVX2
            __m256 va = _mm256_set1_ps(a);
            int d = 0;
            for (; d + 8 <= D; d += 8) {
                __m256 vd = _mm256_loadu_ps(dst + d);
                __m256 vs = _mm256_loadu_ps(src + d);
                _mm256_storeu_ps(dst + d, _mm256_fmadd_ps(va, vs, vd));
            }
            for (; d < D; d++) dst[d] += a * src[d];
#else
            for (int d = 0; d < D; d++) dst[d] += a * src[d];
#endif
        }
    }
    return out;
}

/* =========================== GGUF Parser =========================== */

typedef struct {
    const uint8_t *base;
    uint64_t       len;
    uint64_t       pos;
} gguf_cur_t;

static int cur_read(gguf_cur_t *c, void *out, size_t n) {
    if (n > c->len - c->pos) return -1;
    memcpy(out, c->base + c->pos, n);
    c->pos += n;
    return 0;
}

static int cur_u8(gguf_cur_t *c, uint8_t *v)   { return cur_read(c, v, 1); }
static int cur_i8(gguf_cur_t *c, int8_t *v)    { return cur_read(c, v, 1); }
static int cur_u16(gguf_cur_t *c, uint16_t *v) { return cur_read(c, v, 2); }
static int cur_i16(gguf_cur_t *c, int16_t *v)  { return cur_read(c, v, 2); }
static int cur_u32(gguf_cur_t *c, uint32_t *v) { return cur_read(c, v, 4); }
static int cur_i32(gguf_cur_t *c, int32_t *v)  { return cur_read(c, v, 4); }
static int cur_u64(gguf_cur_t *c, uint64_t *v) { return cur_read(c, v, 8); }
static int cur_i64(gguf_cur_t *c, int64_t *v)  { return cur_read(c, v, 8); }
static int cur_f32(gguf_cur_t *c, float *v)    { return cur_read(c, v, 4); }
static int cur_f64(gguf_cur_t *c, double *v)   { return cur_read(c, v, 8); }

static int cur_str_view(gguf_cur_t *c, const char **out_ptr, uint64_t *out_len) {
    uint64_t n = 0;
    if (cur_u64(c, &n) != 0) return -1;
    if (n > c->len - c->pos) return -1;
    *out_ptr = (const char *)(c->base + c->pos);
    *out_len = n;
    c->pos += n;
    return 0;
}

static int cur_skip_val(gguf_cur_t *c, uint32_t vtype) {
    switch (vtype) {
        case GGUF_T_UINT8:
        case GGUF_T_INT8:
        case GGUF_T_BOOL:
            if (1 > c->len - c->pos) return -1;
            c->pos += 1;
            return 0;
        case GGUF_T_UINT16:
        case GGUF_T_INT16:
            if (2 > c->len - c->pos) return -1;
            c->pos += 2;
            return 0;
        case GGUF_T_UINT32:
        case GGUF_T_INT32:
        case GGUF_T_FLOAT32:
            if (4 > c->len - c->pos) return -1;
            c->pos += 4;
            return 0;
        case GGUF_T_UINT64:
        case GGUF_T_INT64:
        case GGUF_T_FLOAT64:
            if (8 > c->len - c->pos) return -1;
            c->pos += 8;
            return 0;
        case GGUF_T_STRING: {
            const char *p;
            uint64_t n;
            return cur_str_view(c, &p, &n);
        }
        case GGUF_T_ARRAY: {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (cur_u32(c, &et) != 0 || cur_u64(c, &cnt) != 0) return -1;
            for (uint64_t i = 0; i < cnt; i++) {
                if (cur_skip_val(c, et) != 0) return -1;
            }
            return 0;
        }
        default:
            return -1;
    }
}

static int cur_read_int(gguf_cur_t *c, uint32_t vt, int64_t *out) {
    switch (vt) {
        case GGUF_T_UINT8:  { uint8_t  v; if (cur_u8(c, &v) != 0) return -1; *out = v; return 0; }
        case GGUF_T_INT8:   { int8_t   v; if (cur_i8(c, &v) != 0) return -1; *out = v; return 0; }
        case GGUF_T_UINT16: { uint16_t v; if (cur_u16(c, &v) != 0) return -1; *out = v; return 0; }
        case GGUF_T_INT16:  { int16_t  v; if (cur_i16(c, &v) != 0) return -1; *out = v; return 0; }
        case GGUF_T_UINT32: { uint32_t v; if (cur_u32(c, &v) != 0) return -1; *out = v; return 0; }
        case GGUF_T_INT32:  { int32_t  v; if (cur_i32(c, &v) != 0) return -1; *out = v; return 0; }
        case GGUF_T_UINT64: { uint64_t v; if (cur_u64(c, &v) != 0) return -1; *out = (int64_t)v; return 0; }
        case GGUF_T_INT64:  { int64_t  v; if (cur_i64(c, &v) != 0) return -1; *out = v; return 0; }
        case GGUF_T_BOOL:   { uint8_t  v; if (cur_u8(c, &v) != 0) return -1; *out = v ? 1 : 0; return 0; }
        default: return -1;
    }
}

static int cur_read_float(gguf_cur_t *c, uint32_t vt, float *out) {
    if (vt == GGUF_T_FLOAT32) return cur_f32(c, out);
    if (vt == GGUF_T_FLOAT64) {
        double d;
        if (cur_f64(c, &d) != 0) return -1;
        *out = (float)d;
        return 0;
    }
    int64_t iv = 0;
    if (cur_read_int(c, vt, &iv) == 0) {
        *out = (float)iv;
        return 0;
    }
    return -1;
}

static bool key_eq(const char *k, uint64_t klen, const char *lit) {
    size_t n = strlen(lit);
    return klen == n && memcmp(k, lit, n) == 0;
}

static const si_tensor_t *find_tensor(const awzeal_si *m, const char *name) {
    for (int i = 0; i < m->n_tensors; i++) {
        if (strcmp(m->tensors[i].name, name) == 0) return &m->tensors[i];
    }
    return NULL;
}

static float *load_f32_1d(const si_tensor_t *t, int expected_n, char *err, int err_cap) {
    if (!t) return NULL;
    uint64_t total = 1;
    for (uint32_t d = 0; d < t->ndims; d++) total *= t->ne[d];
    if (expected_n > 0 && (int64_t)total != (int64_t)expected_n) {
        set_err(err, err_cap, "tensor %s has %llu elements, expected %d",
                t->name, (unsigned long long)total, expected_n);
        return NULL;
    }
    float *buf = (float *)malloc((size_t)total * sizeof(float));
    if (!buf) {
        set_err(err, err_cap, "OOM allocating %llu floats for %s",
                (unsigned long long)total, t->name);
        return NULL;
    }
    if (t->type == GGML_T_F32) {
        memcpy(buf, t->data, (size_t)total * sizeof(float));
    } else if (t->type == GGML_T_F16) {
        dequant_row_f16((const uint16_t *)t->data, buf, (int)total);
    } else if (t->type == GGML_T_BF16) {
        dequant_row_bf16((const uint16_t *)t->data, buf, (int)total);
    } else {
        free(buf);
        set_err(err, err_cap, "unsupported 1D norm/scalar tensor type %u on %s", t->type, t->name);
        return NULL;
    }
    return buf;
}

static int validate_mat_tensor(
    const si_tensor_t *t,
    int                exp_k,
    int                exp_m,
    char              *err,
    int                err_cap
) {
    if (!t) {
        set_err(err, err_cap, "missing required matrix tensor");
        return -1;
    }
    if (t->ndims < 2 || (int)t->ne[0] != exp_k || (exp_m > 0 && (int)t->ne[1] != exp_m)) {
        set_err(err, err_cap, "tensor %s has dims [%llu, %llu], expected [%d, %d]",
                t->name, (unsigned long long)t->ne[0], (unsigned long long)t->ne[1],
                exp_k, exp_m);
        return -1;
    }
    if (ggml_row_bytes(t->type, exp_k) == 0) {
        set_err(err, err_cap, "tensor %s has unsupported/unaligned ggml_type %u for K=%d",
                t->name, t->type, exp_k);
        return -1;
    }
    return 0;
}

/* =========================== Lifecycle =========================== */

awzeal_si *si_create(
    const char *gguf_path,
    int         max_ctx_req,
    int         n_slots_req,
    int         n_threads_req,
    char       *err,
    int         err_cap
) {
    if (!gguf_path || !*gguf_path) {
        set_err(err, err_cap, "gguf_path is empty");
        return NULL;
    }

#ifdef _WIN32
    HANDLE hfile = CreateFileA(
        gguf_path, GENERIC_READ, FILE_SHARE_READ, NULL,
        OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL
    );
    if (hfile == INVALID_HANDLE_VALUE) {
        set_err(err, err_cap, "CreateFileA(%s) failed (err=%lu)", gguf_path, (unsigned long)GetLastError());
        return NULL;
    }
    LARGE_INTEGER li;
    if (!GetFileSizeEx(hfile, &li) || li.QuadPart < 32) {
        set_err(err, err_cap, "GetFileSizeEx(%s) failed or file too small", gguf_path);
        CloseHandle(hfile);
        return NULL;
    }
    uint64_t file_size = (uint64_t)li.QuadPart;
    HANDLE hmap = CreateFileMappingA(hfile, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!hmap) {
        set_err(err, err_cap, "CreateFileMappingA(%s) failed (err=%lu)", gguf_path, (unsigned long)GetLastError());
        CloseHandle(hfile);
        return NULL;
    }
    void *mapped = MapViewOfFile(hmap, FILE_MAP_READ, 0, 0, 0);
    if (!mapped) {
        set_err(err, err_cap, "MapViewOfFile(%s) failed (err=%lu)", gguf_path, (unsigned long)GetLastError());
        CloseHandle(hmap);
        CloseHandle(hfile);
        return NULL;
    }

    awzeal_si *m = (awzeal_si *)calloc(1, sizeof(*m));
    if (!m) {
        UnmapViewOfFile(mapped);
        CloseHandle(hmap);
        CloseHandle(hfile);
        set_err(err, err_cap, "OOM allocating awzeal_si");
        return NULL;
    }
    m->win_file = hfile;
    m->win_map = hmap;
#else
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) {
        set_err(err, err_cap, "open(%s) failed: %s", gguf_path, strerror(errno));
        return NULL;
    }
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 32) {
        set_err(err, err_cap, "fstat(%s) failed or file too small", gguf_path);
        close(fd);
        return NULL;
    }
    uint64_t file_size = (uint64_t)st.st_size;
    void *mapped = mmap(NULL, (size_t)file_size, PROT_READ, MAP_SHARED, fd, 0);
    if (mapped == MAP_FAILED) {
        set_err(err, err_cap, "mmap(%s) failed: %s", gguf_path, strerror(errno));
        close(fd);
        return NULL;
    }

    awzeal_si *m = (awzeal_si *)calloc(1, sizeof(*m));
    if (!m) {
        munmap(mapped, (size_t)file_size);
        close(fd);
        set_err(err, err_cap, "OOM allocating awzeal_si");
        return NULL;
    }
    m->fd = fd;
#endif
    m->map = (const uint8_t *)mapped;
    m->file_size = file_size;
    m->rms_eps = 1e-6f;
    m->rope_freq_base = 100000.0f;
    m->rope_freq_base_swa = -1.0f;
    m->last_eval_slot = 0;

    gguf_cur_t cur = { m->map, m->file_size, 0 };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (cur_u32(&cur, &magic) != 0 || magic != GGUF_MAGIC_U32 ||
        cur_u32(&cur, &version) != 0 || (version != 2 && version != 3) ||
        cur_u64(&cur, &n_tensors) != 0 || cur_u64(&cur, &n_kv) != 0) {
        set_err(err, err_cap, "invalid GGUF header in %s", gguf_path);
        si_destroy(m);
        return NULL;
    }

    char arch[64] = {0};
    int64_t alignment = 32;
    int64_t mhc_streams = 0;
    bool *swa_pattern = NULL;
    int swa_pattern_len = 0;

    for (uint64_t i = 0; i < n_kv; i++) {
        const char *k = NULL;
        uint64_t klen = 0;
        uint32_t vt = 0;
        if (cur_str_view(&cur, &k, &klen) != 0 || cur_u32(&cur, &vt) != 0) {
            set_err(err, err_cap, "corrupt GGUF KV entry %llu", (unsigned long long)i);
            free(swa_pattern);
            si_destroy(m);
            return NULL;
        }

        int64_t iv = 0;
        float fv = 0.0f;

        if (key_eq(k, klen, "general.architecture") && vt == GGUF_T_STRING) {
            const char *v = NULL;
            uint64_t vlen = 0;
            if (cur_str_view(&cur, &v, &vlen) != 0) goto bad_kv;
            size_t cp = vlen < sizeof(arch) - 1 ? (size_t)vlen : sizeof(arch) - 1;
            memcpy(arch, v, cp);
            arch[cp] = '\0';
        } else if (key_eq(k, klen, "general.alignment")) {
            if (cur_read_int(&cur, vt, &alignment) != 0) goto bad_kv;
        } else if (key_eq(k, klen, "superintelligence.mhc_streams")) {
            if (cur_read_int(&cur, vt, &mhc_streams) != 0) goto bad_kv;
        } else if (key_eq(k, klen, "superintelligence.block_count")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->n_layer = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.context_length")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->n_ctx_train = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.embedding_length")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->n_embd = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.feed_forward_length")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->n_ff = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.attention.head_count")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->n_head = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.attention.head_count_kv")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->n_head_kv = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.vocab_size")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->n_vocab = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.rope.dimension_count")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->n_rot = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.attention.sliding_window")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->sliding_window = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.attn_res_block_size")) {
            if (cur_read_int(&cur, vt, &iv) != 0) goto bad_kv;
            m->attn_res_block_size = (int)iv;
        } else if (key_eq(k, klen, "superintelligence.attention.layer_norm_rms_epsilon")) {
            if (cur_read_float(&cur, vt, &fv) != 0) goto bad_kv;
            m->rms_eps = fv;
        } else if (key_eq(k, klen, "superintelligence.rope.freq_base")) {
            if (cur_read_float(&cur, vt, &fv) != 0) goto bad_kv;
            m->rope_freq_base = fv;
        } else if (key_eq(k, klen, "superintelligence.rope.freq_base_swa")) {
            if (cur_read_float(&cur, vt, &fv) != 0) goto bad_kv;
            m->rope_freq_base_swa = fv;
        } else if (key_eq(k, klen, "superintelligence.final_logit_softcapping")) {
            if (cur_read_float(&cur, vt, &fv) != 0) goto bad_kv;
            m->logit_softcap = fv;
        } else if (key_eq(k, klen, "superintelligence.attention.sliding_window_pattern") && vt == GGUF_T_ARRAY) {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (cur_u32(&cur, &et) != 0 || cur_u64(&cur, &cnt) != 0) goto bad_kv;
            swa_pattern_len = (int)cnt;
            swa_pattern = (bool *)calloc(cnt > 0 ? (size_t)cnt : 1u, sizeof(bool));
            if (!swa_pattern) goto bad_kv;
            for (uint64_t j = 0; j < cnt; j++) {
                int64_t bv = 0;
                if (cur_read_int(&cur, et, &bv) != 0) goto bad_kv;
                swa_pattern[j] = (bv != 0);
            }
        } else {
            if (cur_skip_val(&cur, vt) != 0) goto bad_kv;
        }
        continue;
bad_kv:
        set_err(err, err_cap, "failed parsing GGUF KV entry %llu", (unsigned long long)i);
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }

    if (strcmp(arch, "superintelligence") != 0) {
        set_err(err, err_cap, "unsupported general.architecture=\"%s\" (expected \"superintelligence\")", arch);
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }

    if (mhc_streams > 0) {
        set_err(err, err_cap,
                "superintelligence: superintelligence.mhc_streams=%lld is unsupported (Superintelligence-4 4-stream mHC not implemented)",
                (long long)mhc_streams);
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }

    if (m->n_layer <= 0 || m->n_embd <= 0 || m->n_head <= 0 || m->n_head_kv <= 0 || m->n_ff <= 0) {
        set_err(err, err_cap, "missing or invalid superintelligence model hparams");
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }
    if (m->n_embd % m->n_head != 0 || m->n_head % m->n_head_kv != 0) {
        set_err(err, err_cap, "invalid head geometry (n_embd=%d, n_head=%d, n_head_kv=%d)",
                m->n_embd, m->n_head, m->n_head_kv);
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }
    m->head_dim = m->n_embd / m->n_head;
    if (m->n_rot <= 0) m->n_rot = m->head_dim;
    if (m->n_rot > m->head_dim || (m->n_rot % 2) != 0) {
        set_err(err, err_cap, "invalid rope.dimension_count=%d for head_dim=%d", m->n_rot, m->head_dim);
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }
    if (m->rope_freq_base_swa <= 0.0f) m->rope_freq_base_swa = m->rope_freq_base;
    if (m->n_ctx_train <= 0) m->n_ctx_train = 2048;

    m->max_ctx = (max_ctx_req > 0 && max_ctx_req < m->n_ctx_train) ? max_ctx_req : m->n_ctx_train;
    m->n_slots = (n_slots_req > 0) ? n_slots_req : 1;
    if (m->n_slots > 32) m->n_slots = 32;

    if (n_threads_req > 0) {
        m->n_threads = n_threads_req;
    } else {
#ifdef _OPENMP
        int omp_max = omp_get_max_threads();
        m->n_threads = omp_max > 8 ? 8 : (omp_max < 1 ? 1 : omp_max);
#else
        m->n_threads = 1;
#endif
    }

    /* Parse tensor directory */
    m->n_tensors = (int)n_tensors;
    m->tensors = (si_tensor_t *)calloc((size_t)n_tensors, sizeof(si_tensor_t));
    if (!m->tensors) {
        free(swa_pattern);
        si_destroy(m);
        set_err(err, err_cap, "OOM allocating tensor directory");
        return NULL;
    }
    for (int i = 0; i < m->n_tensors; i++) {
        const char *tname = NULL;
        uint64_t tlen = 0;
        uint32_t nd = 0;
        if (cur_str_view(&cur, &tname, &tlen) != 0 || cur_u32(&cur, &nd) != 0 || nd == 0 || nd > 4) {
            set_err(err, err_cap, "corrupt tensor entry %d", i);
            free(swa_pattern);
            si_destroy(m);
            return NULL;
        }
        si_tensor_t *t = &m->tensors[i];
        t->name = (char *)malloc((size_t)tlen + 1u);
        if (!t->name) {
            free(swa_pattern);
            si_destroy(m);
            return NULL;
        }
        memcpy(t->name, tname, (size_t)tlen);
        t->name[tlen] = '\0';
        t->ndims = nd;
        for (int d = 0; d < 4; d++) t->ne[d] = 1;
        uint64_t ne_tot = 1;
        for (uint32_t d = 0; d < nd; d++) {
            if (cur_u64(&cur, &t->ne[d]) != 0) {
                free(swa_pattern);
                si_destroy(m);
                return NULL;
            }
            ne_tot *= t->ne[d];
        }
        if (cur_u32(&cur, &t->type) != 0 || cur_u64(&cur, &t->offset) != 0) {
            free(swa_pattern);
            si_destroy(m);
            return NULL;
        }
        size_t be = ggml_type_block_elems(t->type);
        size_t bb = ggml_type_block_bytes(t->type);
        if (be == 0 || (ne_tot % be) != 0) {
            set_err(err, err_cap, "unsupported tensor %s type %u", t->name, t->type);
            free(swa_pattern);
            si_destroy(m);
            return NULL;
        }
        t->nbytes = (ne_tot / be) * bb;
    }

    if (alignment <= 0) alignment = 32;
    uint64_t align_u = (uint64_t)alignment;
    uint64_t data_offset = ((cur.pos + align_u - 1u) / align_u) * align_u;
    for (int i = 0; i < m->n_tensors; i++) {
        si_tensor_t *t = &m->tensors[i];
        if (data_offset + t->offset > m->file_size ||
            t->nbytes > m->file_size - (data_offset + t->offset)) {
            set_err(err, err_cap, "tensor %s out of file bounds", t->name);
            free(swa_pattern);
            si_destroy(m);
            return NULL;
        }
        t->data = m->map + data_offset + t->offset;
    }

    /* Bind global tensors */
    m->tok_embd = find_tensor(m, "token_embd.weight");
    if (!m->tok_embd || m->tok_embd->ndims < 2 || (int)m->tok_embd->ne[0] != m->n_embd) {
        set_err(err, err_cap, "missing or invalid token_embd.weight");
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }
    if (m->n_vocab <= 0) m->n_vocab = (int)m->tok_embd->ne[1];
    if (validate_mat_tensor(m->tok_embd, m->n_embd, m->n_vocab, err, err_cap) != 0) {
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }

    m->output_w = find_tensor(m, "output.weight");
    if (!m->output_w) m->output_w = m->tok_embd;
    if (validate_mat_tensor(m->output_w, m->n_embd, m->n_vocab, err, err_cap) != 0) {
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }

    const si_tensor_t *t_out_norm = find_tensor(m, "output_norm.weight");
    if (!t_out_norm || !(m->output_norm = load_f32_1d(t_out_norm, m->n_embd, err, err_cap))) {
        if (!t_out_norm) set_err(err, err_cap, "missing output_norm.weight");
        free(swa_pattern);
        si_destroy(m);
        return NULL;
    }

    if (m->attn_res_block_size > 0) {
        const si_tensor_t *t_orq = find_tensor(m, "output_res_query.weight");
        if (!t_orq || !(m->output_res_query = load_f32_1d(t_orq, m->n_embd, err, err_cap))) {
            if (!t_orq) set_err(err, err_cap, "missing output_res_query.weight for attn_res_block_size > 0");
            free(swa_pattern);
            si_destroy(m);
            return NULL;
        }
    }

    /* Bind per-layer tensors */
    m->layers = (si_layer_t *)calloc((size_t)m->n_layer, sizeof(si_layer_t));
    if (!m->layers) {
        free(swa_pattern);
        si_destroy(m);
        set_err(err, err_cap, "OOM allocating layers");
        return NULL;
    }

    const int n_embd_q  = m->n_head * m->head_dim;
    const int n_embd_kv = m->n_head_kv * m->head_dim;
    char tname[128];

    for (int il = 0; il < m->n_layer; il++) {
        si_layer_t *L = &m->layers[il];
        if (m->sliding_window > 0) {
            if (swa_pattern && il < swa_pattern_len) {
                L->is_swa = swa_pattern[il] ? 1 : 0;
            } else {
                L->is_swa = ((il + 1) % 4 != 0) ? 1 : 0;
            }
        }

        snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", il);
        const si_tensor_t *t_an = find_tensor(m, tname);
        if (!t_an || !(L->attn_norm = load_f32_1d(t_an, m->n_embd, err, err_cap))) {
            if (!t_an) set_err(err, err_cap, "missing %s", tname);
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", il);
        L->wq = find_tensor(m, tname);
        if (validate_mat_tensor(L->wq, m->n_embd, n_embd_q, err, err_cap) != 0) {
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", il);
        L->wk = find_tensor(m, tname);
        if (validate_mat_tensor(L->wk, m->n_embd, n_embd_kv, err, err_cap) != 0) {
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", il);
        L->wv = find_tensor(m, tname);
        if (validate_mat_tensor(L->wv, m->n_embd, n_embd_kv, err, err_cap) != 0) {
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", il);
        L->wo = find_tensor(m, tname);
        if (validate_mat_tensor(L->wo, n_embd_q, m->n_embd, err, err_cap) != 0) {
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", il);
        {
            const si_tensor_t *t_qn = find_tensor(m, tname);
            if (t_qn && !(L->attn_q_norm = load_f32_1d(t_qn, m->head_dim, err, err_cap))) {
                free(swa_pattern); si_destroy(m); return NULL;
            }
        }
        snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", il);
        {
            const si_tensor_t *t_kn = find_tensor(m, tname);
            if (t_kn && !(L->attn_k_norm = load_f32_1d(t_kn, m->head_dim, err, err_cap))) {
                free(swa_pattern); si_destroy(m); return NULL;
            }
        }

        snprintf(tname, sizeof(tname), "blk.%d.attn_gate.weight", il);
        L->wgate = find_tensor(m, tname);
        if (L->wgate) {
            int ng = (int)L->wgate->ne[1];
            if (ng != m->n_head && ng != n_embd_q) {
                set_err(err, err_cap, "unexpected %s dim %d (expected %d or %d)",
                        tname, ng, m->n_head, n_embd_q);
                free(swa_pattern); si_destroy(m); return NULL;
            }
            if (validate_mat_tensor(L->wgate, m->n_embd, ng, err, err_cap) != 0) {
                free(swa_pattern); si_destroy(m); return NULL;
            }
        }

        if (il > 0) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_vres_lambda.weight", il);
            const si_tensor_t *t_vl = find_tensor(m, tname);
            if (t_vl) {
                float *tmp = load_f32_1d(t_vl, 1, err, err_cap);
                if (!tmp) { free(swa_pattern); si_destroy(m); return NULL; }
                L->v_lambda = tmp[0];
                L->has_v_lambda = 1;
                free(tmp);
            }
        }

        snprintf(tname, sizeof(tname), "blk.%d.post_attention_norm.weight", il);
        {
            const si_tensor_t *t_pan = find_tensor(m, tname);
            if (t_pan && !(L->post_attention_norm = load_f32_1d(t_pan, m->n_embd, err, err_cap))) {
                free(swa_pattern); si_destroy(m); return NULL;
            }
        }

        snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", il);
        const si_tensor_t *t_fn = find_tensor(m, tname);
        if (!t_fn || !(L->ffn_norm = load_f32_1d(t_fn, m->n_embd, err, err_cap))) {
            if (!t_fn) set_err(err, err_cap, "missing %s", tname);
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", il);
        L->ffn_gate = find_tensor(m, tname);
        if (validate_mat_tensor(L->ffn_gate, m->n_embd, m->n_ff, err, err_cap) != 0) {
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", il);
        L->ffn_up = find_tensor(m, tname);
        if (validate_mat_tensor(L->ffn_up, m->n_embd, m->n_ff, err, err_cap) != 0) {
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", il);
        L->ffn_down = find_tensor(m, tname);
        if (validate_mat_tensor(L->ffn_down, m->n_ff, m->n_embd, err, err_cap) != 0) {
            free(swa_pattern); si_destroy(m); return NULL;
        }

        snprintf(tname, sizeof(tname), "blk.%d.post_ffw_norm.weight", il);
        {
            const si_tensor_t *t_pfn = find_tensor(m, tname);
            if (t_pfn && !(L->post_ffw_norm = load_f32_1d(t_pfn, m->n_embd, err, err_cap))) {
                free(swa_pattern); si_destroy(m); return NULL;
            }
        }

        if (m->attn_res_block_size > 0) {
            snprintf(tname, sizeof(tname), "blk.%d.attn_res_query.weight", il);
            const si_tensor_t *t_arq = find_tensor(m, tname);
            if (!t_arq || !(L->attn_res_query = load_f32_1d(t_arq, m->n_embd, err, err_cap))) {
                if (!t_arq) set_err(err, err_cap, "missing %s", tname);
                free(swa_pattern); si_destroy(m); return NULL;
            }
            snprintf(tname, sizeof(tname), "blk.%d.ffn_res_query.weight", il);
            const si_tensor_t *t_frq = find_tensor(m, tname);
            if (!t_frq || !(L->ffn_res_query = load_f32_1d(t_frq, m->n_embd, err, err_cap))) {
                if (!t_frq) set_err(err, err_cap, "missing %s", tname);
                free(swa_pattern); si_destroy(m); return NULL;
            }
        }
    }
    free(swa_pattern);

    /* Precompute RoPE tables */
    const int half = m->n_rot / 2;
    size_t rope_elems = (size_t)m->max_ctx * (size_t)half;
    m->rope_cos_global = (float *)malloc(rope_elems * sizeof(float));
    m->rope_sin_global = (float *)malloc(rope_elems * sizeof(float));
    m->rope_cos_swa    = (float *)malloc(rope_elems * sizeof(float));
    m->rope_sin_swa    = (float *)malloc(rope_elems * sizeof(float));
    if (!m->rope_cos_global || !m->rope_sin_global || !m->rope_cos_swa || !m->rope_sin_swa) {
        si_destroy(m);
        set_err(err, err_cap, "OOM allocating RoPE tables");
        return NULL;
    }
    for (int i = 0; i < half; i++) {
        double exp_arg = (double)(2 * i) / (double)m->n_rot;
        double inv_g = 1.0 / pow((double)m->rope_freq_base,     exp_arg);
        double inv_l = 1.0 / pow((double)m->rope_freq_base_swa, exp_arg);
        for (int p = 0; p < m->max_ctx; p++) {
            double ag = (double)p * inv_g;
            double al = (double)p * inv_l;
            size_t idx = (size_t)p * (size_t)half + (size_t)i;
            m->rope_cos_global[idx] = (float)cos(ag);
            m->rope_sin_global[idx] = (float)sin(ag);
            m->rope_cos_swa[idx]    = (float)cos(al);
            m->rope_sin_swa[idx]    = (float)sin(al);
        }
    }

    /* Allocate per-slot FP16 KV caches */
    m->slots = (si_slot_t *)calloc((size_t)m->n_slots, sizeof(si_slot_t));
    if (!m->slots) {
        si_destroy(m);
        set_err(err, err_cap, "OOM allocating slots");
        return NULL;
    }
    size_t kv_elems = (size_t)m->n_layer * (size_t)m->max_ctx * (size_t)n_embd_kv;
    for (int s = 0; s < m->n_slots; s++) {
        m->slots[s].k_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
        m->slots[s].v_cache = (uint16_t *)calloc(kv_elems, sizeof(uint16_t));
        m->slots[s].last_logits = (float *)calloc((size_t)m->n_vocab, sizeof(float));
        if (!m->slots[s].k_cache || !m->slots[s].v_cache || !m->slots[s].last_logits) {
            si_destroy(m);
            set_err(err, err_cap, "OOM allocating KV cache for slot %d", s);
            return NULL;
        }
    }

    /* Allocate reusable scratch buffers */
    m->max_proj_k = m->n_ff > m->n_embd ? m->n_ff : m->n_embd;
    m->max_proj_m = m->n_vocab;
    if (m->n_ff > m->max_proj_m) m->max_proj_m = m->n_ff;
    if (n_embd_q > m->max_proj_m) m->max_proj_m = n_embd_q;

    m->sc_x          = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
    m->sc_norm       = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
    m->sc_q          = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)n_embd_q  * sizeof(float));
    m->sc_k          = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)n_embd_kv * sizeof(float));
    m->sc_v          = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)n_embd_kv * sizeof(float));
    m->sc_v0         = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)n_embd_kv * sizeof(float));
    m->sc_attn_y     = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)n_embd_q  * sizeof(float));
    m->sc_gate       = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)n_embd_q  * sizeof(float));
    m->sc_proj       = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
    m->sc_ffn_inp    = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
    m->sc_ffn_g      = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)m->n_ff   * sizeof(float));
    m->sc_ffn_u      = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)m->n_ff   * sizeof(float));
    m->sc_attn_probs = (float *)malloc((size_t)m->max_ctx * sizeof(float));
    m->sc_dequant    = (float *)malloc((size_t)m->n_threads * (size_t)m->max_proj_k * sizeof(float));
    if (!m->sc_x || !m->sc_norm || !m->sc_q || !m->sc_k || !m->sc_v || !m->sc_v0 ||
        !m->sc_attn_y || !m->sc_gate || !m->sc_proj || !m->sc_ffn_inp ||
        !m->sc_ffn_g || !m->sc_ffn_u || !m->sc_attn_probs || !m->sc_dequant) {
        si_destroy(m);
        set_err(err, err_cap, "OOM allocating scratch buffers");
        return NULL;
    }

    if (m->attn_res_block_size > 0) {
        m->max_attn_blocks = (m->n_layer / m->attn_res_block_size) + 2;
        m->sc_blocks     = (float *)malloc((size_t)m->max_attn_blocks * (size_t)SI_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
        m->sc_partial    = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
        m->sc_res_src    = (float *)malloc((size_t)SI_PREFILL_BLK * (size_t)m->n_embd * sizeof(float));
        m->sc_res_logits = (float *)malloc((size_t)(m->max_attn_blocks + 1) * sizeof(float));
        if (!m->sc_blocks || !m->sc_partial || !m->sc_res_src || !m->sc_res_logits) {
            si_destroy(m);
            set_err(err, err_cap, "OOM allocating Block AttnRes buffers");
            return NULL;
        }
    }

    return m;
}

void si_destroy(awzeal_si *m) {
    if (!m) return;
    if (m->slots) {
        for (int s = 0; s < m->n_slots; s++) {
            free(m->slots[s].k_cache);
            free(m->slots[s].v_cache);
            free(m->slots[s].last_logits);
        }
        free(m->slots);
    }
    if (m->layers) {
        for (int il = 0; il < m->n_layer; il++) {
            free(m->layers[il].attn_norm);
            free(m->layers[il].post_attention_norm);
            free(m->layers[il].ffn_norm);
            free(m->layers[il].post_ffw_norm);
            free(m->layers[il].attn_q_norm);
            free(m->layers[il].attn_k_norm);
            free(m->layers[il].attn_res_query);
            free(m->layers[il].ffn_res_query);
        }
        free(m->layers);
    }
    if (m->tensors) {
        for (int i = 0; i < m->n_tensors; i++) free(m->tensors[i].name);
        free(m->tensors);
    }
    free(m->output_norm);
    free(m->output_res_query);
    free(m->rope_cos_global);
    free(m->rope_sin_global);
    free(m->rope_cos_swa);
    free(m->rope_sin_swa);
    free(m->sc_x);
    free(m->sc_norm);
    free(m->sc_q);
    free(m->sc_k);
    free(m->sc_v);
    free(m->sc_v0);
    free(m->sc_attn_y);
    free(m->sc_gate);
    free(m->sc_proj);
    free(m->sc_ffn_inp);
    free(m->sc_ffn_g);
    free(m->sc_ffn_u);
    free(m->sc_attn_probs);
    free(m->sc_dequant);
    free(m->sc_blocks);
    free(m->sc_partial);
    free(m->sc_res_src);
    free(m->sc_res_logits);
#ifdef _WIN32
    if (m->map) UnmapViewOfFile((void *)m->map);
    if (m->win_map) CloseHandle(m->win_map);
    if (m->win_file && m->win_file != INVALID_HANDLE_VALUE) CloseHandle(m->win_file);
#else
    if (m->map && m->map != MAP_FAILED && m->file_size > 0) {
        munmap((void *)m->map, (size_t)m->file_size);
    }
    if (m->fd >= 0) close(m->fd);
#endif
    free(m);
}

/* =========================== Metadata & Slot Queries =========================== */

int64_t si_n_vocab(const awzeal_si *m)             { return m ? m->n_vocab : 0; }
int64_t si_n_embd(const awzeal_si *m)              { return m ? m->n_embd : 0; }
int64_t si_n_layer(const awzeal_si *m)             { return m ? m->n_layer : 0; }
int64_t si_n_head(const awzeal_si *m)              { return m ? m->n_head : 0; }
int64_t si_n_head_kv(const awzeal_si *m)           { return m ? m->n_head_kv : 0; }
int64_t si_max_ctx(const awzeal_si *m)             { return m ? m->max_ctx : 0; }
int64_t si_n_slots(const awzeal_si *m)             { return m ? m->n_slots : 0; }
int64_t si_attn_res_block_size(const awzeal_si *m) { return m ? m->attn_res_block_size : 0; }
int64_t si_sliding_window(const awzeal_si *m)      { return m ? m->sliding_window : 0; }
float   si_logit_softcap(const awzeal_si *m)       { return m ? m->logit_softcap : 0.0f; }

void si_slot_reset(awzeal_si *m, int slot) {
    if (!m || slot < 0 || slot >= m->n_slots) return;
    m->slots[slot].pos = 0;
    m->slots[slot].has_logits = 0;
}

int si_slot_pos(const awzeal_si *m, int slot) {
    if (!m || slot < 0 || slot >= m->n_slots) return -1;
    return m->slots[slot].pos;
}

int si_kv_stats(const awzeal_si *m, int *out_used_pages, int *out_total_pages) {
    if (!m) return -1;
    int pages_per_slot = (m->max_ctx + 63) / 64;
    int used = 0;
    for (int s = 0; s < m->n_slots; s++) {
        used += (m->slots[s].pos + 63) / 64;
    }
    if (out_used_pages)  *out_used_pages  = used;
    if (out_total_pages) *out_total_pages = m->n_slots * pages_per_slot;
    return 0;
}

int32_t si_argmax(const float *logits, int n_vocab) {
    if (!logits || n_vocab <= 0) return -1;
    int32_t best = 0;
    float best_v = logits[0];
    for (int i = 1; i < n_vocab; i++) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return best;
}

/* =========================== Forward Pass =========================== */

static int si_forward_block(
    awzeal_si     *m,
    int            slot_idx,
    const int32_t *tok_ids,
    int            start_pos,
    int            T,
    int            want_logits,
    float         *out_logits
) {
    if (T <= 0 || T > SI_PREFILL_BLK) return -200;
    if (start_pos < 0 || start_pos + T > m->max_ctx) return -100;

    si_slot_t *slot = &m->slots[slot_idx];
    const int D         = m->n_embd;
    const int n_head    = m->n_head;
    const int n_head_kv = m->n_head_kv;
    const int n_rep     = n_head / n_head_kv;
    const int head_dim  = m->head_dim;
    const int n_embd_q  = n_head * head_dim;
    const int n_embd_kv = n_head_kv * head_dim;
    const int half_rot  = m->n_rot / 2;
    const int use_ares  = m->attn_res_block_size > 0;
    const float kq_scale = 1.0f / sqrtf((float)head_dim);

    /* 1. Token embedding lookup */
    const size_t emb_rb = ggml_row_bytes(m->tok_embd->type, D);
    for (int t = 0; t < T; t++) {
        int32_t tid = tok_ids[t];
        if (tid < 0 || tid >= m->n_vocab) tid = 0;
        dequant_row_typed(m->tok_embd->data + (size_t)tid * emb_rb, m->tok_embd->type,
                          m->sc_x + (size_t)t * (size_t)D, D);
    }

    int n_blocks = 0;
    int has_partial = 0;
    if (use_ares) {
        for (int t = 0; t < T; t++) {
            memcpy(m->sc_blocks + (size_t)t * (size_t)D,
                   m->sc_x + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
        }
        n_blocks = 1;
    }

    const size_t kv_layer_stride = (size_t)m->max_ctx * (size_t)n_embd_kv;

    /* 2. Transformer layers */
    for (int il = 0; il < m->n_layer; il++) {
        const si_layer_t *L = &m->layers[il];

        const float *attn_src;
        if (use_ares) {
            attn_src = compute_attn_res(m, n_blocks, has_partial ? m->sc_partial : NULL,
                                        L->attn_res_query, T, m->sc_res_src);
        } else {
            attn_src = m->sc_x;
        }

        rms_norm_rows(attn_src, L->attn_norm, m->sc_norm, T, D, m->rms_eps);

        /* Q, K, V projections */
        si_linear(m, L->wq, m->sc_norm, m->sc_q, T);
        si_linear(m, L->wk, m->sc_norm, m->sc_k, T);
        si_linear(m, L->wv, m->sc_norm, m->sc_v, T);

        /* Value Residual */
        if (il == 0) {
            memcpy(m->sc_v0, m->sc_v, (size_t)T * (size_t)n_embd_kv * sizeof(float));
        } else if (L->has_v_lambda) {
            float lam = sigmoid_f32(L->v_lambda);
            float one_m_lam = 1.0f - lam;
            int total_v = T * n_embd_kv;
            for (int i = 0; i < total_v; i++) {
                m->sc_v[i] = one_m_lam * m->sc_v[i] + lam * m->sc_v0[i];
            }
        }

        /* Per-head QK-Norm and dual-base NeoX RoPE */
        const float *cos_tbl = L->is_swa ? m->rope_cos_swa : m->rope_cos_global;
        const float *sin_tbl = L->is_swa ? m->rope_sin_swa : m->rope_sin_global;

        for (int t = 0; t < T; t++) {
            float *qt = m->sc_q + (size_t)t * (size_t)n_embd_q;
            float *kt = m->sc_k + (size_t)t * (size_t)n_embd_kv;
            if (L->attn_q_norm) {
                for (int h = 0; h < n_head; h++) {
                    rms_norm_vec(qt + (size_t)h * (size_t)head_dim, L->attn_q_norm,
                                 qt + (size_t)h * (size_t)head_dim, head_dim, m->rms_eps);
                }
            }
            if (L->attn_k_norm) {
                for (int hk = 0; hk < n_head_kv; hk++) {
                    rms_norm_vec(kt + (size_t)hk * (size_t)head_dim, L->attn_k_norm,
                                 kt + (size_t)hk * (size_t)head_dim, head_dim, m->rms_eps);
                }
            }
            int pos = start_pos + t;
            const float *c_row = cos_tbl + (size_t)pos * (size_t)half_rot;
            const float *s_row = sin_tbl + (size_t)pos * (size_t)half_rot;
            apply_rope_neox(qt, c_row, s_row, n_head,    head_dim, m->n_rot);
            apply_rope_neox(kt, c_row, s_row, n_head_kv, head_dim, m->n_rot);
        }

        /* Store K, V into FP16 KV cache */
        uint16_t *layer_k = slot->k_cache + (size_t)il * kv_layer_stride;
        uint16_t *layer_v = slot->v_cache + (size_t)il * kv_layer_stride;
        for (int t = 0; t < T; t++) {
            int pos = start_pos + t;
            const float *kt = m->sc_k + (size_t)t * (size_t)n_embd_kv;
            const float *vt = m->sc_v + (size_t)t * (size_t)n_embd_kv;
            uint16_t *kd = layer_k + (size_t)pos * (size_t)n_embd_kv;
            uint16_t *vd = layer_v + (size_t)pos * (size_t)n_embd_kv;
            for (int i = 0; i < n_embd_kv; i++) {
                kd[i] = fp32_to_fp16(kt[i]);
                vd[i] = fp32_to_fp16(vt[i]);
            }
        }

        /* Causal / SWA GQA attention */
        for (int t = 0; t < T; t++) {
            int p_q = start_pos + t;
            int k_start = 0;
            if (L->is_swa && m->sliding_window > 0 && p_q >= m->sliding_window) {
                k_start = p_q - m->sliding_window + 1;
            }
            int k_len = p_q - k_start + 1;
            const float *qt = m->sc_q      + (size_t)t * (size_t)n_embd_q;
            float       *yt = m->sc_attn_y + (size_t)t * (size_t)n_embd_q;

            for (int h = 0; h < n_head; h++) {
                int hk = h / n_rep;
                const float *qh = qt + (size_t)h * (size_t)head_dim;
                float *yh = yt + (size_t)h * (size_t)head_dim;
                float *probs = m->sc_attn_probs;

                float max_s = -1e30f;
                for (int ki = 0; ki < k_len; ki++) {
                    int pk = k_start + ki;
                    const uint16_t *kh = layer_k + (size_t)pk * (size_t)n_embd_kv + (size_t)hk * (size_t)head_dim;
                    float s = dot_f16_f32(kh, qh, head_dim) * kq_scale;
                    probs[ki] = s;
                    if (s > max_s) max_s = s;
                }
                float sum_e = 0.0f;
                for (int ki = 0; ki < k_len; ki++) {
                    float e = expf(probs[ki] - max_s);
                    probs[ki] = e;
                    sum_e += e;
                }
                float inv_e = 1.0f / sum_e;
                for (int ki = 0; ki < k_len; ki++) probs[ki] *= inv_e;

                memset(yh, 0, (size_t)head_dim * sizeof(float));
                for (int ki = 0; ki < k_len; ki++) {
                    int pk = k_start + ki;
                    float a = probs[ki];
                    const uint16_t *vh = layer_v + (size_t)pk * (size_t)n_embd_kv + (size_t)hk * (size_t)head_dim;
#if SI_HAVE_AVX2 && SI_HAVE_F16C
                    __m256 va = _mm256_set1_ps(a);
                    int d = 0;
                    for (; d + 8 <= head_dim; d += 8) {
                        __m256 vv = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vh + d)));
                        __m256 vy = _mm256_loadu_ps(yh + d);
                        _mm256_storeu_ps(yh + d, _mm256_fmadd_ps(va, vv, vy));
                    }
                    for (; d < head_dim; d++) yh[d] += a * fp16_to_fp32(vh[d]);
#else
                    for (int d = 0; d < head_dim; d++) yh[d] += a * fp16_to_fp32(vh[d]);
#endif
                }
            }
        }

        /* Gated attention (g_proj on attn_inp = sc_norm) */
        if (L->wgate) {
            int ng = (int)L->wgate->ne[1];
            si_linear(m, L->wgate, m->sc_norm, m->sc_gate, T);
            if (ng == n_head) {
                for (int t = 0; t < T; t++) {
                    float *yt = m->sc_attn_y + (size_t)t * (size_t)n_embd_q;
                    const float *gt = m->sc_gate + (size_t)t * (size_t)ng;
                    for (int h = 0; h < n_head; h++) {
                        float g = sigmoid_f32(gt[h]);
                        float *yh = yt + (size_t)h * (size_t)head_dim;
                        for (int d = 0; d < head_dim; d++) yh[d] *= g;
                    }
                }
            } else {
                int tot = T * n_embd_q;
                for (int i = 0; i < tot; i++) {
                    m->sc_attn_y[i] *= sigmoid_f32(m->sc_gate[i]);
                }
            }
        }

        /* Output projection */
        si_linear(m, L->wo, m->sc_attn_y, m->sc_proj, T);

        /* Post-attention Sandwich RMSNorm */
        if (L->post_attention_norm) {
            rms_norm_rows(m->sc_proj, L->post_attention_norm, m->sc_proj, T, D, m->rms_eps);
        }

        /* Residual / AttnRes merge before FFN */
        const float *ffn_inp;
        if (use_ares) {
            int tot = T * D;
            if (!has_partial) {
                memcpy(m->sc_partial, m->sc_proj, (size_t)tot * sizeof(float));
                has_partial = 1;
            } else {
                for (int i = 0; i < tot; i++) m->sc_partial[i] += m->sc_proj[i];
            }
            ffn_inp = compute_attn_res(m, n_blocks, m->sc_partial, L->ffn_res_query, T, m->sc_res_src);
        } else {
            int tot = T * D;
            for (int i = 0; i < tot; i++) m->sc_ffn_inp[i] = m->sc_x[i] + m->sc_proj[i];
            ffn_inp = m->sc_ffn_inp;
        }

        /* Pre-FFN RMSNorm + SwiGLU FFN */
        rms_norm_rows(ffn_inp, L->ffn_norm, m->sc_norm, T, D, m->rms_eps);
        si_linear(m, L->ffn_gate, m->sc_norm, m->sc_ffn_g, T);
        si_linear(m, L->ffn_up,   m->sc_norm, m->sc_ffn_u, T);
        {
            int tot = T * m->n_ff;
            for (int i = 0; i < tot; i++) {
                m->sc_ffn_g[i] = silu_f32(m->sc_ffn_g[i]) * m->sc_ffn_u[i];
            }
        }
        si_linear(m, L->ffn_down, m->sc_ffn_g, m->sc_proj, T);

        /* Post-FFN Sandwich RMSNorm */
        if (L->post_ffw_norm) {
            rms_norm_rows(m->sc_proj, L->post_ffw_norm, m->sc_proj, T, D, m->rms_eps);
        }

        /* End-of-layer residual / AttnRes block boundary */
        if (use_ares) {
            int tot = T * D;
            for (int i = 0; i < tot; i++) m->sc_partial[i] += m->sc_proj[i];
            if (((il + 1) % m->attn_res_block_size) == 0 && (il + 1) < m->n_layer) {
                float *dst_blk = m->sc_blocks + (size_t)n_blocks * (size_t)SI_PREFILL_BLK * (size_t)D;
                for (int t = 0; t < T; t++) {
                    memcpy(dst_blk + (size_t)t * (size_t)D,
                           m->sc_partial + (size_t)t * (size_t)D, (size_t)D * sizeof(float));
                }
                n_blocks++;
                has_partial = 0;
            }
        } else {
            int tot = T * D;
            for (int i = 0; i < tot; i++) m->sc_x[i] = m->sc_ffn_inp[i] + m->sc_proj[i];
        }
    }

    slot->pos = start_pos + T;
    if (!want_logits) return -1;

    /* 3. Final Block AttnRes + output RMSNorm + LM Head + logit softcapping */
    const float *final_seq = use_ares
        ? compute_attn_res(m, n_blocks, has_partial ? m->sc_partial : NULL,
                           m->output_res_query, T, m->sc_res_src)
        : m->sc_x;

    const float *x_last = final_seq + (size_t)(T - 1) * (size_t)D;
    rms_norm_vec(x_last, m->output_norm, m->sc_norm, D, m->rms_eps);

    si_linear(m, m->output_w, m->sc_norm, slot->last_logits, 1);
    if (m->logit_softcap > 0.0f) {
        const float cap = m->logit_softcap;
        const float inv_cap = 1.0f / cap;
        for (int i = 0; i < m->n_vocab; i++) {
            slot->last_logits[i] = cap * tanhf(slot->last_logits[i] * inv_cap);
        }
    }
    slot->has_logits = 1;
    m->last_eval_slot = slot_idx;

    if (out_logits) {
        memcpy(out_logits, slot->last_logits, (size_t)m->n_vocab * sizeof(float));
    }
    return si_argmax(slot->last_logits, m->n_vocab);
}

int si_prefill_chunk(
    awzeal_si     *m,
    int            slot,
    const int32_t *tok_ids,
    int            start_pos,
    int            n_toks,
    int            want_logits,
    float         *out_logits
) {
    if (!m || !tok_ids || n_toks <= 0 || slot < 0 || slot >= m->n_slots) return -200;
    if (start_pos < 0 || start_pos + n_toks > m->max_ctx) return -100;

    int done = 0;
    int rc = -1;
    while (done < n_toks) {
        int take = n_toks - done;
        if (take > SI_PREFILL_BLK) take = SI_PREFILL_BLK;
        int is_tail = (done + take == n_toks);
        int want = (is_tail && want_logits) ? 1 : 0;
        rc = si_forward_block(m, slot, tok_ids + done, start_pos + done, take, want,
                              want ? out_logits : NULL);
        if (rc < -1) return rc;
        done += take;
    }
    return rc;
}

int si_batch_decode(
    awzeal_si     *m,
    int            B,
    const int32_t *slots,
    const int32_t *tok_ids,
    const int32_t *positions,
    int32_t       *out_greedy,
    float         *out_logits
) {
    if (!m || B <= 0 || !slots || !tok_ids || !positions || !out_greedy) return -200;
    for (int b = 0; b < B; b++) {
        int s = slots[b];
        if (s < 0 || s >= m->n_slots) return -201;
        float *dst_logits = out_logits ? (out_logits + (size_t)b * (size_t)m->n_vocab) : NULL;
        int g = si_forward_block(m, s, &tok_ids[b], positions[b], 1, 1, dst_logits);
        if (g < 0) return g;
        out_greedy[b] = g;
    }
    return 0;
}

int si_get_logits(const awzeal_si *m, int slot, float *out_logits, int cap) {
    if (!m || !out_logits || cap < m->n_vocab) return -1;
    int s = (slot < 0) ? m->last_eval_slot : slot;
    if (s < 0 || s >= m->n_slots || !m->slots[s].has_logits) return -2;
    memcpy(out_logits, m->slots[s].last_logits, (size_t)m->n_vocab * sizeof(float));
    return 0;
}
