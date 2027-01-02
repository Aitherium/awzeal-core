/* bonsai.c -- Bonsai forward pass (qwen35 hybrid and qwen3 dense), freestanding C (AVX2/FMA/F16C).
 *
 * Runs the qwen35 hybrid at any width (27B: E 5120, Hadamard block 1024, version 1, separate
 * head; 4B: E 2560, block 512, version 2 tied latent head) with matmul weights in any of the
 * formats the Bonsai WebGPU kernels support: PQ2_0 (142) and its byte-identical Q2_0 (42),
 * PTQ1_0 (143) and Q1_0 (41), plus unrotated Q8_0 (8) mixed in by awzeal QAT exports (AitherBits:
 * Q8_0 attention/SSM/embedding beside Hadamard-folded PTQ1_0 FFN). Every format goes through one row-split dispatch (mm_q ->
 * mm_rows -> bz_worker); per-block parity against the fork oracles is tests/kernel_test.c.
 * general.architecture qwen3 selects the dense path instead (Bonsai Q1_0 1.7B / 4B): GQA attention
 * with QK-norm and no gate, ffn_norm, YaRN RoPE when rope.scaling.type = yarn, qwen2 pre-tokenizer.
 *
 * Ground truth is the prism llama.cpp fork (src/models/qwen35.cpp, the ggml CPU ops
 * gated_delta_net / ssm_conv / l2_norm / rope_multi, src/llama-graph.cpp
 * build_hadamard_input + build_embd_rows, src/unicode.cpp qwen35 splitter,
 * src/llama-vocab.cpp BPE). Every place that differs on purpose is marked DIVERGE.
 *
 * Build: -ffreestanding -fPIE -mavx2 -mfma -mf16c -O2 -mno-red-zone -fno-math-errno
 *        -fno-tree-loop-distribute-patterns -fno-jump-tables -fno-stack-protector
 * Nothing here holds an absolute pointer in initialised data, so the flat image
 * needs no relocations (pack_engine.py checks).
 */
#include <stddef.h>
#include <stdint.h>
#if defined(__x86_64__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "bonsai.h"
#include "unicode_flags.h"

typedef uint8_t u8;
typedef uint16_t u16;
typedef uint32_t u32;
typedef uint64_t u64;
typedef int8_t i8;
typedef int16_t i16;
typedef int32_t i32;
typedef int64_t i64;

#define E_FORMAT   -2
#define E_ARCH     -3
#define E_TENSOR   -4
#define E_OOM      -12
#define E_SHAPE    -5
#define E_PARTS    -6

/* ------------------------------------------------------------------ libc-free basics */

static void bz_memcpy(void *d, const void *s, u64 n) {
#if defined(__x86_64__)
    __asm__ volatile("rep movsb" : "+D"(d), "+S"(s), "+c"(n) : : "memory");
#else
    u8 *dst = (u8 *)d; const u8 *src = (const u8 *)s;
    for (u64 i = 0; i < n; i++) dst[i] = src[i];
#endif
}
static void bz_memset(void *d, int c, u64 n) {
#if defined(__x86_64__)
    __asm__ volatile("rep stosb" : "+D"(d), "+c"(n) : "a"(c) : "memory");
#else
    u8 *dst = (u8 *)d;
    for (u64 i = 0; i < n; i++) dst[i] = (u8)c;
#endif
}
static inline void bz_cpu_pause(void) {
#if defined(__x86_64__)
    __builtin_ia32_pause();
#elif defined(__aarch64__)
    __asm__ volatile("yield" ::: "memory");
#endif
}
static inline u64 bz_rdtsc(void) {
#if defined(__x86_64__)
    return __builtin_ia32_rdtsc();
#elif defined(__aarch64__)
    u64 v; __asm__ volatile("mrs %0, cntvct_el0" : "=r"(v)); return v;
#else
    return 0ULL;
#endif
}
static int bz_memeq(const void *a, const void *b, u64 n) {
    const u8 *x = a, *y = b;
    for (u64 i = 0; i < n; i++)
        if (x[i] != y[i]) return 0;
    return 1;
}
static u64 bz_strlen(const char *s) {
    u64 n = 0;
    while (s[n]) n++;
    return n;
}
static int str_is(const u8 *p, u64 n, const char *z) {
    u64 m = bz_strlen(z);
    return m == n && bz_memeq(p, z, n);
}

#if defined(__x86_64__)
static float f16_to_f32(u16 h) { return _cvtsh_ss(h); }
static u16 f32_to_f16(float f) { return _cvtss_sh(f, 0); }
#elif defined(__aarch64__)
static float f16_to_f32(u16 h) { _Float16 fh; __builtin_memcpy(&fh, &h, 2); return (float)fh; }
static u16 f32_to_f16(float f) { _Float16 fh = (_Float16)f; u16 h; __builtin_memcpy(&h, &fh, 2); return h; }
#else
static float f16_to_f32(u16 h) {
    u32 s = (u32)(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    u32 u;
    if (e == 0u) { if (m == 0u) u = s; else { while (!(m & 1024u)) { m <<= 1; e--; } m &= 1023u; u = s | ((e + 113u) << 23) | (m << 13); } }
    else if (e == 31u) u = s | 0x7F800000u | (m << 13);
    else u = s | ((e + 112u) << 23) | (m << 13);
    union { u32 u; float f; } v = { u }; return v.f;
}
static u16 f32_to_f16(float f) {
    union { float f; u32 u; } v = { f };
    u32 s = (v.u >> 16) & 0x8000u; int e = (int)((v.u >> 23) & 0xFFu) - 112; u32 m = v.u & 0x7FFFFFu;
    if (e <= 0) return (u16)s;
    if (e >= 31) return (u16)(s | 0x7C00u);
    return (u16)(s | ((u32)e << 10) | ((m + 0x1000u) >> 13));
}
#endif

/* ------------------------------------------------------------------ math (double inside) */

static int bz_is_finite_f32(float x) {
    union { float f; u32 u; } v = { x };
    return (v.u & 0x7F800000u) != 0x7F800000u;
}
static int bz_is_finite_f64(double x) {
    union { double d; u64 u; } v = { x };
    return (v.u & 0x7FF0000000000000ULL) != 0x7FF0000000000000ULL;
}
static double bz_floor_f64(double x) {
    union { double d; u64 u; } v = { x };
    u64 abs_u = v.u & 0x7FFFFFFFFFFFFFFFULL;
    if (abs_u >= 0x4330000000000000ULL) return x;
    i64 exp = (i64)((abs_u >> 52) & 0x7FFULL) - 1023;
    if (exp < 0) {
        if (abs_u == 0ULL) return x;
        return (v.u >> 63) ? -1.0 : 0.0;
    }
    u64 frac_mask = (1ULL << (u32)(52 - exp)) - 1ULL;
    if ((v.u & frac_mask) == 0ULL) return x;
    union { double d; u64 u; } r;
    r.u = v.u & ~frac_mask;
    if (v.u >> 63) r.d -= 1.0;
    return r.d;
}

static double d_exp(double x) {
    if (!bz_is_finite_f64(x)) {
        if (x > 0.0) return 1.0e308 * 10.0;
        if (x < 0.0) return 0.0;
        return x;
    }
    if (x > 709.0) return 1.0e308 * 10.0;
    if (x < -745.0) return 0.0;
    const double ln2hi = 6.93147180369123816490e-01, ln2lo = 1.90821492927058770002e-10;
    double kd = bz_floor_f64(x * 1.4426950408889634 + 0.5);
    i64 k = (i64)kd;
    double r = (x - kd * ln2hi) - kd * ln2lo;
    /* Taylor to r^13 on |r| <= 0.347: error < 1e-17 */
    double p = 1.0 / 6227020800.0;
    p = p * r + 1.0 / 479001600.0;
    p = p * r + 1.0 / 39916800.0;
    p = p * r + 1.0 / 3628800.0;
    p = p * r + 1.0 / 362880.0;
    p = p * r + 1.0 / 40320.0;
    p = p * r + 1.0 / 5040.0;
    p = p * r + 1.0 / 720.0;
    p = p * r + 1.0 / 120.0;
    p = p * r + 1.0 / 24.0;
    p = p * r + 1.0 / 6.0;
    p = p * r + 0.5;
    p = p * r + 1.0;
    p = p * r + 1.0;
    /* scale by 2^k in two steps so k down to -1074 stays representable */
    i64 k1 = k / 2, k2 = k - k1;
    union { double d; u64 u; } a, b;
    a.u = (u64)(k1 + 1023) << 52;
    b.u = (u64)(k2 + 1023) << 52;
    return p * a.d * b.d;
}

static double d_log(double x) {
    if (!(x > 0.0)) return -1.0e308 * 10.0;
    if (!bz_is_finite_f64(x)) return x;
    union { double d; u64 u; } v = { x };
    i64 e = (i64)((v.u >> 52) & 0x7ff) - 1023;
    if (e == -1023) { /* subnormal */
        v.d = x * 4503599627370496.0; /* 2^52 */
        e = (i64)((v.u >> 52) & 0x7ff) - 1023 - 52;
    }
    v.u = (v.u & 0x000fffffffffffffULL) | 0x3ff0000000000000ULL; /* m in [1,2) */
    double m = v.d;
    if (m > 1.4142135623730951) { m *= 0.5; e++; }
    double f = (m - 1.0) / (m + 1.0), f2 = f * f;
    double s = 1.0 / 23;
    s = s * f2 + 1.0 / 21; s = s * f2 + 1.0 / 19; s = s * f2 + 1.0 / 17;
    s = s * f2 + 1.0 / 15; s = s * f2 + 1.0 / 13; s = s * f2 + 1.0 / 11;
    s = s * f2 + 1.0 / 9;  s = s * f2 + 1.0 / 7;  s = s * f2 + 1.0 / 5;
    s = s * f2 + 1.0 / 3;  s = s * f2 + 1.0;
    return 2.0 * f * s + (double)e * 0.69314718055994530942;
}

/* sin and cos of any finite double x (Cody-Waite for |x| < 32768, Payne-Hanek for huge |x|) */
static void d_sincos(double x, double *sn, double *cs) {
    static const u32 TWO_OVER_PI_W[40] = {
        0xA2F9836Eu, 0x4E441529u, 0xFC2757D1u, 0xF534DDC0u,
        0xDB629599u, 0x3C439041u, 0xFE5163ABu, 0xDEBBC561u,
        0xB7246E3Au, 0x424DD2E0u, 0x06492EEAu, 0x09D1921Cu,
        0xFE1DEB1Cu, 0xB129A73Eu, 0xE88235F5u, 0x2EBB4484u,
        0xE99C7026u, 0xB45F7E41u, 0x3991D639u, 0x835339F4u,
        0x9C845F8Bu, 0xBDF9283Bu, 0x1FF897FFu, 0xDE05980Fu,
        0xEF2F118Bu, 0x5A0A6D1Fu, 0x6D367ECFu, 0x27CB09B7u,
        0x4F463F66u, 0x9E5FEA2Du, 0x7527BAC7u, 0xEBE5F17Bu,
        0x3D0739F7u, 0x8A5292EAu, 0x6BFB5FB1u, 0x1F8D5D08u,
        0x56033046u, 0xFC7B6BABu, 0xF0CFBC20u, 0x9AF4361Du
    };
    const double p1 = 1.57079632673412561417e+00, p2 = 6.07710050650619224932e-11,
                 p3 = 2.02226624879595063154e-21;
    if (!bz_is_finite_f64(x)) {
        *sn = 0.0;
        *cs = 1.0;
        return;
    }
    union { double d; u64 u; } vx = { x };
    u64 abs_u = vx.u & 0x7FFFFFFFFFFFFFFFULL;
    int neg = 0;
    double r;
    i64 q;
    if (abs_u < 0x40E0000000000000ULL) {
        double kd = bz_floor_f64(x * 0.63661977236758134308 + 0.5);
        r = ((x - kd * p1) - kd * p2) - kd * p3;
        q = ((i64)kd) & 3;
    } else {
        neg = (int)(vx.u >> 63);
        int exp = (int)((abs_u >> 52) & 0x7FFULL) - 1023;
        u64 mant = (abs_u & 0x000FFFFFFFFFFFFFULL) | (1ULL << 52);
        int b0 = exp - 54;
        int wi = (b0 >= 0) ? (b0 >> 5) : -((-b0 + 31) >> 5);
        int sh = b0 - wi * 32;
        u32 words[4];
        for (int j = 0; j < 4; j++) {
            int idx = wi + j;
            u32 a = (idx >= 0 && idx < 40) ? TWO_OVER_PI_W[idx] : 0u;
            u32 b = (idx + 1 >= 0 && idx + 1 < 40) ? TWO_OVER_PI_W[idx + 1] : 0u;
            words[j] = (sh == 0) ? a : ((a << sh) | (b >> (32 - sh)));
        }
        u64 hi64 = ((u64)words[0] << 32) | (u64)words[1];
        u64 lo64 = ((u64)words[2] << 32) | (u64)words[3];
        unsigned __int128 prod = ((unsigned __int128)mant * hi64) + (((unsigned __int128)mant * lo64) >> 64);
        q = (i64)((prod >> 62) & 3u);
        u64 frac = (u64)(prod & ((1ULL << 62) - 1ULL));
        i64 sfrac;
        if (frac >= (1ULL << 61)) {
            q = (q + 1) & 3;
            sfrac = -(i64)((1ULL << 62) - frac);
        } else {
            sfrac = (i64)frac;
        }
        r = (double)sfrac * 2.16840434497100886801e-19 * 1.57079632679489661923;
    }
    double r2 = r * r;
    double s = -1.0 / 1307674368000.0;                 /* sin Taylor to r^17 */
    s = s * r2 + 1.0 / 6227020800.0; s = s * r2 - 1.0 / 39916800.0;
    s = s * r2 + 1.0 / 362880.0;     s = s * r2 - 1.0 / 5040.0;
    s = s * r2 + 1.0 / 120.0;        s = s * r2 - 1.0 / 6.0;
    s = r + r * r2 * s;
    double c = 1.0 / 20922789888000.0;                 /* cos Taylor to r^16 */
    c = c * r2 - 1.0 / 87178291200.0; c = c * r2 + 1.0 / 479001600.0;
    c = c * r2 - 1.0 / 3628800.0;     c = c * r2 + 1.0 / 40320.0;
    c = c * r2 - 1.0 / 720.0;         c = c * r2 + 1.0 / 24.0;
    c = c * r2 - 0.5;                 c = 1.0 + r2 * c;
    double sv, cv;
    switch (q) {
    case 0: sv = s;  cv = c;  break;
    case 1: sv = c;  cv = -s; break;
    case 2: sv = -s; cv = -c; break;
    default: sv = -c; cv = s; break;
    }
    *sn = neg ? -sv : sv;
    *cs = cv;
}

static float f_exp(float x) { return (float)d_exp((double)x); }
static float f_sqrt(float x) { return __builtin_sqrtf(x); }
static float f_silu(float x) { return x / (1.0f + f_exp(-x)); }
static float f_sigmoid(float x) { return 1.0f / (1.0f + f_exp(-x)); }
static float f_softplus(float x) { return x > 20.0f ? x : (float)d_log(1.0 + (double)f_exp(x)); }
/* llama.cpp quantizers use roundf: nearest, ties away from zero */
static int f_round(float x) {
    if (!bz_is_finite_f32(x)) return 0;
    if (x >= 2147483520.0f) return INT32_MAX;
    if (x <= -2147483648.0f) return INT32_MIN;
    float t = __builtin_truncf(x);
    float d = x - t;
    if (d >= 0.5f) t += 1.0f;
    else if (d <= -0.5f) t -= 1.0f;
    return (int)t;
}

/* ------------------------------------------------------------------ arena */

static u8 *g_ar_base, *g_ar_cur, *g_ar_end;

static void *ar_alloc(u64 n) {
    u64 p_addr   = ((u64)(uintptr_t)g_ar_cur + 63ULL) & ~63ULL;
    u64 end_addr = (u64)(uintptr_t)g_ar_end;
    if (n > (u64)-64) return 0;
    n = (n + 63ULL) & ~63ULL;
    if (p_addr > end_addr || n > end_addr - p_addr) return 0;
    u8 *p = (u8 *)(uintptr_t)p_addr;
    g_ar_cur = p + n;
    bz_memset(p, 0, n);
    return p;
}

/* ------------------------------------------------------------------ model description */

#define TYPE_F32      0
#define TYPE_Q8_0     8    /* ggml Q8_0: f16 d + 32 int8 per 32 weights; never Hadamard-folded (AitherBits mixed) */
#define TYPE_Q4_K     12   /* ggml Q4_K: 144 B per 256 weights (= 72 B per 128); K % 256 == 0 */
#define TYPE_Q6_K     14   /* ggml Q6_K: 210 B per 256 weights (= 105 B per 128); K % 256 == 0 */
#define TYPE_Q1_0     41   /* Bonsai 1: f16 d + 16 bytes of sign bits (LSB first), +-d */
#define TYPE_Q2_0     42   /* legacy Prism 2-bit: byte-identical to PQ2_0 */
#define TYPE_PQ2_0    142
#define TYPE_PTQ1_0   143  /* Bonsai 2 ternary: 24 B qs (5 trits) + 2 B qh (4 trits) + f16 d LAST */
#define TYPE_PTQ2_A32 145  /* v3 Hadamard asymmetric 2-bit g=32: f16 d, f16 dmin, u8 sc_mn[4], u8 qs[32] = 40 B/128 */
#define PQ_BLK        34   /* f16 d + 32 bytes of 2-bit codes, 128 weights */
#define Q1_BLK        18
#define PTQ1_BLK      28
#define PTQ2_A32_BLK  40
#define Q4K_BLK       144  /* 256 weights -> 72 B per 128 weights */
#define Q6K_BLK       210  /* 256 weights -> 105 B per 128 weights */
#define Q8_SUB        34   /* one 32-weight Q8_0 sub-block */
#define Q8_BLK        136  /* 4 Q8_0 sub-blocks = 128 weights */

/* bytes per 128-weight block, 0 = not a matmul format this engine runs (Q4_K/Q6_K require K % 256 == 0) */
static i64 blk_bytes(u32 t) {
    switch (t) {
    case TYPE_PQ2_0: case TYPE_Q2_0: return PQ_BLK;
    case TYPE_PTQ1_0: return PTQ1_BLK;
    case TYPE_PTQ2_A32: return PTQ2_A32_BLK;
    case TYPE_Q1_0: return Q1_BLK;
    case TYPE_Q8_0: return Q8_BLK;
    case TYPE_Q4_K: return 72;
    case TYPE_Q6_K: return 105;
    default: return 0;
    }
}
/* activation layout the format's kernel consumes: 0 = 2-bit interleave (PQ2_0/Q2_0), 1 = grouped,
 * 2 = natural element order (Q8_0, PTQ2_A32, Q4_K, Q6_K) */
static int blk_nat(u32 t) {
    return (t == TYPE_Q8_0 || t == TYPE_PTQ2_A32 || t == TYPE_Q4_K || t == TYPE_Q6_K) ? 2 : (t == TYPE_PTQ1_0 || t == TYPE_Q1_0);
}

typedef struct {
    const u8 *data;
    i64 ne0, ne1;
    u32 type;
    int folded;            /* listed in prism.hadamard.weight_names */
} wt_t;

#define BZ_OFF_NONE ((u64)-1)

typedef struct {
    int rec;               /* Gated DeltaNet layer (else full attention) */
    int slot;              /* index into the KV cache (attn) or the recurrent state (rec) */
    int nonresident;       /* 1 if any tensor in this layer relies on tier hooks */
    const float *attn_norm, *post_norm;
    wt_t wq, wk, wv, wo;
    const float *q_norm, *k_norm;
    wt_t wqkv, wgate, wout;
    const float *alpha, *beta, *conv, *dt, *ssm_a, *ssm_norm;
    wt_t fgate, fup, fdown;
    u64 layer_file_off;
    u64 off_attn_norm, off_post_norm;
    u64 off_wq, off_wk, off_wv, off_wo, off_q_norm, off_k_norm;
    u64 off_wqkv, off_wgate, off_wout;
    u64 off_alpha, off_beta, off_conv, off_dt, off_ssm_a, off_ssm_norm;
    u64 off_fgate, off_fup, off_fdown;
} layer_t;

#define MAX_LAYERS 64

typedef struct {
    /* hparams */
    i64 n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, n_rot;
    i64 conv_k, d_state, n_group, dt_rank, d_inner, fa_interval;
    float rope_base, eps;
    i32 sections[4];
    int gdn_grouped;
    i64 had_block;
    /* derived */
    i64 n_attn, n_rec, key_dim, conv_ch, v_dim;
    /* weights */
    wt_t tok_embd, output;
    const float *out_norm;
    int embd_inverse;
    layer_t L[MAX_LAYERS];
    float *sign[8];        /* explicit sign vector per input width (prism.hadamard.sign_widths) */
    i64 sign_w[8];
    i64 n_sign;
    int had_version, tied_output;
    int dense;             /* qwen3 / mistral3: every layer plain GQA softmax attention, no gate, no DeltaNet */
    int mistral3;          /* mistral3 (AitherCore-14B / Ministral-3): optional QK-norm, llama_4_scaling, Tekken */
    float llama4_beta;     /* llama_4_scaling beta (0.1 for Ministral-3; 0 = disabled) */
    i64 llama4_orig_ctx;   /* llama_4_scaling original_max_position_embeddings (16384 for Ministral-3) */
    int pre_qwen2;         /* tokenizer.ggml.pre = qwen2: \p{L}+ words, \p{M} counts as punctuation */
    int yarn;              /* rope.scaling.type = yarn (ggml rope_yarn) */
    float y_fs, y_ext, y_attn, y_beta_fast, y_beta_slow, y_corr0, y_corr1, y_mscale, rope_factor;
    i64 y_ctx_orig, ctx_train;
    /* vocab */
    i64 n_vocab, n_merges;
    const u8 **tok_txt;
    u32 *tok_len;
    u8 *tok_type;
    const u8 **mrg_txt;
    u32 *mrg_len;
    u32 *vh, *mh;          /* open-addressing hash tables: id+1 / rank+1 */
    u32 vh_mask, mh_mask;
    i32 bos, eos, eot, im_start, im_end, think, think_end, inst_start, inst_end, nl;
    u8 b2u_len[256];
    u8 b2u[256][2];        /* gpt2 bytes_to_unicode as UTF-8 */
    i16 u2b[512];          /* codepoint -> byte (-1 = none) */
} model_t;

static model_t M;

/* Pre-Hadamard CPU LoRA state (caller-owned A/B buffers; zero malloc, freestanding-safe) */
typedef struct {
    const float *a;        /* [rank, in_dim] */
    const float *b;        /* [out_dim, rank] */
    int in_dim, out_dim, rank;
} bz_lora_mat_t;

typedef struct {
    int registered;
    float alpha;
    int rank;
    float scale;
    bz_lora_mat_t mat[MAX_LAYERS][BZ_LORA_N_TARGETS];
} bz_lora_adapter_t;

static bz_lora_adapter_t g_lora[BZ_LORA_MAX_ADAPTERS];
static int g_lora_any_active;

int bz_lora_register(int adapter_id, float alpha, int rank) {
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS || rank <= 0 || rank > 256) return -1;
    bz_memset(&g_lora[adapter_id], 0, sizeof(g_lora[adapter_id]));
    g_lora[adapter_id].registered = 1;
    g_lora[adapter_id].alpha = alpha;
    g_lora[adapter_id].rank = rank;
    g_lora[adapter_id].scale = 0.0f;
    return 0;
}

int bz_lora_set_tensor(int adapter_id, int layer, int target,
                       const float *a, const float *b,
                       int in_dim, int out_dim, int rank) {
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS || !g_lora[adapter_id].registered) return -1;
    if (layer < 0 || layer >= MAX_LAYERS || target < 0 || target >= BZ_LORA_N_TARGETS) return -2;
    if (!a || !b || in_dim <= 0 || out_dim <= 0 || rank <= 0 || rank > 256) return -3;
    bz_lora_mat_t *m = &g_lora[adapter_id].mat[layer][target];
    m->a = a; m->b = b; m->in_dim = in_dim; m->out_dim = out_dim; m->rank = rank;
    return 0;
}

int bz_lora_set_scale(int adapter_id, float scale) {
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS || !g_lora[adapter_id].registered) return -1;
    g_lora[adapter_id].scale = scale;
    int any = 0;
    for (int i = 0; i < BZ_LORA_MAX_ADAPTERS; i++) {
        if (g_lora[i].registered && g_lora[i].scale != 0.0f) any = 1;
    }
    g_lora_any_active = any;
    return 0;
}

int bz_lora_unregister(int adapter_id) {
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS) return -1;
    bz_memset(&g_lora[adapter_id], 0, sizeof(g_lora[adapter_id]));
    int any = 0;
    for (int i = 0; i < BZ_LORA_MAX_ADAPTERS; i++) {
        if (g_lora[i].registered && g_lora[i].scale != 0.0f) any = 1;
    }
    g_lora_any_active = any;
    return 0;
}

int bz_lora_max_adapters(void) {
    return BZ_LORA_MAX_ADAPTERS;
}

void bz_lora_clear_all(void) {
    bz_memset(g_lora, 0, sizeof(g_lora));
    g_lora_any_active = 0;
}

static void bz_lora_apply_cpu(int layer, int target, const float *x, i64 xstride, i64 T, float *out, i64 ostride) {
    if (!g_lora_any_active || layer < 0 || layer >= MAX_LAYERS || target < 0 || target >= BZ_LORA_N_TARGETS) return;
    float tmp[256];
    for (int aid = 0; aid < BZ_LORA_MAX_ADAPTERS; aid++) {
        const bz_lora_adapter_t *ad = &g_lora[aid];
        if (!ad->registered || ad->scale == 0.0f) continue;
        const bz_lora_mat_t *m = &ad->mat[layer][target];
        if (!m->a || !m->b || m->rank <= 0 || m->rank > 256) continue;
        const float eff = (ad->alpha / (float)m->rank) * ad->scale;
        for (i64 t = 0; t < T; t++) {
            const float *xt = x + t * xstride;
            float *yt = out + t * ostride;
            for (int r = 0; r < m->rank; r++) {
                const float *ar = m->a + (i64)r * m->in_dim;
                float acc = 0.0f;
                for (int k = 0; k < m->in_dim; k++) acc += ar[k] * xt[k];
                tmp[r] = acc * eff;
            }
            for (int o = 0; o < m->out_dim; o++) {
                const float *br = m->b + (i64)o * m->rank;
                float acc = 0.0f;
                for (int r = 0; r < m->rank; r++) acc += br[r] * tmp[r];
                yt[o] += acc;
            }
        }
    }
}

/* runtime state */
static i64 g_ctx;
static u16 *g_kcache, *g_vcache;   /* [n_attn][ctx][n_head_kv*head_dim] f16 */
static u8  *g_kcache_q, *g_vcache_q; /* [n_attn][ctx][n_head_kv][head_dim/4] 1.58-bit Hadamard TurboQuant trits */
static u16 *g_kcache_s, *g_vcache_s; /* [n_attn][ctx][n_head_kv] f16 TurboQuant scales */
static int  g_kv_quant_req = 0;    /* caller preference: 0=fp16, 1=tq2 */
static int  g_kv_quant = 0;        /* effective CPU KV mode after bz_init: 0=fp16, 1=tq2 */
static float *g_ssm;               /* [n_rec][dt_rank][d_state][d_state], s[j*S+i] = S[i][j] */
static float *g_conv;              /* [n_rec][conv_k-1][conv_ch] oldest first */
static float *g_logits;
/* batch work buffers, [BZ_TMAX][width] */
static float *b_x, *b_xn, *b_h, *b_big, *b_z, *b_g, *b_u, *b_o, *b_k, *b_v, *b_al, *b_be, *b_att;
static void *b_q8;
static u32 *b_act_d;
static i8 *b_act_qs;
static float *w_scores, *w_conv;
static i32 *g_ids;
static i64 g_ids_cap;
static u32 *g_cpt;
static u8 *g_word;
static i32 *g_sym;
static u8 *g_frag;

static bz_gpu_hooks_t g_gpu_hooks;
static bz_tier_hooks_t g_tier_hooks;
static int g_eval_err;
static int g_init_ok;
static int g_has_nonresident;

void bonsai_set_gpu_hooks(const bz_gpu_hooks_t *hooks) {
    if (hooks) bz_memcpy(&g_gpu_hooks, hooks, sizeof(g_gpu_hooks));
    else bz_memset(&g_gpu_hooks, 0, sizeof(g_gpu_hooks));
}

void bz_set_gpu_hooks(const bz_gpu_hooks_t *hooks) {
    bonsai_set_gpu_hooks(hooks);
}

void bonsai_set_tier_hooks(const bz_tier_hooks_t *hooks) {
    if (hooks) bz_memcpy(&g_tier_hooks, hooks, sizeof(g_tier_hooks));
    else bz_memset(&g_tier_hooks, 0, sizeof(g_tier_hooks));
}

#define MAX_PROMPT_TOKENS 65536
#define MAX_PROMPT_BYTES  262144

/* session */
static i64 s_pos, s_chat_pos, s_next, s_ngen, s_maxtok = 256, s_need;

/* ------------------------------------------------------------------ GGUF */

typedef struct {
    const u8 *p, *end;
    int bad;
} rd_t;

static u64 rd_u(rd_t *r, int n) {
    if (r->bad || r->p > r->end || n < 0 || (u64)n > (u64)(r->end - r->p)) { r->bad = 1; return 0; }
    u64 v = 0;
    for (int i = 0; i < n; i++) v |= (u64)r->p[i] << (8 * i);
    r->p += n;
    return v;
}
static const u8 *rd_str(rd_t *r, u64 *len) {
    *len = rd_u(r, 8);
    const u8 *s = r->p;
    if (r->bad || r->p > r->end || *len > (u64)(r->end - r->p)) { r->bad = 1; *len = 0; return s; }
    r->p += *len;
    return s;
}
static int type_size(u32 t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}
static void rd_skip(rd_t *r, u32 t) {
    if (r->bad || r->p > r->end) { r->bad = 1; return; }
    if (t == 8) { u64 n; rd_str(r, &n); return; }
    if (t == 9) {
        u32 et = (u32)rd_u(r, 4);
        u64 n = rd_u(r, 8);
        if (r->bad) return;
        if (et == 8) { for (u64 i = 0; i < n && !r->bad; i++) { u64 l; rd_str(r, &l); } }
        else {
            int s = type_size(et);
            if (s == 0 || n > (u64)(r->end - r->p) / (u64)s) r->bad = 1;
            else r->p += n * (u64)s;
        }
        return;
    }
    int s = type_size(t);
    if (!s || (u64)s > (u64)(r->end - r->p)) { r->bad = 1; return; }
    r->p += s;
}
static i64 rd_int(rd_t *r, u32 t) {
    switch (t) {
    case 0: return (u8)rd_u(r, 1);
    case 1: return (i8)rd_u(r, 1);
    case 2: return (u16)rd_u(r, 2);
    case 3: return (int16_t)rd_u(r, 2);
    case 4: return (u32)rd_u(r, 4);
    case 5: return (i32)rd_u(r, 4);
    case 7: return (u8)rd_u(r, 1);
    case 10: case 11: return (i64)rd_u(r, 8);
    default: rd_skip(r, t); return 0;
    }
}
static float rd_f32(rd_t *r, u32 t) {
    if (t == 6) { union { u32 u; float f; } v; v.u = (u32)rd_u(r, 4); return v.f; }
    if (t == 12) { union { u64 u; double d; } v; v.u = rd_u(r, 8); return (float)v.d; }
    return (float)rd_int(r, t);
}

/* tensor table */
#define MAX_TENSORS 1024
typedef struct {
    const u8 *name;
    u64 nlen;
    u32 type, nd;
    u64 ne[4];
    u64 off;
    int folded;
} tinfo_t;
static tinfo_t *g_ti;
static i64 g_nt;

/* model parts */
#define MAX_PARTS 128
static const u8 *g_part_ptr[MAX_PARTS];
static u64 g_part_off[MAX_PARTS + 1];
static i64 g_nparts;

static const u8 *file_ptr(u64 off, u64 n) {
    for (i64 i = 0; i < g_nparts; i++)
        if (off >= g_part_off[i] && off <= g_part_off[i + 1] && n <= g_part_off[i + 1] - off)
            return g_part_ptr[i] + (off - g_part_off[i]);
    return 0;
}

static u64 g_data_start;

static tinfo_t *find_t(const char *name) {
    u64 n = bz_strlen(name);
    for (i64 i = 0; i < g_nt; i++)
        if (g_ti[i].nlen == n && bz_memeq(g_ti[i].name, name, n)) return &g_ti[i];
    return 0;
}

static u64 t_bytes(const tinfo_t *t) {
    u64 n = 1;
    for (u32 i = 0; i < t->nd; i++) {
        if (t->ne[i] != 0 && n > UINT64_MAX / t->ne[i]) return UINT64_MAX;
        n *= t->ne[i];
    }
    if (t->type == TYPE_F32) {
        if (n > UINT64_MAX / 4ULL) return UINT64_MAX;
        return n * 4ULL;
    }
    u64 bb = (u64)blk_bytes(t->type);
    if (bb == 0 || (n / 128ULL) > UINT64_MAX / bb) return UINT64_MAX;
    return (n / 128ULL) * bb;
}

static char g_nbuf[96];
static const char *tname(int il, const char *suffix) {
    /* "blk.<il>.<suffix>" */
    int k = 0;
    const char *b = "blk.";
    while (*b) g_nbuf[k++] = *b++;
    char d[4];
    int nd = 0;
    int v = il;
    do { d[nd++] = (char)('0' + v % 10); v /= 10; } while (v);
    while (nd) g_nbuf[k++] = d[--nd];
    g_nbuf[k++] = '.';
    while (*suffix && k < 94) g_nbuf[k++] = *suffix++;
    g_nbuf[k] = 0;
    return g_nbuf;
}

static int g_err;

static const float *get_f32(const char *name, i64 n) {
    tinfo_t *t = find_t(name);
    if (!t || t->type != TYPE_F32) { g_err = E_TENSOR; return 0; }
    u64 cnt = 1;
    for (u32 i = 0; i < t->nd; i++) {
        if (t->ne[i] != 0 && cnt > UINT64_MAX / t->ne[i]) { g_err = E_SHAPE; return 0; }
        cnt *= t->ne[i];
    }
    if (n < 0 || cnt != (u64)n) { g_err = E_SHAPE; return 0; }
    if (t->off > UINT64_MAX - g_data_start || cnt > UINT64_MAX / 4ULL) { g_err = E_PARTS; return 0; }
    const u8 *p = file_ptr(g_data_start + t->off, cnt * 4ULL);
    if (!p) g_err = E_PARTS;
    return (const float *)p;
}

static wt_t get_w(const char *name, i64 ne0, i64 ne1) {
    wt_t w = { 0, 0, 0, 0, 0 };
    tinfo_t *t = find_t(name);
    if (!t) { g_err = E_TENSOR; return w; }
    if (t->nd != 2 || ne0 <= 0 || ne1 <= 0 || t->ne[0] != (u64)ne0 || t->ne[1] != (u64)ne1) { g_err = E_SHAPE; return w; }
    if (!blk_bytes(t->type) && t->type != TYPE_F32) { g_err = E_FORMAT; return w; }
    if (t->type != TYPE_F32 && ne0 % 128) { g_err = E_SHAPE; return w; }
    if ((t->type == TYPE_Q4_K || t->type == TYPE_Q6_K) && ne0 % 256) { g_err = E_SHAPE; return w; }
    u64 tb = t_bytes(t);
    if (t->off > UINT64_MAX - g_data_start || tb == UINT64_MAX) { g_err = E_PARTS; return w; }
    w.data = file_ptr(g_data_start + t->off, tb);
    if (!w.data) g_err = E_PARTS;
    w.ne0 = ne0; w.ne1 = ne1; w.type = t->type; w.folded = t->folded;
    return w;
}

static const float *get_layer_f32(const char *name, i64 n, u64 *out_off, u64 *min_off, int *nonres) {
    tinfo_t *t = find_t(name);
    if (!t || t->type != TYPE_F32) { g_err = E_TENSOR; return 0; }
    u64 cnt = 1;
    for (u32 i = 0; i < t->nd; i++) {
        if (t->ne[i] != 0 && cnt > UINT64_MAX / t->ne[i]) { g_err = E_SHAPE; return 0; }
        cnt *= t->ne[i];
    }
    if (n < 0 || cnt != (u64)n) { g_err = E_SHAPE; return 0; }
    if (t->off > UINT64_MAX - g_data_start || cnt > UINT64_MAX / 4ULL) { g_err = E_PARTS; return 0; }
    u64 foff = g_data_start + t->off;
    if (out_off) *out_off = foff;
    if (min_off && foff < *min_off) *min_off = foff;
    const u8 *p = file_ptr(foff, cnt * 4ULL);
    if (!p) {
        if (!g_tier_hooks.acquire_layer) g_err = E_PARTS;
        else {
            if (nonres) *nonres = 1;
            g_has_nonresident = 1;
        }
    }
    return (const float *)p;
}

static wt_t get_layer_w(const char *name, i64 ne0, i64 ne1, u64 *out_off, u64 *min_off, int *nonres) {
    wt_t w = { 0, 0, 0, 0, 0 };
    tinfo_t *t = find_t(name);
    if (!t) { g_err = E_TENSOR; return w; }
    if (t->nd != 2 || ne0 <= 0 || ne1 <= 0 || t->ne[0] != (u64)ne0 || t->ne[1] != (u64)ne1) { g_err = E_SHAPE; return w; }
    if (!blk_bytes(t->type) && t->type != TYPE_F32) { g_err = E_FORMAT; return w; }
    if (t->type != TYPE_F32 && ne0 % 128) { g_err = E_SHAPE; return w; }
    if ((t->type == TYPE_Q4_K || t->type == TYPE_Q6_K) && ne0 % 256) { g_err = E_SHAPE; return w; }
    u64 tb = t_bytes(t);
    if (t->off > UINT64_MAX - g_data_start || tb == UINT64_MAX) { g_err = E_PARTS; return w; }
    u64 foff = g_data_start + t->off;
    if (out_off) *out_off = foff;
    if (min_off && foff < *min_off) *min_off = foff;
    w.data = file_ptr(foff, tb);
    if (!w.data) {
        if (!g_tier_hooks.acquire_layer) g_err = E_PARTS;
        else {
            if (nonres) *nonres = 1;
            g_has_nonresident = 1;
        }
    }
    w.ne0 = ne0; w.ne1 = ne1; w.type = t->type; w.folded = t->folded;
    return w;
}

/* ------------------------------------------------------------------ hashing (vocab, merges) */

static u64 h_init(void) { return 1469598103934665603ULL; }
static u64 h_add(u64 h, const u8 *p, u64 n) {
    for (u64 i = 0; i < n; i++) { h ^= p[i]; h *= 1099511628211ULL; }
    return h;
}

static i64 vocab_find(const u8 *s, u64 n) {
    u64 h = h_add(h_init(), s, n);
    for (u32 i = (u32)h & M.vh_mask;; i = (i + 1) & M.vh_mask) {
        u32 e = M.vh[i];
        if (!e) return -1;
        e--;
        if (M.tok_len[e] == n && bz_memeq(M.tok_txt[e], s, n)) return e;
    }
}

/* rank of merge "a b", -1 if none */
static i64 merge_rank(const u8 *a, u64 na, const u8 *b, u64 nb) {
    u64 h = h_add(h_init(), a, na);
    u8 sp = ' ';
    h = h_add(h, &sp, 1);
    h = h_add(h, b, nb);
    for (u32 i = (u32)h & M.mh_mask;; i = (i + 1) & M.mh_mask) {
        u32 e = M.mh[i];
        if (!e) return -1;
        e--;
        if (M.mrg_len[e] == na + 1 + nb && bz_memeq(M.mrg_txt[e], a, na) && M.mrg_txt[e][na] == ' ' &&
            bz_memeq(M.mrg_txt[e] + na + 1, b, nb))
            return e;
    }
}

/* ------------------------------------------------------------------ kernels */

/* one 128-wide activation block, Q8_0 per 32 (llama.cpp quantize_row_q8_0 arithmetic).
 * Two layouts, chosen by the weight format that consumes it (blk_nat):
 *   interleaved (PQ2_0/Q2_0): q[s*32 + b] = x[4b + s], the order the 2-bit unpack produces;
 *       i32 lane L of the dot covers elements 16L..16L+15 -> sv/cv lane L = sub-block L/2.
 *   grouped (PTQ1_0/Q1_0): element 32k + r at q[(r>>3)*32 + 8k + (r&7)], the order dec_ptq1 /
 *       dec_q1 emit; i32 lane L covers sub-block L/2 (r&7 < 4 for even L) -> sv lane L = d[L/2].
 * Both keep each i32 lane inside one Q8_0 sub-block, so one dot core (PQ_DOT) serves all.
 * Every weight code is stored biased by +1 (value = code - 1), so cv = d * sum(q of the lane's
 * elements) removes the bias after the unsigned x signed maddubs. */
typedef struct {
    i8 q[128];
    float sv[8];
    float cv[8];
} __attribute__((aligned(64))) qblk_t;

static void quant_row_ex(const float *x, i64 K, qblk_t *out, int nat, u32 *act_d, i8 *act_qs) {
    for (i64 b = 0; b < K / 128; b++) {
        qblk_t *o = &out[b];
        const float *xb = x + b * 128;
        for (int k = 0; k < 4; k++) {
            const float *xs = xb + k * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float a = xs[j] < 0 ? -xs[j] : xs[j];
                if (a > amax) amax = a;
            }
            float d = amax / 127.0f;
            float id = d != 0.0f ? 1.0f / d : 0.0f;
            int s0 = 0, s1 = 0;
            for (int j = 0; j < 32; j++) {
                int q = f_round(xs[j] * id);
                int e = k * 32 + j;
                if (nat == 2) o->q[e] = (i8)q;
                else if (nat) o->q[(j >> 3) * 32 + 8 * k + (j & 7)] = (i8)q;
                else o->q[(e & 3) * 32 + (e >> 2)] = (i8)q;
                if (act_qs) act_qs[(b * 4 + k) * 32 + j] = (i8)q;
                if ((j & 7) < 4) s0 += q; else s1 += q;
            }
            u16 dh16 = f32_to_f16(d);
            float dh = f16_to_f32(dh16);   /* block_q8_0 keeps d as ggml_half */
            if (act_d) act_d[b * 4 + k] = (u32)dh16;
            if (nat) {
                o->sv[2 * k] = o->sv[2 * k + 1] = dh;
                o->cv[2 * k] = dh * (float)s0;
                o->cv[2 * k + 1] = dh * (float)s1;
            } else {
                o->sv[2 * k] = o->sv[2 * k + 1] = dh;
                o->cv[2 * k] = o->cv[2 * k + 1] = dh * (float)(s0 + s1) * 0.5f;
            }
        }
    }
}

__attribute__((unused)) static inline void quant_row(const float *x, i64 K, qblk_t *out, int nat) {
    quant_row_ex(x, K, out, nat, 0, 0);
}

/* ---- weight decoders for the grouped layout: 128 codes (value + 1) as 4 x 32 bytes -------- */

/* xi = ((u8)(byte * 3^n) * 3) >> 8 on 16-bit lanes (dequantize_row_ptq1_0, ggml-quants.c:2255).
 * mult holds 3^n << 8: the low 16 bits of byte * (3^n << 8) are (u8)(byte * 3^n) << 8, so the
 * mod 256 is free, and mulhi(t, 3) = (t * 3) >> 16 = ((u8)(byte * 3^n) * 3) >> 8. */
#if defined(__x86_64__)
static inline __m256i ptq1_trit16(__m256i v, __m256i mult) {
    return _mm256_mulhi_epu16(_mm256_mullo_epi16(v, mult), _mm256_set1_epi16(3));
}
/* x[j] holds elements 16j..16j+15 (sub-block j/2) as u16; out[s] byte 8k + i = element 32k + 8s + i.
 * packus(a, b) lays bytes as [a.lo128 | b.lo128 | a.hi128 | b.hi128] in 8-byte runs, so a carries
 * sub-blocks 0 and 2, b sub-blocks 1 and 3. */
static inline void group16(const __m256i x[8], __m256i out[4]) {
    out[0] = _mm256_packus_epi16(_mm256_permute2x128_si256(x[0], x[4], 0x20), _mm256_permute2x128_si256(x[2], x[6], 0x20));
    out[1] = _mm256_packus_epi16(_mm256_permute2x128_si256(x[0], x[4], 0x31), _mm256_permute2x128_si256(x[2], x[6], 0x31));
    out[2] = _mm256_packus_epi16(_mm256_permute2x128_si256(x[1], x[5], 0x20), _mm256_permute2x128_si256(x[3], x[7], 0x20));
    out[3] = _mm256_packus_epi16(_mm256_permute2x128_si256(x[1], x[5], 0x31), _mm256_permute2x128_si256(x[3], x[7], 0x31));
}

/* PTQ1_0: element e < 80 is trit e>>4 of qs[e&15]; 80 <= e < 120 is trit (e-80)>>3 of
 * qs[16 + (e&7)]; e >= 120 is trit (e-120)>>1 of qh[e&1] (the CPU stage walk {32,16,8}). */
static inline void dec_ptq1(const u8 *b, __m256i out[4]) {
    const __m256i v0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)b));
    /* bytes 12..27 of the block (stays inside it): qs[16..23] at 4..11, qh[0..1] at 12..13 */
    const __m128i hi = _mm_loadu_si128((const __m128i *)(b + 12));
    const __m256i v56 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(hi, _mm_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11)));
    const __m256i v7 = _mm256_cvtepu8_epi16(_mm_shuffle_epi8(hi, _mm_setr_epi8(4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13)));
    __m256i x[8];
    x[0] = ptq1_trit16(v0, _mm256_set1_epi16(256));
    x[1] = ptq1_trit16(v0, _mm256_set1_epi16(768));
    x[2] = ptq1_trit16(v0, _mm256_set1_epi16(2304));
    x[3] = ptq1_trit16(v0, _mm256_set1_epi16(6912));
    x[4] = ptq1_trit16(v0, _mm256_set1_epi16(20736));
    x[5] = ptq1_trit16(v56, _mm256_setr_epi16(256, 256, 256, 256, 256, 256, 256, 256, 768, 768, 768, 768, 768, 768, 768, 768));
    x[6] = ptq1_trit16(v56, _mm256_setr_epi16(2304, 2304, 2304, 2304, 2304, 2304, 2304, 2304, 6912, 6912, 6912, 6912, 6912, 6912, 6912, 6912));
    x[7] = ptq1_trit16(v7, _mm256_setr_epi16(20736, 20736, 20736, 20736, 20736, 20736, 20736, 20736, 256, 256, 768, 768, 2304, 2304, 6912, 6912));
    group16(x, out);
}

/* Q1_0: bit j of qs (LSB first) -> code 2 (+d) or 0 (-d). out[s] byte 8k + i = element
 * 32k + 8s + i = bit i of qs[4k + s]: one byte shuffle per vector, then a bit test. */
static inline void dec_q1(const u8 *b, __m256i out[4]) {
    const __m256i q = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(b + 2)));
    const __m256i bm = _mm256_set1_epi64x(0x8040201008040201LL);
    const __m256i two = _mm256_set1_epi8(2);
    const __m256i sh0 = _mm256_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4,
                                         8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12);
    const __m256i one = _mm256_set1_epi8(1);
    __m256i sh = sh0;
    for (int k = 0; k < 4; k++) {
        __m256i v = _mm256_shuffle_epi8(q, sh);
        out[k] = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(v, bm), bm), two);
        sh = _mm256_add_epi8(sh, one);
    }
}
#endif

/* scalar decoders (embedding rows, parity tests): value of element e in units of d */
static float blk_d(const u8 *b, u32 type) {
    const u8 *p = type == TYPE_PTQ1_0 ? b + 26 : b;
    return f16_to_f32((u16)(p[0] | (p[1] << 8)));
}
static int blk_code(const u8 *b, u32 type, int e) {
    if (type == TYPE_PTQ1_0) {
        int byte, n;
        if (e < 80) { byte = b[e & 15]; n = e >> 4; }
        else if (e < 120) { byte = b[16 + ((e - 80) & 7)]; n = (e - 80) >> 3; }
        else { byte = b[24 + ((e - 120) & 1)]; n = (e - 120) >> 1; }
        int m = 1;
        for (int i = 0; i < n; i++) m *= 3;
        return ((((byte * m) & 0xFF)) * 3 >> 8) - 1;
    }
    if (type == TYPE_Q1_0) return (b[2 + (e >> 3)] >> (e & 7)) & 1 ? 1 : -1;
    return ((b[2 + e / 4] >> ((e % 4) * 2)) & 3) - 1;   /* PQ2_0 / Q2_0 */
}
static inline void get_scale_min_k4(int j, const u8 *q, u8 *d, u8 *m) {
    if (j < 4) {
        *d = q[j] & 63u;
        *m = q[j + 4] & 63u;
    } else {
        *d = (u8)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        *m = (u8)((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}
static void dequant_row(const u8 *row, u32 type, i64 K, float *x) {
    if (type == TYPE_Q8_0) {   /* ggml dequantize_row_q8_0 */
        for (i64 s = 0; s < K / 32; s++) {
            const u8 *sb = row + s * Q8_SUB;
            const float d = f16_to_f32((u16)(sb[0] | (sb[1] << 8)));
            for (int j = 0; j < 32; j++) x[s * 32 + j] = (float)(i8)sb[2 + j] * d;
        }
        return;
    }
    if (type == TYPE_PTQ2_A32) { /* 40 B / 128 elems: f16 d, f16 dmin, u8 sc_mn[4], u8 qs[32] */
        for (i64 b = 0; b < K / 128; b++) {
            const u8 *wb = row + b * PTQ2_A32_BLK;
            const float d0  = f16_to_f32((u16)(wb[0] | (wb[1] << 8))) * (1.0f / 15.0f);
            const float dm0 = f16_to_f32((u16)(wb[2] | (wb[3] << 8))) * (1.0f / 15.0f);
            const u8 *sc_mn = wb + 4;
            const u8 *qs    = wb + 8;
            for (int s = 0; s < 4; s++) {
                const float sub_d = d0  * (float)(sc_mn[s] & 0x0Fu);
                const float sub_m = dm0 * (float)(sc_mn[s] >> 4);
                float *dst = x + b * 128 + s * 32;
                for (int j = 0; j < 8; j++) {
                    u8 q = qs[s * 8 + j];
                    dst[4 * j + 0] = (float)((q >> 0) & 3u) * sub_d - sub_m;
                    dst[4 * j + 1] = (float)((q >> 2) & 3u) * sub_d - sub_m;
                    dst[4 * j + 2] = (float)((q >> 4) & 3u) * sub_d - sub_m;
                    dst[4 * j + 3] = (float)((q >> 6) & 3u) * sub_d - sub_m;
                }
            }
        }
        return;
    }
    if (type == TYPE_Q4_K) { /* ggml dequantize_row_q4_K: 144 B / 256 elems */
        for (i64 b = 0; b < K / 256; b++) {
            const u8 *blk = row + b * Q4K_BLK;
            const float d    = f16_to_f32((u16)(blk[0] | (blk[1] << 8)));
            const float dmin = f16_to_f32((u16)(blk[2] | (blk[3] << 8)));
            const u8 *sc = blk + 4;
            const u8 *qs = blk + 16;
            for (int g = 0; g < 4; g++) {
                u8 s0, m0, s1, m1;
                get_scale_min_k4(2 * g + 0, sc, &s0, &m0);
                get_scale_min_k4(2 * g + 1, sc, &s1, &m1);
                const float d0 = d * (float)s0, mn0 = dmin * (float)m0;
                const float d1 = d * (float)s1, mn1 = dmin * (float)m1;
                const u8 *qg = qs + g * 32;
                float *dst = x + b * 256 + g * 64;
                for (int l = 0; l < 32; l++) {
                    dst[l]      = d0 * (float)(qg[l] & 0x0Fu) - mn0;
                    dst[l + 32] = d1 * (float)(qg[l] >> 4)    - mn1;
                }
            }
        }
        return;
    }
    if (type == TYPE_Q6_K) { /* ggml dequantize_row_q6_K: 210 B / 256 elems */
        for (i64 b = 0; b < K / 256; b++) {
            const u8 *blk = row + b * Q6K_BLK;
            const u8 *ql = blk;
            const u8 *qh = blk + 128;
            const i8 *sc = (const i8 *)(blk + 192);
            const float d = f16_to_f32((u16)(blk[208] | (blk[209] << 8)));
            for (int half = 0; half < 2; half++) {
                const u8 *qlh = ql + half * 64;
                const u8 *qhh = qh + half * 32;
                const i8 *sch = sc + half * 8;
                float *dst = x + b * 256 + half * 128;
                for (int j = 0; j < 32; j++) {
                    int is = j >> 4;
                    int q1 = (int)((qlh[j]      & 0x0Fu) | (((qhh[j] >> 0) & 3u) << 4)) - 32;
                    int q2 = (int)((qlh[j + 32] & 0x0Fu) | (((qhh[j] >> 2) & 3u) << 4)) - 32;
                    int q3 = (int)((qlh[j]      >> 4)    | (((qhh[j] >> 4) & 3u) << 4)) - 32;
                    int q4 = (int)((qlh[j + 32] >> 4)    | (((qhh[j] >> 6) & 3u) << 4)) - 32;
                    dst[j +  0] = d * (float)(sch[is + 0] * q1);
                    dst[j + 32] = d * (float)(sch[is + 2] * q2);
                    dst[j + 64] = d * (float)(sch[is + 4] * q3);
                    dst[j + 96] = d * (float)(sch[is + 6] * q4);
                }
            }
        }
        return;
    }
    const i64 bs = blk_bytes(type);
    for (i64 b = 0; b < K / 128; b++) {
        const u8 *wb = row + b * bs;
        float d = blk_d(wb, type);
        for (int j = 0; j < 128; j++) x[b * 128 + j] = (float)blk_code(wb, type, j) * d;
    }
}

#if defined(__x86_64__)
static float hsum8(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v), hi = _mm256_extractf128_ps(v, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    return _mm_cvtss_f32(lo);
}

/* out[t*ostride + r] = W[r] . x[t]  for r < M rows, t < T tokens; W is PQ2_0 [K, M] */
static void mm_pq2_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                        i64 r0, i64 r1) {
    const i64 nb = w->ne0 / 128, Mr = w->ne1;
    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);
    (void)Mr;
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * PQ_BLK;
        for (i64 t0 = 0; t0 < T; t0 += 4) {
            i64 nt = T - t0 < 4 ? T - t0 : 4;
            __m256 acc0 = _mm256_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
            const qblk_t *x0 = xq + t0 * xstride;
            for (i64 b = 0; b < nb; b++) {
                const u8 *wb = wr + b * PQ_BLK;
                u16 dh = (u16)(wb[0] | (wb[1] << 8));
                __m256 dw = _mm256_set1_ps(f16_to_f32(dh));
                __m256i v = _mm256_loadu_si256((const __m256i *)(wb + 2));
                __m256i w0 = _mm256_and_si256(v, m3);
                __m256i w1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m3);
                __m256i w2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m3);
                __m256i w3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m3);
#define PQ_DOT(I, ACC)                                                                              \
                {                                                                                   \
                    const qblk_t *xb = x0 + (I) * xstride + b;                                      \
                    __m256i p = _mm256_maddubs_epi16(w0, _mm256_load_si256((const __m256i *)xb->q)); \
                    p = _mm256_add_epi16(p, _mm256_maddubs_epi16(w1, _mm256_load_si256((const __m256i *)(xb->q + 32)))); \
                    p = _mm256_add_epi16(p, _mm256_maddubs_epi16(w2, _mm256_load_si256((const __m256i *)(xb->q + 64)))); \
                    p = _mm256_add_epi16(p, _mm256_maddubs_epi16(w3, _mm256_load_si256((const __m256i *)(xb->q + 96)))); \
                    __m256 f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));                       \
                    f = _mm256_fmsub_ps(f, _mm256_load_ps(xb->sv), _mm256_load_ps(xb->cv));          \
                    ACC = _mm256_fmadd_ps(dw, f, ACC);                                              \
                }
                PQ_DOT(0, acc0);
                if (nt > 1) PQ_DOT(1, acc1);
                if (nt > 2) PQ_DOT(2, acc2);
                if (nt > 3) PQ_DOT(3, acc3);
            }
            out[(t0 + 0) * ostride + r] = hsum8(acc0);
            if (nt > 1) out[(t0 + 1) * ostride + r] = hsum8(acc1);
            if (nt > 2) out[(t0 + 2) * ostride + r] = hsum8(acc2);
            if (nt > 3) out[(t0 + 3) * ostride + r] = hsum8(acc3);
        }
    }
}

/* out[t*ostride + r] = W[r] . x[t], W PTQ1_0 or Q1_0 [K, M], grouped-layout activations.
 * Each weight block is decoded once and dotted against every token of the batch with the
 * same integer core as PQ2_0 (4 maddubs, one madd per 128 weights). */
static void mm_nat_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                        i64 r0, i64 r1) {
    const i64 nb = w->ne0 / 128;
    const int ptq = w->type == TYPE_PTQ1_0;
    const i64 bs = ptq ? PTQ1_BLK : Q1_BLK;
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[BZ_TMAX];
    if (T > BZ_TMAX) T = BZ_TMAX;
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * bs;
        for (i64 t = 0; t < T; t++) acc[t] = _mm256_setzero_ps();
        for (i64 b = 0; b < nb; b++) {
            const u8 *wb = wr + b * bs;
            __m256i c[4];
            u16 dh;
            if (ptq) { dec_ptq1(wb, c); dh = (u16)(wb[26] | (wb[27] << 8)); }
            else { dec_q1(wb, c); dh = (u16)(wb[0] | (wb[1] << 8)); }
            const __m256 dw = _mm256_set1_ps(f16_to_f32(dh));
            for (i64 t = 0; t < T; t++) {
                const qblk_t *xb = xq + t * xstride + b;
                __m256i p = _mm256_maddubs_epi16(c[0], _mm256_load_si256((const __m256i *)xb->q));
                p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c[1], _mm256_load_si256((const __m256i *)(xb->q + 32))));
                p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c[2], _mm256_load_si256((const __m256i *)(xb->q + 64))));
                p = _mm256_add_epi16(p, _mm256_maddubs_epi16(c[3], _mm256_load_si256((const __m256i *)(xb->q + 96))));
                __m256 f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                f = _mm256_fmsub_ps(f, _mm256_load_ps(xb->sv), _mm256_load_ps(xb->cv));
                acc[t] = _mm256_fmadd_ps(dw, f, acc[t]);
            }
        }
        for (i64 t = 0; t < T; t++) out[t * ostride + r] = hsum8(acc[t]);
    }
}
#elif defined(__aarch64__) && defined(__ARM_NEON)
/* Native ARM64 NEON + SDOT (ARMv8.2-A) + I8MM (ARMv8.6-A / Graviton4/5, Spark Grace) kernels.
 * Decodes directly to unbiased int8 weights ({-1,0,+1} or {-1,0,+1,+2} for PQ2_0), eliminating
 * xb->cv bias loads. Uses 4-op 8-bit vmulq_u8 PTQ1_0 unpack (zero widening), 2-row unrolled SDOT
 * for T=1 decode, 2x2 SMMLA (vmmlaq_s32) tiles for T>=2 prefill, and overflow-safe ARMv8.0 NEON
 * fallback on older phones without DOTPROD. */
static inline int32x4_t bz_sdot_s32(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if defined(__ARM_FEATURE_DOTPROD)
    return vdotq_s32(acc, a, b);
#else
    int32x4_t lo = vpaddlq_s16(vmull_s8(vget_low_s8(a), vget_low_s8(b)));
    int32x4_t hi = vpaddlq_s16(vmull_s8(vget_high_s8(a), vget_high_s8(b)));
    return vaddq_s32(acc, vpaddq_s32(lo, hi));
#endif
}

/* (((t * 3) >> 8) - 1) on 16 unsigned bytes in 3 NEON ops: -1 if t<=85, 0 if 86..170, +1 if >=171 */
static inline int8x16_t ptq1_trit_neon(uint8x16_t t) {
    const int8x16_t lo = vreinterpretq_s8_u8(vcleq_u8(t, vdupq_n_u8(85)));
    const int8x16_t hi = vreinterpretq_s8_u8(vcgtq_u8(t, vdupq_n_u8(170)));
    return vsubq_s8(lo, hi);
}

static inline void neon_dec_ptq1(const u8 *b, int8x16_t c_lo[4], int8x16_t c_hi[4]) {
    static const u8 k_idx56[16] = { 4, 5, 6, 7, 8, 9, 10, 11, 4, 5, 6, 7, 8, 9, 10, 11 };
    static const u8 k_idx7[16]  = { 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 12, 13, 12, 13, 12, 13 };
    static const u8 k_m5[16]    = { 1, 1, 1, 1, 1, 1, 1, 1, 3, 3, 3, 3, 3, 3, 3, 3 };
    static const u8 k_m6[16]    = { 9, 9, 9, 9, 9, 9, 9, 9, 27, 27, 27, 27, 27, 27, 27, 27 };
    static const u8 k_m7[16]    = { 81, 81, 81, 81, 81, 81, 81, 81, 1, 1, 3, 3, 9, 9, 27, 27 };

    const uint8x16_t v0  = vld1q_u8(b);
    const uint8x16_t hi  = vld1q_u8(b + 12); /* b[12..27]: qs[16..23] at 4..11, qh[0..1] at 12..13 */
    const uint8x16_t v56 = vqtbl1q_u8(hi, vld1q_u8(k_idx56));
    const uint8x16_t v7  = vqtbl1q_u8(hi, vld1q_u8(k_idx7));

    const int8x16_t x0 = ptq1_trit_neon(v0);
    const int8x16_t x1 = ptq1_trit_neon(vmulq_u8(v0, vdupq_n_u8(3)));
    const int8x16_t x2 = ptq1_trit_neon(vmulq_u8(v0, vdupq_n_u8(9)));
    const int8x16_t x3 = ptq1_trit_neon(vmulq_u8(v0, vdupq_n_u8(27)));
    const int8x16_t x4 = ptq1_trit_neon(vmulq_u8(v0, vdupq_n_u8(81)));
    const int8x16_t x5 = ptq1_trit_neon(vmulq_u8(v56, vld1q_u8(k_m5)));
    const int8x16_t x6 = ptq1_trit_neon(vmulq_u8(v56, vld1q_u8(k_m6)));
    const int8x16_t x7 = ptq1_trit_neon(vmulq_u8(v7,  vld1q_u8(k_m7)));

    c_lo[0] = vcombine_s8(vget_low_s8(x0),  vget_low_s8(x2));
    c_lo[1] = vcombine_s8(vget_high_s8(x0), vget_high_s8(x2));
    c_lo[2] = vcombine_s8(vget_low_s8(x1),  vget_low_s8(x3));
    c_lo[3] = vcombine_s8(vget_high_s8(x1), vget_high_s8(x3));
    c_hi[0] = vcombine_s8(vget_low_s8(x4),  vget_low_s8(x6));
    c_hi[1] = vcombine_s8(vget_high_s8(x4), vget_high_s8(x6));
    c_hi[2] = vcombine_s8(vget_low_s8(x5),  vget_low_s8(x7));
    c_hi[3] = vcombine_s8(vget_high_s8(x5), vget_high_s8(x7));
}

static inline void neon_dec_q1(const u8 *b, int8x16_t c_lo[4], int8x16_t c_hi[4]) {
    static const u8 k_bm[16]    = { 1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128 };
    static const u8 k_sh_lo[16] = { 0, 0, 0, 0, 0, 0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 4 };
    static const u8 k_sh_hi[16] = { 8, 8, 8, 8, 8, 8, 8, 8, 12, 12, 12, 12, 12, 12, 12, 12 };

    const uint8x16_t q    = vld1q_u8(b + 2);
    const uint8x16_t bm   = vld1q_u8(k_bm);
    const int8x16_t  pos1 = vdupq_n_s8(1);
    const int8x16_t  neg1 = vdupq_n_s8(-1);
    const uint8x16_t inc  = vdupq_n_u8(1);
    uint8x16_t sl = vld1q_u8(k_sh_lo);
    uint8x16_t sh = vld1q_u8(k_sh_hi);
    for (int s = 0; s < 4; s++) {
        c_lo[s] = vbslq_s8(vtstq_u8(vqtbl1q_u8(q, sl), bm), pos1, neg1);
        c_hi[s] = vbslq_s8(vtstq_u8(vqtbl1q_u8(q, sh), bm), pos1, neg1);
        sl = vaddq_u8(sl, inc);
        sh = vaddq_u8(sh, inc);
    }
}

static inline void neon_dec_pq2(const u8 *b, int8x16_t c_lo[4], int8x16_t c_hi[4]) {
    const uint8x16_t m3  = vdupq_n_u8(3);
    const int8x16_t  one = vdupq_n_s8(1);
    const uint8x16_t vlo = vld1q_u8(b + 2);
    const uint8x16_t vhi = vld1q_u8(b + 18);
    c_lo[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vlo, m3)), one);
    c_lo[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vlo, 2), m3)), one);
    c_lo[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vlo, 4), m3)), one);
    c_lo[3] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vlo, 6)), one);
    c_hi[0] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vhi, m3)), one);
    c_hi[1] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vhi, 2), m3)), one);
    c_hi[2] = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(vshrq_n_u8(vhi, 4), m3)), one);
    c_hi[3] = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(vhi, 6)), one);
}

static inline void neon_dec_blk(const u8 *wb, u32 type, int8x16_t c_lo[4], int8x16_t c_hi[4], float *dw) {
    if (type == TYPE_PTQ1_0) {
        neon_dec_ptq1(wb, c_lo, c_hi);
        *dw = f16_to_f32((u16)(wb[26] | ((u16)wb[27] << 8)));
    } else if (type == TYPE_Q1_0) {
        neon_dec_q1(wb, c_lo, c_hi);
        *dw = f16_to_f32((u16)(wb[0] | ((u16)wb[1] << 8)));
    } else {
        neon_dec_pq2(wb, c_lo, c_hi);
        *dw = f16_to_f32((u16)(wb[0] | ((u16)wb[1] << 8)));
    }
}

static inline void neon_dot_blk_sdot(const int8x16_t c_lo[4], const int8x16_t c_hi[4], float32x4_t dw,
                                     const qblk_t *xb, float32x4_t *acc_lo, float32x4_t *acc_hi) {
    int32x4_t dlo = bz_sdot_s32(vdupq_n_s32(0), c_lo[0], vld1q_s8(xb->q));
    int32x4_t dhi = bz_sdot_s32(vdupq_n_s32(0), c_hi[0], vld1q_s8(xb->q + 16));
    dlo = bz_sdot_s32(dlo, c_lo[1], vld1q_s8(xb->q + 32));
    dhi = bz_sdot_s32(dhi, c_hi[1], vld1q_s8(xb->q + 48));
    dlo = bz_sdot_s32(dlo, c_lo[2], vld1q_s8(xb->q + 64));
    dhi = bz_sdot_s32(dhi, c_hi[2], vld1q_s8(xb->q + 80));
    dlo = bz_sdot_s32(dlo, c_lo[3], vld1q_s8(xb->q + 96));
    dhi = bz_sdot_s32(dhi, c_hi[3], vld1q_s8(xb->q + 112));
    *acc_lo = vfmaq_f32(*acc_lo, dw, vmulq_f32(vcvtq_f32_s32(dlo), vld1q_f32(xb->sv)));
    *acc_hi = vfmaq_f32(*acc_hi, dw, vmulq_f32(vcvtq_f32_s32(dhi), vld1q_f32(xb->sv + 4)));
}

#if defined(__ARM_FEATURE_MATMUL_INT8)
static inline void neon_dot_blk2x2_i8mm(const int8x16_t a0[4], const int8x16_t a1[4],
                                        const int8x16_t a2[4], const int8x16_t a3[4],
                                        float32x4_t dw_pair, const qblk_t *x0, const qblk_t *x1,
                                        float32x4_t *acc_pair) {
    int32x4_t k0 = vdupq_n_s32(0), k1 = vdupq_n_s32(0), k2 = vdupq_n_s32(0), k3 = vdupq_n_s32(0);
    for (int s = 0; s < 4; s++) {
        const i8 *p0 = x0->q + s * 32;
        const i8 *p1 = x1->q + s * 32;
        k0 = vmmlaq_s32(k0, a0[s], vcombine_s8(vld1_s8(p0),      vld1_s8(p1)));
        k1 = vmmlaq_s32(k1, a1[s], vcombine_s8(vld1_s8(p0 + 8),  vld1_s8(p1 + 8)));
        k2 = vmmlaq_s32(k2, a2[s], vcombine_s8(vld1_s8(p0 + 16), vld1_s8(p1 + 16)));
        k3 = vmmlaq_s32(k3, a3[s], vcombine_s8(vld1_s8(p0 + 24), vld1_s8(p1 + 24)));
    }
    const float32x2_t sv0 = { x0->sv[0], x1->sv[0] };
    const float32x2_t sv1 = { x0->sv[2], x1->sv[2] };
    const float32x2_t sv2 = { x0->sv[4], x1->sv[4] };
    const float32x2_t sv3 = { x0->sv[6], x1->sv[6] };
    float32x4_t f = vmulq_f32(vcvtq_f32_s32(k0), vcombine_f32(sv0, sv0));
    f = vfmaq_f32(f, vcvtq_f32_s32(k1), vcombine_f32(sv1, sv1));
    f = vfmaq_f32(f, vcvtq_f32_s32(k2), vcombine_f32(sv2, sv2));
    f = vfmaq_f32(f, vcvtq_f32_s32(k3), vcombine_f32(sv3, sv3));
    *acc_pair = vfmaq_f32(*acc_pair, dw_pair, f);
}
#endif

static void mm_ternary_rows_neon(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out,
                                 i64 ostride, i64 r0, i64 r1) {
    const i64 nb = w->ne0 / 128;
    const u32 type = w->type;
    const i64 bs = blk_bytes(type);
    if (T > BZ_TMAX) T = BZ_TMAX;

    if (T == 1) {
        i64 r = r0;
        for (; r + 1 < r1; r += 2) {
            const u8 *wr0 = w->data + r * nb * bs;
            const u8 *wr1 = wr0 + nb * bs;
            float32x4_t a0l = vdupq_n_f32(0.0f), a0h = vdupq_n_f32(0.0f);
            float32x4_t a1l = vdupq_n_f32(0.0f), a1h = vdupq_n_f32(0.0f);
            for (i64 b = 0; b < nb; b++) {
                if (b + 2 < nb) {
                    __builtin_prefetch(wr0 + (b + 2) * bs, 0, 3);
                    __builtin_prefetch(wr1 + (b + 2) * bs, 0, 3);
                }
                const qblk_t *xb = xq + b;
                int8x16_t c_lo[4], c_hi[4];
                float dw;
                neon_dec_blk(wr0 + b * bs, type, c_lo, c_hi, &dw);
                neon_dot_blk_sdot(c_lo, c_hi, vdupq_n_f32(dw), xb, &a0l, &a0h);
                neon_dec_blk(wr1 + b * bs, type, c_lo, c_hi, &dw);
                neon_dot_blk_sdot(c_lo, c_hi, vdupq_n_f32(dw), xb, &a1l, &a1h);
            }
            out[r]     = vaddvq_f32(vaddq_f32(a0l, a0h));
            out[r + 1] = vaddvq_f32(vaddq_f32(a1l, a1h));
        }
        for (; r < r1; r++) {
            const u8 *wr = w->data + r * nb * bs;
            float32x4_t al = vdupq_n_f32(0.0f), ah = vdupq_n_f32(0.0f);
            for (i64 b = 0; b < nb; b++) {
                if (b + 2 < nb) __builtin_prefetch(wr + (b + 2) * bs, 0, 3);
                int8x16_t c_lo[4], c_hi[4];
                float dw;
                neon_dec_blk(wr + b * bs, type, c_lo, c_hi, &dw);
                neon_dot_blk_sdot(c_lo, c_hi, vdupq_n_f32(dw), xq + b, &al, &ah);
            }
            out[r] = vaddvq_f32(vaddq_f32(al, ah));
        }
        return;
    }

    i64 r = r0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    const i64 n_pairs = T >> 1;
    const int has_tail_t = (int)(T & 1);
    for (; r + 1 < r1; r += 2) {
        const u8 *wr0 = w->data + r * nb * bs;
        const u8 *wr1 = wr0 + nb * bs;
        float32x4_t acc_p[BZ_TMAX / 2];
        float32x4_t tail0l = vdupq_n_f32(0.0f), tail0h = vdupq_n_f32(0.0f);
        float32x4_t tail1l = vdupq_n_f32(0.0f), tail1h = vdupq_n_f32(0.0f);
        for (i64 tp = 0; tp < n_pairs; tp++) acc_p[tp] = vdupq_n_f32(0.0f);
        for (i64 b = 0; b < nb; b++) {
            if (b + 2 < nb) {
                __builtin_prefetch(wr0 + (b + 2) * bs, 0, 3);
                __builtin_prefetch(wr1 + (b + 2) * bs, 0, 3);
            }
            int8x16_t c0_lo[4], c0_hi[4], c1_lo[4], c1_hi[4];
            float dw0, dw1;
            neon_dec_blk(wr0 + b * bs, type, c0_lo, c0_hi, &dw0);
            neon_dec_blk(wr1 + b * bs, type, c1_lo, c1_hi, &dw1);
            int8x16_t a0[4], a1[4], a2[4], a3[4];
            for (int s = 0; s < 4; s++) {
                a0[s] = vcombine_s8(vget_low_s8(c0_lo[s]),  vget_low_s8(c1_lo[s]));
                a1[s] = vcombine_s8(vget_high_s8(c0_lo[s]), vget_high_s8(c1_lo[s]));
                a2[s] = vcombine_s8(vget_low_s8(c0_hi[s]),  vget_low_s8(c1_hi[s]));
                a3[s] = vcombine_s8(vget_high_s8(c0_hi[s]), vget_high_s8(c1_hi[s]));
            }
            const float32x4_t dw_pair = { dw0, dw0, dw1, dw1 };
            for (i64 tp = 0; tp < n_pairs; tp++) {
                const qblk_t *x0 = xq + (2 * tp) * xstride + b;
                const qblk_t *x1 = x0 + xstride;
                neon_dot_blk2x2_i8mm(a0, a1, a2, a3, dw_pair, x0, x1, &acc_p[tp]);
            }
            if (has_tail_t) {
                const qblk_t *xt = xq + (T - 1) * xstride + b;
                neon_dot_blk_sdot(c0_lo, c0_hi, vdupq_n_f32(dw0), xt, &tail0l, &tail0h);
                neon_dot_blk_sdot(c1_lo, c1_hi, vdupq_n_f32(dw1), xt, &tail1l, &tail1h);
            }
        }
        for (i64 tp = 0; tp < n_pairs; tp++) {
            out[(2 * tp + 0) * ostride + r]     = vgetq_lane_f32(acc_p[tp], 0);
            out[(2 * tp + 1) * ostride + r]     = vgetq_lane_f32(acc_p[tp], 1);
            out[(2 * tp + 0) * ostride + r + 1] = vgetq_lane_f32(acc_p[tp], 2);
            out[(2 * tp + 1) * ostride + r + 1] = vgetq_lane_f32(acc_p[tp], 3);
        }
        if (has_tail_t) {
            out[(T - 1) * ostride + r]     = vaddvq_f32(vaddq_f32(tail0l, tail0h));
            out[(T - 1) * ostride + r + 1] = vaddvq_f32(vaddq_f32(tail1l, tail1h));
        }
    }
#endif
    for (; r < r1; r++) {
        const u8 *wr = w->data + r * nb * bs;
        float32x4_t al[BZ_TMAX], ah[BZ_TMAX];
        for (i64 t = 0; t < T; t++) { al[t] = vdupq_n_f32(0.0f); ah[t] = vdupq_n_f32(0.0f); }
        for (i64 b = 0; b < nb; b++) {
            if (b + 2 < nb) __builtin_prefetch(wr + (b + 2) * bs, 0, 3);
            int8x16_t c_lo[4], c_hi[4];
            float dw;
            neon_dec_blk(wr + b * bs, type, c_lo, c_hi, &dw);
            const float32x4_t dwv = vdupq_n_f32(dw);
            for (i64 t = 0; t < T; t++)
                neon_dot_blk_sdot(c_lo, c_hi, dwv, xq + t * xstride + b, &al[t], &ah[t]);
        }
        for (i64 t = 0; t < T; t++) out[t * ostride + r] = vaddvq_f32(vaddq_f32(al[t], ah[t]));
    }
}

static void mm_pq2_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                        i64 r0, i64 r1) {
    mm_ternary_rows_neon(w, xq, xstride, T, out, ostride, r0, r1);
}

static void mm_nat_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                        i64 r0, i64 r1) {
    mm_ternary_rows_neon(w, xq, xstride, T, out, ostride, r0, r1);
}
#else
static void mm_pq2_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                        i64 r0, i64 r1) {
    const i64 nb = w->ne0 / 128;
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * PQ_BLK;
        for (i64 t = 0; t < T; t++) {
            float acc = 0.0f;
            for (i64 b = 0; b < nb; b++) {
                const u8 *wb = wr + b * PQ_BLK;
                float dw = f16_to_f32((u16)(wb[0] | (wb[1] << 8)));
                const qblk_t *xb = xq + t * xstride + b;
                float s = 0.0f;
                for (int g = 0; g < 8; g++) {
                    int dot = 0;
                    for (int k = 0; k < 4; k++) {
                        int j = g * 4 + k;
                        u8 byte = wb[2 + j];
                        dot += ((byte >> 0) & 3) * (int)xb->q[j]
                             + ((byte >> 2) & 3) * (int)xb->q[32 + j]
                             + ((byte >> 4) & 3) * (int)xb->q[64 + j]
                             + ((byte >> 6) & 3) * (int)xb->q[96 + j];
                    }
                    s += (float)dot * xb->sv[g] - xb->cv[g];
                }
                acc += dw * s;
            }
            out[t * ostride + r] = acc;
        }
    }
}
static void mm_nat_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                        i64 r0, i64 r1) {
    const i64 nb = w->ne0 / 128;
    const i64 bs = blk_bytes(w->type);
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * bs;
        for (i64 t = 0; t < T; t++) {
            float acc = 0.0f;
            for (i64 b = 0; b < nb; b++) {
                const u8 *wb = wr + b * bs;
                float dw = blk_d(wb, w->type);
                const qblk_t *xb = xq + t * xstride + b;
                float s = 0.0f;
                for (int g = 0; g < 8; g++) {
                    int dot = 0;
                    const int ebase = (g >> 1) * 32 + (g & 1) * 4;
                    for (int k = 0; k < 4; k++) {
                        int j = g * 4 + k;
                        dot += (blk_code(wb, w->type, ebase +      k) + 1) * (int)xb->q[j]
                             + (blk_code(wb, w->type, ebase +  8 + k) + 1) * (int)xb->q[32 + j]
                             + (blk_code(wb, w->type, ebase + 16 + k) + 1) * (int)xb->q[64 + j]
                             + (blk_code(wb, w->type, ebase + 24 + k) + 1) * (int)xb->q[96 + j];
                    }
                    s += (float)dot * xb->sv[g] - xb->cv[g];
                }
                acc += dw * s;
            }
            out[t * ostride + r] = acc;
        }
    }
}
#endif

/* out[t*ostride + r] = W[r] . x[t], W Q8_0 [K, M] (signed int8, no code bias), natural-layout
 * activations (blk_nat 2): per 32-weight sub-block s, dw[s] * dx[s] * sum(w_i * x_i), the
 * llama.cpp vec_dot_q8_0_q8_0 arithmetic. sv[2k] holds the activation sub-block scale dx[k]. */
static void mm_q8_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                       i64 r0, i64 r1) {
    const i64 nb = w->ne0 / 128;
#if defined(__x86_64__)
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc[BZ_TMAX];
    if (T > BZ_TMAX) T = BZ_TMAX;
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * Q8_BLK;
        for (i64 t = 0; t < T; t++) acc[t] = _mm256_setzero_ps();
        for (i64 b = 0; b < nb; b++) {
            const u8 *wb = wr + b * Q8_BLK;
            __m256i wa[4], ws[4];
            float dw[4];
            for (int k = 0; k < 4; k++) {
                const u8 *sb = wb + k * Q8_SUB;
                dw[k] = f16_to_f32((u16)(sb[0] | (sb[1] << 8)));
                ws[k] = _mm256_loadu_si256((const __m256i *)(sb + 2));
                wa[k] = _mm256_sign_epi8(ws[k], ws[k]);   /* |w|, -128 -> 0x80 = 128 unsigned */
            }
            for (i64 t = 0; t < T; t++) {
                const qblk_t *xb = xq + t * xstride + b;
                for (int k = 0; k < 4; k++) {
                    __m256i xv = _mm256_load_si256((const __m256i *)(xb->q + 32 * k));
                    __m256i p = _mm256_maddubs_epi16(wa[k], _mm256_sign_epi8(xv, ws[k]));
                    __m256 f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw[k] * xb->sv[2 * k]), f, acc[t]);
                }
            }
        }
        for (i64 t = 0; t < T; t++) out[t * ostride + r] = hsum8(acc[t]);
    }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    if (T > BZ_TMAX) T = BZ_TMAX;
    i64 r = r0;
#if defined(__ARM_FEATURE_MATMUL_INT8)
    if (T >= 2) {
        const i64 n_pairs = T >> 1;
        const int has_tail_t = (int)(T & 1);
        for (; r + 1 < r1; r += 2) {
            const u8 *wr0 = w->data + r * nb * Q8_BLK;
            const u8 *wr1 = wr0 + nb * Q8_BLK;
            float32x4_t acc_p[BZ_TMAX / 2];
            float32x4_t tail0 = vdupq_n_f32(0.0f), tail1 = vdupq_n_f32(0.0f);
            for (i64 tp = 0; tp < n_pairs; tp++) acc_p[tp] = vdupq_n_f32(0.0f);
            for (i64 b = 0; b < nb; b++) {
                const u8 *wb0 = wr0 + b * Q8_BLK;
                const u8 *wb1 = wr1 + b * Q8_BLK;
                if (b + 1 < nb) {
                    __builtin_prefetch(wb0 + Q8_BLK, 0, 3);
                    __builtin_prefetch(wb1 + Q8_BLK, 0, 3);
                }
                for (int k = 0; k < 4; k++) {
                    const u8 *sb0 = wb0 + k * Q8_SUB;
                    const u8 *sb1 = wb1 + k * Q8_SUB;
                    const float dw0 = f16_to_f32((u16)(sb0[0] | ((u16)sb0[1] << 8)));
                    const float dw1 = f16_to_f32((u16)(sb1[0] | ((u16)sb1[1] << 8)));
                    const i8 *w0p = (const i8 *)(sb0 + 2);
                    const i8 *w1p = (const i8 *)(sb1 + 2);
                    const int8x16_t a0 = vcombine_s8(vld1_s8(w0p),      vld1_s8(w1p));
                    const int8x16_t a1 = vcombine_s8(vld1_s8(w0p + 8),  vld1_s8(w1p + 8));
                    const int8x16_t a2 = vcombine_s8(vld1_s8(w0p + 16), vld1_s8(w1p + 16));
                    const int8x16_t a3 = vcombine_s8(vld1_s8(w0p + 24), vld1_s8(w1p + 24));
                    for (i64 tp = 0; tp < n_pairs; tp++) {
                        const qblk_t *x0 = xq + (2 * tp) * xstride + b;
                        const qblk_t *x1 = x0 + xstride;
                        const i8 *q0 = x0->q + 32 * k;
                        const i8 *q1 = x1->q + 32 * k;
                        int32x4_t d = vmmlaq_s32(vdupq_n_s32(0), a0, vcombine_s8(vld1_s8(q0),      vld1_s8(q1)));
                        d = vmmlaq_s32(d, a1, vcombine_s8(vld1_s8(q0 + 8),  vld1_s8(q1 + 8)));
                        d = vmmlaq_s32(d, a2, vcombine_s8(vld1_s8(q0 + 16), vld1_s8(q1 + 16)));
                        d = vmmlaq_s32(d, a3, vcombine_s8(vld1_s8(q0 + 24), vld1_s8(q1 + 24)));
                        const float32x4_t sc = { dw0 * x0->sv[2 * k], dw0 * x1->sv[2 * k],
                                                 dw1 * x0->sv[2 * k], dw1 * x1->sv[2 * k] };
                        acc_p[tp] = vfmaq_f32(acc_p[tp], sc, vcvtq_f32_s32(d));
                    }
                    if (has_tail_t) {
                        const qblk_t *xt = xq + (T - 1) * xstride + b;
                        const int8x16_t xl = vld1q_s8(xt->q + 32 * k);
                        const int8x16_t xh = vld1q_s8(xt->q + 32 * k + 16);
                        int32x4_t d0 = bz_sdot_s32(bz_sdot_s32(vdupq_n_s32(0), vld1q_s8(w0p), xl), vld1q_s8(w0p + 16), xh);
                        int32x4_t d1 = bz_sdot_s32(bz_sdot_s32(vdupq_n_s32(0), vld1q_s8(w1p), xl), vld1q_s8(w1p + 16), xh);
                        tail0 = vfmaq_f32(tail0, vdupq_n_f32(dw0 * xt->sv[2 * k]), vcvtq_f32_s32(d0));
                        tail1 = vfmaq_f32(tail1, vdupq_n_f32(dw1 * xt->sv[2 * k]), vcvtq_f32_s32(d1));
                    }
                }
            }
            for (i64 tp = 0; tp < n_pairs; tp++) {
                out[(2 * tp + 0) * ostride + r]     = vgetq_lane_f32(acc_p[tp], 0);
                out[(2 * tp + 1) * ostride + r]     = vgetq_lane_f32(acc_p[tp], 1);
                out[(2 * tp + 0) * ostride + r + 1] = vgetq_lane_f32(acc_p[tp], 2);
                out[(2 * tp + 1) * ostride + r + 1] = vgetq_lane_f32(acc_p[tp], 3);
            }
            if (has_tail_t) {
                out[(T - 1) * ostride + r]     = vaddvq_f32(tail0);
                out[(T - 1) * ostride + r + 1] = vaddvq_f32(tail1);
            }
        }
    }
#endif
    for (; r < r1; r++) {
        const u8 *wr = w->data + r * nb * Q8_BLK;
        float32x4_t acc[BZ_TMAX];
        for (i64 t = 0; t < T; t++) acc[t] = vdupq_n_f32(0.0f);
        for (i64 b = 0; b < nb; b++) {
            const u8 *wb = wr + b * Q8_BLK;
            if (b + 1 < nb) __builtin_prefetch(wb + Q8_BLK, 0, 3);
            int8x16_t w0[4], w1[4];
            float dw[4];
            for (int k = 0; k < 4; k++) {
                const u8 *sb = wb + k * Q8_SUB;
                dw[k] = f16_to_f32((u16)(sb[0] | ((u16)sb[1] << 8)));
                w0[k] = vld1q_s8((const i8 *)(sb + 2));
                w1[k] = vld1q_s8((const i8 *)(sb + 18));
            }
            float32x4_t vdw = vld1q_f32(dw);
            for (i64 t = 0; t < T; t++) {
                const qblk_t *xb = xq + t * xstride + b;
                int32x4_t s[4];
                for (int k = 0; k < 4; k++) {
                    s[k] = bz_sdot_s32(
                        bz_sdot_s32(vdupq_n_s32(0), w0[k], vld1q_s8(xb->q + 32 * k)),
                        w1[k], vld1q_s8(xb->q + 32 * k + 16));
                }
                int32x4_t sums = vpaddq_s32(vpaddq_s32(s[0], s[1]), vpaddq_s32(s[2], s[3]));
                float dx[4] = { xb->sv[0], xb->sv[2], xb->sv[4], xb->sv[6] };
                acc[t] = vfmaq_f32(acc[t], vcvtq_f32_s32(sums), vmulq_f32(vdw, vld1q_f32(dx)));
            }
        }
        for (i64 t = 0; t < T; t++) out[t * ostride + r] = vaddvq_f32(acc[t]);
    }
#else
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * Q8_BLK;
        for (i64 t = 0; t < T; t++) {
            float acc = 0.0f;
            for (i64 b = 0; b < nb; b++) {
                const qblk_t *xb = xq + t * xstride + b;
                for (int k = 0; k < 4; k++) {
                    const u8 *sb = wr + b * Q8_BLK + k * Q8_SUB;
                    int dot = 0;
                    for (int j = 0; j < 32; j++) dot += (int)(i8)sb[2 + j] * (int)xb->q[32 * k + j];
                    acc += f16_to_f32((u16)(sb[0] | (sb[1] << 8))) * xb->sv[2 * k] * (float)dot;
                }
            }
            out[t * ostride + r] = acc;
        }
    }
#endif
}

/* out[t*ostride + r] = W[r] . x[t], W PTQ2_A32 [K, M] (40 B / 128 elems), natural Q8_0 acts (blk_nat 2) */
static void mm_ptq2_a32_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                             i64 r0, i64 r1) {
    const i64 nb = w->ne0 / 128;
#if defined(__x86_64__) && !defined(BZ_FORCE_SCALAR)
    const __m256i m3   = _mm256_set1_epi8(3);
    const __m256i ones = _mm256_set1_epi16(1);
    if (T > BZ_TMAX) T = BZ_TMAX;
    if (T == 1) {
        for (i64 r = r0; r < r1; r++) {
            const u8 *wr = w->data + r * nb * PTQ2_A32_BLK;
            __m256 acc0 = _mm256_setzero_ps();
            float macc0 = 0.0f;
            for (i64 b = 0; b < nb; b++) {
                const u8 *wb = wr + b * PTQ2_A32_BLK;
                if (b + 4 < nb) __builtin_prefetch(wb + 4 * PTQ2_A32_BLK, 0, 3);
                const float d0  = f16_to_f32((u16)(wb[0] | (wb[1] << 8))) * (1.0f / 15.0f);
                const float dm0 = f16_to_f32((u16)(wb[2] | (wb[3] << 8))) * (1.0f / 15.0f);
                const u8 *sc_mn = wb + 4;
                const __m256i v = _mm256_loadu_si256((const __m256i *)(wb + 8));
                const __m256i c0 = _mm256_and_si256(v, m3);
                const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m3);
                const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m3);
                const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m3);
                const __m256i e01_lo = _mm256_unpacklo_epi8(c0, c1);
                const __m256i e23_lo = _mm256_unpacklo_epi8(c2, c3);
                const __m256i e01_hi = _mm256_unpackhi_epi8(c0, c1);
                const __m256i e23_hi = _mm256_unpackhi_epi8(c2, c3);
                const __m256i u0 = _mm256_unpacklo_epi16(e01_lo, e23_lo);
                const __m256i u1 = _mm256_unpackhi_epi16(e01_lo, e23_lo);
                const __m256i u2 = _mm256_unpacklo_epi16(e01_hi, e23_hi);
                const __m256i u3 = _mm256_unpackhi_epi16(e01_hi, e23_hi);
                __m256i ws[4];
                ws[0] = _mm256_permute2x128_si256(u0, u1, 0x20);
                ws[1] = _mm256_permute2x128_si256(u2, u3, 0x20);
                ws[2] = _mm256_permute2x128_si256(u0, u1, 0x31);
                ws[3] = _mm256_permute2x128_si256(u2, u3, 0x31);
                const qblk_t *xb = xq + b;
                for (int s = 0; s < 4; s++) {
                    const float sub_d = d0  * (float)(sc_mn[s] & 0x0Fu);
                    const float sub_m = dm0 * (float)(sc_mn[s] >> 4);
                    __m256i p = _mm256_maddubs_epi16(ws[s], _mm256_load_si256((const __m256i *)(xb->q + 32 * s)));
                    __m256  f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps(sub_d * xb->sv[2 * s]), f, acc0);
                    macc0 += sub_m * (xb->cv[2 * s] + xb->cv[2 * s + 1]);
                }
            }
            out[r] = hsum8(acc0) - macc0;
        }
        return;
    }
    __m256 acc[BZ_TMAX];
    float macc[BZ_TMAX];
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * PTQ2_A32_BLK;
        for (i64 t = 0; t < T; t++) {
            acc[t]  = _mm256_setzero_ps();
            macc[t] = 0.0f;
        }
        for (i64 b = 0; b < nb; b++) {
            const u8 *wb = wr + b * PTQ2_A32_BLK;
            const float d0  = f16_to_f32((u16)(wb[0] | (wb[1] << 8))) * (1.0f / 15.0f);
            const float dm0 = f16_to_f32((u16)(wb[2] | (wb[3] << 8))) * (1.0f / 15.0f);
            const u8 *sc_mn = wb + 4;
            float sub_d[4], sub_m[4];
            for (int s = 0; s < 4; s++) {
                sub_d[s] = d0  * (float)(sc_mn[s] & 0x0Fu);
                sub_m[s] = dm0 * (float)(sc_mn[s] >> 4);
            }
            const __m256i v = _mm256_loadu_si256((const __m256i *)(wb + 8));
            const __m256i c0 = _mm256_and_si256(v, m3);
            const __m256i c1 = _mm256_and_si256(_mm256_srli_epi16(v, 2), m3);
            const __m256i c2 = _mm256_and_si256(_mm256_srli_epi16(v, 4), m3);
            const __m256i c3 = _mm256_and_si256(_mm256_srli_epi16(v, 6), m3);
            const __m256i e01_lo = _mm256_unpacklo_epi8(c0, c1);
            const __m256i e23_lo = _mm256_unpacklo_epi8(c2, c3);
            const __m256i e01_hi = _mm256_unpackhi_epi8(c0, c1);
            const __m256i e23_hi = _mm256_unpackhi_epi8(c2, c3);
            const __m256i u0 = _mm256_unpacklo_epi16(e01_lo, e23_lo);
            const __m256i u1 = _mm256_unpackhi_epi16(e01_lo, e23_lo);
            const __m256i u2 = _mm256_unpacklo_epi16(e01_hi, e23_hi);
            const __m256i u3 = _mm256_unpackhi_epi16(e01_hi, e23_hi);
            __m256i ws[4];
            ws[0] = _mm256_permute2x128_si256(u0, u1, 0x20);
            ws[1] = _mm256_permute2x128_si256(u2, u3, 0x20);
            ws[2] = _mm256_permute2x128_si256(u0, u1, 0x31);
            ws[3] = _mm256_permute2x128_si256(u2, u3, 0x31);
            for (i64 t = 0; t < T; t++) {
                const qblk_t *xb = xq + t * xstride + b;
                for (int s = 0; s < 4; s++) {
                    __m256i p = _mm256_maddubs_epi16(ws[s], _mm256_load_si256((const __m256i *)(xb->q + 32 * s)));
                    __m256  f = _mm256_cvtepi32_ps(_mm256_madd_epi16(p, ones));
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(sub_d[s] * xb->sv[2 * s]), f, acc[t]);
                    macc[t] += sub_m[s] * (xb->cv[2 * s] + xb->cv[2 * s + 1]);
                }
            }
        }
        for (i64 t = 0; t < T; t++) out[t * ostride + r] = hsum8(acc[t]) - macc[t];
    }
#else
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb * PTQ2_A32_BLK;
        for (i64 t = 0; t < T; t++) {
            float acc = 0.0f;
            for (i64 b = 0; b < nb; b++) {
                const u8 *wb = wr + b * PTQ2_A32_BLK;
                const float d0  = f16_to_f32((u16)(wb[0] | (wb[1] << 8))) * (1.0f / 15.0f);
                const float dm0 = f16_to_f32((u16)(wb[2] | (wb[3] << 8))) * (1.0f / 15.0f);
                const u8 *sc_mn = wb + 4;
                const u8 *qs    = wb + 8;
                const qblk_t *xb = xq + t * xstride + b;
                for (int s = 0; s < 4; s++) {
                    const float sub_d = d0  * (float)(sc_mn[s] & 0x0Fu);
                    const float sub_m = dm0 * (float)(sc_mn[s] >> 4);
                    const i8 *xp = xb->q + s * 32;
                    int dot = 0, qsum = 0;
                    for (int j = 0; j < 8; j++) {
                        u8 q = qs[s * 8 + j];
                        int x0 = xp[4 * j + 0], x1 = xp[4 * j + 1], x2 = xp[4 * j + 2], x3 = xp[4 * j + 3];
                        dot  += (int)((q >> 0) & 3u) * x0 + (int)((q >> 2) & 3u) * x1
                              + (int)((q >> 4) & 3u) * x2 + (int)((q >> 6) & 3u) * x3;
                        qsum += x0 + x1 + x2 + x3;
                    }
                    acc += xb->sv[2 * s] * (sub_d * (float)dot - sub_m * (float)qsum);
                }
            }
            out[t * ostride + r] = acc;
        }
    }
#endif
}

/* out[t*ostride + r] = W[r] . x[t], W Q4_K [K, M] (144 B / 256 elems), natural Q8_0 acts (blk_nat 2) */
static void mm_q4k_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                        i64 r0, i64 r1) {
    const i64 nb256 = w->ne0 / 256;
#if defined(__x86_64__) && !defined(BZ_FORCE_SCALAR)
    const __m256i m0f  = _mm256_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    if (T > BZ_TMAX) T = BZ_TMAX;
    if (T == 1) {
        for (i64 r = r0; r < r1; r++) {
            const u8 *wr = w->data + r * nb256 * Q4K_BLK;
            __m256 acc0 = _mm256_setzero_ps();
            float macc0 = 0.0f;
            for (i64 b = 0; b < nb256; b++) {
                const u8 *blk = wr + b * Q4K_BLK;
                if (b + 2 < nb256) __builtin_prefetch(blk + 2 * Q4K_BLK, 0, 3);
                const float d    = f16_to_f32((u16)(blk[0] | (blk[1] << 8)));
                const float dmin = f16_to_f32((u16)(blk[2] | (blk[3] << 8)));
                const u8 *sc = blk + 4;
                const u8 *qs = blk + 16;
                const qblk_t *xb0 = xq + (2 * b);
                const qblk_t *xb1 = xb0 + 1;
                for (int g = 0; g < 4; g++) {
                    u8 s0, m0, s1, m1;
                    get_scale_min_k4(2 * g + 0, sc, &s0, &m0);
                    get_scale_min_k4(2 * g + 1, sc, &s1, &m1);
                    const qblk_t *xb = (g < 2) ? xb0 : xb1;
                    const int k0 = (g & 1) * 2;
                    const int k1 = k0 + 1;
                    __m256i qv = _mm256_loadu_si256((const __m256i *)(qs + g * 32));
                    __m256i ql = _mm256_and_si256(qv, m0f);
                    __m256i qh = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m0f);
                    __m256i p0 = _mm256_maddubs_epi16(ql, _mm256_load_si256((const __m256i *)(xb->q + 32 * k0)));
                    __m256i p1 = _mm256_maddubs_epi16(qh, _mm256_load_si256((const __m256i *)(xb->q + 32 * k1)));
                    __m256  f0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p0, ones));
                    __m256  f1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p1, ones));
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps((d * (float)s0) * xb->sv[2 * k0]), f0, acc0);
                    acc0 = _mm256_fmadd_ps(_mm256_set1_ps((d * (float)s1) * xb->sv[2 * k1]), f1, acc0);
                    macc0 += (dmin * (float)m0) * (xb->cv[2 * k0] + xb->cv[2 * k0 + 1])
                           + (dmin * (float)m1) * (xb->cv[2 * k1] + xb->cv[2 * k1 + 1]);
                }
            }
            out[r] = hsum8(acc0) - macc0;
        }
        return;
    }
    __m256 acc[BZ_TMAX];
    float macc[BZ_TMAX];
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb256 * Q4K_BLK;
        for (i64 t = 0; t < T; t++) {
            acc[t]  = _mm256_setzero_ps();
            macc[t] = 0.0f;
        }
        for (i64 b = 0; b < nb256; b++) {
            const u8 *blk = wr + b * Q4K_BLK;
            const float d    = f16_to_f32((u16)(blk[0] | (blk[1] << 8)));
            const float dmin = f16_to_f32((u16)(blk[2] | (blk[3] << 8)));
            const u8 *sc = blk + 4;
            const u8 *qs = blk + 16;
            float d_sc[8], d_mn[8];
            for (int j = 0; j < 8; j++) {
                u8 s, m;
                get_scale_min_k4(j, sc, &s, &m);
                d_sc[j] = d    * (float)s;
                d_mn[j] = dmin * (float)m;
            }
            __m256i ql[4], qh[4];
            for (int g = 0; g < 4; g++) {
                __m256i qv = _mm256_loadu_si256((const __m256i *)(qs + g * 32));
                ql[g] = _mm256_and_si256(qv, m0f);
                qh[g] = _mm256_and_si256(_mm256_srli_epi16(qv, 4), m0f);
            }
            for (i64 t = 0; t < T; t++) {
                const qblk_t *xb0 = xq + t * xstride + (2 * b);
                const qblk_t *xb1 = xb0 + 1;
                for (int g = 0; g < 4; g++) {
                    const qblk_t *xb = (g < 2) ? xb0 : xb1;
                    const int k0 = (g & 1) * 2;
                    const int k1 = k0 + 1;
                    __m256i p0 = _mm256_maddubs_epi16(ql[g], _mm256_load_si256((const __m256i *)(xb->q + 32 * k0)));
                    __m256i p1 = _mm256_maddubs_epi16(qh[g], _mm256_load_si256((const __m256i *)(xb->q + 32 * k1)));
                    __m256  f0 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p0, ones));
                    __m256  f1 = _mm256_cvtepi32_ps(_mm256_madd_epi16(p1, ones));
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d_sc[2 * g + 0] * xb->sv[2 * k0]), f0, acc[t]);
                    acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(d_sc[2 * g + 1] * xb->sv[2 * k1]), f1, acc[t]);
                    macc[t] += d_mn[2 * g + 0] * (xb->cv[2 * k0] + xb->cv[2 * k0 + 1])
                             + d_mn[2 * g + 1] * (xb->cv[2 * k1] + xb->cv[2 * k1 + 1]);
                }
            }
        }
        for (i64 t = 0; t < T; t++) out[t * ostride + r] = hsum8(acc[t]) - macc[t];
    }
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(BZ_FORCE_SCALAR)
    const uint8x16_t m0f = vdupq_n_u8(0x0F);
    if (T > BZ_TMAX) T = BZ_TMAX;
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb256 * Q4K_BLK;
        float acc[BZ_TMAX];
        for (i64 t = 0; t < T; t++) acc[t] = 0.0f;
        for (i64 b = 0; b < nb256; b++) {
            const u8 *blk = wr + b * Q4K_BLK;
            if (b + 1 < nb256) __builtin_prefetch(blk + Q4K_BLK, 0, 3);
            const float d    = f16_to_f32((u16)(blk[0] | ((u16)blk[1] << 8)));
            const float dmin = f16_to_f32((u16)(blk[2] | ((u16)blk[3] << 8)));
            const u8 *sc = blk + 4;
            const u8 *qs = blk + 16;
            float d_sc[8], d_mn[8];
            for (int j = 0; j < 8; j++) {
                u8 s, m;
                get_scale_min_k4(j, sc, &s, &m);
                d_sc[j] = d    * (float)s;
                d_mn[j] = dmin * (float)m;
            }
            int8x16_t ql0[4], ql1[4], qh0[4], qh1[4];
            for (int g = 0; g < 4; g++) {
                uint8x16_t v0 = vld1q_u8(qs + g * 32);
                uint8x16_t v1 = vld1q_u8(qs + g * 32 + 16);
                ql0[g] = vreinterpretq_s8_u8(vandq_u8(v0, m0f));
                ql1[g] = vreinterpretq_s8_u8(vandq_u8(v1, m0f));
                qh0[g] = vreinterpretq_s8_u8(vshrq_n_u8(v0, 4));
                qh1[g] = vreinterpretq_s8_u8(vshrq_n_u8(v1, 4));
            }
            for (i64 t = 0; t < T; t++) {
                const qblk_t *xb0 = xq + t * xstride + (2 * b);
                const qblk_t *xb1 = xb0 + 1;
                float bsum = 0.0f;
                for (int g = 0; g < 4; g++) {
                    const qblk_t *xb = (g < 2) ? xb0 : xb1;
                    const int k0 = (g & 1) * 2;
                    const int k1 = k0 + 1;
                    const i8 *xp0 = xb->q + 32 * k0;
                    const i8 *xp1 = xb->q + 32 * k1;
                    int32x4_t s0 = bz_sdot_s32(bz_sdot_s32(vdupq_n_s32(0), ql0[g], vld1q_s8(xp0)), ql1[g], vld1q_s8(xp0 + 16));
                    int32x4_t s1 = bz_sdot_s32(bz_sdot_s32(vdupq_n_s32(0), qh0[g], vld1q_s8(xp1)), qh1[g], vld1q_s8(xp1 + 16));
                    bsum += d_sc[2 * g + 0] * xb->sv[2 * k0] * (float)vaddvq_s32(s0)
                          - d_mn[2 * g + 0] * (xb->cv[2 * k0] + xb->cv[2 * k0 + 1])
                          + d_sc[2 * g + 1] * xb->sv[2 * k1] * (float)vaddvq_s32(s1)
                          - d_mn[2 * g + 1] * (xb->cv[2 * k1] + xb->cv[2 * k1 + 1]);
                }
                acc[t] += bsum;
            }
        }
        for (i64 t = 0; t < T; t++) out[t * ostride + r] = acc[t];
    }
#else
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb256 * Q4K_BLK;
        for (i64 t = 0; t < T; t++) {
            float acc = 0.0f;
            for (i64 b = 0; b < nb256; b++) {
                const u8 *blk = wr + b * Q4K_BLK;
                const float d    = f16_to_f32((u16)(blk[0] | (blk[1] << 8)));
                const float dmin = f16_to_f32((u16)(blk[2] | (blk[3] << 8)));
                const u8 *sc = blk + 4;
                const u8 *qs = blk + 16;
                const qblk_t *xb0 = xq + t * xstride + (2 * b);
                const qblk_t *xb1 = xb0 + 1;
                for (int g = 0; g < 4; g++) {
                    u8 s0, m0, s1, m1;
                    get_scale_min_k4(2 * g + 0, sc, &s0, &m0);
                    get_scale_min_k4(2 * g + 1, sc, &s1, &m1);
                    const qblk_t *xb = (g < 2) ? xb0 : xb1;
                    const int k0 = (g & 1) * 2;
                    const int k1 = k0 + 1;
                    const i8 *xp0 = xb->q + 32 * k0;
                    const i8 *xp1 = xb->q + 32 * k1;
                    const u8 *qg = qs + g * 32;
                    int dot0 = 0, dot1 = 0;
                    for (int l = 0; l < 32; l++) {
                        dot0 += (int)(qg[l] & 0x0Fu) * (int)xp0[l];
                        dot1 += (int)(qg[l] >> 4)    * (int)xp1[l];
                    }
                    acc += (d * (float)s0) * xb->sv[2 * k0] * (float)dot0
                         - (dmin * (float)m0) * (xb->cv[2 * k0] + xb->cv[2 * k0 + 1])
                         + (d * (float)s1) * xb->sv[2 * k1] * (float)dot1
                         - (dmin * (float)m1) * (xb->cv[2 * k1] + xb->cv[2 * k1 + 1]);
                }
            }
            out[t * ostride + r] = acc;
        }
    }
#endif
}

/* out[t*ostride + r] = W[r] . x[t], W Q6_K [K, M] (210 B / 256 elems), natural Q8_0 acts (blk_nat 2) */
static void mm_q6k_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride,
                        i64 r0, i64 r1) {
    const i64 nb256 = w->ne0 / 256;
    for (i64 r = r0; r < r1; r++) {
        const u8 *wr = w->data + r * nb256 * Q6K_BLK;
        for (i64 t = 0; t < T; t++) {
            float acc = 0.0f;
            for (i64 b = 0; b < nb256; b++) {
                const u8 *blk = wr + b * Q6K_BLK;
                const u8 *ql = blk;
                const u8 *qh = blk + 128;
                const i8 *sc = (const i8 *)(blk + 192);
                const float d = f16_to_f32((u16)(blk[208] | (blk[209] << 8)));
                for (int half = 0; half < 2; half++) {
                    const qblk_t *xb = xq + t * xstride + (2 * b + half);
                    const u8 *qlh = ql + half * 64;
                    const u8 *qhh = qh + half * 32;
                    const i8 *sch = sc + half * 8;
                    float hsum = 0.0f;
                    for (int is = 0; is < 2; is++) {
                        int d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                        int j0 = is * 16;
                        for (int k = 0; k < 16; k++) {
                            int j = j0 + k;
                            int q1 = (int)((qlh[j]      & 0x0Fu) | (((qhh[j] >> 0) & 3u) << 4)) - 32;
                            int q2 = (int)((qlh[j + 32] & 0x0Fu) | (((qhh[j] >> 2) & 3u) << 4)) - 32;
                            int q3 = (int)((qlh[j]      >> 4)    | (((qhh[j] >> 4) & 3u) << 4)) - 32;
                            int q4 = (int)((qlh[j + 32] >> 4)    | (((qhh[j] >> 6) & 3u) << 4)) - 32;
                            d0 += q1 * (int)xb->q[j +  0];
                            d1 += q2 * (int)xb->q[j + 32];
                            d2 += q3 * (int)xb->q[j + 64];
                            d3 += q4 * (int)xb->q[j + 96];
                        }
                        hsum += (float)sch[is + 0] * xb->sv[0] * (float)d0
                              + (float)sch[is + 2] * xb->sv[2] * (float)d1
                              + (float)sch[is + 4] * xb->sv[4] * (float)d2
                              + (float)sch[is + 6] * xb->sv[6] * (float)d3;
                    }
                    acc += d * hsum;
                }
            }
            out[t * ostride + r] = acc;
        }
    }
}

static void mm_rows(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride, i64 r0, i64 r1) {
    if (w->type == TYPE_Q8_0) mm_q8_rows(w, xq, xstride, T, out, ostride, r0, r1);
    else if (w->type == TYPE_PTQ2_A32) mm_ptq2_a32_rows(w, xq, xstride, T, out, ostride, r0, r1);
    else if (w->type == TYPE_Q4_K) mm_q4k_rows(w, xq, xstride, T, out, ostride, r0, r1);
    else if (w->type == TYPE_Q6_K) mm_q6k_rows(w, xq, xstride, T, out, ostride, r0, r1);
    else if (blk_nat(w->type)) mm_nat_rows(w, xq, xstride, T, out, ostride, r0, r1);
    else mm_pq2_rows(w, xq, xstride, T, out, ostride, r0, r1);
}

/* ---- multi-core: the same generation/spin barrier as the Qwen3 engine --------------------
 * ZealOS tasks pinned to CPUs 1..n-1 sit in bz_worker(tid); the caller runs slice 0.
 * Rows are independent, so the split changes no arithmetic: output stays token-exact. */
#define BZ_MAX_CPUS 256
typedef struct { volatile u32 done; u8 pad[60]; } bz_flag_t;
static volatile u32 tp_gen;
static volatile i64 tp_n = 1;
static const wt_t *tp_w;
static i64 tp_T, tp_ostride, tp_beg, tp_end;
static float *tp_out;
static bz_flag_t tp_done[BZ_MAX_CPUS] __attribute__((aligned(64)));

static void tp_slice(i64 tid, i64 n, i64 M, i64 *r0, i64 *r1) {
    *r0 = (M * tid) / n;
    *r1 = (M * (tid + 1)) / n;
}

static void tp_run(i64 tid, i64 n) {
    i64 r0, r1, span = tp_end - tp_beg;
    tp_slice(tid, n, span, &r0, &r1);
    r0 += tp_beg;
    r1 += tp_beg;
    if (r1 > r0)
        mm_rows(tp_w, (const qblk_t *)b_q8, tp_w->ne0 / 128, tp_T, tp_out, tp_ostride, r0, r1);
}

/* every quantised matmul, any format, goes through this one row-split dispatch */
static void mm_q(const wt_t *w, const qblk_t *xq, i64 xstride, i64 T, float *out, i64 ostride) {
    if (g_eval_err) return;

    i64 r_gpu = 0;
    if (g_gpu_hooks.matmul_submit && xq == (const qblk_t *)b_q8 && xstride == w->ne0 / 128) {
        if (g_gpu_hooks.split_rows) {
            r_gpu = (i64)g_gpu_hooks.split_rows(g_gpu_hooks.ctx, (u32)w->ne1);
        } else if (g_gpu_hooks.gpu_permille == 0) {
            r_gpu = 0;
        } else if (g_gpu_hooks.gpu_permille >= 1000) {
            r_gpu = w->ne1;
        } else {
            u64 chunk = g_gpu_hooks.gpu_chunk ? (u64)g_gpu_hooks.gpu_chunk : 32ULL;
            u64 raw = ((u64)w->ne1 * (u64)g_gpu_hooks.gpu_permille) / 1000ULL;
            r_gpu = (i64)(((raw + chunk - 1ULL) / chunk) * chunk);
        }
        if (r_gpu < 0) r_gpu = 0;
        if (r_gpu > w->ne1) r_gpu = w->ne1;
    }

    if (r_gpu > 0) {
        int rc = g_gpu_hooks.matmul_submit(g_gpu_hooks.ctx, w->data, w->type,
                                           (u32)w->ne1, (u32)w->ne0, 0u, (u32)r_gpu,
                                           b_act_d, b_act_qs, (u32)T, out, (u32)ostride);
        if (rc != 0) {
            g_eval_err = rc;
            return;
        }
    }

    u64 cpu_us = 0;
    if (r_gpu < w->ne1) {
        u64 t0 = r_gpu > 0 ? bz_rdtsc() : 0ULL;
        i64 n = __atomic_load_n(&tp_n, __ATOMIC_ACQUIRE);
        if (n <= 1 || xq != (const qblk_t *)b_q8 || xstride != w->ne0 / 128) {
            mm_rows(w, xq, xstride, T, out, ostride, r_gpu, w->ne1);
        } else {
            tp_w = w; tp_T = T; tp_out = out; tp_ostride = ostride;
            tp_beg = r_gpu; tp_end = w->ne1;
            u32 g = __atomic_add_fetch(&tp_gen, 1, __ATOMIC_SEQ_CST);
            tp_run(0, n);
            for (i64 t = 1; t < n; t++)
                while (__atomic_load_n(&tp_done[t].done, __ATOMIC_ACQUIRE) != g) bz_cpu_pause();
        }
        if (r_gpu > 0) {
            u64 dt = bz_rdtsc() - t0;
            cpu_us = (dt / 2000ULL) ? (dt / 2000ULL) : 1ULL;
        }
    }

    if (r_gpu > 0) {
        u64 gpu_us = 0;
        if (g_gpu_hooks.matmul_sync) {
            int rc = g_gpu_hooks.matmul_sync(g_gpu_hooks.ctx, &gpu_us);
            if (rc != 0) {
                g_eval_err = rc;
                return;
            }
        }
        if (g_gpu_hooks.report_timing) {
            g_gpu_hooks.report_timing(g_gpu_hooks.ctx, gpu_us, cpu_us);
        }
    }
}

/* I64 ZlThreads(n) */
i64 bz_threads(i64 n) {
    i64 old_n = __atomic_load_n(&tp_n, __ATOMIC_ACQUIRE);
    if (n < 1) n = 1;
    if (n > BZ_MAX_CPUS) n = BZ_MAX_CPUS;
    if (n > old_n) {
        u32 g = __atomic_load_n(&tp_gen, __ATOMIC_ACQUIRE);
        i64 start = old_n < 1 ? 1 : old_n;
        for (i64 i = start; i < n; i++)
            __atomic_store_n(&tp_done[i].done, g, __ATOMIC_RELEASE);
    }
    __atomic_store_n(&tp_n, n, __ATOMIC_RELEASE);
    return n;
}

/* I64 ZlWorker(tid): run slices until ~20 ms idle, then return so the task can Yield. */
i64 bz_worker(i64 tid) {
    i64 jobs = 0, idle = 4000000;
    if (tid < 1 || tid >= BZ_MAX_CPUS) return -1;
    while (idle-- > 0) {
        u32 g = __atomic_load_n(&tp_gen, __ATOMIC_ACQUIRE);
        i64 n = __atomic_load_n(&tp_n, __ATOMIC_ACQUIRE);
        if (g == __atomic_load_n(&tp_done[tid].done, __ATOMIC_ACQUIRE)) {
            if (tid >= n) break;
            bz_cpu_pause();
            continue;
        }
        if (tid < n) { tp_run(tid, n); jobs++; }
        __atomic_store_n(&tp_done[tid].done, g, __ATOMIC_RELEASE);
        idle = 4000000;
    }
    return jobs;
}

/* f32 weight [K, M] times f32 activations (llama.cpp vec_dot_f32; DIVERGE: our summation order) */
static void mm_f32(const float *W, i64 K, i64 Mr, const float *x, i64 xstride, i64 T, float *out, i64 ostride) {
    for (i64 t = 0; t < T; t++) {
        const float *xt = x + t * xstride;
        for (i64 r = 0; r < Mr; r++) {
            const float *wr = W + r * K;
#if defined(__x86_64__)
            __m256 a = _mm256_setzero_ps();
            i64 i = 0;
            for (; i + 8 <= K; i += 8) a = _mm256_fmadd_ps(_mm256_loadu_ps(wr + i), _mm256_loadu_ps(xt + i), a);
            float s = hsum8(a);
            for (; i < K; i++) s += wr[i] * xt[i];
#elif defined(__aarch64__) && defined(__ARM_NEON)
            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
            i64 i = 0;
            for (; i + 8 <= K; i += 8) {
                a0 = vfmaq_f32(a0, vld1q_f32(wr + i),     vld1q_f32(xt + i));
                a1 = vfmaq_f32(a1, vld1q_f32(wr + i + 4), vld1q_f32(xt + i + 4));
            }
            float s = vaddvq_f32(vaddq_f32(a0, a1));
            for (; i < K; i++) s += wr[i] * xt[i];
#else
            float s = 0.0f;
            for (i64 i = 0; i < K; i++) s += wr[i] * xt[i];
#endif
            out[t * ostride + r] = s;
        }
    }
}

/* normalised Sylvester-Walsh-Hadamard on 1024 floats (ggml_compute_forward_fwht: pre-scale, then butterflies) */
static void fwht1024(float *x) {
#if defined(__x86_64__)
    const __m256 sc = _mm256_set1_ps(1.0f / 32.0f);
    for (int i = 0; i < 1024; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), sc));
    for (int len = 1; len < 8; len <<= 1)
        for (int i = 0; i < 1024; i += 2 * len)
            for (int j = 0; j < len; j++) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
    for (int len = 8; len < 1024; len <<= 1)
        for (int i = 0; i < 1024; i += 2 * len)
            for (int j = 0; j < len; j += 8) {
                __m256 u = _mm256_loadu_ps(x + i + j), v = _mm256_loadu_ps(x + i + j + len);
                _mm256_storeu_ps(x + i + j, _mm256_add_ps(u, v));
                _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(u, v));
            }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t sc = vdupq_n_f32(1.0f / 32.0f);
    for (int i = 0; i < 1024; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), sc));
    for (int len = 1; len < 4; len <<= 1)
        for (int i = 0; i < 1024; i += 2 * len)
            for (int j = 0; j < len; j++) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
    for (int len = 4; len < 1024; len <<= 1)
        for (int i = 0; i < 1024; i += 2 * len)
            for (int j = 0; j < len; j += 4) {
                float32x4_t u = vld1q_f32(x + i + j), v = vld1q_f32(x + i + j + len);
                vst1q_f32(x + i + j, vaddq_f32(u, v));
                vst1q_f32(x + i + j + len, vsubq_f32(u, v));
            }
#else
    const float sc = 1.0f / 32.0f;
    for (int i = 0; i < 1024; i++) x[i] *= sc;
    for (int len = 1; len < 1024; len <<= 1)
        for (int i = 0; i < 1024; i += 2 * len)
            for (int j = 0; j < len; j++) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
#endif
}

/* the same transform for any power-of-two block n >= 8 (prism.hadamard.block_size; 512 on the
 * Bonsai 2 4B). Pre-scale is f32(1/sqrt(n)), computed in double like the TS reference. */
static void fwht_n(float *x, i64 n) {
    if (n == 1024) { fwht1024(x); return; }
#if defined(__x86_64__)
    const __m256 sc = _mm256_set1_ps((float)(1.0 / __builtin_sqrt((double)n)));
    for (i64 i = 0; i < n; i += 8) _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), sc));
    for (i64 len = 1; len < 8 && len < n; len <<= 1)
        for (i64 i = 0; i < n; i += 2 * len)
            for (i64 j = 0; j < len; j++) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
    for (i64 len = 8; len < n; len <<= 1)
        for (i64 i = 0; i < n; i += 2 * len)
            for (i64 j = 0; j < len; j += 8) {
                __m256 u = _mm256_loadu_ps(x + i + j), v = _mm256_loadu_ps(x + i + j + len);
                _mm256_storeu_ps(x + i + j, _mm256_add_ps(u, v));
                _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(u, v));
            }
#elif defined(__aarch64__) && defined(__ARM_NEON)
    const float32x4_t sc = vdupq_n_f32((float)(1.0 / __builtin_sqrt((double)n)));
    for (i64 i = 0; i < n; i += 4) vst1q_f32(x + i, vmulq_f32(vld1q_f32(x + i), sc));
    for (i64 len = 1; len < 4 && len < n; len <<= 1)
        for (i64 i = 0; i < n; i += 2 * len)
            for (i64 j = 0; j < len; j++) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
    for (i64 len = 4; len < n; len <<= 1)
        for (i64 i = 0; i < n; i += 2 * len)
            for (i64 j = 0; j < len; j += 4) {
                float32x4_t u = vld1q_f32(x + i + j), v = vld1q_f32(x + i + j + len);
                vst1q_f32(x + i + j, vaddq_f32(u, v));
                vst1q_f32(x + i + j + len, vsubq_f32(u, v));
            }
#else
    const float sc = (float)(1.0 / __builtin_sqrt((double)n));
    for (i64 i = 0; i < n; i++) x[i] *= sc;
    for (i64 len = 1; len < n; len <<= 1)
        for (i64 i = 0; i < n; i += 2 * len)
            for (i64 j = 0; j < len; j++) {
                float u = x[i + j], v = x[i + j + len];
                x[i + j] = u + v;
                x[i + j + len] = u - v;
            }
#endif
}

static const float *sign_for(i64 width) {
    for (i64 i = 0; i < M.n_sign; i++)
        if (M.sign_w[i] == width) return M.sign[i];
    return 0;
}

/* a matmul whose weight wants the same transform + activation layout reuses b_q8 */
static int same_prep(const wt_t *a, const wt_t *b) {
    return a->folded == b->folded && blk_nat(a->type) == blk_nat(b->type);
}

/* activation for a matmul with weight w: (sign + blockwise WHT when folded), then Q8 blocks in
 * the layout w's format consumes */
static void prep_in(const float *x, i64 xstride, i64 T, i64 K, const wt_t *w, float *tmp) {
    qblk_t *q = (qblk_t *)b_q8;
    i64 nb = K / 128;
    const int nat = blk_nat(w->type);
    const float *s = sign_for(K);
    if (w->folded && (!s || M.had_block < 128 || K % M.had_block != 0)) {
        g_eval_err = E_PARTS;
        return;
    }
    u32 *ad = g_gpu_hooks.matmul_submit ? b_act_d : 0;
    i8 *aqs = g_gpu_hooks.matmul_submit ? b_act_qs : 0;
    for (i64 t = 0; t < T; t++) {
        const float *xt = x + t * xstride;
        u32 *adt = ad ? ad + t * (K / 32) : 0;
        i8 *aqst = aqs ? aqs + t * K : 0;
        if (w->folded) {
            for (i64 i = 0; i < K; i++) tmp[i] = xt[i] * s[i];
            for (i64 b = 0; b < K; b += M.had_block) fwht_n(tmp + b, M.had_block);
            quant_row_ex(tmp, K, q + t * nb, nat, adt, aqst);
        } else {
            quant_row_ex(xt, K, q + t * nb, nat, adt, aqst);
        }
    }
}

static void matmul(const wt_t *w, i64 T, float *out, i64 ostride) {
    mm_q(w, (const qblk_t *)b_q8, w->ne0 / 128, T, out, ostride);
}

/* ggml rms_norm (sum of float squares in double) followed by the weight multiply */
static void rmsnorm(float *y, const float *x, const float *w, i64 n, float eps) {
    double sum = 0.0;
    for (i64 i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    float mean = (float)(sum / (double)n);
    float scale = 1.0f / f_sqrt(mean + eps);
    for (i64 i = 0; i < n; i++) y[i] = (x[i] * scale) * w[i];
}

static void l2norm(float *x, i64 n, float eps) {
    double sum = 0.0;
    for (i64 i = 0; i < n; i++) sum += (double)(x[i] * x[i]);
    float nr = f_sqrt((float)sum);
    float scale = 1.0f / (nr > eps ? nr : eps);
    for (i64 i = 0; i < n; i++) x[i] *= scale;
}

/* IMROPE with text positions (all sections share pos): neox pairs (i, i+n_rot/2) on the first n_rot dims */
static void rope(float *x, i64 pos) {
    const i64 nr = M.n_rot, half = nr / 2;
    float theta_scale = (float)d_exp(d_log((double)M.rope_base) * (-2.0 / (double)nr));
    float theta = (float)pos;
    for (i64 i = 0; i < half; i++) {
        double sn, cs;
        float th = theta, ms = 1.0f;
        if (M.yarn) {   /* rope_yarn(theta_extrap = theta, freq_scale, corr_dims, i0 = 2i, ext, mscale) */
            float ti = M.y_fs * theta;
            th = ti;
            ms = M.y_attn;
            if (M.y_ext != 0.0f) {
                float den = M.y_corr1 - M.y_corr0;
                float y = ((float)i - M.y_corr0) / (den > 0.001f ? den : 0.001f);
                float ramp = (1.0f - (y < 0.0f ? 0.0f : y > 1.0f ? 1.0f : y)) * M.y_ext;
                th = ti * (1.0f - ramp) + theta * ramp;
                ms = M.y_mscale;
            }
        }
        d_sincos((double)th, &sn, &cs);
        float c = (float)cs * ms, s = (float)sn * ms;
        float x0 = x[i], x1 = x[i + half];
        x[i] = x0 * c - x1 * s;
        x[i + half] = x0 * s + x1 * c;
        theta *= theta_scale;
    }
}

/* ------------------------------------------------------------------ forward */

static void embed(i32 id, float *x) {
    const wt_t *w = &M.tok_embd;
    if (!w->data) { g_eval_err = E_PARTS; return; }
    const i64 nb = w->ne0 / 128;
    dequant_row(w->data + (i64)id * nb * blk_bytes(w->type), w->type, w->ne0, x);
    if (M.embd_inverse) { /* h = s * (H z) */
        const float *s = sign_for(w->ne0);
        if (!s || M.had_block < 128 || w->ne0 % M.had_block != 0) {
            g_eval_err = E_PARTS;
            return;
        }
        for (i64 b = 0; b < w->ne0; b += M.had_block) fwht_n(x + b, M.had_block);
        for (i64 i = 0; i < w->ne0; i++) x[i] *= s[i];
    }
}

static void tq2_pack_head(const float *src, u8 *dst_q, u16 *dst_s, i64 D) {
    float tmp[512];
    for (i64 i = 0; i < D; i++) tmp[i] = src[i];
    fwht_n(tmp, D);
    float sum_abs = 0.0f;
    for (i64 i = 0; i < D; i++) sum_abs += tmp[i] < 0.0f ? -tmp[i] : tmp[i];
    const float mean_abs = sum_abs / (float)D;
    const float thresh = 0.70f * mean_abs;
    const float sc = 1.45f * mean_abs;
    for (i64 i = 0; i < D; i += 4) {
        const u8 c0 = (tmp[i]     > thresh) ? 2u : ((tmp[i]     < -thresh) ? 0u : 1u);
        const u8 c1 = (tmp[i + 1] > thresh) ? 2u : ((tmp[i + 1] < -thresh) ? 0u : 1u);
        const u8 c2 = (tmp[i + 2] > thresh) ? 2u : ((tmp[i + 2] < -thresh) ? 0u : 1u);
        const u8 c3 = (tmp[i + 3] > thresh) ? 2u : ((tmp[i + 3] < -thresh) ? 0u : 1u);
        dst_q[i >> 2] = (u8)(c0 | (c1 << 2) | (c2 << 4) | (c3 << 6));
    }
    *dst_s = f32_to_f16(sc);
}

static void attn_layer(i64 il, const layer_t *L, i64 T, i64 pos) {
    const i64 E = M.n_embd, H = M.n_head, HK = M.n_head_kv, D = M.head_dim;
    const i64 QW = M.dense ? H * D : H * D * 2, KW = HK * D, OW = H * D;
    const i64 QS = M.dense ? D : 2 * D;   /* gated qwen35 interleaves [q | gate] per head */
    prep_in(b_xn, E, T, E, &L->wq, b_h);
    if (g_eval_err) return;
    matmul(&L->wq, T, b_big, QW);
    bz_lora_apply_cpu((int)il, BZ_LORA_ATTN_Q, b_xn, E, T, b_big, QW);
    if (!same_prep(&L->wk, &L->wq)) { prep_in(b_xn, E, T, E, &L->wk, b_h); if (g_eval_err) return; }
    matmul(&L->wk, T, b_k, KW);
    bz_lora_apply_cpu((int)il, BZ_LORA_ATTN_K, b_xn, E, T, b_k, KW);
    if (!same_prep(&L->wv, &L->wk)) { prep_in(b_xn, E, T, E, &L->wv, b_h); if (g_eval_err) return; }
    matmul(&L->wv, T, b_v, KW);
    bz_lora_apply_cpu((int)il, BZ_LORA_ATTN_V, b_xn, E, T, b_v, KW);
    if (g_eval_err) return;
    const i64 D4 = D >> 2;
    u16 *kc = g_kcache + (i64)L->slot * g_ctx * KW;
    u16 *vc = g_vcache + (i64)L->slot * g_ctx * KW;
    u8  *kc_q = g_kv_quant ? (g_kcache_q + (i64)L->slot * g_ctx * HK * D4) : 0;
    u8  *vc_q = g_kv_quant ? (g_vcache_q + (i64)L->slot * g_ctx * HK * D4) : 0;
    u16 *kc_s = g_kv_quant ? (g_kcache_s + (i64)L->slot * g_ctx * HK) : 0;
    u16 *vc_s = g_kv_quant ? (g_vcache_s + (i64)L->slot * g_ctx * HK) : 0;
    for (i64 t = 0; t < T; t++) {
        const i64 pcur = pos + t;
        float q_l4_scale = 1.0f;
        if (M.llama4_beta > 0.0f && M.llama4_orig_ctx > 0 && pcur >= M.llama4_orig_ctx) {
            q_l4_scale = 1.0f + M.llama4_beta * (float)d_log(1.0 + (double)(pcur / M.llama4_orig_ctx));
        }
        float *qf = b_big + t * QW;
        for (i64 h = 0; h < H; h++) {
            float *q = qf + h * QS;
            if (L->q_norm) rmsnorm(q, q, L->q_norm, D, M.eps);
            rope(q, pcur);
            if (q_l4_scale != 1.0f) {
                for (i64 i = 0; i < D; i++) q[i] *= q_l4_scale;
            }
        }
        float *k = b_k + t * KW, *v = b_v + t * KW;
        for (i64 h = 0; h < HK; h++) {
            if (L->k_norm) rmsnorm(k + h * D, k + h * D, L->k_norm, D, M.eps);
            rope(k + h * D, pcur);
        }
        if (g_kv_quant) {
            for (i64 h = 0; h < HK; h++) {
                const i64 hidx = pcur * HK + h;
                tq2_pack_head(k + h * D, kc_q + hidx * D4, kc_s + hidx, D);
                tq2_pack_head(v + h * D, vc_q + hidx * D4, vc_s + hidx, D);
            }
        } else {
            u16 *kd = kc + (pos + t) * KW, *vd = vc + (pos + t) * KW;
#if defined(__x86_64__)
            for (i64 i = 0; i < KW; i += 8) {
                _mm_storeu_si128((__m128i *)(kd + i), _mm256_cvtps_ph(_mm256_loadu_ps(k + i), 0));
                _mm_storeu_si128((__m128i *)(vd + i), _mm256_cvtps_ph(_mm256_loadu_ps(v + i), 0));
            }
#else
            for (i64 i = 0; i < KW; i++) { kd[i] = f32_to_f16(k[i]); vd[i] = f32_to_f16(v[i]); }
#endif
        }
    }
    const float kq_scale = 1.0f / f_sqrt((float)D);
    const i64 grp = H / HK;
    for (i64 t = 0; t < T; t++) {
        const i64 n = pos + t + 1;
        float *qf = b_big + t * QW;
        float *o = b_o + t * OW;
        for (i64 h = 0; h < H; h++) {
            const float *q = qf + h * QS;
            const float *gate = q + D;
            const i64 kh = h / grp;
            float mx = -3.0e38f;
            if (g_kv_quant) {
                float q_rot[512];
                for (i64 i = 0; i < D; i++) q_rot[i] = q[i];
                fwht_n(q_rot, D);
                for (i64 p = 0; p < n; p++) {
                    const i64 hidx = p * HK + kh;
                    const u8 *kr = kc_q + hidx * D4;
                    float dot = 0.0f;
                    for (i64 b = 0; b < D4; b++) {
                        const u8 kb = kr[b];
                        const i64 d0 = b << 2;
                        dot += (float)((int)(kb & 3u) - 1) * q_rot[d0 + 0];
                        dot += (float)((int)((kb >> 2) & 3u) - 1) * q_rot[d0 + 1];
                        dot += (float)((int)((kb >> 4) & 3u) - 1) * q_rot[d0 + 2];
                        dot += (float)((int)((kb >> 6) & 3u) - 1) * q_rot[d0 + 3];
                    }
                    const float s = dot * (f16_to_f32(kc_s[hidx]) * kq_scale);
                    w_scores[p] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (i64 p = 0; p < n; p++) { w_scores[p] = f_exp(w_scores[p] - mx); sum += w_scores[p]; }
                const float inv = 1.0f / sum;
                float *oh = o + h * D;
                for (i64 i = 0; i < D; i++) oh[i] = 0.0f;
                for (i64 p = 0; p < n; p++) {
                    const i64 hidx = p * HK + kh;
                    const float wp = w_scores[p] * inv * f16_to_f32(vc_s[hidx]);
                    const u8 *vr = vc_q + hidx * D4;
                    for (i64 b = 0; b < D4; b++) {
                        const u8 vb = vr[b];
                        const i64 d0 = b << 2;
                        oh[d0 + 0] += wp * (float)((int)(vb & 3u) - 1);
                        oh[d0 + 1] += wp * (float)((int)((vb >> 2) & 3u) - 1);
                        oh[d0 + 2] += wp * (float)((int)((vb >> 4) & 3u) - 1);
                        oh[d0 + 3] += wp * (float)((int)((vb >> 6) & 3u) - 1);
                    }
                }
                fwht_n(oh, D);
                if (!M.dense)
                    for (i64 i = 0; i < D; i++) oh[i] *= f_sigmoid(gate[i]);
            } else {
                for (i64 p = 0; p < n; p++) {
                    const u16 *kr = kc + p * KW + kh * D;
#if defined(__x86_64__)
                    __m256 a = _mm256_setzero_ps();
                    for (i64 i = 0; i < D; i += 8)
                        a = _mm256_fmadd_ps(_mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(kr + i))), _mm256_loadu_ps(q + i), a);
                    float s = hsum8(a) * kq_scale;
#else
                    float acc = 0.0f;
                    for (i64 i = 0; i < D; i++) acc += f16_to_f32(kr[i]) * q[i];
                    float s = acc * kq_scale;
#endif
                    w_scores[p] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (i64 p = 0; p < n; p++) { w_scores[p] = f_exp(w_scores[p] - mx); sum += w_scores[p]; }
                float inv = 1.0f / sum;
                float *oh = o + h * D;
                for (i64 i = 0; i < D; i++) oh[i] = 0.0f;
                for (i64 p = 0; p < n; p++) {
                    const u16 *vr = vc + p * KW + kh * D;
#if defined(__x86_64__)
                    __m256 wp = _mm256_set1_ps(w_scores[p] * inv);
                    for (i64 i = 0; i < D; i += 8)
                        _mm256_storeu_ps(oh + i, _mm256_fmadd_ps(wp, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vr + i))), _mm256_loadu_ps(oh + i)));
#else
                    float wp = w_scores[p] * inv;
                    for (i64 i = 0; i < D; i++) oh[i] += wp * f16_to_f32(vr[i]);
#endif
                }
                if (!M.dense)
                    for (i64 i = 0; i < D; i++) oh[i] *= f_sigmoid(gate[i]);
            }
        }
    }
    prep_in(b_o, OW, T, OW, &L->wo, b_h);
    if (g_eval_err) return;
    matmul(&L->wo, T, b_att, E);
    bz_lora_apply_cpu((int)il, BZ_LORA_ATTN_OUTPUT, b_o, OW, T, b_att, E);
}

static void rec_layer(const layer_t *L, i64 T) {
    const i64 E = M.n_embd, S = M.d_state, HV = M.dt_rank, HKk = M.n_group;
    const i64 CH = M.conv_ch, VD = M.v_dim, KD = M.key_dim, CK = M.conv_k;
    prep_in(b_xn, E, T, E, &L->wqkv, b_h);
    if (g_eval_err) return;
    matmul(&L->wqkv, T, b_big, CH);
    if (!same_prep(&L->wgate, &L->wqkv)) { prep_in(b_xn, E, T, E, &L->wgate, b_h); if (g_eval_err) return; }
    matmul(&L->wgate, T, b_z, VD);
    if (g_eval_err) return;
    mm_f32(L->alpha, E, HV, b_xn, E, T, b_al, HV);
    mm_f32(L->beta, E, HV, b_xn, E, T, b_be, HV);
    float *cs = g_conv + (i64)L->slot * (CK - 1) * CH;
    float *st = g_ssm + (i64)L->slot * HV * S * S;
    const float oscale = 1.0f / f_sqrt((float)S);
    for (i64 t = 0; t < T; t++) {
        float *in = b_big + t * CH;
        /* causal conv1d over [state(CK-1) | in], then SiLU */
        for (i64 c = 0; c < CH; c++) {
            const float *w = L->conv + c * CK;
            float s = 0.0f;
            for (i64 k = 0; k < CK - 1; k++) s += cs[k * CH + c] * w[k];
            s += in[c] * w[CK - 1];
            w_conv[c] = f_silu(s);
        }
        for (i64 k = 0; k + 1 < CK - 1; k++) bz_memcpy(cs + k * CH, cs + (k + 1) * CH, CH * 4);
        bz_memcpy(cs + (CK - 2) * CH, in, CH * 4);
        float *qv = w_conv, *kv = w_conv + KD, *vv = w_conv + 2 * KD;
        for (i64 h = 0; h < 2 * HKk; h++) l2norm(w_conv + h * S, S, M.eps);
        float *o = b_o + t * VD;
        for (i64 h = 0; h < HV; h++) {
            const float *q = qv + (h % HKk) * S, *k = kv + (h % HKk) * S, *v = vv + h * S;
            float beta = f_sigmoid(b_be[t * HV + h]);
            float g = f_softplus(b_al[t * HV + h] + L->dt[h]) * L->ssm_a[h];
            float eg = f_exp(g);
            float *sh = st + h * S * S;
            float *oh = o + h * S;
#if defined(__x86_64__)
            const __m256 vg = _mm256_set1_ps(eg);
            for (i64 j = 0; j < S; j++) {
                float *row = sh + j * S;
                __m256 a = _mm256_setzero_ps();
                for (i64 i = 0; i < S; i += 8) {
                    __m256 r = _mm256_mul_ps(_mm256_loadu_ps(row + i), vg);
                    _mm256_storeu_ps(row + i, r);
                    a = _mm256_fmadd_ps(r, _mm256_loadu_ps(k + i), a);
                }
                float delta = (v[j] - hsum8(a)) * beta;
                __m256 vd = _mm256_set1_ps(delta);
                __m256 b = _mm256_setzero_ps();
                for (i64 i = 0; i < S; i += 8) {
                    __m256 r = _mm256_fmadd_ps(_mm256_loadu_ps(k + i), vd, _mm256_loadu_ps(row + i));
                    _mm256_storeu_ps(row + i, r);
                    b = _mm256_fmadd_ps(r, _mm256_loadu_ps(q + i), b);
                }
                oh[j] = hsum8(b) * oscale;
            }
#else
            for (i64 j = 0; j < S; j++) {
                float *row = sh + j * S;
                float a = 0.0f;
                for (i64 i = 0; i < S; i++) {
                    float r = row[i] * eg;
                    row[i] = r;
                    a += r * k[i];
                }
                float delta = (v[j] - a) * beta;
                float b = 0.0f;
                for (i64 i = 0; i < S; i++) {
                    float r = row[i] + k[i] * delta;
                    row[i] = r;
                    b += r * q[i];
                }
                oh[j] = b * oscale;
            }
#endif
            /* gated norm: rms(o_h) * w * silu(z_h) */
            rmsnorm(oh, oh, L->ssm_norm, S, M.eps);
            const float *z = b_z + t * VD + h * S;
            for (i64 j = 0; j < S; j++) oh[j] = f_silu(z[j]) * oh[j];
        }
        if (M.gdn_grouped) { /* tiled [hd, nk, rep] -> grouped [hd, rep, nk] for ssm_out */
            const i64 rep = HV / HKk;
            float *p = b_h; /* scratch, VD floats */
            for (i64 nk = 0; nk < HKk; nk++)
                for (i64 r = 0; r < rep; r++)
                    bz_memcpy(p + S * (r + rep * nk), o + S * (nk + HKk * r), S * 4);
            bz_memcpy(o, p, VD * 4);
        }
    }
    prep_in(b_o, VD, T, VD, &L->wout, b_h);
    if (g_eval_err) return;
    matmul(&L->wout, T, b_att, E);
}

static void ffn(i64 il, const layer_t *L, i64 T) {
    const i64 E = M.n_embd, F = M.n_ff;
    prep_in(b_xn, E, T, E, &L->fgate, b_h);
    if (g_eval_err) return;
    matmul(&L->fgate, T, b_g, F);
    bz_lora_apply_cpu((int)il, BZ_LORA_FFN_GATE, b_xn, E, T, b_g, F);
    if (!same_prep(&L->fup, &L->fgate)) { prep_in(b_xn, E, T, E, &L->fup, b_h); if (g_eval_err) return; }
    matmul(&L->fup, T, b_u, F);
    bz_lora_apply_cpu((int)il, BZ_LORA_FFN_UP, b_xn, E, T, b_u, F);
    if (g_eval_err) return;
    for (i64 i = 0; i < T * F; i++) b_g[i] = f_silu(b_g[i]) * b_u[i];
    prep_in(b_g, F, T, F, &L->fdown, b_u);
    if (g_eval_err) return;
    matmul(&L->fdown, T, b_att, E);
    bz_lora_apply_cpu((int)il, BZ_LORA_FFN_DOWN, b_g, F, T, b_att, E);
}

static i64 g_rope_delta = 0;

static void forward_chunk_x(i64 T, i64 pos, int want_logits) {
    const i64 E = M.n_embd;
    if (!M.tok_embd.data || !M.out_norm || !M.output.data) {
        g_eval_err = E_PARTS;
        return;
    }
    if (g_gpu_hooks.gpu_forward && !g_has_nonresident) {
        int rc = g_gpu_hooks.gpu_forward(g_gpu_hooks.ctx, b_x, T, pos, want_logits,
                                         want_logits ? g_logits : 0, 0, 0, 0);
        if (rc == 0) return;
        g_eval_err = rc;
        return;
    }
    for (i64 il = 0; il < M.n_layer; il++) {
        const layer_t *L = &M.L[il];
        layer_t L_eff = *L;
        int tiered = 0;
        if (L->nonresident && !g_tier_hooks.acquire_layer) {
            g_eval_err = E_PARTS;
            return;
        }
        if (g_tier_hooks.acquire_layer) {
            const void *lp = 0;
            int rc = g_tier_hooks.acquire_layer(g_tier_hooks.ctx, (u32)il, &lp);
            if (rc != 0 || !lp) {
                g_eval_err = rc ? rc : E_PARTS;
                return;
            }
            tiered = 1;
            if (g_tier_hooks.prefetch_layer && il + 1 < M.n_layer) {
                (void)g_tier_hooks.prefetch_layer(g_tier_hooks.ctx, (u32)(il + 1));
            }
            #define REBASE_PTR(dst, off) do { (dst) = ((off) != BZ_OFF_NONE) ? (const float *)((const u8 *)lp + (off)) : 0; } while (0)
            #define REBASE_WT(dst, off)  do { (dst).data = ((off) != BZ_OFF_NONE) ? ((const u8 *)lp + (off)) : 0; } while (0)
            REBASE_PTR(L_eff.attn_norm, L->off_attn_norm);
            REBASE_PTR(L_eff.post_norm, L->off_post_norm);
            REBASE_WT(L_eff.wq, L->off_wq);
            REBASE_WT(L_eff.wk, L->off_wk);
            REBASE_WT(L_eff.wv, L->off_wv);
            REBASE_WT(L_eff.wo, L->off_wo);
            REBASE_PTR(L_eff.q_norm, L->off_q_norm);
            REBASE_PTR(L_eff.k_norm, L->off_k_norm);
            REBASE_WT(L_eff.wqkv, L->off_wqkv);
            REBASE_WT(L_eff.wgate, L->off_wgate);
            REBASE_WT(L_eff.wout, L->off_wout);
            /* Q8_0 alpha/beta are dequantised into the arena at init (off NONE): keep that copy */
            if (L->off_alpha != BZ_OFF_NONE) REBASE_PTR(L_eff.alpha, L->off_alpha);
            if (L->off_beta != BZ_OFF_NONE) REBASE_PTR(L_eff.beta, L->off_beta);
            REBASE_PTR(L_eff.conv, L->off_conv);
            REBASE_PTR(L_eff.dt, L->off_dt);
            REBASE_PTR(L_eff.ssm_a, L->off_ssm_a);
            REBASE_PTR(L_eff.ssm_norm, L->off_ssm_norm);
            REBASE_WT(L_eff.fgate, L->off_fgate);
            REBASE_WT(L_eff.fup, L->off_fup);
            REBASE_WT(L_eff.fdown, L->off_fdown);
            #undef REBASE_PTR
            #undef REBASE_WT
        }
        int missing_ptr = (!L_eff.attn_norm || !L_eff.post_norm ||
                           !L_eff.fgate.data || !L_eff.fup.data || !L_eff.fdown.data);
        if (!missing_ptr) {
            if (L_eff.rec) {
                missing_ptr = (!L_eff.wqkv.data || !L_eff.wgate.data || !L_eff.wout.data ||
                               !L_eff.alpha || !L_eff.beta || !L_eff.conv ||
                               !L_eff.dt || !L_eff.ssm_a || !L_eff.ssm_norm);
            } else {
                missing_ptr = (!L_eff.wq.data || !L_eff.wk.data || !L_eff.wv.data || !L_eff.wo.data ||
                               (!M.mistral3 && (!L_eff.q_norm || !L_eff.k_norm)));
            }
        }
        if (missing_ptr) {
            if (tiered && g_tier_hooks.release_layer) {
                (void)g_tier_hooks.release_layer(g_tier_hooks.ctx, (u32)il);
            }
            g_eval_err = E_PARTS;
            return;
        }
        for (i64 t = 0; t < T; t++) rmsnorm(b_xn + t * E, b_x + t * E, L_eff.attn_norm, E, M.eps);
        if (L_eff.rec) rec_layer(&L_eff, T);
        else attn_layer(il, &L_eff, T, pos);
        if (!g_eval_err) {
            for (i64 i = 0; i < T * E; i++) b_x[i] += b_att[i];
            for (i64 t = 0; t < T; t++) rmsnorm(b_xn + t * E, b_x + t * E, L_eff.post_norm, E, M.eps);
            ffn(il, &L_eff, T);
            if (!g_eval_err) {
                for (i64 i = 0; i < T * E; i++) b_x[i] += b_att[i];
            }
        }
        if (tiered && g_tier_hooks.release_layer) {
            int rrc = g_tier_hooks.release_layer(g_tier_hooks.ctx, (u32)il);
            if (rrc != 0 && !g_eval_err) g_eval_err = rrc;
        }
        if (g_eval_err) return;
    }
    if (want_logits) {
        rmsnorm(b_xn, b_x + (T - 1) * E, M.out_norm, E, M.eps);
        prep_in(b_xn, E, 1, E, &M.output, b_h);
        matmul(&M.output, 1, g_logits, M.n_vocab);
        if (g_eval_err) return;
    }
}

static void forward_chunk(const i32 *ids, i64 T, i64 pos, int want_logits) {
    const i64 E = M.n_embd;
    if (!M.tok_embd.data || !M.out_norm || !M.output.data) {
        g_eval_err = E_PARTS;
        return;
    }
    for (i64 t = 0; t < T; t++) {
        embed(ids[t], b_x + t * E);
        if (g_eval_err) return;
    }
    forward_chunk_x(T, pos, want_logits);
}

i64 bz_embed_mm_step(const i32 *ids, const float *ext_emb, const i32 *ext_row_ids, i64 n, float *out_x) {
    if (!g_init_ok || !out_x || n <= 0) return -1;
    const i64 E = M.n_embd;
    g_eval_err = 0;
    for (i64 t = 0; t < n; t++) {
        i32 erow = ext_row_ids ? ext_row_ids[t] : -1;
        if (erow >= 0 && ext_emb) {
            bz_memcpy(out_x + t * E, ext_emb + (i64)erow * E, (u64)E * sizeof(float));
        } else {
            if (!ids || ids[t] < 0 || (i64)ids[t] >= M.n_vocab) return -2;
            embed(ids[t], out_x + t * E);
            if (g_eval_err) return -3;
        }
    }
    return E;
}

float *bz_eval_emb(const float *x_in, i64 n, i64 pos, i64 want_logits) {
    if (!g_init_ok || !x_in || n <= 0 || pos < 0 || !g_kcache || !g_logits || M.n_vocab <= 0 || pos > g_ctx - n) return 0;
    if (g_has_nonresident && !g_tier_hooks.acquire_layer) return 0;
    const i64 E = M.n_embd;
    g_eval_err = 0;
    const i64 step = (g_gpu_hooks.gpu_forward && !g_has_nonresident) ? BZ_GPU_TMAX : BZ_TMAX;
    for (i64 i = 0; i < n; i += step) {
        i64 T = n - i < step ? n - i : step;
        bz_memcpy(b_x, x_in + i * E, (u64)(T * E) * sizeof(float));
        forward_chunk_x(T, pos + i, want_logits && i + T == n);
        if (g_eval_err) return 0;
    }
    return g_eval_err ? 0 : g_logits;
}

void bz_set_rope_delta(i64 rope_delta) {
    g_rope_delta = rope_delta;
}

float *bz_eval_mm(const i32 *ids, const float *ext_emb, const i32 *ext_row_ids,
                  i64 n, i64 pos, i64 want_logits) {
    if (!g_init_ok || n <= 0 || pos < 0 || !g_kcache || !g_logits || M.n_vocab <= 0 || pos > g_ctx - n) return 0;
    if (g_has_nonresident && !g_tier_hooks.acquire_layer) return 0;
    if (!ids && !ext_row_ids) return 0;
    g_eval_err = 0;
    const i64 step = (g_gpu_hooks.gpu_forward && !g_has_nonresident) ? BZ_GPU_TMAX : BZ_TMAX;
    for (i64 i = 0; i < n; i += step) {
        i64 T = n - i < step ? n - i : step;
        if (bz_embed_mm_step(ids ? ids + i : 0, ext_emb, ext_row_ids ? ext_row_ids + i : 0, T, b_x) < 0) {
            return 0;
        }
        forward_chunk_x(T, pos + i, want_logits && i + T == n);
        if (g_eval_err) return 0;
    }
    return g_eval_err ? 0 : g_logits;
}

float *bz_eval_mm_ex(const i32 *ids, const float *ext_emb, const i32 *ext_row_ids,
                     const i32 *pos_thw_flat, i64 rope_delta,
                     i64 n, i64 pos, i64 want_logits) {
    (void)pos_thw_flat;
    if (rope_delta != 0 || pos == 0) g_rope_delta = rope_delta;
    return bz_eval_mm(ids, ext_emb, ext_row_ids, n, pos, want_logits);
}

float *bz_eval(const i32 *ids, i64 n, i64 pos, i64 want_logits) {
    if (!g_init_ok || !ids || n <= 0 || pos < 0 || !g_kcache || !g_logits || M.n_vocab <= 0 || pos > g_ctx - n) return 0;
    if (g_has_nonresident && !g_tier_hooks.acquire_layer) return 0;
    for (i64 i = 0; i < n; i++) {
        if (ids[i] < 0 || (i64)ids[i] >= M.n_vocab) return 0;
    }
    g_eval_err = 0;
    const i64 step = (g_gpu_hooks.gpu_forward && !g_has_nonresident) ? BZ_GPU_TMAX : BZ_TMAX;
    for (i64 i = 0; i < n; i += step) {
        i64 T = n - i < step ? n - i : step;
        forward_chunk(ids + i, T, pos + i, want_logits && i + T == n);
        if (g_eval_err) return 0;
    }
    return g_eval_err ? 0 : g_logits;
}

i64 bz_eval_batch_argmax(const i32 *ids, i64 n, i64 pos, i32 *out_ids) {
    if (!g_init_ok || !ids || !out_ids || n <= 0 || n > BZ_GPU_TMAX || n > M.n_vocab || pos < 0 || pos > g_ctx - n) return -1;
    if (!g_gpu_hooks.gpu_forward || g_has_nonresident) return -2;
    const i64 E = M.n_embd;
    g_eval_err = 0;
    for (i64 t = 0; t < n; t++) {
        if (ids[t] < 0 || (i64)ids[t] >= M.n_vocab) return -3;
        embed(ids[t], b_x + t * E);
        if (g_eval_err) return -4;
    }
    int rc = g_gpu_hooks.gpu_forward(g_gpu_hooks.ctx, b_x, n, pos, 2, (float *)out_ids, 0, 0, 0);
    return rc == 0 ? n : (i64)rc;
}

i64 bz_embed_ids(const i32 *ids, i64 n, float *out_x) {
    if (!g_init_ok || !ids || !out_x || n <= 0) return -1;
    const i64 E = M.n_embd;
    g_eval_err = 0;
    for (i64 t = 0; t < n; t++) {
        if (ids[t] < 0 || (i64)ids[t] >= M.n_vocab) return -2;
        embed(ids[t], out_x + t * E);
        if (g_eval_err) return -3;
    }
    return E;
}

i64 bz_eval_subset(const i32 *ids, i64 n, i64 pos,
                   const i32 *cand_ids, i64 n_cand, float *out_scores) {
    if (!g_init_ok || !ids || n <= 0 || pos < 0 || !cand_ids || n_cand <= 0 || !out_scores ||
        !g_kcache || M.n_vocab <= 0 || pos > g_ctx - n) return -1;
    if (g_has_nonresident && !g_tier_hooks.acquire_layer) return -1;
    for (i64 i = 0; i < n; i++) {
        if (ids[i] < 0 || (i64)ids[i] >= M.n_vocab) return -1;
    }
    for (i64 c = 0; c < n_cand; c++) {
        if (cand_ids[c] < 0 || (i64)cand_ids[c] >= M.n_vocab) return -1;
    }
    g_eval_err = 0;
    if (g_gpu_hooks.gpu_forward && !g_has_nonresident) {
        for (i64 i = 0; i < n; i += BZ_GPU_TMAX) {
            i64 T = n - i < BZ_GPU_TMAX ? n - i : BZ_GPU_TMAX;
            int is_last = (i + T == n);
            for (i64 t = 0; t < T; t++) {
                embed(ids[i + t], b_x + t * M.n_embd);
                if (g_eval_err) return g_eval_err;
            }
            int rc = g_gpu_hooks.gpu_forward(g_gpu_hooks.ctx, b_x, T, pos + i, 0, 0,
                                             is_last ? cand_ids : 0, is_last ? n_cand : 0,
                                             is_last ? out_scores : 0);
            if (rc != 0) { g_eval_err = rc; return rc; }
        }
        return n_cand;
    }
    i64 last_T = 1;
    for (i64 i = 0; i < n; i += BZ_TMAX) {
        i64 T = n - i < BZ_TMAX ? n - i : BZ_TMAX;
        last_T = T;
        forward_chunk(ids + i, T, pos + i, 0);
        if (g_eval_err) return g_eval_err;
    }
    const i64 E = M.n_embd;
    rmsnorm(b_xn, b_x + (last_T - 1) * E, M.out_norm, E, M.eps);
    prep_in(b_xn, E, 1, E, &M.output, b_h);
    if (g_eval_err) return g_eval_err;
    if (g_gpu_hooks.matmul_subset) {
        int rc = g_gpu_hooks.matmul_subset(g_gpu_hooks.ctx, M.output.data, M.output.type,
                                           (u32)M.output.ne1, (u32)M.output.ne0,
                                           cand_ids, (u32)n_cand,
                                           b_act_d, b_act_qs, out_scores);
        if (rc == 0) return n_cand;
        g_eval_err = rc;
        return rc;
    }
    /* CPU fallback: score only the requested candidate rows */
    for (i64 c = 0; c < n_cand; c++) {
        i64 row = (i64)cand_ids[c];
        float tmp = 0.0f;
        mm_rows(&M.output, (const qblk_t *)b_q8, M.output.ne0 / 128, 1, &tmp - row, M.n_vocab, row, row + 1);
        out_scores[c] = tmp;
    }
    return n_cand;
}

i64 bz_argmax(const float *l) {
    if (!g_init_ok || !l || M.n_vocab <= 0) return -1;
    i64 best = 0;
    for (i64 i = 1; i < M.n_vocab; i++)
        if (l[i] > l[best]) best = i;
    return best;
}

/* ------------------------------------------------------------------ tokenizer */

static u32 cpt_flags(u32 c) {
    /* UZ bits: 1 N, 2 L, 4 M, 8 whitespace, 16 any */
    i64 lo = 0, hi = UZ_N - 1;
    if (c >= 0x110000) return 0;
    while (lo < hi) {
        i64 mid = (lo + hi + 1) / 2;
        if (uz_start[mid] <= c) lo = mid;
        else hi = mid - 1;
    }
    return uz_flags[lo];
}
#define FN 1
#define FL 2
#define FM 4
#define FW 8
#define FA 16

static i64 utf8_decode(const u8 *s, i64 n, u32 *out, i64 cap) {
    i64 i = 0, k = 0;
    while (i < n && k < cap) {
        u8 c = s[i];
        u32 cp;
        int len;
        if (c < 0x80) { cp = c; len = 1; }
        else if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; len = 2; }
        else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; len = 3; }
        else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; len = 4; }
        else { cp = c; len = 1; }  /* DIVERGE: llama.cpp throws on invalid UTF-8 */
        if (i + len > n) { cp = c; len = 1; }
        for (int j = 1; j < len; j++) cp = (cp << 6) | (s[i + j] & 0x3F);
        out[k++] = cp;
        i += len;
    }
    return k;
}

static int utf8_encode(u32 cp, u8 *o) {
    if (cp < 0x80) { o[0] = (u8)cp; return 1; }
    if (cp < 0x800) { o[0] = (u8)(0xC0 | (cp >> 6)); o[1] = (u8)(0x80 | (cp & 0x3F)); return 2; }
    if (cp < 0x10000) { o[0] = (u8)(0xE0 | (cp >> 12)); o[1] = (u8)(0x80 | ((cp >> 6) & 0x3F)); o[2] = (u8)(0x80 | (cp & 0x3F)); return 3; }
    o[0] = (u8)(0xF0 | (cp >> 18)); o[1] = (u8)(0x80 | ((cp >> 12) & 0x3F)); o[2] = (u8)(0x80 | ((cp >> 6) & 0x3F)); o[3] = (u8)(0x80 | (cp & 0x3F));
    return 4;
}

/* BPE one pre-tokenized word (codepoints cp[a..b)); appends token ids */
static i64 bpe_word(const u32 *cp, i64 a, i64 b, i32 *out, i64 k, i64 cap) {
    /* byte-encode the word's UTF-8 into the gpt2 mapped alphabet */
    i64 wl = 0;
    for (i64 i = a; i < b; i++) {
        u8 tmp[4];
        int n = utf8_encode(cp[i], tmp);
        for (int j = 0; j < n; j++) {
            u8 by = tmp[j];
            for (int z = 0; z < M.b2u_len[by]; z++) {
                if (wl < MAX_PROMPT_BYTES * 2) g_word[wl++] = M.b2u[by][z];
            }
        }
    }
    /* symbols: start offsets of each UTF-8 char; g_sym[2*i] = off, [2*i+1] = len */
    i64 ns = 0;
    for (i64 i = 0; i < wl;) {
        u8 c = g_word[i];
        int len = c < 0x80 ? 1 : (c & 0xE0) == 0xC0 ? 2 : (c & 0xF0) == 0xE0 ? 3 : 4;
        if (i + len > wl) len = (int)(wl - i);
        g_sym[2 * ns] = (i32)i;
        g_sym[2 * ns + 1] = len;
        ns++;
        i += len;
    }
    /* merge the lowest-rank adjacent pair (leftmost on ties) until none merges */
    for (;;) {
        i64 best = -1, best_rank = -1;
        for (i64 i = 0; i + 1 < ns; i++) {
            i64 r = merge_rank(g_word + g_sym[2 * i], (u64)g_sym[2 * i + 1], g_word + g_sym[2 * i + 2], (u64)g_sym[2 * i + 3]);
            if (r >= 0 && (best < 0 || r < best_rank)) { best = i; best_rank = r; }
        }
        if (best < 0) break;
        g_sym[2 * best + 1] += g_sym[2 * best + 3];
        for (i64 i = best + 1; i + 1 < ns; i++) { g_sym[2 * i] = g_sym[2 * i + 2]; g_sym[2 * i + 1] = g_sym[2 * i + 3]; }
        ns--;
    }
    for (i64 i = 0; i < ns && k < cap; i++) {
        i64 id = vocab_find(g_word + g_sym[2 * i], (u64)g_sym[2 * i + 1]);
        if (id >= 0) { out[k++] = (i32)id; continue; }
        /* llama.cpp fallback: one token per byte of the symbol */
        for (i32 j = 0; j < g_sym[2 * i + 1] && k < cap; j++) {
            i64 bid = vocab_find(g_word + g_sym[2 * i] + j, 1);
            if (bid >= 0) out[k++] = (i32)bid;
        }
    }
    return k;
}

static int is_ascii_ws(u8 c) {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

/* Choose a clean split offset in [1, max_bytes] when len > max_bytes.
 * Prefers exact pre-tokenizer boundaries (after '\n' before non-ws, or right before
 * a single space attached to the next word) and falls back to UTF-8 lead-byte boundaries. */
static i64 choose_tok_split(const u8 *text, i64 len, i64 max_bytes) {
    if (len <= max_bytes) return len;
    if (max_bytes <= 1) return 1;
    i64 min_cut = max_bytes > 8192 ? (max_bytes - 8192) : 1;

    for (i64 c = max_bytes; c >= min_cut; c--) {
        if (text[c - 1] == '\n' && !is_ascii_ws(text[c])) return c;
    }
    for (i64 c = max_bytes; c >= min_cut; c--) {
        if (text[c] == ' ' && !is_ascii_ws(text[c - 1]) &&
            (c + 1 < len) && !is_ascii_ws(text[c + 1])) {
            return c;
        }
    }
    for (i64 c = max_bytes; c >= min_cut; c--) {
        if (text[c - 1] == '\n' || (is_ascii_ws(text[c]) && !is_ascii_ws(text[c - 1]))) {
            return c;
        }
    }
    i64 c = max_bytes;
    while (c > 1 && (text[c] & 0xC0u) == 0x80u) c--;
    return c > 0 ? c : 1;
}

/* Single-chunk pre-tokenizer (len <= MAX_PROMPT_BYTES) + BPE */
static i64 bz_tokenize_chunk(const u8 *text, i64 len, i32 *out, i64 cap) {
    if (!g_init_ok || !text || len <= 0 || !out || cap <= 0 || !g_cpt || !g_word || !g_sym) return 0;
    if (len > MAX_PROMPT_BYTES) len = MAX_PROMPT_BYTES;
    const i64 n = utf8_decode(text, len, g_cpt, MAX_PROMPT_BYTES);
    const u32 OOR = 0xFFFFFFFFu;
#define CPT(p) ((p) < n ? g_cpt[p] : OOR)
#define FLG(p) ((p) < n ? cpt_flags(g_cpt[p]) : 0u)
    i64 k = 0, prev = 0, pos = 0;
    /* qwen35: words are [\p{L}\p{M}]+ and \p{M} is not punctuation; qwen2: \p{L}+ and it is */
    const u32 WL = M.pre_qwen2 ? FL : (FL | FM);
#define ADD(e) do { if ((e) > prev) k = bpe_word(g_cpt, prev, (e), out, k, cap); prev = (e); } while (0)
    while (pos < n && k < cap) {
        u32 c = CPT(pos);
        u32 f = FLG(pos);
        if (c == '\'' && pos + 1 < n) {
            u32 c1 = CPT(pos + 1);
            if (c1 >= 'A' && c1 <= 'Z') c1 += 32;
            if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') { ADD(pos + 2); pos += 2; continue; }
            if (pos + 2 < n) {
                u32 c2 = CPT(pos + 2);
                if (c2 >= 'A' && c2 <= 'Z') c2 += 32;
                if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) { ADD(pos + 3); pos += 3; continue; }
            }
        }
        /* [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ */
        if (!(c == '\r' || c == '\n' || (f & FN))) {
            u32 f1 = FLG(pos + 1);
            if ((f & WL) || (f1 & WL)) {
                pos++;
                while (FLG(pos) & WL) pos++;
                ADD(pos);
                continue;
            }
        }
        /* \p{N} */
        if (f & FN) { pos++; ADD(pos); continue; }
        /* <space>?[^\s\p{L}\p{M}\p{N}]+[\r\n]*   (qwen2: [^\s\p{L}\p{N}]) */
        u32 f2 = c == ' ' ? FLG(pos + 1) : f;
        if (!(f2 & (FW | WL | FN)) && f) {
            pos += (c == ' ');
            /* (FLG/CPT are macros that name their argument twice: never pass ++pos) */
            while (!(f2 & (FW | WL | FN)) && f2) { pos++; f2 = FLG(pos); }
            u32 c2 = CPT(pos);
            while (c2 == '\r' || c2 == '\n') { pos++; c2 = CPT(pos); }
            ADD(pos);
            continue;
        }
        i64 nws = 0, last_rn = 0;
        while (FLG(pos + nws) & FW) {
            u32 c2 = CPT(pos + nws);
            if (c2 == '\r' || c2 == '\n') last_rn = pos + nws + 1;
            nws++;
        }
        if (last_rn > 0) { pos = last_rn; ADD(pos); continue; }          /* \s*[\r\n]+ */
        if (nws > 1 && CPT(pos + nws) != OOR) { pos += nws - 1; ADD(pos); continue; }  /* \s+(?!\S) */
        if (nws > 0) { pos += nws; ADD(pos); continue; }                  /* \s+ */
        pos++;
        ADD(pos);
    }
#undef ADD
#undef CPT
#undef FLG
    return k;
}

/* qwen35 pre-tokenizer (unicode_regex_split_custom_qwen35) or the qwen2 regex, then BPE.
 * Streams arbitrarily long prompts in clean <= MAX_PROMPT_BYTES chunks up to out[cap]. */
i64 bz_tokenize(const u8 *text, i64 len, i32 *out, i64 cap) {
    if (!g_init_ok || !text || len <= 0 || !out || cap <= 0 || !g_cpt || !g_word || !g_sym) return 0;
    if (len <= MAX_PROMPT_BYTES) return bz_tokenize_chunk(text, len, out, cap);
    i64 total = 0;
    i64 off = 0;
    while (off < len && total < cap) {
        i64 rem_bytes = len - off;
        i64 chunk = (rem_bytes <= MAX_PROMPT_BYTES)
            ? rem_bytes
            : choose_tok_split(text + off, rem_bytes, MAX_PROMPT_BYTES);
        if (chunk <= 0) break;
        i64 got = bz_tokenize_chunk(text + off, chunk, out + total, cap - total);
        total += got;
        off += chunk;
    }
    return total;
}

static i64 push_text(const char *s, i32 *out, i64 k, i64 cap) {
    if (k < 0 || k >= cap) return k;
    return k + bz_tokenize((const u8 *)s, (i64)bz_strlen(s), out + k, cap - k);
}

i64 bz_chat_ids(const u8 *prompt, i64 think, i32 *out, i64 cap) {
    /* mistral3: <s>[INST]{prompt}[/INST]
     * qwen3/35: <|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n[\n</think>\n\n] */
    i64 k = 0;
    if (!g_init_ok || !prompt || !out || cap < 16 || !g_frag || !g_cpt || !g_word || !g_sym) return 0;
    if (M.mistral3) {
        if (M.bos >= 0) out[k++] = M.bos;
        if (M.inst_start >= 0) out[k++] = M.inst_start;
        i64 pl = (i64)bz_strlen((const char *)prompt);
        i64 rem = cap - k - 4;
        if (rem > 0 && pl > 0) k += bz_tokenize(prompt, pl, out + k, rem);
        if (k >= cap) return 0;
        if (M.inst_end >= 0) out[k++] = M.inst_end;
        return k;
    }
    out[k++] = M.im_start;
    {
        /* "user\n" + prompt is one raw-text fragment, exactly as llama.cpp splits around specials */
        i64 pl = (i64)bz_strlen((const char *)prompt);
        i64 rem = cap - k - 12;
        if (rem > 0) {
            if (pl <= MAX_PROMPT_BYTES - 5) {
                u8 *frag = g_frag;
                bz_memcpy(frag, "user\n", 5);
                if (pl > 0) bz_memcpy(frag + 5, prompt, (u64)pl);
                k += bz_tokenize_chunk(frag, pl + 5, out + k, rem);
            } else {
                i64 first = choose_tok_split(prompt, pl, MAX_PROMPT_BYTES - 5);
                u8 *frag = g_frag;
                bz_memcpy(frag, "user\n", 5);
                bz_memcpy(frag + 5, prompt, (u64)first);
                i64 n1 = bz_tokenize_chunk(frag, first + 5, out + k, rem);
                k += n1;
                rem -= n1;
                if (rem > 0 && first < pl) {
                    k += bz_tokenize(prompt + first, pl - first, out + k, rem);
                }
            }
        }
    }
    if (k + 12 > cap) return 0;
    if (k >= cap) return 0;
    out[k++] = M.im_end;
    k = push_text("\n", out, k, cap);
    if (k >= cap) return 0;
    out[k++] = M.im_start;
    k = push_text("assistant\n", out, k, cap);
    if (k >= cap) return 0;
    out[k++] = M.think;
    if (think) {
        k = push_text("\n", out, k, cap);
    } else {
        k = push_text("\n\n", out, k, cap);
        if (k >= cap) return 0;
        out[k++] = M.think_end;
        k = push_text("\n\n", out, k, cap);
    }
    return k;
}

i64 bz_piece(i64 id, u8 *buf, i64 cap) {
    if (!g_init_ok || !buf || cap <= 0 || id < 0 || id >= M.n_vocab || !M.tok_txt || !M.tok_len || !M.tok_type) return 0;
    const u8 *s = M.tok_txt[id];
    u64 n = M.tok_len[id];
    u8 ty = M.tok_type[id];
    if (ty == 3) return 0;                       /* control: llama.cpp token_to_piece(special=false) */
    i64 k = 0;
    if (ty == 4) {                               /* user-defined: raw text */
        for (u64 i = 0; i < n && k < cap; i++) buf[k++] = s[i];
        return k;
    }
    u32 cps[256];
    i64 nc = utf8_decode(s, (i64)n, cps, 256);
    for (i64 i = 0; i < nc && k < cap; i++) {
        u32 c = cps[i];
        if (c < 512 && M.u2b[c] >= 0) buf[k++] = (u8)M.u2b[c];
        else { u8 t[4]; int m = utf8_encode(c, t); for (int j = 0; j < m && k < cap; j++) buf[k++] = t[j]; }
    }
    return k;
}

i64 bz_token_id(const char *text) {
    if (!g_init_ok || !text || !M.vh) return -1;
    return vocab_find((const u8 *)text, bz_strlen(text));
}

/* ------------------------------------------------------------------ init */

static void build_b2u(void) {
    int n = 0;
    for (int b = 0; b < 256; b++) {
        u32 cp;
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) cp = (u32)b;
        else cp = 256u + (u32)n++;
        M.b2u_len[b] = (u8)utf8_encode(cp, M.b2u[b]);
    }
    for (int i = 0; i < 512; i++) M.u2b[i] = -1;
    n = 0;
    for (int b = 0; b < 256; b++) {
        u32 cp;
        if ((b >= 0x21 && b <= 0x7E) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE && b <= 0xFF)) cp = (u32)b;
        else cp = 256u + (u32)n++;
        M.u2b[cp] = (i16)b;
    }
}

static u32 pow2_at_least(u64 n) {
    if (n > (1ULL << 31)) return 0;
    u32 p = 1;
    while ((u64)p < n) p <<= 1;
    return p;
}

static void bz_reset_state(void) {
    bz_memset(&M, 0, sizeof(M));
    g_ctx = 0;
    g_kcache = 0; g_vcache = 0; g_kcache_q = 0; g_vcache_q = 0; g_kcache_s = 0; g_vcache_s = 0;
    g_kv_quant = 0;
    g_ssm = 0; g_conv = 0; g_logits = 0;
    b_x = 0; b_xn = 0; b_h = 0; b_big = 0; b_z = 0; b_g = 0; b_u = 0;
    b_o = 0; b_k = 0; b_v = 0; b_al = 0; b_be = 0; b_att = 0;
    b_q8 = 0; b_act_d = 0; b_act_qs = 0; w_scores = 0; w_conv = 0;
    g_ids = 0; g_ids_cap = 0; g_cpt = 0; g_word = 0; g_sym = 0; g_frag = 0;
    g_ti = 0; g_nt = 0;
    g_nparts = 0; g_data_start = 0;
    g_ar_base = g_ar_cur = g_ar_end = 0;
    s_pos = s_chat_pos = s_next = s_ngen = s_need = 0;
    s_maxtok = 256;
    g_init_ok = 0;
    g_has_nonresident = 0;
    g_eval_err = 0;
    bz_lora_clear_all();
}

static int g_gpu_only_kv = 0;
void bz_set_gpu_only_kv(int on) { g_gpu_only_kv = on ? 1 : 0; }
void bz_set_kv_quant(int mode) { g_kv_quant_req = (mode == 1) ? 1 : 0; }
int  bz_get_kv_quant(void) { return g_kv_quant; }

/* small F32 operand (DeltaNet alpha/beta) that a mixed-precision export stored as Q8_0:
 * dequantise once into the arena (a resident copy; off stays NONE so tier hooks keep it) */
static const float *get_layer_f32_q8(const char *name, i64 n, u64 *out_off, u64 *min_off, int *nonres) {
    tinfo_t *t = find_t(name);
    if (!t || t->type != TYPE_Q8_0) return get_layer_f32(name, n, out_off, min_off, nonres);
    u64 cnt = 1;
    for (u32 i = 0; i < t->nd; i++) {
        if (t->ne[i] != 0 && cnt > UINT64_MAX / t->ne[i]) { g_err = E_SHAPE; return 0; }
        cnt *= t->ne[i];
    }
    if (n < 0 || cnt != (u64)n || t->ne[0] % 128) { g_err = E_SHAPE; return 0; }
    u64 tb = t_bytes(t);
    if (t->off > UINT64_MAX - g_data_start || tb == UINT64_MAX) { g_err = E_PARTS; return 0; }
    const u8 *p = file_ptr(g_data_start + t->off, tb);
    if (!p) { g_err = E_PARTS; return 0; }
    float *dst = (float *)ar_alloc(cnt * 4ULL);
    if (!dst) { g_err = E_OOM; return 0; }
    dequant_row(p, TYPE_Q8_0, (i64)cnt, dst);
    if (out_off) *out_off = BZ_OFF_NONE;
    return dst;
}

static i64 bz_init_inner(const u8 *model, u64 size, u8 *arena, u64 arena_size, i64 ctx) {
    g_err = 0;
    g_eval_err = 0;
    if (!model || size < 16) return E_FORMAT;
    if (!arena || arena_size < 64) return E_OOM;
    tp_w = 0; tp_out = 0; tp_beg = 0; tp_end = 0;
    {
        u32 g = __atomic_load_n(&tp_gen, __ATOMIC_ACQUIRE);
        for (i64 i = 1; i < BZ_MAX_CPUS; i++)
            __atomic_store_n(&tp_done[i].done, g, __ATOMIC_RELEASE);
    }
    bz_reset_state();
    g_ar_base = g_ar_cur = arena;
    g_ar_end = arena + arena_size;
    if (ctx < 64) ctx = 64;
    if ((u64)ctx > arena_size / 4ULL) return E_OOM;
    g_ctx = ctx;

    /* parts */
    if (bz_memeq(model, "GGUF", 4)) {
        g_nparts = 1;
        g_part_ptr[0] = model;
        g_part_off[0] = 0;
        g_part_off[1] = size;
    } else if (bz_memeq(model, "BZPARTS1", 8)) {
        u64 n = 0;
        bz_memcpy(&n, model + 8, 8);
        if (n < 1 || n > MAX_PARTS || n > (size - 16) / 16) return E_PARTS;
        g_nparts = (i64)n;
        g_part_off[0] = 0;
        for (i64 i = 0; i < g_nparts; i++) {
            u64 ptr_u = 0, psz = 0;
            bz_memcpy(&ptr_u, model + 16 + (u64)i * 16, 8);
            bz_memcpy(&psz,   model + 24 + (u64)i * 16, 8);
            if (ptr_u == 0 || psz == 0 || psz > 0x7FFFFFFFFFFFFFFFULL - g_part_off[i]) {
                return E_PARTS;
            }
            g_part_ptr[i] = (const u8 *)(uintptr_t)ptr_u;
            g_part_off[i + 1] = g_part_off[i] + psz;
        }
        if (g_part_off[1] < 4 || !bz_memeq(g_part_ptr[0], "GGUF", 4)) return E_FORMAT;
    } else {
        return E_FORMAT;
    }

    rd_t r = { g_part_ptr[0] + 4, g_part_ptr[0] + (g_part_off[1] - g_part_off[0]), 0 };
    u32 ver = (u32)rd_u(&r, 4);
    if (r.bad || ver < 2) return E_FORMAT;
    u64 nt_u = rd_u(&r, 8), nkv_u = rd_u(&r, 8);
    if (r.bad || nt_u > MAX_TENSORS || nkv_u > (u64)(r.end - r.p) / 12ULL) return E_FORMAT;
    i64 nt = (i64)nt_u;
    u64 align = 32;
    int arch_ok = 0;
    const u8 *sign_vals = 0, *sign_w = 0, *wnames = 0, *inames = 0;
    u64 n_sign_vals = 0, n_sign_w = 0, n_wnames = 0, n_inames = 0;
    const u8 *toks = 0, *types = 0, *merges = 0;
    u64 n_toks = 0, n_types = 0, n_merges = 0;
    M.bos = -1;
    M.eos = 248046; M.eot = 248044;
    M.fa_interval = 4;
    float y_ext = -1.0f, y_attn = 1.0f, y_bf = 32.0f, y_bs = 1.0f;
    int y_apply_scale = -1; /* -1 = arch default (0 for mistral3, 1 for qwen3/qwen35) */
    int pre_ok = 1;
    int pre_tekken = 0;
    int awz_policy = 0;   /* awzeal QAT export (AitherBits/AitherCore): implicit Hadamard on PTQ1_0/PTQ2_A32 */
    for (u64 i = 0; i < nkv_u && !r.bad; i++) {
        u64 kl;
        const u8 *k = rd_str(&r, &kl);
        u32 t = (u32)rd_u(&r, 4);
        if (r.bad) break;
        /* "<arch>.<key>": ap = length of the arch prefix (mistral3 / qwen35 / qwen3), 0 = not an arch key */
        u64 ap = (kl > 9 && bz_memeq(k, "mistral3.", 9)) ? 9
               : (kl > 7 && bz_memeq(k, "qwen35.", 7)) ? 7
               : (kl > 6 && bz_memeq(k, "qwen3.", 6)) ? 6 : 0;
#define KEY(z) str_is(k, kl, z)
#define AKEY(z) (ap && str_is(k + ap, kl - ap, z))
        if (KEY("general.architecture")) {
            if (t != 8) return E_FORMAT;
            u64 l; const u8 *s = rd_str(&r, &l);
            if (r.bad) break;
            arch_ok = str_is(s, l, "qwen35") ? 1 : str_is(s, l, "qwen3") ? 2 : str_is(s, l, "mistral3") ? 3 : 0;
        } else if (KEY("general.alignment")) {
            i64 al = rd_int(&r, t);
            if (al <= 0 || ((u64)al & ((u64)al - 1ULL)) != 0) return E_FORMAT;
            align = (u64)al;
        } else if (KEY("tokenizer.ggml.pre") && t == 8) {
            u64 l; const u8 *s = rd_str(&r, &l);
            if (r.bad) break;
            M.pre_qwen2 = str_is(s, l, "qwen2");
            pre_tekken = str_is(s, l, "tekken") || str_is(s, l, "mistral") || str_is(s, l, "gpt2") || str_is(s, l, "default");
            pre_ok = M.pre_qwen2 || str_is(s, l, "qwen35") || pre_tekken;
        } else if (AKEY("rope.scaling.type") && t == 8) {
            u64 l; const u8 *s = rd_str(&r, &l);
            if (r.bad) break;
            if (str_is(s, l, "yarn")) M.yarn = 1;
            else if (!str_is(s, l, "none")) pre_ok = 0;   /* linear etc.: not implemented, refuse */
        } else if (AKEY("rope.scaling.factor")) M.rope_factor = rd_f32(&r, t);
        else if (AKEY("rope.scaling.original_context_length")) M.y_ctx_orig = rd_int(&r, t);
        else if (AKEY("rope.scaling.yarn_ext_factor")) y_ext = rd_f32(&r, t);
        else if (AKEY("rope.scaling.yarn_attn_factor")) y_attn = rd_f32(&r, t);
        else if (AKEY("rope.scaling.yarn_beta_fast")) y_bf = rd_f32(&r, t);
        else if (AKEY("rope.scaling.yarn_beta_slow")) y_bs = rd_f32(&r, t);
        else if (AKEY("rope.scaling.yarn_apply_scale")) y_apply_scale = (int)rd_int(&r, t);
        else if (AKEY("rope.scaling.llama_4_scaling_beta") || AKEY("attention.llama_4_scaling_beta")) M.llama4_beta = rd_f32(&r, t);
        else if (AKEY("attention.llama_4_scaling_orig_ctx")) M.llama4_orig_ctx = rd_int(&r, t);
        else if (AKEY("context_length")) M.ctx_train = rd_int(&r, t);
        else if (AKEY("block_count")) M.n_layer = rd_int(&r, t);
        else if (AKEY("embedding_length")) M.n_embd = rd_int(&r, t);
        else if (AKEY("feed_forward_length")) M.n_ff = rd_int(&r, t);
        else if (AKEY("attention.head_count")) M.n_head = rd_int(&r, t);
        else if (AKEY("attention.head_count_kv")) M.n_head_kv = rd_int(&r, t);
        else if (AKEY("attention.key_length")) M.head_dim = rd_int(&r, t);
        else if (AKEY("rope.dimension_count")) M.n_rot = rd_int(&r, t);
        else if (AKEY("rope.freq_base")) M.rope_base = rd_f32(&r, t);
        else if (AKEY("attention.layer_norm_rms_epsilon")) M.eps = rd_f32(&r, t);
        else if (AKEY("ssm.conv_kernel")) M.conv_k = rd_int(&r, t);
        else if (AKEY("ssm.state_size")) M.d_state = rd_int(&r, t);
        else if (AKEY("ssm.group_count")) M.n_group = rd_int(&r, t);
        else if (AKEY("ssm.time_step_rank")) M.dt_rank = rd_int(&r, t);
        else if (AKEY("ssm.inner_size")) M.d_inner = rd_int(&r, t);
        else if (AKEY("full_attention_interval")) M.fa_interval = rd_int(&r, t);
        else if (AKEY("rope.dimension_sections") && t == 9) {
            u32 et = (u32)rd_u(&r, 4); u64 n = rd_u(&r, 8);
            for (u64 j = 0; j < n && !r.bad; j++) { i64 v = rd_int(&r, et); if (j < 4) M.sections[j] = (i32)v; }
        } else if (KEY("prism.hadamard.block_size")) M.had_block = rd_int(&r, t);
        else if (KEY("prism.hadamard.version")) M.had_version = (int)rd_int(&r, t);
        else if (KEY("prism.hadamard.tied_output")) M.tied_output = (int)rd_int(&r, t);
        else if (KEY("prism.hadamard.gdn_v_grouped")) M.gdn_grouped = (int)rd_int(&r, t);
        else if (t == 9 && (KEY("prism.hadamard.sign_values") || KEY("prism.hadamard.sign_widths") ||
                            KEY("prism.hadamard.weight_names") || KEY("prism.hadamard.inverse_weight_names") ||
                            KEY("tokenizer.ggml.tokens") || KEY("tokenizer.ggml.token_type") || KEY("tokenizer.ggml.merges"))) {
            u32 et = (u32)rd_u(&r, 4); u64 n = rd_u(&r, 8);
            if (r.bad) break;
            const u8 *start = r.p;
            if (KEY("prism.hadamard.sign_values")) { sign_vals = start; n_sign_vals = n; if (et != 5) return E_FORMAT; }
            else if (KEY("prism.hadamard.sign_widths")) { sign_w = start; n_sign_w = n; if (et != 5) return E_FORMAT; }
            else if (KEY("prism.hadamard.weight_names")) { wnames = start; n_wnames = n; if (et != 8) return E_FORMAT; }
            else if (KEY("prism.hadamard.inverse_weight_names")) { inames = start; n_inames = n; if (et != 8) return E_FORMAT; }
            else if (KEY("tokenizer.ggml.tokens")) { toks = start; n_toks = n; if (et != 8) return E_FORMAT; }
            else if (KEY("tokenizer.ggml.token_type")) { types = start; n_types = n; if (et != 5) return E_FORMAT; }
            else { merges = start; n_merges = n; if (et != 8) return E_FORMAT; }
            /* skip the payload */
            if (et == 8) { for (u64 j = 0; j < n && !r.bad; j++) { u64 l; rd_str(&r, &l); } }
            else {
                u64 esz = (u64)type_size(et);
                if (esz == 0 || r.p > r.end || n > (u64)(r.end - r.p) / esz) { r.bad = 1; break; }
                r.p += n * esz;
            }
        } else if (KEY("tokenizer.ggml.bos_token_id")) M.bos = (i32)rd_int(&r, t);
        else if (KEY("tokenizer.ggml.eos_token_id")) M.eos = (i32)rd_int(&r, t);
        else if (KEY("tokenizer.ggml.padding_token_id")) M.eot = (i32)rd_int(&r, t);
        else if (KEY("awzeal.quant.policy")) { awz_policy = 1; rd_skip(&r, t); }
        else rd_skip(&r, t);
#undef KEY
#undef AKEY
    }
    if (r.bad) return E_FORMAT;
    if (!arch_ok) return E_ARCH;
    if (!pre_ok || (pre_tekken && arch_ok != 3)) return E_FORMAT;
    M.dense = (arch_ok == 2 || arch_ok == 3);
    M.mistral3 = (arch_ok == 3);
    if (M.mistral3 && M.llama4_orig_ctx <= 0) {
        M.llama4_orig_ctx = M.y_ctx_orig > 0 ? M.y_ctx_orig : M.ctx_train;
    }

    g_ti = (tinfo_t *)ar_alloc(sizeof(tinfo_t) * (u64)nt);
    if (!g_ti) return E_OOM;
    g_nt = nt;
    for (i64 i = 0; i < nt && !r.bad; i++) {
        tinfo_t *ti = &g_ti[i];
        ti->name = rd_str(&r, &ti->nlen);
        ti->nd = (u32)rd_u(&r, 4);
        if (r.bad || ti->nd > 4) return E_FORMAT;
        for (u32 j = 0; j < 4; j++) ti->ne[j] = 1;
        for (u32 j = 0; j < ti->nd; j++) ti->ne[j] = rd_u(&r, 8);
        ti->type = (u32)rd_u(&r, 4);
        ti->off = rd_u(&r, 8);
    }
    if (r.bad) return E_FORMAT;
    if (align == 0 || (align & (align - 1ULL)) != 0) return E_FORMAT;
    {
        u64 hdr_end = (u64)(r.p - g_part_ptr[0]);
        if (hdr_end > UINT64_MAX - (align - 1ULL)) return E_FORMAT;
        g_data_start = (hdr_end + align - 1ULL) & ~(align - 1ULL);
    }

    if (M.n_rot == 0) M.n_rot = M.head_dim;   /* qwen3 GGUFs omit rope.dimension_count */
    /* hparams sanity: qwen35 (27B: E 5120, 4B: E 2560) or dense qwen3 (Bonsai 1.7B / 4B) */
    if (M.n_layer <= 0 || M.n_layer > MAX_LAYERS || M.n_embd <= 0 || M.n_embd > (1LL << 20) || M.n_embd % 128 ||
        M.head_dim <= 0 || M.head_dim > 4096 || M.head_dim % 8 || M.n_head <= 0 || M.n_head > 4096 ||
        M.n_head_kv <= 0 || M.n_head_kv > 4096 || M.n_head % M.n_head_kv ||
        M.n_rot <= 0 || M.n_rot > M.head_dim || M.n_rot % 2 || M.n_ff <= 0 || M.n_ff > (1LL << 22) || M.n_ff % 128)
        return E_SHAPE;
    if (!M.dense) {
        if (M.d_state <= 0 || M.d_state > 4096 || M.d_state % 8 || M.n_group <= 0 || M.dt_rank <= 0 || M.dt_rank > 4096 ||
            M.dt_rank % M.n_group || M.conv_k < 2 || M.conv_k > 256 ||
            M.d_inner != M.d_state * M.dt_rank || M.fa_interval <= 0)
            return E_SHAPE;
        M.key_dim = M.d_state * M.n_group;
        M.v_dim = M.d_inner;
        M.conv_ch = 2 * M.key_dim + M.v_dim;
    }
    if (!bz_is_finite_f32(M.eps)) return E_FORMAT;
    if (M.eps <= 0.0f) M.eps = 1e-6f;
    if (!bz_is_finite_f32(M.rope_base) || !(M.rope_base > 0.0f)) return E_FORMAT;
    if (M.yarn) {
        /* llama.cpp: freq_scale = 1/factor, ext_factor 1 for YaRN (cparams default -1), attn_factor 1,
         * beta_fast 32, beta_slow 1, n_ctx_orig = original_context_length (else n_ctx_train);
         * ggml_rope_yarn_corr_dims and the mscale of rope_yarn */
        if (M.rope_base <= 1.0f) return E_FORMAT;
        if (!bz_is_finite_f32(M.rope_factor) || !(M.rope_factor > 0.0f)) return E_FORMAT;
        if (!bz_is_finite_f32(y_ext) || !bz_is_finite_f32(y_attn) ||
            !bz_is_finite_f32(y_bf) || !bz_is_finite_f32(y_bs)) return E_FORMAT;
        if (!(y_bf > 0.0f) || !(y_bs > 0.0f)) return E_FORMAT;
        if (M.y_ctx_orig <= 0) M.y_ctx_orig = M.ctx_train;
        if (M.y_ctx_orig <= 0) return E_FORMAT;
        M.y_fs = 1.0f / M.rope_factor;
        if (!bz_is_finite_f32(M.y_fs) || !(M.y_fs > 0.0f)) return E_FORMAT;
        M.y_ext = y_ext < 0.0f ? 1.0f : y_ext;
        M.y_attn = y_attn;
        M.y_beta_fast = y_bf;
        M.y_beta_slow = y_bs;
        const double nd = (double)M.n_rot, lb = 2.0 * d_log((double)M.rope_base), tp = 2.0 * 3.14159265358979323846;
        float c0 = (float)(nd * d_log((double)M.y_ctx_orig / ((double)y_bf * tp)) / lb);
        float c1 = (float)(nd * d_log((double)M.y_ctx_orig / ((double)y_bs * tp)) / lb);
        c0 = __builtin_floorf(c0);
        c1 = __builtin_ceilf(c1);
        M.y_corr0 = c0 > 0.0f ? c0 : 0.0f;
        M.y_corr1 = c1 < (float)(M.n_rot - 1) ? c1 : (float)(M.n_rot - 1);
        int apply_sc = (y_apply_scale >= 0) ? y_apply_scale : (M.mistral3 ? 0 : 1);
        M.y_mscale = apply_sc ? (M.y_attn * (1.0f + 0.1f * (float)d_log(1.0 / (double)M.y_fs))) : M.y_attn;
        if (!bz_is_finite_f32(M.y_mscale)) return E_FORMAT;
    }

    /* Hadamard metadata: folded weight names, inverse table, sign vectors per width */
    if (wnames) {
        rd_t w = { wnames, r.end, 0 };
        for (u64 i = 0; i < n_wnames; i++) {
            u64 l; const u8 *s = rd_str(&w, &l);
            if (w.bad) return E_FORMAT;
            for (i64 j = 0; j < nt; j++)
                if (g_ti[j].nlen == l && bz_memeq(g_ti[j].name, s, l)) g_ti[j].folded = 1;
        }
        /* a power of two the activation blocks tile: 1024 (27B) or 512 (4B) */
        if (M.had_block < 128 || M.had_block > 4096 || (M.had_block & (M.had_block - 1))) return E_FORMAT;
    }
    /* prism.hadamard.version 2 <=> tied_output: the head is the latent token_embd, read through
     * the forward transform (it joins the forward table) */
    if ((M.had_version == 2) != (M.tied_output != 0)) return E_FORMAT;
    if (M.had_version < 0 || M.had_version > 2) return E_FORMAT;
    if (inames) {
        rd_t w = { inames, r.end, 0 };
        for (u64 i = 0; i < n_inames; i++) {
            u64 l; const u8 *s = rd_str(&w, &l);
            if (w.bad) return E_FORMAT;
            if (str_is(s, l, "token_embd.weight")) M.embd_inverse = 1;
            else return E_FORMAT;
        }
    }
    if (wnames || inames) {
        if (!sign_vals || !sign_w) return E_FORMAT;
        if (M.had_block < 128 || M.had_block > 4096 || (M.had_block & (M.had_block - 1))) return E_FORMAT;
        if (n_sign_w > 8) return E_FORMAT;
        u64 off = 0;
        for (u64 i = 0; i < n_sign_w; i++) {
            i32 width = (i32)(sign_w[4 * i] | (sign_w[4 * i + 1] << 8) | (sign_w[4 * i + 2] << 16) | ((u32)sign_w[4 * i + 3] << 24));
            if (width <= 0 || (u64)width > n_sign_vals - off || width % M.had_block || M.n_sign >= 8) return E_FORMAT;
            float *dst = (float *)ar_alloc((u64)width * 4);
            if (!dst) return E_OOM;
            for (i32 j = 0; j < width; j++) {
                const u8 *p = sign_vals + 4 * (off + (u64)j);
                i32 v = (i32)(p[0] | (p[1] << 8) | (p[2] << 16) | ((u32)p[3] << 24));
                dst[j] = (float)v;
            }
            for (i64 k = 0; k < M.n_sign; k++)
                if (M.sign_w[k] == width) return E_FORMAT;
            M.sign[M.n_sign] = dst;
            M.sign_w[M.n_sign++] = width;
            off += (u64)width;
        }
        if (off != n_sign_vals) return E_FORMAT;
    }
    /* awzeal QAT exports (awzeal.quant.policy, e.g. AitherBits dense-ptq1-kl-qat) carry only
     * prism.hadamard.block_size: every PTQ1_0 weight was stored as W_rot = W H (normalised
     * Sylvester H per block, no sign vector), every other matmul weight (Q8_0) is unrotated.
     * Fold exactly the PTQ1_0 tensors with a unit sign vector per input width. GGUFs that carry
     * an explicit prism.hadamard table (Bonsai 2 / 2.5) never take this path. */
    if (awz_policy && !wnames && !inames && M.had_block > 0) {
        if (M.had_block < 128 || M.had_block > 4096 || (M.had_block & (M.had_block - 1))) return E_FORMAT;
        for (i64 j = 0; j < nt; j++) {
            tinfo_t *ti = &g_ti[j];
            if ((ti->type != TYPE_PTQ1_0 && ti->type != TYPE_PTQ2_A32) || ti->nd != 2) continue;
            const i64 width = (i64)ti->ne[0];
            if (width <= 0 || width % M.had_block) return E_FORMAT;
            ti->folded = 1;
            if (sign_for(width)) continue;
            if (M.n_sign >= 8) return E_FORMAT;
            float *dst = (float *)ar_alloc((u64)width * 4);
            if (!dst) return E_OOM;
            for (i64 i = 0; i < width; i++) dst[i] = 1.0f;
            M.sign[M.n_sign] = dst;
            M.sign_w[M.n_sign++] = width;
        }
    }

    /* weights */
    const i64 E = M.n_embd, F = M.n_ff, H = M.n_head, HK = M.n_head_kv, D = M.head_dim;
    {
        tinfo_t *te = find_t("token_embd.weight");
        if (!te || te->nd != 2 || te->ne[0] != (u64)E || te->ne[1] == 0 || te->ne[1] > (1ULL << 29)) return E_TENSOR;
        M.n_vocab = (i64)te->ne[1];
    }
    M.tok_embd = get_w("token_embd.weight", E, M.n_vocab);
    if (g_err) return g_err;
    if (!blk_bytes(M.tok_embd.type)) return E_FORMAT;
    if (find_t("output.weight")) {
        if (M.tied_output) return E_FORMAT;
        M.output = get_w("output.weight", E, M.n_vocab);
        if (g_err) return g_err;
    } else {
        /* tied head. A latent (inverse-listed) table is only a valid head under tied_output,
         * where the forward transform applies to it; otherwise it is a plain tied embedding */
        if (M.embd_inverse && !M.tied_output) return E_FORMAT;
        M.output = M.tok_embd;
        M.output.folded = M.tied_output;
    }
    M.out_norm = get_f32("output_norm.weight", E);
    if (g_err) return g_err;
    i64 na = 0, nr = 0;
    for (i64 il = 0; il < M.n_layer; il++) {
        layer_t *L = &M.L[il];
        u64 min_off = BZ_OFF_NONE;
        L->off_attn_norm = L->off_post_norm = BZ_OFF_NONE;
        L->off_wq = L->off_wk = L->off_wv = L->off_wo = BZ_OFF_NONE;
        L->off_q_norm = L->off_k_norm = BZ_OFF_NONE;
        L->off_wqkv = L->off_wgate = L->off_wout = BZ_OFF_NONE;
        L->off_alpha = L->off_beta = L->off_conv = L->off_dt = L->off_ssm_a = L->off_ssm_norm = BZ_OFF_NONE;
        L->off_fgate = L->off_fup = L->off_fdown = BZ_OFF_NONE;

        L->rec = !M.dense && ((il + 1) % M.fa_interval) != 0;
        L->attn_norm = get_layer_f32(tname((int)il, "attn_norm.weight"), E, &L->off_attn_norm, &min_off, &L->nonresident);
        /* the pre-FFN norm: qwen35 post_attention_norm, qwen3 ffn_norm */
        L->post_norm = get_layer_f32(tname((int)il, M.dense ? "ffn_norm.weight" : "post_attention_norm.weight"), E, &L->off_post_norm, &min_off, &L->nonresident);
        if (M.dense) {
            L->slot = (int)na++;
            L->wq = get_layer_w(tname((int)il, "attn_q.weight"), E, H * D, &L->off_wq, &min_off, &L->nonresident);
            L->wk = get_layer_w(tname((int)il, "attn_k.weight"), E, HK * D, &L->off_wk, &min_off, &L->nonresident);
            L->wv = get_layer_w(tname((int)il, "attn_v.weight"), E, HK * D, &L->off_wv, &min_off, &L->nonresident);
            L->wo = get_layer_w(tname((int)il, "attn_output.weight"), H * D, E, &L->off_wo, &min_off, &L->nonresident);
            if (!M.mistral3 || find_t(tname((int)il, "attn_q_norm.weight"))) {
                L->q_norm = get_layer_f32(tname((int)il, "attn_q_norm.weight"), D, &L->off_q_norm, &min_off, &L->nonresident);
            }
            if (!M.mistral3 || find_t(tname((int)il, "attn_k_norm.weight"))) {
                L->k_norm = get_layer_f32(tname((int)il, "attn_k_norm.weight"), D, &L->off_k_norm, &min_off, &L->nonresident);
            }
        } else if (L->rec) {
            L->slot = (int)nr++;
            L->wqkv = get_layer_w(tname((int)il, "attn_qkv.weight"), E, M.conv_ch, &L->off_wqkv, &min_off, &L->nonresident);
            L->wgate = get_layer_w(tname((int)il, "attn_gate.weight"), E, M.v_dim, &L->off_wgate, &min_off, &L->nonresident);
            L->wout = get_layer_w(tname((int)il, "ssm_out.weight"), M.v_dim, E, &L->off_wout, &min_off, &L->nonresident);
            L->alpha = get_layer_f32_q8(tname((int)il, "ssm_alpha.weight"), E * M.dt_rank, &L->off_alpha, &min_off, &L->nonresident);
            L->beta = get_layer_f32_q8(tname((int)il, "ssm_beta.weight"), E * M.dt_rank, &L->off_beta, &min_off, &L->nonresident);
            L->conv = get_layer_f32(tname((int)il, "ssm_conv1d.weight"), M.conv_k * M.conv_ch, &L->off_conv, &min_off, &L->nonresident);
            L->dt = get_layer_f32(tname((int)il, "ssm_dt.bias"), M.dt_rank, &L->off_dt, &min_off, &L->nonresident);
            L->ssm_a = get_layer_f32(tname((int)il, "ssm_a"), M.dt_rank, &L->off_ssm_a, &min_off, &L->nonresident);
            L->ssm_norm = get_layer_f32(tname((int)il, "ssm_norm.weight"), M.d_state, &L->off_ssm_norm, &min_off, &L->nonresident);
        } else {
            L->slot = (int)na++;
            L->wq = get_layer_w(tname((int)il, "attn_q.weight"), E, H * D * 2, &L->off_wq, &min_off, &L->nonresident);
            L->wk = get_layer_w(tname((int)il, "attn_k.weight"), E, HK * D, &L->off_wk, &min_off, &L->nonresident);
            L->wv = get_layer_w(tname((int)il, "attn_v.weight"), E, HK * D, &L->off_wv, &min_off, &L->nonresident);
            L->wo = get_layer_w(tname((int)il, "attn_output.weight"), H * D, E, &L->off_wo, &min_off, &L->nonresident);
            L->q_norm = get_layer_f32(tname((int)il, "attn_q_norm.weight"), D, &L->off_q_norm, &min_off, &L->nonresident);
            L->k_norm = get_layer_f32(tname((int)il, "attn_k_norm.weight"), D, &L->off_k_norm, &min_off, &L->nonresident);
        }
        L->fgate = get_layer_w(tname((int)il, "ffn_gate.weight"), E, F, &L->off_fgate, &min_off, &L->nonresident);
        L->fup = get_layer_w(tname((int)il, "ffn_up.weight"), E, F, &L->off_fup, &min_off, &L->nonresident);
        L->fdown = get_layer_w(tname((int)il, "ffn_down.weight"), F, E, &L->off_fdown, &min_off, &L->nonresident);
        if (g_err) return g_err;
        if (min_off != BZ_OFF_NONE) {
            L->layer_file_off = min_off;
            if (L->off_attn_norm != BZ_OFF_NONE) L->off_attn_norm -= min_off;
            if (L->off_post_norm != BZ_OFF_NONE) L->off_post_norm -= min_off;
            if (L->off_wq != BZ_OFF_NONE) L->off_wq -= min_off;
            if (L->off_wk != BZ_OFF_NONE) L->off_wk -= min_off;
            if (L->off_wv != BZ_OFF_NONE) L->off_wv -= min_off;
            if (L->off_wo != BZ_OFF_NONE) L->off_wo -= min_off;
            if (L->off_q_norm != BZ_OFF_NONE) L->off_q_norm -= min_off;
            if (L->off_k_norm != BZ_OFF_NONE) L->off_k_norm -= min_off;
            if (L->off_wqkv != BZ_OFF_NONE) L->off_wqkv -= min_off;
            if (L->off_wgate != BZ_OFF_NONE) L->off_wgate -= min_off;
            if (L->off_wout != BZ_OFF_NONE) L->off_wout -= min_off;
            if (L->off_alpha != BZ_OFF_NONE) L->off_alpha -= min_off;
            if (L->off_beta != BZ_OFF_NONE) L->off_beta -= min_off;
            if (L->off_conv != BZ_OFF_NONE) L->off_conv -= min_off;
            if (L->off_dt != BZ_OFF_NONE) L->off_dt -= min_off;
            if (L->off_ssm_a != BZ_OFF_NONE) L->off_ssm_a -= min_off;
            if (L->off_ssm_norm != BZ_OFF_NONE) L->off_ssm_norm -= min_off;
            if (L->off_fgate != BZ_OFF_NONE) L->off_fgate -= min_off;
            if (L->off_fup != BZ_OFF_NONE) L->off_fup -= min_off;
            if (L->off_fdown != BZ_OFF_NONE) L->off_fdown -= min_off;
        }
    }
    if (g_err) return g_err;
    M.n_attn = na;
    M.n_rec = nr;
    /* every matmul weight must be a block format (PQ2_0/Q2_0/PTQ1_0/Q1_0/Q8_0; F32 or Q8_0 covers alpha/beta),
     * and every folded input width needs its sign vector */
    for (i64 il = 0; il < M.n_layer; il++) {
        layer_t *L = &M.L[il];
        /* (no table of &L->w pointers: the vectoriser turns one into an absolute relocation) */
        i64 bad = L->rec ? (!blk_bytes(L->wqkv.type) || !blk_bytes(L->wgate.type) || !blk_bytes(L->wout.type))
                         : (!blk_bytes(L->wq.type) || !blk_bytes(L->wk.type) || !blk_bytes(L->wv.type) || !blk_bytes(L->wo.type));
        if (bad) return E_FORMAT;
        if (!blk_bytes(L->fgate.type) || !blk_bytes(L->fup.type) || !blk_bytes(L->fdown.type)) return E_FORMAT;
        if (((L->fgate.folded || L->fup.folded) && !sign_for(E)) || (L->fdown.folded && !sign_for(F))) return E_FORMAT;
        if (L->rec && (((L->wqkv.folded || L->wgate.folded) && !sign_for(E)) || (L->wout.folded && !sign_for(M.v_dim)))) return E_FORMAT;
        if (!L->rec && (((L->wq.folded || L->wk.folded || L->wv.folded) && !sign_for(E)) || (L->wo.folded && !sign_for(H * D)))) return E_FORMAT;
    }
    if (!blk_bytes(M.output.type)) return E_FORMAT;
    if ((M.output.folded || M.embd_inverse) && !sign_for(E)) return E_FORMAT;

    /* vocab + merges */
    if (!toks || M.n_vocab <= 0 || n_toks != (u64)M.n_vocab || !merges) return E_FORMAT;
    if ((u64)M.n_vocab > (1ULL << 29) || n_merges > (1ULL << 29)) return E_FORMAT;
    if (types && n_types != (u64)M.n_vocab) return E_FORMAT;
    M.n_merges = (i64)n_merges;
    M.tok_txt = (const u8 **)ar_alloc(8ull * (u64)M.n_vocab);
    M.tok_len = (u32 *)ar_alloc(4ull * (u64)M.n_vocab);
    M.tok_type = (u8 *)ar_alloc((u64)M.n_vocab);
    M.mrg_txt = (const u8 **)ar_alloc(8ull * n_merges);
    M.mrg_len = (u32 *)ar_alloc(4ull * n_merges);
    u32 vs = pow2_at_least((u64)M.n_vocab * 2ull), ms = pow2_at_least(n_merges * 2ull);
    if (!vs || !ms) return E_OOM;
    M.vh = (u32 *)ar_alloc(4ull * vs);
    M.mh = (u32 *)ar_alloc(4ull * ms);
    if (!M.tok_txt || !M.tok_len || !M.tok_type || !M.mrg_txt || !M.mrg_len || !M.vh || !M.mh) return E_OOM;
    M.vh_mask = vs - 1;
    M.mh_mask = ms - 1;
    {
        rd_t w = { toks, r.end, 0 };
        for (i64 i = 0; i < M.n_vocab; i++) {
            u64 l; const u8 *s = rd_str(&w, &l);
            if (w.bad || l > 0xFFFFFFFFULL) return E_FORMAT;
            M.tok_txt[i] = s;
            M.tok_len[i] = (u32)l;
            u64 h = h_add(h_init(), s, l);
            u32 j = (u32)h & M.vh_mask;
            while (M.vh[j]) j = (j + 1) & M.vh_mask;
            M.vh[j] = (u32)i + 1;
        }
        for (i64 i = 0; i < M.n_vocab; i++) {
            if (types && (u64)i < n_types) M.tok_type[i] = types[4 * i];
            else M.tok_type[i] = 1;
        }
        rd_t m = { merges, r.end, 0 };
        for (u64 i = 0; i < n_merges; i++) {
            u64 l; const u8 *s = rd_str(&m, &l);
            if (m.bad || l > 0xFFFFFFFFULL) return E_FORMAT;
            M.mrg_txt[i] = s;
            M.mrg_len[i] = (u32)l;
            u64 h = h_add(h_init(), s, l);
            u32 j = (u32)h & M.mh_mask;
            while (M.mh[j]) j = (j + 1) & M.mh_mask;
            M.mh[j] = (u32)i + 1;
        }
        if (w.bad || m.bad) return E_FORMAT;
    }
    build_b2u();
    M.im_start = (i32)vocab_find((const u8 *)"<|im_start|>", 12);
    M.im_end = (i32)vocab_find((const u8 *)"<|im_end|>", 10);
    M.think = (i32)vocab_find((const u8 *)"<think>", 7);
    M.think_end = (i32)vocab_find((const u8 *)"</think>", 8);
    M.inst_start = (i32)vocab_find((const u8 *)"[INST]", 6);
    M.inst_end = (i32)vocab_find((const u8 *)"[/INST]", 7);
    if (M.mistral3) {
        if (M.bos < 0) M.bos = (i32)vocab_find((const u8 *)"<s>", 3);
        if (M.eos == 248046) {
            i32 e2 = (i32)vocab_find((const u8 *)"</s>", 4);
            if (e2 >= 0) M.eos = e2;
        }
    } else {
        if (M.im_start < 0 || M.im_end < 0 || M.think < 0 || M.think_end < 0) return E_FORMAT;
    }

    /* runtime buffers */
    const i64 KW = HK * D, QW = H * D * 2;
    const int can_tq2 = (D >= 8 && D <= 512 && ((u64)D & ((u64)D - 1ull)) == 0);
    g_kv_quant = (!g_gpu_only_kv && g_kv_quant_req == 1 && can_tq2) ? 1 : 0;
    if (g_gpu_only_kv) {
        g_kcache = (u16 *)ar_alloc(64);
        g_vcache = (u16 *)ar_alloc(64);
        g_ssm = (float *)ar_alloc(64);
        g_conv = (float *)ar_alloc(64);
    } else if (g_kv_quant) {
        const u64 q_tok = (u64)na * (u64)HK * (u64)(D >> 2);
        const u64 s_tok = (u64)na * (u64)HK * 2ull;
        const u64 per_tok = 2ull * (q_tok + s_tok);
        if (per_tok > 0 && (u64)ctx > arena_size / per_tok) return E_OOM;
        g_kcache = (u16 *)ar_alloc(64);
        g_vcache = (u16 *)ar_alloc(64);
        g_kcache_q = (u8 *)ar_alloc((u64)ctx * q_tok);
        g_vcache_q = (u8 *)ar_alloc((u64)ctx * q_tok);
        g_kcache_s = (u16 *)ar_alloc((u64)ctx * s_tok);
        g_vcache_s = (u16 *)ar_alloc((u64)ctx * s_tok);
        if (!g_kcache_q || !g_vcache_q || !g_kcache_s || !g_vcache_s) return E_OOM;
        g_ssm = (float *)ar_alloc(4ull * (u64)(nr * M.dt_rank * M.d_state * M.d_state));
        g_conv = (float *)ar_alloc(4ull * (u64)(nr * (M.conv_k - 1) * M.conv_ch));
    } else {
        if (na > 0 && KW > 0 && (u64)ctx > arena_size / (4ull * (u64)na * (u64)KW)) return E_OOM;
        g_kcache = (u16 *)ar_alloc(2ull * (u64)na * (u64)ctx * (u64)KW);
        g_vcache = (u16 *)ar_alloc(2ull * (u64)na * (u64)ctx * (u64)KW);
        g_ssm = (float *)ar_alloc(4ull * (u64)(nr * M.dt_rank * M.d_state * M.d_state));
        g_conv = (float *)ar_alloc(4ull * (u64)(nr * (M.conv_k - 1) * M.conv_ch));
    }
    g_logits = (float *)ar_alloc(4ull * (u64)M.n_vocab);
    const i64 TM = BZ_TMAX;
    const i64 TM_X = (BZ_GPU_TMAX > BZ_TMAX) ? BZ_GPU_TMAX : BZ_TMAX;
    i64 big = QW > M.conv_ch ? QW : M.conv_ch;
    i64 wide = F > M.v_dim ? F : M.v_dim;
    if (wide < H * D) wide = H * D;
    if (wide < E) wide = E;
    b_x = (float *)ar_alloc(4ull * (u64)(TM_X * E));
    b_xn = (float *)ar_alloc(4ull * (u64)(TM * E));
    b_h = (float *)ar_alloc(4ull * (u64)(wide > 16384 ? wide : 16384));
    b_big = (float *)ar_alloc(4ull * (u64)(TM * big));
    b_z = (float *)ar_alloc(4ull * (u64)(TM * M.v_dim));
    b_g = (float *)ar_alloc(4ull * (u64)(TM * F));
    b_u = (float *)ar_alloc(4ull * (u64)(TM * F > wide ? TM * F : wide));
    b_o = (float *)ar_alloc(4ull * (u64)(TM * wide));
    b_k = (float *)ar_alloc(4ull * (u64)(TM * KW));
    b_v = (float *)ar_alloc(4ull * (u64)(TM * KW));
    b_al = (float *)ar_alloc(4ull * (u64)(TM * M.dt_rank));
    b_be = (float *)ar_alloc(4ull * (u64)(TM * M.dt_rank));
    b_att = (float *)ar_alloc(4ull * (u64)(TM * E));
    b_q8 = ar_alloc(sizeof(qblk_t) * (u64)(TM * (wide / 128 + 1)));
    b_act_d = (u32 *)ar_alloc(4ull * (u64)(TM * (wide / 32 + 4)));
    b_act_qs = (i8 *)ar_alloc((u64)(TM * (wide + 128)));
    w_scores = (float *)ar_alloc(g_gpu_only_kv ? 64ull : 4ull * (u64)ctx);
    w_conv = (float *)ar_alloc(4ull * (u64)M.conv_ch);
    g_ids_cap = ctx > MAX_PROMPT_TOKENS ? ctx : MAX_PROMPT_TOKENS;
    g_ids = (i32 *)ar_alloc(4ull * (u64)g_ids_cap);
    g_cpt = (u32 *)ar_alloc(4ull * MAX_PROMPT_BYTES);
    g_word = (u8 *)ar_alloc(2ull * MAX_PROMPT_BYTES + 64);
    g_sym = (i32 *)ar_alloc(8ull * 2 * MAX_PROMPT_BYTES);
    g_frag = (u8 *)ar_alloc((u64)MAX_PROMPT_BYTES + 16);
    if (!g_kcache || !g_vcache || !g_ssm || !g_conv || !g_logits || !b_x || !b_xn || !b_h || !b_big || !b_z ||
        !b_g || !b_u || !b_o || !b_k || !b_v || !b_al || !b_be || !b_att || !b_q8 || !b_act_d || !b_act_qs ||
        !w_scores || !w_conv || !g_ids || !g_cpt || !g_word || !g_sym || !g_frag)
        return E_OOM;
    s_need = (i64)(g_ar_cur - g_ar_base);
    return 0;
}

i64 bz_init(const u8 *model, u64 size, u8 *arena, u64 arena_size, i64 ctx) {
    i64 rc = bz_init_inner(model, size, arena, arena_size, ctx);
    if (rc != 0) {
        bz_reset_state();
        return rc;
    }
    g_init_ok = 1;
    return 0;
}

/* ------------------------------------------------------------------ session (ZlBegin/ZlNext/ZlEnd) */

static void state_clear(void) {
    if (!g_gpu_only_kv) {
        bz_memset(g_ssm, 0, 4ull * (u64)(M.n_rec * M.dt_rank * M.d_state * M.d_state));
        bz_memset(g_conv, 0, 4ull * (u64)(M.n_rec * (M.conv_k - 1) * M.conv_ch));
    }
    if (g_gpu_hooks.gpu_reset) g_gpu_hooks.gpu_reset(g_gpu_hooks.ctx);
}

i64 bz_begin(const u8 *prompt, i64 think) {
    if (!g_init_ok || !g_ids || g_ids_cap <= 0) return -1;
    i64 n = bz_chat_ids(prompt, think, g_ids, g_ids_cap);
    if (n <= 0) return n;
    /* context room: start over when this turn + 64 would not fit (recurrent state too) */
    if (s_chat_pos + n + 64 >= g_ctx) { s_chat_pos = 0; }
    if (s_chat_pos == 0) state_clear();
    float *l = bz_eval(g_ids, n, s_chat_pos, 1);
    if (!l) return -1;
    s_pos = s_chat_pos + n;
    s_next = bz_argmax(l);
    s_ngen = 0;
    return n;
}

i64 bz_next(u8 *buf, i64 cap) {
    if (!g_init_ok || !buf || cap <= 0 || !g_kcache || s_ngen >= s_maxtok || s_next < 0 || s_next == M.eos || s_next == M.eot || s_next == M.im_end || s_pos >= g_ctx) return -1;
    i64 nb = bz_piece(s_next, buf, cap);
    s_ngen++;
    i32 id = (i32)s_next;
    if (g_gpu_hooks.gpu_forward_argmax && !g_has_nonresident) {
        g_eval_err = 0;
        embed(id, b_x);
        if (g_eval_err) return -1;
        i32 nxt = g_gpu_hooks.gpu_forward_argmax(g_gpu_hooks.ctx, b_x, 1, s_pos);
        if (nxt < 0) return -1;
        s_pos++;
        s_next = (i64)nxt;
        return nb;
    }
    float *l = bz_eval(&id, 1, s_pos, 1);
    if (!l) return -1;
    s_pos++;
    s_next = bz_argmax(l);
    return nb;
}

i64 bz_end(void) {
    if (!g_init_ok || !g_kcache || !g_cpt) return 0;
    i64 p = s_pos;
    if (p + 2 < g_ctx) {
        if (M.mistral3) {
            if (M.eos >= 0) {
                i32 eid = M.eos;
                bz_eval(&eid, 1, p, 0);
                p += 1;
            }
        } else if (M.im_end >= 0) {
            i32 ids[2];
            ids[0] = M.im_end;
            i64 k = push_text("\n", ids, 1, 2);
            bz_eval(ids, k, p, 0);
            p += k;
        }
    }
    s_chat_pos = p;
    return p;
}

i64 bz_reset(void) {
    s_chat_pos = 0;
    s_pos = 0;
    if (!g_gpu_only_kv) {
        if (g_conv && M.n_rec > 0) bz_memset(g_conv, 0, (u64)M.n_rec * (u64)(M.conv_k - 1) * (u64)M.conv_ch * 4ULL);
        if (g_ssm && M.n_rec > 0) bz_memset(g_ssm, 0, (u64)M.n_rec * (u64)M.dt_rank * (u64)M.d_state * (u64)M.d_state * 4ULL);
    }
    if (g_gpu_hooks.gpu_reset) g_gpu_hooks.gpu_reset(g_gpu_hooks.ctx);
    return 0;
}

int bz_fill_model_desc(bz_model_desc_t *out) {
    if (!g_init_ok || !out) return -1;
    bz_memset(out, 0, sizeof(*out));
    out->n_layer = M.n_layer; out->n_embd = M.n_embd; out->n_ff = M.n_ff;
    out->n_head = M.n_head; out->n_head_kv = M.n_head_kv; out->head_dim = M.head_dim; out->n_rot = M.n_rot;
    out->conv_k = M.conv_k; out->d_state = M.d_state; out->n_group = M.n_group; out->dt_rank = M.dt_rank;
    out->d_inner = M.d_inner; out->n_attn = M.n_attn; out->n_rec = M.n_rec;
    out->key_dim = M.key_dim; out->conv_ch = M.conv_ch; out->v_dim = M.v_dim;
    out->n_vocab = M.n_vocab; out->ctx = g_ctx;
    out->rope_base = M.rope_base; out->eps = M.eps;
    out->gdn_grouped = M.gdn_grouped; out->dense = M.dense; out->yarn = M.yarn;
    out->had_block = M.had_block; out->n_sign = M.n_sign;
    for (i64 i = 0; i < M.n_sign && i < 8; i++) { out->sign[i] = M.sign[i]; out->sign_w[i] = M.sign_w[i]; }
    out->y_fs = M.y_fs; out->y_ext = M.y_ext; out->y_attn = M.y_attn;
    out->y_corr0 = M.y_corr0; out->y_corr1 = M.y_corr1; out->y_mscale = M.y_mscale;
    for (int i = 0; i < 4; i++) out->rope_sections[i] = M.sections[i];
    out->mistral3 = M.mistral3;
    out->llama4_beta = M.llama4_beta;
    out->llama4_orig_ctx = M.llama4_orig_ctx;
    out->out_norm = M.out_norm;
#define CP_WT(D, S) do { (D).data=(S).data; (D).ne0=(S).ne0; (D).ne1=(S).ne1; (D).type=(S).type; (D).folded=(S).folded; } while(0)
    CP_WT(out->output, M.output);
    for (i64 i = 0; i < M.n_layer && i < 64; i++) {
        out->L[i].rec = M.L[i].rec; out->L[i].slot = M.L[i].slot;
        out->L[i].attn_norm = M.L[i].attn_norm; out->L[i].post_norm = M.L[i].post_norm;
        CP_WT(out->L[i].wq, M.L[i].wq); CP_WT(out->L[i].wk, M.L[i].wk);
        CP_WT(out->L[i].wv, M.L[i].wv); CP_WT(out->L[i].wo, M.L[i].wo);
        out->L[i].q_norm = M.L[i].q_norm; out->L[i].k_norm = M.L[i].k_norm;
        CP_WT(out->L[i].wqkv, M.L[i].wqkv); CP_WT(out->L[i].wgate, M.L[i].wgate); CP_WT(out->L[i].wout, M.L[i].wout);
        out->L[i].alpha = M.L[i].alpha; out->L[i].beta = M.L[i].beta; out->L[i].conv = M.L[i].conv;
        out->L[i].dt = M.L[i].dt; out->L[i].ssm_a = M.L[i].ssm_a; out->L[i].ssm_norm = M.L[i].ssm_norm;
        CP_WT(out->L[i].fgate, M.L[i].fgate); CP_WT(out->L[i].fup, M.L[i].fup); CP_WT(out->L[i].fdown, M.L[i].fdown);
    }
#undef CP_WT
    return 0;
}

i64 bz_stat(i64 which) {
    if (which >= 100) { s_maxtok = which - 100; return s_maxtok; }
    switch (which) {
    case 0: return s_pos;
    case 1: return g_ctx;
    case 2: return (i64)(g_ar_cur - g_ar_base);
    case 3: return M.n_vocab;
    case 4: return s_ngen;
    case 5: return s_next;
    case 6: return s_need;
    case 7: return M.ctx_train;
    case 8: return M.n_attn;
    case 9: return M.n_head_kv;
    case 10: return M.head_dim;
    case 11: return g_kv_quant;
    case 12: return M.yarn;
    case 13: return M.n_rec;
    default: return s_need;
    }
}

int bz_abi_version(void) {
    return BZ_ABI_VERSION;
}

int bz_abi_struct_sizes(size_t *out_wt, size_t *out_layer,
                        size_t *out_model, size_t *out_gpu_hooks) {
    if (out_wt) *out_wt = sizeof(bz_wt_desc_t);
    if (out_layer) *out_layer = sizeof(bz_layer_desc_t);
    if (out_model) *out_model = sizeof(bz_model_desc_t);
    if (out_gpu_hooks) *out_gpu_hooks = sizeof(bz_gpu_hooks_t);
    return 0;
}
