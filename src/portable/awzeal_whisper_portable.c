/* awzeal_whisper_portable.c -- Pure C99 + NEON/AVX2 Portable Whisper Encoder,
 * Slaney Whisper Log-Mel, WAV/PCM16 Decoder, .audioproj.gguf, and .mmproj.gguf
 *
 * Zero CUDA / PyTorch / Python dependencies. Compiles into libawzeal_vulkan.so,
 * Android NDK libawzealserver.so, and CPU-only awzeal-bonsai builds.
 */
#define _POSIX_C_SOURCE 200809L

#include "portable/awzeal_whisper_portable.h"

#include <fcntl.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__x86_64__) && defined(__AVX2__)
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#define WHP_GGML_MAGIC 0x67676d6cu /* "lmgg" */
#define WHP_GGUF_MAGIC 0x46554747u /* "GGUF" */

#define WHP_SAMPLE_RATE 16000
#define WHP_N_FFT       400
#define WHP_HOP_LEN     160
#define WHP_N_FREQS     201
#define WHP_MAX_AUDIO_S 300
#define WHP_MAX_SAMPLES (WHP_SAMPLE_RATE * WHP_MAX_AUDIO_S)
#define WHP_MAX_FRAMES  30000

enum WhpGgmlType {
    WHP_TYPE_F32  = 0,
    WHP_TYPE_F16  = 1,
    WHP_TYPE_Q8_0 = 8,
    WHP_TYPE_BF16 = 30
};

enum WhpGgufValType {
    WHP_GT_UINT8   = 0,
    WHP_GT_INT8    = 1,
    WHP_GT_UINT16  = 2,
    WHP_GT_INT16   = 3,
    WHP_GT_UINT32  = 4,
    WHP_GT_INT32   = 5,
    WHP_GT_FLOAT32 = 6,
    WHP_GT_BOOL    = 7,
    WHP_GT_STRING  = 8,
    WHP_GT_ARRAY   = 9,
    WHP_GT_UINT64  = 10,
    WHP_GT_INT64   = 11,
    WHP_GT_FLOAT64 = 12
};

static inline float whp_f16_to_f32(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) out = s;
        else {
            e = 1;
            while ((m & 0x0400u) == 0) { m <<= 1; e--; }
            m &= 0x03FFu;
            out = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | 0x7F800000u | (m << 13);
    } else {
        out = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    memcpy(&f, &out, 4);
    return f;
}

static inline float whp_bf16_to_f32(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float whp_gelu_f(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

/* ============================================================================
 * 1. Portable Cursor & Tensor Directory Helpers
 * ============================================================================ */

typedef struct {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
} WhpCur;

static int whp_read(WhpCur *c, void *dst, size_t n) {
    if (c->pos + n > c->size) return -1;
    memcpy(dst, c->base + c->pos, n);
    c->pos += n;
    return 0;
}
static int whp_skip(WhpCur *c, size_t n) {
    if (c->pos + n > c->size) return -1;
    c->pos += n;
    return 0;
}
static int whp_u32(WhpCur *c, uint32_t *v) { return whp_read(c, v, 4); }
static int whp_i32(WhpCur *c, int32_t  *v) { return whp_read(c, v, 4); }
static int whp_u64(WhpCur *c, uint64_t *v) { return whp_read(c, v, 8); }
static int whp_f32(WhpCur *c, float    *v) { return whp_read(c, v, 4); }

static int whp_gguf_str(WhpCur *c, char *buf, size_t cap) {
    uint64_t len = 0;
    if (whp_u64(c, &len) != 0) return -1;
    size_t keep = (len < cap - 1) ? (size_t)len : (cap - 1);
    if (keep > 0 && whp_read(c, buf, keep) != 0) return -1;
    buf[keep] = '\0';
    if (len > keep && whp_skip(c, (size_t)(len - keep)) != 0) return -1;
    return 0;
}

static int whp_gguf_skip(WhpCur *c, uint32_t vt) {
    switch (vt) {
        case WHP_GT_UINT8: case WHP_GT_INT8: case WHP_GT_BOOL:
            return whp_skip(c, 1);
        case WHP_GT_UINT16: case WHP_GT_INT16:
            return whp_skip(c, 2);
        case WHP_GT_UINT32: case WHP_GT_INT32: case WHP_GT_FLOAT32:
            return whp_skip(c, 4);
        case WHP_GT_UINT64: case WHP_GT_INT64: case WHP_GT_FLOAT64:
            return whp_skip(c, 8);
        case WHP_GT_STRING: {
            uint64_t l = 0;
            if (whp_u64(c, &l) != 0) return -1;
            return whp_skip(c, (size_t)l);
        }
        case WHP_GT_ARRAY: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (whp_u32(c, &et) != 0 || whp_u64(c, &cnt) != 0) return -1;
            if (et == WHP_GT_STRING || et == WHP_GT_ARRAY) {
                for (uint64_t i = 0; i < cnt; i++) {
                    if (whp_gguf_skip(c, et) != 0) return -1;
                }
                return 0;
            }
            size_t esz = (et == 0 || et == 1 || et == 7) ? 1 :
                         (et == 2 || et == 3) ? 2 :
                         (et == 4 || et == 5 || et == 6) ? 4 :
                         (et == 10 || et == 11 || et == 12) ? 8 : 0;
            if (!esz) return -1;
            return whp_skip(c, (size_t)cnt * esz);
        }
        default: return -1;
    }
}

static int whp_gguf_int(WhpCur *c, uint32_t vt, int64_t *out) {
    uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
    if (vt == WHP_GT_UINT32) { if (whp_u32(c, &u32)) return -1; *out = (int64_t)u32; return 0; }
    if (vt == WHP_GT_INT32)  { if (whp_i32(c, &i32)) return -1; *out = (int64_t)i32; return 0; }
    if (vt == WHP_GT_UINT64) { if (whp_u64(c, &u64)) return -1; *out = (int64_t)u64; return 0; }
    if (vt == WHP_GT_INT64)  { if (whp_read(c, &i64, 8)) return -1; *out = i64; return 0; }
    return whp_gguf_skip(c, vt);
}

typedef struct {
    char           name[128];
    uint32_t       n_dims;
    uint64_t       ne[4];
    uint32_t       type;
    const uint8_t *data;
    size_t         nbytes;
} WhpTensorDesc;

static size_t whp_calc_nbytes(uint32_t type, uint64_t nelem) {
    if (type == WHP_TYPE_F32)  return (size_t)(nelem * 4ULL);
    if (type == WHP_TYPE_F16)  return (size_t)(nelem * 2ULL);
    if (type == WHP_TYPE_BF16) return (size_t)(nelem * 2ULL);
    if (type == WHP_TYPE_Q8_0) return (size_t)((nelem / 32ULL) * 34ULL);
    return 0;
}

static const WhpTensorDesc *whp_find(const WhpTensorDesc *ts, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++) {
        if (strcmp(ts[i].name, name) == 0) return &ts[i];
    }
    return NULL;
}

static const WhpTensorDesc *whp_find2(const WhpTensorDesc *ts, size_t n, const char *a, const char *b) {
    const WhpTensorDesc *t = whp_find(ts, n, a);
    return t ? t : whp_find(ts, n, b);
}

/* ============================================================================
 * 2. Vectorized Dot / Linear / LayerNorm / RMSNorm Helpers
 * ============================================================================ */

typedef struct {
    const uint8_t *ptr; /* points into mmap or heap copy, format == type */
    uint32_t       rows; /* N */
    uint32_t       cols; /* K */
    uint32_t       type;
    int            owned;
} WhpWeight;

static void whp_free_weight(WhpWeight *w) {
    if (w && w->owned && w->ptr) free((void *)w->ptr);
    if (w) memset(w, 0, sizeof(*w));
}

static float *whp_load_f32_copy(const WhpTensorDesc *td, size_t *bytes_acc) {
    if (!td || !td->data) return NULL;
    uint64_t nelem = 1;
    for (uint32_t i = 0; i < td->n_dims; i++) nelem *= td->ne[i];
    size_t nb = (size_t)nelem * sizeof(float);
    float *out = (float *)malloc(nb);
    if (!out) return NULL;
    if (td->type == WHP_TYPE_F32) {
        memcpy(out, td->data, nb);
    } else if (td->type == WHP_TYPE_F16) {
        const uint16_t *s = (const uint16_t *)td->data;
        for (uint64_t i = 0; i < nelem; i++) out[i] = whp_f16_to_f32(s[i]);
    } else if (td->type == WHP_TYPE_BF16) {
        const uint16_t *s = (const uint16_t *)td->data;
        for (uint64_t i = 0; i < nelem; i++) out[i] = whp_bf16_to_f32(s[i]);
    } else if (td->type == WHP_TYPE_Q8_0) {
        size_t n_blk = (size_t)(nelem / 32ULL);
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = td->data + b * 34u;
            uint16_t d_bits; memcpy(&d_bits, bp, 2);
            float d = whp_f16_to_f32(d_bits);
            const int8_t *qs = (const int8_t *)(bp + 2);
            for (int k = 0; k < 32; k++) out[b * 32u + k] = d * (float)qs[k];
        }
    } else {
        free(out);
        return NULL;
    }
    if (bytes_acc) *bytes_acc += nb;
    return out;
}

static int whp_bind_weight(const WhpTensorDesc *td, WhpWeight *out, size_t *bytes_acc) {
    if (!td || !td->data || td->n_dims < 2) return -1;
    out->cols = (uint32_t)td->ne[0];
    out->rows = (uint32_t)td->ne[1];
    out->type = td->type;
    out->ptr  = td->data; /* zero-copy directly over mmap */
    out->owned = 0;
    if (td->type != WHP_TYPE_F32 && td->type != WHP_TYPE_F16 &&
        td->type != WHP_TYPE_BF16 && td->type != WHP_TYPE_Q8_0) {
        return -2;
    }
    if (bytes_acc) *bytes_acc += td->nbytes;
    return 0;
}

static inline float whp_dot_f32(const float *a, const float *b, int K) {
#if defined(__aarch64__) && defined(__ARM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k),     vld1q_f32(b + k));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4), vld1q_f32(b + k + 4));
    }
    float s = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < K; k++) s += a[k] * b[k];
    return s;
#elif defined(__x86_64__) && defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + k), _mm256_loadu_ps(b + k), acc);
    }
    __m128 hi = _mm256_extractf128_ps(acc, 1);
    __m128 lo = _mm256_castps256_ps128(acc);
    __m128 sm = _mm_add_ps(lo, hi);
    sm = _mm_hadd_ps(sm, sm);
    sm = _mm_hadd_ps(sm, sm);
    float s = _mm_cvtss_f32(sm);
    for (; k < K; k++) s += a[k] * b[k];
    return s;
#else
    float s = 0.0f;
    for (int k = 0; k < K; k++) s += a[k] * b[k];
    return s;
#endif
}

static float whp_dot_row(const uint8_t *row_ptr, uint32_t w_type, const float *x, int K) {
    if (w_type == WHP_TYPE_F32) {
        return whp_dot_f32((const float *)row_ptr, x, K);
    }
    if (w_type == WHP_TYPE_F16) {
        const uint16_t *w = (const uint16_t *)row_ptr;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += whp_f16_to_f32(w[k]) * x[k];
        return acc;
    }
    if (w_type == WHP_TYPE_BF16) {
        const uint16_t *w = (const uint16_t *)row_ptr;
        float acc = 0.0f;
        for (int k = 0; k < K; k++) acc += whp_bf16_to_f32(w[k]) * x[k];
        return acc;
    }
    /* WHP_TYPE_Q8_0 */
    int nb = K >> 5;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *bp = row_ptr + (size_t)b * 34u;
        uint16_t dh; memcpy(&dh, bp, 2);
        float d = whp_f16_to_f32(dh);
        const int8_t *qs = (const int8_t *)(bp + 2);
        const float *xb = x + (size_t)b * 32u;
#if defined(__aarch64__) && defined(__ARM_NEON)
        int16x8_t q0 = vmovl_s8(vld1_s8(qs + 0));
        int16x8_t q1 = vmovl_s8(vld1_s8(qs + 8));
        int16x8_t q2 = vmovl_s8(vld1_s8(qs + 16));
        int16x8_t q3 = vmovl_s8(vld1_s8(qs + 24));
        float32x4_t s0 = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(q0))),  vld1q_f32(xb + 0));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q0))), vld1q_f32(xb + 4));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q1))),  vld1q_f32(xb + 8));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q1))), vld1q_f32(xb + 12));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q2))),  vld1q_f32(xb + 16));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q2))), vld1q_f32(xb + 20));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_low_s16(q3))),  vld1q_f32(xb + 24));
        s0 = vfmaq_f32(s0, vcvtq_f32_s32(vmovl_s16(vget_high_s16(q3))), vld1q_f32(xb + 28));
        acc += d * vaddvq_f32(s0);
#else
        float bsum = 0.0f;
        for (int k = 0; k < 32; k++) bsum += (float)qs[k] * xb[k];
        acc += d * bsum;
#endif
    }
    return acc;
}

static void whp_linear_f32(
    const WhpWeight *w, const float *bias,
    const float *x, float *y, int T, int add_residual
) {
    int N = (int)w->rows;
    int K = (int)w->cols;
    size_t row_b = whp_calc_nbytes(w->type, (uint64_t)K);
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * (size_t)K;
        float       *yt = y + (size_t)t * (size_t)N;
        for (int n = 0; n < N; n++) {
            float v = whp_dot_row(w->ptr + (size_t)n * row_b, w->type, xt, K);
            if (bias) v += bias[n];
            if (add_residual) yt[n] += v;
            else              yt[n]  = v;
        }
    }
}

static void whp_layernorm_f32(
    float *y, const float *x, const float *w, const float *b, int T, int D, float eps
) {
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * (size_t)D;
        float       *yt = y + (size_t)t * (size_t)D;
        double sum = 0.0, sq = 0.0;
        for (int i = 0; i < D; i++) {
            double v = (double)xt[i];
            sum += v;
            sq  += v * v;
        }
        double mean = sum / (double)D;
        double var  = sq / (double)D - mean * mean;
        if (var < 0.0) var = 0.0;
        float inv_std = (float)(1.0 / sqrt(var + (double)eps));
        float m = (float)mean;
        for (int i = 0; i < D; i++) {
            float nrm = (xt[i] - m) * inv_std;
            float out = w ? (nrm * w[i]) : nrm;
            if (b) out += b[i];
            yt[i] = out;
        }
    }
}

static void whp_rmsnorm_f32(
    float *y, const float *x, const float *w, int T, int D, float eps
) {
    for (int t = 0; t < T; t++) {
        const float *xt = x + (size_t)t * (size_t)D;
        float       *yt = y + (size_t)t * (size_t)D;
        double sq = 0.0;
        for (int i = 0; i < D; i++) {
            double v = (double)xt[i];
            sq += v * v;
        }
        float inv = (float)(1.0 / sqrt(sq / (double)D + (double)eps));
        for (int i = 0; i < D; i++) {
            float nrm = xt[i] * inv;
            yt[i] = w ? (nrm * w[i]) : nrm;
        }
    }
}

/* ============================================================================
 * 3. WAV / PCM16 Decode + Linear 16 kHz Mono Resample + Slaney Whisper Mel
 * ============================================================================ */

static inline uint16_t rd_u16le(const uint8_t *p) { return (uint16_t)p[0] | ((uint16_t)p[1] << 8); }
static inline uint32_t rd_u32le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}
static inline int32_t rd_i32le(const uint8_t *p) {
    uint32_t u = rd_u32le(p);
    int32_t v; memcpy(&v, &u, 4); return v;
}

static int whp_resample_16k(const float *mono, int n_frames, int src_rate, float **out_pcm, int *out_n) {
    if (!mono || n_frames <= 0 || src_rate <= 0) return -1;
    if (src_rate == WHP_SAMPLE_RATE) {
        if (n_frames > WHP_MAX_SAMPLES) return -2;
        float *buf = (float *)malloc((size_t)n_frames * sizeof(float));
        if (!buf) return -3;
        memcpy(buf, mono, (size_t)n_frames * sizeof(float));
        *out_pcm = buf;
        *out_n   = n_frames;
        return 0;
    }
    int tgt_len = (int)llround((double)n_frames * (double)WHP_SAMPLE_RATE / (double)src_rate);
    if (tgt_len <= 0) tgt_len = 1;
    if (tgt_len > WHP_MAX_SAMPLES) return -2;
    float *buf = (float *)malloc((size_t)tgt_len * sizeof(float));
    if (!buf) return -3;
    double step = (double)src_rate / (double)WHP_SAMPLE_RATE;
    for (int i = 0; i < tgt_len; i++) {
        double pos = (double)i * step;
        int idx0 = (int)pos;
        if (idx0 >= n_frames) idx0 = n_frames - 1;
        float frac = (float)(pos - (double)idx0);
        float s0 = mono[idx0];
        float s1 = (idx0 + 1 < n_frames) ? mono[idx0 + 1] : s0;
        buf[i] = s0 + (s1 - s0) * frac;
    }
    *out_pcm = buf;
    *out_n   = tgt_len;
    return 0;
}

int awzeal_whp_decode_pcm16(
    const uint8_t *pcm_bytes, size_t n_bytes, int src_rate, int channels,
    float **out_pcm16k, int *out_n_samples
) {
    if (!pcm_bytes || n_bytes < 2 || (n_bytes & 1u) || src_rate <= 0 || channels <= 0 ||
        !out_pcm16k || !out_n_samples) {
        return -1;
    }
    size_t total_samp = n_bytes / 2u;
    size_t n_frames = total_samp / (size_t)channels;
    if (n_frames == 0) return -2;
    float *mono = (float *)malloc(n_frames * sizeof(float));
    if (!mono) return -3;
    const float inv_ch = 1.0f / (float)channels;
    for (size_t f = 0; f < n_frames; f++) {
        float acc = 0.0f;
        for (int c = 0; c < channels; c++) {
            size_t idx = (f * (size_t)channels + (size_t)c) * 2u;
            int16_t s = (int16_t)rd_u16le(pcm_bytes + idx);
            acc += (float)s * (1.0f / 32768.0f);
        }
        mono[f] = acc * inv_ch;
    }
    int rc = whp_resample_16k(mono, (int)n_frames, src_rate, out_pcm16k, out_n_samples);
    free(mono);
    return rc;
}

int awzeal_whp_decode_wav(
    const uint8_t *wav_bytes, size_t wav_len,
    float **out_pcm16k, int *out_n_samples
) {
    if (!wav_bytes || wav_len < 44 || !out_pcm16k || !out_n_samples) return -1;
    if (memcmp(wav_bytes, "RIFF", 4) != 0 || memcmp(wav_bytes + 8, "WAVE", 4) != 0) return -2;

    int have_fmt = 0;
    uint16_t fmt_tag = 1, nch = 1, bps = 16;
    uint32_t sr = 0;
    const uint8_t *data_ptr = NULL;
    size_t data_len = 0;

    size_t pos = 12;
    while (pos + 8 <= wav_len) {
        const uint8_t *cid = wav_bytes + pos;
        uint32_t csz = rd_u32le(wav_bytes + pos + 4);
        size_t body = pos + 8;
        size_t end  = body + (size_t)csz;
        if (end > wav_len) end = wav_len;
        if (memcmp(cid, "fmt ", 4) == 0) {
            if (end - body < 16) return -3;
            fmt_tag = rd_u16le(wav_bytes + body + 0);
            nch     = rd_u16le(wav_bytes + body + 2);
            sr      = rd_u32le(wav_bytes + body + 4);
            bps     = rd_u16le(wav_bytes + body + 14);
            have_fmt = 1;
        } else if (memcmp(cid, "data", 4) == 0) {
            data_ptr = wav_bytes + body;
            data_len = end - body;
        }
        pos = end + (csz & 1u);
    }
    if (!have_fmt || !data_ptr || data_len == 0 || nch == 0 || sr == 0) return -4;

    size_t byte_per_s = (size_t)(bps / 8u);
    if (byte_per_s == 0 || data_len < byte_per_s * (size_t)nch) return -5;
    size_t n_frames = (data_len / byte_per_s) / (size_t)nch;
    if (n_frames == 0) return -5;

    float *mono = (float *)malloc(n_frames * sizeof(float));
    if (!mono) return -6;
    const float inv_ch = 1.0f / (float)nch;
    for (size_t f = 0; f < n_frames; f++) {
        float acc = 0.0f;
        for (int c = 0; c < (int)nch; c++) {
            const uint8_t *p = data_ptr + (f * (size_t)nch + (size_t)c) * byte_per_s;
            float v = 0.0f;
            if (fmt_tag == 1 && bps == 8) {
                v = ((float)p[0] - 128.0f) * (1.0f / 128.0f);
            } else if (fmt_tag == 1 && bps == 16) {
                v = (float)((int16_t)rd_u16le(p)) * (1.0f / 32768.0f);
            } else if (fmt_tag == 1 && bps == 24) {
                int32_t s = (int32_t)p[0] | ((int32_t)p[1] << 8) | ((int32_t)(int8_t)p[2] << 16);
                v = (float)s * (1.0f / 8388608.0f);
            } else if (fmt_tag == 1 && bps == 32) {
                v = (float)rd_i32le(p) * (1.0f / 2147483648.0f);
            } else if (fmt_tag == 3 && bps == 32) {
                memcpy(&v, p, 4);
            } else {
                free(mono);
                return -7;
            }
            acc += v;
        }
        mono[f] = acc * inv_ch;
    }
    int rc = whp_resample_16k(mono, (int)n_frames, (int)sr, out_pcm16k, out_n_samples);
    free(mono);
    return rc;
}

static double whp_hz_to_mel_slaney(double hz) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (hz >= min_log_hz) {
        double h = (hz > 1e-12) ? hz : 1e-12;
        return min_log_mel + log(h / min_log_hz) / logstep;
    }
    return hz / f_sp;
}

static double whp_mel_to_hz_slaney(double mel) {
    const double f_sp = 200.0 / 3.0;
    const double min_log_hz = 1000.0;
    const double min_log_mel = min_log_hz / f_sp;
    const double logstep = log(6.4) / 27.0;
    if (mel >= min_log_mel) return min_log_hz * exp(logstep * (mel - min_log_mel));
    return f_sp * mel;
}

int awzeal_whp_pcm_to_mel(
    const float *pcm_16k, int n_samples, int n_mels,
    float **out_mel_f32, int *out_n_frames
) {
    if (!pcm_16k || n_samples <= 0 || n_samples > WHP_MAX_SAMPLES ||
        (n_mels != 80 && n_mels != 128) || !out_mel_f32 || !out_n_frames) {
        return -1;
    }
    int n_frames = (n_samples + WHP_HOP_LEN - 1) / WHP_HOP_LEN;
    if (n_frames < 1) n_frames = 1;
    if (n_frames > WHP_MAX_FRAMES) return -2;

    int target_samples = n_frames * WHP_HOP_LEN;
    int pad = WHP_N_FFT / 2;
    int pad_len = target_samples + 2 * pad;
    float *wav    = (float *)calloc((size_t)target_samples, sizeof(float));
    float *padded = (float *)calloc((size_t)pad_len, sizeof(float));
    float *dft_c  = (float *)malloc((size_t)WHP_N_FREQS * WHP_N_FFT * sizeof(float));
    float *dft_s  = (float *)malloc((size_t)WHP_N_FREQS * WHP_N_FFT * sizeof(float));
    float *fb     = (float *)calloc((size_t)n_mels * WHP_N_FREQS, sizeof(float));
    float *mel    = (float *)malloc((size_t)n_mels * (size_t)n_frames * sizeof(float));
    if (!wav || !padded || !dft_c || !dft_s || !fb || !mel) {
        free(wav); free(padded); free(dft_c); free(dft_s); free(fb); free(mel);
        return -3;
    }

    memcpy(wav, pcm_16k, (size_t)n_samples * sizeof(float));
    if (target_samples > pad) {
        for (int i = 0; i < pad; i++) padded[i] = wav[pad - i];
        memcpy(padded + pad, wav, (size_t)target_samples * sizeof(float));
        int tail = target_samples - 1;
        for (int i = 0; i < pad; i++) padded[pad + target_samples + i] = wav[tail - 1 - i];
    } else {
        memcpy(padded + pad, wav, (size_t)target_samples * sizeof(float));
    }

    const double two_pi = 6.283185307179586476925286766559;
    double hann[WHP_N_FFT];
    for (int t = 0; t < WHP_N_FFT; t++) {
        hann[t] = 0.5 * (1.0 - cos(two_pi * (double)t / (double)WHP_N_FFT));
    }
    for (int k = 0; k < WHP_N_FREQS; k++) {
        double step = two_pi * (double)k / (double)WHP_N_FFT;
        for (int t = 0; t < WHP_N_FFT; t++) {
            double ang = step * (double)t;
            dft_c[k * WHP_N_FFT + t] = (float)(hann[t] * cos(ang));
            dft_s[k * WHP_N_FFT + t] = (float)(-hann[t] * sin(ang));
        }
    }

    double max_hz  = (double)WHP_SAMPLE_RATE / 2.0;
    double mel_min = whp_hz_to_mel_slaney(0.0);
    double mel_max = whp_hz_to_mel_slaney(max_hz);
    double hz_pts[130];
    for (int i = 0; i <= n_mels + 1; i++) {
        double m = mel_min + (mel_max - mel_min) * (double)i / (double)(n_mels + 1);
        hz_pts[i] = whp_mel_to_hz_slaney(m);
    }
    for (int m = 0; m < n_mels; m++) {
        double f_lo = hz_pts[m], f_mid = hz_pts[m + 1], f_hi = hz_pts[m + 2];
        double d_lo = (f_mid - f_lo > 1e-12) ? (f_mid - f_lo) : 1e-12;
        double d_hi = (f_hi - f_mid > 1e-12) ? (f_hi - f_mid) : 1e-12;
        double enorm = 2.0 / ((f_hi - f_lo > 1e-12) ? (f_hi - f_lo) : 1e-12);
        for (int k = 0; k < WHP_N_FREQS; k++) {
            double f = max_hz * (double)k / (double)(WHP_N_FREQS - 1);
            double lo = (f - f_lo) / d_lo;
            double up = (f_hi - f) / d_hi;
            double w  = (lo < up ? lo : up);
            if (w < 0.0) w = 0.0;
            fb[m * WHP_N_FREQS + k] = (float)(w * enorm);
        }
    }

    float mag[WHP_N_FREQS];
    float max_log = -1e30f;
    for (int t = 0; t < n_frames; t++) {
        const float *fr = padded + (size_t)t * WHP_HOP_LEN;
        for (int k = 0; k < WHP_N_FREQS; k++) {
            float re = whp_dot_f32(fr, dft_c + k * WHP_N_FFT, WHP_N_FFT);
            float im = whp_dot_f32(fr, dft_s + k * WHP_N_FFT, WHP_N_FFT);
            mag[k] = re * re + im * im;
        }
        for (int m = 0; m < n_mels; m++) {
            float e = whp_dot_f32(fb + m * WHP_N_FREQS, mag, WHP_N_FREQS);
            if (e < 1e-10f) e = 1e-10f;
            float lv = log10f(e);
            if (lv > max_log) max_log = lv;
            mel[(size_t)m * (size_t)n_frames + (size_t)t] = lv;
        }
    }

    float floor_v = max_log - 8.0f;
    size_t tot = (size_t)n_mels * (size_t)n_frames;
    for (size_t i = 0; i < tot; i++) {
        float v = mel[i];
        if (v < floor_v) v = floor_v;
        mel[i] = (v + 4.0f) * 0.25f;
    }

    free(wav); free(padded); free(dft_c); free(dft_s); free(fb);
    *out_mel_f32  = mel;
    *out_n_frames = n_frames;
    return 0;
}

void awzeal_whp_free_buf(void *ptr) {
    free(ptr);
}

/* ============================================================================
 * 4. Portable Whisper Encoder (Encoder-Only GGML + GGUF)
 * ============================================================================ */

typedef struct {
    float *attn_ln_w, *attn_ln_b;
    WhpWeight q_w, k_w, v_w, o_w;
    float *q_b, *v_b, *o_b;
    float *mlp_ln_w, *mlp_ln_b;
    WhpWeight fc1_w, fc2_w;
    float *fc1_b, *fc2_b;
} WhpEncLayer;

typedef struct {
    int ready;
    int fd;
    void *mmap_base;
    size_t mmap_size;
    size_t ram_bytes;

    int n_mels, n_audio_ctx, d_model, n_head, d_head;
    int n_enc_layers, n_dec_layers, n_text_ctx, n_vocab, n_ff;
    float eps;

    float *conv1_w, *conv1_b;
    float *conv2_w, *conv2_b;
    float *enc_pos_emb;
    float *enc_ln_post_w, *enc_ln_post_b;
    WhpEncLayer *enc_layers;
} WhpWhisperCtx;

static WhpWhisperCtx *g_whp = NULL;
static pthread_mutex_t g_whp_mu = PTHREAD_MUTEX_INITIALIZER;

static void whp_ctx_free(WhpWhisperCtx *c) {
    if (!c) return;
    free(c->conv1_w); free(c->conv1_b);
    free(c->conv2_w); free(c->conv2_b);
    free(c->enc_pos_emb);
    free(c->enc_ln_post_w); free(c->enc_ln_post_b);
    if (c->enc_layers) {
        for (int l = 0; l < c->n_enc_layers; l++) {
            WhpEncLayer *L = &c->enc_layers[l];
            free(L->attn_ln_w); free(L->attn_ln_b);
            whp_free_weight(&L->q_w); whp_free_weight(&L->k_w);
            whp_free_weight(&L->v_w); whp_free_weight(&L->o_w);
            free(L->q_b); free(L->v_b); free(L->o_b);
            free(L->mlp_ln_w); free(L->mlp_ln_b);
            whp_free_weight(&L->fc1_w); whp_free_weight(&L->fc2_w);
            free(L->fc1_b); free(L->fc2_b);
        }
        free(c->enc_layers);
    }
    if (c->mmap_base && c->mmap_base != MAP_FAILED) munmap(c->mmap_base, c->mmap_size);
    if (c->fd >= 0) close(c->fd);
    free(c);
}

static int whp_parse_ggml(WhpWhisperCtx *ctx, WhpTensorDesc **out_ts, size_t *out_n) {
    WhpCur cur = { (const uint8_t *)ctx->mmap_base, ctx->mmap_size, 0 };
    uint32_t magic = 0;
    if (whp_u32(&cur, &magic) != 0 || magic != WHP_GGML_MAGIC) return -1;
    int32_t h[11];
    for (int i = 0; i < 11; i++) if (whp_i32(&cur, &h[i]) != 0) return -2;
    ctx->n_vocab      = h[0];
    ctx->n_audio_ctx  = h[1];
    ctx->d_model      = h[2];
    ctx->n_head       = h[3];
    ctx->n_enc_layers = h[4];
    ctx->n_text_ctx   = h[5];
    ctx->n_dec_layers = h[7];
    ctx->n_mels       = h[10];
    if (ctx->n_head <= 0 || ctx->d_model <= 0 || ctx->n_enc_layers <= 0) return -3;
    ctx->d_head = ctx->d_model / ctx->n_head;
    ctx->n_ff   = ctx->d_model * 4;

    /* Skip mel filters (i32 n_mel, i32 n_fft, n_mel*n_fft f32) */
    int32_t fm_mel = 0, fm_fft = 0;
    if (whp_i32(&cur, &fm_mel) != 0 || whp_i32(&cur, &fm_fft) != 0) return -4;
    if (fm_mel > 0 && fm_fft > 0) {
        if (whp_skip(&cur, (size_t)fm_mel * (size_t)fm_fft * sizeof(float)) != 0) return -4;
    }
    int32_t n_tok = 0;
    if (whp_i32(&cur, &n_tok) != 0 || n_tok < 0) return -5;
    for (int32_t i = 0; i < n_tok; i++) {
        int32_t tl = 0;
        if (whp_i32(&cur, &tl) != 0 || tl < 0 || whp_skip(&cur, (size_t)tl) != 0) return -6;
    }

    size_t cap = 512, cnt = 0;
    WhpTensorDesc *ts = (WhpTensorDesc *)calloc(cap, sizeof(WhpTensorDesc));
    if (!ts) return -7;
    while (cur.pos < cur.size) {
        int32_t nd = 0, nl = 0, ft = 0;
        if (whp_i32(&cur, &nd) != 0 || whp_i32(&cur, &nl) != 0 || whp_i32(&cur, &ft) != 0) {
            free(ts); return -8;
        }
        if (nd <= 0 || nd > 4 || nl <= 0 || nl >= 128) { free(ts); return -9; }
        if (cnt >= cap) {
            cap *= 2;
            WhpTensorDesc *nt = (WhpTensorDesc *)realloc(ts, cap * sizeof(WhpTensorDesc));
            if (!nt) { free(ts); return -10; }
            ts = nt;
        }
        WhpTensorDesc *td = &ts[cnt];
        memset(td, 0, sizeof(*td));
        td->n_dims = (uint32_t)nd;
        td->type   = (uint32_t)ft;
        uint64_t nelem = 1;
        for (int d = 0; d < nd; d++) {
            int32_t dim = 0;
            if (whp_i32(&cur, &dim) != 0 || dim <= 0) { free(ts); return -11; }
            td->ne[d] = (uint64_t)dim;
            nelem *= (uint64_t)dim;
        }
        if (whp_read(&cur, td->name, (size_t)nl) != 0) { free(ts); return -12; }
        td->name[nl] = '\0';
        size_t nb = whp_calc_nbytes(td->type, nelem);
        if (nb == 0 || cur.pos + nb > cur.size) { free(ts); return -13; }
        td->data   = cur.base + cur.pos;
        td->nbytes = nb;
        cur.pos += nb;
        cnt++;
    }
    *out_ts = ts; *out_n = cnt;
    return 0;
}

static int whp_parse_gguf(WhpWhisperCtx *ctx, WhpTensorDesc **out_ts, size_t *out_n) {
    WhpCur cur = { (const uint8_t *)ctx->mmap_base, ctx->mmap_size, 0 };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (whp_u32(&cur, &magic) != 0 || magic != WHP_GGUF_MAGIC ||
        whp_u32(&cur, &version) != 0 || version < 2 || version > 3 ||
        whp_u64(&cur, &n_tensors) != 0 || whp_u64(&cur, &n_kv) != 0) {
        return -1;
    }
    uint32_t alignment = 32;
    char key[256];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0; int64_t iv = 0;
        if (whp_gguf_str(&cur, key, sizeof(key)) != 0 || whp_u32(&cur, &vt) != 0) return -2;
        if (strcmp(key, "general.alignment") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            if (iv > 0) alignment = (uint32_t)iv;
        } else if (strcmp(key, "whisper.encoder.block_count") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_enc_layers = (int)iv;
        } else if (strcmp(key, "whisper.decoder.block_count") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_dec_layers = (int)iv;
        } else if (strcmp(key, "whisper.embedding_length") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            ctx->d_model = (int)iv;
        } else if (strcmp(key, "whisper.attention.head_count") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_head = (int)iv;
        } else if (strcmp(key, "whisper.n_mels") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_mels = (int)iv;
        } else if (strcmp(key, "whisper.n_audio_ctx") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_audio_ctx = (int)iv;
        } else if (strcmp(key, "whisper.n_text_ctx") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_text_ctx = (int)iv;
        } else if (strcmp(key, "whisper.n_vocab") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_vocab = (int)iv;
        } else {
            if (whp_gguf_skip(&cur, vt) != 0) return -4;
        }
    }
    if (ctx->n_head <= 0 || ctx->d_model <= 0 || ctx->n_enc_layers <= 0) return -5;
    ctx->d_head = ctx->d_model / ctx->n_head;
    ctx->n_ff   = ctx->d_model * 4;

    WhpTensorDesc *ts = (WhpTensorDesc *)calloc((size_t)n_tensors, sizeof(WhpTensorDesc));
    if (!ts) return -6;
    uint64_t *offs = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    if (!offs) { free(ts); return -6; }

    for (uint64_t i = 0; i < n_tensors; i++) {
        WhpTensorDesc *td = &ts[i];
        if (whp_gguf_str(&cur, td->name, sizeof(td->name)) != 0 ||
            whp_u32(&cur, &td->n_dims) != 0 || td->n_dims > 4) {
            free(offs); free(ts); return -7;
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < td->n_dims; d++) {
            if (whp_u64(&cur, &td->ne[d]) != 0) { free(offs); free(ts); return -7; }
            nelem *= td->ne[d];
        }
        if (whp_u32(&cur, &td->type) != 0 || whp_u64(&cur, &offs[i]) != 0) {
            free(offs); free(ts); return -7;
        }
        td->nbytes = whp_calc_nbytes(td->type, nelem);
    }
    size_t data_base = ((cur.pos + (size_t)alignment - 1u) / (size_t)alignment) * (size_t)alignment;
    for (uint64_t i = 0; i < n_tensors; i++) {
        size_t off = data_base + (size_t)offs[i];
        if (off + ts[i].nbytes > cur.size) { free(offs); free(ts); return -8; }
        ts[i].data = cur.base + off;
    }
    free(offs);
    *out_ts = ts; *out_n = (size_t)n_tensors;
    return 0;
}

int awzeal_whp_whisper_load_encoder(const char *model_path, int q8_resident) {
    (void)q8_resident;
    if (!model_path || !*model_path) return -1;
    int fd = open(model_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); return -3; }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { close(fd); return -4; }

    WhpWhisperCtx *ctx = (WhpWhisperCtx *)calloc(1, sizeof(WhpWhisperCtx));
    if (!ctx) { munmap(mapped, (size_t)st.st_size); close(fd); return -5; }
    ctx->fd = fd;
    ctx->mmap_base = mapped;
    ctx->mmap_size = (size_t)st.st_size;
    ctx->n_mels = 128; ctx->n_audio_ctx = 1500; ctx->d_model = 1280;
    ctx->n_head = 20;  ctx->d_head = 64;        ctx->n_enc_layers = 32;
    ctx->n_dec_layers = 0; ctx->n_text_ctx = 448; ctx->n_vocab = 51866;
    ctx->n_ff = 5120;  ctx->eps = 1e-5f;

    uint32_t magic = 0; memcpy(&magic, mapped, 4);
    WhpTensorDesc *ts = NULL; size_t n_tensors = 0;
    int prc = (magic == WHP_GGML_MAGIC) ? whp_parse_ggml(ctx, &ts, &n_tensors)
            : (magic == WHP_GGUF_MAGIC) ? whp_parse_gguf(ctx, &ts, &n_tensors) : -6;
    if (prc != 0 || !ts || n_tensors == 0) {
        free(ts); whp_ctx_free(ctx); return -7;
    }
    ctx->n_dec_layers = 0; /* encoder-only */

    ctx->conv1_w = whp_load_f32_copy(whp_find(ts, n_tensors, "encoder.conv1.weight"), &ctx->ram_bytes);
    ctx->conv1_b = whp_load_f32_copy(whp_find(ts, n_tensors, "encoder.conv1.bias"),   &ctx->ram_bytes);
    ctx->conv2_w = whp_load_f32_copy(whp_find(ts, n_tensors, "encoder.conv2.weight"), &ctx->ram_bytes);
    ctx->conv2_b = whp_load_f32_copy(whp_find(ts, n_tensors, "encoder.conv2.bias"),   &ctx->ram_bytes);
    ctx->enc_pos_emb   = whp_load_f32_copy(whp_find(ts, n_tensors, "encoder.positional_embedding"), &ctx->ram_bytes);
    ctx->enc_ln_post_w = whp_load_f32_copy(whp_find(ts, n_tensors, "encoder.ln_post.weight"),       &ctx->ram_bytes);
    ctx->enc_ln_post_b = whp_load_f32_copy(whp_find(ts, n_tensors, "encoder.ln_post.bias"),         &ctx->ram_bytes);
    if (!ctx->conv1_w || !ctx->conv1_b || !ctx->conv2_w || !ctx->conv2_b ||
        !ctx->enc_pos_emb || !ctx->enc_ln_post_w || !ctx->enc_ln_post_b) {
        free(ts); whp_ctx_free(ctx); return -8;
    }

    ctx->enc_layers = (WhpEncLayer *)calloc((size_t)ctx->n_enc_layers, sizeof(WhpEncLayer));
    if (!ctx->enc_layers) { free(ts); whp_ctx_free(ctx); return -9; }
    for (int l = 0; l < ctx->n_enc_layers; l++) {
        WhpEncLayer *L = &ctx->enc_layers[l];
        char nm[128], alt[128];
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn_ln.weight", l);
        L->attn_ln_w = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &ctx->ram_bytes);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn_ln.bias", l);
        L->attn_ln_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &ctx->ram_bytes);

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.query.weight", l);
        if (whp_bind_weight(whp_find(ts, n_tensors, nm), &L->q_w, &ctx->ram_bytes)) { free(ts); whp_ctx_free(ctx); return -10; }
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.query.bias", l);
        L->q_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &ctx->ram_bytes);

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.key.weight", l);
        if (whp_bind_weight(whp_find(ts, n_tensors, nm), &L->k_w, &ctx->ram_bytes)) { free(ts); whp_ctx_free(ctx); return -10; }
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.value.weight", l);
        if (whp_bind_weight(whp_find(ts, n_tensors, nm), &L->v_w, &ctx->ram_bytes)) { free(ts); whp_ctx_free(ctx); return -10; }
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.value.bias", l);
        L->v_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &ctx->ram_bytes);

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.out.weight", l);
        if (whp_bind_weight(whp_find(ts, n_tensors, nm), &L->o_w, &ctx->ram_bytes)) { free(ts); whp_ctx_free(ctx); return -10; }
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.out.bias", l);
        L->o_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &ctx->ram_bytes);

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp_ln.weight", l);
        L->mlp_ln_w = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &ctx->ram_bytes);
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp_ln.bias", l);
        L->mlp_ln_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &ctx->ram_bytes);

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.0.weight", l);
        snprintf(alt, sizeof(alt), "encoder.blocks.%d.mlp.fc1.weight", l);
        if (whp_bind_weight(whp_find2(ts, n_tensors, nm, alt), &L->fc1_w, &ctx->ram_bytes)) { free(ts); whp_ctx_free(ctx); return -10; }
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.0.bias", l);
        snprintf(alt, sizeof(alt), "encoder.blocks.%d.mlp.fc1.bias", l);
        L->fc1_b = whp_load_f32_copy(whp_find2(ts, n_tensors, nm, alt), &ctx->ram_bytes);

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.2.weight", l);
        snprintf(alt, sizeof(alt), "encoder.blocks.%d.mlp.fc2.weight", l);
        if (whp_bind_weight(whp_find2(ts, n_tensors, nm, alt), &L->fc2_w, &ctx->ram_bytes)) { free(ts); whp_ctx_free(ctx); return -10; }
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.2.bias", l);
        snprintf(alt, sizeof(alt), "encoder.blocks.%d.mlp.fc2.bias", l);
        L->fc2_b = whp_load_f32_copy(whp_find2(ts, n_tensors, nm, alt), &ctx->ram_bytes);

        if (!L->attn_ln_w || !L->attn_ln_b || !L->q_b || !L->v_b || !L->o_b ||
            !L->mlp_ln_w || !L->mlp_ln_b || !L->fc1_b || !L->fc2_b) {
            free(ts); whp_ctx_free(ctx); return -11;
        }
    }
    free(ts);
    ctx->ready = 1;

    pthread_mutex_lock(&g_whp_mu);
    if (g_whp) whp_ctx_free(g_whp);
    g_whp = ctx;
    pthread_mutex_unlock(&g_whp_mu);
    return 0;
}

void awzeal_whp_whisper_free(void) {
    pthread_mutex_lock(&g_whp_mu);
    if (g_whp) { whp_ctx_free(g_whp); g_whp = NULL; }
    pthread_mutex_unlock(&g_whp_mu);
}

int awzeal_whp_whisper_is_ready(void) {
    pthread_mutex_lock(&g_whp_mu);
    int r = (g_whp && g_whp->ready) ? 1 : 0;
    pthread_mutex_unlock(&g_whp_mu);
    return r;
}

size_t awzeal_whp_whisper_bytes(void) {
    pthread_mutex_lock(&g_whp_mu);
    size_t b = (g_whp && g_whp->ready) ? g_whp->ram_bytes : 0;
    pthread_mutex_unlock(&g_whp_mu);
    return b;
}

int awzeal_whp_whisper_dims(
    int *out_n_mels, int *out_d_model, int *out_n_enc_layers, int *out_n_dec_layers,
    int *out_n_head, int *out_n_vocab, int *out_n_audio_ctx, int *out_n_text_ctx
) {
    pthread_mutex_lock(&g_whp_mu);
    if (!g_whp || !g_whp->ready) { pthread_mutex_unlock(&g_whp_mu); return -1; }
    if (out_n_mels)       *out_n_mels       = g_whp->n_mels;
    if (out_d_model)      *out_d_model      = g_whp->d_model;
    if (out_n_enc_layers) *out_n_enc_layers = g_whp->n_enc_layers;
    if (out_n_dec_layers) *out_n_dec_layers = g_whp->n_dec_layers;
    if (out_n_head)       *out_n_head       = g_whp->n_head;
    if (out_n_vocab)      *out_n_vocab      = g_whp->n_vocab;
    if (out_n_audio_ctx)  *out_n_audio_ctx  = g_whp->n_audio_ctx;
    if (out_n_text_ctx)   *out_n_text_ctx   = g_whp->n_text_ctx;
    pthread_mutex_unlock(&g_whp_mu);
    return 0;
}

static int whp_whisper_encode_unlocked(
    WhpWhisperCtx *ctx, const float *mel_f32, int n_mels, int n_frames, float *out_enc_f32
) {
    int cap_mel = ctx->n_audio_ctx * 2;
    if (!ctx || !ctx->ready || !mel_f32 || !out_enc_f32 ||
        n_mels != ctx->n_mels || n_frames <= 0 || n_frames > cap_mel) {
        return -1;
    }
    int D = ctx->d_model, F = ctx->n_ff;
    int T_enc = (n_frames + 1) / 2;
    if (T_enc > ctx->n_audio_ctx) T_enc = ctx->n_audio_ctx;

    float *c1 = (float *)malloc((size_t)D * (size_t)n_frames * sizeof(float));
    float *x  = (float *)malloc((size_t)T_enc * (size_t)D * sizeof(float));
    float *xn = (float *)malloc((size_t)T_enc * (size_t)D * sizeof(float));
    float *q  = (float *)malloc((size_t)T_enc * (size_t)D * sizeof(float));
    float *k  = (float *)malloc((size_t)T_enc * (size_t)D * sizeof(float));
    float *v  = (float *)malloc((size_t)T_enc * (size_t)D * sizeof(float));
    float *at = (float *)malloc((size_t)T_enc * (size_t)D * sizeof(float));
    float *ff = (float *)malloc((size_t)T_enc * (size_t)F * sizeof(float));
    float *sc = (float *)malloc((size_t)T_enc * sizeof(float));
    if (!c1 || !x || !xn || !q || !k || !v || !at || !ff || !sc) {
        free(c1); free(x); free(xn); free(q); free(k); free(v); free(at); free(ff); free(sc);
        return -2;
    }

    /* 1. Conv1 (k=3, p=1, s=1) + GELU */
    for (int oc = 0; oc < D; oc++) {
        const float *w_oc = ctx->conv1_w + (size_t)oc * (size_t)n_mels * 3u;
        float bias = ctx->conv1_b[oc];
        float *dst = c1 + (size_t)oc * (size_t)n_frames;
        for (int t = 0; t < n_frames; t++) dst[t] = bias;
        for (int ic = 0; ic < n_mels; ic++) {
            const float *src = mel_f32 + (size_t)ic * (size_t)n_frames;
            const float *wk  = w_oc + (size_t)ic * 3u;
            float w0 = wk[0], w1 = wk[1], w2 = wk[2];
            for (int t = 0; t < n_frames; t++) {
                float s = w1 * src[t];
                if (t > 0)            s += w0 * src[t - 1];
                if (t + 1 < n_frames) s += w2 * src[t + 1];
                dst[t] += s;
            }
        }
        for (int t = 0; t < n_frames; t++) dst[t] = whp_gelu_f(dst[t]);
    }

    /* 2. Conv2 (k=3, p=1, s=2) + GELU + pos_emb -> x[T_enc, D] */
    for (int oc = 0; oc < D; oc++) {
        const float *w_oc = ctx->conv2_w + (size_t)oc * (size_t)D * 3u;
        float bias = ctx->conv2_b[oc];
        for (int to = 0; to < T_enc; to++) {
            x[(size_t)to * (size_t)D + oc] = bias;
        }
        for (int ic = 0; ic < D; ic++) {
            const float *src = c1 + (size_t)ic * (size_t)n_frames;
            const float *wk  = w_oc + (size_t)ic * 3u;
            float w0 = wk[0], w1 = wk[1], w2 = wk[2];
            for (int to = 0; to < T_enc; to++) {
                int ti = to * 2;
                float s = (ti < n_frames ? w1 * src[ti] : 0.0f);
                if (ti > 0)            s += w0 * src[ti - 1];
                if (ti + 1 < n_frames) s += w2 * src[ti + 1];
                x[(size_t)to * (size_t)D + oc] += s;
            }
        }
        for (int to = 0; to < T_enc; to++) {
            size_t idx = (size_t)to * (size_t)D + oc;
            x[idx] = whp_gelu_f(x[idx]) + ctx->enc_pos_emb[idx];
        }
    }

    /* 3. Encoder Transformer layers */
    const float attn_scale = 1.0f / sqrtf((float)ctx->d_head);
    for (int l = 0; l < ctx->n_enc_layers; l++) {
        WhpEncLayer *L = &ctx->enc_layers[l];
        whp_layernorm_f32(xn, x, L->attn_ln_w, L->attn_ln_b, T_enc, D, ctx->eps);
        whp_linear_f32(&L->q_w, L->q_b, xn, q, T_enc, 0);
        whp_linear_f32(&L->k_w, NULL,   xn, k, T_enc, 0);
        whp_linear_f32(&L->v_w, L->v_b, xn, v, T_enc, 0);

        for (int h = 0; h < ctx->n_head; h++) {
            int hoff = h * ctx->d_head;
            for (int t = 0; t < T_enc; t++) {
                const float *qt = q + (size_t)t * (size_t)D + hoff;
                float mx = -1e30f;
                for (int j = 0; j < T_enc; j++) {
                    const float *kj = k + (size_t)j * (size_t)D + hoff;
                    float s = whp_dot_f32(qt, kj, ctx->d_head) * attn_scale;
                    sc[j] = s;
                    if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (int j = 0; j < T_enc; j++) {
                    float e = expf(sc[j] - mx);
                    sc[j] = e;
                    sum += e;
                }
                float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                float *ao = at + (size_t)t * (size_t)D + hoff;
                memset(ao, 0, (size_t)ctx->d_head * sizeof(float));
                for (int j = 0; j < T_enc; j++) {
                    float p = sc[j] * inv;
                    const float *vj = v + (size_t)j * (size_t)D + hoff;
                    for (int d = 0; d < ctx->d_head; d++) ao[d] += p * vj[d];
                }
            }
        }
        whp_linear_f32(&L->o_w, L->o_b, at, x, T_enc, 1);

        whp_layernorm_f32(xn, x, L->mlp_ln_w, L->mlp_ln_b, T_enc, D, ctx->eps);
        whp_linear_f32(&L->fc1_w, L->fc1_b, xn, ff, T_enc, 0);
        size_t ff_tot = (size_t)T_enc * (size_t)F;
        for (size_t i = 0; i < ff_tot; i++) ff[i] = whp_gelu_f(ff[i]);
        whp_linear_f32(&L->fc2_w, L->fc2_b, ff, x, T_enc, 1);
    }

    whp_layernorm_f32(out_enc_f32, x, ctx->enc_ln_post_w, ctx->enc_ln_post_b, T_enc, D, ctx->eps);

    free(c1); free(x); free(xn); free(q); free(k); free(v); free(at); free(ff); free(sc);
    return T_enc;
}

int awzeal_whp_whisper_encode(
    const float *mel_f32, int n_mels, int n_frames, float *out_enc_f32
) {
    pthread_mutex_lock(&g_whp_mu);
    if (!g_whp || !g_whp->ready) { pthread_mutex_unlock(&g_whp_mu); return -1; }
    int rc = whp_whisper_encode_unlocked(g_whp, mel_f32, n_mels, n_frames, out_enc_f32);
    pthread_mutex_unlock(&g_whp_mu);
    return (rc > 0) ? 0 : rc;
}

/* ============================================================================
 * 5. Portable .audioproj.gguf Loader & Chunked 300s Pipeline
 * ============================================================================ */

enum WhpAudioProjType {
    WHP_AP_STACK_SWIGLU = 0,
    WHP_AP_STACK_GELU   = 1,
    WHP_AP_CONV_MLP     = 2
};

typedef struct {
    int ready;
    int fd;
    void *mmap_base;
    size_t mmap_size;
    size_t ram_bytes;

    int projector_type, sample_rate, n_mels, downsample_factor;
    int d_in, d_hidden, d_out;

    float *norm_w;
    WhpWeight fc_up_w, fc_gate_w, fc_out_w;
    float *fc_up_b, *fc_gate_b, *fc_out_b;
    float *conv_w, *conv_b;
} WhpAudioProjCtx;

static WhpAudioProjCtx *g_whp_ap = NULL;
static pthread_mutex_t g_whp_ap_mu = PTHREAD_MUTEX_INITIALIZER;

static void whp_ap_free_ctx(WhpAudioProjCtx *ap) {
    if (!ap) return;
    free(ap->norm_w);
    whp_free_weight(&ap->fc_up_w);
    whp_free_weight(&ap->fc_gate_w);
    whp_free_weight(&ap->fc_out_w);
    free(ap->fc_up_b); free(ap->fc_gate_b); free(ap->fc_out_b);
    free(ap->conv_w);  free(ap->conv_b);
    if (ap->mmap_base && ap->mmap_base != MAP_FAILED) munmap(ap->mmap_base, ap->mmap_size);
    if (ap->fd >= 0) close(ap->fd);
    free(ap);
}

int awzeal_whp_audioproj_load(const char *gguf_path) {
    if (!gguf_path || !*gguf_path) return -1;
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); return -3; }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { close(fd); return -4; }

    WhpAudioProjCtx *ap = (WhpAudioProjCtx *)calloc(1, sizeof(WhpAudioProjCtx));
    if (!ap) { munmap(mapped, (size_t)st.st_size); close(fd); return -5; }
    ap->fd = fd; ap->mmap_base = mapped; ap->mmap_size = (size_t)st.st_size;
    ap->projector_type = WHP_AP_STACK_SWIGLU;
    ap->sample_rate = 16000; ap->n_mels = 128; ap->downsample_factor = 4;

    WhpCur cur = { (const uint8_t *)mapped, (size_t)st.st_size, 0 };
    uint32_t magic = 0, version = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (whp_u32(&cur, &magic) || magic != WHP_GGUF_MAGIC ||
        whp_u32(&cur, &version) || version < 2 || version > 3 ||
        whp_u64(&cur, &n_tensors) || whp_u64(&cur, &n_kv)) {
        whp_ap_free_ctx(ap); return -6;
    }

    uint32_t alignment = 32;
    char key[256], sval[256];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0; int64_t iv = 0;
        if (whp_gguf_str(&cur, key, sizeof(key)) || whp_u32(&cur, &vt)) { whp_ap_free_ctx(ap); return -7; }
        if (strcmp(key, "general.alignment") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) { whp_ap_free_ctx(ap); return -7; }
            if (iv > 0) alignment = (uint32_t)iv;
        } else if (strcmp(key, "general.architecture") == 0) {
            if (vt != WHP_GT_STRING || whp_gguf_str(&cur, sval, sizeof(sval)) || strcmp(sval, "awzeal_audioproj") != 0) {
                whp_ap_free_ctx(ap); return -8;
            }
        } else if (strcmp(key, "audio.projector_type") == 0) {
            if (vt != WHP_GT_STRING || whp_gguf_str(&cur, sval, sizeof(sval))) { whp_ap_free_ctx(ap); return -8; }
            if      (strcmp(sval, "stack_swiglu") == 0) ap->projector_type = WHP_AP_STACK_SWIGLU;
            else if (strcmp(sval, "stack_gelu")   == 0) ap->projector_type = WHP_AP_STACK_GELU;
            else if (strcmp(sval, "conv_mlp")     == 0) ap->projector_type = WHP_AP_CONV_MLP;
            else { whp_ap_free_ctx(ap); return -9; }
        } else if (strcmp(key, "audio.sample_rate") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) { whp_ap_free_ctx(ap); return -7; } ap->sample_rate = (int)iv;
        } else if (strcmp(key, "audio.n_mels") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) { whp_ap_free_ctx(ap); return -7; } ap->n_mels = (int)iv;
        } else if (strcmp(key, "audio.downsample_factor") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) { whp_ap_free_ctx(ap); return -7; } ap->downsample_factor = (int)iv;
        } else if (strcmp(key, "audio.d_in") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) { whp_ap_free_ctx(ap); return -7; } ap->d_in = (int)iv;
        } else if (strcmp(key, "audio.d_hidden") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) { whp_ap_free_ctx(ap); return -7; } ap->d_hidden = (int)iv;
        } else if (strcmp(key, "audio.d_out") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) { whp_ap_free_ctx(ap); return -7; } ap->d_out = (int)iv;
        } else {
            if (whp_gguf_skip(&cur, vt)) { whp_ap_free_ctx(ap); return -7; }
        }
    }
    if (ap->n_mels <= 0 || ap->downsample_factor <= 0 || ap->d_in <= 0 || ap->d_hidden <= 0 || ap->d_out <= 0) {
        whp_ap_free_ctx(ap); return -10;
    }

    WhpTensorDesc *ts = (WhpTensorDesc *)calloc((size_t)n_tensors, sizeof(WhpTensorDesc));
    uint64_t *offs = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    if (!ts || !offs) { free(ts); free(offs); whp_ap_free_ctx(ap); return -11; }
    for (uint64_t i = 0; i < n_tensors; i++) {
        WhpTensorDesc *td = &ts[i];
        if (whp_gguf_str(&cur, td->name, sizeof(td->name)) || whp_u32(&cur, &td->n_dims) || td->n_dims > 4) {
            free(ts); free(offs); whp_ap_free_ctx(ap); return -12;
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < td->n_dims; d++) {
            if (whp_u64(&cur, &td->ne[d])) { free(ts); free(offs); whp_ap_free_ctx(ap); return -12; }
            nelem *= td->ne[d];
        }
        if (whp_u32(&cur, &td->type) || whp_u64(&cur, &offs[i])) {
            free(ts); free(offs); whp_ap_free_ctx(ap); return -12;
        }
        td->nbytes = whp_calc_nbytes(td->type, nelem);
    }
    size_t data_base = ((cur.pos + (size_t)alignment - 1u) / (size_t)alignment) * (size_t)alignment;
    for (uint64_t i = 0; i < n_tensors; i++) {
        size_t off = data_base + (size_t)offs[i];
        if (off + ts[i].nbytes > cur.size) { free(ts); free(offs); whp_ap_free_ctx(ap); return -13; }
        ts[i].data = cur.base + off;
    }
    free(offs);

    ap->norm_w   = whp_load_f32_copy(whp_find(ts, n_tensors, "audio_proj.norm.weight"),  &ap->ram_bytes);
    ap->fc_up_b  = whp_load_f32_copy(whp_find(ts, n_tensors, "audio_proj.fc_up.bias"),   &ap->ram_bytes);
    ap->fc_out_b = whp_load_f32_copy(whp_find(ts, n_tensors, "audio_proj.fc_out.bias"),  &ap->ram_bytes);
    if (!ap->norm_w ||
        whp_bind_weight(whp_find(ts, n_tensors, "audio_proj.fc_up.weight"),  &ap->fc_up_w,  &ap->ram_bytes) ||
        whp_bind_weight(whp_find(ts, n_tensors, "audio_proj.fc_out.weight"), &ap->fc_out_w, &ap->ram_bytes)) {
        free(ts); whp_ap_free_ctx(ap); return -14;
    }
    if (ap->projector_type == WHP_AP_STACK_SWIGLU) {
        ap->fc_gate_b = whp_load_f32_copy(whp_find(ts, n_tensors, "audio_proj.fc_gate.bias"), &ap->ram_bytes);
        if (whp_bind_weight(whp_find(ts, n_tensors, "audio_proj.fc_gate.weight"), &ap->fc_gate_w, &ap->ram_bytes)) {
            free(ts); whp_ap_free_ctx(ap); return -15;
        }
    } else if (ap->projector_type == WHP_AP_CONV_MLP) {
        ap->conv_w = whp_load_f32_copy(whp_find(ts, n_tensors, "audio_proj.conv_down.weight"), &ap->ram_bytes);
        ap->conv_b = whp_load_f32_copy(whp_find(ts, n_tensors, "audio_proj.conv_down.bias"),   &ap->ram_bytes);
        if (!ap->conv_w) { free(ts); whp_ap_free_ctx(ap); return -15; }
    }

    int k = ap->downsample_factor;
    int mlp_in = (ap->projector_type == WHP_AP_CONV_MLP) ? ap->d_hidden : (ap->d_in * k);
    if ((int)ap->fc_up_w.cols != mlp_in || (int)ap->fc_up_w.rows != ap->d_hidden ||
        (int)ap->fc_out_w.cols != ap->d_hidden || (int)ap->fc_out_w.rows != ap->d_out) {
        free(ts); whp_ap_free_ctx(ap); return -16;
    }
    free(ts);
    ap->ready = 1;

    pthread_mutex_lock(&g_whp_ap_mu);
    if (g_whp_ap) whp_ap_free_ctx(g_whp_ap);
    g_whp_ap = ap;
    pthread_mutex_unlock(&g_whp_ap_mu);
    return 0;
}

void awzeal_whp_audioproj_free(void) {
    pthread_mutex_lock(&g_whp_ap_mu);
    if (g_whp_ap) { whp_ap_free_ctx(g_whp_ap); g_whp_ap = NULL; }
    pthread_mutex_unlock(&g_whp_ap_mu);
}

int awzeal_whp_audioproj_ready(void) {
    pthread_mutex_lock(&g_whp_ap_mu);
    int r = (g_whp_ap && g_whp_ap->ready) ? 1 : 0;
    pthread_mutex_unlock(&g_whp_ap_mu);
    return r;
}

size_t awzeal_whp_audioproj_bytes(void) {
    pthread_mutex_lock(&g_whp_ap_mu);
    size_t b = (g_whp_ap && g_whp_ap->ready) ? g_whp_ap->ram_bytes : 0;
    pthread_mutex_unlock(&g_whp_ap_mu);
    return b;
}

int awzeal_whp_audioproj_dims(
    int *out_n_mels, int *out_downsample, int *out_d_in, int *out_d_hidden, int *out_d_out
) {
    pthread_mutex_lock(&g_whp_ap_mu);
    if (!g_whp_ap || !g_whp_ap->ready) { pthread_mutex_unlock(&g_whp_ap_mu); return -1; }
    if (out_n_mels)     *out_n_mels     = g_whp_ap->n_mels;
    if (out_downsample) *out_downsample = g_whp_ap->downsample_factor;
    if (out_d_in)       *out_d_in       = g_whp_ap->d_in;
    if (out_d_hidden)   *out_d_hidden   = g_whp_ap->d_hidden;
    if (out_d_out)      *out_d_out      = g_whp_ap->d_out;
    pthread_mutex_unlock(&g_whp_ap_mu);
    return 0;
}

static int whp_ap_forward_unlocked(
    WhpAudioProjCtx *ap, const float *enc_f32, int n_frames_enc,
    float *out_embd_f32, int *out_n_toks
) {
    if (!ap || !ap->ready || !enc_f32 || !out_embd_f32 || n_frames_enc <= 0) return -1;
    int k = ap->downsample_factor;
    int D = ap->d_in, H = ap->d_hidden;
    int T_tok = (n_frames_enc + k - 1) / k;
    int mlp_in = (ap->projector_type == WHP_AP_CONV_MLP) ? H : (D * k);

    float *x_in  = (float *)malloc((size_t)T_tok * (size_t)mlp_in * sizeof(float));
    float *xn    = (float *)calloc((size_t)T_tok * (size_t)mlp_in, sizeof(float));
    float *h_up  = (float *)malloc((size_t)T_tok * (size_t)H * sizeof(float));
    float *h_gt  = (float *)malloc((size_t)T_tok * (size_t)H * sizeof(float));
    if (!x_in || !xn || !h_up || !h_gt) {
        free(x_in); free(xn); free(h_up); free(h_gt); return -2;
    }

    if (ap->projector_type == WHP_AP_CONV_MLP) {
        for (int t = 0; t < T_tok; t++) {
            float *dst = x_in + (size_t)t * (size_t)H;
            for (int oc = 0; oc < H; oc++) {
                float sum = ap->conv_b ? ap->conv_b[oc] : 0.0f;
                const float *w_oc = ap->conv_w + (size_t)oc * (size_t)D * (size_t)k;
                for (int ic = 0; ic < D; ic++) {
                    const float *wk = w_oc + (size_t)ic * (size_t)k;
                    for (int ki = 0; ki < k; ki++) {
                        int ti = t * k + ki;
                        if (ti < n_frames_enc) sum += wk[ki] * enc_f32[(size_t)ti * (size_t)D + ic];
                    }
                }
                dst[oc] = sum;
            }
        }
    } else {
        memset(x_in, 0, (size_t)T_tok * (size_t)mlp_in * sizeof(float));
        for (int t = 0; t < T_tok; t++) {
            float *dst = x_in + (size_t)t * (size_t)mlp_in;
            for (int ki = 0; ki < k; ki++) {
                int ti = t * k + ki;
                if (ti < n_frames_enc) {
                    memcpy(dst + (size_t)ki * (size_t)D, enc_f32 + (size_t)ti * (size_t)D, (size_t)D * sizeof(float));
                }
            }
        }
    }

    whp_rmsnorm_f32(xn, x_in, ap->norm_w, T_tok, mlp_in, 1e-6f);
    whp_linear_f32(&ap->fc_up_w, ap->fc_up_b, xn, h_up, T_tok, 0);
    size_t htot = (size_t)T_tok * (size_t)H;
    if (ap->projector_type == WHP_AP_STACK_SWIGLU) {
        whp_linear_f32(&ap->fc_gate_w, ap->fc_gate_b, xn, h_gt, T_tok, 0);
        for (size_t i = 0; i < htot; i++) {
            float g = h_gt[i];
            h_gt[i] = (g / (1.0f + expf(-g))) * h_up[i];
        }
        whp_linear_f32(&ap->fc_out_w, ap->fc_out_b, h_gt, out_embd_f32, T_tok, 0);
    } else {
        for (size_t i = 0; i < htot; i++) h_up[i] = whp_gelu_f(h_up[i]);
        whp_linear_f32(&ap->fc_out_w, ap->fc_out_b, h_up, out_embd_f32, T_tok, 0);
    }

    free(x_in); free(xn); free(h_up); free(h_gt);
    if (out_n_toks) *out_n_toks = T_tok;
    return 0;
}

int awzeal_whp_audioproj_forward(
    const float *enc_f32, int n_frames_enc, float *out_embd_f32
) {
    pthread_mutex_lock(&g_whp_ap_mu);
    int rc = whp_ap_forward_unlocked(g_whp_ap, enc_f32, n_frames_enc, out_embd_f32, NULL);
    pthread_mutex_unlock(&g_whp_ap_mu);
    return rc;
}

int awzeal_whp_audio_encode_mel(
    const float *mel_f32, int n_mels, int n_frames,
    float *out_embd_f32, int *out_n_toks
) {
    if (!mel_f32 || !out_embd_f32 || n_frames <= 0 || n_frames > WHP_MAX_FRAMES) return -2;
    pthread_mutex_lock(&g_whp_mu);
    pthread_mutex_lock(&g_whp_ap_mu);
    if (!g_whp || !g_whp->ready || !g_whp_ap || !g_whp_ap->ready) {
        pthread_mutex_unlock(&g_whp_ap_mu); pthread_mutex_unlock(&g_whp_mu); return -1;
    }
    if (n_mels != g_whp->n_mels || n_mels != g_whp_ap->n_mels || g_whp->d_model != g_whp_ap->d_in) {
        pthread_mutex_unlock(&g_whp_ap_mu); pthread_mutex_unlock(&g_whp_mu); return -3;
    }

    int chunk_cap = g_whp->n_audio_ctx * 2;
    int max_enc   = g_whp->n_audio_ctx;
    int D         = g_whp->d_model;
    float *h_mel  = (float *)malloc((size_t)n_mels * (size_t)chunk_cap * sizeof(float));
    float *h_enc  = (float *)malloc((size_t)max_enc * (size_t)D * sizeof(float));
    if (!h_mel || !h_enc) {
        free(h_mel); free(h_enc);
        pthread_mutex_unlock(&g_whp_ap_mu); pthread_mutex_unlock(&g_whp_mu); return -4;
    }

    int total_toks = 0, rc = 0;
    for (int off = 0; off < n_frames; off += chunk_cap) {
        int c_len = n_frames - off;
        if (c_len > chunk_cap) c_len = chunk_cap;
        int c_pad = (c_len & 1) ? ((c_len + 1 <= chunk_cap) ? (c_len + 1) : c_len) : c_len;
        for (int m = 0; m < n_mels; m++) {
            float *dst = h_mel + (size_t)m * (size_t)c_pad;
            const float *src = mel_f32 + (size_t)m * (size_t)n_frames + (size_t)off;
            memcpy(dst, src, (size_t)c_len * sizeof(float));
            if (c_pad > c_len) dst[c_len] = 0.0f;
        }
        int t_enc = whp_whisper_encode_unlocked(g_whp, h_mel, n_mels, c_pad, h_enc);
        if (t_enc <= 0) { rc = -20; break; }
        int t_tok = 0;
        rc = whp_ap_forward_unlocked(g_whp_ap, h_enc, t_enc,
                                     out_embd_f32 + (size_t)total_toks * (size_t)g_whp_ap->d_out, &t_tok);
        if (rc != 0) { rc -= 40; break; }
        total_toks += t_tok;
    }

    free(h_mel); free(h_enc);
    pthread_mutex_unlock(&g_whp_ap_mu);
    pthread_mutex_unlock(&g_whp_mu);
    if (rc == 0 && out_n_toks) *out_n_toks = total_toks;
    return rc;
}

/* ============================================================================
 * 6. Portable Qwen3-VL .mmproj.gguf Loader & Forward Pass
 * ============================================================================ */

typedef struct {
    float *ln1_w, *ln1_b, *ln2_w, *ln2_b;
    WhpWeight qkv_w, out_w, ffn_up_w, ffn_dn_w;
    float *qkv_b, *out_b, *ffn_up_b, *ffn_dn_b;
} WhpMmLayer;

typedef struct {
    int ready;
    int fd;
    void *mmap_base;
    size_t mmap_size;
    size_t ram_bytes;

    int image_size, patch_size, merge_size;
    int n_embd, n_ff, n_layer, n_head, d_head, proj_dim, pos_grid;
    float eps, image_mean[3], image_std[3];

    float *patch_w, *patch_b, *pos_embd;
    float *pre_ln_w, *pre_ln_b, *post_ln_w, *post_ln_b;
    WhpMmLayer *layers;
    WhpWeight mm0_w, mm2_w;
    float *mm0_b, *mm2_b;
} WhpMmProjCtx;

static WhpMmProjCtx *g_whp_mm = NULL;
static pthread_mutex_t g_whp_mm_mu = PTHREAD_MUTEX_INITIALIZER;

static void whp_mm_free_ctx(WhpMmProjCtx *mm) {
    if (!mm) return;
    free(mm->patch_w); free(mm->patch_b); free(mm->pos_embd);
    free(mm->pre_ln_w); free(mm->pre_ln_b);
    free(mm->post_ln_w); free(mm->post_ln_b);
    if (mm->layers) {
        for (int l = 0; l < mm->n_layer; l++) {
            WhpMmLayer *L = &mm->layers[l];
            free(L->ln1_w); free(L->ln1_b); free(L->ln2_w); free(L->ln2_b);
            whp_free_weight(&L->qkv_w); whp_free_weight(&L->out_w);
            whp_free_weight(&L->ffn_up_w); whp_free_weight(&L->ffn_dn_w);
            free(L->qkv_b); free(L->out_b); free(L->ffn_up_b); free(L->ffn_dn_b);
        }
        free(mm->layers);
    }
    whp_free_weight(&mm->mm0_w); whp_free_weight(&mm->mm2_w);
    free(mm->mm0_b); free(mm->mm2_b);
    if (mm->mmap_base && mm->mmap_base != MAP_FAILED) munmap(mm->mmap_base, mm->mmap_size);
    if (mm->fd >= 0) close(mm->fd);
    free(mm);
}

int awzeal_whp_mmproj_load(const char *gguf_path) {
    if (!gguf_path || !*gguf_path) return -1;
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) return -2;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); return -3; }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { close(fd); return -4; }

    WhpMmProjCtx *mm = (WhpMmProjCtx *)calloc(1, sizeof(WhpMmProjCtx));
    if (!mm) { munmap(mapped, (size_t)st.st_size); close(fd); return -5; }
    mm->fd = fd; mm->mmap_base = mapped; mm->mmap_size = (size_t)st.st_size;
    mm->image_size = 768; mm->patch_size = 16; mm->merge_size = 2;
    mm->n_embd = 1152; mm->n_ff = 4304; mm->n_layer = 27; mm->n_head = 16;
    mm->proj_dim = 5120; mm->eps = 1e-6f;
    mm->image_mean[0] = mm->image_mean[1] = mm->image_mean[2] = 0.5f;
    mm->image_std[0]  = mm->image_std[1]  = mm->image_std[2]  = 0.5f;

    WhpCur cur = { (const uint8_t *)mapped, (size_t)st.st_size, 0 };
    uint32_t magic = 0, version = 0; uint64_t n_tensors = 0, n_kv = 0;
    if (whp_u32(&cur, &magic) || magic != WHP_GGUF_MAGIC ||
        whp_u32(&cur, &version) || version < 2 || version > 3 ||
        whp_u64(&cur, &n_tensors) || whp_u64(&cur, &n_kv)) {
        whp_mm_free_ctx(mm); return -6;
    }

    uint32_t alignment = 32;
    char key[256];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0; int64_t iv = 0;
        if (whp_gguf_str(&cur, key, sizeof(key)) || whp_u32(&cur, &vt)) { whp_mm_free_ctx(mm); return -7; }
        if (strcmp(key, "general.alignment") == 0) {
            if (whp_gguf_int(&cur, vt, &iv)) { whp_mm_free_ctx(mm); return -7; }
            if (iv > 0) alignment = (uint32_t)iv;
        } else if (strcmp(key, "clip.vision.image_size") == 0) {
            whp_gguf_int(&cur, vt, &iv); mm->image_size = (int)iv;
        } else if (strcmp(key, "clip.vision.patch_size") == 0) {
            whp_gguf_int(&cur, vt, &iv); mm->patch_size = (int)iv;
        } else if (strcmp(key, "clip.vision.spatial_merge_size") == 0) {
            whp_gguf_int(&cur, vt, &iv); mm->merge_size = (int)iv;
        } else if (strcmp(key, "clip.vision.embedding_length") == 0) {
            whp_gguf_int(&cur, vt, &iv); mm->n_embd = (int)iv;
        } else if (strcmp(key, "clip.vision.feed_forward_length") == 0) {
            whp_gguf_int(&cur, vt, &iv); mm->n_ff = (int)iv;
        } else if (strcmp(key, "clip.vision.block_count") == 0) {
            whp_gguf_int(&cur, vt, &iv); mm->n_layer = (int)iv;
        } else if (strcmp(key, "clip.vision.attention.head_count") == 0) {
            whp_gguf_int(&cur, vt, &iv); mm->n_head = (int)iv;
        } else if (strcmp(key, "clip.vision.projection_dim") == 0) {
            whp_gguf_int(&cur, vt, &iv); mm->proj_dim = (int)iv;
        } else if (strcmp(key, "clip.vision.attention.layer_norm_epsilon") == 0 && vt == WHP_GT_FLOAT32) {
            whp_f32(&cur, &mm->eps);
        } else if ((strcmp(key, "clip.vision.image_mean") == 0 || strcmp(key, "clip.vision.image_std") == 0) && vt == WHP_GT_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0;
            whp_u32(&cur, &et); whp_u64(&cur, &cnt);
            float *dst = (strcmp(key, "clip.vision.image_mean") == 0) ? mm->image_mean : mm->image_std;
            for (uint64_t k = 0; k < cnt; k++) {
                float fv = 0.5f;
                if (et == WHP_GT_FLOAT32) whp_f32(&cur, &fv); else whp_gguf_skip(&cur, et);
                if (k < 3) dst[k] = fv;
            }
        } else {
            if (whp_gguf_skip(&cur, vt)) { whp_mm_free_ctx(mm); return -7; }
        }
    }
    if (mm->n_head <= 0 || mm->n_embd <= 0 || mm->n_layer <= 0) { whp_mm_free_ctx(mm); return -8; }
    mm->d_head = mm->n_embd / mm->n_head;

    WhpTensorDesc *ts = (WhpTensorDesc *)calloc((size_t)n_tensors, sizeof(WhpTensorDesc));
    uint64_t *offs = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    if (!ts || !offs) { free(ts); free(offs); whp_mm_free_ctx(mm); return -9; }
    for (uint64_t i = 0; i < n_tensors; i++) {
        WhpTensorDesc *td = &ts[i];
        if (whp_gguf_str(&cur, td->name, sizeof(td->name)) || whp_u32(&cur, &td->n_dims) || td->n_dims > 4) {
            free(ts); free(offs); whp_mm_free_ctx(mm); return -10;
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < td->n_dims; d++) {
            if (whp_u64(&cur, &td->ne[d])) { free(ts); free(offs); whp_mm_free_ctx(mm); return -10; }
            nelem *= td->ne[d];
        }
        if (whp_u32(&cur, &td->type) || whp_u64(&cur, &offs[i])) {
            free(ts); free(offs); whp_mm_free_ctx(mm); return -10;
        }
        td->nbytes = whp_calc_nbytes(td->type, nelem);
    }
    size_t data_base = ((cur.pos + (size_t)alignment - 1u) / (size_t)alignment) * (size_t)alignment;
    for (uint64_t i = 0; i < n_tensors; i++) {
        size_t off = data_base + (size_t)offs[i];
        if (off + ts[i].nbytes > cur.size) { free(ts); free(offs); whp_mm_free_ctx(mm); return -11; }
        ts[i].data = cur.base + off;
    }
    free(offs);

    const WhpTensorDesc *tp0 = whp_find(ts, n_tensors, "v.patch_embd.weight");
    const WhpTensorDesc *tp1 = whp_find(ts, n_tensors, "v.patch_embd.weight.1");
    mm->patch_w = whp_load_f32_copy(tp0, &mm->ram_bytes);
    if (mm->patch_w && tp1) {
        size_t dummy = 0;
        float *w1 = whp_load_f32_copy(tp1, &dummy);
        if (w1) {
            uint64_t ne = 1; for (uint32_t d = 0; d < tp0->n_dims; d++) ne *= tp0->ne[d];
            for (uint64_t i = 0; i < ne; i++) mm->patch_w[i] += w1[i];
            free(w1);
        }
    }
    mm->patch_b = whp_load_f32_copy(whp_find(ts, n_tensors, "v.patch_embd.bias"), &mm->ram_bytes);
    const WhpTensorDesc *tpos = whp_find(ts, n_tensors, "v.position_embd.weight");
    mm->pos_embd = whp_load_f32_copy(tpos, &mm->ram_bytes);
    if (tpos) {
        uint64_t n_grid = tpos->ne[1];
        mm->pos_grid = (int)llround(sqrt((double)n_grid));
    }
    mm->pre_ln_w  = whp_load_f32_copy(whp_find(ts, n_tensors, "v.pre_ln.weight"),  &mm->ram_bytes);
    mm->pre_ln_b  = whp_load_f32_copy(whp_find(ts, n_tensors, "v.pre_ln.bias"),    &mm->ram_bytes);
    mm->post_ln_w = whp_load_f32_copy(whp_find(ts, n_tensors, "v.post_ln.weight"), &mm->ram_bytes);
    mm->post_ln_b = whp_load_f32_copy(whp_find(ts, n_tensors, "v.post_ln.bias"),   &mm->ram_bytes);
    mm->mm0_b     = whp_load_f32_copy(whp_find(ts, n_tensors, "mm.0.bias"),        &mm->ram_bytes);
    mm->mm2_b     = whp_load_f32_copy(whp_find(ts, n_tensors, "mm.2.bias"),        &mm->ram_bytes);
    if (!mm->patch_w || !mm->pos_embd || !mm->post_ln_w ||
        whp_bind_weight(whp_find(ts, n_tensors, "mm.0.weight"), &mm->mm0_w, &mm->ram_bytes) ||
        whp_bind_weight(whp_find(ts, n_tensors, "mm.2.weight"), &mm->mm2_w, &mm->ram_bytes)) {
        free(ts); whp_mm_free_ctx(mm); return -12;
    }

    mm->layers = (WhpMmLayer *)calloc((size_t)mm->n_layer, sizeof(WhpMmLayer));
    if (!mm->layers) { free(ts); whp_mm_free_ctx(mm); return -13; }
    for (int l = 0; l < mm->n_layer; l++) {
        WhpMmLayer *L = &mm->layers[l];
        char nm[128];
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.weight", l); L->ln1_w = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &mm->ram_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.bias",   l); L->ln1_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &mm->ram_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.weight", l); L->ln2_w = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &mm->ram_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.bias",   l); L->ln2_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &mm->ram_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.weight", l);
        if (whp_bind_weight(whp_find(ts, n_tensors, nm), &L->qkv_w, &mm->ram_bytes)) { free(ts); whp_mm_free_ctx(mm); return -14; }
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.bias", l);   L->qkv_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &mm->ram_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", l);
        if (whp_bind_weight(whp_find(ts, n_tensors, nm), &L->out_w, &mm->ram_bytes)) { free(ts); whp_mm_free_ctx(mm); return -14; }
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.bias", l);   L->out_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &mm->ram_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", l);
        if (whp_bind_weight(whp_find(ts, n_tensors, nm), &L->ffn_up_w, &mm->ram_bytes)) { free(ts); whp_mm_free_ctx(mm); return -14; }
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.bias", l);     L->ffn_up_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &mm->ram_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", l);
        if (whp_bind_weight(whp_find(ts, n_tensors, nm), &L->ffn_dn_w, &mm->ram_bytes)) { free(ts); whp_mm_free_ctx(mm); return -14; }
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.bias", l);   L->ffn_dn_b = whp_load_f32_copy(whp_find(ts, n_tensors, nm), &mm->ram_bytes);
    }
    free(ts);
    mm->ready = 1;

    pthread_mutex_lock(&g_whp_mm_mu);
    if (g_whp_mm) whp_mm_free_ctx(g_whp_mm);
    g_whp_mm = mm;
    pthread_mutex_unlock(&g_whp_mm_mu);
    return 0;
}

void awzeal_whp_mmproj_free(void) {
    pthread_mutex_lock(&g_whp_mm_mu);
    if (g_whp_mm) { whp_mm_free_ctx(g_whp_mm); g_whp_mm = NULL; }
    pthread_mutex_unlock(&g_whp_mm_mu);
}

int awzeal_whp_mmproj_ready(void) {
    pthread_mutex_lock(&g_whp_mm_mu);
    int r = (g_whp_mm && g_whp_mm->ready) ? 1 : 0;
    pthread_mutex_unlock(&g_whp_mm_mu);
    return r;
}

size_t awzeal_whp_mmproj_bytes(void) {
    pthread_mutex_lock(&g_whp_mm_mu);
    size_t b = (g_whp_mm && g_whp_mm->ready) ? g_whp_mm->ram_bytes : 0;
    pthread_mutex_unlock(&g_whp_mm_mu);
    return b;
}

int awzeal_whp_mmproj_dims(
    int *out_patch, int *out_merge, int *out_proj_dim, int *out_img_size,
    float *out_mean3, float *out_std3
) {
    pthread_mutex_lock(&g_whp_mm_mu);
    if (!g_whp_mm || !g_whp_mm->ready) { pthread_mutex_unlock(&g_whp_mm_mu); return -1; }
    if (out_patch)    *out_patch    = g_whp_mm->patch_size;
    if (out_merge)    *out_merge    = g_whp_mm->merge_size;
    if (out_proj_dim) *out_proj_dim = g_whp_mm->proj_dim;
    if (out_img_size) *out_img_size = g_whp_mm->image_size;
    if (out_mean3)    memcpy(out_mean3, g_whp_mm->image_mean, 3 * sizeof(float));
    if (out_std3)     memcpy(out_std3,  g_whp_mm->image_std,  3 * sizeof(float));
    pthread_mutex_unlock(&g_whp_mm_mu);
    return 0;
}

int awzeal_whp_mmproj_encode_rgb(
    const float *rgb_chw, int width, int height,
    float *out_embd_f32, int *out_nx, int *out_ny
) {
    pthread_mutex_lock(&g_whp_mm_mu);
    WhpMmProjCtx *mm = g_whp_mm;
    if (!mm || !mm->ready || !rgb_chw || !out_embd_f32 || width <= 0 || height <= 0) {
        pthread_mutex_unlock(&g_whp_mm_mu);
        return -1;
    }
    int P = mm->patch_size, M = mm->merge_size, factor = P * M;
    if ((width % factor) != 0 || (height % factor) != 0) {
        pthread_mutex_unlock(&g_whp_mm_mu);
        return -2;
    }
    int H_p = height / P, W_p = width / P;
    int H_m = H_p / M,    W_m = W_p / M;
    int N   = H_p * W_p;
    int N_vis = H_m * W_m;
    int D = mm->n_embd, F = mm->n_ff, G = mm->pos_grid > 1 ? mm->pos_grid : 48;
    int patch_k = 3 * P * P;
    int big_w = (3 * D > F) ? (3 * D) : F;
    int merged_d = D * M * M;

    float *x0  = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    float *x1  = (float *)malloc((size_t)N * (size_t)D * sizeof(float));
    float *big = (float *)malloc((size_t)N * (size_t)big_w * sizeof(float));
    float *mid = (float *)malloc((size_t)N_vis * (size_t)merged_d * sizeof(float));
    float *sc  = (float *)malloc((size_t)N * sizeof(float));
    float *pt  = (float *)malloc((size_t)patch_k * sizeof(float));
    if (!x0 || !x1 || !big || !mid || !sc || !pt) {
        free(x0); free(x1); free(big); free(mid); free(sc); free(pt);
        pthread_mutex_unlock(&g_whp_mm_mu);
        return -3;
    }

    size_t hw = (size_t)width * (size_t)height;
    int pp = P * P;
    for (int ptr = 0; ptr < N; ptr++) {
        int merge_idx = ptr / (M * M);
        int sub       = ptr % (M * M);
        int ty = merge_idx / W_m, tx = merge_idx % W_m;
        int dy = sub / M,         dx = sub % M;
        int y  = ty * M + dy,     x0_c = tx * M + dx;
        int py0 = y * P,          px0  = x0_c * P;

        for (int idx = 0; idx < patch_k; idx++) {
            int c = idx / pp, rem = idx - c * pp, ky = rem / P, kx = rem - ky * P;
            pt[idx] = rgb_chw[(size_t)c * hw + (size_t)(py0 + ky) * (size_t)width + (px0 + kx)];
        }

        float sy = (H_p > 1) ? ((float)y    * (float)(G - 1) / (float)(H_p - 1)) : 0.0f;
        float sx = (W_p > 1) ? ((float)x0_c * (float)(G - 1) / (float)(W_p - 1)) : 0.0f;
        int iy0 = (int)floorf(sy), ix0 = (int)floorf(sx);
        int iy1 = (iy0 + 1 < G) ? (iy0 + 1) : (G - 1);
        int ix1 = (ix0 + 1 < G) ? (ix0 + 1) : (G - 1);
        float wy = sy - (float)iy0, wx = sx - (float)ix0;
        float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
        float w10 = wy * (1.0f - wx),          w11 = wy * wx;
        const float *e00 = mm->pos_embd + (size_t)(iy0 * G + ix0) * D;
        const float *e01 = mm->pos_embd + (size_t)(iy0 * G + ix1) * D;
        const float *e10 = mm->pos_embd + (size_t)(iy1 * G + ix0) * D;
        const float *e11 = mm->pos_embd + (size_t)(iy1 * G + ix1) * D;

        float *dst = x0 + (size_t)ptr * D;
        for (int d = 0; d < D; d++) {
            float v = whp_dot_f32(mm->patch_w + (size_t)d * patch_k, pt, patch_k);
            if (mm->patch_b) v += mm->patch_b[d];
            v += w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
            dst[d] = v;
        }
    }
    if (mm->pre_ln_w) {
        whp_layernorm_f32(x0, x0, mm->pre_ln_w, mm->pre_ln_b, N, D, mm->eps);
    }

    int hd = mm->d_head, half_d = hd / 2, quarter_d = hd / 4;
    float attn_sc = 1.0f / sqrtf((float)hd);
    for (int l = 0; l < mm->n_layer; l++) {
        WhpMmLayer *L = &mm->layers[l];
        whp_layernorm_f32(x1, x0, L->ln1_w, L->ln1_b, N, D, mm->eps);
        whp_linear_f32(&L->qkv_w, L->qkv_b, x1, big, N, 0);

        /* 2D Vision RoPE on Q and K */
        for (int ptr = 0; ptr < N; ptr++) {
            int merge_idx = ptr / (M * M), sub = ptr % (M * M);
            int ty = merge_idx / W_m, tx = merge_idx % W_m;
            float py = (float)(ty * M + (sub / M));
            float px = (float)(tx * M + (sub % M));
            float *qkv = big + (size_t)ptr * (size_t)(3 * D);
            for (int h = 0; h < mm->n_head; h++) {
                for (int qk = 0; qk < 2; qk++) {
                    float *vec = qkv + (size_t)qk * D + (size_t)h * hd;
                    for (int k = 0; k < half_d; k++) {
                        int freq_idx = (k < quarter_d) ? k : (k - quarter_d);
                        float coord  = (k < quarter_d) ? py : px;
                        float ang = coord * powf(10000.0f, -2.0f * (float)freq_idx / (float)half_d);
                        float cs = cosf(ang), sn = sinf(ang);
                        float v0 = vec[k], v1 = vec[k + half_d];
                        vec[k]          = v0 * cs - v1 * sn;
                        vec[k + half_d] = v0 * sn + v1 * cs;
                    }
                }
            }
        }

        /* Bidirectional ViT attention */
        for (int h = 0; h < mm->n_head; h++) {
            int hoff = h * hd;
            for (int i = 0; i < N; i++) {
                const float *qi = big + (size_t)i * (size_t)(3 * D) + hoff;
                float mx = -1e30f;
                for (int j = 0; j < N; j++) {
                    const float *kj = big + (size_t)j * (size_t)(3 * D) + D + hoff;
                    float s = whp_dot_f32(qi, kj, hd) * attn_sc;
                    sc[j] = s; if (s > mx) mx = s;
                }
                float sum = 0.0f;
                for (int j = 0; j < N; j++) { float e = expf(sc[j] - mx); sc[j] = e; sum += e; }
                float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                float *ao = x1 + (size_t)i * D + hoff;
                memset(ao, 0, (size_t)hd * sizeof(float));
                for (int j = 0; j < N; j++) {
                    float p = sc[j] * inv;
                    const float *vj = big + (size_t)j * (size_t)(3 * D) + 2 * D + hoff;
                    for (int d = 0; d < hd; d++) ao[d] += p * vj[d];
                }
            }
        }
        whp_linear_f32(&L->out_w, L->out_b, x1, x0, N, 1);

        whp_layernorm_f32(x1, x0, L->ln2_w, L->ln2_b, N, D, mm->eps);
        whp_linear_f32(&L->ffn_up_w, L->ffn_up_b, x1, big, N, 0);
        size_t f_tot = (size_t)N * (size_t)F;
        for (size_t i = 0; i < f_tot; i++) big[i] = whp_gelu_f(big[i]);
        whp_linear_f32(&L->ffn_dn_w, L->ffn_dn_b, big, x0, N, 1);
    }

    whp_layernorm_f32(x0, x0, mm->post_ln_w, mm->post_ln_b, N, D, mm->eps);
    /* x0 is already in 2x2 spatial-merge contiguous order [N_vis, merged_d] */
    whp_linear_f32(&mm->mm0_w, mm->mm0_b, x0, mid, N_vis, 0);
    size_t m_tot = (size_t)N_vis * (size_t)merged_d;
    for (size_t i = 0; i < m_tot; i++) mid[i] = whp_gelu_f(mid[i]);
    whp_linear_f32(&mm->mm2_w, mm->mm2_b, mid, out_embd_f32, N_vis, 0);

    free(x0); free(x1); free(big); free(mid); free(sc); free(pt);
    if (out_nx) *out_nx = W_m;
    if (out_ny) *out_ny = H_m;
    pthread_mutex_unlock(&g_whp_mm_mu);
    return N_vis;
}
