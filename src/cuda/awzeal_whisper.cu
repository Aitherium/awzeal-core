/* awzeal_whisper.cu -- Plane 1 Native CUDA Whisper-large-v3-turbo STT Kernel
 * for awzeal (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + cuBLAS + POSIX mmap.
 *   - Zero PyTorch, zero extra CUDA context, zero DB/secret/ops-daemon code.
 *
 * Supports both whisper.cpp GGML binary (.bin, magic 0x67676d6c) and GGUF v2/v3
 * (.gguf, magic 0x46554747) weight files with F32, F16, and Q8_0 tensors, plus
 * on-demand GPU upload & full VRAM eviction (`awzeal_whisper_load` / `awzeal_whisper_unload`).
 *
 * Whisper-large-v3-turbo canonical dimensions:
 *   n_mels=128, n_audio_ctx=1500, d_model=1280, n_head=20 (d_head=64),
 *   n_enc_layers=32, n_dec_layers=4, n_text_ctx=448, n_vocab=51866.
 *   (All dimensions are read dynamically from the loaded model header so
 *    smaller synthetic test models run with <2 MB VRAM.)
 *
 * Build (inside a CUDA 12.9 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     src/cuda/awzeal_whisper.cu -lcublas -o build/libawzeal_whisper.so
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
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

/* ============================================================================
 * 0. Constants, Format Enums & Host FP16 Helpers
 * ============================================================================ */

#define WH_GGML_MAGIC 0x67676d6cu /* "lmgg" */
#define WH_GGUF_MAGIC 0x46554747u /* "GGUF" */

enum WhGgmlType {
    WH_TYPE_F32  = 0,
    WH_TYPE_F16  = 1,
    WH_TYPE_Q8_0 = 8,
    WH_TYPE_BF16 = 30
};

enum WhGgufValType {
    WH_GT_UINT8   = 0,
    WH_GT_INT8    = 1,
    WH_GT_UINT16  = 2,
    WH_GT_INT16   = 3,
    WH_GT_UINT32  = 4,
    WH_GT_INT32   = 5,
    WH_GT_FLOAT32 = 6,
    WH_GT_BOOL    = 7,
    WH_GT_STRING  = 8,
    WH_GT_ARRAY   = 9,
    WH_GT_UINT64  = 10,
    WH_GT_INT64   = 11,
    WH_GT_FLOAT64 = 12
};

static inline float wh_f16_to_f32_host(uint16_t h) {
    uint32_t s = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x03FFu;
    uint32_t out;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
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

static inline uint16_t wh_f32_to_f16_host(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t  e = (int32_t)((x >> 23) & 0xFFu) - 112;
    uint32_t m = x & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x00800000u) >> (1 - e);
        uint32_t res = (m + 0x00000FFFu + ((m >> 13) & 1u)) >> 13;
        return (uint16_t)(s | res);
    } else if (e == 143) {
        if (m == 0) return (uint16_t)(s | 0x7C00u);
        return (uint16_t)(s | 0x7C00u | (m >> 13) | 1u);
    } else if (e > 30) {
        return (uint16_t)(s | 0x7C00u);
    }
    uint32_t res = ((uint32_t)e << 10) + ((m + 0x00000FFFu + ((m >> 13) & 1u)) >> 13);
    if (res > 0x7C00u) res = 0x7C00u;
    return (uint16_t)(s | res);
}

static inline float wh_bf16_to_f32_host(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

/* ============================================================================
 * 1. Model & Context Data Structures
 * ============================================================================ */

struct WhWeight {
    void    *d_ptr;   /* Q8_0 raw bytes if is_q8, else __half* [rows, cols] */
    uint32_t rows;    /* out_dim (N) */
    uint32_t cols;    /* in_dim  (K) */
    int      is_q8;
};

struct WhEncLayer {
    float   *d_attn_ln_w; /* [D] */
    float   *d_attn_ln_b; /* [D] */
    WhWeight q_w;         /* [D, D] */
    float   *d_q_b;       /* [D] */
    WhWeight k_w;         /* [D, D] (no bias in Whisper) */
    WhWeight v_w;         /* [D, D] */
    float   *d_v_b;       /* [D] */
    WhWeight o_w;         /* [D, D] */
    float   *d_o_b;       /* [D] */

    float   *d_mlp_ln_w;  /* [D] */
    float   *d_mlp_ln_b;  /* [D] */
    WhWeight fc1_w;       /* [F, D] */
    float   *d_fc1_b;     /* [F] */
    WhWeight fc2_w;       /* [D, F] */
    float   *d_fc2_b;     /* [D] */
};

struct WhDecLayer {
    float   *d_attn_ln_w;       /* [D] */
    float   *d_attn_ln_b;       /* [D] */
    WhWeight self_q_w;          /* [D, D] */
    float   *d_self_q_b;        /* [D] */
    WhWeight self_k_w;          /* [D, D] */
    WhWeight self_v_w;          /* [D, D] */
    float   *d_self_v_b;        /* [D] */
    WhWeight self_o_w;          /* [D, D] */
    float   *d_self_o_b;        /* [D] */

    float   *d_cross_ln_w;      /* [D] */
    float   *d_cross_ln_b;      /* [D] */
    WhWeight cross_q_w;         /* [D, D] */
    float   *d_cross_q_b;       /* [D] */
    WhWeight cross_k_w;         /* [D, D] */
    WhWeight cross_v_w;         /* [D, D] */
    float   *d_cross_v_b;       /* [D] */
    WhWeight cross_o_w;         /* [D, D] */
    float   *d_cross_o_b;       /* [D] */

    float   *d_mlp_ln_w;        /* [D] */
    float   *d_mlp_ln_b;        /* [D] */
    WhWeight fc1_w;             /* [F, D] */
    float   *d_fc1_b;           /* [F] */
    WhWeight fc2_w;             /* [D, F] */
    float   *d_fc2_b;           /* [D] */
};

struct WhCtx {
    int ready;
    int q8_resident;
    int encoder_only;

    /* POSIX mmap backing store */
    int      fd;
    void    *mmap_base;
    size_t   mmap_size;

    /* Hyperparameters (defaults match Whisper-large-v3-turbo) */
    int   n_mels;        /* 128 */
    int   n_audio_ctx;   /* 1500 */
    int   d_model;       /* 1280 */
    int   n_head;        /* 20 */
    int   d_head;        /* 64 */
    int   n_enc_layers;  /* 32 */
    int   n_dec_layers;  /* 4 */
    int   n_text_ctx;    /* 448 */
    int   n_vocab;       /* 51866 */
    int   n_ff;          /* 5120 */
    float eps;           /* 1e-5 */

    /* CUDA resources (co-resident in current primary CUDA context) */
    cudaStream_t   stream;
    cublasHandle_t cublas;

    /* Encoder frontend & post-norm */
    float *d_conv1_w;      /* [D, n_mels, 3] F32 */
    float *d_conv1_b;      /* [D] F32 */
    float *d_conv2_w;      /* [D, D, 3] F32 */
    float *d_conv2_b;      /* [D] F32 */
    float *d_enc_pos_emb;  /* [n_audio_ctx, D] F32 */
    float *d_enc_ln_post_w;/* [D] F32 */
    float *d_enc_ln_post_b;/* [D] F32 */
    WhEncLayer *enc_layers;

    /* Decoder embeddings, layers, final norm & optional untied proj */
    WhWeight tok_emb_w;    /* [n_vocab, D] (Q8_0 or F16) */
    WhWeight proj_w;       /* [n_vocab, D] (if untied, else mirrors tok_emb_w) */
    int      proj_tied;
    float   *d_dec_pos_emb;/* [n_text_ctx, D] F32 */
    float   *d_dec_ln_w;   /* [D] F32 */
    float   *d_dec_ln_b;   /* [D] F32 */
    WhDecLayer *dec_layers;

    /* Encoder scratch buffers */
    int     cap_mel_frames;
    float  *d_mel;         /* [n_mels, cap_mel_frames] */
    float  *d_conv1_out;   /* [D, cap_mel_frames] */
    float  *d_enc_x;       /* [n_audio_ctx, D] */
    float  *d_enc_xn;      /* [n_audio_ctx, D] */
    float  *d_enc_q;       /* [n_audio_ctx, D] */
    float  *d_enc_k;       /* [n_audio_ctx, D] */
    float  *d_enc_v;       /* [n_audio_ctx, D] */
    float  *d_enc_attn;    /* [n_audio_ctx, D] */
    float  *d_enc_ff;      /* [n_audio_ctx, n_ff] */
    __half *d_x_h;         /* [max(n_audio_ctx * max(D, n_ff), D)] */
    __half *d_deq_w;       /* [max(n_ff * D, D * D)] */
    float  *d_deq_w_f32;   /* [max(n_ff * D, D * D)] FP32 accum for WhisperV3 drift < 1e-2 */
    size_t  cap_deq_w;

    /* Decoder state & KV caches */
    int     cur_enc_frames; /* T_enc from last awzeal_whisper_encode */
    float  *d_cross_k_cache;/* [n_dec_layers, n_audio_ctx, D] */
    float  *d_cross_v_cache;/* [n_dec_layers, n_audio_ctx, D] */
    float  *d_self_k_cache; /* [n_dec_layers, n_text_ctx, D] */
    float  *d_self_v_cache; /* [n_dec_layers, n_text_ctx, D] */

    float  *d_dec_x;        /* [D] */
    float  *d_dec_xn;       /* [D] */
    float  *d_dec_q;        /* [D] */
    float  *d_dec_attn;     /* [D] */
    float  *d_dec_ff;       /* [n_ff] */
    float  *d_logits;       /* [n_vocab] */

    size_t  vram_bytes;
};

static WhCtx *g_wh = NULL;
static pthread_mutex_t g_wh_mu = PTHREAD_MUTEX_INITIALIZER;

/* ============================================================================
 * 2. POSIX mmap Cursor & Tensor Directory (GGML + GGUF)
 * ============================================================================ */

struct WhMmapCur {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
};

static inline int cur_read(WhMmapCur *c, void *dst, size_t n) {
    if (c->pos + n > c->size) return -1;
    memcpy(dst, c->base + c->pos, n);
    c->pos += n;
    return 0;
}
static inline int cur_skip(WhMmapCur *c, size_t n) {
    if (c->pos + n > c->size) return -1;
    c->pos += n;
    return 0;
}
static inline int cur_u32(WhMmapCur *c, uint32_t *v) { return cur_read(c, v, 4); }
static inline int cur_i32(WhMmapCur *c, int32_t  *v) { return cur_read(c, v, 4); }
static inline int cur_u64(WhMmapCur *c, uint64_t *v) { return cur_read(c, v, 8); }

static int cur_gguf_str(WhMmapCur *c, char *buf, size_t cap) {
    uint64_t len = 0;
    if (cur_u64(c, &len) != 0) return -1;
    if (c->pos + len > c->size) return -1;
    size_t keep = (len < cap - 1) ? (size_t)len : (cap - 1);
    if (keep > 0) memcpy(buf, c->base + c->pos, keep);
    buf[keep] = '\0';
    c->pos += (size_t)len;
    return 0;
}

static int cur_gguf_skip_val(WhMmapCur *c, uint32_t vt) {
    switch (vt) {
        case WH_GT_UINT8: case WH_GT_INT8: case WH_GT_BOOL: return cur_skip(c, 1);
        case WH_GT_UINT16: case WH_GT_INT16:                return cur_skip(c, 2);
        case WH_GT_UINT32: case WH_GT_INT32: case WH_GT_FLOAT32: return cur_skip(c, 4);
        case WH_GT_UINT64: case WH_GT_INT64: case WH_GT_FLOAT64: return cur_skip(c, 8);
        case WH_GT_STRING: {
            uint64_t len = 0;
            if (cur_u64(c, &len) != 0) return -1;
            return cur_skip(c, (size_t)len);
        }
        case WH_GT_ARRAY: {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (cur_u32(c, &et) != 0 || cur_u64(c, &cnt) != 0) return -1;
            if (et == WH_GT_STRING || et == WH_GT_ARRAY) {
                for (uint64_t i = 0; i < cnt; i++) {
                    if (cur_gguf_skip_val(c, et) != 0) return -1;
                }
                return 0;
            }
            size_t esz = 0;
            if (et == WH_GT_UINT8 || et == WH_GT_INT8 || et == WH_GT_BOOL) esz = 1;
            else if (et == WH_GT_UINT16 || et == WH_GT_INT16) esz = 2;
            else if (et == WH_GT_UINT32 || et == WH_GT_INT32 || et == WH_GT_FLOAT32) esz = 4;
            else if (et == WH_GT_UINT64 || et == WH_GT_INT64 || et == WH_GT_FLOAT64) esz = 8;
            else return -1;
            return cur_skip(c, (size_t)(cnt * esz));
        }
        default:
            return -1;
    }
}

static int cur_gguf_int(WhMmapCur *c, uint32_t vt, int64_t *out) {
    uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
    if (vt == WH_GT_UINT32) { if (cur_u32(c, &u32)) return -1; *out = (int64_t)u32; return 0; }
    if (vt == WH_GT_INT32)  { if (cur_i32(c, &i32)) return -1; *out = (int64_t)i32; return 0; }
    if (vt == WH_GT_UINT64) { if (cur_u64(c, &u64)) return -1; *out = (int64_t)u64; return 0; }
    if (vt == WH_GT_INT64)  { if (cur_read(c, &i64, 8)) return -1; *out = i64; return 0; }
    return cur_gguf_skip_val(c, vt);
}

struct WhTensorDesc {
    char           name[128];
    uint32_t       n_dims;
    uint64_t       ne[4];
    uint32_t       type;
    const uint8_t *data;
    size_t         nbytes;
};

static size_t wh_calc_nbytes(uint32_t type, uint64_t nelem) {
    if (type == WH_TYPE_F32)  return (size_t)(nelem * 4ULL);
    if (type == WH_TYPE_F16)  return (size_t)(nelem * 2ULL);
    if (type == WH_TYPE_BF16) return (size_t)(nelem * 2ULL);
    if (type == WH_TYPE_Q8_0) return (size_t)((nelem / 32ULL) * 34ULL);
    return 0;
}

static const WhTensorDesc *wh_find(const WhTensorDesc *ts, size_t n, const char *name) {
    for (size_t i = 0; i < n; i++) {
        if (strcmp(ts[i].name, name) == 0) return &ts[i];
    }
    return NULL;
}

static const WhTensorDesc *wh_find2(const WhTensorDesc *ts, size_t n, const char *a, const char *b) {
    const WhTensorDesc *t = wh_find(ts, n, a);
    return t ? t : wh_find(ts, n, b);
}

/* Upload tensor as F32 array on GPU (converts F16/Q8_0 on host if needed) */
static int wh_upload_f32(const WhTensorDesc *td, float **d_out, size_t *vram_acc) {
    if (!td || !td->data) return -1;
    uint64_t nelem = 1;
    for (uint32_t i = 0; i < td->n_dims; i++) nelem *= td->ne[i];
    size_t gpu_bytes = (size_t)nelem * sizeof(float);

    float *h_f32 = NULL;
    int must_free = 0;
    if (td->type == WH_TYPE_F32) {
        h_f32 = (float *)td->data;
    } else if (td->type == WH_TYPE_F16) {
        h_f32 = (float *)malloc(gpu_bytes);
        if (!h_f32) return -2;
        must_free = 1;
        const uint16_t *src = (const uint16_t *)td->data;
        for (uint64_t i = 0; i < nelem; i++) h_f32[i] = wh_f16_to_f32_host(src[i]);
    } else if (td->type == WH_TYPE_BF16) {
        h_f32 = (float *)malloc(gpu_bytes);
        if (!h_f32) return -2;
        must_free = 1;
        const uint16_t *src = (const uint16_t *)td->data;
        for (uint64_t i = 0; i < nelem; i++) h_f32[i] = wh_bf16_to_f32_host(src[i]);
    } else if (td->type == WH_TYPE_Q8_0) {
        h_f32 = (float *)malloc(gpu_bytes);
        if (!h_f32) return -2;
        must_free = 1;
        size_t n_blk = (size_t)(nelem / 32ULL);
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = td->data + b * 34u;
            uint16_t d_bits;
            memcpy(&d_bits, bp, 2);
            float d = wh_f16_to_f32_host(d_bits);
            const int8_t *qs = (const int8_t *)(bp + 2);
            for (int k = 0; k < 32; k++) h_f32[b * 32u + k] = d * (float)qs[k];
        }
    } else {
        return -3;
    }

    cudaError_t ce = cudaMalloc(d_out, gpu_bytes);
    if (ce != cudaSuccess) {
        if (must_free) free(h_f32);
        return -4;
    }
    ce = cudaMemcpy(*d_out, h_f32, gpu_bytes, cudaMemcpyHostToDevice);
    if (must_free) free(h_f32);
    if (ce != cudaSuccess) return -5;
    *vram_acc += gpu_bytes;
    return 0;
}

/* Upload 2D linear weight [N, K] (ne[0]=K, ne[1]=N) as Q8_0 (if q8_resident) or FP16 */
static int wh_upload_weight(const WhTensorDesc *td, int q8_resident, WhWeight *out, size_t *vram_acc) {
    if (!td || !td->data || td->n_dims < 2) return -1;
    uint32_t cols = (uint32_t)td->ne[0]; /* K */
    uint32_t rows = (uint32_t)td->ne[1]; /* N */
    out->rows = rows;
    out->cols = cols;

    if (td->type == WH_TYPE_Q8_0 && q8_resident) {
        out->is_q8 = 1;
        if (cudaMalloc(&out->d_ptr, td->nbytes) != cudaSuccess) return -2;
        if (cudaMemcpy(out->d_ptr, td->data, td->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
        *vram_acc += td->nbytes;
        return 0;
    }

    out->is_q8 = 0;
    size_t nelem = (size_t)rows * (size_t)cols;
    size_t f16_bytes = nelem * sizeof(uint16_t);
    uint16_t *h_f16 = NULL;
    int must_free = 0;

    if (td->type == WH_TYPE_F16) {
        h_f16 = (uint16_t *)td->data;
    } else if (td->type == WH_TYPE_F32) {
        h_f16 = (uint16_t *)malloc(f16_bytes);
        if (!h_f16) return -4;
        must_free = 1;
        const float *src = (const float *)td->data;
        for (size_t i = 0; i < nelem; i++) h_f16[i] = wh_f32_to_f16_host(src[i]);
    } else if (td->type == WH_TYPE_BF16) {
        h_f16 = (uint16_t *)malloc(f16_bytes);
        if (!h_f16) return -4;
        must_free = 1;
        const uint16_t *src = (const uint16_t *)td->data;
        for (size_t i = 0; i < nelem; i++) h_f16[i] = wh_f32_to_f16_host(wh_bf16_to_f32_host(src[i]));
    } else if (td->type == WH_TYPE_Q8_0) {
        h_f16 = (uint16_t *)malloc(f16_bytes);
        if (!h_f16) return -5;
        must_free = 1;
        size_t n_blk = nelem / 32u;
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = td->data + b * 34u;
            uint16_t d_bits;
            memcpy(&d_bits, bp, 2);
            float d = wh_f16_to_f32_host(d_bits);
            const int8_t *qs = (const int8_t *)(bp + 2);
            uint16_t *dst = h_f16 + b * 32u;
            for (int k = 0; k < 32; k++) dst[k] = wh_f32_to_f16_host(d * (float)qs[k]);
        }
    } else {
        return -6;
    }

    cudaError_t ce = cudaMalloc(&out->d_ptr, f16_bytes);
    if (ce != cudaSuccess) {
        if (must_free) free(h_f16);
        return -7;
    }
    ce = cudaMemcpy(out->d_ptr, h_f16, f16_bytes, cudaMemcpyHostToDevice);
    if (must_free) free(h_f16);
    if (ce != cudaSuccess) return -8;
    *vram_acc += f16_bytes;
    return 0;
}

/* ============================================================================
 * 3. Whisper CUDA Kernels
 * ============================================================================ */

__device__ __forceinline__ float wh_gelu_f(float x) {
    /* Whisper uses standard tanh-approximation GELU */
    return 0.5f * x * (1.0f + tanhf(0.7978845608028654f * (x + 0.044715f * x * x * x)));
}

/* Conv1D (kernel_size=3, padding=1, stride=1) + bias + GELU:
 *   in:  [C_in, T_in]
 *   w:   [C_out, C_in, 3]
 *   b:   [C_out]
 *   out: [C_out, T_in]
 * Grid: (T_in, C_out), blockDim: 128 (reduces across C_in). */
__global__ void k_wh_conv1_gelu(
    const float * __restrict__ x,
    const float * __restrict__ w,
    const float * __restrict__ b,
    float       * __restrict__ y,
    int C_in, int C_out, int T_in
) {
    int t  = blockIdx.x;
    int oc = blockIdx.y;
    if (t >= T_in || oc >= C_out) return;

    const float *w_oc = w + (size_t)oc * (size_t)C_in * 3u;
    float sum = 0.0f;
    for (int ic = threadIdx.x; ic < C_in; ic += blockDim.x) {
        const float *x_ic = x + (size_t)ic * (size_t)T_in;
        const float *wk   = w_oc + (size_t)ic * 3u;
        float v0 = (t > 0)        ? x_ic[t - 1] : 0.0f;
        float v1 =                  x_ic[t];
        float v2 = (t + 1 < T_in) ? x_ic[t + 1] : 0.0f;
        sum += wk[0] * v0 + wk[1] * v1 + wk[2] * v2;
    }

    __shared__ float s_sum[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = b ? b[oc] : 0.0f;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) tot += s_sum[k];
        y[(size_t)oc * (size_t)T_in + t] = wh_gelu_f(tot);
    }
}

/* Conv1D (kernel_size=3, padding=1, stride=2) + bias + GELU + add encoder positional embedding:
 *   in:      [C_in, T_in]
 *   w:       [C_out, C_in, 3]
 *   b:       [C_out]
 *   pos_emb: [n_audio_ctx, C_out]
 *   out:     [T_out, C_out]  (transposed directly into Transformer [T, D] layout!)
 * Grid: (T_out, C_out), blockDim: 128. */
__global__ void k_wh_conv2_gelu_pos(
    const float * __restrict__ x,
    const float * __restrict__ w,
    const float * __restrict__ b,
    const float * __restrict__ pos_emb,
    float       * __restrict__ y,
    int C_in, int C_out, int T_in, int T_out
) {
    int to = blockIdx.x;
    int oc = blockIdx.y;
    if (to >= T_out || oc >= C_out) return;

    int ti = to * 2;
    const float *w_oc = w + (size_t)oc * (size_t)C_in * 3u;
    float sum = 0.0f;
    for (int ic = threadIdx.x; ic < C_in; ic += blockDim.x) {
        const float *x_ic = x + (size_t)ic * (size_t)T_in;
        const float *wk   = w_oc + (size_t)ic * 3u;
        float v0 = (ti > 0)        ? x_ic[ti - 1] : 0.0f;
        float v1 = (ti < T_in)     ? x_ic[ti]     : 0.0f;
        float v2 = (ti + 1 < T_in) ? x_ic[ti + 1] : 0.0f;
        sum += wk[0] * v0 + wk[1] * v1 + wk[2] * v2;
    }

    __shared__ float s_sum[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = b ? b[oc] : 0.0f;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) tot += s_sum[k];
        float val = wh_gelu_f(tot);
        if (pos_emb) val += pos_emb[(size_t)to * (size_t)C_out + oc];
        y[(size_t)to * (size_t)C_out + oc] = val;
    }
}

/* Standard LayerNorm on [T, D] FP32 -> FP32. Grid: T, blockDim: 256. */
__global__ void k_wh_layernorm(
    float       * __restrict__ y,
    const float * __restrict__ x,
    const float * __restrict__ w,
    const float * __restrict__ b,
    int D, float eps
) {
    int t = blockIdx.x;
    const float *xt = x + (size_t)t * (size_t)D;
    float       *yt = y + (size_t)t * (size_t)D;

    double sum = 0.0;
    double sq  = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        double v = (double)xt[i];
        sum += v;
        sq  += v * v;
    }

    __shared__ double s_sum[8];
    __shared__ double s_sq[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        sq  += __shfl_xor_sync(0xFFFFFFFFu, sq,  off);
    }
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot_s = 0.0, tot_q = 0.0;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) { tot_s += s_sum[k]; tot_q += s_sq[k]; }
        double mean = tot_s / (double)D;
        double var  = tot_q / (double)D - mean * mean;
        if (var < 0.0) var = 0.0;
        s_sum[0] = mean;
        s_sq[0]  = 1.0 / sqrt(var + (double)eps);
    }
    __syncthreads();

    float mean    = (float)s_sum[0];
    float inv_std = (float)s_sq[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float nrm = (xt[i] - mean) * inv_std;
        float out = w ? (nrm * w[i]) : nrm;
        if (b) out += b[i];
        yt[i] = out;
    }
}

/* Add bias[N] to Y[T, N] in-place */
__global__ void k_wh_add_bias(float * __restrict__ y, const float * __restrict__ bias, int T, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * (size_t)N;
    if (idx < tot) {
        y[idx] += bias[idx % (size_t)N];
    }
}

/* Elementwise GELU on [n] */
__global__ void k_wh_gelu(float * __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = wh_gelu_f(x[i]);
}

/* On-the-fly Q8_0 -> FP16 dequantization (8 Q8_0 blocks / 256 threads per CTA) */
__global__ void k_wh_dequant_q8_to_f16(
    const uint8_t * __restrict__ src, __half * __restrict__ dst, uint32_t n_blocks
) {
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t blk  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (blk >= n_blocks) return;
    const uint8_t *bp = src + (size_t)blk * 34u;
    uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    float d = __half2float(__ushort_as_half(d_bits));
    int8_t q = (int8_t)bp[2 + lane];
    dst[(size_t)blk * 32u + lane] = __float2half_rn(d * (float)q);
}

/* On-the-fly Q8_0 -> FP32 dequantization (8 Q8_0 blocks / 256 threads per CTA) */
__global__ void k_wh_dequant_q8_to_f32(
    const uint8_t * __restrict__ src, float * __restrict__ dst, uint32_t n_blocks
) {
    uint32_t wid  = threadIdx.x >> 5;
    uint32_t lane = threadIdx.x & 31u;
    uint32_t blk  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (blk >= n_blocks) return;
    const uint8_t *bp = src + (size_t)blk * 34u;
    uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    float d = __half2float(__ushort_as_half(d_bits));
    int8_t q = (int8_t)bp[2 + lane];
    dst[(size_t)blk * 32u + lane] = d * (float)q;
}

__global__ void k_wh_f16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_wh_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

/* Fast warp-per-row Q8_0 GEMV for T=1 decoder steps & vocab projection:
 *   W_q8: [N, K/32 * 34]
 *   X:    [K]
 *   Y:    [N] (+ bias[N] if bias != NULL, + Y[N] if add_residual) */
__global__ void k_wh_q8_gemv(
    const uint8_t * __restrict__ W_q8,
    const float   * __restrict__ X,
    const float   * __restrict__ bias,
    float         * __restrict__ Y,
    int N, int K, int add_residual
) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane        = threadIdx.x & 31;
    int row         = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (row >= N) return;

    int n_blk = K >> 5;
    const uint8_t *w_row = W_q8 + (size_t)row * (size_t)n_blk * 34u;
    float acc = 0.0f;
    for (int b = 0; b < n_blk; b++) {
        const uint8_t *bp = w_row + (size_t)b * 34u;
        uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(__ushort_as_half(d_bits));
        float w = d * (float)((int8_t)bp[2 + lane]);
        acc += w * X[(b << 5) + lane];
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (add_residual) Y[row] += acc;
        else              Y[row]  = acc;
    }
}

/* Bidirectional Multi-Head Attention (FlashAttention online softmax, FP32) for Encoder:
 *   q, k, v: [T, n_head * d_head]
 *   out:     [T, n_head * d_head]
 * Grid: (T, n_head), blockDim: d_head (must be <= 128 and power of 2 or multiple of 16). */
__global__ void k_wh_enc_mha(
    const float * __restrict__ q_buf,
    const float * __restrict__ k_buf,
    const float * __restrict__ v_buf,
    float       * __restrict__ out_buf,
    int T, int n_head, int d_head
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (t >= T || h >= n_head || d >= d_head) return;

    int D = n_head * d_head;
    float scale = rsqrtf((float)d_head);
    float q_val = q_buf[(size_t)t * D + h * d_head + d];

    float acc   = 0.0f;
    float m_cur = -1.0e30f;
    float l_cur = 0.0f;

    __shared__ float s_red[4];
    __shared__ float s_ctrl[2];
    int lane = d & 31, wid = d >> 5;
    int nw   = (d_head + 31) >> 5;

    for (int j = 0; j < T; j++) {
        float k_val = k_buf[(size_t)j * D + h * d_head + d];
        float dot   = q_val * k_val;
        /* Reduce within warp (handles d_head < 32 safely via active mask) */
        unsigned mask = __activemask();
        for (int off = 16; off > 0; off >>= 1) {
            if (off < d_head) dot += __shfl_xor_sync(mask, dot, off);
        }
        if (lane == 0) s_red[wid] = dot;
        __syncthreads();
        if (d == 0) {
            float sc = 0.0f;
            for (int w = 0; w < nw; w++) sc += s_red[w];
            sc *= scale;
            float m_new = fmaxf(m_cur, sc);
            float alpha = expf(m_cur - m_new);
            float p     = expf(sc - m_new);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
            s_ctrl[0] = alpha;
            s_ctrl[1] = p;
        }
        __syncthreads();
        float v_val = v_buf[(size_t)j * D + h * d_head + d];
        acc = acc * s_ctrl[0] + s_ctrl[1] * v_val;
    }
    if (d == 0) s_ctrl[0] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    __syncthreads();
    out_buf[(size_t)t * D + h * d_head + d] = acc * s_ctrl[0];
}

/* Single-step Multi-Head Attention (used for both Decoder Causal Self-Attn & Cross-Attn):
 *   q_vec:   [n_head * d_head]
 *   k_cache: [kv_len, n_head * d_head]
 *   v_cache: [kv_len, n_head * d_head]
 *   out_vec: [n_head * d_head]
 * Grid: (n_head), blockDim: d_head. */
__global__ void k_wh_dec_mha_step(
    const float * __restrict__ q_vec,
    const float * __restrict__ k_cache,
    const float * __restrict__ v_cache,
    float       * __restrict__ out_vec,
    int kv_len, int n_head, int d_head
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_head || d >= d_head) return;

    int D = n_head * d_head;
    float scale = rsqrtf((float)d_head);
    float q_val = q_vec[h * d_head + d];

    float acc   = 0.0f;
    float m_cur = -1.0e30f;
    float l_cur = 0.0f;

    __shared__ float s_red[4];
    __shared__ float s_ctrl[2];
    int lane = d & 31, wid = d >> 5;
    int nw   = (d_head + 31) >> 5;

    for (int j = 0; j < kv_len; j++) {
        float k_val = k_cache[(size_t)j * D + h * d_head + d];
        float dot   = q_val * k_val;
        unsigned mask = __activemask();
        for (int off = 16; off > 0; off >>= 1) {
            if (off < d_head) dot += __shfl_xor_sync(mask, dot, off);
        }
        if (lane == 0) s_red[wid] = dot;
        __syncthreads();
        if (d == 0) {
            float sc = 0.0f;
            for (int w = 0; w < nw; w++) sc += s_red[w];
            sc *= scale;
            float m_new = fmaxf(m_cur, sc);
            float alpha = expf(m_cur - m_new);
            float p     = expf(sc - m_new);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
            s_ctrl[0] = alpha;
            s_ctrl[1] = p;
        }
        __syncthreads();
        float v_val = v_cache[(size_t)j * D + h * d_head + d];
        acc = acc * s_ctrl[0] + s_ctrl[1] * v_val;
    }
    if (d == 0) s_ctrl[0] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    __syncthreads();
    out_vec[h * d_head + d] = acc * s_ctrl[0];
}

/* Decoder token embedding gather (Q8_0 or FP16) + positional embedding add */
__global__ void k_wh_dec_tok_pos_embed(
    const void  * __restrict__ tok_emb_ptr,
    int                        tok_is_q8,
    const float * __restrict__ pos_emb,
    float       * __restrict__ out_x,
    int32_t tok_id, int32_t pos, int D, int n_vocab
) {
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= D) return;
    if (tok_id < 0 || tok_id >= n_vocab) tok_id = 0;

    float tv = 0.0f;
    if (tok_is_q8) {
        int blocks_per_row = D >> 5;
        const uint8_t *row_ptr = (const uint8_t *)tok_emb_ptr + (size_t)tok_id * (size_t)blocks_per_row * 34u;
        int blk  = d >> 5;
        int lane = d & 31;
        const uint8_t *bp = row_ptr + (size_t)blk * 34u;
        uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float scale = __half2float(__ushort_as_half(d_bits));
        tv = scale * (float)((int8_t)bp[2 + lane]);
    } else {
        const __half *row_ptr = (const __half *)tok_emb_ptr + (size_t)tok_id * (size_t)D;
        tv = __half2float(row_ptr[d]);
    }
    float pv = pos_emb ? pos_emb[(size_t)pos * (size_t)D + d] : 0.0f;
    out_x[d] = tv + pv;
}

/* ============================================================================
 * 4. Linear Dispatch Helper (Q8_0 GEMV for T=1, cuBLAS FP16 Tensor Core GEMM for T>1)
 * ============================================================================ */

static int wh_linear(
    WhCtx *ctx, const WhWeight *w, const float *d_bias,
    const float *d_x, float *d_y, int T, int add_residual
) {
    int N = (int)w->rows;
    int K = (int)w->cols;

    if (w->is_q8 && T == 1 && (K & 31) == 0) {
        int threads = 128; /* 4 warps = 4 rows/block */
        int grid = (N + 3) / 4;
        k_wh_q8_gemv<<<grid, threads, 0, ctx->stream>>>(
            (const uint8_t *)w->d_ptr, d_x, d_bias, d_y, N, K, add_residual
        );
        return 0;
    }

    size_t nelem = (size_t)N * (size_t)K;
    if (ctx->d_deq_w_f32 && nelem <= ctx->cap_deq_w) {
        if (w->is_q8) {
            uint32_t n_blocks = (uint32_t)(nelem / 32u);
            uint32_t grid_dq  = (n_blocks + 7u) / 8u;
            k_wh_dequant_q8_to_f32<<<grid_dq, 256, 0, ctx->stream>>>(
                (const uint8_t *)w->d_ptr, ctx->d_deq_w_f32, n_blocks
            );
        } else {
            int f_blks = (int)((nelem + 255u) / 256u);
            k_wh_f16_to_f32<<<f_blks, 256, 0, ctx->stream>>>(
                (const __half *)w->d_ptr, ctx->d_deq_w_f32, nelem
            );
        }
        float alpha = 1.0f;
        float beta  = add_residual ? 1.0f : 0.0f;
        cublasStatus_t st = cublasGemmEx(
            ctx->cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, K,
            &alpha,
            ctx->d_deq_w_f32, CUDA_R_32F, K,
            d_x, CUDA_R_32F, K,
            &beta,
            d_y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_PEDANTIC,
            CUBLAS_GEMM_DEFAULT
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -1;
    } else {
        const __half *d_w_f16 = NULL;
        if (w->is_q8) {
            uint32_t n_blocks = (uint32_t)(nelem / 32u);
            uint32_t grid_dq  = (n_blocks + 7u) / 8u;
            k_wh_dequant_q8_to_f16<<<grid_dq, 256, 0, ctx->stream>>>(
                (const uint8_t *)w->d_ptr, ctx->d_deq_w, n_blocks
            );
            d_w_f16 = ctx->d_deq_w;
        } else {
            d_w_f16 = (const __half *)w->d_ptr;
        }

        size_t x_elems = (size_t)T * (size_t)K;
        int x_blks = (int)((x_elems + 255u) / 256u);
        k_wh_f32_to_f16<<<x_blks, 256, 0, ctx->stream>>>(d_x, ctx->d_x_h, x_elems);

        float alpha = 1.0f;
        float beta  = add_residual ? 1.0f : 0.0f;
        cublasStatus_t st = cublasGemmEx(
            ctx->cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, K,
            &alpha,
            d_w_f16, CUDA_R_16F, K,
            ctx->d_x_h, CUDA_R_16F, K,
            &beta,
            d_y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -1;
    }

    if (d_bias) {
        size_t tot = (size_t)T * (size_t)N;
        int blks = (int)((tot + 255u) / 256u);
        k_wh_add_bias<<<blks, 256, 0, ctx->stream>>>(d_y, d_bias, T, N);
    }
    return 0;
}

/* ============================================================================
 * 5. GGML & GGUF Directory Parsers (Zero-Copy over POSIX mmap)
 * ============================================================================ */

static int wh_parse_ggml(WhCtx *ctx, WhTensorDesc **out_ts, size_t *out_n) {
    WhMmapCur cur = { (const uint8_t *)ctx->mmap_base, ctx->mmap_size, 0 };
    uint32_t magic = 0;
    if (cur_u32(&cur, &magic) != 0 || magic != WH_GGML_MAGIC) return -1;

    int32_t hp[11];
    for (int i = 0; i < 11; i++) {
        if (cur_i32(&cur, &hp[i]) != 0) return -2;
    }
    ctx->n_vocab      = hp[0];
    ctx->n_audio_ctx  = hp[1];
    ctx->d_model      = hp[2];
    ctx->n_head       = hp[3];
    ctx->n_enc_layers = hp[4];
    ctx->n_text_ctx   = hp[5];
    /* hp[6]=n_text_state, hp[7]=n_text_head */
    ctx->n_dec_layers = hp[8];
    ctx->n_mels       = hp[9];
    /* hp[10]=ftype */
    ctx->d_head       = (ctx->n_head > 0) ? (ctx->d_model / ctx->n_head) : 64;

    /* Skip embedded mel filters */
    int32_t mel_n = 0, mel_fft = 0;
    if (cur_i32(&cur, &mel_n) != 0 || cur_i32(&cur, &mel_fft) != 0) return -3;
    if (mel_n < 0 || mel_fft < 0) return -3;
    if (cur_skip(&cur, (size_t)mel_n * (size_t)mel_fft * sizeof(float)) != 0) return -4;

    /* Skip embedded token table */
    int32_t n_tok = 0;
    if (cur_i32(&cur, &n_tok) != 0 || n_tok < 0) return -5;
    for (int32_t i = 0; i < n_tok; i++) {
        int32_t tlen = 0;
        if (cur_i32(&cur, &tlen) != 0 || tlen < 0) return -6;
        if (cur_skip(&cur, (size_t)tlen) != 0) return -6;
    }

    size_t cap = 512, cnt = 0;
    WhTensorDesc *ts = (WhTensorDesc *)calloc(cap, sizeof(WhTensorDesc));
    if (!ts) return -7;

    while (cur.pos < cur.size) {
        int32_t n_dims = 0, name_len = 0, ftype = 0;
        if (cur_i32(&cur, &n_dims) != 0 || cur_i32(&cur, &name_len) != 0 || cur_i32(&cur, &ftype) != 0) {
            free(ts); return -8;
        }
        if (n_dims <= 0 || n_dims > 4 || name_len <= 0 || name_len >= 128) {
            free(ts); return -9;
        }
        if (cnt >= cap) {
            cap *= 2;
            WhTensorDesc *nt = (WhTensorDesc *)realloc(ts, cap * sizeof(WhTensorDesc));
            if (!nt) { free(ts); return -10; }
            ts = nt;
        }
        WhTensorDesc *td = &ts[cnt];
        memset(td, 0, sizeof(*td));
        td->n_dims = (uint32_t)n_dims;
        td->type   = (uint32_t)ftype;
        uint64_t nelem = 1;
        for (int d = 0; d < n_dims; d++) {
            int32_t dim = 0;
            if (cur_i32(&cur, &dim) != 0 || dim <= 0) { free(ts); return -11; }
            td->ne[d] = (uint64_t)dim;
            nelem *= (uint64_t)dim;
        }
        if (cur_read(&cur, td->name, (size_t)name_len) != 0) { free(ts); return -12; }
        td->name[name_len] = '\0';

        size_t nb = wh_calc_nbytes(td->type, nelem);
        if (nb == 0 || cur.pos + nb > cur.size) { free(ts); return -13; }
        td->data   = cur.base + cur.pos;
        td->nbytes = nb;
        cur.pos += nb;
        cnt++;
    }

    *out_ts = ts;
    *out_n  = cnt;
    return 0;
}

static int wh_parse_gguf(WhCtx *ctx, WhTensorDesc **out_ts, size_t *out_n) {
    WhMmapCur cur = { (const uint8_t *)ctx->mmap_base, ctx->mmap_size, 0 };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (cur_u32(&cur, &magic) != 0 || magic != WH_GGUF_MAGIC ||
        cur_u32(&cur, &version) != 0 || version < 2 || version > 3 ||
        cur_u64(&cur, &n_tensors) != 0 || cur_u64(&cur, &n_kv) != 0) {
        return -1;
    }

    uint32_t alignment = 32;
    char key[256];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0;
        if (cur_gguf_str(&cur, key, sizeof(key)) != 0 || cur_u32(&cur, &vt) != 0) return -2;
        int64_t iv = 0;
        if (strcmp(key, "general.alignment") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            if (iv > 0) alignment = (uint32_t)iv;
        } else if (strcmp(key, "whisper.encoder.block_count") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_enc_layers = (int)iv;
        } else if (strcmp(key, "whisper.decoder.block_count") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_dec_layers = (int)iv;
        } else if (strcmp(key, "whisper.embedding_length") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ctx->d_model = (int)iv;
        } else if (strcmp(key, "whisper.attention.head_count") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_head = (int)iv;
        } else if (strcmp(key, "whisper.n_mels") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_mels = (int)iv;
        } else if (strcmp(key, "whisper.n_audio_ctx") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_audio_ctx = (int)iv;
        } else if (strcmp(key, "whisper.n_text_ctx") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_text_ctx = (int)iv;
        } else if (strcmp(key, "whisper.vocab_size") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ctx->n_vocab = (int)iv;
        } else {
            if (cur_gguf_skip_val(&cur, vt) != 0) return -4;
        }
    }
    ctx->d_head = (ctx->n_head > 0) ? (ctx->d_model / ctx->n_head) : 64;

    WhTensorDesc *ts = (WhTensorDesc *)calloc((size_t)n_tensors, sizeof(WhTensorDesc));
    if (!ts) return -5;
    uint64_t *offs = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    if (!offs) { free(ts); return -5; }

    for (uint64_t i = 0; i < n_tensors; i++) {
        WhTensorDesc *td = &ts[i];
        if (cur_gguf_str(&cur, td->name, sizeof(td->name)) != 0 ||
            cur_u32(&cur, &td->n_dims) != 0 || td->n_dims > 4) {
            free(offs); free(ts); return -6;
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < td->n_dims; d++) {
            if (cur_u64(&cur, &td->ne[d]) != 0) { free(offs); free(ts); return -6; }
            nelem *= td->ne[d];
        }
        if (cur_u32(&cur, &td->type) != 0 || cur_u64(&cur, &offs[i]) != 0) {
            free(offs); free(ts); return -6;
        }
        td->nbytes = wh_calc_nbytes(td->type, nelem);
    }

    size_t data_base = ((cur.pos + (size_t)alignment - 1u) / (size_t)alignment) * (size_t)alignment;
    for (uint64_t i = 0; i < n_tensors; i++) {
        size_t off = data_base + (size_t)offs[i];
        if (off + ts[i].nbytes > cur.size) {
            free(offs); free(ts); return -7;
        }
        ts[i].data = cur.base + off;
    }

    free(offs);
    *out_ts = ts;
    *out_n  = (size_t)n_tensors;
    return 0;
}

/* ============================================================================
 * 6. Lifecycle API: awzeal_whisper_unload / awzeal_whisper_load
 * ============================================================================ */

static void wh_free_weight(WhWeight *w) {
    if (w && w->d_ptr) {
        cudaFree(w->d_ptr);
        w->d_ptr = NULL;
    }
}

static void wh_ctx_free(WhCtx *c) {
    if (!c) return;
    if (c->stream) cudaStreamSynchronize(c->stream);

    if (c->d_conv1_w)       cudaFree(c->d_conv1_w);
    if (c->d_conv1_b)       cudaFree(c->d_conv1_b);
    if (c->d_conv2_w)       cudaFree(c->d_conv2_w);
    if (c->d_conv2_b)       cudaFree(c->d_conv2_b);
    if (c->d_enc_pos_emb)   cudaFree(c->d_enc_pos_emb);
    if (c->d_enc_ln_post_w) cudaFree(c->d_enc_ln_post_w);
    if (c->d_enc_ln_post_b) cudaFree(c->d_enc_ln_post_b);

    if (c->enc_layers) {
        for (int l = 0; l < c->n_enc_layers; l++) {
            WhEncLayer *L = &c->enc_layers[l];
            if (L->d_attn_ln_w) cudaFree(L->d_attn_ln_w);
            if (L->d_attn_ln_b) cudaFree(L->d_attn_ln_b);
            wh_free_weight(&L->q_w);
            if (L->d_q_b)       cudaFree(L->d_q_b);
            wh_free_weight(&L->k_w);
            wh_free_weight(&L->v_w);
            if (L->d_v_b)       cudaFree(L->d_v_b);
            wh_free_weight(&L->o_w);
            if (L->d_o_b)       cudaFree(L->d_o_b);
            if (L->d_mlp_ln_w)  cudaFree(L->d_mlp_ln_w);
            if (L->d_mlp_ln_b)  cudaFree(L->d_mlp_ln_b);
            wh_free_weight(&L->fc1_w);
            if (L->d_fc1_b)     cudaFree(L->d_fc1_b);
            wh_free_weight(&L->fc2_w);
            if (L->d_fc2_b)     cudaFree(L->d_fc2_b);
        }
        free(c->enc_layers);
    }

    wh_free_weight(&c->tok_emb_w);
    if (!c->proj_tied) wh_free_weight(&c->proj_w);
    if (c->d_dec_pos_emb) cudaFree(c->d_dec_pos_emb);
    if (c->d_dec_ln_w)    cudaFree(c->d_dec_ln_w);
    if (c->d_dec_ln_b)    cudaFree(c->d_dec_ln_b);

    if (c->dec_layers) {
        for (int l = 0; l < c->n_dec_layers; l++) {
            WhDecLayer *L = &c->dec_layers[l];
            if (L->d_attn_ln_w)   cudaFree(L->d_attn_ln_w);
            if (L->d_attn_ln_b)   cudaFree(L->d_attn_ln_b);
            wh_free_weight(&L->self_q_w);
            if (L->d_self_q_b)    cudaFree(L->d_self_q_b);
            wh_free_weight(&L->self_k_w);
            wh_free_weight(&L->self_v_w);
            if (L->d_self_v_b)    cudaFree(L->d_self_v_b);
            wh_free_weight(&L->self_o_w);
            if (L->d_self_o_b)    cudaFree(L->d_self_o_b);

            if (L->d_cross_ln_w)  cudaFree(L->d_cross_ln_w);
            if (L->d_cross_ln_b)  cudaFree(L->d_cross_ln_b);
            wh_free_weight(&L->cross_q_w);
            if (L->d_cross_q_b)   cudaFree(L->d_cross_q_b);
            wh_free_weight(&L->cross_k_w);
            wh_free_weight(&L->cross_v_w);
            if (L->d_cross_v_b)   cudaFree(L->d_cross_v_b);
            wh_free_weight(&L->cross_o_w);
            if (L->d_cross_o_b)   cudaFree(L->d_cross_o_b);

            if (L->d_mlp_ln_w)    cudaFree(L->d_mlp_ln_w);
            if (L->d_mlp_ln_b)    cudaFree(L->d_mlp_ln_b);
            wh_free_weight(&L->fc1_w);
            if (L->d_fc1_b)       cudaFree(L->d_fc1_b);
            wh_free_weight(&L->fc2_w);
            if (L->d_fc2_b)       cudaFree(L->d_fc2_b);
        }
        free(c->dec_layers);
    }

    if (c->d_mel)           cudaFree(c->d_mel);
    if (c->d_conv1_out)     cudaFree(c->d_conv1_out);
    if (c->d_enc_x)         cudaFree(c->d_enc_x);
    if (c->d_enc_xn)        cudaFree(c->d_enc_xn);
    if (c->d_enc_q)         cudaFree(c->d_enc_q);
    if (c->d_enc_k)         cudaFree(c->d_enc_k);
    if (c->d_enc_v)         cudaFree(c->d_enc_v);
    if (c->d_enc_attn)      cudaFree(c->d_enc_attn);
    if (c->d_enc_ff)        cudaFree(c->d_enc_ff);
    if (c->d_x_h)           cudaFree(c->d_x_h);
    if (c->d_deq_w)         cudaFree(c->d_deq_w);
    if (c->d_deq_w_f32)     cudaFree(c->d_deq_w_f32);
    if (c->d_cross_k_cache) cudaFree(c->d_cross_k_cache);
    if (c->d_cross_v_cache) cudaFree(c->d_cross_v_cache);
    if (c->d_self_k_cache)  cudaFree(c->d_self_k_cache);
    if (c->d_self_v_cache)  cudaFree(c->d_self_v_cache);
    if (c->d_dec_x)         cudaFree(c->d_dec_x);
    if (c->d_dec_xn)        cudaFree(c->d_dec_xn);
    if (c->d_dec_q)         cudaFree(c->d_dec_q);
    if (c->d_dec_attn)      cudaFree(c->d_dec_attn);
    if (c->d_dec_ff)        cudaFree(c->d_dec_ff);
    if (c->d_logits)        cudaFree(c->d_logits);

    if (c->cublas) cublasDestroy(c->cublas);
    if (c->stream) cudaStreamDestroy(c->stream);

    if (c->mmap_base && c->mmap_base != MAP_FAILED) {
        munmap(c->mmap_base, c->mmap_size);
    }
    if (c->fd >= 0) close(c->fd);

    free(c);
}

extern "C" void awzeal_whisper_unload(void) {
    pthread_mutex_lock(&g_wh_mu);
    if (g_wh) {
        wh_ctx_free(g_wh);
        g_wh = NULL;
    }
    pthread_mutex_unlock(&g_wh_mu);
}

static int wh_alloc_gpu(void **ptr, size_t bytes, size_t *vram_acc) {
    if (cudaMalloc(ptr, bytes) != cudaSuccess) return -1;
    *vram_acc += bytes;
    return 0;
}

static WhCtx *wh_ctx_create_internal(const char *model_path, int q8_resident, int encoder_only, int *out_err) {
    if (!model_path || !*model_path) { if (out_err) *out_err = -1; return NULL; }

    int fd = open(model_path, O_RDONLY);
    if (fd < 0) { if (out_err) *out_err = -2; return NULL; }

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) {
        close(fd);
        if (out_err) *out_err = -3;
        return NULL;
    }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        if (out_err) *out_err = -4;
        return NULL;
    }

    WhCtx *ctx = (WhCtx *)calloc(1, sizeof(WhCtx));
    if (!ctx) { munmap(mapped, (size_t)st.st_size); close(fd); if (out_err) *out_err = -5; return NULL; }
    ctx->fd          = fd;
    ctx->mmap_base   = mapped;
    ctx->mmap_size   = (size_t)st.st_size;
    ctx->q8_resident = q8_resident ? 1 : 0;

    /* Whisper-large-v3-turbo defaults (overridden by file header) */
    ctx->n_mels       = 128;
    ctx->n_audio_ctx  = 1500;
    ctx->d_model      = 1280;
    ctx->n_head       = 20;
    ctx->d_head       = 64;
    ctx->n_enc_layers = 32;
    ctx->n_dec_layers = 4;
    ctx->n_text_ctx   = 448;
    ctx->n_vocab      = 51866;
    ctx->n_ff         = 5120;
    ctx->eps          = 1e-5f;

    uint32_t magic = 0;
    memcpy(&magic, mapped, 4);
    WhTensorDesc *ts = NULL;
    size_t n_tensors = 0;
    int prc = -1;
    if (magic == WH_GGML_MAGIC) {
        prc = wh_parse_ggml(ctx, &ts, &n_tensors);
    } else if (magic == WH_GGUF_MAGIC) {
        prc = wh_parse_gguf(ctx, &ts, &n_tensors);
    } else {
        wh_ctx_free(ctx);
        if (out_err) *out_err = -6;
        return NULL;
    }
    if (prc != 0 || !ts || n_tensors == 0) {
        if (ts) free(ts);
        wh_ctx_free(ctx);
        if (out_err) *out_err = -7;
        return NULL;
    }

    if (encoder_only || ctx->n_dec_layers <= 0) {
        ctx->encoder_only = 1;
        ctx->n_dec_layers = 0;
    }

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        free(ts); wh_ctx_free(ctx); if (out_err) *out_err = -8; return NULL;
    }
    cublasSetStream(ctx->cublas, ctx->stream);

    /* Encoder frontend */
    if (wh_upload_f32(wh_find(ts, n_tensors, "encoder.conv1.weight"), &ctx->d_conv1_w, &ctx->vram_bytes) ||
        wh_upload_f32(wh_find(ts, n_tensors, "encoder.conv1.bias"),   &ctx->d_conv1_b, &ctx->vram_bytes) ||
        wh_upload_f32(wh_find(ts, n_tensors, "encoder.conv2.weight"), &ctx->d_conv2_w, &ctx->vram_bytes) ||
        wh_upload_f32(wh_find(ts, n_tensors, "encoder.conv2.bias"),   &ctx->d_conv2_b, &ctx->vram_bytes) ||
        wh_upload_f32(wh_find(ts, n_tensors, "encoder.positional_embedding"), &ctx->d_enc_pos_emb, &ctx->vram_bytes) ||
        wh_upload_f32(wh_find(ts, n_tensors, "encoder.ln_post.weight"), &ctx->d_enc_ln_post_w, &ctx->vram_bytes) ||
        wh_upload_f32(wh_find(ts, n_tensors, "encoder.ln_post.bias"),   &ctx->d_enc_ln_post_b, &ctx->vram_bytes)) {
        free(ts); wh_ctx_free(ctx); if (out_err) *out_err = -9; return NULL;
    }

    /* Infer n_ff from encoder.blocks.0.mlp.0.weight */
    const WhTensorDesc *t_fc1 = wh_find(ts, n_tensors, "encoder.blocks.0.mlp.0.weight");
    if (t_fc1 && t_fc1->n_dims >= 2) {
        ctx->n_ff = (int)t_fc1->ne[1];
    } else {
        ctx->n_ff = ctx->d_model * 4;
    }

    /* Encoder layers */
    ctx->enc_layers = (WhEncLayer *)calloc((size_t)ctx->n_enc_layers, sizeof(WhEncLayer));
    if (!ctx->enc_layers) { free(ts); wh_ctx_free(ctx); if (out_err) *out_err = -10; return NULL; }

    char nm[128];
    for (int l = 0; l < ctx->n_enc_layers; l++) {
        WhEncLayer *L = &ctx->enc_layers[l];
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn_ln.weight", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_attn_ln_w, &ctx->vram_bytes)) goto fail_load;
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn_ln.bias", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_attn_ln_b, &ctx->vram_bytes)) goto fail_load;

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.query.weight", l);
        if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->q_w, &ctx->vram_bytes)) goto fail_load;
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.query.bias", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_q_b, &ctx->vram_bytes)) goto fail_load;

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.key.weight", l);
        if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->k_w, &ctx->vram_bytes)) goto fail_load;

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.value.weight", l);
        if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->v_w, &ctx->vram_bytes)) goto fail_load;
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.value.bias", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_v_b, &ctx->vram_bytes)) goto fail_load;

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.out.weight", l);
        if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->o_w, &ctx->vram_bytes)) goto fail_load;
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.attn.out.bias", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_o_b, &ctx->vram_bytes)) goto fail_load;

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp_ln.weight", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_mlp_ln_w, &ctx->vram_bytes)) goto fail_load;
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp_ln.bias", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_mlp_ln_b, &ctx->vram_bytes)) goto fail_load;

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.0.weight", l);
        if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->fc1_w, &ctx->vram_bytes)) goto fail_load;
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.0.bias", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_fc1_b, &ctx->vram_bytes)) goto fail_load;

        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.2.weight", l);
        if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->fc2_w, &ctx->vram_bytes)) goto fail_load;
        snprintf(nm, sizeof(nm), "encoder.blocks.%d.mlp.2.bias", l);
        if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_fc2_b, &ctx->vram_bytes)) goto fail_load;
    }

    if (!ctx->encoder_only && ctx->n_dec_layers > 0) {
        /* Decoder embeddings, final norm & optional untied projection */
        if (wh_upload_weight(wh_find(ts, n_tensors, "decoder.token_embedding.weight"),
                             ctx->q8_resident, &ctx->tok_emb_w, &ctx->vram_bytes) ||
            wh_upload_f32(wh_find(ts, n_tensors, "decoder.positional_embedding"), &ctx->d_dec_pos_emb, &ctx->vram_bytes) ||
            wh_upload_f32(wh_find(ts, n_tensors, "decoder.ln.weight"), &ctx->d_dec_ln_w, &ctx->vram_bytes) ||
            wh_upload_f32(wh_find(ts, n_tensors, "decoder.ln.bias"),   &ctx->d_dec_ln_b, &ctx->vram_bytes)) {
            goto fail_load;
        }
        ctx->n_vocab = (int)ctx->tok_emb_w.rows;
        {
            const WhTensorDesc *t_proj = wh_find2(ts, n_tensors, "decoder.proj.weight", "decoder.proj_out.weight");
            if (t_proj) {
                ctx->proj_tied = 0;
                if (wh_upload_weight(t_proj, ctx->q8_resident, &ctx->proj_w, &ctx->vram_bytes)) goto fail_load;
            } else {
                ctx->proj_tied = 1;
                ctx->proj_w    = ctx->tok_emb_w;
            }
        }

        /* Decoder layers */
        ctx->dec_layers = (WhDecLayer *)calloc((size_t)ctx->n_dec_layers, sizeof(WhDecLayer));
        if (!ctx->dec_layers) goto fail_load;

        for (int l = 0; l < ctx->n_dec_layers; l++) {
            WhDecLayer *L = &ctx->dec_layers[l];
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn_ln.weight", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_attn_ln_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn_ln.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_attn_ln_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.query.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->self_q_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.query.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_self_q_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.key.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->self_k_w, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.value.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->self_v_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.value.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_self_v_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.out.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->self_o_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.attn.out.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_self_o_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn_ln.weight", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_cross_ln_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn_ln.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_cross_ln_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.query.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->cross_q_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.query.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_cross_q_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.key.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->cross_k_w, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.value.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->cross_v_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.value.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_cross_v_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.out.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->cross_o_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.cross_attn.out.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_cross_o_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp_ln.weight", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_mlp_ln_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp_ln.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_mlp_ln_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp.0.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->fc1_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp.0.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_fc1_b, &ctx->vram_bytes)) goto fail_load;

            snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp.2.weight", l);
            if (wh_upload_weight(wh_find(ts, n_tensors, nm), ctx->q8_resident, &L->fc2_w, &ctx->vram_bytes)) goto fail_load;
            snprintf(nm, sizeof(nm), "decoder.blocks.%d.mlp.2.bias", l);
            if (wh_upload_f32(wh_find(ts, n_tensors, nm), &L->d_fc2_b, &ctx->vram_bytes)) goto fail_load;
        }
    }

    /* Allocate encoder (& optional decoder) scratch & KV caches */
    {
        int D = ctx->d_model;
        int F = ctx->n_ff;
        int T_enc = ctx->n_audio_ctx;
        int T_mel = T_enc * 2;
        int T_dec = ctx->n_text_ctx;
        ctx->cap_mel_frames = T_mel;

        size_t max_deq = (size_t)F * (size_t)D;
        ctx->cap_deq_w = max_deq;

        size_t xh_elems = (size_t)T_enc * (size_t)(F > D ? F : D);
        if (wh_alloc_gpu((void **)&ctx->d_mel,       (size_t)ctx->n_mels * T_mel * sizeof(float), &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_conv1_out, (size_t)D * T_mel * sizeof(float),           &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_enc_x,     (size_t)T_enc * D * sizeof(float),           &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_enc_xn,    (size_t)T_enc * D * sizeof(float),           &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_enc_q,     (size_t)T_enc * D * sizeof(float),           &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_enc_k,     (size_t)T_enc * D * sizeof(float),           &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_enc_v,     (size_t)T_enc * D * sizeof(float),           &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_enc_attn,  (size_t)T_enc * D * sizeof(float),           &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_enc_ff,    (size_t)T_enc * F * sizeof(float),           &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_x_h,       xh_elems * sizeof(__half),                   &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_deq_w,     ctx->cap_deq_w * sizeof(__half),             &ctx->vram_bytes) ||
            wh_alloc_gpu((void **)&ctx->d_deq_w_f32, ctx->cap_deq_w * sizeof(float),              &ctx->vram_bytes)) {
            goto fail_load;
        }
        if (!ctx->encoder_only && ctx->n_dec_layers > 0) {
            if (wh_alloc_gpu((void **)&ctx->d_cross_k_cache, (size_t)ctx->n_dec_layers * T_enc * D * sizeof(float), &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_cross_v_cache, (size_t)ctx->n_dec_layers * T_enc * D * sizeof(float), &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_self_k_cache,  (size_t)ctx->n_dec_layers * T_dec * D * sizeof(float), &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_self_v_cache,  (size_t)ctx->n_dec_layers * T_dec * D * sizeof(float), &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_dec_x,         (size_t)D * sizeof(float),                   &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_dec_xn,        (size_t)D * sizeof(float),                   &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_dec_q,         (size_t)D * sizeof(float),                   &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_dec_attn,      (size_t)D * sizeof(float),                   &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_dec_ff,        (size_t)F * sizeof(float),                   &ctx->vram_bytes) ||
                wh_alloc_gpu((void **)&ctx->d_logits,        (size_t)ctx->n_vocab * sizeof(float),        &ctx->vram_bytes)) {
                goto fail_load;
            }
        }
    }

    free(ts);
    ctx->ready = 1;
    if (out_err) *out_err = 0;
    return ctx;

fail_load:
    free(ts);
    wh_ctx_free(ctx);
    if (out_err) *out_err = -11;
    return NULL;
}

extern "C" void *awzeal_whisper_ctx_create(const char *model_path, int q8_resident, int encoder_only) {
    int err = 0;
    return (void *)wh_ctx_create_internal(model_path, q8_resident, encoder_only, &err);
}

extern "C" void awzeal_whisper_ctx_destroy(void *ctx_ptr) {
    wh_ctx_free((WhCtx *)ctx_ptr);
}

extern "C" int awzeal_whisper_load(const char *model_path, int q8_resident) {
    const char *eo = getenv("AWZEAL_WHISPER_ENCODER_ONLY");
    int enc_only = (eo && (!strcmp(eo, "1") || !strcmp(eo, "true") || !strcmp(eo, "TRUE"))) ? 1 : 0;
    int err = 0;
    WhCtx *ctx = wh_ctx_create_internal(model_path, q8_resident, enc_only, &err);
    if (!ctx) return err ? err : -1;
    pthread_mutex_lock(&g_wh_mu);
    if (g_wh) wh_ctx_free(g_wh);
    g_wh = ctx;
    pthread_mutex_unlock(&g_wh_mu);
    return 0;
}

extern "C" int awzeal_whisper_load_encoder(const char *model_path, int q8_resident) {
    int err = 0;
    WhCtx *ctx = wh_ctx_create_internal(model_path, q8_resident, 1, &err);
    if (!ctx) return err ? err : -1;
    pthread_mutex_lock(&g_wh_mu);
    if (g_wh) wh_ctx_free(g_wh);
    g_wh = ctx;
    pthread_mutex_unlock(&g_wh_mu);
    return 0;
}

extern "C" int awzeal_whisper_is_ready(void) {
    pthread_mutex_lock(&g_wh_mu);
    int r = (g_wh && g_wh->ready) ? 1 : 0;
    pthread_mutex_unlock(&g_wh_mu);
    return r;
}

extern "C" size_t awzeal_whisper_vram_bytes(void) {
    pthread_mutex_lock(&g_wh_mu);
    size_t b = (g_wh && g_wh->ready) ? g_wh->vram_bytes : 0;
    pthread_mutex_unlock(&g_wh_mu);
    return b;
}

extern "C" int awzeal_whisper_dims(
    int *out_n_mels, int *out_d_model, int *out_n_enc_layers, int *out_n_dec_layers,
    int *out_n_head, int *out_n_vocab, int *out_n_audio_ctx, int *out_n_text_ctx
) {
    pthread_mutex_lock(&g_wh_mu);
    if (!g_wh || !g_wh->ready) {
        pthread_mutex_unlock(&g_wh_mu);
        return -1;
    }
    if (out_n_mels)       *out_n_mels       = g_wh->n_mels;
    if (out_d_model)      *out_d_model      = g_wh->d_model;
    if (out_n_enc_layers) *out_n_enc_layers = g_wh->n_enc_layers;
    if (out_n_dec_layers) *out_n_dec_layers = g_wh->n_dec_layers;
    if (out_n_head)       *out_n_head       = g_wh->n_head;
    if (out_n_vocab)      *out_n_vocab      = g_wh->n_vocab;
    if (out_n_audio_ctx)  *out_n_audio_ctx  = g_wh->n_audio_ctx;
    if (out_n_text_ctx)   *out_n_text_ctx   = g_wh->n_text_ctx;
    pthread_mutex_unlock(&g_wh_mu);
    return 0;
}

/* ============================================================================
 * 7. Inference API: awzeal_whisper_encode & awzeal_whisper_decode_step
 * ============================================================================ */

static int wh_ctx_encode_unlocked(
    WhCtx       *ctx,
    const float *mel_f32,
    int          n_mels,
    int          n_frames,
    float       *out_enc_f32
) {
    if (!ctx || !ctx->ready) return -1;
    if (!mel_f32 || n_mels != ctx->n_mels || n_frames <= 0 || n_frames > ctx->cap_mel_frames) {
        return -2;
    }

    int D     = ctx->d_model;
    int F     = ctx->n_ff;
    int T_enc = (n_frames + 1) / 2;
    if (T_enc > ctx->n_audio_ctx) T_enc = ctx->n_audio_ctx;
    ctx->cur_enc_frames = T_enc;

    /* Copy mel [n_mels, n_frames] to GPU */
    cudaMemcpyAsync(
        ctx->d_mel, mel_f32,
        (size_t)n_mels * (size_t)n_frames * sizeof(float),
        cudaMemcpyHostToDevice, ctx->stream
    );

    /* 1. Conv1 (k=3, p=1, s=1) + GELU */
    dim3 g_c1(n_frames, D);
    k_wh_conv1_gelu<<<g_c1, 128, 0, ctx->stream>>>(
        ctx->d_mel, ctx->d_conv1_w, ctx->d_conv1_b, ctx->d_conv1_out,
        n_mels, D, n_frames
    );

    /* 2. Conv2 (k=3, p=1, s=2) + GELU + positional embedding -> d_enc_x [T_enc, D] */
    dim3 g_c2(T_enc, D);
    k_wh_conv2_gelu_pos<<<g_c2, 128, 0, ctx->stream>>>(
        ctx->d_conv1_out, ctx->d_conv2_w, ctx->d_conv2_b, ctx->d_enc_pos_emb, ctx->d_enc_x,
        D, D, n_frames, T_enc
    );

    /* 3. Encoder Transformer blocks */
    dim3 g_mha(T_enc, ctx->n_head);
    size_t ff_elems = (size_t)T_enc * (size_t)F;
    int gelu_blks = (int)((ff_elems + 255u) / 256u);

    for (int l = 0; l < ctx->n_enc_layers; l++) {
        WhEncLayer *L = &ctx->enc_layers[l];
        k_wh_layernorm<<<T_enc, 256, 0, ctx->stream>>>(ctx->d_enc_xn, ctx->d_enc_x, L->d_attn_ln_w, L->d_attn_ln_b, D, ctx->eps);
        if (wh_linear(ctx, &L->q_w, L->d_q_b, ctx->d_enc_xn, ctx->d_enc_q, T_enc, 0)) return -3;
        if (wh_linear(ctx, &L->k_w, NULL,     ctx->d_enc_xn, ctx->d_enc_k, T_enc, 0)) return -3;
        if (wh_linear(ctx, &L->v_w, L->d_v_b, ctx->d_enc_xn, ctx->d_enc_v, T_enc, 0)) return -3;

        k_wh_enc_mha<<<g_mha, ctx->d_head, 0, ctx->stream>>>(
            ctx->d_enc_q, ctx->d_enc_k, ctx->d_enc_v, ctx->d_enc_attn,
            T_enc, ctx->n_head, ctx->d_head
        );
        if (wh_linear(ctx, &L->o_w, L->d_o_b, ctx->d_enc_attn, ctx->d_enc_x, T_enc, 1)) return -4;

        k_wh_layernorm<<<T_enc, 256, 0, ctx->stream>>>(ctx->d_enc_xn, ctx->d_enc_x, L->d_mlp_ln_w, L->d_mlp_ln_b, D, ctx->eps);
        if (wh_linear(ctx, &L->fc1_w, L->d_fc1_b, ctx->d_enc_xn, ctx->d_enc_ff, T_enc, 0)) return -5;
        k_wh_gelu<<<gelu_blks, 256, 0, ctx->stream>>>(ctx->d_enc_ff, ff_elems);
        if (wh_linear(ctx, &L->fc2_w, L->d_fc2_b, ctx->d_enc_ff, ctx->d_enc_x, T_enc, 1)) return -6;
    }

    /* 4. Final encoder LayerNorm */
    k_wh_layernorm<<<T_enc, 256, 0, ctx->stream>>>(
        ctx->d_enc_x, ctx->d_enc_x, ctx->d_enc_ln_post_w, ctx->d_enc_ln_post_b, D, ctx->eps
    );

    /* 5. Pre-compute cross-attention K/V cache for decoder layers (skipped in encoder-only mode) */
    if (!ctx->encoder_only && ctx->dec_layers && ctx->n_dec_layers > 0) {
        for (int l = 0; l < ctx->n_dec_layers; l++) {
            WhDecLayer *L = &ctx->dec_layers[l];
            float *k_dst = ctx->d_cross_k_cache + (size_t)l * (size_t)ctx->n_audio_ctx * (size_t)D;
            float *v_dst = ctx->d_cross_v_cache + (size_t)l * (size_t)ctx->n_audio_ctx * (size_t)D;
            if (wh_linear(ctx, &L->cross_k_w, NULL,          ctx->d_enc_x, k_dst, T_enc, 0)) return -7;
            if (wh_linear(ctx, &L->cross_v_w, L->d_cross_v_b, ctx->d_enc_x, v_dst, T_enc, 0)) return -8;
        }
    }

    if (out_enc_f32) {
        cudaMemcpyAsync(
            out_enc_f32, ctx->d_enc_x,
            (size_t)T_enc * (size_t)D * sizeof(float),
            cudaMemcpyDeviceToHost, ctx->stream
        );
    }

    cudaStreamSynchronize(ctx->stream);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -9;
}

extern "C" int awzeal_whisper_ctx_encode(
    void        *ctx_ptr,
    const float *mel_f32,
    int          n_mels,
    int          n_frames,
    float       *out_enc_f32
) {
    return wh_ctx_encode_unlocked((WhCtx *)ctx_ptr, mel_f32, n_mels, n_frames, out_enc_f32);
}

extern "C" int awzeal_whisper_encode(
    const float *mel_f32,
    int          n_mels,
    int          n_frames,
    float       *out_enc_f32
) {
    pthread_mutex_lock(&g_wh_mu);
    int rc = wh_ctx_encode_unlocked(g_wh, mel_f32, n_mels, n_frames, out_enc_f32);
    pthread_mutex_unlock(&g_wh_mu);
    return rc;
}

extern "C" int awzeal_whisper_decode_step(
    int32_t token_id,
    int32_t pos,
    float  *out_logits_f32
) {
    pthread_mutex_lock(&g_wh_mu);
    if (!g_wh || !g_wh->ready || g_wh->encoder_only || !g_wh->dec_layers || g_wh->n_dec_layers <= 0) {
        pthread_mutex_unlock(&g_wh_mu);
        return -1;
    }
    WhCtx *ctx = g_wh;
    if (pos < 0 || pos >= ctx->n_text_ctx || ctx->cur_enc_frames <= 0 || !out_logits_f32) {
        pthread_mutex_unlock(&g_wh_mu);
        return -2;
    }

    int D     = ctx->d_model;
    int F     = ctx->n_ff;
    int T_enc = ctx->cur_enc_frames;
    int kv_self_len = pos + 1;

    /* 1. Token + positional embedding -> d_dec_x [D] */
    int emb_blks = (D + 255) / 256;
    k_wh_dec_tok_pos_embed<<<emb_blks, 256, 0, ctx->stream>>>(
        ctx->tok_emb_w.d_ptr, ctx->tok_emb_w.is_q8,
        ctx->d_dec_pos_emb, ctx->d_dec_x,
        token_id, pos, D, ctx->n_vocab
    );

    int gelu_blks = (F + 255) / 256;

    /* 2. Decoder Transformer blocks (Self-Attn -> Cross-Attn -> MLP) */
    for (int l = 0; l < ctx->n_dec_layers; l++) {
        WhDecLayer *L = &ctx->dec_layers[l];
        float *sk_layer = ctx->d_self_k_cache + (size_t)l * (size_t)ctx->n_text_ctx * (size_t)D;
        float *sv_layer = ctx->d_self_v_cache + (size_t)l * (size_t)ctx->n_text_ctx * (size_t)D;
        float *sk_cur   = sk_layer + (size_t)pos * (size_t)D;
        float *sv_cur   = sv_layer + (size_t)pos * (size_t)D;

        /* 2a. Causal Self-Attention */
        k_wh_layernorm<<<1, 256, 0, ctx->stream>>>(ctx->d_dec_xn, ctx->d_dec_x, L->d_attn_ln_w, L->d_attn_ln_b, D, ctx->eps);
        if (wh_linear(ctx, &L->self_q_w, L->d_self_q_b, ctx->d_dec_xn, ctx->d_dec_q, 1, 0)) { pthread_mutex_unlock(&g_wh_mu); return -3; }
        if (wh_linear(ctx, &L->self_k_w, NULL,          ctx->d_dec_xn, sk_cur,       1, 0)) { pthread_mutex_unlock(&g_wh_mu); return -3; }
        if (wh_linear(ctx, &L->self_v_w, L->d_self_v_b, ctx->d_dec_xn, sv_cur,       1, 0)) { pthread_mutex_unlock(&g_wh_mu); return -3; }

        k_wh_dec_mha_step<<<ctx->n_head, ctx->d_head, 0, ctx->stream>>>(
            ctx->d_dec_q, sk_layer, sv_layer, ctx->d_dec_attn,
            kv_self_len, ctx->n_head, ctx->d_head
        );
        if (wh_linear(ctx, &L->self_o_w, L->d_self_o_b, ctx->d_dec_attn, ctx->d_dec_x, 1, 1)) { pthread_mutex_unlock(&g_wh_mu); return -4; }

        /* 2b. Cross-Attention over pre-computed encoder K/V cache */
        float *ck_layer = ctx->d_cross_k_cache + (size_t)l * (size_t)ctx->n_audio_ctx * (size_t)D;
        float *cv_layer = ctx->d_cross_v_cache + (size_t)l * (size_t)ctx->n_audio_ctx * (size_t)D;
        k_wh_layernorm<<<1, 256, 0, ctx->stream>>>(ctx->d_dec_xn, ctx->d_dec_x, L->d_cross_ln_w, L->d_cross_ln_b, D, ctx->eps);
        if (wh_linear(ctx, &L->cross_q_w, L->d_cross_q_b, ctx->d_dec_xn, ctx->d_dec_q, 1, 0)) { pthread_mutex_unlock(&g_wh_mu); return -5; }

        k_wh_dec_mha_step<<<ctx->n_head, ctx->d_head, 0, ctx->stream>>>(
            ctx->d_dec_q, ck_layer, cv_layer, ctx->d_dec_attn,
            T_enc, ctx->n_head, ctx->d_head
        );
        if (wh_linear(ctx, &L->cross_o_w, L->d_cross_o_b, ctx->d_dec_attn, ctx->d_dec_x, 1, 1)) { pthread_mutex_unlock(&g_wh_mu); return -6; }

        /* 2c. MLP (FC1 + GELU + FC2) */
        k_wh_layernorm<<<1, 256, 0, ctx->stream>>>(ctx->d_dec_xn, ctx->d_dec_x, L->d_mlp_ln_w, L->d_mlp_ln_b, D, ctx->eps);
        if (wh_linear(ctx, &L->fc1_w, L->d_fc1_b, ctx->d_dec_xn, ctx->d_dec_ff, 1, 0)) { pthread_mutex_unlock(&g_wh_mu); return -7; }
        k_wh_gelu<<<gelu_blks, 256, 0, ctx->stream>>>(ctx->d_dec_ff, (size_t)F);
        if (wh_linear(ctx, &L->fc2_w, L->d_fc2_b, ctx->d_dec_ff, ctx->d_dec_x, 1, 1)) { pthread_mutex_unlock(&g_wh_mu); return -8; }
    }

    /* 3. Final decoder LayerNorm + vocab projection -> d_logits [n_vocab] */
    k_wh_layernorm<<<1, 256, 0, ctx->stream>>>(
        ctx->d_dec_xn, ctx->d_dec_x, ctx->d_dec_ln_w, ctx->d_dec_ln_b, D, ctx->eps
    );
    if (wh_linear(ctx, &ctx->proj_w, NULL, ctx->d_dec_xn, ctx->d_logits, 1, 0)) { pthread_mutex_unlock(&g_wh_mu); return -9; }

    cudaMemcpyAsync(
        out_logits_f32, ctx->d_logits,
        (size_t)ctx->n_vocab * sizeof(float),
        cudaMemcpyDeviceToHost, ctx->stream
    );
    cudaStreamSynchronize(ctx->stream);
    int rc_dec = (cudaGetLastError() == cudaSuccess) ? 0 : -10;
    pthread_mutex_unlock(&g_wh_mu);
    return rc_dec;
}

/* ============================================================================
 * 8. .audioproj.gguf Audio Projector + Chunked 300s Mel->Embedding Pipeline
 * ============================================================================ */

#define WH_MAX_AUDIO_SECONDS 300
#define WH_MAX_MEL_FRAMES    (WH_MAX_AUDIO_SECONDS * 100) /* 30,000 frames */
#define WH_AP_CHUNK_TOKS     1500

enum WhAudioProjType {
    AP_STACK_SWIGLU = 0,
    AP_STACK_GELU   = 1,
    AP_CONV_MLP     = 2
};

struct WhAudioProjCtx {
    int ready;
    int fd;
    void *mmap_base;
    size_t mmap_size;

    int projector_type;
    int sample_rate;
    int n_mels;
    int downsample_factor;
    int d_in;
    int d_hidden;
    int d_out;
    float rms_eps;
    char target_arch[64];

    cudaStream_t stream;
    cublasHandle_t cublas;

    float   *d_norm_w;     /* [mlp_in or d_in] */
    WhWeight fc_up_w;      /* [d_hidden, mlp_in] */
    float   *d_fc_up_b;
    WhWeight fc_gate_w;    /* [d_hidden, mlp_in] (stack_swiglu only) */
    float   *d_fc_gate_b;
    WhWeight fc_out_w;     /* [d_out, d_hidden] */
    float   *d_fc_out_b;
    float   *d_conv_w;     /* [d_in, d_in, downsample] (conv_mlp only) */
    float   *d_conv_b;     /* [d_in] */

    int     cap_enc_frames;
    int     cap_toks;
    float  *d_enc_in;      /* [cap_enc_frames + downsample, d_in] */
    float  *d_conv_out;    /* [cap_toks, d_in] */
    float  *d_norm_in;     /* [cap_toks, mlp_in] */
    float  *d_h_up;        /* [cap_toks, d_hidden] */
    float  *d_h_gate;      /* [cap_toks, d_hidden] */
    float  *d_out_buf;     /* [cap_toks, d_out] */
    __half *d_x_h;         /* [cap_toks * max(mlp_in, d_hidden)] */
    float  *d_deq_w_f32;   /* [max(d_hidden*mlp_in, d_out*d_hidden)] FP32 accum */
    size_t  cap_deq_w;
    size_t  vram_bytes;
};

static WhAudioProjCtx *g_ap = NULL;
static pthread_mutex_t g_ap_mu = PTHREAD_MUTEX_INITIALIZER;

__global__ void k_wh_rmsnorm(
    const float * __restrict__ x,
    float       * __restrict__ y,
    const float * __restrict__ w,
    int D, float eps
) {
    int t = blockIdx.x;
    const float *xt = x + (size_t)t * (size_t)D;
    float       *yt = y + (size_t)t * (size_t)D;
    double sq = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        double v = (double)xt[i];
        sq += v * v;
    }
    __shared__ double s_sq[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_sq[wid] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) tot += s_sq[k];
        s_sq[0] = 1.0 / sqrt(tot / (double)D + (double)eps);
    }
    __syncthreads();
    float inv_rms = (float)s_sq[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float nrm = xt[i] * inv_rms;
        yt[i] = w ? (nrm * w[i]) : nrm;
    }
}

__global__ void k_wh_swiglu(float * __restrict__ gate, const float * __restrict__ up, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        float s = g / (1.0f + expf(-g));
        gate[i] = s * up[i];
    }
}

/* 1D stride-k conv over [n_frames_enc, D_in] zero-padded tail -> [T_tok, D_out].
 * w layout: [D_out, D_in, K=k] (PyTorch Conv1d / GGUF [k, D_in, D_out]).
 * Grid: (T_tok, D_out), blockDim: 128. */
__global__ void k_wh_conv_down_pad(
    const float * __restrict__ x,
    const float * __restrict__ w,
    const float * __restrict__ b,
    float       * __restrict__ y,
    int D_in, int D_out, int k, int n_frames_enc, int T_tok
) {
    int to = blockIdx.x;
    int oc = blockIdx.y;
    if (to >= T_tok || oc >= D_out) return;
    int t0 = to * k;
    const float *w_oc = w + (size_t)oc * (size_t)D_in * (size_t)k;
    float sum = 0.0f;
    for (int ic = threadIdx.x; ic < D_in; ic += blockDim.x) {
        const float *wk = w_oc + (size_t)ic * (size_t)k;
        for (int ki = 0; ki < k; ki++) {
            int ti = t0 + ki;
            if (ti < n_frames_enc) {
                sum += wk[ki] * x[(size_t)ti * (size_t)D_in + ic];
            }
        }
    }
    __shared__ float s_sum[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tot = b ? b[oc] : 0.0f;
        int nw = blockDim.x >> 5;
        for (int m = 0; m < nw; m++) tot += s_sum[m];
        y[(size_t)to * (size_t)D_out + oc] = tot;
    }
}

static int wh_ap_linear(
    WhAudioProjCtx *ap, const WhWeight *w, const float *d_bias,
    const float *d_x, float *d_y, int T
) {
    int N = (int)w->rows;
    int K = (int)w->cols;
    size_t nelem = (size_t)N * (size_t)K;
    if (ap->d_deq_w_f32 && nelem <= ap->cap_deq_w) {
        int f_blks = (int)((nelem + 255u) / 256u);
        k_wh_f16_to_f32<<<f_blks, 256, 0, ap->stream>>>(
            (const __half *)w->d_ptr, ap->d_deq_w_f32, nelem
        );
        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            ap->cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, K,
            &alpha,
            ap->d_deq_w_f32, CUDA_R_32F, K,
            d_x, CUDA_R_32F, K,
            &beta,
            d_y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F_PEDANTIC,
            CUBLAS_GEMM_DEFAULT
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -1;
    } else {
        size_t x_elems = (size_t)T * (size_t)K;
        int x_blks = (int)((x_elems + 255u) / 256u);
        k_wh_f32_to_f16<<<x_blks, 256, 0, ap->stream>>>(d_x, ap->d_x_h, x_elems);

        float alpha = 1.0f, beta = 0.0f;
        cublasStatus_t st = cublasGemmEx(
            ap->cublas,
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, T, K,
            &alpha,
            (const __half *)w->d_ptr, CUDA_R_16F, K,
            ap->d_x_h, CUDA_R_16F, K,
            &beta,
            d_y, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F,
            CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (st != CUBLAS_STATUS_SUCCESS) return -1;
    }
    if (d_bias) {
        size_t tot = (size_t)T * (size_t)N;
        int blks = (int)((tot + 255u) / 256u);
        k_wh_add_bias<<<blks, 256, 0, ap->stream>>>(d_y, d_bias, T, N);
    }
    return 0;
}

static void wh_ap_free_unlocked(WhAudioProjCtx *ap) {
    if (!ap) return;
    if (ap->stream) cudaStreamSynchronize(ap->stream);
    if (ap->d_norm_w)    cudaFree(ap->d_norm_w);
    wh_free_weight(&ap->fc_up_w);
    if (ap->d_fc_up_b)   cudaFree(ap->d_fc_up_b);
    wh_free_weight(&ap->fc_gate_w);
    if (ap->d_fc_gate_b) cudaFree(ap->d_fc_gate_b);
    wh_free_weight(&ap->fc_out_w);
    if (ap->d_fc_out_b)  cudaFree(ap->d_fc_out_b);
    if (ap->d_conv_w)    cudaFree(ap->d_conv_w);
    if (ap->d_conv_b)    cudaFree(ap->d_conv_b);
    if (ap->d_enc_in)    cudaFree(ap->d_enc_in);
    if (ap->d_conv_out)  cudaFree(ap->d_conv_out);
    if (ap->d_norm_in)   cudaFree(ap->d_norm_in);
    if (ap->d_h_up)      cudaFree(ap->d_h_up);
    if (ap->d_h_gate)    cudaFree(ap->d_h_gate);
    if (ap->d_out_buf)   cudaFree(ap->d_out_buf);
    if (ap->d_x_h)       cudaFree(ap->d_x_h);
    if (ap->d_deq_w_f32) cudaFree(ap->d_deq_w_f32);
    if (ap->cublas) cublasDestroy(ap->cublas);
    if (ap->stream) cudaStreamDestroy(ap->stream);
    if (ap->mmap_base && ap->mmap_base != MAP_FAILED) munmap(ap->mmap_base, ap->mmap_size);
    if (ap->fd >= 0) close(ap->fd);
    free(ap);
}

static int wh_parse_ap_gguf(WhAudioProjCtx *ap, WhTensorDesc **out_ts, size_t *out_n) {
    WhMmapCur cur = { (const uint8_t *)ap->mmap_base, ap->mmap_size, 0 };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (cur_u32(&cur, &magic) != 0 || magic != WH_GGUF_MAGIC ||
        cur_u32(&cur, &version) != 0 || version < 2 || version > 3 ||
        cur_u64(&cur, &n_tensors) != 0 || cur_u64(&cur, &n_kv) != 0) {
        return -1;
    }

    uint32_t alignment = 32;
    char key[256];
    char strval[256];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0;
        if (cur_gguf_str(&cur, key, sizeof(key)) != 0 || cur_u32(&cur, &vt) != 0) return -2;
        int64_t iv = 0;
        if (strcmp(key, "general.alignment") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            if (iv > 0) alignment = (uint32_t)iv;
        } else if (strcmp(key, "general.architecture") == 0) {
            if (vt != WH_GT_STRING || cur_gguf_str(&cur, strval, sizeof(strval)) != 0) return -3;
            if (strcmp(strval, "awzeal_audioproj") != 0) return -14;
        } else if (strcmp(key, "audio.target_arch") == 0) {
            if (vt != WH_GT_STRING || cur_gguf_str(&cur, ap->target_arch, sizeof(ap->target_arch)) != 0) return -3;
        } else if (strcmp(key, "audio.projector_type") == 0) {
            if (vt != WH_GT_STRING || cur_gguf_str(&cur, strval, sizeof(strval)) != 0) return -3;
            if (strcmp(strval, "stack_swiglu") == 0) ap->projector_type = AP_STACK_SWIGLU;
            else if (strcmp(strval, "stack_gelu") == 0) ap->projector_type = AP_STACK_GELU;
            else if (strcmp(strval, "conv_mlp") == 0) ap->projector_type = AP_CONV_MLP;
            else return -15;
        } else if (strcmp(key, "audio.sample_rate") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ap->sample_rate = (int)iv;
        } else if (strcmp(key, "audio.n_mels") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ap->n_mels = (int)iv;
        } else if (strcmp(key, "audio.downsample_factor") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ap->downsample_factor = (int)iv;
        } else if (strcmp(key, "audio.d_in") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ap->d_in = (int)iv;
        } else if (strcmp(key, "audio.d_hidden") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ap->d_hidden = (int)iv;
        } else if (strcmp(key, "audio.d_out") == 0) {
            if (cur_gguf_int(&cur, vt, &iv)) return -3;
            ap->d_out = (int)iv;
        } else {
            if (cur_gguf_skip_val(&cur, vt) != 0) return -4;
        }
    }

    if (ap->n_mels <= 0 || ap->downsample_factor <= 0 ||
        ap->d_in <= 0 || ap->d_hidden <= 0 || ap->d_out <= 0) {
        return -16;
    }

    WhTensorDesc *ts = (WhTensorDesc *)calloc((size_t)n_tensors, sizeof(WhTensorDesc));
    if (!ts) return -5;
    uint64_t *offs = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    if (!offs) { free(ts); return -5; }

    for (uint64_t i = 0; i < n_tensors; i++) {
        WhTensorDesc *td = &ts[i];
        if (cur_gguf_str(&cur, td->name, sizeof(td->name)) != 0 ||
            cur_u32(&cur, &td->n_dims) != 0 || td->n_dims > 4) {
            free(offs); free(ts); return -6;
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < td->n_dims; d++) {
            if (cur_u64(&cur, &td->ne[d]) != 0) { free(offs); free(ts); return -6; }
            nelem *= td->ne[d];
        }
        if (cur_u32(&cur, &td->type) != 0 || cur_u64(&cur, &offs[i]) != 0) {
            free(offs); free(ts); return -6;
        }
        td->nbytes = wh_calc_nbytes(td->type, nelem);
    }

    size_t data_base = ((cur.pos + (size_t)alignment - 1u) / (size_t)alignment) * (size_t)alignment;
    for (uint64_t i = 0; i < n_tensors; i++) {
        size_t off = data_base + (size_t)offs[i];
        if (off + ts[i].nbytes > cur.size) {
            free(offs); free(ts); return -7;
        }
        ts[i].data = cur.base + off;
    }

    free(offs);
    *out_ts = ts;
    *out_n  = (size_t)n_tensors;
    return 0;
}

extern "C" void awzeal_audioproj_free(void) {
    pthread_mutex_lock(&g_ap_mu);
    if (g_ap) {
        wh_ap_free_unlocked(g_ap);
        g_ap = NULL;
    }
    pthread_mutex_unlock(&g_ap_mu);
}

extern "C" int awzeal_audioproj_load(const char *gguf_path) {
    if (!gguf_path || !*gguf_path) return -1;
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) return -2;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 16) { close(fd); return -3; }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) { close(fd); return -4; }

    WhAudioProjCtx *ap = (WhAudioProjCtx *)calloc(1, sizeof(WhAudioProjCtx));
    if (!ap) { munmap(mapped, (size_t)st.st_size); close(fd); return -5; }
    ap->fd = fd;
    ap->mmap_base = mapped;
    ap->mmap_size = (size_t)st.st_size;
    ap->projector_type = AP_STACK_SWIGLU;
    ap->sample_rate = 16000;
    ap->n_mels = 128;
    ap->downsample_factor = 4;
    ap->rms_eps = 1e-6f;

    WhTensorDesc *ts = NULL;
    size_t n_tensors = 0;
    int prc = wh_parse_ap_gguf(ap, &ts, &n_tensors);
    if (prc != 0 || !ts || n_tensors == 0) {
        if (ts) free(ts);
        wh_ap_free_unlocked(ap);
        return prc ? prc : -6;
    }

    if (cudaStreamCreateWithFlags(&ap->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&ap->cublas) != CUBLAS_STATUS_SUCCESS) {
        free(ts); wh_ap_free_unlocked(ap); return -7;
    }
    cublasSetStream(ap->cublas, ap->stream);

    if (wh_upload_f32(wh_find(ts, n_tensors, "audio_proj.norm.weight"), &ap->d_norm_w, &ap->vram_bytes) ||
        wh_upload_weight(wh_find(ts, n_tensors, "audio_proj.fc_up.weight"), 0, &ap->fc_up_w, &ap->vram_bytes) ||
        wh_upload_weight(wh_find(ts, n_tensors, "audio_proj.fc_out.weight"), 0, &ap->fc_out_w, &ap->vram_bytes)) {
        free(ts); wh_ap_free_unlocked(ap); return -8;
    }
    const WhTensorDesc *tb_up  = wh_find(ts, n_tensors, "audio_proj.fc_up.bias");
    const WhTensorDesc *tb_out = wh_find(ts, n_tensors, "audio_proj.fc_out.bias");
    if (tb_up  && wh_upload_f32(tb_up,  &ap->d_fc_up_b,  &ap->vram_bytes)) { free(ts); wh_ap_free_unlocked(ap); return -8; }
    if (tb_out && wh_upload_f32(tb_out, &ap->d_fc_out_b, &ap->vram_bytes)) { free(ts); wh_ap_free_unlocked(ap); return -8; }

    if (ap->projector_type == AP_STACK_SWIGLU) {
        if (wh_upload_weight(wh_find(ts, n_tensors, "audio_proj.fc_gate.weight"), 0, &ap->fc_gate_w, &ap->vram_bytes)) {
            free(ts); wh_ap_free_unlocked(ap); return -9;
        }
        const WhTensorDesc *tb_g = wh_find(ts, n_tensors, "audio_proj.fc_gate.bias");
        if (tb_g && wh_upload_f32(tb_g, &ap->d_fc_gate_b, &ap->vram_bytes)) {
            free(ts); wh_ap_free_unlocked(ap); return -9;
        }
    } else if (ap->projector_type == AP_CONV_MLP) {
        if (wh_upload_f32(wh_find(ts, n_tensors, "audio_proj.conv_down.weight"), &ap->d_conv_w, &ap->vram_bytes)) {
            free(ts); wh_ap_free_unlocked(ap); return -9;
        }
        const WhTensorDesc *tb_c = wh_find(ts, n_tensors, "audio_proj.conv_down.bias");
        if (tb_c && wh_upload_f32(tb_c, &ap->d_conv_b, &ap->vram_bytes)) {
            free(ts); wh_ap_free_unlocked(ap); return -9;
        }
    }

    int k = ap->downsample_factor;
    int mlp_in = (ap->projector_type == AP_CONV_MLP) ? ap->d_hidden : (ap->d_in * k);
    if ((int)ap->fc_up_w.cols != mlp_in || (int)ap->fc_up_w.rows != ap->d_hidden ||
        (int)ap->fc_out_w.cols != ap->d_hidden || (int)ap->fc_out_w.rows != ap->d_out) {
        free(ts); wh_ap_free_unlocked(ap); return -10;
    }

    ap->cap_toks = WH_AP_CHUNK_TOKS;
    ap->cap_enc_frames = ap->cap_toks * k;
    int max_x = (mlp_in > ap->d_hidden) ? mlp_in : ap->d_hidden;
    size_t w1_elems = (size_t)ap->d_hidden * (size_t)mlp_in;
    size_t w2_elems = (size_t)ap->d_out * (size_t)ap->d_hidden;
    ap->cap_deq_w = (w1_elems > w2_elems) ? w1_elems : w2_elems;
    int conv_out_dim = (ap->projector_type == AP_CONV_MLP) ? ap->d_hidden : ap->d_in;
    if (wh_alloc_gpu((void **)&ap->d_enc_in,    (size_t)ap->cap_enc_frames * (size_t)ap->d_in * sizeof(float), &ap->vram_bytes) ||
        wh_alloc_gpu((void **)&ap->d_conv_out,  (size_t)ap->cap_toks * (size_t)conv_out_dim * sizeof(float), &ap->vram_bytes) ||
        wh_alloc_gpu((void **)&ap->d_norm_in,   (size_t)ap->cap_toks * (size_t)mlp_in * sizeof(float),       &ap->vram_bytes) ||
        wh_alloc_gpu((void **)&ap->d_h_up,      (size_t)ap->cap_toks * (size_t)ap->d_hidden * sizeof(float), &ap->vram_bytes) ||
        wh_alloc_gpu((void **)&ap->d_h_gate,    (size_t)ap->cap_toks * (size_t)ap->d_hidden * sizeof(float), &ap->vram_bytes) ||
        wh_alloc_gpu((void **)&ap->d_out_buf,   (size_t)ap->cap_toks * (size_t)ap->d_out * sizeof(float),    &ap->vram_bytes) ||
        wh_alloc_gpu((void **)&ap->d_x_h,       (size_t)ap->cap_toks * (size_t)max_x * sizeof(__half),       &ap->vram_bytes) ||
        wh_alloc_gpu((void **)&ap->d_deq_w_f32, ap->cap_deq_w * sizeof(float),                               &ap->vram_bytes)) {
        free(ts); wh_ap_free_unlocked(ap); return -11;
    }

    free(ts);
    ap->ready = 1;

    pthread_mutex_lock(&g_ap_mu);
    if (g_ap) wh_ap_free_unlocked(g_ap);
    g_ap = ap;
    pthread_mutex_unlock(&g_ap_mu);
    return 0;
}

extern "C" int awzeal_audioproj_is_ready(void) {
    pthread_mutex_lock(&g_ap_mu);
    int r = (g_ap && g_ap->ready) ? 1 : 0;
    pthread_mutex_unlock(&g_ap_mu);
    return r;
}

extern "C" size_t awzeal_audioproj_vram_bytes(void) {
    pthread_mutex_lock(&g_ap_mu);
    size_t b = (g_ap && g_ap->ready) ? g_ap->vram_bytes : 0;
    pthread_mutex_unlock(&g_ap_mu);
    return b;
}

extern "C" int awzeal_audioproj_dims(
    int *out_n_mels, int *out_downsample, int *out_d_in, int *out_d_hidden, int *out_d_out
) {
    pthread_mutex_lock(&g_ap_mu);
    if (!g_ap || !g_ap->ready) {
        pthread_mutex_unlock(&g_ap_mu);
        return -1;
    }
    if (out_n_mels)     *out_n_mels     = g_ap->n_mels;
    if (out_downsample) *out_downsample = g_ap->downsample_factor;
    if (out_d_in)       *out_d_in       = g_ap->d_in;
    if (out_d_hidden)   *out_d_hidden   = g_ap->d_hidden;
    if (out_d_out)      *out_d_out      = g_ap->d_out;
    pthread_mutex_unlock(&g_ap_mu);
    return 0;
}

static int wh_ap_forward_unlocked(
    WhAudioProjCtx *ap, const float *enc_f32, int n_frames_enc, float *out_llm_emb_f32, int *out_n_toks
) {
    if (!ap || !ap->ready || !enc_f32 || !out_llm_emb_f32 || n_frames_enc <= 0) return -1;
    int k = ap->downsample_factor;
    int D = ap->d_in;
    int mlp_in = (ap->projector_type == AP_CONV_MLP) ? ap->d_hidden : (D * k);
    int done_enc = 0;
    int done_tok = 0;
    int max_enc_step = ap->cap_toks * k; /* divisible by k */

    while (done_enc < n_frames_enc) {
        int c_enc = n_frames_enc - done_enc;
        if (c_enc > max_enc_step) c_enc = max_enc_step;
        int t_tok = (c_enc + k - 1) / k;
        int padded_enc = t_tok * k;

        if (ap->projector_type != AP_CONV_MLP) {
            if (padded_enc > c_enc) {
                cudaMemsetAsync(
                    ap->d_enc_in + (size_t)c_enc * (size_t)D, 0,
                    (size_t)(padded_enc - c_enc) * (size_t)D * sizeof(float), ap->stream
                );
            }
            cudaMemcpyAsync(
                ap->d_enc_in, enc_f32 + (size_t)done_enc * (size_t)D,
                (size_t)c_enc * (size_t)D * sizeof(float), cudaMemcpyHostToDevice, ap->stream
            );
            k_wh_rmsnorm<<<t_tok, 256, 0, ap->stream>>>(
                ap->d_enc_in, ap->d_norm_in, ap->d_norm_w, mlp_in, ap->rms_eps
            );
        } else {
            cudaMemcpyAsync(
                ap->d_enc_in, enc_f32 + (size_t)done_enc * (size_t)D,
                (size_t)c_enc * (size_t)D * sizeof(float), cudaMemcpyHostToDevice, ap->stream
            );
            dim3 g_cd(t_tok, ap->d_hidden);
            k_wh_conv_down_pad<<<g_cd, 128, 0, ap->stream>>>(
                ap->d_enc_in, ap->d_conv_w, ap->d_conv_b, ap->d_conv_out, D, ap->d_hidden, k, c_enc, t_tok
            );
            k_wh_rmsnorm<<<t_tok, 256, 0, ap->stream>>>(
                ap->d_conv_out, ap->d_norm_in, ap->d_norm_w, mlp_in, ap->rms_eps
            );
        }

        if (wh_ap_linear(ap, &ap->fc_up_w, ap->d_fc_up_b, ap->d_norm_in, ap->d_h_up, t_tok)) return -2;
        size_t hid_elems = (size_t)t_tok * (size_t)ap->d_hidden;
        int h_blks = (int)((hid_elems + 255u) / 256u);
        if (ap->projector_type == AP_STACK_SWIGLU) {
            if (wh_ap_linear(ap, &ap->fc_gate_w, ap->d_fc_gate_b, ap->d_norm_in, ap->d_h_gate, t_tok)) return -3;
            k_wh_swiglu<<<h_blks, 256, 0, ap->stream>>>(ap->d_h_gate, ap->d_h_up, hid_elems);
            if (wh_ap_linear(ap, &ap->fc_out_w, ap->d_fc_out_b, ap->d_h_gate, ap->d_out_buf, t_tok)) return -4;
        } else {
            k_wh_gelu<<<h_blks, 256, 0, ap->stream>>>(ap->d_h_up, hid_elems);
            if (wh_ap_linear(ap, &ap->fc_out_w, ap->d_fc_out_b, ap->d_h_up, ap->d_out_buf, t_tok)) return -4;
        }

        cudaMemcpyAsync(
            out_llm_emb_f32 + (size_t)done_tok * (size_t)ap->d_out,
            ap->d_out_buf,
            (size_t)t_tok * (size_t)ap->d_out * sizeof(float),
            cudaMemcpyDeviceToHost, ap->stream
        );
        done_enc += c_enc;
        done_tok += t_tok;
    }

    cudaStreamSynchronize(ap->stream);
    if (out_n_toks) *out_n_toks = done_tok;
    return (cudaGetLastError() == cudaSuccess) ? 0 : -5;
}

extern "C" int awzeal_audioproj_forward(const float *enc_f32, int n_frames_enc, float *out_llm_emb_f32) {
    pthread_mutex_lock(&g_ap_mu);
    int dummy = 0;
    int rc = wh_ap_forward_unlocked(g_ap, enc_f32, n_frames_enc, out_llm_emb_f32, &dummy);
    pthread_mutex_unlock(&g_ap_mu);
    return rc;
}

extern "C" int awzeal_audio_encode_mel(
    const float *mel_f32, int n_mels, int n_frames,
    float *out_llm_emb_f32, int *out_n_toks
) {
    if (!mel_f32 || !out_llm_emb_f32 || n_frames <= 0 || n_frames > WH_MAX_MEL_FRAMES) return -2;

    pthread_mutex_lock(&g_wh_mu);
    pthread_mutex_lock(&g_ap_mu);
    if (!g_wh || !g_wh->ready || !g_ap || !g_ap->ready) {
        pthread_mutex_unlock(&g_ap_mu);
        pthread_mutex_unlock(&g_wh_mu);
        return -1;
    }
    if (n_mels != g_wh->n_mels || n_mels != g_ap->n_mels || g_wh->d_model != g_ap->d_in) {
        pthread_mutex_unlock(&g_ap_mu);
        pthread_mutex_unlock(&g_wh_mu);
        return -3;
    }

    int chunk_cap = g_wh->cap_mel_frames;
    int max_enc_per_chunk = g_wh->n_audio_ctx;
    int D = g_wh->d_model;
    float *h_chunk_mel = (float *)malloc((size_t)n_mels * (size_t)chunk_cap * sizeof(float));
    float *h_chunk_enc = (float *)malloc((size_t)max_enc_per_chunk * (size_t)D * sizeof(float));
    if (!h_chunk_mel || !h_chunk_enc) {
        free(h_chunk_mel);
        free(h_chunk_enc);
        pthread_mutex_unlock(&g_ap_mu);
        pthread_mutex_unlock(&g_wh_mu);
        return -4;
    }

    int total_toks = 0;
    int rc = 0;
    for (int c_off = 0; c_off < n_frames; c_off += chunk_cap) {
        int c_len = n_frames - c_off;
        if (c_len > chunk_cap) c_len = chunk_cap;
        /* Pad odd tail frame count cleanly to even frames for Whisper stride-2 conv2 */
        int c_len_pad = (c_len & 1) ? ((c_len + 1 <= chunk_cap) ? (c_len + 1) : c_len) : c_len;
        for (int m = 0; m < n_mels; m++) {
            float *dst = h_chunk_mel + (size_t)m * (size_t)c_len_pad;
            const float *src = mel_f32 + (size_t)m * (size_t)n_frames + (size_t)c_off;
            memcpy(dst, src, (size_t)c_len * sizeof(float));
            if (c_len_pad > c_len) dst[c_len] = 0.0f;
        }
        rc = wh_ctx_encode_unlocked(g_wh, h_chunk_mel, n_mels, c_len_pad, h_chunk_enc);
        if (rc != 0) { rc -= 20; break; }
        int t_enc_chunk = g_wh->cur_enc_frames;
        int t_tok_chunk = 0;
        rc = wh_ap_forward_unlocked(
            g_ap, h_chunk_enc, t_enc_chunk,
            out_llm_emb_f32 + (size_t)total_toks * (size_t)g_ap->d_out, &t_tok_chunk
        );
        if (rc != 0) { rc -= 40; break; }
        total_toks += t_tok_chunk;
    }

    free(h_chunk_mel);
    free(h_chunk_enc);
    pthread_mutex_unlock(&g_ap_mu);
    pthread_mutex_unlock(&g_wh_mu);
    if (rc == 0 && out_n_toks) *out_n_toks = total_toks;
    return rc;
}
