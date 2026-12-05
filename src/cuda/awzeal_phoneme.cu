/* awzeal_phoneme.cu -- Plane 1 Native CUDA Phoneme Ear (wav2vec2-lv-60-espeak-cv-ft)
 * for awzeal (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + cuBLAS + POSIX mmap.
 *   - Zero PyTorch, zero extra CUDA context, zero DB/secret/ops-daemon code.
 *
 * Exact Wav2Vec2ForCTC architecture (do_stable_layer_norm=true, feat_extract_norm="layer"):
 *   1. Per-clip zero-mean unit-variance normalization: (x - mean) / sqrt(var + 1e-7)
 *   2. 7-layer Conv1D feature_extractor (C=512, k=[10,3,3,3,3,2,2], s=[5,2,2,2,2,2,2],
 *      bias=true, per-frame LayerNorm(512, eps=1e-5), exact GELU)
 *   3. feature_projection: LayerNorm(512, eps=1e-5) -> Linear(512 -> 1024)
 *   4. encoder.pos_conv_embed: pre-folded weight_norm grouped Conv1D (groups=16, k=128,
 *      pad=64, SamePadLayer drop-last) -> exact GELU -> residual add
 *   5. 24 Pre-LN Transformer encoder layers (D=1024, H=16, d_head=64, F=4096, eps=1e-5,
 *      exact GELU, Q8_0 weights dequantized on-the-fly to FP16 Tensor Core cuBLAS GEMM)
 *   6. Final encoder.layer_norm (1024, eps=1e-5) -> lm_head Linear(1024 -> 392) -> argmax
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     src/cuda/awzeal_phoneme.cu -lcublas -o build/libawzeal_phoneme.so
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* ============================================================================
 * 0. Constants, GGUF Types & Host FP16 Helpers
 * ============================================================================ */

#define PH_GGUF_MAGIC 0x46554747u /* "GGUF" */
#define PH_MAX_CONV   16

enum PhGgmlType {
    PH_TYPE_F32  = 0,
    PH_TYPE_F16  = 1,
    PH_TYPE_Q8_0 = 8
};

enum PhGgufValType {
    PH_GT_UINT8   = 0,
    PH_GT_INT8    = 1,
    PH_GT_UINT16  = 2,
    PH_GT_INT16   = 3,
    PH_GT_UINT32  = 4,
    PH_GT_INT32   = 5,
    PH_GT_FLOAT32 = 6,
    PH_GT_BOOL    = 7,
    PH_GT_STRING  = 8,
    PH_GT_ARRAY   = 9,
    PH_GT_UINT64  = 10,
    PH_GT_INT64   = 11,
    PH_GT_FLOAT64 = 12
};

static inline float ph_f16_to_f32_host(uint16_t h) {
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

static inline uint16_t ph_f32_to_f16_host(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t s = (x >> 16) & 0x8000u;
    int32_t  e = (int32_t)((x >> 23) & 0xFFu) - 112;
    uint32_t m = x & 0x007FFFFFu;
    if (e <= 0) {
        if (e < -10) return (uint16_t)s;
        m = (m | 0x00800000u) >> (1 - e);
        return (uint16_t)(s | ((m + 0x00001000u) >> 13));
    } else if (e == 143) {
        if (m == 0) return (uint16_t)(s | 0x7C00u);
        return (uint16_t)(s | 0x7C00u | (m >> 13) | 1u);
    } else if (e > 30) {
        return (uint16_t)(s | 0x7C00u);
    }
    return (uint16_t)(s | ((uint32_t)e << 10) | ((m + 0x00001000u) >> 13));
}

/* ============================================================================
 * 1. Data Structures
 * ============================================================================ */

struct PhTensorDesc {
    char           name[128];
    uint32_t       n_dims;
    uint64_t       ne[4];
    uint32_t       type;
    const uint8_t *data;
    size_t         nbytes;
};

struct PhWeight {
    void    *d_ptr;   /* Q8_0 raw bytes if is_q8, else __half* [rows, cols] */
    uint32_t rows;    /* out_dim (N) */
    uint32_t cols;    /* in_dim  (K) */
    int      is_q8;
};

struct PhConvLayer {
    void  *d_w;       /* layer 0: float* [C_out, K]; layers 1..6: __half* [K, C_out, C_in] */
    float *d_b;       /* [C_out] F32 */
    float *d_ln_w;    /* [C_out] F32 */
    float *d_ln_b;    /* [C_out] F32 */
    int    c_in;
    int    c_out;
    int    kernel;
    int    stride;
};

struct PhEncLayer {
    float   *d_ln1_w; /* [D] */
    float   *d_ln1_b; /* [D] */
    PhWeight q_w;     /* [D, D] */
    float   *d_q_b;   /* [D] */
    PhWeight k_w;     /* [D, D] */
    float   *d_k_b;   /* [D] */
    PhWeight v_w;     /* [D, D] */
    float   *d_v_b;   /* [D] */
    PhWeight o_w;     /* [D, D] */
    float   *d_o_b;   /* [D] */

    float   *d_ln2_w; /* [D] */
    float   *d_ln2_b; /* [D] */
    PhWeight fc1_w;   /* [F, D] */
    float   *d_fc1_b; /* [F] */
    PhWeight fc2_w;   /* [D, F] */
    float   *d_fc2_b; /* [D] */
};

struct PhCtx {
    /* POSIX mmap backing store & parsed GGUF tensor table (kept open across unload/load) */
    int           fd;
    void         *mmap_base;
    size_t        mmap_size;
    PhTensorDesc *tensors;
    size_t        n_tensors;

    /* Architecture hyperparameters */
    int   n_conv;
    int   conv_dim[PH_MAX_CONV];
    int   conv_kernel[PH_MAX_CONV];
    int   conv_stride[PH_MAX_CONV];
    int   d_model;      /* 1024 */
    int   n_ff;         /* 4096 */
    int   n_layers;     /* 24 */
    int   n_heads;      /* 16 */
    int   d_head;       /* 64 */
    int   pos_kernel;   /* 128 */
    int   pos_groups;   /* 16 */
    int   n_vocab;      /* 392 */
    float eps;          /* 1e-5 */

    /* GPU state */
    int            loaded;
    cudaStream_t   stream;
    cublasHandle_t cublas;
    size_t         vram_bytes;
    size_t         scratch_vram_bytes;

    /* GPU Weights */
    PhConvLayer convs[PH_MAX_CONV];
    float      *d_fp_ln_w;  /* [C_last] */
    float      *d_fp_ln_b;  /* [C_last] */
    PhWeight    fp_proj_w;  /* [D, C_last] */
    float      *d_fp_b;     /* [D] */

    __half     *d_pos_w;    /* [G, K, C_g, C_g] FP16 */
    float      *d_pos_b;    /* [D] */

    PhEncLayer *layers;
    float      *d_enc_ln_w; /* [D] */
    float      *d_enc_ln_b; /* [D] */
    PhWeight    lm_head_w;  /* [V, D] */
    float      *d_lm_head_b;/* [V] */

    /* Fixed dequantization scratch */
    __half     *d_deq_w;    /* [max(F*D, D*D, V*D)] */
    size_t      cap_deq_w;

    /* Dynamic activation scratch (sized on demand, freed on unload) */
    int      cap_samples;
    int      cap_t0;
    int      cap_t1;
    int      cap_t_out;
    float   *d_pcm;         /* [cap_samples] */
    float   *d_norm_pcm;    /* [cap_samples] */
    double  *d_norm_stats;  /* [256 * 2 + 4] */
    __half  *d_conv_h_a;    /* [cap_t0 * C0] */
    __half  *d_conv_h_b;    /* [cap_t1 * C1] */
    float   *d_conv_f32;    /* [cap_t1 * C1] */
    float   *d_feat_f32;    /* [cap_t_out * C_last] */
    float   *d_feat_ln;     /* [cap_t_out * C_last] */

    float   *d_x;           /* [cap_t_out * D] */
    float   *d_xn;          /* [cap_t_out * D] */
    float   *d_q;           /* [cap_t_out * D] */
    float   *d_k;           /* [cap_t_out * D] */
    float   *d_v;           /* [cap_t_out * D] */
    float   *d_attn;        /* [cap_t_out * D] */
    float   *d_ff;          /* [cap_t_out * F] */
    __half  *d_x_h;         /* [cap_t_out * max(D, F)] */
    float   *d_logits;      /* [cap_t_out * V] */
    int32_t *d_out_ids;     /* [cap_t_out] */
};

/* ============================================================================
 * 2. POSIX mmap Cursor & GGUF v3 Parser
 * ============================================================================ */

struct PhMmapCur {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
};

static inline int pcur_read(PhMmapCur *c, void *dst, size_t n) {
    if (c->pos + n > c->size) return -1;
    memcpy(dst, c->base + c->pos, n);
    c->pos += n;
    return 0;
}
static inline int pcur_skip(PhMmapCur *c, size_t n) {
    if (c->pos + n > c->size) return -1;
    c->pos += n;
    return 0;
}
static inline int pcur_u32(PhMmapCur *c, uint32_t *v) { return pcur_read(c, v, 4); }
static inline int pcur_i32(PhMmapCur *c, int32_t  *v) { return pcur_read(c, v, 4); }
static inline int pcur_u64(PhMmapCur *c, uint64_t *v) { return pcur_read(c, v, 8); }
static inline int pcur_f32(PhMmapCur *c, float    *v) { return pcur_read(c, v, 4); }

static int pcur_str(PhMmapCur *c, char *buf, size_t cap) {
    uint64_t len = 0;
    if (pcur_u64(c, &len) != 0 || c->pos + len > c->size) return -1;
    size_t keep = (len < cap - 1) ? (size_t)len : (cap - 1);
    if (keep > 0) memcpy(buf, c->base + c->pos, keep);
    buf[keep] = '\0';
    c->pos += (size_t)len;
    return 0;
}

static int pcur_skip_val(PhMmapCur *c, uint32_t vt) {
    switch (vt) {
        case PH_GT_UINT8: case PH_GT_INT8: case PH_GT_BOOL:     return pcur_skip(c, 1);
        case PH_GT_UINT16: case PH_GT_INT16:                    return pcur_skip(c, 2);
        case PH_GT_UINT32: case PH_GT_INT32: case PH_GT_FLOAT32: return pcur_skip(c, 4);
        case PH_GT_UINT64: case PH_GT_INT64: case PH_GT_FLOAT64: return pcur_skip(c, 8);
        case PH_GT_STRING: {
            uint64_t len = 0;
            if (pcur_u64(c, &len) != 0) return -1;
            return pcur_skip(c, (size_t)len);
        }
        case PH_GT_ARRAY: {
            uint32_t et = 0; uint64_t cnt = 0;
            if (pcur_u32(c, &et) != 0 || pcur_u64(c, &cnt) != 0) return -1;
            if (et == PH_GT_STRING || et == PH_GT_ARRAY) {
                for (uint64_t i = 0; i < cnt; i++) {
                    if (pcur_skip_val(c, et) != 0) return -1;
                }
                return 0;
            }
            size_t esz = 0;
            if (et == PH_GT_UINT8 || et == PH_GT_INT8 || et == PH_GT_BOOL) esz = 1;
            else if (et == PH_GT_UINT16 || et == PH_GT_INT16) esz = 2;
            else if (et == PH_GT_UINT32 || et == PH_GT_INT32 || et == PH_GT_FLOAT32) esz = 4;
            else if (et == PH_GT_UINT64 || et == PH_GT_INT64 || et == PH_GT_FLOAT64) esz = 8;
            else return -1;
            return pcur_skip(c, (size_t)(cnt * esz));
        }
        default: return -1;
    }
}

static int pcur_int(PhMmapCur *c, uint32_t vt, int64_t *out) {
    uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
    if (vt == PH_GT_UINT32) { if (pcur_u32(c, &u32)) return -1; *out = (int64_t)u32; return 0; }
    if (vt == PH_GT_INT32)  { if (pcur_i32(c, &i32)) return -1; *out = (int64_t)i32; return 0; }
    if (vt == PH_GT_UINT64) { if (pcur_u64(c, &u64)) return -1; *out = (int64_t)u64; return 0; }
    if (vt == PH_GT_INT64)  { if (pcur_read(c, &i64, 8)) return -1; *out = i64; return 0; }
    return pcur_skip_val(c, vt);
}

static int pcur_u32_array(PhMmapCur *c, uint32_t vt, int *dst, int max_n, int *out_n) {
    if (vt != PH_GT_ARRAY) return pcur_skip_val(c, vt);
    uint32_t et = 0; uint64_t cnt = 0;
    if (pcur_u32(c, &et) != 0 || pcur_u64(c, &cnt) != 0) return -1;
    int kept = 0;
    for (uint64_t i = 0; i < cnt; i++) {
        int64_t v = 0;
        if (pcur_int(c, et, &v) != 0) return -1;
        if (kept < max_n) dst[kept++] = (int)v;
    }
    if (out_n) *out_n = kept;
    return 0;
}

static size_t ph_calc_nbytes(uint32_t type, uint64_t nelem) {
    if (type == PH_TYPE_F32)  return (size_t)(nelem * 4ULL);
    if (type == PH_TYPE_F16)  return (size_t)(nelem * 2ULL);
    if (type == PH_TYPE_Q8_0) return (size_t)((nelem / 32ULL) * 34ULL);
    return 0;
}

static const PhTensorDesc *ph_find(const PhCtx *ctx, const char *name) {
    for (size_t i = 0; i < ctx->n_tensors; i++) {
        if (strcmp(ctx->tensors[i].name, name) == 0) return &ctx->tensors[i];
    }
    return NULL;
}

static int ph_parse_gguf(PhCtx *ctx) {
    PhMmapCur cur = { (const uint8_t *)ctx->mmap_base, ctx->mmap_size, 0 };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (pcur_u32(&cur, &magic) != 0 || magic != PH_GGUF_MAGIC ||
        pcur_u32(&cur, &version) != 0 || version < 2 || version > 3 ||
        pcur_u64(&cur, &n_tensors) != 0 || pcur_u64(&cur, &n_kv) != 0) {
        return -1;
    }

    uint32_t alignment = 32;
    char key[256];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0;
        if (pcur_str(&cur, key, sizeof(key)) != 0 || pcur_u32(&cur, &vt) != 0) return -2;
        int64_t iv = 0;
        if (strcmp(key, "general.alignment") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            if (iv > 0) alignment = (uint32_t)iv;
        } else if (strcmp(key, "wav2vec2.conv_layers") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            ctx->n_conv = (int)iv;
        } else if (strcmp(key, "wav2vec2.conv_dim") == 0) {
            int n = 0;
            if (pcur_u32_array(&cur, vt, ctx->conv_dim, PH_MAX_CONV, &n)) return -3;
            if (n > 0) ctx->n_conv = n;
        } else if (strcmp(key, "wav2vec2.conv_kernel") == 0) {
            if (pcur_u32_array(&cur, vt, ctx->conv_kernel, PH_MAX_CONV, NULL)) return -3;
        } else if (strcmp(key, "wav2vec2.conv_stride") == 0) {
            if (pcur_u32_array(&cur, vt, ctx->conv_stride, PH_MAX_CONV, NULL)) return -3;
        } else if (strcmp(key, "wav2vec2.hidden_size") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            ctx->d_model = (int)iv;
        } else if (strcmp(key, "wav2vec2.intermediate_size") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            ctx->n_ff = (int)iv;
        } else if (strcmp(key, "wav2vec2.num_hidden_layers") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            ctx->n_layers = (int)iv;
        } else if (strcmp(key, "wav2vec2.num_attention_heads") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            ctx->n_heads = (int)iv;
        } else if (strcmp(key, "wav2vec2.num_conv_pos_embeddings") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            ctx->pos_kernel = (int)iv;
        } else if (strcmp(key, "wav2vec2.num_conv_pos_embedding_groups") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            ctx->pos_groups = (int)iv;
        } else if (strcmp(key, "wav2vec2.vocab_size") == 0) {
            if (pcur_int(&cur, vt, &iv)) return -3;
            ctx->n_vocab = (int)iv;
        } else if (strcmp(key, "wav2vec2.layer_norm_eps") == 0) {
            if (vt == PH_GT_FLOAT32) {
                if (pcur_f32(&cur, &ctx->eps)) return -3;
            } else {
                if (pcur_skip_val(&cur, vt)) return -3;
            }
        } else {
            if (pcur_skip_val(&cur, vt) != 0) return -4;
        }
    }

    if (ctx->n_conv <= 0 || ctx->n_conv > PH_MAX_CONV || ctx->n_heads <= 0 || ctx->d_model <= 0) {
        return -5;
    }
    ctx->d_head = ctx->d_model / ctx->n_heads;

    PhTensorDesc *ts = (PhTensorDesc *)calloc((size_t)n_tensors, sizeof(PhTensorDesc));
    if (!ts) return -6;
    uint64_t *offs = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    if (!offs) { free(ts); return -6; }

    for (uint64_t i = 0; i < n_tensors; i++) {
        PhTensorDesc *td = &ts[i];
        if (pcur_str(&cur, td->name, sizeof(td->name)) != 0 ||
            pcur_u32(&cur, &td->n_dims) != 0 || td->n_dims > 4) {
            free(offs); free(ts); return -7;
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < td->n_dims; d++) {
            if (pcur_u64(&cur, &td->ne[d]) != 0) { free(offs); free(ts); return -7; }
            nelem *= td->ne[d];
        }
        if (pcur_u32(&cur, &td->type) != 0 || pcur_u64(&cur, &offs[i]) != 0) {
            free(offs); free(ts); return -7;
        }
        td->nbytes = ph_calc_nbytes(td->type, nelem);
    }

    size_t data_base = ((cur.pos + (size_t)alignment - 1u) / (size_t)alignment) * (size_t)alignment;
    for (uint64_t i = 0; i < n_tensors; i++) {
        size_t off = data_base + (size_t)offs[i];
        if (off + ts[i].nbytes > cur.size) {
            free(offs); free(ts); return -8;
        }
        ts[i].data = cur.base + off;
    }

    free(offs);
    ctx->tensors = ts;
    ctx->n_tensors = (size_t)n_tensors;
    return 0;
}

/* ============================================================================
 * 3. GPU Upload Helpers
 * ============================================================================ */

static int ph_alloc_gpu(void **ptr, size_t bytes, size_t *vram_acc) {
    if (cudaMalloc(ptr, bytes) != cudaSuccess) return -1;
    *vram_acc += bytes;
    return 0;
}

static int ph_upload_f32(const PhTensorDesc *td, float **d_out, size_t *vram_acc) {
    if (!td || !td->data) return -1;
    uint64_t nelem = 1;
    for (uint32_t i = 0; i < td->n_dims; i++) nelem *= td->ne[i];
    size_t gpu_bytes = (size_t)nelem * sizeof(float);

    float *h_f32 = NULL;
    int must_free = 0;
    if (td->type == PH_TYPE_F32) {
        h_f32 = (float *)td->data;
    } else if (td->type == PH_TYPE_F16) {
        h_f32 = (float *)malloc(gpu_bytes);
        if (!h_f32) return -2;
        must_free = 1;
        const uint16_t *src = (const uint16_t *)td->data;
        for (uint64_t i = 0; i < nelem; i++) h_f32[i] = ph_f16_to_f32_host(src[i]);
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

static int ph_upload_f16_raw(const PhTensorDesc *td, __half **d_out, size_t *vram_acc) {
    if (!td || !td->data) return -1;
    uint64_t nelem = 1;
    for (uint32_t i = 0; i < td->n_dims; i++) nelem *= td->ne[i];
    size_t f16_bytes = (size_t)nelem * sizeof(uint16_t);

    uint16_t *h_f16 = NULL;
    int must_free = 0;
    if (td->type == PH_TYPE_F16) {
        h_f16 = (uint16_t *)td->data;
    } else if (td->type == PH_TYPE_F32) {
        h_f16 = (uint16_t *)malloc(f16_bytes);
        if (!h_f16) return -2;
        must_free = 1;
        const float *src = (const float *)td->data;
        for (uint64_t i = 0; i < nelem; i++) h_f16[i] = ph_f32_to_f16_host(src[i]);
    } else {
        return -3;
    }

    cudaError_t ce = cudaMalloc(d_out, f16_bytes);
    if (ce != cudaSuccess) {
        if (must_free) free(h_f16);
        return -4;
    }
    ce = cudaMemcpy(*d_out, h_f16, f16_bytes, cudaMemcpyHostToDevice);
    if (must_free) free(h_f16);
    if (ce != cudaSuccess) return -5;
    *vram_acc += f16_bytes;
    return 0;
}

static int ph_upload_weight(const PhTensorDesc *td, PhWeight *out, size_t *vram_acc) {
    if (!td || !td->data || td->n_dims < 2) return -1;
    uint32_t cols = (uint32_t)td->ne[0]; /* K */
    uint32_t rows = (uint32_t)td->ne[1]; /* N */
    out->rows = rows;
    out->cols = cols;

    if (td->type == PH_TYPE_Q8_0) {
        out->is_q8 = 1;
        if (cudaMalloc(&out->d_ptr, td->nbytes) != cudaSuccess) return -2;
        if (cudaMemcpy(out->d_ptr, td->data, td->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
        *vram_acc += td->nbytes;
        return 0;
    }

    out->is_q8 = 0;
    __half *d_h = NULL;
    int rc = ph_upload_f16_raw(td, &d_h, vram_acc);
    if (rc != 0) return rc;
    out->d_ptr = d_h;
    return 0;
}

/* ============================================================================
 * 4. CUDA Kernels (Exact Wav2Vec2 Math)
 * ============================================================================ */

__device__ __forceinline__ float ph_gelu_exact(float x) {
    /* Exact PyTorch GELU: 0.5 * x * (1 + erf(x / sqrt(2))) */
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752440f));
}

/* Stage 1 of clip zero-mean unit-variance stats: grid=n_blocks (<=256), blockDim=256 */
__global__ void k_ph_norm_reduce1(
    const float * __restrict__ x,
    double      * __restrict__ partials, /* [n_blocks * 2] */
    int N
) {
    double s = 0.0, q = 0.0;
    int stride = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < N; i += stride) {
        double v = (double)x[i];
        s += v;
        q += v * v;
    }
    __shared__ double sh_s[8], sh_q[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        q += __shfl_xor_sync(0xFFFFFFFFu, q, off);
    }
    if (lane == 0) { sh_s[wid] = s; sh_q[wid] = q; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double ts = 0.0, tq = 0.0;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) { ts += sh_s[k]; tq += sh_q[k]; }
        partials[blockIdx.x * 2 + 0] = ts;
        partials[blockIdx.x * 2 + 1] = tq;
    }
}

/* Stage 2: 1 block, computes mean & inv_std into out_stats[0..1] */
__global__ void k_ph_norm_reduce2(
    const double * __restrict__ partials,
    double       * __restrict__ out_stats, /* [2]: mean, inv_std */
    int n_blocks, int N
) {
    double s = 0.0, q = 0.0;
    for (int i = threadIdx.x; i < n_blocks; i += blockDim.x) {
        s += partials[i * 2 + 0];
        q += partials[i * 2 + 1];
    }
    __shared__ double sh_s[8], sh_q[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
        q += __shfl_xor_sync(0xFFFFFFFFu, q, off);
    }
    if (lane == 0) { sh_s[wid] = s; sh_q[wid] = q; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double ts = 0.0, tq = 0.0;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) { ts += sh_s[k]; tq += sh_q[k]; }
        double mean = ts / (double)N;
        double var  = tq / (double)N - mean * mean;
        if (var < 0.0) var = 0.0;
        out_stats[0] = mean;
        out_stats[1] = 1.0 / sqrt(var + 1e-7);
    }
}

__global__ void k_ph_norm_apply(
    const float  * __restrict__ x,
    const double * __restrict__ stats,
    float        * __restrict__ y,
    int N
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        double mean    = stats[0];
        double inv_std = stats[1];
        y[i] = (float)(((double)x[i] - mean) * inv_std);
    }
}

/* Fused Conv0 (C_in=1, K<=32, S) + bias + LayerNorm(C_out, eps) + exact GELU.
 * Writes FP16 if out_f16 != NULL, FP32 if out_f32 != NULL.
 * Grid: T_out, blockDim: 256. Supports C_out <= 1024. */
__global__ void k_ph_conv0_ln_gelu(
    const float * __restrict__ x,
    const float * __restrict__ w,       /* [C_out, K] */
    const float * __restrict__ b,       /* [C_out] */
    const float * __restrict__ ln_w,    /* [C_out] */
    const float * __restrict__ ln_b,    /* [C_out] */
    __half      * __restrict__ out_f16, /* [T_out, C_out] or NULL */
    float       * __restrict__ out_f32, /* [T_out, C_out] or NULL */
    int C_out, int K, int S, float eps
) {
    int t = blockIdx.x;
    __shared__ float  s_in[32];
    __shared__ float  s_val[1024];
    __shared__ double s_sum[8];
    __shared__ double s_sq[8];

    if (threadIdx.x < K) {
        s_in[threadIdx.x] = x[(size_t)t * S + threadIdx.x];
    }
    __syncthreads();

    double sum = 0.0, sq = 0.0;
    for (int oc = threadIdx.x; oc < C_out; oc += blockDim.x) {
        const float *w_oc = w + (size_t)oc * K;
        float acc = b ? b[oc] : 0.0f;
        for (int k = 0; k < K; k++) {
            acc = fmaf(w_oc[k], s_in[k], acc);
        }
        s_val[oc] = acc;
        double v = (double)acc;
        sum += v;
        sq  += v * v;
    }

    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        sq  += __shfl_xor_sync(0xFFFFFFFFu, sq,  off);
    }
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double ts = 0.0, tq = 0.0;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) { ts += s_sum[k]; tq += s_sq[k]; }
        double mean = ts / (double)C_out;
        double var  = tq / (double)C_out - mean * mean;
        if (var < 0.0) var = 0.0;
        s_sum[0] = mean;
        s_sq[0]  = 1.0 / sqrt(var + (double)eps);
    }
    __syncthreads();

    float mean    = (float)s_sum[0];
    float inv_std = (float)s_sq[0];
    for (int oc = threadIdx.x; oc < C_out; oc += blockDim.x) {
        float v = (s_val[oc] - mean) * inv_std;
        if (ln_w) v *= ln_w[oc];
        if (ln_b) v += ln_b[oc];
        v = ph_gelu_exact(v);
        size_t off = (size_t)t * C_out + oc;
        if (out_f16) out_f16[off] = __float2half_rn(v);
        if (out_f32) out_f32[off] = v;
    }
}

/* Fused Bias + LayerNorm(C, eps) + exact GELU after Conv1..6 GEMM.
 * Grid: T_out, blockDim: 256. Supports C <= 1024. */
__global__ void k_ph_bias_ln_gelu(
    const float * __restrict__ x,       /* [T_out, C] */
    const float * __restrict__ conv_b,  /* [C] */
    const float * __restrict__ ln_w,    /* [C] */
    const float * __restrict__ ln_b,    /* [C] */
    __half      * __restrict__ out_f16, /* [T_out, C] or NULL */
    float       * __restrict__ out_f32, /* [T_out, C] or NULL */
    int C, float eps
) {
    int t = blockIdx.x;
    const float *xt = x + (size_t)t * C;

    __shared__ float  s_val[1024];
    __shared__ double s_sum[8];
    __shared__ double s_sq[8];

    double sum = 0.0, sq = 0.0;
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = xt[c] + (conv_b ? conv_b[c] : 0.0f);
        s_val[c] = v;
        double dv = (double)v;
        sum += dv;
        sq  += dv * dv;
    }

    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        sq  += __shfl_xor_sync(0xFFFFFFFFu, sq,  off);
    }
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double ts = 0.0, tq = 0.0;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) { ts += s_sum[k]; tq += s_sq[k]; }
        double mean = ts / (double)C;
        double var  = tq / (double)C - mean * mean;
        if (var < 0.0) var = 0.0;
        s_sum[0] = mean;
        s_sq[0]  = 1.0 / sqrt(var + (double)eps);
    }
    __syncthreads();

    float mean    = (float)s_sum[0];
    float inv_std = (float)s_sq[0];
    for (int c = threadIdx.x; c < C; c += blockDim.x) {
        float v = (s_val[c] - mean) * inv_std;
        if (ln_w) v *= ln_w[c];
        if (ln_b) v += ln_b[c];
        v = ph_gelu_exact(v);
        size_t off = (size_t)t * C + c;
        if (out_f16) out_f16[off] = __float2half_rn(v);
        if (out_f32) out_f32[off] = v;
    }
}

/* Standard LayerNorm on [T, D] FP32 -> FP32 (in-place safe). Grid: T, blockDim: 256. */
__global__ void k_ph_layernorm(
    float       * __restrict__ y,
    const float * __restrict__ x,
    const float * __restrict__ w,
    const float * __restrict__ b,
    int D, float eps
) {
    int t = blockIdx.x;
    const float *xt = x + (size_t)t * D;
    float       *yt = y + (size_t)t * D;

    double sum = 0.0, sq = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        double v = (double)xt[i];
        sum += v;
        sq  += v * v;
    }

    __shared__ double s_sum[8], s_sq[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
        sq  += __shfl_xor_sync(0xFFFFFFFFu, sq,  off);
    }
    if (lane == 0) { s_sum[wid] = sum; s_sq[wid] = sq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        double ts = 0.0, tq = 0.0;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) { ts += s_sum[k]; tq += s_sq[k]; }
        double mean = ts / (double)D;
        double var  = tq / (double)D - mean * mean;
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

/* Fast coalesced shared-memory grouped Conv1D for canonical wav2vec2 pos_conv_embed:
 *   G=16, C_g=64, K=128, pad=64, SamePadLayer (drop last frame), exact GELU + residual add.
 *   W layout: [G, K=128, C_g=64 (ic), C_g=64 (oc)] FP16.
 *   blockDim = (64, 4), grid = (ceil(T/16), G). */
__global__ void k_ph_pos_conv_fast(
    const float  * __restrict__ x,      /* [T, D] */
    const __half * __restrict__ pos_w,  /* [G, 128, 64, 64] */
    const float  * __restrict__ pos_b,  /* [D] */
    float        * __restrict__ out,    /* [T, D] */
    int T, int D
) {
    const int tile_t = blockIdx.x * 16;
    const int g      = blockIdx.y;
    const int oc     = threadIdx.x; /* 0..63 */
    const int ty     = threadIdx.y; /* 0..3 */
    const int tid    = ty * 64 + oc;

    __shared__ float s_x[143][64]; /* 16 + 128 - 1 = 143 frames x 64 channels = 36,608 B */

    for (int idx = tid; idx < 143 * 64; idx += 256) {
        int dt   = idx >> 6;
        int ic   = idx & 63;
        int t_in = tile_t + dt - 64;
        s_x[dt][ic] = (t_in >= 0 && t_in < T) ? x[(size_t)t_in * D + g * 64 + ic] : 0.0f;
    }
    __syncthreads();

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    const __half *wg = pos_w + (size_t)g * 128u * 64u * 64u;

    for (int k = 0; k < 128; k++) {
        const __half *wk  = wg + (size_t)k * 64u * 64u;
        const float  *sx0 = s_x[ty + 0  + k];
        const float  *sx1 = s_x[ty + 4  + k];
        const float  *sx2 = s_x[ty + 8  + k];
        const float  *sx3 = s_x[ty + 12 + k];
        #pragma unroll 4
        for (int ic = 0; ic < 64; ic++) {
            float w = __half2float(wk[ic * 64 + oc]);
            a0 = fmaf(w, sx0[ic], a0);
            a1 = fmaf(w, sx1[ic], a1);
            a2 = fmaf(w, sx2[ic], a2);
            a3 = fmaf(w, sx3[ic], a3);
        }
    }

    float bv = pos_b ? pos_b[g * 64 + oc] : 0.0f;
    int   ts[4] = { tile_t + ty, tile_t + ty + 4, tile_t + ty + 8, tile_t + ty + 12 };
    float as[4] = { a0, a1, a2, a3 };
    for (int j = 0; j < 4; j++) {
        int t = ts[j];
        if (t < T) {
            size_t off = (size_t)t * D + g * 64 + oc;
            out[off] = x[off] + ph_gelu_exact(as[j] + bv);
        }
    }
}

/* Generic grouped Conv1D pos_conv_embed fallback (for arbitrary synthetic test dims).
 * W layout: [G, K, C_g (ic), C_g (oc)] FP16.
 * Grid: (T, G), blockDim: C_g. */
__global__ void k_ph_pos_conv_generic(
    const float  * __restrict__ x,
    const __half * __restrict__ pos_w,
    const float  * __restrict__ pos_b,
    float        * __restrict__ out,
    int T, int D, int G, int K
) {
    int t   = blockIdx.x;
    int g   = blockIdx.y;
    int oc  = threadIdx.x;
    int c_g = D / G;
    if (t >= T || g >= G || oc >= c_g) return;

    int pad = K / 2;
    const __half *wg = pos_w + (size_t)g * (size_t)K * (size_t)c_g * (size_t)c_g;
    float acc = pos_b ? pos_b[g * c_g + oc] : 0.0f;
    for (int k = 0; k < K; k++) {
        int t_in = t + k - pad;
        if (t_in < 0 || t_in >= T) continue;
        const float  *xin = x + (size_t)t_in * D + g * c_g;
        const __half *wk  = wg + (size_t)k * (size_t)c_g * (size_t)c_g;
        for (int ic = 0; ic < c_g; ic++) {
            acc = fmaf(__half2float(wk[ic * c_g + oc]), xin[ic], acc);
        }
    }
    size_t off = (size_t)t * D + g * c_g + oc;
    out[off] = x[off] + ph_gelu_exact(acc);
}

/* Add bias[N] to Y[T, N] in-place */
__global__ void k_ph_add_bias(float * __restrict__ y, const float * __restrict__ bias, int T, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * (size_t)N;
    if (idx < tot) {
        y[idx] += bias[idx % (size_t)N];
    }
}

/* Elementwise exact GELU on [n] */
__global__ void k_ph_gelu(float * __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = ph_gelu_exact(x[i]);
}

/* On-the-fly Q8_0 -> FP16 dequantization (8 Q8_0 blocks / 256 threads per CTA) */
__global__ void k_ph_dequant_q8_to_f16(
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

__global__ void k_ph_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

/* Bidirectional Multi-Head Attention (FlashAttention online softmax, FP32):
 *   q, k, v: [T, n_heads * d_head]
 *   out:     [T, n_heads * d_head]
 * Grid: (T, n_heads), blockDim: d_head (<= 128). */
__global__ void k_ph_mha(
    const float * __restrict__ q_buf,
    const float * __restrict__ k_buf,
    const float * __restrict__ v_buf,
    float       * __restrict__ out_buf,
    int T, int n_heads, int d_head
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (t >= T || h >= n_heads || d >= d_head) return;

    int D = n_heads * d_head;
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

/* Per-frame Argmax over logits [T, V] -> out_ids [T]. Grid: T, blockDim: 128. */
__global__ void k_ph_argmax(
    const float * __restrict__ logits,
    int32_t     * __restrict__ out_ids,
    int T, int V
) {
    int t = blockIdx.x;
    if (t >= T) return;
    const float *row = logits + (size_t)t * V;

    float   best_v = -1.0e38f;
    int32_t best_i = 0;
    for (int v = threadIdx.x; v < V; v += blockDim.x) {
        float val = row[v];
        if (val > best_v || (val == best_v && v < best_i)) {
            best_v = val;
            best_i = v;
        }
    }

    __shared__ float   s_v[4];
    __shared__ int32_t s_i[4];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float   fv = s_v[0];
        int32_t fi = s_i[0];
        int nw = blockDim.x >> 5;
        for (int w = 1; w < nw; w++) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) {
                fv = s_v[w];
                fi = s_i[w];
            }
        }
        out_ids[t] = fi;
    }
}

/* ============================================================================
 * 5. Linear Dispatch & Scratch Management
 * ============================================================================ */

static int ph_linear(
    PhCtx *ctx, const PhWeight *w, const float *d_bias,
    const float *d_x, float *d_y, int T, int add_residual
) {
    int N = (int)w->rows;
    int K = (int)w->cols;

    const __half *d_w_f16 = NULL;
    if (w->is_q8) {
        uint32_t n_blocks = (uint32_t)(((size_t)N * (size_t)K) / 32u);
        uint32_t grid_dq  = (n_blocks + 7u) / 8u;
        k_ph_dequant_q8_to_f16<<<grid_dq, 256, 0, ctx->stream>>>(
            (const uint8_t *)w->d_ptr, ctx->d_deq_w, n_blocks
        );
        d_w_f16 = ctx->d_deq_w;
    } else {
        d_w_f16 = (const __half *)w->d_ptr;
    }

    size_t x_elems = (size_t)T * (size_t)K;
    int x_blks = (int)((x_elems + 255u) / 256u);
    k_ph_f32_to_f16<<<x_blks, 256, 0, ctx->stream>>>(d_x, ctx->d_x_h, x_elems);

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

    if (d_bias) {
        size_t tot = (size_t)T * (size_t)N;
        int blks = (int)((tot + 255u) / 256u);
        k_ph_add_bias<<<blks, 256, 0, ctx->stream>>>(d_y, d_bias, T, N);
    }
    return 0;
}

static void ph_free_scratch(PhCtx *ctx) {
    if (!ctx) return;
    if (ctx->d_pcm)        { cudaFree(ctx->d_pcm);        ctx->d_pcm = NULL; }
    if (ctx->d_norm_pcm)   { cudaFree(ctx->d_norm_pcm);   ctx->d_norm_pcm = NULL; }
    if (ctx->d_norm_stats) { cudaFree(ctx->d_norm_stats); ctx->d_norm_stats = NULL; }
    if (ctx->d_conv_h_a)   { cudaFree(ctx->d_conv_h_a);   ctx->d_conv_h_a = NULL; }
    if (ctx->d_conv_h_b)   { cudaFree(ctx->d_conv_h_b);   ctx->d_conv_h_b = NULL; }
    if (ctx->d_conv_f32)   { cudaFree(ctx->d_conv_f32);   ctx->d_conv_f32 = NULL; }
    if (ctx->d_feat_f32)   { cudaFree(ctx->d_feat_f32);   ctx->d_feat_f32 = NULL; }
    if (ctx->d_feat_ln)    { cudaFree(ctx->d_feat_ln);    ctx->d_feat_ln = NULL; }
    if (ctx->d_x)          { cudaFree(ctx->d_x);          ctx->d_x = NULL; }
    if (ctx->d_xn)         { cudaFree(ctx->d_xn);         ctx->d_xn = NULL; }
    if (ctx->d_q)          { cudaFree(ctx->d_q);          ctx->d_q = NULL; }
    if (ctx->d_k)          { cudaFree(ctx->d_k);          ctx->d_k = NULL; }
    if (ctx->d_v)          { cudaFree(ctx->d_v);          ctx->d_v = NULL; }
    if (ctx->d_attn)       { cudaFree(ctx->d_attn);       ctx->d_attn = NULL; }
    if (ctx->d_ff)         { cudaFree(ctx->d_ff);         ctx->d_ff = NULL; }
    if (ctx->d_x_h)        { cudaFree(ctx->d_x_h);        ctx->d_x_h = NULL; }
    if (ctx->d_logits)     { cudaFree(ctx->d_logits);     ctx->d_logits = NULL; }
    if (ctx->d_out_ids)    { cudaFree(ctx->d_out_ids);    ctx->d_out_ids = NULL; }

    ctx->vram_bytes -= ctx->scratch_vram_bytes;
    ctx->scratch_vram_bytes = 0;
    ctx->cap_samples = 0;
    ctx->cap_t0 = 0;
    ctx->cap_t1 = 0;
    ctx->cap_t_out = 0;
}

static int ph_compute_conv_lens(const PhCtx *ctx, int n_samples, int *lens_out) {
    int L = n_samples;
    for (int i = 0; i < ctx->n_conv; i++) {
        int k = ctx->conv_kernel[i];
        int s = ctx->conv_stride[i];
        if (L < k) return 0;
        L = (L - k) / s + 1;
        if (lens_out) lens_out[i] = L;
    }
    return L;
}

static int ph_ensure_scratch(PhCtx *ctx, int n_samples, int t0, int t1, int t_out) {
    if (n_samples <= ctx->cap_samples && t0 <= ctx->cap_t0 &&
        t1 <= ctx->cap_t1 && t_out <= ctx->cap_t_out) {
        return 0;
    }
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);
    ph_free_scratch(ctx);

    size_t acc = 0;
    int c0     = ctx->conv_dim[0];
    int c1     = (ctx->n_conv > 1) ? ctx->conv_dim[1] : c0;
    int c_last = ctx->conv_dim[ctx->n_conv - 1];
    int D      = ctx->d_model;
    int F      = ctx->n_ff;
    int V      = ctx->n_vocab;
    int max_df = (F > D) ? F : D;
    int t1_alloc = (t1 > 0) ? t1 : 1;

    if (ph_alloc_gpu((void **)&ctx->d_pcm,        (size_t)n_samples * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_norm_pcm,   (size_t)n_samples * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_norm_stats, (256u * 2u + 4u) * sizeof(double),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_conv_h_a,   (size_t)t0 * c0 * sizeof(__half),        &acc) ||
        ph_alloc_gpu((void **)&ctx->d_conv_h_b,   (size_t)t1_alloc * c1 * sizeof(__half),  &acc) ||
        ph_alloc_gpu((void **)&ctx->d_conv_f32,   (size_t)t1_alloc * c1 * sizeof(float),   &acc) ||
        ph_alloc_gpu((void **)&ctx->d_feat_f32,   (size_t)t_out * c_last * sizeof(float),  &acc) ||
        ph_alloc_gpu((void **)&ctx->d_feat_ln,    (size_t)t_out * c_last * sizeof(float),  &acc) ||
        ph_alloc_gpu((void **)&ctx->d_x,          (size_t)t_out * D * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_xn,         (size_t)t_out * D * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_q,          (size_t)t_out * D * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_k,          (size_t)t_out * D * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_v,          (size_t)t_out * D * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_attn,       (size_t)t_out * D * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_ff,         (size_t)t_out * F * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_x_h,        (size_t)t_out * max_df * sizeof(__half), &acc) ||
        ph_alloc_gpu((void **)&ctx->d_logits,     (size_t)t_out * V * sizeof(float),       &acc) ||
        ph_alloc_gpu((void **)&ctx->d_out_ids,    (size_t)t_out * sizeof(int32_t),         &acc)) {
        ctx->scratch_vram_bytes = acc;
        ctx->vram_bytes += acc;
        ph_free_scratch(ctx);
        return -1;
    }

    ctx->scratch_vram_bytes = acc;
    ctx->vram_bytes += acc;
    ctx->cap_samples = n_samples;
    ctx->cap_t0      = t0;
    ctx->cap_t1      = t1;
    ctx->cap_t_out   = t_out;
    return 0;
}

/* ============================================================================
 * 6. Lifecycle C ABI: open / load / unload / close / status
 * ============================================================================ */

static void ph_free_weight(PhWeight *w) {
    if (w && w->d_ptr) {
        cudaFree(w->d_ptr);
        w->d_ptr = NULL;
    }
}

extern "C" void *awzeal_phoneme_open(const char *path) {
    if (!path || !*path) return NULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < 32) {
        close(fd);
        return NULL;
    }
    void *mapped = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (mapped == MAP_FAILED) {
        close(fd);
        return NULL;
    }

    PhCtx *ctx = (PhCtx *)calloc(1, sizeof(PhCtx));
    if (!ctx) {
        munmap(mapped, (size_t)st.st_size);
        close(fd);
        return NULL;
    }
    ctx->fd        = fd;
    ctx->mmap_base = mapped;
    ctx->mmap_size = (size_t)st.st_size;

    /* Canonical wav2vec2-lv-60-espeak-cv-ft defaults (overridden by GGUF KV) */
    ctx->n_conv = 7;
    const int def_dim[7] = { 512, 512, 512, 512, 512, 512, 512 };
    const int def_k[7]   = { 10, 3, 3, 3, 3, 2, 2 };
    const int def_s[7]   = { 5, 2, 2, 2, 2, 2, 2 };
    for (int i = 0; i < 7; i++) {
        ctx->conv_dim[i]    = def_dim[i];
        ctx->conv_kernel[i] = def_k[i];
        ctx->conv_stride[i] = def_s[i];
    }
    ctx->d_model    = 1024;
    ctx->n_ff       = 4096;
    ctx->n_layers   = 24;
    ctx->n_heads    = 16;
    ctx->d_head     = 64;
    ctx->pos_kernel = 128;
    ctx->pos_groups = 16;
    ctx->n_vocab    = 392;
    ctx->eps        = 1e-5f;

    if (ph_parse_gguf(ctx) != 0) {
        munmap(mapped, (size_t)st.st_size);
        close(fd);
        free(ctx);
        return NULL;
    }
    return (void *)ctx;
}

extern "C" void awzeal_phoneme_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    PhCtx *c = (PhCtx *)ctx_ptr;
    if (c->stream) cudaStreamSynchronize(c->stream);

    ph_free_scratch(c);

    for (int i = 0; i < c->n_conv; i++) {
        if (c->convs[i].d_w)    { cudaFree(c->convs[i].d_w);    c->convs[i].d_w = NULL; }
        if (c->convs[i].d_b)    { cudaFree(c->convs[i].d_b);    c->convs[i].d_b = NULL; }
        if (c->convs[i].d_ln_w) { cudaFree(c->convs[i].d_ln_w); c->convs[i].d_ln_w = NULL; }
        if (c->convs[i].d_ln_b) { cudaFree(c->convs[i].d_ln_b); c->convs[i].d_ln_b = NULL; }
    }

    if (c->d_fp_ln_w) { cudaFree(c->d_fp_ln_w); c->d_fp_ln_w = NULL; }
    if (c->d_fp_ln_b) { cudaFree(c->d_fp_ln_b); c->d_fp_ln_b = NULL; }
    ph_free_weight(&c->fp_proj_w);
    if (c->d_fp_b)    { cudaFree(c->d_fp_b);    c->d_fp_b = NULL; }

    if (c->d_pos_w)   { cudaFree(c->d_pos_w);   c->d_pos_w = NULL; }
    if (c->d_pos_b)   { cudaFree(c->d_pos_b);   c->d_pos_b = NULL; }

    if (c->layers) {
        for (int l = 0; l < c->n_layers; l++) {
            PhEncLayer *L = &c->layers[l];
            if (L->d_ln1_w) cudaFree(L->d_ln1_w);
            if (L->d_ln1_b) cudaFree(L->d_ln1_b);
            ph_free_weight(&L->q_w);
            if (L->d_q_b)   cudaFree(L->d_q_b);
            ph_free_weight(&L->k_w);
            if (L->d_k_b)   cudaFree(L->d_k_b);
            ph_free_weight(&L->v_w);
            if (L->d_v_b)   cudaFree(L->d_v_b);
            ph_free_weight(&L->o_w);
            if (L->d_o_b)   cudaFree(L->d_o_b);
            if (L->d_ln2_w) cudaFree(L->d_ln2_w);
            if (L->d_ln2_b) cudaFree(L->d_ln2_b);
            ph_free_weight(&L->fc1_w);
            if (L->d_fc1_b) cudaFree(L->d_fc1_b);
            ph_free_weight(&L->fc2_w);
            if (L->d_fc2_b) cudaFree(L->d_fc2_b);
        }
        free(c->layers);
        c->layers = NULL;
    }

    if (c->d_enc_ln_w)  { cudaFree(c->d_enc_ln_w);  c->d_enc_ln_w = NULL; }
    if (c->d_enc_ln_b)  { cudaFree(c->d_enc_ln_b);  c->d_enc_ln_b = NULL; }
    ph_free_weight(&c->lm_head_w);
    if (c->d_lm_head_b) { cudaFree(c->d_lm_head_b); c->d_lm_head_b = NULL; }

    if (c->d_deq_w) { cudaFree(c->d_deq_w); c->d_deq_w = NULL; c->cap_deq_w = 0; }

    if (c->cublas) { cublasDestroy(c->cublas); c->cublas = NULL; }
    if (c->stream) { cudaStreamDestroy(c->stream); c->stream = NULL; }

    c->vram_bytes = 0;
    c->scratch_vram_bytes = 0;
    c->loaded = 0;
}

extern "C" int awzeal_phoneme_load(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    PhCtx *ctx = (PhCtx *)ctx_ptr;
    if (ctx->loaded) return 0;

    ctx->vram_bytes = 0;
    ctx->scratch_vram_bytes = 0;

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        awzeal_phoneme_unload(ctx);
        return -2;
    }
    cublasSetStream(ctx->cublas, ctx->stream);

    char nm[128];

    /* 1. Upload 7-layer CNN feature_extractor */
    for (int i = 0; i < ctx->n_conv; i++) {
        PhConvLayer *CL = &ctx->convs[i];
        CL->c_in   = (i == 0) ? 1 : ctx->conv_dim[i - 1];
        CL->c_out  = ctx->conv_dim[i];
        CL->kernel = ctx->conv_kernel[i];
        CL->stride = ctx->conv_stride[i];

        snprintf(nm, sizeof(nm), "feat_conv.%d.weight", i);
        if (i == 0) {
            float *dw = NULL;
            if (ph_upload_f32(ph_find(ctx, nm), &dw, &ctx->vram_bytes)) goto fail;
            CL->d_w = dw;
        } else {
            __half *dw = NULL;
            if (ph_upload_f16_raw(ph_find(ctx, nm), &dw, &ctx->vram_bytes)) goto fail;
            CL->d_w = dw;
        }
        snprintf(nm, sizeof(nm), "feat_conv.%d.bias", i);
        if (ph_upload_f32(ph_find(ctx, nm), &CL->d_b, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "feat_conv.%d.ln.weight", i);
        if (ph_upload_f32(ph_find(ctx, nm), &CL->d_ln_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "feat_conv.%d.ln.bias", i);
        if (ph_upload_f32(ph_find(ctx, nm), &CL->d_ln_b, &ctx->vram_bytes)) goto fail;
    }

    /* 2. Upload feature_projection */
    if (ph_upload_f32(ph_find(ctx, "feat_proj.ln.weight"), &ctx->d_fp_ln_w, &ctx->vram_bytes) ||
        ph_upload_f32(ph_find(ctx, "feat_proj.ln.bias"),   &ctx->d_fp_ln_b, &ctx->vram_bytes) ||
        ph_upload_weight(ph_find(ctx, "feat_proj.weight"), &ctx->fp_proj_w, &ctx->vram_bytes) ||
        ph_upload_f32(ph_find(ctx, "feat_proj.bias"),      &ctx->d_fp_b,    &ctx->vram_bytes)) {
        goto fail;
    }

    /* 3. Upload pre-folded pos_conv_embed */
    if (ph_upload_f16_raw(ph_find(ctx, "pos_conv.weight"), &ctx->d_pos_w, &ctx->vram_bytes) ||
        ph_upload_f32(ph_find(ctx, "pos_conv.bias"),       &ctx->d_pos_b, &ctx->vram_bytes)) {
        goto fail;
    }

    /* 4. Upload 24 Transformer encoder layers */
    ctx->layers = (PhEncLayer *)calloc((size_t)ctx->n_layers, sizeof(PhEncLayer));
    if (!ctx->layers) goto fail;

    for (int l = 0; l < ctx->n_layers; l++) {
        PhEncLayer *L = &ctx->layers[l];
        snprintf(nm, sizeof(nm), "enc.%d.ln1.weight", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_ln1_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "enc.%d.ln1.bias", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_ln1_b, &ctx->vram_bytes)) goto fail;

        snprintf(nm, sizeof(nm), "enc.%d.attn.q.weight", l);
        if (ph_upload_weight(ph_find(ctx, nm), &L->q_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "enc.%d.attn.q.bias", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_q_b, &ctx->vram_bytes)) goto fail;

        snprintf(nm, sizeof(nm), "enc.%d.attn.k.weight", l);
        if (ph_upload_weight(ph_find(ctx, nm), &L->k_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "enc.%d.attn.k.bias", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_k_b, &ctx->vram_bytes)) goto fail;

        snprintf(nm, sizeof(nm), "enc.%d.attn.v.weight", l);
        if (ph_upload_weight(ph_find(ctx, nm), &L->v_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "enc.%d.attn.v.bias", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_v_b, &ctx->vram_bytes)) goto fail;

        snprintf(nm, sizeof(nm), "enc.%d.attn.o.weight", l);
        if (ph_upload_weight(ph_find(ctx, nm), &L->o_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "enc.%d.attn.o.bias", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_o_b, &ctx->vram_bytes)) goto fail;

        snprintf(nm, sizeof(nm), "enc.%d.ln2.weight", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_ln2_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "enc.%d.ln2.bias", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_ln2_b, &ctx->vram_bytes)) goto fail;

        snprintf(nm, sizeof(nm), "enc.%d.ffn.fc1.weight", l);
        if (ph_upload_weight(ph_find(ctx, nm), &L->fc1_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "enc.%d.ffn.fc1.bias", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_fc1_b, &ctx->vram_bytes)) goto fail;

        snprintf(nm, sizeof(nm), "enc.%d.ffn.fc2.weight", l);
        if (ph_upload_weight(ph_find(ctx, nm), &L->fc2_w, &ctx->vram_bytes)) goto fail;
        snprintf(nm, sizeof(nm), "enc.%d.ffn.fc2.bias", l);
        if (ph_upload_f32(ph_find(ctx, nm), &L->d_fc2_b, &ctx->vram_bytes)) goto fail;
    }

    /* 5. Final encoder LayerNorm + lm_head */
    if (ph_upload_f32(ph_find(ctx, "enc.ln.weight"),     &ctx->d_enc_ln_w,  &ctx->vram_bytes) ||
        ph_upload_f32(ph_find(ctx, "enc.ln.bias"),       &ctx->d_enc_ln_b,  &ctx->vram_bytes) ||
        ph_upload_weight(ph_find(ctx, "lm_head.weight"), &ctx->lm_head_w,   &ctx->vram_bytes) ||
        ph_upload_f32(ph_find(ctx, "lm_head.bias"),      &ctx->d_lm_head_b, &ctx->vram_bytes)) {
        goto fail;
    }

    /* 6. Fixed dequant scratch for Q8_0 -> FP16 cuBLAS Tensor Core path */
    {
        size_t max_deq = (size_t)ctx->n_ff * (size_t)ctx->d_model;
        if ((size_t)ctx->d_model * (size_t)ctx->d_model > max_deq) {
            max_deq = (size_t)ctx->d_model * (size_t)ctx->d_model;
        }
        if ((size_t)ctx->n_vocab * (size_t)ctx->d_model > max_deq) {
            max_deq = (size_t)ctx->n_vocab * (size_t)ctx->d_model;
        }
        ctx->cap_deq_w = max_deq;
        if (ph_alloc_gpu((void **)&ctx->d_deq_w, max_deq * sizeof(__half), &ctx->vram_bytes)) {
            goto fail;
        }
    }

    ctx->loaded = 1;
    return 0;

fail:
    awzeal_phoneme_unload(ctx);
    return -3;
}

extern "C" size_t awzeal_phoneme_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    PhCtx *c = (PhCtx *)ctx_ptr;
    return c->loaded ? c->vram_bytes : 0;
}

extern "C" int awzeal_phoneme_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((PhCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" void awzeal_phoneme_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    PhCtx *c = (PhCtx *)ctx_ptr;
    awzeal_phoneme_unload(c);
    if (c->tensors) { free(c->tensors); c->tensors = NULL; }
    if (c->mmap_base && c->mmap_base != MAP_FAILED) {
        munmap(c->mmap_base, c->mmap_size);
        c->mmap_base = NULL;
    }
    if (c->fd >= 0) { close(c->fd); c->fd = -1; }
    free(c);
}

extern "C" int awzeal_phoneme_dims(
    void *ctx_ptr, int *out_hidden, int *out_layers, int *out_heads, int *out_vocab
) {
    if (!ctx_ptr) return -1;
    PhCtx *c = (PhCtx *)ctx_ptr;
    if (out_hidden) *out_hidden = c->d_model;
    if (out_layers) *out_layers = c->n_layers;
    if (out_heads)  *out_heads  = c->n_heads;
    if (out_vocab)  *out_vocab  = c->n_vocab;
    return 0;
}

/* ============================================================================
 * 7. Inference C ABI: Device-Pointer Zero-Copy + Host Wrapper
 * ============================================================================ */

extern "C" int awzeal_phoneme_infer_ids_dev(
    void        *ctx_ptr,
    const float *d_pcm_f32,
    int          n_samples,
    int32_t     *out_ids,
    int          max_frames
) {
    if (!ctx_ptr || !d_pcm_f32 || n_samples <= 0) return -1;
    PhCtx *ctx = (PhCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;

    int conv_lens[PH_MAX_CONV];
    int T = ph_compute_conv_lens(ctx, n_samples, conv_lens);
    if (T <= 0) return 0; /* Clip shorter than conv receptive field (400 samples) */

    int t0 = conv_lens[0];
    int t1 = (ctx->n_conv > 1) ? conv_lens[1] : t0;
    if (ph_ensure_scratch(ctx, n_samples, t0, t1, T) != 0) {
        return -3;
    }

    /* 1. Per-clip zero-mean unit-variance normalization (matches Wav2Vec2FeatureExtractor) */
    {
        int n_blks = (n_samples + 255) / 256;
        if (n_blks > 256) n_blks = 256;
        if (n_blks < 1)   n_blks = 1;
        double *d_partials = ctx->d_norm_stats;
        double *d_final    = ctx->d_norm_stats + 512;
        k_ph_norm_reduce1<<<n_blks, 256, 0, ctx->stream>>>(d_pcm_f32, d_partials, n_samples);
        k_ph_norm_reduce2<<<1, 256, 0, ctx->stream>>>(d_partials, d_final, n_blks, n_samples);
        int apply_blks = (n_samples + 255) / 256;
        k_ph_norm_apply<<<apply_blks, 256, 0, ctx->stream>>>(d_pcm_f32, d_final, ctx->d_norm_pcm, n_samples);
    }

    /* 2. 7-layer CNN feature_extractor */
    {
        PhConvLayer *C0 = &ctx->convs[0];
        __half *conv0_h = (ctx->n_conv > 1) ? ctx->d_conv_h_a : NULL;
        float  *conv0_f = (ctx->n_conv > 1) ? NULL : ctx->d_feat_f32;
        k_ph_conv0_ln_gelu<<<conv_lens[0], 256, 0, ctx->stream>>>(
            ctx->d_norm_pcm,
            (const float *)C0->d_w, C0->d_b, C0->d_ln_w, C0->d_ln_b,
            conv0_h, conv0_f,
            C0->c_out, C0->kernel, C0->stride, ctx->eps
        );

        __half *cur_in = ctx->d_conv_h_a;
        __half *cur_alt = ctx->d_conv_h_b;
        for (int i = 1; i < ctx->n_conv; i++) {
            PhConvLayer *CL = &ctx->convs[i];
            int T_out = conv_lens[i];
            int C_in  = CL->c_in;
            int C_out = CL->c_out;
            int K     = CL->kernel;
            int S     = CL->stride;
            const __half *w_base = (const __half *)CL->d_w;

            /* Zero-im2col tap-wise FP16 Tensor Core GEMM with FP32 accumulation */
            for (int ki = 0; ki < K; ki++) {
                float alpha = 1.0f;
                float beta  = (ki == 0) ? 0.0f : 1.0f;
                const __half *w_tap = w_base + (size_t)ki * (size_t)C_out * (size_t)C_in;
                const __half *x_tap = cur_in + (size_t)ki * (size_t)C_in;
                cublasStatus_t st = cublasGemmEx(
                    ctx->cublas,
                    CUBLAS_OP_T, CUBLAS_OP_N,
                    C_out, T_out, C_in,
                    &alpha,
                    w_tap, CUDA_R_16F, C_in,
                    x_tap, CUDA_R_16F, S * C_in,
                    &beta,
                    ctx->d_conv_f32, CUDA_R_32F, C_out,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                if (st != CUBLAS_STATUS_SUCCESS) return -4;
            }

            int is_last = (i == ctx->n_conv - 1);
            k_ph_bias_ln_gelu<<<T_out, 256, 0, ctx->stream>>>(
                ctx->d_conv_f32, CL->d_b, CL->d_ln_w, CL->d_ln_b,
                is_last ? NULL : cur_alt,
                is_last ? ctx->d_feat_f32 : NULL,
                C_out, ctx->eps
            );

            __half *tmp = cur_in;
            cur_in = cur_alt;
            cur_alt = tmp;
        }
    }

    int D = ctx->d_model;
    int F = ctx->n_ff;
    int V = ctx->n_vocab;
    int C_last = ctx->conv_dim[ctx->n_conv - 1];

    /* 3. feature_projection: LayerNorm(512) -> Linear(512 -> 1024) */
    k_ph_layernorm<<<T, 256, 0, ctx->stream>>>(
        ctx->d_feat_ln, ctx->d_feat_f32, ctx->d_fp_ln_w, ctx->d_fp_ln_b, C_last, ctx->eps
    );
    if (ph_linear(ctx, &ctx->fp_proj_w, ctx->d_fp_b, ctx->d_feat_ln, ctx->d_x, T, 0)) {
        return -5;
    }

    /* 4. encoder.pos_conv_embed -> SamePad -> exact GELU -> residual add (d_x -> d_xn) */
    {
        int c_g = D / ctx->pos_groups;
        if (c_g == 64 && ctx->pos_kernel == 128 && (ctx->pos_groups * 64 == D)) {
            dim3 block(64, 4);
            dim3 grid((T + 15) / 16, ctx->pos_groups);
            k_ph_pos_conv_fast<<<grid, block, 0, ctx->stream>>>(
                ctx->d_x, ctx->d_pos_w, ctx->d_pos_b, ctx->d_xn, T, D
            );
        } else {
            dim3 grid(T, ctx->pos_groups);
            k_ph_pos_conv_generic<<<grid, c_g, 0, ctx->stream>>>(
                ctx->d_x, ctx->d_pos_w, ctx->d_pos_b, ctx->d_xn,
                T, D, ctx->pos_groups, ctx->pos_kernel
            );
        }
        /* Swap d_x <-> d_xn so hidden states continue in d_x */
        float *tmp = ctx->d_x;
        ctx->d_x = ctx->d_xn;
        ctx->d_xn = tmp;
    }

    /* 5. 24 Pre-LN Transformer Encoder Layers */
    {
        dim3 g_mha(T, ctx->n_heads);
        size_t ff_elems = (size_t)T * (size_t)F;
        int gelu_blks = (int)((ff_elems + 255u) / 256u);

        for (int l = 0; l < ctx->n_layers; l++) {
            PhEncLayer *L = &ctx->layers[l];
            k_ph_layernorm<<<T, 256, 0, ctx->stream>>>(
                ctx->d_xn, ctx->d_x, L->d_ln1_w, L->d_ln1_b, D, ctx->eps
            );
            if (ph_linear(ctx, &L->q_w, L->d_q_b, ctx->d_xn, ctx->d_q, T, 0)) return -6;
            if (ph_linear(ctx, &L->k_w, L->d_k_b, ctx->d_xn, ctx->d_k, T, 0)) return -6;
            if (ph_linear(ctx, &L->v_w, L->d_v_b, ctx->d_xn, ctx->d_v, T, 0)) return -6;

            k_ph_mha<<<g_mha, ctx->d_head, 0, ctx->stream>>>(
                ctx->d_q, ctx->d_k, ctx->d_v, ctx->d_attn, T, ctx->n_heads, ctx->d_head
            );
            if (ph_linear(ctx, &L->o_w, L->d_o_b, ctx->d_attn, ctx->d_x, T, 1)) return -7;

            k_ph_layernorm<<<T, 256, 0, ctx->stream>>>(
                ctx->d_xn, ctx->d_x, L->d_ln2_w, L->d_ln2_b, D, ctx->eps
            );
            if (ph_linear(ctx, &L->fc1_w, L->d_fc1_b, ctx->d_xn, ctx->d_ff, T, 0)) return -8;
            k_ph_gelu<<<gelu_blks, 256, 0, ctx->stream>>>(ctx->d_ff, ff_elems);
            if (ph_linear(ctx, &L->fc2_w, L->d_fc2_b, ctx->d_ff, ctx->d_x, T, 1)) return -9;
        }
    }

    /* 6. Final encoder.layer_norm -> lm_head -> GPU argmax */
    k_ph_layernorm<<<T, 256, 0, ctx->stream>>>(
        ctx->d_xn, ctx->d_x, ctx->d_enc_ln_w, ctx->d_enc_ln_b, D, ctx->eps
    );
    if (ph_linear(ctx, &ctx->lm_head_w, ctx->d_lm_head_b, ctx->d_xn, ctx->d_logits, T, 0)) {
        return -10;
    }
    k_ph_argmax<<<T, 128, 0, ctx->stream>>>(ctx->d_logits, ctx->d_out_ids, T, V);

    int n_copy = T;
    if (max_frames > 0 && n_copy > max_frames) n_copy = max_frames;
    if (out_ids && n_copy > 0) {
        cudaMemcpyAsync(
            out_ids, ctx->d_out_ids,
            (size_t)n_copy * sizeof(int32_t),
            cudaMemcpyDeviceToHost, ctx->stream
        );
    }

    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -11;
    return n_copy;
}

extern "C" int awzeal_phoneme_infer_ids(
    void        *ctx_ptr,
    const float *pcm_f32,
    int          n_samples,
    int32_t     *out_ids,
    int          max_frames
) {
    if (!ctx_ptr || !pcm_f32 || n_samples <= 0) return -1;
    PhCtx *ctx = (PhCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;

    int conv_lens[PH_MAX_CONV];
    int T = ph_compute_conv_lens(ctx, n_samples, conv_lens);
    if (T <= 0) return 0;

    int t0 = conv_lens[0];
    int t1 = (ctx->n_conv > 1) ? conv_lens[1] : t0;
    if (ph_ensure_scratch(ctx, n_samples, t0, t1, T) != 0) {
        return -3;
    }

    cudaMemcpyAsync(
        ctx->d_pcm, pcm_f32,
        (size_t)n_samples * sizeof(float),
        cudaMemcpyHostToDevice, ctx->stream
    );
    return awzeal_phoneme_infer_ids_dev(ctx_ptr, ctx->d_pcm, n_samples, out_ids, max_frames);
}
