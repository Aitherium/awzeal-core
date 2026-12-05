/* awzeal_chatterbox_t3.cu -- Plane 1 Native CUDA Chatterbox-Turbo T3 Engine
 * (ResembleAI/chatterbox-turbo GPT-2 Medium 24L autoregressive speech-token decoder)
 * for awzeal (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + cuBLAS + POSIX mmap.
 *   - Zero PyTorch, zero transformers, zero extra CUDA context, zero DB/secret code.
 *
 * Exact T3 Turbo architecture (GPT2_MEDIUM_CONFIG):
 *   - cond_enc.spkr_enc: Linear(256 -> 1024, bias=True)
 *   - text_emb: Embedding(50276, 1024) [Q8_0]
 *   - speech_emb: Embedding(6563, 1024) [F16]
 *   - tfmr.wpe: Embedding(8196, 1024) [F16]
 *   - 24 Pre-LN GPT-2 blocks (D=1024, H=16, d_head=64, F=4096, eps=1e-5, gelu_new)
 *     - Prefill: Q8_0 -> F16 dequant + cuBLAS FP16 Tensor Core GEMM (FP32 accumulate)
 *     - Decode (T=1): Fused warp-per-row Q8_0 GEMV directly from VRAM (~0.3 ms/tok on 5090)
 *   - ln_f: LayerNorm(1024, eps=1e-5)
 *   - speech_head: Linear(1024 -> 6563, bias=True) [F16]
 *   - Deterministic sampling: Temperature -> Top-K -> Top-P -> RepetitionPenalty -> SplitMix64
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     src/cuda/awzeal_chatterbox_t3.cu -lcublas \
 *     -o build/libawzeal_chatterbox_t3.so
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
 * 0. Constants, GGUF Types & Host Helpers
 * ============================================================================ */

#define T3_GGUF_MAGIC 0x46554747u /* "GGUF" */

enum T3GgmlType {
    T3_TYPE_F32  = 0,
    T3_TYPE_F16  = 1,
    T3_TYPE_Q8_0 = 8
};

enum T3GgufValType {
    T3_GT_UINT8   = 0,
    T3_GT_INT8    = 1,
    T3_GT_UINT16  = 2,
    T3_GT_INT16   = 3,
    T3_GT_UINT32  = 4,
    T3_GT_INT32   = 5,
    T3_GT_FLOAT32 = 6,
    T3_GT_BOOL    = 7,
    T3_GT_STRING  = 8,
    T3_GT_ARRAY   = 9,
    T3_GT_UINT64  = 10,
    T3_GT_INT64   = 11,
    T3_GT_FLOAT64 = 12
};

static inline float t3_f16_to_f32_host(uint16_t h) {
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

static inline uint16_t t3_f32_to_f16_host(float f) {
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

struct T3TensorDesc {
    char           name[128];
    uint32_t       n_dims;
    uint64_t       ne[4];
    uint32_t       type;
    const uint8_t *data;
    size_t         nbytes;
};

struct T3Weight {
    void    *d_ptr; /* Q8_0 bytes if is_q8, else __half* [rows, cols] */
    uint32_t rows;  /* N_out */
    uint32_t cols;  /* K_in */
    int      is_q8;
};

struct T3Layer {
    float   *d_ln1_w;
    float   *d_ln1_b;
    T3Weight qkv_w;   /* [3*D, D] */
    float   *d_qkv_b; /* [3*D] */
    T3Weight o_w;     /* [D, D] */
    float   *d_o_b;   /* [D] */

    float   *d_ln2_w;
    float   *d_ln2_b;
    T3Weight up_w;    /* [F, D] */
    float   *d_up_b;  /* [F] */
    T3Weight down_w;  /* [D, F] */
    float   *d_down_b;/* [D] */
};

struct T3Ctx {
    /* POSIX mmap backing store & GGUF index */
    int           fd;
    void         *mmap_base;
    size_t        mmap_size;
    T3TensorDesc *tensors;
    size_t        n_tensors;

    /* Hyperparameters */
    int   d_model;
    int   n_ff;
    int   n_layers;
    int   n_heads;
    int   d_head;
    int   speaker_dim;
    int   text_vocab;
    int   speech_vocab;
    int   max_pos;
    int   start_speech_token;
    int   stop_speech_token;
    float eps;

    /* GPU state */
    int            loaded;
    cudaStream_t   stream;
    cublasHandle_t cublas;
    size_t         vram_bytes;
    size_t         scratch_vram_bytes;

    /* Weights on GPU */
    __half  *d_spkr_w;      /* [D, speaker_dim] */
    float   *d_spkr_b;      /* [D] */
    T3Weight text_emb_w;    /* [text_vocab, D] Q8_0 or F16 */
    __half  *d_speech_emb;  /* [speech_vocab, D] */
    __half  *d_wpe;         /* [max_pos, D] */
    T3Layer *layers;
    float   *d_ln_f_w;      /* [D] */
    float   *d_ln_f_b;      /* [D] */
    T3Weight speech_head_w; /* [speech_vocab, D] F16 */
    float   *d_speech_head_b; /* [speech_vocab] */

    /* Dynamic scratch & KV cache on GPU */
    int     kv_cap;         /* allocated sequence length capacity */
    int     prefill_cap;    /* allocated prefill token capacity */
    __half *d_k_cache;      /* [n_layers, kv_cap, D] */
    __half *d_v_cache;      /* [n_layers, kv_cap, D] */

    float  *d_spkr_in;      /* [speaker_dim] */
    float  *d_spkr_proj;    /* [D] */
    int32_t *d_cond_toks;   /* [prefill_cap] */
    int32_t *d_text_toks;   /* [prefill_cap] */

    float  *d_x;            /* [prefill_cap, D] */
    float  *d_xn;           /* [prefill_cap, D] */
    float  *d_qkv;          /* [prefill_cap, 3*D] */
    float  *d_attn;         /* [prefill_cap, D] */
    float  *d_ff;           /* [prefill_cap, F] */
    float  *d_logits;       /* [speech_vocab] */

    __half *d_deq_w;        /* [max_w_elems] for Q8_0 prefill GEMM */
    __half *d_x_h;          /* [prefill_cap * max(D, F)] */

    /* CUDA Graph decode state (2 ints: [0]=cur_tok, [1]=pos) */
    int32_t        *d_step_args;
    cudaGraphExec_t decode_graph_exec;
    int             decode_graph_ready;

    /* Reusable host sampling scratch */
    float   *h_logits;
    int32_t *h_idx;
    uint8_t *h_seen;
};

/* ============================================================================
 * 2. GGUF v3 Parser
 * ============================================================================ */

struct T3Cursor {
    const uint8_t *base;
    size_t         size;
    size_t         pos;
};

static int cur_read(T3Cursor *c, void *dst, size_t n) {
    if (c->pos + n > c->size) return -1;
    memcpy(dst, c->base + c->pos, n);
    c->pos += n;
    return 0;
}
static int cur_u32(T3Cursor *c, uint32_t *v) { return cur_read(c, v, 4); }
static int cur_u64(T3Cursor *c, uint64_t *v) { return cur_read(c, v, 8); }
static int cur_f32(T3Cursor *c, float *v)    { return cur_read(c, v, 4); }

static int cur_str(T3Cursor *c, char *buf, size_t cap) {
    uint64_t len = 0;
    if (cur_u64(c, &len) != 0) return -1;
    if (c->pos + len > c->size) return -1;
    if (buf && cap > 0) {
        size_t cp = (len < cap - 1) ? (size_t)len : (cap - 1);
        memcpy(buf, c->base + c->pos, cp);
        buf[cp] = '\0';
    }
    c->pos += (size_t)len;
    return 0;
}

static int cur_skip_val(T3Cursor *c, uint32_t vt) {
    switch (vt) {
        case T3_GT_UINT8: case T3_GT_INT8: case T3_GT_BOOL:
            if (c->pos + 1 > c->size) return -1; c->pos += 1; return 0;
        case T3_GT_UINT16: case T3_GT_INT16:
            if (c->pos + 2 > c->size) return -1; c->pos += 2; return 0;
        case T3_GT_UINT32: case T3_GT_INT32: case T3_GT_FLOAT32:
            if (c->pos + 4 > c->size) return -1; c->pos += 4; return 0;
        case T3_GT_UINT64: case T3_GT_INT64: case T3_GT_FLOAT64:
            if (c->pos + 8 > c->size) return -1; c->pos += 8; return 0;
        case T3_GT_STRING:
            return cur_str(c, NULL, 0);
        case T3_GT_ARRAY: {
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

static size_t t3_calc_nbytes(uint32_t type, uint64_t nelem) {
    switch (type) {
        case T3_TYPE_F32:  return (size_t)nelem * 4u;
        case T3_TYPE_F16:  return (size_t)nelem * 2u;
        case T3_TYPE_Q8_0: return (size_t)((nelem / 32u) * 34u);
        default:           return 0;
    }
}

static const T3TensorDesc *t3_find_tensor(const T3Ctx *ctx, const char *name) {
    for (size_t i = 0; i < ctx->n_tensors; i++) {
        if (strcmp(ctx->tensors[i].name, name) == 0) return &ctx->tensors[i];
    }
    return NULL;
}

static int t3_parse_gguf(T3Ctx *ctx) {
    T3Cursor cur = { (const uint8_t *)ctx->mmap_base, ctx->mmap_size, 0 };
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (cur_u32(&cur, &magic) != 0 || magic != T3_GGUF_MAGIC) return -1;
    if (cur_u32(&cur, &version) != 0 || version < 2 || version > 3) return -2;
    if (cur_u64(&cur, &n_tensors) != 0 || cur_u64(&cur, &n_kv) != 0) return -3;

    uint32_t alignment = 32;
    ctx->d_model = 1024;
    ctx->n_ff = 4096;
    ctx->n_layers = 24;
    ctx->n_heads = 16;
    ctx->speaker_dim = 256;
    ctx->text_vocab = 50276;
    ctx->speech_vocab = 6563;
    ctx->max_pos = 8196;
    ctx->start_speech_token = 6561;
    ctx->stop_speech_token = 6562;
    ctx->eps = 1e-5f;

    char key[128];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vt = 0;
        if (cur_str(&cur, key, sizeof(key)) != 0 || cur_u32(&cur, &vt) != 0) return -4;
        if (strcmp(key, "general.alignment") == 0 && vt == T3_GT_UINT32) {
            cur_u32(&cur, &alignment);
        } else if (strcmp(key, "t3.d_model") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->d_model = (int)v;
        } else if (strcmp(key, "t3.n_ff") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->n_ff = (int)v;
        } else if (strcmp(key, "t3.n_layers") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->n_layers = (int)v;
        } else if (strcmp(key, "t3.n_heads") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->n_heads = (int)v;
        } else if (strcmp(key, "t3.speaker_dim") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->speaker_dim = (int)v;
        } else if (strcmp(key, "t3.text_vocab") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->text_vocab = (int)v;
        } else if (strcmp(key, "t3.speech_vocab") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->speech_vocab = (int)v;
        } else if (strcmp(key, "t3.max_pos") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->max_pos = (int)v;
        } else if (strcmp(key, "t3.start_speech_token") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->start_speech_token = (int)v;
        } else if (strcmp(key, "t3.stop_speech_token") == 0 && vt == T3_GT_UINT32) {
            uint32_t v; cur_u32(&cur, &v); ctx->stop_speech_token = (int)v;
        } else if (strcmp(key, "t3.eps") == 0 && vt == T3_GT_FLOAT32) {
            cur_f32(&cur, &ctx->eps);
        } else {
            if (cur_skip_val(&cur, vt) != 0) return -4;
        }
    }

    if (ctx->d_model <= 0 || ctx->n_heads <= 0 || ctx->n_layers <= 0) return -5;
    ctx->d_head = ctx->d_model / ctx->n_heads;

    T3TensorDesc *ts = (T3TensorDesc *)calloc((size_t)n_tensors, sizeof(T3TensorDesc));
    uint64_t *offs = (uint64_t *)calloc((size_t)n_tensors, sizeof(uint64_t));
    if (!ts || !offs) { free(ts); free(offs); return -6; }

    for (uint64_t i = 0; i < n_tensors; i++) {
        T3TensorDesc *td = &ts[i];
        if (cur_str(&cur, td->name, sizeof(td->name)) != 0 ||
            cur_u32(&cur, &td->n_dims) != 0 || td->n_dims > 4) {
            free(offs); free(ts); return -7;
        }
        uint64_t nelem = 1;
        for (uint32_t d = 0; d < td->n_dims; d++) {
            if (cur_u64(&cur, &td->ne[d]) != 0) { free(offs); free(ts); return -7; }
            nelem *= td->ne[d];
        }
        if (cur_u32(&cur, &td->type) != 0 || cur_u64(&cur, &offs[i]) != 0) {
            free(offs); free(ts); return -7;
        }
        td->nbytes = t3_calc_nbytes(td->type, nelem);
    }

    size_t data_base = ((cur.pos + (size_t)alignment - 1u) / (size_t)alignment) * (size_t)alignment;
    for (uint64_t i = 0; i < n_tensors; i++) {
        size_t off = data_base + (size_t)offs[i];
        if (off + ts[i].nbytes > cur.size) { free(offs); free(ts); return -8; }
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

static int t3_alloc_gpu(void **ptr, size_t bytes, size_t *vram_acc) {
    if (cudaMalloc(ptr, bytes) != cudaSuccess) return -1;
    *vram_acc += bytes;
    return 0;
}

static int t3_upload_f32(const T3TensorDesc *td, float **d_out, size_t *vram_acc) {
    if (!td || !td->data) return -1;
    uint64_t nelem = 1;
    for (uint32_t i = 0; i < td->n_dims; i++) nelem *= td->ne[i];
    size_t bytes = (size_t)nelem * sizeof(float);
    float *h = NULL;
    int must_free = 0;
    if (td->type == T3_TYPE_F32) {
        h = (float *)td->data;
    } else if (td->type == T3_TYPE_F16) {
        h = (float *)malloc(bytes);
        if (!h) return -2;
        must_free = 1;
        const uint16_t *src = (const uint16_t *)td->data;
        for (uint64_t i = 0; i < nelem; i++) h[i] = t3_f16_to_f32_host(src[i]);
    } else {
        return -3;
    }
    if (cudaMalloc(d_out, bytes) != cudaSuccess) { if (must_free) free(h); return -4; }
    cudaError_t ce = cudaMemcpy(*d_out, h, bytes, cudaMemcpyHostToDevice);
    if (must_free) free(h);
    if (ce != cudaSuccess) return -5;
    *vram_acc += bytes;
    return 0;
}

static int t3_upload_f16(const T3TensorDesc *td, __half **d_out, size_t *vram_acc) {
    if (!td || !td->data) return -1;
    uint64_t nelem = 1;
    for (uint32_t i = 0; i < td->n_dims; i++) nelem *= td->ne[i];
    size_t bytes = (size_t)nelem * sizeof(uint16_t);
    uint16_t *h = NULL;
    int must_free = 0;
    if (td->type == T3_TYPE_F16) {
        h = (uint16_t *)td->data;
    } else if (td->type == T3_TYPE_F32) {
        h = (uint16_t *)malloc(bytes);
        if (!h) return -2;
        must_free = 1;
        const float *src = (const float *)td->data;
        for (uint64_t i = 0; i < nelem; i++) h[i] = t3_f32_to_f16_host(src[i]);
    } else {
        return -3;
    }
    if (cudaMalloc(d_out, bytes) != cudaSuccess) { if (must_free) free(h); return -4; }
    cudaError_t ce = cudaMemcpy(*d_out, h, bytes, cudaMemcpyHostToDevice);
    if (must_free) free(h);
    if (ce != cudaSuccess) return -5;
    *vram_acc += bytes;
    return 0;
}

static int t3_upload_weight(const T3TensorDesc *td, T3Weight *out, size_t *vram_acc) {
    if (!td || !td->data || td->n_dims < 2) return -1;
    out->cols = (uint32_t)td->ne[0]; /* K_in */
    out->rows = (uint32_t)td->ne[1]; /* N_out */
    if (td->type == T3_TYPE_Q8_0) {
        out->is_q8 = 1;
        if (cudaMalloc(&out->d_ptr, td->nbytes) != cudaSuccess) return -2;
        if (cudaMemcpy(out->d_ptr, td->data, td->nbytes, cudaMemcpyHostToDevice) != cudaSuccess) return -3;
        *vram_acc += td->nbytes;
        return 0;
    }
    out->is_q8 = 0;
    __half *d_h = NULL;
    int rc = t3_upload_f16(td, &d_h, vram_acc);
    if (rc != 0) return rc;
    out->d_ptr = d_h;
    return 0;
}

/* ============================================================================
 * 4. CUDA Kernels (Exact GPT-2 Medium / T3 Turbo Math)
 * ============================================================================ */

/* spkr_proj[d] = dot(spkr_w[d, :], spkr_in[:]) + spkr_b[d]. Grid: (D+3)/4, block: 128 */
__global__ void k_t3_spkr_proj(
    const __half * __restrict__ w,   /* [D, spkr_dim] */
    const float  * __restrict__ b,   /* [D] */
    const float  * __restrict__ in,  /* [spkr_dim] */
    float        * __restrict__ out, /* [D] */
    int D, int spkr_dim
) {
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= D) return;
    const __half *wrow = w + (size_t)row * spkr_dim;
    float acc = 0.0f;
    for (int k = lane; k < spkr_dim; k += 32) {
        acc += __half2float(wrow[k]) * in[k];
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) out[row] = acc + b[row];
}

/* Build prefill embeddings: [spkr_proj, speech_emb(cond), text_emb(text), speech_emb(start)] + wpe[t].
 * Grid: L_prefill, blockDim: 256. */
__global__ void k_t3_prefill_embeds(
    const float   * __restrict__ spkr_proj,  /* [D] */
    const int32_t * __restrict__ cond_toks,  /* [n_cond] */
    int n_cond,
    const int32_t * __restrict__ text_toks,  /* [n_text] */
    int n_text,
    int start_speech_tok,
    const void    * __restrict__ text_emb_ptr,
    int text_emb_is_q8,
    int text_vocab,
    const __half  * __restrict__ speech_emb, /* [speech_vocab, D] */
    int speech_vocab,
    const __half  * __restrict__ wpe,        /* [max_pos, D] */
    float         * __restrict__ out_x,      /* [L_prefill, D] */
    int D
) {
    int t = blockIdx.x;
    int L = 1 + n_cond + n_text + 1;
    if (t >= L) return;

    const __half *wpe_row = wpe + (size_t)t * D;
    float *dst = out_x + (size_t)t * D;

    if (t == 0) {
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = spkr_proj[d] + __half2float(wpe_row[d]);
        }
    } else if (t <= n_cond) {
        int tok = cond_toks[t - 1];
        if (tok < 0 || tok >= speech_vocab) tok = 0;
        const __half *erow = speech_emb + (size_t)tok * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = __half2float(erow[d]) + __half2float(wpe_row[d]);
        }
    } else if (t < 1 + n_cond + n_text) {
        int tok = text_toks[t - 1 - n_cond];
        if (tok < 0 || tok >= text_vocab) tok = 0;
        if (text_emb_is_q8) {
            int blocks_per_row = D / 32;
            const uint8_t *row_q8 = (const uint8_t *)text_emb_ptr + (size_t)tok * blocks_per_row * 34u;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                int blk = d >> 5;
                int lane = d & 31;
                const uint8_t *bp = row_q8 + (size_t)blk * 34u;
                uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
                float sc = __half2float(__ushort_as_half(d_bits));
                int8_t q = (int8_t)bp[2 + lane];
                dst[d] = sc * (float)q + __half2float(wpe_row[d]);
            }
        } else {
            const __half *erow = (const __half *)text_emb_ptr + (size_t)tok * D;
            for (int d = threadIdx.x; d < D; d += blockDim.x) {
                dst[d] = __half2float(erow[d]) + __half2float(wpe_row[d]);
            }
        }
    } else {
        int tok = start_speech_tok;
        if (tok < 0 || tok >= speech_vocab) tok = 0;
        const __half *erow = speech_emb + (size_t)tok * D;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            dst[d] = __half2float(erow[d]) + __half2float(wpe_row[d]);
        }
    }
}

/* Single decode-step embedding reading (tok, pos) from device step_args[2]. Grid: 1, blockDim: 256. */
__global__ void k_t3_decode_embed(
    const int32_t * __restrict__ step_args,
    int speech_vocab, int max_pos,
    const __half * __restrict__ speech_emb,
    const __half * __restrict__ wpe,
    float        * __restrict__ out_x,
    int D
) {
    int tok = step_args[0];
    int pos = step_args[1];
    if (tok < 0 || tok >= speech_vocab) tok = 0;
    if (pos < 0) pos = 0;
    if (pos >= max_pos) pos = max_pos - 1;
    const __half *erow = speech_emb + (size_t)tok * D;
    const __half *prow = wpe + (size_t)pos * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        out_x[d] = __half2float(erow[d]) + __half2float(prow[d]);
    }
}

/* Row-wise LayerNorm(D, eps) in FP32 with double-precision variance. Grid: T, blockDim: 256. */
__global__ void k_t3_layernorm(
    float       * __restrict__ dst,
    const float * __restrict__ src,
    const float * __restrict__ w,
    const float * __restrict__ b,
    int D, float eps
) {
    int t = blockIdx.x;
    const float *in = src + (size_t)t * D;
    float *out = dst + (size_t)t * D;

    double s = 0.0, q = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        double v = (double)in[i];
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
        for (int k = 0; k < (blockDim.x >> 5); k++) { ts += sh_s[k]; tq += sh_q[k]; }
        double mean = ts / (double)D;
        double var  = tq / (double)D - mean * mean;
        if (var < 0.0) var = 0.0;
        sh_s[0] = mean;
        sh_q[0] = 1.0 / sqrt(var + (double)eps);
    }
    __syncthreads();
    float mean = (float)sh_s[0];
    float inv  = (float)sh_q[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        out[i] = (in[i] - mean) * inv * w[i] + b[i];
    }
}

/* Exact HuggingFace GPT-2 gelu_new: 0.5*x*(1 + tanh(sqrt(2/pi)*(x + 0.044715*x^3))) */
__global__ void k_t3_gelu_new(float * __restrict__ x, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = x[i];
        float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[i] = 0.5f * v * (1.0f + tanhf(c));
    }
}

__global__ void k_t3_add_bias(float * __restrict__ y, const float * __restrict__ b, int T, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * (size_t)N;
    if (idx < tot) y[idx] += b[idx % (size_t)N];
}

__global__ void k_t3_dequant_q8_to_f16(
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

__global__ void k_t3_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

/* Fused T=1 Q8_0 GEMV (L1/L2 cached x, zero shared-mem occupancy limit, 8 warps/CTA). */
__global__ void k_t3_gemv_q8(
    const uint8_t * __restrict__ w_q8,
    const float   * __restrict__ bias,
    const float   * __restrict__ x,
    float         * __restrict__ y,
    int N, int K, int add_residual
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= N) return;

    int n_blocks = K >> 5;
    const uint8_t *row_ptr = w_q8 + (size_t)row * (size_t)n_blocks * 34u;
    float acc = 0.0f;
    for (int blk = 0; blk < n_blocks; blk++) {
        const uint8_t *bp = row_ptr + (size_t)blk * 34u;
        float sc = 0.0f;
        if (lane == 0) {
            uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
            sc = __half2float(__ushort_as_half(d_bits));
        }
        sc = __shfl_sync(0xFFFFFFFFu, sc, 0);
        int8_t q = (int8_t)bp[2 + lane];
        acc += (sc * (float)q) * __ldg(&x[(blk << 5) + lane]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (add_residual) y[row] += acc;
        else y[row] = acc;
    }
}

/* Fused T=1 F16 GEMV (L1/L2 cached x, 8 warps/CTA). */
__global__ void k_t3_gemv_f16(
    const __half * __restrict__ w_f16,
    const float  * __restrict__ bias,
    const float  * __restrict__ x,
    float        * __restrict__ y,
    int N, int K, int add_residual
) {
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * (blockDim.x >> 5) + wid;
    if (row >= N) return;

    const __half *row_ptr = w_f16 + (size_t)row * (size_t)K;
    float acc = 0.0f;
    for (int k = lane; k < K; k += 32) {
        acc += __half2float(row_ptr[k]) * __ldg(&x[k]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off);
    }
    if (lane == 0) {
        if (bias) acc += bias[row];
        if (add_residual) y[row] += acc;
        else y[row] = acc;
    }
}

/* Write K, V slices from qkv[T, 3*D] into layer KV cache at positions [pos_off .. pos_off + T - 1]. */
__global__ void k_t3_store_kv(
    const float * __restrict__ qkv,     /* [T, 3*D] */
    __half      * __restrict__ k_cache, /* [kv_cap, D] */
    __half      * __restrict__ v_cache, /* [kv_cap, D] */
    int T, int pos_off, int D
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)T * (size_t)D;
    if (idx >= tot) return;
    int t = (int)(idx / (size_t)D);
    int d = (int)(idx % (size_t)D);
    size_t qkv_base = (size_t)t * (size_t)(3 * D);
    size_t kv_dst   = (size_t)(pos_off + t) * (size_t)D + (size_t)d;
    k_cache[kv_dst] = __float2half_rn(qkv[qkv_base + (size_t)D + (size_t)d]);
    v_cache[kv_dst] = __float2half_rn(qkv[qkv_base + (size_t)(2 * D) + (size_t)d]);
}

/* Write K, V for single decode step using device step_args[1] as pos. */
__global__ void k_t3_store_kv_step(
    const float   * __restrict__ qkv,       /* [3*D] */
    __half        * __restrict__ k_cache,   /* [kv_cap, D] */
    __half        * __restrict__ v_cache,   /* [kv_cap, D] */
    const int32_t * __restrict__ step_args, /* [2]: tok, pos */
    int D
) {
    int d = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= D) return;
    int pos = step_args[1];
    size_t kv_dst = (size_t)pos * (size_t)D + (size_t)d;
    k_cache[kv_dst] = __float2half_rn(qkv[(size_t)D + (size_t)d]);
    v_cache[kv_dst] = __float2half_rn(qkv[(size_t)(2 * D) + (size_t)d]);
}

/* Causal MHA for prefill (T tokens at positions 0..T-1).
 * Grid: (T, n_heads), blockDim: d_head (64). */
__global__ void k_t3_mha_prefill(
    const float  * __restrict__ qkv,     /* [T, 3*D] */
    const __half * __restrict__ k_cache, /* [kv_cap, D] */
    const __half * __restrict__ v_cache, /* [kv_cap, D] */
    float        * __restrict__ out,     /* [T, D] */
    int T, int n_heads, int d_head
) {
    int t = blockIdx.x;
    int h = blockIdx.y;
    int d = threadIdx.x;
    if (t >= T || h >= n_heads || d >= d_head) return;

    int D = n_heads * d_head;
    float scale = rsqrtf((float)d_head);
    float q_val = qkv[(size_t)t * (size_t)(3 * D) + h * d_head + d];

    float acc   = 0.0f;
    float m_cur = -1.0e30f;
    float l_cur = 0.0f;

    __shared__ float s_red[4];
    __shared__ float s_ctrl[2];
    int lane = d & 31, wid = d >> 5;
    int nw   = (d_head + 31) >> 5;

    for (int j = 0; j <= t; j++) {
        float k_val = __half2float(k_cache[(size_t)j * D + h * d_head + d]);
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
        float v_val = __half2float(v_cache[(size_t)j * D + h * d_head + d]);
        acc = acc * s_ctrl[0] + s_ctrl[1] * v_val;
    }
    if (d == 0) s_ctrl[0] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    __syncthreads();
    out[(size_t)t * D + h * d_head + d] = acc * s_ctrl[0];
}

/* Causal MHA for single-token decode (attends 0..step_args[1]).
 * Grid: (n_heads), blockDim: d_head (64). */
__global__ void k_t3_mha_decode(
    const float   * __restrict__ qkv,       /* [3*D] */
    const __half  * __restrict__ k_cache,   /* [kv_cap, D] */
    const __half  * __restrict__ v_cache,   /* [kv_cap, D] */
    float         * __restrict__ out,       /* [D] */
    const int32_t * __restrict__ step_args, /* [2]: tok, pos */
    int n_heads, int d_head
) {
    int h = blockIdx.x;
    int d = threadIdx.x;
    if (h >= n_heads || d >= d_head) return;

    int kv_len = step_args[1] + 1;

    int D = n_heads * d_head;
    float scale = rsqrtf((float)d_head);
    float q_val = qkv[h * d_head + d];

    float acc   = 0.0f;
    float m_cur = -1.0e30f;
    float l_cur = 0.0f;

    __shared__ float s_red[4];
    __shared__ float s_ctrl[2];
    int lane = d & 31, wid = d >> 5;
    int nw   = (d_head + 31) >> 5;

    for (int j = 0; j < kv_len; j++) {
        float k_val = __half2float(k_cache[(size_t)j * D + h * d_head + d]);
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
        float v_val = __half2float(v_cache[(size_t)j * D + h * d_head + d]);
        acc = acc * s_ctrl[0] + s_ctrl[1] * v_val;
    }
    if (d == 0) s_ctrl[0] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    __syncthreads();
    out[h * d_head + d] = acc * s_ctrl[0];
}

/* ============================================================================
 * 5. Linear Dispatch & Scratch Management
 * ============================================================================ */

static int t3_linear(
    T3Ctx *ctx, const T3Weight *w, const float *d_bias,
    const float *d_x, float *d_y, int T, int add_residual
) {
    int N = (int)w->rows;
    int K = (int)w->cols;

    if (T == 1 && K <= 4096) {
        int grid = (N + 7) / 8;
        if (w->is_q8) {
            k_t3_gemv_q8<<<grid, 256, 0, ctx->stream>>>(
                (const uint8_t *)w->d_ptr, d_bias, d_x, d_y, N, K, add_residual
            );
        } else {
            k_t3_gemv_f16<<<grid, 256, 0, ctx->stream>>>(
                (const __half *)w->d_ptr, d_bias, d_x, d_y, N, K, add_residual
            );
        }
        return 0;
    }

    const __half *d_w_f16 = NULL;
    if (w->is_q8) {
        uint32_t n_blocks = (uint32_t)(((size_t)N * (size_t)K) / 32u);
        uint32_t grid_dq  = (n_blocks + 7u) / 8u;
        k_t3_dequant_q8_to_f16<<<grid_dq, 256, 0, ctx->stream>>>(
            (const uint8_t *)w->d_ptr, ctx->d_deq_w, n_blocks
        );
        d_w_f16 = ctx->d_deq_w;
    } else {
        d_w_f16 = (const __half *)w->d_ptr;
    }

    size_t x_elems = (size_t)T * (size_t)K;
    int x_blks = (int)((x_elems + 255u) / 256u);
    k_t3_f32_to_f16<<<x_blks, 256, 0, ctx->stream>>>(d_x, ctx->d_x_h, x_elems);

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
        k_t3_add_bias<<<blks, 256, 0, ctx->stream>>>(d_y, d_bias, T, N);
    }
    return 0;
}

static void t3_free_scratch(T3Ctx *ctx) {
    if (!ctx) return;
    if (ctx->decode_graph_ready) {
        cudaGraphExecDestroy(ctx->decode_graph_exec);
        ctx->decode_graph_exec = NULL;
        ctx->decode_graph_ready = 0;
    }
    if (ctx->d_step_args) { cudaFree(ctx->d_step_args); ctx->d_step_args = NULL; }
    if (ctx->d_k_cache)   { cudaFree(ctx->d_k_cache);   ctx->d_k_cache = NULL; }
    if (ctx->d_v_cache)   { cudaFree(ctx->d_v_cache);   ctx->d_v_cache = NULL; }
    if (ctx->d_spkr_in)   { cudaFree(ctx->d_spkr_in);   ctx->d_spkr_in = NULL; }
    if (ctx->d_spkr_proj) { cudaFree(ctx->d_spkr_proj); ctx->d_spkr_proj = NULL; }
    if (ctx->d_cond_toks) { cudaFree(ctx->d_cond_toks); ctx->d_cond_toks = NULL; }
    if (ctx->d_text_toks) { cudaFree(ctx->d_text_toks); ctx->d_text_toks = NULL; }
    if (ctx->d_x)         { cudaFree(ctx->d_x);         ctx->d_x = NULL; }
    if (ctx->d_xn)        { cudaFree(ctx->d_xn);        ctx->d_xn = NULL; }
    if (ctx->d_qkv)       { cudaFree(ctx->d_qkv);       ctx->d_qkv = NULL; }
    if (ctx->d_attn)      { cudaFree(ctx->d_attn);      ctx->d_attn = NULL; }
    if (ctx->d_ff)        { cudaFree(ctx->d_ff);        ctx->d_ff = NULL; }
    if (ctx->d_logits)    { cudaFree(ctx->d_logits);    ctx->d_logits = NULL; }
    if (ctx->d_deq_w)     { cudaFree(ctx->d_deq_w);     ctx->d_deq_w = NULL; }
    if (ctx->d_x_h)       { cudaFree(ctx->d_x_h);       ctx->d_x_h = NULL; }
    ctx->kv_cap = 0;
    ctx->prefill_cap = 0;
    ctx->scratch_vram_bytes = 0;
}

static int t3_ensure_scratch(T3Ctx *ctx, int need_prefill, int need_kv) {
    if (need_prefill <= ctx->prefill_cap && need_kv <= ctx->kv_cap) return 0;

    int new_pre = (need_prefill > ctx->prefill_cap) ? need_prefill : ctx->prefill_cap;
    int new_kv  = (need_kv > ctx->kv_cap) ? need_kv : ctx->kv_cap;
    if (new_pre < 512) new_pre = 512;
    if (new_kv < 1536) new_kv = 1536;
    if (new_kv > ctx->max_pos) new_kv = ctx->max_pos;

    t3_free_scratch(ctx);
    size_t acc = 0;
    int D = ctx->d_model;
    int F = ctx->n_ff;
    int L = ctx->n_layers;
    int V = ctx->speech_vocab;
    size_t kv_bytes = (size_t)L * (size_t)new_kv * (size_t)D * sizeof(__half);
    size_t max_w_elems = (size_t)D * (size_t)F;
    if ((size_t)3 * D * D > max_w_elems) max_w_elems = (size_t)3 * D * D;
    size_t max_df = (size_t)((F > D) ? F : D);

    int err = 0;
    err |= t3_alloc_gpu((void **)&ctx->d_k_cache,   kv_bytes, &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_v_cache,   kv_bytes, &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_spkr_in,   (size_t)ctx->speaker_dim * sizeof(float), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_spkr_proj, (size_t)D * sizeof(float), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_cond_toks, (size_t)new_pre * sizeof(int32_t), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_text_toks, (size_t)new_pre * sizeof(int32_t), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_x,         (size_t)new_pre * (size_t)D * sizeof(float), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_xn,        (size_t)new_pre * (size_t)D * sizeof(float), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_qkv,       (size_t)new_pre * (size_t)(3 * D) * sizeof(float), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_attn,      (size_t)new_pre * (size_t)D * sizeof(float), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_ff,        (size_t)new_pre * (size_t)F * sizeof(float), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_logits,    (size_t)V * sizeof(float), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_deq_w,     max_w_elems * sizeof(__half), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_x_h,       (size_t)new_pre * max_df * sizeof(__half), &acc);
    err |= t3_alloc_gpu((void **)&ctx->d_step_args, 2u * sizeof(int32_t), &acc);

    if (err != 0) {
        t3_free_scratch(ctx);
        return -1;
    }
    ctx->prefill_cap = new_pre;
    ctx->kv_cap = new_kv;
    ctx->scratch_vram_bytes = acc;
    return 0;
}

/* ============================================================================
 * 6. Forward Passes (Prefill & Single-Step Decode)
 * ============================================================================ */

static int t3_run_prefill(
    T3Ctx *ctx,
    const float *speaker_emb, int speaker_dim,
    const int32_t *cond_tokens, int n_cond,
    const int32_t *text_tokens, int n_text
) {
    int L = 1 + n_cond + n_text + 1;
    int D = ctx->d_model;
    int F = ctx->n_ff;

    cudaMemcpyAsync(ctx->d_spkr_in, speaker_emb, (size_t)speaker_dim * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    if (n_cond > 0) {
        cudaMemcpyAsync(ctx->d_cond_toks, cond_tokens, (size_t)n_cond * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);
    }
    if (n_text > 0) {
        cudaMemcpyAsync(ctx->d_text_toks, text_tokens, (size_t)n_text * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);
    }

    k_t3_spkr_proj<<<(D + 3) / 4, 128, 0, ctx->stream>>>(
        ctx->d_spkr_w, ctx->d_spkr_b, ctx->d_spkr_in, ctx->d_spkr_proj, D, speaker_dim
    );

    k_t3_prefill_embeds<<<L, 256, 0, ctx->stream>>>(
        ctx->d_spkr_proj,
        ctx->d_cond_toks, n_cond,
        ctx->d_text_toks, n_text,
        ctx->start_speech_token,
        ctx->text_emb_w.d_ptr, ctx->text_emb_w.is_q8, ctx->text_vocab,
        ctx->d_speech_emb, ctx->speech_vocab,
        ctx->d_wpe,
        ctx->d_x, D
    );

    size_t kv_layer_stride = (size_t)ctx->kv_cap * (size_t)D;
    size_t kv_store_tot = (size_t)L * (size_t)D;
    int kv_store_blks = (int)((kv_store_tot + 255u) / 256u);
    size_t ff_elems = (size_t)L * (size_t)F;
    int gelu_blks = (int)((ff_elems + 255u) / 256u);
    dim3 g_mha(L, ctx->n_heads);

    for (int l = 0; l < ctx->n_layers; l++) {
        T3Layer *Lyr = &ctx->layers[l];
        __half *kc = ctx->d_k_cache + (size_t)l * kv_layer_stride;
        __half *vc = ctx->d_v_cache + (size_t)l * kv_layer_stride;

        k_t3_layernorm<<<L, 256, 0, ctx->stream>>>(ctx->d_xn, ctx->d_x, Lyr->d_ln1_w, Lyr->d_ln1_b, D, ctx->eps);
        if (t3_linear(ctx, &Lyr->qkv_w, Lyr->d_qkv_b, ctx->d_xn, ctx->d_qkv, L, 0)) return -10;
        k_t3_store_kv<<<kv_store_blks, 256, 0, ctx->stream>>>(ctx->d_qkv, kc, vc, L, 0, D);
        k_t3_mha_prefill<<<g_mha, ctx->d_head, 0, ctx->stream>>>(
            ctx->d_qkv, kc, vc, ctx->d_attn, L, ctx->n_heads, ctx->d_head
        );
        if (t3_linear(ctx, &Lyr->o_w, Lyr->d_o_b, ctx->d_attn, ctx->d_x, L, 1)) return -11;

        k_t3_layernorm<<<L, 256, 0, ctx->stream>>>(ctx->d_xn, ctx->d_x, Lyr->d_ln2_w, Lyr->d_ln2_b, D, ctx->eps);
        if (t3_linear(ctx, &Lyr->up_w, Lyr->d_up_b, ctx->d_xn, ctx->d_ff, L, 0)) return -12;
        k_t3_gelu_new<<<gelu_blks, 256, 0, ctx->stream>>>(ctx->d_ff, ff_elems);
        if (t3_linear(ctx, &Lyr->down_w, Lyr->d_down_b, ctx->d_ff, ctx->d_x, L, 1)) return -13;
    }

    /* Final LayerNorm + speech_head on last token (L - 1) */
    const float *d_last = ctx->d_x + (size_t)(L - 1) * (size_t)D;
    k_t3_layernorm<<<1, 256, 0, ctx->stream>>>(ctx->d_xn, d_last, ctx->d_ln_f_w, ctx->d_ln_f_b, D, ctx->eps);
    if (t3_linear(ctx, &ctx->speech_head_w, ctx->d_speech_head_b, ctx->d_xn, ctx->d_logits, 1, 0)) return -14;
    return 0;
}

static int t3_launch_decode_body(T3Ctx *ctx) {
    int D = ctx->d_model;
    int F = ctx->n_ff;

    k_t3_decode_embed<<<1, 256, 0, ctx->stream>>>(
        ctx->d_step_args, ctx->speech_vocab, ctx->max_pos,
        ctx->d_speech_emb, ctx->d_wpe, ctx->d_x, D
    );

    size_t kv_layer_stride = (size_t)ctx->kv_cap * (size_t)D;
    int kv_store_blks = (D + 255) / 256;
    int gelu_blks = (F + 255) / 256;

    for (int l = 0; l < ctx->n_layers; l++) {
        T3Layer *Lyr = &ctx->layers[l];
        __half *kc = ctx->d_k_cache + (size_t)l * kv_layer_stride;
        __half *vc = ctx->d_v_cache + (size_t)l * kv_layer_stride;

        k_t3_layernorm<<<1, 256, 0, ctx->stream>>>(ctx->d_xn, ctx->d_x, Lyr->d_ln1_w, Lyr->d_ln1_b, D, ctx->eps);
        if (t3_linear(ctx, &Lyr->qkv_w, Lyr->d_qkv_b, ctx->d_xn, ctx->d_qkv, 1, 0)) return -20;
        k_t3_store_kv_step<<<kv_store_blks, 256, 0, ctx->stream>>>(ctx->d_qkv, kc, vc, ctx->d_step_args, D);
        k_t3_mha_decode<<<ctx->n_heads, ctx->d_head, 0, ctx->stream>>>(
            ctx->d_qkv, kc, vc, ctx->d_attn, ctx->d_step_args, ctx->n_heads, ctx->d_head
        );
        if (t3_linear(ctx, &Lyr->o_w, Lyr->d_o_b, ctx->d_attn, ctx->d_x, 1, 1)) return -21;

        k_t3_layernorm<<<1, 256, 0, ctx->stream>>>(ctx->d_xn, ctx->d_x, Lyr->d_ln2_w, Lyr->d_ln2_b, D, ctx->eps);
        if (t3_linear(ctx, &Lyr->up_w, Lyr->d_up_b, ctx->d_xn, ctx->d_ff, 1, 0)) return -22;
        k_t3_gelu_new<<<gelu_blks, 256, 0, ctx->stream>>>(ctx->d_ff, (size_t)F);
        if (t3_linear(ctx, &Lyr->down_w, Lyr->d_down_b, ctx->d_ff, ctx->d_x, 1, 1)) return -23;
    }

    k_t3_layernorm<<<1, 256, 0, ctx->stream>>>(ctx->d_xn, ctx->d_x, ctx->d_ln_f_w, ctx->d_ln_f_b, D, ctx->eps);
    if (t3_linear(ctx, &ctx->speech_head_w, ctx->d_speech_head_b, ctx->d_xn, ctx->d_logits, 1, 0)) return -24;
    return 0;
}

static int t3_run_decode_step(T3Ctx *ctx, int tok, int pos) {
    int32_t h_args[2] = { (int32_t)tok, (int32_t)pos };
    cudaMemcpyAsync(ctx->d_step_args, h_args, sizeof(h_args), cudaMemcpyHostToDevice, ctx->stream);

    if (!ctx->decode_graph_ready) {
        cudaStreamSynchronize(ctx->stream);
        cudaGraph_t graph = NULL;
        if (cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            int rc = t3_launch_decode_body(ctx);
            cudaError_t end_err = cudaStreamEndCapture(ctx->stream, &graph);
            if (rc == 0 && end_err == cudaSuccess && graph != NULL) {
                if (cudaGraphInstantiate(&ctx->decode_graph_exec, graph, NULL, NULL, 0) == cudaSuccess) {
                    ctx->decode_graph_ready = 1;
                }
                cudaGraphDestroy(graph);
            } else if (graph != NULL) {
                cudaGraphDestroy(graph);
            }
        }
    }

    if (ctx->decode_graph_ready) {
        if (cudaGraphLaunch(ctx->decode_graph_exec, ctx->stream) != cudaSuccess) return -25;
        return 0;
    }
    return t3_launch_decode_body(ctx);
}

/* ============================================================================
 * 7. Deterministic Host Sampler (Exact Match to t3.py inference_turbo)
 * ============================================================================ */

static inline uint64_t t3_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline double t3_rand_uniform(uint64_t *state) {
    uint64_t r = t3_splitmix64(state);
    return (double)(r >> 11) * (1.0 / 9007199254740992.0);
}

/* Descending sort of indices by logits[idx] (stable tiebreak by smaller idx). */
struct T3SortItem {
    float   val;
    int32_t idx;
};

static int t3_cmp_desc(const void *a, const void *b) {
    const T3SortItem *xa = (const T3SortItem *)a;
    const T3SortItem *xb = (const T3SortItem *)b;
    if (xa->val > xb->val) return -1;
    if (xa->val < xb->val) return 1;
    return (xa->idx < xb->idx) ? -1 : ((xa->idx > xb->idx) ? 1 : 0);
}

static int32_t t3_sample_logits(
    float *logits,
    int V,
    const int32_t *hist_ids,
    int hist_len,
    uint8_t *seen_buf,
    float temperature,
    int top_k,
    float top_p,
    float repetition_penalty,
    uint64_t *rng_state
) {
    /* Greedy mode (temperature <= 0): apply rep_pen (if != 1.0) then argmax */
    if (temperature <= 0.0f) {
        if (repetition_penalty != 1.0f && hist_len > 0) {
            memset(seen_buf, 0, (size_t)V);
            for (int i = 0; i < hist_len; i++) {
                int id = hist_ids[i];
                if (id >= 0 && id < V && !seen_buf[id]) {
                    seen_buf[id] = 1;
                    float v = logits[id];
                    logits[id] = (v < 0.0f) ? (v * repetition_penalty) : (v / repetition_penalty);
                }
            }
        }
        int32_t best = 0;
        float best_v = logits[0];
        for (int i = 1; i < V; i++) {
            if (logits[i] > best_v) { best_v = logits[i]; best = i; }
        }
        return best;
    }

    /* Exact t3.py inference_turbo order:
     *   1. TemperatureLogitsWarper
     *   2. TopKLogitsWarper
     *   3. TopPLogitsWarper
     *   4. RepetitionPenaltyLogitsProcessor
     *   5. Softmax + Multinomial
     */
    if (temperature != 1.0f) {
        float inv_t = 1.0f / temperature;
        for (int i = 0; i < V; i++) logits[i] *= inv_t;
    }

    T3SortItem items[8192];
    int n_items = (V <= 8192) ? V : 8192;
    for (int i = 0; i < n_items; i++) {
        items[i].val = logits[i];
        items[i].idx = i;
    }
    qsort(items, (size_t)n_items, sizeof(T3SortItem), t3_cmp_desc);

    int keep_n = n_items;
    if (top_k > 0 && top_k < keep_n) {
        float kth = items[top_k - 1].val;
        int k = top_k;
        while (k < n_items && items[k].val >= kth) k++;
        keep_n = k;
    }

    if (top_p > 0.0f && top_p < 1.0f && keep_n > 1) {
        float max_v = items[0].val;
        double sum_exp = 0.0;
        for (int i = 0; i < keep_n; i++) {
            sum_exp += exp((double)(items[i].val - max_v));
        }
        double inv_sum = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
        double cum = 0.0;
        int p_keep = 1;
        for (int i = 0; i < keep_n; i++) {
            double p = exp((double)(items[i].val - max_v)) * inv_sum;
            if (i == 0 || cum < (double)top_p) {
                p_keep = i + 1;
            } else {
                break;
            }
            cum += p;
        }
        keep_n = p_keep;
    }

    if (repetition_penalty != 1.0f && hist_len > 0) {
        memset(seen_buf, 0, (size_t)V);
        for (int i = 0; i < hist_len; i++) {
            int id = hist_ids[i];
            if (id >= 0 && id < V) seen_buf[id] = 1;
        }
        for (int i = 0; i < keep_n; i++) {
            int id = items[i].idx;
            if (seen_buf[id]) {
                float v = items[i].val;
                items[i].val = (v < 0.0f) ? (v * repetition_penalty) : (v / repetition_penalty);
            }
        }
    }

    float max_v = items[0].val;
    for (int i = 1; i < keep_n; i++) {
        if (items[i].val > max_v) max_v = items[i].val;
    }
    double sum_p = 0.0;
    for (int i = 0; i < keep_n; i++) {
        sum_p += exp((double)(items[i].val - max_v));
    }
    if (sum_p <= 0.0 || !isfinite(sum_p)) {
        return items[0].idx;
    }

    double u = t3_rand_uniform(rng_state) * sum_p;
    double acc = 0.0;
    for (int i = 0; i < keep_n; i++) {
        acc += exp((double)(items[i].val - max_v));
        if (acc >= u) return items[i].idx;
    }
    return items[keep_n - 1].idx;
}

/* ============================================================================
 * 8. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_t3_open(const char *gguf_path) {
    if (!gguf_path) return NULL;
    int fd = open(gguf_path, O_RDONLY);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }

    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return NULL; }

    T3Ctx *ctx = (T3Ctx *)calloc(1, sizeof(T3Ctx));
    if (!ctx) { munmap(base, (size_t)st.st_size); close(fd); return NULL; }

    ctx->fd = fd;
    ctx->mmap_base = base;
    ctx->mmap_size = (size_t)st.st_size;

    if (t3_parse_gguf(ctx) != 0) {
        free(ctx->tensors);
        munmap(base, (size_t)st.st_size);
        close(fd);
        free(ctx);
        return NULL;
    }

    ctx->h_logits = (float *)malloc((size_t)ctx->speech_vocab * sizeof(float));
    ctx->h_seen   = (uint8_t *)malloc((size_t)ctx->speech_vocab);
    if (!ctx->h_logits || !ctx->h_seen) {
        free(ctx->h_logits);
        free(ctx->h_seen);
        free(ctx->tensors);
        munmap(base, (size_t)st.st_size);
        close(fd);
        free(ctx);
        return NULL;
    }
    return ctx;
}

extern "C" void awzeal_t3_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    T3Ctx *ctx = (T3Ctx *)ctx_ptr;
    if (!ctx->loaded) return;

    t3_free_scratch(ctx);

    if (ctx->d_spkr_w)        { cudaFree(ctx->d_spkr_w);        ctx->d_spkr_w = NULL; }
    if (ctx->d_spkr_b)        { cudaFree(ctx->d_spkr_b);        ctx->d_spkr_b = NULL; }
    if (ctx->text_emb_w.d_ptr){ cudaFree(ctx->text_emb_w.d_ptr);ctx->text_emb_w.d_ptr = NULL; }
    if (ctx->d_speech_emb)    { cudaFree(ctx->d_speech_emb);    ctx->d_speech_emb = NULL; }
    if (ctx->d_wpe)           { cudaFree(ctx->d_wpe);           ctx->d_wpe = NULL; }
    if (ctx->d_ln_f_w)        { cudaFree(ctx->d_ln_f_w);        ctx->d_ln_f_w = NULL; }
    if (ctx->d_ln_f_b)        { cudaFree(ctx->d_ln_f_b);        ctx->d_ln_f_b = NULL; }
    if (ctx->speech_head_w.d_ptr){ cudaFree(ctx->speech_head_w.d_ptr); ctx->speech_head_w.d_ptr = NULL; }
    if (ctx->d_speech_head_b) { cudaFree(ctx->d_speech_head_b); ctx->d_speech_head_b = NULL; }

    if (ctx->layers) {
        for (int i = 0; i < ctx->n_layers; i++) {
            T3Layer *L = &ctx->layers[i];
            if (L->d_ln1_w)     cudaFree(L->d_ln1_w);
            if (L->d_ln1_b)     cudaFree(L->d_ln1_b);
            if (L->qkv_w.d_ptr) cudaFree(L->qkv_w.d_ptr);
            if (L->d_qkv_b)     cudaFree(L->d_qkv_b);
            if (L->o_w.d_ptr)   cudaFree(L->o_w.d_ptr);
            if (L->d_o_b)       cudaFree(L->d_o_b);
            if (L->d_ln2_w)     cudaFree(L->d_ln2_w);
            if (L->d_ln2_b)     cudaFree(L->d_ln2_b);
            if (L->up_w.d_ptr)  cudaFree(L->up_w.d_ptr);
            if (L->d_up_b)      cudaFree(L->d_up_b);
            if (L->down_w.d_ptr)cudaFree(L->down_w.d_ptr);
            if (L->d_down_b)    cudaFree(L->d_down_b);
        }
        free(ctx->layers);
        ctx->layers = NULL;
    }

    if (ctx->cublas) { cublasDestroy(ctx->cublas); ctx->cublas = NULL; }
    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = NULL; }
    ctx->vram_bytes = 0;
    ctx->loaded = 0;
}

extern "C" int awzeal_t3_load(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    T3Ctx *ctx = (T3Ctx *)ctx_ptr;
    if (ctx->loaded) return 0;

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) return -2;
    if (cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        cudaStreamDestroy(ctx->stream); ctx->stream = NULL; return -3;
    }
    cublasSetStream(ctx->cublas, ctx->stream);

    size_t vram = 0;
    int err = 0;
    err |= t3_upload_f16(t3_find_tensor(ctx, "cond_enc.spkr_enc.weight"), &ctx->d_spkr_w, &vram);
    err |= t3_upload_f32(t3_find_tensor(ctx, "cond_enc.spkr_enc.bias"),   &ctx->d_spkr_b, &vram);
    err |= t3_upload_weight(t3_find_tensor(ctx, "text_emb.weight"),       &ctx->text_emb_w, &vram);
    err |= t3_upload_f16(t3_find_tensor(ctx, "speech_emb.weight"),        &ctx->d_speech_emb, &vram);
    err |= t3_upload_f16(t3_find_tensor(ctx, "tfmr.wpe.weight"),          &ctx->d_wpe, &vram);
    err |= t3_upload_f32(t3_find_tensor(ctx, "ln_f.weight"),              &ctx->d_ln_f_w, &vram);
    err |= t3_upload_f32(t3_find_tensor(ctx, "ln_f.bias"),                &ctx->d_ln_f_b, &vram);
    err |= t3_upload_weight(t3_find_tensor(ctx, "speech_head.weight"),    &ctx->speech_head_w, &vram);
    err |= t3_upload_f32(t3_find_tensor(ctx, "speech_head.bias"),         &ctx->d_speech_head_b, &vram);

    ctx->layers = (T3Layer *)calloc((size_t)ctx->n_layers, sizeof(T3Layer));
    if (!ctx->layers) err = -4;

    char nm[128];
    for (int i = 0; i < ctx->n_layers && err == 0; i++) {
        T3Layer *L = &ctx->layers[i];
        snprintf(nm, sizeof(nm), "blk.%d.ln1.weight", i);      err |= t3_upload_f32(t3_find_tensor(ctx, nm), &L->d_ln1_w, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.ln1.bias", i);        err |= t3_upload_f32(t3_find_tensor(ctx, nm), &L->d_ln1_b, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.attn_qkv.weight", i); err |= t3_upload_weight(t3_find_tensor(ctx, nm), &L->qkv_w, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.attn_qkv.bias", i);   err |= t3_upload_f32(t3_find_tensor(ctx, nm), &L->d_qkv_b, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.attn_o.weight", i);   err |= t3_upload_weight(t3_find_tensor(ctx, nm), &L->o_w, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.attn_o.bias", i);     err |= t3_upload_f32(t3_find_tensor(ctx, nm), &L->d_o_b, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.ln2.weight", i);      err |= t3_upload_f32(t3_find_tensor(ctx, nm), &L->d_ln2_w, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.ln2.bias", i);        err |= t3_upload_f32(t3_find_tensor(ctx, nm), &L->d_ln2_b, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.weight", i);   err |= t3_upload_weight(t3_find_tensor(ctx, nm), &L->up_w, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_up.bias", i);     err |= t3_upload_f32(t3_find_tensor(ctx, nm), &L->d_up_b, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.weight", i); err |= t3_upload_weight(t3_find_tensor(ctx, nm), &L->down_w, &vram);
        snprintf(nm, sizeof(nm), "blk.%d.ffn_down.bias", i);   err |= t3_upload_f32(t3_find_tensor(ctx, nm), &L->d_down_b, &vram);
    }

    ctx->vram_bytes = vram;
    ctx->loaded = 1;

    if (err != 0) {
        awzeal_t3_unload(ctx);
        return -5;
    }
    return 0;
}

extern "C" int awzeal_t3_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((T3Ctx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_t3_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    T3Ctx *ctx = (T3Ctx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" void awzeal_t3_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    T3Ctx *ctx = (T3Ctx *)ctx_ptr;
    awzeal_t3_unload(ctx);
    free(ctx->h_logits);
    free(ctx->h_seen);
    free(ctx->tensors);
    if (ctx->mmap_base && ctx->mmap_size > 0) munmap(ctx->mmap_base, ctx->mmap_size);
    if (ctx->fd >= 0) close(ctx->fd);
    free(ctx);
}

extern "C" int awzeal_t3_prefill_logits(
    void          *ctx_ptr,
    const float   *speaker_emb,
    int            speaker_dim,
    const int32_t *cond_tokens,
    int            n_cond,
    const int32_t *text_tokens,
    int            n_text,
    float         *out_logits
) {
    if (!ctx_ptr || !speaker_emb || !out_logits) return -1;
    T3Ctx *ctx = (T3Ctx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (speaker_dim != ctx->speaker_dim || n_cond < 0 || n_text <= 0) return -3;

    int L = 1 + n_cond + n_text + 1;
    if (L > ctx->max_pos) return -4;
    if (t3_ensure_scratch(ctx, L, L + 64) != 0) return -5;

    int rc = t3_run_prefill(ctx, speaker_emb, speaker_dim, cond_tokens, n_cond, text_tokens, n_text);
    if (rc != 0) return rc;

    cudaMemcpyAsync(
        out_logits, ctx->d_logits,
        (size_t)ctx->speech_vocab * sizeof(float),
        cudaMemcpyDeviceToHost, ctx->stream
    );
    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -6;
    return ctx->speech_vocab;
}

extern "C" int awzeal_t3_generate(
    void          *ctx_ptr,
    const float   *speaker_emb,
    int            speaker_dim,
    const int32_t *cond_tokens,
    int            n_cond,
    const int32_t *text_tokens,
    int            n_text,
    float          temperature,
    int            top_k,
    float          top_p,
    float          repetition_penalty,
    int            max_gen_len,
    uint64_t       seed,
    int32_t       *out_tokens,
    int            max_out_tokens
) {
    if (!ctx_ptr || !speaker_emb || !out_tokens || max_out_tokens <= 0) return -1;
    T3Ctx *ctx = (T3Ctx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (speaker_dim != ctx->speaker_dim || n_cond < 0 || n_text <= 0) return -3;
    if (max_gen_len <= 0) max_gen_len = 1000;
    if (max_gen_len > max_out_tokens) max_gen_len = max_out_tokens;

    int L = 1 + n_cond + n_text + 1;
    int need_kv = L + max_gen_len + 2;
    if (need_kv > ctx->max_pos) {
        max_gen_len = ctx->max_pos - L - 2;
        if (max_gen_len <= 0) return -4;
        need_kv = ctx->max_pos;
    }
    if (t3_ensure_scratch(ctx, L, need_kv) != 0) return -5;

    int rc = t3_run_prefill(ctx, speaker_emb, speaker_dim, cond_tokens, n_cond, text_tokens, n_text);
    if (rc != 0) return rc;

    uint64_t rng = seed ? seed : 0x517cc1b727220a95ULL;
    int n_gen = 0;

    /* Step 0: sample from prefill logits (history = [start_speech_token]) */
    cudaMemcpyAsync(
        ctx->h_logits, ctx->d_logits,
        (size_t)ctx->speech_vocab * sizeof(float),
        cudaMemcpyDeviceToHost, ctx->stream
    );
    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -6;

    int32_t start_tok = (int32_t)ctx->start_speech_token;
    int32_t cur_tok = t3_sample_logits(
        ctx->h_logits, ctx->speech_vocab,
        &start_tok, 1, ctx->h_seen,
        temperature, top_k, top_p, repetition_penalty, &rng
    );
    if (cur_tok == ctx->stop_speech_token) {
        return 0;
    }
    out_tokens[n_gen++] = cur_tok;

    int pos = L;
    for (int step = 0; step < max_gen_len - 1; step++) {
        rc = t3_run_decode_step(ctx, cur_tok, pos);
        if (rc != 0) return rc;
        pos++;

        cudaMemcpyAsync(
            ctx->h_logits, ctx->d_logits,
            (size_t)ctx->speech_vocab * sizeof(float),
            cudaMemcpyDeviceToHost, ctx->stream
        );
        cudaStreamSynchronize(ctx->stream);
        if (cudaGetLastError() != cudaSuccess) return -7;

        int32_t next_tok = t3_sample_logits(
            ctx->h_logits, ctx->speech_vocab,
            out_tokens, n_gen, ctx->h_seen,
            temperature, top_k, top_p, repetition_penalty, &rng
        );
        if (next_tok == ctx->stop_speech_token) {
            break;
        }
        out_tokens[n_gen++] = next_tok;
        cur_tok = next_tok;
    }

    return n_gen;
}
