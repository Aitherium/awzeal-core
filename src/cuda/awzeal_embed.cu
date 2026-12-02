/* awzeal_embed.cu -- Co-Resident Qwen3-0.6B Q8_0 Embedder (`aither-omni-embed`),
 * On-GPU FP16 Surgical KV-Block Scorer, and Ed25519-Signed Ontology Slab Resolver
 * for awzeal (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + cuBLAS + POSIX mmap + dynamic OpenSSL Ed25519 verify.
 *   - Zero PyTorch, zero extra CUDA context, zero DB/secret/ops-daemon code.
 *
 * Build (inside localhost/aither-a2f-base:cuda12.9-trt10.13):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     /opt/awzeal/awzeal_embed.cu -lcublas -ldl -o /opt/awzeal/out-bonsai/libawzeal_embed.so
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <dlfcn.h>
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
 * 0. Common Constants, Helpers & Dynamic OpenSSL Ed25519 Verifier
 * ============================================================================ */

#define EMB_GGUF_MAGIC   0x46554747u /* "GGUF" */
#define AWONT_MAGIC_STR  "AWONT001"
#define AWONT_VERSION    1u
#define AWONT_HDR_BYTES  256u
#define AWONT_SIG_BYTES  64u
#define PINNED_KEEP_SCORE 1.0e30f

enum EmbGgufValType {
    EMB_GT_UINT8   = 0,
    EMB_GT_INT8    = 1,
    EMB_GT_UINT16  = 2,
    EMB_GT_INT16   = 3,
    EMB_GT_UINT32  = 4,
    EMB_GT_INT32   = 5,
    EMB_GT_FLOAT32 = 6,
    EMB_GT_BOOL    = 7,
    EMB_GT_STRING  = 8,
    EMB_GT_ARRAY   = 9,
    EMB_GT_UINT64  = 10,
    EMB_GT_INT64   = 11,
    EMB_GT_FLOAT64 = 12
};

enum EmbGgmlType {
    EMB_TYPE_F32  = 0,
    EMB_TYPE_F16  = 1,
    EMB_TYPE_Q8_0 = 8
};

/* Dynamic OpenSSL 3 Ed25519 symbols (fail-closed if unavailable) */
typedef void *(*fn_evp_pkey_new_raw_pub_t)(int type, void *e, const unsigned char *pub, size_t len);
typedef void  (*fn_evp_pkey_free_t)(void *pkey);
typedef void *(*fn_evp_md_ctx_new_t)(void);
typedef void  (*fn_evp_md_ctx_free_t)(void *ctx);
typedef int   (*fn_evp_digest_verify_init_t)(void *ctx, void **pctx, const void *type, void *e, void *pkey);
typedef int   (*fn_evp_digest_verify_t)(void *ctx, const unsigned char *sig, size_t siglen,
                                        const unsigned char *tbs, size_t tbslen);
typedef int   (*fn_obj_sn2nid_t)(const char *s);

struct Ed25519Api {
    int loaded;
    int nid_ed25519;
    fn_evp_pkey_new_raw_pub_t   pkey_new_raw_pub;
    fn_evp_pkey_free_t          pkey_free;
    fn_evp_md_ctx_new_t         md_ctx_new;
    fn_evp_md_ctx_free_t        md_ctx_free;
    fn_evp_digest_verify_init_t verify_init;
    fn_evp_digest_verify_t      verify_oneshot;
};

static Ed25519Api g_ed25519 = {0};

static int ed25519_ensure_loaded(void) {
    if (g_ed25519.loaded) return 0;
    void *h = dlopen("libcrypto.so.3", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("libcrypto.so", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("/usr/lib/x86_64-linux-gnu/libcrypto.so.3", RTLD_LAZY | RTLD_LOCAL);
    if (!h) h = dlopen("/lib64/libcrypto.so.3", RTLD_LAZY | RTLD_LOCAL);
    if (!h) return -1;

    g_ed25519.pkey_new_raw_pub = (fn_evp_pkey_new_raw_pub_t)dlsym(h, "EVP_PKEY_new_raw_public_key");
    g_ed25519.pkey_free        = (fn_evp_pkey_free_t)dlsym(h, "EVP_PKEY_free");
    g_ed25519.md_ctx_new       = (fn_evp_md_ctx_new_t)dlsym(h, "EVP_MD_CTX_new");
    g_ed25519.md_ctx_free      = (fn_evp_md_ctx_free_t)dlsym(h, "EVP_MD_CTX_free");
    g_ed25519.verify_init      = (fn_evp_digest_verify_init_t)dlsym(h, "EVP_DigestVerifyInit");
    g_ed25519.verify_oneshot   = (fn_evp_digest_verify_t)dlsym(h, "EVP_DigestVerify");
    fn_obj_sn2nid_t sn2nid     = (fn_obj_sn2nid_t)dlsym(h, "OBJ_sn2nid");

    if (!g_ed25519.pkey_new_raw_pub || !g_ed25519.pkey_free ||
        !g_ed25519.md_ctx_new || !g_ed25519.md_ctx_free ||
        !g_ed25519.verify_init || !g_ed25519.verify_oneshot) {
        return -2;
    }
    int nid = sn2nid ? sn2nid("ED25519") : 1087;
    if (nid <= 0) nid = 1087; /* OpenSSL NID_ED25519 */
    g_ed25519.nid_ed25519 = nid;
    g_ed25519.loaded = 1;
    return 0;
}

/* Returns 0 on valid RFC 8032 Ed25519 signature, negative on ANY failure (fail-closed). */
static int ed25519_verify_detached(
    const uint8_t *pubkey32,
    const uint8_t *sig64,
    const uint8_t *msg,
    size_t         msg_len
) {
    if (ed25519_ensure_loaded() != 0) return -10;
    void *pkey = g_ed25519.pkey_new_raw_pub(g_ed25519.nid_ed25519, NULL, pubkey32, 32);
    if (!pkey) return -11;
    void *ctx = g_ed25519.md_ctx_new();
    if (!ctx) {
        g_ed25519.pkey_free(pkey);
        return -12;
    }
    int ok = 0;
    if (g_ed25519.verify_init(ctx, NULL, NULL, NULL, pkey) == 1) {
        ok = (g_ed25519.verify_oneshot(ctx, sig64, 64, msg, msg_len) == 1) ? 1 : 0;
    }
    g_ed25519.md_ctx_free(ctx);
    g_ed25519.pkey_free(pkey);
    return ok ? 0 : -13;
}

/* Host IEEE 754 FP16 <-> FP32 helpers */
static inline float emb_f16_to_f32_host(uint16_t h) {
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

static inline uint16_t emb_f32_to_f16_host(float f) {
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
 * 1. Co-Resident Qwen3-0.6B Q8_0 GPU Encoder (`aither-omni-embed`)
 * ============================================================================ */

struct EmbWeight {
    void     *d_ptr;   /* raw Q8_0 bytes if is_q8, else __half* */
    uint32_t  rows;    /* out_dim (N) */
    uint32_t  cols;    /* in_dim  (K) */
    int       is_q8;
};

struct EmbLayer {
    float    *d_attn_norm; /* [D] F32 */
    float    *d_q_norm;    /* [d_head] F32 */
    float    *d_k_norm;    /* [d_head] F32 */
    float    *d_ffn_norm;  /* [D] F32 */
    EmbWeight q_w;         /* [n_head*d_head, D] */
    EmbWeight k_w;         /* [n_head_kv*d_head, D] */
    EmbWeight v_w;         /* [n_head_kv*d_head, D] */
    EmbWeight o_w;         /* [D, n_head*d_head] */
    EmbWeight gate_w;      /* [F, D] */
    EmbWeight up_w;        /* [F, D] */
    EmbWeight down_w;      /* [D, F] */
};

struct EmbCtx {
    int ready;
    int q8_resident;

    /* GGUF hyperparameters */
    int   n_layer;      /* 28 */
    int   n_embd;       /* 1024 */
    int   n_ff;         /* 3072 */
    int   n_head;       /* 16 */
    int   n_head_kv;    /* 8 */
    int   d_head;       /* 128 */
    int   n_vocab;      /* 151669 */
    int   pooling_type; /* 3 = LAST */
    int   eos_token_id; /* 151643 */
    float eps;          /* 1e-6 */
    float rope_theta;   /* 1000000.0 */

    /* CUDA resources (co-resident in current primary CUDA context) */
    cudaStream_t   stream;
    cublasHandle_t cublas;

    /* GPU Weights */
    void     *d_tok_embd;   /* [n_vocab, n_embd] Q8_0 (or F16/F32) */
    int       tok_embd_type;
    float    *d_out_norm;   /* [n_embd] F32 */
    EmbLayer *layers;

    /* Reusable activation & dequant scratch */
    int      cap_tok;
    int      cap_batch;
    int32_t *d_tok_ids;
    int32_t *d_tok_seq_start;
    int32_t *d_tok_local_pos;
    int32_t *d_last_tok_idx;

    float   *d_x;       /* [cap_tok, D] */
    float   *d_xn;      /* [cap_tok, D] */
    __half  *d_x_h;     /* [cap_tok, max(D, q_dim, F)] */
    float   *d_q;       /* [cap_tok, q_dim] */
    float   *d_k;       /* [cap_tok, kv_dim] */
    float   *d_v;       /* [cap_tok, kv_dim] */
    float   *d_attn;    /* [cap_tok, q_dim] */
    float   *d_gate;    /* [cap_tok, F] */
    float   *d_up;      /* [cap_tok, F] */
    float   *d_out_f32; /* [cap_batch, D] */
    uint16_t *d_out_mrl;/* [cap_batch, 64] */

    __half  *d_deq_w;   /* [max(F*D, q_dim*D)] for Q8_0 -> FP16 cuBLAS path */
    size_t   cap_deq_w;

    size_t   vram_weights_bytes;
};

static EmbCtx *g_emb = NULL;

/* ── GGUF v3 Reader Helpers ──────────────────────────────────────────────── */

static int emb_fread_exact(FILE *f, void *dst, size_t n) {
    return fread(dst, 1, n, f) == n ? 0 : -1;
}
static int emb_read_u32(FILE *f, uint32_t *v) { return emb_fread_exact(f, v, 4); }
static int emb_read_u64(FILE *f, uint64_t *v) { return emb_fread_exact(f, v, 8); }
static int emb_read_f32(FILE *f, float    *v) { return emb_fread_exact(f, v, 4); }

static int emb_read_str(FILE *f, char *buf, size_t cap) {
    uint64_t len = 0;
    if (emb_read_u64(f, &len) != 0) return -1;
    size_t keep = (len < cap - 1) ? (size_t)len : (cap - 1);
    if (keep > 0 && emb_fread_exact(f, buf, keep) != 0) return -1;
    buf[keep] = '\0';
    if (len > keep) {
        if (fseeko(f, (off_t)(len - keep), SEEK_CUR) != 0) return -1;
    }
    return 0;
}

static int emb_skip_val(FILE *f, uint32_t vtype) {
    switch (vtype) {
        case EMB_GT_UINT8: case EMB_GT_INT8: case EMB_GT_BOOL:
            return fseeko(f, 1, SEEK_CUR) == 0 ? 0 : -1;
        case EMB_GT_UINT16: case EMB_GT_INT16:
            return fseeko(f, 2, SEEK_CUR) == 0 ? 0 : -1;
        case EMB_GT_UINT32: case EMB_GT_INT32: case EMB_GT_FLOAT32:
            return fseeko(f, 4, SEEK_CUR) == 0 ? 0 : -1;
        case EMB_GT_UINT64: case EMB_GT_INT64: case EMB_GT_FLOAT64:
            return fseeko(f, 8, SEEK_CUR) == 0 ? 0 : -1;
        case EMB_GT_STRING: {
            uint64_t len = 0;
            if (emb_read_u64(f, &len) != 0) return -1;
            return fseeko(f, (off_t)len, SEEK_CUR) == 0 ? 0 : -1;
        }
        case EMB_GT_ARRAY: {
            uint32_t et = 0;
            uint64_t cnt = 0;
            if (emb_read_u32(f, &et) != 0 || emb_read_u64(f, &cnt) != 0) return -1;
            if (et == EMB_GT_STRING || et == EMB_GT_ARRAY) {
                for (uint64_t i = 0; i < cnt; i++) {
                    if (emb_skip_val(f, et) != 0) return -1;
                }
                return 0;
            }
            size_t esz = 0;
            if (et == EMB_GT_UINT8 || et == EMB_GT_INT8 || et == EMB_GT_BOOL) esz = 1;
            else if (et == EMB_GT_UINT16 || et == EMB_GT_INT16) esz = 2;
            else if (et == EMB_GT_UINT32 || et == EMB_GT_INT32 || et == EMB_GT_FLOAT32) esz = 4;
            else if (et == EMB_GT_UINT64 || et == EMB_GT_INT64 || et == EMB_GT_FLOAT64) esz = 8;
            else return -1;
            return fseeko(f, (off_t)(cnt * esz), SEEK_CUR) == 0 ? 0 : -1;
        }
        default:
            return -1;
    }
}

static int emb_read_int_val(FILE *f, uint32_t vtype, int64_t *out) {
    uint32_t u32; int32_t i32; uint64_t u64; int64_t i64;
    if (vtype == EMB_GT_UINT32) { if (emb_read_u32(f, &u32)) return -1; *out = (int64_t)u32; return 0; }
    if (vtype == EMB_GT_INT32)  { if (emb_fread_exact(f, &i32, 4)) return -1; *out = (int64_t)i32; return 0; }
    if (vtype == EMB_GT_UINT64) { if (emb_read_u64(f, &u64)) return -1; *out = (int64_t)u64; return 0; }
    if (vtype == EMB_GT_INT64)  { if (emb_fread_exact(f, &i64, 8)) return -1; *out = i64; return 0; }
    return emb_skip_val(f, vtype);
}

struct EmbTensorInfo {
    char     name[128];
    uint32_t n_dims;
    uint64_t ne[4];
    uint32_t type;
    uint64_t offset;
};

static size_t emb_tensor_nbytes(const EmbTensorInfo *ti) {
    uint64_t nelem = 1;
    for (uint32_t i = 0; i < ti->n_dims; i++) nelem *= ti->ne[i];
    if (ti->type == EMB_TYPE_F32)  return (size_t)(nelem * 4ULL);
    if (ti->type == EMB_TYPE_F16)  return (size_t)(nelem * 2ULL);
    if (ti->type == EMB_TYPE_Q8_0) return (size_t)((nelem / 32ULL) * 34ULL);
    return 0;
}

static const EmbTensorInfo *emb_find_tensor(const EmbTensorInfo *ts, uint64_t n, const char *name) {
    for (uint64_t i = 0; i < n; i++) {
        if (strcmp(ts[i].name, name) == 0) return &ts[i];
    }
    return NULL;
}

static int emb_load_f32_vec(FILE *f, uint64_t data_base, const EmbTensorInfo *ti,
                            float **d_out, size_t *vram_acc) {
    if (!ti) return -1;
    uint64_t nelem = 1;
    for (uint32_t i = 0; i < ti->n_dims; i++) nelem *= ti->ne[i];
    size_t nbytes = emb_tensor_nbytes(ti);
    uint8_t *raw = (uint8_t *)malloc(nbytes);
    if (!raw) return -2;
    if (fseeko(f, (off_t)(data_base + ti->offset), SEEK_SET) != 0 ||
        emb_fread_exact(f, raw, nbytes) != 0) {
        free(raw);
        return -3;
    }
    float *h_f32 = NULL;
    if (ti->type == EMB_TYPE_F32) {
        h_f32 = (float *)raw;
    } else if (ti->type == EMB_TYPE_F16) {
        h_f32 = (float *)malloc((size_t)nelem * sizeof(float));
        if (!h_f32) { free(raw); return -4; }
        const uint16_t *src = (const uint16_t *)raw;
        for (uint64_t i = 0; i < nelem; i++) h_f32[i] = emb_f16_to_f32_host(src[i]);
        free(raw);
    } else {
        free(raw);
        return -5;
    }
    size_t gpu_bytes = (size_t)nelem * sizeof(float);
    if (cudaMalloc(d_out, gpu_bytes) != cudaSuccess) { free(h_f32); return -6; }
    cudaMemcpy(*d_out, h_f32, gpu_bytes, cudaMemcpyHostToDevice);
    free(h_f32);
    *vram_acc += gpu_bytes;
    return 0;
}

static int emb_load_weight(FILE *f, uint64_t data_base, const EmbTensorInfo *ti,
                           int q8_resident, EmbWeight *out, size_t *vram_acc) {
    if (!ti || ti->n_dims < 2) return -1;
    uint32_t cols = (uint32_t)ti->ne[0]; /* K */
    uint32_t rows = (uint32_t)ti->ne[1]; /* N */
    size_t nbytes = emb_tensor_nbytes(ti);
    uint8_t *raw = (uint8_t *)malloc(nbytes);
    if (!raw) return -2;
    if (fseeko(f, (off_t)(data_base + ti->offset), SEEK_SET) != 0 ||
        emb_fread_exact(f, raw, nbytes) != 0) {
        free(raw);
        return -3;
    }
    out->rows = rows;
    out->cols = cols;

    if (ti->type == EMB_TYPE_Q8_0 && q8_resident) {
        out->is_q8 = 1;
        if (cudaMalloc(&out->d_ptr, nbytes) != cudaSuccess) { free(raw); return -4; }
        cudaMemcpy(out->d_ptr, raw, nbytes, cudaMemcpyHostToDevice);
        free(raw);
        *vram_acc += nbytes;
        return 0;
    }

    out->is_q8 = 0;
    size_t nelem = (size_t)rows * (size_t)cols;
    size_t f16_bytes = nelem * sizeof(uint16_t);
    uint16_t *h_f16 = NULL;
    if (ti->type == EMB_TYPE_F16) {
        h_f16 = (uint16_t *)raw;
    } else if (ti->type == EMB_TYPE_F32) {
        h_f16 = (uint16_t *)malloc(f16_bytes);
        if (!h_f16) { free(raw); return -5; }
        const float *src = (const float *)raw;
        for (size_t i = 0; i < nelem; i++) h_f16[i] = emb_f32_to_f16_host(src[i]);
        free(raw);
    } else if (ti->type == EMB_TYPE_Q8_0) {
        h_f16 = (uint16_t *)malloc(f16_bytes);
        if (!h_f16) { free(raw); return -6; }
        size_t n_blk = nelem / 32u;
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = raw + b * 34u;
            uint16_t d_bits;
            memcpy(&d_bits, bp, 2);
            float d = emb_f16_to_f32_host(d_bits);
            const int8_t *qs = (const int8_t *)(bp + 2);
            uint16_t *dst = h_f16 + b * 32u;
            for (int k = 0; k < 32; k++) dst[k] = emb_f32_to_f16_host(d * (float)qs[k]);
        }
        free(raw);
    } else {
        free(raw);
        return -7;
    }
    if (cudaMalloc(&out->d_ptr, f16_bytes) != cudaSuccess) { free(h_f16); return -8; }
    cudaMemcpy(out->d_ptr, h_f16, f16_bytes, cudaMemcpyHostToDevice);
    free(h_f16);
    *vram_acc += f16_bytes;
    return 0;
}

/* ── Qwen3 Encoder CUDA Kernels ──────────────────────────────────────────── */

/* Gather token embeddings from Q8_0 [n_vocab, D] -> x[T, D] FP32 */
__global__ void k_emb_gather_q8(
    const uint8_t * __restrict__ tok_embd,
    const int32_t * __restrict__ tok_ids,
    float         * __restrict__ out_x,
    int T, int D, int n_vocab
) {
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = tok_ids[t];
    if (tid < 0 || tid >= n_vocab) tid = 0;
    int blocks_per_row = D >> 5;
    size_t row_bytes = (size_t)blocks_per_row * 34u;
    const uint8_t *row_ptr = tok_embd + (size_t)tid * row_bytes;
    float *dst = out_x + (size_t)t * D;

    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        int blk  = d >> 5;
        int lane = d & 31;
        const uint8_t *bp = row_ptr + (size_t)blk * 34u;
        uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float scale = __half2float(__ushort_as_half(d_bits));
        int8_t q = (int8_t)bp[2 + lane];
        dst[d] = scale * (float)q;
    }
}

/* RMSNorm on [T, D] FP32 -> FP32 */
__global__ void k_emb_rmsnorm(
    float       * __restrict__ y,
    const float * __restrict__ x,
    const float * __restrict__ w,
    int D, float eps
) {
    int t = blockIdx.x;
    const float *xt = x + (size_t)t * D;
    float       *yt = y + (size_t)t * D;
    double sum = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        double v = (double)xt[i];
        sum += v * v;
    }
    __shared__ double s_sum[8];
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0) s_sum[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        int nw = blockDim.x >> 5;
        for (int k = 0; k < nw; k++) tot += s_sum[k];
        s_sum[0] = (double)(1.0f / sqrtf((float)(tot / (double)D) + eps));
    }
    __syncthreads();
    float sc = (float)s_sum[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        yt[i] = (xt[i] * sc) * w[i];
    }
}

/* Fast register-only fused Q8_0 weight [N, K] x FP32 input [T, K] -> FP32 output [T, N].
 * Processes up to 4 tokens per blockIdx.y with ZERO local-memory spills (pure register accumulators).
 * Reads each Q8_0 weight block ONCE across 4 tokens (1 warp = 1 output row). */
__global__ void k_emb_q8_gemm_t4(
    const uint8_t * __restrict__ W_q8, /* [N, K/32 * 34] */
    const float   * __restrict__ X,    /* [T, K] */
    float         * __restrict__ Y,    /* [T, N] */
    int T, int N, int K, int add_residual
) {
    int warp_in_blk = threadIdx.x >> 5;
    int lane        = threadIdx.x & 31;
    int row         = blockIdx.x * (blockDim.x >> 5) + warp_in_blk;
    if (row >= N) return;

    int t0 = blockIdx.y * 4;
    int rem = T - t0;
    if (rem <= 0) return;

    int n_blk = K >> 5;
    const uint8_t *w_row = W_q8 + (size_t)row * (size_t)n_blk * 34u;
    const float *x0 = X + (size_t)(t0 + 0) * K;
    const float *x1 = (rem > 1) ? (X + (size_t)(t0 + 1) * K) : x0;
    const float *x2 = (rem > 2) ? (X + (size_t)(t0 + 2) * K) : x0;
    const float *x3 = (rem > 3) ? (X + (size_t)(t0 + 3) * K) : x0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int b = 0; b < n_blk; b++) {
        const uint8_t *bp = w_row + (size_t)b * 34u;
        uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
        float d = __half2float(__ushort_as_half(d_bits));
        float w = d * (float)((int8_t)bp[2 + lane]);
        int k_idx = (b << 5) + lane;
        a0 += w * x0[k_idx];
        if (rem > 1) a1 += w * x1[k_idx];
        if (rem > 2) a2 += w * x2[k_idx];
        if (rem > 3) a3 += w * x3[k_idx];
    }

    for (int off = 16; off > 0; off >>= 1) {
        a0 += __shfl_xor_sync(0xFFFFFFFFu, a0, off);
        if (rem > 1) a1 += __shfl_xor_sync(0xFFFFFFFFu, a1, off);
        if (rem > 2) a2 += __shfl_xor_sync(0xFFFFFFFFu, a2, off);
        if (rem > 3) a3 += __shfl_xor_sync(0xFFFFFFFFu, a3, off);
    }

    if (lane == 0) {
        if (add_residual) {
            Y[(size_t)(t0 + 0) * N + row] += a0;
            if (rem > 1) Y[(size_t)(t0 + 1) * N + row] += a1;
            if (rem > 2) Y[(size_t)(t0 + 2) * N + row] += a2;
            if (rem > 3) Y[(size_t)(t0 + 3) * N + row] += a3;
        } else {
            Y[(size_t)(t0 + 0) * N + row] = a0;
            if (rem > 1) Y[(size_t)(t0 + 1) * N + row] = a1;
            if (rem > 2) Y[(size_t)(t0 + 2) * N + row] = a2;
            if (rem > 3) Y[(size_t)(t0 + 3) * N + row] = a3;
        }
    }
}

/* On-the-fly Q8_0 -> FP16 dequantization (8 Q8_0 blocks / 256 threads per CTA) */
__global__ void k_emb_dequant_q8_to_f16(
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

__global__ void k_emb_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

/* Per-head QK-Norm (RMSNorm over d_head=128) + NeoX half-split RoPE (theta=1e6)
 * Grid: (T, n_head + n_head_kv), blockDim: d_head (128). */
__global__ void k_emb_qk_norm_rope(
    float         * __restrict__ q_buf, /* [T, n_head * d_head] */
    float         * __restrict__ k_buf, /* [T, n_head_kv * d_head] */
    const float   * __restrict__ q_norm,
    const float   * __restrict__ k_norm,
    const int32_t * __restrict__ local_pos, /* [T] */
    int n_head, int n_head_kv, int d_head, float eps, float rope_theta
) {
    int t   = blockIdx.x;
    int bid = blockIdx.y;
    int i   = threadIdx.x;
    if (i >= d_head) return;

    int is_k = (bid >= n_head);
    int h    = is_k ? (bid - n_head) : bid;
    float *vec = is_k
        ? (k_buf + ((size_t)t * n_head_kv + h) * d_head)
        : (q_buf + ((size_t)t * n_head    + h) * d_head);
    const float *nw = is_k ? k_norm : q_norm;

    __shared__ float  s_v[128];
    __shared__ double s_rms[4];
    float val = vec[i];
    double sq = (double)val * (double)val;
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0) {
        double tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)d_head) + eps));
    }
    __syncthreads();
    s_v[i] = (val * (float)s_rms[0]) * nw[i];
    __syncthreads();

    int half_d = d_head >> 1;
    int pos = local_pos[t];
    if (i < half_d) {
        double theta = (double)pos * pow((double)rope_theta, -2.0 * (double)i / (double)d_head);
        float sn = sinf((float)theta);
        float cs = cosf((float)theta);
        float x0 = s_v[i];
        float x1 = s_v[i + half_d];
        vec[i]          = x0 * cs - x1 * sn;
        vec[i + half_d] = x0 * sn + x1 * cs;
    }
}

/* Packed Causal GQA FlashAttention (online softmax, O(1) memory, FP32 accuracy)
 * Grid: (T, n_head), blockDim: d_head (128). */
__global__ void k_emb_causal_gqa_attn(
    const float   * __restrict__ q_buf,      /* [T, n_head * d_head] */
    const float   * __restrict__ k_buf,      /* [T, n_head_kv * d_head] */
    const float   * __restrict__ v_buf,      /* [T, n_head_kv * d_head] */
    const int32_t * __restrict__ seq_starts, /* [T] start token index of this token's sequence */
    float         * __restrict__ out_buf,    /* [T, n_head * d_head] */
    int n_head, int n_head_kv, int d_head
) {
    int t  = blockIdx.x;
    int h  = blockIdx.y;
    int d  = threadIdx.x;
    if (d >= d_head) return;

    int group = n_head / n_head_kv;
    int kh    = h / group;
    int j0    = seq_starts[t];
    float scale = rsqrtf((float)d_head);

    float q_val = q_buf[((size_t)t * n_head + h) * d_head + d];
    float acc   = 0.0f;
    float m_cur = -1.0e30f;
    float l_cur = 0.0f;

    __shared__ float s_w[4];
    __shared__ float s_ctrl[2]; /* [0]=alpha, [1]=p */
    int lane = d & 31, wid = d >> 5;

    for (int j = j0; j <= t; j++) {
        float k_val = k_buf[((size_t)j * n_head_kv + kh) * d_head + d];
        float dot   = q_val * k_val;
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        if (lane == 0) s_w[wid] = dot;
        __syncthreads();
        if (d == 0) {
            float sc = (s_w[0] + s_w[1] + s_w[2] + s_w[3]) * scale;
            float m_new = fmaxf(m_cur, sc);
            float alpha = expf(m_cur - m_new);
            float p     = expf(sc - m_new);
            l_cur = l_cur * alpha + p;
            m_cur = m_new;
            s_ctrl[0] = alpha;
            s_ctrl[1] = p;
        }
        __syncthreads();
        float v_val = v_buf[((size_t)j * n_head_kv + kh) * d_head + d];
        acc = acc * s_ctrl[0] + s_ctrl[1] * v_val;
    }
    if (d == 0) s_ctrl[0] = (l_cur > 0.0f) ? (1.0f / l_cur) : 0.0f;
    __syncthreads();
    out_buf[((size_t)t * n_head + h) * d_head + d] = acc * s_ctrl[0];
}

/* SwiGLU: gate[i] = silu(gate[i]) * up[i] */
__global__ void k_emb_swiglu(float * __restrict__ gate, const float * __restrict__ up, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        gate[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

/* Final Last-Token RMSNorm + Full L2-Norm (1024-dim FP32) + MRL-64 L2-Norm (64-dim FP16)
 * Grid: B, blockDim: 256. */
__global__ void k_emb_pool_last_norm_mrl(
    const float   * __restrict__ x,            /* [T, D] */
    const float   * __restrict__ out_norm_w,   /* [D] */
    const int32_t * __restrict__ last_tok_idx, /* [B] */
    float         * __restrict__ out_full_f32, /* [B, D] */
    uint16_t      * __restrict__ out_mrl64_f16,/* [B, 64] */
    int D, float eps
) {
    int b = blockIdx.x;
    int t = last_tok_idx[b];
    const float *xt = x + (size_t)t * D;

    __shared__ double s_sum[8];
    __shared__ float  s_vec[1024]; /* D == 1024 */
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw   = blockDim.x >> 5;

    /* 1. RMSNorm */
    double sq = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        double v = (double)xt[i];
        sq += v * v;
    }
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_sum[wid] = sq;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int k = 0; k < nw; k++) tot += s_sum[k];
        s_sum[0] = (double)(1.0f / sqrtf((float)(tot / (double)D) + eps));
    }
    __syncthreads();
    float rms_sc = (float)s_sum[0];

    /* 2. Full-dim L2 norm */
    double l2_full = 0.0;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (xt[i] * rms_sc) * out_norm_w[i];
        s_vec[i] = v;
        l2_full += (double)v * (double)v;
    }
    for (int off = 16; off > 0; off >>= 1) l2_full += __shfl_xor_sync(0xFFFFFFFFu, l2_full, off);
    if (lane == 0) s_sum[wid] = l2_full;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = 0.0;
        for (int k = 0; k < nw; k++) tot += s_sum[k];
        s_sum[0] = (tot > 1e-24) ? (1.0 / sqrt(tot)) : 0.0;
    }
    __syncthreads();
    float inv_full = (float)s_sum[0];

    float *dst_full = out_full_f32 + (size_t)b * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        dst_full[i] = s_vec[i] * inv_full;
    }

    /* 3. MRL-64 prefix L2 norm -> FP16 */
    double l2_mrl = 0.0;
    if (threadIdx.x < 64) {
        double v = (double)s_vec[threadIdx.x];
        l2_mrl = v * v;
    }
    for (int off = 16; off > 0; off >>= 1) l2_mrl += __shfl_xor_sync(0xFFFFFFFFu, l2_mrl, off);
    if (lane == 0) s_sum[wid] = l2_mrl;
    __syncthreads();
    if (threadIdx.x == 0) {
        double tot = s_sum[0] + s_sum[1]; /* threads 0..63 are warps 0 and 1 */
        s_sum[0] = (tot > 1e-24) ? (1.0 / sqrt(tot)) : 0.0;
    }
    __syncthreads();
    if (threadIdx.x < 64) {
        float v = s_vec[threadIdx.x] * (float)s_sum[0];
        out_mrl64_f16[(size_t)b * 64u + threadIdx.x] = __half_as_ushort(__float2half_rn(v));
    }
}

/* Linear dispatch helper: Y[T, N] = X[T, K] @ W[N, K]^T (+ Y if add_residual) */
static int emb_linear(
    EmbCtx *ctx, const EmbWeight *w, const float *d_x, float *d_y, int T, int add_residual
) {
    int N = (int)w->rows;
    int K = (int)w->cols;
    if (w->is_q8 && T <= 24) {
        int threads = 128; /* 4 warps = 4 rows/block */
        dim3 grid((N + 3) / 4, (T + 3) / 4);
        k_emb_q8_gemm_t4<<<grid, threads, 0, ctx->stream>>>(
            (const uint8_t *)w->d_ptr, d_x, d_y, T, N, K, add_residual
        );
        return 0;
    }

    const __half *d_w_f16 = NULL;
    if (w->is_q8) {
        uint32_t n_blocks = (uint32_t)(((size_t)N * (size_t)K) / 32u);
        uint32_t grid_dq  = (n_blocks + 7u) / 8u;
        k_emb_dequant_q8_to_f16<<<grid_dq, 256, 0, ctx->stream>>>(
            (const uint8_t *)w->d_ptr, ctx->d_deq_w, n_blocks
        );
        d_w_f16 = ctx->d_deq_w;
    } else {
        d_w_f16 = (const __half *)w->d_ptr;
    }

    size_t x_elems = (size_t)T * (size_t)K;
    int x_blks = (int)((x_elems + 255u) / 256u);
    k_emb_f32_to_f16<<<x_blks, 256, 0, ctx->stream>>>(d_x, ctx->d_x_h, x_elems);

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
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -1;
}

static int emb_ensure_scratch(EmbCtx *ctx, int T, int B) {
    if (T <= ctx->cap_tok && B <= ctx->cap_batch) return 0;
    int new_T = (T > ctx->cap_tok) ? ((T < 512) ? 512 : T) : ctx->cap_tok;
    int new_B = (B > ctx->cap_batch) ? ((B < 64) ? 64 : B) : ctx->cap_batch;

    if (new_T > ctx->cap_tok) {
        if (ctx->d_tok_ids)       cudaFree(ctx->d_tok_ids);
        if (ctx->d_tok_seq_start) cudaFree(ctx->d_tok_seq_start);
        if (ctx->d_tok_local_pos) cudaFree(ctx->d_tok_local_pos);
        if (ctx->d_x)             cudaFree(ctx->d_x);
        if (ctx->d_xn)            cudaFree(ctx->d_xn);
        if (ctx->d_x_h)           cudaFree(ctx->d_x_h);
        if (ctx->d_q)             cudaFree(ctx->d_q);
        if (ctx->d_k)             cudaFree(ctx->d_k);
        if (ctx->d_v)             cudaFree(ctx->d_v);
        if (ctx->d_attn)          cudaFree(ctx->d_attn);
        if (ctx->d_gate)          cudaFree(ctx->d_gate);
        if (ctx->d_up)            cudaFree(ctx->d_up);

        int D      = ctx->n_embd;
        int q_dim  = ctx->n_head * ctx->d_head;
        int kv_dim = ctx->n_head_kv * ctx->d_head;
        int F      = ctx->n_ff;
        int max_k  = F > q_dim ? F : q_dim;
        if (D > max_k) max_k = D;

        if (cudaMalloc(&ctx->d_tok_ids,       (size_t)new_T * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_tok_seq_start, (size_t)new_T * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_tok_local_pos, (size_t)new_T * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_x,             (size_t)new_T * D * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_xn,            (size_t)new_T * D * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_x_h,           (size_t)new_T * max_k * sizeof(__half)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_q,             (size_t)new_T * q_dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_k,             (size_t)new_T * kv_dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_v,             (size_t)new_T * kv_dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_attn,          (size_t)new_T * q_dim * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_gate,          (size_t)new_T * F * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_up,            (size_t)new_T * F * sizeof(float)) != cudaSuccess) return -1;
        ctx->cap_tok = new_T;
    }

    if (new_B > ctx->cap_batch) {
        if (ctx->d_last_tok_idx) cudaFree(ctx->d_last_tok_idx);
        if (ctx->d_out_f32)      cudaFree(ctx->d_out_f32);
        if (ctx->d_out_mrl)      cudaFree(ctx->d_out_mrl);
        if (cudaMalloc(&ctx->d_last_tok_idx, (size_t)new_B * sizeof(int32_t)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_out_f32,      (size_t)new_B * ctx->n_embd * sizeof(float)) != cudaSuccess) return -1;
        if (cudaMalloc(&ctx->d_out_mrl,      (size_t)new_B * 64u * sizeof(uint16_t)) != cudaSuccess) return -1;
        ctx->cap_batch = new_B;
    }
    return 0;
}

extern "C" void awzeal_embed_free(void) {
    if (!g_emb) return;
    EmbCtx *c = g_emb;
    if (c->d_tok_embd) cudaFree(c->d_tok_embd);
    if (c->d_out_norm) cudaFree(c->d_out_norm);
    if (c->layers) {
        for (int l = 0; l < c->n_layer; l++) {
            EmbLayer *L = &c->layers[l];
            if (L->d_attn_norm)  cudaFree(L->d_attn_norm);
            if (L->d_q_norm)     cudaFree(L->d_q_norm);
            if (L->d_k_norm)     cudaFree(L->d_k_norm);
            if (L->d_ffn_norm)   cudaFree(L->d_ffn_norm);
            if (L->q_w.d_ptr)    cudaFree(L->q_w.d_ptr);
            if (L->k_w.d_ptr)    cudaFree(L->k_w.d_ptr);
            if (L->v_w.d_ptr)    cudaFree(L->v_w.d_ptr);
            if (L->o_w.d_ptr)    cudaFree(L->o_w.d_ptr);
            if (L->gate_w.d_ptr) cudaFree(L->gate_w.d_ptr);
            if (L->up_w.d_ptr)   cudaFree(L->up_w.d_ptr);
            if (L->down_w.d_ptr) cudaFree(L->down_w.d_ptr);
        }
        free(c->layers);
    }
    if (c->d_tok_ids)       cudaFree(c->d_tok_ids);
    if (c->d_tok_seq_start) cudaFree(c->d_tok_seq_start);
    if (c->d_tok_local_pos) cudaFree(c->d_tok_local_pos);
    if (c->d_last_tok_idx)  cudaFree(c->d_last_tok_idx);
    if (c->d_x)             cudaFree(c->d_x);
    if (c->d_xn)            cudaFree(c->d_xn);
    if (c->d_x_h)           cudaFree(c->d_x_h);
    if (c->d_q)             cudaFree(c->d_q);
    if (c->d_k)             cudaFree(c->d_k);
    if (c->d_v)             cudaFree(c->d_v);
    if (c->d_attn)          cudaFree(c->d_attn);
    if (c->d_gate)          cudaFree(c->d_gate);
    if (c->d_up)            cudaFree(c->d_up);
    if (c->d_out_f32)       cudaFree(c->d_out_f32);
    if (c->d_out_mrl)       cudaFree(c->d_out_mrl);
    if (c->d_deq_w)         cudaFree(c->d_deq_w);
    if (c->cublas)          cublasDestroy(c->cublas);
    if (c->stream)          cudaStreamDestroy(c->stream);
    free(c);
    g_emb = NULL;
}

extern "C" int awzeal_embed_load(const char *gguf_path, int q8_resident) {
    if (!gguf_path || !*gguf_path) return -1;
    if (g_emb) awzeal_embed_free();

    FILE *f = fopen(gguf_path, "rb");
    if (!f) return -2;

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (emb_read_u32(f, &magic) || magic != EMB_GGUF_MAGIC ||
        emb_read_u32(f, &version) || version < 2 || version > 3 ||
        emb_read_u64(f, &n_tensors) || emb_read_u64(f, &n_kv)) {
        fclose(f);
        return -3;
    }

    EmbCtx *ctx = (EmbCtx *)calloc(1, sizeof(EmbCtx));
    if (!ctx) { fclose(f); return -4; }
    ctx->q8_resident  = q8_resident ? 1 : 0;
    ctx->n_layer      = 28;
    ctx->n_embd       = 1024;
    ctx->n_ff         = 3072;
    ctx->n_head       = 16;
    ctx->n_head_kv    = 8;
    ctx->d_head       = 128;
    ctx->n_vocab      = 151669;
    ctx->pooling_type = 3;
    ctx->eos_token_id = 151643;
    ctx->eps          = 1e-6f;
    ctx->rope_theta   = 1000000.0f;

    uint32_t alignment = 32;
    char key[256];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint32_t vtype = 0;
        if (emb_read_str(f, key, sizeof(key)) || emb_read_u32(f, &vtype)) {
            fclose(f); free(ctx); return -5;
        }
        int64_t iv = 0;
        float fv = 0.0f;
        if (strcmp(key, "general.alignment") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            if (iv > 0) alignment = (uint32_t)iv;
        } else if (strcmp(key, "qwen3.block_count") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            ctx->n_layer = (int)iv;
        } else if (strcmp(key, "qwen3.embedding_length") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            ctx->n_embd = (int)iv;
        } else if (strcmp(key, "qwen3.feed_forward_length") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            ctx->n_ff = (int)iv;
        } else if (strcmp(key, "qwen3.attention.head_count") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            ctx->n_head = (int)iv;
        } else if (strcmp(key, "qwen3.attention.head_count_kv") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            ctx->n_head_kv = (int)iv;
        } else if (strcmp(key, "qwen3.attention.key_length") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            ctx->d_head = (int)iv;
        } else if (strcmp(key, "qwen3.pooling_type") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            ctx->pooling_type = (int)iv;
        } else if (strcmp(key, "tokenizer.ggml.eos_token_id") == 0) {
            if (emb_read_int_val(f, vtype, &iv)) { fclose(f); free(ctx); return -5; }
            ctx->eos_token_id = (int)iv;
        } else if (strcmp(key, "qwen3.rope.freq_base") == 0 && vtype == EMB_GT_FLOAT32) {
            if (emb_read_f32(f, &fv)) { fclose(f); free(ctx); return -5; }
            ctx->rope_theta = fv;
        } else if (strcmp(key, "qwen3.attention.layer_norm_rms_epsilon") == 0 && vtype == EMB_GT_FLOAT32) {
            if (emb_read_f32(f, &fv)) { fclose(f); free(ctx); return -5; }
            ctx->eps = fv;
        } else {
            if (emb_skip_val(f, vtype)) { fclose(f); free(ctx); return -5; }
        }
    }

    EmbTensorInfo *ts = (EmbTensorInfo *)calloc((size_t)n_tensors, sizeof(EmbTensorInfo));
    if (!ts) { fclose(f); free(ctx); return -6; }
    for (uint64_t i = 0; i < n_tensors; i++) {
        if (emb_read_str(f, ts[i].name, sizeof(ts[i].name)) ||
            emb_read_u32(f, &ts[i].n_dims) || ts[i].n_dims > 4) {
            free(ts); fclose(f); free(ctx); return -7;
        }
        for (uint32_t d = 0; d < ts[i].n_dims; d++) {
            if (emb_read_u64(f, &ts[i].ne[d])) { free(ts); fclose(f); free(ctx); return -7; }
        }
        if (emb_read_u32(f, &ts[i].type) || emb_read_u64(f, &ts[i].offset)) {
            free(ts); fclose(f); free(ctx); return -7;
        }
    }

    off_t cur = ftello(f);
    uint64_t data_base = (((uint64_t)cur + alignment - 1ULL) / alignment) * alignment;

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cublasCreate(&ctx->cublas) != CUBLAS_STATUS_SUCCESS) {
        free(ts); fclose(f); g_emb = ctx; awzeal_embed_free(); return -8;
    }
    cublasSetStream(ctx->cublas, ctx->stream);

    /* Load token_embd.weight as raw Q8_0 on GPU */
    const EmbTensorInfo *te = emb_find_tensor(ts, n_tensors, "token_embd.weight");
    if (!te || te->type != EMB_TYPE_Q8_0) {
        free(ts); fclose(f); g_emb = ctx; awzeal_embed_free(); return -9;
    }
    ctx->n_vocab = (int)te->ne[1];
    ctx->tok_embd_type = (int)te->type;
    {
        size_t nb = emb_tensor_nbytes(te);
        uint8_t *raw = (uint8_t *)malloc(nb);
        if (!raw || fseeko(f, (off_t)(data_base + te->offset), SEEK_SET) != 0 ||
            emb_fread_exact(f, raw, nb) != 0 ||
            cudaMalloc(&ctx->d_tok_embd, nb) != cudaSuccess) {
            if (raw) free(raw);
            free(ts); fclose(f); g_emb = ctx; awzeal_embed_free(); return -10;
        }
        cudaMemcpy(ctx->d_tok_embd, raw, nb, cudaMemcpyHostToDevice);
        free(raw);
        ctx->vram_weights_bytes += nb;
    }

    /* Load output_norm.weight */
    if (emb_load_f32_vec(f, data_base, emb_find_tensor(ts, n_tensors, "output_norm.weight"),
                         &ctx->d_out_norm, &ctx->vram_weights_bytes) != 0) {
        free(ts); fclose(f); g_emb = ctx; awzeal_embed_free(); return -11;
    }

    /* Load all 28 layers */
    ctx->layers = (EmbLayer *)calloc((size_t)ctx->n_layer, sizeof(EmbLayer));
    if (!ctx->layers) { free(ts); fclose(f); g_emb = ctx; awzeal_embed_free(); return -12; }

    char tname[128];
    for (int l = 0; l < ctx->n_layer; l++) {
        EmbLayer *L = &ctx->layers[l];
        snprintf(tname, sizeof(tname), "blk.%d.attn_norm.weight", l);
        if (emb_load_f32_vec(f, data_base, emb_find_tensor(ts, n_tensors, tname), &L->d_attn_norm, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.attn_q_norm.weight", l);
        if (emb_load_f32_vec(f, data_base, emb_find_tensor(ts, n_tensors, tname), &L->d_q_norm, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.attn_k_norm.weight", l);
        if (emb_load_f32_vec(f, data_base, emb_find_tensor(ts, n_tensors, tname), &L->d_k_norm, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_norm.weight", l);
        if (emb_load_f32_vec(f, data_base, emb_find_tensor(ts, n_tensors, tname), &L->d_ffn_norm, &ctx->vram_weights_bytes)) goto fail_layers;

        snprintf(tname, sizeof(tname), "blk.%d.attn_q.weight", l);
        if (emb_load_weight(f, data_base, emb_find_tensor(ts, n_tensors, tname), ctx->q8_resident, &L->q_w, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.attn_k.weight", l);
        if (emb_load_weight(f, data_base, emb_find_tensor(ts, n_tensors, tname), ctx->q8_resident, &L->k_w, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.attn_v.weight", l);
        if (emb_load_weight(f, data_base, emb_find_tensor(ts, n_tensors, tname), ctx->q8_resident, &L->v_w, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.attn_output.weight", l);
        if (emb_load_weight(f, data_base, emb_find_tensor(ts, n_tensors, tname), ctx->q8_resident, &L->o_w, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_gate.weight", l);
        if (emb_load_weight(f, data_base, emb_find_tensor(ts, n_tensors, tname), ctx->q8_resident, &L->gate_w, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_up.weight", l);
        if (emb_load_weight(f, data_base, emb_find_tensor(ts, n_tensors, tname), ctx->q8_resident, &L->up_w, &ctx->vram_weights_bytes)) goto fail_layers;
        snprintf(tname, sizeof(tname), "blk.%d.ffn_down.weight", l);
        if (emb_load_weight(f, data_base, emb_find_tensor(ts, n_tensors, tname), ctx->q8_resident, &L->down_w, &ctx->vram_weights_bytes)) goto fail_layers;
    }

    /* Dequant scratch for Q8_0 cuBLAS path */
    ctx->cap_deq_w = (size_t)ctx->n_ff * (size_t)ctx->n_embd;
    if ((size_t)(ctx->n_head * ctx->d_head) * (size_t)ctx->n_embd > ctx->cap_deq_w) {
        ctx->cap_deq_w = (size_t)(ctx->n_head * ctx->d_head) * (size_t)ctx->n_embd;
    }
    if (cudaMalloc(&ctx->d_deq_w, ctx->cap_deq_w * sizeof(__half)) != cudaSuccess) goto fail_layers;

    if (emb_ensure_scratch(ctx, 512, 32) != 0) goto fail_layers;

    free(ts);
    fclose(f);
    ctx->ready = 1;
    g_emb = ctx;
    return 0;

fail_layers:
    free(ts);
    fclose(f);
    g_emb = ctx;
    awzeal_embed_free();
    return -13;
}

extern "C" int awzeal_embed_is_ready(void) {
    return (g_emb && g_emb->ready) ? 1 : 0;
}

extern "C" int awzeal_embed_dims(int *out_full_dim, int *out_mrl_dim, int *out_n_layer, int *out_vocab_size) {
    if (!g_emb || !g_emb->ready) return -1;
    if (out_full_dim)   *out_full_dim   = g_emb->n_embd;
    if (out_mrl_dim)    *out_mrl_dim    = 64;
    if (out_n_layer)    *out_n_layer    = g_emb->n_layer;
    if (out_vocab_size) *out_vocab_size = g_emb->n_vocab;
    return 0;
}

extern "C" size_t awzeal_embed_vram_bytes(void) {
    return (g_emb && g_emb->ready) ? g_emb->vram_weights_bytes : 0;
}

extern "C" int awzeal_embed_forward_batch_ids(
    const int32_t *token_ids,
    const int32_t *seq_lens,
    int            batch_size,
    float         *out_full_f32,
    uint16_t      *out_mrl64_fp16
) {
    if (!g_emb || !g_emb->ready) return -1;
    if (!token_ids || !seq_lens || batch_size <= 0) return -2;

    EmbCtx *ctx = g_emb;
    int total_T = 0;
    for (int b = 0; b < batch_size; b++) {
        if (seq_lens[b] <= 0) return -3;
        total_T += seq_lens[b];
    }
    if (emb_ensure_scratch(ctx, total_T, batch_size) != 0) return -4;

    int32_t *h_starts = (int32_t *)malloc((size_t)total_T * sizeof(int32_t));
    int32_t *h_pos    = (int32_t *)malloc((size_t)total_T * sizeof(int32_t));
    int32_t *h_last   = (int32_t *)malloc((size_t)batch_size * sizeof(int32_t));
    if (!h_starts || !h_pos || !h_last) {
        free(h_starts); free(h_pos); free(h_last);
        return -5;
    }
    int cur = 0;
    for (int b = 0; b < batch_size; b++) {
        int sl = seq_lens[b];
        for (int p = 0; p < sl; p++) {
            h_starts[cur + p] = cur;
            h_pos[cur + p]    = p;
        }
        h_last[b] = cur + sl - 1;
        cur += sl;
    }

    cudaMemcpyAsync(ctx->d_tok_ids,       token_ids, (size_t)total_T * sizeof(int32_t),    cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_tok_seq_start, h_starts,  (size_t)total_T * sizeof(int32_t),    cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_tok_local_pos, h_pos,     (size_t)total_T * sizeof(int32_t),    cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_last_tok_idx,  h_last,    (size_t)batch_size * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream);

    /* 1. Token embedding gather */
    k_emb_gather_q8<<<total_T, 256, 0, ctx->stream>>>(
        (const uint8_t *)ctx->d_tok_embd, ctx->d_tok_ids, ctx->d_x,
        total_T, ctx->n_embd, ctx->n_vocab
    );

    dim3 grid_qk(total_T, ctx->n_head + ctx->n_head_kv);
    dim3 grid_attn(total_T, ctx->n_head);
    size_t ffn_elems = (size_t)total_T * (size_t)ctx->n_ff;
    int swiglu_blks  = (int)((ffn_elems + 255u) / 256u);

    /* 2. 28 Qwen3 transformer blocks */
    for (int l = 0; l < ctx->n_layer; l++) {
        EmbLayer *L = &ctx->layers[l];
        k_emb_rmsnorm<<<total_T, 256, 0, ctx->stream>>>(ctx->d_xn, ctx->d_x, L->d_attn_norm, ctx->n_embd, ctx->eps);
        if (emb_linear(ctx, &L->q_w, ctx->d_xn, ctx->d_q, total_T, 0) != 0) goto fail_fwd;
        if (emb_linear(ctx, &L->k_w, ctx->d_xn, ctx->d_k, total_T, 0) != 0) goto fail_fwd;
        if (emb_linear(ctx, &L->v_w, ctx->d_xn, ctx->d_v, total_T, 0) != 0) goto fail_fwd;

        k_emb_qk_norm_rope<<<grid_qk, ctx->d_head, 0, ctx->stream>>>(
            ctx->d_q, ctx->d_k, L->d_q_norm, L->d_k_norm, ctx->d_tok_local_pos,
            ctx->n_head, ctx->n_head_kv, ctx->d_head, ctx->eps, ctx->rope_theta
        );
        k_emb_causal_gqa_attn<<<grid_attn, ctx->d_head, 0, ctx->stream>>>(
            ctx->d_q, ctx->d_k, ctx->d_v, ctx->d_tok_seq_start, ctx->d_attn,
            ctx->n_head, ctx->n_head_kv, ctx->d_head
        );
        if (emb_linear(ctx, &L->o_w, ctx->d_attn, ctx->d_x, total_T, 1) != 0) goto fail_fwd;

        k_emb_rmsnorm<<<total_T, 256, 0, ctx->stream>>>(ctx->d_xn, ctx->d_x, L->d_ffn_norm, ctx->n_embd, ctx->eps);
        if (emb_linear(ctx, &L->gate_w, ctx->d_xn, ctx->d_gate, total_T, 0) != 0) goto fail_fwd;
        if (emb_linear(ctx, &L->up_w,   ctx->d_xn, ctx->d_up,   total_T, 0) != 0) goto fail_fwd;
        k_emb_swiglu<<<swiglu_blks, 256, 0, ctx->stream>>>(ctx->d_gate, ctx->d_up, ffn_elems);
        if (emb_linear(ctx, &L->down_w, ctx->d_gate, ctx->d_x, total_T, 1) != 0) goto fail_fwd;
    }

    /* 3. Last-token pooling + output_norm + full L2 + MRL-64 L2 */
    k_emb_pool_last_norm_mrl<<<batch_size, 256, 0, ctx->stream>>>(
        ctx->d_x, ctx->d_out_norm, ctx->d_last_tok_idx,
        ctx->d_out_f32, ctx->d_out_mrl, ctx->n_embd, ctx->eps
    );

    if (out_full_f32) {
        cudaMemcpyAsync(out_full_f32, ctx->d_out_f32, (size_t)batch_size * ctx->n_embd * sizeof(float),
                        cudaMemcpyDeviceToHost, ctx->stream);
    }
    if (out_mrl64_fp16) {
        cudaMemcpyAsync(out_mrl64_fp16, ctx->d_out_mrl, (size_t)batch_size * 64u * sizeof(uint16_t),
                        cudaMemcpyDeviceToHost, ctx->stream);
    }
    cudaStreamSynchronize(ctx->stream);
    free(h_starts); free(h_pos); free(h_last);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -6;

fail_fwd:
    cudaStreamSynchronize(ctx->stream);
    free(h_starts); free(h_pos); free(h_last);
    return -7;
}

extern "C" int awzeal_embed_forward_ids(
    const int32_t *token_ids, int n_tokens,
    float *out_full_f32, uint16_t *out_mrl64_fp16
) {
    int32_t sl = n_tokens;
    return awzeal_embed_forward_batch_ids(token_ids, &sl, 1, out_full_f32, out_mrl64_fp16);
}

/* ============================================================================
 * 2. On-GPU FP16 Surgical KV-Block Scoring Kernels (`awzeal_score_mrl64_gpu`)
 * ============================================================================ */

/* Specialized Blackwell/Ada L2-resident MRL-64 FP16 scorer:
 * 1 thread per KV block (128B coalesced __half2 loads!), shared-memory query broadcast.
 * Grid: (ceil(N/256), B), blockDim: 256. */
__global__ void k_score_mrl64_fp16(
    const __half  * __restrict__ queries,  /* [B, 64] */
    const __half  * __restrict__ blocks,   /* [N, 64] */
    const float   * __restrict__ attn,     /* [N] or NULL */
    const float   * __restrict__ recency,  /* [N] or NULL */
    const float   * __restrict__ noise,    /* [N] or NULL */
    const uint8_t * __restrict__ pinned,   /* [N] or NULL */
    int N,
    float w_s, float w_a, float w_r, float w_c,
    float * __restrict__ out_scores,       /* [B, N] */
    float * __restrict__ out_cos           /* [B, N] or NULL */
) {
    int b = blockIdx.y;
    __shared__ float s_q[64];
    __shared__ float s_q_inv_norm;

    if (threadIdx.x < 64) {
        s_q[threadIdx.x] = __half2float(queries[(size_t)b * 64u + threadIdx.x]);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float qsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 64; k++) qsq += s_q[k] * s_q[k];
        s_q_inv_norm = (qsq > 1e-16f) ? rsqrtf(qsq) : 0.0f;
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;

    const __half2 *row2 = (const __half2 *)(blocks + (size_t)i * 64u);
    float dot = 0.0f;
    float esq = 0.0f;
    #pragma unroll
    for (int k = 0; k < 32; k++) {
        float2 ev = __half22float2(row2[k]);
        dot += s_q[2 * k]     * ev.x + s_q[2 * k + 1] * ev.y;
        esq += ev.x * ev.x + ev.y * ev.y;
    }
    float e_inv = (esq > 1e-16f) ? rsqrtf(esq) : 0.0f;
    float cos_sim = dot * s_q_inv_norm * e_inv;

    size_t oidx = (size_t)b * (size_t)N + (size_t)i;
    if (out_cos) out_cos[oidx] = cos_sim;

    if (pinned && pinned[i] != 0) {
        out_scores[oidx] = PINNED_KEEP_SCORE;
    } else {
        float a = attn    ? attn[i]    : 0.0f;
        float r = recency ? recency[i] : 0.0f;
        float c = noise   ? noise[i]   : 0.0f;
        out_scores[oidx] = w_s * cos_sim + w_a * a + w_r * r - w_c * c;
    }
}

/* Generic arbitrary-dim (e.g. D=1024 or any D) FP16 cosine + surgical scorer:
 * 1 warp (32 threads) per block/term, vectorized __half2 loads.
 * Grid: (ceil(N/4), B), blockDim: 128 (4 warps). */
__global__ void k_score_generic_fp16(
    const __half  * __restrict__ queries,  /* [B, D] */
    const __half  * __restrict__ blocks,   /* [N, D] */
    const float   * __restrict__ attn,     /* [N] or NULL */
    const float   * __restrict__ recency,  /* [N] or NULL */
    const float   * __restrict__ noise,    /* [N] or NULL */
    const uint8_t * __restrict__ pinned,   /* [N] or NULL */
    int N, int D,
    float w_s, float w_a, float w_r, float w_c,
    float * __restrict__ out_scores,       /* [B, N] */
    float * __restrict__ out_cos           /* [B, N] or NULL */
) {
    int b    = blockIdx.y;
    int wid  = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int i    = blockIdx.x * (blockDim.x >> 5) + wid;
    if (i >= N) return;

    const __half *q_row = queries + (size_t)b * D;
    const __half *e_row = blocks  + (size_t)i * D;

    float dot = 0.0f, qsq = 0.0f, esq = 0.0f;
    if ((D & 1) == 0) {
        int D2 = D >> 1;
        const __half2 *q2 = (const __half2 *)q_row;
        const __half2 *e2 = (const __half2 *)e_row;
        for (int k = lane; k < D2; k += 32) {
            float2 qv = __half22float2(q2[k]);
            float2 ev = __half22float2(e2[k]);
            dot += qv.x * ev.x + qv.y * ev.y;
            qsq += qv.x * qv.x + qv.y * qv.y;
            esq += ev.x * ev.x + ev.y * ev.y;
        }
    } else {
        for (int k = lane; k < D; k += 32) {
            float qv = __half2float(q_row[k]);
            float ev = __half2float(e_row[k]);
            dot += qv * ev;
            qsq += qv * qv;
            esq += ev * ev;
        }
    }

    for (int off = 16; off > 0; off >>= 1) {
        dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        qsq += __shfl_xor_sync(0xFFFFFFFFu, qsq, off);
        esq += __shfl_xor_sync(0xFFFFFFFFu, esq, off);
    }

    if (lane == 0) {
        float cos_sim = (qsq > 1e-16f && esq > 1e-16f) ? (dot * rsqrtf(qsq) * rsqrtf(esq)) : 0.0f;
        size_t oidx = (size_t)b * (size_t)N + (size_t)i;
        if (out_cos) out_cos[oidx] = cos_sim;
        if (pinned && pinned[i] != 0) {
            out_scores[oidx] = PINNED_KEEP_SCORE;
        } else {
            float a = attn    ? attn[i]    : 0.0f;
            float r = recency ? recency[i] : 0.0f;
            float c = noise   ? noise[i]   : 0.0f;
            out_scores[oidx] = w_s * cos_sim + w_a * a + w_r * r - w_c * c;
        }
    }
}

/* Host descending sort helper (pinned blocks always rank first; deterministic index tie-break) */
struct ScoreIdxPair {
    float   score;
    int32_t idx;
};

static int cmp_score_desc(const void *a, const void *b) {
    const ScoreIdxPair *pa = (const ScoreIdxPair *)a;
    const ScoreIdxPair *pb = (const ScoreIdxPair *)b;
    if (pa->score > pb->score) return -1;
    if (pa->score < pb->score) return  1;
    return (pa->idx < pb->idx) ? -1 : ((pa->idx > pb->idx) ? 1 : 0);
}

static void rank_scores_desc(const float *scores, int N, int32_t *out_rank_idx) {
    ScoreIdxPair *pairs = (ScoreIdxPair *)malloc((size_t)N * sizeof(ScoreIdxPair));
    if (!pairs) {
        for (int i = 0; i < N; i++) out_rank_idx[i] = i;
        return;
    }
    for (int i = 0; i < N; i++) {
        pairs[i].score = scores[i];
        pairs[i].idx   = i;
    }
    qsort(pairs, (size_t)N, sizeof(ScoreIdxPair), cmp_score_desc);
    for (int i = 0; i < N; i++) out_rank_idx[i] = pairs[i].idx;
    free(pairs);
}

/* Reusable resident KV-block buffer on GPU (zero H2D block-matrix copy per query) */
struct AwKvBuf {
    int          N;
    int          D;
    __half      *d_blocks;
    float       *d_attn;
    float       *d_recency;
    float       *d_noise;
    uint8_t     *d_pinned;
    int          has_attn, has_recency, has_noise, has_pinned;
    __half      *d_queries;
    float       *d_scores;
    float       *d_cos;
    int          cap_B;
    cudaStream_t stream;
    cudaEvent_t  ev_start;
    cudaEvent_t  ev_stop;
};

extern "C" void awzeal_kvbuf_free(void *handle) {
    if (!handle) return;
    AwKvBuf *kb = (AwKvBuf *)handle;
    if (kb->d_blocks)  cudaFree(kb->d_blocks);
    if (kb->d_attn)    cudaFree(kb->d_attn);
    if (kb->d_recency) cudaFree(kb->d_recency);
    if (kb->d_noise)   cudaFree(kb->d_noise);
    if (kb->d_pinned)  cudaFree(kb->d_pinned);
    if (kb->d_queries) cudaFree(kb->d_queries);
    if (kb->d_scores)  cudaFree(kb->d_scores);
    if (kb->d_cos)     cudaFree(kb->d_cos);
    if (kb->ev_start)  cudaEventDestroy(kb->ev_start);
    if (kb->ev_stop)   cudaEventDestroy(kb->ev_stop);
    if (kb->stream)    cudaStreamDestroy(kb->stream);
    free(kb);
}

extern "C" int awzeal_kvbuf_create(const uint16_t *blocks_fp16, int N, int D, void **out_handle) {
    if (!blocks_fp16 || N <= 0 || D <= 0 || !out_handle) return -1;
    AwKvBuf *kb = (AwKvBuf *)calloc(1, sizeof(AwKvBuf));
    if (!kb) return -2;
    kb->N = N;
    kb->D = D;
    if (cudaStreamCreateWithFlags(&kb->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&kb->ev_start) != cudaSuccess ||
        cudaEventCreate(&kb->ev_stop) != cudaSuccess ||
        cudaMalloc(&kb->d_blocks, (size_t)N * (size_t)D * sizeof(__half)) != cudaSuccess) {
        awzeal_kvbuf_free(kb);
        return -3;
    }
    cudaMemcpyAsync(kb->d_blocks, blocks_fp16, (size_t)N * (size_t)D * sizeof(__half),
                    cudaMemcpyHostToDevice, kb->stream);
    cudaStreamSynchronize(kb->stream);
    *out_handle = kb;
    return 0;
}

extern "C" int awzeal_kvbuf_update_meta(
    void          *handle,
    const float   *attn_mass,
    const float   *recency,
    const float   *noise_penalty,
    const uint8_t *pinned_mask
) {
    if (!handle) return -1;
    AwKvBuf *kb = (AwKvBuf *)handle;
    size_t nf = (size_t)kb->N * sizeof(float);
    size_t nb = (size_t)kb->N * sizeof(uint8_t);

    if (attn_mass) {
        if (!kb->d_attn && cudaMalloc(&kb->d_attn, nf) != cudaSuccess) return -2;
        cudaMemcpyAsync(kb->d_attn, attn_mass, nf, cudaMemcpyHostToDevice, kb->stream);
        kb->has_attn = 1;
    } else kb->has_attn = 0;

    if (recency) {
        if (!kb->d_recency && cudaMalloc(&kb->d_recency, nf) != cudaSuccess) return -2;
        cudaMemcpyAsync(kb->d_recency, recency, nf, cudaMemcpyHostToDevice, kb->stream);
        kb->has_recency = 1;
    } else kb->has_recency = 0;

    if (noise_penalty) {
        if (!kb->d_noise && cudaMalloc(&kb->d_noise, nf) != cudaSuccess) return -2;
        cudaMemcpyAsync(kb->d_noise, noise_penalty, nf, cudaMemcpyHostToDevice, kb->stream);
        kb->has_noise = 1;
    } else kb->has_noise = 0;

    if (pinned_mask) {
        if (!kb->d_pinned && cudaMalloc(&kb->d_pinned, nb) != cudaSuccess) return -2;
        cudaMemcpyAsync(kb->d_pinned, pinned_mask, nb, cudaMemcpyHostToDevice, kb->stream);
        kb->has_pinned = 1;
    } else kb->has_pinned = 0;

    cudaStreamSynchronize(kb->stream);
    return 0;
}

extern "C" int awzeal_kvbuf_score_batch(
    void           *handle,
    const uint16_t *queries_fp16,
    int             B,
    float w_s, float w_a, float w_r, float w_c,
    float          *out_scores,
    float          *out_cos,
    int32_t        *out_rank_idx,
    float          *out_kernel_us
) {
    if (!handle || !queries_fp16 || B <= 0) return -1;
    AwKvBuf *kb = (AwKvBuf *)handle;

    if (B > kb->cap_B) {
        if (kb->d_queries) cudaFree(kb->d_queries);
        if (kb->d_scores)  cudaFree(kb->d_scores);
        if (kb->d_cos)     cudaFree(kb->d_cos);
        if (cudaMalloc(&kb->d_queries, (size_t)B * (size_t)kb->D * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&kb->d_scores,  (size_t)B * (size_t)kb->N * sizeof(float))  != cudaSuccess ||
            cudaMalloc(&kb->d_cos,     (size_t)B * (size_t)kb->N * sizeof(float))  != cudaSuccess) {
            kb->cap_B = 0;
            return -2;
        }
        kb->cap_B = B;
    }

    cudaMemcpyAsync(kb->d_queries, queries_fp16, (size_t)B * (size_t)kb->D * sizeof(__half),
                    cudaMemcpyHostToDevice, kb->stream);

    if (out_kernel_us) cudaEventRecord(kb->ev_start, kb->stream);
    if (kb->D == 64) {
        dim3 grid((kb->N + 255) / 256, B);
        k_score_mrl64_fp16<<<grid, 256, 0, kb->stream>>>(
            kb->d_queries, kb->d_blocks,
            kb->has_attn ? kb->d_attn : NULL,
            kb->has_recency ? kb->d_recency : NULL,
            kb->has_noise ? kb->d_noise : NULL,
            kb->has_pinned ? kb->d_pinned : NULL,
            kb->N, w_s, w_a, w_r, w_c,
            kb->d_scores, out_cos ? kb->d_cos : NULL
        );
    } else {
        dim3 grid((kb->N + 3) / 4, B);
        k_score_generic_fp16<<<grid, 128, 0, kb->stream>>>(
            kb->d_queries, kb->d_blocks,
            kb->has_attn ? kb->d_attn : NULL,
            kb->has_recency ? kb->d_recency : NULL,
            kb->has_noise ? kb->d_noise : NULL,
            kb->has_pinned ? kb->d_pinned : NULL,
            kb->N, kb->D, w_s, w_a, w_r, w_c,
            kb->d_scores, out_cos ? kb->d_cos : NULL
        );
    }
    if (out_kernel_us) cudaEventRecord(kb->ev_stop, kb->stream);

    float *tmp_scores = out_scores;
    int need_free_tmp = 0;
    if (!tmp_scores && out_rank_idx) {
        tmp_scores = (float *)malloc((size_t)B * (size_t)kb->N * sizeof(float));
        if (!tmp_scores) return -3;
        need_free_tmp = 1;
    }
    if (tmp_scores) {
        cudaMemcpyAsync(tmp_scores, kb->d_scores, (size_t)B * (size_t)kb->N * sizeof(float),
                        cudaMemcpyDeviceToHost, kb->stream);
    }
    if (out_cos) {
        cudaMemcpyAsync(out_cos, kb->d_cos, (size_t)B * (size_t)kb->N * sizeof(float),
                        cudaMemcpyDeviceToHost, kb->stream);
    }
    cudaStreamSynchronize(kb->stream);

    if (out_kernel_us) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, kb->ev_start, kb->ev_stop);
        *out_kernel_us = ms * 1000.0f;
    }
    if (out_rank_idx && tmp_scores) {
        for (int b = 0; b < B; b++) {
            rank_scores_desc(tmp_scores + (size_t)b * kb->N, kb->N, out_rank_idx + (size_t)b * kb->N);
        }
    }
    if (need_free_tmp) free(tmp_scores);
    return (cudaGetLastError() == cudaSuccess) ? 0 : -4;
}

/* One-shot host-pointer convenience scorer matching exact wire contract */
extern "C" int awzeal_score_mrl64_gpu(
    const uint16_t *query_fp16,
    const uint16_t *blocks_fp16,
    const float    *attn_mass,
    const float    *recency,
    const float    *noise_penalty,
    const uint8_t  *pinned_mask,
    int             N,
    int             D,
    float           w_s,
    float           w_a,
    float           w_r,
    float           w_c,
    float          *out_scores,
    float          *out_cos,
    int32_t        *out_rank_idx
) {
    if (!query_fp16 || !blocks_fp16 || N <= 0 || D <= 0) return -1;
    void *h = NULL;
    int rc = awzeal_kvbuf_create(blocks_fp16, N, D, &h);
    if (rc != 0) return rc;
    rc = awzeal_kvbuf_update_meta(h, attn_mass, recency, noise_penalty, pinned_mask);
    if (rc == 0) {
        rc = awzeal_kvbuf_score_batch(h, query_fp16, 1, w_s, w_a, w_r, w_c,
                                      out_scores, out_cos, out_rank_idx, NULL);
    }
    awzeal_kvbuf_free(h);
    return rc;
}

/* ============================================================================
 * 3. Signed Read-Only mmap Ontology Slab Loader (.ont.bin) & GPU Resolver
 * ============================================================================ */

/* Exact 256-byte little-endian header: struct.pack("<8s6I6Q64s32s32sf44s", ...) */
#pragma pack(push, 1)
struct AwOntHeader {
    char     magic[8];          /* 0..8   "AWONT001" */
    uint32_t version;           /* 8..12  1 */
    uint32_t flags;             /* 12..16 bit0=Ed25519 signed, bit1=MRL64, bit2=FULL */
    uint32_t n_terms;           /* 16..20 */
    uint32_t dim_full;          /* 20..24 1024 (or 0) */
    uint32_t dim_mrl;           /* 24..28 64 */
    uint32_t dtype;             /* 28..32 0 or 1 => FP16 */
    uint64_t mrl_offset;        /* 32..40 64B-aligned */
    uint64_t full_offset;       /* 40..48 64B-aligned (0 if omitted) */
    uint64_t meta_offset;       /* 48..56 64B-aligned */
    uint64_t meta_len;          /* 56..64 */
    uint64_t sig_offset;        /* 64..72 file_size - 64 */
    uint64_t created_unix;      /* 72..80 */
    char     tenant_id[64];     /* 80..144 */
    char     model_id[32];      /* 144..176 */
    uint8_t  ed25519_pubkey[32];/* 176..208 */
    float    clarify_max_dist;  /* 208..212 default 0.40 */
    uint8_t  reserved1[44];     /* 212..256 */
};
#pragma pack(pop)

static_assert(sizeof(AwOntHeader) == AWONT_HDR_BYTES, "AwOntHeader must be exactly 256 bytes");

struct AwOntSlab {
    const uint8_t *mmap_base;
    size_t         file_size;
    int            fd;
    AwOntHeader    hdr;
    float          clarify_default;

    __half        *d_mrl;     /* [n_terms, dim_mrl] VRAM-resident */
    __half        *d_full;    /* [n_terms, dim_full] VRAM-resident (optional) */
    __half        *d_query;   /* [max(dim_mrl, dim_full)] */
    float         *d_scores;  /* [n_terms] */
    float         *h_scores;  /* [n_terms] */
    cudaStream_t   stream;
    cudaEvent_t    ev_start;
    cudaEvent_t    ev_stop;
};

extern "C" void awzeal_slab_free(void *handle) {
    if (!handle) return;
    AwOntSlab *s = (AwOntSlab *)handle;
    if (s->d_mrl)    cudaFree(s->d_mrl);
    if (s->d_full)   cudaFree(s->d_full);
    if (s->d_query)  cudaFree(s->d_query);
    if (s->d_scores) cudaFree(s->d_scores);
    if (s->h_scores) free(s->h_scores);
    if (s->ev_start) cudaEventDestroy(s->ev_start);
    if (s->ev_stop)  cudaEventDestroy(s->ev_stop);
    if (s->stream)   cudaStreamDestroy(s->stream);
    if (s->mmap_base && s->mmap_base != MAP_FAILED) munmap((void *)s->mmap_base, s->file_size);
    if (s->fd >= 0) close(s->fd);
    free(s);
}

extern "C" int awzeal_slab_load(
    const char    *path,
    const uint8_t *expected_pubkey_32,
    int            require_signature,
    void         **out_handle
) {
    if (!path || !*path || !out_handle) return -1;
    *out_handle = NULL;

    int fd = open(path, O_RDONLY);
    if (fd < 0) return -2;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)(AWONT_HDR_BYTES + AWONT_SIG_BYTES)) {
        close(fd);
        return -3;
    }
    size_t fsz = (size_t)st.st_size;
    const uint8_t *base = (const uint8_t *)mmap(NULL, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return -4;
    }

    AwOntHeader hdr;
    memcpy(&hdr, base, sizeof(AwOntHeader));

    if (memcmp(hdr.magic, AWONT_MAGIC_STR, 8) != 0 || hdr.version != AWONT_VERSION) {
        munmap((void *)base, fsz); close(fd); return -5;
    }
    if (hdr.n_terms == 0 || hdr.n_terms > 10000000u || hdr.dim_mrl == 0 || hdr.dim_mrl > 4096u || hdr.dim_full > 16384u) {
        munmap((void *)base, fsz); close(fd); return -6;
    }
    if (hdr.sig_offset + AWONT_SIG_BYTES != fsz || hdr.sig_offset < AWONT_HDR_BYTES) {
        munmap((void *)base, fsz); close(fd); return -7;
    }

    /* Strict bounds validation on all sections (no integer overflow or OOB reads) */
    uint64_t mrl_bytes  = (uint64_t)hdr.n_terms * (uint64_t)hdr.dim_mrl * 2ULL;
    uint64_t full_bytes = (hdr.dim_full > 0 && hdr.full_offset > 0)
                            ? ((uint64_t)hdr.n_terms * (uint64_t)hdr.dim_full * 2ULL) : 0ULL;

    if (hdr.mrl_offset < AWONT_HDR_BYTES || hdr.mrl_offset + mrl_bytes > hdr.sig_offset) {
        munmap((void *)base, fsz); close(fd); return -8;
    }
    if (full_bytes > 0 && (hdr.full_offset < AWONT_HDR_BYTES || hdr.full_offset + full_bytes > hdr.sig_offset)) {
        munmap((void *)base, fsz); close(fd); return -8;
    }
    if (hdr.meta_len > 0 && (hdr.meta_offset < AWONT_HDR_BYTES || hdr.meta_offset + hdr.meta_len > hdr.sig_offset)) {
        munmap((void *)base, fsz); close(fd); return -8;
    }

    /* Pinned pubkey verification */
    if (expected_pubkey_32 != NULL) {
        if (memcmp(hdr.ed25519_pubkey, expected_pubkey_32, 32) != 0) {
            munmap((void *)base, fsz); close(fd); return -9;
        }
    }

    /* Fail-closed Ed25519 signature verification over zero-copy mmap slice base[0 : sig_offset] */
    if (require_signature || (hdr.flags & 1u)) {
        int vrc = ed25519_verify_detached(hdr.ed25519_pubkey, base + hdr.sig_offset, base, (size_t)hdr.sig_offset);
        if (vrc != 0) {
            munmap((void *)base, fsz); close(fd); return vrc; /* -10..-13 */
        }
    }

    AwOntSlab *s = (AwOntSlab *)calloc(1, sizeof(AwOntSlab));
    if (!s) { munmap((void *)base, fsz); close(fd); return -14; }
    s->mmap_base = base;
    s->file_size = fsz;
    s->fd        = fd;
    s->hdr       = hdr;
    s->clarify_default = (hdr.clarify_max_dist > 0.0f && hdr.clarify_max_dist <= 2.0f)
                           ? hdr.clarify_max_dist : 0.40f;

    uint32_t max_d = (hdr.dim_full > hdr.dim_mrl) ? hdr.dim_full : hdr.dim_mrl;
    s->h_scores = (float *)malloc((size_t)hdr.n_terms * sizeof(float));
    if (!s->h_scores ||
        cudaStreamCreateWithFlags(&s->stream, cudaStreamNonBlocking) != cudaSuccess ||
        cudaEventCreate(&s->ev_start) != cudaSuccess ||
        cudaEventCreate(&s->ev_stop)  != cudaSuccess ||
        cudaMalloc(&s->d_mrl,    (size_t)mrl_bytes) != cudaSuccess ||
        cudaMalloc(&s->d_query,  (size_t)max_d * sizeof(__half)) != cudaSuccess ||
        cudaMalloc(&s->d_scores, (size_t)hdr.n_terms * sizeof(float)) != cudaSuccess) {
        awzeal_slab_free(s);
        return -15;
    }
    cudaMemcpyAsync(s->d_mrl, base + hdr.mrl_offset, (size_t)mrl_bytes, cudaMemcpyHostToDevice, s->stream);

    if (full_bytes > 0) {
        if (cudaMalloc(&s->d_full, (size_t)full_bytes) != cudaSuccess) {
            awzeal_slab_free(s);
            return -16;
        }
        cudaMemcpyAsync(s->d_full, base + hdr.full_offset, (size_t)full_bytes, cudaMemcpyHostToDevice, s->stream);
    }

    cudaStreamSynchronize(s->stream);
    *out_handle = s;
    return 0;
}

extern "C" int awzeal_slab_info(
    void     *handle,
    uint32_t *out_n_terms,
    uint32_t *out_dim_full,
    uint32_t *out_dim_mrl,
    float    *out_clarify_max_dist,
    char     *out_tenant_buf,
    int       tenant_buf_cap
) {
    if (!handle) return -1;
    AwOntSlab *s = (AwOntSlab *)handle;
    if (out_n_terms)          *out_n_terms          = s->hdr.n_terms;
    if (out_dim_full)         *out_dim_full         = s->hdr.dim_full;
    if (out_dim_mrl)          *out_dim_mrl          = s->hdr.dim_mrl;
    if (out_clarify_max_dist) *out_clarify_max_dist = s->clarify_default;
    if (out_tenant_buf && tenant_buf_cap > 0) {
        int n = tenant_buf_cap - 1;
        if (n > 64) n = 64;
        memcpy(out_tenant_buf, s->hdr.tenant_id, (size_t)n);
        out_tenant_buf[n] = '\0';
    }
    return 0;
}

extern "C" const char *awzeal_slab_meta_json(void *handle, uint64_t *out_len) {
    if (!handle) return NULL;
    AwOntSlab *s = (AwOntSlab *)handle;
    if (out_len) *out_len = s->hdr.meta_len;
    if (s->hdr.meta_len == 0) return NULL;
    return (const char *)(s->mmap_base + s->hdr.meta_offset);
}

extern "C" int awzeal_resolve_slab_gpu(
    void           *slab_handle,
    const uint16_t *query_fp16,
    int             use_full,
    int             top_k,
    float           clarify_max_dist,
    int32_t        *out_term_ids,
    float          *out_sims,
    float          *out_dists,
    int32_t        *out_needs_clarify,
    float          *out_kernel_us
) {
    if (!slab_handle || !query_fp16 || top_k <= 0 || !out_term_ids || !out_sims || !out_dists) return -1;
    AwOntSlab *s = (AwOntSlab *)slab_handle;
    const __half *d_mat = NULL;
    int D = 0;
    if (use_full) {
        if (!s->d_full || s->hdr.dim_full == 0) return -2;
        d_mat = s->d_full;
        D     = (int)s->hdr.dim_full;
    } else {
        d_mat = s->d_mrl;
        D     = (int)s->hdr.dim_mrl;
    }

    int N = (int)s->hdr.n_terms;
    cudaMemcpyAsync(s->d_query, query_fp16, (size_t)D * sizeof(__half), cudaMemcpyHostToDevice, s->stream);

    if (out_kernel_us) cudaEventRecord(s->ev_start, s->stream);
    if (D == 64) {
        dim3 grid((N + 255) / 256, 1);
        k_score_mrl64_fp16<<<grid, 256, 0, s->stream>>>(
            s->d_query, d_mat, NULL, NULL, NULL, NULL,
            N, 1.0f, 0.0f, 0.0f, 0.0f, s->d_scores, NULL
        );
    } else {
        dim3 grid((N + 3) / 4, 1);
        k_score_generic_fp16<<<grid, 128, 0, s->stream>>>(
            s->d_query, d_mat, NULL, NULL, NULL, NULL,
            N, D, 1.0f, 0.0f, 0.0f, 0.0f, s->d_scores, NULL
        );
    }
    if (out_kernel_us) cudaEventRecord(s->ev_stop, s->stream);

    cudaMemcpyAsync(s->h_scores, s->d_scores, (size_t)N * sizeof(float), cudaMemcpyDeviceToHost, s->stream);
    cudaStreamSynchronize(s->stream);

    if (out_kernel_us) {
        float ms = 0.0f;
        cudaEventElapsedTime(&ms, s->ev_start, s->ev_stop);
        *out_kernel_us = ms * 1000.0f;
    }

    int k = (top_k < N) ? top_k : N;
    int32_t *ranked = (int32_t *)malloc((size_t)N * sizeof(int32_t));
    if (!ranked) return -3;
    rank_scores_desc(s->h_scores, N, ranked);

    for (int i = 0; i < k; i++) {
        int32_t tid = ranked[i];
        float sim   = s->h_scores[tid];
        out_term_ids[i] = tid;
        out_sims[i]     = sim;
        out_dists[i]    = 1.0f - sim;
    }
    free(ranked);

    float thresh = (clarify_max_dist > 0.0f) ? clarify_max_dist : s->clarify_default;
    if (out_needs_clarify) {
        *out_needs_clarify = (k == 0 || out_dists[0] > thresh) ? 1 : 0;
    }
    return k;
}
