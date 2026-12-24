/* awzeal_mmproj.cu -- Native CUDA Vision Encoder (Qwen3-VL ViT + Merger) for awzeal
 *
 * Implements GGUF v3 mmproj loading and FP16/TensorCore forward pass for
 * Ternary-Bonsai-2.5-27B-mmproj-Q8_0.gguf (Qwen3-VL 27-layer ViT + 2x2 spatial merger):
 *   - Temporal patch conv pre-sum (v.patch_embd.weight + v.patch_embd.weight.1)
 *   - 2x2 spatial-merge block ordering before layer 0
 *   - 48x48 learned position embedding bilinear interpolation (align_corners=true)
 *   - 27 ViT layers: LayerNorm (with bias), fused QKV + 2D Vision RoPE (theta=10000),
 *     tiled online-softmax bidirectional FlashAttention (d_head=72, O(N) VRAM),
 *     output projection, LayerNorm2, FFN with tanh GELU
 *   - Post-LayerNorm + 2x2 spatial concat (4608) + mm.0 (4608) + tanh GELU + mm.2 (5120)
 *
 * Weight residency: ~919 MiB VRAM (FP16 default) or ~595 MiB (AWZEAL_MMPROJ_Q8_RESIDENT=1).
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MM_GGUF_MAGIC 0x46554747u /* "GGUF" */

enum MmGgufValType {
    MM_GT_UINT8   = 0,
    MM_GT_INT8    = 1,
    MM_GT_UINT16  = 2,
    MM_GT_INT16   = 3,
    MM_GT_UINT32  = 4,
    MM_GT_INT32   = 5,
    MM_GT_FLOAT32 = 6,
    MM_GT_BOOL    = 7,
    MM_GT_STRING  = 8,
    MM_GT_ARRAY   = 9,
    MM_GT_UINT64  = 10,
    MM_GT_INT64   = 11,
    MM_GT_FLOAT64 = 12
};

enum MmGgmlType {
    MM_TYPE_F32  = 0,
    MM_TYPE_F16  = 1,
    MM_TYPE_Q8_0 = 8
};

struct MmWeight {
    void     *d_ptr;      /* __half* when !is_q8, raw Q8_0 bytes when is_q8 */
    uint32_t  rows;       /* out_dim (N) */
    uint32_t  cols;       /* in_dim  (K) */
    int       is_q8;      /* 1 if stored as Q8_0 on GPU */
};

struct MmLayer {
    float    *d_ln1_w, *d_ln1_b;
    float    *d_ln2_w, *d_ln2_b;
    MmWeight  qkv_w;      /* [3*D, D] */
    float    *d_qkv_b;    /* [3*D] */
    MmWeight  out_w;      /* [D, D] */
    float    *d_out_b;    /* [D] */
    MmWeight  ffn_gate_w; /* [F, D] (Pixtral SwiGLU gate; unused on Qwen3-VL) */
    MmWeight  ffn_up_w;   /* [F, D] */
    float    *d_ffn_up_b; /* [F] */
    MmWeight  ffn_dn_w;   /* [D, F] */
    float    *d_ffn_dn_b; /* [D] */
};

struct MmProjCtx {
    int       ready;
    int       q8_resident;
    int       is_pixtral;  /* 1 for Mistral-3 Pixtral ViT + PatchMerger + GELU MLP */

    /* Hyperparameters from GGUF */
    int       image_size;
    int       patch_size;
    int       merge_size;
    int       n_embd;      /* 1152 (Qwen3-VL) or 1024 (Pixtral) */
    int       n_ff;        /* 4304 (Qwen3-VL) or 4096 (Pixtral) */
    int       n_layer;     /* 27 (Qwen3-VL) or 24 (Pixtral) */
    int       n_head;      /* 16 */
    int       d_head;      /* 72 (Qwen3-VL) or 64 (Pixtral) */
    int       proj_dim;    /* 5120 / 4096 / 3072 */
    int       pos_grid;    /* 48 (Qwen3-VL); 0 for Pixtral (2D RoPE only) */
    float     eps;         /* 1e-6 (Qwen3-VL) or 1e-5 (Pixtral) */
    float     rope_theta;  /* 10000.0 */
    float     image_mean[3];
    float     image_std[3];

    /* Shared/standalone CUDA resources */
    cudaStream_t   stream;
    cublasHandle_t cublas;
    int            own_stream;
    int            own_cublas;

    /* Weights on GPU */
    __half   *d_patch_w;   /* [D, 3*P*P] FP16 (W0 + W1 pre-summed or Pixtral patch_conv) */
    float    *d_patch_b;   /* [D] F32 (NULL on Pixtral) */
    float    *d_pos_embd;  /* [pos_grid*pos_grid, D] F32 (NULL on Pixtral) */
    float    *d_pre_ln_w,  *d_pre_ln_b;
    float    *d_post_ln_w, *d_post_ln_b;
    MmLayer  *layers;
    MmWeight  mm0_w;       /* Qwen3-VL: mm.0 [4*D, 4*D]; Pixtral: mm.patch_merger [D, 4*D] */
    float    *d_mm0_b;     /* [4*D] */
    MmWeight  mm1_w;       /* Pixtral: mm.linear_1 [proj_dim, D] */
    MmWeight  mm2_w;       /* Qwen3-VL: mm.2 [proj_dim, 4*D]; Pixtral: mm.linear_2 [proj_dim, proj_dim] */
    float    *d_mm2_b;     /* [proj_dim] */

    /* Reusable scratch buffers */
    float    *d_rgb;
    size_t    cap_rgb;     /* floats */
    __half   *d_x0;        /* [N, D] */
    __half   *d_x1;        /* [N, D] */
    __half   *d_big;       /* [N, max(3*D, F)] */
    __half   *d_ffn_gate;  /* [N, F] (Pixtral SwiGLU gate scratch) */
    __half   *d_mm_mid;    /* [N/4, 4*D] */
    __half   *d_mm_out_h;  /* [N/4, proj_dim] */
    __half   *d_mm_out_h2; /* [N/4, proj_dim] (Pixtral linear_2 output) */
    float    *d_mm_out_f;  /* [N/4, proj_dim] */
    int       cap_patches;

    /* Scratch for Q8_0 on-the-fly dequant (only when q8_resident=1) */
    __half   *d_deq_w;
    size_t    cap_deq_w;   /* halves */

    size_t    vram_weights_bytes;
};

static MmProjCtx *g_mmproj = NULL;

/* ── Small host helpers for GGUF v3 parsing ──────────────────────────────── */

static int mm_fread_exact(FILE *f, void *dst, size_t n) {
    return fread(dst, 1, n, f) == n ? 0 : -1;
}

static int mm_read_u32(FILE *f, uint32_t *v) { return mm_fread_exact(f, v, 4); }
static int mm_read_u64(FILE *f, uint64_t *v) { return mm_fread_exact(f, v, 8); }
static int mm_read_i32(FILE *f, int32_t  *v) { return mm_fread_exact(f, v, 4); }
static int mm_read_f32(FILE *f, float    *v) { return mm_fread_exact(f, v, 4); }

static int mm_read_str(FILE *f, char *buf, size_t cap) {
    uint64_t len = 0;
    if (mm_read_u64(f, &len) != 0) return -1;
    size_t keep = (len < cap - 1) ? (size_t)len : (cap - 1);
    if (keep > 0 && mm_fread_exact(f, buf, keep) != 0) return -1;
    buf[keep] = '\0';
    if (len > keep) {
        if (fseeko(f, (off_t)(len - keep), SEEK_CUR) != 0) return -1;
    }
    return 0;
}

static int mm_skip_val(FILE *f, uint32_t vtype) {
    switch (vtype) {
        case MM_GT_UINT8: case MM_GT_INT8: case MM_GT_BOOL:
            return fseeko(f, 1, SEEK_CUR) == 0 ? 0 : -1;
        case MM_GT_UINT16: case MM_GT_INT16:
            return fseeko(f, 2, SEEK_CUR) == 0 ? 0 : -1;
        case MM_GT_UINT32: case MM_GT_INT32: case MM_GT_FLOAT32:
            return fseeko(f, 4, SEEK_CUR) == 0 ? 0 : -1;
        case MM_GT_UINT64: case MM_GT_INT64: case MM_GT_FLOAT64:
            return fseeko(f, 8, SEEK_CUR) == 0 ? 0 : -1;
        case MM_GT_STRING: {
            uint64_t len = 0;
            if (mm_read_u64(f, &len) != 0) return -1;
            return fseeko(f, (off_t)len, SEEK_CUR) == 0 ? 0 : -1;
        }
        case MM_GT_ARRAY: {
            uint32_t etype = 0;
            uint64_t count = 0;
            if (mm_read_u32(f, &etype) != 0 || mm_read_u64(f, &count) != 0) return -1;
            for (uint64_t i = 0; i < count; i++) {
                if (mm_skip_val(f, etype) != 0) return -1;
            }
            return 0;
        }
        default:
            return -1;
    }
}

static int mm_read_int_val(FILE *f, uint32_t vtype, int *out) {
    if (vtype == MM_GT_UINT32) { uint32_t v; if (mm_read_u32(f, &v)) return -1; *out = (int)v; return 0; }
    if (vtype == MM_GT_INT32)  { int32_t  v; if (mm_read_i32(f, &v)) return -1; *out = (int)v; return 0; }
    if (vtype == MM_GT_UINT64) { uint64_t v; if (mm_read_u64(f, &v)) return -1; *out = (int)v; return 0; }
    return mm_skip_val(f, vtype);
}

static inline float mm_f16_to_f32_host(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t bits;
    if (e == 0) {
        if (m == 0) {
            bits = s;
        } else {
            e = 1;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            bits = s | ((e + 112u) << 23) | (m << 13);
        }
    } else if (e == 31) {
        bits = s | 0x7F800000u | (m << 13);
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    float out;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t mm_f32_to_f16_host(float v) {
    __half h = __float2half_rn(v);
    uint16_t out;
    memcpy(&out, &h, sizeof(out));
    return out;
}

struct MmTensorInfo {
    char     name[128];
    uint32_t n_dims;
    uint64_t ne[4];
    uint32_t type;
    uint64_t offset;
};

static size_t mm_tensor_nbytes(const MmTensorInfo *ti) {
    uint64_t nelem = 1;
    for (uint32_t d = 0; d < ti->n_dims; d++) nelem *= ti->ne[d];
    if (ti->type == MM_TYPE_F32)  return (size_t)nelem * 4u;
    if (ti->type == MM_TYPE_F16)  return (size_t)nelem * 2u;
    if (ti->type == MM_TYPE_Q8_0) return (size_t)(nelem / 32u) * 34u;
    return 0;
}

static const MmTensorInfo *mm_find_tensor(const MmTensorInfo *arr, uint64_t n, const char *name) {
    for (uint64_t i = 0; i < n; i++) {
        if (strcmp(arr[i].name, name) == 0) return &arr[i];
    }
    return NULL;
}

static int mm_load_f32_to_gpu(FILE *f, uint64_t data_base, const MmTensorInfo *ti,
                              float **d_out, size_t *vram_acc) {
    if (!ti) return -1;
    uint64_t nelem = 1;
    for (uint32_t d = 0; d < ti->n_dims; d++) nelem *= ti->ne[d];
    size_t nbytes = mm_tensor_nbytes(ti);
    uint8_t *raw = (uint8_t *)malloc(nbytes);
    if (!raw) return -2;
    if (fseeko(f, (off_t)(data_base + ti->offset), SEEK_SET) != 0 ||
        mm_fread_exact(f, raw, nbytes) != 0) {
        free(raw);
        return -3;
    }
    float *h_f32 = NULL;
    if (ti->type == MM_TYPE_F32) {
        h_f32 = (float *)raw;
    } else if (ti->type == MM_TYPE_F16) {
        h_f32 = (float *)malloc((size_t)nelem * sizeof(float));
        if (!h_f32) { free(raw); return -4; }
        const uint16_t *src = (const uint16_t *)raw;
        for (uint64_t i = 0; i < nelem; i++) h_f32[i] = mm_f16_to_f32_host(src[i]);
        free(raw);
    } else {
        free(raw);
        return -5;
    }
    size_t gpu_bytes = (size_t)nelem * sizeof(float);
    if (cudaMalloc(d_out, gpu_bytes) != cudaSuccess) {
        free(h_f32);
        return -6;
    }
    cudaMemcpy(*d_out, h_f32, gpu_bytes, cudaMemcpyHostToDevice);
    free(h_f32);
    *vram_acc += gpu_bytes;
    return 0;
}

static int mm_load_weight_to_gpu(FILE *f, uint64_t data_base, const MmTensorInfo *ti,
                                 int q8_resident, MmWeight *out, size_t *vram_acc) {
    if (!ti || ti->n_dims < 2) return -1;
    uint32_t cols = (uint32_t)ti->ne[0]; /* GGML ne[0] = K (in_dim) */
    uint32_t rows = (uint32_t)ti->ne[1]; /* GGML ne[1] = N (out_dim) */
    size_t nbytes = mm_tensor_nbytes(ti);
    uint8_t *raw = (uint8_t *)malloc(nbytes);
    if (!raw) return -2;
    if (fseeko(f, (off_t)(data_base + ti->offset), SEEK_SET) != 0 ||
        mm_fread_exact(f, raw, nbytes) != 0) {
        free(raw);
        return -3;
    }

    out->rows = rows;
    out->cols = cols;

    if (ti->type == MM_TYPE_Q8_0 && q8_resident) {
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

    if (ti->type == MM_TYPE_F16) {
        h_f16 = (uint16_t *)raw;
    } else if (ti->type == MM_TYPE_F32) {
        h_f16 = (uint16_t *)malloc(f16_bytes);
        if (!h_f16) { free(raw); return -5; }
        const float *src = (const float *)raw;
        for (size_t i = 0; i < nelem; i++) h_f16[i] = mm_f32_to_f16_host(src[i]);
        free(raw);
    } else if (ti->type == MM_TYPE_Q8_0) {
        h_f16 = (uint16_t *)malloc(f16_bytes);
        if (!h_f16) { free(raw); return -6; }
        size_t n_blk = nelem / 32u;
        for (size_t b = 0; b < n_blk; b++) {
            const uint8_t *bp = raw + b * 34u;
            uint16_t d_bits;
            memcpy(&d_bits, bp, 2);
            float d = mm_f16_to_f32_host(d_bits);
            const int8_t *qs = (const int8_t *)(bp + 2);
            uint16_t *dst = h_f16 + b * 32u;
            for (int k = 0; k < 32; k++) {
                dst[k] = mm_f32_to_f16_host(d * (float)qs[k]);
            }
        }
        free(raw);
    } else {
        free(raw);
        return -7;
    }

    if (cudaMalloc(&out->d_ptr, f16_bytes) != cudaSuccess) {
        free(h_f16);
        return -8;
    }
    cudaMemcpy(out->d_ptr, h_f16, f16_bytes, cudaMemcpyHostToDevice);
    free(h_f16);
    *vram_acc += f16_bytes;
    return 0;
}

/* Concatenate 3 [D, D] matrices (attn_q, attn_k, attn_v) into one contiguous [3*D, D] MmWeight */
static int mm_load_qkv_concat_to_gpu(
    FILE *f, uint64_t data_base,
    const MmTensorInfo *tq, const MmTensorInfo *tk, const MmTensorInfo *tv,
    int q8_resident, MmWeight *out, size_t *vram_acc
) {
    if (!tq || !tk || !tv || tq->n_dims < 2 || tk->n_dims < 2 || tv->n_dims < 2) return -1;
    uint32_t cols = (uint32_t)tq->ne[0];
    uint32_t rows = (uint32_t)tq->ne[1];
    if ((uint32_t)tk->ne[0] != cols || (uint32_t)tk->ne[1] != rows ||
        (uint32_t)tv->ne[0] != cols || (uint32_t)tv->ne[1] != rows) return -2;

    MmWeight parts[3];
    memset(parts, 0, sizeof(parts));
    size_t tmp_acc = 0;
    const MmTensorInfo *tis[3] = { tq, tk, tv };
    for (int i = 0; i < 3; i++) {
        if (mm_load_weight_to_gpu(f, data_base, tis[i], q8_resident, &parts[i], &tmp_acc) != 0) {
            for (int j = 0; j < i; j++) cudaFree(parts[j].d_ptr);
            return -3;
        }
    }
    int is_q8 = (parts[0].is_q8 && parts[1].is_q8 && parts[2].is_q8) ? 1 : 0;
    size_t part_bytes = is_q8
        ? ((size_t)rows * (size_t)cols / 32u) * 34u
        : (size_t)rows * (size_t)cols * sizeof(uint16_t);
    if (parts[0].is_q8 != is_q8 || parts[1].is_q8 != is_q8 || parts[2].is_q8 != is_q8) {
        for (int i = 0; i < 3; i++) cudaFree(parts[i].d_ptr);
        return -4;
    }
    if (cudaMalloc(&out->d_ptr, part_bytes * 3u) != cudaSuccess) {
        for (int i = 0; i < 3; i++) cudaFree(parts[i].d_ptr);
        return -5;
    }
    for (int i = 0; i < 3; i++) {
        cudaMemcpy((uint8_t *)out->d_ptr + (size_t)i * part_bytes, parts[i].d_ptr, part_bytes, cudaMemcpyDeviceToDevice);
        cudaFree(parts[i].d_ptr);
    }
    out->rows  = rows * 3u;
    out->cols  = cols;
    out->is_q8 = is_q8;
    *vram_acc += part_bytes * 3u;
    return 0;
}

/* ── Pixtral ViT CUDA Kernels (Mistral-3 native vision, zero biases) ─────── */

/* Extract RGB [3, H, W] into row-major patches [H_p * W_p, 3 * P * P] FP16 */
__global__ void k_pixtral_patch_extract(
    const float * __restrict__ rgb_chw,
    __half      * __restrict__ out_patches,
    int H, int W, int P, int W_p
) {
    int ptr = blockIdx.x; /* 0 .. H_p * W_p - 1 */
    int py  = ptr / W_p;
    int px  = ptr - py * W_p;
    int pp  = P * P;
    int K   = 3 * pp;
    __half *dst = out_patches + (size_t)ptr * K;
    for (int idx = threadIdx.x; idx < K; idx += blockDim.x) {
        int c   = idx / pp;
        int rem = idx - c * pp;
        int dy  = rem / P;
        int dx  = rem - dy * P;
        int y   = py * P + dy;
        int x   = px * P + dx;
        dst[idx] = __float2half_rn(rgb_chw[((size_t)c * H + y) * W + x]);
    }
}

/* RMSNorm on [N, D] FP16 with FP32 weight, zero bias */
__global__ void k_mm_rmsnorm(
    const __half * __restrict__ x,
    const float  * __restrict__ w,
    __half       * __restrict__ out,
    int D, float eps
) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    const __half *src = x + (size_t)row * D;
    __half       *dst = out + (size_t)row * D;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(src[i]);
        ss += v * v;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < nwarps; wi++) tot += smem[wi];
        smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < D; i += blockDim.x) {
        dst[i] = __float2half_rn(__half2float(src[i]) * inv * w[i]);
    }
}

/* Fused residual add (r += s) + RMSNorm -> o on [N, D] FP16, zero bias */
__global__ void k_mm_residual_rmsnorm(
    __half       * __restrict__ res,
    const __half * __restrict__ add,
    const float  * __restrict__ w,
    __half       * __restrict__ out,
    int D, float eps
) {
    __shared__ float smem[8];
    int row = blockIdx.x;
    __half       *r = res + (size_t)row * D;
    const __half *s = add + (size_t)row * D;
    __half       *o = out + (size_t)row * D;
    int tid = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float ss = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(r[i]) + __half2float(s[i]);
        __half h = __float2half_rn(v);
        r[i] = h;
        float hf = __half2float(h);
        ss += hf * hf;
    }
    ss = warp_reduce_sum(ss);
    if (lane == 0) smem[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < nwarps; wi++) tot += smem[wi];
        smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < D; i += blockDim.x) {
        o[i] = __float2half_rn(__half2float(r[i]) * inv * w[i]);
    }
}

/* Pixtral 2D Axial RoPE matching transformers PixtralVisionRotaryEmbedding:
 *   inv_freq_h[j] = theta^(-4*j / d_head)       for j in [0, d_head/4)
 *   inv_freq_w[j] = theta^(-(4*j + 2) / d_head) for j in [0, d_head/4)
 *   rotate_half: (v[s], v[s + d_head/2]) for s in [0, d_head/2).
 * Grid: (N, n_head), Block: (d_head) -> tid < d_head/2 = Q, tid >= d_head/2 = K. */
__global__ void k_pixtral_rope_2d(
    __half * __restrict__ qkv,
    int N, int D, int n_head, int d_head, int W_p, float rope_theta
) {
    int ptr = blockIdx.x;
    int h   = blockIdx.y;
    int tid = threadIdx.x;
    int half = d_head >> 1;
    int quart = d_head >> 2;
    if (ptr >= N || h >= n_head || tid >= d_head) return;

    int is_k   = (tid >= half) ? 1 : 0;
    int sector = is_k ? (tid - half) : tid;
    int py = ptr / W_p;
    int px = ptr - py * W_p;

    float exp_idx = (sector < quart) ? (float)(4 * sector) : (float)(4 * (sector - quart) + 2);
    float pos     = (sector < quart) ? (float)py : (float)px;
    float angle   = pos * powf(rope_theta, -exp_idx / (float)d_head);
    float c = cosf(angle);
    float s = sinf(angle);

    __half *vec = qkv + (size_t)ptr * (3 * D) + (size_t)(is_k ? D : 0) + (size_t)h * d_head;
    float x0 = __half2float(vec[sector]);
    float x1 = __half2float(vec[sector + half]);
    vec[sector]        = __float2half_rn(x0 * c - x1 * s);
    vec[sector + half] = __float2half_rn(x0 * s + x1 * c);
}

/* SwiGLU in-place: gate[i] = silu(gate[i]) * up[i] on [N, F] FP16 */
__global__ void k_mm_swiglu_f16(
    __half * __restrict__ gate, const __half * __restrict__ up, size_t tot
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < tot) {
        float g = __half2float(gate[idx]);
        float u = __half2float(up[idx]);
        float s = g / (1.0f + expf(-g));
        gate[idx] = __float2half_rn(s * u);
    }
}

/* Exact Mistral3PatchMerger F.unfold (C, 2, 2) reorder:
 * src: [H_p * W_p, D] FP16 -> dst: [H_m * W_m, 4 * D] FP16
 * For merged tile (my, mx) and channel c: dst[c*4 + {0,1,2,3}] = (2my+0,2mx+0), (2my+0,2mx+1), (2my+1,2mx+0), (2my+1,2mx+1) */
__global__ void k_pixtral_patch_merge_unfold(
    const __half * __restrict__ src,
    __half       * __restrict__ dst,
    int W_p, int W_m, int H_m, int D
) {
    int m_idx = blockIdx.x; /* 0 .. H_m * W_m - 1 */
    if (m_idx >= H_m * W_m) return;
    int my = m_idx / W_m;
    int mx = m_idx - my * W_m;
    int p00 = (2 * my + 0) * W_p + (2 * mx + 0);
    int p01 = (2 * my + 0) * W_p + (2 * mx + 1);
    int p10 = (2 * my + 1) * W_p + (2 * mx + 0);
    int p11 = (2 * my + 1) * W_p + (2 * mx + 1);
    __half *out_row = dst + (size_t)m_idx * (size_t)(4 * D);
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        out_row[c * 4 + 0] = src[(size_t)p00 * D + c];
        out_row[c * 4 + 1] = src[(size_t)p01 * D + c];
        out_row[c * 4 + 2] = src[(size_t)p10 * D + c];
        out_row[c * 4 + 3] = src[(size_t)p11 * D + c];
    }
}

/* Exact erf GELU in-place on FP16 buffer (no bias, matches Mistral3MultiModalProjector) */
__global__ void k_mm_gelu_erf_f16(__half * __restrict__ x, size_t tot) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < tot) {
        float v = __half2float(x[idx]);
        float g = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
        x[idx] = __float2half_rn(g);
    }
}

/* Convert FP16 -> FP32 (no bias) */
__global__ void k_mm_f16_to_f32_nobias(const __half * __restrict__ src, float * __restrict__ dst, size_t tot) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < tot) dst[idx] = __half2float(src[idx]);
}

/* ── CUDA Kernels ────────────────────────────────────────────────────────── */

/* Optional Q8_0 -> FP16 dequantization kernel for AWZEAL_MMPROJ_Q8_RESIDENT=1 */
__global__ void k_mm_dequant_q8_to_f16(
    const uint8_t * __restrict__ src, __half * __restrict__ dst, uint32_t n_blocks
) {
    uint32_t blk  = blockIdx.x;
    uint32_t lane = threadIdx.x; /* 0..31 */
    if (blk >= n_blocks) return;
    const uint8_t *bp = src + (size_t)blk * 34u;
    uint16_t d_bits = (uint16_t)bp[0] | ((uint16_t)bp[1] << 8);
    float d = __half2float(__ushort_as_half(d_bits));
    int8_t q = (int8_t)bp[2 + lane];
    dst[(size_t)blk * 32u + lane] = __float2half_rn(d * (float)q);
}

/* Extract 16x16x3 patches from planar FP32 RGB [3, H, W] directly into
 * 2x2 spatial-merge block order: ptr = ((ty*W_m + tx)*4 + dy*2 + dx).
 * Output: [N_patches, 3*P*P] FP16 (row-major, layout [c][ky][kx]). */
__global__ void k_patch_extract_merge_reorder(
    const float * __restrict__ rgb_chw,
    __half      * __restrict__ patches,
    int H, int W, int P, int W_m
) {
    int ptr = blockIdx.x;
    int k   = threadIdx.x; /* 0..3*P*P-1, launch with 256 threads looping over k */
    int pp  = P * P;
    int K   = 3 * pp;

    int merge_idx = ptr >> 2;
    int sub       = ptr & 3;
    int ty = merge_idx / W_m;
    int tx = merge_idx - ty * W_m;
    int dy = sub >> 1;
    int dx = sub & 1;
    int py0 = (ty * 2 + dy) * P;
    int px0 = (tx * 2 + dx) * P;

    __half *out = patches + (size_t)ptr * K;
    size_t hw = (size_t)H * (size_t)W;
    for (int idx = k; idx < K; idx += blockDim.x) {
        int c   = idx / pp;
        int rem = idx - c * pp;
        int ky  = rem / P;
        int kx  = rem - ky * P;
        float v = rgb_chw[(size_t)c * hw + (size_t)(py0 + ky) * W + (px0 + kx)];
        out[idx] = __float2half_rn(v);
    }
}

/* Add patch_bias[d] and bilinearly interpolated 48x48 pos_embd (align_corners=true)
 * in 2x2 spatial-merge order to x[N_patches, D] FP16 in-place. */
__global__ void k_add_patch_bias_and_pos_embd(
    __half      * __restrict__ x,
    const float * __restrict__ patch_b,
    const float * __restrict__ pos_embd, /* [G*G, D] */
    int N, int D, int H_p, int W_p, int W_m, int G
) {
    int ptr = blockIdx.x;
    if (ptr >= N) return;

    int merge_idx = ptr >> 2;
    int sub       = ptr & 3;
    int ty = merge_idx / W_m;
    int tx = merge_idx - ty * W_m;
    int y  = ty * 2 + (sub >> 1);
    int x0_coord = tx * 2 + (sub & 1);

    float sy = (H_p > 1) ? ((float)y        * (float)(G - 1) / (float)(H_p - 1)) : 0.0f;
    float sx = (W_p > 1) ? ((float)x0_coord * (float)(G - 1) / (float)(W_p - 1)) : 0.0f;
    int iy0 = (int)floorf(sy);
    int ix0 = (int)floorf(sx);
    int iy1 = (iy0 + 1 < G) ? (iy0 + 1) : (G - 1);
    int ix1 = (ix0 + 1 < G) ? (ix0 + 1) : (G - 1);
    float wy = sy - (float)iy0;
    float wx = sx - (float)ix0;

    float w00 = (1.0f - wy) * (1.0f - wx);
    float w01 = (1.0f - wy) * wx;
    float w10 = wy * (1.0f - wx);
    float w11 = wy * wx;

    const float *e00 = pos_embd + (size_t)(iy0 * G + ix0) * D;
    const float *e01 = pos_embd + (size_t)(iy0 * G + ix1) * D;
    const float *e10 = pos_embd + (size_t)(iy1 * G + ix0) * D;
    const float *e11 = pos_embd + (size_t)(iy1 * G + ix1) * D;

    __half *row = x + (size_t)ptr * D;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float pe = w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
        float v  = __half2float(row[d]) + patch_b[d] + pe;
        row[d]   = __float2half_rn(v);
    }
}

/* LayerNorm (mean + var + weight + bias) on [N, D] FP16 -> FP16 */
__global__ void k_mm_layernorm(
    const __half * __restrict__ src,
    const float  * __restrict__ w,
    const float  * __restrict__ b,
    __half       * __restrict__ dst,
    int D, float eps
) {
    int row = blockIdx.x;
    const __half *s = src + (size_t)row * D;
    __half       *o = dst + (size_t)row * D;

    __shared__ float smem[16];
    int tid  = threadIdx.x;
    int lane = tid & 31;
    int warp = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) sum += __half2float(s[i]);
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < nwarps; wi++) tot += smem[wi];
        smem[0] = tot / (float)D;
    }
    __syncthreads();
    float mean = smem[0];

    float var = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float diff = __half2float(s[i]) - mean;
        var += diff * diff;
    }
    var = warp_reduce_sum(var);
    if (lane == 0) smem[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < nwarps; wi++) tot += smem[wi];
        smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float v = (__half2float(s[i]) - mean) * inv_std * w[i] + b[i];
        o[i] = __float2half_rn(v);
    }
}

/* Add F32 bias[cols] to [rows, cols] FP16 in-place */
__global__ void k_mm_add_bias_f16(
    __half * __restrict__ x, const float * __restrict__ bias, int rows, int cols
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * (size_t)cols;
    if (idx < tot) {
        int col = (int)(idx % (size_t)cols);
        x[idx] = __float2half_rn(__half2float(x[idx]) + bias[col]);
    }
}

/* Fused bias + residual add: dst[i] += src[i] + bias[col] */
__global__ void k_mm_residual_add_bias_f16(
    __half       * __restrict__ dst,
    const __half * __restrict__ src,
    const float  * __restrict__ bias,
    int rows, int cols
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * (size_t)cols;
    if (idx < tot) {
        int col = (int)(idx % (size_t)cols);
        float v = __half2float(dst[idx]) + __half2float(src[idx]) + bias[col];
        dst[idx] = __float2half_rn(v);
    }
}

/* Fused residual + bias -> FP16 store to x0, then bit-exact LayerNorm -> FP16 dst
 * (DeepInfer Dec 1 fused_linear_add_norm epilogue pattern for SM_89/SM_120/SM_121). */
__global__ void k_mm_residual_bias_layernorm(
    __half       * __restrict__ x0,
    const __half * src,
    const float  * __restrict__ bias,
    const float  * __restrict__ ln_w,
    const float  * __restrict__ ln_b,
    __half       * dst,
    int D, float eps
) {
    int row = blockIdx.x;
    __half       *r = x0  + (size_t)row * D;
    const __half *s = src + (size_t)row * D;
    __half       *o = dst + (size_t)row * D;

    __shared__ float smem[16];
    int tid    = threadIdx.x;
    int lane   = tid & 31;
    int warp   = tid >> 5;
    int nwarps = blockDim.x >> 5;

    float sum = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float v = __half2float(r[i]) + __half2float(s[i]) + bias[i];
        __half h = __float2half_rn(v);
        r[i] = h;
        sum += __half2float(h);
    }
    sum = warp_reduce_sum(sum);
    if (lane == 0) smem[warp] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < nwarps; wi++) tot += smem[wi];
        smem[0] = tot / (float)D;
    }
    __syncthreads();
    float mean = smem[0];

    float var = 0.0f;
    for (int i = tid; i < D; i += blockDim.x) {
        float diff = __half2float(r[i]) - mean;
        var += diff * diff;
    }
    var = warp_reduce_sum(var);
    if (lane == 0) smem[warp] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int wi = 0; wi < nwarps; wi++) tot += smem[wi];
        smem[0] = rsqrtf(tot / (float)D + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = tid; i < D; i += blockDim.x) {
        float v = (__half2float(r[i]) - mean) * inv_std * ln_w[i] + ln_b[i];
        o[i] = __float2half_rn(v);
    }
}

/* Fused bias + tanh GELU in-place on [rows, cols] FP16 */
__global__ void k_mm_gelu_bias_f16(
    __half * __restrict__ x, const float * __restrict__ bias, int rows, int cols
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * (size_t)cols;
    if (idx < tot) {
        int col = (int)(idx % (size_t)cols);
        float v = __half2float(x[idx]) + bias[col];
        float g = 0.5f * v * (1.0f + tanhf(0.7978845608f * v * (1.0f + 0.044715f * v * v)));
        x[idx] = __float2half_rn(g);
    }
}

/* Convert [rows, cols] FP16 + F32 bias -> FP32 output */
__global__ void k_mm_f16_to_f32_bias(
    const __half * __restrict__ src,
    const float  * __restrict__ bias,
    float        * __restrict__ dst,
    int rows, int cols
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)rows * (size_t)cols;
    if (idx < tot) {
        int col = (int)(idx % (size_t)cols);
        dst[idx] = __half2float(src[idx]) + bias[col];
    }
}

/* Qwen3-VL 2D Vision RoPE (GGML_ROPE_TYPE_VISION) applied in-place to Q and K
 * inside qkv[N, 3*D] FP16 (also adds qkv_b[3*D] if fused? No, qkv_b added before).
 * Exact parity with ggml-cuda/rope.cu rope_vision:
 *   n_dims = d_head / 2 (= 36), sections = {d_head/4, d_head/4} (= {18, 18})
 *   theta_scale = powf(10000.0f, -2.0f / n_dims)
 *   sector in [0, sec):      theta = pos_y * powf(theta_scale, sector)
 *   sector in [sec, 2*sec):  theta = pos_x * powf(theta_scale, sector - sec)
 *   rotates (v[sector], v[sector + n_dims]).
 * Grid: (N, n_head), Block: (d_head/2 * 2) -> each thread handles one pair for Q or K. */
__global__ void k_vit_rope_2d(
    __half * __restrict__ qkv,
    int N, int D, int n_head, int d_head, int W_m
) {
    int ptr = blockIdx.x;
    int h   = blockIdx.y;
    int tid = threadIdx.x; /* 0 .. d_head - 1: first half=Q, second half=K */
    int n_dims = d_head >> 1; /* 36 */
    if (ptr >= N || h >= n_head || tid >= d_head) return;

    int is_k   = (tid >= n_dims) ? 1 : 0;
    int sector = is_k ? (tid - n_dims) : tid; /* 0..35 */
    int sec    = d_head >> 2;                 /* 18 */

    int merge_idx = ptr >> 2;
    int sub       = ptr & 3;
    int ty = merge_idx / W_m;
    int tx = merge_idx - ty * W_m;
    int pos_y = ty * 2 + (sub >> 1);
    int pos_x = tx * 2 + (sub & 1);

    float theta_scale = powf(10000.0f, -2.0f / (float)n_dims);
    float theta;
    if (sector < sec) {
        theta = (float)pos_y * powf(theta_scale, (float)sector);
    } else {
        theta = (float)pos_x * powf(theta_scale, (float)(sector - sec));
    }
    float c = cosf(theta);
    float s = sinf(theta);

    __half *vec = qkv + (size_t)ptr * (3 * D) + (size_t)(is_k ? D : 0) + (size_t)h * d_head;
    float x0 = __half2float(vec[sector]);
    float x1 = __half2float(vec[sector + n_dims]);
    vec[sector]          = __float2half_rn(x0 * c - x1 * s);
    vec[sector + n_dims] = __float2half_rn(x0 * s + x1 * c);
}

/* Tiled online-softmax bidirectional FlashAttention for ViT (d_head <= 96, e.g. 72).
 * Grid: ((N + 3) / 4, n_head), Block: 128 (4 warps, 1 warp per query token).
 * Shared memory: sK[32][d_head] + sV[32][d_head] in FP16 (~9 KB for d_head=72). */
#define VIT_FA_BQ 4
#define VIT_FA_BK 32
__global__ void k_vit_flash_attn(
    const __half * __restrict__ qkv, /* [N, 3*D] */
    __half       * __restrict__ out, /* [N, D] */
    int N, int D, int d_head, float scale
) {
    extern __shared__ __half smem_kv[];
    __half *sK = smem_kv;
    __half *sV = smem_kv + VIT_FA_BK * d_head;

    int tid   = threadIdx.x;     /* 0..127 */
    int warp  = tid >> 5;        /* 0..3 */
    int lane  = tid & 31;        /* 0..31 */
    int h     = blockIdx.y;
    int q_idx = blockIdx.x * VIT_FA_BQ + warp;
    int q_valid = (q_idx < N);

    /* Load Q into registers (3 elements per lane covers d_head <= 96) */
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (q_valid) {
        const __half *qp = qkv + (size_t)q_idx * (3 * D) + (size_t)h * d_head;
        if (lane      < d_head) q0 = __half2float(qp[lane]);
        if (lane + 32 < d_head) q1 = __half2float(qp[lane + 32]);
        if (lane + 64 < d_head) q2 = __half2float(qp[lane + 64]);
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_i = -1e30f;
    float l_i = 0.0f;

    int tile_elems = VIT_FA_BK * d_head;

    for (int k_base = 0; k_base < N; k_base += VIT_FA_BK) {
        int k_cnt = (k_base + VIT_FA_BK <= N) ? VIT_FA_BK : (N - k_base);

        /* Cooperatively load K and V tiles into shared memory */
        for (int idx = tid; idx < k_cnt * d_head; idx += blockDim.x) {
            int j = idx / d_head;
            int d = idx - j * d_head;
            size_t base = (size_t)(k_base + j) * (3 * D) + (size_t)h * d_head + d;
            sK[idx] = qkv[base + D];
            sV[idx] = qkv[base + 2 * D];
        }
        __syncthreads();

        if (q_valid) {
            for (int j = 0; j < k_cnt; j++) {
                const __half *kp = sK + j * d_head;
                const __half *vp = sV + j * d_head;
                float dot = 0.0f;
                if (lane      < d_head) dot += q0 * __half2float(kp[lane]);
                if (lane + 32 < d_head) dot += q1 * __half2float(kp[lane + 32]);
                if (lane + 64 < d_head) dot += q2 * __half2float(kp[lane + 64]);
                dot = warp_reduce_sum(dot) * scale;

                float m_new = fmaxf(m_i, dot);
                float alpha = expf(m_i - m_new);
                float p     = expf(dot - m_new);
                l_i = l_i * alpha + p;
                if (lane      < d_head) o0 = o0 * alpha + p * __half2float(vp[lane]);
                if (lane + 32 < d_head) o1 = o1 * alpha + p * __half2float(vp[lane + 32]);
                if (lane + 64 < d_head) o2 = o2 * alpha + p * __half2float(vp[lane + 64]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    (void)tile_elems;
    if (q_valid) {
        float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        __half *op = out + (size_t)q_idx * D + (size_t)h * d_head;
        if (lane      < d_head) op[lane]      = __float2half_rn(o0 * inv_l);
        if (lane + 32 < d_head) op[lane + 32] = __float2half_rn(o1 * inv_l);
        if (lane + 64 < d_head) op[lane + 64] = __float2half_rn(o2 * inv_l);
    }
}

/* ── GEMM helper: C[M, N] = A[M, K] @ W[N, K]^T (FP16 TensorCore, FP32 accum) ── */

static int mm_gemm_f16(
    MmProjCtx *mm,
    const __half *A, int M, int K,
    const MmWeight *W,
    __half *C
) {
    int N = (int)W->rows;
    const __half *B_f16 = (const __half *)W->d_ptr;

    if (W->is_q8) {
        size_t need = (size_t)N * (size_t)K;
        if (need > mm->cap_deq_w) {
            if (mm->d_deq_w) cudaFree(mm->d_deq_w);
            if (cudaMalloc(&mm->d_deq_w, need * sizeof(__half)) != cudaSuccess) return -1;
            mm->cap_deq_w = need;
        }
        uint32_t n_blk = (uint32_t)(need / 32u);
        k_mm_dequant_q8_to_f16<<<n_blk, 32, 0, mm->stream>>>(
            (const uint8_t *)W->d_ptr, mm->d_deq_w, n_blk);
        B_f16 = mm->d_deq_w;
    }

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t st = cublasGemmEx(
        mm->cublas,
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        B_f16, CUDA_R_16F, K,
        A,     CUDA_R_16F, K,
        &beta,
        C,     CUDA_R_16F, N,
        CUBLAS_COMPUTE_32F,
        CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    return (st == CUBLAS_STATUS_SUCCESS) ? 0 : -2;
}

static int mm_ensure_scratch(MmProjCtx *mm, int N_patches, size_t rgb_floats) {
    if (rgb_floats > mm->cap_rgb) {
        if (mm->d_rgb) cudaFree(mm->d_rgb);
        if (cudaMalloc(&mm->d_rgb, rgb_floats * sizeof(float)) != cudaSuccess) return -1;
        mm->cap_rgb = rgb_floats;
    }
    if (N_patches > mm->cap_patches) {
        if (mm->d_x0)        cudaFree(mm->d_x0);
        if (mm->d_x1)        cudaFree(mm->d_x1);
        if (mm->d_big)       cudaFree(mm->d_big);
        if (mm->d_ffn_gate)  cudaFree(mm->d_ffn_gate);
        if (mm->d_mm_mid)    cudaFree(mm->d_mm_mid);
        if (mm->d_mm_out_h)  cudaFree(mm->d_mm_out_h);
        if (mm->d_mm_out_h2) cudaFree(mm->d_mm_out_h2);
        if (mm->d_mm_out_f)  cudaFree(mm->d_mm_out_f);

        int D = mm->n_embd;
        int F = mm->n_ff;
        int big_cols = (3 * D > F) ? (3 * D) : F;
        int patch_k  = 3 * mm->patch_size * mm->patch_size;
        if (patch_k > big_cols) big_cols = patch_k;
        int N_vis = N_patches / (mm->merge_size * mm->merge_size);
        int merged_d = D * mm->merge_size * mm->merge_size;

        if (cudaMalloc(&mm->d_x0,        (size_t)N_patches * D        * sizeof(__half)) != cudaSuccess) return -2;
        if (cudaMalloc(&mm->d_x1,        (size_t)N_patches * D        * sizeof(__half)) != cudaSuccess) return -3;
        if (cudaMalloc(&mm->d_big,       (size_t)N_patches * big_cols * sizeof(__half)) != cudaSuccess) return -4;
        if (mm->is_pixtral) {
            if (cudaMalloc(&mm->d_ffn_gate,  (size_t)N_patches * F            * sizeof(__half)) != cudaSuccess) return -41;
            if (cudaMalloc(&mm->d_mm_out_h2, (size_t)N_vis     * mm->proj_dim * sizeof(__half)) != cudaSuccess) return -42;
        }
        if (cudaMalloc(&mm->d_mm_mid,    (size_t)N_vis     * merged_d * sizeof(__half)) != cudaSuccess) return -5;
        if (cudaMalloc(&mm->d_mm_out_h,  (size_t)N_vis     * mm->proj_dim * sizeof(__half)) != cudaSuccess) return -6;
        if (cudaMalloc(&mm->d_mm_out_f,  (size_t)N_vis     * mm->proj_dim * sizeof(float))  != cudaSuccess) return -7;
        mm->cap_patches = N_patches;
    }
    return 0;
}

/* ── Public C API ────────────────────────────────────────────────────────── */

extern "C" void awzeal_mmproj_free(void) {
    if (!g_mmproj) return;
    MmProjCtx *mm = g_mmproj;
    if (mm->d_patch_w)  cudaFree(mm->d_patch_w);
    if (mm->d_patch_b)  cudaFree(mm->d_patch_b);
    if (mm->d_pos_embd) cudaFree(mm->d_pos_embd);
    if (mm->d_pre_ln_w) cudaFree(mm->d_pre_ln_w);
    if (mm->d_pre_ln_b) cudaFree(mm->d_pre_ln_b);
    if (mm->d_post_ln_w) cudaFree(mm->d_post_ln_w);
    if (mm->d_post_ln_b) cudaFree(mm->d_post_ln_b);
    if (mm->layers) {
        for (int l = 0; l < mm->n_layer; l++) {
            MmLayer *L = &mm->layers[l];
            if (L->d_ln1_w)    cudaFree(L->d_ln1_w);
            if (L->d_ln1_b)    cudaFree(L->d_ln1_b);
            if (L->d_ln2_w)    cudaFree(L->d_ln2_w);
            if (L->d_ln2_b)    cudaFree(L->d_ln2_b);
            if (L->qkv_w.d_ptr)    cudaFree(L->qkv_w.d_ptr);
            if (L->d_qkv_b)        cudaFree(L->d_qkv_b);
            if (L->out_w.d_ptr)      cudaFree(L->out_w.d_ptr);
            if (L->d_out_b)          cudaFree(L->d_out_b);
            if (L->ffn_gate_w.d_ptr) cudaFree(L->ffn_gate_w.d_ptr);
            if (L->ffn_up_w.d_ptr)   cudaFree(L->ffn_up_w.d_ptr);
            if (L->d_ffn_up_b)       cudaFree(L->d_ffn_up_b);
            if (L->ffn_dn_w.d_ptr)   cudaFree(L->ffn_dn_w.d_ptr);
            if (L->d_ffn_dn_b)       cudaFree(L->d_ffn_dn_b);
        }
        free(mm->layers);
    }
    if (mm->mm0_w.d_ptr) cudaFree(mm->mm0_w.d_ptr);
    if (mm->d_mm0_b)     cudaFree(mm->d_mm0_b);
    if (mm->mm1_w.d_ptr) cudaFree(mm->mm1_w.d_ptr);
    if (mm->mm2_w.d_ptr) cudaFree(mm->mm2_w.d_ptr);
    if (mm->d_mm2_b)     cudaFree(mm->d_mm2_b);
    if (mm->d_rgb)       cudaFree(mm->d_rgb);
    if (mm->d_x0)        cudaFree(mm->d_x0);
    if (mm->d_x1)        cudaFree(mm->d_x1);
    if (mm->d_big)       cudaFree(mm->d_big);
    if (mm->d_ffn_gate)  cudaFree(mm->d_ffn_gate);
    if (mm->d_mm_mid)    cudaFree(mm->d_mm_mid);
    if (mm->d_mm_out_h)  cudaFree(mm->d_mm_out_h);
    if (mm->d_mm_out_h2) cudaFree(mm->d_mm_out_h2);
    if (mm->d_mm_out_f)  cudaFree(mm->d_mm_out_f);
    if (mm->d_deq_w)     cudaFree(mm->d_deq_w);
    if (mm->own_cublas && mm->cublas) cublasDestroy(mm->cublas);
    if (mm->own_stream && mm->stream) cudaStreamDestroy(mm->stream);
    free(mm);
    g_mmproj = NULL;
}

extern "C" int awzeal_mmproj_load(const char *gguf_path) {
    if (!gguf_path || !gguf_path[0]) return -1;
    if (g_mmproj) awzeal_mmproj_free();

    FILE *f = fopen(gguf_path, "rb");
    if (!f) {
        fprintf(stderr, "[awzeal-mmproj] ERROR: cannot open %s\n", gguf_path);
        return -2;
    }

    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (mm_read_u32(f, &magic) || magic != MM_GGUF_MAGIC ||
        mm_read_u32(f, &version) || version < 2 || version > 3 ||
        mm_read_u64(f, &n_tensors) || mm_read_u64(f, &n_kv)) {
        fclose(f);
        fprintf(stderr, "[awzeal-mmproj] ERROR: invalid GGUF header\n");
        return -3;
    }

    MmProjCtx *mm = (MmProjCtx *)calloc(1, sizeof(MmProjCtx));
    if (!mm) { fclose(f); return -4; }

    /* Defaults matching Qwen3-VL mmproj */
    mm->image_size = 768;
    mm->patch_size = 16;
    mm->merge_size = 2;
    mm->n_embd     = 1152;
    mm->n_ff       = 4304;
    mm->n_layer    = 27;
    mm->n_head     = 16;
    mm->proj_dim   = 5120;
    mm->eps        = 1e-6f;
    mm->rope_theta = 10000.0f;
    mm->is_pixtral = 0;
    mm->image_mean[0] = mm->image_mean[1] = mm->image_mean[2] = 0.5f;
    mm->image_std[0]  = mm->image_std[1]  = mm->image_std[2]  = 0.5f;

    const char *env_q8 = getenv("AWZEAL_MMPROJ_Q8_RESIDENT");
    mm->q8_resident = (env_q8 && env_q8[0] == '1') ? 1 : 0;

    uint32_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; i++) {
        char key[192];
        uint32_t vtype = 0;
        if (mm_read_str(f, key, sizeof(key)) || mm_read_u32(f, &vtype)) {
            free(mm); fclose(f); return -5;
        }
        if ((strcmp(key, "general.architecture") == 0 || strcmp(key, "clip.projector_type") == 0) && vtype == MM_GT_STRING) {
            char sval[128];
            if (mm_read_str(f, sval, sizeof(sval))) { free(mm); fclose(f); return -5; }
            if (strstr(sval, "pixtral") != NULL) mm->is_pixtral = 1;
        } else if (strcmp(key, "general.alignment") == 0) {
            int al = 32; if (mm_read_int_val(f, vtype, &al)) { free(mm); fclose(f); return -5; }
            alignment = (uint32_t)al;
        } else if (strcmp(key, "clip.vision.image_size") == 0) {
            mm_read_int_val(f, vtype, &mm->image_size);
        } else if (strcmp(key, "clip.vision.patch_size") == 0) {
            mm_read_int_val(f, vtype, &mm->patch_size);
        } else if (strcmp(key, "clip.vision.spatial_merge_size") == 0) {
            mm_read_int_val(f, vtype, &mm->merge_size);
        } else if (strcmp(key, "clip.vision.embedding_length") == 0) {
            mm_read_int_val(f, vtype, &mm->n_embd);
        } else if (strcmp(key, "clip.vision.feed_forward_length") == 0) {
            mm_read_int_val(f, vtype, &mm->n_ff);
        } else if (strcmp(key, "clip.vision.block_count") == 0) {
            mm_read_int_val(f, vtype, &mm->n_layer);
        } else if (strcmp(key, "clip.vision.attention.head_count") == 0) {
            mm_read_int_val(f, vtype, &mm->n_head);
        } else if (strcmp(key, "clip.vision.projection_dim") == 0) {
            mm_read_int_val(f, vtype, &mm->proj_dim);
        } else if (strcmp(key, "clip.vision.attention.layer_norm_epsilon") == 0 && vtype == MM_GT_FLOAT32) {
            mm_read_f32(f, &mm->eps);
        } else if (strcmp(key, "clip.vision.rope_theta") == 0 && vtype == MM_GT_FLOAT32) {
            mm_read_f32(f, &mm->rope_theta);
        } else if ((strcmp(key, "clip.vision.image_mean") == 0 || strcmp(key, "clip.vision.image_std") == 0) && vtype == MM_GT_ARRAY) {
            uint32_t et = 0; uint64_t cnt = 0;
            mm_read_u32(f, &et); mm_read_u64(f, &cnt);
            float *dst = (strcmp(key, "clip.vision.image_mean") == 0) ? mm->image_mean : mm->image_std;
            for (uint64_t k = 0; k < cnt; k++) {
                float fv = 0.5f;
                if (et == MM_GT_FLOAT32) mm_read_f32(f, &fv);
                else mm_skip_val(f, et);
                if (k < 3) dst[k] = fv;
            }
        } else {
            if (mm_skip_val(f, vtype)) { free(mm); fclose(f); return -5; }
        }
    }
    mm->d_head = mm->n_embd / mm->n_head;

    /* Read tensor directory */
    MmTensorInfo *tinfos = (MmTensorInfo *)calloc((size_t)n_tensors, sizeof(MmTensorInfo));
    if (!tinfos) { free(mm); fclose(f); return -6; }
    for (uint64_t i = 0; i < n_tensors; i++) {
        MmTensorInfo *ti = &tinfos[i];
        if (mm_read_str(f, ti->name, sizeof(ti->name)) || mm_read_u32(f, &ti->n_dims)) {
            free(tinfos); free(mm); fclose(f); return -7;
        }
        for (uint32_t d = 0; d < ti->n_dims; d++) {
            uint64_t dim = 1;
            if (mm_read_u64(f, &dim)) { free(tinfos); free(mm); fclose(f); return -7; }
            if (d < 4) ti->ne[d] = dim;
        }
        if (mm_read_u32(f, &ti->type) || mm_read_u64(f, &ti->offset)) {
            free(tinfos); free(mm); fclose(f); return -7;
        }
    }

    off_t cur_pos = ftello(f);
    uint64_t data_base = (((uint64_t)cur_pos + alignment - 1u) / alignment) * alignment;

    /* Attach to g_gpu_model stream/cublas if available, else create standalone */
    if (g_gpu_model && g_gpu_model->ready && g_gpu_model->cublas) {
        mm->stream     = g_gpu_model->stream;
        mm->cublas     = g_gpu_model->cublas;
        mm->own_stream = 0;
        mm->own_cublas = 0;
    } else {
        cudaStreamCreate(&mm->stream);
        cublasCreate(&mm->cublas);
        cublasSetStream(mm->cublas, mm->stream);
        mm->own_stream = 1;
        mm->own_cublas = 1;
    }

    /* 1. Patch embeddings: F16 direct (Pixtral) or F32 pre-summed v.patch_embd.weight + .1 (Qwen3-VL) */
    const MmTensorInfo *tp0 = mm_find_tensor(tinfos, n_tensors, "v.patch_embd.weight");
    const MmTensorInfo *tp1 = mm_find_tensor(tinfos, n_tensors, "v.patch_embd.weight.1");
    if (!tp0) { free(tinfos); free(mm); fclose(f); return -10; }
    size_t patch_nelem = (size_t)mm->n_embd * 3u * (size_t)mm->patch_size * (size_t)mm->patch_size;
    uint16_t *pw_f16 = (uint16_t *)malloc(patch_nelem * sizeof(uint16_t));
    if (!pw_f16) { free(tinfos); free(mm); fclose(f); return -11; }
    if (tp0->type == MM_TYPE_F16 && !tp1) {
        if (fseeko(f, (off_t)(data_base + tp0->offset), SEEK_SET) != 0 ||
            mm_fread_exact(f, pw_f16, patch_nelem * sizeof(uint16_t)) != 0) {
            free(pw_f16); free(tinfos); free(mm); fclose(f); return -11;
        }
    } else {
        float *pw0 = (float *)malloc(patch_nelem * sizeof(float));
        if (!pw0 || fseeko(f, (off_t)(data_base + tp0->offset), SEEK_SET) != 0 ||
            mm_fread_exact(f, pw0, patch_nelem * sizeof(float)) != 0) {
            free(pw0); free(pw_f16); free(tinfos); free(mm); fclose(f); return -11;
        }
        if (tp1) {
            float *pw1 = (float *)malloc(patch_nelem * sizeof(float));
            if (!pw1 || fseeko(f, (off_t)(data_base + tp1->offset), SEEK_SET) != 0 ||
                mm_fread_exact(f, pw1, patch_nelem * sizeof(float)) != 0) {
                free(pw1); free(pw0); free(pw_f16); free(tinfos); free(mm); fclose(f); return -12;
            }
            for (size_t i = 0; i < patch_nelem; i++) pw0[i] += pw1[i];
            free(pw1);
        }
        for (size_t i = 0; i < patch_nelem; i++) pw_f16[i] = mm_f32_to_f16_host(pw0[i]);
        free(pw0);
    }
    if (cudaMalloc(&mm->d_patch_w, patch_nelem * sizeof(uint16_t)) != cudaSuccess) {
        free(pw_f16); free(tinfos); free(mm); fclose(f); return -13;
    }
    cudaMemcpy(mm->d_patch_w, pw_f16, patch_nelem * sizeof(uint16_t), cudaMemcpyHostToDevice);
    free(pw_f16);
    mm->vram_weights_bytes += patch_nelem * sizeof(uint16_t);

    /* Branch: Pixtral ViT (Mistral-3) vs Qwen3-VL ViT */
    if (mm->is_pixtral) {
        if (mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "v.pre_ln.weight"),
                               &mm->d_pre_ln_w, &mm->vram_weights_bytes) != 0) {
            free(tinfos); g_mmproj = mm; awzeal_mmproj_free(); fclose(f); return -14;
        }
        mm->layers = (MmLayer *)calloc((size_t)mm->n_layer, sizeof(MmLayer));
        if (!mm->layers) { free(tinfos); g_mmproj = mm; awzeal_mmproj_free(); fclose(f); return -16; }

        for (int l = 0; l < mm->n_layer; l++) {
            MmLayer *L = &mm->layers[l];
            char nm[128], nq[128], nk[128], nv[128];
            int rc = 0;
            snprintf(nm, sizeof(nm), "v.blk.%d.attn_norm.weight", l);
            rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_ln1_w, &mm->vram_weights_bytes);
            snprintf(nm, sizeof(nm), "v.blk.%d.ffn_norm.weight", l);
            rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_ln2_w, &mm->vram_weights_bytes);

            snprintf(nq, sizeof(nq), "v.blk.%d.attn_q.weight", l);
            snprintf(nk, sizeof(nk), "v.blk.%d.attn_k.weight", l);
            snprintf(nv, sizeof(nv), "v.blk.%d.attn_v.weight", l);
            rc |= mm_load_qkv_concat_to_gpu(f, data_base,
                mm_find_tensor(tinfos, n_tensors, nq),
                mm_find_tensor(tinfos, n_tensors, nk),
                mm_find_tensor(tinfos, n_tensors, nv),
                mm->q8_resident, &L->qkv_w, &mm->vram_weights_bytes);

            snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", l);
            rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), mm->q8_resident, &L->out_w, &mm->vram_weights_bytes);
            snprintf(nm, sizeof(nm), "v.blk.%d.ffn_gate.weight", l);
            rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), mm->q8_resident, &L->ffn_gate_w, &mm->vram_weights_bytes);
            snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", l);
            rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), mm->q8_resident, &L->ffn_up_w, &mm->vram_weights_bytes);
            snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", l);
            rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), mm->q8_resident, &L->ffn_dn_w, &mm->vram_weights_bytes);
            if (rc != 0) {
                fprintf(stderr, "[awzeal-mmproj] ERROR: failed loading Pixtral layer %d\n", l);
                free(tinfos); g_mmproj = mm; awzeal_mmproj_free(); fclose(f); return -17;
            }
        }

        int rc = 0;
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "mm.norm.weight"), &mm->d_post_ln_w, &mm->vram_weights_bytes);
        rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "mm.patch_merger.weight"), mm->q8_resident, &mm->mm0_w, &mm->vram_weights_bytes);
        rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "mm.linear_1.weight"), mm->q8_resident, &mm->mm1_w, &mm->vram_weights_bytes);
        rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "mm.linear_2.weight"), mm->q8_resident, &mm->mm2_w, &mm->vram_weights_bytes);
        free(tinfos);
        fclose(f);
        if (rc != 0) { g_mmproj = mm; awzeal_mmproj_free(); return -18; }

        mm->ready = 1;
        g_mmproj  = mm;
        fprintf(stderr,
                "[awzeal-mmproj] loaded Pixtral %s: %dL ViT (D=%d, F=%d, H=%d, d_head=%d, patch=%d, merge=%d -> proj=%d) %.1f MiB VRAM (%s)\n",
                gguf_path, mm->n_layer, mm->n_embd, mm->n_ff, mm->n_head, mm->d_head,
                mm->patch_size, mm->merge_size, mm->proj_dim,
                (double)mm->vram_weights_bytes / (1024.0 * 1024.0),
                mm->q8_resident ? "Q8_0 resident" : "FP16 resident");
        return 0;
    }

    /* 2. Patch bias & Position embeddings (Qwen3-VL) */
    if (mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "v.patch_embd.bias"),
                           &mm->d_patch_b, &mm->vram_weights_bytes) != 0) {
        free(tinfos); g_mmproj = mm; awzeal_mmproj_free(); fclose(f); return -14;
    }
    const MmTensorInfo *tpos = mm_find_tensor(tinfos, n_tensors, "v.position_embd.weight");
    if (!tpos || mm_load_f32_to_gpu(f, data_base, tpos, &mm->d_pos_embd, &mm->vram_weights_bytes) != 0) {
        free(tinfos); g_mmproj = mm; awzeal_mmproj_free(); fclose(f); return -15;
    }
    mm->pos_grid = (int)llround(sqrt((double)tpos->ne[1]));

    /* Optional pre_ln */
    const MmTensorInfo *tpre_w = mm_find_tensor(tinfos, n_tensors, "v.pre_ln.weight");
    const MmTensorInfo *tpre_b = mm_find_tensor(tinfos, n_tensors, "v.pre_ln.bias");
    if (tpre_w && tpre_b) {
        mm_load_f32_to_gpu(f, data_base, tpre_w, &mm->d_pre_ln_w, &mm->vram_weights_bytes);
        mm_load_f32_to_gpu(f, data_base, tpre_b, &mm->d_pre_ln_b, &mm->vram_weights_bytes);
    }

    /* 3. ViT transformer layers */
    mm->layers = (MmLayer *)calloc((size_t)mm->n_layer, sizeof(MmLayer));
    if (!mm->layers) { free(tinfos); g_mmproj = mm; awzeal_mmproj_free(); fclose(f); return -16; }

    for (int l = 0; l < mm->n_layer; l++) {
        MmLayer *L = &mm->layers[l];
        char nm[128];
        int rc = 0;
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.weight", l);
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_ln1_w, &mm->vram_weights_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln1.bias", l);
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_ln1_b, &mm->vram_weights_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.weight", l);
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_ln2_w, &mm->vram_weights_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ln2.bias", l);
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_ln2_b, &mm->vram_weights_bytes);

        snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.weight", l);
        rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), mm->q8_resident, &L->qkv_w, &mm->vram_weights_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_qkv.bias", l);
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_qkv_b, &mm->vram_weights_bytes);

        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.weight", l);
        rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), mm->q8_resident, &L->out_w, &mm->vram_weights_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.attn_out.bias", l);
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_out_b, &mm->vram_weights_bytes);

        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.weight", l);
        rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), mm->q8_resident, &L->ffn_up_w, &mm->vram_weights_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_up.bias", l);
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_ffn_up_b, &mm->vram_weights_bytes);

        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.weight", l);
        rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), mm->q8_resident, &L->ffn_dn_w, &mm->vram_weights_bytes);
        snprintf(nm, sizeof(nm), "v.blk.%d.ffn_down.bias", l);
        rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, nm), &L->d_ffn_dn_b, &mm->vram_weights_bytes);

        if (rc != 0) {
            fprintf(stderr, "[awzeal-mmproj] ERROR: failed loading layer %d\n", l);
            free(tinfos); g_mmproj = mm; awzeal_mmproj_free(); fclose(f); return -17;
        }
    }

    /* 4. Post-LayerNorm + Merger MLP (mm.0, mm.2) */
    int rc = 0;
    rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "v.post_ln.weight"), &mm->d_post_ln_w, &mm->vram_weights_bytes);
    rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "v.post_ln.bias"),   &mm->d_post_ln_b, &mm->vram_weights_bytes);
    rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "mm.0.weight"), mm->q8_resident, &mm->mm0_w, &mm->vram_weights_bytes);
    rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "mm.0.bias"),        &mm->d_mm0_b, &mm->vram_weights_bytes);
    rc |= mm_load_weight_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "mm.2.weight"), mm->q8_resident, &mm->mm2_w, &mm->vram_weights_bytes);
    rc |= mm_load_f32_to_gpu(f, data_base, mm_find_tensor(tinfos, n_tensors, "mm.2.bias"),        &mm->d_mm2_b, &mm->vram_weights_bytes);

    free(tinfos);
    fclose(f);
    if (rc != 0) {
        g_mmproj = mm; awzeal_mmproj_free(); return -18;
    }

    mm->ready = 1;
    g_mmproj  = mm;
    fprintf(stderr,
            "[awzeal-mmproj] loaded %s: %dL ViT (D=%d, F=%d, H=%d, d_head=%d, patch=%d, merge=%d, pos=%dx%d -> proj=%d) %.1f MiB VRAM (%s)\n",
            gguf_path, mm->n_layer, mm->n_embd, mm->n_ff, mm->n_head, mm->d_head,
            mm->patch_size, mm->merge_size, mm->pos_grid, mm->pos_grid, mm->proj_dim,
            (double)mm->vram_weights_bytes / (1024.0 * 1024.0),
            mm->q8_resident ? "Q8_0 resident" : "FP16 resident");
    return 0;
}

extern "C" int awzeal_mmproj_is_pixtral(void) {
    return (g_mmproj && g_mmproj->ready && g_mmproj->is_pixtral) ? 1 : 0;
}

extern "C" int awzeal_mmproj_dims(
    int *out_patch, int *out_merge, int *out_proj_dim, int *out_img_size,
    float *out_mean3, float *out_std3
) {
    if (!g_mmproj || !g_mmproj->ready) return -1;
    if (out_patch)    *out_patch    = g_mmproj->patch_size;
    if (out_merge)    *out_merge    = g_mmproj->merge_size;
    if (out_proj_dim) *out_proj_dim = g_mmproj->proj_dim;
    if (out_img_size) *out_img_size = g_mmproj->image_size;
    if (out_mean3) { out_mean3[0] = g_mmproj->image_mean[0]; out_mean3[1] = g_mmproj->image_mean[1]; out_mean3[2] = g_mmproj->image_mean[2]; }
    if (out_std3)  { out_std3[0]  = g_mmproj->image_std[0];  out_std3[1]  = g_mmproj->image_std[1];  out_std3[2]  = g_mmproj->image_std[2]; }
    return 0;
}

static int awzeal_mmproj_encode_rgb_pixtral(
    MmProjCtx *mm, const float *rgb_chw, int width, int height,
    float *out_embd_f32, int *out_nx, int *out_ny
) {
    int W_p = width  / mm->patch_size;
    int H_p = height / mm->patch_size;
    int W_m = W_p / mm->merge_size;
    int H_m = H_p / mm->merge_size;
    int N   = W_p * H_p;
    int N_vis = W_m * H_m;
    int D   = mm->n_embd;
    int F   = mm->n_ff;
    int patch_k = 3 * mm->patch_size * mm->patch_size;

    size_t rgb_floats = (size_t)3 * (size_t)width * (size_t)height;
    if (mm_ensure_scratch(mm, N, rgb_floats) != 0) return -3;

    cudaStream_t st = mm->stream;
    cublasSetStream(mm->cublas, st);

    /* 1. Upload normalized CHW RGB [3, H, W] and extract row-major patches -> d_big [N, 3*P*P] */
    cudaMemcpyAsync(mm->d_rgb, rgb_chw, rgb_floats * sizeof(float), cudaMemcpyHostToDevice, st);
    k_pixtral_patch_extract<<<N, 256, 0, st>>>(mm->d_rgb, mm->d_big, height, width, mm->patch_size, W_p);

    /* 2. Patch conv GEMM -> d_x0 [N, D] + ln_pre RMSNorm -> d_x0 */
    {
        MmWeight pw = { mm->d_patch_w, (uint32_t)D, (uint32_t)patch_k, 0 };
        if (mm_gemm_f16(mm, mm->d_big, N, patch_k, &pw, mm->d_x0) != 0) return -4;
    }
    k_mm_rmsnorm<<<N, 256, 0, st>>>(mm->d_x0, mm->d_pre_ln_w, mm->d_x0, D, mm->eps);

    /* 3. 24 Pixtral ViT blocks (RMSNorm + 2D Axial RoPE + FlashAttention + SwiGLU FFN) */
    float kq_scale = 1.0f / sqrtf((float)mm->d_head);
    size_t fa_shmem = (size_t)(2 * VIT_FA_BK * mm->d_head) * sizeof(__half);

    if (mm->n_layer > 0) {
        k_mm_rmsnorm<<<N, 256, 0, st>>>(mm->d_x0, mm->layers[0].d_ln1_w, mm->d_x1, D, mm->eps);
    }
    for (int l = 0; l < mm->n_layer; l++) {
        const MmLayer *L = &mm->layers[l];
        if (mm_gemm_f16(mm, mm->d_x1, N, D, &L->qkv_w, mm->d_big) != 0) return -5;
        {
            dim3 grid((unsigned int)N, (unsigned int)mm->n_head);
            k_pixtral_rope_2d<<<grid, mm->d_head, 0, st>>>(
                mm->d_big, N, D, mm->n_head, mm->d_head, W_p, mm->rope_theta);
        }
        {
            dim3 grid((unsigned int)((N + VIT_FA_BQ - 1) / VIT_FA_BQ), (unsigned int)mm->n_head);
            k_vit_flash_attn<<<grid, 128, fa_shmem, st>>>(
                mm->d_big, mm->d_x1, N, D, mm->d_head, kq_scale);
        }
        if (mm_gemm_f16(mm, mm->d_x1, N, D, &L->out_w, mm->d_big) != 0) return -6;
        k_mm_residual_rmsnorm<<<N, 256, 0, st>>>(mm->d_x0, mm->d_big, L->d_ln2_w, mm->d_x1, D, mm->eps);

        /* SwiGLU FFN: gate -> d_ffn_gate, up -> d_big, gate = silu(gate) * up -> down -> d_x1 */
        if (mm_gemm_f16(mm, mm->d_x1, N, D, &L->ffn_gate_w, mm->d_ffn_gate) != 0) return -7;
        if (mm_gemm_f16(mm, mm->d_x1, N, D, &L->ffn_up_w,   mm->d_big)      != 0) return -7;
        {
            size_t tot = (size_t)N * (size_t)F;
            k_mm_swiglu_f16<<<(unsigned int)((tot + 255u) / 256u), 256, 0, st>>>(mm->d_ffn_gate, mm->d_big, tot);
        }
        if (mm_gemm_f16(mm, mm->d_ffn_gate, N, F, &L->ffn_dn_w, mm->d_x1) != 0) return -8;
        if (l + 1 < mm->n_layer) {
            k_mm_residual_rmsnorm<<<N, 256, 0, st>>>(mm->d_x0, mm->d_x1, mm->layers[l + 1].d_ln1_w, mm->d_x1, D, mm->eps);
        } else {
            k_mm_residual_rmsnorm<<<N, 256, 0, st>>>(mm->d_x0, mm->d_x1, mm->d_post_ln_w, mm->d_x1, D, mm->eps);
        }
    }
    if (mm->n_layer == 0) {
        k_mm_rmsnorm<<<N, 256, 0, st>>>(mm->d_x0, mm->d_post_ln_w, mm->d_x1, D, mm->eps);
    }

    /* 4. Mistral3PatchMerger (unfold C,2,2 -> d_mm_mid [N_vis, 4*D] -> mm0_w -> d_x0 [N_vis, D]) */
    int merged_d = D * mm->merge_size * mm->merge_size;
    k_pixtral_patch_merge_unfold<<<N_vis, 256, 0, st>>>(mm->d_x1, mm->d_mm_mid, W_p, W_m, H_m, D);
    if (mm_gemm_f16(mm, mm->d_mm_mid, N_vis, merged_d, &mm->mm0_w, mm->d_x0) != 0) return -9;

    /* 5. linear_1 -> exact erf GELU -> linear_2 -> FP32 host output */
    if (mm_gemm_f16(mm, mm->d_x0, N_vis, D, &mm->mm1_w, mm->d_mm_out_h) != 0) return -10;
    {
        size_t tot = (size_t)N_vis * (size_t)mm->proj_dim;
        k_mm_gelu_erf_f16<<<(unsigned int)((tot + 255u) / 256u), 256, 0, st>>>(mm->d_mm_out_h, tot);
    }
    if (mm_gemm_f16(mm, mm->d_mm_out_h, N_vis, mm->proj_dim, &mm->mm2_w, mm->d_mm_out_h2) != 0) return -10;
    {
        size_t tot = (size_t)N_vis * (size_t)mm->proj_dim;
        k_mm_f16_to_f32_nobias<<<(unsigned int)((tot + 255u) / 256u), 256, 0, st>>>(mm->d_mm_out_h2, mm->d_mm_out_f, tot);
    }

    size_t out_bytes = (size_t)N_vis * (size_t)mm->proj_dim * sizeof(float);
    if (cudaMemcpyAsync(out_embd_f32, mm->d_mm_out_f, out_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess) return -11;
    if (cudaStreamSynchronize(st) != cudaSuccess) return -12;

    if (out_nx) *out_nx = W_m;
    if (out_ny) *out_ny = H_m;
    return N_vis;
}

extern "C" int awzeal_mmproj_encode_rgb(
    const float *rgb_chw, int width, int height,
    float *out_embd_f32, int *out_nx, int *out_ny
) {
    if (!g_mmproj || !g_mmproj->ready || !rgb_chw || !out_embd_f32) return -1;
    MmProjCtx *mm = g_mmproj;

    int factor = mm->patch_size * mm->merge_size; /* 32 (Qwen3-VL) or 28 (Pixtral) */
    if (width <= 0 || height <= 0 || (width % factor) != 0 || (height % factor) != 0) {
        fprintf(stderr, "[awzeal-mmproj] ERROR: image %dx%d must be divisible by %d\n", width, height, factor);
        return -2;
    }
    if (mm->is_pixtral) {
        return awzeal_mmproj_encode_rgb_pixtral(mm, rgb_chw, width, height, out_embd_f32, out_nx, out_ny);
    }

    int W_p = width  / mm->patch_size;
    int H_p = height / mm->patch_size;
    int W_m = W_p / mm->merge_size;
    int H_m = H_p / mm->merge_size;
    int N   = W_p * H_p;
    int N_vis = W_m * H_m;
    int D   = mm->n_embd;
    int F   = mm->n_ff;
    int patch_k = 3 * mm->patch_size * mm->patch_size;

    size_t rgb_floats = (size_t)3 * (size_t)width * (size_t)height;
    if (mm_ensure_scratch(mm, N, rgb_floats) != 0) return -3;

    cudaStream_t st = mm->stream;
    cublasSetStream(mm->cublas, st);

    /* 1. Upload normalized planar RGB [3, H, W] */
    cudaMemcpyAsync(mm->d_rgb, rgb_chw, rgb_floats * sizeof(float), cudaMemcpyHostToDevice, st);

    /* 2. Extract patches directly in 2x2 spatial-merge order into d_big [N, 768] */
    k_patch_extract_merge_reorder<<<N, 256, 0, st>>>(
        mm->d_rgb, mm->d_big, height, width, mm->patch_size, W_m);

    /* 3. Patch linear projection: d_x0[N, D] = d_big[N, 768] @ d_patch_w[D, 768]^T */
    {
        MmWeight pw = { mm->d_patch_w, (uint32_t)D, (uint32_t)patch_k, 0 };
        if (mm_gemm_f16(mm, mm->d_big, N, patch_k, &pw, mm->d_x0) != 0) return -4;
    }

    /* 4. Add patch_bias + bilinearly interpolated 48x48 learned pos_embd */
    k_add_patch_bias_and_pos_embd<<<N, 256, 0, st>>>(
        mm->d_x0, mm->d_patch_b, mm->d_pos_embd,
        N, D, H_p, W_p, W_m, mm->pos_grid);

    /* Optional pre-LayerNorm */
    if (mm->d_pre_ln_w && mm->d_pre_ln_b) {
        k_mm_layernorm<<<N, 256, 0, st>>>(mm->d_x0, mm->d_pre_ln_w, mm->d_pre_ln_b, mm->d_x0, D, mm->eps);
    }

    /* 5. 27 ViT transformer layers (with fused residual+bias+LayerNorm epilogues) */
    float kq_scale = 1.0f / sqrtf((float)mm->d_head);
    size_t fa_shmem = (size_t)(2 * VIT_FA_BK * mm->d_head) * sizeof(__half);

    if (mm->n_layer > 0) {
        k_mm_layernorm<<<N, 256, 0, st>>>(mm->d_x0, mm->layers[0].d_ln1_w, mm->layers[0].d_ln1_b, mm->d_x1, D, mm->eps);
    }

    for (int l = 0; l < mm->n_layer; l++) {
        const MmLayer *L = &mm->layers[l];

        /* QKV projection: d_big[N, 3*D] = d_x1[N, D] @ qkv_w^T + qkv_b */
        if (mm_gemm_f16(mm, mm->d_x1, N, D, &L->qkv_w, mm->d_big) != 0) return -5;
        {
            size_t tot = (size_t)N * (size_t)(3 * D);
            k_mm_add_bias_f16<<<(unsigned int)((tot + 255u) / 256u), 256, 0, st>>>(
                mm->d_big, L->d_qkv_b, N, 3 * D);
        }

        /* 2D Vision RoPE on Q and K in-place */
        {
            dim3 grid((unsigned int)N, (unsigned int)mm->n_head);
            k_vit_rope_2d<<<grid, mm->d_head, 0, st>>>(
                mm->d_big, N, D, mm->n_head, mm->d_head, W_m);
        }

        /* Full bidirectional FlashAttention: d_big -> d_x1[N, D] */
        {
            dim3 grid((unsigned int)((N + VIT_FA_BQ - 1) / VIT_FA_BQ), (unsigned int)mm->n_head);
            k_vit_flash_attn<<<grid, 128, fa_shmem, st>>>(
                mm->d_big, mm->d_x1, N, D, mm->d_head, kq_scale);
        }

        /* Attention output proj: d_big[N, D] = d_x1[N, D] @ out_w^T, then fused residual + bias + LN2 -> d_x1 */
        if (mm_gemm_f16(mm, mm->d_x1, N, D, &L->out_w, mm->d_big) != 0) return -6;
        k_mm_residual_bias_layernorm<<<N, 256, 0, st>>>(
            mm->d_x0, mm->d_big, L->d_out_b, L->d_ln2_w, L->d_ln2_b, mm->d_x1, D, mm->eps);

        /* FFN up: d_big[N, F] = d_x1[N, D] @ ffn_up_w^T, then fused bias + tanh GELU */
        if (mm_gemm_f16(mm, mm->d_x1, N, D, &L->ffn_up_w, mm->d_big) != 0) return -7;
        {
            size_t tot = (size_t)N * (size_t)F;
            k_mm_gelu_bias_f16<<<(unsigned int)((tot + 255u) / 256u), 256, 0, st>>>(
                mm->d_big, L->d_ffn_up_b, N, F);
        }

        /* FFN down: d_x1[N, D] = d_big[N, F] @ ffn_dn_w^T, then fused residual + bias + next LN1 (or post_ln) */
        if (mm_gemm_f16(mm, mm->d_big, N, F, &L->ffn_dn_w, mm->d_x1) != 0) return -8;
        if (l + 1 < mm->n_layer) {
            const MmLayer *Ln = &mm->layers[l + 1];
            k_mm_residual_bias_layernorm<<<N, 256, 0, st>>>(
                mm->d_x0, mm->d_x1, L->d_ffn_dn_b, Ln->d_ln1_w, Ln->d_ln1_b, mm->d_x1, D, mm->eps);
        } else {
            k_mm_residual_bias_layernorm<<<N, 256, 0, st>>>(
                mm->d_x0, mm->d_x1, L->d_ffn_dn_b, mm->d_post_ln_w, mm->d_post_ln_b, mm->d_x1, D, mm->eps);
        }
    }

    /* 6. Post-LayerNorm already fused into final layer when n_layer > 0 (d_x1 in 2x2 merge order -> zero-copy!) */
    if (mm->n_layer == 0) {
        k_mm_layernorm<<<N, 256, 0, st>>>(mm->d_x0, mm->d_post_ln_w, mm->d_post_ln_b, mm->d_x1, D, mm->eps);
    }

    /* 7. Merger MLP: mm.0 (4608 -> 4608) + bias + tanh GELU -> mm.2 (4608 -> 5120) + bias -> FP32 */
    int merged_d = D * mm->merge_size * mm->merge_size;
    if (mm_gemm_f16(mm, mm->d_x1, N_vis, merged_d, &mm->mm0_w, mm->d_mm_mid) != 0) return -9;
    {
        size_t tot = (size_t)N_vis * (size_t)merged_d;
        k_mm_gelu_bias_f16<<<(unsigned int)((tot + 255u) / 256u), 256, 0, st>>>(
            mm->d_mm_mid, mm->d_mm0_b, N_vis, merged_d);
    }

    if (mm_gemm_f16(mm, mm->d_mm_mid, N_vis, merged_d, &mm->mm2_w, mm->d_mm_out_h) != 0) return -10;
    {
        size_t tot = (size_t)N_vis * (size_t)mm->proj_dim;
        k_mm_f16_to_f32_bias<<<(unsigned int)((tot + 255u) / 256u), 256, 0, st>>>(
            mm->d_mm_out_h, mm->d_mm2_b, mm->d_mm_out_f, N_vis, mm->proj_dim);
    }

    /* 8. Copy projected FP32 embeddings [N_vis, proj_dim] to host */
    size_t out_bytes = (size_t)N_vis * (size_t)mm->proj_dim * sizeof(float);
    if (cudaMemcpyAsync(out_embd_f32, mm->d_mm_out_f, out_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        return -11;
    }
    if (cudaStreamSynchronize(st) != cudaSuccess) return -12;

    if (out_nx) *out_nx = W_m;
    if (out_ny) *out_ny = H_m;
    return N_vis;
}
