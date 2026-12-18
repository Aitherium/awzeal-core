/*
 * awzeal_qwen4_gguf.cu — Pure-CUDA End-to-End Qwen4-35B-A3B (qwen4exp) GGUF Engine
 *
 * Zero PyTorch, zero llama.cpp runtime dependencies. Supports official GGUF v3
 * weights (Q4_K, Q6_K, Q5_0, BF16, F32) AND native awzeal PTQ1_0 (type 143) /
 * Q8_0 (type 8) ternary/quantized MoE experts, with automatic VRAM sizing:
 *   - Full GPU-resident mode (40/40 MoE layers on GPU + CUDA Graph decode)
 *   - Hybrid GPU + Pinned-Host MoE mode (K layers on GPU, remaining layers
 *     stream ONLY the 8 active experts per token — runs full 36 GB Q4_K_M
 *     checkpoint cleanly alongside active fleet services in ~8-11 GB VRAM)
 *   - Host-mmap Layer-1 PLE n-gram table (14.08 GB Q5_0, 0 B VRAM, <15 us/tok)
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#include "awzeal_prefill_stream.cuh"

#define GGML_F32     0
#define GGML_Q5_0    6
#define GGML_Q8_0    8
#define GGML_Q4_K    12
#define GGML_Q6_K    14
#define GGML_BF16    30
#define GGML_PTQ1_0  143

#define Q4_N_LAYERS    40
#define Q4_E           2048
#define Q4_HC          4
#define Q4_HC_DIM      8192
#define Q4_HC_LR       256
#define Q4_N_EXP       256
#define Q4_TOPK        8
#define Q4_MOE_INTER   512
#define Q4_SH_INTER    512
#define Q4_GDN_HK      16
#define Q4_GDN_HV      32
#define Q4_GDN_S       128
#define Q4_GDN_KD      2048
#define Q4_GDN_VD      4096
#define Q4_GDN_CH      8192
#define Q4_GDN_CK      4
#define Q4_QSA_HQ      16
#define Q4_QSA_HKV     2
#define Q4_QSA_HD      256
#define Q4_QSA_ROT     64
#define Q4_QSA_IDX_H   4
#define Q4_QSA_IDX_D   128
#define Q4_QSA_KPOOL   4
#define Q4_QSA_TOPK    2048
#define Q4_PLE_LAYER   1
#define Q4_PLE_HEADS   16
#define Q4_PLE_HDIM    128
#define Q4_PLE_CK      4
#define Q4_PLE_DIL     3
#define Q4_PLE_HIST    9   /* (4-1)*3 */
#define Q4_VOCAB       248320
#define Q4_FLASH_SPLITS 16

/* =========================== Block Structs =========================== */

#pragma pack(push, 1)
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};

struct block_q5_0 {
    uint16_t d;
    uint8_t  qh[4];
    uint8_t  qs[16];
};

struct block_ptq1_0 {
    uint8_t  qs[26];
    uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(block_q4_K) == 144, "block_q4_K must be 144 B");
static_assert(sizeof(block_q6_K) == 210, "block_q6_K must be 210 B");
static_assert(sizeof(block_q5_0) == 22,  "block_q5_0 must be 22 B");
static_assert(sizeof(block_ptq1_0) == 28,"block_ptq1_0 must be 28 B");

static __device__ __forceinline__ float d_fp16(uint16_t h) {
    __half hh = *reinterpret_cast<const __half *>(&h);
    return __half2float(hh);
}

static __device__ __forceinline__ float d_bf16(uint16_t b) {
    uint32_t u = ((uint32_t)b) << 16;
    return __uint_as_float(u);
}

static __device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}

static __device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ void get_scale_min_k4(int j, const uint8_t *q, uint8_t &d, uint8_t &m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

/* =========================== Row Dot Helpers =========================== */
/* All helpers execute per-warp (32 lanes), returning lane-0 full sum. */

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float dot_row_q4_K_warp(
    const block_q4_K * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    const int nb = K >> 8; /* K / 256 */
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const block_q4_K *blk = row + b;
        const float d   = d_fp16(blk->d);
        const float min = d_fp16(blk->dmin);
        const float *xb = x + (b << 8);
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2 + 0, blk->scales, sc1, m1);
            get_scale_min_k4(g * 2 + 1, blk->scales, sc2, m2);
            const float d1 = d * (float)sc1, mm1 = min * (float)m1;
            const float d2 = d * (float)sc2, mm2 = min * (float)m2;
            const uint8_t qv = blk->qs[g * 32 + lane];
            const float w1 = d1 * (float)(qv & 0x0F) - mm1;
            const float w2 = d2 * (float)(qv >> 4)   - mm2;
            acc = fmaf(w1, xb[g * 64 + lane],      acc);
            acc = fmaf(w2, xb[g * 64 + 32 + lane], acc);
        }
    }
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_row_q6_K_warp(
    const block_q6_K * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    const int nb = K >> 8; /* K / 256 */
    float acc = 0.0f;
    const int is = lane >> 4; /* 0 or 1 */
    for (int b = 0; b < nb; b++) {
        const block_q6_K *blk = row + b;
        const float d = d_fp16(blk->d);
        const float *xb = x + (b << 8);
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = blk->ql + half * 64;
            const uint8_t *qh = blk->qh + half * 32;
            const int8_t  *sc = blk->scales + half * 8;
            const float   *xh = xb + half * 128;
            const uint8_t ql0 = ql[lane];
            const uint8_t ql1 = ql[lane + 32];
            const uint8_t qhv = qh[lane];
            const int q1 = (int)((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
            float s = 0.0f;
            s = fmaf((float)(sc[is + 0] * q1), xh[lane +  0], s);
            s = fmaf((float)(sc[is + 2] * q2), xh[lane + 32], s);
            s = fmaf((float)(sc[is + 4] * q3), xh[lane + 64], s);
            s = fmaf((float)(sc[is + 6] * q4), xh[lane + 96], s);
            acc = fmaf(d, s, acc);
        }
    }
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_row_bf16_warp(
    const uint16_t * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc = fmaf(d_bf16(row[i]), x[i], acc);
    }
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_row_f32_warp(
    const float * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) {
        acc = fmaf(row[i], x[i], acc);
    }
    return warp_sum(acc);
}

/* Native PTQ1_0 (type 143): 128 trits per 28-byte block, bit-exact with bonsai.c / awzeal_quant.py:
 *   bytes  0..15 (lane  0..15): 5 trits/byte, e = j + 16*n (elems   0..79)
 *   bytes 16..23 (lane 16..23): 5 trits/byte, e = 80 + j + 8*n (elems 80..119)
 *   bytes 24..25 (lane 24..25): 4 trits/byte, e = 120 + j + 2*n (elems 120..127)
 *   bytes 26..27              : f16 scale LAST
 *   trit(byte, n) = ((((byte * 3^n) & 0xFF) * 3) >> 8) - 1
 */
static __device__ __forceinline__ int ptq1_trit(uint32_t b, uint32_t m) {
    return (int)((((b * m) & 0xFFu) * 3u) >> 8) - 1;
}

static __device__ __forceinline__ float dot_row_ptq1_warp(
    const block_ptq1_0 * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    const int nb = K >> 7; /* K / 128 */
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const block_ptq1_0 *blk = row + b;
        const float d = d_fp16(blk->d);
        const float *xb = x + (b << 7);
        float s = 0.0f;
        if (lane < 16) {
            const uint32_t bv = blk->qs[lane];
            s = fmaf((float)ptq1_trit(bv,  1u), xb[lane +  0], s);
            s = fmaf((float)ptq1_trit(bv,  3u), xb[lane + 16], s);
            s = fmaf((float)ptq1_trit(bv,  9u), xb[lane + 32], s);
            s = fmaf((float)ptq1_trit(bv, 27u), xb[lane + 48], s);
            s = fmaf((float)ptq1_trit(bv, 81u), xb[lane + 64], s);
        } else if (lane < 24) {
            const uint32_t bv = blk->qs[lane];
            const int j = lane - 16;
            s = fmaf((float)ptq1_trit(bv,  1u), xb[80 + j +  0], s);
            s = fmaf((float)ptq1_trit(bv,  3u), xb[80 + j +  8], s);
            s = fmaf((float)ptq1_trit(bv,  9u), xb[80 + j + 16], s);
            s = fmaf((float)ptq1_trit(bv, 27u), xb[80 + j + 24], s);
            s = fmaf((float)ptq1_trit(bv, 81u), xb[80 + j + 32], s);
        } else if (lane < 26) {
            const uint32_t bv = blk->qs[lane];
            const int j = lane - 24;
            s = fmaf((float)ptq1_trit(bv,  1u), xb[120 + j + 0], s);
            s = fmaf((float)ptq1_trit(bv,  3u), xb[120 + j + 2], s);
            s = fmaf((float)ptq1_trit(bv,  9u), xb[120 + j + 4], s);
            s = fmaf((float)ptq1_trit(bv, 27u), xb[120 + j + 6], s);
        }
        acc = fmaf(d, s, acc);
    }
    return warp_sum(acc);
}

/* Normalized Sylvester Walsh-Hadamard Transform (block=512, 1/sqrt(512), H^T=H, H^2=I).
 * Grid = (n_blocks), Block = (256 threads -> 2 floats/thread in shared memory). */
__global__ void k_fwht_512(const float * __restrict__ in, float * __restrict__ out, int n_blocks) {
    __shared__ float sm[512];
    const int bid = blockIdx.x;
    if (bid >= n_blocks) return;
    const int tid = threadIdx.x;
    const int base = bid << 9;
    const float inv_s = 0.044194173824159216f; /* 1.0f / sqrtf(512.0f) */
    sm[tid]       = in[base + tid]       * inv_s;
    sm[tid + 256] = in[base + tid + 256] * inv_s;
    __syncthreads();
    #pragma unroll
    for (int stage = 0; stage < 9; stage++) {
        const int h   = 1 << stage;
        const int grp = tid >> stage;
        const int off = tid & (h - 1);
        const int i0  = (grp << (stage + 1)) + off;
        const int i1  = i0 + h;
        const float u = sm[i0];
        const float v = sm[i1];
        sm[i0] = u + v;
        sm[i1] = u - v;
        __syncthreads();
    }
    out[base + tid]       = sm[tid];
    out[base + tid + 256] = sm[tid + 256];
}

/* =========================== Generic GEMV Kernels =========================== */

#define WARPS_PER_BLK 8

__global__ void k_gemv_q4k(const block_q4_K * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int M, int K) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    float v = dot_row_q4_K_warp(W + (size_t)r * (K >> 8), x, K, lane);
    if (lane == 0) y[r] = v;
}

__global__ void k_gemv_q6k(const block_q6_K * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int M, int K) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    float v = dot_row_q6_K_warp(W + (size_t)r * (K >> 8), x, K, lane);
    if (lane == 0) y[r] = v;
}

__global__ void k_gemv_bf16(const uint16_t * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int M, int K, float scale) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    float v = dot_row_bf16_warp(W + (size_t)r * K, x, K, lane);
    if (lane == 0) y[r] = v * scale;
}

__global__ void k_gemv_f32(const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int M, int K) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    float v = dot_row_f32_warp(W + (size_t)r * K, x, K, lane);
    if (lane == 0) y[r] = v;
}

__global__ void k_gemv_ptq1(const block_ptq1_0 * __restrict__ W, const float * __restrict__ x, float * __restrict__ y, int M, int K) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    float v = dot_row_ptq1_warp(W + (size_t)r * (K >> 7), x, K, lane);
    if (lane == 0) y[r] = v;
}

static void launch_gemv(const void *W, int wtype, const float *x, float *y, int M, int K, float scale, cudaStream_t st) {
    int blocks = (M + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    if (wtype == GGML_Q4_K)        k_gemv_q4k<<<blocks, WARPS_PER_BLK * 32, 0, st>>>((const block_q4_K *)W, x, y, M, K);
    else if (wtype == GGML_Q6_K)   k_gemv_q6k<<<blocks, WARPS_PER_BLK * 32, 0, st>>>((const block_q6_K *)W, x, y, M, K);
    else if (wtype == GGML_BF16)   k_gemv_bf16<<<blocks, WARPS_PER_BLK * 32, 0, st>>>((const uint16_t *)W, x, y, M, K, scale);
    else if (wtype == GGML_F32)    k_gemv_f32<<<blocks, WARPS_PER_BLK * 32, 0, st>>>((const float *)W, x, y, M, K);
    else if (wtype == GGML_PTQ1_0) k_gemv_ptq1<<<blocks, WARPS_PER_BLK * 32, 0, st>>>((const block_ptq1_0 *)W, x, y, M, K);
}

/* =========================== Token Embedding =========================== */

__global__ void k_embed_q4k_to_hc(
    const block_q4_K * __restrict__ tok_embd,
    const int32_t * __restrict__ d_tok,
    float * __restrict__ res_hc,
    int E, int HC
) {
    int tid = threadIdx.x;
    int b = blockIdx.x; /* 0 .. E/256 - 1 (8 blocks) */
    int tok = *d_tok;
    const block_q4_K *blk = tok_embd + (size_t)tok * (E >> 8) + b;
    const float d   = d_fp16(blk->d);
    const float min = d_fp16(blk->dmin);
    /* tid = 0..255 */
    int g = tid >> 6;         /* 0..3 */
    int in_g = tid & 63;      /* 0..63 */
    int sub = (in_g < 32) ? 0 : 1;
    int l = in_g & 31;
    uint8_t sc, m;
    get_scale_min_k4(g * 2 + sub, blk->scales, sc, m);
    uint8_t qv = blk->qs[g * 32 + l];
    int q = (sub == 0) ? (qv & 0x0F) : (qv >> 4);
    float val = (d * (float)sc) * (float)q - (min * (float)m);
    int idx = (b << 8) + tid;
    for (int s = 0; s < HC; s++) {
        res_hc[s * E + idx] = val;
    }
}

/* =========================== Hyper-Connections =========================== */

/* Grouped RMSNorm over [E, HC]: 4 blocks, 256 threads/block */
__global__ void k_grouped_rmsnorm(
    const float * __restrict__ x,
    const float * __restrict__ w,
    float * __restrict__ out,
    int E, float eps
) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    const float *xs = x + s * E;
    const float *ws = w + s * E;
    float *os = out + s * E;
    double sq = 0.0;
    for (int i = tid; i < E; i += blockDim.x) {
        double v = (double)xs[i];
        sq += v * v;
    }
    __shared__ double smem[8];
    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < (blockDim.x >> 5); k++) tot += smem[k];
        smem[0] = 1.0 / sqrt(tot / (double)E + (double)eps);
    }
    __syncthreads();
    float sc = (float)smem[0];
    for (int i = tid; i < E; i += blockDim.x) {
        os[i] = xs[i] * sc * ws[i];
    }
}

__global__ void k_silu_inplace(float * __restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = d_silu(x[i]);
}

/* cur[j] = (1/HC) * sum_{s=0..HC-1} xn[s*E + j] * sigmoid(gate[s*E + j]) */
__global__ void k_hc_pre_mix(
    const float * __restrict__ xn,
    const float * __restrict__ gate,
    float * __restrict__ cur,
    int E, int HC
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= E) return;
    float acc = 0.0f;
    for (int s = 0; s < HC; s++) {
        int idx = s * E + j;
        acc += xn[idx] * d_sigmoid(gate[idx]);
    }
    cur[j] = acc * (1.0f / (float)HC);
}

/* res_hc[s*E + j] += block_out[j] * (2.0f * sigmoid(inject[s])) */
__global__ void k_hc_combine(
    float * __restrict__ res_hc,
    const float * __restrict__ block_out,
    const float * __restrict__ inject,
    int E, int HC
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= E) return;
    float b = block_out[j];
    for (int s = 0; s < HC; s++) {
        float w = 2.0f * d_sigmoid(inject[s]);
        res_hc[s * E + j] += b * w;
    }
}

/* =========================== PLE Layer-1 Kernel =========================== */

/* Exact build_ple gate + gated_value: 4 blocks (streams), 256 threads/block */
__global__ void k_ple_gate_value(
    const float * __restrict__ key_n,   /* [4, 2048] */
    const float * __restrict__ qry_n,   /* [4, 2048] */
    const float * __restrict__ val,     /* [2048] */
    float * __restrict__ gated,         /* [4, 2048] */
    int E
) {
    int s = blockIdx.x;
    int tid = threadIdx.x;
    const float *ks = key_n + s * E;
    const float *qs = qry_n + s * E;
    double dot = 0.0;
    for (int i = tid; i < E; i += blockDim.x) {
        dot += (double)ks[i] * (double)qs[i];
    }
    __shared__ double smem[8];
    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
    if (lane == 0) smem[wid] = dot;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        for (int k = 0; k < (blockDim.x >> 5); k++) tot += smem[k];
        float sv = (float)(tot / sqrt((double)E));
        float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
        float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
        smem[0] = (double)d_sigmoid(sgn * mag);
    }
    __syncthreads();
    float g = (float)smem[0];
    float *gs = gated + s * E;
    for (int i = tid; i < E; i += blockDim.x) {
        gs[i] = val[i] * g;
    }
}

/* Dilated causal depthwise conv1d (kern=4, dil=3, hist=9) + SiLU + res_hc += gated + conv_out */
/* ple_hist: [9, 8192] (ring or shifted; hist[0]=t-9, hist[3]=t-6, hist[6]=t-3) */
__global__ void k_ple_dilated_conv_add(
    float * __restrict__ ple_hist,      /* [9 * 8192]: row h is t-(9-h) */
    const float * __restrict__ norm_g,  /* [8192] */
    const uint16_t * __restrict__ w_bf16, /* [8192, 4] BF16 */
    const float * __restrict__ gated,   /* [8192] */
    float * __restrict__ res_hc,        /* [8192] */
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    /* Load taps: k=0 -> t-9 (hist[0]), k=1 -> t-6 (hist[3]), k=2 -> t-3 (hist[6]), k=3 -> current */
    float x0 = ple_hist[0 * C + c];
    float x1 = ple_hist[3 * C + c];
    float x2 = ple_hist[6 * C + c];
    float x3 = norm_g[c];
    const uint16_t *wc = w_bf16 + c * 4;
    float y = d_bf16(wc[0]) * x0 + d_bf16(wc[1]) * x1 + d_bf16(wc[2]) * x2 + d_bf16(wc[3]) * x3;
    float conv_out = d_silu(y);
    /* Shift history left by 1 */
    #pragma unroll
    for (int h = 0; h < 8; h++) {
        ple_hist[h * C + c] = ple_hist[(h + 1) * C + c];
    }
    ple_hist[8 * C + c] = x3;
    res_hc[c] += gated[c] + conv_out;
}

/* =========================== Gated DeltaNet =========================== */

__global__ void k_gdn_conv1d_silu(
    float * __restrict__ conv_state,   /* [3 * 8192] */
    const float * __restrict__ qkv,    /* [8192] */
    const float * __restrict__ w_conv, /* [8192 * 4] */
    float * __restrict__ out,          /* [8192] */
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];
    float x3 = qkv[c];
    const float *wc = w_conv + c * 4;
    float v = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * x3;
    conv_state[0 * C + c] = s1;
    conv_state[1 * C + c] = s2;
    conv_state[2 * C + c] = x3;
    out[c] = d_silu(v);
}

__global__ void k_gdn_l2norm_heads(float * __restrict__ buf, int S, float eps) {
    int h = blockIdx.x; /* 0 .. 2*16 - 1 */
    int tid = threadIdx.x;
    float *x = buf + h * S;
    double sq = 0.0;
    for (int i = tid; i < S; i += blockDim.x) {
        double v = (double)x[i];
        sq += v * v;
    }
    __shared__ double smem[4];
    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = smem[0] + smem[1] + smem[2] + smem[3];
        float nr = sqrtf((float)tot);
        smem[0] = (double)(1.0f / (nr > eps ? nr : eps));
    }
    __syncthreads();
    float sc = (float)smem[0];
    for (int i = tid; i < S; i += blockDim.x) x[i] *= sc;
}

/* Single-pass register-resident Qwen4 Gated DeltaNet (32 V-heads, 16 K-heads, S=128)
 * NOTE: Qwen4 uses SIGMOID output gate on z (NOT SiLU!).
 * Grid = (32), Block = (128): thread j owns row j of state S[j][0..127] (128 floats, float4 loads). */
__global__ void k_qwen4_deltanet_step(
    float * __restrict__ state_all,    /* [32, 128, 128] */
    const float * __restrict__ conv_o, /* [8192]: q[2048] | k[2048] | v[4096] */
    const float * __restrict__ ba,     /* [64]: beta[0..31] | alpha[32..63] */
    const float * __restrict__ dt,     /* [32] */
    const float * __restrict__ ssm_a,  /* [32] */
    const float * __restrict__ norm_w, /* [128] */
    const float * __restrict__ z_buf,  /* [4096] */
    float * __restrict__ o_buf,        /* [4096] */
    float eps
) {
    const int h = blockIdx.x;
    const int j = threadIdx.x; /* 0..127 */
    const int hk = h & 15;     /* h % 16, verified from ggml gated_delta_net.cu:71 */
    const float *q = conv_o + hk * 128;
    const float *k = conv_o + 2048 + hk * 128;
    const float *v = conv_o + 4096 + h * 128;

    __shared__ float s_q[128], s_k[128], s_o[128];
    s_q[j] = q[j];
    s_k[j] = k[j];
    __syncthreads();

    const float beta = d_sigmoid(ba[h]);
    const float g = d_softplus(ba[32 + h] + dt[h]) * ssm_a[h];
    const float eg = expf(g);
    const float oscale = rsqrtf(128.0f);

    float4 *row4 = (float4 *)(state_all + ((size_t)h * 128 + j) * 128);
    float4 s_reg[32];
    float a = 0.0f;
    #pragma unroll
    for (int i4 = 0; i4 < 32; i4++) {
        float4 r = row4[i4];
        r.x *= eg; r.y *= eg; r.z *= eg; r.w *= eg;
        s_reg[i4] = r;
        int base = i4 << 2;
        a = fmaf(r.x, s_k[base + 0], a);
        a = fmaf(r.y, s_k[base + 1], a);
        a = fmaf(r.z, s_k[base + 2], a);
        a = fmaf(r.w, s_k[base + 3], a);
    }
    const float delta = (v[j] - a) * beta;
    float b = 0.0f;
    #pragma unroll
    for (int i4 = 0; i4 < 32; i4++) {
        float4 r = s_reg[i4];
        int base = i4 << 2;
        r.x = fmaf(s_k[base + 0], delta, r.x);
        r.y = fmaf(s_k[base + 1], delta, r.y);
        r.z = fmaf(s_k[base + 2], delta, r.z);
        r.w = fmaf(s_k[base + 3], delta, r.w);
        row4[i4] = r;
        b = fmaf(r.x, s_q[base + 0], b);
        b = fmaf(r.y, s_q[base + 1], b);
        b = fmaf(r.z, s_q[base + 2], b);
        b = fmaf(r.w, s_q[base + 3], b);
    }
    float oh = b * oscale;
    s_o[j] = oh;
    __syncthreads();

    double sq = (double)oh * (double)oh;
    __shared__ double s_rms[4];
    int lane = j & 31, wid = j >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (j == 0) {
        double tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = 1.0 / sqrt(tot / 128.0 + (double)eps);
    }
    __syncthreads();
    float sc = (float)s_rms[0];
    /* Qwen4 exact difference: SIGMOID output gate! */
    o_buf[h * 128 + j] = (oh * sc) * norm_w[j] * d_sigmoid(z_buf[h * 128 + j]);
}

/* =========================== QSA Full Attention =========================== */

/* QK-Norm + NeoX IMRoPE (64 dims) + FP16 KV Cache Store.
 * Grid = (16 + 2 = 18), Block = (256) */
__global__ void k_qsa_qk_norm_rope_kv(
    float * __restrict__ q_full,       /* [16 * 512]: interleaved [q(256), gate(256)] */
    float * __restrict__ k_cur,        /* [2 * 256] */
    const float * __restrict__ v_cur,  /* [2 * 256] */
    const float * __restrict__ q_norm, /* [256] */
    const float * __restrict__ k_norm, /* [256] */
    __half * __restrict__ k_cache,     /* [max_ctx, 2, 256] */
    __half * __restrict__ v_cache,     /* [max_ctx, 2, 256] */
    const int32_t * __restrict__ d_pos,
    float eps, float rope_base
) {
    const int pos = *d_pos;
    const int bid = blockIdx.x;
    const int i = threadIdx.x;
    const int is_k = (bid >= Q4_QSA_HQ);
    const int h = is_k ? (bid - Q4_QSA_HQ) : bid;
    float *vec = is_k ? (k_cur + h * Q4_QSA_HD) : (q_full + h * (2 * Q4_QSA_HD));
    const float *nw = is_k ? k_norm : q_norm;

    __shared__ float s_v[256];
    float val = vec[i];
    double sq = (double)val * (double)val;
    __shared__ double s_rms[8];
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0) {
        double tot = 0.0;
        for (int k = 0; k < 8; k++) tot += s_rms[k];
        s_rms[0] = 1.0 / sqrt(tot / 256.0 + (double)eps);
    }
    __syncthreads();
    s_v[i] = val * (float)s_rms[0] * nw[i];
    __syncthreads();

    /* NeoX partial RoPE on first 64 dims: pairs (i, i + 32) */
    const int half_r = Q4_QSA_ROT >> 1; /* 32 */
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)Q4_QSA_ROT);
        float sn = sinf((float)theta), cs = cosf((float)theta);
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i] = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    vec[i] = s_v[i];
    if (is_k) {
        size_t off = ((size_t)pos * Q4_QSA_HKV + h) * Q4_QSA_HD + i;
        k_cache[off] = __float2half(s_v[i]);
        v_cache[off] = __float2half(v_cur[h * Q4_QSA_HD + i]);
    }
}

/* Split-K zero-inner-syncthreads GQA FlashDecoding over FP16 KV cache.
 * Grid = (16 heads, 16 splits), Block = (256 = 8 warps).
 * Exact causal attention for pos < 2048 (matches QSA 100% since top_k = 2048). */
__global__ void k_qsa_flash_split(
    const float * __restrict__ q_full,  /* [16 * 512] */
    const __half * __restrict__ k_cache,/* [max_ctx, 2, 256] */
    const __half * __restrict__ v_cache,/* [max_ctx, 2, 256] */
    float * __restrict__ part_m,        /* [16, 16] */
    float * __restrict__ part_l,        /* [16, 16] */
    float * __restrict__ part_o,        /* [16, 16, 256] */
    const int32_t * __restrict__ d_pos
) {
    const int h = blockIdx.x;
    const int sp = blockIdx.y;
    const int hkv = h / (Q4_QSA_HQ / Q4_QSA_HKV); /* 16 / 2 = 8 Q per KV */
    const int n_kv = *d_pos + 1;
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5; /* 8 warps */

    const int chunk = (n_kv + Q4_FLASH_SPLITS - 1) / Q4_FLASH_SPLITS;
    const int t0 = sp * chunk;
    const int t1 = min(t0 + chunk, n_kv);

    if (t0 >= t1) {
        if (tid == 0) {
            part_m[h * Q4_FLASH_SPLITS + sp] = -INFINITY;
            part_l[h * Q4_FLASH_SPLITS + sp] = 0.0f;
        }
        part_o[(h * Q4_FLASH_SPLITS + sp) * Q4_QSA_HD + tid] = 0.0f;
        return;
    }

    const float *qh = q_full + h * (2 * Q4_QSA_HD);
    const float scale = rsqrtf((float)Q4_QSA_HD);
    float q_reg[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) q_reg[k] = qh[lane + k * 32] * scale;

    float m_w = -INFINITY, l_w = 0.0f;
    float o_w[8] = {0,0,0,0,0,0,0,0};

    for (int t = t0 + wid; t < t1; t += 8) {
        const __half *kt = k_cache + ((size_t)t * Q4_QSA_HKV + hkv) * Q4_QSA_HD;
        const __half *vt = v_cache + ((size_t)t * Q4_QSA_HKV + hkv) * Q4_QSA_HD;
        float score = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            score = fmaf(q_reg[k], __half2float(kt[lane + k * 32]), score);
        }
        score = warp_sum(score);
        float m_new = fmaxf(m_w, score);
        float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
        float p = expf(score - m_new);
        l_w = l_w * alpha + p;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            o_w[k] = o_w[k] * alpha + p * __half2float(vt[lane + k * 32]);
        }
        m_w = m_new;
    }

    /* Reduce 8 warps in shared memory ONCE at the end (zero inner barriers!) */
    __shared__ float s_m[8], s_l[8], s_o[8][256];
    if (lane == 0) { s_m[wid] = m_w; s_l[wid] = l_w; }
    #pragma unroll
    for (int k = 0; k < 8; k++) s_o[wid][lane + k * 32] = o_w[k];
    __syncthreads();

    float mg = -INFINITY;
    for (int w = 0; w < 8; w++) mg = fmaxf(mg, s_m[w]);
    float lg = 0.0f, og = 0.0f;
    if (mg > -INFINITY) {
        for (int w = 0; w < 8; w++) {
            if (s_m[w] > -INFINITY) {
                float e = expf(s_m[w] - mg);
                lg += s_l[w] * e;
                og += s_o[w][tid] * e;
            }
        }
    }
    if (tid == 0) {
        part_m[h * Q4_FLASH_SPLITS + sp] = mg;
        part_l[h * Q4_FLASH_SPLITS + sp] = lg;
    }
    part_o[(h * Q4_FLASH_SPLITS + sp) * Q4_QSA_HD + tid] = og;
}

/* Merge 16 splits + apply sigmoid(gate) from q_full[h*512 + 256..511].
 * Grid = (16 heads), Block = (256) */
__global__ void k_qsa_flash_merge_gate(
    const float * __restrict__ part_m,
    const float * __restrict__ part_l,
    const float * __restrict__ part_o,
    const float * __restrict__ q_full,
    float * __restrict__ attn_out /* [16 * 256 = 4096] */
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    float mg = -INFINITY;
    for (int sp = 0; sp < Q4_FLASH_SPLITS; sp++) {
        mg = fmaxf(mg, part_m[h * Q4_FLASH_SPLITS + sp]);
    }
    float lg = 0.0f, og = 0.0f;
    if (mg > -INFINITY) {
        for (int sp = 0; sp < Q4_FLASH_SPLITS; sp++) {
            float m = part_m[h * Q4_FLASH_SPLITS + sp];
            if (m > -INFINITY) {
                float e = expf(m - mg);
                lg += part_l[h * Q4_FLASH_SPLITS + sp] * e;
                og += part_o[(h * Q4_FLASH_SPLITS + sp) * Q4_QSA_HD + tid] * e;
            }
        }
    }
    float v = (lg > 0.0f) ? (og / lg) : 0.0f;
    float g = d_sigmoid(q_full[h * (2 * Q4_QSA_HD) + Q4_QSA_HD + tid]);
    attn_out[h * Q4_QSA_HD + tid] = v * g;
}

/* =========================== Sparse MoE + Shared Expert =========================== */

/* 64-block parallel F32 router (4 experts/block -> 256 logits) + 1-block softmax top-8 select */
__global__ void k_moe_router_logits(
    const float * __restrict__ W,   /* [256, 2048] F32 */
    const float * __restrict__ x,   /* [2048] */
    float * __restrict__ logits     /* [256] */
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int e = blockIdx.x * 4 + wid;
    if (e >= Q4_N_EXP) return;
    float v = dot_row_f32_warp(W + (size_t)e * Q4_E, x, Q4_E, lane);
    if (lane == 0) logits[e] = v;
}

__global__ void k_moe_router_select(
    const float * __restrict__ logits,
    int32_t * __restrict__ topk_ids,
    float * __restrict__ topk_w
) {
    __shared__ float s_p[Q4_N_EXP];
    int tid = threadIdx.x; /* 256 threads */
    float val = logits[tid];
    /* Softmax over 256 */
    __shared__ float s_red[8];
    int lane = tid & 31, wid = tid >> 5;
    float mx = val;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = s_red[0];
        for (int k = 1; k < 8; k++) g = fmaxf(g, s_red[k]);
        s_red[0] = g;
    }
    __syncthreads();
    float ex = expf(val - s_red[0]);
    float sm = ex;
    for (int off = 16; off > 0; off >>= 1) sm += __shfl_xor_sync(0xFFFFFFFFu, sm, off);
    if (lane == 0) s_red[wid] = sm;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        for (int k = 0; k < 8; k++) g += s_red[k];
        s_red[0] = 1.0f / g;
    }
    __syncthreads();
    s_p[tid] = ex * s_red[0];
    __syncthreads();

    if (tid == 0) {
        int ids[Q4_TOPK];
        float ws[Q4_TOPK];
        float wsum = 0.0f;
        for (int k = 0; k < Q4_TOPK; k++) {
            int best = -1;
            float bestv = -1.0f;
            for (int e = 0; e < Q4_N_EXP; e++) {
                if (s_p[e] > bestv) { bestv = s_p[e]; best = e; }
            }
            ids[k] = best;
            ws[k] = bestv;
            wsum += bestv;
            s_p[best] = -2.0f;
        }
        float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < Q4_TOPK; k++) {
            topk_ids[k] = ids[k];
            topk_w[k] = ws[k] * inv;
        }
    }
}

/* Fused top-8 Gate+Up+SwiGLU for Q4_K experts (resident or staged!).
 * If staged=1, expert k is at slot k (0..7) in W_gate/W_up; if staged=0, at slot topk_ids[k].
 * Grid = (8 * (512 / 8) = 512), Block = (256 = 8 warps). */
__global__ void k_moe_gate_up_swiglu_q4k(
    const block_q4_K * __restrict__ W_gate,
    const block_q4_K * __restrict__ W_up,
    const float * __restrict__ x,
    const int32_t * __restrict__ topk_ids,
    float * __restrict__ act_out, /* [8, 512] */
    int staged
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int global_row = blockIdx.x * WARPS_PER_BLK + wid; /* 0 .. 4095 */
    int k = global_row / Q4_MOE_INTER;
    int r = global_row - k * Q4_MOE_INTER;
    if (k >= Q4_TOPK) return;
    int e_slot = staged ? k : topk_ids[k];
    size_t row_idx = (size_t)e_slot * Q4_MOE_INTER + r;
    const size_t blk_stride = Q4_E >> 8; /* 8 blocks/row */
    float g = dot_row_q4_K_warp(W_gate + row_idx * blk_stride, x, Q4_E, lane);
    float u = dot_row_q4_K_warp(W_up   + row_idx * blk_stride, x, Q4_E, lane);
    if (lane == 0) act_out[k * Q4_MOE_INTER + r] = d_silu(g) * u;
}

/* Fused top-8 Gate+Up+SwiGLU for PTQ1_0 (type 143) Hadamard-rotated experts (resident or staged!).
 * Expects x_rot = FWHT_512(x) [2048]. Grid = (512), Block = (256 = 8 warps). */
__global__ void k_moe_gate_up_swiglu_ptq1(
    const block_ptq1_0 * __restrict__ W_gate,
    const block_ptq1_0 * __restrict__ W_up,
    const float * __restrict__ x_rot,
    const int32_t * __restrict__ topk_ids,
    float * __restrict__ act_out, /* [8, 512] */
    int staged
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int global_row = blockIdx.x * WARPS_PER_BLK + wid; /* 0 .. 4095 */
    int k = global_row / Q4_MOE_INTER;
    int r = global_row - k * Q4_MOE_INTER;
    if (k >= Q4_TOPK) return;
    int e_slot = staged ? k : topk_ids[k];
    size_t row_idx = (size_t)e_slot * Q4_MOE_INTER + r;
    const size_t blk_stride = Q4_E >> 7; /* 2048 / 128 = 16 blocks/row */
    float g = dot_row_ptq1_warp(W_gate + row_idx * blk_stride, x_rot, Q4_E, lane);
    float u = dot_row_ptq1_warp(W_up   + row_idx * blk_stride, x_rot, Q4_E, lane);
    if (lane == 0) act_out[k * Q4_MOE_INTER + r] = d_silu(g) * u;
}

/* Fused top-8 Down + weighted accumulation for PTQ1_0 / Q4_K / Q6_K experts + Q4_K / Q6_K shared expert!
 * When exps_t == GGML_PTQ1_0, expects act = FWHT_512(moe_act) [8, 512].
 * Grid = (2048 / 8 = 256), Block = (256 = 8 warps). */
__global__ void k_moe_down_accum_mixed(
    const void * __restrict__ W_down_exps, int exps_t,
    const float * __restrict__ act,     /* [8, 512] (FWHT-rotated if PTQ1_0) */
    const int32_t * __restrict__ topk_ids,
    const float * __restrict__ topk_w,
    const void * __restrict__ W_down_sh, int sh_t,
    const float * __restrict__ sh_act,  /* [512] */
    const float * __restrict__ sh_gate_w, /* [2048] F32 */
    const float * __restrict__ x_in,    /* [2048] unrotated */
    float * __restrict__ out,           /* [2048] */
    int staged
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= Q4_E) return;
    const size_t blk_stride = Q4_MOE_INTER >> 8; /* 2 blocks/row for Q4_K/Q6_K */
    float acc = 0.0f;
    if (exps_t == GGML_PTQ1_0) {
        const block_ptq1_0 *Wp = (const block_ptq1_0 *)W_down_exps;
        const size_t ptq_stride = Q4_MOE_INTER >> 7; /* 512 / 128 = 4 blocks/row */
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; k++) {
            int e_slot = staged ? k : topk_ids[k];
            size_t row_idx = (size_t)e_slot * Q4_E + r;
            float v = dot_row_ptq1_warp(Wp + row_idx * ptq_stride, act + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
            acc += topk_w[k] * v;
        }
    } else if (exps_t == GGML_Q6_K) {
        const block_q6_K *W6 = (const block_q6_K *)W_down_exps;
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; k++) {
            int e_slot = staged ? k : topk_ids[k];
            size_t row_idx = (size_t)e_slot * Q4_E + r;
            float v = dot_row_q6_K_warp(W6 + row_idx * blk_stride, act + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
            acc += topk_w[k] * v;
        }
    } else {
        const block_q4_K *W4 = (const block_q4_K *)W_down_exps;
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; k++) {
            int e_slot = staged ? k : topk_ids[k];
            size_t row_idx = (size_t)e_slot * Q4_E + r;
            float v = dot_row_q4_K_warp(W4 + row_idx * blk_stride, act + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
            acc += topk_w[k] * v;
        }
    }
    /* Shared expert down + sigmoid(dot(sh_gate_w, x_in)) */
    float sh_v = (sh_t == GGML_Q6_K)
        ? dot_row_q6_K_warp((const block_q6_K *)W_down_sh + (size_t)r * blk_stride, sh_act, Q4_SH_INTER, lane)
        : dot_row_q4_K_warp((const block_q4_K *)W_down_sh + (size_t)r * blk_stride, sh_act, Q4_SH_INTER, lane);
    float sg_dot = dot_row_f32_warp(sh_gate_w, x_in, Q4_E, lane);
    if (lane == 0) {
        out[r] = acc + sh_v * d_sigmoid(sg_dot);
    }
}

/* Shared expert gate + up + SwiGLU: Grid = (512 / 8 = 64), Block = (256) */
__global__ void k_shexp_gate_up_swiglu_q4k(
    const block_q4_K * __restrict__ W_gate,
    const block_q4_K * __restrict__ W_up,
    const float * __restrict__ x,
    float * __restrict__ out
) {
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int r = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= Q4_SH_INTER) return;
    const size_t blk_stride = Q4_E >> 8;
    float g = dot_row_q4_K_warp(W_gate + (size_t)r * blk_stride, x, Q4_E, lane);
    float u = dot_row_q4_K_warp(W_up   + (size_t)r * blk_stride, x, Q4_E, lane);
    if (lane == 0) out[r] = d_silu(g) * u;
}

/* =========================== Fast On-GPU Argmax =========================== */

__global__ void k_argmax_stage1(const float * __restrict__ logits, int N, float * __restrict__ b_val, int32_t * __restrict__ b_idx) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int tid = threadIdx.x;
    int stride = blockDim.x * gridDim.x;
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) { b_val[blockIdx.x] = sv[0]; b_idx[blockIdx.x] = si[0]; }
}

__global__ void k_argmax_stage2(const float * __restrict__ b_val, const int32_t * __restrict__ b_idx, int NB, int32_t * __restrict__ out_idx) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int tid = threadIdx.x;
    sv[tid] = (tid < NB) ? b_val[tid] : -INFINITY;
    si[tid] = (tid < NB) ? b_idx[tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) *out_idx = si[0];
}

/* =========================== Layer & Engine State =========================== */

struct Q4Layer {
    int is_recr;
    int is_ple;
    int slot; /* recr index 0..29 OR qsa index 0..9 */
    int exp_on_gpu;

    /* HC */
    float    *hc_attn_norm;
    uint16_t *hc_attn_down_inject;
    uint16_t *hc_attn_up;
    float    *hc_ffn_norm;
    uint16_t *hc_ffn_down_inject;
    uint16_t *hc_ffn_up;

    /* PLE (layer 1 only) */
    void     *ple_key;        int ple_key_t;
    void     *ple_value;      int ple_value_t;
    float    *ple_norm_key;
    float    *ple_norm_query;
    float    *ple_norm_conv;
    uint16_t *ple_conv1d;

    /* Gated DeltaNet */
    void     *attn_qkv_gate;  int attn_qkv_gate_t;
    uint16_t *ssm_beta_alpha;
    float    *ssm_conv1d;
    float    *ssm_dt;
    float    *ssm_a;
    float    *ssm_norm;
    void     *ssm_out;        int ssm_out_t;

    /* QSA Full Attention */
    void     *attn_q;         int attn_q_t;
    void     *attn_k;         int attn_k_t;
    void     *attn_v;         int attn_v_t;
    float    *attn_q_norm;
    float    *attn_k_norm;
    void     *attn_output;    int attn_output_t;

    /* MoE */
    float    *ffn_gate_inp;
    void     *ffn_gate_exps;  int ffn_gate_exps_t; /* GPU ptr if exp_on_gpu==1, else HOST mmap ptr! */
    void     *ffn_up_exps;    int ffn_up_exps_t;
    void     *ffn_down_exps;  int ffn_down_exps_t;
    float    *ffn_gate_inp_shexp;
    void     *ffn_gate_shexp;
    void     *ffn_up_shexp;
    void     *ffn_down_shexp; int ffn_down_shexp_t;
};

struct Q4Engine {
    cudaStream_t stream;
    int max_ctx;
    float eps;
    float rope_base;
    int gpu_exp_layers;

    /* Globals on GPU */
    void     *tok_embd;      int tok_embd_t;
    float    *out_hc_norm;
    uint16_t *out_hc_down;
    uint16_t *out_hc_up;
    void     *output_w;      int output_w_t;

    /* Layers */
    Q4Layer L[Q4_N_LAYERS];

    /* Persistent states on GPU */
    float  *d_gdn_conv; /* [30, 3, 8192] */
    float  *d_gdn_ssm;  /* [30, 32, 128, 128] */
    float  *d_ple_hist; /* [9, 8192] */
    __half *d_qsa_k;    /* [10, max_ctx, 2, 256] */
    __half *d_qsa_v;    /* [10, max_ctx, 2, 256] */

    /* Activation scratch on GPU */
    float   *d_res_hc;     /* [8192] */
    float   *d_xn;         /* [8192] */
    float   *d_lo_inj;     /* [260] */
    float   *d_hc_gate;    /* [8192] */
    float   *d_cur;        /* [2048] */
    float   *d_cur_rot;    /* [2048] FWHT-512 rotated cur for PTQ1_0 MoE gate/up */
    float   *d_qkvz;       /* [12288] */
    float   *d_ba;         /* [64] */
    float   *d_wconv;      /* [8192] */
    float   *d_o;          /* [4096] */
    float   *d_blk_out;    /* [2048] */
    float   *d_q_full;     /* [8192] */
    float   *d_k_cur;      /* [512] */
    float   *d_v_cur;      /* [512] */
    float   *d_part_m;     /* [16 * 16] */
    float   *d_part_l;     /* [16 * 16] */
    float   *d_part_o;     /* [16 * 16 * 256] */
    float   *d_ple_emb;    /* [2048] */
    float   *d_ple_key;    /* [8192] */
    float   *d_ple_val;    /* [2048] */
    float   *d_ple_key_n;  /* [8192] */
    float   *d_ple_qry_n;  /* [8192] */
    float   *d_ple_gated;  /* [8192] */
    float   *d_ple_norm_g; /* [8192] */
    float   *d_router;     /* [256] */
    int32_t *d_topk_ids;   /* [8] */
    float   *d_topk_w;     /* [8] */
    float   *d_moe_act;    /* [8 * 512] */
    float   *d_moe_act_rot;/* [8 * 512] FWHT-512 rotated moe_act for PTQ1_0 MoE down */
    float   *d_sh_act;     /* [512] */
    float   *d_logits;     /* [248320] */
    float   *d_am_val;     /* [256] */
    int32_t *d_am_idx;     /* [256] */
    int32_t *d_tok;        /* [1] */
    int32_t *d_pos;        /* [1] */
    int32_t *d_out_tok;    /* [1] */

    /* Hybrid MoE staging buffers (16.3 MB on GPU + pinned host staging) */
    uint8_t *d_stage_gate; /* 8 * 512 * 1152 = 4,718,592 B */
    uint8_t *d_stage_up;   /* 4,718,592 B */
    uint8_t *d_stage_down; /* 8 * 2048 * 420 = 6,881,280 B */
    uint8_t *h_stage_gate; /* pinned host */
    uint8_t *h_stage_up;
    uint8_t *h_stage_down;
    float   *h_ple_emb;    /* pinned host [2048] */
    int32_t *h_topk_ids;   /* pinned host [8] */

    /* CUDA Graphs (when gpu_exp_layers == 40): decode (logits=1) + prefill (logits=0) */
    int graph_ready;
    cudaGraph_t graph;
    cudaGraphExec_t graph_exec;
    int graph_prefill_ready;
    cudaGraph_t graph_prefill;
    cudaGraphExec_t graph_prefill_exec;

    /* Overlapped double-buffered prefill streaming + Hit-D2D (spilled layers only; 0 B in resident mode) */
    int                       prefill_stream_enabled;
    int                       prefill_src_uva;
    AwzealPrefillDoubleBuffer prefill_db;
    AwzealHitD2DSplit         prefill_hit_split;
    void                     *prefill_cache_banks[3];       /* optional GPU cache [gate, up, down] for Hit-D2D */
    const int32_t            *prefill_slot_maps[Q4_N_LAYERS]; /* optional per-layer [Q4_N_EXP] cache slot maps */
    int32_t                   prefill_stable_slot_floor;
    int32_t                  *d_topk_idx_dst_scratch;       /* [Q4_TOPK] optional Hit-D2D gather scratch */
    int32_t                  *d_topk_idx_src_scratch;       /* [Q4_TOPK] optional Hit-D2D gather scratch */
};

static void *gpu_upload(const void *host_ptr, size_t nbytes) {
    void *dp = nullptr;
    cudaError_t err = cudaMalloc(&dp, nbytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[awzeal-qwen4] cudaMalloc(%zu B) failed: %s\n", nbytes, cudaGetErrorString(err));
        return nullptr;
    }
    cudaMemcpy(dp, host_ptr, nbytes, cudaMemcpyHostToDevice);
    return dp;
}

extern "C" {

void *q4_create(int max_ctx, float eps, float rope_base) {
    Q4Engine *e = (Q4Engine *)calloc(1, sizeof(Q4Engine));
    e->max_ctx = max_ctx;
    e->eps = eps;
    e->rope_base = rope_base;
    cudaStreamCreate(&e->stream);

    int r_slot = 0, q_slot = 0;
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        e->L[il].is_recr = ((il + 1) % 4 != 0) ? 1 : 0;
        e->L[il].is_ple  = (il == Q4_PLE_LAYER) ? 1 : 0;
        e->L[il].slot    = e->L[il].is_recr ? r_slot++ : q_slot++;
    }

    /* States */
    cudaMalloc(&e->d_gdn_conv, (size_t)30 * 3 * Q4_GDN_CH * sizeof(float));
    cudaMalloc(&e->d_gdn_ssm,  (size_t)30 * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S * sizeof(float));
    cudaMalloc(&e->d_ple_hist, (size_t)Q4_PLE_HIST * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_qsa_k,    (size_t)10 * max_ctx * Q4_QSA_HKV * Q4_QSA_HD * sizeof(__half));
    cudaMalloc(&e->d_qsa_v,    (size_t)10 * max_ctx * Q4_QSA_HKV * Q4_QSA_HD * sizeof(__half));

    /* Activations */
    cudaMalloc(&e->d_res_hc,     Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_xn,         Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_lo_inj,     (Q4_HC_LR + Q4_HC) * sizeof(float));
    cudaMalloc(&e->d_hc_gate,    Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_cur,        Q4_E * sizeof(float));
    cudaMalloc(&e->d_cur_rot,    Q4_E * sizeof(float));
    cudaMalloc(&e->d_qkvz,       12288 * sizeof(float));
    cudaMalloc(&e->d_ba,         64 * sizeof(float));
    cudaMalloc(&e->d_wconv,      Q4_GDN_CH * sizeof(float));
    cudaMalloc(&e->d_o,          Q4_GDN_VD * sizeof(float));
    cudaMalloc(&e->d_blk_out,    Q4_E * sizeof(float));
    cudaMalloc(&e->d_q_full,     8192 * sizeof(float));
    cudaMalloc(&e->d_k_cur,      512 * sizeof(float));
    cudaMalloc(&e->d_v_cur,      512 * sizeof(float));
    cudaMalloc(&e->d_part_m,     Q4_QSA_HQ * Q4_FLASH_SPLITS * sizeof(float));
    cudaMalloc(&e->d_part_l,     Q4_QSA_HQ * Q4_FLASH_SPLITS * sizeof(float));
    cudaMalloc(&e->d_part_o,     Q4_QSA_HQ * Q4_FLASH_SPLITS * Q4_QSA_HD * sizeof(float));
    cudaMalloc(&e->d_ple_emb,    Q4_E * sizeof(float));
    cudaMalloc(&e->d_ple_key,    Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_val,    Q4_E * sizeof(float));
    cudaMalloc(&e->d_ple_key_n,  Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_qry_n,  Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_gated,  Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_norm_g, Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_router,     Q4_N_EXP * sizeof(float));
    cudaMalloc(&e->d_topk_ids,   Q4_TOPK * sizeof(int32_t));
    cudaMalloc(&e->d_topk_w,     Q4_TOPK * sizeof(float));
    cudaMalloc(&e->d_moe_act,    Q4_TOPK * Q4_MOE_INTER * sizeof(float));
    cudaMalloc(&e->d_moe_act_rot,Q4_TOPK * Q4_MOE_INTER * sizeof(float));
    cudaMalloc(&e->d_sh_act,     Q4_SH_INTER * sizeof(float));
    cudaMalloc(&e->d_logits,     Q4_VOCAB * sizeof(float));
    cudaMalloc(&e->d_am_val,     256 * sizeof(float));
    cudaMalloc(&e->d_am_idx,     256 * sizeof(int32_t));
    cudaMalloc(&e->d_tok,        sizeof(int32_t));
    cudaMalloc(&e->d_pos,        sizeof(int32_t));
    cudaMalloc(&e->d_out_tok,    sizeof(int32_t));

    /* Hybrid MoE staging */
    const size_t sg_sz = (size_t)Q4_TOPK * Q4_MOE_INTER * (Q4_E >> 8) * sizeof(block_q4_K);
    const size_t sd_sz = (size_t)Q4_TOPK * Q4_E * (Q4_MOE_INTER >> 8) * sizeof(block_q6_K);
    cudaMalloc(&e->d_stage_gate, sg_sz);
    cudaMalloc(&e->d_stage_up,   sg_sz);
    cudaMalloc(&e->d_stage_down, sd_sz);
    cudaHostAlloc(&e->h_stage_gate, sg_sz, cudaHostAllocDefault);
    cudaHostAlloc(&e->h_stage_up,   sg_sz, cudaHostAllocDefault);
    cudaHostAlloc(&e->h_stage_down, sd_sz, cudaHostAllocDefault);
    cudaHostAlloc(&e->h_ple_emb,    Q4_E * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&e->h_topk_ids,   Q4_TOPK * sizeof(int32_t), cudaHostAllocDefault);
    return e;
}

void q4_reset_state(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    cudaMemsetAsync(e->d_gdn_conv, 0, (size_t)30 * 3 * Q4_GDN_CH * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_gdn_ssm,  0, (size_t)30 * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_ple_hist, 0, (size_t)Q4_PLE_HIST * Q4_HC_DIM * sizeof(float), e->stream);
    cudaStreamSynchronize(e->stream);
}

int q4_load_global(void *handle, const char *name, const void *host_ptr, size_t nbytes, int wtype) {
    Q4Engine *e = (Q4Engine *)handle;
    void *dp = gpu_upload(host_ptr, nbytes);
    if (!dp) return -1;
    if      (!strcmp(name, "token_embd.weight"))     { e->tok_embd = dp; e->tok_embd_t = wtype; }
    else if (!strcmp(name, "output_hc_norm.weight")) { e->out_hc_norm = (float *)dp; }
    else if (!strcmp(name, "output_hc_down.weight")) { e->out_hc_down = (uint16_t *)dp; }
    else if (!strcmp(name, "output_hc_up.weight"))   { e->out_hc_up = (uint16_t *)dp; }
    else if (!strcmp(name, "output.weight"))         { e->output_w = dp; e->output_w_t = wtype; }
    else { cudaFree(dp); return 1; }
    return 0;
}

int q4_load_layer_tensor(void *handle, int il, const char *suffix, const void *host_ptr, size_t nbytes, int wtype, int keep_on_host) {
    Q4Engine *e = (Q4Engine *)handle;
    if (il < 0 || il >= Q4_N_LAYERS) return -1;
    Q4Layer *L = &e->L[il];

    if (keep_on_host) {
        if      (!strcmp(suffix, "ffn_gate_exps.weight")) { L->ffn_gate_exps = (void *)host_ptr; L->ffn_gate_exps_t = wtype; L->exp_on_gpu = 0; return 0; }
        else if (!strcmp(suffix, "ffn_up_exps.weight"))   { L->ffn_up_exps   = (void *)host_ptr; L->ffn_up_exps_t   = wtype; L->exp_on_gpu = 0; return 0; }
        else if (!strcmp(suffix, "ffn_down_exps.weight")) { L->ffn_down_exps = (void *)host_ptr; L->ffn_down_exps_t = wtype; L->exp_on_gpu = 0; return 0; }
    }

    void *dp = gpu_upload(host_ptr, nbytes);
    if (!dp) return -1;

    if      (!strcmp(suffix, "hc_attn_norm.weight"))        L->hc_attn_norm = (float *)dp;
    else if (!strcmp(suffix, "hc_attn_down_inject.weight")) L->hc_attn_down_inject = (uint16_t *)dp;
    else if (!strcmp(suffix, "hc_attn_up.weight"))          L->hc_attn_up = (uint16_t *)dp;
    else if (!strcmp(suffix, "hc_ffn_norm.weight"))         L->hc_ffn_norm = (float *)dp;
    else if (!strcmp(suffix, "hc_ffn_down_inject.weight"))  L->hc_ffn_down_inject = (uint16_t *)dp;
    else if (!strcmp(suffix, "hc_ffn_up.weight"))           L->hc_ffn_up = (uint16_t *)dp;
    else if (!strcmp(suffix, "ple_key.weight"))             { L->ple_key = dp; L->ple_key_t = wtype; }
    else if (!strcmp(suffix, "ple_value.weight"))           { L->ple_value = dp; L->ple_value_t = wtype; }
    else if (!strcmp(suffix, "ple_norm_key.weight"))        L->ple_norm_key = (float *)dp;
    else if (!strcmp(suffix, "ple_norm_query.weight"))      L->ple_norm_query = (float *)dp;
    else if (!strcmp(suffix, "ple_norm_conv.weight"))       L->ple_norm_conv = (float *)dp;
    else if (!strcmp(suffix, "ple_conv1d.weight"))          L->ple_conv1d = (uint16_t *)dp;
    else if (!strcmp(suffix, "attn_qkv_gate.weight"))       { L->attn_qkv_gate = dp; L->attn_qkv_gate_t = wtype; }
    else if (!strcmp(suffix, "ssm_beta_alpha.weight"))      L->ssm_beta_alpha = (uint16_t *)dp;
    else if (!strcmp(suffix, "ssm_conv1d.weight"))          L->ssm_conv1d = (float *)dp;
    else if (!strcmp(suffix, "ssm_dt.bias"))                L->ssm_dt = (float *)dp;
    else if (!strcmp(suffix, "ssm_a"))                      L->ssm_a = (float *)dp;
    else if (!strcmp(suffix, "ssm_norm.weight"))            L->ssm_norm = (float *)dp;
    else if (!strcmp(suffix, "ssm_out.weight"))             { L->ssm_out = dp; L->ssm_out_t = wtype; }
    else if (!strcmp(suffix, "attn_q.weight"))              { L->attn_q = dp; L->attn_q_t = wtype; }
    else if (!strcmp(suffix, "attn_k.weight"))              { L->attn_k = dp; L->attn_k_t = wtype; }
    else if (!strcmp(suffix, "attn_v.weight"))              { L->attn_v = dp; L->attn_v_t = wtype; }
    else if (!strcmp(suffix, "attn_q_norm.weight"))         L->attn_q_norm = (float *)dp;
    else if (!strcmp(suffix, "attn_k_norm.weight"))         L->attn_k_norm = (float *)dp;
    else if (!strcmp(suffix, "attn_output.weight"))         { L->attn_output = dp; L->attn_output_t = wtype; }
    else if (!strcmp(suffix, "ffn_gate_inp.weight"))        L->ffn_gate_inp = (float *)dp;
    else if (!strcmp(suffix, "ffn_gate_exps.weight"))       { L->ffn_gate_exps = dp; L->ffn_gate_exps_t = wtype; L->exp_on_gpu = 1; }
    else if (!strcmp(suffix, "ffn_up_exps.weight"))         { L->ffn_up_exps   = dp; L->ffn_up_exps_t   = wtype; L->exp_on_gpu = 1; }
    else if (!strcmp(suffix, "ffn_down_exps.weight"))       { L->ffn_down_exps = dp; L->ffn_down_exps_t = wtype; L->exp_on_gpu = 1; }
    else if (!strcmp(suffix, "ffn_gate_inp_shexp.weight"))  L->ffn_gate_inp_shexp = (float *)dp;
    else if (!strcmp(suffix, "ffn_gate_shexp.weight"))      L->ffn_gate_shexp = dp;
    else if (!strcmp(suffix, "ffn_up_shexp.weight"))        L->ffn_up_shexp = dp;
    else if (!strcmp(suffix, "ffn_down_shexp.weight"))      { L->ffn_down_shexp = dp; L->ffn_down_shexp_t = wtype; }
    else { cudaFree(dp); return 1; }
    return 0;
}

static inline void q4_layer_exp_bytes(const Q4Layer *L, size_t *eg_bytes, size_t *ed_bytes) {
    *eg_bytes = (L->ffn_gate_exps_t == GGML_PTQ1_0)
        ? (size_t)Q4_MOE_INTER * (Q4_E >> 7) * sizeof(block_ptq1_0)
        : (size_t)Q4_MOE_INTER * (Q4_E >> 8) * sizeof(block_q4_K);
    *ed_bytes = (L->ffn_down_exps_t == GGML_PTQ1_0)
        ? (size_t)Q4_E * (Q4_MOE_INTER >> 7) * sizeof(block_ptq1_0)
        : (size_t)Q4_E * (Q4_MOE_INTER >> 8) * ((L->ffn_down_exps_t == GGML_Q6_K) ? sizeof(block_q6_K) : sizeof(block_q4_K));
}

static inline int q4_next_spilled_layer(const Q4Engine *e, int after_il) {
    for (int il = after_il + 1; il < Q4_N_LAYERS; ++il) {
        if (!e->L[il].exp_on_gpu && e->L[il].ffn_gate_exps && e->L[il].ffn_up_exps && e->L[il].ffn_down_exps) {
            return il;
        }
    }
    return -1;
}

static inline void q4_prefetch_spilled_layer(Q4Engine *e, int il, int step) {
    const Q4Layer *L = &e->L[il];
    size_t eg_bytes = 0, ed_bytes = 0;
    q4_layer_exp_bytes(L, &eg_bytes, &ed_bytes);
    const void *host_ptrs[3] = { L->ffn_gate_exps, L->ffn_up_exps, L->ffn_down_exps };
    const size_t feat_b[3]   = { eg_bytes, eg_bytes, ed_bytes };
    const size_t tot_b[3]    = { (size_t)Q4_N_EXP * eg_bytes, (size_t)Q4_N_EXP * eg_bytes, (size_t)Q4_N_EXP * ed_bytes };
    const int use_hit = (e->prefill_hit_split.initialized &&
                         e->prefill_cache_banks[0] && e->prefill_cache_banks[1] && e->prefill_cache_banks[2] &&
                         e->prefill_slot_maps[il] != nullptr);
    const void *cache_ptrs[3] = { e->prefill_cache_banks[0], e->prefill_cache_banks[1], e->prefill_cache_banks[2] };
    (void)awzeal_prefill_db_prefetch_layer(
        &e->prefill_db, il, step, host_ptrs, feat_b, tot_b, e->prefill_src_uva,
        use_hit ? &e->prefill_hit_split : nullptr,
        use_hit ? cache_ptrs : nullptr,
        use_hit ? e->prefill_slot_maps[il] : nullptr,
        e->prefill_stable_slot_floor
    );
}

static void run_forward_ops(Q4Engine *e, int compute_logits) {
    cudaStream_t st = e->stream;
    const float inv_hc = 1.0f / (float)Q4_HC;

    const int use_prefill_stream = (e->prefill_stream_enabled && e->prefill_db.initialized && !compute_logits);
    int spilled_step = 0;
    if (use_prefill_stream) {
        int first_spilled = q4_next_spilled_layer(e, -1);
        if (first_spilled >= 0) {
            awzeal_prefill_db_begin(&e->prefill_db, st);
            q4_prefetch_spilled_layer(e, first_spilled, 0);
        }
    }

    /* 1. Token embedding -> res_hc[4, 2048] */
    k_embed_q4k_to_hc<<<Q4_E >> 8, 256, 0, st>>>(
        (const block_q4_K *)e->tok_embd, e->d_tok, e->d_res_hc, Q4_E, Q4_HC);

    /* 2. 40 Layers */
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        const Q4Layer *L = &e->L[il];

        /* PLE at Layer 1 */
        if (L->is_ple) {
            launch_gemv(L->ple_key,   L->ple_key_t,   e->d_ple_emb, e->d_ple_key, Q4_HC_DIM, Q4_E, 1.0f, st);
            launch_gemv(L->ple_value, L->ple_value_t, e->d_ple_emb, e->d_ple_val, Q4_E,      Q4_E, 1.0f, st);
            k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_ple_key, L->ple_norm_key,   e->d_ple_key_n, Q4_E, e->eps);
            k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_res_hc,  L->ple_norm_query, e->d_ple_qry_n, Q4_E, e->eps);
            k_ple_gate_value<<<Q4_HC, 256, 0, st>>>(e->d_ple_key_n, e->d_ple_qry_n, e->d_ple_val, e->d_ple_gated, Q4_E);
            k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_ple_gated, L->ple_norm_conv, e->d_ple_norm_g, Q4_E, e->eps);
            k_ple_dilated_conv_add<<<Q4_HC_DIM / 256, 256, 0, st>>>(
                e->d_ple_hist, e->d_ple_norm_g, L->ple_conv1d, e->d_ple_gated, e->d_res_hc, Q4_HC_DIM);
        }

        /* HC Attn Mix */
        k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_res_hc, L->hc_attn_norm, e->d_xn, Q4_E, e->eps);
        launch_gemv(L->hc_attn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, inv_hc, st);
        k_silu_inplace<<<1, 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR);
        launch_gemv(L->hc_attn_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1.0f, st);
        k_hc_pre_mix<<<Q4_E / 256, 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        /* Token Mixer */
        if (L->is_recr) {
            launch_gemv(L->attn_qkv_gate, L->attn_qkv_gate_t, e->d_cur, e->d_qkvz, 12288, Q4_E, 1.0f, st);
            launch_gemv(L->ssm_beta_alpha, GGML_BF16, e->d_cur, e->d_ba, 64, Q4_E, 1.0f, st);
            float *cs = e->d_gdn_conv + (size_t)L->slot * 3 * Q4_GDN_CH;
            float *ss = e->d_gdn_ssm  + (size_t)L->slot * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
            k_gdn_conv1d_silu<<<Q4_GDN_CH / 256, 256, 0, st>>>(cs, e->d_qkvz, L->ssm_conv1d, e->d_wconv, Q4_GDN_CH);
            k_gdn_l2norm_heads<<<2 * Q4_GDN_HK, 128, 0, st>>>(e->d_wconv, Q4_GDN_S, e->eps);
            k_qwen4_deltanet_step<<<Q4_GDN_HV, Q4_GDN_S, 0, st>>>(
                ss, e->d_wconv, e->d_ba, L->ssm_dt, L->ssm_a, L->ssm_norm,
                e->d_qkvz + Q4_GDN_CH, e->d_o, e->eps);
            launch_gemv(L->ssm_out, L->ssm_out_t, e->d_o, e->d_blk_out, Q4_E, Q4_GDN_VD, 1.0f, st);
        } else {
            launch_gemv(L->attn_q, L->attn_q_t, e->d_cur, e->d_q_full, 8192, Q4_E, 1.0f, st);
            launch_gemv(L->attn_k, L->attn_k_t, e->d_cur, e->d_k_cur,  512,  Q4_E, 1.0f, st);
            launch_gemv(L->attn_v, L->attn_v_t, e->d_cur, e->d_v_cur,  512,  Q4_E, 1.0f, st);
            size_t kv_off = (size_t)L->slot * e->max_ctx * Q4_QSA_HKV * Q4_QSA_HD;
            __half *kc = e->d_qsa_k + kv_off;
            __half *vc = e->d_qsa_v + kv_off;
            k_qsa_qk_norm_rope_kv<<<Q4_QSA_HQ + Q4_QSA_HKV, Q4_QSA_HD, 0, st>>>(
                e->d_q_full, e->d_k_cur, e->d_v_cur, L->attn_q_norm, L->attn_k_norm,
                kc, vc, e->d_pos, e->eps, e->rope_base);
            k_qsa_flash_split<<<dim3(Q4_QSA_HQ, Q4_FLASH_SPLITS), 256, 0, st>>>(
                e->d_q_full, kc, vc, e->d_part_m, e->d_part_l, e->d_part_o, e->d_pos);
            k_qsa_flash_merge_gate<<<Q4_QSA_HQ, Q4_QSA_HD, 0, st>>>(
                e->d_part_m, e->d_part_l, e->d_part_o, e->d_q_full, e->d_o);
            launch_gemv(L->attn_output, L->attn_output_t, e->d_o, e->d_blk_out, Q4_E, 4096, 1.0f, st);
        }

        /* HC Attn Combine */
        k_hc_combine<<<Q4_E / 256, 256, 0, st>>>(e->d_res_hc, e->d_blk_out, e->d_lo_inj + Q4_HC_LR, Q4_E, Q4_HC);

        /* HC FFN Mix */
        k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_res_hc, L->hc_ffn_norm, e->d_xn, Q4_E, e->eps);
        launch_gemv(L->hc_ffn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, inv_hc, st);
        k_silu_inplace<<<1, 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR);
        launch_gemv(L->hc_ffn_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1.0f, st);
        k_hc_pre_mix<<<Q4_E / 256, 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        /* MoE Router + Shared Expert Gate/Up */
        k_moe_router_logits<<<64, 128, 0, st>>>(L->ffn_gate_inp, e->d_cur, e->d_router);
        k_moe_router_select<<<1, 256, 0, st>>>(e->d_router, e->d_topk_ids, e->d_topk_w);
        k_shexp_gate_up_swiglu_q4k<<<Q4_SH_INTER / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            (const block_q4_K *)L->ffn_gate_shexp, (const block_q4_K *)L->ffn_up_shexp, e->d_cur, e->d_sh_act);

        if (L->exp_on_gpu) {
            if (L->ffn_gate_exps_t == GGML_PTQ1_0) {
                k_fwht_512<<<Q4_E / 512, 256, 0, st>>>(e->d_cur, e->d_cur_rot, Q4_E / 512);
                k_moe_gate_up_swiglu_ptq1<<<(Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                    (const block_ptq1_0 *)L->ffn_gate_exps, (const block_ptq1_0 *)L->ffn_up_exps,
                    e->d_cur_rot, e->d_topk_ids, e->d_moe_act, 0);
            } else {
                k_moe_gate_up_swiglu_q4k<<<(Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                    (const block_q4_K *)L->ffn_gate_exps, (const block_q4_K *)L->ffn_up_exps,
                    e->d_cur, e->d_topk_ids, e->d_moe_act, 0);
            }
            const float *down_act = e->d_moe_act;
            if (L->ffn_down_exps_t == GGML_PTQ1_0) {
                k_fwht_512<<<Q4_TOPK, 256, 0, st>>>(e->d_moe_act, e->d_moe_act_rot, Q4_TOPK);
                down_act = e->d_moe_act_rot;
            }
            k_moe_down_accum_mixed<<<Q4_E / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L->ffn_down_exps, L->ffn_down_exps_t, down_act, e->d_topk_ids, e->d_topk_w,
                L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, L->ffn_gate_inp_shexp, e->d_cur, e->d_blk_out, 0);
        } else if (use_prefill_stream) {
            /* Two-buffer overlapped full-layer prefill streaming (H2D(N+1) || GEMM(N), zero host sync!) */
            void *staged_banks[AWZEAL_PREFILL_MAX_BANKS] = {};
            awzeal_prefill_db_wait_layer(&e->prefill_db, il, spilled_step, staged_banks);
            int next_spilled = q4_next_spilled_layer(e, il);
            if (next_spilled >= 0) {
                q4_prefetch_spilled_layer(e, next_spilled, spilled_step + 1);
            }
            if (L->ffn_gate_exps_t == GGML_PTQ1_0) {
                k_fwht_512<<<Q4_E / 512, 256, 0, st>>>(e->d_cur, e->d_cur_rot, Q4_E / 512);
                k_moe_gate_up_swiglu_ptq1<<<(Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                    (const block_ptq1_0 *)staged_banks[0], (const block_ptq1_0 *)staged_banks[1],
                    e->d_cur_rot, e->d_topk_ids, e->d_moe_act, 0);
            } else {
                k_moe_gate_up_swiglu_q4k<<<(Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                    (const block_q4_K *)staged_banks[0], (const block_q4_K *)staged_banks[1],
                    e->d_cur, e->d_topk_ids, e->d_moe_act, 0);
            }
            const float *down_act = e->d_moe_act;
            if (L->ffn_down_exps_t == GGML_PTQ1_0) {
                k_fwht_512<<<Q4_TOPK, 256, 0, st>>>(e->d_moe_act, e->d_moe_act_rot, Q4_TOPK);
                down_act = e->d_moe_act_rot;
            }
            k_moe_down_accum_mixed<<<Q4_E / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                staged_banks[2], L->ffn_down_exps_t, down_act, e->d_topk_ids, e->d_topk_w,
                L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, L->ffn_gate_inp_shexp, e->d_cur, e->d_blk_out, 0);
            awzeal_prefill_db_release_layer(&e->prefill_db, il, spilled_step);
            ++spilled_step;
        } else {
            /* Hybrid host-gather of ONLY the 8 active experts (supports PTQ1_0, Q4_K, Q6_K + Hit-D2D!) */
            cudaMemcpyAsync(e->h_topk_ids, e->d_topk_ids, Q4_TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaStreamSynchronize(st);
            size_t eg_bytes = 0, ed_bytes = 0;
            q4_layer_exp_bytes(L, &eg_bytes, &ed_bytes);
            const uint8_t *hg = (const uint8_t *)L->ffn_gate_exps;
            const uint8_t *hu = (const uint8_t *)L->ffn_up_exps;
            const uint8_t *hd = (const uint8_t *)L->ffn_down_exps;

            const int use_hit_d2d = (e->prefill_hit_split.initialized &&
                                     e->prefill_cache_banks[0] && e->prefill_cache_banks[1] && e->prefill_cache_banks[2] &&
                                     e->prefill_slot_maps[il] != nullptr);
            if (use_hit_d2d) {
                awzeal_hit_d2d_partition_active(
                    &e->prefill_hit_split, e->h_topk_ids, Q4_TOPK,
                    e->prefill_slot_maps[il], Q4_N_EXP, e->prefill_stable_slot_floor
                );
                if (e->prefill_hit_split.n_hits > 0) {
                    void *dst_banks[3]       = { e->d_stage_gate, e->d_stage_up, e->d_stage_down };
                    const void *src_banks[3] = { e->prefill_cache_banks[0], e->prefill_cache_banks[1], e->prefill_cache_banks[2] };
                    const size_t fbytes[3]   = { eg_bytes, eg_bytes, ed_bytes };
                    awzeal_dispatch_index_copy_multi(
                        3, dst_banks, src_banks, fbytes,
                        e->prefill_hit_split.h_hit_dst, e->prefill_hit_split.h_hit_src,
                        e->prefill_hit_split.n_hits, /*is_d2d=*/1, /*src_device_accessible=*/1,
                        e->d_topk_idx_dst_scratch, e->d_topk_idx_src_scratch, st,
                        &e->prefill_db.copy_stats
                    );
                }
                for (int m = 0; m < e->prefill_hit_split.n_misses; ++m) {
                    int k   = e->prefill_hit_split.h_miss_dst[m];
                    int eid = e->prefill_hit_split.h_miss_src[m];
                    memcpy(e->h_stage_gate + (size_t)k * eg_bytes, hg + (size_t)eid * eg_bytes, eg_bytes);
                    memcpy(e->h_stage_up   + (size_t)k * eg_bytes, hu + (size_t)eid * eg_bytes, eg_bytes);
                    memcpy(e->h_stage_down + (size_t)k * ed_bytes, hd + (size_t)eid * ed_bytes, ed_bytes);
                }
                if (e->prefill_hit_split.n_misses > 0) {
                    void *dst_banks[3]       = { e->d_stage_gate, e->d_stage_up, e->d_stage_down };
                    const void *src_banks[3] = { e->h_stage_gate, e->h_stage_up, e->h_stage_down };
                    const size_t fbytes[3]   = { eg_bytes, eg_bytes, ed_bytes };
                    awzeal_dispatch_index_copy_multi(
                        3, dst_banks, src_banks, fbytes,
                        e->prefill_hit_split.h_miss_dst, e->prefill_hit_split.h_miss_dst,
                        e->prefill_hit_split.n_misses, /*is_d2d=*/0, /*src_device_accessible=*/1,
                        e->d_topk_idx_dst_scratch, e->d_topk_idx_src_scratch, st,
                        &e->prefill_db.copy_stats
                    );
                }
            } else {
                for (int k = 0; k < Q4_TOPK; k++) {
                    int eid = e->h_topk_ids[k];
                    memcpy(e->h_stage_gate + (size_t)k * eg_bytes, hg + (size_t)eid * eg_bytes, eg_bytes);
                    memcpy(e->h_stage_up   + (size_t)k * eg_bytes, hu + (size_t)eid * eg_bytes, eg_bytes);
                    memcpy(e->h_stage_down + (size_t)k * ed_bytes, hd + (size_t)eid * ed_bytes, ed_bytes);
                }
                void *bdst[3]       = { e->d_stage_gate, e->d_stage_up, e->d_stage_down };
                const void *bsrc[3] = { e->h_stage_gate, e->h_stage_up, e->h_stage_down };
                const size_t bsz[3] = { (size_t)Q4_TOPK * eg_bytes, (size_t)Q4_TOPK * eg_bytes, (size_t)Q4_TOPK * ed_bytes };
                if (bsz[0] >= AWZEAL_BATCH_MEMCPY_MIN_BYTES &&
                    bsz[1] >= AWZEAL_BATCH_MEMCPY_MIN_BYTES &&
                    bsz[2] >= AWZEAL_BATCH_MEMCPY_MIN_BYTES) {
                    awzeal_batch_memcpy_async(bdst, bsrc, bsz, 3, st);
                } else {
                    cudaMemcpyAsync(e->d_stage_gate, e->h_stage_gate, bsz[0], cudaMemcpyHostToDevice, st);
                    cudaMemcpyAsync(e->d_stage_up,   e->h_stage_up,   bsz[1], cudaMemcpyHostToDevice, st);
                    cudaMemcpyAsync(e->d_stage_down, e->h_stage_down, bsz[2], cudaMemcpyHostToDevice, st);
                }
            }
            if (L->ffn_gate_exps_t == GGML_PTQ1_0) {
                k_fwht_512<<<Q4_E / 512, 256, 0, st>>>(e->d_cur, e->d_cur_rot, Q4_E / 512);
                k_moe_gate_up_swiglu_ptq1<<<(Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                    (const block_ptq1_0 *)e->d_stage_gate, (const block_ptq1_0 *)e->d_stage_up,
                    e->d_cur_rot, e->d_topk_ids, e->d_moe_act, 1);
            } else {
                k_moe_gate_up_swiglu_q4k<<<(Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                    (const block_q4_K *)e->d_stage_gate, (const block_q4_K *)e->d_stage_up,
                    e->d_cur, e->d_topk_ids, e->d_moe_act, 1);
            }
            const float *down_act = e->d_moe_act;
            if (L->ffn_down_exps_t == GGML_PTQ1_0) {
                k_fwht_512<<<Q4_TOPK, 256, 0, st>>>(e->d_moe_act, e->d_moe_act_rot, Q4_TOPK);
                down_act = e->d_moe_act_rot;
            }
            k_moe_down_accum_mixed<<<Q4_E / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                e->d_stage_down, L->ffn_down_exps_t, down_act, e->d_topk_ids, e->d_topk_w,
                L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, L->ffn_gate_inp_shexp, e->d_cur, e->d_blk_out, 1);
        }

        /* HC FFN Combine */
        k_hc_combine<<<Q4_E / 256, 256, 0, st>>>(e->d_res_hc, e->d_blk_out, e->d_lo_inj + Q4_HC_LR, Q4_E, Q4_HC);
    }

    if (compute_logits) {
        /* 3. Final Output HC Mix -> lm_head (Q6_K) -> GPU argmax */
        k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_res_hc, e->out_hc_norm, e->d_xn, Q4_E, e->eps);
        launch_gemv(e->out_hc_down, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR, Q4_HC_DIM, inv_hc, st);
        k_silu_inplace<<<1, 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR);
        launch_gemv(e->out_hc_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1.0f, st);
        k_hc_pre_mix<<<Q4_E / 256, 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
        launch_gemv(e->output_w, e->output_w_t, e->d_cur, e->d_logits, Q4_VOCAB, Q4_E, 1.0f, st);
        k_argmax_stage1<<<256, 256, 0, st>>>(e->d_logits, Q4_VOCAB, e->d_am_val, e->d_am_idx);
        k_argmax_stage2<<<1, 256, 0, st>>>(e->d_am_val, e->d_am_idx, 256, e->d_out_tok);
    }
}

/* Host-side fast Q5_0 PLE 16-row gather (1,408 B total -> 2048 floats in <15 us!) */
static inline float h_fp16(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1F;
    uint32_t mant = h & 0x3FF;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

void q4_gather_ple_q5_0(
    const void *ple_table_mmap,
    const int32_t *row_ids, /* 16 row indices */
    float *out_2048
) {
    const uint8_t *base = (const uint8_t *)ple_table_mmap;
    const size_t row_bytes = 4 * sizeof(block_q5_0); /* 128 / 32 * 22 = 88 bytes */
    for (int h = 0; h < Q4_PLE_HEADS; h++) {
        const block_q5_0 *blks = (const block_q5_0 *)(base + (size_t)row_ids[h] * row_bytes);
        float *dst = out_2048 + h * Q4_PLE_HDIM;
        for (int b = 0; b < 4; b++) {
            float d = h_fp16(blks[b].d);
            uint32_t qh;
            memcpy(&qh, blks[b].qh, 4);
            for (int j = 0; j < 16; j++) {
                uint8_t xh0 = ((qh >> (j +  0)) << 4) & 0x10;
                uint8_t xh1 = ((qh >> (j + 12))     ) & 0x10;
                int32_t x0 = ((blks[b].qs[j] & 0x0F) | xh0) - 16;
                int32_t x1 = ((blks[b].qs[j] >>   4) | xh1) - 16;
                dst[b * 32 + j +  0] = (float)x0 * d;
                dst[b * 32 + j + 16] = (float)x1 * d;
            }
        }
    }
}

int32_t q4_step(
    void *handle,
    int32_t tok_id,
    int32_t pos,
    const void *ple_table_mmap,
    const int32_t *ple_row_ids,
    int compute_logits
) {
    Q4Engine *e = (Q4Engine *)handle;
    /* Gather 16 PLE rows into pinned host buffer & upload asynchronously */
    q4_gather_ple_q5_0(ple_table_mmap, ple_row_ids, e->h_ple_emb);
    cudaMemcpyAsync(e->d_ple_emb, e->h_ple_emb, Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_tok, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_pos, &pos,    sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

    if (compute_logits && e->graph_ready) {
        cudaGraphLaunch(e->graph_exec, e->stream);
    } else if (!compute_logits && e->graph_prefill_ready) {
        cudaGraphLaunch(e->graph_prefill_exec, e->stream);
    } else {
        run_forward_ops(e, compute_logits);
    }

    int32_t next_tok = -1;
    if (compute_logits) {
        cudaMemcpyAsync(&next_tok, e->d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    }
    cudaStreamSynchronize(e->stream);
    return next_tok;
}

int q4_capture_graph(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        if (!e->L[il].exp_on_gpu) return -1; /* only full GPU mode captures graph */
    }
    if (e->graph_ready) return 0;
    cudaStreamSynchronize(e->stream);
    cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal);
    run_forward_ops(e, 1);
    cudaError_t err = cudaStreamEndCapture(e->stream, &e->graph);
    if (err != cudaSuccess) {
        fprintf(stderr, "[awzeal-qwen4] CUDA Graph capture failed: %s\n", cudaGetErrorString(err));
        return -2;
    }
    err = cudaGraphInstantiate(&e->graph_exec, e->graph, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "[awzeal-qwen4] cudaGraphInstantiate failed: %s\n", cudaGetErrorString(err));
        return -3;
    }
    e->graph_ready = 1;

    /* Capture prefill graph (compute_logits=0, skips lm_head + argmax -> ~8-12x faster prompt prefill!) */
    cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeGlobal);
    run_forward_ops(e, 0);
    err = cudaStreamEndCapture(e->stream, &e->graph_prefill);
    if (err == cudaSuccess && cudaGraphInstantiate(&e->graph_prefill_exec, e->graph_prefill, 0) == cudaSuccess) {
        e->graph_prefill_ready = 1;
    }
    return 0;
}

void q4_get_vram(size_t *free_b, size_t *total_b) {
    cudaMemGetInfo(free_b, total_b);
}

void q4_get_logits(void *handle, float *host_out) {
    Q4Engine *e = (Q4Engine *)handle;
    cudaMemcpy(host_out, e->d_logits, Q4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost);
}

static void dbg_vec(const char *tag, const float *d_v, int n) {
    float *h = (float *)malloc(n * sizeof(float));
    cudaMemcpy(h, d_v, n * sizeof(float), cudaMemcpyDeviceToHost);
    double s2 = 0.0; int nans = 0, infs = 0;
    for (int i = 0; i < n; i++) {
        if (isnan(h[i])) nans++;
        else if (isinf(h[i])) infs++;
        else s2 += (double)h[i] * (double)h[i];
    }
    fprintf(stderr, "[DBG %-18s] rms=%.5f nans=%d infs=%d v0..3=%.4f %.4f %.4f %.4f\n",
            tag, sqrt(s2 / n), nans, infs, h[0], h[1], h[2], h[3]);
    free(h);
}

int32_t q4_debug_step(void *handle, int32_t tok_id, int32_t pos, const void *ple_table_mmap, const int32_t *ple_row_ids) {
    Q4Engine *e = (Q4Engine *)handle;
    cudaStream_t st = e->stream;
    const float inv_hc = 1.0f / (float)Q4_HC;
    q4_gather_ple_q5_0(ple_table_mmap, ple_row_ids, e->h_ple_emb);
    cudaMemcpyAsync(e->d_ple_emb, e->h_ple_emb, Q4_E * sizeof(float), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_tok, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(e->d_pos, &pos,    sizeof(int32_t), cudaMemcpyHostToDevice, st);
    cudaStreamSynchronize(st);
    dbg_vec("ple_emb", e->d_ple_emb, Q4_E);

    k_embed_q4k_to_hc<<<Q4_E >> 8, 256, 0, st>>>((const block_q4_K *)e->tok_embd, e->d_tok, e->d_res_hc, Q4_E, Q4_HC);
    cudaStreamSynchronize(st);
    fprintf(stderr, "[DBG cudaErr after embed] %s\n", cudaGetErrorString(cudaGetLastError()));
    dbg_vec("embed_hc", e->d_res_hc, Q4_HC_DIM);

    for (int il = 0; il < Q4_N_LAYERS; il++) {
        const Q4Layer *L = &e->L[il];
        if (L->is_ple) {
            launch_gemv(L->ple_key,   L->ple_key_t,   e->d_ple_emb, e->d_ple_key, Q4_HC_DIM, Q4_E, 1.0f, st);
            launch_gemv(L->ple_value, L->ple_value_t, e->d_ple_emb, e->d_ple_val, Q4_E,      Q4_E, 1.0f, st);
            k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_ple_key, L->ple_norm_key,   e->d_ple_key_n, Q4_E, e->eps);
            k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_res_hc,  L->ple_norm_query, e->d_ple_qry_n, Q4_E, e->eps);
            k_ple_gate_value<<<Q4_HC, 256, 0, st>>>(e->d_ple_key_n, e->d_ple_qry_n, e->d_ple_val, e->d_ple_gated, Q4_E);
            k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_ple_gated, L->ple_norm_conv, e->d_ple_norm_g, Q4_E, e->eps);
            k_ple_dilated_conv_add<<<Q4_HC_DIM / 256, 256, 0, st>>>(e->d_ple_hist, e->d_ple_norm_g, L->ple_conv1d, e->d_ple_gated, e->d_res_hc, Q4_HC_DIM);
            cudaStreamSynchronize(st);
            dbg_vec("L1_after_ple", e->d_res_hc, Q4_HC_DIM);
        }
        k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_res_hc, L->hc_attn_norm, e->d_xn, Q4_E, e->eps);
        launch_gemv(L->hc_attn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, inv_hc, st);
        k_silu_inplace<<<1, 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR);
        launch_gemv(L->hc_attn_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1.0f, st);
        k_hc_pre_mix<<<Q4_E / 256, 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
        if (il == 0) { cudaStreamSynchronize(st); dbg_vec("L0_hc_cur", e->d_cur, Q4_E); }

        if (L->is_recr) {
            launch_gemv(L->attn_qkv_gate, L->attn_qkv_gate_t, e->d_cur, e->d_qkvz, 12288, Q4_E, 1.0f, st);
            launch_gemv(L->ssm_beta_alpha, GGML_BF16, e->d_cur, e->d_ba, 64, Q4_E, 1.0f, st);
            float *cs = e->d_gdn_conv + (size_t)L->slot * 3 * Q4_GDN_CH;
            float *ss = e->d_gdn_ssm  + (size_t)L->slot * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
            k_gdn_conv1d_silu<<<Q4_GDN_CH / 256, 256, 0, st>>>(cs, e->d_qkvz, L->ssm_conv1d, e->d_wconv, Q4_GDN_CH);
            k_gdn_l2norm_heads<<<2 * Q4_GDN_HK, 128, 0, st>>>(e->d_wconv, Q4_GDN_S, e->eps);
            k_qwen4_deltanet_step<<<Q4_GDN_HV, Q4_GDN_S, 0, st>>>(ss, e->d_wconv, e->d_ba, L->ssm_dt, L->ssm_a, L->ssm_norm, e->d_qkvz + Q4_GDN_CH, e->d_o, e->eps);
            launch_gemv(L->ssm_out, L->ssm_out_t, e->d_o, e->d_blk_out, Q4_E, Q4_GDN_VD, 1.0f, st);
        } else {
            launch_gemv(L->attn_q, L->attn_q_t, e->d_cur, e->d_q_full, 8192, Q4_E, 1.0f, st);
            launch_gemv(L->attn_k, L->attn_k_t, e->d_cur, e->d_k_cur,  512,  Q4_E, 1.0f, st);
            launch_gemv(L->attn_v, L->attn_v_t, e->d_cur, e->d_v_cur,  512,  Q4_E, 1.0f, st);
            size_t kv_off = (size_t)L->slot * e->max_ctx * Q4_QSA_HKV * Q4_QSA_HD;
            __half *kc = e->d_qsa_k + kv_off;
            __half *vc = e->d_qsa_v + kv_off;
            k_qsa_qk_norm_rope_kv<<<Q4_QSA_HQ + Q4_QSA_HKV, Q4_QSA_HD, 0, st>>>(e->d_q_full, e->d_k_cur, e->d_v_cur, L->attn_q_norm, L->attn_k_norm, kc, vc, e->d_pos, e->eps, e->rope_base);
            k_qsa_flash_split<<<dim3(Q4_QSA_HQ, Q4_FLASH_SPLITS), 256, 0, st>>>(e->d_q_full, kc, vc, e->d_part_m, e->d_part_l, e->d_part_o, e->d_pos);
            k_qsa_flash_merge_gate<<<Q4_QSA_HQ, Q4_QSA_HD, 0, st>>>(e->d_part_m, e->d_part_l, e->d_part_o, e->d_q_full, e->d_o);
            launch_gemv(L->attn_output, L->attn_output_t, e->d_o, e->d_blk_out, Q4_E, 4096, 1.0f, st);
        }
        if (il <= 3) { cudaStreamSynchronize(st); char t[32]; sprintf(t, "L%d_attn_out", il); dbg_vec(t, e->d_blk_out, Q4_E); }
        k_hc_combine<<<Q4_E / 256, 256, 0, st>>>(e->d_res_hc, e->d_blk_out, e->d_lo_inj + Q4_HC_LR, Q4_E, Q4_HC);

        k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_res_hc, L->hc_ffn_norm, e->d_xn, Q4_E, e->eps);
        launch_gemv(L->hc_ffn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, inv_hc, st);
        k_silu_inplace<<<1, 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR);
        launch_gemv(L->hc_ffn_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1.0f, st);
        k_hc_pre_mix<<<Q4_E / 256, 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        k_moe_router_logits<<<64, 128, 0, st>>>(L->ffn_gate_inp, e->d_cur, e->d_router);
        k_moe_router_select<<<1, 256, 0, st>>>(e->d_router, e->d_topk_ids, e->d_topk_w);
        k_shexp_gate_up_swiglu_q4k<<<Q4_SH_INTER / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>((const block_q4_K *)L->ffn_gate_shexp, (const block_q4_K *)L->ffn_up_shexp, e->d_cur, e->d_sh_act);

        cudaMemcpyAsync(e->h_topk_ids, e->d_topk_ids, Q4_TOPK * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaStreamSynchronize(st);
        const size_t eg_bytes = (size_t)Q4_MOE_INTER * (Q4_E >> 8) * sizeof(block_q4_K);
        const size_t ed_blk_sz = (L->ffn_down_exps_t == GGML_Q6_K) ? sizeof(block_q6_K) : sizeof(block_q4_K);
        const size_t ed_bytes = (size_t)Q4_E * (Q4_MOE_INTER >> 8) * ed_blk_sz;
        const uint8_t *hg = (const uint8_t *)L->ffn_gate_exps;
        const uint8_t *hu = (const uint8_t *)L->ffn_up_exps;
        const uint8_t *hd = (const uint8_t *)L->ffn_down_exps;
        for (int k = 0; k < Q4_TOPK; k++) {
            int eid = e->h_topk_ids[k];
            memcpy(e->h_stage_gate + k * eg_bytes, hg + (size_t)eid * eg_bytes, eg_bytes);
            memcpy(e->h_stage_up   + k * eg_bytes, hu + (size_t)eid * eg_bytes, eg_bytes);
            memcpy(e->h_stage_down + k * ed_bytes, hd + (size_t)eid * ed_bytes, ed_bytes);
        }
        cudaMemcpyAsync(e->d_stage_gate, e->h_stage_gate, Q4_TOPK * eg_bytes, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(e->d_stage_up,   e->h_stage_up,   Q4_TOPK * eg_bytes, cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(e->d_stage_down, e->h_stage_down, Q4_TOPK * ed_bytes, cudaMemcpyHostToDevice, st);
        k_moe_gate_up_swiglu_q4k<<<(Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>((const block_q4_K *)e->d_stage_gate, (const block_q4_K *)e->d_stage_up, e->d_cur, e->d_topk_ids, e->d_moe_act, 1);
        k_moe_down_accum_mixed<<<Q4_E / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(e->d_stage_down, L->ffn_down_exps_t, e->d_moe_act, e->d_topk_ids, e->d_topk_w, L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, L->ffn_gate_inp_shexp, e->d_cur, e->d_blk_out, 1);
        k_hc_combine<<<Q4_E / 256, 256, 0, st>>>(e->d_res_hc, e->d_blk_out, e->d_lo_inj + Q4_HC_LR, Q4_E, Q4_HC);
        if (il <= 3 || il == 39) {
            cudaStreamSynchronize(st);
            char t[32]; sprintf(t, "L%d_out", il);
            dbg_vec(t, e->d_res_hc, Q4_HC_DIM);
            fprintf(stderr, "[DBG L%d cudaErr] %s topk=%d,%d,%d\n", il, cudaGetErrorString(cudaGetLastError()), e->h_topk_ids[0], e->h_topk_ids[1], e->h_topk_ids[2]);
        }
    }
    k_grouped_rmsnorm<<<Q4_HC, 256, 0, st>>>(e->d_res_hc, e->out_hc_norm, e->d_xn, Q4_E, e->eps);
    launch_gemv(e->out_hc_down, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR, Q4_HC_DIM, inv_hc, st);
    k_silu_inplace<<<1, 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR);
    launch_gemv(e->out_hc_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1.0f, st);
    k_hc_pre_mix<<<Q4_E / 256, 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
    launch_gemv(e->output_w, e->output_w_t, e->d_cur, e->d_logits, Q4_VOCAB, Q4_E, 1.0f, st);
    k_argmax_stage1<<<256, 256, 0, st>>>(e->d_logits, Q4_VOCAB, e->d_am_val, e->d_am_idx);
    k_argmax_stage2<<<1, 256, 0, st>>>(e->d_am_val, e->d_am_idx, 256, e->d_out_tok);
    int32_t next_tok = -1;
    cudaMemcpyAsync(&next_tok, e->d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    dbg_vec("logits", e->d_logits, 1024);
    fprintf(stderr, "[DBG final] cudaErr=%s next_tok=%d\n", cudaGetErrorString(cudaGetLastError()), next_tok);
    return next_tok;
}

/* Direct C-oracle self-test for bit-exact PTQ1_0 GEMV + FWHT-512 on RTX 5090.
 * W_ptq1_host: [M, K/128] block_ptq1_0 (packed by awzeal_quant.py / pack_ptq1_0_matrix).
 * x_host: [K] float32. If use_fwht != 0, applies k_fwht_512 to x before dot_row_ptq1_warp.
 * y_host: [M] float32 output. Returns 0 on cudaSuccess. */
int q4_test_ptq1_fwht(
    const void *W_ptq1_host,
    const float *x_host,
    float *y_host,
    int M, int K, int use_fwht
) {
    if ((K & 127) != 0 || (use_fwht && (K & 511) != 0)) return -1;
    const size_t w_bytes = (size_t)M * (K >> 7) * sizeof(block_ptq1_0);
    void *d_w = nullptr;
    float *d_x = nullptr, *d_xr = nullptr, *d_y = nullptr;
    if (cudaMalloc(&d_w, w_bytes) != cudaSuccess) return -2;
    if (cudaMalloc(&d_x, (size_t)K * sizeof(float)) != cudaSuccess) { cudaFree(d_w); return -3; }
    if (cudaMalloc(&d_xr, (size_t)K * sizeof(float)) != cudaSuccess) { cudaFree(d_w); cudaFree(d_x); return -4; }
    if (cudaMalloc(&d_y, (size_t)M * sizeof(float)) != cudaSuccess) { cudaFree(d_w); cudaFree(d_x); cudaFree(d_xr); return -5; }
    cudaMemcpy(d_w, W_ptq1_host, w_bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, x_host, (size_t)K * sizeof(float), cudaMemcpyHostToDevice);
    const float *x_use = d_x;
    if (use_fwht) {
        k_fwht_512<<<K / 512, 256>>>(d_x, d_xr, K / 512);
        x_use = d_xr;
    }
    int blocks = (M + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    k_gemv_ptq1<<<blocks, WARPS_PER_BLK * 32>>>((const block_ptq1_0 *)d_w, x_use, d_y, M, K);
    cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) {
        cudaMemcpy(y_host, d_y, (size_t)M * sizeof(float), cudaMemcpyDeviceToHost);
    }
    cudaFree(d_w); cudaFree(d_x); cudaFree(d_xr); cudaFree(d_y);
    return (err == cudaSuccess) ? 0 : (int)err;
}

/* Optional additive C ABI for two-buffer overlapped prefill streaming + Hit-D2D on spilled layers */
int q4_enable_prefill_stream(void *handle, int enable) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    if (!enable) {
        e->prefill_stream_enabled = 0;
        awzeal_prefill_db_destroy(&e->prefill_db);
        awzeal_hit_d2d_destroy(&e->prefill_hit_split);
        if (e->d_topk_idx_dst_scratch) { cudaFree(e->d_topk_idx_dst_scratch); e->d_topk_idx_dst_scratch = nullptr; }
        if (e->d_topk_idx_src_scratch) { cudaFree(e->d_topk_idx_src_scratch); e->d_topk_idx_src_scratch = nullptr; }
        return 0;
    }

    size_t max_eg = 0, max_ed = 0;
    int first_spilled = -1;
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        if (!e->L[il].exp_on_gpu && e->L[il].ffn_gate_exps && e->L[il].ffn_up_exps && e->L[il].ffn_down_exps) {
            if (first_spilled < 0) first_spilled = il;
            size_t eg = 0, ed = 0;
            q4_layer_exp_bytes(&e->L[il], &eg, &ed);
            if (eg > max_eg) max_eg = eg;
            if (ed > max_ed) max_ed = ed;
        }
    }
    if (first_spilled < 0 || max_eg == 0 || max_ed == 0) {
        /* Full GPU-resident model: prefill streaming is unnecessary (zero extra VRAM) */
        e->prefill_stream_enabled = 0;
        return 0;
    }

    awzeal_prefill_db_destroy(&e->prefill_db);
    const size_t feat_b[3]  = { max_eg, max_eg, max_ed };
    const size_t stage_b[3] = { (size_t)Q4_N_EXP * max_eg, (size_t)Q4_N_EXP * max_eg, (size_t)Q4_N_EXP * max_ed };
    int rc = awzeal_prefill_db_init_alloc(&e->prefill_db, 3, Q4_N_EXP, feat_b, stage_b);
    if (rc != 0) return rc;
    e->prefill_src_uva = awzeal_ptr_is_device_accessible(e->L[first_spilled].ffn_gate_exps);
    e->prefill_stream_enabled = 1;
    return 0;
}

int q4_set_prefill_hit_cache(
    void *handle,
    void *d_cache_gate, void *d_cache_up, void *d_cache_down,
    const int32_t *const *layer_slot_maps,
    int stable_slot_floor
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    e->prefill_cache_banks[0] = d_cache_gate;
    e->prefill_cache_banks[1] = d_cache_up;
    e->prefill_cache_banks[2] = d_cache_down;
    e->prefill_stable_slot_floor = stable_slot_floor;
    for (int il = 0; il < Q4_N_LAYERS; ++il) {
        e->prefill_slot_maps[il] = layer_slot_maps ? layer_slot_maps[il] : nullptr;
    }
    if (d_cache_gate && d_cache_up && d_cache_down && layer_slot_maps) {
        if (!e->prefill_hit_split.initialized) {
            int rc = awzeal_hit_d2d_init(&e->prefill_hit_split, Q4_N_EXP, /*alloc_device_compact=*/1);
            if (rc != 0) return rc;
        }
        if (!e->d_topk_idx_dst_scratch) {
            if (cudaMalloc(&e->d_topk_idx_dst_scratch, Q4_TOPK * sizeof(int32_t)) != cudaSuccess) return -2;
        }
        if (!e->d_topk_idx_src_scratch) {
            if (cudaMalloc(&e->d_topk_idx_src_scratch, Q4_TOPK * sizeof(int32_t)) != cudaSuccess) return -3;
        }
    }
    return 0;
}

void q4_get_prefill_stream_stats(
    void *handle,
    uint64_t *layers_streamed,
    uint64_t *hit_experts,
    uint64_t *miss_experts,
    uint64_t *batch_bytes,
    uint64_t *kernel_nt_bytes
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return;
    if (layers_streamed) *layers_streamed = e->prefill_db.layers_prefetched;
    if (hit_experts)     *hit_experts     = e->prefill_db.hit_experts_d2d;
    if (miss_experts)    *miss_experts    = e->prefill_db.miss_experts_h2d;
    if (batch_bytes)     *batch_bytes     = e->prefill_db.copy_stats.batch_memcpy_bytes;
    if (kernel_nt_bytes) *kernel_nt_bytes = e->prefill_db.copy_stats.kernel_nt_bytes;
}

} /* extern "C" */
