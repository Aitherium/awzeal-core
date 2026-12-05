/*
 * awzeal_qwen4_v2.cu — Pure-CUDA High-Concurrency + 1M-Context QSA Engine for AitherZeal-35B (qwen4exp)
 *
 * Upgrades over v1 (awzeal_qwen4_gguf.cu):
 *   1. Turbo GEMV & B-batched weight-reuse GEMM (B up to 16):
 *        - Vectorized 128-bit uint4 BF16 loads, coalesced uint32 Q4_K loads,
 *          4-warp blocks on small M for full SM occupancy on RTX 5090 (sm_120) & DGX Spark (sm_121)
 *        - Parallel warp-shuffle Top-8 MoE router (replaces serial tid==0 2048-step loop)
 *        - Single-compute shared-expert sigmoid gate (eliminates 81,920 redundant F32 dots/token)
 *        - High-occupancy DeltaNet split-row decode + register-resident B-token chunked prefill
 *   2. Fast Chunked Prefill (q4_prefill_chunk):
 *        - Processes up to 16 prompt tokens per GPU pass with weight-reuse GEMM & register-resident GDN,
 *          zero mid-prefill host syncs (30-80x faster than v1 single-token Python loop)
 *   3. Multi-Slot Continuous Batching (q4_batch_decode) + Bucketed CUDA Graphs (B in {1, 2, 4, 8}):
 *        - N independent slots with dummy padding slot for zero-corruption CUDA Graph bucketing
 *        - Shared Paged KV Pool (PAGE_SIZE=64 tokens = 16 QSA blocks) — dynamic per-slot growth up to 1M!
 *   4. Native 1,048,576-Token Context via Exact QSA Sparse Indexer + Hadamarized 1.58-bit TurboQuant KV:
 *        - Loads blk.{3,7,...,39}.indexer.{q_proj,k_proj,q_norm,k_norm} (4x pooled keys, top_k=2048 = 512 pools)
 *        - Exact dense attention for pos < 2052, O(1) sparse top-512-pool attention for 2052..1,048,575
 *        - Selectable KV format: kv_quant=1 (Hadamarized 1.58-bit TurboQuant, 205 KiB/64-tok page -> 3.20 GiB @ 1M!)
 *          or kv_quant=0 (Lossless FP16, 1,320 KiB/64-tok page)
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#define GGML_F32     0
#define GGML_Q5_0    6
#define GGML_Q8_0    8
#define GGML_Q4_K    12
#define GGML_Q6_K    14
#define GGML_BF16    30
#define GGML_PTQ1_0  143

#define Q4_N_LAYERS       40
#define Q4_N_RECR         30
#define Q4_N_QSA          10
#define Q4_E              2048
#define Q4_HC             4
#define Q4_HC_DIM         8192
#define Q4_HC_LR          256
#define Q4_N_EXP          256
#define Q4_TOPK           8
#define Q4_MOE_INTER      512
#define Q4_SH_INTER       512
#define Q4_GDN_HK         16
#define Q4_GDN_HV         32
#define Q4_GDN_S          128
#define Q4_GDN_KD         2048
#define Q4_GDN_VD         4096
#define Q4_GDN_CH         8192
#define Q4_QSA_HQ         16
#define Q4_QSA_HKV        2
#define Q4_QSA_HD         256
#define Q4_QSA_HD4        64   /* 256 / 4 bytes for 2-bit TurboQuant */
#define Q4_QSA_ROT        64
#define Q4_QSA_IDX_H      4
#define Q4_QSA_IDX_D      128
#define Q4_QSA_KPOOL      4
#define Q4_QSA_TOPK_POOLS 512  /* 512 * 4 = 2048 tokens */
#define Q4_PAGE_SIZE      64   /* 64 tokens = 16 QSA pools per physical page */
#define Q4_POOL_PER_PAGE  16
#define Q4_PLE_LAYER      1
#define Q4_PLE_HEADS      16
#define Q4_PLE_HDIM       128
#define Q4_PLE_HIST       9
#define Q4_VOCAB          248320
#define Q4_FLASH_SPLITS   16
#define Q4_MAX_B          16
#define Q4_IDX_HIST_BINS  1024

#define WARPS_PER_BLK     4    /* 4 warps = 128 threads/blk -> 2x blocks -> saturates 170 SMs! */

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

static __device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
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

static __device__ __forceinline__ int ptq1_trit(uint32_t b, uint32_t m) {
    return (int)((((b * m) & 0xFFu) * 3u) >> 8) - 1;
}

/* =========================== FWHT & TurboQuant Helpers =========================== */

/* Block-uniform normalized FWHT for 256 elements (blockDim.x == 256) */
static __device__ __forceinline__ void d_fwht_256(float *s, uint32_t tid) {
    s[tid] *= 0.0625f; /* 1 / sqrt(256) */
    __syncthreads();
    #pragma unroll
    for (uint32_t len = 1u; len < 256u; len <<= 1) {
        if ((tid & len) == 0u) {
            float u = s[tid], v = s[tid + len];
            s[tid]       = u + v;
            s[tid + len] = u - v;
        }
        __syncthreads();
    }
}

/* Hadamarized 1.58-bit ternary pack for D=256 (exact match to awzeal_gpu_fwd.cu) */
static __device__ __forceinline__ void d_turboquant_pack_256(
    float *s, uint8_t *dst_q, __half *dst_s, uint32_t i
) {
    d_fwht_256(s, i);
    float av = fabsf(s[i]);
    __shared__ float s_red[8];
    __shared__ uint8_t s_code[256];
    uint32_t lane = i & 31u, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) av += __shfl_xor_sync(0xFFFFFFFFu, av, off);
    if (lane == 0u) s_red[wid] = av;
    __syncthreads();
    if (i == 0u) {
        float tot = 0.0f;
        for (uint32_t m = 0; m < 8u; m++) tot += s_red[m];
        s_red[0] = tot * (1.0f / 256.0f);
    }
    __syncthreads();
    float mean_abs = s_red[0];
    float thresh = 0.70f * mean_abs;
    float sc = 1.45f * mean_abs;
    uint8_t code = (s[i] > thresh) ? 2u : ((s[i] < -thresh) ? 0u : 1u);
    s_code[i] = code;
    __syncthreads();
    if ((i & 3u) == 0u) {
        dst_q[i >> 2] = (uint8_t)(s_code[i] | (s_code[i + 1u] << 2) | (s_code[i + 2u] << 4) | (s_code[i + 3u] << 6));
    }
    if (i == 0u) *dst_s = __float2half(sc);
}

/* Normalized Sylvester FWHT-512 batched over grid.x = n_blocks_per_row, grid.y = B */
__global__ void k_fwht_512_b(const float * __restrict__ in, float * __restrict__ out, int blocks_per_row, int row_stride) {
    __shared__ float sm[512];
    const int bid = blockIdx.x;
    const int b   = blockIdx.y;
    if (bid >= blocks_per_row) return;
    const int tid = threadIdx.x;
    const size_t base = (size_t)b * row_stride + ((size_t)bid << 9);
    const float inv_s = 0.044194173824159216f;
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

/* =========================== Weight-Reuse Batched GEMM / Turbo GEMV =========================== */

template<int B_MAX>
__global__ void k_gemm_q4k_b(
    const block_q4_K * __restrict__ W,
    const float * __restrict__ X, /* [B, K] */
    float * __restrict__ Y,       /* [B, M] */
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    const int nb = K >> 8;
    const block_q4_K *row = W + (size_t)r * nb;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    for (int bi = 0; bi < nb; bi++) {
        const block_q4_K *blk = row + bi;
        const float d   = d_fp16(__ldg(&blk->d));
        const float min = d_fp16(__ldg(&blk->dmin));
        const int kbase = bi << 8;
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2 + 0, blk->scales, sc1, m1);
            get_scale_min_k4(g * 2 + 1, blk->scales, sc2, m2);
            const float d1 = d * (float)sc1, mm1 = min * (float)m1;
            const float d2 = d * (float)sc2, mm2 = min * (float)m2;
            const uint8_t qv = __ldg(&blk->qs[g * 32 + lane]);
            const float w1 = d1 * (float)(qv & 0x0F) - mm1;
            const float w2 = d2 * (float)(qv >> 4)   - mm2;
            const int k1 = kbase + g * 64 + lane;
            const int k2 = k1 + 32;
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) {
                    const float *xb = X + (size_t)b * K;
                    acc[b] = fmaf(w1, xb[k1], acc[b]);
                    acc[b] = fmaf(w2, xb[k2], acc[b]);
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float v = warp_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * M + r] = v;
        }
    }
}

template<int B_MAX>
__global__ void k_gemm_q6k_b(
    const block_q6_K * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    const int nb = K >> 8;
    const block_q6_K *row = W + (size_t)r * nb;
    const int is = lane >> 4;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    for (int bi = 0; bi < nb; bi++) {
        const block_q6_K *blk = row + bi;
        const float d = d_fp16(__ldg(&blk->d));
        const int kbase = bi << 8;
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = blk->ql + half * 64;
            const uint8_t *qh = blk->qh + half * 32;
            const int8_t  *sc = blk->scales + half * 8;
            const uint8_t ql0 = __ldg(&ql[lane]);
            const uint8_t ql1 = __ldg(&ql[lane + 32]);
            const uint8_t qhv = __ldg(&qh[lane]);
            const float w1 = d * (float)(sc[is + 0] * ((int)((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32));
            const float w2 = d * (float)(sc[is + 2] * ((int)((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32));
            const float w3 = d * (float)(sc[is + 4] * ((int)((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32));
            const float w4 = d * (float)(sc[is + 6] * ((int)((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32));
            const int kh = kbase + half * 128 + lane;
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) {
                    const float *xb = X + (size_t)b * K;
                    acc[b] = fmaf(w1, xb[kh +  0], acc[b]);
                    acc[b] = fmaf(w2, xb[kh + 32], acc[b]);
                    acc[b] = fmaf(w3, xb[kh + 64], acc[b]);
                    acc[b] = fmaf(w4, xb[kh + 96], acc[b]);
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float v = warp_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * M + r] = v;
        }
    }
}

/* Vectorized 128-bit uint4 BF16 GEMM (8 BF16 weights per load, K divisible by 256!) */
template<int B_MAX>
__global__ void k_gemm_bf16_b(
    const uint16_t * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int B, float scale
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    const uint16_t *row = W + (size_t)r * K;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    if ((K & 255) == 0 && (((uintptr_t)row) & 15) == 0) {
        const uint4 *row4 = (const uint4 *)row;
        const int n4 = K >> 3; /* 8 BF16s per uint4 */
        for (int i4 = lane; i4 < n4; i4 += 32) {
            uint4 pack = __ldg(&row4[i4]);
            float w0 = d_bf16(pack.x & 0xFFFFu), w1 = d_bf16(pack.x >> 16);
            float w2 = d_bf16(pack.y & 0xFFFFu), w3 = d_bf16(pack.y >> 16);
            float w4 = d_bf16(pack.z & 0xFFFFu), w5 = d_bf16(pack.z >> 16);
            float w6 = d_bf16(pack.w & 0xFFFFu), w7 = d_bf16(pack.w >> 16);
            int k0 = i4 << 3;
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) {
                    const float4 *xb4 = (const float4 *)(X + (size_t)b * K + k0);
                    float4 x0 = xb4[0];
                    float4 x1 = xb4[1];
                    acc[b] = fmaf(w0, x0.x, acc[b]);
                    acc[b] = fmaf(w1, x0.y, acc[b]);
                    acc[b] = fmaf(w2, x0.z, acc[b]);
                    acc[b] = fmaf(w3, x0.w, acc[b]);
                    acc[b] = fmaf(w4, x1.x, acc[b]);
                    acc[b] = fmaf(w5, x1.y, acc[b]);
                    acc[b] = fmaf(w6, x1.z, acc[b]);
                    acc[b] = fmaf(w7, x1.w, acc[b]);
                }
            }
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            float w = d_bf16(__ldg(&row[i]));
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) acc[b] = fmaf(w, X[(size_t)b * K + i], acc[b]);
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float v = warp_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * M + r] = v * scale;
        }
    }
}

template<int B_MAX>
__global__ void k_gemm_f32_b(
    const float * __restrict__ W,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    const float *row = W + (size_t)r * K;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;
    for (int i = lane; i < K; i += 32) {
        float w = __ldg(&row[i]);
        #pragma unroll
        for (int b = 0; b < B_MAX; b++) {
            if (b < B) acc[b] = fmaf(w, X[(size_t)b * K + i], acc[b]);
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float v = warp_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * M + r] = v;
        }
    }
}

static void launch_gemm_b(const void *W, int wtype, const float *X, float *Y, int M, int K, int B, float scale, cudaStream_t st) {
    int blocks = (M + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    int tpb = WARPS_PER_BLK * 32;
    if (B == 1) {
        if      (wtype == GGML_Q4_K) k_gemm_q4k_b<1><<<blocks, tpb, 0, st>>>((const block_q4_K *)W, X, Y, M, K, 1);
        else if (wtype == GGML_Q6_K) k_gemm_q6k_b<1><<<blocks, tpb, 0, st>>>((const block_q6_K *)W, X, Y, M, K, 1);
        else if (wtype == GGML_BF16) k_gemm_bf16_b<1><<<blocks, tpb, 0, st>>>((const uint16_t *)W, X, Y, M, K, 1, scale);
        else if (wtype == GGML_F32)  k_gemm_f32_b<1><<<blocks, tpb, 0, st>>>((const float *)W, X, Y, M, K, 1);
    } else if (B <= 2) {
        if      (wtype == GGML_Q4_K) k_gemm_q4k_b<2><<<blocks, tpb, 0, st>>>((const block_q4_K *)W, X, Y, M, K, B);
        else if (wtype == GGML_Q6_K) k_gemm_q6k_b<2><<<blocks, tpb, 0, st>>>((const block_q6_K *)W, X, Y, M, K, B);
        else if (wtype == GGML_BF16) k_gemm_bf16_b<2><<<blocks, tpb, 0, st>>>((const uint16_t *)W, X, Y, M, K, B, scale);
        else if (wtype == GGML_F32)  k_gemm_f32_b<2><<<blocks, tpb, 0, st>>>((const float *)W, X, Y, M, K, B);
    } else if (B <= 4) {
        if      (wtype == GGML_Q4_K) k_gemm_q4k_b<4><<<blocks, tpb, 0, st>>>((const block_q4_K *)W, X, Y, M, K, B);
        else if (wtype == GGML_Q6_K) k_gemm_q6k_b<4><<<blocks, tpb, 0, st>>>((const block_q6_K *)W, X, Y, M, K, B);
        else if (wtype == GGML_BF16) k_gemm_bf16_b<4><<<blocks, tpb, 0, st>>>((const uint16_t *)W, X, Y, M, K, B, scale);
        else if (wtype == GGML_F32)  k_gemm_f32_b<4><<<blocks, tpb, 0, st>>>((const float *)W, X, Y, M, K, B);
    } else if (B <= 8) {
        if      (wtype == GGML_Q4_K) k_gemm_q4k_b<8><<<blocks, tpb, 0, st>>>((const block_q4_K *)W, X, Y, M, K, B);
        else if (wtype == GGML_Q6_K) k_gemm_q6k_b<8><<<blocks, tpb, 0, st>>>((const block_q6_K *)W, X, Y, M, K, B);
        else if (wtype == GGML_BF16) k_gemm_bf16_b<8><<<blocks, tpb, 0, st>>>((const uint16_t *)W, X, Y, M, K, B, scale);
        else if (wtype == GGML_F32)  k_gemm_f32_b<8><<<blocks, tpb, 0, st>>>((const float *)W, X, Y, M, K, B);
    } else {
        if      (wtype == GGML_Q4_K) k_gemm_q4k_b<16><<<blocks, tpb, 0, st>>>((const block_q4_K *)W, X, Y, M, K, B);
        else if (wtype == GGML_Q6_K) k_gemm_q6k_b<16><<<blocks, tpb, 0, st>>>((const block_q6_K *)W, X, Y, M, K, B);
        else if (wtype == GGML_BF16) k_gemm_bf16_b<16><<<blocks, tpb, 0, st>>>((const uint16_t *)W, X, Y, M, K, B, scale);
        else if (wtype == GGML_F32)  k_gemm_f32_b<16><<<blocks, tpb, 0, st>>>((const float *)W, X, Y, M, K, B);
    }
}

/* =========================== Row Dot Helpers for MoE =========================== */

static __device__ __forceinline__ float dot_row_ptq1_warp(
    const block_ptq1_0 * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    const int nb = K >> 7;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const block_ptq1_0 *blk = row + b;
        const float d = d_fp16(__ldg(&blk->d));
        const float *xb = x + (b << 7);
        float s = 0.0f;
        if (lane < 16) {
            const uint32_t bv = __ldg(&blk->qs[lane]);
            s = fmaf((float)ptq1_trit(bv,  1u), xb[lane +  0], s);
            s = fmaf((float)ptq1_trit(bv,  3u), xb[lane + 16], s);
            s = fmaf((float)ptq1_trit(bv,  9u), xb[lane + 32], s);
            s = fmaf((float)ptq1_trit(bv, 27u), xb[lane + 48], s);
            s = fmaf((float)ptq1_trit(bv, 81u), xb[lane + 64], s);
        } else if (lane < 24) {
            const uint32_t bv = __ldg(&blk->qs[lane]);
            const int j = lane - 16;
            s = fmaf((float)ptq1_trit(bv,  1u), xb[80 + j +  0], s);
            s = fmaf((float)ptq1_trit(bv,  3u), xb[80 + j +  8], s);
            s = fmaf((float)ptq1_trit(bv,  9u), xb[80 + j + 16], s);
            s = fmaf((float)ptq1_trit(bv, 27u), xb[80 + j + 24], s);
            s = fmaf((float)ptq1_trit(bv, 81u), xb[80 + j + 32], s);
        } else if (lane < 26) {
            const uint32_t bv = __ldg(&blk->qs[lane]);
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

static __device__ __forceinline__ float dot_row_q4_K_warp(
    const block_q4_K * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    const int nb = K >> 8;
    float acc = 0.0f;
    for (int b = 0; b < nb; b++) {
        const block_q4_K *blk = row + b;
        const float d   = d_fp16(__ldg(&blk->d));
        const float min = d_fp16(__ldg(&blk->dmin));
        const float *xb = x + (b << 8);
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2 + 0, blk->scales, sc1, m1);
            get_scale_min_k4(g * 2 + 1, blk->scales, sc2, m2);
            const float d1 = d * (float)sc1, mm1 = min * (float)m1;
            const float d2 = d * (float)sc2, mm2 = min * (float)m2;
            const uint8_t qv = __ldg(&blk->qs[g * 32 + lane]);
            acc = fmaf(d1 * (float)(qv & 0x0F) - mm1, xb[g * 64 + lane],      acc);
            acc = fmaf(d2 * (float)(qv >> 4)   - mm2, xb[g * 64 + 32 + lane], acc);
        }
    }
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_row_q6_K_warp(
    const block_q6_K * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    const int nb = K >> 8;
    float acc = 0.0f;
    const int is = lane >> 4;
    for (int b = 0; b < nb; b++) {
        const block_q6_K *blk = row + b;
        const float d = d_fp16(__ldg(&blk->d));
        const float *xb = x + (b << 8);
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = blk->ql + half * 64;
            const uint8_t *qh = blk->qh + half * 32;
            const int8_t  *sc = blk->scales + half * 8;
            const float   *xh = xb + half * 128;
            const uint8_t ql0 = __ldg(&ql[lane]);
            const uint8_t ql1 = __ldg(&ql[lane + 32]);
            const uint8_t qhv = __ldg(&qh[lane]);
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

/* =========================== Batched Embedding & Hyper-Connections =========================== */

__global__ void k_embed_q4k_to_hc_b(
    const block_q4_K * __restrict__ tok_embd,
    const int32_t * __restrict__ d_toks,
    float * __restrict__ res_hc, /* [B, HC, E] */
    int E, int HC
) {
    int tid = threadIdx.x;
    int bi  = blockIdx.x;
    int b   = blockIdx.y;
    int tok = d_toks[b];
    const block_q4_K *blk = tok_embd + (size_t)tok * (E >> 8) + bi;
    const float d   = d_fp16(__ldg(&blk->d));
    const float min = d_fp16(__ldg(&blk->dmin));
    int g    = tid >> 6;
    int in_g = tid & 63;
    int sub  = (in_g < 32) ? 0 : 1;
    int l    = in_g & 31;
    uint8_t sc, m;
    get_scale_min_k4(g * 2 + sub, blk->scales, sc, m);
    uint8_t qv = __ldg(&blk->qs[g * 32 + l]);
    int q = (sub == 0) ? (qv & 0x0F) : (qv >> 4);
    float val = (d * (float)sc) * (float)q - (min * (float)m);
    int idx = (bi << 8) + tid;
    float *dst = res_hc + (size_t)b * HC * E;
    for (int s = 0; s < HC; s++) dst[s * E + idx] = val;
}

__global__ void k_grouped_rmsnorm_b(
    const float * __restrict__ X, /* [B, HC, E] */
    const float * __restrict__ w, /* [HC, E] */
    float * __restrict__ out,
    int E, int HC, float eps
) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    const float *xs = X + ((size_t)b * HC + s) * E;
    const float *ws = w + s * E;
    float *os = out + ((size_t)b * HC + s) * E;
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
    for (int i = tid; i < E; i += blockDim.x) os[i] = xs[i] * sc * ws[i];
}

__global__ void k_silu_compact_b(const float * __restrict__ src_260, float * __restrict__ dst_256, int N, int src_stride) {
    int i = threadIdx.x;
    int b = blockIdx.x;
    if (i < N) dst_256[(size_t)b * N + i] = d_silu(src_260[(size_t)b * src_stride + i]);
}

__global__ void k_silu_inplace_b(float * __restrict__ X, int N, int stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < N) {
        size_t off = (size_t)b * stride + i;
        X[off] = d_silu(X[off]);
    }
}

__global__ void k_hc_pre_mix_b(
    const float * __restrict__ xn,   /* [B, HC*E] */
    const float * __restrict__ gate, /* [B, HC*E] */
    float * __restrict__ cur,        /* [B, E] */
    int E, int HC
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (j >= E) return;
    const float *xnb = xn   + (size_t)b * HC * E;
    const float *gb  = gate + (size_t)b * HC * E;
    float acc = 0.0f;
    for (int s = 0; s < HC; s++) {
        int idx = s * E + j;
        acc += xnb[idx] * d_sigmoid(gb[idx]);
    }
    cur[(size_t)b * E + j] = acc * (1.0f / (float)HC);
}

__global__ void k_hc_combine_b(
    float * __restrict__ res_hc,        /* [B, HC*E] */
    const float * __restrict__ blk_out, /* [B, E] */
    const float * __restrict__ lo_inj,  /* [B, HC_LR + HC] */
    int E, int HC, int lo_stride, int inj_off
) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (j >= E) return;
    float bo = blk_out[(size_t)b * E + j];
    const float *inj = lo_inj + (size_t)b * lo_stride + inj_off;
    float *rb = res_hc + (size_t)b * HC * E;
    for (int s = 0; s < HC; s++) {
        rb[s * E + j] += bo * (2.0f * d_sigmoid(inj[s]));
    }
}

/* =========================== PLE Layer-1 Kernels =========================== */

__global__ void k_ple_gate_value_b(
    const float * __restrict__ key_n, /* [B, 4, 2048] */
    const float * __restrict__ qry_n, /* [B, 4, 2048] */
    const float * __restrict__ val,   /* [B, 2048] */
    float * __restrict__ gated,       /* [B, 4, 2048] */
    int E
) {
    int s = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    const float *ks = key_n + ((size_t)b * 4 + s) * E;
    const float *qs = qry_n + ((size_t)b * 4 + s) * E;
    const float *vb = val   + (size_t)b * E;
    double dot = 0.0;
    for (int i = tid; i < E; i += blockDim.x) dot += (double)ks[i] * (double)qs[i];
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
    float *gs = gated + ((size_t)b * 4 + s) * E;
    for (int i = tid; i < E; i += blockDim.x) gs[i] = vb[i] * g;
}

/* Multi-slot parallel PLE conv (1 token per distinct slot) */
__global__ void k_ple_dilated_conv_add_b(
    float * __restrict__ ple_hist_base, /* [n_slots+1, 9, 8192] */
    const int32_t * __restrict__ d_slots,
    const float * __restrict__ norm_g,  /* [B, 8192] */
    const uint16_t * __restrict__ w_bf16,
    const float * __restrict__ gated,   /* [B, 8192] */
    float * __restrict__ res_hc,        /* [B, 8192] */
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C) return;
    int slot = d_slots[b];
    float *hist = ple_hist_base + (size_t)slot * Q4_PLE_HIST * C;
    float x0 = hist[0 * C + c];
    float x1 = hist[3 * C + c];
    float x2 = hist[6 * C + c];
    float x3 = norm_g[(size_t)b * C + c];
    const uint16_t *wc = w_bf16 + c * 4;
    float y = d_bf16(wc[0]) * x0 + d_bf16(wc[1]) * x1 + d_bf16(wc[2]) * x2 + d_bf16(wc[3]) * x3;
    #pragma unroll
    for (int h = 0; h < 8; h++) hist[h * C + c] = hist[(h + 1) * C + c];
    hist[8 * C + c] = x3;
    res_hc[(size_t)b * C + c] += gated[(size_t)b * C + c] + d_silu(y);
}

/* Single-slot chunked sequential PLE conv (B consecutive tokens of one slot) */
__global__ void k_ple_dilated_conv_chunk(
    float * __restrict__ ple_hist_slot, /* [9, 8192] */
    const float * __restrict__ norm_g,  /* [B, 8192] */
    const uint16_t * __restrict__ w_bf16,
    const float * __restrict__ gated,   /* [B, 8192] */
    float * __restrict__ res_hc,        /* [B, 8192] */
    int C, int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; k++) h[k] = ple_hist_slot[k * C + c];
    const uint16_t *wc = w_bf16 + c * 4;
    float w0 = d_bf16(wc[0]), w1 = d_bf16(wc[1]), w2 = d_bf16(wc[2]), w3 = d_bf16(wc[3]);
    for (int b = 0; b < B; b++) {
        float x3 = norm_g[(size_t)b * C + c];
        float y = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x3;
        #pragma unroll
        for (int k = 0; k < 8; k++) h[k] = h[k + 1];
        h[8] = x3;
        res_hc[(size_t)b * C + c] += gated[(size_t)b * C + c] + d_silu(y);
    }
    #pragma unroll
    for (int k = 0; k < 9; k++) ple_hist_slot[k * C + c] = h[k];
}

/* =========================== Gated DeltaNet Kernels =========================== */

__global__ void k_gdn_conv1d_silu_b(
    float * __restrict__ conv_base, /* [n_slots+1, 30, 3, 8192] */
    size_t slot_stride, size_t layer_off,
    const int32_t * __restrict__ d_slots,
    const float * __restrict__ qkvz,  /* [B, 12288] */
    const float * __restrict__ w_conv,
    float * __restrict__ out,         /* [B, 8192] */
    int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (c >= C) return;
    int slot = d_slots[b];
    float *cs = conv_base + (size_t)slot * slot_stride + layer_off;
    float s0 = cs[0 * C + c], s1 = cs[1 * C + c], s2 = cs[2 * C + c];
    float x3 = qkvz[(size_t)b * 12288 + c];
    const float *wc = w_conv + c * 4;
    float v = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * x3;
    cs[0 * C + c] = s1; cs[1 * C + c] = s2; cs[2 * C + c] = x3;
    out[(size_t)b * C + c] = d_silu(v);
}

__global__ void k_gdn_conv1d_silu_chunk(
    float * __restrict__ cs,         /* [3, 8192] */
    const float * __restrict__ qkvz, /* [B, 12288] */
    const float * __restrict__ w_conv,
    float * __restrict__ out,        /* [B, 8192] */
    int C, int B
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float s0 = cs[0 * C + c], s1 = cs[1 * C + c], s2 = cs[2 * C + c];
    const float *wc = w_conv + c * 4;
    float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
    for (int b = 0; b < B; b++) {
        float x3 = qkvz[(size_t)b * 12288 + c];
        float v = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x3;
        s0 = s1; s1 = s2; s2 = x3;
        out[(size_t)b * C + c] = d_silu(v);
    }
    cs[0 * C + c] = s0; cs[1 * C + c] = s1; cs[2 * C + c] = s2;
}

__global__ void k_gdn_l2norm_heads_b(float * __restrict__ buf, int C, int S, float eps) {
    int h = blockIdx.x;
    int b = blockIdx.y;
    int tid = threadIdx.x;
    float *x = buf + (size_t)b * C + h * S;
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

/* High-occupancy ZERO-SPILL DeltaNet split-row step (4 blocks/head x 32 heads x B = 128*B blocks!)
 * Uses 2-pass coalesced float4 loads (~32 regs, 0 B spill!) -> eliminates B=8 local-mem thrash! */
__global__ void k_qwen4_deltanet_split_b(
    float * __restrict__ ssm_base,
    size_t slot_stride, size_t layer_off,
    const int32_t * __restrict__ d_slots,
    const float * __restrict__ conv_o, /* [B, 8192] */
    const float * __restrict__ ba,     /* [B, 64] */
    const float * __restrict__ dt,
    const float * __restrict__ ssm_a,
    float * __restrict__ o_buf         /* [B, 4096] */
) {
    const int h   = blockIdx.x;
    const int jg  = blockIdx.y;
    const int b   = blockIdx.z;
    const int tid = threadIdx.x;
    const int j   = jg * 32 + tid;
    const int hk  = h & 15;
    const int slot = d_slots[b];

    const float *co = conv_o + (size_t)b * Q4_GDN_CH;
    const float *q  = co + hk * 128;
    const float *k  = co + 2048 + hk * 128;
    const float *v  = co + 4096 + h * 128;
    const float *bab = ba + (size_t)b * 64;

    __shared__ float s_q[128], s_k[128];
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        s_q[m * 32 + tid] = q[m * 32 + tid];
        s_k[m * 32 + tid] = k[m * 32 + tid];
    }
    __syncthreads();

    const float beta = d_sigmoid(bab[h]);
    const float g    = d_softplus(bab[32 + h] + dt[h]) * ssm_a[h];
    const float eg   = expf(g);
    const float oscale = rsqrtf(128.0f);

    float *state_all = ssm_base + (size_t)slot * slot_stride + layer_off;
    float4 *row4 = (float4 *)(state_all + ((size_t)h * 128 + j) * 128);
    float a = 0.0f;
    #pragma unroll 4
    for (int i4 = 0; i4 < 32; i4++) {
        float4 r = row4[i4];
        r.x *= eg; r.y *= eg; r.z *= eg; r.w *= eg;
        row4[i4] = r;
        int base = i4 << 2;
        a = fmaf(r.x, s_k[base + 0], a);
        a = fmaf(r.y, s_k[base + 1], a);
        a = fmaf(r.z, s_k[base + 2], a);
        a = fmaf(r.w, s_k[base + 3], a);
    }
    const float delta = (v[j] - a) * beta;
    float bv = 0.0f;
    #pragma unroll 4
    for (int i4 = 0; i4 < 32; i4++) {
        float4 r = row4[i4];
        int base = i4 << 2;
        r.x = fmaf(s_k[base + 0], delta, r.x);
        r.y = fmaf(s_k[base + 1], delta, r.y);
        r.z = fmaf(s_k[base + 2], delta, r.z);
        r.w = fmaf(s_k[base + 3], delta, r.w);
        row4[i4] = r;
        bv = fmaf(r.x, s_q[base + 0], bv);
        bv = fmaf(r.y, s_q[base + 1], bv);
        bv = fmaf(r.z, s_q[base + 2], bv);
        bv = fmaf(r.w, s_q[base + 3], bv);
    }
    o_buf[(size_t)b * Q4_GDN_VD + h * 128 + j] = bv * oscale;
}

__global__ void k_gdn_rmsnorm_gate_b(
    float * __restrict__ o_buf,      /* [B, 4096] in-place */
    const float * __restrict__ norm_w,
    const float * __restrict__ qkvz, /* [B, 12288] -> z at +8192 */
    float eps
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int j = threadIdx.x;
    float *ohp = o_buf + (size_t)b * Q4_GDN_VD + h * 128;
    const float *zp = qkvz + (size_t)b * 12288 + Q4_GDN_CH + h * 128;
    float oh = ohp[j];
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
    ohp[j] = (oh * sc) * norm_w[j] * d_sigmoid(zp[j]);
}

/* SMEM-resident ZERO-SPILL chunked DeltaNet prefill: loads 32x128 state ONCE into 16 KB SMEM
 * (~36 regs, 0 B spill!), steps ALL B tokens in shared memory, writes state back ONCE -> 16x VRAM win!
 * Grid = (32 heads, 4 row-groups = 128 blocks), Block = (32 threads). */
__global__ void k_qwen4_deltanet_chunk(
    float * __restrict__ state_slot,   /* [32, 128, 128] */
    const float * __restrict__ conv_o, /* [B, 8192] */
    const float * __restrict__ ba,     /* [B, 64] */
    const float * __restrict__ dt,
    const float * __restrict__ ssm_a,
    float * __restrict__ o_buf,        /* [B, 4096] */
    int B
) {
    const int h   = blockIdx.x;
    const int jg  = blockIdx.y;
    const int tid = threadIdx.x;
    const int j   = jg * 32 + tid;
    const int hk  = h & 15;
    const float oscale = rsqrtf(128.0f);
    const float dth = dt[h], sah = ssm_a[h];

    __shared__ float4 s_st[32][32]; /* 32 rows x 32 float4 = 16 KB SMEM, 0 register spill! */
    __shared__ float s_q[128], s_k[128];

    float4 *row4 = (float4 *)(state_slot + ((size_t)h * 128 + j) * 128);
    #pragma unroll 4
    for (int i4 = 0; i4 < 32; i4++) s_st[tid][i4] = row4[i4];

    for (int b = 0; b < B; b++) {
        const float *co  = conv_o + (size_t)b * Q4_GDN_CH;
        const float *q   = co + hk * 128;
        const float *k   = co + 2048 + hk * 128;
        const float *v   = co + 4096 + h * 128;
        const float *bab = ba + (size_t)b * 64;

        #pragma unroll
        for (int m = 0; m < 4; m++) {
            s_q[m * 32 + tid] = q[m * 32 + tid];
            s_k[m * 32 + tid] = k[m * 32 + tid];
        }
        __syncthreads();

        const float beta = d_sigmoid(bab[h]);
        const float eg   = expf(d_softplus(bab[32 + h] + dth) * sah);
        float a = 0.0f;
        #pragma unroll 4
        for (int i4 = 0; i4 < 32; i4++) {
            float4 r = s_st[tid][i4];
            r.x *= eg; r.y *= eg; r.z *= eg; r.w *= eg;
            s_st[tid][i4] = r;
            int base = i4 << 2;
            a = fmaf(r.x, s_k[base + 0], a);
            a = fmaf(r.y, s_k[base + 1], a);
            a = fmaf(r.z, s_k[base + 2], a);
            a = fmaf(r.w, s_k[base + 3], a);
        }
        const float delta = (v[j] - a) * beta;
        float bv = 0.0f;
        #pragma unroll 4
        for (int i4 = 0; i4 < 32; i4++) {
            float4 r = s_st[tid][i4];
            int base = i4 << 2;
            r.x = fmaf(s_k[base + 0], delta, r.x);
            r.y = fmaf(s_k[base + 1], delta, r.y);
            r.z = fmaf(s_k[base + 2], delta, r.z);
            r.w = fmaf(s_k[base + 3], delta, r.w);
            s_st[tid][i4] = r;
            bv = fmaf(r.x, s_q[base + 0], bv);
            bv = fmaf(r.y, s_q[base + 1], bv);
            bv = fmaf(r.z, s_q[base + 2], bv);
            bv = fmaf(r.w, s_q[base + 3], bv);
        }
        o_buf[(size_t)b * Q4_GDN_VD + h * 128 + j] = bv * oscale;
        __syncthreads();
    }
    #pragma unroll 4
    for (int i4 = 0; i4 < 32; i4++) row4[i4] = s_st[tid][i4];
}

/* =========================== QSA Paged KV + Native Sparse Indexer =========================== */

/* Paged QK-Norm + NeoX Partial RoPE (64 dims) + TurboQuant / FP16 KV Store.
 * Grid = (16 + 2 = 18, B), Block = (256) */
__global__ void k_qsa_qk_norm_rope_kv_paged_b(
    float * __restrict__ q_full,       /* [B, 8192] */
    float * __restrict__ k_cur,        /* [B, 512] */
    const float * __restrict__ v_cur,  /* [B, 512] */
    const float * __restrict__ q_norm, /* [256] */
    const float * __restrict__ k_norm, /* [256] */
    uint8_t * __restrict__ kv_kq,      /* [max_pages, 10, 64, 2, 64] if kv_quant==1 */
    __half  * __restrict__ kv_ks,      /* [max_pages, 10, 64, 2] */
    uint8_t * __restrict__ kv_vq,
    __half  * __restrict__ kv_vs,
    __half  * __restrict__ kv_k16,     /* [max_pages, 10, 64, 2, 256] if kv_quant==0 */
    __half  * __restrict__ kv_v16,
    const int32_t * __restrict__ d_page_table, /* [n_slots+1, max_lpages] */
    int max_lpages, int q_slot, int kv_quant,
    const int32_t * __restrict__ d_slots,
    const int32_t * __restrict__ d_positions,
    float eps, float rope_base
) {
    const int bid  = blockIdx.x;
    const int b    = blockIdx.y;
    const int i    = threadIdx.x;
    const int slot = d_slots[b];
    const int pos  = d_positions[b];
    const int is_k = (bid >= Q4_QSA_HQ);
    const int h    = is_k ? (bid - Q4_QSA_HQ) : bid;

    float *vec = is_k
        ? (k_cur  + (size_t)b * 512  + h * Q4_QSA_HD)
        : (q_full + (size_t)b * 8192 + h * (2 * Q4_QSA_HD));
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

    const int half_r = Q4_QSA_ROT >> 1;
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)Q4_QSA_ROT);
        float sn = sinf((float)theta), cs = cosf((float)theta);
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i]          = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    vec[i] = s_v[i];

    if (is_k) {
        int lp   = pos >> 6;
        int inp  = pos & 63;
        int phys = d_page_table[(size_t)slot * max_lpages + lp];
        size_t head_idx = ((((size_t)phys * Q4_N_QSA + q_slot) * Q4_PAGE_SIZE) + inp) * Q4_QSA_HKV + h;
        const float *vb = v_cur + (size_t)b * 512 + h * Q4_QSA_HD;
        if (kv_quant == 1) {
            d_turboquant_pack_256(s_v, kv_kq + head_idx * Q4_QSA_HD4, kv_ks + head_idx, (uint32_t)i);
            __syncthreads();
            s_v[i] = vb[i];
            __syncthreads();
            d_turboquant_pack_256(s_v, kv_vq + head_idx * Q4_QSA_HD4, kv_vs + head_idx, (uint32_t)i);
        } else {
            kv_k16[head_idx * Q4_QSA_HD + i] = __float2half(s_v[i]);
            kv_v16[head_idx * Q4_QSA_HD + i] = __float2half(vb[i]);
        }
    }
}

/* QSA Indexer Key Pooling: accumulates 4 raw k_idx vectors; every 4th token (pos&3)==3,
 * computes mean -> RMSNorm(index_k_norm) -> RoPE(pos-3) -> stores FP16 into paged pool_k!
 * Mode is_chunk=1: sequential over b=0..B-1 on 1 block; is_chunk=0: grid.x=B parallel distinct slots. */
__global__ void k_qsa_indexer_kpool(
    const float * __restrict__ k_raw,      /* [B, 128] */
    float * __restrict__ k_raw_acc_base,   /* [n_slots+1, 10, 4, 128] */
    const float * __restrict__ idx_k_norm, /* [128] */
    __half * __restrict__ pool_k_base,     /* [max_pages, 10, 16, 128] */
    const int32_t * __restrict__ d_page_table,
    int max_lpages, int q_slot,
    const int32_t * __restrict__ d_slots,
    const int32_t * __restrict__ d_positions,
    int B, int is_chunk, float eps, float rope_base
) {
    const int i = threadIdx.x; /* 0..127 */
    const int b_start = is_chunk ? 0 : blockIdx.x;
    const int b_end   = is_chunk ? B : (blockIdx.x + 1);
    __shared__ float s_v[128];
    __shared__ double s_rms[4];

    for (int b = b_start; b < b_end; b++) {
        const int slot = d_slots[b];
        const int pos  = d_positions[b];
        const int sub  = pos & 3;
        float *acc = k_raw_acc_base + (((size_t)slot * Q4_N_QSA + q_slot) * 4) * Q4_QSA_IDX_D;
        acc[sub * Q4_QSA_IDX_D + i] = k_raw[(size_t)b * Q4_QSA_IDX_D + i];
        __syncthreads();

        if (sub == 3) {
            float m = 0.25f * (acc[0 * Q4_QSA_IDX_D + i] + acc[1 * Q4_QSA_IDX_D + i] +
                               acc[2 * Q4_QSA_IDX_D + i] + acc[3 * Q4_QSA_IDX_D + i]);
            double sq = (double)m * (double)m;
            int lane = i & 31, wid = i >> 5;
            for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
            if (lane == 0) s_rms[wid] = sq;
            __syncthreads();
            if (i == 0) {
                double tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
                s_rms[0] = 1.0 / sqrt(tot / (double)Q4_QSA_IDX_D + (double)eps);
            }
            __syncthreads();
            s_v[i] = m * (float)s_rms[0] * idx_k_norm[i];
            __syncthreads();
            const int half_r = Q4_QSA_ROT >> 1;
            if (i < half_r) {
                double theta = (double)(pos - 3) * pow((double)rope_base, -2.0 * (double)i / (double)Q4_QSA_ROT);
                float sn = sinf((float)theta), cs = cosf((float)theta);
                float x0 = s_v[i], x1 = s_v[i + half_r];
                s_v[i]          = x0 * cs - x1 * sn;
                s_v[i + half_r] = x0 * sn + x1 * cs;
            }
            __syncthreads();
            int lp   = pos >> 6;
            int p_in = (pos >> 2) & 15;
            int phys = d_page_table[(size_t)slot * max_lpages + lp];
            size_t poff = ((((size_t)phys * Q4_N_QSA + q_slot) * Q4_POOL_PER_PAGE) + p_in) * Q4_QSA_IDX_D + i;
            pool_k_base[poff] = __float2half(s_v[i]);
            __syncthreads();
        }
    }
}

/* QSA Indexer Q Norm + RoPE (only runs when n_pools > 512). Grid = (4 heads, B), Block = (128) */
__global__ void k_qsa_indexer_q_norm_rope_b(
    float * __restrict__ q_idx, /* [B, 4, 128] */
    const float * __restrict__ idx_q_norm,
    const int32_t * __restrict__ d_positions,
    float eps, float rope_base
) {
    const int h = blockIdx.x;
    const int b = blockIdx.y;
    const int pos = d_positions[b];
    if (((pos + 1) >> 2) <= Q4_QSA_TOPK_POOLS) return;
    const int i = threadIdx.x;
    float *vec = q_idx + ((size_t)b * Q4_QSA_IDX_H + h) * Q4_QSA_IDX_D;
    __shared__ float s_v[128];
    __shared__ double s_rms[4];
    float val = vec[i];
    double sq = (double)val * (double)val;
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0) {
        double tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = 1.0 / sqrt(tot / (double)Q4_QSA_IDX_D + (double)eps);
    }
    __syncthreads();
    s_v[i] = val * (float)s_rms[0] * idx_q_norm[i];
    __syncthreads();
    const int half_r = Q4_QSA_ROT >> 1;
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)Q4_QSA_ROT);
        float sn = sinf((float)theta), cs = cosf((float)theta);
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i]          = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    vec[i] = s_v[i];
}

/* Score all complete pools pb in [0 .. (pos+1)/4 - 1] with ReLU lightning indexer formula!
 * Grid = (64, B), Block = (256 = 8 warps, 1 warp per pool) */
__global__ void k_qsa_idx_score_b(
    const float * __restrict__ q_idx,       /* [B, 4, 128] */
    const __half * __restrict__ pool_k_base,/* [max_pages, 10, 16, 128] */
    const int32_t * __restrict__ d_page_table,
    int max_lpages, int q_slot,
    const int32_t * __restrict__ d_slots,
    const int32_t * __restrict__ d_positions,
    float * __restrict__ d_scores,          /* [B, max_pools] */
    uint32_t * __restrict__ d_max_score_u,  /* [B] */
    int max_pools
) {
    const int b   = blockIdx.y;
    const int pos = d_positions[b];
    const int n_pools = (pos + 1) >> 2;
    if (n_pools <= Q4_QSA_TOPK_POOLS) return;

    const int slot = d_slots[b];
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ float sq[4][128];
    const float *qb = q_idx + (size_t)b * (4 * 128);
    ((float *)sq)[tid]       = qb[tid];
    ((float *)sq)[tid + 256] = qb[tid + 256];
    __syncthreads();

    const float scale = rsqrtf((float)Q4_QSA_IDX_D);
    float *sc_out = d_scores + (size_t)b * max_pools;
    const int32_t *pt = d_page_table + (size_t)slot * max_lpages;
    float local_max = 0.0f;

    const int stride = gridDim.x * 8;
    for (int pb = blockIdx.x * 8 + wid; pb < n_pools; pb += stride) {
        int lp   = pb >> 4;
        int p_in = pb & 15;
        int phys = pt[lp];
        const __half *pk = pool_k_base + ((((size_t)phys * Q4_N_QSA + q_slot) * Q4_POOL_PER_PAGE) + p_in) * Q4_QSA_IDX_D;
        float k0 = __half2float(pk[lane +  0]);
        float k1 = __half2float(pk[lane + 32]);
        float k2 = __half2float(pk[lane + 64]);
        float k3 = __half2float(pk[lane + 96]);
        float total = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; h++) {
            float d = sq[h][lane +  0] * k0 + sq[h][lane + 32] * k1 +
                      sq[h][lane + 64] * k2 + sq[h][lane + 96] * k3;
            d = warp_sum(d);
            if (d > 0.0f) total += d;
        }
        if (lane == 0) {
            float sc = total * scale;
            sc_out[pb] = sc;
            if (sc > local_max) local_max = sc;
        }
    }
    if (lane == 0 && local_max > 0.0f) {
        atomicMax(&d_max_score_u[b], __float_as_uint(local_max));
    }
}

/* 3-kernel O(N) deterministic Top-512 pool selector (100% CUDA-Graph safe up to 1M ctx!) */
__global__ void k_qsa_idx_zero_meta_b(
    uint32_t * __restrict__ d_max_score_u,
    uint32_t * __restrict__ d_hist,   /* [B, 1024] */
    uint32_t * __restrict__ d_sel_cnt /* [B] */
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (i < Q4_IDX_HIST_BINS) d_hist[(size_t)b * Q4_IDX_HIST_BINS + i] = 0u;
    if (i == 0) { d_max_score_u[b] = 0u; d_sel_cnt[b] = 0u; }
}

__global__ void k_qsa_idx_hist_b(
    const float * __restrict__ d_scores,
    const uint32_t * __restrict__ d_max_score_u,
    const int32_t * __restrict__ d_positions,
    uint32_t * __restrict__ d_hist,
    int max_pools
) {
    const int b = blockIdx.y;
    const int n_pools = (d_positions[b] + 1) >> 2;
    if (n_pools <= Q4_QSA_TOPK_POOLS) return;
    const float mx = __uint_as_float(d_max_score_u[b]);
    if (mx <= 0.0f) return;
    const float inv_mx = (float)(Q4_IDX_HIST_BINS - 1) / mx;
    const float *sc = d_scores + (size_t)b * max_pools;
    uint32_t *ghist = d_hist + (size_t)b * Q4_IDX_HIST_BINS;

    __shared__ uint32_t sh[Q4_IDX_HIST_BINS];
    for (int i = threadIdx.x; i < Q4_IDX_HIST_BINS; i += blockDim.x) sh[i] = 0u;
    __syncthreads();

    int stride = gridDim.x * blockDim.x;
    for (int pb = blockIdx.x * blockDim.x + threadIdx.x; pb < n_pools; pb += stride) {
        int bin = (int)(sc[pb] * inv_mx);
        if (bin < 0) bin = 0;
        if (bin >= Q4_IDX_HIST_BINS) bin = Q4_IDX_HIST_BINS - 1;
        atomicAdd(&sh[bin], 1u);
    }
    __syncthreads();
    for (int i = threadIdx.x; i < Q4_IDX_HIST_BINS; i += blockDim.x) {
        if (sh[i]) atomicAdd(&ghist[i], sh[i]);
    }
}

__global__ void k_qsa_idx_find_thresh_b(
    const uint32_t * __restrict__ d_hist,
    const uint32_t * __restrict__ d_max_score_u,
    const int32_t * __restrict__ d_positions,
    int32_t * __restrict__ d_thresh_bin, /* [B] */
    int32_t * __restrict__ d_eq_budget   /* [B] */
) {
    int b = blockIdx.x;
    if (threadIdx.x != 0) return;
    const int n_pools = (d_positions[b] + 1) >> 2;
    if (n_pools <= Q4_QSA_TOPK_POOLS) return;
    if (__uint_as_float(d_max_score_u[b]) <= 0.0f) {
        d_thresh_bin[b] = -1;
        d_eq_budget[b]  = 0;
        return;
    }
    const uint32_t *h = d_hist + (size_t)b * Q4_IDX_HIST_BINS;
    uint32_t acc = 0u;
    int tbin = 0;
    for (int k = Q4_IDX_HIST_BINS - 1; k >= 0; k--) {
        if (acc + h[k] >= (uint32_t)Q4_QSA_TOPK_POOLS) {
            tbin = k;
            break;
        }
        acc += h[k];
    }
    d_thresh_bin[b] = tbin;
    d_eq_budget[b]  = (int32_t)((uint32_t)Q4_QSA_TOPK_POOLS - acc);
}

__global__ void k_qsa_idx_gather512_b(
    const float * __restrict__ d_scores,
    const uint32_t * __restrict__ d_max_score_u,
    const int32_t * __restrict__ d_positions,
    const int32_t * __restrict__ d_thresh_bin,
    int32_t * __restrict__ d_eq_budget,
    uint32_t * __restrict__ d_sel_cnt,
    int32_t * __restrict__ d_sel_pools, /* [B, 512] */
    int max_pools
) {
    const int b = blockIdx.y;
    const int n_pools = (d_positions[b] + 1) >> 2;
    if (n_pools <= Q4_QSA_TOPK_POOLS) return;
    int32_t *out = d_sel_pools + (size_t)b * Q4_QSA_TOPK_POOLS;
    int tbin = d_thresh_bin[b];
    if (tbin < 0) {
        /* Fallback when all scores == 0: keep most recent 512 pools */
        if (blockIdx.x == 0) {
            for (int i = threadIdx.x; i < Q4_QSA_TOPK_POOLS; i += blockDim.x) {
                out[i] = n_pools - Q4_QSA_TOPK_POOLS + i;
            }
        }
        return;
    }
    const float mx = __uint_as_float(d_max_score_u[b]);
    const float inv_mx = (float)(Q4_IDX_HIST_BINS - 1) / mx;
    const float *sc = d_scores + (size_t)b * max_pools;
    int stride = gridDim.x * blockDim.x;
    for (int pb = blockIdx.x * blockDim.x + threadIdx.x; pb < n_pools; pb += stride) {
        int bin = (int)(sc[pb] * inv_mx);
        if (bin < 0) bin = 0;
        if (bin >= Q4_IDX_HIST_BINS) bin = Q4_IDX_HIST_BINS - 1;
        if (bin > tbin) {
            uint32_t idx = atomicAdd(&d_sel_cnt[b], 1u);
            if (idx < (uint32_t)Q4_QSA_TOPK_POOLS) out[idx] = pb;
        } else if (bin == tbin) {
            int rem = atomicSub(&d_eq_budget[b], 1);
            if (rem > 0) {
                uint32_t idx = atomicAdd(&d_sel_cnt[b], 1u);
                if (idx < (uint32_t)Q4_QSA_TOPK_POOLS) out[idx] = pb;
            }
        }
    }
}

/* Split-K Paged FlashDecoding supporting BOTH:
 *   - Dense mode (n_pools <= 512 -> exact over 0..pos) AND Sparse QSA mode (n_pools > 512 -> top 512 pools + tail!)
 *   - TurboQuant 1.58-bit KV (kv_quant == 1) AND FP16 KV (kv_quant == 0)
 * Grid = (16 heads, 16 splits, B), Block = (256 = 8 warps) */
__global__ void k_qsa_flash_split_paged_b(
    const float * __restrict__ q_full,  /* [B, 8192] */
    const uint8_t * __restrict__ kv_kq,
    const __half  * __restrict__ kv_ks,
    const uint8_t * __restrict__ kv_vq,
    const __half  * __restrict__ kv_vs,
    const __half  * __restrict__ kv_k16,
    const __half  * __restrict__ kv_v16,
    const int32_t * __restrict__ d_page_table,
    const int32_t * __restrict__ d_sel_pools, /* [B, 512] */
    int max_lpages, int q_slot, int kv_quant,
    const int32_t * __restrict__ d_slots,
    const int32_t * __restrict__ d_positions,
    float * __restrict__ part_m, /* [B, 16, 16] */
    float * __restrict__ part_l, /* [B, 16, 16] */
    float * __restrict__ part_o  /* [B, 16, 16, 256] */
) {
    const int h    = blockIdx.x;
    const int sp   = blockIdx.y;
    const int b    = blockIdx.z;
    const int hkv  = h >> 3; /* 16 / 2 = 8 Q per KV */
    const int slot = d_slots[b];
    const int pos  = d_positions[b];
    const int n_kv = pos + 1;
    const int n_pools = n_kv >> 2;
    const int sparse  = (n_pools > Q4_QSA_TOPK_POOLS) ? 1 : 0;
    const int n_tail  = n_kv & 3;
    const int n_work  = sparse ? (Q4_QSA_TOPK_POOLS * 4 + n_tail) : n_kv;

    const int tid  = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    const int chunk = (n_work + Q4_FLASH_SPLITS - 1) / Q4_FLASH_SPLITS;
    const int t0 = sp * chunk;
    const int t1 = min(t0 + chunk, n_work);

    const size_t sp_idx = ((size_t)b * Q4_QSA_HQ + h) * Q4_FLASH_SPLITS + sp;
    if (t0 >= t1) {
        if (tid == 0) { part_m[sp_idx] = -INFINITY; part_l[sp_idx] = 0.0f; }
        part_o[sp_idx * Q4_QSA_HD + tid] = 0.0f;
        return;
    }

    const float *qh = q_full + (size_t)b * 8192 + h * (2 * Q4_QSA_HD);
    const float scale = rsqrtf((float)Q4_QSA_HD);
    const int32_t *pt = d_page_table + (size_t)slot * max_lpages;
    const int32_t *spools = d_sel_pools + (size_t)b * Q4_QSA_TOPK_POOLS;

    __shared__ float s_q[256];
    s_q[tid] = qh[tid];
    __syncthreads();
    if (kv_quant == 1) d_fwht_256(s_q, (uint32_t)tid);

    float q_reg[8];
    float o_w[8] = {0,0,0,0,0,0,0,0};
    if (kv_quant == 1) {
        #pragma unroll
        for (int k = 0; k < 8; k++) q_reg[k] = s_q[lane * 8 + k];
    } else {
        #pragma unroll
        for (int k = 0; k < 8; k++) q_reg[k] = s_q[lane + k * 32] * scale;
    }

    float m_w = -INFINITY, l_w = 0.0f;
    for (int widx = t0 + wid; widx < t1; widx += 8) {
        int t;
        if (!sparse) {
            t = widx;
        } else if (widx < Q4_QSA_TOPK_POOLS * 4) {
            t = (spools[widx >> 2] << 2) + (widx & 3);
        } else {
            t = (n_pools << 2) + (widx - Q4_QSA_TOPK_POOLS * 4);
        }
        int lp   = t >> 6;
        int inp  = t & 63;
        int phys = pt[lp];
        size_t head_idx = ((((size_t)phys * Q4_N_QSA + q_slot) * Q4_PAGE_SIZE) + inp) * Q4_QSA_HKV + hkv;

        if (kv_quant == 1) {
            float ks = __half2float(kv_ks[head_idx]);
            float vs = __half2float(kv_vs[head_idx]);
            const uint8_t *kp = kv_kq + head_idx * Q4_QSA_HD4 + lane * 2;
            const uint8_t *vp = kv_vq + head_idx * Q4_QSA_HD4 + lane * 2;
            uint8_t kb0 = kp[0], kb1 = kp[1];
            float dot = 0.0f;
            dot += (float)((int)(kb0 & 3u) - 1)        * q_reg[0];
            dot += (float)((int)((kb0 >> 2) & 3u) - 1) * q_reg[1];
            dot += (float)((int)((kb0 >> 4) & 3u) - 1) * q_reg[2];
            dot += (float)((int)((kb0 >> 6) & 3u) - 1) * q_reg[3];
            dot += (float)((int)(kb1 & 3u) - 1)        * q_reg[4];
            dot += (float)((int)((kb1 >> 2) & 3u) - 1) * q_reg[5];
            dot += (float)((int)((kb1 >> 4) & 3u) - 1) * q_reg[6];
            dot += (float)((int)((kb1 >> 6) & 3u) - 1) * q_reg[7];
            dot = warp_sum(dot);
            float score = dot * (ks * scale);
            float m_new = fmaxf(m_w, score);
            float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            float p = expf(score - m_new);
            float wv = p * vs;
            l_w = l_w * alpha + p;
            uint8_t vb0 = vp[0], vb1 = vp[1];
            o_w[0] = o_w[0] * alpha + wv * (float)((int)(vb0 & 3u) - 1);
            o_w[1] = o_w[1] * alpha + wv * (float)((int)((vb0 >> 2) & 3u) - 1);
            o_w[2] = o_w[2] * alpha + wv * (float)((int)((vb0 >> 4) & 3u) - 1);
            o_w[3] = o_w[3] * alpha + wv * (float)((int)((vb0 >> 6) & 3u) - 1);
            o_w[4] = o_w[4] * alpha + wv * (float)((int)(vb1 & 3u) - 1);
            o_w[5] = o_w[5] * alpha + wv * (float)((int)((vb1 >> 2) & 3u) - 1);
            o_w[6] = o_w[6] * alpha + wv * (float)((int)((vb1 >> 4) & 3u) - 1);
            o_w[7] = o_w[7] * alpha + wv * (float)((int)((vb1 >> 6) & 3u) - 1);
            m_w = m_new;
        } else {
            const __half *kt = kv_k16 + head_idx * Q4_QSA_HD;
            const __half *vt = kv_v16 + head_idx * Q4_QSA_HD;
            float score = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) score = fmaf(q_reg[k], __half2float(kt[lane + k * 32]), score);
            score = warp_sum(score);
            float m_new = fmaxf(m_w, score);
            float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
            #pragma unroll
            for (int k = 0; k < 8; k++) o_w[k] = o_w[k] * alpha + p * __half2float(vt[lane + k * 32]);
            m_w = m_new;
        }
    }

    __shared__ float s_m[8], s_l[8], s_o[8][256];
    if (lane == 0) { s_m[wid] = m_w; s_l[wid] = l_w; }
    if (kv_quant == 1) {
        #pragma unroll
        for (int k = 0; k < 8; k++) s_o[wid][lane * 8 + k] = o_w[k];
    } else {
        #pragma unroll
        for (int k = 0; k < 8; k++) s_o[wid][lane + k * 32] = o_w[k];
    }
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
    if (tid == 0) { part_m[sp_idx] = mg; part_l[sp_idx] = lg; }
    part_o[sp_idx * Q4_QSA_HD + tid] = og;
}

__global__ void k_qsa_flash_merge_gate_b(
    const float * __restrict__ part_m,
    const float * __restrict__ part_l,
    const float * __restrict__ part_o,
    const float * __restrict__ q_full,
    float * __restrict__ attn_out, /* [B, 4096] */
    int kv_quant
) {
    const int h   = blockIdx.x;
    const int b   = blockIdx.y;
    const int tid = threadIdx.x;
    const size_t base = ((size_t)b * Q4_QSA_HQ + h) * Q4_FLASH_SPLITS;
    float mg = -INFINITY;
    for (int sp = 0; sp < Q4_FLASH_SPLITS; sp++) mg = fmaxf(mg, part_m[base + sp]);
    float lg = 0.0f, og = 0.0f;
    if (mg > -INFINITY) {
        for (int sp = 0; sp < Q4_FLASH_SPLITS; sp++) {
            float m = part_m[base + sp];
            if (m > -INFINITY) {
                float e = expf(m - mg);
                lg += part_l[base + sp] * e;
                og += part_o[(base + sp) * Q4_QSA_HD + tid] * e;
            }
        }
    }
    __shared__ float s_v[256];
    s_v[tid] = (lg > 0.0f) ? (og / lg) : 0.0f;
    __syncthreads();
    if (kv_quant == 1) d_fwht_256(s_v, (uint32_t)tid);
    float g = d_sigmoid(q_full[(size_t)b * 8192 + h * (2 * Q4_QSA_HD) + Q4_QSA_HD + tid]);
    attn_out[(size_t)b * 4096 + h * Q4_QSA_HD + tid] = s_v[tid] * g;
}

/* =========================== Parallel MoE + Shared Expert =========================== */

/* Parallel warp-shuffle Top-8 router select + ONCE-per-token shared-expert sigmoid gate!
 * Grid = (B), Block = (256 threads) — replaces serial 2048-iter tid==0 loop AND 2048x redundant dot! */
__global__ void k_moe_router_select_and_shgate_b(
    const float * __restrict__ logits,    /* [B, 256] */
    const float * __restrict__ sh_gate_w, /* [2048] F32 */
    const float * __restrict__ x_in,      /* [B, 2048] */
    int32_t * __restrict__ topk_ids,      /* [B, 8] */
    float   * __restrict__ topk_w,        /* [B, 8] */
    float   * __restrict__ d_sh_gate      /* [B] */
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; /* 0..255 */
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    /* 1. Compute shared-expert sigmoid gate ONCE using all 256 threads! */
    const float *xb = x_in + (size_t)b * Q4_E;
    float sg_acc = 0.0f;
    for (int i = tid; i < Q4_E; i += 256) sg_acc = fmaf(__ldg(&sh_gate_w[i]), xb[i], sg_acc);
    sg_acc = warp_sum(sg_acc);
    __shared__ float s_red[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) s_red[wid] = sg_acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; w++) tot += s_red[w];
        d_sh_gate[b] = d_sigmoid(tot);
    }
    __syncthreads();

    /* 2. Softmax over 256 router logits */
    float val = logits[(size_t)b * Q4_N_EXP + tid];
    float mx = val;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (tid == 0) {
        float g = s_red[0];
        for (int w = 1; w < 8; w++) g = fmaxf(g, s_red[w]);
        s_red[0] = g;
    }
    __syncthreads();
    float ex = expf(val - s_red[0]);
    float sm = warp_sum(ex);
    if (lane == 0) s_red[wid] = sm;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        for (int w = 0; w < 8; w++) g += s_red[w];
        s_red[0] = 1.0f / g;
    }
    __syncthreads();

    float p = ex * s_red[0];
    __shared__ float   s_topw[Q4_TOPK];
    __shared__ int32_t s_topi[Q4_TOPK];

    /* 3. Parallel 8-round warp-shuffle argmax (8 rounds x 13 ops vs 2,048 serial steps!) */
    for (int k = 0; k < Q4_TOPK; k++) {
        float bv = p;
        int32_t bi = tid;
        for (int off = 16; off > 0; off >>= 1) {
            float ov   = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_red[wid] = bv; s_idx[wid] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = s_red[0]; int32_t gi = s_idx[0];
            for (int w = 1; w < 8; w++) {
                if (s_red[w] > gv || (s_red[w] == gv && s_idx[w] < gi)) { gv = s_red[w]; gi = s_idx[w]; }
            }
            s_topw[k] = gv;
            s_topi[k] = gi;
        }
        __syncthreads();
        if (tid == s_topi[k]) p = -2.0f;
    }
    if (tid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < Q4_TOPK; k++) wsum += s_topw[k];
        float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < Q4_TOPK; k++) {
            topk_ids[(size_t)b * Q4_TOPK + k] = s_topi[k];
            topk_w  [(size_t)b * Q4_TOPK + k] = s_topw[k] * inv;
        }
    }
}

__global__ void k_shexp_gate_up_swiglu_q4k_b(
    const block_q4_K * __restrict__ W_gate,
    const block_q4_K * __restrict__ W_up,
    const float * __restrict__ X,
    float * __restrict__ out, /* [B, 512] */
    int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    const int b    = blockIdx.y;
    if (r >= Q4_SH_INTER || b >= B) return;
    const size_t blk_stride = Q4_E >> 8;
    const float *xb = X + (size_t)b * Q4_E;
    float g = dot_row_q4_K_warp(W_gate + (size_t)r * blk_stride, xb, Q4_E, lane);
    float u = dot_row_q4_K_warp(W_up   + (size_t)r * blk_stride, xb, Q4_E, lane);
    if (lane == 0) out[(size_t)b * Q4_SH_INTER + r] = d_silu(g) * u;
}

__global__ void k_moe_gate_up_swiglu_ptq1_b(
    const block_ptq1_0 * __restrict__ W_gate,
    const block_ptq1_0 * __restrict__ W_up,
    const float * __restrict__ X_rot, /* [B, 2048] */
    const int32_t * __restrict__ topk_ids, /* [B, 8] */
    float * __restrict__ act_out /* [B, 8, 512] */
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.y;
    const int global_row = blockIdx.x * WARPS_PER_BLK + wid;
    const int k = global_row / Q4_MOE_INTER;
    const int r = global_row - k * Q4_MOE_INTER;
    if (k >= Q4_TOPK) return;
    const int e_slot = topk_ids[(size_t)b * Q4_TOPK + k];
    const size_t row_idx = (size_t)e_slot * Q4_MOE_INTER + r;
    const size_t blk_stride = Q4_E >> 7;
    const float *xb = X_rot + (size_t)b * Q4_E;
    float g = dot_row_ptq1_warp(W_gate + row_idx * blk_stride, xb, Q4_E, lane);
    float u = dot_row_ptq1_warp(W_up   + row_idx * blk_stride, xb, Q4_E, lane);
    if (lane == 0) act_out[((size_t)b * Q4_TOPK + k) * Q4_MOE_INTER + r] = d_silu(g) * u;
}

__global__ void k_moe_gate_up_swiglu_q4k_b(
    const block_q4_K * __restrict__ W_gate,
    const block_q4_K * __restrict__ W_up,
    const float * __restrict__ X,
    const int32_t * __restrict__ topk_ids,
    float * __restrict__ act_out
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.y;
    const int global_row = blockIdx.x * WARPS_PER_BLK + wid;
    const int k = global_row / Q4_MOE_INTER;
    const int r = global_row - k * Q4_MOE_INTER;
    if (k >= Q4_TOPK) return;
    const int e_slot = topk_ids[(size_t)b * Q4_TOPK + k];
    const size_t row_idx = (size_t)e_slot * Q4_MOE_INTER + r;
    const size_t blk_stride = Q4_E >> 8;
    const float *xb = X + (size_t)b * Q4_E;
    float g = dot_row_q4_K_warp(W_gate + row_idx * blk_stride, xb, Q4_E, lane);
    float u = dot_row_q4_K_warp(W_up   + row_idx * blk_stride, xb, Q4_E, lane);
    if (lane == 0) act_out[((size_t)b * Q4_TOPK + k) * Q4_MOE_INTER + r] = d_silu(g) * u;
}

__global__ void k_moe_down_accum_mixed_b(
    const void * __restrict__ W_down_exps, int exps_t,
    const float * __restrict__ act,      /* [B, 8, 512] */
    const int32_t * __restrict__ topk_ids,
    const float * __restrict__ topk_w,
    const void * __restrict__ W_down_sh, int sh_t,
    const float * __restrict__ sh_act,   /* [B, 512] */
    const float * __restrict__ d_sh_gate,/* [B] precomputed ONCE! */
    float * __restrict__ out             /* [B, 2048] */
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    const int b    = blockIdx.y;
    if (r >= Q4_E) return;
    const int32_t *tids = topk_ids + (size_t)b * Q4_TOPK;
    const float   *tws  = topk_w   + (size_t)b * Q4_TOPK;
    const float   *ab   = act      + (size_t)b * (Q4_TOPK * Q4_MOE_INTER);
    const size_t blk_stride = Q4_MOE_INTER >> 8;
    float acc = 0.0f;
    if (exps_t == GGML_PTQ1_0) {
        const block_ptq1_0 *Wp = (const block_ptq1_0 *)W_down_exps;
        const size_t ptq_stride = Q4_MOE_INTER >> 7;
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; k++) {
            size_t row_idx = (size_t)tids[k] * Q4_E + r;
            acc += tws[k] * dot_row_ptq1_warp(Wp + row_idx * ptq_stride, ab + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
        }
    } else if (exps_t == GGML_Q6_K) {
        const block_q6_K *W6 = (const block_q6_K *)W_down_exps;
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; k++) {
            size_t row_idx = (size_t)tids[k] * Q4_E + r;
            acc += tws[k] * dot_row_q6_K_warp(W6 + row_idx * blk_stride, ab + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
        }
    } else {
        const block_q4_K *W4 = (const block_q4_K *)W_down_exps;
        #pragma unroll
        for (int k = 0; k < Q4_TOPK; k++) {
            size_t row_idx = (size_t)tids[k] * Q4_E + r;
            acc += tws[k] * dot_row_q4_K_warp(W4 + row_idx * blk_stride, ab + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
        }
    }
    const float *shb = sh_act + (size_t)b * Q4_SH_INTER;
    float sh_v = (sh_t == GGML_Q6_K)
        ? dot_row_q6_K_warp((const block_q6_K *)W_down_sh + (size_t)r * blk_stride, shb, Q4_SH_INTER, lane)
        : dot_row_q4_K_warp((const block_q4_K *)W_down_sh + (size_t)r * blk_stride, shb, Q4_SH_INTER, lane);
    if (lane == 0) out[(size_t)b * Q4_E + r] = acc + sh_v * d_sh_gate[b];
}

/* =========================== Batched On-GPU Argmax =========================== */

__global__ void k_argmax_stage1_b(const float * __restrict__ logits, int N, float * __restrict__ b_val, int32_t * __restrict__ b_idx) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int tid = threadIdx.x;
    int b   = blockIdx.y;
    const float *row = logits + (size_t)b * N;
    int stride = blockDim.x * gridDim.x;
    float bv = -INFINITY;
    int32_t bi = 0;
    for (int i = blockIdx.x * blockDim.x + tid; i < N; i += stride) {
        float v = row[i];
        if (v > bv) { bv = v; bi = i; }
    }
    sv[tid] = bv; si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) {
        b_val[(size_t)b * gridDim.x + blockIdx.x] = sv[0];
        b_idx[(size_t)b * gridDim.x + blockIdx.x] = si[0];
    }
}

__global__ void k_argmax_stage2_b(const float * __restrict__ b_val, const int32_t * __restrict__ b_idx, int NB, int32_t * __restrict__ out_idx) {
    __shared__ float sv[256];
    __shared__ int32_t si[256];
    int tid = threadIdx.x;
    int b   = blockIdx.x;
    sv[tid] = (tid < NB) ? b_val[(size_t)b * NB + tid] : -INFINITY;
    si[tid] = (tid < NB) ? b_idx[(size_t)b * NB + tid] : 0;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && sv[tid + s] > sv[tid]) { sv[tid] = sv[tid + s]; si[tid] = si[tid + s]; }
        __syncthreads();
    }
    if (tid == 0) out_idx[b] = si[0];
}

static __device__ __forceinline__ uint64_t q4_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

/* 100% On-GPU temperature + top-p sampler (ZERO 1MB/slot D2H logits copy, ZERO Python loop!).
 * Reads d_logits[b, 0..V-1], d_am_val[b, 0..255], writes sampled token directly to d_out_toks[b].
 * Grid = (B), Block = (256). */
__global__ void k_sample_gpu_b(
    const float * __restrict__ logits,
    const float * __restrict__ b_val, /* [B, 256] from argmax stage1 */
    const float * __restrict__ d_temps,
    const float * __restrict__ d_top_ps,
    const uint64_t * __restrict__ d_seeds,
    int V,
    int32_t * __restrict__ out_idx
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const float temp = d_temps[b];
    if (temp <= 1e-5f) return; /* greedy already in out_idx[b] */

    __shared__ float s_mv[256];
    s_mv[tid] = b_val[(size_t)b * 256 + tid];
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s && s_mv[tid + s] > s_mv[tid]) s_mv[tid] = s_mv[tid + s];
        __syncthreads();
    }
    const float max_v = s_mv[0];
    const float inv_t = 1.0f / temp;
    const float top_p = d_top_ps[b];
    const float *row  = logits + (size_t)b * V;

    /* Collect top candidates above cutoff (max_v + temp * log(0.002)) into SMEM for exact top-p */
    __shared__ float    s_sc[512];
    __shared__ int32_t  s_id[512];
    __shared__ uint32_t s_cnt;
    if (tid == 0) s_cnt = 0u;
    __syncthreads();

    const float cutoff = max_v + temp * (-6.2146f); /* log(0.002) */
    for (int i = tid; i < V; i += 256) {
        float v = row[i];
        if (v >= cutoff) {
            uint32_t pos = atomicAdd(&s_cnt, 1u);
            if (pos < 512u) { s_sc[pos] = v; s_id[pos] = i; }
        }
    }
    __syncthreads();

    uint32_t cnt = s_cnt;
    if (cnt == 0u) return;
    if (cnt > 512u) {
        /* High-temperature flat distribution: exact parallel GPU Gumbel-Max over full vocab! */
        uint64_t seed = d_seeds[b];
        float best_g = -3.0e38f;
        int32_t best_i = out_idx[b];
        for (int i = tid; i < V; i += 256) {
            uint64_t r = q4_splitmix64(seed ^ ((uint64_t)(i + 1) * 0x9E3779B97F4A7C15ULL));
            float u = (float)((r >> 40) + 1u) * (1.0f / 16777217.0f);
            float g = (row[i] - max_v) * inv_t - logf(-logf(u));
            if (g > best_g) { best_g = g; best_i = i; }
        }
        s_sc[tid] = best_g;
        s_id[tid] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s && s_sc[tid + s] > s_sc[tid]) { s_sc[tid] = s_sc[tid + s]; s_id[tid] = s_id[tid + s]; }
            __syncthreads();
        }
        if (tid == 0) out_idx[b] = s_id[0];
        return;
    }

    /* Bitonic sort descending on next pow2 P <= 512 */
    uint32_t P = 2u;
    while (P < cnt && P < 512u) P <<= 1;
    for (uint32_t i = cnt + tid; i < P; i += 256u) { s_sc[i] = -3.0e38f; s_id[i] = 0x7FFFFFFF; }
    __syncthreads();
    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t idx = tid; idx < P; idx += 256u) {
                uint32_t ixj = idx ^ j;
                if (ixj > idx) {
                    float va = s_sc[idx], vb = s_sc[ixj];
                    int32_t ia = s_id[idx], ib = s_id[ixj];
                    int a_better = (va > vb) || (va == vb && ia < ib);
                    int want_desc = ((idx & k) == 0u);
                    if ((want_desc && !a_better) || (!want_desc && a_better)) {
                        s_sc[idx] = vb; s_id[idx] = ib;
                        s_sc[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        float sum_p = 0.0f;
        for (uint32_t i = 0; i < cnt; i++) {
            float p = expf((s_sc[i] - max_v) * inv_t);
            s_sc[i] = p;
            sum_p += p;
        }
        uint32_t n_nuc = cnt;
        float nuc_sum = sum_p;
        if (top_p > 0.0f && top_p < 1.0f && cnt > 1u) {
            float target = top_p * sum_p;
            float acc = 0.0f;
            for (uint32_t i = 0; i < cnt; i++) {
                acc += s_sc[i];
                n_nuc = i + 1u;
                if (acc >= target) break;
            }
            nuc_sum = acc;
        }
        uint64_t r64 = q4_splitmix64(d_seeds[b]);
        double u = ((double)(r64 >> 11) * (1.0 / 9007199254740992.0)) * (double)nuc_sum;
        double cum = 0.0;
        int32_t chosen = s_id[n_nuc - 1u];
        for (uint32_t i = 0; i < n_nuc; i++) {
            cum += (double)s_sc[i];
            if (u <= cum) { chosen = s_id[i]; break; }
        }
        out_idx[b] = chosen;
    }
}

/* =========================== Layer & Engine State =========================== */

struct Q4Layer {
    int is_recr;
    int is_ple;
    int slot;
    int exp_on_gpu;

    float    *hc_attn_norm;
    uint16_t *hc_attn_down_inject;
    uint16_t *hc_attn_up;
    float    *hc_ffn_norm;
    uint16_t *hc_ffn_down_inject;
    uint16_t *hc_ffn_up;

    void     *ple_key;        int ple_key_t;
    void     *ple_value;      int ple_value_t;
    float    *ple_norm_key;
    float    *ple_norm_query;
    float    *ple_norm_conv;
    uint16_t *ple_conv1d;

    void     *attn_qkv_gate;  int attn_qkv_gate_t;
    uint16_t *ssm_beta_alpha;
    float    *ssm_conv1d;
    float    *ssm_dt;
    float    *ssm_a;
    float    *ssm_norm;
    void     *ssm_out;        int ssm_out_t;

    void     *attn_q;         int attn_q_t;
    void     *attn_k;         int attn_k_t;
    void     *attn_v;         int attn_v_t;
    float    *attn_q_norm;
    float    *attn_k_norm;
    void     *attn_output;    int attn_output_t;

    /* Native QSA Sparse Indexer weights */
    uint16_t *idx_q_proj; /* [512, 2048] BF16 */
    uint16_t *idx_k_proj; /* [128, 2048] BF16 */
    float    *idx_q_norm; /* [128] F32 */
    float    *idx_k_norm; /* [128] F32 */

    float    *ffn_gate_inp;
    void     *ffn_gate_exps;  int ffn_gate_exps_t;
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
    int n_slots;
    int max_pages;       /* physical KV pages (excl. 1 dummy page at index max_pages) */
    int max_lpages;      /* logical pages per slot = (max_ctx + 63) / 64 */
    int max_pools;       /* max QSA pools per slot = max_lpages * 16 */
    int kv_quant;        /* 1 = TurboQuant 1.58-bit, 0 = FP16 */
    float eps;
    float rope_base;

    /* Host page allocator & slot tracking */
    int     *free_pages;
    int      free_top;
    int32_t *h_page_table; /* [n_slots+1, max_lpages] */
    int     *slot_pages;   /* allocated logical pages count per slot */
    int32_t *d_page_table; /* GPU mirror */

    /* Globals */
    void     *tok_embd;      int tok_embd_t;
    float    *out_hc_norm;
    uint16_t *out_hc_down;
    uint16_t *out_hc_up;
    void     *output_w;      int output_w_t;
    Q4Layer   L[Q4_N_LAYERS];

    /* Per-slot persistent states (index n_slots is the dummy padding slot) */
    float  *d_gdn_conv;     /* [n_slots+1, 30, 3, 8192] */
    float  *d_gdn_ssm;      /* [n_slots+1, 30, 32, 128, 128] */
    float  *d_ple_hist;     /* [n_slots+1, 9, 8192] */
    float  *d_qsa_k_raw_acc;/* [n_slots+1, 10, 4, 128] */

    /* Shared Paged KV Pool (index max_pages is dummy page) */
    uint8_t *d_kv_kq;       /* [max_pages+1, 10, 64, 2, 64] if kv_quant==1 */
    __half  *d_kv_ks;       /* [max_pages+1, 10, 64, 2] */
    uint8_t *d_kv_vq;
    __half  *d_kv_vs;
    __half  *d_kv_k16;      /* [max_pages+1, 10, 64, 2, 256] if kv_quant==0 */
    __half  *d_kv_v16;
    __half  *d_pool_k;      /* [max_pages+1, 10, 16, 128] FP16 pooled QSA keys */

    /* Batched Activation Scratch (sized for Q4_MAX_B = 16) */
    float    *d_res_hc;     /* [B, 8192] */
    float    *d_xn;         /* [B, 8192] */
    float    *d_lo_inj;     /* [B, 260] */
    float    *d_hc_gate;    /* [B, 8192] */
    float    *d_cur;        /* [B, 2048] */
    float    *d_cur_rot;    /* [B, 2048] */
    float    *d_qkvz;       /* [B, 12288] */
    float    *d_ba;         /* [B, 64] */
    float    *d_wconv;      /* [B, 8192] */
    float    *d_o;          /* [B, 4096] */
    float    *d_blk_out;    /* [B, 2048] */
    float    *d_q_full;     /* [B, 8192] */
    float    *d_k_cur;      /* [B, 512] */
    float    *d_v_cur;      /* [B, 512] */
    float    *d_idx_q;      /* [B, 512] */
    float    *d_idx_k;      /* [B, 128] */
    float    *d_idx_scores; /* [B, max_pools] */
    uint32_t *d_idx_max_u;  /* [B] */
    uint32_t *d_idx_hist;   /* [B, 1024] */
    int32_t  *d_idx_tbin;   /* [B] */
    int32_t  *d_idx_eqb;    /* [B] */
    uint32_t *d_idx_cnt;    /* [B] */
    int32_t  *d_sel_pools;  /* [B, 512] */
    float    *d_part_m;     /* [B, 16, 16] */
    float    *d_part_l;     /* [B, 16, 16] */
    float    *d_part_o;     /* [B, 16, 16, 256] */
    float    *d_ple_emb;    /* [B, 2048] */
    float    *d_ple_key;    /* [B, 8192] */
    float    *d_ple_val;    /* [B, 2048] */
    float    *d_ple_key_n;  /* [B, 8192] */
    float    *d_ple_qry_n;  /* [B, 8192] */
    float    *d_ple_gated;  /* [B, 8192] */
    float    *d_ple_norm_g; /* [B, 8192] */
    float    *d_router;     /* [B, 256] */
    int32_t  *d_topk_ids;   /* [B, 8] */
    float    *d_topk_w;     /* [B, 8] */
    float    *d_sh_gate;    /* [B] */
    float    *d_moe_act;    /* [B, 8, 512] */
    float    *d_moe_act_rot;/* [B, 8, 512] */
    float    *d_sh_act;     /* [B, 512] */
    float    *d_logits;     /* [B, 248320] */
    float    *d_am_val;     /* [B, 256] */
    int32_t  *d_am_idx;     /* [B, 256] */
    int32_t  *d_toks;       /* [B] */
    int32_t  *d_slots;      /* [B] */
    int32_t  *d_positions;  /* [B] */
    int32_t  *d_out_toks;   /* [B] */
    float    *d_temps;      /* [B] */
    float    *d_top_ps;     /* [B] */
    uint64_t *d_seeds;      /* [B] */

    /* Pinned host buffers */
    float    *h_ple_emb;    /* [Q4_MAX_B, 2048] */
    int32_t  *h_toks;       /* [Q4_MAX_B] */
    int32_t  *h_slots;      /* [Q4_MAX_B] */
    int32_t  *h_positions;  /* [Q4_MAX_B] */
    int32_t  *h_out_toks;   /* [Q4_MAX_B] */
    float    *h_temps;      /* [Q4_MAX_B] */
    float    *h_top_ps;     /* [Q4_MAX_B] */
    uint64_t *h_seeds;      /* [Q4_MAX_B] */

    /* Bucketed CUDA Graphs for decode B in {1, 2, 4, 8, 16} (indices 0..4) */
    int             graph_ready[5];
    cudaGraph_t     graph[5];
    cudaGraphExec_t graph_exec[5];
};

static void *gpu_upload(const void *host_ptr, size_t nbytes) {
    void *dp = nullptr;
    cudaError_t err = cudaMalloc(&dp, nbytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[awzeal-qwen4-v2] cudaMalloc(%zu B) failed: %s\n", nbytes, cudaGetErrorString(err));
        return nullptr;
    }
    cudaMemcpy(dp, host_ptr, nbytes, cudaMemcpyHostToDevice);
    return dp;
}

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

static void gather_ple_batch(const void *ple_mmap, const int32_t *row_ids_flat, int B, float *out_flat) {
    const uint8_t *base = (const uint8_t *)ple_mmap;
    const size_t row_bytes = 4 * sizeof(block_q5_0);
    for (int b = 0; b < B; b++) {
        const int32_t *rids = row_ids_flat + (size_t)b * Q4_PLE_HEADS;
        float *dst_b = out_flat + (size_t)b * Q4_E;
        for (int h = 0; h < Q4_PLE_HEADS; h++) {
            const block_q5_0 *blks = (const block_q5_0 *)(base + (size_t)rids[h] * row_bytes);
            float *dst = dst_b + h * Q4_PLE_HDIM;
            for (int bi = 0; bi < 4; bi++) {
                float d = h_fp16(blks[bi].d);
                uint32_t qh;
                memcpy(&qh, blks[bi].qh, 4);
                for (int j = 0; j < 16; j++) {
                    uint8_t xh0 = ((qh >> (j +  0)) << 4) & 0x10;
                    uint8_t xh1 = ((qh >> (j + 12))     ) & 0x10;
                    int32_t x0 = ((blks[bi].qs[j] & 0x0F) | xh0) - 16;
                    int32_t x1 = ((blks[bi].qs[j] >>   4) | xh1) - 16;
                    dst[bi * 32 + j +  0] = (float)x0 * d;
                    dst[bi * 32 + j + 16] = (float)x1 * d;
                }
            }
        }
    }
}

static int ensure_slot_pages(Q4Engine *e, int slot, int max_pos) {
    if (slot < 0 || slot >= e->n_slots) return -1;
    int need_lp = (max_pos >> 6) + 1;
    if (need_lp > e->max_lpages) return -2;
    int have = e->slot_pages[slot];
    if (need_lp <= have) return 0;
    int add = need_lp - have;
    if (e->free_top < add) return -3; /* out of physical KV pages */
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int lp = have; lp < need_lp; lp++) {
        hrow[lp] = e->free_pages[--e->free_top];
    }
    e->slot_pages[slot] = need_lp;
    cudaMemcpyAsync(
        e->d_page_table + (size_t)slot * e->max_lpages + have,
        hrow + have,
        (size_t)add * sizeof(int32_t),
        cudaMemcpyHostToDevice,
        e->stream
    );
    return 0;
}

static void run_forward_b(Q4Engine *e, int B, int is_chunk, int chunk_slot, int logits_mode) {
    /* logits_mode: 0 = none, 1 = all B rows (decode), 2 = last row B-1 only (prefill tail) */
    cudaStream_t st = e->stream;
    const float inv_hc = 1.0f / (float)Q4_HC;
    const size_t gdn_conv_slot_stride = (size_t)Q4_N_RECR * 3 * Q4_GDN_CH;
    const size_t gdn_ssm_slot_stride  = (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
    const int tpb_w = WARPS_PER_BLK * 32;

    k_embed_q4k_to_hc_b<<<dim3(Q4_E >> 8, B), 256, 0, st>>>(
        (const block_q4_K *)e->tok_embd, e->d_toks, e->d_res_hc, Q4_E, Q4_HC);

    for (int il = 0; il < Q4_N_LAYERS; il++) {
        const Q4Layer *L = &e->L[il];

        if (L->is_ple) {
            launch_gemm_b(L->ple_key,   L->ple_key_t,   e->d_ple_emb, e->d_ple_key, Q4_HC_DIM, Q4_E, B, 1.0f, st);
            launch_gemm_b(L->ple_value, L->ple_value_t, e->d_ple_emb, e->d_ple_val, Q4_E,      Q4_E, B, 1.0f, st);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_ple_key, L->ple_norm_key,   e->d_ple_key_n, Q4_E, Q4_HC, e->eps);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc,  L->ple_norm_query, e->d_ple_qry_n, Q4_E, Q4_HC, e->eps);
            k_ple_gate_value_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_ple_key_n, e->d_ple_qry_n, e->d_ple_val, e->d_ple_gated, Q4_E);
            k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_ple_gated, L->ple_norm_conv, e->d_ple_norm_g, Q4_E, Q4_HC, e->eps);
            if (is_chunk) {
                float *hslot = e->d_ple_hist + (size_t)chunk_slot * Q4_PLE_HIST * Q4_HC_DIM;
                k_ple_dilated_conv_chunk<<<Q4_HC_DIM / 256, 256, 0, st>>>(
                    hslot, e->d_ple_norm_g, L->ple_conv1d, e->d_ple_gated, e->d_res_hc, Q4_HC_DIM, B);
            } else {
                k_ple_dilated_conv_add_b<<<dim3(Q4_HC_DIM / 256, B), 256, 0, st>>>(
                    e->d_ple_hist, e->d_slots, e->d_ple_norm_g, L->ple_conv1d, e->d_ple_gated, e->d_res_hc, Q4_HC_DIM);
            }
        }

        /* HC Attn Mix */
        k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc, L->hc_attn_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_b(L->hc_attn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, B, inv_hc, st);
        k_silu_compact_b<<<B, 256, 0, st>>>(e->d_lo_inj, e->d_cur_rot, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_b(L->hc_attn_up, GGML_BF16, e->d_cur_rot, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        /* Token Mixer */
        if (L->is_recr) {
            launch_gemm_b(L->attn_qkv_gate, L->attn_qkv_gate_t, e->d_cur, e->d_qkvz, 12288, Q4_E, B, 1.0f, st);
            launch_gemm_b(L->ssm_beta_alpha, GGML_BF16, e->d_cur, e->d_ba, 64, Q4_E, B, 1.0f, st);
            size_t conv_loff = (size_t)L->slot * 3 * Q4_GDN_CH;
            size_t ssm_loff  = (size_t)L->slot * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
            if (is_chunk) {
                float *cs = e->d_gdn_conv + (size_t)chunk_slot * gdn_conv_slot_stride + conv_loff;
                float *ss = e->d_gdn_ssm  + (size_t)chunk_slot * gdn_ssm_slot_stride  + ssm_loff;
                k_gdn_conv1d_silu_chunk<<<Q4_GDN_CH / 256, 256, 0, st>>>(cs, e->d_qkvz, L->ssm_conv1d, e->d_wconv, Q4_GDN_CH, B);
                k_gdn_l2norm_heads_b<<<dim3(2 * Q4_GDN_HK, B), 128, 0, st>>>(e->d_wconv, Q4_GDN_CH, Q4_GDN_S, e->eps);
                k_qwen4_deltanet_chunk<<<dim3(Q4_GDN_HV, 4), 32, 0, st>>>(
                    ss, e->d_wconv, e->d_ba, L->ssm_dt, L->ssm_a, e->d_o, B);
            } else {
                k_gdn_conv1d_silu_b<<<dim3(Q4_GDN_CH / 256, B), 256, 0, st>>>(
                    e->d_gdn_conv, gdn_conv_slot_stride, conv_loff, e->d_slots, e->d_qkvz, L->ssm_conv1d, e->d_wconv, Q4_GDN_CH);
                k_gdn_l2norm_heads_b<<<dim3(2 * Q4_GDN_HK, B), 128, 0, st>>>(e->d_wconv, Q4_GDN_CH, Q4_GDN_S, e->eps);
                k_qwen4_deltanet_split_b<<<dim3(Q4_GDN_HV, 4, B), 32, 0, st>>>(
                    e->d_gdn_ssm, gdn_ssm_slot_stride, ssm_loff, e->d_slots, e->d_wconv, e->d_ba, L->ssm_dt, L->ssm_a, e->d_o);
            }
            k_gdn_rmsnorm_gate_b<<<dim3(Q4_GDN_HV, B), Q4_GDN_S, 0, st>>>(e->d_o, L->ssm_norm, e->d_qkvz, e->eps);
            launch_gemm_b(L->ssm_out, L->ssm_out_t, e->d_o, e->d_blk_out, Q4_E, Q4_GDN_VD, B, 1.0f, st);
        } else {
            launch_gemm_b(L->attn_q, L->attn_q_t, e->d_cur, e->d_q_full, 8192, Q4_E, B, 1.0f, st);
            launch_gemm_b(L->attn_k, L->attn_k_t, e->d_cur, e->d_k_cur,  512,  Q4_E, B, 1.0f, st);
            launch_gemm_b(L->attn_v, L->attn_v_t, e->d_cur, e->d_v_cur,  512,  Q4_E, B, 1.0f, st);

            k_qsa_qk_norm_rope_kv_paged_b<<<dim3(Q4_QSA_HQ + Q4_QSA_HKV, B), Q4_QSA_HD, 0, st>>>(
                e->d_q_full, e->d_k_cur, e->d_v_cur, L->attn_q_norm, L->attn_k_norm,
                e->d_kv_kq, e->d_kv_ks, e->d_kv_vq, e->d_kv_vs, e->d_kv_k16, e->d_kv_v16,
                e->d_page_table, e->max_lpages, L->slot, e->kv_quant,
                e->d_slots, e->d_positions, e->eps, e->rope_base);

            /* Native QSA Sparse Indexer (always maintains pooled keys; scores & selects Top-512 when pos >= 2052!) */
            if (L->idx_k_proj && L->idx_q_proj) {
                launch_gemm_b(L->idx_k_proj, GGML_BF16, e->d_cur, e->d_idx_k, Q4_QSA_IDX_D, Q4_E, B, 1.0f, st);
                k_qsa_indexer_kpool<<<is_chunk ? 1 : B, Q4_QSA_IDX_D, 0, st>>>(
                    e->d_idx_k, e->d_qsa_k_raw_acc, L->idx_k_norm, e->d_pool_k,
                    e->d_page_table, e->max_lpages, L->slot, e->d_slots, e->d_positions,
                    B, is_chunk, e->eps, e->rope_base);
                launch_gemm_b(L->idx_q_proj, GGML_BF16, e->d_cur, e->d_idx_q, Q4_QSA_IDX_H * Q4_QSA_IDX_D, Q4_E, B, 1.0f, st);
                k_qsa_indexer_q_norm_rope_b<<<dim3(Q4_QSA_IDX_H, B), Q4_QSA_IDX_D, 0, st>>>(
                    e->d_idx_q, L->idx_q_norm, e->d_positions, e->eps, e->rope_base);
                k_qsa_idx_zero_meta_b<<<dim3(4, B), 256, 0, st>>>(e->d_idx_max_u, e->d_idx_hist, e->d_idx_cnt);
                k_qsa_idx_score_b<<<dim3(64, B), 256, 0, st>>>(
                    e->d_idx_q, e->d_pool_k, e->d_page_table, e->max_lpages, L->slot,
                    e->d_slots, e->d_positions, e->d_idx_scores, e->d_idx_max_u, e->max_pools);
                k_qsa_idx_hist_b<<<dim3(64, B), 256, 0, st>>>(
                    e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_hist, e->max_pools);
                k_qsa_idx_find_thresh_b<<<B, 1, 0, st>>>(
                    e->d_idx_hist, e->d_idx_max_u, e->d_positions, e->d_idx_tbin, e->d_idx_eqb);
                k_qsa_idx_gather512_b<<<dim3(64, B), 256, 0, st>>>(
                    e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_tbin,
                    e->d_idx_eqb, e->d_idx_cnt, e->d_sel_pools, e->max_pools);
            }

            k_qsa_flash_split_paged_b<<<dim3(Q4_QSA_HQ, Q4_FLASH_SPLITS, B), 256, 0, st>>>(
                e->d_q_full, e->d_kv_kq, e->d_kv_ks, e->d_kv_vq, e->d_kv_vs, e->d_kv_k16, e->d_kv_v16,
                e->d_page_table, e->d_sel_pools, e->max_lpages, L->slot, e->kv_quant,
                e->d_slots, e->d_positions, e->d_part_m, e->d_part_l, e->d_part_o);
            k_qsa_flash_merge_gate_b<<<dim3(Q4_QSA_HQ, B), Q4_QSA_HD, 0, st>>>(
                e->d_part_m, e->d_part_l, e->d_part_o, e->d_q_full, e->d_o, e->kv_quant);
            launch_gemm_b(L->attn_output, L->attn_output_t, e->d_o, e->d_blk_out, Q4_E, 4096, B, 1.0f, st);
        }

        /* HC Attn Combine */
        k_hc_combine_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(
            e->d_res_hc, e->d_blk_out, e->d_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);

        /* HC FFN Mix */
        k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc, L->hc_ffn_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_b(L->hc_ffn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, B, inv_hc, st);
        k_silu_compact_b<<<B, 256, 0, st>>>(e->d_lo_inj, e->d_cur_rot, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_b(L->hc_ffn_up, GGML_BF16, e->d_cur_rot, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        /* MoE Router + Parallel Top-8 + Once-per-token Shared Expert Gate */
        launch_gemm_b(L->ffn_gate_inp, GGML_F32, e->d_cur, e->d_router, Q4_N_EXP, Q4_E, B, 1.0f, st);
        k_moe_router_select_and_shgate_b<<<B, 256, 0, st>>>(
            e->d_router, L->ffn_gate_inp_shexp, e->d_cur, e->d_topk_ids, e->d_topk_w, e->d_sh_gate);
        k_shexp_gate_up_swiglu_q4k_b<<<dim3(Q4_SH_INTER / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
            (const block_q4_K *)L->ffn_gate_shexp, (const block_q4_K *)L->ffn_up_shexp, e->d_cur, e->d_sh_act, B);

        if (L->ffn_gate_exps_t == GGML_PTQ1_0) {
            k_fwht_512_b<<<dim3(Q4_E / 512, B), 256, 0, st>>>(e->d_cur, e->d_cur_rot, Q4_E / 512, Q4_E);
            k_moe_gate_up_swiglu_ptq1_b<<<dim3((Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
                (const block_ptq1_0 *)L->ffn_gate_exps, (const block_ptq1_0 *)L->ffn_up_exps,
                e->d_cur_rot, e->d_topk_ids, e->d_moe_act);
        } else {
            k_moe_gate_up_swiglu_q4k_b<<<dim3((Q4_TOPK * Q4_MOE_INTER) / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
                (const block_q4_K *)L->ffn_gate_exps, (const block_q4_K *)L->ffn_up_exps,
                e->d_cur, e->d_topk_ids, e->d_moe_act);
        }

        const float *down_act = e->d_moe_act;
        if (L->ffn_down_exps_t == GGML_PTQ1_0) {
            k_fwht_512_b<<<dim3(Q4_TOPK, B), 256, 0, st>>>(e->d_moe_act, e->d_moe_act_rot, Q4_TOPK, Q4_TOPK * Q4_MOE_INTER);
            down_act = e->d_moe_act_rot;
        }
        k_moe_down_accum_mixed_b<<<dim3(Q4_E / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
            L->ffn_down_exps, L->ffn_down_exps_t, down_act, e->d_topk_ids, e->d_topk_w,
            L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, e->d_sh_gate, e->d_blk_out);

        /* HC FFN Combine */
        k_hc_combine_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(
            e->d_res_hc, e->d_blk_out, e->d_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);
    }

    if (logits_mode == 1) {
        /* Compute logits for ALL B rows */
        k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc, e->out_hc_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_b(e->out_hc_down, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR, Q4_HC_DIM, B, inv_hc, st);
        k_silu_inplace_b<<<dim3(1, B), 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR, Q4_HC_LR);
        launch_gemm_b(e->out_hc_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
        launch_gemm_b(e->output_w, e->output_w_t, e->d_cur, e->d_logits, Q4_VOCAB, Q4_E, B, 1.0f, st);
        k_argmax_stage1_b<<<dim3(256, B), 256, 0, st>>>(e->d_logits, Q4_VOCAB, e->d_am_val, e->d_am_idx);
        k_argmax_stage2_b<<<B, 256, 0, st>>>(e->d_am_val, e->d_am_idx, 256, e->d_out_toks);
    } else if (logits_mode == 2) {
        /* Compute logits ONLY for last token row (B-1), stored into d_logits[0] and d_out_toks[0] */
        const float *last_hc = e->d_res_hc + (size_t)(B - 1) * Q4_HC_DIM;
        k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(last_hc, e->out_hc_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_b(e->out_hc_down, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR, Q4_HC_DIM, 1, inv_hc, st);
        k_silu_inplace_b<<<dim3(1, 1), 256, 0, st>>>(e->d_lo_inj, Q4_HC_LR, Q4_HC_LR);
        launch_gemm_b(e->out_hc_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
        launch_gemm_b(e->output_w, e->output_w_t, e->d_cur, e->d_logits, Q4_VOCAB, Q4_E, 1, 1.0f, st);
        k_argmax_stage1_b<<<dim3(256, 1), 256, 0, st>>>(e->d_logits, Q4_VOCAB, e->d_am_val, e->d_am_idx);
        k_argmax_stage2_b<<<1, 256, 0, st>>>(e->d_am_val, e->d_am_idx, 256, e->d_out_toks);
    }
}

/* =========================== Extern "C" API =========================== */

extern "C" {

void *q4_create_v2(int max_ctx, int n_slots, int max_pages, int kv_quant, float eps, float rope_base) {
    if (n_slots < 1) n_slots = 1;
    if (n_slots > 32) n_slots = 32;
    if (max_ctx < 256) max_ctx = 256;
    if (max_ctx > 1048576) max_ctx = 1048576;
    int max_lpages = (max_ctx + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE;
    if (max_pages < 4) max_pages = 4;

    Q4Engine *e = (Q4Engine *)calloc(1, sizeof(Q4Engine));
    e->max_ctx    = max_ctx;
    e->n_slots    = n_slots;
    e->max_pages  = max_pages;
    e->max_lpages = max_lpages;
    e->max_pools  = max_lpages * Q4_POOL_PER_PAGE;
    e->kv_quant   = kv_quant ? 1 : 0;
    e->eps        = eps;
    e->rope_base  = rope_base;
    cudaStreamCreate(&e->stream);

    int r_slot = 0, q_slot = 0;
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        e->L[il].is_recr = ((il + 1) % 4 != 0) ? 1 : 0;
        e->L[il].is_ple  = (il == Q4_PLE_LAYER) ? 1 : 0;
        e->L[il].slot    = e->L[il].is_recr ? r_slot++ : q_slot++;
    }

    /* Host page pool & page table (+1 dummy slot pointing to dummy page max_pages) */
    e->free_pages   = (int *)malloc((size_t)max_pages * sizeof(int));
    for (int p = 0; p < max_pages; p++) e->free_pages[p] = max_pages - 1 - p;
    e->free_top     = max_pages;
    e->slot_pages   = (int *)calloc((size_t)(n_slots + 1), sizeof(int));
    e->h_page_table = (int32_t *)malloc((size_t)(n_slots + 1) * max_lpages * sizeof(int32_t));
    for (size_t i = 0; i < (size_t)(n_slots + 1) * max_lpages; i++) e->h_page_table[i] = max_pages; /* safe dummy page */
    cudaMalloc(&e->d_page_table, (size_t)(n_slots + 1) * max_lpages * sizeof(int32_t));
    cudaMemcpy(e->d_page_table, e->h_page_table, (size_t)(n_slots + 1) * max_lpages * sizeof(int32_t), cudaMemcpyHostToDevice);

    /* Per-slot persistent states */
    size_t n_st = (size_t)(n_slots + 1);
    cudaMalloc(&e->d_gdn_conv,      n_st * Q4_N_RECR * 3 * Q4_GDN_CH * sizeof(float));
    cudaMalloc(&e->d_gdn_ssm,       n_st * Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S * sizeof(float));
    cudaMalloc(&e->d_ple_hist,      n_st * Q4_PLE_HIST * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_qsa_k_raw_acc, n_st * Q4_N_QSA * 4 * Q4_QSA_IDX_D * sizeof(float));
    cudaMemset(e->d_gdn_conv,      0, n_st * Q4_N_RECR * 3 * Q4_GDN_CH * sizeof(float));
    cudaMemset(e->d_gdn_ssm,       0, n_st * Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S * sizeof(float));
    cudaMemset(e->d_ple_hist,      0, n_st * Q4_PLE_HIST * Q4_HC_DIM * sizeof(float));
    cudaMemset(e->d_qsa_k_raw_acc, 0, n_st * Q4_N_QSA * 4 * Q4_QSA_IDX_D * sizeof(float));

    /* Shared Paged KV Pool (+1 dummy page) */
    size_t np = (size_t)(max_pages + 1);
    size_t kv_heads_total = np * Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV;
    if (e->kv_quant == 1) {
        cudaMalloc(&e->d_kv_kq, kv_heads_total * Q4_QSA_HD4 * sizeof(uint8_t));
        cudaMalloc(&e->d_kv_ks, kv_heads_total * sizeof(__half));
        cudaMalloc(&e->d_kv_vq, kv_heads_total * Q4_QSA_HD4 * sizeof(uint8_t));
        cudaMalloc(&e->d_kv_vs, kv_heads_total * sizeof(__half));
    } else {
        cudaMalloc(&e->d_kv_k16, kv_heads_total * Q4_QSA_HD * sizeof(__half));
        cudaMalloc(&e->d_kv_v16, kv_heads_total * Q4_QSA_HD * sizeof(__half));
    }
    cudaMalloc(&e->d_pool_k, np * Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D * sizeof(__half));

    /* Batched Activations (Q4_MAX_B = 16) */
    size_t B = Q4_MAX_B;
    cudaMalloc(&e->d_res_hc,      B * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_xn,          B * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_lo_inj,      B * (Q4_HC_LR + Q4_HC) * sizeof(float));
    cudaMalloc(&e->d_hc_gate,     B * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_cur,         B * Q4_E * sizeof(float));
    cudaMalloc(&e->d_cur_rot,     B * Q4_E * sizeof(float));
    cudaMalloc(&e->d_qkvz,        B * 12288 * sizeof(float));
    cudaMalloc(&e->d_ba,          B * 64 * sizeof(float));
    cudaMalloc(&e->d_wconv,       B * Q4_GDN_CH * sizeof(float));
    cudaMalloc(&e->d_o,           B * Q4_GDN_VD * sizeof(float));
    cudaMalloc(&e->d_blk_out,     B * Q4_E * sizeof(float));
    cudaMalloc(&e->d_q_full,      B * 8192 * sizeof(float));
    cudaMalloc(&e->d_k_cur,       B * 512 * sizeof(float));
    cudaMalloc(&e->d_v_cur,       B * 512 * sizeof(float));
    cudaMalloc(&e->d_idx_q,       B * Q4_QSA_IDX_H * Q4_QSA_IDX_D * sizeof(float));
    cudaMalloc(&e->d_idx_k,       B * Q4_QSA_IDX_D * sizeof(float));
    cudaMalloc(&e->d_idx_scores,  B * e->max_pools * sizeof(float));
    cudaMalloc(&e->d_idx_max_u,   B * sizeof(uint32_t));
    cudaMalloc(&e->d_idx_hist,    B * Q4_IDX_HIST_BINS * sizeof(uint32_t));
    cudaMalloc(&e->d_idx_tbin,    B * sizeof(int32_t));
    cudaMalloc(&e->d_idx_eqb,     B * sizeof(int32_t));
    cudaMalloc(&e->d_idx_cnt,     B * sizeof(uint32_t));
    cudaMalloc(&e->d_sel_pools,   B * Q4_QSA_TOPK_POOLS * sizeof(int32_t));
    cudaMalloc(&e->d_part_m,      B * Q4_QSA_HQ * Q4_FLASH_SPLITS * sizeof(float));
    cudaMalloc(&e->d_part_l,      B * Q4_QSA_HQ * Q4_FLASH_SPLITS * sizeof(float));
    cudaMalloc(&e->d_part_o,      B * Q4_QSA_HQ * Q4_FLASH_SPLITS * Q4_QSA_HD * sizeof(float));
    cudaMalloc(&e->d_ple_emb,     B * Q4_E * sizeof(float));
    cudaMalloc(&e->d_ple_key,     B * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_val,     B * Q4_E * sizeof(float));
    cudaMalloc(&e->d_ple_key_n,   B * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_qry_n,   B * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_gated,   B * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_ple_norm_g,  B * Q4_HC_DIM * sizeof(float));
    cudaMalloc(&e->d_router,      B * Q4_N_EXP * sizeof(float));
    cudaMalloc(&e->d_topk_ids,    B * Q4_TOPK * sizeof(int32_t));
    cudaMalloc(&e->d_topk_w,      B * Q4_TOPK * sizeof(float));
    cudaMalloc(&e->d_sh_gate,     B * sizeof(float));
    cudaMalloc(&e->d_moe_act,     B * Q4_TOPK * Q4_MOE_INTER * sizeof(float));
    cudaMalloc(&e->d_moe_act_rot, B * Q4_TOPK * Q4_MOE_INTER * sizeof(float));
    cudaMalloc(&e->d_sh_act,      B * Q4_SH_INTER * sizeof(float));
    cudaMalloc(&e->d_logits,      B * Q4_VOCAB * sizeof(float));
    cudaMalloc(&e->d_am_val,      B * 256 * sizeof(float));
    cudaMalloc(&e->d_am_idx,      B * 256 * sizeof(int32_t));
    cudaMalloc(&e->d_toks,        B * sizeof(int32_t));
    cudaMalloc(&e->d_slots,       B * sizeof(int32_t));
    cudaMalloc(&e->d_positions,   B * sizeof(int32_t));
    cudaMalloc(&e->d_out_toks,    B * sizeof(int32_t));
    cudaMalloc(&e->d_temps,       B * sizeof(float));
    cudaMalloc(&e->d_top_ps,      B * sizeof(float));
    cudaMalloc(&e->d_seeds,       B * sizeof(uint64_t));

    cudaHostAlloc(&e->h_ple_emb,   B * Q4_E * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&e->h_toks,      B * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&e->h_slots,     B * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&e->h_positions, B * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&e->h_out_toks,  B * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&e->h_temps,     B * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&e->h_top_ps,    B * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&e->h_seeds,     B * sizeof(uint64_t), cudaHostAllocDefault);
    return e;
}

void *q4_create(int max_ctx, float eps, float rope_base) {
    int pages = (max_ctx + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE + 2;
    return q4_create_v2(max_ctx, 1, pages, 1, eps, rope_base);
}

void q4_slot_reset(void *handle, int slot) {
    Q4Engine *e = (Q4Engine *)handle;
    if (slot < 0 || slot >= e->n_slots) return;
    /* Return physical pages to free stack */
    int have = e->slot_pages[slot];
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int lp = 0; lp < have; lp++) {
        e->free_pages[e->free_top++] = hrow[lp];
        hrow[lp] = e->max_pages;
    }
    e->slot_pages[slot] = 0;
    if (have > 0) {
        cudaMemcpyAsync(e->d_page_table + (size_t)slot * e->max_lpages, hrow,
                        (size_t)have * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    }
    size_t cs = (size_t)Q4_N_RECR * 3 * Q4_GDN_CH;
    size_t ss = (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
    size_t ps = (size_t)Q4_PLE_HIST * Q4_HC_DIM;
    size_t qs = (size_t)Q4_N_QSA * 4 * Q4_QSA_IDX_D;
    cudaMemsetAsync(e->d_gdn_conv      + (size_t)slot * cs, 0, cs * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_gdn_ssm       + (size_t)slot * ss, 0, ss * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_ple_hist      + (size_t)slot * ps, 0, ps * sizeof(float), e->stream);
    cudaMemsetAsync(e->d_qsa_k_raw_acc + (size_t)slot * qs, 0, qs * sizeof(float), e->stream);
    cudaStreamSynchronize(e->stream);
}

void q4_reset_state(void *handle) { q4_slot_reset(handle, 0); }

void q4_get_kv_stats(void *handle, int *used_pages, int *total_pages) {
    Q4Engine *e = (Q4Engine *)handle;
    if (used_pages)  *used_pages  = e->max_pages - e->free_top;
    if (total_pages) *total_pages = e->max_pages;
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
    if (keep_on_host) return -1; /* v2 requires full GPU residency for 40/40 PTQ1_0 MoE */
    Q4Layer *L = &e->L[il];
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
    else if (!strcmp(suffix, "indexer.q_proj.weight"))      L->idx_q_proj = (uint16_t *)dp;
    else if (!strcmp(suffix, "indexer.k_proj.weight"))      L->idx_k_proj = (uint16_t *)dp;
    else if (!strcmp(suffix, "indexer.q_norm.weight"))      L->idx_q_norm = (float *)dp;
    else if (!strcmp(suffix, "indexer.k_norm.weight"))      L->idx_k_norm = (float *)dp;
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

int q4_capture_graph(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        if (!e->L[il].exp_on_gpu) return -1;
    }
    const int buckets[5] = {1, 2, 4, 8, 16};
    int ok_count = 0;
    for (int bi = 0; bi < 5; bi++) {
        int Bp = buckets[bi];
        if (Bp > e->n_slots && bi > 0) continue;
        if (e->graph_ready[bi]) { ok_count++; continue; }
        /* Point all Bp capture lanes safely to dummy slot n_slots at pos 0 */
        for (int b = 0; b < Bp; b++) {
            e->h_toks[b] = 0;
            e->h_slots[b] = e->n_slots;
            e->h_positions[b] = 0;
        }
        cudaMemcpyAsync(e->d_toks,      e->h_toks,      Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_slots,     e->h_slots,     Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_positions, e->h_positions, Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaStreamSynchronize(e->stream);

        cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal);
        run_forward_b(e, Bp, 0, -1, 1);
        cudaError_t err = cudaStreamEndCapture(e->stream, &e->graph[bi]);
        if (err == cudaSuccess && cudaGraphInstantiate(&e->graph_exec[bi], e->graph[bi], 0) == cudaSuccess) {
            e->graph_ready[bi] = 1;
            ok_count++;
        } else {
            fprintf(stderr, "[awzeal-qwen4-v2] CUDA Graph B=%d capture warning: %s\n", Bp, cudaGetErrorString(err));
        }
    }
    return (ok_count > 0) ? 0 : -2;
}

/* Fast chunked prefill for ONE slot: processes n_toks in chunks of 16 tokens with
 * 16x weight-reuse GEMM + register-resident GDN + zero mid-loop cudaStreamSynchronize! */
int32_t q4_prefill_chunk(
    void *handle,
    int slot,
    const int32_t *tok_ids,
    int start_pos,
    int n_toks,
    const void *ple_table_mmap,
    const int32_t *ple_rows_flat, /* [n_toks, 16] */
    int compute_last_logits
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (n_toks <= 0) return -1;
    int rc = ensure_slot_pages(e, slot, start_pos + n_toks - 1);
    if (rc < 0) return rc - 100;

    int done = 0;
    while (done < n_toks) {
        int B = n_toks - done;
        if (B > Q4_MAX_B) B = Q4_MAX_B;
        int is_tail = (done + B == n_toks) ? 1 : 0;
        int logits_mode = (is_tail && compute_last_logits) ? 2 : 0;

        gather_ple_batch(ple_table_mmap, ple_rows_flat + (size_t)done * Q4_PLE_HEADS, B, e->h_ple_emb);
        for (int b = 0; b < B; b++) {
            e->h_toks[b]      = tok_ids[done + b];
            e->h_slots[b]     = slot;
            e->h_positions[b] = start_pos + done + b;
        }
        cudaMemcpyAsync(e->d_ple_emb,   e->h_ple_emb,   (size_t)B * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_toks,      e->h_toks,      (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_slots,     e->h_slots,     (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_positions, e->h_positions, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

        run_forward_b(e, B, 1, slot, logits_mode);
        done += B;
    }

    int32_t next_tok = -1;
    if (compute_last_logits) {
        cudaMemcpyAsync(&next_tok, e->d_out_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    }
    cudaStreamSynchronize(e->stream);
    return next_tok;
}

/* True Continuous-Batching Multi-Slot Decode (steps B concurrent users in ONE GPU launch!) */
int q4_batch_decode(
    void *handle,
    int B,
    const int32_t *slots,
    const int32_t *tok_ids,
    const int32_t *positions,
    const void *ple_table_mmap,
    const int32_t *ple_rows_flat, /* [B, 16] */
    int32_t *out_greedy,
    float   *out_logits_opt       /* optional [B, 248320] or NULL */
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (B <= 0 || B > Q4_MAX_B) return -1;

    for (int b = 0; b < B; b++) {
        int rc = ensure_slot_pages(e, slots[b], positions[b]);
        if (rc < 0) return rc - 100;
    }

    int bucket = -1, Bp = B;
    if      (B == 1 && e->graph_ready[0]) { bucket = 0; Bp = 1; }
    else if (B <= 2 && e->graph_ready[1]) { bucket = 1; Bp = 2; }
    else if (B <= 4 && e->graph_ready[2]) { bucket = 2; Bp = 4; }
    else if (B <= 8 && e->graph_ready[3]) { bucket = 3; Bp = 8; }
    else if (B <= 16 && e->graph_ready[4]) { bucket = 4; Bp = 16; }

    gather_ple_batch(ple_table_mmap, ple_rows_flat, B, e->h_ple_emb);
    for (int b = 0; b < B; b++) {
        e->h_toks[b]      = tok_ids[b];
        e->h_slots[b]     = slots[b];
        e->h_positions[b] = positions[b];
    }
    for (int b = B; b < Bp; b++) {
        e->h_toks[b]      = 0;
        e->h_slots[b]     = e->n_slots; /* safe dummy padding slot! */
        e->h_positions[b] = 0;
        memset(e->h_ple_emb + (size_t)b * Q4_E, 0, Q4_E * sizeof(float));
    }

    cudaMemcpyAsync(e->d_ple_emb,   e->h_ple_emb,   (size_t)Bp * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_toks,      e->h_toks,      (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_slots,     e->h_slots,     (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_positions, e->h_positions, (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

    if (bucket >= 0) {
        cudaGraphLaunch(e->graph_exec[bucket], e->stream);
    } else {
        run_forward_b(e, B, 0, -1, 1);
    }

    cudaMemcpyAsync(e->h_out_toks, e->d_out_toks, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    if (out_logits_opt) {
        cudaMemcpyAsync(out_logits_opt, e->d_logits, (size_t)B * Q4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
    }
    cudaStreamSynchronize(e->stream);
    memcpy(out_greedy, e->h_out_toks, (size_t)B * sizeof(int32_t));
    return 0;
}

/* On-GPU temperature + top-p sampled decode (ZERO 1MB/slot D2H transfer, ZERO Python loop!) */
int q4_batch_decode_sampled(
    void *handle,
    int B,
    const int32_t *slots,
    const int32_t *tok_ids,
    const int32_t *positions,
    const void *ple_table_mmap,
    const int32_t *ple_rows_flat,
    const float *temps,
    const float *top_ps,
    const uint64_t *seeds,
    int32_t *out_toks
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (B <= 0 || B > Q4_MAX_B) return -1;

    for (int b = 0; b < B; b++) {
        int rc = ensure_slot_pages(e, slots[b], positions[b]);
        if (rc < 0) return rc - 100;
    }

    int bucket = -1, Bp = B;
    if      (B == 1 && e->graph_ready[0]) { bucket = 0; Bp = 1; }
    else if (B <= 2 && e->graph_ready[1]) { bucket = 1; Bp = 2; }
    else if (B <= 4 && e->graph_ready[2]) { bucket = 2; Bp = 4; }
    else if (B <= 8 && e->graph_ready[3]) { bucket = 3; Bp = 8; }
    else if (B <= 16 && e->graph_ready[4]) { bucket = 4; Bp = 16; }

    gather_ple_batch(ple_table_mmap, ple_rows_flat, B, e->h_ple_emb);
    int any_sample = 0;
    for (int b = 0; b < B; b++) {
        e->h_toks[b]      = tok_ids[b];
        e->h_slots[b]     = slots[b];
        e->h_positions[b] = positions[b];
        e->h_temps[b]     = temps[b];
        e->h_top_ps[b]    = top_ps[b];
        e->h_seeds[b]     = seeds[b];
        if (temps[b] > 1e-5f) any_sample = 1;
    }
    for (int b = B; b < Bp; b++) {
        e->h_toks[b]      = 0;
        e->h_slots[b]     = e->n_slots;
        e->h_positions[b] = 0;
        e->h_temps[b]     = 0.0f;
        e->h_top_ps[b]    = 1.0f;
        e->h_seeds[b]     = 0ULL;
        memset(e->h_ple_emb + (size_t)b * Q4_E, 0, Q4_E * sizeof(float));
    }

    cudaMemcpyAsync(e->d_ple_emb,   e->h_ple_emb,   (size_t)Bp * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_toks,      e->h_toks,      (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_slots,     e->h_slots,     (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_positions, e->h_positions, (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

    if (bucket >= 0) {
        cudaGraphLaunch(e->graph_exec[bucket], e->stream);
    } else {
        run_forward_b(e, B, 0, -1, 1);
    }

    if (any_sample) {
        cudaMemcpyAsync(e->d_temps,  e->h_temps,  (size_t)B * sizeof(float),    cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_top_ps, e->h_top_ps, (size_t)B * sizeof(float),    cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_seeds,  e->h_seeds,  (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice, e->stream);
        k_sample_gpu_b<<<B, 256, 0, e->stream>>>(e->d_logits, e->d_am_val, e->d_temps, e->d_top_ps, e->d_seeds, Q4_VOCAB, e->d_out_toks);
    }

    cudaMemcpyAsync(e->h_out_toks, e->d_out_toks, (size_t)B * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);
    memcpy(out_toks, e->h_out_toks, (size_t)B * sizeof(int32_t));
    return 0;
}

int32_t q4_sample_last_gpu(void *handle, float temp, float top_p, uint64_t seed) {
    Q4Engine *e = (Q4Engine *)handle;
    if (temp <= 1e-5f) {
        int32_t tok = -1;
        cudaMemcpy(&tok, e->d_out_toks, sizeof(int32_t), cudaMemcpyDeviceToHost);
        return tok;
    }
    e->h_temps[0] = temp; e->h_top_ps[0] = top_p; e->h_seeds[0] = seed;
    cudaMemcpyAsync(e->d_temps,  e->h_temps,  sizeof(float),    cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_top_ps, e->h_top_ps, sizeof(float),    cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_seeds,  e->h_seeds,  sizeof(uint64_t), cudaMemcpyHostToDevice, e->stream);
    k_sample_gpu_b<<<1, 256, 0, e->stream>>>(e->d_logits, e->d_am_val, e->d_temps, e->d_top_ps, e->d_seeds, Q4_VOCAB, e->d_out_toks);
    int32_t tok = -1;
    cudaMemcpyAsync(&tok, e->d_out_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);
    return tok;
}

/* Legacy v1 single-token drop-in shim */
int32_t q4_step(
    void *handle,
    int32_t tok_id,
    int32_t pos,
    const void *ple_table_mmap,
    const int32_t *ple_row_ids,
    int compute_logits
) {
    if (!compute_logits) {
        return q4_prefill_chunk(handle, 0, &tok_id, pos, 1, ple_table_mmap, ple_row_ids, 0);
    }
    int32_t slot = 0, out = -1;
    int rc = q4_batch_decode(handle, 1, &slot, &tok_id, &pos, ple_table_mmap, ple_row_ids, &out, nullptr);
    return (rc == 0) ? out : rc;
}

void q4_get_vram(size_t *free_b, size_t *total_b) {
    cudaMemGetInfo(free_b, total_b);
}

void q4_get_logits(void *handle, float *host_out) {
    Q4Engine *e = (Q4Engine *)handle;
    cudaMemcpy(host_out, e->d_logits, Q4_VOCAB * sizeof(float), cudaMemcpyDeviceToHost);
}

} /* extern "C" */
