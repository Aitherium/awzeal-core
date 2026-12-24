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
 *          or kv_quant=2 ("tq3": Hadamarized 3-bit, per-32-dim FP16 group scale, 320 KiB/64-tok page -> 5.00 GiB @ 1M,
 *          dequantized ONLY in registers inside k_qsa_flash_split_paged_b -- zero FP16 K/V expansion in VRAM)
 *          or kv_quant=3 (\"k16v3\": EXACT FP16 K (bit-identical to kv_quant=0 K, un-rotated q.k scores) + tq3 3-bit Hadamarized
 *          V; 624 B/token/head-record -> 820 KiB/64-tok page -> 12.81 GiB @ 1M. Rationale: key quantization, not value
 *          quantization, causes tq3's look-alike-distractor misses at 64K-128K, see kv3/RESULTS.md)
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#ifdef _MSC_VER
#include <intrin.h>
#ifndef _OFF_T_DEFINED
typedef __int64 off_t;
#define _OFF_T_DEFINED
#endif
#define fseeko _fseeki64
#define ftello _ftelli64
#endif
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>

#define GGML_F32     0
#define GGML_F16     1
#define GGML_Q5_0    6
#define GGML_Q5_1    7
#define GGML_Q8_0    8
#define GGML_Q4_K    12
#define GGML_Q6_K    14
#define GGML_IQ4_NL  20
#define GGML_BF16    30
#define GGML_PTQ1_0  143
#define GGML_LB2_BIN 150  /* sub-1-bit binary low-rank records (awzeal_lb2.cu / lb2_export.py) */

#define Q4_N_LAYERS       40
#define Q4_N_RECR         30
#define Q4_N_QSA          10
#define Q4_E              2048
#define Q4_HC             4
#define Q4_HC_DIM         8192
#define Q4_HC_LR          256
#define Q4_N_EXP          256  /* MAX routed experts per layer (compile-time buffer/block bound) */
#define Q4_MAX_EXP        Q4_N_EXP
/* Dynamic expert count (awzeal dynexp): the LIVE routed-expert count is Q4Engine::n_exp, bound once per engine from
 * the GGUF (qwen4exp.expert_count via q4_set_n_experts, or inferred from ffn_gate_inp / LB2 tensor sizes). Supported:
 * Q4_TOPK <= n_exp <= 256 (64 / 128 / 256 verified). n_exp == 256 is bit-identical to the fixed-256 engine. */
#define Q4_TOPK           8
#define Q4_TOPK_MAX       16   /* runtime AWZEAL_MOE_TOPK upper bound (supports k=4, k=8, k=16 + Eq. 4 rescale) */
#define Q4_ROUTING_GRAPH_SLOTS 4  /* cached decode CUDA-graph profiles keyed by (moe_top_k, moe_eq4_rescale) */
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
/* tq3 (kv_quant == 2) per-(token, kv-head) record, K and V each:
 *   codes  : 96 B = 24 x uint32 words: bytes [0,64)  = low 2 bits of dim d at byte d>>2, bits 2*(d&3)  (tq2 layout)
 *                                       bytes [64,96) = high bit of dim d at byte 64+(d>>3), bit d&7
 *   scales : 8 x FP16, one symmetric mid-rise step per 32-dim group (group g = dims 32g..32g+31 = lanes 4g..4g+3)
 *   value  : x_hat[d] = (code[d] - 3.5) * scale[d>>5]   (Hadamard domain, same FWHT-256 as tq2) */
#define Q4_QSA_HD3B       96   /* 256 * 3 / 8 bytes for 3-bit tq3 codes */
#define Q4_QSA_TQ3_G      8    /* FP16 group scales per 256-dim head vector (32 dims / group) */
/* k16v3 (kv_quant == 3) per-(token, kv-head) record: K = 256 x FP16 (512 B, exactly the fp16 path, NOT rotated);
 *   V = the tq3 record above (96 B codes + 8 x FP16 steps = 112 B, Hadamard domain). Total 624 B (fp16 1024 B, tq3 224 B). */
#define Q4_KV_FMT_FP16    0
#define Q4_KV_FMT_TQ2     1
#define Q4_KV_FMT_TQ3     2
#define Q4_KV_FMT_K16V3   3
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
#ifndef AWZEAL_PREFIX_KV_BUILD
#define AWZEAL_PREFIX_KV_BUILD 1
#endif
#ifndef AWZEAL_DET_TOPK
#define AWZEAL_DET_TOPK 1
#endif
#ifndef Q4_MAX_B
#define Q4_MAX_B          64
#endif
#define Q4_IDX_HIST_BINS  1024
#define Q4_TC_W_ELEMS     (16u * 1024u * 1024u) /* 32 MiB BF16 strip dequant scratch for cuBLAS Tensor-Core prefill */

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

struct block_q5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
};

#ifndef AWZEAL_BLOCK_Q8_0_DEFINED
#define AWZEAL_BLOCK_Q8_0_DEFINED
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
#endif

struct block_iq4_nl {
    uint16_t d;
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
static_assert(sizeof(block_q5_1) == 24,  "block_q5_1 must be 24 B");
static_assert(sizeof(block_q8_0) == 34,  "block_q8_0 must be 34 B");
static_assert(sizeof(block_iq4_nl) == 18,"block_iq4_nl must be 18 B");
static_assert(sizeof(block_ptq1_0) == 28,"block_ptq1_0 must be 28 B");

static const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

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

/* Hadamarized 3-bit (tq3) pack for D=256, blockDim.x == 256, thread i owns dim i, warp w owns group w (32 dims).
 * Symmetric mid-rise uniform quantizer per group: step s = absmax/3.5 rounded to FP16 (the stored FP16 step is the one
 * used for coding, so encode/decode agree exactly), code = clamp(floor(x/s + 4), 0, 7), x_hat = (code - 3.5) * s.
 * Packing is pure warp-shuffle/ballot: no shared scratch beyond the FWHT buffer. dst_q: 96 B (4-byte aligned),
 * dst_s: 8 halves. */
static __device__ __forceinline__ void d_tq3_pack_256(
    float *s, uint8_t *dst_q, __half *dst_s, uint32_t i
) {
    d_fwht_256(s, i);
    const float x = s[i];
    const uint32_t lane = i & 31u, wid = i >> 5;
    float amax = fabsf(x);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const __half sh = __float2half(amax * (1.0f / 3.5f));
    const float  sc = __half2float(sh);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int c = (int)floorf(fmaf(x, inv, 4.0f));
    c = min(max(c, 0), 7);
    /* low 2 bits: 16 dims per uint32 word (OR-reduce inside each 16-lane half) */
    uint32_t lo = ((uint32_t)c & 3u) << (2u * (lane & 15u));
    #pragma unroll
    for (int off = 1; off < 16; off <<= 1) lo |= __shfl_xor_sync(0xFFFFFFFFu, lo, off);
    /* high bit: one ballot = 32 dims = one uint32 word */
    const uint32_t hi = __ballot_sync(0xFFFFFFFFu, (c >> 2) & 1);
    uint32_t *w = reinterpret_cast<uint32_t *>(dst_q);
    if (lane == 0u)  { w[2u * wid] = lo; w[16u + wid] = hi; dst_s[wid] = sh; }
    if (lane == 16u) { w[2u * wid + 1u] = lo; }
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

static void launch_gemm_b_tile(const void *W, int wtype, const float *X, float *Y, int M, int K, int B, float scale, cudaStream_t st) {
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

static void launch_gemm_b(const void *W, int wtype, const float *X, float *Y, int M, int K, int B, float scale, cudaStream_t st) {
    for (int off = 0; off < B; off += 16) {
        int b_sub = (B - off > 16) ? 16 : (B - off);
        launch_gemm_b_tile(W, wtype, X + (size_t)off * K, Y + (size_t)off * M, M, K, b_sub, scale, st);
    }
}

/* =========================== Tensor-Core Prefill GEMM Helpers =========================== */

__global__ void k_f32_to_bf16(const float * __restrict__ src, __nv_bfloat16 * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16(src[i]);
}

__global__ void k_dequant_q4k_to_bf16(
    const block_q4_K * __restrict__ W,
    __nv_bfloat16 * __restrict__ out,
    int M_strip, int K
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = K >> 8;
    const int total_blks = M_strip * nb;
    const int gblk = blockIdx.x * WARPS_PER_BLK + wid;
    if (gblk >= total_blks) return;
    const int r  = gblk / nb;
    const int bi = gblk - r * nb;
    const block_q4_K *blk = W + gblk;
    const float d   = d_fp16(__ldg(&blk->d));
    const float min = d_fp16(__ldg(&blk->dmin));
    __nv_bfloat16 *dst = out + (size_t)r * K + ((size_t)bi << 8);
    #pragma unroll
    for (int g = 0; g < 4; g++) {
        uint8_t sc1, m1, sc2, m2;
        get_scale_min_k4(g * 2 + 0, blk->scales, sc1, m1);
        get_scale_min_k4(g * 2 + 1, blk->scales, sc2, m2);
        const float d1 = d * (float)sc1, mm1 = min * (float)m1;
        const float d2 = d * (float)sc2, mm2 = min * (float)m2;
        const uint8_t qv = __ldg(&blk->qs[g * 32 + lane]);
        dst[g * 64 + lane]      = __float2bfloat16(d1 * (float)(qv & 0x0F) - mm1);
        dst[g * 64 + 32 + lane] = __float2bfloat16(d2 * (float)(qv >> 4)   - mm2);
    }
}

__global__ void k_dequant_q6k_to_bf16(
    const block_q6_K * __restrict__ W,
    __nv_bfloat16 * __restrict__ out,
    int M_strip, int K
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nb   = K >> 8;
    const int total_blks = M_strip * nb;
    const int gblk = blockIdx.x * WARPS_PER_BLK + wid;
    if (gblk >= total_blks) return;
    const int r  = gblk / nb;
    const int bi = gblk - r * nb;
    const block_q6_K *blk = W + gblk;
    const float d = d_fp16(__ldg(&blk->d));
    const int is = lane >> 4;
    __nv_bfloat16 *dst = out + (size_t)r * K + ((size_t)bi << 8);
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
        __nv_bfloat16 *dh = dst + half * 128 + lane;
        dh[0]  = __float2bfloat16(w1);
        dh[32] = __float2bfloat16(w2);
        dh[64] = __float2bfloat16(w3);
        dh[96] = __float2bfloat16(w4);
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
    const float * __restrict__ d_ext_emb,   /* [B, E] or NULL */
    const uint8_t * __restrict__ d_use_ext, /* [B] or NULL */
    float * __restrict__ res_hc, /* [B, HC, E] */
    int E, int HC
) {
    int tid = threadIdx.x;
    int bi  = blockIdx.x;
    int b   = blockIdx.y;
    int idx = (bi << 8) + tid;
    float val;
    if (d_use_ext && d_use_ext[b]) {
        val = d_ext_emb[(size_t)b * E + idx];
    } else {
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
        val = (d * (float)sc) * (float)q - (min * (float)m);
    }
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
    __shared__ float4 s_st[32][33]; /* 32 rows x 32 float4 (+1 bank pad): 100% coalesced 128B sectors, 0 bank conflicts */
    float4 *blk4 = (float4 *)(state_all + ((size_t)h * 128 + jg * 32) * 128);
    #pragma unroll 4
    for (int r = 0; r < 32; r++) s_st[r][tid] = blk4[r * 32 + tid];
    __syncthreads();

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
    #pragma unroll 4
    for (int r = 0; r < 32; r++) blk4[r * 32 + tid] = s_st[r][tid];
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

    __shared__ float4 s_st[32][33]; /* 32 rows x 32 float4 (+1 bank pad): 100% coalesced load/store */
    __shared__ float s_q[128], s_k[128];

    float4 *blk4 = (float4 *)(state_slot + ((size_t)h * 128 + jg * 32) * 128);
    #pragma unroll 4
    for (int r = 0; r < 32; r++) s_st[r][tid] = blk4[r * 32 + tid];
    __syncthreads();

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
    for (int r = 0; r < 32; r++) blk4[r * 32 + tid] = s_st[r][tid];
}

/* =========================== QSA Paged KV + Native Sparse Indexer =========================== */

/* Qwen4-35B-A3B 3D Interleaved M-RoPE (sections = [11, 11, 10] over 32 rotated pairs = 64 dims) */
static __device__ __forceinline__ int q4_imrope_select_pos(int pair_idx, int pt, int ph, int pw) {
    int m = pair_idx % 3;
    if (m == 1 && pair_idx < 33) return ph;
    if (m == 2 && pair_idx < 30) return pw;
    return pt;
}

/* Paged QK-Norm + NeoX Partial RoPE (64 dims, 1D or 3D Interleaved M-RoPE) + TurboQuant / FP16 KV Store.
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
    const int32_t * __restrict__ d_pos_thw,         /* [B, 3] or NULL */
    const int32_t * __restrict__ d_slot_rope_delta, /* [n_slots+1] */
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
        int rpos = d_pos_thw
            ? q4_imrope_select_pos(i, d_pos_thw[3 * b + 0], d_pos_thw[3 * b + 1], d_pos_thw[3 * b + 2])
            : (pos - (d_slot_rope_delta ? d_slot_rope_delta[slot] : 0));
        double theta = (double)rpos * pow((double)rope_base, -2.0 * (double)i / (double)Q4_QSA_ROT);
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
        } else if (kv_quant == Q4_KV_FMT_K16V3) {
            /* K exactly as the fp16 path (post-norm/RoPE, un-rotated); only V goes through FWHT-256 + 3-bit packing */
            kv_k16[head_idx * Q4_QSA_HD + i] = __float2half(s_v[i]);
            __syncthreads();
            s_v[i] = vb[i];
            __syncthreads();
            d_tq3_pack_256(s_v, kv_vq + head_idx * Q4_QSA_HD3B, kv_vs + head_idx * Q4_QSA_TQ3_G, (uint32_t)i);
        } else if (kv_quant == 2) {
            d_tq3_pack_256(s_v, kv_kq + head_idx * Q4_QSA_HD3B, kv_ks + head_idx * Q4_QSA_TQ3_G, (uint32_t)i);
            __syncthreads();
            s_v[i] = vb[i];
            __syncthreads();
            d_tq3_pack_256(s_v, kv_vq + head_idx * Q4_QSA_HD3B, kv_vs + head_idx * Q4_QSA_TQ3_G, (uint32_t)i);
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
    const int32_t * __restrict__ d_pos_thw,         /* [B, 3] or NULL */
    int32_t * __restrict__ d_qsa_pool_thw0,         /* [n_slots+1, 10, 4] */
    const int32_t * __restrict__ d_slot_rope_delta, /* [n_slots+1] */
    int B, int is_chunk, float eps, float rope_base
) {
    const int i = threadIdx.x; /* 0..127 */
    const int b_start = is_chunk ? 0 : blockIdx.x;
    const int b_end   = is_chunk ? B : (blockIdx.x + 1);
    const int half_r = Q4_QSA_ROT >> 1;
    const double inv_freq = (i < half_r) ? pow((double)rope_base, -2.0 * (double)i / (double)Q4_QSA_ROT) : 0.0;
    __shared__ float s_v[128];
    __shared__ double s_rms[4];

    for (int b = b_start; b < b_end; b++) {
        const int slot = d_slots[b];
        const int pos  = d_positions[b];
        const int sub  = pos & 3;
        float *acc = k_raw_acc_base + (((size_t)slot * Q4_N_QSA + q_slot) * 4) * Q4_QSA_IDX_D;
        int32_t *thw0 = d_qsa_pool_thw0 ? (d_qsa_pool_thw0 + ((size_t)slot * Q4_N_QSA + q_slot) * 4) : nullptr;
        if (sub == 0 && d_pos_thw && thw0 && i < 4) {
            thw0[i] = (i < 3) ? d_pos_thw[3 * b + i] : pos;
        }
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
            if (i < half_r) {
                int rpos = (thw0 && thw0[3] == pos - 3)
                    ? q4_imrope_select_pos(i, thw0[0], thw0[1], thw0[2])
                    : ((pos - 3) - (d_slot_rope_delta ? d_slot_rope_delta[slot] : 0));
                float sn, cs;
                sincosf((float)((double)rpos * inv_freq), &sn, &cs);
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
    const int32_t * __restrict__ d_slots,
    const int32_t * __restrict__ d_positions,
    const int32_t * __restrict__ d_pos_thw,         /* [B, 3] or NULL */
    const int32_t * __restrict__ d_slot_rope_delta, /* [n_slots+1] */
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
        int rpos = d_pos_thw
            ? q4_imrope_select_pos(i, d_pos_thw[3 * b + 0], d_pos_thw[3 * b + 1], d_pos_thw[3 * b + 2])
            : (pos - (d_slot_rope_delta ? d_slot_rope_delta[d_slots[b]] : 0));
        double theta = (double)rpos * pow((double)rope_base, -2.0 * (double)i / (double)Q4_QSA_ROT);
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

/* Tiled SMEM Batched QSA Sparse Indexer for chunked prefill (is_chunk==1, single slot):
 * Loads each pool_k[pb] ONCE from VRAM and scores against BT=16 prompt tokens in SMEM ->
 * 16x reduction in pool_k DRAM bandwidth at 32K..1M context, 100% FP32 bit-exact!
 * Grid = (64, (B + BT - 1) / BT), Block = (256 = 8 warps, 1 warp per pool). */
template<int BT>
__global__ void k_qsa_idx_score_tiled_b(
    const float * __restrict__ q_idx,       /* [B, 4, 128] */
    const __half * __restrict__ pool_k_base,/* [max_pages, 10, 16, 128] */
    const int32_t * __restrict__ d_page_table,
    int max_lpages, int q_slot,
    int chunk_slot,
    const int32_t * __restrict__ d_positions,
    float * __restrict__ d_scores,          /* [B, max_pools] */
    uint32_t * __restrict__ d_max_score_u,  /* [B] */
    int max_pools, int B
) {
    const int b0   = blockIdx.y * BT;
    const int bt_n = min(BT, B - b0);
    if (bt_n <= 0) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ int s_np[BT];
    if (tid < bt_n) s_np[tid] = (d_positions[b0 + tid] + 1) >> 2;
    __syncthreads();

    const int max_np = s_np[bt_n - 1];
    if (max_np <= Q4_QSA_TOPK_POOLS) return;

    __shared__ float sq[BT][4][128]; /* BT=16 -> 32 KiB SMEM (exact FP32) */
    const int tot_q = bt_n * 512;
    const float *q_base = q_idx + (size_t)b0 * 512;
    for (int i = tid; i < tot_q; i += 256) {
        ((float *)sq)[i] = q_base[i];
    }
    __syncthreads();

    const float scale = rsqrtf((float)Q4_QSA_IDX_D);
    const int32_t *pt = d_page_table + (size_t)chunk_slot * max_lpages;
    float local_max[BT];
    #pragma unroll
    for (int tb = 0; tb < BT; tb++) local_max[tb] = 0.0f;

    const int stride = gridDim.x * 8;
    for (int pb = blockIdx.x * 8 + wid; pb < max_np; pb += stride) {
        const int lp   = pb >> 4;
        const int p_in = pb & 15;
        const int phys = pt[lp];
        const __half *pk = pool_k_base + ((((size_t)phys * Q4_N_QSA + q_slot) * Q4_POOL_PER_PAGE) + p_in) * Q4_QSA_IDX_D;
        const float k0 = __half2float(pk[lane +  0]);
        const float k1 = __half2float(pk[lane + 32]);
        const float k2 = __half2float(pk[lane + 64]);
        const float k3 = __half2float(pk[lane + 96]);

        for (int tb = 0; tb < bt_n; tb++) {
            const int np = s_np[tb];
            if (np <= Q4_QSA_TOPK_POOLS || pb >= np) continue;
            float total = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; h++) {
                float d = sq[tb][h][lane +  0] * k0 + sq[tb][h][lane + 32] * k1 +
                          sq[tb][h][lane + 64] * k2 + sq[tb][h][lane + 96] * k3;
                d = warp_sum(d);
                if (d > 0.0f) total += d;
            }
            if (lane == 0) {
                float sc = total * scale;
                d_scores[(size_t)(b0 + tb) * max_pools + pb] = sc;
                if (sc > local_max[tb]) local_max[tb] = sc;
            }
        }
    }
    if (lane == 0) {
        for (int tb = 0; tb < bt_n; tb++) {
            if (local_max[tb] > 0.0f) {
                atomicMax(&d_max_score_u[b0 + tb], __float_as_uint(local_max[tb]));
            }
        }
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

/* Warp-parallel O(log 32) threshold finder over 1024 histogram bins. Grid=(B), Block=(32). */
__global__ void k_qsa_idx_find_thresh_b(
    const uint32_t * __restrict__ d_hist,
    const uint32_t * __restrict__ d_max_score_u,
    const int32_t * __restrict__ d_positions,
    int32_t * __restrict__ d_thresh_bin, /* [B] */
    int32_t * __restrict__ d_eq_budget   /* [B] */
) {
    const int b    = blockIdx.x;
    const int lane = threadIdx.x; /* 0..31 */
    const int n_pools = (d_positions[b] + 1) >> 2;
    if (n_pools <= Q4_QSA_TOPK_POOLS) return;
    if (__uint_as_float(d_max_score_u[b]) <= 0.0f) {
        if (lane == 0) {
            d_thresh_bin[b] = -1;
            d_eq_budget[b]  = 0;
        }
        return;
    }
    const uint32_t *h = d_hist + (size_t)b * Q4_IDX_HIST_BINS;
    const int hi = (Q4_IDX_HIST_BINS - 1) - lane * 32;
    const int lo = hi - 31;
    uint32_t my_sum = 0u;
    #pragma unroll 4
    for (int k = hi; k >= lo; k--) my_sum += h[k];

    uint32_t inc = my_sum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t up = __shfl_up_sync(0xFFFFFFFFu, inc, off);
        if (lane >= off) inc += up;
    }
    const uint32_t excl = inc - my_sum;
    if (excl < (uint32_t)Q4_QSA_TOPK_POOLS && inc >= (uint32_t)Q4_QSA_TOPK_POOLS) {
        uint32_t acc = excl;
        for (int k = hi; k >= lo; k--) {
            if (acc + h[k] >= (uint32_t)Q4_QSA_TOPK_POOLS) {
                d_thresh_bin[b] = k;
                d_eq_budget[b]  = (int32_t)((uint32_t)Q4_QSA_TOPK_POOLS - acc);
                break;
            }
            acc += h[k];
        }
    } else if (lane == 31 && inc < (uint32_t)Q4_QSA_TOPK_POOLS) {
        d_thresh_bin[b] = 0;
        d_eq_budget[b]  = (int32_t)((uint32_t)Q4_QSA_TOPK_POOLS - inc);
    }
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
    /* q is rotated only when K is stored in the Hadamard domain (tq2/tq3); fp16 and k16v3 keep exact un-rotated K */
    const bool k_rot = (kv_quant == Q4_KV_FMT_TQ2 || kv_quant == Q4_KV_FMT_TQ3);
    if (k_rot) d_fwht_256(s_q, (uint32_t)tid);

    float q_reg[8];
    float o_w[8] = {0,0,0,0,0,0,0,0};
    if (k_rot) {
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
        } else if (kv_quant == Q4_KV_FMT_K16V3) {
            /* k16v3: exact FP16 K score (un-rotated q, same lane+32k layout/ordering as the fp16 path) + tq3 V accumulated
             * in the Hadamard domain (o_w[k] = dim lane*8+k; the inverse FWHT is applied once in k_qsa_flash_merge_gate_b). */
            const __half *kt = kv_k16 + head_idx * Q4_QSA_HD;
            float score = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) score = fmaf(q_reg[k], __half2float(kt[lane + k * 32]), score);
            score = warp_sum(score);
            float m_new = fmaxf(m_w, score);
            float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
            const uint8_t *vr = kv_vq + head_idx * Q4_QSA_HD3B;
            const uint32_t vlo = reinterpret_cast<const uint16_t *>(vr)[lane];
            const uint32_t vhi = vr[64 + lane];
            const float    wv  = p * __half2float(kv_vs[head_idx * Q4_QSA_TQ3_G + (lane >> 2)]);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint32_t c = ((vlo >> (2 * k)) & 3u) | (((vhi >> k) & 1u) << 2);
                o_w[k] = fmaf(o_w[k], alpha, wv * ((float)c - 3.5f));
            }
            m_w = m_new;
        } else if (kv_quant == 2) {
            /* tq3: register-fused 3-bit dequant. Lane owns Hadamard dims lane*8..lane*8+7 = 16 low bits (one
             * coalesced uint16 per lane = 64 B/warp) + 8 high bits (one byte per lane = 32 B/warp) + its group's FP16
             * step (group = lane>>2). Codes are expanded to floats in registers only; nothing is written back. */
            const uint8_t *kr = kv_kq + head_idx * Q4_QSA_HD3B;
            const uint8_t *vr = kv_vq + head_idx * Q4_QSA_HD3B;
            const uint32_t klo = reinterpret_cast<const uint16_t *>(kr)[lane];
            const uint32_t khi = kr[64 + lane];
            const float    ks  = __half2float(kv_ks[head_idx * Q4_QSA_TQ3_G + (lane >> 2)]);
            float dot = 0.0f;
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint32_t c = ((klo >> (2 * k)) & 3u) | (((khi >> k) & 1u) << 2);
                dot = fmaf((float)c - 3.5f, q_reg[k], dot);
            }
            dot = warp_sum(dot * ks);
            float score = dot * scale;
            float m_new = fmaxf(m_w, score);
            float alpha = (m_w == -INFINITY) ? 0.0f : expf(m_w - m_new);
            float p = expf(score - m_new);
            l_w = l_w * alpha + p;
            const uint32_t vlo = reinterpret_cast<const uint16_t *>(vr)[lane];
            const uint32_t vhi = vr[64 + lane];
            const float    wv  = p * __half2float(kv_vs[head_idx * Q4_QSA_TQ3_G + (lane >> 2)]);
            #pragma unroll
            for (int k = 0; k < 8; k++) {
                const uint32_t c = ((vlo >> (2 * k)) & 3u) | (((vhi >> k) & 1u) << 2);
                o_w[k] = fmaf(o_w[k], alpha, wv * ((float)c - 3.5f));
            }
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
    if (kv_quant >= 1) {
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
    if (kv_quant >= 1) d_fwht_256(s_v, (uint32_t)tid);
    float g = d_sigmoid(q_full[(size_t)b * 8192 + h * (2 * Q4_QSA_HD) + Q4_QSA_HD + tid]);
    attn_out[(size_t)b * 4096 + h * Q4_QSA_HD + tid] = s_v[tid] * g;
}

/* =========================== Parallel MoE + Shared Expert =========================== */

/* Parallel warp-shuffle Top-8 router select + ONCE-per-token shared-expert sigmoid gate!
 * Grid = (B), Block = (256 threads) — replaces serial 2048-iter tid==0 loop AND 2048x redundant dot! */
__global__ void k_moe_router_select_and_shgate_b(
    const float * __restrict__ logits,    /* [B, n_exp] */
    const float * __restrict__ sh_gate_w, /* [2048] F32 */
    const float * __restrict__ x_in,      /* [B, 2048] */
    int32_t * __restrict__ topk_ids,      /* [B, top_k] */
    float   * __restrict__ topk_w,        /* [B, top_k] */
    float   * __restrict__ d_sh_gate,     /* [B] */
    int n_exp,                            /* live routed experts (<= 256); logits row stride */
    int top_k = Q4_TOPK,                  /* active routed experts at test time (1..Q4_TOPK_MAX) */
    int eq4_rescale = 0                   /* EMNLP 2026 "Watch Your Norms" Eq. 4: denom = sum(top_8(p)) */
) {
    const int b    = blockIdx.x;
    const int tid  = threadIdx.x; /* 0..255 (threads >= n_exp are inert padding lanes) */
#ifdef AWZEAL_TEST_ROUTER_MASK
    /* TEST-ONLY reference build (test_dynexp_parity.py permref): 256-row router, lanes >= MASK treated as padding */
    const bool live = tid < (AWZEAL_TEST_ROUTER_MASK);
#else
    const bool live = tid < n_exp;
#endif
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

    /* 2. Softmax over n_exp router logits (padding lanes: -FLT_MAX in the max, exactly 0 mass, never selected) */
    float val = live ? logits[(size_t)b * n_exp + tid] : -FLT_MAX;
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
    float ex = live ? expf(val - s_red[0]) : 0.0f;
    float sm = warp_sum(ex);
    if (lane == 0) s_red[wid] = sm;
    __syncthreads();
    if (tid == 0) {
        float g = 0.0f;
        for (int w = 0; w < 8; w++) g += s_red[w];
        s_red[0] = 1.0f / g;
    }
    __syncthreads();

    float p = live ? ex * s_red[0] : -4.0f;
    __shared__ float   s_topw[Q4_TOPK_MAX];
    __shared__ int32_t s_topi[Q4_TOPK_MAX];

    /* 3. Parallel sel_k-round warp-shuffle argmax.
     *    When eq4_rescale != 0 and top_k < Q4_TOPK (e.g., k=4), select Q4_TOPK (=8) so
     *    the exact trained top-8 probability sum is available for Eq. 4 denominator. */
    int sel_k = (eq4_rescale && top_k < Q4_TOPK) ? Q4_TOPK : top_k;
    if (sel_k > n_exp) sel_k = n_exp;
    if (sel_k > Q4_TOPK_MAX) sel_k = Q4_TOPK_MAX;
    for (int k = 0; k < sel_k; k++) {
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
        /* Eq. 4 (Ebing & Glavas, EMNLP 2026):
         *   alpha = sum(top_r(p)) / sum(top_8(p))
         *   w_routed = renorm(top_r(p)) * alpha = top_r(p) / sum(top_8(p)) */
        int denom_k = (eq4_rescale && top_k != Q4_TOPK)
                      ? ((Q4_TOPK < sel_k) ? Q4_TOPK : sel_k)
                      : top_k;
        if (denom_k > sel_k) denom_k = sel_k;
        float wsum = 0.0f;
        for (int k = 0; k < denom_k; k++) wsum += s_topw[k];
        float inv = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        for (int k = 0; k < top_k; k++) {
            topk_ids[(size_t)b * top_k + k] = s_topi[k];
            topk_w  [(size_t)b * top_k + k] = s_topw[k] * inv;
        }
    }
}

/* Opt-in expert-routing profiler (dynexp; q4_route_stats_enable). Grid = (B), Block = (256). Re-derives the exact
 * softmax of the router kernel and accumulates per-(layer, expert): full softmax mass, renormalised top-k mass and
 * top-k selection count. NEVER launched unless enabled, so the serving forward is untouched (bit-exact). */
__global__ void k_route_stats_b(
    const float * __restrict__ logits, int n_exp,
    const int32_t * __restrict__ topk_ids, const float * __restrict__ topk_w,
    float * __restrict__ soft_mass, float * __restrict__ topk_mass, unsigned int * __restrict__ topk_cnt,
    int top_k = Q4_TOPK
) {
    const int b = blockIdx.x, tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    const bool live = tid < n_exp;
    __shared__ float s_red[8];
    float val = live ? logits[(size_t)b * n_exp + tid] : -FLT_MAX;
    float mx = val;
    for (int off = 16; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, off));
    if (lane == 0) s_red[wid] = mx;
    __syncthreads();
    if (tid == 0) { float g = s_red[0]; for (int w = 1; w < 8; w++) g = fmaxf(g, s_red[w]); s_red[0] = g; }
    __syncthreads();
    const float gmx = s_red[0];
    __syncthreads();
    float ex = live ? expf(val - gmx) : 0.0f;
    float sm = warp_sum(ex);
    if (lane == 0) s_red[wid] = sm;
    __syncthreads();
    if (tid == 0) { float g = 0.0f; for (int w = 0; w < 8; w++) g += s_red[w]; s_red[0] = 1.0f / g; }
    __syncthreads();
    if (live) atomicAdd(&soft_mass[tid], ex * s_red[0]);
    if (tid < top_k) {
        const int id = topk_ids[(size_t)b * top_k + tid];
        atomicAdd(&topk_mass[id], topk_w[(size_t)b * top_k + tid]);
        atomicAdd(&topk_cnt[id], 1u);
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
    const int32_t * __restrict__ topk_ids, /* [B, top_k] */
    float * __restrict__ act_out, /* [B, top_k, 512] */
    int top_k = Q4_TOPK
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.y;
    const int global_row = blockIdx.x * WARPS_PER_BLK + wid;
    const int k = global_row / Q4_MOE_INTER;
    const int r = global_row - k * Q4_MOE_INTER;
    if (k >= top_k) return;
    const int e_slot = topk_ids[(size_t)b * top_k + k];
    const size_t row_idx = (size_t)e_slot * Q4_MOE_INTER + r;
    const size_t blk_stride = Q4_E >> 7;
    const float *xb = X_rot + (size_t)b * Q4_E;
    float g = dot_row_ptq1_warp(W_gate + row_idx * blk_stride, xb, Q4_E, lane);
    float u = dot_row_ptq1_warp(W_up   + row_idx * blk_stride, xb, Q4_E, lane);
    if (lane == 0) act_out[((size_t)b * top_k + k) * Q4_MOE_INTER + r] = d_silu(g) * u;
}

__global__ void k_moe_gate_up_swiglu_q4k_b(
    const block_q4_K * __restrict__ W_gate,
    const block_q4_K * __restrict__ W_up,
    const float * __restrict__ X,
    const int32_t * __restrict__ topk_ids,
    float * __restrict__ act_out,
    int top_k = Q4_TOPK
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.y;
    const int global_row = blockIdx.x * WARPS_PER_BLK + wid;
    const int k = global_row / Q4_MOE_INTER;
    const int r = global_row - k * Q4_MOE_INTER;
    if (k >= top_k) return;
    const int e_slot = topk_ids[(size_t)b * top_k + k];
    const size_t row_idx = (size_t)e_slot * Q4_MOE_INTER + r;
    const size_t blk_stride = Q4_E >> 8;
    const float *xb = X + (size_t)b * Q4_E;
    float g = dot_row_q4_K_warp(W_gate + row_idx * blk_stride, xb, Q4_E, lane);
    float u = dot_row_q4_K_warp(W_up   + row_idx * blk_stride, xb, Q4_E, lane);
    if (lane == 0) act_out[((size_t)b * top_k + k) * Q4_MOE_INTER + r] = d_silu(g) * u;
}

__global__ void k_moe_down_accum_mixed_b(
    const void * __restrict__ W_down_exps, int exps_t,
    const float * __restrict__ act,      /* [B, top_k, 512] */
    const int32_t * __restrict__ topk_ids,
    const float * __restrict__ topk_w,
    const void * __restrict__ W_down_sh, int sh_t,
    const float * __restrict__ sh_act,   /* [B, 512] */
    const float * __restrict__ d_sh_gate,/* [B] precomputed ONCE! */
    float * __restrict__ out,            /* [B, 2048] */
    int top_k = Q4_TOPK
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    const int b    = blockIdx.y;
    if (r >= Q4_E) return;
    const int32_t *tids = topk_ids + (size_t)b * top_k;
    const float   *tws  = topk_w   + (size_t)b * top_k;
    const float   *ab   = act      + (size_t)b * ((size_t)top_k * Q4_MOE_INTER);
    const size_t blk_stride = Q4_MOE_INTER >> 8;
    float acc = 0.0f;
    if (exps_t == GGML_PTQ1_0) {
        const block_ptq1_0 *Wp = (const block_ptq1_0 *)W_down_exps;
        const size_t ptq_stride = Q4_MOE_INTER >> 7;
        for (int k = 0; k < top_k; k++) {
            size_t row_idx = (size_t)tids[k] * Q4_E + r;
            acc += tws[k] * dot_row_ptq1_warp(Wp + row_idx * ptq_stride, ab + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
        }
    } else if (exps_t == GGML_Q6_K) {
        const block_q6_K *W6 = (const block_q6_K *)W_down_exps;
        for (int k = 0; k < top_k; k++) {
            size_t row_idx = (size_t)tids[k] * Q4_E + r;
            acc += tws[k] * dot_row_q6_K_warp(W6 + row_idx * blk_stride, ab + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
        }
    } else {
        const block_q4_K *W4 = (const block_q4_K *)W_down_exps;
        for (int k = 0; k < top_k; k++) {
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

/* Batched expert-coalesced MoE dispatch (bit-exact vs the per-token kernels above). */
#include "awzeal_moe_coalesced.cuh"

/* =========================== TYPE_LB2_BIN routed experts (ggml 150) ===========================
 * ffn_gate_up_exps: one LB2 record per expert, n_out = 2*512 (gate rows, then up rows), n_in = 2048
 * ffn_down_exps   : one LB2 record per expert, n_out = 2048, n_in = 512
 * y = h * (U_b @ (l * (V_b^T @ (g * x))))  -- see awzeal_lb2.cu. No Hadamard rotation on this path. */
#include "awzeal_lb2.cu"
#include "awzeal_qwen4_mmproj.cuh"

__global__ void k_lb2_swiglu_b(const float * __restrict__ gu, /* [P, 2*512] */
                               float * __restrict__ act)      /* [P, 512] */
{
    const int p = blockIdx.y;
    const float *g = gu + (size_t)p * (2 * Q4_MOE_INTER);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < Q4_MOE_INTER; i += gridDim.x * blockDim.x)
        act[(size_t)p * Q4_MOE_INTER + i] = d_silu(g[i]) * g[Q4_MOE_INTER + i];
}

/* out[b, r] = sum_k w[b,k] * down[b*8+k, r] + shared_down(sh_act[b])[r] * sh_gate[b]
 * (same combine and shared-expert math as k_moe_down_accum_mixed_b) */
__global__ void k_lb2_down_combine_b(
    const float * __restrict__ down,      /* [B, top_k, 2048] */
    const float * __restrict__ topk_w,    /* [B, top_k] */
    const void * __restrict__ W_down_sh, int sh_t,
    const float * __restrict__ sh_act,    /* [B, 512] */
    const float * __restrict__ d_sh_gate, /* [B] */
    float * __restrict__ out,             /* [B, 2048] */
    int top_k = Q4_TOPK)
{
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    const int b    = blockIdx.y;
    if (r >= Q4_E) return;
    const size_t blk_stride = Q4_MOE_INTER >> 8;
    const float *shb = sh_act + (size_t)b * Q4_SH_INTER;
    float sh_v = (sh_t == GGML_Q6_K)
        ? dot_row_q6_K_warp((const block_q6_K *)W_down_sh + (size_t)r * blk_stride, shb, Q4_SH_INTER, lane)
        : dot_row_q4_K_warp((const block_q4_K *)W_down_sh + (size_t)r * blk_stride, shb, Q4_SH_INTER, lane);
    if (lane == 0) {
        float acc = 0.0f;
        for (int k = 0; k < top_k; k++)
            acc += topk_w[(size_t)b * top_k + k] * down[((size_t)b * top_k + k) * Q4_E + r];
        out[(size_t)b * Q4_E + r] = acc + sh_v * d_sh_gate[b];
    }
}

/* =========================== Hybrid Per-Expert PTQ1_0/Q4_K/Q6_K + LB2 v3 Kernels ===========================
 * dense_slot[e] >= 0: hot expert e lives at slice dense_slot[e] in W_{gate,up,down}_exps (PTQ1_0 / Q4_K / Q6_K)
 * dense_slot[e] <  0: cold expert e lives at rec_offsets[e] in TYPE_LB2_BIN v3 (rec_ranks[e] > 0) */

__global__ void k_lb2_swiglu_hybrid_b(
    const float * __restrict__ gu,          /* [P, 2*512] */
    const int32_t * __restrict__ topk_ids,  /* [P] */
    const int32_t * __restrict__ dense_slot,/* [n_exp] */
    float * __restrict__ act                /* [P, 512] */
) {
    const int p = blockIdx.y;
    if (dense_slot[topk_ids[p]] >= 0) return; /* hot dense/PTQ1_0 pair already written */
    const float *g = gu + (size_t)p * (2 * Q4_MOE_INTER);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < Q4_MOE_INTER; i += gridDim.x * blockDim.x)
        act[(size_t)p * Q4_MOE_INTER + i] = d_silu(g[i]) * g[Q4_MOE_INTER + i];
}

__global__ void k_moe_gate_up_swiglu_ptq1_hybrid_b(
    const block_ptq1_0 * __restrict__ W_gate,
    const block_ptq1_0 * __restrict__ W_up,
    const float * __restrict__ X_rot,
    const int32_t * __restrict__ topk_ids,
    const int32_t * __restrict__ dense_slot,
    float * __restrict__ act_out,
    int top_k = Q4_TOPK
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.y;
    const int global_row = blockIdx.x * WARPS_PER_BLK + wid;
    const int k = global_row / Q4_MOE_INTER;
    const int r = global_row - k * Q4_MOE_INTER;
    if (k >= top_k) return;
    const int e_id   = topk_ids[(size_t)b * top_k + k];
    const int e_slot = dense_slot[e_id];
    if (e_slot < 0) return;
    const size_t row_idx = (size_t)e_slot * Q4_MOE_INTER + r;
    const size_t blk_stride = Q4_E >> 7;
    const float *xb = X_rot + (size_t)b * Q4_E;
    float g = dot_row_ptq1_warp(W_gate + row_idx * blk_stride, xb, Q4_E, lane);
    float u = dot_row_ptq1_warp(W_up   + row_idx * blk_stride, xb, Q4_E, lane);
    if (lane == 0) act_out[((size_t)b * top_k + k) * Q4_MOE_INTER + r] = d_silu(g) * u;
}

__global__ void k_moe_gate_up_swiglu_q4k_hybrid_b(
    const block_q4_K * __restrict__ W_gate,
    const block_q4_K * __restrict__ W_up,
    const float * __restrict__ X,
    const int32_t * __restrict__ topk_ids,
    const int32_t * __restrict__ dense_slot,
    float * __restrict__ act_out,
    int top_k = Q4_TOPK
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b    = blockIdx.y;
    const int global_row = blockIdx.x * WARPS_PER_BLK + wid;
    const int k = global_row / Q4_MOE_INTER;
    const int r = global_row - k * Q4_MOE_INTER;
    if (k >= top_k) return;
    const int e_id   = topk_ids[(size_t)b * top_k + k];
    const int e_slot = dense_slot[e_id];
    if (e_slot < 0) return;
    const size_t row_idx = (size_t)e_slot * Q4_MOE_INTER + r;
    const size_t blk_stride = Q4_E >> 8;
    const float *xb = X + (size_t)b * Q4_E;
    float g = dot_row_q4_K_warp(W_gate + row_idx * blk_stride, xb, Q4_E, lane);
    float u = dot_row_q4_K_warp(W_up   + row_idx * blk_stride, xb, Q4_E, lane);
    if (lane == 0) act_out[((size_t)b * top_k + k) * Q4_MOE_INTER + r] = d_silu(g) * u;
}

__global__ void k_moe_down_accum_hybrid_b(
    const void * __restrict__ W_down_exps, int exps_t,
    const float * __restrict__ act,         /* [B, top_k, 512] (rotated when exps_t == GGML_PTQ1_0) */
    const float * __restrict__ lb2_down,    /* [B, top_k, 2048] precomputed LB2 down rows for dense_slot < 0 */
    const int32_t * __restrict__ topk_ids,
    const int32_t * __restrict__ dense_slot,
    const float * __restrict__ topk_w,
    const void * __restrict__ W_down_sh, int sh_t,
    const float * __restrict__ sh_act,      /* [B, 512] */
    const float * __restrict__ d_sh_gate,   /* [B] */
    float * __restrict__ out,               /* [B, 2048] */
    int top_k = Q4_TOPK
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    const int b    = blockIdx.y;
    if (r >= Q4_E) return;
    const int32_t *tids = topk_ids + (size_t)b * top_k;
    const float   *tws  = topk_w   + (size_t)b * top_k;
    const float   *ab   = act      + (size_t)b * ((size_t)top_k * Q4_MOE_INTER);
    const size_t blk_stride = Q4_MOE_INTER >> 8;
    const size_t ptq_stride = Q4_MOE_INTER >> 7;
    float acc = 0.0f;
    for (int k = 0; k < top_k; k++) {
        const int es = dense_slot[tids[k]]; /* warp-uniform */
        float dv;
        if (es >= 0) {
            const size_t row_idx = (size_t)es * Q4_E + r;
            if (exps_t == GGML_PTQ1_0)
                dv = dot_row_ptq1_warp((const block_ptq1_0 *)W_down_exps + row_idx * ptq_stride, ab + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
            else if (exps_t == GGML_Q6_K)
                dv = dot_row_q6_K_warp((const block_q6_K *)W_down_exps + row_idx * blk_stride, ab + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
            else
                dv = dot_row_q4_K_warp((const block_q4_K *)W_down_exps + row_idx * blk_stride, ab + k * Q4_MOE_INTER, Q4_MOE_INTER, lane);
        } else {
            dv = lb2_down[((size_t)b * top_k + k) * Q4_E + r];
        }
        acc += tws[k] * dv;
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
    void     *ffn_gate_up_lb2;              /* TYPE_LB2_BIN fused gate|up experts (NULL otherwise) */
    void     *ffn_down_lb2;                 /* TYPE_LB2_BIN down experts (aliases ffn_down_exps in pure LB2; distinct in hybrid) */
    uint32_t  lb2_gu_rec, lb2_gu_r;         /* rec_bytes (0 = v3 var-rank) / r_max of ffn_gate_up_lb2 */
    uint32_t  lb2_dn_rec, lb2_dn_r;         /* rec_bytes (0 = v3 var-rank) / r_max of ffn_down_lb2 */
    int       is_hybrid_moe;                /* 1 when per-expert PTQ1_0/Q4_K/Q6_K + LB2 v3 hybrid is active */
    int32_t  *d_exp_dense_slot;             /* [n_exp] device table: >=0 dense/PTQ1_0 slot, -1 LB2 expert */
    int32_t  *h_exp_dense_slot;             /* [n_exp] host mirror for cross-tensor load consistency check */
    uint32_t  n_dense_exps;                 /* required dense expert slices in hybrid mode */
    uint32_t  loaded_dense_gate, loaded_dense_up, loaded_dense_down;
    float    *ffn_gate_inp_shexp;
    void     *ffn_gate_shexp;
    void     *ffn_up_shexp;
    void     *ffn_down_shexp; int ffn_down_shexp_t;
};

struct Q4Engine {
    cudaStream_t stream;
    int n_exp;           /* live routed experts per layer (dynexp; default 256, bound once from GGUF) */
    int n_exp_locked;    /* 1 once bound by q4_set_n_experts / first ffn_gate_inp / LB2 tensor */
    int ple_type;        /* GGML tensor type for per_layer_token_embd.weight (default GGML_Q5_0; supports BF16/Q8_0/Q5_1/Q5_0/IQ4_NL/F16/F32) */
    int max_ctx;
    int n_slots;
    int max_pages;       /* physical KV pages (excl. 1 dummy page at index max_pages) */
    int max_lpages;      /* logical pages per slot = (max_ctx + 63) / 64 */
    int max_pools;       /* max QSA pools per slot = max_lpages * 16 */
    int kv_quant;        /* 1 = TurboQuant 1.58-bit, 0 = FP16, 2 = tq3 (Hadamarized 3-bit, register-fused), 3 = k16v3 (FP16 K + tq3 V) */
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
    uint8_t *d_kv_kq;       /* [max_pages+1, 10, 64, 2, 64] if kv_quant==1; [.., 96] if kv_quant==2 (tq3); unused (NULL) for k16v3 */
    __half  *d_kv_ks;       /* [max_pages+1, 10, 64, 2] (tq2) or [.., 8] group steps (tq3) */
    uint8_t *d_kv_vq;
    __half  *d_kv_vs;
    __half  *d_kv_k16;      /* [max_pages+1, 10, 64, 2, 256] if kv_quant==0 or 3 (k16v3: exact FP16 K) */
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

    /* Multimodal vision (mmproj) external embedding + 3D Interleaved M-RoPE state */
    int32_t  *d_slot_rope_delta; /* [n_slots+1] logical M-RoPE offset (kv_pos - logical_pos), 0 for text */
    int32_t  *d_qsa_pool_thw0;   /* [n_slots+1, 10, 4]: (pt0, ph0, pw0, kv_pos0) of current 4-tok pool */
    float    *d_ext_emb;         /* [Q4_MAX_B, 2048] external FP32 embeddings for image patch tokens */
    uint8_t  *d_use_ext;         /* [Q4_MAX_B] 1 = use d_ext_emb[b], 0 = lookup tok_embd[d_toks[b]] */
    int32_t  *d_pos_thw;         /* [Q4_MAX_B, 3] explicit (t, h, w) M-RoPE positions for mm prefill */
    MmProjCtx *mmproj;

    /* Pinned host buffers (double-buffered ping-pong for async PLE overlap in q4_prefill_chunk) */
    float    *h_ple_emb;    /* [Q4_MAX_B, 2048] */
    int32_t  *h_toks;       /* [Q4_MAX_B] */
    int32_t  *h_slots;      /* [Q4_MAX_B] */
    int32_t  *h_positions;  /* [Q4_MAX_B] */
    float    *h_ple_emb2;   /* [Q4_MAX_B, 2048] ping-pong staging buffer 1 */
    int32_t  *h_toks2;      /* [Q4_MAX_B] */
    int32_t  *h_slots2;     /* [Q4_MAX_B] */
    int32_t  *h_positions2; /* [Q4_MAX_B] */
    cudaEvent_t h2d_done[2];
    int32_t  *h_out_toks;   /* [Q4_MAX_B] */
    float    *h_temps;      /* [Q4_MAX_B] */
    float    *h_top_ps;     /* [Q4_MAX_B] */
    uint64_t *h_seeds;      /* [Q4_MAX_B] */
    float    *h_ext_emb;    /* [Q4_MAX_B, 2048] */
    uint8_t  *h_use_ext;    /* [Q4_MAX_B] */
    int32_t  *h_pos_thw;    /* [Q4_MAX_B, 3] */

    /* cuBLAS Tensor-Core prefill GEMM state (used for B >= 16; decode B <= 8 graphs untouched) */
    cublasHandle_t cublas;
    int            tc_enabled;
    __nv_bfloat16 *d_tc_w;  /* [Q4_TC_W_ELEMS] 32 MiB BF16 strip dequant scratch */
    __nv_bfloat16 *d_tc_x;  /* [Q4_MAX_B * Q4_HC_DIM] 1 MiB BF16 activation scratch */

    /* Expert-coalesced MoE dispatch (AWZEAL_MOE_COALESCED=0 disables -> legacy per-token kernels) */
    int             use_moec;
    int             moe_top_k;               /* active per-call top_k (1..Q4_TOPK_MAX, default 8) */
    int             moe_eq4_rescale;         /* active per-call Eq. 4 rescale (0=renorm top_k, 1=Eq. 4 sum(top_8) denom) */
    int             default_moe_top_k;       /* env-initialized default AWZEAL_MOE_TOPK (1..Q4_TOPK_MAX) */
    int             default_moe_eq4_rescale; /* env-initialized default AWZEAL_MOE_EQ4_RESCALE (0/1) */
    float          *d_lb2_z;   /* [Q4_MAX_B*Q4_TOPK_MAX, 1024] latent scratch (allocated on first LB2 tensor) */
    float          *d_lb2_gu;  /* [Q4_MAX_B*8, 1024] */
    float          *d_lb2_dn;  /* [Q4_MAX_B*8, 2048] */
    MoECBufs        moec;

    /* Opt-in routing profiler (q4_route_stats_*): [Q4_N_LAYERS, Q4_N_EXP] accumulators, NULL until enabled */
    int             rs_on;
    float          *d_rs_soft;
    float          *d_rs_mass;
    unsigned int   *d_rs_cnt;
    long long       rs_tokens;

    /* Per-routing-profile bucketed CUDA Graphs for decode B in {1, 2, 4, 8, 16} (indices 0..4).
     * Keyed by (moe_top_k, moe_eq4_rescale) so k=8 (fast) and k=16+Eq.4 (high-effort) BOTH stay
     * CUDA-graph fast on the same live server without recapture thrash! */
    int             graphs_enabled; /* set to 1 once q4_capture_graph() has validated GPU weights */
    struct {
        int             in_use;
        int             top_k;
        int             eq4_rescale;
        int             graph_ready[5];      /* 0 = uncaptured, 1 = ready, -1 = capture failed */
        cudaGraph_t     graph[5];
        cudaGraphExec_t graph_exec[5];
        int             lora_graph_ready[5]; /* 0 = uncaptured, 1 = ready, -1 = capture failed */
        cudaGraph_t     lora_graph[5];
        cudaGraphExec_t lora_graph_exec[5];
    }               routing_graphs[Q4_ROUTING_GRAPH_SLOTS];
#ifdef AWZEAL_PREFIX_KV_BUILD
    /* Shared-prefix KV cache state (awzeal_prefix_kv.cuh); NULL when AWZEAL_PREFIX_KV=0 */
    void           *pkv;
#endif
#ifdef AWZEAL_KV_TAP
    /* TEST-ONLY (tq3 fidelity harness): last-row QSA attention output (post-gate, pre-o_proj) per QSA layer */
    float          *d_kv_tap;      /* [10, 4096] */
#endif
    /* Optional 1-layer PTQ1_0 Eagle/MTP draft head context (awzeal_mtp.cuh); NULL when unloaded */
    void           *mtp;
    /* Per-request pre-Hadamard LoRA adapter state (awzeal_lora.cuh); NULL until first adapter registered */
    void           *lora;
#ifndef AWZEAL_NO_DFLASH2
    /* Optional 5-layer DFlash2 block-diffusion draft head context (awzeal_dflash2.cuh); NULL when unloaded */
    void           *dflash2;
    int32_t         df2_cap_layers[5];
    float          *d_df2_cap; /* [Q4_MAX_B, 5 * Q4_E] captured target hidden states */
#endif
};

#include "awzeal_lora.cuh"

#ifndef AWZEAL_NO_DFLASH2
static inline void q4_df2_capture_layer_hook(Q4Engine *e, int il, int B, cudaStream_t st);
#endif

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

static inline size_t q4_ple_row_bytes_impl(int ple_type) {
    switch (ple_type) {
        case GGML_Q5_0:   return 4 * sizeof(block_q5_0);    /* 88 B  */
        case GGML_Q5_1:   return 4 * sizeof(block_q5_1);    /* 96 B  */
        case GGML_Q8_0:   return 4 * sizeof(block_q8_0);    /* 136 B */
        case GGML_IQ4_NL: return 4 * sizeof(block_iq4_nl);  /* 72 B  */
        case GGML_BF16:   return Q4_PLE_HDIM * sizeof(uint16_t); /* 256 B */
        case GGML_F16:    return Q4_PLE_HDIM * sizeof(uint16_t); /* 256 B */
        case GGML_F32:    return Q4_PLE_HDIM * sizeof(float);    /* 512 B */
        default:          return 0;
    }
}

static inline const char *q4_ple_type_name(int ple_type) {
    switch (ple_type) {
        case GGML_Q5_0:   return "Q5_0";
        case GGML_Q5_1:   return "Q5_1";
        case GGML_Q8_0:   return "Q8_0";
        case GGML_IQ4_NL: return "IQ4_NL";
        case GGML_BF16:   return "BF16";
        case GGML_F16:    return "F16";
        case GGML_F32:    return "F32";
        default:          return "UNKNOWN";
    }
}

static void gather_ple_batch(const void *ple_mmap, int ple_type, const int32_t *row_ids_flat, int B, float *out_flat) {
    const uint8_t *base = (const uint8_t *)ple_mmap;
    if (ple_type == GGML_BF16) {
        const size_t row_bytes = Q4_PLE_HDIM * sizeof(uint16_t);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * Q4_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * Q4_E;
            for (int h = 0; h < Q4_PLE_HEADS; h++) {
                const uint16_t *src = (const uint16_t *)(base + (size_t)rids[h] * row_bytes);
                float *dst = dst_b + h * Q4_PLE_HDIM;
                for (int i = 0; i < Q4_PLE_HDIM; i++) {
                    uint32_t u = ((uint32_t)src[i]) << 16;
                    memcpy(&dst[i], &u, 4);
                }
            }
        }
        return;
    }
    if (ple_type == GGML_Q8_0) {
        const size_t row_bytes = 4 * sizeof(block_q8_0);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * Q4_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * Q4_E;
            for (int h = 0; h < Q4_PLE_HEADS; h++) {
                const block_q8_0 *blks = (const block_q8_0 *)(base + (size_t)rids[h] * row_bytes);
                float *dst = dst_b + h * Q4_PLE_HDIM;
                for (int bi = 0; bi < 4; bi++) {
                    float d = h_fp16(blks[bi].d);
                    for (int j = 0; j < 32; j++) {
                        dst[bi * 32 + j] = (float)blks[bi].qs[j] * d;
                    }
                }
            }
        }
        return;
    }
    if (ple_type == GGML_Q5_1) {
        const size_t row_bytes = 4 * sizeof(block_q5_1);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * Q4_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * Q4_E;
            for (int h = 0; h < Q4_PLE_HEADS; h++) {
                const block_q5_1 *blks = (const block_q5_1 *)(base + (size_t)rids[h] * row_bytes);
                float *dst = dst_b + h * Q4_PLE_HDIM;
                for (int bi = 0; bi < 4; bi++) {
                    float d = h_fp16(blks[bi].d);
                    float m = h_fp16(blks[bi].m);
                    uint32_t qh;
                    memcpy(&qh, blks[bi].qh, 4);
                    for (int j = 0; j < 16; j++) {
                        uint8_t xh0 = ((qh >> (j +  0)) << 4) & 0x10;
                        uint8_t xh1 = ((qh >> (j + 12))     ) & 0x10;
                        int32_t x0 = (blks[bi].qs[j] & 0x0F) | xh0;
                        int32_t x1 = (blks[bi].qs[j] >>   4) | xh1;
                        dst[bi * 32 + j +  0] = (float)x0 * d + m;
                        dst[bi * 32 + j + 16] = (float)x1 * d + m;
                    }
                }
            }
        }
        return;
    }
    if (ple_type == GGML_IQ4_NL) {
        const size_t row_bytes = 4 * sizeof(block_iq4_nl);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * Q4_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * Q4_E;
            for (int h = 0; h < Q4_PLE_HEADS; h++) {
                const block_iq4_nl *blks = (const block_iq4_nl *)(base + (size_t)rids[h] * row_bytes);
                float *dst = dst_b + h * Q4_PLE_HDIM;
                for (int bi = 0; bi < 4; bi++) {
                    float d = h_fp16(blks[bi].d);
                    for (int j = 0; j < 16; j++) {
                        dst[bi * 32 + j +  0] = (float)kvalues_iq4nl[blks[bi].qs[j] & 0x0F] * d;
                        dst[bi * 32 + j + 16] = (float)kvalues_iq4nl[blks[bi].qs[j] >>   4] * d;
                    }
                }
            }
        }
        return;
    }
    if (ple_type == GGML_F16) {
        const size_t row_bytes = Q4_PLE_HDIM * sizeof(uint16_t);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * Q4_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * Q4_E;
            for (int h = 0; h < Q4_PLE_HEADS; h++) {
                const uint16_t *src = (const uint16_t *)(base + (size_t)rids[h] * row_bytes);
                float *dst = dst_b + h * Q4_PLE_HDIM;
                for (int i = 0; i < Q4_PLE_HDIM; i++) dst[i] = h_fp16(src[i]);
            }
        }
        return;
    }
    if (ple_type == GGML_F32) {
        const size_t row_bytes = Q4_PLE_HDIM * sizeof(float);
        for (int b = 0; b < B; b++) {
            const int32_t *rids = row_ids_flat + (size_t)b * Q4_PLE_HEADS;
            float *dst_b = out_flat + (size_t)b * Q4_E;
            for (int h = 0; h < Q4_PLE_HEADS; h++) {
                memcpy(dst_b + h * Q4_PLE_HDIM, base + (size_t)rids[h] * row_bytes, row_bytes);
            }
        }
        return;
    }
    /* Default: GGML_Q5_0 (bit-identical to legacy fixed-Q5_0 path) */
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

/* Per-(token, kv-head) packed-code bytes / FP16 scale count of the quantized KV formats (0 for fp16) */
static inline size_t q4_kvq_head_bytes(const Q4Engine *e) { return e->kv_quant == 2 ? Q4_QSA_HD3B : (e->kv_quant == 1 ? Q4_QSA_HD4 : 0); }
static inline size_t q4_kvs_head_count(const Q4Engine *e) { return e->kv_quant == 2 ? Q4_QSA_TQ3_G : (e->kv_quant == 1 ? 1 : 0); }
/* Exact bytes of one (token, kv-head) K record and V record, per format (single source of truth for page bytes / copies) */
static inline size_t q4_kv_k_rec_bytes(const Q4Engine *e) {
    return (e->kv_quant == 0 || e->kv_quant == Q4_KV_FMT_K16V3) ? Q4_QSA_HD * sizeof(__half)
                                                               : q4_kvq_head_bytes(e) + q4_kvs_head_count(e) * sizeof(__half);
}
static inline size_t q4_kv_v_rec_bytes(const Q4Engine *e) {
    return e->kv_quant == 0 ? Q4_QSA_HD * sizeof(__half)
         : e->kv_quant == Q4_KV_FMT_K16V3 ? Q4_QSA_HD3B + Q4_QSA_TQ3_G * sizeof(__half)
                                          : q4_kvq_head_bytes(e) + q4_kvs_head_count(e) * sizeof(__half);
}
/* Exact device bytes of ONE physical 64-token KV page over all 10 QSA layers (K+V codes, scales, pooled indexer keys) */
static size_t q4_kv_page_bytes_impl(const Q4Engine *e) {
    const size_t h = (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV;
    const size_t kv = h * (q4_kv_k_rec_bytes(e) + q4_kv_v_rec_bytes(e));
    return kv + (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D * sizeof(__half);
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

#ifdef AWZEAL_DET_TOPK
#include "awzeal_det_topk.cuh"   /* deterministic QSA Top-512 pool selection (prefix-KV / temp=0 parity) */
#endif

/* Unified routed + shared MoE layer launcher supporting:
 *   (1) Pure PTQ1_0 / Q4_K / Q6_K (coalesced & non-coalesced)
 *   (2) Pure TYPE_LB2_BIN v1/v2 fixed-stride AND v3 variable-rank rec_offsets[E]
 *   (3) Per-expert Hybrid PTQ1_0 (or Q4_K/Q6_K) + TYPE_LB2_BIN v3 (coalesced & non-coalesced, bit-exact) */
static inline void q4_launch_moe_routed_and_shared(
    Q4Engine *e, const Q4Layer *L, int il, int B, int mch, cudaStream_t st
) {
    const int tpb_w = WARPS_PER_BLK * 32;
    const int K = e->moe_top_k;
    const int P = B * K;
    if (L->is_hybrid_moe) {
        if (e->use_moec) {
            moec_launch_bucket_shexp(&e->moec, e->d_topk_ids, B, L->ffn_gate_shexp, L->ffn_up_shexp, e->d_cur, e->d_sh_act, st, mch, K);
            q4_lora_shexp_gate_up_override(e, L, il, B, st);
            const float *gx = e->d_cur;
            if (L->ffn_gate_exps_t == GGML_PTQ1_0) {
                k_fwht_512_b<<<dim3(Q4_E / 512, B), 256, 0, st>>>(e->d_cur, e->d_cur_rot, Q4_E / 512, Q4_E);
                gx = e->d_cur_rot;
            }
            moec_launch_gate_up_hybrid(&e->moec, B, L->ffn_gate_exps, L->ffn_up_exps, L->ffn_gate_exps_t,
                                       L->d_exp_dense_slot, gx, e->d_moe_act, st, mch, K);
            awzeal_lb2_gemv(L->ffn_gate_up_lb2, 0, 2 * Q4_MOE_INTER, Q4_E, (int)L->lb2_gu_r,
                            e->d_topk_ids, e->d_cur, Q4_E, K, e->d_lb2_z, e->d_lb2_gu, 2 * Q4_MOE_INTER, P, 0, st);
            k_lb2_swiglu_hybrid_b<<<dim3(2, P), 256, 0, st>>>(e->d_lb2_gu, e->d_topk_ids, L->d_exp_dense_slot, e->d_moe_act);
            const float *dact = e->d_moe_act;
            if (L->ffn_down_exps_t == GGML_PTQ1_0) {
                k_fwht_512_b<<<dim3(K, B), 256, 0, st>>>(e->d_moe_act, e->d_moe_act_rot, K, K * Q4_MOE_INTER);
                dact = e->d_moe_act_rot;
            }
            moec_launch_down_partial_hybrid(&e->moec, B, L->ffn_down_exps, L->ffn_down_exps_t,
                                            L->d_exp_dense_slot, dact, st, mch, K);
            awzeal_lb2_gemv(L->ffn_down_lb2, 0, Q4_E, Q4_MOE_INTER, (int)L->lb2_dn_r,
                            e->d_topk_ids, e->d_moe_act, Q4_MOE_INTER, 1, e->d_lb2_z, e->moec.partial, Q4_E, P, 0, st);
            moec_launch_only_combine(&e->moec, B, e->d_topk_w, L->ffn_down_shexp, L->ffn_down_shexp_t,
                                     e->d_sh_act, e->d_sh_gate, e->d_blk_out, st, mch, K);
        } else {
            k_shexp_gate_up_swiglu_q4k_b<<<dim3(Q4_SH_INTER / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
                (const block_q4_K *)L->ffn_gate_shexp, (const block_q4_K *)L->ffn_up_shexp, e->d_cur, e->d_sh_act, B);
            q4_lora_shexp_gate_up_override(e, L, il, B, st);
            if (L->ffn_gate_exps_t == GGML_PTQ1_0) {
                k_fwht_512_b<<<dim3(Q4_E / 512, B), 256, 0, st>>>(e->d_cur, e->d_cur_rot, Q4_E / 512, Q4_E);
                k_moe_gate_up_swiglu_ptq1_hybrid_b<<<dim3((K * Q4_MOE_INTER) / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
                    (const block_ptq1_0 *)L->ffn_gate_exps, (const block_ptq1_0 *)L->ffn_up_exps,
                    e->d_cur_rot, e->d_topk_ids, L->d_exp_dense_slot, e->d_moe_act, K);
            } else {
                k_moe_gate_up_swiglu_q4k_hybrid_b<<<dim3((K * Q4_MOE_INTER) / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
                    (const block_q4_K *)L->ffn_gate_exps, (const block_q4_K *)L->ffn_up_exps,
                    e->d_cur, e->d_topk_ids, L->d_exp_dense_slot, e->d_moe_act, K);
            }
            awzeal_lb2_gemv(L->ffn_gate_up_lb2, 0, 2 * Q4_MOE_INTER, Q4_E, (int)L->lb2_gu_r,
                            e->d_topk_ids, e->d_cur, Q4_E, K, e->d_lb2_z, e->d_lb2_gu, 2 * Q4_MOE_INTER, P, 0, st);
            k_lb2_swiglu_hybrid_b<<<dim3(2, P), 256, 0, st>>>(e->d_lb2_gu, e->d_topk_ids, L->d_exp_dense_slot, e->d_moe_act);
            const float *down_act = e->d_moe_act;
            if (L->ffn_down_exps_t == GGML_PTQ1_0) {
                k_fwht_512_b<<<dim3(K, B), 256, 0, st>>>(e->d_moe_act, e->d_moe_act_rot, K, K * Q4_MOE_INTER);
                down_act = e->d_moe_act_rot;
            }
            awzeal_lb2_gemv(L->ffn_down_lb2, 0, Q4_E, Q4_MOE_INTER, (int)L->lb2_dn_r,
                            e->d_topk_ids, e->d_moe_act, Q4_MOE_INTER, 1, e->d_lb2_z, e->d_lb2_dn, Q4_E, P, 0, st);
            k_moe_down_accum_hybrid_b<<<dim3(Q4_E / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
                L->ffn_down_exps, L->ffn_down_exps_t, down_act, e->d_lb2_dn,
                e->d_topk_ids, L->d_exp_dense_slot, e->d_topk_w,
                L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, e->d_sh_gate, e->d_blk_out, K);
        }
    } else if (L->ffn_gate_up_lb2 && L->ffn_down_lb2) {
        /* Pure TYPE_LB2_BIN routed experts (v1/v2 fixed-stride rec>0 or v3 variable-rank rec==0) */
        k_shexp_gate_up_swiglu_q4k_b<<<dim3(Q4_SH_INTER / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
            (const block_q4_K *)L->ffn_gate_shexp, (const block_q4_K *)L->ffn_up_shexp, e->d_cur, e->d_sh_act, B);
        q4_lora_shexp_gate_up_override(e, L, il, B, st);
        awzeal_lb2_gemv(L->ffn_gate_up_lb2, L->lb2_gu_rec, 2 * Q4_MOE_INTER, Q4_E, (int)L->lb2_gu_r,
                        e->d_topk_ids, e->d_cur, Q4_E, K, e->d_lb2_z, e->d_lb2_gu, 2 * Q4_MOE_INTER, P, 0, st);
        k_lb2_swiglu_b<<<dim3(2, P), 256, 0, st>>>(e->d_lb2_gu, e->d_moe_act);
        awzeal_lb2_gemv(L->ffn_down_lb2, L->lb2_dn_rec, Q4_E, Q4_MOE_INTER, (int)L->lb2_dn_r,
                        e->d_topk_ids, e->d_moe_act, Q4_MOE_INTER, 1, e->d_lb2_z, e->d_lb2_dn, Q4_E, P, 0, st);
        k_lb2_down_combine_b<<<dim3(Q4_E / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
            e->d_lb2_dn, e->d_topk_w, L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, e->d_sh_gate, e->d_blk_out, K);
    } else if (e->use_moec) {
        /* Expert-coalesced: bucket (token,slot) pairs by expert -> each active expert row read once per chunk */
        moec_launch_bucket_shexp(&e->moec, e->d_topk_ids, B, L->ffn_gate_shexp, L->ffn_up_shexp, e->d_cur, e->d_sh_act, st, mch, K);
        q4_lora_shexp_gate_up_override(e, L, il, B, st);
        const float *gx = e->d_cur;
        if (L->ffn_gate_exps_t == GGML_PTQ1_0) {
            k_fwht_512_b<<<dim3(Q4_E / 512, B), 256, 0, st>>>(e->d_cur, e->d_cur_rot, Q4_E / 512, Q4_E);
            gx = e->d_cur_rot;
        }
        moec_launch_gate_up(&e->moec, B, L->ffn_gate_exps, L->ffn_up_exps, L->ffn_gate_exps_t, gx, e->d_moe_act, st, mch, K);
        const float *dact = e->d_moe_act;
        if (L->ffn_down_exps_t == GGML_PTQ1_0) {
            k_fwht_512_b<<<dim3(K, B), 256, 0, st>>>(e->d_moe_act, e->d_moe_act_rot, K, K * Q4_MOE_INTER);
            dact = e->d_moe_act_rot;
        }
        moec_launch_down_combine(&e->moec, B, L->ffn_down_exps, L->ffn_down_exps_t, dact, e->d_topk_w,
            L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, e->d_sh_gate, e->d_blk_out, st, mch, K);
    } else {
        k_shexp_gate_up_swiglu_q4k_b<<<dim3(Q4_SH_INTER / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
            (const block_q4_K *)L->ffn_gate_shexp, (const block_q4_K *)L->ffn_up_shexp, e->d_cur, e->d_sh_act, B);
        q4_lora_shexp_gate_up_override(e, L, il, B, st);
        if (L->ffn_gate_exps_t == GGML_PTQ1_0) {
            k_fwht_512_b<<<dim3(Q4_E / 512, B), 256, 0, st>>>(e->d_cur, e->d_cur_rot, Q4_E / 512, Q4_E);
            k_moe_gate_up_swiglu_ptq1_b<<<dim3((K * Q4_MOE_INTER) / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
                (const block_ptq1_0 *)L->ffn_gate_exps, (const block_ptq1_0 *)L->ffn_up_exps,
                e->d_cur_rot, e->d_topk_ids, e->d_moe_act, K);
        } else {
            k_moe_gate_up_swiglu_q4k_b<<<dim3((K * Q4_MOE_INTER) / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
                (const block_q4_K *)L->ffn_gate_exps, (const block_q4_K *)L->ffn_up_exps,
                e->d_cur, e->d_topk_ids, e->d_moe_act, K);
        }
        const float *down_act = e->d_moe_act;
        if (L->ffn_down_exps_t == GGML_PTQ1_0) {
            k_fwht_512_b<<<dim3(K, B), 256, 0, st>>>(e->d_moe_act, e->d_moe_act_rot, K, K * Q4_MOE_INTER);
            down_act = e->d_moe_act_rot;
        }
        k_moe_down_accum_mixed_b<<<dim3(Q4_E / WARPS_PER_BLK, B), tpb_w, 0, st>>>(
            L->ffn_down_exps, L->ffn_down_exps_t, down_act, e->d_topk_ids, e->d_topk_w,
            L->ffn_down_shexp, L->ffn_down_shexp_t, e->d_sh_act, e->d_sh_gate, e->d_blk_out, K);
    }
    q4_lora_apply_hook(e, il, Q4_LORA_SHEXP_DOWN, e->d_sh_act, e->d_blk_out, Q4_E, Q4_SH_INTER, B, e->d_sh_gate, st);
}

/* cuBLAS Tensor-Core prefill GEMM (B >= 16, outside decode CUDA Graphs):
 * - GGML_BF16: zero weight dequant -> FP32->BF16 X + cublasGemmEx(CUDA_R_16BF, CUBLAS_COMPUTE_32F)
 * - GGML_F32:  exact FP32 cublasGemmEx (router logits)
 * - GGML_Q4_K / GGML_Q6_K: strip-dequant W into 32 MiB BF16 scratch -> cublasGemmEx(CUDA_R_16BF, CUBLAS_COMPUTE_32F)
 * - B < 16 (including all B=1,2,4,8 decode CUDA graphs): unchanged warp-GEMV path! */
static inline void launch_gemm_b_ctx(
    Q4Engine *e, const void *W, int wtype, const float *X, float *Y,
    int M, int K, int B, float scale, cudaStream_t st
) {
    if (!e || !e->tc_enabled || !e->cublas || B < 16 || !e->d_tc_x) {
        launch_gemm_b(W, wtype, X, Y, M, K, B, scale, st);
        return;
    }
    const float alpha = scale;
    const float beta  = 0.0f;
    if (wtype == GGML_BF16) {
        size_t nx = (size_t)B * (size_t)K;
        int blks = (int)((nx + 255) / 256);
        k_f32_to_bf16<<<blks, 256, 0, st>>>(X, e->d_tc_x, nx);
        cublasGemmEx(
            e->cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, K,
            &alpha, W, CUDA_R_16BF, K, e->d_tc_x, CUDA_R_16BF, K,
            &beta, Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        return;
    }
    if (wtype == GGML_F32) {
        cublasGemmEx(
            e->cublas, CUBLAS_OP_T, CUBLAS_OP_N, M, B, K,
            &alpha, W, CUDA_R_32F, K, X, CUDA_R_32F, K,
            &beta, Y, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );
        return;
    }
    if ((wtype == GGML_Q4_K || wtype == GGML_Q6_K) && e->d_tc_w && (K & 255) == 0) {
        size_t nx = (size_t)B * (size_t)K;
        int xblks = (int)((nx + 255) / 256);
        k_f32_to_bf16<<<xblks, 256, 0, st>>>(X, e->d_tc_x, nx);
        int max_rows = (int)((size_t)Q4_TC_W_ELEMS / (size_t)K);
        if (max_rows < 1) max_rows = 1;
        const int nb = K >> 8;
        const int tpb = WARPS_PER_BLK * 32;
        for (int m0 = 0; m0 < M; m0 += max_rows) {
            int ms = M - m0;
            if (ms > max_rows) ms = max_rows;
            int dblks = (ms * nb + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
            if (wtype == GGML_Q4_K) {
                k_dequant_q4k_to_bf16<<<dblks, tpb, 0, st>>>(
                    (const block_q4_K *)W + (size_t)m0 * nb, e->d_tc_w, ms, K);
            } else {
                k_dequant_q6k_to_bf16<<<dblks, tpb, 0, st>>>(
                    (const block_q6_K *)W + (size_t)m0 * nb, e->d_tc_w, ms, K);
            }
            cublasGemmEx(
                e->cublas, CUBLAS_OP_T, CUBLAS_OP_N, ms, B, K,
                &alpha, e->d_tc_w, CUDA_R_16BF, K, e->d_tc_x, CUDA_R_16BF, K,
                &beta, Y + m0, CUDA_R_32F, M, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        }
        return;
    }
    launch_gemm_b(W, wtype, X, Y, M, K, B, scale, st);
}

static void run_forward_b_ex(
    Q4Engine *e, int B, int is_chunk, int chunk_slot, int logits_mode,
    const float *d_ext_emb, const uint8_t *d_use_ext, const int32_t *d_pos_thw
) {
    /* logits_mode: 0 = none, 1 = all B rows (decode), 2 = last row B-1 only (prefill tail) */
    cudaStream_t st = e->stream;
    const float inv_hc = 1.0f / (float)Q4_HC;
    const size_t gdn_conv_slot_stride = (size_t)Q4_N_RECR * 3 * Q4_GDN_CH;
    const size_t gdn_ssm_slot_stride  = (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;

    k_embed_q4k_to_hc_b<<<dim3(Q4_E >> 8, B), 256, 0, st>>>(
        (const block_q4_K *)e->tok_embd, e->d_toks, d_ext_emb, d_use_ext, e->d_res_hc, Q4_E, Q4_HC);

    for (int il = 0; il < Q4_N_LAYERS; il++) {
        const Q4Layer *L = &e->L[il];

        if (L->is_ple) {
            launch_gemm_b_ctx(e, L->ple_key,   L->ple_key_t,   e->d_ple_emb, e->d_ple_key, Q4_HC_DIM, Q4_E, B, 1.0f, st);
            launch_gemm_b_ctx(e, L->ple_value, L->ple_value_t, e->d_ple_emb, e->d_ple_val, Q4_E,      Q4_E, B, 1.0f, st);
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
        launch_gemm_b_ctx(e, L->hc_attn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, B, inv_hc, st);
        k_silu_compact_b<<<B, 256, 0, st>>>(e->d_lo_inj, e->d_cur_rot, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_b_ctx(e, L->hc_attn_up, GGML_BF16, e->d_cur_rot, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);
#ifndef AWZEAL_NO_DFLASH2
        if (e->dflash2) q4_df2_capture_layer_hook(e, il, B, st);
#endif

        /* Token Mixer */
        if (L->is_recr) {
            launch_gemm_b_ctx(e, L->attn_qkv_gate, L->attn_qkv_gate_t, e->d_cur, e->d_qkvz, 12288, Q4_E, B, 1.0f, st);
            q4_lora_apply_hook(e, il, Q4_LORA_SSM_QKV_GATE, e->d_cur, e->d_qkvz, 12288, Q4_E, B, NULL, st);
            launch_gemm_b_ctx(e, L->ssm_beta_alpha, GGML_BF16, e->d_cur, e->d_ba, 64, Q4_E, B, 1.0f, st);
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
            launch_gemm_b_ctx(e, L->ssm_out, L->ssm_out_t, e->d_o, e->d_blk_out, Q4_E, Q4_GDN_VD, B, 1.0f, st);
            q4_lora_apply_hook(e, il, Q4_LORA_SSM_OUT, e->d_o, e->d_blk_out, Q4_E, Q4_GDN_VD, B, NULL, st);
        } else {
            launch_gemm_b_ctx(e, L->attn_q, L->attn_q_t, e->d_cur, e->d_q_full, 8192, Q4_E, B, 1.0f, st);
            q4_lora_apply_hook(e, il, Q4_LORA_ATTN_Q, e->d_cur, e->d_q_full, 8192, Q4_E, B, NULL, st);
            launch_gemm_b_ctx(e, L->attn_k, L->attn_k_t, e->d_cur, e->d_k_cur,  512,  Q4_E, B, 1.0f, st);
            q4_lora_apply_hook(e, il, Q4_LORA_ATTN_K, e->d_cur, e->d_k_cur,  512,  Q4_E, B, NULL, st);
            launch_gemm_b_ctx(e, L->attn_v, L->attn_v_t, e->d_cur, e->d_v_cur,  512,  Q4_E, B, 1.0f, st);
            q4_lora_apply_hook(e, il, Q4_LORA_ATTN_V, e->d_cur, e->d_v_cur,  512,  Q4_E, B, NULL, st);

            k_qsa_qk_norm_rope_kv_paged_b<<<dim3(Q4_QSA_HQ + Q4_QSA_HKV, B), Q4_QSA_HD, 0, st>>>(
                e->d_q_full, e->d_k_cur, e->d_v_cur, L->attn_q_norm, L->attn_k_norm,
                e->d_kv_kq, e->d_kv_ks, e->d_kv_vq, e->d_kv_vs, e->d_kv_k16, e->d_kv_v16,
                e->d_page_table, e->max_lpages, L->slot, e->kv_quant,
                e->d_slots, e->d_positions, d_pos_thw, e->d_slot_rope_delta, e->eps, e->rope_base);

            /* Native QSA Sparse Indexer (always maintains pooled keys; scores & selects Top-512 when pos >= 2052!) */
            if (L->idx_k_proj && L->idx_q_proj) {
                launch_gemm_b_ctx(e, L->idx_k_proj, GGML_BF16, e->d_cur, e->d_idx_k, Q4_QSA_IDX_D, Q4_E, B, 1.0f, st);
                k_qsa_indexer_kpool<<<is_chunk ? 1 : B, Q4_QSA_IDX_D, 0, st>>>(
                    e->d_idx_k, e->d_qsa_k_raw_acc, L->idx_k_norm, e->d_pool_k,
                    e->d_page_table, e->max_lpages, L->slot, e->d_slots, e->d_positions,
                    d_pos_thw, e->d_qsa_pool_thw0, e->d_slot_rope_delta,
                    B, is_chunk, e->eps, e->rope_base);
                launch_gemm_b_ctx(e, L->idx_q_proj, GGML_BF16, e->d_cur, e->d_idx_q, Q4_QSA_IDX_H * Q4_QSA_IDX_D, Q4_E, B, 1.0f, st);
                k_qsa_indexer_q_norm_rope_b<<<dim3(Q4_QSA_IDX_H, B), Q4_QSA_IDX_D, 0, st>>>(
                    e->d_idx_q, L->idx_q_norm, e->d_slots, e->d_positions,
                    d_pos_thw, e->d_slot_rope_delta, e->eps, e->rope_base);
                k_qsa_idx_zero_meta_b<<<dim3(4, B), 256, 0, st>>>(e->d_idx_max_u, e->d_idx_hist, e->d_idx_cnt);
                if (is_chunk && B > 1) {
                    k_qsa_idx_score_tiled_b<16><<<dim3(64, (B + 15) / 16), 256, 0, st>>>(
                        e->d_idx_q, e->d_pool_k, e->d_page_table, e->max_lpages, L->slot,
                        chunk_slot, e->d_positions, e->d_idx_scores, e->d_idx_max_u, e->max_pools, B);
                } else {
                    k_qsa_idx_score_b<<<dim3(64, B), 256, 0, st>>>(
                        e->d_idx_q, e->d_pool_k, e->d_page_table, e->max_lpages, L->slot,
                        e->d_slots, e->d_positions, e->d_idx_scores, e->d_idx_max_u, e->max_pools);
                }
                k_qsa_idx_hist_b<<<dim3(64, B), 256, 0, st>>>(
                    e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_hist, e->max_pools);
                k_qsa_idx_find_thresh_b<<<B, 32, 0, st>>>(
                    e->d_idx_hist, e->d_idx_max_u, e->d_positions, e->d_idx_tbin, e->d_idx_eqb);
#ifdef AWZEAL_DET_TOPK
                det_topk_gather512(e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_tbin,
                    e->d_idx_eqb, e->d_sel_pools, e->max_pools, B, st);
#else
                k_qsa_idx_gather512_b<<<dim3(64, B), 256, 0, st>>>(
                    e->d_idx_scores, e->d_idx_max_u, e->d_positions, e->d_idx_tbin,
                    e->d_idx_eqb, e->d_idx_cnt, e->d_sel_pools, e->max_pools);
#endif
            }

            k_qsa_flash_split_paged_b<<<dim3(Q4_QSA_HQ, Q4_FLASH_SPLITS, B), 256, 0, st>>>(
                e->d_q_full, e->d_kv_kq, e->d_kv_ks, e->d_kv_vq, e->d_kv_vs, e->d_kv_k16, e->d_kv_v16,
                e->d_page_table, e->d_sel_pools, e->max_lpages, L->slot, e->kv_quant,
                e->d_slots, e->d_positions, e->d_part_m, e->d_part_l, e->d_part_o);
            k_qsa_flash_merge_gate_b<<<dim3(Q4_QSA_HQ, B), Q4_QSA_HD, 0, st>>>(
                e->d_part_m, e->d_part_l, e->d_part_o, e->d_q_full, e->d_o, e->kv_quant);
#ifdef AWZEAL_KV_TAP
            cudaMemcpyAsync(e->d_kv_tap + (size_t)L->slot * 4096, e->d_o + (size_t)(B - 1) * 4096,
                            4096 * sizeof(float), cudaMemcpyDeviceToDevice, st);
#endif
            launch_gemm_b_ctx(e, L->attn_output, L->attn_output_t, e->d_o, e->d_blk_out, Q4_E, 4096, B, 1.0f, st);
            q4_lora_apply_hook(e, il, Q4_LORA_ATTN_OUTPUT, e->d_o, e->d_blk_out, Q4_E, 4096, B, NULL, st);
        }

        /* HC Attn Combine */
        k_hc_combine_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(
            e->d_res_hc, e->d_blk_out, e->d_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);

        /* HC FFN Mix */
        k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc, L->hc_ffn_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_b_ctx(e, L->hc_ffn_down_inject, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, B, inv_hc, st);
        k_silu_compact_b<<<B, 256, 0, st>>>(e->d_lo_inj, e->d_cur_rot, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_b_ctx(e, L->hc_ffn_up, GGML_BF16, e->d_cur_rot, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        /* MoE Router + Parallel Top-K (with optional EMNLP 2026 Eq. 4 rescale) + Shared Expert Gate */
        launch_gemm_b_ctx(e, L->ffn_gate_inp, GGML_F32, e->d_cur, e->d_router, e->n_exp, Q4_E, B, 1.0f, st);
        k_moe_router_select_and_shgate_b<<<B, 256, 0, st>>>(
            e->d_router, L->ffn_gate_inp_shexp, e->d_cur, e->d_topk_ids, e->d_topk_w, e->d_sh_gate,
            e->n_exp, e->moe_top_k, e->moe_eq4_rescale);
        if (e->rs_on) {
            const size_t ro = (size_t)il * Q4_N_EXP;
            k_route_stats_b<<<B, 256, 0, st>>>(e->d_router, e->n_exp, e->d_topk_ids, e->d_topk_w,
                                               e->d_rs_soft + ro, e->d_rs_mass + ro, e->d_rs_cnt + ro, e->moe_top_k);
            if (il == 0) e->rs_tokens += B;
        }
        q4_launch_moe_routed_and_shared(e, L, il, B, 0, st);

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

static inline void run_forward_b(Q4Engine *e, int B, int is_chunk, int chunk_slot, int logits_mode) {
    run_forward_b_ex(e, B, is_chunk, chunk_slot, logits_mode, nullptr, nullptr, nullptr);
}

#ifndef AWZEAL_NO_DFLASH2
static void q4_df2_pkv_fork_hook(Q4Engine *e, int src_slot, int dst_slot);
static void q4_df2_pkv_save_hook(Q4Engine *e, int entry, int src_slot);
static void q4_df2_pkv_restore_hook(Q4Engine *e, int entry, int dst_slot);
#else
static inline void q4_df2_pkv_fork_hook(Q4Engine *, int, int) {}
static inline void q4_df2_pkv_save_hook(Q4Engine *, int, int) {}
static inline void q4_df2_pkv_restore_hook(Q4Engine *, int, int) {}
#endif

#ifdef AWZEAL_PREFIX_KV_BUILD
/* =========================== Shared-Prefix KV Cache (radix + CoW) =========================== */
#include "awzeal_prefix_kv.cuh"
#endif

#ifndef AWZEAL_NO_MTP
#include "awzeal_mtp.cuh"
#endif

static void q4_invalidate_lora_graphs(Q4Engine *e);
static void q4_invalidate_all_graphs(Q4Engine *e);

#ifndef AWZEAL_NO_DFLASH2
#include "awzeal_dflash2.cuh"
#endif

static int q4_has_any_captured_graph(const Q4Engine *e) {
    if (!e) return 0;
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (!e->routing_graphs[s].in_use) continue;
        for (int bi = 0; bi < 5; bi++) {
            if (e->routing_graphs[s].graph_ready[bi] == 1 || e->routing_graphs[s].lora_graph_ready[bi] == 1) return 1;
        }
    }
    return 0;
}

/* Bind the engine's live routed-expert count exactly once (all layers share it). Fails closed on any mismatch and
 * after CUDA-graph capture (graphs bake the router GEMM row count). */
static int q4_bind_n_exp(Q4Engine *e, long n, const char *src) {
    if (n < Q4_TOPK || n > Q4_MAX_EXP) {
        fprintf(stderr, "[awzeal-qwen4-v2] unsupported expert_count=%ld from %s (need %d..%d)\n", n, src, Q4_TOPK, Q4_MAX_EXP);
        return -1;
    }
    if (e->n_exp_locked) {
        if (n == e->n_exp) return 0;
        fprintf(stderr, "[awzeal-qwen4-v2] expert_count mismatch: engine bound to %d, %s says %ld\n", e->n_exp, src, n);
        return -1;
    }
    if (q4_has_any_captured_graph(e)) return -2;
    e->n_exp = (int)n;
    e->n_exp_locked = 1;
    if (n != Q4_N_EXP) fprintf(stderr, "[awzeal-qwen4-v2] dynexp: %ld routed experts/layer (from %s)\n", n, src);
    return 0;
}

static void q4_invalidate_lora_graphs(Q4Engine *e) {
    if (!e) return;
    int any = 0;
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (!e->routing_graphs[s].in_use) continue;
        for (int bi = 0; bi < 5; bi++) {
            if (e->routing_graphs[s].lora_graph_ready[bi] == 1) any = 1;
        }
    }
    if (any && e->stream) cudaStreamSynchronize(e->stream);
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (!e->routing_graphs[s].in_use) continue;
        for (int bi = 0; bi < 5; bi++) {
            if (e->routing_graphs[s].lora_graph_ready[bi] == 1) {
                cudaGraphExecDestroy(e->routing_graphs[s].lora_graph_exec[bi]);
                cudaGraphDestroy(e->routing_graphs[s].lora_graph[bi]);
            }
            e->routing_graphs[s].lora_graph_ready[bi] = 0;
        }
    }
}

static void q4_invalidate_all_graphs(Q4Engine *e) {
    if (!e) return;
    q4_invalidate_lora_graphs(e);
    int any = 0;
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (!e->routing_graphs[s].in_use) continue;
        for (int bi = 0; bi < 5; bi++) {
            if (e->routing_graphs[s].graph_ready[bi] == 1) any = 1;
        }
    }
    if (any && e->stream) cudaStreamSynchronize(e->stream);
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (!e->routing_graphs[s].in_use) continue;
        for (int bi = 0; bi < 5; bi++) {
            if (e->routing_graphs[s].graph_ready[bi] == 1) {
                cudaGraphExecDestroy(e->routing_graphs[s].graph_exec[bi]);
                cudaGraphDestroy(e->routing_graphs[s].graph[bi]);
            }
            e->routing_graphs[s].graph_ready[bi] = 0;
        }
        e->routing_graphs[s].in_use = 0;
    }
    e->graphs_enabled = 0;
}

/* Tear down a fully- or partially-constructed Q4Engine (safe when any pointer is still NULL). */
static void q4_destroy_v2_impl(Q4Engine *e) {
    if (!e) return;
    q4_invalidate_all_graphs(e);
    q4_lora_destroy(e);
#ifdef AWZEAL_PREFIX_KV_BUILD
    pkv_destroy(e);
#endif
#ifndef AWZEAL_NO_MTP
    q4_mtp_free_impl(e);
#endif
#ifndef AWZEAL_NO_DFLASH2
    q4_df2_free_impl(e);
#endif
#ifdef AWZEAL_KV_TAP
    if (e->d_kv_tap) cudaFree(e->d_kv_tap);
#endif
    if (e->mmproj) { mm_ctx_free(e->mmproj); e->mmproj = nullptr; }
    moec_free(&e->moec);

#define Q4_CUFREE(p) do { if (p) { cudaFree((void *)(p)); (p) = nullptr; } } while (0)
#define Q4_HFREE(p)  do { if (p) { cudaFreeHost((void *)(p)); (p) = nullptr; } } while (0)
    Q4_CUFREE(e->tok_embd);
    Q4_CUFREE(e->out_hc_norm);
    Q4_CUFREE(e->out_hc_down);
    Q4_CUFREE(e->out_hc_up);
    Q4_CUFREE(e->output_w);
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        Q4Layer *L = &e->L[il];
        Q4_CUFREE(L->hc_attn_norm); Q4_CUFREE(L->hc_attn_down_inject); Q4_CUFREE(L->hc_attn_up);
        Q4_CUFREE(L->hc_ffn_norm);  Q4_CUFREE(L->hc_ffn_down_inject);  Q4_CUFREE(L->hc_ffn_up);
        Q4_CUFREE(L->ple_key);      Q4_CUFREE(L->ple_value);
        Q4_CUFREE(L->ple_norm_key); Q4_CUFREE(L->ple_norm_query); Q4_CUFREE(L->ple_norm_conv); Q4_CUFREE(L->ple_conv1d);
        Q4_CUFREE(L->attn_qkv_gate); Q4_CUFREE(L->ssm_beta_alpha); Q4_CUFREE(L->ssm_conv1d);
        Q4_CUFREE(L->ssm_dt);        Q4_CUFREE(L->ssm_a);          Q4_CUFREE(L->ssm_norm);   Q4_CUFREE(L->ssm_out);
        Q4_CUFREE(L->attn_q);        Q4_CUFREE(L->attn_k);         Q4_CUFREE(L->attn_v);
        Q4_CUFREE(L->attn_q_norm);   Q4_CUFREE(L->attn_k_norm);    Q4_CUFREE(L->attn_output);
        Q4_CUFREE(L->idx_q_proj);    Q4_CUFREE(L->idx_k_proj);     Q4_CUFREE(L->idx_q_norm); Q4_CUFREE(L->idx_k_norm);
        if (L->ffn_down_lb2 && L->ffn_down_lb2 != L->ffn_down_exps) { cudaFree(L->ffn_down_lb2); }
        L->ffn_down_lb2 = nullptr;
        Q4_CUFREE(L->d_exp_dense_slot);
        free(L->h_exp_dense_slot); L->h_exp_dense_slot = nullptr;
        Q4_CUFREE(L->ffn_gate_inp);  Q4_CUFREE(L->ffn_gate_exps);  Q4_CUFREE(L->ffn_up_exps); Q4_CUFREE(L->ffn_down_exps);
        Q4_CUFREE(L->ffn_gate_up_lb2);
        Q4_CUFREE(L->ffn_gate_inp_shexp); Q4_CUFREE(L->ffn_gate_shexp); Q4_CUFREE(L->ffn_up_shexp); Q4_CUFREE(L->ffn_down_shexp);
    }

    Q4_CUFREE(e->d_lb2_z);   Q4_CUFREE(e->d_lb2_gu);  Q4_CUFREE(e->d_lb2_dn);
    Q4_CUFREE(e->d_rs_soft); Q4_CUFREE(e->d_rs_mass); Q4_CUFREE(e->d_rs_cnt);

    Q4_HFREE(e->h_ple_emb);  Q4_HFREE(e->h_toks);      Q4_HFREE(e->h_slots);  Q4_HFREE(e->h_positions);
    Q4_HFREE(e->h_ple_emb2); Q4_HFREE(e->h_toks2);     Q4_HFREE(e->h_slots2); Q4_HFREE(e->h_positions2);
    if (e->h2d_done[0]) { cudaEventDestroy(e->h2d_done[0]); e->h2d_done[0] = nullptr; }
    if (e->h2d_done[1]) { cudaEventDestroy(e->h2d_done[1]); e->h2d_done[1] = nullptr; }
    Q4_HFREE(e->h_out_toks); Q4_HFREE(e->h_temps);     Q4_HFREE(e->h_top_ps); Q4_HFREE(e->h_seeds);
    Q4_HFREE(e->h_ext_emb);  Q4_HFREE(e->h_use_ext);   Q4_HFREE(e->h_pos_thw);
    Q4_CUFREE(e->d_tc_w);    Q4_CUFREE(e->d_tc_x);
    if (e->cublas) { cublasDestroy(e->cublas); e->cublas = nullptr; }

    Q4_CUFREE(e->d_res_hc);      Q4_CUFREE(e->d_xn);          Q4_CUFREE(e->d_lo_inj);     Q4_CUFREE(e->d_hc_gate);
    Q4_CUFREE(e->d_cur);         Q4_CUFREE(e->d_cur_rot);     Q4_CUFREE(e->d_qkvz);       Q4_CUFREE(e->d_ba);
    Q4_CUFREE(e->d_wconv);       Q4_CUFREE(e->d_o);           Q4_CUFREE(e->d_blk_out);    Q4_CUFREE(e->d_q_full);
    Q4_CUFREE(e->d_k_cur);       Q4_CUFREE(e->d_v_cur);       Q4_CUFREE(e->d_idx_q);      Q4_CUFREE(e->d_idx_k);
    Q4_CUFREE(e->d_idx_scores);  Q4_CUFREE(e->d_idx_max_u);   Q4_CUFREE(e->d_idx_hist);   Q4_CUFREE(e->d_idx_tbin);
    Q4_CUFREE(e->d_idx_eqb);     Q4_CUFREE(e->d_idx_cnt);     Q4_CUFREE(e->d_sel_pools);
    Q4_CUFREE(e->d_part_m);      Q4_CUFREE(e->d_part_l);      Q4_CUFREE(e->d_part_o);
    Q4_CUFREE(e->d_ple_emb);     Q4_CUFREE(e->d_ple_key);     Q4_CUFREE(e->d_ple_val);    Q4_CUFREE(e->d_ple_key_n);
    Q4_CUFREE(e->d_ple_qry_n);   Q4_CUFREE(e->d_ple_gated);   Q4_CUFREE(e->d_ple_norm_g);
    Q4_CUFREE(e->d_router);      Q4_CUFREE(e->d_topk_ids);    Q4_CUFREE(e->d_topk_w);     Q4_CUFREE(e->d_sh_gate);
    Q4_CUFREE(e->d_moe_act);     Q4_CUFREE(e->d_moe_act_rot); Q4_CUFREE(e->d_sh_act);
    Q4_CUFREE(e->d_logits);      Q4_CUFREE(e->d_am_val);      Q4_CUFREE(e->d_am_idx);
    Q4_CUFREE(e->d_toks);        Q4_CUFREE(e->d_slots);       Q4_CUFREE(e->d_positions);  Q4_CUFREE(e->d_out_toks);
    Q4_CUFREE(e->d_temps);       Q4_CUFREE(e->d_top_ps);      Q4_CUFREE(e->d_seeds);
    Q4_CUFREE(e->d_ext_emb);     Q4_CUFREE(e->d_use_ext);     Q4_CUFREE(e->d_pos_thw);
    Q4_CUFREE(e->d_slot_rope_delta); Q4_CUFREE(e->d_qsa_pool_thw0);

    Q4_CUFREE(e->d_pool_k);
    Q4_CUFREE(e->d_kv_k16);      Q4_CUFREE(e->d_kv_v16);
    Q4_CUFREE(e->d_kv_kq);       Q4_CUFREE(e->d_kv_ks);       Q4_CUFREE(e->d_kv_vq);      Q4_CUFREE(e->d_kv_vs);
    Q4_CUFREE(e->d_qsa_k_raw_acc); Q4_CUFREE(e->d_ple_hist);  Q4_CUFREE(e->d_gdn_ssm);    Q4_CUFREE(e->d_gdn_conv);
    Q4_CUFREE(e->d_page_table);
#undef Q4_CUFREE
#undef Q4_HFREE

    if (e->stream) { cudaStreamDestroy(e->stream); e->stream = nullptr; }
    free(e->h_page_table);
    free(e->slot_pages);
    free(e->free_pages);
    free(e);
}

/* =========================== Extern "C" API =========================== */

extern "C" {

void q4_destroy_v2(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return;
#ifdef AWZEAL_UNIFIED_ABI
    /* Speculative context (if initialised) is cleared by the unified TU's q4_spec_free; callers may also invoke directly. */
#endif
    q4_destroy_v2_impl(e);
}

void *q4_create_v2(int max_ctx, int n_slots, int max_pages, int kv_quant, float eps, float rope_base) {
    if (n_slots < 1) n_slots = 1;
    if (n_slots > 32) n_slots = 32;
    if (max_ctx < 256) max_ctx = 256;
    if (max_ctx > 1048576) max_ctx = 1048576;
    int max_lpages = (max_ctx + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE;
    if (max_pages < 4) max_pages = 4;

    Q4Engine *e = (Q4Engine *)calloc(1, sizeof(Q4Engine));
    if (!e) return nullptr;
    e->max_ctx    = max_ctx;
    e->n_slots    = n_slots;
    e->max_pages  = max_pages;
    e->max_lpages = max_lpages;
    e->max_pools  = max_lpages * Q4_POOL_PER_PAGE;
    e->kv_quant   = (kv_quant == 2 || kv_quant == 3) ? kv_quant : (kv_quant ? 1 : 0);
    e->eps        = eps;
    e->rope_base  = rope_base;
    e->n_exp      = Q4_N_EXP;
    e->n_exp_locked = 0;
    e->ple_type   = GGML_Q5_0;
    if (cudaStreamCreate(&e->stream) != cudaSuccess) {
        cudaGetLastError();
        q4_destroy_v2_impl(e);
        return nullptr;
    }

    int r_slot = 0, q_slot = 0;
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        e->L[il].is_recr = ((il + 1) % 4 != 0) ? 1 : 0;
        e->L[il].is_ple  = (il == Q4_PLE_LAYER) ? 1 : 0;
        e->L[il].slot    = e->L[il].is_recr ? r_slot++ : q_slot++;
    }

    /* Host page pool & page table (+1 dummy slot pointing to dummy page max_pages) */
    e->free_pages   = (int *)malloc((size_t)max_pages * sizeof(int));
    e->slot_pages   = (int *)calloc((size_t)(n_slots + 1), sizeof(int));
    e->h_page_table = (int32_t *)malloc((size_t)(n_slots + 1) * max_lpages * sizeof(int32_t));
    if (!e->free_pages || !e->slot_pages || !e->h_page_table) {
        q4_destroy_v2_impl(e);
        return nullptr;
    }
    for (int p = 0; p < max_pages; p++) e->free_pages[p] = max_pages - 1 - p;
    e->free_top     = max_pages;
    for (size_t i = 0; i < (size_t)(n_slots + 1) * max_lpages; i++) e->h_page_table[i] = max_pages; /* safe dummy page */

    /* Checked device & pinned-host allocator: on any failure, tear down all earlier allocations + Q4Engine so a caller
     * retrying with a smaller context/pool in the same process leaks zero GPU or host memory. */
    bool alloc_ok = true;
#define Q4_ALLOC(ptr, nbytes, label) do { \
        if (alloc_ok) { \
            const size_t _nb = (size_t)(nbytes); \
            const cudaError_t _er = cudaMalloc((void **)&(ptr), _nb); \
            if (_er != cudaSuccess) { \
                fprintf(stderr, "[awzeal-qwen4-v2] FATAL: %s cudaMalloc(%s, %.3f GiB) failed: %s\n", (label), #ptr, \
                        (double)_nb / (1024.0 * 1024.0 * 1024.0), cudaGetErrorString(_er)); \
                (ptr) = nullptr; alloc_ok = false; \
            } \
        } } while (0)
#define Q4_HALLOC(ptr, nbytes) do { \
        if (alloc_ok) { \
            const size_t _nb = (size_t)(nbytes); \
            const cudaError_t _er = cudaHostAlloc((void **)&(ptr), _nb, cudaHostAllocDefault); \
            if (_er != cudaSuccess) { \
                fprintf(stderr, "[awzeal-qwen4-v2] FATAL: cudaHostAlloc(%s, %zu B) failed: %s\n", #ptr, \
                        _nb, cudaGetErrorString(_er)); \
                (ptr) = nullptr; alloc_ok = false; \
            } \
        } } while (0)

    Q4_ALLOC(e->d_page_table, (size_t)(n_slots + 1) * max_lpages * sizeof(int32_t), "page_table");
    if (alloc_ok) {
        cudaMemcpy(e->d_page_table, e->h_page_table, (size_t)(n_slots + 1) * max_lpages * sizeof(int32_t), cudaMemcpyHostToDevice);
    }

    /* Per-slot persistent states */
    size_t n_st = (size_t)(n_slots + 1);
    Q4_ALLOC(e->d_gdn_conv,      n_st * Q4_N_RECR * 3 * Q4_GDN_CH * sizeof(float), "slot_state");
    Q4_ALLOC(e->d_gdn_ssm,       n_st * Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S * sizeof(float), "slot_state");
    Q4_ALLOC(e->d_ple_hist,      n_st * Q4_PLE_HIST * Q4_HC_DIM * sizeof(float), "slot_state");
    Q4_ALLOC(e->d_qsa_k_raw_acc, n_st * Q4_N_QSA * 4 * Q4_QSA_IDX_D * sizeof(float), "slot_state");
    Q4_ALLOC(e->d_slot_rope_delta, n_st * sizeof(int32_t), "slot_state");
    Q4_ALLOC(e->d_qsa_pool_thw0, n_st * Q4_N_QSA * 4 * sizeof(int32_t), "slot_state");
    if (!alloc_ok) { cudaGetLastError(); q4_destroy_v2_impl(e); return nullptr; }
    cudaMemset(e->d_gdn_conv,      0, n_st * Q4_N_RECR * 3 * Q4_GDN_CH * sizeof(float));
    cudaMemset(e->d_gdn_ssm,       0, n_st * Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S * sizeof(float));
    cudaMemset(e->d_ple_hist,      0, n_st * Q4_PLE_HIST * Q4_HC_DIM * sizeof(float));
    cudaMemset(e->d_qsa_k_raw_acc, 0, n_st * Q4_N_QSA * 4 * Q4_QSA_IDX_D * sizeof(float));
    cudaMemset(e->d_slot_rope_delta, 0, n_st * sizeof(int32_t));
    cudaMemset(e->d_qsa_pool_thw0, 0xFF, n_st * Q4_N_QSA * 4 * sizeof(int32_t));

    /* Shared Paged KV Pool (+1 dummy page). Preflight against cudaMemGetInfo first: on unified-memory GPUs (DGX Spark
     * GB10), a multi-hundred-GiB cudaMalloc otherwise triggers kernel page-reclaim/swap thrashing before failing. */
    size_t np = (size_t)(max_pages + 1);
    size_t kv_pool_need = np * q4_kv_page_bytes_impl(e);
    {
        size_t vram_free = 0, vram_total = 0;
        if (cudaMemGetInfo(&vram_free, &vram_total) == cudaSuccess && vram_total > 0 && kv_pool_need > vram_free) {
            fprintf(stderr, "[awzeal-qwen4-v2] FATAL: KV pool (%d pages, %.3f GiB) exceeds free GPU memory (%.3f / %.3f GiB)\n",
                    max_pages, (double)kv_pool_need / (1024.0 * 1024.0 * 1024.0),
                    (double)vram_free / (1024.0 * 1024.0 * 1024.0), (double)vram_total / (1024.0 * 1024.0 * 1024.0));
            q4_destroy_v2_impl(e);
            return nullptr;
        }
    }
    size_t kv_heads_total = np * Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV;
    if (e->kv_quant == 1) {
        Q4_ALLOC(e->d_kv_kq, kv_heads_total * Q4_QSA_HD4 * sizeof(uint8_t), "KV pool");
        Q4_ALLOC(e->d_kv_ks, kv_heads_total * sizeof(__half), "KV pool");
        Q4_ALLOC(e->d_kv_vq, kv_heads_total * Q4_QSA_HD4 * sizeof(uint8_t), "KV pool");
        Q4_ALLOC(e->d_kv_vs, kv_heads_total * sizeof(__half), "KV pool");
    } else if (e->kv_quant == Q4_KV_FMT_K16V3) {
        Q4_ALLOC(e->d_kv_k16, kv_heads_total * Q4_QSA_HD * sizeof(__half), "KV pool");
        Q4_ALLOC(e->d_kv_vq,  kv_heads_total * Q4_QSA_HD3B * sizeof(uint8_t), "KV pool");
        Q4_ALLOC(e->d_kv_vs,  kv_heads_total * Q4_QSA_TQ3_G * sizeof(__half), "KV pool");
    } else if (e->kv_quant == 2) {
        Q4_ALLOC(e->d_kv_kq, kv_heads_total * Q4_QSA_HD3B * sizeof(uint8_t), "KV pool");
        Q4_ALLOC(e->d_kv_ks, kv_heads_total * Q4_QSA_TQ3_G * sizeof(__half), "KV pool");
        Q4_ALLOC(e->d_kv_vq, kv_heads_total * Q4_QSA_HD3B * sizeof(uint8_t), "KV pool");
        Q4_ALLOC(e->d_kv_vs, kv_heads_total * Q4_QSA_TQ3_G * sizeof(__half), "KV pool");
    } else {
        Q4_ALLOC(e->d_kv_k16, kv_heads_total * Q4_QSA_HD * sizeof(__half), "KV pool");
        Q4_ALLOC(e->d_kv_v16, kv_heads_total * Q4_QSA_HD * sizeof(__half), "KV pool");
    }
    Q4_ALLOC(e->d_pool_k, np * Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D * sizeof(__half), "KV pool");
    if (!alloc_ok) { cudaGetLastError(); q4_destroy_v2_impl(e); return nullptr; }

    /* Batched Activations (Q4_MAX_B = 16) */
    size_t B = Q4_MAX_B;
    Q4_ALLOC(e->d_res_hc,      B * Q4_HC_DIM * sizeof(float), "scratch");
    Q4_ALLOC(e->d_xn,          B * Q4_HC_DIM * sizeof(float), "scratch");
    Q4_ALLOC(e->d_lo_inj,      B * (Q4_HC_LR + Q4_HC) * sizeof(float), "scratch");
    Q4_ALLOC(e->d_hc_gate,     B * Q4_HC_DIM * sizeof(float), "scratch");
    Q4_ALLOC(e->d_cur,         B * Q4_E * sizeof(float), "scratch");
    Q4_ALLOC(e->d_cur_rot,     B * Q4_E * sizeof(float), "scratch");
    Q4_ALLOC(e->d_qkvz,        B * 12288 * sizeof(float), "scratch");
    Q4_ALLOC(e->d_ba,          B * 64 * sizeof(float), "scratch");
    Q4_ALLOC(e->d_wconv,       B * Q4_GDN_CH * sizeof(float), "scratch");
    Q4_ALLOC(e->d_o,           B * Q4_GDN_VD * sizeof(float), "scratch");
    Q4_ALLOC(e->d_blk_out,     B * Q4_E * sizeof(float), "scratch");
    Q4_ALLOC(e->d_q_full,      B * 8192 * sizeof(float), "scratch");
    Q4_ALLOC(e->d_k_cur,       B * 512 * sizeof(float), "scratch");
    Q4_ALLOC(e->d_v_cur,       B * 512 * sizeof(float), "scratch");
    Q4_ALLOC(e->d_idx_q,       B * Q4_QSA_IDX_H * Q4_QSA_IDX_D * sizeof(float), "scratch");
    Q4_ALLOC(e->d_idx_k,       B * Q4_QSA_IDX_D * sizeof(float), "scratch");
    Q4_ALLOC(e->d_idx_scores,  B * e->max_pools * sizeof(float), "scratch");
    Q4_ALLOC(e->d_idx_max_u,   B * sizeof(uint32_t), "scratch");
    Q4_ALLOC(e->d_idx_hist,    B * Q4_IDX_HIST_BINS * sizeof(uint32_t), "scratch");
    Q4_ALLOC(e->d_idx_tbin,    B * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_idx_eqb,     B * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_idx_cnt,     B * sizeof(uint32_t), "scratch");
    Q4_ALLOC(e->d_sel_pools,   B * Q4_QSA_TOPK_POOLS * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_part_m,      B * Q4_QSA_HQ * Q4_FLASH_SPLITS * sizeof(float), "scratch");
    Q4_ALLOC(e->d_part_l,      B * Q4_QSA_HQ * Q4_FLASH_SPLITS * sizeof(float), "scratch");
    Q4_ALLOC(e->d_part_o,      B * Q4_QSA_HQ * Q4_FLASH_SPLITS * Q4_QSA_HD * sizeof(float), "scratch");
    Q4_ALLOC(e->d_ple_emb,     B * Q4_E * sizeof(float), "scratch");
    Q4_ALLOC(e->d_ple_key,     B * Q4_HC_DIM * sizeof(float), "scratch");
    Q4_ALLOC(e->d_ple_val,     B * Q4_E * sizeof(float), "scratch");
    Q4_ALLOC(e->d_ple_key_n,   B * Q4_HC_DIM * sizeof(float), "scratch");
    Q4_ALLOC(e->d_ple_qry_n,   B * Q4_HC_DIM * sizeof(float), "scratch");
    Q4_ALLOC(e->d_ple_gated,   B * Q4_HC_DIM * sizeof(float), "scratch");
    Q4_ALLOC(e->d_ple_norm_g,  B * Q4_HC_DIM * sizeof(float), "scratch");
    Q4_ALLOC(e->d_router,      B * Q4_N_EXP * sizeof(float), "scratch");
    Q4_ALLOC(e->d_topk_ids,    B * Q4_TOPK_MAX * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_topk_w,      B * Q4_TOPK_MAX * sizeof(float), "scratch");
    Q4_ALLOC(e->d_sh_gate,     B * sizeof(float), "scratch");
    Q4_ALLOC(e->d_moe_act,     B * Q4_TOPK_MAX * Q4_MOE_INTER * sizeof(float), "scratch");
    Q4_ALLOC(e->d_moe_act_rot, B * Q4_TOPK_MAX * Q4_MOE_INTER * sizeof(float), "scratch");
    Q4_ALLOC(e->d_sh_act,      B * Q4_SH_INTER * sizeof(float), "scratch");
    if (alloc_ok) {
        const char *tv = getenv("AWZEAL_MOE_TOPK");
        int tk = (tv && tv[0]) ? atoi(tv) : Q4_TOPK;
        if (tk < 1) tk = 1;
        if (tk > Q4_TOPK_MAX) tk = Q4_TOPK_MAX;
        const char *ev = getenv("AWZEAL_MOE_EQ4_RESCALE");
        int eq4 = (ev && ev[0] && ev[0] != '0') ? 1 : 0;
        e->moe_top_k = tk;
        e->moe_eq4_rescale = eq4;
        e->default_moe_top_k = tk;
        e->default_moe_eq4_rescale = eq4;
        const char *mv = getenv("AWZEAL_MOE_COALESCED");
        e->use_moec = (mv && mv[0] == '0') ? 0 : 1;
        if (e->use_moec && moec_alloc(&e->moec, (int)B) != 0) {
            fprintf(stderr, "[awzeal-qwen4-v2] moec_alloc failed -> legacy per-token MoE dispatch\n");
            e->use_moec = 0;
        }
        fprintf(stderr, "[awzeal-qwen4-v2] MoE dispatch: %s | router top_k=%d (trained=%d) eq4_rescale=%d\n",
                e->use_moec ? "expert-coalesced" : "legacy per-token", e->moe_top_k, Q4_TOPK, e->moe_eq4_rescale);
    }
    Q4_ALLOC(e->d_logits,      B * Q4_VOCAB * sizeof(float), "scratch");
    Q4_ALLOC(e->d_am_val,      B * 256 * sizeof(float), "scratch");
    Q4_ALLOC(e->d_am_idx,      B * 256 * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_toks,        B * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_slots,       B * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_positions,   B * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_out_toks,    B * sizeof(int32_t), "scratch");
    Q4_ALLOC(e->d_temps,       B * sizeof(float), "scratch");
    Q4_ALLOC(e->d_top_ps,      B * sizeof(float), "scratch");
    Q4_ALLOC(e->d_seeds,       B * sizeof(uint64_t), "scratch");
    Q4_ALLOC(e->d_ext_emb,     B * Q4_E * sizeof(float), "scratch");
    Q4_ALLOC(e->d_use_ext,     B * sizeof(uint8_t), "scratch");
    Q4_ALLOC(e->d_pos_thw,     B * 3 * sizeof(int32_t), "scratch");

    Q4_HALLOC(e->h_ple_emb,   B * Q4_E * sizeof(float));
    Q4_HALLOC(e->h_toks,      B * sizeof(int32_t));
    Q4_HALLOC(e->h_slots,     B * sizeof(int32_t));
    Q4_HALLOC(e->h_positions, B * sizeof(int32_t));
    Q4_HALLOC(e->h_ple_emb2,   B * Q4_E * sizeof(float));
    Q4_HALLOC(e->h_toks2,      B * sizeof(int32_t));
    Q4_HALLOC(e->h_slots2,     B * sizeof(int32_t));
    Q4_HALLOC(e->h_positions2, B * sizeof(int32_t));
    if (alloc_ok) {
        cudaEventCreateWithFlags(&e->h2d_done[0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&e->h2d_done[1], cudaEventDisableTiming);
        const char *tcv = getenv("AWZEAL_TC_PREFILL");
        e->tc_enabled = (tcv && tcv[0] == '0') ? 0 : 1;
        if (e->tc_enabled) {
            if (cublasCreate(&e->cublas) == CUBLAS_STATUS_SUCCESS) {
                cublasSetStream(e->cublas, e->stream);
                if (cudaMalloc(&e->d_tc_w, (size_t)Q4_TC_W_ELEMS * sizeof(__nv_bfloat16)) != cudaSuccess ||
                    cudaMalloc(&e->d_tc_x, B * Q4_HC_DIM * sizeof(__nv_bfloat16)) != cudaSuccess) {
                    cudaGetLastError();
                    if (e->d_tc_w) { cudaFree(e->d_tc_w); e->d_tc_w = nullptr; }
                    if (e->d_tc_x) { cudaFree(e->d_tc_x); e->d_tc_x = nullptr; }
                    cublasDestroy(e->cublas); e->cublas = nullptr;
                    e->tc_enabled = 0;
                    fprintf(stderr, "[awzeal-qwen4-v2] Tensor-Core prefill scratch alloc skipped -> warp-GEMV fallback\n");
                } else {
                    fprintf(stderr, "[awzeal-qwen4-v2] Tensor-Core prefill GEMM: cuBLAS BF16-TC enabled (33 MiB scratch, B>=16)\n");
                }
            } else {
                e->cublas = nullptr;
                e->tc_enabled = 0;
            }
        }
    }
    Q4_HALLOC(e->h_out_toks,  B * sizeof(int32_t));
    Q4_HALLOC(e->h_temps,     B * sizeof(float));
    Q4_HALLOC(e->h_top_ps,    B * sizeof(float));
    Q4_HALLOC(e->h_seeds,     B * sizeof(uint64_t));
    Q4_HALLOC(e->h_ext_emb,   B * Q4_E * sizeof(float));
    Q4_HALLOC(e->h_use_ext,   B * sizeof(uint8_t));
    Q4_HALLOC(e->h_pos_thw,   B * 3 * sizeof(int32_t));
#ifdef AWZEAL_KV_TAP
    Q4_ALLOC(e->d_kv_tap, (size_t)Q4_N_QSA * 4096 * sizeof(float), "kv_tap");
#endif
#undef Q4_ALLOC
#undef Q4_HALLOC
    if (!alloc_ok) { cudaGetLastError(); q4_destroy_v2_impl(e); return nullptr; }
#ifdef AWZEAL_PREFIX_KV_BUILD
    pkv_init(e);
#endif
#ifdef AWZEAL_KV_TAP
    cudaMemset(e->d_kv_tap, 0, (size_t)Q4_N_QSA * 4096 * sizeof(float));
#endif
    fprintf(stderr, "[awzeal-qwen4-v2] KV cache: %s (%zu B per 64-token page, %d pages)\n",
            e->kv_quant == Q4_KV_FMT_K16V3 ? "k16v3 (exact FP16 K + tq3 3-bit V)" :
            (e->kv_quant == 2 ? "tq3 (Hadamarized 3-bit, register-fused)" : (e->kv_quant == 1 ? "tq2 (Hadamarized 1.58-bit)" : "fp16")),
            q4_kv_page_bytes_impl(e), max_pages);
    return e;
}

void *q4_create(int max_ctx, float eps, float rope_base) {
    int pages = (max_ctx + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE + 2;
    return q4_create_v2(max_ctx, 1, pages, 1, eps, rope_base);
}

/* dynexp API: declare the GGUF's qwen4exp.expert_count BEFORE loading tensors (optional: the loader also infers it
 * from ffn_gate_inp / LB2 sizes). 0 = ok, -1 = unsupported / mismatch, -2 = graphs already captured. */
int q4_set_n_experts(void *handle, int n_experts) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    return q4_bind_n_exp(e, n_experts, "q4_set_n_experts");
}
int q4_get_n_experts(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    return e ? e->n_exp : Q4_N_EXP;
}
int q4_dynexp_abi(void) { return 1; }

/* PLE / Engram table dtype API: select GGML tensor dtype for per_layer_token_embd.weight
 * (supports Q5_0=6 [default], Q5_1=7, Q8_0=8, IQ4_NL=20, BF16=30, F16=1, F32=0). */
int q4_set_ple_type(void *handle, int ple_type) {
    Q4Engine *e = (Q4Engine *)handle;
    size_t rb = q4_ple_row_bytes_impl(ple_type);
    if (!e || rb == 0) return -1;
    e->ple_type = ple_type;
    fprintf(stderr, "[awzeal-qwen4-v2] PLE table dtype: %s (ggml_type=%d, %zu B/row)\n",
            q4_ple_type_name(ple_type), ple_type, rb);
    return 0;
}
int q4_get_ple_type(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    return e ? e->ple_type : GGML_Q5_0;
}
size_t q4_ple_row_bytes(int ple_type) {
    return q4_ple_row_bytes_impl(ple_type);
}
int q4_dequant_ple_test(const void *ple_mmap, int ple_type, const int32_t *row_ids_flat, int B, float *out_flat) {
    if (!ple_mmap || !row_ids_flat || !out_flat || B <= 0) return -1;
    if (q4_ple_row_bytes_impl(ple_type) == 0) return -2;
    gather_ple_batch(ple_mmap, ple_type, row_ids_flat, B, out_flat);
    return 0;
}

/* Routing profiler. enable(1) allocates + zeroes [40 x 256] accumulators and starts counting on every NON-graph forward
 * (prefill chunks / eager decode); enable(0) stops (buffers kept). Never enable on a serving engine. */
int q4_route_stats_enable(void *handle, int on) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    const size_t n = (size_t)Q4_N_LAYERS * Q4_N_EXP;
    if (on && !e->d_rs_soft) {
        if (cudaMalloc(&e->d_rs_soft, n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&e->d_rs_mass, n * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&e->d_rs_cnt, n * sizeof(unsigned int)) != cudaSuccess) return -1;
        cudaMemset(e->d_rs_soft, 0, n * sizeof(float));
        cudaMemset(e->d_rs_mass, 0, n * sizeof(float));
        cudaMemset(e->d_rs_cnt, 0, n * sizeof(unsigned int));
        e->rs_tokens = 0;
    }
    e->rs_on = on ? 1 : 0;
    return 0;
}
void q4_route_stats_reset(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->d_rs_soft) return;
    const size_t n = (size_t)Q4_N_LAYERS * Q4_N_EXP;
    cudaStreamSynchronize(e->stream);
    cudaMemset(e->d_rs_soft, 0, n * sizeof(float));
    cudaMemset(e->d_rs_mass, 0, n * sizeof(float));
    cudaMemset(e->d_rs_cnt, 0, n * sizeof(unsigned int));
    e->rs_tokens = 0;
}
/* Copies [Q4_N_LAYERS, Q4_N_EXP] arrays (any pointer may be NULL); returns #tokens routed (layer-0 rows). */
long long q4_route_stats_get(void *handle, float *soft_mass, float *topk_mass, unsigned int *topk_cnt) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->d_rs_soft) return -1;
    const size_t n = (size_t)Q4_N_LAYERS * Q4_N_EXP;
    cudaStreamSynchronize(e->stream);
    if (soft_mass) cudaMemcpy(soft_mass, e->d_rs_soft, n * sizeof(float), cudaMemcpyDeviceToHost);
    if (topk_mass) cudaMemcpy(topk_mass, e->d_rs_mass, n * sizeof(float), cudaMemcpyDeviceToHost);
    if (topk_cnt)  cudaMemcpy(topk_cnt,  e->d_rs_cnt,  n * sizeof(unsigned int), cudaMemcpyDeviceToHost);
    return e->rs_tokens;
}

void q4_slot_reset(void *handle, int slot) {
    Q4Engine *e = (Q4Engine *)handle;
    if (slot < 0 || slot >= e->n_slots) return;
    /* Return physical pages to free stack */
    int have = e->slot_pages[slot];
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int lp = 0; lp < have; lp++) {
#ifdef AWZEAL_PREFIX_KV_BUILD
        pkv_release_page(e, hrow[lp]);   /* refcounted: shared prefix pages survive until last holder */
#else
        e->free_pages[e->free_top++] = hrow[lp];
#endif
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
#ifndef AWZEAL_NO_MTP
    q4_mtp_slot_reset_hook(e, slot);
#endif
#ifndef AWZEAL_NO_DFLASH2
    if (e->dflash2) q4_df2_slot_reset_hook(e, slot);
#endif
    q4_lora_reset_slot_internal(e, slot);
    cudaMemsetAsync(e->d_slot_rope_delta + slot, 0, sizeof(int32_t), e->stream);
    cudaMemsetAsync(e->d_qsa_pool_thw0 + (size_t)slot * Q4_N_QSA * 4, 0xFF, (size_t)Q4_N_QSA * 4 * sizeof(int32_t), e->stream);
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
    if (wtype == GGML_LB2_BIN) {
        const int is_gu = !strcmp(suffix, "ffn_gate_up_exps.weight");
        const int is_dn_pure = !strcmp(suffix, "ffn_down_exps.weight");
        const int is_dn_hyb  = !strcmp(suffix, "ffn_down_lb2_exps.weight");
        const int is_dn = is_dn_pure || is_dn_hyb;
        if (!is_gu && !is_dn) return 1;  /* LB2 for other tensors is not wired: leave unloaded */
        if (nbytes < 64) return -1;
        const int n_out = is_gu ? 2 * Q4_MOE_INTER : Q4_E, n_in = is_gu ? Q4_E : Q4_MOE_INTER;
        uint32_t rec_val = 0u, r_val = 0u;
        if (awzeal_lb2_is_v3(host_ptr)) {
            int v3_e = 0, v3_rmax = 0, v3_ndense = 0;
            if (awzeal_lb2_check_v3(host_ptr, (uint64_t)nbytes, n_out, n_in, &v3_e, &v3_rmax, &v3_ndense) != 0 ||
                v3_rmax > 1024 || q4_bind_n_exp(e, (long)v3_e, "LB2 v3 n_experts") != 0) {
                const uint32_t *hd = (const uint32_t *)host_ptr;
                fprintf(stderr, "[awzeal-qwen4-v2] bad LB2 v3 tensor blk.%d.%s (n_out=%u n_in=%u r_max=%u E=%u nbytes=%zu)\n",
                        il, suffix, hd[1], hd[2], hd[3], hd[4], nbytes);
                return -1;
            }
            rec_val = 0u; /* 0 signals v3 variable-rank rec_offsets[E] + rec_ranks[E] indirection */
            r_val = (uint32_t)v3_rmax;
            const lb2_v3_dir *dir = (const lb2_v3_dir *)host_ptr;
            if (dir->flags & LB2_FLAG_HYBRID_SPARSE) {
                const int32_t *h_ds = (const int32_t *)((const uint8_t *)host_ptr + dir->off_dense_slots);
                const size_t ds_bytes = (size_t)v3_e * sizeof(int32_t);
                if (L->h_exp_dense_slot) {
                    if (memcmp(L->h_exp_dense_slot, h_ds, ds_bytes) != 0 || L->n_dense_exps != (uint32_t)v3_ndense) {
                        fprintf(stderr, "[awzeal-qwen4-v2] hybrid LB2 v3 dense_slots mismatch on blk.%d.%s\n", il, suffix);
                        return -1;
                    }
                } else {
                    if ((L->loaded_dense_gate && L->loaded_dense_gate < (uint32_t)v3_ndense) ||
                        (L->loaded_dense_up   && L->loaded_dense_up   < (uint32_t)v3_ndense) ||
                        (L->loaded_dense_down && L->loaded_dense_down < (uint32_t)v3_ndense)) {
                        fprintf(stderr, "[awzeal-qwen4-v2] hybrid dense slices smaller than required %d on blk.%d\n", v3_ndense, il);
                        return -1;
                    }
                    int32_t *hm = (int32_t *)malloc(ds_bytes);
                    int32_t *dm = (int32_t *)gpu_upload(h_ds, ds_bytes);
                    if (!hm || !dm) { free(hm); if (dm) cudaFree(dm); return -1; }
                    memcpy(hm, h_ds, ds_bytes);
                    L->h_exp_dense_slot = hm;
                    L->d_exp_dense_slot = dm;
                    L->n_dense_exps = (uint32_t)v3_ndense;
                    L->is_hybrid_moe = 1;
                }
            } else if (L->is_hybrid_moe || is_dn_hyb) {
                fprintf(stderr, "[awzeal-qwen4-v2] non-hybrid LB2 v3 tensor on hybrid slot blk.%d.%s\n", il, suffix);
                return -1;
            }
        } else {
            if (is_dn_hyb) return -1; /* ffn_down_lb2_exps.weight requires LB2 v3 hybrid directory */
            const uint32_t *hd = (const uint32_t *)host_ptr;  /* magic, n_out, n_in, r, ..., rec_bytes @ [9] */
            if (awzeal_lb2_check_header(host_ptr, n_out, n_in, (int)hd[3]) != 0 || hd[3] > 1024u || hd[9] == 0u ||
                nbytes % hd[9] != 0 || q4_bind_n_exp(e, (long)(nbytes / hd[9]), "LB2 record count") != 0) {
                fprintf(stderr, "[awzeal-qwen4-v2] bad LB2 tensor blk.%d.%s (n_out=%u n_in=%u r=%u rec=%u nbytes=%zu)\n",
                        il, suffix, hd[1], hd[2], hd[3], hd[9], nbytes);
                return -1;
            }
            rec_val = hd[9];
            r_val = hd[3];
        }
        if (!e->d_lb2_z) {
            const size_t P = (size_t)Q4_MAX_B * Q4_TOPK_MAX;
            if (cudaMalloc(&e->d_lb2_z, P * 1024 * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&e->d_lb2_gu, P * 2 * Q4_MOE_INTER * sizeof(float)) != cudaSuccess ||
                cudaMalloc(&e->d_lb2_dn, P * Q4_E * sizeof(float)) != cudaSuccess) return -1;
            fprintf(stderr, "[awzeal-qwen4-v2] TYPE_LB2_BIN routed experts detected (%s): sub-1-bit LB2 MoE path\n",
                    rec_val == 0u ? (L->is_hybrid_moe ? "v3 hybrid PTQ1_0+LB2" : "v3 variable-rank") : "v1/v2 fixed-stride");
        }
        void *dq = gpu_upload(host_ptr, nbytes);
        if (!dq) return -1;
        if (is_gu) {
            L->ffn_gate_up_lb2 = dq; L->lb2_gu_rec = rec_val; L->lb2_gu_r = r_val;
        } else {
            L->ffn_down_lb2 = dq; L->lb2_dn_rec = rec_val; L->lb2_dn_r = r_val;
            if (is_dn_pure) { L->ffn_down_exps = dq; L->ffn_down_exps_t = GGML_LB2_BIN; }
        }
        L->exp_on_gpu = 1;
        return 0;
    }
    if (!strcmp(suffix, "ffn_gate_inp.weight")) {
        if (nbytes % ((size_t)Q4_E * sizeof(float)) != 0 ||
            q4_bind_n_exp(e, (long)(nbytes / ((size_t)Q4_E * sizeof(float))), "ffn_gate_inp rows") != 0) return -1;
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
    else if (!strcmp(suffix, "indexer.q_proj.weight"))      L->idx_q_proj = (uint16_t *)dp;
    else if (!strcmp(suffix, "indexer.k_proj.weight"))      L->idx_k_proj = (uint16_t *)dp;
    else if (!strcmp(suffix, "indexer.q_norm.weight"))      L->idx_q_norm = (float *)dp;
    else if (!strcmp(suffix, "indexer.k_norm.weight"))      L->idx_k_norm = (float *)dp;
    else if (!strcmp(suffix, "ffn_gate_inp.weight"))        L->ffn_gate_inp = (float *)dp;
    else if (!strcmp(suffix, "ffn_gate_exps.weight")) {
        const size_t eb = (wtype == GGML_PTQ1_0) ? ((size_t)Q4_MOE_INTER * (Q4_E / 128) * 28)
                                                 : ((size_t)Q4_MOE_INTER * (Q4_E / 256) * 144);
        const uint32_t cnt = (uint32_t)(nbytes / eb);
        if (nbytes % eb != 0 || (L->is_hybrid_moe && cnt < L->n_dense_exps)) { cudaFree(dp); return -1; }
        L->ffn_gate_exps = dp; L->ffn_gate_exps_t = wtype; L->loaded_dense_gate = cnt; L->exp_on_gpu = 1;
    }
    else if (!strcmp(suffix, "ffn_up_exps.weight")) {
        const size_t eb = (wtype == GGML_PTQ1_0) ? ((size_t)Q4_MOE_INTER * (Q4_E / 128) * 28)
                                                 : ((size_t)Q4_MOE_INTER * (Q4_E / 256) * 144);
        const uint32_t cnt = (uint32_t)(nbytes / eb);
        if (nbytes % eb != 0 || (L->is_hybrid_moe && cnt < L->n_dense_exps)) { cudaFree(dp); return -1; }
        L->ffn_up_exps = dp; L->ffn_up_exps_t = wtype; L->loaded_dense_up = cnt; L->exp_on_gpu = 1;
    }
    else if (!strcmp(suffix, "ffn_down_exps.weight")) {
        const size_t eb = (wtype == GGML_PTQ1_0) ? ((size_t)Q4_E * (Q4_MOE_INTER / 128) * 28)
                        : (wtype == GGML_Q6_K)   ? ((size_t)Q4_E * (Q4_MOE_INTER / 256) * 210)
                                                 : ((size_t)Q4_E * (Q4_MOE_INTER / 256) * 144);
        const uint32_t cnt = (uint32_t)(nbytes / eb);
        if (nbytes % eb != 0 || (L->is_hybrid_moe && cnt < L->n_dense_exps)) { cudaFree(dp); return -1; }
        L->ffn_down_exps = dp; L->ffn_down_exps_t = wtype; L->loaded_dense_down = cnt; L->exp_on_gpu = 1;
    }
    else if (!strcmp(suffix, "ffn_gate_inp_shexp.weight"))  L->ffn_gate_inp_shexp = (float *)dp;
    else if (!strcmp(suffix, "ffn_gate_shexp.weight"))      L->ffn_gate_shexp = dp;
    else if (!strcmp(suffix, "ffn_up_shexp.weight"))        L->ffn_up_shexp = dp;
    else if (!strcmp(suffix, "ffn_down_shexp.weight"))      { L->ffn_down_shexp = dp; L->ffn_down_shexp_t = wtype; }
    else { cudaFree(dp); return 1; }
    return 0;
}

static int q4_layers_ready_for_graph(const Q4Engine *e) {
    if (!e) return 0;
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        const Q4Layer *L = &e->L[il];
        if (!L->exp_on_gpu) return 0;
        if (L->is_hybrid_moe) {
            if (!L->ffn_gate_up_lb2 || !L->ffn_down_lb2 || !L->d_exp_dense_slot) return 0;
            if (L->n_dense_exps > 0 && (!L->ffn_gate_exps || !L->ffn_up_exps || !L->ffn_down_exps ||
                L->loaded_dense_gate < L->n_dense_exps || L->loaded_dense_up < L->n_dense_exps ||
                L->loaded_dense_down < L->n_dense_exps)) return 0;
        }
    }
    return 1;
}

static int q4_find_or_alloc_routing_graph_slot(Q4Engine *e, int top_k, int eq4_rescale) {
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (e->routing_graphs[s].in_use &&
            e->routing_graphs[s].top_k == top_k &&
            e->routing_graphs[s].eq4_rescale == eq4_rescale) {
            return s;
        }
    }
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (!e->routing_graphs[s].in_use) {
            memset(&e->routing_graphs[s], 0, sizeof(e->routing_graphs[s]));
            e->routing_graphs[s].in_use = 1;
            e->routing_graphs[s].top_k = top_k;
            e->routing_graphs[s].eq4_rescale = eq4_rescale;
            return s;
        }
    }
    return -1;
}

static int q4_capture_routing_graph_bucket(Q4Engine *e, int slot_idx, int bi, int Bp, int is_lora) {
    if (!e || slot_idx < 0 || slot_idx >= Q4_ROUTING_GRAPH_SLOTS || bi < 0 || bi >= 5) return 0;
    int *ready_arr = is_lora ? e->routing_graphs[slot_idx].lora_graph_ready : e->routing_graphs[slot_idx].graph_ready;
    cudaGraph_t *g_arr = is_lora ? e->routing_graphs[slot_idx].lora_graph : e->routing_graphs[slot_idx].graph;
    cudaGraphExec_t *ge_arr = is_lora ? e->routing_graphs[slot_idx].lora_graph_exec : e->routing_graphs[slot_idx].graph_exec;

    if (ready_arr[bi] == 1) return 1;
    if (ready_arr[bi] < 0) return 0;
    if (!q4_layers_ready_for_graph(e)) return 0;

    for (int b = 0; b < Bp; b++) {
        e->h_toks[b]      = 0;
        e->h_slots[b]     = e->n_slots; /* safe dummy slot (never touches live slots; LoRA scale=0.0f) */
        e->h_positions[b] = 0;
        memset(e->h_ple_emb + (size_t)b * Q4_E, 0, Q4_E * sizeof(float));
    }
    cudaMemcpyAsync(e->d_ple_emb,   e->h_ple_emb,   (size_t)Bp * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_toks,      e->h_toks,      (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_slots,     e->h_slots,     (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_positions, e->h_positions, (size_t)Bp * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaStreamSynchronize(e->stream);

    int saved_rs = e->rs_on;
    e->rs_on = 0; /* never count dummy capture tokens in route stats */
    cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal);
    run_forward_b(e, Bp, 0, -1, 1);
    cudaError_t err = cudaStreamEndCapture(e->stream, &g_arr[bi]);
    e->rs_on = saved_rs;

    if (err == cudaSuccess && cudaGraphInstantiate(&ge_arr[bi], g_arr[bi], 0) == cudaSuccess) {
        ready_arr[bi] = 1;
        if (is_lora) {
            int n_reg = 0;
            const Q4LoraState *ls = q4_lora_of(e);
            if (ls) {
                for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) if (ls->adapters[a].registered) n_reg++;
            }
            fprintf(stderr, "[awzeal-qwen4-v2] LoRA CUDA Graph B=%d captured (top_k=%d eq4=%d, %d adapters)\n",
                    Bp, e->moe_top_k, e->moe_eq4_rescale, n_reg);
        } else if (e->moe_top_k != e->default_moe_top_k || e->moe_eq4_rescale != e->default_moe_eq4_rescale) {
            fprintf(stderr, "[awzeal-qwen4-v2] Dynamic MoE CUDA Graph B=%d captured (top_k=%d eq4=%d)\n",
                    Bp, e->moe_top_k, e->moe_eq4_rescale);
        }
        return 1;
    }
    if (err == cudaSuccess) cudaGraphDestroy(g_arr[bi]);
    cudaGetLastError();
    ready_arr[bi] = -1;
    fprintf(stderr, "[awzeal-qwen4-v2] %sCUDA Graph B=%d (top_k=%d eq4=%d) capture warning: %s (eager fallback)\n",
            is_lora ? "LoRA " : "", Bp, e->moe_top_k, e->moe_eq4_rescale, cudaGetErrorString(err));
    return 0;
}

int q4_capture_graph(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!q4_layers_ready_for_graph(e)) return -1;
    e->graphs_enabled = 1;
    int s = q4_find_or_alloc_routing_graph_slot(e, e->moe_top_k, e->moe_eq4_rescale);
    if (s < 0) return -2;
    const int buckets[5] = {1, 2, 4, 8, 16};
    int ok_count = 0;
    for (int bi = 0; bi < 5; bi++) {
        int Bp = buckets[bi];
        if (Bp > e->n_slots && bi > 0) continue;
        if (q4_capture_routing_graph_bucket(e, s, bi, Bp, 0)) ok_count++;
    }
    return (ok_count > 0) ? 0 : -2;
}

/* Select (or lazy-capture) the bucketed CUDA Graph matching BOTH batch bucket B and the active
 * (moe_top_k, moe_eq4_rescale) routing profile (+ LoRA state). Falls back cleanly to eager launches
 * if graphs are disabled, routing profile cache is full, or capture fails. */
static inline int q4_select_decode_graph(Q4Engine *e, int B, int *out_Bp, cudaGraphExec_t *out_exec) {
    if (!e || !e->graphs_enabled || e->rs_on) {
        *out_Bp = B;
        *out_exec = nullptr;
        return 0;
    }
    int bi = -1, Bp = B;
    if      (B == 1)                            { bi = 0; Bp = 1; }
    else if (B <= 2  && 2  <= e->n_slots)       { bi = 1; Bp = 2; }
    else if (B <= 4  && 4  <= e->n_slots)       { bi = 2; Bp = 4; }
    else if (B <= 8  && 8  <= e->n_slots)       { bi = 3; Bp = 8; }
    else if (B <= 16 && 16 <= e->n_slots)       { bi = 4; Bp = 16; }

    if (bi >= 0) {
        int s = q4_find_or_alloc_routing_graph_slot(e, e->moe_top_k, e->moe_eq4_rescale);
        if (s >= 0) {
            if (!q4_lora_is_active(e)) {
                if (e->routing_graphs[s].graph_ready[bi] == 0) {
                    q4_capture_routing_graph_bucket(e, s, bi, Bp, 0);
                }
                if (e->routing_graphs[s].graph_ready[bi] == 1) {
                    *out_Bp = Bp;
                    *out_exec = e->routing_graphs[s].graph_exec[bi];
                    return 1;
                }
            } else {
                const char *ev = getenv("AWZEAL_LORA_CUDA_GRAPH");
                if (!(ev && ev[0] == '0')) {
                    if (e->routing_graphs[s].lora_graph_ready[bi] == 0) {
                        q4_capture_routing_graph_bucket(e, s, bi, Bp, 1);
                    }
                    if (e->routing_graphs[s].lora_graph_ready[bi] == 1) {
                        *out_Bp = Bp;
                        *out_exec = e->routing_graphs[s].lora_graph_exec[bi];
                        return 1;
                    }
                }
            }
        }
    }
    *out_Bp = B;
    *out_exec = nullptr;
    return 0;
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
#ifdef AWZEAL_PREFIX_KV_BUILD
    if (pkv_cow_range(e, slot, start_pos, start_pos + n_toks - 1) < 0) return -103;   /* never write a shared page */
#endif

    int done = 0;
    int iter = 0;
    while (done < n_toks) {
        /* Double-buffered ping-pong staging: overlap CPU gather_ple_batch for sub-chunk `iter`
         * with GPU run_forward_b of sub-chunk `iter-1`, only waiting for `iter-2`'s tiny H2D copy! */
        const int buf = iter & 1;
        if (iter >= 2 && e->h2d_done[buf]) {
            cudaEventSynchronize(e->h2d_done[buf]);
        }
        int B = n_toks - done;
        if (B > Q4_MAX_B) B = Q4_MAX_B;
        int is_tail = (done + B == n_toks) ? 1 : 0;
        int logits_mode = (is_tail && compute_last_logits) ? 2 : 0;

        float   *hp_ple = buf ? e->h_ple_emb2   : e->h_ple_emb;
        int32_t *hp_tok = buf ? e->h_toks2      : e->h_toks;
        int32_t *hp_sl  = buf ? e->h_slots2     : e->h_slots;
        int32_t *hp_pos = buf ? e->h_positions2 : e->h_positions;

        gather_ple_batch(ple_table_mmap, e->ple_type, ple_rows_flat + (size_t)done * Q4_PLE_HEADS, B, hp_ple);
        for (int b = 0; b < B; b++) {
            hp_tok[b] = tok_ids[done + b];
            hp_sl[b]  = slot;
            hp_pos[b] = start_pos + done + b;
        }
        cudaMemcpyAsync(e->d_ple_emb,   hp_ple, (size_t)B * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_toks,      hp_tok, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_slots,     hp_sl,  (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_positions, hp_pos, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        if (e->h2d_done[buf]) {
            cudaEventRecord(e->h2d_done[buf], e->stream);
        }

        run_forward_b(e, B, 1, slot, logits_mode);
#ifndef AWZEAL_NO_MTP
        if (e->mtp) q4_mtp_on_prefill_subchunk(e, slot, start_pos + done, tok_ids + done, B);
#endif
#ifndef AWZEAL_NO_DFLASH2
        if (e->dflash2) q4_df2_on_prefill_subchunk(e, slot, start_pos + done, B);
#endif
        done += B;
        iter++;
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
#ifdef AWZEAL_PREFIX_KV_BUILD
        if (pkv_cow_range(e, slots[b], positions[b], positions[b]) < 0) return -103;   /* never write a shared page */
#endif
    }

    int Bp = B;
    cudaGraphExec_t g_exec = nullptr;
    int use_graph = q4_select_decode_graph(e, B, &Bp, &g_exec);

    gather_ple_batch(ple_table_mmap, e->ple_type, ple_rows_flat, B, e->h_ple_emb);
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

    if (use_graph) {
        cudaGraphLaunch(g_exec, e->stream);
    } else {
        run_forward_b(e, B, 0, -1, 1);
    }
#ifndef AWZEAL_NO_MTP
    if (e->mtp) q4_mtp_on_batch_decode(e, B, slots, tok_ids, positions);
#endif
#ifndef AWZEAL_NO_DFLASH2
    if (e->dflash2) q4_df2_on_batch_decode(e, B, slots, positions);
#endif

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
#ifdef AWZEAL_PREFIX_KV_BUILD
        if (pkv_cow_range(e, slots[b], positions[b], positions[b]) < 0) return -103;   /* never write a shared page */
#endif
    }

    int Bp = B;
    cudaGraphExec_t g_exec = nullptr;
    int use_graph = q4_select_decode_graph(e, B, &Bp, &g_exec);

    gather_ple_batch(ple_table_mmap, e->ple_type, ple_rows_flat, B, e->h_ple_emb);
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

    if (use_graph) {
        cudaGraphLaunch(g_exec, e->stream);
    } else {
        run_forward_b(e, B, 0, -1, 1);
    }

    if (any_sample) {
        cudaMemcpyAsync(e->d_temps,  e->h_temps,  (size_t)B * sizeof(float),    cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_top_ps, e->h_top_ps, (size_t)B * sizeof(float),    cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_seeds,  e->h_seeds,  (size_t)B * sizeof(uint64_t), cudaMemcpyHostToDevice, e->stream);
        k_sample_gpu_b<<<B, 256, 0, e->stream>>>(e->d_logits, e->d_am_val, e->d_temps, e->d_top_ps, e->d_seeds, Q4_VOCAB, e->d_out_toks);
    }
#ifndef AWZEAL_NO_MTP
    if (e->mtp) q4_mtp_on_batch_decode(e, B, slots, tok_ids, positions);
#endif
#ifndef AWZEAL_NO_DFLASH2
    if (e->dflash2) q4_df2_on_batch_decode(e, B, slots, positions);
#endif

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

/*KV format of this engine: 0 = fp16, 1 = tq2 (1.58-bit), 2 = tq3 (3-bit register-fused), 3 = k16v3 (FP16 K + 3-bit V) */
int q4_kv_format(void *handle) { return ((Q4Engine *)handle)->kv_quant; }
/* Exact device bytes per physical 64-token KV page (all 10 QSA layers) for this engine's KV format */
size_t q4_kv_page_bytes(void *handle) { return q4_kv_page_bytes_impl((const Q4Engine *)handle); }

/* =========================== Multimodal Vision (mmproj + M-RoPE + External Embedding) API =========================== */

void q4_set_slot_rope_delta(void *handle, int slot, int32_t rope_delta) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots) return;
    cudaMemcpyAsync(e->d_slot_rope_delta + slot, &rope_delta, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaStreamSynchronize(e->stream);
}

/* Multimodal chunked prefill: injects external float32 ViT+merger embeddings at image tokens (ext_row_ids[i] >= 0)
 * feeding qwen4_hc_embed (all 4 HC streams) while preserving exact PLE Layer-1 hashing on qwen4exp.ple.image_token_id
 * (248056) and 3D Interleaved M-RoPE (sections = [11, 11, 10]) via pos_thw_flat [n_toks, 3]. */
int32_t q4_prefill_mm_chunk(
    void *handle,
    int slot,
    const int32_t *tok_ids,
    const float   *vis_embd_base, /* [N_vis_total, Q4_E] float32 or NULL */
    const int32_t *ext_row_ids,   /* [n_toks]: -1 = tok_embd, >=0 = row in vis_embd_base */
    const int32_t *pos_thw_flat,  /* [n_toks, 3]: (t, h, w) M-RoPE coords or NULL */
    int start_pos,
    int n_toks,
    const void *ple_table_mmap,
    const int32_t *ple_rows_flat, /* [n_toks, 16] */
    int compute_last_logits
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || n_toks <= 0) return -1;
    int rc = ensure_slot_pages(e, slot, start_pos + n_toks - 1);
    if (rc < 0) return rc - 100;
#ifdef AWZEAL_PREFIX_KV_BUILD
    if (pkv_cow_range(e, slot, start_pos, start_pos + n_toks - 1) < 0) return -103;
#endif

    int done = 0;
    while (done < n_toks) {
        if (done > 0) cudaStreamSynchronize(e->stream);
        int B = n_toks - done;
        if (B > Q4_MAX_B) B = Q4_MAX_B;
        int is_tail = (done + B == n_toks) ? 1 : 0;
        int logits_mode = (is_tail && compute_last_logits) ? 2 : 0;

        gather_ple_batch(ple_table_mmap, e->ple_type, ple_rows_flat + (size_t)done * Q4_PLE_HEADS, B, e->h_ple_emb);
        int any_ext = 0;
        for (int b = 0; b < B; b++) {
            e->h_toks[b]      = tok_ids[done + b];
            e->h_slots[b]     = slot;
            e->h_positions[b] = start_pos + done + b;
            int erow = ext_row_ids ? ext_row_ids[done + b] : -1;
            if (erow >= 0 && vis_embd_base != nullptr) {
                e->h_use_ext[b] = 1u;
                memcpy(e->h_ext_emb + (size_t)b * Q4_E, vis_embd_base + (size_t)erow * Q4_E, Q4_E * sizeof(float));
                any_ext = 1;
            } else {
                e->h_use_ext[b] = 0u;
            }
            if (pos_thw_flat != nullptr) {
                const int32_t *src_thw = pos_thw_flat + (size_t)(done + b) * 3;
                e->h_pos_thw[3 * b + 0] = src_thw[0];
                e->h_pos_thw[3 * b + 1] = src_thw[1];
                e->h_pos_thw[3 * b + 2] = src_thw[2];
            }
        }
        cudaMemcpyAsync(e->d_ple_emb,   e->h_ple_emb,   (size_t)B * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_toks,      e->h_toks,      (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_slots,     e->h_slots,     (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_positions, e->h_positions, (size_t)B * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        if (any_ext) {
            cudaMemcpyAsync(e->d_ext_emb, e->h_ext_emb, (size_t)B * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
            cudaMemcpyAsync(e->d_use_ext, e->h_use_ext, (size_t)B * sizeof(uint8_t),      cudaMemcpyHostToDevice, e->stream);
        }
        if (pos_thw_flat != nullptr) {
            cudaMemcpyAsync(e->d_pos_thw, e->h_pos_thw, (size_t)B * 3 * sizeof(int32_t),  cudaMemcpyHostToDevice, e->stream);
        }

        run_forward_b_ex(
            e, B, 1, slot, logits_mode,
            any_ext ? e->d_ext_emb : nullptr,
            any_ext ? e->d_use_ext : nullptr,
            (pos_thw_flat != nullptr) ? e->d_pos_thw : nullptr
        );
#ifndef AWZEAL_NO_DFLASH2
        if (e->dflash2) q4_df2_on_prefill_subchunk(e, slot, start_pos + done, B);
#endif
        done += B;
    }

    int32_t next_tok = -1;
    if (compute_last_logits) {
        cudaMemcpyAsync(&next_tok, e->d_out_toks, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    }
    cudaStreamSynchronize(e->stream);
    return next_tok;
}

int q4_mmproj_load(void *handle, const char *gguf_path) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    if (e->mmproj) { mm_ctx_free(e->mmproj); e->mmproj = nullptr; }
    int rc = -1;
    /* Dedicated non-blocking CUDA stream so concurrent HTTP vision encodes never collide with e->stream graph capture */
    MmProjCtx *mm = mm_ctx_load(gguf_path, nullptr, Q4_E, &rc);
    if (!mm) return rc;
    e->mmproj = mm;
    return 0;
}

void q4_mmproj_free(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->mmproj) return;
    mm_ctx_free(e->mmproj);
    e->mmproj = nullptr;
}

int q4_mmproj_ready(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    return (e && e->mmproj && e->mmproj->ready) ? 1 : 0;
}

size_t q4_mmproj_vram_bytes(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    return (e && e->mmproj) ? e->mmproj->vram_weights_bytes : 0;
}

int q4_mmproj_dims(
    void *handle,
    int *out_patch, int *out_merge, int *out_proj_dim, int *out_img_size,
    float *out_mean3, float *out_std3
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->mmproj) return -1;
    return mm_ctx_dims(e->mmproj, out_patch, out_merge, out_proj_dim, out_img_size, out_mean3, out_std3);
}

int q4_mmproj_encode_rgb(
    void *handle,
    const float *rgb_chw, int width, int height,
    float *out_embd_f32, int *out_nx, int *out_ny
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->mmproj) return -1;
    return mm_ctx_encode_rgb(e->mmproj, rgb_chw, width, height, out_embd_f32, out_nx, out_ny);
}

/* Standalone C-ABI aliases (compatible with /opt/awzeal/awzeal_mmproj.cu callers) */
static MmProjCtx *g_q4_standalone_mmproj = nullptr;

void awzeal_mmproj_free(void) {
    if (g_q4_standalone_mmproj) {
        mm_ctx_free(g_q4_standalone_mmproj);
        g_q4_standalone_mmproj = nullptr;
    }
}

int awzeal_mmproj_load(const char *gguf_path) {
    awzeal_mmproj_free();
    int rc = -1;
    g_q4_standalone_mmproj = mm_ctx_load(gguf_path, nullptr, 0, &rc);
    return rc;
}

int awzeal_mmproj_dims(
    int *out_patch, int *out_merge, int *out_proj_dim, int *out_img_size,
    float *out_mean3, float *out_std3
) {
    return mm_ctx_dims(g_q4_standalone_mmproj, out_patch, out_merge, out_proj_dim, out_img_size, out_mean3, out_std3);
}

int awzeal_mmproj_encode_rgb(
    const float *rgb_chw, int width, int height,
    float *out_embd_f32, int *out_nx, int *out_ny
) {
    return mm_ctx_encode_rgb(g_q4_standalone_mmproj, rgb_chw, width, height, out_embd_f32, out_nx, out_ny);
}

#ifdef AWZEAL_KV_TAP
/* TEST-ONLY: copy the [10, 4096] per-QSA-layer last-row attention outputs of the most recent forward to host */
int q4_kv_tap_read(void *handle, float *host_out) {
    Q4Engine *e = (Q4Engine *)handle;
    cudaStreamSynchronize(e->stream);
    return cudaMemcpy(host_out, e->d_kv_tap, (size_t)Q4_N_QSA * 4096 * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess ? 0 : -1;
}
#endif

/* ==================== Per-Request LoRA & Top-K Logprobs API ==================== */

int q4_lora_register(void *handle, int adapter_id, const char *name, float alpha, int rank) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || adapter_id < 0 || adapter_id >= Q4_LORA_MAX_ADAPTERS) return -1;
    if (rank <= 0 || rank > Q4_LORA_MAX_RANK) return -2;
    Q4LoraState *ls = q4_lora_ensure(e);
    if (!ls) return -3;
    q4_invalidate_lora_graphs(e);
    Q4LoraAdapter *ad = &ls->adapters[adapter_id];
    /* Clear any prior tensors on re-registration */
    for (int il = 0; il < Q4_N_LAYERS; il++) {
        for (int t = 0; t < Q4_LORA_N_TARGETS; t++) {
            if (ad->mat[il][t].d_a) { cudaFree(ad->mat[il][t].d_a); ad->mat[il][t].d_a = NULL; }
            if (ad->mat[il][t].d_b) { cudaFree(ad->mat[il][t].d_b); ad->mat[il][t].d_b = NULL; }
            ad->mat[il][t].rank = 0;
        }
    }
    ad->registered = 1;
    ad->alpha      = (alpha > 0.0f) ? alpha : (float)rank;
    ad->rank       = rank;
    ad->n_tensors  = 0;
    snprintf(ad->name, sizeof(ad->name), "%s", (name && *name) ? name : "adapter");
    return 0;
}

int q4_lora_set_tensor(
    void *handle, int adapter_id, int layer, int target_id,
    const float *h_a, const float *h_b, int in_dim, int out_dim, int rank
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !h_a || !h_b) return -1;
    if (adapter_id < 0 || adapter_id >= Q4_LORA_MAX_ADAPTERS) return -2;
    if (layer < 0 || layer >= Q4_N_LAYERS) return -3;
    if (target_id < 0 || target_id >= Q4_LORA_N_TARGETS) return -4;
    if (rank <= 0 || rank > Q4_LORA_MAX_RANK || in_dim <= 0 || out_dim <= 0) return -5;
    Q4LoraState *ls = q4_lora_ensure(e);
    if (!ls || !ls->adapters[adapter_id].registered) return -6;
    q4_invalidate_lora_graphs(e);

    Q4LoraMatrix *m = &ls->adapters[adapter_id].mat[layer][target_id];
    if (m->d_a) { cudaFree(m->d_a); m->d_a = NULL; }
    if (m->d_b) { cudaFree(m->d_b); m->d_b = NULL; }

    size_t na = (size_t)rank * (size_t)in_dim * sizeof(float);
    size_t nb = (size_t)out_dim * (size_t)rank * sizeof(float);
    if (cudaMalloc(&m->d_a, na) != cudaSuccess || cudaMalloc(&m->d_b, nb) != cudaSuccess) {
        if (m->d_a) { cudaFree(m->d_a); m->d_a = NULL; }
        if (m->d_b) { cudaFree(m->d_b); m->d_b = NULL; }
        return -7;
    }
    cudaMemcpy(m->d_a, h_a, na, cudaMemcpyHostToDevice);
    cudaMemcpy(m->d_b, h_b, nb, cudaMemcpyHostToDevice);
    m->in_dim  = in_dim;
    m->out_dim = out_dim;
    m->rank    = rank;
    ls->adapters[adapter_id].n_tensors++;
    if (target_id == Q4_LORA_SHEXP_GATE || target_id == Q4_LORA_SHEXP_UP) {
        ls->has_shexp_gu = 1;
    }
    return 0;
}

int q4_lora_set_slot_scale(void *handle, int slot, int adapter_id, float scale) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots) return -1;
    if (adapter_id < 0 || adapter_id >= Q4_LORA_MAX_ADAPTERS) return -2;
    Q4LoraState *ls = q4_lora_ensure(e);
    if (!ls) return -3;
    q4_lora_set_slot_scale_internal(e, slot, adapter_id, scale);
    return 0;
}

int q4_lora_graph_ready(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return 0;
    int mask = 0;
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (!e->routing_graphs[s].in_use) continue;
        if (e->routing_graphs[s].top_k != e->moe_top_k ||
            e->routing_graphs[s].eq4_rescale != e->moe_eq4_rescale) continue;
        for (int bi = 0; bi < 5; bi++) {
            if (e->routing_graphs[s].lora_graph_ready[bi] == 1) mask |= (1 << bi);
        }
        return mask;
    }
    return 0;
}

int q4_lora_clear_slot(void *handle, int slot) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots) return -1;
    q4_lora_reset_slot_internal(e, slot);
    return 0;
}

int q4_lora_slot_has_active(void *handle, int slot) {
    Q4Engine *e = (Q4Engine *)handle;
    const Q4LoraState *ls = e ? q4_lora_of(e) : NULL;
    if (!ls || slot < 0 || slot >= Q4_LORA_MAX_SLOTS) return 0;
    for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) {
        if (ls->h_slot_scales[slot][a] != 0.0f) return 1;
    }
    return 0;
}

int q4_get_logits_topk(
    void *handle, int row, int k,
    int32_t *out_ids, float *out_logprobs,
    int32_t target_id, float *out_target_logprob
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || row < 0 || row >= Q4_MAX_B) return -1;
    float *h_logits = (float *)malloc((size_t)Q4_VOCAB * sizeof(float));
    if (!h_logits) return -2;
    cudaStreamSynchronize(e->stream);
    cudaError_t err = cudaMemcpy(
        h_logits,
        e->d_logits + (size_t)row * Q4_VOCAB,
        (size_t)Q4_VOCAB * sizeof(float),
        cudaMemcpyDeviceToHost
    );
    if (err != cudaSuccess) {
        free(h_logits);
        return -3;
    }
    q4_logprobs_topk_host(h_logits, Q4_VOCAB, k, out_ids, out_logprobs, target_id, out_target_logprob);
    free(h_logits);
    return 0;
}

/* Standalone GPU LoRA parity test hook: computes Y += (alpha/rank) * scale * B * (A * X) on GPU */
int q4_lora_apply_standalone(
    const float *h_a, const float *h_b, const float *h_x, float *h_y,
    int B, int in_dim, int out_dim, int rank, float alpha, float scale
) {
    if (!h_a || !h_b || !h_x || !h_y || B <= 0 || in_dim <= 0 || out_dim <= 0 || rank <= 0 || rank > Q4_LORA_MAX_RANK)
        return -1;
    float *d_a = NULL, *d_b = NULL, *d_x = NULL, *d_y = NULL, *d_h = NULL;
    size_t sa = (size_t)rank * in_dim * sizeof(float);
    size_t sb = (size_t)out_dim * rank * sizeof(float);
    size_t sx = (size_t)B * in_dim * sizeof(float);
    size_t sy = (size_t)B * out_dim * sizeof(float);
    size_t sh = (size_t)B * rank * sizeof(float);
    if (cudaMalloc(&d_a, sa) != cudaSuccess || cudaMalloc(&d_b, sb) != cudaSuccess ||
        cudaMalloc(&d_x, sx) != cudaSuccess || cudaMalloc(&d_y, sy) != cudaSuccess ||
        cudaMalloc(&d_h, sh) != cudaSuccess) {
        if (d_a) cudaFree(d_a);
        if (d_b) cudaFree(d_b);
        if (d_x) cudaFree(d_x);
        if (d_y) cudaFree(d_y);
        if (d_h) cudaFree(d_h);
        return -2;
    }
    cudaMemcpy(d_a, h_a, sa, cudaMemcpyHostToDevice);
    cudaMemcpy(d_b, h_b, sb, cudaMemcpyHostToDevice);
    cudaMemcpy(d_x, h_x, sx, cudaMemcpyHostToDevice);
    cudaMemcpy(d_y, h_y, sy, cudaMemcpyHostToDevice);
    float alpha_over_r = (alpha > 0.0f) ? (alpha / (float)rank) : 1.0f;
    k_lora_proj_a_b<<<dim3(rank, B), 256>>>(d_a, d_x, NULL, NULL, 0, alpha_over_r, scale, d_h, in_dim, rank);
    k_lora_proj_b_add_b<<<dim3((out_dim + 255) / 256, B), 256>>>(d_b, d_h, NULL, NULL, 0, scale, NULL, d_y, out_dim, rank);
    cudaError_t err = cudaDeviceSynchronize();
    if (err == cudaSuccess) {
        cudaMemcpy(h_y, d_y, sy, cudaMemcpyDeviceToHost);
    }
    cudaFree(d_a); cudaFree(d_b); cudaFree(d_x); cudaFree(d_y); cudaFree(d_h);
    return (err == cudaSuccess) ? 0 : -3;
}

int q4_compute_logprobs_topk_f32(
    const float *h_logits, int vocab, int k,
    int32_t *out_ids, float *out_logprobs,
    int32_t target_id, float *out_target_logprob
) {
    if (!h_logits || vocab <= 0) return -1;
    q4_logprobs_topk_host(h_logits, vocab, k, out_ids, out_logprobs, target_id, out_target_logprob);
    return 0;
}

int q4_max_batch_size(void) { return Q4_MAX_B; }

/* ==================== Per-Request Dynamic MoE Top-K + EMNLP 2026 Eq. 4 Routing API ==================== */

int q4_moe_routing_abi(void) { return 1; }

int q4_set_moe_routing(void *handle, int top_k, int eq4_rescale) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    if (top_k < 1 || top_k > Q4_TOPK_MAX || top_k > e->n_exp) return -2;
    if (eq4_rescale != 0 && eq4_rescale != 1) return -3;
    e->moe_top_k = top_k;
    e->moe_eq4_rescale = eq4_rescale;
    return 0;
}

int q4_get_moe_routing(void *handle, int *out_top_k, int *out_eq4_rescale) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    if (out_top_k) *out_top_k = e->moe_top_k;
    if (out_eq4_rescale) *out_eq4_rescale = e->moe_eq4_rescale;
    return 0;
}

int q4_get_default_moe_routing(void *handle, int *out_top_k, int *out_eq4_rescale) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    if (out_top_k) *out_top_k = e->default_moe_top_k;
    if (out_eq4_rescale) *out_eq4_rescale = e->default_moe_eq4_rescale;
    return 0;
}

int q4_reset_moe_routing(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    e->moe_top_k = e->default_moe_top_k;
    e->moe_eq4_rescale = e->default_moe_eq4_rescale;
    return 0;
}

int q4_routing_graph_slots_used(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return 0;
    int n = 0;
    for (int s = 0; s < Q4_ROUTING_GRAPH_SLOTS; s++) {
        if (e->routing_graphs[s].in_use) n++;
    }
    return n;
}

} /* extern "C" */
