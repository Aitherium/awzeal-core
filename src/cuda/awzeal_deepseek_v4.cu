/*
 * awzeal_deepseek_v4.cu — Pure-CUDA Native Engine for AitherApex-284B (DeepSeek-V4-Flash)
 *                         and AitherApex-552B (DeepSeek-V4.1-Flash)
 *
 * Copyright Aitherium, LLC.
 *
 * Architecture highlights:
 *   - Multi-Head Hyper-Connections (mHC, hc_mult=4) with 20-iter Sinkhorn-Knopp mixing
 *   - Full Attention (layers 0..1), SWA-128 + CSA (ratio=4) + Lightning Indexer (top-512)
 *     (even layers 2..42), and SWA-128 + HCA (ratio=128) (odd layers 3..41)
 *   - Shared K=V MQA (n_head=64, n_head_kv=1, head_dim=512, n_rot=64 offset=448),
 *     YaRN RoPE (LLAMA_ROPE_TYPE_NORM) + attn_sinks[64] + inverse RoPE (de-RoPE)
 *   - Grouped Low-Rank Output Projection (wo_a [8, 1024, 4096], wo_b [4096, 8192])
 *   - Hash MoE (layers 0..2 via ffn_gate_tid2eid) + sqrt(softplus) MoE (layers 3..42)
 *   - Native GGML_TYPE_PTQ1_0 (143, 1.75 bpw, dp4a) & GGML_TYPE_LB2_BIN (150, v3 hybrid-sparse)
 *     + Q8_0, Q6_K, Q5_K, Q4_K, BF16, F16, F32
 *   - Forward-compatible DeepSeek-V4.1 Engram hooks & routing normalization
 *   - Zero-sync Blackwell CUDA Graph capture (sm_121 DGX Spark & sm_120 RTX 5090) for B=1 decode
 *   - Exposes the standard awzeal q4_* C ABI + dsv4_configure for seamless awzeal-d dispatch
 */

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <float.h>
#include <unistd.h>
#include <pthread.h>

#include "awzeal_prefill_stream.cuh"

#define DSV4_MAX_ENGRAM 4
#define DSV4_ENGRAM_WORKERS 16

/* =========================== GGML Type Constants =========================== */

#define GGML_F32      0
#define GGML_F16      1
#define GGML_Q8_0     8
#define GGML_Q4_K     12
#define GGML_Q5_K     13
#define GGML_Q6_K     14
#define GGML_I32      26
#define GGML_BF16     30
#define GGML_PTQ1_0   143
#define GGML_LB2_BIN  150

#define DSV4_MAX_LAYERS     64
#define DSV4_MAX_HC         4
#define DSV4_MAX_TOPK       16
#define DSV4_MAX_SLOTS      16
#define DSV4_LID_TOPK_MAX   512
#define DSV4_PAGE_SIZE      64

#define LB2_MAGIC              0x4232424Cu
#define LB2_VER_V3             3u
#define LB2_FLAG_VAR_RANK      1u
#define LB2_FLAG_HYBRID_SPARSE 2u

#define WARPS_PER_BLK  4
#define PTQ1_WARPS     8
#define PTQ1_THREADS   (PTQ1_WARPS * 32)
#define LB2_WARPS      8
#define LB2_THREADS    (LB2_WARPS * 32)

/* =========================== GGML Block Structs =========================== */

#pragma pack(push, 1)
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};

struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};

struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};

struct block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};

struct block_ptq1_0 {
    uint8_t  qs[26];
    uint16_t d;
};
#pragma pack(pop)

static_assert(sizeof(block_q8_0)   == 34,  "block_q8_0 must be 34 B");
static_assert(sizeof(block_q4_K)   == 144, "block_q4_K must be 144 B");
static_assert(sizeof(block_q5_K)   == 176, "block_q5_K must be 176 B");
static_assert(sizeof(block_q6_K)   == 210, "block_q6_K must be 210 B");
static_assert(sizeof(block_ptq1_0) == 28,  "block_ptq1_0 must be 28 B");

struct lb2_hdr {
    uint32_t magic, n_out, n_in, r, off_h, off_g, off_l, off_vt, off_u, rec_bytes, version, flags;
};

struct lb2_v3_dir {
    uint32_t magic;            /* 0x4232424C ("LB2B") */
    uint32_t n_out;            /* logical rows of W */
    uint32_t n_in;             /* logical cols of W (multiple of 32) */
    uint32_t r_max;            /* max_e rec_ranks[e] (multiple of 32) */
    uint32_t n_experts;        /* E */
    uint32_t off_offsets;      /* uint64_t rec_offsets[E] */
    uint32_t off_ranks;        /* uint32_t rec_ranks[E] */
    uint32_t off_records;      /* first 64B-aligned LB2B record */
    uint32_t n_lb2_recs;       /* count of experts with rec_ranks[e] > 0 */
    uint32_t off_dense_slots;  /* int32_t dense_slots[E] when HYBRID_SPARSE */
    uint32_t version;          /* 3 */
    uint32_t flags;            /* LB2_FLAG_VAR_RANK [| LB2_FLAG_HYBRID_SPARSE] */
    uint64_t total_bytes;      /* total byte length */
    uint64_t off_ptq1_data;    /* byte offset of contiguous hot PTQ1_0 experts (0 if none) */
};

/* =========================== Device Math Helpers =========================== */

static __device__ __forceinline__ float d_fp16(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

static __device__ __forceinline__ float d_bf16(uint16_t b) {
    return __uint_as_float(((uint32_t)b) << 16);
}

static __device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ __forceinline__ float d_softplus(float x) {
    return (x > 20.0f) ? x : log1pf(expf(x));
}

static __device__ __forceinline__ float d_swiglu_clamp(float g, float u, float limit) {
    if (limit > 1e-6f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ int32_t az_dp4a(uint32_t a, uint32_t b, int32_t c) {
#if __CUDA_ARCH__ >= 610
    return __dp4a((int32_t)a, (int32_t)b, c);
#else
    int32_t acc = c;
    acc += (int8_t)(a & 0xFF) * (int8_t)(b & 0xFF);
    acc += (int8_t)((a >> 8) & 0xFF) * (int8_t)((b >> 8) & 0xFF);
    acc += (int8_t)((a >> 16) & 0xFF) * (int8_t)((b >> 16) & 0xFF);
    acc += (int8_t)((a >> 24) & 0xFF) * (int8_t)((b >> 24) & 0xFF);
    return acc;
#endif
}

static __device__ __forceinline__ uint32_t az_trits4_dp4a(uint32_t ev, uint32_t od, uint32_t p3) {
    uint32_t e = ((ev * p3) & 0x00FF00FFu) * 3u;
    uint32_t o = ((od * p3) & 0x00FF00FFu) * 3u;
    uint32_t b0 = ((e >> 8) & 0xFFu) - 1u;
    uint32_t b1 = ((o >> 8) & 0xFFu) - 1u;
    uint32_t b2 = ((e >> 24) & 0xFFu) - 1u;
    uint32_t b3 = ((o >> 24) & 0xFFu) - 1u;
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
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

/* =========================== Quantized Row Dot Products =========================== */

static __device__ __forceinline__ float dot_f32_row(const float *w, const float *x, int K, int lane) {
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) acc += w[i] * x[i];
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_f16_row(const uint16_t *w, const float *x, int K, int lane) {
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) acc += d_fp16(w[i]) * x[i];
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_bf16_row(const uint16_t *w, const float *x, int K, int lane) {
    float acc = 0.0f;
    for (int i = lane; i < K; i += 32) acc += d_bf16(w[i]) * x[i];
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_q8_0_row(const block_q8_0 *w, const float *x, int K, int lane) {
    const int nb = K >> 5;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const block_q8_0 &blk = w[b];
        float d = d_fp16(__ldg(&blk.d));
        const float4 *xb4 = (const float4 *)(x + (b << 5));
        const int8_t *qs = blk.qs;
        float s = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            float4 xv = __ldg(xb4 + i);
            int j = i << 2;
            s += (float)__ldg(qs + j + 0) * xv.x
               + (float)__ldg(qs + j + 1) * xv.y
               + (float)__ldg(qs + j + 2) * xv.z
               + (float)__ldg(qs + j + 3) * xv.w;
        }
        acc += d * s;
    }
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_q4_K_row(const block_q4_K *w, const float *x, int K, int lane) {
    const int nb = K >> 8;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const block_q4_K &blk = w[b];
        float d = d_fp16(__ldg(&blk.d));
        float dmin = d_fp16(__ldg(&blk.dmin));
        const float *xb = x + (b << 8);
        float bsum = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; j++) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j,     blk.scales, sc0, m0);
            get_scale_min_k4(2 * j + 1, blk.scales, sc1, m1);
            float d0 = d * (float)sc0, min0 = dmin * (float)m0;
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            const uint32_t *q4 = (const uint32_t *)(blk.qs + j * 32);
            const float4 *x0 = (const float4 *)(xb + j * 64);
            const float4 *x1 = (const float4 *)(xb + j * 64 + 32);
            float s0 = 0.0f, sx0 = 0.0f, s1 = 0.0f, sx1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; i++) {
                uint32_t qw = __ldg(q4 + i);
                float4 a0 = __ldg(x0 + i);
                float4 a1 = __ldg(x1 + i);
                sx0 += a0.x + a0.y + a0.z + a0.w;
                sx1 += a1.x + a1.y + a1.z + a1.w;
                s0 += (float)( qw        & 0x0Fu) * a0.x
                    + (float)((qw >>  8) & 0x0Fu) * a0.y
                    + (float)((qw >> 16) & 0x0Fu) * a0.z
                    + (float)((qw >> 24) & 0x0Fu) * a0.w;
                s1 += (float)((qw >>  4) & 0x0Fu) * a1.x
                    + (float)((qw >> 12) & 0x0Fu) * a1.y
                    + (float)((qw >> 20) & 0x0Fu) * a1.z
                    + (float)((qw >> 28) & 0x0Fu) * a1.w;
            }
            bsum += d0 * s0 - min0 * sx0 + d1 * s1 - min1 * sx1;
        }
        acc += bsum;
    }
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_q5_K_row(const block_q5_K *w, const float *x, int K, int lane) {
    const int nb = K >> 8;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const block_q5_K &blk = w[b];
        float d = d_fp16(blk.d);
        float dmin = d_fp16(blk.dmin);
        const float *xb = x + (b << 8);
        float bsum = 0.0f;
        for (int j = 0; j < 4; j++) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4(2 * j,     blk.scales, sc0, m0);
            get_scale_min_k4(2 * j + 1, blk.scales, sc1, m1);
            float d0 = d * (float)sc0, min0 = dmin * (float)m0;
            float d1 = d * (float)sc1, min1 = dmin * (float)m1;
            const uint8_t *q = blk.qs + j * 32;
            const float *x0 = xb + j * 64;
            const float *x1 = x0 + 32;
            uint8_t u1 = (uint8_t)(1u << (2 * j));
            uint8_t u2 = (uint8_t)(1u << (2 * j + 1));
            float s0 = 0.0f, sx0 = 0.0f, s1 = 0.0f, sx1 = 0.0f;
#pragma unroll
            for (int l = 0; l < 32; l++) {
                uint8_t qv = q[l];
                uint8_t qh = blk.qh[l];
                int q0 = (qv & 0x0F) + ((qh & u1) ? 16 : 0);
                int q1 = (qv >> 4)   + ((qh & u2) ? 16 : 0);
                s0  += (float)q0 * x0[l];
                sx0 += x0[l];
                s1  += (float)q1 * x1[l];
                sx1 += x1[l];
            }
            bsum += d0 * s0 - min0 * sx0 + d1 * s1 - min1 * sx1;
        }
        acc += bsum;
    }
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_q6_K_row(const block_q6_K *w, const float *x, int K, int lane) {
    const int nb = K >> 8;
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const block_q6_K &blk = w[b];
        float d = d_fp16(blk.d);
        const float *xb = x + (b << 8);
        float bsum = 0.0f;
        for (int n = 0; n < 2; n++) {
            const uint8_t *ql = blk.ql + n * 64;
            const uint8_t *qh = blk.qh + n * 32;
            const int8_t  *sc = blk.scales + n * 8;
            const float   *xn = xb + n * 128;
            for (int l = 0; l < 32; l++) {
                int is = l / 16;
                int8_t q1 = (int8_t)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int8_t q2 = (int8_t)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int8_t q3 = (int8_t)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
                int8_t q4 = (int8_t)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
                bsum += (float)sc[is + 0] * (float)q1 * xn[l + 0]
                      + (float)sc[is + 2] * (float)q2 * xn[l + 32]
                      + (float)sc[is + 4] * (float)q3 * xn[l + 64]
                      + (float)sc[is + 6] * (float)q4 * xn[l + 96];
            }
        }
        acc += d * bsum;
    }
    return warp_sum(acc);
}

static __device__ __forceinline__ float dot_ptq1_row_dp4a(
    const uint32_t * __restrict__ w_row,
    const float * __restrict__ ad_row,
    const uint4 * __restrict__ aq_row,
    uint32_t n_ptq1,
    uint32_t lane
) {
    float acc_f = 0.0f;
    for (uint32_t i = lane; i < n_ptq1; i += 32u) {
        const uint32_t *wb = w_row + (size_t)i * 7u;
        uint32_t w0 = __ldg(wb + 0u), w1 = __ldg(wb + 1u);
        uint32_t w2 = __ldg(wb + 2u), w3 = __ldg(wb + 3u);
        uint32_t w4 = __ldg(wb + 4u), w5 = __ldg(wb + 5u);
        uint32_t w6 = __ldg(wb + 6u);
        float d0 = d_fp16((uint16_t)(w6 >> 16));

        uint32_t ev0 = w0 & 0x00FF00FFu, od0 = (w0 >> 8) & 0x00FF00FFu;
        uint32_t ev1 = w1 & 0x00FF00FFu, od1 = (w1 >> 8) & 0x00FF00FFu;
        uint32_t ev2 = w2 & 0x00FF00FFu, od2 = (w2 >> 8) & 0x00FF00FFu;
        uint32_t ev3 = w3 & 0x00FF00FFu, od3 = (w3 >> 8) & 0x00FF00FFu;
        uint32_t ev4 = w4 & 0x00FF00FFu, od4 = (w4 >> 8) & 0x00FF00FFu;
        uint32_t ev5 = w5 & 0x00FF00FFu, od5 = (w5 >> 8) & 0x00FF00FFu;

        uint32_t qa = i * 8u;
        uint4 a0 = __ldg(aq_row + qa + 0u), a1 = __ldg(aq_row + qa + 1u);
        int32_t s0 = 0;
        s0 = az_dp4a(az_trits4_dp4a(ev0, od0, 1u),  a0.x, s0);
        s0 = az_dp4a(az_trits4_dp4a(ev1, od1, 1u),  a0.y, s0);
        s0 = az_dp4a(az_trits4_dp4a(ev2, od2, 1u),  a0.z, s0);
        s0 = az_dp4a(az_trits4_dp4a(ev3, od3, 1u),  a0.w, s0);
        s0 = az_dp4a(az_trits4_dp4a(ev0, od0, 3u),  a1.x, s0);
        s0 = az_dp4a(az_trits4_dp4a(ev1, od1, 3u),  a1.y, s0);
        s0 = az_dp4a(az_trits4_dp4a(ev2, od2, 3u),  a1.z, s0);
        s0 = az_dp4a(az_trits4_dp4a(ev3, od3, 3u),  a1.w, s0);

        uint4 a2 = __ldg(aq_row + qa + 2u), a3 = __ldg(aq_row + qa + 3u);
        int32_t s1 = 0;
        s1 = az_dp4a(az_trits4_dp4a(ev0, od0, 9u),  a2.x, s1);
        s1 = az_dp4a(az_trits4_dp4a(ev1, od1, 9u),  a2.y, s1);
        s1 = az_dp4a(az_trits4_dp4a(ev2, od2, 9u),  a2.z, s1);
        s1 = az_dp4a(az_trits4_dp4a(ev3, od3, 9u),  a2.w, s1);
        s1 = az_dp4a(az_trits4_dp4a(ev0, od0, 27u), a3.x, s1);
        s1 = az_dp4a(az_trits4_dp4a(ev1, od1, 27u), a3.y, s1);
        s1 = az_dp4a(az_trits4_dp4a(ev2, od2, 27u), a3.z, s1);
        s1 = az_dp4a(az_trits4_dp4a(ev3, od3, 27u), a3.w, s1);

        uint4 a4 = __ldg(aq_row + qa + 4u), a5 = __ldg(aq_row + qa + 5u);
        int32_t s2 = 0;
        s2 = az_dp4a(az_trits4_dp4a(ev0, od0, 81u), a4.x, s2);
        s2 = az_dp4a(az_trits4_dp4a(ev1, od1, 81u), a4.y, s2);
        s2 = az_dp4a(az_trits4_dp4a(ev2, od2, 81u), a4.z, s2);
        s2 = az_dp4a(az_trits4_dp4a(ev3, od3, 81u), a4.w, s2);
        s2 = az_dp4a(az_trits4_dp4a(ev4, od4, 1u),  a5.x, s2);
        s2 = az_dp4a(az_trits4_dp4a(ev5, od5, 1u),  a5.y, s2);
        s2 = az_dp4a(az_trits4_dp4a(ev4, od4, 3u),  a5.z, s2);
        s2 = az_dp4a(az_trits4_dp4a(ev5, od5, 3u),  a5.w, s2);

        uint4 a6 = __ldg(aq_row + qa + 6u), a7 = __ldg(aq_row + qa + 7u);
        int32_t s3 = 0;
        s3 = az_dp4a(az_trits4_dp4a(ev4, od4, 9u),  a6.x, s3);
        s3 = az_dp4a(az_trits4_dp4a(ev5, od5, 9u),  a6.y, s3);
        s3 = az_dp4a(az_trits4_dp4a(ev4, od4, 27u), a6.z, s3);
        s3 = az_dp4a(az_trits4_dp4a(ev5, od5, 27u), a6.w, s3);
        s3 = az_dp4a(az_trits4_dp4a(ev4, od4, 81u), a7.x, s3);
        s3 = az_dp4a(az_trits4_dp4a(ev5, od5, 81u), a7.y, s3);

        uint32_t qh01 = ((w6 & 0xFFFFu) << 16) | (w6 & 0xFFFFu);
        uint32_t qev  = qh01 & 0x00FF00FFu;
        uint32_t qod  = (qh01 >> 8) & 0x00FF00FFu;
        uint32_t t01  = az_trits4_dp4a(qev, qod, 1u);
        uint32_t t11  = az_trits4_dp4a(qev, qod, 3u);
        uint32_t t21  = az_trits4_dp4a(qev, qod, 9u);
        uint32_t t31  = az_trits4_dp4a(qev, qod, 27u);
        uint32_t qh_lo = (t01 & 0xFFFFu) | ((t11 & 0xFFFFu) << 16);
        uint32_t qh_hi = (t21 & 0xFFFFu) | ((t31 & 0xFFFFu) << 16);
        s3 = az_dp4a(qh_lo, a7.z, s3);
        s3 = az_dp4a(qh_hi, a7.w, s3);

        float blk_sum = __ldg(ad_row + i * 4u + 0u) * (float)s0
                      + __ldg(ad_row + i * 4u + 1u) * (float)s1
                      + __ldg(ad_row + i * 4u + 2u) * (float)s2
                      + __ldg(ad_row + i * 4u + 3u) * (float)s3;
        acc_f += d0 * blk_sum;
    }
    return warp_sum(acc_f);
}

static __device__ __forceinline__ size_t ggml_row_bytes_d(int wtype, int K) {
    switch (wtype) {
        case GGML_F32:    return (size_t)K * 4u;
        case GGML_F16:    return (size_t)K * 2u;
        case GGML_BF16:   return (size_t)K * 2u;
        case GGML_Q8_0:   return (size_t)(K >> 5) * sizeof(block_q8_0);
        case GGML_Q4_K:   return (size_t)(K >> 8) * sizeof(block_q4_K);
        case GGML_Q5_K:   return (size_t)(K >> 8) * sizeof(block_q5_K);
        case GGML_Q6_K:   return (size_t)(K >> 8) * sizeof(block_q6_K);
        case GGML_PTQ1_0: return (size_t)(K >> 7) * sizeof(block_ptq1_0);
        default:          return (size_t)K * 4u;
    }
}

static __device__ __forceinline__ float dot_any_row(const uint8_t *row_ptr, int wtype, const float *x, int K, int lane) {
    switch (wtype) {
        case GGML_F32:  return dot_f32_row((const float *)row_ptr, x, K, lane);
        case GGML_F16:  return dot_f16_row((const uint16_t *)row_ptr, x, K, lane);
        case GGML_BF16: return dot_bf16_row((const uint16_t *)row_ptr, x, K, lane);
        case GGML_Q8_0: return dot_q8_0_row((const block_q8_0 *)row_ptr, x, K, lane);
        case GGML_Q4_K: return dot_q4_K_row((const block_q4_K *)row_ptr, x, K, lane);
        case GGML_Q5_K: return dot_q5_K_row((const block_q5_K *)row_ptr, x, K, lane);
        case GGML_Q6_K: return dot_q6_K_row((const block_q6_K *)row_ptr, x, K, lane);
        default:        return 0.0f;
    }
}

/* =========================== Generic GEMV & Quantization Kernels =========================== */

__global__ void k_gemv_any(
    const void * __restrict__ W, int wtype,
    const float * __restrict__ x,
    float * __restrict__ y,
    int M, int K,
    float scale_out
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLK + wid;
    if (row >= M) return;
    const size_t rb = ggml_row_bytes_d(wtype, K);
    const uint8_t *w_row = (const uint8_t *)W + (size_t)row * rb;
    float v = dot_any_row(w_row, wtype, x, K, lane);
    if (lane == 0) y[row] = v * scale_out;
}

/* Grouped GEMV for wo_a: W is [n_groups, M_g, K_g], x is [n_groups, K_g], y is [n_groups, M_g] */
__global__ void k_gemv_grouped(
    const void * __restrict__ W, int wtype,
    const float * __restrict__ x,
    float * __restrict__ y,
    int n_groups, int M_g, int K_g
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLK + wid;
    const int g    = blockIdx.y;
    if (row >= M_g || g >= n_groups) return;
    const size_t rb = ggml_row_bytes_d(wtype, K_g);
    const uint8_t *w_row = (const uint8_t *)W + ((size_t)g * M_g + row) * rb;
    float v = dot_any_row(w_row, wtype, x + (size_t)g * K_g, K_g, lane);
    if (lane == 0) y[(size_t)g * M_g + row] = v;
}

/* Quantize F32 activation rows [n_rows, K] into per-32 int8 (aq) + float scale (ad) */
__global__ void k_quant_act32_f32(
    const float * __restrict__ src,
    int K, int n_rows,
    int8_t * __restrict__ aq_out,
    float * __restrict__ ad_out
) {
    const int n_g32 = K >> 5;
    const int g = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int r = blockIdx.y;
    if (g >= n_g32 || r >= n_rows) return;
    float v = src[(size_t)r * K + (g << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, o));
    float scale = amax * (1.0f / 127.0f);
    float inv_s = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_s);
    q = max(-127, min(127, q));
    aq_out[(size_t)r * K + (g << 5) + lane] = (int8_t)q;
    if (lane == 0) ad_out[(size_t)r * n_g32 + g] = scale;
}

/* =========================== Embedding & RMSNorm Kernels =========================== */

__global__ void k_dsv4_embed_hc(
    const void * __restrict__ tok_embd, int wtype,
    const int32_t * __restrict__ d_tok_id,
    float * __restrict__ H_out, /* [hc_mult, n_embd] */
    int n_embd, int hc_mult
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    const int tok = *d_tok_id;
    const size_t rb = ggml_row_bytes_d(wtype, n_embd);
    const uint8_t *row = (const uint8_t *)tok_embd + (size_t)tok * rb;
    float val = 0.0f;
    if (wtype == GGML_F32) {
        val = ((const float *)row)[d];
    } else if (wtype == GGML_F16) {
        val = d_fp16(((const uint16_t *)row)[d]);
    } else if (wtype == GGML_BF16) {
        val = d_bf16(((const uint16_t *)row)[d]);
    } else if (wtype == GGML_Q8_0) {
        const block_q8_0 &blk = ((const block_q8_0 *)row)[d >> 5];
        val = d_fp16(blk.d) * (float)blk.qs[d & 31];
    } else if (wtype == GGML_Q4_K) {
        const block_q4_K &blk = ((const block_q4_K *)row)[d >> 8];
        int loc = d & 255;
        int j = loc >> 6;
        int sub = (loc >> 5) & 1;
        int l = loc & 31;
        uint8_t sc, m;
        get_scale_min_k4(2 * j + sub, blk.scales, sc, m);
        uint8_t qv = blk.qs[j * 32 + l];
        int q = sub ? (qv >> 4) : (qv & 0x0F);
        val = d_fp16(blk.d) * (float)sc * (float)q - d_fp16(blk.dmin) * (float)m;
    } else if (wtype == GGML_Q5_K) {
        const block_q5_K &blk = ((const block_q5_K *)row)[d >> 8];
        int loc = d & 255;
        int j = loc >> 6;
        int sub = (loc >> 5) & 1;
        int l = loc & 31;
        uint8_t sc, m;
        get_scale_min_k4(2 * j + sub, blk.scales, sc, m);
        uint8_t qv = blk.qs[j * 32 + l];
        uint8_t u = (uint8_t)(1u << (2 * j + sub));
        int q = (sub ? (qv >> 4) : (qv & 0x0F)) + ((blk.qh[l] & u) ? 16 : 0);
        val = d_fp16(blk.d) * (float)sc * (float)q - d_fp16(blk.dmin) * (float)m;
    } else if (wtype == GGML_Q6_K) {
        const block_q6_K &blk = ((const block_q6_K *)row)[d >> 8];
        int loc = d & 255;
        int n = loc >> 7;
        int rem = loc & 127;
        int qidx = rem >> 5; /* 0,1,2,3 */
        int l = rem & 31;
        const uint8_t *ql = blk.ql + n * 64;
        const uint8_t *qh = blk.qh + n * 32;
        const int8_t  *sc = blk.scales + n * 8;
        int is = l / 16;
        int8_t qv = 0;
        if (qidx == 0)      qv = (int8_t)((ql[l]      & 0x0F) | (((qh[l] >> 0) & 3) << 4)) - 32;
        else if (qidx == 1) qv = (int8_t)((ql[l + 32] & 0x0F) | (((qh[l] >> 2) & 3) << 4)) - 32;
        else if (qidx == 2) qv = (int8_t)((ql[l]      >> 4)   | (((qh[l] >> 4) & 3) << 4)) - 32;
        else                qv = (int8_t)((ql[l + 32] >> 4)   | (((qh[l] >> 6) & 3) << 4)) - 32;
        val = d_fp16(blk.d) * (float)sc[is + qidx * 2] * (float)qv;
    }
    for (int s = 0; s < hc_mult; s++) {
        H_out[(size_t)s * n_embd + d] = val;
    }
}

/* RMSNorm over [n_rows, D], optional weight (nullptr = weightless) */
__global__ void k_rmsnorm(
    const float * __restrict__ x,
    const float * __restrict__ w,
    float * __restrict__ y,
    int D, float eps
) {
    const int row = blockIdx.x;
    const float *xr = x + (size_t)row * D;
    float *yr = y + (size_t)row * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum(ss);
    __shared__ float s_red[32];
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    float inv = s_red[0];
    if (w) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * inv * w[i];
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) yr[i] = xr[i] * inv;
    }
}

/* =========================== Hyper-Connections (mHC) Kernels =========================== */

/* Compute pre[4], post[4], comb[4*4] (Sinkhorn-Knopp) from mixes[24], scale[3], base[24].
 * Single-block (32 threads) kernel — zero sync overhead! */
__global__ void k_hc_sinkhorn(
    const float * __restrict__ mixes,
    const float * __restrict__ hc_scale,
    const float * __restrict__ hc_base,
    float * __restrict__ pre_out,
    float * __restrict__ post_out,
    float * __restrict__ comb_out,
    int hc_mult, int sinkhorn_iters, float hc_eps
) {
    if (threadIdx.x != 0) return;
    float s_pre  = hc_scale[0];
    float s_post = hc_scale[1];
    float s_comb = hc_scale[2];

    for (int i = 0; i < hc_mult; i++) {
        pre_out[i]  = d_sigmoid(mixes[i] * s_pre + hc_base[i]) + hc_eps;
        post_out[i] = 2.0f * d_sigmoid(mixes[hc_mult + i] * s_post + hc_base[hc_mult + i]);
    }

    /* comb[dst + src * hc_mult]: exact match to ggml_reshape_3d(comb, hc, hc, nt) */
    float C[16];
    for (int src = 0; src < hc_mult; src++) {
        float mx = -FLT_MAX;
        for (int dst = 0; dst < hc_mult; dst++) {
            int idx = src * hc_mult + dst;
            float v = mixes[2 * hc_mult + idx] * s_comb + hc_base[2 * hc_mult + idx];
            C[idx] = v;
            if (v > mx) mx = v;
        }
        float sum = 0.0f;
        for (int dst = 0; dst < hc_mult; dst++) {
            int idx = src * hc_mult + dst;
            C[idx] = expf(C[idx] - mx);
            sum += C[idx];
        }
        float inv = 1.0f / sum;
        for (int dst = 0; dst < hc_mult; dst++) {
            int idx = src * hc_mult + dst;
            C[idx] = C[idx] * inv + hc_eps;
        }
    }

    auto norm_cols = [&]() {
        for (int dst = 0; dst < hc_mult; dst++) {
            float col_sum = hc_eps;
            for (int src = 0; src < hc_mult; src++) col_sum += C[src * hc_mult + dst];
            float inv = 1.0f / col_sum;
            for (int src = 0; src < hc_mult; src++) C[src * hc_mult + dst] *= inv;
        }
    };
    auto norm_rows = [&]() {
        for (int src = 0; src < hc_mult; src++) {
            float row_sum = hc_eps;
            for (int dst = 0; dst < hc_mult; dst++) row_sum += C[src * hc_mult + dst];
            float inv = 1.0f / row_sum;
            for (int dst = 0; dst < hc_mult; dst++) C[src * hc_mult + dst] *= inv;
        }
    };

    norm_cols();
    for (int it = 1; it < sinkhorn_iters; it++) {
        norm_rows();
        norm_cols();
    }
    for (int i = 0; i < hc_mult * hc_mult; i++) comb_out[i] = C[i];
}

__global__ void k_hc_pre_apply(
    const float * __restrict__ H,
    const float * __restrict__ pre,
    float * __restrict__ cur_out,
    int n_embd, int hc_mult
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float acc = 0.0f;
    for (int s = 0; s < hc_mult; s++) {
        acc += pre[s] * H[(size_t)s * n_embd + d];
    }
    cur_out[d] = acc;
}

__global__ void k_hc_post_apply(
    const float * __restrict__ x,
    const float * __restrict__ H_in,
    const float * __restrict__ post,
    const float * __restrict__ comb,
    float * __restrict__ H_out,
    int n_embd, int hc_mult
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    float xv = x[d];
    float h_local[DSV4_MAX_HC];
    for (int s = 0; s < hc_mult; s++) h_local[s] = H_in[(size_t)s * n_embd + d];
    for (int dst = 0; dst < hc_mult; dst++) {
        float acc = post[dst] * xv;
        for (int src = 0; src < hc_mult; src++) {
            acc += comb[src * hc_mult + dst] * h_local[src];
        }
        H_out[(size_t)dst * n_embd + d] = acc;
    }
}

__global__ void k_hc_mean_reduce(
    const float * __restrict__ H,
    float * __restrict__ out,
    int n_embd, int hc_mult
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_embd) {
        float acc = 0.0f;
        for (int s = 0; s < hc_mult; s++) acc += H[(size_t)s * n_embd + i];
        out[i] = acc / (float)hc_mult;
    }
}

__global__ void k_hc_head_pre(
    const float * __restrict__ mixes,
    const float * __restrict__ hc_scale,
    const float * __restrict__ hc_base,
    float * __restrict__ pre_out,
    int hc_mult, float hc_eps
) {
    const int i = threadIdx.x;
    if (i < hc_mult) {
        pre_out[i] = d_sigmoid(mixes[i] * hc_scale[0] + hc_base[i]) + hc_eps;
    }
}

/* =========================== YaRN RoPE & Inverse RoPE (NORM, Offset) =========================== */

static __device__ __forceinline__ float d_rope_yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return (float)n_dims * logf((float)n_ctx_orig / (n_rot * 2.0f * 3.14159265358979323846f)) / (2.0f * logf(base));
}

static __device__ __forceinline__ void d_rope_yarn_cos_sin(
    int pos, int i0, int n_rot,
    float freq_base, float freq_scale, float ext_factor,
    int n_ctx_orig, float beta_fast, float beta_slow,
    bool forward,
    float &cos_t, float &sin_t
) {
    float theta_extrap = (float)pos * powf(freq_base, -(float)i0 / (float)n_rot);
    float theta_interp = freq_scale * theta_extrap;
    float theta = theta_interp;
    if (ext_factor != 0.0f) {
        float low  = fmaxf(floorf(d_rope_yarn_corr_dim(n_rot, n_ctx_orig, beta_fast, freq_base)), 0.0f);
        float high = fminf(ceilf(d_rope_yarn_corr_dim(n_rot, n_ctx_orig, beta_slow, freq_base)), (float)(n_rot - 1));
        float denom = fmaxf(0.001f, high - low);
        float y = ((float)(i0 >> 1) - low) / denom;
        float ramp = 1.0f - fminf(1.0f, fmaxf(0.0f, y));
        float ramp_mix = ramp * ext_factor;
        theta = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
    }
    /* Note: dsv4_rope_attn_factor cancels YaRN's (1 + 0.1*log(1/freq_scale)) to mscale = 1.0f */
    cos_t = cosf(theta);
    sin_t = forward ? sinf(theta) : -sinf(theta);
}

/* In-place NORM RoPE on [n_heads, head_dim] starting at dim offset = head_dim - n_rot */
template <bool FORWARD>
__global__ void k_rope_norm_offset(
    float * __restrict__ x,
    const int32_t * __restrict__ d_pos,
    int n_heads, int head_dim, int n_rot,
    float freq_base, float freq_scale, float ext_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    const int h = blockIdx.x;
    const int pair = threadIdx.x;
    if (h >= n_heads || pair >= (n_rot >> 1)) return;
    const int pos = *d_pos;
    const int i0 = pair * 2;
    const int off = head_dim - n_rot + i0;
    float c, s;
    d_rope_yarn_cos_sin(pos, i0, n_rot, freq_base, freq_scale, ext_factor, n_ctx_orig, beta_fast, beta_slow, FORWARD, c, s);
    float *xh = x + (size_t)h * head_dim + off;
    float x0 = xh[0], x1 = xh[1];
    xh[0] = x0 * c - x1 * s;
    xh[1] = x0 * s + x1 * c;
}

/* =========================== KV Cache Write & CSA/HCA Compressors =========================== */

/* Store current kv [head_dim] into raw_k (full or SWA ring) */
__global__ void k_store_raw_kv(
    const float * __restrict__ kv,
    __half * __restrict__ raw_k_slot_layer,
    const int32_t * __restrict__ d_pos,
    int head_dim, int ring_cap /* 0 = linear [0..max_ctx), >0 = ring mod ring_cap */
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= head_dim) return;
    const int pos = *d_pos;
    const int idx = (ring_cap > 0) ? (pos % ring_cap) : pos;
    raw_k_slot_layer[(size_t)idx * head_dim + d] = __float2half(kv[d]);
}

/* Store compressor token (kv_state, score_state + ape[pos % ratio]) into state ring */
__global__ void k_store_comp_state(
    const float * __restrict__ kv_cur,
    const float * __restrict__ sc_cur,
    const float * __restrict__ ape, /* [ratio, state_dim] */
    float * __restrict__ state_kv,  /* [ring_len, state_dim] */
    float * __restrict__ state_sc,  /* [ring_len, state_dim] */
    const int32_t * __restrict__ d_pos,
    int state_dim, int ratio, int ring_len
) {
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= state_dim) return;
    const int pos = *d_pos;
    const int r_idx = pos % ring_len;
    const int a_idx = pos % ratio;
    state_kv[(size_t)r_idx * state_dim + d] = kv_cur[d];
    state_sc[(size_t)r_idx * state_dim + d] = sc_cur[d] + ape[(size_t)a_idx * state_dim + d];
}

/* Finalize overlap compressed block (CSA ratio=4 or LID ratio=4) when (pos + 1) % 4 == 0!
 * Single-block kernel (D threads, D=512 for CSA or D=128 for LID):
 *   1. Softmax over 8 tokens (4 prev from [0..D), 4 cur from [D..2D)) per dim d
 *   2. RMSNorm with comp_norm[D]
 *   3. YaRN RoPE at comp_pos = (pos/4)*4 on [D-64..D)
 *   4. Store FP16 into comp_k[pos/4]
 * 100% CUDA Graph safe: returns immediately if (pos + 1) % 4 != 0! */
__global__ void k_finalize_overlap_comp(
    const float * __restrict__ state_kv,  /* [8, 2*D] */
    const float * __restrict__ state_sc,  /* [8, 2*D] */
    const float * __restrict__ comp_norm, /* [D] */
    __half * __restrict__ comp_k_out,     /* [max_blocks, D] */
    const int32_t * __restrict__ d_pos,
    int D, int n_rot,
    float freq_base, float freq_scale, float ext_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float eps
) {
    const int pos = *d_pos;
    if (((pos + 1) & 3) != 0) return;
    const int d = threadIdx.x;
    const int block_idx = pos >> 2;
    const int src_start = pos - 3; /* b * 4 */
    const int prev_start = src_start - 4;
    const int stride = 2 * D;

    __shared__ float s_val[512];
    __shared__ float s_red[16];

    float val = 0.0f;
    if (d < D) {
        float sc[8], kv[8];
        float mx = -FLT_MAX;
        for (int j = 0; j < 4; j++) {
            int p = prev_start + j;
            if (p < 0) {
                sc[j] = -1e30f;
                kv[j] = 0.0f;
            } else {
                int r = p & 7;
                sc[j] = state_sc[(size_t)r * stride + d];
                kv[j] = state_kv[(size_t)r * stride + d];
            }
            if (sc[j] > mx) mx = sc[j];
        }
        for (int j = 0; j < 4; j++) {
            int p = src_start + j;
            int r = p & 7;
            sc[4 + j] = state_sc[(size_t)r * stride + D + d];
            kv[4 + j] = state_kv[(size_t)r * stride + D + d];
            if (sc[4 + j] > mx) mx = sc[4 + j];
        }
        float z = 0.0f, acc = 0.0f;
        for (int j = 0; j < 8; j++) {
            float w = (sc[j] < -1e20f) ? 0.0f : expf(sc[j] - mx);
            z += w;
            acc += w * kv[j];
        }
        val = acc / z;
        s_val[d] = val;
    }
    __syncthreads();

    /* RMSNorm across D */
    float ss = (d < D) ? (val * val) : 0.0f;
    ss = warp_sum(ss);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    if (d < D) {
        s_val[d] = s_val[d] * s_red[0] * comp_norm[d];
    }
    __syncthreads();

    /* YaRN RoPE on [D - n_rot .. D) at comp_pos = src_start */
    const int rope_off = D - n_rot;
    if (d < (n_rot >> 1)) {
        int i0 = d * 2;
        float c, s;
        d_rope_yarn_cos_sin(src_start, i0, n_rot, freq_base, freq_scale, ext_factor, n_ctx_orig, beta_fast, beta_slow, true, c, s);
        float x0 = s_val[rope_off + i0];
        float x1 = s_val[rope_off + i0 + 1];
        s_val[rope_off + i0]     = x0 * c - x1 * s;
        s_val[rope_off + i0 + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    if (d < D) {
        comp_k_out[(size_t)block_idx * D + d] = __float2half(s_val[d]);
    }
}

/* Finalize HCA compressed block (ratio=128, non-overlap) when (pos + 1) % 128 == 0! */
__global__ void k_finalize_hca_comp(
    const float * __restrict__ state_kv,  /* [128, 512] */
    const float * __restrict__ state_sc,  /* [128, 512] */
    const float * __restrict__ comp_norm, /* [512] */
    __half * __restrict__ hca_k_out,      /* [max_blocks, 512] */
    const int32_t * __restrict__ d_pos,
    int D, int n_rot,
    float freq_base, float freq_scale, float ext_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float eps
) {
    const int pos = *d_pos;
    if (((pos + 1) & 127) != 0) return;
    const int d = threadIdx.x;
    const int block_idx = pos >> 7;
    const int src_start = pos - 127;

    __shared__ float s_val[512];
    __shared__ float s_red[16];

    float val = 0.0f;
    if (d < D) {
        float mx = -FLT_MAX;
        for (int j = 0; j < 128; j++) {
            float sc = state_sc[(size_t)j * D + d];
            if (sc > mx) mx = sc;
        }
        float z = 0.0f, acc = 0.0f;
        for (int j = 0; j < 128; j++) {
            float w = expf(state_sc[(size_t)j * D + d] - mx);
            z += w;
            acc += w * state_kv[(size_t)j * D + d];
        }
        val = acc / z;
        s_val[d] = val;
    }
    __syncthreads();

    float ss = (d < D) ? (val * val) : 0.0f;
    ss = warp_sum(ss);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    if (d < D) s_val[d] = s_val[d] * s_red[0] * comp_norm[d];
    __syncthreads();

    const int rope_off = D - n_rot;
    if (d < (n_rot >> 1)) {
        int i0 = d * 2;
        float c, s;
        d_rope_yarn_cos_sin(src_start, i0, n_rot, freq_base, freq_scale, ext_factor, n_ctx_orig, beta_fast, beta_slow, true, c, s);
        float x0 = s_val[rope_off + i0];
        float x1 = s_val[rope_off + i0 + 1];
        s_val[rope_off + i0]     = x0 * c - x1 * s;
        s_val[rope_off + i0 + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    if (d < D) hca_k_out[(size_t)block_idx * D + d] = __float2half(s_val[d]);
}

/* =========================== DeepSeek-V4.1 Shared Compressor & Candidate Kernels =========================== */

/* Non-overlapping ratio>1 V4.1 Compressor (e.g. ratio=2 on L2/L8/L14):
 * Stores (comp_kv, comp_sc) into state ring [ratio, D] (no APE).
 * When (pos + 1) % ratio == 0, softmax-pools over [0..ratio-1], applies RMSNorm with comp_norm,
 * and writes PRE-RoPE latent[D] to latent_out so Indexer can derive index_k before RoPE.
 * 100% CUDA Graph safe. */
__global__ void k_v41_comp_store_and_pool(
    const float * __restrict__ comp_kv,   /* [D] */
    const float * __restrict__ comp_sc,   /* [D] */
    float * __restrict__ st_kv,           /* [ratio, D] */
    float * __restrict__ st_sc,           /* [ratio, D] */
    const float * __restrict__ comp_norm, /* [D] */
    float * __restrict__ latent_out,      /* [D] (pre-RoPE) */
    const int32_t * __restrict__ d_pos,
    int D, int ratio, float eps
) {
    const int pos = *d_pos;
    const int d = threadIdx.x;
    const int rslot = pos % ratio;
    if (d < D) {
        st_kv[(size_t)rslot * D + d] = comp_kv[d];
        st_sc[(size_t)rslot * D + d] = comp_sc[d];
    }
    if (((pos + 1) % ratio) != 0) return;

    __shared__ float s_val[512];
    __shared__ float s_red[16];

    float val = 0.0f;
    if (d < D) {
        float mx = -FLT_MAX;
        for (int j = 0; j < ratio; j++) {
            float sc = st_sc[(size_t)j * D + d];
            if (sc > mx) mx = sc;
        }
        float z = 0.0f, acc = 0.0f;
        for (int j = 0; j < ratio; j++) {
            float w = expf(st_sc[(size_t)j * D + d] - mx);
            z += w;
            acc += w * st_kv[(size_t)j * D + d];
        }
        val = acc / z;
        s_val[d] = val;
    }
    __syncthreads();

    float ss = (d < D) ? (val * val) : 0.0f;
    ss = warp_sum(ss);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    if (d < D) {
        latent_out[d] = s_val[d] * s_red[0] * comp_norm[d];
    }
}

/* Gated RMSNorm + YaRN RoPE(comp_pos = pos + 1 - ratio) + FP16 store to out_k[pos / ratio].
 * Used for V4.1 Indexer key (D=128) on kv_source layers. 100% CUDA Graph safe. */
__global__ void k_v41_norm_rope_store(
    const float * __restrict__ in_vec,   /* [D] */
    const float * __restrict__ norm_w,   /* [D] */
    __half * __restrict__ out_k,         /* [max_comp, D] */
    const int32_t * __restrict__ d_pos,
    int D, int n_rot, int ratio,
    float freq_base, float freq_scale, float ext_factor,
    int n_ctx_orig, float beta_fast, float beta_slow, float eps
) {
    const int pos = *d_pos;
    if (((pos + 1) % ratio) != 0) return;
    const int d = threadIdx.x;
    const int comp_pos = pos + 1 - ratio;
    const int block_idx = pos / ratio;

    __shared__ float s_val[512];
    __shared__ float s_red[16];

    float val = (d < D) ? in_vec[d] : 0.0f;
    float ss = warp_sum(val * val);
    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) s_red[wid] = ss;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < (blockDim.x >> 5)) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) s_red[0] = rsqrtf(t / (float)D + eps);
    }
    __syncthreads();
    if (d < D) {
        s_val[d] = val * s_red[0] * norm_w[d];
    }
    __syncthreads();

    const int rope_off = D - n_rot;
    if (d < (n_rot >> 1)) {
        int i0 = d * 2;
        float c, s;
        d_rope_yarn_cos_sin(comp_pos, i0, n_rot, freq_base, freq_scale, ext_factor, n_ctx_orig, beta_fast, beta_slow, true, c, s);
        float x0 = s_val[rope_off + i0];
        float x1 = s_val[rope_off + i0 + 1];
        s_val[rope_off + i0]     = x0 * c - x1 * s;
        s_val[rope_off + i0 + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    if (d < D) {
        out_k[(size_t)block_idx * D + d] = __float2half(s_val[d]);
    }
}

/* Gated YaRN RoPE(comp_pos = pos + 1 - ratio) + FP16 store to out_k[pos / ratio].
 * Used for V4.1 Compressed KV (D=512, already RMSNorm'd) on kv_source layers. 100% CUDA Graph safe. */
__global__ void k_v41_rope_store(
    const float * __restrict__ in_vec,   /* [D] */
    __half * __restrict__ out_k,         /* [max_comp, D] */
    const int32_t * __restrict__ d_pos,
    int D, int n_rot, int ratio,
    float freq_base, float freq_scale, float ext_factor,
    int n_ctx_orig, float beta_fast, float beta_slow
) {
    const int pos = *d_pos;
    if (((pos + 1) % ratio) != 0) return;
    const int d = threadIdx.x;
    const int comp_pos = pos + 1 - ratio;
    const int block_idx = pos / ratio;

    __shared__ float s_val[512];
    if (d < D) s_val[d] = in_vec[d];
    __syncthreads();

    const int rope_off = D - n_rot;
    if (d < (n_rot >> 1)) {
        int i0 = d * 2;
        float c, s;
        d_rope_yarn_cos_sin(comp_pos, i0, n_rot, freq_base, freq_scale, ext_factor, n_ctx_orig, beta_fast, beta_slow, true, c, s);
        float x0 = s_val[rope_off + i0];
        float x1 = s_val[rope_off + i0 + 1];
        s_val[rope_off + i0]     = x0 * c - x1 * s;
        s_val[rope_off + i0 + 1] = x0 * s + x1 * c;
    }
    __syncthreads();

    if (d < D) {
        out_k[(size_t)block_idx * D + d] = __float2half(s_val[d]);
    }
}

/* Two-level candidate block selection (DeepSeek-V4.1 select_candidate_blocks):
 * Keeps top `topk_blocks` blocks of `block_size` compressed positions (always pinning the newest block).
 * Writes per-position uint8 mask cand_mask[0..n_vis-1]. 100% CUDA Graph safe. */
__global__ void k_v41_select_candidates(
    const float * __restrict__ scores, /* [n_vis] */
    float * __restrict__ blk_scores,   /* [max_cand_blocks] */
    uint8_t * __restrict__ cand_mask,  /* [max_comp] */
    const int32_t * __restrict__ d_pos,
    int ratio, int topk_blocks, int block_size
) {
    const int n_vis = (*d_pos + 1) / ratio;
    if (n_vis <= 0) return;
    const int tid = threadIdx.x;
    const int num_blocks = (n_vis + block_size - 1) / block_size;
    if (num_blocks <= topk_blocks) {
        for (int i = tid; i < n_vis; i += blockDim.x) cand_mask[i] = 1u;
        return;
    }

    /* 1. Compute per-block max score and clear cand_mask */
    for (int i = tid; i < n_vis; i += blockDim.x) cand_mask[i] = 0u;
    const int last_blk = (n_vis - 1) / block_size;
    for (int blk = tid; blk < num_blocks; blk += blockDim.x) {
        if (blk == last_blk) {
            blk_scores[blk] = FLT_MAX;
        } else {
            int start = blk * block_size;
            int end = min(start + block_size, n_vis);
            float mx = -FLT_MAX;
            for (int j = start; j < end; j++) {
                float v = scores[j];
                if (v > mx) mx = v;
            }
            blk_scores[blk] = mx;
        }
    }
    __syncthreads();

    /* 2. Select topk_blocks highest-scoring blocks */
    __shared__ float s_bval[8];
    __shared__ int32_t s_bidx[8];
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    for (int k = 0; k < topk_blocks; k++) {
        float best_v = -FLT_MAX;
        int32_t best_i = -1;
        for (int blk = tid; blk < num_blocks; blk += blockDim.x) {
            float v = blk_scores[blk];
            if (v > best_v || (v == best_v && (best_i < 0 || blk < best_i))) {
                best_v = v;
                best_i = blk;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov; best_i = oi;
            }
        }
        if (lane == 0) { s_bval[wid] = best_v; s_bidx[wid] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float bv = -FLT_MAX; int32_t bi = -1;
            for (int w = 0; w < n_warps; w++) {
                if (s_bval[w] > bv || (s_bval[w] == bv && s_bidx[w] >= 0 && (bi < 0 || s_bidx[w] < bi))) {
                    bv = s_bval[w]; bi = s_bidx[w];
                }
            }
            if (bi >= 0 && bv > -1e30f) {
                blk_scores[bi] = -FLT_MAX;
                int start = bi * block_size;
                int end = min(start + block_size, n_vis);
                for (int j = start; j < end; j++) cand_mask[j] = 1u;
            }
        }
        __syncthreads();
    }
}

/* =========================== Lightning Indexer (LID) + Top-K =========================== */

/* Score all visible compressed positions b in [0 .. (pos+1)/ratio - 1]:
 * score[b] = sum_{h=0..n_head-1} iw[h] * max(0, dot(iq[h], lid_k[b]))
 * If cand_mask != nullptr and cand_mask[b] == 0, score[b] = -FLT_MAX. */
__global__ void k_lid_score(
    const float * __restrict__ iq,         /* [n_head, 128] */
    const float * __restrict__ iw,         /* [n_head] (scaled by 1/sqrt(n_head*head_dim)) */
    const __half * __restrict__ lid_k,     /* [max_blocks, 128] */
    const uint8_t * __restrict__ cand_mask,/* [max_blocks] or nullptr */
    float * __restrict__ scores_out,       /* [max_blocks] */
    const int32_t * __restrict__ d_pos,
    int n_head, int head_dim, int ratio
) {
    const int n_vis = (*d_pos + 1) / ratio;
    const int b = blockIdx.x;
    if (b >= n_vis) return;
    if (cand_mask && cand_mask[b] == 0u) {
        if (threadIdx.x == 0) scores_out[b] = -FLT_MAX;
        return;
    }

    const __half *kb = lid_k + (size_t)b * head_dim;
    __shared__ float s_k[128];
    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        s_k[d] = __half2float(kb[d]);
    }
    __syncthreads();

    const int wid = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_warps = blockDim.x >> 5;
    float acc = 0.0f;
    for (int h = wid; h < n_head; h += n_warps) {
        const float *qh = iq + (size_t)h * head_dim;
        float dot = 0.0f;
        for (int d = lane; d < head_dim; d += 32) {
            dot += qh[d] * s_k[d];
        }
        dot = warp_sum(dot);
        if (lane == 0 && dot > 0.0f) {
            acc += dot * iw[h];
        }
    }
    __shared__ float s_red[32];
    if (lane == 0) s_red[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < n_warps) ? s_red[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) scores_out[b] = t;
    }
}

/* Select top-K compressed block indices from scores[0..n_vis-1].
 * Fast path: if n_vis <= top_k, emit i (or -1 if masked out).
 * General path: in-place argmax marking chosen scores[bi] = -FLT_MAX (O(top_k * n_vis / 256)). */
__global__ void k_lid_topk(
    float * __restrict__ scores,
    int32_t * __restrict__ topk_out,
    const int32_t * __restrict__ d_pos,
    int ratio, int top_k
) {
    const int n_vis = (*d_pos + 1) / ratio;
    if (n_vis <= 0) return;
    if (n_vis <= top_k) {
        for (int i = threadIdx.x; i < n_vis; i += blockDim.x) {
            topk_out[i] = (scores[i] <= -1e30f) ? -1 : i;
        }
        return;
    }
    __shared__ float s_bval[8];
    __shared__ int32_t s_bidx[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int n_warps = blockDim.x >> 5;

    for (int k = 0; k < top_k; k++) {
        float best_v = -FLT_MAX;
        int32_t best_i = -1;
        for (int i = tid; i < n_vis; i += blockDim.x) {
            float v = scores[i];
            if (v > best_v || (v == best_v && (best_i < 0 || i < best_i))) {
                best_v = v;
                best_i = i;
            }
        }
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi >= 0 && (best_i < 0 || oi < best_i))) {
                best_v = ov; best_i = oi;
            }
        }
        if (lane == 0) { s_bval[wid] = best_v; s_bidx[wid] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float bv = -FLT_MAX; int32_t bi = -1;
            for (int w = 0; w < n_warps; w++) {
                if (s_bval[w] > bv || (s_bval[w] == bv && s_bidx[w] >= 0 && (bi < 0 || s_bidx[w] < bi))) {
                    bv = s_bval[w]; bi = s_bidx[w];
                }
            }
            if (bi >= 0 && bv > -1e30f) {
                scores[bi] = -FLT_MAX;
                topk_out[k] = bi;
            } else {
                topk_out[k] = -1;
            }
        }
        __syncthreads();
    }
}

/* =========================== Flash MQA Attention (Shared K=V + Sinks) =========================== */

/* 1 block per query head h = 0..63, blockDim.x = 256 (8 warps).
 * Each thread owns 2 dims of head_dim=512: d0 = tid, d1 = tid + 256.
 * Online softmax over:
 *   - raw window [raw_start .. pos] (ring mod n_swa when raw_is_swa!=0, else full [0..pos])
 *   - compressed blocks (top-k via topk_ids for V4.1 ratio=1/2 & V4 CSA ratio=4, or all blocks for V4 HCA)
 *   - attn_sinks[h] (virtual zero-value logit) */
__global__ void k_dsv4_attn_decode(
    const float * __restrict__ Q,          /* [n_head, 512] */
    const __half * __restrict__ raw_k,     /* [cap, 512] */
    const __half * __restrict__ comp_k,    /* [max_comp, 512] or nullptr */
    const int32_t * __restrict__ topk_ids, /* [top_k] for indexed sparse, or nullptr for HCA */
    const float * __restrict__ sinks,      /* [n_head] */
    float * __restrict__ out,              /* [n_head, 512] */
    const int32_t * __restrict__ d_pos,
    int head_dim, int n_swa, int raw_is_swa, int ratio, int lid_top_k, float kq_scale
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int pos = *d_pos;

    const float *qh = Q + (size_t)h * head_dim;
    float q0 = qh[tid];
    float q1 = qh[tid + 256];

    float m_val = sinks[h];
    float l_val = 1.0f; /* exp(sink - sink) = 1.0 for the virtual zero-value sink token */
    float o0 = 0.0f;
    float o1 = 0.0f;

    __shared__ float s_dot[8];

    auto attend_vec = [&](const __half *kv_ptr) {
        float k0 = __half2float(kv_ptr[tid]);
        float k1 = __half2float(kv_ptr[tid + 256]);
        float p = warp_sum(q0 * k0 + q1 * k1);
        if (lane == 0) s_dot[wid] = p;
        __syncthreads();
        float score = 0.0f;
        if (wid == 0) {
            float t = (lane < 8) ? s_dot[lane] : 0.0f;
            t = warp_sum(t);
            if (lane == 0) s_dot[0] = t * kq_scale;
        }
        __syncthreads();
        score = s_dot[0];
        float m_new = fmaxf(m_val, score);
        float alpha = expf(m_val - m_new);
        float beta  = expf(score - m_new);
        o0 = o0 * alpha + beta * k0;
        o1 = o1 * alpha + beta * k1;
        l_val = l_val * alpha + beta;
        m_val = m_new;
    };

    /* 1. Raw window */
    const int raw_start = raw_is_swa ? max(0, pos - n_swa + 1) : 0;
    for (int j = raw_start; j <= pos; j++) {
        const int idx = raw_is_swa ? (j % n_swa) : j;
        attend_vec(raw_k + (size_t)idx * head_dim);
    }

    /* 2. Compressed KV blocks */
    if (comp_k && ratio > 0) {
        const int n_vis = (pos + 1) / ratio;
        if (topk_ids) {
            const int n_use = min(n_vis, lid_top_k);
            for (int m = 0; m < n_use; m++) {
                int b = topk_ids[m];
                if (b >= 0) attend_vec(comp_k + (size_t)b * head_dim);
            }
        } else {
            for (int b = 0; b < n_vis; b++) {
                attend_vec(comp_k + (size_t)b * head_dim);
            }
        }
    }

    float inv_l = 1.0f / l_val;
    float *oh = out + (size_t)h * head_dim;
    oh[tid]       = o0 * inv_l;
    oh[tid + 256] = o1 * inv_l;
}

/* =========================== MoE Router & Expert Kernels =========================== */

/* Compute probs[e] = sqrt(softplus(logits[e])), select top-k experts (or hash tid2eid for il < hash_layers),
 * normalize weights and scale by expert_weights_scale. Single-block (256 threads). */
static __device__ __forceinline__ bool lb2_expert_present(const uint8_t *blob, int e) {
    if (blob == nullptr) return true;
    const lb2_v3_dir *dir = (const lb2_v3_dir *)blob;
    if (dir->magic != LB2_MAGIC || dir->version != LB2_VER_V3) return true;
    if ((dir->flags & LB2_FLAG_HYBRID_SPARSE) && dir->off_dense_slots != 0) {
        const int32_t *dslots = (const int32_t *)(blob + dir->off_dense_slots);
        if (dslots[e] >= 0) return true;
    }
    const uint64_t *offs = (const uint64_t *)(blob + dir->off_offsets);
    return offs[e] != 0xFFFFFFFFFFFFFFFFull;
}

__global__ void k_dsv4_moe_route(
    const float * __restrict__ router_logits, /* [n_experts] */
    const float * __restrict__ exp_probs_b,   /* [n_experts] or nullptr */
    const int32_t * __restrict__ tid2eid,     /* [n_vocab, top_k] or nullptr */
    const int32_t * __restrict__ d_tok_id,
    int32_t * __restrict__ out_eids,          /* [top_k] */
    float * __restrict__ out_weights,         /* [top_k] */
    const uint8_t * __restrict__ lb2_g,       /* optional LB2 v3 gate blob */
    const uint8_t * __restrict__ lb2_u,       /* optional LB2 v3 up blob */
    const uint8_t * __restrict__ lb2_d,       /* optional LB2 v3 down blob */
    int n_experts, int top_k,
    int norm_w, float w_scale, int is_v41
) {
    __shared__ float s_probs[512];
    __shared__ float s_sel[512];
    const int tid = threadIdx.x;

    for (int e = tid; e < n_experts && e < 512; e += blockDim.x) {
        bool ok = lb2_expert_present(lb2_g, e)
               && lb2_expert_present(lb2_u, e)
               && lb2_expert_present(lb2_d, e);
        float p = ok ? sqrtf(d_softplus(router_logits[e])) : 0.0f;
        s_probs[e] = p;
        s_sel[e] = ok ? (exp_probs_b ? (p + exp_probs_b[e]) : p) : -FLT_MAX;
    }
    __syncthreads();

    if (tid == 0) {
        int32_t eids[DSV4_MAX_TOPK];
        if (tid2eid != nullptr) {
            const int tok = *d_tok_id;
            const int32_t *row = tid2eid + (size_t)tok * top_k;
            for (int k = 0; k < top_k; k++) eids[k] = row[k];
        } else {
            for (int k = 0; k < top_k; k++) {
                float bv = -FLT_MAX;
                int32_t bi = 0;
                for (int e = 0; e < n_experts; e++) {
                    float v = s_sel[e];
                    if (v > bv) { bv = v; bi = e; }
                }
                eids[k] = bi;
                s_sel[bi] = -FLT_MAX;
            }
        }
        float wsum = 0.0f;
        float ws[DSV4_MAX_TOPK];
        for (int k = 0; k < top_k; k++) {
            ws[k] = s_probs[eids[k]];
            wsum += ws[k];
        }
        if (norm_w) {
            float denom = is_v41 ? (wsum + 1e-20f) : fmaxf(wsum, 6.103515625e-5f);
            float inv = 1.0f / denom;
            for (int k = 0; k < top_k; k++) ws[k] *= inv;
        }
        for (int k = 0; k < top_k; k++) {
            out_eids[k] = eids[k];
            out_weights[k] = ws[k] * w_scale;
        }
    }
}

/* Fused PTQ1_0 Gate + Up + SwiGLU_clamp for selected top_k experts.
 * grid = (ceil(n_ff / PTQ1_WARPS), top_k), block = PTQ1_THREADS (256). */
__global__ void k_moe_gate_up_ptq1(
    const uint32_t * __restrict__ w_gate,
    const uint32_t * __restrict__ w_up,
    const float * __restrict__ ad,
    const uint4 * __restrict__ aq,
    const int32_t * __restrict__ eids,
    float * __restrict__ act_out, /* [top_k, n_ff] */
    int K, int n_ff, float clamp_limit
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * PTQ1_WARPS + wid;
    const int k    = blockIdx.y;
    if (row >= n_ff) return;

    const int e = eids[k];
    const uint32_t n_ptq1 = (uint32_t)(K >> 7);
    const size_t row_u32 = (size_t)n_ptq1 * 7u;
    const size_t exp_u32 = (size_t)n_ff * row_u32;

    const uint32_t *wg = w_gate + (size_t)e * exp_u32 + (size_t)row * row_u32;
    const uint32_t *wu = w_up   + (size_t)e * exp_u32 + (size_t)row * row_u32;

    float g = dot_ptq1_row_dp4a(wg, ad, aq, n_ptq1, lane);
    float u = dot_ptq1_row_dp4a(wu, ad, aq, n_ptq1, lane);
    if (lane == 0) {
        act_out[(size_t)k * n_ff + row] = d_swiglu_clamp(g, u, clamp_limit);
    }
}

/* Fused PTQ1_0 Down + Weighted Sum across top_k experts.
 * grid = ceil(n_embd / PTQ1_WARPS), block = PTQ1_THREADS (256). */
__global__ void k_moe_down_ptq1(
    const uint32_t * __restrict__ w_down,
    const float * __restrict__ ad_exp,  /* [top_k, n_ff/32] */
    const uint4 * __restrict__ aq_exp,  /* [top_k, n_ff/16] */
    const int32_t * __restrict__ eids,
    const float * __restrict__ weights,
    float * __restrict__ out,           /* [n_embd] */
    int n_ff, int n_embd, int top_k
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * PTQ1_WARPS + wid;
    if (row >= n_embd) return;

    const uint32_t n_ptq1 = (uint32_t)(n_ff >> 7);
    const size_t row_u32 = (size_t)n_ptq1 * 7u;
    const size_t exp_u32 = (size_t)n_embd * row_u32;

    float acc = 0.0f;
    for (int k = 0; k < top_k; k++) {
        int e = eids[k];
        const uint32_t *wd = w_down + (size_t)e * exp_u32 + (size_t)row * row_u32;
        const float *ad = ad_exp + (size_t)k * (n_ff >> 5);
        const uint4 *aq = aq_exp + (size_t)k * (n_ff >> 4);
        float v = dot_ptq1_row_dp4a(wd, ad, aq, n_ptq1, lane);
        if (lane == 0) acc += weights[k] * v;
    }
    if (lane == 0) out[row] = acc;
}

/* Generic (Q4_K / Q5_K / Q6_K / Q8_0 / BF16 / F32) MoE Gate + Up + SwiGLU_clamp */
__global__ void k_moe_gate_up_any(
    const void * __restrict__ w_gate, int t_gate,
    const void * __restrict__ w_up,   int t_up,
    const float * __restrict__ x,
    const int32_t * __restrict__ eids,
    float * __restrict__ act_out,
    int K, int n_ff, float clamp_limit
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLK + wid;
    const int k    = blockIdx.y;
    if (row >= n_ff) return;

    const int e = eids[k];
    const size_t rbg = ggml_row_bytes_d(t_gate, K);
    const size_t rbu = ggml_row_bytes_d(t_up, K);
    const uint8_t *wg = (const uint8_t *)w_gate + ((size_t)e * n_ff + row) * rbg;
    const uint8_t *wu = (const uint8_t *)w_up   + ((size_t)e * n_ff + row) * rbu;
    float g = dot_any_row(wg, t_gate, x, K, lane);
    float u = dot_any_row(wu, t_up,   x, K, lane);
    if (lane == 0) act_out[(size_t)k * n_ff + row] = d_swiglu_clamp(g, u, clamp_limit);
}

/* Generic MoE Down + Weighted Sum */
__global__ void k_moe_down_any(
    const void * __restrict__ w_down, int t_down,
    const float * __restrict__ act_in, /* [top_k, n_ff] */
    const int32_t * __restrict__ eids,
    const float * __restrict__ weights,
    float * __restrict__ out,
    int n_ff, int n_embd, int top_k
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLK + wid;
    if (row >= n_embd) return;

    const size_t rbd = ggml_row_bytes_d(t_down, n_ff);
    float acc = 0.0f;
    for (int k = 0; k < top_k; k++) {
        int e = eids[k];
        const uint8_t *wd = (const uint8_t *)w_down + ((size_t)e * n_embd + row) * rbd;
        float v = dot_any_row(wd, t_down, act_in + (size_t)k * n_ff, n_ff, lane);
        if (lane == 0) acc += weights[k] * v;
    }
    if (lane == 0) out[row] = acc;
}

/* =========================== LB2 v3 Hybrid-Sparse MoE Kernels =========================== */

/* Phase 1: z[k, j] = dot(V^T[e][j], x) * l[e][j] for cold LB2 experts (skips hot PTQ1_0 experts) */
__global__ void k_lb2_v3_vt(
    const uint8_t * __restrict__ blob,
    const float * __restrict__ x,       /* [n_x_rows, n_in] (n_x_rows=1 for gate/up, top_k for down) */
    const int32_t * __restrict__ eids,
    float * __restrict__ z_out,         /* [top_k, r_max] */
    int x_per_k, int n_in, int r_max
) {
    const lb2_v3_dir *dir = (const lb2_v3_dir *)blob;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j    = blockIdx.x * LB2_WARPS + wid;
    const int k    = blockIdx.y;
    const int e    = eids[k];

    if (dir->flags & LB2_FLAG_HYBRID_SPARSE) {
        const int32_t *dslots = (const int32_t *)(blob + dir->off_dense_slots);
        if (dslots[e] >= 0) return; /* hot PTQ1_0 expert — handled in phase 2 */
    }
    const uint64_t *offs = (const uint64_t *)(blob + dir->off_offsets);
    uint64_t off = offs[e];
    if (off == 0xFFFFFFFFFFFFFFFFull) return;

    const uint8_t *rec = blob + off;
    const lb2_hdr *hdr = (const lb2_hdr *)rec;
    const int r = (int)hdr->r;
    if (j >= r) return;

    const uint32_t *vt_row = (const uint32_t *)(rec + hdr->off_vt) + (size_t)j * (n_in >> 5);
    const uint16_t *g_arr  = (const uint16_t *)(rec + hdr->off_g);
    const uint16_t *l_arr  = (const uint16_t *)(rec + hdr->off_l);
    const float *xk = x_per_k ? (x + (size_t)k * n_in) : x;

    float acc = 0.0f;
    for (int w = lane; w < (n_in >> 5); w += 32) {
        uint32_t bits = __ldg(vt_row + w);
        const float *xw = xk + (w << 5);
        const uint16_t *gw = g_arr + (w << 5);
#pragma unroll
        for (int b = 0; b < 32; b++) {
            float s = ((bits >> b) & 1u) ? 1.0f : -1.0f;
            acc += s * (xw[b] * d_fp16(gw[b]));
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) {
        z_out[(size_t)k * r_max + j] = acc * d_fp16(l_arr[j]);
    }
}

/* Helper: LB2 phase 2 single row dot product for expert e (dispatches hot PTQ1_0 vs cold LB2 U*z) */
static __device__ __forceinline__ float dot_lb2_v3_row(
    const uint8_t * __restrict__ blob,
    int e, int row,
    const float * __restrict__ z_k,
    const float * __restrict__ ad_k,
    const uint4 * __restrict__ aq_k,
    int n_in, int n_out, int lane
) {
    const lb2_v3_dir *dir = (const lb2_v3_dir *)blob;
    if ((dir->flags & LB2_FLAG_HYBRID_SPARSE) && dir->off_ptq1_data != 0) {
        const int32_t *dslots = (const int32_t *)(blob + dir->off_dense_slots);
        int slot = dslots[e];
        if (slot >= 0) {
            const uint32_t n_ptq1 = (uint32_t)(n_in >> 7);
            const size_t row_u32 = (size_t)n_ptq1 * 7u;
            const size_t exp_u32 = (size_t)n_out * row_u32;
            const uint32_t *w_row = (const uint32_t *)(blob + dir->off_ptq1_data) + (size_t)slot * exp_u32 + (size_t)row * row_u32;
            return dot_ptq1_row_dp4a(w_row, ad_k, aq_k, n_ptq1, lane);
        }
    }
    const uint64_t *offs = (const uint64_t *)(blob + dir->off_offsets);
    uint64_t off = offs[e];
    if (off == 0xFFFFFFFFFFFFFFFFull) return 0.0f;

    const uint8_t *rec = blob + off;
    const lb2_hdr *hdr = (const lb2_hdr *)rec;
    const int r = (int)hdr->r;
    const uint32_t *u_row = (const uint32_t *)(rec + hdr->off_u) + (size_t)row * (r >> 5);
    const uint16_t *h_arr = (const uint16_t *)(rec + hdr->off_h);

    float acc = 0.0f;
    for (int w = lane; w < (r >> 5); w += 32) {
        uint32_t bits = __ldg(u_row + w);
        const float *zw = z_k + (w << 5);
#pragma unroll
        for (int b = 0; b < 32; b++) {
            float s = ((bits >> b) & 1u) ? 1.0f : -1.0f;
            acc += s * zw[b];
        }
    }
    acc = warp_sum(acc);
    return acc * d_fp16(h_arr[row]);
}

__global__ void k_moe_gate_up_lb2(
    const uint8_t * __restrict__ blob_g,
    const uint8_t * __restrict__ blob_u,
    const float * __restrict__ z_g,     /* [top_k, r_max] */
    const float * __restrict__ z_u,     /* [top_k, r_max] */
    const float * __restrict__ ad,
    const uint4 * __restrict__ aq,
    const int32_t * __restrict__ eids,
    float * __restrict__ act_out,       /* [top_k, n_ff] */
    int K, int n_ff, int r_max, float clamp_limit
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * LB2_WARPS + wid;
    const int k    = blockIdx.y;
    if (row >= n_ff) return;

    const int e = eids[k];
    float g = dot_lb2_v3_row(blob_g, e, row, z_g + (size_t)k * r_max, ad, aq, K, n_ff, lane);
    float u = dot_lb2_v3_row(blob_u, e, row, z_u + (size_t)k * r_max, ad, aq, K, n_ff, lane);
    if (lane == 0) act_out[(size_t)k * n_ff + row] = d_swiglu_clamp(g, u, clamp_limit);
}

__global__ void k_moe_down_lb2(
    const uint8_t * __restrict__ blob_d,
    const float * __restrict__ z_d,     /* [top_k, r_max] */
    const float * __restrict__ ad_exp,
    const uint4 * __restrict__ aq_exp,
    const int32_t * __restrict__ eids,
    const float * __restrict__ weights,
    float * __restrict__ out,
    int n_ff, int n_embd, int top_k, int r_max
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * LB2_WARPS + wid;
    if (row >= n_embd) return;

    float acc = 0.0f;
    for (int k = 0; k < top_k; k++) {
        int e = eids[k];
        float v = dot_lb2_v3_row(
            blob_d, e, row,
            z_d + (size_t)k * r_max,
            ad_exp + (size_t)k * (n_ff >> 5),
            aq_exp + (size_t)k * (n_ff >> 4),
            n_ff, n_embd, lane
        );
        if (lane == 0) acc += weights[k] * v;
    }
    if (lane == 0) out[row] = acc;
}

/* Shared Expert fused Gate + Up + SwiGLU_clamp */
__global__ void k_shexp_gate_up(
    const void * __restrict__ w_gate, int t_gate,
    const void * __restrict__ w_up,   int t_up,
    const float * __restrict__ x,
    float * __restrict__ act_out,
    int K, int n_ff_sh, float clamp_limit
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLK + wid;
    if (row >= n_ff_sh) return;
    const size_t rbg = ggml_row_bytes_d(t_gate, K);
    const size_t rbu = ggml_row_bytes_d(t_up, K);
    float g = dot_any_row((const uint8_t *)w_gate + (size_t)row * rbg, t_gate, x, K, lane);
    float u = dot_any_row((const uint8_t *)w_up   + (size_t)row * rbu, t_up,   x, K, lane);
    if (lane == 0) act_out[row] = d_swiglu_clamp(g, u, clamp_limit);
}

/* Shared Expert Down + Add to moe_out */
__global__ void k_shexp_down_add(
    const void * __restrict__ w_down, int t_down,
    const float * __restrict__ act,
    float * __restrict__ inout,
    int n_ff_sh, int n_embd
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * WARPS_PER_BLK + wid;
    if (row >= n_embd) return;
    const size_t rbd = ggml_row_bytes_d(t_down, n_ff_sh);
    float v = dot_any_row((const uint8_t *)w_down + (size_t)row * rbd, t_down, act, n_ff_sh, lane);
    if (lane == 0) inout[row] += v;
}

/* =========================== Argmax / GPU Sampling =========================== */

__global__ void k_argmax_vocab(
    const float * __restrict__ logits,
    int32_t * __restrict__ out_tok,
    int n_vocab
) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < n_vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (tid == 0) {
        float fv = -FLT_MAX;
        int32_t fi = 0;
        for (int w = 0; w < 8; w++) {
            if (s_val[w] > fv || (s_val[w] == fv && s_idx[w] < fi)) { fv = s_val[w]; fi = s_idx[w]; }
        }
        *out_tok = fi;
    }
}

/* =========================== DeepSeek-V4.1 Engram Kernel =========================== */

/* 1 block per hc copy (h = 0..hc-1), 256 threads:
 *   dot_h = (1 / sqrt(n_embd)) * sum_d (rms_norm(H[h,d]) * rms_norm(key[h,d]) * egate[h,d])
 *   gate_h = sigmoid(copysign(sqrt(max(|dot_h|, 1e-6)), dot_h))
 *   H[h,d] += value[d] * gate_h
 * Exact match to llama.cpp deepseek41.cpp build_engram(). */
__global__ void k_dsv4_engram_apply(
    float * __restrict__ H,                /* [hc, n_embd] in-place */
    const float * __restrict__ key,        /* [hc, n_embd] */
    const float * __restrict__ value,      /* [n_embd] */
    const float * __restrict__ engram_gate,/* [hc, n_embd] or nullptr */
    const float * __restrict__ engram_q,   /* [hc, n_embd] or nullptr */
    const float * __restrict__ engram_k,   /* [hc, n_embd] or nullptr */
    int n_embd, float rms_eps
) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    float *xh = H + (size_t)h * n_embd;
    const float *kh = key + (size_t)h * n_embd;
    const float *gh = engram_gate ? (engram_gate + (size_t)h * n_embd) : nullptr;
    const float *qh = engram_q    ? (engram_q    + (size_t)h * n_embd) : nullptr;
    const float *kkh = engram_k   ? (engram_k    + (size_t)h * n_embd) : nullptr;

    float sx = 0.0f, sk = 0.0f, sd = 0.0f;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        float xv = xh[d];
        float kv = kh[d];
        sx += xv * xv;
        sk += kv * kv;
        float eg = gh ? gh[d] : ((qh && kkh) ? (qh[d] * kkh[d]) : 1.0f);
        sd += xv * kv * eg;
    }
    sx = warp_sum(sx);
    sk = warp_sum(sk);
    sd = warp_sum(sd);

    __shared__ float s_x[8], s_k[8], s_d[8], s_gate;
    if (lane == 0) { s_x[wid] = sx; s_k[wid] = sk; s_d[wid] = sd; }
    __syncthreads();

    if (tid == 0) {
        float tx = 0.0f, tk = 0.0f, td = 0.0f;
        for (int w = 0; w < 8; w++) { tx += s_x[w]; tk += s_k[w]; td += s_d[w]; }
        float inv_x = rsqrtf(tx / (float)n_embd + rms_eps);
        float inv_k = rsqrtf(tk / (float)n_embd + rms_eps);
        float dot = td * inv_x * inv_k * rsqrtf((float)n_embd);
        float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
        float signed_mag = (dot < 0.0f) ? -mag : mag;
        s_gate = d_sigmoid(signed_mag);
    }
    __syncthreads();

    const float gate = s_gate;
    for (int d = tid; d < n_embd; d += blockDim.x) {
        xh[d] += value[d] * gate;
    }
}

/* =========================== Engine State Struct =========================== */

struct Dsv4Tensor {
    void  *ptr;
    int    wtype;
    size_t nbytes;
};

struct Dsv4Layer {
    Dsv4Tensor attn_norm, attn_sinks;
    Dsv4Tensor wq_a, attn_q_a_norm, wq_b;
    Dsv4Tensor wkv, attn_kv_a_norm;
    Dsv4Tensor wo_a, wo_b;
    Dsv4Tensor hc_attn_fn, hc_attn_base, hc_attn_scale;
    Dsv4Tensor hc_ffn_fn, hc_ffn_base, hc_ffn_scale;

    Dsv4Tensor attn_comp_wkv, attn_comp_wgate, attn_comp_ape, attn_comp_norm;
    Dsv4Tensor indexer_proj, indexer_attn_q_b;
    Dsv4Tensor indexer_attn_k, indexer_k_norm; /* DeepSeek-V4.1 Indexer key projection + RMSNorm */
    Dsv4Tensor indexer_comp_wkv, indexer_comp_wgate, indexer_comp_ape, indexer_comp_norm;

    Dsv4Tensor ffn_norm, ffn_gate_inp, exp_probs_b, ffn_gate_tid2eid;
    Dsv4Tensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
    Dsv4Tensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

    /* DeepSeek-V4.1 Engram tensors */
    Dsv4Tensor engram_kv, engram_gate, engram_q, engram_k;

    int compress_ratio;     /* V4: 0=full, 4=CSA+LID, 128=HCA; V4.1: 0=pure SWA-128, 1/2=SWA-128+shared compressed KV */
    int orig_compress_ratio;/* original GGUF compress_ratio for RoPE base/YaRN selection */
    int kv_slot_idx;        /* index within full(0..1) / csa(0..20) / hca(0..19) pool */
    int swa_slot_idx;       /* index within swa pool, -1 for V4 full */
    /* DeepSeek-V4.1 shared compressed KV / Indexer / Candidate roles */
    int v41_is_kv_source;
    int v41_is_index_source;
    int v41_is_candidate_source;
    int v41_uses_candidates;
    int v41_kv_pool_idx;     /* pool index owned by this kv_source (-1 if not kv_source) */
    int v41_kv_src_pool_idx; /* pool index consumed by this layer (-1 if ratio==0 or unavailable) */
    int v41_st_pool_idx;     /* state ring pool index for ratio>1 kv_source (-1 if none) */
    float swiglu_clamp_exp;
    float swiglu_clamp_shexp;
    int   exp_on_host; /* 1 when routed MoE experts reside in 64 GB host slab (keep_on_host!=0) */
};

struct Dsv4Engine {
    /* Hyperparameters (defaults = AitherApex-284B / DeepSeek-V4-Flash) */
    int   n_layer;
    int   n_embd;
    int   n_vocab;
    int   n_head;
    int   n_head_dim;
    int   n_rot;
    int   q_lora_rank;
    int   o_groups;
    int   o_lora_rank;
    int   n_swa;
    int   n_experts;
    int   n_expert_used;
    int   n_ff_exp;
    int   n_expert_shared;
    float expert_weights_scale;
    int   expert_weights_norm;
    int   hc_mult;
    int   hc_sinkhorn_iters;
    float hc_eps;
    int   hash_layer_count;
    float rms_eps;
    float rope_freq_base;
    float compress_rope_base;
    float yarn_factor;
    int   yarn_orig_ctx;
    float yarn_beta_fast;
    float yarn_beta_slow;
    int   indexer_n_head;
    int   indexer_head_size;
    int   indexer_top_k;
    int   is_v41;
    int   has_q_rms_norm;

    int   max_ctx;
    int   n_slots;
    int   max_pages;
    int   kv_quant;
    int   lb2_r_max;

    /* Layer counts by type */
    int   n_full_layers;
    int   n_swa_layers;
    int   n_csa_layers;
    int   n_hca_layers;

    /* DeepSeek-V4.1 sparse attention config (auto-inferred from loaded tensors or set via dsv4_configure_v41_sparse) */
    int   v41_explicit_sparse;
    int   v41_kv_sources[DSV4_MAX_LAYERS];
    int   v41_idx_sources[DSV4_MAX_LAYERS];
    int   v41_cand_source_layer;
    int   v41_cand_topk_blocks;
    int   v41_cand_block_size;
    int   n_v41_kv_sources;
    int   n_v41_st_sources;
    int   v41_max_comp_len;
    int   v41_max_ratio;

    /* Global weights */
    Dsv4Tensor tok_embd;
    Dsv4Tensor output_norm;
    Dsv4Tensor output;
    Dsv4Tensor hc_head_fn, hc_head_base, hc_head_scale;
    Dsv4Layer  L[DSV4_MAX_LAYERS];

    /* Per-slot KV caches (pure FP16!) */
    __half *d_full_k;       /* [n_slots, n_full_layers, max_ctx, 512] */
    __half *d_swa_k;        /* [n_slots, n_swa_layers, n_swa, 512] */
    __half *d_csa_k;        /* [n_slots, n_csa_layers, max_csa, 512] */
    __half *d_lid_k;        /* [n_slots, n_csa_layers, max_csa, 128] */
    __half *d_hca_k;        /* [n_slots, n_hca_layers, max_hca, 512] */
    __half *d_v41_comp_k;   /* [n_slots, n_v41_kv_sources, v41_max_comp_len, 512] */
    __half *d_v41_index_k;  /* [n_slots, n_v41_kv_sources, v41_max_comp_len, indexer_head_size] */
    int     max_csa_blocks;
    int     max_hca_blocks;

    /* Per-slot compressor ring states (F32) */
    float *d_csa_st_kv;     /* [n_slots, n_csa_layers, 8, 1024] */
    float *d_csa_st_sc;     /* [n_slots, n_csa_layers, 8, 1024] */
    float *d_lid_st_kv;     /* [n_slots, n_csa_layers, 8, 256] */
    float *d_lid_st_sc;     /* [n_slots, n_csa_layers, 8, 256] */
    float *d_hca_st_kv;     /* [n_slots, n_hca_layers, 128, 512] */
    float *d_hca_st_sc;     /* [n_slots, n_hca_layers, 128, 512] */
    float *d_v41_st_kv;     /* [n_slots, n_v41_st_sources, v41_max_ratio, 512] */
    float *d_v41_st_sc;     /* [n_slots, n_v41_st_sources, v41_max_ratio, 512] */
    float *d_v41_latent;    /* [head_dim] pre-RoPE compressed latent scratch */
    float *d_v41_ik_tmp;    /* [indexer_head_size] pre-norm/RoPE index_k scratch */
    uint8_t *d_v41_cand_mask;      /* [n_slots, v41_max_comp_len] */
    float   *d_v41_cand_blk_scores;/* [ceil(v41_max_comp_len / cand_block_size)] */

    /* Activation scratchpads (B=1 decode / sequential prefill) */
    float *d_H0, *d_H1;             /* [hc_mult, n_embd] */
    float *d_flat_norm;             /* [hc_mult * n_embd] */
    float *d_hc_mixes;              /* [24] */
    float *d_hc_pre, *d_hc_pre_prev, *d_hc_post;    /* [4] */
    float *d_hc_comb;               /* [16] */
    float *d_cur, *d_norm;          /* [n_embd] */
    float *d_qr;                    /* [q_lora_rank] */
    float *d_q;                     /* [n_head * head_dim] */
    float *d_kv;                    /* [head_dim] */
    float *d_comp_kv, *d_comp_sc;   /* [2 * head_dim] */
    float *d_iq;                    /* [indexer_n_head * indexer_head_size] */
    float *d_iw;                    /* [indexer_n_head] */
    float *d_lid_scores;            /* [max_csa_blocks] */
    int32_t *d_lid_topk;            /* [DSV4_LID_TOPK_MAX] */
    float *d_attn_out;              /* [n_head * head_dim] */
    float *d_oa;                    /* [o_groups * o_lora_rank] */
    float *d_router_logits;         /* [n_experts] */
    int32_t *d_eids;                /* [DSV4_MAX_TOPK] */
    float *d_eweights;              /* [DSV4_MAX_TOPK] */
    int8_t *d_aq_cur;               /* [n_embd] */
    float  *d_ad_cur;               /* [n_embd / 32] */
    float  *d_moe_act;              /* [DSV4_MAX_TOPK * n_ff_exp] */
    int8_t *d_aq_exp;               /* [DSV4_MAX_TOPK * n_ff_exp] */
    float  *d_ad_exp;               /* [DSV4_MAX_TOPK * (n_ff_exp / 32)] */
    float  *d_sh_act;               /* [n_ff_exp * n_expert_shared] */
    float  *d_lb2_zg, *d_lb2_zu, *d_lb2_zd; /* [DSV4_MAX_TOPK * 1024] */
    float  *d_logits;               /* [n_vocab] */

    /* Device scalars for CUDA Graph B=1 capture */
    int32_t *d_tok_id;
    int32_t *d_pos;
    int32_t *d_out_tok;

    /* Layer-Split Pipeline Parallelism (PP) across AitherMesh (Spark + 5090 + awnix0) */
    int      pp_enabled;
    int      pp_layer_start;
    int      pp_layer_end;
    int      pp_has_embed;
    int      pp_has_head;
    __half  *d_pp_h16;              /* [hc_mult * n_embd] FP16 wire staging (40 KiB for 552B) */

    /* DeepSeek-V4.1 Engram NVMe lookup + GPU projection scratch */
    int      engram_n_layers;
    int      engram_layer_ids[DSV4_MAX_ENGRAM];
    int      engram_layer_idx[DSV4_MAX_LAYERS];
    int      engram_max_ngram;
    int      engram_n_heads;
    int      engram_head_dim;
    int      engram_n_cols;
    int      engram_pad_id;
    uint64_t engram_mult[DSV4_MAX_ENGRAM * 8];
    uint32_t engram_primes[DSV4_MAX_ENGRAM * 64];
    uint32_t engram_offsets[DSV4_MAX_ENGRAM * 64];
    int32_t *engram_token_map;
    int      engram_token_map_len;
    int      engram_fd;
    uint64_t engram_file_off[DSV4_MAX_ENGRAM];
    int      engram_embd_wtype[DSV4_MAX_ENGRAM];
    int32_t *slot_tok_hist[DSV4_MAX_SLOTS];
    float   *h_engram_rows;
    float   *d_engram_rows;
    float   *d_engram_kv;

    /* Persistent 16-thread parallel NVMe pread pool (QD=16 instead of serial QD=1!) */
    struct EngramReadJob {
        off_t  file_pos;
        size_t row_b;
        int    wtype;
        float *dst;
    };
    EngramReadJob engram_jobs[DSV4_MAX_ENGRAM * 64];
    int           engram_n_jobs;
    int           engram_pool_init;
    int           engram_pool_stop;
    uint64_t      engram_job_gen;
    int           engram_jobs_done;
    pthread_t     engram_threads[DSV4_ENGRAM_WORKERS];
    pthread_mutex_t engram_mtx;
    pthread_cond_t  engram_cv_start;
    pthread_cond_t  engram_cv_done;
    int32_t *h_out_tok;             /* pinned host scalar */

    cudaStream_t stream;
    int          kv_allocated;
    int          graph_captured[DSV4_MAX_SLOTS];
    cudaGraph_t     graph[DSV4_MAX_SLOTS];
    cudaGraphExec_t graph_exec[DSV4_MAX_SLOTS];
    size_t       total_weight_bytes;

    /* 64 GB host-slab overlapped double-buffered prefill streaming + Hit-D2D (0 B in resident mode) */
    int                       has_host_exps;
    int                       prefill_stream_enabled;
    int                       prefill_src_uva;
    AwzealPrefillDoubleBuffer prefill_db;
    AwzealHitD2DSplit         prefill_hit_split;
    void                     *prefill_cache_banks[3];
    const int32_t            *prefill_slot_maps[DSV4_MAX_LAYERS];
    int32_t                   prefill_stable_slot_floor;
    void                     *d_host_exp_stage[3];
    size_t                    d_host_exp_stage_cap[3];
};

/* =========================== Internal Helpers =========================== */

static void dsv4_free_tensor(Dsv4Tensor &t) {
    if (t.ptr) { cudaFree(t.ptr); t.ptr = nullptr; }
    t.nbytes = 0;
}

static int dsv4_upload_tensor(Dsv4Engine *e, Dsv4Tensor &dst, const void *host_ptr, size_t nbytes, int wtype) {
    if (dst.ptr) { cudaFree(dst.ptr); dst.ptr = nullptr; }
    if (nbytes == 0) return 0;
    cudaError_t err = cudaMalloc(&dst.ptr, nbytes);
    if (err != cudaSuccess) {
        fprintf(stderr, "[awzeal-dsv4] cudaMalloc(%zu B) failed: %s\n", nbytes, cudaGetErrorString(err));
        return -1;
    }
    err = cudaMemcpy(dst.ptr, host_ptr, nbytes, cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        fprintf(stderr, "[awzeal-dsv4] cudaMemcpy(%zu B) failed: %s\n", nbytes, cudaGetErrorString(err));
        cudaFree(dst.ptr); dst.ptr = nullptr;
        return -1;
    }
    dst.wtype = wtype;
    dst.nbytes = nbytes;
    e->total_weight_bytes += nbytes;
    return 0;
}

static int dsv4_ensure_kv_and_scratch(Dsv4Engine *e) {
    if (e->kv_allocated) return 0;

    /* Assign per-layer pool indices (scoped to [pp_layer_start, pp_layer_end) when PP is active) */
    const int il_s = e->pp_enabled ? e->pp_layer_start : 0;
    const int il_e = e->pp_enabled ? e->pp_layer_end   : e->n_layer;
    e->n_full_layers    = 0;
    e->n_swa_layers     = 0;
    e->n_csa_layers     = 0;
    e->n_hca_layers     = 0;
    e->n_v41_kv_sources = 0;
    e->n_v41_st_sources = 0;
    e->v41_max_comp_len = 0;
    e->v41_max_ratio    = 1;

    if (e->is_v41) {
        /* DeepSeek-V4.1: EVERY layer uses SWA-128 raw KV (even compress_ratio==0 on L0..L1!),
         * and compress_ratio>0 layers add shared compressed KV from kv_source_layer_ids
         * selected by shared Lightning Indexer from index_source_layer_ids. */
        int cur_kv_pool = -1;
        int min_ratio_on_rank = 0;
        int n_idx_sources = 0;
        int cand_src = e->v41_cand_source_layer;
        for (int il = il_s; il < il_e; il++) {
            Dsv4Layer &L = e->L[il];
            int r = L.compress_ratio;
            L.orig_compress_ratio = r;
            L.kv_slot_idx = -1;
            L.swa_slot_idx = e->n_swa_layers++;
            L.v41_is_kv_source = 0;
            L.v41_is_index_source = 0;
            L.v41_is_candidate_source = 0;
            L.v41_uses_candidates = 0;
            L.v41_kv_pool_idx = -1;
            L.v41_kv_src_pool_idx = -1;
            L.v41_st_pool_idx = -1;

            if (r > 0) {
                int is_kv = e->v41_explicit_sparse
                    ? (e->v41_kv_sources[il] && L.attn_comp_wkv.ptr != nullptr)
                    : (L.attn_comp_wkv.ptr != nullptr);
                int is_idx = e->v41_explicit_sparse
                    ? (e->v41_idx_sources[il] && L.indexer_attn_q_b.ptr != nullptr && L.indexer_proj.ptr != nullptr)
                    : (L.indexer_attn_q_b.ptr != nullptr && L.indexer_proj.ptr != nullptr);
                if (is_kv) {
                    L.v41_is_kv_source = 1;
                    L.v41_kv_pool_idx = e->n_v41_kv_sources++;
                    cur_kv_pool = L.v41_kv_pool_idx;
                    if (r > 1) {
                        L.v41_st_pool_idx = e->n_v41_st_sources++;
                        if (r > e->v41_max_ratio) e->v41_max_ratio = r;
                    }
                    if (min_ratio_on_rank == 0 || r < min_ratio_on_rank) min_ratio_on_rank = r;
                }
                if (is_idx) {
                    L.v41_is_index_source = 1;
                    n_idx_sources++;
                    if (cand_src < 0 && is_kv && r == 1) {
                        cand_src = il;
                    }
                }
                L.v41_kv_src_pool_idx = cur_kv_pool;
                if (cur_kv_pool < 0) {
                    fprintf(stderr,
                            "[awzeal-dsv4] WARNING: V4.1 layer %d (ratio=%d) has no kv_source in PP range [%d,%d); "
                            "split PP on a kv_source_layer_id (e.g. L20) so shared compressed KV stays local!\n",
                            il, r, il_s, il_e);
                }
            }
        }
        /* Wire two-level candidate block pre-filtering (e.g. L20 -> L24, L28, L32, L36) */
        if (cand_src >= il_s && cand_src < il_e && e->L[cand_src].v41_is_index_source) {
            e->L[cand_src].v41_is_candidate_source = 1;
            int cand_pool = e->L[cand_src].v41_kv_src_pool_idx;
            for (int il = cand_src + 1; il < il_e; il++) {
                if (e->L[il].v41_is_index_source && e->L[il].v41_kv_src_pool_idx == cand_pool) {
                    e->L[il].v41_uses_candidates = 1;
                }
            }
        }
        if (e->n_v41_kv_sources > 0 && min_ratio_on_rank > 0) {
            e->v41_max_comp_len = e->max_ctx / min_ratio_on_rank;
            if (e->v41_max_comp_len < 1) e->v41_max_comp_len = 1;
        }
        fprintf(stderr,
                "[awzeal-dsv4] V4.1 sparse layout: layers=[%d,%d) swa=%d(win=%d) kv_sources=%d(max_comp=%d) "
                "idx_sources=%d cand_src=%d(topk_blk=%d,bs=%d)\n",
                il_s, il_e, e->n_swa_layers, e->n_swa, e->n_v41_kv_sources, e->v41_max_comp_len,
                n_idx_sources, (cand_src >= il_s && cand_src < il_e) ? cand_src : -1,
                e->v41_cand_topk_blocks, e->v41_cand_block_size);
    } else {
        for (int il = il_s; il < il_e; il++) {
            int r = e->L[il].compress_ratio;
            e->L[il].orig_compress_ratio = r;
            if (r != 0 && ((r != 4 && r != 128) || e->L[il].attn_comp_wkv.ptr == nullptr)) {
                e->L[il].compress_ratio = 0;
                r = 0;
            }
            if (r == 0) {
                e->L[il].kv_slot_idx  = e->n_full_layers++;
                e->L[il].swa_slot_idx = -1;
            } else if (r == 4) {
                e->L[il].kv_slot_idx  = e->n_csa_layers++;
                e->L[il].swa_slot_idx = e->n_swa_layers++;
            } else {
                e->L[il].kv_slot_idx  = e->n_hca_layers++;
                e->L[il].swa_slot_idx = e->n_swa_layers++;
            }
        }
    }

    e->max_csa_blocks = (e->max_ctx + 3) / 4;
    e->max_hca_blocks = (e->max_ctx + 127) / 128;

    bool ok = true;
#define D4_ALLOC(ptr, nb) do { \
    if (ok) { \
        size_t _n = (size_t)(nb); \
        if (_n == 0) _n = 64; \
        cudaError_t _e = cudaMalloc((void **)&(ptr), _n); \
        if (_e != cudaSuccess) { \
            fprintf(stderr, "[awzeal-dsv4] FATAL cudaMalloc(%s, %.2f MiB): %s\n", #ptr, _n/(1024.0*1024.0), cudaGetErrorString(_e)); \
            (ptr) = nullptr; ok = false; \
        } \
    } } while (0)

    size_t ns = (size_t)e->n_slots;
    D4_ALLOC(e->d_full_k,    ns * e->n_full_layers * e->max_ctx * e->n_head_dim * sizeof(__half));
    D4_ALLOC(e->d_swa_k,     ns * e->n_swa_layers  * e->n_swa   * e->n_head_dim * sizeof(__half));
    D4_ALLOC(e->d_csa_k,     ns * e->n_csa_layers  * e->max_csa_blocks * e->n_head_dim * sizeof(__half));
    D4_ALLOC(e->d_lid_k,     ns * e->n_csa_layers  * e->max_csa_blocks * e->indexer_head_size * sizeof(__half));
    D4_ALLOC(e->d_hca_k,     ns * e->n_hca_layers  * e->max_hca_blocks * e->n_head_dim * sizeof(__half));
    D4_ALLOC(e->d_v41_comp_k,  ns * e->n_v41_kv_sources * e->v41_max_comp_len * e->n_head_dim * sizeof(__half));
    D4_ALLOC(e->d_v41_index_k, ns * e->n_v41_kv_sources * e->v41_max_comp_len * e->indexer_head_size * sizeof(__half));

    D4_ALLOC(e->d_csa_st_kv, ns * e->n_csa_layers * 8   * (2 * e->n_head_dim) * sizeof(float));
    D4_ALLOC(e->d_csa_st_sc, ns * e->n_csa_layers * 8   * (2 * e->n_head_dim) * sizeof(float));
    D4_ALLOC(e->d_lid_st_kv, ns * e->n_csa_layers * 8   * (2 * e->indexer_head_size) * sizeof(float));
    D4_ALLOC(e->d_lid_st_sc, ns * e->n_csa_layers * 8   * (2 * e->indexer_head_size) * sizeof(float));
    D4_ALLOC(e->d_hca_st_kv, ns * e->n_hca_layers * 128 * e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_hca_st_sc, ns * e->n_hca_layers * 128 * e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_v41_st_kv, ns * e->n_v41_st_sources * e->v41_max_ratio * e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_v41_st_sc, ns * e->n_v41_st_sources * e->v41_max_ratio * e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_v41_latent, e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_v41_ik_tmp, e->indexer_head_size * sizeof(float));
    int cand_bs = e->v41_cand_block_size > 0 ? e->v41_cand_block_size : 8;
    int max_cand_blks = (e->v41_max_comp_len + cand_bs - 1) / cand_bs;
    D4_ALLOC(e->d_v41_cand_mask, ns * e->v41_max_comp_len * sizeof(uint8_t));
    D4_ALLOC(e->d_v41_cand_blk_scores, max_cand_blks * sizeof(float));

    int lid_scores_cap = e->max_csa_blocks;
    if (e->v41_max_comp_len > lid_scores_cap) lid_scores_cap = e->v41_max_comp_len;
    if (e->max_ctx > lid_scores_cap) lid_scores_cap = e->max_ctx;
    int lid_topk_cap = e->indexer_top_k > DSV4_LID_TOPK_MAX ? e->indexer_top_k : DSV4_LID_TOPK_MAX;

    int hc_dim = e->hc_mult * e->n_embd;
    D4_ALLOC(e->d_H0,           hc_dim * sizeof(float));
    D4_ALLOC(e->d_H1,           hc_dim * sizeof(float));
    D4_ALLOC(e->d_flat_norm,    hc_dim * sizeof(float));
    D4_ALLOC(e->d_hc_mixes,     64 * sizeof(float));
    D4_ALLOC(e->d_hc_pre,       16 * sizeof(float));
    D4_ALLOC(e->d_hc_pre_prev,  16 * sizeof(float));
    D4_ALLOC(e->d_hc_post,      16 * sizeof(float));
    D4_ALLOC(e->d_hc_comb,      32 * sizeof(float));
    D4_ALLOC(e->d_cur,          e->n_embd * sizeof(float));
    D4_ALLOC(e->d_norm,         e->n_embd * sizeof(float));
    D4_ALLOC(e->d_qr,           e->q_lora_rank * sizeof(float));
    D4_ALLOC(e->d_q,            (size_t)e->n_head * e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_kv,           e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_comp_kv,      2 * e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_comp_sc,      2 * e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_iq,           (size_t)e->indexer_n_head * e->indexer_head_size * sizeof(float));
    D4_ALLOC(e->d_iw,           e->indexer_n_head * sizeof(float));
    D4_ALLOC(e->d_lid_scores,   lid_scores_cap * sizeof(float));
    D4_ALLOC(e->d_lid_topk,     lid_topk_cap * sizeof(int32_t));
    D4_ALLOC(e->d_attn_out,     (size_t)e->n_head * e->n_head_dim * sizeof(float));
    D4_ALLOC(e->d_oa,           (size_t)e->o_groups * e->o_lora_rank * sizeof(float));
    D4_ALLOC(e->d_router_logits, e->n_experts * sizeof(float));
    D4_ALLOC(e->d_eids,         DSV4_MAX_TOPK * sizeof(int32_t));
    D4_ALLOC(e->d_eweights,     DSV4_MAX_TOPK * sizeof(float));
    D4_ALLOC(e->d_aq_cur,       e->n_embd * sizeof(int8_t));
    D4_ALLOC(e->d_ad_cur,       (e->n_embd >> 5) * sizeof(float));
    D4_ALLOC(e->d_moe_act,      (size_t)DSV4_MAX_TOPK * e->n_ff_exp * sizeof(float));
    D4_ALLOC(e->d_aq_exp,       (size_t)DSV4_MAX_TOPK * e->n_ff_exp * sizeof(int8_t));
    D4_ALLOC(e->d_ad_exp,       (size_t)DSV4_MAX_TOPK * (e->n_ff_exp >> 5) * sizeof(float));
    D4_ALLOC(e->d_sh_act,       (size_t)e->n_ff_exp * e->n_expert_shared * sizeof(float));
    D4_ALLOC(e->d_lb2_zg,       (size_t)DSV4_MAX_TOPK * 1024 * sizeof(float));
    D4_ALLOC(e->d_lb2_zu,       (size_t)DSV4_MAX_TOPK * 1024 * sizeof(float));
    D4_ALLOC(e->d_lb2_zd,       (size_t)DSV4_MAX_TOPK * 1024 * sizeof(float));
    D4_ALLOC(e->d_logits,       (size_t)e->n_vocab * sizeof(float));
    D4_ALLOC(e->d_tok_id,       sizeof(int32_t));
    D4_ALLOC(e->d_pos,          sizeof(int32_t));
    D4_ALLOC(e->d_out_tok,      sizeof(int32_t));
    D4_ALLOC(e->d_pp_h16,       (size_t)hc_dim * sizeof(__half));
    if (e->engram_n_layers > 0 && e->engram_n_cols > 0 && e->engram_head_dim > 0) {
        size_t er_elems = (size_t)e->engram_n_layers * e->engram_n_cols * e->engram_head_dim;
        D4_ALLOC(e->d_engram_rows, er_elems * sizeof(float));
        D4_ALLOC(e->d_engram_kv,   (size_t)(e->hc_mult + 1) * e->n_embd * sizeof(float));
        if (cudaHostAlloc((void **)&e->h_engram_rows, er_elems * sizeof(float), cudaHostAllocDefault) != cudaSuccess) ok = 0;
        for (int s = 0; s < e->n_slots; s++) {
            e->slot_tok_hist[s] = (int32_t *)malloc((size_t)e->max_ctx * sizeof(int32_t));
            if (!e->slot_tok_hist[s]) ok = 0;
            else memset(e->slot_tok_hist[s], 0xFF, (size_t)e->max_ctx * sizeof(int32_t));
        }
    }

#undef D4_ALLOC
    if (!ok) return -1;
    if (cudaHostAlloc((void **)&e->h_out_tok, sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess) return -1;

    e->kv_allocated = 1;
    return 0;
}

/* =========================== Host-Side Engram NVMe Gather =========================== */

static inline float h_fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112u) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    memcpy(&out, &f, 4);
    return out;
}

struct EngramWorkerArg {
    Dsv4Engine *e;
    int         wid;
};

static void dsv4_exec_engram_job(const Dsv4Engine *e, int jidx) {
    const Dsv4Engine::EngramReadJob &job = e->engram_jobs[jidx];
    const int hdim = e->engram_head_dim;
    uint8_t row_buf[1024];
    ssize_t nr = pread(e->engram_fd, row_buf, job.row_b, job.file_pos);
    if (nr != (ssize_t)job.row_b) {
        memset(job.dst, 0, (size_t)hdim * sizeof(float));
        return;
    }
    if (job.wtype == GGML_Q8_0) {
        const int nb = hdim >> 5;
        for (int b = 0; b < nb; b++) {
            const uint8_t *bp = row_buf + (size_t)b * 34u;
            uint16_t dh;
            memcpy(&dh, bp, 2);
            float d = h_fp16_to_f32(dh);
            const int8_t *qs = (const int8_t *)(bp + 2);
            float *outp = job.dst + (b << 5);
            for (int j = 0; j < 32; j++) outp[j] = d * (float)qs[j];
        }
    } else if (job.wtype == GGML_BF16) {
        const uint16_t *bp = (const uint16_t *)row_buf;
        for (int j = 0; j < hdim; j++) {
            uint32_t u = (uint32_t)bp[j] << 16;
            memcpy(&job.dst[j], &u, 4);
        }
    } else if (job.wtype == GGML_F16) {
        const uint16_t *bp = (const uint16_t *)row_buf;
        for (int j = 0; j < hdim; j++) job.dst[j] = h_fp16_to_f32(bp[j]);
    } else {
        memcpy(job.dst, row_buf, (size_t)hdim * sizeof(float));
    }
}

static void *dsv4_engram_worker_fn(void *arg) {
    EngramWorkerArg *wa = (EngramWorkerArg *)arg;
    Dsv4Engine *e = wa->e;
    int wid = wa->wid;
    free(wa);
    uint64_t seen_gen = 0;
    for (;;) {
        pthread_mutex_lock(&e->engram_mtx);
        while (!e->engram_pool_stop && e->engram_job_gen == seen_gen) {
            pthread_cond_wait(&e->engram_cv_start, &e->engram_mtx);
        }
        if (e->engram_pool_stop) {
            pthread_mutex_unlock(&e->engram_mtx);
            break;
        }
        seen_gen = e->engram_job_gen;
        int n_jobs = e->engram_n_jobs;
        pthread_mutex_unlock(&e->engram_mtx);

        for (int j = wid; j < n_jobs; j += DSV4_ENGRAM_WORKERS) {
            dsv4_exec_engram_job(e, j);
        }

        pthread_mutex_lock(&e->engram_mtx);
        e->engram_jobs_done++;
        if (e->engram_jobs_done == DSV4_ENGRAM_WORKERS) {
            pthread_cond_signal(&e->engram_cv_done);
        }
        pthread_mutex_unlock(&e->engram_mtx);
    }
    return nullptr;
}

static void dsv4_ensure_engram_pool(Dsv4Engine *e) {
    if (e->engram_pool_init) return;
    pthread_mutex_init(&e->engram_mtx, nullptr);
    pthread_cond_init(&e->engram_cv_start, nullptr);
    pthread_cond_init(&e->engram_cv_done, nullptr);
    e->engram_pool_stop = 0;
    e->engram_job_gen = 0;
    e->engram_jobs_done = 0;
    for (int w = 0; w < DSV4_ENGRAM_WORKERS; w++) {
        EngramWorkerArg *wa = (EngramWorkerArg *)malloc(sizeof(EngramWorkerArg));
        wa->e = e; wa->wid = w;
        pthread_create(&e->engram_threads[w], nullptr, dsv4_engram_worker_fn, wa);
    }
    e->engram_pool_init = 1;
}

static void dsv4_destroy_engram_pool(Dsv4Engine *e) {
    if (!e->engram_pool_init) return;
    pthread_mutex_lock(&e->engram_mtx);
    e->engram_pool_stop = 1;
    pthread_cond_broadcast(&e->engram_cv_start);
    pthread_mutex_unlock(&e->engram_mtx);
    for (int w = 0; w < DSV4_ENGRAM_WORKERS; w++) {
        pthread_join(e->engram_threads[w], nullptr);
    }
    pthread_mutex_destroy(&e->engram_mtx);
    pthread_cond_destroy(&e->engram_cv_start);
    pthread_cond_destroy(&e->engram_cv_done);
    e->engram_pool_init = 0;
}

static void dsv4_prepare_engram_token(Dsv4Engine *e, int slot, int32_t tid, int32_t pos) {
    if (e->engram_n_layers <= 0 || e->engram_fd < 0 || !e->h_engram_rows || !e->d_engram_rows) return;
    if (slot >= 0 && slot < e->n_slots && e->slot_tok_hist[slot] && pos >= 0 && pos < e->max_ctx) {
        e->slot_tok_hist[slot][pos] = tid;
    }

    const int n_gram = e->engram_max_ngram;
    const int n_head = e->engram_n_heads;
    const int n_cols = e->engram_n_cols;
    const int hdim   = e->engram_head_dim;
    const int64_t pad = (e->engram_token_map && e->engram_pad_id >= 0 && e->engram_pad_id < e->engram_token_map_len)
                        ? (int64_t)e->engram_token_map[e->engram_pad_id] : (int64_t)e->engram_pad_id;

    auto cid = [&](int32_t t) -> int64_t {
        if (!e->engram_token_map) return (t < 0) ? -1 : (int64_t)t;
        return (t < 0 || t >= e->engram_token_map_len) ? -1 : (int64_t)e->engram_token_map[t];
    };

    uint64_t toks[8];
    int64_t c = cid(tid);
    bool blocked = (c < 0);
    toks[0] = (uint64_t)(blocked ? pad : c);
    for (int s = 1; s < n_gram; s++) {
        int32_t pt = -1;
        if (pos - s >= 0 && pos - s < e->max_ctx && slot >= 0 && slot < e->n_slots && e->slot_tok_hist[slot]) {
            pt = e->slot_tok_hist[slot][pos - s];
        }
        c = (pos - s < 0) ? -1 : cid(pt);
        blocked = blocked || (c < 0);
        toks[s] = (uint64_t)(blocked ? pad : c);
    }

    const int engram_in = n_cols * hdim;
    const size_t total_elems = (size_t)e->engram_n_layers * engram_in;
    float tmp_rows[DSV4_MAX_ENGRAM * 64 * 256];
    float *stage = (total_elems <= 32768u) ? tmp_rows : (float *)malloc(total_elems * sizeof(float));
    if (!stage) return;

    int nj = 0;
    for (int ei = 0; ei < e->engram_n_layers; ei++) {
        const uint64_t *mult   = e->engram_mult    + (size_t)ei * n_gram;
        const uint32_t *primes = e->engram_primes  + (size_t)ei * n_cols;
        const uint32_t *offs   = e->engram_offsets + (size_t)ei * n_cols;
        const int wt = e->engram_embd_wtype[ei];
        const size_t row_b = (wt == GGML_Q8_0) ? ((size_t)(hdim >> 5) * 34u)
                           : (wt == GGML_F16 || wt == GGML_BF16) ? ((size_t)hdim * 2u)
                           : ((size_t)hdim * 4u);
        float *dst_layer = stage + (size_t)ei * engram_in;

        uint64_t rolling = toks[0] * mult[0];
        for (int o = 1; o < n_gram; o++) {
            rolling ^= toks[o] * mult[o];
            for (int h = 0; h < n_head; h++) {
                const int col = (o - 1) * n_head + h;
                const uint64_t row_id = (rolling % (uint64_t)primes[col]) + (uint64_t)offs[col];
                e->engram_jobs[nj++] = {
                    (off_t)(e->engram_file_off[ei] + row_id * row_b),
                    row_b,
                    wt,
                    dst_layer + (size_t)col * hdim
                };
            }
        }
    }

    /* Dispatch all 48 NVMe preads + Q8_0 dequants in parallel across 16 persistent worker threads (QD=16) */
    dsv4_ensure_engram_pool(e);
    pthread_mutex_lock(&e->engram_mtx);
    e->engram_n_jobs = nj;
    e->engram_jobs_done = 0;
    e->engram_job_gen++;
    pthread_cond_broadcast(&e->engram_cv_start);
    while (e->engram_jobs_done < DSV4_ENGRAM_WORKERS) {
        pthread_cond_wait(&e->engram_cv_done, &e->engram_mtx);
    }
    pthread_mutex_unlock(&e->engram_mtx);

    /* Wait for prior token's stream work (e.g. prefill loop) before overwriting shared pinned h_engram_rows */
    cudaStreamSynchronize(e->stream);
    memcpy(e->h_engram_rows, stage, total_elems * sizeof(float));
    if (stage != tmp_rows) free(stage);
    cudaMemcpyAsync(
        e->d_engram_rows, e->h_engram_rows,
        total_elems * sizeof(float),
        cudaMemcpyHostToDevice, e->stream
    );
}

/* =========================== PP FP16 Activation Pack/Unpack =========================== */

__global__ void k_f32_to_fp16(const float * __restrict__ src, __half * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_fp16_to_f32(const __half * __restrict__ src, float * __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

/* =========================== 64 GB Host-Slab Prefill Streaming Helpers =========================== */

static inline int dsv4_next_host_layer(const Dsv4Engine *e, int after_il, int il_end) {
    for (int il = after_il + 1; il < il_end; ++il) {
        const Dsv4Layer &L = e->L[il];
        if (L.exp_on_host && L.ffn_gate_exps.ptr && L.ffn_up_exps.ptr && L.ffn_down_exps.ptr) {
            return il;
        }
    }
    return -1;
}

static inline void dsv4_layer_bank_sizes(
    const Dsv4Engine *e, const Dsv4Layer &L,
    size_t feat_b[3], size_t tot_b[3]
) {
    const Dsv4Tensor *ts[3] = { &L.ffn_gate_exps, &L.ffn_up_exps, &L.ffn_down_exps };
    const size_t E = (e->n_experts > 0) ? (size_t)e->n_experts : 1u;
    for (int b = 0; b < 3; ++b) {
        tot_b[b] = ts[b]->nbytes;
        if (ts[b]->wtype != GGML_LB2_BIN && (tot_b[b] % E) == 0) {
            feat_b[b] = tot_b[b] / E;
        } else {
            feat_b[b] = tot_b[b]; /* variable-layout blob (e.g. LB2_BIN) -> full-layer H2D */
        }
    }
}

static inline void dsv4_prefetch_host_layer(Dsv4Engine *e, int il, int step) {
    const Dsv4Layer &L = e->L[il];
    const void *host_ptrs[3] = { L.ffn_gate_exps.ptr, L.ffn_up_exps.ptr, L.ffn_down_exps.ptr };
    size_t feat_b[3] = { 0, 0, 0 };
    size_t tot_b[3]  = { 0, 0, 0 };
    dsv4_layer_bank_sizes(e, L, feat_b, tot_b);
    const int use_hit = (e->prefill_hit_split.initialized &&
                         e->prefill_cache_banks[0] && e->prefill_cache_banks[1] && e->prefill_cache_banks[2] &&
                         e->prefill_slot_maps[il] != nullptr &&
                         L.ffn_gate_exps.wtype != GGML_LB2_BIN &&
                         L.ffn_down_exps.wtype != GGML_LB2_BIN);
    const void *cache_ptrs[3] = { e->prefill_cache_banks[0], e->prefill_cache_banks[1], e->prefill_cache_banks[2] };
    (void)awzeal_prefill_db_prefetch_layer(
        &e->prefill_db, il, step, host_ptrs, feat_b, tot_b, e->prefill_src_uva,
        use_hit ? &e->prefill_hit_split : nullptr,
        use_hit ? cache_ptrs : nullptr,
        use_hit ? e->prefill_slot_maps[il] : nullptr,
        e->prefill_stable_slot_floor
    );
}

static inline int dsv4_stage_host_layer_fallback(
    Dsv4Engine *e, const Dsv4Layer &L, cudaStream_t st, void *out_ptrs[3]
) {
    const Dsv4Tensor *ts[3] = { &L.ffn_gate_exps, &L.ffn_up_exps, &L.ffn_down_exps };
    void       *bdst[3];
    const void *bsrc[3];
    size_t      bsz[3];
    size_t      n_batch = 0;
    for (int b = 0; b < 3; ++b) {
        size_t nb = ts[b]->nbytes;
        if (nb > e->d_host_exp_stage_cap[b]) {
            if (e->d_host_exp_stage[b]) { cudaFree(e->d_host_exp_stage[b]); e->d_host_exp_stage[b] = nullptr; }
            if (cudaMalloc(&e->d_host_exp_stage[b], nb) != cudaSuccess) {
                e->d_host_exp_stage_cap[b] = 0;
                return -1;
            }
            e->d_host_exp_stage_cap[b] = nb;
        }
        out_ptrs[b] = e->d_host_exp_stage[b];
        if (nb >= AWZEAL_BATCH_MEMCPY_MIN_BYTES) {
            bdst[n_batch] = e->d_host_exp_stage[b];
            bsrc[n_batch] = ts[b]->ptr;
            bsz[n_batch]  = nb;
            ++n_batch;
        } else if (nb > 0) {
            cudaMemcpyAsync(e->d_host_exp_stage[b], ts[b]->ptr, nb, cudaMemcpyHostToDevice, st);
        }
    }
    if (n_batch > 0) {
        awzeal_batch_memcpy_async(bdst, bsrc, bsz, n_batch, st);
    }
    return 0;
}

/* =========================== Core Single-Token Forward Pass =========================== */

static void dsv4_launch_forward_b1(Dsv4Engine *e, int slot, int compute_logits) {
    cudaStream_t st = e->stream;
    const int n_embd = e->n_embd;
    const int hc = e->hc_mult;
    const int hc_dim = hc * n_embd;
    const int hc_mix_dim = (2 + hc) * hc;
    const int n_head = e->n_head;
    const int hd = e->n_head_dim;
    const int n_rot = e->n_rot;
    const int top_k = e->n_expert_used;
    const int n_ff = e->n_ff_exp;
    const int n_ff_sh = e->n_ff_exp * e->n_expert_shared;
    const float kq_scale = 1.0f / sqrtf((float)hd);
    const float yarn_freq_scale = (e->yarn_factor > 0.0f) ? (1.0f / e->yarn_factor) : 1.0f;

    const int il_start  = e->pp_enabled ? e->pp_layer_start : 0;
    const int il_end    = e->pp_enabled ? e->pp_layer_end   : e->n_layer;
    const int has_embed = e->pp_enabled ? e->pp_has_embed   : 1;
    const int has_head  = e->pp_enabled ? e->pp_has_head    : 1;

    const int use_prefill_stream = (e->has_host_exps && e->prefill_stream_enabled && e->prefill_db.initialized);
    int host_step = 0;
    if (use_prefill_stream) {
        int first_host = dsv4_next_host_layer(e, il_start - 1, il_end);
        if (first_host >= 0) {
            awzeal_prefill_db_begin(&e->prefill_db, st);
            dsv4_prefetch_host_layer(e, first_host, 0);
        }
    }

    /* 1. Embed token -> H0 [hc, n_embd] (only on stage 0 / single-node) */
    if (has_embed) {
        k_dsv4_embed_hc<<<(n_embd + 255) / 256, 256, 0, st>>>(
            e->tok_embd.ptr, e->tok_embd.wtype, e->d_tok_id, e->d_H0, n_embd, hc
        );
    }

    float *H_cur = e->d_H0;
    float *H_nxt = e->d_H1;

    /* 2. Transformer layers [il_start .. il_end) */
    for (int il = il_start; il < il_end; il++) {
        const Dsv4Layer &L = e->L[il];

        /* --- 0. DeepSeek-V4.1 Engram Memory Injection (layers 1 & 14) --- */
        int ei = e->engram_layer_idx[il];
        if (ei >= 0 && L.engram_kv.ptr != nullptr && e->d_engram_rows != nullptr && e->d_engram_kv != nullptr) {
            const int engram_in = e->engram_n_cols * e->engram_head_dim;
            const int kv_out = (hc + 1) * n_embd;
            const float *rows_ptr = e->d_engram_rows + (size_t)ei * engram_in;
            k_gemv_any<<<(kv_out + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.engram_kv.ptr, L.engram_kv.wtype, rows_ptr, e->d_engram_kv, kv_out, engram_in, 1.0f
            );
            k_dsv4_engram_apply<<<hc, 256, 0, st>>>(
                H_cur, e->d_engram_kv, e->d_engram_kv + (size_t)hc * n_embd,
                (const float *)L.engram_gate.ptr,
                (const float *)L.engram_q.ptr,
                (const float *)L.engram_k.ptr,
                n_embd, e->rms_eps
            );
        }

        const int ratio = L.compress_ratio;
        const bool comp_rope = (L.orig_compress_ratio != 0);
        const float fb = comp_rope ? e->compress_rope_base : e->rope_freq_base;
        const float fs = comp_rope ? yarn_freq_scale : 1.0f;
        const float ef = comp_rope ? 1.0f : 0.0f;
        const int   co = comp_rope ? e->yarn_orig_ctx : 0;
        const float bf = comp_rope ? e->yarn_beta_fast : 0.0f;
        const float bs = comp_rope ? e->yarn_beta_slow : 0.0f;

        /* --- A. Attention Hyper-Connection Pre --- */
        k_rmsnorm<<<1, 256, 0, st>>>(H_cur, nullptr, e->d_flat_norm, hc_dim, e->rms_eps);
        k_gemv_any<<<(hc_mix_dim + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.hc_attn_fn.ptr, L.hc_attn_fn.wtype, e->d_flat_norm, e->d_hc_mixes, hc_mix_dim, hc_dim, 1.0f
        );
        k_hc_sinkhorn<<<1, 32, 0, st>>>(
            e->d_hc_mixes, (const float *)L.hc_attn_scale.ptr, (const float *)L.hc_attn_base.ptr,
            e->d_hc_pre, e->d_hc_post, e->d_hc_comb, hc, e->hc_sinkhorn_iters, e->hc_eps
        );
        if (e->is_v41) {
            if (il == 0) {
                cudaMemcpyAsync(e->d_cur, H_cur, (size_t)n_embd * sizeof(float), cudaMemcpyDeviceToDevice, st);
            } else {
                k_hc_pre_apply<<<(n_embd + 255) / 256, 256, 0, st>>>(H_cur, e->d_hc_pre_prev, e->d_cur, n_embd, hc);
            }
        } else {
            k_hc_pre_apply<<<(n_embd + 255) / 256, 256, 0, st>>>(H_cur, e->d_hc_pre, e->d_cur, n_embd, hc);
        }

        /* --- B. Attention Norm --- */
        k_rmsnorm<<<1, 256, 0, st>>>(e->d_cur, (const float *)L.attn_norm.ptr, e->d_norm, n_embd, e->rms_eps);

        /* --- C. Q & KV Projections + RoPE --- */
        k_gemv_any<<<(e->q_lora_rank + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.wq_a.ptr, L.wq_a.wtype, e->d_norm, e->d_qr, e->q_lora_rank, n_embd, 1.0f
        );
        k_rmsnorm<<<1, 256, 0, st>>>(e->d_qr, (const float *)L.attn_q_a_norm.ptr, e->d_qr, e->q_lora_rank, e->rms_eps);
        k_gemv_any<<<(n_head * hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.wq_b.ptr, L.wq_b.wtype, e->d_qr, e->d_q, n_head * hd, e->q_lora_rank, 1.0f
        );
        if (e->has_q_rms_norm && !e->is_v41) {
            k_rmsnorm<<<n_head, 256, 0, st>>>(e->d_q, nullptr, e->d_q, hd, e->rms_eps);
        }
        k_rope_norm_offset<true><<<n_head, n_rot / 2, 0, st>>>(
            e->d_q, e->d_pos, n_head, hd, n_rot, fb, fs, ef, co, bf, bs
        );

        k_gemv_any<<<(hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.wkv.ptr, L.wkv.wtype, e->d_norm, e->d_kv, hd, n_embd, 1.0f
        );
        k_rmsnorm<<<1, 256, 0, st>>>(e->d_kv, (const float *)L.attn_kv_a_norm.ptr, e->d_kv, hd, e->rms_eps);
        k_rope_norm_offset<true><<<1, n_rot / 2, 0, st>>>(
            e->d_kv, e->d_pos, 1, hd, n_rot, fb, fs, ef, co, bf, bs
        );

        /* Store raw KV */
        const int raw_is_swa = (e->is_v41 || ratio != 0) ? 1 : 0;
        __half *raw_k_ptr = nullptr;
        if (!raw_is_swa) {
            raw_k_ptr = e->d_full_k + ((size_t)slot * e->n_full_layers + L.kv_slot_idx) * e->max_ctx * hd;
            k_store_raw_kv<<<(hd + 255) / 256, 256, 0, st>>>(e->d_kv, raw_k_ptr, e->d_pos, hd, 0);
        } else {
            raw_k_ptr = e->d_swa_k + ((size_t)slot * e->n_swa_layers + L.swa_slot_idx) * e->n_swa * hd;
            k_store_raw_kv<<<(hd + 255) / 256, 256, 0, st>>>(e->d_kv, raw_k_ptr, e->d_pos, hd, e->n_swa);
        }

        /* --- D. Compressor Update & Finalize --- */
        __half *comp_k_ptr = nullptr;
        int32_t *topk_ptr = nullptr;
        if (e->is_v41) {
            if (ratio > 0 && L.v41_kv_src_pool_idx >= 0) {
                const int lid_d = e->indexer_head_size;
                const size_t pool_off = (size_t)slot * e->n_v41_kv_sources + L.v41_kv_src_pool_idx;
                comp_k_ptr = e->d_v41_comp_k + pool_off * e->v41_max_comp_len * hd;
                __half *v41_idx_k = e->d_v41_index_k + pool_off * e->v41_max_comp_len * lid_d;

                if (L.v41_is_kv_source) {
                    if (ratio == 1) {
                        k_gemv_any<<<(hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                            L.attn_comp_wkv.ptr, L.attn_comp_wkv.wtype, e->d_norm, e->d_v41_latent, hd, n_embd, 1.0f
                        );
                        k_rmsnorm<<<1, 256, 0, st>>>(
                            e->d_v41_latent, (const float *)L.attn_comp_norm.ptr, e->d_v41_latent, hd, e->rms_eps
                        );
                    } else {
                        size_t st_idx = (size_t)slot * e->n_v41_st_sources + L.v41_st_pool_idx;
                        float *st_kv = e->d_v41_st_kv + st_idx * e->v41_max_ratio * hd;
                        float *st_sc = e->d_v41_st_sc + st_idx * e->v41_max_ratio * hd;
                        k_gemv_any<<<(hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                            L.attn_comp_wkv.ptr, L.attn_comp_wkv.wtype, e->d_norm, e->d_comp_kv, hd, n_embd, 1.0f
                        );
                        k_gemv_any<<<(hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                            L.attn_comp_wgate.ptr, L.attn_comp_wgate.wtype, e->d_norm, e->d_comp_sc, hd, n_embd, 1.0f
                        );
                        k_v41_comp_store_and_pool<<<1, 512, 0, st>>>(
                            e->d_comp_kv, e->d_comp_sc, st_kv, st_sc, (const float *)L.attn_comp_norm.ptr,
                            e->d_v41_latent, e->d_pos, hd, ratio, e->rms_eps
                        );
                    }
                    /* Derive Indexer key from PRE-RoPE latent, then RoPE + store both index_k and comp_k */
                    if (L.indexer_attn_k.ptr != nullptr && L.indexer_k_norm.ptr != nullptr) {
                        k_gemv_any<<<(lid_d + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                            L.indexer_attn_k.ptr, L.indexer_attn_k.wtype, e->d_v41_latent, e->d_v41_ik_tmp, lid_d, hd, 1.0f
                        );
                        k_v41_norm_rope_store<<<1, 128, 0, st>>>(
                            e->d_v41_ik_tmp, (const float *)L.indexer_k_norm.ptr, v41_idx_k, e->d_pos,
                            lid_d, n_rot, ratio, fb, fs, ef, co, bf, bs, e->rms_eps
                        );
                    }
                    k_v41_rope_store<<<1, 512, 0, st>>>(
                        e->d_v41_latent, comp_k_ptr, e->d_pos, hd, n_rot, ratio, fb, fs, ef, co, bf, bs
                    );
                }

                if (L.v41_is_index_source) {
                    const int n_ih = e->indexer_n_head;
                    k_gemv_any<<<(n_ih * lid_d + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                        L.indexer_attn_q_b.ptr, L.indexer_attn_q_b.wtype, e->d_qr, e->d_iq, n_ih * lid_d, e->q_lora_rank, 1.0f
                    );
                    k_rope_norm_offset<true><<<n_ih, n_rot / 2, 0, st>>>(
                        e->d_iq, e->d_pos, n_ih, lid_d, n_rot, fb, fs, ef, co, bf, bs
                    );
                    float iw_scale = 1.0f / sqrtf((float)(n_ih * lid_d));
                    k_gemv_any<<<(n_ih + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                        L.indexer_proj.ptr, L.indexer_proj.wtype, e->d_norm, e->d_iw, n_ih, n_embd, iw_scale
                    );
                    uint8_t *slot_cand = e->d_v41_cand_mask + (size_t)slot * e->v41_max_comp_len;
                    const uint8_t *use_cand = L.v41_uses_candidates ? slot_cand : nullptr;
                    int max_b = e->max_ctx / ratio;
                    if (max_b < 1) max_b = 1;
                    k_lid_score<<<max_b, 128, 0, st>>>(
                        e->d_iq, e->d_iw, v41_idx_k, use_cand, e->d_lid_scores, e->d_pos, n_ih, lid_d, ratio
                    );
                    if (L.v41_is_candidate_source) {
                        k_v41_select_candidates<<<1, 256, 0, st>>>(
                            e->d_lid_scores, e->d_v41_cand_blk_scores, slot_cand, e->d_pos,
                            ratio, e->v41_cand_topk_blocks, e->v41_cand_block_size
                        );
                    }
                    k_lid_topk<<<1, 256, 0, st>>>(e->d_lid_scores, e->d_lid_topk, e->d_pos, ratio, e->indexer_top_k);
                }
                topk_ptr = e->d_lid_topk;
            }
        } else if (ratio == 4) {
            size_t c_idx = (size_t)slot * e->n_csa_layers + L.kv_slot_idx;
            float *csa_skv = e->d_csa_st_kv + c_idx * 8 * (2 * hd);
            float *csa_ssc = e->d_csa_st_sc + c_idx * 8 * (2 * hd);
            comp_k_ptr     = e->d_csa_k     + c_idx * e->max_csa_blocks * hd;

            k_gemv_any<<<(2 * hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.attn_comp_wkv.ptr, L.attn_comp_wkv.wtype, e->d_norm, e->d_comp_kv, 2 * hd, n_embd, 1.0f
            );
            k_gemv_any<<<(2 * hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.attn_comp_wgate.ptr, L.attn_comp_wgate.wtype, e->d_norm, e->d_comp_sc, 2 * hd, n_embd, 1.0f
            );
            k_store_comp_state<<<(2 * hd + 255) / 256, 256, 0, st>>>(
                e->d_comp_kv, e->d_comp_sc, (const float *)L.attn_comp_ape.ptr, csa_skv, csa_ssc, e->d_pos, 2 * hd, 4, 8
            );
            k_finalize_overlap_comp<<<1, 512, 0, st>>>(
                csa_skv, csa_ssc, (const float *)L.attn_comp_norm.ptr, comp_k_ptr, e->d_pos,
                hd, n_rot, fb, fs, ef, co, bf, bs, e->rms_eps
            );

            /* LID compressor */
            int lid_d = e->indexer_head_size;
            float *lid_skv = e->d_lid_st_kv + c_idx * 8 * (2 * lid_d);
            float *lid_ssc = e->d_lid_st_sc + c_idx * 8 * (2 * lid_d);
            __half *lid_k  = e->d_lid_k     + c_idx * e->max_csa_blocks * lid_d;

            k_gemv_any<<<(2 * lid_d + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.indexer_comp_wkv.ptr, L.indexer_comp_wkv.wtype, e->d_norm, e->d_comp_kv, 2 * lid_d, n_embd, 1.0f
            );
            k_gemv_any<<<(2 * lid_d + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.indexer_comp_wgate.ptr, L.indexer_comp_wgate.wtype, e->d_norm, e->d_comp_sc, 2 * lid_d, n_embd, 1.0f
            );
            k_store_comp_state<<<(2 * lid_d + 255) / 256, 256, 0, st>>>(
                e->d_comp_kv, e->d_comp_sc, (const float *)L.indexer_comp_ape.ptr, lid_skv, lid_ssc, e->d_pos, 2 * lid_d, 4, 8
            );
            k_finalize_overlap_comp<<<1, 128, 0, st>>>(
                lid_skv, lid_ssc, (const float *)L.indexer_comp_norm.ptr, lid_k, e->d_pos,
                lid_d, n_rot, fb, fs, ef, co, bf, bs, e->rms_eps
            );

            /* Lightning Indexer Query & Weights & Top-K */
            int n_ih = e->indexer_n_head;
            k_gemv_any<<<(n_ih * lid_d + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.indexer_attn_q_b.ptr, L.indexer_attn_q_b.wtype, e->d_qr, e->d_iq, n_ih * lid_d, e->q_lora_rank, 1.0f
            );
            k_rope_norm_offset<true><<<n_ih, n_rot / 2, 0, st>>>(
                e->d_iq, e->d_pos, n_ih, lid_d, n_rot, fb, fs, ef, co, bf, bs
            );
            float iw_scale = 1.0f / sqrtf((float)(n_ih * lid_d));
            k_gemv_any<<<(n_ih + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.indexer_proj.ptr, L.indexer_proj.wtype, e->d_norm, e->d_iw, n_ih, n_embd, iw_scale
            );
            k_lid_score<<<e->max_csa_blocks, 128, 0, st>>>(
                e->d_iq, e->d_iw, lid_k, nullptr, e->d_lid_scores, e->d_pos, n_ih, lid_d, 4
            );
            k_lid_topk<<<1, 256, 0, st>>>(e->d_lid_scores, e->d_lid_topk, e->d_pos, 4, e->indexer_top_k);
            topk_ptr = e->d_lid_topk;
        } else if (ratio == 128) {
            size_t h_idx = (size_t)slot * e->n_hca_layers + L.kv_slot_idx;
            float *hca_skv = e->d_hca_st_kv + h_idx * 128 * hd;
            float *hca_ssc = e->d_hca_st_sc + h_idx * 128 * hd;
            comp_k_ptr     = e->d_hca_k     + h_idx * e->max_hca_blocks * hd;

            k_gemv_any<<<(hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.attn_comp_wkv.ptr, L.attn_comp_wkv.wtype, e->d_norm, e->d_comp_kv, hd, n_embd, 1.0f
            );
            k_gemv_any<<<(hd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                L.attn_comp_wgate.ptr, L.attn_comp_wgate.wtype, e->d_norm, e->d_comp_sc, hd, n_embd, 1.0f
            );
            k_store_comp_state<<<(hd + 255) / 256, 256, 0, st>>>(
                e->d_comp_kv, e->d_comp_sc, (const float *)L.attn_comp_ape.ptr, hca_skv, hca_ssc, e->d_pos, hd, 128, 128
            );
            k_finalize_hca_comp<<<1, 512, 0, st>>>(
                hca_skv, hca_ssc, (const float *)L.attn_comp_norm.ptr, comp_k_ptr, e->d_pos,
                hd, n_rot, fb, fs, ef, co, bf, bs, e->rms_eps
            );
        }

        /* --- E. Flash MQA Attention + Sinks --- */
        k_dsv4_attn_decode<<<n_head, 256, 0, st>>>(
            e->d_q, raw_k_ptr, comp_k_ptr, topk_ptr, (const float *)L.attn_sinks.ptr,
            e->d_attn_out, e->d_pos, hd, e->n_swa, raw_is_swa, ratio, e->indexer_top_k, kq_scale
        );

        /* --- F. De-RoPE + Grouped Output Projection --- */
        k_rope_norm_offset<false><<<n_head, n_rot / 2, 0, st>>>(
            e->d_attn_out, e->d_pos, n_head, hd, n_rot, fb, fs, ef, co, bf, bs
        );
        int o_group_dim = (n_head / e->o_groups) * hd;
        dim3 g_woa((e->o_lora_rank + WARPS_PER_BLK - 1) / WARPS_PER_BLK, e->o_groups);
        k_gemv_grouped<<<g_woa, WARPS_PER_BLK * 32, 0, st>>>(
            L.wo_a.ptr, L.wo_a.wtype, e->d_attn_out, e->d_oa, e->o_groups, e->o_lora_rank, o_group_dim
        );
        k_gemv_any<<<(n_embd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.wo_b.ptr, L.wo_b.wtype, e->d_oa, e->d_cur, n_embd, e->o_groups * e->o_lora_rank, 1.0f
        );

        /* --- G. Attention Hyper-Connection Post --- */
        k_hc_post_apply<<<(n_embd + 255) / 256, 256, 0, st>>>(
            e->d_cur, H_cur, e->d_hc_post, e->d_hc_comb, H_nxt, n_embd, hc
        );
        float *tmpH = H_cur; H_cur = H_nxt; H_nxt = tmpH;

        /* --- H. FFN Hyper-Connection Pre + FFN Norm --- */
        k_rmsnorm<<<1, 256, 0, st>>>(H_cur, nullptr, e->d_flat_norm, hc_dim, e->rms_eps);
        k_gemv_any<<<(hc_mix_dim + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.hc_ffn_fn.ptr, L.hc_ffn_fn.wtype, e->d_flat_norm, e->d_hc_mixes, hc_mix_dim, hc_dim, 1.0f
        );
        if (e->is_v41) {
            /* Single-pass lagged mHC: store ffn_mix.pre in d_hc_pre_prev, collapse FFN with attn_mix.pre (d_hc_pre) */
            k_hc_sinkhorn<<<1, 32, 0, st>>>(
                e->d_hc_mixes, (const float *)L.hc_ffn_scale.ptr, (const float *)L.hc_ffn_base.ptr,
                e->d_hc_pre_prev, e->d_hc_post, e->d_hc_comb, hc, e->hc_sinkhorn_iters, e->hc_eps
            );
            k_hc_pre_apply<<<(n_embd + 255) / 256, 256, 0, st>>>(H_cur, e->d_hc_pre, e->d_cur, n_embd, hc);
        } else {
            k_hc_sinkhorn<<<1, 32, 0, st>>>(
                e->d_hc_mixes, (const float *)L.hc_ffn_scale.ptr, (const float *)L.hc_ffn_base.ptr,
                e->d_hc_pre, e->d_hc_post, e->d_hc_comb, hc, e->hc_sinkhorn_iters, e->hc_eps
            );
            k_hc_pre_apply<<<(n_embd + 255) / 256, 256, 0, st>>>(H_cur, e->d_hc_pre, e->d_cur, n_embd, hc);
        }
        k_rmsnorm<<<1, 256, 0, st>>>(e->d_cur, (const float *)L.ffn_norm.ptr, e->d_norm, n_embd, e->rms_eps);

        /* --- I. Routed MoE + Shared Expert --- */
        void *moe_gate_ptr = L.ffn_gate_exps.ptr;
        void *moe_up_ptr   = L.ffn_up_exps.ptr;
        void *moe_down_ptr = L.ffn_down_exps.ptr;
        int   used_db_layer = 0;
        if (L.exp_on_host) {
            if (use_prefill_stream) {
                void *staged_banks[AWZEAL_PREFILL_MAX_BANKS] = {};
                if (awzeal_prefill_db_wait_layer(&e->prefill_db, il, host_step, staged_banks) == cudaSuccess) {
                    moe_gate_ptr = staged_banks[0];
                    moe_up_ptr   = staged_banks[1];
                    moe_down_ptr = staged_banks[2];
                    used_db_layer = 1;
                    int next_host = dsv4_next_host_layer(e, il, il_end);
                    if (next_host >= 0) {
                        dsv4_prefetch_host_layer(e, next_host, host_step + 1);
                    }
                }
            }
            if (!used_db_layer) {
                void *fb_ptrs[3] = { nullptr, nullptr, nullptr };
                if (dsv4_stage_host_layer_fallback(e, L, st, fb_ptrs) == 0) {
                    moe_gate_ptr = fb_ptrs[0];
                    moe_up_ptr   = fb_ptrs[1];
                    moe_down_ptr = fb_ptrs[2];
                }
            }
        }

        k_gemv_any<<<(e->n_experts + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.ffn_gate_inp.ptr, L.ffn_gate_inp.wtype, e->d_norm, e->d_router_logits, e->n_experts, n_embd, 1.0f
        );
        const int32_t *tid2eid = (il < e->hash_layer_count) ? (const int32_t *)L.ffn_gate_tid2eid.ptr : nullptr;
        const float   *probs_b = (il < e->hash_layer_count) ? nullptr : (const float *)L.exp_probs_b.ptr;
        const uint8_t *lb2_g = (L.ffn_gate_exps.wtype == GGML_LB2_BIN) ? (const uint8_t *)moe_gate_ptr : nullptr;
        const uint8_t *lb2_u = (L.ffn_up_exps.wtype   == GGML_LB2_BIN) ? (const uint8_t *)moe_up_ptr   : nullptr;
        const uint8_t *lb2_d = (L.ffn_down_exps.wtype == GGML_LB2_BIN) ? (const uint8_t *)moe_down_ptr : nullptr;
        k_dsv4_moe_route<<<1, 256, 0, st>>>(
            e->d_router_logits, probs_b, tid2eid, e->d_tok_id,
            e->d_eids, e->d_eweights, lb2_g, lb2_u, lb2_d, e->n_experts, top_k,
            e->expert_weights_norm, e->expert_weights_scale, e->is_v41
        );

        int et_g = L.ffn_gate_exps.wtype;
        int et_d = L.ffn_down_exps.wtype;
        if (et_g == GGML_PTQ1_0) {
            k_quant_act32_f32<<<((n_embd >> 5) + 7) / 8, 256, 0, st>>>(
                e->d_norm, n_embd, 1, e->d_aq_cur, e->d_ad_cur
            );
            dim3 g_gu((n_ff + PTQ1_WARPS - 1) / PTQ1_WARPS, top_k);
            k_moe_gate_up_ptq1<<<g_gu, PTQ1_THREADS, 0, st>>>(
                (const uint32_t *)moe_gate_ptr, (const uint32_t *)moe_up_ptr,
                e->d_ad_cur, (const uint4 *)e->d_aq_cur, e->d_eids, e->d_moe_act,
                n_embd, n_ff, L.swiglu_clamp_exp
            );
        } else if (et_g == GGML_LB2_BIN) {
            k_quant_act32_f32<<<((n_embd >> 5) + 7) / 8, 256, 0, st>>>(
                e->d_norm, n_embd, 1, e->d_aq_cur, e->d_ad_cur
            );
            if (e->lb2_r_max > 0) {
                dim3 g_vt((e->lb2_r_max + LB2_WARPS - 1) / LB2_WARPS, top_k);
                k_lb2_v3_vt<<<g_vt, LB2_THREADS, 0, st>>>(
                    (const uint8_t *)moe_gate_ptr, e->d_norm, e->d_eids, e->d_lb2_zg, 0, n_embd, e->lb2_r_max
                );
                k_lb2_v3_vt<<<g_vt, LB2_THREADS, 0, st>>>(
                    (const uint8_t *)moe_up_ptr, e->d_norm, e->d_eids, e->d_lb2_zu, 0, n_embd, e->lb2_r_max
                );
            }
            dim3 g_gu((n_ff + LB2_WARPS - 1) / LB2_WARPS, top_k);
            k_moe_gate_up_lb2<<<g_gu, LB2_THREADS, 0, st>>>(
                (const uint8_t *)moe_gate_ptr, (const uint8_t *)moe_up_ptr,
                e->d_lb2_zg, e->d_lb2_zu, e->d_ad_cur, (const uint4 *)e->d_aq_cur,
                e->d_eids, e->d_moe_act, n_embd, n_ff, e->lb2_r_max, L.swiglu_clamp_exp
            );
        } else {
            dim3 g_gu((n_ff + WARPS_PER_BLK - 1) / WARPS_PER_BLK, top_k);
            k_moe_gate_up_any<<<g_gu, WARPS_PER_BLK * 32, 0, st>>>(
                moe_gate_ptr, et_g, moe_up_ptr, L.ffn_up_exps.wtype,
                e->d_norm, e->d_eids, e->d_moe_act, n_embd, n_ff, L.swiglu_clamp_exp
            );
        }

        if (et_d == GGML_PTQ1_0) {
            dim3 g_q(((n_ff >> 5) + 7) / 8, top_k);
            k_quant_act32_f32<<<g_q, 256, 0, st>>>(e->d_moe_act, n_ff, top_k, e->d_aq_exp, e->d_ad_exp);
            k_moe_down_ptq1<<<(n_embd + PTQ1_WARPS - 1) / PTQ1_WARPS, PTQ1_THREADS, 0, st>>>(
                (const uint32_t *)moe_down_ptr, e->d_ad_exp, (const uint4 *)e->d_aq_exp,
                e->d_eids, e->d_eweights, e->d_cur, n_ff, n_embd, top_k
            );
        } else if (et_d == GGML_LB2_BIN) {
            dim3 g_q(((n_ff >> 5) + 7) / 8, top_k);
            k_quant_act32_f32<<<g_q, 256, 0, st>>>(e->d_moe_act, n_ff, top_k, e->d_aq_exp, e->d_ad_exp);
            if (e->lb2_r_max > 0) {
                dim3 g_vt((e->lb2_r_max + LB2_WARPS - 1) / LB2_WARPS, top_k);
                k_lb2_v3_vt<<<g_vt, LB2_THREADS, 0, st>>>(
                    (const uint8_t *)moe_down_ptr, e->d_moe_act, e->d_eids, e->d_lb2_zd, 1, n_ff, e->lb2_r_max
                );
            }
            k_moe_down_lb2<<<(n_embd + LB2_WARPS - 1) / LB2_WARPS, LB2_THREADS, 0, st>>>(
                (const uint8_t *)moe_down_ptr, e->d_lb2_zd, e->d_ad_exp, (const uint4 *)e->d_aq_exp,
                e->d_eids, e->d_eweights, e->d_cur, n_ff, n_embd, top_k, e->lb2_r_max
            );
        } else {
            k_moe_down_any<<<(n_embd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                moe_down_ptr, et_d, e->d_moe_act, e->d_eids, e->d_eweights, e->d_cur, n_ff, n_embd, top_k
            );
        }

        if (used_db_layer) {
            awzeal_prefill_db_release_layer(&e->prefill_db, il, host_step);
            ++host_step;
        }

        /* Shared expert */
        k_shexp_gate_up<<<(n_ff_sh + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.ffn_gate_shexp.ptr, L.ffn_gate_shexp.wtype,
            L.ffn_up_shexp.ptr,   L.ffn_up_shexp.wtype,
            e->d_norm, e->d_sh_act, n_embd, n_ff_sh, L.swiglu_clamp_shexp
        );
        k_shexp_down_add<<<(n_embd + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            L.ffn_down_shexp.ptr, L.ffn_down_shexp.wtype, e->d_sh_act, e->d_cur, n_ff_sh, n_embd
        );

        /* --- J. FFN Hyper-Connection Post --- */
        k_hc_post_apply<<<(n_embd + 255) / 256, 256, 0, st>>>(
            e->d_cur, H_cur, e->d_hc_post, e->d_hc_comb, H_nxt, n_embd, hc
        );
        tmpH = H_cur; H_cur = H_nxt; H_nxt = tmpH;
    }

    /* 3. Final Head (only on final stage / single-node when logits requested) */
    if (compute_logits && has_head) {
        if (e->hc_head_fn.ptr != nullptr && e->hc_head_scale.ptr != nullptr && e->hc_head_base.ptr != nullptr) {
            k_rmsnorm<<<1, 256, 0, st>>>(H_cur, nullptr, e->d_flat_norm, hc_dim, e->rms_eps);
            k_gemv_any<<<(hc + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
                e->hc_head_fn.ptr, e->hc_head_fn.wtype, e->d_flat_norm, e->d_hc_mixes, hc, hc_dim, 1.0f
            );
            k_hc_head_pre<<<1, 32, 0, st>>>(
                e->d_hc_mixes, (const float *)e->hc_head_scale.ptr, (const float *)e->hc_head_base.ptr,
                e->d_hc_pre, hc, e->hc_eps
            );
            k_hc_pre_apply<<<(n_embd + 255) / 256, 256, 0, st>>>(H_cur, e->d_hc_pre, e->d_cur, n_embd, hc);
        } else if (e->is_v41) {
            /* DeepSeek-V4.1: no hc_head; collapse final stream with last FFN's pre-mix (d_hc_pre_prev) */
            k_hc_pre_apply<<<(n_embd + 255) / 256, 256, 0, st>>>(H_cur, e->d_hc_pre_prev, e->d_cur, n_embd, hc);
        } else {
            k_hc_mean_reduce<<<(n_embd + 255) / 256, 256, 0, st>>>(H_cur, e->d_cur, n_embd, hc);
        }
        k_rmsnorm<<<1, 256, 0, st>>>(e->d_cur, (const float *)e->output_norm.ptr, e->d_norm, n_embd, e->rms_eps);
        k_gemv_any<<<(e->n_vocab + WARPS_PER_BLK - 1) / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
            e->output.ptr, e->output.wtype, e->d_norm, e->d_logits, e->n_vocab, n_embd, 1.0f
        );
        k_argmax_vocab<<<1, 256, 0, st>>>(e->d_logits, e->d_out_tok, e->n_vocab);
    }
}

/* =========================== Exported C ABI (q4_* + dsv4_*) =========================== */

extern "C" {

void dsv4_configure(
    void *handle,
    int n_layer, int n_embd, int n_vocab,
    int n_head, int n_head_dim, int n_rot,
    int q_lora_rank, int o_groups, int o_lora_rank,
    int n_swa, int n_experts, int n_expert_used, int n_ff_exp, int n_expert_shared,
    float expert_weights_scale, int expert_weights_norm,
    int hc_mult, int hc_sinkhorn_iters, float hc_eps,
    int hash_layer_count,
    float compress_rope_base, float yarn_factor, int yarn_orig_ctx,
    float yarn_beta_fast, float yarn_beta_slow,
    int indexer_n_head, int indexer_head_size, int indexer_top_k,
    int is_v41
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return;
    e->n_layer = n_layer;
    e->n_embd = n_embd;
    e->n_vocab = n_vocab;
    e->n_head = n_head;
    e->n_head_dim = n_head_dim;
    e->n_rot = n_rot;
    e->q_lora_rank = q_lora_rank;
    e->o_groups = o_groups;
    e->o_lora_rank = o_lora_rank;
    e->n_swa = n_swa;
    e->n_experts = n_experts;
    e->n_expert_used = n_expert_used;
    e->n_ff_exp = n_ff_exp;
    e->n_expert_shared = n_expert_shared;
    e->expert_weights_scale = expert_weights_scale;
    e->expert_weights_norm = expert_weights_norm;
    e->hc_mult = hc_mult;
    e->hc_sinkhorn_iters = hc_sinkhorn_iters;
    e->hc_eps = hc_eps;
    e->hash_layer_count = hash_layer_count;
    e->compress_rope_base = compress_rope_base;
    e->yarn_factor = yarn_factor;
    e->yarn_orig_ctx = yarn_orig_ctx;
    e->yarn_beta_fast = yarn_beta_fast;
    e->yarn_beta_slow = yarn_beta_slow;
    e->indexer_n_head = indexer_n_head;
    e->indexer_head_size = indexer_head_size;
    e->indexer_top_k = indexer_top_k;
    e->is_v41 = is_v41;
    e->has_q_rms_norm = is_v41 ? 0 : 1;
    if (is_v41) {
        for (int il = 0; il < DSV4_MAX_LAYERS; il++) {
            e->L[il].swiglu_clamp_exp = 0.0f;
            e->L[il].swiglu_clamp_shexp = 0.0f;
        }
    }
}

void dsv4_set_layer_arrays(
    void *handle,
    const int32_t *compress_ratios,
    const float *swiglu_clamp_exp,
    const float *swiglu_clamp_shexp,
    int count
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return;
    int n = count < DSV4_MAX_LAYERS ? count : DSV4_MAX_LAYERS;
    for (int i = 0; i < n; i++) {
        if (compress_ratios)    e->L[i].compress_ratio     = compress_ratios[i];
        if (swiglu_clamp_exp)   e->L[i].swiglu_clamp_exp   = swiglu_clamp_exp[i];
        if (swiglu_clamp_shexp) e->L[i].swiglu_clamp_shexp = swiglu_clamp_shexp[i];
    }
}

/* Optional explicit DeepSeek-V4.1 sparse-attention metadata setter (auto-inferred from loaded tensors if omitted). */
void dsv4_configure_v41_sparse(
    void *handle,
    const int32_t *kv_sources, int n_kv_sources,
    const int32_t *idx_sources, int n_idx_sources,
    int cand_source_layer, int cand_topk_blocks, int cand_block_size
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return;
    memset(e->v41_kv_sources, 0, sizeof(e->v41_kv_sources));
    memset(e->v41_idx_sources, 0, sizeof(e->v41_idx_sources));
    if (kv_sources && n_kv_sources > 0) {
        for (int i = 0; i < n_kv_sources; i++) {
            int lid = kv_sources[i];
            if (lid >= 0 && lid < DSV4_MAX_LAYERS) e->v41_kv_sources[lid] = 1;
        }
        e->v41_explicit_sparse = 1;
    }
    if (idx_sources && n_idx_sources > 0) {
        for (int i = 0; i < n_idx_sources; i++) {
            int lid = idx_sources[i];
            if (lid >= 0 && lid < DSV4_MAX_LAYERS) e->v41_idx_sources[lid] = 1;
        }
        e->v41_explicit_sparse = 1;
    }
    e->v41_cand_source_layer = cand_source_layer;
    if (cand_topk_blocks > 0) e->v41_cand_topk_blocks = cand_topk_blocks;
    if (cand_block_size > 0)  e->v41_cand_block_size  = cand_block_size;
}

int dsv4_configure_engram(
    void *handle,
    int gguf_fd,
    int n_engram_layers,
    const int32_t *layer_ids,
    const uint64_t *embd_file_offsets,
    const int32_t *embd_wtypes,
    int max_ngram_size, int n_heads, int head_dim, int pad_id,
    const uint64_t *multipliers, int n_mult,
    const uint32_t *primes, const uint32_t *offsets, int n_primes,
    const int32_t *token_map, int token_map_len
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || gguf_fd < 0 || n_engram_layers <= 0 || n_engram_layers > DSV4_MAX_ENGRAM) return -1;
    const int n_cols = (max_ngram_size >= 2) ? (max_ngram_size - 1) * n_heads : 0;
    if (n_cols <= 0 || head_dim <= 0 || n_cols > 64 || max_ngram_size > 8) return -1;
    if (n_mult < n_engram_layers * max_ngram_size || n_primes < n_engram_layers * n_cols) return -1;

    if (e->engram_fd >= 0) { close(e->engram_fd); e->engram_fd = -1; }
    e->engram_fd = dup(gguf_fd);
    if (e->engram_fd < 0) return -1;

    for (int il = 0; il < DSV4_MAX_LAYERS; il++) e->engram_layer_idx[il] = -1;
    e->engram_n_layers = n_engram_layers;
    e->engram_max_ngram = max_ngram_size;
    e->engram_n_heads = n_heads;
    e->engram_head_dim = head_dim;
    e->engram_n_cols = n_cols;
    e->engram_pad_id = pad_id;

    for (int ei = 0; ei < n_engram_layers; ei++) {
        int lid = layer_ids[ei];
        e->engram_layer_ids[ei] = lid;
        if (lid >= 0 && lid < DSV4_MAX_LAYERS) e->engram_layer_idx[lid] = ei;
        e->engram_file_off[ei] = embd_file_offsets[ei];
        e->engram_embd_wtype[ei] = embd_wtypes[ei];
    }
    memcpy(e->engram_mult, multipliers, (size_t)n_engram_layers * max_ngram_size * sizeof(uint64_t));
    memcpy(e->engram_primes, primes, (size_t)n_engram_layers * n_cols * sizeof(uint32_t));
    memcpy(e->engram_offsets, offsets, (size_t)n_engram_layers * n_cols * sizeof(uint32_t));

    if (e->engram_token_map) { free(e->engram_token_map); e->engram_token_map = nullptr; }
    if (token_map && token_map_len > 0) {
        e->engram_token_map = (int32_t *)malloc((size_t)token_map_len * sizeof(int32_t));
        if (!e->engram_token_map) return -1;
        memcpy(e->engram_token_map, token_map, (size_t)token_map_len * sizeof(int32_t));
        e->engram_token_map_len = token_map_len;
    }
    fprintf(stderr, "[awzeal-dsv4] Engram configured: %d layers (L%d%s%d), ngram=%d, heads=%d, hdim=%d, token_map=%d\n",
            n_engram_layers, layer_ids[0], n_engram_layers > 1 ? ",L" : "",
            n_engram_layers > 1 ? layer_ids[1] : -1, max_ngram_size, n_heads, head_dim, token_map_len);
    return 0;
}

void *q4_create_v2(int max_ctx, int n_slots, int max_pages, int kv_quant, float eps, float rope_base) {
    if (n_slots < 1) n_slots = 1;
    if (n_slots > DSV4_MAX_SLOTS) n_slots = DSV4_MAX_SLOTS;
    if (max_ctx < 256) max_ctx = 256;

    Dsv4Engine *e = (Dsv4Engine *)calloc(1, sizeof(Dsv4Engine));
    if (!e) return nullptr;

    /* Default hyperparameters = AitherApex-284B (DeepSeek-V4-Flash) */
    e->n_layer = 43;
    e->n_embd = 4096;
    e->n_vocab = 129280;
    e->n_head = 64;
    e->n_head_dim = 512;
    e->n_rot = 64;
    e->q_lora_rank = 1024;
    e->o_groups = 8;
    e->o_lora_rank = 1024;
    e->n_swa = 128;
    e->n_experts = 256;
    e->n_expert_used = 6;
    e->n_ff_exp = 2048;
    e->n_expert_shared = 1;
    e->expert_weights_scale = 1.5f;
    e->expert_weights_norm = 1;
    e->hc_mult = 4;
    e->hc_sinkhorn_iters = 20;
    e->hc_eps = 1e-6f;
    e->hash_layer_count = 3;
    e->rms_eps = (eps > 0.0f) ? eps : 1e-6f;
    e->rope_freq_base = (rope_base > 0.0f) ? rope_base : 10000.0f;
    e->compress_rope_base = 160000.0f;
    e->yarn_factor = 16.0f;
    e->yarn_orig_ctx = 65536;
    e->yarn_beta_fast = 32.0f;
    e->yarn_beta_slow = 1.0f;
    e->indexer_n_head = 64;
    e->indexer_head_size = 128;
    e->indexer_top_k = 512;
    e->is_v41 = 0;
    e->has_q_rms_norm = 1;
    e->v41_cand_source_layer = -1;
    e->v41_cand_topk_blocks = 2048;
    e->v41_cand_block_size = 8;
    e->lb2_r_max = 640;
    e->engram_fd = -1;
    for (int il = 0; il < DSV4_MAX_LAYERS; il++) e->engram_layer_idx[il] = -1;

    for (int il = 0; il < 43; il++) {
        e->L[il].compress_ratio = (il < 2) ? 0 : ((il % 2 == 0) ? 4 : 128);
        e->L[il].swiglu_clamp_exp = 10.0f;
        e->L[il].swiglu_clamp_shexp = 10.0f;
    }

    e->max_ctx = max_ctx;
    e->n_slots = n_slots;
    e->max_pages = max_pages > 0 ? max_pages : ((max_ctx + DSV4_PAGE_SIZE - 1) / DSV4_PAGE_SIZE);
    e->kv_quant = kv_quant;

    if (cudaStreamCreate(&e->stream) != cudaSuccess) {
        free(e);
        return nullptr;
    }
    return (void *)e;
}

void q4_destroy_v2(void *handle) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return;
    for (int s = 0; s < DSV4_MAX_SLOTS; s++) {
        if (e->graph_captured[s]) {
            cudaGraphExecDestroy(e->graph_exec[s]);
            cudaGraphDestroy(e->graph[s]);
        }
    }
    dsv4_free_tensor(e->tok_embd);
    dsv4_free_tensor(e->output_norm);
    dsv4_free_tensor(e->output);
    dsv4_free_tensor(e->hc_head_fn);
    dsv4_free_tensor(e->hc_head_base);
    dsv4_free_tensor(e->hc_head_scale);
    for (int il = 0; il < DSV4_MAX_LAYERS; il++) {
        Dsv4Layer &L = e->L[il];
        dsv4_free_tensor(L.attn_norm); dsv4_free_tensor(L.attn_sinks);
        dsv4_free_tensor(L.wq_a); dsv4_free_tensor(L.attn_q_a_norm); dsv4_free_tensor(L.wq_b);
        dsv4_free_tensor(L.wkv); dsv4_free_tensor(L.attn_kv_a_norm);
        dsv4_free_tensor(L.wo_a); dsv4_free_tensor(L.wo_b);
        dsv4_free_tensor(L.hc_attn_fn); dsv4_free_tensor(L.hc_attn_base); dsv4_free_tensor(L.hc_attn_scale);
        dsv4_free_tensor(L.hc_ffn_fn); dsv4_free_tensor(L.hc_ffn_base); dsv4_free_tensor(L.hc_ffn_scale);
        dsv4_free_tensor(L.attn_comp_wkv); dsv4_free_tensor(L.attn_comp_wgate);
        dsv4_free_tensor(L.attn_comp_ape); dsv4_free_tensor(L.attn_comp_norm);
        dsv4_free_tensor(L.indexer_proj); dsv4_free_tensor(L.indexer_attn_q_b);
        dsv4_free_tensor(L.indexer_attn_k); dsv4_free_tensor(L.indexer_k_norm);
        dsv4_free_tensor(L.indexer_comp_wkv); dsv4_free_tensor(L.indexer_comp_wgate);
        dsv4_free_tensor(L.indexer_comp_ape); dsv4_free_tensor(L.indexer_comp_norm);
        dsv4_free_tensor(L.ffn_norm); dsv4_free_tensor(L.ffn_gate_inp);
        dsv4_free_tensor(L.exp_probs_b); dsv4_free_tensor(L.ffn_gate_tid2eid);
        if (!L.exp_on_host) {
            dsv4_free_tensor(L.ffn_gate_exps); dsv4_free_tensor(L.ffn_up_exps); dsv4_free_tensor(L.ffn_down_exps);
        } else {
            L.ffn_gate_exps.ptr = L.ffn_up_exps.ptr = L.ffn_down_exps.ptr = nullptr;
            L.ffn_gate_exps.nbytes = L.ffn_up_exps.nbytes = L.ffn_down_exps.nbytes = 0;
        }
        dsv4_free_tensor(L.ffn_gate_shexp); dsv4_free_tensor(L.ffn_up_shexp); dsv4_free_tensor(L.ffn_down_shexp);
        dsv4_free_tensor(L.engram_kv); dsv4_free_tensor(L.engram_gate);
        dsv4_free_tensor(L.engram_q);  dsv4_free_tensor(L.engram_k);
    }
    if (e->d_full_k) cudaFree(e->d_full_k);
    if (e->d_swa_k) cudaFree(e->d_swa_k);
    if (e->d_csa_k) cudaFree(e->d_csa_k);
    if (e->d_lid_k) cudaFree(e->d_lid_k);
    if (e->d_hca_k) cudaFree(e->d_hca_k);
    if (e->d_v41_comp_k) cudaFree(e->d_v41_comp_k);
    if (e->d_v41_index_k) cudaFree(e->d_v41_index_k);
    if (e->d_csa_st_kv) cudaFree(e->d_csa_st_kv);
    if (e->d_csa_st_sc) cudaFree(e->d_csa_st_sc);
    if (e->d_lid_st_kv) cudaFree(e->d_lid_st_kv);
    if (e->d_lid_st_sc) cudaFree(e->d_lid_st_sc);
    if (e->d_hca_st_kv) cudaFree(e->d_hca_st_kv);
    if (e->d_hca_st_sc) cudaFree(e->d_hca_st_sc);
    if (e->d_v41_st_kv) cudaFree(e->d_v41_st_kv);
    if (e->d_v41_st_sc) cudaFree(e->d_v41_st_sc);
    if (e->d_v41_latent) cudaFree(e->d_v41_latent);
    if (e->d_v41_ik_tmp) cudaFree(e->d_v41_ik_tmp);
    if (e->d_v41_cand_mask) cudaFree(e->d_v41_cand_mask);
    if (e->d_v41_cand_blk_scores) cudaFree(e->d_v41_cand_blk_scores);
    if (e->d_H0) cudaFree(e->d_H0);
    if (e->d_H1) cudaFree(e->d_H1);
    if (e->d_flat_norm) cudaFree(e->d_flat_norm);
    if (e->d_hc_mixes) cudaFree(e->d_hc_mixes);
    if (e->d_hc_pre) cudaFree(e->d_hc_pre);
    if (e->d_hc_pre_prev) cudaFree(e->d_hc_pre_prev);
    if (e->d_hc_post) cudaFree(e->d_hc_post);
    if (e->d_hc_comb) cudaFree(e->d_hc_comb);
    if (e->d_cur) cudaFree(e->d_cur);
    if (e->d_norm) cudaFree(e->d_norm);
    if (e->d_qr) cudaFree(e->d_qr);
    if (e->d_q) cudaFree(e->d_q);
    if (e->d_kv) cudaFree(e->d_kv);
    if (e->d_comp_kv) cudaFree(e->d_comp_kv);
    if (e->d_comp_sc) cudaFree(e->d_comp_sc);
    if (e->d_iq) cudaFree(e->d_iq);
    if (e->d_iw) cudaFree(e->d_iw);
    if (e->d_lid_scores) cudaFree(e->d_lid_scores);
    if (e->d_lid_topk) cudaFree(e->d_lid_topk);
    if (e->d_attn_out) cudaFree(e->d_attn_out);
    if (e->d_oa) cudaFree(e->d_oa);
    if (e->d_router_logits) cudaFree(e->d_router_logits);
    if (e->d_eids) cudaFree(e->d_eids);
    if (e->d_eweights) cudaFree(e->d_eweights);
    if (e->d_aq_cur) cudaFree(e->d_aq_cur);
    if (e->d_ad_cur) cudaFree(e->d_ad_cur);
    if (e->d_moe_act) cudaFree(e->d_moe_act);
    if (e->d_aq_exp) cudaFree(e->d_aq_exp);
    if (e->d_ad_exp) cudaFree(e->d_ad_exp);
    if (e->d_sh_act) cudaFree(e->d_sh_act);
    if (e->d_lb2_zg) cudaFree(e->d_lb2_zg);
    if (e->d_lb2_zu) cudaFree(e->d_lb2_zu);
    if (e->d_lb2_zd) cudaFree(e->d_lb2_zd);
    if (e->d_logits) cudaFree(e->d_logits);
    if (e->d_tok_id) cudaFree(e->d_tok_id);
    if (e->d_pos) cudaFree(e->d_pos);
    if (e->d_out_tok) cudaFree(e->d_out_tok);
    if (e->d_pp_h16)  cudaFree(e->d_pp_h16);
    if (e->h_out_tok) cudaFreeHost(e->h_out_tok);
    if (e->d_engram_rows) cudaFree(e->d_engram_rows);
    if (e->d_engram_kv) cudaFree(e->d_engram_kv);
    if (e->h_engram_rows) cudaFreeHost(e->h_engram_rows);
    if (e->engram_token_map) free(e->engram_token_map);
    dsv4_destroy_engram_pool(e);
    if (e->engram_fd >= 0) close(e->engram_fd);
    for (int s = 0; s < DSV4_MAX_SLOTS; s++) {
        if (e->slot_tok_hist[s]) free(e->slot_tok_hist[s]);
    }
    awzeal_prefill_db_destroy(&e->prefill_db);
    awzeal_hit_d2d_destroy(&e->prefill_hit_split);
    for (int b = 0; b < 3; ++b) {
        if (e->d_host_exp_stage[b]) { cudaFree(e->d_host_exp_stage[b]); e->d_host_exp_stage[b] = nullptr; }
    }
    if (e->stream) cudaStreamDestroy(e->stream);
    free(e);
}

int q4_load_global(void *handle, const char *name, const void *host_ptr, size_t nbytes, int wtype) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || !name) return -1;
    if (strcmp(name, "token_embd.weight") == 0)      return dsv4_upload_tensor(e, e->tok_embd,      host_ptr, nbytes, wtype);
    if (strcmp(name, "output_norm.weight") == 0)     return dsv4_upload_tensor(e, e->output_norm,   host_ptr, nbytes, wtype);
    if (strcmp(name, "output.weight") == 0)          return dsv4_upload_tensor(e, e->output,        host_ptr, nbytes, wtype);
    if (strcmp(name, "output_hc_fn.weight") == 0)    return dsv4_upload_tensor(e, e->hc_head_fn,    host_ptr, nbytes, wtype);
    if (strcmp(name, "output_hc_base.weight") == 0)  return dsv4_upload_tensor(e, e->hc_head_base,  host_ptr, nbytes, wtype);
    if (strcmp(name, "output_hc_scale.weight") == 0) return dsv4_upload_tensor(e, e->hc_head_scale, host_ptr, nbytes, wtype);
    return 0; /* ignore unknown global tensors cleanly */
}

int q4_load_layer_tensor(
    void *handle, int il, const char *suffix,
    const void *host_ptr, size_t nbytes, int wtype, int keep_on_host
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || !suffix || il < 0 || il >= DSV4_MAX_LAYERS) return -1;
    if (e->pp_enabled && (il < e->pp_layer_start || il >= e->pp_layer_end)) return 0;
    Dsv4Layer &L = e->L[il];

    if (wtype == GGML_LB2_BIN && nbytes >= sizeof(lb2_v3_dir)) {
        const lb2_v3_dir *dir = (const lb2_v3_dir *)host_ptr;
        if (dir->magic == LB2_MAGIC && (int)dir->r_max > e->lb2_r_max) {
            e->lb2_r_max = (int)dir->r_max;
        }
    }

    if (keep_on_host) {
        if (strcmp(suffix, "ffn_gate_exps.weight") == 0) {
            if (!L.exp_on_host) dsv4_free_tensor(L.ffn_gate_exps);
            L.ffn_gate_exps.ptr = (void *)host_ptr; L.ffn_gate_exps.wtype = wtype; L.ffn_gate_exps.nbytes = nbytes;
            L.exp_on_host = 1; e->has_host_exps = 1;
            return 0;
        }
        if (strcmp(suffix, "ffn_up_exps.weight") == 0) {
            if (!L.exp_on_host) dsv4_free_tensor(L.ffn_up_exps);
            L.ffn_up_exps.ptr = (void *)host_ptr; L.ffn_up_exps.wtype = wtype; L.ffn_up_exps.nbytes = nbytes;
            L.exp_on_host = 1; e->has_host_exps = 1;
            return 0;
        }
        if (strcmp(suffix, "ffn_down_exps.weight") == 0) {
            if (!L.exp_on_host) dsv4_free_tensor(L.ffn_down_exps);
            L.ffn_down_exps.ptr = (void *)host_ptr; L.ffn_down_exps.wtype = wtype; L.ffn_down_exps.nbytes = nbytes;
            L.exp_on_host = 1; e->has_host_exps = 1;
            return 0;
        }
    }

    if (strcmp(suffix, "attn_norm.weight") == 0)                return dsv4_upload_tensor(e, L.attn_norm, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_sinks.weight") == 0)               return dsv4_upload_tensor(e, L.attn_sinks, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_q_a.weight") == 0)                 return dsv4_upload_tensor(e, L.wq_a, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_q_a_norm.weight") == 0)            return dsv4_upload_tensor(e, L.attn_q_a_norm, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_q_b.weight") == 0)                 return dsv4_upload_tensor(e, L.wq_b, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_kv.weight") == 0)                  return dsv4_upload_tensor(e, L.wkv, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_kv_a_norm.weight") == 0)           return dsv4_upload_tensor(e, L.attn_kv_a_norm, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_output_a.weight") == 0)            return dsv4_upload_tensor(e, L.wo_a, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_output_b.weight") == 0)            return dsv4_upload_tensor(e, L.wo_b, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "hc_attn_fn.weight") == 0)               return dsv4_upload_tensor(e, L.hc_attn_fn, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "hc_attn_base.weight") == 0)             return dsv4_upload_tensor(e, L.hc_attn_base, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "hc_attn_scale.weight") == 0)            return dsv4_upload_tensor(e, L.hc_attn_scale, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "hc_ffn_fn.weight") == 0)                return dsv4_upload_tensor(e, L.hc_ffn_fn, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "hc_ffn_base.weight") == 0)              return dsv4_upload_tensor(e, L.hc_ffn_base, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "hc_ffn_scale.weight") == 0)             return dsv4_upload_tensor(e, L.hc_ffn_scale, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_compressor_kv.weight") == 0)       return dsv4_upload_tensor(e, L.attn_comp_wkv, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_compressor_gate.weight") == 0)     return dsv4_upload_tensor(e, L.attn_comp_wgate, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_compressor_ape.weight") == 0)      return dsv4_upload_tensor(e, L.attn_comp_ape, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "attn_compressor_norm.weight") == 0)     return dsv4_upload_tensor(e, L.attn_comp_norm, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "indexer.proj.weight") == 0)             return dsv4_upload_tensor(e, L.indexer_proj, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "indexer.attn_q_b.weight") == 0)         return dsv4_upload_tensor(e, L.indexer_attn_q_b, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "indexer.attn_k.weight") == 0)           return dsv4_upload_tensor(e, L.indexer_attn_k, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "indexer.k_norm.weight") == 0)           return dsv4_upload_tensor(e, L.indexer_k_norm, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "indexer_compressor_kv.weight") == 0)    return dsv4_upload_tensor(e, L.indexer_comp_wkv, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "indexer_compressor_gate.weight") == 0)  return dsv4_upload_tensor(e, L.indexer_comp_wgate, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "indexer_compressor_ape.weight") == 0)   return dsv4_upload_tensor(e, L.indexer_comp_ape, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "indexer_compressor_norm.weight") == 0)  return dsv4_upload_tensor(e, L.indexer_comp_norm, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "ffn_norm.weight") == 0)                 return dsv4_upload_tensor(e, L.ffn_norm, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "ffn_gate_inp.weight") == 0)             return dsv4_upload_tensor(e, L.ffn_gate_inp, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "exp_probs_b.bias") == 0)                return dsv4_upload_tensor(e, L.exp_probs_b, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "ffn_gate_tid2eid.weight") == 0)         return dsv4_upload_tensor(e, L.ffn_gate_tid2eid, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "ffn_gate_exps.weight") == 0) {
        if (L.exp_on_host) { L.ffn_gate_exps.ptr = nullptr; L.ffn_gate_exps.nbytes = 0; L.exp_on_host = 0; }
        return dsv4_upload_tensor(e, L.ffn_gate_exps, host_ptr, nbytes, wtype);
    }
    if (strcmp(suffix, "ffn_up_exps.weight") == 0) {
        if (L.exp_on_host) { L.ffn_up_exps.ptr = nullptr; L.ffn_up_exps.nbytes = 0; L.exp_on_host = 0; }
        return dsv4_upload_tensor(e, L.ffn_up_exps, host_ptr, nbytes, wtype);
    }
    if (strcmp(suffix, "ffn_down_exps.weight") == 0) {
        if (L.exp_on_host) { L.ffn_down_exps.ptr = nullptr; L.ffn_down_exps.nbytes = 0; L.exp_on_host = 0; }
        return dsv4_upload_tensor(e, L.ffn_down_exps, host_ptr, nbytes, wtype);
    }
    if (strcmp(suffix, "ffn_gate_shexp.weight") == 0)           return dsv4_upload_tensor(e, L.ffn_gate_shexp, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "ffn_up_shexp.weight") == 0)             return dsv4_upload_tensor(e, L.ffn_up_shexp, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "ffn_down_shexp.weight") == 0)           return dsv4_upload_tensor(e, L.ffn_down_shexp, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "engram_kv.weight") == 0)                return dsv4_upload_tensor(e, L.engram_kv, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "engram_wkv.weight") == 0)               return dsv4_upload_tensor(e, L.engram_kv, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "engram_gate.weight") == 0)              return dsv4_upload_tensor(e, L.engram_gate, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "engram_q.weight") == 0)                 return dsv4_upload_tensor(e, L.engram_q, host_ptr, nbytes, wtype);
    if (strcmp(suffix, "engram_k.weight") == 0)                 return dsv4_upload_tensor(e, L.engram_k, host_ptr, nbytes, wtype);
    return 0;
}

int q4_capture_graph(void *handle) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return -1;
    if (e->has_host_exps) {
        fprintf(stderr, "[awzeal-dsv4] host-slab experts active: skipping static B=1 graph capture (using overlapped prefill streaming)\n");
        return -1;
    }
    if (dsv4_ensure_kv_and_scratch(e) != 0) return -1;

    /* Capture zero-sync B=1 CUDA Graph per slot */
    int32_t zero = 0;
    cudaMemcpy(e->d_tok_id, &zero, sizeof(int32_t), cudaMemcpyHostToDevice);
    cudaMemcpy(e->d_pos,    &zero, sizeof(int32_t), cudaMemcpyHostToDevice);
    dsv4_prepare_engram_token(e, 0, 0, 0);

    for (int s = 0; s < e->n_slots; s++) {
        if (e->graph_captured[s]) {
            cudaGraphExecDestroy(e->graph_exec[s]);
            cudaGraphDestroy(e->graph[s]);
            e->graph_captured[s] = 0;
        }
        /* Warmup once outside capture */
        if (s == 0) {
            dsv4_launch_forward_b1(e, 0, 1);
            cudaError_t werr = cudaStreamSynchronize(e->stream);
            if (werr != cudaSuccess) {
                fprintf(stderr, "[awzeal-dsv4] warmup failed before graph capture: %s\n", cudaGetErrorString(werr));
                return -1;
            }
            float h_log[8] = {0};
            cudaMemcpy(h_log, e->d_logits, 8 * sizeof(float), cudaMemcpyDeviceToHost);
            int32_t out_t = -1;
            cudaMemcpy(&out_t, e->d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost);
            float h_cur0[4] = {0};
            cudaMemcpy(h_cur0, e->d_cur, 4 * sizeof(float), cudaMemcpyDeviceToHost);
            fprintf(stderr, "[awzeal-dsv4] warmup tok0->%d cur=[%.3g,%.3g,%.3g,%.3g] logits[0..3]=[%.3g,%.3g,%.3g,%.3g]\n",
                    out_t, h_cur0[0], h_cur0[1], h_cur0[2], h_cur0[3], h_log[0], h_log[1], h_log[2], h_log[3]);
        }
        cudaError_t err = cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeRelaxed);
        if (err != cudaSuccess) return -1;
        dsv4_launch_forward_b1(e, s, 1);
        err = cudaStreamEndCapture(e->stream, &e->graph[s]);
        if (err != cudaSuccess) return -1;
        err = cudaGraphInstantiate(&e->graph_exec[s], e->graph[s], nullptr, nullptr, 0);
        if (err != cudaSuccess) {
            cudaGraphDestroy(e->graph[s]);
            return -1;
        }
        e->graph_captured[s] = 1;
    }
    fprintf(stderr, "[awzeal-dsv4] Blackwell CUDA Graph B=1 captured (%d slots, %.3f GiB GPU weights, max_ctx=%d)\n",
            e->n_slots, (double)e->total_weight_bytes / (1024.0 * 1024.0 * 1024.0), e->max_ctx);
    return 0;
}

int32_t q4_prefill_chunk(
    void *handle, int slot,
    const int32_t *tok_ids, int start_pos, int n_toks,
    const void *ple_table_mmap, const int32_t *ple_rows_flat,
    int compute_last_logits
) {
    (void)ple_table_mmap; (void)ple_rows_flat;
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots || n_toks <= 0) return -1;
    if (dsv4_ensure_kv_and_scratch(e) != 0) return -1;

    for (int i = 0; i < n_toks; i++) {
        int32_t tid = tok_ids[i];
        int32_t pos = start_pos + i;
        int want_logits = (i == n_toks - 1) ? compute_last_logits : 0;
        dsv4_prepare_engram_token(e, slot, tid, pos);
        cudaMemcpyAsync(e->d_tok_id, &tid, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_pos,    &pos, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        if (want_logits && e->graph_captured[slot]) {
            cudaGraphLaunch(e->graph_exec[slot], e->stream);
        } else {
            dsv4_launch_forward_b1(e, slot, want_logits);
        }
    }
    if (compute_last_logits) {
        cudaMemcpyAsync(e->h_out_tok, e->d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        return *e->h_out_tok;
    }
    cudaStreamSynchronize(e->stream);
    return 0;
}

int q4_batch_decode(
    void *handle, int b,
    const int32_t *slots, const int32_t *tok_ids, const int32_t *positions,
    const void *ple_table_mmap, const int32_t *ple_rows_flat,
    int32_t *out_greedy, float *out_logits_opt
) {
    (void)ple_table_mmap; (void)ple_rows_flat;
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || b <= 0) return -1;
    if (dsv4_ensure_kv_and_scratch(e) != 0) return -1;

    for (int i = 0; i < b; i++) {
        int slot = slots[i];
        if (slot < 0 || slot >= e->n_slots) continue;
        int32_t tid = tok_ids[i];
        int32_t pos = positions[i];
        dsv4_prepare_engram_token(e, slot, tid, pos);
        cudaMemcpyAsync(e->d_tok_id, &tid, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_pos,    &pos, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        if (e->graph_captured[slot]) {
            cudaGraphLaunch(e->graph_exec[slot], e->stream);
        } else {
            dsv4_launch_forward_b1(e, slot, 1);
        }
        cudaMemcpyAsync(e->h_out_tok, e->d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        if (out_logits_opt) {
            cudaMemcpyAsync(out_logits_opt + (size_t)i * e->n_vocab, e->d_logits,
                            (size_t)e->n_vocab * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
        }
        cudaStreamSynchronize(e->stream);
        if (out_greedy) out_greedy[i] = *e->h_out_tok;
    }
    return 0;
}

int32_t q4_step(
    void *handle, int32_t tok_id, int32_t pos,
    const void *ple_table_mmap, const int32_t *ple_row_ids, int compute_logits
) {
    return q4_prefill_chunk(handle, 0, &tok_id, pos, 1, ple_table_mmap, ple_row_ids, compute_logits);
}

/* Host-side top-p / temperature sampler fallback for q4_sample_last_gpu & q4_batch_decode_sampled */
static int32_t dsv4_sample_logits_host(Dsv4Engine *e, float temp, float top_p, uint64_t seed) {
    if (temp <= 1e-5f) {
        cudaMemcpyAsync(e->h_out_tok, e->d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
        cudaStreamSynchronize(e->stream);
        return *e->h_out_tok;
    }
    /* Copy logits and sample with top-k=64 + top-p on host (fast for 129K vocab) */
    float *h = (float *)malloc((size_t)e->n_vocab * sizeof(float));
    if (!h) return 0;
    cudaMemcpyAsync(h, e->d_logits, (size_t)e->n_vocab * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);

    const int K = 64;
    int top_idx[64];
    float top_val[64];
    for (int k = 0; k < K; k++) { top_idx[k] = 0; top_val[k] = -FLT_MAX; }
    for (int i = 0; i < e->n_vocab; i++) {
        float v = h[i];
        if (v > top_val[K - 1]) {
            int p = K - 1;
            while (p > 0 && v > top_val[p - 1]) {
                top_val[p] = top_val[p - 1];
                top_idx[p] = top_idx[p - 1];
                p--;
            }
            top_val[p] = v;
            top_idx[p] = i;
        }
    }
    free(h);

    float mx = top_val[0];
    float inv_t = 1.0f / temp;
    float probs[64];
    float sum = 0.0f;
    for (int k = 0; k < K; k++) {
        probs[k] = expf((top_val[k] - mx) * inv_t);
        sum += probs[k];
    }
    float cum = 0.0f;
    int cut = K;
    for (int k = 0; k < K; k++) {
        probs[k] /= sum;
        cum += probs[k];
        if (cum >= top_p && k >= 0) { cut = k + 1; break; }
    }
    /* SplitMix64 PRNG */
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    float r = (float)((z >> 40) & 0xFFFFFFu) / (float)0x1000000u * cum;
    float acc = 0.0f;
    for (int k = 0; k < cut; k++) {
        acc += probs[k];
        if (r <= acc) return top_idx[k];
    }
    return top_idx[0];
}

int32_t q4_sample_last_gpu(void *handle, float temp, float top_p, uint64_t seed) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return 0;
    return dsv4_sample_logits_host(e, temp, top_p, seed);
}

int q4_batch_decode_sampled(
    void *handle, int b,
    const int32_t *slots, const int32_t *tok_ids, const int32_t *positions,
    const void *ple_table_mmap, const int32_t *ple_rows_flat,
    const float *temps, const float *top_ps, const uint64_t *seeds,
    int32_t *out_toks
) {
    (void)ple_table_mmap; (void)ple_rows_flat;
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || b <= 0) return -1;
    if (dsv4_ensure_kv_and_scratch(e) != 0) return -1;

    for (int i = 0; i < b; i++) {
        int slot = slots[i];
        if (slot < 0 || slot >= e->n_slots) continue;
        int32_t tid = tok_ids[i];
        int32_t pos = positions[i];
        dsv4_prepare_engram_token(e, slot, tid, pos);
        cudaMemcpyAsync(e->d_tok_id, &tid, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_pos,    &pos, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        if (e->graph_captured[slot]) {
            cudaGraphLaunch(e->graph_exec[slot], e->stream);
        } else {
            dsv4_launch_forward_b1(e, slot, 1);
        }
        out_toks[i] = dsv4_sample_logits_host(e, temps[i], top_ps[i], seeds[i]);
    }
    return 0;
}

void q4_slot_reset(void *handle, int slot) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || !e->kv_allocated || slot < 0 || slot >= e->n_slots) return;
    /* Compressor states are overwritten in order from pos=0, zeroing is cheap and safe */
    size_t csa_st_sz = (size_t)e->n_csa_layers * 8 * (2 * e->n_head_dim) * sizeof(float);
    size_t lid_st_sz = (size_t)e->n_csa_layers * 8 * (2 * e->indexer_head_size) * sizeof(float);
    size_t hca_st_sz = (size_t)e->n_hca_layers * 128 * e->n_head_dim * sizeof(float);
    if (csa_st_sz > 0) {
        cudaMemsetAsync(e->d_csa_st_kv + (size_t)slot * (csa_st_sz / 4), 0, csa_st_sz, e->stream);
        cudaMemsetAsync(e->d_csa_st_sc + (size_t)slot * (csa_st_sz / 4), 0, csa_st_sz, e->stream);
    }
    if (lid_st_sz > 0) {
        cudaMemsetAsync(e->d_lid_st_kv + (size_t)slot * (lid_st_sz / 4), 0, lid_st_sz, e->stream);
        cudaMemsetAsync(e->d_lid_st_sc + (size_t)slot * (lid_st_sz / 4), 0, lid_st_sz, e->stream);
    }
    if (hca_st_sz > 0) {
        cudaMemsetAsync(e->d_hca_st_kv + (size_t)slot * (hca_st_sz / 4), 0, hca_st_sz, e->stream);
        cudaMemsetAsync(e->d_hca_st_sc + (size_t)slot * (hca_st_sz / 4), 0, hca_st_sz, e->stream);
    }
    size_t v41_st_sz = (size_t)e->n_v41_st_sources * e->v41_max_ratio * e->n_head_dim * sizeof(float);
    if (v41_st_sz > 0 && e->d_v41_st_kv && e->d_v41_st_sc) {
        cudaMemsetAsync(e->d_v41_st_kv + (size_t)slot * (v41_st_sz / 4), 0, v41_st_sz, e->stream);
        cudaMemsetAsync(e->d_v41_st_sc + (size_t)slot * (v41_st_sz / 4), 0, v41_st_sz, e->stream);
    }
    if (e->v41_max_comp_len > 0 && e->d_v41_cand_mask) {
        cudaMemsetAsync(e->d_v41_cand_mask + (size_t)slot * e->v41_max_comp_len, 1, (size_t)e->v41_max_comp_len, e->stream);
    }
    if (e->slot_tok_hist[slot]) {
        memset(e->slot_tok_hist[slot], 0xFF, (size_t)e->max_ctx * sizeof(int32_t));
    }
}

void q4_reset_state(void *handle) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return;
    for (int s = 0; s < e->n_slots; s++) q4_slot_reset(handle, s);
}

void q4_get_kv_stats(void *handle, int *used_pages, int *total_pages) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (used_pages)  *used_pages  = 0;
    if (total_pages) *total_pages = e ? e->max_pages : 0;
}

void q4_get_vram(size_t *free_b, size_t *total_b) {
    size_t f = 0, t = 0;
    cudaMemGetInfo(&f, &t);
    if (free_b)  *free_b  = f;
    if (total_b) *total_b = t;
}

void q4_get_logits(void *handle, float *host_out) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || !host_out || !e->d_logits) return;
    cudaMemcpyAsync(host_out, e->d_logits, (size_t)e->n_vocab * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
    cudaStreamSynchronize(e->stream);
}

int    q4_kv_format(void *handle) { (void)handle; return 0; /* FP16 lossless latent KV */ }
size_t q4_kv_page_bytes(void *handle) { (void)handle; return 64 * 1024; /* ~1 KB/tok effective */ }
int    q4_set_n_experts(void *handle, int n_experts) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return -1;
    e->n_experts = n_experts;
    return 0;
}
int    q4_get_n_experts(void *handle) { Dsv4Engine *e = (Dsv4Engine *)handle; return e ? e->n_experts : 256; }
void dsv4_set_layer_range(void *handle, int layer_start, int layer_end, int has_embed, int has_head) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return;
    if (layer_start < 0) layer_start = 0;
    if (layer_end > e->n_layer) layer_end = e->n_layer;
    if (layer_end < layer_start) layer_end = layer_start;
    e->pp_enabled     = 1;
    e->pp_layer_start = layer_start;
    e->pp_layer_end   = layer_end;
    e->pp_has_embed   = has_embed ? 1 : 0;
    e->pp_has_head    = has_head  ? 1 : 0;
}

int dsv4_pp_step_f32(
    void *handle, int slot, int32_t tok_id, int32_t pos,
    const float *in_H, const float *in_pre_prev,
    float *out_H, float *out_pre_prev,
    int32_t *out_tok, int compute_logits
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots) return -1;
    if (dsv4_ensure_kv_and_scratch(e) != 0) return -1;
    const int hc_dim = e->hc_mult * e->n_embd;
    const int has_embed = e->pp_enabled ? e->pp_has_embed : 1;
    const int has_head  = e->pp_enabled ? e->pp_has_head  : 1;

    dsv4_prepare_engram_token(e, slot, tok_id, pos);
    cudaMemcpyAsync(e->d_tok_id, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_pos,    &pos,    sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    if (!has_embed) {
        if (!in_H) return -2;
        cudaMemcpyAsync(e->d_H0, in_H, (size_t)hc_dim * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        if (in_pre_prev) {
            cudaMemcpyAsync(e->d_hc_pre_prev, in_pre_prev, (size_t)e->hc_mult * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        }
    }
    if (e->graph_captured[slot] && (!has_head || compute_logits)) {
        cudaGraphLaunch(e->graph_exec[slot], e->stream);
    } else {
        dsv4_launch_forward_b1(e, slot, compute_logits);
    }
    if (!has_head) {
        if (out_H) {
            cudaMemcpyAsync(out_H, e->d_H0, (size_t)hc_dim * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
        }
        if (out_pre_prev) {
            cudaMemcpyAsync(out_pre_prev, e->d_hc_pre_prev, (size_t)e->hc_mult * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
        }
    } else if (compute_logits && out_tok) {
        cudaMemcpyAsync(e->h_out_tok, e->d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    }
    cudaStreamSynchronize(e->stream);
    if (has_head && compute_logits && out_tok) *out_tok = *e->h_out_tok;
    return 0;
}

int dsv4_pp_step_fp16(
    void *handle, int slot, int32_t tok_id, int32_t pos,
    const uint16_t *in_H_f16, const float *in_pre_prev,
    uint16_t *out_H_f16, float *out_pre_prev,
    int32_t *out_tok, int compute_logits
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots) return -1;
    if (dsv4_ensure_kv_and_scratch(e) != 0) return -1;
    const int hc_dim = e->hc_mult * e->n_embd;
    const int has_embed = e->pp_enabled ? e->pp_has_embed : 1;
    const int has_head  = e->pp_enabled ? e->pp_has_head  : 1;

    dsv4_prepare_engram_token(e, slot, tok_id, pos);
    cudaMemcpyAsync(e->d_tok_id, &tok_id, sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(e->d_pos,    &pos,    sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    if (!has_embed) {
        if (!in_H_f16) return -2;
        cudaMemcpyAsync(e->d_pp_h16, in_H_f16, (size_t)hc_dim * sizeof(__half), cudaMemcpyHostToDevice, e->stream);
        k_fp16_to_f32<<<(hc_dim + 255) / 256, 256, 0, e->stream>>>(e->d_pp_h16, e->d_H0, hc_dim);
        if (in_pre_prev) {
            cudaMemcpyAsync(e->d_hc_pre_prev, in_pre_prev, (size_t)e->hc_mult * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        }
    }
    if (e->graph_captured[slot] && (!has_head || compute_logits)) {
        cudaGraphLaunch(e->graph_exec[slot], e->stream);
    } else {
        dsv4_launch_forward_b1(e, slot, compute_logits);
    }
    if (!has_head) {
        if (out_H_f16) {
            k_f32_to_fp16<<<(hc_dim + 255) / 256, 256, 0, e->stream>>>(e->d_H0, e->d_pp_h16, hc_dim);
            cudaMemcpyAsync(out_H_f16, e->d_pp_h16, (size_t)hc_dim * sizeof(__half), cudaMemcpyDeviceToHost, e->stream);
        }
        if (out_pre_prev) {
            cudaMemcpyAsync(out_pre_prev, e->d_hc_pre_prev, (size_t)e->hc_mult * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
        }
    } else if (compute_logits && out_tok) {
        cudaMemcpyAsync(e->h_out_tok, e->d_out_tok, sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    }
    cudaStreamSynchronize(e->stream);
    if (has_head && compute_logits && out_tok) *out_tok = *e->h_out_tok;
    return 0;
}

int    q4_abi_version(void) { return 2; }
int    q4_unified_features(void *handle) { (void)handle; return 32768; /* bit 15 = pp_multi_gpu_api */ }

/* Optional additive C ABI for 64 GB host-slab two-buffer overlapped prefill streaming + Hit-D2D */
int dsv4_enable_prefill_stream(void *handle, int enable) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return -1;
    if (!enable) {
        e->prefill_stream_enabled = 0;
        awzeal_prefill_db_destroy(&e->prefill_db);
        awzeal_hit_d2d_destroy(&e->prefill_hit_split);
        return 0;
    }

    const int il_s = e->pp_enabled ? e->pp_layer_start : 0;
    const int il_e = e->pp_enabled ? e->pp_layer_end   : e->n_layer;
    size_t max_feat[3]  = { 0, 0, 0 };
    size_t max_stage[3] = { 0, 0, 0 };
    int first_host = -1;
    for (int il = il_s; il < il_e; ++il) {
        const Dsv4Layer &L = e->L[il];
        if (!L.exp_on_host || !L.ffn_gate_exps.ptr || !L.ffn_up_exps.ptr || !L.ffn_down_exps.ptr) continue;
        if (first_host < 0) first_host = il;
        size_t fb[3] = { 0, 0, 0 }, tb[3] = { 0, 0, 0 };
        dsv4_layer_bank_sizes(e, L, fb, tb);
        for (int b = 0; b < 3; ++b) {
            if (fb[b] > max_feat[b])  max_feat[b]  = fb[b];
            if (tb[b] > max_stage[b]) max_stage[b] = tb[b];
        }
    }
    if (first_host < 0 || max_stage[0] == 0) {
        /* Full GPU-resident model: prefill streaming is unnecessary (zero extra VRAM) */
        e->prefill_stream_enabled = 0;
        return 0;
    }

    awzeal_prefill_db_destroy(&e->prefill_db);
    const int32_t ne = (e->n_experts > 0) ? e->n_experts : 256;
    int rc = awzeal_prefill_db_init_alloc(&e->prefill_db, 3, ne, max_feat, max_stage);
    if (rc != 0) return rc;
    e->prefill_src_uva = awzeal_ptr_is_device_accessible(e->L[first_host].ffn_gate_exps.ptr);
    e->prefill_stream_enabled = 1;
    return 0;
}

int dsv4_set_prefill_hit_cache(
    void *handle,
    void *d_cache_gate, void *d_cache_up, void *d_cache_down,
    const int32_t *const *layer_slot_maps,
    int stable_slot_floor
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return -1;
    e->prefill_cache_banks[0] = d_cache_gate;
    e->prefill_cache_banks[1] = d_cache_up;
    e->prefill_cache_banks[2] = d_cache_down;
    e->prefill_stable_slot_floor = stable_slot_floor;
    for (int il = 0; il < DSV4_MAX_LAYERS; ++il) {
        e->prefill_slot_maps[il] = (layer_slot_maps && il < e->n_layer) ? layer_slot_maps[il] : nullptr;
    }
    if (d_cache_gate && d_cache_up && d_cache_down && layer_slot_maps) {
        const int32_t ne = (e->n_experts > 0) ? e->n_experts : 256;
        if (!e->prefill_hit_split.initialized || e->prefill_hit_split.max_experts < ne) {
            awzeal_hit_d2d_destroy(&e->prefill_hit_split);
            int rc = awzeal_hit_d2d_init(&e->prefill_hit_split, ne, /*alloc_device_compact=*/1);
            if (rc != 0) return rc;
        }
    }
    return 0;
}

void dsv4_get_prefill_stream_stats(
    void *handle,
    uint64_t *layers_streamed,
    uint64_t *hit_experts,
    uint64_t *miss_experts,
    uint64_t *batch_bytes,
    uint64_t *kernel_nt_bytes
) {
    Dsv4Engine *e = (Dsv4Engine *)handle;
    if (!e) return;
    if (layers_streamed) *layers_streamed = e->prefill_db.layers_prefetched;
    if (hit_experts)     *hit_experts     = e->prefill_db.hit_experts_d2d;
    if (miss_experts)    *miss_experts    = e->prefill_db.miss_experts_h2d;
    if (batch_bytes)     *batch_bytes     = e->prefill_db.copy_stats.batch_memcpy_bytes;
    if (kernel_nt_bytes) *kernel_nt_bytes = e->prefill_db.copy_stats.kernel_nt_bytes;
}

} /* extern "C" */
