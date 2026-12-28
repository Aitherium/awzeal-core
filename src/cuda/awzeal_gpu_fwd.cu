/* awzeal_gpu_fwd.cu -- 100% GPU-Resident Full-Layer Forward Pass for bonsai.c (v0.5)
 *
 * Eliminates ALL 201 (4B) / 401 (27B) CPU<->GPU round-trips per token:
 *   - Runs RMSNorm, Hadamard FWHT, Q8_0 quant, PTQ1_0/PQ2_0/Q1_0 matmuls,
 *     Causal Conv1D + SiLU + L2Norm, Gated DeltaNet SxS recurrence, QK-Norm + IMROPE/YaRN,
 *     Online-Softmax GQA Attention, SwiGLU, and lm_head (full or N-candidate subset)
 *     100% asynchronously on one CUDA stream with ONE sync per token!
 *   - Works on discrete GPUs (RTX 5090 sm_120, RTX 4070 sm_89) AND integrated unified
 *     GPUs (DGX Spark GB10 sm_121 zero-copy managed RAM).
 */
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AWZEAL_PREFILL_TMAX 256u

extern "C" {
#include "portable/bonsai.h"
}
#include "awzeal_mistral3_scaling.cuh"

/* ── TensorCore Prefill: FP32->FP16 activations + Ternary->FP16 weight dequant ── */

__global__ void k_f32_to_f16(const float * __restrict__ src, __half * __restrict__ dst, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half_rn(src[i]);
}

__device__ __forceinline__ void store_4_s8_as_f16(__half *dst, uint32_t packed, float d0) {
    int8_t w0 = (int8_t)(packed & 0xFFu);
    int8_t w1 = (int8_t)((packed >> 8) & 0xFFu);
    int8_t w2 = (int8_t)((packed >> 16) & 0xFFu);
    int8_t w3 = (int8_t)((packed >> 24) & 0xFFu);
    __half2 h01 = __halves2half2(__float2half_rn((float)w0 * d0), __float2half_rn((float)w1 * d0));
    __half2 h23 = __halves2half2(__float2half_rn((float)w2 * d0), __float2half_rn((float)w3 * d0));
    uint2 out_v;
    out_v.x = *reinterpret_cast<const uint32_t *>(&h01);
    out_v.y = *reinterpret_cast<const uint32_t *>(&h23);
    *reinterpret_cast<uint2 *>(dst) = out_v;
}

/* 1 warp (32 threads) per 128-element weight block -> coalesced FP16 tile [mc, K] */
__global__ void k_dequant_to_f16(
    const void * __restrict__ w_ptr, uint32_t w_type,
    __half * __restrict__ w_f16,
    uint32_t m0, uint32_t mc, uint32_t K
) {
    const uint32_t blk       = blockIdx.x;
    const uint32_t local_row = blockIdx.y;
    const uint32_t lane      = threadIdx.x; /* 0..31 */
    if (local_row >= mc) return;
    const uint32_t row   = m0 + local_row;
    const uint32_t n_blk = K >> 7;
    __half *out = w_f16 + (size_t)local_row * K + (size_t)blk * 128u;

    if (w_type == TYPE_PQ2_0 || w_type == TYPE_Q2_0) {
        const uint16_t *wb = (const uint16_t *)w_ptr + ((size_t)row * n_blk + blk) * 17u;
        float d0 = d1_f16(__ldg(wb));
        const uint8_t *qs = (const uint8_t *)(wb + 1);
        uint32_t b = (uint32_t)__ldg(qs + lane);
        store_4_s8_as_f16(out + lane * 4u, pq2_byte_dp4a(b), d0);
    } else if (w_type == TYPE_Q1_0) {
        const uint16_t *wb = (const uint16_t *)w_ptr + ((size_t)row * n_blk + blk) * 9u;
        float d0 = d1_f16(__ldg(wb));
        const uint8_t *qs = (const uint8_t *)(wb + 1);
        uint32_t b = (uint32_t)__ldg(qs + (lane >> 1));
        uint32_t nib = (lane & 1u) ? ((b >> 4) & 0xFu) : (b & 0xFu);
        store_4_s8_as_f16(out + lane * 4u, q1_nib_dp4a(nib), d0);
    } else if (w_type == TYPE_Q8_0) {
        /* TYPE_Q8_0: 4 x 34-byte sub-blocks per 128 weights; lane -> elements 4*lane..4*lane+3 */
        const uint8_t *sb = (const uint8_t *)w_ptr + ((size_t)row * n_blk + blk) * 136u + (size_t)(lane >> 3) * 34u;
        const uint16_t *sh = (const uint16_t *)sb;   /* 2-byte aligned */
        float d0 = d1_f16(__ldg(sh));
        uint32_t packed = ld_u32_align2(sh + 1u + (lane & 7u) * 2u);
        store_4_s8_as_f16(out + lane * 4u, packed, d0);
    } else if (w_type == TYPE_PTQ2_A32) {
        const uint32_t *wb = (const uint32_t *)w_ptr + ((size_t)row * n_blk + blk) * 10u;
        uint32_t hdr   = __ldg(wb + 0u);
        uint32_t sc_mn = __ldg(wb + 1u);
        float d0  = d1_f16(hdr & 0xFFFFu) * (1.0f / 15.0f);
        float dm0 = d1_f16(hdr >> 16)     * (1.0f / 15.0f);
        uint32_t s = lane >> 3;
        uint32_t j = lane & 7u;
        uint32_t sm = (sc_mn >> (s * 8u)) & 0xFFu;
        float sub_d = d0  * (float)(sm & 0x0Fu);
        float sub_m = dm0 * (float)(sm >> 4);
        uint8_t q = __ldg(((const uint8_t *)(wb + 2u)) + s * 8u + j);
        __half2 h01 = __halves2half2(
            __float2half_rn((float)((q >> 0) & 3u) * sub_d - sub_m),
            __float2half_rn((float)((q >> 2) & 3u) * sub_d - sub_m));
        __half2 h23 = __halves2half2(
            __float2half_rn((float)((q >> 4) & 3u) * sub_d - sub_m),
            __float2half_rn((float)((q >> 6) & 3u) * sub_d - sub_m));
        uint2 out_v;
        out_v.x = *reinterpret_cast<const uint32_t *>(&h01);
        out_v.y = *reinterpret_cast<const uint32_t *>(&h23);
        *reinterpret_cast<uint2 *>(out + lane * 4u) = out_v;
    } else if (w_type == TYPE_Q4_K) {
        const uint32_t bi   = blk >> 1;
        const uint32_t half = blk & 1u;
        const uint8_t *qblk = (const uint8_t *)w_ptr + ((size_t)row * (K >> 8) + bi) * 144u;
        const float d    = d1_f16((uint16_t)__ldg(qblk + 0u) | ((uint16_t)__ldg(qblk + 1u) << 8));
        const float dmin = d1_f16((uint16_t)__ldg(qblk + 2u) | ((uint16_t)__ldg(qblk + 3u) << 8));
        const uint8_t *sc = qblk + 4u;
        const uint8_t *qs = qblk + 16u;
        uint32_t ls0, lm0, ls1, lm1, ls2, lm2, ls3, lm3;
        if (half == 0u) {
            ls0 = __ldg(sc + 0u) & 63u; lm0 = __ldg(sc + 4u) & 63u;
            ls1 = __ldg(sc + 1u) & 63u; lm1 = __ldg(sc + 5u) & 63u;
            ls2 = __ldg(sc + 2u) & 63u; lm2 = __ldg(sc + 6u) & 63u;
            ls3 = __ldg(sc + 3u) & 63u; lm3 = __ldg(sc + 7u) & 63u;
        } else {
            const uint8_t s0 = __ldg(sc + 8u), s1 = __ldg(sc + 9u), s2 = __ldg(sc + 10u), s3 = __ldg(sc + 11u);
            ls0 = (s0 & 0x0Fu) | ((__ldg(sc + 0u) >> 6) << 4); lm0 = (s0 >> 4) | ((__ldg(sc + 4u) >> 6) << 4);
            ls1 = (s1 & 0x0Fu) | ((__ldg(sc + 1u) >> 6) << 4); lm1 = (s1 >> 4) | ((__ldg(sc + 5u) >> 6) << 4);
            ls2 = (s2 & 0x0Fu) | ((__ldg(sc + 2u) >> 6) << 4); lm2 = (s2 >> 4) | ((__ldg(sc + 6u) >> 6) << 4);
            ls3 = (s3 & 0x0Fu) | ((__ldg(sc + 3u) >> 6) << 4); lm3 = (s3 >> 4) | ((__ldg(sc + 7u) >> 6) << 4);
        }
        const uint32_t g0 = half * 2u;
        const uint8_t qa = __ldg(qs + g0 * 32u + lane);
        const uint8_t qb = __ldg(qs + (g0 + 1u) * 32u + lane);
        out[lane +  0u] = __float2half_rn(d * (float)ls0 * (float)(qa & 0x0Fu) - dmin * (float)lm0);
        out[lane + 32u] = __float2half_rn(d * (float)ls1 * (float)(qa >> 4)    - dmin * (float)lm1);
        out[lane + 64u] = __float2half_rn(d * (float)ls2 * (float)(qb & 0x0Fu) - dmin * (float)lm2);
        out[lane + 96u] = __float2half_rn(d * (float)ls3 * (float)(qb >> 4)    - dmin * (float)lm3);
    } else if (w_type == TYPE_Q6_K) {
        const uint32_t bi   = blk >> 1;
        const uint32_t half = blk & 1u;
        const uint32_t is   = lane >> 4;
        const uint8_t *qblk = (const uint8_t *)w_ptr + ((size_t)row * (K >> 8) + bi) * 210u;
        float d = d1_f16((uint16_t)__ldg(qblk + 208u) | ((uint16_t)__ldg(qblk + 209u) << 8));
        const uint8_t *ql = qblk + half * 64u;
        const uint8_t *qh = qblk + 128u + half * 32u;
        const int8_t  *sc = (const int8_t *)(qblk + 192u + half * 8u);
        uint8_t ql0 = __ldg(ql + lane);
        uint8_t ql1 = __ldg(ql + lane + 32u);
        uint8_t qhv = __ldg(qh + lane);
        out[lane +  0u] = __float2half_rn(d * (float)((int)__ldg(sc + is + 0u) * ((int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32)));
        out[lane + 32u] = __float2half_rn(d * (float)((int)__ldg(sc + is + 2u) * ((int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32)));
        out[lane + 64u] = __float2half_rn(d * (float)((int)__ldg(sc + is + 4u) * ((int)((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32)));
        out[lane + 96u] = __float2half_rn(d * (float)((int)__ldg(sc + is + 6u) * ((int)((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32)));
    } else {
        /* TYPE_PTQ1_0: 28 bytes (7 uint32) -> 128 ternary weights */
        const uint32_t *wb = (const uint32_t *)w_ptr + ((size_t)row * n_blk + blk) * 7u;
        uint32_t w0 = __ldg(wb + 0u), w1 = __ldg(wb + 1u), w2 = __ldg(wb + 2u);
        uint32_t w3 = __ldg(wb + 3u), w4 = __ldg(wb + 4u), w5 = __ldg(wb + 5u);
        uint32_t w6 = __ldg(wb + 6u);
        float d0 = d1_f16(w6 >> 16);
        uint32_t packed = 0u;
        if (lane < 20u) {
            uint32_t grp = lane >> 2; /* 0..4 -> powers 1,3,9,27,81 */
            uint32_t idx = lane & 3u;
            uint32_t ww = (idx == 0u) ? w0 : ((idx == 1u) ? w1 : ((idx == 2u) ? w2 : w3));
            uint32_t p3 = (grp == 0u) ? 1u : ((grp == 1u) ? 3u : ((grp == 2u) ? 9u : ((grp == 3u) ? 27u : 81u)));
            packed = trits4_dp4a(ww & 0x00FF00FFu, (ww >> 8) & 0x00FF00FFu, p3);
        } else if (lane < 30u) {
            uint32_t l2 = lane - 20u;
            uint32_t grp = l2 >> 1; /* 0..4 -> powers 1,3,9,27,81 */
            uint32_t ww = (l2 & 1u) ? w5 : w4;
            uint32_t p3 = (grp == 0u) ? 1u : ((grp == 1u) ? 3u : ((grp == 2u) ? 9u : ((grp == 3u) ? 27u : 81u)));
            packed = trits4_dp4a(ww & 0x00FF00FFu, (ww >> 8) & 0x00FF00FFu, p3);
        } else {
            uint32_t qh01 = ((w6 & 0xFFFFu) << 16) | (w6 & 0xFFFFu);
            uint32_t qev = qh01 & 0x00FF00FFu, qod = (qh01 >> 8) & 0x00FF00FFu;
            if (lane == 30u) {
                packed = (trits4_dp4a(qev, qod, 1u) & 0xFFFFu) | ((trits4_dp4a(qev, qod, 3u) & 0xFFFFu) << 16);
            } else {
                packed = (trits4_dp4a(qev, qod, 9u) & 0xFFFFu) | ((trits4_dp4a(qev, qod, 27u) & 0xFFFFu) << 16);
            }
        }
        store_4_s8_as_f16(out + lane * 4u, packed, d0);
    }
}

/* ── Small elementwise / norm / Hadamard / Q8_0 / DeltaNet / Attn kernels ─ */

__device__ __forceinline__ float d_silu(float x) {
    return x / (1.0f + expf(-x));
}
__device__ __forceinline__ float d_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float d_softplus(float x) {
    return x > 20.0f ? x : logf(1.0f + expf(x));
}

__global__ void k_add_vec(float * __restrict__ a, const float * __restrict__ b, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] += b[i];
}

__global__ void k_swiglu(float * __restrict__ g, const float * __restrict__ u, uint32_t n) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = d_silu(g[i]) * u[i];
}

/* Single-block GPU argmax over n_vocab logits (reduces 993 KB D2H -> 4 bytes!) */
__global__ void k_argmax_vocab(const float * __restrict__ logits, uint32_t n_vocab, int32_t * __restrict__ out_id) {
    float best_v = -3.0e38f;
    int32_t best_i = 0;
    for (uint32_t i = threadIdx.x; i < n_vocab; i += blockDim.x) {
        float v = logits[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0u) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t nw = blockDim.x >> 5;
        float fv = s_v[0]; int32_t fi = s_i[0];
        for (uint32_t k = 1u; k < nw; k++) {
            if (s_v[k] > fv || (s_v[k] == fv && s_i[k] < fi)) { fv = s_v[k]; fi = s_i[k]; }
        }
        *out_id = fi;
    }
}

__global__ void k_rmsnorm(
    float * __restrict__ y, const float * __restrict__ x, const float * __restrict__ w,
    uint32_t n, float eps
) {
    const uint32_t t = blockIdx.x;
    const float *xt = x + (size_t)t * n;
    float *yt = y + (size_t)t * n;
    double sum = 0.0;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        double v = (double)xt[i];
        sum += v * v;
    }
    __shared__ double s_sum[8];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0u) s_sum[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        double tot = 0.0;
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t k = 0; k < nw; k++) tot += s_sum[k];
        s_sum[0] = (double)(1.0f / sqrtf((float)(tot / (double)n) + eps));
    }
    __syncthreads();
    float sc = (float)s_sum[0];
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        yt[i] = (xt[i] * sc) * w[i];
    }
}

/* Fused residual add + RMSNorm (DeepInfer Dec 1 norm_forward residual pattern):
 * Bit-exact equivalent of k_add_vec(x, att) followed by k_rmsnorm(y, x, w, n, eps),
 * eliminating 128 kernel launches + 128 full d_x global-memory reads per decode step. */
__global__ void k_add_rmsnorm(
    float * __restrict__ y, float * __restrict__ x, const float * __restrict__ att,
    const float * __restrict__ w, uint32_t n, float eps
) {
    const uint32_t t = blockIdx.x;
    float *xt = x + (size_t)t * n;
    const float *at = att + (size_t)t * n;
    float *yt = y + (size_t)t * n;
    double sum = 0.0;
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        float v = xt[i] + at[i];
        xt[i] = v;
        double dv = (double)v;
        sum += dv * dv;
    }
    __shared__ double s_sum[8];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0u) s_sum[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        double tot = 0.0;
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t k = 0; k < nw; k++) tot += s_sum[k];
        s_sum[0] = (double)(1.0f / sqrtf((float)(tot / (double)n) + eps));
    }
    __syncthreads();
    float sc = (float)s_sum[0];
    for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
        yt[i] = (xt[i] * sc) * w[i];
    }
}

/* Sign multiply + normalized Sylvester-Walsh-Hadamard (block_size <= 1024) */
__global__ void k_fwht_sign(
    float * __restrict__ out, const float * __restrict__ in, const float * __restrict__ sign,
    uint32_t K, uint32_t had_block
) {
    extern __shared__ float s[];
    const uint32_t blk = blockIdx.x;
    const uint32_t t   = blockIdx.y;
    const uint32_t base = blk * had_block;
    const float *xt = in + (size_t)t * K + base;
    float *ot = out + (size_t)t * K + base;
    const float sc = (float)(1.0 / sqrt((double)had_block));

    for (uint32_t i = threadIdx.x; i < had_block; i += blockDim.x) {
        s[i] = xt[i] * sign[base + i] * sc;
    }
    __syncthreads();

    for (uint32_t len = 1u; len < had_block; len <<= 1) {
        for (uint32_t idx = threadIdx.x; idx < (had_block >> 1); idx += blockDim.x) {
            uint32_t grp = idx / len;
            uint32_t j   = idx - grp * len;
            uint32_t i0  = grp * (len << 1) + j;
            uint32_t i1  = i0 + len;
            float u = s[i0], v = s[i1];
            s[i0] = u + v;
            s[i1] = u - v;
        }
        __syncthreads();
    }
    for (uint32_t i = threadIdx.x; i < had_block; i += blockDim.x) {
        ot[i] = s[i];
    }
}

/* Quantize [T, K] f32 -> Q8_0 (act_d [T, K/32] f16-in-u32, act_qs [T, K] i8) */
__global__ void k_quant_q8(
    const float * __restrict__ x, uint32_t * __restrict__ act_d, int8_t * __restrict__ act_qs,
    uint32_t K
) {
    const uint32_t blk  = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t n_q8 = K >> 5;
    float v = x[(size_t)t * K + blk * 32u + lane];
    float amax = fabsf(v);
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    float d = amax / 127.0f;
    __half dh_h = __float2half(d);
    uint16_t dh16 = __half_as_ushort(dh_h);
    float dh = __half2float(dh_h);
    float id = dh > 0.0f ? (1.0f / dh) : 0.0f;
    int q = __float2int_rn(v * id);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    if (lane == 0u) act_d[(size_t)t * n_q8 + blk] = (uint32_t)dh16;
    act_qs[(size_t)t * K + blk * 32u + lane] = (int8_t)q;
}

/* Tiny f32 matmul for DeltaNet alpha/beta: out[t, r] = dot(W[r], x[t]) */
__global__ void k_mm_f32(
    const float * __restrict__ W, const float * __restrict__ x, float * __restrict__ out,
    uint32_t K, uint32_t Mr
) {
    const uint32_t r = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t lane = threadIdx.x & 31u;
    const float *wr = W + (size_t)r * K;
    const float *xt = x + (size_t)t * K;
    float s = 0.0f;
    for (uint32_t i = lane; i < K; i += 32u) s += wr[i] * xt[i];
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, off);
    if (lane == 0u) out[(size_t)t * Mr + r] = s;
}

/* Causal Conv1D + SiLU + state shift (single token step t) */
__global__ void k_conv1d_silu(
    float * __restrict__ cs, const float * __restrict__ in_row,
    const float * __restrict__ conv_w, float * __restrict__ w_conv,
    uint32_t CH, uint32_t CK
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CH) return;
    const float *w = conv_w + (size_t)c * CK;
    float s = 0.0f;
    for (uint32_t k = 0; k + 1u < CK; k++) s += cs[(size_t)k * CH + c] * w[k];
    float x_cur = in_row[c];
    s += x_cur * w[CK - 1u];
    w_conv[c] = d_silu(s);
    for (uint32_t k = 0; k + 2u < CK; k++) cs[(size_t)k * CH + c] = cs[(size_t)(k + 1u) * CH + c];
    if (CK >= 2u) cs[(size_t)(CK - 2u) * CH + c] = x_cur;
}

/* L2-norm on 2*HKk heads of width S in w_conv */
__global__ void k_l2norm_heads(float * __restrict__ w_conv, uint32_t S, float eps) {
    const uint32_t h = blockIdx.x;
    float *x = w_conv + (size_t)h * S;
    double sum = 0.0;
    for (uint32_t i = threadIdx.x; i < S; i += blockDim.x) {
        double v = (double)x[i];
        sum += v * v;
    }
    __shared__ double s_sum[8];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0u) s_sum[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        double tot = 0.0;
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t k = 0; k < nw; k++) tot += s_sum[k];
        float nr = sqrtf((float)tot);
        s_sum[0] = (double)(1.0f / (nr > eps ? nr : eps));
    }
    __syncthreads();
    float sc = (float)s_sum[0];
    for (uint32_t i = threadIdx.x; i < S; i += blockDim.x) x[i] *= sc;
}

/* Fused Gated DeltaNet SxS recurrence + gated RMSNorm + SiLU(z) + gdn_grouped scatter
 * Grid = (HV), Block = (S) (S=128) */
__global__ void k_deltanet_step(
    float * __restrict__ st,
    const float * __restrict__ w_conv,
    const float * __restrict__ al, const float * __restrict__ be,
    const float * __restrict__ dt, const float * __restrict__ ssm_a,
    const float * __restrict__ ssm_norm,
    const float * __restrict__ z_row,
    float * __restrict__ o_row,
    uint32_t HV, uint32_t HKk, uint32_t S, uint32_t KD, float eps, int gdn_grouped
) {
    const uint32_t h = blockIdx.x;
    const uint32_t j = threadIdx.x;
    if (j >= S) return;

    const float *q = w_conv + (size_t)(h % HKk) * S;
    const float *k = w_conv + KD + (size_t)(h % HKk) * S;
    const float *v = w_conv + 2u * KD + (size_t)h * S;

    __shared__ float s_q[256], s_k[256], s_o[256];
    s_q[j] = q[j];
    s_k[j] = k[j];
    __syncthreads();

    float beta = d_sigmoid(be[h]);
    float g = d_softplus(al[h] + dt[h]) * ssm_a[h];
    float eg = expf(g);
    float oscale = rsqrtf((float)S);

    float *row = st + ((size_t)h * S + j) * S;
    float a = 0.0f;
    for (uint32_t i = 0; i < S; i++) {
        float r = row[i] * eg;
        row[i] = r;
        a += r * s_k[i];
    }
    float delta = (v[j] - a) * beta;
    float b = 0.0f;
    for (uint32_t i = 0; i < S; i++) {
        float r = row[i] + s_k[i] * delta;
        row[i] = r;
        b += r * s_q[i];
    }
    float oh_j = b * oscale;
    s_o[j] = oh_j;
    __syncthreads();

    /* RMSNorm over s_o[0..S-1] in double */
    double sq = (double)oh_j * (double)oh_j;
    __shared__ double s_rms[8];
    uint32_t lane = j & 31u, wid = j >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0u) s_rms[wid] = sq;
    __syncthreads();
    if (j == 0u) {
        double tot = 0.0;
        uint32_t nw = (S + 31u) >> 5;
        for (uint32_t m = 0; m < nw; m++) tot += s_rms[m];
        s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)S) + eps));
    }
    __syncthreads();
    float sc = (float)s_rms[0];
    float out_v = (oh_j * sc) * ssm_norm[j] * d_silu(z_row[(size_t)h * S + j]);

    uint32_t dst_h = h;
    if (gdn_grouped) {
        uint32_t rep = HV / HKk;
        uint32_t nk  = h % HKk;
        uint32_t r   = h / HKk;
        dst_h = r + rep * nk;
    }
    o_row[(size_t)dst_h * S + j] = out_v;
}

/* In-place orthogonal normalized Walsh-Hadamard transform (H^T H = I, D=128 or 256) */
__device__ __forceinline__ void d_fwht_inplace(float *s, uint32_t D, uint32_t i) {
    s[i] *= rsqrtf((float)D);
    __syncthreads();
    for (uint32_t len = 1u; len < D; len <<= 1) {
        if ((i & len) == 0u) {
            float u = s[i], v = s[i + len];
            s[i] = u + v;
            s[i + len] = u - v;
        }
        __syncthreads();
    }
}

/* Pack Hadamard-rotated head vector s[0..D-1] into 1.58-bit Ternary TurboQuant:
 * 4 trits {-1, 0, +1} per byte (D/4 bytes) + 1 fp16 scale = 7.76x smaller than FP16! */
__device__ __forceinline__ void d_turboquant_pack(
    float *s, uint8_t *dst_q, __half *dst_s, uint32_t D, uint32_t i
) {
    d_fwht_inplace(s, D, i);
    float av = fabsf(s[i]);
    __shared__ float s_red[8];
    __shared__ uint8_t s_code[256];
    uint32_t lane = i & 31u, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) av += __shfl_xor_sync(0xFFFFFFFFu, av, off);
    if (lane == 0u) s_red[wid] = av;
    __syncthreads();
    if (i == 0u) {
        float tot = 0.0f;
        uint32_t nw = (D + 31u) >> 5;
        for (uint32_t m = 0; m < nw; m++) tot += s_red[m];
        s_red[0] = tot / (float)D;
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

/* QK-Norm + IMROPE/YaRN + Hadamarized 1.58-bit Ternary TurboQuant KV store (CUDA-Graph safe!) */
__global__ void k_qk_norm_rope_kv(
    float * __restrict__ q_buf, float * __restrict__ k_buf, const float * __restrict__ v_buf,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm,
    uint8_t * __restrict__ kc_q, __half * __restrict__ kc_s,
    uint8_t * __restrict__ vc_q, __half * __restrict__ vc_s,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t KW,
    uint32_t n_rot, const uint32_t * __restrict__ d_pos, uint32_t t_off, float eps, float rope_base,
    int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale,
    float llama4_beta, uint32_t llama4_orig_ctx
) {
    const uint32_t pos = *d_pos + t_off;
    const uint32_t bid = blockIdx.x;
    const uint32_t i   = threadIdx.x;
    if (i >= D) return;

    int is_k = (bid >= H);
    uint32_t h = is_k ? (bid - H) : bid;
    float *vec = is_k ? (k_buf + (size_t)h * D) : (q_buf + (size_t)h * QS);
    const float *nw = is_k ? k_norm : q_norm;

    __shared__ float s_v[256];
    float val = vec[i];
    if (nw) {
        double sq = (double)val * (double)val;
        __shared__ double s_rms[8];
        uint32_t lane = i & 31u, wid = i >> 5;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0u) s_rms[wid] = sq;
        __syncthreads();
        if (i == 0u) {
            double tot = 0.0;
            uint32_t nw_cnt = (D + 31u) >> 5;
            for (uint32_t m = 0; m < nw_cnt; m++) tot += s_rms[m];
            s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)D) + eps));
        }
        __syncthreads();
        s_v[i] = (val * (float)s_rms[0]) * nw[i];
    } else {
        s_v[i] = val;
    }
    __syncthreads();

    uint32_t half_r = n_rot >> 1;
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)n_rot);
        float th = (float)theta, ms = 1.0f;
        if (yarn) {
            float ti = y_fs * th;
            float orig = th;
            th = ti;
            ms = y_attn;
            if (y_ext != 0.0f) {
                float den = y_corr1 - y_corr0;
                float y = ((float)i - y_corr0) / (den > 0.001f ? den : 0.001f);
                float ramp = (1.0f - fminf(fmaxf(y, 0.0f), 1.0f)) * y_ext;
                th = ti * (1.0f - ramp) + orig * ramp;
                ms = y_mscale;
            }
        }
        float sn = sinf(th) * ms, cs = cosf(th) * ms;
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i] = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (!is_k && llama4_beta > 0.0f && llama4_orig_ctx > 0u) {
        s_v[i] *= awzeal_llama4_attn_scale_dev((int32_t)pos, (int32_t)llama4_orig_ctx, llama4_beta);
    }
    vec[i] = s_v[i];
    if (is_k) {
        uint32_t D4 = D >> 2;
        size_t head_idx = (size_t)pos * HK + h;
        d_turboquant_pack(s_v, kc_q + head_idx * D4, kc_s + head_idx, D, i);
        __syncthreads();
        s_v[i] = v_buf[(size_t)h * D + i];
        __syncthreads();
        d_turboquant_pack(s_v, vc_q + head_idx * D4, vc_s + head_idx, D, i);
    }
}

/* Online-Softmax GQA Attention over Hadamarized 1.58-bit Ternary TurboQuant KV Cache */
__global__ void k_gqa_attn(
    const float * __restrict__ q_buf,
    const uint8_t * __restrict__ kc_q, const __half * __restrict__ kc_s,
    const uint8_t * __restrict__ vc_q, const __half * __restrict__ vc_s,
    float * __restrict__ o_buf,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t KW,
    const uint32_t * __restrict__ d_pos, uint32_t t_off, int dense
) {
    const uint32_t n_pos = *d_pos + t_off + 1u;
    const uint32_t h  = blockIdx.x;
    const uint32_t i  = threadIdx.x;
    if (i >= D) return;

    const uint32_t kh = h / (H / HK);
    const float *q    = q_buf + (size_t)h * QS;
    const float *gate = q + D;
    const float kq_scale = rsqrtf((float)D);
    const uint32_t D4 = D >> 2;
    const uint32_t byte_i = i >> 2;
    const uint32_t shift_i = (i & 3u) * 2u;

    __shared__ float s_q[256];
    s_q[i] = q[i];
    __syncthreads();
    d_fwht_inplace(s_q, D, i);
    const float q_i = s_q[i];

    float m_max = -3.0e38f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;

    __shared__ float s_dot[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    uint32_t nw = (D + 31u) >> 5;

    for (uint32_t p = 0; p < n_pos; p++) {
        size_t head_idx = (size_t)p * HK + kh;
        float ks = __half2float(kc_s[head_idx]);
        float vs = __half2float(vc_s[head_idx]);
        int kt = (int)((kc_q[head_idx * D4 + byte_i] >> shift_i) & 3u) - 1;
        int vt = (int)((vc_q[head_idx * D4 + byte_i] >> shift_i) & 3u) - 1;
        float prod = ((float)kt * ks) * q_i;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0u) s_dot[wid] = prod;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nw; k++) tot += s_dot[k];
            s_dot[0] = tot * kq_scale;
        }
        __syncthreads();
        float s = s_dot[0];
        float m_new = fmaxf(m_max, s);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(s - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc_o = acc_o * exp_old + exp_cur * ((float)vt * vs);
        m_max = m_new;
    }
    s_q[i] = acc_o / l_sum;
    __syncthreads();
    d_fwht_inplace(s_q, D, i);
    float out_v = s_q[i];
    if (!dense) out_v *= d_sigmoid(gate[i]);
    o_buf[(size_t)h * D + i] = out_v;
}

/* Exact FP16 KV store (no 1.58-bit TurboQuant quantization; used for mixed Q8_0 models / AWZEAL_KV_FP16=1) */
__global__ void k_qk_norm_rope_kv_f16(
    float * __restrict__ q_buf, float * __restrict__ k_buf, const float * __restrict__ v_buf,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm,
    __half * __restrict__ kc_f16, __half * __restrict__ vc_f16,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t KW,
    uint32_t n_rot, const uint32_t * __restrict__ d_pos, uint32_t t_off, float eps, float rope_base,
    int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale,
    float llama4_beta, uint32_t llama4_orig_ctx
) {
    const uint32_t pos = *d_pos + t_off;
    const uint32_t bid = blockIdx.x;
    const uint32_t i   = threadIdx.x;
    if (i >= D) return;

    int is_k = (bid >= H);
    uint32_t h = is_k ? (bid - H) : bid;
    float *vec = is_k ? (k_buf + (size_t)h * D) : (q_buf + (size_t)h * QS);
    const float *nw = is_k ? k_norm : q_norm;

    __shared__ float s_v[256];
    float val = vec[i];
    if (nw) {
        double sq = (double)val * (double)val;
        __shared__ double s_rms[8];
        uint32_t lane = i & 31u, wid = i >> 5;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0u) s_rms[wid] = sq;
        __syncthreads();
        if (i == 0u) {
            double tot = 0.0;
            uint32_t nw_cnt = (D + 31u) >> 5;
            for (uint32_t m = 0; m < nw_cnt; m++) tot += s_rms[m];
            s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)D) + eps));
        }
        __syncthreads();
        s_v[i] = (val * (float)s_rms[0]) * nw[i];
    } else {
        s_v[i] = val;
    }
    __syncthreads();

    uint32_t half_r = n_rot >> 1;
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)n_rot);
        float th = (float)theta, ms = 1.0f;
        if (yarn) {
            float ti = y_fs * th;
            float orig = th;
            th = ti;
            ms = y_attn;
            if (y_ext != 0.0f) {
                float den = y_corr1 - y_corr0;
                float y = ((float)i - y_corr0) / (den > 0.001f ? den : 0.001f);
                float ramp = (1.0f - fminf(fmaxf(y, 0.0f), 1.0f)) * y_ext;
                th = ti * (1.0f - ramp) + orig * ramp;
                ms = y_mscale;
            }
        }
        float sn = sinf(th) * ms, cs = cosf(th) * ms;
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i] = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (!is_k && llama4_beta > 0.0f && llama4_orig_ctx > 0u) {
        s_v[i] *= awzeal_llama4_attn_scale_dev((int32_t)pos, (int32_t)llama4_orig_ctx, llama4_beta);
    }
    vec[i] = s_v[i];
    if (is_k) {
        size_t head_idx = (size_t)pos * HK + h;
        kc_f16[head_idx * D + i] = __float2half_rn(s_v[i]);
        vc_f16[head_idx * D + i] = __float2half_rn(v_buf[(size_t)h * D + i]);
    }
}

/* Online-Softmax GQA Attention over exact FP16 KV Cache */
__global__ void k_gqa_attn_f16(
    const float * __restrict__ q_buf,
    const __half * __restrict__ kc_f16, const __half * __restrict__ vc_f16,
    float * __restrict__ o_buf,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t KW,
    const uint32_t * __restrict__ d_pos, uint32_t t_off, int dense
) {
    const uint32_t n_pos = *d_pos + t_off + 1u;
    const uint32_t h  = blockIdx.x;
    const uint32_t i  = threadIdx.x;
    if (i >= D) return;

    const uint32_t kh = h / (H / HK);
    const float *q    = q_buf + (size_t)h * QS;
    const float *gate = q + D;
    const float kq_scale = rsqrtf((float)D);
    const float q_i = q[i];

    float m_max = -3.0e38f;
    float l_sum = 0.0f;
    float acc_o = 0.0f;

    __shared__ float s_dot[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    uint32_t nw = (D + 31u) >> 5;

    for (uint32_t p = 0; p < n_pos; p++) {
        size_t head_idx = (size_t)p * HK + kh;
        float kv = __half2float(kc_f16[head_idx * D + i]);
        float vv = __half2float(vc_f16[head_idx * D + i]);
        float prod = kv * q_i;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0u) s_dot[wid] = prod;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nw; k++) tot += s_dot[k];
            s_dot[0] = tot * kq_scale;
        }
        __syncthreads();
        float s = s_dot[0];
        float m_new = fmaxf(m_max, s);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(s - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc_o = acc_o * exp_old + exp_cur * vv;
        m_max = m_new;
    }
    float out_v = acc_o / l_sum;
    if (!dense) out_v *= d_sigmoid(gate[i]);
    o_buf[(size_t)h * D + i] = out_v;
}

/* ── Batched Prefill RoPE/KV + Tiled FlashAttention-2 GQA Prefill (T > 1) ── */

/* Batched QK-Norm + NEOX/YaRN RoPE + llama_4_scaling + FP16 KV write for all T tokens in 1 launch */
__global__ void k_qk_norm_rope_kv_f16_batch(
    float * __restrict__ q_buf, float * __restrict__ k_buf, const float * __restrict__ v_buf,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm,
    __half * __restrict__ kc_f16, __half * __restrict__ vc_f16,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t KW,
    uint32_t n_rot, uint32_t base_pos, float eps, float rope_base,
    int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale,
    float llama4_beta, uint32_t llama4_orig_ctx
) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t   = blockIdx.y;
    const uint32_t i   = threadIdx.x;
    if (i >= D) return;

    const uint32_t pos = base_pos + t;
    const int is_k = (bid >= H);
    const uint32_t h = is_k ? (bid - H) : bid;
    float *vec = is_k
        ? (k_buf + (size_t)t * KW + (size_t)h * D)
        : (q_buf + (size_t)t * QW + (size_t)h * QS);
    const float *nw = is_k ? k_norm : q_norm;

    __shared__ float s_v[256];
    float val = vec[i];
    if (nw) {
        double sq = (double)val * (double)val;
        __shared__ double s_rms[8];
        uint32_t lane = i & 31u, wid = i >> 5;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0u) s_rms[wid] = sq;
        __syncthreads();
        if (i == 0u) {
            double tot = 0.0;
            uint32_t nw_cnt = (D + 31u) >> 5;
            for (uint32_t m = 0; m < nw_cnt; m++) tot += s_rms[m];
            s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)D) + eps));
        }
        __syncthreads();
        s_v[i] = (val * (float)s_rms[0]) * nw[i];
    } else {
        s_v[i] = val;
    }
    __syncthreads();

    uint32_t half_r = n_rot >> 1;
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)n_rot);
        float th = (float)theta, ms = 1.0f;
        if (yarn) {
            float ti = y_fs * th;
            float orig = th;
            th = ti;
            ms = y_attn;
            if (y_ext != 0.0f) {
                float den = y_corr1 - y_corr0;
                float y = ((float)i - y_corr0) / (den > 0.001f ? den : 0.001f);
                float ramp = (1.0f - fminf(fmaxf(y, 0.0f), 1.0f)) * y_ext;
                th = ti * (1.0f - ramp) + orig * ramp;
                ms = y_mscale;
            }
        }
        float sn = sinf(th) * ms, cs = cosf(th) * ms;
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i] = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (!is_k && llama4_beta > 0.0f && llama4_orig_ctx > 0u) {
        s_v[i] *= awzeal_llama4_attn_scale_dev((int32_t)pos, (int32_t)llama4_orig_ctx, llama4_beta);
    }
    vec[i] = s_v[i];
    if (is_k) {
        size_t head_idx = (size_t)pos * HK + h;
        kc_f16[head_idx * D + i] = __float2half_rn(s_v[i]);
        vc_f16[head_idx * D + i] = __float2half_rn(v_buf[(size_t)t * KW + (size_t)h * D + i]);
    }
}

/* Fallback batched FP16 GQA attention for arbitrary head_dim not in {64, 128, 256} */
__global__ void k_gqa_attn_f16_batch(
    const float * __restrict__ q_rows,
    const __half * __restrict__ kc_f16, const __half * __restrict__ vc_f16,
    float * __restrict__ o_rows,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t OW,
    uint32_t base_pos, int dense
) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t i = threadIdx.x;
    if (i >= D) return;

    const uint32_t n_pos = base_pos + t + 1u;
    const uint32_t kh = h / (H / HK);
    const float *q    = q_rows + (size_t)t * QW + (size_t)h * QS;
    const float *gate = q + D;
    const float kq_scale = rsqrtf((float)D);
    const float q_i = q[i];

    float m_max = -3.0e38f, l_sum = 0.0f, acc_o = 0.0f;
    __shared__ float s_dot[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    uint32_t nw = (D + 31u) >> 5;

    for (uint32_t p = 0; p < n_pos; p++) {
        size_t head_idx = (size_t)p * HK + kh;
        float kv = __half2float(kc_f16[head_idx * D + i]);
        float vv = __half2float(vc_f16[head_idx * D + i]);
        float prod = kv * q_i;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0u) s_dot[wid] = prod;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nw; k++) tot += s_dot[k];
            s_dot[0] = tot * kq_scale;
        }
        __syncthreads();
        float s = s_dot[0];
        float m_new = fmaxf(m_max, s);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(s - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc_o = acc_o * exp_old + exp_cur * vv;
        m_max = m_new;
    }
    float out_v = acc_o / l_sum;
    if (!dense) out_v *= d_sigmoid(gate[i]);
    o_rows[(size_t)t * OW + (size_t)h * D + i] = out_v;
}

template <uint32_t H2L>
__device__ __forceinline__ void cp_h2_vec(__half2 *dst, const __half2 *src) {
    #pragma unroll
    for (uint32_t c = 0u; c < H2L; c++) dst[c] = src[c];
}
template <>
__device__ __forceinline__ void cp_h2_vec<2u>(__half2 *dst, const __half2 *src) {
    *reinterpret_cast<uint2 *>(dst) = *reinterpret_cast<const uint2 *>(src);
}
template <>
__device__ __forceinline__ void cp_h2_vec<4u>(__half2 *dst, const __half2 *src) {
    *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
}

/* Tiled Shared-Memory FlashAttention-2 GQA Prefill Kernel (FP16 KV):
 *   - 8 warps/block (256 threads), 1 warp per query token (BQ = 8), BKV = 32 KV rows/tile
 *   - Q and O live 100% in registers (4 floats/lane for D=128)
 *   - Coalesced 64b/128b K/V tile loads into 16 KiB shared memory (8x KV bandwidth reuse!)
 *   - Zero __syncthreads() inside the per-KV-pos loop (warp-shuffle dot products only!)
 *   - Exact causal triangle skipping + supports both dense (Mistral 3/Qwen3) & gated (Qwen3.5/Bonsai) */
template <uint32_t D_CONST, uint32_t BKV = 32u>
__global__ void k_gqa_attn_f16_prefill(
    const float * __restrict__ q_rows,
    const __half * __restrict__ kc_f16, const __half * __restrict__ vc_f16,
    float * __restrict__ o_rows,
    uint32_t H, uint32_t HK, uint32_t QS, uint32_t QW, uint32_t OW,
    uint32_t base_pos, uint32_t T, int dense
) {
    constexpr uint32_t EPL = D_CONST >> 5;
    constexpr uint32_t H2L = EPL >> 1;

    const uint32_t h    = blockIdx.x;
    const uint32_t tid  = threadIdx.x; /* 0..255 */
    const uint32_t wid  = tid >> 5;    /* 0..7 (1 warp = 1 query token) */
    const uint32_t lane = tid & 31u;   /* 0..31 */
    const uint32_t t0   = blockIdx.y * 8u;
    const uint32_t t    = t0 + wid;
    const uint32_t kh   = h / (H / HK);

    __shared__ __half2 s_K[BKV][D_CONST >> 1];
    __shared__ __half2 s_V[BKV][D_CONST >> 1];

    float q_r[EPL];
    float o_r[EPL];
    #pragma unroll
    for (uint32_t k = 0u; k < EPL; k++) o_r[k] = 0.0f;

    const float kq_scale = rsqrtf((float)D_CONST);
    const float *q_ptr = (t < T) ? (q_rows + (size_t)t * QW + (size_t)h * QS) : NULL;
    if (t < T) {
        const float *ql = q_ptr + lane * EPL;
        #pragma unroll
        for (uint32_t k = 0u; k < EPL; k++) q_r[k] = ql[k] * kq_scale;
    }

    float m_max = -3.0e38f;
    float l_sum = 0.0f;

    const uint32_t t_block_end = (t0 + 8u < T) ? (t0 + 7u) : (T - 1u);
    const uint32_t max_n_pos   = base_pos + t_block_end + 1u;
    const uint32_t my_n_pos    = base_pos + t + 1u;

    for (uint32_t kv_start = 0u; kv_start < max_n_pos; kv_start += BKV) {
        const uint32_t tile_len = (max_n_pos - kv_start < BKV) ? (max_n_pos - kv_start) : BKV;
        for (uint32_t r = wid; r < tile_len; r += 8u) {
            size_t head_idx = (size_t)(kv_start + r) * HK + kh;
            cp_h2_vec<H2L>(&s_K[r][lane * H2L], reinterpret_cast<const __half2 *>(kc_f16 + head_idx * D_CONST) + lane * H2L);
            cp_h2_vec<H2L>(&s_V[r][lane * H2L], reinterpret_cast<const __half2 *>(vc_f16 + head_idx * D_CONST) + lane * H2L);
        }
        __syncthreads();

        if (t < T && kv_start < my_n_pos) {
            const uint32_t my_end = (my_n_pos - kv_start < tile_len) ? (my_n_pos - kv_start) : tile_len;
            #pragma unroll 4
            for (uint32_t j = 0u; j < my_end; j++) {
                float dot = 0.0f;
                const __half2 *sk = &s_K[j][lane * H2L];
                #pragma unroll
                for (uint32_t c = 0u; c < H2L; c++) {
                    float2 kv = __half22float2(sk[c]);
                    dot = fmaf(kv.x, q_r[2u * c], dot);
                    dot = fmaf(kv.y, q_r[2u * c + 1u], dot);
                }
                for (int off = 16; off > 0; off >>= 1) {
                    dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
                }
                float m_new   = fmaxf(m_max, dot);
                float exp_old = expf(m_max - m_new);
                float exp_cur = expf(dot - m_new);
                l_sum = l_sum * exp_old + exp_cur;
                const __half2 *sv = &s_V[j][lane * H2L];
                #pragma unroll
                for (uint32_t c = 0u; c < H2L; c++) {
                    float2 vv = __half22float2(sv[c]);
                    o_r[2u * c]      = fmaf(exp_cur, vv.x, o_r[2u * c] * exp_old);
                    o_r[2u * c + 1u] = fmaf(exp_cur, vv.y, o_r[2u * c + 1u] * exp_old);
                }
                m_max = m_new;
            }
        }
        __syncthreads();
    }

    if (t < T) {
        const float inv_l = 1.0f / l_sum;
        const float *gate = q_ptr + D_CONST + lane * EPL;
        float *o_dst = o_rows + (size_t)t * OW + (size_t)h * D_CONST + lane * EPL;
        #pragma unroll
        for (uint32_t k = 0u; k < EPL; k++) {
            float out_v = o_r[k] * inv_l;
            if (!dense) out_v *= d_sigmoid(gate[k]);
            o_dst[k] = out_v;
        }
    }
}

static void gpu_launch_gqa_attn_f16_prefill(
    cudaStream_t stream,
    const float *q_rows, const __half *kc_f16, const __half *vc_f16, float *o_rows,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t OW,
    uint32_t base_pos, uint32_t T, int dense
) {
    dim3 grid(H, (T + 7u) >> 3, 1u);
    if (D == 128u) {
        k_gqa_attn_f16_prefill<128u, 32u><<<grid, 256, 0, stream>>>(
            q_rows, kc_f16, vc_f16, o_rows, H, HK, QS, QW, OW, base_pos, T, dense);
    } else if (D == 64u) {
        k_gqa_attn_f16_prefill<64u, 32u><<<grid, 256, 0, stream>>>(
            q_rows, kc_f16, vc_f16, o_rows, H, HK, QS, QW, OW, base_pos, T, dense);
    } else if (D == 256u) {
        k_gqa_attn_f16_prefill<256u, 32u><<<grid, 256, 0, stream>>>(
            q_rows, kc_f16, vc_f16, o_rows, H, HK, QS, QW, OW, base_pos, T, dense);
    } else {
        k_gqa_attn_f16_batch<<<dim3(H, T, 1u), D, 0, stream>>>(
            q_rows, kc_f16, vc_f16, o_rows, H, HK, D, QS, QW, OW, base_pos, dense);
    }
}

/* Batched QK-Norm + RoPE + 1.58-bit TurboQuant KV write for T > 1 (zero regression on Bonsai-4B/27B) */
__global__ void k_qk_norm_rope_kv_batch(
    float * __restrict__ q_buf, float * __restrict__ k_buf, const float * __restrict__ v_buf,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm,
    uint8_t * __restrict__ kc_q, __half * __restrict__ kc_s,
    uint8_t * __restrict__ vc_q, __half * __restrict__ vc_s,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t KW,
    uint32_t n_rot, uint32_t base_pos, float eps, float rope_base,
    int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale,
    float llama4_beta, uint32_t llama4_orig_ctx
) {
    const uint32_t bid = blockIdx.x;
    const uint32_t t   = blockIdx.y;
    const uint32_t i   = threadIdx.x;
    if (i >= D) return;

    const uint32_t pos = base_pos + t;
    const int is_k = (bid >= H);
    const uint32_t h = is_k ? (bid - H) : bid;
    float *vec = is_k
        ? (k_buf + (size_t)t * KW + (size_t)h * D)
        : (q_buf + (size_t)t * QW + (size_t)h * QS);
    const float *nw = is_k ? k_norm : q_norm;

    __shared__ float s_v[256];
    float val = vec[i];
    if (nw) {
        double sq = (double)val * (double)val;
        __shared__ double s_rms[8];
        uint32_t lane = i & 31u, wid = i >> 5;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0u) s_rms[wid] = sq;
        __syncthreads();
        if (i == 0u) {
            double tot = 0.0;
            uint32_t nw_cnt = (D + 31u) >> 5;
            for (uint32_t m = 0; m < nw_cnt; m++) tot += s_rms[m];
            s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)D) + eps));
        }
        __syncthreads();
        s_v[i] = (val * (float)s_rms[0]) * nw[i];
    } else {
        s_v[i] = val;
    }
    __syncthreads();

    uint32_t half_r = n_rot >> 1;
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)n_rot);
        float th = (float)theta, ms = 1.0f;
        if (yarn) {
            float ti = y_fs * th;
            float orig = th;
            th = ti;
            ms = y_attn;
            if (y_ext != 0.0f) {
                float den = y_corr1 - y_corr0;
                float y = ((float)i - y_corr0) / (den > 0.001f ? den : 0.001f);
                float ramp = (1.0f - fminf(fmaxf(y, 0.0f), 1.0f)) * y_ext;
                th = ti * (1.0f - ramp) + orig * ramp;
                ms = y_mscale;
            }
        }
        float sn = sinf(th) * ms, cs = cosf(th) * ms;
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i] = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (!is_k && llama4_beta > 0.0f && llama4_orig_ctx > 0u) {
        s_v[i] *= awzeal_llama4_attn_scale_dev((int32_t)pos, (int32_t)llama4_orig_ctx, llama4_beta);
    }
    vec[i] = s_v[i];
    if (is_k) {
        uint32_t D4 = D >> 2;
        size_t head_idx = (size_t)pos * HK + h;
        d_turboquant_pack(s_v, kc_q + head_idx * D4, kc_s + head_idx, D, i);
        __syncthreads();
        s_v[i] = v_buf[(size_t)t * KW + (size_t)h * D + i];
        __syncthreads();
        d_turboquant_pack(s_v, vc_q + head_idx * D4, vc_s + head_idx, D, i);
    }
}

/* Batched GQA Attention over 1.58-bit TurboQuant KV Cache for T > 1 */
__global__ void k_gqa_attn_batch(
    const float * __restrict__ q_rows,
    const uint8_t * __restrict__ kc_q, const __half * __restrict__ kc_s,
    const uint8_t * __restrict__ vc_q, const __half * __restrict__ vc_s,
    float * __restrict__ o_rows,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t OW,
    uint32_t base_pos, int dense
) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t i = threadIdx.x;
    if (i >= D) return;

    const uint32_t n_pos = base_pos + t + 1u;
    const uint32_t kh = h / (H / HK);
    const float *q    = q_rows + (size_t)t * QW + (size_t)h * QS;
    const float *gate = q + D;
    const float kq_scale = rsqrtf((float)D);
    const uint32_t D4 = D >> 2;
    const uint32_t byte_i = i >> 2;
    const uint32_t shift_i = (i & 3u) * 2u;

    __shared__ float s_q[256];
    s_q[i] = q[i];
    __syncthreads();
    d_fwht_inplace(s_q, D, i);
    const float q_i = s_q[i];

    float m_max = -3.0e38f, l_sum = 0.0f, acc_o = 0.0f;
    __shared__ float s_dot[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    uint32_t nw = (D + 31u) >> 5;

    for (uint32_t p = 0; p < n_pos; p++) {
        size_t head_idx = (size_t)p * HK + kh;
        float ks = __half2float(kc_s[head_idx]);
        float vs = __half2float(vc_s[head_idx]);
        int kt = (int)((kc_q[head_idx * D4 + byte_i] >> shift_i) & 3u) - 1;
        int vt = (int)((vc_q[head_idx * D4 + byte_i] >> shift_i) & 3u) - 1;
        float prod = ((float)kt * ks) * q_i;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0u) s_dot[wid] = prod;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nw; k++) tot += s_dot[k];
            s_dot[0] = tot * kq_scale;
        }
        __syncthreads();
        float s = s_dot[0];
        float m_new = fmaxf(m_max, s);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(s - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc_o = acc_o * exp_old + exp_cur * ((float)vt * vs);
        m_max = m_new;
    }
    s_q[i] = acc_o / l_sum;
    __syncthreads();
    d_fwht_inplace(s_q, D, i);
    float out_v = s_q[i];
    if (!dense) out_v *= d_sigmoid(gate[i]);
    o_rows[(size_t)t * OW + (size_t)h * D + i] = out_v;
}

/* ── Pre-Hadamard GPU LoRA Kernels (unrotated activation space, FP16 weights) ── */

#define BZ_GPU_LORA_MAX_RANK 256u
#define BZ_MOLORA_MAX_ROWS   (BZ_LORA_MAX_ADAPTERS + 1)

typedef struct {
    __half *d_a;   /* [rank, in_dim] FP16 (2x less VRAM & 2x decode bandwidth vs FP32) */
    __half *d_b;   /* [out_dim, rank] FP16 */
    int in_dim, out_dim, rank;
} GpuLoraMat;

typedef struct {
    int registered;
    float alpha;
    int rank;
    float scale;
    GpuLoraMat mat[64][BZ_LORA_N_TARGETS];
} GpuLoraAdapter;

typedef struct {
    int enabled;
    int n_experts;          /* 1..BZ_LORA_MAX_ADAPTERS */
    int has_base_slot;      /* 0 or 1; row n_experts is implicit identity base (delta = 0) */
    int top_k;              /* 1..n_rows */
    float temperature;      /* softmax temperature > 0 */
    int n_embd;
    __half *d_w[64];        /* [n_rows, n_embd] FP16 per layer */
    float  *d_b[64];        /* [n_rows] FP32 optional bias per layer */
    float  *d_gates;        /* [AWZEAL_PREFILL_TMAX * BZ_LORA_MAX_ADAPTERS] active gates */
    uint64_t *d_route_counts; /* [64 * BZ_MOLORA_MAX_ROWS] top-1 hardware route telemetry */
    int capture_xn_enabled;
    float  *d_capture_xn;   /* [64 * n_embd] FP32 captured last-token pre-attn d_xn */
} GpuMoLoraRouter;

__global__ void k_bz_lora_a(
    const __half * __restrict__ A,  /* [rank, in_dim] FP16 */
    const float * __restrict__ X,   /* [T, in_dim] FP32 */
    float * __restrict__ H,         /* [T, rank] FP32 */
    float eff_scale, uint32_t in_dim, uint32_t rank
) {
    const uint32_t r = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (r >= rank) return;
    const __half *ar = A + (size_t)r * in_dim;
    const float *xt = X + (size_t)t * in_dim;
    float acc = 0.0f;
    if ((in_dim & 1u) == 0u && (((uintptr_t)ar & 3u) == 0u) && (((uintptr_t)xt & 7u) == 0u)) {
        const __half2 *ar2 = (const __half2 *)ar;
        const float2 *xt2 = (const float2 *)xt;
        const uint32_t half_dim = in_dim >> 1;
        for (uint32_t k = threadIdx.x; k < half_dim; k += blockDim.x) {
            float2 av = __half22float2(ar2[k]);
            float2 xv = xt2[k];
            acc = fmaf(av.x, xv.x, acc);
            acc = fmaf(av.y, xv.y, acc);
        }
    } else {
        for (uint32_t k = threadIdx.x; k < in_dim; k += blockDim.x) {
            acc = fmaf(__half2float(ar[k]), xt[k], acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sw[8];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    if (lane == 0u) sw[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) H[(size_t)t * rank + r] = v * eff_scale;
    }
}

__global__ void k_bz_lora_b(
    const __half * __restrict__ B,  /* [out_dim, rank] FP16 */
    const float * __restrict__ H,   /* [T, rank] FP32 */
    float * __restrict__ Y,         /* [T, out_dim] FP32 */
    uint32_t out_dim, uint32_t rank
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= out_dim) return;
    const __half *br = B + (size_t)i * rank;
    const float *ht = H + (size_t)t * rank;
    float acc = 0.0f;
    if ((rank & 1u) == 0u && (((uintptr_t)br & 3u) == 0u) && (((uintptr_t)ht & 7u) == 0u)) {
        const __half2 *br2 = (const __half2 *)br;
        const float2 *ht2 = (const float2 *)ht;
        const uint32_t half_r = rank >> 1;
        for (uint32_t r = 0u; r < half_r; r++) {
            float2 bv = __half22float2(br2[r]);
            float2 hv = ht2[r];
            acc = fmaf(bv.x, hv.x, acc);
            acc = fmaf(bv.y, hv.y, acc);
        }
    } else {
        for (uint32_t r = 0u; r < rank; r++) {
            acc = fmaf(__half2float(br[r]), ht[r], acc);
        }
    }
    Y[(size_t)t * out_dim + i] += acc;
}

__global__ void k_bz_capture_last_xn(
    const float * __restrict__ X,   /* [T, E] FP32 */
    float * __restrict__ dst,       /* [64, E] FP32 */
    uint32_t layer, uint32_t E, uint32_t T
) {
    uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= E || T == 0u) return;
    dst[(size_t)layer * E + i] = X[(size_t)(T - 1u) * E + i];
}

__global__ void k_bz_molora_route(
    const __half * __restrict__ W,      /* [n_rows, E] FP16 */
    const float  * __restrict__ b,      /* [n_rows] FP32 (nullable) */
    const float  * __restrict__ X,      /* [T, E] FP32 */
    float        * __restrict__ gates,  /* [T, BZ_LORA_MAX_ADAPTERS] FP32 */
    uint64_t     * __restrict__ counts, /* [64, BZ_MOLORA_MAX_ROWS] */
    uint32_t E, int n_experts, int has_base, int top_k, float inv_temp, int layer
) {
    const uint32_t t = blockIdx.x;
    const int n_rows = n_experts + (has_base ? 1 : 0);
    const float *xt = X + (size_t)t * E;

    float acc[BZ_MOLORA_MAX_ROWS];
    #pragma unroll
    for (int r = 0; r < BZ_MOLORA_MAX_ROWS; r++) acc[r] = 0.0f;
    float x_sq = 0.0f;

    for (uint32_t k = threadIdx.x; k < E; k += blockDim.x) {
        float xv = xt[k];
        x_sq = fmaf(xv, xv, x_sq);
        for (int r = 0; r < n_rows; r++) {
            acc[r] = fmaf(__half2float(W[(size_t)r * E + k]), xv, acc[r]);
        }
    }

    __shared__ float s_buf[(BZ_MOLORA_MAX_ROWS + 1) * 8];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wid  = threadIdx.x >> 5;
    const uint32_t nw   = blockDim.x >> 5;

    for (int off = 16; off > 0; off >>= 1) x_sq += __shfl_down_sync(0xFFFFFFFFu, x_sq, off);
    if (lane == 0u) s_buf[BZ_MOLORA_MAX_ROWS * 8 + wid] = x_sq;
    for (int r = 0; r < n_rows; r++) {
        float v = acc[r];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) s_buf[r * 8 + wid] = v;
    }
    __syncthreads();

    if (threadIdx.x == 0u) {
        float tot_xsq = 0.0f;
        for (uint32_t w = 0; w < nw; w++) tot_xsq += s_buf[BZ_MOLORA_MAX_ROWS * 8 + w];
        float *gt = gates + (size_t)t * BZ_LORA_MAX_ADAPTERS;
        if (tot_xsq <= 1e-20f) {
            for (int aid = 0; aid < BZ_LORA_MAX_ADAPTERS; aid++) gt[aid] = 0.0f;
            return;
        }
        float logits[BZ_MOLORA_MAX_ROWS];
        float mx = -1e30f;
        for (int r = 0; r < n_rows; r++) {
            float sum = 0.0f;
            for (uint32_t w = 0; w < nw; w++) sum += s_buf[r * 8 + w];
            if (b) sum += b[r];
            float z = sum * inv_temp;
            logits[r] = z;
            if (z > mx) mx = z;
        }
        float probs[BZ_MOLORA_MAX_ROWS];
        float zsum = 0.0f;
        for (int r = 0; r < n_rows; r++) {
            float e = expf(logits[r] - mx);
            probs[r] = e;
            zsum += e;
        }
        float inv_zsum = (zsum > 1e-30f) ? (1.0f / zsum) : 0.0f;
        for (int r = 0; r < n_rows; r++) probs[r] *= inv_zsum;

        int chosen[BZ_MOLORA_MAX_ROWS];
        for (int r = 0; r < n_rows; r++) chosen[r] = 0;
        int k_eff = (top_k < 1) ? 1 : (top_k > n_rows ? n_rows : top_k);
        int top1 = 0;
        float renorm = 0.0f;
        for (int ki = 0; ki < k_eff; ki++) {
            int best_r = -1;
            float best_p = -1.0f;
            for (int r = 0; r < n_rows; r++) {
                if (!chosen[r] && probs[r] > best_p) {
                    best_p = probs[r];
                    best_r = r;
                }
            }
            if (best_r >= 0) {
                chosen[best_r] = 1;
                if (ki == 0) top1 = best_r;
                renorm += best_p;
            }
        }
        float inv_renorm = (renorm > 1e-12f) ? (1.0f / renorm) : 0.0f;
        for (int aid = 0; aid < BZ_LORA_MAX_ADAPTERS; aid++) {
            if (aid < n_experts && chosen[aid]) {
                gt[aid] = probs[aid] * inv_renorm;
            } else {
                gt[aid] = 0.0f;
            }
        }
        if (counts && layer >= 0 && layer < 64) {
            atomicAdd((unsigned long long *)&counts[(size_t)layer * BZ_MOLORA_MAX_ROWS + (size_t)top1], 1ULL);
        }
    }
}

__global__ void k_bz_lora_a_gated(
    const __half * __restrict__ A,     /* [rank, in_dim] FP16 */
    const float  * __restrict__ X,     /* [T, in_dim] FP32 */
    float        * __restrict__ H,     /* [T, rank] FP32 */
    const float  * __restrict__ gates, /* [T, BZ_LORA_MAX_ADAPTERS] FP32 */
    int adapter_id, float eff_base, uint32_t in_dim, uint32_t rank
) {
    const uint32_t r = blockIdx.x;
    const uint32_t t = blockIdx.y;
    if (r >= rank) return;
    const float g = gates[(size_t)t * BZ_LORA_MAX_ADAPTERS + (size_t)adapter_id];
    if (g == 0.0f) return;
    const __half *ar = A + (size_t)r * in_dim;
    const float *xt = X + (size_t)t * in_dim;
    float acc = 0.0f;
    if ((in_dim & 1u) == 0u && (((uintptr_t)ar & 3u) == 0u) && (((uintptr_t)xt & 7u) == 0u)) {
        const __half2 *ar2 = (const __half2 *)ar;
        const float2 *xt2 = (const float2 *)xt;
        const uint32_t half_dim = in_dim >> 1;
        for (uint32_t k = threadIdx.x; k < half_dim; k += blockDim.x) {
            float2 av = __half22float2(ar2[k]);
            float2 xv = xt2[k];
            acc = fmaf(av.x, xv.x, acc);
            acc = fmaf(av.y, xv.y, acc);
        }
    } else {
        for (uint32_t k = threadIdx.x; k < in_dim; k += blockDim.x) {
            acc = fmaf(__half2float(ar[k]), xt[k], acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
    __shared__ float sw[8];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    if (lane == 0u) sw[wid] = acc;
    __syncthreads();
    if (wid == 0u) {
        float v = (lane < (blockDim.x >> 5)) ? sw[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xFFFFFFFFu, v, off);
        if (lane == 0u) H[(size_t)t * rank + r] = v * (eff_base * g);
    }
}

__global__ void k_bz_lora_b_gated(
    const __half * __restrict__ B,     /* [out_dim, rank] FP16 */
    const float  * __restrict__ H,     /* [T, rank] FP32 */
    float        * __restrict__ Y,     /* [T, out_dim] FP32 */
    const float  * __restrict__ gates, /* [T, BZ_LORA_MAX_ADAPTERS] FP32 */
    int adapter_id, uint32_t out_dim, uint32_t rank
) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= out_dim) return;
    const float g = gates[(size_t)t * BZ_LORA_MAX_ADAPTERS + (size_t)adapter_id];
    if (g == 0.0f) return;
    const __half *br = B + (size_t)i * rank;
    const float *ht = H + (size_t)t * rank;
    float acc = 0.0f;
    if ((rank & 1u) == 0u && (((uintptr_t)br & 3u) == 0u) && (((uintptr_t)ht & 7u) == 0u)) {
        const __half2 *br2 = (const __half2 *)br;
        const float2 *ht2 = (const float2 *)ht;
        const uint32_t half_r = rank >> 1;
        for (uint32_t r = 0u; r < half_r; r++) {
            float2 bv = __half22float2(br2[r]);
            float2 hv = ht2[r];
            acc = fmaf(bv.x, hv.x, acc);
            acc = fmaf(bv.y, hv.y, acc);
        }
    } else {
        for (uint32_t r = 0u; r < rank; r++) {
            acc = fmaf(__half2float(br[r]), ht[r], acc);
        }
    }
    Y[(size_t)t * out_dim + i] += acc;
}

/* ── GPU-Resident Model Context & Lifecycle ─────────────────────────────── */

typedef struct {
    int rec, slot;
    float *attn_norm, *post_norm;
    void *wq, *wk, *wv, *wo;
    uint32_t wq_t, wk_t, wv_t, wo_t;
    int wq_f, wk_f, wv_f, wo_f;
    float *q_norm, *k_norm;
    void *wqkv, *wgate, *wout;
    uint32_t wqkv_t, wgate_t, wout_t;
    int wqkv_f, wgate_f, wout_f;
    float *alpha, *beta, *conv, *dt, *ssm_a, *ssm_norm;
    void *fgate, *fup, *fdown;
    uint32_t fgate_t, fup_t, fdown_t;
    int fgate_f, fup_f, fdown_f;
} GpuLayer;

#define AWZEAL_SAMP_MAX_BATCH    8u
#define AWZEAL_SAMP_MAX_RECENT_B 256u
#define AWZEAL_SAMP_TOP_CAP      1024u
#define AWZEAL_SAMP_STAGE1_BLKS  64u

typedef struct {
    uint64_t seed[AWZEAL_SAMP_MAX_BATCH];
    float    temperature[AWZEAL_SAMP_MAX_BATCH];
    int32_t  top_k[AWZEAL_SAMP_MAX_BATCH];
    float    top_p[AWZEAL_SAMP_MAX_BATCH];
    float    min_p[AWZEAL_SAMP_MAX_BATCH];
    float    repeat_penalty[AWZEAL_SAMP_MAX_BATCH];
    float    presence_penalty[AWZEAL_SAMP_MAX_BATCH];
    uint32_t n_recent[AWZEAL_SAMP_MAX_BATCH];
    uint32_t do_sample[AWZEAL_SAMP_MAX_BATCH];
    int32_t  recent_ids[AWZEAL_SAMP_MAX_BATCH][AWZEAL_SAMP_MAX_RECENT_B];
} AwzealBatchSampleCtrl;

typedef struct {
    bz_model_desc_t desc;
    GpuLayer L[64];
    void *d_output;
    float *d_out_norm;
    float *d_sign[8];
    /* Persistent GPU state: 1.58-bit Hadamarized Ternary TurboQuant KV Cache (7.76x smaller than FP16!) */
    uint8_t *d_kc_q, *d_vc_q;
    __half  *d_kc_s, *d_vc_s;
    __half  *d_kc_f16, *d_vc_f16;
    int      kv_fp16;
    size_t   kv_q_bytes, kv_s_bytes, kv_f16_bytes, conv_bytes, ssm_bytes;
    float   *d_ssm, *d_conv;
    float   *d_ssm_bak, *d_conv_bak;
    /* Scratch buffers on GPU */
    float *d_x, *d_xn, *d_h, *d_big, *d_z, *d_g, *d_u, *d_o, *d_k, *d_v, *d_al, *d_be, *d_att, *d_wconv, *d_logits;
    uint32_t *d_act_d;
    int8_t   *d_act_qs;
    __half   *d_act_f16;
    __half   *d_w_f16;
    cublasHandle_t cublas;
    int32_t  *d_cands;
    float    *d_cand_scores;
    uint32_t *d_pos;
    int32_t  *d_argmax;
    /* Pinned host transfer buffers */
    float    *h_x_in;
    float    *h_logits_out;
    int32_t  *h_cands;
    float    *h_cand_scores;
    uint32_t *h_pos;
    int32_t  *h_argmax;
    /* Full-token T=1 CUDA Graphs (all 32/64 layers + lm_head in 1 launch!) */
    cudaGraphExec_t decode_graph;
    cudaGraphExec_t decode_argmax_graph;
    /* Zeal Batch v1.1: Bucketed Continuous-Batching CUDA Graphs (B in {1, 2, 4, 8}) */
    uint32_t num_slots;
    uint32_t alloc_slots;
    uint32_t *d_batch_slots, *d_batch_pos;
    int32_t  *d_batch_argmax;
    uint32_t *h_batch_slots, *h_batch_pos;
    int32_t  *h_batch_argmax;
    int32_t  *d_slot_rope_delta;
    int32_t  *d_prefill_thw;
    int32_t  *h_prefill_thw;
    int32_t  *h_rope_delta_tmp;
    /* Split-K FlashDecoding + GPU Sampling scratch buffers */
    float    *d_flash_o;
    float    *d_flash_m;
    float    *d_flash_l;
    int32_t  *d_recent_ids;
    uint32_t *d_cand_count;
    uint32_t *h_cand_count;
    float    *d_sample_max;
    float    *h_sample_max;
    cudaGraphExec_t batch_graphs[4];
    uint64_t decode_graph_hits;
    /* DeepInfer Dec 1-derived Bucketed Target-Sampling CUDA Graphs + Mapped Pinned I/O + ZOS Async Event */
    AwzealBatchSampleCtrl *h_samp_ctrl;
    AwzealBatchSampleCtrl *d_samp_ctrl;
    float    *d_samp_blk_max;    /* [8 * 64] */
    int32_t  *d_samp_blk_idx;    /* [8 * 64] */
    float    *d_samp_row_max;    /* [8] */
    int32_t  *d_samp_row_argmax; /* [8] */
    uint32_t *d_samp_cand_cnt;   /* [8] */
    int32_t  *d_samp_cands;      /* [8 * 1024] */
    float    *d_samp_scores;     /* [8 * 1024] */
    int32_t  *d_batch_sampled;   /* [16] */
    int32_t  *h_batch_sampled;   /* [16] pinned + mapped */
    int32_t  *d_batch_sampled_mapped; /* zero-copy device alias (NULL if unmapped) */
    int32_t  *d_batch_argmax_mapped;  /* zero-copy device alias (NULL if unmapped) */
    cudaGraphExec_t sample_graphs[4];
    uint64_t sample_graph_hits;
    cudaEvent_t step_done_ev;
    int      async_pending;
    int      async_need_sample;
    uint32_t async_B;
    cudaStream_t stream;
    int ready;
    uint64_t fwd_calls;
    /* Pre-Hadamard GPU LoRA adapters (0 overhead when lora_any_active == 0) */
    GpuLoraAdapter lora[BZ_LORA_MAX_ADAPTERS];
    float  *d_lora_tmp;   /* [AWZEAL_PREFILL_TMAX * BZ_GPU_LORA_MAX_RANK] FP32 (T < 16 decode) */
    __half *d_lora_x_f16; /* [AWZEAL_PREFILL_TMAX * max_k] unrotated FP16 input (T >= 16 TensorCore) */
    __half *d_lora_h_f16; /* [AWZEAL_PREFILL_TMAX * BZ_GPU_LORA_MAX_RANK] FP16 mid (T >= 16 TensorCore) */
    int lora_any_active;
    /* Token-Level MoLoRA per-layer router (0 overhead when molora.enabled == 0) */
    GpuMoLoraRouter molora;
} GpuModelCtx;

static GpuModelCtx *g_gpu_model = NULL;

static void *upload_buf(const void *src, size_t bytes, const uint8_t *unified_base, size_t unified_size) {
    if (!src || bytes == 0) return NULL;
    if (unified_base && (const uint8_t *)src >= unified_base &&
        (const uint8_t *)src + bytes <= unified_base + unified_size) {
        return (void *)src;
    }
    void *dp = NULL;
    if (cudaMalloc(&dp, bytes) != cudaSuccess) return NULL;
    if (cudaMemcpy(dp, src, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(dp);
        return NULL;
    }
    return dp;
}

static size_t wt_bytes(const bz_wt_desc_t *w) {
    if (w->type == TYPE_Q4_K) return (size_t)w->ne1 * (size_t)(w->ne0 >> 8) * 144u;
    if (w->type == TYPE_Q6_K) return (size_t)w->ne1 * (size_t)(w->ne0 >> 8) * 210u;
    size_t bb = (w->type == TYPE_PTQ1_0) ? 28u
              : (w->type == TYPE_PTQ2_A32) ? 40u
              : (w->type == TYPE_Q1_0) ? 18u
              : (w->type == TYPE_Q8_0) ? 136u : 34u;
    return (size_t)w->ne1 * (size_t)(w->ne0 >> 7) * bb;
}

static void gpu_molora_step(GpuModelCtx *gm, int layer, uint32_t E, uint32_t T) {
    if (layer < 0 || layer >= 64 || T == 0u) return;
    if (gm->molora.capture_xn_enabled && gm->molora.d_capture_xn) {
        k_bz_capture_last_xn<<<(E + 255u) / 256u, 256, 0, gm->stream>>>(
            gm->d_xn, gm->molora.d_capture_xn, (uint32_t)layer, E, T
        );
    }
    if (!gm->molora.enabled || !gm->molora.d_gates) return;
    if (gm->molora.d_w[layer] && gm->molora.n_experts > 0 && gm->molora.n_embd == (int)E) {
        float inv_temp = (gm->molora.temperature > 1e-6f) ? (1.0f / gm->molora.temperature) : 1.0f;
        k_bz_molora_route<<<T, 256, 0, gm->stream>>>(
            gm->molora.d_w[layer], gm->molora.d_b[layer], gm->d_xn,
            gm->molora.d_gates, gm->molora.d_route_counts,
            E, gm->molora.n_experts, gm->molora.has_base_slot, gm->molora.top_k, inv_temp, layer
        );
    } else {
        cudaMemsetAsync(gm->molora.d_gates, 0, (size_t)T * BZ_LORA_MAX_ADAPTERS * sizeof(float), gm->stream);
    }
}

static void gpu_lora_apply(
    GpuModelCtx *gm, int layer, int target,
    const float *d_x, uint32_t in_dim, uint32_t out_dim, uint32_t T, float *d_y
) {
    if ((!gm->lora_any_active && !gm->molora.enabled) || !gm->d_lora_tmp || layer < 0 || layer >= 64 || target < 0 || target >= BZ_LORA_N_TARGETS) return;
    if (gm->molora.enabled && gm->molora.d_gates) {
        int n_exp = gm->molora.n_experts;
        if (n_exp > BZ_LORA_MAX_ADAPTERS) n_exp = BZ_LORA_MAX_ADAPTERS;
        for (int aid = 0; aid < n_exp; aid++) {
            const GpuLoraAdapter *ad = &gm->lora[aid];
            if (!ad->registered) continue;
            const GpuLoraMat *m = &ad->mat[layer][target];
            if (!m->d_a || !m->d_b || m->rank <= 0 || (uint32_t)m->rank > BZ_GPU_LORA_MAX_RANK) continue;
            if ((uint32_t)m->in_dim != in_dim || (uint32_t)m->out_dim != out_dim) continue;
            float eff_base = ad->alpha / (float)m->rank;
            dim3 ga((uint32_t)m->rank, T, 1u);
            k_bz_lora_a_gated<<<ga, 256, 0, gm->stream>>>(
                m->d_a, d_x, gm->d_lora_tmp, gm->molora.d_gates, aid, eff_base, in_dim, (uint32_t)m->rank
            );
            dim3 gb((out_dim + 255u) / 256u, T, 1u);
            k_bz_lora_b_gated<<<gb, 256, 0, gm->stream>>>(
                m->d_b, gm->d_lora_tmp, d_y, gm->molora.d_gates, aid, out_dim, (uint32_t)m->rank
            );
        }
        return;
    }
    const int use_tc = (T >= 16u && gm->cublas && gm->d_lora_x_f16 && gm->d_lora_h_f16);
    int converted_x = 0;
    for (int aid = 0; aid < BZ_LORA_MAX_ADAPTERS; aid++) {
        const GpuLoraAdapter *ad = &gm->lora[aid];
        if (!ad->registered || ad->scale == 0.0f) continue;
        const GpuLoraMat *m = &ad->mat[layer][target];
        if (!m->d_a || !m->d_b || m->rank <= 0 || (uint32_t)m->rank > BZ_GPU_LORA_MAX_RANK) continue;
        if ((uint32_t)m->in_dim != in_dim || (uint32_t)m->out_dim != out_dim) continue;
        float eff = (ad->alpha / (float)m->rank) * ad->scale;
        if (use_tc) {
            if (!converted_x) {
                uint32_t nx = T * in_dim;
                k_f32_to_f16<<<(nx + 255u) / 256u, 256, 0, gm->stream>>>(d_x, gm->d_lora_x_f16, nx);
                converted_x = 1;
            }
            /* Row-major H_f16[T, rank] = X_f16[T, in_dim] @ A_f16[rank, in_dim]^T
             * Col-major H_col[rank, T] = A_col[in_dim, rank]^T @ X_col[in_dim, T] */
            const float alpha1 = 1.0f, beta0 = 0.0f, beta1 = 1.0f;
            cublasGemmEx(
                gm->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                m->rank, (int)T, (int)in_dim,
                &alpha1,
                m->d_a,           CUDA_R_16F, (int)in_dim,
                gm->d_lora_x_f16, CUDA_R_16F, (int)in_dim,
                &beta0,
                gm->d_lora_h_f16, CUDA_R_16F, m->rank,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            /* Row-major Y_f32[T, out_dim] += eff * (H_f16[T, rank] @ B_f16[out_dim, rank]^T)
             * Col-major Y_col[out_dim, T] += eff * (B_col[rank, out_dim]^T @ H_col[rank, T]) */
            cublasGemmEx(
                gm->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)out_dim, (int)T, m->rank,
                &eff,
                m->d_b,           CUDA_R_16F, m->rank,
                gm->d_lora_h_f16, CUDA_R_16F, m->rank,
                &beta1,
                d_y,              CUDA_R_32F, (int)out_dim,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        } else {
            dim3 ga((uint32_t)m->rank, T, 1u);
            k_bz_lora_a<<<ga, 256, 0, gm->stream>>>(m->d_a, d_x, gm->d_lora_tmp, eff, in_dim, (uint32_t)m->rank);
            dim3 gb((out_dim + 255u) / 256u, T, 1u);
            k_bz_lora_b<<<gb, 256, 0, gm->stream>>>(m->d_b, gm->d_lora_tmp, d_y, out_dim, (uint32_t)m->rank);
        }
    }
}

static void gpu_invalidate_decode_graphs(GpuModelCtx *gm) {
    if (!gm) return;
    if (gm->decode_graph) { cudaGraphExecDestroy(gm->decode_graph); gm->decode_graph = NULL; }
    if (gm->decode_argmax_graph) { cudaGraphExecDestroy(gm->decode_argmax_graph); gm->decode_argmax_graph = NULL; }
    for (int i = 0; i < 4; i++) {
        if (gm->batch_graphs[i]) { cudaGraphExecDestroy(gm->batch_graphs[i]); gm->batch_graphs[i] = NULL; }
        if (gm->sample_graphs[i]) { cudaGraphExecDestroy(gm->sample_graphs[i]); gm->sample_graphs[i] = NULL; }
    }
}

extern "C" int awzeal_cuda_lora_register(int adapter_id, float alpha, int rank) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS || rank <= 0 || (uint32_t)rank > BZ_GPU_LORA_MAX_RANK) return -2;
    GpuModelCtx *gm = g_gpu_model;
    cudaStreamSynchronize(gm->stream);
    for (int l = 0; l < 64; l++) {
        for (int tg = 0; tg < BZ_LORA_N_TARGETS; tg++) {
            if (gm->lora[adapter_id].mat[l][tg].d_a) cudaFree(gm->lora[adapter_id].mat[l][tg].d_a);
            if (gm->lora[adapter_id].mat[l][tg].d_b) cudaFree(gm->lora[adapter_id].mat[l][tg].d_b);
        }
    }
    memset(&gm->lora[adapter_id], 0, sizeof(gm->lora[adapter_id]));
    gm->lora[adapter_id].registered = 1;
    gm->lora[adapter_id].alpha = alpha;
    gm->lora[adapter_id].rank = rank;
    gm->lora[adapter_id].scale = 0.0f;
    int any = 0;
    for (int i = 0; i < BZ_LORA_MAX_ADAPTERS; i++) {
        if (gm->lora[i].registered && gm->lora[i].scale != 0.0f) any = 1;
    }
    gm->lora_any_active = any;
    gpu_invalidate_decode_graphs(gm);
    return 0;
}

extern "C" int awzeal_cuda_lora_set_tensor_f16(
    int adapter_id, int layer, int target,
    const uint16_t *a_f16, const uint16_t *b_f16, int in_dim, int out_dim, int rank
) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS || !g_gpu_model->lora[adapter_id].registered) return -2;
    if (layer < 0 || layer >= 64 || target < 0 || target >= BZ_LORA_N_TARGETS) return -3;
    if (!a_f16 || !b_f16 || in_dim <= 0 || out_dim <= 0 || rank <= 0 || (uint32_t)rank > BZ_GPU_LORA_MAX_RANK) return -4;
    GpuModelCtx *gm = g_gpu_model;
    GpuLoraMat *m = &gm->lora[adapter_id].mat[layer][target];
    if (m->d_a) { cudaFree(m->d_a); m->d_a = NULL; }
    if (m->d_b) { cudaFree(m->d_b); m->d_b = NULL; }
    size_t ba = (size_t)rank * (size_t)in_dim * sizeof(__half);
    size_t bb = (size_t)out_dim * (size_t)rank * sizeof(__half);
    if (cudaMalloc(&m->d_a, ba) != cudaSuccess) return -5;
    if (cudaMalloc(&m->d_b, bb) != cudaSuccess) { cudaFree(m->d_a); m->d_a = NULL; return -6; }
    if (cudaMemcpy(m->d_a, a_f16, ba, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(m->d_b, b_f16, bb, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(m->d_a); cudaFree(m->d_b); m->d_a = NULL; m->d_b = NULL;
        return -7;
    }
    m->in_dim = in_dim; m->out_dim = out_dim; m->rank = rank;
    return 0;
}

extern "C" int awzeal_cuda_lora_set_tensor(
    int adapter_id, int layer, int target,
    const float *a, const float *b, int in_dim, int out_dim, int rank
) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS || !g_gpu_model->lora[adapter_id].registered) return -2;
    if (layer < 0 || layer >= 64 || target < 0 || target >= BZ_LORA_N_TARGETS) return -3;
    if (!a || !b || in_dim <= 0 || out_dim <= 0 || rank <= 0 || (uint32_t)rank > BZ_GPU_LORA_MAX_RANK) return -4;
    size_t na = (size_t)rank * (size_t)in_dim;
    size_t nb = (size_t)out_dim * (size_t)rank;
    __half *ha = (__half *)malloc(na * sizeof(__half));
    __half *hb = (__half *)malloc(nb * sizeof(__half));
    if (!ha || !hb) {
        free(ha); free(hb);
        return -5;
    }
    for (size_t i = 0; i < na; i++) ha[i] = __float2half(a[i]);
    for (size_t i = 0; i < nb; i++) hb[i] = __float2half(b[i]);
    int rc = awzeal_cuda_lora_set_tensor_f16(
        adapter_id, layer, target,
        (const uint16_t *)ha, (const uint16_t *)hb,
        in_dim, out_dim, rank
    );
    free(ha);
    free(hb);
    return rc;
}

extern "C" uint64_t awzeal_cuda_lora_vram_bytes(int adapter_id) {
    if (!g_gpu_model || !g_gpu_model->ready) return 0u;
    const GpuModelCtx *gm = g_gpu_model;
    uint64_t total = 0u;
    int start = (adapter_id < 0) ? 0 : adapter_id;
    int end = (adapter_id < 0) ? BZ_LORA_MAX_ADAPTERS : (adapter_id + 1);
    if (start < 0 || end > BZ_LORA_MAX_ADAPTERS) return 0u;
    for (int aid = start; aid < end; aid++) {
        if (!gm->lora[aid].registered) continue;
        for (int l = 0; l < 64; l++) {
            for (int tg = 0; tg < BZ_LORA_N_TARGETS; tg++) {
                const GpuLoraMat *m = &gm->lora[aid].mat[l][tg];
                if (m->d_a && m->d_b && m->rank > 0 && m->in_dim > 0 && m->out_dim > 0) {
                    total += ((uint64_t)m->rank * (uint64_t)m->in_dim +
                              (uint64_t)m->out_dim * (uint64_t)m->rank) * (uint64_t)sizeof(__half);
                }
            }
        }
    }
    return total;
}

extern "C" int awzeal_cuda_lora_set_scale(int adapter_id, float scale) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS || !g_gpu_model->lora[adapter_id].registered) return -2;
    GpuModelCtx *gm = g_gpu_model;
    if (gm->lora[adapter_id].scale == scale) return 0;
    cudaStreamSynchronize(gm->stream);
    gm->lora[adapter_id].scale = scale;
    int any = 0;
    for (int i = 0; i < BZ_LORA_MAX_ADAPTERS; i++) {
        if (gm->lora[i].registered && gm->lora[i].scale != 0.0f) any = 1;
    }
    gm->lora_any_active = any;
    gpu_invalidate_decode_graphs(gm);
    return 0;
}

extern "C" int awzeal_cuda_lora_max_adapters(void) {
    return BZ_LORA_MAX_ADAPTERS;
}

extern "C" int awzeal_cuda_lora_unregister(int adapter_id) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    if (adapter_id < 0 || adapter_id >= BZ_LORA_MAX_ADAPTERS) return -2;
    GpuModelCtx *gm = g_gpu_model;
    cudaStreamSynchronize(gm->stream);
    for (int l = 0; l < 64; l++) {
        for (int tg = 0; tg < BZ_LORA_N_TARGETS; tg++) {
            if (gm->lora[adapter_id].mat[l][tg].d_a) cudaFree(gm->lora[adapter_id].mat[l][tg].d_a);
            if (gm->lora[adapter_id].mat[l][tg].d_b) cudaFree(gm->lora[adapter_id].mat[l][tg].d_b);
        }
    }
    memset(&gm->lora[adapter_id], 0, sizeof(gm->lora[adapter_id]));
    int any = 0;
    for (int i = 0; i < BZ_LORA_MAX_ADAPTERS; i++) {
        if (gm->lora[i].registered && gm->lora[i].scale != 0.0f) any = 1;
    }
    gm->lora_any_active = any;
    gpu_invalidate_decode_graphs(gm);
    return 0;
}

extern "C" void awzeal_cuda_lora_clear(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return;
    GpuModelCtx *gm = g_gpu_model;
    cudaStreamSynchronize(gm->stream);
    for (int aid = 0; aid < BZ_LORA_MAX_ADAPTERS; aid++) {
        for (int l = 0; l < 64; l++) {
            for (int tg = 0; tg < BZ_LORA_N_TARGETS; tg++) {
                if (gm->lora[aid].mat[l][tg].d_a) cudaFree(gm->lora[aid].mat[l][tg].d_a);
                if (gm->lora[aid].mat[l][tg].d_b) cudaFree(gm->lora[aid].mat[l][tg].d_b);
            }
        }
        memset(&gm->lora[aid], 0, sizeof(gm->lora[aid]));
    }
    gm->lora_any_active = 0;
    gpu_invalidate_decode_graphs(gm);
}

/* ── Token-Level MoLoRA Router C API ────────────────────────────────────── */

extern "C" void awzeal_cuda_molora_clear(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return;
    GpuModelCtx *gm = g_gpu_model;
    cudaStreamSynchronize(gm->stream);
    for (int l = 0; l < 64; l++) {
        if (gm->molora.d_w[l]) { cudaFree(gm->molora.d_w[l]); gm->molora.d_w[l] = NULL; }
        if (gm->molora.d_b[l]) { cudaFree(gm->molora.d_b[l]); gm->molora.d_b[l] = NULL; }
    }
    gm->molora.enabled = 0;
    gm->molora.n_experts = 0;
    gm->molora.has_base_slot = 0;
    gm->molora.top_k = 1;
    gm->molora.temperature = 1.0f;
    gm->molora.n_embd = 0;
    if (gm->molora.d_route_counts) {
        cudaMemset(gm->molora.d_route_counts, 0, 64u * BZ_MOLORA_MAX_ROWS * sizeof(uint64_t));
    }
    gpu_invalidate_decode_graphs(gm);
}

extern "C" int awzeal_cuda_molora_configure(int n_experts, int has_base_slot, int top_k, float temperature) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    if (n_experts <= 0 || n_experts > BZ_LORA_MAX_ADAPTERS) return -2;
    int hb = has_base_slot ? 1 : 0;
    int n_rows = n_experts + hb;
    if (top_k <= 0 || top_k > n_rows) return -3;
    if (temperature <= 0.0f) return -4;
    GpuModelCtx *gm = g_gpu_model;
    cudaStreamSynchronize(gm->stream);
    for (int l = 0; l < 64; l++) {
        if (gm->molora.d_w[l]) { cudaFree(gm->molora.d_w[l]); gm->molora.d_w[l] = NULL; }
        if (gm->molora.d_b[l]) { cudaFree(gm->molora.d_b[l]); gm->molora.d_b[l] = NULL; }
    }
    gm->molora.enabled = 0;
    gm->molora.n_experts = n_experts;
    gm->molora.has_base_slot = hb;
    gm->molora.top_k = top_k;
    gm->molora.temperature = temperature;
    gm->molora.n_embd = (int)gm->desc.n_embd;
    if (gm->molora.d_route_counts) {
        cudaMemset(gm->molora.d_route_counts, 0, 64u * BZ_MOLORA_MAX_ROWS * sizeof(uint64_t));
    }
    gpu_invalidate_decode_graphs(gm);
    return 0;
}

extern "C" int awzeal_cuda_molora_set_layer(
    int layer, const uint16_t *w_f16, const float *b_f32, int n_rows, int n_embd
) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (layer < 0 || layer >= 64) return -2;
    int expected_rows = gm->molora.n_experts + gm->molora.has_base_slot;
    if (expected_rows <= 0 || n_rows != expected_rows || n_embd != (int)gm->desc.n_embd || !w_f16) return -3;
    cudaStreamSynchronize(gm->stream);
    if (gm->molora.d_w[layer]) { cudaFree(gm->molora.d_w[layer]); gm->molora.d_w[layer] = NULL; }
    if (gm->molora.d_b[layer]) { cudaFree(gm->molora.d_b[layer]); gm->molora.d_b[layer] = NULL; }
    size_t wb = (size_t)n_rows * (size_t)n_embd * sizeof(__half);
    if (cudaMalloc(&gm->molora.d_w[layer], wb) != cudaSuccess) return -4;
    if (cudaMemcpy(gm->molora.d_w[layer], w_f16, wb, cudaMemcpyHostToDevice) != cudaSuccess) {
        cudaFree(gm->molora.d_w[layer]); gm->molora.d_w[layer] = NULL;
        return -5;
    }
    if (b_f32) {
        size_t bb = (size_t)n_rows * sizeof(float);
        if (cudaMalloc(&gm->molora.d_b[layer], bb) != cudaSuccess) {
            cudaFree(gm->molora.d_w[layer]); gm->molora.d_w[layer] = NULL;
            return -6;
        }
        if (cudaMemcpy(gm->molora.d_b[layer], b_f32, bb, cudaMemcpyHostToDevice) != cudaSuccess) {
            cudaFree(gm->molora.d_w[layer]); gm->molora.d_w[layer] = NULL;
            cudaFree(gm->molora.d_b[layer]); gm->molora.d_b[layer] = NULL;
            return -7;
        }
    }
    gm->molora.n_embd = n_embd;
    gpu_invalidate_decode_graphs(gm);
    return 0;
}

extern "C" int awzeal_cuda_molora_enable(int on) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    GpuModelCtx *gm = g_gpu_model;
    int flag = on ? 1 : 0;
    if (flag && gm->molora.n_experts <= 0) return -2;
    if (gm->molora.enabled == flag) return 0;
    cudaStreamSynchronize(gm->stream);
    gm->molora.enabled = flag;
    gpu_invalidate_decode_graphs(gm);
    return 0;
}

extern "C" int awzeal_cuda_molora_stats(uint64_t *out_counts, int max_layers, int reset) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (!gm->molora.d_route_counts) return -2;
    cudaStreamSynchronize(gm->stream);
    int n_layers = (int)gm->desc.n_layer;
    if (n_layers > 64) n_layers = 64;
    int copy_layers = (max_layers > 0 && max_layers < n_layers) ? max_layers : n_layers;
    if (out_counts && copy_layers > 0) {
        if (cudaMemcpy(
                out_counts, gm->molora.d_route_counts,
                (size_t)copy_layers * BZ_MOLORA_MAX_ROWS * sizeof(uint64_t),
                cudaMemcpyDeviceToHost) != cudaSuccess) {
            return -3;
        }
    }
    if (reset) {
        cudaMemset(gm->molora.d_route_counts, 0, 64u * BZ_MOLORA_MAX_ROWS * sizeof(uint64_t));
    }
    return gm->molora.n_experts + gm->molora.has_base_slot;
}

extern "C" uint64_t awzeal_cuda_molora_vram_bytes(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return 0u;
    const GpuModelCtx *gm = g_gpu_model;
    int n_rows = gm->molora.n_experts + gm->molora.has_base_slot;
    if (n_rows <= 0 || gm->molora.n_embd <= 0) return 0u;
    uint64_t total = 0u;
    for (int l = 0; l < 64; l++) {
        if (gm->molora.d_w[l]) total += (uint64_t)n_rows * (uint64_t)gm->molora.n_embd * (uint64_t)sizeof(__half);
        if (gm->molora.d_b[l]) total += (uint64_t)n_rows * (uint64_t)sizeof(float);
    }
    return total;
}

extern "C" int awzeal_cuda_molora_capture_enable(int on) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    GpuModelCtx *gm = g_gpu_model;
    int flag = on ? 1 : 0;
    if (gm->molora.capture_xn_enabled == flag) return 0;
    cudaStreamSynchronize(gm->stream);
    if (flag && !gm->molora.d_capture_xn) {
        size_t bytes = 64u * (size_t)gm->desc.n_embd * sizeof(float);
        if (cudaMalloc(&gm->molora.d_capture_xn, bytes) != cudaSuccess) return -2;
        cudaMemset(gm->molora.d_capture_xn, 0, bytes);
    }
    gm->molora.capture_xn_enabled = flag;
    gpu_invalidate_decode_graphs(gm);
    return 0;
}

extern "C" int awzeal_cuda_molora_read_captured_xn(float *host_out, int max_layers) {
    if (!g_gpu_model || !g_gpu_model->ready || !host_out) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (!gm->molora.d_capture_xn) return -2;
    cudaStreamSynchronize(gm->stream);
    int n_layers = (int)gm->desc.n_layer;
    if (n_layers > 64) n_layers = 64;
    int copy_layers = (max_layers > 0 && max_layers < n_layers) ? max_layers : n_layers;
    if (copy_layers <= 0) return 0;
    size_t bytes = (size_t)copy_layers * (size_t)gm->desc.n_embd * sizeof(float);
    if (cudaMemcpy(host_out, gm->molora.d_capture_xn, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) return -3;
    return copy_layers;
}

static const float *gpu_sign_for(const GpuModelCtx *gm, int64_t width) {
    for (int64_t i = 0; i < gm->desc.n_sign; i++) {
        if (gm->desc.sign_w[i] == width) return gm->d_sign[i];
    }
    return NULL;
}

static void gpu_prep_q8(GpuModelCtx *gm, const float *d_in, uint32_t K, uint32_t T, int folded) {
    const float *src = d_in;
    if (folded) {
        const float *s = gpu_sign_for(gm, K);
        uint32_t hb = (uint32_t)gm->desc.had_block;
        dim3 grid(K / hb, T, 1u);
        k_fwht_sign<<<grid, 256, hb * sizeof(float), gm->stream>>>(gm->d_h, d_in, s, K, hb);
        src = gm->d_h;
    }
    if (T >= 16u && gm->cublas && gm->d_act_f16) {
        uint32_t n = T * K;
        k_f32_to_f16<<<(n + 255u) / 256u, 256, 0, gm->stream>>>(src, gm->d_act_f16, n);
        return;
    }
    dim3 qgrid(K >> 5, T, 1u);
    k_quant_q8<<<qgrid, 32, 0, gm->stream>>>(src, gm->d_act_d, gm->d_act_qs, K);
}

static void gpu_matmul(GpuModelCtx *gm, const void *d_w, uint32_t w_type, uint32_t M, uint32_t K, uint32_t T, float *d_out) {
    if (T >= 16u && gm->cublas && gm->d_w_f16 && gm->d_act_f16) {
        /* Blackwell FP16 TensorCore Prefill: tiled dequant (2048 rows) + cublasGemmEx (FP16xFP16->FP32) */
        const uint32_t M_TILE = 2048u;
        const float alpha = 1.0f, beta = 0.0f;
        for (uint32_t m0 = 0u; m0 < M; m0 += M_TILE) {
            uint32_t mc = (M - m0 < M_TILE) ? (M - m0) : M_TILE;
            dim3 dq_grid(K >> 7, mc, 1u);
            k_dequant_to_f16<<<dq_grid, 32, 0, gm->stream>>>(d_w, w_type, gm->d_w_f16, m0, mc, K);
            cublasGemmEx(
                gm->cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                (int)mc, (int)T, (int)K,
                &alpha,
                gm->d_w_f16,   CUDA_R_16F, (int)K,
                gm->d_act_f16, CUDA_R_16F, (int)K,
                &beta,
                d_out + m0,    CUDA_R_32F, (int)M,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
        }
        return;
    }
    uint32_t gx = (M + 3u) >> 2;
    size_t n_q8 = (size_t)(K >> 5);
    uint32_t n4 = T >> 2;
    if (n4 > 0u) {
        /* Tiled register-resident TB=4 across ALL SMs (4x weight reuse + concurrent L2 sharing for prefill & B=8!) */
        dim3 g4(gx, n4, 1u);
        awzeal_launch_matmul_tb<4>(g4, gm->stream,
            d_w, w_type, gm->d_act_d, (const uint32_t *)gm->d_act_qs, d_out, 0u, M, K, M);
    }
    uint32_t t_rem = T & 3u;
    uint32_t t_off = n4 << 2;
    if (t_rem >= 2u) {
        awzeal_launch_matmul_tb<2>(dim3(gx, 1u, 1u), gm->stream,
            d_w, w_type,
            gm->d_act_d + (size_t)t_off * n_q8,
            (const uint32_t *)(gm->d_act_qs + (size_t)t_off * (size_t)K),
            d_out + (size_t)t_off * (size_t)M, 0u, M, K, M);
        t_off += 2u;
        t_rem -= 2u;
    }
    if (t_rem == 1u) {
        dim3 g1(gx, 1u, 1u);
        awzeal_stream_matmul<<<g1, 128, 0, gm->stream>>>(
            d_w, w_type,
            gm->d_act_d + (size_t)t_off * n_q8,
            (const uint32_t *)(gm->d_act_qs + (size_t)t_off * (size_t)K),
            d_out + (size_t)t_off * (size_t)M, 1u, 0u, M, K, M);
    }
}

static void gpu_reset_state(void *vctx) {
    (void)vctx;
    if (!g_gpu_model || !g_gpu_model->ready) return;
    GpuModelCtx *gm = g_gpu_model;
    const bz_model_desc_t *m = &gm->desc;
    if (m->n_rec > 0) {
        cudaMemsetAsync(gm->d_conv, 0, (size_t)m->n_rec * (size_t)(m->conv_k - 1) * (size_t)m->conv_ch * sizeof(float), gm->stream);
        cudaMemsetAsync(gm->d_ssm, 0, (size_t)m->n_rec * (size_t)m->dt_rank * (size_t)m->d_state * (size_t)m->d_state * sizeof(float), gm->stream);
    }
}

static int gpu_forward_full(
    void *vctx, const float *x_in, int64_t T64, int64_t pos64,
    int want_logits, float *logits_out,
    const int32_t *cand_ids, int64_t n_cand64, float *cand_scores
) {
    (void)vctx;
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    GpuModelCtx *gm = g_gpu_model;
    const bz_model_desc_t *m = &gm->desc;
    const uint32_t T = (uint32_t)T64;
    if (T == 0u || T > AWZEAL_PREFILL_TMAX) return -6;
    const uint32_t pos = (uint32_t)pos64;
    const uint32_t E = (uint32_t)m->n_embd;
    const uint32_t F = (uint32_t)m->n_ff;
    const uint32_t H = (uint32_t)m->n_head;
    const uint32_t HK = (uint32_t)m->n_head_kv;
    const uint32_t D = (uint32_t)m->head_dim;
    const uint32_t QS = m->dense ? D : (2u * D);
    const uint32_t QW = H * QS;
    const uint32_t OW = H * D;
    const uint32_t KW = HK * D;
    const uint32_t CH = (uint32_t)m->conv_ch;
    const uint32_t VD = (uint32_t)m->v_dim;
    const uint32_t KD = (uint32_t)m->key_dim;
    const uint32_t CK = (uint32_t)m->conv_k;
    const uint32_t S  = (uint32_t)m->d_state;
    const uint32_t HV = (uint32_t)m->dt_rank;
    const uint32_t HKk = (uint32_t)m->n_group;

    /* 1. Copy input embeddings + pos to pinned host staging */
    size_t x_b = (size_t)T * E * sizeof(float);
    memcpy(gm->h_x_in, x_in, x_b);
    *gm->h_pos = pos;

    /* Fast path: full-token T=1 CUDA Graph replay (1 launch for ALL 32/64 layers + lm_head!) */
    if (T == 1u && want_logits == 1 && logits_out && gm->decode_graph) {
        if (cudaGraphLaunch(gm->decode_graph, gm->stream) != cudaSuccess) return -5;
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
        memcpy(logits_out, gm->h_logits_out, (size_t)m->n_vocab * sizeof(float));
        gm->decode_graph_hits++;
        gm->fwd_calls++;
        return 0;
    }

    int capturing = 0;
    if (T == 1u && want_logits == 1 && logits_out && !gm->decode_graph) {
        if (cudaStreamBeginCapture(gm->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            capturing = 1;
        }
    }

    cudaMemcpyAsync(gm->d_x, gm->h_x_in, x_b, cudaMemcpyHostToDevice, gm->stream);
    cudaMemcpyAsync(gm->d_pos, gm->h_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, gm->stream);

    /* 2. Run ALL layers 100% on GPU — ZERO CPU syncs! (Fused residual+RMSNorm) */
    if (m->n_layer > 0) {
        k_rmsnorm<<<T, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->L[0].attn_norm, E, m->eps);
    }
    for (int64_t il = 0; il < m->n_layer; il++) {
        const GpuLayer *L = &gm->L[il];
        gpu_molora_step(gm, (int)il, E, T);

        if (L->rec) {
            gpu_prep_q8(gm, gm->d_xn, E, T, L->wqkv_f);
            gpu_matmul(gm, L->wqkv, L->wqkv_t, CH, E, T, gm->d_big);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_QKV, gm->d_xn, E, CH, T, gm->d_big);
            if (L->wgate_f != L->wqkv_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wgate_f);
            gpu_matmul(gm, L->wgate, L->wgate_t, VD, E, T, gm->d_z);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_GATE, gm->d_xn, E, VD, T, gm->d_z);
            dim3 g_ab(HV, T, 1u);
            k_mm_f32<<<g_ab, 32, 0, gm->stream>>>(L->alpha, gm->d_xn, gm->d_al, E, HV);
            k_mm_f32<<<g_ab, 32, 0, gm->stream>>>(L->beta,  gm->d_xn, gm->d_be, E, HV);

            float *cs = gm->d_conv + (size_t)L->slot * (CK - 1u) * CH;
            float *st = gm->d_ssm  + (size_t)L->slot * HV * S * S;
            for (uint32_t t = 0; t < T; t++) {
                k_conv1d_silu<<<(CH + 255u) / 256u, 256, 0, gm->stream>>>(
                    cs, gm->d_big + (size_t)t * CH, L->conv, gm->d_wconv, CH, CK
                );
                k_l2norm_heads<<<2u * HKk, 128, 0, gm->stream>>>(gm->d_wconv, S, m->eps);
                k_deltanet_step<<<HV, S, 0, gm->stream>>>(
                    st, gm->d_wconv, gm->d_al + (size_t)t * HV, gm->d_be + (size_t)t * HV,
                    L->dt, L->ssm_a, L->ssm_norm, gm->d_z + (size_t)t * VD,
                    gm->d_o + (size_t)t * VD, HV, HKk, S, KD, m->eps, m->gdn_grouped
                );
            }
            gpu_prep_q8(gm, gm->d_o, VD, T, L->wout_f);
            gpu_matmul(gm, L->wout, L->wout_t, E, VD, T, gm->d_att);
            gpu_lora_apply(gm, (int)il, BZ_LORA_SSM_OUT, gm->d_o, VD, E, T, gm->d_att);
        } else {
            gpu_prep_q8(gm, gm->d_xn, E, T, L->wq_f);
            gpu_matmul(gm, L->wq, L->wq_t, QW, E, T, gm->d_big);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_Q, gm->d_xn, E, QW, T, gm->d_big);
            if (L->wk_f != L->wq_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wk_f);
            gpu_matmul(gm, L->wk, L->wk_t, KW, E, T, gm->d_k);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_K, gm->d_xn, E, KW, T, gm->d_k);
            if (L->wv_f != L->wk_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wv_f);
            gpu_matmul(gm, L->wv, L->wv_t, KW, E, T, gm->d_v);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_V, gm->d_xn, E, KW, T, gm->d_v);

            if (gm->kv_fp16) {
                size_t slot_f16_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * D);
                __half *kc_f16 = gm->d_kc_f16 + slot_f16_off;
                __half *vc_f16 = gm->d_vc_f16 + slot_f16_off;
                if (T == 1u) {
                    k_qk_norm_rope_kv_f16<<<H + HK, D, 0, gm->stream>>>(
                        gm->d_big, gm->d_k, gm->d_v,
                        L->q_norm, L->k_norm, kc_f16, vc_f16,
                        H, HK, D, QS, KW, (uint32_t)m->n_rot, gm->d_pos, 0u, m->eps, m->rope_base,
                        m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                        m->llama4_beta, (uint32_t)m->llama4_orig_ctx
                    );
                    k_gqa_attn_f16<<<H, D, 0, gm->stream>>>(
                        gm->d_big, kc_f16, vc_f16, gm->d_o,
                        H, HK, D, QS, KW, gm->d_pos, 0u, m->dense
                    );
                } else {
                    k_qk_norm_rope_kv_f16_batch<<<dim3(H + HK, T, 1u), D, 0, gm->stream>>>(
                        gm->d_big, gm->d_k, gm->d_v,
                        L->q_norm, L->k_norm, kc_f16, vc_f16,
                        H, HK, D, QS, QW, KW, (uint32_t)m->n_rot, pos, m->eps, m->rope_base,
                        m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                        m->llama4_beta, (uint32_t)m->llama4_orig_ctx
                    );
                    gpu_launch_gqa_attn_f16_prefill(
                        gm->stream, gm->d_big, kc_f16, vc_f16, gm->d_o,
                        H, HK, D, QS, QW, OW, pos, T, m->dense
                    );
                }
            } else {
                size_t slot_q_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * (D >> 2));
                size_t slot_s_off = (size_t)L->slot * (size_t)m->ctx * (size_t)HK;
                uint8_t *kc_q = gm->d_kc_q + slot_q_off;
                __half  *kc_s = gm->d_kc_s + slot_s_off;
                uint8_t *vc_q = gm->d_vc_q + slot_q_off;
                __half  *vc_s = gm->d_vc_s + slot_s_off;
                if (T == 1u) {
                    k_qk_norm_rope_kv<<<H + HK, D, 0, gm->stream>>>(
                        gm->d_big, gm->d_k, gm->d_v,
                        L->q_norm, L->k_norm, kc_q, kc_s, vc_q, vc_s,
                        H, HK, D, QS, KW, (uint32_t)m->n_rot, gm->d_pos, 0u, m->eps, m->rope_base,
                        m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                        m->llama4_beta, (uint32_t)m->llama4_orig_ctx
                    );
                    k_gqa_attn<<<H, D, 0, gm->stream>>>(
                        gm->d_big, kc_q, kc_s, vc_q, vc_s, gm->d_o,
                        H, HK, D, QS, KW, gm->d_pos, 0u, m->dense
                    );
                } else {
                    k_qk_norm_rope_kv_batch<<<dim3(H + HK, T, 1u), D, 0, gm->stream>>>(
                        gm->d_big, gm->d_k, gm->d_v,
                        L->q_norm, L->k_norm, kc_q, kc_s, vc_q, vc_s,
                        H, HK, D, QS, QW, KW, (uint32_t)m->n_rot, pos, m->eps, m->rope_base,
                        m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                        m->llama4_beta, (uint32_t)m->llama4_orig_ctx
                    );
                    k_gqa_attn_batch<<<dim3(H, T, 1u), D, 0, gm->stream>>>(
                        gm->d_big, kc_q, kc_s, vc_q, vc_s, gm->d_o,
                        H, HK, D, QS, QW, OW, pos, m->dense
                    );
                }
            }
            gpu_prep_q8(gm, gm->d_o, OW, T, L->wo_f);
            gpu_matmul(gm, L->wo, L->wo_t, E, OW, T, gm->d_att);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_OUTPUT, gm->d_o, OW, E, T, gm->d_att);
        }

        k_add_rmsnorm<<<T, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, L->post_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, T, L->fgate_f);
        gpu_matmul(gm, L->fgate, L->fgate_t, F, E, T, gm->d_g);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_GATE, gm->d_xn, E, F, T, gm->d_g);
        if (L->fup_f != L->fgate_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->fup_f);
        gpu_matmul(gm, L->fup, L->fup_t, F, E, T, gm->d_u);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_UP, gm->d_xn, E, F, T, gm->d_u);
        k_swiglu<<<(T * F + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_g, gm->d_u, T * F);
        gpu_prep_q8(gm, gm->d_g, F, T, L->fdown_f);
        gpu_matmul(gm, L->fdown, L->fdown_t, E, F, T, gm->d_att);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_DOWN, gm->d_g, F, E, T, gm->d_att);
        if (il + 1 < m->n_layer) {
            k_add_rmsnorm<<<T, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, gm->L[il + 1].attn_norm, E, m->eps);
        } else {
            k_add_vec<<<(T * E + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_x, gm->d_att, T * E);
        }
    }

    /* 3. Final norm + lm_head (full vocab, batch argmax for speculative verify, or N-candidate subset) */
    if (want_logits == 2 && logits_out) {
        int32_t *h_ids = (int32_t *)gm->h_logits_out;
        for (uint32_t t = 0; t < T; t++) {
            k_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x + (size_t)t * E, gm->d_out_norm, E, m->eps);
            gpu_prep_q8(gm, gm->d_xn, E, 1u, m->output.folded);
            gpu_matmul(gm, gm->d_output, m->output.type, (uint32_t)m->n_vocab, E, 1u, gm->d_logits);
            k_argmax_vocab<<<1, 256, 0, gm->stream>>>(gm->d_logits, (uint32_t)m->n_vocab, gm->d_argmax);
            cudaMemcpyAsync(h_ids + t, gm->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);
        }
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
        memcpy(logits_out, h_ids, (size_t)T * sizeof(int32_t));
    } else if (want_logits == 1 && logits_out) {
        k_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x + (size_t)(T - 1u) * E, gm->d_out_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, 1u, m->output.folded);
        gpu_matmul(gm, gm->d_output, m->output.type, (uint32_t)m->n_vocab, E, 1u, gm->d_logits);
        cudaMemcpyAsync(gm->h_logits_out, gm->d_logits, (size_t)m->n_vocab * sizeof(float), cudaMemcpyDeviceToHost, gm->stream);
        if (capturing) {
            cudaGraph_t graph = NULL;
            if (cudaStreamEndCapture(gm->stream, &graph) == cudaSuccess && graph) {
                if (cudaGraphInstantiate(&gm->decode_graph, graph, NULL, NULL, 0) == cudaSuccess) {
                    fprintf(stderr, "[awzeal-cuda] v0.6 FULL-TOKEN CUDA GRAPH CAPTURED (1 launch/token!)\n");
                    if (cudaGraphLaunch(gm->decode_graph, gm->stream) != cudaSuccess) {
                        cudaGraphDestroy(graph);
                        return -5;
                    }
                }
                cudaGraphDestroy(graph);
            }
        }
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
        memcpy(logits_out, gm->h_logits_out, (size_t)m->n_vocab * sizeof(float));
    } else if (cand_ids && n_cand64 > 0 && cand_scores) {
        uint32_t nc = (uint32_t)n_cand64;
        k_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x + (size_t)(T - 1u) * E, gm->d_out_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, 1u, m->output.folded);
        memcpy(gm->h_cands, cand_ids, (size_t)nc * sizeof(int32_t));
        cudaMemcpyAsync(gm->d_cands, gm->h_cands, (size_t)nc * sizeof(int32_t), cudaMemcpyHostToDevice, gm->stream);
        awzeal_subset_matmul<<<(nc + 3u) >> 2, 128, 0, gm->stream>>>(
            gm->d_output, m->output.type, gm->d_cands, nc,
            gm->d_act_d, (const uint32_t *)gm->d_act_qs, gm->d_cand_scores, E
        );
        cudaMemcpyAsync(gm->h_cand_scores, gm->d_cand_scores, (size_t)nc * sizeof(float), cudaMemcpyDeviceToHost, gm->stream);
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
        memcpy(cand_scores, gm->h_cand_scores, (size_t)nc * sizeof(float));
    } else {
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
    }

    gm->fwd_calls++;
    return 0;
}

/* 4-byte D2H GPU-argmax T=1 decode (replaces 993 KB logits copy inside 1-launch CUDA Graph!) */
static int32_t gpu_forward_argmax(void *vctx, const float *x_in, int64_t T64, int64_t pos64) {
    (void)vctx;
    if (!g_gpu_model || !g_gpu_model->ready || T64 != 1) return -1;
    GpuModelCtx *gm = g_gpu_model;
    const bz_model_desc_t *m = &gm->desc;
    const uint32_t E = (uint32_t)m->n_embd;
    memcpy(gm->h_x_in, x_in, (size_t)E * sizeof(float));
    *gm->h_pos = (uint32_t)pos64;

    if (gm->decode_argmax_graph) {
        if (cudaGraphLaunch(gm->decode_argmax_graph, gm->stream) != cudaSuccess) return -2;
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -3;
        gm->decode_graph_hits++;
        gm->fwd_calls++;
        return *gm->h_argmax;
    }

    int capturing = (cudaStreamBeginCapture(gm->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    cudaMemcpyAsync(gm->d_x, gm->h_x_in, (size_t)E * sizeof(float), cudaMemcpyHostToDevice, gm->stream);
    cudaMemcpyAsync(gm->d_pos, gm->h_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, gm->stream);

    const uint32_t F = (uint32_t)m->n_ff, H = (uint32_t)m->n_head, HK = (uint32_t)m->n_head_kv;
    const uint32_t D = (uint32_t)m->head_dim, QS = m->dense ? D : (2u * D), QW = H * QS, OW = H * D, KW = HK * D;
    const uint32_t CH = (uint32_t)m->conv_ch, VD = (uint32_t)m->v_dim, KD = (uint32_t)m->key_dim;
    const uint32_t CK = (uint32_t)m->conv_k, S = (uint32_t)m->d_state, HV = (uint32_t)m->dt_rank, HKk = (uint32_t)m->n_group;

    if (m->n_layer > 0) {
        k_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->L[0].attn_norm, E, m->eps);
    }
    for (int64_t il = 0; il < m->n_layer; il++) {
        const GpuLayer *L = &gm->L[il];
        gpu_molora_step(gm, (int)il, E, 1u);
        if (L->rec) {
            gpu_prep_q8(gm, gm->d_xn, E, 1u, L->wqkv_f);
            gpu_matmul(gm, L->wqkv, L->wqkv_t, CH, E, 1u, gm->d_big);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_QKV, gm->d_xn, E, CH, 1u, gm->d_big);
            if (L->wgate_f != L->wqkv_f) gpu_prep_q8(gm, gm->d_xn, E, 1u, L->wgate_f);
            gpu_matmul(gm, L->wgate, L->wgate_t, VD, E, 1u, gm->d_z);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_GATE, gm->d_xn, E, VD, 1u, gm->d_z);
            dim3 g_ab(HV, 1u, 1u);
            k_mm_f32<<<g_ab, 32, 0, gm->stream>>>(L->alpha, gm->d_xn, gm->d_al, E, HV);
            k_mm_f32<<<g_ab, 32, 0, gm->stream>>>(L->beta,  gm->d_xn, gm->d_be, E, HV);
            float *cs = gm->d_conv + (size_t)L->slot * (CK - 1u) * CH;
            float *st = gm->d_ssm  + (size_t)L->slot * HV * S * S;
            k_conv1d_silu<<<(CH + 255u) / 256u, 256, 0, gm->stream>>>(cs, gm->d_big, L->conv, gm->d_wconv, CH, CK);
            k_l2norm_heads<<<2u * HKk, 128, 0, gm->stream>>>(gm->d_wconv, S, m->eps);
            k_deltanet_step<<<HV, S, 0, gm->stream>>>(
                st, gm->d_wconv, gm->d_al, gm->d_be, L->dt, L->ssm_a, L->ssm_norm, gm->d_z,
                gm->d_o, HV, HKk, S, KD, m->eps, m->gdn_grouped
            );
            gpu_prep_q8(gm, gm->d_o, VD, 1u, L->wout_f);
            gpu_matmul(gm, L->wout, L->wout_t, E, VD, 1u, gm->d_att);
            gpu_lora_apply(gm, (int)il, BZ_LORA_SSM_OUT, gm->d_o, VD, E, 1u, gm->d_att);
        } else {
            gpu_prep_q8(gm, gm->d_xn, E, 1u, L->wq_f);
            gpu_matmul(gm, L->wq, L->wq_t, QW, E, 1u, gm->d_big);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_Q, gm->d_xn, E, QW, 1u, gm->d_big);
            if (L->wk_f != L->wq_f) gpu_prep_q8(gm, gm->d_xn, E, 1u, L->wk_f);
            gpu_matmul(gm, L->wk, L->wk_t, KW, E, 1u, gm->d_k);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_K, gm->d_xn, E, KW, 1u, gm->d_k);
            if (L->wv_f != L->wk_f) gpu_prep_q8(gm, gm->d_xn, E, 1u, L->wv_f);
            gpu_matmul(gm, L->wv, L->wv_t, KW, E, 1u, gm->d_v);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_V, gm->d_xn, E, KW, 1u, gm->d_v);
            if (gm->kv_fp16) {
                size_t slot_f16_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * D);
                k_qk_norm_rope_kv_f16<<<H + HK, D, 0, gm->stream>>>(
                    gm->d_big, gm->d_k, gm->d_v, L->q_norm, L->k_norm,
                    gm->d_kc_f16 + slot_f16_off, gm->d_vc_f16 + slot_f16_off,
                    H, HK, D, QS, KW, (uint32_t)m->n_rot, gm->d_pos, 0u, m->eps, m->rope_base,
                    m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                    m->llama4_beta, (uint32_t)m->llama4_orig_ctx
                );
                k_gqa_attn_f16<<<H, D, 0, gm->stream>>>(
                    gm->d_big, gm->d_kc_f16 + slot_f16_off, gm->d_vc_f16 + slot_f16_off, gm->d_o,
                    H, HK, D, QS, KW, gm->d_pos, 0u, m->dense
                );
            } else {
                size_t slot_q_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * (D >> 2));
                size_t slot_s_off = (size_t)L->slot * (size_t)m->ctx * (size_t)HK;
                k_qk_norm_rope_kv<<<H + HK, D, 0, gm->stream>>>(
                    gm->d_big, gm->d_k, gm->d_v, L->q_norm, L->k_norm,
                    gm->d_kc_q + slot_q_off, gm->d_kc_s + slot_s_off,
                    gm->d_vc_q + slot_q_off, gm->d_vc_s + slot_s_off,
                    H, HK, D, QS, KW, (uint32_t)m->n_rot, gm->d_pos, 0u, m->eps, m->rope_base,
                    m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                    m->llama4_beta, (uint32_t)m->llama4_orig_ctx
                );
                k_gqa_attn<<<H, D, 0, gm->stream>>>(
                    gm->d_big, gm->d_kc_q + slot_q_off, gm->d_kc_s + slot_s_off,
                    gm->d_vc_q + slot_q_off, gm->d_vc_s + slot_s_off, gm->d_o,
                    H, HK, D, QS, KW, gm->d_pos, 0u, m->dense
                );
            }
            gpu_prep_q8(gm, gm->d_o, OW, 1u, L->wo_f);
            gpu_matmul(gm, L->wo, L->wo_t, E, OW, 1u, gm->d_att);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_OUTPUT, gm->d_o, OW, E, 1u, gm->d_att);
        }
        k_add_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, L->post_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, 1u, L->fgate_f);
        gpu_matmul(gm, L->fgate, L->fgate_t, F, E, 1u, gm->d_g);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_GATE, gm->d_xn, E, F, 1u, gm->d_g);
        if (L->fup_f != L->fgate_f) gpu_prep_q8(gm, gm->d_xn, E, 1u, L->fup_f);
        gpu_matmul(gm, L->fup, L->fup_t, F, E, 1u, gm->d_u);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_UP, gm->d_xn, E, F, 1u, gm->d_u);
        k_swiglu<<<(F + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_g, gm->d_u, F);
        gpu_prep_q8(gm, gm->d_g, F, 1u, L->fdown_f);
        gpu_matmul(gm, L->fdown, L->fdown_t, E, F, 1u, gm->d_att);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_DOWN, gm->d_g, F, E, 1u, gm->d_att);
        if (il + 1 < m->n_layer) {
            k_add_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, gm->L[il + 1].attn_norm, E, m->eps);
        } else {
            k_add_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, gm->d_out_norm, E, m->eps);
        }
    }
    if (m->n_layer == 0) {
        k_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_out_norm, E, m->eps);
    }
    gpu_prep_q8(gm, gm->d_xn, E, 1u, m->output.folded);
    gpu_matmul(gm, gm->d_output, m->output.type, (uint32_t)m->n_vocab, E, 1u, gm->d_logits);
    k_argmax_vocab<<<1, 256, 0, gm->stream>>>(gm->d_logits, (uint32_t)m->n_vocab, gm->d_argmax);
    cudaMemcpyAsync(gm->h_argmax, gm->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);

    if (capturing) {
        cudaGraph_t graph = NULL;
        if (cudaStreamEndCapture(gm->stream, &graph) == cudaSuccess && graph) {
            if (cudaGraphInstantiate(&gm->decode_argmax_graph, graph, NULL, NULL, 0) == cudaSuccess) {
                fprintf(stderr, "[awzeal-cuda] v1.0 GPU-ARGMAX CUDA GRAPH CAPTURED (4-byte D2H, 1 launch/token!)\n");
                cudaGraphLaunch(gm->decode_argmax_graph, gm->stream);
            }
            cudaGraphDestroy(graph);
        }
    }
    if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
    gm->fwd_calls++;
    return *gm->h_argmax;
}

extern "C" int awzeal_cuda_attach_model(const bz_model_desc_t *desc, bz_gpu_hooks_t *hooks) {
    if (!desc || !hooks) return -1;
    if (!g_gpu_model) {
        g_gpu_model = (GpuModelCtx *)calloc(1, sizeof(GpuModelCtx));
        if (!g_gpu_model) return -2;
    } else {
        gpu_invalidate_decode_graphs(g_gpu_model);
        g_gpu_model->molora.enabled = 0;
        g_gpu_model->molora.capture_xn_enabled = 0;
        g_gpu_model->lora_any_active = 0;
    }
    GpuModelCtx *gm = g_gpu_model;
    gm->desc = *desc;
    const bz_model_desc_t *m = &gm->desc;
    const uint8_t *ub = g_cuda_ctx ? g_cuda_ctx->unified_base : NULL;
    size_t us = g_cuda_ctx ? g_cuda_ctx->unified_size : 0;

    if (!gm->stream) cudaStreamCreateWithFlags(&gm->stream, cudaStreamNonBlocking);

    /* Upload signs & output norm & output weight */
    for (int64_t i = 0; i < m->n_sign && i < 8; i++) {
        gm->d_sign[i] = (float *)upload_buf(m->sign[i], (size_t)m->sign_w[i] * sizeof(float), ub, us);
    }
    gm->d_out_norm = (float *)upload_buf(m->out_norm, (size_t)m->n_embd * sizeof(float), ub, us);
    gm->d_output   = upload_buf(m->output.data, wt_bytes(&m->output), ub, us);

    size_t total_vram = wt_bytes(&m->output);
    for (int64_t i = 0; i < m->n_layer; i++) {
        const bz_layer_desc_t *S = &m->L[i];
        GpuLayer *D = &gm->L[i];
        D->rec = S->rec; D->slot = S->slot;
        D->attn_norm = (float *)upload_buf(S->attn_norm, (size_t)m->n_embd * sizeof(float), ub, us);
        D->post_norm = (float *)upload_buf(S->post_norm, (size_t)m->n_embd * sizeof(float), ub, us);
        if (S->rec) {
            D->wqkv = upload_buf(S->wqkv.data, wt_bytes(&S->wqkv), ub, us); D->wqkv_t = S->wqkv.type; D->wqkv_f = S->wqkv.folded;
            D->wgate = upload_buf(S->wgate.data, wt_bytes(&S->wgate), ub, us); D->wgate_t = S->wgate.type; D->wgate_f = S->wgate.folded;
            D->wout = upload_buf(S->wout.data, wt_bytes(&S->wout), ub, us); D->wout_t = S->wout.type; D->wout_f = S->wout.folded;
            D->alpha = (float *)upload_buf(S->alpha, (size_t)m->dt_rank * (size_t)m->n_embd * sizeof(float), ub, us);
            D->beta  = (float *)upload_buf(S->beta,  (size_t)m->dt_rank * (size_t)m->n_embd * sizeof(float), ub, us);
            D->conv  = (float *)upload_buf(S->conv,  (size_t)m->conv_ch * (size_t)m->conv_k * sizeof(float), ub, us);
            D->dt    = (float *)upload_buf(S->dt,    (size_t)m->dt_rank * sizeof(float), ub, us);
            D->ssm_a = (float *)upload_buf(S->ssm_a, (size_t)m->dt_rank * sizeof(float), ub, us);
            D->ssm_norm = (float *)upload_buf(S->ssm_norm, (size_t)m->d_state * sizeof(float), ub, us);
            total_vram += wt_bytes(&S->wqkv) + wt_bytes(&S->wgate) + wt_bytes(&S->wout);
        } else {
            D->wq = upload_buf(S->wq.data, wt_bytes(&S->wq), ub, us); D->wq_t = S->wq.type; D->wq_f = S->wq.folded;
            D->wk = upload_buf(S->wk.data, wt_bytes(&S->wk), ub, us); D->wk_t = S->wk.type; D->wk_f = S->wk.folded;
            D->wv = upload_buf(S->wv.data, wt_bytes(&S->wv), ub, us); D->wv_t = S->wv.type; D->wv_f = S->wv.folded;
            D->wo = upload_buf(S->wo.data, wt_bytes(&S->wo), ub, us); D->wo_t = S->wo.type; D->wo_f = S->wo.folded;
            D->q_norm = (float *)upload_buf(S->q_norm, (size_t)m->head_dim * sizeof(float), ub, us);
            D->k_norm = (float *)upload_buf(S->k_norm, (size_t)m->head_dim * sizeof(float), ub, us);
            total_vram += wt_bytes(&S->wq) + wt_bytes(&S->wk) + wt_bytes(&S->wv) + wt_bytes(&S->wo);
        }
        D->fgate = upload_buf(S->fgate.data, wt_bytes(&S->fgate), ub, us); D->fgate_t = S->fgate.type; D->fgate_f = S->fgate.folded;
        D->fup   = upload_buf(S->fup.data,   wt_bytes(&S->fup),   ub, us); D->fup_t   = S->fup.type;   D->fup_f   = S->fup.folded;
        D->fdown = upload_buf(S->fdown.data, wt_bytes(&S->fdown), ub, us); D->fdown_t = S->fdown.type; D->fdown_f = S->fdown.folded;
        total_vram += wt_bytes(&S->fgate) + wt_bytes(&S->fup) + wt_bytes(&S->fdown);
    }

    /* Allocate persistent KV cache (multi-slot + 1 dummy padding slot; lean default for dense 40L mistral3) */
    uint32_t n_slots = (m->mistral3 && m->n_attn >= 24) ? 1u : ((m->ctx >= 131072) ? 4u : 8u);
    const char *env_slots = getenv("AWZEAL_MAX_SLOTS");
    if (env_slots && atoi(env_slots) >= 1 && atoi(env_slots) <= 16) n_slots = (uint32_t)atoi(env_slots);
    gm->num_slots = n_slots;
    /* Only allocate +1 dummy padding slot when batching B > 1; single-slot (n_slots=1) always runs B=Bp=1,
     * saving 50% KV VRAM so 32K FP16 KV on 14B models fits comfortably on 16 GB GPUs. */
    size_t alloc_slots = (n_slots > 1u) ? ((size_t)n_slots + 1u) : 1u;
    gm->alloc_slots = (uint32_t)alloc_slots;

    size_t KW = (size_t)(m->n_head_kv * m->head_dim);
    /* Auto-enable exact FP16 KV for mixed Q8_0 / Q4_K / Q6_K / PTQ2_A32 / mistral3 models; override with AWZEAL_KV_FP16=0/1. */
    int has_q8 = (m->mistral3 || m->output.type == TYPE_Q8_0 || m->output.type == TYPE_Q6_K || m->output.type == TYPE_Q4_K);
    for (int64_t il = 0; !has_q8 && il < m->n_layer; il++) {
        if (m->L[il].rec) has_q8 = (m->L[il].wqkv.type == TYPE_Q8_0 || m->L[il].wqkv.type == TYPE_PTQ2_A32);
        else has_q8 = (m->L[il].wq.type == TYPE_Q8_0 || m->L[il].wq.type == TYPE_PTQ2_A32);
    }
    const char *env_kv16 = getenv("AWZEAL_KV_FP16");
    gm->kv_fp16 = env_kv16 ? (atoi(env_kv16) != 0) : has_q8;

    if (m->n_attn > 0) {
        size_t kv_need_total = 0;
        if (gm->kv_fp16) {
            size_t kv_f16_b = (size_t)m->n_attn * (size_t)m->ctx * KW * sizeof(__half);
            kv_need_total = 2 * alloc_slots * kv_f16_b;
            size_t vf = 0, vt = 0;
            if (cudaMemGetInfo(&vf, &vt) == cudaSuccess && vt > 0 && kv_need_total > vf) {
                fprintf(stderr, "[awzeal-cuda] FATAL: FP16 KV cache (ctx=%lld, slots=%u, alloc=%zu, %.3f GiB) exceeds free VRAM (%.3f / %.3f GiB)\n",
                        (long long)m->ctx, n_slots, alloc_slots, (double)kv_need_total / (1024.0 * 1024.0 * 1024.0),
                        (double)vf / (1024.0 * 1024.0 * 1024.0), (double)vt / (1024.0 * 1024.0 * 1024.0));
                return -12;
            }
            if (cudaMalloc(&gm->d_kc_f16, alloc_slots * kv_f16_b) != cudaSuccess ||
                cudaMalloc(&gm->d_vc_f16, alloc_slots * kv_f16_b) != cudaSuccess) {
                if (gm->d_kc_f16) { cudaFree(gm->d_kc_f16); gm->d_kc_f16 = NULL; }
                if (gm->d_vc_f16) { cudaFree(gm->d_vc_f16); gm->d_vc_f16 = NULL; }
                cudaGetLastError();
                fprintf(stderr, "[awzeal-cuda] FATAL: FP16 KV cudaMalloc failed (%.3f GiB)\n",
                        (double)kv_need_total / (1024.0 * 1024.0 * 1024.0));
                return -12;
            }
            gm->kv_f16_bytes = kv_f16_b;
            total_vram += kv_need_total;
        } else {
            size_t kv_q_b = (size_t)m->n_attn * (size_t)m->ctx * (size_t)(m->n_head_kv * (m->head_dim >> 2));
            size_t kv_s_b = (size_t)m->n_attn * (size_t)m->ctx * (size_t)m->n_head_kv * sizeof(__half);
            kv_need_total = 2 * alloc_slots * (kv_q_b + kv_s_b);
            size_t vf = 0, vt = 0;
            if (cudaMemGetInfo(&vf, &vt) == cudaSuccess && vt > 0 && kv_need_total > vf) {
                fprintf(stderr, "[awzeal-cuda] FATAL: TQ2 KV cache (ctx=%lld, slots=%u, alloc=%zu, %.3f GiB) exceeds free VRAM (%.3f / %.3f GiB)\n",
                        (long long)m->ctx, n_slots, alloc_slots, (double)kv_need_total / (1024.0 * 1024.0 * 1024.0),
                        (double)vf / (1024.0 * 1024.0 * 1024.0), (double)vt / (1024.0 * 1024.0 * 1024.0));
                return -12;
            }
            if (cudaMalloc(&gm->d_kc_q, alloc_slots * kv_q_b) != cudaSuccess ||
                cudaMalloc(&gm->d_vc_q, alloc_slots * kv_q_b) != cudaSuccess ||
                cudaMalloc(&gm->d_kc_s, alloc_slots * kv_s_b) != cudaSuccess ||
                cudaMalloc(&gm->d_vc_s, alloc_slots * kv_s_b) != cudaSuccess) {
                if (gm->d_kc_q) { cudaFree(gm->d_kc_q); gm->d_kc_q = NULL; }
                if (gm->d_vc_q) { cudaFree(gm->d_vc_q); gm->d_vc_q = NULL; }
                if (gm->d_kc_s) { cudaFree(gm->d_kc_s); gm->d_kc_s = NULL; }
                if (gm->d_vc_s) { cudaFree(gm->d_vc_s); gm->d_vc_s = NULL; }
                cudaGetLastError();
                fprintf(stderr, "[awzeal-cuda] FATAL: TQ2 KV cudaMalloc failed (%.3f GiB)\n",
                        (double)kv_need_total / (1024.0 * 1024.0 * 1024.0));
                return -12;
            }
            gm->kv_q_bytes = kv_q_b;
            gm->kv_s_bytes = kv_s_b;
            total_vram += kv_need_total;
        }
    }
    if (m->n_rec > 0) {
        size_t conv_b = (size_t)m->n_rec * (size_t)(m->conv_k - 1) * (size_t)m->conv_ch * sizeof(float);
        size_t ssm_b  = (size_t)m->n_rec * (size_t)m->dt_rank * (size_t)m->d_state * (size_t)m->d_state * sizeof(float);
        if (cudaMalloc(&gm->d_conv, alloc_slots * conv_b) != cudaSuccess ||
            cudaMalloc(&gm->d_ssm,  alloc_slots * ssm_b)  != cudaSuccess) {
            if (gm->d_conv) { cudaFree(gm->d_conv); gm->d_conv = NULL; }
            if (gm->d_ssm)  { cudaFree(gm->d_ssm);  gm->d_ssm  = NULL; }
            cudaGetLastError();
            fprintf(stderr, "[awzeal-cuda] FATAL: recurrent state cudaMalloc failed\n");
            return -12;
        }
        cudaMemset(gm->d_conv, 0, alloc_slots * conv_b);
        cudaMemset(gm->d_ssm,  0, alloc_slots * ssm_b);
        gm->conv_bytes = conv_b;
        gm->ssm_bytes  = ssm_b;
        total_vram += alloc_slots * (conv_b + ssm_b);
    }

    /* Allocate GPU scratch buffers for up to AWZEAL_PREFILL_TMAX (256) tokens */
    size_t Tmax = AWZEAL_PREFILL_TMAX;
    size_t E = (size_t)m->n_embd, F = (size_t)m->n_ff;
    size_t QW = (size_t)(m->n_head * (m->dense ? m->head_dim : 2 * m->head_dim));
    size_t OW = (size_t)(m->n_head * m->head_dim);
    size_t CH = (size_t)m->conv_ch, VD = (size_t)m->v_dim, HV = (size_t)m->dt_rank;
    size_t big_w = QW > CH ? QW : CH;
    size_t o_w   = OW > VD ? OW : VD;
    size_t max_k = F;
    if (E > max_k) max_k = E;
    if (o_w > max_k) max_k = o_w;

    cudaMalloc(&gm->d_x,     Tmax * E * sizeof(float));
    cudaMalloc(&gm->d_xn,    Tmax * E * sizeof(float));
    cudaMalloc(&gm->d_h,     Tmax * max_k * sizeof(float));
    cudaMalloc(&gm->d_big,   Tmax * big_w * sizeof(float));
    cudaMalloc(&gm->d_z,     Tmax * (VD > 1 ? VD : 1) * sizeof(float));
    cudaMalloc(&gm->d_g,     Tmax * F * sizeof(float));
    cudaMalloc(&gm->d_u,     Tmax * F * sizeof(float));
    cudaMalloc(&gm->d_o,     Tmax * o_w * sizeof(float));
    cudaMalloc(&gm->d_k,     Tmax * KW * sizeof(float));
    cudaMalloc(&gm->d_v,     Tmax * KW * sizeof(float));
    cudaMalloc(&gm->d_al,    Tmax * (HV > 1 ? HV : 1) * sizeof(float));
    cudaMalloc(&gm->d_be,    Tmax * (HV > 1 ? HV : 1) * sizeof(float));
    cudaMalloc(&gm->d_att,   Tmax * E * sizeof(float));
    cudaMalloc(&gm->d_wconv, Tmax * (CH > 1 ? CH : 1) * sizeof(float));
    cudaMalloc(&gm->d_logits, 8u * (size_t)m->n_vocab * sizeof(float));
    cudaMalloc(&gm->d_act_d,   Tmax * (max_k >> 5) * sizeof(uint32_t));
    cudaMalloc(&gm->d_act_qs,  Tmax * max_k * sizeof(int8_t));
    cudaMalloc(&gm->d_act_f16, Tmax * max_k * sizeof(__half));
    cudaMalloc(&gm->d_w_f16,   (size_t)2048u * max_k * sizeof(__half));
    cudaMalloc(&gm->d_lora_tmp,   Tmax * (size_t)BZ_GPU_LORA_MAX_RANK * sizeof(float));
    cudaMalloc(&gm->d_lora_x_f16, Tmax * max_k * sizeof(__half));
    cudaMalloc(&gm->d_lora_h_f16, Tmax * (size_t)BZ_GPU_LORA_MAX_RANK * sizeof(__half));
    cudaMalloc(&gm->molora.d_gates, Tmax * (size_t)BZ_LORA_MAX_ADAPTERS * sizeof(float));
    cudaMemset(gm->molora.d_gates, 0, Tmax * (size_t)BZ_LORA_MAX_ADAPTERS * sizeof(float));
    cudaMalloc(&gm->molora.d_route_counts, 64u * (size_t)BZ_MOLORA_MAX_ROWS * sizeof(uint64_t));
    cudaMemset(gm->molora.d_route_counts, 0, 64u * (size_t)BZ_MOLORA_MAX_ROWS * sizeof(uint64_t));
    if (cublasCreate(&gm->cublas) == CUBLAS_STATUS_SUCCESS) {
        cublasSetStream(gm->cublas, gm->stream);
    } else {
        gm->cublas = NULL;
    }
    cudaMalloc(&gm->d_cands,  2048 * sizeof(int32_t));
    cudaMalloc(&gm->d_cand_scores, 2048 * sizeof(float));
    cudaMalloc(&gm->d_recent_ids, 512 * sizeof(int32_t));
    cudaMalloc(&gm->d_cand_count, sizeof(uint32_t));
    cudaMalloc(&gm->d_sample_max, 256 * sizeof(float));
    size_t flash_splits = 16u;
    size_t flash_heads  = (size_t)(m->n_head > 0 ? m->n_head : 1);
    size_t flash_dim    = (size_t)(m->head_dim > 0 ? m->head_dim : 128);
    cudaMalloc(&gm->d_flash_o, 8u * flash_heads * flash_splits * flash_dim * sizeof(float));
    cudaMalloc(&gm->d_flash_m, 8u * flash_heads * flash_splits * sizeof(float));
    cudaMalloc(&gm->d_flash_l, 8u * flash_heads * flash_splits * sizeof(float));
    cudaMalloc(&gm->d_pos,    sizeof(uint32_t));
    cudaMalloc(&gm->d_argmax, sizeof(int32_t));
    cudaMalloc(&gm->d_batch_slots,  16 * sizeof(uint32_t));
    cudaMalloc(&gm->d_batch_pos,    16 * sizeof(uint32_t));
    cudaMalloc(&gm->d_batch_argmax, 16 * sizeof(int32_t));
    cudaMalloc(&gm->d_slot_rope_delta, alloc_slots * sizeof(int32_t));
    cudaMemset(gm->d_slot_rope_delta, 0, alloc_slots * sizeof(int32_t));
    cudaMalloc(&gm->d_prefill_thw,  Tmax * 3u * sizeof(int32_t));

    cudaHostAlloc(&gm->h_x_in, Tmax * E * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_prefill_thw, Tmax * 3u * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_rope_delta_tmp, sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_logits_out, (size_t)m->n_vocab * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_cands, 2048 * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_cand_scores, 2048 * sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_cand_count, sizeof(uint32_t), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_sample_max, sizeof(float), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_pos, sizeof(uint32_t), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_batch_slots,  16 * sizeof(uint32_t), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_batch_pos,    16 * sizeof(uint32_t), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_batch_argmax, 16 * sizeof(int32_t),  cudaHostAllocMapped);
    cudaHostAlloc(&gm->h_argmax, sizeof(int32_t), cudaHostAllocDefault);

    /* DeepInfer Dec 1-derived Batched Target-Sampling CUDA Graph + Mapped Pinned I/O + ZOS Async Event */
    cudaMalloc(&gm->d_samp_ctrl,       sizeof(AwzealBatchSampleCtrl));
    cudaMalloc(&gm->d_samp_blk_max,    AWZEAL_SAMP_MAX_BATCH * AWZEAL_SAMP_STAGE1_BLKS * sizeof(float));
    cudaMalloc(&gm->d_samp_blk_idx,    AWZEAL_SAMP_MAX_BATCH * AWZEAL_SAMP_STAGE1_BLKS * sizeof(int32_t));
    cudaMalloc(&gm->d_samp_row_max,    AWZEAL_SAMP_MAX_BATCH * sizeof(float));
    cudaMalloc(&gm->d_samp_row_argmax, AWZEAL_SAMP_MAX_BATCH * sizeof(int32_t));
    cudaMalloc(&gm->d_samp_cand_cnt,   AWZEAL_SAMP_MAX_BATCH * sizeof(uint32_t));
    cudaMalloc(&gm->d_samp_cands,      AWZEAL_SAMP_MAX_BATCH * AWZEAL_SAMP_TOP_CAP * sizeof(int32_t));
    cudaMalloc(&gm->d_samp_scores,     AWZEAL_SAMP_MAX_BATCH * AWZEAL_SAMP_TOP_CAP * sizeof(float));
    cudaMalloc(&gm->d_batch_sampled,   16 * sizeof(int32_t));
    cudaHostAlloc(&gm->h_samp_ctrl,     sizeof(AwzealBatchSampleCtrl), cudaHostAllocDefault);
    cudaHostAlloc(&gm->h_batch_sampled, 16 * sizeof(int32_t), cudaHostAllocMapped);
    memset(gm->h_samp_ctrl, 0, sizeof(AwzealBatchSampleCtrl));

    gm->d_batch_argmax_mapped  = NULL;
    gm->d_batch_sampled_mapped = NULL;
    {
        int dev_id = 0;
        cudaDeviceProp prop;
        if (cudaGetDevice(&dev_id) == cudaSuccess &&
            cudaGetDeviceProperties(&prop, dev_id) == cudaSuccess &&
            prop.canMapHostMemory) {
            void *p_arg = NULL, *p_smp = NULL;
            if (cudaHostGetDevicePointer(&p_arg, gm->h_batch_argmax, 0) == cudaSuccess) {
                gm->d_batch_argmax_mapped = (int32_t *)p_arg;
            }
            if (cudaHostGetDevicePointer(&p_smp, gm->h_batch_sampled, 0) == cudaSuccess) {
                gm->d_batch_sampled_mapped = (int32_t *)p_smp;
            }
        }
    }
    cudaEventCreateWithFlags(&gm->step_done_ev, cudaEventDisableTiming);
    gm->async_pending = 0;
    gm->async_need_sample = 0;
    gm->async_B = 0;

    gm->ready = 1;
    hooks->gpu_forward = gpu_forward_full;
    hooks->gpu_reset   = gpu_reset_state;
    hooks->gpu_forward_argmax = gpu_forward_argmax;
    fprintf(stderr, "[awzeal-cuda] v0.7 FULL-GPU-RESIDENT + %s KV attached: %lld layers, %.2f GiB %s (KV=%.1f MB/slot)\n",
            gm->kv_fp16 ? "FP16" : "TURBOQUANT-1.58B",
            (long long)m->n_layer, (double)total_vram / (1024.0 * 1024.0 * 1024.0),
            ub ? "ZERO-COPY UNIFIED" : "VRAM",
            (double)(gm->kv_fp16 ? (2 * gm->kv_f16_bytes) : (2 * (gm->kv_q_bytes + gm->kv_s_bytes))) / (1024.0 * 1024.0));
    return 0;
}

/* AitherKVCache introspection & VRAM query (used by awzeal_serve.py for honest auto-ctx & /v1/models) */
extern "C" int awzeal_cuda_get_vram(size_t *free_b, size_t *total_b) {
    size_t f = 0, t = 0;
    cudaError_t er = cudaMemGetInfo(&f, &t);
    if (er != cudaSuccess) {
        cudaGetLastError();
        if (free_b) *free_b = 0;
        if (total_b) *total_b = 0;
        return -1;
    }
    if (free_b) *free_b = f;
    if (total_b) *total_b = t;
    return 0;
}

extern "C" int awzeal_cuda_kv_format(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    return g_gpu_model->kv_fp16 ? 0 : 1; /* 0 = fp16, 1 = tq2 (1.58-bit TurboQuant) */
}

extern "C" size_t awzeal_cuda_kv_bytes_per_token(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return 0;
    const bz_model_desc_t *m = &g_gpu_model->desc;
    if (m->n_attn <= 0) return 0;
    if (g_gpu_model->kv_fp16) {
        return 2u * (size_t)m->n_attn * (size_t)m->n_head_kv * (size_t)m->head_dim * sizeof(__half);
    }
    return 2u * (size_t)m->n_attn * (size_t)m->n_head_kv * ((size_t)(m->head_dim >> 2) + sizeof(__half));
}

extern "C" size_t awzeal_cuda_kv_total_bytes(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return 0;
    size_t slot_kv = g_gpu_model->kv_fp16
        ? (2u * g_gpu_model->kv_f16_bytes)
        : (2u * (g_gpu_model->kv_q_bytes + g_gpu_model->kv_s_bytes));
    return (size_t)g_gpu_model->alloc_slots * slot_kv;
}

/* AitherKVCache /slots save & restore (dumps compressed TurboQuant KV + DeltaNet state) */
extern "C" size_t awzeal_cuda_state_size(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return 0;
    size_t kv_b = g_gpu_model->kv_fp16
        ? (2 * g_gpu_model->kv_f16_bytes)
        : (2 * (g_gpu_model->kv_q_bytes + g_gpu_model->kv_s_bytes));
    return kv_b + g_gpu_model->conv_bytes + g_gpu_model->ssm_bytes;
}

extern "C" int awzeal_cuda_dump_state(uint8_t *dst, size_t cap) {
    if (!g_gpu_model || !g_gpu_model->ready || !dst) return -1;
    GpuModelCtx *gm = g_gpu_model;
    size_t need = awzeal_cuda_state_size();
    if (cap < need) return -2;
    cudaStreamSynchronize(gm->stream);
    size_t off = 0;
    if (gm->kv_fp16 && gm->kv_f16_bytes) {
        cudaMemcpy(dst + off, gm->d_kc_f16, gm->kv_f16_bytes, cudaMemcpyDeviceToHost); off += gm->kv_f16_bytes;
        cudaMemcpy(dst + off, gm->d_vc_f16, gm->kv_f16_bytes, cudaMemcpyDeviceToHost); off += gm->kv_f16_bytes;
    } else if (gm->kv_q_bytes) {
        cudaMemcpy(dst + off, gm->d_kc_q, gm->kv_q_bytes, cudaMemcpyDeviceToHost); off += gm->kv_q_bytes;
        cudaMemcpy(dst + off, gm->d_vc_q, gm->kv_q_bytes, cudaMemcpyDeviceToHost); off += gm->kv_q_bytes;
        cudaMemcpy(dst + off, gm->d_kc_s, gm->kv_s_bytes, cudaMemcpyDeviceToHost); off += gm->kv_s_bytes;
        cudaMemcpy(dst + off, gm->d_vc_s, gm->kv_s_bytes, cudaMemcpyDeviceToHost); off += gm->kv_s_bytes;
    }
    if (gm->conv_bytes) { cudaMemcpy(dst + off, gm->d_conv, gm->conv_bytes, cudaMemcpyDeviceToHost); off += gm->conv_bytes; }
    if (gm->ssm_bytes)  { cudaMemcpy(dst + off, gm->d_ssm,  gm->ssm_bytes,  cudaMemcpyDeviceToHost); off += gm->ssm_bytes; }
    return 0;
}

extern "C" int awzeal_cuda_load_state(const uint8_t *src, size_t len) {
    if (!g_gpu_model || !g_gpu_model->ready || !src) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (len < awzeal_cuda_state_size()) return -2;
    size_t off = 0;
    if (gm->kv_fp16 && gm->kv_f16_bytes) {
        cudaMemcpyAsync(gm->d_kc_f16, src + off, gm->kv_f16_bytes, cudaMemcpyHostToDevice, gm->stream); off += gm->kv_f16_bytes;
        cudaMemcpyAsync(gm->d_vc_f16, src + off, gm->kv_f16_bytes, cudaMemcpyHostToDevice, gm->stream); off += gm->kv_f16_bytes;
    } else if (gm->kv_q_bytes) {
        cudaMemcpyAsync(gm->d_kc_q, src + off, gm->kv_q_bytes, cudaMemcpyHostToDevice, gm->stream); off += gm->kv_q_bytes;
        cudaMemcpyAsync(gm->d_vc_q, src + off, gm->kv_q_bytes, cudaMemcpyHostToDevice, gm->stream); off += gm->kv_q_bytes;
        cudaMemcpyAsync(gm->d_kc_s, src + off, gm->kv_s_bytes, cudaMemcpyHostToDevice, gm->stream); off += gm->kv_s_bytes;
        cudaMemcpyAsync(gm->d_vc_s, src + off, gm->kv_s_bytes, cudaMemcpyHostToDevice, gm->stream); off += gm->kv_s_bytes;
    }
    if (gm->conv_bytes) { cudaMemcpyAsync(gm->d_conv, src + off, gm->conv_bytes, cudaMemcpyHostToDevice, gm->stream); off += gm->conv_bytes; }
    if (gm->ssm_bytes)  { cudaMemcpyAsync(gm->d_ssm,  src + off, gm->ssm_bytes,  cudaMemcpyHostToDevice, gm->stream); off += gm->ssm_bytes; }
    return cudaStreamSynchronize(gm->stream) == cudaSuccess ? 0 : -3;
}

/* Fast device-to-device DeltaNet recurrent checkpoint/restore (<0.04ms) for lossless speculative decoding */
extern "C" int awzeal_cuda_rec_checkpoint(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (gm->conv_bytes && !gm->d_conv_bak) {
        if (cudaMalloc(&gm->d_conv_bak, gm->conv_bytes) != cudaSuccess) return -2;
    }
    if (gm->ssm_bytes && !gm->d_ssm_bak) {
        if (cudaMalloc(&gm->d_ssm_bak, gm->ssm_bytes) != cudaSuccess) return -3;
    }
    if (gm->conv_bytes) cudaMemcpyAsync(gm->d_conv_bak, gm->d_conv, gm->conv_bytes, cudaMemcpyDeviceToDevice, gm->stream);
    if (gm->ssm_bytes)  cudaMemcpyAsync(gm->d_ssm_bak,  gm->d_ssm,  gm->ssm_bytes,  cudaMemcpyDeviceToDevice, gm->stream);
    return 0;
}

extern "C" int awzeal_cuda_rec_restore(void) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (gm->conv_bytes && gm->d_conv_bak) cudaMemcpyAsync(gm->d_conv, gm->d_conv_bak, gm->conv_bytes, cudaMemcpyDeviceToDevice, gm->stream);
    if (gm->ssm_bytes  && gm->d_ssm_bak)  cudaMemcpyAsync(gm->d_ssm,  gm->d_ssm_bak,  gm->ssm_bytes,  cudaMemcpyDeviceToDevice, gm->stream);
    return 0;
}

#include "awzeal_batch.cu"
#include "awzeal_mmproj.cu"
#include "awzeal_worldmodel.cu"

/* ── bz_mmproj_* & bz_audioproj_* C ABI (bonsai.h) ── */
#ifndef _WIN32
#include <dlfcn.h>
#endif

extern "C" int bz_mmproj_load(const char *gguf_path) {
    return awzeal_mmproj_load(gguf_path);
}
extern "C" void bz_mmproj_free(void) {
    awzeal_mmproj_free();
}
extern "C" int bz_mmproj_ready(void) {
    return (g_mmproj && g_mmproj->ready) ? 1 : 0;
}
extern "C" int bz_mmproj_is_pixtral(void) {
    return awzeal_mmproj_is_pixtral();
}
extern "C" size_t bz_mmproj_vram_bytes(void) {
    return (g_mmproj && g_mmproj->ready) ? g_mmproj->vram_weights_bytes : 0;
}
extern "C" int bz_mmproj_dims(int *out_patch, int *out_merge, int *out_proj_dim, int *out_img_size,
                              float *out_mean3, float *out_std3) {
    return awzeal_mmproj_dims(out_patch, out_merge, out_proj_dim, out_img_size, out_mean3, out_std3);
}
extern "C" int bz_mmproj_encode_rgb(const float *rgb_chw, int width, int height,
                                    float *out_embd_f32, int *out_nx, int *out_ny) {
    return awzeal_mmproj_encode_rgb(rgb_chw, width, height, out_embd_f32, out_nx, out_ny);
}

static void *g_cuda_wh_so = NULL;
static int (*g_cuda_wh_load)(const char *, int) = NULL;
static int (*g_cuda_ap_load)(const char *) = NULL;
static void (*g_cuda_ap_free)(void) = NULL;
static int (*g_cuda_ap_ready)(void) = NULL;
static size_t (*g_cuda_ap_vram)(void) = NULL;
static int (*g_cuda_ap_dims)(int *, int *, int *, int *, int *) = NULL;
static int (*g_cuda_ap_enc)(const float *, int, int, float *, int *) = NULL;

static void cuda_resolve_whisper_ap(void) {
    if (g_cuda_wh_so) return;
#ifndef _WIN32
    Dl_info dli;
    if (dladdr((const void *)&cuda_resolve_whisper_ap, &dli) && dli.dli_fname) {
        const char *slash = strrchr(dli.dli_fname, '/');
        if (slash) {
            size_t dlen = (size_t)(slash - dli.dli_fname);
            char sib[1024];
            if (dlen + 32 < sizeof(sib)) {
                memcpy(sib, dli.dli_fname, dlen);
                snprintf(sib + dlen, sizeof(sib) - dlen, "/libawzeal_whisper.so");
                g_cuda_wh_so = dlopen(sib, RTLD_LAZY | RTLD_LOCAL);
            }
        }
    }
    if (!g_cuda_wh_so) g_cuda_wh_so = dlopen("libawzeal_whisper.so", RTLD_LAZY | RTLD_LOCAL);
    if (!g_cuda_wh_so) g_cuda_wh_so = dlopen("/opt/awzeal/out-bonsai/libawzeal_whisper.so", RTLD_LAZY | RTLD_LOCAL);
    if (g_cuda_wh_so) {
        g_cuda_wh_load  = (int (*)(const char *, int))dlsym(g_cuda_wh_so, "awzeal_whisper_load");
        g_cuda_ap_load  = (int (*)(const char *))dlsym(g_cuda_wh_so, "awzeal_audioproj_load");
        g_cuda_ap_free  = (void (*)(void))dlsym(g_cuda_wh_so, "awzeal_audioproj_free");
        g_cuda_ap_ready = (int (*)(void))dlsym(g_cuda_wh_so, "awzeal_audioproj_is_ready");
        g_cuda_ap_vram  = (size_t (*)(void))dlsym(g_cuda_wh_so, "awzeal_audioproj_vram_bytes");
        g_cuda_ap_dims  = (int (*)(int *, int *, int *, int *, int *))dlsym(g_cuda_wh_so, "awzeal_audioproj_dims");
        g_cuda_ap_enc   = (int (*)(const float *, int, int, float *, int *))dlsym(g_cuda_wh_so, "awzeal_audio_encode_mel");
    }
#endif
}

extern "C" int bz_whisper_load_encoder(const char *gguf_path) {
    cuda_resolve_whisper_ap();
    return g_cuda_wh_load ? g_cuda_wh_load(gguf_path, 0) : -1;
}
extern "C" int bz_audioproj_load(const char *gguf_path) {
    cuda_resolve_whisper_ap();
    return g_cuda_ap_load ? g_cuda_ap_load(gguf_path) : -1;
}
extern "C" void bz_audioproj_free(void) {
    if (g_cuda_ap_free) g_cuda_ap_free();
}
extern "C" int bz_audioproj_ready(void) {
    return g_cuda_ap_ready ? g_cuda_ap_ready() : 0;
}
extern "C" size_t bz_audioproj_vram_bytes(void) {
    return g_cuda_ap_vram ? g_cuda_ap_vram() : 0;
}
extern "C" int bz_audioproj_dims(int *out_n_mels, int *out_downsample, int *out_d_in, int *out_d_hidden, int *out_d_out) {
    return g_cuda_ap_dims ? g_cuda_ap_dims(out_n_mels, out_downsample, out_d_in, out_d_hidden, out_d_out) : -1;
}
extern "C" int bz_audioproj_encode_mel(const float *mel_f32, int n_mels, int n_frames,
                                       float *out_embd_f32, int *out_n_toks) {
    return g_cuda_ap_enc ? g_cuda_ap_enc(mel_f32, n_mels, n_frames, out_embd_f32, out_n_toks) : -1;
}
