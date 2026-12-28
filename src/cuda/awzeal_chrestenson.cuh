/*
 * awzeal_chrestenson.cuh — Radix-3 Chrestenson & Mixed-Radix 3 * 2^k Orthogonal
 *                          Butterflies for 1536 / 3072 / 6144-Wide LLM Projections
 *                          + Unitary Complex Ch1 / Ch2 RoPE KV Cache Rotation
 *
 * Inspired by:
 *   - "Ternary Logic Design in Topological Quantum Computing" (arXiv:2204.01000v3)
 *
 * 1. Real-Orthogonal 3-Point Householder Butterfly Q3:
 *      Q3 = I_3 - (2/3) * 1 * 1^T = (1/3) * [[ 1, -2, -2],
 *                                            [-2,  1, -2],
 *                                            [-2, -2,  1]]
 *    Exact properties:
 *      - Q3^T * Q3 = I_3, Q3^T = Q3, Q3^2 = I_3 (involutory: forward == inverse!)
 *      - Lower coherence than 3-pt Hartley (max |Q3_ij| = 2/3 = 0.667 vs 0.789)
 *      - Only 4 FLOPs per 3-element butterfly: s = (2/3)*(a+b+c); y = x - s
 *
 *    Composed with normalized Sylvester FWHT H_{2^k}:
 *      T_{3 * 2^k} = Q3 (x) H_{2^k}
 *    Exact O(N log N), ZERO padding, ZERO complex arithmetic, involutory (T^2 = I)
 *    for exact LLM hidden widths:
 *      - N = 1536 = 3 *  512  (coherence 0.0295 vs chunked-128 0.0884 -> 3.00x lower)
 *      - N = 3072 = 3 * 1024  (coherence 0.0208 vs chunked-128 0.0884 -> 4.24x lower)
 *      - N = 6144 = 3 * 2048  (coherence 0.0147 vs chunked-128 0.0884 -> 6.00x lower)
 *
 * 2. Unitary Complex Chrestenson Transform Ch1 / Ch2 (omega = exp(2*pi*i/3)):
 *      Ch1 = (1/sqrt(3)) * [[1, 1, 1], [1, w, w^2], [1, w^2, w]]
 *      Ch2 = Ch1^H = (1/sqrt(3)) * [[1, 1, 1], [1, w^2, w], [1, w, w^2]]
 *    Exact properties:
 *      - Ch1 * Ch2 = I_3, Ch2 * Ch1 = I_3 (exact unitary)
 *      - Preserves complex inner products Re<Ch1 q, Ch1 k> = Re<q, k>
 *      - Crushes RoPE complex-pair outliers across 3-pair groups before TQ2/TQ3 KV quant
 */
#pragma once

#include "awzeal_hip_compat.h"
#include <stdint.h>
#include <math.h>

/* Exact compile-time constants */
#define AWZEAL_TWO_THIRDS     0.66666666666666662966f
#define AWZEAL_INV_SQRT3      0.57735026918962576451f
#define AWZEAL_SQRT3_OVER_2   0.86602540378443864676f

/* Real-orthogonal 3-point Householder butterfly Q3 (exact: Q3^T Q3 = I, Q3^2 = I) */
static __host__ __device__ __forceinline__ void awzeal_q3_butterfly(
    float a, float b, float c,
    float &oa, float &ob, float &oc
) {
    const float s = AWZEAL_TWO_THIRDS * (a + b + c);
    oa = a - s;
    ob = b - s;
    oc = c - s;
}

/* Real-orthogonal 3-point Discrete Hartley butterfly H3 (exact: H3^T H3 = I, H3^2 = I) */
static __host__ __device__ __forceinline__ void awzeal_h3_butterfly(
    float a, float b, float c,
    float &oa, float &ob, float &oc
) {
    /* alpha = (-1 + sqrt(3))/2, beta = (-1 - sqrt(3))/2 */
    const float alpha =  0.36602540378443864676f;
    const float beta  = -1.36602540378443864676f;
    oa = AWZEAL_INV_SQRT3 * (a + b + c);
    ob = AWZEAL_INV_SQRT3 * (a + alpha * b + beta  * c);
    oc = AWZEAL_INV_SQRT3 * (a + beta  * b + alpha * c);
}

/*
 * Unitary complex 3-point Chrestenson transform Ch1 (sign = +1) or Ch2 = Ch1^H (sign = -1).
 * Operates on 3 complex RoPE pairs: (r0, i0), (r1, i1), (r2, i2).
 *   w   = -0.5 + i * (sqrt(3)/2)   [for Ch1, sign = +1]
 *   w^2 = -0.5 - i * (sqrt(3)/2)
 * For Ch2 (sign = -1), swap w <-> w^2 (i.e. negate the imaginary part of w).
 */
template <int SIGN>
static __host__ __device__ __forceinline__ void awzeal_chrestenson3_complex(
    float r0, float i0,
    float r1, float i1,
    float r2, float i2,
    float &or0, float &oi0,
    float &or1, float &oi1,
    float &or2, float &oi2
) {
    const float s3_2 = (SIGN > 0) ? AWZEAL_SQRT3_OVER_2 : -AWZEAL_SQRT3_OVER_2;
    const float sum_r  = r1 + r2;
    const float sum_i  = i1 + i2;
    const float diff_r = r1 - r2;
    const float diff_i = i1 - i2;

    /* y0 = (z0 + z1 + z2) / sqrt(3) */
    or0 = AWZEAL_INV_SQRT3 * (r0 + sum_r);
    oi0 = AWZEAL_INV_SQRT3 * (i0 + sum_i);

    /* w*z1 + w^2*z2 = -0.5*(z1+z2) + i*s3_2*(z1-z2)
     *               = (-0.5*sum_r - s3_2*diff_i) + i*(-0.5*sum_i + s3_2*diff_r) */
    const float base_r = r0 - 0.5f * sum_r;
    const float base_i = i0 - 0.5f * sum_i;
    const float rot_r  = s3_2 * diff_i;
    const float rot_i  = s3_2 * diff_r;

    or1 = AWZEAL_INV_SQRT3 * (base_r - rot_r);
    oi1 = AWZEAL_INV_SQRT3 * (base_i + rot_i);

    or2 = AWZEAL_INV_SQRT3 * (base_r + rot_r);
    oi2 = AWZEAL_INV_SQRT3 * (base_i - rot_i);
}

#ifdef __CUDACC__

/*
 * Mixed-Radix 3 * 2^K Full-Width Orthogonal Transform Kernel: T_{3*M} = Q3 (x) H_M
 * Supports M = 512 (N=1536), M = 1024 (N=3072), M = 2048 (N=6144) in shared memory!
 * Grid = (n_rows), Block = (256 threads).
 * Exact O(N log N), ZERO padding, involutory (T^2 = I, T^T T = I).
 */
template <int M_POW2>
__global__ void k_awzeal_mixed_radix_3x2k(
    const float * __restrict__ in,
    float * __restrict__ out,
    int n_rows
) {
    static_assert((M_POW2 & (M_POW2 - 1)) == 0 && M_POW2 >= 64 && M_POW2 <= 2048,
                  "M_POW2 must be power of 2 in [64, 2048]");
    __shared__ float sm[3 * M_POW2];

    const int row = blockIdx.x;
    if (row >= n_rows) return;
    const int tid = threadIdx.x;
    const int N   = 3 * M_POW2;
    const float *src = in  + (size_t)row * N;
    float       *dst = out + (size_t)row * N;

    /* Stage 1: Radix-3 Householder Q3 butterfly across the 3 banks [0, M, 2M) */
    for (int j = tid; j < M_POW2; j += blockDim.x) {
        float oa, ob, oc;
        awzeal_q3_butterfly(src[j], src[j + M_POW2], src[j + 2 * M_POW2], oa, ob, oc);
        sm[j]              = oa;
        sm[j + M_POW2]     = ob;
        sm[j + 2 * M_POW2] = oc;
    }
    __syncthreads();

    /* Stage 2: Exact normalized radix-2 FWHT H_{M_POW2} independently on each of the 3 banks */
    const int half_m = M_POW2 >> 1;
    for (int step = 1; step < M_POW2; step <<= 1) {
        const int mask = step - 1;
        for (int idx = tid; idx < 3 * half_m; idx += blockDim.x) {
            const int bank = idx / half_m;
            const int p    = idx - bank * half_m;
            const int lo   = ((p & ~mask) << 1) | (p & mask);
            const int hi   = lo | step;
            float *sbank = sm + bank * M_POW2;
            const float a = sbank[lo];
            const float b = sbank[hi];
            sbank[lo] = a + b;
            sbank[hi] = a - b;
        }
        __syncthreads();
    }

    /* Stage 3: Normalize by 1 / sqrt(M_POW2) and store */
    const float inv_sqrt_m = rsqrtf((float)M_POW2);
    for (int i = tid; i < N; i += blockDim.x) {
        dst[i] = sm[i] * inv_sqrt_m;
    }
}

/*
 * Unitary Complex Chrestenson Ch1 / Ch2 Kernel for 3-pair RoPE KV groups.
 * Layout: interleaved complex pairs [r0, i0, r1, i1, r2, i2] per group (6 floats/group).
 * n_groups = total number of 3-pair groups across [batch, heads, seq, dim/6].
 */
template <int SIGN>
__global__ void k_awzeal_chrestenson_rope_kv(
    const float * __restrict__ in,
    float * __restrict__ out,
    int n_groups
) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= n_groups) return;
    const float *s = in  + (size_t)g * 6;
    float       *d = out + (size_t)g * 6;
    float or0, oi0, or1, oi1, or2, oi2;
    awzeal_chrestenson3_complex<SIGN>(
        s[0], s[1], s[2], s[3], s[4], s[5],
        or0, oi0, or1, oi1, or2, oi2
    );
    d[0] = or0; d[1] = oi0;
    d[2] = or1; d[3] = oi1;
    d[4] = or2; d[5] = oi2;
}

#endif /* __CUDACC__ */
