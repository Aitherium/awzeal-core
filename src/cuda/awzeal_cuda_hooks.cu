/* awzeal_cuda_hooks.cu -- v0.4 High-Throughput CUDA Backend for bonsai.c
 *
 * v0.4 upgrades:
 *   1. Candidate-subset lm_head scoring (`matmul_subset` -> `awzeal_subset_matmul`):
 *      scores N candidate tokens (e.g. 6 decision answers) instead of 248,320 vocab rows!
 *   2. CUDA Graph capture & replay (`cudaStreamBeginCapture` / `cudaGraphLaunch`) for
 *      repeated T=1 decode matmul ops on discrete GPUs (RTX 5090 / RTX 4070) — zero WDDM
 *      deadlock, zero per-call kernel setup tax!
 *   3. Resident persistent ring on integrated unified-memory GPUs (DGX Spark GB10, 3x faster).
 *   4. Warp-per-row coalesced K-tiling + __ldg() 32-bit loads for PTQ1_0, PQ2_0, Q1_0.
 */
#include "awzeal_hip_compat.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

extern "C" {
#include "portable/bonsai.h"
}

#define TYPE_Q8_0     8u    /* ggml Q8_0 (unrotated, AitherBits mixed GGUFs): f16 d + 32 int8 = 34 B / 32 */
#define TYPE_Q4_K     12u   /* ggml Q4_K: 144 B / 256 elems (K % 256 == 0) */
#define TYPE_Q6_K     14u   /* ggml Q6_K: 210 B / 256 elems (K % 256 == 0) */
#define TYPE_Q1_0     41u
#define TYPE_Q2_0     42u
#define TYPE_PQ2_0    142u
#define TYPE_PTQ1_0   143u
#define TYPE_PTQ2_A32 145u  /* v3 Hadamard asymmetric 2-bit g=32: 40 B / 128 elems */

/* ── Device helpers ─────────────────────────────────────────────────────── */

__device__ __forceinline__ float d1_f16(uint32_t bits) {
    __half h = __ushort_as_half((uint16_t)(bits & 0xFFFFu));
    return __half2float(h);
}

__device__ __forceinline__ int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t acc) {
#if (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610) || defined(__HIP_DEVICE_COMPILE__)
    return __dp4a((int32_t)a, (int32_t)b, acc);
#else
    int32_t s = acc;
    #pragma unroll
    for (int i = 0; i < 4; i++) {
        int8_t va = (int8_t)((a >> (i * 8)) & 0xFFu);
        int8_t vb = (int8_t)((b >> (i * 8)) & 0xFFu);
        s += (int32_t)va * (int32_t)vb;
    }
    return s;
#endif
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
    return v;
}

__device__ __forceinline__ uint32_t trits4_dp4a(uint32_t ev, uint32_t od, uint32_t p3) {
    uint32_t e = ((ev * p3) & 0x00FF00FFu) * 3u;
    uint32_t o = ((od * p3) & 0x00FF00FFu) * 3u;
    uint32_t b0 = ((e >> 8) & 0xFFu) - 1u;
    uint32_t b1 = ((o >> 8) & 0xFFu) - 1u;
    uint32_t b2 = ((e >> 24) & 0xFFu) - 1u;
    uint32_t b3 = ((o >> 24) & 0xFFu) - 1u;
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8) | ((b2 & 0xFFu) << 16) | ((b3 & 0xFFu) << 24);
}

__device__ __forceinline__ uint32_t pq2_byte_dp4a(uint32_t b) {
    uint32_t w0 = ((b >> 0) & 3u) - 1u;
    uint32_t w1 = ((b >> 2) & 3u) - 1u;
    uint32_t w2 = ((b >> 4) & 3u) - 1u;
    uint32_t w3 = ((b >> 6) & 3u) - 1u;
    return (w0 & 0xFFu) | ((w1 & 0xFFu) << 8) | ((w2 & 0xFFu) << 16) | ((w3 & 0xFFu) << 24);
}

__device__ __forceinline__ uint32_t ptq2_a32_byte_dp4a(uint32_t b) {
    uint32_t w0 = (b >> 0) & 3u;
    uint32_t w1 = (b >> 2) & 3u;
    uint32_t w2 = (b >> 4) & 3u;
    uint32_t w3 = (b >> 6) & 3u;
    return w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
}

__device__ __forceinline__ uint32_t q1_nib_dp4a(uint32_t nib) {
    uint32_t w0 = (nib & 1u) ? 1u : 0xFFu;
    uint32_t w1 = (nib & 2u) ? 1u : 0xFFu;
    uint32_t w2 = (nib & 4u) ? 1u : 0xFFu;
    uint32_t w3 = (nib & 8u) ? 1u : 0xFFu;
    return w0 | (w1 << 8) | (w2 << 16) | (w3 << 24);
}

__device__ __forceinline__ uint32_t ld_u32_align2(const uint16_t *p) {
    uint32_t lo = (uint32_t)__ldg(p);
    uint32_t hi = (uint32_t)__ldg(p + 1);
    return lo | (hi << 16);
}

/* ── Row dot-product primitives ─────────────────────────────────────────── */

__device__ __forceinline__ float dot_pq2_row(
    const uint16_t *w_row, const uint32_t *ad_row, const uint4 *aq_row,
    uint32_t n_blk, uint32_t lane
) {
    float acc_f = 0.0f;
    for (uint32_t i = lane; i < n_blk; i += 32u) {
        const uint16_t *wb = w_row + (size_t)i * 17u;
        float d0 = d1_f16(__ldg(wb));
        const uint16_t *qs = wb + 1;
        float blk_sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; k++) {
            uint4 a0 = __ldg(aq_row + i * 8u + k * 2u + 0u);
            uint4 a1 = __ldg(aq_row + i * 8u + k * 2u + 1u);
            uint32_t q0 = ld_u32_align2(qs + k * 4u + 0u);
            uint32_t q1 = ld_u32_align2(qs + k * 4u + 2u);
            int32_t s = 0;
            s = dp4a_s8(pq2_byte_dp4a((q0 >>  0) & 0xFFu), a0.x, s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >>  8) & 0xFFu), a0.y, s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >> 16) & 0xFFu), a0.z, s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >> 24) & 0xFFu), a0.w, s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >>  0) & 0xFFu), a1.x, s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >>  8) & 0xFFu), a1.y, s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >> 16) & 0xFFu), a1.z, s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >> 24) & 0xFFu), a1.w, s);
            blk_sum += d1_f16(__ldg(ad_row + i * 4u + k)) * (float)s;
        }
        acc_f += d0 * blk_sum;
    }
    return warp_reduce_sum(acc_f);
}

__device__ __forceinline__ float dot_ptq1_row(
    const uint32_t *w_row, const uint32_t *ad_row, const uint4 *aq_row,
    uint32_t n_ptq1, uint32_t lane
) {
    float acc_f = 0.0f;
    for (uint32_t i = lane; i < n_ptq1; i += 32u) {
        const uint32_t *wb = w_row + (size_t)i * 7u;
        uint32_t w0 = __ldg(wb + 0u), w1 = __ldg(wb + 1u);
        uint32_t w2 = __ldg(wb + 2u), w3 = __ldg(wb + 3u);
        uint32_t w4 = __ldg(wb + 4u), w5 = __ldg(wb + 5u);
        uint32_t w6 = __ldg(wb + 6u);
        float d0 = d1_f16(w6 >> 16);

        uint32_t ev0 = w0 & 0x00FF00FFu, od0 = (w0 >> 8) & 0x00FF00FFu;
        uint32_t ev1 = w1 & 0x00FF00FFu, od1 = (w1 >> 8) & 0x00FF00FFu;
        uint32_t ev2 = w2 & 0x00FF00FFu, od2 = (w2 >> 8) & 0x00FF00FFu;
        uint32_t ev3 = w3 & 0x00FF00FFu, od3 = (w3 >> 8) & 0x00FF00FFu;
        uint32_t ev4 = w4 & 0x00FF00FFu, od4 = (w4 >> 8) & 0x00FF00FFu;
        uint32_t ev5 = w5 & 0x00FF00FFu, od5 = (w5 >> 8) & 0x00FF00FFu;

        uint32_t qa = i * 8u;
        uint4 a0 = __ldg(aq_row + qa + 0u), a1 = __ldg(aq_row + qa + 1u);
        int32_t s0 = 0;
        s0 = dp4a_s8(trits4_dp4a(ev0, od0, 1u),  a0.x, s0);
        s0 = dp4a_s8(trits4_dp4a(ev1, od1, 1u),  a0.y, s0);
        s0 = dp4a_s8(trits4_dp4a(ev2, od2, 1u),  a0.z, s0);
        s0 = dp4a_s8(trits4_dp4a(ev3, od3, 1u),  a0.w, s0);
        s0 = dp4a_s8(trits4_dp4a(ev0, od0, 3u),  a1.x, s0);
        s0 = dp4a_s8(trits4_dp4a(ev1, od1, 3u),  a1.y, s0);
        s0 = dp4a_s8(trits4_dp4a(ev2, od2, 3u),  a1.z, s0);
        s0 = dp4a_s8(trits4_dp4a(ev3, od3, 3u),  a1.w, s0);

        uint4 a2 = __ldg(aq_row + qa + 2u), a3 = __ldg(aq_row + qa + 3u);
        int32_t s1 = 0;
        s1 = dp4a_s8(trits4_dp4a(ev0, od0, 9u),  a2.x, s1);
        s1 = dp4a_s8(trits4_dp4a(ev1, od1, 9u),  a2.y, s1);
        s1 = dp4a_s8(trits4_dp4a(ev2, od2, 9u),  a2.z, s1);
        s1 = dp4a_s8(trits4_dp4a(ev3, od3, 9u),  a2.w, s1);
        s1 = dp4a_s8(trits4_dp4a(ev0, od0, 27u), a3.x, s1);
        s1 = dp4a_s8(trits4_dp4a(ev1, od1, 27u), a3.y, s1);
        s1 = dp4a_s8(trits4_dp4a(ev2, od2, 27u), a3.z, s1);
        s1 = dp4a_s8(trits4_dp4a(ev3, od3, 27u), a3.w, s1);

        uint4 a4 = __ldg(aq_row + qa + 4u), a5 = __ldg(aq_row + qa + 5u);
        int32_t s2 = 0;
        s2 = dp4a_s8(trits4_dp4a(ev0, od0, 81u), a4.x, s2);
        s2 = dp4a_s8(trits4_dp4a(ev1, od1, 81u), a4.y, s2);
        s2 = dp4a_s8(trits4_dp4a(ev2, od2, 81u), a4.z, s2);
        s2 = dp4a_s8(trits4_dp4a(ev3, od3, 81u), a4.w, s2);
        s2 = dp4a_s8(trits4_dp4a(ev4, od4, 1u),  a5.x, s2);
        s2 = dp4a_s8(trits4_dp4a(ev5, od5, 1u),  a5.y, s2);
        s2 = dp4a_s8(trits4_dp4a(ev4, od4, 3u),  a5.z, s2);
        s2 = dp4a_s8(trits4_dp4a(ev5, od5, 3u),  a5.w, s2);

        uint4 a6 = __ldg(aq_row + qa + 6u), a7 = __ldg(aq_row + qa + 7u);
        int32_t s3 = 0;
        s3 = dp4a_s8(trits4_dp4a(ev4, od4, 9u),  a6.x, s3);
        s3 = dp4a_s8(trits4_dp4a(ev5, od5, 9u),  a6.y, s3);
        s3 = dp4a_s8(trits4_dp4a(ev4, od4, 27u), a6.z, s3);
        s3 = dp4a_s8(trits4_dp4a(ev5, od5, 27u), a6.w, s3);
        s3 = dp4a_s8(trits4_dp4a(ev4, od4, 81u), a7.x, s3);
        s3 = dp4a_s8(trits4_dp4a(ev5, od5, 81u), a7.y, s3);

        uint32_t qh01 = ((w6 & 0xFFFFu) << 16) | (w6 & 0xFFFFu);
        uint32_t qev  = qh01 & 0x00FF00FFu;
        uint32_t qod  = (qh01 >> 8) & 0x00FF00FFu;
        uint32_t t01  = trits4_dp4a(qev, qod, 1u);
        uint32_t t11  = trits4_dp4a(qev, qod, 3u);
        uint32_t t21  = trits4_dp4a(qev, qod, 9u);
        uint32_t t31  = trits4_dp4a(qev, qod, 27u);
        uint32_t qh_lo = (t01 & 0xFFFFu) | ((t11 & 0xFFFFu) << 16);
        uint32_t qh_hi = (t21 & 0xFFFFu) | ((t31 & 0xFFFFu) << 16);
        s3 = dp4a_s8(qh_lo, a7.z, s3);
        s3 = dp4a_s8(qh_hi, a7.w, s3);

        float blk_sum = d1_f16(__ldg(ad_row + i * 4u + 0u)) * (float)s0
                      + d1_f16(__ldg(ad_row + i * 4u + 1u)) * (float)s1
                      + d1_f16(__ldg(ad_row + i * 4u + 2u)) * (float)s2
                      + d1_f16(__ldg(ad_row + i * 4u + 3u)) * (float)s3;
        acc_f += d0 * blk_sum;
    }
    return warp_reduce_sum(acc_f);
}

__device__ __forceinline__ float dot_q1_row(
    const uint16_t *w_row, const uint32_t *ad_row, const uint4 *aq_row,
    uint32_t n_blk, uint32_t lane
) {
    float acc_f = 0.0f;
    for (uint32_t i = lane; i < n_blk; i += 32u) {
        const uint16_t *wb = w_row + (size_t)i * 9u;
        float d0 = d1_f16(__ldg(wb));
        const uint16_t *qs = wb + 1;
        float blk_sum = 0.0f;
        #pragma unroll
        for (uint32_t k = 0u; k < 4u; k++) {
            uint4 a0 = __ldg(aq_row + i * 8u + k * 2u + 0u);
            uint4 a1 = __ldg(aq_row + i * 8u + k * 2u + 1u);
            uint32_t q = ld_u32_align2(qs + k * 2u);
            int32_t s = 0;
            s = dp4a_s8(q1_nib_dp4a((q >>  0) & 0xFu), a0.x, s);
            s = dp4a_s8(q1_nib_dp4a((q >>  4) & 0xFu), a0.y, s);
            s = dp4a_s8(q1_nib_dp4a((q >>  8) & 0xFu), a0.z, s);
            s = dp4a_s8(q1_nib_dp4a((q >> 12) & 0xFu), a0.w, s);
            s = dp4a_s8(q1_nib_dp4a((q >> 16) & 0xFu), a1.x, s);
            s = dp4a_s8(q1_nib_dp4a((q >> 20) & 0xFu), a1.y, s);
            s = dp4a_s8(q1_nib_dp4a((q >> 24) & 0xFu), a1.z, s);
            s = dp4a_s8(q1_nib_dp4a((q >> 28) & 0xFu), a1.w, s);
            blk_sum += d1_f16(__ldg(ad_row + i * 4u + k)) * (float)s;
        }
        acc_f += d0 * blk_sum;
    }
    return warp_reduce_sum(acc_f);
}

/* Q8_0: one lane per 32-weight sub-block (34 B, 2-byte aligned) so a warp streams 32 consecutive
 * sub-blocks = 1088 contiguous bytes; signed int8 x signed int8 dp4a, no code bias. */
__device__ __forceinline__ int32_t dot_q8_sub(const uint16_t *sb, uint4 a0, uint4 a1) {
    int32_t s = 0;
    s = dp4a_s8(ld_u32_align2(sb + 1u),  a0.x, s);
    s = dp4a_s8(ld_u32_align2(sb + 3u),  a0.y, s);
    s = dp4a_s8(ld_u32_align2(sb + 5u),  a0.z, s);
    s = dp4a_s8(ld_u32_align2(sb + 7u),  a0.w, s);
    s = dp4a_s8(ld_u32_align2(sb + 9u),  a1.x, s);
    s = dp4a_s8(ld_u32_align2(sb + 11u), a1.y, s);
    s = dp4a_s8(ld_u32_align2(sb + 13u), a1.z, s);
    s = dp4a_s8(ld_u32_align2(sb + 15u), a1.w, s);
    return s;
}

__device__ __forceinline__ float dot_q8_row(
    const uint16_t *w_row, const uint32_t *ad_row, const uint4 *aq_row,
    uint32_t n_q8, uint32_t lane
) {
    float acc_f = 0.0f;
    for (uint32_t s = lane; s < n_q8; s += 32u) {
        const uint16_t *sb = w_row + (size_t)s * 17u;
        int32_t v = dot_q8_sub(sb, __ldg(aq_row + s * 2u), __ldg(aq_row + s * 2u + 1u));
        acc_f += d1_f16(__ldg(sb)) * d1_f16(__ldg(ad_row + s)) * (float)v;
    }
    return warp_reduce_sum(acc_f);
}

/* PTQ2_A32: 40 B / 128 elems (10 uint32_t words: [f16 d | f16 dmin], sc_mn[4], qs[32]).
 * Uses dp4a for both dot(q, qa) and sum(qa) across 4 x 32-weight sub-blocks. */
__device__ __forceinline__ float dot_ptq2_a32_row(
    const uint32_t *w_row, const uint32_t *ad_row, const uint4 *aq_row,
    uint32_t n_blk, uint32_t lane
) {
    float acc_f = 0.0f;
    for (uint32_t i = lane; i < n_blk; i += 32u) {
        const uint32_t *wb = w_row + (size_t)i * 10u;
        uint32_t hdr   = __ldg(wb + 0u);
        uint32_t sc_mn = __ldg(wb + 1u);
        float d0  = d1_f16(hdr & 0xFFFFu) * (1.0f / 15.0f);
        float dm0 = d1_f16(hdr >> 16)     * (1.0f / 15.0f);
        #pragma unroll
        for (uint32_t s = 0u; s < 4u; s++) {
            uint32_t sm = (sc_mn >> (s * 8u)) & 0xFFu;
            float sub_d = d0  * (float)(sm & 0x0Fu);
            float sub_m = dm0 * (float)(sm >> 4);
            uint32_t q0 = __ldg(wb + 2u + s * 2u);
            uint32_t q1 = __ldg(wb + 3u + s * 2u);
            uint4 a0 = __ldg(aq_row + i * 8u + s * 2u + 0u);
            uint4 a1 = __ldg(aq_row + i * 8u + s * 2u + 1u);
            int32_t dot = 0, qsum = 0;
            dot  = dp4a_s8(ptq2_a32_byte_dp4a((q0 >>  0) & 0xFFu), a0.x, dot);
            dot  = dp4a_s8(ptq2_a32_byte_dp4a((q0 >>  8) & 0xFFu), a0.y, dot);
            dot  = dp4a_s8(ptq2_a32_byte_dp4a((q0 >> 16) & 0xFFu), a0.z, dot);
            dot  = dp4a_s8(ptq2_a32_byte_dp4a((q0 >> 24) & 0xFFu), a0.w, dot);
            dot  = dp4a_s8(ptq2_a32_byte_dp4a((q1 >>  0) & 0xFFu), a1.x, dot);
            dot  = dp4a_s8(ptq2_a32_byte_dp4a((q1 >>  8) & 0xFFu), a1.y, dot);
            dot  = dp4a_s8(ptq2_a32_byte_dp4a((q1 >> 16) & 0xFFu), a1.z, dot);
            dot  = dp4a_s8(ptq2_a32_byte_dp4a((q1 >> 24) & 0xFFu), a1.w, dot);
            qsum = dp4a_s8(0x01010101u, a0.x, qsum);
            qsum = dp4a_s8(0x01010101u, a0.y, qsum);
            qsum = dp4a_s8(0x01010101u, a0.z, qsum);
            qsum = dp4a_s8(0x01010101u, a0.w, qsum);
            qsum = dp4a_s8(0x01010101u, a1.x, qsum);
            qsum = dp4a_s8(0x01010101u, a1.y, qsum);
            qsum = dp4a_s8(0x01010101u, a1.z, qsum);
            qsum = dp4a_s8(0x01010101u, a1.w, qsum);
            acc_f += d1_f16(__ldg(ad_row + i * 4u + s)) * (sub_d * (float)dot - sub_m * (float)qsum);
        }
    }
    return warp_reduce_sum(acc_f);
}

/* Q4_K: 144 B / 256 elems (f16 d, f16 dmin, scales[12], qs[128]). Warp-coalesced 32-lane dot. */
__device__ __forceinline__ float dot_q4k_row(
    const uint8_t *w_row, const uint32_t *ad_row, const uint4 *aq_row,
    uint32_t n_blk256, uint32_t lane
) {
    const int8_t *aq_b = (const int8_t *)aq_row;
    float acc_f = 0.0f;
    for (uint32_t bi = 0u; bi < n_blk256; bi++) {
        const uint8_t *blk = w_row + (size_t)bi * 144u;
        const float d    = d1_f16((uint16_t)__ldg(blk + 0u) | ((uint16_t)__ldg(blk + 1u) << 8));
        const float dmin = d1_f16((uint16_t)__ldg(blk + 2u) | ((uint16_t)__ldg(blk + 3u) << 8));
        const uint8_t *sc = blk + 4u;
        const uint8_t *qs = blk + 16u;
        #pragma unroll
        for (uint32_t g = 0u; g < 4u; g++) {
            const uint32_t j0 = 2u * g;
            const uint32_t j1 = j0 + 1u;
            uint32_t ls0, lm0, ls1, lm1;
            if (g < 2u) {
                ls0 = __ldg(sc + j0) & 63u;
                lm0 = __ldg(sc + j0 + 4u) & 63u;
                ls1 = __ldg(sc + j1) & 63u;
                lm1 = __ldg(sc + j1 + 4u) & 63u;
            } else {
                const uint8_t s0 = __ldg(sc + j0 + 4u), s1 = __ldg(sc + j1 + 4u);
                ls0 = (s0 & 0x0Fu) | ((__ldg(sc + j0 - 4u) >> 6) << 4);
                lm0 = (s0 >> 4)    | ((__ldg(sc + j0)      >> 6) << 4);
                ls1 = (s1 & 0x0Fu) | ((__ldg(sc + j1 - 4u) >> 6) << 4);
                lm1 = (s1 >> 4)    | ((__ldg(sc + j1)      >> 6) << 4);
            }
            const uint8_t qv = __ldg(qs + g * 32u + lane);
            const float w0 = d * (float)ls0 * (float)(qv & 0x0Fu) - dmin * (float)lm0;
            const float w1 = d * (float)ls1 * (float)(qv >> 4)    - dmin * (float)lm1;
            const uint32_t q8b0 = bi * 8u + j0;
            const uint32_t q8b1 = bi * 8u + j1;
            const float x0 = d1_f16(__ldg(ad_row + q8b0)) * (float)__ldg(aq_b + q8b0 * 32u + lane);
            const float x1 = d1_f16(__ldg(ad_row + q8b1)) * (float)__ldg(aq_b + q8b1 * 32u + lane);
            acc_f = fmaf(w0, x0, acc_f);
            acc_f = fmaf(w1, x1, acc_f);
        }
    }
    return warp_reduce_sum(acc_f);
}

/* Q6_K: 210 B / 256 elems (ql[128], qh[64], scales[16], f16 d). Warp-coalesced 32-lane dot. */
__device__ __forceinline__ float dot_q6k_row(
    const uint8_t *w_row, const uint32_t *ad_row, const uint4 *aq_row,
    uint32_t n_blk256, uint32_t lane
) {
    const int8_t *aq_b = (const int8_t *)aq_row;
    const uint32_t is = lane >> 4;
    float acc_f = 0.0f;
    for (uint32_t bi = 0u; bi < n_blk256; bi++) {
        const uint8_t *blk = w_row + (size_t)bi * 210u;
        uint16_t dh = (uint16_t)__ldg(blk + 208u) | ((uint16_t)__ldg(blk + 209u) << 8);
        float d = d1_f16(dh);
        #pragma unroll
        for (uint32_t half = 0u; half < 2u; half++) {
            const uint8_t *ql = blk + half * 64u;
            const uint8_t *qh = blk + 128u + half * 32u;
            const int8_t  *sc = (const int8_t *)(blk + 192u + half * 8u);
            uint8_t ql0 = __ldg(ql + lane);
            uint8_t ql1 = __ldg(ql + lane + 32u);
            uint8_t qhv = __ldg(qh + lane);
            float w1 = d * (float)((int)__ldg(sc + is + 0u) * ((int)((ql0 & 0x0Fu) | (((qhv >> 0) & 3u) << 4)) - 32));
            float w2 = d * (float)((int)__ldg(sc + is + 2u) * ((int)((ql1 & 0x0Fu) | (((qhv >> 2) & 3u) << 4)) - 32));
            float w3 = d * (float)((int)__ldg(sc + is + 4u) * ((int)((ql0 >> 4)    | (((qhv >> 4) & 3u) << 4)) - 32));
            float w4 = d * (float)((int)__ldg(sc + is + 6u) * ((int)((ql1 >> 4)    | (((qhv >> 6) & 3u) << 4)) - 32));
            uint32_t q8b = bi * 8u + half * 4u;
            float x1 = d1_f16(__ldg(ad_row + q8b + 0u)) * (float)__ldg(aq_b + (q8b + 0u) * 32u + lane);
            float x2 = d1_f16(__ldg(ad_row + q8b + 1u)) * (float)__ldg(aq_b + (q8b + 1u) * 32u + lane);
            float x3 = d1_f16(__ldg(ad_row + q8b + 2u)) * (float)__ldg(aq_b + (q8b + 2u) * 32u + lane);
            float x4 = d1_f16(__ldg(ad_row + q8b + 3u)) * (float)__ldg(aq_b + (q8b + 3u) * 32u + lane);
            acc_f = fmaf(w1, x1, acc_f);
            acc_f = fmaf(w2, x2, acc_f);
            acc_f = fmaf(w3, x3, acc_f);
            acc_f = fmaf(w4, x4, acc_f);
        }
    }
    return warp_reduce_sum(acc_f);
}

/* ── Standalone stream matmul kernels (used with CUDA Graph replay on 5090/4070) */

extern "C" __global__ void awzeal_stream_matmul(
    const void     * __restrict__ w_ptr,
    uint32_t        w_type,
    const uint32_t * __restrict__ act_d,
    const uint32_t * __restrict__ act_qs,
    float          * __restrict__ out,
    uint32_t T, uint32_t r0, uint32_t r1, uint32_t K, uint32_t ostride
) {
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t local_col = blockIdx.x * 4u + warp_id;
    const uint32_t tok       = blockIdx.y;
    const uint32_t n_cols    = r1 - r0;
    if (local_col >= n_cols || tok >= T) return;

    const uint32_t col   = r0 + local_col;
    const uint32_t n_blk = K >> 7;
    const uint32_t n_q8  = K >> 5;
    const uint32_t *ad_row = act_d + (size_t)tok * n_q8;
    const uint4    *aq_row = (const uint4 *)(act_qs + (size_t)tok * n_q8 * 8u);

    float res = 0.0f;
    if (w_type == TYPE_PQ2_0 || w_type == TYPE_Q2_0) {
        res = dot_pq2_row((const uint16_t *)w_ptr + ((size_t)col * n_blk) * 17u, ad_row, aq_row, n_blk, lane);
    } else if (w_type == TYPE_PTQ1_0) {
        res = dot_ptq1_row((const uint32_t *)w_ptr + ((size_t)col * n_blk) * 7u, ad_row, aq_row, n_blk, lane);
    } else if (w_type == TYPE_PTQ2_A32) {
        res = dot_ptq2_a32_row((const uint32_t *)w_ptr + ((size_t)col * n_blk) * 10u, ad_row, aq_row, n_blk, lane);
    } else if (w_type == TYPE_Q4_K) {
        res = dot_q4k_row((const uint8_t *)w_ptr + ((size_t)col * (K >> 8)) * 144u, ad_row, aq_row, K >> 8, lane);
    } else if (w_type == TYPE_Q6_K) {
        res = dot_q6k_row((const uint8_t *)w_ptr + ((size_t)col * (K >> 8)) * 210u, ad_row, aq_row, K >> 8, lane);
    } else if (w_type == TYPE_Q8_0) {
        res = dot_q8_row((const uint16_t *)w_ptr + ((size_t)col * n_q8) * 17u, ad_row, aq_row, n_q8, lane);
    } else {
        res = dot_q1_row((const uint16_t *)w_ptr + ((size_t)col * n_blk) * 9u, ad_row, aq_row, n_blk, lane);
    }
    if (lane == 0u) out[(size_t)tok * ostride + local_col] = res;
}

/* Weight-reusing batched GEMM: loads & unpacks each weight block ONCE for all TB tokens.
 *
 * Codegen-robust form (v1.0.1 B>=2 fix). The previous single kernel switched on w_type at run time and
 * looped `for (i = lane; i < n; i += 32)`, so lanes left the loop at different trip counts. nvcc 12.9
 * (sm_120) and nvcc 13.5 (sm_121, and compute_90 PTX JIT) miscompiled it at -O1 and above: whenever
 * n % 32 != 0 and some lane ran >= 2 trips, every TB row got a wrong sum. That gave garbage decode at
 * B>=2 and corrupted 2..15-token prefill chunks. Which weight type broke depended on the compiler version
 * and on which other type branches were compiled into the same kernel. Now:
 *   1. one kernel instantiation per weight type (WT is a template parameter, so there is no cross-type
 *      code in a kernel and no run-time type switch);
 *   2. a warp-CONVERGENT loop: every lane runs the same trip count, out-of-range lanes clamp their block
 *      index to a valid block and contribute exactly 0.0f (d0 = 0), and no lane exits early.
 * Per-lane accumulation order is unchanged, so TB rows stay bit-identical to awzeal_stream_matmul (T=1).
 * Launch only through awzeal_launch_matmul_tb<TB>(). */
template<int TB, uint32_t WT>
__global__ void __launch_bounds__(128) awzeal_stream_matmul_tb_k(
    const void     * __restrict__ w_ptr,
    const uint32_t * __restrict__ act_d,
    const uint32_t * __restrict__ act_qs,
    float          * __restrict__ out,
    uint32_t r0, uint32_t r1, uint32_t K, uint32_t ostride
) {
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t warp_id   = threadIdx.x >> 5;
    const uint32_t local_col = blockIdx.x * 4u + warp_id;
    const uint32_t n_cols    = r1 - r0;
    if (local_col >= n_cols) return;   /* warp-uniform: the whole warp shares local_col */

    const uint32_t col   = r0 + local_col;
    const uint32_t n_blk = K >> 7;
    const uint32_t n_q8  = K >> 5;
    const uint32_t t_off = blockIdx.y * (uint32_t)TB;
    const uint32_t *ad_base = act_d + (size_t)t_off * n_q8;
    const uint4    *aq_base = (const uint4 *)(act_qs + (size_t)t_off * n_q8 * 8u);
    float          *o_base  = out + (size_t)t_off * ostride;
    const size_t aq_stride = (size_t)n_q8 * 2u; /* in uint4s */

    if (WT == TYPE_Q1_0) {
        const uint16_t *w_row = (const uint16_t *)w_ptr + ((size_t)col * n_blk) * 9u;
        #pragma unroll
        for (int t = 0; t < TB; t++) {
            float r = dot_q1_row(w_row, ad_base + (size_t)t * n_q8, aq_base + (size_t)t * aq_stride, n_blk, lane);
            if (lane == 0u) o_base[(size_t)t * ostride + local_col] = r;
        }
        return;
    }
    if (WT == TYPE_Q4_K) {
        const uint8_t *w_row = (const uint8_t *)w_ptr + ((size_t)col * (K >> 8)) * 144u;
        #pragma unroll
        for (int t = 0; t < TB; t++) {
            float r = dot_q4k_row(w_row, ad_base + (size_t)t * n_q8, aq_base + (size_t)t * aq_stride, K >> 8, lane);
            if (lane == 0u) o_base[(size_t)t * ostride + local_col] = r;
        }
        return;
    }
    if (WT == TYPE_Q6_K) {
        const uint8_t *w_row = (const uint8_t *)w_ptr + ((size_t)col * (K >> 8)) * 210u;
        #pragma unroll
        for (int t = 0; t < TB; t++) {
            float r = dot_q6k_row(w_row, ad_base + (size_t)t * n_q8, aq_base + (size_t)t * aq_stride, K >> 8, lane);
            if (lane == 0u) o_base[(size_t)t * ostride + local_col] = r;
        }
        return;
    }

    float acc[TB];
    #pragma unroll
    for (int t = 0; t < TB; t++) acc[t] = 0.0f;

    const uint32_t n_units = (WT == TYPE_Q8_0) ? n_q8 : n_blk;
    const uint32_t n_iter  = (n_units + 31u) >> 5;
    for (uint32_t it = 0u; it < n_iter; it++) {
        const uint32_t u_raw = (it << 5) + lane;
        const bool     ok    = (u_raw < n_units);
        const uint32_t i     = ok ? u_raw : (n_units - 1u);   /* clamped: always a valid block */

        if (WT == TYPE_PQ2_0) {
            const uint16_t *wb = (const uint16_t *)w_ptr + ((size_t)col * n_blk + i) * 17u;
            const float d0 = ok ? d1_f16(__ldg(wb)) : 0.0f;
            const uint16_t *qs = wb + 1;
            float bsum[TB];
            #pragma unroll
            for (int t = 0; t < TB; t++) bsum[t] = 0.0f;
            #pragma unroll
            for (uint32_t k = 0u; k < 4u; k++) {
                uint32_t q0 = ld_u32_align2(qs + k * 4u + 0u);
                uint32_t q1 = ld_u32_align2(qs + k * 4u + 2u);
                uint32_t p0 = pq2_byte_dp4a((q0 >>  0) & 0xFFu);
                uint32_t p1 = pq2_byte_dp4a((q0 >>  8) & 0xFFu);
                uint32_t p2 = pq2_byte_dp4a((q0 >> 16) & 0xFFu);
                uint32_t p3 = pq2_byte_dp4a((q0 >> 24) & 0xFFu);
                uint32_t p4 = pq2_byte_dp4a((q1 >>  0) & 0xFFu);
                uint32_t p5 = pq2_byte_dp4a((q1 >>  8) & 0xFFu);
                uint32_t p6 = pq2_byte_dp4a((q1 >> 16) & 0xFFu);
                uint32_t p7 = pq2_byte_dp4a((q1 >> 24) & 0xFFu);
                #pragma unroll
                for (int t = 0; t < TB; t++) {
                    const uint4 *aqr = aq_base + (size_t)t * aq_stride;
                    uint4 a0 = __ldg(aqr + i * 8u + k * 2u + 0u);
                    uint4 a1 = __ldg(aqr + i * 8u + k * 2u + 1u);
                    int32_t s = 0;
                    s = dp4a_s8(p0, a0.x, s); s = dp4a_s8(p1, a0.y, s);
                    s = dp4a_s8(p2, a0.z, s); s = dp4a_s8(p3, a0.w, s);
                    s = dp4a_s8(p4, a1.x, s); s = dp4a_s8(p5, a1.y, s);
                    s = dp4a_s8(p6, a1.z, s); s = dp4a_s8(p7, a1.w, s);
                    bsum[t] += d1_f16(__ldg(ad_base + (size_t)t * n_q8 + i * 4u + k)) * (float)s;
                }
            }
            #pragma unroll
            for (int t = 0; t < TB; t++) acc[t] += d0 * bsum[t];
        } else if (WT == TYPE_PTQ1_0) {
            const uint32_t *wb = (const uint32_t *)w_ptr + ((size_t)col * n_blk + i) * 7u;
            uint32_t w0 = __ldg(wb + 0u), w1 = __ldg(wb + 1u);
            uint32_t w2 = __ldg(wb + 2u), w3 = __ldg(wb + 3u);
            uint32_t w4 = __ldg(wb + 4u), w5 = __ldg(wb + 5u);
            uint32_t w6 = __ldg(wb + 6u);
            const float d0 = ok ? d1_f16(w6 >> 16) : 0.0f;

            uint32_t ev0 = w0 & 0x00FF00FFu, od0 = (w0 >> 8) & 0x00FF00FFu;
            uint32_t ev1 = w1 & 0x00FF00FFu, od1 = (w1 >> 8) & 0x00FF00FFu;
            uint32_t ev2 = w2 & 0x00FF00FFu, od2 = (w2 >> 8) & 0x00FF00FFu;
            uint32_t ev3 = w3 & 0x00FF00FFu, od3 = (w3 >> 8) & 0x00FF00FFu;
            uint32_t ev4 = w4 & 0x00FF00FFu, od4 = (w4 >> 8) & 0x00FF00FFu;
            uint32_t ev5 = w5 & 0x00FF00FFu, od5 = (w5 >> 8) & 0x00FF00FFu;

            uint32_t p00 = trits4_dp4a(ev0, od0, 1u),  p01 = trits4_dp4a(ev1, od1, 1u);
            uint32_t p02 = trits4_dp4a(ev2, od2, 1u),  p03 = trits4_dp4a(ev3, od3, 1u);
            uint32_t p04 = trits4_dp4a(ev0, od0, 3u),  p05 = trits4_dp4a(ev1, od1, 3u);
            uint32_t p06 = trits4_dp4a(ev2, od2, 3u),  p07 = trits4_dp4a(ev3, od3, 3u);
            uint32_t p10 = trits4_dp4a(ev0, od0, 9u),  p11 = trits4_dp4a(ev1, od1, 9u);
            uint32_t p12 = trits4_dp4a(ev2, od2, 9u),  p13 = trits4_dp4a(ev3, od3, 9u);
            uint32_t p14 = trits4_dp4a(ev0, od0, 27u), p15 = trits4_dp4a(ev1, od1, 27u);
            uint32_t p16 = trits4_dp4a(ev2, od2, 27u), p17 = trits4_dp4a(ev3, od3, 27u);
            uint32_t p20 = trits4_dp4a(ev0, od0, 81u), p21 = trits4_dp4a(ev1, od1, 81u);
            uint32_t p22 = trits4_dp4a(ev2, od2, 81u), p23 = trits4_dp4a(ev3, od3, 81u);
            uint32_t p24 = trits4_dp4a(ev4, od4, 1u),  p25 = trits4_dp4a(ev5, od5, 1u);
            uint32_t p26 = trits4_dp4a(ev4, od4, 3u),  p27 = trits4_dp4a(ev5, od5, 3u);
            uint32_t p30 = trits4_dp4a(ev4, od4, 9u),  p31 = trits4_dp4a(ev5, od5, 9u);
            uint32_t p32 = trits4_dp4a(ev4, od4, 27u), p33 = trits4_dp4a(ev5, od5, 27u);
            uint32_t p34 = trits4_dp4a(ev4, od4, 81u), p35 = trits4_dp4a(ev5, od5, 81u);

            uint32_t qh01 = ((w6 & 0xFFFFu) << 16) | (w6 & 0xFFFFu);
            uint32_t qev  = qh01 & 0x00FF00FFu, qod = (qh01 >> 8) & 0x00FF00FFu;
            uint32_t qh_lo = (trits4_dp4a(qev, qod, 1u) & 0xFFFFu) | ((trits4_dp4a(qev, qod, 3u)  & 0xFFFFu) << 16);
            uint32_t qh_hi = (trits4_dp4a(qev, qod, 9u) & 0xFFFFu) | ((trits4_dp4a(qev, qod, 27u) & 0xFFFFu) << 16);

            const uint32_t qa = i * 8u;
            #pragma unroll
            for (int t = 0; t < TB; t++) {
                const uint4 *aqr = aq_base + (size_t)t * aq_stride;
                const uint32_t *adr = ad_base + (size_t)t * n_q8 + i * 4u;
                uint4 a0 = __ldg(aqr + qa + 0u), a1 = __ldg(aqr + qa + 1u);
                int32_t s0 = 0;
                s0 = dp4a_s8(p00, a0.x, s0); s0 = dp4a_s8(p01, a0.y, s0);
                s0 = dp4a_s8(p02, a0.z, s0); s0 = dp4a_s8(p03, a0.w, s0);
                s0 = dp4a_s8(p04, a1.x, s0); s0 = dp4a_s8(p05, a1.y, s0);
                s0 = dp4a_s8(p06, a1.z, s0); s0 = dp4a_s8(p07, a1.w, s0);

                uint4 a2 = __ldg(aqr + qa + 2u), a3 = __ldg(aqr + qa + 3u);
                int32_t s1 = 0;
                s1 = dp4a_s8(p10, a2.x, s1); s1 = dp4a_s8(p11, a2.y, s1);
                s1 = dp4a_s8(p12, a2.z, s1); s1 = dp4a_s8(p13, a2.w, s1);
                s1 = dp4a_s8(p14, a3.x, s1); s1 = dp4a_s8(p15, a3.y, s1);
                s1 = dp4a_s8(p16, a3.z, s1); s1 = dp4a_s8(p17, a3.w, s1);

                uint4 a4 = __ldg(aqr + qa + 4u), a5 = __ldg(aqr + qa + 5u);
                int32_t s2 = 0;
                s2 = dp4a_s8(p20, a4.x, s2); s2 = dp4a_s8(p21, a4.y, s2);
                s2 = dp4a_s8(p22, a4.z, s2); s2 = dp4a_s8(p23, a4.w, s2);
                s2 = dp4a_s8(p24, a5.x, s2); s2 = dp4a_s8(p25, a5.y, s2);
                s2 = dp4a_s8(p26, a5.z, s2); s2 = dp4a_s8(p27, a5.w, s2);

                uint4 a6 = __ldg(aqr + qa + 6u), a7 = __ldg(aqr + qa + 7u);
                int32_t s3 = 0;
                s3 = dp4a_s8(p30, a6.x, s3); s3 = dp4a_s8(p31, a6.y, s3);
                s3 = dp4a_s8(p32, a6.z, s3); s3 = dp4a_s8(p33, a6.w, s3);
                s3 = dp4a_s8(p34, a7.x, s3); s3 = dp4a_s8(p35, a7.y, s3);
                s3 = dp4a_s8(qh_lo, a7.z, s3); s3 = dp4a_s8(qh_hi, a7.w, s3);

                float bsum = d1_f16(__ldg(adr + 0u)) * (float)s0
                           + d1_f16(__ldg(adr + 1u)) * (float)s1
                           + d1_f16(__ldg(adr + 2u)) * (float)s2
                           + d1_f16(__ldg(adr + 3u)) * (float)s3;
                acc[t] += d0 * bsum;
            }
        } else if (WT == TYPE_PTQ2_A32) {
            const uint32_t *wb = (const uint32_t *)w_ptr + ((size_t)col * n_blk + i) * 10u;
            uint32_t hdr   = __ldg(wb + 0u);
            uint32_t sc_mn = __ldg(wb + 1u);
            const float d0  = ok ? (d1_f16(hdr & 0xFFFFu) * (1.0f / 15.0f)) : 0.0f;
            const float dm0 = ok ? (d1_f16(hdr >> 16)     * (1.0f / 15.0f)) : 0.0f;
            #pragma unroll
            for (uint32_t s = 0u; s < 4u; s++) {
                uint32_t sm = (sc_mn >> (s * 8u)) & 0xFFu;
                float sub_d = d0  * (float)(sm & 0x0Fu);
                float sub_m = dm0 * (float)(sm >> 4);
                uint32_t q0 = __ldg(wb + 2u + s * 2u);
                uint32_t q1 = __ldg(wb + 3u + s * 2u);
                uint32_t p0 = ptq2_a32_byte_dp4a((q0 >>  0) & 0xFFu);
                uint32_t p1 = ptq2_a32_byte_dp4a((q0 >>  8) & 0xFFu);
                uint32_t p2 = ptq2_a32_byte_dp4a((q0 >> 16) & 0xFFu);
                uint32_t p3 = ptq2_a32_byte_dp4a((q0 >> 24) & 0xFFu);
                uint32_t p4 = ptq2_a32_byte_dp4a((q1 >>  0) & 0xFFu);
                uint32_t p5 = ptq2_a32_byte_dp4a((q1 >>  8) & 0xFFu);
                uint32_t p6 = ptq2_a32_byte_dp4a((q1 >> 16) & 0xFFu);
                uint32_t p7 = ptq2_a32_byte_dp4a((q1 >> 24) & 0xFFu);
                #pragma unroll
                for (int t = 0; t < TB; t++) {
                    const uint4 *aqr = aq_base + (size_t)t * aq_stride;
                    uint4 a0 = __ldg(aqr + i * 8u + s * 2u + 0u);
                    uint4 a1 = __ldg(aqr + i * 8u + s * 2u + 1u);
                    int32_t dot = 0, qsum = 0;
                    dot  = dp4a_s8(p0, a0.x, dot); dot  = dp4a_s8(p1, a0.y, dot);
                    dot  = dp4a_s8(p2, a0.z, dot); dot  = dp4a_s8(p3, a0.w, dot);
                    dot  = dp4a_s8(p4, a1.x, dot); dot  = dp4a_s8(p5, a1.y, dot);
                    dot  = dp4a_s8(p6, a1.z, dot); dot  = dp4a_s8(p7, a1.w, dot);
                    qsum = dp4a_s8(0x01010101u, a0.x, qsum); qsum = dp4a_s8(0x01010101u, a0.y, qsum);
                    qsum = dp4a_s8(0x01010101u, a0.z, qsum); qsum = dp4a_s8(0x01010101u, a0.w, qsum);
                    qsum = dp4a_s8(0x01010101u, a1.x, qsum); qsum = dp4a_s8(0x01010101u, a1.y, qsum);
                    qsum = dp4a_s8(0x01010101u, a1.z, qsum); qsum = dp4a_s8(0x01010101u, a1.w, qsum);
                    acc[t] += d1_f16(__ldg(ad_base + (size_t)t * n_q8 + i * 4u + s))
                            * (sub_d * (float)dot - sub_m * (float)qsum);
                }
            }
        } else { /* TYPE_Q8_0: each 34-byte sub-block is loaded once and dotted against all TB tokens */
            const uint16_t *sb = (const uint16_t *)w_ptr + ((size_t)col * n_q8 + i) * 17u;
            const float d0 = ok ? d1_f16(__ldg(sb)) : 0.0f;
            uint32_t q[8];
            #pragma unroll
            for (int j = 0; j < 8; j++) q[j] = ld_u32_align2(sb + 1u + 2u * (uint32_t)j);
            #pragma unroll
            for (int t = 0; t < TB; t++) {
                const uint4 *aqr = aq_base + (size_t)t * aq_stride;
                uint4 a0 = __ldg(aqr + i * 2u), a1 = __ldg(aqr + i * 2u + 1u);
                int32_t v = 0;
                v = dp4a_s8(q[0], a0.x, v); v = dp4a_s8(q[1], a0.y, v);
                v = dp4a_s8(q[2], a0.z, v); v = dp4a_s8(q[3], a0.w, v);
                v = dp4a_s8(q[4], a1.x, v); v = dp4a_s8(q[5], a1.y, v);
                v = dp4a_s8(q[6], a1.z, v); v = dp4a_s8(q[7], a1.w, v);
                acc[t] += d0 * d1_f16(__ldg(ad_base + (size_t)t * n_q8 + i)) * (float)v;
            }
        }
    }

    #pragma unroll
    for (int t = 0; t < TB; t++) {
        float r = warp_reduce_sum(acc[t]);
        if (lane == 0u) o_base[(size_t)t * ostride + local_col] = r;
    }
}

/* Host dispatcher: picks the per-weight-type TB kernel (grid.y = number of TB-token groups). */
template<int TB>
static inline void awzeal_launch_matmul_tb(
    dim3 grid, cudaStream_t stream,
    const void *w_ptr, uint32_t w_type, const uint32_t *act_d, const uint32_t *act_qs,
    float *out, uint32_t r0, uint32_t r1, uint32_t K, uint32_t ostride
) {
    if (w_type == TYPE_PQ2_0 || w_type == TYPE_Q2_0) {
        awzeal_stream_matmul_tb_k<TB, TYPE_PQ2_0><<<grid, 128, 0, stream>>>(w_ptr, act_d, act_qs, out, r0, r1, K, ostride);
    } else if (w_type == TYPE_PTQ1_0) {
        awzeal_stream_matmul_tb_k<TB, TYPE_PTQ1_0><<<grid, 128, 0, stream>>>(w_ptr, act_d, act_qs, out, r0, r1, K, ostride);
    } else if (w_type == TYPE_PTQ2_A32) {
        awzeal_stream_matmul_tb_k<TB, TYPE_PTQ2_A32><<<grid, 128, 0, stream>>>(w_ptr, act_d, act_qs, out, r0, r1, K, ostride);
    } else if (w_type == TYPE_Q4_K) {
        awzeal_stream_matmul_tb_k<TB, TYPE_Q4_K><<<grid, 128, 0, stream>>>(w_ptr, act_d, act_qs, out, r0, r1, K, ostride);
    } else if (w_type == TYPE_Q6_K) {
        awzeal_stream_matmul_tb_k<TB, TYPE_Q6_K><<<grid, 128, 0, stream>>>(w_ptr, act_d, act_qs, out, r0, r1, K, ostride);
    } else if (w_type == TYPE_Q8_0) {
        awzeal_stream_matmul_tb_k<TB, TYPE_Q8_0><<<grid, 128, 0, stream>>>(w_ptr, act_d, act_qs, out, r0, r1, K, ostride);
    } else {
        awzeal_stream_matmul_tb_k<TB, TYPE_Q1_0><<<grid, 128, 0, stream>>>(w_ptr, act_d, act_qs, out, r0, r1, K, ostride);
    }
}

/* ── Candidate-Subset lm_head kernel (score N answers, NOT 248,320!) ────── */

extern "C" __global__ void awzeal_subset_matmul(
    const void     * __restrict__ w_ptr,
    uint32_t        w_type,
    const int32_t  * __restrict__ cand_ids,
    uint32_t        n_cand,
    const uint32_t * __restrict__ act_d,
    const uint32_t * __restrict__ act_qs,
    float          * __restrict__ out_scores,
    uint32_t K
) {
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t c_idx   = blockIdx.x * 4u + warp_id;
    if (c_idx >= n_cand) return;

    const uint32_t col   = (uint32_t)cand_ids[c_idx];
    const uint32_t n_blk = K >> 7;
    const uint4 *aq_row  = (const uint4 *)act_qs;

    float res = 0.0f;
    if (w_type == TYPE_PQ2_0 || w_type == TYPE_Q2_0) {
        res = dot_pq2_row((const uint16_t *)w_ptr + ((size_t)col * n_blk) * 17u, act_d, aq_row, n_blk, lane);
    } else if (w_type == TYPE_PTQ1_0) {
        res = dot_ptq1_row((const uint32_t *)w_ptr + ((size_t)col * n_blk) * 7u, act_d, aq_row, n_blk, lane);
    } else if (w_type == TYPE_PTQ2_A32) {
        res = dot_ptq2_a32_row((const uint32_t *)w_ptr + ((size_t)col * n_blk) * 10u, act_d, aq_row, n_blk, lane);
    } else if (w_type == TYPE_Q4_K) {
        res = dot_q4k_row((const uint8_t *)w_ptr + ((size_t)col * (K >> 8)) * 144u, act_d, aq_row, K >> 8, lane);
    } else if (w_type == TYPE_Q6_K) {
        res = dot_q6k_row((const uint8_t *)w_ptr + ((size_t)col * (K >> 8)) * 210u, act_d, aq_row, K >> 8, lane);
    } else if (w_type == TYPE_Q8_0) {
        res = dot_q8_row((const uint16_t *)w_ptr + ((size_t)col * (K >> 5)) * 17u, act_d, aq_row, K >> 5, lane);
    } else {
        res = dot_q1_row((const uint16_t *)w_ptr + ((size_t)col * n_blk) * 9u, act_d, aq_row, n_blk, lane);
    }
    if (lane == 0u) out_scores[c_idx] = res;
}

/* ── Persistent GPU Ring (used on integrated unified-memory GPUs like Spark) */

typedef struct __align__(64) {
    volatile uint32_t seq;
    volatile uint32_t done_seq;
    volatile uint32_t stop;
    uint32_t          w_type;
    const void       *d_weights;
    const uint32_t   *d_act_d;
    const uint32_t   *d_act_qs;
    float            *d_out;
    uint32_t          T;
    uint32_t          r0;
    uint32_t          r1;
    uint32_t          K;
    uint32_t          ostride;
} MegaRing;

extern "C" __global__ void awzeal_megakernel_ring(MegaRing *ring, uint32_t *d_done_cnt) {
    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t warp_id = threadIdx.x >> 5;
    const uint32_t n_warps = gridDim.x * 4u;
    const uint32_t gwarp   = blockIdx.x * 4u + warp_id;

    uint32_t cur_seq = ring->seq;
    __shared__ uint32_t s_seq;

    while (true) {
        if (threadIdx.x == 0u) {
            uint32_t s;
            while ((s = ring->seq) == cur_seq) {
                if (ring->stop) { s = 0xFFFFFFFFu; break; }
                __nanosleep(64);
            }
            s_seq = s;
        }
        __syncthreads();
        uint32_t seq = s_seq;
        if (seq == 0xFFFFFFFFu) return;
        cur_seq = seq;

        const uint32_t w_type  = ring->w_type;
        const void    *w_ptr   = ring->d_weights;
        const uint32_t *act_d  = ring->d_act_d;
        const uint32_t *act_qs = ring->d_act_qs;
        float         *out     = ring->d_out;
        const uint32_t T       = ring->T;
        const uint32_t r0      = ring->r0;
        const uint32_t r1      = ring->r1;
        const uint32_t K       = ring->K;
        const uint32_t ostride = ring->ostride;

        const uint32_t n_cols  = r1 - r0;
        const uint32_t n_blk   = K >> 7;
        const uint32_t n_q8    = K >> 5;
        const uint32_t total   = T * n_cols;

        for (uint32_t idx = gwarp; idx < total; idx += n_warps) {
            uint32_t tok = (T == 1u) ? 0u : (idx / n_cols);
            uint32_t local_col = (T == 1u) ? idx : (idx - tok * n_cols);
            uint32_t col = r0 + local_col;
            const uint32_t *ad_row = act_d + (size_t)tok * n_q8;
            const uint4    *aq_row = (const uint4 *)(act_qs + (size_t)tok * n_q8 * 8u);
            float res = 0.0f;
            if (w_type == TYPE_PQ2_0 || w_type == TYPE_Q2_0) {
                res = dot_pq2_row((const uint16_t *)w_ptr + ((size_t)col * n_blk) * 17u, ad_row, aq_row, n_blk, lane);
            } else if (w_type == TYPE_PTQ1_0) {
                res = dot_ptq1_row((const uint32_t *)w_ptr + ((size_t)col * n_blk) * 7u, ad_row, aq_row, n_blk, lane);
            } else if (w_type == TYPE_PTQ2_A32) {
                res = dot_ptq2_a32_row((const uint32_t *)w_ptr + ((size_t)col * n_blk) * 10u, ad_row, aq_row, n_blk, lane);
            } else if (w_type == TYPE_Q4_K) {
                res = dot_q4k_row((const uint8_t *)w_ptr + ((size_t)col * (K >> 8)) * 144u, ad_row, aq_row, K >> 8, lane);
            } else if (w_type == TYPE_Q6_K) {
                res = dot_q6k_row((const uint8_t *)w_ptr + ((size_t)col * (K >> 8)) * 210u, ad_row, aq_row, K >> 8, lane);
            } else if (w_type == TYPE_Q8_0) {
                res = dot_q8_row((const uint16_t *)w_ptr + ((size_t)col * n_q8) * 17u, ad_row, aq_row, n_q8, lane);
            } else {
                res = dot_q1_row((const uint16_t *)w_ptr + ((size_t)col * n_blk) * 9u, ad_row, aq_row, n_blk, lane);
            }
            if (lane == 0u) out[(size_t)tok * ostride + local_col] = res;
        }

        __syncthreads();
        if (threadIdx.x == 0u) {
            __threadfence_system();
            uint32_t prev = atomicAdd(d_done_cnt, 1u);
            if (prev + 1u == gridDim.x) {
                *d_done_cnt = 0u;
                __threadfence_system();
                ring->done_seq = seq;
                __threadfence_system();
            }
        }
    }
}

/* ── Weight VRAM cache + CUDA Graph cache + bz_gpu_hooks_t ──────────────── */

#define W_CACHE_CAP 4096

typedef struct {
    const void     *host_ptr;
    void           *dev_ptr;
    size_t          bytes;
    cudaGraphExec_t graph_t1;   /* cached T=1 CUDA Graph for this tensor (H2D+kernel+D2H)! */
    uint32_t        graph_r0, graph_r1, graph_K, graph_wtype;
} WCacheSlot;

typedef struct {
    WCacheSlot   slots[W_CACHE_CAP];
    cudaStream_t stream;
    MegaRing    *h_ring;
    MegaRing    *d_ring;
    uint32_t    *d_done_cnt;
    uint32_t     ring_seq;
    int          ring_active;
    uint32_t    *h_act_d,  *d_act_d;
    int8_t      *h_act_qs, *d_act_qs;
    float       *h_out,    *d_out;
    int32_t     *h_cands,  *d_cands;
    size_t       act_d_cap;
    size_t       act_qs_cap;
    size_t       out_cap;
    size_t       cands_cap;
    float       *pending_host_out;
    uint32_t     pending_T;
    uint32_t     pending_r0;
    uint32_t     pending_r1;
    uint32_t     pending_ostride;
    uint32_t     pending_seq;
    int          pending_used_ring;
    int          pending_used_graph;
    int          pending_active;
    uint64_t     total_uploads;
    uint64_t     total_bytes_uploaded;
    uint64_t     total_calls;
    uint64_t     graph_hits;
    uint64_t     subset_calls;
    int          is_integrated;
    int          n_sms;
    const uint8_t *unified_base;
    size_t       unified_size;
} AwzealCudaCtx;

static WCacheSlot *wcache_lookup_or_upload(AwzealCudaCtx *c, const void *host_ptr, size_t bytes) {
    size_t h = ((uintptr_t)host_ptr >> 6) & (W_CACHE_CAP - 1);
    for (size_t i = 0; i < W_CACHE_CAP; i++) {
        size_t idx = (h + i) & (W_CACHE_CAP - 1);
        if (c->slots[idx].host_ptr == host_ptr) return &c->slots[idx];
        if (c->slots[idx].host_ptr == NULL) {
            void *dp = NULL;
            if (c->unified_base &&
                (const uint8_t *)host_ptr >= c->unified_base &&
                (const uint8_t *)host_ptr + bytes <= c->unified_base + c->unified_size) {
                dp = (void *)host_ptr;
            } else {
                if (cudaMalloc(&dp, bytes) != cudaSuccess) return NULL;
                if (cudaMemcpy(dp, host_ptr, bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    cudaFree(dp);
                    return NULL;
                }
                c->total_uploads++;
                c->total_bytes_uploaded += bytes;
            }
            c->slots[idx].host_ptr = host_ptr;
            c->slots[idx].dev_ptr  = dp;
            c->slots[idx].bytes    = bytes;
            return &c->slots[idx];
        }
    }
    return NULL;
}

static int ensure_scratch(AwzealCudaCtx *c, size_t ad_b, size_t aq_b, size_t out_b) {
    int resized = 0;
    if (ad_b > c->act_d_cap) {
        size_t alloc_b = ad_b < (1ULL << 20) ? (1ULL << 20) : ad_b;
        if (c->d_act_d && !c->is_integrated) cudaFree(c->d_act_d);
        if (c->h_act_d) cudaFreeHost(c->h_act_d);
        if (cudaHostAlloc(&c->h_act_d, alloc_b, cudaHostAllocMapped) != cudaSuccess) return -1;
        if (c->is_integrated) cudaHostGetDevicePointer(&c->d_act_d, c->h_act_d, 0);
        else if (cudaMalloc(&c->d_act_d, alloc_b) != cudaSuccess) return -1;
        c->act_d_cap = alloc_b;
        resized = 1;
    }
    if (aq_b > c->act_qs_cap) {
        size_t alloc_b = aq_b < (8ULL << 20) ? (8ULL << 20) : aq_b;
        if (c->d_act_qs && !c->is_integrated) cudaFree(c->d_act_qs);
        if (c->h_act_qs) cudaFreeHost(c->h_act_qs);
        if (cudaHostAlloc(&c->h_act_qs, alloc_b, cudaHostAllocMapped) != cudaSuccess) return -1;
        if (c->is_integrated) cudaHostGetDevicePointer(&c->d_act_qs, c->h_act_qs, 0);
        else if (cudaMalloc(&c->d_act_qs, alloc_b) != cudaSuccess) return -1;
        c->act_qs_cap = alloc_b;
        resized = 1;
    }
    if (out_b > c->out_cap) {
        size_t alloc_b = out_b < (16ULL << 20) ? (16ULL << 20) : out_b;
        if (c->d_out && !c->is_integrated) cudaFree(c->d_out);
        if (c->h_out) cudaFreeHost(c->h_out);
        if (cudaHostAlloc(&c->h_out, alloc_b, cudaHostAllocMapped) != cudaSuccess) return -1;
        if (c->is_integrated) cudaHostGetDevicePointer(&c->d_out, c->h_out, 0);
        else if (cudaMalloc(&c->d_out, alloc_b) != cudaSuccess) return -1;
        c->out_cap = alloc_b;
        resized = 1;
    }
    if (resized) {
        /* Invalidate any captured graphs pointing to old scratch buffers */
        for (size_t i = 0; i < W_CACHE_CAP; i++) {
            if (c->slots[i].graph_t1) {
                cudaGraphExecDestroy(c->slots[i].graph_t1);
                c->slots[i].graph_t1 = NULL;
            }
        }
    }
    return 0;
}

static int cuda_matmul_submit(
    void *vctx, const void *w_data, uint32_t w_type,
    uint32_t M, uint32_t K, uint32_t r0, uint32_t r1,
    const uint32_t *act_d, const int8_t *act_qs,
    uint32_t T, float *out, uint32_t ostride
) {
    AwzealCudaCtx *c = (AwzealCudaCtx *)vctx;
    size_t blk_bytes = 0;
    if (w_type == TYPE_PTQ1_0) blk_bytes = 28u;
    else if (w_type == TYPE_PTQ2_A32) blk_bytes = 40u;
    else if (w_type == TYPE_Q4_K) blk_bytes = 72u;
    else if (w_type == TYPE_Q6_K) blk_bytes = 105u;
    else if (w_type == TYPE_PQ2_0 || w_type == TYPE_Q2_0) blk_bytes = 34u;
    else if (w_type == TYPE_Q1_0) blk_bytes = 18u;
    else if (w_type == TYPE_Q8_0) blk_bytes = 136u;
    else return -1;
    if (r0 >= r1 || T == 0u || (K & 127u) != 0u) return -1;

    size_t w_bytes = (size_t)M * (size_t)(K >> 7) * blk_bytes;
    WCacheSlot *slot = wcache_lookup_or_upload(c, w_data, w_bytes);
    if (!slot) return -2;

    size_t n_q8 = (size_t)T * (size_t)(K >> 5);
    size_t ad_b = n_q8 * sizeof(uint32_t);
    size_t aq_b = n_q8 * 32u;
    size_t n_cols = (size_t)(r1 - r0);
    size_t out_b = (size_t)T * n_cols * sizeof(float);
    if (ensure_scratch(c, ad_b, aq_b, out_b) != 0) return -3;

    memcpy(c->h_act_d, act_d, ad_b);
    memcpy(c->h_act_qs, act_qs, aq_b);

    c->pending_used_ring = 0;
    c->pending_used_graph = 0;

    if (c->ring_active) {
        /* Integrated unified memory (DGX Spark): resident persistent ring */
        uint32_t next_seq = ++c->ring_seq;
        c->h_ring->w_type    = w_type;
        c->h_ring->d_weights = slot->dev_ptr;
        c->h_ring->d_act_d   = c->d_act_d;
        c->h_ring->d_act_qs  = (const uint32_t *)c->d_act_qs;
        c->h_ring->d_out     = c->d_out;
        c->h_ring->T         = T;
        c->h_ring->r0        = r0;
        c->h_ring->r1        = r1;
        c->h_ring->K         = K;
        c->h_ring->ostride   = (uint32_t)n_cols;
        __atomic_store_n(&c->h_ring->seq, next_seq, __ATOMIC_RELEASE);
        c->pending_seq = next_seq;
        c->pending_used_ring = 1;
    } else if (T == 1u) {
        /* Discrete GPU (RTX 5090 / RTX 4070): CUDA Graph capture + 1-call replay! */
        if (slot->graph_t1 && slot->graph_r0 == r0 && slot->graph_r1 == r1 &&
            slot->graph_K == K && slot->graph_wtype == w_type) {
            cudaGraphLaunch(slot->graph_t1, c->stream);
            c->graph_hits++;
            c->pending_used_graph = 1;
        } else {
            if (slot->graph_t1) { cudaGraphExecDestroy(slot->graph_t1); slot->graph_t1 = NULL; }
            cudaGraph_t graph = NULL;
            if (cudaStreamBeginCapture(c->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
                cudaMemcpyAsync(c->d_act_d, c->h_act_d, ad_b, cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_act_qs, c->h_act_qs, aq_b, cudaMemcpyHostToDevice, c->stream);
                dim3 grid((uint32_t)((n_cols + 3u) >> 2), 1u, 1u);
                awzeal_stream_matmul<<<grid, 128, 0, c->stream>>>(
                    slot->dev_ptr, w_type, c->d_act_d, (const uint32_t *)c->d_act_qs,
                    c->d_out, 1u, r0, r1, K, (uint32_t)n_cols
                );
                cudaMemcpyAsync(c->h_out, c->d_out, out_b, cudaMemcpyDeviceToHost, c->stream);
                if (cudaStreamEndCapture(c->stream, &graph) == cudaSuccess && graph) {
                    if (cudaGraphInstantiate(&slot->graph_t1, graph, NULL, NULL, 0) == cudaSuccess) {
                        slot->graph_r0 = r0; slot->graph_r1 = r1; slot->graph_K = K; slot->graph_wtype = w_type;
                        cudaGraphLaunch(slot->graph_t1, c->stream);
                        c->pending_used_graph = 1;
                    }
                    cudaGraphDestroy(graph);
                }
            }
            if (!c->pending_used_graph) {
                cudaMemcpyAsync(c->d_act_d, c->h_act_d, ad_b, cudaMemcpyHostToDevice, c->stream);
                cudaMemcpyAsync(c->d_act_qs, c->h_act_qs, aq_b, cudaMemcpyHostToDevice, c->stream);
                dim3 grid((uint32_t)((n_cols + 3u) >> 2), 1u, 1u);
                awzeal_stream_matmul<<<grid, 128, 0, c->stream>>>(
                    slot->dev_ptr, w_type, c->d_act_d, (const uint32_t *)c->d_act_qs,
                    c->d_out, 1u, r0, r1, K, (uint32_t)n_cols
                );
            }
        }
    } else {
        cudaMemcpyAsync(c->d_act_d, c->h_act_d, ad_b, cudaMemcpyHostToDevice, c->stream);
        cudaMemcpyAsync(c->d_act_qs, c->h_act_qs, aq_b, cudaMemcpyHostToDevice, c->stream);
        dim3 grid((uint32_t)((n_cols + 3u) >> 2), T, 1u);
        awzeal_stream_matmul<<<grid, 128, 0, c->stream>>>(
            slot->dev_ptr, w_type, c->d_act_d, (const uint32_t *)c->d_act_qs,
            c->d_out, T, r0, r1, K, (uint32_t)n_cols
        );
    }

    c->pending_host_out = out;
    c->pending_T = T;
    c->pending_r0 = r0;
    c->pending_r1 = r1;
    c->pending_ostride = ostride;
    c->pending_active = 1;
    c->total_calls++;
    return 0;
}

static int cuda_matmul_sync(void *vctx, uint64_t *out_gpu_us) {
    AwzealCudaCtx *c = (AwzealCudaCtx *)vctx;
    if (out_gpu_us) *out_gpu_us = 0;
    if (!c->pending_active) return 0;

    size_t n_cols = (size_t)(c->pending_r1 - c->pending_r0);
    if (c->pending_used_ring) {
        while (__atomic_load_n(&c->h_ring->done_seq, __ATOMIC_ACQUIRE) != c->pending_seq) {
#if defined(__x86_64__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            __asm__ volatile("yield" ::: "memory");
#endif
        }
    } else {
        if (!c->pending_used_graph) {
            size_t out_b = (size_t)c->pending_T * n_cols * sizeof(float);
            cudaMemcpyAsync(c->h_out, c->d_out, out_b, cudaMemcpyDeviceToHost, c->stream);
        }
        cudaError_t err = cudaStreamSynchronize(c->stream);
        if (err != cudaSuccess) { c->pending_active = 0; return -4; }
    }
    c->pending_active = 0;

    if (c->pending_T == 1u) {
        memcpy(c->pending_host_out + c->pending_r0, c->h_out, n_cols * sizeof(float));
    } else {
        for (uint32_t t = 0; t < c->pending_T; t++) {
            memcpy(c->pending_host_out + (size_t)t * c->pending_ostride + c->pending_r0,
                   c->h_out + (size_t)t * n_cols, n_cols * sizeof(float));
        }
    }
    return 0;
}

static int cuda_matmul_subset(
    void *vctx, const void *w_data, uint32_t w_type,
    uint32_t M, uint32_t K,
    const int32_t *cand_ids, uint32_t n_cand,
    const uint32_t *act_d, const int8_t *act_qs,
    float *out_scores
) {
    AwzealCudaCtx *c = (AwzealCudaCtx *)vctx;
    size_t blk_bytes = 0;
    if (w_type == TYPE_PTQ1_0) blk_bytes = 28u;
    else if (w_type == TYPE_PTQ2_A32) blk_bytes = 40u;
    else if (w_type == TYPE_Q4_K) blk_bytes = 72u;
    else if (w_type == TYPE_Q6_K) blk_bytes = 105u;
    else if (w_type == TYPE_PQ2_0 || w_type == TYPE_Q2_0) blk_bytes = 34u;
    else if (w_type == TYPE_Q1_0) blk_bytes = 18u;
    else if (w_type == TYPE_Q8_0) blk_bytes = 136u;
    else return -1;
    if (n_cand == 0u || (K & 127u) != 0u) return -1;

    size_t w_bytes = (size_t)M * (size_t)(K >> 7) * blk_bytes;
    WCacheSlot *slot = wcache_lookup_or_upload(c, w_data, w_bytes);
    if (!slot) return -2;

    size_t n_q8 = (size_t)(K >> 5);
    size_t ad_b = n_q8 * sizeof(uint32_t);
    size_t aq_b = n_q8 * 32u;
    size_t out_b = (size_t)n_cand * sizeof(float);
    if (ensure_scratch(c, ad_b, aq_b, out_b) != 0) return -3;

    size_t cb = (size_t)n_cand * sizeof(int32_t);
    if (cb > c->cands_cap) {
        size_t alloc_b = cb < 4096u ? 4096u : cb;
        if (c->d_cands && !c->is_integrated) cudaFree(c->d_cands);
        if (c->h_cands) cudaFreeHost(c->h_cands);
        if (cudaHostAlloc(&c->h_cands, alloc_b, cudaHostAllocMapped) != cudaSuccess) return -3;
        if (c->is_integrated) cudaHostGetDevicePointer(&c->d_cands, c->h_cands, 0);
        else if (cudaMalloc(&c->d_cands, alloc_b) != cudaSuccess) return -3;
        c->cands_cap = alloc_b;
    }

    memcpy(c->h_act_d, act_d, ad_b);
    memcpy(c->h_act_qs, act_qs, aq_b);
    memcpy(c->h_cands, cand_ids, cb);
    if (!c->is_integrated) {
        cudaMemcpyAsync(c->d_act_d, c->h_act_d, ad_b, cudaMemcpyHostToDevice, c->stream);
        cudaMemcpyAsync(c->d_act_qs, c->h_act_qs, aq_b, cudaMemcpyHostToDevice, c->stream);
        cudaMemcpyAsync(c->d_cands, c->h_cands, cb, cudaMemcpyHostToDevice, c->stream);
    }

    uint32_t blocks = (n_cand + 3u) >> 2;
    awzeal_subset_matmul<<<blocks, 128, 0, c->stream>>>(
        slot->dev_ptr, w_type, c->d_cands, n_cand,
        c->d_act_d, (const uint32_t *)c->d_act_qs, c->d_out, K
    );
    if (!c->is_integrated) {
        cudaMemcpyAsync(c->h_out, c->d_out, out_b, cudaMemcpyDeviceToHost, c->stream);
    }
    if (cudaStreamSynchronize(c->stream) != cudaSuccess) return -4;
    memcpy(out_scores, c->h_out, out_b);
    c->subset_calls++;
    return 0;
}

static AwzealCudaCtx *g_cuda_ctx = NULL;

static void shutdown_ring_atexit(void) {
    if (g_cuda_ctx && g_cuda_ctx->ring_active && g_cuda_ctx->h_ring) {
        __atomic_store_n(&g_cuda_ctx->h_ring->stop, 1u, __ATOMIC_RELEASE);
        cudaStreamSynchronize(g_cuda_ctx->stream);
        g_cuda_ctx->ring_active = 0;
    }
}

extern "C" int awzeal_cuda_init(bz_gpu_hooks_t *out_hooks, uint32_t gpu_permille) {
    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        fprintf(stderr, "[awzeal-cuda] no CUDA device detected\n");
        return -1;
    }
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);

    if (!g_cuda_ctx) {
        g_cuda_ctx = (AwzealCudaCtx *)calloc(1, sizeof(AwzealCudaCtx));
        if (!g_cuda_ctx) return -2;
    }
    g_cuda_ctx->is_integrated = prop.integrated;
    g_cuda_ctx->n_sms = prop.multiProcessorCount;
    if (!g_cuda_ctx->stream) {
        if (cudaStreamCreateWithFlags(&g_cuda_ctx->stream, cudaStreamNonBlocking) != cudaSuccess) return -3;
    }

    fprintf(stderr, "[awzeal-cuda] GPU0: %s (sm_%d%d, %.1f GiB, %d SMs, integrated=%d)\n",
            prop.name, prop.major, prop.minor,
            (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
            prop.multiProcessorCount, prop.integrated);

    memset(out_hooks, 0, sizeof(*out_hooks));
    out_hooks->ctx = g_cuda_ctx;
    out_hooks->matmul_submit = cuda_matmul_submit;
    out_hooks->matmul_sync = cuda_matmul_sync;
    out_hooks->matmul_subset = cuda_matmul_subset;
    out_hooks->gpu_permille = gpu_permille;
    out_hooks->gpu_chunk = 32;
    return 0;
}

extern "C" void *awzeal_cuda_load_unified(const char *path, size_t *out_size) {
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || !prop.integrated) return NULL;
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseeko(f, 0, SEEK_END);
    off_t sz = ftello(f);
    fseeko(f, 0, SEEK_SET);
    if (sz <= 0) { fclose(f); return NULL; }
    void *buf = NULL;
    if (cudaMallocManaged(&buf, (size_t)sz, cudaMemAttachGlobal) != cudaSuccess) {
        fclose(f);
        return NULL;
    }
    uint8_t *p = (uint8_t *)buf;
    size_t rem = (size_t)sz;
    while (rem > 0) {
        size_t chunk = rem > (64ULL << 20) ? (64ULL << 20) : rem;
        size_t got = fread(p, 1, chunk, f);
        if (got == 0) break;
        p += got;
        rem -= got;
    }
    fclose(f);
    if (rem != 0) { cudaFree(buf); return NULL; }
    if (!g_cuda_ctx) {
        g_cuda_ctx = (AwzealCudaCtx *)calloc(1, sizeof(AwzealCudaCtx));
    }
    g_cuda_ctx->unified_base = (const uint8_t *)buf;
    g_cuda_ctx->unified_size = (size_t)sz;
    g_cuda_ctx->is_integrated = 1;
    g_cuda_ctx->total_bytes_uploaded = (uint64_t)sz;
    if (out_size) *out_size = (size_t)sz;
    fprintf(stderr, "[awzeal-cuda] ZERO-COPY UNIFIED loaded %.2f GiB directly into managed RAM\n",
            (double)sz / (1024.0 * 1024.0 * 1024.0));
    return buf;
}

extern "C" void awzeal_cuda_stats(uint64_t *uploads, uint64_t *bytes_mb, uint64_t *calls) {
    if (!g_cuda_ctx) return;
    if (uploads)  *uploads  = g_cuda_ctx->total_uploads;
    if (bytes_mb) *bytes_mb = g_cuda_ctx->total_bytes_uploaded / (1024ULL * 1024ULL);
    if (calls)    *calls    = g_cuda_ctx->total_calls;
}

extern "C" void awzeal_cuda_extra_stats(uint64_t *graph_hits, uint64_t *subset_calls) {
    if (!g_cuda_ctx) return;
    if (graph_hits)   *graph_hits   = g_cuda_ctx->graph_hits;
    if (subset_calls) *subset_calls = g_cuda_ctx->subset_calls;
}

#include "awzeal_gpu_fwd.cu"
