#ifndef AWZEAL_MISTRAL3_SCALING_CUH
#define AWZEAL_MISTRAL3_SCALING_CUH

/*
 * AitherOS / awzeal-core — CUDA Mistral 3 (AitherCore-14B) Fused YaRN RoPE + llama_4_scaling Kernel
 *
 * Matches src/cpu/awzeal_mistral3_scaling.h bit-accurately on sm_89 / sm_120 (Blackwell):
 *   - Interleaved (Mistral/Tekken) RoPE pairs with YaRN ramp
 *   - Query-only llama_4_scaling: s(pos) = 1 + beta * log(1 + floor(pos / orig_max_pos))
 */

#include "awzeal_hip_compat.h"
#include <math.h>
#include <stdint.h>

#include "cpu/awzeal_mistral3_scaling.h"

__device__ __forceinline__ float awzeal_llama4_attn_scale_dev(
    int32_t pos,
    int32_t orig_max_pos,
    float beta
) {
    if (orig_max_pos <= 0 || beta <= 0.0f || pos < orig_max_pos) {
        return 1.0f;
    }
    int32_t bucket = pos / orig_max_pos;
    return 1.0f + beta * logf(1.0f + (float)bucket);
}

__device__ __forceinline__ float awzeal_yarn_inv_freq_dev(
    int32_t pair_idx,
    int32_t head_dim,
    double rope_theta,
    int32_t orig_max_pos,
    float yarn_factor,
    float beta_fast,
    float beta_slow
) {
    double base_inv = 1.0 / pow(rope_theta, (2.0 * (double)pair_idx) / (double)head_dim);
    if (yarn_factor <= 1.0f) {
        return (float)base_inv;
    }
    const double two_pi = 6.283185307179586476925286766559;
    float low = floorf((float)(((double)head_dim * log((double)orig_max_pos / ((double)beta_fast * two_pi))) /
                               (2.0 * log(rope_theta))));
    float high = ceilf((float)(((double)head_dim * log((double)orig_max_pos / ((double)beta_slow * two_pi))) /
                               (2.0 * log(rope_theta))));
    if (low < 0.0f) low = 0.0f;
    float max_idx = (float)(head_dim / 2 - 1);
    if (high > max_idx) high = max_idx;
    if (high <= low) high = low + 0.001f;

    float linear = ((float)pair_idx - low) / (high - low);
    linear = fminf(fmaxf(linear, 0.0f), 1.0f);
    double extrap_weight = 1.0 - (double)linear;
    double interp_inv = base_inv / (double)yarn_factor;
    return (float)(interp_inv * (1.0 - extrap_weight) + base_inv * extrap_weight);
}

/*
 * Grid:  (n_heads + n_kv_heads) blocks
 * Block: (head_dim / 2) threads
 * Each block rotates one Q or K head in-place; Q heads also apply llama_4_scaling.
 */
__global__ void awzeal_mistral3_rope_q_scale_kernel(
    float * __restrict__ q,
    float * __restrict__ k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos,
    int32_t orig_max_pos,
    float llama4_beta,
    float yarn_factor,
    float yarn_beta_fast,
    float yarn_beta_slow,
    double rope_theta
) {
    const int32_t h_idx = (int32_t)blockIdx.x;
    const int32_t pair_idx = (int32_t)threadIdx.x;
    const int32_t half = head_dim / 2;
    if (pair_idx >= half) return;

    const bool is_q = (h_idx < n_heads);
    if (!is_q && (!k || (h_idx - n_heads) >= n_kv_heads)) return;

    const float inv_f = awzeal_yarn_inv_freq_dev(
        pair_idx, head_dim, rope_theta, orig_max_pos, yarn_factor, yarn_beta_fast, yarn_beta_slow
    );
    const float angle = (float)pos * inv_f;
    float s, c;
    sincosf(angle, &s, &c);

    if (is_q) {
        const float q_scale = awzeal_llama4_attn_scale_dev(pos, orig_max_pos, llama4_beta);
        float *qh = q + (size_t)h_idx * (size_t)head_dim;
        float x0 = qh[2 * pair_idx];
        float x1 = qh[2 * pair_idx + 1];
        qh[2 * pair_idx] = (x0 * c - x1 * s) * q_scale;
        qh[2 * pair_idx + 1] = (x0 * s + x1 * c) * q_scale;
    } else {
        const int32_t kv_h = h_idx - n_heads;
        float *kh = k + (size_t)kv_h * (size_t)head_dim;
        float x0 = kh[2 * pair_idx];
        float x1 = kh[2 * pair_idx + 1];
        kh[2 * pair_idx] = x0 * c - x1 * s;
        kh[2 * pair_idx + 1] = x0 * s + x1 * c;
    }
}

static inline cudaError_t awzeal_mistral3_launch_rope_q_scale(
    float *d_q,
    float *d_k,
    int32_t pos,
    const AwzealMistral3Config *cfg,
    cudaStream_t stream
) {
    if (!d_q || !cfg || awzeal_mistral3_validate_config(cfg) != 0) {
        return cudaErrorInvalidValue;
    }
    const int32_t total_heads = cfg->n_heads + (d_k ? cfg->n_kv_heads : 0);
    const int32_t half = cfg->head_dim / 2;
    awzeal_mistral3_rope_q_scale_kernel<<<total_heads, half, 0, stream>>>(
        d_q,
        d_k,
        cfg->n_heads,
        cfg->n_kv_heads,
        cfg->head_dim,
        pos,
        cfg->orig_max_position_embeddings,
        cfg->llama4_beta,
        cfg->yarn_factor,
        cfg->yarn_beta_fast,
        cfg->yarn_beta_slow,
        cfg->rope_theta
    );
    return cudaGetLastError();
}

#endif /* AWZEAL_MISTRAL3_SCALING_CUH */
