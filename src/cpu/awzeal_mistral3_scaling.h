#ifndef AWZEAL_MISTRAL3_SCALING_H
#define AWZEAL_MISTRAL3_SCALING_H

/*
 * AitherOS / awzeal-core — Pure C11 Mistral 3 (AitherCore-14B) Attention & RoPE Scaling
 *
 * Implements the exact long-context geometry declared in mistralai/Ministral-3-14B-Base-2512:
 *   - llama_4_scaling: query temperature scaling s(pos) = 1 + beta * log(1 + floor(pos / orig_max_pos))
 *     (orig_max_pos = 16384, beta = 0.1; identity 1.0 for pos < 16384)
 *   - YaRN RoPE frequency interpolation (rope_theta = 1e9, factor = 16, beta_fast = 32, beta_slow = 1,
 *     apply_scale = false)
 *   - Exact H_128 alignment verification for dim = 5120 (40*128), hidden_dim = 16384 (128*128), head_dim = 128
 */

#include <math.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int32_t dim;
    int32_t hidden_dim;
    int32_t n_layers;
    int32_t n_heads;
    int32_t n_kv_heads;
    int32_t head_dim;
    int32_t vocab_size;
    int32_t max_position_embeddings;
    int32_t orig_max_position_embeddings;
    float llama4_beta;
    float yarn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;
    int32_t yarn_apply_scale;
    double rope_theta;
} AwzealMistral3Config;

static inline AwzealMistral3Config awzeal_mistral3_14b_default_config(void) {
    AwzealMistral3Config cfg;
    cfg.dim = 5120;
    cfg.hidden_dim = 16384;
    cfg.n_layers = 40;
    cfg.n_heads = 32;
    cfg.n_kv_heads = 8;
    cfg.head_dim = 128;
    cfg.vocab_size = 131072;
    cfg.max_position_embeddings = 262144;
    cfg.orig_max_position_embeddings = 16384;
    cfg.llama4_beta = 0.1f;
    cfg.yarn_factor = 16.0f;
    cfg.yarn_beta_fast = 32.0f;
    cfg.yarn_beta_slow = 1.0f;
    cfg.yarn_apply_scale = 0;
    cfg.rope_theta = 1000000000.0;
    return cfg;
}

static inline int awzeal_mistral3_validate_config(const AwzealMistral3Config *cfg) {
    if (!cfg) return -1;
    if (cfg->dim <= 0 || (cfg->dim % 128) != 0) return -2;
    if (cfg->hidden_dim <= 0 || (cfg->hidden_dim % 128) != 0) return -3;
    if (cfg->n_layers <= 0 || cfg->n_heads <= 0 || cfg->n_kv_heads <= 0) return -4;
    if ((cfg->n_heads % cfg->n_kv_heads) != 0) return -5;
    if (cfg->head_dim <= 0 || (cfg->head_dim % 2) != 0) return -6;
    if (cfg->orig_max_position_embeddings <= 0 || cfg->llama4_beta < 0.0f) return -7;
    if (cfg->yarn_factor < 1.0f || cfg->rope_theta <= 1.0) return -8;
    return 0;
}

static inline float awzeal_llama4_attn_scale(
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

static inline float awzeal_yarn_find_correction_dim(
    float num_rotations,
    int32_t head_dim,
    double rope_theta,
    int32_t orig_max_pos
) {
    const double two_pi = 6.283185307179586476925286766559;
    return (float)(((double)head_dim * log((double)orig_max_pos / ((double)num_rotations * two_pi))) /
                   (2.0 * log(rope_theta)));
}

static inline float awzeal_yarn_inv_freq(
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
    float low = floorf(awzeal_yarn_find_correction_dim(beta_fast, head_dim, rope_theta, orig_max_pos));
    float high = ceilf(awzeal_yarn_find_correction_dim(beta_slow, head_dim, rope_theta, orig_max_pos));
    if (low < 0.0f) low = 0.0f;
    float max_idx = (float)(head_dim / 2 - 1);
    if (high > max_idx) high = max_idx;
    if (high <= low) high = low + 0.001f;

    float linear = ((float)pair_idx - low) / (high - low);
    if (linear < 0.0f) linear = 0.0f;
    if (linear > 1.0f) linear = 1.0f;
    /* ramp = 1 - linear: 1 keeps extrapolation (high freq), 0 uses interpolation (low freq) */
    double extrap_weight = 1.0 - (double)linear;
    double interp_inv = base_inv / (double)yarn_factor;
    return (float)(interp_inv * (1.0 - extrap_weight) + base_inv * extrap_weight);
}

static inline void awzeal_mistral3_rope_and_q_scale_cpu(
    float *q,
    float *k,
    int32_t n_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    int32_t pos,
    const AwzealMistral3Config *cfg
) {
    const float q_scale = awzeal_llama4_attn_scale(pos, cfg->orig_max_position_embeddings, cfg->llama4_beta);
    const int32_t half = head_dim / 2;

    for (int32_t i = 0; i < half; ++i) {
        float inv_f = awzeal_yarn_inv_freq(
            i,
            head_dim,
            cfg->rope_theta,
            cfg->orig_max_position_embeddings,
            cfg->yarn_factor,
            cfg->yarn_beta_fast,
            cfg->yarn_beta_slow
        );
        float angle = (float)pos * inv_f;
        float c = cosf(angle);
        float s = sinf(angle);

        for (int32_t h = 0; h < n_heads; ++h) {
            float *qh = q + (size_t)h * (size_t)head_dim;
            float x0 = qh[2 * i];
            float x1 = qh[2 * i + 1];
            qh[2 * i] = (x0 * c - x1 * s) * q_scale;
            qh[2 * i + 1] = (x0 * s + x1 * c) * q_scale;
        }
        if (k) {
            for (int32_t h = 0; h < n_kv_heads; ++h) {
                float *kh = k + (size_t)h * (size_t)head_dim;
                float x0 = kh[2 * i];
                float x1 = kh[2 * i + 1];
                kh[2 * i] = x0 * c - x1 * s;
                kh[2 * i + 1] = x0 * s + x1 * c;
            }
        }
    }
}

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_MISTRAL3_SCALING_H */
