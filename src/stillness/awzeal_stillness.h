/* awzeal_stillness.h — Anima Stillness: native zero-PyTorch Level 2 latent recurrent-depth bridge
 * + coupled JEPA energy / correctness halting head for awzeal-core.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * Reference semantics (AitherOS lib/training/aithercore_recurrent_bridge.py, origin/develop):
 *
 *   Bridge (zero-init, k >= 2):
 *     h_in^(k) = h_prelude + sigmoid(gate) * ( up( silu( down( rmsnorm_prev(h^(k-1)) ) ) )
 *                                             + step_embed[min(k, K_train)] )
 *   World-model energy / halting head on pooled post-core state h^(k) (last token):
 *     z      = l2norm( enc2( silu( enc1( rmsnorm_enc(h) ) ) ) )
 *     z_pred = l2norm( pred2( silu( pred1(z) ) ) )
 *     E      = mean( (z_pred - z)^2 )                      (JEPA self-consistency energy)
 *     logit  = halt2( silu( halt1( [z, E, k / K_train] ) ) ), p_correct = sigmoid(logit)
 *   Adaptive policy (generate_adaptive): for k = 1..K_max run a k-loop core pass; HALT at the
 *     first k with p >= tau_halt && E <= tau_E; after halting / exhausting K_max:
 *     ABSTAIN if p < tau_abstain || E > tau_E * abstain_energy_mult.
 *   Core Loop-LoRA: y += (alpha / r) / max(1, K) * B (A x) for each wrapped core projection.
 *
 * Weights load from a *.anima-stillness.gguf sidecar (tools/convert_stillness_to_gguf.py).
 * All native math is FP32 (BF16 weights are expanded exactly at load).
 */
#ifndef AWZEAL_STILLNESS_H
#define AWZEAL_STILLNESS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AWZ_STILLNESS_ABI_VERSION 1

/* status codes */
#define AWZ_STILL_OK 0
#define AWZ_STILL_EIO -1
#define AWZ_STILL_EFORMAT -2
#define AWZ_STILL_EINVAL -3
#define AWZ_STILL_ENOMEM -4
#define AWZ_STILL_ECUDA -5
#define AWZ_STILL_ECALLBACK -6

/* LoRA projection ids (order = RecurrentDepthSpineWrapper.TARGET_PROJS) */
enum awz_stillness_proj {
    AWZ_STILL_PROJ_Q = 0,
    AWZ_STILL_PROJ_K = 1,
    AWZ_STILL_PROJ_V = 2,
    AWZ_STILL_PROJ_O = 3,
    AWZ_STILL_PROJ_GATE = 4,
    AWZ_STILL_PROJ_UP = 5,
    AWZ_STILL_PROJ_DOWN = 6,
    AWZ_STILL_N_PROJ = 7
};

/* per-step policy verdicts */
enum awz_stillness_verdict {
    AWZ_STILL_CONTINUE = 0, /* keep looping: run k+1 */
    AWZ_STILL_HALT = 1,     /* confident + coherent: answer at this k (early exit) */
    AWZ_STILL_ANSWER = 2,   /* K_max exhausted without halting, but no abstain trigger */
    AWZ_STILL_ABSTAIN = 3   /* epistemic abstention (low p_correct or high JEPA energy) */
};

typedef struct awz_stillness awz_stillness; /* opaque model handle */

typedef struct {
    uint32_t abi_version;
    uint32_t format_version;
    uint32_t hidden_size;
    uint32_t bottleneck;
    uint32_t latent_dim;
    uint32_t halt_hidden;
    uint32_t trained_max_loops;
    uint32_t core_start;
    uint32_t core_end;
    uint32_t num_layers;
    uint32_t lora_rank;
    uint32_t lora_count;
    double lora_alpha;
    double halt_prob_threshold;
    double abstain_prob_threshold;
    double jepa_energy_threshold;
    double abstain_energy_mult;
    float bridge_rms_eps;
    float wm_rms_eps;
    float gate; /* sigmoid(gate_logit) */
    uint64_t source_bytes;
    char base_model_id[128];
    char source_sha256[72];
    char bridge_dtype[8];
} awz_stillness_info;

typedef struct {
    int max_k;                  /* adaptive loop cap (1..trained_max_loops+N; step_embed clamps) */
    double halt_prob;           /* tau_halt   (default halt_prob_threshold) */
    double halt_energy;         /* tau_E      (default jepa_energy_threshold) */
    double abstain_prob;        /* tau_abstain */
    double abstain_energy;      /* tau_E * abstain_energy_mult (computed in double like Python) */
} awz_stillness_policy;

typedef struct {
    int chosen_k;
    int verdict;   /* AWZ_STILL_HALT / AWZ_STILL_ANSWER / AWZ_STILL_ABSTAIN */
    int abstain;   /* 1 iff verdict == ABSTAIN */
    float p_correct;
    float energy;
    float logit;
} awz_stillness_outcome;

/* ---- lifecycle / introspection ------------------------------------------------------------ */
int awz_stillness_load(const char *path, awz_stillness **out, char *err, size_t errlen);
void awz_stillness_free(awz_stillness *m);
int awz_stillness_get_info(const awz_stillness *m, awz_stillness_info *info);
const char *awz_stillness_strerror(int code);

/* ---- policy -------------------------------------------------------------------------------- */
void awz_stillness_default_policy(const awz_stillness *m, awz_stillness_policy *p);
/* Per-step verdict at loop k given the head outputs of a k-loop pass. */
int awz_stillness_decide(const awz_stillness_policy *p, int k, float p_correct, float energy);
float awz_stillness_sigmoid(float x);

/* ---- CPU FP32 reference kernels (row-major, contiguous) ------------------------------------ */
/* out[n_tokens, H] = bridge(h_prelude, h_prev, loop_idx); out may alias neither input. */
int awz_stillness_bridge_cpu(const awz_stillness *m, const float *h_prelude, const float *h_prev,
                             int n_tokens, int loop_idx, float *out);
/* WM head on n pooled rows [n, H]; z_out [n, L] / energy / logit [n] (z_out may be NULL). */
int awz_stillness_wm_cpu(const awz_stillness *m, const float *pooled, int n, int loop_k,
                         float *z_out, float *energy, float *logit);
/* y[n_tokens, out_f] += lora_scale(num_loops) * B (A x[n_tokens, in_f]) for (layer, proj). */
int awz_stillness_lora_apply_cpu(const awz_stillness *m, int layer, int proj, const float *x,
                                 int n_tokens, int num_loops, float *y);
int awz_stillness_lora_dims(const awz_stillness *m, int layer, int proj, int *in_f, int *out_f);
float awz_stillness_lora_scale(const awz_stillness *m, int num_loops);

/* ---- adaptive driver ------------------------------------------------------------------------
 * The host engine owns the frozen spine. For each k = 1..max_k the driver calls
 * core_fn(user, k, pooled_out) which must run prelude -> k bridged core loops (Loop-LoRA scaled by
 * 1/k, bridge via awz_stillness_bridge_* for loops >= 2) and write the pooled [H] post-core state
 * of the final loop. The driver evaluates the halting head (CPU) and applies the policy. */
typedef int (*awz_stillness_core_fn)(void *user, int k, float *pooled_out);
int awz_stillness_run_adaptive(const awz_stillness *m, const awz_stillness_policy *p,
                               awz_stillness_core_fn core_fn, void *user,
                               awz_stillness_outcome *out);

/* ---- CUDA backend (libawzeal_stillness.so only; stubs return AWZ_STILL_ECUDA in _cpu lib) ---
 * Weights are uploaded once as FP32 (~5.8 MiB for the 1.5B sidecar incl. head, LoRA excluded
 * unless lora=1). Device pointers in/out; stream is a cudaStream_t (NULL = default stream). */
typedef struct awz_stillness_gpu awz_stillness_gpu;
int awz_stillness_gpu_create(const awz_stillness *m, int device, int upload_lora,
                             awz_stillness_gpu **out, char *err, size_t errlen);
void awz_stillness_gpu_destroy(awz_stillness_gpu *g);
size_t awz_stillness_gpu_bytes(const awz_stillness_gpu *g);
int awz_stillness_gpu_bridge(awz_stillness_gpu *g, const float *d_h_prelude, const float *d_h_prev,
                             int n_tokens, int loop_idx, float *d_out, void *stream);
/* BF16 hidden-state variant for engines that keep activations in bf16 (FP32 math inside). */
int awz_stillness_gpu_bridge_bf16(awz_stillness_gpu *g, const uint16_t *d_h_prelude,
                                  const uint16_t *d_h_prev, int n_tokens, int loop_idx,
                                  uint16_t *d_out, void *stream);
int awz_stillness_gpu_wm(awz_stillness_gpu *g, const float *d_pooled, int n, int loop_k,
                         float *d_z, float *d_energy, float *d_logit, void *stream);
int awz_stillness_gpu_lora_apply(awz_stillness_gpu *g, int layer, int proj, const float *d_x,
                                 int n_tokens, int num_loops, float *d_y, void *stream);
/* Host-memory convenience wrappers (synchronous H2D -> kernel -> D2H). */
int awz_stillness_gpu_bridge_host(awz_stillness_gpu *g, const float *h_prelude, const float *h_prev,
                                  int n_tokens, int loop_idx, float *out);
int awz_stillness_gpu_wm_host(awz_stillness_gpu *g, const float *pooled, int n, int loop_k,
                              float *z_out, float *energy, float *logit);
int awz_stillness_gpu_lora_apply_host(awz_stillness_gpu *g, int layer, int proj, const float *x,
                                      int n_tokens, int num_loops, float *y);
int awz_stillness_has_cuda(void);

#ifdef __cplusplus
}
#endif
#endif /* AWZEAL_STILLNESS_H */
