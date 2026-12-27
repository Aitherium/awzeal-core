/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * awzeal_superintelligence.h — Native CPU inference engine for the `superintelligence`
 * architecture (Superintelligence-1..3: 72.9M / 151.6M / 349.1M).
 *
 * Implements the exact PyTorch/llama.cpp@superintelligence math:
 *   - GGUF v2/v3 mmap loader supporting F32, F16, BF16, Q8_0, Q5_0, Q4_K, Q6_K
 *   - Block AttnRes (attn_res_block_size > 0) and standard residual skip (attn_res_block_size == 0)
 *   - Value Residual (attn_vres_lambda.weight for layer > 0)
 *   - Per-head and elementwise Gated Attention (attn_gate.weight)
 *   - Sandwich RMSNorm (attn_norm, post_attention_norm, ffn_norm, post_ffw_norm)
 *   - QK-Norm (attn_q_norm, attn_k_norm)
 *   - Dual-base NeoX RoPE (rope.freq_base global vs rope.freq_base_swa on sliding_window_pattern)
 *   - Sliding-Window Attention causal mask (sliding_window) + GQA
 *   - SwiGLU FFN, tied token_embd/output, and final_logit_softcapping (cap * tanh(logits / cap))
 *   - Multi-slot FP16 KV caches for continuous batching in awzeal-d
 *   - Fail-closed rejection if superintelligence.mhc_streams > 0 (unimplemented SI-4 mHC)
 *
 * Zero PyTorch / zero ggml dependency: libc + libm + OpenMP only; AVX2/FMA/F16C fast paths.
 */
#ifndef AWZEAL_SUPERINTELLIGENCE_H
#define AWZEAL_SUPERINTELLIGENCE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#ifdef _WIN32
#define SI_API __declspec(dllexport)
#else
#define SI_API
#endif

typedef struct awzeal_si awzeal_si;

/* Open and initialize a `superintelligence` GGUF model via read-only mmap.
 * - max_ctx: requested sequence context length (<= 0 uses model context_length;
 *            clamped to model context_length if larger).
 * - n_slots: number of independent FP16 KV cache slots (>= 1).
 * - n_threads: OpenMP thread count (<= 0 selects default physical-core count up to 8).
 * Returns NULL and writes a human-readable diagnostic into `err` on failure (including
 * fail-closed rejection when `superintelligence.mhc_streams > 0`).
 */
SI_API awzeal_si *si_create(
    const char *gguf_path,
    int         max_ctx,
    int         n_slots,
    int         n_threads,
    char       *err,
    int         err_cap
);

SI_API void    si_destroy(awzeal_si *m);

/* Model & runtime metadata queries */
SI_API int64_t si_n_vocab(const awzeal_si *m);
SI_API int64_t si_n_embd(const awzeal_si *m);
SI_API int64_t si_n_layer(const awzeal_si *m);
SI_API int64_t si_n_head(const awzeal_si *m);
SI_API int64_t si_n_head_kv(const awzeal_si *m);
SI_API int64_t si_max_ctx(const awzeal_si *m);
SI_API int64_t si_n_slots(const awzeal_si *m);
SI_API int64_t si_attn_res_block_size(const awzeal_si *m);
SI_API int64_t si_sliding_window(const awzeal_si *m);
SI_API float   si_logit_softcap(const awzeal_si *m);

/* Slot KV cache management */
SI_API void    si_slot_reset(awzeal_si *m, int slot);
SI_API int     si_slot_pos(const awzeal_si *m, int slot);
SI_API int     si_kv_stats(const awzeal_si *m, int *out_used_pages, int *out_total_pages);

/* Prefill / evaluate `n_toks` contiguous tokens starting at `start_pos` in `slot`.
 * If want_logits != 0, computes logits for the last token, caches them per-slot (and copies
 * into `out_logits` if non-NULL), and returns the greedy argmax token ID (>= 0).
 * If want_logits == 0, updates KV caches and returns -1 on success.
 * Returns <= -200 on error, or -100 if `start_pos + n_toks > max_ctx`.
 */
SI_API int     si_prefill_chunk(
    awzeal_si     *m,
    int            slot,
    const int32_t *tok_ids,
    int            start_pos,
    int            n_toks,
    int            want_logits,
    float         *out_logits
);

/* Evaluate 1 decode token per active slot in `slots[0..B-1]` at `positions[0..B-1]`.
 * Writes greedy argmax token IDs into `out_greedy[0..B-1]`.
 * If `out_logits != NULL`, writes `B * n_vocab` float32 logits row-major.
 * Returns 0 on success, < 0 on error.
 */
SI_API int     si_batch_decode(
    awzeal_si     *m,
    int            B,
    const int32_t *slots,
    const int32_t *tok_ids,
    const int32_t *positions,
    int32_t       *out_greedy,
    float         *out_logits
);

/* Copy last computed logits for `slot` (or most recently evaluated slot if `slot < 0`)
 * into `out_logits[0..n_vocab-1]`. Returns 0 on success, < 0 on error.
 */
SI_API int     si_get_logits(const awzeal_si *m, int slot, float *out_logits, int cap);

/* Argmax helper over n_vocab logits. */
SI_API int32_t si_argmax(const float *logits, int n_vocab);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_SUPERINTELLIGENCE_H */
