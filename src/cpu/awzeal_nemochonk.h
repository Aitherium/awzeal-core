/* awzeal_nemochonk.h — native CPU engine for the `nemochonk` architecture (Mistral NemoChonk Nano/Flash,
 * AitherGale-95B) with TYPE_LB2_BIN (ggml type 150) v3 mixed-format routed experts
 * (PTQ2_0 / PTQ2_A32 / MXFP4 / PTQ1_0 + LB2_FLAG_HADAMARD_128 blockwise Walsh-Hadamard H_128 rotation).
 *
 * Implements the upstream ggml-org/llama.cpp PR #35028 (`src/models/nemochonk.cpp`) math op-for-op:
 *   - 3-stream hyper-connections (hc_*_read / hc_*_mix / hc_*_write, hc_head_read)
 *   - GDP layers: causal conv1d (k=4) over [q | k*3 | v*3], L2-normed q/k, gated delta-net with
 *     3 Householder sub-steps per token (decay on step 0, read on step 2), per-head RMS-gated output
 *   - MQA layers (16 Q heads, 1 KV head, d_head=256, NoPE) + DSA lightning-indexer top-k mask
 *   - Latent MoE: sigmoid router (score/logit bias space), top-k, weight-norm + scale, soft-clamped
 *     relu^2 (limit 16) in 768-d latent space, routed RMS norm, latent up-projection, relu^2 shared expert
 *   - nextn_predict_layers subtraction: trailing MTP block(s) excluded from trunk (n_layer = block_count - nextn)
 *   - Built-in GPT-2 byte-level BPE + tekken-num3 tokenizer and Mistral [INST]/[MODEL_SETTINGS]/[THINK] chat template
 *
 * Zero PyTorch / zero ggml dependency: libc + libm + OpenMP only; AVX2/FMA/F16C fast paths with portable fallback.
 */
#ifndef AWZEAL_NEMOCHONK_H
#define AWZEAL_NEMOCHONK_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct awzeal_nc awzeal_nc;

/* info selectors for awzeal_nc_info() */
enum {
    AWZEAL_NC_INFO_N_VOCAB = 0,
    AWZEAL_NC_INFO_N_CTX = 1,
    AWZEAL_NC_INFO_POS = 2,
    AWZEAL_NC_INFO_N_LAYER_ALL = 3,      /* GGUF block_count (41 for NemoChonk Nano) */
    AWZEAL_NC_INFO_N_LAYER_NEXTN = 4,    /* nextn_predict_layers (MTP blocks, excluded from trunk) */
    AWZEAL_NC_INFO_N_LAYER = 5,          /* active trunk layers = block_count - nextn (40) */
    AWZEAL_NC_INFO_N_GDP = 6,            /* recurrent gated delta-net layers in trunk */
    AWZEAL_NC_INFO_N_MQA = 7,            /* attention layers in trunk */
    AWZEAL_NC_INFO_N_MOE = 8,            /* MoE layers in trunk */
    AWZEAL_NC_INFO_N_DENSE_FFN = 9,
    AWZEAL_NC_INFO_N_EMBD = 10,
    AWZEAL_NC_INFO_N_EXPERT = 11,
    AWZEAL_NC_INFO_N_EXPERT_USED = 12,
    AWZEAL_NC_INFO_LB2_TENSORS = 13,     /* routed-expert tensors stored as TYPE_LB2_BIN (trunk) */
    AWZEAL_NC_INFO_LB2_PTQ1 = 14,        /* per-expert format counts across all trunk LB2 tensors */
    AWZEAL_NC_INFO_LB2_PTQ2 = 15,
    AWZEAL_NC_INFO_LB2_MXFP4 = 16,
    AWZEAL_NC_INFO_LB2_PTQ2_A32 = 17,
    AWZEAL_NC_INFO_LB2_HADAMARD = 18,    /* 1 if every trunk LB2 tensor carries LB2_FLAG_HADAMARD_128 */
    AWZEAL_NC_INFO_THREADS = 19,
    AWZEAL_NC_INFO_FILE_BYTES = 20,
    AWZEAL_NC_INFO_BOS = 21,
    AWZEAL_NC_INFO_EOS = 22,
    AWZEAL_NC_INFO_LB2_ALL_TENSORS = 23, /* total LB2 tensors in GGUF including MTP layer */
    AWZEAL_NC_INFO_LB2_ALL_PTQ1 = 24,
    AWZEAL_NC_INFO_LB2_ALL_PTQ2 = 25,
    AWZEAL_NC_INFO_LB2_ALL_MXFP4 = 26,
    AWZEAL_NC_INFO_LB2_ALL_PTQ2_A32 = 27,
};

/* Load a nemochonk GGUF (mmap, read-only). n_ctx: max positions in KV cache. n_threads <= 0: OpenMP default. */
awzeal_nc *awzeal_nc_load(const char *path, int n_ctx, int n_threads, char *err, int errlen);
void       awzeal_nc_free(awzeal_nc *m);
void       awzeal_nc_reset(awzeal_nc *m);
int64_t    awzeal_nc_info(const awzeal_nc *m, int which);

/* Append n tokens at current position and run the trunk. If logits != NULL, writes n_vocab logits of the last token.
 * Returns 0 on success, < 0 on error. */
int awzeal_nc_eval(awzeal_nc *m, const int32_t *ids, int n, float *logits);

/* Per-phase wall-clock accounting (ms) since last reset: 0 total 1 gdp 2 mqa 3 moe 4 dense-ffn 5 lm-head */
double awzeal_nc_prof(const awzeal_nc *m, int which);

/* Tokenizer & Mistral 5 / NemoChonk chat template API (built-in tekken-num3 GPT-2 byte-level BPE) */
int awzeal_nc_token_id(const awzeal_nc *m, const char *text);
int awzeal_nc_piece(const awzeal_nc *m, int32_t id, char *buf, int cap);
int awzeal_nc_tokenize(const awzeal_nc *m, const char *text, int text_len,
                       int add_bos, int parse_special, int32_t *out, int cap);
int awzeal_nc_format_chat(const awzeal_nc *m, const char *system_prompt,
                          const char *user_prompt, const char *reasoning_effort,
                          int32_t *out, int cap);

/* Test hook: y = W_e x for routed expert e of trunk layer il (which: 0=ffn_up_exps, 1=ffn_down_exps).
 * Applies H_128 rotation to x when required by the expert's format and LB2 flags.
 * Returns format code (LB2: 1=PTQ1_0, 2=PTQ2_0, 3=MXFP4, 4=PTQ2_A32; 39=raw ggml MXFP4), <0 on error. */
int awzeal_nc_expert_matvec(awzeal_nc *m, int il, int which, int expert, const float *x, float *y);

/* Kernel self-test (dequant vs SIMD dot parity across Q8_0/Q6_K/BF16/MXFP4/PTQ1_0/PTQ2_0/PTQ2_A32 + FWHT_128).
 * Returns 0 if all checks pass. */
int awzeal_nc_selftest(char *report, int cap);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_NEMOCHONK_H */
