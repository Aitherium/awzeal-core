/* bonsai.h -- freestanding Bonsai engine: qwen35 (Ternary Bonsai 2 27B / 4B, Hadamard), qwen3
 * dense (Bonsai 1.7B / 4B), and mistral3 dense (AitherCore-14B / Ministral-3 with llama_4_scaling
 * + YaRN); PQ2_0/Q2_0/PTQ1_0/Q1_0/PTQ2_A32/Q4_K/Q6_K/Q8_0 weights plus pre-Hadamard LoRA overlays.
 *
 * One process-wide engine instance. Every entry point is SysV x86-64; the
 * ZealOS glue (glue2.asm) wraps them in the HolyC ABI. No libc: the engine
 * only touches the model bytes and the arena the caller hands to bz_init.
 *
 * Model memory: either a contiguous GGUF image (starts with "GGUF") or a
 * part table (starts with "BZPARTS1"), which lets a loader keep a GGUF split
 * at tensor boundaries in separately allocated chunks:
 *   u8 magic[8] = "BZPARTS1"; u64 n; struct { u64 ptr; u64 len; } part[n];
 * Part i holds file bytes [sum(len[0..i-1]), +len[i]); part 0 holds the
 * whole GGUF header; no tensor may straddle two parts (split_gguf.py).
 */
#ifndef BONSAI_H
#define BONSAI_H
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define BZ_TMAX 32               /* tokens per CPU batched forward pass (stack buffers) */
#define BZ_GPU_TMAX 256          /* tokens per GPU-resident prefill chunk (matches AWZEAL_PREFILL_TMAX) */

int64_t bz_init(const uint8_t *model, uint64_t size, uint8_t *arena, uint64_t arena_size, int64_t ctx);
void    bz_set_gpu_only_kv(int on);                       /* skip CPU FP16 KV alloc when GPU-resident TurboQuant KV is used */
void    bz_set_kv_quant(int mode);                        /* CPU AitherKVCache format: 0=fp16 (default), 1=tq2 (1.58-bit Hadamard TurboQuant) */
int     bz_get_kv_quant(void);                            /* effective CPU KV format after bz_init: 0=fp16, 1=tq2 */
int64_t bz_begin(const uint8_t *prompt, int64_t think);   /* chat turn + prefill -> n_prompt (<0 error) */
int64_t bz_next(uint8_t *buf, int64_t cap);               /* pending token bytes, then one decode step; -1 = done */
int64_t bz_end(void);                                     /* close the turn (<|im_end|>\n) -> ctx pos */
int64_t bz_reset(void);                                   /* forget the conversation */
int64_t bz_stat(int64_t which);                           /* 0 pos 1 ctx 2 arena used 3 vocab 4 n_gen 5 last token 6 arena needed 7 ctx_train 8 n_attn 9 n_head_kv 10 head_dim 11 kv_quant 12 yarn 13 n_rec; 100+n max tokens */
int64_t bz_threads(int64_t n);                            /* cores per matmul (caller + n-1 workers) */
int64_t bz_worker(int64_t tid);                           /* worker loop for CPU tid; returns after ~20 ms idle */

/* lower-level entry points (parity harness) */
int64_t bz_tokenize(const uint8_t *text, int64_t len, int32_t *out, int64_t cap);  /* raw text, no specials */
int64_t bz_chat_ids(const uint8_t *prompt, int64_t think, int32_t *out, int64_t cap);
float  *bz_eval(const int32_t *ids, int64_t n, int64_t pos, int64_t want_logits);   /* logits of the last id */
int64_t bz_eval_batch_argmax(const int32_t *ids, int64_t n, int64_t pos, int32_t *out_ids); /* speculative verify: argmax per token */
int64_t bz_embed_ids(const int32_t *ids, int64_t n, float *out_x); /* embed n token IDs into out_x[n * n_embd], returns n_embd */
int64_t bz_embed_mm_step(const int32_t *ids, const float *ext_emb, const int32_t *ext_row_ids,
                         int64_t n, float *out_x);
float  *bz_eval_emb(const float *x_in, int64_t n, int64_t pos, int64_t want_logits);
float  *bz_eval_mm(const int32_t *ids, const float *ext_emb, const int32_t *ext_row_ids,
                   int64_t n, int64_t pos, int64_t want_logits);
void    bz_set_rope_delta(int64_t rope_delta);
float  *bz_eval_mm_ex(const int32_t *ids, const float *ext_emb, const int32_t *ext_row_ids,
                      const int32_t *pos_thw_flat, int64_t rope_delta,
                      int64_t n, int64_t pos, int64_t want_logits);
int64_t bz_eval_subset(const int32_t *ids, int64_t n, int64_t pos,
                       const int32_t *cand_ids, int64_t n_cand, float *out_scores); /* score N candidate tokens only */
int64_t bz_argmax(const float *logits);
int64_t bz_piece(int64_t id, uint8_t *buf, int64_t cap);
int64_t bz_token_id(const char *text);                    /* exact vocab lookup, -1 if absent */

/* cooperative CPU+GPU row-split & RAM-to-SSD tiering hooks (decoupled from nvcore) */
typedef int (*bz_gpu_matmul_fn)(void *ctx, const void *w_data, uint32_t w_type,
                                uint32_t M, uint32_t K, uint32_t r0, uint32_t r1,
                                const uint32_t *act_d, const int8_t *act_qs,
                                uint32_t T, float *out, uint32_t ostride);

typedef struct {
    const uint8_t *data;
    int64_t ne0, ne1;
    uint32_t type;
    int folded;
} bz_wt_desc_t;

typedef struct {
    int rec, slot;
    const float *attn_norm, *post_norm;
    bz_wt_desc_t wq, wk, wv, wo;
    const float *q_norm, *k_norm;
    bz_wt_desc_t wqkv, wgate, wout;
    const float *alpha, *beta, *conv, *dt, *ssm_a, *ssm_norm;
    bz_wt_desc_t fgate, fup, fdown;
} bz_layer_desc_t;

typedef struct {
    int64_t n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, n_rot;
    int64_t conv_k, d_state, n_group, dt_rank, d_inner;
    int64_t n_attn, n_rec, key_dim, conv_ch, v_dim, n_vocab, ctx;
    float rope_base, eps;
    int gdn_grouped, dense, yarn;
    int64_t had_block, n_sign;
    const float *sign[8];
    int64_t sign_w[8];
    float y_fs, y_ext, y_attn, y_corr0, y_corr1, y_mscale;
    bz_wt_desc_t output;
    const float *out_norm;
    bz_layer_desc_t L[64];
    int32_t rope_sections[4];
    /* Mistral 3 / AitherCore-14B extensions (appended for ABI compatibility) */
    int mistral3;
    float llama4_beta;
    int64_t llama4_orig_ctx;
} bz_model_desc_t;

int bz_fill_model_desc(bz_model_desc_t *out);

/* Pre-Hadamard LoRA overlay API (unrotated input basis; dense GQA + FFN targets) */
#define BZ_LORA_MAX_ADAPTERS 8
enum bz_lora_target {
    BZ_LORA_ATTN_Q      = 0,
    BZ_LORA_ATTN_K      = 1,
    BZ_LORA_ATTN_V      = 2,
    BZ_LORA_ATTN_OUTPUT = 3,
    BZ_LORA_SSM_OUT     = 5,
    BZ_LORA_FFN_GATE    = 6,
    BZ_LORA_FFN_UP      = 7,
    BZ_LORA_FFN_DOWN    = 8,
    BZ_LORA_ATTN_QKV    = 9,
    BZ_LORA_ATTN_GATE   = 10,
    BZ_LORA_N_TARGETS   = 11
};
int  bz_lora_register(int adapter_id, float alpha, int rank);
int  bz_lora_set_tensor(int adapter_id, int layer, int target,
                        const float *a, const float *b,
                        int in_dim, int out_dim, int rank);
int  bz_lora_set_scale(int adapter_id, float scale);
int  bz_lora_unregister(int adapter_id);
int  bz_lora_max_adapters(void);
void bz_lora_clear_all(void);

typedef int (*bz_gpu_matmul_subset_fn)(void *ctx, const void *w_data, uint32_t w_type,
                                       uint32_t M, uint32_t K,
                                       const int32_t *cand_ids, uint32_t n_cand,
                                       const uint32_t *act_d, const int8_t *act_qs,
                                       float *out_scores);

typedef int (*bz_gpu_forward_fn)(void *ctx, const float *x_in, int64_t T, int64_t pos,
                                 int want_logits, float *logits_out,
                                 const int32_t *cand_ids, int64_t n_cand, float *cand_scores);

typedef void (*bz_gpu_reset_fn)(void *ctx);

typedef int32_t (*bz_gpu_forward_argmax_fn)(void *ctx, const float *x_in, int64_t T, int64_t pos);

typedef struct {
    void *ctx;
    uint32_t (*split_rows)(void *ctx, uint32_t total_rows);
    bz_gpu_matmul_fn matmul_submit;
    int  (*matmul_sync)(void *ctx, uint64_t *out_gpu_us);
    void (*report_timing)(void *ctx, uint64_t gpu_us, uint64_t cpu_us);
    uint32_t gpu_permille;
    uint32_t gpu_chunk;
    bz_gpu_matmul_subset_fn matmul_subset;
    bz_gpu_forward_fn gpu_forward;
    bz_gpu_reset_fn gpu_reset;
    bz_gpu_forward_argmax_fn gpu_forward_argmax;
} bz_gpu_hooks_t;

void bonsai_set_gpu_hooks(const bz_gpu_hooks_t *hooks);
void bz_set_gpu_hooks(const bz_gpu_hooks_t *hooks);

typedef struct {
    void *ctx;
    int (*acquire_layer)(void *ctx, uint32_t layer_id, const void **out_data);
    int (*release_layer)(void *ctx, uint32_t layer_id);
    int (*prefetch_layer)(void *ctx, uint32_t layer_id);
} bz_tier_hooks_t;

void bonsai_set_tier_hooks(const bz_tier_hooks_t *hooks);

/* Audio & vision multimodal projector ABI (implemented by CUDA / Vulkan / Portable backends) */
int     bz_whisper_load_encoder(const char *gguf_path);
int     bz_audioproj_load(const char *gguf_path);
void    bz_audioproj_free(void);
int     bz_audioproj_ready(void);
size_t  bz_audioproj_vram_bytes(void);
int     bz_audioproj_dims(int *out_n_mels, int *out_downsample, int *out_d_in, int *out_d_hidden, int *out_d_out);
int     bz_audioproj_encode_mel(const float *mel_f32, int n_mels, int n_frames,
                                float *out_embd_f32, int *out_n_toks);

int     bz_mmproj_load(const char *gguf_path);
void    bz_mmproj_free(void);
int     bz_mmproj_ready(void);
int     bz_mmproj_is_pixtral(void);
size_t  bz_mmproj_vram_bytes(void);
int     bz_mmproj_dims(int *out_patch, int *out_merge, int *out_proj_dim, int *out_img_size,
                       float *out_mean3, float *out_std3);
int     bz_mmproj_encode_rgb(const float *rgb_chw, int width, int height,
                             float *out_embd_f32, int *out_nx, int *out_ny);

/* Versioned C ABI contract verified at dlopen by zeal-ffi (#044) */
#define BZ_ABI_VERSION 1
int     bz_abi_version(void);
int     bz_abi_struct_sizes(size_t *out_wt, size_t *out_layer,
                            size_t *out_model, size_t *out_gpu_hooks);

#ifdef __cplusplus
}
#endif

#endif
