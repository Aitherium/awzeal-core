/* awzeal_dsv4_arm64.h — Native ARM64 NEON SDOT + Fused-Barrier MoE CPU Engine for awzeal.
 *
 * Targets AWS Graviton 5 bare-metal (r9g.metal-48xl / c9g.metal-48xl, 192 Neoverse-V3 cores,
 * 1.5 TiB DDR5-8800), NVIDIA DGX Spark GB10 CPU, Apple Silicon, and Android aarch64.
 * Runs AitherApex-552B (DeepSeek-V4.1-Flash Full384: PTQ1_0/TYPE_LB2_BIN + Q8_0/Q4_K/Q6_K +
 * RAM-resident Q8_0 Engram) and AitherZeal-35B natively with zero CUDA / PyTorch dependencies.
 */
#ifndef AWZEAL_DSV4_ARM64_H
#define AWZEAL_DSV4_ARM64_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AWZEAL_GGML_F32      0
#define AWZEAL_GGML_Q8_0     8
#define AWZEAL_GGML_Q4_K    12
#define AWZEAL_GGML_Q6_K    14
#define AWZEAL_GGML_BF16    30
#define AWZEAL_GGML_PTQ1_0 143
#define AWZEAL_GGML_LB2    150

#define AWZEAL_LB2_MAGIC   0x32424C41u  /* "ALB2" */
#define AWZEAL_LB2_VER_V3  3u

/* Natural-order Q8_0 activation block (4 x 32 = 128 elements) */
typedef struct {
    int8_t q[128];
    float  d[4];
} __attribute__((aligned(64))) awzeal_act_q8_t;

typedef struct {
    const char *isa;
    int         threads;
    double      ptq1_cos;
    double      q8_cos;
    double      q4k_cos;
    double      q6k_cos;
    int         lb2_ok;
} awzeal_arm64_parity_t;

typedef struct {
    double stream_gbps;
    double apex_552b_tok_s;
    double apex_552b_ms_tok;
    double apex_552b_eff_gbps;
    double apex_552b_engram_ms;
    double zeal_35b_tok_s;
    double zeal_35b_ms_tok;
    double zeal_35b_eff_gbps;
} awzeal_arm64_bench_t;

/* Query active SIMD ISA string ("aarch64-neon-sdot" or "portable-scalar") and max threads */
const char *awzeal_arm64_isa_name(void);
int         awzeal_arm64_max_threads(void);

/* Quantize float32 activation vector (K divisible by 128) into natural-order Q8_0 blocks */
void awzeal_arm64_quantize_act_q8(const float *x, int K, awzeal_act_q8_t *out);

/* Resolve a routed expert's PTQ1_0 weight pointer directly inside a TYPE_LB2_BIN v3 tensor.
 * Returns NULL if the expert is not stored in the hot PTQ1_0 dense pool. */
const uint8_t *awzeal_arm64_lb2_expert_ptq1(const uint8_t *lb2_blob, size_t blob_bytes,
                                            int expert_id, int *out_n_out, int *out_n_in);

/* Single-matrix 4-row-tiled matvec primitives (OpenMP parallel across rows) */
void awzeal_arm64_matvec_ptq1(const uint8_t *W, const awzeal_act_q8_t *xq, float *y, int M, int K);
void awzeal_arm64_matvec_q8_0(const uint8_t *W, const awzeal_act_q8_t *xq, float *y, int M, int K);
void awzeal_arm64_matvec_q4_k(const uint8_t *W, const float *x, float *y, int M, int K);
void awzeal_arm64_matvec_q6_k(const uint8_t *W, const float *x, float *y, int M, int K);
void awzeal_arm64_matvec_bf16(const uint16_t *W, const float *x, float *y, int M, int K);

/* Fused-barrier MoE layer: runs k_active routed PTQ1_0 experts (gate+up -> SwiGLU -> down)
 * AND optional Q8_0 MLA/shared trunk inside ONE OpenMP parallel team (2 barriers total). */
void awzeal_arm64_moe_layer_fused(
    int k_active,
    const uint8_t * const *w_gate,   /* [k_active], each [inter x hidden] PTQ1_0 */
    const uint8_t * const *w_up,     /* [k_active], each [inter x hidden] PTQ1_0 */
    const uint8_t * const *w_down,   /* [k_active], each [hidden x inter] PTQ1_0 */
    const float *expert_weights,     /* [k_active] router probabilities */
    const awzeal_act_q8_t *x_q8,     /* [hidden / 128] */
    int hidden,
    int inter,
    float *scratch_gate,             /* [k_active * inter] */
    float *scratch_up,               /* [k_active * inter] */
    awzeal_act_q8_t *scratch_mid_q8, /* [k_active * (inter / 128)] */
    float *out_moe,                  /* [hidden] */
    const uint8_t *w_trunk_q8,       /* optional [trunk_M x hidden] Q8_0, or NULL */
    int trunk_M,
    float *out_trunk                 /* [trunk_M], or NULL */
);

/* RAM-resident Q8_0 Engram gather: dequantizes n_rows of dim (e.g. 256) from engram table */
void awzeal_arm64_engram_gather_q8(const uint8_t *table_q8, const uint64_t *row_ids,
                                   int n_rows, int dim, float *out_f32);

/* Self-contained bit-exact parity check (PTQ1_0, Q8_0, Q4_K, Q6_K, TYPE_LB2_BIN v3) */
int awzeal_arm64_verify_parity(awzeal_arm64_parity_t *out);

/* Full real-silicon roofline benchmark (STREAM + fused AitherApex-552B + fused AitherZeal-35B) */
int awzeal_arm64_run_bench(int stream_gib, int pool_gib, int tokens_552b, int tokens_35b,
                           awzeal_arm64_bench_t *out);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_DSV4_ARM64_H */
