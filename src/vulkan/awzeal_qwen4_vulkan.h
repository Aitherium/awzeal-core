/* SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * awzeal_qwen4_vulkan.h -- Zero-SDK pure-C Vulkan 1.1+ MoE backend for AitherZeal-35B / Qwen4-35B-A3B.
 */
#ifndef AWZEAL_QWEN4_VULKAN_H
#define AWZEAL_QWEN4_VULKAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define AWZEAL_VK_TYPE_F32    0u
#define AWZEAL_VK_TYPE_F16    1u
#define AWZEAL_VK_TYPE_Q5_0   6u
#define AWZEAL_VK_TYPE_Q5_1   7u
#define AWZEAL_VK_TYPE_Q8_0   8u
#define AWZEAL_VK_TYPE_IQ4_NL 20u
#define AWZEAL_VK_TYPE_BF16   30u
#define AWZEAL_VK_TYPE_PQ2_0  142u
#define AWZEAL_VK_TYPE_PTQ1_0 143u

#define AWZEAL_VK_PLE_HEADS   16
#define AWZEAL_VK_PLE_HDIM    128
#define AWZEAL_VK_PLE_DIM     (AWZEAL_VK_PLE_HEADS * AWZEAL_VK_PLE_HDIM)

/* Initialize Vulkan 1.1+ MoE compute runtime (dlopens libvulkan.so.1; 0 on success). */
int         awzeal_vk_moe_init(void);
void        awzeal_vk_moe_shutdown(void);
const char *awzeal_vk_moe_device_name(void);

/* Exact top-k softmax router with EMNLP 2026 Eq. 4 rescaling (denom = sum(top_{base_k}(p))).
 * - x:           [B, H] f32 input hidden states
 * - w_router:    [n_exp, H] f32 router weights
 * - w_sh_gate:   optional [H] f32 shared-expert sigmoid gate weights (may be NULL)
 * - topk_ids:    [B, top_k] i32 output expert indices
 * - topk_w:      [B, top_k] f32 output routing weights
 * - sh_gate_out: optional [B] f32 sigmoid shared-expert scales (may be NULL)
 */
int awzeal_vk_moe_route_f32(
    const float   *x,
    const float   *w_router,
    const float   *w_sh_gate,
    int            B,
    int            H,
    int            n_exp,
    int            top_k,
    int            base_k,
    int            eq4_rescale,
    int32_t       *topk_ids,
    float         *topk_w,
    float         *sh_gate_out
);

/* Fused Vulkan MoE forward: Gate+Up+SwiGLU -> Q8_0 intermediate -> Weighted Down-Projection.
 * Supports PTQ1_0 (143), PQ2_0 (142), and Q8_0 (8) expert weight tensors [n_exp, M, K_packed].
 * When accumulate != 0, adds output into existing y_out[B, H] buffer.
 */
int awzeal_vk_moe_forward(
    const float   *x,
    int            B,
    int            H,
    int            inter,
    int            n_exp,
    int            top_k,
    uint32_t       w_type,
    const int32_t *topk_ids,
    const float   *topk_w,
    const void    *w_gate_exps,
    const void    *w_up_exps,
    const void    *w_down_exps,
    float         *y_out,
    int            accumulate
);

/* Full Qwen4-35B-A3B MoE layer: routed experts + fused shared expert (arbitrary weight types). */
int awzeal_vk_moe_forward_with_shared(
    const float   *x,
    int            B,
    int            H,
    int            inter,
    int            n_exp,
    int            top_k,
    uint32_t       exp_w_type,
    const int32_t *topk_ids,
    const float   *topk_w,
    const void    *w_gate_exps,
    const void    *w_up_exps,
    const void    *w_down_exps,
    uint32_t       sh_w_type,
    int            sh_inter,
    const float   *sh_gate_scale,
    const void    *w_sh_gate,
    const void    *w_sh_up,
    const void    *w_sh_down,
    float         *y_out
);

/* Multi-layer Vulkan Command-Buffer Graph (Vulkan equivalent of CUDA Graphs):
 * Records `n_layers` full MoE layers (each = routed + shared expert + GPU Q8 quant)
 * into ONE VkCommandBuffer and submits ONCE with a single fence wait.
 * `layer_idx % n_weight_sets` selects from the weight set array (pass n_weight_sets=n_layers
 * for distinct layers, or n_weight_sets=1 to benchmark a 40-layer chained GPU graph).
 */
int awzeal_vk_moe_forward_graph(
    const float   *x,
    int            B,
    int            H,
    int            inter,
    int            n_exp,
    int            top_k,
    uint32_t       exp_w_type,
    const int32_t *topk_ids,
    const float   *topk_w,
    const void *const *w_gate_layers,
    const void *const *w_up_layers,
    const void *const *w_down_layers,
    uint32_t       sh_w_type,
    int            sh_inter,
    const float   *sh_gate_scale,
    const void *const *w_sh_gate_layers,
    const void *const *w_sh_up_layers,
    const void *const *w_sh_down_layers,
    int            n_weight_sets,
    int            n_layers,
    float         *y_out
);

/* Telemetry counters (cache hits/misses, dispatches, uploaded bytes). */
void awzeal_vk_moe_stats(uint64_t *dispatches, uint64_t *cache_hits, uint64_t *cache_misses, uint64_t *uploaded_bytes);

/* Multi-dtype PLE / Engram table API (bit-exact parity with libawzeal_qwen4_v2.so ABI).
 * Supports Q5_0 (6, 88 B/row, default), Q5_1 (7, 96 B), Q8_0 (8, 136 B),
 * IQ4_NL (20, 72 B), BF16 (30, 256 B), F16 (1, 256 B), and F32 (0, 512 B).
 */
int    q4_set_ple_type(void *handle, int ple_type);
int    q4_get_ple_type(void *handle);
size_t q4_ple_row_bytes(int ple_type);
int    q4_dequant_ple_test(const void *ple_mmap, int ple_type, const int32_t *row_ids_flat, int B, float *out_flat);
int    awzeal_vk_ple_gather_batch(const void *ple_mmap, int ple_type, const int32_t *row_ids_flat, int B, float *out_flat);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_QWEN4_VULKAN_H */
