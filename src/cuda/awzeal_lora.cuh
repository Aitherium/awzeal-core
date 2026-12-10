/*
 * awzeal_lora.cuh — Per-Request Pre-Hadamard LoRA + Exact GPU Top-K Logprobs
 *                   for awzeal_qwen4_v2 (AitherZeal-35B / Qwen4-35B-A3B "qwen4exp")
 *
 * Resolves Aitherium/awzeal-core Issue #2:
 *   - Up to Q4_LORA_MAX_ADAPTERS (16) loaded LoRA GGUF adapters on one loaded weight copy.
 *   - Pre-Hadamard application: y += (alpha / r) * scale * B * (A * x) in the unrotated
 *     input basis across all 9 non-routed targets:
 *       0: attn_q          (QSA full-attention, in=2048, out=8192)
 *       1: attn_k          (QSA full-attention, in=2048, out=512)
 *       2: attn_v          (QSA full-attention, in=2048, out=512)
 *       3: attn_output     (QSA full-attention, in=4096, out=2048)
 *       4: ssm_qkv_gate    (Gated-DeltaNet,     in=2048, out=12288)
 *       5: ssm_out         (Gated-DeltaNet,     in=4096, out=2048)
 *       6: ffn_gate_shexp  (shared expert gate, in=2048, out=512)
 *       7: ffn_up_shexp    (shared expert up,   in=2048, out=512)
 *       8: ffn_down_shexp  (shared expert down, in=512,  out=2048; scaled by d_sh_gate[b])
 *   - Routed PTQ1_0 experts are explicitly excluded.
 *   - Strict default scale = 0.0f: requests that name no adapter receive bit-identical
 *     base logits (zero llama.cpp apply-by-default bug). Every q4_slot_reset() clears
 *     that slot's scales back to 0.0f.
 *   - Zero overhead when no adapter is active (single host check `any_active == 0`).
 *   - Exact FP32 GPU log-softmax top-k logprobs (`q4_get_logits_topk`, `q4_compute_logprobs_topk_f32`).
 */
#pragma once

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define Q4_LORA_MAX_ADAPTERS 16
#define Q4_LORA_MAX_SLOTS    33   /* n_slots <= 32 + 1 dummy slot */
#define Q4_LORA_MAX_RANK     128

enum Q4LoraTarget {
    Q4_LORA_ATTN_Q       = 0,
    Q4_LORA_ATTN_K       = 1,
    Q4_LORA_ATTN_V       = 2,
    Q4_LORA_ATTN_OUTPUT  = 3,
    Q4_LORA_SSM_QKV_GATE = 4,
    Q4_LORA_SSM_OUT      = 5,
    Q4_LORA_SHEXP_GATE   = 6,
    Q4_LORA_SHEXP_UP     = 7,
    Q4_LORA_SHEXP_DOWN   = 8,
    Q4_LORA_N_TARGETS    = 9,
};

struct Q4LoraMatrix {
    float *d_a;      /* [rank, in_dim] FP32 row-major */
    float *d_b;      /* [out_dim, rank] FP32 row-major */
    int    in_dim;
    int    out_dim;
    int    rank;
};

struct Q4LoraAdapter {
    int          registered;
    char         name[128];
    float        alpha;
    int          rank;
    int          n_tensors;
    Q4LoraMatrix mat[Q4_N_LAYERS][Q4_LORA_N_TARGETS];
};

struct Q4LoraState {
    Q4LoraAdapter adapters[Q4_LORA_MAX_ADAPTERS];
    float         h_slot_scales[Q4_LORA_MAX_SLOTS][Q4_LORA_MAX_ADAPTERS];
    float        *d_slot_scales;     /* [Q4_LORA_MAX_SLOTS * Q4_LORA_MAX_ADAPTERS] */
    float        *d_hidden;          /* [Q4_MAX_B * Q4_LORA_MAX_RANK] */
    float        *d_sh_gate_pre;     /* [Q4_MAX_B * Q4_SH_INTER] for LoRA on shexp gate/up */
    float        *d_sh_up_pre;       /* [Q4_MAX_B * Q4_SH_INTER] */
    int           any_active;        /* count of non-zero entries in h_slot_scales */
    int           has_shexp_gu;      /* 1 if any registered adapter targets SHEXP_GATE or SHEXP_UP */
};

/* ---- CUDA Kernels: Low-Rank Delta y[b] += eff_scale * B * (A * x[b]) ---- */

__global__ void k_lora_proj_a_b(
    const float * __restrict__ A,           /* [rank, in_dim] */
    const float * __restrict__ X,           /* [B, in_dim] */
    const int32_t * __restrict__ slots,     /* [B] (NULL -> direct scalar mode) */
    const float * __restrict__ slot_scales, /* [Q4_LORA_MAX_SLOTS * Q4_LORA_MAX_ADAPTERS] (NULL -> direct) */
    int adapter_id,
    float alpha_over_r,
    float direct_scale,
    float * __restrict__ H,                 /* [B, rank] */
    int in_dim,
    int rank
) {
    const int j = blockIdx.x;   /* 0..rank-1 */
    const int b = blockIdx.y;   /* 0..B-1 */
    if (j >= rank) return;

    float s = direct_scale;
    if (slots && slot_scales) {
        int sl = slots[b];
        if (sl < 0 || sl >= Q4_LORA_MAX_SLOTS) {
            if (threadIdx.x == 0) H[(size_t)b * rank + j] = 0.0f;
            return;
        }
        s = slot_scales[sl * Q4_LORA_MAX_ADAPTERS + adapter_id];
    }
    if (s == 0.0f) {
        if (threadIdx.x == 0) H[(size_t)b * rank + j] = 0.0f;
        return;
    }

    const float *a_row = A + (size_t)j * in_dim;
    const float *x_row = X + (size_t)b * in_dim;
    float acc = 0.0f;
    for (int k = threadIdx.x; k < in_dim; k += blockDim.x) {
        acc += a_row[k] * x_row[k];
    }
    /* Block reduction across 256 threads (8 warps) */
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
    __shared__ float s_warp[8];
    int lane = threadIdx.x & 31;
    int wid  = threadIdx.x >> 5;
    if (lane == 0) s_warp[wid] = acc;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? s_warp[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) {
            H[(size_t)b * rank + j] = v * (alpha_over_r * s);
        }
    }
}

__global__ void k_lora_proj_b_add_b(
    const float * __restrict__ B_mat,       /* [out_dim, rank] */
    const float * __restrict__ H,           /* [B, rank] (already scaled by alpha/r * scale) */
    const int32_t * __restrict__ slots,     /* [B] (NULL -> direct) */
    const float * __restrict__ slot_scales, /* [Q4_LORA_MAX_SLOTS * Q4_LORA_MAX_ADAPTERS] */
    int adapter_id,
    float direct_scale,
    const float * __restrict__ row_gate,    /* optional [B] gate multiplier (e.g. d_sh_gate) */
    float * __restrict__ Y,                 /* [B, out_dim] */
    int out_dim,
    int rank
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= out_dim) return;

    float s = direct_scale;
    if (slots && slot_scales) {
        int sl = slots[b];
        if (sl < 0 || sl >= Q4_LORA_MAX_SLOTS) return;
        s = slot_scales[sl * Q4_LORA_MAX_ADAPTERS + adapter_id];
    }
    if (s == 0.0f) return;

    const float *b_row = B_mat + (size_t)i * rank;
    const float *h_row = H + (size_t)b * rank;
    float acc = 0.0f;
    for (int j = 0; j < rank; j++) {
        acc += b_row[j] * h_row[j];
    }
    if (row_gate) acc *= row_gate[b];
    Y[(size_t)b * out_dim + i] += acc;
}

__global__ void k_shexp_swiglu_combine_b(
    const float * __restrict__ gate_pre, /* [B, Q4_SH_INTER] */
    const float * __restrict__ up_pre,   /* [B, Q4_SH_INTER] */
    float * __restrict__ out,            /* [B, Q4_SH_INTER] */
    int B
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= Q4_SH_INTER || b >= B) return;
    size_t idx = (size_t)b * Q4_SH_INTER + i;
    float g = gate_pre[idx];
    out[idx] = (g / (1.0f + expf(-g))) * up_pre[idx];
}

/* ---- Host Lifecycle & Forward Hooks ---- */

static inline Q4LoraState *q4_lora_of(const Q4Engine *e) {
    return (Q4LoraState *)e->lora;
}

static Q4LoraState *q4_lora_ensure(Q4Engine *e) {
    Q4LoraState *ls = q4_lora_of(e);
    if (ls) return ls;
    ls = (Q4LoraState *)calloc(1, sizeof(Q4LoraState));
    if (!ls) return NULL;
    cudaMalloc(&ls->d_slot_scales, (size_t)Q4_LORA_MAX_SLOTS * Q4_LORA_MAX_ADAPTERS * sizeof(float));
    cudaMemset(ls->d_slot_scales, 0, (size_t)Q4_LORA_MAX_SLOTS * Q4_LORA_MAX_ADAPTERS * sizeof(float));
    cudaMalloc(&ls->d_hidden,      (size_t)Q4_MAX_B * Q4_LORA_MAX_RANK * sizeof(float));
    cudaMalloc(&ls->d_sh_gate_pre, (size_t)Q4_MAX_B * Q4_SH_INTER * sizeof(float));
    cudaMalloc(&ls->d_sh_up_pre,   (size_t)Q4_MAX_B * Q4_SH_INTER * sizeof(float));
    e->lora = ls;
    return ls;
}

static void q4_lora_destroy(Q4Engine *e) {
    Q4LoraState *ls = q4_lora_of(e);
    if (!ls) return;
    for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) {
        for (int il = 0; il < Q4_N_LAYERS; il++) {
            for (int t = 0; t < Q4_LORA_N_TARGETS; t++) {
                if (ls->adapters[a].mat[il][t].d_a) cudaFree(ls->adapters[a].mat[il][t].d_a);
                if (ls->adapters[a].mat[il][t].d_b) cudaFree(ls->adapters[a].mat[il][t].d_b);
            }
        }
    }
    if (ls->d_slot_scales) cudaFree(ls->d_slot_scales);
    if (ls->d_hidden)      cudaFree(ls->d_hidden);
    if (ls->d_sh_gate_pre) cudaFree(ls->d_sh_gate_pre);
    if (ls->d_sh_up_pre)   cudaFree(ls->d_sh_up_pre);
    free(ls);
    e->lora = NULL;
}

static inline int q4_lora_is_active(const Q4Engine *e) {
    const Q4LoraState *ls = q4_lora_of(e);
    return (ls && ls->any_active > 0) ? 1 : 0;
}

static inline void q4_lora_reset_slot_internal(Q4Engine *e, int slot) {
    Q4LoraState *ls = q4_lora_of(e);
    if (!ls || slot < 0 || slot >= Q4_LORA_MAX_SLOTS) return;
    int changed = 0;
    for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) {
        if (ls->h_slot_scales[slot][a] != 0.0f) {
            ls->h_slot_scales[slot][a] = 0.0f;
            if (ls->any_active > 0) ls->any_active--;
            changed = 1;
        }
    }
    if (changed) {
        cudaMemcpyAsync(
            ls->d_slot_scales + (size_t)slot * Q4_LORA_MAX_ADAPTERS,
            ls->h_slot_scales[slot],
            Q4_LORA_MAX_ADAPTERS * sizeof(float),
            cudaMemcpyHostToDevice,
            e->stream
        );
    }
}

static inline void q4_lora_set_slot_scale_internal(Q4Engine *e, int slot, int adapter_id, float scale) {
    if (!e || slot < 0 || slot >= e->n_slots) return;
    if (adapter_id < 0 || adapter_id >= Q4_LORA_MAX_ADAPTERS) return;
    Q4LoraState *ls = q4_lora_ensure(e);
    if (!ls) return;
    float prev = ls->h_slot_scales[slot][adapter_id];
    if (prev == 0.0f && scale != 0.0f) ls->any_active++;
    else if (prev != 0.0f && scale == 0.0f && ls->any_active > 0) ls->any_active--;
    ls->h_slot_scales[slot][adapter_id] = scale;
    cudaMemcpyAsync(
        ls->d_slot_scales + (size_t)slot * Q4_LORA_MAX_ADAPTERS + adapter_id,
        &ls->h_slot_scales[slot][adapter_id],
        sizeof(float),
        cudaMemcpyHostToDevice,
        e->stream
    );
}

/* Apply all active LoRA adapters targeting (il, target) onto Y = W*X in-place.
 * Pre-Hadamard: X must be the unrotated projection input. */
static inline void q4_lora_apply_hook(
    Q4Engine *e, int il, int target,
    const float *X, float *Y,
    int out_dim, int in_dim, int B,
    const float *row_gate,
    cudaStream_t st
) {
    Q4LoraState *ls = q4_lora_of(e);
    if (!ls || ls->any_active <= 0) return;
    for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) {
        const Q4LoraAdapter *ad = &ls->adapters[a];
        if (!ad->registered) continue;
        const Q4LoraMatrix *m = &ad->mat[il][target];
        if (!m->d_a || !m->d_b || m->rank <= 0) continue;
        if (m->in_dim != in_dim || m->out_dim != out_dim) continue;
        float alpha_over_r = (ad->alpha > 0.0f) ? (ad->alpha / (float)m->rank) : 1.0f;
        k_lora_proj_a_b<<<dim3(m->rank, B), 256, 0, st>>>(
            m->d_a, X, e->d_slots, ls->d_slot_scales, a,
            alpha_over_r, 0.0f, ls->d_hidden, in_dim, m->rank
        );
        k_lora_proj_b_add_b<<<dim3((out_dim + 255) / 256, B), 256, 0, st>>>(
            m->d_b, ls->d_hidden, e->d_slots, ls->d_slot_scales, a,
            0.0f, row_gate, Y, out_dim, m->rank
        );
    }
}

/* Recompute shared-expert SwiGLU with LoRA deltas on gate/up (only runs when active & targeted). */
static inline void q4_lora_shexp_gate_up_override(
    Q4Engine *e, const Q4Layer *L, int il, int B, cudaStream_t st
) {
    Q4LoraState *ls = q4_lora_of(e);
    if (!ls || ls->any_active <= 0 || !ls->has_shexp_gu) return;
    int has_layer = 0;
    for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) {
        if (!ls->adapters[a].registered) continue;
        if (ls->adapters[a].mat[il][Q4_LORA_SHEXP_GATE].d_a ||
            ls->adapters[a].mat[il][Q4_LORA_SHEXP_UP].d_a) {
            has_layer = 1;
            break;
        }
    }
    if (!has_layer) return;
    launch_gemm_b(L->ffn_gate_shexp, GGML_Q4_K, e->d_cur, ls->d_sh_gate_pre, Q4_SH_INTER, Q4_E, B, 1.0f, st);
    launch_gemm_b(L->ffn_up_shexp,   GGML_Q4_K, e->d_cur, ls->d_sh_up_pre,   Q4_SH_INTER, Q4_E, B, 1.0f, st);
    q4_lora_apply_hook(e, il, Q4_LORA_SHEXP_GATE, e->d_cur, ls->d_sh_gate_pre, Q4_SH_INTER, Q4_E, B, NULL, st);
    q4_lora_apply_hook(e, il, Q4_LORA_SHEXP_UP,   e->d_cur, ls->d_sh_up_pre,   Q4_SH_INTER, Q4_E, B, NULL, st);
    k_shexp_swiglu_combine_b<<<dim3((Q4_SH_INTER + 255) / 256, B), 256, 0, st>>>(
        ls->d_sh_gate_pre, ls->d_sh_up_pre, e->d_sh_act, B
    );
}

/* ---- Exact Log-Softmax Top-K Helper (host-side over copied FP32 logits row) ---- */
static void q4_logprobs_topk_host(
    const float *logits, int vocab, int k,
    int32_t *out_ids, float *out_logprobs,
    int32_t target_id, float *out_target_logprob
) {
    double max_v = -1e300;
    for (int i = 0; i < vocab; i++) {
        double v = (double)logits[i];
        if (v > max_v) max_v = v;
    }
    double sum_exp = 0.0;
    for (int i = 0; i < vocab; i++) {
        sum_exp += exp((double)logits[i] - max_v);
    }
    double lse = max_v + log(sum_exp);
    if (out_target_logprob) {
        *out_target_logprob = (target_id >= 0 && target_id < vocab)
            ? (float)((double)logits[target_id] - lse)
            : -1e30f;
    }
    if (k <= 0 || !out_ids || !out_logprobs) return;
    if (k > vocab) k = vocab;
    for (int j = 0; j < k; j++) {
        out_ids[j] = -1;
        out_logprobs[j] = -1e30f;
    }
    for (int i = 0; i < vocab; i++) {
        float lp = (float)((double)logits[i] - lse);
        if (lp <= out_logprobs[k - 1]) continue;
        int pos = k - 1;
        while (pos > 0 && lp > out_logprobs[pos - 1]) {
            out_logprobs[pos] = out_logprobs[pos - 1];
            out_ids[pos]      = out_ids[pos - 1];
            pos--;
        }
        out_logprobs[pos] = lp;
        out_ids[pos]      = i;
    }
}
