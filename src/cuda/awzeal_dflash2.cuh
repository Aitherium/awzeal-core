/* awzeal_dflash2.cuh — Clean-Room Pure-CUDA DFlash2 Parallel Block-Diffusion Speculative Drafter
 * for AitherZeal-35B / Qwen4-35B-A3B (`RadixArk/Qwen4-35B-A3B-Dflash2`, Apache-2.0).
 *
 * Zero-libc / zero-PyTorch CUDA header included into `awzeal_qwen4_v2.cu` right after `awzeal_mtp.cuh`.
 *
 * Architecture (`DFlash2DraftModel`, 395.16M params, 81 BF16 tensors = 790.3 MB, or ~440 MB with on-load Q8_0):
 *   1. Target 5-layer hidden-state tap (`il in {20, 24, 28, 32, 36}`, post-attn_hyper_connection `e->d_cur`):
 *        ctx_proj = RMSNorm(fc @ concat(h_20, h_24, h_28, h_32, h_36), hidden_norm)   [n, 2048]
 *        For each draft layer l = 0..4:
 *          k_ctx = RoPE_128(RMSNorm_head(k_proj[l] @ ctx_proj, k_norm[l]), pos) -> BF16 ring[slot][l]
 *          v_ctx = v_proj[l] @ ctx_proj                                          -> BF16 ring[slot][l]
 *      Sliding window = 2048 tokens (ring_cap = 2064, 10.57 MiB/slot). Only verified rows enter the ring,
 *      so draft rejection requires ZERO draft-KV rollback!
 *   2. Parallel 1-shot block proposal (`B = block_size`, default 8 = 1 anchor + 7 proposals):
 *        h = tok_embd([anchor, mask_tok, ..., mask_tok])         (reuses target `e->tok_embd`, 0 B dup)
 *        For l = 0..4:
 *          xn   = RMSNorm(h, input_layernorm[l])
 *          dyn  = attn_conv.kernel_projection[l] @ xn
 *          xc   = GroupedDynConv2(xn, attn_conv.base_kernel[l], dyn, stage=0, group=16)
 *          Q,K,V = q/k/v_proj[l] @ xc;  Q,K = RoPE_128(RMSNorm_head(Q/K), ctx_pos + r)
 *          att  = SlidingWindowGQA(Q, [ring_KV ; block_KV], window=2048, is_causal)
 *          h   += GroupedDynConv2(o_proj[l] @ att, attn_conv.base_kernel[l], dyn, stage=1, group=16)
 *          xn   = RMSNorm(h, post_attention_layernorm[l])
 *          dyn  = mlp_conv.kernel_projection[l] @ xn
 *          xc   = GroupedDynConv2(xn, mlp_conv.base_kernel[l], dyn, stage=0, group=16)
 *          mid  = silu(gate_proj[l] @ xc) * (up_proj[l] @ xc)
 *          h   += GroupedDynConv2(down_proj[l] @ mid, mlp_conv.base_kernel[l], dyn, stage=1, group=16)
 *   3. Proposal Head + Exact Top-16 + Rank-256 Bilinear Candidate Selector on rows [1..B-1] (`P = B - 1`):
 *        h_out  = RMSNorm(h[1..B-1], norm)
 *        logits = target_lm_head @ h_out                         (reuses target `e->output_w` + `e->d_logits`)
 *        h_sel  = candidate_selector.hidden_projection @ h_out   [P, 256]
 *        (top_vals, top_ids, tail_lse) = ExactTop16_LSE(logits)  [P, 16]
 *        Sequentially for pos = 0..P-1 (prev = anchor):
 *          score[k] = top_vals[pos, k] + dot(pred_cb[prev] * h_sel[pos], succ_cb[top_ids[pos, k]])
 *          out_toks[1 + pos] = top_ids[pos, argmax(score)]
 *          out_confs[pos]    = softmax_prob(max(score) | top-16 + tail_lse)  (feeds DCut)
 *   4. Whole `propose` executes inside ONE captured CUDA Graph per block size `B in 2..16`.
 */
#pragma once

#define DF2_H            2048
#define DF2_I            6144
#define DF2_HQ           16
#define DF2_HKV          2
#define DF2_HD           128
#define DF2_Q_DIM        (DF2_HQ * DF2_HD)     /* 2048 */
#define DF2_KV_DIM       (DF2_HKV * DF2_HD)    /* 256  */
#define DF2_NL           5
#define DF2_NCAP         5
#define DF2_FC_IN        (DF2_NCAP * DF2_H)    /* 10240 */
#define DF2_CONV_G       16
#define DF2_CONV_GROUPS  (DF2_H / DF2_CONV_G)  /* 128  */
#define DF2_CONV_TAPS    2
#define DF2_CONV_PROJ    (2 * DF2_CONV_TAPS * DF2_CONV_GROUPS) /* 512 */
#define DF2_SEL_RANK     256
#define DF2_SEL_TOPK     16
#define DF2_MAX_B        Q4_MAX_B
#define DF2_WIN          2048
#define DF2_RING_CAP     (DF2_WIN + DF2_MAX_B) /* 2064 */
#define DF2_TOPK_SHARDS  128
#define DF2_DEF_MASK_TOK 248077
#define DF2_EPS          1e-6f
#define DF2_ROPE_THETA   10000000.0

/* 16-byte-aligned split-array quantized matrix (Q8_0: bits=8, Q4_0: bits=4) for 128-bit coalesced loads */
struct DF2QuantMat {
    uint8_t  *qs;     /* Q8_0: [M, K] signed int8; Q4_0: [M, K/2] packed unsigned nibbles (val+8) */
    uint16_t *scales; /* [M, K/32] FP16 per-32 symmetric scale */
    int       bits;   /* 8 or 4 */
};

static __device__ __forceinline__ uint16_t df2_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    uint32_t rounding_bias = 0x7FFFu + ((u >> 16) & 1u);
    return (uint16_t)((u + rounding_bias) >> 16);
}

struct DF2Layer {
    uint16_t *input_layernorm;       /* [2048] BF16 */
    uint16_t *post_attention_ln;     /* [2048] BF16 */
    uint16_t *attn_conv_base;        /* [2, 2, 2048] BF16 */
    uint16_t *attn_conv_proj;        /* [512, 2048] BF16 */
    uint16_t *mlp_conv_base;         /* [2, 2, 2048] BF16 */
    uint16_t *mlp_conv_proj;         /* [512, 2048] BF16 */
    uint16_t *q_proj;                /* [2048, 2048] BF16 */
    uint16_t *k_proj;                /* [256, 2048] BF16 */
    uint16_t *v_proj;                /* [256, 2048] BF16 */
    uint16_t *o_proj;                /* [2048, 2048] BF16 */
    uint16_t *q_norm;                /* [128] BF16 */
    uint16_t *k_norm;                /* [128] BF16 */
    uint16_t *gate_proj;             /* [6144, 2048] BF16 */
    uint16_t *up_proj;               /* [6144, 2048] BF16 */
    uint16_t *down_proj;             /* [2048, 6144] BF16 */

    /* Optional on-load vectorized Q8_0 (quant_mode==1) or Q4_0 (quant_mode==2) projections */
    DF2QuantMat q_proj_q;
    DF2QuantMat k_proj_q;
    DF2QuantMat v_proj_q;
    DF2QuantMat o_proj_q;
    DF2QuantMat gate_proj_q;
    DF2QuantMat up_proj_q;
    DF2QuantMat down_proj_q;
};

struct DF2SlotHost {
    int ctx_pos;
    int win_start;
};

struct DFlash2Ctx {
    Q4Engine *e;
    int mask_token_id;
    int is_causal;
    int quant_mode;     /* 0 = exact BF16, 1 = aligned Q8_0, 2 = aligned Q4_0 */
    int ready;
    int capture_enabled; /* 1 when speculative decoding is active (AWZEAL_DFLASH2_CAPTURE=1 or q4_df2_propose/set_capture) */
    int n_loaded;
    size_t weight_bytes;

    /* Global draft weights */
    uint16_t *fc_w;                  /* [2048, 10240] BF16 */
    DF2QuantMat fc_q;                /* optional aligned Q8_0 / Q4_0 */
    uint16_t *hidden_norm;           /* [2048] BF16 */
    uint16_t *norm;                  /* [2048] BF16 */
    uint16_t *sel_hidden_proj;       /* [256, 2048] BF16 */
    uint16_t *sel_pred_cb;           /* [248320, 256] BF16 */
    uint16_t *sel_succ_cb;           /* [248320, 256] BF16 */
    DF2Layer  L[DF2_NL];

    /* Precomputed RoPE inverse frequencies (FP64 -> FP32) [64] */
    float *d_rope_inv;

    /* Per-slot sliding-window BF16 KV rings: [n_slots, DF2_NL, DF2_RING_CAP, DF2_KV_DIM] */
    uint16_t *d_k_ring;
    uint16_t *d_v_ring;
    size_t    ring_slot_stride;      /* DF2_NL * DF2_RING_CAP * DF2_KV_DIM */
    size_t    ring_layer_stride;     /* DF2_RING_CAP * DF2_KV_DIM */
    DF2SlotHost *slots;

    /* Prefix-KV DFlash2 ring snapshots (up to 64 entries, lazily allocated 10.08 MiB/entry on save) */
    uint16_t   *d_pkv_k[64];
    uint16_t   *d_pkv_v[64];
    DF2SlotHost pkv_slots[64];
    int         pkv_valid[64];

    /* Scratch activations (sized for DF2_MAX_B = 16) */
    float    *d_ctx_proj;            /* [DF2_MAX_B, 2048] */
    float    *d_h;                   /* [DF2_MAX_B, 2048] */
    float    *d_norm;                /* [DF2_MAX_B, 2048] */
    float    *d_conv_dyn;            /* [DF2_MAX_B, 512] */
    float    *d_conv_x;              /* [DF2_MAX_B, 2048] */
    float    *d_q;                   /* [DF2_MAX_B, 2048] */
    float    *d_k;                   /* [DF2_MAX_B, 256] */
    float    *d_v;                   /* [DF2_MAX_B, 256] */
    float    *d_att;                 /* [DF2_MAX_B, 2048] */
    float    *d_proj;                /* [DF2_MAX_B, 2048] */
    float    *d_gate;                /* [DF2_MAX_B, 6144] */
    float    *d_up;                  /* [DF2_MAX_B, 6144] */
    float    *d_hsel;                /* [DF2_MAX_B, 256] */

    /* Exact Top-16 + tail LSE scratch */
    float    *d_part_vals;           /* [DF2_MAX_B, DF2_TOPK_SHARDS * DF2_SEL_TOPK] */
    uint32_t *d_part_ids;            /* [DF2_MAX_B, DF2_TOPK_SHARDS * DF2_SEL_TOPK] */
    float    *d_part_stats;          /* [DF2_MAX_B, DF2_TOPK_SHARDS * 2] (max, sum) */
    float    *d_top_vals;            /* [DF2_MAX_B, DF2_SEL_TOPK] */
    uint32_t *d_top_ids;             /* [DF2_MAX_B, DF2_SEL_TOPK] */
    float    *d_tail_lse;            /* [DF2_MAX_B] */

    /* Dynamic metadata + outputs for CUDA Graph capture */
    int32_t  *d_meta;                /* [4]: slot, ctx_pos, win_start, anchor_tok */
    int32_t  *d_out_toks;            /* [DF2_MAX_B] */
    float    *d_out_confs;           /* [DF2_MAX_B] */
    int32_t  *h_meta;
    int32_t  *h_out_toks;
    float    *h_out_confs;

    /* Captured CUDA Graphs per block_size B in [2..DF2_MAX_B] */
    cudaGraph_t     graph[DF2_MAX_B + 1];
    cudaGraphExec_t gexec[DF2_MAX_B + 1];
    int             gready[DF2_MAX_B + 1];
    int             gtried[DF2_MAX_B + 1];
};

/* ================================== Pure-CUDA Kernels ================================== */

__global__ void k_df2_scatter_cap(
    const float * __restrict__ src_cur, /* [B, DF2_H] */
    float * __restrict__ dst_cap,       /* [B, DF2_NCAP * DF2_H] */
    int cap_idx
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i < DF2_H) {
        dst_cap[(size_t)b * DF2_FC_IN + (size_t)cap_idx * DF2_H + i] = src_cur[(size_t)b * DF2_H + i];
    }
}

/* Single-stream token embedding lookup (reuses target e->tok_embd Q4_K / BF16) for [anchor, mask, ..., mask]. */
__global__ void k_df2_embed_q4k_dyn(
    const block_q4_K * __restrict__ tok_embd,
    const int32_t * __restrict__ d_meta,
    int32_t mask_tok,
    float * __restrict__ out_h /* [B, DF2_H] */
) {
    const int tid = threadIdx.x; /* 0..255 */
    const int bi  = blockIdx.x;  /* 0..7 (2048 / 256) */
    const int b   = blockIdx.y;  /* 0..B-1 */
    const int raw_tok = (b == 0) ? d_meta[3] : mask_tok;
    const int tok = (raw_tok >= 0 && raw_tok < Q4_VOCAB) ? raw_tok : (Q4_VOCAB - 1);
    const block_q4_K *blk = tok_embd + (size_t)tok * (DF2_H >> 8) + bi;
    const float d   = d_fp16(__ldg(&blk->d));
    const float min = d_fp16(__ldg(&blk->dmin));
    const int g    = tid >> 6;
    const int in_g = tid & 63;
    const int sub  = (in_g < 32) ? 0 : 1;
    const int l    = in_g & 31;
    uint8_t sc, m;
    get_scale_min_k4(g * 2 + sub, blk->scales, sc, m);
    const uint8_t qv = __ldg(&blk->qs[g * 32 + l]);
    const int q = (sub == 0) ? (qv & 0x0F) : (qv >> 4);
    const float val = (d * (float)sc) * (float)q - (min * (float)m);
    out_h[(size_t)b * DF2_H + (bi << 8) + tid] = val;
}

__global__ void k_df2_embed_bf16_dyn(
    const uint16_t * __restrict__ tok_embd,
    const int32_t * __restrict__ d_meta,
    int32_t mask_tok,
    float * __restrict__ out_h
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i >= DF2_H) return;
    const int raw_tok = (b == 0) ? d_meta[3] : mask_tok;
    const int tok = (raw_tok >= 0 && raw_tok < Q4_VOCAB) ? raw_tok : (Q4_VOCAB - 1);
    out_h[(size_t)b * DF2_H + i] = d_bf16(__ldg(&tok_embd[(size_t)tok * DF2_H + i]));
}

__global__ void k_df2_embed_q4k_explicit(
    const block_q4_K * __restrict__ tok_embd,
    const int32_t * __restrict__ d_toks,
    float * __restrict__ out_h
) {
    const int tid = threadIdx.x;
    const int bi  = blockIdx.x;
    const int b   = blockIdx.y;
    const int tok = d_toks[b];
    const block_q4_K *blk = tok_embd + (size_t)tok * (DF2_H >> 8) + bi;
    const float d   = d_fp16(__ldg(&blk->d));
    const float min = d_fp16(__ldg(&blk->dmin));
    const int g    = tid >> 6;
    const int in_g = tid & 63;
    const int sub  = (in_g < 32) ? 0 : 1;
    const int l    = in_g & 31;
    uint8_t sc, m;
    get_scale_min_k4(g * 2 + sub, blk->scales, sc, m);
    const uint8_t qv = __ldg(&blk->qs[g * 32 + l]);
    const int q = (sub == 0) ? (qv & 0x0F) : (qv >> 4);
    out_h[(size_t)b * DF2_H + (bi << 8) + tid] = (d * (float)sc) * (float)q - (min * (float)m);
}

/* Vectorized RMSNorm with BF16 weight over [B, DF2_H] */
__global__ void k_df2_rmsnorm_bf16_b(
    const float * __restrict__ x,
    const uint16_t * __restrict__ w,
    float * __restrict__ y,
    float eps
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x; /* 0..255 */
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const float *xb = x + (size_t)b * DF2_H;
    float *yb = y + (size_t)b * DF2_H;
    float sq = 0.0f;
    #pragma unroll
    for (int i = tid; i < DF2_H; i += 256) {
        float v = xb[i];
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    __shared__ float sm[8];
    if (lane == 0) sm[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 8) ? sm[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sm[0] = rsqrtf(t * (1.0f / (float)DF2_H) + eps);
    }
    __syncthreads();
    const float inv = sm[0];
    #pragma unroll
    for (int i = tid; i < DF2_H; i += 256) {
        yb[i] = xb[i] * inv * d_bf16(__ldg(&w[i]));
    }
}

/* Dynamic 2-tap grouped causal convolution within block [B, 2048] (group_size=16, groups=128).
 * stage=0: y = conv(x)
 * stage=1: y = resid + conv(x) */
__global__ void k_df2_grouped_dyn_conv_b(
    const float * __restrict__ x,
    const uint16_t * __restrict__ base_w, /* [2, 2, 2048] BF16 */
    const float * __restrict__ conv_dyn,  /* [B, 512] */
    const float * __restrict__ resid,     /* NULL when stage==0, else [B, 2048] */
    float * __restrict__ y,
    int stage
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y;
    if (c >= DF2_H) return;
    const int g = c >> 4; /* c / 16 */
    const float *dyn_r = conv_dyn + (size_t)r * DF2_CONV_PROJ;
    const int sbase = stage * DF2_CONV_TAPS;
    float acc = 0.0f;
    /* off = 0 (always active) */
    {
        float v  = x[(size_t)r * DF2_H + c];
        float bw = d_bf16(__ldg(&base_w[(size_t)(sbase + 0) * DF2_H + c]));
        float dw = dyn_r[(sbase + 0) * DF2_CONV_GROUPS + g];
        acc = fmaf(bw, v, acc);
        acc = fmaf(dw, v, acc);
    }
    /* off = 1 (active for r >= 1) */
    if (r >= 1) {
        float v  = x[(size_t)(r - 1) * DF2_H + c];
        float bw = d_bf16(__ldg(&base_w[(size_t)(sbase + 1) * DF2_H + c]));
        float dw = dyn_r[(sbase + 1) * DF2_CONV_GROUPS + g];
        acc = fmaf(bw, v, acc);
        acc = fmaf(dw, v, acc);
    }
    if (stage == 1 && resid) {
        acc += resid[(size_t)r * DF2_H + c];
    }
    y[(size_t)r * DF2_H + c] = acc;
}

/* Fused per-head RMSNorm (BF16 weight [128]) + full-128 NeoX RoPE in-place for Q or K.
 * Grid: dim3(n_heads, B), Block: 128 threads. Reads pos0 from d_meta[1]. */
__global__ void k_df2_rmsnorm_rope_dyn_b(
    float * __restrict__ x,          /* [B, n_heads * 128] */
    const uint16_t * __restrict__ w, /* [128] BF16 */
    const float * __restrict__ rope_inv, /* [64] */
    const int32_t * __restrict__ d_meta,
    int n_heads, float eps
) {
    const int h   = blockIdx.x;
    const int r   = blockIdx.y;
    const int tid = threadIdx.x; /* 0..127 */
    const int wid = tid >> 5;
    const int lane = tid & 31;
    float *xh = x + ((size_t)r * n_heads + h) * DF2_HD;
    const float v = xh[tid];
    float sq = warp_sum(v * v);
    __shared__ float sm_r[4];
    __shared__ float sm_x[DF2_HD];
    if (lane == 0) sm_r[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? sm_r[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sm_r[0] = rsqrtf(t * (1.0f / (float)DF2_HD) + eps);
    }
    __syncthreads();
    sm_x[tid] = v * sm_r[0] * d_bf16(__ldg(&w[tid]));
    __syncthreads();

    const int pos = d_meta[1] + r;
    const int j = tid & 63;
    const float th = (float)pos * rope_inv[j];
    float s, c;
    __sincosf(th, &s, &c);
    const float a = sm_x[j];
    const float b = sm_x[j + 64];
    xh[tid] = (tid < 64) ? fmaf(a, c, -b * s) : fmaf(a, s, b * c);
}

/* Fused K RMSNorm + RoPE + BF16 ring store & V BF16 ring store during commitContext.
 * Grid: dim3(DF2_HKV, n_rows), Block: 128 threads. */
__global__ void k_df2_commit_kv_ring_b(
    const float * __restrict__ k_in,     /* [n_rows, 256] */
    const float * __restrict__ v_in,     /* [n_rows, 256] */
    const uint16_t * __restrict__ k_norm,/* [128] BF16 */
    const float * __restrict__ rope_inv, /* [64] */
    uint16_t * __restrict__ k_ring_l,    /* [DF2_RING_CAP, 256] */
    uint16_t * __restrict__ v_ring_l,    /* [DF2_RING_CAP, 256] */
    int start_pos
) {
    const int h   = blockIdx.x; /* 0..1 */
    const int r   = blockIdx.y; /* 0..n_rows-1 */
    const int tid = threadIdx.x;/* 0..127 */
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const size_t in_off = ((size_t)r * DF2_HKV + h) * DF2_HD;
    const float kv = k_in[in_off + tid];
    float sq = warp_sum(kv * kv);
    __shared__ float sm_r[4];
    __shared__ float sm_k[DF2_HD];
    if (lane == 0) sm_r[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float t = (lane < 4) ? sm_r[lane] : 0.0f;
        t = warp_sum(t);
        if (lane == 0) sm_r[0] = rsqrtf(t * (1.0f / (float)DF2_HD) + DF2_EPS);
    }
    __syncthreads();
    sm_k[tid] = kv * sm_r[0] * d_bf16(__ldg(&k_norm[tid]));
    __syncthreads();

    const int pos = start_pos + r;
    const int j = tid & 63;
    const float th = (float)pos * rope_inv[j];
    float s, c;
    __sincosf(th, &s, &c);
    const float a = sm_k[j];
    const float b = sm_k[j + 64];
    const float k_rot = (tid < 64) ? fmaf(a, c, -b * s) : fmaf(a, s, b * c);

    const int rslot = pos % DF2_RING_CAP;
    const size_t dst_off = ((size_t)rslot * DF2_HKV + h) * DF2_HD + tid;
    k_ring_l[dst_off] = df2_f32_to_bf16(k_rot);
    v_ring_l[dst_off] = df2_f32_to_bf16(v_in[in_off + tid]);
}

/* Sliding-Window GQA FlashAttention (Hq=16, Hkv=2, D=128, window=2048).
 * Reads committed K/V from ring[slot][l] for [ctx_start, ctx_pos) + scratch block K/V for [0, key_end_rel).
 * Grid: dim3(DF2_HQ, B), Block: 256 threads (8 warps). */
__global__ void k_df2_attn_gqa_dyn_b(
    const float * __restrict__ q_buf,     /* [B, 2048] */
    const float * __restrict__ k_blk,     /* [B, 256] */
    const float * __restrict__ v_blk,     /* [B, 256] */
    const uint16_t * __restrict__ k_ring, /* [n_slots, DF2_NL, DF2_RING_CAP, 256] */
    const uint16_t * __restrict__ v_ring,
    size_t ring_slot_stride,
    size_t ring_layer_stride,
    int layer_idx,
    const int32_t * __restrict__ d_meta,  /* [slot, ctx_pos, win_start, anchor] */
    int B, int is_causal,
    float * __restrict__ out_att          /* [B, 2048] */
) {
    const int h    = blockIdx.x; /* 0..15 */
    const int r    = blockIdx.y; /* 0..B-1 */
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   /* 0..7 */
    const int lane = tid & 31;

    const int slot      = d_meta[0];
    const int ctx_pos   = d_meta[1];
    const int win_start = d_meta[2];
    const int q_pos     = ctx_pos + r;
    const int kvh       = h >> 3; /* 16Q / 2KV = 8 */

    int ctx_start = (q_pos + 1 > DF2_WIN) ? (q_pos + 1 - DF2_WIN) : 0;
    if (ctx_start < win_start) ctx_start = win_start;
    if (ctx_start > ctx_pos)   ctx_start = ctx_pos;
    const int key_end_rel = is_causal ? (r + 1) : B;
    const int total_keys  = (ctx_pos - ctx_start) + key_end_rel;

    const size_t ring_base = (size_t)slot * ring_slot_stride + (size_t)layer_idx * ring_layer_stride;
    const uint16_t *kr_l = k_ring + ring_base;
    const uint16_t *vr_l = v_ring + ring_base;

    const float *qp = q_buf + ((size_t)r * DF2_HQ + h) * DF2_HD;
    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */
    float qv[4], ov[4];
    #pragma unroll
    for (int e = 0; e < 4; e++) {
        qv[e] = qp[lane + e * 32];
        ov[e] = 0.0f;
    }

    float m_s = -1e30f;
    float l_s = 0.0f;
    for (int idx = wid; idx < total_keys; idx += 8) {
        const int k_pos = ctx_start + idx;
        float dot = 0.0f;
        float vv[4];
        if (k_pos < ctx_pos) {
            const int rslot = k_pos % DF2_RING_CAP;
            const size_t koff = ((size_t)rslot * DF2_HKV + kvh) * DF2_HD;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int c = lane + e * 32;
                float kv = d_bf16(__ldg(&kr_l[koff + c]));
                vv[e]    = d_bf16(__ldg(&vr_l[koff + c]));
                dot = fmaf(qv[e], kv, dot);
            }
        } else {
            const int nr = k_pos - ctx_pos;
            const size_t koff = ((size_t)nr * DF2_HKV + kvh) * DF2_HD;
            #pragma unroll
            for (int e = 0; e < 4; e++) {
                int c = lane + e * 32;
                float kv = k_blk[koff + c];
                vv[e]    = v_blk[koff + c];
                dot = fmaf(qv[e], kv, dot);
            }
        }
        const float score = warp_sum(dot) * scale;
        const float m_next = fmaxf(m_s, score);
        const float alpha  = (l_s == 0.0f) ? 0.0f : expf(m_s - m_next);
        const float beta   = expf(score - m_next);
        l_s = l_s * alpha + beta;
        #pragma unroll
        for (int e = 0; e < 4; e++) ov[e] = fmaf(beta, vv[e], ov[e] * alpha);
        m_s = m_next;
    }

    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][DF2_HD];
    if (lane == 0) {
        sm_m[wid] = m_s;
        sm_l[wid] = l_s;
    }
    #pragma unroll
    for (int e = 0; e < 4; e++) sm_o[wid][lane + e * 32] = ov[e];
    __syncthreads();

    if (wid == 0) {
        float m_all = -1e30f;
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            if (sm_l[s] > 0.0f) m_all = fmaxf(m_all, sm_m[s]);
        }
        float denom = 0.0f;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int s = 0; s < 8; s++) {
            if (sm_l[s] == 0.0f) continue;
            float w = expf(sm_m[s] - m_all);
            denom += sm_l[s] * w;
            #pragma unroll
            for (int e = 0; e < 4; e++) acc[e] = fmaf(w, sm_o[s][lane + e * 32], acc[e]);
        }
        const float inv_d = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
        float *op = out_att + ((size_t)r * DF2_HQ + h) * DF2_HD;
        #pragma unroll
        for (int e = 0; e < 4; e++) op[lane + e * 32] = acc[e] * inv_d;
    }
}

__global__ void k_df2_swiglu_b(float * __restrict__ gate, const float * __restrict__ up) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int b = blockIdx.y;
    if (i < DF2_I) {
        const size_t off = (size_t)b * DF2_I + i;
        gate[off] = d_silu(gate[off]) * up[off];
    }
}

/* Exact GPU Top-16 + Shard Softmax Stats (Stage 1) over [P, vocab].
 * Grid: dim3(DF2_TOPK_SHARDS, P), Block: 256 threads. */
__global__ void k_df2_top16_part(
    const float * __restrict__ logits, /* [P, vocab] */
    int vocab,
    float * __restrict__ part_vals,    /* [P, SHARDS * 16] */
    uint32_t * __restrict__ part_ids,  /* [P, SHARDS * 16] */
    float * __restrict__ part_stats    /* [P, SHARDS * 2] (max, sum) */
) {
    const int s    = blockIdx.x;
    const int r    = blockIdx.y;
    const int tid  = threadIdx.x; /* 0..255 */
    const int wid  = tid >> 5;    /* 0..7 */
    const int lane = tid & 31;

    const int chunk = (vocab + DF2_TOPK_SHARDS - 1) / DF2_TOPK_SHARDS;
    const int lo = s * chunk;
    const int hi = min(vocab, lo + chunk);
    const float *row = logits + (size_t)r * vocab;

    float lv[8];
    uint32_t alive = 0u;
    float lmax = -1e30f;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int idx = lo + tid + j * 256;
        if (idx < hi) {
            float v = row[idx];
            lv[j] = v;
            alive |= (1u << j);
            lmax = fmaxf(lmax, v);
        } else {
            lv[j] = -1e30f;
        }
    }

    __shared__ float sm_v[8];
    __shared__ float sm_cand_v[8 * DF2_SEL_TOPK];
    __shared__ uint32_t sm_cand_i[8 * DF2_SEL_TOPK];

    /* Shard max + sum(exp(v - shard_max)) for exact tail LSE */
    float wmax = lmax;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) wmax = fmaxf(wmax, __shfl_down_sync(0xFFFFFFFFu, wmax, off));
    if (lane == 0) sm_v[wid] = wmax;
    __syncthreads();
    if (wid == 0) {
        float rm = (lane < 8) ? sm_v[lane] : -1e30f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) rm = fmaxf(rm, __shfl_down_sync(0xFFFFFFFFu, rm, off));
        if (lane == 0) sm_v[0] = rm;
    }
    __syncthreads();
    const float shard_max = sm_v[0];
    float lsum = 0.0f;
    if (shard_max > -1e29f) {
        #pragma unroll
        for (int j = 0; j < 8; j++) {
            if (alive & (1u << j)) lsum += expf(fmaxf(lv[j] - shard_max, -88.0f));
        }
    }
    lsum = warp_sum(lsum);
    if (lane == 0) sm_v[wid] = lsum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; w++) tot += sm_v[w];
        const size_t st_off = ((size_t)r * DF2_TOPK_SHARDS + s) * 2;
        part_stats[st_off + 0] = shard_max;
        part_stats[st_off + 1] = tot;
    }

    /* Per-warp top-16 extraction */
    float best_v = -1e30f;
    uint32_t best_i = 0xFFFFFFFFu;
    int best_j = -1;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        if (alive & (1u << j)) {
            uint32_t idx = (uint32_t)(lo + tid + j * 256);
            if (lv[j] > best_v || (lv[j] == best_v && idx < best_i)) {
                best_v = lv[j]; best_i = idx; best_j = j;
            }
        }
    }
    for (int k = 0; k < DF2_SEL_TOPK; k++) {
        float bv = best_v;
        uint32_t bi = best_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        uint32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (lane == 0) {
            sm_cand_v[wid * DF2_SEL_TOPK + k] = bv;
            sm_cand_i[wid * DF2_SEL_TOPK + k] = bi;
        }
        if (best_i == win_i && best_j >= 0) {
            alive &= ~(1u << best_j);
            best_v = -1e30f; best_i = 0xFFFFFFFFu; best_j = -1;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if (alive & (1u << j)) {
                    uint32_t idx = (uint32_t)(lo + tid + j * 256);
                    if (lv[j] > best_v || (lv[j] == best_v && idx < best_i)) {
                        best_v = lv[j]; best_i = idx; best_j = j;
                    }
                }
            }
        }
    }
    __syncthreads();

    /* Merge 8 * 16 = 128 warp candidates into 16 shard candidates using warp 0 */
    if (wid == 0) {
        float cv[4];
        uint32_t ci[4];
        uint32_t calive = 0u;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = lane + j * 32;
            cv[j] = sm_cand_v[idx];
            ci[j] = sm_cand_i[idx];
            if (ci[j] != 0xFFFFFFFFu) calive |= (1u << j);
        }
        float cbv = -1e30f;
        uint32_t cbi = 0xFFFFFFFFu;
        int cbj = -1;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if ((calive & (1u << j)) && (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi))) {
                cbv = cv[j]; cbi = ci[j]; cbj = j;
            }
        }
        const size_t out_base = ((size_t)r * DF2_TOPK_SHARDS + s) * DF2_SEL_TOPK;
        for (int k = 0; k < DF2_SEL_TOPK; k++) {
            float bv = cbv;
            uint32_t bi = cbi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            uint32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (lane == 0) {
                part_vals[out_base + k] = bv;
                part_ids[out_base + k]  = bi;
            }
            if (cbi == win_i && cbj >= 0) {
                calive &= ~(1u << cbj);
                cbv = -1e30f; cbi = 0xFFFFFFFFu; cbj = -1;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if ((calive & (1u << j)) && (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi))) {
                        cbv = cv[j]; cbi = ci[j]; cbj = j;
                    }
                }
            }
        }
    }
}

/* Exact GPU Top-16 + Tail LSE Merge (Stage 2) over DF2_TOPK_SHARDS * 16 = 2048 candidates.
 * Grid: P blocks, Block: 256 threads. */
__global__ void k_df2_top16_merge(
    const float * __restrict__ part_vals,
    const uint32_t * __restrict__ part_ids,
    const float * __restrict__ part_stats,
    float * __restrict__ top_vals,
    uint32_t * __restrict__ top_ids,
    float * __restrict__ tail_lse
) {
    const int r    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int total = DF2_TOPK_SHARDS * DF2_SEL_TOPK; /* 2048 */
    const size_t row_base = (size_t)r * total;

    float lv[8];
    uint32_t li[8];
    uint32_t alive = 0u;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        int idx = tid + j * 256;
        if (idx < total) {
            lv[j] = part_vals[row_base + idx];
            li[j] = part_ids[row_base + idx];
            if (li[j] != 0xFFFFFFFFu) alive |= (1u << j);
        } else {
            lv[j] = -1e30f; li[j] = 0xFFFFFFFFu;
        }
    }

    __shared__ float sm_cand_v[8 * DF2_SEL_TOPK];
    __shared__ uint32_t sm_cand_i[8 * DF2_SEL_TOPK];
    __shared__ float sm_top_v[DF2_SEL_TOPK];
    __shared__ float sm_row_max;
    __shared__ float sm_z_tot;

    float best_v = -1e30f;
    uint32_t best_i = 0xFFFFFFFFu;
    int best_j = -1;
    #pragma unroll
    for (int j = 0; j < 8; j++) {
        if ((alive & (1u << j)) && (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i))) {
            best_v = lv[j]; best_i = li[j]; best_j = j;
        }
    }
    for (int k = 0; k < DF2_SEL_TOPK; k++) {
        float bv = best_v;
        uint32_t bi = best_i;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        uint32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
        if (lane == 0) {
            sm_cand_v[wid * DF2_SEL_TOPK + k] = bv;
            sm_cand_i[wid * DF2_SEL_TOPK + k] = bi;
        }
        if (best_i == win_i && best_j >= 0) {
            alive &= ~(1u << best_j);
            best_v = -1e30f; best_i = 0xFFFFFFFFu; best_j = -1;
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                if ((alive & (1u << j)) && (lv[j] > best_v || (lv[j] == best_v && li[j] < best_i))) {
                    best_v = lv[j]; best_i = li[j]; best_j = j;
                }
            }
        }
    }
    __syncthreads();

    if (wid == 0) {
        float cv[4];
        uint32_t ci[4];
        uint32_t calive = 0u;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            int idx = lane + j * 32;
            cv[j] = sm_cand_v[idx];
            ci[j] = sm_cand_i[idx];
            if (ci[j] != 0xFFFFFFFFu) calive |= (1u << j);
        }
        float cbv = -1e30f;
        uint32_t cbi = 0xFFFFFFFFu;
        int cbj = -1;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            if ((calive & (1u << j)) && (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi))) {
                cbv = cv[j]; cbi = ci[j]; cbj = j;
            }
        }
        for (int k = 0; k < DF2_SEL_TOPK; k++) {
            float bv = cbv;
            uint32_t bi = cbi;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            uint32_t win_i = __shfl_sync(0xFFFFFFFFu, bi, 0);
            if (lane == 0) {
                top_vals[(size_t)r * DF2_SEL_TOPK + k] = bv;
                top_ids[(size_t)r * DF2_SEL_TOPK + k]  = bi;
                sm_top_v[k] = bv;
            }
            if (cbi == win_i && cbj >= 0) {
                calive &= ~(1u << cbj);
                cbv = -1e30f; cbi = 0xFFFFFFFFu; cbj = -1;
                #pragma unroll
                for (int j = 0; j < 4; j++) {
                    if ((calive & (1u << j)) && (cv[j] > cbv || (cv[j] == cbv && ci[j] < cbi))) {
                        cbv = cv[j]; cbi = ci[j]; cbj = j;
                    }
                }
            }
        }
    } else if (wid == 1) {
        /* Merge shard softmax stats across 128 shards */
        float smax = -1e30f;
        float ssum = 0.0f;
        const size_t sb = (size_t)r * DF2_TOPK_SHARDS * 2;
        for (int s = lane; s < DF2_TOPK_SHARDS; s += 32) {
            float m = part_stats[sb + s * 2 + 0];
            float l = part_stats[sb + s * 2 + 1];
            if (l > 0.0f) {
                if (m > smax) { ssum = ssum * expf(smax - m) + l; smax = m; }
                else          { ssum += l * expf(m - smax); }
            }
        }
        float rmax = smax;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, off));
        float sc = (ssum > 0.0f && rmax > -1e29f) ? (ssum * expf(smax - rmax)) : 0.0f;
        float ztot = warp_sum(sc);
        if (lane == 0) { sm_row_max = rmax; sm_z_tot = ztot; }
    }
    __syncthreads();

    if (wid == 0) {
        const float rmax = sm_row_max;
        const float ztot = sm_z_tot;
        float term = (lane < DF2_SEL_TOPK && rmax > -1e29f) ? expf(sm_top_v[lane] - rmax) : 0.0f;
        float ztop = warp_sum(term);
        if (lane == 0) {
            float ztail = fmaxf(ztot - ztop, 0.0f);
            tail_lse[r] = (ztail > 1e-30f && rmax > -1e29f) ? (rmax + logf(ztail)) : -1e30f;
        }
    }
}

/* Rank-256 Bilinear Candidate Selector: 1 block of 16 warps (512 threads), 1 warp per candidate k=0..15. */
__global__ void k_df2_select_path_dyn(
    const float * __restrict__ h_sel,       /* [P, 256] */
    const uint16_t * __restrict__ pred_cb,  /* [248320, 256] BF16 */
    const uint16_t * __restrict__ succ_cb,  /* [248320, 256] BF16 */
    const float * __restrict__ top_vals,    /* [P, 16] */
    const uint32_t * __restrict__ top_ids,  /* [P, 16] */
    const float * __restrict__ tail_lse,    /* [P] */
    const int32_t * __restrict__ d_meta,    /* d_meta[3] = anchor_tok */
    int P,
    int32_t * __restrict__ out_toks,        /* [P + 1] */
    float * __restrict__ out_confs          /* [P] */
) {
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5; /* 0..15 */
    const int lane = tid & 31;

    __shared__ float    sm_scores[DF2_SEL_TOPK];
    __shared__ uint32_t sm_cands[DF2_SEL_TOPK];
    __shared__ uint32_t sm_prev;

    if (tid == 0) {
        uint32_t anch = (uint32_t)d_meta[3];
        sm_prev = anch;
        out_toks[0] = (int32_t)anch;
    }
    __syncthreads();

    for (int pos = 0; pos < P; pos++) {
        const uint32_t prev = sm_prev;
        const uint32_t cand = top_ids[(size_t)pos * DF2_SEL_TOPK + wid];
        const uint16_t *pr = pred_cb + (size_t)prev * DF2_SEL_RANK;
        const uint16_t *sc = succ_cb + (size_t)cand * DF2_SEL_RANK;
        const float *hs    = h_sel   + (size_t)pos  * DF2_SEL_RANK;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < 8; e++) {
            int d = lane + e * 32;
            float p_v = d_bf16(__ldg(&pr[d]));
            float s_v = d_bf16(__ldg(&sc[d]));
            dot = fmaf(p_v * hs[d], s_v, dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) {
            sm_scores[wid] = top_vals[(size_t)pos * DF2_SEL_TOPK + wid] + dot;
            sm_cands[wid]  = cand;
        }
        __syncthreads();

        if (tid == 0) {
            float best_s = -1e30f;
            uint32_t best_c = 0u;
            for (int k = 0; k < DF2_SEL_TOPK; k++) {
                float sv = sm_scores[k];
                uint32_t cv = sm_cands[k];
                if (sv > best_s || (sv == best_s && cv < best_c)) {
                    best_s = sv; best_c = cv;
                }
            }
            const float tlse = tail_lse[pos];
            float m = best_s;
            if (tlse > -1e29f && tlse > m) m = tlse;
            float z = (tlse > -1e29f) ? expf(tlse - m) : 0.0f;
            for (int k = 0; k < DF2_SEL_TOPK; k++) z += expf(sm_scores[k] - m);
            float conf = (z > 0.0f) ? (expf(best_s - m) / z) : 0.0f;
            if (conf < 0.0f) conf = 0.0f;
            if (conf > 1.0f) conf = 1.0f;
            out_toks[1 + pos] = (int32_t)best_c;
            out_confs[pos]    = conf;
            sm_prev = best_c;
        }
        __syncthreads();
    }
}

/* =========================== Vectorized On-Load Split Q8_0 / Q4_0 Quantizer + GEMM =========================== */

__global__ void k_df2_quantize_bf16_split(
    const uint16_t * __restrict__ src,
    uint8_t * __restrict__ dst_qs,
    uint16_t * __restrict__ dst_scales,
    int M, int K, int bits
) {
    const int nb = K >> 5;
    const size_t gidx = (size_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const size_t total_g = (size_t)M * nb;
    if (gidx >= total_g) return;
    const float v = d_bf16(src[gidx * 32 + lane]);
    float amax = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, off));
    const float qmax = (bits == 4) ? 7.0f : 127.0f;
    const __half sh = __float2half(amax * (1.0f / qmax));
    const float sc  = __half2float(sh);
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    int q = __float2int_rn(v * inv);
    const int qi = (bits == 4) ? 7 : 127;
    if (q >  qi) q =  qi;
    if (q < -qi) q = -qi;
    if (bits == 8) {
        ((int8_t *)dst_qs)[gidx * 32 + lane] = (int8_t)q;
    } else {
        const int uq = q + 8; /* 1..15 */
        const int uq_hi = __shfl_xor_sync(0xFFFFFFFFu, uq, 1);
        if ((lane & 1) == 0) {
            dst_qs[gidx * 16 + (lane >> 1)] = (uint8_t)((uq & 0xF) | ((uq_hi & 0xF) << 4));
        }
    }
    if (lane == 0) dst_scales[gidx] = __half_as_ushort(sh);
}

/* 128-bit coalesced split-Q8_0 GEMM: 8-weight sub-chunks keep register pressure low (<=24 regs) for high occupancy! */
template<int B_MAX>
__global__ void k_df2_gemm_q8_vec_b(
    const uint8_t * __restrict__ qs,
    const uint16_t * __restrict__ scales,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    const uint4 *q16_row = (const uint4 *)(qs + (size_t)r * K);
    const uint16_t *sc_row = scales + (size_t)r * (K >> 5);
    const int n16 = K >> 4;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    for (int i16 = lane; i16 < n16; i16 += 32) {
        const uint4 pack = __ldg(&q16_row[i16]);
        const float d = d_fp16(__ldg(&sc_row[i16 >> 1]));
        const int k0 = i16 << 4;
        /* Sub-chunk 0: first 8 int8 weights (pack.x, pack.y) */
        {
            const uint32_t u0 = pack.x, u1 = pack.y;
            const float w0 = d * (float)(int8_t)(u0 & 0xFFu);
            const float w1 = d * (float)(int8_t)((u0 >> 8)  & 0xFFu);
            const float w2 = d * (float)(int8_t)((u0 >> 16) & 0xFFu);
            const float w3 = d * (float)(int8_t)(u0 >> 24);
            const float w4 = d * (float)(int8_t)(u1 & 0xFFu);
            const float w5 = d * (float)(int8_t)((u1 >> 8)  & 0xFFu);
            const float w6 = d * (float)(int8_t)((u1 >> 16) & 0xFFu);
            const float w7 = d * (float)(int8_t)(u1 >> 24);
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) {
                    const float4 *xb4 = (const float4 *)(X + (size_t)b * K + k0);
                    const float4 x0 = xb4[0];
                    const float4 x1 = xb4[1];
                    acc[b] = fmaf(w0, x0.x, acc[b]);
                    acc[b] = fmaf(w1, x0.y, acc[b]);
                    acc[b] = fmaf(w2, x0.z, acc[b]);
                    acc[b] = fmaf(w3, x0.w, acc[b]);
                    acc[b] = fmaf(w4, x1.x, acc[b]);
                    acc[b] = fmaf(w5, x1.y, acc[b]);
                    acc[b] = fmaf(w6, x1.z, acc[b]);
                    acc[b] = fmaf(w7, x1.w, acc[b]);
                }
            }
        }
        /* Sub-chunk 1: next 8 int8 weights (pack.z, pack.w) */
        {
            const uint32_t u0 = pack.z, u1 = pack.w;
            const float w0 = d * (float)(int8_t)(u0 & 0xFFu);
            const float w1 = d * (float)(int8_t)((u0 >> 8)  & 0xFFu);
            const float w2 = d * (float)(int8_t)((u0 >> 16) & 0xFFu);
            const float w3 = d * (float)(int8_t)(u0 >> 24);
            const float w4 = d * (float)(int8_t)(u1 & 0xFFu);
            const float w5 = d * (float)(int8_t)((u1 >> 8)  & 0xFFu);
            const float w6 = d * (float)(int8_t)((u1 >> 16) & 0xFFu);
            const float w7 = d * (float)(int8_t)(u1 >> 24);
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) {
                    const float4 *xb4 = (const float4 *)(X + (size_t)b * K + k0 + 8);
                    const float4 x0 = xb4[0];
                    const float4 x1 = xb4[1];
                    acc[b] = fmaf(w0, x0.x, acc[b]);
                    acc[b] = fmaf(w1, x0.y, acc[b]);
                    acc[b] = fmaf(w2, x0.z, acc[b]);
                    acc[b] = fmaf(w3, x0.w, acc[b]);
                    acc[b] = fmaf(w4, x1.x, acc[b]);
                    acc[b] = fmaf(w5, x1.y, acc[b]);
                    acc[b] = fmaf(w6, x1.z, acc[b]);
                    acc[b] = fmaf(w7, x1.w, acc[b]);
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float v = warp_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * M + r] = v;
        }
    }
}

/* Fused split-Q8_0 gate_proj + up_proj + SiLU*Up GEMM: halves X loads & eliminates d_up + SwiGLU launch! */
template<int B_MAX>
__global__ void k_df2_gemm_q8_gate_up_swiglu_b(
    const uint8_t * __restrict__ g_qs,
    const uint16_t * __restrict__ g_scales,
    const uint8_t * __restrict__ u_qs,
    const uint16_t * __restrict__ u_scales,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    const uint4 *gq16 = (const uint4 *)(g_qs + (size_t)r * K);
    const uint16_t *gsc = g_scales + (size_t)r * (K >> 5);
    const uint4 *uq16 = (const uint4 *)(u_qs + (size_t)r * K);
    const uint16_t *usc = u_scales + (size_t)r * (K >> 5);
    const int n16 = K >> 4;
    float ga[B_MAX], ua[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) { ga[b] = 0.0f; ua[b] = 0.0f; }

    for (int i16 = lane; i16 < n16; i16 += 32) {
        const uint4 gp = __ldg(&gq16[i16]);
        const uint4 up = __ldg(&uq16[i16]);
        const float gd = d_fp16(__ldg(&gsc[i16 >> 1]));
        const float ud = d_fp16(__ldg(&usc[i16 >> 1]));
        const int k0 = i16 << 4;
        const uint32_t gw[4] = {gp.x, gp.y, gp.z, gp.w};
        const uint32_t uw[4] = {up.x, up.y, up.z, up.w};
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t g32 = gw[j], u32 = uw[j];
            const float g0 = gd * (float)(int8_t)(g32 & 0xFFu);
            const float g1 = gd * (float)(int8_t)((g32 >> 8)  & 0xFFu);
            const float g2 = gd * (float)(int8_t)((g32 >> 16) & 0xFFu);
            const float g3 = gd * (float)(int8_t)(g32 >> 24);
            const float u0 = ud * (float)(int8_t)(u32 & 0xFFu);
            const float u1 = ud * (float)(int8_t)((u32 >> 8)  & 0xFFu);
            const float u2 = ud * (float)(int8_t)((u32 >> 16) & 0xFFu);
            const float u3 = ud * (float)(int8_t)(u32 >> 24);
            const int kj = k0 + (j << 2);
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) {
                    const float4 xv = *((const float4 *)(X + (size_t)b * K + kj));
                    ga[b] = fmaf(g0, xv.x, ga[b]); ua[b] = fmaf(u0, xv.x, ua[b]);
                    ga[b] = fmaf(g1, xv.y, ga[b]); ua[b] = fmaf(u1, xv.y, ua[b]);
                    ga[b] = fmaf(g2, xv.z, ga[b]); ua[b] = fmaf(u2, xv.z, ua[b]);
                    ga[b] = fmaf(g3, xv.w, ga[b]); ua[b] = fmaf(u3, xv.w, ua[b]);
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float gv = warp_sum(ga[b]);
            float uv = warp_sum(ua[b]);
            if (lane == 0) Y[(size_t)b * M + r] = d_silu(gv) * uv;
        }
    }
}

/* 128-bit coalesced split-Q4_0 GEMM: each lane loads 1 uint4 (32 int4 weights = 1 full scale group) = 1024 weights/warp/iter! */
template<int B_MAX>
__global__ void k_df2_gemm_q4_vec_b(
    const uint8_t * __restrict__ qs,
    const uint16_t * __restrict__ scales,
    const float * __restrict__ X,
    float * __restrict__ Y,
    int M, int K, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    const uint4 *q32_row = (const uint4 *)(qs + (size_t)r * (K >> 1));
    const uint16_t *sc_row = scales + (size_t)r * (K >> 5);
    const int n32 = K >> 5;
    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    for (int g = lane; g < n32; g += 32) {
        const uint4 pack = __ldg(&q32_row[g]);
        const float d = d_fp16(__ldg(&sc_row[g]));
        const uint32_t ws[4] = {pack.x, pack.y, pack.z, pack.w};
        const int k0 = g << 5;
        /* Decode 8 weights per j ONCE outside the B-row loop (eliminates 8x redundant bit-extract/i2f ALU!) */
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            const uint32_t u = ws[j];
            const float w0 = d * (float)((int)((u >>  0) & 0xFu) - 8);
            const float w1 = d * (float)((int)((u >>  4) & 0xFu) - 8);
            const float w2 = d * (float)((int)((u >>  8) & 0xFu) - 8);
            const float w3 = d * (float)((int)((u >> 12) & 0xFu) - 8);
            const float w4 = d * (float)((int)((u >> 16) & 0xFu) - 8);
            const float w5 = d * (float)((int)((u >> 20) & 0xFu) - 8);
            const float w6 = d * (float)((int)((u >> 24) & 0xFu) - 8);
            const float w7 = d * (float)((int)((u >> 28) & 0xFu) - 8);
            const int kj = k0 + (j << 3);
            #pragma unroll
            for (int b = 0; b < B_MAX; b++) {
                if (b < B) {
                    const float4 *xb4 = (const float4 *)(X + (size_t)b * K + kj);
                    const float4 x0 = xb4[0];
                    const float4 x1 = xb4[1];
                    acc[b] = fmaf(w0, x0.x, acc[b]);
                    acc[b] = fmaf(w1, x0.y, acc[b]);
                    acc[b] = fmaf(w2, x0.z, acc[b]);
                    acc[b] = fmaf(w3, x0.w, acc[b]);
                    acc[b] = fmaf(w4, x1.x, acc[b]);
                    acc[b] = fmaf(w5, x1.y, acc[b]);
                    acc[b] = fmaf(w6, x1.z, acc[b]);
                    acc[b] = fmaf(w7, x1.w, acc[b]);
                }
            }
        }
    }
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float v = warp_sum(acc[b]);
            if (lane == 0) Y[(size_t)b * M + r] = v;
        }
    }
}

static inline void df2_launch_linear(
    const uint16_t *w_bf16, const DF2QuantMat *wq,
    const float *X, float *Y, int M, int K, int B, cudaStream_t st
) {
    if (wq && wq->qs && wq->scales) {
        int blocks = (M + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
        int tpb = WARPS_PER_BLK * 32;
        if (wq->bits == 4) {
            if      (B == 1) k_df2_gemm_q4_vec_b<1><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, 1);
            else if (B <= 2) k_df2_gemm_q4_vec_b<2><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, B);
            else if (B <= 4) k_df2_gemm_q4_vec_b<4><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, B);
            else if (B <= 8) k_df2_gemm_q4_vec_b<8><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, B);
            else             k_df2_gemm_q4_vec_b<16><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, B);
        } else {
            if      (B == 1) k_df2_gemm_q8_vec_b<1><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, 1);
            else if (B <= 2) k_df2_gemm_q8_vec_b<2><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, B);
            else if (B <= 4) k_df2_gemm_q8_vec_b<4><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, B);
            else if (B <= 8) k_df2_gemm_q8_vec_b<8><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, B);
            else             k_df2_gemm_q8_vec_b<16><<<blocks, tpb, 0, st>>>(wq->qs, wq->scales, X, Y, M, K, B);
        }
    } else {
        launch_gemm_b(w_bf16, GGML_BF16, X, Y, M, K, B, 1.0f, st);
    }
}

/* ================================== Target Engine Hooks ================================== */

static inline void q4_df2_capture_layer_hook(Q4Engine *e, int il, int B, cudaStream_t st) {
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df || !df->ready || !df->capture_enabled) return;
    #pragma unroll
    for (int c = 0; c < DF2_NCAP; c++) {
        if (e->df2_cap_layers[c] == il) {
            k_df2_scatter_cap<<<dim3(DF2_H / 256, B), 256, 0, st>>>(e->d_cur, e->d_df2_cap, c);
            return;
        }
    }
}

static void q4_df2_commit_rows(Q4Engine *e, DFlash2Ctx *df, int slot, int start_pos, const float *d_cap_src, int n_rows) {
    if (!df || !df->ready || n_rows <= 0 || slot < 0 || slot >= e->n_slots) return;
    cudaStream_t st = e->stream;
    DF2SlotHost *sh = &df->slots[slot];
    if (start_pos < sh->win_start || start_pos > sh->ctx_pos) {
        sh->win_start = start_pos;
    }
    int done = 0;
    while (done < n_rows) {
        int nb = n_rows - done;
        if (nb > DF2_MAX_B) nb = DF2_MAX_B;
        const float *cap_b = d_cap_src + (size_t)done * DF2_FC_IN;
        df2_launch_linear(df->fc_w, &df->fc_q, cap_b, df->d_ctx_proj, DF2_H, DF2_FC_IN, nb, st);
        k_df2_rmsnorm_bf16_b<<<nb, 256, 0, st>>>(df->d_ctx_proj, df->hidden_norm, df->d_ctx_proj, DF2_EPS);
        for (int l = 0; l < DF2_NL; l++) {
            const DF2Layer *lw = &df->L[l];
            df2_launch_linear(lw->k_proj, &lw->k_proj_q, df->d_ctx_proj, df->d_k, DF2_KV_DIM, DF2_H, nb, st);
            df2_launch_linear(lw->v_proj, &lw->v_proj_q, df->d_ctx_proj, df->d_v, DF2_KV_DIM, DF2_H, nb, st);
            const size_t rbase = (size_t)slot * df->ring_slot_stride + (size_t)l * df->ring_layer_stride;
            k_df2_commit_kv_ring_b<<<dim3(DF2_HKV, nb), 128, 0, st>>>(
                df->d_k, df->d_v, lw->k_norm, df->d_rope_inv,
                df->d_k_ring + rbase, df->d_v_ring + rbase, start_pos + done);
        }
        done += nb;
    }
    sh->ctx_pos = start_pos + n_rows;
}

static void q4_df2_on_prefill_subchunk(Q4Engine *e, int slot, int start_pos, int n_rows) {
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df || !df->ready || !df->capture_enabled) return;
    q4_df2_commit_rows(e, df, slot, start_pos, e->d_df2_cap, n_rows);
}

static void q4_df2_on_batch_decode(Q4Engine *e, int B, const int32_t *slots, const int32_t *positions) {
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df || !df->ready || !df->capture_enabled) return;
    for (int b = 0; b < B; b++) {
        if (slots[b] >= 0 && slots[b] < e->n_slots) {
            q4_df2_commit_rows(e, df, slots[b], positions[b], e->d_df2_cap + (size_t)b * DF2_FC_IN, 1);
        }
    }
}

static void q4_df2_on_spec_step(Q4Engine *e, int slot, int start_pos, int n_emit) {
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df || !df->ready) return;
    df->capture_enabled = 1;
    q4_df2_commit_rows(e, df, slot, start_pos, e->d_df2_cap, n_emit);
}

static void q4_df2_slot_reset_hook(Q4Engine *e, int slot) {
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df || slot < 0 || slot >= e->n_slots) return;
    df->slots[slot].ctx_pos   = 0;
    df->slots[slot].win_start = 0;
}

static void q4_df2_pkv_fork_hook(Q4Engine *e, int src_slot, int dst_slot) {
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df || !df->ready || src_slot < 0 || src_slot >= e->n_slots || dst_slot < 0 || dst_slot >= e->n_slots) return;
    const size_t nb = df->ring_slot_stride * sizeof(uint16_t);
    cudaMemcpyAsync(df->d_k_ring + (size_t)dst_slot * df->ring_slot_stride,
                    df->d_k_ring + (size_t)src_slot * df->ring_slot_stride, nb, cudaMemcpyDeviceToDevice, e->stream);
    cudaMemcpyAsync(df->d_v_ring + (size_t)dst_slot * df->ring_slot_stride,
                    df->d_v_ring + (size_t)src_slot * df->ring_slot_stride, nb, cudaMemcpyDeviceToDevice, e->stream);
    df->slots[dst_slot] = df->slots[src_slot];
}

static void q4_df2_pkv_save_hook(Q4Engine *e, int entry, int src_slot) {
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df || !df->ready || entry < 0 || entry >= 64 || src_slot < 0 || src_slot >= e->n_slots) return;
    const size_t nb = df->ring_slot_stride * sizeof(uint16_t);
    if (!df->d_pkv_k[entry] || !df->d_pkv_v[entry]) {
        if (!df->d_pkv_k[entry] && cudaMalloc(&df->d_pkv_k[entry], nb) != cudaSuccess) {
            cudaGetLastError(); df->d_pkv_k[entry] = nullptr; df->pkv_valid[entry] = 0; return;
        }
        if (!df->d_pkv_v[entry] && cudaMalloc(&df->d_pkv_v[entry], nb) != cudaSuccess) {
            cudaGetLastError(); cudaFree(df->d_pkv_k[entry]); df->d_pkv_k[entry] = nullptr;
            df->d_pkv_v[entry] = nullptr; df->pkv_valid[entry] = 0; return;
        }
    }
    cudaMemcpyAsync(df->d_pkv_k[entry], df->d_k_ring + (size_t)src_slot * df->ring_slot_stride, nb, cudaMemcpyDeviceToDevice, e->stream);
    cudaMemcpyAsync(df->d_pkv_v[entry], df->d_v_ring + (size_t)src_slot * df->ring_slot_stride, nb, cudaMemcpyDeviceToDevice, e->stream);
    df->pkv_slots[entry] = df->slots[src_slot];
    df->pkv_valid[entry] = 1;
}

static void q4_df2_pkv_restore_hook(Q4Engine *e, int entry, int dst_slot) {
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df || !df->ready || entry < 0 || entry >= 64 || dst_slot < 0 || dst_slot >= e->n_slots) return;
    if (!df->pkv_valid[entry] || !df->d_pkv_k[entry] || !df->d_pkv_v[entry]) return;
    const size_t nb = df->ring_slot_stride * sizeof(uint16_t);
    cudaMemcpyAsync(df->d_k_ring + (size_t)dst_slot * df->ring_slot_stride, df->d_pkv_k[entry], nb, cudaMemcpyDeviceToDevice, e->stream);
    cudaMemcpyAsync(df->d_v_ring + (size_t)dst_slot * df->ring_slot_stride, df->d_pkv_v[entry], nb, cudaMemcpyDeviceToDevice, e->stream);
    df->slots[dst_slot] = df->pkv_slots[entry];
}

/* Launch the complete 5-layer + candidate_selector DFlash2 pass (graph-capturable!) */
static void df2_launch_propose_body(Q4Engine *e, DFlash2Ctx *df, int B, int explicit_toks_already_embedded) {
    cudaStream_t st = e->stream;
    const int P = B - 1;

    if (!explicit_toks_already_embedded) {
        if (e->tok_embd_t == GGML_BF16) {
            k_df2_embed_bf16_dyn<<<dim3(DF2_H / 256, B), 256, 0, st>>>(
                (const uint16_t *)e->tok_embd, df->d_meta, df->mask_token_id, df->d_h);
        } else {
            k_df2_embed_q4k_dyn<<<dim3(DF2_H >> 8, B), 256, 0, st>>>(
                (const block_q4_K *)e->tok_embd, df->d_meta, df->mask_token_id, df->d_h);
        }
    }

    for (int l = 0; l < DF2_NL; l++) {
        const DF2Layer *lw = &df->L[l];
        /* Attention block */
        k_df2_rmsnorm_bf16_b<<<B, 256, 0, st>>>(df->d_h, lw->input_layernorm, df->d_norm, DF2_EPS);
        launch_gemm_b(lw->attn_conv_proj, GGML_BF16, df->d_norm, df->d_conv_dyn, DF2_CONV_PROJ, DF2_H, B, 1.0f, st);
        k_df2_grouped_dyn_conv_b<<<dim3(DF2_H / 256, B), 256, 0, st>>>(
            df->d_norm, lw->attn_conv_base, df->d_conv_dyn, nullptr, df->d_conv_x, 0);

        df2_launch_linear(lw->q_proj, &lw->q_proj_q, df->d_conv_x, df->d_q, DF2_Q_DIM,  DF2_H, B, st);
        df2_launch_linear(lw->k_proj, &lw->k_proj_q, df->d_conv_x, df->d_k, DF2_KV_DIM, DF2_H, B, st);
        df2_launch_linear(lw->v_proj, &lw->v_proj_q, df->d_conv_x, df->d_v, DF2_KV_DIM, DF2_H, B, st);

        k_df2_rmsnorm_rope_dyn_b<<<dim3(DF2_HQ,  B), 128, 0, st>>>(df->d_q, lw->q_norm, df->d_rope_inv, df->d_meta, DF2_HQ,  DF2_EPS);
        k_df2_rmsnorm_rope_dyn_b<<<dim3(DF2_HKV, B), 128, 0, st>>>(df->d_k, lw->k_norm, df->d_rope_inv, df->d_meta, DF2_HKV, DF2_EPS);

        k_df2_attn_gqa_dyn_b<<<dim3(DF2_HQ, B), 256, 0, st>>>(
            df->d_q, df->d_k, df->d_v, df->d_k_ring, df->d_v_ring,
            df->ring_slot_stride, df->ring_layer_stride, l,
            df->d_meta, B, df->is_causal, df->d_att);

        df2_launch_linear(lw->o_proj, &lw->o_proj_q, df->d_att, df->d_proj, DF2_H, DF2_Q_DIM, B, st);
        k_df2_grouped_dyn_conv_b<<<dim3(DF2_H / 256, B), 256, 0, st>>>(
            df->d_proj, lw->attn_conv_base, df->d_conv_dyn, df->d_h, df->d_h, 1);

        /* MLP block */
        k_df2_rmsnorm_bf16_b<<<B, 256, 0, st>>>(df->d_h, lw->post_attention_ln, df->d_norm, DF2_EPS);
        launch_gemm_b(lw->mlp_conv_proj, GGML_BF16, df->d_norm, df->d_conv_dyn, DF2_CONV_PROJ, DF2_H, B, 1.0f, st);
        k_df2_grouped_dyn_conv_b<<<dim3(DF2_H / 256, B), 256, 0, st>>>(
            df->d_norm, lw->mlp_conv_base, df->d_conv_dyn, nullptr, df->d_conv_x, 0);

        if (lw->gate_proj_q.qs && lw->gate_proj_q.bits == 8 && lw->up_proj_q.qs && lw->up_proj_q.bits == 8) {
            int blocks = (DF2_I + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
            int tpb = WARPS_PER_BLK * 32;
            if      (B == 1) k_df2_gemm_q8_gate_up_swiglu_b<1><<<blocks, tpb, 0, st>>>(lw->gate_proj_q.qs, lw->gate_proj_q.scales, lw->up_proj_q.qs, lw->up_proj_q.scales, df->d_conv_x, df->d_gate, DF2_I, DF2_H, 1);
            else if (B <= 2) k_df2_gemm_q8_gate_up_swiglu_b<2><<<blocks, tpb, 0, st>>>(lw->gate_proj_q.qs, lw->gate_proj_q.scales, lw->up_proj_q.qs, lw->up_proj_q.scales, df->d_conv_x, df->d_gate, DF2_I, DF2_H, B);
            else if (B <= 4) k_df2_gemm_q8_gate_up_swiglu_b<4><<<blocks, tpb, 0, st>>>(lw->gate_proj_q.qs, lw->gate_proj_q.scales, lw->up_proj_q.qs, lw->up_proj_q.scales, df->d_conv_x, df->d_gate, DF2_I, DF2_H, B);
            else if (B <= 8) k_df2_gemm_q8_gate_up_swiglu_b<8><<<blocks, tpb, 0, st>>>(lw->gate_proj_q.qs, lw->gate_proj_q.scales, lw->up_proj_q.qs, lw->up_proj_q.scales, df->d_conv_x, df->d_gate, DF2_I, DF2_H, B);
            else             k_df2_gemm_q8_gate_up_swiglu_b<16><<<blocks, tpb, 0, st>>>(lw->gate_proj_q.qs, lw->gate_proj_q.scales, lw->up_proj_q.qs, lw->up_proj_q.scales, df->d_conv_x, df->d_gate, DF2_I, DF2_H, B);
        } else {
            df2_launch_linear(lw->gate_proj, &lw->gate_proj_q, df->d_conv_x, df->d_gate, DF2_I, DF2_H, B, st);
            df2_launch_linear(lw->up_proj,   &lw->up_proj_q,   df->d_conv_x, df->d_up,   DF2_I, DF2_H, B, st);
            k_df2_swiglu_b<<<dim3(DF2_I / 256, B), 256, 0, st>>>(df->d_gate, df->d_up);
        }
        df2_launch_linear(lw->down_proj, &lw->down_proj_q, df->d_gate, df->d_proj, DF2_H, DF2_I, B, st);
        k_df2_grouped_dyn_conv_b<<<dim3(DF2_H / 256, B), 256, 0, st>>>(
            df->d_proj, lw->mlp_conv_base, df->d_conv_dyn, df->d_h, df->d_h, 1);
    }

    /* Proposal rows [1..B-1] -> RMSNorm -> exact-P target lm_head + selector hidden_projection -> Top-16 -> Bilinear Path */
    k_df2_rmsnorm_bf16_b<<<P, 256, 0, st>>>(df->d_h + DF2_H, df->norm, df->d_norm, DF2_EPS);
    if (P == 7 && e->output_w_t == GGML_Q6_K) {
        const int blocks = (Q4_VOCAB + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
        k_gemm_q6k_b<7><<<blocks, WARPS_PER_BLK * 32, 0, st>>>((const block_q6_K *)e->output_w, df->d_norm, e->d_logits, Q4_VOCAB, DF2_H, 7);
    } else {
        launch_gemm_b(e->output_w, e->output_w_t, df->d_norm, e->d_logits, Q4_VOCAB, DF2_H, P, 1.0f, st);
    }
    launch_gemm_b(df->sel_hidden_proj, GGML_BF16, df->d_norm, df->d_hsel, DF2_SEL_RANK, DF2_H, P, 1.0f, st);

    k_df2_top16_part<<<dim3(DF2_TOPK_SHARDS, P), 256, 0, st>>>(
        e->d_logits, Q4_VOCAB, df->d_part_vals, df->d_part_ids, df->d_part_stats);
    k_df2_top16_merge<<<P, 256, 0, st>>>(
        df->d_part_vals, df->d_part_ids, df->d_part_stats, df->d_top_vals, df->d_top_ids, df->d_tail_lse);
    k_df2_select_path_dyn<<<1, 512, 0, st>>>(
        df->d_hsel, df->sel_pred_cb, df->sel_succ_cb,
        df->d_top_vals, df->d_top_ids, df->d_tail_lse,
        df->d_meta, P, df->d_out_toks, df->d_out_confs);
}

static void q4_df2_free_impl(Q4Engine *e) {
    if (!e) return;
    if (e->d_df2_cap) { cudaFree(e->d_df2_cap); e->d_df2_cap = nullptr; }
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df) return;
    for (int b = 0; b <= DF2_MAX_B; b++) {
        if (df->gready[b]) {
            cudaGraphExecDestroy(df->gexec[b]);
            cudaGraphDestroy(df->graph[b]);
        }
    }
#define DF2_FREE(p) do { if (p) { cudaFree((void *)(p)); (p) = nullptr; } } while (0)
#define DF2_FREE_Q(qm) do { DF2_FREE((qm).qs); DF2_FREE((qm).scales); (qm).bits = 0; } while (0)
    DF2_FREE(df->fc_w); DF2_FREE_Q(df->fc_q); DF2_FREE(df->hidden_norm); DF2_FREE(df->norm);
    DF2_FREE(df->sel_hidden_proj); DF2_FREE(df->sel_pred_cb); DF2_FREE(df->sel_succ_cb);
    for (int l = 0; l < DF2_NL; l++) {
        DF2Layer *lw = &df->L[l];
        DF2_FREE(lw->input_layernorm); DF2_FREE(lw->post_attention_ln);
        DF2_FREE(lw->attn_conv_base);  DF2_FREE(lw->attn_conv_proj);
        DF2_FREE(lw->mlp_conv_base);   DF2_FREE(lw->mlp_conv_proj);
        DF2_FREE(lw->q_proj); DF2_FREE(lw->k_proj); DF2_FREE(lw->v_proj); DF2_FREE(lw->o_proj);
        DF2_FREE(lw->q_norm); DF2_FREE(lw->k_norm);
        DF2_FREE(lw->gate_proj); DF2_FREE(lw->up_proj); DF2_FREE(lw->down_proj);
        DF2_FREE_Q(lw->q_proj_q); DF2_FREE_Q(lw->k_proj_q); DF2_FREE_Q(lw->v_proj_q); DF2_FREE_Q(lw->o_proj_q);
        DF2_FREE_Q(lw->gate_proj_q); DF2_FREE_Q(lw->up_proj_q); DF2_FREE_Q(lw->down_proj_q);
    }
#undef DF2_FREE_Q
    DF2_FREE(df->d_rope_inv); DF2_FREE(df->d_k_ring); DF2_FREE(df->d_v_ring);
    for (int i = 0; i < 64; i++) { DF2_FREE(df->d_pkv_k[i]); DF2_FREE(df->d_pkv_v[i]); df->pkv_valid[i] = 0; }
    DF2_FREE(df->d_ctx_proj); DF2_FREE(df->d_h); DF2_FREE(df->d_norm);
    DF2_FREE(df->d_conv_dyn); DF2_FREE(df->d_conv_x);
    DF2_FREE(df->d_q); DF2_FREE(df->d_k); DF2_FREE(df->d_v);
    DF2_FREE(df->d_att); DF2_FREE(df->d_proj); DF2_FREE(df->d_gate); DF2_FREE(df->d_up);
    DF2_FREE(df->d_hsel);
    DF2_FREE(df->d_part_vals); DF2_FREE(df->d_part_ids); DF2_FREE(df->d_part_stats);
    DF2_FREE(df->d_top_vals);  DF2_FREE(df->d_top_ids);  DF2_FREE(df->d_tail_lse);
    DF2_FREE(df->d_meta); DF2_FREE(df->d_out_toks); DF2_FREE(df->d_out_confs);
#undef DF2_FREE
    if (df->h_meta)      cudaFreeHost(df->h_meta);
    if (df->h_out_toks)  cudaFreeHost(df->h_out_toks);
    if (df->h_out_confs) cudaFreeHost(df->h_out_confs);
    free(df->slots);
    free(df);
    e->dflash2 = nullptr;
}

static DF2QuantMat df2_quantize_matrix(const uint16_t *w_bf16, int M, int K, int bits, cudaStream_t st, size_t *out_bytes) {
    DF2QuantMat qm = {nullptr, nullptr, 0};
    const size_t nblk = (size_t)M * (K >> 5);
    const size_t q_bytes = (bits == 4) ? ((size_t)M * (K >> 1)) : ((size_t)M * K);
    const size_t s_bytes = nblk * sizeof(uint16_t);
    if (cudaMalloc(&qm.qs, q_bytes) != cudaSuccess || cudaMalloc(&qm.scales, s_bytes) != cudaSuccess) {
        if (qm.qs) cudaFree(qm.qs);
        if (qm.scales) cudaFree(qm.scales);
        return {nullptr, nullptr, 0};
    }
    qm.bits = bits;
    const int warps_per_blk = 8;
    const int grid = (int)((nblk + warps_per_blk - 1) / warps_per_blk);
    k_df2_quantize_bf16_split<<<grid, warps_per_blk * 32, 0, st>>>(w_bf16, qm.qs, qm.scales, M, K, bits);
    if (out_bytes) *out_bytes += q_bytes + s_bytes;
    return qm;
}

/* ================================== C ABI Exports ================================== */

extern "C" {

int q4_df2_init(void *handle, int mask_token_id, int is_causal, int quant_mode) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    q4_df2_free_impl(e);

    /* Invalidate cached decode CUDA graphs so future captures include target hidden-state capture! */
    q4_invalidate_all_graphs(e);

    DFlash2Ctx *df = (DFlash2Ctx *)calloc(1, sizeof(DFlash2Ctx));
    if (!df) return -2;
    df->e             = e;
    df->mask_token_id = (mask_token_id > 0) ? mask_token_id : DF2_DEF_MASK_TOK;
    df->is_causal     = is_causal ? 1 : 0;
    df->quant_mode    = (quant_mode == 2) ? 2 : (quant_mode == 1 ? 1 : 0);

    /* Default Qwen4-35B-A3B-Dflash2 tap layers: post-attn_hyper_connection of layers 20,24,28,32,36 */
    e->df2_cap_layers[0] = 20;
    e->df2_cap_layers[1] = 24;
    e->df2_cap_layers[2] = 28;
    e->df2_cap_layers[3] = 32;
    e->df2_cap_layers[4] = 36;

    df->ring_layer_stride = (size_t)DF2_RING_CAP * DF2_KV_DIM;
    df->ring_slot_stride  = (size_t)DF2_NL * df->ring_layer_stride;
    df->slots = (DF2SlotHost *)calloc((size_t)e->n_slots, sizeof(DF2SlotHost));

    const size_t ring_total = (size_t)e->n_slots * df->ring_slot_stride * sizeof(uint16_t);
    int fail = 0;
#define DF2_ALLOC(ptr, bytes) do { if (cudaMalloc(&(ptr), (bytes)) != cudaSuccess) fail = 1; } while (0)
    DF2_ALLOC(e->d_df2_cap,   (size_t)Q4_MAX_B * DF2_FC_IN * sizeof(float));
    DF2_ALLOC(df->d_rope_inv, 64 * sizeof(float));
    DF2_ALLOC(df->d_k_ring,   ring_total);
    DF2_ALLOC(df->d_v_ring,   ring_total);
    DF2_ALLOC(df->d_ctx_proj, (size_t)DF2_MAX_B * DF2_H * sizeof(float));
    DF2_ALLOC(df->d_h,        (size_t)DF2_MAX_B * DF2_H * sizeof(float));
    DF2_ALLOC(df->d_norm,     (size_t)DF2_MAX_B * DF2_H * sizeof(float));
    DF2_ALLOC(df->d_conv_dyn, (size_t)DF2_MAX_B * DF2_CONV_PROJ * sizeof(float));
    DF2_ALLOC(df->d_conv_x,   (size_t)DF2_MAX_B * DF2_H * sizeof(float));
    DF2_ALLOC(df->d_q,        (size_t)DF2_MAX_B * DF2_Q_DIM * sizeof(float));
    DF2_ALLOC(df->d_k,        (size_t)DF2_MAX_B * DF2_KV_DIM * sizeof(float));
    DF2_ALLOC(df->d_v,        (size_t)DF2_MAX_B * DF2_KV_DIM * sizeof(float));
    DF2_ALLOC(df->d_att,      (size_t)DF2_MAX_B * DF2_Q_DIM * sizeof(float));
    DF2_ALLOC(df->d_proj,     (size_t)DF2_MAX_B * DF2_H * sizeof(float));
    DF2_ALLOC(df->d_gate,     (size_t)DF2_MAX_B * DF2_I * sizeof(float));
    DF2_ALLOC(df->d_up,       (size_t)DF2_MAX_B * DF2_I * sizeof(float));
    DF2_ALLOC(df->d_hsel,     (size_t)DF2_MAX_B * DF2_SEL_RANK * sizeof(float));
    DF2_ALLOC(df->d_part_vals,  (size_t)DF2_MAX_B * DF2_TOPK_SHARDS * DF2_SEL_TOPK * sizeof(float));
    DF2_ALLOC(df->d_part_ids,   (size_t)DF2_MAX_B * DF2_TOPK_SHARDS * DF2_SEL_TOPK * sizeof(uint32_t));
    DF2_ALLOC(df->d_part_stats, (size_t)DF2_MAX_B * DF2_TOPK_SHARDS * 2 * sizeof(float));
    DF2_ALLOC(df->d_top_vals,   (size_t)DF2_MAX_B * DF2_SEL_TOPK * sizeof(float));
    DF2_ALLOC(df->d_top_ids,    (size_t)DF2_MAX_B * DF2_SEL_TOPK * sizeof(uint32_t));
    DF2_ALLOC(df->d_tail_lse,   (size_t)DF2_MAX_B * sizeof(float));
    DF2_ALLOC(df->d_meta,       4 * sizeof(int32_t));
    DF2_ALLOC(df->d_out_toks,   DF2_MAX_B * sizeof(int32_t));
    DF2_ALLOC(df->d_out_confs,  DF2_MAX_B * sizeof(float));
#undef DF2_ALLOC
    if (fail) {
        e->dflash2 = df;
        q4_df2_free_impl(e);
        return -3;
    }

    cudaHostAlloc(&df->h_meta,      4 * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&df->h_out_toks,  DF2_MAX_B * sizeof(int32_t), cudaHostAllocDefault);
    cudaHostAlloc(&df->h_out_confs, DF2_MAX_B * sizeof(float), cudaHostAllocDefault);

    /* Precompute RoPE inverse frequencies in FP64 */
    float h_inv[64];
    for (int j = 0; j < 64; j++) {
        double exp_v = (double)(2 * j) / (double)DF2_HD;
        h_inv[j] = (float)(1.0 / pow(DF2_ROPE_THETA, exp_v));
    }
    cudaMemcpy(df->d_rope_inv, h_inv, 64 * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemset(df->d_k_ring, 0, ring_total);
    cudaMemset(df->d_v_ring, 0, ring_total);

    e->dflash2 = df;
    fprintf(stderr, "[awzeal-dflash2] init mask_tok=%d is_causal=%d quant_mode=%d ring=%.2f MiB (%d slots)\n",
            df->mask_token_id, df->is_causal, df->quant_mode, (double)(2 * ring_total) / 1048576.0, e->n_slots);
    return 0;
}

int q4_df2_set_cap_layers(void *handle, const int32_t *layers5) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !layers5) return -1;
    for (int i = 0; i < DF2_NCAP; i++) e->df2_cap_layers[i] = layers5[i];
    q4_invalidate_all_graphs(e);
    return 0;
}

int q4_df2_load_tensor(void *handle, const char *name, const void *host_ptr, size_t nbytes) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->dflash2 || !name || !host_ptr) return -1;
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;

    uint16_t **slot = nullptr;
    if      (strcmp(name, "fc.weight") == 0)                                slot = &df->fc_w;
    else if (strcmp(name, "hidden_norm.weight") == 0)                       slot = &df->hidden_norm;
    else if (strcmp(name, "norm.weight") == 0)                              slot = &df->norm;
    else if (strcmp(name, "candidate_selector.hidden_projection.weight") == 0) slot = &df->sel_hidden_proj;
    else if (strcmp(name, "candidate_selector.predecessor_codebook") == 0)  slot = &df->sel_pred_cb;
    else if (strcmp(name, "candidate_selector.successor_codebook") == 0)    slot = &df->sel_succ_cb;
    else if (strncmp(name, "layers.", 7) == 0) {
        int l = atoi(name + 7);
        if (l < 0 || l >= DF2_NL) return -2;
        const char *dot = strchr(name + 7, '.');
        if (!dot) return -2;
        const char *sub = dot + 1;
        DF2Layer *lw = &df->L[l];
        if      (strcmp(sub, "input_layernorm.weight") == 0)                slot = &lw->input_layernorm;
        else if (strcmp(sub, "post_attention_layernorm.weight") == 0)       slot = &lw->post_attention_ln;
        else if (strcmp(sub, "attention_conv.base_kernel") == 0)            slot = &lw->attn_conv_base;
        else if (strcmp(sub, "attention_conv.kernel_projection.weight") == 0) slot = &lw->attn_conv_proj;
        else if (strcmp(sub, "mlp_conv.base_kernel") == 0)                  slot = &lw->mlp_conv_base;
        else if (strcmp(sub, "mlp_conv.kernel_projection.weight") == 0)     slot = &lw->mlp_conv_proj;
        else if (strcmp(sub, "self_attn.q_proj.weight") == 0)               slot = &lw->q_proj;
        else if (strcmp(sub, "self_attn.k_proj.weight") == 0)               slot = &lw->k_proj;
        else if (strcmp(sub, "self_attn.v_proj.weight") == 0)               slot = &lw->v_proj;
        else if (strcmp(sub, "self_attn.o_proj.weight") == 0)               slot = &lw->o_proj;
        else if (strcmp(sub, "self_attn.q_norm.weight") == 0)               slot = &lw->q_norm;
        else if (strcmp(sub, "self_attn.k_norm.weight") == 0)               slot = &lw->k_norm;
        else if (strcmp(sub, "mlp.gate_proj.weight") == 0)                  slot = &lw->gate_proj;
        else if (strcmp(sub, "mlp.up_proj.weight") == 0)                    slot = &lw->up_proj;
        else if (strcmp(sub, "mlp.down_proj.weight") == 0)                  slot = &lw->down_proj;
    }
    if (!slot) return -3;
    if (*slot) { cudaFree(*slot); *slot = nullptr; }
    uint16_t *dp = (uint16_t *)gpu_upload(host_ptr, nbytes);
    if (!dp) return -4;
    *slot = dp;
    df->n_loaded++;
    df->weight_bytes += nbytes;
    return 0;
}

int q4_df2_finalize(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->dflash2) return -1;
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df->fc_w || !df->hidden_norm || !df->norm ||
        !df->sel_hidden_proj || !df->sel_pred_cb || !df->sel_succ_cb) return -2;
    for (int l = 0; l < DF2_NL; l++) {
        DF2Layer *lw = &df->L[l];
        if (!lw->input_layernorm || !lw->post_attention_ln ||
            !lw->attn_conv_base  || !lw->attn_conv_proj ||
            !lw->mlp_conv_base   || !lw->mlp_conv_proj  ||
            !lw->q_proj || !lw->k_proj || !lw->v_proj || !lw->o_proj ||
            !lw->q_norm || !lw->k_norm ||
            !lw->gate_proj || !lw->up_proj || !lw->down_proj) return -(10 + l);
    }

    if (df->quant_mode == 1 || df->quant_mode == 2) {
        cudaStream_t st = e->stream;
        const int bits = (df->quant_mode == 2) ? 4 : 8;
        size_t q_bytes = 0;
        /* Keep fc.weight at Q8_0 even in Q4_0 mode: fc runs only in commitContext (never in propose!)
         * and fuses 5 heterogeneous target layers whose scale variance degrades under 4-bit symmetric quant. */
        df->fc_q = df2_quantize_matrix(df->fc_w, DF2_H, DF2_FC_IN, 8, st, &q_bytes);
        cudaFree(df->fc_w); df->fc_w = nullptr;
        for (int l = 0; l < DF2_NL; l++) {
            DF2Layer *lw = &df->L[l];
            lw->q_proj_q    = df2_quantize_matrix(lw->q_proj,    DF2_Q_DIM,  DF2_H, bits, st, &q_bytes);
            lw->k_proj_q    = df2_quantize_matrix(lw->k_proj,    DF2_KV_DIM, DF2_H, bits, st, &q_bytes);
            lw->v_proj_q    = df2_quantize_matrix(lw->v_proj,    DF2_KV_DIM, DF2_H, bits, st, &q_bytes);
            lw->o_proj_q    = df2_quantize_matrix(lw->o_proj,    DF2_H, DF2_Q_DIM,  bits, st, &q_bytes);
            lw->gate_proj_q = df2_quantize_matrix(lw->gate_proj, DF2_I, DF2_H,      bits, st, &q_bytes);
            lw->up_proj_q   = df2_quantize_matrix(lw->up_proj,   DF2_I, DF2_H,      bits, st, &q_bytes);
            lw->down_proj_q = df2_quantize_matrix(lw->down_proj, DF2_H, DF2_I,      bits, st, &q_bytes);
            cudaFree(lw->q_proj); lw->q_proj = nullptr;
            cudaFree(lw->k_proj); lw->k_proj = nullptr;
            cudaFree(lw->v_proj); lw->v_proj = nullptr;
            cudaFree(lw->o_proj); lw->o_proj = nullptr;
            cudaFree(lw->gate_proj); lw->gate_proj = nullptr;
            cudaFree(lw->up_proj);   lw->up_proj   = nullptr;
            cudaFree(lw->down_proj); lw->down_proj = nullptr;
        }
        cudaStreamSynchronize(st);
        /* Track actual resident weight bytes after freeing quantized BF16 copies */
        df->weight_bytes = q_bytes +
            (size_t)248320 * DF2_SEL_RANK * 4 + /* pred + succ codebooks BF16 */
            (size_t)DF2_SEL_RANK * DF2_H * 2 +
            (size_t)DF2_NL * (2 * DF2_CONV_PROJ * DF2_H + 2 * 4 * DF2_H) * 2;
    }

    df->ready = 1;
    {
        const char *cv = getenv("AWZEAL_DFLASH2_CAPTURE");
        const char *sv = getenv("AWZEAL_SPECULATIVE");
        if (cv && cv[0]) {
            df->capture_enabled = (atoi(cv) != 0) ? 1 : 0;
        } else if (sv && sv[0]) {
            df->capture_enabled = (atoi(sv) != 0) ? 1 : 0;
        } else {
            df->capture_enabled = 0; /* zero prefill/decode overhead when speculative decoding is OFF */
        }
    }
    /* If bucketed decode graphs were captured before DFlash2 attached, invalidate cached graph
     * handles while PRESERVING e->graphs_enabled so decode B=1..8 lazily recaptures CUDA Graphs! */
    {
        int was_graphs = e->graphs_enabled;
        q4_invalidate_all_graphs(e);
        e->graphs_enabled = was_graphs;
    }
    fprintf(stderr, "[awzeal-dflash2] ready tensors=%d resident=%.2f MiB quant_mode=%d capture=%d cap_layers=[%d,%d,%d,%d,%d]\n",
            df->n_loaded, (double)df->weight_bytes / 1048576.0, df->quant_mode, df->capture_enabled,
            e->df2_cap_layers[0], e->df2_cap_layers[1], e->df2_cap_layers[2],
            e->df2_cap_layers[3], e->df2_cap_layers[4]);
    return 0;
}

extern "C" void q4_df2_set_capture(void *handle, int enabled) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->dflash2) return;
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    int v = enabled ? 1 : 0;
    if (df->capture_enabled != v) {
        df->capture_enabled = v;
        int was_graphs = e->graphs_enabled;
        q4_invalidate_all_graphs(e);
        e->graphs_enabled = was_graphs;
    }
}

int q4_df2_is_ready(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->dflash2) return 0;
    return ((DFlash2Ctx *)e->dflash2)->ready;
}

size_t q4_df2_weight_bytes(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->dflash2) return 0;
    return ((DFlash2Ctx *)e->dflash2)->weight_bytes;
}

void q4_df2_free(void *handle) {
    q4_df2_free_impl((Q4Engine *)handle);
}

int q4_df2_propose(
    void *handle, int slot, int32_t anchor_tok, int ctx_pos, int block_size,
    int32_t *out_toks, float *out_confs
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->dflash2) return -1;
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df->ready) return -2;
    if (slot < 0 || slot >= e->n_slots) return -3;
    if (block_size < 2 || block_size > DF2_MAX_B) return -4;

    const int P = block_size - 1;
    DF2SlotHost *sh = &df->slots[slot];
    const int eff_ctx = (ctx_pos >= 0) ? ctx_pos : sh->ctx_pos;
    const int eff_win = (sh->win_start <= eff_ctx) ? sh->win_start : eff_ctx;

    static int use_graph = -1;
    if (use_graph < 0) {
        const char *v = getenv("AWZEAL_DF2_GRAPH");
        use_graph = (!v || atoi(v) != 0) ? 1 : 0;
    }

    if (use_graph && !df->gtried[block_size]) {
        df->gtried[block_size] = 1;
        df->h_meta[0] = slot;
        df->h_meta[1] = eff_ctx;
        df->h_meta[2] = eff_win;
        df->h_meta[3] = anchor_tok;
        cudaMemcpyAsync(df->d_meta, df->h_meta, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaStreamSynchronize(e->stream);
        cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal);
        df2_launch_propose_body(e, df, block_size, 0);
        cudaError_t err = cudaStreamEndCapture(e->stream, &df->graph[block_size]);
        if (err == cudaSuccess && cudaGraphInstantiate(&df->gexec[block_size], df->graph[block_size], 0) == cudaSuccess) {
            df->gready[block_size] = 1;
        } else {
            fprintf(stderr, "[awzeal-dflash2] CUDA graph B=%d capture warning (%s) -> eager\n",
                    block_size, cudaGetErrorString(err));
            cudaGetLastError();
        }
    }

    df->h_meta[0] = slot;
    df->h_meta[1] = eff_ctx;
    df->h_meta[2] = eff_win;
    df->h_meta[3] = anchor_tok;
    cudaMemcpyAsync(df->d_meta, df->h_meta, 4 * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);

    if (use_graph && df->gready[block_size]) {
        cudaGraphLaunch(df->gexec[block_size], e->stream);
    } else {
        df2_launch_propose_body(e, df, block_size, 0);
    }

    cudaMemcpyAsync(df->h_out_toks, df->d_out_toks, (size_t)block_size * sizeof(int32_t), cudaMemcpyDeviceToHost, e->stream);
    if (out_confs) {
        cudaMemcpyAsync(df->h_out_confs, df->d_out_confs, (size_t)P * sizeof(float), cudaMemcpyDeviceToHost, e->stream);
    }
    cudaError_t err = cudaStreamSynchronize(e->stream);
    if (err != cudaSuccess) {
        fprintf(stderr, "[awzeal-dflash2] propose sync error: %s\n", cudaGetErrorString(err));
        return -5;
    }
    if (out_toks)  memcpy(out_toks,  df->h_out_toks,  (size_t)block_size * sizeof(int32_t));
    if (out_confs) memcpy(out_confs, df->h_out_confs, (size_t)P * sizeof(float));
    return P;
}

/* Debug/parity helper: commit synthetic context captures + run explicit propose, returning tokens, confs,
 * and optionally normalized proposal hidden states [P, 2048] + top-16 ids/vals for bit-exact oracle tests. */
int q4_df2_debug_forward(
    void *handle, int slot,
    const float *host_cap_ctx, int n_ctx,
    int32_t anchor_tok, int block_size,
    int32_t *out_toks, float *out_confs, float *out_norm_h_opt
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->dflash2) return -1;
    DFlash2Ctx *df = (DFlash2Ctx *)e->dflash2;
    if (!df->ready || block_size < 2 || block_size > DF2_MAX_B) return -2;

    q4_df2_slot_reset_hook(e, slot);
    if (n_ctx > 0 && host_cap_ctx) {
        float *d_tmp = nullptr;
        size_t bytes = (size_t)n_ctx * DF2_FC_IN * sizeof(float);
        if (cudaMalloc(&d_tmp, bytes) != cudaSuccess) return -3;
        cudaMemcpyAsync(d_tmp, host_cap_ctx, bytes, cudaMemcpyHostToDevice, e->stream);
        q4_df2_commit_rows(e, df, slot, 0, d_tmp, n_ctx);
        cudaStreamSynchronize(e->stream);
        cudaFree(d_tmp);
    }
    int rc = q4_df2_propose(handle, slot, anchor_tok, n_ctx, block_size, out_toks, out_confs);
    if (rc < 0) return rc;
    if (out_norm_h_opt) {
        cudaMemcpy(out_norm_h_opt, df->d_norm, (size_t)(block_size - 1) * DF2_H * sizeof(float), cudaMemcpyDeviceToHost);
    }
    return rc;
}

/* Debug helper: read back the last captured [n_rows, 5*2048] target hidden states */
int q4_df2_debug_capture(void *handle, int n_rows, float *host_out) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->d_df2_cap || !host_out || n_rows <= 0 || n_rows > Q4_MAX_B) return -1;
    cudaMemcpy(host_out, e->d_df2_cap, (size_t)n_rows * DF2_FC_IN * sizeof(float), cudaMemcpyDeviceToHost);
    return 0;
}

} /* extern "C" */
