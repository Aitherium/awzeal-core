/* awzeal_mtp.cuh — Clean-Room 1-Layer PTQ1_0 Eagle/MTP Draft Head (~0.25 GiB) for awzeal Lossless Spec-Decode.
 *
 * Included at the end of awzeal_qwen4_v2.cu (before awzeal_spec.cuh in unified builds).
 *
 * Architecture (mtp.0, ~258.3 MiB = 0.252 GiB in .mtp.gguf, 100% lossless via q4_spec_step verify):
 *   1. Eagle Feature Fusion + Multi-Step Conditioning (Q8_0 + F32):
 *        u   = [RMSNorm_h(h_t) || RMSNorm_e(embed(tok_{t+1}))]     in R^4096   (reuses e->tok_embd Q4_K, 0 B dup)
 *        z0  = h_t + W_fc * u + step_emb[s]                         in R^2048
 *   2. 1-Layer Causal GQA Transformer Mixer (16Q / 2KV x 128, QK-RMSNorm, NeoX RoPE-64, base=1e7, Q8_0):
 *        xa  = RMSNorm_attn(z0)
 *        q   = RoPE_64(RMSNorm_q(W_q * xa)),  k = RoPE_64(RMSNorm_k(W_k * xa)),  v = W_v * xa
 *        o   = W_out * SplitKFlashCausalAttn(q, K_cache[<=pos], V_cache[<=pos])
 *        z1  = z0 + o
 *      Note: Because mtp.0 is a 1-layer Eagle block, historical verified positions (< target_pos - 1) ONLY need
 *      (K_cache, V_cache) populated via (norm_h, norm_e, W_fc, step_emb[0], attn_norm, W_k, W_v, attn_k_norm) —
 *      9.56 MiB total weights, adding <0.3 ms across an entire 16K-token prefill and 0 B rollback cost on reject!
 *   3. 16-Expert Top-2 + 1-Shared-Expert Hadamard-512 PTQ1_0 (1.75 bpw) SwiGLU FFN (inter=6144, 133.9 MiB):
 *        xf  = RMSNorm_ffn(z1),  xf_rot = FWHT_512(xf)
 *        (id0, id1, w0, w1), sh_gate = SoftmaxTop2Renorm(W_router * xf), sigmoid(w_sh_inp . xf)
 *        h_next = z1 + w0 * E_{id0}(xf_rot) + w1 * E_{id1}(xf_rot) + sh_gate * E_sh(xf_rot)
 *   4. Full-248,320-Vocab Hadamard-512 PTQ1_0 LM Head + Fused Online-LSE Argmax (106.1 MiB):
 *        xh_rot = FWHT_512(RMSNorm_out(h_next))
 *        (draft_tok[s], draft_prob[s]) = argmax_and_top1_prob(W_lm_head * xh_rot)
 *      All s = 0..n_draft-1 steps execute back-to-back on GPU inside ONE captured CUDA Graph (gexec[n_draft])
 *      with zero mid-draft host syncs (d_cur_tok[0] + d_in_h feed step s+1 directly on device).
 */
#pragma once

#define MTP_E          2048
#define MTP_FC_IN      4096
#define MTP_HQ         16
#define MTP_HKV        2
#define MTP_HD         128
#define MTP_ROT        64
#define MTP_N_EXP      16
#define MTP_TOPK       2
#define MTP_INTER      10752
#define MTP_SH_INTER   10752
#define MTP_B40_HD     256
#define MTP_B40_N_EXP  256
#define MTP_B40_TOPK   8
#define MTP_B40_INTER  512
#define MTP_B40_SPLITS 32
#define MTP_MAX_STEPS  8
#define MTP_MAX_DRAFTS 7
#ifndef MTP_MAX_B
#ifdef Q4_MAX_B
#define MTP_MAX_B      Q4_MAX_B
#else
#define MTP_MAX_B      64
#endif
#endif
#define MTP_SPLITS     16
#define MTP_DEF_KV_WIN 20480
#define MTP_FULL_VOCAB 248320

#ifndef AWZEAL_BLOCK_Q8_0_DEFINED
#define AWZEAL_BLOCK_Q8_0_DEFINED
#pragma pack(push, 1)
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
#pragma pack(pop)
static_assert(sizeof(block_q8_0) == 34, "block_q8_0 must be 34 B");
#endif

struct MtpTensorRec {
    char   name[64];
    void  *d_ptr;
    size_t nbytes;
    int    wtype;
};

struct MtpSlotHost {
    int eagle_kv_pos; /* number of true Eagle KV entries written (next true pos = eagle_kv_pos) */
    int saved_pos;    /* target pos of buffered h in d_saved_h[slot], or -1 if none */
    int kv_win_start; /* earliest valid Eagle KV pos for this slot (handles PrefixKV jumps cleanly) */
};

struct MtpCtx {
    Q4Engine *e;
    int kv_win;       /* ring-buffer length per slot (<= MTP_DEF_KV_WIN) */
    int vocab;        /* active LM-head row count (Q4_VOCAB; 248320 in full builds, 32768/8192 in mini slices) */
    float eps;
    float rope_base;

    /* Uploaded weights (22 tensors, ~258.27 MiB in full-vocab build) */
    float        *norm_h;             /* [2048] F32 */
    float        *norm_e;             /* [2048] F32 */
    block_q8_0   *fc;                 /* [2048, 4096] Q8_0 */
    float        *step_emb;           /* [8, 2048] F32 */
    float        *attn_norm;          /* [2048] F32 */
    block_q8_0   *attn_q;             /* [2048, 2048] Q8_0 */
    block_q8_0   *attn_k;             /* [256, 2048] Q8_0 */
    block_q8_0   *attn_v;             /* [256, 2048] Q8_0 */
    float        *attn_q_norm;        /* [128] F32 */
    float        *attn_k_norm;        /* [128] F32 */
    block_q8_0   *attn_out;           /* [2048, 2048] Q8_0 */
    float        *ffn_norm;           /* [2048] F32 */
    float        *ffn_gate_inp;       /* [16, 2048] F32 */
    block_ptq1_0 *ffn_gate_exps;      /* [16, 6144, 2048] PTQ1_0 */
    block_ptq1_0 *ffn_up_exps;        /* [16, 6144, 2048] PTQ1_0 */
    block_ptq1_0 *ffn_down_exps;      /* [16, 2048, 6144] PTQ1_0 */
    float        *ffn_gate_inp_shexp; /* [2048] F32 */
    block_ptq1_0 *ffn_gate_shexp;     /* [6144, 2048] PTQ1_0 */
    block_ptq1_0 *ffn_up_shexp;       /* [6144, 2048] PTQ1_0 */
    block_ptq1_0 *ffn_down_shexp;     /* [2048, 6144] PTQ1_0 */
    float        *out_norm;           /* [2048] F32 */
    block_ptq1_0 *lm_head;            /* [vocab, 2048] PTQ1_0 */

    /* v2 Upstream Qwen4 `blk.40` MTP weights (is_blk40 == 1, 31 tensors, ~235.54 MiB) */
    int           is_blk40;
    float        *b40_enorm;                /* [2048] F32 */
    float        *b40_hnorm;                /* [8192] F32 */
    block_q8_0   *b40_fc_emb;               /* [2048, 2048] Q8_0 */
    block_q8_0   *b40_fc_hid;               /* [2048, 2048] Q8_0 */
    float        *b40_hc_attn_norm;         /* [8192] F32 */
    uint16_t     *b40_hc_attn_down_inject;  /* [260, 8192] BF16 */
    uint16_t     *b40_hc_attn_up;           /* [8192, 256] BF16 */
    block_q8_0   *b40_attn_q;               /* [8192, 2048] Q8_0 */
    block_q8_0   *b40_attn_k;               /* [512, 2048] Q8_0 */
    block_q8_0   *b40_attn_v;               /* [512, 2048] Q8_0 */
    float        *b40_attn_q_norm;          /* [256] F32 */
    float        *b40_attn_k_norm;          /* [256] F32 */
    block_q8_0   *b40_attn_out;             /* [2048, 4096] Q8_0 */
    uint16_t     *b40_idx_q_proj;           /* [512, 2048] BF16 */
    uint16_t     *b40_idx_k_proj;           /* [128, 2048] BF16 */
    float        *b40_idx_q_norm;           /* [128] F32 */
    float        *b40_idx_k_norm;           /* [128] F32 */
    float        *b40_hc_ffn_norm;          /* [8192] F32 */
    uint16_t     *b40_hc_ffn_down_inject;   /* [260, 8192] BF16 */
    uint16_t     *b40_hc_ffn_up;            /* [8192, 256] BF16 */
    float        *b40_ffn_gate_inp;         /* [256, 2048] F32 */
    block_ptq1_0 *b40_ffn_gate_exps;        /* [256, 512, 2048] PTQ1_0 */
    block_ptq1_0 *b40_ffn_up_exps;          /* [256, 512, 2048] PTQ1_0 */
    block_ptq1_0 *b40_ffn_down_exps;        /* [256, 2048, 512] PTQ1_0 */
    float        *b40_ffn_gate_inp_shexp;   /* [2048] F32 */
    block_q8_0   *b40_ffn_gate_shexp;       /* [512, 2048] Q8_0 */
    block_q8_0   *b40_ffn_up_shexp;         /* [512, 2048] Q8_0 */
    block_q8_0   *b40_ffn_down_shexp;       /* [2048, 512] Q8_0 */
    float        *b40_hc_head_norm;         /* [8192] F32 */
    uint16_t     *b40_hc_head_down;         /* [256, 8192] BF16 */
    uint16_t     *b40_hc_head_up;           /* [8192, 256] BF16 */

    MtpTensorRec  tensors[40];
    int           n_tensors;
    size_t        weight_bytes;
    int           ready;

    /* Per-slot Eagle KV ring cache + saved last target hidden state (+1 dummy slot at e->n_slots) */
    __half       *d_k_cache;          /* [n_slots+1, kv_win, 2, 256] (v1 uses 128, v2 blk.40 uses 256) */
    __half       *d_v_cache;          /* [n_slots+1, kv_win, 2, 256] */
    float        *d_saved_h;          /* [n_slots+1, 8192] (v1 uses 2048, v2 blk.40 uses 8192 HC) */
    MtpSlotHost  *slots;              /* [n_slots+1] */

    /* Batched KV-populate scratch (B <= 16) + isolated prefill HC-out scratch (never touches e->d_*) */
    float        *d_hc_xn;            /* [MTP_MAX_B, 8192] */
    float        *d_hc_lo;            /* [MTP_MAX_B, 256] */
    float        *d_hc_gate;          /* [MTP_MAX_B, 8192] */
    float        *d_batch_h;          /* [MTP_MAX_B, 8192] */
    int32_t      *d_batch_toks;       /* [MTP_MAX_B] */
    int32_t      *d_batch_pos;        /* [MTP_MAX_B] */
    float        *d_cat;              /* [MTP_MAX_B, 4096] */
    float        *d_z;                /* [MTP_MAX_B, 2048] */
    float        *d_xn;               /* [MTP_MAX_B, 2048] */
    float        *d_q;                /* [2048] */
    float        *d_k;                /* [MTP_MAX_B, 512] */
    float        *d_v;                /* [MTP_MAX_B, 512] */

    /* v2 `blk.40` isolated scratch buffers */
    float        *d_b40_hnorm;        /* [MTP_MAX_B, 8192] */
    float        *d_b40_fused_hc;     /* [MTP_MAX_B, 8192] */
    float        *d_b40_lo_inj;       /* [MTP_MAX_B, 260] */
    float        *d_b40_in_hc;        /* [8192]: step 0 = res_hc_{t-1}, step s>0 = hc_hat */
    float        *d_b40_q_full;       /* [8192]: 16 * (256 Q + 256 sigmoid gate) */
    float        *d_b40_attn_o;       /* [4096]: 16 * 256 */
    float        *d_b40_router;       /* [256] */
    int32_t      *d_b40_topk_ids;     /* [8] */
    float        *d_b40_topk_w;       /* [8] */
    float        *d_b40_sh_gate;      /* [1] */
    float        *d_b40_moe_act;      /* [8, 512] */
    float        *d_b40_moe_act_rot;  /* [8, 512] */
    float        *d_b40_sh_act;       /* [512] */

    /* Single-slot CUDA-graphed draft chain scratch */
    float        *d_in_h;             /* [2048]: step 0 = h_{t-1}, step s>0 = h_hat */
    int32_t      *d_cur_tok;          /* [1]: step 0 = pending_tok, step s>0 = draft[s-1] */
    int32_t      *d_meta;             /* [3]: [0]=slot, [1]=base_eagle_pos, [2]=kv_win_start */
    float        *d_part_m;           /* [16, 32] */
    float        *d_part_l;           /* [16, 32] */
    float        *d_part_o;           /* [16, 32, 256] */
    float        *d_attn_o;           /* [2048] */
    float        *d_x_rot;            /* [2048] */
    int32_t      *d_top_ids;          /* [2] */
    float        *d_top_w;            /* [3]: w0, w1, sh_gate */
    float        *d_ffn_act;          /* [3, 6144] */
    float        *d_ffn_act_rot;      /* [3, 6144] */
    float        *d_head_xn;          /* [2048] */
    float        *d_head_rot;         /* [2048] */
    float        *d_lse_max;          /* [512] */
    float        *d_lse_sum;          /* [512] */
    int32_t      *d_lse_idx;          /* [512] */
    int32_t      *d_out_drafts;       /* [MTP_MAX_STEPS] */
    float        *d_out_probs;        /* [MTP_MAX_STEPS] */

    /* Pinned host staging */
    int32_t      *h_meta;             /* [3] */
    int32_t      *h_batch_toks;       /* [MTP_MAX_B] */
    int32_t      *h_batch_pos;        /* [MTP_MAX_B] */
    int32_t      *h_out_drafts;       /* [MTP_MAX_STEPS] */
    float        *h_out_probs;        /* [MTP_MAX_STEPS] */

    /* Captured CUDA Graphs for d = 1..MTP_MAX_DRAFTS sequential neural draft steps + Stage-2 tail graphs (s=1..d-1) */
    cudaGraph_t     graph[MTP_MAX_DRAFTS + 1];
    cudaGraphExec_t gexec[MTP_MAX_DRAFTS + 1];
    int             gready[MTP_MAX_DRAFTS + 1];
    int             gtried[MTP_MAX_DRAFTS + 1];
    cudaGraph_t     gtail[MTP_MAX_DRAFTS + 1];
    cudaGraphExec_t gtail_exec[MTP_MAX_DRAFTS + 1];
    int             gtail_ready[MTP_MAX_DRAFTS + 1];
    int             gtail_tried[MTP_MAX_DRAFTS + 1];
    cudaEvent_t     done_ev;

    /* Telemetry */
    unsigned long long n_propose_calls;
    unsigned long long n_drafted_toks;
};

/* =========================== Q8_0 & MTP Device Helpers =========================== */

static __device__ __forceinline__ float dot_row_q8_0_warp(
    const block_q8_0 * __restrict__ row, const float * __restrict__ x, int K, int lane
) {
    const int nb = K >> 5;
    float acc = 0.0f;
    for (int bi = 0; bi < nb; bi++) {
        const block_q8_0 *blk = row + bi;
        const float d = d_fp16(__ldg(&blk->d));
        const int q = (int)blk->qs[lane];
        acc = fmaf(d * (float)q, x[(bi << 5) + lane], acc);
    }
    return warp_sum(acc);
}

/* Fused [RMSNorm_h(h_in) || RMSNorm_e(dequant_q4k(tok_embd[tok]))] -> d_cat [B, 4096].
 * Grid = (2, B), Block = (256): blockIdx.x == 0 normalizes h_in [2048]; blockIdx.x == 1 dequants tok_embd & normalizes. */
__global__ void k_mtp_fuse_norms_b(
    const float * __restrict__ h_in,           /* [B, 2048] */
    const block_q4_K * __restrict__ tok_embd,  /* [vocab, 2048/256] */
    const int32_t * __restrict__ d_toks,       /* [B] */
    const float * __restrict__ w_norm_h,       /* [2048] */
    const float * __restrict__ w_norm_e,       /* [2048] */
    float * __restrict__ out_cat,              /* [B, 4096] */
    float eps, int vocab_cap
) {
    const int part = blockIdx.x; /* 0 = h, 1 = tok_embd */
    const int b    = blockIdx.y;
    const int tid  = threadIdx.x;
    __shared__ float s_buf[2048];
    __shared__ double s_rms[8];

    double sq = 0.0;
    if (part == 0) {
        const float *hb = h_in + (size_t)b * MTP_E;
        for (int i = tid; i < MTP_E; i += 256) {
            float v = hb[i];
            s_buf[i] = v;
            sq += (double)v * (double)v;
        }
    } else {
        int tok = d_toks[b];
        if (tok < 0) tok = 0;
        if (tok >= vocab_cap) tok %= vocab_cap;
        const block_q4_K *row = tok_embd + (size_t)tok * (MTP_E >> 8);
        int g    = tid >> 6;
        int in_g = tid & 63;
        int sub  = (in_g < 32) ? 0 : 1;
        int l    = in_g & 31;
        #pragma unroll
        for (int bi = 0; bi < (MTP_E >> 8); bi++) {
            const block_q4_K *blk = row + bi;
            float d   = d_fp16(__ldg(&blk->d));
            float min = d_fp16(__ldg(&blk->dmin));
            uint8_t sc, m;
            get_scale_min_k4(g * 2 + sub, blk->scales, sc, m);
            uint8_t qv = __ldg(&blk->qs[g * 32 + l]);
            int q = (sub == 0) ? (qv & 0x0F) : (qv >> 4);
            float v = (d * (float)sc) * (float)q - (min * (float)m);
            int idx = (bi << 8) + tid;
            s_buf[idx] = v;
            sq += (double)v * (double)v;
        }
    }

    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; k++) tot += s_rms[k];
        s_rms[0] = 1.0 / sqrt(tot / (double)MTP_E + (double)eps);
    }
    __syncthreads();

    const float inv_rms = (float)s_rms[0];
    const float *wn = (part == 0) ? w_norm_h : w_norm_e;
    float *dst = out_cat + (size_t)b * MTP_FC_IN + (size_t)part * MTP_E;
    for (int i = tid; i < MTP_E; i += 256) {
        dst[i] = s_buf[i] * inv_rms * wn[i];
    }
}

/* Q8_0 GEMM + optional residual h_in + optional step_emb[step_idx]:
 * Y[b, r] = (res_h ? res_h[b, r] : 0) + (step_row ? step_row[r] : 0) + dot(W[r], X[b]).
 * Grid = ((M + 3)/4), Block = 128 (4 warps). */
template<int B_MAX>
__global__ void k_mtp_gemm_q8_b(
    const block_q8_0 * __restrict__ W,
    const float * __restrict__ X,        /* [B, K] */
    const float * __restrict__ res_h,    /* [B, M] or NULL */
    const float * __restrict__ step_row, /* [M] or NULL */
    float * __restrict__ Y,              /* [B, M] */
    int M, int K, int B, int accum_into_y
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= M) return;
    const int nb = K >> 5;
    const block_q8_0 *row = W + (size_t)r * nb;

    float acc[B_MAX];
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) acc[b] = 0.0f;

    for (int bi = 0; bi < nb; bi++) {
        const block_q8_0 *blk = row + bi;
        const float d = d_fp16(__ldg(&blk->d));
        const float w = d * (float)((int)blk->qs[lane]);
        const int kidx = (bi << 5) + lane;
        #pragma unroll
        for (int b = 0; b < B_MAX; b++) {
            if (b < B) acc[b] = fmaf(w, X[(size_t)b * K + kidx], acc[b]);
        }
    }

    const float sbias = step_row ? step_row[r] : 0.0f;
    #pragma unroll
    for (int b = 0; b < B_MAX; b++) {
        if (b < B) {
            float v = warp_sum(acc[b]) + sbias;
            if (lane == 0) {
                size_t off = (size_t)b * M + r;
                if (res_h) v += res_h[off];
                if (accum_into_y) Y[off] += v;
                else              Y[off]  = v;
            }
        }
    }
}

static inline void mtp_launch_q8_b_tile(
    const block_q8_0 *W, const float *X, const float *res_h, const float *step_row,
    float *Y, int M, int K, int B, int accum_into_y, cudaStream_t st
) {
    int blocks = (M + WARPS_PER_BLK - 1) / WARPS_PER_BLK;
    int tpb = WARPS_PER_BLK * 32;
    if      (B == 1) k_mtp_gemm_q8_b<1> <<<blocks, tpb, 0, st>>>(W, X, res_h, step_row, Y, M, K, 1, accum_into_y);
    else if (B <= 4) k_mtp_gemm_q8_b<4> <<<blocks, tpb, 0, st>>>(W, X, res_h, step_row, Y, M, K, B, accum_into_y);
    else if (B <= 8) k_mtp_gemm_q8_b<8> <<<blocks, tpb, 0, st>>>(W, X, res_h, step_row, Y, M, K, B, accum_into_y);
    else             k_mtp_gemm_q8_b<16><<<blocks, tpb, 0, st>>>(W, X, res_h, step_row, Y, M, K, B, accum_into_y);
}

static inline void mtp_launch_q8_b(
    const block_q8_0 *W, const float *X, const float *res_h, const float *step_row,
    float *Y, int M, int K, int B, int accum_into_y, cudaStream_t st
) {
    for (int off = 0; off < B; off += 16) {
        int b_sub = (B - off > 16) ? 16 : (B - off);
        mtp_launch_q8_b_tile(
            W,
            X + (size_t)off * K,
            res_h ? (res_h + (size_t)off * M) : nullptr,
            step_row,
            Y + (size_t)off * M,
            M, K, b_sub, accum_into_y, st
        );
    }
}

/* Single-stream RMSNorm [B, 2048] + optional fused FWHT-512 output [B, 2048].
 * Grid = (B), Block = (256). */
__global__ void k_mtp_rmsnorm_opt_fwht_b(
    const float * __restrict__ X,     /* [B, 2048] */
    const float * __restrict__ w,     /* [2048] */
    float * __restrict__ out_norm,    /* [B, 2048] */
    float * __restrict__ out_rot,     /* [B, 2048] or NULL */
    float eps
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const float *xb = X + (size_t)b * MTP_E;
    float *yn       = out_norm + (size_t)b * MTP_E;

    double sq = 0.0;
    for (int i = tid; i < MTP_E; i += 256) {
        double v = (double)xb[i];
        sq += v * v;
    }
    __shared__ double s_rms[8];
    __shared__ float  sm[512];
    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; k++) tot += s_rms[k];
        s_rms[0] = 1.0 / sqrt(tot / (double)MTP_E + (double)eps);
    }
    __syncthreads();

    const float sc = (float)s_rms[0];
    if (!out_rot) {
        for (int i = tid; i < MTP_E; i += 256) yn[i] = xb[i] * sc * w[i];
        return;
    }

    float *yr = out_rot + (size_t)b * MTP_E;
    const float inv_s = 0.044194173824159216f; /* 1 / sqrt(512) */
    #pragma unroll
    for (int blk = 0; blk < 4; blk++) {
        int base = blk << 9;
        float v0 = xb[base + tid]       * sc * w[base + tid];
        float v1 = xb[base + tid + 256] * sc * w[base + tid + 256];
        yn[base + tid]       = v0;
        yn[base + tid + 256] = v1;
        sm[tid]       = v0 * inv_s;
        sm[tid + 256] = v1 * inv_s;
        __syncthreads();
        #pragma unroll
        for (int stage = 0; stage < 9; stage++) {
            int h   = 1 << stage;
            int grp = tid >> stage;
            int off = tid & (h - 1);
            int i0  = (grp << (stage + 1)) + off;
            int i1  = i0 + h;
            float u = sm[i0], v = sm[i1];
            sm[i0] = u + v;
            sm[i1] = u - v;
            __syncthreads();
        }
        yr[base + tid]       = sm[tid];
        yr[base + tid + 256] = sm[tid + 256];
        __syncthreads();
    }
}

/* Batched K-only QK-RMSNorm + NeoX RoPE-64 + FP16 Ring KV Store (for historical prefill / verify KV populate).
 * Grid = (MTP_HKV = 2, B), Block = (MTP_HD = 128). */
__global__ void k_mtp_kv_norm_rope_store_b(
    const float * __restrict__ k_cur,     /* [B, 256] */
    const float * __restrict__ v_cur,     /* [B, 256] */
    const float * __restrict__ k_norm,    /* [128] */
    __half * __restrict__ k_cache,        /* [n_slots+1, kv_win, 2, 128] */
    __half * __restrict__ v_cache,        /* [n_slots+1, kv_win, 2, 128] */
    int slot, const int32_t * __restrict__ d_pos,
    int kv_win, float eps, float rope_base
) {
    const int h   = blockIdx.x;
    const int b   = blockIdx.y;
    const int i   = threadIdx.x; /* 0..127 */
    const int pos = d_pos[b];
    if (pos < 0) return;

    const float *kb = k_cur + (size_t)b * (MTP_HKV * MTP_HD) + h * MTP_HD;
    const float *vb = v_cur + (size_t)b * (MTP_HKV * MTP_HD) + h * MTP_HD;

    __shared__ float  s_v[MTP_HD];
    __shared__ double s_rms[4];
    float val = kb[i];
    double sq = (double)val * (double)val;
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0) {
        double tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = 1.0 / sqrt(tot / (double)MTP_HD + (double)eps);
    }
    __syncthreads();
    s_v[i] = val * (float)s_rms[0] * k_norm[i];
    __syncthreads();

    const int half_r = MTP_ROT >> 1; /* 32 */
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)MTP_ROT);
        float sn = sinf((float)theta), cs = cosf((float)theta);
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i]          = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    const int ring = pos % kv_win;
    const size_t off = (((size_t)slot * kv_win + ring) * MTP_HKV + h) * MTP_HD + i;
    k_cache[off] = __float2half(s_v[i]);
    v_cache[off] = __float2half(vb[i]);
}

/* Single-token CUDA-graph-safe QK-RMSNorm + NeoX RoPE-64 + FP16 Ring KV Store (reads slot & base_pos from d_meta).
 * Grid = (MTP_HQ + MTP_HKV = 18), Block = (MTP_HD = 128). */
__global__ void k_mtp_qk_norm_rope_kv_step(
    float * __restrict__ q_cur,           /* [2048] */
    const float * __restrict__ k_cur,     /* [256] */
    const float * __restrict__ v_cur,     /* [256] */
    const float * __restrict__ q_norm,    /* [128] */
    const float * __restrict__ k_norm,    /* [128] */
    __half * __restrict__ k_cache,
    __half * __restrict__ v_cache,
    const int32_t * __restrict__ d_meta,  /* [0]=slot, [1]=base_pos, [2]=kv_win_start */
    int step_s, int kv_win, float eps, float rope_base
) {
    const int bid  = blockIdx.x;
    const int i    = threadIdx.x;
    const int slot = d_meta[0];
    const int pos  = d_meta[1] + step_s;
    const int is_k = (bid >= MTP_HQ);
    const int h    = is_k ? (bid - MTP_HQ) : bid;

    const float *src = is_k ? (k_cur + h * MTP_HD) : (q_cur + h * MTP_HD);
    const float *nw  = is_k ? k_norm : q_norm;

    __shared__ float  s_v[MTP_HD];
    __shared__ double s_rms[4];
    float val = src[i];
    double sq = (double)val * (double)val;
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0) {
        double tot = s_rms[0] + s_rms[1] + s_rms[2] + s_rms[3];
        s_rms[0] = 1.0 / sqrt(tot / (double)MTP_HD + (double)eps);
    }
    __syncthreads();
    s_v[i] = val * (float)s_rms[0] * nw[i];
    __syncthreads();

    const int half_r = MTP_ROT >> 1;
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)MTP_ROT);
        float sn = sinf((float)theta), cs = cosf((float)theta);
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i]          = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (!is_k) {
        q_cur[h * MTP_HD + i] = s_v[i];
    } else if (pos >= 0) {
        const int ring = pos % kv_win;
        const size_t off = (((size_t)slot * kv_win + ring) * MTP_HKV + h) * MTP_HD + i;
        k_cache[off] = __float2half(s_v[i]);
        v_cache[off] = __float2half(v_cur[h * MTP_HD + i]);
    }
}

/* Zero-SMEM, Zero-Barrier 1-Warp Split-K Causal Flash-Decoding for MTP (16 Q heads, 2 KV heads, HD=128).
 * Grid = (MTP_HQ=16, MTP_SPLITS=16), Block = (32). */
__global__ void k_mtp_flash_split_step(
    const float * __restrict__ q_cur,     /* [16, 128] */
    const __half * __restrict__ k_cache,  /* [n_slots+1, kv_win, 2, 128] */
    const __half * __restrict__ v_cache,
    const int32_t * __restrict__ d_meta,  /* [0]=slot, [1]=base_pos, [2]=kv_win_start */
    int step_s, int kv_win,
    float * __restrict__ part_m,          /* [16, 16] */
    float * __restrict__ part_l,          /* [16, 16] */
    float * __restrict__ part_o           /* [16, 16, 128] */
) {
    const int hq    = blockIdx.x;
    const int split = blockIdx.y;
    const int lane  = threadIdx.x; /* 0..31; owns dims 4*lane .. 4*lane+3 */
    const int hkv   = hq >> 3;
    const int slot  = d_meta[0];
    const int pos   = d_meta[1] + step_s;
    int t_start     = pos - kv_win + 1;
    /* 512-token translation-invariant causal Eagle window: keeps RoPE relative distances strictly inside [0, 511]
     * (100% matching training seq_len=512 and O(1) L2-resident KV latency up to 16K..1M context!) */
    if (pos - 511 > t_start) t_start = pos - 511;
    if (t_start < d_meta[2]) t_start = d_meta[2];
    if (t_start < 0)         t_start = 0;

    const float scale = 0.08838834764831845f; /* 1 / sqrt(128) */
    const float4 q4 = *reinterpret_cast<const float4 *>(q_cur + hq * MTP_HD + (lane << 2));
    const float q0 = q4.x * scale, q1 = q4.y * scale, q2 = q4.z * scale, q3 = q4.w * scale;

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    const size_t slot_base = (size_t)slot * kv_win;
    for (int t = t_start + split; t <= pos; t += MTP_SPLITS) {
        const int ring = t % kv_win;
        const size_t base = ((slot_base + ring) * MTP_HKV + hkv) * MTP_HD + (lane << 2);
        const uint2 ku = *reinterpret_cast<const uint2 *>(k_cache + base);
        const __half2 kh01 = *reinterpret_cast<const __half2 *>(&ku.x);
        const __half2 kh23 = *reinterpret_cast<const __half2 *>(&ku.y);
        float2 kf01 = __half22float2(kh01);
        float2 kf23 = __half22float2(kh23);
        float dot = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y;
        dot = warp_sum(dot);

        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float beta  = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        const uint2 vu = *reinterpret_cast<const uint2 *>(v_cache + base);
        const __half2 vh01 = *reinterpret_cast<const __half2 *>(&vu.x);
        const __half2 vh23 = *reinterpret_cast<const __half2 *>(&vu.y);
        float2 vf01 = __half22float2(vh01);
        float2 vf23 = __half22float2(vh23);
        o0 = fmaf(beta, vf01.x, o0 * alpha);
        o1 = fmaf(beta, vf01.y, o1 * alpha);
        o2 = fmaf(beta, vf23.x, o2 * alpha);
        o3 = fmaf(beta, vf23.y, o3 * alpha);
    }

    const int idx = hq * MTP_SPLITS + split;
    if (lane == 0) {
        part_m[idx] = m_i;
        part_l[idx] = l_i;
    }
    *reinterpret_cast<float4 *>(part_o + idx * MTP_HD + (lane << 2)) = make_float4(o0, o1, o2, o3);
}

/* Merge 16 causal splits -> d_attn_o [2048]. Grid = (MTP_HQ=16), Block = (MTP_HD=128). */
__global__ void k_mtp_flash_merge_step(
    const float * __restrict__ part_m,
    const float * __restrict__ part_l,
    const float * __restrict__ part_o,
    float * __restrict__ attn_o
) {
    const int hq = blockIdx.x;
    const int d  = threadIdx.x;
    float m_max = -1.0e30f;
    #pragma unroll
    for (int s = 0; s < MTP_SPLITS; s++) {
        float ms = part_m[hq * MTP_SPLITS + s];
        if (ms > m_max) m_max = ms;
    }
    float sum_l = 0.0f;
    float acc_o = 0.0f;
    #pragma unroll
    for (int s = 0; s < MTP_SPLITS; s++) {
        int idx = hq * MTP_SPLITS + s;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            float w = expf(part_m[idx] - m_max);
            sum_l += ls * w;
            acc_o += part_o[idx * MTP_HD + d] * w;
        }
    }
    attn_o[hq * MTP_HD + d] = (sum_l > 0.0f) ? (acc_o / sum_l) : 0.0f;
}

/* 16-Expert Router Softmax + Top-2 Renorm + Shared Sigmoid Gate in ONE 128-thread block.
 * Grid = (1), Block = (128 = 4 warps). */
__global__ void k_mtp_router_top2_step(
    const float * __restrict__ w_router, /* [16, 2048] */
    const float * __restrict__ w_sh_inp, /* [2048] */
    const float * __restrict__ x,        /* [2048] */
    int32_t * __restrict__ top_ids,      /* [2] */
    float * __restrict__ top_w           /* [3]: w0, w1, sh_gate */
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    __shared__ float s_logits[MTP_N_EXP];
    __shared__ float s_sh[4];

    /* 4 warps compute 4 router rows each = 16 rows */
    #pragma unroll
    for (int m = 0; m < 4; m++) {
        int e = wid * 4 + m;
        const float *row = w_router + (size_t)e * MTP_E;
        float acc = 0.0f;
        for (int i = lane; i < MTP_E; i += 32) acc = fmaf(row[i], x[i], acc);
        acc = warp_sum(acc);
        if (lane == 0) s_logits[e] = acc;
    }

    float sh_part = 0.0f;
    for (int i = threadIdx.x; i < MTP_E; i += 128) sh_part = fmaf(w_sh_inp[i], x[i], sh_part);
    sh_part = warp_sum(sh_part);
    if (lane == 0) s_sh[wid] = sh_part;
    __syncthreads();

    if (threadIdx.x == 0) {
        float sh_sum = s_sh[0] + s_sh[1] + s_sh[2] + s_sh[3];
        float max_v = s_logits[0];
        for (int e = 1; e < MTP_N_EXP; e++) if (s_logits[e] > max_v) max_v = s_logits[e];
        float probs[MTP_N_EXP];
        float psum = 0.0f;
        for (int e = 0; e < MTP_N_EXP; e++) {
            probs[e] = expf(s_logits[e] - max_v);
            psum += probs[e];
        }
        float inv_sum = (psum > 0.0f) ? (1.0f / psum) : 1.0f;
        for (int e = 0; e < MTP_N_EXP; e++) probs[e] *= inv_sum;

        int id0 = 0;
        for (int e = 1; e < MTP_N_EXP; e++) if (probs[e] > probs[id0]) id0 = e;
        int id1 = (id0 == 0) ? 1 : 0;
        for (int e = 0; e < MTP_N_EXP; e++) {
            if (e != id0 && (probs[e] > probs[id1] || (probs[e] == probs[id1] && e < id1))) id1 = e;
        }
        float renorm = probs[id0] + probs[id1];
        float inv_r  = (renorm > 1e-12f) ? (1.0f / renorm) : 0.5f;
        top_ids[0] = id0;
        top_ids[1] = id1;
        top_w[0]   = probs[id0] * inv_r;
        top_w[1]   = probs[id1] * inv_r;
        top_w[2]   = d_sigmoid(sh_sum);
    }
}

/* Fused Top-2 Routed + 1 Shared PTQ1_0 Gate+Up+SwiGLU with SMEM-cached x_rot [2048].
 * Grid = (MTP_INTER / WARPS_PER_BLK = 1536, 3), Block = (128 = 4 warps). */
__global__ void k_mtp_moe_gate_up_swiglu_ptq1(
    const block_ptq1_0 * __restrict__ gate_exps, /* [16, 6144, 16] */
    const block_ptq1_0 * __restrict__ up_exps,   /* [16, 6144, 16] */
    const block_ptq1_0 * __restrict__ gate_sh,   /* [6144, 16] */
    const block_ptq1_0 * __restrict__ up_sh,     /* [6144, 16] */
    const float * __restrict__ x_rot,            /* [2048] */
    const int32_t * __restrict__ top_ids,        /* [2] */
    float * __restrict__ out_act                 /* [3, 6144] */
) {
    __shared__ float sx[MTP_E];
    for (int i = threadIdx.x; i < MTP_E; i += 128) sx[i] = x_rot[i];
    __syncthreads();

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    const int slot = blockIdx.y; /* 0 = exp0, 1 = exp1, 2 = shared */
    if (r >= MTP_INTER) return;

    const size_t nb = MTP_E >> 7; /* 16 blocks per row */
    const block_ptq1_0 *grow, *urow;
    if (slot < 2) {
        int eid = top_ids[slot];
        size_t base = ((size_t)eid * MTP_INTER + r) * nb;
        grow = gate_exps + base;
        urow = up_exps   + base;
    } else {
        size_t base = (size_t)r * nb;
        grow = gate_sh + base;
        urow = up_sh   + base;
    }

    float g = dot_row_ptq1_warp(grow, sx, MTP_E, lane);
    float u = dot_row_ptq1_warp(urow, sx, MTP_E, lane);
    if (lane == 0) out_act[(size_t)slot * MTP_INTER + r] = d_silu(g) * u;
}

/* Fused Top-2 Routed + 1 Shared PTQ1_0 Down-Proj + Residual Combine -> d_in_h (h_next [2048]).
 * Grid = (MTP_E / WARPS_PER_BLK = 512), Block = (128 = 4 warps). */
__global__ void k_mtp_moe_down_combine_ptq1(
    const block_ptq1_0 * __restrict__ down_exps, /* [16, 2048, 48] */
    const block_ptq1_0 * __restrict__ down_sh,   /* [2048, 48] */
    const float * __restrict__ act_rot,          /* [3, 6144] */
    const int32_t * __restrict__ top_ids,        /* [2] */
    const float * __restrict__ top_w,            /* [3]: w0, w1, sh_gate */
    const float * __restrict__ z_res,            /* [2048] */
    float * __restrict__ out_h                   /* [2048] */
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= MTP_E) return;

    const size_t nb = MTP_INTER >> 7; /* 48 blocks per row */
    const int id0 = top_ids[0], id1 = top_ids[1];
    float y0 = dot_row_ptq1_warp(down_exps + ((size_t)id0 * MTP_E + r) * nb, act_rot + 0 * MTP_INTER, MTP_INTER, lane);
    float y1 = dot_row_ptq1_warp(down_exps + ((size_t)id1 * MTP_E + r) * nb, act_rot + 1 * MTP_INTER, MTP_INTER, lane);
    float ys = dot_row_ptq1_warp(down_sh   + (size_t)r * nb,                 act_rot + 2 * MTP_INTER, MTP_INTER, lane);

    if (lane == 0) {
        out_h[r] = z_res[r] + top_w[0] * y0 + top_w[1] * y1 + top_w[2] * ys;
    }
}

/* Elementwise learnable channel gain out[i] = x[i] * scale[i] for shared e->output_w projection (preserves ||h||_2). */
__global__ void k_mtp_elem_scale_2048(
    const float * __restrict__ x,
    const float * __restrict__ scale,
    float * __restrict__ out
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < MTP_E) out[idx] = x[idx] * scale[idx];
}

/* Online Safe-Softmax LSE + Argmax Stage 1 over precomputed e->d_logits [vocab] (for shared Q6_K/Q4_K e->output_w).
 * Grid = (512), Block = (256). */
__global__ void k_mtp_logits_argmax_lse_s1(
    const float * __restrict__ logits,
    int vocab,
    float * __restrict__ out_max,
    float * __restrict__ out_lse,
    int32_t * __restrict__ out_idx
) {
    const int tid  = threadIdx.x;
    const int gtid = blockIdx.x * blockDim.x + tid;
    const int nthr = gridDim.x * blockDim.x; /* 131072 */

    float   t_max = -1.0e30f;
    float   t_sum = 0.0f;
    int32_t t_idx = 0;
    for (int r = gtid; r < vocab; r += nthr) {
        float val = logits[r];
        if (val > t_max) {
            t_sum = t_sum * expf(t_max - val) + 1.0f;
            t_max = val;
            t_idx = r;
        } else {
            t_sum += expf(val - t_max);
        }
    }

    __shared__ float   s_max[256], s_sum[256];
    __shared__ int32_t s_idx[256];
    s_max[tid] = t_max;
    s_sum[tid] = t_sum;
    s_idx[tid] = t_idx;
    __syncthreads();

    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            float m0 = s_max[tid], m1 = s_max[tid + off];
            int32_t i0 = s_idx[tid], i1 = s_idx[tid + off];
            bool pick0 = (m0 > m1 || (m0 == m1 && i0 <= i1));
            float m_hi = pick0 ? m0 : m1;
            int32_t i_hi = pick0 ? i0 : i1;
            float sum = 0.0f;
            if (s_sum[tid] > 0.0f)       sum += s_sum[tid]       * expf(m0 - m_hi);
            if (s_sum[tid + off] > 0.0f) sum += s_sum[tid + off] * expf(m1 - m_hi);
            s_max[tid] = m_hi;
            s_idx[tid] = i_hi;
            s_sum[tid] = sum;
        }
        __syncthreads();
    }

    if (tid == 0) {
        out_max[blockIdx.x] = s_max[0];
        out_lse[blockIdx.x] = s_sum[0];
        out_idx[blockIdx.x] = s_idx[0];
    }
}

/* Fused Full-Vocab Q6_K Shared LM-Head GEMV + Online Safe-Softmax LSE + Argmax Stage 1 (ZERO 1MB d_logits traffic!).
 * 512 persistent blocks x 8 warps (256 threads) = 4096 warps; sx[2048] loaded ONCE per block into SMEM! */
__global__ void k_mtp_q6k_argmax_lse_s1(
    const block_q6_K * __restrict__ W,   /* [vocab, 8] */
    const float * __restrict__ x,        /* [2048] */
    int vocab,
    float * __restrict__ out_max,        /* [512] */
    float * __restrict__ out_lse,        /* [512] */
    int32_t * __restrict__ out_idx       /* [512] */
) {
    __shared__ float sx[MTP_E];
    for (int i = threadIdx.x; i < MTP_E; i += 256) sx[i] = x[i];
    __syncthreads();

    const int wid   = threadIdx.x >> 5; /* 0..7 */
    const int lane  = threadIdx.x & 31;
    const int is    = lane >> 4;
    const int gwarp = (blockIdx.x << 3) + wid;
    const int nwarp = gridDim.x << 3;   /* 4096 */
    const int nb    = MTP_E >> 8;       /* 8 blocks of 256 */

    float   w_max = -1.0e30f;
    float   w_sum = 0.0f;
    int32_t w_idx = 0;

    for (int r = gwarp; r < vocab; r += nwarp) {
        const block_q6_K *row = W + (size_t)r * nb;
        float acc = 0.0f;
        #pragma unroll
        for (int bi = 0; bi < 8; bi++) {
            const block_q6_K *blk = row + bi;
            const float d = d_fp16(__ldg(&blk->d));
            const int kbase = bi << 8;
            #pragma unroll
            for (int half = 0; half < 2; half++) {
                const uint8_t *ql = blk->ql + half * 64;
                const uint8_t *qh = blk->qh + half * 32;
                const int8_t  *sc = blk->scales + half * 8;
                const uint8_t ql0 = __ldg(&ql[lane]);
                const uint8_t ql1 = __ldg(&ql[lane + 32]);
                const uint8_t qhv = __ldg(&qh[lane]);
                const float w1 = d * (float)(sc[is + 0] * ((int)((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32));
                const float w2 = d * (float)(sc[is + 2] * ((int)((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32));
                const float w3 = d * (float)(sc[is + 4] * ((int)((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32));
                const float w4 = d * (float)(sc[is + 6] * ((int)((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32));
                const int kh = kbase + half * 128 + lane;
                acc = fmaf(w1, sx[kh +  0], acc);
                acc = fmaf(w2, sx[kh + 32], acc);
                acc = fmaf(w3, sx[kh + 64], acc);
                acc = fmaf(w4, sx[kh + 96], acc);
            }
        }
        float val = warp_sum(acc);
        if (lane == 0) {
            if (val > w_max) {
                w_sum = w_sum * expf(w_max - val) + 1.0f;
                w_max = val;
                w_idx = r;
            } else {
                w_sum += expf(val - w_max);
            }
        }
    }

    __shared__ float   s_max[8], s_sum[8];
    __shared__ int32_t s_idx[8];
    if (lane == 0) {
        s_max[wid] = w_max;
        s_sum[wid] = w_sum;
        s_idx[wid] = w_idx;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float   b_max = s_max[0];
        int32_t b_idx = s_idx[0];
        for (int w = 1; w < 8; w++) {
            if (s_max[w] > b_max || (s_max[w] == b_max && s_idx[w] < b_idx)) {
                b_max = s_max[w];
                b_idx = s_idx[w];
            }
        }
        float b_sum = 0.0f;
        for (int w = 0; w < 8; w++) {
            if (s_sum[w] > 0.0f) b_sum += s_sum[w] * expf(s_max[w] - b_max);
        }
        out_max[blockIdx.x] = b_max;
        out_lse[blockIdx.x] = b_sum;
        out_idx[blockIdx.x] = b_idx;
    }
}

/* Fused Full-Vocab PTQ1_0 LM-Head GEMV + Online Safe-Softmax LSE + Argmax Stage 1 (ZERO 1MB d_logits traffic!).
 * 512 persistent blocks x 4 warps = 2048 warps; sx[2048] loaded ONCE per block! */
__global__ void k_mtp_lm_head_argmax_lse_s1(
    const block_ptq1_0 * __restrict__ lm_head, /* [vocab, 16] */
    const float * __restrict__ x_rot,          /* [2048] */
    int vocab,
    float * __restrict__ out_max,              /* [512] */
    float * __restrict__ out_lse,              /* [512] */
    int32_t * __restrict__ out_idx             /* [512] */
) {
    __shared__ float sx[MTP_E];
    for (int i = threadIdx.x; i < MTP_E; i += 128) sx[i] = x_rot[i];
    __syncthreads();

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int gwarp = blockIdx.x * WARPS_PER_BLK + wid;
    const int nwarp = gridDim.x * WARPS_PER_BLK; /* 2048 */
    const size_t nb = MTP_E >> 7; /* 16 */

    float   w_max = -1.0e30f;
    float   w_sum = 0.0f;
    int32_t w_idx = 0;

    for (int r = gwarp; r < vocab; r += nwarp) {
        float val = dot_row_ptq1_warp(lm_head + (size_t)r * nb, sx, MTP_E, lane);
        if (lane == 0) {
            if (val > w_max) {
                w_sum = w_sum * expf(w_max - val) + 1.0f;
                w_max = val;
                w_idx = r;
            } else {
                w_sum += expf(val - w_max);
            }
        }
    }

    __shared__ float   s_max[4], s_sum[4];
    __shared__ int32_t s_idx[4];
    if (lane == 0) {
        s_max[wid] = w_max;
        s_sum[wid] = w_sum;
        s_idx[wid] = w_idx;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        float   b_max = s_max[0];
        int32_t b_idx = s_idx[0];
        for (int w = 1; w < 4; w++) {
            if (s_max[w] > b_max || (s_max[w] == b_max && s_idx[w] < b_idx)) {
                b_max = s_max[w];
                b_idx = s_idx[w];
            }
        }
        float b_sum = 0.0f;
        for (int w = 0; w < 4; w++) {
            if (s_sum[w] > 0.0f) b_sum += s_sum[w] * expf(s_max[w] - b_max);
        }
        out_max[blockIdx.x] = b_max;
        out_lse[blockIdx.x] = b_sum;
        out_idx[blockIdx.x] = b_idx;
    }
}

/* Stage-2 reduction over 512 blocks -> writes best token directly to d_cur_tok[0] + d_out_drafts[step_s]
 * and exact top-1 probability p_max to d_out_probs[step_s]. Grid = (1), Block = (512). */
__global__ void k_mtp_lm_head_argmax_lse_s2(
    const float * __restrict__ in_max,
    const float * __restrict__ in_lse,
    const int32_t * __restrict__ in_idx,
    int step_s,
    int32_t * __restrict__ d_cur_tok,
    int32_t * __restrict__ d_out_drafts,
    float * __restrict__ d_out_probs
) {
    const int tid = threadIdx.x; /* 0..511 */
    __shared__ float   s_max[512], s_sum[512];
    __shared__ int32_t s_idx[512];
    s_max[tid] = in_max[tid];
    s_sum[tid] = in_lse[tid];
    s_idx[tid] = in_idx[tid];
    __syncthreads();

    for (int off = 256; off > 0; off >>= 1) {
        if (tid < off) {
            float m0 = s_max[tid], m1 = s_max[tid + off];
            int32_t i0 = s_idx[tid], i1 = s_idx[tid + off];
            float m_hi = (m0 > m1 || (m0 == m1 && i0 <= i1)) ? m0 : m1;
            int32_t i_hi = (m0 > m1 || (m0 == m1 && i0 <= i1)) ? i0 : i1;
            float sum = 0.0f;
            if (s_sum[tid] > 0.0f)       sum += s_sum[tid]       * expf(m0 - m_hi);
            if (s_sum[tid + off] > 0.0f) sum += s_sum[tid + off] * expf(m1 - m_hi);
            s_max[tid] = m_hi;
            s_idx[tid] = i_hi;
            s_sum[tid] = sum;
        }
        __syncthreads();
    }

    if (tid == 0) {
        int32_t best = s_idx[0];
        float prob = (s_sum[0] > 0.0f) ? (1.0f / s_sum[0]) : 0.0f;
        d_cur_tok[0]         = best;
        d_out_drafts[step_s] = best;
        d_out_probs[step_s]  = prob;
    }
}

__global__ void k_mtp_f32_to_bf16(const float * __restrict__ src, uint16_t * __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t u = __float_as_uint(src[i]);
        u += 0x7FFFu + ((u >> 16) & 1u); /* IEEE round-to-nearest-even */
        dst[i] = (uint16_t)(u >> 16);
    }
}

/* =========================== v2 Upstream Qwen4 `blk.40` MTP Kernels =========================== */

/* Dequantize Q4_K e->tok_embd[d_toks[b]] + RMSNorm-2048 with b40_enorm -> out_enorm [B, 2048]. Grid=(B), Block=(256). */
__global__ void k_b40_enorm_q4k_b(
    const block_q4_K * __restrict__ tok_embd,
    const int32_t * __restrict__ d_toks,
    const float * __restrict__ w_enorm,
    float * __restrict__ out_enorm,
    float eps, int vocab_cap
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    __shared__ float  s_buf[MTP_E];
    __shared__ double s_rms[8];

    int tok = d_toks[b];
    if (tok < 0) tok = 0;
    if (tok >= vocab_cap) tok %= vocab_cap;
    const block_q4_K *row = tok_embd + (size_t)tok * (MTP_E >> 8);
    int g    = tid >> 6;
    int in_g = tid & 63;
    int sub  = (in_g < 32) ? 0 : 1;
    int l    = in_g & 31;
    double sq = 0.0;
    #pragma unroll
    for (int bi = 0; bi < (MTP_E >> 8); bi++) {
        const block_q4_K *blk = row + bi;
        float d   = d_fp16(__ldg(&blk->d));
        float min = d_fp16(__ldg(&blk->dmin));
        uint8_t sc, m;
        get_scale_min_k4(g * 2 + sub, blk->scales, sc, m);
        uint8_t qv = __ldg(&blk->qs[g * 32 + l]);
        int q = (sub == 0) ? (qv & 0x0F) : (qv >> 4);
        float v = (d * (float)sc) * (float)q - (min * (float)m);
        int idx = (bi << 8) + tid;
        s_buf[idx] = v;
        sq += (double)v * (double)v;
    }
    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; k++) tot += s_rms[k];
        s_rms[0] = 1.0 / sqrt(tot / (double)MTP_E + (double)eps);
    }
    __syncthreads();
    const float inv_rms = (float)s_rms[0];
    float *dst = out_enorm + (size_t)b * MTP_E;
    for (int i = tid; i < MTP_E; i += 256) dst[i] = s_buf[i] * inv_rms * w_enorm[i];
}

/* Full 8192-dim ungrouped RMSNorm (Qwen4ExpRMSNorm(8192, group_size=None)) -> out_hnorm [B, 8192]. Grid=(B), Block=(256). */
__global__ void k_b40_hnorm_8192_b(
    const float * __restrict__ hc_in,     /* [B, 8192] */
    const float * __restrict__ w_hnorm,   /* [8192] */
    float * __restrict__ out_hnorm,       /* [B, 8192] */
    float eps
) {
    const int b   = blockIdx.x;
    const int tid = threadIdx.x;
    const float *src = hc_in + (size_t)b * Q4_HC_DIM;
    float *dst       = out_hnorm + (size_t)b * Q4_HC_DIM;
    __shared__ double s_rms[8];

    double sq = 0.0;
    for (int i = tid; i < Q4_HC_DIM; i += 256) {
        double v = (double)src[i];
        sq += v * v;
    }
    int lane = tid & 31, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (tid == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; k++) tot += s_rms[k];
        s_rms[0] = 1.0 / sqrt(tot / (double)Q4_HC_DIM + (double)eps);
    }
    __syncthreads();
    const float inv_rms = (float)s_rms[0];
    for (int i = tid; i < Q4_HC_DIM; i += 256) dst[i] = src[i] * inv_rms * w_hnorm[i];
}

/* Broadcast-add projected_embedding [B, 2048] across all 4 HyperConnection streams of fused_hc [B, 4, 2048].
 * Grid = (8, 4 * B), Block = (256). */
__global__ void k_b40_add_pe_streams_b(
    const float * __restrict__ pe,        /* [B, 2048] */
    float * __restrict__ fused_hc         /* [4 * B, 2048] */
) {
    const int i  = blockIdx.x * 256 + threadIdx.x;
    const int bs = blockIdx.y;
    const int b  = bs >> 2;
    if (i < MTP_E) fused_hc[(size_t)bs * MTP_E + i] += pe[(size_t)b * MTP_E + i];
}

/* Batched K-only QK-RMSNorm-256 + NeoX RoPE-64 + FP16 Ring KV Store for blk.40 (HD=256).
 * Grid = (2, B), Block = (256). */
__global__ void k_b40_kv_norm_rope_store_b(
    const float * __restrict__ k_cur,     /* [B, 512] */
    const float * __restrict__ v_cur,     /* [B, 512] */
    const float * __restrict__ k_norm,    /* [256] */
    __half * __restrict__ k_cache,        /* [n_slots+1, kv_win, 2, 256] */
    __half * __restrict__ v_cache,        /* [n_slots+1, kv_win, 2, 256] */
    int slot, const int32_t * __restrict__ d_pos,
    int kv_win, float eps, float rope_base
) {
    const int h   = blockIdx.x;
    const int b   = blockIdx.y;
    const int i   = threadIdx.x; /* 0..255 */
    const int pos = d_pos[b];
    if (pos < 0) return;

    const float *kb = k_cur + (size_t)b * (MTP_HKV * MTP_B40_HD) + h * MTP_B40_HD;
    const float *vb = v_cur + (size_t)b * (MTP_HKV * MTP_B40_HD) + h * MTP_B40_HD;

    __shared__ float  s_v[MTP_B40_HD];
    __shared__ double s_rms[8];
    float val = kb[i];
    double sq = (double)val * (double)val;
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; k++) tot += s_rms[k];
        s_rms[0] = 1.0 / sqrt(tot / (double)MTP_B40_HD + (double)eps);
    }
    __syncthreads();
    s_v[i] = val * (float)s_rms[0] * k_norm[i];
    __syncthreads();

    const int half_r = MTP_ROT >> 1; /* 32 */
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)MTP_ROT);
        float sn = sinf((float)theta), cs = cosf((float)theta);
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i]          = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    const int ring = pos % kv_win;
    const size_t off = (((size_t)slot * kv_win + ring) * MTP_HKV + h) * MTP_B40_HD + i;
    k_cache[off] = __float2half(s_v[i]);
    v_cache[off] = __float2half(vb[i]);
}

/* Single-token CUDA-graph-safe QK-RMSNorm-256 + NeoX RoPE-64 + FP16 Ring KV Store for blk.40 (q_full has [Q(256), Gate(256)]).
 * Grid = (18), Block = (256). */
__global__ void k_b40_qk_norm_rope_kv_step(
    float * __restrict__ q_full,          /* [16, 512]: [Q(256), Gate(256)] per head */
    const float * __restrict__ k_cur,     /* [2, 256] */
    const float * __restrict__ v_cur,     /* [2, 256] */
    const float * __restrict__ q_norm,    /* [256] */
    const float * __restrict__ k_norm,    /* [256] */
    __half * __restrict__ k_cache,
    __half * __restrict__ v_cache,
    const int32_t * __restrict__ d_meta,
    int step_s, int kv_win, float eps, float rope_base
) {
    const int bid  = blockIdx.x;
    const int i    = threadIdx.x; /* 0..255 */
    const int slot = d_meta[0];
    const int pos  = d_meta[1] + step_s;
    const int is_k = (bid >= MTP_HQ);
    const int h    = is_k ? (bid - MTP_HQ) : bid;

    const float *src = is_k ? (k_cur + h * MTP_B40_HD) : (q_full + h * (2 * MTP_B40_HD));
    const float *nw  = is_k ? k_norm : q_norm;

    __shared__ float  s_v[MTP_B40_HD];
    __shared__ double s_rms[8];
    float val = src[i];
    double sq = (double)val * (double)val;
    int lane = i & 31, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0) {
        double tot = 0.0;
        #pragma unroll
        for (int k = 0; k < 8; k++) tot += s_rms[k];
        s_rms[0] = 1.0 / sqrt(tot / (double)MTP_B40_HD + (double)eps);
    }
    __syncthreads();
    s_v[i] = val * (float)s_rms[0] * nw[i];
    __syncthreads();

    const int half_r = MTP_ROT >> 1;
    if (i < half_r) {
        double theta = (double)pos * pow((double)rope_base, -2.0 * (double)i / (double)MTP_ROT);
        float sn = sinf((float)theta), cs = cosf((float)theta);
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i]          = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    if (!is_k) {
        q_full[h * (2 * MTP_B40_HD) + i] = s_v[i];
    } else if (pos >= 0) {
        const int ring = pos % kv_win;
        const size_t off = (((size_t)slot * kv_win + ring) * MTP_HKV + h) * MTP_B40_HD + i;
        k_cache[off] = __float2half(s_v[i]);
        v_cache[off] = __float2half(v_cur[h * MTP_B40_HD + i]);
    }
}

/* Zero-SMEM, Zero-Barrier 1-Warp 32-Split Causal Flash-Decoding for blk.40 (16 Q, 2 KV, HD=256).
 * Grid = (16, 32), Block = (32). Each lane owns 8 dims (lane*8 .. lane*8+7) via 128-bit uint4 FP16 loads! */
__global__ void k_b40_flash_split_step(
    const float * __restrict__ q_full,    /* [16, 512] */
    const __half * __restrict__ k_cache,  /* [n_slots+1, kv_win, 2, 256] */
    const __half * __restrict__ v_cache,
    const int32_t * __restrict__ d_meta,
    int step_s, int kv_win,
    float * __restrict__ part_m,          /* [16, 32] */
    float * __restrict__ part_l,          /* [16, 32] */
    float * __restrict__ part_o           /* [16, 32, 256] */
) {
    const int hq    = blockIdx.x;
    const int split = blockIdx.y;
    const int lane  = threadIdx.x; /* 0..31; owns dims 8*lane .. 8*lane+7 */
    const int hkv   = hq >> 3;
    const int slot  = d_meta[0];
    const int pos   = d_meta[1] + step_s;
    int t_start     = pos - kv_win + 1;
    if (t_start < d_meta[2]) t_start = d_meta[2];
    if (t_start < 0)         t_start = 0;

    const float scale = 0.0625f; /* 1 / sqrt(256) */
    const float *qh = q_full + hq * (2 * MTP_B40_HD) + (lane << 3);
    const float4 qa = *reinterpret_cast<const float4 *>(qh + 0);
    const float4 qb = *reinterpret_cast<const float4 *>(qh + 4);
    const float q0 = qa.x * scale, q1 = qa.y * scale, q2 = qa.z * scale, q3 = qa.w * scale;
    const float q4 = qb.x * scale, q5 = qb.y * scale, q6 = qb.z * scale, q7 = qb.w * scale;

    float m_i = -1.0e30f;
    float l_i = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    const size_t slot_base = (size_t)slot * kv_win;
    for (int t = t_start + split; t <= pos; t += MTP_B40_SPLITS) {
        const int ring = t % kv_win;
        const size_t base = ((slot_base + ring) * MTP_HKV + hkv) * MTP_B40_HD + (lane << 3);
        const uint4 ku = *reinterpret_cast<const uint4 *>(k_cache + base);
        float2 kf01 = __half22float2(*reinterpret_cast<const __half2 *>(&ku.x));
        float2 kf23 = __half22float2(*reinterpret_cast<const __half2 *>(&ku.y));
        float2 kf45 = __half22float2(*reinterpret_cast<const __half2 *>(&ku.z));
        float2 kf67 = __half22float2(*reinterpret_cast<const __half2 *>(&ku.w));
        float dot = q0 * kf01.x + q1 * kf01.y + q2 * kf23.x + q3 * kf23.y
                  + q4 * kf45.x + q5 * kf45.y + q6 * kf67.x + q7 * kf67.y;
        dot = warp_sum(dot);

        float m_new = fmaxf(m_i, dot);
        float alpha = expf(m_i - m_new);
        float beta  = expf(dot - m_new);
        l_i = l_i * alpha + beta;
        m_i = m_new;

        const uint4 vu = *reinterpret_cast<const uint4 *>(v_cache + base);
        float2 vf01 = __half22float2(*reinterpret_cast<const __half2 *>(&vu.x));
        float2 vf23 = __half22float2(*reinterpret_cast<const __half2 *>(&vu.y));
        float2 vf45 = __half22float2(*reinterpret_cast<const __half2 *>(&vu.z));
        float2 vf67 = __half22float2(*reinterpret_cast<const __half2 *>(&vu.w));
        o0 = fmaf(beta, vf01.x, o0 * alpha);
        o1 = fmaf(beta, vf01.y, o1 * alpha);
        o2 = fmaf(beta, vf23.x, o2 * alpha);
        o3 = fmaf(beta, vf23.y, o3 * alpha);
        o4 = fmaf(beta, vf45.x, o4 * alpha);
        o5 = fmaf(beta, vf45.y, o5 * alpha);
        o6 = fmaf(beta, vf67.x, o6 * alpha);
        o7 = fmaf(beta, vf67.y, o7 * alpha);
    }

    const int idx = hq * MTP_B40_SPLITS + split;
    if (lane == 0) {
        part_m[idx] = m_i;
        part_l[idx] = l_i;
    }
    float *po = part_o + (size_t)idx * MTP_B40_HD + (lane << 3);
    *reinterpret_cast<float4 *>(po + 0) = make_float4(o0, o1, o2, o3);
    *reinterpret_cast<float4 *>(po + 4) = make_float4(o4, o5, o6, o7);
}

/* Merge 32 causal splits + apply Qwen4 per-dim sigmoid output gate -> d_b40_attn_o [4096].
 * Grid = (16), Block = (256). */
__global__ void k_b40_flash_merge_gate_step(
    const float * __restrict__ part_m,
    const float * __restrict__ part_l,
    const float * __restrict__ part_o,
    const float * __restrict__ q_full,
    float * __restrict__ attn_o
) {
    const int hq = blockIdx.x;
    const int d  = threadIdx.x;
    float m_max = -1.0e30f;
    #pragma unroll
    for (int s = 0; s < MTP_B40_SPLITS; s++) {
        float ms = part_m[hq * MTP_B40_SPLITS + s];
        if (ms > m_max) m_max = ms;
    }
    float sum_l = 0.0f;
    float acc_o = 0.0f;
    #pragma unroll
    for (int s = 0; s < MTP_B40_SPLITS; s++) {
        int idx = hq * MTP_B40_SPLITS + s;
        float ls = part_l[idx];
        if (ls > 0.0f) {
            float w = expf(part_m[idx] - m_max);
            sum_l += ls * w;
            acc_o += part_o[(size_t)idx * MTP_B40_HD + d] * w;
        }
    }
    float val = (sum_l > 0.0f) ? (acc_o / sum_l) : 0.0f;
    float g   = d_sigmoid(q_full[hq * (2 * MTP_B40_HD) + MTP_B40_HD + d]);
    attn_o[hq * MTP_B40_HD + d] = val * g;
}

/* Shared-expert Q8_0 Gate+Up+SwiGLU for blk.40 (inter=512). Grid = (512 / 4 = 128), Block = (128). */
__global__ void k_b40_shexp_gate_up_swiglu_q8(
    const block_q8_0 * __restrict__ W_gate,
    const block_q8_0 * __restrict__ W_up,
    const float * __restrict__ x,      /* [2048] */
    float * __restrict__ sh_act        /* [512] */
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= MTP_B40_INTER) return;
    const size_t nb = MTP_E >> 5; /* 64 blocks of 32 */
    float g = dot_row_q8_0_warp(W_gate + (size_t)r * nb, x, MTP_E, lane);
    float u = dot_row_q8_0_warp(W_up   + (size_t)r * nb, x, MTP_E, lane);
    if (lane == 0) sh_act[r] = d_silu(g) * u;
}

/* Top-8 Routed PTQ1_0 + 1 Shared Q8_0 Down-Proj Combine for blk.40 (inter=512 -> out [2048]).
 * Grid = (2048 / 4 = 512), Block = (128). */
__global__ void k_b40_moe_down_combine(
    const block_ptq1_0 * __restrict__ W_down_exps, /* [256, 2048, 4] */
    const block_q8_0   * __restrict__ W_down_sh,   /* [2048, 16] */
    const float * __restrict__ moe_act_rot,        /* [8, 512] */
    const float * __restrict__ sh_act,             /* [512] */
    const int32_t * __restrict__ topk_ids,         /* [8] */
    const float * __restrict__ topk_w,             /* [8] */
    const float * __restrict__ sh_gate,            /* [1] */
    float * __restrict__ out_blk                   /* [2048] */
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= MTP_E) return;

    const size_t nb_ptq = MTP_B40_INTER >> 7; /* 4 blocks of 128 */
    float sum = 0.0f;
    #pragma unroll
    for (int k = 0; k < MTP_B40_TOPK; k++) {
        int eid = topk_ids[k];
        float yk = dot_row_ptq1_warp(
            W_down_exps + ((size_t)eid * MTP_E + r) * nb_ptq,
            moe_act_rot + (size_t)k * MTP_B40_INTER,
            MTP_B40_INTER,
            lane
        );
        if (lane == 0) sum += topk_w[k] * yk;
    }
    const size_t nb_q8 = MTP_B40_INTER >> 5; /* 16 blocks of 32 */
    float ys = dot_row_q8_0_warp(W_down_sh + (size_t)r * nb_q8, sh_act, MTP_B40_INTER, lane);
    if (lane == 0) {
        out_blk[r] = sum + sh_gate[0] * ys;
    }
}

/* =========================== Host Orchestration & Engine Hooks =========================== */

/* Isolated final-HC collapse on e->d_res_hc [B, 8192] -> out_h [B, 2048], touching ZERO e->d_* scratch buffers! */
static void mtp_compute_target_h_from_res_hc(Q4Engine *e, MtpCtx *mc, int B, float *out_h) {
    cudaStream_t st = e->stream;
    const float inv_hc = 1.0f / (float)Q4_HC;
    k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(e->d_res_hc, e->out_hc_norm, mc->d_hc_xn, Q4_E, Q4_HC, e->eps);
    launch_gemm_b(e->out_hc_down, GGML_BF16, mc->d_hc_xn, mc->d_hc_lo, Q4_HC_LR, Q4_HC_DIM, B, inv_hc, st);
    k_silu_inplace_b<<<dim3(1, B), 256, 0, st>>>(mc->d_hc_lo, Q4_HC_LR, Q4_HC_LR);
    launch_gemm_b(e->out_hc_up, GGML_BF16, mc->d_hc_lo, mc->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
    k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(mc->d_hc_xn, mc->d_hc_gate, out_h, Q4_E, Q4_HC);
}

/* Fused B-row NextN input projection for blk.40:
 *   pe = fc_emb * RMSNorm_2048(embed(toks), enorm)             [B, 2048]
 *   ph = fc_hid * RMSNorm_8192(hc_in, hnorm).reshape(4*B,2048) [4*B, 2048]
 *   out_fused_hc[b, s, :] = pe[b, :] + ph[4*b + s, :]          [B, 8192] */
static void b40_fuse_inputs_batch(Q4Engine *e, MtpCtx *mc, const float *d_hc_in, const int32_t *d_toks, int B, float *d_out_hc) {
    cudaStream_t st = e->stream;
    k_b40_enorm_q4k_b<<<B, 256, 0, st>>>(
        (const block_q4_K *)e->tok_embd, d_toks, mc->b40_enorm, mc->d_xn, mc->eps, Q4_VOCAB);
    mtp_launch_q8_b(mc->b40_fc_emb, mc->d_xn, nullptr, nullptr, mc->d_z, MTP_E, MTP_E, B, 0, st);

    k_b40_hnorm_8192_b<<<B, 256, 0, st>>>(d_hc_in, mc->b40_hnorm, mc->d_b40_hnorm, mc->eps);
    /* Chunk 4*B streams in groups of <=16 so k_mtp_gemm_q8_b<16> covers all 4*B streams up to B=16 (64 streams). */
    int tot_streams = 4 * B;
    int done_s = 0;
    while (done_s < tot_streams) {
        int sb = tot_streams - done_s;
        if (sb > 16) sb = 16;
        mtp_launch_q8_b(
            mc->b40_fc_hid,
            mc->d_b40_hnorm + (size_t)done_s * MTP_E,
            nullptr, nullptr,
            d_out_hc + (size_t)done_s * MTP_E,
            MTP_E, MTP_E, sb, 0, st
        );
        done_s += sb;
    }
    k_b40_add_pe_streams_b<<<dim3(MTP_E / 256, 4 * B), 256, 0, st>>>(mc->d_z, d_out_hc);
}

/* Populate Eagle KV cache for B historical pairs (d_batch_h[b], d_batch_toks[b]) at Eagle positions d_batch_pos[b]. */
static void mtp_populate_kv_batch(Q4Engine *e, MtpCtx *mc, int slot, int B) {
    if (B <= 0 || !mc->ready) return;
    cudaStream_t st = e->stream;
    if (mc->is_blk40) {
        const float inv_hc = 1.0f / (float)Q4_HC;
        b40_fuse_inputs_batch(e, mc, mc->d_batch_h, mc->d_batch_toks, B, mc->d_b40_fused_hc);
        k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, st>>>(
            mc->d_b40_fused_hc, mc->b40_hc_attn_norm, mc->d_hc_xn, Q4_E, Q4_HC, mc->eps);
        launch_gemm_b(mc->b40_hc_attn_down_inject, GGML_BF16, mc->d_hc_xn, mc->d_b40_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, B, inv_hc, st);
        k_silu_compact_b<<<B, 256, 0, st>>>(mc->d_b40_lo_inj, mc->d_hc_lo, Q4_HC_LR, Q4_HC_LR + Q4_HC);
        launch_gemm_b(mc->b40_hc_attn_up, GGML_BF16, mc->d_hc_lo, mc->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, st);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, st>>>(mc->d_hc_xn, mc->d_hc_gate, mc->d_xn, Q4_E, Q4_HC);
        mtp_launch_q8_b(mc->b40_attn_k, mc->d_xn, nullptr, nullptr, mc->d_k, MTP_HKV * MTP_B40_HD, MTP_E, B, 0, st);
        mtp_launch_q8_b(mc->b40_attn_v, mc->d_xn, nullptr, nullptr, mc->d_v, MTP_HKV * MTP_B40_HD, MTP_E, B, 0, st);
        k_b40_kv_norm_rope_store_b<<<dim3(MTP_HKV, B), MTP_B40_HD, 0, st>>>(
            mc->d_k, mc->d_v, mc->b40_attn_k_norm, mc->d_k_cache, mc->d_v_cache,
            slot, mc->d_batch_pos, mc->kv_win, mc->eps, mc->rope_base);
        return;
    }
    k_mtp_fuse_norms_b<<<dim3(2, B), 256, 0, st>>>(
        mc->d_batch_h, (const block_q4_K *)e->tok_embd, mc->d_batch_toks,
        mc->norm_h, mc->norm_e, mc->d_cat, mc->eps, Q4_VOCAB);
    mtp_launch_q8_b(mc->fc, mc->d_cat, mc->d_batch_h, mc->step_emb, mc->d_z, MTP_E, MTP_FC_IN, B, 0, st);
    k_mtp_rmsnorm_opt_fwht_b<<<B, 256, 0, st>>>(mc->d_z, mc->attn_norm, mc->d_xn, nullptr, mc->eps);
    mtp_launch_q8_b(mc->attn_k, mc->d_xn, nullptr, nullptr, mc->d_k, MTP_HKV * MTP_HD, MTP_E, B, 0, st);
    mtp_launch_q8_b(mc->attn_v, mc->d_xn, nullptr, nullptr, mc->d_v, MTP_HKV * MTP_HD, MTP_E, B, 0, st);
    k_mtp_kv_norm_rope_store_b<<<dim3(MTP_HKV, B), MTP_HD, 0, st>>>(
        mc->d_k, mc->d_v, mc->attn_k_norm, mc->d_k_cache, mc->d_v_cache,
        slot, mc->d_batch_pos, mc->kv_win, mc->eps, mc->rope_base);
}

/* Launch ONE full autoregressive upstream Qwen4 `blk.40` draft step s (CUDA-graphable). */
static void b40_launch_one_draft_step(Q4Engine *e, MtpCtx *mc, int step_s) {
    cudaStream_t st = e->stream;
    const float inv_hc = 1.0f / (float)Q4_HC;

    /* 1. NextN 4-stream HC fusion: (d_b40_in_hc [8192], d_cur_tok[0]) -> d_b40_in_hc [8192] */
    b40_fuse_inputs_batch(e, mc, mc->d_b40_in_hc, mc->d_cur_tok, 1, mc->d_b40_fused_hc);

    /* 2. HC Attn Mix -> Causal GQA (16Q / 2KV x 256, QK-Norm, RoPE-64, Sigmoid Gate) -> HC Attn Combine */
    k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(
        mc->d_b40_fused_hc, mc->b40_hc_attn_norm, mc->d_hc_xn, Q4_E, Q4_HC, mc->eps);
    launch_gemm_b(mc->b40_hc_attn_down_inject, GGML_BF16, mc->d_hc_xn, mc->d_b40_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, 1, inv_hc, st);
    k_silu_compact_b<<<1, 256, 0, st>>>(mc->d_b40_lo_inj, mc->d_hc_lo, Q4_HC_LR, Q4_HC_LR + Q4_HC);
    launch_gemm_b(mc->b40_hc_attn_up, GGML_BF16, mc->d_hc_lo, mc->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1, 1.0f, st);
    k_hc_pre_mix_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(mc->d_hc_xn, mc->d_hc_gate, mc->d_xn, Q4_E, Q4_HC);

    mtp_launch_q8_b(mc->b40_attn_q, mc->d_xn, nullptr, nullptr, mc->d_b40_q_full, 2 * MTP_HQ * MTP_B40_HD, MTP_E, 1, 0, st);
    mtp_launch_q8_b(mc->b40_attn_k, mc->d_xn, nullptr, nullptr, mc->d_k,          MTP_HKV * MTP_B40_HD,    MTP_E, 1, 0, st);
    mtp_launch_q8_b(mc->b40_attn_v, mc->d_xn, nullptr, nullptr, mc->d_v,          MTP_HKV * MTP_B40_HD,    MTP_E, 1, 0, st);
    k_b40_qk_norm_rope_kv_step<<<MTP_HQ + MTP_HKV, MTP_B40_HD, 0, st>>>(
        mc->d_b40_q_full, mc->d_k, mc->d_v, mc->b40_attn_q_norm, mc->b40_attn_k_norm,
        mc->d_k_cache, mc->d_v_cache, mc->d_meta, step_s, mc->kv_win, mc->eps, mc->rope_base);
    k_b40_flash_split_step<<<dim3(MTP_HQ, MTP_B40_SPLITS), 32, 0, st>>>(
        mc->d_b40_q_full, mc->d_k_cache, mc->d_v_cache, mc->d_meta, step_s, mc->kv_win,
        mc->d_part_m, mc->d_part_l, mc->d_part_o);
    k_b40_flash_merge_gate_step<<<MTP_HQ, MTP_B40_HD, 0, st>>>(
        mc->d_part_m, mc->d_part_l, mc->d_part_o, mc->d_b40_q_full, mc->d_b40_attn_o);
    mtp_launch_q8_b(mc->b40_attn_out, mc->d_b40_attn_o, nullptr, nullptr, mc->d_z, MTP_E, MTP_HQ * MTP_B40_HD, 1, 0, st);
    k_hc_combine_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(
        mc->d_b40_fused_hc, mc->d_z, mc->d_b40_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);

    /* 3. HC FFN Mix -> 256-Expert Top-8 PTQ1_0 + 1-Shared Q8_0 SwiGLU (inter=512) -> HC FFN Combine into d_b40_in_hc */
    k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(
        mc->d_b40_fused_hc, mc->b40_hc_ffn_norm, mc->d_hc_xn, Q4_E, Q4_HC, mc->eps);
    launch_gemm_b(mc->b40_hc_ffn_down_inject, GGML_BF16, mc->d_hc_xn, mc->d_b40_lo_inj, Q4_HC_LR + Q4_HC, Q4_HC_DIM, 1, inv_hc, st);
    k_silu_compact_b<<<1, 256, 0, st>>>(mc->d_b40_lo_inj, mc->d_hc_lo, Q4_HC_LR, Q4_HC_LR + Q4_HC);
    launch_gemm_b(mc->b40_hc_ffn_up, GGML_BF16, mc->d_hc_lo, mc->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1, 1.0f, st);
    k_hc_pre_mix_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(mc->d_hc_xn, mc->d_hc_gate, mc->d_xn, Q4_E, Q4_HC);

    launch_gemm_b(mc->b40_ffn_gate_inp, GGML_F32, mc->d_xn, mc->d_b40_router, MTP_B40_N_EXP, MTP_E, 1, 1.0f, st);
    k_moe_router_select_and_shgate_b<<<1, 256, 0, st>>>(
        mc->d_b40_router, mc->b40_ffn_gate_inp_shexp, mc->d_xn,
        mc->d_b40_topk_ids, mc->d_b40_topk_w, mc->d_b40_sh_gate, MTP_B40_N_EXP);
    k_fwht_512_b<<<dim3(MTP_E / 512, 1), 256, 0, st>>>(mc->d_xn, mc->d_x_rot, MTP_E / 512, MTP_E);
    k_moe_gate_up_swiglu_ptq1_b<<<dim3((MTP_B40_TOPK * MTP_B40_INTER) / WARPS_PER_BLK, 1), WARPS_PER_BLK * 32, 0, st>>>(
        mc->b40_ffn_gate_exps, mc->b40_ffn_up_exps, mc->d_x_rot, mc->d_b40_topk_ids, mc->d_b40_moe_act);
    k_b40_shexp_gate_up_swiglu_q8<<<MTP_B40_INTER / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
        mc->b40_ffn_gate_shexp, mc->b40_ffn_up_shexp, mc->d_xn, mc->d_b40_sh_act);
    k_fwht_512_b<<<dim3(MTP_B40_TOPK, 1), 256, 0, st>>>(
        mc->d_b40_moe_act, mc->d_b40_moe_act_rot, MTP_B40_TOPK, MTP_B40_TOPK * MTP_B40_INTER);
    k_b40_moe_down_combine<<<MTP_E / WARPS_PER_BLK, WARPS_PER_BLK * 32, 0, st>>>(
        mc->b40_ffn_down_exps, mc->b40_ffn_down_shexp, mc->d_b40_moe_act_rot, mc->d_b40_sh_act,
        mc->d_b40_topk_ids, mc->d_b40_topk_w, mc->d_b40_sh_gate, mc->d_z);
    k_hc_combine_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(
        mc->d_b40_fused_hc, mc->d_z, mc->d_b40_lo_inj, Q4_E, Q4_HC, Q4_HC_LR + Q4_HC, Q4_HC_LR);
    cudaMemcpyAsync(mc->d_b40_in_hc, mc->d_b40_fused_hc, Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);

    /* 4. HC Head Mixer (collapses d_b40_in_hc -> d_head_xn [2048]) + Shared Q6_K/Q4_K Output Head + Online-LSE Argmax */
    k_grouped_rmsnorm_b<<<dim3(Q4_HC, 1), 256, 0, st>>>(
        mc->d_b40_in_hc, mc->b40_hc_head_norm, mc->d_hc_xn, Q4_E, Q4_HC, mc->eps);
    launch_gemm_b(mc->b40_hc_head_down, GGML_BF16, mc->d_hc_xn, mc->d_hc_lo, Q4_HC_LR, Q4_HC_DIM, 1, inv_hc, st);
    k_silu_inplace_b<<<dim3(1, 1), 256, 0, st>>>(mc->d_hc_lo, Q4_HC_LR, Q4_HC_LR);
    launch_gemm_b(mc->b40_hc_head_up, GGML_BF16, mc->d_hc_lo, mc->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, 1, 1.0f, st);
    k_hc_pre_mix_b<<<dim3(Q4_E / 256, 1), 256, 0, st>>>(mc->d_hc_xn, mc->d_hc_gate, mc->d_head_xn, Q4_E, Q4_HC);

    if (e->output_w_t == GGML_Q6_K) {
        k_mtp_q6k_argmax_lse_s1<<<512, 256, 0, st>>>(
            (const block_q6_K *)e->output_w, mc->d_head_xn, mc->vocab, mc->d_lse_max, mc->d_lse_sum, mc->d_lse_idx);
    } else {
        launch_gemm_b(e->output_w, e->output_w_t, mc->d_head_xn, e->d_logits, mc->vocab, MTP_E, 1, 1.0f, st);
        k_mtp_logits_argmax_lse_s1<<<512, 256, 0, st>>>(
            e->d_logits, mc->vocab, mc->d_lse_max, mc->d_lse_sum, mc->d_lse_idx);
    }
    k_mtp_lm_head_argmax_lse_s2<<<1, 512, 0, st>>>(
        mc->d_lse_max, mc->d_lse_sum, mc->d_lse_idx, step_s,
        mc->d_cur_tok, mc->d_out_drafts, mc->d_out_probs);
}

/* Launch ONE full autoregressive Eagle/MTP draft step s (0..n_draft-1) using static device buffers (CUDA-graphable). */
static void mtp_launch_one_draft_step(Q4Engine *e, MtpCtx *mc, int step_s) {
    if (mc->is_blk40) {
        b40_launch_one_draft_step(e, mc, step_s);
        return;
    }
    cudaStream_t st = e->stream;
    const int s_clamped = (step_s < MTP_MAX_STEPS) ? step_s : (MTP_MAX_STEPS - 1);
    const float *step_row = mc->step_emb + (size_t)s_clamped * MTP_E;

    /* 1. Eagle fusion: [RMSNorm_h(d_in_h) || RMSNorm_e(emb(d_cur_tok[0]))] -> z0 = d_in_h + fc*cat + step_emb[s] */
    k_mtp_fuse_norms_b<<<dim3(2, 1), 256, 0, st>>>(
        mc->d_in_h, (const block_q4_K *)e->tok_embd, mc->d_cur_tok,
        mc->norm_h, mc->norm_e, mc->d_cat, mc->eps, Q4_VOCAB);
    mtp_launch_q8_b(mc->fc, mc->d_cat, mc->d_in_h, step_row, mc->d_z, MTP_E, MTP_FC_IN, 1, 0, st);

    /* 2. Causal GQA Attention (16Q / 2KV x 128, QK-RMSNorm, RoPE-64, Split-K Flash) */
    k_mtp_rmsnorm_opt_fwht_b<<<1, 256, 0, st>>>(mc->d_z, mc->attn_norm, mc->d_xn, nullptr, mc->eps);
    mtp_launch_q8_b(mc->attn_q, mc->d_xn, nullptr, nullptr, mc->d_q, MTP_HQ * MTP_HD,  MTP_E, 1, 0, st);
    mtp_launch_q8_b(mc->attn_k, mc->d_xn, nullptr, nullptr, mc->d_k, MTP_HKV * MTP_HD, MTP_E, 1, 0, st);
    mtp_launch_q8_b(mc->attn_v, mc->d_xn, nullptr, nullptr, mc->d_v, MTP_HKV * MTP_HD, MTP_E, 1, 0, st);
    k_mtp_qk_norm_rope_kv_step<<<MTP_HQ + MTP_HKV, MTP_HD, 0, st>>>(
        mc->d_q, mc->d_k, mc->d_v, mc->attn_q_norm, mc->attn_k_norm,
        mc->d_k_cache, mc->d_v_cache, mc->d_meta, step_s, mc->kv_win, mc->eps, mc->rope_base);
    k_mtp_flash_split_step<<<dim3(MTP_HQ, MTP_SPLITS), 32, 0, st>>>(
        mc->d_q, mc->d_k_cache, mc->d_v_cache, mc->d_meta, step_s, mc->kv_win,
        mc->d_part_m, mc->d_part_l, mc->d_part_o);
    k_mtp_flash_merge_step<<<MTP_HQ, MTP_HD, 0, st>>>(
        mc->d_part_m, mc->d_part_l, mc->d_part_o, mc->d_attn_o);
    mtp_launch_q8_b(mc->attn_out, mc->d_attn_o, nullptr, nullptr, mc->d_z, MTP_E, MTP_E, 1, 1, st);

    /* 3. 16-Expert Top-2 + 1-Shared PTQ1_0 SwiGLU FFN -> updates d_in_h = h_next for step s+1! */
    k_mtp_rmsnorm_opt_fwht_b<<<1, 256, 0, st>>>(mc->d_z, mc->ffn_norm, mc->d_xn, mc->d_x_rot, mc->eps);
    k_mtp_router_top2_step<<<1, 128, 0, st>>>(
        mc->ffn_gate_inp, mc->ffn_gate_inp_shexp, mc->d_xn, mc->d_top_ids, mc->d_top_w);
    k_mtp_moe_gate_up_swiglu_ptq1<<<dim3(MTP_INTER / WARPS_PER_BLK, 3), 128, 0, st>>>(
        mc->ffn_gate_exps, mc->ffn_up_exps, mc->ffn_gate_shexp, mc->ffn_up_shexp,
        mc->d_x_rot, mc->d_top_ids, mc->d_ffn_act);
    k_fwht_512_b<<<dim3(MTP_INTER / 512, 3), 256, 0, st>>>(
        mc->d_ffn_act, mc->d_ffn_act_rot, MTP_INTER / 512, MTP_INTER);
    k_mtp_moe_down_combine_ptq1<<<MTP_E / WARPS_PER_BLK, 128, 0, st>>>(
        mc->ffn_down_exps, mc->ffn_down_shexp, mc->d_ffn_act_rot,
        mc->d_top_ids, mc->d_top_w, mc->d_z, mc->d_in_h);

    /* 4. Output Head (Shared Q6_K/Q4_K e->output_w OR dedicated PTQ1_0 mc->lm_head) + Online-LSE Argmax */
    if (mc->lm_head) {
        k_mtp_rmsnorm_opt_fwht_b<<<1, 256, 0, st>>>(mc->d_in_h, mc->out_norm, mc->d_head_xn, mc->d_head_rot, mc->eps);
        k_mtp_lm_head_argmax_lse_s1<<<512, 128, 0, st>>>(
            mc->lm_head, mc->d_head_rot, mc->vocab, mc->d_lse_max, mc->d_lse_sum, mc->d_lse_idx);
    } else if (e->output_w_t == GGML_Q6_K) {
        k_mtp_elem_scale_2048<<<MTP_E / 256, 256, 0, st>>>(mc->d_in_h, mc->out_norm, mc->d_head_xn);
        k_mtp_q6k_argmax_lse_s1<<<512, 256, 0, st>>>(
            (const block_q6_K *)e->output_w, mc->d_head_xn, mc->vocab, mc->d_lse_max, mc->d_lse_sum, mc->d_lse_idx);
    } else {
        k_mtp_elem_scale_2048<<<MTP_E / 256, 256, 0, st>>>(mc->d_in_h, mc->out_norm, mc->d_head_xn);
        launch_gemm_b(e->output_w, e->output_w_t, mc->d_head_xn, e->d_logits, mc->vocab, MTP_E, 1, 1.0f, st);
        k_mtp_logits_argmax_lse_s1<<<512, 256, 0, st>>>(
            e->d_logits, mc->vocab, mc->d_lse_max, mc->d_lse_sum, mc->d_lse_idx);
    }
    k_mtp_lm_head_argmax_lse_s2<<<1, 512, 0, st>>>(
        mc->d_lse_max, mc->d_lse_sum, mc->d_lse_idx, step_s,
        mc->d_cur_tok, mc->d_out_drafts, mc->d_out_probs);
}

static inline cudaError_t mtp_sync_stream_fast(MtpCtx *mc, cudaStream_t st) {
    if (mc->done_ev && cudaEventRecord(mc->done_ev, st) == cudaSuccess) {
        for (int sp = 0; sp < 1000000; sp++) {
            cudaError_t q = cudaEventQuery(mc->done_ev);
            if (q == cudaSuccess) return cudaSuccess;
            if (q != cudaErrorNotReady) return q;
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
            _mm_pause();
#elif defined(__x86_64__)
            __builtin_ia32_pause();
#elif defined(__aarch64__)
            asm volatile("yield" ::: "memory");
#endif
        }
    }
    return cudaStreamSynchronize(st);
}

static void mtp_ensure_tail_graph(Q4Engine *e, MtpCtx *mc, int n_draft) {
    if (n_draft <= 1 || mc->gtail_tried[n_draft] || getenv("AWZEAL_MTP_NO_GRAPH") != nullptr) return;
    mc->gtail_tried[n_draft] = 1;
    mc->h_meta[0] = e->n_slots;
    mc->h_meta[1] = 0;
    mc->h_meta[2] = 0;
    int32_t ztok = 0;
    cudaMemcpyAsync(mc->d_meta,    mc->h_meta, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    cudaMemcpyAsync(mc->d_cur_tok, &ztok,      sizeof(int32_t),     cudaMemcpyHostToDevice, e->stream);
    cudaMemsetAsync(mc->d_in_h,      0, MTP_E * sizeof(float),     e->stream);
    cudaMemsetAsync(mc->d_b40_in_hc, 0, Q4_HC_DIM * sizeof(float), e->stream);
    cudaStreamSynchronize(e->stream);

    cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal);
    for (int s = 1; s < n_draft; s++) mtp_launch_one_draft_step(e, mc, s);
    cudaError_t err = cudaStreamEndCapture(e->stream, &mc->gtail[n_draft]);
    if (err == cudaSuccess && cudaGraphInstantiate(&mc->gtail_exec[n_draft], mc->gtail[n_draft], 0) == cudaSuccess) {
        mc->gtail_ready[n_draft] = 1;
    } else {
        cudaGetLastError();
    }
}

static void mtp_launch_tail_chain(Q4Engine *e, MtpCtx *mc, int n_draft) {
    if (n_draft <= 1) return;
    if (mc->gtail_ready[n_draft]) cudaGraphLaunch(mc->gtail_exec[n_draft], e->stream);
    else {
        for (int s = 1; s < n_draft; s++) mtp_launch_one_draft_step(e, mc, s);
    }
}

static void mtp_launch_draft_chain(Q4Engine *e, MtpCtx *mc, int n_draft) {
    if (!mc->gtried[n_draft] && getenv("AWZEAL_MTP_NO_GRAPH") == nullptr) {
        mc->gtried[n_draft] = 1;
        /* Capture safely against dummy slot e->n_slots so live slot KV is untouched during capture! */
        mc->h_meta[0] = e->n_slots;
        mc->h_meta[1] = 0;
        mc->h_meta[2] = 0;
        int32_t ztok = 0;
        cudaMemcpyAsync(mc->d_meta,    mc->h_meta, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(mc->d_cur_tok, &ztok,      sizeof(int32_t),     cudaMemcpyHostToDevice, e->stream);
        cudaMemsetAsync(mc->d_in_h,      0, MTP_E * sizeof(float),     e->stream);
        cudaMemsetAsync(mc->d_b40_in_hc, 0, Q4_HC_DIM * sizeof(float), e->stream);
        cudaStreamSynchronize(e->stream);

        cudaStreamBeginCapture(e->stream, cudaStreamCaptureModeThreadLocal);
        for (int s = 0; s < n_draft; s++) mtp_launch_one_draft_step(e, mc, s);
        cudaError_t err = cudaStreamEndCapture(e->stream, &mc->graph[n_draft]);
        if (err == cudaSuccess && cudaGraphInstantiate(&mc->gexec[n_draft], mc->graph[n_draft], 0) == cudaSuccess) {
            mc->gready[n_draft] = 1;
        } else {
            fprintf(stderr, "[awzeal-mtp] CUDA graph d=%d capture warning (%s) -> eager launches\n",
                    n_draft, cudaGetErrorString(err));
            cudaGetLastError();
        }
    }
    /* Re-stage caller's real meta/in_h/cur_tok if first-time capture overwrote them: caller stages AFTER ensure_graph! */
    if (mc->gready[n_draft]) cudaGraphLaunch(mc->gexec[n_draft], e->stream);
    else {
        for (int s = 0; s < n_draft; s++) mtp_launch_one_draft_step(e, mc, s);
    }
}

/* Hook 1: called on q4_slot_reset(handle, slot) */
static inline void q4_mtp_slot_reset_hook(Q4Engine *e, int slot) {
    MtpCtx *mc = (MtpCtx *)e->mtp;
    if (!mc || slot < 0 || slot > e->n_slots) return;
    mc->slots[slot].eagle_kv_pos = 0;
    mc->slots[slot].saved_pos    = -1;
    mc->slots[slot].kv_win_start = 0;
}

/* Hook 2: called inside q4_prefill_chunk right after run_forward_b(e, B, 1, slot, logits_mode) */
static inline void q4_mtp_on_prefill_subchunk_slice(
    Q4Engine *e, MtpCtx *mc, int slot, int sub_start_pos, const int32_t *sub_toks,
    const float *d_res_hc_slice, int B
) {
    cudaStream_t st = e->stream;
    MtpSlotHost *ms = &mc->slots[slot];
    const size_t h_dim = mc->is_blk40 ? (size_t)Q4_HC_DIM : (size_t)MTP_E;

    /* Handle PrefixKV radix cache hits cleanly: if prefill starts at sub_start_pos > 0 without saved_pos == sub_start_pos-1 */
    if (ms->saved_pos != sub_start_pos - 1) {
        ms->kv_win_start = sub_start_pos;
        ms->eagle_kv_pos = sub_start_pos;
        ms->saved_pos    = -1;
    }

    const float *d_sub_h = nullptr;
    if (mc->is_blk40) {
        /* blk.40 consumes the raw 4-stream HC residual e->d_res_hc [B, 8192] directly (zero HC collapse overhead!). */
        d_sub_h = d_res_hc_slice;
    } else {
        float *d_tmp = mc->d_hc_gate;
        float *saved_res_hc = e->d_res_hc;
        e->d_res_hc = (float *)d_res_hc_slice;
        mtp_compute_target_h_from_res_hc(e, mc, B, d_tmp);
        e->d_res_hc = saved_res_hc;
        d_sub_h = d_tmp;
    }

    int n_pairs = 0;
    if (ms->saved_pos == sub_start_pos - 1) {
        cudaMemcpyAsync(mc->d_batch_h, mc->d_saved_h + (size_t)slot * h_dim,
                        h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        if (B > 1) {
            cudaMemcpyAsync(mc->d_batch_h + h_dim, d_sub_h,
                            (size_t)(B - 1) * h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }
        for (int i = 0; i < B; i++) {
            mc->h_batch_toks[i] = sub_toks[i];
            mc->h_batch_pos[i]  = sub_start_pos - 1 + i;
        }
        n_pairs = B;
    } else if (B > 1) {
        cudaMemcpyAsync(mc->d_batch_h, d_sub_h,
                        (size_t)(B - 1) * h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        for (int i = 0; i < B - 1; i++) {
            mc->h_batch_toks[i] = sub_toks[i + 1];
            mc->h_batch_pos[i]  = sub_start_pos + i;
        }
        n_pairs = B - 1;
    }

    /* Save last row d_sub_h[B-1] into d_saved_h[slot] BEFORE next sub-chunk */
    cudaMemcpyAsync(mc->d_saved_h + (size_t)slot * h_dim, d_sub_h + (size_t)(B - 1) * h_dim,
                    h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
    ms->saved_pos = sub_start_pos + B - 1;

    if (n_pairs > 0) {
        cudaMemcpyAsync(mc->d_batch_toks, mc->h_batch_toks, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(mc->d_batch_pos,  mc->h_batch_pos,  (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        mtp_populate_kv_batch(e, mc, slot, n_pairs);
        ms->eagle_kv_pos = sub_start_pos + B - 1;
    }
}

static inline void q4_mtp_on_prefill_subchunk(Q4Engine *e, int slot, int sub_start_pos, const int32_t *sub_toks, int B) {
    MtpCtx *mc = (MtpCtx *)e->mtp;
    if (!mc || !mc->ready || B <= 0 || slot < 0 || slot >= e->n_slots) return;
    if (B <= MTP_MAX_B) {
        q4_mtp_on_prefill_subchunk_slice(e, mc, slot, sub_start_pos, sub_toks, e->d_res_hc, B);
        return;
    }
    int done = 0;
    while (done < B) {
        if (done > 0) cudaStreamSynchronize(e->stream);
        int sb = B - done;
        if (sb > MTP_MAX_B) sb = MTP_MAX_B;
        q4_mtp_on_prefill_subchunk_slice(
            e, mc, slot, sub_start_pos + done, sub_toks + done,
            e->d_res_hc + (size_t)done * Q4_HC_DIM, sb
        );
        done += sb;
    }
}

/* Hook 3: called at the end of q4_batch_decode / q4_batch_decode_sampled (when plain non-spec step runs) */
static inline void q4_mtp_on_batch_decode(Q4Engine *e, int B, const int32_t *slots, const int32_t *tok_ids, const int32_t *positions) {
    MtpCtx *mc = (MtpCtx *)e->mtp;
    if (!mc || !mc->ready || B <= 0) return;
    cudaStream_t st = e->stream;
    const size_t h_dim = mc->is_blk40 ? (size_t)Q4_HC_DIM : (size_t)MTP_E;
    const float *d_src_base = mc->is_blk40 ? e->d_res_hc : e->d_cur;
    for (int b = 0; b < B; b++) {
        int slot = slots[b];
        int pos  = positions[b];
        if (slot < 0 || slot >= e->n_slots) continue;
        MtpSlotHost *ms = &mc->slots[slot];
        if (ms->saved_pos == pos - 1 && ms->eagle_kv_pos == pos - 1) {
            cudaMemcpyAsync(mc->d_batch_h, mc->d_saved_h + (size_t)slot * h_dim,
                            h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
            mc->h_batch_toks[0] = tok_ids[b];
            mc->h_batch_pos[0]  = pos - 1;
            cudaMemcpyAsync(mc->d_batch_toks, mc->h_batch_toks, sizeof(int32_t), cudaMemcpyHostToDevice, st);
            cudaMemcpyAsync(mc->d_batch_pos,  mc->h_batch_pos,  sizeof(int32_t), cudaMemcpyHostToDevice, st);
            mtp_populate_kv_batch(e, mc, slot, 1);
            ms->eagle_kv_pos = pos;
        } else if (ms->saved_pos != pos - 1) {
            ms->kv_win_start = pos;
            ms->eagle_kv_pos = pos;
        }
        cudaMemcpyAsync(mc->d_saved_h + (size_t)slot * h_dim, d_src_base + (size_t)b * h_dim,
                        h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        ms->saved_pos = pos;
    }
}

/* Hook 4: called at the end of q4_spec_step once n_emit (1..K) and out_emit[0..n_emit-1] are known. */
static inline void q4_mtp_on_spec_step(Q4Engine *e, int slot, int start_pos, const int32_t *in_toks, int n_emit, const int32_t *out_emit) {
    MtpCtx *mc = (MtpCtx *)e->mtp;
    if (!mc || !mc->ready || slot < 0 || slot >= e->n_slots || n_emit < 1) return;
    cudaStream_t st = e->stream;
    MtpSlotHost *ms = &mc->slots[slot];
    const size_t h_dim = mc->is_blk40 ? (size_t)Q4_HC_DIM : (size_t)MTP_E;
    const float *d_src_base = mc->is_blk40 ? e->d_res_hc : e->d_cur;

    int n_pairs = 0;
    if (ms->saved_pos == start_pos - 1 && ms->eagle_kv_pos == start_pos - 1) {
        cudaMemcpyAsync(mc->d_batch_h, mc->d_saved_h + (size_t)slot * h_dim,
                        h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        mc->h_batch_toks[0] = in_toks[0];
        mc->h_batch_pos[0]  = start_pos - 1;
        n_pairs = 1;
        ms->eagle_kv_pos = start_pos;
    } else if (ms->eagle_kv_pos != start_pos) {
        ms->kv_win_start = start_pos;
        ms->eagle_kv_pos = start_pos;
    }

    if (n_emit > 1) {
        int m = n_emit - 1;
        cudaMemcpyAsync(mc->d_batch_h + (size_t)n_pairs * h_dim, d_src_base,
                        (size_t)m * h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
        for (int r = 0; r < m; r++) {
            mc->h_batch_toks[n_pairs + r] = out_emit[r];
            mc->h_batch_pos[n_pairs + r]  = start_pos + r;
        }
        n_pairs += m;
    }
    if (n_pairs > 0) {
        cudaMemcpyAsync(mc->d_batch_toks, mc->h_batch_toks, (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(mc->d_batch_pos,  mc->h_batch_pos,  (size_t)n_pairs * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        mtp_populate_kv_batch(e, mc, slot, n_pairs);
        ms->eagle_kv_pos = start_pos + n_emit - 1;
    }

    cudaMemcpyAsync(mc->d_saved_h + (size_t)slot * h_dim, d_src_base + (size_t)(n_emit - 1) * h_dim,
                    h_dim * sizeof(float), cudaMemcpyDeviceToDevice, st);
    ms->saved_pos = start_pos + n_emit - 1;
}

static void q4_mtp_free_impl(Q4Engine *e) {
    if (!e || !e->mtp) return;
    MtpCtx *mc = (MtpCtx *)e->mtp;
    for (int d = 0; d <= MTP_MAX_DRAFTS; d++) {
        if (mc->gready[d]) {
            cudaGraphExecDestroy(mc->gexec[d]);
            cudaGraphDestroy(mc->graph[d]);
        }
        if (mc->gtail_ready[d]) {
            cudaGraphExecDestroy(mc->gtail_exec[d]);
            cudaGraphDestroy(mc->gtail[d]);
        }
    }
    if (mc->done_ev) {
        cudaEventDestroy(mc->done_ev);
        mc->done_ev = nullptr;
    }
    for (int i = 0; i < mc->n_tensors; i++) {
        if (mc->tensors[i].d_ptr) cudaFree(mc->tensors[i].d_ptr);
    }
#define MTP_CUFREE(p) do { if (p) { cudaFree((void *)(p)); (p) = nullptr; } } while (0)
#define MTP_HFREE(p)  do { if (p) { cudaFreeHost((void *)(p)); (p) = nullptr; } } while (0)
    MTP_CUFREE(mc->d_k_cache);     MTP_CUFREE(mc->d_v_cache);     MTP_CUFREE(mc->d_saved_h);
    MTP_CUFREE(mc->d_hc_xn);       MTP_CUFREE(mc->d_hc_lo);       MTP_CUFREE(mc->d_hc_gate);
    MTP_CUFREE(mc->d_batch_h);     MTP_CUFREE(mc->d_batch_toks);  MTP_CUFREE(mc->d_batch_pos);
    MTP_CUFREE(mc->d_cat);         MTP_CUFREE(mc->d_z);           MTP_CUFREE(mc->d_xn);
    MTP_CUFREE(mc->d_q);           MTP_CUFREE(mc->d_k);           MTP_CUFREE(mc->d_v);
    MTP_CUFREE(mc->d_in_h);        MTP_CUFREE(mc->d_cur_tok);     MTP_CUFREE(mc->d_meta);
    MTP_CUFREE(mc->d_part_m);      MTP_CUFREE(mc->d_part_l);      MTP_CUFREE(mc->d_part_o);
    MTP_CUFREE(mc->d_attn_o);      MTP_CUFREE(mc->d_x_rot);       MTP_CUFREE(mc->d_top_ids);
    MTP_CUFREE(mc->d_top_w);       MTP_CUFREE(mc->d_ffn_act);     MTP_CUFREE(mc->d_ffn_act_rot);
    MTP_CUFREE(mc->d_head_xn);     MTP_CUFREE(mc->d_head_rot);
    MTP_CUFREE(mc->d_b40_hnorm);   MTP_CUFREE(mc->d_b40_fused_hc); MTP_CUFREE(mc->d_b40_lo_inj);
    MTP_CUFREE(mc->d_b40_in_hc);   MTP_CUFREE(mc->d_b40_q_full);   MTP_CUFREE(mc->d_b40_attn_o);
    MTP_CUFREE(mc->d_b40_router);  MTP_CUFREE(mc->d_b40_topk_ids); MTP_CUFREE(mc->d_b40_topk_w);
    MTP_CUFREE(mc->d_b40_sh_gate); MTP_CUFREE(mc->d_b40_moe_act);  MTP_CUFREE(mc->d_b40_moe_act_rot);
    MTP_CUFREE(mc->d_b40_sh_act);
    MTP_CUFREE(mc->d_lse_max);     MTP_CUFREE(mc->d_lse_sum);     MTP_CUFREE(mc->d_lse_idx);
    MTP_CUFREE(mc->d_out_drafts);  MTP_CUFREE(mc->d_out_probs);
    MTP_HFREE(mc->h_meta);         MTP_HFREE(mc->h_batch_toks);   MTP_HFREE(mc->h_batch_pos);
    MTP_HFREE(mc->h_out_drafts);   MTP_HFREE(mc->h_out_probs);
#undef MTP_CUFREE
#undef MTP_HFREE
    free(mc->slots);
    free(mc);
    e->mtp = nullptr;
}

static void mtp_check_ready(MtpCtx *mc) {
    if (mc->is_blk40) {
        mc->ready = (
            mc->b40_enorm && mc->b40_hnorm && mc->b40_fc_emb && mc->b40_fc_hid &&
            mc->b40_hc_attn_norm && mc->b40_hc_attn_down_inject && mc->b40_hc_attn_up &&
            mc->b40_attn_q && mc->b40_attn_k && mc->b40_attn_v &&
            mc->b40_attn_q_norm && mc->b40_attn_k_norm && mc->b40_attn_out &&
            mc->b40_hc_ffn_norm && mc->b40_hc_ffn_down_inject && mc->b40_hc_ffn_up &&
            mc->b40_ffn_gate_inp && mc->b40_ffn_gate_exps && mc->b40_ffn_up_exps && mc->b40_ffn_down_exps &&
            mc->b40_ffn_gate_inp_shexp && mc->b40_ffn_gate_shexp && mc->b40_ffn_up_shexp && mc->b40_ffn_down_shexp &&
            mc->b40_hc_head_norm && mc->b40_hc_head_down && mc->b40_hc_head_up &&
            (mc->e && mc->e->output_w)
        ) ? 1 : 0;
        return;
    }
    mc->ready = (
        mc->norm_h && mc->norm_e && mc->fc && mc->step_emb &&
        mc->attn_norm && mc->attn_q && mc->attn_k && mc->attn_v &&
        mc->attn_q_norm && mc->attn_k_norm && mc->attn_out &&
        mc->ffn_norm && mc->ffn_gate_inp &&
        mc->ffn_gate_exps && mc->ffn_up_exps && mc->ffn_down_exps &&
        mc->ffn_gate_inp_shexp && mc->ffn_gate_shexp && mc->ffn_up_shexp && mc->ffn_down_shexp &&
        mc->out_norm && (mc->lm_head || (mc->e && mc->e->output_w))
    ) ? 1 : 0;
}

/* =========================== Extern "C" MTP & Harvest API =========================== */

extern "C" void q4_slot_reset(void *handle, int slot);

extern "C" {

int q4_mtp_init(void *handle, int kv_win) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e) return -1;
    if (e->mtp) return 0;
    if (kv_win <= 0) {
        kv_win = e->max_ctx + 16;
        if (kv_win > MTP_DEF_KV_WIN) kv_win = MTP_DEF_KV_WIN;
    }
    if (kv_win < 64) kv_win = 64;

    MtpCtx *mc = (MtpCtx *)calloc(1, sizeof(MtpCtx));
    if (!mc) return -2;
    mc->e         = e;
    mc->kv_win    = kv_win;
    mc->vocab     = Q4_VOCAB;
    mc->eps       = e->eps;
    mc->rope_base = e->rope_base;
    e->mtp        = mc;

    size_t n_st = (size_t)(e->n_slots + 1);
    mc->slots = (MtpSlotHost *)calloc(n_st, sizeof(MtpSlotHost));
    if (!mc->slots) { q4_mtp_free_impl(e); return -2; }
    for (size_t i = 0; i < n_st; i++) mc->slots[i].saved_pos = -1;

    bool ok = true;
#define MTP_ALLOC(p, nb) do { \
        if (ok && cudaMalloc((void **)&(p), (size_t)(nb)) != cudaSuccess) { (p) = nullptr; ok = false; } \
    } while (0)
#define MTP_HALLOC(p, nb) do { \
        if (ok && cudaHostAlloc((void **)&(p), (size_t)(nb), cudaHostAllocDefault) != cudaSuccess) { (p) = nullptr; ok = false; } \
    } while (0)

    size_t kv_elems = n_st * (size_t)kv_win * MTP_HKV * MTP_B40_HD;
    MTP_ALLOC(mc->d_k_cache,     kv_elems * sizeof(__half));
    MTP_ALLOC(mc->d_v_cache,     kv_elems * sizeof(__half));
    MTP_ALLOC(mc->d_saved_h,     n_st * Q4_HC_DIM * sizeof(float));

    MTP_ALLOC(mc->d_hc_xn,       (size_t)MTP_MAX_B * Q4_HC_DIM * sizeof(float));
    MTP_ALLOC(mc->d_hc_lo,       (size_t)MTP_MAX_B * Q4_HC_LR * sizeof(float));
    MTP_ALLOC(mc->d_hc_gate,     (size_t)MTP_MAX_B * Q4_HC_DIM * sizeof(float));
    MTP_ALLOC(mc->d_batch_h,     (size_t)MTP_MAX_B * Q4_HC_DIM * sizeof(float));
    MTP_ALLOC(mc->d_batch_toks,  MTP_MAX_B * sizeof(int32_t));
    MTP_ALLOC(mc->d_batch_pos,   MTP_MAX_B * sizeof(int32_t));
    MTP_ALLOC(mc->d_cat,         (size_t)MTP_MAX_B * MTP_FC_IN * sizeof(float));
    MTP_ALLOC(mc->d_z,           (size_t)MTP_MAX_B * MTP_E * sizeof(float));
    MTP_ALLOC(mc->d_xn,          (size_t)MTP_MAX_B * MTP_E * sizeof(float));
    MTP_ALLOC(mc->d_q,           (size_t)MTP_HQ * MTP_HD * sizeof(float));
    MTP_ALLOC(mc->d_k,           (size_t)MTP_MAX_B * MTP_HKV * MTP_B40_HD * sizeof(float));
    MTP_ALLOC(mc->d_v,           (size_t)MTP_MAX_B * MTP_HKV * MTP_B40_HD * sizeof(float));

    MTP_ALLOC(mc->d_b40_hnorm,        (size_t)MTP_MAX_B * Q4_HC_DIM * sizeof(float));
    MTP_ALLOC(mc->d_b40_fused_hc,     (size_t)MTP_MAX_B * Q4_HC_DIM * sizeof(float));
    MTP_ALLOC(mc->d_b40_lo_inj,       (size_t)MTP_MAX_B * (Q4_HC_LR + Q4_HC) * sizeof(float));
    MTP_ALLOC(mc->d_b40_in_hc,        Q4_HC_DIM * sizeof(float));
    MTP_ALLOC(mc->d_b40_q_full,       2 * MTP_HQ * MTP_B40_HD * sizeof(float));
    MTP_ALLOC(mc->d_b40_attn_o,       MTP_HQ * MTP_B40_HD * sizeof(float));
    MTP_ALLOC(mc->d_b40_router,       MTP_B40_N_EXP * sizeof(float));
    MTP_ALLOC(mc->d_b40_topk_ids,     MTP_B40_TOPK * sizeof(int32_t));
    MTP_ALLOC(mc->d_b40_topk_w,       MTP_B40_TOPK * sizeof(float));
    MTP_ALLOC(mc->d_b40_sh_gate,      sizeof(float));
    MTP_ALLOC(mc->d_b40_moe_act,      MTP_B40_TOPK * MTP_B40_INTER * sizeof(float));
    MTP_ALLOC(mc->d_b40_moe_act_rot,  MTP_B40_TOPK * MTP_B40_INTER * sizeof(float));
    MTP_ALLOC(mc->d_b40_sh_act,       MTP_B40_INTER * sizeof(float));

    MTP_ALLOC(mc->d_in_h,        MTP_E * sizeof(float));
    MTP_ALLOC(mc->d_cur_tok,     sizeof(int32_t));
    MTP_ALLOC(mc->d_meta,        3 * sizeof(int32_t));
    MTP_ALLOC(mc->d_part_m,      MTP_HQ * MTP_B40_SPLITS * sizeof(float));
    MTP_ALLOC(mc->d_part_l,      MTP_HQ * MTP_B40_SPLITS * sizeof(float));
    MTP_ALLOC(mc->d_part_o,      MTP_HQ * MTP_B40_SPLITS * MTP_B40_HD * sizeof(float));
    MTP_ALLOC(mc->d_attn_o,      MTP_E * sizeof(float));
    MTP_ALLOC(mc->d_x_rot,       MTP_E * sizeof(float));
    MTP_ALLOC(mc->d_top_ids,     2 * sizeof(int32_t));
    MTP_ALLOC(mc->d_top_w,       3 * sizeof(float));
    MTP_ALLOC(mc->d_ffn_act,     3 * MTP_INTER * sizeof(float));
    MTP_ALLOC(mc->d_ffn_act_rot, 3 * MTP_INTER * sizeof(float));
    MTP_ALLOC(mc->d_head_xn,     MTP_E * sizeof(float));
    MTP_ALLOC(mc->d_head_rot,    MTP_E * sizeof(float));
    MTP_ALLOC(mc->d_lse_max,     512 * sizeof(float));
    MTP_ALLOC(mc->d_lse_sum,     512 * sizeof(float));
    MTP_ALLOC(mc->d_lse_idx,     512 * sizeof(int32_t));
    MTP_ALLOC(mc->d_out_drafts,  MTP_MAX_STEPS * sizeof(int32_t));
    MTP_ALLOC(mc->d_out_probs,   MTP_MAX_STEPS * sizeof(float));

    MTP_HALLOC(mc->h_meta,       3 * sizeof(int32_t));
    MTP_HALLOC(mc->h_batch_toks, MTP_MAX_B * sizeof(int32_t));
    MTP_HALLOC(mc->h_batch_pos,  MTP_MAX_B * sizeof(int32_t));
    MTP_HALLOC(mc->h_out_drafts, MTP_MAX_STEPS * sizeof(int32_t));
    MTP_HALLOC(mc->h_out_probs,  MTP_MAX_STEPS * sizeof(float));
#undef MTP_ALLOC
#undef MTP_HALLOC

    if (!ok) {
        cudaGetLastError();
        q4_mtp_free_impl(e);
        return -3;
    }
    cudaMemset(mc->d_k_cache, 0, kv_elems * sizeof(__half));
    cudaMemset(mc->d_v_cache, 0, kv_elems * sizeof(__half));
    cudaMemset(mc->d_saved_h, 0, n_st * Q4_HC_DIM * sizeof(float));
    if (cudaEventCreateWithFlags(&mc->done_ev, cudaEventDisableTiming) != cudaSuccess) mc->done_ev = nullptr;
    return 0;
}

void q4_mtp_free(void *handle) {
    q4_mtp_free_impl((Q4Engine *)handle);
}

int q4_mtp_load_tensor(void *handle, const char *name, const void *host_ptr, size_t nbytes, int wtype) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->mtp || !name || !host_ptr) return -1;
    MtpCtx *mc = (MtpCtx *)e->mtp;

    struct ExpSpec { const char *nm; size_t nb; int wt; void **slot_ptr; };
    const size_t q8_fc   = (size_t)MTP_E * (MTP_FC_IN / 32) * sizeof(block_q8_0);
    const size_t q8_q    = (size_t)(MTP_HQ * MTP_HD) * (MTP_E / 32) * sizeof(block_q8_0);
    const size_t q8_kv   = (size_t)(MTP_HKV * MTP_HD) * (MTP_E / 32) * sizeof(block_q8_0);
    const size_t ptq_exp = (size_t)MTP_N_EXP * MTP_INTER * (MTP_E / 128) * sizeof(block_ptq1_0);
    const size_t ptq_sh  = (size_t)MTP_INTER * (MTP_E / 128) * sizeof(block_ptq1_0);
    const size_t row_hd  = (size_t)(MTP_E / 128) * sizeof(block_ptq1_0);

    const size_t b40_q8_2k   = (size_t)MTP_E * (MTP_E / 32) * sizeof(block_q8_0);
    const size_t b40_q8_q    = (size_t)(2 * MTP_HQ * MTP_B40_HD) * (MTP_E / 32) * sizeof(block_q8_0);
    const size_t b40_q8_kv   = (size_t)(MTP_HKV * MTP_B40_HD) * (MTP_E / 32) * sizeof(block_q8_0);
    const size_t b40_q8_out  = (size_t)MTP_E * ((MTP_HQ * MTP_B40_HD) / 32) * sizeof(block_q8_0);
    const size_t b40_bf_di   = (size_t)(Q4_HC_LR + Q4_HC) * Q4_HC_DIM * sizeof(uint16_t);
    const size_t b40_bf_up   = (size_t)Q4_HC_DIM * Q4_HC_LR * sizeof(uint16_t);
    const size_t b40_ptq_exp = (size_t)MTP_B40_N_EXP * MTP_B40_INTER * (MTP_E / 128) * sizeof(block_ptq1_0);
    const size_t b40_q8_sh   = (size_t)MTP_B40_INTER * (MTP_E / 32) * sizeof(block_q8_0);

    if (!strncmp(name, "blk.40.", 7)) {
        mc->is_blk40 = 1;
        ExpSpec b40_specs[] = {
            {"blk.40.nextn.enorm.weight",          MTP_E * 4,                         GGML_F32,    (void **)&mc->b40_enorm},
            {"blk.40.nextn.hnorm.weight",          Q4_HC_DIM * 4,                     GGML_F32,    (void **)&mc->b40_hnorm},
            {"blk.40.nextn.fc_emb.weight",         b40_q8_2k,                         GGML_Q8_0,   (void **)&mc->b40_fc_emb},
            {"blk.40.nextn.fc_hid.weight",         b40_q8_2k,                         GGML_Q8_0,   (void **)&mc->b40_fc_hid},
            {"blk.40.hc_attn_norm.weight",         Q4_HC_DIM * 4,                     GGML_F32,    (void **)&mc->b40_hc_attn_norm},
            {"blk.40.hc_attn_down_inject.weight",  b40_bf_di,                         GGML_BF16,   (void **)&mc->b40_hc_attn_down_inject},
            {"blk.40.hc_attn_up.weight",           b40_bf_up,                         GGML_BF16,   (void **)&mc->b40_hc_attn_up},
            {"blk.40.attn_q.weight",               b40_q8_q,                          GGML_Q8_0,   (void **)&mc->b40_attn_q},
            {"blk.40.attn_k.weight",               b40_q8_kv,                         GGML_Q8_0,   (void **)&mc->b40_attn_k},
            {"blk.40.attn_v.weight",               b40_q8_kv,                         GGML_Q8_0,   (void **)&mc->b40_attn_v},
            {"blk.40.attn_q_norm.weight",          MTP_B40_HD * 4,                    GGML_F32,    (void **)&mc->b40_attn_q_norm},
            {"blk.40.attn_k_norm.weight",          MTP_B40_HD * 4,                    GGML_F32,    (void **)&mc->b40_attn_k_norm},
            {"blk.40.attn_output.weight",          b40_q8_out,                        GGML_Q8_0,   (void **)&mc->b40_attn_out},
            {"blk.40.indexer.q_proj.weight",       (size_t)512 * MTP_E * 2,           GGML_BF16,   (void **)&mc->b40_idx_q_proj},
            {"blk.40.indexer.k_proj.weight",       (size_t)128 * MTP_E * 2,           GGML_BF16,   (void **)&mc->b40_idx_k_proj},
            {"blk.40.indexer.q_norm.weight",       128 * 4,                           GGML_F32,    (void **)&mc->b40_idx_q_norm},
            {"blk.40.indexer.k_norm.weight",       128 * 4,                           GGML_F32,    (void **)&mc->b40_idx_k_norm},
            {"blk.40.hc_ffn_norm.weight",          Q4_HC_DIM * 4,                     GGML_F32,    (void **)&mc->b40_hc_ffn_norm},
            {"blk.40.hc_ffn_down_inject.weight",   b40_bf_di,                         GGML_BF16,   (void **)&mc->b40_hc_ffn_down_inject},
            {"blk.40.hc_ffn_up.weight",            b40_bf_up,                         GGML_BF16,   (void **)&mc->b40_hc_ffn_up},
            {"blk.40.ffn_gate_inp.weight",         (size_t)MTP_B40_N_EXP * MTP_E * 4, GGML_F32,    (void **)&mc->b40_ffn_gate_inp},
            {"blk.40.ffn_gate_exps.weight",        b40_ptq_exp,                       GGML_PTQ1_0, (void **)&mc->b40_ffn_gate_exps},
            {"blk.40.ffn_up_exps.weight",          b40_ptq_exp,                       GGML_PTQ1_0, (void **)&mc->b40_ffn_up_exps},
            {"blk.40.ffn_down_exps.weight",        b40_ptq_exp,                       GGML_PTQ1_0, (void **)&mc->b40_ffn_down_exps},
            {"blk.40.ffn_gate_inp_shexp.weight",   MTP_E * 4,                         GGML_F32,    (void **)&mc->b40_ffn_gate_inp_shexp},
            {"blk.40.ffn_gate_shexp.weight",       b40_q8_sh,                         GGML_Q8_0,   (void **)&mc->b40_ffn_gate_shexp},
            {"blk.40.ffn_up_shexp.weight",         b40_q8_sh,                         GGML_Q8_0,   (void **)&mc->b40_ffn_up_shexp},
            {"blk.40.ffn_down_shexp.weight",       b40_q8_sh,                         GGML_Q8_0,   (void **)&mc->b40_ffn_down_shexp},
            {"blk.40.nextn.hc_head_norm.weight",   Q4_HC_DIM * 4,                     GGML_F32,    (void **)&mc->b40_hc_head_norm},
            {"blk.40.nextn.hc_head_down.weight",   b40_bf_up,                         GGML_BF16,   (void **)&mc->b40_hc_head_down},
            {"blk.40.nextn.hc_head_up.weight",     b40_bf_up,                         GGML_BF16,   (void **)&mc->b40_hc_head_up},
        };
        for (size_t i = 0; i < sizeof(b40_specs) / sizeof(b40_specs[0]); i++) {
            if (!strcmp(name, b40_specs[i].nm)) {
                if (wtype != b40_specs[i].wt || nbytes != b40_specs[i].nb) {
                    fprintf(stderr, "[awzeal-mtp-blk40] tensor %s mismatch: got nb=%zu wt=%d, expected nb=%zu wt=%d\n",
                            name, nbytes, wtype, b40_specs[i].nb, b40_specs[i].wt);
                    return -2;
                }
                void *dp = gpu_upload(host_ptr, nbytes);
                if (!dp) return -3;
                if (*b40_specs[i].slot_ptr) cudaFree(*b40_specs[i].slot_ptr);
                *b40_specs[i].slot_ptr = dp;
                if (mc->n_tensors < 40) {
                    MtpTensorRec *tr = &mc->tensors[mc->n_tensors++];
                    strncpy(tr->name, name, sizeof(tr->name) - 1);
                    tr->d_ptr = dp; tr->nbytes = nbytes; tr->wtype = wtype;
                }
                mc->weight_bytes += nbytes;
                mtp_check_ready(mc);
                return 0;
            }
        }
        return 1;
    }

    if (!strcmp(name, "mtp.0.lm_head.weight")) {
        if (wtype != GGML_PTQ1_0) return -2;
        size_t want = (size_t)Q4_VOCAB * row_hd;
        size_t full = (size_t)MTP_FULL_VOCAB * row_hd;
        if (nbytes != want && nbytes != full) {
            fprintf(stderr, "[awzeal-mtp] bad lm_head bytes=%zu (expected %zu or %zu)\n", nbytes, want, full);
            return -2;
        }
        size_t upload_nb = (nbytes > want) ? want : nbytes;
        void *dp = gpu_upload(host_ptr, upload_nb);
        if (!dp) return -3;
        if (mc->lm_head) cudaFree(mc->lm_head);
        mc->lm_head = (block_ptq1_0 *)dp;
        if (mc->n_tensors < 40) {
            MtpTensorRec *tr = &mc->tensors[mc->n_tensors++];
            strncpy(tr->name, name, sizeof(tr->name) - 1);
            tr->d_ptr = dp; tr->nbytes = upload_nb; tr->wtype = wtype;
        }
        mc->weight_bytes += upload_nb;
        mtp_check_ready(mc);
        return 0;
    }

    ExpSpec specs[] = {
        {"mtp.0.norm_h.weight",             MTP_E * 4,                GGML_F32,    (void **)&mc->norm_h},
        {"mtp.0.norm_e.weight",             MTP_E * 4,                GGML_F32,    (void **)&mc->norm_e},
        {"mtp.0.fc.weight",                 q8_fc,                    GGML_Q8_0,   (void **)&mc->fc},
        {"mtp.0.step_emb.weight",           MTP_MAX_STEPS * MTP_E * 4,GGML_F32,    (void **)&mc->step_emb},
        {"mtp.0.attn_norm.weight",          MTP_E * 4,                GGML_F32,    (void **)&mc->attn_norm},
        {"mtp.0.attn_q.weight",             q8_q,                     GGML_Q8_0,   (void **)&mc->attn_q},
        {"mtp.0.attn_k.weight",             q8_kv,                    GGML_Q8_0,   (void **)&mc->attn_k},
        {"mtp.0.attn_v.weight",             q8_kv,                    GGML_Q8_0,   (void **)&mc->attn_v},
        {"mtp.0.attn_q_norm.weight",        MTP_HD * 4,               GGML_F32,    (void **)&mc->attn_q_norm},
        {"mtp.0.attn_k_norm.weight",        MTP_HD * 4,               GGML_F32,    (void **)&mc->attn_k_norm},
        {"mtp.0.attn_out.weight",           q8_q,                     GGML_Q8_0,   (void **)&mc->attn_out},
        {"mtp.0.ffn_norm.weight",           MTP_E * 4,                GGML_F32,    (void **)&mc->ffn_norm},
        {"mtp.0.ffn_gate_inp.weight",       MTP_N_EXP * MTP_E * 4,    GGML_F32,    (void **)&mc->ffn_gate_inp},
        {"mtp.0.ffn_gate_exps.weight",      ptq_exp,                  GGML_PTQ1_0, (void **)&mc->ffn_gate_exps},
        {"mtp.0.ffn_up_exps.weight",        ptq_exp,                  GGML_PTQ1_0, (void **)&mc->ffn_up_exps},
        {"mtp.0.ffn_down_exps.weight",      ptq_exp,                  GGML_PTQ1_0, (void **)&mc->ffn_down_exps},
        {"mtp.0.ffn_gate_inp_shexp.weight", MTP_E * 4,                GGML_F32,    (void **)&mc->ffn_gate_inp_shexp},
        {"mtp.0.ffn_gate_shexp.weight",     ptq_sh,                   GGML_PTQ1_0, (void **)&mc->ffn_gate_shexp},
        {"mtp.0.ffn_up_shexp.weight",       ptq_sh,                   GGML_PTQ1_0, (void **)&mc->ffn_up_shexp},
        {"mtp.0.ffn_down_shexp.weight",     ptq_sh,                   GGML_PTQ1_0, (void **)&mc->ffn_down_shexp},
        {"mtp.0.out_norm.weight",           MTP_E * 4,                GGML_F32,    (void **)&mc->out_norm},
    };

    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); i++) {
        if (!strcmp(name, specs[i].nm)) {
            if (wtype != specs[i].wt || nbytes != specs[i].nb) {
                fprintf(stderr, "[awzeal-mtp] tensor %s mismatch: got nb=%zu wt=%d, expected nb=%zu wt=%d\n",
                        name, nbytes, wtype, specs[i].nb, specs[i].wt);
                return -2;
            }
            void *dp = gpu_upload(host_ptr, nbytes);
            if (!dp) return -3;
            if (*specs[i].slot_ptr) cudaFree(*specs[i].slot_ptr);
            *specs[i].slot_ptr = dp;
            if (mc->n_tensors < 40) {
                MtpTensorRec *tr = &mc->tensors[mc->n_tensors++];
                strncpy(tr->name, name, sizeof(tr->name) - 1);
                tr->d_ptr = dp; tr->nbytes = nbytes; tr->wtype = wtype;
            }
            mc->weight_bytes += nbytes;
            mtp_check_ready(mc);
            return 0;
        }
    }
    return 1; /* unknown tensor skipped */
}

/* Read back uploaded GPU weight bytes for byte-exact GGUF <-> VRAM verification. Returns bytes copied or <0 on error. */
long long q4_mtp_read_tensor(void *handle, const char *name, void *host_out, size_t max_bytes) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->mtp || !name || !host_out) return -1;
    MtpCtx *mc = (MtpCtx *)e->mtp;
    for (int i = 0; i < mc->n_tensors; i++) {
        if (!strcmp(mc->tensors[i].name, name)) {
            if (max_bytes < mc->tensors[i].nbytes) return -2;
            cudaStreamSynchronize(e->stream);
            if (cudaMemcpy(host_out, mc->tensors[i].d_ptr, mc->tensors[i].nbytes, cudaMemcpyDeviceToHost) != cudaSuccess)
                return -3;
            return (long long)mc->tensors[i].nbytes;
        }
    }
    return -4;
}

int q4_mtp_is_ready(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    return (e && e->mtp && ((MtpCtx *)e->mtp)->ready) ? 1 : 0;
}

size_t q4_mtp_weight_bytes(void *handle) {
    Q4Engine *e = (Q4Engine *)handle;
    return (e && e->mtp) ? ((MtpCtx *)e->mtp)->weight_bytes : 0;
}

/* Propose up to max_draft (1..MTP_MAX_DRAFTS) tokens using the 1-layer PTQ1_0 Eagle/MTP draft head.
 * When adaptive != 0, selects verify width K in {1, 2, 4, 7} (i.e. n_ret in {0, 1, 3, 6}) using calibrated
 * RTX 5090 MoE wave step costs and the exact online-LSE top-1 confidence probabilities out_probs[0..n_draft-1].
 * Returns number of proposed draft tokens (0..max_draft). */
int q4_mtp_propose(
    void *handle, int slot, int32_t pending_tok, int target_pos,
    int max_draft, int adaptive, int32_t *out_draft, float *out_probs
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->mtp || slot < 0 || slot >= e->n_slots || max_draft <= 0) return 0;
    MtpCtx *mc = (MtpCtx *)e->mtp;
    if (!mc->ready) return 0;

    MtpSlotHost *ms = &mc->slots[slot];
    if (target_pos <= 0 || ms->saved_pos != target_pos - 1) return 0;

    int d = (max_draft > MTP_MAX_DRAFTS) ? MTP_MAX_DRAFTS : max_draft;
    cudaStream_t st = e->stream;
    int n_exec = d;
    int n_ret  = d;

    if (adaptive > 0) {
        /* 2-Stage Confidence-Gated Early-Exit within the trained 3-step HASS horizon (K in {1, 2, 3, 4}):
         *   Stage 1: Run ONLY step s=0 (~0.35 ms on RTX 5090).
         *     - If p_0 < 0.28f -> bail out to K=1 (0 drafts, fast B=1 target decode, 0 wasted verify rows!).
         *     - If p_0 < 0.45f -> return 1 draft (K=2) immediately without launching steps s=1..2!
         *   Stage 2: Only when p_0 >= 0.45f, launch the captured s=1..d_cap-1 tail graph -> K in {2, 3, 4}! */
        int d_cap = (d > 3) ? 3 : d;
        if (!mc->gtried[1] && getenv("AWZEAL_MTP_NO_GRAPH") == nullptr) {
            mtp_launch_draft_chain(e, mc, 1);
        }
        if (d_cap > 1) {
            mtp_ensure_tail_graph(e, mc, d_cap);
        }

        mc->h_meta[0] = slot;
        mc->h_meta[1] = target_pos - 1;
        mc->h_meta[2] = ms->kv_win_start;
        cudaMemcpyAsync(mc->d_meta,    mc->h_meta,   3 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(mc->d_cur_tok, &pending_tok, sizeof(int32_t),     cudaMemcpyHostToDevice, st);
        if (mc->is_blk40) {
            cudaMemcpyAsync(mc->d_b40_in_hc, mc->d_saved_h + (size_t)slot * Q4_HC_DIM,
                            Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
        } else {
            cudaMemcpyAsync(mc->d_in_h,    mc->d_saved_h + (size_t)slot * MTP_E,
                            MTP_E * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }

        mtp_launch_draft_chain(e, mc, 1);
        cudaMemcpyAsync(mc->h_out_drafts, mc->d_out_drafts, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(mc->h_out_probs,  mc->d_out_probs,  sizeof(float),   cudaMemcpyDeviceToHost, st);
        cudaError_t err1 = mtp_sync_stream_fast(mc, st);
        if (err1 != cudaSuccess) {
            fprintf(stderr, "[awzeal-mtp] propose stage1 CUDA error: %s\n", cudaGetErrorString(err1));
            return 0;
        }

        ms->eagle_kv_pos = target_pos;
        mc->n_propose_calls++;
        n_exec = 1;

        float p0 = mc->h_out_probs[0];
        if (p0 < 0.28f) {
            n_ret = 0;
        } else if (p0 < 0.45f || d_cap <= 1) {
            n_ret = 1;
        } else {
            mtp_launch_tail_chain(e, mc, d_cap);
            cudaMemcpyAsync(mc->h_out_drafts + 1, mc->d_out_drafts + 1, (size_t)(d_cap - 1) * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
            cudaMemcpyAsync(mc->h_out_probs  + 1, mc->d_out_probs  + 1, (size_t)(d_cap - 1) * sizeof(float),   cudaMemcpyDeviceToHost, st);
            cudaError_t err2 = mtp_sync_stream_fast(mc, st);
            if (err2 != cudaSuccess) {
                fprintf(stderr, "[awzeal-mtp] propose stage2 CUDA error: %s\n", cudaGetErrorString(err2));
                return 0;
            }
            n_exec = d_cap;
            float p1 = mc->h_out_probs[1];
            if (p1 < 0.20f) {
                n_ret = 1;
            } else if (d_cap >= 3 && p1 >= 0.28f) {
                n_ret = 3; /* RTX 5090 B<=4 MoE wave sweet spot: K=4 costs only +4.6% over K=3! */
            } else {
                n_ret = 2;
            }
        }
        for (int s = n_exec; s < d; s++) mc->h_out_probs[s] = 0.0f;
    } else {
        /* Fixed-width draft chain (s = 0..d-1 in a single CUDA graph) */
        if (!mc->gtried[d] && getenv("AWZEAL_MTP_NO_GRAPH") == nullptr) {
            mtp_launch_draft_chain(e, mc, d);
        }

        mc->h_meta[0] = slot;
        mc->h_meta[1] = target_pos - 1;
        mc->h_meta[2] = ms->kv_win_start;
        cudaMemcpyAsync(mc->d_meta,    mc->h_meta,   3 * sizeof(int32_t), cudaMemcpyHostToDevice, st);
        cudaMemcpyAsync(mc->d_cur_tok, &pending_tok, sizeof(int32_t),     cudaMemcpyHostToDevice, st);
        if (mc->is_blk40) {
            cudaMemcpyAsync(mc->d_b40_in_hc, mc->d_saved_h + (size_t)slot * Q4_HC_DIM,
                            Q4_HC_DIM * sizeof(float), cudaMemcpyDeviceToDevice, st);
        } else {
            cudaMemcpyAsync(mc->d_in_h,    mc->d_saved_h + (size_t)slot * MTP_E,
                            MTP_E * sizeof(float), cudaMemcpyDeviceToDevice, st);
        }

        mtp_launch_draft_chain(e, mc, d);

        cudaMemcpyAsync(mc->h_out_drafts, mc->d_out_drafts, (size_t)d * sizeof(int32_t), cudaMemcpyDeviceToHost, st);
        cudaMemcpyAsync(mc->h_out_probs,  mc->d_out_probs,  (size_t)d * sizeof(float),   cudaMemcpyDeviceToHost, st);
        cudaError_t errf = mtp_sync_stream_fast(mc, st);
        if (errf != cudaSuccess) {
            fprintf(stderr, "[awzeal-mtp] propose fixed CUDA error: %s\n", cudaGetErrorString(errf));
            return 0;
        }

        ms->eagle_kv_pos = target_pos;
        mc->n_propose_calls++;
        n_exec = d;
        n_ret  = d;
    }

    for (int s = 0; s < n_ret; s++) {
        int32_t t = mc->h_out_drafts[s];
        if (t < 0 || t >= Q4_VOCAB) t = 0;
        out_draft[s] = t;
    }
    if (out_probs) {
        for (int s = 0; s < d; s++) out_probs[s] = mc->h_out_probs[s];
        out_probs[7] = (float)n_exec;
    }
    mc->n_drafted_toks += (unsigned long long)n_ret;
    return n_ret;
}

/* Oracle parity test entry point: runs 1 MTP step from explicit host h_in [2048] + tok_in at eagle_pos, step_s. */
int q4_mtp_forward_debug(
    void *handle, int slot, const float *h_in, int32_t tok_in, int eagle_pos, int step_s,
    float *h_out, int32_t *top_tok_out, float *top_prob_out
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !e->mtp) return -1;
    MtpCtx *mc = (MtpCtx *)e->mtp;
    if (!mc->ready) return -2;
    cudaStream_t st = e->stream;

    const size_t dbg_dim = mc->is_blk40 ? (size_t)Q4_HC_DIM : (size_t)MTP_E;
    float *dbg_state = mc->is_blk40 ? mc->d_b40_in_hc : mc->d_in_h;
    mc->h_meta[0] = slot;
    mc->h_meta[1] = eagle_pos - step_s;
    mc->h_meta[2] = mc->slots[slot].kv_win_start;
    cudaMemcpyAsync(mc->d_meta,    mc->h_meta, 3 * sizeof(int32_t),      cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(mc->d_cur_tok, &tok_in,    sizeof(int32_t),          cudaMemcpyHostToDevice, st);
    cudaMemcpyAsync(dbg_state,     h_in,       dbg_dim * sizeof(float),  cudaMemcpyHostToDevice, st);

    mtp_launch_one_draft_step(e, mc, step_s);

    if (h_out) cudaMemcpyAsync(h_out, dbg_state, dbg_dim * sizeof(float), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(mc->h_out_drafts, mc->d_out_drafts + step_s, sizeof(int32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(mc->h_out_probs,  mc->d_out_probs  + step_s, sizeof(float),   cudaMemcpyDeviceToHost, st);
    if (cudaStreamSynchronize(st) != cudaSuccess) return -3;
    if (top_tok_out)  *top_tok_out  = mc->h_out_drafts[0];
    if (top_prob_out) *top_prob_out = mc->h_out_probs[0];
    return 0;
}

/* High-speed B=16 chunked hidden-state harvester for DGX Spark MTP training:
 * Runs exact 40-layer forward + final HC output mixer on tok_ids[0..n_toks-1] (skipping the 397.8 MiB output.weight!)
 * and copies exact BF16 post-HC hidden states [n_toks, 2048] to out_h_bf16. */
int q4_harvest_hidden_seq(
    void *handle, int slot, const int32_t *tok_ids, int n_toks,
    const void *ple_table_mmap, const int32_t *ple_rows_flat, uint16_t *out_h_bf16
) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || slot < 0 || slot >= e->n_slots || n_toks <= 0 || !out_h_bf16) return -1;
    q4_slot_reset(handle, slot);
    int rc = ensure_slot_pages(e, slot, n_toks - 1);
    if (rc < 0) return rc - 100;
#ifdef AWZEAL_PREFIX_KV_BUILD
    if (pkv_cow_range(e, slot, 0, n_toks - 1) < 0) return -103;
#endif

    uint16_t *d_bf16 = nullptr;
    if (cudaMalloc((void **)&d_bf16, (size_t)Q4_MAX_B * Q4_E * sizeof(uint16_t)) != cudaSuccess) return -2;

    const float inv_hc = 1.0f / (float)Q4_HC;
    int done = 0;
    while (done < n_toks) {
        if (done > 0) cudaStreamSynchronize(e->stream);
        int B = n_toks - done;
        if (B > Q4_MAX_B) B = Q4_MAX_B;

        gather_ple_batch(ple_table_mmap, e->ple_type, ple_rows_flat + (size_t)done * Q4_PLE_HEADS, B, e->h_ple_emb);
        for (int b = 0; b < B; b++) {
            e->h_toks[b]      = tok_ids[done + b];
            e->h_slots[b]     = slot;
            e->h_positions[b] = done + b;
        }
        cudaMemcpyAsync(e->d_ple_emb,   e->h_ple_emb,   (size_t)B * Q4_E * sizeof(float), cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_toks,      e->h_toks,      (size_t)B * sizeof(int32_t),      cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_slots,     e->h_slots,     (size_t)B * sizeof(int32_t),      cudaMemcpyHostToDevice, e->stream);
        cudaMemcpyAsync(e->d_positions, e->h_positions, (size_t)B * sizeof(int32_t),      cudaMemcpyHostToDevice, e->stream);

        /* Run 40 layers without output_w (logits_mode = 0), then collapse final HC -> e->d_cur [B, 2048] */
        run_forward_b(e, B, 1, slot, 0);
        k_grouped_rmsnorm_b<<<dim3(Q4_HC, B), 256, 0, e->stream>>>(e->d_res_hc, e->out_hc_norm, e->d_xn, Q4_E, Q4_HC, e->eps);
        launch_gemm_b(e->out_hc_down, GGML_BF16, e->d_xn, e->d_lo_inj, Q4_HC_LR, Q4_HC_DIM, B, inv_hc, e->stream);
        k_silu_inplace_b<<<dim3(1, B), 256, 0, e->stream>>>(e->d_lo_inj, Q4_HC_LR, Q4_HC_LR);
        launch_gemm_b(e->out_hc_up, GGML_BF16, e->d_lo_inj, e->d_hc_gate, Q4_HC_DIM, Q4_HC_LR, B, 1.0f, e->stream);
        k_hc_pre_mix_b<<<dim3(Q4_E / 256, B), 256, 0, e->stream>>>(e->d_xn, e->d_hc_gate, e->d_cur, Q4_E, Q4_HC);

        size_t nel = (size_t)B * Q4_E;
        k_mtp_f32_to_bf16<<<(unsigned)((nel + 255) >> 8), 256, 0, e->stream>>>(e->d_cur, d_bf16, nel);
        cudaMemcpyAsync(out_h_bf16 + (size_t)done * Q4_E, d_bf16, nel * sizeof(uint16_t), cudaMemcpyDeviceToHost, e->stream);
        done += B;
    }
    cudaError_t err = cudaStreamSynchronize(e->stream);
    cudaFree(d_bf16);
    return (err == cudaSuccess) ? 0 : -50;
}

} /* extern "C" */
