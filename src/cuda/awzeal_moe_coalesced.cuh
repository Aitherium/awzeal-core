/*
 * awzeal_moe_coalesced.cuh — Batched expert-coalesced MoE dispatch for awzeal_qwen4_v2 (AitherZeal-35B).
 *
 * Problem: the per-token MoE kernels (k_moe_gate_up_swiglu_*_b / k_moe_down_accum_mixed_b) launch
 * grid.y = B and every (token b, slot k) warp re-reads its expert's rows from VRAM. When B >= 2 streams
 * (continuous batching, MCTS k=4 rollouts, or a 16-token prefill chunk) route to overlapping experts,
 * the same PTQ1_0 rows are streamed once per routed token.
 *
 * Fix: one tiny bucket kernel groups the B*8 (token, slot) pairs by expert id (<= 256 buckets, sorted
 * by expert id, pairs in ascending b*8+k order => fully deterministic). Every expert GEMM block then
 * owns ONE unique active expert: each warp reads an expert weight row ONCE into registers per 128/256-
 * element block and dots it against every token routed to that expert (NT accumulators). The shared
 * expert is coalesced the same way (one row read for all B tokens).
 *
 * Parity: per-token arithmetic (fmaf order, per-block d scale, warp_sum butterfly, sum over k in slot
 * order 0..7) is identical to the sequential reference kernels => bit-exact output (max|Δ| == 0).
 *
 * Grids are sized by the static upper bound min(B*8, 256) unique experts and blocks past the device-
 * side n_unique exit immediately => safe for bucketed CUDA Graph capture (no host sync).
 *
 * Requires (from awzeal_qwen4_v2.cu): Q4_* constants, block_ptq1_0/block_q4_K/block_q6_K, d_fp16,
 * d_silu, warp_sum, ptq1_trit, get_scale_min_k4, WARPS_PER_BLK, GGML_* type ids.
 */
#pragma once

#define MOEC_MAX_PAIRS (Q4_MAX_B * Q4_TOPK_MAX)   /* 256 */

/* ------------------------------------------------------------------------------------------ */
/* 1. Bucket (token, slot) pairs by expert id. Grid = 1, Block = 256 (one thread per expert).  */
/*    dynexp: block stays Q4_N_EXP (= max 256) wide; with n_exp < 256 the lanes e >= n_exp see    */
/*    cnt == 0 (ids are always < n_exp), so buckets/offsets are identical for 64 / 128 / 256 E.   */
/* ------------------------------------------------------------------------------------------ */
__global__ void k_moec_bucket(
    const int32_t * __restrict__ topk_ids, /* [B, 8] */
    int n_pairs,                           /* B * 8 */
    int ch,                                /* max tokens per work item (= kernel NT) */
    int32_t * __restrict__ u_exp,          /* [<=B*8] work item -> expert id (experts ascending) */
    int32_t * __restrict__ u_off,          /* [<=B*8] work item -> offset into pairs */
    int32_t * __restrict__ u_cnt,          /* [<=B*8] work item -> #pairs (1..ch) */
    int32_t * __restrict__ pairs,          /* [B*8] pair index p = b*8+k grouped by expert */
    int32_t * __restrict__ n_unique        /* [1] number of work items */
) {
    __shared__ int32_t s_ids[MOEC_MAX_PAIRS];
    __shared__ int32_t s_items[Q4_N_EXP];
    __shared__ int32_t s_cnt[Q4_N_EXP];
    const int e = threadIdx.x;
    for (int i = e; i < n_pairs; i += blockDim.x) s_ids[i] = topk_ids[i];
    __syncthreads();
    int cnt = 0;
    for (int i = 0; i < n_pairs; i++) cnt += (s_ids[i] == e);
    const int nit = (cnt + ch - 1) / ch;
    s_items[e] = nit;
    s_cnt[e]   = cnt;
    __syncthreads();
    /* Hillis-Steele inclusive scans over 256 entries (items -> item idx, counts -> pair offsets) */
    for (int off = 1; off < Q4_N_EXP; off <<= 1) {
        int f = (e >= off) ? s_items[e - off] : 0;
        int c = (e >= off) ? s_cnt[e - off]   : 0;
        __syncthreads();
        s_items[e] += f;
        s_cnt[e]   += c;
        __syncthreads();
    }
    if (cnt > 0) {
        const int it0 = s_items[e] - nit;
        const int beg = s_cnt[e] - cnt;
        for (int j = 0; j < nit; j++) {
            u_exp[it0 + j] = e;
            u_off[it0 + j] = beg + j * ch;
            u_cnt[it0 + j] = min(ch, cnt - j * ch);
        }
        int j = beg;
        for (int i = 0; i < n_pairs; i++) if (s_ids[i] == e) pairs[j++] = i;
    }
    if (e == Q4_N_EXP - 1) n_unique[0] = s_items[e];
}

/* ------------------------------------------------------------------------------------------ */
/* 2. Multi-token row dots: weight row read once, per-token math identical to *_warp helpers. */
/* ------------------------------------------------------------------------------------------ */
template<int NT>
static __device__ __forceinline__ void dot_row_ptq1_multi(
    const block_ptq1_0 * __restrict__ row, const float * const *xs, int n, int K, int lane, float *out
) {
    const int nb = K >> 7;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (int b = 0; b < nb; b++) {
        const block_ptq1_0 *blk = row + b;
        const float d = d_fp16(__ldg(&blk->d));
        int base, step, ntr;
        if (lane < 16)      { base = lane;           step = 16; ntr = 5; }
        else if (lane < 24) { base = 80 + lane - 16; step = 8;  ntr = 5; }
        else if (lane < 26) { base = 120 + lane - 24; step = 2; ntr = 4; }
        else                { base = 0; step = 0; ntr = 0; }
        int tr0 = 0, tr1 = 0, tr2 = 0, tr3 = 0, tr4 = 0;
        if (ntr) {
            const uint32_t bv = __ldg(&blk->qs[lane]);
            tr0 = ptq1_trit(bv, 1u); tr1 = ptq1_trit(bv, 3u); tr2 = ptq1_trit(bv, 9u);
            tr3 = ptq1_trit(bv, 27u); tr4 = ptq1_trit(bv, 81u);
        }
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < n) {
                const float *xb = xs[t] + (b << 7) + base;
                float s = 0.0f;
                if (ntr) {
                    s = fmaf((float)tr0, xb[0],        s);
                    s = fmaf((float)tr1, xb[step],     s);
                    s = fmaf((float)tr2, xb[2 * step], s);
                    s = fmaf((float)tr3, xb[3 * step], s);
                    if (ntr == 5) s = fmaf((float)tr4, xb[4 * step], s);
                }
                acc[t] = fmaf(d, s, acc[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; t++) if (t < n) out[t] = warp_sum(acc[t]);
}

template<int NT>
static __device__ __forceinline__ void dot_row_ptq1_gate_up_multi(
    const block_ptq1_0 * __restrict__ row_g, const block_ptq1_0 * __restrict__ row_u,
    const float * const *xs, int n, int K, int lane, float *out_g, float *out_u
) {
    const int nb = K >> 7;
    float acc_g[NT], acc_u[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) { acc_g[t] = 0.0f; acc_u[t] = 0.0f; }
    int base, step, ntr;
    if (lane < 16)      { base = lane;           step = 16; ntr = 5; }
    else if (lane < 24) { base = 80 + lane - 16; step = 8;  ntr = 5; }
    else if (lane < 26) { base = 120 + lane - 24; step = 2; ntr = 4; }
    else                { base = 0; step = 0; ntr = 0; }
    for (int b = 0; b < nb; b++) {
        const block_ptq1_0 *bg = row_g + b;
        const block_ptq1_0 *bu = row_u + b;
        const float dg = d_fp16(__ldg(&bg->d));
        const float du = d_fp16(__ldg(&bu->d));
        int g0 = 0, g1 = 0, g2 = 0, g3 = 0, g4 = 0;
        int u0 = 0, u1 = 0, u2 = 0, u3 = 0, u4 = 0;
        if (ntr) {
            const uint32_t bvg = __ldg(&bg->qs[lane]);
            const uint32_t bvu = __ldg(&bu->qs[lane]);
            g0 = ptq1_trit(bvg, 1u); g1 = ptq1_trit(bvg, 3u); g2 = ptq1_trit(bvg, 9u);
            g3 = ptq1_trit(bvg, 27u); g4 = ptq1_trit(bvg, 81u);
            u0 = ptq1_trit(bvu, 1u); u1 = ptq1_trit(bvu, 3u); u2 = ptq1_trit(bvu, 9u);
            u3 = ptq1_trit(bvu, 27u); u4 = ptq1_trit(bvu, 81u);
        }
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t < n) {
                const float *xb = xs[t] + (b << 7) + base;
                float sg = 0.0f, su = 0.0f;
                if (ntr) {
                    const float x0 = xb[0];
                    const float x1 = xb[step];
                    const float x2 = xb[2 * step];
                    const float x3 = xb[3 * step];
                    sg = fmaf((float)g0, x0, sg); su = fmaf((float)u0, x0, su);
                    sg = fmaf((float)g1, x1, sg); su = fmaf((float)u1, x1, su);
                    sg = fmaf((float)g2, x2, sg); su = fmaf((float)u2, x2, su);
                    sg = fmaf((float)g3, x3, sg); su = fmaf((float)u3, x3, su);
                    if (ntr == 5) {
                        const float x4 = xb[4 * step];
                        sg = fmaf((float)g4, x4, sg); su = fmaf((float)u4, x4, su);
                    }
                }
                acc_g[t] = fmaf(dg, sg, acc_g[t]);
                acc_u[t] = fmaf(du, su, acc_u[t]);
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; t++) if (t < n) { out_g[t] = warp_sum(acc_g[t]); out_u[t] = warp_sum(acc_u[t]); }
}

template<int NT>
static __device__ __forceinline__ void dot_row_q4_K_multi(
    const block_q4_K * __restrict__ row, const float * const *xs, int n, int K, int lane, float *out
) {
    const int nb = K >> 8;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    for (int b = 0; b < nb; b++) {
        const block_q4_K *blk = row + b;
        const float d   = d_fp16(__ldg(&blk->d));
        const float min = d_fp16(__ldg(&blk->dmin));
        #pragma unroll
        for (int g = 0; g < 4; g++) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4(g * 2 + 0, blk->scales, sc1, m1);
            get_scale_min_k4(g * 2 + 1, blk->scales, sc2, m2);
            const float d1 = d * (float)sc1, mm1 = min * (float)m1;
            const float d2 = d * (float)sc2, mm2 = min * (float)m2;
            const uint8_t qv = __ldg(&blk->qs[g * 32 + lane]);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t < n) {
                    const float *xb = xs[t] + (b << 8);
                    acc[t] = fmaf(d1 * (float)(qv & 0x0F) - mm1, xb[g * 64 + lane],      acc[t]);
                    acc[t] = fmaf(d2 * (float)(qv >> 4)   - mm2, xb[g * 64 + 32 + lane], acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; t++) if (t < n) out[t] = warp_sum(acc[t]);
}

template<int NT>
static __device__ __forceinline__ void dot_row_q6_K_multi(
    const block_q6_K * __restrict__ row, const float * const *xs, int n, int K, int lane, float *out
) {
    const int nb = K >> 8;
    float acc[NT];
    #pragma unroll
    for (int t = 0; t < NT; t++) acc[t] = 0.0f;
    const int is = lane >> 4;
    for (int b = 0; b < nb; b++) {
        const block_q6_K *blk = row + b;
        const float d = d_fp16(__ldg(&blk->d));
        #pragma unroll
        for (int half = 0; half < 2; half++) {
            const uint8_t *ql = blk->ql + half * 64;
            const uint8_t *qh = blk->qh + half * 32;
            const int8_t  *sc = blk->scales + half * 8;
            const uint8_t ql0 = __ldg(&ql[lane]);
            const uint8_t ql1 = __ldg(&ql[lane + 32]);
            const uint8_t qhv = __ldg(&qh[lane]);
            const int q1 = (int)((ql0 & 0x0F) | (((qhv >> 0) & 3) << 4)) - 32;
            const int q2 = (int)((ql1 & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32;
            const int q3 = (int)((ql0 >> 4)   | (((qhv >> 4) & 3) << 4)) - 32;
            const int q4 = (int)((ql1 >> 4)   | (((qhv >> 6) & 3) << 4)) - 32;
            const float w1 = (float)(sc[is + 0] * q1), w2 = (float)(sc[is + 2] * q2);
            const float w3 = (float)(sc[is + 4] * q3), w4 = (float)(sc[is + 6] * q4);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t < n) {
                    const float *xh = xs[t] + (b << 8) + half * 128;
                    float s = 0.0f;
                    s = fmaf(w1, xh[lane +  0], s);
                    s = fmaf(w2, xh[lane + 32], s);
                    s = fmaf(w3, xh[lane + 64], s);
                    s = fmaf(w4, xh[lane + 96], s);
                    acc[t] = fmaf(d, s, acc[t]);
                }
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < NT; t++) if (t < n) out[t] = warp_sum(acc[t]);
}

/* ------------------------------------------------------------------------------------------ */
/* 3. Coalesced routed-expert gate+up+SwiGLU. Grid = (512 / WARPS_PER_BLK, min(B*8,256)).      */
/*    blockIdx.y = unique-expert index; each warp = one intermediate row r of that expert.    */
/* ------------------------------------------------------------------------------------------ */
template<int NT, int WT>  /* WT: GGML_PTQ1_0 (X = rotated) or GGML_Q4_K */
__global__ void k_moec_gate_up_swiglu(
    const void * __restrict__ W_gate, const void * __restrict__ W_up,
    const float * __restrict__ X,          /* [B, 2048] (rotated for PTQ1_0) */
    const int32_t * __restrict__ u_exp, const int32_t * __restrict__ u_off,
    const int32_t * __restrict__ u_cnt, const int32_t * __restrict__ pairs,
    const int32_t * __restrict__ n_unique,
    float * __restrict__ act_out,          /* [B, top_k, 512] */
    int top_k
) {
    const int u = blockIdx.y;
    if (u >= n_unique[0]) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= Q4_MOE_INTER) return;
    const int e   = u_exp[u];
    const int beg = u_off[u];
    const int cnt = u_cnt[u];
    const size_t row_idx = (size_t)e * Q4_MOE_INTER + r;
    for (int c0 = 0; c0 < cnt; c0 += NT) {
        const int n = min(NT, cnt - c0);
        const float *xs[NT];
        int pp[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const int p = (t < n) ? pairs[beg + c0 + t] : 0;
            pp[t] = p;
            const int tok_b = (top_k == 8) ? (p >> 3) : (top_k == 16 ? (p >> 4) : (p / top_k));
            xs[t] = X + (size_t)tok_b * Q4_E;   /* p = b*top_k + k */
        }
        float g[NT], up[NT];
        if (WT == GGML_PTQ1_0) {
            const size_t bs = Q4_E >> 7;
            dot_row_ptq1_gate_up_multi<NT>((const block_ptq1_0 *)W_gate + row_idx * bs,
                                           (const block_ptq1_0 *)W_up   + row_idx * bs, xs, n, Q4_E, lane, g, up);
        } else {
            const size_t bs = Q4_E >> 8;
            dot_row_q4_K_multi<NT>((const block_q4_K *)W_gate + row_idx * bs, xs, n, Q4_E, lane, g);
            dot_row_q4_K_multi<NT>((const block_q4_K *)W_up   + row_idx * bs, xs, n, Q4_E, lane, up);
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t++)
                if (t < n) act_out[(size_t)pp[t] * Q4_MOE_INTER + r] = d_silu(g[t]) * up[t];
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* 4. Coalesced routed-expert down projection -> per-pair partials [B, 8, 2048].              */
/*    Grid = (2048 / WARPS_PER_BLK, min(B*8,256)).                                            */
/* ------------------------------------------------------------------------------------------ */
template<int NT, int DT>  /* DT: GGML_PTQ1_0 / GGML_Q6_K / GGML_Q4_K (compile-time => minimal registers) */
__global__ void k_moec_down_partial(
    const void * __restrict__ W_down_exps,
    const float * __restrict__ act,        /* [B, 8, 512] (rotated for PTQ1_0) */
    const int32_t * __restrict__ u_exp, const int32_t * __restrict__ u_off,
    const int32_t * __restrict__ u_cnt, const int32_t * __restrict__ pairs,
    const int32_t * __restrict__ n_unique,
    float * __restrict__ partial           /* [B, 8, 2048] */
) {
    const int u = blockIdx.y;
    if (u >= n_unique[0]) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= Q4_E) return;
    const int e   = u_exp[u];
    const int beg = u_off[u];
    const int cnt = u_cnt[u];
    const size_t row_idx = (size_t)e * Q4_E + r;
    for (int c0 = 0; c0 < cnt; c0 += NT) {
        const int n = min(NT, cnt - c0);
        const float *xs[NT];
        int pp[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const int p = (t < n) ? pairs[beg + c0 + t] : 0;
            pp[t] = p;
            xs[t] = act + (size_t)p * Q4_MOE_INTER;
        }
        float o[NT];
        if (DT == GGML_PTQ1_0)
            dot_row_ptq1_multi<NT>((const block_ptq1_0 *)W_down_exps + row_idx * (Q4_MOE_INTER >> 7), xs, n, Q4_MOE_INTER, lane, o);
        else if (DT == GGML_Q6_K)
            dot_row_q6_K_multi<NT>((const block_q6_K *)W_down_exps + row_idx * (Q4_MOE_INTER >> 8), xs, n, Q4_MOE_INTER, lane, o);
        else
            dot_row_q4_K_multi<NT>((const block_q4_K *)W_down_exps + row_idx * (Q4_MOE_INTER >> 8), xs, n, Q4_MOE_INTER, lane, o);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t++) if (t < n) partial[(size_t)pp[t] * Q4_E + r] = o[t];
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* 4b. Hybrid per-expert PTQ1_0/Q4_K/Q6_K + LB2 coalesced kernels.                             */
/*     dense_slot[e] >= 0 maps hot expert e to its compacted dense/PTQ1_0 slice index;        */
/*     dense_slot[e] <  0 skips expert e here (computed by companion LB2 v3 kernel).          */
/* ------------------------------------------------------------------------------------------ */
template<int NT, int WT>
__global__ void k_moec_gate_up_swiglu_hybrid(
    const void * __restrict__ W_gate, const void * __restrict__ W_up,
    const int32_t * __restrict__ dense_slot,
    const float * __restrict__ X,          /* [B, 2048] (rotated for PTQ1_0) */
    const int32_t * __restrict__ u_exp, const int32_t * __restrict__ u_off,
    const int32_t * __restrict__ u_cnt, const int32_t * __restrict__ pairs,
    const int32_t * __restrict__ n_unique,
    float * __restrict__ act_out,          /* [B, top_k, 512] */
    int top_k
) {
    const int u = blockIdx.y;
    if (u >= n_unique[0]) return;
    const int e  = u_exp[u];
    const int es = dense_slot[e];
    if (es < 0) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= Q4_MOE_INTER) return;
    const int beg = u_off[u];
    const int cnt = u_cnt[u];
    const size_t row_idx = (size_t)es * Q4_MOE_INTER + r;
    for (int c0 = 0; c0 < cnt; c0 += NT) {
        const int n = min(NT, cnt - c0);
        const float *xs[NT];
        int pp[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const int p = (t < n) ? pairs[beg + c0 + t] : 0;
            pp[t] = p;
            const int tok_b = (top_k == 8) ? (p >> 3) : (top_k == 16 ? (p >> 4) : (p / top_k));
            xs[t] = X + (size_t)tok_b * Q4_E;
        }
        float g[NT], up[NT];
        if (WT == GGML_PTQ1_0) {
            const size_t bs = Q4_E >> 7;
            dot_row_ptq1_gate_up_multi<NT>((const block_ptq1_0 *)W_gate + row_idx * bs,
                                           (const block_ptq1_0 *)W_up   + row_idx * bs, xs, n, Q4_E, lane, g, up);
        } else {
            const size_t bs = Q4_E >> 8;
            dot_row_q4_K_multi<NT>((const block_q4_K *)W_gate + row_idx * bs, xs, n, Q4_E, lane, g);
            dot_row_q4_K_multi<NT>((const block_q4_K *)W_up   + row_idx * bs, xs, n, Q4_E, lane, up);
        }
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t++)
                if (t < n) act_out[(size_t)pp[t] * Q4_MOE_INTER + r] = d_silu(g[t]) * up[t];
        }
    }
}

template<int NT, int DT>
__global__ void k_moec_down_partial_hybrid(
    const void * __restrict__ W_down_exps,
    const int32_t * __restrict__ dense_slot,
    const float * __restrict__ act,        /* [B, 8, 512] (rotated for PTQ1_0) */
    const int32_t * __restrict__ u_exp, const int32_t * __restrict__ u_off,
    const int32_t * __restrict__ u_cnt, const int32_t * __restrict__ pairs,
    const int32_t * __restrict__ n_unique,
    float * __restrict__ partial           /* [B, 8, 2048] */
) {
    const int u = blockIdx.y;
    if (u >= n_unique[0]) return;
    const int e  = u_exp[u];
    const int es = dense_slot[e];
    if (es < 0) return;
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= Q4_E) return;
    const int beg = u_off[u];
    const int cnt = u_cnt[u];
    const size_t row_idx = (size_t)es * Q4_E + r;
    for (int c0 = 0; c0 < cnt; c0 += NT) {
        const int n = min(NT, cnt - c0);
        const float *xs[NT];
        int pp[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            const int p = (t < n) ? pairs[beg + c0 + t] : 0;
            pp[t] = p;
            xs[t] = act + (size_t)p * Q4_MOE_INTER;
        }
        float o[NT];
        if (DT == GGML_PTQ1_0)
            dot_row_ptq1_multi<NT>((const block_ptq1_0 *)W_down_exps + row_idx * (Q4_MOE_INTER >> 7), xs, n, Q4_MOE_INTER, lane, o);
        else if (DT == GGML_Q6_K)
            dot_row_q6_K_multi<NT>((const block_q6_K *)W_down_exps + row_idx * (Q4_MOE_INTER >> 8), xs, n, Q4_MOE_INTER, lane, o);
        else
            dot_row_q4_K_multi<NT>((const block_q4_K *)W_down_exps + row_idx * (Q4_MOE_INTER >> 8), xs, n, Q4_MOE_INTER, lane, o);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t++) if (t < n) partial[(size_t)pp[t] * Q4_E + r] = o[t];
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* 5. Coalesced shared-expert gate+up (one row read for all B tokens). Grid = 512/WARPS_PER_BLK */
/* ------------------------------------------------------------------------------------------ */
template<int NT>
__global__ void k_moec_shexp_gate_up_q4k(
    const block_q4_K * __restrict__ W_gate, const block_q4_K * __restrict__ W_up,
    const float * __restrict__ X, float * __restrict__ out, int B
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= Q4_SH_INTER) return;
    const size_t bs = Q4_E >> 8;
    for (int b0 = blockIdx.y * NT; b0 < B; b0 += NT * gridDim.y) {
        const int n = min(NT, B - b0);
        const float *xs[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) xs[t] = X + (size_t)(b0 + (t < n ? t : 0)) * Q4_E;
        float g[NT], up[NT];
        dot_row_q4_K_multi<NT>(W_gate + (size_t)r * bs, xs, n, Q4_E, lane, g);
        dot_row_q4_K_multi<NT>(W_up   + (size_t)r * bs, xs, n, Q4_E, lane, up);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t++) if (t < n) out[(size_t)(b0 + t) * Q4_SH_INTER + r] = d_silu(g[t]) * up[t];
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* 6. Combine: out[b,r] = sum_k w[b,k]*partial[b,k,r] (slot order) + shexp_down(r)·sh_act[b]*g */
/*    Shared-expert down row read once for all B tokens. Grid = 2048 / WARPS_PER_BLK.          */
/* ------------------------------------------------------------------------------------------ */
template<int NT>
__global__ void k_moec_combine(
    const float * __restrict__ partial,    /* [B, top_k, 2048] */
    const float * __restrict__ topk_w,     /* [B, top_k] */
    const void * __restrict__ W_down_sh, int sh_t,
    const float * __restrict__ sh_act,     /* [B, 512] */
    const float * __restrict__ d_sh_gate,  /* [B] */
    float * __restrict__ out, int B, int top_k /* [B, 2048] */
) {
    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r    = blockIdx.x * WARPS_PER_BLK + wid;
    if (r >= Q4_E) return;
    const size_t bs = Q4_SH_INTER >> 8;
    for (int b0 = blockIdx.y * NT; b0 < B; b0 += NT * gridDim.y) {
        const int n = min(NT, B - b0);
        const float *xs[NT];
        #pragma unroll
        for (int t = 0; t < NT; t++) xs[t] = sh_act + (size_t)(b0 + (t < n ? t : 0)) * Q4_SH_INTER;
        float sh_v[NT];
        if (sh_t == GGML_Q6_K) dot_row_q6_K_multi<NT>((const block_q6_K *)W_down_sh + (size_t)r * bs, xs, n, Q4_SH_INTER, lane, sh_v);
        else                   dot_row_q4_K_multi<NT>((const block_q4_K *)W_down_sh + (size_t)r * bs, xs, n, Q4_SH_INTER, lane, sh_v);
        if (lane == 0) {
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                if (t < n) {
                    const int b = b0 + t;
                    const float *tws = topk_w + (size_t)b * top_k;
                    const float *pb  = partial + (size_t)b * top_k * Q4_E + r;
                    float acc = 0.0f;
                    for (int k = 0; k < top_k; k++) acc += tws[k] * pb[(size_t)k * Q4_E];
                    out[(size_t)b * Q4_E + r] = acc + sh_v[t] * d_sh_gate[b];
                }
            }
        }
    }
}

/* ------------------------------------------------------------------------------------------ */
/* Host launcher: full routed+shared MoE block after router select.                           */
/* ------------------------------------------------------------------------------------------ */
struct MoECBufs {
    int32_t *u_exp, *u_off, *u_cnt, *pairs, *n_unique;  /* bucket meta */
    float   *partial;                                   /* [Q4_MAX_B, 8, 2048] */
};

static inline void moec_free(MoECBufs *m) {
    if (m->u_exp) cudaFree(m->u_exp);
    if (m->u_off) cudaFree(m->u_off);
    if (m->u_cnt) cudaFree(m->u_cnt);
    if (m->pairs) cudaFree(m->pairs);
    if (m->n_unique) cudaFree(m->n_unique);
    if (m->partial) cudaFree(m->partial);
    *m = {};
}

static inline int moec_alloc(MoECBufs *m, int max_b) {
    *m = {};
    size_t np = (size_t)max_b * Q4_TOPK_MAX;
    if (cudaMalloc(&m->u_exp, np * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&m->u_off, np * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&m->u_cnt, np * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&m->pairs, np * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&m->n_unique, sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&m->partial, np * Q4_E * sizeof(float)) != cudaSuccess) {
        cudaGetLastError();
        moec_free(m);
        return -1;
    }
    return 0;
}

/* Tokens per work item / per shared-expert warp. Small chunks keep SM parallelism high while still
 * decoding each weight row once per chunk; override with env MOEC_CH in benchmarks or ch_override > 0
 * (used by single-slot K-row speculative verify so shared experts across consecutive tokens are read once). */
static int moec_ch_for(int B, int ch_override = 0) {
    int ch = ch_override;
    if (ch <= 0) {
        static int env = -1;
        if (env < 0) { const char *v = getenv("MOEC_CH"); env = v ? atoi(v) : 0; }
        ch = env > 0 ? env : (B >= 32 ? 8 : (B >= 16 ? 4 : 2));
    }
    if (ch > 16) ch = 16;
    while (ch > 1 && ch / 2 >= B) ch >>= 1;   /* never wider than B */
    return ch <= 1 ? 1 : ch <= 2 ? 2 : ch <= 4 ? 4 : ch <= 8 ? 8 : 16;
}

#define MOEC_DISPATCH_NT(CH, CALL) \
    do { if ((CH) <= 1) { constexpr int NT_ = 1; CALL; } \
         else if ((CH) <= 2) { constexpr int NT_ = 2; CALL; } \
         else if ((CH) <= 4) { constexpr int NT_ = 4; CALL; } \
         else if ((CH) <= 8) { constexpr int NT_ = 8; CALL; } \
         else { constexpr int NT_ = 16; CALL; } } while (0)

/* Bucket + shared expert gate/up. Call right after k_moe_router_select_and_shgate_b.
 * Shared expert already has 128-512 grid.x blocks (saturates all SMs), so coalesce across full B (sh_ch)
 * to read dense shared-expert weights ONCE per verify step instead of ceil(B/ch) times. */
static inline int moec_shexp_ch_for(int B) {
    return B <= 1 ? 1 : B <= 2 ? 2 : B <= 4 ? 4 : B <= 8 ? 8 : 16;
}

static inline void moec_launch_bucket_shexp(
    MoECBufs *m, const int32_t *d_topk_ids, int B,
    const void *W_gate_sh, const void *W_up_sh, const float *X, float *sh_act, cudaStream_t st,
    int ch_override = 0, int top_k = Q4_TOPK
) {
    const int ch = moec_ch_for(B, ch_override);
    const int sh_ch = moec_shexp_ch_for(B);
    k_moec_bucket<<<1, Q4_N_EXP, 0, st>>>(d_topk_ids, B * top_k, ch, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique);
    MOEC_DISPATCH_NT(sh_ch, (k_moec_shexp_gate_up_q4k<NT_><<<dim3(Q4_SH_INTER / WARPS_PER_BLK, (B + sh_ch - 1) / sh_ch), WARPS_PER_BLK * 32, 0, st>>>(
        (const block_q4_K *)W_gate_sh, (const block_q4_K *)W_up_sh, X, sh_act, B)));
}

static inline void moec_launch_gate_up(
    MoECBufs *m, int B, const void *W_gate, const void *W_up, int wtype, const float *X, float *act, cudaStream_t st,
    int ch_override = 0, int top_k = Q4_TOPK
) {
    const int ch = moec_ch_for(B, ch_override);
    const int max_items = B * top_k;   /* every item holds >= 1 pair */
    dim3 grid(Q4_MOE_INTER / WARPS_PER_BLK, max_items);
    if (wtype == GGML_PTQ1_0)
        MOEC_DISPATCH_NT(ch, (k_moec_gate_up_swiglu<NT_, GGML_PTQ1_0><<<grid, WARPS_PER_BLK * 32, 0, st>>>(
            W_gate, W_up, X, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, act, top_k)));
    else
        MOEC_DISPATCH_NT(ch, (k_moec_gate_up_swiglu<NT_, GGML_Q4_K><<<grid, WARPS_PER_BLK * 32, 0, st>>>(
            W_gate, W_up, X, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, act, top_k)));
}

static inline void moec_launch_down_combine(
    MoECBufs *m, int B, const void *W_down, int down_t, const float *act,
    const float *topk_w, const void *W_down_sh, int sh_t, const float *sh_act, const float *sh_gate,
    float *out, cudaStream_t st,
    int ch_override = 0, int top_k = Q4_TOPK
) {
    const int ch = moec_ch_for(B, ch_override);
    const int max_items = B * top_k;
    const dim3 gd(Q4_E / WARPS_PER_BLK, max_items);
    if (down_t == GGML_PTQ1_0)
        MOEC_DISPATCH_NT(ch, (k_moec_down_partial<NT_, GGML_PTQ1_0><<<gd, WARPS_PER_BLK * 32, 0, st>>>(
            W_down, act, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, m->partial)));
    else if (down_t == GGML_Q6_K)
        MOEC_DISPATCH_NT(ch, (k_moec_down_partial<NT_, GGML_Q6_K><<<gd, WARPS_PER_BLK * 32, 0, st>>>(
            W_down, act, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, m->partial)));
    else
        MOEC_DISPATCH_NT(ch, (k_moec_down_partial<NT_, GGML_Q4_K><<<gd, WARPS_PER_BLK * 32, 0, st>>>(
            W_down, act, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, m->partial)));
    const int sh_ch = moec_shexp_ch_for(B);
    MOEC_DISPATCH_NT(sh_ch, (k_moec_combine<NT_><<<dim3(Q4_E / WARPS_PER_BLK, (B + sh_ch - 1) / sh_ch), WARPS_PER_BLK * 32, 0, st>>>(
        m->partial, topk_w, W_down_sh, sh_t, sh_act, sh_gate, out, B, top_k)));
}

static inline void moec_launch_gate_up_hybrid(
    MoECBufs *m, int B, const void *W_gate, const void *W_up, int wtype,
    const int32_t *d_dense_slot, const float *X, float *act, cudaStream_t st, int ch_override = 0, int top_k = Q4_TOPK
) {
    const int ch = moec_ch_for(B, ch_override);
    const int max_items = B * top_k;
    dim3 grid(Q4_MOE_INTER / WARPS_PER_BLK, max_items);
    if (wtype == GGML_PTQ1_0)
        MOEC_DISPATCH_NT(ch, (k_moec_gate_up_swiglu_hybrid<NT_, GGML_PTQ1_0><<<grid, WARPS_PER_BLK * 32, 0, st>>>(
            W_gate, W_up, d_dense_slot, X, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, act, top_k)));
    else
        MOEC_DISPATCH_NT(ch, (k_moec_gate_up_swiglu_hybrid<NT_, GGML_Q4_K><<<grid, WARPS_PER_BLK * 32, 0, st>>>(
            W_gate, W_up, d_dense_slot, X, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, act, top_k)));
}

static inline void moec_launch_down_partial_hybrid(
    MoECBufs *m, int B, const void *W_down, int down_t, const int32_t *d_dense_slot,
    const float *act, cudaStream_t st, int ch_override = 0, int top_k = Q4_TOPK
) {
    const int ch = moec_ch_for(B, ch_override);
    const int max_items = B * top_k;
    const dim3 gd(Q4_E / WARPS_PER_BLK, max_items);
    if (down_t == GGML_PTQ1_0)
        MOEC_DISPATCH_NT(ch, (k_moec_down_partial_hybrid<NT_, GGML_PTQ1_0><<<gd, WARPS_PER_BLK * 32, 0, st>>>(
            W_down, d_dense_slot, act, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, m->partial)));
    else if (down_t == GGML_Q6_K)
        MOEC_DISPATCH_NT(ch, (k_moec_down_partial_hybrid<NT_, GGML_Q6_K><<<gd, WARPS_PER_BLK * 32, 0, st>>>(
            W_down, d_dense_slot, act, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, m->partial)));
    else
        MOEC_DISPATCH_NT(ch, (k_moec_down_partial_hybrid<NT_, GGML_Q4_K><<<gd, WARPS_PER_BLK * 32, 0, st>>>(
            W_down, d_dense_slot, act, m->u_exp, m->u_off, m->u_cnt, m->pairs, m->n_unique, m->partial)));
}

static inline void moec_launch_only_combine(
    MoECBufs *m, int B, const float *topk_w, const void *W_down_sh, int sh_t,
    const float *sh_act, const float *sh_gate, float *out, cudaStream_t st, int ch_override = 0, int top_k = Q4_TOPK
) {
    (void)ch_override;
    const int sh_ch = moec_shexp_ch_for(B);
    MOEC_DISPATCH_NT(sh_ch, (k_moec_combine<NT_><<<dim3(Q4_E / WARPS_PER_BLK, (B + sh_ch - 1) / sh_ch), WARPS_PER_BLK * 32, 0, st>>>(
        m->partial, topk_w, W_down_sh, sh_t, sh_act, sh_gate, out, B, top_k)));
}
