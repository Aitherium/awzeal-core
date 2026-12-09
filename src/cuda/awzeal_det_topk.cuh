/*
 * awzeal_det_topk.cuh — deterministic QSA sparse-indexer Top-512 pool selection for awzeal_qwen4_v2
 *
 * Why: the production k_qsa_idx_gather512_b admits pools with atomicAdd (output ORDER depends on scheduling)
 * and admits threshold-bin ties with atomicSub on a budget (WHICH tied pools are kept depends on scheduling).
 * Once a context passes 2052 tokens (> 512 pools) attention therefore differs run-to-run: measured on the real
 * AitherZeal-35B weights, the SAME prompt prefilled twice differs by max|dlogit| = 0.05 (synthetic: 1.6e-5).
 * That is also what bounds any temp=0 reproducibility / parity test (prefix-KV, spec-decode) above 2052 tokens.
 *
 * Fix: 2-pass deterministic stream compaction. Pass 1: each of 64 blocks counts (> tbin, == tbin) pools in its
 * CONTIGUOUS index range. Pass 2: block j gets its output offset from the exclusive prefix of earlier blocks,
 * ties are admitted in pool-index order up to the budget, and every block writes with an ordered block scan.
 * Result: the same 512 pools as any valid tie-break, always the lowest-index ties, output sorted by pool index.
 * Histogram / threshold / max kernels are unchanged (integer atomics -> already deterministic).
 * Cost: one extra tiny kernel + ordered scan; same O(n_pools) reads as before.
 *
 * Enabled with -DAWZEAL_DET_TOPK (libawzeal_qwen4_v2_pkv.so is built with it). Without the define the
 * production gather kernel is used unchanged.
 */
#pragma once

#define DET_TOPK_BLKS 64
__device__ uint32_t g_det_topk_cnt[Q4_MAX_B * DET_TOPK_BLKS * 2];

static __device__ __forceinline__ int det_bin(float s, float inv_mx) {
    int bin = (int)(s * inv_mx);
    if (bin < 0) bin = 0;
    if (bin >= Q4_IDX_HIST_BINS) bin = Q4_IDX_HIST_BINS - 1;
    return bin;
}

/* exclusive block scan of a 0/1 flag over 256 threads (8 warps); returns prefix, writes block total */
static __device__ __forceinline__ int det_block_excl_scan(int flag, int *s_w, int *total) {
    const int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    unsigned m = __ballot_sync(0xFFFFFFFFu, flag);
    int in_warp = __popc(m & ((1u << lane) - 1u));
    __syncthreads();
    if (lane == 0) s_w[wid] = __popc(m);
    __syncthreads();
    int off = 0, tot = 0;
    #pragma unroll
    for (int w = 0; w < 8; w++) { int c = s_w[w]; if (w < wid) off += c; tot += c; }
    *total = tot;
    return off + in_warp;
}

__global__ void k_qsa_idx_count_det_b(
    const float * __restrict__ d_scores, const uint32_t * __restrict__ d_max_score_u,
    const int32_t * __restrict__ d_positions, const int32_t * __restrict__ d_thresh_bin, int max_pools
) {
    const int b = blockIdx.y;
    const int n_pools = (d_positions[b] + 1) >> 2;
    if (n_pools <= Q4_QSA_TOPK_POOLS) return;
    const int tbin = d_thresh_bin[b];
    if (tbin < 0) return;
    const float inv_mx = (float)(Q4_IDX_HIST_BINS - 1) / __uint_as_float(d_max_score_u[b]);
    const float *sc = d_scores + (size_t)b * max_pools;
    const int chunk = (n_pools + DET_TOPK_BLKS - 1) / DET_TOPK_BLKS;
    const int lo = blockIdx.x * chunk, hi = min(lo + chunk, n_pools);
    int gt = 0, eq = 0;
    for (int pb = lo + threadIdx.x; pb < hi; pb += blockDim.x) {
        int bin = det_bin(sc[pb], inv_mx);
        gt += (bin > tbin); eq += (bin == tbin);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { gt += __shfl_xor_sync(0xFFFFFFFFu, gt, o); eq += __shfl_xor_sync(0xFFFFFFFFu, eq, o); }
    __shared__ int s_gt[8], s_eq[8];
    if ((threadIdx.x & 31) == 0) { s_gt[threadIdx.x >> 5] = gt; s_eq[threadIdx.x >> 5] = eq; }
    __syncthreads();
    if (threadIdx.x == 0) {
        int G = 0, E = 0;
        for (int w = 0; w < 8; w++) { G += s_gt[w]; E += s_eq[w]; }
        g_det_topk_cnt[((size_t)b * DET_TOPK_BLKS + blockIdx.x) * 2 + 0] = (uint32_t)G;
        g_det_topk_cnt[((size_t)b * DET_TOPK_BLKS + blockIdx.x) * 2 + 1] = (uint32_t)E;
    }
}

__global__ void k_qsa_idx_write_det_b(
    const float * __restrict__ d_scores, const uint32_t * __restrict__ d_max_score_u,
    const int32_t * __restrict__ d_positions, const int32_t * __restrict__ d_thresh_bin,
    const int32_t * __restrict__ d_eq_budget, int32_t * __restrict__ d_sel_pools, int max_pools
) {
    const int b = blockIdx.y;
    const int n_pools = (d_positions[b] + 1) >> 2;
    if (n_pools <= Q4_QSA_TOPK_POOLS) return;
    int32_t *out = d_sel_pools + (size_t)b * Q4_QSA_TOPK_POOLS;
    const int tbin = d_thresh_bin[b];
    if (tbin < 0) {   /* all scores == 0: most recent 512 pools (same as production fallback) */
        if (blockIdx.x == 0)
            for (int i = threadIdx.x; i < Q4_QSA_TOPK_POOLS; i += blockDim.x) out[i] = n_pools - Q4_QSA_TOPK_POOLS + i;
        return;
    }
    const int budget = d_eq_budget[b];   /* read-only here (find_thresh value) */
    const float inv_mx = (float)(Q4_IDX_HIST_BINS - 1) / __uint_as_float(d_max_score_u[b]);
    const float *sc = d_scores + (size_t)b * max_pools;
    const int chunk = (n_pools + DET_TOPK_BLKS - 1) / DET_TOPK_BLKS;
    const int lo = blockIdx.x * chunk, hi = min(lo + chunk, n_pools);
    int gt_pre = 0, eq_pre = 0;
    for (int j = 0; j < (int)blockIdx.x; j++) {
        gt_pre += (int)g_det_topk_cnt[((size_t)b * DET_TOPK_BLKS + j) * 2 + 0];
        eq_pre += (int)g_det_topk_cnt[((size_t)b * DET_TOPK_BLKS + j) * 2 + 1];
    }
    int out_pos = gt_pre + min(eq_pre, budget);
    int eq_seen = eq_pre;
    __shared__ int s_w[8];
    for (int start = lo; start < hi; start += blockDim.x) {
        const int pb = start + threadIdx.x;
        int bin = (pb < hi) ? det_bin(sc[pb], inv_mx) : -1;
        int is_gt = (pb < hi) && bin > tbin;
        int is_eq = (pb < hi) && bin == tbin;
        int eq_tot, take_tot;
        int eq_rank = det_block_excl_scan(is_eq, s_w, &eq_tot);
        int take = is_gt || (is_eq && (eq_seen + eq_rank < budget));
        int t_rank = det_block_excl_scan(take, s_w, &take_tot);
        if (take && out_pos + t_rank < Q4_QSA_TOPK_POOLS) out[out_pos + t_rank] = pb;
        out_pos += take_tot;
        eq_seen += eq_tot;
    }
}

/* drop-in for the production k_qsa_idx_gather512_b launch */
static inline void det_topk_gather512(const float *scores, const uint32_t *max_u, const int32_t *positions,
                                      const int32_t *tbin, const int32_t *eqb, int32_t *sel, int max_pools,
                                      int B, cudaStream_t st) {
    k_qsa_idx_count_det_b<<<dim3(DET_TOPK_BLKS, B), 256, 0, st>>>(scores, max_u, positions, tbin, max_pools);
    k_qsa_idx_write_det_b<<<dim3(DET_TOPK_BLKS, B), 256, 0, st>>>(scores, max_u, positions, tbin, eqb, sel, max_pools);
}
