/* awzeal_batch.cu — Zeal Batch v1.1: vLLM-Style Continuous Batching + Bucketed CUDA Graphs
 *
 * Included at the bottom of awzeal_gpu_fwd.cu. Provides:
 *   - Slot-indexed parallel DeltaNet + Hadamarized 1.58-bit TurboQuant GQA kernels (grid.y = B)
 *   - Bucketed full-batch CUDA Graphs for B in {1, 2, 4, 8} (1 cudaGraphLaunch/step for ALL B users!)
 *   - Per-slot chunked prefill & reset (awzeal_cuda_slot_reset / awzeal_cuda_slot_prefill)
 */

#ifndef AWZEAL_BATCH_CU
#define AWZEAL_BATCH_CU

#define AWZEAL_FLASH_SPLITS 16u
#define AWZEAL_SAMP_MAX_CANDS 2048u
#define AWZEAL_SAMP_MAX_RECENT 512u

/* Block-uniform FWHT for blockDim.x == 256 and power-of-2 D in {128, 256} */
__device__ __forceinline__ void d_fwht_256_safe(float *s, uint32_t D, uint32_t tid) {
    if (tid < D) s[tid] *= rsqrtf((float)D);
    __syncthreads();
    for (uint32_t len = 1u; len < D; len <<= 1) {
        if (tid < D && (tid & len) == 0u) {
            float u = s[tid], v = s[tid + len];
            s[tid] = u + v;
            s[tid + len] = u - v;
        }
        __syncthreads();
    }
}

__global__ void k_conv1d_silu_b(
    float * __restrict__ conv_base, size_t slot_stride, size_t layer_off,
    const uint32_t * __restrict__ d_slots,
    const float * __restrict__ in_rows,
    const float * __restrict__ conv_w,
    float * __restrict__ w_conv_rows,
    uint32_t CH, uint32_t CK
) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t b = blockIdx.y;
    if (c >= CH) return;
    const uint32_t slot = d_slots[b];
    float *cs = conv_base + (size_t)slot * slot_stride + layer_off;
    const float *in_row = in_rows + (size_t)b * CH;
    float *w_conv = w_conv_rows + (size_t)b * CH;
    const float *w = conv_w + (size_t)c * CK;
    float s = 0.0f;
    for (uint32_t k = 0; k + 1u < CK; k++) s += cs[(size_t)k * CH + c] * w[k];
    float x_cur = in_row[c];
    s += x_cur * w[CK - 1u];
    w_conv[c] = d_silu(s);
    for (uint32_t k = 0; k + 2u < CK; k++) cs[(size_t)k * CH + c] = cs[(size_t)(k + 1u) * CH + c];
    if (CK >= 2u) cs[(size_t)(CK - 2u) * CH + c] = x_cur;
}

__global__ void k_l2norm_heads_b(float * __restrict__ w_conv_rows, uint32_t CH, uint32_t S, float eps) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    float *x = w_conv_rows + (size_t)b * CH + (size_t)h * S;
    double sum = 0.0;
    for (uint32_t i = threadIdx.x; i < S; i += blockDim.x) {
        double v = (double)x[i];
        sum += v * v;
    }
    __shared__ double s_sum[8];
    uint32_t lane = threadIdx.x & 31u, wid = threadIdx.x >> 5;
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_xor_sync(0xFFFFFFFFu, sum, off);
    if (lane == 0u) s_sum[wid] = sum;
    __syncthreads();
    if (threadIdx.x == 0u) {
        double tot = 0.0;
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t k = 0; k < nw; k++) tot += s_sum[k];
        float nr = sqrtf((float)tot);
        s_sum[0] = (double)(1.0f / (nr > eps ? nr : eps));
    }
    __syncthreads();
    float sc = (float)s_sum[0];
    for (uint32_t i = threadIdx.x; i < S; i += blockDim.x) x[i] *= sc;
}

__global__ void k_deltanet_step_b(
    float * __restrict__ ssm_base, size_t slot_stride, size_t layer_off,
    const uint32_t * __restrict__ d_slots,
    const float * __restrict__ w_conv_rows,
    const float * __restrict__ al_rows, const float * __restrict__ be_rows,
    const float * __restrict__ dt, const float * __restrict__ ssm_a,
    const float * __restrict__ ssm_norm,
    const float * __restrict__ z_rows,
    float * __restrict__ o_rows,
    uint32_t CH, uint32_t VD, uint32_t HV, uint32_t HKk, uint32_t S, uint32_t KD, float eps, int gdn_grouped
) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t j = threadIdx.x;
    if (j >= S) return;

    const uint32_t slot = d_slots[b];
    float *st = ssm_base + (size_t)slot * slot_stride + layer_off;
    const float *w_conv = w_conv_rows + (size_t)b * CH;
    const float *al = al_rows + (size_t)b * HV;
    const float *be = be_rows + (size_t)b * HV;
    const float *z_row = z_rows + (size_t)b * VD;
    float *o_row = o_rows + (size_t)b * VD;

    const float *q = w_conv + (size_t)(h % HKk) * S;
    const float *k = w_conv + KD + (size_t)(h % HKk) * S;
    const float *v = w_conv + 2u * KD + (size_t)h * S;

    __shared__ float s_q[256], s_k[256];
    s_q[j] = q[j];
    s_k[j] = k[j];
    __syncthreads();

    float beta = d_sigmoid(be[h]);
    float g = d_softplus(al[h] + dt[h]) * ssm_a[h];
    float eg = expf(g);
    float oscale = rsqrtf((float)S);

    float *row = st + ((size_t)h * S + j) * S;
    float a = 0.0f;
    for (uint32_t i = 0; i < S; i++) {
        float r = row[i] * eg;
        row[i] = r;
        a += r * s_k[i];
    }
    float delta = (v[j] - a) * beta;
    float bv = 0.0f;
    for (uint32_t i = 0; i < S; i++) {
        float r = row[i] + s_k[i] * delta;
        row[i] = r;
        bv += r * s_q[i];
    }
    float oh_j = bv * oscale;

    double sq = (double)oh_j * (double)oh_j;
    __shared__ double s_rms[8];
    uint32_t lane = j & 31u, wid = j >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0u) s_rms[wid] = sq;
    __syncthreads();
    if (j == 0u) {
        double tot = 0.0;
        uint32_t nw = (S + 31u) >> 5;
        for (uint32_t m = 0; m < nw; m++) tot += s_rms[m];
        s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)S) + eps));
    }
    __syncthreads();
    float sc = (float)s_rms[0];
    float out_v = (oh_j * sc) * ssm_norm[j] * d_silu(z_row[(size_t)h * S + j]);

    uint32_t dst_h = h;
    if (gdn_grouped) {
        uint32_t rep = HV / HKk;
        uint32_t nk  = h % HKk;
        uint32_t r   = h / HKk;
        dst_h = r + rep * nk;
    }
    o_row[(size_t)dst_h * S + j] = out_v;
}

__global__ void k_qk_norm_rope_kv_b(
    float * __restrict__ q_rows, float * __restrict__ k_rows, const float * __restrict__ v_rows,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm,
    uint8_t * __restrict__ kc_q_base, __half * __restrict__ kc_s_base,
    uint8_t * __restrict__ vc_q_base, __half * __restrict__ vc_s_base,
    size_t slot_q_stride, size_t slot_s_stride, size_t layer_q_off, size_t layer_s_off,
    const uint32_t * __restrict__ d_slots, const uint32_t * __restrict__ d_positions,
    const int32_t * __restrict__ d_slot_rope_delta,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t KW, uint32_t n_rot,
    float eps, float rope_base, int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale
) {
    const uint32_t blk = blockIdx.x;
    const uint32_t b   = blockIdx.y;
    const uint32_t i   = threadIdx.x;
    if (i >= D) return;

    const uint32_t slot = d_slots[b];
    const uint32_t pos  = d_positions[b];
    const int32_t  rpos = (int32_t)pos - (d_slot_rope_delta ? d_slot_rope_delta[slot] : 0);
    float *q_buf = q_rows + (size_t)b * QW;
    float *k_buf = k_rows + (size_t)b * KW;
    const float *v_buf = v_rows + (size_t)b * KW;

    const int is_k = (blk >= H);
    const uint32_t h = is_k ? (blk - H) : blk;
    float *vec = is_k ? (k_buf + (size_t)h * D) : (q_buf + (size_t)h * QS);
    const float *nw = is_k ? k_norm : q_norm;

    __shared__ float s_v[256];
    float val = vec[i];
    double sq = (double)val * (double)val;
    __shared__ double s_rms[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0u) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0u) {
        double tot = 0.0;
        uint32_t nw_cnt = (D + 31u) >> 5;
        for (uint32_t m = 0; m < nw_cnt; m++) tot += s_rms[m];
        s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)D) + eps));
    }
    __syncthreads();
    s_v[i] = (val * (float)s_rms[0]) * nw[i];
    __syncthreads();

    uint32_t half_r = n_rot >> 1;
    if (i < half_r) {
        double theta = (double)rpos * pow((double)rope_base, -2.0 * (double)i / (double)n_rot);
        float th = (float)theta, ms = 1.0f;
        if (yarn) {
            float ti = y_fs * th;
            float orig = th;
            th = ti;
            ms = y_attn;
            if (y_ext != 0.0f) {
                float den = y_corr1 - y_corr0;
                float y = ((float)i - y_corr0) / (den > 0.001f ? den : 0.001f);
                float ramp = (1.0f - fminf(fmaxf(y, 0.0f), 1.0f)) * y_ext;
                th = ti * (1.0f - ramp) + orig * ramp;
                ms = y_mscale;
            }
        }
        float sn = sinf(th) * ms, cs = cosf(th) * ms;
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i] = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();

    vec[i] = s_v[i];
    if (is_k) {
        uint8_t *kc_q = kc_q_base + (size_t)slot * slot_q_stride + layer_q_off;
        __half  *kc_s = kc_s_base + (size_t)slot * slot_s_stride + layer_s_off;
        uint8_t *vc_q = vc_q_base + (size_t)slot * slot_q_stride + layer_q_off;
        __half  *vc_s = vc_s_base + (size_t)slot * slot_s_stride + layer_s_off;
        uint32_t D4 = D >> 2;
        size_t head_idx = (size_t)pos * HK + h;
        d_turboquant_pack(s_v, kc_q + head_idx * D4, kc_s + head_idx, D, i);
        __syncthreads();
        s_v[i] = v_buf[(size_t)h * D + i];
        __syncthreads();
        d_turboquant_pack(s_v, vc_q + head_idx * D4, vc_s + head_idx, D, i);
    }
}

__global__ void k_gqa_attn_b(
    const float * __restrict__ q_rows,
    const uint8_t * __restrict__ kc_q_base, const __half * __restrict__ kc_s_base,
    const uint8_t * __restrict__ vc_q_base, const __half * __restrict__ vc_s_base,
    size_t slot_q_stride, size_t slot_s_stride, size_t layer_q_off, size_t layer_s_off,
    const uint32_t * __restrict__ d_slots, const uint32_t * __restrict__ d_positions,
    float * __restrict__ o_rows,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t OW, int dense
) {
    const uint32_t h = blockIdx.x;
    const uint32_t b = blockIdx.y;
    const uint32_t i = threadIdx.x;
    if (i >= D) return;

    const uint32_t slot  = d_slots[b];
    const uint32_t n_pos = d_positions[b] + 1u;
    const uint8_t *kc_q  = kc_q_base + (size_t)slot * slot_q_stride + layer_q_off;
    const __half  *kc_s  = kc_s_base + (size_t)slot * slot_s_stride + layer_s_off;
    const uint8_t *vc_q  = vc_q_base + (size_t)slot * slot_q_stride + layer_q_off;
    const __half  *vc_s  = vc_s_base + (size_t)slot * slot_s_stride + layer_s_off;

    const uint32_t kh = h / (H / HK);
    const float *q    = q_rows + (size_t)b * QW + (size_t)h * QS;
    const float *gate = q + D;
    const float kq_scale = rsqrtf((float)D);
    const uint32_t D4 = D >> 2;
    const uint32_t byte_i = i >> 2;
    const uint32_t shift_i = (i & 3u) * 2u;

    __shared__ float s_q[256];
    s_q[i] = q[i];
    __syncthreads();
    d_fwht_inplace(s_q, D, i);
    const float q_i = s_q[i];

    float m_max = -3.0e38f, l_sum = 0.0f, acc_o = 0.0f;
    __shared__ float s_dot[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    uint32_t nw = (D + 31u) >> 5;

    for (uint32_t p = 0; p < n_pos; p++) {
        size_t head_idx = (size_t)p * HK + kh;
        float ks = __half2float(kc_s[head_idx]);
        float vs = __half2float(vc_s[head_idx]);
        int kt = (int)((kc_q[head_idx * D4 + byte_i] >> shift_i) & 3u) - 1;
        int vt = (int)((vc_q[head_idx * D4 + byte_i] >> shift_i) & 3u) - 1;
        float prod = ((float)kt * ks) * q_i;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0u) s_dot[wid] = prod;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nw; k++) tot += s_dot[k];
            s_dot[0] = tot * kq_scale;
        }
        __syncthreads();
        float s = s_dot[0];
        float m_new = fmaxf(m_max, s);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(s - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc_o = acc_o * exp_old + exp_cur * ((float)vt * vs);
        m_max = m_new;
    }
    s_q[i] = acc_o / l_sum;
    __syncthreads();
    d_fwht_inplace(s_q, D, i);
    float out_v = s_q[i];
    if (!dense) out_v *= d_sigmoid(gate[i]);
    o_rows[(size_t)b * OW + (size_t)h * D + i] = out_v;
}

/* Split-K FlashDecoding Stage 1: 16 splits x 8 warps/block = 128 parallel warps per head,
 * ZERO __syncthreads() inside the KV loop, 100% coalesced 64B/32B TurboQuant KV loads! */
__global__ void k_gqa_attn_split_b(
    const float * __restrict__ q_rows,
    const uint8_t * __restrict__ kc_q_base, const __half * __restrict__ kc_s_base,
    const uint8_t * __restrict__ vc_q_base, const __half * __restrict__ vc_s_base,
    size_t slot_q_stride, size_t slot_s_stride, size_t layer_q_off, size_t layer_s_off,
    const uint32_t * __restrict__ d_slots, const uint32_t * __restrict__ d_positions,
    float * __restrict__ d_flash_o, float * __restrict__ d_flash_m, float * __restrict__ d_flash_l,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW
) {
    const uint32_t h   = blockIdx.x;
    const uint32_t b   = blockIdx.y;
    const uint32_t sp  = blockIdx.z;
    const uint32_t tid = threadIdx.x; /* 0..255 */
    const uint32_t wid = tid >> 5;    /* 0..7 */
    const uint32_t lane = tid & 31u;  /* 0..31 */

    const uint32_t slot  = d_slots[b];
    const uint32_t n_pos = d_positions[b] + 1u;
    const uint32_t chunk = (n_pos + AWZEAL_FLASH_SPLITS - 1u) / AWZEAL_FLASH_SPLITS;
    const uint32_t p_start = sp * chunk;
    const size_t split_idx = ((size_t)b * H + h) * AWZEAL_FLASH_SPLITS + sp;
    if (p_start >= n_pos) {
        if (tid == 0u) {
            d_flash_m[split_idx] = -3.0e38f;
            d_flash_l[split_idx] = 0.0f;
        }
        return;
    }
    const uint32_t p_end = (p_start + chunk < n_pos) ? (p_start + chunk) : n_pos;

    __shared__ float s_q[256];
    const float *q = q_rows + (size_t)b * QW + (size_t)h * QS;
    if (tid < D) s_q[tid] = q[tid];
    __syncthreads();
    d_fwht_256_safe(s_q, D, tid);

    const uint32_t epl = D >> 5;   /* 8 for D=256, 4 for D=128 */
    const uint32_t bpl = epl >> 2; /* 2 for D=256, 1 for D=128 */
    float q_r[8];
    float acc_o[8];
    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        q_r[k] = (k < epl) ? s_q[lane * epl + k] : 0.0f;
        acc_o[k] = 0.0f;
    }

    const uint32_t kh = h / (H / HK);
    const uint32_t D4 = D >> 2;
    const float kq_scale = rsqrtf((float)D);
    const uint8_t *kc_q = kc_q_base + (size_t)slot * slot_q_stride + layer_q_off;
    const __half  *kc_s = kc_s_base + (size_t)slot * slot_s_stride + layer_s_off;
    const uint8_t *vc_q = vc_q_base + (size_t)slot * slot_q_stride + layer_q_off;
    const __half  *vc_s = vc_s_base + (size_t)slot * slot_s_stride + layer_s_off;

    float m_max = -3.0e38f;
    float l_sum = 0.0f;

    for (uint32_t p = p_start + wid; p < p_end; p += 8u) {
        size_t head_idx = (size_t)p * HK + kh;
        float ks = __half2float(kc_s[head_idx]);
        float vs = __half2float(vc_s[head_idx]);
        const uint8_t *kp = kc_q + head_idx * D4 + lane * bpl;
        const uint8_t *vp = vc_q + head_idx * D4 + lane * bpl;
        float dot = 0.0f;
        if (bpl == 2u) {
            uint8_t kb0 = kp[0], kb1 = kp[1];
            dot += (float)((int)(kb0 & 3u) - 1) * q_r[0];
            dot += (float)((int)((kb0 >> 2) & 3u) - 1) * q_r[1];
            dot += (float)((int)((kb0 >> 4) & 3u) - 1) * q_r[2];
            dot += (float)((int)((kb0 >> 6) & 3u) - 1) * q_r[3];
            dot += (float)((int)(kb1 & 3u) - 1) * q_r[4];
            dot += (float)((int)((kb1 >> 2) & 3u) - 1) * q_r[5];
            dot += (float)((int)((kb1 >> 4) & 3u) - 1) * q_r[6];
            dot += (float)((int)((kb1 >> 6) & 3u) - 1) * q_r[7];
        } else {
            uint8_t kb0 = kp[0];
            dot += (float)((int)(kb0 & 3u) - 1) * q_r[0];
            dot += (float)((int)((kb0 >> 2) & 3u) - 1) * q_r[1];
            dot += (float)((int)((kb0 >> 4) & 3u) - 1) * q_r[2];
            dot += (float)((int)((kb0 >> 6) & 3u) - 1) * q_r[3];
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float s = dot * (ks * kq_scale);
        float m_new = fmaxf(m_max, s);
        float exp_old = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        float exp_cur = expf(s - m_new);
        float w_v = exp_cur * vs;
        l_sum = l_sum * exp_old + exp_cur;
        if (bpl == 2u) {
            uint8_t vb0 = vp[0], vb1 = vp[1];
            acc_o[0] = acc_o[0] * exp_old + w_v * (float)((int)(vb0 & 3u) - 1);
            acc_o[1] = acc_o[1] * exp_old + w_v * (float)((int)((vb0 >> 2) & 3u) - 1);
            acc_o[2] = acc_o[2] * exp_old + w_v * (float)((int)((vb0 >> 4) & 3u) - 1);
            acc_o[3] = acc_o[3] * exp_old + w_v * (float)((int)((vb0 >> 6) & 3u) - 1);
            acc_o[4] = acc_o[4] * exp_old + w_v * (float)((int)(vb1 & 3u) - 1);
            acc_o[5] = acc_o[5] * exp_old + w_v * (float)((int)((vb1 >> 2) & 3u) - 1);
            acc_o[6] = acc_o[6] * exp_old + w_v * (float)((int)((vb1 >> 4) & 3u) - 1);
            acc_o[7] = acc_o[7] * exp_old + w_v * (float)((int)((vb1 >> 6) & 3u) - 1);
        } else {
            uint8_t vb0 = vp[0];
            acc_o[0] = acc_o[0] * exp_old + w_v * (float)((int)(vb0 & 3u) - 1);
            acc_o[1] = acc_o[1] * exp_old + w_v * (float)((int)((vb0 >> 2) & 3u) - 1);
            acc_o[2] = acc_o[2] * exp_old + w_v * (float)((int)((vb0 >> 4) & 3u) - 1);
            acc_o[3] = acc_o[3] * exp_old + w_v * (float)((int)((vb0 >> 6) & 3u) - 1);
        }
        m_max = m_new;
    }

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8 * 256];
    if (lane == 0u) {
        s_wm[wid] = m_max;
        s_wl[wid] = l_sum;
    }
    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        if (k < epl) s_wo[wid * 256u + lane * epl + k] = acc_o[k];
    }
    __syncthreads();

    if (tid < D) {
        float m_blk = -3.0e38f;
        for (uint32_t w = 0; w < 8u; w++) {
            if (s_wl[w] > 0.0f && s_wm[w] > m_blk) m_blk = s_wm[w];
        }
        float l_blk = 0.0f, o_blk = 0.0f;
        for (uint32_t w = 0; w < 8u; w++) {
            if (s_wl[w] > 0.0f) {
                float sc = expf(s_wm[w] - m_blk);
                l_blk += s_wl[w] * sc;
                o_blk += s_wo[w * 256u + tid] * sc;
            }
        }
        d_flash_o[split_idx * D + tid] = o_blk;
        if (tid == 0u) {
            d_flash_m[split_idx] = m_blk;
            d_flash_l[split_idx] = l_blk;
        }
    }
}

/* Split-K FlashDecoding Stage 2: Exact online-softmax merge across AWZEAL_FLASH_SPLITS + inverse FWHT + gate */
__global__ void k_gqa_attn_merge_b(
    const float * __restrict__ q_rows,
    const float * __restrict__ d_flash_o, const float * __restrict__ d_flash_m, const float * __restrict__ d_flash_l,
    float * __restrict__ o_rows,
    uint32_t H, uint32_t D, uint32_t QS, uint32_t QW, uint32_t OW, int dense
) {
    const uint32_t h   = blockIdx.x;
    const uint32_t b   = blockIdx.y;
    const uint32_t tid = threadIdx.x;

    const size_t base = ((size_t)b * H + h) * AWZEAL_FLASH_SPLITS;
    __shared__ float s_q[256];
    if (tid < D) {
        float m_tot = -3.0e38f;
        for (uint32_t sp = 0; sp < AWZEAL_FLASH_SPLITS; sp++) {
            float ls = d_flash_l[base + sp];
            if (ls > 0.0f) {
                float ms = d_flash_m[base + sp];
                if (ms > m_tot) m_tot = ms;
            }
        }
        float l_tot = 0.0f, o_tot = 0.0f;
        for (uint32_t sp = 0; sp < AWZEAL_FLASH_SPLITS; sp++) {
            float ls = d_flash_l[base + sp];
            if (ls > 0.0f) {
                float sc = expf(d_flash_m[base + sp] - m_tot);
                l_tot += ls * sc;
                o_tot += d_flash_o[(base + sp) * D + tid] * sc;
            }
        }
        s_q[tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
    }
    __syncthreads();
    d_fwht_256_safe(s_q, D, tid);
    if (tid < D) {
        float out_v = s_q[tid];
        if (!dense) {
            const float *gate = q_rows + (size_t)b * QW + (size_t)h * QS + D;
            out_v *= d_sigmoid(gate[tid]);
        }
        o_rows[(size_t)b * OW + (size_t)h * D + tid] = out_v;
    }
}

__global__ void k_argmax_vocab_b(const float * __restrict__ logits, uint32_t V, int32_t * __restrict__ out_ids) {
    const uint32_t b = blockIdx.x;
    const float *row = logits + (size_t)b * V;
    float best_v = -3.0e38f;
    int32_t best_i = 0;
    for (uint32_t i = threadIdx.x; i < V; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) { best_v = v; best_i = (int32_t)i; }
    }
    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[threadIdx.x] = best_v;
    s_i[threadIdx.x] = best_i;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (threadIdx.x < s && s_v[threadIdx.x + s] > s_v[threadIdx.x]) {
            s_v[threadIdx.x] = s_v[threadIdx.x + s];
            s_i[threadIdx.x] = s_i[threadIdx.x + s];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0u) out_ids[b] = s_i[0];
}

extern "C" int awzeal_cuda_num_slots(void) {
    return (g_gpu_model && g_gpu_model->ready) ? (int)g_gpu_model->num_slots : 0;
}

extern "C" int awzeal_cuda_slot_reset(uint32_t slot) {
    if (!g_gpu_model || !g_gpu_model->ready || slot > g_gpu_model->num_slots) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (gm->conv_bytes) cudaMemsetAsync(gm->d_conv + (size_t)slot * (gm->conv_bytes / sizeof(float)), 0, gm->conv_bytes, gm->stream);
    if (gm->ssm_bytes)  cudaMemsetAsync(gm->d_ssm  + (size_t)slot * (gm->ssm_bytes  / sizeof(float)), 0, gm->ssm_bytes,  gm->stream);
    if (gm->d_slot_rope_delta) cudaMemsetAsync(gm->d_slot_rope_delta + slot, 0, sizeof(int32_t), gm->stream);
    return 0;
}

extern "C" int awzeal_cuda_slot_set_rope_delta(uint32_t slot, int32_t delta) {
    if (!g_gpu_model || !g_gpu_model->ready || slot >= g_gpu_model->num_slots) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (!gm->d_slot_rope_delta) return -2;
    *gm->h_rope_delta_tmp = delta;
    cudaMemcpyAsync(gm->d_slot_rope_delta + slot, gm->h_rope_delta_tmp, sizeof(int32_t), cudaMemcpyHostToDevice, gm->stream);
    return 0;
}

/* AitherKVCache Multiplexer: D2D fork & slice selected [start, start+len) TurboQuant KV spans
 * from src_slot into compacted [0..total_len) of dst_slot (zero host copy, zero re-prefill!).
 * Returns total compacted token length on success, or < 0 on error. */
extern "C" int awzeal_cuda_slot_fork_slice(
    uint32_t src_slot, uint32_t dst_slot,
    const uint32_t *starts, const uint32_t *lens, uint32_t n_spans, int copy_rec
) {
    if (!g_gpu_model || !g_gpu_model->ready) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (src_slot >= gm->num_slots || dst_slot >= gm->num_slots || src_slot == dst_slot) return -2;
    const bz_model_desc_t *m = &gm->desc;
    const uint32_t HK = (uint32_t)m->n_head_kv, D4 = (uint32_t)(m->head_dim >> 2);
    const size_t tok_q_bytes = (size_t)HK * D4;
    const size_t tok_s_elems = (size_t)HK;
    const size_t kv_q_stride = gm->kv_q_bytes;
    const size_t kv_s_stride = gm->kv_s_bytes / sizeof(__half);

    uint32_t dst_pos = 0;
    for (uint32_t sp = 0; sp < n_spans; sp++) {
        uint32_t st = starts[sp], ln = lens[sp];
        if (ln == 0u) continue;
        if ((int64_t)(st + ln) > m->ctx || (int64_t)(dst_pos + ln) > m->ctx) return -3;
        for (int64_t a = 0; a < m->n_attn; a++) {
            size_t lq_off = (size_t)a * (size_t)m->ctx * tok_q_bytes;
            size_t ls_off = (size_t)a * (size_t)m->ctx * tok_s_elems;
            const uint8_t *skq = gm->d_kc_q + (size_t)src_slot * kv_q_stride + lq_off + (size_t)st * tok_q_bytes;
            uint8_t       *dkq = gm->d_kc_q + (size_t)dst_slot * kv_q_stride + lq_off + (size_t)dst_pos * tok_q_bytes;
            const uint8_t *svq = gm->d_vc_q + (size_t)src_slot * kv_q_stride + lq_off + (size_t)st * tok_q_bytes;
            uint8_t       *dvq = gm->d_vc_q + (size_t)dst_slot * kv_q_stride + lq_off + (size_t)dst_pos * tok_q_bytes;
            const __half  *sks = gm->d_kc_s + (size_t)src_slot * kv_s_stride + ls_off + (size_t)st * tok_s_elems;
            __half        *dks = gm->d_kc_s + (size_t)dst_slot * kv_s_stride + ls_off + (size_t)dst_pos * tok_s_elems;
            const __half  *svs = gm->d_vc_s + (size_t)src_slot * kv_s_stride + ls_off + (size_t)st * tok_s_elems;
            __half        *dvs = gm->d_vc_s + (size_t)dst_slot * kv_s_stride + ls_off + (size_t)dst_pos * tok_s_elems;
            cudaMemcpyAsync(dkq, skq, (size_t)ln * tok_q_bytes, cudaMemcpyDeviceToDevice, gm->stream);
            cudaMemcpyAsync(dvq, svq, (size_t)ln * tok_q_bytes, cudaMemcpyDeviceToDevice, gm->stream);
            cudaMemcpyAsync(dks, sks, (size_t)ln * tok_s_elems * sizeof(__half), cudaMemcpyDeviceToDevice, gm->stream);
            cudaMemcpyAsync(dvs, svs, (size_t)ln * tok_s_elems * sizeof(__half), cudaMemcpyDeviceToDevice, gm->stream);
        }
        dst_pos += ln;
    }

    size_t conv_stride = gm->conv_bytes / sizeof(float);
    size_t ssm_stride  = gm->ssm_bytes  / sizeof(float);
    if (copy_rec) {
        if (gm->conv_bytes) cudaMemcpyAsync(gm->d_conv + (size_t)dst_slot * conv_stride, gm->d_conv + (size_t)src_slot * conv_stride, gm->conv_bytes, cudaMemcpyDeviceToDevice, gm->stream);
        if (gm->ssm_bytes)  cudaMemcpyAsync(gm->d_ssm  + (size_t)dst_slot * ssm_stride,  gm->d_ssm  + (size_t)src_slot * ssm_stride,  gm->ssm_bytes,  cudaMemcpyDeviceToDevice, gm->stream);
    } else {
        if (gm->conv_bytes) cudaMemsetAsync(gm->d_conv + (size_t)dst_slot * conv_stride, 0, gm->conv_bytes, gm->stream);
        if (gm->ssm_bytes)  cudaMemsetAsync(gm->d_ssm  + (size_t)dst_slot * ssm_stride,  0, gm->ssm_bytes,  gm->stream);
    }
    if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
    return (int)dst_pos;
}

/* Fused T-token Causal Conv1D + SiLU chunk (1 launch + 1 state load/store for all T tokens!) */
__global__ void k_conv1d_silu_chunk(
    float * __restrict__ cs, const float * __restrict__ in_rows,
    const float * __restrict__ conv_w, float * __restrict__ w_conv_rows,
    uint32_t CH, uint32_t CK, uint32_t T
) {
    uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= CH) return;
    const float *w = conv_w + (size_t)c * CK;
    float h_buf[8];
    float w_buf[8];
    for (uint32_t k = 0; k < CK; k++) w_buf[k] = w[k];
    for (uint32_t k = 0; k + 1u < CK; k++) h_buf[k] = cs[(size_t)k * CH + c];
    for (uint32_t t = 0; t < T; t++) {
        float x_cur = in_rows[(size_t)t * CH + c];
        float s = x_cur * w_buf[CK - 1u];
        for (uint32_t k = 0; k + 1u < CK; k++) s += h_buf[k] * w_buf[k];
        w_conv_rows[(size_t)t * CH + c] = d_silu(s);
        for (uint32_t k = 0; k + 2u < CK; k++) h_buf[k] = h_buf[k + 1u];
        if (CK >= 2u) h_buf[CK - 2u] = x_cur;
    }
    for (uint32_t k = 0; k + 1u < CK; k++) cs[(size_t)k * CH + c] = h_buf[k];
}

/* Fused T-token Gated DeltaNet SxS recurrence chunk (keeps SxS state register-resident across all T tokens!) */
__global__ void k_deltanet_chunk(
    float * __restrict__ st,
    const float * __restrict__ w_conv_rows,
    const float * __restrict__ al_rows, const float * __restrict__ be_rows,
    const float * __restrict__ dt, const float * __restrict__ ssm_a,
    const float * __restrict__ ssm_norm,
    const float * __restrict__ z_rows,
    float * __restrict__ o_rows,
    uint32_t CH, uint32_t VD, uint32_t HV, uint32_t HKk, uint32_t S, uint32_t KD,
    float eps, int gdn_grouped, uint32_t T
) {
    const uint32_t h = blockIdx.x;
    const uint32_t j = threadIdx.x;
    if (j >= S) return;

    float *row = st + ((size_t)h * S + j) * S;
    float r_st[128];
    for (uint32_t i = 0; i < S; i++) r_st[i] = row[i];

    const float dt_h = dt[h];
    const float sa_h = ssm_a[h];
    const float sn_j = ssm_norm[j];
    const float oscale = rsqrtf((float)S);
    uint32_t dst_h = h;
    if (gdn_grouped) {
        uint32_t rep = HV / HKk;
        uint32_t nk  = h % HKk;
        uint32_t r   = h / HKk;
        dst_h = r + rep * nk;
    }
    const uint32_t lane = j & 31u, wid = j >> 5;
    const uint32_t nw = (S + 31u) >> 5;
    __shared__ float s_q[256], s_k[256];
    __shared__ double s_rms[8];

    for (uint32_t t = 0; t < T; t++) {
        const float *w_conv = w_conv_rows + (size_t)t * CH;
        const float *q = w_conv + (size_t)(h % HKk) * S;
        const float *k = w_conv + KD + (size_t)(h % HKk) * S;
        const float *v = w_conv + 2u * KD + (size_t)h * S;
        s_q[j] = q[j];
        s_k[j] = k[j];
        __syncthreads();

        float beta = d_sigmoid(be_rows[(size_t)t * HV + h]);
        float eg   = expf(d_softplus(al_rows[(size_t)t * HV + h] + dt_h) * sa_h);

        float a = 0.0f;
        for (uint32_t i = 0; i < S; i++) {
            float r = r_st[i] * eg;
            r_st[i] = r;
            a += r * s_k[i];
        }
        float delta = (v[j] - a) * beta;
        float b = 0.0f;
        for (uint32_t i = 0; i < S; i++) {
            float r = r_st[i] + s_k[i] * delta;
            r_st[i] = r;
            b += r * s_q[i];
        }
        float oh_j = b * oscale;

        double sq = (double)oh_j * (double)oh_j;
        for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
        if (lane == 0u) s_rms[wid] = sq;
        __syncthreads();
        if (j == 0u) {
            double tot = 0.0;
            for (uint32_t m = 0; m < nw; m++) tot += s_rms[m];
            s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)S) + eps));
        }
        __syncthreads();
        float sc = (float)s_rms[0];
        float out_v = (oh_j * sc) * sn_j * d_silu(z_rows[(size_t)t * VD + (size_t)h * S + j]);
        o_rows[(size_t)t * VD + (size_t)dst_h * S + j] = out_v;
        __syncthreads();
    }

    for (uint32_t i = 0; i < S; i++) row[i] = r_st[i];
}

/* Fused T-token QK-Norm + IMROPE/RoPE + TurboQuant KV Pack (1 launch for all T tokens!) */
__global__ void k_qk_norm_rope_kv_chunk(
    float * __restrict__ q_rows, float * __restrict__ k_rows, const float * __restrict__ v_rows,
    const float * __restrict__ qn, const float * __restrict__ kn,
    uint8_t * __restrict__ kc_q, __half * __restrict__ kc_s,
    uint8_t * __restrict__ vc_q, __half * __restrict__ vc_s,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t KW,
    uint32_t n_rot, uint32_t base_pos,
    const int32_t * __restrict__ d_pos_thw, int32_t sec0, int32_t sec1, int32_t sec2,
    float eps, float rope_base,
    int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale
) {
    const uint32_t hb = blockIdx.x;
    const uint32_t t  = blockIdx.y;
    const uint32_t i  = threadIdx.x;
    if (i >= D) return;

    const int is_k = (hb >= H);
    const uint32_t h = is_k ? (hb - H) : hb;
    const uint32_t pos = base_pos + t;
    float *vec = is_k
        ? (k_rows + (size_t)t * KW + (size_t)h * D)
        : (q_rows + (size_t)t * QW + (size_t)h * QS);
    const float *nw = is_k ? kn : qn;

    __shared__ float s_v[256];
    float val = vec[i];
    double sq = (double)val * (double)val;
    __shared__ double s_rms[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, off);
    if (lane == 0u) s_rms[wid] = sq;
    __syncthreads();
    if (i == 0u) {
        double tot = 0.0;
        uint32_t nw_cnt = (D + 31u) >> 5;
        for (uint32_t m = 0; m < nw_cnt; m++) tot += s_rms[m];
        s_rms[0] = (double)(1.0f / sqrtf((float)(tot / (double)D) + eps));
    }
    __syncthreads();
    s_v[i] = (val * (float)s_rms[0]) * nw[i];
    __syncthreads();

    uint32_t half_r = n_rot >> 1;
    if (i < half_r) {
        int32_t rpos = (int32_t)pos;
        if (d_pos_thw) {
            int32_t p_t = d_pos_thw[(size_t)t * 3u + 0u];
            int32_t p_h = d_pos_thw[(size_t)t * 3u + 1u];
            int32_t p_w = d_pos_thw[(size_t)t * 3u + 2u];
            int32_t sect_dims = sec0 + sec1 + sec2;
            int32_t sector = (sect_dims > 0) ? (int32_t)(i % (uint32_t)sect_dims) : (int32_t)i;
            if ((sector % 3) == 1 && sector < 3 * sec1)      rpos = p_h;
            else if ((sector % 3) == 2 && sector < 3 * sec2) rpos = p_w;
            else                                             rpos = p_t;
        }
        double theta = (double)rpos * pow((double)rope_base, -2.0 * (double)i / (double)n_rot);
        float th = (float)theta, ms = 1.0f;
        if (yarn) {
            float ti = y_fs * th;
            float orig = th;
            th = ti;
            ms = y_attn;
            if (y_ext != 0.0f) {
                float den = y_corr1 - y_corr0;
                float y = ((float)i - y_corr0) / (den > 0.001f ? den : 0.001f);
                float ramp = (1.0f - fminf(fmaxf(y, 0.0f), 1.0f)) * y_ext;
                th = ti * (1.0f - ramp) + orig * ramp;
                ms = y_mscale;
            }
        }
        float sn = sinf(th) * ms, cs = cosf(th) * ms;
        float x0 = s_v[i], x1 = s_v[i + half_r];
        s_v[i] = x0 * cs - x1 * sn;
        s_v[i + half_r] = x0 * sn + x1 * cs;
    }
    __syncthreads();
    vec[i] = s_v[i];
    if (is_k) {
        uint32_t D4 = D >> 2;
        size_t head_idx = (size_t)pos * HK + h;
        d_turboquant_pack(s_v, kc_q + head_idx * D4, kc_s + head_idx, D, i);
        __syncthreads();
        s_v[i] = v_rows[(size_t)t * KW + (size_t)h * D + i];
        __syncthreads();
        d_turboquant_pack(s_v, vc_q + head_idx * D4, vc_s + head_idx, D, i);
    }
}

/* Parallel T-token Causal GQA Attention over TurboQuant KV (8 warps/block, zero inner __syncthreads()!) */
__global__ void k_gqa_attn_chunk_fast(
    const float * __restrict__ q_rows,
    const uint8_t * __restrict__ kc_q, const __half * __restrict__ kc_s,
    const uint8_t * __restrict__ vc_q, const __half * __restrict__ vc_s,
    float * __restrict__ o_rows,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t OW,
    uint32_t base_pos, int dense
) {
    const uint32_t h    = blockIdx.x;
    const uint32_t t    = blockIdx.y;
    const uint32_t tid  = threadIdx.x; /* 0..255 */
    const uint32_t wid  = tid >> 5;    /* 0..7 */
    const uint32_t lane = tid & 31u;   /* 0..31 */

    const uint32_t n_pos = base_pos + t + 1u;
    const uint32_t kh = h / (H / HK);
    const float *q    = q_rows + (size_t)t * QW + (size_t)h * QS;
    const float *gate = q + D;
    const float kq_scale = rsqrtf((float)D);
    const uint32_t D4 = D >> 2;

    __shared__ float s_q[256];
    if (tid < D) s_q[tid] = q[tid];
    __syncthreads();
    d_fwht_256_safe(s_q, D, tid);

    const uint32_t epl = D >> 5;
    const uint32_t bpl = epl >> 2;
    float q_r[8];
    float acc_o[8];
    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        q_r[k] = (k < epl) ? s_q[lane * epl + k] : 0.0f;
        acc_o[k] = 0.0f;
    }

    float m_max = -3.0e38f;
    float l_sum = 0.0f;

    for (uint32_t p = wid; p < n_pos; p += 8u) {
        size_t head_idx = (size_t)p * HK + kh;
        float ks = __half2float(kc_s[head_idx]);
        float vs = __half2float(vc_s[head_idx]);
        const uint8_t *kp = kc_q + head_idx * D4 + lane * bpl;
        const uint8_t *vp = vc_q + head_idx * D4 + lane * bpl;
        float dot = 0.0f;
        if (bpl == 2u) {
            uint8_t kb0 = kp[0], kb1 = kp[1];
            dot += (float)((int)(kb0 & 3u) - 1) * q_r[0];
            dot += (float)((int)((kb0 >> 2) & 3u) - 1) * q_r[1];
            dot += (float)((int)((kb0 >> 4) & 3u) - 1) * q_r[2];
            dot += (float)((int)((kb0 >> 6) & 3u) - 1) * q_r[3];
            dot += (float)((int)(kb1 & 3u) - 1) * q_r[4];
            dot += (float)((int)((kb1 >> 2) & 3u) - 1) * q_r[5];
            dot += (float)((int)((kb1 >> 4) & 3u) - 1) * q_r[6];
            dot += (float)((int)((kb1 >> 6) & 3u) - 1) * q_r[7];
        } else {
            uint8_t kb0 = kp[0];
            dot += (float)((int)(kb0 & 3u) - 1) * q_r[0];
            dot += (float)((int)((kb0 >> 2) & 3u) - 1) * q_r[1];
            dot += (float)((int)((kb0 >> 4) & 3u) - 1) * q_r[2];
            dot += (float)((int)((kb0 >> 6) & 3u) - 1) * q_r[3];
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor_sync(0xFFFFFFFFu, dot, off);
        float s = dot * (ks * kq_scale);
        float m_new = fmaxf(m_max, s);
        float exp_old = (l_sum > 0.0f) ? expf(m_max - m_new) : 0.0f;
        float exp_cur = expf(s - m_new);
        float w_v = exp_cur * vs;
        l_sum = l_sum * exp_old + exp_cur;
        if (bpl == 2u) {
            uint8_t vb0 = vp[0], vb1 = vp[1];
            acc_o[0] = acc_o[0] * exp_old + w_v * (float)((int)(vb0 & 3u) - 1);
            acc_o[1] = acc_o[1] * exp_old + w_v * (float)((int)((vb0 >> 2) & 3u) - 1);
            acc_o[2] = acc_o[2] * exp_old + w_v * (float)((int)((vb0 >> 4) & 3u) - 1);
            acc_o[3] = acc_o[3] * exp_old + w_v * (float)((int)((vb0 >> 6) & 3u) - 1);
            acc_o[4] = acc_o[4] * exp_old + w_v * (float)((int)(vb1 & 3u) - 1);
            acc_o[5] = acc_o[5] * exp_old + w_v * (float)((int)((vb1 >> 2) & 3u) - 1);
            acc_o[6] = acc_o[6] * exp_old + w_v * (float)((int)((vb1 >> 4) & 3u) - 1);
            acc_o[7] = acc_o[7] * exp_old + w_v * (float)((int)((vb1 >> 6) & 3u) - 1);
        } else {
            uint8_t vb0 = vp[0];
            acc_o[0] = acc_o[0] * exp_old + w_v * (float)((int)(vb0 & 3u) - 1);
            acc_o[1] = acc_o[1] * exp_old + w_v * (float)((int)((vb0 >> 2) & 3u) - 1);
            acc_o[2] = acc_o[2] * exp_old + w_v * (float)((int)((vb0 >> 4) & 3u) - 1);
            acc_o[3] = acc_o[3] * exp_old + w_v * (float)((int)((vb0 >> 6) & 3u) - 1);
        }
        m_max = m_new;
    }

    __shared__ float s_wm[8];
    __shared__ float s_wl[8];
    __shared__ float s_wo[8 * 256];
    if (lane == 0u) {
        s_wm[wid] = m_max;
        s_wl[wid] = l_sum;
    }
    #pragma unroll
    for (uint32_t k = 0; k < 8u; k++) {
        if (k < epl) s_wo[wid * 256u + lane * epl + k] = acc_o[k];
    }
    __syncthreads();

    if (tid < D) {
        float m_blk = -3.0e38f;
        for (uint32_t w = 0; w < 8u; w++) {
            if (s_wl[w] > 0.0f && s_wm[w] > m_blk) m_blk = s_wm[w];
        }
        float l_blk = 0.0f, o_blk = 0.0f;
        for (uint32_t w = 0; w < 8u; w++) {
            if (s_wl[w] > 0.0f) {
                float sc = expf(s_wm[w] - m_blk);
                l_blk += s_wl[w] * sc;
                o_blk += s_wo[w * 256u + tid] * sc;
            }
        }
        s_q[tid] = (l_blk > 0.0f) ? (o_blk / l_blk) : 0.0f;
    }
    __syncthreads();
    d_fwht_256_safe(s_q, D, tid);
    if (tid < D) {
        float out_v = s_q[tid];
        if (!dense) out_v *= d_sigmoid(gate[tid]);
        o_rows[(size_t)t * OW + (size_t)h * D + tid] = out_v;
    }
}

/* Legacy fallback for non-{128,256} head_dim */
__global__ void k_gqa_attn_chunk(
    const float * __restrict__ q_rows,
    const uint8_t * __restrict__ kc_q, const __half * __restrict__ kc_s,
    const uint8_t * __restrict__ vc_q, const __half * __restrict__ vc_s,
    float * __restrict__ o_rows,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t OW,
    uint32_t base_pos, int dense
) {
    const uint32_t h = blockIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t i = threadIdx.x;
    if (i >= D) return;

    const uint32_t n_pos = base_pos + t + 1u;
    const uint32_t kh = h / (H / HK);
    const float *q    = q_rows + (size_t)t * QW + (size_t)h * QS;
    const float *gate = q + D;
    const float kq_scale = rsqrtf((float)D);
    const uint32_t D4 = D >> 2;
    const uint32_t byte_i = i >> 2;
    const uint32_t shift_i = (i & 3u) * 2u;

    __shared__ float s_q[256];
    s_q[i] = q[i];
    __syncthreads();
    d_fwht_inplace(s_q, D, i);
    const float q_i = s_q[i];

    float m_max = -3.0e38f, l_sum = 0.0f, acc_o = 0.0f;
    __shared__ float s_dot[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    uint32_t nw = (D + 31u) >> 5;

    for (uint32_t p = 0; p < n_pos; p++) {
        size_t head_idx = (size_t)p * HK + kh;
        float ks = __half2float(kc_s[head_idx]);
        float vs = __half2float(vc_s[head_idx]);
        int kt = (int)((kc_q[head_idx * D4 + byte_i] >> shift_i) & 3u) - 1;
        int vt = (int)((vc_q[head_idx * D4 + byte_i] >> shift_i) & 3u) - 1;
        float prod = ((float)kt * ks) * q_i;
        for (int off = 16; off > 0; off >>= 1) prod += __shfl_xor_sync(0xFFFFFFFFu, prod, off);
        if (lane == 0u) s_dot[wid] = prod;
        __syncthreads();
        if (i == 0u) {
            float tot = 0.0f;
            for (uint32_t k = 0; k < nw; k++) tot += s_dot[k];
            s_dot[0] = tot * kq_scale;
        }
        __syncthreads();
        float s = s_dot[0];
        float m_new = fmaxf(m_max, s);
        float exp_old = expf(m_max - m_new);
        float exp_cur = expf(s - m_new);
        l_sum = l_sum * exp_old + exp_cur;
        acc_o = acc_o * exp_old + exp_cur * ((float)vt * vs);
        m_max = m_new;
    }
    s_q[i] = acc_o / l_sum;
    __syncthreads();
    d_fwht_inplace(s_q, D, i);
    float out_v = s_q[i];
    if (!dense) out_v *= d_sigmoid(gate[i]);
    o_rows[(size_t)t * OW + (size_t)h * D + i] = out_v;
}

extern "C" int awzeal_cuda_slot_prefill_ex(
    uint32_t slot, const float *x_in, const int32_t *pos_thw, uint32_t T, uint32_t pos,
    int32_t rope_delta, int want_argmax, int32_t *out_argmax
) {
    if (!g_gpu_model || !g_gpu_model->ready || slot > g_gpu_model->num_slots || T == 0u || T > AWZEAL_PREFILL_TMAX) return -1;
    GpuModelCtx *gm = g_gpu_model;
    const bz_model_desc_t *m = &gm->desc;
    const uint32_t E = (uint32_t)m->n_embd, F = (uint32_t)m->n_ff;
    const uint32_t H = (uint32_t)m->n_head, HK = (uint32_t)m->n_head_kv, D = (uint32_t)m->head_dim;
    const uint32_t QS = m->dense ? D : (2u * D), QW = H * QS, OW = H * D, KW = HK * D;
    const uint32_t CH = (uint32_t)m->conv_ch, VD = (uint32_t)m->v_dim, KD = (uint32_t)m->key_dim;
    const uint32_t CK = (uint32_t)m->conv_k, S = (uint32_t)m->d_state, HV = (uint32_t)m->dt_rank, HKk = (uint32_t)m->n_group;

    size_t conv_stride = gm->conv_bytes / sizeof(float);
    size_t ssm_stride  = gm->ssm_bytes  / sizeof(float);
    size_t kv_q_stride = gm->kv_q_bytes;
    size_t kv_s_stride = gm->kv_s_bytes / sizeof(__half);

    size_t x_b = (size_t)T * E * sizeof(float);
    memcpy(gm->h_x_in, x_in, x_b);
    *gm->h_pos = pos;
    cudaMemcpyAsync(gm->d_x, gm->h_x_in, x_b, cudaMemcpyHostToDevice, gm->stream);
    cudaMemcpyAsync(gm->d_pos, gm->h_pos, sizeof(uint32_t), cudaMemcpyHostToDevice, gm->stream);

    const int32_t *d_thw_arg = NULL;
    if (pos_thw) {
        size_t thw_b = (size_t)T * 3u * sizeof(int32_t);
        memcpy(gm->h_prefill_thw, pos_thw, thw_b);
        cudaMemcpyAsync(gm->d_prefill_thw, gm->h_prefill_thw, thw_b, cudaMemcpyHostToDevice, gm->stream);
        d_thw_arg = gm->d_prefill_thw;
    }
    if (gm->d_slot_rope_delta) {
        *gm->h_rope_delta_tmp = rope_delta;
        cudaMemcpyAsync(gm->d_slot_rope_delta + slot, gm->h_rope_delta_tmp, sizeof(int32_t), cudaMemcpyHostToDevice, gm->stream);
    }
    int32_t sec0 = m->rope_sections[0], sec1 = m->rope_sections[1], sec2 = m->rope_sections[2];
    if (sec0 == 0 && sec1 == 0 && sec2 == 0) { sec0 = 11; sec1 = 11; sec2 = 10; }

    for (int64_t il = 0; il < m->n_layer; il++) {
        const GpuLayer *L = &gm->L[il];
        k_rmsnorm<<<T, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, L->attn_norm, E, m->eps);
        if (L->rec) {
            gpu_prep_q8(gm, gm->d_xn, E, T, L->wqkv_f);
            gpu_matmul(gm, L->wqkv, L->wqkv_t, CH, E, T, gm->d_big);
            if (L->wgate_f != L->wqkv_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wgate_f);
            gpu_matmul(gm, L->wgate, L->wgate_t, VD, E, T, gm->d_z);
            dim3 g_ab(HV, T, 1u);
            k_mm_f32<<<g_ab, 32, 0, gm->stream>>>(L->alpha, gm->d_xn, gm->d_al, E, HV);
            k_mm_f32<<<g_ab, 32, 0, gm->stream>>>(L->beta,  gm->d_xn, gm->d_be, E, HV);
            float *cs = gm->d_conv + (size_t)slot * conv_stride + (size_t)L->slot * (CK - 1u) * CH;
            float *st = gm->d_ssm  + (size_t)slot * ssm_stride  + (size_t)L->slot * HV * S * S;
            k_conv1d_silu_chunk<<<(CH + 255u) / 256u, 256, 0, gm->stream>>>(cs, gm->d_big, L->conv, gm->d_wconv, CH, CK, T);
            k_l2norm_heads_b<<<dim3(2u * HKk, T, 1u), 128, 0, gm->stream>>>(gm->d_wconv, CH, S, m->eps);
            k_deltanet_chunk<<<HV, S, 0, gm->stream>>>(
                st, gm->d_wconv, gm->d_al, gm->d_be, L->dt, L->ssm_a, L->ssm_norm,
                gm->d_z, gm->d_o, CH, VD, HV, HKk, S, KD, m->eps, m->gdn_grouped, T
            );
            gpu_prep_q8(gm, gm->d_o, VD, T, L->wout_f);
            gpu_matmul(gm, L->wout, L->wout_t, E, VD, T, gm->d_att);
        } else {
            gpu_prep_q8(gm, gm->d_xn, E, T, L->wq_f);
            gpu_matmul(gm, L->wq, L->wq_t, QW, E, T, gm->d_big);
            if (L->wk_f != L->wq_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wk_f);
            gpu_matmul(gm, L->wk, L->wk_t, KW, E, T, gm->d_k);
            if (L->wv_f != L->wk_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wv_f);
            gpu_matmul(gm, L->wv, L->wv_t, KW, E, T, gm->d_v);
            size_t lq_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * (D >> 2));
            size_t ls_off = (size_t)L->slot * (size_t)m->ctx * (size_t)HK;
            uint8_t *kc_q = gm->d_kc_q + (size_t)slot * kv_q_stride + lq_off;
            __half  *kc_s = gm->d_kc_s + (size_t)slot * kv_s_stride + ls_off;
            uint8_t *vc_q = gm->d_vc_q + (size_t)slot * kv_q_stride + lq_off;
            __half  *vc_s = gm->d_vc_s + (size_t)slot * kv_s_stride + ls_off;
            k_qk_norm_rope_kv_chunk<<<dim3(H + HK, T, 1u), D, 0, gm->stream>>>(
                gm->d_big, gm->d_k, gm->d_v, L->q_norm, L->k_norm,
                kc_q, kc_s, vc_q, vc_s,
                H, HK, D, QS, QW, KW, (uint32_t)m->n_rot, pos,
                d_thw_arg, sec0, sec1, sec2,
                m->eps, m->rope_base,
                m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale
            );
            if (D == 128u || D == 256u) {
                k_gqa_attn_chunk_fast<<<dim3(H, T, 1u), 256, 0, gm->stream>>>(
                    gm->d_big, kc_q, kc_s, vc_q, vc_s, gm->d_o,
                    H, HK, D, QS, QW, OW, pos, m->dense
                );
            } else {
                k_gqa_attn_chunk<<<dim3(H, T, 1u), D, 0, gm->stream>>>(
                    gm->d_big, kc_q, kc_s, vc_q, vc_s, gm->d_o,
                    H, HK, D, QS, QW, OW, pos, m->dense
                );
            }
            gpu_prep_q8(gm, gm->d_o, OW, T, L->wo_f);
            gpu_matmul(gm, L->wo, L->wo_t, E, OW, T, gm->d_att);
        }
        k_add_vec<<<(T * E + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_x, gm->d_att, T * E);
        k_rmsnorm<<<T, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, L->post_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, T, L->fgate_f);
        gpu_matmul(gm, L->fgate, L->fgate_t, F, E, T, gm->d_g);
        if (L->fup_f != L->fgate_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->fup_f);
        gpu_matmul(gm, L->fup, L->fup_t, F, E, T, gm->d_u);
        k_swiglu<<<(T * F + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_g, gm->d_u, T * F);
        gpu_prep_q8(gm, gm->d_g, F, T, L->fdown_f);
        gpu_matmul(gm, L->fdown, L->fdown_t, E, F, T, gm->d_att);
        k_add_vec<<<(T * E + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_x, gm->d_att, T * E);
    }

    if (want_argmax && out_argmax) {
        k_rmsnorm<<<1, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x + (size_t)(T - 1u) * E, gm->d_out_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, 1u, m->output.folded);
        gpu_matmul(gm, gm->d_output, m->output.type, (uint32_t)m->n_vocab, E, 1u, gm->d_logits);
        k_argmax_vocab<<<1, 256, 0, gm->stream>>>(gm->d_logits, (uint32_t)m->n_vocab, gm->d_argmax);
        cudaMemcpyAsync(gm->h_argmax, gm->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
        *out_argmax = *gm->h_argmax;
    } else {
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
    }
    return 0;
}

extern "C" int awzeal_cuda_slot_prefill(
    uint32_t slot, const float *x_in, uint32_t T, uint32_t pos, int want_argmax, int32_t *out_argmax
) {
    return awzeal_cuda_slot_prefill_ex(slot, x_in, NULL, T, pos, 0, want_argmax, out_argmax);
}

/* Bucketed Full-Batch Continuous Decode (B in {1, 2, 4, 8} -> 1 cudaGraphLaunch for ALL B users!) */
extern "C" int awzeal_cuda_batch_step(
    const float *x_in, const uint32_t *slot_ids, const uint32_t *positions,
    uint32_t B, int32_t *out_argmax
) {
    if (!g_gpu_model || !g_gpu_model->ready || B == 0u || B > 8u || !x_in || !slot_ids || !positions || !out_argmax) return -1;
    GpuModelCtx *gm = g_gpu_model;
    const bz_model_desc_t *m = &gm->desc;
    const uint32_t E = (uint32_t)m->n_embd;

    int bucket = (B <= 1u) ? 0 : ((B <= 2u) ? 1 : ((B <= 4u) ? 2 : 3));
    uint32_t Bp = 1u << bucket;
    uint32_t dummy_slot = gm->num_slots; /* extra scratch slot so padded lanes never mutate real slots */

    memcpy(gm->h_x_in, x_in, (size_t)B * E * sizeof(float));
    for (uint32_t b = 0; b < B; b++) {
        gm->h_batch_slots[b] = slot_ids[b];
        gm->h_batch_pos[b]   = positions[b];
    }
    for (uint32_t b = B; b < Bp; b++) {
        memset(gm->h_x_in + (size_t)b * E, 0, (size_t)E * sizeof(float));
        gm->h_batch_slots[b] = dummy_slot;
        gm->h_batch_pos[b]   = 0u;
    }

    if (gm->batch_graphs[bucket]) {
        if (cudaGraphLaunch(gm->batch_graphs[bucket], gm->stream) != cudaSuccess) return -2;
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -3;
        memcpy(out_argmax, gm->h_batch_argmax, (size_t)B * sizeof(int32_t));
        gm->decode_graph_hits++;
        gm->fwd_calls++;
        return 0;
    }

    const uint32_t F = (uint32_t)m->n_ff, H = (uint32_t)m->n_head, HK = (uint32_t)m->n_head_kv;
    const uint32_t D = (uint32_t)m->head_dim, QS = m->dense ? D : (2u * D), QW = H * QS, OW = H * D, KW = HK * D;
    const uint32_t CH = (uint32_t)m->conv_ch, VD = (uint32_t)m->v_dim, KD = (uint32_t)m->key_dim;
    const uint32_t CK = (uint32_t)m->conv_k, S = (uint32_t)m->d_state, HV = (uint32_t)m->dt_rank, HKk = (uint32_t)m->n_group;
    size_t conv_stride = gm->conv_bytes / sizeof(float);
    size_t ssm_stride  = gm->ssm_bytes  / sizeof(float);
    size_t kv_q_stride = gm->kv_q_bytes;
    size_t kv_s_stride = gm->kv_s_bytes / sizeof(__half);

    int capturing = (cudaStreamBeginCapture(gm->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    cudaMemcpyAsync(gm->d_x, gm->h_x_in, (size_t)Bp * E * sizeof(float), cudaMemcpyHostToDevice, gm->stream);
    cudaMemcpyAsync(gm->d_batch_slots, gm->h_batch_slots, (size_t)Bp * sizeof(uint32_t), cudaMemcpyHostToDevice, gm->stream);
    cudaMemcpyAsync(gm->d_batch_pos,   gm->h_batch_pos,   (size_t)Bp * sizeof(uint32_t), cudaMemcpyHostToDevice, gm->stream);

    for (int64_t il = 0; il < m->n_layer; il++) {
        const GpuLayer *L = &gm->L[il];
        k_rmsnorm<<<Bp, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, L->attn_norm, E, m->eps);
        if (L->rec) {
            gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wqkv_f);
            gpu_matmul(gm, L->wqkv, L->wqkv_t, CH, E, Bp, gm->d_big);
            if (L->wgate_f != L->wqkv_f) gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wgate_f);
            gpu_matmul(gm, L->wgate, L->wgate_t, VD, E, Bp, gm->d_z);
            dim3 g_ab(HV, Bp, 1u);
            k_mm_f32<<<g_ab, 32, 0, gm->stream>>>(L->alpha, gm->d_xn, gm->d_al, E, HV);
            k_mm_f32<<<g_ab, 32, 0, gm->stream>>>(L->beta,  gm->d_xn, gm->d_be, E, HV);
            size_t lc_off = (size_t)L->slot * (CK - 1u) * CH;
            size_t ls_off = (size_t)L->slot * HV * S * S;
            k_conv1d_silu_b<<<dim3((CH + 255u) / 256u, Bp, 1u), 256, 0, gm->stream>>>(
                gm->d_conv, conv_stride, lc_off, gm->d_batch_slots, gm->d_big, L->conv, gm->d_wconv, CH, CK
            );
            k_l2norm_heads_b<<<dim3(2u * HKk, Bp, 1u), 128, 0, gm->stream>>>(gm->d_wconv, CH, S, m->eps);
            k_deltanet_step_b<<<dim3(HV, Bp, 1u), S, 0, gm->stream>>>(
                gm->d_ssm, ssm_stride, ls_off, gm->d_batch_slots,
                gm->d_wconv, gm->d_al, gm->d_be, L->dt, L->ssm_a, L->ssm_norm,
                gm->d_z, gm->d_o, CH, VD, HV, HKk, S, KD, m->eps, m->gdn_grouped
            );
            gpu_prep_q8(gm, gm->d_o, VD, Bp, L->wout_f);
            gpu_matmul(gm, L->wout, L->wout_t, E, VD, Bp, gm->d_att);
        } else {
            gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wq_f);
            gpu_matmul(gm, L->wq, L->wq_t, QW, E, Bp, gm->d_big);
            if (L->wk_f != L->wq_f) gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wk_f);
            gpu_matmul(gm, L->wk, L->wk_t, KW, E, Bp, gm->d_k);
            if (L->wv_f != L->wk_f) gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wv_f);
            gpu_matmul(gm, L->wv, L->wv_t, KW, E, Bp, gm->d_v);
            size_t lq_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * (D >> 2));
            size_t ls_off = (size_t)L->slot * (size_t)m->ctx * (size_t)HK;
            k_qk_norm_rope_kv_b<<<dim3(H + HK, Bp, 1u), D, 0, gm->stream>>>(
                gm->d_big, gm->d_k, gm->d_v, L->q_norm, L->k_norm,
                gm->d_kc_q, gm->d_kc_s, gm->d_vc_q, gm->d_vc_s,
                kv_q_stride, kv_s_stride, lq_off, ls_off, gm->d_batch_slots, gm->d_batch_pos,
                gm->d_slot_rope_delta,
                H, HK, D, QS, QW, KW, (uint32_t)m->n_rot, m->eps, m->rope_base,
                m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale
            );
            if (D == 128u || D == 256u) {
                k_gqa_attn_split_b<<<dim3(H, Bp, AWZEAL_FLASH_SPLITS), 256, 0, gm->stream>>>(
                    gm->d_big, gm->d_kc_q, gm->d_kc_s, gm->d_vc_q, gm->d_vc_s,
                    kv_q_stride, kv_s_stride, lq_off, ls_off, gm->d_batch_slots, gm->d_batch_pos,
                    gm->d_flash_o, gm->d_flash_m, gm->d_flash_l,
                    H, HK, D, QS, QW
                );
                k_gqa_attn_merge_b<<<dim3(H, Bp, 1u), 256, 0, gm->stream>>>(
                    gm->d_big, gm->d_flash_o, gm->d_flash_m, gm->d_flash_l,
                    gm->d_o, H, D, QS, QW, OW, m->dense
                );
            } else {
                k_gqa_attn_b<<<dim3(H, Bp, 1u), D, 0, gm->stream>>>(
                    gm->d_big, gm->d_kc_q, gm->d_kc_s, gm->d_vc_q, gm->d_vc_s,
                    kv_q_stride, kv_s_stride, lq_off, ls_off, gm->d_batch_slots, gm->d_batch_pos,
                    gm->d_o, H, HK, D, QS, QW, OW, m->dense
                );
            }
            gpu_prep_q8(gm, gm->d_o, OW, Bp, L->wo_f);
            gpu_matmul(gm, L->wo, L->wo_t, E, OW, Bp, gm->d_att);
        }
        k_add_vec<<<(Bp * E + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_x, gm->d_att, Bp * E);
        k_rmsnorm<<<Bp, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, L->post_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, Bp, L->fgate_f);
        gpu_matmul(gm, L->fgate, L->fgate_t, F, E, Bp, gm->d_g);
        if (L->fup_f != L->fgate_f) gpu_prep_q8(gm, gm->d_xn, E, Bp, L->fup_f);
        gpu_matmul(gm, L->fup, L->fup_t, F, E, Bp, gm->d_u);
        k_swiglu<<<(Bp * F + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_g, gm->d_u, Bp * F);
        gpu_prep_q8(gm, gm->d_g, F, Bp, L->fdown_f);
        gpu_matmul(gm, L->fdown, L->fdown_t, E, F, Bp, gm->d_att);
        k_add_vec<<<(Bp * E + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_x, gm->d_att, Bp * E);
    }

    /* ONE batched lm_head + ONE batched argmax across all Bp users! */
    k_rmsnorm<<<Bp, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_out_norm, E, m->eps);
    gpu_prep_q8(gm, gm->d_xn, E, Bp, m->output.folded);
    gpu_matmul(gm, gm->d_output, m->output.type, (uint32_t)m->n_vocab, E, Bp, gm->d_logits);
    k_argmax_vocab_b<<<Bp, 256, 0, gm->stream>>>(gm->d_logits, (uint32_t)m->n_vocab, gm->d_batch_argmax);
    cudaMemcpyAsync(gm->h_batch_argmax, gm->d_batch_argmax, (size_t)Bp * sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);

    if (capturing) {
        cudaGraph_t graph = NULL;
        if (cudaStreamEndCapture(gm->stream, &graph) == cudaSuccess && graph) {
            if (cudaGraphInstantiate(&gm->batch_graphs[bucket], graph, NULL, NULL, 0) == cudaSuccess) {
                fprintf(stderr, "[awzeal-cuda] v1.1 ZEAL-BATCH CUDA GRAPH CAPTURED (B=%u, 1 launch for %u concurrent users!)\n", Bp, Bp);
                if (cudaGraphLaunch(gm->batch_graphs[bucket], gm->stream) != cudaSuccess) {
                    cudaGraphDestroy(graph);
                    return -5;
                }
            }
            cudaGraphDestroy(graph);
        }
    }
    if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
    memcpy(out_argmax, gm->h_batch_argmax, (size_t)B * sizeof(int32_t));
    gm->fwd_calls++;
    return 0;
}

/* Training-Free Hidden-State Edit Layer hooks (wtable-lm style):
 *   1. awzeal_cuda_read_hidden(row_idx, out_f32): reads raw final hidden state h_t [E]
 *      directly from gm->d_x after prefill (row_idx = last_chunk_T - 1) or batch_step (row_idx = b).
 *   2. awzeal_cuda_capture_hidden(x_in, T, out_f32): runs 1 forward pass on the dedicated
 *      scratch slot (gm->num_slots) without disturbing active user slots and returns h_{T-1}. */
extern "C" int awzeal_cuda_read_hidden(uint32_t row_idx, float *out_f32) {
    if (!g_gpu_model || !g_gpu_model->ready || !out_f32 || row_idx >= AWZEAL_PREFILL_TMAX) return -1;
    GpuModelCtx *gm = g_gpu_model;
    const size_t E = (size_t)gm->desc.n_embd;
    if (cudaMemcpyAsync(out_f32, gm->d_x + (size_t)row_idx * E, E * sizeof(float), cudaMemcpyDeviceToHost, gm->stream) != cudaSuccess) {
        return -2;
    }
    return (cudaStreamSynchronize(gm->stream) == cudaSuccess) ? 0 : -3;
}

extern "C" int awzeal_cuda_capture_hidden(const float *x_in, uint32_t T, float *out_f32) {
    if (!g_gpu_model || !g_gpu_model->ready || !x_in || !out_f32 || T == 0u) return -1;
    GpuModelCtx *gm = g_gpu_model;
    const uint32_t scratch_slot = gm->num_slots;
    const size_t E = (size_t)gm->desc.n_embd;
    if (awzeal_cuda_slot_reset(scratch_slot) != 0) return -2;
    uint32_t pos = 0;
    uint32_t last_cn = 0;
    while (pos < T) {
        uint32_t cn = (T - pos > AWZEAL_PREFILL_TMAX) ? AWZEAL_PREFILL_TMAX : (T - pos);
        int rc = awzeal_cuda_slot_prefill_ex(scratch_slot, x_in + (size_t)pos * E, NULL, cn, pos, 0, 0, NULL);
        if (rc != 0) return -3;
        pos += cn;
        last_cn = cn;
    }
    return awzeal_cuda_read_hidden(last_cn - 1u, out_f32);
}

/* ---------------------------------------------------------------------------
 * GPU-Side Penalties + Exact min_p / top_k / top_p / temperature Sampler
 * Operates directly on gm->d_logits[row_idx * V ..] (zero 1MB logits D2H copy!)
 * --------------------------------------------------------------------------- */

__global__ void k_apply_penalties(
    float * __restrict__ row, uint32_t V,
    const int32_t * __restrict__ recent_ids, uint32_t n_recent,
    float repeat_penalty, float presence_penalty
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_recent) return;
    int32_t tid = recent_ids[idx];
    if (tid < 0 || (uint32_t)tid >= V) return;
    float v = row[tid];
    if (repeat_penalty != 1.0f && repeat_penalty > 0.0f) {
        v = (v > 0.0f) ? (v / repeat_penalty) : (v * repeat_penalty);
    }
    if (presence_penalty != 0.0f) {
        v -= presence_penalty;
    }
    row[tid] = v;
}

__global__ void k_vocab_max_stage1(const float * __restrict__ row, uint32_t V, float * __restrict__ blk_max) {
    uint32_t tid = threadIdx.x;
    uint32_t stride = gridDim.x * blockDim.x;
    float best = -3.0e38f;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < V; i += stride) {
        float v = row[i];
        if (v > best) best = v;
    }
    __shared__ float s_m[256];
    s_m[tid] = best;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_m[tid + s] > s_m[tid]) s_m[tid] = s_m[tid + s];
        __syncthreads();
    }
    if (tid == 0u) blk_max[blockIdx.x] = s_m[0];
}

__global__ void k_vocab_max_stage2(float * __restrict__ blk_max, uint32_t n_blk) {
    uint32_t tid = threadIdx.x;
    float best = (tid < n_blk) ? blk_max[tid] : -3.0e38f;
    __shared__ float s_m[256];
    s_m[tid] = best;
    __syncthreads();
    for (uint32_t s = 128u; s > 0u; s >>= 1) {
        if (tid < s && s_m[tid + s] > s_m[tid]) s_m[tid] = s_m[tid + s];
        __syncthreads();
    }
    if (tid == 0u) blk_max[0] = s_m[0];
}

__global__ void k_collect_cands(
    const float * __restrict__ row, uint32_t V,
    const float * __restrict__ d_max_ptr, float delta_cut,
    int32_t * __restrict__ out_ids, float * __restrict__ out_vals,
    uint32_t * __restrict__ out_cnt, uint32_t max_cands
) {
    float cutoff = d_max_ptr[0] + delta_cut;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
        float v = row[i];
        if (v >= cutoff) {
            uint32_t pos = atomicAdd(out_cnt, 1u);
            if (pos < max_cands) {
                out_ids[pos] = (int32_t)i;
                out_vals[pos] = v;
            }
        }
    }
}

typedef struct {
    int32_t id;
    float   val;
} awzeal_cand_t;

static int _cmp_cand_desc(const void *a, const void *b) {
    float va = ((const awzeal_cand_t *)a)->val;
    float vb = ((const awzeal_cand_t *)b)->val;
    if (vb > va) return 1;
    if (vb < va) return -1;
    return 0;
}

static uint64_t _splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

extern "C" int awzeal_cuda_sample_logits(
    uint32_t row_idx,
    float temperature,
    int32_t top_k,
    float top_p,
    float min_p,
    float repeat_penalty,
    float presence_penalty,
    const int32_t *recent_ids,
    uint32_t n_recent,
    uint64_t seed,
    int32_t *out_token_id
) {
    if (!g_gpu_model || !g_gpu_model->ready || !out_token_id || row_idx >= 8u) return -1;
    GpuModelCtx *gm = g_gpu_model;
    const uint32_t V = (uint32_t)gm->desc.n_vocab;
    float *row = gm->d_logits + (size_t)row_idx * (size_t)V;

    /* 1. Apply repeat_penalty / presence_penalty in-place on GPU (caller deduplicates or we dedup up to 512) */
    if (recent_ids && n_recent > 0u && (repeat_penalty != 1.0f || presence_penalty != 0.0f)) {
        int32_t uniq[AWZEAL_SAMP_MAX_RECENT];
        uint32_t n_uniq = 0u;
        uint32_t lim = (n_recent > AWZEAL_SAMP_MAX_RECENT) ? AWZEAL_SAMP_MAX_RECENT : n_recent;
        for (uint32_t i = 0; i < lim; i++) {
            int32_t tid = recent_ids[i];
            if (tid < 0 || (uint32_t)tid >= V) continue;
            int seen = 0;
            for (uint32_t j = 0; j < n_uniq; j++) {
                if (uniq[j] == tid) { seen = 1; break; }
            }
            if (!seen) uniq[n_uniq++] = tid;
        }
        if (n_uniq > 0u) {
            cudaMemcpyAsync(gm->d_recent_ids, uniq, (size_t)n_uniq * sizeof(int32_t), cudaMemcpyHostToDevice, gm->stream);
            k_apply_penalties<<<(n_uniq + 63u) / 64u, 64, 0, gm->stream>>>(
                row, V, gm->d_recent_ids, n_uniq, repeat_penalty, presence_penalty
            );
        }
    }

    /* 2. Greedy argmax fast path (still respects penalties!) */
    if (temperature <= 1e-5f) {
        k_argmax_vocab<<<1, 256, 0, gm->stream>>>(row, V, gm->d_argmax);
        cudaMemcpyAsync(gm->h_argmax, gm->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -2;
        *out_token_id = *gm->h_argmax;
        return 0;
    }

    /* 3. Exact GPU candidate filter: find max logit, collect tokens above min_p floor */
    k_vocab_max_stage1<<<256, 256, 0, gm->stream>>>(row, V, gm->d_sample_max);
    k_vocab_max_stage2<<<1, 256, 0, gm->stream>>>(gm->d_sample_max, 256u);

    float min_p_floor = (min_p > 1e-4f && min_p < 0.99f) ? min_p : 1e-4f;
    uint32_t cnt = 0u;
    for (int attempt = 0; attempt < 2; attempt++) {
        float floor_p = (attempt == 0) ? min_p_floor : fmaxf(min_p_floor, 0.02f);
        float delta_cut = temperature * logf(floor_p);
        cudaMemsetAsync(gm->d_cand_count, 0, sizeof(uint32_t), gm->stream);
        k_collect_cands<<<256, 256, 0, gm->stream>>>(
            row, V, gm->d_sample_max, delta_cut,
            gm->d_cands, gm->d_cand_scores, gm->d_cand_count, AWZEAL_SAMP_MAX_CANDS
        );
        cudaMemcpyAsync(gm->h_cand_count, gm->d_cand_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, gm->stream);
        cudaMemcpyAsync(gm->h_sample_max, gm->d_sample_max, sizeof(float), cudaMemcpyDeviceToHost, gm->stream);
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -3;
        cnt = *gm->h_cand_count;
        if (cnt > 0u && cnt <= AWZEAL_SAMP_MAX_CANDS) break;
    }

    if (cnt == 0u || cnt > AWZEAL_SAMP_MAX_CANDS) {
        /* Fallback to exact GPU argmax if distribution is totally flat */
        k_argmax_vocab<<<1, 256, 0, gm->stream>>>(row, V, gm->d_argmax);
        cudaMemcpyAsync(gm->h_argmax, gm->d_argmax, sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);
        if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
        *out_token_id = *gm->h_argmax;
        return 0;
    }

    cudaMemcpyAsync(gm->h_cands, gm->d_cands, (size_t)cnt * sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);
    cudaMemcpyAsync(gm->h_cand_scores, gm->d_cand_scores, (size_t)cnt * sizeof(float), cudaMemcpyDeviceToHost, gm->stream);
    if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -5;

    awzeal_cand_t cands[AWZEAL_SAMP_MAX_CANDS];
    for (uint32_t i = 0; i < cnt; i++) {
        cands[i].id  = gm->h_cands[i];
        cands[i].val = gm->h_cand_scores[i];
    }
    qsort(cands, cnt, sizeof(awzeal_cand_t), _cmp_cand_desc);

    uint32_t n = cnt;
    if (top_k > 0 && (uint32_t)top_k < n) n = (uint32_t)top_k;

    float max_v = cands[0].val;
    float inv_t = 1.0f / temperature;
    float probs[AWZEAL_SAMP_MAX_CANDS];
    float sum_p = 0.0f;
    uint32_t kept = 0u;
    for (uint32_t i = 0; i < n; i++) {
        float p = expf((cands[i].val - max_v) * inv_t);
        if (i > 0u && min_p > 0.0f && p < min_p) break; /* since p[0] == 1.0 */
        probs[kept++] = p;
        sum_p += p;
    }
    if (kept == 0u || sum_p <= 0.0f) {
        *out_token_id = cands[0].id;
        return 0;
    }

    /* top_p nucleus truncation */
    uint32_t n_nuc = kept;
    float nuc_sum = sum_p;
    if (top_p > 0.0f && top_p < 1.0f && kept > 1u) {
        float target = top_p * sum_p;
        float acc = 0.0f;
        n_nuc = 0u;
        for (uint32_t i = 0; i < kept; i++) {
            acc += probs[i];
            n_nuc = i + 1u;
            if (acc >= target) break;
        }
        nuc_sum = acc;
    }

    uint64_t r64 = _splitmix64(seed);
    double u = ((double)(r64 >> 11) * (1.0 / 9007199254740992.0)) * (double)nuc_sum;
    double cum = 0.0;
    int32_t chosen = cands[n_nuc - 1u].id;
    for (uint32_t i = 0; i < n_nuc; i++) {
        cum += (double)probs[i];
        if (u <= cum) {
            chosen = cands[i].id;
            break;
        }
    }
    *out_token_id = chosen;
    return 0;
}

#endif /* AWZEAL_BATCH_CU */
