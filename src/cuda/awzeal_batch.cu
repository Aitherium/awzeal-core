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
    float eps, float rope_base, int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale,
    float llama4_beta, uint32_t llama4_orig_ctx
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
    if (nw) {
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
    } else {
        s_v[i] = val;
    }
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

    if (!is_k && llama4_beta > 0.0f && llama4_orig_ctx > 0u) {
        s_v[i] *= awzeal_llama4_attn_scale_dev((int32_t)pos, (int32_t)llama4_orig_ctx, llama4_beta);
    }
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

__global__ void k_qk_norm_rope_kv_b_f16(
    float * __restrict__ q_rows, float * __restrict__ k_rows, const float * __restrict__ v_rows,
    const float * __restrict__ q_norm, const float * __restrict__ k_norm,
    __half * __restrict__ kc_f16_base, __half * __restrict__ vc_f16_base,
    size_t slot_f16_stride, size_t layer_f16_off,
    const uint32_t * __restrict__ d_slots, const uint32_t * __restrict__ d_positions,
    const int32_t * __restrict__ d_slot_rope_delta,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t KW, uint32_t n_rot,
    float eps, float rope_base, int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale,
    float llama4_beta, uint32_t llama4_orig_ctx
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
    if (nw) {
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
    } else {
        s_v[i] = val;
    }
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

    if (!is_k && llama4_beta > 0.0f && llama4_orig_ctx > 0u) {
        s_v[i] *= awzeal_llama4_attn_scale_dev((int32_t)pos, (int32_t)llama4_orig_ctx, llama4_beta);
    }
    vec[i] = s_v[i];
    if (is_k) {
        __half *kc_f16 = kc_f16_base + (size_t)slot * slot_f16_stride + layer_f16_off;
        __half *vc_f16 = vc_f16_base + (size_t)slot * slot_f16_stride + layer_f16_off;
        size_t head_idx = (size_t)pos * HK + h;
        kc_f16[head_idx * D + i] = __float2half_rn(s_v[i]);
        vc_f16[head_idx * D + i] = __float2half_rn(v_buf[(size_t)h * D + i]);
    }
}

__global__ void k_gqa_attn_b_f16(
    const float * __restrict__ q_rows,
    const __half * __restrict__ kc_f16_base, const __half * __restrict__ vc_f16_base,
    size_t slot_f16_stride, size_t layer_f16_off,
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
    const __half *kc_f16 = kc_f16_base + (size_t)slot * slot_f16_stride + layer_f16_off;
    const __half *vc_f16 = vc_f16_base + (size_t)slot * slot_f16_stride + layer_f16_off;

    const uint32_t kh = h / (H / HK);
    const float *q    = q_rows + (size_t)b * QW + (size_t)h * QS;
    const float *gate = q + D;
    const float kq_scale = rsqrtf((float)D);
    const float q_i = q[i];

    float m_max = -3.0e38f, l_sum = 0.0f, acc_o = 0.0f;
    __shared__ float s_dot[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    uint32_t nw = (D + 31u) >> 5;

    for (uint32_t p = 0; p < n_pos; p++) {
        size_t head_idx = (size_t)p * HK + kh;
        float kv = __half2float(kc_f16[head_idx * D + i]);
        float vv = __half2float(vc_f16[head_idx * D + i]);
        float prod = kv * q_i;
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
        acc_o = acc_o * exp_old + exp_cur * vv;
        m_max = m_new;
    }
    float out_v = acc_o / l_sum;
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

/* Full-bandwidth 2-stage batched argmax (64 blocks/row across all SMs, exact smallest-id tie-break) */
__global__ void k_argmax_vocab_b_s1(
    const float * __restrict__ logits, uint32_t V,
    float * __restrict__ blk_max, int32_t * __restrict__ blk_idx
) {
    const uint32_t b = blockIdx.y;
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const float *row = logits + (size_t)b * V;
    float best_v = -3.0e38f;
    int32_t best_i = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v || (v == best_v && (int32_t)i < best_i)) { best_v = v; best_i = (int32_t)i; }
    }
    uint32_t lane = tid & 31u, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float fv = s_v[0]; int32_t fi = s_i[0];
        for (uint32_t k = 1u; k < (blockDim.x >> 5); k++) {
            if (s_v[k] > fv || (s_v[k] == fv && s_i[k] < fi)) { fv = s_v[k]; fi = s_i[k]; }
        }
        size_t o = (size_t)b * gridDim.x + blockIdx.x;
        blk_max[o] = fv;
        blk_idx[o] = fi;
    }
}

__global__ void k_argmax_vocab_b_s2(
    const float * __restrict__ blk_max, const int32_t * __restrict__ blk_idx,
    uint32_t n_blk, int32_t * __restrict__ out_ids
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    size_t base = (size_t)b * n_blk;
    float best_v = (tid < n_blk) ? blk_max[base + tid] : -3.0e38f;
    int32_t best_i = (tid < n_blk) ? blk_idx[base + tid] : 0x7FFFFFFF;
    uint32_t lane = tid & 31u, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0u) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float fv = s_v[0]; int32_t fi = s_i[0];
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t k = 1u; k < nw; k++) {
            if (s_v[k] > fv || (s_v[k] == fv && s_i[k] < fi)) { fv = s_v[k]; fi = s_i[k]; }
        }
        out_ids[b] = fi;
    }
}

extern "C" int awzeal_cuda_num_slots(void) {
    return (g_gpu_model && g_gpu_model->ready) ? (int)g_gpu_model->num_slots : 0;
}

extern "C" int awzeal_cuda_slot_reset(uint32_t slot) {
    if (!g_gpu_model || !g_gpu_model->ready || slot >= g_gpu_model->alloc_slots) return -1;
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
    const size_t tok_f16_elems = (size_t)HK * (size_t)m->head_dim;
    const size_t kv_q_stride = gm->kv_q_bytes;
    const size_t kv_s_stride = gm->kv_s_bytes / sizeof(__half);
    const size_t kv_f16_stride = gm->kv_f16_bytes / sizeof(__half);

    uint32_t dst_pos = 0;
    for (uint32_t sp = 0; sp < n_spans; sp++) {
        uint32_t st = starts[sp], ln = lens[sp];
        if (ln == 0u) continue;
        if ((int64_t)(st + ln) > m->ctx || (int64_t)(dst_pos + ln) > m->ctx) return -3;
        for (int64_t a = 0; a < m->n_attn; a++) {
            if (gm->kv_fp16) {
                size_t lf_off = (size_t)a * (size_t)m->ctx * tok_f16_elems;
                const __half *sk = gm->d_kc_f16 + (size_t)src_slot * kv_f16_stride + lf_off + (size_t)st * tok_f16_elems;
                __half       *dk = gm->d_kc_f16 + (size_t)dst_slot * kv_f16_stride + lf_off + (size_t)dst_pos * tok_f16_elems;
                const __half *sv = gm->d_vc_f16 + (size_t)src_slot * kv_f16_stride + lf_off + (size_t)st * tok_f16_elems;
                __half       *dv = gm->d_vc_f16 + (size_t)dst_slot * kv_f16_stride + lf_off + (size_t)dst_pos * tok_f16_elems;
                cudaMemcpyAsync(dk, sk, (size_t)ln * tok_f16_elems * sizeof(__half), cudaMemcpyDeviceToDevice, gm->stream);
                cudaMemcpyAsync(dv, sv, (size_t)ln * tok_f16_elems * sizeof(__half), cudaMemcpyDeviceToDevice, gm->stream);
            } else {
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
    int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale,
    float llama4_beta, uint32_t llama4_orig_ctx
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
    if (nw) {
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
    } else {
        s_v[i] = val;
    }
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
    if (!is_k && llama4_beta > 0.0f && llama4_orig_ctx > 0u) {
        s_v[i] *= awzeal_llama4_attn_scale_dev((int32_t)pos, (int32_t)llama4_orig_ctx, llama4_beta);
    }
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

__global__ void k_qk_norm_rope_kv_chunk_f16(
    float * __restrict__ q_rows, float * __restrict__ k_rows, const float * __restrict__ v_rows,
    const float * __restrict__ qn, const float * __restrict__ kn,
    __half * __restrict__ kc_f16, __half * __restrict__ vc_f16,
    uint32_t H, uint32_t HK, uint32_t D, uint32_t QS, uint32_t QW, uint32_t KW,
    uint32_t n_rot, uint32_t base_pos,
    const int32_t * __restrict__ d_pos_thw, int32_t sec0, int32_t sec1, int32_t sec2,
    float eps, float rope_base,
    int yarn, float y_fs, float y_ext, float y_attn, float y_corr0, float y_corr1, float y_mscale,
    float llama4_beta, uint32_t llama4_orig_ctx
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
    if (nw) {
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
    } else {
        s_v[i] = val;
    }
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
    if (!is_k && llama4_beta > 0.0f && llama4_orig_ctx > 0u) {
        s_v[i] *= awzeal_llama4_attn_scale_dev((int32_t)pos, (int32_t)llama4_orig_ctx, llama4_beta);
    }
    vec[i] = s_v[i];
    if (is_k) {
        size_t head_idx = (size_t)pos * HK + h;
        kc_f16[head_idx * D + i] = __float2half_rn(s_v[i]);
        vc_f16[head_idx * D + i] = __float2half_rn(v_rows[(size_t)t * KW + (size_t)h * D + i]);
    }
}

__global__ void k_gqa_attn_chunk_f16(
    const float * __restrict__ q_rows,
    const __half * __restrict__ kc_f16, const __half * __restrict__ vc_f16,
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
    const float q_i = q[i];

    float m_max = -3.0e38f, l_sum = 0.0f, acc_o = 0.0f;
    __shared__ float s_dot[8];
    uint32_t lane = i & 31u, wid = i >> 5;
    uint32_t nw = (D + 31u) >> 5;

    for (uint32_t p = 0; p < n_pos; p++) {
        size_t head_idx = (size_t)p * HK + kh;
        float kv = __half2float(kc_f16[head_idx * D + i]);
        float vv = __half2float(vc_f16[head_idx * D + i]);
        float prod = kv * q_i;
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
        acc_o = acc_o * exp_old + exp_cur * vv;
        m_max = m_new;
    }
    float out_v = acc_o / l_sum;
    if (!dense) out_v *= d_sigmoid(gate[i]);
    o_rows[(size_t)t * OW + (size_t)h * D + i] = out_v;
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
    if (!g_gpu_model || !g_gpu_model->ready || slot >= g_gpu_model->alloc_slots || T == 0u || T > AWZEAL_PREFILL_TMAX) return -1;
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

    if (m->n_layer > 0) {
        k_rmsnorm<<<T, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->L[0].attn_norm, E, m->eps);
    }
    for (int64_t il = 0; il < m->n_layer; il++) {
        const GpuLayer *L = &gm->L[il];
        gpu_molora_step(gm, (int)il, E, T);
        if (L->rec) {
            gpu_prep_q8(gm, gm->d_xn, E, T, L->wqkv_f);
            gpu_matmul(gm, L->wqkv, L->wqkv_t, CH, E, T, gm->d_big);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_QKV, gm->d_xn, E, CH, T, gm->d_big);
            if (L->wgate_f != L->wqkv_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wgate_f);
            gpu_matmul(gm, L->wgate, L->wgate_t, VD, E, T, gm->d_z);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_GATE, gm->d_xn, E, VD, T, gm->d_z);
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
            gpu_lora_apply(gm, (int)il, BZ_LORA_SSM_OUT, gm->d_o, VD, E, T, gm->d_att);
        } else {
            gpu_prep_q8(gm, gm->d_xn, E, T, L->wq_f);
            gpu_matmul(gm, L->wq, L->wq_t, QW, E, T, gm->d_big);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_Q, gm->d_xn, E, QW, T, gm->d_big);
            if (L->wk_f != L->wq_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wk_f);
            gpu_matmul(gm, L->wk, L->wk_t, KW, E, T, gm->d_k);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_K, gm->d_xn, E, KW, T, gm->d_k);
            if (L->wv_f != L->wk_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->wv_f);
            gpu_matmul(gm, L->wv, L->wv_t, KW, E, T, gm->d_v);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_V, gm->d_xn, E, KW, T, gm->d_v);
            if (gm->kv_fp16) {
                size_t kv_f16_stride = gm->kv_f16_bytes / sizeof(__half);
                size_t lf_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * D);
                __half *kc_f16 = gm->d_kc_f16 + (size_t)slot * kv_f16_stride + lf_off;
                __half *vc_f16 = gm->d_vc_f16 + (size_t)slot * kv_f16_stride + lf_off;
                k_qk_norm_rope_kv_chunk_f16<<<dim3(H + HK, T, 1u), D, 0, gm->stream>>>(
                    gm->d_big, gm->d_k, gm->d_v, L->q_norm, L->k_norm,
                    kc_f16, vc_f16,
                    H, HK, D, QS, QW, KW, (uint32_t)m->n_rot, pos,
                    d_thw_arg, sec0, sec1, sec2,
                    m->eps, m->rope_base,
                    m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                    m->llama4_beta, (uint32_t)m->llama4_orig_ctx
                );
                gpu_launch_gqa_attn_f16_prefill(
                    gm->stream, gm->d_big, kc_f16, vc_f16, gm->d_o,
                    H, HK, D, QS, QW, OW, pos, T, m->dense
                );
            } else {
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
                    m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                    m->llama4_beta, (uint32_t)m->llama4_orig_ctx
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
            }
            gpu_prep_q8(gm, gm->d_o, OW, T, L->wo_f);
            gpu_matmul(gm, L->wo, L->wo_t, E, OW, T, gm->d_att);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_OUTPUT, gm->d_o, OW, E, T, gm->d_att);
        }
        k_add_rmsnorm<<<T, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, L->post_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, T, L->fgate_f);
        gpu_matmul(gm, L->fgate, L->fgate_t, F, E, T, gm->d_g);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_GATE, gm->d_xn, E, F, T, gm->d_g);
        if (L->fup_f != L->fgate_f) gpu_prep_q8(gm, gm->d_xn, E, T, L->fup_f);
        gpu_matmul(gm, L->fup, L->fup_t, F, E, T, gm->d_u);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_UP, gm->d_xn, E, F, T, gm->d_u);
        k_swiglu<<<(T * F + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_g, gm->d_u, T * F);
        gpu_prep_q8(gm, gm->d_g, F, T, L->fdown_f);
        gpu_matmul(gm, L->fdown, L->fdown_t, E, F, T, gm->d_att);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_DOWN, gm->d_g, F, E, T, gm->d_att);
        if (il + 1 < m->n_layer) {
            k_add_rmsnorm<<<T, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, gm->L[il + 1].attn_norm, E, m->eps);
        } else {
            k_add_vec<<<(T * E + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_x, gm->d_att, T * E);
        }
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
static int _awzeal_batch_step_enqueue(
    GpuModelCtx *gm, const float *x_in, const uint32_t *slot_ids, const uint32_t *positions, uint32_t B
) {
    const bz_model_desc_t *m = &gm->desc;
    const uint32_t E = (uint32_t)m->n_embd;

    int bucket = (B <= 1u) ? 0 : ((B <= 2u) ? 1 : ((B <= 4u) ? 2 : 3));
    uint32_t Bp = 1u << bucket;
    uint32_t dummy_slot = (gm->alloc_slots > gm->num_slots) ? gm->num_slots : 0u; /* extra scratch slot when B>1 */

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

    if (m->n_layer > 0) {
        k_rmsnorm<<<Bp, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->L[0].attn_norm, E, m->eps);
    }
    for (int64_t il = 0; il < m->n_layer; il++) {
        const GpuLayer *L = &gm->L[il];
        gpu_molora_step(gm, (int)il, E, Bp);
        if (L->rec) {
            gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wqkv_f);
            gpu_matmul(gm, L->wqkv, L->wqkv_t, CH, E, Bp, gm->d_big);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_QKV, gm->d_xn, E, CH, Bp, gm->d_big);
            if (L->wgate_f != L->wqkv_f) gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wgate_f);
            gpu_matmul(gm, L->wgate, L->wgate_t, VD, E, Bp, gm->d_z);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_GATE, gm->d_xn, E, VD, Bp, gm->d_z);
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
            gpu_lora_apply(gm, (int)il, BZ_LORA_SSM_OUT, gm->d_o, VD, E, Bp, gm->d_att);
        } else {
            gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wq_f);
            gpu_matmul(gm, L->wq, L->wq_t, QW, E, Bp, gm->d_big);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_Q, gm->d_xn, E, QW, Bp, gm->d_big);
            if (L->wk_f != L->wq_f) gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wk_f);
            gpu_matmul(gm, L->wk, L->wk_t, KW, E, Bp, gm->d_k);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_K, gm->d_xn, E, KW, Bp, gm->d_k);
            if (L->wv_f != L->wk_f) gpu_prep_q8(gm, gm->d_xn, E, Bp, L->wv_f);
            gpu_matmul(gm, L->wv, L->wv_t, KW, E, Bp, gm->d_v);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_V, gm->d_xn, E, KW, Bp, gm->d_v);
            if (gm->kv_fp16) {
                size_t kv_f16_stride = gm->kv_f16_bytes / sizeof(__half);
                size_t lf_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * D);
                k_qk_norm_rope_kv_b_f16<<<dim3(H + HK, Bp, 1u), D, 0, gm->stream>>>(
                    gm->d_big, gm->d_k, gm->d_v, L->q_norm, L->k_norm,
                    gm->d_kc_f16, gm->d_vc_f16,
                    kv_f16_stride, lf_off, gm->d_batch_slots, gm->d_batch_pos,
                    gm->d_slot_rope_delta,
                    H, HK, D, QS, QW, KW, (uint32_t)m->n_rot, m->eps, m->rope_base,
                    m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                    m->llama4_beta, (uint32_t)m->llama4_orig_ctx
                );
                k_gqa_attn_b_f16<<<dim3(H, Bp, 1u), D, 0, gm->stream>>>(
                    gm->d_big, gm->d_kc_f16, gm->d_vc_f16,
                    kv_f16_stride, lf_off, gm->d_batch_slots, gm->d_batch_pos,
                    gm->d_o, H, HK, D, QS, QW, OW, m->dense
                );
            } else {
                size_t lq_off = (size_t)L->slot * (size_t)m->ctx * (size_t)(HK * (D >> 2));
                size_t ls_off = (size_t)L->slot * (size_t)m->ctx * (size_t)HK;
                k_qk_norm_rope_kv_b<<<dim3(H + HK, Bp, 1u), D, 0, gm->stream>>>(
                    gm->d_big, gm->d_k, gm->d_v, L->q_norm, L->k_norm,
                    gm->d_kc_q, gm->d_kc_s, gm->d_vc_q, gm->d_vc_s,
                    kv_q_stride, kv_s_stride, lq_off, ls_off, gm->d_batch_slots, gm->d_batch_pos,
                    gm->d_slot_rope_delta,
                    H, HK, D, QS, QW, KW, (uint32_t)m->n_rot, m->eps, m->rope_base,
                    m->yarn, m->y_fs, m->y_ext, m->y_attn, m->y_corr0, m->y_corr1, m->y_mscale,
                    m->llama4_beta, (uint32_t)m->llama4_orig_ctx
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
            }
            gpu_prep_q8(gm, gm->d_o, OW, Bp, L->wo_f);
            gpu_matmul(gm, L->wo, L->wo_t, E, OW, Bp, gm->d_att);
            gpu_lora_apply(gm, (int)il, BZ_LORA_ATTN_OUTPUT, gm->d_o, OW, E, Bp, gm->d_att);
        }
        k_add_rmsnorm<<<Bp, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, L->post_norm, E, m->eps);
        gpu_prep_q8(gm, gm->d_xn, E, Bp, L->fgate_f);
        gpu_matmul(gm, L->fgate, L->fgate_t, F, E, Bp, gm->d_g);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_GATE, gm->d_xn, E, F, Bp, gm->d_g);
        if (L->fup_f != L->fgate_f) gpu_prep_q8(gm, gm->d_xn, E, Bp, L->fup_f);
        gpu_matmul(gm, L->fup, L->fup_t, F, E, Bp, gm->d_u);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_UP, gm->d_xn, E, F, Bp, gm->d_u);
        k_swiglu<<<(Bp * F + 255u) / 256u, 256, 0, gm->stream>>>(gm->d_g, gm->d_u, Bp * F);
        gpu_prep_q8(gm, gm->d_g, F, Bp, L->fdown_f);
        gpu_matmul(gm, L->fdown, L->fdown_t, E, F, Bp, gm->d_att);
        gpu_lora_apply(gm, (int)il, BZ_LORA_FFN_DOWN, gm->d_g, F, E, Bp, gm->d_att);
        if (il + 1 < m->n_layer) {
            k_add_rmsnorm<<<Bp, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, gm->L[il + 1].attn_norm, E, m->eps);
        } else {
            k_add_rmsnorm<<<Bp, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_att, gm->d_out_norm, E, m->eps);
        }
    }

    /* ONE batched lm_head + full-bandwidth 2-stage argmax with zero-copy mapped pinned output! */
    if (m->n_layer == 0) {
        k_rmsnorm<<<Bp, 256, 0, gm->stream>>>(gm->d_xn, gm->d_x, gm->d_out_norm, E, m->eps);
    }
    gpu_prep_q8(gm, gm->d_xn, E, Bp, m->output.folded);
    gpu_matmul(gm, gm->d_output, m->output.type, (uint32_t)m->n_vocab, E, Bp, gm->d_logits);
    int32_t *arg_dst = gm->d_batch_argmax_mapped ? gm->d_batch_argmax_mapped : gm->d_batch_argmax;
    k_argmax_vocab_b_s1<<<dim3(AWZEAL_SAMP_STAGE1_BLKS, Bp, 1u), 256, 0, gm->stream>>>(
        gm->d_logits, (uint32_t)m->n_vocab, gm->d_samp_blk_max, gm->d_samp_blk_idx
    );
    k_argmax_vocab_b_s2<<<Bp, 64, 0, gm->stream>>>(
        gm->d_samp_blk_max, gm->d_samp_blk_idx, AWZEAL_SAMP_STAGE1_BLKS, arg_dst
    );
    if (!gm->d_batch_argmax_mapped) {
        cudaMemcpyAsync(gm->h_batch_argmax, gm->d_batch_argmax, (size_t)Bp * sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);
    }

    if (capturing) {
        cudaGraph_t graph = NULL;
        if (cudaStreamEndCapture(gm->stream, &graph) == cudaSuccess && graph) {
            if (cudaGraphInstantiate(&gm->batch_graphs[bucket], graph, NULL, NULL, 0) == cudaSuccess) {
                fprintf(stderr, "[awzeal-cuda] v1.2 ZEAL-BATCH CUDA GRAPH CAPTURED (B=%u, fused-norm + %s output!)\n",
                        Bp, gm->d_batch_argmax_mapped ? "zero-copy-mapped" : "pinned-d2h");
                if (cudaGraphLaunch(gm->batch_graphs[bucket], gm->stream) != cudaSuccess) {
                    cudaGraphDestroy(graph);
                    return -5;
                }
            }
            cudaGraphDestroy(graph);
        }
    }
    gm->fwd_calls++;
    return 0;
}

extern "C" int awzeal_cuda_batch_step(
    const float *x_in, const uint32_t *slot_ids, const uint32_t *positions,
    uint32_t B, int32_t *out_argmax
) {
    if (!g_gpu_model || !g_gpu_model->ready || B == 0u || B > 8u || !x_in || !slot_ids || !positions || !out_argmax) return -1;
    GpuModelCtx *gm = g_gpu_model;
    int rc = _awzeal_batch_step_enqueue(gm, x_in, slot_ids, positions, B);
    if (rc != 0) return rc;
    if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
    memcpy(out_argmax, gm->h_batch_argmax, (size_t)B * sizeof(int32_t));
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
    const uint32_t scratch_slot = (gm->alloc_slots > gm->num_slots) ? gm->num_slots : 0u;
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

__device__ __host__ __forceinline__ uint64_t _splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

/* O(1) open-addressed host dedup (512-slot power-of-2 table, replaces legacy O(N^2) loop) */
static uint32_t _dedup_recent_ids(const int32_t *src, uint32_t n_src, uint32_t V, int32_t *dst, uint32_t max_out) {
    int32_t tab[512];
    for (int i = 0; i < 512; i++) tab[i] = -1;
    uint32_t n_out = 0u;
    uint32_t lim = (n_src > max_out) ? max_out : n_src;
    for (uint32_t i = 0; i < lim; i++) {
        int32_t tid = src[i];
        if (tid < 0 || (uint32_t)tid >= V) continue;
        uint32_t h = ((uint32_t)tid * 2654435761u) & 511u;
        int dup = 0;
        while (tab[h] != -1) {
            if (tab[h] == tid) { dup = 1; break; }
            h = (h + 1u) & 511u;
        }
        if (!dup) {
            tab[h] = tid;
            dst[n_out++] = tid;
        }
    }
    return n_out;
}

/* ---------------------------------------------------------------------------
 * DeepInfer Dec 1-Derived 100%-On-GPU Bucketed Target-Sampling CUDA Graphs
 * + Mapped Pinned-Host Zero-Copy Output + Zero-Overhead Scheduling (ZOS) API
 *
 * Eliminates:
 *   - Per-slot serial sampling loop & 2*B extra cudaStreamSynchronize stalls
 *   - Unpinned host stack H2D copies & CPU qsort candidate transfers
 * Captures ALL B lanes (penalties -> parallel max -> collect -> shmem bitonic
 * sort -> top_k/min_p/top_p/SplitMix64 -> mapped pinned output) in 1 graph!
 * --------------------------------------------------------------------------- */

__global__ void k_batch_apply_penalties(
    float * __restrict__ logits, uint32_t V,
    const AwzealBatchSampleCtrl * __restrict__ ctrl
) {
    const uint32_t b   = blockIdx.y;
    const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (!ctrl->do_sample[b]) return;
    if (idx >= ctrl->n_recent[b]) return;
    float rep  = ctrl->repeat_penalty[b];
    float pres = ctrl->presence_penalty[b];
    if (rep == 1.0f && pres == 0.0f) return;
    int32_t tid = ctrl->recent_ids[b][idx];
    if (tid < 0 || (uint32_t)tid >= V) return;
    float *row = logits + (size_t)b * V;
    float v = row[tid];
    if (rep != 1.0f && rep > 0.0f) {
        v = (v > 0.0f) ? (v / rep) : (v * rep);
    }
    if (pres != 0.0f) {
        v -= pres;
    }
    row[tid] = v;
}

__global__ void k_batch_max_s1(
    const float * __restrict__ logits, uint32_t V,
    const AwzealBatchSampleCtrl * __restrict__ ctrl,
    float * __restrict__ blk_max, int32_t * __restrict__ blk_idx
) {
    const uint32_t b = blockIdx.y;
    if (!ctrl->do_sample[b]) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t stride = gridDim.x * blockDim.x;
    const float *row = logits + (size_t)b * V;
    float best_v = -3.0e38f;
    int32_t best_i = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + tid; i < V; i += stride) {
        float v = row[i];
        if (v > best_v || (v == best_v && (int32_t)i < best_i)) { best_v = v; best_i = (int32_t)i; }
    }
    uint32_t lane = tid & 31u, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    if (lane == 0u) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float fv = s_v[0]; int32_t fi = s_i[0];
        for (uint32_t k = 1u; k < (blockDim.x >> 5); k++) {
            if (s_v[k] > fv || (s_v[k] == fv && s_i[k] < fi)) { fv = s_v[k]; fi = s_i[k]; }
        }
        size_t o = (size_t)b * gridDim.x + blockIdx.x;
        blk_max[o] = fv;
        blk_idx[o] = fi;
    }
}

__global__ void k_batch_max_s2(
    const AwzealBatchSampleCtrl * __restrict__ ctrl,
    const float * __restrict__ blk_max, const int32_t * __restrict__ blk_idx,
    const int32_t * __restrict__ argmax_ids,
    uint32_t n_blk,
    float * __restrict__ row_max, int32_t * __restrict__ row_argmax,
    uint32_t * __restrict__ cand_cnt,
    int32_t * __restrict__ out_ids
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (!ctrl->do_sample[b]) {
        if (tid == 0u && argmax_ids) out_ids[b] = argmax_ids[b];
        return;
    }
    size_t base = (size_t)b * n_blk;
    float best_v = (tid < n_blk) ? blk_max[base + tid] : -3.0e38f;
    int32_t best_i = (tid < n_blk) ? blk_idx[base + tid] : 0x7FFFFFFF;
    uint32_t lane = tid & 31u, wid = tid >> 5;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    __shared__ float s_v[4];
    __shared__ int32_t s_i[4];
    if (lane == 0u) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (tid == 0u) {
        float fv = s_v[0]; int32_t fi = s_i[0];
        uint32_t nw = blockDim.x >> 5;
        for (uint32_t k = 1u; k < nw; k++) {
            if (s_v[k] > fv || (s_v[k] == fv && s_i[k] < fi)) { fv = s_v[k]; fi = s_i[k]; }
        }
        row_max[b]    = fv;
        row_argmax[b] = fi;
        cand_cnt[b]   = 0u;
        if (ctrl->temperature[b] <= 1e-5f) {
            out_ids[b] = fi;
        }
    }
}

__global__ void k_batch_collect_cands(
    const float * __restrict__ logits, uint32_t V,
    const AwzealBatchSampleCtrl * __restrict__ ctrl,
    const float * __restrict__ row_max,
    int32_t * __restrict__ out_cands, float * __restrict__ out_scores,
    uint32_t * __restrict__ cand_cnt
) {
    const uint32_t b = blockIdx.y;
    if (!ctrl->do_sample[b]) return;
    float temp = ctrl->temperature[b];
    if (temp <= 1e-5f) return;
    float mp = ctrl->min_p[b];
    float floor_p = (mp > 1e-4f && mp < 0.99f) ? mp : 1e-4f;
    float cutoff = row_max[b] + temp * logf(floor_p);
    const float *row = logits + (size_t)b * V;
    int32_t *c_dst = out_cands  + (size_t)b * AWZEAL_SAMP_TOP_CAP;
    float   *s_dst = out_scores + (size_t)b * AWZEAL_SAMP_TOP_CAP;
    uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < V; i += stride) {
        float v = row[i];
        if (v >= cutoff) {
            uint32_t pos = atomicAdd(&cand_cnt[b], 1u);
            if (pos < AWZEAL_SAMP_TOP_CAP) {
                c_dst[pos] = (int32_t)i;
                s_dst[pos] = v;
            }
        }
    }
}

__global__ void k_batch_finalize_sample(
    const float * __restrict__ logits, uint32_t V,
    const AwzealBatchSampleCtrl * __restrict__ ctrl,
    const float * __restrict__ row_max, const int32_t * __restrict__ row_argmax,
    const int32_t * __restrict__ in_cands, const float * __restrict__ in_scores,
    const uint32_t * __restrict__ cand_cnt,
    int32_t * __restrict__ out_ids
) {
    const uint32_t b = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    if (!ctrl->do_sample[b]) return;
    float temp = ctrl->temperature[b];
    if (temp <= 1e-5f) return; /* already written by k_batch_max_s2 */

    __shared__ float    s_val[AWZEAL_SAMP_TOP_CAP];
    __shared__ int32_t  s_id[AWZEAL_SAMP_TOP_CAP];
    __shared__ uint32_t s_cnt;

    float max_v = row_max[b];
    uint32_t cnt = cand_cnt[b];
    if (cnt == 0u) {
        if (tid == 0u) out_ids[b] = row_argmax[b];
        return;
    }

    const float *row = logits + (size_t)b * V;
    if (cnt > AWZEAL_SAMP_TOP_CAP) {
        /* Rare high-temp flat distribution: tighten floor to 0.02 in-block */
        if (tid == 0u) s_cnt = 0u;
        __syncthreads();
        float mp = ctrl->min_p[b];
        float floor_p2 = (mp > 0.02f && mp < 0.99f) ? mp : 0.02f;
        float cutoff2 = max_v + temp * logf(floor_p2);
        for (uint32_t i = tid; i < V; i += blockDim.x) {
            float v = row[i];
            if (v >= cutoff2) {
                uint32_t pos = atomicAdd(&s_cnt, 1u);
                if (pos < AWZEAL_SAMP_TOP_CAP) {
                    s_id[pos]  = (int32_t)i;
                    s_val[pos] = v;
                }
            }
        }
        __syncthreads();
        cnt = s_cnt;
        if (cnt == 0u || cnt > AWZEAL_SAMP_TOP_CAP) {
            /* Exact deterministic GPU Gumbel-Max over full vocab (never silently degrades to greedy) */
            float inv_t = 1.0f / temp;
            uint64_t seed = ctrl->seed[b];
            float best_g = -3.0e38f;
            int32_t best_id = row_argmax[b];
            for (uint32_t i = tid; i < V; i += blockDim.x) {
                uint64_t r = _splitmix64(seed ^ ((uint64_t)(i + 1u) * 0x9E3779B97F4A7C15ULL));
                float u = (float)((r >> 40) + 1u) * (1.0f / 16777217.0f);
                float g = (row[i] - max_v) * inv_t - logf(-logf(u));
                if (g > best_g || (g == best_g && (int32_t)i < best_id)) {
                    best_g = g;
                    best_id = (int32_t)i;
                }
            }
            uint32_t lane = tid & 31u, wid = tid >> 5;
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, best_g, off);
                int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_id, off);
                if (ov > best_g || (ov == best_g && oi < best_id)) { best_g = ov; best_id = oi; }
            }
            if (lane == 0u) { s_val[wid] = best_g; s_id[wid] = best_id; }
            __syncthreads();
            if (tid == 0u) {
                float fg = s_val[0]; int32_t fi = s_id[0];
                for (uint32_t k = 1u; k < (blockDim.x >> 5); k++) {
                    if (s_val[k] > fg || (s_val[k] == fg && s_id[k] < fi)) { fg = s_val[k]; fi = s_id[k]; }
                }
                out_ids[b] = fi;
            }
            return;
        }
    } else {
        const int32_t *c_src = in_cands  + (size_t)b * AWZEAL_SAMP_TOP_CAP;
        const float   *s_src = in_scores + (size_t)b * AWZEAL_SAMP_TOP_CAP;
        for (uint32_t i = tid; i < cnt; i += blockDim.x) {
            s_id[i]  = c_src[i];
            s_val[i] = s_src[i];
        }
    }

    /* Next power-of-2 P in [2, 1024] for deterministic shared-memory Bitonic Sort descending */
    uint32_t P = 2u;
    while (P < cnt && P < AWZEAL_SAMP_TOP_CAP) P <<= 1;
    for (uint32_t i = cnt + tid; i < P; i += blockDim.x) {
        s_val[i] = -3.0e38f;
        s_id[i]  = 0x7FFFFFFF;
    }
    __syncthreads();

    for (uint32_t k = 2u; k <= P; k <<= 1) {
        for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
            for (uint32_t idx = tid; idx < P; idx += blockDim.x) {
                uint32_t ixj = idx ^ j;
                if (ixj > idx) {
                    float va = s_val[idx], vb = s_val[ixj];
                    int32_t ia = s_id[idx], ib = s_id[ixj];
                    int a_better = (va > vb) || (va == vb && ia < ib);
                    int want_desc = ((idx & k) == 0u);
                    if ((want_desc && !a_better) || (!want_desc && a_better)) {
                        s_val[idx] = vb; s_id[idx] = ib;
                        s_val[ixj] = va; s_id[ixj] = ia;
                    }
                }
            }
            __syncthreads();
        }
    }

    if (tid == 0u) {
        uint32_t n = cnt;
        int32_t top_k = ctrl->top_k[b];
        if (top_k > 0 && (uint32_t)top_k < n) n = (uint32_t)top_k;
        float top_v = s_val[0];
        float inv_t = 1.0f / temp;
        float min_p = ctrl->min_p[b];
        float top_p = ctrl->top_p[b];

        float sum_p = 0.0f;
        uint32_t kept = 0u;
        for (uint32_t i = 0u; i < n; i++) {
            float p = expf((s_val[i] - top_v) * inv_t);
            if (i > 0u && min_p > 0.0f && p < min_p) break;
            s_val[kept++] = p;
            sum_p += p;
        }
        if (kept == 0u || sum_p <= 0.0f) {
            out_ids[b] = s_id[0];
            return;
        }

        uint32_t n_nuc = kept;
        float nuc_sum = sum_p;
        if (top_p > 0.0f && top_p < 1.0f && kept > 1u) {
            float target = top_p * sum_p;
            float acc = 0.0f;
            n_nuc = 0u;
            for (uint32_t i = 0u; i < kept; i++) {
                acc += s_val[i];
                n_nuc = i + 1u;
                if (acc >= target) break;
            }
            nuc_sum = acc;
        }

        uint64_t r64 = _splitmix64(ctrl->seed[b]);
        double u = ((double)(r64 >> 11) * (1.0 / 9007199254740992.0)) * (double)nuc_sum;
        double cum = 0.0;
        int32_t chosen = s_id[n_nuc - 1u];
        for (uint32_t i = 0u; i < n_nuc; i++) {
            cum += (double)s_val[i];
            if (u <= cum) {
                chosen = s_id[i];
                break;
            }
        }
        out_ids[b] = chosen;
    }
}

static int _awzeal_batch_sample_enqueue(
    GpuModelCtx *gm, uint32_t B, const AwzealBatchSampleCtrl *ctrl
) {
    const uint32_t V = (uint32_t)gm->desc.n_vocab;
    int bucket = (B <= 1u) ? 0 : ((B <= 2u) ? 1 : ((B <= 4u) ? 2 : 3));
    uint32_t Bp = 1u << bucket;

    /* Copy control block into pinned staging, O(1)-deduping recent_ids per active lane */
    for (uint32_t b = 0u; b < B; b++) {
        gm->h_samp_ctrl->seed[b]             = ctrl->seed[b];
        gm->h_samp_ctrl->temperature[b]      = ctrl->temperature[b];
        gm->h_samp_ctrl->top_k[b]            = ctrl->top_k[b];
        gm->h_samp_ctrl->top_p[b]            = ctrl->top_p[b];
        gm->h_samp_ctrl->min_p[b]            = ctrl->min_p[b];
        gm->h_samp_ctrl->repeat_penalty[b]   = ctrl->repeat_penalty[b];
        gm->h_samp_ctrl->presence_penalty[b] = ctrl->presence_penalty[b];
        gm->h_samp_ctrl->do_sample[b]        = ctrl->do_sample[b];
        if (ctrl->do_sample[b] && ctrl->n_recent[b] > 0u &&
            (ctrl->repeat_penalty[b] != 1.0f || ctrl->presence_penalty[b] != 0.0f)) {
            gm->h_samp_ctrl->n_recent[b] = _dedup_recent_ids(
                ctrl->recent_ids[b], ctrl->n_recent[b], V,
                gm->h_samp_ctrl->recent_ids[b], AWZEAL_SAMP_MAX_RECENT_B
            );
        } else {
            gm->h_samp_ctrl->n_recent[b] = 0u;
        }
    }
    for (uint32_t b = B; b < Bp; b++) {
        gm->h_samp_ctrl->do_sample[b] = 0u;
        gm->h_samp_ctrl->n_recent[b]  = 0u;
    }

    if (gm->sample_graphs[bucket]) {
        if (cudaGraphLaunch(gm->sample_graphs[bucket], gm->stream) != cudaSuccess) return -2;
        gm->sample_graph_hits++;
        return 0;
    }

    const int32_t *arg_src = gm->d_batch_argmax_mapped  ? gm->d_batch_argmax_mapped  : gm->d_batch_argmax;
    int32_t       *out_dst = gm->d_batch_sampled_mapped ? gm->d_batch_sampled_mapped : gm->d_batch_sampled;

    int capturing = (cudaStreamBeginCapture(gm->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
    cudaMemcpyAsync(gm->d_samp_ctrl, gm->h_samp_ctrl, sizeof(AwzealBatchSampleCtrl), cudaMemcpyHostToDevice, gm->stream);
    k_batch_apply_penalties<<<dim3(4u, Bp, 1u), 64, 0, gm->stream>>>(gm->d_logits, V, gm->d_samp_ctrl);
    k_batch_max_s1<<<dim3(AWZEAL_SAMP_STAGE1_BLKS, Bp, 1u), 256, 0, gm->stream>>>(
        gm->d_logits, V, gm->d_samp_ctrl, gm->d_samp_blk_max, gm->d_samp_blk_idx
    );
    k_batch_max_s2<<<Bp, 64, 0, gm->stream>>>(
        gm->d_samp_ctrl, gm->d_samp_blk_max, gm->d_samp_blk_idx, arg_src,
        AWZEAL_SAMP_STAGE1_BLKS, gm->d_samp_row_max, gm->d_samp_row_argmax,
        gm->d_samp_cand_cnt, out_dst
    );
    k_batch_collect_cands<<<dim3(AWZEAL_SAMP_STAGE1_BLKS, Bp, 1u), 256, 0, gm->stream>>>(
        gm->d_logits, V, gm->d_samp_ctrl, gm->d_samp_row_max,
        gm->d_samp_cands, gm->d_samp_scores, gm->d_samp_cand_cnt
    );
    k_batch_finalize_sample<<<Bp, 256, 0, gm->stream>>>(
        gm->d_logits, V, gm->d_samp_ctrl, gm->d_samp_row_max, gm->d_samp_row_argmax,
        gm->d_samp_cands, gm->d_samp_scores, gm->d_samp_cand_cnt, out_dst
    );
    if (!gm->d_batch_sampled_mapped) {
        cudaMemcpyAsync(gm->h_batch_sampled, gm->d_batch_sampled, (size_t)Bp * sizeof(int32_t), cudaMemcpyDeviceToHost, gm->stream);
    }

    if (capturing) {
        cudaGraph_t graph = NULL;
        if (cudaStreamEndCapture(gm->stream, &graph) == cudaSuccess && graph) {
            if (cudaGraphInstantiate(&gm->sample_graphs[bucket], graph, NULL, NULL, 0) == cudaSuccess) {
                fprintf(stderr, "[awzeal-cuda] v1.2 TARGET-SAMPLING CUDA GRAPH CAPTURED (B=%u, 100%% GPU + %s!)\n",
                        Bp, gm->d_batch_sampled_mapped ? "zero-copy-mapped" : "pinned-d2h");
                if (cudaGraphLaunch(gm->sample_graphs[bucket], gm->stream) != cudaSuccess) {
                    cudaGraphDestroy(graph);
                    return -5;
                }
            }
            cudaGraphDestroy(graph);
        }
    }
    return 0;
}

/* Async ZOS launch: enqueues batch_graph[bucket] (+ optional sample_graph[bucket]) + event, returns immediately! */
extern "C" int awzeal_cuda_batch_step_sample_launch(
    const float *x_in, const uint32_t *slot_ids, const uint32_t *positions,
    uint32_t B, const AwzealBatchSampleCtrl *ctrl, int need_sample
) {
    if (!g_gpu_model || !g_gpu_model->ready || B == 0u || B > 8u || !x_in || !slot_ids || !positions) return -1;
    if (need_sample && !ctrl) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (gm->async_pending) {
        if (cudaEventSynchronize(gm->step_done_ev) != cudaSuccess) return -9;
        gm->async_pending = 0;
    }
    int rc = _awzeal_batch_step_enqueue(gm, x_in, slot_ids, positions, B);
    if (rc != 0) return rc;
    if (need_sample) {
        rc = _awzeal_batch_sample_enqueue(gm, B, ctrl);
        if (rc != 0) return rc;
    }
    if (cudaEventRecord(gm->step_done_ev, gm->stream) != cudaSuccess) return -6;
    gm->async_pending     = 1;
    gm->async_need_sample = need_sample ? 1 : 0;
    gm->async_B           = B;
    return 0;
}

/* Async ZOS sync: waits ONLY on step_done_ev and reads mapped pinned output tokens! */
extern "C" int awzeal_cuda_batch_step_sample_sync(uint32_t B, int32_t *out_token_ids) {
    if (!g_gpu_model || !g_gpu_model->ready || !out_token_ids || B == 0u || B > 8u) return -1;
    GpuModelCtx *gm = g_gpu_model;
    if (!gm->async_pending) return -7;
    if (cudaEventSynchronize(gm->step_done_ev) != cudaSuccess) {
        gm->async_pending = 0;
        return -4;
    }
    uint32_t n = (B < gm->async_B) ? B : gm->async_B;
    const int32_t *src = gm->async_need_sample ? gm->h_batch_sampled : gm->h_batch_argmax;
    memcpy(out_token_ids, src, (size_t)n * sizeof(int32_t));
    gm->async_pending = 0;
    return 0;
}

/* Standalone synchronous batched GPU sampler on gm->d_logits[0..B-1] */
extern "C" int awzeal_cuda_batch_sample(
    uint32_t B, const AwzealBatchSampleCtrl *ctrl, int32_t *out_token_ids
) {
    if (!g_gpu_model || !g_gpu_model->ready || !ctrl || !out_token_ids || B == 0u || B > 8u) return -1;
    GpuModelCtx *gm = g_gpu_model;
    int rc = _awzeal_batch_sample_enqueue(gm, B, ctrl);
    if (rc != 0) return rc;
    if (cudaStreamSynchronize(gm->stream) != cudaSuccess) return -4;
    memcpy(out_token_ids, gm->h_batch_sampled, (size_t)B * sizeof(int32_t));
    return 0;
}

/* Legacy single-row API: now powered by the 100%-GPU Target-Sampling CUDA Graph (row_idx == 0)
 * or fast single-row GPU path (row_idx > 0), with O(1) dedup and ZERO CPU qsort! */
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

    AwzealBatchSampleCtrl ctrl;
    memset(&ctrl, 0, sizeof(ctrl));
    uint32_t lim = (n_recent > AWZEAL_SAMP_MAX_RECENT_B) ? AWZEAL_SAMP_MAX_RECENT_B : n_recent;
    ctrl.seed[row_idx]             = seed;
    ctrl.temperature[row_idx]      = temperature;
    ctrl.top_k[row_idx]            = top_k;
    ctrl.top_p[row_idx]            = top_p;
    ctrl.min_p[row_idx]            = min_p;
    ctrl.repeat_penalty[row_idx]   = repeat_penalty;
    ctrl.presence_penalty[row_idx] = presence_penalty;
    ctrl.do_sample[row_idx]        = 1u;
    if (recent_ids && lim > 0u) {
        ctrl.n_recent[row_idx] = lim;
        memcpy(ctrl.recent_ids[row_idx], recent_ids, (size_t)lim * sizeof(int32_t));
    }

    int32_t out_all[8];
    int rc = awzeal_cuda_batch_sample(row_idx + 1u, &ctrl, out_all);
    if (rc != 0) return rc;
    *out_token_id = out_all[row_idx];
    return 0;
}

#endif /* AWZEAL_BATCH_CU */
