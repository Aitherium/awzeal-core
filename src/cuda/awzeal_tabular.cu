/* awzeal_tabular.cu -- Plane 1 Native TensorRT 10.13 + CUDA Tabular Foundation
 * In-Context Learning Engine (TabPFN-class zero-training classification &
 * quantile regression for Finance, CRM, tax filing, Auto Ontology).
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWTB" v1):
 *   128-byte header (magic="AWTB", version=1, optional feature encoder +
 *                    required in-context transformer head offset/size pairs,
 *                    max_context_rows, max_query_rows, max_features,
 *                    max_classes, num_quantiles=3, domain/task flags,
 *                    quantile levels [p10, p50, p90], temperature, norm_eps)
 *   + Engine 0: encoder     (optional tabular feature encoder)
 *   + Engine 1: transformer (in-context cross-attention head:
 *                            x_ctx [1, N_ctx, F_max],
 *                            x_qry [1, N_qry, F_max],
 *                            y_ctx [1, N_ctx, D_out] -> out [1, N_qry, D_out])
 *
 * Pipeline in VRAM (ZERO host round-trips between norm, TRT, and post-pass):
 *   1. H2D copy raw tables x_ctx [N_ctx, F], x_qry [N_qry, F], y_ctx [N_ctx]
 *   2. CUDA k_tab_col_zscore_norm -> column-wise NaN-safe mean/std over
 *      context rows, NaN imputation to 0.0, z-score norm of context & query,
 *      zero-padding columns [F .. F_max-1]
 *   3. CUDA k_tab_encode_y_cls (one-hot logit encoding) OR
 *      k_tab_norm_encode_y_reg (NaN-safe target z-score + quantile anchors)
 *   4. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   5. (Optional) TRT encoder(d_x_ctx_norm, d_x_qry_norm)
 *   6. TRT in-context transformer(x_ctx, x_qry, y_ctx) -> d_raw_out
 *   7. CUDA k_tab_softmax_post (calibrated probabilities summing to 1.0,
 *      argmax predictions, confidence) OR
 *      k_tab_quantile_reg_post (monotonic p10 <= p50 <= p90 + target denorm)
 *   8. D2H copy outputs
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_tabular.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_tabular.so
 */

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <string>
#include <vector>

#define AWTB_MAGIC 0x42545741u /* "AWTB" little-endian */
#define AWTB_VERSION 1u
#define AWZEAL_TABULAR_ERR_PREEMPTED (-100)

#define AWTB_DOMAIN_GENERIC       0u
#define AWTB_DOMAIN_FINANCE        1u
#define AWTB_DOMAIN_CRM     2u
#define AWTB_DOMAIN_TAX   3u
#define AWTB_DOMAIN_AUTO_ONTOLOGY 4u

#define AWTB_TASK_CLASSIFICATION  0u
#define AWTB_TASK_REGRESSION      1u
#define AWTB_TASK_DUAL            2u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWTB v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealTabTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_tabular TRT ERR] %s\n", msg);
        }
    }
};

static AwzealTabTrtLogger g_tab_trt_logger;

struct AwtbHeaderV1 {
    uint32_t magic;              /* 0x42545741 ("AWTB") */
    uint32_t version;            /* 1 */
    uint64_t encoder_offset;     /* Engine 0: optional feature encoder */
    uint64_t encoder_size;
    uint64_t transformer_offset; /* Engine 1: required in-context transformer head */
    uint64_t transformer_size;
    uint32_t max_context_rows;   /* N_ctx_max */
    uint32_t max_query_rows;     /* N_qry_max */
    uint32_t max_features;       /* F_max */
    uint32_t max_classes;        /* K_max */
    uint32_t num_quantiles;      /* Q (3 for [p10, p50, p90]) */
    uint32_t domain_flags;       /* AWTB_DOMAIN_* */
    uint32_t task_flags;         /* AWTB_TASK_* */
    uint32_t flags;              /* bit 0: fp16 */
    float    q_levels[3];        /* {0.10f, 0.50f, 0.90f} */
    float    temperature;        /* default 1.0f */
    float    norm_eps;           /* default 1e-5f */
    uint8_t  reserved[36];
};

static_assert(sizeof(AwtbHeaderV1) == 128, "AwtbHeaderV1 must be 128 bytes");

struct TabCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwtbHeaderV1 hdr;

    int                          loaded;
    int                          has_encoder;
    int                          enc_is_fp16;
    int                          tr_is_fp16;
    uint32_t                     d_out; /* max(max_classes, num_quantiles) */
    const char                  *enc_in_name;
    const char                  *enc_out_name;
    const char                  *tr_xctx_name;
    const char                  *tr_xqry_name;
    const char                  *tr_yctx_name;
    const char                  *tr_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *enc_engine;
    nvinfer1::IExecutionContext *enc_ctx;
    nvinfer1::ICudaEngine       *tr_engine;
    nvinfer1::IExecutionContext *tr_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU scratch buffers (allocated once on load, freed on unload -> 0 MiB) */
    float   *d_x_ctx_raw;      /* [max_ctx, max_feat] */
    float   *d_x_qry_raw;      /* [max_qry, max_feat] */
    float   *d_x_ctx_norm;     /* [max_ctx, max_feat] */
    float   *d_x_qry_norm;     /* [max_qry, max_feat] */
    __half  *d_x_ctx_norm_f16; /* [max_ctx, max_feat] (if fp16) */
    __half  *d_x_qry_norm_f16; /* [max_qry, max_feat] (if fp16) */
    float   *d_enc_ctx;        /* [max_ctx, max_feat] (if has_encoder) */
    float   *d_enc_qry;        /* [max_qry, max_feat] (if has_encoder) */
    __half  *d_enc_ctx_f16;    /* [max_ctx, max_feat] (if has_encoder && fp16) */
    __half  *d_enc_qry_f16;    /* [max_qry, max_feat] (if has_encoder && fp16) */
    int32_t *d_y_cls_raw;      /* [max_ctx] */
    float   *d_y_reg_raw;      /* [max_ctx] */
    float   *d_y_ctx;          /* [max_ctx, d_out] */
    __half  *d_y_ctx_f16;      /* [max_ctx, d_out] (if fp16) */
    float   *d_raw_out;        /* [max_qry, d_out] */
    __half  *d_raw_out_f16;    /* [max_qry, d_out] (if fp16) */
    float   *d_probs;          /* [max_qry, max_classes] */
    int32_t *d_preds;          /* [max_qry] */
    float   *d_confidence;     /* [max_qry] */
    float   *d_reg_pred;       /* [max_qry] */
    float   *d_reg_quantiles;  /* [max_qry, 3] */
    float   *d_col_mean;       /* [max_feat] */
    float   *d_col_std;        /* [max_feat] */
    int32_t *d_col_nan_count;  /* [max_feat] */
    float   *d_y_mean;         /* [1] */
    float   *d_y_std;          /* [1] */
};

/* ============================================================================
 * 1. CUDA Kernels (Column NaN-Safe Z-Score, Target Encoding, Softmax, Quantiles)
 * ============================================================================ */

/* Column-wise NaN-safe z-score normalization in VRAM.
 * Grid: (max_features,), Block: (256,)
 * Computes per-column mean & std over finite values in x_ctx [n_ctx, n_feat],
 * imputes NaN/Inf to 0.0 in normalized space, applies context stats to both
 * x_ctx and x_qry, and zero-pads columns [n_feat .. max_features - 1].
 */
__global__ void k_tab_col_zscore_norm(
    const float *__restrict__ d_x_ctx_raw,      /* [n_ctx, n_feat] */
    const float *__restrict__ d_x_qry_raw,      /* [n_qry, n_feat] */
    float       *__restrict__ d_x_ctx_norm,     /* [n_ctx, max_feat] */
    float       *__restrict__ d_x_qry_norm,     /* [n_qry, max_feat] */
    __half      *__restrict__ d_x_ctx_norm_f16, /* optional [n_ctx, max_feat] */
    __half      *__restrict__ d_x_qry_norm_f16, /* optional [n_qry, max_feat] */
    float       *__restrict__ d_col_mean,       /* [max_feat] */
    float       *__restrict__ d_col_std,        /* [max_feat] */
    int32_t     *__restrict__ d_col_nan_count,  /* [max_feat] */
    int          n_ctx,
    int          n_qry,
    int          n_feat,
    int          max_feat,
    float        eps
) {
    int f = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    if (f >= n_feat) {
        if (tid == 0) {
            d_col_mean[f] = 0.0f;
            d_col_std[f] = 1.0f;
            d_col_nan_count[f] = 0;
        }
        for (int r = tid; r < n_ctx; r += bdim) {
            size_t off = (size_t)r * (size_t)max_feat + (size_t)f;
            d_x_ctx_norm[off] = 0.0f;
            if (d_x_ctx_norm_f16) d_x_ctx_norm_f16[off] = __float2half(0.0f);
        }
        for (int r = tid; r < n_qry; r += bdim) {
            size_t off = (size_t)r * (size_t)max_feat + (size_t)f;
            d_x_qry_norm[off] = 0.0f;
            if (d_x_qry_norm_f16) d_x_qry_norm_f16[off] = __float2half(0.0f);
        }
        return;
    }

    __shared__ float   s_sum[256];
    __shared__ float   s_sq[256];
    __shared__ int32_t s_cnt[256];

    float   lsum = 0.0f;
    float   lsq  = 0.0f;
    int32_t lcnt = 0;

    for (int r = tid; r < n_ctx; r += bdim) {
        float v = d_x_ctx_raw[(size_t)r * (size_t)n_feat + (size_t)f];
        if (isfinite(v)) {
            lsum += v;
            lsq  += v * v;
            lcnt += 1;
        }
    }

    s_sum[tid] = lsum;
    s_sq[tid]  = lsq;
    s_cnt[tid] = lcnt;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid]  += s_sq[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }

    int32_t valid_cnt = s_cnt[0];
    float mu = (valid_cnt > 0) ? (s_sum[0] / (float)valid_cnt) : 0.0f;
    float var = (valid_cnt > 0) ? fmaxf(s_sq[0] / (float)valid_cnt - mu * mu, 0.0f) : 1.0f;
    float sigma = sqrtf(var + eps);
    float inv_sig = 1.0f / sigma;

    if (tid == 0) {
        d_col_mean[f]      = mu;
        d_col_std[f]       = sigma;
        d_col_nan_count[f] = n_ctx - valid_cnt;
    }

    /* Normalize context rows (NaN -> 0.0 after mean imputation) */
    for (int r = tid; r < n_ctx; r += bdim) {
        float v = d_x_ctx_raw[(size_t)r * (size_t)n_feat + (size_t)f];
        float zn = 0.0f;
        if (isfinite(v)) {
            zn = (v - mu) * inv_sig;
            zn = fminf(fmaxf(zn, -10.0f), 10.0f);
        }
        size_t off = (size_t)r * (size_t)max_feat + (size_t)f;
        d_x_ctx_norm[off] = zn;
        if (d_x_ctx_norm_f16) d_x_ctx_norm_f16[off] = __float2half(zn);
    }

    /* Normalize query rows using context column stats (NaN -> 0.0) */
    for (int r = tid; r < n_qry; r += bdim) {
        float v = d_x_qry_raw[(size_t)r * (size_t)n_feat + (size_t)f];
        float zn = 0.0f;
        if (isfinite(v)) {
            zn = (v - mu) * inv_sig;
            zn = fminf(fmaxf(zn, -10.0f), 10.0f);
        }
        size_t off = (size_t)r * (size_t)max_feat + (size_t)f;
        d_x_qry_norm[off] = zn;
        if (d_x_qry_norm_f16) d_x_qry_norm_f16[off] = __float2half(zn);
    }
}

/* Encode integer context class labels into scaled one-hot matrix [n_ctx, d_out]. */
__global__ void k_tab_encode_y_cls(
    const int32_t *__restrict__ d_y_cls_raw, /* [n_ctx] */
    float         *__restrict__ d_y_ctx,     /* [n_ctx, d_out] */
    __half        *__restrict__ d_y_ctx_f16, /* optional [n_ctx, d_out] */
    int            n_ctx,
    int            n_classes,
    int            d_out,
    float          logit_scale
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)n_ctx * (size_t)d_out;
    if (idx >= total) return;

    int r = (int)(idx / (size_t)d_out);
    int k = (int)(idx % (size_t)d_out);
    int32_t lbl = d_y_cls_raw[r];

    float val = (lbl >= 0 && lbl < n_classes && k == lbl) ? logit_scale : 0.0f;
    d_y_ctx[idx] = val;
    if (d_y_ctx_f16) d_y_ctx_f16[idx] = __float2half(val);
}

/* NaN-safe target z-score normalization + quantile anchor encoding [n_ctx, d_out].
 * Grid: (1,), Block: (256,)
 */
__global__ void k_tab_norm_encode_y_reg(
    const float *__restrict__ d_y_reg_raw, /* [n_ctx] */
    float       *__restrict__ d_y_ctx,     /* [n_ctx, d_out] */
    __half      *__restrict__ d_y_ctx_f16, /* optional [n_ctx, d_out] */
    float       *__restrict__ d_y_mean,    /* [1] */
    float       *__restrict__ d_y_std,     /* [1] */
    int          n_ctx,
    int          d_out,
    float        eps
) {
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    __shared__ float   s_sum[256];
    __shared__ float   s_sq[256];
    __shared__ int32_t s_cnt[256];

    float   lsum = 0.0f;
    float   lsq  = 0.0f;
    int32_t lcnt = 0;

    for (int r = tid; r < n_ctx; r += bdim) {
        float v = d_y_reg_raw[r];
        if (isfinite(v)) {
            lsum += v;
            lsq  += v * v;
            lcnt += 1;
        }
    }

    s_sum[tid] = lsum;
    s_sq[tid]  = lsq;
    s_cnt[tid] = lcnt;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid]  += s_sq[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }

    int32_t valid_cnt = s_cnt[0];
    float mu = (valid_cnt > 0) ? (s_sum[0] / (float)valid_cnt) : 0.0f;
    float var = (valid_cnt > 0) ? fmaxf(s_sq[0] / (float)valid_cnt - mu * mu, 0.0f) : 1.0f;
    float sigma = sqrtf(var + eps);
    float inv_sig = 1.0f / sigma;

    if (tid == 0) {
        d_y_mean[0] = mu;
        d_y_std[0]  = sigma;
    }

    for (int r = tid; r < n_ctx; r += bdim) {
        float v = d_y_reg_raw[r];
        float yn = isfinite(v) ? ((v - mu) * inv_sig) : 0.0f;
        size_t base = (size_t)r * (size_t)d_out;
        for (int k = 0; k < d_out; k++) {
            float enc = 0.0f;
            if (k == 0) enc = yn - 0.65f;      /* p10 anchor */
            else if (k == 1) enc = yn;         /* p50 anchor */
            else if (k == 2) enc = yn + 0.65f; /* p90 anchor */
            d_y_ctx[base + (size_t)k] = enc;
            if (d_y_ctx_f16) d_y_ctx_f16[base + (size_t)k] = __float2half(enc);
        }
    }
}

/* Numerically stable temperature-scaled softmax post-pass in VRAM.
 * Produces calibrated class probabilities summing to 1.0, argmax class, and
 * top-1 confidence for each query row.
 */
__global__ void k_tab_softmax_post(
    const float  *__restrict__ d_raw_f32,   /* non-null if FP32 [n_qry, d_out] */
    const __half *__restrict__ d_raw_f16,   /* non-null if FP16 [n_qry, d_out] */
    float        *__restrict__ d_probs,     /* [n_qry, n_classes] */
    int32_t      *__restrict__ d_preds,     /* [n_qry] */
    float        *__restrict__ d_conf,      /* [n_qry] */
    int           n_qry,
    int           n_classes,
    int           d_out,
    float         inv_temp
) {
    int q = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (q >= n_qry) return;

    size_t src_base = (size_t)q * (size_t)d_out;
    size_t dst_base = (size_t)q * (size_t)n_classes;

    float max_val = -1e30f;
    int   best_k  = 0;

    for (int k = 0; k < n_classes; k++) {
        float v = d_raw_f16 ? __half2float(d_raw_f16[src_base + (size_t)k])
                            : d_raw_f32[src_base + (size_t)k];
        if (!isfinite(v)) v = 0.0f;
        v *= inv_temp;
        if (v > max_val) {
            max_val = v;
            best_k = k;
        }
    }

    float sum_exp = 0.0f;
    for (int k = 0; k < n_classes; k++) {
        float v = d_raw_f16 ? __half2float(d_raw_f16[src_base + (size_t)k])
                            : d_raw_f32[src_base + (size_t)k];
        if (!isfinite(v)) v = 0.0f;
        float e = expf(v * inv_temp - max_val);
        d_probs[dst_base + (size_t)k] = e;
        sum_exp += e;
    }

    float inv_sum = (sum_exp > 0.0f && isfinite(sum_exp)) ? (1.0f / sum_exp) : (1.0f / (float)n_classes);
    float best_p = 0.0f;
    for (int k = 0; k < n_classes; k++) {
        float p = d_probs[dst_base + (size_t)k] * inv_sum;
        d_probs[dst_base + (size_t)k] = p;
        if (k == best_k) best_p = p;
    }

    d_preds[q] = (int32_t)best_k;
    d_conf[q]  = best_p;
}

/* Quantile regression post-pass in VRAM: strict monotonicity (p10 <= p50 <= p90)
 * + denormalization back to physical target units.
 */
__global__ void k_tab_quantile_reg_post(
    const float  *__restrict__ d_raw_f32,       /* non-null if FP32 [n_qry, d_out] */
    const __half *__restrict__ d_raw_f16,       /* non-null if FP16 [n_qry, d_out] */
    const float  *__restrict__ d_y_mean,        /* [1] */
    const float  *__restrict__ d_y_std,         /* [1] */
    float        *__restrict__ d_reg_pred,      /* [n_qry] */
    float        *__restrict__ d_reg_quantiles, /* [n_qry, 3] */
    int           n_qry,
    int           d_out
) {
    int q = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (q >= n_qry) return;

    size_t src_base = (size_t)q * (size_t)d_out;
    float q0, q1, q2;
    if (d_raw_f16) {
        q0 = __half2float(d_raw_f16[src_base + 0u]);
        q1 = __half2float(d_raw_f16[src_base + 1u]);
        q2 = __half2float(d_raw_f16[src_base + 2u]);
    } else {
        q0 = d_raw_f32[src_base + 0u];
        q1 = d_raw_f32[src_base + 1u];
        q2 = d_raw_f32[src_base + 2u];
    }

    if (!isfinite(q0)) q0 = 0.0f;
    if (!isfinite(q1)) q1 = 0.0f;
    if (!isfinite(q2)) q2 = 0.0f;

    /* 3-element sorting network guarantees p10 <= p50 <= p90 strictly */
    if (q0 > q1) { float tmp = q0; q0 = q1; q1 = tmp; }
    if (q1 > q2) { float tmp = q1; q1 = q2; q2 = tmp; }
    if (q0 > q1) { float tmp = q0; q0 = q1; q1 = tmp; }

    float mu  = d_y_mean[0];
    float sig = d_y_std[0];

    float p10 = q0 * sig + mu;
    float p50 = q1 * sig + mu;
    float p90 = q2 * sig + mu;

    size_t dst_base = (size_t)q * 3u;
    d_reg_quantiles[dst_base + 0u] = p10;
    d_reg_quantiles[dst_base + 1u] = p50;
    d_reg_quantiles[dst_base + 2u] = p90;
    d_reg_pred[q] = p50;
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int tab_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *tab_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred,
    int                    fallback_idx
) {
    if (!eng) return nullptr;
    if (preferred && tab_engine_has_tensor(eng, preferred) &&
        eng->getTensorIOMode(preferred) == mode) {
        return preferred;
    }
    int n = eng->getNbIOTensors();
    int seen = 0;
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && eng->getTensorIOMode(tn) == mode) {
            if (seen == fallback_idx) return tn;
            seen++;
        }
    }
    return nullptr;
}

static int tab_maybe_set_shape(
    nvinfer1::ICudaEngine       *eng,
    nvinfer1::IExecutionContext *ectx,
    const char                  *name,
    const nvinfer1::Dims        &dims
) {
    nvinfer1::Dims cur = eng->getTensorShape(name);
    int is_dyn = 0;
    for (int i = 0; i < cur.nbDims; i++) {
        if (cur.d[i] < 0) { is_dyn = 1; break; }
    }
    if (!is_dyn) return 1;
    return ectx->setInputShape(name, dims) ? 1 : 0;
}

static inline int tab_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void tab_free_gpu(TabCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_x_ctx_raw)      { cudaFree(ctx->d_x_ctx_raw);      ctx->d_x_ctx_raw = nullptr; }
    if (ctx->d_x_qry_raw)      { cudaFree(ctx->d_x_qry_raw);      ctx->d_x_qry_raw = nullptr; }
    if (ctx->d_x_ctx_norm)     { cudaFree(ctx->d_x_ctx_norm);     ctx->d_x_ctx_norm = nullptr; }
    if (ctx->d_x_qry_norm)     { cudaFree(ctx->d_x_qry_norm);     ctx->d_x_qry_norm = nullptr; }
    if (ctx->d_x_ctx_norm_f16) { cudaFree(ctx->d_x_ctx_norm_f16); ctx->d_x_ctx_norm_f16 = nullptr; }
    if (ctx->d_x_qry_norm_f16) { cudaFree(ctx->d_x_qry_norm_f16); ctx->d_x_qry_norm_f16 = nullptr; }
    if (ctx->d_enc_ctx)        { cudaFree(ctx->d_enc_ctx);        ctx->d_enc_ctx = nullptr; }
    if (ctx->d_enc_qry)        { cudaFree(ctx->d_enc_qry);        ctx->d_enc_qry = nullptr; }
    if (ctx->d_enc_ctx_f16)    { cudaFree(ctx->d_enc_ctx_f16);    ctx->d_enc_ctx_f16 = nullptr; }
    if (ctx->d_enc_qry_f16)    { cudaFree(ctx->d_enc_qry_f16);    ctx->d_enc_qry_f16 = nullptr; }
    if (ctx->d_y_cls_raw)      { cudaFree(ctx->d_y_cls_raw);      ctx->d_y_cls_raw = nullptr; }
    if (ctx->d_y_reg_raw)      { cudaFree(ctx->d_y_reg_raw);      ctx->d_y_reg_raw = nullptr; }
    if (ctx->d_y_ctx)          { cudaFree(ctx->d_y_ctx);          ctx->d_y_ctx = nullptr; }
    if (ctx->d_y_ctx_f16)      { cudaFree(ctx->d_y_ctx_f16);      ctx->d_y_ctx_f16 = nullptr; }
    if (ctx->d_raw_out)        { cudaFree(ctx->d_raw_out);        ctx->d_raw_out = nullptr; }
    if (ctx->d_raw_out_f16)    { cudaFree(ctx->d_raw_out_f16);    ctx->d_raw_out_f16 = nullptr; }
    if (ctx->d_probs)          { cudaFree(ctx->d_probs);          ctx->d_probs = nullptr; }
    if (ctx->d_preds)          { cudaFree(ctx->d_preds);          ctx->d_preds = nullptr; }
    if (ctx->d_confidence)     { cudaFree(ctx->d_confidence);     ctx->d_confidence = nullptr; }
    if (ctx->d_reg_pred)       { cudaFree(ctx->d_reg_pred);       ctx->d_reg_pred = nullptr; }
    if (ctx->d_reg_quantiles)  { cudaFree(ctx->d_reg_quantiles);  ctx->d_reg_quantiles = nullptr; }
    if (ctx->d_col_mean)       { cudaFree(ctx->d_col_mean);       ctx->d_col_mean = nullptr; }
    if (ctx->d_col_std)        { cudaFree(ctx->d_col_std);        ctx->d_col_std = nullptr; }
    if (ctx->d_col_nan_count)  { cudaFree(ctx->d_col_nan_count);  ctx->d_col_nan_count = nullptr; }
    if (ctx->d_y_mean)         { cudaFree(ctx->d_y_mean);         ctx->d_y_mean = nullptr; }
    if (ctx->d_y_std)          { cudaFree(ctx->d_y_std);          ctx->d_y_std = nullptr; }

    delete ctx->tr_ctx;     ctx->tr_ctx = nullptr;
    delete ctx->tr_engine;  ctx->tr_engine = nullptr;
    delete ctx->enc_ctx;    ctx->enc_ctx = nullptr;
    delete ctx->enc_engine; ctx->enc_engine = nullptr;
    delete ctx->runtime;    ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int tab_load_gpu(TabCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_tab_trt_logger);
    if (!ctx->runtime) {
        tab_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: optional feature encoder */
    ctx->has_encoder = 0;
    ctx->enc_is_fp16 = 0;
    if (ctx->hdr.encoder_size > 0) {
        ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.encoder_offset, (size_t)ctx->hdr.encoder_size
        );
        if (!ctx->enc_engine) { tab_free_gpu(ctx); return -5; }
        ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
        if (!ctx->enc_ctx) { tab_free_gpu(ctx); return -6; }
        ctx->enc_in_name  = tab_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "x", 0);
        ctx->enc_out_name = tab_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT, "feat", 0);
        if (!ctx->enc_in_name || !ctx->enc_out_name) { tab_free_gpu(ctx); return -7; }
        ctx->enc_is_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_encoder = 1;
    }

    /* Engine 1: required in-context transformer head */
    ctx->tr_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.transformer_offset, (size_t)ctx->hdr.transformer_size
    );
    if (!ctx->tr_engine) { tab_free_gpu(ctx); return -8; }
    ctx->tr_ctx = ctx->tr_engine->createExecutionContext();
    if (!ctx->tr_ctx) { tab_free_gpu(ctx); return -9; }
    ctx->tr_xctx_name = tab_find_io_tensor(ctx->tr_engine, nvinfer1::TensorIOMode::kINPUT, "x_ctx", 0);
    ctx->tr_xqry_name = tab_find_io_tensor(ctx->tr_engine, nvinfer1::TensorIOMode::kINPUT, "x_qry", 1);
    ctx->tr_yctx_name = tab_find_io_tensor(ctx->tr_engine, nvinfer1::TensorIOMode::kINPUT, "y_ctx", 2);
    ctx->tr_out_name  = tab_find_io_tensor(ctx->tr_engine, nvinfer1::TensorIOMode::kOUTPUT, "out", 0);
    if (!ctx->tr_xctx_name || !ctx->tr_xqry_name || !ctx->tr_yctx_name || !ctx->tr_out_name) {
        tab_free_gpu(ctx);
        return -10;
    }
    ctx->tr_is_fp16 = (ctx->tr_engine->getTensorDataType(ctx->tr_xctx_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t N_ctx = (size_t)ctx->hdr.max_context_rows;
    size_t N_qry = (size_t)ctx->hdr.max_query_rows;
    size_t F_max = (size_t)ctx->hdr.max_features;
    size_t K_max = (size_t)ctx->hdr.max_classes;
    size_t Q_num = (size_t)ctx->hdr.num_quantiles;
    size_t D_out = (K_max > Q_num) ? K_max : Q_num;
    ctx->d_out = (uint32_t)D_out;

    size_t ctx_f32 = N_ctx * F_max * sizeof(float);
    size_t qry_f32 = N_qry * F_max * sizeof(float);
    size_t ctx_f16 = N_ctx * F_max * sizeof(__half);
    size_t qry_f16 = N_qry * F_max * sizeof(__half);
    size_t yctx_f32 = N_ctx * D_out * sizeof(float);
    size_t yctx_f16 = N_ctx * D_out * sizeof(__half);
    size_t out_f32  = N_qry * D_out * sizeof(float);
    size_t out_f16  = N_qry * D_out * sizeof(__half);
    size_t prob_f32 = N_qry * K_max * sizeof(float);
    size_t qreg_f32 = N_qry * Q_num * sizeof(float);

    if (cudaMalloc(&ctx->d_x_ctx_raw, ctx_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_x_qry_raw, qry_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_x_ctx_norm, ctx_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_x_qry_norm, qry_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_y_cls_raw, N_ctx * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_y_reg_raw, N_ctx * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_y_ctx, yctx_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_raw_out, out_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_probs, prob_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_preds, N_qry * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_confidence, N_qry * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_reg_pred, N_qry * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_reg_quantiles, qreg_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_col_mean, F_max * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_col_std, F_max * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_col_nan_count, F_max * sizeof(int32_t)) != cudaSuccess ||
        cudaMalloc(&ctx->d_y_mean, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_y_std, sizeof(float)) != cudaSuccess) {
        tab_free_gpu(ctx);
        return -11;
    }

    size_t scratch = 2u * ctx_f32 + 2u * qry_f32 + N_ctx * (sizeof(int32_t) + sizeof(float))
                   + yctx_f32 + out_f32 + prob_f32 + qreg_f32
                   + N_qry * (sizeof(int32_t) + 2u * sizeof(float))
                   + F_max * (2u * sizeof(float) + sizeof(int32_t))
                   + 2u * sizeof(float);

    if (ctx->tr_is_fp16 || ctx->enc_is_fp16) {
        if (cudaMalloc(&ctx->d_x_ctx_norm_f16, ctx_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_x_qry_norm_f16, qry_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_y_ctx_f16, yctx_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_raw_out_f16, out_f16) != cudaSuccess) {
            tab_free_gpu(ctx);
            return -12;
        }
        scratch += ctx_f16 + qry_f16 + yctx_f16 + out_f16;
    }

    if (ctx->has_encoder) {
        if (cudaMalloc(&ctx->d_enc_ctx, ctx_f32) != cudaSuccess ||
            cudaMalloc(&ctx->d_enc_qry, qry_f32) != cudaSuccess) {
            tab_free_gpu(ctx);
            return -13;
        }
        scratch += ctx_f32 + qry_f32;
        if (ctx->enc_is_fp16 || ctx->tr_is_fp16) {
            if (cudaMalloc(&ctx->d_enc_ctx_f16, ctx_f16) != cudaSuccess ||
                cudaMalloc(&ctx->d_enc_qry_f16, qry_f16) != cudaSuccess) {
                tab_free_gpu(ctx);
                return -14;
            }
            scratch += ctx_f16 + qry_f16;
        }
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->enc_engine ? (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.encoder_size : 0u)
               + (size_t)ctx->tr_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.transformer_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

static int tab_run_trt_head(
    TabCtx *ctx,
    int     n_ctx,
    int     n_qry,
    int    *preempt_flag
) {
    int F_max = (int)ctx->hdr.max_features;
    int D_out = (int)ctx->d_out;

    nvinfer1::Dims ctx_dims{3, {1, (int64_t)n_ctx, (int64_t)F_max}};
    nvinfer1::Dims qry_dims{3, {1, (int64_t)n_qry, (int64_t)F_max}};
    nvinfer1::Dims y_dims{3, {1, (int64_t)n_ctx, (int64_t)D_out}};

    void *tr_xctx = ctx->tr_is_fp16 ? (void *)ctx->d_x_ctx_norm_f16 : (void *)ctx->d_x_ctx_norm;
    void *tr_xqry = ctx->tr_is_fp16 ? (void *)ctx->d_x_qry_norm_f16 : (void *)ctx->d_x_qry_norm;

    /* Optional feature encoder applied to context then query rows */
    if (ctx->has_encoder) {
        if (!tab_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, ctx_dims)) return -6;
        void *e_in  = ctx->enc_is_fp16 ? (void *)ctx->d_x_ctx_norm_f16 : (void *)ctx->d_x_ctx_norm;
        void *e_out = ctx->enc_is_fp16 ? (void *)ctx->d_enc_ctx_f16 : (void *)ctx->d_enc_ctx;
        ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, e_in);
        ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, e_out);
        if (!ctx->enc_ctx->enqueueV3(ctx->stream)) return -7;
        tr_xctx = e_out;

        if (tab_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_TABULAR_ERR_PREEMPTED;
        }

        if (!tab_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, qry_dims)) return -6;
        e_in  = ctx->enc_is_fp16 ? (void *)ctx->d_x_qry_norm_f16 : (void *)ctx->d_x_qry_norm;
        e_out = ctx->enc_is_fp16 ? (void *)ctx->d_enc_qry_f16 : (void *)ctx->d_enc_qry;
        ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, e_in);
        ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, e_out);
        if (!ctx->enc_ctx->enqueueV3(ctx->stream)) return -7;
        tr_xqry = e_out;

        if (tab_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_TABULAR_ERR_PREEMPTED;
        }
    }

    if (!tab_maybe_set_shape(ctx->tr_engine, ctx->tr_ctx, ctx->tr_xctx_name, ctx_dims) ||
        !tab_maybe_set_shape(ctx->tr_engine, ctx->tr_ctx, ctx->tr_xqry_name, qry_dims) ||
        !tab_maybe_set_shape(ctx->tr_engine, ctx->tr_ctx, ctx->tr_yctx_name, y_dims)) {
        return -8;
    }

    void *tr_yctx = ctx->tr_is_fp16 ? (void *)ctx->d_y_ctx_f16 : (void *)ctx->d_y_ctx;
    void *tr_out  = ctx->tr_is_fp16 ? (void *)ctx->d_raw_out_f16 : (void *)ctx->d_raw_out;

    ctx->tr_ctx->setTensorAddress(ctx->tr_xctx_name, tr_xctx);
    ctx->tr_ctx->setTensorAddress(ctx->tr_xqry_name, tr_xqry);
    ctx->tr_ctx->setTensorAddress(ctx->tr_yctx_name, tr_yctx);
    ctx->tr_ctx->setTensorAddress(ctx->tr_out_name, tr_out);

    if (!ctx->tr_ctx->enqueueV3(ctx->stream)) {
        return -9;
    }
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_tabular_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwtbHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwtbHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwtbHeaderV1));
    if (hdr.magic != AWTB_MAGIC || hdr.version != AWTB_VERSION ||
        hdr.transformer_size == 0 ||
        hdr.transformer_offset + hdr.transformer_size > fsz ||
        (hdr.encoder_size > 0 && hdr.encoder_offset + hdr.encoder_size > fsz) ||
        hdr.max_context_rows == 0 || hdr.max_query_rows == 0 ||
        hdr.max_features == 0 || hdr.max_classes < 2 || hdr.num_quantiles != 3) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    TabCtx *ctx = (TabCtx *)calloc(1, sizeof(TabCtx));
    if (!ctx) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    ctx->fd        = fd;
    ctx->device_id = (device_id >= 0) ? device_id : 0;
    ctx->mmap_base = base;
    ctx->mmap_size = fsz;
    ctx->hdr       = hdr;

    if (tab_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_tabular_reload(void *handle) {
    if (!handle) return -1;
    return tab_load_gpu((TabCtx *)handle);
}

extern "C" int awzeal_tabular_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((TabCtx *)handle)->loaded;
}

extern "C" size_t awzeal_tabular_vram_bytes(void *handle) {
    if (!handle) return 0;
    TabCtx *ctx = (TabCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_tabular_get_dims(
    void  *handle,
    int   *out_max_ctx,
    int   *out_max_qry,
    int   *out_max_feat,
    int   *out_max_classes,
    int   *out_num_quantiles,
    int   *out_domain_flags,
    float *out_temperature
) {
    if (!handle) return -1;
    TabCtx *ctx = (TabCtx *)handle;
    if (out_max_ctx)       *out_max_ctx       = (int)ctx->hdr.max_context_rows;
    if (out_max_qry)       *out_max_qry       = (int)ctx->hdr.max_query_rows;
    if (out_max_feat)      *out_max_feat      = (int)ctx->hdr.max_features;
    if (out_max_classes)   *out_max_classes   = (int)ctx->hdr.max_classes;
    if (out_num_quantiles) *out_num_quantiles = (int)ctx->hdr.num_quantiles;
    if (out_domain_flags)  *out_domain_flags  = (int)ctx->hdr.domain_flags;
    if (out_temperature)   *out_temperature   = ctx->hdr.temperature > 0.0f ? ctx->hdr.temperature : 1.0f;
    return 0;
}

extern "C" void awzeal_tabular_unload(void *handle) {
    if (!handle) return;
    tab_free_gpu((TabCtx *)handle);
}

extern "C" void awzeal_tabular_close(void *handle) {
    if (!handle) return;
    TabCtx *ctx = (TabCtx *)handle;
    tab_free_gpu(ctx);
    if (ctx->mmap_base) {
        munmap(ctx->mmap_base, ctx->mmap_size);
        ctx->mmap_base = nullptr;
    }
    if (ctx->fd >= 0) {
        close(ctx->fd);
        ctx->fd = -1;
    }
    free(ctx);
}

/* Zero-training in-context classification in VRAM:
 * NaN-safe z-score norm -> one-hot target encode -> TRT in-context transformer
 * -> temperature-scaled softmax probabilities (sum == 1.0) + argmax + confidence.
 */
extern "C" int awzeal_tabular_classify(
    void          *handle,
    const float   *x_ctx,
    const int32_t *y_ctx,
    int            n_ctx,
    const float   *x_qry,
    int            n_qry,
    int            n_features,
    int            n_classes,
    float          temperature,
    int           *preempt_flag,
    float         *out_probs,
    int32_t       *out_preds,
    float         *out_confidence,
    float         *out_col_mean,
    float         *out_col_std,
    int32_t       *out_col_nan_count
) {
    if (!handle || !x_ctx || !y_ctx || !x_qry || !out_probs) return -1;
    TabCtx *ctx = (TabCtx *)handle;
    if (!ctx->loaded) {
        if (tab_load_gpu(ctx) != 0) return -2;
    }

    if (n_ctx <= 0 || n_ctx > (int)ctx->hdr.max_context_rows ||
        n_qry <= 0 || n_qry > (int)ctx->hdr.max_query_rows ||
        n_features <= 0 || n_features > (int)ctx->hdr.max_features ||
        n_classes < 2 || n_classes > (int)ctx->hdr.max_classes) {
        return -3;
    }

    if (tab_check_preempt(preempt_flag)) {
        return AWZEAL_TABULAR_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float eps = ctx->hdr.norm_eps > 0.0f ? ctx->hdr.norm_eps : 1e-5f;
    float temp = (temperature > 0.0f)
                     ? temperature
                     : (ctx->hdr.temperature > 0.0f ? ctx->hdr.temperature : 1.0f);
    float inv_temp = 1.0f / fmaxf(temp, 1e-4f);

    size_t xctx_bytes = (size_t)n_ctx * (size_t)n_features * sizeof(float);
    size_t xqry_bytes = (size_t)n_qry * (size_t)n_features * sizeof(float);
    size_t yctx_bytes = (size_t)n_ctx * sizeof(int32_t);

    if (cudaMemcpyAsync(ctx->d_x_ctx_raw, x_ctx, xctx_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_x_qry_raw, x_qry, xqry_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_y_cls_raw, y_ctx, yctx_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    int use_f16 = (ctx->tr_is_fp16 || ctx->enc_is_fp16) ? 1 : 0;

    /* 1. Column-wise NaN-safe z-score norm over context + query */
    k_tab_col_zscore_norm<<<(int)ctx->hdr.max_features, 256, 0, ctx->stream>>>(
        ctx->d_x_ctx_raw,
        ctx->d_x_qry_raw,
        ctx->d_x_ctx_norm,
        ctx->d_x_qry_norm,
        use_f16 ? ctx->d_x_ctx_norm_f16 : nullptr,
        use_f16 ? ctx->d_x_qry_norm_f16 : nullptr,
        ctx->d_col_mean,
        ctx->d_col_std,
        ctx->d_col_nan_count,
        n_ctx,
        n_qry,
        n_features,
        (int)ctx->hdr.max_features,
        eps
    );

    /* 2. Encode context labels into scaled one-hot target matrix */
    size_t total_y = (size_t)n_ctx * (size_t)ctx->d_out;
    int y_blocks = (int)((total_y + 255u) / 256u);
    k_tab_encode_y_cls<<<y_blocks, 256, 0, ctx->stream>>>(
        ctx->d_y_cls_raw,
        ctx->d_y_ctx,
        use_f16 ? ctx->d_y_ctx_f16 : nullptr,
        n_ctx,
        n_classes,
        (int)ctx->d_out,
        4.0f
    );

    if (tab_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_TABULAR_ERR_PREEMPTED;
    }

    /* 3. TRT in-context transformer head */
    int tr_rc = tab_run_trt_head(ctx, n_ctx, n_qry, preempt_flag);
    if (tr_rc != 0) return tr_rc;

    /* 4. CUDA temperature-scaled softmax post-pass */
    int q_blocks = (n_qry + 255) / 256;
    k_tab_softmax_post<<<q_blocks, 256, 0, ctx->stream>>>(
        ctx->tr_is_fp16 ? nullptr : ctx->d_raw_out,
        ctx->tr_is_fp16 ? ctx->d_raw_out_f16 : nullptr,
        ctx->d_probs,
        ctx->d_preds,
        ctx->d_confidence,
        n_qry,
        n_classes,
        (int)ctx->d_out,
        inv_temp
    );

    /* 5. D2H copies */
    if (cudaMemcpyAsync(out_probs, ctx->d_probs, (size_t)n_qry * (size_t)n_classes * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (out_preds) {
        if (cudaMemcpyAsync(out_preds, ctx->d_preds, (size_t)n_qry * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -11;
        }
    }
    if (out_confidence) {
        if (cudaMemcpyAsync(out_confidence, ctx->d_confidence, (size_t)n_qry * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    if (out_col_mean) {
        if (cudaMemcpyAsync(out_col_mean, ctx->d_col_mean, (size_t)n_features * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }
    if (out_col_std) {
        if (cudaMemcpyAsync(out_col_std, ctx->d_col_std, (size_t)n_features * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -14;
        }
    }
    if (out_col_nan_count) {
        if (cudaMemcpyAsync(out_col_nan_count, ctx->d_col_nan_count, (size_t)n_features * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -15;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -16;
    }

    if (tab_check_preempt(preempt_flag)) {
        return AWZEAL_TABULAR_ERR_PREEMPTED;
    }

    return 0;
}

/* Zero-training in-context quantile regression in VRAM:
 * NaN-safe z-score norm -> target z-score + quantile anchor encode ->
 * TRT in-context transformer -> monotonic [p10 <= p50 <= p90] + target denorm.
 */
extern "C" int awzeal_tabular_regress(
    void        *handle,
    const float *x_ctx,
    const float *y_ctx,
    int          n_ctx,
    const float *x_qry,
    int          n_qry,
    int          n_features,
    int         *preempt_flag,
    float       *out_pred,
    float       *out_quantiles,
    float       *out_y_mean,
    float       *out_y_std,
    float       *out_col_mean,
    float       *out_col_std,
    int32_t     *out_col_nan_count
) {
    if (!handle || !x_ctx || !y_ctx || !x_qry || !out_pred || !out_quantiles) return -1;
    TabCtx *ctx = (TabCtx *)handle;
    if (!ctx->loaded) {
        if (tab_load_gpu(ctx) != 0) return -2;
    }

    if (n_ctx <= 0 || n_ctx > (int)ctx->hdr.max_context_rows ||
        n_qry <= 0 || n_qry > (int)ctx->hdr.max_query_rows ||
        n_features <= 0 || n_features > (int)ctx->hdr.max_features) {
        return -3;
    }

    if (tab_check_preempt(preempt_flag)) {
        return AWZEAL_TABULAR_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float eps = ctx->hdr.norm_eps > 0.0f ? ctx->hdr.norm_eps : 1e-5f;

    size_t xctx_bytes = (size_t)n_ctx * (size_t)n_features * sizeof(float);
    size_t xqry_bytes = (size_t)n_qry * (size_t)n_features * sizeof(float);
    size_t yctx_bytes = (size_t)n_ctx * sizeof(float);

    if (cudaMemcpyAsync(ctx->d_x_ctx_raw, x_ctx, xctx_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_x_qry_raw, x_qry, xqry_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_y_reg_raw, y_ctx, yctx_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    int use_f16 = (ctx->tr_is_fp16 || ctx->enc_is_fp16) ? 1 : 0;

    /* 1. Column-wise NaN-safe z-score norm over context + query */
    k_tab_col_zscore_norm<<<(int)ctx->hdr.max_features, 256, 0, ctx->stream>>>(
        ctx->d_x_ctx_raw,
        ctx->d_x_qry_raw,
        ctx->d_x_ctx_norm,
        ctx->d_x_qry_norm,
        use_f16 ? ctx->d_x_ctx_norm_f16 : nullptr,
        use_f16 ? ctx->d_x_qry_norm_f16 : nullptr,
        ctx->d_col_mean,
        ctx->d_col_std,
        ctx->d_col_nan_count,
        n_ctx,
        n_qry,
        n_features,
        (int)ctx->hdr.max_features,
        eps
    );

    /* 2. Target NaN-safe z-score norm + quantile anchor encoding */
    k_tab_norm_encode_y_reg<<<1, 256, 0, ctx->stream>>>(
        ctx->d_y_reg_raw,
        ctx->d_y_ctx,
        use_f16 ? ctx->d_y_ctx_f16 : nullptr,
        ctx->d_y_mean,
        ctx->d_y_std,
        n_ctx,
        (int)ctx->d_out,
        eps
    );

    if (tab_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_TABULAR_ERR_PREEMPTED;
    }

    /* 3. TRT in-context transformer head */
    int tr_rc = tab_run_trt_head(ctx, n_ctx, n_qry, preempt_flag);
    if (tr_rc != 0) return tr_rc;

    /* 4. CUDA monotonic quantile regression post-pass + denorm */
    int q_blocks = (n_qry + 255) / 256;
    k_tab_quantile_reg_post<<<q_blocks, 256, 0, ctx->stream>>>(
        ctx->tr_is_fp16 ? nullptr : ctx->d_raw_out,
        ctx->tr_is_fp16 ? ctx->d_raw_out_f16 : nullptr,
        ctx->d_y_mean,
        ctx->d_y_std,
        ctx->d_reg_pred,
        ctx->d_reg_quantiles,
        n_qry,
        (int)ctx->d_out
    );

    /* 5. D2H copies */
    if (cudaMemcpyAsync(out_pred, ctx->d_reg_pred, (size_t)n_qry * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(out_quantiles, ctx->d_reg_quantiles, (size_t)n_qry * 3u * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (out_y_mean) {
        if (cudaMemcpyAsync(out_y_mean, ctx->d_y_mean, sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -11;
    }
    if (out_y_std) {
        if (cudaMemcpyAsync(out_y_std, ctx->d_y_std, sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -12;
    }
    if (out_col_mean) {
        if (cudaMemcpyAsync(out_col_mean, ctx->d_col_mean, (size_t)n_features * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -13;
    }
    if (out_col_std) {
        if (cudaMemcpyAsync(out_col_std, ctx->d_col_std, (size_t)n_features * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -14;
    }
    if (out_col_nan_count) {
        if (cudaMemcpyAsync(out_col_nan_count, ctx->d_col_nan_count, (size_t)n_features * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -15;
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -16;
    }

    if (tab_check_preempt(preempt_flag)) {
        return AWZEAL_TABULAR_ERR_PREEMPTED;
    }

    return 0;
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWTB Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t tab_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void tab_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((tab_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(tab_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t tab_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_tabular_build_selftest_plan(
    const char *out_path,
    int         max_context_rows,
    int         max_query_rows,
    int         max_features,
    int         max_classes,
    int         domain_flags,
    int         fp16
) {
    if (!out_path || max_context_rows <= 0 || max_query_rows <= 0 ||
        max_features <= 0 || max_classes < 2) {
        return -1;
    }

    const int d_out = (max_classes > 3) ? max_classes : 3;
    const int hidden = 32;

    uint64_t rng_state = 2026120377ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_tab_trt_logger);
    if (!builder) return -2;

    nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
    if (!net) { delete builder; return -3; }

    nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
    if (!cfg) { delete net; delete builder; return -4; }

    /* Compact workspace (< 64 MiB) so engine + scratch stays well under 120 MiB VRAM */
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 64ULL << 20);
    if (fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    auto *x_ctx = net->addInput("x_ctx", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, max_features}});
    auto *x_qry = net->addInput("x_qry", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, max_features}});
    auto *y_ctx = net->addInput("y_ctx", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, d_out}});

    auto *prof = builder->createOptimizationProfile();
    int opt_ctx = (max_context_rows >= 64) ? 64 : max_context_rows;
    int opt_qry = (max_query_rows >= 32) ? 32 : max_query_rows;
    prof->setDimensions("x_ctx", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, max_features}});
    prof->setDimensions("x_ctx", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_ctx, max_features}});
    prof->setDimensions("x_ctx", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_context_rows, max_features}});

    prof->setDimensions("x_qry", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, max_features}});
    prof->setDimensions("x_qry", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_qry, max_features}});
    prof->setDimensions("x_qry", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_query_rows, max_features}});

    prof->setDimensions("y_ctx", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, d_out}});
    prof->setDimensions("y_ctx", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_ctx, d_out}});
    prof->setDimensions("y_ctx", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_context_rows, d_out}});
    cfg->addOptimizationProfile(prof);

    /* TabPFN-class In-Context Cross-Attention Transformer Head:
     *   Q = x_qry @ W_q, K = x_ctx @ W_k
     *   Attn = Softmax((Q @ K^T) * (1 / sqrt(F)))
     *   Out  = Attn @ y_ctx + 0.02 * MLP(x_qry)
     * Initializing W_q = W_k = 2.0 * I + small_noise gives genuine zero-training
     * in-context nearest-manifold attention over arbitrary tabular schemas.
     */
    std::vector<float> w_q((size_t)max_features * (size_t)max_features, 0.0f);
    std::vector<float> w_k((size_t)max_features * (size_t)max_features, 0.0f);
    tab_fill_normal(w_q, 0.03f, &rng_state);
    tab_fill_normal(w_k, 0.03f, &rng_state);
    for (int i = 0; i < max_features; i++) {
        w_q[(size_t)i * (size_t)max_features + (size_t)i] += 2.0f;
        w_k[(size_t)i * (size_t)max_features + (size_t)i] += 2.0f;
    }

    float scale_val = 1.0f / sqrtf((float)max_features);
    std::vector<float> scale_vec(1, scale_val);

    std::vector<float> w1((size_t)max_features * (size_t)hidden, 0.0f);
    std::vector<float> w2((size_t)hidden * (size_t)d_out, 0.0f);
    tab_fill_normal(w1, 0.15f / sqrtf((float)max_features), &rng_state);
    tab_fill_normal(w2, 0.02f / sqrtf((float)hidden), &rng_state);

    auto *c_wq = net->addConstant(
        nvinfer1::Dims{3, {1, max_features, max_features}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_q.data(), (int64_t)w_q.size()}
    );
    auto *c_wk = net->addConstant(
        nvinfer1::Dims{3, {1, max_features, max_features}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_k.data(), (int64_t)w_k.size()}
    );
    auto *c_sc = net->addConstant(
        nvinfer1::Dims{3, {1, 1, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, scale_vec.data(), 1}
    );
    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{3, {1, max_features, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_w2 = net->addConstant(
        nvinfer1::Dims{3, {1, hidden, d_out}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w2.data(), (int64_t)w2.size()}
    );

    auto *q_proj = net->addMatrixMultiply(*x_qry, nvinfer1::MatrixOperation::kNONE, *c_wq->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *k_proj = net->addMatrixMultiply(*x_ctx, nvinfer1::MatrixOperation::kNONE, *c_wk->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *scores = net->addMatrixMultiply(*q_proj->getOutput(0), nvinfer1::MatrixOperation::kNONE, *k_proj->getOutput(0), nvinfer1::MatrixOperation::kTRANSPOSE);
    auto *scaled = net->addElementWise(*scores->getOutput(0), *c_sc->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);

    auto *sm = net->addSoftMax(*scaled->getOutput(0));
    sm->setAxes(1U << 2);

    auto *attn_out = net->addMatrixMultiply(*sm->getOutput(0), nvinfer1::MatrixOperation::kNONE, *y_ctx, nvinfer1::MatrixOperation::kNONE);

    auto *mlp1 = net->addMatrixMultiply(*x_qry, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *act1 = net->addActivation(*mlp1->getOutput(0), nvinfer1::ActivationType::kTANH);
    auto *mlp2 = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w2->getOutput(0), nvinfer1::MatrixOperation::kNONE);

    auto *out = net->addElementWise(*attn_out->getOutput(0), *mlp2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    out->getOutput(0)->setName("out");
    net->markOutput(*out->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -5;
    }

    std::vector<uint8_t> tr_blob(mem->size());
    memcpy(tr_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWTB v1 bundle */
    size_t tr_off = tab_align128(sizeof(AwtbHeaderV1));
    size_t total_sz = tr_off + tr_blob.size();

    AwtbHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic              = AWTB_MAGIC;
    hdr.version            = AWTB_VERSION;
    hdr.encoder_offset     = 0;
    hdr.encoder_size       = 0;
    hdr.transformer_offset = tr_off;
    hdr.transformer_size   = tr_blob.size();
    hdr.max_context_rows   = (uint32_t)max_context_rows;
    hdr.max_query_rows     = (uint32_t)max_query_rows;
    hdr.max_features       = (uint32_t)max_features;
    hdr.max_classes        = (uint32_t)max_classes;
    hdr.num_quantiles      = 3u;
    hdr.domain_flags       = (uint32_t)(domain_flags >= 0 ? domain_flags : 0);
    hdr.task_flags         = AWTB_TASK_DUAL;
    hdr.flags              = fp16 ? 1u : 0u;
    hdr.q_levels[0]        = 0.10f;
    hdr.q_levels[1]        = 0.50f;
    hdr.q_levels[2]        = 0.90f;
    hdr.temperature        = 1.0f;
    hdr.norm_eps           = 1e-5f;

    std::string tmp_path = std::string(out_path) + ".tmp";
    FILE *fp = fopen(tmp_path.c_str(), "wb");
    if (!fp) return -6;

    std::vector<uint8_t> zeros(128, 0);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp);
        unlink(tmp_path.c_str());
        return -7;
    }
    size_t pos = sizeof(hdr);
    if (tr_off > pos) {
        size_t pad = tr_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = tr_off;
    }
    if (fwrite(tr_blob.data(), 1, tr_blob.size(), fp) != tr_blob.size() || pos + tr_blob.size() != total_sz) {
        fclose(fp);
        unlink(tmp_path.c_str());
        return -9;
    }
    fclose(fp);
    if (rename(tmp_path.c_str(), out_path) != 0) {
        unlink(tmp_path.c_str());
        return -10;
    }
    return 0;
}
