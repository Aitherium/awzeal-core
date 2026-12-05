/* awzeal_ts.cu -- Plane 1 Native TensorRT 10.13 + CUDA Cyber-Physical
 * Time-Series Forecasting & Anomaly Detection Kernel
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWTS" v1):
 *   128-byte header (magic="AWTS", version=1, optional encoder + required
 *                    forecaster engine offset/size pairs, channel/context/horizon
 *                    geometry, quantile levels [p10, p50, p90], anomaly z-thresh)
 *   + Engine 0: encoder    (optional temporal feature encoder)
 *   + Engine 1: forecaster (probabilistic quantile forecaster [1, C, L] -> [1, C, H, 3])
 *
 * Pipeline in VRAM (ZERO host round-trips between norm, TRT, denorm & anomaly):
 *   1. H2D copy raw series [C, seq_len] -> d_raw
 *   2. CUDA k_ts_zscore_norm -> per-channel RevIN mean/std + right-aligned
 *      edge-padded normalized input d_x_norm [1, C, context_len] (FP32 / FP16)
 *      + sigma-clipped baseline stats (mu_ref, sigma_ref) for robust anomaly scoring
 *   3. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   4. (Optional) TRT encoder(d_x_norm) -> d_enc_out
 *      Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   5. TRT forecaster(d_x_norm or d_enc_out) -> d_q_raw [1, C, H, 3]
 *   6. CUDA k_ts_denorm_quantiles -> 3-element monotonic sort (p10 <= p50 <= p90)
 *      + RevIN denormalization back to physical units -> d_q_out
 *   7. CUDA k_ts_anomaly_zscore -> per-timestep z-scores + per-channel max|z|
 *      and spike counts in VRAM
 *   8. D2H copy outputs
 *
 * Supported cyber-physical domains:
 *   - AWTS_DOMAIN_TELEMETRY  (1): GPU/CPU thermal, power, VRAM telemetry
 *   - AWTS_DOMAIN_FINANCE       (2): market ticks, OHLCV, spread/orderbook
 *   - AWTS_DOMAIN_ROBOTICS_IMU (3): 6-DoF / 9-DoF IMU accel + gyro streams
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_ts.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_ts.so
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

#define AWTS_MAGIC 0x53545741u /* "AWTS" little-endian */
#define AWTS_VERSION 1u
#define AWZEAL_TS_ERR_PREEMPTED (-100)

#define AWTS_DOMAIN_GENERIC      0u
#define AWTS_DOMAIN_TELEMETRY  1u
#define AWTS_DOMAIN_FINANCE       2u
#define AWTS_DOMAIN_ROBOTICS_IMU 3u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWTS v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealTsTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_ts TRT ERR] %s\n", msg);
        }
    }
};

static AwzealTsTrtLogger g_ts_trt_logger;

struct AwtsHeaderV1 {
    uint32_t magic;             /* 0x53545741 ("AWTS") */
    uint32_t version;           /* 1 */
    uint64_t encoder_offset;    /* Engine 0: optional feature encoder */
    uint64_t encoder_size;
    uint64_t forecaster_offset; /* Engine 1: required quantile forecaster */
    uint64_t forecaster_size;
    uint32_t max_channels;      /* C_max */
    uint32_t context_len;       /* L_ctx */
    uint32_t horizon_len;       /* H */
    uint32_t num_quantiles;     /* Q (3 for [p10, p50, p90]) */
    uint32_t domain_flags;      /* AWTS_DOMAIN_* */
    uint32_t flags;             /* bit 0: fp16 */
    float    q_levels[3];       /* {0.10f, 0.50f, 0.90f} */
    float    anomaly_z_thresh;  /* default 3.5f */
    float    norm_eps;          /* default 1e-5f */
    uint8_t  reserved[44];
};

static_assert(sizeof(AwtsHeaderV1) == 128, "AwtsHeaderV1 must be 128 bytes");

struct TsCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwtsHeaderV1 hdr;

    int                          loaded;
    int                          has_encoder;
    int                          enc_is_fp16;
    int                          fc_is_fp16;
    const char                  *enc_in_name;
    const char                  *enc_out_name;
    const char                  *fc_in_name;
    const char                  *fc_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *enc_engine;
    nvinfer1::IExecutionContext *enc_ctx;
    nvinfer1::ICudaEngine       *fc_engine;
    nvinfer1::IExecutionContext *fc_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU scratch buffers (allocated once on load, freed on unload -> 0 MiB) */
    float   *d_raw;            /* [max_channels, context_len] */
    float   *d_x_norm;         /* [max_channels, context_len] */
    __half  *d_x_norm_f16;     /* [max_channels, context_len] (if fp16) */
    float   *d_enc_out;        /* [max_channels, context_len] (if has_encoder) */
    __half  *d_enc_out_f16;    /* [max_channels, context_len] (if has_encoder && fp16) */
    float   *d_q_raw;          /* [max_channels, horizon_len, 3] */
    __half  *d_q_raw_f16;      /* [max_channels, horizon_len, 3] (if fp16) */
    float   *d_q_out;          /* [max_channels, horizon_len, 3] */
    float   *d_zscores;        /* [max_channels, context_len] */
    float   *d_chan_mean;      /* [max_channels] */
    float   *d_chan_std;       /* [max_channels] */
    float   *d_chan_ref_mean;  /* [max_channels] sigma-clipped baseline mean */
    float   *d_chan_ref_std;   /* [max_channels] sigma-clipped baseline std */
    float   *d_chan_max_z;     /* [max_channels] */
    int32_t *d_chan_anomalies; /* [max_channels] */
};

/* ============================================================================
 * 1. CUDA Kernels (RevIN Z-Score Norm, Quantile Denorm/Sort, Anomaly Z-Score)
 * ============================================================================ */

/* Per-channel RevIN normalization + sigma-clipped baseline stats in VRAM.
 * Grid: (channels,), Block: (256,)
 * Handles seq_len <= context_len by right-aligning valid samples and
 * edge-replicating the earliest sample into leading slots [0 .. pad-1].
 */
__global__ void k_ts_zscore_norm(
    const float *__restrict__ d_raw,          /* [C, seq_len] */
    float       *__restrict__ d_x_norm,       /* [C, context_len] */
    __half      *__restrict__ d_x_norm_f16,   /* optional [C, context_len] */
    float       *__restrict__ d_mean,         /* [C] */
    float       *__restrict__ d_std,          /* [C] */
    float       *__restrict__ d_ref_mean,     /* [C] */
    float       *__restrict__ d_ref_std,      /* [C] */
    int          seq_len,
    int          context_len,
    float        eps
) {
    int c = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    const float *src = d_raw + (size_t)c * (size_t)seq_len;
    float *dst = d_x_norm + (size_t)c * (size_t)context_len;
    __half *dst16 = d_x_norm_f16 ? (d_x_norm_f16 + (size_t)c * (size_t)context_len) : nullptr;

    __shared__ float s_sum[256];
    __shared__ float s_sq[256];
    __shared__ int   s_cnt[256];

    /* Pass 1: standard mean and variance over [0 .. seq_len-1] */
    float lsum = 0.0f;
    float lsq  = 0.0f;
    for (int t = tid; t < seq_len; t += bdim) {
        float v = src[t];
        if (!(v == v)) v = 0.0f; /* NaN guard */
        lsum += v;
        lsq  += v * v;
    }
    s_sum[tid] = lsum;
    s_sq[tid]  = lsq;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid]  += s_sq[tid + s];
        }
        __syncthreads();
    }

    float inv_n = 1.0f / (float)(seq_len > 0 ? seq_len : 1);
    float mu = s_sum[0] * inv_n;
    float var = fmaxf(s_sq[0] * inv_n - mu * mu, 0.0f);
    float sigma = sqrtf(var + eps);

    if (tid == 0) {
        d_mean[c] = mu;
        d_std[c]  = sigma;
    }

    /* Pass 2: 1-step 2.5-sigma-clipped baseline (mu_ref, sigma_ref) so injected
     * spikes do not inflate the baseline variance and mask themselves.
     */
    float rsum = 0.0f;
    float rsq  = 0.0f;
    int   rcnt = 0;
    float clip_lo = mu - 2.5f * sigma;
    float clip_hi = mu + 2.5f * sigma;
    for (int t = tid; t < seq_len; t += bdim) {
        float v = src[t];
        if (!(v == v)) v = mu;
        if (v >= clip_lo && v <= clip_hi) {
            rsum += v;
            rsq  += v * v;
            rcnt += 1;
        }
    }
    s_sum[tid] = rsum;
    s_sq[tid]  = rsq;
    s_cnt[tid] = rcnt;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid]  += s_sq[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        int tot = s_cnt[0];
        if (tot >= 4) {
            float rmu = s_sum[0] / (float)tot;
            float rvar = fmaxf(s_sq[0] / (float)tot - rmu * rmu, 0.0f);
            float rsig = sqrtf(rvar + eps);
            d_ref_mean[c] = rmu;
            d_ref_std[c]  = rsig;
        } else {
            d_ref_mean[c] = mu;
            d_ref_std[c]  = sigma;
        }
    }
    __syncthreads();

    /* Pass 3: write RevIN-normalized context window (right-aligned, edge-padded) */
    float inv_sig = 1.0f / sigma;
    int pad = context_len - seq_len;
    float first_v = src[0];
    if (!(first_v == first_v)) first_v = mu;
    float first_norm = (first_v - mu) * inv_sig;

    for (int t = tid; t < context_len; t += bdim) {
        float zn;
        if (t < pad) {
            zn = first_norm;
        } else {
            float v = src[t - pad];
            if (!(v == v)) v = mu;
            zn = (v - mu) * inv_sig;
        }
        dst[t] = zn;
        if (dst16) {
            dst16[t] = __float2half(zn);
        }
    }
}

/* Quantile monotonicity enforcement (p10 <= p50 <= p90) + RevIN denormalization
 * in VRAM. Handles both FP32 and FP16 TRT outputs.
 */
__global__ void k_ts_denorm_quantiles(
    const float  *__restrict__ d_q_raw_f32, /* non-null if FP32 */
    const __half *__restrict__ d_q_raw_f16, /* non-null if FP16 */
    const float  *__restrict__ d_mean,      /* [C] */
    const float  *__restrict__ d_std,       /* [C] */
    float        *__restrict__ d_q_out,     /* [C, H, 3] */
    int           channels,
    int           horizon_len
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total_ch = (size_t)channels * (size_t)horizon_len;
    if (idx >= total_ch) return;

    int c = (int)(idx / (size_t)horizon_len);
    size_t base = idx * 3u;

    float q0, q1, q2;
    if (d_q_raw_f16) {
        q0 = __half2float(d_q_raw_f16[base + 0u]);
        q1 = __half2float(d_q_raw_f16[base + 1u]);
        q2 = __half2float(d_q_raw_f16[base + 2u]);
    } else {
        q0 = d_q_raw_f32[base + 0u];
        q1 = d_q_raw_f32[base + 1u];
        q2 = d_q_raw_f32[base + 2u];
    }

    if (!(q0 == q0)) q0 = 0.0f;
    if (!(q1 == q1)) q1 = 0.0f;
    if (!(q2 == q2)) q2 = 0.0f;

    /* 3-element sorting network guarantees p10 <= p50 <= p90 strictly */
    if (q0 > q1) { float tmp = q0; q0 = q1; q1 = tmp; }
    if (q1 > q2) { float tmp = q1; q1 = q2; q2 = tmp; }
    if (q0 > q1) { float tmp = q0; q0 = q1; q1 = tmp; }

    float mu  = d_mean[c];
    float sig = d_std[c];

    d_q_out[base + 0u] = q0 * sig + mu;
    d_q_out[base + 1u] = q1 * sig + mu;
    d_q_out[base + 2u] = q2 * sig + mu;
}

/* Anomaly z-score kernel in VRAM.
 * Grid: (channels,), Block: (256,)
 * Computes per-timestep z[c, t] = (x[c, t] - ref_mean[c]) / ref_std[c],
 * plus per-channel max|z| and anomaly spike count (|z| >= z_thresh).
 */
__global__ void k_ts_anomaly_zscore(
    const float *__restrict__ d_raw,            /* [C, seq_len] */
    const float *__restrict__ d_ref_mean,       /* [C] */
    const float *__restrict__ d_ref_std,        /* [C] */
    float       *__restrict__ d_zscores,        /* [C, seq_len] */
    float       *__restrict__ d_chan_max_z,     /* [C] */
    int32_t     *__restrict__ d_chan_anomalies, /* [C] */
    int          seq_len,
    float        z_thresh
) {
    int c = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    const float *src = d_raw + (size_t)c * (size_t)seq_len;
    float *zdst = d_zscores + (size_t)c * (size_t)seq_len;

    float rmu  = d_ref_mean[c];
    float inv_rsig = 1.0f / fmaxf(d_ref_std[c], 1e-7f);

    __shared__ float   s_maxz[256];
    __shared__ int32_t s_cnt[256];

    float lmax = 0.0f;
    int32_t lcnt = 0;

    for (int t = tid; t < seq_len; t += bdim) {
        float v = src[t];
        float z = (v == v) ? ((v - rmu) * inv_rsig) : 0.0f;
        zdst[t] = z;
        float az = fabsf(z);
        if (az > lmax) lmax = az;
        if (az >= z_thresh) lcnt += 1;
    }

    s_maxz[tid] = lmax;
    s_cnt[tid]  = lcnt;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            if (s_maxz[tid + s] > s_maxz[tid]) s_maxz[tid] = s_maxz[tid + s];
            s_cnt[tid] += s_cnt[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        d_chan_max_z[c]     = s_maxz[0];
        d_chan_anomalies[c] = s_cnt[0];
    }
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int ts_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *ts_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && ts_engine_has_tensor(eng, preferred) &&
        eng->getTensorIOMode(preferred) == mode) {
        return preferred;
    }
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && eng->getTensorIOMode(tn) == mode) {
            return tn;
        }
    }
    return nullptr;
}

static int ts_maybe_set_shape(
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

static inline int ts_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void ts_free_gpu(TsCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_raw)            { cudaFree(ctx->d_raw);            ctx->d_raw = nullptr; }
    if (ctx->d_x_norm)         { cudaFree(ctx->d_x_norm);         ctx->d_x_norm = nullptr; }
    if (ctx->d_x_norm_f16)     { cudaFree(ctx->d_x_norm_f16);     ctx->d_x_norm_f16 = nullptr; }
    if (ctx->d_enc_out)        { cudaFree(ctx->d_enc_out);        ctx->d_enc_out = nullptr; }
    if (ctx->d_enc_out_f16)    { cudaFree(ctx->d_enc_out_f16);    ctx->d_enc_out_f16 = nullptr; }
    if (ctx->d_q_raw)          { cudaFree(ctx->d_q_raw);          ctx->d_q_raw = nullptr; }
    if (ctx->d_q_raw_f16)      { cudaFree(ctx->d_q_raw_f16);      ctx->d_q_raw_f16 = nullptr; }
    if (ctx->d_q_out)          { cudaFree(ctx->d_q_out);          ctx->d_q_out = nullptr; }
    if (ctx->d_zscores)        { cudaFree(ctx->d_zscores);        ctx->d_zscores = nullptr; }
    if (ctx->d_chan_mean)      { cudaFree(ctx->d_chan_mean);      ctx->d_chan_mean = nullptr; }
    if (ctx->d_chan_std)       { cudaFree(ctx->d_chan_std);       ctx->d_chan_std = nullptr; }
    if (ctx->d_chan_ref_mean)  { cudaFree(ctx->d_chan_ref_mean);  ctx->d_chan_ref_mean = nullptr; }
    if (ctx->d_chan_ref_std)   { cudaFree(ctx->d_chan_ref_std);   ctx->d_chan_ref_std = nullptr; }
    if (ctx->d_chan_max_z)     { cudaFree(ctx->d_chan_max_z);     ctx->d_chan_max_z = nullptr; }
    if (ctx->d_chan_anomalies) { cudaFree(ctx->d_chan_anomalies); ctx->d_chan_anomalies = nullptr; }

    delete ctx->fc_ctx;      ctx->fc_ctx = nullptr;
    delete ctx->fc_engine;   ctx->fc_engine = nullptr;
    delete ctx->enc_ctx;     ctx->enc_ctx = nullptr;
    delete ctx->enc_engine;  ctx->enc_engine = nullptr;
    delete ctx->runtime;     ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int ts_load_gpu(TsCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_ts_trt_logger);
    if (!ctx->runtime) {
        ts_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: optional temporal encoder */
    ctx->has_encoder = 0;
    ctx->enc_is_fp16 = 0;
    if (ctx->hdr.encoder_size > 0) {
        ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.encoder_offset, (size_t)ctx->hdr.encoder_size
        );
        if (!ctx->enc_engine) { ts_free_gpu(ctx); return -5; }
        ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
        if (!ctx->enc_ctx) { ts_free_gpu(ctx); return -6; }
        ctx->enc_in_name  = ts_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "x");
        ctx->enc_out_name = ts_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT, "feat");
        if (!ctx->enc_in_name || !ctx->enc_out_name) { ts_free_gpu(ctx); return -7; }
        ctx->enc_is_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_encoder = 1;
    }

    /* Engine 1: required quantile forecaster */
    ctx->fc_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.forecaster_offset, (size_t)ctx->hdr.forecaster_size
    );
    if (!ctx->fc_engine) { ts_free_gpu(ctx); return -8; }
    ctx->fc_ctx = ctx->fc_engine->createExecutionContext();
    if (!ctx->fc_ctx) { ts_free_gpu(ctx); return -9; }
    ctx->fc_in_name  = ts_find_io_tensor(ctx->fc_engine, nvinfer1::TensorIOMode::kINPUT, "x");
    ctx->fc_out_name = ts_find_io_tensor(ctx->fc_engine, nvinfer1::TensorIOMode::kOUTPUT, "quantiles");
    if (!ctx->fc_in_name || !ctx->fc_out_name) { ts_free_gpu(ctx); return -10; }
    ctx->fc_is_fp16 = (ctx->fc_engine->getTensorDataType(ctx->fc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t C = (size_t)ctx->hdr.max_channels;
    size_t L = (size_t)ctx->hdr.context_len;
    size_t H = (size_t)ctx->hdr.horizon_len;
    size_t Q = (size_t)ctx->hdr.num_quantiles;

    size_t cl_f32  = C * L * sizeof(float);
    size_t cl_f16  = C * L * sizeof(__half);
    size_t chq_f32 = C * H * Q * sizeof(float);
    size_t chq_f16 = C * H * Q * sizeof(__half);
    size_t c_f32   = C * sizeof(float);
    size_t c_i32   = C * sizeof(int32_t);

    if (cudaMalloc(&ctx->d_raw, cl_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_x_norm, cl_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_q_raw, chq_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_q_out, chq_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_zscores, cl_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_mean, c_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_std, c_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_ref_mean, c_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_ref_std, c_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_max_z, c_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_anomalies, c_i32) != cudaSuccess) {
        ts_free_gpu(ctx);
        return -11;
    }

    size_t scratch = 3u * cl_f32 + 2u * chq_f32 + 5u * c_f32 + c_i32;

    if (ctx->fc_is_fp16 || ctx->enc_is_fp16) {
        if (cudaMalloc(&ctx->d_x_norm_f16, cl_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_q_raw_f16, chq_f16) != cudaSuccess) {
            ts_free_gpu(ctx);
            return -12;
        }
        scratch += cl_f16 + chq_f16;
    }

    if (ctx->has_encoder) {
        if (cudaMalloc(&ctx->d_enc_out, cl_f32) != cudaSuccess) {
            ts_free_gpu(ctx);
            return -13;
        }
        scratch += cl_f32;
        if (ctx->enc_is_fp16 || ctx->fc_is_fp16) {
            if (cudaMalloc(&ctx->d_enc_out_f16, cl_f16) != cudaSuccess) {
                ts_free_gpu(ctx);
                return -14;
            }
            scratch += cl_f16;
        }
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->enc_engine ? (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.encoder_size : 0u)
               + (size_t)ctx->fc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.forecaster_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_ts_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwtsHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwtsHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwtsHeaderV1));
    if (hdr.magic != AWTS_MAGIC || hdr.version != AWTS_VERSION ||
        hdr.forecaster_size == 0 ||
        hdr.forecaster_offset + hdr.forecaster_size > fsz ||
        (hdr.encoder_size > 0 && hdr.encoder_offset + hdr.encoder_size > fsz) ||
        hdr.max_channels == 0 || hdr.context_len == 0 ||
        hdr.horizon_len == 0 || hdr.num_quantiles != 3) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    TsCtx *ctx = (TsCtx *)calloc(1, sizeof(TsCtx));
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

    if (ts_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_ts_reload(void *handle) {
    if (!handle) return -1;
    return ts_load_gpu((TsCtx *)handle);
}

extern "C" int awzeal_ts_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((TsCtx *)handle)->loaded;
}

extern "C" size_t awzeal_ts_vram_bytes(void *handle) {
    if (!handle) return 0;
    TsCtx *ctx = (TsCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_ts_get_dims(
    void  *handle,
    int   *out_max_channels,
    int   *out_context_len,
    int   *out_horizon_len,
    int   *out_num_quantiles,
    int   *out_domain_flags,
    float *out_anomaly_z_thresh
) {
    if (!handle) return -1;
    TsCtx *ctx = (TsCtx *)handle;
    if (out_max_channels)     *out_max_channels     = (int)ctx->hdr.max_channels;
    if (out_context_len)      *out_context_len      = (int)ctx->hdr.context_len;
    if (out_horizon_len)      *out_horizon_len      = (int)ctx->hdr.horizon_len;
    if (out_num_quantiles)    *out_num_quantiles    = (int)ctx->hdr.num_quantiles;
    if (out_domain_flags)     *out_domain_flags     = (int)ctx->hdr.domain_flags;
    if (out_anomaly_z_thresh) *out_anomaly_z_thresh = ctx->hdr.anomaly_z_thresh > 0.0f ? ctx->hdr.anomaly_z_thresh : 3.5f;
    return 0;
}

extern "C" void awzeal_ts_unload(void *handle) {
    if (!handle) return;
    ts_free_gpu((TsCtx *)handle);
}

extern "C" void awzeal_ts_close(void *handle) {
    if (!handle) return;
    TsCtx *ctx = (TsCtx *)handle;
    ts_free_gpu(ctx);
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

/* Full VRAM pipeline: RevIN norm -> optional TRT encoder -> TRT quantile forecaster
 * -> monotonic quantile denorm [p10 <= p50 <= p90] -> anomaly z-score detection.
 */
extern "C" int awzeal_ts_forecast(
    void        *handle,
    const float *series,
    int          channels,
    int          seq_len,
    float        anomaly_z_thresh,
    int         *preempt_flag,
    float       *out_quantiles,
    float       *out_zscores,
    float       *out_chan_max_z,
    int32_t     *out_chan_anomalies,
    float       *out_chan_mean,
    float       *out_chan_std
) {
    if (!handle || !series || !out_quantiles) return -1;
    TsCtx *ctx = (TsCtx *)handle;
    if (!ctx->loaded) {
        if (ts_load_gpu(ctx) != 0) return -2;
    }

    int C_max = (int)ctx->hdr.max_channels;
    int L_ctx = (int)ctx->hdr.context_len;
    int H     = (int)ctx->hdr.horizon_len;

    if (channels <= 0 || channels > C_max || seq_len <= 0 || seq_len > L_ctx) {
        return -3;
    }

    if (ts_check_preempt(preempt_flag)) {
        return AWZEAL_TS_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float eps = ctx->hdr.norm_eps > 0.0f ? ctx->hdr.norm_eps : 1e-5f;
    float zth = anomaly_z_thresh > 0.0f
                    ? anomaly_z_thresh
                    : (ctx->hdr.anomaly_z_thresh > 0.0f ? ctx->hdr.anomaly_z_thresh : 3.5f);

    size_t raw_bytes = (size_t)channels * (size_t)seq_len * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_raw, series, raw_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    /* 1. CUDA RevIN z-score normalization + sigma-clipped baseline in VRAM */
    k_ts_zscore_norm<<<channels, 256, 0, ctx->stream>>>(
        ctx->d_raw,
        ctx->d_x_norm,
        (ctx->fc_is_fp16 || ctx->enc_is_fp16) ? ctx->d_x_norm_f16 : nullptr,
        ctx->d_chan_mean,
        ctx->d_chan_std,
        ctx->d_chan_ref_mean,
        ctx->d_chan_ref_std,
        seq_len,
        L_ctx,
        eps
    );

    if (ts_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_TS_ERR_PREEMPTED;
    }

    nvinfer1::Dims in_dims{3, {1, (int64_t)channels, (int64_t)L_ctx}};
    void *fc_in_ptr = ctx->fc_is_fp16 ? (void *)ctx->d_x_norm_f16 : (void *)ctx->d_x_norm;

    /* 2. Optional TRT temporal encoder */
    if (ctx->has_encoder) {
        if (!ts_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, in_dims)) {
            return -6;
        }
        void *enc_in  = ctx->enc_is_fp16 ? (void *)ctx->d_x_norm_f16 : (void *)ctx->d_x_norm;
        void *enc_out = ctx->enc_is_fp16 ? (void *)ctx->d_enc_out_f16 : (void *)ctx->d_enc_out;
        ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, enc_in);
        ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, enc_out);
        if (!ctx->enc_ctx->enqueueV3(ctx->stream)) {
            return -7;
        }
        fc_in_ptr = enc_out;

        if (ts_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_TS_ERR_PREEMPTED;
        }
    }

    /* 3. TRT probabilistic quantile forecaster */
    if (!ts_maybe_set_shape(ctx->fc_engine, ctx->fc_ctx, ctx->fc_in_name, in_dims)) {
        return -8;
    }
    void *fc_out_ptr = ctx->fc_is_fp16 ? (void *)ctx->d_q_raw_f16 : (void *)ctx->d_q_raw;
    ctx->fc_ctx->setTensorAddress(ctx->fc_in_name, fc_in_ptr);
    ctx->fc_ctx->setTensorAddress(ctx->fc_out_name, fc_out_ptr);
    if (!ctx->fc_ctx->enqueueV3(ctx->stream)) {
        return -9;
    }

    /* 4. CUDA quantile monotonicity (p10 <= p50 <= p90) + RevIN denorm in VRAM */
    size_t total_ch = (size_t)channels * (size_t)H;
    int blocks = (int)((total_ch + 255u) / 256u);
    k_ts_denorm_quantiles<<<blocks, 256, 0, ctx->stream>>>(
        ctx->fc_is_fp16 ? nullptr : ctx->d_q_raw,
        ctx->fc_is_fp16 ? ctx->d_q_raw_f16 : nullptr,
        ctx->d_chan_mean,
        ctx->d_chan_std,
        ctx->d_q_out,
        channels,
        H
    );

    /* 5. CUDA anomaly z-score kernel in VRAM */
    k_ts_anomaly_zscore<<<channels, 256, 0, ctx->stream>>>(
        ctx->d_raw,
        ctx->d_chan_ref_mean,
        ctx->d_chan_ref_std,
        ctx->d_zscores,
        ctx->d_chan_max_z,
        ctx->d_chan_anomalies,
        seq_len,
        zth
    );

    /* 6. D2H copies */
    size_t q_bytes = (size_t)channels * (size_t)H * 3u * sizeof(float);
    if (cudaMemcpyAsync(out_quantiles, ctx->d_q_out, q_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (out_zscores) {
        if (cudaMemcpyAsync(out_zscores, ctx->d_zscores, raw_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -11;
        }
    }
    if (out_chan_max_z) {
        if (cudaMemcpyAsync(out_chan_max_z, ctx->d_chan_max_z, (size_t)channels * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    if (out_chan_anomalies) {
        if (cudaMemcpyAsync(out_chan_anomalies, ctx->d_chan_anomalies, (size_t)channels * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }
    if (out_chan_mean) {
        if (cudaMemcpyAsync(out_chan_mean, ctx->d_chan_mean, (size_t)channels * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -14;
        }
    }
    if (out_chan_std) {
        if (cudaMemcpyAsync(out_chan_std, ctx->d_chan_std, (size_t)channels * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -15;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -16;
    }

    if (ts_check_preempt(preempt_flag)) {
        return AWZEAL_TS_ERR_PREEMPTED;
    }

    return 0;
}

/* Fast anomaly-only CUDA path (z-score + spike detection in VRAM, no TRT call). */
extern "C" int awzeal_ts_detect_anomalies(
    void        *handle,
    const float *series,
    int          channels,
    int          seq_len,
    float        anomaly_z_thresh,
    int         *preempt_flag,
    float       *out_zscores,
    float       *out_chan_max_z,
    int32_t     *out_chan_anomalies
) {
    if (!handle || !series || !out_zscores) return -1;
    TsCtx *ctx = (TsCtx *)handle;
    if (!ctx->loaded) {
        if (ts_load_gpu(ctx) != 0) return -2;
    }

    int C_max = (int)ctx->hdr.max_channels;
    int L_ctx = (int)ctx->hdr.context_len;
    if (channels <= 0 || channels > C_max || seq_len <= 0 || seq_len > L_ctx) {
        return -3;
    }
    if (ts_check_preempt(preempt_flag)) {
        return AWZEAL_TS_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float eps = ctx->hdr.norm_eps > 0.0f ? ctx->hdr.norm_eps : 1e-5f;
    float zth = anomaly_z_thresh > 0.0f
                    ? anomaly_z_thresh
                    : (ctx->hdr.anomaly_z_thresh > 0.0f ? ctx->hdr.anomaly_z_thresh : 3.5f);

    size_t raw_bytes = (size_t)channels * (size_t)seq_len * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_raw, series, raw_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    k_ts_zscore_norm<<<channels, 256, 0, ctx->stream>>>(
        ctx->d_raw,
        ctx->d_x_norm,
        nullptr,
        ctx->d_chan_mean,
        ctx->d_chan_std,
        ctx->d_chan_ref_mean,
        ctx->d_chan_ref_std,
        seq_len,
        L_ctx,
        eps
    );

    k_ts_anomaly_zscore<<<channels, 256, 0, ctx->stream>>>(
        ctx->d_raw,
        ctx->d_chan_ref_mean,
        ctx->d_chan_ref_std,
        ctx->d_zscores,
        ctx->d_chan_max_z,
        ctx->d_chan_anomalies,
        seq_len,
        zth
    );

    if (cudaMemcpyAsync(out_zscores, ctx->d_zscores, raw_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -6;
    }
    if (out_chan_max_z) {
        if (cudaMemcpyAsync(out_chan_max_z, ctx->d_chan_max_z, (size_t)channels * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -7;
        }
    }
    if (out_chan_anomalies) {
        if (cudaMemcpyAsync(out_chan_anomalies, ctx->d_chan_anomalies, (size_t)channels * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -8;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -9;
    }
    return 0;
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWTS Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t ts_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void ts_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((ts_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(ts_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t ts_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_ts_build_selftest_plan(
    const char *out_path,
    int         max_channels,
    int         context_len,
    int         horizon_len,
    int         domain_flags,
    int         fp16
) {
    if (!out_path || max_channels <= 0 || context_len <= 0 || horizon_len <= 0) {
        return -1;
    }

    uint64_t rng_state = 2026120355ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_ts_trt_logger);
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

    const int hidden = 64;
    const int out_dim = horizon_len * 3;

    /* Input: x [1, C_dyn, context_len] */
    auto *x = net->addInput("x", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, context_len}});
    auto *prof = builder->createOptimizationProfile();
    int opt_c = (max_channels >= 4) ? (max_channels / 2) : max_channels;
    if (opt_c < 1) opt_c = 1;
    prof->setDimensions("x", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, context_len}});
    prof->setDimensions("x", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_c, context_len}});
    prof->setDimensions("x", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_channels, context_len}});
    cfg->addOptimizationProfile(prof);

    /* Nonlinear temporal MLP branch: [1, C, L] -> [1, C, hidden] -> Tanh -> [1, C, H*3] */
    std::vector<float> w1((size_t)context_len * (size_t)hidden);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> w2((size_t)hidden * (size_t)out_dim);
    std::vector<float> b2((size_t)out_dim, 0.0f);
    std::vector<float> w_trend((size_t)context_len * (size_t)out_dim, 0.0f);

    ts_fill_normal(w1, 1.0f / sqrtf((float)context_len), &rng_state);
    ts_fill_normal(w2, 0.15f / sqrtf((float)hidden), &rng_state);

    /* Initialize DLinear trend weights: recent context timesteps carry smooth
     * persistence into the forecast horizon, while b2 seeds calibrated quantile
     * spread [p10 = -0.85 - 0.02*h, p50 = 0.0, p90 = +0.85 + 0.02*h].
     */
    int tail = (context_len >= 8) ? 8 : context_len;
    float tail_w = 0.85f / (float)tail;
    for (int t = context_len - tail; t < context_len; t++) {
        for (int h = 0; h < horizon_len; h++) {
            float decay = 1.0f / (1.0f + 0.03f * (float)h);
            for (int q = 0; q < 3; q++) {
                w_trend[(size_t)t * (size_t)out_dim + (size_t)(h * 3 + q)] = tail_w * decay;
            }
        }
    }
    for (int h = 0; h < horizon_len; h++) {
        float spread = 0.65f + 0.025f * (float)h;
        b2[(size_t)(h * 3 + 0)] = -spread;
        b2[(size_t)(h * 3 + 1)] = 0.0f;
        b2[(size_t)(h * 3 + 2)] = +spread;
    }

    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{3, {1, context_len, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_b1 = net->addConstant(
        nvinfer1::Dims{3, {1, 1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
    );
    auto *c_w2 = net->addConstant(
        nvinfer1::Dims{3, {1, hidden, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w2.data(), (int64_t)w2.size()}
    );
    auto *c_b2 = net->addConstant(
        nvinfer1::Dims{3, {1, 1, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b2.data(), (int64_t)b2.size()}
    );
    auto *c_wt = net->addConstant(
        nvinfer1::Dims{3, {1, context_len, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_trend.data(), (int64_t)w_trend.size()}
    );

    auto *mm1   = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1  = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1  = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kTANH);
    auto *mm2   = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w2->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *trend = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_wt->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *comb  = net->addElementWise(*mm2->getOutput(0), *trend->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *out3  = net->addElementWise(*comb->getOutput(0), *c_b2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    /* Reshape [1, C_dyn, H*3] -> [1, C_dyn, H, 3] */
    auto *shuf = net->addShuffle(*out3->getOutput(0));
    shuf->setZeroIsPlaceholder(true);
    shuf->setReshapeDimensions(nvinfer1::Dims{4, {1, 0, horizon_len, 3}});
    shuf->getOutput(0)->setName("quantiles");
    net->markOutput(*shuf->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -5;
    }

    std::vector<uint8_t> fc_blob(mem->size());
    memcpy(fc_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWTS v1 bundle */
    size_t fc_off = ts_align128(sizeof(AwtsHeaderV1));
    size_t total_sz = fc_off + fc_blob.size();

    AwtsHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = AWTS_MAGIC;
    hdr.version           = AWTS_VERSION;
    hdr.encoder_offset    = 0;
    hdr.encoder_size      = 0;
    hdr.forecaster_offset = fc_off;
    hdr.forecaster_size   = fc_blob.size();
    hdr.max_channels      = (uint32_t)max_channels;
    hdr.context_len       = (uint32_t)context_len;
    hdr.horizon_len       = (uint32_t)horizon_len;
    hdr.num_quantiles     = 3u;
    hdr.domain_flags      = (uint32_t)(domain_flags >= 0 ? domain_flags : 0);
    hdr.flags             = fp16 ? 1u : 0u;
    hdr.q_levels[0]       = 0.10f;
    hdr.q_levels[1]       = 0.50f;
    hdr.q_levels[2]       = 0.90f;
    hdr.anomaly_z_thresh  = 3.5f;
    hdr.norm_eps          = 1e-5f;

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
    if (fc_off > pos) {
        size_t pad = fc_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = fc_off;
    }
    if (fwrite(fc_blob.data(), 1, fc_blob.size(), fp) != fc_blob.size() || pos + fc_blob.size() != total_sz) {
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
