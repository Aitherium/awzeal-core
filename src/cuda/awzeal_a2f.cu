/* awzeal_a2f.cu -- Plane 1 Native TensorRT 10.13 + CUDA Audio-to-52-ARKit
 * Blendshapes + 2-Axis Gaze + 6-Emotion Facial Animation Kernel
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap + pure-C EMA smoother.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWAF" v1):
 *   128-byte header (magic="AWAF", version=1, optional audio encoder + required
 *                    52-ARKit+2-gaze+6-emotion decoder engine offset/size pairs,
 *                    sample_rate, fps, n_mels, n_features, max_frames,
 *                    num_blendshapes=52, num_gaze=2, num_emotions=6, ema_alpha)
 *   + Engine 0: encoder (optional temporal audio feature encoder)
 *   + Engine 1: decoder (frame decoder [1, T, n_features] -> [1, T, 60])
 *
 * Pipeline (ZERO PyTorch, minimal host round-trips):
 *   1. H2D copy PCM16 audio [num_samples] -> d_pcm16
 *   2. CUDA k_a2f_pcm16_to_logmel -> Hann-windowed Goertzel mel filterbank
 *      + RMS energy, log-energy, ZCR, spectral ratio -> d_feat [1, T, n_features]
 *   3. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   4. (Optional) TRT encoder(d_feat) -> d_enc_out
 *      Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   5. TRT decoder(d_feat or d_enc_out) -> d_out_raw [1, T, 60]
 *   6. D2H copy raw frame predictions -> host buffer
 *   7. Pure-C temporal EMA smoother clamped to [0, 1] for 52 ARKit blendshapes,
 *      [-1, 1] for 2-axis gaze (yaw, pitch), and normalized [0, 1] for 6 emotions.
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_a2f.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_a2f.so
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

#define AWAF_MAGIC   0x46415741u /* "AWAF" little-endian */
#define AWAF_VERSION 1u
#define AWZEAL_A2F_ERR_PREEMPTED (-100)

#define A2F_NUM_ARKIT   52u
#define A2F_NUM_GAZE    2u
#define A2F_NUM_EMOTION 6u
#define A2F_TOTAL_OUT   60u /* 52 ARKit + 2 Gaze + 6 Emotion */
#define A2F_WIN_LEN     512

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWAF v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealA2fTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_a2f TRT ERR] %s\n", msg);
        }
    }
};

static AwzealA2fTrtLogger g_a2f_trt_logger;

struct AwafHeaderV1 {
    uint32_t magic;           /* 0x46415741 ("AWAF") */
    uint32_t version;         /* 1 */
    uint64_t encoder_offset;  /* Engine 0: optional audio encoder */
    uint64_t encoder_size;
    uint64_t decoder_offset;  /* Engine 1: required 52-ARKit+2-gaze+6-emotion decoder */
    uint64_t decoder_size;
    uint32_t sample_rate;     /* e.g. 16000 */
    uint32_t fps;             /* e.g. 30 or 60 */
    uint32_t n_mels;          /* e.g. 64 */
    uint32_t n_features;      /* n_mels + 4 (e.g. 68) */
    uint32_t max_frames;      /* e.g. 600 */
    uint32_t num_blendshapes; /* 52 */
    uint32_t num_gaze;        /* 2 */
    uint32_t num_emotions;    /* 6 */
    uint32_t flags;           /* bit 0: fp16 */
    float    ema_alpha;       /* default 0.35f */
    float    noise_floor_db;  /* default -60.0f */
    uint8_t  reserved[44];
};

static_assert(sizeof(AwafHeaderV1) == 128, "AwafHeaderV1 must be 128 bytes");

struct A2fCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwafHeaderV1 hdr;

    int                          loaded;
    int                          has_encoder;
    int                          enc_is_fp16;
    int                          dec_is_fp16;
    const char                  *enc_in_name;
    const char                  *enc_out_name;
    const char                  *dec_in_name;
    const char                  *dec_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *enc_engine;
    nvinfer1::IExecutionContext *enc_ctx;
    nvinfer1::ICudaEngine       *dec_engine;
    nvinfer1::IExecutionContext *dec_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;
    size_t max_pcm_samples;

    /* GPU scratch buffers (allocated on load, freed on unload -> 0 MiB) */
    int16_t *d_pcm16;        /* [max_pcm_samples] */
    float   *d_mel_coeff;    /* [n_mels] Goertzel 2*cos(w_m) */
    float   *d_feat;         /* [max_frames, n_features] */
    __half  *d_feat_f16;     /* [max_frames, n_features] (if fp16) */
    float   *d_enc_out;      /* [max_frames, n_features] (if has_encoder) */
    __half  *d_enc_out_f16;  /* [max_frames, n_features] (if has_encoder && fp16) */
    float   *d_out_raw;      /* [max_frames, 60] */
    __half  *d_out_raw_f16;  /* [max_frames, 60] (if fp16) */

    /* Host staging buffer for raw TRT output + pure-C EMA state */
    float   *h_raw_out;      /* [max_frames * 60] */
    float    ema_state[A2F_TOTAL_OUT];
    int      ema_initialized;
};

/* ============================================================================
 * 1. CUDA Kernels (PCM16 -> Log-Mel + Energy/ZCR/Spectral Ratio, FP16 Convert)
 * ============================================================================ */

__device__ __forceinline__ float a2f_hz_to_mel(float hz) {
    return 2595.0f * log10f(1.0f + hz / 700.0f);
}

__device__ __forceinline__ float a2f_mel_to_hz(float mel) {
    return 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
}

/* Compute Goertzel filterbank coefficients 2*cos(2*pi*f_m/sr) once on load. */
static void a2f_build_mel_coeffs_host(float *coeffs, int n_mels, int sample_rate) {
    float f_min = 80.0f;
    float f_max = fminf(7600.0f, 0.45f * (float)sample_rate);
    float m_min = 2595.0f * log10f(1.0f + f_min / 700.0f);
    float m_max = 2595.0f * log10f(1.0f + f_max / 700.0f);
    for (int m = 0; m < n_mels; m++) {
        float frac = (n_mels > 1) ? ((float)m / (float)(n_mels - 1)) : 0.0f;
        float mel = m_min + frac * (m_max - m_min);
        float hz = 700.0f * (powf(10.0f, mel / 2595.0f) - 1.0f);
        double w = 2.0 * M_PI * (double)hz / (double)sample_rate;
        coeffs[m] = (float)(2.0 * cos(w));
    }
}

/* PCM16 -> Log-Mel + Energy/ZCR/Spectral features in VRAM.
 * Grid: (num_frames,), Block: (128,)
 * Each block processes one audio frame (512-sample Hann window centered at frame f).
 */
__global__ void k_a2f_pcm16_to_logmel(
    const int16_t *__restrict__ d_pcm16,
    const float   *__restrict__ d_mel_coeff,
    float         *__restrict__ d_feat,
    __half        *__restrict__ d_feat_f16,
    int            num_samples,
    int            num_frames,
    int            hop_samples,
    int            n_mels,
    int            n_features,
    float          noise_floor_db
) {
    int f = (int)blockIdx.x;
    if (f >= num_frames) return;

    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    __shared__ float s_raw[A2F_WIN_LEN];
    __shared__ float s_win[A2F_WIN_LEN];
    __shared__ float s_sq[128];
    __shared__ float s_zcr[128];
    __shared__ float s_lo[128];
    __shared__ float s_hi[128];

    int center = f * hop_samples + (hop_samples >> 1);
    int start = center - (A2F_WIN_LEN >> 1);
    const float inv_i16 = 1.0f / 32768.0f;
    const float two_pi_over_wm1 = (float)(2.0 * M_PI / (double)(A2F_WIN_LEN - 1));

    float lsq = 0.0f;
    for (int i = tid; i < A2F_WIN_LEN; i += bdim) {
        int idx = start + i;
        float x = 0.0f;
        if (idx >= 0 && idx < num_samples) {
            x = (float)d_pcm16[idx] * inv_i16;
        }
        s_raw[i] = x;
        float w = 0.5f * (1.0f - cosf(two_pi_over_wm1 * (float)i));
        s_win[i] = x * w;
        lsq += x * x;
    }
    s_sq[tid] = lsq;
    __syncthreads();

    /* Zero-crossing rate */
    float lzcr = 0.0f;
    for (int i = tid; i < A2F_WIN_LEN - 1; i += bdim) {
        float a = s_raw[i];
        float b = s_raw[i + 1];
        if ((a >= 0.0f && b < 0.0f) || (a < 0.0f && b >= 0.0f)) {
            lzcr += 1.0f;
        }
    }
    s_zcr[tid] = lzcr;
    __syncthreads();

    /* Compute log-mel bands via 2nd-order Goertzel recurrence */
    float *dst = d_feat + (size_t)f * (size_t)n_features;
    __half *dst16 = d_feat_f16 ? (d_feat_f16 + (size_t)f * (size_t)n_features) : nullptr;

    float floor_db = (noise_floor_db < -10.0f) ? noise_floor_db : -60.0f;
    float inv_dyn = 1.0f / fmaxf(-floor_db, 10.0f);
    float inv_w2 = 1.0f / ((float)A2F_WIN_LEN * (float)A2F_WIN_LEN);
    int half_mel = n_mels >> 1;

    float l_lo = 0.0f;
    float l_hi = 0.0f;

    for (int m = tid; m < n_mels; m += bdim) {
        float coeff = d_mel_coeff[m];
        float s1 = 0.0f;
        float s2 = 0.0f;
        for (int n = 0; n < A2F_WIN_LEN; n++) {
            float s0 = s_win[n] + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        float power = s1 * s1 + s2 * s2 - coeff * s1 * s2;
        if (power < 0.0f) power = 0.0f;
        float db = 10.0f * log10f(power * inv_w2 + 1e-10f);
        float norm_mel = (db - floor_db) * inv_dyn;
        norm_mel = fminf(fmaxf(norm_mel, 0.0f), 1.5f);
        dst[m] = norm_mel;
        if (dst16) dst16[m] = __float2half(norm_mel);

        if (m < half_mel) l_lo += norm_mel;
        else l_hi += norm_mel;
    }
    s_lo[tid] = l_lo;
    s_hi[tid] = l_hi;
    __syncthreads();

    /* Reduce RMS, ZCR, low/high band energies */
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sq[tid]  += s_sq[tid + s];
            s_zcr[tid] += s_zcr[tid + s];
            s_lo[tid]  += s_lo[tid + s];
            s_hi[tid]  += s_hi[tid + s];
        }
        __syncthreads();
    }

    if (tid == 0) {
        float rms = sqrtf(s_sq[0] / (float)A2F_WIN_LEN);
        float rms_feat = fminf(rms * 4.0f, 1.5f);
        float log_e = (20.0f * log10f(rms + 1e-6f) - floor_db) * inv_dyn;
        log_e = fminf(fmaxf(log_e, 0.0f), 1.5f);
        float zcr = s_zcr[0] / (float)(A2F_WIN_LEN - 1);
        float spec_ratio = s_hi[0] / (s_lo[0] + s_hi[0] + 1e-5f);

        int extra = n_features - n_mels;
        float vals[4] = {rms_feat, log_e, zcr, spec_ratio};
        for (int k = 0; k < extra && k < 4; k++) {
            dst[n_mels + k] = vals[k];
            if (dst16) dst16[n_mels + k] = __float2half(vals[k]);
        }
        for (int k = 4; k < extra; k++) {
            dst[n_mels + k] = 0.0f;
            if (dst16) dst16[n_mels + k] = __float2half(0.0f);
        }
    }
}

__global__ void k_a2f_f16_to_f32(
    const __half *__restrict__ src,
    float        *__restrict__ dst,
    size_t        n
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < n) {
        dst[idx] = __half2float(src[idx]);
    }
}

/* ============================================================================
 * 2. Pure-C Temporal EMA Smoother Clamped to [0, 1]
 * ============================================================================ */

static inline float a2f_clampf(float x, float lo, float hi) {
    if (!(x == x) || isinf(x)) return lo;
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

extern "C" void awzeal_a2f_ema_smooth(
    const float *raw_frames, /* [num_frames, 60] */
    float       *out_frames, /* [num_frames, 60] (may alias raw_frames) */
    int          num_frames,
    float        alpha,
    float       *ema_state,  /* [60] optional persistent state */
    int         *ema_init    /* optional 0/1 flag */
) {
    if (!raw_frames || !out_frames || num_frames <= 0) return;

    float a = alpha;
    if (!(a == a) || a <= 0.0f || a > 1.0f) a = 0.35f;
    float one_m_a = 1.0f - a;

    float local_state[A2F_TOTAL_OUT];
    float *st = ema_state ? ema_state : local_state;
    int initialized = (ema_state && ema_init) ? (*ema_init) : 0;

    for (int t = 0; t < num_frames; t++) {
        const float *src = raw_frames + (size_t)t * A2F_TOTAL_OUT;
        float       *dst = out_frames + (size_t)t * A2F_TOTAL_OUT;

        /* 1. 52 ARKit blendshapes: clamped strictly to [0.0, 1.0] */
        for (uint32_t i = 0; i < A2F_NUM_ARKIT; i++) {
            float v = a2f_clampf(src[i], 0.0f, 1.0f);
            float sm = initialized ? (a * v + one_m_a * st[i]) : v;
            sm = a2f_clampf(sm, 0.0f, 1.0f);
            st[i] = sm;
            dst[i] = sm;
        }

        /* 2. 2-axis gaze (yaw, pitch): clamped to [-1.0, 1.0] */
        for (uint32_t g = 0; g < A2F_NUM_GAZE; g++) {
            uint32_t idx = A2F_NUM_ARKIT + g;
            float v = a2f_clampf(src[idx], -1.0f, 1.0f);
            float sm = initialized ? (a * v + one_m_a * st[idx]) : v;
            sm = a2f_clampf(sm, -1.0f, 1.0f);
            st[idx] = sm;
            dst[idx] = sm;
        }

        /* 3. 6 emotions: clamped to [0.0, 1.0], smoothed, normalized to sum=1 */
        float esum = 0.0f;
        for (uint32_t e = 0; e < A2F_NUM_EMOTION; e++) {
            uint32_t idx = A2F_NUM_ARKIT + A2F_NUM_GAZE + e;
            float v = a2f_clampf(src[idx], 0.0f, 1.0f);
            float sm = initialized ? (a * v + one_m_a * st[idx]) : v;
            sm = a2f_clampf(sm, 0.0f, 1.0f);
            st[idx] = sm;
            dst[idx] = sm;
            esum += sm;
        }
        if (esum > 1e-6f) {
            float inv = 1.0f / esum;
            for (uint32_t e = 0; e < A2F_NUM_EMOTION; e++) {
                uint32_t idx = A2F_NUM_ARKIT + A2F_NUM_GAZE + e;
                dst[idx] = a2f_clampf(dst[idx] * inv, 0.0f, 1.0f);
            }
        } else {
            /* Default to neutral=1.0 if all zero */
            uint32_t base = A2F_NUM_ARKIT + A2F_NUM_GAZE;
            dst[base] = 1.0f;
            for (uint32_t e = 1; e < A2F_NUM_EMOTION; e++) dst[base + e] = 0.0f;
        }

        initialized = 1;
    }

    if (ema_init) *ema_init = initialized;
}

/* ============================================================================
 * 3. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int a2f_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *a2f_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && a2f_engine_has_tensor(eng, preferred) &&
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

static int a2f_maybe_set_shape(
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

static inline int a2f_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void a2f_free_gpu(A2fCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_pcm16)       { cudaFree(ctx->d_pcm16);       ctx->d_pcm16 = nullptr; }
    if (ctx->d_mel_coeff)   { cudaFree(ctx->d_mel_coeff);   ctx->d_mel_coeff = nullptr; }
    if (ctx->d_feat)        { cudaFree(ctx->d_feat);        ctx->d_feat = nullptr; }
    if (ctx->d_feat_f16)    { cudaFree(ctx->d_feat_f16);    ctx->d_feat_f16 = nullptr; }
    if (ctx->d_enc_out)     { cudaFree(ctx->d_enc_out);     ctx->d_enc_out = nullptr; }
    if (ctx->d_enc_out_f16) { cudaFree(ctx->d_enc_out_f16); ctx->d_enc_out_f16 = nullptr; }
    if (ctx->d_out_raw)     { cudaFree(ctx->d_out_raw);     ctx->d_out_raw = nullptr; }
    if (ctx->d_out_raw_f16) { cudaFree(ctx->d_out_raw_f16); ctx->d_out_raw_f16 = nullptr; }

    delete ctx->dec_ctx;    ctx->dec_ctx = nullptr;
    delete ctx->dec_engine; ctx->dec_engine = nullptr;
    delete ctx->enc_ctx;    ctx->enc_ctx = nullptr;
    delete ctx->enc_engine; ctx->enc_engine = nullptr;
    delete ctx->runtime;    ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int a2f_load_gpu(A2fCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_a2f_trt_logger);
    if (!ctx->runtime) {
        a2f_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: optional audio encoder */
    ctx->has_encoder = 0;
    ctx->enc_is_fp16 = 0;
    if (ctx->hdr.encoder_size > 0) {
        ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.encoder_offset, (size_t)ctx->hdr.encoder_size
        );
        if (!ctx->enc_engine) { a2f_free_gpu(ctx); return -5; }
        ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
        if (!ctx->enc_ctx) { a2f_free_gpu(ctx); return -6; }
        ctx->enc_in_name  = a2f_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "features");
        ctx->enc_out_name = a2f_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT, "enc_feat");
        if (!ctx->enc_in_name || !ctx->enc_out_name) { a2f_free_gpu(ctx); return -7; }
        ctx->enc_is_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_encoder = 1;
    }

    /* Engine 1: required 52-ARKit + 2-gaze + 6-emotion frame decoder */
    ctx->dec_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.decoder_offset, (size_t)ctx->hdr.decoder_size
    );
    if (!ctx->dec_engine) { a2f_free_gpu(ctx); return -8; }
    ctx->dec_ctx = ctx->dec_engine->createExecutionContext();
    if (!ctx->dec_ctx) { a2f_free_gpu(ctx); return -9; }
    ctx->dec_in_name  = a2f_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kINPUT, "features");
    ctx->dec_out_name = a2f_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kOUTPUT, "blendshapes");
    if (!ctx->dec_in_name || !ctx->dec_out_name) { a2f_free_gpu(ctx); return -10; }
    ctx->dec_is_fp16 = (ctx->dec_engine->getTensorDataType(ctx->dec_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t sr = (size_t)ctx->hdr.sample_rate;
    size_t fps = (size_t)ctx->hdr.fps;
    size_t hop = (sr + fps - 1u) / fps;
    size_t T_max = (size_t)ctx->hdr.max_frames;
    size_t F = (size_t)ctx->hdr.n_features;
    size_t M = (size_t)ctx->hdr.n_mels;

    ctx->max_pcm_samples = T_max * hop + (size_t)A2F_WIN_LEN;
    size_t pcm_bytes  = ctx->max_pcm_samples * sizeof(int16_t);
    size_t mel_bytes  = M * sizeof(float);
    size_t feat_f32   = T_max * F * sizeof(float);
    size_t feat_f16   = T_max * F * sizeof(__half);
    size_t out_f32    = T_max * A2F_TOTAL_OUT * sizeof(float);
    size_t out_f16    = T_max * A2F_TOTAL_OUT * sizeof(__half);

    if (cudaMalloc(&ctx->d_pcm16, pcm_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_mel_coeff, mel_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_feat, feat_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_out_raw, out_f32) != cudaSuccess) {
        a2f_free_gpu(ctx);
        return -11;
    }

    /* Precompute Goertzel mel coefficients on host and upload once */
    std::vector<float> h_mel(M);
    a2f_build_mel_coeffs_host(h_mel.data(), (int)M, (int)sr);
    if (cudaMemcpy(ctx->d_mel_coeff, h_mel.data(), mel_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        a2f_free_gpu(ctx);
        return -12;
    }

    size_t scratch = pcm_bytes + mel_bytes + feat_f32 + out_f32;

    if (ctx->dec_is_fp16 || ctx->enc_is_fp16) {
        if (cudaMalloc(&ctx->d_feat_f16, feat_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_out_raw_f16, out_f16) != cudaSuccess) {
            a2f_free_gpu(ctx);
            return -13;
        }
        scratch += feat_f16 + out_f16;
    }

    if (ctx->has_encoder) {
        if (cudaMalloc(&ctx->d_enc_out, feat_f32) != cudaSuccess) {
            a2f_free_gpu(ctx);
            return -14;
        }
        scratch += feat_f32;
        if (ctx->enc_is_fp16 || ctx->dec_is_fp16) {
            if (cudaMalloc(&ctx->d_enc_out_f16, feat_f16) != cudaSuccess) {
                a2f_free_gpu(ctx);
                return -15;
            }
            scratch += feat_f16;
        }
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->enc_engine ? (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.encoder_size : 0u)
               + (size_t)ctx->dec_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.decoder_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 4. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_a2f_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwafHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwafHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwafHeaderV1));
    if (hdr.magic != AWAF_MAGIC || hdr.version != AWAF_VERSION ||
        hdr.decoder_size == 0 ||
        hdr.decoder_offset + hdr.decoder_size > fsz ||
        (hdr.encoder_size > 0 && hdr.encoder_offset + hdr.encoder_size > fsz) ||
        hdr.sample_rate == 0 || hdr.fps == 0 ||
        hdr.n_mels == 0 || hdr.n_features < hdr.n_mels ||
        hdr.max_frames == 0 ||
        hdr.num_blendshapes != A2F_NUM_ARKIT ||
        hdr.num_gaze != A2F_NUM_GAZE ||
        hdr.num_emotions != A2F_NUM_EMOTION) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    A2fCtx *ctx = (A2fCtx *)calloc(1, sizeof(A2fCtx));
    if (!ctx) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    ctx->h_raw_out = (float *)calloc((size_t)hdr.max_frames * A2F_TOTAL_OUT, sizeof(float));
    if (!ctx->h_raw_out) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    ctx->fd        = fd;
    ctx->device_id = (device_id >= 0) ? device_id : 0;
    ctx->mmap_base = base;
    ctx->mmap_size = fsz;
    ctx->hdr       = hdr;

    if (a2f_load_gpu(ctx) != 0) {
        free(ctx->h_raw_out);
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_a2f_reload(void *handle) {
    if (!handle) return -1;
    return a2f_load_gpu((A2fCtx *)handle);
}

extern "C" int awzeal_a2f_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((A2fCtx *)handle)->loaded;
}

extern "C" size_t awzeal_a2f_vram_bytes(void *handle) {
    if (!handle) return 0;
    A2fCtx *ctx = (A2fCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" void awzeal_a2f_reset_ema(void *handle) {
    if (!handle) return;
    A2fCtx *ctx = (A2fCtx *)handle;
    memset(ctx->ema_state, 0, sizeof(ctx->ema_state));
    ctx->ema_initialized = 0;
}

extern "C" int awzeal_a2f_get_dims(
    void  *handle,
    int   *out_sample_rate,
    int   *out_fps,
    int   *out_n_mels,
    int   *out_n_features,
    int   *out_max_frames,
    float *out_ema_alpha
) {
    if (!handle) return -1;
    A2fCtx *ctx = (A2fCtx *)handle;
    if (out_sample_rate) *out_sample_rate = (int)ctx->hdr.sample_rate;
    if (out_fps)         *out_fps         = (int)ctx->hdr.fps;
    if (out_n_mels)      *out_n_mels      = (int)ctx->hdr.n_mels;
    if (out_n_features)  *out_n_features  = (int)ctx->hdr.n_features;
    if (out_max_frames)  *out_max_frames  = (int)ctx->hdr.max_frames;
    if (out_ema_alpha)   *out_ema_alpha   = ctx->hdr.ema_alpha > 0.0f ? ctx->hdr.ema_alpha : 0.35f;
    return 0;
}

extern "C" void awzeal_a2f_unload(void *handle) {
    if (!handle) return;
    a2f_free_gpu((A2fCtx *)handle);
}

extern "C" void awzeal_a2f_close(void *handle) {
    if (!handle) return;
    A2fCtx *ctx = (A2fCtx *)handle;
    a2f_free_gpu(ctx);
    if (ctx->h_raw_out) {
        free(ctx->h_raw_out);
        ctx->h_raw_out = nullptr;
    }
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

/* Full pipeline: PCM16 -> CUDA log-mel/energy -> optional TRT encoder
 * -> TRT 52-ARKit + 2-gaze + 6-emotion decoder -> pure-C temporal EMA smoother.
 *
 * Returns number of output frames (> 0) on success,
 * AWZEAL_A2F_ERR_PREEMPTED (-100) on P0 preemption, or negative error code.
 */
extern "C" int awzeal_a2f_infer_pcm16(
    void          *handle,
    const int16_t *pcm16,
    int            num_samples,
    float          ema_alpha,
    int            reset_ema,
    int           *preempt_flag,
    float         *out_frames,      /* [max_out_frames, 60] */
    int            max_out_frames
) {
    if (!handle || !pcm16 || !out_frames || num_samples <= 0 || max_out_frames <= 0) {
        return -1;
    }
    A2fCtx *ctx = (A2fCtx *)handle;
    if (!ctx->loaded) {
        if (a2f_load_gpu(ctx) != 0) return -2;
    }

    if (a2f_check_preempt(preempt_flag)) {
        return AWZEAL_A2F_ERR_PREEMPTED;
    }

    int sr  = (int)ctx->hdr.sample_rate;
    int fps = (int)ctx->hdr.fps;
    int hop = sr / fps;
    if (hop < 1) hop = 1;

    int num_frames = (num_samples + hop - 1) / hop;
    if (num_frames < 1) num_frames = 1;
    if (num_frames > (int)ctx->hdr.max_frames) num_frames = (int)ctx->hdr.max_frames;
    if (num_frames > max_out_frames) num_frames = max_out_frames;

    size_t copy_samples = (size_t)num_samples;
    if (copy_samples > ctx->max_pcm_samples) copy_samples = ctx->max_pcm_samples;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;

    /* 1. H2D copy PCM16 audio */
    if (cudaMemcpyAsync(ctx->d_pcm16, pcm16, copy_samples * sizeof(int16_t),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -4;
    }

    /* 2. CUDA PCM16 -> Log-Mel + Energy/ZCR/Spectral Ratio feature kernel */
    k_a2f_pcm16_to_logmel<<<num_frames, 128, 0, ctx->stream>>>(
        ctx->d_pcm16,
        ctx->d_mel_coeff,
        ctx->d_feat,
        (ctx->dec_is_fp16 || ctx->enc_is_fp16) ? ctx->d_feat_f16 : nullptr,
        (int)copy_samples,
        num_frames,
        hop,
        (int)ctx->hdr.n_mels,
        (int)ctx->hdr.n_features,
        ctx->hdr.noise_floor_db
    );

    if (a2f_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_A2F_ERR_PREEMPTED;
    }

    nvinfer1::Dims in_dims{3, {1, (int64_t)num_frames, (int64_t)ctx->hdr.n_features}};
    void *dec_in_ptr = ctx->dec_is_fp16 ? (void *)ctx->d_feat_f16 : (void *)ctx->d_feat;

    /* 3. Optional TRT temporal audio encoder */
    if (ctx->has_encoder) {
        if (!a2f_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, in_dims)) {
            return -5;
        }
        void *enc_in  = ctx->enc_is_fp16 ? (void *)ctx->d_feat_f16 : (void *)ctx->d_feat;
        void *enc_out = ctx->enc_is_fp16 ? (void *)ctx->d_enc_out_f16 : (void *)ctx->d_enc_out;
        ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, enc_in);
        ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, enc_out);
        if (!ctx->enc_ctx->enqueueV3(ctx->stream)) {
            return -6;
        }
        dec_in_ptr = enc_out;

        if (a2f_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_A2F_ERR_PREEMPTED;
        }
    }

    /* 4. TRT 52-ARKit + 2-Gaze + 6-Emotion frame decoder */
    if (!a2f_maybe_set_shape(ctx->dec_engine, ctx->dec_ctx, ctx->dec_in_name, in_dims)) {
        return -7;
    }
    void *dec_out_ptr = ctx->dec_is_fp16 ? (void *)ctx->d_out_raw_f16 : (void *)ctx->d_out_raw;
    ctx->dec_ctx->setTensorAddress(ctx->dec_in_name, dec_in_ptr);
    ctx->dec_ctx->setTensorAddress(ctx->dec_out_name, dec_out_ptr);
    if (!ctx->dec_ctx->enqueueV3(ctx->stream)) {
        return -8;
    }

    size_t total_elems = (size_t)num_frames * A2F_TOTAL_OUT;
    if (ctx->dec_is_fp16) {
        int blocks = (int)((total_elems + 255u) / 256u);
        k_a2f_f16_to_f32<<<blocks, 256, 0, ctx->stream>>>(ctx->d_out_raw_f16, ctx->d_out_raw, total_elems);
    }

    /* 5. D2H copy raw frame predictions */
    if (cudaMemcpyAsync(ctx->h_raw_out, ctx->d_out_raw, total_elems * sizeof(float),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -9;
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -10;
    }

    if (a2f_check_preempt(preempt_flag)) {
        return AWZEAL_A2F_ERR_PREEMPTED;
    }

    /* 6. Pure-C temporal EMA smoother clamped to [0, 1] */
    if (reset_ema) {
        memset(ctx->ema_state, 0, sizeof(ctx->ema_state));
        ctx->ema_initialized = 0;
    }
    float alpha = (ema_alpha > 0.0f && ema_alpha <= 1.0f)
                      ? ema_alpha
                      : (ctx->hdr.ema_alpha > 0.0f ? ctx->hdr.ema_alpha : 0.35f);

    awzeal_a2f_ema_smooth(
        ctx->h_raw_out,
        out_frames,
        num_frames,
        alpha,
        ctx->ema_state,
        &ctx->ema_initialized
    );

    return num_frames;
}

/* ============================================================================
 * 5. Native TensorRT 10.13 Self-Test AWAF Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t a2f_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void a2f_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((a2f_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(a2f_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t a2f_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_a2f_build_selftest_plan(
    const char *out_path,
    int         sample_rate,
    int         fps,
    int         n_mels,
    int         max_frames,
    int         fp16
) {
    if (!out_path || sample_rate <= 0 || fps <= 0 || n_mels <= 0 || max_frames <= 0) {
        return -1;
    }

    const int n_features = n_mels + 4;
    const int hidden = 128;
    const int out_dim = (int)A2F_TOTAL_OUT; /* 60 */

    uint64_t rng_state = 2026120397ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_a2f_trt_logger);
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

    /* Input: features [1, T_dyn, n_features] */
    auto *x = net->addInput("features", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, n_features}});
    auto *prof = builder->createOptimizationProfile();
    int opt_t = (max_frames >= 60) ? 60 : max_frames;
    prof->setDimensions("features", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, n_features}});
    prof->setDimensions("features", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_t, n_features}});
    prof->setDimensions("features", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_frames, n_features}});
    cfg->addOptimizationProfile(prof);

    /* 2-layer MLP + direct acoustic-to-viseme skip projection:
     *   h = Tanh(x @ W1 + b1)
     *   logits = h @ W2 + x @ W_skip + b2
     *   out = Sigmoid(logits) * scale + shift
     * where scale=1, shift=0 for 52 ARKit & 6 emotions ([0, 1]),
     * and scale=2, shift=-1 for 2-axis gaze ([-1, 1]).
     */
    std::vector<float> w1((size_t)n_features * (size_t)hidden);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> w2((size_t)hidden * (size_t)out_dim);
    std::vector<float> b2((size_t)out_dim, -2.2f);
    std::vector<float> w_skip((size_t)n_features * (size_t)out_dim, 0.0f);
    std::vector<float> out_scale((size_t)out_dim, 1.0f);
    std::vector<float> out_shift((size_t)out_dim, 0.0f);

    a2f_fill_normal(w1, 0.6f / sqrtf((float)n_features), &rng_state);
    a2f_fill_normal(w2, 0.35f / sqrtf((float)hidden), &rng_state);

    /* Acoustic-to-ARKit viseme coupling:
     *   - RMS energy (n_mels+0) & log-energy (n_mels+1) drive jawOpen (24),
     *     mouthFunnel (31), mouthLowerDownLeft/Right (33,34), mouthUpperUpLeft/Right (47,48)
     *   - Mid/high mel & ZCR (n_mels+2) drive mouthSmileLeft/Right (43,44),
     *     mouthStretchLeft/Right (45,46), cheekSquintLeft/Right (6,7)
     *   - Gaze (52, 53) centered at 0.0 in [-1, 1]
     *   - Emotions (54..59) biased toward neutral (54) at rest, happy (55) on energetic speech
     */
    const int idx_rms = n_mels + 0;
    const int idx_loge = n_mels + 1;
    const int idx_zcr = n_mels + 2;
    const int idx_spec = n_mels + 3;

    /* jawOpen (24): strongly coupled to speech energy */
    w_skip[(size_t)idx_rms  * (size_t)out_dim + 24] = 3.2f;
    w_skip[(size_t)idx_loge * (size_t)out_dim + 24] = 1.6f;
    b2[24] = -2.8f;

    /* mouthFunnel (31), mouthPucker (37), lip openers (33, 34, 47, 48) */
    w_skip[(size_t)idx_rms  * (size_t)out_dim + 31] = 1.8f;
    w_skip[(size_t)idx_rms  * (size_t)out_dim + 33] = 2.0f;
    w_skip[(size_t)idx_rms  * (size_t)out_dim + 34] = 2.0f;
    w_skip[(size_t)idx_rms  * (size_t)out_dim + 47] = 1.6f;
    w_skip[(size_t)idx_rms  * (size_t)out_dim + 48] = 1.6f;

    /* mouthSmileLeft (43) & mouthSmileRight (44) */
    w_skip[(size_t)idx_loge * (size_t)out_dim + 43] = 1.4f;
    w_skip[(size_t)idx_loge * (size_t)out_dim + 44] = 1.4f;
    w_skip[(size_t)idx_zcr  * (size_t)out_dim + 43] = 1.2f;
    w_skip[(size_t)idx_zcr  * (size_t)out_dim + 44] = 1.2f;
    b2[43] = -1.6f;
    b2[44] = -1.6f;

    /* Gaze yaw (52) & pitch (53): centered at 0 in [-1, 1] */
    b2[52] = 0.0f;
    b2[53] = 0.0f;
    w_skip[(size_t)idx_spec * (size_t)out_dim + 52] = 0.25f;
    w_skip[(size_t)idx_rms  * (size_t)out_dim + 53] = 0.20f;
    out_scale[52] = 2.0f; out_shift[52] = -1.0f;
    out_scale[53] = 2.0f; out_shift[53] = -1.0f;

    /* Emotions (54..59): neutral=54, happy=55, sad=56, angry=57, surprised=58, disgusted=59 */
    b2[54] = 1.2f;
    b2[55] = -0.4f;
    w_skip[(size_t)idx_rms * (size_t)out_dim + 55] = 1.5f;
    w_skip[(size_t)idx_zcr * (size_t)out_dim + 58] = 1.0f;

    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{3, {1, n_features, hidden}},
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
    auto *c_ws = net->addConstant(
        nvinfer1::Dims{3, {1, n_features, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_skip.data(), (int64_t)w_skip.size()}
    );
    auto *c_sc = net->addConstant(
        nvinfer1::Dims{3, {1, 1, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, out_scale.data(), (int64_t)out_scale.size()}
    );
    auto *c_sh = net->addConstant(
        nvinfer1::Dims{3, {1, 1, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, out_shift.data(), (int64_t)out_shift.size()}
    );

    auto *mm1   = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1  = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1  = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kTANH);
    auto *mm2   = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w2->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *skip  = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_ws->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *comb  = net->addElementWise(*mm2->getOutput(0), *skip->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *logit = net->addElementWise(*comb->getOutput(0), *c_b2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *sig   = net->addActivation(*logit->getOutput(0), nvinfer1::ActivationType::kSIGMOID);
    auto *sc    = net->addElementWise(*sig->getOutput(0), *c_sc->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
    auto *out   = net->addElementWise(*sc->getOutput(0), *c_sh->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    out->getOutput(0)->setName("blendshapes");
    net->markOutput(*out->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -5;
    }

    std::vector<uint8_t> dec_blob(mem->size());
    memcpy(dec_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWAF v1 bundle */
    size_t dec_off = a2f_align128(sizeof(AwafHeaderV1));
    size_t total_sz = dec_off + dec_blob.size();

    AwafHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = AWAF_MAGIC;
    hdr.version         = AWAF_VERSION;
    hdr.encoder_offset  = 0;
    hdr.encoder_size    = 0;
    hdr.decoder_offset  = dec_off;
    hdr.decoder_size    = dec_blob.size();
    hdr.sample_rate     = (uint32_t)sample_rate;
    hdr.fps             = (uint32_t)fps;
    hdr.n_mels          = (uint32_t)n_mels;
    hdr.n_features      = (uint32_t)n_features;
    hdr.max_frames      = (uint32_t)max_frames;
    hdr.num_blendshapes = A2F_NUM_ARKIT;
    hdr.num_gaze        = A2F_NUM_GAZE;
    hdr.num_emotions    = A2F_NUM_EMOTION;
    hdr.flags           = fp16 ? 1u : 0u;
    hdr.ema_alpha       = 0.35f;
    hdr.noise_floor_db  = -60.0f;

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
    if (dec_off > pos) {
        size_t pad = dec_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = dec_off;
    }
    if (fwrite(dec_blob.data(), 1, dec_blob.size(), fp) != dec_blob.size() || pos + dec_blob.size() != total_sz) {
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
