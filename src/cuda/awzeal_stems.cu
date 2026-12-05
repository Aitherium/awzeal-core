/* awzeal_stems.cu -- Plane 1 Native TensorRT 10.13 + CUDA Audio 4-Stem Separation
 * (vocals, drums, bass, other) + 48 kHz Foley/SFX-Out Engine
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap + pure C RIFF/WAV encoder.
 *   - Zero PyTorch, zero onnxruntime, zero soundfile/scipy, zero external libs.
 *
 * Single bundled `.plan` file ("AWST" v1):
 *   128-byte header (magic="AWST", version=1, 3 engine offset/size pairs,
 *                    audio/stem/SFX geometry)
 *   + Engine 0: sep_net  (4-stem separator: [1, C_aud, chunk] -> [1, 4, C_aud, chunk])
 *   + Engine 1: sfx_dit  (Rectified-Flow Foley/SFX DiT: [1, C_lat, T] -> [1, C_lat, T])
 *   + Engine 2: sfx_vae  (48 kHz Stereo SFX VAE decoder: [1, C_lat, T] -> [1, C_aud, T*hop])
 *
 * Pipelines in VRAM:
 *   4-Stem Separation (chunked with per-chunk atomic P0 preemption):
 *     1. H2D chunk PCM16 -> CUDA k_stems_pcm16_to_f32 -> d_mix_f32 [1, 2, chunk]
 *     2. TRT sep_net(d_mix) -> d_stems [1, 4, 2, chunk]
 *     3. CUDA k_stems_f32_to_pcm16 (per stem) -> d_stem_pcm16 -> D2H
 *     4. Pure-C 44-byte RIFF/WAVE encoder -> 4 valid WAV buffers (vocals, drums, bass, other)
 *
 *   48 kHz Foley/SFX Generation (ZERO host round-trips between DiT steps & VAE):
 *     1. CUDA k_stems_init_noise -> d_x [1, C_lat, T]
 *     2. Loop s = 0 .. steps-1:
 *          - Check atomic P0 preempt_flag -> abort cleanly (-100)
 *          - TRT sfx_dit(d_x, d_t, d_cond[, d_cfg]) -> d_v_pred
 *          - CUDA k_stems_flow_step -> d_x += (t_next - t_cur) * d_v_pred
 *          - Sync & check atomic P0 preempt_flag
 *     3. TRT sfx_vae(d_x) -> d_sfx_audio [1, 2, T * hop]
 *     4. CUDA k_stems_f32_to_pcm16 -> d_sfx_pcm16 [T * hop, 2] interleaved
 *     5. D2H copy -> pure-C 44-byte RIFF/WAVE encoder
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_stems.cu \
 *     /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -Wl,-rpath,/opt/awzeal/trtlibs/tensorrt_libs \
 *     -o build/libawzeal_stems.so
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

#define AWST_MAGIC 0x54535741u /* "AWST" little-endian */
#define AWST_VERSION 1u
#define AWZEAL_STEMS_ERR_PREEMPTED (-100)
#define AWZEAL_STEMS_NUM_STEMS 4u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWST v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealStemsTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_stems TRT ERR] %s\n", msg);
        }
    }
};

static AwzealStemsTrtLogger g_stems_trt_logger;

struct AwstHeaderV1 {
    uint32_t magic;             /* 0x54535741 ("AWST") */
    uint32_t version;           /* 1 */
    uint64_t sep_net_offset;    /* Engine 0: 4-stem separator */
    uint64_t sep_net_size;
    uint64_t sfx_dit_offset;    /* Engine 1: Foley/SFX Rectified-Flow DiT */
    uint64_t sfx_dit_size;
    uint64_t sfx_vae_offset;    /* Engine 2: 48 kHz Stereo SFX VAE decoder */
    uint64_t sfx_vae_size;
    uint32_t sample_rate;       /* 48000 */
    uint32_t audio_channels;    /* 2 (stereo) */
    uint32_t num_stems;         /* 4 (vocals, drums, bass, other) */
    uint32_t sep_chunk_samples; /* samples per sep_net chunk (e.g. 48000) */
    uint32_t sfx_latent_ch;     /* e.g. 64 (16 in selftest) */
    uint32_t sfx_latent_rate;   /* e.g. 25 Hz (48000 / 1920) */
    uint32_t sfx_max_frames;    /* e.g. 250 (10s @ 25Hz) */
    uint32_t sfx_cond_dim;      /* e.g. 512 (64 in selftest) */
    uint32_t sfx_max_cond_len;  /* e.g. 64 */
    uint32_t sfx_default_steps; /* e.g. 8 */
    uint8_t  reserved[32];
};

static_assert(sizeof(AwstHeaderV1) == 128, "AwstHeaderV1 must be 128 bytes");

struct StemsCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwstHeaderV1 hdr;

    int loaded;
    int sep_is_fp16;
    int sfx_dit_is_fp16;
    int sfx_dit_has_cfg;
    int sfx_vae_is_fp16;

    const char *sep_in_name;
    const char *sep_out_name;
    const char *dit_x_name;
    const char *dit_t_name;
    const char *dit_cond_name;
    const char *dit_cfg_name;
    const char *dit_out_name;
    const char *vae_in_name;
    const char *vae_out_name;

    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *sep_engine;
    nvinfer1::IExecutionContext *sep_ctx;
    nvinfer1::ICudaEngine       *dit_engine;
    nvinfer1::IExecutionContext *dit_ctx;
    nvinfer1::ICudaEngine       *vae_engine;
    nvinfer1::IExecutionContext *vae_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Derived geometry */
    uint32_t hop_samples;        /* sample_rate / sfx_latent_rate */
    size_t   sep_mix_elems;      /* audio_channels * sep_chunk_samples */
    size_t   sep_stems_elems;    /* num_stems * audio_channels * sep_chunk_samples */
    size_t   sfx_max_lat_elems;  /* sfx_latent_ch * sfx_max_frames */
    size_t   sfx_max_samples;    /* sfx_max_frames * hop_samples */
    size_t   sfx_max_aud_elems;  /* audio_channels * sfx_max_samples */

    /* GPU scratch buffers for 4-stem separation */
    int16_t *d_sep_in_pcm16;     /* [sep_chunk_samples, audio_channels] interleaved */
    float   *d_sep_mix_f32;      /* [1, audio_channels, sep_chunk_samples] */
    __half  *d_sep_mix_f16;      /* [1, audio_channels, sep_chunk_samples] */
    float   *d_sep_stems_f32;    /* [1, num_stems, audio_channels, sep_chunk_samples] */
    __half  *d_sep_stems_f16;    /* [1, num_stems, audio_channels, sep_chunk_samples] */
    int16_t *d_sep_out_pcm16;    /* [num_stems, sep_chunk_samples, audio_channels] */

    /* GPU scratch buffers for 48 kHz Foley/SFX generation */
    float   *d_sfx_cond;         /* [1, sfx_max_cond_len, sfx_cond_dim] */
    __half  *d_sfx_cond_f16;     /* [1, sfx_max_cond_len, sfx_cond_dim] */
    float   *d_sfx_x;            /* [1, sfx_latent_ch, sfx_max_frames] */
    __half  *d_sfx_x_f16;        /* [1, sfx_latent_ch, sfx_max_frames] */
    float   *d_sfx_v;            /* [1, sfx_latent_ch, sfx_max_frames] */
    __half  *d_sfx_v_f16;        /* [1, sfx_latent_ch, sfx_max_frames] */
    float   *d_sfx_t;            /* [1] */
    __half  *d_sfx_t_f16;        /* [1] */
    float   *d_sfx_cfg;          /* [1] */
    __half  *d_sfx_cfg_f16;      /* [1] */
    float   *d_sfx_audio_f32;    /* [1, audio_channels, sfx_max_samples] */
    __half  *d_sfx_audio_f16;    /* [1, audio_channels, sfx_max_samples] */
    int16_t *d_sfx_pcm16;        /* [sfx_max_samples, audio_channels] interleaved */
};

/* ============================================================================
 * 1. CUDA Kernels (SplitMix64 Noise, Rectified-Flow Step, PCM16 <-> F32 Stereo)
 * ============================================================================ */

__device__ __forceinline__ uint64_t stems_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_stems_init_noise(float *d_x, size_t n, uint64_t seed, float sigma) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t pair_idx = idx * 2u;
    if (pair_idx >= n) return;

    uint64_t s0 = stems_splitmix64(seed ^ (idx * 0x9e3779b97f4a7c15ULL + 1ULL));
    uint64_t s1 = stems_splitmix64(s0 + 0xbf58476d1ce4e5b9ULL);

    float u1 = ((float)((s0 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)((s1 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))) * sigma;
    float theta = 2.0f * (float)M_PI * u2;

    d_x[pair_idx] = r * cosf(theta);
    if (pair_idx + 1u < n) {
        d_x[pair_idx + 1u] = r * sinf(theta);
    }
}

__global__ void k_stems_flow_step(float *d_x, const float *d_v, float dt, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    float v = d_v[i];
    if (!isfinite(v)) v = 0.0f;
    d_x[i] = d_x[i] + dt * v;
}

/* Interleaved int16 stereo/multi-channel PCM -> planar float32 [-1, 1] */
__global__ void k_stems_pcm16_to_f32(
    const int16_t *d_pcm_interleaved,
    float         *d_audio_chw,
    int            channels,
    size_t         num_samples
) {
    size_t s = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (s >= num_samples) return;
    constexpr float kInv32768 = 1.0f / 32768.0f;
    for (int c = 0; c < channels; c++) {
        int16_t iv = d_pcm_interleaved[s * (size_t)channels + (size_t)c];
        d_audio_chw[(size_t)c * num_samples + s] = (float)iv * kInv32768;
    }
}

/* Planar float32 [-1, 1] -> interleaved int16 stereo/multi-channel PCM with NaN guard */
__global__ void k_stems_f32_to_pcm16(
    const float *d_audio_chw,
    int16_t     *d_pcm_interleaved,
    int          channels,
    size_t       num_samples
) {
    size_t s = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (s >= num_samples) return;
    for (int c = 0; c < channels; c++) {
        float v = d_audio_chw[(size_t)c * num_samples + s];
        if (!isfinite(v)) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        else if (v < -1.0f) v = -1.0f;
        int iv = (int)rintf(v * 32767.0f);
        if (iv > 32767) iv = 32767;
        else if (iv < -32768) iv = -32768;
        d_pcm_interleaved[s * (size_t)channels + (size_t)c] = (int16_t)iv;
    }
}

/* Planar FP16 [-1, 1] -> interleaved int16 stereo/multi-channel PCM with NaN guard */
__global__ void k_stems_f16_to_pcm16(
    const __half *d_audio_chw,
    int16_t      *d_pcm_interleaved,
    int           channels,
    size_t        num_samples
) {
    size_t s = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (s >= num_samples) return;
    for (int c = 0; c < channels; c++) {
        float v = __half2float(d_audio_chw[(size_t)c * num_samples + s]);
        if (!isfinite(v)) v = 0.0f;
        if (v > 1.0f) v = 1.0f;
        else if (v < -1.0f) v = -1.0f;
        int iv = (int)rintf(v * 32767.0f);
        if (iv > 32767) iv = 32767;
        else if (iv < -32768) iv = -32768;
        d_pcm_interleaved[s * (size_t)channels + (size_t)c] = (int16_t)iv;
    }
}

/* Batched 4-stem planar float32 [num_stems, channels, num_samples] ->
 * per-stem interleaved int16 [num_stems, num_samples, channels] */
__global__ void k_stems_4stem_f32_to_pcm16(
    const float *d_stems_f32,
    int16_t     *d_stems_pcm16,
    int          num_stems,
    int          channels,
    size_t       num_samples
) {
    size_t s = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (s >= num_samples) return;
    size_t stem_stride_in  = (size_t)channels * num_samples;
    size_t stem_stride_out = num_samples * (size_t)channels;
    for (int st = 0; st < num_stems; st++) {
        const float *src = d_stems_f32 + (size_t)st * stem_stride_in;
        int16_t     *dst = d_stems_pcm16 + (size_t)st * stem_stride_out;
        for (int c = 0; c < channels; c++) {
            float v = src[(size_t)c * num_samples + s];
            if (!isfinite(v)) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            else if (v < -1.0f) v = -1.0f;
            int iv = (int)rintf(v * 32767.0f);
            if (iv > 32767) iv = 32767;
            else if (iv < -32768) iv = -32768;
            dst[s * (size_t)channels + (size_t)c] = (int16_t)iv;
        }
    }
}

__global__ void k_stems_4stem_f16_to_pcm16(
    const __half *d_stems_f16,
    int16_t      *d_stems_pcm16,
    int           num_stems,
    int           channels,
    size_t        num_samples
) {
    size_t s = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (s >= num_samples) return;
    size_t stem_stride_in  = (size_t)channels * num_samples;
    size_t stem_stride_out = num_samples * (size_t)channels;
    for (int st = 0; st < num_stems; st++) {
        const __half *src = d_stems_f16 + (size_t)st * stem_stride_in;
        int16_t      *dst = d_stems_pcm16 + (size_t)st * stem_stride_out;
        for (int c = 0; c < channels; c++) {
            float v = __half2float(src[(size_t)c * num_samples + s]);
            if (!isfinite(v)) v = 0.0f;
            if (v > 1.0f) v = 1.0f;
            else if (v < -1.0f) v = -1.0f;
            int iv = (int)rintf(v * 32767.0f);
            if (iv > 32767) iv = 32767;
            else if (iv < -32768) iv = -32768;
            dst[s * (size_t)channels + (size_t)c] = (int16_t)iv;
        }
    }
}

__global__ void k_stems_f32_to_f16(const float *src, __half *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_stems_f16_to_f32(const __half *src, float *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

/* ============================================================================
 * 2. Pure-C 44-Byte RIFF/WAVE PCM16 Encoder (Zero External Dependencies)
 * ============================================================================ */

static inline void stems_put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void stems_put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

extern "C" int awzeal_stems_encode_wav(
    const int16_t *pcm16,
    size_t         num_samples,
    int            sample_rate,
    int            channels,
    uint8_t       *out_wav,
    size_t         out_cap,
    size_t        *out_len
) {
    if (!pcm16 || !out_wav || !out_len || sample_rate <= 0 || channels <= 0 || channels > 8) {
        return -1;
    }
    uint64_t data_bytes64 = (uint64_t)num_samples * (uint64_t)channels * 2ULL;
    if (data_bytes64 > 0xFFFFFFFFULL - 44ULL) return -2;
    size_t total_bytes = 44u + (size_t)data_bytes64;
    if (out_cap < total_bytes) {
        *out_len = total_bytes;
        return -3;
    }

    uint32_t data_bytes  = (uint32_t)data_bytes64;
    uint32_t byte_rate   = (uint32_t)sample_rate * (uint32_t)channels * 2u;
    uint16_t block_align = (uint16_t)(channels * 2);

    memcpy(out_wav + 0, "RIFF", 4);
    stems_put_u32_le(out_wav + 4, 36u + data_bytes);
    memcpy(out_wav + 8, "WAVE", 4);
    memcpy(out_wav + 12, "fmt ", 4);
    stems_put_u32_le(out_wav + 16, 16u);
    stems_put_u16_le(out_wav + 20, 1u); /* PCM */
    stems_put_u16_le(out_wav + 22, (uint16_t)channels);
    stems_put_u32_le(out_wav + 24, (uint32_t)sample_rate);
    stems_put_u32_le(out_wav + 28, byte_rate);
    stems_put_u16_le(out_wav + 32, block_align);
    stems_put_u16_le(out_wav + 34, 16u);
    memcpy(out_wav + 36, "data", 4);
    stems_put_u32_le(out_wav + 40, data_bytes);

    if (data_bytes > 0) {
        memcpy(out_wav + 44, pcm16, data_bytes);
    }
    *out_len = total_bytes;
    return 0;
}

extern "C" int awzeal_stems_float_to_pcm16_gpu(
    const float *planar_f32_host,
    int          channels,
    size_t       num_samples,
    int16_t     *out_pcm16_host,
    int          device_id
) {
    if (!planar_f32_host || !out_pcm16_host || channels <= 0 || channels > 8 || num_samples == 0) {
        return -1;
    }
    if (cudaSetDevice(device_id >= 0 ? device_id : 0) != cudaSuccess) return -2;

    size_t f32_bytes = (size_t)channels * num_samples * sizeof(float);
    size_t pcm_bytes = (size_t)channels * num_samples * sizeof(int16_t);
    float   *d_in  = nullptr;
    int16_t *d_out = nullptr;
    if (cudaMalloc(&d_in, f32_bytes) != cudaSuccess ||
        cudaMalloc(&d_out, pcm_bytes) != cudaSuccess) {
        if (d_in) cudaFree(d_in);
        if (d_out) cudaFree(d_out);
        return -3;
    }

    int rc = 0;
    if (cudaMemcpy(d_in, planar_f32_host, f32_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        rc = -4;
    } else {
        int blocks = (int)((num_samples + 255u) / 256u);
        k_stems_f32_to_pcm16<<<blocks, 256>>>(d_in, d_out, channels, num_samples);
        if (cudaDeviceSynchronize() != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            rc = -5;
        } else if (cudaMemcpy(out_pcm16_host, d_out, pcm_bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            rc = -6;
        }
    }
    cudaFree(d_in);
    cudaFree(d_out);
    return rc;
}

/* ============================================================================
 * 3. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int stems_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static int stems_maybe_set_shape(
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

static void stems_free_gpu(StemsCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_sep_in_pcm16)  { cudaFree(ctx->d_sep_in_pcm16);  ctx->d_sep_in_pcm16 = nullptr; }
    if (ctx->d_sep_mix_f32)   { cudaFree(ctx->d_sep_mix_f32);   ctx->d_sep_mix_f32 = nullptr; }
    if (ctx->d_sep_mix_f16)   { cudaFree(ctx->d_sep_mix_f16);   ctx->d_sep_mix_f16 = nullptr; }
    if (ctx->d_sep_stems_f32) { cudaFree(ctx->d_sep_stems_f32); ctx->d_sep_stems_f32 = nullptr; }
    if (ctx->d_sep_stems_f16) { cudaFree(ctx->d_sep_stems_f16); ctx->d_sep_stems_f16 = nullptr; }
    if (ctx->d_sep_out_pcm16) { cudaFree(ctx->d_sep_out_pcm16); ctx->d_sep_out_pcm16 = nullptr; }

    if (ctx->d_sfx_cond)      { cudaFree(ctx->d_sfx_cond);      ctx->d_sfx_cond = nullptr; }
    if (ctx->d_sfx_cond_f16)  { cudaFree(ctx->d_sfx_cond_f16);  ctx->d_sfx_cond_f16 = nullptr; }
    if (ctx->d_sfx_x)         { cudaFree(ctx->d_sfx_x);         ctx->d_sfx_x = nullptr; }
    if (ctx->d_sfx_x_f16)     { cudaFree(ctx->d_sfx_x_f16);     ctx->d_sfx_x_f16 = nullptr; }
    if (ctx->d_sfx_v)         { cudaFree(ctx->d_sfx_v);         ctx->d_sfx_v = nullptr; }
    if (ctx->d_sfx_v_f16)     { cudaFree(ctx->d_sfx_v_f16);     ctx->d_sfx_v_f16 = nullptr; }
    if (ctx->d_sfx_t)         { cudaFree(ctx->d_sfx_t);         ctx->d_sfx_t = nullptr; }
    if (ctx->d_sfx_t_f16)     { cudaFree(ctx->d_sfx_t_f16);     ctx->d_sfx_t_f16 = nullptr; }
    if (ctx->d_sfx_cfg)       { cudaFree(ctx->d_sfx_cfg);       ctx->d_sfx_cfg = nullptr; }
    if (ctx->d_sfx_cfg_f16)   { cudaFree(ctx->d_sfx_cfg_f16);   ctx->d_sfx_cfg_f16 = nullptr; }
    if (ctx->d_sfx_audio_f32) { cudaFree(ctx->d_sfx_audio_f32); ctx->d_sfx_audio_f32 = nullptr; }
    if (ctx->d_sfx_audio_f16) { cudaFree(ctx->d_sfx_audio_f16); ctx->d_sfx_audio_f16 = nullptr; }
    if (ctx->d_sfx_pcm16)     { cudaFree(ctx->d_sfx_pcm16);     ctx->d_sfx_pcm16 = nullptr; }

    delete ctx->vae_ctx;    ctx->vae_ctx = nullptr;
    delete ctx->vae_engine; ctx->vae_engine = nullptr;
    delete ctx->dit_ctx;    ctx->dit_ctx = nullptr;
    delete ctx->dit_engine; ctx->dit_engine = nullptr;
    delete ctx->sep_ctx;    ctx->sep_ctx = nullptr;
    delete ctx->sep_engine; ctx->sep_engine = nullptr;
    delete ctx->runtime;    ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int stems_load_gpu(StemsCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_stems_trt_logger);
    if (!ctx->runtime) {
        stems_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: sep_net (4-stem separator) */
    ctx->sep_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.sep_net_offset, (size_t)ctx->hdr.sep_net_size
    );
    if (!ctx->sep_engine) { stems_free_gpu(ctx); return -5; }
    ctx->sep_ctx = ctx->sep_engine->createExecutionContext();
    if (!ctx->sep_ctx) { stems_free_gpu(ctx); return -6; }

    ctx->sep_in_name  = stems_engine_has_tensor(ctx->sep_engine, "mix") ? "mix" : ctx->sep_engine->getIOTensorName(0);
    ctx->sep_out_name = stems_engine_has_tensor(ctx->sep_engine, "stems") ? "stems" : ctx->sep_engine->getIOTensorName(1);
    ctx->sep_is_fp16  = (ctx->sep_engine->getTensorDataType(ctx->sep_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 1: sfx_dit (Foley/SFX Rectified-Flow DiT) */
    ctx->dit_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.sfx_dit_offset, (size_t)ctx->hdr.sfx_dit_size
    );
    if (!ctx->dit_engine) { stems_free_gpu(ctx); return -7; }
    ctx->dit_ctx = ctx->dit_engine->createExecutionContext();
    if (!ctx->dit_ctx) { stems_free_gpu(ctx); return -8; }

    ctx->dit_x_name    = stems_engine_has_tensor(ctx->dit_engine, "x") ? "x" : "hidden_states";
    ctx->dit_t_name    = stems_engine_has_tensor(ctx->dit_engine, "t") ? "t" : "timestep";
    ctx->dit_cond_name = stems_engine_has_tensor(ctx->dit_engine, "cond") ? "cond" : "encoder_hidden_states";
    ctx->dit_cfg_name  = stems_engine_has_tensor(ctx->dit_engine, "cfg") ? "cfg" : nullptr;
    ctx->dit_out_name  = stems_engine_has_tensor(ctx->dit_engine, "v_pred") ? "v_pred" : "velocity";
    ctx->sfx_dit_has_cfg = (ctx->dit_cfg_name != nullptr) ? 1 : 0;
    ctx->sfx_dit_is_fp16 = (ctx->dit_engine->getTensorDataType(ctx->dit_x_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 2: sfx_vae (48 kHz stereo Foley/SFX VAE decoder) */
    ctx->vae_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.sfx_vae_offset, (size_t)ctx->hdr.sfx_vae_size
    );
    if (!ctx->vae_engine) { stems_free_gpu(ctx); return -9; }
    ctx->vae_ctx = ctx->vae_engine->createExecutionContext();
    if (!ctx->vae_ctx) { stems_free_gpu(ctx); return -10; }

    ctx->vae_in_name  = stems_engine_has_tensor(ctx->vae_engine, "latent") ? "latent" : ctx->vae_engine->getIOTensorName(0);
    ctx->vae_out_name = stems_engine_has_tensor(ctx->vae_engine, "audio") ? "audio" : ctx->vae_engine->getIOTensorName(1);
    ctx->sfx_vae_is_fp16 = (ctx->vae_engine->getTensorDataType(ctx->vae_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t sep_in_pcm_bytes  = ctx->sep_mix_elems * sizeof(int16_t);
    size_t sep_mix_f32_bytes = ctx->sep_mix_elems * sizeof(float);
    size_t sep_mix_f16_bytes = ctx->sep_mix_elems * sizeof(__half);
    size_t sep_out_f32_bytes = ctx->sep_stems_elems * sizeof(float);
    size_t sep_out_f16_bytes = ctx->sep_stems_elems * sizeof(__half);
    size_t sep_out_pcm_bytes = ctx->sep_stems_elems * sizeof(int16_t);

    size_t cond_elems       = (size_t)ctx->hdr.sfx_max_cond_len * (size_t)ctx->hdr.sfx_cond_dim;
    size_t cond_f32_bytes   = cond_elems * sizeof(float);
    size_t cond_f16_bytes   = cond_elems * sizeof(__half);
    size_t lat_f32_bytes    = ctx->sfx_max_lat_elems * sizeof(float);
    size_t lat_f16_bytes    = ctx->sfx_max_lat_elems * sizeof(__half);
    size_t aud_f32_bytes    = ctx->sfx_max_aud_elems * sizeof(float);
    size_t aud_f16_bytes    = ctx->sfx_max_aud_elems * sizeof(__half);
    size_t aud_pcm_bytes    = ctx->sfx_max_aud_elems * sizeof(int16_t);

    if (cudaMalloc(&ctx->d_sep_in_pcm16, sep_in_pcm_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_sep_mix_f32, sep_mix_f32_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_sep_out_pcm16, sep_out_pcm_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_sfx_cond, cond_f32_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_sfx_x, lat_f32_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_sfx_v, lat_f32_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_sfx_t, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_sfx_cfg, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_sfx_pcm16, aud_pcm_bytes) != cudaSuccess) {
        stems_free_gpu(ctx);
        return -11;
    }

    size_t scratch = sep_in_pcm_bytes + sep_mix_f32_bytes + sep_out_pcm_bytes
                   + cond_f32_bytes + 2u * lat_f32_bytes + 2u * sizeof(float)
                   + aud_pcm_bytes;

    if (ctx->sep_is_fp16) {
        if (cudaMalloc(&ctx->d_sep_mix_f16, sep_mix_f16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_sep_stems_f16, sep_out_f16_bytes) != cudaSuccess) {
            stems_free_gpu(ctx);
            return -12;
        }
        scratch += sep_mix_f16_bytes + sep_out_f16_bytes;
    } else {
        if (cudaMalloc(&ctx->d_sep_stems_f32, sep_out_f32_bytes) != cudaSuccess) {
            stems_free_gpu(ctx);
            return -12;
        }
        scratch += sep_out_f32_bytes;
    }

    if (ctx->sfx_dit_is_fp16 || ctx->sfx_vae_is_fp16) {
        if (cudaMalloc(&ctx->d_sfx_x_f16, lat_f16_bytes) != cudaSuccess) {
            stems_free_gpu(ctx);
            return -13;
        }
        scratch += lat_f16_bytes;
    }
    if (ctx->sfx_dit_is_fp16) {
        if (cudaMalloc(&ctx->d_sfx_cond_f16, cond_f16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_sfx_v_f16, lat_f16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_sfx_t_f16, sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&ctx->d_sfx_cfg_f16, sizeof(__half)) != cudaSuccess) {
            stems_free_gpu(ctx);
            return -14;
        }
        scratch += cond_f16_bytes + lat_f16_bytes + 2u * sizeof(__half);
    }
    if (ctx->sfx_vae_is_fp16) {
        if (cudaMalloc(&ctx->d_sfx_audio_f16, aud_f16_bytes) != cudaSuccess) {
            stems_free_gpu(ctx);
            return -15;
        }
        scratch += aud_f16_bytes;
    } else {
        if (cudaMalloc(&ctx->d_sfx_audio_f32, aud_f32_bytes) != cudaSuccess) {
            stems_free_gpu(ctx);
            return -15;
        }
        scratch += aud_f32_bytes;
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->sep_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.sep_net_size
               + (size_t)ctx->dit_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.sfx_dit_size
               + (size_t)ctx->vae_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.sfx_vae_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 4. Public C ABI (Lifecycle, 4-Stem Separation, 48 kHz Foley/SFX Generation)
 * ============================================================================ */

extern "C" void *awzeal_stems_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwstHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwstHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwstHeaderV1));
    if (hdr.magic != AWST_MAGIC || hdr.version != AWST_VERSION) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.sep_net_size == 0 || hdr.sfx_dit_size == 0 || hdr.sfx_vae_size == 0 ||
        hdr.sep_net_offset + hdr.sep_net_size > sz ||
        hdr.sfx_dit_offset + hdr.sfx_dit_size > sz ||
        hdr.sfx_vae_offset + hdr.sfx_vae_size > sz) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.sample_rate == 0 || hdr.audio_channels == 0 || hdr.audio_channels > 8 ||
        hdr.num_stems != AWZEAL_STEMS_NUM_STEMS || hdr.sep_chunk_samples == 0 ||
        hdr.sfx_latent_ch == 0 || hdr.sfx_latent_rate == 0 || hdr.sfx_max_frames == 0 ||
        hdr.sfx_cond_dim == 0 || hdr.sfx_max_cond_len == 0 ||
        (hdr.sample_rate % hdr.sfx_latent_rate) != 0) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }

    StemsCtx *ctx = (StemsCtx *)calloc(1, sizeof(StemsCtx));
    if (!ctx) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }

    ctx->fd = fd;
    ctx->device_id = (device_id >= 0) ? device_id : 0;
    ctx->mmap_base = base;
    ctx->mmap_size = sz;
    ctx->hdr = hdr;

    ctx->hop_samples       = hdr.sample_rate / hdr.sfx_latent_rate;
    ctx->sep_mix_elems     = (size_t)hdr.audio_channels * (size_t)hdr.sep_chunk_samples;
    ctx->sep_stems_elems   = (size_t)hdr.num_stems * ctx->sep_mix_elems;
    ctx->sfx_max_lat_elems = (size_t)hdr.sfx_latent_ch * (size_t)hdr.sfx_max_frames;
    ctx->sfx_max_samples   = (size_t)hdr.sfx_max_frames * (size_t)ctx->hop_samples;
    ctx->sfx_max_aud_elems = (size_t)hdr.audio_channels * ctx->sfx_max_samples;

    if (stems_load_gpu(ctx) != 0) {
        munmap(base, sz);
        close(fd);
        free(ctx);
        return nullptr;
    }
    return (void *)ctx;
}

extern "C" int awzeal_stems_reload(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    return stems_load_gpu((StemsCtx *)ctx_ptr);
}

extern "C" int awzeal_stems_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((StemsCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_stems_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    StemsCtx *ctx = (StemsCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_stems_get_info(
    void *ctx_ptr,
    int  *out_sample_rate,
    int  *out_audio_channels,
    int  *out_num_stems,
    int  *out_sep_chunk_samples,
    int  *out_sfx_latent_ch,
    int  *out_sfx_latent_rate,
    int  *out_sfx_max_frames,
    int  *out_sfx_cond_dim,
    int  *out_sfx_max_cond_len,
    int  *out_sfx_default_steps
) {
    if (!ctx_ptr) return -1;
    StemsCtx *ctx = (StemsCtx *)ctx_ptr;
    if (out_sample_rate)       *out_sample_rate       = (int)ctx->hdr.sample_rate;
    if (out_audio_channels)    *out_audio_channels    = (int)ctx->hdr.audio_channels;
    if (out_num_stems)         *out_num_stems         = (int)ctx->hdr.num_stems;
    if (out_sep_chunk_samples) *out_sep_chunk_samples = (int)ctx->hdr.sep_chunk_samples;
    if (out_sfx_latent_ch)     *out_sfx_latent_ch     = (int)ctx->hdr.sfx_latent_ch;
    if (out_sfx_latent_rate)   *out_sfx_latent_rate   = (int)ctx->hdr.sfx_latent_rate;
    if (out_sfx_max_frames)    *out_sfx_max_frames    = (int)ctx->hdr.sfx_max_frames;
    if (out_sfx_cond_dim)      *out_sfx_cond_dim      = (int)ctx->hdr.sfx_cond_dim;
    if (out_sfx_max_cond_len)  *out_sfx_max_cond_len  = (int)ctx->hdr.sfx_max_cond_len;
    if (out_sfx_default_steps) *out_sfx_default_steps = (int)ctx->hdr.sfx_default_steps;
    return 0;
}

extern "C" void awzeal_stems_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    stems_free_gpu((StemsCtx *)ctx_ptr);
}

extern "C" void awzeal_stems_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    StemsCtx *ctx = (StemsCtx *)ctx_ptr;
    stems_free_gpu(ctx);
    if (ctx->mmap_base && ctx->mmap_size > 0) {
        munmap(ctx->mmap_base, ctx->mmap_size);
        ctx->mmap_base = nullptr;
        ctx->mmap_size = 0;
    }
    if (ctx->fd >= 0) {
        close(ctx->fd);
        ctx->fd = -1;
    }
    free(ctx);
}

static int stems_run_sep_chunk(
    StemsCtx     *ctx,
    size_t        valid_samples,
    int16_t      *dst_stems[4],
    size_t        dst_sample_offset
) {
    int ch = (int)ctx->hdr.audio_channels;
    size_t chunk = (size_t)ctx->hdr.sep_chunk_samples;

    nvinfer1::Dims mix_dims{3, {1, (int64_t)ch, (int64_t)chunk}};
    if (!stems_maybe_set_shape(ctx->sep_engine, ctx->sep_ctx, ctx->sep_in_name, mix_dims)) {
        return -20;
    }

    if (ctx->sep_is_fp16) {
        int blocks_c = (int)((ctx->sep_mix_elems + 255u) / 256u);
        k_stems_f32_to_f16<<<blocks_c, 256, 0, ctx->stream>>>(
            ctx->d_sep_mix_f32, ctx->d_sep_mix_f16, ctx->sep_mix_elems
        );
        ctx->sep_ctx->setTensorAddress(ctx->sep_in_name,  ctx->d_sep_mix_f16);
        ctx->sep_ctx->setTensorAddress(ctx->sep_out_name, ctx->d_sep_stems_f16);
        if (!ctx->sep_ctx->enqueueV3(ctx->stream)) return -21;

        int blocks_s = (int)((chunk + 255u) / 256u);
        k_stems_4stem_f16_to_pcm16<<<blocks_s, 256, 0, ctx->stream>>>(
            ctx->d_sep_stems_f16, ctx->d_sep_out_pcm16, (int)ctx->hdr.num_stems, ch, chunk
        );
    } else {
        ctx->sep_ctx->setTensorAddress(ctx->sep_in_name,  ctx->d_sep_mix_f32);
        ctx->sep_ctx->setTensorAddress(ctx->sep_out_name, ctx->d_sep_stems_f32);
        if (!ctx->sep_ctx->enqueueV3(ctx->stream)) return -21;

        int blocks_s = (int)((chunk + 255u) / 256u);
        k_stems_4stem_f32_to_pcm16<<<blocks_s, 256, 0, ctx->stream>>>(
            ctx->d_sep_stems_f32, ctx->d_sep_out_pcm16, (int)ctx->hdr.num_stems, ch, chunk
        );
    }

    size_t stem_stride = chunk * (size_t)ch;
    size_t copy_bytes  = valid_samples * (size_t)ch * sizeof(int16_t);
    for (int st = 0; st < 4; st++) {
        if (cudaMemcpyAsync(
                dst_stems[st] + dst_sample_offset * (size_t)ch,
                ctx->d_sep_out_pcm16 + (size_t)st * stem_stride,
                copy_bytes,
                cudaMemcpyDeviceToHost,
                ctx->stream) != cudaSuccess) {
            return -22;
        }
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -23;
    }
    return 0;
}

extern "C" int awzeal_stems_separate_pcm16(
    void          *ctx_ptr,
    const int16_t *in_pcm16,
    size_t         num_samples,
    volatile int  *preempt_flag,
    int16_t       *out_stem0_pcm16,
    int16_t       *out_stem1_pcm16,
    int16_t       *out_stem2_pcm16,
    int16_t       *out_stem3_pcm16,
    size_t        *out_samples_per_stem
) {
    if (!ctx_ptr || !in_pcm16 || num_samples == 0 ||
        !out_stem0_pcm16 || !out_stem1_pcm16 || !out_stem2_pcm16 || !out_stem3_pcm16) {
        return -1;
    }
    StemsCtx *ctx = (StemsCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_STEMS_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;

    int16_t *dst_stems[4] = {out_stem0_pcm16, out_stem1_pcm16, out_stem2_pcm16, out_stem3_pcm16};
    int ch = (int)ctx->hdr.audio_channels;
    size_t chunk = (size_t)ctx->hdr.sep_chunk_samples;
    size_t offset = 0;

    while (offset < num_samples) {
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_STEMS_ERR_PREEMPTED;
        }

        size_t take = (num_samples - offset > chunk) ? chunk : (num_samples - offset);
        size_t take_bytes = take * (size_t)ch * sizeof(int16_t);
        if (take < chunk) {
            cudaMemsetAsync(ctx->d_sep_in_pcm16, 0, ctx->sep_mix_elems * sizeof(int16_t), ctx->stream);
        }
        if (cudaMemcpyAsync(
                ctx->d_sep_in_pcm16,
                in_pcm16 + offset * (size_t)ch,
                take_bytes,
                cudaMemcpyHostToDevice,
                ctx->stream) != cudaSuccess) {
            return -10;
        }

        int blocks = (int)((chunk + 255u) / 256u);
        k_stems_pcm16_to_f32<<<blocks, 256, 0, ctx->stream>>>(
            ctx->d_sep_in_pcm16, ctx->d_sep_mix_f32, ch, chunk
        );

        int rc = stems_run_sep_chunk(ctx, take, dst_stems, offset);
        if (rc != 0) return rc;

        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_STEMS_ERR_PREEMPTED;
        }
        offset += take;
    }

    if (out_samples_per_stem) *out_samples_per_stem = num_samples;
    return 0;
}

extern "C" int awzeal_stems_separate_f32(
    void         *ctx_ptr,
    const float  *in_planar_f32,
    size_t        num_samples,
    volatile int *preempt_flag,
    int16_t      *out_stem0_pcm16,
    int16_t      *out_stem1_pcm16,
    int16_t      *out_stem2_pcm16,
    int16_t      *out_stem3_pcm16,
    size_t       *out_samples_per_stem
) {
    if (!ctx_ptr || !in_planar_f32 || num_samples == 0 ||
        !out_stem0_pcm16 || !out_stem1_pcm16 || !out_stem2_pcm16 || !out_stem3_pcm16) {
        return -1;
    }
    StemsCtx *ctx = (StemsCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_STEMS_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;

    int16_t *dst_stems[4] = {out_stem0_pcm16, out_stem1_pcm16, out_stem2_pcm16, out_stem3_pcm16};
    int ch = (int)ctx->hdr.audio_channels;
    size_t chunk = (size_t)ctx->hdr.sep_chunk_samples;
    size_t offset = 0;

    while (offset < num_samples) {
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_STEMS_ERR_PREEMPTED;
        }

        size_t take = (num_samples - offset > chunk) ? chunk : (num_samples - offset);
        if (take < chunk) {
            cudaMemsetAsync(ctx->d_sep_mix_f32, 0, ctx->sep_mix_elems * sizeof(float), ctx->stream);
        }
        for (int c = 0; c < ch; c++) {
            if (cudaMemcpyAsync(
                    ctx->d_sep_mix_f32 + (size_t)c * chunk,
                    in_planar_f32 + (size_t)c * num_samples + offset,
                    take * sizeof(float),
                    cudaMemcpyHostToDevice,
                    ctx->stream) != cudaSuccess) {
                return -10;
            }
        }

        int rc = stems_run_sep_chunk(ctx, take, dst_stems, offset);
        if (rc != 0) return rc;

        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_STEMS_ERR_PREEMPTED;
        }
        offset += take;
    }

    if (out_samples_per_stem) *out_samples_per_stem = num_samples;
    return 0;
}

extern "C" int awzeal_stems_generate_sfx(
    void         *ctx_ptr,
    const float  *cond_ptr,
    int           cond_len,
    int           num_frames,
    int           steps,
    uint64_t      seed,
    float         cfg,
    volatile int *preempt_flag,
    int16_t      *out_pcm16,
    size_t        out_pcm16_cap_samples,
    size_t       *out_num_samples
) {
    if (!ctx_ptr || !cond_ptr || !out_pcm16 || !out_num_samples) return -1;
    StemsCtx *ctx = (StemsCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (cond_len <= 0 || (uint32_t)cond_len > ctx->hdr.sfx_max_cond_len) return -3;
    if (num_frames <= 0 || (uint32_t)num_frames > ctx->hdr.sfx_max_frames) return -4;

    size_t req_samples = (size_t)num_frames * (size_t)ctx->hop_samples;
    if (out_pcm16_cap_samples < req_samples) {
        *out_num_samples = req_samples;
        return -5;
    }

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_STEMS_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -6;

    if (steps < 1) steps = (int)(ctx->hdr.sfx_default_steps > 0 ? ctx->hdr.sfx_default_steps : 8u);
    if (steps > 64) steps = 64;

    /* 1. Upload conditioning */
    size_t cond_elems = (size_t)cond_len * (size_t)ctx->hdr.sfx_cond_dim;
    if (cudaMemcpyAsync(ctx->d_sfx_cond, cond_ptr, cond_elems * sizeof(float),
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -7;
    }
    if (ctx->sfx_dit_is_fp16) {
        k_stems_f32_to_f16<<<(int)((cond_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_sfx_cond, ctx->d_sfx_cond_f16, cond_elems
        );
    }

    /* 2. Deterministic Gaussian latent x_0 ~ N(0, I) [1, C_lat, num_frames] */
    size_t lat_elems = (size_t)ctx->hdr.sfx_latent_ch * (size_t)num_frames;
    uint64_t rng_seed = seed ? seed : 0x5354454D53465831ULL;
    size_t n_pairs = (lat_elems + 1u) / 2u;
    k_stems_init_noise<<<(int)((n_pairs + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_sfx_x, lat_elems, rng_seed, 1.0f
    );

    /* 3. Bind sfx_dit tensors */
    nvinfer1::Dims x_dims{3, {1, (int64_t)ctx->hdr.sfx_latent_ch, (int64_t)num_frames}};
    nvinfer1::Dims t_dims{1, {1}};
    nvinfer1::Dims c_dims{3, {1, (int64_t)cond_len, (int64_t)ctx->hdr.sfx_cond_dim}};

    if (!stems_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_x_name, x_dims) ||
        !stems_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_t_name, t_dims) ||
        !stems_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_cond_name, c_dims)) {
        return -10;
    }

    if (ctx->sfx_dit_is_fp16) {
        ctx->dit_ctx->setTensorAddress(ctx->dit_x_name,    ctx->d_sfx_x_f16);
        ctx->dit_ctx->setTensorAddress(ctx->dit_t_name,    ctx->d_sfx_t_f16);
        ctx->dit_ctx->setTensorAddress(ctx->dit_cond_name, ctx->d_sfx_cond_f16);
        ctx->dit_ctx->setTensorAddress(ctx->dit_out_name,  ctx->d_sfx_v_f16);
    } else {
        ctx->dit_ctx->setTensorAddress(ctx->dit_x_name,    ctx->d_sfx_x);
        ctx->dit_ctx->setTensorAddress(ctx->dit_t_name,    ctx->d_sfx_t);
        ctx->dit_ctx->setTensorAddress(ctx->dit_cond_name, ctx->d_sfx_cond);
        ctx->dit_ctx->setTensorAddress(ctx->dit_out_name,  ctx->d_sfx_v);
    }

    if (ctx->sfx_dit_has_cfg) {
        if (!stems_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_cfg_name, t_dims)) return -11;
        if (ctx->sfx_dit_is_fp16) {
            __half g_h = __float2half(cfg);
            cudaMemcpyAsync(ctx->d_sfx_cfg_f16, &g_h, sizeof(__half), cudaMemcpyHostToDevice, ctx->stream);
            ctx->dit_ctx->setTensorAddress(ctx->dit_cfg_name, ctx->d_sfx_cfg_f16);
        } else {
            cudaMemcpyAsync(ctx->d_sfx_cfg, &cfg, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
            ctx->dit_ctx->setTensorAddress(ctx->dit_cfg_name, ctx->d_sfx_cfg);
        }
    }

    /* 4. Rectified-Flow Euler loop with step-level atomic P0 preemption */
    int blocks_lat = (int)((lat_elems + 255u) / 256u);
    for (int s = 0; s < steps; s++) {
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_STEMS_ERR_PREEMPTED;
        }

        float t_cur  = 1.0f - (float)s / (float)steps;
        float t_next = 1.0f - (float)(s + 1) / (float)steps;
        float dt     = t_next - t_cur;

        if (ctx->sfx_dit_is_fp16) {
            k_stems_f32_to_f16<<<blocks_lat, 256, 0, ctx->stream>>>(ctx->d_sfx_x, ctx->d_sfx_x_f16, lat_elems);
            __half t_h = __float2half(t_cur);
            cudaMemcpyAsync(ctx->d_sfx_t_f16, &t_h, sizeof(__half), cudaMemcpyHostToDevice, ctx->stream);
            if (!ctx->dit_ctx->enqueueV3(ctx->stream)) return -12;
            k_stems_f16_to_f32<<<blocks_lat, 256, 0, ctx->stream>>>(ctx->d_sfx_v_f16, ctx->d_sfx_v, lat_elems);
        } else {
            cudaMemcpyAsync(ctx->d_sfx_t, &t_cur, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
            if (!ctx->dit_ctx->enqueueV3(ctx->stream)) return -12;
        }

        k_stems_flow_step<<<blocks_lat, 256, 0, ctx->stream>>>(ctx->d_sfx_x, ctx->d_sfx_v, dt, lat_elems);

        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            return -13;
        }
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_STEMS_ERR_PREEMPTED;
        }
    }

    /* 5. 48 kHz Stereo SFX VAE Decoder + CUDA Float-to-PCM16 Stereo Kernel */
    if (!stems_maybe_set_shape(ctx->vae_engine, ctx->vae_ctx, ctx->vae_in_name, x_dims)) return -14;

    int ch = (int)ctx->hdr.audio_channels;
    int blocks_aud = (int)((req_samples + 255u) / 256u);

    if (ctx->sfx_vae_is_fp16) {
        k_stems_f32_to_f16<<<blocks_lat, 256, 0, ctx->stream>>>(ctx->d_sfx_x, ctx->d_sfx_x_f16, lat_elems);
        ctx->vae_ctx->setTensorAddress(ctx->vae_in_name,  ctx->d_sfx_x_f16);
        ctx->vae_ctx->setTensorAddress(ctx->vae_out_name, ctx->d_sfx_audio_f16);
        if (!ctx->vae_ctx->enqueueV3(ctx->stream)) return -15;
        k_stems_f16_to_pcm16<<<blocks_aud, 256, 0, ctx->stream>>>(
            ctx->d_sfx_audio_f16, ctx->d_sfx_pcm16, ch, req_samples
        );
    } else {
        ctx->vae_ctx->setTensorAddress(ctx->vae_in_name,  ctx->d_sfx_x);
        ctx->vae_ctx->setTensorAddress(ctx->vae_out_name, ctx->d_sfx_audio_f32);
        if (!ctx->vae_ctx->enqueueV3(ctx->stream)) return -15;
        k_stems_f32_to_pcm16<<<blocks_aud, 256, 0, ctx->stream>>>(
            ctx->d_sfx_audio_f32, ctx->d_sfx_pcm16, ch, req_samples
        );
    }

    size_t copy_bytes = req_samples * (size_t)ch * sizeof(int16_t);
    if (cudaMemcpyAsync(out_pcm16, ctx->d_sfx_pcm16, copy_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -16;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -17;
    }

    *out_num_samples = req_samples;
    return 0;
}

/* ============================================================================
 * 5. Native TensorRT 10.13 Self-Test AWST v1 Bundle Builder (<120 MiB VRAM)
 * ============================================================================ */

static uint64_t stems_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void stems_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((stems_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(stems_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r  = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t stems_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_stems_build_selftest_plan(
    const char *out_path,
    int         sample_rate,
    int         audio_channels,
    int         sep_chunk_samples,
    int         sfx_latent_ch,
    int         sfx_latent_rate,
    int         sfx_max_frames,
    int         sfx_cond_dim,
    int         sfx_max_cond_len,
    int         fp16
) {
    if (!out_path || sample_rate <= 0 || audio_channels <= 0 || audio_channels > 8 ||
        sep_chunk_samples <= 0 || sfx_latent_ch <= 0 || sfx_latent_rate <= 0 ||
        sfx_max_frames <= 0 || sfx_cond_dim <= 0 || sfx_max_cond_len <= 0 ||
        (sample_rate % sfx_latent_rate) != 0) {
        return -1;
    }

    int hop = sample_rate / sfx_latent_rate;
    uint64_t rng_state = 20261204ULL;

    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_stems_trt_logger);
    if (!builder) return -2;

    auto build_engine = [&](auto &&fn, std::vector<uint8_t> &out_bytes) -> int {
        nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
        if (!net) return -1;
        nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
        if (!cfg) { delete net; return -2; }
        cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 128ULL << 20);
        if (fp16 && builder->platformHasFastFp16()) {
            cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
        }
        fn(builder, net, cfg);
        nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
        delete cfg;
        delete net;
        if (!mem || mem->size() == 0) {
            delete mem;
            return -3;
        }
        out_bytes.resize(mem->size());
        memcpy(out_bytes.data(), mem->data(), mem->size());
        delete mem;
        return 0;
    };

    std::vector<uint8_t> sep_blob, dit_blob, vae_blob;

    /* Engine 0: sep_net — 4-stem stereo time-domain filterbank separator
     * Input:  mix   [1, audio_channels, sep_chunk_samples]
     * Output: stems [1, 4, audio_channels, sep_chunk_samples]
     */
    const int out_ch_sep = (int)AWZEAL_STEMS_NUM_STEMS * audio_channels;
    std::vector<float> sep_w((size_t)out_ch_sep * (size_t)audio_channels * 5u, 0.0f);
    std::vector<float> sep_b((size_t)out_ch_sep, 0.0f);
    /* Distinct FIR kernels per stem so vocals, drums, bass, other are spectrally distinct */
    const float stem_taps[4][5] = {
        { -0.15f,  0.35f,  0.60f,  0.35f, -0.15f }, /* vocals (mid-band) */
        { -0.35f,  0.45f,  0.80f, -0.45f,  0.20f }, /* drums  (transient/high) */
        {  0.22f,  0.26f,  0.30f,  0.26f,  0.22f }, /* bass   (low-pass) */
        {  0.10f, -0.25f,  0.55f,  0.15f, -0.20f }  /* other  (residual/harmonic) */
    };
    for (int st = 0; st < 4; st++) {
        for (int c = 0; c < audio_channels; c++) {
            int oc = st * audio_channels + c;
            for (int ic = 0; ic < audio_channels; ic++) {
                float cross = (ic == c) ? 1.0f : 0.12f;
                for (int k = 0; k < 5; k++) {
                    size_t idx = ((size_t)oc * (size_t)audio_channels + (size_t)ic) * 5u + (size_t)k;
                    sep_w[idx] = stem_taps[st][k] * cross;
                }
            }
            sep_b[(size_t)oc] = 0.005f * (float)(st - 1);
        }
    }

    int rc = build_engine([&](nvinfer1::IBuilder *, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *) {
        auto *mix = net->addInput("mix", nvinfer1::DataType::kFLOAT,
                                  nvinfer1::Dims{3, {1, audio_channels, sep_chunk_samples}});
        auto *sh_in = net->addShuffle(*mix);
        sh_in->setReshapeDimensions(nvinfer1::Dims{4, {1, audio_channels, 1, sep_chunk_samples}});

        auto *conv = net->addConvolutionNd(
            *sh_in->getOutput(0), out_ch_sep, nvinfer1::Dims{2, {1, 5}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, sep_w.data(), (int64_t)sep_w.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, sep_b.data(), (int64_t)sep_b.size()}
        );
        conv->setPaddingNd(nvinfer1::Dims{2, {0, 2}});

        auto *act = net->addActivation(*conv->getOutput(0), nvinfer1::ActivationType::kTANH);
        auto *sh_out = net->addShuffle(*act->getOutput(0));
        sh_out->setReshapeDimensions(nvinfer1::Dims{4, {1, (int64_t)AWZEAL_STEMS_NUM_STEMS, audio_channels, sep_chunk_samples}});
        sh_out->getOutput(0)->setName("stems");
        net->markOutput(*sh_out->getOutput(0));
    }, sep_blob);
    if (rc != 0) { delete builder; return -3; }

    /* Engine 1: sfx_dit — Rectified-Flow Foley/SFX DiT step
     * Inputs:  x    [1, sfx_latent_ch, T]
     *          t    [1]
     *          cond [1, L, sfx_cond_dim]
     *          cfg  [1]
     * Output:  v_pred [1, sfx_latent_ch, T]
     */
    std::vector<float> dit_conv_w((size_t)sfx_latent_ch * (size_t)sfx_latent_ch * 3u);
    std::vector<float> dit_conv_b((size_t)sfx_latent_ch, 0.0f);
    std::vector<float> dit_cproj_w((size_t)sfx_cond_dim * (size_t)sfx_latent_ch);
    std::vector<float> dit_gain(1, 0.08f);
    stems_fill_normal(dit_conv_w, 0.08f, &rng_state);
    stems_fill_normal(dit_cproj_w, 0.10f, &rng_state);

    rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *x    = net->addInput("x",    nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, sfx_latent_ch, -1}});
        auto *t    = net->addInput("t",    nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {1}});
        auto *cond = net->addInput("cond", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, sfx_cond_dim}});
        auto *g    = net->addInput("cfg",  nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {1}});

        auto *prof = b->createOptimizationProfile();
        int opt_t = (sfx_max_frames / 2) > 0 ? (sfx_max_frames / 2) : 1;
        int opt_l = (sfx_max_cond_len / 2) > 0 ? (sfx_max_cond_len / 2) : 1;
        prof->setDimensions("x", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, sfx_latent_ch, 1}});
        prof->setDimensions("x", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, sfx_latent_ch, opt_t}});
        prof->setDimensions("x", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, sfx_latent_ch, sfx_max_frames}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, sfx_cond_dim}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_l, sfx_cond_dim}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, sfx_max_cond_len, sfx_cond_dim}});
        cfg->addOptimizationProfile(prof);

        auto *x4 = net->addShuffle(*x);
        x4->setReshapeDimensions(nvinfer1::Dims{4, {1, sfx_latent_ch, 1, -1}});

        auto *conv = net->addConvolutionNd(
            *x4->getOutput(0), sfx_latent_ch, nvinfer1::Dims{2, {1, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dit_conv_w.data(), (int64_t)dit_conv_w.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dit_conv_b.data(), (int64_t)dit_conv_b.size()}
        );
        conv->setPaddingNd(nvinfer1::Dims{2, {0, 1}});

        auto *red = net->addReduce(*cond, nvinfer1::ReduceOperation::kAVG, 1u << 1, false);
        auto *cproj = net->addConstant(
            nvinfer1::Dims{2, {sfx_cond_dim, sfx_latent_ch}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dit_cproj_w.data(), (int64_t)dit_cproj_w.size()}
        );
        auto *mm = net->addMatrixMultiply(*red->getOutput(0), nvinfer1::MatrixOperation::kNONE,
                                          *cproj->getOutput(0), nvinfer1::MatrixOperation::kNONE);
        auto *mm4 = net->addShuffle(*mm->getOutput(0));
        mm4->setReshapeDimensions(nvinfer1::Dims{4, {1, sfx_latent_ch, 1, 1}});

        auto *t4 = net->addShuffle(*t);
        t4->setReshapeDimensions(nvinfer1::Dims{4, {1, 1, 1, 1}});
        auto *g4 = net->addShuffle(*g);
        g4->setReshapeDimensions(nvinfer1::Dims{4, {1, 1, 1, 1}});
        auto *tg = net->addElementWise(*t4->getOutput(0), *g4->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *cg = net->addConstant(nvinfer1::Dims{4, {1, 1, 1, 1}},
                                    nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dit_gain.data(), 1});
        auto *mod  = net->addElementWise(*tg->getOutput(0), *cg->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *cmod = net->addElementWise(*mm4->getOutput(0), *mod->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *sum  = net->addElementWise(*conv->getOutput(0), *cmod->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
        auto *act  = net->addActivation(*sum->getOutput(0), nvinfer1::ActivationType::kTANH);

        auto *out3 = net->addShuffle(*act->getOutput(0));
        out3->setReshapeDimensions(nvinfer1::Dims{3, {1, sfx_latent_ch, -1}});
        out3->getOutput(0)->setName("v_pred");
        net->markOutput(*out3->getOutput(0));
    }, dit_blob);
    if (rc != 0) { delete builder; return -4; }

    /* Engine 2: sfx_vae — 48 kHz Stereo SFX VAE Decoder
     * Input:  latent [1, sfx_latent_ch, T]
     * Output: audio  [1, audio_channels, T * hop]
     */
    std::vector<float> vae_w((size_t)audio_channels * (size_t)sfx_latent_ch * 3u);
    std::vector<float> vae_b((size_t)audio_channels, 0.0f);
    stems_fill_normal(vae_w, 0.25f, &rng_state);

    rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *lat = net->addInput("latent", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, sfx_latent_ch, -1}});
        auto *prof = b->createOptimizationProfile();
        int opt_t = (sfx_max_frames / 2) > 0 ? (sfx_max_frames / 2) : 1;
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, sfx_latent_ch, 1}});
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, sfx_latent_ch, opt_t}});
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, sfx_latent_ch, sfx_max_frames}});
        cfg->addOptimizationProfile(prof);

        auto *lat4 = net->addShuffle(*lat);
        lat4->setReshapeDimensions(nvinfer1::Dims{4, {1, sfx_latent_ch, 1, -1}});

        auto *conv = net->addConvolutionNd(
            *lat4->getOutput(0), audio_channels, nvinfer1::Dims{2, {1, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, vae_w.data(), (int64_t)vae_w.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, vae_b.data(), (int64_t)vae_b.size()}
        );
        conv->setPaddingNd(nvinfer1::Dims{2, {0, 1}});

        auto *rsz = net->addResize(*conv->getOutput(0));
        rsz->setResizeMode(nvinfer1::InterpolationMode::kLINEAR);
        float scales[4] = {1.0f, 1.0f, 1.0f, (float)hop};
        rsz->setScales(scales, 4);

        auto *act = net->addActivation(*rsz->getOutput(0), nvinfer1::ActivationType::kTANH);
        auto *out3 = net->addShuffle(*act->getOutput(0));
        out3->setReshapeDimensions(nvinfer1::Dims{3, {1, audio_channels, -1}});
        out3->getOutput(0)->setName("audio");
        net->markOutput(*out3->getOutput(0));
    }, vae_blob);
    delete builder;
    if (rc != 0) return -5;

    /* Pack AWST v1 128-byte aligned bundle */
    size_t cur = sizeof(AwstHeaderV1);
    size_t sep_off = stems_align128(cur);
    cur = sep_off + sep_blob.size();
    size_t dit_off = stems_align128(cur);
    cur = dit_off + dit_blob.size();
    size_t vae_off = stems_align128(cur);
    size_t total_sz = vae_off + vae_blob.size();

    AwstHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = AWST_MAGIC;
    hdr.version           = AWST_VERSION;
    hdr.sep_net_offset    = sep_off;
    hdr.sep_net_size      = sep_blob.size();
    hdr.sfx_dit_offset    = dit_off;
    hdr.sfx_dit_size      = dit_blob.size();
    hdr.sfx_vae_offset    = vae_off;
    hdr.sfx_vae_size      = vae_blob.size();
    hdr.sample_rate       = (uint32_t)sample_rate;
    hdr.audio_channels    = (uint32_t)audio_channels;
    hdr.num_stems         = AWZEAL_STEMS_NUM_STEMS;
    hdr.sep_chunk_samples = (uint32_t)sep_chunk_samples;
    hdr.sfx_latent_ch     = (uint32_t)sfx_latent_ch;
    hdr.sfx_latent_rate   = (uint32_t)sfx_latent_rate;
    hdr.sfx_max_frames    = (uint32_t)sfx_max_frames;
    hdr.sfx_cond_dim      = (uint32_t)sfx_cond_dim;
    hdr.sfx_max_cond_len  = (uint32_t)sfx_max_cond_len;
    hdr.sfx_default_steps = 8u;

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
    auto write_seg = [&](size_t off, const std::vector<uint8_t> &blob) -> int {
        if (off > pos) {
            size_t pad = off - pos;
            if (fwrite(zeros.data(), 1, pad, fp) != pad) return -1;
            pos = off;
        }
        if (fwrite(blob.data(), 1, blob.size(), fp) != blob.size()) return -1;
        pos += blob.size();
        return 0;
    };
    if (write_seg(sep_off, sep_blob) != 0 ||
        write_seg(dit_off, dit_blob) != 0 ||
        write_seg(vae_off, vae_blob) != 0 ||
        pos != total_sz) {
        fclose(fp);
        unlink(tmp_path.c_str());
        return -8;
    }
    fclose(fp);
    if (rename(tmp_path.c_str(), out_path) != 0) {
        unlink(tmp_path.c_str());
        return -9;
    }
    return 0;
}
