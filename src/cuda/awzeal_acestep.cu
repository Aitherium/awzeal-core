/* awzeal_acestep.cu -- Plane 1 Native TensorRT 10.13 + CUDA ACE-Step-1.5
 * Rectified-Flow DiT + AutoencoderOobleck 48 kHz Stereo Music Generation Kernel
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap + pure C WAV encoder.
 *   - Zero PyTorch, zero onnxruntime, zero soundfile/scipy, zero external libs.
 *
 * Single bundled `.plan` file ("AWAC" v1):
 *   128-byte header (magic="AWAC", version=1, 4 engine offset/size pairs,
 *                    latent/audio/cond geometry, 5Hz LM audio-code range)
 *   + Engine 0: text_enc  (optional: Qwen3-Embedding-0.6B token_ids -> cond [1, L, D])
 *   + Engine 1: lm_5hz    (optional: 5Hz semantic LM)
 *   + Engine 2: dit_step  (8-step turbo Rectified-Flow DiT on [1, C, T])
 *   + Engine 3: vae_dec   (AutoencoderOobleck 1920x decoder -> [1, 2, T*1920] in [-1, 1])
 *
 * Pipeline in VRAM (ZERO host round-trips between DiT steps & VAE decode):
 *   1. (Optional) TRT text_enc -> d_cond [1, L, D]
 *   2. CUDA k_acestep_init_noise -> d_x [1, C, T]
 *   3. Loop k = 0 .. steps-1:
 *        - Check atomic P0 preempt_flag -> abort cleanly (-100)
 *        - TRT dit_step(d_x, d_t, d_cond[, d_cfg]) -> d_v_pred
 *        - CUDA k_acestep_flow_step -> in-place update d_x += (t_next - t_cur) * d_v_pred
 *        - Sync & check atomic P0 preempt_flag
 *   4. TRT vae_dec(d_x) -> d_audio_f32 [1, audio_channels, T * hop]
 *   5. CUDA k_acestep_f32_to_pcm16 -> d_pcm16 [T * hop, audio_channels] interleaved
 *   6. D2H copy d_pcm16 -> out_pcm16_buf (and optional pure-C 44-byte RIFF/WAVE encode)
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image, CPU-only):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_acestep.cu \
 *     -L/opt/awzeal/trtlibs/tensorrt_libs -Wl,-rpath,/opt/awzeal/trtlibs/tensorrt_libs \
 *     -lnvinfer -o build/libawzeal_acestep.so
 */

#include <NvInfer.h>
#include <cuda_bf16.h>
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
#include <unordered_map>
#include <vector>

#define AWAC_MAGIC 0x43415741u /* "AWAC" little-endian */
#define AWAC_VERSION 1u
#define AWLR_MAGIC 0x524C5741u /* "AWLR" little-endian */
#define AWLR_VERSION 1u
#define AWLR_DTYPE_FP32 0u
#define AWLR_DTYPE_FP16 1u
#define AWZEAL_ACESTEP_ERR_PREEMPTED (-100)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger, AWAC v1 Bundle Header & AWLR v1 LoRA Header
 * ============================================================================ */

class AwzealAceStepTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_acestep TRT ERR] %s\n", msg);
        }
    }
};

static AwzealAceStepTrtLogger g_acestep_trt_logger;

struct AwacHeaderV1 {
    uint32_t magic;             /* 0x43415741 ("AWAC") */
    uint32_t version;           /* 1 */
    uint64_t text_enc_offset;   /* Engine 0: optional Qwen3-Embedding-0.6B */
    uint64_t text_enc_size;
    uint64_t lm_5hz_offset;     /* Engine 1: optional 5Hz semantic LM */
    uint64_t lm_5hz_size;
    uint64_t dit_offset;        /* Engine 2: ACE-Step-1.5 DiT step */
    uint64_t dit_size;
    uint64_t vae_offset;        /* Engine 3: AutoencoderOobleck VAE decoder */
    uint64_t vae_size;
    uint32_t latent_channels;   /* 64 */
    uint32_t latent_rate_hz;    /* 25 (48000 / 1920) */
    uint32_t sample_rate;       /* 48000 */
    uint32_t audio_channels;    /* 2 (stereo) */
    uint32_t cond_dim;          /* 1024 (Qwen3-Embedding-0.6B hidden_size) */
    uint32_t max_frames;        /* e.g. 750 (30s @ 25Hz) */
    uint32_t default_steps;     /* 8 for acestep-v15-turbo */
    uint32_t audio_code_offset; /* 151669 (<|audio_code_0|>) */
    uint32_t audio_code_count;  /* 65535 (<|audio_code_0|> .. <|audio_code_65534|>) */
    uint32_t max_cond_len;      /* e.g. 256 */
    uint8_t  reserved[16];
};

static_assert(sizeof(AwacHeaderV1) == 128, "AwacHeaderV1 must be 128 bytes");

struct AwlrHeaderV1 {
    uint32_t magic;         /* 0x524C5741 ("AWLR") */
    uint32_t version;       /* 1 */
    uint32_t num_entries;
    uint32_t default_rank;
    float    default_alpha;
    uint32_t flags;
    char     name[32];
    uint8_t  reserved[8];
};

static_assert(sizeof(AwlrHeaderV1) == 64, "AwlrHeaderV1 must be 64 bytes");

struct AwlrEntryHeaderV1 {
    uint32_t name_len;
    uint32_t dtype;         /* 0 = FP32, 1 = FP16 */
    uint32_t rows;
    uint32_t cols;
    uint32_t rank;          /* 0 = dense delta [rows, cols]; >0 = A[rank, cols] + B[rows, rank] */
    float    alpha;         /* <= 0 -> header default_alpha */
    uint64_t data_offset;
    uint64_t data_bytes;
};

static_assert(sizeof(AwlrEntryHeaderV1) == 40, "AwlrEntryHeaderV1 must be 40 bytes");

struct AceStepBaseWeight {
    nvinfer1::DataType dtype;
    int64_t            count;
    int                has_exact_base;
    std::vector<float> base_f32;
};

struct AceStepRefitState {
    nvinfer1::IRefitter *refitter = nullptr;
    std::unordered_map<std::string, AceStepBaseWeight> base_weights;
    std::unordered_map<std::string, std::vector<uint8_t>> active_buffers;
    int lora_dirty = 0;
    int any_missing_exact_base = 0;

    ~AceStepRefitState() {
        if (refitter) {
            delete refitter;
            refitter = nullptr;
        }
    }
};

struct AceStepCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwacHeaderV1 hdr;

    int                          loaded;
    int                          has_text_enc;
    int                          has_lm_5hz;
    int                          dit_has_cfg;
    int                          dit_is_fp16;
    int                          dit_refittable;
    int                          vae_is_fp16;
    int                          text_enc_int64;
    int                          lm_int64;
    uint32_t                     lm_vocab_size;
    AceStepRefitState           *refit;

    const char                  *text_in_name;
    const char                  *text_out_name;
    const char                  *lm_in_name;
    const char                  *lm_out_name;
    const char                  *dit_x_name;
    const char                  *dit_t_name;
    const char                  *dit_cond_name;
    const char                  *dit_cfg_name;
    const char                  *dit_out_name;
    const char                  *vae_in_name;
    const char                  *vae_out_name;

    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *text_engine;
    nvinfer1::IExecutionContext *text_ctx;
    nvinfer1::ICudaEngine       *lm_engine;
    nvinfer1::IExecutionContext *lm_ctx;
    nvinfer1::ICudaEngine       *dit_engine;
    nvinfer1::IExecutionContext *dit_ctx;
    nvinfer1::ICudaEngine       *vae_engine;
    nvinfer1::IExecutionContext *vae_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Derived max geometry */
    uint32_t hop_samples;       /* sample_rate / latent_rate_hz (1920) */
    size_t   max_latent_elems;  /* latent_channels * max_frames */
    size_t   max_audio_samples; /* max_frames * hop_samples */
    size_t   max_audio_elems;   /* audio_channels * max_audio_samples */

    /* GPU scratch buffers */
    void    *d_token_ids;       /* int32 or int64 [1, max_cond_len] */
    void    *d_lm_token_ids;    /* int32 or int64 [1, max_cond_len] */
    float   *d_lm_logits;       /* [1, lm_vocab_size] */
    float   *d_cond;            /* [1, max_cond_len, cond_dim] */
    __half  *d_cond_f16;        /* [1, max_cond_len, cond_dim] */
    float   *d_x;               /* [1, C, max_frames] */
    __half  *d_x_f16;           /* [1, C, max_frames] */
    float   *d_v_pred;          /* [1, C, max_frames] */
    __half  *d_v_pred_f16;      /* [1, C, max_frames] */
    float   *d_t;               /* [1] */
    __half  *d_t_f16;           /* [1] */
    float   *d_cfg;             /* [1] */
    __half  *d_cfg_f16;         /* [1] */
    float   *d_audio_f32;       /* [1, audio_channels, max_audio_samples] */
    __half  *d_audio_f16;       /* [1, audio_channels, max_audio_samples] */
    int16_t *d_pcm16;           /* [max_audio_samples, audio_channels] interleaved */
};

/* ============================================================================
 * 1. CUDA Kernels (SplitMix64 Noise, Rectified-Flow Euler Step, F32->PCM16, Cast)
 * ============================================================================ */

__device__ __forceinline__ uint64_t acestep_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_acestep_init_noise(float *d_x, size_t n, uint64_t seed, float sigma) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t pair_idx = idx * 2u;
    if (pair_idx >= n) return;

    uint64_t s0 = acestep_splitmix64(seed ^ (idx * 0x9e3779b97f4a7c15ULL + 1ULL));
    uint64_t s1 = acestep_splitmix64(s0 + 0xbf58476d1ce4e5b9ULL);

    float u1 = ((float)((s0 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)((s1 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))) * sigma;
    float theta = 2.0f * (float)M_PI * u2;

    d_x[pair_idx] = r * cosf(theta);
    if (pair_idx + 1u < n) {
        d_x[pair_idx + 1u] = r * sinf(theta);
    }
}

/* Rectified-Flow Euler denoising update in-VRAM:
 *   x <- x + (t_next - t_cur) * v_pred
 */
__global__ void k_acestep_flow_step(
    float       *d_x,
    const float *d_v_pred,
    float        dt,
    size_t       n
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    float x = d_x[i];
    float v = d_v_pred[i];
    if (!isfinite(v)) v = 0.0f;
    d_x[i] = x + dt * v;
}

/* Stereo/multi-channel planar float [-1, 1] -> interleaved int16 PCM with NaN guard */
__global__ void k_acestep_f32_to_pcm16(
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

__global__ void k_acestep_f32_to_f16(const float *src, __half *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_acestep_f16_to_f32(const __half *src, float *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

/* ============================================================================
 * 2. Baked 8 KB Audio-Code Constrained-Decoding Bitmask (<1 ms)
 * ============================================================================ */

extern "C" int awzeal_acestep_init_audio_bitmask(
    uint8_t *bitmask_8kb,
    size_t   bitmask_bytes,
    uint32_t audio_code_count
) {
    if (!bitmask_8kb || bitmask_bytes == 0) return -1;
    memset(bitmask_8kb, 0, bitmask_bytes);
    uint64_t max_bits = (uint64_t)bitmask_bytes * 8ULL;
    uint64_t count = (uint64_t)audio_code_count;
    if (count > max_bits) count = max_bits;
    size_t full_bytes = (size_t)(count >> 3);
    if (full_bytes > 0) {
        memset(bitmask_8kb, 0xFF, full_bytes);
    }
    uint32_t rem = (uint32_t)(count & 7ULL);
    if (rem > 0 && full_bytes < bitmask_bytes) {
        bitmask_8kb[full_bytes] = (uint8_t)((1u << rem) - 1u);
    }
    return 0;
}

extern "C" int awzeal_acestep_mask_logits(
    float         *logits,
    uint32_t       vocab_size,
    uint32_t       audio_code_offset,
    const uint8_t *bitmask_8kb,
    uint32_t       bitmask_bits,
    int32_t        eos_token_id
) {
    if (!logits || !bitmask_8kb || vocab_size == 0) return -1;
    const float neg_inf = -INFINITY;
    for (uint32_t i = 0; i < vocab_size; i++) {
        if (eos_token_id >= 0 && i == (uint32_t)eos_token_id) {
            continue;
        }
        if (i >= audio_code_offset) {
            uint32_t rel = i - audio_code_offset;
            if (rel < bitmask_bits && (bitmask_8kb[rel >> 3] & (uint8_t)(1u << (rel & 7u)))) {
                continue;
            }
        }
        logits[i] = neg_inf;
    }
    return 0;
}

/* ============================================================================
 * 3. Pure-C 44-byte RIFF/WAVE PCM16 Encoder (Zero External Dependencies)
 * ============================================================================ */

static inline void wav_put_u16_le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline void wav_put_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

extern "C" int awzeal_acestep_encode_wav(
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

    uint32_t data_bytes = (uint32_t)data_bytes64;
    uint32_t byte_rate = (uint32_t)sample_rate * (uint32_t)channels * 2u;
    uint16_t block_align = (uint16_t)(channels * 2);

    memcpy(out_wav + 0, "RIFF", 4);
    wav_put_u32_le(out_wav + 4, 36u + data_bytes);
    memcpy(out_wav + 8, "WAVE", 4);
    memcpy(out_wav + 12, "fmt ", 4);
    wav_put_u32_le(out_wav + 16, 16u);          /* PCM subchunk size */
    wav_put_u16_le(out_wav + 20, 1u);           /* AudioFormat = 1 (PCM) */
    wav_put_u16_le(out_wav + 22, (uint16_t)channels);
    wav_put_u32_le(out_wav + 24, (uint32_t)sample_rate);
    wav_put_u32_le(out_wav + 28, byte_rate);
    wav_put_u16_le(out_wav + 32, block_align);
    wav_put_u16_le(out_wav + 34, 16u);          /* BitsPerSample */
    memcpy(out_wav + 36, "data", 4);
    wav_put_u32_le(out_wav + 40, data_bytes);

    if (data_bytes > 0) {
        memcpy(out_wav + 44, pcm16, data_bytes);
    }
    *out_len = total_bytes;
    return 0;
}

/* ============================================================================
 * 4. Engine Tensor Discovery & GPU Resource Management
 * ============================================================================ */

static void acestep_discover_io(AceStepCtx *ctx) {
    ctx->text_in_name = "input_ids";
    ctx->text_out_name = "cond";
    ctx->text_enc_int64 = 0;

    if (ctx->text_engine) {
        int32_t nb = ctx->text_engine->getNbIOTensors();
        for (int32_t i = 0; i < nb; i++) {
            const char *name = ctx->text_engine->getIOTensorName(i);
            auto mode = ctx->text_engine->getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                ctx->text_in_name = name;
                ctx->text_enc_int64 =
                    (ctx->text_engine->getTensorDataType(name) == nvinfer1::DataType::kINT64) ? 1 : 0;
            } else {
                ctx->text_out_name = name;
            }
        }
    }

    ctx->lm_in_name = "input_ids";
    ctx->lm_out_name = "logits";
    ctx->lm_int64 = 1;
    ctx->lm_vocab_size = 0;

    if (ctx->lm_engine) {
        int32_t nb = ctx->lm_engine->getNbIOTensors();
        for (int32_t i = 0; i < nb; i++) {
            const char *name = ctx->lm_engine->getIOTensorName(i);
            auto mode = ctx->lm_engine->getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                ctx->lm_in_name = name;
                ctx->lm_int64 =
                    (ctx->lm_engine->getTensorDataType(name) == nvinfer1::DataType::kINT64) ? 1 : 0;
            } else {
                ctx->lm_out_name = name;
                auto dims = ctx->lm_engine->getTensorShape(name);
                if (dims.nbDims > 0 && dims.d[dims.nbDims - 1] > 0) {
                    ctx->lm_vocab_size = (uint32_t)dims.d[dims.nbDims - 1];
                }
            }
        }
        if (ctx->lm_vocab_size == 0) {
            ctx->lm_vocab_size = ctx->hdr.audio_code_offset + ctx->hdr.audio_code_count;
        }
    }

    ctx->dit_x_name = "x";
    ctx->dit_t_name = "t";
    ctx->dit_cond_name = "cond";
    ctx->dit_cfg_name = nullptr;
    ctx->dit_out_name = "v_pred";
    ctx->dit_has_cfg = 0;
    ctx->dit_is_fp16 = 0;

    if (ctx->dit_engine) {
        int32_t nb = ctx->dit_engine->getNbIOTensors();
        for (int32_t i = 0; i < nb; i++) {
            const char *name = ctx->dit_engine->getIOTensorName(i);
            auto mode = ctx->dit_engine->getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
                ctx->dit_out_name = name;
            } else {
                if (strcmp(name, "x") == 0 || strcmp(name, "latent") == 0 || strcmp(name, "hidden_states") == 0) {
                    ctx->dit_x_name = name;
                    ctx->dit_is_fp16 =
                        (ctx->dit_engine->getTensorDataType(name) == nvinfer1::DataType::kHALF) ? 1 : 0;
                } else if (strcmp(name, "t") == 0 || strcmp(name, "timestep") == 0) {
                    ctx->dit_t_name = name;
                } else if (strcmp(name, "cond") == 0 || strcmp(name, "encoder_hidden_states") == 0) {
                    ctx->dit_cond_name = name;
                } else if (strcmp(name, "cfg") == 0 || strcmp(name, "guidance") == 0) {
                    ctx->dit_cfg_name = name;
                    ctx->dit_has_cfg = 1;
                }
            }
        }
    }

    ctx->vae_in_name = "latent";
    ctx->vae_out_name = "audio";
    ctx->vae_is_fp16 = 0;

    if (ctx->vae_engine) {
        int32_t nb = ctx->vae_engine->getNbIOTensors();
        for (int32_t i = 0; i < nb; i++) {
            const char *name = ctx->vae_engine->getIOTensorName(i);
            auto mode = ctx->vae_engine->getTensorIOMode(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                ctx->vae_in_name = name;
                ctx->vae_is_fp16 =
                    (ctx->vae_engine->getTensorDataType(name) == nvinfer1::DataType::kHALF) ? 1 : 0;
            } else {
                ctx->vae_out_name = name;
            }
        }
    }
}

static void acestep_free_gpu(AceStepCtx *ctx) {
    if (!ctx) return;
    if (ctx->device_id >= 0) {
        cudaSetDevice(ctx->device_id);
    }
    if (ctx->stream) {
        cudaStreamSynchronize(ctx->stream);
    }

    if (ctx->refit) { delete ctx->refit; ctx->refit = nullptr; }

    if (ctx->text_ctx)    { delete ctx->text_ctx;    ctx->text_ctx = nullptr; }
    if (ctx->text_engine) { delete ctx->text_engine; ctx->text_engine = nullptr; }
    if (ctx->lm_ctx)      { delete ctx->lm_ctx;      ctx->lm_ctx = nullptr; }
    if (ctx->lm_engine)   { delete ctx->lm_engine;   ctx->lm_engine = nullptr; }
    if (ctx->dit_ctx)     { delete ctx->dit_ctx;     ctx->dit_ctx = nullptr; }
    if (ctx->dit_engine)  { delete ctx->dit_engine;  ctx->dit_engine = nullptr; }
    if (ctx->vae_ctx)     { delete ctx->vae_ctx;     ctx->vae_ctx = nullptr; }
    if (ctx->vae_engine)  { delete ctx->vae_engine;  ctx->vae_engine = nullptr; }
    if (ctx->runtime)     { delete ctx->runtime;     ctx->runtime = nullptr; }

    auto cfree = [](auto *&p) {
        if (p) { cudaFree(p); p = nullptr; }
    };
    cfree(ctx->d_token_ids);
    cfree(ctx->d_lm_token_ids);
    cfree(ctx->d_lm_logits);
    cfree(ctx->d_cond);
    cfree(ctx->d_cond_f16);
    cfree(ctx->d_x);
    cfree(ctx->d_x_f16);
    cfree(ctx->d_v_pred);
    cfree(ctx->d_v_pred_f16);
    cfree(ctx->d_t);
    cfree(ctx->d_t_f16);
    cfree(ctx->d_cfg);
    cfree(ctx->d_cfg_f16);
    cfree(ctx->d_audio_f32);
    cfree(ctx->d_audio_f16);
    cfree(ctx->d_pcm16);

    if (ctx->stream) {
        cudaStreamDestroy(ctx->stream);
        ctx->stream = nullptr;
    }

    ctx->loaded = 0;
    ctx->dit_refittable = 0;
    ctx->engine_vram_bytes = 0;
    ctx->scratch_vram_bytes = 0;
}

static int acestep_init_gpu(AceStepCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_vram = 0;
    cudaMemGetInfo(&free_before, &total_vram);

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) {
        acestep_free_gpu(ctx);
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_acestep_trt_logger);
    if (!ctx->runtime) {
        acestep_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    if (ctx->hdr.text_enc_size > 0) {
        ctx->text_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.text_enc_offset, (size_t)ctx->hdr.text_enc_size
        );
        if (!ctx->text_engine) { acestep_free_gpu(ctx); return -5; }
        ctx->text_ctx = ctx->text_engine->createExecutionContext();
        if (!ctx->text_ctx) { acestep_free_gpu(ctx); return -6; }
        ctx->has_text_enc = 1;
    } else {
        ctx->has_text_enc = 0;
    }

    if (ctx->hdr.lm_5hz_size > 0) {
        ctx->lm_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.lm_5hz_offset, (size_t)ctx->hdr.lm_5hz_size
        );
        if (!ctx->lm_engine) { acestep_free_gpu(ctx); return -7; }
        ctx->lm_ctx = ctx->lm_engine->createExecutionContext();
        if (!ctx->lm_ctx) { acestep_free_gpu(ctx); return -8; }
        ctx->has_lm_5hz = 1;
    } else {
        ctx->has_lm_5hz = 0;
    }

    ctx->dit_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.dit_offset, (size_t)ctx->hdr.dit_size
    );
    if (!ctx->dit_engine) { acestep_free_gpu(ctx); return -9; }
    ctx->dit_ctx = ctx->dit_engine->createExecutionContext();
    if (!ctx->dit_ctx) { acestep_free_gpu(ctx); return -10; }
    ctx->dit_refittable = ctx->dit_engine->isRefittable() ? 1 : 0;

    ctx->vae_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.vae_offset, (size_t)ctx->hdr.vae_size
    );
    if (!ctx->vae_engine) { acestep_free_gpu(ctx); return -11; }
    ctx->vae_ctx = ctx->vae_engine->createExecutionContext();
    if (!ctx->vae_ctx) { acestep_free_gpu(ctx); return -12; }

    acestep_discover_io(ctx);

    size_t free_after_eng = 0;
    cudaMemGetInfo(&free_after_eng, &total_vram);
    ctx->engine_vram_bytes = (free_before > free_after_eng) ? (free_before - free_after_eng) : 0;

    /* Allocate reusable GPU scratch buffers sized to max_frames / max_cond_len */
    size_t scratch = 0;
    auto calloc_buf = [&](auto *&ptr, size_t bytes) -> int {
        if (bytes == 0) bytes = 16;
        if (cudaMalloc((void **)&ptr, bytes) != cudaSuccess) return -1;
        scratch += bytes;
        return 0;
    };

    size_t tok_bytes = (size_t)ctx->hdr.max_cond_len * (ctx->text_enc_int64 ? sizeof(int64_t) : sizeof(int32_t));
    size_t cond_elems = (size_t)ctx->hdr.max_cond_len * (size_t)ctx->hdr.cond_dim;
    size_t lat_elems = ctx->max_latent_elems;
    size_t aud_elems = ctx->max_audio_elems;

    if (calloc_buf(ctx->d_token_ids, tok_bytes) != 0 ||
        calloc_buf(ctx->d_cond, cond_elems * sizeof(float)) != 0 ||
        calloc_buf(ctx->d_x, lat_elems * sizeof(float)) != 0 ||
        calloc_buf(ctx->d_v_pred, lat_elems * sizeof(float)) != 0 ||
        calloc_buf(ctx->d_t, sizeof(float)) != 0 ||
        calloc_buf(ctx->d_cfg, sizeof(float)) != 0 ||
        calloc_buf(ctx->d_audio_f32, aud_elems * sizeof(float)) != 0 ||
        calloc_buf(ctx->d_pcm16, aud_elems * sizeof(int16_t)) != 0) {
        acestep_free_gpu(ctx);
        return -13;
    }

    if (ctx->dit_is_fp16) {
        if (calloc_buf(ctx->d_cond_f16, cond_elems * sizeof(__half)) != 0 ||
            calloc_buf(ctx->d_x_f16, lat_elems * sizeof(__half)) != 0 ||
            calloc_buf(ctx->d_v_pred_f16, lat_elems * sizeof(__half)) != 0 ||
            calloc_buf(ctx->d_t_f16, sizeof(__half)) != 0 ||
            calloc_buf(ctx->d_cfg_f16, sizeof(__half)) != 0) {
            acestep_free_gpu(ctx);
            return -14;
        }
    }

    if (ctx->vae_is_fp16) {
        if (!ctx->d_x_f16 && calloc_buf(ctx->d_x_f16, lat_elems * sizeof(__half)) != 0) {
            acestep_free_gpu(ctx);
            return -15;
        }
        if (calloc_buf(ctx->d_audio_f16, aud_elems * sizeof(__half)) != 0) {
            acestep_free_gpu(ctx);
            return -16;
        }
    }

    if (ctx->has_lm_5hz && ctx->lm_vocab_size > 0) {
        size_t lm_tok_bytes = (size_t)ctx->hdr.max_cond_len * (ctx->lm_int64 ? sizeof(int64_t) : sizeof(int32_t));
        if (calloc_buf(ctx->d_lm_token_ids, lm_tok_bytes) != 0 ||
            calloc_buf(ctx->d_lm_logits, (size_t)ctx->lm_vocab_size * sizeof(float)) != 0) {
            acestep_free_gpu(ctx);
            return -17;
        }
    }

    ctx->scratch_vram_bytes = scratch;
    ctx->loaded = 1;
    return 0;
}

extern "C" void *awzeal_acestep_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;
    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwacHeaderV1)) {
        close(fd);
        return nullptr;
    }
    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwacHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwacHeaderV1));
    if (hdr.magic != AWAC_MAGIC || hdr.version != AWAC_VERSION) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }
    if (hdr.dit_size == 0 || hdr.vae_size == 0 ||
        hdr.latent_channels == 0 || hdr.latent_rate_hz == 0 ||
        hdr.sample_rate == 0 || hdr.audio_channels == 0 ||
        hdr.cond_dim == 0 || hdr.max_frames == 0 || hdr.max_cond_len == 0) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }
    auto in_bounds = [&](uint64_t off, uint64_t sz) -> bool {
        if (sz == 0) return true;
        return off <= (uint64_t)fsz && sz <= (uint64_t)fsz - off;
    };
    if (!in_bounds(hdr.text_enc_offset, hdr.text_enc_size) ||
        !in_bounds(hdr.lm_5hz_offset, hdr.lm_5hz_size) ||
        !in_bounds(hdr.dit_offset, hdr.dit_size) ||
        !in_bounds(hdr.vae_offset, hdr.vae_size)) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    AceStepCtx *ctx = new AceStepCtx();
    memset(ctx, 0, sizeof(AceStepCtx));
    ctx->fd = fd;
    ctx->device_id = device_id;
    ctx->mmap_base = base;
    ctx->mmap_size = fsz;
    ctx->hdr = hdr;
    ctx->hop_samples = hdr.sample_rate / hdr.latent_rate_hz;
    if (ctx->hop_samples == 0) ctx->hop_samples = 1;
    ctx->max_latent_elems = (size_t)hdr.latent_channels * (size_t)hdr.max_frames;
    ctx->max_audio_samples = (size_t)hdr.max_frames * (size_t)ctx->hop_samples;
    ctx->max_audio_elems = (size_t)hdr.audio_channels * ctx->max_audio_samples;

    if (acestep_init_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        delete ctx;
        return nullptr;
    }
    return ctx;
}

extern "C" int awzeal_acestep_reload(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    return acestep_init_gpu((AceStepCtx *)ctx_ptr);
}

extern "C" void awzeal_acestep_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    acestep_free_gpu((AceStepCtx *)ctx_ptr);
}

extern "C" void awzeal_acestep_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    acestep_free_gpu(ctx);
    if (ctx->mmap_base && ctx->mmap_base != MAP_FAILED) {
        munmap(ctx->mmap_base, ctx->mmap_size);
        ctx->mmap_base = nullptr;
    }
    if (ctx->fd >= 0) {
        close(ctx->fd);
        ctx->fd = -1;
    }
    delete ctx;
}

extern "C" int awzeal_acestep_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((AceStepCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_acestep_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_acestep_get_dims(
    void *ctx_ptr,
    int  *out_latent_channels,
    int  *out_latent_rate_hz,
    int  *out_sample_rate,
    int  *out_audio_channels,
    int  *out_cond_dim,
    int  *out_max_frames,
    int  *out_max_cond_len,
    int  *out_default_steps
) {
    if (!ctx_ptr) return -1;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    if (out_latent_channels) *out_latent_channels = (int)ctx->hdr.latent_channels;
    if (out_latent_rate_hz)  *out_latent_rate_hz  = (int)ctx->hdr.latent_rate_hz;
    if (out_sample_rate)     *out_sample_rate     = (int)ctx->hdr.sample_rate;
    if (out_audio_channels)  *out_audio_channels  = (int)ctx->hdr.audio_channels;
    if (out_cond_dim)        *out_cond_dim        = (int)ctx->hdr.cond_dim;
    if (out_max_frames)      *out_max_frames      = (int)ctx->hdr.max_frames;
    if (out_max_cond_len)    *out_max_cond_len    = (int)ctx->hdr.max_cond_len;
    if (out_default_steps)   *out_default_steps   = (int)ctx->hdr.default_steps;
    return 0;
}

/* ============================================================================
 * 5. Plane-1 TensorRT 10.13 LoRA Refit Loader (AWLR v1 + IRefitter on dit_step)
 * ============================================================================ */

static inline uint16_t acestep_f32_to_bf16(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

static inline float acestep_awlr_read_f32(const uint8_t *ptr, size_t idx, uint32_t dtype) {
    if (dtype == AWLR_DTYPE_FP16) {
        __half h;
        memcpy(&h, ptr + idx * sizeof(__half), sizeof(__half));
        return __half2float(h);
    }
    float v = 0.0f;
    memcpy(&v, ptr + idx * sizeof(float), sizeof(float));
    return v;
}

static int acestep_pack_trt_weights(
    const std::vector<float> &vals_f32,
    nvinfer1::DataType        dtype,
    std::vector<uint8_t>     &out_buf
) {
    size_t n = vals_f32.size();
    if (dtype == nvinfer1::DataType::kFLOAT) {
        out_buf.resize(n * sizeof(float));
        if (n > 0) memcpy(out_buf.data(), vals_f32.data(), n * sizeof(float));
        return 0;
    }
    if (dtype == nvinfer1::DataType::kHALF) {
        out_buf.resize(n * sizeof(__half));
        __half *dst = reinterpret_cast<__half *>(out_buf.data());
        for (size_t i = 0; i < n; i++) dst[i] = __float2half(vals_f32[i]);
        return 0;
    }
    if (dtype == nvinfer1::DataType::kBF16) {
        out_buf.resize(n * sizeof(uint16_t));
        uint16_t *dst = reinterpret_cast<uint16_t *>(out_buf.data());
        for (size_t i = 0; i < n; i++) dst[i] = acestep_f32_to_bf16(vals_f32[i]);
        return 0;
    }
    return -1;
}

static int acestep_ensure_refit_state(AceStepCtx *ctx) {
    if (!ctx || !ctx->loaded || !ctx->dit_engine) return -1;
    if (!ctx->dit_refittable) return -2;
    if (!ctx->refit) {
        ctx->refit = new AceStepRefitState();
    }
    if (!ctx->refit->refitter) {
        ctx->refit->refitter = nvinfer1::createInferRefitter(*ctx->dit_engine, g_acestep_trt_logger);
        if (!ctx->refit->refitter) return -3;
    }
    if (ctx->refit->base_weights.empty()) {
        int32_t n = ctx->refit->refitter->getAllWeights(0, nullptr);
        if (n > 0) {
            std::vector<const char *> names((size_t)n, nullptr);
            ctx->refit->refitter->getAllWeights(n, names.data());
            for (int32_t i = 0; i < n; i++) {
                if (!names[i] || !names[i][0]) continue;
                std::string wname(names[i]);
                nvinfer1::Weights proto = ctx->refit->refitter->getWeightsPrototype(names[i]);
                if (proto.count <= 0) continue;
                AceStepBaseWeight bw;
                bw.dtype = proto.type;
                bw.count = proto.count;
                bw.has_exact_base = 0;
                ctx->refit->base_weights.emplace(std::move(wname), std::move(bw));
            }
        }
    }
    return 0;
}

static int acestep_recreate_dit_engine(AceStepCtx *ctx) {
    if (!ctx || !ctx->loaded || !ctx->runtime || !ctx->mmap_base) return -1;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->refit) {
        delete ctx->refit;
        ctx->refit = nullptr;
    }
    delete ctx->dit_ctx;
    ctx->dit_ctx = nullptr;
    delete ctx->dit_engine;
    ctx->dit_engine = nullptr;

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;
    ctx->dit_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.dit_offset, (size_t)ctx->hdr.dit_size
    );
    if (!ctx->dit_engine) return -3;
    ctx->dit_ctx = ctx->dit_engine->createExecutionContext();
    if (!ctx->dit_ctx) {
        delete ctx->dit_engine;
        ctx->dit_engine = nullptr;
        return -4;
    }
    ctx->dit_refittable = ctx->dit_engine->isRefittable() ? 1 : 0;
    acestep_discover_io(ctx);
    return 0;
}

extern "C" int awzeal_acestep_is_refittable(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    return (ctx->loaded && ctx->dit_refittable) ? 1 : 0;
}

extern "C" int awzeal_acestep_list_refittable_weights(void *ctx_ptr, char *out_buf, size_t buf_cap) {
    if (!ctx_ptr) return -1;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    if (out_buf && buf_cap > 0) out_buf[0] = '\0';
    if (!ctx->loaded || !ctx->dit_refittable || !ctx->dit_engine) return 0;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    int rc = acestep_ensure_refit_state(ctx);
    if (rc != 0) return rc;

    int32_t n = ctx->refit->refitter->getAllWeights(0, nullptr);
    if (n <= 0) return 0;

    std::vector<const char *> names((size_t)n, nullptr);
    ctx->refit->refitter->getAllWeights(n, names.data());

    if (out_buf && buf_cap > 1) {
        size_t pos = 0;
        for (int32_t i = 0; i < n; i++) {
            if (!names[i] || !names[i][0]) continue;
            size_t len = strlen(names[i]);
            if (pos + len + 2u > buf_cap) break;
            memcpy(out_buf + pos, names[i], len);
            pos += len;
            out_buf[pos++] = '\n';
        }
        out_buf[pos] = '\0';
    }
    return (int)n;
}

extern "C" int awzeal_acestep_lora_apply_file(void *ctx_ptr, const char *awlora_path, float scale) {
    if (!ctx_ptr || !awlora_path) return -1;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    if (!ctx->loaded || !ctx->dit_engine) return -2;
    if (!ctx->dit_refittable) return -3;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->refit && ctx->refit->lora_dirty && ctx->refit->any_missing_exact_base) {
        int rrc = acestep_recreate_dit_engine(ctx);
        if (rrc != 0) return -5;
    }

    int fd = open(awlora_path, O_RDONLY);
    if (fd < 0) return -10;
    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwlrHeaderV1)) {
        close(fd);
        return -11;
    }
    size_t fsz = (size_t)st.st_size;
    void *fbase = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (fbase == MAP_FAILED) {
        close(fd);
        return -12;
    }

    AwlrHeaderV1 hdr;
    memcpy(&hdr, fbase, sizeof(AwlrHeaderV1));
    if (hdr.magic != AWLR_MAGIC || hdr.version != AWLR_VERSION) {
        munmap(fbase, fsz);
        close(fd);
        return -13;
    }

    int init_rc = acestep_ensure_refit_state(ctx);
    if (init_rc != 0) {
        munmap(fbase, fsz);
        close(fd);
        return -14;
    }

    const uint8_t *raw = (const uint8_t *)fbase;
    size_t cursor = sizeof(AwlrHeaderV1);
    int refitted = 0;

    for (uint32_t i = 0; i < hdr.num_entries; i++) {
        if (cursor + sizeof(AwlrEntryHeaderV1) > fsz) { munmap(fbase, fsz); close(fd); return -20; }
        AwlrEntryHeaderV1 eh;
        memcpy(&eh, raw + cursor, sizeof(AwlrEntryHeaderV1));
        cursor += sizeof(AwlrEntryHeaderV1);

        if (eh.name_len == 0 || eh.name_len > 4096 || cursor + eh.name_len > fsz) {
            munmap(fbase, fsz); close(fd); return -21;
        }
        std::string wname(reinterpret_cast<const char *>(raw + cursor), eh.name_len);
        cursor += eh.name_len;

        if (eh.dtype != AWLR_DTYPE_FP32 && eh.dtype != AWLR_DTYPE_FP16) {
            munmap(fbase, fsz); close(fd); return -22;
        }
        if (eh.rows == 0 || eh.cols == 0) {
            munmap(fbase, fsz); close(fd); return -23;
        }
        if (eh.data_offset > fsz || eh.data_bytes > fsz - eh.data_offset) {
            munmap(fbase, fsz); close(fd); return -24;
        }

        nvinfer1::Weights proto = ctx->refit->refitter->getWeightsPrototype(wname.c_str());
        if (proto.count <= 0) {
            continue;
        }

        uint64_t total_elems = (uint64_t)eh.rows * (uint64_t)eh.cols;
        if (total_elems != (uint64_t)proto.count) {
            munmap(fbase, fsz); close(fd); return -25;
        }

        size_t elem_sz = (eh.dtype == AWLR_DTYPE_FP16) ? sizeof(__half) : sizeof(float);
        const uint8_t *data_ptr = raw + eh.data_offset;
        float eff_alpha = (eh.alpha > 0.0f) ? eh.alpha : ((hdr.default_alpha > 0.0f) ? hdr.default_alpha : 1.0f);
        std::vector<float> delta((size_t)total_elems, 0.0f);

        if (eh.rank == 0) {
            uint64_t need_bytes = total_elems * (uint64_t)elem_sz;
            if (eh.data_bytes < need_bytes) { munmap(fbase, fsz); close(fd); return -26; }
            float mult = scale * eff_alpha;
            for (size_t j = 0; j < (size_t)total_elems; j++) {
                delta[j] = mult * acestep_awlr_read_f32(data_ptr, j, eh.dtype);
            }
        } else {
            uint64_t a_elems = (uint64_t)eh.rank * (uint64_t)eh.cols;
            uint64_t b_elems = (uint64_t)eh.rows * (uint64_t)eh.rank;
            uint64_t need_bytes = (a_elems + b_elems) * (uint64_t)elem_sz;
            if (eh.data_bytes < need_bytes) { munmap(fbase, fsz); close(fd); return -27; }
            std::vector<float> A((size_t)a_elems);
            std::vector<float> B((size_t)b_elems);
            for (size_t j = 0; j < (size_t)a_elems; j++) A[j] = acestep_awlr_read_f32(data_ptr, j, eh.dtype);
            const uint8_t *b_ptr = data_ptr + a_elems * elem_sz;
            for (size_t j = 0; j < (size_t)b_elems; j++) B[j] = acestep_awlr_read_f32(b_ptr, j, eh.dtype);

            float mult = scale * eff_alpha / (float)eh.rank;
            for (uint32_t r = 0; r < eh.rows; r++) {
                const float *b_row = B.data() + (size_t)r * (size_t)eh.rank;
                float *d_row = delta.data() + (size_t)r * (size_t)eh.cols;
                for (uint32_t k = 0; k < eh.rank; k++) {
                    float bv = b_row[k] * mult;
                    const float *a_row = A.data() + (size_t)k * (size_t)eh.cols;
                    for (uint32_t c = 0; c < eh.cols; c++) {
                        d_row[c] += bv * a_row[c];
                    }
                }
            }
        }

        auto it = ctx->refit->base_weights.find(wname);
        if (it != ctx->refit->base_weights.end() && it->second.has_exact_base &&
            it->second.base_f32.size() == (size_t)total_elems) {
            for (size_t j = 0; j < (size_t)total_elems; j++) {
                delta[j] += it->second.base_f32[j];
            }
        } else {
            ctx->refit->any_missing_exact_base = 1;
        }

        std::vector<uint8_t> packed;
        if (acestep_pack_trt_weights(delta, proto.type, packed) != 0) {
            munmap(fbase, fsz); close(fd); return -28;
        }
        auto &slot = ctx->refit->active_buffers[wname];
        slot = std::move(packed);
        nvinfer1::Weights w{proto.type, slot.data(), proto.count};
        if (!ctx->refit->refitter->setNamedWeights(wname.c_str(), w)) {
            munmap(fbase, fsz); close(fd); return -29;
        }
        refitted++;
    }

    munmap(fbase, fsz);
    close(fd);

    if (refitted == 0) return 0;
    if (!ctx->refit->refitter->refitCudaEngine()) return -30;
    ctx->refit->lora_dirty = 1;
    return refitted;
}

extern "C" int awzeal_acestep_lora_clear(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    if (!ctx->loaded || !ctx->dit_engine) return -2;
    if (!ctx->refit || !ctx->refit->lora_dirty) return 0;
    /* Recreate dit_engine from the mmap'd AWAC bundle for bit-exact baseline restoration. */
    return acestep_recreate_dit_engine(ctx);
}

/* ============================================================================
 * 6. Inference Pipeline (Rectified-Flow DiT + AutoencoderOobleck VAE + PCM16)
 * ============================================================================ */

static int acestep_run_core(
    AceStepCtx  *ctx,
    int          cond_len,
    int          num_frames,
    int          steps,
    uint64_t     seed,
    float        cfg,
    volatile int *preempt_flag,
    int16_t     *out_pcm16,
    size_t      *out_num_samples
) {
    if (num_frames <= 0 || (uint32_t)num_frames > ctx->hdr.max_frames) return -20;
    if (cond_len <= 0 || (uint32_t)cond_len > ctx->hdr.max_cond_len) return -21;
    if (steps <= 0) steps = (int)(ctx->hdr.default_steps > 0 ? ctx->hdr.default_steps : 8);

    const uint32_t C = ctx->hdr.latent_channels;
    const size_t lat_elems = (size_t)C * (size_t)num_frames;
    const size_t num_samples = (size_t)num_frames * (size_t)ctx->hop_samples;
    const size_t aud_elems = (size_t)ctx->hdr.audio_channels * num_samples;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_ACESTEP_ERR_PREEMPTED;
    }

    /* 1. Initialize deterministic latent noise [1, C, T] in VRAM */
    {
        size_t pairs = (lat_elems + 1u) / 2u;
        int threads = 256;
        int blocks = (int)((pairs + threads - 1u) / threads);
        k_acestep_init_noise<<<blocks, threads, 0, ctx->stream>>>(ctx->d_x, lat_elems, seed, 1.0f);
    }

    if (ctx->dit_is_fp16) {
        size_t cond_elems = (size_t)cond_len * (size_t)ctx->hdr.cond_dim;
        int threads = 256;
        int blocks = (int)((cond_elems + threads - 1u) / threads);
        k_acestep_f32_to_f16<<<blocks, threads, 0, ctx->stream>>>(ctx->d_cond, ctx->d_cond_f16, cond_elems);
    }

    /* Configure DiT dynamic input shapes & tensor addresses */
    ctx->dit_ctx->setInputShape(ctx->dit_x_name, nvinfer1::Dims{3, {1, (int32_t)C, num_frames}});
    ctx->dit_ctx->setInputShape(ctx->dit_cond_name, nvinfer1::Dims{3, {1, cond_len, (int32_t)ctx->hdr.cond_dim}});
    if (ctx->dit_is_fp16) {
        ctx->dit_ctx->setTensorAddress(ctx->dit_x_name, ctx->d_x_f16);
        ctx->dit_ctx->setTensorAddress(ctx->dit_t_name, ctx->d_t_f16);
        ctx->dit_ctx->setTensorAddress(ctx->dit_cond_name, ctx->d_cond_f16);
        if (ctx->dit_has_cfg && ctx->dit_cfg_name) {
            ctx->dit_ctx->setTensorAddress(ctx->dit_cfg_name, ctx->d_cfg_f16);
        }
        ctx->dit_ctx->setTensorAddress(ctx->dit_out_name, ctx->d_v_pred_f16);
    } else {
        ctx->dit_ctx->setTensorAddress(ctx->dit_x_name, ctx->d_x);
        ctx->dit_ctx->setTensorAddress(ctx->dit_t_name, ctx->d_t);
        ctx->dit_ctx->setTensorAddress(ctx->dit_cond_name, ctx->d_cond);
        if (ctx->dit_has_cfg && ctx->dit_cfg_name) {
            ctx->dit_ctx->setTensorAddress(ctx->dit_cfg_name, ctx->d_cfg);
        }
        ctx->dit_ctx->setTensorAddress(ctx->dit_out_name, ctx->d_v_pred);
    }

    if (ctx->dit_has_cfg && ctx->dit_cfg_name) {
        if (ctx->dit_is_fp16) {
            __half h_cfg = __float2half(cfg);
            cudaMemcpyAsync(ctx->d_cfg_f16, &h_cfg, sizeof(__half), cudaMemcpyHostToDevice, ctx->stream);
        } else {
            cudaMemcpyAsync(ctx->d_cfg, &cfg, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
        }
    }

    /* 2. Rectified-Flow Euler loop (t: 1.0 -> 0.0) with P0 preemption check per step */
    for (int k = 0; k < steps; k++) {
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_ACESTEP_ERR_PREEMPTED;
        }

        float t_cur = 1.0f - (float)k / (float)steps;
        float t_next = 1.0f - (float)(k + 1) / (float)steps;
        float dt = t_next - t_cur;

        if (ctx->dit_is_fp16) {
            __half h_t = __float2half(t_cur);
            cudaMemcpyAsync(ctx->d_t_f16, &h_t, sizeof(__half), cudaMemcpyHostToDevice, ctx->stream);
            int threads = 256;
            int blocks = (int)((lat_elems + threads - 1u) / threads);
            k_acestep_f32_to_f16<<<blocks, threads, 0, ctx->stream>>>(ctx->d_x, ctx->d_x_f16, lat_elems);
        } else {
            cudaMemcpyAsync(ctx->d_t, &t_cur, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
        }

        if (!ctx->dit_ctx->enqueueV3(ctx->stream)) {
            return -30;
        }

        int threads = 256;
        int blocks = (int)((lat_elems + threads - 1u) / threads);
        if (ctx->dit_is_fp16) {
            k_acestep_f16_to_f32<<<blocks, threads, 0, ctx->stream>>>(ctx->d_v_pred_f16, ctx->d_v_pred, lat_elems);
        }
        k_acestep_flow_step<<<blocks, threads, 0, ctx->stream>>>(ctx->d_x, ctx->d_v_pred, dt, lat_elems);

        /* Sync between steps for clean P0 preemption granularity */
        if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
            return -31;
        }
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_ACESTEP_ERR_PREEMPTED;
        }
    }

    /* 3. AutoencoderOobleck VAE decode [1, C, T] -> [1, audio_channels, T * hop] */
    ctx->vae_ctx->setInputShape(ctx->vae_in_name, nvinfer1::Dims{3, {1, (int32_t)C, num_frames}});
    if (ctx->vae_is_fp16) {
        int threads = 256;
        int blocks = (int)((lat_elems + threads - 1u) / threads);
        k_acestep_f32_to_f16<<<blocks, threads, 0, ctx->stream>>>(ctx->d_x, ctx->d_x_f16, lat_elems);
        ctx->vae_ctx->setTensorAddress(ctx->vae_in_name, ctx->d_x_f16);
        ctx->vae_ctx->setTensorAddress(ctx->vae_out_name, ctx->d_audio_f16);
    } else {
        ctx->vae_ctx->setTensorAddress(ctx->vae_in_name, ctx->d_x);
        ctx->vae_ctx->setTensorAddress(ctx->vae_out_name, ctx->d_audio_f32);
    }

    if (!ctx->vae_ctx->enqueueV3(ctx->stream)) {
        return -32;
    }

    if (ctx->vae_is_fp16) {
        int threads = 256;
        int blocks = (int)((aud_elems + threads - 1u) / threads);
        k_acestep_f16_to_f32<<<blocks, threads, 0, ctx->stream>>>(ctx->d_audio_f16, ctx->d_audio_f32, aud_elems);
    }

    /* 4. Planar float [-1, 1] -> interleaved int16 PCM in VRAM */
    {
        int threads = 256;
        int blocks = (int)((num_samples + threads - 1u) / threads);
        k_acestep_f32_to_pcm16<<<blocks, threads, 0, ctx->stream>>>(
            ctx->d_audio_f32, ctx->d_pcm16, (int)ctx->hdr.audio_channels, num_samples
        );
    }

    /* 5. Single D2H copy of interleaved PCM16 */
    if (cudaMemcpyAsync(
            out_pcm16, ctx->d_pcm16, aud_elems * sizeof(int16_t),
            cudaMemcpyDeviceToHost, ctx->stream
        ) != cudaSuccess) {
        return -33;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return -34;
    }
    if (out_num_samples) *out_num_samples = num_samples;
    return 0;
}

extern "C" int awzeal_acestep_generate(
    void         *ctx_ptr,
    const float  *cond_f32,
    int           cond_len,
    int           num_frames,
    int           steps,
    uint64_t      seed,
    float         cfg,
    volatile int *preempt_flag,
    int16_t      *out_pcm16,
    size_t       *out_num_samples
) {
    if (!ctx_ptr || !cond_f32 || !out_pcm16) return -1;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (cond_len <= 0 || (uint32_t)cond_len > ctx->hdr.max_cond_len) return -3;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    size_t cond_bytes = (size_t)cond_len * (size_t)ctx->hdr.cond_dim * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_cond, cond_f32, cond_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    return acestep_run_core(ctx, cond_len, num_frames, steps, seed, cfg, preempt_flag, out_pcm16, out_num_samples);
}

extern "C" int awzeal_acestep_generate_tokens(
    void          *ctx_ptr,
    const int32_t *token_ids,
    int            cond_len,
    int            num_frames,
    int            steps,
    uint64_t       seed,
    float          cfg,
    volatile int  *preempt_flag,
    int16_t       *out_pcm16,
    size_t        *out_num_samples
) {
    if (!ctx_ptr || !token_ids || !out_pcm16) return -1;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (!ctx->has_text_enc || !ctx->text_ctx) return -3;
    if (cond_len <= 0 || (uint32_t)cond_len > ctx->hdr.max_cond_len) return -4;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -5;

    if (ctx->text_enc_int64) {
        std::vector<int64_t> ids64((size_t)cond_len);
        for (int i = 0; i < cond_len; i++) ids64[(size_t)i] = (int64_t)token_ids[i];
        if (cudaMemcpyAsync(ctx->d_token_ids, ids64.data(), (size_t)cond_len * sizeof(int64_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -6;
        }
    } else {
        if (cudaMemcpyAsync(ctx->d_token_ids, token_ids, (size_t)cond_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -6;
        }
    }

    ctx->text_ctx->setInputShape(ctx->text_in_name, nvinfer1::Dims{2, {1, cond_len}});
    ctx->text_ctx->setTensorAddress(ctx->text_in_name, ctx->d_token_ids);
    ctx->text_ctx->setTensorAddress(ctx->text_out_name, ctx->d_cond);
    if (!ctx->text_ctx->enqueueV3(ctx->stream)) {
        return -7;
    }
    return acestep_run_core(ctx, cond_len, num_frames, steps, seed, cfg, preempt_flag, out_pcm16, out_num_samples);
}

extern "C" int awzeal_acestep_lm_step_logits(
    void          *ctx_ptr,
    const int32_t *token_ids,
    int            seq_len,
    float         *out_logits_f32,
    uint32_t       max_vocab
) {
    if (!ctx_ptr || !token_ids || !out_logits_f32) return -1;
    AceStepCtx *ctx = (AceStepCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (!ctx->has_lm_5hz || !ctx->lm_ctx || ctx->lm_vocab_size == 0) return -3;
    if (seq_len <= 0 || (uint32_t)seq_len > ctx->hdr.max_cond_len) return -4;
    if (max_vocab < ctx->lm_vocab_size) return -5;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -6;

    if (ctx->lm_int64) {
        std::vector<int64_t> ids64((size_t)seq_len);
        for (int i = 0; i < seq_len; i++) ids64[(size_t)i] = (int64_t)token_ids[i];
        if (cudaMemcpyAsync(ctx->d_lm_token_ids, ids64.data(), (size_t)seq_len * sizeof(int64_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -7;
        }
    } else {
        if (cudaMemcpyAsync(ctx->d_lm_token_ids, token_ids, (size_t)seq_len * sizeof(int32_t),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -7;
        }
    }

    ctx->lm_ctx->setInputShape(ctx->lm_in_name, nvinfer1::Dims{2, {1, seq_len}});
    ctx->lm_ctx->setTensorAddress(ctx->lm_in_name, ctx->d_lm_token_ids);
    ctx->lm_ctx->setTensorAddress(ctx->lm_out_name, ctx->d_lm_logits);
    if (!ctx->lm_ctx->enqueueV3(ctx->stream)) {
        return -8;
    }
    if (cudaMemcpyAsync(out_logits_f32, ctx->d_lm_logits, (size_t)ctx->lm_vocab_size * sizeof(float),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -9;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return -10;
    }
    return (int)ctx->lm_vocab_size;
}

/* ============================================================================
 * 7. Native GPU TRT 10.13 Selftest AWAC Bundle Builder (<2s, <120 MiB VRAM)
 * ============================================================================ */

static uint64_t acestep_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void acestep_fill_normal(std::vector<float> &v, float std_dev, uint64_t *state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)(acestep_host_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(acestep_host_splitmix64(state) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)std_dev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t acestep_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_acestep_build_selftest_plan(
    const char *out_path,
    int         latent_channels,
    int         latent_rate_hz,
    int         sample_rate,
    int         audio_channels,
    int         cond_dim,
    int         max_frames,
    int         max_cond_len,
    int         default_steps,
    int         fp16,
    int         refittable
) {
    if (!out_path || latent_channels <= 0 || latent_rate_hz <= 0 ||
        sample_rate <= 0 || audio_channels <= 0 || cond_dim <= 0 ||
        max_frames <= 0 || max_cond_len <= 0 || default_steps <= 0) {
        return -1;
    }
    int hop_samples = sample_rate / latent_rate_hz;
    if (hop_samples <= 0) return -1;

    uint64_t rng_state = 2026120315ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_acestep_trt_logger);
    if (!builder) return -2;

    auto build_engine = [&](auto &&fn, int make_refit, std::vector<uint8_t> &out_bytes) -> int {
        nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
        if (!net) return -1;
        nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
        if (!cfg) { delete net; return -2; }
        cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 128ULL << 20);
        if (fp16 && builder->platformHasFastFp16()) {
            cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
        }
        if (make_refit) {
            cfg->setFlag(nvinfer1::BuilderFlag::kREFIT);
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

    std::vector<uint8_t> text_blob, dit_blob, vae_blob;
    int opt_t = (max_frames / 2) > 0 ? (max_frames / 2) : 1;
    int opt_l = (max_cond_len / 2) > 0 ? (max_cond_len / 2) : 1;

    /* 1. text_enc: input_ids [1, L] -> cond [1, L, cond_dim] */
    std::vector<float> te_scale(1, 0.01f);
    std::vector<float> te_proj((size_t)cond_dim);
    acestep_fill_normal(te_proj, 0.05f, &rng_state);
    int rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *inp = net->addInput("input_ids", nvinfer1::DataType::kINT32, nvinfer1::Dims{2, {1, -1}});
        auto *prof = b->createOptimizationProfile();
        prof->setDimensions("input_ids", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{2, {1, 1}});
        prof->setDimensions("input_ids", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{2, {1, opt_l}});
        prof->setDimensions("input_ids", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{2, {1, max_cond_len}});
        cfg->addOptimizationProfile(prof);

        auto *cast = net->addCast(*inp, nvinfer1::DataType::kFLOAT);
        auto *c_scale = net->addConstant(nvinfer1::Dims{3, {1, 1, 1}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, te_scale.data(), 1});
        auto *shuf = net->addShuffle(*cast->getOutput(0));
        shuf->setReshapeDimensions(nvinfer1::Dims{3, {1, -1, 1}});
        auto *mul = net->addElementWise(*shuf->getOutput(0), *c_scale->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *c_proj = net->addConstant(nvinfer1::Dims{3, {1, 1, cond_dim}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, te_proj.data(), cond_dim});
        auto *omul = net->addElementWise(*mul->getOutput(0), *c_proj->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *act = net->addActivation(*omul->getOutput(0), nvinfer1::ActivationType::kTANH);
        act->getOutput(0)->setName("cond");
        net->markOutput(*act->getOutput(0));
    }, 0, text_blob);
    if (rc != 0) { delete builder; return -3; }

    /* 2. dit_step: (x [1, C, T], t [1], cond [1, L, D], cfg [1]) -> v_pred [1, C, T] */
    std::vector<float> dit_conv_w((size_t)latent_channels * (size_t)latent_channels * 3u);
    std::vector<float> dit_conv_b((size_t)latent_channels, 0.0f);
    std::vector<float> dit_cproj_w((size_t)cond_dim * (size_t)latent_channels);
    std::vector<float> dit_gain(1, 0.05f);
    acestep_fill_normal(dit_conv_w, 0.05f, &rng_state);
    acestep_fill_normal(dit_cproj_w, 0.06f, &rng_state);

    rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *x = net->addInput("x", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, latent_channels, -1}});
        auto *t = net->addInput("t", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {1}});
        auto *cond = net->addInput("cond", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, cond_dim}});
        auto *g = net->addInput("cfg", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {1}});

        auto *prof = b->createOptimizationProfile();
        prof->setDimensions("x", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, latent_channels, 1}});
        prof->setDimensions("x", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, latent_channels, opt_t}});
        prof->setDimensions("x", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, latent_channels, max_frames}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, cond_dim}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_l, cond_dim}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_cond_len, cond_dim}});
        cfg->addOptimizationProfile(prof);

        auto *x4 = net->addShuffle(*x);
        x4->setReshapeDimensions(nvinfer1::Dims{4, {1, latent_channels, 1, -1}});

        nvinfer1::Weights w_conv{nvinfer1::DataType::kFLOAT, dit_conv_w.data(), (int64_t)dit_conv_w.size()};
        nvinfer1::Weights b_conv{nvinfer1::DataType::kFLOAT, dit_conv_b.data(), (int64_t)dit_conv_b.size()};
        auto *conv = net->addConvolutionNd(*x4->getOutput(0), latent_channels, nvinfer1::Dims{2, {1, 3}}, w_conv, b_conv);
        conv->setPaddingNd(nvinfer1::Dims{2, {0, 1}});
        conv->setName("dit.conv");
        net->setWeightsName(w_conv, "dit.conv.weight");
        net->setWeightsName(b_conv, "dit.conv.bias");

        auto *conv3 = net->addShuffle(*conv->getOutput(0));
        conv3->setReshapeDimensions(nvinfer1::Dims{3, {1, latent_channels, -1}});

        auto *red = net->addReduce(*cond, nvinfer1::ReduceOperation::kAVG, 1u << 1, false);
        nvinfer1::Weights w_cproj{nvinfer1::DataType::kFLOAT, dit_cproj_w.data(), (int64_t)dit_cproj_w.size()};
        auto *cproj = net->addConstant(nvinfer1::Dims{2, {cond_dim, latent_channels}}, w_cproj);
        cproj->setName("dit.cproj");
        net->setWeightsName(w_cproj, "dit.cproj.weight");

        auto *mm = net->addMatrixMultiply(*red->getOutput(0), nvinfer1::MatrixOperation::kNONE,
                                          *cproj->getOutput(0), nvinfer1::MatrixOperation::kNONE);
        auto *mm3 = net->addShuffle(*mm->getOutput(0));
        mm3->setReshapeDimensions(nvinfer1::Dims{3, {1, latent_channels, 1}});

        auto *t3 = net->addShuffle(*t);
        t3->setReshapeDimensions(nvinfer1::Dims{3, {1, 1, 1}});
        auto *g3 = net->addShuffle(*g);
        g3->setReshapeDimensions(nvinfer1::Dims{3, {1, 1, 1}});
        auto *tg = net->addElementWise(*t3->getOutput(0), *g3->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *cg = net->addConstant(nvinfer1::Dims{3, {1, 1, 1}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dit_gain.data(), 1});
        auto *mod = net->addElementWise(*tg->getOutput(0), *cg->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *cmod = net->addElementWise(*mm3->getOutput(0), *mod->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *sum = net->addElementWise(*conv3->getOutput(0), *cmod->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
        auto *act = net->addActivation(*sum->getOutput(0), nvinfer1::ActivationType::kTANH);
        act->getOutput(0)->setName("v_pred");
        net->markOutput(*act->getOutput(0));
    }, refittable, dit_blob);
    if (rc != 0) { delete builder; return -4; }

    /* 3. vae_dec: latent [1, C, T] -> audio [1, audio_channels, T * hop_samples] */
    std::vector<float> vae_w((size_t)audio_channels * (size_t)latent_channels * 3u);
    std::vector<float> vae_b((size_t)audio_channels, 0.0f);
    acestep_fill_normal(vae_w, 0.15f, &rng_state);

    rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *lat = net->addInput("latent", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, latent_channels, -1}});
        auto *prof = b->createOptimizationProfile();
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, latent_channels, 1}});
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, latent_channels, opt_t}});
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, latent_channels, max_frames}});
        cfg->addOptimizationProfile(prof);

        auto *lat4 = net->addShuffle(*lat);
        lat4->setReshapeDimensions(nvinfer1::Dims{4, {1, latent_channels, 1, -1}});

        auto *conv = net->addConvolutionNd(
            *lat4->getOutput(0), audio_channels, nvinfer1::Dims{2, {1, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, vae_w.data(), (int64_t)vae_w.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, vae_b.data(), (int64_t)vae_b.size()}
        );
        conv->setPaddingNd(nvinfer1::Dims{2, {0, 1}});
        auto *rsz = net->addResize(*conv->getOutput(0));
        rsz->setResizeMode(nvinfer1::InterpolationMode::kLINEAR);
        float scales[4] = {1.0f, 1.0f, 1.0f, (float)hop_samples};
        rsz->setScales(scales, 4);
        auto *out3 = net->addShuffle(*rsz->getOutput(0));
        out3->setReshapeDimensions(nvinfer1::Dims{3, {1, audio_channels, -1}});
        auto *act = net->addActivation(*out3->getOutput(0), nvinfer1::ActivationType::kTANH);
        act->getOutput(0)->setName("audio");
        net->markOutput(*act->getOutput(0));
    }, 0, vae_blob);
    delete builder;
    if (rc != 0) return -5;

    /* Pack AWAC v1 bundle (128-byte aligned) */
    size_t cur = sizeof(AwacHeaderV1);
    size_t text_off = acestep_align128(cur);
    cur = text_off + text_blob.size();
    size_t dit_off = acestep_align128(cur);
    cur = dit_off + dit_blob.size();
    size_t vae_off = acestep_align128(cur);
    size_t total_sz = vae_off + vae_blob.size();

    AwacHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = AWAC_MAGIC;
    hdr.version = AWAC_VERSION;
    hdr.text_enc_offset = text_off;
    hdr.text_enc_size = text_blob.size();
    hdr.lm_5hz_offset = 0;
    hdr.lm_5hz_size = 0;
    hdr.dit_offset = dit_off;
    hdr.dit_size = dit_blob.size();
    hdr.vae_offset = vae_off;
    hdr.vae_size = vae_blob.size();
    hdr.latent_channels = (uint32_t)latent_channels;
    hdr.latent_rate_hz = (uint32_t)latent_rate_hz;
    hdr.sample_rate = (uint32_t)sample_rate;
    hdr.audio_channels = (uint32_t)audio_channels;
    hdr.cond_dim = (uint32_t)cond_dim;
    hdr.max_frames = (uint32_t)max_frames;
    hdr.default_steps = (uint32_t)default_steps;
    hdr.audio_code_offset = 151669u;
    hdr.audio_code_count = 65535u;
    hdr.max_cond_len = (uint32_t)max_cond_len;

    std::string tmp_path = std::string(out_path) + ".tmp";
    FILE *fp = fopen(tmp_path.c_str(), "wb");
    if (!fp) return -6;
    std::vector<uint8_t> zeros(128, 0);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); unlink(tmp_path.c_str()); return -7; }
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
    if (write_seg(text_off, text_blob) != 0 ||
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
