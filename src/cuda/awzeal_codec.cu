/* awzeal_codec.cu -- Plane 1 Native TensorRT 10.13 + CUDA Neural Audio/Video
 * Codec Kernel (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWCD" v1):
 *   128-byte header (magic="AWCD", version=1, enc_net + dec_net + RVQ codebooks
 *                    offset/size pairs, modality, channel/sample_rate/hop/latent
 *                    geometry, n_codebooks, codebook_size, bits_per_code)
 *   + Engine 0: enc_net   (TRT 10.13 encoder: [1, C, 1, S] -> [1, D, 1, T])
 *   + Engine 1: dec_net   (TRT 10.13 decoder: [1, D, 1, T] -> [1, C, 1, S])
 *   + Section 2: codebooks (float32[K, V, D] RVQ codebook table, 128-byte aligned)
 *
 * Pipeline in VRAM (ZERO host round-trips between encode, RVQ, and decode):
 *   Encode:
 *     1. H2D copy raw signal [C, S] -> d_sig_in (and FP16 cast if enc_is_fp16)
 *     2. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *     3. TRT enc_net(d_sig_in) -> d_enc_lat [1, D, 1, T]
 *     4. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *     5. CUDA k_rvq_quantize -> nearest-codebook residual vector quantization
 *        across active_codebooks stages -> d_tokens uint16[active_K, T]
 *     6. D2H copy compact neural token stream uint16[active_K, T]
 *   Decode:
 *     1. H2D copy tokens uint16[active_K, T] -> d_tokens
 *     2. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *     3. CUDA k_rvq_dequantize -> codebook lookup + residual sum -> d_dec_lat [1, D, 1, T]
 *     4. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *     5. TRT dec_net(d_dec_lat) -> d_sig_out [1, C, 1, S]
 *     6. D2H copy reconstructed signal [C, S]
 *   Roundtrip:
 *     H2D -> enc_net -> k_rvq_quantize -> k_rvq_dequantize -> dec_net -> D2H
 *     (single VRAM pipeline with atomic P0 preemption checks between every stage)
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_codec.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_codec.so
 */

#include <NvInfer.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <fcntl.h>
#include <float.h>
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

#define AWCD_MAGIC 0x44435741u /* "AWCD" little-endian */
#define AWCD_VERSION 1u
#define AWZEAL_CODEC_ERR_PREEMPTED (-100)

#define AWCD_MODALITY_AUDIO     0u
#define AWCD_MODALITY_VIDEO     1u
#define AWCD_MODALITY_AV_HYBRID 2u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWCD v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealCodecTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_codec TRT ERR] %s\n", msg);
        }
    }
};

static AwzealCodecTrtLogger g_codec_trt_logger;

struct AwcdHeaderV1 {
    uint32_t magic;         /* 0x44435741 ("AWCD") */
    uint32_t version;       /* 1 */
    uint64_t enc_offset;    /* Engine 0: enc_net TRT engine */
    uint64_t enc_size;
    uint64_t dec_offset;    /* Engine 1: dec_net TRT engine */
    uint64_t dec_size;
    uint64_t cb_offset;     /* Section 2: RVQ codebooks float32[K, V, D] */
    uint64_t cb_size;
    uint32_t modality;      /* 0=audio, 1=video, 2=av_hybrid */
    uint32_t in_channels;   /* C (e.g. 1 mono audio, 3 RGB video) */
    uint32_t sample_rate;   /* Hz (e.g. 24000 for Mimi/EnCodec) */
    uint32_t frame_samples; /* S_max = max_frames * hop_size */
    uint32_t hop_size;      /* Stride S / T (e.g. 64) */
    uint32_t latent_dim;    /* D (e.g. 32 or 64) */
    uint32_t max_frames;    /* T_max */
    uint32_t n_codebooks;   /* K (RVQ stages, e.g. 4 or 8) */
    uint32_t codebook_size; /* V (entries per codebook, e.g. 256 or 1024) */
    uint32_t bits_per_code; /* ceil(log2(V)), e.g. 8 or 10 */
    uint32_t flags;         /* bit 0: fp16 */
    float    input_scale;   /* optional scale factor (default 1.0f) */
    uint8_t  reserved[24];
};

static_assert(sizeof(AwcdHeaderV1) == 128, "AwcdHeaderV1 must be 128 bytes");

struct CodecCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwcdHeaderV1 hdr;

    int                          loaded;
    int                          enc_in_fp16;
    int                          enc_out_fp16;
    int                          dec_in_fp16;
    int                          dec_out_fp16;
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
    size_t codebook_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU buffers (allocated on load, freed on unload -> 0 MiB idle) */
    float    *d_codebooks;    /* [K, V, D] */
    float    *d_sig_in;       /* [C, S_max] */
    __half   *d_sig_in_f16;   /* [C, S_max] (if enc_in_fp16) */
    float    *d_enc_lat;      /* [D, T_max] */
    __half   *d_enc_lat_f16;  /* [D, T_max] (if enc_out_fp16) */
    uint16_t *d_tokens;       /* [K, T_max] */
    float    *d_dec_lat;      /* [D, T_max] */
    __half   *d_dec_lat_f16;  /* [D, T_max] (if dec_in_fp16) */
    float    *d_sig_out;      /* [C, S_max] */
    __half   *d_sig_out_f16;  /* [C, S_max] (if dec_out_fp16) */
};

/* ============================================================================
 * 1. CUDA Kernels (FP16 Conversions, RVQ Nearest-Codebook Quantize & Dequantize)
 * ============================================================================ */

__global__ void k_codec_f32_to_f16(
    const float *__restrict__ src,
    __half      *__restrict__ dst,
    size_t                    n,
    float                     scale
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    float v = src[idx] * scale;
    if (!(v == v)) v = 0.0f;
    dst[idx] = __float2half(v);
}

__global__ void k_codec_f16_to_f32(
    const __half *__restrict__ src,
    float        *__restrict__ dst,
    size_t                     n,
    float                      inv_scale
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    float v = __half2float(src[idx]) * inv_scale;
    if (!(v == v)) v = 0.0f;
    dst[idx] = v;
}

__global__ void k_codec_scale_f32(
    float *__restrict__ buf,
    size_t              n,
    float               scale
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= n) return;
    float v = buf[idx] * scale;
    if (!(v == v)) v = 0.0f;
    buf[idx] = v;
}

/* Fused Residual Vector Quantization (RVQ) nearest-codebook kernel in VRAM.
 *
 * Grid: (T,), Block: (256,), Shared Memory: D * sizeof(float)
 * Input latent layout (from TRT enc_net [1, D, 1, T]): d_lat[d * T + t]
 * Codebook layout: d_codebooks[((k * V) + v) * D + d]
 * Output tokens layout: d_tokens[k * T + t] (uint16_t)
 */
__global__ void k_rvq_quantize(
    const float  *__restrict__ d_lat_f32,   /* non-null if FP32 */
    const __half *__restrict__ d_lat_f16,   /* non-null if FP16 */
    const float  *__restrict__ d_codebooks, /* [K, V, D] */
    uint16_t     *__restrict__ d_tokens,    /* [active_K, T] */
    int                        T,
    int                        D,
    int                        active_K,
    int                        V
) {
    extern __shared__ float s_res[]; /* [D] current residual vector for frame t */
    __shared__ float    s_dist[256];
    __shared__ uint32_t s_idx[256];

    int t    = (int)blockIdx.x;
    int tid  = (int)threadIdx.x;
    int bdim = (int)blockDim.x;
    if (t >= T) return;

    /* Load initial continuous latent vector for frame t into shared memory */
    for (int d = tid; d < D; d += bdim) {
        size_t pos = (size_t)d * (size_t)T + (size_t)t;
        float val = d_lat_f16 ? __half2float(d_lat_f16[pos]) : d_lat_f32[pos];
        if (!(val == val)) val = 0.0f;
        s_res[d] = val;
    }
    __syncthreads();

    /* Sequential residual quantization across K stages */
    for (int k = 0; k < active_K; k++) {
        const float *cb_k = d_codebooks + ((size_t)k * (size_t)V * (size_t)D);

        float    best_dist = FLT_MAX;
        uint32_t best_idx  = 0u;

        for (int v = tid; v < V; v += bdim) {
            const float *vec = cb_k + (size_t)v * (size_t)D;
            float dist = 0.0f;
            for (int d = 0; d < D; d++) {
                float diff = s_res[d] - vec[d];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx  = (uint32_t)v;
            }
        }

        s_dist[tid] = best_dist;
        s_idx[tid]  = best_idx;
        __syncthreads();

        /* Parallel min-reduction across 256 threads */
        for (int s = bdim >> 1; s > 0; s >>= 1) {
            if (tid < s) {
                float    d_other = s_dist[tid + s];
                uint32_t i_other = s_idx[tid + s];
                if (d_other < s_dist[tid] || (d_other == s_dist[tid] && i_other < s_idx[tid])) {
                    s_dist[tid] = d_other;
                    s_idx[tid]  = i_other;
                }
            }
            __syncthreads();
        }

        uint32_t chosen_v = s_idx[0];
        if (tid == 0) {
            d_tokens[(size_t)k * (size_t)T + (size_t)t] = (uint16_t)chosen_v;
        }

        /* Subtract chosen codebook vector from residual for next RVQ stage */
        if (k + 1 < active_K) {
            const float *chosen_vec = cb_k + (size_t)chosen_v * (size_t)D;
            for (int d = tid; d < D; d += bdim) {
                s_res[d] -= chosen_vec[d];
            }
            __syncthreads();
        }
    }
}

/* RVQ Dequantization kernel in VRAM: sums codebook embeddings across active_K
 * stages for each (d, t) and writes [1, D, 1, T] directly for TRT dec_net.
 */
__global__ void k_rvq_dequantize(
    const uint16_t *__restrict__ d_tokens,    /* [active_K, T] */
    const float    *__restrict__ d_codebooks, /* [K, V, D] */
    float          *__restrict__ d_lat_f32,   /* [D, T] */
    __half         *__restrict__ d_lat_f16,   /* optional [D, T] */
    int                          T,
    int                          D,
    int                          active_K,
    int                          V
) {
    size_t idx   = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)D * (size_t)T;
    if (idx >= total) return;

    int d = (int)(idx / (size_t)T);
    int t = (int)(idx % (size_t)T);

    float acc = 0.0f;
    for (int k = 0; k < active_K; k++) {
        uint32_t v = (uint32_t)d_tokens[(size_t)k * (size_t)T + (size_t)t];
        if (v < (uint32_t)V) {
            acc += d_codebooks[((size_t)k * (size_t)V + (size_t)v) * (size_t)D + (size_t)d];
        }
    }

    d_lat_f32[idx] = acc;
    if (d_lat_f16) {
        d_lat_f16[idx] = __float2half(acc);
    }
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int codec_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *codec_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && codec_engine_has_tensor(eng, preferred) &&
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

static int codec_maybe_set_shape(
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

static inline int codec_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void codec_free_gpu(CodecCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_codebooks)   { cudaFree(ctx->d_codebooks);   ctx->d_codebooks = nullptr; }
    if (ctx->d_sig_in)      { cudaFree(ctx->d_sig_in);      ctx->d_sig_in = nullptr; }
    if (ctx->d_sig_in_f16)  { cudaFree(ctx->d_sig_in_f16);  ctx->d_sig_in_f16 = nullptr; }
    if (ctx->d_enc_lat)     { cudaFree(ctx->d_enc_lat);     ctx->d_enc_lat = nullptr; }
    if (ctx->d_enc_lat_f16) { cudaFree(ctx->d_enc_lat_f16); ctx->d_enc_lat_f16 = nullptr; }
    if (ctx->d_tokens)      { cudaFree(ctx->d_tokens);      ctx->d_tokens = nullptr; }
    if (ctx->d_dec_lat)     { cudaFree(ctx->d_dec_lat);     ctx->d_dec_lat = nullptr; }
    if (ctx->d_dec_lat_f16) { cudaFree(ctx->d_dec_lat_f16); ctx->d_dec_lat_f16 = nullptr; }
    if (ctx->d_sig_out)     { cudaFree(ctx->d_sig_out);     ctx->d_sig_out = nullptr; }
    if (ctx->d_sig_out_f16) { cudaFree(ctx->d_sig_out_f16); ctx->d_sig_out_f16 = nullptr; }

    delete ctx->dec_ctx;    ctx->dec_ctx = nullptr;
    delete ctx->dec_engine; ctx->dec_engine = nullptr;
    delete ctx->enc_ctx;    ctx->enc_ctx = nullptr;
    delete ctx->enc_engine; ctx->enc_engine = nullptr;
    delete ctx->runtime;    ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes   = 0;
    ctx->codebook_vram_bytes = 0;
    ctx->scratch_vram_bytes  = 0;
    ctx->loaded = 0;
}

static int codec_load_gpu(CodecCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_codec_trt_logger);
    if (!ctx->runtime) {
        codec_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: enc_net */
    ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.enc_offset, (size_t)ctx->hdr.enc_size
    );
    if (!ctx->enc_engine) { codec_free_gpu(ctx); return -5; }
    ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
    if (!ctx->enc_ctx) { codec_free_gpu(ctx); return -6; }
    ctx->enc_in_name  = codec_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "signal");
    ctx->enc_out_name = codec_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT, "latent");
    if (!ctx->enc_in_name || !ctx->enc_out_name) { codec_free_gpu(ctx); return -7; }
    ctx->enc_in_fp16  = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
    ctx->enc_out_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 1: dec_net */
    ctx->dec_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.dec_offset, (size_t)ctx->hdr.dec_size
    );
    if (!ctx->dec_engine) { codec_free_gpu(ctx); return -8; }
    ctx->dec_ctx = ctx->dec_engine->createExecutionContext();
    if (!ctx->dec_ctx) { codec_free_gpu(ctx); return -9; }
    ctx->dec_in_name  = codec_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kINPUT, "latent");
    ctx->dec_out_name = codec_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kOUTPUT, "signal");
    if (!ctx->dec_in_name || !ctx->dec_out_name) { codec_free_gpu(ctx); return -10; }
    ctx->dec_in_fp16  = (ctx->dec_engine->getTensorDataType(ctx->dec_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
    ctx->dec_out_fp16 = (ctx->dec_engine->getTensorDataType(ctx->dec_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Section 2: Upload RVQ codebooks [K, V, D] to VRAM */
    size_t cb_bytes = (size_t)ctx->hdr.n_codebooks * (size_t)ctx->hdr.codebook_size *
                      (size_t)ctx->hdr.latent_dim * sizeof(float);
    if (cudaMalloc(&ctx->d_codebooks, cb_bytes) != cudaSuccess) {
        codec_free_gpu(ctx);
        return -11;
    }
    if (cudaMemcpyAsync(ctx->d_codebooks, base + ctx->hdr.cb_offset, cb_bytes,
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        codec_free_gpu(ctx);
        return -12;
    }
    ctx->codebook_vram_bytes = cb_bytes;

    /* Allocate VRAM scratch buffers */
    size_t C = (size_t)ctx->hdr.in_channels;
    size_t S = (size_t)ctx->hdr.frame_samples;
    size_t D = (size_t)ctx->hdr.latent_dim;
    size_t T = (size_t)ctx->hdr.max_frames;
    size_t K = (size_t)ctx->hdr.n_codebooks;

    size_t sig_f32 = C * S * sizeof(float);
    size_t sig_f16 = C * S * sizeof(__half);
    size_t lat_f32 = D * T * sizeof(float);
    size_t lat_f16 = D * T * sizeof(__half);
    size_t tok_u16 = K * T * sizeof(uint16_t);

    if (cudaMalloc(&ctx->d_sig_in, sig_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_enc_lat, lat_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_tokens, tok_u16) != cudaSuccess ||
        cudaMalloc(&ctx->d_dec_lat, lat_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_sig_out, sig_f32) != cudaSuccess) {
        codec_free_gpu(ctx);
        return -13;
    }
    size_t scratch = 2u * sig_f32 + 2u * lat_f32 + tok_u16;

    if (ctx->enc_in_fp16) {
        if (cudaMalloc(&ctx->d_sig_in_f16, sig_f16) != cudaSuccess) { codec_free_gpu(ctx); return -14; }
        scratch += sig_f16;
    }
    if (ctx->enc_out_fp16) {
        if (cudaMalloc(&ctx->d_enc_lat_f16, lat_f16) != cudaSuccess) { codec_free_gpu(ctx); return -15; }
        scratch += lat_f16;
    }
    if (ctx->dec_in_fp16) {
        if (cudaMalloc(&ctx->d_dec_lat_f16, lat_f16) != cudaSuccess) { codec_free_gpu(ctx); return -16; }
        scratch += lat_f16;
    }
    if (ctx->dec_out_fp16) {
        if (cudaMalloc(&ctx->d_sig_out_f16, sig_f16) != cudaSuccess) { codec_free_gpu(ctx); return -17; }
        scratch += sig_f16;
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        codec_free_gpu(ctx);
        return -18;
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.enc_size
               + (size_t)ctx->dec_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.dec_size;
    size_t non_eng = ctx->codebook_vram_bytes + ctx->scratch_vram_bytes;
    ctx->engine_vram_bytes = (delta > non_eng) ? (delta - non_eng) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_codec_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwcdHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwcdHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwcdHeaderV1));
    size_t expected_cb_bytes = (size_t)hdr.n_codebooks * (size_t)hdr.codebook_size *
                               (size_t)hdr.latent_dim * sizeof(float);

    if (hdr.magic != AWCD_MAGIC || hdr.version != AWCD_VERSION ||
        hdr.enc_size == 0 || hdr.enc_offset + hdr.enc_size > fsz ||
        hdr.dec_size == 0 || hdr.dec_offset + hdr.dec_size > fsz ||
        hdr.cb_size < expected_cb_bytes || hdr.cb_offset + hdr.cb_size > fsz ||
        hdr.in_channels == 0 || hdr.hop_size == 0 || hdr.latent_dim == 0 ||
        hdr.max_frames == 0 || hdr.frame_samples < hdr.hop_size ||
        hdr.n_codebooks == 0 || hdr.codebook_size == 0 || hdr.codebook_size > 65535u) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    CodecCtx *ctx = (CodecCtx *)calloc(1, sizeof(CodecCtx));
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

    if (codec_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_codec_reload(void *handle) {
    if (!handle) return -1;
    return codec_load_gpu((CodecCtx *)handle);
}

extern "C" int awzeal_codec_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((CodecCtx *)handle)->loaded;
}

extern "C" size_t awzeal_codec_vram_bytes(void *handle) {
    if (!handle) return 0;
    CodecCtx *ctx = (CodecCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->codebook_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_codec_get_info(
    void *handle,
    int  *out_modality,
    int  *out_in_channels,
    int  *out_sample_rate,
    int  *out_frame_samples,
    int  *out_hop_size,
    int  *out_latent_dim,
    int  *out_max_frames,
    int  *out_n_codebooks,
    int  *out_codebook_size,
    int  *out_bits_per_code
) {
    if (!handle) return -1;
    CodecCtx *ctx = (CodecCtx *)handle;
    if (out_modality)      *out_modality      = (int)ctx->hdr.modality;
    if (out_in_channels)   *out_in_channels   = (int)ctx->hdr.in_channels;
    if (out_sample_rate)   *out_sample_rate   = (int)ctx->hdr.sample_rate;
    if (out_frame_samples) *out_frame_samples = (int)ctx->hdr.frame_samples;
    if (out_hop_size)      *out_hop_size      = (int)ctx->hdr.hop_size;
    if (out_latent_dim)    *out_latent_dim    = (int)ctx->hdr.latent_dim;
    if (out_max_frames)    *out_max_frames    = (int)ctx->hdr.max_frames;
    if (out_n_codebooks)   *out_n_codebooks   = (int)ctx->hdr.n_codebooks;
    if (out_codebook_size) *out_codebook_size = (int)ctx->hdr.codebook_size;
    if (out_bits_per_code) *out_bits_per_code = (int)ctx->hdr.bits_per_code;
    return 0;
}

extern "C" void awzeal_codec_unload(void *handle) {
    if (!handle) return;
    codec_free_gpu((CodecCtx *)handle);
}

extern "C" void awzeal_codec_close(void *handle) {
    if (!handle) return;
    CodecCtx *ctx = (CodecCtx *)handle;
    codec_free_gpu(ctx);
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

/* Internal VRAM helpers for encode and decode stages */
static int codec_run_encode_vram(
    CodecCtx *ctx,
    int       num_samples,
    int       num_frames,
    int       active_K,
    int      *preempt_flag
) {
    int C = (int)ctx->hdr.in_channels;
    int D = (int)ctx->hdr.latent_dim;
    int V = (int)ctx->hdr.codebook_size;
    float scale = (ctx->hdr.input_scale > 0.0f) ? ctx->hdr.input_scale : 1.0f;
    size_t sig_elems = (size_t)C * (size_t)num_samples;

    if (ctx->enc_in_fp16) {
        int blocks = (int)((sig_elems + 255u) / 256u);
        k_codec_f32_to_f16<<<blocks, 256, 0, ctx->stream>>>(
            ctx->d_sig_in, ctx->d_sig_in_f16, sig_elems, scale
        );
    } else if (scale != 1.0f) {
        int blocks = (int)((sig_elems + 255u) / 256u);
        k_codec_scale_f32<<<blocks, 256, 0, ctx->stream>>>(ctx->d_sig_in, sig_elems, scale);
    }

    if (codec_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_CODEC_ERR_PREEMPTED;
    }

    nvinfer1::Dims enc_in_dims{4, {1, (int64_t)C, 1, (int64_t)num_samples}};
    if (!codec_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, enc_in_dims)) {
        return -6;
    }
    void *enc_in_ptr  = ctx->enc_in_fp16  ? (void *)ctx->d_sig_in_f16  : (void *)ctx->d_sig_in;
    void *enc_out_ptr = ctx->enc_out_fp16 ? (void *)ctx->d_enc_lat_f16 : (void *)ctx->d_enc_lat;
    ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, enc_in_ptr);
    ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, enc_out_ptr);
    if (!ctx->enc_ctx->enqueueV3(ctx->stream)) {
        return -7;
    }

    if (codec_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_CODEC_ERR_PREEMPTED;
    }

    size_t smem_bytes = (size_t)D * sizeof(float);
    k_rvq_quantize<<<num_frames, 256, smem_bytes, ctx->stream>>>(
        ctx->enc_out_fp16 ? nullptr : ctx->d_enc_lat,
        ctx->enc_out_fp16 ? ctx->d_enc_lat_f16 : nullptr,
        ctx->d_codebooks,
        ctx->d_tokens,
        num_frames,
        D,
        active_K,
        V
    );

    if (codec_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_CODEC_ERR_PREEMPTED;
    }
    return 0;
}

static int codec_run_decode_vram(
    CodecCtx *ctx,
    int       num_frames,
    int       num_samples,
    int       active_K,
    int      *preempt_flag
) {
    int C = (int)ctx->hdr.in_channels;
    int D = (int)ctx->hdr.latent_dim;
    int V = (int)ctx->hdr.codebook_size;
    float scale = (ctx->hdr.input_scale > 0.0f) ? ctx->hdr.input_scale : 1.0f;
    float inv_scale = 1.0f / scale;

    size_t total_dt = (size_t)D * (size_t)num_frames;
    int blocks_dq = (int)((total_dt + 255u) / 256u);
    k_rvq_dequantize<<<blocks_dq, 256, 0, ctx->stream>>>(
        ctx->d_tokens,
        ctx->d_codebooks,
        ctx->d_dec_lat,
        ctx->dec_in_fp16 ? ctx->d_dec_lat_f16 : nullptr,
        num_frames,
        D,
        active_K,
        V
    );

    if (codec_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_CODEC_ERR_PREEMPTED;
    }

    nvinfer1::Dims dec_in_dims{4, {1, (int64_t)D, 1, (int64_t)num_frames}};
    if (!codec_maybe_set_shape(ctx->dec_engine, ctx->dec_ctx, ctx->dec_in_name, dec_in_dims)) {
        return -8;
    }
    void *dec_in_ptr  = ctx->dec_in_fp16  ? (void *)ctx->d_dec_lat_f16 : (void *)ctx->d_dec_lat;
    void *dec_out_ptr = ctx->dec_out_fp16 ? (void *)ctx->d_sig_out_f16 : (void *)ctx->d_sig_out;
    ctx->dec_ctx->setTensorAddress(ctx->dec_in_name, dec_in_ptr);
    ctx->dec_ctx->setTensorAddress(ctx->dec_out_name, dec_out_ptr);
    if (!ctx->dec_ctx->enqueueV3(ctx->stream)) {
        return -9;
    }

    size_t sig_elems = (size_t)C * (size_t)num_samples;
    if (ctx->dec_out_fp16) {
        int blocks_cv = (int)((sig_elems + 255u) / 256u);
        k_codec_f16_to_f32<<<blocks_cv, 256, 0, ctx->stream>>>(
            ctx->d_sig_out_f16, ctx->d_sig_out, sig_elems, inv_scale
        );
    } else if (inv_scale != 1.0f) {
        int blocks_cv = (int)((sig_elems + 255u) / 256u);
        k_codec_scale_f32<<<blocks_cv, 256, 0, ctx->stream>>>(ctx->d_sig_out, sig_elems, inv_scale);
    }

    if (codec_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_CODEC_ERR_PREEMPTED;
    }
    return 0;
}

extern "C" int awzeal_codec_encode(
    void        *handle,
    const float *signal,
    int          num_samples,
    int          active_codebooks,
    int         *preempt_flag,
    uint16_t    *out_tokens,
    int         *out_num_frames
) {
    if (!handle || !signal || !out_tokens) return -1;
    CodecCtx *ctx = (CodecCtx *)handle;
    if (!ctx->loaded) {
        if (codec_load_gpu(ctx) != 0) return -2;
    }

    int C     = (int)ctx->hdr.in_channels;
    int hop   = (int)ctx->hdr.hop_size;
    int S_max = (int)ctx->hdr.frame_samples;
    int T_max = (int)ctx->hdr.max_frames;
    int K_max = (int)ctx->hdr.n_codebooks;

    if (num_samples <= 0 || num_samples > S_max || (num_samples % hop) != 0) {
        return -3;
    }
    int T = num_samples / hop;
    if (T <= 0 || T > T_max) return -3;

    int K = (active_codebooks > 0 && active_codebooks <= K_max) ? active_codebooks : K_max;
    if (active_codebooks < 0 || active_codebooks > K_max) return -3;

    if (codec_check_preempt(preempt_flag)) return AWZEAL_CODEC_ERR_PREEMPTED;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    size_t sig_bytes = (size_t)C * (size_t)num_samples * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_sig_in, signal, sig_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    int rc = codec_run_encode_vram(ctx, num_samples, T, K, preempt_flag);
    if (rc != 0) return rc;

    size_t tok_bytes = (size_t)K * (size_t)T * sizeof(uint16_t);
    if (cudaMemcpyAsync(out_tokens, ctx->d_tokens, tok_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -11;
    }
    if (codec_check_preempt(preempt_flag)) return AWZEAL_CODEC_ERR_PREEMPTED;

    if (out_num_frames) *out_num_frames = T;
    return 0;
}

extern "C" int awzeal_codec_decode(
    void           *handle,
    const uint16_t *tokens,
    int             num_frames,
    int             active_codebooks,
    int            *preempt_flag,
    float          *out_signal,
    int            *out_num_samples
) {
    if (!handle || !tokens || !out_signal) return -1;
    CodecCtx *ctx = (CodecCtx *)handle;
    if (!ctx->loaded) {
        if (codec_load_gpu(ctx) != 0) return -2;
    }

    int C     = (int)ctx->hdr.in_channels;
    int hop   = (int)ctx->hdr.hop_size;
    int T_max = (int)ctx->hdr.max_frames;
    int K_max = (int)ctx->hdr.n_codebooks;

    if (num_frames <= 0 || num_frames > T_max) return -3;
    int K = (active_codebooks > 0 && active_codebooks <= K_max) ? active_codebooks : K_max;
    if (active_codebooks < 0 || active_codebooks > K_max) return -3;

    int num_samples = num_frames * hop;

    if (codec_check_preempt(preempt_flag)) return AWZEAL_CODEC_ERR_PREEMPTED;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    size_t tok_bytes = (size_t)K * (size_t)num_frames * sizeof(uint16_t);
    if (cudaMemcpyAsync(ctx->d_tokens, tokens, tok_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    int rc = codec_run_decode_vram(ctx, num_frames, num_samples, K, preempt_flag);
    if (rc != 0) return rc;

    size_t sig_bytes = (size_t)C * (size_t)num_samples * sizeof(float);
    if (cudaMemcpyAsync(out_signal, ctx->d_sig_out, sig_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -11;
    }
    if (codec_check_preempt(preempt_flag)) return AWZEAL_CODEC_ERR_PREEMPTED;

    if (out_num_samples) *out_num_samples = num_samples;
    return 0;
}

extern "C" int awzeal_codec_roundtrip(
    void        *handle,
    const float *signal,
    int          num_samples,
    int          active_codebooks,
    int         *preempt_flag,
    uint16_t    *out_tokens,
    float       *out_signal,
    int         *out_num_frames
) {
    if (!handle || !signal || !out_tokens || !out_signal) return -1;
    CodecCtx *ctx = (CodecCtx *)handle;
    if (!ctx->loaded) {
        if (codec_load_gpu(ctx) != 0) return -2;
    }

    int C     = (int)ctx->hdr.in_channels;
    int hop   = (int)ctx->hdr.hop_size;
    int S_max = (int)ctx->hdr.frame_samples;
    int T_max = (int)ctx->hdr.max_frames;
    int K_max = (int)ctx->hdr.n_codebooks;

    if (num_samples <= 0 || num_samples > S_max || (num_samples % hop) != 0) {
        return -3;
    }
    int T = num_samples / hop;
    if (T <= 0 || T > T_max) return -3;

    int K = (active_codebooks > 0 && active_codebooks <= K_max) ? active_codebooks : K_max;
    if (active_codebooks < 0 || active_codebooks > K_max) return -3;

    if (codec_check_preempt(preempt_flag)) return AWZEAL_CODEC_ERR_PREEMPTED;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    size_t sig_bytes = (size_t)C * (size_t)num_samples * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_sig_in, signal, sig_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    int rc = codec_run_encode_vram(ctx, num_samples, T, K, preempt_flag);
    if (rc != 0) return rc;

    rc = codec_run_decode_vram(ctx, T, num_samples, K, preempt_flag);
    if (rc != 0) return rc;

    size_t tok_bytes = (size_t)K * (size_t)T * sizeof(uint16_t);
    if (cudaMemcpyAsync(out_tokens, ctx->d_tokens, tok_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (cudaMemcpyAsync(out_signal, ctx->d_sig_out, sig_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -11;
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -12;
    }
    if (codec_check_preempt(preempt_flag)) return AWZEAL_CODEC_ERR_PREEMPTED;

    if (out_num_frames) *out_num_frames = T;
    return 0;
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWCD Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t codec_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void codec_fill_normal(float *dst, size_t n, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < n; i += 2) {
        double u1 = ((double)((codec_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(codec_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r  = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        dst[i] = (float)(r * cos(th));
        if (i + 1 < n) dst[i + 1] = (float)(r * sin(th));
    }
}

static size_t codec_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

static uint32_t codec_bits_for_vocab(uint32_t v) {
    if (v <= 1u) return 1u;
    uint32_t bits = 0u;
    uint32_t x = v - 1u;
    while (x > 0u) { bits++; x >>= 1; }
    return bits;
}

static int codec_build_trt_enc(
    int                   in_channels,
    int                   hop_size,
    int                   latent_dim,
    int                   max_frames,
    int                   fp16,
    const std::vector<float> &w_dct,
    std::vector<uint8_t> &out_blob
) {
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_codec_trt_logger);
    if (!builder) return -1;

    nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
    if (!net) { delete builder; return -2; }

    nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
    if (!cfg) { delete net; delete builder; return -3; }

    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 48ULL << 20);
    if (fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    int s_min = hop_size;
    int s_opt = ((max_frames >= 2) ? (max_frames / 2) : 1) * hop_size;
    int s_max = max_frames * hop_size;

    auto *inp = net->addInput("signal", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, in_channels, 1, -1}});
    auto *prof = builder->createOptimizationProfile();
    prof->setDimensions("signal", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{4, {1, in_channels, 1, s_min}});
    prof->setDimensions("signal", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{4, {1, in_channels, 1, s_opt}});
    prof->setDimensions("signal", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{4, {1, in_channels, 1, s_max}});
    cfg->addOptimizationProfile(prof);

    std::vector<float> bias((size_t)latent_dim, 0.0f);
    nvinfer1::Weights kw{nvinfer1::DataType::kFLOAT, w_dct.data(), (int64_t)w_dct.size()};
    nvinfer1::Weights bw{nvinfer1::DataType::kFLOAT, bias.data(), (int64_t)bias.size()};

    auto *conv = net->addConvolutionNd(*inp, latent_dim, nvinfer1::Dims{2, {1, hop_size}}, kw, bw);
    conv->setStrideNd(nvinfer1::Dims{2, {1, hop_size}});
    conv->getOutput(0)->setName("latent");
    net->markOutput(*conv->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -4;
    }
    out_blob.resize(mem->size());
    memcpy(out_blob.data(), mem->data(), mem->size());
    delete mem;
    return 0;
}

static int codec_build_trt_dec(
    int                   in_channels,
    int                   hop_size,
    int                   latent_dim,
    int                   max_frames,
    int                   fp16,
    const std::vector<float> &w_dct,
    std::vector<uint8_t> &out_blob
) {
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_codec_trt_logger);
    if (!builder) return -1;

    nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
    if (!net) { delete builder; return -2; }

    nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
    if (!cfg) { delete net; delete builder; return -3; }

    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 48ULL << 20);
    if (fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    int t_opt = (max_frames >= 2) ? (max_frames / 2) : 1;

    auto *inp = net->addInput("latent", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, latent_dim, 1, -1}});
    auto *prof = builder->createOptimizationProfile();
    prof->setDimensions("latent", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{4, {1, latent_dim, 1, 1}});
    prof->setDimensions("latent", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{4, {1, latent_dim, 1, t_opt}});
    prof->setDimensions("latent", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{4, {1, latent_dim, 1, max_frames}});
    cfg->addOptimizationProfile(prof);

    std::vector<float> bias((size_t)in_channels, 0.0f);
    nvinfer1::Weights kw{nvinfer1::DataType::kFLOAT, w_dct.data(), (int64_t)w_dct.size()};
    nvinfer1::Weights bw{nvinfer1::DataType::kFLOAT, bias.data(), (int64_t)bias.size()};

    auto *deconv = net->addDeconvolutionNd(*inp, in_channels, nvinfer1::Dims{2, {1, hop_size}}, kw, bw);
    deconv->setStrideNd(nvinfer1::Dims{2, {1, hop_size}});
    deconv->getOutput(0)->setName("signal");
    net->markOutput(*deconv->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -4;
    }
    out_blob.resize(mem->size());
    memcpy(out_blob.data(), mem->data(), mem->size());
    delete mem;
    return 0;
}

extern "C" int awzeal_codec_build_selftest_plan(
    const char *out_path,
    int         modality,
    int         in_channels,
    int         sample_rate,
    int         hop_size,
    int         latent_dim,
    int         max_frames,
    int         n_codebooks,
    int         codebook_size,
    int         fp16
) {
    if (!out_path || in_channels <= 0 || hop_size <= 0 || latent_dim <= 0 ||
        max_frames <= 0 || n_codebooks <= 0 || codebook_size <= 1 || codebook_size > 65535) {
        return -1;
    }

    /* Orthonormal DCT-II analysis/synthesis basis: [D, C, 1, hop_size] */
    std::vector<float> w_dct((size_t)latent_dim * (size_t)in_channels * (size_t)hop_size, 0.0f);
    for (int d = 0; d < latent_dim; d++) {
        int freq = d % hop_size;
        double scale = (freq == 0)
            ? sqrt(1.0 / (double)(in_channels * hop_size))
            : sqrt(2.0 / (double)(in_channels * hop_size));
        for (int c = 0; c < in_channels; c++) {
            for (int s = 0; s < hop_size; s++) {
                double angle = M_PI * ((double)s + 0.5) * (double)freq / (double)hop_size;
                w_dct[((size_t)d * (size_t)in_channels + (size_t)c) * (size_t)hop_size + (size_t)s] =
                    (float)(scale * cos(angle));
            }
        }
    }

    std::vector<uint8_t> enc_blob;
    std::vector<uint8_t> dec_blob;
    if (codec_build_trt_enc(in_channels, hop_size, latent_dim, max_frames, fp16, w_dct, enc_blob) != 0) {
        return -2;
    }
    if (codec_build_trt_dec(in_channels, hop_size, latent_dim, max_frames, fp16, w_dct, dec_blob) != 0) {
        return -3;
    }

    /* Structured multi-stage RVQ codebooks [K, V, D] with decaying residual energy */
    uint64_t rng_state = 2026120401ULL;
    size_t cb_elems = (size_t)n_codebooks * (size_t)codebook_size * (size_t)latent_dim;
    std::vector<float> codebooks(cb_elems, 0.0f);
    for (int k = 0; k < n_codebooks; k++) {
        float stage_std = (0.75f * powf(0.55f, (float)k)) / sqrtf((float)latent_dim);
        for (int v = 1; v < codebook_size; v++) {
            float *vec = codebooks.data() + ((size_t)k * (size_t)codebook_size + (size_t)v) * (size_t)latent_dim;
            codec_fill_normal(vec, (size_t)latent_dim, stage_std, &rng_state);
        }
        /* Entry 0 in every codebook is exact zero vector for clean silence encoding */
    }

    /* Pack AWCD v1 128-byte aligned bundle */
    size_t enc_off = codec_align128(sizeof(AwcdHeaderV1));
    size_t dec_off = codec_align128(enc_off + enc_blob.size());
    size_t cb_off  = codec_align128(dec_off + dec_blob.size());
    size_t cb_sz   = cb_elems * sizeof(float);
    size_t total_sz = cb_off + cb_sz;

    AwcdHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = AWCD_MAGIC;
    hdr.version       = AWCD_VERSION;
    hdr.enc_offset    = enc_off;
    hdr.enc_size      = enc_blob.size();
    hdr.dec_offset    = dec_off;
    hdr.dec_size      = dec_blob.size();
    hdr.cb_offset     = cb_off;
    hdr.cb_size       = cb_sz;
    hdr.modality      = (uint32_t)(modality >= 0 ? modality : 0);
    hdr.in_channels   = (uint32_t)in_channels;
    hdr.sample_rate   = (uint32_t)(sample_rate > 0 ? sample_rate : 24000);
    hdr.frame_samples = (uint32_t)(max_frames * hop_size);
    hdr.hop_size      = (uint32_t)hop_size;
    hdr.latent_dim    = (uint32_t)latent_dim;
    hdr.max_frames    = (uint32_t)max_frames;
    hdr.n_codebooks   = (uint32_t)n_codebooks;
    hdr.codebook_size = (uint32_t)codebook_size;
    hdr.bits_per_code = codec_bits_for_vocab((uint32_t)codebook_size);
    hdr.flags         = fp16 ? 1u : 0u;
    hdr.input_scale   = 1.0f;

    std::string tmp_path = std::string(out_path) + ".tmp";
    FILE *fp = fopen(tmp_path.c_str(), "wb");
    if (!fp) return -4;

    std::vector<uint8_t> zeros(128, 0);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) {
        fclose(fp); unlink(tmp_path.c_str()); return -5;
    }
    size_t pos = sizeof(hdr);

    if (enc_off > pos) {
        size_t pad = enc_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) { fclose(fp); unlink(tmp_path.c_str()); return -6; }
        pos = enc_off;
    }
    if (fwrite(enc_blob.data(), 1, enc_blob.size(), fp) != enc_blob.size()) {
        fclose(fp); unlink(tmp_path.c_str()); return -7;
    }
    pos += enc_blob.size();

    if (dec_off > pos) {
        size_t pad = dec_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) { fclose(fp); unlink(tmp_path.c_str()); return -8; }
        pos = dec_off;
    }
    if (fwrite(dec_blob.data(), 1, dec_blob.size(), fp) != dec_blob.size()) {
        fclose(fp); unlink(tmp_path.c_str()); return -9;
    }
    pos += dec_blob.size();

    if (cb_off > pos) {
        size_t pad = cb_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) { fclose(fp); unlink(tmp_path.c_str()); return -10; }
        pos = cb_off;
    }
    if (fwrite(codebooks.data(), 1, cb_sz, fp) != cb_sz || pos + cb_sz != total_sz) {
        fclose(fp); unlink(tmp_path.c_str()); return -11;
    }

    fclose(fp);
    if (rename(tmp_path.c_str(), out_path) != 0) {
        unlink(tmp_path.c_str());
        return -12;
    }
    return 0;
}
