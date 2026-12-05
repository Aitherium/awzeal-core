/* awzeal_kokoro.cu -- Plane 1 Native TensorRT 10.13 Kokoro-82M TTS Runtime
 * with Zero-Copy GPU 24 kHz -> 16 kHz Polyphase Downsampler for GPU-to-GPU Ear QA
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Supports BOTH:
 *   - Monolithic TRT 10.13 `.plan` (inputs: tokens/input_ids, style, speed -> audio)
 *   - Unified AWK2 dual-engine `.plan` bundle ("AWK2" + u64 enc_len + u64 dec_len
 *     + enc_plan + dec_plan) with native GPU duration-expansion kernel between
 *     encoder and decoder (eliminates TRT data-dependent Range/Loop Myelin limits
 *     while keeping a single `.plan` file and single C ABI).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 Runtime (-lnvinfer -lcudart).
 *   - Zero PyTorch, zero ONNXRuntime, zero extra CUDA context, zero DB/secret/ops code.
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     src/cuda/awzeal_kokoro.cu -lnvinfer -o build/libawzeal_kokoro.so
 */

#include <NvInferRuntime.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

#include <string>
#include <vector>

namespace {

constexpr int KOKORO_MAX_TOKENS   = 512;
constexpr int KOKORO_STYLE_DIM    = 256;
constexpr int KOKORO_D_ENC_DIM    = 640;
constexpr int KOKORO_T_ENC_DIM    = 512;
constexpr int KOKORO_MIN_FRAMES   = 4;
constexpr int KOKORO_MAX_FRAMES   = 2048;
constexpr int KOKORO_MAX_EXTRA_IO = 8;
constexpr int FIR_HALF_EVEN       = 12; /* 25 taps: [-12 .. +12] */
constexpr int FIR_TAPS_EVEN       = 25;
constexpr int FIR_TAPS_ODD        = 24; /* 24 taps: [-11.5 .. +11.5] */
constexpr double KOKORO_PI        = 3.14159265358979323846;

/* ============================================================================
 * 1. TensorRT Logger & Dynamic Output Allocator
 * ============================================================================ */

class KokoroTrtLogger : public nvinfer1::ILogger {
public:
    bool verbose = false;
    void log(Severity severity, const char *msg) noexcept override {
        if (severity == Severity::kINTERNAL_ERROR || severity == Severity::kERROR) {
            fprintf(stderr, "[awzeal_kokoro][TRT-ERR] %s\n", msg ? msg : "");
        } else if (verbose && severity == Severity::kWARNING) {
            fprintf(stderr, "[awzeal_kokoro][TRT-WARN] %s\n", msg ? msg : "");
        }
    }
};

class KokoroOutputAllocator : public nvinfer1::IOutputAllocator {
public:
    void          *ptr        = nullptr;
    size_t         cap_bytes  = 0;
    uint64_t       last_bytes = 0;
    nvinfer1::Dims last_dims{};
    int64_t        last_elems = 0;

    KokoroOutputAllocator() {
        last_dims.nbDims = 0;
    }

    ~KokoroOutputAllocator() override {
        free_mem();
    }

    void free_mem() noexcept {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        cap_bytes  = 0;
        last_bytes = 0;
        last_elems = 0;
        last_dims.nbDims = 0;
    }

    void *reallocateOutputAsync(
        char const   * /*tensorName*/,
        void         * /*currentMemory*/,
        uint64_t      size,
        uint64_t      alignment,
        cudaStream_t  stream
    ) noexcept override {
        if (size == 0) size = 64;
        uint64_t align = (alignment > 256) ? alignment : 256;
        uint64_t need  = ((size + align - 1) / align) * align;

        if (ptr && cap_bytes >= need) {
            last_bytes = size;
            return ptr;
        }

        uint64_t alloc_sz = need + (need >> 2);
        alloc_sz = ((alloc_sz + 4095ull) / 4096ull) * 4096ull;

        if (ptr) {
            if (stream) cudaStreamSynchronize(stream);
            cudaFree(ptr);
            ptr       = nullptr;
            cap_bytes = 0;
        }

        void *new_ptr = nullptr;
        if (cudaMalloc(&new_ptr, (size_t)alloc_sz) != cudaSuccess) {
            if (cudaMalloc(&new_ptr, (size_t)need) != cudaSuccess) {
                return nullptr;
            }
            alloc_sz = need;
        }

        ptr        = new_ptr;
        cap_bytes  = (size_t)alloc_sz;
        last_bytes = size;
        return ptr;
    }

    void *reallocateOutput(
        char const *tensorName,
        void       *currentMemory,
        uint64_t    size,
        uint64_t    alignment
    ) noexcept override {
        return reallocateOutputAsync(tensorName, currentMemory, size, alignment, nullptr);
    }

    void notifyShape(char const * /*tensorName*/, nvinfer1::Dims const &dims) noexcept override {
        last_dims = dims;
        int64_t n = 1;
        if (dims.nbDims <= 0) {
            n = 0;
        } else {
            for (int i = 0; i < dims.nbDims; i++) {
                if (dims.d[i] < 0) {
                    n = 0;
                    break;
                }
                n *= dims.d[i];
            }
        }
        last_elems = n;
    }
};

/* ============================================================================
 * 2. GPU Kernels: Duration Alignment Gather, Anti-Aliased 24->16 kHz Sinc FIR,
 *    and Optional FP16 -> FP32 Audio Cast
 * ============================================================================ */

static void build_3to2_fir_tables(float h_even[FIR_TAPS_EVEN], float h_odd[FIR_TAPS_ODD]) {
    const double fc = (2.0 / 3.0) * 0.96;

    double sum_e = 0.0;
    for (int i = 0; i < FIR_TAPS_EVEN; i++) {
        double dt = (double)(i - FIR_HALF_EVEN);
        double sinc_v = (fabs(dt) < 1e-12) ? fc : sin(KOKORO_PI * fc * dt) / (KOKORO_PI * dt);
        double u = (double)i / (double)(FIR_TAPS_EVEN - 1);
        double win = 0.42 - 0.5 * cos(2.0 * KOKORO_PI * u) + 0.08 * cos(4.0 * KOKORO_PI * u);
        double w = sinc_v * win;
        h_even[i] = (float)w;
        sum_e += w;
    }
    for (int i = 0; i < FIR_TAPS_EVEN; i++) h_even[i] = (float)((double)h_even[i] / sum_e);

    double sum_o = 0.0;
    for (int i = 0; i < FIR_TAPS_ODD; i++) {
        double dt = (double)i - 11.5;
        double sinc_v = sin(KOKORO_PI * fc * dt) / (KOKORO_PI * dt);
        double u = ((double)i + 0.5) / (double)FIR_TAPS_ODD;
        double win = 0.42 - 0.5 * cos(2.0 * KOKORO_PI * u) + 0.08 * cos(4.0 * KOKORO_PI * u);
        double w = sinc_v * win;
        h_odd[i] = (float)w;
        sum_o += w;
    }
    for (int i = 0; i < FIR_TAPS_ODD; i++) h_odd[i] = (float)((double)h_odd[i] / sum_o);
}

__global__ void k_expand_durations(
    const float   *__restrict__ d_enc,     /* [640, S] */
    const float   *__restrict__ t_enc,     /* [512, S] */
    const int32_t *__restrict__ frame_tok, /* [T] */
    int                         S,
    int                         T,
    float         *__restrict__ en_out,    /* [640, T] */
    float         *__restrict__ asr_out    /* [512, T] */
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total_en  = KOKORO_D_ENC_DIM * T;
    int total_asr = KOKORO_T_ENC_DIM * T;
    if (tid < total_en) {
        int c = tid / T;
        int t = tid - c * T;
        int s = frame_tok[t];
        en_out[tid] = d_enc[c * S + s];
    }
    if (tid < total_asr) {
        int c = tid / T;
        int t = tid - c * T;
        int s = frame_tok[t];
        asr_out[tid] = t_enc[c * S + s];
    }
}

__global__ void k_resample_24k_to_16k(
    const float *__restrict__ in_24k,
    int                       n_24k,
    float       *__restrict__ out_16k,
    int                       n_16k,
    const float *__restrict__ fir_even,
    const float *__restrict__ fir_odd
) {
    int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= n_16k) return;

    int q = m >> 1;
    float acc = 0.0f;
    if ((m & 1) == 0) {
        int base = 3 * q - FIR_HALF_EVEN;
        #pragma unroll
        for (int i = 0; i < FIR_TAPS_EVEN; i++) {
            int idx = base + i;
            if (idx >= 0 && idx < n_24k) {
                acc += in_24k[idx] * fir_even[i];
            }
        }
    } else {
        int base = 3 * q - 10;
        #pragma unroll
        for (int i = 0; i < FIR_TAPS_ODD; i++) {
            int idx = base + i;
            if (idx >= 0 && idx < n_24k) {
                acc += in_24k[idx] * fir_odd[i];
            }
        }
    }
    out_16k[m] = acc;
}

__global__ void k_cast_fp16_to_fp32(
    const __half *__restrict__ src,
    float        *__restrict__ dst,
    int                        n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __half2float(src[i]);
    }
}

/* ============================================================================
 * 3. Context Structure
 * ============================================================================ */

struct KokoroCtx {
    std::string plan_path;
    size_t      plan_file_size = 0;
    int         loaded         = 0;
    int         is_dual        = 0; /* 0 = monolithic plan, 1 = AWK2 enc+dec bundle */

    KokoroTrtLogger             logger;
    nvinfer1::IRuntime         *runtime      = nullptr;

    /* Primary (monolithic or Part 1 encoder) engine */
    nvinfer1::ICudaEngine      *engine       = nullptr;
    nvinfer1::IExecutionContext *exec_ctx    = nullptr;
    void                       *d_exec_mem   = nullptr;
    size_t                      exec_mem_bytes = 0;

    /* Part 2 decoder engine (only when is_dual == 1) */
    nvinfer1::ICudaEngine      *dec_engine       = nullptr;
    nvinfer1::IExecutionContext *dec_exec_ctx    = nullptr;
    void                       *d_dec_exec_mem   = nullptr;
    size_t                      dec_exec_mem_bytes = 0;

    cudaStream_t                stream       = nullptr;
    size_t                      engine_vram_bytes = 0;

    /* Discovered IO tensor metadata (monolithic / encoder) */
    std::string        tokens_name;
    nvinfer1::DataType tokens_dtype = nvinfer1::DataType::kINT64;
    std::string        style_name;
    nvinfer1::DataType style_dtype  = nvinfer1::DataType::kFLOAT;
    int                style_nb_dims = 2;
    std::string        speed_name;
    nvinfer1::DataType speed_dtype  = nvinfer1::DataType::kFLOAT;
    int                speed_nb_dims = 1;
    std::string        audio_name;
    nvinfer1::DataType audio_dtype  = nvinfer1::DataType::kFLOAT;

    /* Dual-engine boundary tensor names */
    std::string        enc_dur_name;
    nvinfer1::DataType enc_dur_dtype = nvinfer1::DataType::kINT64;
    std::string        enc_d_name;
    std::string        enc_t_name;
    std::string        dec_en_name;
    std::string        dec_asr_name;
    std::string        dec_style_name;

    std::string           extra_out_names[KOKORO_MAX_EXTRA_IO];
    KokoroOutputAllocator extra_out_allocs[KOKORO_MAX_EXTRA_IO];
    int                   n_extra_outs = 0;

    /* Fixed GPU buffers */
    void    *d_tokens     = nullptr;
    float   *d_style      = nullptr;
    void    *d_speed      = nullptr;
    float   *d_fir_even   = nullptr;
    float   *d_fir_odd    = nullptr;
    size_t   io_buf_bytes = 0;

    /* Dual-engine intermediate buffers */
    void    *d_dur        = nullptr; /* max 512 * 8 B */
    float   *d_d_enc      = nullptr; /* 640 * 512 floats */
    float   *d_t_enc      = nullptr; /* 512 * 512 floats */
    int32_t *d_frame_tok  = nullptr; /* max 2048 * 4 B */
    float   *d_en         = nullptr; /* dynamic [640, T] */
    size_t   en_cap_bytes = 0;
    float   *d_asr        = nullptr; /* dynamic [512, T] */
    size_t   asr_cap_bytes = 0;
    size_t   dual_fixed_bytes = 0;

    KokoroOutputAllocator audio_alloc;

    /* Optional FP32 cast buffer if TRT engine outputs FP16 audio */
    float *d_pcm_24k_f32     = nullptr;
    size_t pcm_24k_f32_cap   = 0;

    /* Zero-copy 16 kHz GPU buffer for awzeal_phoneme_infer_ids_dev */
    float *d_pcm_16k         = nullptr;
    size_t pcm_16k_cap_bytes = 0;

    /* Last synthesis outputs */
    const float *last_d_pcm_24k = nullptr;
    int          last_n_24k     = 0;
    int          last_n_16k     = 0;
};

static size_t kokoro_compute_vram_bytes(const KokoroCtx *ctx) {
    if (!ctx || !ctx->loaded) return 0;
    size_t total = ctx->engine_vram_bytes + ctx->exec_mem_bytes + ctx->dec_exec_mem_bytes
                 + ctx->io_buf_bytes + ctx->dual_fixed_bytes
                 + ctx->en_cap_bytes + ctx->asr_cap_bytes
                 + ctx->audio_alloc.cap_bytes + ctx->pcm_24k_f32_cap + ctx->pcm_16k_cap_bytes;
    for (int i = 0; i < ctx->n_extra_outs; i++) {
        total += ctx->extra_out_allocs[i].cap_bytes;
    }
    return total;
}

static int ensure_f32_buf(float **buf, size_t *cap_bytes, int n_elems) {
    size_t need = (size_t)n_elems * sizeof(float);
    if (need == 0) need = 64;
    if (*buf && *cap_bytes >= need) return 0;

    size_t alloc_sz = need + (need >> 2);
    alloc_sz = ((alloc_sz + 4095u) / 4096u) * 4096u;
    if (*buf) {
        cudaFree(*buf);
        *buf = nullptr;
        *cap_bytes = 0;
    }
    void *p = nullptr;
    if (cudaMalloc(&p, alloc_sz) != cudaSuccess) {
        if (cudaMalloc(&p, need) != cudaSuccess) return -1;
        alloc_sz = need;
    }
    *buf = (float *)p;
    *cap_bytes = alloc_sz;
    return 0;
}

static int upload_common_inputs(
    KokoroCtx     *ctx,
    const int64_t *tokens_i64,
    int            n_tokens,
    const float   *style_256_f32,
    float          speed
) {
    if (ctx->tokens_dtype == nvinfer1::DataType::kINT32) {
        int32_t tmp_i32[KOKORO_MAX_TOKENS];
        for (int i = 0; i < n_tokens; i++) tmp_i32[i] = (int32_t)tokens_i64[i];
        if (cudaMemcpyAsync(
                ctx->d_tokens, tmp_i32,
                (size_t)n_tokens * sizeof(int32_t),
                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -10;
        }
    } else {
        if (cudaMemcpyAsync(
                ctx->d_tokens, tokens_i64,
                (size_t)n_tokens * sizeof(int64_t),
                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -10;
        }
    }

    if (cudaMemcpyAsync(
            ctx->d_style, style_256_f32,
            (size_t)KOKORO_STYLE_DIM * sizeof(float),
            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -11;
    }

    if (ctx->speed_dtype == nvinfer1::DataType::kINT32) {
        int32_t sp_i32 = (int32_t)(speed + 0.5f);
        if (sp_i32 < 1) sp_i32 = 1;
        if (cudaMemcpyAsync(
                ctx->d_speed, &sp_i32, sizeof(int32_t),
                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -12;
        }
    } else {
        if (cudaMemcpyAsync(
                ctx->d_speed, &speed, sizeof(float),
                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    return 0;
}

static int kokoro_run_trt_internal(
    KokoroCtx     *ctx,
    const int64_t *tokens_i64,
    int            n_tokens,
    const float   *style_256_f32,
    float          speed,
    const float  **out_d_24k,
    int           *out_n_24k
) {
    if (!ctx || !tokens_i64 || !style_256_f32) return -1;
    if (n_tokens < 2 || n_tokens > KOKORO_MAX_TOKENS) return -2;

    int rc = upload_common_inputs(ctx, tokens_i64, n_tokens, style_256_f32, speed);
    if (rc != 0) return rc;

    nvinfer1::Dims tok_dims{};
    tok_dims.nbDims = 2;
    tok_dims.d[0] = 1;
    tok_dims.d[1] = n_tokens;
    if (!ctx->exec_ctx->setInputShape(ctx->tokens_name.c_str(), tok_dims)) return -13;

    if (!ctx->style_name.empty()) {
        nvinfer1::Dims st_dims{};
        if (ctx->style_nb_dims == 1) {
            st_dims.nbDims = 1;
            st_dims.d[0] = KOKORO_STYLE_DIM;
        } else {
            st_dims.nbDims = 2;
            st_dims.d[0] = 1;
            st_dims.d[1] = KOKORO_STYLE_DIM;
        }
        ctx->exec_ctx->setInputShape(ctx->style_name.c_str(), st_dims);
        if (!ctx->exec_ctx->setTensorAddress(ctx->style_name.c_str(), ctx->d_style)) return -14;
    }

    if (!ctx->speed_name.empty()) {
        nvinfer1::Dims sp_dims{};
        sp_dims.nbDims = (ctx->speed_nb_dims > 0) ? ctx->speed_nb_dims : 1;
        for (int i = 0; i < sp_dims.nbDims; i++) sp_dims.d[i] = 1;
        ctx->exec_ctx->setInputShape(ctx->speed_name.c_str(), sp_dims);
        if (!ctx->exec_ctx->setTensorAddress(ctx->speed_name.c_str(), ctx->d_speed)) return -15;
    }

    if (!ctx->exec_ctx->setTensorAddress(ctx->tokens_name.c_str(), ctx->d_tokens)) return -16;

    if (!ctx->is_dual) {
        /* Monolithic engine path */
        ctx->audio_alloc.last_elems = 0;
        if (!ctx->exec_ctx->setOutputAllocator(ctx->audio_name.c_str(), &ctx->audio_alloc)) return -17;
        for (int i = 0; i < ctx->n_extra_outs; i++) {
            ctx->extra_out_allocs[i].last_elems = 0;
            ctx->exec_ctx->setOutputAllocator(ctx->extra_out_names[i].c_str(), &ctx->extra_out_allocs[i]);
        }
        if (!ctx->exec_ctx->enqueueV3(ctx->stream)) return -18;
    } else {
        /* Dual-engine AWK2 path: Part 1 Encoder -> GPU Duration Expand -> Part 2 Decoder */
        if (!ctx->exec_ctx->setTensorAddress(ctx->enc_dur_name.c_str(), ctx->d_dur))   return -30;
        if (!ctx->exec_ctx->setTensorAddress(ctx->enc_d_name.c_str(),   ctx->d_d_enc)) return -31;
        if (!ctx->exec_ctx->setTensorAddress(ctx->enc_t_name.c_str(),   ctx->d_t_enc)) return -32;
        if (!ctx->exec_ctx->enqueueV3(ctx->stream)) return -33;

        /* Copy predicted durations (<= 4 KB) to host to build frame->token alignment map */
        int64_t h_dur[KOKORO_MAX_TOKENS];
        if (ctx->enc_dur_dtype == nvinfer1::DataType::kINT32) {
            int32_t tmp32[KOKORO_MAX_TOKENS];
            if (cudaMemcpyAsync(tmp32, ctx->d_dur, (size_t)n_tokens * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -34;
            if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -35;
            for (int i = 0; i < n_tokens; i++) h_dur[i] = (int64_t)tmp32[i];
        } else {
            if (cudaMemcpyAsync(h_dur, ctx->d_dur, (size_t)n_tokens * sizeof(int64_t),
                                cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -34;
            if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) return -35;
        }

        int32_t h_frame_tok[KOKORO_MAX_FRAMES];
        int T = 0;
        for (int s = 0; s < n_tokens && T < KOKORO_MAX_FRAMES; s++) {
            int64_t d = h_dur[s];
            if (d < 1) d = 1;
            if (d > 64) d = 64;
            for (int64_t r = 0; r < d && T < KOKORO_MAX_FRAMES; r++) {
                h_frame_tok[T++] = s;
            }
        }
        while (T < KOKORO_MIN_FRAMES) {
            h_frame_tok[T++] = n_tokens - 1;
        }

        if (ensure_f32_buf(&ctx->d_en,  &ctx->en_cap_bytes,  KOKORO_D_ENC_DIM * T) != 0) return -36;
        if (ensure_f32_buf(&ctx->d_asr, &ctx->asr_cap_bytes, KOKORO_T_ENC_DIM * T) != 0) return -37;

        if (cudaMemcpyAsync(
                ctx->d_frame_tok, h_frame_tok,
                (size_t)T * sizeof(int32_t),
                cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -38;
        }

        int total_threads = KOKORO_D_ENC_DIM * T;
        int blocks = (total_threads + 255) / 256;
        k_expand_durations<<<blocks, 256, 0, ctx->stream>>>(
            ctx->d_d_enc, ctx->d_t_enc, ctx->d_frame_tok,
            n_tokens, T, ctx->d_en, ctx->d_asr
        );

        /* Run Part 2 Decoder */
        nvinfer1::Dims en_dims{};
        en_dims.nbDims = 3;
        en_dims.d[0] = 1; en_dims.d[1] = KOKORO_D_ENC_DIM; en_dims.d[2] = T;
        nvinfer1::Dims asr_dims{};
        asr_dims.nbDims = 3;
        asr_dims.d[0] = 1; asr_dims.d[1] = KOKORO_T_ENC_DIM; asr_dims.d[2] = T;
        nvinfer1::Dims st_dims{};
        st_dims.nbDims = 2;
        st_dims.d[0] = 1; st_dims.d[1] = KOKORO_STYLE_DIM;

        if (!ctx->dec_exec_ctx->setInputShape(ctx->dec_en_name.c_str(), en_dims))   return -39;
        if (!ctx->dec_exec_ctx->setInputShape(ctx->dec_asr_name.c_str(), asr_dims)) return -40;
        ctx->dec_exec_ctx->setInputShape(ctx->dec_style_name.c_str(), st_dims);

        if (!ctx->dec_exec_ctx->setTensorAddress(ctx->dec_en_name.c_str(), ctx->d_en))       return -41;
        if (!ctx->dec_exec_ctx->setTensorAddress(ctx->dec_asr_name.c_str(), ctx->d_asr))     return -42;
        if (!ctx->dec_exec_ctx->setTensorAddress(ctx->dec_style_name.c_str(), ctx->d_style)) return -43;

        ctx->audio_alloc.last_elems = 0;
        if (!ctx->dec_exec_ctx->setOutputAllocator(ctx->audio_name.c_str(), &ctx->audio_alloc)) return -44;
        if (!ctx->dec_exec_ctx->enqueueV3(ctx->stream)) return -45;
    }

    int n_24k = (int)ctx->audio_alloc.last_elems;
    if (n_24k <= 0 || !ctx->audio_alloc.ptr) {
        auto *ec = ctx->is_dual ? ctx->dec_exec_ctx : ctx->exec_ctx;
        nvinfer1::Dims od = ec->getTensorShape(ctx->audio_name.c_str());
        int64_t ne = 1;
        for (int i = 0; i < od.nbDims; i++) ne *= (od.d[i] > 0 ? od.d[i] : 0);
        n_24k = (int)ne;
    }
    if (n_24k <= 0 || !ctx->audio_alloc.ptr) {
        return -19;
    }

    const float *d_24k_f32 = nullptr;
    if (ctx->audio_dtype == nvinfer1::DataType::kHALF) {
        if (ensure_f32_buf(&ctx->d_pcm_24k_f32, &ctx->pcm_24k_f32_cap, n_24k) != 0) {
            return -20;
        }
        int blocks = (n_24k + 255) / 256;
        k_cast_fp16_to_fp32<<<blocks, 256, 0, ctx->stream>>>(
            (const __half *)ctx->audio_alloc.ptr, ctx->d_pcm_24k_f32, n_24k
        );
        d_24k_f32 = ctx->d_pcm_24k_f32;
    } else {
        d_24k_f32 = (const float *)ctx->audio_alloc.ptr;
    }

    ctx->last_d_pcm_24k = d_24k_f32;
    ctx->last_n_24k     = n_24k;
    *out_d_24k          = d_24k_f32;
    *out_n_24k          = n_24k;
    return 0;
}

} /* anonymous namespace */

/* ============================================================================
 * 4. Public C ABI
 * ============================================================================ */

extern "C" {

void awzeal_kokoro_unload(void *ctx_ptr);

void *awzeal_kokoro_open(const char *plan_path) {
    if (!plan_path || !plan_path[0]) return nullptr;
    struct stat st{};
    if (stat(plan_path, &st) != 0 || st.st_size <= 0) {
        return nullptr;
    }
    KokoroCtx *ctx = new (std::nothrow) KokoroCtx();
    if (!ctx) return nullptr;
    ctx->plan_path      = plan_path;
    ctx->plan_file_size = (size_t)st.st_size;
    ctx->loaded         = 0;
    const char *v = getenv("AWZEAL_KOKORO_VERBOSE");
    if (v && v[0] == '1') ctx->logger.verbose = true;
    return (void *)ctx;
}

int awzeal_kokoro_load(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    KokoroCtx *ctx = (KokoroCtx *)ctx_ptr;
    if (ctx->loaded) return 0;

    FILE *fp = fopen(ctx->plan_path.c_str(), "rb");
    if (!fp) return -2;
    struct stat st{};
    if (fstat(fileno(fp), &st) != 0 || st.st_size <= 0) {
        fclose(fp);
        return -3;
    }
    size_t fsize = (size_t)st.st_size;
    ctx->plan_file_size = fsize;
    std::vector<uint8_t> plan_bytes(fsize);
    size_t nread = fread(plan_bytes.data(), 1, fsize, fp);
    fclose(fp);
    if (nread != fsize) return -4;

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -5;
    }

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    ctx->runtime = nvinfer1::createInferRuntime(ctx->logger);
    if (!ctx->runtime) {
        awzeal_kokoro_unload(ctx_ptr);
        return -6;
    }

    /* Detect AWK2 dual-engine bundle ("AWK2" + u64 enc_len + u64 dec_len) */
    bool is_awk2 = (fsize > 20 && memcmp(plan_bytes.data(), "AWK2", 4) == 0);
    if (is_awk2) {
        uint64_t enc_len = 0, dec_len = 0;
        memcpy(&enc_len, plan_bytes.data() + 4,  8);
        memcpy(&dec_len, plan_bytes.data() + 12, 8);
        if (20ull + enc_len + dec_len != (uint64_t)fsize) {
            awzeal_kokoro_unload(ctx_ptr);
            return -70;
        }
        ctx->is_dual = 1;
        ctx->engine = ctx->runtime->deserializeCudaEngine(plan_bytes.data() + 20, (size_t)enc_len);
        if (!ctx->engine) {
            awzeal_kokoro_unload(ctx_ptr);
            return -71;
        }
        ctx->dec_engine = ctx->runtime->deserializeCudaEngine(plan_bytes.data() + 20 + enc_len, (size_t)dec_len);
        if (!ctx->dec_engine) {
            awzeal_kokoro_unload(ctx_ptr);
            return -72;
        }
    } else {
        ctx->is_dual = 0;
        ctx->engine = ctx->runtime->deserializeCudaEngine(plan_bytes.data(), plan_bytes.size());
        if (!ctx->engine) {
            awzeal_kokoro_unload(ctx_ptr);
            return -7;
        }
    }
    plan_bytes.clear();
    plan_bytes.shrink_to_fit();

    size_t free_after_deser = 0;
    cudaMemGetInfo(&free_after_deser, &total_mem);
    size_t deser_delta = (free_before > free_after_deser) ? (free_before - free_after_deser) : 0;
    if (deser_delta > 0 && deser_delta <= fsize * 4) {
        ctx->engine_vram_bytes = deser_delta;
    } else {
        ctx->engine_vram_bytes = fsize;
    }

    ctx->exec_ctx = ctx->engine->createExecutionContext(
        nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED
    );
    if (!ctx->exec_ctx) {
        awzeal_kokoro_unload(ctx_ptr);
        return -8;
    }

    int64_t dev_mem_sz = ctx->engine->getDeviceMemorySizeV2();
    if (dev_mem_sz > 0) {
        if (cudaMalloc(&ctx->d_exec_mem, (size_t)dev_mem_sz) != cudaSuccess) {
            awzeal_kokoro_unload(ctx_ptr);
            return -9;
        }
        ctx->exec_mem_bytes = (size_t)dev_mem_sz;
        ctx->exec_ctx->setDeviceMemoryV2(ctx->d_exec_mem, dev_mem_sz);
    }

    if (ctx->is_dual) {
        ctx->dec_exec_ctx = ctx->dec_engine->createExecutionContext(
            nvinfer1::ExecutionContextAllocationStrategy::kUSER_MANAGED
        );
        if (!ctx->dec_exec_ctx) {
            awzeal_kokoro_unload(ctx_ptr);
            return -73;
        }
        int64_t dec_mem_sz = ctx->dec_engine->getDeviceMemorySizeV2();
        if (dec_mem_sz > 0) {
            if (cudaMalloc(&ctx->d_dec_exec_mem, (size_t)dec_mem_sz) != cudaSuccess) {
                awzeal_kokoro_unload(ctx_ptr);
                return -74;
            }
            ctx->dec_exec_mem_bytes = (size_t)dec_mem_sz;
            ctx->dec_exec_ctx->setDeviceMemoryV2(ctx->d_dec_exec_mem, dec_mem_sz);
        }
    }

    /* Inspect IO tensors */
    ctx->tokens_name.clear();
    ctx->style_name.clear();
    ctx->speed_name.clear();
    ctx->audio_name.clear();
    ctx->enc_dur_name.clear();
    ctx->enc_d_name.clear();
    ctx->enc_t_name.clear();
    ctx->dec_en_name.clear();
    ctx->dec_asr_name.clear();
    ctx->dec_style_name.clear();
    ctx->n_extra_outs = 0;

    int32_t nb_io = ctx->engine->getNbIOTensors();
    for (int32_t i = 0; i < nb_io; i++) {
        const char *name = ctx->engine->getIOTensorName(i);
        if (!name) continue;
        auto mode  = ctx->engine->getTensorIOMode(name);
        auto dtype = ctx->engine->getTensorDataType(name);
        auto dims  = ctx->engine->getTensorShape(name);

        if (mode == nvinfer1::TensorIOMode::kINPUT) {
            if (strcmp(name, "tokens") == 0 || strcmp(name, "input_ids") == 0) {
                ctx->tokens_name  = name;
                ctx->tokens_dtype = dtype;
            } else if (strcmp(name, "style") == 0) {
                ctx->style_name    = name;
                ctx->style_dtype   = dtype;
                ctx->style_nb_dims = dims.nbDims;
            } else if (strcmp(name, "speed") == 0) {
                ctx->speed_name    = name;
                ctx->speed_dtype   = dtype;
                ctx->speed_nb_dims = dims.nbDims;
            }
        } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
            if (!ctx->is_dual) {
                if (strcmp(name, "audio") == 0 || strcmp(name, "waveform") == 0 || ctx->audio_name.empty()) {
                    if (!ctx->audio_name.empty() && ctx->n_extra_outs < KOKORO_MAX_EXTRA_IO) {
                        ctx->extra_out_names[ctx->n_extra_outs++] = ctx->audio_name;
                    }
                    ctx->audio_name  = name;
                    ctx->audio_dtype = dtype;
                } else if (ctx->n_extra_outs < KOKORO_MAX_EXTRA_IO) {
                    ctx->extra_out_names[ctx->n_extra_outs++] = name;
                }
            } else {
                if (dtype == nvinfer1::DataType::kINT64 || dtype == nvinfer1::DataType::kINT32) {
                    ctx->enc_dur_name  = name;
                    ctx->enc_dur_dtype = dtype;
                } else if (dims.nbDims == 3 && dims.d[1] == KOKORO_D_ENC_DIM) {
                    ctx->enc_d_name = name;
                } else if (dims.nbDims == 3 && dims.d[1] == KOKORO_T_ENC_DIM) {
                    ctx->enc_t_name = name;
                }
            }
        }
    }

    if (ctx->is_dual) {
        int32_t dec_io = ctx->dec_engine->getNbIOTensors();
        for (int32_t i = 0; i < dec_io; i++) {
            const char *name = ctx->dec_engine->getIOTensorName(i);
            if (!name) continue;
            auto mode  = ctx->dec_engine->getTensorIOMode(name);
            auto dtype = ctx->dec_engine->getTensorDataType(name);
            auto dims  = ctx->dec_engine->getTensorShape(name);
            if (mode == nvinfer1::TensorIOMode::kINPUT) {
                if (strcmp(name, "style") == 0) {
                    ctx->dec_style_name = name;
                } else if (dims.nbDims == 3 && dims.d[1] == KOKORO_D_ENC_DIM) {
                    ctx->dec_en_name = name;
                } else if (dims.nbDims == 3 && dims.d[1] == KOKORO_T_ENC_DIM) {
                    ctx->dec_asr_name = name;
                }
            } else if (mode == nvinfer1::TensorIOMode::kOUTPUT) {
                ctx->audio_name  = name;
                ctx->audio_dtype = dtype;
            }
        }
        if (ctx->tokens_name.empty() || ctx->enc_dur_name.empty() ||
            ctx->enc_d_name.empty() || ctx->enc_t_name.empty() ||
            ctx->dec_en_name.empty() || ctx->dec_asr_name.empty() ||
            ctx->audio_name.empty()) {
            awzeal_kokoro_unload(ctx_ptr);
            return -75;
        }
    } else if (ctx->tokens_name.empty() || ctx->audio_name.empty()) {
        awzeal_kokoro_unload(ctx_ptr);
        return -10;
    }

    /* Allocate small fixed input + FIR tap buffers */
    size_t tok_bytes   = (size_t)KOKORO_MAX_TOKENS * sizeof(int64_t);
    size_t style_bytes = (size_t)KOKORO_STYLE_DIM * sizeof(float);
    size_t speed_bytes = 16;
    size_t fir_e_bytes = (size_t)FIR_TAPS_EVEN * sizeof(float);
    size_t fir_o_bytes = (size_t)FIR_TAPS_ODD * sizeof(float);

    if (cudaMalloc(&ctx->d_tokens, tok_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_style, style_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_speed, speed_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_fir_even, fir_e_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_fir_odd, fir_o_bytes) != cudaSuccess) {
        awzeal_kokoro_unload(ctx_ptr);
        return -11;
    }

    if (ctx->is_dual) {
        size_t dur_b = (size_t)KOKORO_MAX_TOKENS * sizeof(int64_t);
        size_t de_b  = (size_t)KOKORO_D_ENC_DIM * (size_t)KOKORO_MAX_TOKENS * sizeof(float);
        size_t te_b  = (size_t)KOKORO_T_ENC_DIM * (size_t)KOKORO_MAX_TOKENS * sizeof(float);
        size_t ft_b  = (size_t)KOKORO_MAX_FRAMES * sizeof(int32_t);
        if (cudaMalloc(&ctx->d_dur, dur_b) != cudaSuccess ||
            cudaMalloc(&ctx->d_d_enc, de_b) != cudaSuccess ||
            cudaMalloc(&ctx->d_t_enc, te_b) != cudaSuccess ||
            cudaMalloc(&ctx->d_frame_tok, ft_b) != cudaSuccess) {
            awzeal_kokoro_unload(ctx_ptr);
            return -76;
        }
        ctx->dual_fixed_bytes = dur_b + de_b + te_b + ft_b;
    }

    float h_fir_even[FIR_TAPS_EVEN];
    float h_fir_odd[FIR_TAPS_ODD];
    build_3to2_fir_tables(h_fir_even, h_fir_odd);
    cudaMemcpyAsync(ctx->d_fir_even, h_fir_even, fir_e_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_fir_odd,  h_fir_odd,  fir_o_bytes, cudaMemcpyHostToDevice, ctx->stream);
    cudaStreamSynchronize(ctx->stream);

    ctx->io_buf_bytes = tok_bytes + style_bytes + speed_bytes + fir_e_bytes + fir_o_bytes;
    ctx->loaded       = 1;
    return 0;
}

void awzeal_kokoro_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    KokoroCtx *ctx = (KokoroCtx *)ctx_ptr;

    if (ctx->stream) {
        cudaStreamSynchronize(ctx->stream);
    }

    ctx->audio_alloc.free_mem();
    for (int i = 0; i < KOKORO_MAX_EXTRA_IO; i++) {
        ctx->extra_out_allocs[i].free_mem();
    }
    ctx->n_extra_outs = 0;

    if (ctx->d_asr)         { cudaFree(ctx->d_asr);         ctx->d_asr         = nullptr; }
    if (ctx->d_en)          { cudaFree(ctx->d_en);          ctx->d_en          = nullptr; }
    if (ctx->d_frame_tok)   { cudaFree(ctx->d_frame_tok);   ctx->d_frame_tok   = nullptr; }
    if (ctx->d_t_enc)       { cudaFree(ctx->d_t_enc);       ctx->d_t_enc       = nullptr; }
    if (ctx->d_d_enc)       { cudaFree(ctx->d_d_enc);       ctx->d_d_enc       = nullptr; }
    if (ctx->d_dur)         { cudaFree(ctx->d_dur);         ctx->d_dur         = nullptr; }

    if (ctx->d_pcm_16k)     { cudaFree(ctx->d_pcm_16k);     ctx->d_pcm_16k     = nullptr; }
    if (ctx->d_pcm_24k_f32) { cudaFree(ctx->d_pcm_24k_f32); ctx->d_pcm_24k_f32 = nullptr; }
    if (ctx->d_fir_odd)     { cudaFree(ctx->d_fir_odd);     ctx->d_fir_odd     = nullptr; }
    if (ctx->d_fir_even)    { cudaFree(ctx->d_fir_even);    ctx->d_fir_even    = nullptr; }
    if (ctx->d_speed)       { cudaFree(ctx->d_speed);       ctx->d_speed       = nullptr; }
    if (ctx->d_style)       { cudaFree(ctx->d_style);       ctx->d_style       = nullptr; }
    if (ctx->d_tokens)      { cudaFree(ctx->d_tokens);      ctx->d_tokens      = nullptr; }

    if (ctx->dec_exec_ctx)   { delete ctx->dec_exec_ctx;  ctx->dec_exec_ctx   = nullptr; }
    if (ctx->d_dec_exec_mem) { cudaFree(ctx->d_dec_exec_mem); ctx->d_dec_exec_mem = nullptr; }
    if (ctx->dec_engine)     { delete ctx->dec_engine;    ctx->dec_engine     = nullptr; }

    if (ctx->exec_ctx)   { delete ctx->exec_ctx;  ctx->exec_ctx   = nullptr; }
    if (ctx->d_exec_mem) { cudaFree(ctx->d_exec_mem); ctx->d_exec_mem = nullptr; }
    if (ctx->engine)     { delete ctx->engine;    ctx->engine     = nullptr; }
    if (ctx->runtime)    { delete ctx->runtime;   ctx->runtime    = nullptr; }

    if (ctx->stream) {
        cudaStreamDestroy(ctx->stream);
        ctx->stream = nullptr;
    }

    ctx->exec_mem_bytes     = 0;
    ctx->dec_exec_mem_bytes = 0;
    ctx->engine_vram_bytes  = 0;
    ctx->io_buf_bytes       = 0;
    ctx->dual_fixed_bytes   = 0;
    ctx->en_cap_bytes       = 0;
    ctx->asr_cap_bytes      = 0;
    ctx->pcm_24k_f32_cap    = 0;
    ctx->pcm_16k_cap_bytes  = 0;
    ctx->last_d_pcm_24k     = nullptr;
    ctx->last_n_24k         = 0;
    ctx->last_n_16k         = 0;
    ctx->loaded             = 0;
    ctx->is_dual            = 0;
}

int awzeal_kokoro_synth_dev(
    void          *ctx_ptr,
    const int64_t *tokens_i64,
    int            n_tokens,
    const float   *style_256_f32,
    float          speed,
    void         **out_d_pcm_24k_ptr,
    int           *out_n_24k,
    void         **out_d_pcm_16k_ptr,
    int           *out_n_16k
) {
    if (!ctx_ptr || !tokens_i64 || !style_256_f32) return -1;
    KokoroCtx *ctx = (KokoroCtx *)ctx_ptr;
    if (!ctx->loaded) {
        int rc = awzeal_kokoro_load(ctx_ptr);
        if (rc != 0) return rc - 100;
    }

    const float *d_24k = nullptr;
    int          n_24k = 0;
    int rc = kokoro_run_trt_internal(ctx, tokens_i64, n_tokens, style_256_f32, speed, &d_24k, &n_24k);
    if (rc != 0) return rc;

    int n_16k = (int)(((int64_t)n_24k * 2 + 2) / 3);
    if (n_16k <= 0) return -21;

    if (out_d_pcm_16k_ptr || out_n_16k) {
        if (ensure_f32_buf(&ctx->d_pcm_16k, &ctx->pcm_16k_cap_bytes, n_16k) != 0) {
            return -22;
        }
        int blocks = (n_16k + 255) / 256;
        k_resample_24k_to_16k<<<blocks, 256, 0, ctx->stream>>>(
            d_24k, n_24k, ctx->d_pcm_16k, n_16k, ctx->d_fir_even, ctx->d_fir_odd
        );
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return -23;
    }

    ctx->last_n_16k = n_16k;
    if (out_d_pcm_24k_ptr) *out_d_pcm_24k_ptr = (void *)d_24k;
    if (out_n_24k)         *out_n_24k         = n_24k;
    if (out_d_pcm_16k_ptr) *out_d_pcm_16k_ptr = (void *)ctx->d_pcm_16k;
    if (out_n_16k)         *out_n_16k         = n_16k;
    return 0;
}

int awzeal_kokoro_synth(
    void          *ctx_ptr,
    const int64_t *tokens_i64,
    int            n_tokens,
    const float   *style_256_f32,
    float          speed,
    float         *out_pcm_24k_f32,
    int            max_samples
) {
    if (!ctx_ptr || !tokens_i64 || !style_256_f32) return -1;
    KokoroCtx *ctx = (KokoroCtx *)ctx_ptr;
    if (!ctx->loaded) {
        int rc = awzeal_kokoro_load(ctx_ptr);
        if (rc != 0) return rc - 100;
    }

    const float *d_24k = nullptr;
    int          n_24k = 0;
    int rc = kokoro_run_trt_internal(ctx, tokens_i64, n_tokens, style_256_f32, speed, &d_24k, &n_24k);
    if (rc != 0) return rc;

    int n_copy = n_24k;
    if (out_pcm_24k_f32 && max_samples > 0) {
        if (n_copy > max_samples) n_copy = max_samples;
        if (cudaMemcpyAsync(
                out_pcm_24k_f32, d_24k,
                (size_t)n_copy * sizeof(float),
                cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -24;
        }
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return -25;
    }
    return n_copy;
}

int awzeal_kokoro_copy_24k(void *ctx_ptr, float *out_pcm_24k_f32, int max_samples) {
    if (!ctx_ptr || !out_pcm_24k_f32 || max_samples <= 0) return -1;
    KokoroCtx *ctx = (KokoroCtx *)ctx_ptr;
    if (!ctx->loaded || !ctx->last_d_pcm_24k || ctx->last_n_24k <= 0) return -2;
    int n_copy = (ctx->last_n_24k < max_samples) ? ctx->last_n_24k : max_samples;
    if (cudaMemcpyAsync(
            out_pcm_24k_f32, ctx->last_d_pcm_24k,
            (size_t)n_copy * sizeof(float),
            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -3;
    }
    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        return -4;
    }
    return n_copy;
}

size_t awzeal_kokoro_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return kokoro_compute_vram_bytes((const KokoroCtx *)ctx_ptr);
}

int awzeal_kokoro_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((const KokoroCtx *)ctx_ptr)->loaded ? 1 : 0;
}

void awzeal_kokoro_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    KokoroCtx *ctx = (KokoroCtx *)ctx_ptr;
    awzeal_kokoro_unload(ctx_ptr);
    delete ctx;
}

} /* extern "C" */
