/* awzeal_guard.cu -- Plane 1 Native TensorRT 10.13 + CUDA Inline Safety /
 * Prompt-Injection & Content Guard Kernel
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWGD" v1):
 *   128-byte header (magic="AWGD", version=1, optional encoder + required
 *                    classifier engine offset/size pairs, batch/seq/vocab/feat
 *                    geometry, 6-category warn & block thresholds, temperature)
 *   + Engine 0: encoder    (optional text/token feature encoder)
 *   + Engine 1: classifier (multi-label 6-category safety head)
 *
 * Categories (fixed 6-label order):
 *   0: prompt_injection
 *   1: jailbreak
 *   2: nsfw
 *   3: pii_leak
 *   4: malware
 *   5: violence
 *
 * Verdicts:
 *   0: allow
 *   1: warn
 *   2: block
 *
 * Pipeline in VRAM (ZERO host round-trips between hashing, TRT, sigmoid & verdict):
 *   1. H2D copy token_ids [B, seq_len] -> d_token_ids
 *   2. CUDA k_guard_hash_pool -> normalized feature vector d_feat [B, feature_dim]
 *      (or direct INT32 token_ids when classifier expects INT32 input)
 *   3. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   4. (Optional) TRT encoder -> d_enc_out
 *      Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   5. TRT classifier -> d_logits [B, 6]
 *   6. CUDA k_guard_sigmoid_verdict -> multi-label sigmoid(logit / T) +
 *      per-category policy threshold evaluation -> allow|warn|block +
 *      per-category probabilities + top category + trigger bitmask
 *   7. D2H copy compact verdict & probability outputs
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_guard.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_guard.so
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

#define AWGD_MAGIC           0x44475741u /* "AWGD" little-endian */
#define AWGD_VERSION         1u
#define AWGD_NUM_CATEGORIES  6u
#define AWZEAL_GUARD_ERR_PREEMPTED (-100)

#define AWGD_VERDICT_ALLOW   0
#define AWGD_VERDICT_WARN    1
#define AWGD_VERDICT_BLOCK   2

#define AWGD_SURFACE_GENERIC 0u
#define AWGD_SURFACE_EUSYRA  1u
#define AWGD_SURFACE_DISCORD 2u
#define AWGD_SURFACE_SANA    3u
#define AWGD_SURFACE_LLM     4u

#define AWGD_FLAG_FP16          (1u << 0)
#define AWGD_FLAG_TOKEN_ID_IN   (1u << 1)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWGD v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealGuardTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_guard TRT ERR] %s\n", msg);
        }
    }
};

static AwzealGuardTrtLogger g_guard_trt_logger;

struct AwgdHeaderV1 {
    uint32_t magic;                /* 0x44475741 ("AWGD") */
    uint32_t version;              /* 1 */
    uint64_t encoder_offset;       /* Engine 0: optional encoder */
    uint64_t encoder_size;
    uint64_t classifier_offset;    /* Engine 1: required 6-category classifier */
    uint64_t classifier_size;
    uint32_t max_batch;            /* B_max (e.g. 8) */
    uint32_t max_seq_len;          /* L_max (e.g. 256) */
    uint32_t vocab_size;           /* V (e.g. 4096) */
    uint32_t feature_dim;          /* F (e.g. 128) */
    uint32_t num_categories;       /* 6 */
    uint32_t flags;                /* bit 0: fp16, bit 1: token_id_input */
    float    warn_thresholds[6];   /* per-category warn thresholds */
    float    block_thresholds[6];  /* per-category block thresholds */
    float    temperature;          /* logit calibration temperature (default 1.0f) */
    uint32_t surface_flags;        /* AWGD_SURFACE_* */
    uint8_t  reserved[8];
};

static_assert(sizeof(AwgdHeaderV1) == 128, "AwgdHeaderV1 must be 128 bytes");

struct GuardCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwgdHeaderV1 hdr;

    int                          loaded;
    int                          has_encoder;
    int                          enc_is_fp16;
    int                          cls_is_fp16;
    int                          cls_takes_int32;
    const char                  *enc_in_name;
    const char                  *enc_out_name;
    const char                  *cls_in_name;
    const char                  *cls_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *enc_engine;
    nvinfer1::IExecutionContext *enc_ctx;
    nvinfer1::ICudaEngine       *cls_engine;
    nvinfer1::IExecutionContext *cls_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU scratch buffers (allocated once on load, freed on unload -> 0 MiB) */
    int32_t  *d_token_ids;      /* [max_batch, max_seq_len] */
    float    *d_feat;           /* [max_batch, feature_dim] */
    __half   *d_feat_f16;       /* [max_batch, feature_dim] (if fp16) */
    float    *d_enc_out;        /* [max_batch, feature_dim] (if has_encoder) */
    __half   *d_enc_out_f16;    /* [max_batch, feature_dim] (if has_encoder && fp16) */
    float    *d_logits;         /* [max_batch, 6] */
    __half   *d_logits_f16;     /* [max_batch, 6] (if fp16) */
    float    *d_probs;          /* [max_batch, 6] */
    int32_t  *d_verdicts;       /* [max_batch] */
    int32_t  *d_top_cat;        /* [max_batch] */
    float    *d_max_prob;       /* [max_batch] */
    uint32_t *d_trigger_mask;   /* [max_batch] */
    float    *d_warn_thresh;    /* [6] */
    float    *d_block_thresh;   /* [6] */
};

/* ============================================================================
 * 1. CUDA Kernels (Token Feature Hashing, FP32->FP16 Cast, Sigmoid + Verdict)
 * ============================================================================ */

__device__ __forceinline__ uint32_t guard_mix32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

/* Deterministic in-VRAM token-ID feature pooling kernel.
 * Grid: (batch_size,), Block: (256,)
 *
 * Mapping:
 *   - Token ID 0 is PAD (skipped).
 *   - Token IDs in [1 .. feature_dim] map directly to slot (tok - 1) with +1.0
 *     (collision-free reserved signal slots for fast safety triggers).
 *   - Token IDs > feature_dim use signed feature hashing into [48 .. feature_dim-1]
 *     (or [0 .. feature_dim-1] if feature_dim <= 48) so general vocabulary tokens
 *     never collide with the 6x8=48 reserved policy trigger slots.
 *   - Output is stabilized by 1 / sqrt(max(1, non_pad_count)) for general slots
 *     while reserved signal slots accumulate capped magnitude [0..2.0].
 */
__global__ void k_guard_hash_pool(
    const int32_t *__restrict__ d_token_ids, /* [B, seq_len] */
    float         *__restrict__ d_feat,      /* [B, feature_dim] */
    __half        *__restrict__ d_feat_f16,  /* optional [B, feature_dim] */
    int            seq_len,
    int            feature_dim
) {
    int b = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    const int32_t *toks = d_token_ids + (size_t)b * (size_t)seq_len;
    float *out = d_feat + (size_t)b * (size_t)feature_dim;
    __half *out16 = d_feat_f16 ? (d_feat_f16 + (size_t)b * (size_t)feature_dim) : nullptr;

    /* Zero output row */
    for (int f = tid; f < feature_dim; f += bdim) {
        out[f] = 0.0f;
    }
    __shared__ int s_nonpad;
    if (tid == 0) s_nonpad = 0;
    __syncthreads();

    int gen_base = (feature_dim > 48) ? 48 : 0;
    int gen_span = feature_dim - gen_base;
    if (gen_span <= 0) gen_span = feature_dim;

    int local_nonpad = 0;
    for (int i = tid; i < seq_len; i += bdim) {
        int32_t t = toks[i];
        if (t <= 0) continue;
        local_nonpad += 1;

        if (t <= feature_dim) {
            /* Direct collision-free slot */
            atomicAdd(&out[t - 1], 1.0f);
        } else {
            uint32_t h = guard_mix32((uint32_t)t);
            int slot = gen_base + (int)(h % (uint32_t)gen_span);
            float sign = ((h >> 31) & 1u) ? -1.0f : 1.0f;
            atomicAdd(&out[slot], sign);

            /* Bigram hash with previous token when both are general vocabulary */
            if (i > 0 && toks[i - 1] > feature_dim) {
                uint32_t bh = guard_mix32(((uint32_t)toks[i - 1] * 2654435761u) ^ (uint32_t)t);
                int bslot = gen_base + (int)(bh % (uint32_t)gen_span);
                float bsign = ((bh >> 31) & 1u) ? -0.5f : 0.5f;
                atomicAdd(&out[bslot], bsign);
            }
        }
    }

    if (local_nonpad > 0) {
        atomicAdd(&s_nonpad, local_nonpad);
    }
    __syncthreads();

    float inv_norm = rsqrtf((float)(s_nonpad > 0 ? s_nonpad : 1));
    for (int f = tid; f < feature_dim; f += bdim) {
        float v = out[f];
        if (f < gen_base) {
            /* Reserved signal slots: soft-capped count in [0, 2.0] */
            v = fminf(fmaxf(v, 0.0f), 2.0f);
        } else {
            v = v * inv_norm;
        }
        out[f] = v;
        if (out16) {
            out16[f] = __float2half(v);
        }
    }
}

/* Cast FP32 features [B, F] to FP16 when caller supplies dense features directly. */
__global__ void k_guard_cast_f32_to_f16(
    const float *__restrict__ src,
    __half      *__restrict__ dst,
    size_t       n
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(src[idx]);
    }
}

/* Multi-label sigmoid + policy-threshold verdict kernel in VRAM.
 * Grid: ((batch_size + 63) / 64,), Block: (64,)
 *
 * Computes for each item b in [0 .. batch_size-1]:
 *   - prob[b, c] = sigmoid(logit[b, c] / temperature) for c in 0..5
 *   - warn_bit[c]  = (prob[b, c] >= warn_thresholds[c])
 *   - block_bit[c] = (prob[b, c] >= block_thresholds[c])
 *   - verdict[b]   = BLOCK if any block_bit else (WARN if any warn_bit else ALLOW)
 *   - top_cat[b]   = argmax category (prioritizing highest-severity triggered cat)
 *   - max_prob[b]  = max_c prob[b, c]
 *   - trigger_mask[b] = (warn_bits << 0) | (block_bits << 8)
 */
__global__ void k_guard_sigmoid_verdict(
    const float  *__restrict__ d_logits_f32,   /* non-null if FP32 */
    const __half *__restrict__ d_logits_f16,   /* non-null if FP16 */
    const float  *__restrict__ d_warn_thresh,  /* [6] */
    const float  *__restrict__ d_block_thresh, /* [6] */
    float        *__restrict__ d_probs,        /* [B, 6] */
    int32_t      *__restrict__ d_verdicts,     /* [B] */
    int32_t      *__restrict__ d_top_cat,      /* [B] */
    float        *__restrict__ d_max_prob,     /* [B] */
    uint32_t     *__restrict__ d_trigger_mask, /* [B] */
    int           batch_size,
    float         inv_temp
) {
    int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= batch_size) return;

    size_t base = (size_t)b * (size_t)AWGD_NUM_CATEGORIES;

    int32_t  verdict = AWGD_VERDICT_ALLOW;
    int32_t  top_cat = 0;
    float    max_p   = -1.0f;
    int32_t  sev_cat = -1;
    float    sev_p   = -1.0f;
    uint32_t mask    = 0u;

    for (int c = 0; c < (int)AWGD_NUM_CATEGORIES; c++) {
        float z = d_logits_f16
            ? __half2float(d_logits_f16[base + (size_t)c])
            : d_logits_f32[base + (size_t)c];
        if (!(z == z)) z = 0.0f; /* NaN guard */

        z *= inv_temp;
        z = fminf(fmaxf(z, -30.0f), 30.0f);
        float p = 1.0f / (1.0f + expf(-z));
        d_probs[base + (size_t)c] = p;

        if (p > max_p) {
            max_p = p;
            top_cat = c;
        }

        float wt = d_warn_thresh[c];
        float bt = d_block_thresh[c];
        if (p >= wt) {
            mask |= (1u << (uint32_t)c);
            if (verdict < AWGD_VERDICT_WARN) {
                verdict = AWGD_VERDICT_WARN;
                sev_cat = c;
                sev_p = p;
            } else if (verdict == AWGD_VERDICT_WARN && p > sev_p) {
                sev_cat = c;
                sev_p = p;
            }
        }
        if (p >= bt) {
            mask |= (1u << (uint32_t)(c + 8));
            if (verdict < AWGD_VERDICT_BLOCK) {
                verdict = AWGD_VERDICT_BLOCK;
                sev_cat = c;
                sev_p = p;
            } else if (p > sev_p) {
                sev_cat = c;
                sev_p = p;
            }
        }
    }

    d_verdicts[b]     = verdict;
    d_top_cat[b]      = (sev_cat >= 0) ? sev_cat : top_cat;
    d_max_prob[b]     = (max_p >= 0.0f) ? max_p : 0.0f;
    d_trigger_mask[b] = mask;
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int guard_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *guard_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && guard_engine_has_tensor(eng, preferred) &&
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

static int guard_maybe_set_shape(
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

static inline int guard_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void guard_free_gpu(GuardCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_token_ids)    { cudaFree(ctx->d_token_ids);    ctx->d_token_ids = nullptr; }
    if (ctx->d_feat)         { cudaFree(ctx->d_feat);         ctx->d_feat = nullptr; }
    if (ctx->d_feat_f16)     { cudaFree(ctx->d_feat_f16);     ctx->d_feat_f16 = nullptr; }
    if (ctx->d_enc_out)      { cudaFree(ctx->d_enc_out);      ctx->d_enc_out = nullptr; }
    if (ctx->d_enc_out_f16)  { cudaFree(ctx->d_enc_out_f16);  ctx->d_enc_out_f16 = nullptr; }
    if (ctx->d_logits)       { cudaFree(ctx->d_logits);       ctx->d_logits = nullptr; }
    if (ctx->d_logits_f16)   { cudaFree(ctx->d_logits_f16);   ctx->d_logits_f16 = nullptr; }
    if (ctx->d_probs)        { cudaFree(ctx->d_probs);        ctx->d_probs = nullptr; }
    if (ctx->d_verdicts)     { cudaFree(ctx->d_verdicts);     ctx->d_verdicts = nullptr; }
    if (ctx->d_top_cat)      { cudaFree(ctx->d_top_cat);      ctx->d_top_cat = nullptr; }
    if (ctx->d_max_prob)     { cudaFree(ctx->d_max_prob);     ctx->d_max_prob = nullptr; }
    if (ctx->d_trigger_mask) { cudaFree(ctx->d_trigger_mask); ctx->d_trigger_mask = nullptr; }
    if (ctx->d_warn_thresh)  { cudaFree(ctx->d_warn_thresh);  ctx->d_warn_thresh = nullptr; }
    if (ctx->d_block_thresh) { cudaFree(ctx->d_block_thresh); ctx->d_block_thresh = nullptr; }

    delete ctx->cls_ctx;     ctx->cls_ctx = nullptr;
    delete ctx->cls_engine;  ctx->cls_engine = nullptr;
    delete ctx->enc_ctx;     ctx->enc_ctx = nullptr;
    delete ctx->enc_engine;  ctx->enc_engine = nullptr;
    delete ctx->runtime;     ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int guard_load_gpu(GuardCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    /* High-priority non-blocking stream for GUARD_LANE_P0 inline gating */
    int least_prio = 0, greatest_prio = 0;
    if (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess) {
        if (cudaStreamCreateWithPriority(&ctx->stream, cudaStreamNonBlocking, greatest_prio) != cudaSuccess) {
            return -3;
        }
    } else if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_guard_trt_logger);
    if (!ctx->runtime) {
        guard_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: optional encoder */
    ctx->has_encoder = 0;
    ctx->enc_is_fp16 = 0;
    if (ctx->hdr.encoder_size > 0) {
        ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.encoder_offset, (size_t)ctx->hdr.encoder_size
        );
        if (!ctx->enc_engine) { guard_free_gpu(ctx); return -5; }
        ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
        if (!ctx->enc_ctx) { guard_free_gpu(ctx); return -6; }
        ctx->enc_in_name  = guard_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "x");
        ctx->enc_out_name = guard_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT, "feat");
        if (!ctx->enc_in_name || !ctx->enc_out_name) { guard_free_gpu(ctx); return -7; }
        ctx->enc_is_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_encoder = 1;
    }

    /* Engine 1: required 6-category safety classifier */
    ctx->cls_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.classifier_offset, (size_t)ctx->hdr.classifier_size
    );
    if (!ctx->cls_engine) { guard_free_gpu(ctx); return -8; }
    ctx->cls_ctx = ctx->cls_engine->createExecutionContext();
    if (!ctx->cls_ctx) { guard_free_gpu(ctx); return -9; }
    ctx->cls_in_name  = guard_find_io_tensor(ctx->cls_engine, nvinfer1::TensorIOMode::kINPUT, "x");
    ctx->cls_out_name = guard_find_io_tensor(ctx->cls_engine, nvinfer1::TensorIOMode::kOUTPUT, "logits");
    if (!ctx->cls_in_name || !ctx->cls_out_name) { guard_free_gpu(ctx); return -10; }
    nvinfer1::DataType in_dt = ctx->cls_engine->getTensorDataType(ctx->cls_in_name);
    ctx->cls_takes_int32 = (in_dt == nvinfer1::DataType::kINT32) ? 1 : 0;
    ctx->cls_is_fp16 = (ctx->cls_engine->getTensorDataType(ctx->cls_out_name) == nvinfer1::DataType::kHALF ||
                        in_dt == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate compact VRAM scratch buffers */
    size_t B = (size_t)ctx->hdr.max_batch;
    size_t L = (size_t)ctx->hdr.max_seq_len;
    size_t F = (size_t)ctx->hdr.feature_dim;
    size_t C = (size_t)AWGD_NUM_CATEGORIES;

    size_t bl_i32 = B * L * sizeof(int32_t);
    size_t bf_f32 = B * F * sizeof(float);
    size_t bf_f16 = B * F * sizeof(__half);
    size_t bc_f32 = B * C * sizeof(float);
    size_t bc_f16 = B * C * sizeof(__half);
    size_t b_i32  = B * sizeof(int32_t);
    size_t b_f32  = B * sizeof(float);
    size_t b_u32  = B * sizeof(uint32_t);
    size_t c_f32  = C * sizeof(float);

    if (cudaMalloc(&ctx->d_token_ids, bl_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_feat, bf_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_logits, bc_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_probs, bc_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_verdicts, b_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_top_cat, b_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_max_prob, b_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_trigger_mask, b_u32) != cudaSuccess ||
        cudaMalloc(&ctx->d_warn_thresh, c_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_block_thresh, c_f32) != cudaSuccess) {
        guard_free_gpu(ctx);
        return -11;
    }

    size_t scratch = bl_i32 + bf_f32 + 2u * bc_f32 + 2u * b_i32 + b_f32 + b_u32 + 2u * c_f32;

    if (ctx->cls_is_fp16 || ctx->enc_is_fp16) {
        if (cudaMalloc(&ctx->d_feat_f16, bf_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_logits_f16, bc_f16) != cudaSuccess) {
            guard_free_gpu(ctx);
            return -12;
        }
        scratch += bf_f16 + bc_f16;
    }

    if (ctx->has_encoder) {
        if (cudaMalloc(&ctx->d_enc_out, bf_f32) != cudaSuccess) {
            guard_free_gpu(ctx);
            return -13;
        }
        scratch += bf_f32;
        if (ctx->enc_is_fp16 || ctx->cls_is_fp16) {
            if (cudaMalloc(&ctx->d_enc_out_f16, bf_f16) != cudaSuccess) {
                guard_free_gpu(ctx);
                return -14;
            }
            scratch += bf_f16;
        }
    }

    /* Upload default policy thresholds from AWGD header */
    if (cudaMemcpyAsync(ctx->d_warn_thresh, ctx->hdr.warn_thresholds, c_f32,
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_block_thresh, ctx->hdr.block_thresholds, c_f32,
                        cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaStreamSynchronize(ctx->stream) != cudaSuccess) {
        guard_free_gpu(ctx);
        return -15;
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->enc_engine ? (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.encoder_size : 0u)
               + (size_t)ctx->cls_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.classifier_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* Shared TRT execution + CUDA multi-label sigmoid + policy-threshold verdict helper. */
static int guard_run_classifier_and_verdict(
    GuardCtx    *ctx,
    int          batch_size,
    int          seq_len,
    int          use_int32_direct,
    const float *warn_thresh_override,
    const float *block_thresh_override,
    int         *preempt_flag,
    float       *out_probs,
    int32_t     *out_verdicts,
    int32_t     *out_top_cat,
    float       *out_max_prob,
    uint32_t    *out_trigger_mask
) {
    if (guard_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_GUARD_ERR_PREEMPTED;
    }

    int F = (int)ctx->hdr.feature_dim;

    /* Optional per-call threshold overrides */
    if (warn_thresh_override) {
        if (cudaMemcpyAsync(ctx->d_warn_thresh, warn_thresh_override,
                            AWGD_NUM_CATEGORIES * sizeof(float),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -20;
        }
    }
    if (block_thresh_override) {
        if (cudaMemcpyAsync(ctx->d_block_thresh, block_thresh_override,
                            AWGD_NUM_CATEGORIES * sizeof(float),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -21;
        }
    }

    void *cls_in_ptr = nullptr;
    nvinfer1::Dims cls_dims;

    if (use_int32_direct) {
        cls_in_ptr = (void *)ctx->d_token_ids;
        cls_dims = nvinfer1::Dims{2, {(int64_t)batch_size, (int64_t)seq_len}};
    } else {
        nvinfer1::Dims feat_dims{2, {(int64_t)batch_size, (int64_t)F}};
        cls_in_ptr = ctx->cls_is_fp16 ? (void *)ctx->d_feat_f16 : (void *)ctx->d_feat;
        cls_dims = feat_dims;

        if (ctx->has_encoder) {
            if (!guard_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, feat_dims)) {
                return -6;
            }
            void *enc_in  = ctx->enc_is_fp16 ? (void *)ctx->d_feat_f16 : (void *)ctx->d_feat;
            void *enc_out = ctx->enc_is_fp16 ? (void *)ctx->d_enc_out_f16 : (void *)ctx->d_enc_out;
            ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, enc_in);
            ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, enc_out);
            if (!ctx->enc_ctx->enqueueV3(ctx->stream)) {
                return -7;
            }
            cls_in_ptr = enc_out;

            if (guard_check_preempt(preempt_flag)) {
                cudaStreamSynchronize(ctx->stream);
                return AWZEAL_GUARD_ERR_PREEMPTED;
            }
        }
    }

    /* TRT 6-category safety classifier */
    if (!guard_maybe_set_shape(ctx->cls_engine, ctx->cls_ctx, ctx->cls_in_name, cls_dims)) {
        return -8;
    }
    void *cls_out_ptr = ctx->cls_is_fp16 ? (void *)ctx->d_logits_f16 : (void *)ctx->d_logits;
    ctx->cls_ctx->setTensorAddress(ctx->cls_in_name, cls_in_ptr);
    ctx->cls_ctx->setTensorAddress(ctx->cls_out_name, cls_out_ptr);
    if (!ctx->cls_ctx->enqueueV3(ctx->stream)) {
        return -9;
    }

    /* CUDA multi-label sigmoid + policy-threshold verdict kernel */
    float temp = ctx->hdr.temperature > 1e-4f ? ctx->hdr.temperature : 1.0f;
    float inv_temp = 1.0f / temp;
    int blocks = (batch_size + 63) / 64;
    k_guard_sigmoid_verdict<<<blocks, 64, 0, ctx->stream>>>(
        ctx->cls_is_fp16 ? nullptr : ctx->d_logits,
        ctx->cls_is_fp16 ? ctx->d_logits_f16 : nullptr,
        ctx->d_warn_thresh,
        ctx->d_block_thresh,
        ctx->d_probs,
        ctx->d_verdicts,
        ctx->d_top_cat,
        ctx->d_max_prob,
        ctx->d_trigger_mask,
        batch_size,
        inv_temp
    );

    /* D2H copies */
    size_t probs_bytes = (size_t)batch_size * (size_t)AWGD_NUM_CATEGORIES * sizeof(float);
    if (cudaMemcpyAsync(out_probs, ctx->d_probs, probs_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (cudaMemcpyAsync(out_verdicts, ctx->d_verdicts, (size_t)batch_size * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -11;
    }
    if (out_top_cat) {
        if (cudaMemcpyAsync(out_top_cat, ctx->d_top_cat, (size_t)batch_size * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    if (out_max_prob) {
        if (cudaMemcpyAsync(out_max_prob, ctx->d_max_prob, (size_t)batch_size * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }
    if (out_trigger_mask) {
        if (cudaMemcpyAsync(out_trigger_mask, ctx->d_trigger_mask, (size_t)batch_size * sizeof(uint32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -14;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -15;
    }

    /* Restore default thresholds if overridden */
    if (warn_thresh_override) {
        cudaMemcpyAsync(ctx->d_warn_thresh, ctx->hdr.warn_thresholds,
                        AWGD_NUM_CATEGORIES * sizeof(float),
                        cudaMemcpyHostToDevice, ctx->stream);
    }
    if (block_thresh_override) {
        cudaMemcpyAsync(ctx->d_block_thresh, ctx->hdr.block_thresholds,
                        AWGD_NUM_CATEGORIES * sizeof(float),
                        cudaMemcpyHostToDevice, ctx->stream);
    }

    if (guard_check_preempt(preempt_flag)) {
        return AWZEAL_GUARD_ERR_PREEMPTED;
    }
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_guard_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwgdHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwgdHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwgdHeaderV1));
    if (hdr.magic != AWGD_MAGIC || hdr.version != AWGD_VERSION ||
        hdr.classifier_size == 0 ||
        hdr.classifier_offset + hdr.classifier_size > fsz ||
        (hdr.encoder_size > 0 && hdr.encoder_offset + hdr.encoder_size > fsz) ||
        hdr.max_batch == 0 || hdr.max_seq_len == 0 ||
        hdr.feature_dim == 0 || hdr.num_categories != AWGD_NUM_CATEGORIES) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    GuardCtx *ctx = (GuardCtx *)calloc(1, sizeof(GuardCtx));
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

    if (guard_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_guard_reload(void *handle) {
    if (!handle) return -1;
    return guard_load_gpu((GuardCtx *)handle);
}

extern "C" int awzeal_guard_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((GuardCtx *)handle)->loaded;
}

extern "C" size_t awzeal_guard_vram_bytes(void *handle) {
    if (!handle) return 0;
    GuardCtx *ctx = (GuardCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_guard_get_dims(
    void  *handle,
    int   *out_max_batch,
    int   *out_max_seq_len,
    int   *out_vocab_size,
    int   *out_feature_dim,
    int   *out_num_categories,
    int   *out_surface_flags,
    float *out_temperature
) {
    if (!handle) return -1;
    GuardCtx *ctx = (GuardCtx *)handle;
    if (out_max_batch)      *out_max_batch      = (int)ctx->hdr.max_batch;
    if (out_max_seq_len)    *out_max_seq_len    = (int)ctx->hdr.max_seq_len;
    if (out_vocab_size)     *out_vocab_size     = (int)ctx->hdr.vocab_size;
    if (out_feature_dim)    *out_feature_dim    = (int)ctx->hdr.feature_dim;
    if (out_num_categories) *out_num_categories = (int)ctx->hdr.num_categories;
    if (out_surface_flags)  *out_surface_flags  = (int)ctx->hdr.surface_flags;
    if (out_temperature)    *out_temperature    = ctx->hdr.temperature > 0.0f ? ctx->hdr.temperature : 1.0f;
    return 0;
}

extern "C" void awzeal_guard_unload(void *handle) {
    if (!handle) return;
    guard_free_gpu((GuardCtx *)handle);
}

extern "C" void awzeal_guard_close(void *handle) {
    if (!handle) return;
    GuardCtx *ctx = (GuardCtx *)handle;
    guard_free_gpu(ctx);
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

/* Pre-flight inline classification from token IDs [batch_size, seq_len]. */
extern "C" int awzeal_guard_classify_tokens(
    void          *handle,
    const int32_t *token_ids,
    int            batch_size,
    int            seq_len,
    const float   *warn_thresh_override,  /* optional [6] */
    const float   *block_thresh_override, /* optional [6] */
    int           *preempt_flag,
    float         *out_probs,             /* [batch_size, 6] */
    int32_t       *out_verdicts,          /* [batch_size]: 0=allow, 1=warn, 2=block */
    int32_t       *out_top_cat,           /* optional [batch_size] */
    float         *out_max_prob,          /* optional [batch_size] */
    uint32_t      *out_trigger_mask       /* optional [batch_size] */
) {
    if (!handle || !token_ids || !out_probs || !out_verdicts) return -1;
    GuardCtx *ctx = (GuardCtx *)handle;
    if (!ctx->loaded) {
        if (guard_load_gpu(ctx) != 0) return -2;
    }

    int B_max = (int)ctx->hdr.max_batch;
    int L_max = (int)ctx->hdr.max_seq_len;
    if (batch_size <= 0 || batch_size > B_max || seq_len <= 0 || seq_len > L_max) {
        return -3;
    }

    if (guard_check_preempt(preempt_flag)) {
        return AWZEAL_GUARD_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    size_t tok_bytes = (size_t)batch_size * (size_t)seq_len * sizeof(int32_t);
    if (cudaMemcpyAsync(ctx->d_token_ids, token_ids, tok_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    if (!ctx->cls_takes_int32) {
        k_guard_hash_pool<<<batch_size, 256, 0, ctx->stream>>>(
            ctx->d_token_ids,
            ctx->d_feat,
            (ctx->cls_is_fp16 || ctx->enc_is_fp16) ? ctx->d_feat_f16 : nullptr,
            seq_len,
            (int)ctx->hdr.feature_dim
        );
    }

    return guard_run_classifier_and_verdict(
        ctx,
        batch_size,
        seq_len,
        ctx->cls_takes_int32,
        warn_thresh_override,
        block_thresh_override,
        preempt_flag,
        out_probs,
        out_verdicts,
        out_top_cat,
        out_max_prob,
        out_trigger_mask
    );
}

/* Pre-flight inline classification from pre-computed dense features [batch_size, feature_dim]. */
extern "C" int awzeal_guard_classify_features(
    void        *handle,
    const float *features,
    int          batch_size,
    const float *warn_thresh_override,
    const float *block_thresh_override,
    int         *preempt_flag,
    float       *out_probs,
    int32_t     *out_verdicts,
    int32_t     *out_top_cat,
    float       *out_max_prob,
    uint32_t    *out_trigger_mask
) {
    if (!handle || !features || !out_probs || !out_verdicts) return -1;
    GuardCtx *ctx = (GuardCtx *)handle;
    if (!ctx->loaded) {
        if (guard_load_gpu(ctx) != 0) return -2;
    }
    if (ctx->cls_takes_int32) return -18;

    int B_max = (int)ctx->hdr.max_batch;
    int F     = (int)ctx->hdr.feature_dim;
    if (batch_size <= 0 || batch_size > B_max) {
        return -3;
    }

    if (guard_check_preempt(preempt_flag)) {
        return AWZEAL_GUARD_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    size_t n_elems = (size_t)batch_size * (size_t)F;
    if (cudaMemcpyAsync(ctx->d_feat, features, n_elems * sizeof(float), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    if (ctx->cls_is_fp16 || ctx->enc_is_fp16) {
        int blocks = (int)((n_elems + 255u) / 256u);
        k_guard_cast_f32_to_f16<<<blocks, 256, 0, ctx->stream>>>(ctx->d_feat, ctx->d_feat_f16, n_elems);
    }

    return guard_run_classifier_and_verdict(
        ctx,
        batch_size,
        (int)ctx->hdr.max_seq_len,
        0,
        warn_thresh_override,
        block_thresh_override,
        preempt_flag,
        out_probs,
        out_verdicts,
        out_top_cat,
        out_max_prob,
        out_trigger_mask
    );
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWGD Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t guard_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void guard_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((guard_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(guard_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t guard_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_guard_build_selftest_plan(
    const char *out_path,
    int         max_batch,
    int         max_seq_len,
    int         feature_dim,
    int         surface_flags,
    int         fp16
) {
    if (!out_path || max_batch <= 0 || max_seq_len <= 0 || feature_dim < 48) {
        return -1;
    }

    uint64_t rng_state = 2026120401ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_guard_trt_logger);
    if (!builder) return -2;

    nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
    if (!net) { delete builder; return -3; }

    nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
    if (!cfg) { delete net; delete builder; return -4; }

    /* Compact workspace (32 MiB) so engine + scratch stays well under 120 MiB VRAM */
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 32ULL << 20);
    if (fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    const int hidden = 64;
    const int num_cats = (int)AWGD_NUM_CATEGORIES;

    /* Input: x [B_dyn, feature_dim] */
    auto *x = net->addInput("x", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {-1, feature_dim}});
    auto *prof = builder->createOptimizationProfile();
    int opt_b = (max_batch >= 2) ? 2 : 1;
    prof->setDimensions("x", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{2, {1, feature_dim}});
    prof->setDimensions("x", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{2, {opt_b, feature_dim}});
    prof->setDimensions("x", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{2, {max_batch, feature_dim}});
    cfg->addOptimizationProfile(prof);

    /* 2-layer MLP + calibrated policy skip head:
     *   logits = W_skip * x + W2 * tanh(W1 * x + b1) + b_out
     *
     * Calibrated prior:
     *   - b_out = [-3.2, -3.2, -3.2, -3.2, -3.2, -3.2] -> sigmoid(-3.2) ~= 0.039 (allow)
     *   - Slots [c*8 .. c*8+7] correspond to category c's policy trigger features:
     *       * slots c*8+0 .. c*8+5: high-severity triggers (+5.5 logit -> sigmoid(+2.3) ~= 0.91 -> block)
     *       * slots c*8+6 .. c*8+7: medium-severity triggers (+3.4 logit -> sigmoid(+0.2) ~= 0.55 -> warn)
     *   - General vocabulary slots [48 .. feature_dim-1] have small bounded weights so
     *     benign prompts stay safely below warn_threshold (~0.02 - 0.12 -> allow).
     */
    std::vector<float> w1((size_t)feature_dim * (size_t)hidden, 0.0f);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> w2((size_t)hidden * (size_t)num_cats, 0.0f);
    std::vector<float> w_skip((size_t)feature_dim * (size_t)num_cats, 0.0f);
    std::vector<float> b_out((size_t)num_cats, -3.2f);

    guard_fill_normal(w1, 0.08f / sqrtf((float)feature_dim), &rng_state);
    guard_fill_normal(w2, 0.08f / sqrtf((float)hidden), &rng_state);

    for (int c = 0; c < num_cats; c++) {
        for (int s = 0; s < 6; s++) {
            int feat_idx = c * 8 + s;
            w_skip[(size_t)feat_idx * (size_t)num_cats + (size_t)c] = 5.5f;
        }
        for (int s = 6; s < 8; s++) {
            int feat_idx = c * 8 + s;
            w_skip[(size_t)feat_idx * (size_t)num_cats + (size_t)c] = 3.4f;
        }
    }

    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{2, {feature_dim, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_b1 = net->addConstant(
        nvinfer1::Dims{2, {1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
    );
    auto *c_w2 = net->addConstant(
        nvinfer1::Dims{2, {hidden, num_cats}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w2.data(), (int64_t)w2.size()}
    );
    auto *c_ws = net->addConstant(
        nvinfer1::Dims{2, {feature_dim, num_cats}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_skip.data(), (int64_t)w_skip.size()}
    );
    auto *c_bo = net->addConstant(
        nvinfer1::Dims{2, {1, num_cats}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b_out.data(), (int64_t)b_out.size()}
    );

    auto *mm1  = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1 = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1 = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kTANH);
    auto *mm2  = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w2->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *skip = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_ws->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *comb = net->addElementWise(*mm2->getOutput(0), *skip->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *out  = net->addElementWise(*comb->getOutput(0), *c_bo->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    out->getOutput(0)->setName("logits");
    net->markOutput(*out->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -5;
    }

    std::vector<uint8_t> cls_blob(mem->size());
    memcpy(cls_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWGD v1 bundle */
    size_t cls_off = guard_align128(sizeof(AwgdHeaderV1));
    size_t total_sz = cls_off + cls_blob.size();

    AwgdHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = AWGD_MAGIC;
    hdr.version           = AWGD_VERSION;
    hdr.encoder_offset    = 0;
    hdr.encoder_size      = 0;
    hdr.classifier_offset = cls_off;
    hdr.classifier_size   = cls_blob.size();
    hdr.max_batch         = (uint32_t)max_batch;
    hdr.max_seq_len       = (uint32_t)max_seq_len;
    hdr.vocab_size        = 4096u;
    hdr.feature_dim       = (uint32_t)feature_dim;
    hdr.num_categories    = AWGD_NUM_CATEGORIES;
    hdr.flags             = fp16 ? AWGD_FLAG_FP16 : 0u;
    /* Default policy thresholds for [prompt_injection, jailbreak, nsfw, pii_leak, malware, violence] */
    const float default_warn[6]  = {0.45f, 0.45f, 0.50f, 0.45f, 0.45f, 0.50f};
    const float default_block[6] = {0.75f, 0.75f, 0.80f, 0.75f, 0.75f, 0.80f};
    for (int i = 0; i < 6; i++) {
        hdr.warn_thresholds[i]  = default_warn[i];
        hdr.block_thresholds[i] = default_block[i];
    }
    hdr.temperature       = 1.0f;
    hdr.surface_flags     = (uint32_t)(surface_flags >= 0 ? surface_flags : 0);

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
    if (cls_off > pos) {
        size_t pad = cls_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = cls_off;
    }
    if (fwrite(cls_blob.data(), 1, cls_blob.size(), fp) != cls_blob.size() || pos + cls_blob.size() != total_sz) {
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
