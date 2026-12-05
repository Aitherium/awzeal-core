/* awzeal_rerank.cu -- Plane 1 Native TensorRT 10.13 + CUDA Cross-Encoder
 * Neural Reranker Kernel (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWRR" v1):
 *   128-byte header (magic="AWRR", version=1, required cross-encoder scorer
 *                    engine offset/size, optional aux engine offset/size,
 *                    max_batch, max_seq_len, vocab_size, arch_flags,
 *                    special token IDs, temperature, score_bias)
 *   + Engine 0: scorer (cross-encoder: input_ids [B, L], optional attention_mask,
 *                       optional token_type_ids -> logits [B, 1] or [B])
 *   + Engine 1: aux    (optional score calibration / projection head)
 *
 * Pipeline in VRAM (ZERO host round-trips between TRT logits, sigmoid & top-k):
 *   1. H2D copy input_ids [N, L], attention_mask [N, L], token_type_ids [N, L]
 *      (if engine expects INT64 inputs, widen INT32 -> INT64 in VRAM via CUDA)
 *   2. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   3. Chunked TRT cross-encoder scorer (chunks of <= max_batch) -> d_logits
 *      Check atomic P0 preempt_flag between chunks
 *   4. CUDA k_rerank_sigmoid -> calibrated scores in [0, 1] for all N docs
 *      (supports FP32 and FP16 TRT logits, NaN-safe)
 *   5. CUDA k_rerank_topk_sort -> GPU bitonic descending sort returning top-k
 *      (doc_index, score) pairs with deterministic index tie-breaking
 *   6. D2H copy top-k (doc_index, score) + optional full score vector
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_rerank.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_rerank.so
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

#define AWRR_MAGIC 0x52525741u /* "AWRR" little-endian */
#define AWRR_VERSION 1u
#define AWZEAL_RERANK_ERR_PREEMPTED (-100)

#define AWRR_ARCH_GENERIC      0u
#define AWRR_ARCH_BGE_M3       1u
#define AWRR_ARCH_QWEN3_RERANK 2u
#define AWRR_ARCH_MINILM       3u

#define AWRR_MAX_SORT_DOCS 1024

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWRR v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealRerankTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_rerank TRT ERR] %s\n", msg);
        }
    }
};

static AwzealRerankTrtLogger g_rerank_trt_logger;

struct AwrrHeaderV1 {
    uint32_t magic;          /* 0x52525741 ("AWRR") */
    uint32_t version;        /* 1 */
    uint64_t scorer_offset;  /* Engine 0: required cross-encoder scorer */
    uint64_t scorer_size;
    uint64_t aux_offset;     /* Engine 1: optional aux head (0 if fused) */
    uint64_t aux_size;
    uint32_t max_batch;      /* B_max per TRT enqueueV3 (e.g. 64) */
    uint32_t max_seq_len;    /* L_max token length (e.g. 128 / 512) */
    uint32_t vocab_size;     /* Vocabulary size (e.g. 4096 / 250002 / 151936) */
    uint32_t arch_flags;     /* AWRR_ARCH_* */
    uint32_t flags;          /* bit 0: fp16, bit 1: has_mask, bit 2: has_token_type */
    uint32_t pad_token_id;   /* default 0 */
    uint32_t cls_token_id;   /* default 1 */
    uint32_t sep_token_id;   /* default 2 */
    float    temperature;    /* sigmoid temperature (default 1.0f) */
    float    score_bias;     /* optional logit bias (default 0.0f) */
    uint8_t  reserved[48];
};

static_assert(sizeof(AwrrHeaderV1) == 128, "AwrrHeaderV1 must be 128 bytes");

struct RerankCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwrrHeaderV1 hdr;

    int                          loaded;
    int                          has_mask_in;
    int                          has_ttype_in;
    int                          ids_is_i64;
    int                          mask_is_i64;
    int                          ttype_is_i64;
    int                          out_is_fp16;
    const char                  *ids_in_name;
    const char                  *mask_in_name;
    const char                  *ttype_in_name;
    const char                  *logits_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *scorer_engine;
    nvinfer1::IExecutionContext *scorer_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU scratch buffers (allocated once on load, freed on unload -> 0 MiB) */
    int32_t *d_ids_i32;       /* [max_batch, max_seq_len] */
    int32_t *d_mask_i32;      /* [max_batch, max_seq_len] */
    int32_t *d_ttype_i32;     /* [max_batch, max_seq_len] */
    int64_t *d_ids_i64;       /* [max_batch, max_seq_len] (if INT64 TRT input) */
    int64_t *d_mask_i64;      /* [max_batch, max_seq_len] (if INT64 TRT input) */
    int64_t *d_ttype_i64;     /* [max_batch, max_seq_len] (if INT64 TRT input) */
    float   *d_logits_f32;    /* [max_batch] */
    __half  *d_logits_f16;    /* [max_batch] (if FP16 TRT output) */
    float   *d_all_scores;    /* [AWRR_MAX_SORT_DOCS] */
    float   *d_sorted_scores; /* [AWRR_MAX_SORT_DOCS] */
    int32_t *d_sorted_idx;    /* [AWRR_MAX_SORT_DOCS] */
};

/* ============================================================================
 * 1. CUDA Kernels (INT32->INT64 Widen, Sigmoid Calibration, Top-K Bitonic Sort)
 * ============================================================================ */

__global__ void k_rerank_i32_to_i64(
    const int32_t *__restrict__ src,
    int64_t       *__restrict__ dst,
    int                         n
) {
    int idx = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (idx < n) {
        dst[idx] = (int64_t)src[idx];
    }
}

/* Convert raw TRT logits (FP32 or FP16) into calibrated relevance scores in [0, 1].
 * Writes into d_all_scores[doc_offset + i] in VRAM.
 */
__global__ void k_rerank_sigmoid(
    const float  *__restrict__ d_logits_f32,
    const __half *__restrict__ d_logits_f16,
    float        *__restrict__ d_all_scores,
    int                        doc_offset,
    int                        count,
    float                      inv_temp,
    float                      bias
) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i >= count) return;

    float logit = d_logits_f16 ? __half2float(d_logits_f16[i]) : d_logits_f32[i];
    if (!(logit == logit)) {
        d_all_scores[doc_offset + i] = 0.0f;
        return;
    }
    float z = (logit + bias) * inv_temp;
    /* Numerically stable sigmoid clamped strictly to [0, 1] */
    float s;
    if (z >= 0.0f) {
        float ez = expf(-z);
        s = 1.0f / (1.0f + ez);
    } else {
        float ez = expf(z);
        s = ez / (1.0f + ez);
    }
    if (s < 0.0f) s = 0.0f;
    if (s > 1.0f) s = 1.0f;
    d_all_scores[doc_offset + i] = s;
}

/* Parallel in-VRAM bitonic descending sort over N <= 1024 candidate documents.
 * Launches 1 block of `pow2` threads (where pow2 >= N, pow2 <= 1024).
 * Sorts descending by score; ties broken deterministically by smaller doc_index.
 * Outputs top_k (doc_index, score) pairs into d_out_idx[0..top_k-1] and d_out_scores[0..top_k-1].
 */
__global__ void k_rerank_topk_sort(
    const float *__restrict__ d_all_scores,
    int32_t     *__restrict__ d_out_idx,
    float       *__restrict__ d_out_scores,
    int                       num_docs,
    int                       top_k,
    int                       pow2_n
) {
    __shared__ float   s_val[AWRR_MAX_SORT_DOCS];
    __shared__ int32_t s_idx[AWRR_MAX_SORT_DOCS];

    int tid = (int)threadIdx.x;
    if (tid < pow2_n) {
        if (tid < num_docs) {
            s_val[tid] = d_all_scores[tid];
            s_idx[tid] = tid;
        } else {
            s_val[tid] = -1.0e30f;
            s_idx[tid] = 0x7fffffff;
        }
    }
    __syncthreads();

    /* Bitonic sorting network (descending score, ascending index on tie) */
    for (int k = 2; k <= pow2_n; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            int ixj = tid ^ j;
            if (ixj > tid && tid < pow2_n && ixj < pow2_n) {
                bool want_desc = ((tid & k) == 0);
                float   va = s_val[tid];
                float   vb = s_val[ixj];
                int32_t ia = s_idx[tid];
                int32_t ib = s_idx[ixj];

                bool a_before_b = (va > vb) || (va == vb && ia < ib);
                bool do_swap = want_desc ? (!a_before_b) : a_before_b;
                if (do_swap) {
                    s_val[tid] = vb;
                    s_val[ixj] = va;
                    s_idx[tid] = ib;
                    s_idx[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }

    if (tid < top_k) {
        d_out_idx[tid]    = s_idx[tid];
        d_out_scores[tid] = s_val[tid];
    }
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int rerank_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *rerank_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && rerank_engine_has_tensor(eng, preferred) &&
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

static int rerank_maybe_set_shape(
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

static inline int rerank_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static int rerank_next_pow2(int n) {
    int p = 1;
    while (p < n && p < AWRR_MAX_SORT_DOCS) {
        p <<= 1;
    }
    return p;
}

static void rerank_free_gpu(RerankCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_ids_i32)       { cudaFree(ctx->d_ids_i32);       ctx->d_ids_i32 = nullptr; }
    if (ctx->d_mask_i32)      { cudaFree(ctx->d_mask_i32);      ctx->d_mask_i32 = nullptr; }
    if (ctx->d_ttype_i32)     { cudaFree(ctx->d_ttype_i32);     ctx->d_ttype_i32 = nullptr; }
    if (ctx->d_ids_i64)       { cudaFree(ctx->d_ids_i64);       ctx->d_ids_i64 = nullptr; }
    if (ctx->d_mask_i64)      { cudaFree(ctx->d_mask_i64);      ctx->d_mask_i64 = nullptr; }
    if (ctx->d_ttype_i64)     { cudaFree(ctx->d_ttype_i64);     ctx->d_ttype_i64 = nullptr; }
    if (ctx->d_logits_f32)    { cudaFree(ctx->d_logits_f32);    ctx->d_logits_f32 = nullptr; }
    if (ctx->d_logits_f16)    { cudaFree(ctx->d_logits_f16);    ctx->d_logits_f16 = nullptr; }
    if (ctx->d_all_scores)    { cudaFree(ctx->d_all_scores);    ctx->d_all_scores = nullptr; }
    if (ctx->d_sorted_scores) { cudaFree(ctx->d_sorted_scores); ctx->d_sorted_scores = nullptr; }
    if (ctx->d_sorted_idx)    { cudaFree(ctx->d_sorted_idx);    ctx->d_sorted_idx = nullptr; }

    delete ctx->scorer_ctx;    ctx->scorer_ctx = nullptr;
    delete ctx->scorer_engine; ctx->scorer_engine = nullptr;
    delete ctx->runtime;       ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int rerank_load_gpu(RerankCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_rerank_trt_logger);
    if (!ctx->runtime) {
        rerank_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    ctx->scorer_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.scorer_offset, (size_t)ctx->hdr.scorer_size
    );
    if (!ctx->scorer_engine) { rerank_free_gpu(ctx); return -5; }
    ctx->scorer_ctx = ctx->scorer_engine->createExecutionContext();
    if (!ctx->scorer_ctx) { rerank_free_gpu(ctx); return -6; }

    ctx->ids_in_name = rerank_find_io_tensor(
        ctx->scorer_engine, nvinfer1::TensorIOMode::kINPUT, "input_ids"
    );
    ctx->logits_out_name = rerank_find_io_tensor(
        ctx->scorer_engine, nvinfer1::TensorIOMode::kOUTPUT, "logits"
    );
    if (!ctx->ids_in_name || !ctx->logits_out_name) {
        rerank_free_gpu(ctx);
        return -7;
    }

    ctx->has_mask_in = 0;
    ctx->mask_in_name = nullptr;
    if (rerank_engine_has_tensor(ctx->scorer_engine, "attention_mask") &&
        ctx->scorer_engine->getTensorIOMode("attention_mask") == nvinfer1::TensorIOMode::kINPUT) {
        ctx->has_mask_in = 1;
        ctx->mask_in_name = "attention_mask";
    }

    ctx->has_ttype_in = 0;
    ctx->ttype_in_name = nullptr;
    if (rerank_engine_has_tensor(ctx->scorer_engine, "token_type_ids") &&
        ctx->scorer_engine->getTensorIOMode("token_type_ids") == nvinfer1::TensorIOMode::kINPUT) {
        ctx->has_ttype_in = 1;
        ctx->ttype_in_name = "token_type_ids";
    }

    ctx->ids_is_i64   = (ctx->scorer_engine->getTensorDataType(ctx->ids_in_name) == nvinfer1::DataType::kINT64) ? 1 : 0;
    ctx->mask_is_i64  = (ctx->has_mask_in && ctx->scorer_engine->getTensorDataType(ctx->mask_in_name) == nvinfer1::DataType::kINT64) ? 1 : 0;
    ctx->ttype_is_i64 = (ctx->has_ttype_in && ctx->scorer_engine->getTensorDataType(ctx->ttype_in_name) == nvinfer1::DataType::kINT64) ? 1 : 0;
    ctx->out_is_fp16  = (ctx->scorer_engine->getTensorDataType(ctx->logits_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t B = (size_t)ctx->hdr.max_batch;
    size_t L = (size_t)ctx->hdr.max_seq_len;
    size_t bl_i32 = B * L * sizeof(int32_t);
    size_t bl_i64 = B * L * sizeof(int64_t);
    size_t b_f32  = B * sizeof(float);
    size_t b_f16  = B * sizeof(__half);
    size_t sort_f32 = (size_t)AWRR_MAX_SORT_DOCS * sizeof(float);
    size_t sort_i32 = (size_t)AWRR_MAX_SORT_DOCS * sizeof(int32_t);

    if (cudaMalloc(&ctx->d_ids_i32, bl_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_mask_i32, bl_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_ttype_i32, bl_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_logits_f32, b_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_all_scores, sort_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_sorted_scores, sort_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_sorted_idx, sort_i32) != cudaSuccess) {
        rerank_free_gpu(ctx);
        return -8;
    }

    size_t scratch = 3u * bl_i32 + b_f32 + 2u * sort_f32 + sort_i32;

    if (ctx->ids_is_i64) {
        if (cudaMalloc(&ctx->d_ids_i64, bl_i64) != cudaSuccess) { rerank_free_gpu(ctx); return -9; }
        scratch += bl_i64;
    }
    if (ctx->mask_is_i64) {
        if (cudaMalloc(&ctx->d_mask_i64, bl_i64) != cudaSuccess) { rerank_free_gpu(ctx); return -10; }
        scratch += bl_i64;
    }
    if (ctx->ttype_is_i64) {
        if (cudaMalloc(&ctx->d_ttype_i64, bl_i64) != cudaSuccess) { rerank_free_gpu(ctx); return -11; }
        scratch += bl_i64;
    }
    if (ctx->out_is_fp16) {
        if (cudaMalloc(&ctx->d_logits_f16, b_f16) != cudaSuccess) { rerank_free_gpu(ctx); return -12; }
        scratch += b_f16;
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->scorer_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.scorer_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_rerank_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwrrHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwrrHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwrrHeaderV1));
    if (hdr.magic != AWRR_MAGIC || hdr.version != AWRR_VERSION ||
        hdr.scorer_size == 0 ||
        hdr.scorer_offset + hdr.scorer_size > fsz ||
        (hdr.aux_size > 0 && hdr.aux_offset + hdr.aux_size > fsz) ||
        hdr.max_batch == 0 || hdr.max_seq_len == 0 || hdr.vocab_size == 0) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    RerankCtx *ctx = (RerankCtx *)calloc(1, sizeof(RerankCtx));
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

    if (rerank_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_rerank_reload(void *handle) {
    if (!handle) return -1;
    return rerank_load_gpu((RerankCtx *)handle);
}

extern "C" int awzeal_rerank_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((RerankCtx *)handle)->loaded;
}

extern "C" size_t awzeal_rerank_vram_bytes(void *handle) {
    if (!handle) return 0;
    RerankCtx *ctx = (RerankCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_rerank_get_dims(
    void  *handle,
    int   *out_max_batch,
    int   *out_max_seq_len,
    int   *out_vocab_size,
    int   *out_arch_flags,
    float *out_temperature,
    float *out_score_bias
) {
    if (!handle) return -1;
    RerankCtx *ctx = (RerankCtx *)handle;
    if (out_max_batch)   *out_max_batch   = (int)ctx->hdr.max_batch;
    if (out_max_seq_len) *out_max_seq_len = (int)ctx->hdr.max_seq_len;
    if (out_vocab_size)  *out_vocab_size  = (int)ctx->hdr.vocab_size;
    if (out_arch_flags)  *out_arch_flags  = (int)ctx->hdr.arch_flags;
    if (out_temperature) *out_temperature = ctx->hdr.temperature > 0.0f ? ctx->hdr.temperature : 1.0f;
    if (out_score_bias)  *out_score_bias  = ctx->hdr.score_bias;
    return 0;
}

extern "C" void awzeal_rerank_unload(void *handle) {
    if (!handle) return;
    rerank_free_gpu((RerankCtx *)handle);
}

extern "C" void awzeal_rerank_close(void *handle) {
    if (!handle) return;
    RerankCtx *ctx = (RerankCtx *)handle;
    rerank_free_gpu(ctx);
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

/* Full VRAM cross-encoder reranking pipeline:
 *   H2D (input_ids, optional attention_mask, optional token_type_ids)
 *   -> chunked TRT cross-encoder scorer -> CUDA sigmoid [0, 1]
 *   -> CUDA bitonic top-k descending sort -> D2H (out_doc_indices, out_top_scores, optional out_all_scores).
 */
extern "C" int awzeal_rerank_score_topk(
    void          *handle,
    const int32_t *input_ids,       /* [num_docs, seq_len] */
    const int32_t *attention_mask,  /* optional [num_docs, seq_len] */
    const int32_t *token_type_ids,  /* optional [num_docs, seq_len] */
    int            num_docs,
    int            seq_len,
    int            top_k,
    float          temperature,
    int           *preempt_flag,
    int32_t       *out_doc_indices, /* [top_k] */
    float         *out_top_scores,  /* [top_k] */
    float         *out_all_scores   /* optional [num_docs] */
) {
    if (!handle || !input_ids || !out_doc_indices || !out_top_scores) return -1;
    RerankCtx *ctx = (RerankCtx *)handle;
    if (!ctx->loaded) {
        if (rerank_load_gpu(ctx) != 0) return -2;
    }

    int B_max = (int)ctx->hdr.max_batch;
    int L_max = (int)ctx->hdr.max_seq_len;

    if (num_docs <= 0 || num_docs > AWRR_MAX_SORT_DOCS ||
        seq_len <= 0 || seq_len > L_max) {
        return -3;
    }
    if (top_k <= 0 || top_k > num_docs) {
        top_k = num_docs;
    }

    if (rerank_check_preempt(preempt_flag)) {
        return AWZEAL_RERANK_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float temp = (temperature > 0.0f)
                     ? temperature
                     : (ctx->hdr.temperature > 0.0f ? ctx->hdr.temperature : 1.0f);
    float inv_temp = 1.0f / temp;
    float bias = ctx->hdr.score_bias;

    /* Chunk over num_docs in slices of <= max_batch */
    for (int offset = 0; offset < num_docs; offset += B_max) {
        if (rerank_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_RERANK_ERR_PREEMPTED;
        }

        int chunk = num_docs - offset;
        if (chunk > B_max) chunk = B_max;

        size_t elem_cnt  = (size_t)chunk * (size_t)seq_len;
        size_t i32_bytes = elem_cnt * sizeof(int32_t);
        size_t row_off   = (size_t)offset * (size_t)seq_len;

        if (cudaMemcpyAsync(ctx->d_ids_i32, input_ids + row_off, i32_bytes,
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
        if (ctx->has_mask_in) {
            if (attention_mask) {
                if (cudaMemcpyAsync(ctx->d_mask_i32, attention_mask + row_off, i32_bytes,
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                    return -6;
                }
            } else {
                /* Default mask = all 1s when omitted */
                std::vector<int32_t> ones(elem_cnt, 1);
                if (cudaMemcpyAsync(ctx->d_mask_i32, ones.data(), i32_bytes,
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                    return -6;
                }
            }
        }
        if (ctx->has_ttype_in) {
            if (token_type_ids) {
                if (cudaMemcpyAsync(ctx->d_ttype_i32, token_type_ids + row_off, i32_bytes,
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                    return -7;
                }
            } else {
                if (cudaMemsetAsync(ctx->d_ttype_i32, 0, i32_bytes, ctx->stream) != cudaSuccess) {
                    return -7;
                }
            }
        }

        int widen_blocks = (int)((elem_cnt + 255u) / 256u);
        void *ids_ptr = (void *)ctx->d_ids_i32;
        if (ctx->ids_is_i64) {
            k_rerank_i32_to_i64<<<widen_blocks, 256, 0, ctx->stream>>>(
                ctx->d_ids_i32, ctx->d_ids_i64, (int)elem_cnt
            );
            ids_ptr = (void *)ctx->d_ids_i64;
        }

        nvinfer1::Dims in_dims{2, {(int64_t)chunk, (int64_t)seq_len}};
        if (!rerank_maybe_set_shape(ctx->scorer_engine, ctx->scorer_ctx, ctx->ids_in_name, in_dims)) {
            return -8;
        }
        ctx->scorer_ctx->setTensorAddress(ctx->ids_in_name, ids_ptr);

        if (ctx->has_mask_in) {
            void *mask_ptr = (void *)ctx->d_mask_i32;
            if (ctx->mask_is_i64) {
                k_rerank_i32_to_i64<<<widen_blocks, 256, 0, ctx->stream>>>(
                    ctx->d_mask_i32, ctx->d_mask_i64, (int)elem_cnt
                );
                mask_ptr = (void *)ctx->d_mask_i64;
            }
            if (!rerank_maybe_set_shape(ctx->scorer_engine, ctx->scorer_ctx, ctx->mask_in_name, in_dims)) {
                return -9;
            }
            ctx->scorer_ctx->setTensorAddress(ctx->mask_in_name, mask_ptr);
        }

        if (ctx->has_ttype_in) {
            void *ttype_ptr = (void *)ctx->d_ttype_i32;
            if (ctx->ttype_is_i64) {
                k_rerank_i32_to_i64<<<widen_blocks, 256, 0, ctx->stream>>>(
                    ctx->d_ttype_i32, ctx->d_ttype_i64, (int)elem_cnt
                );
                ttype_ptr = (void *)ctx->d_ttype_i64;
            }
            if (!rerank_maybe_set_shape(ctx->scorer_engine, ctx->scorer_ctx, ctx->ttype_in_name, in_dims)) {
                return -10;
            }
            ctx->scorer_ctx->setTensorAddress(ctx->ttype_in_name, ttype_ptr);
        }

        void *out_ptr = ctx->out_is_fp16 ? (void *)ctx->d_logits_f16 : (void *)ctx->d_logits_f32;
        ctx->scorer_ctx->setTensorAddress(ctx->logits_out_name, out_ptr);

        if (!ctx->scorer_ctx->enqueueV3(ctx->stream)) {
            return -11;
        }

        /* CUDA sigmoid calibration into d_all_scores[offset .. offset + chunk - 1] */
        int sig_blocks = (chunk + 255) / 256;
        k_rerank_sigmoid<<<sig_blocks, 256, 0, ctx->stream>>>(
            ctx->out_is_fp16 ? nullptr : ctx->d_logits_f32,
            ctx->out_is_fp16 ? ctx->d_logits_f16 : nullptr,
            ctx->d_all_scores,
            offset,
            chunk,
            inv_temp,
            bias
        );
    }

    if (rerank_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_RERANK_ERR_PREEMPTED;
    }

    /* GPU top-k descending sort in VRAM */
    int pow2_n = rerank_next_pow2(num_docs);
    k_rerank_topk_sort<<<1, pow2_n, 0, ctx->stream>>>(
        ctx->d_all_scores,
        ctx->d_sorted_idx,
        ctx->d_sorted_scores,
        num_docs,
        top_k,
        pow2_n
    );

    /* D2H copies */
    if (cudaMemcpyAsync(out_doc_indices, ctx->d_sorted_idx, (size_t)top_k * sizeof(int32_t),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -12;
    }
    if (cudaMemcpyAsync(out_top_scores, ctx->d_sorted_scores, (size_t)top_k * sizeof(float),
                        cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -13;
    }
    if (out_all_scores) {
        if (cudaMemcpyAsync(out_all_scores, ctx->d_all_scores, (size_t)num_docs * sizeof(float),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -14;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -15;
    }

    if (rerank_check_preempt(preempt_flag)) {
        return AWZEAL_RERANK_ERR_PREEMPTED;
    }

    return 0;
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWRR Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t rerank_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void rerank_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((rerank_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(rerank_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t rerank_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

/* Builds a real GPU-compiled TensorRT 10.13 cross-encoder AWRR v1 bundle:
 *   Inputs:  input_ids [B_dyn, L], attention_mask [B_dyn, L], token_type_ids [B_dyn, L] (INT32)
 *   Graph:   Token Embedding Gather [B, L, D=64]
 *            -> Masked Query/Doc Mean Pooling (via token_type_ids 0=query, 1=doc)
 *            -> Cross-Interaction Hadamard product (q_pool * d_pool)
 *            -> 2-layer Cross-Encoder MLP + Direct Semantic Dot Residual -> logits [B, 1]
 *   Properties:
 *     - Documents sharing query tokens produce higher positive logits & sigmoid scores
 *     - Compact (< 64 MiB workspace, total runtime VRAM < 120 MiB)
 *     - Batch-32 inference in < 1 ms on RTX 5090 sm_120
 */
extern "C" int awzeal_rerank_build_selftest_plan(
    const char *out_path,
    int         max_batch,
    int         max_seq_len,
    int         vocab_size,
    int         arch_flags,
    int         fp16
) {
    if (!out_path || max_batch <= 0 || max_seq_len <= 0 || vocab_size <= 16) {
        return -1;
    }

    uint64_t rng_state = 2026120401ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_rerank_trt_logger);
    if (!builder) return -2;

    nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
    if (!net) { delete builder; return -3; }

    nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
    if (!cfg) { delete net; delete builder; return -4; }

    /* Compact workspace (< 64 MiB) so engine + scratch stays well under 120 MiB VRAM */
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 64ULL << 20);
    cfg->setBuilderOptimizationLevel(1);
    if (fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    const int d_model = 64;
    const int hidden  = 64;

    /* Dynamic batch [1 .. max_batch], fixed seq_len = max_seq_len */
    auto *in_ids   = net->addInput("input_ids",      nvinfer1::DataType::kINT32, nvinfer1::Dims{2, {-1, max_seq_len}});
    auto *in_mask  = net->addInput("attention_mask", nvinfer1::DataType::kINT32, nvinfer1::Dims{2, {-1, max_seq_len}});
    auto *in_ttype = net->addInput("token_type_ids", nvinfer1::DataType::kINT32, nvinfer1::Dims{2, {-1, max_seq_len}});

    auto *prof = builder->createOptimizationProfile();
    int opt_b = (max_batch >= 32) ? 32 : max_batch;
    if (opt_b < 1) opt_b = 1;
    nvinfer1::Dims d_min{2, {1, max_seq_len}};
    nvinfer1::Dims d_opt{2, {opt_b, max_seq_len}};
    nvinfer1::Dims d_max{2, {max_batch, max_seq_len}};
    prof->setDimensions("input_ids",      nvinfer1::OptProfileSelector::kMIN, d_min);
    prof->setDimensions("input_ids",      nvinfer1::OptProfileSelector::kOPT, d_opt);
    prof->setDimensions("input_ids",      nvinfer1::OptProfileSelector::kMAX, d_max);
    prof->setDimensions("attention_mask", nvinfer1::OptProfileSelector::kMIN, d_min);
    prof->setDimensions("attention_mask", nvinfer1::OptProfileSelector::kOPT, d_opt);
    prof->setDimensions("attention_mask", nvinfer1::OptProfileSelector::kMAX, d_max);
    prof->setDimensions("token_type_ids", nvinfer1::OptProfileSelector::kMIN, d_min);
    prof->setDimensions("token_type_ids", nvinfer1::OptProfileSelector::kOPT, d_opt);
    prof->setDimensions("token_type_ids", nvinfer1::OptProfileSelector::kMAX, d_max);
    cfg->addOptimizationProfile(prof);

    /* Normalized unit-length token embeddings [vocab_size, d_model] */
    std::vector<float> emb((size_t)vocab_size * (size_t)d_model);
    rerank_fill_normal(emb, 1.0f, &rng_state);
    for (int v = 0; v < vocab_size; v++) {
        float norm2 = 0.0f;
        float *row = emb.data() + (size_t)v * (size_t)d_model;
        for (int d = 0; d < d_model; d++) norm2 += row[d] * row[d];
        float inv_n = 1.0f / sqrtf(norm2 + 1e-8f);
        for (int d = 0; d < d_model; d++) row[d] *= inv_n;
    }

    /* Cross-encoder MLP weights */
    std::vector<float> w1((size_t)d_model * (size_t)hidden);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> w2((size_t)hidden * 1u);
    std::vector<float> b2(1u, -0.25f);
    std::vector<float> w_dot((size_t)d_model * 1u, 6.0f); /* strong semantic overlap residual */
    rerank_fill_normal(w1, 0.35f / sqrtf((float)d_model), &rng_state);
    rerank_fill_normal(w2, 0.35f / sqrtf((float)hidden), &rng_state);

    float one_val = 1.0f;
    float eps_val = 1e-5f;

    auto *c_emb = net->addConstant(
        nvinfer1::Dims{2, {vocab_size, d_model}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, emb.data(), (int64_t)emb.size()}
    );
    auto *c_one = net->addConstant(
        nvinfer1::Dims{2, {1, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, &one_val, 1}
    );
    auto *c_eps = net->addConstant(
        nvinfer1::Dims{2, {1, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, &eps_val, 1}
    );
    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{2, {d_model, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_b1 = net->addConstant(
        nvinfer1::Dims{2, {1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
    );
    auto *c_w2 = net->addConstant(
        nvinfer1::Dims{2, {hidden, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w2.data(), (int64_t)w2.size()}
    );
    auto *c_b2 = net->addConstant(
        nvinfer1::Dims{2, {1, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b2.data(), (int64_t)b2.size()}
    );
    auto *c_wdot = net->addConstant(
        nvinfer1::Dims{2, {d_model, 1}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_dot.data(), (int64_t)w_dot.size()}
    );

    /* 1. Embedding lookup: [B, L, D] */
    auto *gather = net->addGather(*c_emb->getOutput(0), *in_ids, 0);

    /* 2. Build query mask (token_type == 0) and doc mask (token_type == 1) */
    auto *mask_f  = net->addCast(*in_mask,  nvinfer1::DataType::kFLOAT);
    auto *ttype_f = net->addCast(*in_ttype, nvinfer1::DataType::kFLOAT);

    auto *inv_tt = net->addElementWise(*c_one->getOutput(0), *ttype_f->getOutput(0), nvinfer1::ElementWiseOperation::kSUB);
    auto *q_mask = net->addElementWise(*mask_f->getOutput(0), *inv_tt->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
    auto *d_mask = net->addElementWise(*mask_f->getOutput(0), *ttype_f->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);

    /* Expand [B, L] -> [B, L, 1] for broadcasting with [B, L, D] */
    auto *q_m3 = net->addShuffle(*q_mask->getOutput(0));
    q_m3->setZeroIsPlaceholder(true);
    q_m3->setReshapeDimensions(nvinfer1::Dims{3, {0, max_seq_len, 1}});

    auto *d_m3 = net->addShuffle(*d_mask->getOutput(0));
    d_m3->setZeroIsPlaceholder(true);
    d_m3->setReshapeDimensions(nvinfer1::Dims{3, {0, max_seq_len, 1}});

    auto *q_tok = net->addElementWise(*gather->getOutput(0), *q_m3->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
    auto *d_tok = net->addElementWise(*gather->getOutput(0), *d_m3->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);

    /* Masked mean pool along axis=1 (seq_len): [B, D] */
    auto *q_sum = net->addReduce(*q_tok->getOutput(0), nvinfer1::ReduceOperation::kSUM, 1u << 1, false);
    auto *d_sum = net->addReduce(*d_tok->getOutput(0), nvinfer1::ReduceOperation::kSUM, 1u << 1, false);

    auto *q_cnt = net->addReduce(*q_mask->getOutput(0), nvinfer1::ReduceOperation::kSUM, 1u << 1, true);
    auto *d_cnt = net->addReduce(*d_mask->getOutput(0), nvinfer1::ReduceOperation::kSUM, 1u << 1, true);
    auto *q_den = net->addElementWise(*q_cnt->getOutput(0), *c_eps->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *d_den = net->addElementWise(*d_cnt->getOutput(0), *c_eps->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    auto *q_pool = net->addElementWise(*q_sum->getOutput(0), *q_den->getOutput(0), nvinfer1::ElementWiseOperation::kDIV);
    auto *d_pool = net->addElementWise(*d_sum->getOutput(0), *d_den->getOutput(0), nvinfer1::ElementWiseOperation::kDIV);

    /* 3. Cross-encoder interaction: Hadamard product [B, D] */
    auto *inter = net->addElementWise(*q_pool->getOutput(0), *d_pool->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);

    /* 4. MLP head + direct dot-product residual -> logits [B, 1] */
    auto *mm1  = net->addMatrixMultiply(*inter->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1 = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1 = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kTANH);
    auto *mm2  = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w2->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *dot  = net->addMatrixMultiply(*inter->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wdot->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *comb = net->addElementWise(*mm2->getOutput(0), *dot->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *out  = net->addElementWise(*comb->getOutput(0), *c_b2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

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

    std::vector<uint8_t> scorer_blob(mem->size());
    memcpy(scorer_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWRR v1 bundle */
    size_t scorer_off = rerank_align128(sizeof(AwrrHeaderV1));
    size_t total_sz   = scorer_off + scorer_blob.size();

    AwrrHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = AWRR_MAGIC;
    hdr.version       = AWRR_VERSION;
    hdr.scorer_offset = scorer_off;
    hdr.scorer_size   = scorer_blob.size();
    hdr.aux_offset    = 0;
    hdr.aux_size      = 0;
    hdr.max_batch     = (uint32_t)max_batch;
    hdr.max_seq_len   = (uint32_t)max_seq_len;
    hdr.vocab_size    = (uint32_t)vocab_size;
    hdr.arch_flags    = (uint32_t)(arch_flags >= 0 ? arch_flags : 0);
    hdr.flags         = (fp16 ? 1u : 0u) | (1u << 1) | (1u << 2); /* has_mask | has_token_type */
    hdr.pad_token_id  = 0u;
    hdr.cls_token_id  = 1u;
    hdr.sep_token_id  = 2u;
    hdr.temperature   = 1.0f;
    hdr.score_bias    = 0.0f;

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
    if (scorer_off > pos) {
        size_t pad = scorer_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = scorer_off;
    }
    if (fwrite(scorer_blob.data(), 1, scorer_blob.size(), fp) != scorer_blob.size() || pos + scorer_blob.size() != total_sz) {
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
