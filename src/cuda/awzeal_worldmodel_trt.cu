/* awzeal_worldmodel_trt.cu -- Plane 1 Native TensorRT 10.13 + CUDA Batched
 * Latent World Model Kernel (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWWM" v1):
 *   128-byte header (magic="AWWM", version=1, optional observation encoder +
 *                    required transition engine offset/size pairs, batch/latent/
 *                    action/horizon geometry, JEPA/Dreamer/RSSM arch flags,
 *                    discount gamma, uncertainty sigma bounds, latent clip)
 *   + Engine 0: encoder    (optional latent encoder)
 *   + Engine 1: transition (batched dynamics (z_t, a_t) -> (delta_z, reward, raw_sigma, raw_done))
 *
 * Multi-step Rollout Pipeline in VRAM (ZERO host round-trips between steps):
 *   1. H2D async copy z_init [B, D] -> d_z_a and actions [B, H, A] -> d_actions
 *   2. CUDA k_wm_init_rollout -> zero d_cum_reward [B], init d_alive [B] = 1.0f
 *   3. Set TRT dynamic shape [B, D + A] once
 *   4. For step = 0 .. H-1 (entirely in VRAM):
 *        a. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *        b. CUDA k_wm_pack_za -> concat (d_z_cur, d_actions[:, step, :]) -> d_za (FP32/FP16)
 *        c. TRT transition_ctx->enqueueV3(stream) -> d_raw_out [B, D + 3]
 *        d. CUDA k_wm_unpack_step -> residual z_{t+1} = z_t + delta_z (clamped),
 *           write trajectory slice, softplus uncertainty_sigma >= 0,
 *           sigmoid done_prob in [0, 1], discounted cumulative return update
 *        e. Ping-pong swap (d_z_cur, d_z_next) in VRAM
 *   5. D2H async copy final state, trajectory, rewards, sigmas, done_probs, cum_reward
 *
 * Supported World Model Architectures:
 *   - AWWM_ARCH_GENERIC (0)
 *   - AWWM_ARCH_JEPA    (1)
 *   - AWWM_ARCH_DREAMER (2)
 *   - AWWM_ARCH_RSSM    (3)
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_worldmodel_trt.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_worldmodel.so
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

#define AWWM_MAGIC 0x4D575741u /* "AWWM" little-endian */
#define AWWM_VERSION 1u
#define AWWM_VERSION_V2 2u
#define AWZEAL_WM_ERR_PREEMPTED (-100)

#define AWWM_ARCH_GENERIC    0u
#define AWWM_ARCH_JEPA       1u
#define AWWM_ARCH_DREAMER    2u
#define AWWM_ARCH_RSSM       3u
#define AWWM_ARCH_HJEPA      4u
#define AWWM_ARCH_LVJEPA     5u
#define AWWM_ARCH_SLOT_CJEPA 6u

#define AWWM_FLAG_FP16          (1u << 0)
#define AWWM_FLAG_RESIDUAL_Z    (1u << 1)
#define AWWM_FLAG_HIERARCHICAL  (1u << 2)
#define AWWM_FLAG_STOCHASTIC    (1u << 3)
#define AWWM_FLAG_SLOT_FACTORED (1u << 4)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWWM v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealWmTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_wm TRT ERR] %s\n", msg);
        }
    }
};

static AwzealWmTrtLogger g_wm_trt_logger;

struct AwwmHeaderV1 {
    uint32_t magic;             /* 0x4D575741 ("AWWM") */
    uint32_t version;           /* 1 */
    uint64_t encoder_offset;    /* Engine 0: optional obs encoder */
    uint64_t encoder_size;
    uint64_t transition_offset; /* Engine 1: required dynamics transition */
    uint64_t transition_size;
    uint32_t max_batch;         /* B_max (e.g. 1024 parallel futures) */
    uint32_t latent_dim;        /* D */
    uint32_t action_dim;        /* A */
    uint32_t max_horizon;       /* H_max */
    uint32_t arch_flags;        /* AWWM_ARCH_* */
    uint32_t flags;             /* bit 0: fp16, bit 1: residual_z */
    float    gamma;             /* default 0.99f */
    float    sigma_min;         /* default 1e-4f */
    float    sigma_max;         /* default 10.0f */
    float    latent_clip;       /* default 10.0f (<=0 disables) */
    /* AWWM v2 extension fields (occupying the exact 48 reserved bytes of v1) */
    uint64_t macro_transition_offset; /* Engine 2: optional H-JEPA macro transition */
    uint64_t macro_transition_size;
    uint32_t macro_stride;            /* k primitive steps per macro jump */
    uint32_t num_options;             /* SimVQ macro option codebook size */
    uint32_t num_modes;               /* LV-JEPA stochastic modes K */
    uint32_t num_slots;               /* Object-Slot C-JEPA slot count N */
    uint32_t slot_dim;                /* Per-slot latent dim (N * slot_dim == D) */
    float    cvar_alpha;              /* Default CVaR tail quantile (<=0 = mean) */
    uint8_t  reserved_v2[8];
};

static_assert(sizeof(AwwmHeaderV1) == 128, "AwwmHeaderV1/V2 must be 128 bytes");

struct WmTrtCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwwmHeaderV1 hdr;

    int                          loaded;
    int                          has_encoder;
    int                          tr_is_fp16;
    int                          tr_out_is_fp16;
    const char                  *tr_in_name;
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
    float  *d_z_a;          /* [max_batch, latent_dim] ping-pong A */
    float  *d_z_b;          /* [max_batch, latent_dim] ping-pong B */
    float  *d_actions;      /* [max_batch, max_horizon, action_dim] */
    float  *d_za;           /* [max_batch, latent_dim + action_dim] */
    __half *d_za_f16;       /* [max_batch, latent_dim + action_dim] (if fp16) */
    float  *d_raw_out;      /* [max_batch, latent_dim + 3] */
    __half *d_raw_out_f16;  /* [max_batch, latent_dim + 3] (if fp16) */
    float  *d_z_traj;       /* [max_batch, max_horizon, latent_dim] */
    float  *d_rewards;      /* [max_batch, max_horizon] */
    float  *d_sigmas;       /* [max_batch, max_horizon] */
    float  *d_dones;        /* [max_batch, max_horizon] */
    float  *d_cum_reward;   /* [max_batch] */
    float  *d_alive;        /* [max_batch] */

    /* Persistent pinned host staging buffers (allocated on load, freed on unload) */
    float  *h_z_init;       /* [max_batch, latent_dim] */
    float  *h_actions;      /* [max_batch, max_horizon, action_dim] */
    float  *h_z_final;      /* [max_batch, latent_dim] */
    float  *h_z_traj;       /* lazy [max_batch, max_horizon, latent_dim] */
    float  *h_rewards;      /* [max_batch, max_horizon] */
    float  *h_sigmas;       /* [max_batch, max_horizon] */
    float  *h_dones;        /* [max_batch, max_horizon] */
    float  *h_cum_reward;   /* [max_batch] */

    /* Cached transition input shape & tensor bindings */
    int     last_batch_size;
    int     last_in_dim;
    int     tr_addrs_bound;

    /* Cached CUDA Graphs (keyed by batch, horizon, has_cum, gamma) */
    struct GraphEntry {
        cudaGraphExec_t exec;
        int             batch;
        int             horizon;
        int             has_cum;
        uint32_t        gamma_bits;
    };
    GraphEntry graph_cache[8];
    int        graph_cache_next;
    int        graph_failed;
};

/* ============================================================================
 * 1. CUDA Kernels (Init, Pack [z_t, a_t], Unpack Step + Uncertainty/Done/Return)
 * ============================================================================ */

__device__ __forceinline__ float wm_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

__device__ __forceinline__ float wm_sigmoid(float x) {
    if (x >= 0.0f) {
        float e = expf(-x);
        return 1.0f / (1.0f + e);
    }
    float e = expf(x);
    return e / (1.0f + e);
}

__global__ void k_wm_init_rollout(
    float *__restrict__ d_cum_reward,
    float *__restrict__ d_alive,
    int                 batch_size
) {
    int b = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (b >= batch_size) return;
    d_cum_reward[b] = 0.0f;
    d_alive[b]      = 1.0f;
}

/* Pack z_cur [B, D] and actions[b, step, :] [B, H, A] into d_za [B, D + A]
 * (and optionally d_za_f16) in VRAM with zero host round-trips.
 */
__global__ void k_wm_pack_za(
    const float *__restrict__ d_z_cur,     /* [B, D] */
    const float *__restrict__ d_actions,   /* [B, H, A] */
    float       *__restrict__ d_za_f32,    /* [B, D + A] */
    __half      *__restrict__ d_za_f16,    /* optional [B, D + A] */
    int                       batch_size,
    int                       horizon,
    int                       step,
    int                       latent_dim,
    int                       action_dim
) {
    int in_dim = latent_dim + action_dim;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)batch_size * (size_t)in_dim;
    if (idx >= total) return;

    int b = (int)(idx / (size_t)in_dim);
    int j = (int)(idx - (size_t)b * (size_t)in_dim);

    float v;
    if (j < latent_dim) {
        v = d_z_cur[(size_t)b * (size_t)latent_dim + (size_t)j];
    } else {
        int a = j - latent_dim;
        size_t a_off = ((size_t)b * (size_t)horizon + (size_t)step) * (size_t)action_dim + (size_t)a;
        v = d_actions[a_off];
    }
    if (!(v == v)) v = 0.0f; /* NaN guard */

    d_za_f32[idx] = v;
    if (d_za_f16) {
        d_za_f16[idx] = __float2half(v);
    }
}

/* Unpack TRT transition output [B, D + 3] ->
 *   z_next [B, D] (residual or direct, clamped),
 *   z_traj [B, H, D] (optional),
 *   reward [B, H],
 *   uncertainty_sigma [B, H] (strictly >= 0 via softplus + clamp),
 *   done_prob [B, H] (strictly in [0, 1] via sigmoid),
 *   discounted cumulative return update in VRAM.
 */
__global__ void k_wm_unpack_step(
    const float  *__restrict__ d_raw_f32,     /* non-null if FP32 */
    const __half *__restrict__ d_raw_f16,     /* non-null if FP16 */
    const float  *__restrict__ d_z_cur,       /* [B, D] */
    float        *__restrict__ d_z_next,      /* [B, D] */
    float        *__restrict__ d_z_traj,      /* optional [B, H, D] */
    float        *__restrict__ d_rewards,     /* [B, H] */
    float        *__restrict__ d_sigmas,      /* [B, H] */
    float        *__restrict__ d_dones,       /* [B, H] */
    float        *__restrict__ d_cum_reward,  /* [B] */
    float        *__restrict__ d_alive,       /* [B] */
    int                        batch_size,
    int                        horizon,
    int                        step,
    int                        latent_dim,
    int                        residual_z,
    float                      discount,
    float                      sigma_min,
    float                      sigma_max,
    float                      latent_clip
) {
    int out_dim = latent_dim + 3;
    int b = (int)blockIdx.x;
    if (b >= batch_size) return;

    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    size_t raw_base = (size_t)b * (size_t)out_dim;
    size_t z_base   = (size_t)b * (size_t)latent_dim;
    size_t traj_base = ((size_t)b * (size_t)horizon + (size_t)step) * (size_t)latent_dim;

    for (int d = tid; d < latent_dim; d += bdim) {
        float raw_z = d_raw_f16
            ? __half2float(d_raw_f16[raw_base + (size_t)d])
            : d_raw_f32[raw_base + (size_t)d];
        if (!(raw_z == raw_z)) raw_z = 0.0f;

        float zn = residual_z ? (d_z_cur[z_base + (size_t)d] + raw_z) : raw_z;
        if (latent_clip > 0.0f) {
            zn = fminf(fmaxf(zn, -latent_clip), latent_clip);
        }
        d_z_next[z_base + (size_t)d] = zn;
        if (d_z_traj) {
            d_z_traj[traj_base + (size_t)d] = zn;
        }
    }

    if (tid == 0) {
        float raw_r = d_raw_f16
            ? __half2float(d_raw_f16[raw_base + (size_t)latent_dim + 0u])
            : d_raw_f32[raw_base + (size_t)latent_dim + 0u];
        float raw_s = d_raw_f16
            ? __half2float(d_raw_f16[raw_base + (size_t)latent_dim + 1u])
            : d_raw_f32[raw_base + (size_t)latent_dim + 1u];
        float raw_d = d_raw_f16
            ? __half2float(d_raw_f16[raw_base + (size_t)latent_dim + 2u])
            : d_raw_f32[raw_base + (size_t)latent_dim + 2u];

        if (!(raw_r == raw_r)) raw_r = 0.0f;
        if (!(raw_s == raw_s)) raw_s = 0.0f;
        if (!(raw_d == raw_d)) raw_d = 0.0f;

        float s_lo = fmaxf(sigma_min, 0.0f);
        float s_hi = (sigma_max > s_lo) ? sigma_max : (s_lo + 10.0f);
        float sigma = fminf(fmaxf(wm_softplus(raw_s), s_lo), s_hi);
        float done_p = fminf(fmaxf(wm_sigmoid(raw_d), 0.0f), 1.0f);

        size_t bh = (size_t)b * (size_t)horizon + (size_t)step;
        d_rewards[bh] = raw_r;
        d_sigmas[bh]  = sigma;
        d_dones[bh]   = done_p;

        float alive = d_alive[b];
        d_cum_reward[b] += discount * alive * raw_r;
        d_alive[b] = alive * (1.0f - done_p);
    }
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int wm_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *wm_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && wm_engine_has_tensor(eng, preferred) &&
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

static int wm_maybe_set_shape(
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

static inline int wm_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void wm_free_gpu(WmTrtCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_z_a)         { cudaFree(ctx->d_z_a);         ctx->d_z_a = nullptr; }
    if (ctx->d_z_b)         { cudaFree(ctx->d_z_b);         ctx->d_z_b = nullptr; }
    if (ctx->d_actions)     { cudaFree(ctx->d_actions);     ctx->d_actions = nullptr; }
    if (ctx->d_za)          { cudaFree(ctx->d_za);          ctx->d_za = nullptr; }
    if (ctx->d_za_f16)      { cudaFree(ctx->d_za_f16);      ctx->d_za_f16 = nullptr; }
    if (ctx->d_raw_out)     { cudaFree(ctx->d_raw_out);     ctx->d_raw_out = nullptr; }
    if (ctx->d_raw_out_f16) { cudaFree(ctx->d_raw_out_f16); ctx->d_raw_out_f16 = nullptr; }
    if (ctx->d_z_traj)      { cudaFree(ctx->d_z_traj);      ctx->d_z_traj = nullptr; }
    if (ctx->d_rewards)     { cudaFree(ctx->d_rewards);     ctx->d_rewards = nullptr; }
    if (ctx->d_sigmas)      { cudaFree(ctx->d_sigmas);      ctx->d_sigmas = nullptr; }
    if (ctx->d_dones)       { cudaFree(ctx->d_dones);       ctx->d_dones = nullptr; }
    if (ctx->d_cum_reward)  { cudaFree(ctx->d_cum_reward);  ctx->d_cum_reward = nullptr; }
    if (ctx->d_alive)       { cudaFree(ctx->d_alive);       ctx->d_alive = nullptr; }

    if (ctx->h_z_init)      { cudaFreeHost(ctx->h_z_init);      ctx->h_z_init = nullptr; }
    if (ctx->h_actions)     { cudaFreeHost(ctx->h_actions);     ctx->h_actions = nullptr; }
    if (ctx->h_z_final)     { cudaFreeHost(ctx->h_z_final);     ctx->h_z_final = nullptr; }
    if (ctx->h_z_traj)      { cudaFreeHost(ctx->h_z_traj);      ctx->h_z_traj = nullptr; }
    if (ctx->h_rewards)     { cudaFreeHost(ctx->h_rewards);     ctx->h_rewards = nullptr; }
    if (ctx->h_sigmas)      { cudaFreeHost(ctx->h_sigmas);      ctx->h_sigmas = nullptr; }
    if (ctx->h_dones)       { cudaFreeHost(ctx->h_dones);       ctx->h_dones = nullptr; }
    if (ctx->h_cum_reward)  { cudaFreeHost(ctx->h_cum_reward);  ctx->h_cum_reward = nullptr; }

    for (int gi = 0; gi < 8; gi++) {
        if (ctx->graph_cache[gi].exec) {
            cudaGraphExecDestroy(ctx->graph_cache[gi].exec);
            ctx->graph_cache[gi].exec = nullptr;
        }
        ctx->graph_cache[gi].batch = 0;
        ctx->graph_cache[gi].horizon = 0;
        ctx->graph_cache[gi].has_cum = 0;
        ctx->graph_cache[gi].gamma_bits = 0;
    }
    ctx->graph_cache_next = 0;
    ctx->graph_failed = 0;

    ctx->last_batch_size = 0;
    ctx->last_in_dim = 0;
    ctx->tr_addrs_bound = 0;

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

static int wm_load_gpu(WmTrtCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    int least_prio = 0, greatest_prio = 0;
    cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio);
    if (cudaStreamCreateWithPriority(&ctx->stream, cudaStreamNonBlocking, greatest_prio) != cudaSuccess) {
        if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
            return -3;
        }
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_wm_trt_logger);
    if (!ctx->runtime) {
        wm_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: optional latent observation encoder */
    ctx->has_encoder = 0;
    if (ctx->hdr.encoder_size > 0) {
        ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.encoder_offset, (size_t)ctx->hdr.encoder_size
        );
        if (!ctx->enc_engine) { wm_free_gpu(ctx); return -5; }
        ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
        if (!ctx->enc_ctx) { wm_free_gpu(ctx); return -6; }
        ctx->has_encoder = 1;
    }

    /* Engine 1: required batched dynamics transition engine */
    ctx->tr_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.transition_offset, (size_t)ctx->hdr.transition_size
    );
    if (!ctx->tr_engine) { wm_free_gpu(ctx); return -7; }
    ctx->tr_ctx = ctx->tr_engine->createExecutionContext();
    if (!ctx->tr_ctx) { wm_free_gpu(ctx); return -8; }

    ctx->tr_in_name  = wm_find_io_tensor(ctx->tr_engine, nvinfer1::TensorIOMode::kINPUT, "za");
    ctx->tr_out_name = wm_find_io_tensor(ctx->tr_engine, nvinfer1::TensorIOMode::kOUTPUT, "transition_out");
    if (!ctx->tr_in_name || !ctx->tr_out_name) { wm_free_gpu(ctx); return -9; }

    ctx->tr_is_fp16     = (ctx->tr_engine->getTensorDataType(ctx->tr_in_name)  == nvinfer1::DataType::kHALF) ? 1 : 0;
    ctx->tr_out_is_fp16 = (ctx->tr_engine->getTensorDataType(ctx->tr_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t B = (size_t)ctx->hdr.max_batch;
    size_t D = (size_t)ctx->hdr.latent_dim;
    size_t A = (size_t)ctx->hdr.action_dim;
    size_t H = (size_t)ctx->hdr.max_horizon;
    size_t in_dim  = D + A;
    size_t out_dim = D + 3u;

    size_t bd_f32    = B * D * sizeof(float);
    size_t bha_f32   = B * H * A * sizeof(float);
    size_t bin_f32   = B * in_dim * sizeof(float);
    size_t bin_f16   = B * in_dim * sizeof(__half);
    size_t bout_f32  = B * out_dim * sizeof(float);
    size_t bout_f16  = B * out_dim * sizeof(__half);
    size_t bhd_f32   = B * H * D * sizeof(float);
    size_t bh_f32    = B * H * sizeof(float);
    size_t b_f32     = B * sizeof(float);

    if (cudaMalloc(&ctx->d_z_a, bd_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_z_b, bd_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_actions, bha_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_za, bin_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_raw_out, bout_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_z_traj, bhd_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_rewards, bh_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_sigmas, bh_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_dones, bh_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_cum_reward, b_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_alive, b_f32) != cudaSuccess) {
        wm_free_gpu(ctx);
        return -10;
    }

    size_t scratch = 2u * bd_f32 + bha_f32 + bin_f32 + bout_f32 + bhd_f32 + 3u * bh_f32 + 2u * b_f32;

    if (ctx->tr_is_fp16) {
        if (cudaMalloc(&ctx->d_za_f16, bin_f16) != cudaSuccess) {
            wm_free_gpu(ctx);
            return -11;
        }
        scratch += bin_f16;
    }
    if (ctx->tr_out_is_fp16) {
        if (cudaMalloc(&ctx->d_raw_out_f16, bout_f16) != cudaSuccess) {
            wm_free_gpu(ctx);
            return -12;
        }
        scratch += bout_f16;
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->enc_engine ? (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.encoder_size : 0u)
               + (size_t)ctx->tr_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.transition_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;

    if (cudaHostAlloc(&ctx->h_z_init, bd_f32, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&ctx->h_actions, bha_f32, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&ctx->h_z_final, bd_f32, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&ctx->h_rewards, bh_f32, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&ctx->h_sigmas, bh_f32, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&ctx->h_dones, bh_f32, cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&ctx->h_cum_reward, b_f32, cudaHostAllocDefault) != cudaSuccess) {
        wm_free_gpu(ctx);
        return -13;
    }
    ctx->last_batch_size = 0;
    ctx->last_in_dim = 0;
    ctx->tr_addrs_bound = 0;

    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_wm_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwwmHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwwmHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwwmHeaderV1));
    if (hdr.magic != AWWM_MAGIC ||
        (hdr.version != AWWM_VERSION && hdr.version != AWWM_VERSION_V2) ||
        hdr.transition_size == 0 ||
        hdr.transition_offset + hdr.transition_size > fsz ||
        (hdr.encoder_size > 0 && hdr.encoder_offset + hdr.encoder_size > fsz) ||
        (hdr.version >= AWWM_VERSION_V2 && hdr.macro_transition_size > 0 &&
         hdr.macro_transition_offset + hdr.macro_transition_size > fsz) ||
        hdr.max_batch == 0 || hdr.latent_dim == 0 ||
        hdr.action_dim == 0 || hdr.max_horizon == 0) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    WmTrtCtx *ctx = (WmTrtCtx *)calloc(1, sizeof(WmTrtCtx));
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

    if (wm_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_wm_reload(void *handle) {
    if (!handle) return -1;
    return wm_load_gpu((WmTrtCtx *)handle);
}

extern "C" int awzeal_wm_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((WmTrtCtx *)handle)->loaded;
}

extern "C" size_t awzeal_wm_vram_bytes(void *handle) {
    if (!handle) return 0;
    WmTrtCtx *ctx = (WmTrtCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_wm_get_dims(
    void  *handle,
    int   *out_max_batch,
    int   *out_latent_dim,
    int   *out_action_dim,
    int   *out_max_horizon,
    int   *out_arch_flags,
    float *out_gamma
) {
    if (!handle) return -1;
    WmTrtCtx *ctx = (WmTrtCtx *)handle;
    if (out_max_batch)   *out_max_batch   = (int)ctx->hdr.max_batch;
    if (out_latent_dim)  *out_latent_dim  = (int)ctx->hdr.latent_dim;
    if (out_action_dim)  *out_action_dim  = (int)ctx->hdr.action_dim;
    if (out_max_horizon) *out_max_horizon = (int)ctx->hdr.max_horizon;
    if (out_arch_flags)  *out_arch_flags  = (int)ctx->hdr.arch_flags;
    if (out_gamma)       *out_gamma       = (ctx->hdr.gamma > 0.0f && ctx->hdr.gamma <= 1.0f) ? ctx->hdr.gamma : 0.99f;
    return 0;
}

extern "C" void awzeal_wm_unload(void *handle) {
    if (!handle) return;
    wm_free_gpu((WmTrtCtx *)handle);
}

extern "C" void awzeal_wm_close(void *handle) {
    if (!handle) return;
    WmTrtCtx *ctx = (WmTrtCtx *)handle;
    wm_free_gpu(ctx);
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

/* Multi-step batched latent rollout in VRAM with ZERO host round-trips between steps.
 *   z_init:         [B, D]
 *   actions:        [B, H, A]
 *   out_z_final:    [B, D]          (required)
 *   out_z_traj:     [B, H, D]       (optional, may be NULL)
 *   out_rewards:    [B, H]          (required)
 *   out_sigmas:     [B, H]          (required, strictly >= 0)
 *   out_dones:      [B, H]          (required, strictly in [0, 1])
 *   out_cum_reward: [B]             (optional, may be NULL)
 */
extern "C" int awzeal_wm_rollout(
    void        *handle,
    const float *z_init,
    const float *actions,
    int          batch_size,
    int          horizon,
    float        gamma,
    int         *preempt_flag,
    float       *out_z_final,
    float       *out_z_traj,
    float       *out_rewards,
    float       *out_sigmas,
    float       *out_dones,
    float       *out_cum_reward
) {
    if (!handle || !z_init || !actions || !out_z_final || !out_rewards || !out_sigmas || !out_dones) {
        return -1;
    }
    WmTrtCtx *ctx = (WmTrtCtx *)handle;
    if (!ctx->loaded) {
        if (wm_load_gpu(ctx) != 0) return -2;
    }

    int B_max = (int)ctx->hdr.max_batch;
    int D     = (int)ctx->hdr.latent_dim;
    int A     = (int)ctx->hdr.action_dim;
    int H_max = (int)ctx->hdr.max_horizon;

    if (batch_size <= 0 || batch_size > B_max || horizon <= 0 || horizon > H_max) {
        return -3;
    }
    if (wm_check_preempt(preempt_flag)) {
        return AWZEAL_WM_ERR_PREEMPTED;
    }
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != ctx->device_id) {
        if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;
    }

    float eff_gamma = (gamma > 0.0f && gamma <= 1.0f)
                          ? gamma
                          : ((ctx->hdr.gamma > 0.0f && ctx->hdr.gamma <= 1.0f) ? ctx->hdr.gamma : 0.99f);
    float sigma_min   = (ctx->hdr.sigma_min >= 0.0f) ? ctx->hdr.sigma_min : 1e-4f;
    float sigma_max   = (ctx->hdr.sigma_max > sigma_min) ? ctx->hdr.sigma_max : 10.0f;
    float latent_clip = ctx->hdr.latent_clip;
    int   residual_z  = (ctx->hdr.flags & AWWM_FLAG_RESIDUAL_Z) ? 1 : 0;

    size_t bd_bytes  = (size_t)batch_size * (size_t)D * sizeof(float);
    size_t bha_bytes = (size_t)batch_size * (size_t)horizon * (size_t)A * sizeof(float);
    size_t bh_bytes  = (size_t)batch_size * (size_t)horizon * sizeof(float);
    size_t bhd_bytes = (size_t)batch_size * (size_t)horizon * (size_t)D * sizeof(float);

    if (out_z_traj && !ctx->h_z_traj) {
        size_t max_bhd = (size_t)B_max * (size_t)H_max * (size_t)D * sizeof(float);
        if (cudaHostAlloc(&ctx->h_z_traj, max_bhd, cudaHostAllocDefault) != cudaSuccess) {
            return -9;
        }
    }

    memcpy(ctx->h_z_init, z_init, bd_bytes);
    memcpy(ctx->h_actions, actions, bha_bytes);

    int in_dim = D + A;
    int shape_changed = (ctx->last_batch_size != batch_size || ctx->last_in_dim != in_dim) ? 1 : 0;
    int has_cum = (out_cum_reward != nullptr) ? 1 : 0;
    uint32_t gamma_bits = 0;
    memcpy(&gamma_bits, &eff_gamma, sizeof(uint32_t));

    cudaGraphExec_t cached_exec = nullptr;
    if (!out_z_traj) {
        for (int gi = 0; gi < 8; gi++) {
            if (ctx->graph_cache[gi].exec &&
                ctx->graph_cache[gi].batch == batch_size &&
                ctx->graph_cache[gi].horizon == horizon &&
                ctx->graph_cache[gi].has_cum == has_cum &&
                ctx->graph_cache[gi].gamma_bits == gamma_bits) {
                cached_exec = ctx->graph_cache[gi].exec;
                break;
            }
        }
    }

    if (cached_exec) {
        if (cudaGraphLaunch(cached_exec, ctx->stream) != cudaSuccess ||
            cudaStreamSynchronize(ctx->stream) != cudaSuccess ||
            cudaGetLastError() != cudaSuccess) {
            return -11;
        }
        memcpy(out_z_final, ctx->h_z_final, bd_bytes);
        memcpy(out_rewards, ctx->h_rewards, bh_bytes);
        memcpy(out_sigmas, ctx->h_sigmas, bh_bytes);
        memcpy(out_dones, ctx->h_dones, bh_bytes);
        if (out_cum_reward) {
            memcpy(out_cum_reward, ctx->h_cum_reward, (size_t)batch_size * sizeof(float));
        }
        if (wm_check_preempt(preempt_flag)) {
            return AWZEAL_WM_ERR_PREEMPTED;
        }
        return 0;
    }

    if (shape_changed) {
        nvinfer1::Dims in_dims{2, {(int64_t)batch_size, (int64_t)in_dim}};
        if (!wm_maybe_set_shape(ctx->tr_engine, ctx->tr_ctx, ctx->tr_in_name, in_dims)) {
            return -6;
        }
        ctx->last_batch_size = batch_size;
        ctx->last_in_dim = in_dim;
    }

    if (!ctx->tr_addrs_bound) {
        void *tr_in_ptr  = ctx->tr_is_fp16     ? (void *)ctx->d_za_f16      : (void *)ctx->d_za;
        void *tr_out_ptr = ctx->tr_out_is_fp16 ? (void *)ctx->d_raw_out_f16 : (void *)ctx->d_raw_out;
        ctx->tr_ctx->setTensorAddress(ctx->tr_in_name, tr_in_ptr);
        ctx->tr_ctx->setTensorAddress(ctx->tr_out_name, tr_out_ptr);
        ctx->tr_addrs_bound = 1;
    }

    int b_blocks = (batch_size + 255) / 256;
    int pack_threads = 256;
    int pack_blocks  = (int)(((size_t)batch_size * (size_t)in_dim + 255u) / 256u);
    int unpack_threads = (D <= 64) ? 64 : ((D <= 128) ? 128 : 256);

    /* If shape was already initialized by a prior uncaptured run and no trajectory requested, capture & launch in 1 graph */
    if (!shape_changed && !out_z_traj && !ctx->graph_failed) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            bool cap_ok = true;
            if (cudaMemcpyAsync(ctx->d_z_a, ctx->h_z_init, bd_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
                cudaMemcpyAsync(ctx->d_actions, ctx->h_actions, bha_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                cap_ok = false;
            }
            if (cap_ok) {
                k_wm_init_rollout<<<b_blocks, 256, 0, ctx->stream>>>(
                    ctx->d_cum_reward, ctx->d_alive, batch_size
                );
                float *g_cur  = ctx->d_z_a;
                float *g_next = ctx->d_z_b;
                float  g_disc = 1.0f;
                for (int step = 0; step < horizon; step++) {
                    k_wm_pack_za<<<pack_blocks, pack_threads, 0, ctx->stream>>>(
                        g_cur,
                        ctx->d_actions,
                        ctx->d_za,
                        ctx->tr_is_fp16 ? ctx->d_za_f16 : nullptr,
                        batch_size,
                        horizon,
                        step,
                        D,
                        A
                    );
                    if (!ctx->tr_ctx->enqueueV3(ctx->stream)) {
                        cap_ok = false;
                        break;
                    }
                    k_wm_unpack_step<<<batch_size, unpack_threads, 0, ctx->stream>>>(
                        ctx->tr_out_is_fp16 ? nullptr : ctx->d_raw_out,
                        ctx->tr_out_is_fp16 ? ctx->d_raw_out_f16 : nullptr,
                        g_cur,
                        g_next,
                        nullptr,
                        ctx->d_rewards,
                        ctx->d_sigmas,
                        ctx->d_dones,
                        ctx->d_cum_reward,
                        ctx->d_alive,
                        batch_size,
                        horizon,
                        step,
                        D,
                        residual_z,
                        g_disc,
                        sigma_min,
                        sigma_max,
                        latent_clip
                    );
                    float *tmp = g_cur;
                    g_cur  = g_next;
                    g_next = tmp;
                    g_disc *= eff_gamma;
                }
                if (cap_ok) {
                    if (cudaMemcpyAsync(ctx->h_z_final, g_cur, bd_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
                        cudaMemcpyAsync(ctx->h_rewards, ctx->d_rewards, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
                        cudaMemcpyAsync(ctx->h_sigmas, ctx->d_sigmas, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
                        cudaMemcpyAsync(ctx->h_dones, ctx->d_dones, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
                        cap_ok = false;
                    }
                    if (cap_ok && out_cum_reward) {
                        if (cudaMemcpyAsync(ctx->h_cum_reward, ctx->d_cum_reward, (size_t)batch_size * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
                            cap_ok = false;
                        }
                    }
                }
            }
            cudaGraphExec_t new_exec = nullptr;
            if (cudaStreamEndCapture(ctx->stream, &graph) == cudaSuccess && graph != nullptr) {
                if (cap_ok && cudaGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                    int slot = ctx->graph_cache_next % 8;
                    ctx->graph_cache_next++;
                    if (ctx->graph_cache[slot].exec) {
                        cudaGraphExecDestroy(ctx->graph_cache[slot].exec);
                    }
                    ctx->graph_cache[slot].exec = new_exec;
                    ctx->graph_cache[slot].batch = batch_size;
                    ctx->graph_cache[slot].horizon = horizon;
                    ctx->graph_cache[slot].has_cum = has_cum;
                    ctx->graph_cache[slot].gamma_bits = gamma_bits;
                    cudaGraphDestroy(graph);
                    if (cudaGraphLaunch(new_exec, ctx->stream) != cudaSuccess ||
                        cudaStreamSynchronize(ctx->stream) != cudaSuccess ||
                        cudaGetLastError() != cudaSuccess) {
                        return -11;
                    }
                    memcpy(out_z_final, ctx->h_z_final, bd_bytes);
                    memcpy(out_rewards, ctx->h_rewards, bh_bytes);
                    memcpy(out_sigmas, ctx->h_sigmas, bh_bytes);
                    memcpy(out_dones, ctx->h_dones, bh_bytes);
                    if (out_cum_reward) {
                        memcpy(out_cum_reward, ctx->h_cum_reward, (size_t)batch_size * sizeof(float));
                    }
                    if (wm_check_preempt(preempt_flag)) {
                        return AWZEAL_WM_ERR_PREEMPTED;
                    }
                    return 0;
                }
                cudaGraphDestroy(graph);
            }
            ctx->graph_failed = 1;
        } else {
            ctx->graph_failed = 1;
        }
    }

    if (cudaMemcpyAsync(ctx->d_z_a, ctx->h_z_init, bd_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_actions, ctx->h_actions, bha_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    k_wm_init_rollout<<<b_blocks, 256, 0, ctx->stream>>>(
        ctx->d_cum_reward, ctx->d_alive, batch_size
    );

    float *d_z_cur  = ctx->d_z_a;
    float *d_z_next = ctx->d_z_b;
    float  discount = 1.0f;

    for (int step = 0; step < horizon; step++) {
        if (wm_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_WM_ERR_PREEMPTED;
        }

        /* 1. Pack [z_t, a_t] in VRAM */
        k_wm_pack_za<<<pack_blocks, pack_threads, 0, ctx->stream>>>(
            d_z_cur,
            ctx->d_actions,
            ctx->d_za,
            ctx->tr_is_fp16 ? ctx->d_za_f16 : nullptr,
            batch_size,
            horizon,
            step,
            D,
            A
        );

        /* 2. Batched TRT 10.13 transition enqueue */
        if (!ctx->tr_ctx->enqueueV3(ctx->stream)) {
            return -7;
        }

        /* 3. Unpack (z_{t+1}, reward, sigma >= 0, done_prob in [0,1]) in VRAM */
        k_wm_unpack_step<<<batch_size, unpack_threads, 0, ctx->stream>>>(
            ctx->tr_out_is_fp16 ? nullptr : ctx->d_raw_out,
            ctx->tr_out_is_fp16 ? ctx->d_raw_out_f16 : nullptr,
            d_z_cur,
            d_z_next,
            out_z_traj ? ctx->d_z_traj : nullptr,
            ctx->d_rewards,
            ctx->d_sigmas,
            ctx->d_dones,
            ctx->d_cum_reward,
            ctx->d_alive,
            batch_size,
            horizon,
            step,
            D,
            residual_z,
            discount,
            sigma_min,
            sigma_max,
            latent_clip
        );

        /* Ping-pong latent buffers in VRAM (zero copy) */
        float *tmp = d_z_cur;
        d_z_cur  = d_z_next;
        d_z_next = tmp;
        discount *= eff_gamma;
    }

    /* D2H async copies via pinned host staging */
    if (cudaMemcpyAsync(ctx->h_z_final, d_z_cur, bd_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->h_rewards, ctx->d_rewards, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->h_sigmas, ctx->d_sigmas, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->h_dones, ctx->d_dones, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -8;
    }
    if (out_z_traj) {
        if (cudaMemcpyAsync(ctx->h_z_traj, ctx->d_z_traj, bhd_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -9;
        }
    }
    if (out_cum_reward) {
        if (cudaMemcpyAsync(ctx->h_cum_reward, ctx->d_cum_reward, (size_t)batch_size * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -10;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -11;
    }
    memcpy(out_z_final, ctx->h_z_final, bd_bytes);
    memcpy(out_rewards, ctx->h_rewards, bh_bytes);
    memcpy(out_sigmas, ctx->h_sigmas, bh_bytes);
    memcpy(out_dones, ctx->h_dones, bh_bytes);
    if (out_z_traj) {
        memcpy(out_z_traj, ctx->h_z_traj, bhd_bytes);
    }
    if (out_cum_reward) {
        memcpy(out_cum_reward, ctx->h_cum_reward, (size_t)batch_size * sizeof(float));
    }

    /* Pre-capture H=1 graph right after first uncaptured shape run so next H=1 call launches cleanly */
    if (shape_changed && horizon == 1 && !out_z_traj && !ctx->graph_failed) {
        cudaGraph_t graph = nullptr;
        if (cudaStreamBeginCapture(ctx->stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess) {
            bool cap_ok = true;
            if (cudaMemcpyAsync(ctx->d_z_a, ctx->h_z_init, bd_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
                cudaMemcpyAsync(ctx->d_actions, ctx->h_actions, bha_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                cap_ok = false;
            }
            if (cap_ok) {
                k_wm_init_rollout<<<b_blocks, 256, 0, ctx->stream>>>(ctx->d_cum_reward, ctx->d_alive, batch_size);
                k_wm_pack_za<<<pack_blocks, pack_threads, 0, ctx->stream>>>(
                    ctx->d_z_a, ctx->d_actions, ctx->d_za, ctx->tr_is_fp16 ? ctx->d_za_f16 : nullptr,
                    batch_size, 1, 0, D, A);
                if (!ctx->tr_ctx->enqueueV3(ctx->stream)) cap_ok = false;
            }
            if (cap_ok) {
                k_wm_unpack_step<<<batch_size, unpack_threads, 0, ctx->stream>>>(
                    ctx->tr_out_is_fp16 ? nullptr : ctx->d_raw_out,
                    ctx->tr_out_is_fp16 ? ctx->d_raw_out_f16 : nullptr,
                    ctx->d_z_a, ctx->d_z_b, nullptr,
                    ctx->d_rewards, ctx->d_sigmas, ctx->d_dones, ctx->d_cum_reward, ctx->d_alive,
                    batch_size, 1, 0, D, residual_z, 1.0f, sigma_min, sigma_max, latent_clip);
                if (cudaMemcpyAsync(ctx->h_z_final, ctx->d_z_b, bd_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ctx->h_rewards, ctx->d_rewards, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ctx->h_sigmas, ctx->d_sigmas, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ctx->h_dones, ctx->d_dones, bh_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
                    cap_ok = false;
                }
                if (cap_ok && out_cum_reward) {
                    if (cudaMemcpyAsync(ctx->h_cum_reward, ctx->d_cum_reward, (size_t)batch_size * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
                        cap_ok = false;
                    }
                }
            }
            cudaGraphExec_t new_exec = nullptr;
            if (cudaStreamEndCapture(ctx->stream, &graph) == cudaSuccess && graph != nullptr) {
                if (cap_ok && cudaGraphInstantiate(&new_exec, graph, nullptr, nullptr, 0) == cudaSuccess) {
                    cudaGraphUpload(new_exec, ctx->stream);
                    cudaGraphLaunch(new_exec, ctx->stream);
                    cudaStreamSynchronize(ctx->stream);
                    int slot = ctx->graph_cache_next % 8;
                    ctx->graph_cache_next++;
                    ctx->graph_cache[slot].exec = new_exec;
                    ctx->graph_cache[slot].batch = batch_size;
                    ctx->graph_cache[slot].horizon = 1;
                    ctx->graph_cache[slot].has_cum = has_cum;
                    ctx->graph_cache[slot].gamma_bits = gamma_bits;
                } else {
                    ctx->graph_failed = 1;
                }
                cudaGraphDestroy(graph);
            } else {
                ctx->graph_failed = 1;
            }
        } else {
            ctx->graph_failed = 1;
        }
    }

    if (wm_check_preempt(preempt_flag)) {
        return AWZEAL_WM_ERR_PREEMPTED;
    }
    return 0;
}

/* Single-step batched transition convenience wrapper (horizon = 1). */
extern "C" int awzeal_wm_step(
    void        *handle,
    const float *z_t,
    const float *a_t,
    int          batch_size,
    int         *preempt_flag,
    float       *out_z_next,
    float       *out_reward,
    float       *out_sigma,
    float       *out_done_prob
) {
    return awzeal_wm_rollout(
        handle,
        z_t,
        a_t,
        batch_size,
        1,
        0.0f,
        preempt_flag,
        out_z_next,
        nullptr,
        out_reward,
        out_sigma,
        out_done_prob,
        nullptr
    );
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWWM Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t wm_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void wm_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((wm_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(wm_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t wm_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_wm_build_selftest_plan(
    const char *out_path,
    int         max_batch,
    int         latent_dim,
    int         action_dim,
    int         max_horizon,
    int         arch_flags,
    int         fp16
) {
    if (!out_path || max_batch <= 0 || latent_dim <= 0 || action_dim <= 0 || max_horizon <= 0) {
        return -1;
    }

    uint64_t rng_state = 2026120401ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_wm_trt_logger);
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

    const int in_dim  = latent_dim + action_dim;
    const int hidden  = 128;
    const int out_dim = latent_dim + 3; /* [delta_z (D), reward (1), raw_sigma (1), raw_done (1)] */

    /* Input: za [B_dyn, D + A] */
    auto *za = net->addInput("za", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {-1, in_dim}});
    auto *prof = builder->createOptimizationProfile();
    int opt_b = (max_batch >= 256) ? 256 : max_batch;
    if (opt_b < 1) opt_b = 1;
    prof->setDimensions("za", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{2, {1, in_dim}});
    prof->setDimensions("za", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{2, {opt_b, in_dim}});
    prof->setDimensions("za", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{2, {max_batch, in_dim}});
    cfg->addOptimizationProfile(prof);

    /* 2-layer nonlinear dynamics MLP + linear skip:
     *   h = Tanh(za @ W1 + b1)
     *   out = h @ W2 + za @ W_skip + b2
     */
    std::vector<float> w1((size_t)in_dim * (size_t)hidden);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> w2((size_t)hidden * (size_t)out_dim);
    std::vector<float> b2((size_t)out_dim, 0.0f);
    std::vector<float> w_skip((size_t)in_dim * (size_t)out_dim, 0.0f);

    wm_fill_normal(w1, 0.65f / sqrtf((float)in_dim), &rng_state);
    wm_fill_normal(w2, 0.12f / sqrtf((float)hidden), &rng_state);

    /* Slight dissipative contraction on z_t and direct action coupling into delta_z */
    for (int d = 0; d < latent_dim; d++) {
        w_skip[(size_t)d * (size_t)out_dim + (size_t)d] = -0.05f;
    }
    for (int a = 0; a < action_dim; a++) {
        int dst_d = a % latent_dim;
        w_skip[(size_t)(latent_dim + a) * (size_t)out_dim + (size_t)dst_d] = 0.25f;
        /* Action norm slightly influences reward & uncertainty */
        w_skip[(size_t)(latent_dim + a) * (size_t)out_dim + (size_t)(latent_dim + 0)] = 0.15f;
        w_skip[(size_t)(latent_dim + a) * (size_t)out_dim + (size_t)(latent_dim + 1)] = 0.08f;
    }

    /* Calibrated head biases */
    b2[(size_t)(latent_dim + 0)] =  0.10f; /* reward baseline */
    b2[(size_t)(latent_dim + 1)] = -1.50f; /* raw_sigma -> softplus(-1.5) ~= 0.201 */
    b2[(size_t)(latent_dim + 2)] = -2.50f; /* raw_done  -> sigmoid(-2.5)  ~= 0.076 */

    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{2, {in_dim, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_b1 = net->addConstant(
        nvinfer1::Dims{2, {1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
    );
    auto *c_w2 = net->addConstant(
        nvinfer1::Dims{2, {hidden, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w2.data(), (int64_t)w2.size()}
    );
    auto *c_b2 = net->addConstant(
        nvinfer1::Dims{2, {1, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b2.data(), (int64_t)b2.size()}
    );
    auto *c_ws = net->addConstant(
        nvinfer1::Dims{2, {in_dim, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_skip.data(), (int64_t)w_skip.size()}
    );

    auto *mm1  = net->addMatrixMultiply(*za, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1 = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1 = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kTANH);
    auto *mm2  = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w2->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *skip = net->addMatrixMultiply(*za, nvinfer1::MatrixOperation::kNONE, *c_ws->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *comb = net->addElementWise(*mm2->getOutput(0), *skip->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *out  = net->addElementWise(*comb->getOutput(0), *c_b2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    out->getOutput(0)->setName("transition_out");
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

    /* Pack AWWM v1 bundle */
    size_t tr_off   = wm_align128(sizeof(AwwmHeaderV1));
    size_t total_sz = tr_off + tr_blob.size();

    AwwmHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = AWWM_MAGIC;
    hdr.version           = AWWM_VERSION;
    hdr.encoder_offset    = 0;
    hdr.encoder_size      = 0;
    hdr.transition_offset = tr_off;
    hdr.transition_size   = tr_blob.size();
    hdr.max_batch         = (uint32_t)max_batch;
    hdr.latent_dim        = (uint32_t)latent_dim;
    hdr.action_dim        = (uint32_t)action_dim;
    hdr.max_horizon       = (uint32_t)max_horizon;
    hdr.arch_flags        = (uint32_t)(arch_flags >= 0 ? arch_flags : 0);
    hdr.flags             = (fp16 ? AWWM_FLAG_FP16 : 0u) | AWWM_FLAG_RESIDUAL_Z;
    hdr.gamma             = 0.99f;
    hdr.sigma_min         = 1e-4f;
    hdr.sigma_max         = 10.0f;
    hdr.latent_clip       = 10.0f;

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
