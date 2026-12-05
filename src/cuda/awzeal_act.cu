/* awzeal_act.cu -- Plane 1 Native TensorRT 10.13 + CUDA Motor / Control
 * Policy-Out Kernel (Action-Chunking / Diffusion Policy VLA Motor Head)
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWAT" v1 — "AWAC" is reserved by ACE-Step):
 *   128-byte header (magic="AWAT", version=1, optional obs/vision encoder +
 *                    required action-chunk decoder engine offset/size pairs,
 *                    proprio/vision/fused/chunk/action geometry, control Hz,
 *                    and default safety position/velocity/torque limits)
 *   + Engine 0: encoder (optional vision/observation encoder)
 *   + Engine 1: decoder (action-chunk / diffusion policy decoder
 *                        [1, fused_dim] -> [1, chunk_len, action_dim])
 *
 * Pipeline in VRAM (ZERO host round-trips between fuse, TRT decoder & safety clamp):
 *   1. H2D copy proprio [proprio_dim] + vision [vision_dim] (+ optional prev_action / limits)
 *   2. CUDA k_act_fuse_proprio_vision -> RMS-normalized FiLM-gated proprio+vision
 *      fusion into d_fused [1, fused_dim] (FP32 / FP16)
 *   3. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   4. (Optional) TRT encoder(d_fused) -> d_enc_out
 *      Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   5. TRT action-chunk decoder(d_fused or d_enc_out) -> d_raw_chunk [1, K, D]
 *   6. CUDA k_act_safety_clamp -> causal per-joint position, velocity (|da/dt|),
 *      and torque/acceleration (|dv/dt|) clamp at control_hz (50-100 Hz) in VRAM
 *   7. D2H copy safe trajectory [chunk_len, action_dim] + safety telemetry
 *
 * Supported control domains:
 *   - AWAT_DOMAIN_MUJOCO     (1): MuJoCo / sim2real robotics manipulation & locomotion
 *   - AWAT_DOMAIN_PS5_BRIDGE (2): ps5-bridge continuous game control (sticks/triggers)
 *   - AWAT_DOMAIN_HUMANOID   (3): whole-body humanoid / dexterous hand control
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_act.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_act.so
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

#define AWAT_MAGIC 0x54415741u /* "AWAT" little-endian */
#define AWAT_VERSION 1u
#define AWZEAL_ACT_ERR_PREEMPTED (-100)

#define AWAT_DOMAIN_GENERIC    0u
#define AWAT_DOMAIN_MUJOCO     1u
#define AWAT_DOMAIN_PS5_BRIDGE 2u
#define AWAT_DOMAIN_HUMANOID   3u

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWAT v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealActTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_act TRT ERR] %s\n", msg);
        }
    }
};

static AwzealActTrtLogger g_act_trt_logger;

struct AwatHeaderV1 {
    uint32_t magic;          /* 0x54415741 ("AWAT") */
    uint32_t version;        /* 1 */
    uint64_t encoder_offset; /* Engine 0: optional obs/vision encoder */
    uint64_t encoder_size;
    uint64_t decoder_offset; /* Engine 1: required action-chunk decoder */
    uint64_t decoder_size;
    uint32_t proprio_dim;    /* Proprioception state dim (e.g. 14) */
    uint32_t vision_dim;     /* Vision embedding dim (e.g. 128) */
    uint32_t fused_dim;      /* Fused observation dim fed to TRT (e.g. 128) */
    uint32_t chunk_len;      /* Action chunk horizon K (e.g. 16) */
    uint32_t action_dim;     /* Action DoF D (e.g. 7 or 12) */
    uint32_t domain_flags;   /* AWAT_DOMAIN_* */
    uint32_t flags;          /* bit 0: fp16 */
    float    control_hz;     /* Nominal control loop rate (50-100 Hz) */
    float    max_action;     /* Default symmetric position/action bound */
    float    max_velocity;   /* Default max |da/dt| (units/sec) */
    float    max_torque;     /* Default max |dv/dt| torque/accel bound (units/sec^2) */
    uint8_t  reserved[44];
};

static_assert(sizeof(AwatHeaderV1) == 128, "AwatHeaderV1 must be 128 bytes");

struct ActCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwatHeaderV1 hdr;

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

    /* GPU scratch buffers (allocated once on load, freed on unload -> 0 MiB) */
    float   *d_proprio;       /* [proprio_dim] */
    float   *d_vision;        /* [vision_dim] */
    float   *d_fused;         /* [fused_dim] */
    __half  *d_fused_f16;     /* [fused_dim] (if fp16) */
    float   *d_enc_out;       /* [fused_dim] (if has_encoder) */
    __half  *d_enc_out_f16;   /* [fused_dim] (if has_encoder && fp16) */
    float   *d_raw_chunk;     /* [chunk_len, action_dim] */
    __half  *d_raw_chunk_f16; /* [chunk_len, action_dim] (if fp16) */
    float   *d_safe_chunk;    /* [chunk_len, action_dim] */
    float   *d_prev_action;   /* [action_dim] */
    float   *d_prev_vel;      /* [action_dim] */
    float   *d_action_min;    /* [action_dim] */
    float   *d_action_max;    /* [action_dim] */
    float   *d_max_vel_lim;   /* [action_dim] */
    float   *d_max_torque_lim;/* [action_dim] */
    int32_t *d_clamp_counts;  /* [action_dim] */
    float   *d_max_vel_out;   /* [action_dim] */
    float   *d_max_torque_out;/* [action_dim] */
};

/* ============================================================================
 * 1. CUDA Kernels (Proprio+Vision Feature Fuse & Safety Velocity/Torque Clamp)
 * ============================================================================ */

/* Fuse proprioception [proprio_dim] and vision embedding [vision_dim] into
 * d_fused [fused_dim] in VRAM with RMS normalization and FiLM cross-gating.
 * Grid: (1,), Block: (256,)
 */
__global__ void k_act_fuse_proprio_vision(
    const float *__restrict__ d_proprio,
    const float *__restrict__ d_vision,
    float       *__restrict__ d_fused,
    __half      *__restrict__ d_fused_f16,
    int          proprio_dim,
    int          vision_dim,
    int          fused_dim
) {
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    __shared__ float s_psum[256];
    __shared__ float s_vsum[256];

    float lpsq = 0.0f;
    for (int i = tid; i < proprio_dim; i += bdim) {
        float v = d_proprio[i];
        if (!(v == v) || isinf(v)) v = 0.0f;
        lpsq += v * v;
    }
    float lvsq = 0.0f;
    for (int i = tid; i < vision_dim; i += bdim) {
        float v = d_vision[i];
        if (!(v == v) || isinf(v)) v = 0.0f;
        lvsq += v * v;
    }

    s_psum[tid] = lpsq;
    s_vsum[tid] = lvsq;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_psum[tid] += s_psum[tid + s];
            s_vsum[tid] += s_vsum[tid + s];
        }
        __syncthreads();
    }

    float p_rms = sqrtf(s_psum[0] / (float)(proprio_dim > 0 ? proprio_dim : 1) + 1e-6f);
    float v_rms = sqrtf(s_vsum[0] / (float)(vision_dim > 0 ? vision_dim : 1) + 1e-6f);
    float inv_p = 1.0f / p_rms;
    float inv_v = 1.0f / v_rms;

    int p_slots = proprio_dim;
    if (vision_dim > 0 && p_slots > fused_dim / 2) {
        p_slots = fused_dim / 2;
    }
    if (p_slots > fused_dim) p_slots = fused_dim;
    int v_slots = fused_dim - p_slots;

    for (int i = tid; i < fused_dim; i += bdim) {
        float val = 0.0f;
        if (i < p_slots) {
            /* Fold proprio if proprio_dim > p_slots */
            float acc = 0.0f;
            int cnt = 0;
            for (int j = i; j < proprio_dim; j += p_slots) {
                float p = d_proprio[j];
                if (!(p == p) || isinf(p)) p = 0.0f;
                acc += p * inv_p;
                cnt += 1;
            }
            float pn = (cnt > 0) ? (acc / (float)cnt) : 0.0f;
            float gate = 1.0f;
            if (vision_dim > 0) {
                float vg = d_vision[i % vision_dim];
                if (!(vg == vg) || isinf(vg)) vg = 0.0f;
                gate = 1.0f + 0.15f * tanhf(vg * inv_v);
            }
            val = pn * gate;
        } else {
            int vi = i - p_slots;
            float acc = 0.0f;
            int cnt = 0;
            if (vision_dim > 0 && v_slots > 0) {
                for (int j = vi; j < vision_dim; j += v_slots) {
                    float v = d_vision[j];
                    if (!(v == v) || isinf(v)) v = 0.0f;
                    acc += v * inv_v;
                    cnt += 1;
                }
            }
            float vn = (cnt > 0) ? (acc / (float)cnt) : 0.0f;
            float gate = 1.0f;
            if (proprio_dim > 0) {
                float pg = d_proprio[vi % proprio_dim];
                if (!(pg == pg) || isinf(pg)) pg = 0.0f;
                gate = 1.0f + 0.15f * tanhf(pg * inv_p);
            }
            val = vn * gate;
        }

        val = fminf(fmaxf(val, -10.0f), 10.0f);
        d_fused[i] = val;
        if (d_fused_f16) {
            d_fused_f16[i] = __float2half(val);
        }
    }
}

/* Causal safety clamp kernel in VRAM.
 * Enforces strict per-joint position bounds [lo, hi], velocity limit |da/dt| <= v_lim,
 * and torque/acceleration limit |dv/dt| <= tau_lim across the entire action chunk
 * at control_hz (50-100 Hz).
 * Grid: ((action_dim + 63) / 64,), Block: (64,)
 */
__global__ void k_act_safety_clamp(
    const float  *__restrict__ d_raw_f32,       /* non-null if FP32 [K, D] */
    const __half *__restrict__ d_raw_f16,       /* non-null if FP16 [K, D] */
    const float  *__restrict__ d_prev_action,   /* optional [D] */
    const float  *__restrict__ d_prev_vel,      /* optional [D] */
    const float  *__restrict__ d_action_min,    /* optional [D] */
    const float  *__restrict__ d_action_max,    /* optional [D] */
    const float  *__restrict__ d_max_vel_lim,   /* optional [D] */
    const float  *__restrict__ d_max_torque_lim,/* optional [D] */
    float        *__restrict__ d_safe_out,      /* [K, D] */
    int32_t      *__restrict__ d_clamp_counts,  /* [D] */
    float        *__restrict__ d_max_vel_out,   /* [D] */
    float        *__restrict__ d_max_torque_out,/* [D] */
    int           chunk_len,
    int           action_dim,
    float         control_hz,
    float         default_max_action,
    float         default_max_vel,
    float         default_max_torque
) {
    int d = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (d >= action_dim) return;

    float lo = d_action_min ? d_action_min[d] : -default_max_action;
    float hi = d_action_max ? d_action_max[d] : +default_max_action;
    if (lo > hi) {
        float tmp = lo; lo = hi; hi = tmp;
    }

    float v_lim = (d_max_vel_lim && d_max_vel_lim[d] > 0.0f)
                      ? d_max_vel_lim[d]
                      : default_max_vel;
    float t_lim = (d_max_torque_lim && d_max_torque_lim[d] > 0.0f)
                      ? d_max_torque_lim[d]
                      : default_max_torque;

    float dt = 1.0f / fmaxf(control_hz, 1.0f);
    float inv_dt = 1.0f / dt;

    float prev_a = 0.0f;
    if (d_prev_action) {
        float pa = d_prev_action[d];
        if (!(pa == pa) || isinf(pa)) pa = 0.0f;
        prev_a = fminf(fmaxf(pa, lo), hi);
    } else if (chunk_len > 0) {
        float a0 = d_raw_f16 ? __half2float(d_raw_f16[d]) : d_raw_f32[d];
        if (!(a0 == a0) || isinf(a0)) a0 = 0.0f;
        prev_a = fminf(fmaxf(a0, lo), hi);
    }

    float prev_v = 0.0f;
    if (d_prev_vel) {
        float pv = d_prev_vel[d];
        if (!(pv == pv) || isinf(pv)) pv = 0.0f;
        if (v_lim > 0.0f) {
            pv = fminf(fmaxf(pv, -v_lim), v_lim);
        }
        prev_v = pv;
    }

    int32_t clamp_cnt = 0;
    float max_v_seen = 0.0f;
    float max_t_seen = 0.0f;

    for (int t = 0; t < chunk_len; t++) {
        size_t idx = (size_t)t * (size_t)action_dim + (size_t)d;
        float raw_a = d_raw_f16 ? __half2float(d_raw_f16[idx]) : d_raw_f32[idx];
        int clamped = 0;

        if (!(raw_a == raw_a) || isinf(raw_a)) {
            raw_a = prev_a;
            clamped = 1;
        }

        /* 1. Position / action bound clamp */
        float a = fminf(fmaxf(raw_a, lo), hi);
        if (fabsf(a - raw_a) > 1e-6f) {
            clamped = 1;
        }

        /* 2. Velocity limit clamp: |da/dt| <= v_lim */
        float v = (a - prev_a) * inv_dt;
        if (v_lim > 0.0f) {
            if (v > v_lim) {
                v = v_lim;
                clamped = 1;
            } else if (v < -v_lim) {
                v = -v_lim;
                clamped = 1;
            }
        }

        /* 3. Torque / acceleration limit clamp: |dv/dt| <= t_lim */
        if (t_lim > 0.0f) {
            float tau = (v - prev_v) * inv_dt;
            if (tau > t_lim) {
                v = prev_v + t_lim * dt;
                clamped = 1;
            } else if (tau < -t_lim) {
                v = prev_v - t_lim * dt;
                clamped = 1;
            }
            /* Re-enforce velocity bound after torque integration */
            if (v_lim > 0.0f) {
                if (v > v_lim) { v = v_lim; clamped = 1; }
                else if (v < -v_lim) { v = -v_lim; clamped = 1; }
            }
        }

        /* 4. Integrate and strictly re-enforce position bounds */
        float a_next = prev_a + v * dt;
        float a_final = fminf(fmaxf(a_next, lo), hi);
        if (fabsf(a_final - a_next) > 1e-6f) {
            clamped = 1;
        }

        float v_final = (a_final - prev_a) * inv_dt;
        float tau_final = (v_final - prev_v) * inv_dt;

        d_safe_out[idx] = a_final;
        clamp_cnt += clamped;
        float av = fabsf(v_final);
        float at = fabsf(tau_final);
        if (av > max_v_seen) max_v_seen = av;
        if (at > max_t_seen) max_t_seen = at;

        prev_v = v_final;
        prev_a = a_final;
    }

    if (d_clamp_counts)   d_clamp_counts[d]   = clamp_cnt;
    if (d_max_vel_out)    d_max_vel_out[d]    = max_v_seen;
    if (d_max_torque_out) d_max_torque_out[d] = max_t_seen;
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int act_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *act_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && act_engine_has_tensor(eng, preferred) &&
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

static int act_maybe_set_shape(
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

static inline int act_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void act_free_gpu(ActCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_proprio)        { cudaFree(ctx->d_proprio);        ctx->d_proprio = nullptr; }
    if (ctx->d_vision)         { cudaFree(ctx->d_vision);         ctx->d_vision = nullptr; }
    if (ctx->d_fused)          { cudaFree(ctx->d_fused);          ctx->d_fused = nullptr; }
    if (ctx->d_fused_f16)      { cudaFree(ctx->d_fused_f16);      ctx->d_fused_f16 = nullptr; }
    if (ctx->d_enc_out)        { cudaFree(ctx->d_enc_out);        ctx->d_enc_out = nullptr; }
    if (ctx->d_enc_out_f16)    { cudaFree(ctx->d_enc_out_f16);    ctx->d_enc_out_f16 = nullptr; }
    if (ctx->d_raw_chunk)      { cudaFree(ctx->d_raw_chunk);      ctx->d_raw_chunk = nullptr; }
    if (ctx->d_raw_chunk_f16)  { cudaFree(ctx->d_raw_chunk_f16);  ctx->d_raw_chunk_f16 = nullptr; }
    if (ctx->d_safe_chunk)     { cudaFree(ctx->d_safe_chunk);     ctx->d_safe_chunk = nullptr; }
    if (ctx->d_prev_action)    { cudaFree(ctx->d_prev_action);    ctx->d_prev_action = nullptr; }
    if (ctx->d_prev_vel)       { cudaFree(ctx->d_prev_vel);       ctx->d_prev_vel = nullptr; }
    if (ctx->d_action_min)     { cudaFree(ctx->d_action_min);     ctx->d_action_min = nullptr; }
    if (ctx->d_action_max)     { cudaFree(ctx->d_action_max);     ctx->d_action_max = nullptr; }
    if (ctx->d_max_vel_lim)    { cudaFree(ctx->d_max_vel_lim);    ctx->d_max_vel_lim = nullptr; }
    if (ctx->d_max_torque_lim) { cudaFree(ctx->d_max_torque_lim); ctx->d_max_torque_lim = nullptr; }
    if (ctx->d_clamp_counts)   { cudaFree(ctx->d_clamp_counts);   ctx->d_clamp_counts = nullptr; }
    if (ctx->d_max_vel_out)    { cudaFree(ctx->d_max_vel_out);    ctx->d_max_vel_out = nullptr; }
    if (ctx->d_max_torque_out) { cudaFree(ctx->d_max_torque_out); ctx->d_max_torque_out = nullptr; }

    delete ctx->dec_ctx;     ctx->dec_ctx = nullptr;
    delete ctx->dec_engine;  ctx->dec_engine = nullptr;
    delete ctx->enc_ctx;     ctx->enc_ctx = nullptr;
    delete ctx->enc_engine;  ctx->enc_engine = nullptr;
    delete ctx->runtime;     ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int act_load_gpu(ActCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_act_trt_logger);
    if (!ctx->runtime) {
        act_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: optional vision/observation encoder */
    ctx->has_encoder = 0;
    ctx->enc_is_fp16 = 0;
    if (ctx->hdr.encoder_size > 0) {
        ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.encoder_offset, (size_t)ctx->hdr.encoder_size
        );
        if (!ctx->enc_engine) { act_free_gpu(ctx); return -5; }
        ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
        if (!ctx->enc_ctx) { act_free_gpu(ctx); return -6; }
        ctx->enc_in_name  = act_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "fused");
        ctx->enc_out_name = act_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT, "latent");
        if (!ctx->enc_in_name || !ctx->enc_out_name) { act_free_gpu(ctx); return -7; }
        ctx->enc_is_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_encoder = 1;
    }

    /* Engine 1: required action-chunk / diffusion policy decoder */
    ctx->dec_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.decoder_offset, (size_t)ctx->hdr.decoder_size
    );
    if (!ctx->dec_engine) { act_free_gpu(ctx); return -8; }
    ctx->dec_ctx = ctx->dec_engine->createExecutionContext();
    if (!ctx->dec_ctx) { act_free_gpu(ctx); return -9; }
    ctx->dec_in_name  = act_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kINPUT, "fused");
    ctx->dec_out_name = act_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kOUTPUT, "actions");
    if (!ctx->dec_in_name || !ctx->dec_out_name) { act_free_gpu(ctx); return -10; }
    ctx->dec_is_fp16 = (ctx->dec_engine->getTensorDataType(ctx->dec_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t P = (size_t)(ctx->hdr.proprio_dim > 0 ? ctx->hdr.proprio_dim : 1u);
    size_t V = (size_t)(ctx->hdr.vision_dim > 0 ? ctx->hdr.vision_dim : 1u);
    size_t F = (size_t)ctx->hdr.fused_dim;
    size_t K = (size_t)ctx->hdr.chunk_len;
    size_t D = (size_t)ctx->hdr.action_dim;

    size_t p_f32  = P * sizeof(float);
    size_t v_f32  = V * sizeof(float);
    size_t f_f32  = F * sizeof(float);
    size_t f_f16  = F * sizeof(__half);
    size_t kd_f32 = K * D * sizeof(float);
    size_t kd_f16 = K * D * sizeof(__half);
    size_t d_f32  = D * sizeof(float);
    size_t d_i32  = D * sizeof(int32_t);

    if (cudaMalloc(&ctx->d_proprio, p_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_vision, v_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_fused, f_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_raw_chunk, kd_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_safe_chunk, kd_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_prev_action, d_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_prev_vel, d_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_action_min, d_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_action_max, d_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_max_vel_lim, d_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_max_torque_lim, d_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_clamp_counts, d_i32) != cudaSuccess ||
        cudaMalloc(&ctx->d_max_vel_out, d_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_max_torque_out, d_f32) != cudaSuccess) {
        act_free_gpu(ctx);
        return -11;
    }

    size_t scratch = p_f32 + v_f32 + f_f32 + 2u * kd_f32 + 8u * d_f32 + d_i32;

    if (ctx->dec_is_fp16 || ctx->enc_is_fp16) {
        if (cudaMalloc(&ctx->d_fused_f16, f_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_raw_chunk_f16, kd_f16) != cudaSuccess) {
            act_free_gpu(ctx);
            return -12;
        }
        scratch += f_f16 + kd_f16;
    }

    if (ctx->has_encoder) {
        if (cudaMalloc(&ctx->d_enc_out, f_f32) != cudaSuccess) {
            act_free_gpu(ctx);
            return -13;
        }
        scratch += f_f32;
        if (ctx->enc_is_fp16 || ctx->dec_is_fp16) {
            if (cudaMalloc(&ctx->d_enc_out_f16, f_f16) != cudaSuccess) {
                act_free_gpu(ctx);
                return -14;
            }
            scratch += f_f16;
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
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_act_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwatHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwatHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwatHeaderV1));
    if (hdr.magic != AWAT_MAGIC || hdr.version != AWAT_VERSION ||
        hdr.decoder_size == 0 ||
        hdr.decoder_offset + hdr.decoder_size > fsz ||
        (hdr.encoder_size > 0 && hdr.encoder_offset + hdr.encoder_size > fsz) ||
        hdr.fused_dim == 0 || hdr.chunk_len == 0 || hdr.action_dim == 0 ||
        (hdr.proprio_dim == 0 && hdr.vision_dim == 0)) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    ActCtx *ctx = (ActCtx *)calloc(1, sizeof(ActCtx));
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

    if (act_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_act_reload(void *handle) {
    if (!handle) return -1;
    return act_load_gpu((ActCtx *)handle);
}

extern "C" int awzeal_act_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((ActCtx *)handle)->loaded;
}

extern "C" size_t awzeal_act_vram_bytes(void *handle) {
    if (!handle) return 0;
    ActCtx *ctx = (ActCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_act_get_dims(
    void  *handle,
    int   *out_proprio_dim,
    int   *out_vision_dim,
    int   *out_fused_dim,
    int   *out_chunk_len,
    int   *out_action_dim,
    int   *out_domain_flags,
    float *out_control_hz,
    float *out_max_action,
    float *out_max_velocity,
    float *out_max_torque
) {
    if (!handle) return -1;
    ActCtx *ctx = (ActCtx *)handle;
    if (out_proprio_dim)  *out_proprio_dim  = (int)ctx->hdr.proprio_dim;
    if (out_vision_dim)   *out_vision_dim   = (int)ctx->hdr.vision_dim;
    if (out_fused_dim)    *out_fused_dim    = (int)ctx->hdr.fused_dim;
    if (out_chunk_len)    *out_chunk_len    = (int)ctx->hdr.chunk_len;
    if (out_action_dim)   *out_action_dim   = (int)ctx->hdr.action_dim;
    if (out_domain_flags) *out_domain_flags = (int)ctx->hdr.domain_flags;
    if (out_control_hz)   *out_control_hz   = ctx->hdr.control_hz > 0.0f ? ctx->hdr.control_hz : 50.0f;
    if (out_max_action)   *out_max_action   = ctx->hdr.max_action > 0.0f ? ctx->hdr.max_action : 1.0f;
    if (out_max_velocity) *out_max_velocity = ctx->hdr.max_velocity > 0.0f ? ctx->hdr.max_velocity : 2.5f;
    if (out_max_torque)   *out_max_torque   = ctx->hdr.max_torque > 0.0f ? ctx->hdr.max_torque : 10.0f;
    return 0;
}

extern "C" void awzeal_act_unload(void *handle) {
    if (!handle) return;
    act_free_gpu((ActCtx *)handle);
}

extern "C" void awzeal_act_close(void *handle) {
    if (!handle) return;
    ActCtx *ctx = (ActCtx *)handle;
    act_free_gpu(ctx);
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

/* Full VRAM pipeline:
 *   CUDA proprio+vision fuse -> optional TRT encoder -> TRT action-chunk decoder
 *   -> CUDA causal safety position/velocity/torque clamp -> [chunk_len, action_dim]
 */
extern "C" int awzeal_act_predict(
    void        *handle,
    const float *proprio,          /* [proprio_dim] */
    int          proprio_dim,
    const float *vision,           /* [vision_dim] */
    int          vision_dim,
    const float *prev_action,      /* optional [action_dim] */
    const float *prev_vel,         /* optional [action_dim] */
    const float *action_min,       /* optional [action_dim] */
    const float *action_max,       /* optional [action_dim] */
    const float *max_vel_lim,      /* optional [action_dim] */
    const float *max_torque_lim,   /* optional [action_dim] */
    float        control_hz,       /* <= 0 uses bundle default */
    float        max_action,       /* <= 0 uses bundle default */
    float        max_velocity,     /* <= 0 uses bundle default */
    float        max_torque,       /* <= 0 uses bundle default */
    int         *preempt_flag,
    float       *out_actions,      /* [chunk_len, action_dim] */
    int32_t     *out_clamp_counts, /* optional [action_dim] */
    float       *out_max_vel,      /* optional [action_dim] */
    float       *out_max_torque    /* optional [action_dim] */
) {
    if (!handle || !out_actions) return -1;
    ActCtx *ctx = (ActCtx *)handle;
    if (!ctx->loaded) {
        if (act_load_gpu(ctx) != 0) return -2;
    }

    int P_max = (int)ctx->hdr.proprio_dim;
    int V_max = (int)ctx->hdr.vision_dim;
    int F     = (int)ctx->hdr.fused_dim;
    int K     = (int)ctx->hdr.chunk_len;
    int D     = (int)ctx->hdr.action_dim;

    if (proprio_dim < 0 || proprio_dim > P_max || vision_dim < 0 || vision_dim > V_max ||
        (proprio_dim == 0 && vision_dim == 0)) {
        return -3;
    }
    if ((proprio_dim > 0 && !proprio) || (vision_dim > 0 && !vision)) {
        return -3;
    }

    if (act_check_preempt(preempt_flag)) {
        return AWZEAL_ACT_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float hz   = control_hz > 0.0f ? control_hz : (ctx->hdr.control_hz > 0.0f ? ctx->hdr.control_hz : 50.0f);
    float ma   = max_action > 0.0f ? max_action : (ctx->hdr.max_action > 0.0f ? ctx->hdr.max_action : 1.0f);
    float mv   = max_velocity > 0.0f ? max_velocity : (ctx->hdr.max_velocity > 0.0f ? ctx->hdr.max_velocity : 2.5f);
    float mt   = max_torque > 0.0f ? max_torque : (ctx->hdr.max_torque > 0.0f ? ctx->hdr.max_torque : 10.0f);

    if (proprio_dim > 0) {
        if (cudaMemcpyAsync(ctx->d_proprio, proprio, (size_t)proprio_dim * sizeof(float),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
    }
    if (vision_dim > 0) {
        if (cudaMemcpyAsync(ctx->d_vision, vision, (size_t)vision_dim * sizeof(float),
                            cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
    }

    size_t d_bytes = (size_t)D * sizeof(float);
    if (prev_action && cudaMemcpyAsync(ctx->d_prev_action, prev_action, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (prev_vel && cudaMemcpyAsync(ctx->d_prev_vel, prev_vel, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (action_min && cudaMemcpyAsync(ctx->d_action_min, action_min, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (action_max && cudaMemcpyAsync(ctx->d_action_max, action_max, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (max_vel_lim && cudaMemcpyAsync(ctx->d_max_vel_lim, max_vel_lim, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (max_torque_lim && cudaMemcpyAsync(ctx->d_max_torque_lim, max_torque_lim, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;

    /* 1. CUDA proprioception + vision feature fusion in VRAM */
    k_act_fuse_proprio_vision<<<1, 256, 0, ctx->stream>>>(
        ctx->d_proprio,
        ctx->d_vision,
        ctx->d_fused,
        (ctx->dec_is_fp16 || ctx->enc_is_fp16) ? ctx->d_fused_f16 : nullptr,
        proprio_dim,
        vision_dim,
        F
    );

    if (act_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_ACT_ERR_PREEMPTED;
    }

    nvinfer1::Dims in_dims{2, {1, (int64_t)F}};
    void *dec_in_ptr = ctx->dec_is_fp16 ? (void *)ctx->d_fused_f16 : (void *)ctx->d_fused;

    /* 2. Optional TRT observation encoder */
    if (ctx->has_encoder) {
        if (!act_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, in_dims)) {
            return -6;
        }
        void *enc_in  = ctx->enc_is_fp16 ? (void *)ctx->d_fused_f16 : (void *)ctx->d_fused;
        void *enc_out = ctx->enc_is_fp16 ? (void *)ctx->d_enc_out_f16 : (void *)ctx->d_enc_out;
        ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, enc_in);
        ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, enc_out);
        if (!ctx->enc_ctx->enqueueV3(ctx->stream)) {
            return -7;
        }
        dec_in_ptr = enc_out;

        if (act_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_ACT_ERR_PREEMPTED;
        }
    }

    /* 3. TRT action-chunk decoder -> [1, K, D] */
    if (!act_maybe_set_shape(ctx->dec_engine, ctx->dec_ctx, ctx->dec_in_name, in_dims)) {
        return -8;
    }
    void *dec_out_ptr = ctx->dec_is_fp16 ? (void *)ctx->d_raw_chunk_f16 : (void *)ctx->d_raw_chunk;
    ctx->dec_ctx->setTensorAddress(ctx->dec_in_name, dec_in_ptr);
    ctx->dec_ctx->setTensorAddress(ctx->dec_out_name, dec_out_ptr);
    if (!ctx->dec_ctx->enqueueV3(ctx->stream)) {
        return -9;
    }

    if (act_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_ACT_ERR_PREEMPTED;
    }

    /* 4. CUDA causal safety position / velocity / torque clamp in VRAM */
    int blocks = (D + 63) / 64;
    k_act_safety_clamp<<<blocks, 64, 0, ctx->stream>>>(
        ctx->dec_is_fp16 ? nullptr : ctx->d_raw_chunk,
        ctx->dec_is_fp16 ? ctx->d_raw_chunk_f16 : nullptr,
        prev_action ? ctx->d_prev_action : nullptr,
        prev_vel ? ctx->d_prev_vel : nullptr,
        action_min ? ctx->d_action_min : nullptr,
        action_max ? ctx->d_action_max : nullptr,
        max_vel_lim ? ctx->d_max_vel_lim : nullptr,
        max_torque_lim ? ctx->d_max_torque_lim : nullptr,
        ctx->d_safe_chunk,
        ctx->d_clamp_counts,
        ctx->d_max_vel_out,
        ctx->d_max_torque_out,
        K,
        D,
        hz,
        ma,
        mv,
        mt
    );

    /* 5. D2H copies */
    size_t out_bytes = (size_t)K * (size_t)D * sizeof(float);
    if (cudaMemcpyAsync(out_actions, ctx->d_safe_chunk, out_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (out_clamp_counts) {
        if (cudaMemcpyAsync(out_clamp_counts, ctx->d_clamp_counts, (size_t)D * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -11;
        }
    }
    if (out_max_vel) {
        if (cudaMemcpyAsync(out_max_vel, ctx->d_max_vel_out, d_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    if (out_max_torque) {
        if (cudaMemcpyAsync(out_max_torque, ctx->d_max_torque_out, d_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -14;
    }

    if (act_check_preempt(preempt_flag)) {
        return AWZEAL_ACT_ERR_PREEMPTED;
    }

    return 0;
}

/* Fast CUDA-only safety velocity/torque clamp path on an existing [K, D] trajectory */
extern "C" int awzeal_act_clamp_trajectory(
    void        *handle,
    const float *raw_actions,      /* [chunk_len, action_dim] */
    int          chunk_len,
    int          action_dim,
    const float *prev_action,      /* optional [action_dim] */
    const float *prev_vel,         /* optional [action_dim] */
    const float *action_min,       /* optional [action_dim] */
    const float *action_max,       /* optional [action_dim] */
    const float *max_vel_lim,      /* optional [action_dim] */
    const float *max_torque_lim,   /* optional [action_dim] */
    float        control_hz,
    float        max_action,
    float        max_velocity,
    float        max_torque,
    int         *preempt_flag,
    float       *out_actions,      /* [chunk_len, action_dim] */
    int32_t     *out_clamp_counts, /* optional [action_dim] */
    float       *out_max_vel,      /* optional [action_dim] */
    float       *out_max_torque    /* optional [action_dim] */
) {
    if (!handle || !raw_actions || !out_actions) return -1;
    ActCtx *ctx = (ActCtx *)handle;
    if (!ctx->loaded) {
        if (act_load_gpu(ctx) != 0) return -2;
    }

    int K_max = (int)ctx->hdr.chunk_len;
    int D_max = (int)ctx->hdr.action_dim;
    if (chunk_len <= 0 || chunk_len > K_max || action_dim <= 0 || action_dim > D_max) {
        return -3;
    }
    if (act_check_preempt(preempt_flag)) {
        return AWZEAL_ACT_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float hz = control_hz > 0.0f ? control_hz : (ctx->hdr.control_hz > 0.0f ? ctx->hdr.control_hz : 50.0f);
    float ma = max_action > 0.0f ? max_action : (ctx->hdr.max_action > 0.0f ? ctx->hdr.max_action : 1.0f);
    float mv = max_velocity > 0.0f ? max_velocity : (ctx->hdr.max_velocity > 0.0f ? ctx->hdr.max_velocity : 2.5f);
    float mt = max_torque > 0.0f ? max_torque : (ctx->hdr.max_torque > 0.0f ? ctx->hdr.max_torque : 10.0f);

    size_t kd_bytes = (size_t)chunk_len * (size_t)action_dim * sizeof(float);
    size_t d_bytes  = (size_t)action_dim * sizeof(float);

    if (cudaMemcpyAsync(ctx->d_raw_chunk, raw_actions, kd_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (prev_action && cudaMemcpyAsync(ctx->d_prev_action, prev_action, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (prev_vel && cudaMemcpyAsync(ctx->d_prev_vel, prev_vel, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (action_min && cudaMemcpyAsync(ctx->d_action_min, action_min, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (action_max && cudaMemcpyAsync(ctx->d_action_max, action_max, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (max_vel_lim && cudaMemcpyAsync(ctx->d_max_vel_lim, max_vel_lim, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;
    if (max_torque_lim && cudaMemcpyAsync(ctx->d_max_torque_lim, max_torque_lim, d_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) return -5;

    int blocks = (action_dim + 63) / 64;
    k_act_safety_clamp<<<blocks, 64, 0, ctx->stream>>>(
        ctx->d_raw_chunk,
        nullptr,
        prev_action ? ctx->d_prev_action : nullptr,
        prev_vel ? ctx->d_prev_vel : nullptr,
        action_min ? ctx->d_action_min : nullptr,
        action_max ? ctx->d_action_max : nullptr,
        max_vel_lim ? ctx->d_max_vel_lim : nullptr,
        max_torque_lim ? ctx->d_max_torque_lim : nullptr,
        ctx->d_safe_chunk,
        ctx->d_clamp_counts,
        ctx->d_max_vel_out,
        ctx->d_max_torque_out,
        chunk_len,
        action_dim,
        hz,
        ma,
        mv,
        mt
    );

    if (cudaMemcpyAsync(out_actions, ctx->d_safe_chunk, kd_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -6;
    if (out_clamp_counts && cudaMemcpyAsync(out_clamp_counts, ctx->d_clamp_counts, (size_t)action_dim * sizeof(int32_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -7;
    if (out_max_vel && cudaMemcpyAsync(out_max_vel, ctx->d_max_vel_out, d_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -8;
    if (out_max_torque && cudaMemcpyAsync(out_max_torque, ctx->d_max_torque_out, d_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) return -9;

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -10;
    }
    return 0;
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWAT Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t act_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void act_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((act_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(act_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t act_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_act_build_selftest_plan(
    const char *out_path,
    int         proprio_dim,
    int         vision_dim,
    int         fused_dim,
    int         chunk_len,
    int         action_dim,
    int         domain_flags,
    float       control_hz,
    int         fp16
) {
    if (!out_path || fused_dim <= 0 || chunk_len <= 0 || action_dim <= 0 ||
        (proprio_dim <= 0 && vision_dim <= 0)) {
        return -1;
    }

    uint64_t rng_state = 2026120477ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_act_trt_logger);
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

    const int hidden = 128;
    const int out_dim = chunk_len * action_dim;

    /* Input: fused [1, fused_dim] */
    auto *x = net->addInput("fused", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {1, fused_dim}});

    /* Action-Chunking Policy Head:
     *   [1, F] -> Linear(F, 128) -> Tanh -> Linear(128, 128) -> Tanh -> Linear(128, K*D)
     *   + residual skip from [1, F] -> [1, K*D]
     *   -> Reshape [1, K, D]
     */
    std::vector<float> w1((size_t)fused_dim * (size_t)hidden);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> w2((size_t)hidden * (size_t)hidden);
    std::vector<float> b2((size_t)hidden, 0.0f);
    std::vector<float> w3((size_t)hidden * (size_t)out_dim);
    std::vector<float> b3((size_t)out_dim, 0.0f);

    act_fill_normal(w1, 1.0f / sqrtf((float)fused_dim), &rng_state);
    act_fill_normal(w2, 1.0f / sqrtf((float)hidden), &rng_state);
    act_fill_normal(w3, 0.65f / sqrtf((float)hidden), &rng_state);

    /* Smooth temporal trajectory bias across chunk_len so actions vary smoothly */
    for (int k = 0; k < chunk_len; k++) {
        float phase = (float)k / (float)(chunk_len > 1 ? chunk_len - 1 : 1);
        for (int d = 0; d < action_dim; d++) {
            b3[(size_t)(k * action_dim + d)] = 0.25f * sinf(2.0f * (float)M_PI * phase + 0.4f * (float)d);
        }
    }

    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{2, {fused_dim, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_b1 = net->addConstant(
        nvinfer1::Dims{2, {1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
    );
    auto *c_w2 = net->addConstant(
        nvinfer1::Dims{2, {hidden, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w2.data(), (int64_t)w2.size()}
    );
    auto *c_b2 = net->addConstant(
        nvinfer1::Dims{2, {1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b2.data(), (int64_t)b2.size()}
    );
    auto *c_w3 = net->addConstant(
        nvinfer1::Dims{2, {hidden, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w3.data(), (int64_t)w3.size()}
    );
    auto *c_b3 = net->addConstant(
        nvinfer1::Dims{2, {1, out_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b3.data(), (int64_t)b3.size()}
    );

    auto *mm1  = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1 = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1 = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kTANH);

    auto *mm2  = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w2->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add2 = net->addElementWise(*mm2->getOutput(0), *c_b2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act2 = net->addActivation(*add2->getOutput(0), nvinfer1::ActivationType::kTANH);

    /* Residual skip h1 + h2 */
    auto *res  = net->addElementWise(*act1->getOutput(0), *act2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    auto *mm3  = net->addMatrixMultiply(*res->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w3->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *out2 = net->addElementWise(*mm3->getOutput(0), *c_b3->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    /* Reshape [1, K*D] -> [1, K, D] */
    auto *shuf = net->addShuffle(*out2->getOutput(0));
    shuf->setReshapeDimensions(nvinfer1::Dims{3, {1, chunk_len, action_dim}});
    shuf->getOutput(0)->setName("actions");
    net->markOutput(*shuf->getOutput(0));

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

    /* Pack AWAT v1 bundle */
    size_t dec_off  = act_align128(sizeof(AwatHeaderV1));
    size_t total_sz = dec_off + dec_blob.size();

    AwatHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic          = AWAT_MAGIC;
    hdr.version        = AWAT_VERSION;
    hdr.encoder_offset = 0;
    hdr.encoder_size   = 0;
    hdr.decoder_offset = dec_off;
    hdr.decoder_size   = dec_blob.size();
    hdr.proprio_dim    = (uint32_t)(proprio_dim > 0 ? proprio_dim : 0);
    hdr.vision_dim     = (uint32_t)(vision_dim > 0 ? vision_dim : 0);
    hdr.fused_dim      = (uint32_t)fused_dim;
    hdr.chunk_len      = (uint32_t)chunk_len;
    hdr.action_dim     = (uint32_t)action_dim;
    hdr.domain_flags   = (uint32_t)(domain_flags >= 0 ? domain_flags : 0);
    hdr.flags          = fp16 ? 1u : 0u;
    hdr.control_hz     = control_hz > 0.0f ? control_hz : 50.0f;
    hdr.max_action     = 1.0f;
    hdr.max_velocity   = 2.5f;
    hdr.max_torque     = 10.0f;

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
