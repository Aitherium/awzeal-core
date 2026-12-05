/* awzeal_kimodo.cu -- Plane 1 Native TensorRT 10.13 + CUDA 3D Skeletal Motion
 * / Mocap-Out Kernel (Kimodo 51-bone SOMA/VRM Humanoid Diffusion)
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap + pure-C glTF 2.0 / .vrma
 *     (VRMC_vrm_animation v1.0) bone-track emitter.
 *   - Zero PyTorch, zero onnxruntime, zero external JSON/glTF libraries.
 *
 * Single bundled `.plan` file ("AWKM" v1):
 *   128-byte header (magic="AWKM", version=1, 3 engine offset/size pairs,
 *                    num_bones=51, pose_dim=207, latent_dim, max_frames, fps,
 *                    cond_dim, max_cond_len, sigma_data, flags)
 *   + Engine 0: text_enc  (optional: token_ids [1, L] -> cond [1, L, D])
 *   + Engine 1: dit_step  (Motion DiT denoiser [1, C, T] x t x cond -> pred [1, C, T], refittable)
 *   + Engine 2: dec_step  (optional kinematic/VAE decoder [1, C, T] -> pose [1, pose_dim, T])
 *
 * Pipeline in VRAM (ZERO host round-trips between DiT steps & decoder):
 *   1. (Optional) TRT text_enc -> d_cond [1, L, D]
 *   2. CUDA k_kimodo_init_noise -> d_x [1, C, T]
 *   3. Loop s = 0 .. steps-1:
 *        - Check atomic P0 preempt_flag -> abort cleanly (-100)
 *        - TRT dit_step(d_x, d_t, d_cond[, d_cfg]) -> d_pred
 *        - CUDA k_kimodo_flow_step -> in-place update d_x
 *        - Sync & check atomic P0 preempt_flag between diffusion steps
 *   4. (Optional) TRT dec_step(d_x) -> d_raw_pose [1, pose_dim, T]
 *   5. CUDA k_kimodo_decode_pose -> d_pose_tc [T, 3 + num_bones*4] (unit quaternions + root pos)
 *   6. D2H copy d_pose_tc -> out_pose_buf (and pure-C .vrma GLB / glTF-JSON emitter)
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_kimodo.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_kimodo.so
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

#define AWKM_MAGIC 0x4D4B5741u /* "AWKM" little-endian */
#define AWKM_VERSION 1u
#define AWKM_FLAG_DDIM_X0 1u   /* NVIDIA Kimodo cosine DDIM x0-prediction + direct metric pose decode */
#define AWLR_MAGIC 0x524C5741u /* "AWLR" little-endian */
#define AWLR_VERSION 1u
#define AWLR_DTYPE_FP32 0u
#define AWLR_DTYPE_FP16 1u
#define AWZEAL_KIMODO_ERR_PREEMPTED (-100)
#define AWZEAL_KIMODO_NUM_BONES 51

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger, AWKM v1 Bundle Header & 51-Bone SOMA/VRM Humanoid Skeleton
 * ============================================================================ */

class AwzealKimodoTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_kimodo TRT ERR] %s\n", msg);
        }
    }
};

static AwzealKimodoTrtLogger g_kimodo_trt_logger;

struct AwkmHeaderV1 {
    uint32_t magic;
    uint32_t version;
    uint64_t text_enc_offset;
    uint64_t text_enc_size;
    uint64_t dit_offset;
    uint64_t dit_size;
    uint64_t dec_offset;
    uint64_t dec_size;
    uint32_t num_bones;
    uint32_t pose_dim;
    uint32_t latent_dim;
    uint32_t max_frames;
    uint32_t fps;
    uint32_t cond_dim;
    uint32_t max_cond_len;
    float    sigma_data;
    uint32_t flags;
    uint8_t  reserved[36];
};

static_assert(sizeof(AwkmHeaderV1) == 128, "AwkmHeaderV1 must be 128 bytes");

struct AwlrHeaderV1 {
    uint32_t magic;
    uint32_t version;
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
    uint32_t dtype;
    uint32_t rows;
    uint32_t cols;
    uint32_t rank;
    float    alpha;
    uint64_t data_offset;
    uint64_t data_bytes;
};

static_assert(sizeof(AwlrEntryHeaderV1) == 40, "AwlrEntryHeaderV1 must be 40 bytes");

struct SomaVrmBoneDesc {
    const char *name;
    int         parent;
    float       tx;
    float       ty;
    float       tz;
};

/* Canonical 51-bone SOMA/VRM 1.0 humanoid skeleton (topologically ordered) */
static const SomaVrmBoneDesc kSomaVrm51Bones[AWZEAL_KIMODO_NUM_BONES] = {
    /* Core Torso + Head (5) */
    {"hips",                    -1,  0.000f,  0.950f,  0.000f}, /* 0 */
    {"spine",                    0,  0.000f,  0.110f,  0.000f}, /* 1 */
    {"chest",                    1,  0.000f,  0.150f,  0.000f}, /* 2 */
    {"neck",                     2,  0.000f,  0.180f,  0.000f}, /* 3 */
    {"head",                     3,  0.000f,  0.100f,  0.000f}, /* 4 */
    /* Left Leg (4) */
    {"leftUpperLeg",             0,  0.095f, -0.050f,  0.000f}, /* 5 */
    {"leftLowerLeg",             5,  0.000f, -0.420f,  0.000f}, /* 6 */
    {"leftFoot",                 6,  0.000f, -0.400f,  0.000f}, /* 7 */
    {"leftToes",                 7,  0.000f, -0.060f,  0.120f}, /* 8 */
    /* Right Leg (4) */
    {"rightUpperLeg",            0, -0.095f, -0.050f,  0.000f}, /* 9 */
    {"rightLowerLeg",            9,  0.000f, -0.420f,  0.000f}, /* 10 */
    {"rightFoot",               10,  0.000f, -0.400f,  0.000f}, /* 11 */
    {"rightToes",               11,  0.000f, -0.060f,  0.120f}, /* 12 */
    /* Left Arm + Hand (4) */
    {"leftShoulder",             2,  0.050f,  0.140f,  0.000f}, /* 13 */
    {"leftUpperArm",            13,  0.120f,  0.000f,  0.000f}, /* 14 */
    {"leftLowerArm",            14,  0.260f,  0.000f,  0.000f}, /* 15 */
    {"leftHand",                15,  0.240f,  0.000f,  0.000f}, /* 16 */
    /* Left Fingers (15) */
    {"leftThumbMetacarpal",     16,  0.025f, -0.010f,  0.025f}, /* 17 */
    {"leftThumbProximal",       17,  0.025f,  0.000f,  0.015f}, /* 18 */
    {"leftThumbDistal",         18,  0.022f,  0.000f,  0.010f}, /* 19 */
    {"leftIndexProximal",       16,  0.075f,  0.005f,  0.025f}, /* 20 */
    {"leftIndexIntermediate",   20,  0.032f,  0.000f,  0.000f}, /* 21 */
    {"leftIndexDistal",         21,  0.022f,  0.000f,  0.000f}, /* 22 */
    {"leftMiddleProximal",      16,  0.078f,  0.005f,  0.006f}, /* 23 */
    {"leftMiddleIntermediate",  23,  0.035f,  0.000f,  0.000f}, /* 24 */
    {"leftMiddleDistal",        24,  0.024f,  0.000f,  0.000f}, /* 25 */
    {"leftRingProximal",        16,  0.075f,  0.003f, -0.012f}, /* 26 */
    {"leftRingIntermediate",    26,  0.032f,  0.000f,  0.000f}, /* 27 */
    {"leftRingDistal",          27,  0.022f,  0.000f,  0.000f}, /* 28 */
    {"leftLittleProximal",      16,  0.070f,  0.000f, -0.028f}, /* 29 */
    {"leftLittleIntermediate",  29,  0.026f,  0.000f,  0.000f}, /* 30 */
    {"leftLittleDistal",        30,  0.018f,  0.000f,  0.000f}, /* 31 */
    /* Right Arm + Hand (4) */
    {"rightShoulder",            2, -0.050f,  0.140f,  0.000f}, /* 32 */
    {"rightUpperArm",           32, -0.120f,  0.000f,  0.000f}, /* 33 */
    {"rightLowerArm",           33, -0.260f,  0.000f,  0.000f}, /* 34 */
    {"rightHand",               34, -0.240f,  0.000f,  0.000f}, /* 35 */
    /* Right Fingers (15) */
    {"rightThumbMetacarpal",    35, -0.025f, -0.010f,  0.025f}, /* 36 */
    {"rightThumbProximal",      36, -0.025f,  0.000f,  0.015f}, /* 37 */
    {"rightThumbDistal",        37, -0.022f,  0.000f,  0.010f}, /* 38 */
    {"rightIndexProximal",      35, -0.075f,  0.005f,  0.025f}, /* 39 */
    {"rightIndexIntermediate",  39, -0.032f,  0.000f,  0.000f}, /* 40 */
    {"rightIndexDistal",        40, -0.022f,  0.000f,  0.000f}, /* 41 */
    {"rightMiddleProximal",     35, -0.078f,  0.005f,  0.006f}, /* 42 */
    {"rightMiddleIntermediate", 42, -0.035f,  0.000f,  0.000f}, /* 43 */
    {"rightMiddleDistal",       43, -0.024f,  0.000f,  0.000f}, /* 44 */
    {"rightRingProximal",       35, -0.075f,  0.003f, -0.012f}, /* 45 */
    {"rightRingIntermediate",   45, -0.032f,  0.000f,  0.000f}, /* 46 */
    {"rightRingDistal",         46, -0.022f,  0.000f,  0.000f}, /* 47 */
    {"rightLittleProximal",     35, -0.070f,  0.000f, -0.028f}, /* 48 */
    {"rightLittleIntermediate", 48, -0.026f,  0.000f,  0.000f}, /* 49 */
    {"rightLittleDistal",       49, -0.018f,  0.000f,  0.000f}, /* 50 */
};

struct KimodoBaseWeight {
    nvinfer1::DataType dtype;
    int64_t            count;
    int                has_exact_base;
    std::vector<float> base_f32;
};

struct KimodoRefitState {
    nvinfer1::IRefitter *refitter = nullptr;
    std::unordered_map<std::string, KimodoBaseWeight> base_weights;
    std::unordered_map<std::string, std::vector<uint8_t>> active_buffers;
    int lora_dirty = 0;
    int any_missing_exact_base = 0;

    ~KimodoRefitState() {
        if (refitter) {
            delete refitter;
            refitter = nullptr;
        }
    }
};

struct KimodoCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwkmHeaderV1 hdr;

    int                          loaded;
    int                          has_text_enc;
    int                          has_decoder;
    int                          dit_has_cfg;
    int                          dit_is_fp16;
    int                          dit_refittable;
    int                          dec_is_fp16;
    int                          text_enc_int64;
    KimodoRefitState            *refit;

    const char                  *dit_x_name;
    const char                  *dit_t_name;
    const char                  *dit_cond_name;
    const char                  *dit_cfg_name;
    const char                  *dit_out_name;
    const char                  *dec_in_name;
    const char                  *dec_out_name;

    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *text_engine;
    nvinfer1::IExecutionContext *text_ctx;
    nvinfer1::ICudaEngine       *dit_engine;
    nvinfer1::IExecutionContext *dit_ctx;
    nvinfer1::ICudaEngine       *dec_engine;
    nvinfer1::IExecutionContext *dec_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Max-capacity derived sizes */
    size_t max_latent_elems;
    size_t max_pose_elems;

    /* GPU scratch buffers */
    void   *d_token_ids;    /* int32 or int64 [1, max_cond_len] */
    float  *d_cond;         /* [1, max_cond_len, cond_dim] */
    __half *d_cond_f16;     /* [1, max_cond_len, cond_dim] */
    float  *d_x;            /* [1, latent_dim, max_frames] */
    __half *d_x_f16;        /* [1, latent_dim, max_frames] */
    float  *d_pred;         /* [1, latent_dim, max_frames] */
    __half *d_pred_f16;     /* [1, latent_dim, max_frames] */
    float  *d_t;            /* [1] */
    __half *d_t_f16;        /* [1] */
    float  *d_cfg;          /* [1] */
    __half *d_cfg_f16;      /* [1] */
    float  *d_raw_pose;     /* [1, pose_dim, max_frames] */
    __half *d_raw_pose_f16; /* [1, pose_dim, max_frames] */
    float  *d_pose_tc;      /* [max_frames, pose_dim] */
};

/* ============================================================================
 * 1. CUDA Kernels (Deterministic Noise, Flow-Matching Step, Pose & Quat Norm)
 * ============================================================================ */

__device__ __forceinline__ uint64_t kimodo_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_kimodo_init_noise(float *d_x, size_t n, uint64_t seed, float sigma_data) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t pair_idx = idx * 2u;
    if (pair_idx >= n) return;

    uint64_t s0 = kimodo_splitmix64(seed ^ (idx * 0x9e3779b97f4a7c15ULL + 1ULL));
    uint64_t s1 = kimodo_splitmix64(s0 + 0xbf58476d1ce4e5b9ULL);

    float u1 = ((float)((s0 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)((s1 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))) * sigma_data;
    float theta = 2.0f * (float)M_PI * u2;

    d_x[pair_idx] = r * cosf(theta);
    if (pair_idx + 1u < n) {
        d_x[pair_idx + 1u] = r * sinf(theta);
    }
}

/* Flow-matching / Euler ODE diffusion update in-VRAM: x_{t_next} = x_t + dt * pred */
__global__ void k_kimodo_flow_step(
    float       *d_x,
    const float *d_pred,
    float        dt,
    size_t       n
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    d_x[i] = d_x[i] + dt * d_pred[i];
}

__global__ void k_kimodo_flow_step_f16(
    float        *d_x,
    const __half *d_pred_f16,
    float         dt,
    size_t        n
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    d_x[i] = d_x[i] + dt * __half2float(d_pred_f16[i]);
}

/* NVIDIA Kimodo Cosine DDIM x0-prediction update in-VRAM (eta = 0):
 *   if is_final: x_next = pred_x0
 *   else:
 *     eps = (sqrt_recip_ab * x_t - pred_x0) / sqrt_recipm1_ab
 *     x_next = pred_x0 * sqrt_ab_prev + sqrt_one_minus_ab_prev * eps
 */
__global__ void k_kimodo_ddim_x0_step(
    float       *d_x,
    const float *d_pred,
    float        sqrt_recip_ab,
    float        sqrt_recipm1_ab,
    float        sqrt_ab_prev,
    float        sqrt_one_minus_ab_prev,
    int          is_final,
    size_t       n
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    float p = d_pred[i];
    if (is_final) {
        d_x[i] = p;
    } else {
        float eps = (sqrt_recip_ab * d_x[i] - p) / sqrt_recipm1_ab;
        d_x[i] = p * sqrt_ab_prev + sqrt_one_minus_ab_prev * eps;
    }
}

__global__ void k_kimodo_ddim_x0_step_f16(
    float        *d_x,
    const __half *d_pred_f16,
    float         sqrt_recip_ab,
    float         sqrt_recipm1_ab,
    float         sqrt_ab_prev,
    float         sqrt_one_minus_ab_prev,
    int           is_final,
    size_t        n
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    float p = __half2float(d_pred_f16[i]);
    if (is_final) {
        d_x[i] = p;
    } else {
        float eps = (sqrt_recip_ab * d_x[i] - p) / sqrt_recipm1_ab;
        d_x[i] = p * sqrt_ab_prev + sqrt_one_minus_ab_prev * eps;
    }
}

/* Direct metric pose decode (flags & AWKM_FLAG_DDIM_X0):
 * dec_step already outputs metric root_xyz [0..2] and 51 local bone quaternions [3..206].
 * Transposes [pose_dim, T] -> [T, pose_dim] and normalizes all quaternions to unit length (w >= 0). */
__global__ void k_kimodo_decode_pose_direct(
    const float *d_raw_ct,
    float       *d_pose_tc,
    int          num_frames,
    int          num_bones,
    int          pose_dim
) {
    int f = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (f >= num_frames) return;

    float *out = d_pose_tc + (size_t)f * (size_t)pose_dim;
    auto safe_f = [](float v) -> float {
        return (v == v && isfinite(v)) ? v : 0.0f;
    };

    out[0] = safe_f(d_raw_ct[(size_t)0 * (size_t)num_frames + (size_t)f]);
    out[1] = safe_f(d_raw_ct[(size_t)1 * (size_t)num_frames + (size_t)f]);
    out[2] = safe_f(d_raw_ct[(size_t)2 * (size_t)num_frames + (size_t)f]);

    for (int b = 0; b < num_bones; b++) {
        int base_ch = 3 + b * 4;
        float qx = safe_f(d_raw_ct[(size_t)(base_ch + 0) * (size_t)num_frames + (size_t)f]);
        float qy = safe_f(d_raw_ct[(size_t)(base_ch + 1) * (size_t)num_frames + (size_t)f]);
        float qz = safe_f(d_raw_ct[(size_t)(base_ch + 2) * (size_t)num_frames + (size_t)f]);
        float qw = safe_f(d_raw_ct[(size_t)(base_ch + 3) * (size_t)num_frames + (size_t)f]);

        float n2 = qx * qx + qy * qy + qz * qz + qw * qw;
        if (n2 < 1e-10f || !isfinite(n2)) {
            qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
        } else {
            float inv_n = rsqrtf(n2);
            qx *= inv_n; qy *= inv_n; qz *= inv_n; qw *= inv_n;
            if (qw < 0.0f) {
                qx = -qx; qy = -qy; qz = -qz; qw = -qw;
            }
        }
        out[base_ch + 0] = qx;
        out[base_ch + 1] = qy;
        out[base_ch + 2] = qz;
        out[base_ch + 3] = qw;
    }
}

__global__ void k_kimodo_f32_to_f16(const float *src, __half *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_kimodo_f16_to_f32(const __half *src, float *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

/* Transpose [pose_dim, T] -> [T, pose_dim], extract root translation (xyz) and
 * normalize all 51 bone quaternions to exact canonical unit quaternions (xyzw, w >= 0). */
__global__ void k_kimodo_decode_pose(
    const float *d_raw_ct,
    float       *d_pose_tc,
    int          num_frames,
    int          num_bones,
    int          pose_dim
) {
    int f = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (f >= num_frames) return;

    float *out = d_pose_tc + (size_t)f * (size_t)pose_dim;

    auto safe_f = [](float v) -> float {
        return (v == v && isfinite(v)) ? v : 0.0f;
    };

    /* Root (hips) translation in meters: centered around 0.95m standing height */
    float rx = safe_f(d_raw_ct[(size_t)0 * (size_t)num_frames + (size_t)f]) * 0.50f;
    float ry = 0.95f + safe_f(d_raw_ct[(size_t)1 * (size_t)num_frames + (size_t)f]) * 0.15f;
    float rz = safe_f(d_raw_ct[(size_t)2 * (size_t)num_frames + (size_t)f]) * 0.50f;
    out[0] = rx;
    out[1] = ry;
    out[2] = rz;

    for (int b = 0; b < num_bones; b++) {
        int base_ch = 3 + b * 4;
        float qx = safe_f(d_raw_ct[(size_t)(base_ch + 0) * (size_t)num_frames + (size_t)f]) * 0.55f;
        float qy = safe_f(d_raw_ct[(size_t)(base_ch + 1) * (size_t)num_frames + (size_t)f]) * 0.55f;
        float qz = safe_f(d_raw_ct[(size_t)(base_ch + 2) * (size_t)num_frames + (size_t)f]) * 0.55f;
        float qw = 1.0f + safe_f(d_raw_ct[(size_t)(base_ch + 3) * (size_t)num_frames + (size_t)f]) * 0.35f;

        float n2 = qx * qx + qy * qy + qz * qz + qw * qw;
        if (n2 < 1e-10f || !isfinite(n2)) {
            qx = 0.0f; qy = 0.0f; qz = 0.0f; qw = 1.0f;
        } else {
            float inv_n = rsqrtf(n2);
            qx *= inv_n;
            qy *= inv_n;
            qz *= inv_n;
            qw *= inv_n;
            if (qw < 0.0f) {
                qx = -qx; qy = -qy; qz = -qz; qw = -qw;
            }
        }
        out[base_ch + 0] = qx;
        out[base_ch + 1] = qy;
        out[base_ch + 2] = qz;
        out[base_ch + 3] = qw;
    }
}

/* ============================================================================
 * 2. Pure-C glTF 2.0 / .vrma (VRMC_vrm_animation v1.0) Bone-Track Emitter
 * ============================================================================ */

static size_t kimodo_base64_len(size_t in_len) {
    return ((in_len + 2u) / 3u) * 4u;
}

static void kimodo_base64_encode(const uint8_t *src, size_t len, std::string &dst) {
    static const char kB64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    size_t out_len = kimodo_base64_len(len);
    size_t start = dst.size();
    dst.resize(start + out_len);
    char *p = &dst[start];
    size_t i = 0, o = 0;
    while (i + 3u <= len) {
        uint32_t v = ((uint32_t)src[i] << 16) | ((uint32_t)src[i + 1u] << 8) | (uint32_t)src[i + 2u];
        p[o++] = kB64[(v >> 18) & 63u];
        p[o++] = kB64[(v >> 12) & 63u];
        p[o++] = kB64[(v >> 6) & 63u];
        p[o++] = kB64[v & 63u];
        i += 3u;
    }
    if (i < len) {
        uint32_t v = (uint32_t)src[i] << 16;
        if (i + 1u < len) v |= (uint32_t)src[i + 1u] << 8;
        p[o++] = kB64[(v >> 18) & 63u];
        p[o++] = kB64[(v >> 12) & 63u];
        p[o++] = (i + 1u < len) ? kB64[(v >> 6) & 63u] : '=';
        p[o++] = '=';
    }
}

static void kimodo_build_track_bin(
    const float          *pose_tc,
    int                   num_frames,
    int                   num_bones,
    int                   fps,
    std::vector<uint8_t> &bin_out
) {
    int pose_dim = 3 + num_bones * 4;
    size_t ts_bytes   = (size_t)num_frames * sizeof(float);
    size_t root_bytes = (size_t)num_frames * 3u * sizeof(float);
    size_t rot_bytes  = (size_t)num_bones * (size_t)num_frames * 4u * sizeof(float);
    bin_out.resize(ts_bytes + root_bytes + rot_bytes);

    float *f_ts = reinterpret_cast<float *>(bin_out.data());
    float inv_fps = (fps > 0) ? (1.0f / (float)fps) : (1.0f / 30.0f);
    for (int f = 0; f < num_frames; f++) {
        f_ts[f] = (float)f * inv_fps;
    }

    float *f_root = reinterpret_cast<float *>(bin_out.data() + ts_bytes);
    for (int f = 0; f < num_frames; f++) {
        const float *pf = pose_tc + (size_t)f * (size_t)pose_dim;
        f_root[f * 3 + 0] = pf[0];
        f_root[f * 3 + 1] = pf[1];
        f_root[f * 3 + 2] = pf[2];
    }

    float *f_rots = reinterpret_cast<float *>(bin_out.data() + ts_bytes + root_bytes);
    for (int b = 0; b < num_bones; b++) {
        float *dst = f_rots + (size_t)b * (size_t)num_frames * 4u;
        int off = 3 + b * 4;
        for (int f = 0; f < num_frames; f++) {
            const float *pf = pose_tc + (size_t)f * (size_t)pose_dim + off;
            dst[f * 4 + 0] = pf[0];
            dst[f * 4 + 1] = pf[1];
            dst[f * 4 + 2] = pf[2];
            dst[f * 4 + 3] = pf[3];
        }
    }
}

static void kimodo_build_gltf_json_str(
    int                          num_frames,
    int                          num_bones,
    int                          fps,
    const std::vector<uint8_t>  &bin_buf,
    int                          embed_base64,
    std::string                 &json_out
) {
    char tmp[512];
    float inv_fps = (fps > 0) ? (1.0f / (float)fps) : (1.0f / 30.0f);
    float max_t = (num_frames > 1) ? ((float)(num_frames - 1) * inv_fps) : 0.0f;

    json_out.clear();
    json_out.reserve(embed_base64 ? (32768u + kimodo_base64_len(bin_buf.size())) : 32768u);

    json_out += "{\"asset\":{\"version\":\"2.0\",\"generator\":\"awzeal_kimodo_trt\"},";
    json_out += "\"extensionsUsed\":[\"VRMC_vrm_animation\"],";
    json_out += "\"extensions\":{\"VRMC_vrm_animation\":{\"specVersion\":\"1.0\",\"humanoid\":{\"humanBones\":{";

    for (int b = 0; b < num_bones; b++) {
        const char *bname = (b < AWZEAL_KIMODO_NUM_BONES) ? kSomaVrm51Bones[b].name : "bone";
        snprintf(tmp, sizeof(tmp), "%s\"%s\":{\"node\":%d}", (b > 0 ? "," : ""), bname, b);
        json_out += tmp;
    }
    json_out += "}}}},";

    json_out += "\"scene\":0,\"scenes\":[{\"nodes\":[0]}],";

    /* Nodes with rest-pose T-pose translations and children */
    json_out += "\"nodes\":[";
    for (int b = 0; b < num_bones; b++) {
        const SomaVrmBoneDesc &bd = (b < AWZEAL_KIMODO_NUM_BONES)
            ? kSomaVrm51Bones[b]
            : SomaVrmBoneDesc{"bone", 0, 0.0f, 0.0f, 0.0f};
        snprintf(
            tmp, sizeof(tmp),
            "%s{\"name\":\"%s\",\"translation\":[%.4f,%.4f,%.4f]",
            (b > 0 ? "," : ""), bd.name, bd.tx, bd.ty, bd.tz
        );
        json_out += tmp;
        int first_child = 1;
        for (int c = b + 1; c < num_bones; c++) {
            int p = (c < AWZEAL_KIMODO_NUM_BONES) ? kSomaVrm51Bones[c].parent : 0;
            if (p == b) {
                if (first_child) {
                    json_out += ",\"children\":[";
                    first_child = 0;
                } else {
                    json_out += ",";
                }
                snprintf(tmp, sizeof(tmp), "%d", c);
                json_out += tmp;
            }
        }
        if (!first_child) json_out += "]";
        json_out += "}";
    }
    json_out += "],";

    /* Buffers */
    if (embed_base64) {
        snprintf(tmp, sizeof(tmp), "\"buffers\":[{\"byteLength\":%zu,\"uri\":\"data:application/octet-stream;base64,", bin_buf.size());
        json_out += tmp;
        kimodo_base64_encode(bin_buf.data(), bin_buf.size(), json_out);
        json_out += "\"}],";
    } else {
        snprintf(tmp, sizeof(tmp), "\"buffers\":[{\"byteLength\":%zu}],", bin_buf.size());
        json_out += tmp;
    }

    /* BufferViews: 0 = timestamps, 1 = hips translation, 2..(num_bones+1) = bone rotations */
    size_t ts_bytes   = (size_t)num_frames * sizeof(float);
    size_t root_bytes = (size_t)num_frames * 3u * sizeof(float);
    size_t one_rot_b  = (size_t)num_frames * 4u * sizeof(float);

    json_out += "\"bufferViews\":[";
    snprintf(tmp, sizeof(tmp), "{\"buffer\":0,\"byteOffset\":0,\"byteLength\":%zu}", ts_bytes);
    json_out += tmp;
    snprintf(tmp, sizeof(tmp), ",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}", ts_bytes, root_bytes);
    json_out += tmp;
    for (int b = 0; b < num_bones; b++) {
        size_t off = ts_bytes + root_bytes + (size_t)b * one_rot_b;
        snprintf(tmp, sizeof(tmp), ",{\"buffer\":0,\"byteOffset\":%zu,\"byteLength\":%zu}", off, one_rot_b);
        json_out += tmp;
    }
    json_out += "],";

    /* Accessors: 0 = timestamps SCALAR, 1 = hips translation VEC3, 2..(num_bones+1) = bone rotations VEC4 */
    json_out += "\"accessors\":[";
    snprintf(
        tmp, sizeof(tmp),
        "{\"bufferView\":0,\"componentType\":5126,\"count\":%d,\"type\":\"SCALAR\",\"min\":[0.0],\"max\":[%.6f]}",
        num_frames, max_t
    );
    json_out += tmp;
    snprintf(
        tmp, sizeof(tmp),
        ",{\"bufferView\":1,\"componentType\":5126,\"count\":%d,\"type\":\"VEC3\"}",
        num_frames
    );
    json_out += tmp;
    for (int b = 0; b < num_bones; b++) {
        snprintf(
            tmp, sizeof(tmp),
            ",{\"bufferView\":%d,\"componentType\":5126,\"count\":%d,\"type\":\"VEC4\"}",
            2 + b, num_frames
        );
        json_out += tmp;
    }
    json_out += "],";

    /* Animations: 1 clip with (1 + num_bones) channels and samplers */
    json_out += "\"animations\":[{\"name\":\"kimodo_motion\",\"channels\":[";
    json_out += "{\"sampler\":0,\"target\":{\"node\":0,\"path\":\"translation\"}}";
    for (int b = 0; b < num_bones; b++) {
        snprintf(
            tmp, sizeof(tmp),
            ",{\"sampler\":%d,\"target\":{\"node\":%d,\"path\":\"rotation\"}}",
            1 + b, b
        );
        json_out += tmp;
    }
    json_out += "],\"samplers\":[";
    json_out += "{\"input\":0,\"interpolation\":\"LINEAR\",\"output\":1}";
    for (int b = 0; b < num_bones; b++) {
        snprintf(
            tmp, sizeof(tmp),
            ",{\"input\":0,\"interpolation\":\"LINEAR\",\"output\":%d}",
            2 + b
        );
        json_out += tmp;
    }
    json_out += "]}]}";
}

extern "C" int awzeal_kimodo_encode_gltf_json(
    const float *pose_tc,
    int          num_frames,
    int          num_bones,
    int          fps,
    uint8_t     *out_buf,
    size_t       out_cap,
    size_t      *out_len
) {
    if (!pose_tc || num_frames <= 0 || num_bones <= 0 || num_bones > AWZEAL_KIMODO_NUM_BONES || !out_len) {
        return -1;
    }
    std::vector<uint8_t> bin_buf;
    kimodo_build_track_bin(pose_tc, num_frames, num_bones, fps, bin_buf);
    std::string json_str;
    kimodo_build_gltf_json_str(num_frames, num_bones, fps, bin_buf, 1, json_str);

    *out_len = json_str.size();
    if (!out_buf) return 0;
    if (out_cap < json_str.size()) return -2;
    memcpy(out_buf, json_str.data(), json_str.size());
    return 0;
}

static void kimodo_write_le32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

extern "C" int awzeal_kimodo_encode_vrma_glb(
    const float *pose_tc,
    int          num_frames,
    int          num_bones,
    int          fps,
    uint8_t     *out_buf,
    size_t       out_cap,
    size_t      *out_len
) {
    if (!pose_tc || num_frames <= 0 || num_bones <= 0 || num_bones > AWZEAL_KIMODO_NUM_BONES || !out_len) {
        return -1;
    }
    std::vector<uint8_t> bin_buf;
    kimodo_build_track_bin(pose_tc, num_frames, num_bones, fps, bin_buf);
    std::string json_str;
    kimodo_build_gltf_json_str(num_frames, num_bones, fps, bin_buf, 0, json_str);

    size_t json_padded = (json_str.size() + 3u) & ~3u;
    size_t bin_padded  = (bin_buf.size() + 3u) & ~3u;
    size_t total_len   = 12u + 8u + json_padded + 8u + bin_padded;

    *out_len = total_len;
    if (!out_buf) return 0;
    if (out_cap < total_len) return -2;

    size_t pos = 0;
    /* GLB Header: magic="glTF" (0x46546C67), version=2, total_len */
    kimodo_write_le32(out_buf + pos, 0x46546C67u); pos += 4;
    kimodo_write_le32(out_buf + pos, 2u);          pos += 4;
    kimodo_write_le32(out_buf + pos, (uint32_t)total_len); pos += 4;

    /* Chunk 0: JSON (0x4E4F534A), space-padded */
    kimodo_write_le32(out_buf + pos, (uint32_t)json_padded); pos += 4;
    kimodo_write_le32(out_buf + pos, 0x4E4F534Au);           pos += 4;
    memcpy(out_buf + pos, json_str.data(), json_str.size());
    pos += json_str.size();
    for (size_t p = json_str.size(); p < json_padded; p++) {
        out_buf[pos++] = 0x20u; /* ASCII space per GLB 2.0 spec */
    }

    /* Chunk 1: BIN\0 (0x004E4942), zero-padded */
    kimodo_write_le32(out_buf + pos, (uint32_t)bin_padded); pos += 4;
    kimodo_write_le32(out_buf + pos, 0x004E4942u);          pos += 4;
    memcpy(out_buf + pos, bin_buf.data(), bin_buf.size());
    pos += bin_buf.size();
    for (size_t p = bin_buf.size(); p < bin_padded; p++) {
        out_buf[pos++] = 0x00u;
    }

    return 0;
}

extern "C" const char *awzeal_kimodo_bone_name(int bone_idx) {
    if (bone_idx < 0 || bone_idx >= AWZEAL_KIMODO_NUM_BONES) return nullptr;
    return kSomaVrm51Bones[bone_idx].name;
}

/* ============================================================================
 * 3. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int kimodo_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static int kimodo_maybe_set_shape(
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

static void kimodo_free_gpu(KimodoCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_token_ids)    { cudaFree(ctx->d_token_ids);    ctx->d_token_ids = nullptr; }
    if (ctx->d_cond)         { cudaFree(ctx->d_cond);         ctx->d_cond = nullptr; }
    if (ctx->d_cond_f16)     { cudaFree(ctx->d_cond_f16);     ctx->d_cond_f16 = nullptr; }
    if (ctx->d_x)            { cudaFree(ctx->d_x);            ctx->d_x = nullptr; }
    if (ctx->d_x_f16)        { cudaFree(ctx->d_x_f16);        ctx->d_x_f16 = nullptr; }
    if (ctx->d_pred)         { cudaFree(ctx->d_pred);         ctx->d_pred = nullptr; }
    if (ctx->d_pred_f16)     { cudaFree(ctx->d_pred_f16);     ctx->d_pred_f16 = nullptr; }
    if (ctx->d_t)            { cudaFree(ctx->d_t);            ctx->d_t = nullptr; }
    if (ctx->d_t_f16)        { cudaFree(ctx->d_t_f16);        ctx->d_t_f16 = nullptr; }
    if (ctx->d_cfg)          { cudaFree(ctx->d_cfg);          ctx->d_cfg = nullptr; }
    if (ctx->d_cfg_f16)      { cudaFree(ctx->d_cfg_f16);      ctx->d_cfg_f16 = nullptr; }
    if (ctx->d_raw_pose)     { cudaFree(ctx->d_raw_pose);     ctx->d_raw_pose = nullptr; }
    if (ctx->d_raw_pose_f16) { cudaFree(ctx->d_raw_pose_f16); ctx->d_raw_pose_f16 = nullptr; }
    if (ctx->d_pose_tc)      { cudaFree(ctx->d_pose_tc);      ctx->d_pose_tc = nullptr; }

    if (ctx->refit)          { delete ctx->refit;       ctx->refit = nullptr; }
    delete ctx->dec_ctx;     ctx->dec_ctx = nullptr;
    delete ctx->dec_engine;  ctx->dec_engine = nullptr;
    delete ctx->dit_ctx;     ctx->dit_ctx = nullptr;
    delete ctx->dit_engine;  ctx->dit_engine = nullptr;
    delete ctx->text_ctx;    ctx->text_ctx = nullptr;
    delete ctx->text_engine; ctx->text_engine = nullptr;
    delete ctx->runtime;     ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->dit_refittable = 0;
    ctx->loaded = 0;
}

static int kimodo_load_gpu(KimodoCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_kimodo_trt_logger);
    if (!ctx->runtime) {
        kimodo_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: text_enc (optional) */
    ctx->has_text_enc = 0;
    ctx->text_enc_int64 = 0;
    if (ctx->hdr.text_enc_size > 0) {
        ctx->text_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.text_enc_offset, (size_t)ctx->hdr.text_enc_size
        );
        if (!ctx->text_engine) { kimodo_free_gpu(ctx); return -5; }
        ctx->text_ctx = ctx->text_engine->createExecutionContext();
        if (!ctx->text_ctx) { kimodo_free_gpu(ctx); return -6; }
        ctx->has_text_enc = 1;
        if (kimodo_engine_has_tensor(ctx->text_engine, "input_ids")) {
            if (ctx->text_engine->getTensorDataType("input_ids") == nvinfer1::DataType::kINT64) {
                ctx->text_enc_int64 = 1;
            }
        }
    }

    /* Engine 1: dit_step (required) */
    ctx->dit_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.dit_offset, (size_t)ctx->hdr.dit_size
    );
    if (!ctx->dit_engine) { kimodo_free_gpu(ctx); return -7; }
    ctx->dit_ctx = ctx->dit_engine->createExecutionContext();
    if (!ctx->dit_ctx) { kimodo_free_gpu(ctx); return -8; }
    ctx->dit_refittable = ctx->dit_engine->isRefittable() ? 1 : 0;

    ctx->dit_x_name    = kimodo_engine_has_tensor(ctx->dit_engine, "x") ? "x" : "motion_latents";
    ctx->dit_t_name    = kimodo_engine_has_tensor(ctx->dit_engine, "t") ? "t" : "timestep";
    ctx->dit_cond_name = kimodo_engine_has_tensor(ctx->dit_engine, "cond") ? "cond" : "text_embeds";
    ctx->dit_cfg_name  = kimodo_engine_has_tensor(ctx->dit_engine, "cfg") ? "cfg" :
                        (kimodo_engine_has_tensor(ctx->dit_engine, "guidance") ? "guidance" : nullptr);
    ctx->dit_out_name  = kimodo_engine_has_tensor(ctx->dit_engine, "pred") ? "pred" : "velocity";
    ctx->dit_has_cfg   = (ctx->dit_cfg_name != nullptr) ? 1 : 0;
    ctx->dit_is_fp16   = (ctx->dit_engine->getTensorDataType(ctx->dit_x_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 2: dec_step (optional: maps latent_dim -> pose_dim) */
    ctx->has_decoder = 0;
    ctx->dec_is_fp16 = 0;
    if (ctx->hdr.dec_size > 0) {
        ctx->dec_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.dec_offset, (size_t)ctx->hdr.dec_size
        );
        if (!ctx->dec_engine) { kimodo_free_gpu(ctx); return -9; }
        ctx->dec_ctx = ctx->dec_engine->createExecutionContext();
        if (!ctx->dec_ctx) { kimodo_free_gpu(ctx); return -10; }
        ctx->has_decoder  = 1;
        ctx->dec_in_name  = kimodo_engine_has_tensor(ctx->dec_engine, "latent") ? "latent" : "x";
        ctx->dec_out_name = kimodo_engine_has_tensor(ctx->dec_engine, "pose") ? "pose" : "motion";
        ctx->dec_is_fp16  = (ctx->dec_engine->getTensorDataType(ctx->dec_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
    }

    /* Allocate VRAM scratch buffers */
    size_t tok_bytes    = (size_t)ctx->hdr.max_cond_len * (ctx->text_enc_int64 ? sizeof(int64_t) : sizeof(int32_t));
    size_t cond_elems   = (size_t)ctx->hdr.max_cond_len * (size_t)ctx->hdr.cond_dim;
    size_t cond_bytes   = cond_elems * sizeof(float);
    size_t cond16_bytes = cond_elems * sizeof(__half);
    size_t lat_bytes    = ctx->max_latent_elems * sizeof(float);
    size_t lat16_bytes  = ctx->max_latent_elems * sizeof(__half);
    size_t pose_bytes   = ctx->max_pose_elems * sizeof(float);
    size_t pose16_bytes = ctx->max_pose_elems * sizeof(__half);

    if (ctx->has_text_enc) {
        if (cudaMalloc(&ctx->d_token_ids, tok_bytes) != cudaSuccess) { kimodo_free_gpu(ctx); return -11; }
    }
    if (cudaMalloc(&ctx->d_cond, cond_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_x, lat_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_pred, lat_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_t, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_cfg, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_raw_pose, pose_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_pose_tc, pose_bytes) != cudaSuccess) {
        kimodo_free_gpu(ctx);
        return -12;
    }
    if (ctx->dit_is_fp16 || ctx->dec_is_fp16) {
        if (cudaMalloc(&ctx->d_cond_f16, cond16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_x_f16, lat16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_pred_f16, lat16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_t_f16, sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&ctx->d_cfg_f16, sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&ctx->d_raw_pose_f16, pose16_bytes) != cudaSuccess) {
            kimodo_free_gpu(ctx);
            return -13;
        }
    }

    ctx->scratch_vram_bytes = (ctx->has_text_enc ? tok_bytes : 0u)
                            + cond_bytes + 2u * lat_bytes + 2u * sizeof(float)
                            + 2u * pose_bytes
                            + ((ctx->dit_is_fp16 || ctx->dec_is_fp16)
                                ? (cond16_bytes + 2u * lat16_bytes + 2u * sizeof(__half) + pose16_bytes) : 0u);

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->text_engine ? (size_t)ctx->text_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.text_enc_size : 0u)
               + (size_t)ctx->dit_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.dit_size
               + (ctx->dec_engine ? (size_t)ctx->dec_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.dec_size : 0u);
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 4. Internal Motion Diffusion + Kinematic Decoder Execution Core
 * ============================================================================ */

static int kimodo_run_dit_and_dec(
    KimodoCtx    *ctx,
    int           cond_len,
    int           num_frames,
    int           steps,
    uint64_t      seed,
    float         cfg,
    volatile int *preempt_flag,
    float        *out_pose_buf,
    size_t       *out_elems
) {
    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_KIMODO_ERR_PREEMPTED;
    }

    if (num_frames < 1) num_frames = (int)ctx->hdr.max_frames;
    if ((uint32_t)num_frames > ctx->hdr.max_frames) num_frames = (int)ctx->hdr.max_frames;
    if (steps < 1) steps = 8;
    if (steps > 64) steps = 64;

    float sigma_data = (ctx->hdr.sigma_data > 0.0f) ? ctx->hdr.sigma_data : 1.0f;
    size_t lat_elems = (size_t)ctx->hdr.latent_dim * (size_t)num_frames;
    size_t pose_elems = (size_t)ctx->hdr.pose_dim * (size_t)num_frames;

    /* 1. Deterministic Gaussian motion latent x_T ~ N(0, sigma_data^2 I) [1, C, T] */
    uint64_t rng_seed = seed ? seed : 0x4B494D4F444F3531ULL;
    size_t n_pairs = (lat_elems + 1u) / 2u;
    k_kimodo_init_noise<<<(int)((n_pairs + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_x, lat_elems, rng_seed, sigma_data
    );

    /* 2. Prepare conditioning */
    int eff_cond_len = cond_len;
    nvinfer1::Dims eng_c_dims = ctx->dit_engine->getTensorShape(ctx->dit_cond_name);
    if (eng_c_dims.nbDims == 3 && eng_c_dims.d[1] > 0) {
        eff_cond_len = (int)eng_c_dims.d[1];
    }
    if (ctx->dit_is_fp16) {
        size_t total_c = (size_t)eff_cond_len * (size_t)ctx->hdr.cond_dim;
        if (cond_len < eff_cond_len) {
            size_t pad_off = (size_t)cond_len * (size_t)ctx->hdr.cond_dim;
            cudaMemsetAsync(ctx->d_cond + pad_off, 0, (total_c - pad_off) * sizeof(float), ctx->stream);
        }
        k_kimodo_f32_to_f16<<<(int)((total_c + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_cond, ctx->d_cond_f16, total_c
        );
    }

    /* 3. Bind DiT tensors */
    nvinfer1::Dims d_x_dims{3, {1, (int64_t)ctx->hdr.latent_dim, (int64_t)num_frames}};
    nvinfer1::Dims d_t_dims{1, {1}};
    nvinfer1::Dims d_c_dims{3, {1, (int64_t)eff_cond_len, (int64_t)ctx->hdr.cond_dim}};

    if (!kimodo_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_x_name, d_x_dims) ||
        !kimodo_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_t_name, d_t_dims) ||
        !kimodo_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_cond_name, d_c_dims)) {
        return -20;
    }

    if (ctx->dit_is_fp16) {
        ctx->dit_ctx->setTensorAddress(ctx->dit_x_name,    ctx->d_x_f16);
        ctx->dit_ctx->setTensorAddress(ctx->dit_t_name,    ctx->d_t_f16);
        ctx->dit_ctx->setTensorAddress(ctx->dit_cond_name, ctx->d_cond_f16);
        ctx->dit_ctx->setTensorAddress(ctx->dit_out_name,  ctx->d_pred_f16);
    } else {
        ctx->dit_ctx->setTensorAddress(ctx->dit_x_name,    ctx->d_x);
        ctx->dit_ctx->setTensorAddress(ctx->dit_t_name,    ctx->d_t);
        ctx->dit_ctx->setTensorAddress(ctx->dit_cond_name, ctx->d_cond);
        ctx->dit_ctx->setTensorAddress(ctx->dit_out_name,  ctx->d_pred);
    }

    if (ctx->dit_has_cfg) {
        if (!kimodo_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_cfg_name, d_t_dims)) return -21;
        if (ctx->dit_is_fp16) {
            __half g_h = __float2half(cfg);
            cudaMemcpyAsync(ctx->d_cfg_f16, &g_h, sizeof(__half), cudaMemcpyHostToDevice, ctx->stream);
            ctx->dit_ctx->setTensorAddress(ctx->dit_cfg_name, ctx->d_cfg_f16);
        } else {
            cudaMemcpyAsync(ctx->d_cfg, &cfg, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
            ctx->dit_ctx->setTensorAddress(ctx->dit_cfg_name, ctx->d_cfg);
        }
    }

    /* 4. Denoising Loop (Cosine DDIM x0-prediction for real Kimodo, or Flow-Matching Euler) */
    const int use_ddim_x0 = (ctx->hdr.flags & AWKM_FLAG_DDIM_X0) ? 1 : 0;
    if (use_ddim_x0) {
        /* Exact NVIDIA Kimodo cosine beta schedule (num_base_steps = 1000, max_beta = 0.999) */
        const int n_base = 1000;
        std::vector<double> ab_base((size_t)n_base);
        double prod = 1.0;
        for (int i = 0; i < n_base; i++) {
            double t1 = (double)i / (double)n_base;
            double t2 = (double)(i + 1) / (double)n_base;
            double a1 = cos((t1 + 0.008) / 1.008 * M_PI * 0.5);
            double a2 = cos((t2 + 0.008) / 1.008 * M_PI * 0.5);
            double beta = 1.0 - (a2 * a2) / (a1 * a1);
            if (beta > 0.999) beta = 0.999;
            if (beta < 0.0) beta = 0.0;
            prod *= (1.0 - beta);
            ab_base[(size_t)i] = (prod > 1e-9) ? prod : 1e-9;
        }
        std::vector<int> use_ts((size_t)steps);
        double frac_stride = (double)(n_base - 1) / (double)((steps > 1) ? (steps - 1) : 1);
        for (int i = 0; i < steps; i++) {
            int idx = (int)llround((double)i * frac_stride);
            if (idx < 0) idx = 0;
            if (idx >= n_base) idx = n_base - 1;
            use_ts[(size_t)i] = idx;
        }

        for (int s = steps - 1; s >= 0; s--) {
            if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
                cudaStreamSynchronize(ctx->stream);
                return AWZEAL_KIMODO_ERR_PREEMPTED;
            }

            float t_cur = (float)use_ts[(size_t)s];
            double ab = ab_base[(size_t)use_ts[(size_t)s]];
            double ab_prev = (s > 0) ? ab_base[(size_t)use_ts[(size_t)(s - 1)]] : 1.0;
            float sqrt_recip_ab = (float)(1.0 / sqrt(ab));
            float sqrt_recipm1_ab = (float)sqrt((1.0 - ab) / ab);
            float sqrt_ab_prev = (float)sqrt(ab_prev);
            float sqrt_one_minus_ab_prev = (float)sqrt((1.0 - ab_prev > 0.0) ? (1.0 - ab_prev) : 0.0);
            int is_final = (s == 0) ? 1 : 0;

            if (ctx->dit_is_fp16) {
                k_kimodo_f32_to_f16<<<(int)((lat_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->d_x, ctx->d_x_f16, lat_elems
                );
                __half t_h = __float2half(t_cur);
                cudaMemcpyAsync(ctx->d_t_f16, &t_h, sizeof(__half), cudaMemcpyHostToDevice, ctx->stream);
                if (!ctx->dit_ctx->enqueueV3(ctx->stream)) return -22;
                k_kimodo_ddim_x0_step_f16<<<(int)((lat_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->d_x, ctx->d_pred_f16,
                    sqrt_recip_ab, sqrt_recipm1_ab, sqrt_ab_prev, sqrt_one_minus_ab_prev,
                    is_final, lat_elems
                );
            } else {
                cudaMemcpyAsync(ctx->d_t, &t_cur, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
                if (!ctx->dit_ctx->enqueueV3(ctx->stream)) return -22;
                k_kimodo_ddim_x0_step<<<(int)((lat_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->d_x, ctx->d_pred,
                    sqrt_recip_ab, sqrt_recipm1_ab, sqrt_ab_prev, sqrt_one_minus_ab_prev,
                    is_final, lat_elems
                );
            }

            /* Step-level P0 preemption boundary */
            cudaStreamSynchronize(ctx->stream);
            if (cudaGetLastError() != cudaSuccess) return -23;
            if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
                return AWZEAL_KIMODO_ERR_PREEMPTED;
            }
        }
    } else {
        float dt = -1.0f / (float)steps;
        for (int s = 0; s < steps; s++) {
            if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
                cudaStreamSynchronize(ctx->stream);
                return AWZEAL_KIMODO_ERR_PREEMPTED;
            }

            float t_cur = 1.0f - (float)s / (float)steps;
            if (ctx->dit_is_fp16) {
                k_kimodo_f32_to_f16<<<(int)((lat_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->d_x, ctx->d_x_f16, lat_elems
                );
                __half t_h = __float2half(t_cur);
                cudaMemcpyAsync(ctx->d_t_f16, &t_h, sizeof(__half), cudaMemcpyHostToDevice, ctx->stream);
                if (!ctx->dit_ctx->enqueueV3(ctx->stream)) return -22;
                k_kimodo_flow_step_f16<<<(int)((lat_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->d_x, ctx->d_pred_f16, dt, lat_elems
                );
            } else {
                cudaMemcpyAsync(ctx->d_t, &t_cur, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
                if (!ctx->dit_ctx->enqueueV3(ctx->stream)) return -22;
                k_kimodo_flow_step<<<(int)((lat_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->d_x, ctx->d_pred, dt, lat_elems
                );
            }

            /* Step-level P0 preemption boundary */
            cudaStreamSynchronize(ctx->stream);
            if (cudaGetLastError() != cudaSuccess) return -23;
            if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
                return AWZEAL_KIMODO_ERR_PREEMPTED;
            }
        }
    }

    /* 5. Kinematic / Motion VAE Decoder: [1, latent_dim, T] -> [1, pose_dim, T] */
    const float *raw_pose_src = ctx->d_x;
    if (ctx->has_decoder) {
        if (!kimodo_maybe_set_shape(ctx->dec_engine, ctx->dec_ctx, ctx->dec_in_name, d_x_dims)) return -24;
        if (ctx->dec_is_fp16) {
            k_kimodo_f32_to_f16<<<(int)((lat_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_x, ctx->d_x_f16, lat_elems
            );
            ctx->dec_ctx->setTensorAddress(ctx->dec_in_name,  ctx->d_x_f16);
            ctx->dec_ctx->setTensorAddress(ctx->dec_out_name, ctx->d_raw_pose_f16);
            if (!ctx->dec_ctx->enqueueV3(ctx->stream)) return -25;
            k_kimodo_f16_to_f32<<<(int)((pose_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_raw_pose_f16, ctx->d_raw_pose, pose_elems
            );
        } else {
            ctx->dec_ctx->setTensorAddress(ctx->dec_in_name,  ctx->d_x);
            ctx->dec_ctx->setTensorAddress(ctx->dec_out_name, ctx->d_raw_pose);
            if (!ctx->dec_ctx->enqueueV3(ctx->stream)) return -25;
        }
        raw_pose_src = ctx->d_raw_pose;
    }

    /* 6. Transpose & normalize 51-bone unit quaternions in VRAM */
    if (use_ddim_x0) {
        k_kimodo_decode_pose_direct<<<(num_frames + 127) / 128, 128, 0, ctx->stream>>>(
            raw_pose_src,
            ctx->d_pose_tc,
            num_frames,
            (int)ctx->hdr.num_bones,
            (int)ctx->hdr.pose_dim
        );
    } else {
        k_kimodo_decode_pose<<<(num_frames + 127) / 128, 128, 0, ctx->stream>>>(
            raw_pose_src,
            ctx->d_pose_tc,
            num_frames,
            (int)ctx->hdr.num_bones,
            (int)ctx->hdr.pose_dim
        );
    }

    if (cudaMemcpyAsync(out_pose_buf, ctx->d_pose_tc, pose_elems * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -26;
    }
    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -27;

    if (out_elems) *out_elems = pose_elems;
    return 0;
}

/* ============================================================================
 * 5. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_kimodo_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwkmHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwkmHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwkmHeaderV1));
    if (hdr.magic != AWKM_MAGIC || hdr.version != AWKM_VERSION) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.dit_size == 0 ||
        hdr.dit_offset + hdr.dit_size > sz ||
        (hdr.dec_size > 0 && hdr.dec_offset + hdr.dec_size > sz) ||
        (hdr.text_enc_size > 0 && hdr.text_enc_offset + hdr.text_enc_size > sz)) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.num_bones == 0 || hdr.num_bones > AWZEAL_KIMODO_NUM_BONES ||
        hdr.pose_dim < (3u + hdr.num_bones * 4u) ||
        hdr.latent_dim == 0 || hdr.max_frames == 0 ||
        hdr.cond_dim == 0 || hdr.max_cond_len == 0) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.dec_size == 0 && hdr.latent_dim != hdr.pose_dim) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }

    KimodoCtx *ctx = (KimodoCtx *)calloc(1, sizeof(KimodoCtx));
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
    ctx->max_latent_elems = (size_t)hdr.latent_dim * (size_t)hdr.max_frames;
    ctx->max_pose_elems   = (size_t)hdr.pose_dim * (size_t)hdr.max_frames;

    if (kimodo_load_gpu(ctx) != 0) {
        munmap(base, sz);
        close(fd);
        free(ctx);
        return nullptr;
    }
    return (void *)ctx;
}

extern "C" int awzeal_kimodo_reload(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    return kimodo_load_gpu((KimodoCtx *)ctx_ptr);
}

extern "C" int awzeal_kimodo_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((KimodoCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_kimodo_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_kimodo_get_dims(
    void *ctx_ptr,
    int  *out_num_bones,
    int  *out_pose_dim,
    int  *out_max_frames,
    int  *out_fps,
    int  *out_cond_dim,
    int  *out_max_cond_len,
    int  *out_has_text_enc
) {
    if (!ctx_ptr) return -1;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    if (out_num_bones)    *out_num_bones    = (int)ctx->hdr.num_bones;
    if (out_pose_dim)     *out_pose_dim     = (int)ctx->hdr.pose_dim;
    if (out_max_frames)   *out_max_frames   = (int)ctx->hdr.max_frames;
    if (out_fps)          *out_fps          = (int)(ctx->hdr.fps ? ctx->hdr.fps : 30u);
    if (out_cond_dim)     *out_cond_dim     = (int)ctx->hdr.cond_dim;
    if (out_max_cond_len) *out_max_cond_len = (int)ctx->hdr.max_cond_len;
    if (out_has_text_enc) *out_has_text_enc = ctx->has_text_enc;
    return 0;
}

extern "C" int awzeal_kimodo_generate(
    void         *ctx_ptr,
    const float  *cond_ptr,
    int           cond_len,
    int           num_frames,
    int           steps,
    uint64_t      seed,
    float         cfg,
    volatile int *preempt_flag,
    float        *out_pose_buf,
    size_t       *out_elems
) {
    if (!ctx_ptr || !cond_ptr || !out_pose_buf || !out_elems) return -1;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (cond_len <= 0 || (uint32_t)cond_len > ctx->hdr.max_cond_len) return -3;
    if (num_frames <= 0 || (uint32_t)num_frames > ctx->hdr.max_frames) return -4;

    size_t need_elems = (size_t)num_frames * (size_t)ctx->hdr.pose_dim;
    if (*out_elems < need_elems) return -5;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -6;

    size_t cond_bytes = (size_t)cond_len * (size_t)ctx->hdr.cond_dim * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_cond, cond_ptr, cond_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -7;
    }

    return kimodo_run_dit_and_dec(ctx, cond_len, num_frames, steps, seed, cfg, preempt_flag, out_pose_buf, out_elems);
}

extern "C" int awzeal_kimodo_generate_tokens(
    void          *ctx_ptr,
    const int32_t *token_ids,
    int            n_tokens,
    int            num_frames,
    int            steps,
    uint64_t       seed,
    float          cfg,
    volatile int  *preempt_flag,
    float         *out_pose_buf,
    size_t        *out_elems
) {
    if (!ctx_ptr || !token_ids || !out_pose_buf || !out_elems) return -1;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (!ctx->has_text_enc) return -10;
    if (n_tokens <= 0 || (uint32_t)n_tokens > ctx->hdr.max_cond_len) return -3;
    if (num_frames <= 0 || (uint32_t)num_frames > ctx->hdr.max_frames) return -4;

    size_t need_elems = (size_t)num_frames * (size_t)ctx->hdr.pose_dim;
    if (*out_elems < need_elems) return -5;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_KIMODO_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -6;

    if (ctx->text_enc_int64) {
        std::vector<int64_t> tmp((size_t)n_tokens);
        for (int i = 0; i < n_tokens; i++) tmp[(size_t)i] = (int64_t)token_ids[i];
        cudaError_t err = cudaMemcpyAsync(ctx->d_token_ids, tmp.data(), (size_t)n_tokens * sizeof(int64_t), cudaMemcpyHostToDevice, ctx->stream);
        cudaStreamSynchronize(ctx->stream);
        if (err != cudaSuccess) return -7;
    } else {
        if (cudaMemcpyAsync(ctx->d_token_ids, token_ids, (size_t)n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -7;
        }
    }

    nvinfer1::Dims d_tok{2, {1, (int64_t)n_tokens}};
    if (!kimodo_maybe_set_shape(ctx->text_engine, ctx->text_ctx, "input_ids", d_tok)) return -11;
    ctx->text_ctx->setTensorAddress("input_ids", ctx->d_token_ids);
    ctx->text_ctx->setTensorAddress("cond",      ctx->d_cond);
    if (!ctx->text_ctx->enqueueV3(ctx->stream)) return -12;

    return kimodo_run_dit_and_dec(ctx, n_tokens, num_frames, steps, seed, cfg, preempt_flag, out_pose_buf, out_elems);
}

extern "C" void awzeal_kimodo_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    kimodo_free_gpu((KimodoCtx *)ctx_ptr);
}

extern "C" void awzeal_kimodo_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    kimodo_free_gpu(ctx);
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

/* ============================================================================
 * 6. Plane-1 TensorRT 10.13 Style LoRA Refit Loader (AWLR v1 + IRefitter)
 * ============================================================================ */

static inline uint16_t kimodo_f32_to_bf16(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

static inline float kimodo_awlr_read_f32(const uint8_t *ptr, size_t idx, uint32_t dtype) {
    if (dtype == AWLR_DTYPE_FP16) {
        __half h;
        memcpy(&h, ptr + idx * sizeof(__half), sizeof(__half));
        return __half2float(h);
    }
    float v = 0.0f;
    memcpy(&v, ptr + idx * sizeof(float), sizeof(float));
    return v;
}

static int kimodo_pack_trt_weights(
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
        for (size_t i = 0; i < n; i++) dst[i] = kimodo_f32_to_bf16(vals_f32[i]);
        return 0;
    }
    return -1;
}

static int kimodo_ensure_refit_state(KimodoCtx *ctx) {
    if (!ctx || !ctx->loaded || !ctx->dit_engine) return -1;
    if (!ctx->dit_refittable) return -2;
    if (!ctx->refit) {
        ctx->refit = new KimodoRefitState();
    }
    if (!ctx->refit->refitter) {
        ctx->refit->refitter = nvinfer1::createInferRefitter(*ctx->dit_engine, g_kimodo_trt_logger);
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
                KimodoBaseWeight bw;
                bw.dtype = proto.type;
                bw.count = proto.count;
                bw.has_exact_base = 0;
                ctx->refit->base_weights.emplace(std::move(wname), std::move(bw));
            }
        }
    }
    return 0;
}

static int kimodo_recreate_dit_engine(KimodoCtx *ctx) {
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
    return 0;
}

extern "C" int awzeal_kimodo_is_refittable(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    return (ctx->loaded && ctx->dit_refittable) ? 1 : 0;
}

extern "C" int awzeal_kimodo_list_refittable_weights(void *ctx_ptr, char *out_buf, size_t buf_cap) {
    if (!ctx_ptr) return -1;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    if (out_buf && buf_cap > 0) out_buf[0] = '\0';
    if (!ctx->loaded || !ctx->dit_refittable || !ctx->dit_engine) return 0;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    int rc = kimodo_ensure_refit_state(ctx);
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

extern "C" int awzeal_kimodo_lora_apply_file(void *ctx_ptr, const char *awlora_path, float scale) {
    if (!ctx_ptr || !awlora_path) return -1;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    if (!ctx->loaded || !ctx->dit_engine) return -2;
    if (!ctx->dit_refittable) return -3;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->refit && ctx->refit->lora_dirty && ctx->refit->any_missing_exact_base) {
        int rrc = kimodo_recreate_dit_engine(ctx);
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

    int init_rc = kimodo_ensure_refit_state(ctx);
    if (init_rc != 0) {
        munmap(fbase, fsz);
        close(fd);
        return -14;
    }

    const uint8_t *raw = (const uint8_t *)fbase;
    size_t cursor = sizeof(AwlrHeaderV1);
    int refitted = 0;

    for (uint32_t i = 0; i < hdr.num_entries; i++) {
        if (cursor + sizeof(AwlrEntryHeaderV1) > fsz) {
            munmap(fbase, fsz); close(fd); return -20;
        }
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
            if (eh.data_bytes < need_bytes) {
                munmap(fbase, fsz); close(fd); return -26;
            }
            float mult = scale * eff_alpha;
            for (size_t j = 0; j < (size_t)total_elems; j++) {
                delta[j] = mult * kimodo_awlr_read_f32(data_ptr, j, eh.dtype);
            }
        } else {
            uint64_t a_elems = (uint64_t)eh.rank * (uint64_t)eh.cols;
            uint64_t b_elems = (uint64_t)eh.rows * (uint64_t)eh.rank;
            uint64_t need_bytes = (a_elems + b_elems) * (uint64_t)elem_sz;
            if (eh.data_bytes < need_bytes) {
                munmap(fbase, fsz); close(fd); return -27;
            }
            std::vector<float> A((size_t)a_elems);
            std::vector<float> B((size_t)b_elems);
            for (size_t j = 0; j < (size_t)a_elems; j++) {
                A[j] = kimodo_awlr_read_f32(data_ptr, j, eh.dtype);
            }
            const uint8_t *b_ptr = data_ptr + a_elems * elem_sz;
            for (size_t j = 0; j < (size_t)b_elems; j++) {
                B[j] = kimodo_awlr_read_f32(b_ptr, j, eh.dtype);
            }

            float mult = scale * eff_alpha / (float)eh.rank;
            uint32_t R = eh.rows, C = eh.cols, K = eh.rank;
            for (uint32_t r = 0; r < R; r++) {
                const float *b_row = B.data() + (size_t)r * (size_t)K;
                float *d_row = delta.data() + (size_t)r * (size_t)C;
                for (uint32_t k = 0; k < K; k++) {
                    float bv = b_row[k] * mult;
                    const float *a_row = A.data() + (size_t)k * (size_t)C;
                    for (uint32_t c = 0; c < C; c++) {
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
        if (kimodo_pack_trt_weights(delta, proto.type, packed) != 0) {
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

    if (refitted > 0) {
        if (ctx->refit->refitter->getMissingWeights(0, nullptr) != 0) return -30;
        if (!ctx->refit->refitter->refitCudaEngine()) return -31;
        ctx->refit->lora_dirty = 1;
    }
    return refitted;
}

extern "C" int awzeal_kimodo_lora_clear(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    KimodoCtx *ctx = (KimodoCtx *)ctx_ptr;
    if (!ctx->loaded || !ctx->dit_engine) return -2;
    if (!ctx->dit_refittable || !ctx->refit || !ctx->refit->lora_dirty) return 0;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (!ctx->refit->any_missing_exact_base) {
        int restored = 0;
        for (const auto &kv : ctx->refit->active_buffers) {
            auto bit = ctx->refit->base_weights.find(kv.first);
            if (bit == ctx->refit->base_weights.end() || !bit->second.has_exact_base) {
                return kimodo_recreate_dit_engine(ctx);
            }
            std::vector<uint8_t> packed;
            if (kimodo_pack_trt_weights(bit->second.base_f32, bit->second.dtype, packed) != 0) {
                return kimodo_recreate_dit_engine(ctx);
            }
            ctx->refit->active_buffers[kv.first] = std::move(packed);
            nvinfer1::Weights w{bit->second.dtype, ctx->refit->active_buffers[kv.first].data(), bit->second.count};
            if (!ctx->refit->refitter->setNamedWeights(kv.first.c_str(), w)) {
                return kimodo_recreate_dit_engine(ctx);
            }
            restored++;
        }
        if (restored > 0 && !ctx->refit->refitter->refitCudaEngine()) {
            return kimodo_recreate_dit_engine(ctx);
        }
        ctx->refit->lora_dirty = 0;
        return 0;
    }

    /* Re-deserialize clean dit_engine from mmap'd AWKM bundle -> bit-exact W_base */
    return kimodo_recreate_dit_engine(ctx);
}

/* ============================================================================
 * 7. Native TensorRT 10.13 Self-Test AWKM Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t kimodo_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void kimodo_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((kimodo_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(kimodo_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t kimodo_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_kimodo_build_selftest_plan(
    const char *out_path,
    int         num_bones,
    int         latent_dim,
    int         max_frames,
    int         fps,
    int         cond_dim,
    int         max_cond_len,
    int         fp16,
    int         refittable
) {
    if (!out_path || num_bones <= 0 || num_bones > AWZEAL_KIMODO_NUM_BONES ||
        latent_dim <= 0 || max_frames < 8 || fps <= 0 || cond_dim <= 0 || max_cond_len <= 0) {
        return -1;
    }

    int pose_dim = 3 + num_bones * 4;
    uint64_t rng_state = 2026120351ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_kimodo_trt_logger);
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

    std::vector<uint8_t> text_blob, dit_blob, dec_blob;

    /* 1. text_enc: input_ids [1, L] int32 -> cond [1, L, cond_dim] float32 */
    std::vector<float> te_scale(1, 0.01f);
    std::vector<float> te_proj((size_t)cond_dim);
    kimodo_fill_normal(te_proj, 0.05f, &rng_state);
    int rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *inp = net->addInput("input_ids", nvinfer1::DataType::kINT32, nvinfer1::Dims{2, {1, -1}});
        auto *prof = b->createOptimizationProfile();
        int opt_l = (max_cond_len / 2) > 0 ? (max_cond_len / 2) : 1;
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

    /* 2. dit_step (refittable): x [1, latent_dim, T], t [1], cond [1, L, cond_dim], cfg [1] -> pred [1, latent_dim, T] */
    std::vector<float> dit_conv_w((size_t)latent_dim * (size_t)latent_dim * 3u);
    std::vector<float> dit_conv_b((size_t)latent_dim, 0.0f);
    std::vector<float> dit_cproj_w((size_t)cond_dim * (size_t)latent_dim);
    std::vector<float> dit_gain(1, 0.08f);
    kimodo_fill_normal(dit_conv_w, 0.06f, &rng_state);
    kimodo_fill_normal(dit_cproj_w, 0.08f, &rng_state);

    rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *x    = net->addInput("x",    nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, latent_dim, -1}});
        auto *t    = net->addInput("t",    nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {1}});
        auto *cond = net->addInput("cond", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, cond_dim}});
        auto *g    = net->addInput("cfg",  nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {1}});

        auto *prof = b->createOptimizationProfile();
        int opt_t = (max_frames / 2) >= 8 ? (max_frames / 2) : max_frames;
        int opt_l = (max_cond_len / 2) > 0 ? (max_cond_len / 2) : 1;
        prof->setDimensions("x",    nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, latent_dim, 1}});
        prof->setDimensions("x",    nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, latent_dim, opt_t}});
        prof->setDimensions("x",    nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, latent_dim, max_frames}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, cond_dim}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_l, cond_dim}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_cond_len, cond_dim}});
        cfg->addOptimizationProfile(prof);

        /* Temporal 1D conv via 2D conv on [1, latent_dim, 1, T] with kernel (1, 3) */
        auto *x4 = net->addShuffle(*x);
        x4->setReshapeDimensions(nvinfer1::Dims{4, {1, latent_dim, 1, -1}});

        nvinfer1::Weights w_conv{nvinfer1::DataType::kFLOAT, dit_conv_w.data(), (int64_t)dit_conv_w.size()};
        nvinfer1::Weights b_conv{nvinfer1::DataType::kFLOAT, dit_conv_b.data(), (int64_t)dit_conv_b.size()};
        auto *conv = net->addConvolutionNd(*x4->getOutput(0), latent_dim, nvinfer1::Dims{2, {1, 3}}, w_conv, b_conv);
        conv->setPaddingNd(nvinfer1::Dims{2, {0, 1}});
        conv->setName("dit.tconv");
        net->setWeightsName(w_conv, "dit.tconv.weight");
        net->setWeightsName(b_conv, "dit.tconv.bias");

        auto *conv3 = net->addShuffle(*conv->getOutput(0));
        conv3->setReshapeDimensions(nvinfer1::Dims{3, {1, latent_dim, -1}});

        /* Text condition projection */
        auto *red = net->addReduce(*cond, nvinfer1::ReduceOperation::kAVG, 1u << 1, false);
        nvinfer1::Weights w_cproj{nvinfer1::DataType::kFLOAT, dit_cproj_w.data(), (int64_t)dit_cproj_w.size()};
        auto *cproj = net->addConstant(nvinfer1::Dims{2, {cond_dim, latent_dim}}, w_cproj);
        cproj->setName("dit.cproj");
        net->setWeightsName(w_cproj, "dit.cproj.weight");

        auto *mm = net->addMatrixMultiply(*red->getOutput(0), nvinfer1::MatrixOperation::kNONE,
                                          *cproj->getOutput(0), nvinfer1::MatrixOperation::kNONE);
        auto *mm3 = net->addShuffle(*mm->getOutput(0));
        mm3->setReshapeDimensions(nvinfer1::Dims{3, {1, latent_dim, 1}});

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
        act->getOutput(0)->setName("pred");
        net->markOutput(*act->getOutput(0));
    }, refittable, dit_blob);
    if (rc != 0) { delete builder; return -4; }

    /* 3. dec_step: latent [1, latent_dim, T] -> pose [1, pose_dim, T] */
    std::vector<float> dec_w((size_t)pose_dim * (size_t)latent_dim * 3u);
    std::vector<float> dec_b((size_t)pose_dim, 0.0f);
    kimodo_fill_normal(dec_w, 0.12f, &rng_state);

    rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *lat = net->addInput("latent", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, latent_dim, -1}});
        auto *prof = b->createOptimizationProfile();
        int opt_t = (max_frames / 2) >= 8 ? (max_frames / 2) : max_frames;
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, latent_dim, 1}});
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, latent_dim, opt_t}});
        prof->setDimensions("latent", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, latent_dim, max_frames}});
        cfg->addOptimizationProfile(prof);

        auto *lat4 = net->addShuffle(*lat);
        lat4->setReshapeDimensions(nvinfer1::Dims{4, {1, latent_dim, 1, -1}});

        auto *conv = net->addConvolutionNd(
            *lat4->getOutput(0), pose_dim, nvinfer1::Dims{2, {1, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dec_w.data(), (int64_t)dec_w.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dec_b.data(), (int64_t)dec_b.size()}
        );
        conv->setPaddingNd(nvinfer1::Dims{2, {0, 1}});
        auto *out3 = net->addShuffle(*conv->getOutput(0));
        out3->setReshapeDimensions(nvinfer1::Dims{3, {1, pose_dim, -1}});
        auto *act = net->addActivation(*out3->getOutput(0), nvinfer1::ActivationType::kTANH);
        act->getOutput(0)->setName("pose");
        net->markOutput(*act->getOutput(0));
    }, 0, dec_blob);
    delete builder;
    if (rc != 0) return -5;

    /* Pack AWKM v1 bundle (128-byte aligned segments) */
    size_t cur = sizeof(AwkmHeaderV1);
    size_t text_off = kimodo_align128(cur);
    cur = text_off + text_blob.size();
    size_t dit_off = kimodo_align128(cur);
    cur = dit_off + dit_blob.size();
    size_t dec_off = kimodo_align128(cur);
    size_t total_sz = dec_off + dec_blob.size();

    AwkmHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = AWKM_MAGIC;
    hdr.version         = AWKM_VERSION;
    hdr.text_enc_offset = text_off;
    hdr.text_enc_size   = text_blob.size();
    hdr.dit_offset      = dit_off;
    hdr.dit_size        = dit_blob.size();
    hdr.dec_offset      = dec_off;
    hdr.dec_size        = dec_blob.size();
    hdr.num_bones       = (uint32_t)num_bones;
    hdr.pose_dim        = (uint32_t)pose_dim;
    hdr.latent_dim      = (uint32_t)latent_dim;
    hdr.max_frames      = (uint32_t)max_frames;
    hdr.fps             = (uint32_t)fps;
    hdr.cond_dim        = (uint32_t)cond_dim;
    hdr.max_cond_len    = (uint32_t)max_cond_len;
    hdr.sigma_data      = 1.0f;
    hdr.flags           = 0u;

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
        write_seg(dec_off, dec_blob) != 0 ||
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
