/* awzeal_worldengine.cu -- Plane 1 Native CUDA + TensorRT 10.13 Batched
 * Physics / World Engine (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Single bundled `.plan` file ("AWWE" v1, 128-byte header):
 *   128-byte header (magic="AWWE", version=1, optional encoder + required
 *                    TRT residual dynamics corrector engine offset/size pairs,
 *                    max_envs [256-1,024+], bodies_per_env [3-capsule rig],
 *                    state_dim, residual_dim, physics defaults)
 *   + Engine 0: encoder   (optional context/state encoder)
 *   + Engine 1: corrector (required TRT residual dynamics corrector head)
 *
 * Pipeline in VRAM (ZERO host round-trips between physics, TRT & residual apply):
 *   1. H2D copy poses [E, B, 7], vels [E, B, 6], optional actions [E, B, 6]
 *      and optional capsule_params [B, 4]
 *   2. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   3. CUDA k_we_physics_step:
 *      - Semi-implicit Euler integration (gravity + external actions + damping)
 *      - Exact 3D segment-segment 3-capsule collision detection & impulse response
 *      - Ground-plane contact (y = ground_y) with restitution bounce + Coulomb friction
 *      - Packs predicted state [E, B * 13] into d_trt_in (FP32 / FP16)
 *   4. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   5. (Optional) TRT encoder(d_trt_in) -> d_enc_out
 *   6. TRT residual dynamics corrector(d_trt_in or d_enc_out) -> d_res_out [E, B * 6]
 *   7. CUDA k_we_apply_residual:
 *      - Applies bounded TRT residual velocity correction + midpoint pose update
 *      - Re-enforces ground non-penetration invariant
 *   8. D2H copy next_poses, next_vels, collision_flags, contact_forces
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_worldengine.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_worldengine.so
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

#define AWWE_MAGIC              0x45575741u /* "AWWE" little-endian */
#define AWWE_VERSION            1u
#define AWZEAL_WE_ERR_PREEMPTED (-100)
#define WE_MAX_BODIES           16

/* Collision flag bitmask per body */
#define WE_COLL_GROUND          (1u << 0)
#define WE_COLL_CAPSULE         (1u << 1)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWWE v1 128-Byte Bundle Header
 * ============================================================================ */

class AwzealWeTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_we TRT ERR] %s\n", msg);
        }
    }
};

static AwzealWeTrtLogger g_we_trt_logger;

struct AwweHeaderV1 {
    uint32_t magic;            /* 0x45575741 ("AWWE") */
    uint32_t version;          /* 1 */
    uint64_t encoder_offset;   /* Engine 0: optional state encoder */
    uint64_t encoder_size;
    uint64_t corrector_offset; /* Engine 1: required residual dynamics corrector */
    uint64_t corrector_size;
    uint32_t max_envs;         /* e.g. 1024 */
    uint32_t bodies_per_env;   /* e.g. 3 (3-capsule rig) */
    uint32_t state_dim;        /* bodies_per_env * 13 */
    uint32_t residual_dim;     /* bodies_per_env * 6 */
    uint32_t flags;            /* bit 0: fp16 */
    uint32_t substeps;         /* physics substeps per step (default 1) */
    float    default_dt;       /* default 1/60 s */
    float    gravity_y;        /* default -9.81 m/s^2 */
    float    ground_y;         /* default 0.0 m */
    float    default_radius;   /* default 0.15 m */
    float    default_half_h;   /* default 0.25 m */
    float    default_restit;   /* default 0.50 */
    float    default_friction; /* default 0.60 */
    float    residual_scale;   /* default 0.05 */
    uint8_t  reserved[32];
};

static_assert(sizeof(AwweHeaderV1) == 128, "AwweHeaderV1 must be 128 bytes");

struct WeCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwweHeaderV1 hdr;

    int                          loaded;
    int                          has_encoder;
    int                          enc_is_fp16;
    int                          corr_is_fp16;
    const char                  *enc_in_name;
    const char                  *enc_out_name;
    const char                  *corr_in_name;
    const char                  *corr_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *enc_engine;
    nvinfer1::IExecutionContext *enc_ctx;
    nvinfer1::ICudaEngine       *corr_engine;
    nvinfer1::IExecutionContext *corr_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU scratch buffers (allocated on load, freed on unload -> 0 MiB) */
    float    *d_poses_in;     /* [max_envs, B, 7] */
    float    *d_vels_in;      /* [max_envs, B, 6] */
    float    *d_actions;      /* [max_envs, B, 6] */
    float    *d_cap_params;   /* [B, 4]: (radius, half_height, mass, restitution) */
    float    *d_poses_out;    /* [max_envs, B, 7] */
    float    *d_vels_out;     /* [max_envs, B, 6] */
    uint32_t *d_coll_flags;   /* [max_envs, B] */
    float    *d_contact_f;    /* [max_envs, B, 3] */
    float    *d_trt_in;       /* [max_envs, state_dim] */
    __half   *d_trt_in_f16;   /* [max_envs, state_dim] (if fp16) */
    float    *d_enc_out;      /* [max_envs, state_dim] (if has_encoder) */
    __half   *d_enc_out_f16;  /* [max_envs, state_dim] (if has_encoder && fp16) */
    float    *d_res_out;      /* [max_envs, residual_dim] */
    __half   *d_res_out_f16;  /* [max_envs, residual_dim] (if fp16) */
};

/* ============================================================================
 * 1. Device Vector / Quaternion / Segment-Segment Capsule Geometry Helpers
 * ============================================================================ */

__device__ __forceinline__ float3 f3_add(float3 a, float3 b) {
    return make_float3(a.x + b.x, a.y + b.y, a.z + b.z);
}

__device__ __forceinline__ float3 f3_sub(float3 a, float3 b) {
    return make_float3(a.x - b.x, a.y - b.y, a.z - b.z);
}

__device__ __forceinline__ float3 f3_scale(float3 a, float s) {
    return make_float3(a.x * s, a.y * s, a.z * s);
}

__device__ __forceinline__ float f3_dot(float3 a, float3 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__device__ __forceinline__ float f3_clamp(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

/* Rotate local Y-axis (0, 1, 0) by unit quaternion (qx, qy, qz, qw) */
__device__ __forceinline__ float3 quat_rotate_y(float qx, float qy, float qz, float qw) {
    return make_float3(
        2.0f * (qx * qy - qw * qz),
        1.0f - 2.0f * (qx * qx + qz * qz),
        2.0f * (qy * qz + qw * qx)
    );
}

/* Exact closest points between 3D line segments (p1, q1) and (p2, q2).
 * Returns squared distance; writes closest points c1 and c2.
 * Reference: Christer Ericson, Real-Time Collision Detection, Sec 5.1.9.
 */
__device__ __forceinline__ float closest_pts_segments(
    float3  p1,
    float3  q1,
    float3  p2,
    float3  q2,
    float3 &c1,
    float3 &c2
) {
    float3 d1 = f3_sub(q1, p1);
    float3 d2 = f3_sub(q2, p2);
    float3 r  = f3_sub(p1, p2);
    float a = f3_dot(d1, d1);
    float e = f3_dot(d2, d2);
    float f = f3_dot(d2, r);

    float s = 0.0f, t = 0.0f;
    const float eps = 1e-8f;

    if (a <= eps && e <= eps) {
        c1 = p1;
        c2 = p2;
        float3 diff = f3_sub(c1, c2);
        return f3_dot(diff, diff);
    }
    if (a <= eps) {
        s = 0.0f;
        t = f3_clamp(f / e, 0.0f, 1.0f);
    } else {
        float c = f3_dot(d1, r);
        if (e <= eps) {
            t = 0.0f;
            s = f3_clamp(-c / a, 0.0f, 1.0f);
        } else {
            float b = f3_dot(d1, d2);
            float denom = a * e - b * b;
            if (denom > eps) {
                s = f3_clamp((b * f - c * e) / denom, 0.0f, 1.0f);
            } else {
                s = 0.0f;
            }
            t = (b * s + f) / e;
            if (t < 0.0f) {
                t = 0.0f;
                s = f3_clamp(-c / a, 0.0f, 1.0f);
            } else if (t > 1.0f) {
                t = 1.0f;
                s = f3_clamp((b - c) / a, 0.0f, 1.0f);
            }
        }
    }

    c1 = f3_add(p1, f3_scale(d1, s));
    c2 = f3_add(p2, f3_scale(d2, t));
    float3 diff = f3_sub(c1, c2);
    return f3_dot(diff, diff);
}

/* ============================================================================
 * 2. CUDA Kernels (Batched 3-Capsule Rigid-Body Integrator + Residual Apply)
 * ============================================================================ */

/* Batched rigid-body + 3-capsule collision + ground-contact integrator.
 * 1 thread per environment e in [0 .. num_envs - 1].
 * Supports 256-1,024+ parallel environments with zero atomic contention.
 */
__global__ void k_we_physics_step(
    const float *__restrict__ d_poses_in,    /* [E, B, 7] */
    const float *__restrict__ d_vels_in,     /* [E, B, 6] */
    const float *__restrict__ d_actions,     /* optional [E, B, 6] */
    const float *__restrict__ d_cap_params,  /* optional [B, 4]: (r, hh, m, restit) */
    float       *__restrict__ d_poses_out,   /* [E, B, 7] */
    float       *__restrict__ d_vels_out,    /* [E, B, 6] */
    uint32_t    *__restrict__ d_coll_flags,  /* [E, B] */
    float       *__restrict__ d_contact_f,   /* [E, B, 3] */
    float       *__restrict__ d_trt_in,      /* [E, B * 13] */
    __half      *__restrict__ d_trt_in_f16,  /* optional [E, B * 13] */
    int          num_envs,
    int          num_bodies,
    int          substeps,
    float        dt_total,
    float        gravity_y,
    float        ground_y,
    float        def_radius,
    float        def_half_h,
    float        def_restit,
    float        def_friction
) {
    int e = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (e >= num_envs) return;

    int B = num_bodies;
    if (B > WE_MAX_BODIES) B = WE_MAX_BODIES;

    float3   pos[WE_MAX_BODIES];
    float4   quat[WE_MAX_BODIES];
    float3   vel[WE_MAX_BODIES];
    float3   ang[WE_MAX_BODIES];
    float3   act_f[WE_MAX_BODIES];
    float3   act_t[WE_MAX_BODIES];
    float    rad[WE_MAX_BODIES];
    float    hh[WE_MAX_BODIES];
    float    mass[WE_MAX_BODIES];
    float    inv_m[WE_MAX_BODIES];
    float    restit[WE_MAX_BODIES];
    uint32_t cflags[WE_MAX_BODIES];
    float3   cforce[WE_MAX_BODIES];

    size_t env_b = (size_t)e * (size_t)B;

    /* Load state into registers */
    for (int b = 0; b < B; b++) {
        const float *p = d_poses_in + (env_b + (size_t)b) * 7u;
        const float *v = d_vels_in  + (env_b + (size_t)b) * 6u;
        pos[b]  = make_float3(p[0], p[1], p[2]);
        float qx = p[3], qy = p[4], qz = p[5], qw = p[6];
        float qn = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
        if (qn > 1e-6f) {
            float iq = 1.0f / qn;
            quat[b] = make_float4(qx * iq, qy * iq, qz * iq, qw * iq);
        } else {
            quat[b] = make_float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
        vel[b] = make_float3(v[0], v[1], v[2]);
        ang[b] = make_float3(v[3], v[4], v[5]);

        if (d_actions) {
            const float *a = d_actions + (env_b + (size_t)b) * 6u;
            act_f[b] = make_float3(a[0], a[1], a[2]);
            act_t[b] = make_float3(a[3], a[4], a[5]);
        } else {
            act_f[b] = make_float3(0.0f, 0.0f, 0.0f);
            act_t[b] = make_float3(0.0f, 0.0f, 0.0f);
        }

        if (d_cap_params) {
            const float *cp = d_cap_params + (size_t)b * 4u;
            rad[b]    = cp[0] > 0.0f ? cp[0] : def_radius;
            hh[b]     = cp[1] >= 0.0f ? cp[1] : def_half_h;
            mass[b]   = cp[2] > 1e-4f ? cp[2] : 1.0f;
            restit[b] = f3_clamp(cp[3], 0.0f, 1.0f);
        } else {
            rad[b]    = def_radius;
            hh[b]     = def_half_h;
            mass[b]   = 1.0f;
            restit[b] = def_restit;
        }
        inv_m[b]  = 1.0f / mass[b];
        cflags[b] = 0u;
        cforce[b] = make_float3(0.0f, 0.0f, 0.0f);
    }

    int nsub = substeps > 0 ? substeps : 1;
    float dt = dt_total / (float)nsub;
    float inv_dt = 1.0f / fmaxf(dt, 1e-5f);
    float inv_nsub = 1.0f / (float)nsub;

    for (int step = 0; step < nsub; step++) {
        /* 1. Semi-implicit Euler integration (gravity + external action + damping) */
        for (int b = 0; b < B; b++) {
            float im = inv_m[b];
            /* Capsule approximate moment of inertia I = m * (0.25*r^2 + (1/3)*hh^2) */
            float inertia = fmaxf(mass[b] * (0.25f * rad[b] * rad[b] + 0.3333f * hh[b] * hh[b] + 0.01f), 1e-4f);
            float inv_I = 1.0f / inertia;

            vel[b].x += dt * (act_f[b].x * im);
            vel[b].y += dt * (gravity_y + act_f[b].y * im);
            vel[b].z += dt * (act_f[b].z * im);

            ang[b].x += dt * (act_t[b].x * inv_I);
            ang[b].y += dt * (act_t[b].y * inv_I);
            ang[b].z += dt * (act_t[b].z * inv_I);

            /* Mild air drag for numerical stability */
            float lin_damp = fmaxf(0.0f, 1.0f - 0.002f * dt);
            float ang_damp = fmaxf(0.0f, 1.0f - 0.02f * dt);
            vel[b] = f3_scale(vel[b], lin_damp);
            ang[b] = f3_scale(ang[b], ang_damp);

            pos[b] = f3_add(pos[b], f3_scale(vel[b], dt));

            /* Quaternion integration: q' = normalize(q + 0.5*dt*(w,0)*q) */
            float wx = ang[b].x, wy = ang[b].y, wz = ang[b].z;
            float qx = quat[b].x, qy = quat[b].y, qz = quat[b].z, qw = quat[b].w;
            float dqx = 0.5f * dt * ( wx * qw + wy * qz - wz * qy);
            float dqy = 0.5f * dt * (-wx * qz + wy * qw + wz * qx);
            float dqz = 0.5f * dt * ( wx * qy - wy * qx + wz * qw);
            float dqw = 0.5f * dt * (-wx * qx - wy * qy - wz * qz);
            qx += dqx; qy += dqy; qz += dqz; qw += dqw;
            float qn = sqrtf(qx * qx + qy * qy + qz * qz + qw * qw);
            float iq = (qn > 1e-6f) ? (1.0f / qn) : 1.0f;
            quat[b] = make_float4(qx * iq, qy * iq, qz * iq, qw * iq);
        }

        /* 2. Exact pairwise capsule-capsule collision detection & impulse response */
        for (int i = 0; i < B; i++) {
            float3 axis_i = quat_rotate_y(quat[i].x, quat[i].y, quat[i].z, quat[i].w);
            float3 a_i = f3_sub(pos[i], f3_scale(axis_i, hh[i]));
            float3 b_i = f3_add(pos[i], f3_scale(axis_i, hh[i]));

            for (int j = i + 1; j < B; j++) {
                float3 axis_j = quat_rotate_y(quat[j].x, quat[j].y, quat[j].z, quat[j].w);
                float3 a_j = f3_sub(pos[j], f3_scale(axis_j, hh[j]));
                float3 b_j = f3_add(pos[j], f3_scale(axis_j, hh[j]));

                float3 c_i, c_j;
                float dist2 = closest_pts_segments(a_i, b_i, a_j, b_j, c_i, c_j);
                float min_d = rad[i] + rad[j];

                if (dist2 < min_d * min_d) {
                    float dist = sqrtf(fmaxf(dist2, 0.0f));
                    float pen = min_d - dist;
                    float3 n;
                    if (dist > 1e-6f) {
                        n = f3_scale(f3_sub(c_i, c_j), 1.0f / dist);
                    } else {
                        float3 dc = f3_sub(pos[i], pos[j]);
                        float dcl = sqrtf(f3_dot(dc, dc));
                        n = (dcl > 1e-6f) ? f3_scale(dc, 1.0f / dcl) : make_float3(1.0f, 0.0f, 0.0f);
                    }

                    cflags[i] |= WE_COLL_CAPSULE | (1u << (8 + (j & 15)));
                    cflags[j] |= WE_COLL_CAPSULE | (1u << (8 + (i & 15)));

                    float inv_sum = inv_m[i] + inv_m[j];
                    float w_i = inv_m[i] / inv_sum;
                    float w_j = inv_m[j] / inv_sum;

                    /* Positional depenetration */
                    pos[i] = f3_add(pos[i], f3_scale(n, pen * w_i));
                    pos[j] = f3_sub(pos[j], f3_scale(n, pen * w_j));

                    /* Relative velocity along contact normal */
                    float3 rv = f3_sub(vel[i], vel[j]);
                    float vn = f3_dot(rv, n);
                    float f_mag = pen * 400.0f; /* contact stiffness baseline */

                    if (vn < 0.0f) {
                        float e_eff = fminf(restit[i], restit[j]);
                        float j_imp = -(1.0f + e_eff) * vn / inv_sum;
                        vel[i] = f3_add(vel[i], f3_scale(n, j_imp * inv_m[i]));
                        vel[j] = f3_sub(vel[j], f3_scale(n, j_imp * inv_m[j]));
                        f_mag += j_imp * inv_dt;
                    }

                    float3 fc = f3_scale(n, f_mag * inv_nsub);
                    cforce[i] = f3_add(cforce[i], fc);
                    cforce[j] = f3_sub(cforce[j], fc);

                    /* Refresh segment endpoints for body i after positional push */
                    a_i = f3_sub(pos[i], f3_scale(axis_i, hh[i]));
                    b_i = f3_add(pos[i], f3_scale(axis_i, hh[i]));
                }
            }
        }

        /* 3. Ground-plane contact (y = ground_y) with bounce + Coulomb friction */
        for (int b = 0; b < B; b++) {
            float3 axis = quat_rotate_y(quat[b].x, quat[b].y, quat[b].z, quat[b].w);
            float y_extent = fabsf(axis.y) * hh[b] + rad[b];
            float y_min = pos[b].y - y_extent;
            float pen = ground_y - y_min;

            if (pen > 0.0f) {
                cflags[b] |= WE_COLL_GROUND;
                pos[b].y += pen;

                float vn = vel[b].y;
                float fn = 0.0f;
                if (vn < 0.0f) {
                    float v_new = (vn < -0.05f) ? (-restit[b] * vn) : 0.0f;
                    float j_n = mass[b] * (v_new - vn);
                    vel[b].y = v_new;
                    fn = j_n * inv_dt + pen * 200.0f;
                } else {
                    fn = fmaxf(mass[b] * fabsf(gravity_y), pen * 200.0f);
                }

                /* Coulomb tangential friction on XZ plane */
                float vt_sq = vel[b].x * vel[b].x + vel[b].z * vel[b].z;
                float fx_fric = 0.0f, fz_fric = 0.0f;
                if (vt_sq > 1e-10f) {
                    float vt = sqrtf(vt_sq);
                    float dv_max = def_friction * fn * inv_m[b] * dt;
                    float scale = fmaxf(0.0f, 1.0f - dv_max / vt);
                    float old_vx = vel[b].x;
                    float old_vz = vel[b].z;
                    vel[b].x *= scale;
                    vel[b].z *= scale;
                    fx_fric = mass[b] * (vel[b].x - old_vx) * inv_dt;
                    fz_fric = mass[b] * (vel[b].z - old_vz) * inv_dt;
                }

                cforce[b].x += fx_fric * inv_nsub;
                cforce[b].y += fn * inv_nsub;
                cforce[b].z += fz_fric * inv_nsub;
            }
        }
    }

    /* Store integrated state + pack TRT corrector input [E, B * 13] */
    int state_dim = B * 13;
    float  *trt_row    = d_trt_in + (size_t)e * (size_t)state_dim;
    __half *trt_row16  = d_trt_in_f16 ? (d_trt_in_f16 + (size_t)e * (size_t)state_dim) : nullptr;

    for (int b = 0; b < B; b++) {
        float *po = d_poses_out + (env_b + (size_t)b) * 7u;
        float *vo = d_vels_out  + (env_b + (size_t)b) * 6u;
        float *cf = d_contact_f + (env_b + (size_t)b) * 3u;

        po[0] = pos[b].x; po[1] = pos[b].y; po[2] = pos[b].z;
        po[3] = quat[b].x; po[4] = quat[b].y; po[5] = quat[b].z; po[6] = quat[b].w;

        vo[0] = vel[b].x; vo[1] = vel[b].y; vo[2] = vel[b].z;
        vo[3] = ang[b].x; vo[4] = ang[b].y; vo[5] = ang[b].z;

        d_coll_flags[env_b + (size_t)b] = cflags[b];
        cf[0] = cforce[b].x; cf[1] = cforce[b].y; cf[2] = cforce[b].z;

        int base = b * 13;
        float vals[13] = {
            pos[b].x, pos[b].y, pos[b].z,
            quat[b].x, quat[b].y, quat[b].z, quat[b].w,
            vel[b].x, vel[b].y, vel[b].z,
            ang[b].x, ang[b].y, ang[b].z
        };
        for (int k = 0; k < 13; k++) {
            float v = (vals[k] == vals[k]) ? vals[k] : 0.0f;
            trt_row[base + k] = v;
            if (trt_row16) {
                trt_row16[base + k] = __float2half(v);
            }
        }
    }
}

/* Apply bounded TRT residual dynamics correction in VRAM + enforce ground clamp.
 * Grid: ((E * B + 255) / 256), Block: (256)
 */
__global__ void k_we_apply_residual(
    float        *__restrict__ d_poses_out,   /* [E, B, 7] */
    float        *__restrict__ d_vels_out,    /* [E, B, 6] */
    const float  *__restrict__ d_res_f32,     /* non-null if FP32 [E, B * 6] */
    const __half *__restrict__ d_res_f16,     /* non-null if FP16 [E, B * 6] */
    const float  *__restrict__ d_cap_params,  /* optional [B, 4] */
    int           num_envs,
    int           num_bodies,
    float         dt,
    float         residual_scale,
    float         ground_y,
    float         def_radius,
    float         def_half_h
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t total = (size_t)num_envs * (size_t)num_bodies;
    if (idx >= total) return;

    int b = (int)(idx % (size_t)num_bodies);
    float *po = d_poses_out + idx * 7u;
    float *vo = d_vels_out  + idx * 6u;
    size_t rbase = idx * 6u;

    float dv[6];
    for (int k = 0; k < 6; k++) {
        float r = d_res_f16 ? __half2float(d_res_f16[rbase + (size_t)k])
                            : d_res_f32[rbase + (size_t)k];
        if (!(r == r)) r = 0.0f;
        /* Bounded sim2real residual correction */
        dv[k] = f3_clamp(r * residual_scale, -2.0f, 2.0f);
        vo[k] += dv[k];
    }

    /* Midpoint pose correction from residual linear velocity */
    po[0] += 0.5f * dt * dv[0];
    po[1] += 0.5f * dt * dv[1];
    po[2] += 0.5f * dt * dv[2];

    /* Preserve ground non-penetration invariant after neural residual */
    float r_cap = def_radius;
    float hh_cap = def_half_h;
    if (d_cap_params) {
        const float *cp = d_cap_params + (size_t)b * 4u;
        if (cp[0] > 0.0f) r_cap = cp[0];
        if (cp[1] >= 0.0f) hh_cap = cp[1];
    }
    float3 axis = quat_rotate_y(po[3], po[4], po[5], po[6]);
    float min_y = ground_y + fabsf(axis.y) * hh_cap + r_cap;
    if (po[1] < min_y) {
        po[1] = min_y;
        if (vo[1] < 0.0f) vo[1] = 0.0f;
    }
}

/* ============================================================================
 * 3. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int we_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *we_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && we_engine_has_tensor(eng, preferred) &&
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

static int we_maybe_set_shape(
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

static inline int we_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void we_free_gpu(WeCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_poses_in)    { cudaFree(ctx->d_poses_in);    ctx->d_poses_in = nullptr; }
    if (ctx->d_vels_in)     { cudaFree(ctx->d_vels_in);     ctx->d_vels_in = nullptr; }
    if (ctx->d_actions)     { cudaFree(ctx->d_actions);     ctx->d_actions = nullptr; }
    if (ctx->d_cap_params)  { cudaFree(ctx->d_cap_params);  ctx->d_cap_params = nullptr; }
    if (ctx->d_poses_out)   { cudaFree(ctx->d_poses_out);   ctx->d_poses_out = nullptr; }
    if (ctx->d_vels_out)    { cudaFree(ctx->d_vels_out);    ctx->d_vels_out = nullptr; }
    if (ctx->d_coll_flags)  { cudaFree(ctx->d_coll_flags);  ctx->d_coll_flags = nullptr; }
    if (ctx->d_contact_f)   { cudaFree(ctx->d_contact_f);   ctx->d_contact_f = nullptr; }
    if (ctx->d_trt_in)      { cudaFree(ctx->d_trt_in);      ctx->d_trt_in = nullptr; }
    if (ctx->d_trt_in_f16)  { cudaFree(ctx->d_trt_in_f16);  ctx->d_trt_in_f16 = nullptr; }
    if (ctx->d_enc_out)     { cudaFree(ctx->d_enc_out);     ctx->d_enc_out = nullptr; }
    if (ctx->d_enc_out_f16) { cudaFree(ctx->d_enc_out_f16); ctx->d_enc_out_f16 = nullptr; }
    if (ctx->d_res_out)     { cudaFree(ctx->d_res_out);     ctx->d_res_out = nullptr; }
    if (ctx->d_res_out_f16) { cudaFree(ctx->d_res_out_f16); ctx->d_res_out_f16 = nullptr; }

    delete ctx->corr_ctx;    ctx->corr_ctx = nullptr;
    delete ctx->corr_engine; ctx->corr_engine = nullptr;
    delete ctx->enc_ctx;     ctx->enc_ctx = nullptr;
    delete ctx->enc_engine;  ctx->enc_engine = nullptr;
    delete ctx->runtime;     ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int we_load_gpu(WeCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_we_trt_logger);
    if (!ctx->runtime) {
        we_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: optional state encoder */
    ctx->has_encoder = 0;
    ctx->enc_is_fp16 = 0;
    if (ctx->hdr.encoder_size > 0) {
        ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.encoder_offset, (size_t)ctx->hdr.encoder_size
        );
        if (!ctx->enc_engine) { we_free_gpu(ctx); return -5; }
        ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
        if (!ctx->enc_ctx) { we_free_gpu(ctx); return -6; }
        ctx->enc_in_name  = we_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "state_in");
        ctx->enc_out_name = we_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT, "feat");
        if (!ctx->enc_in_name || !ctx->enc_out_name) { we_free_gpu(ctx); return -7; }
        ctx->enc_is_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_encoder = 1;
    }

    /* Engine 1: required residual dynamics corrector */
    ctx->corr_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.corrector_offset, (size_t)ctx->hdr.corrector_size
    );
    if (!ctx->corr_engine) { we_free_gpu(ctx); return -8; }
    ctx->corr_ctx = ctx->corr_engine->createExecutionContext();
    if (!ctx->corr_ctx) { we_free_gpu(ctx); return -9; }
    ctx->corr_in_name  = we_find_io_tensor(ctx->corr_engine, nvinfer1::TensorIOMode::kINPUT, "state_in");
    ctx->corr_out_name = we_find_io_tensor(ctx->corr_engine, nvinfer1::TensorIOMode::kOUTPUT, "residual_out");
    if (!ctx->corr_in_name || !ctx->corr_out_name) { we_free_gpu(ctx); return -10; }
    ctx->corr_is_fp16 = (ctx->corr_engine->getTensorDataType(ctx->corr_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t E = (size_t)ctx->hdr.max_envs;
    size_t B = (size_t)ctx->hdr.bodies_per_env;
    size_t S = (size_t)ctx->hdr.state_dim;
    size_t R = (size_t)ctx->hdr.residual_dim;

    size_t poses_bytes = E * B * 7u * sizeof(float);
    size_t vels_bytes  = E * B * 6u * sizeof(float);
    size_t cap_bytes   = B * 4u * sizeof(float);
    size_t coll_bytes  = E * B * sizeof(uint32_t);
    size_t cf_bytes    = E * B * 3u * sizeof(float);
    size_t trt_in_f32  = E * S * sizeof(float);
    size_t trt_in_f16  = E * S * sizeof(__half);
    size_t res_f32     = E * R * sizeof(float);
    size_t res_f16     = E * R * sizeof(__half);

    if (cudaMalloc(&ctx->d_poses_in, poses_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_vels_in, vels_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_actions, vels_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_cap_params, cap_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_poses_out, poses_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_vels_out, vels_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_coll_flags, coll_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_contact_f, cf_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_trt_in, trt_in_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_res_out, res_f32) != cudaSuccess) {
        we_free_gpu(ctx);
        return -11;
    }

    size_t scratch = 2u * poses_bytes + 3u * vels_bytes + cap_bytes + coll_bytes + cf_bytes + trt_in_f32 + res_f32;

    if (ctx->corr_is_fp16 || ctx->enc_is_fp16) {
        if (cudaMalloc(&ctx->d_trt_in_f16, trt_in_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_res_out_f16, res_f16) != cudaSuccess) {
            we_free_gpu(ctx);
            return -12;
        }
        scratch += trt_in_f16 + res_f16;
    }

    if (ctx->has_encoder) {
        if (cudaMalloc(&ctx->d_enc_out, trt_in_f32) != cudaSuccess) {
            we_free_gpu(ctx);
            return -13;
        }
        scratch += trt_in_f32;
        if (ctx->enc_is_fp16 || ctx->corr_is_fp16) {
            if (cudaMalloc(&ctx->d_enc_out_f16, trt_in_f16) != cudaSuccess) {
                we_free_gpu(ctx);
                return -14;
            }
            scratch += trt_in_f16;
        }
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->enc_engine ? (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.encoder_size : 0u)
               + (size_t)ctx->corr_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.corrector_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 4. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_we_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwweHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwweHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwweHeaderV1));
    if (hdr.magic != AWWE_MAGIC || hdr.version != AWWE_VERSION ||
        hdr.corrector_size == 0 ||
        hdr.corrector_offset + hdr.corrector_size > fsz ||
        (hdr.encoder_size > 0 && hdr.encoder_offset + hdr.encoder_size > fsz) ||
        hdr.max_envs == 0 || hdr.bodies_per_env == 0 ||
        hdr.bodies_per_env > WE_MAX_BODIES ||
        hdr.state_dim != hdr.bodies_per_env * 13u ||
        hdr.residual_dim != hdr.bodies_per_env * 6u) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    WeCtx *ctx = (WeCtx *)calloc(1, sizeof(WeCtx));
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

    if (we_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_we_reload(void *handle) {
    if (!handle) return -1;
    return we_load_gpu((WeCtx *)handle);
}

extern "C" int awzeal_we_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((WeCtx *)handle)->loaded;
}

extern "C" size_t awzeal_we_vram_bytes(void *handle) {
    if (!handle) return 0;
    WeCtx *ctx = (WeCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_we_get_dims(
    void  *handle,
    int   *out_max_envs,
    int   *out_bodies_per_env,
    int   *out_state_dim,
    int   *out_residual_dim,
    float *out_default_dt,
    float *out_gravity_y,
    float *out_ground_y
) {
    if (!handle) return -1;
    WeCtx *ctx = (WeCtx *)handle;
    if (out_max_envs)       *out_max_envs       = (int)ctx->hdr.max_envs;
    if (out_bodies_per_env) *out_bodies_per_env = (int)ctx->hdr.bodies_per_env;
    if (out_state_dim)      *out_state_dim      = (int)ctx->hdr.state_dim;
    if (out_residual_dim)   *out_residual_dim   = (int)ctx->hdr.residual_dim;
    if (out_default_dt)     *out_default_dt     = ctx->hdr.default_dt > 0.0f ? ctx->hdr.default_dt : (1.0f / 60.0f);
    if (out_gravity_y)      *out_gravity_y      = ctx->hdr.gravity_y;
    if (out_ground_y)       *out_ground_y       = ctx->hdr.ground_y;
    return 0;
}

extern "C" void awzeal_we_unload(void *handle) {
    if (!handle) return;
    we_free_gpu((WeCtx *)handle);
}

extern "C" void awzeal_we_close(void *handle) {
    if (!handle) return;
    WeCtx *ctx = (WeCtx *)handle;
    we_free_gpu(ctx);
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

/* Internal single-step execution on device pointers (already on GPU) */
static int we_run_step_on_device(
    WeCtx       *ctx,
    int          num_envs,
    float        eff_dt,
    float        eff_res_scale,
    int          has_actions,
    int          has_cap_params,
    int         *preempt_flag
) {
    int B = (int)ctx->hdr.bodies_per_env;
    int S = (int)ctx->hdr.state_dim;
    int substeps = ctx->hdr.substeps > 0 ? (int)ctx->hdr.substeps : 1;

    int blocks_env = (num_envs + 255) / 256;
    k_we_physics_step<<<blocks_env, 256, 0, ctx->stream>>>(
        ctx->d_poses_in,
        ctx->d_vels_in,
        has_actions ? ctx->d_actions : nullptr,
        has_cap_params ? ctx->d_cap_params : nullptr,
        ctx->d_poses_out,
        ctx->d_vels_out,
        ctx->d_coll_flags,
        ctx->d_contact_f,
        ctx->d_trt_in,
        (ctx->corr_is_fp16 || ctx->enc_is_fp16) ? ctx->d_trt_in_f16 : nullptr,
        num_envs,
        B,
        substeps,
        eff_dt,
        ctx->hdr.gravity_y,
        ctx->hdr.ground_y,
        ctx->hdr.default_radius > 0.0f ? ctx->hdr.default_radius : 0.15f,
        ctx->hdr.default_half_h >= 0.0f ? ctx->hdr.default_half_h : 0.25f,
        ctx->hdr.default_restit,
        ctx->hdr.default_friction
    );

    if (we_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_WE_ERR_PREEMPTED;
    }

    /* Apply TRT residual dynamics corrector head when residual_scale > 0 */
    if (eff_res_scale > 0.0f) {
        nvinfer1::Dims in_dims{2, {(int64_t)num_envs, (int64_t)S}};
        void *corr_in_ptr = ctx->corr_is_fp16 ? (void *)ctx->d_trt_in_f16 : (void *)ctx->d_trt_in;

        if (ctx->has_encoder) {
            if (!we_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, in_dims)) {
                return -6;
            }
            void *enc_in  = ctx->enc_is_fp16 ? (void *)ctx->d_trt_in_f16 : (void *)ctx->d_trt_in;
            void *enc_out = ctx->enc_is_fp16 ? (void *)ctx->d_enc_out_f16 : (void *)ctx->d_enc_out;
            ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, enc_in);
            ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, enc_out);
            if (!ctx->enc_ctx->enqueueV3(ctx->stream)) {
                return -7;
            }
            corr_in_ptr = enc_out;

            if (we_check_preempt(preempt_flag)) {
                cudaStreamSynchronize(ctx->stream);
                return AWZEAL_WE_ERR_PREEMPTED;
            }
        }

        if (!we_maybe_set_shape(ctx->corr_engine, ctx->corr_ctx, ctx->corr_in_name, in_dims)) {
            return -8;
        }
        void *corr_out_ptr = ctx->corr_is_fp16 ? (void *)ctx->d_res_out_f16 : (void *)ctx->d_res_out;
        ctx->corr_ctx->setTensorAddress(ctx->corr_in_name, corr_in_ptr);
        ctx->corr_ctx->setTensorAddress(ctx->corr_out_name, corr_out_ptr);
        if (!ctx->corr_ctx->enqueueV3(ctx->stream)) {
            return -9;
        }

        size_t total_bodies = (size_t)num_envs * (size_t)B;
        int blocks_res = (int)((total_bodies + 255u) / 256u);
        k_we_apply_residual<<<blocks_res, 256, 0, ctx->stream>>>(
            ctx->d_poses_out,
            ctx->d_vels_out,
            ctx->corr_is_fp16 ? nullptr : ctx->d_res_out,
            ctx->corr_is_fp16 ? ctx->d_res_out_f16 : nullptr,
            has_cap_params ? ctx->d_cap_params : nullptr,
            num_envs,
            B,
            eff_dt,
            eff_res_scale,
            ctx->hdr.ground_y,
            ctx->hdr.default_radius > 0.0f ? ctx->hdr.default_radius : 0.15f,
            ctx->hdr.default_half_h >= 0.0f ? ctx->hdr.default_half_h : 0.25f
        );
    }

    return 0;
}

/* Single batched physics + TRT residual dynamics step across [1 .. max_envs]. */
extern "C" int awzeal_we_step(
    void        *handle,
    const float *poses,
    const float *vels,
    const float *actions,
    const float *capsule_params,
    int          num_envs,
    float        dt,
    float        residual_scale,
    int         *preempt_flag,
    float       *out_next_poses,
    float       *out_next_vels,
    uint32_t    *out_collision_flags,
    float       *out_contact_forces
) {
    if (!handle || !poses || !vels || !out_next_poses || !out_next_vels) return -1;
    WeCtx *ctx = (WeCtx *)handle;
    if (!ctx->loaded) {
        if (we_load_gpu(ctx) != 0) return -2;
    }

    int E_max = (int)ctx->hdr.max_envs;
    int B     = (int)ctx->hdr.bodies_per_env;
    if (num_envs <= 0 || num_envs > E_max) return -3;

    if (we_check_preempt(preempt_flag)) {
        return AWZEAL_WE_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float eff_dt = (dt > 0.0f) ? dt : (ctx->hdr.default_dt > 0.0f ? ctx->hdr.default_dt : (1.0f / 60.0f));
    float eff_res = (residual_scale >= 0.0f) ? residual_scale : ctx->hdr.residual_scale;

    size_t poses_bytes = (size_t)num_envs * (size_t)B * 7u * sizeof(float);
    size_t vels_bytes  = (size_t)num_envs * (size_t)B * 6u * sizeof(float);
    size_t coll_bytes  = (size_t)num_envs * (size_t)B * sizeof(uint32_t);
    size_t cf_bytes    = (size_t)num_envs * (size_t)B * 3u * sizeof(float);

    if (cudaMemcpyAsync(ctx->d_poses_in, poses, poses_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_vels_in, vels, vels_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    if (actions) {
        if (cudaMemcpyAsync(ctx->d_actions, actions, vels_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
    }
    if (capsule_params) {
        size_t cap_bytes = (size_t)B * 4u * sizeof(float);
        if (cudaMemcpyAsync(ctx->d_cap_params, capsule_params, cap_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
    }

    int rc = we_run_step_on_device(
        ctx,
        num_envs,
        eff_dt,
        eff_res,
        actions ? 1 : 0,
        capsule_params ? 1 : 0,
        preempt_flag
    );
    if (rc != 0) return rc;

    if (cudaMemcpyAsync(out_next_poses, ctx->d_poses_out, poses_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(out_next_vels, ctx->d_vels_out, vels_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (out_collision_flags) {
        if (cudaMemcpyAsync(out_collision_flags, ctx->d_coll_flags, coll_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -11;
        }
    }
    if (out_contact_forces) {
        if (cudaMemcpyAsync(out_contact_forces, ctx->d_contact_f, cf_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -13;
    }

    if (we_check_preempt(preempt_flag)) {
        return AWZEAL_WE_ERR_PREEMPTED;
    }

    return 0;
}

/* Multi-step in-VRAM rollout (zero host round-trips between steps, atomic P0
 * preemption checked every step).
 */
extern "C" int awzeal_we_rollout(
    void        *handle,
    const float *poses,
    const float *vels,
    const float *actions,
    const float *capsule_params,
    int          num_envs,
    int          num_steps,
    float        dt,
    float        residual_scale,
    int         *preempt_flag,
    float       *out_final_poses,
    float       *out_final_vels,
    uint32_t    *out_collision_flags,
    float       *out_contact_forces
) {
    if (!handle || !poses || !vels || !out_final_poses || !out_final_vels || num_steps <= 0) return -1;
    WeCtx *ctx = (WeCtx *)handle;
    if (!ctx->loaded) {
        if (we_load_gpu(ctx) != 0) return -2;
    }

    int E_max = (int)ctx->hdr.max_envs;
    int B     = (int)ctx->hdr.bodies_per_env;
    if (num_envs <= 0 || num_envs > E_max) return -3;

    if (we_check_preempt(preempt_flag)) {
        return AWZEAL_WE_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float eff_dt = (dt > 0.0f) ? dt : (ctx->hdr.default_dt > 0.0f ? ctx->hdr.default_dt : (1.0f / 60.0f));
    float eff_res = (residual_scale >= 0.0f) ? residual_scale : ctx->hdr.residual_scale;

    size_t poses_bytes = (size_t)num_envs * (size_t)B * 7u * sizeof(float);
    size_t vels_bytes  = (size_t)num_envs * (size_t)B * 6u * sizeof(float);
    size_t coll_bytes  = (size_t)num_envs * (size_t)B * sizeof(uint32_t);
    size_t cf_bytes    = (size_t)num_envs * (size_t)B * 3u * sizeof(float);

    if (cudaMemcpyAsync(ctx->d_poses_in, poses, poses_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_vels_in, vels, vels_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    if (actions) {
        if (cudaMemcpyAsync(ctx->d_actions, actions, vels_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
    }
    if (capsule_params) {
        size_t cap_bytes = (size_t)B * 4u * sizeof(float);
        if (cudaMemcpyAsync(ctx->d_cap_params, capsule_params, cap_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -5;
        }
    }

    for (int s = 0; s < num_steps; s++) {
        if (we_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_WE_ERR_PREEMPTED;
        }
        int rc = we_run_step_on_device(
            ctx,
            num_envs,
            eff_dt,
            eff_res,
            actions ? 1 : 0,
            capsule_params ? 1 : 0,
            preempt_flag
        );
        if (rc != 0) return rc;

        if (s + 1 < num_steps) {
            /* Ping-pong in VRAM: copy out -> in */
            if (cudaMemcpyAsync(ctx->d_poses_in, ctx->d_poses_out, poses_bytes, cudaMemcpyDeviceToDevice, ctx->stream) != cudaSuccess ||
                cudaMemcpyAsync(ctx->d_vels_in, ctx->d_vels_out, vels_bytes, cudaMemcpyDeviceToDevice, ctx->stream) != cudaSuccess) {
                return -10;
            }
        }
    }

    if (cudaMemcpyAsync(out_final_poses, ctx->d_poses_out, poses_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(out_final_vels, ctx->d_vels_out, vels_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -11;
    }
    if (out_collision_flags) {
        if (cudaMemcpyAsync(out_collision_flags, ctx->d_coll_flags, coll_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    if (out_contact_forces) {
        if (cudaMemcpyAsync(out_contact_forces, ctx->d_contact_f, cf_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -14;
    }

    if (we_check_preempt(preempt_flag)) {
        return AWZEAL_WE_ERR_PREEMPTED;
    }

    return 0;
}

/* ============================================================================
 * 5. Native TensorRT 10.13 Self-Test AWWE Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t we_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void we_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((we_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(we_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t we_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_we_build_selftest_plan(
    const char *out_path,
    int         max_envs,
    int         bodies_per_env,
    int         fp16
) {
    if (!out_path || max_envs <= 0 || bodies_per_env <= 0 || bodies_per_env > WE_MAX_BODIES) {
        return -1;
    }

    uint64_t rng_state = 2026120477ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_we_trt_logger);
    if (!builder) return -2;

    nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
    if (!net) { delete builder; return -3; }

    nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
    if (!cfg) { delete net; delete builder; return -4; }

    /* Compact workspace (< 64 MiB) so loaded VRAM stays well below 120 MiB */
    cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 64ULL << 20);
    if (fp16 && builder->platformHasFastFp16()) {
        cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
    }

    const int state_dim = bodies_per_env * 13;
    const int hidden    = 64;
    const int res_dim   = bodies_per_env * 6;

    /* Input: state_in [E_dyn, state_dim] */
    auto *x = net->addInput("state_in", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{2, {-1, state_dim}});
    auto *prof = builder->createOptimizationProfile();
    int opt_e = (max_envs >= 512) ? 512 : max_envs;
    if (opt_e < 1) opt_e = 1;
    prof->setDimensions("state_in", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{2, {1, state_dim}});
    prof->setDimensions("state_in", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{2, {opt_e, state_dim}});
    prof->setDimensions("state_in", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{2, {max_envs, state_dim}});
    cfg->addOptimizationProfile(prof);

    /* Compact 2-layer sim2real residual dynamics MLP:
     *   [E, state_dim] -> Linear(64) -> Tanh -> Linear(res_dim) -> Tanh -> residual_out [E, res_dim]
     */
    std::vector<float> w1((size_t)state_dim * (size_t)hidden);
    std::vector<float> b1((size_t)hidden, 0.0f);
    std::vector<float> w2((size_t)hidden * (size_t)res_dim);
    std::vector<float> b2((size_t)res_dim, 0.0f);

    we_fill_normal(w1, 0.25f / sqrtf((float)state_dim), &rng_state);
    we_fill_normal(w2, 0.10f / sqrtf((float)hidden), &rng_state);

    auto *c_w1 = net->addConstant(
        nvinfer1::Dims{2, {state_dim, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()}
    );
    auto *c_b1 = net->addConstant(
        nvinfer1::Dims{2, {1, hidden}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
    );
    auto *c_w2 = net->addConstant(
        nvinfer1::Dims{2, {hidden, res_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w2.data(), (int64_t)w2.size()}
    );
    auto *c_b2 = net->addConstant(
        nvinfer1::Dims{2, {1, res_dim}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b2.data(), (int64_t)b2.size()}
    );

    auto *mm1  = net->addMatrixMultiply(*x, nvinfer1::MatrixOperation::kNONE, *c_w1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add1 = net->addElementWise(*mm1->getOutput(0), *c_b1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act1 = net->addActivation(*add1->getOutput(0), nvinfer1::ActivationType::kTANH);
    auto *mm2  = net->addMatrixMultiply(*act1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_w2->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *add2 = net->addElementWise(*mm2->getOutput(0), *c_b2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *act2 = net->addActivation(*add2->getOutput(0), nvinfer1::ActivationType::kTANH);

    act2->getOutput(0)->setName("residual_out");
    net->markOutput(*act2->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -5;
    }

    std::vector<uint8_t> corr_blob(mem->size());
    memcpy(corr_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWWE v1 bundle */
    size_t corr_off = we_align128(sizeof(AwweHeaderV1));
    size_t total_sz = corr_off + corr_blob.size();

    AwweHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic            = AWWE_MAGIC;
    hdr.version          = AWWE_VERSION;
    hdr.encoder_offset   = 0;
    hdr.encoder_size     = 0;
    hdr.corrector_offset = corr_off;
    hdr.corrector_size   = corr_blob.size();
    hdr.max_envs         = (uint32_t)max_envs;
    hdr.bodies_per_env   = (uint32_t)bodies_per_env;
    hdr.state_dim        = (uint32_t)state_dim;
    hdr.residual_dim     = (uint32_t)res_dim;
    hdr.flags            = fp16 ? 1u : 0u;
    hdr.substeps         = 1u;
    hdr.default_dt       = 1.0f / 60.0f;
    hdr.gravity_y        = -9.81f;
    hdr.ground_y         = 0.0f;
    hdr.default_radius   = 0.15f;
    hdr.default_half_h   = 0.25f;
    hdr.default_restit   = 0.50f;
    hdr.default_friction = 0.60f;
    hdr.residual_scale   = 0.02f;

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
    if (corr_off > pos) {
        size_t pad = corr_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = corr_off;
    }
    if (fwrite(corr_blob.data(), 1, corr_blob.size(), fp) != corr_blob.size() || pos + corr_blob.size() != total_sz) {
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
