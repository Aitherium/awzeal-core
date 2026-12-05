/* awzeal_flow.cu -- Plane 1 Native TensorRT 10.13 + CUDA Optical Flow
 * + 60/120 fps Frame Interpolation Kernel
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap
 *     + CUDA bilinear backward-warp & occlusion-blended intermediate RGB8 synthesis
 *     + GPU motion-vector statistics reduction + pure C RGB8 PNG encoder.
 *   - Zero PyTorch, zero onnxruntime, zero PIL, zero OpenCV, zero external compression libs.
 *
 * Single bundled `.plan` file ("AWFL" v1):
 *   128-byte header (magic="AWFL", version=1, 2 engine offset/size pairs,
 *                    frame geometry, out_channels, default_fps, flow_scale, max_flow_px)
 *   + Engine 0: flow_net   (required: [1, 6|7, H, W] -> [1, 5|4, H, W] bidirectional flow + mask)
 *   + Engine 1: refine_net (optional: [1, 3, H, W] -> [1, 3, H, W] residual/refined RGB)
 *
 * Pipeline in VRAM (ZERO host round-trips between preprocess, TRT flow_net, warp/blend, stats):
 *   1. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   2. Upload HWC uint8 frame0 & frame1 -> d_src0_rgb8, d_src1_rgb8
 *   3. CUDA k_flow_pack_pair_nchw -> d_pair_nchw [1, 6|7, H, W] + d_f0_rgb8 + d_f1_rgb8
 *   4. TRT flow_net(d_pair_nchw) -> d_flow_raw [1, 5|4, H, W]
 *   5. Sync & check atomic P0 preempt_flag (-100)
 *   6. CUDA k_flow_backward_warp_blend -> d_out_rgb8 [H, W, 3], d_flow4_f32 [4, H, W],
 *                                         d_mask_f32 [H, W], d_mag_f32 [H, W]
 *   7. (Optional) TRT refine_net(d_out_rgb8) -> d_out_rgb8 + P0 preemption check
 *   8. CUDA k_flow_reduce_stats + k_flow_finalize_stats -> d_stats8 [8]
 *   9. D2H copy requested outputs + pure-C RGB8 PNG encoder
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_flow.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_flow.so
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

#define AWFL_MAGIC                   0x4C465741u /* "AWFL" little-endian */
#define AWFL_VERSION                 1u
#define AWFL_FLAG_HAS_REFINE         (1u << 0)
#define AWFL_FLAG_NORMALIZED_FLOW    (1u << 1)
#define AWFL_FLAG_SUPPORTS_TIMESTEP  (1u << 2)
#define AWZEAL_FLOW_ERR_PREEMPTED    (-100)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWFL v1 Bundle Header (128 bytes)
 * ============================================================================ */

class AwzealFlowTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_flow TRT ERR] %s\n", msg);
        }
    }
};

static AwzealFlowTrtLogger g_flow_trt_logger;

struct AwflHeaderV1 {
    uint32_t magic;          /* 0x4C465741 ("AWFL") */
    uint32_t version;        /* 1 */
    uint64_t flow_offset;    /* 128-byte aligned offset to flow_net TRT engine */
    uint64_t flow_size;      /* size in bytes */
    uint64_t refine_offset;  /* 128-byte aligned offset to optional refine_net TRT engine (0 if absent) */
    uint64_t refine_size;    /* size in bytes */
    uint32_t frame_h;        /* Flow network height */
    uint32_t frame_w;        /* Flow network width */
    uint32_t out_channels;   /* 5: (fx0, fy0, fx1, fy1, mask_logit) or 4: (fx0, fy0, fx1, fy1) */
    uint32_t default_fps;    /* Target output FPS metadata (e.g. 60 or 120) */
    float    flow_scale;     /* Scale factor from raw network flow to pixels */
    float    max_flow_px;    /* Clamp bound for optical flow components in pixels */
    uint32_t flags;          /* AWFL_FLAG_* bitmask */
    uint8_t  reserved[60];
};

static_assert(sizeof(AwflHeaderV1) == 128, "AwflHeaderV1 must be 128 bytes");

struct FlowCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwflHeaderV1 hdr;

    int                          loaded;
    int                          has_refine;
    int                          flow_in_ch;
    int                          flow_out_ch;
    int                          flow_in_fp16;
    int                          flow_out_fp16;
    int                          refine_in_fp16;
    int                          refine_out_fp16;
    const char                  *flow_in_name;
    const char                  *flow_out_name;
    const char                  *refine_in_name;
    const char                  *refine_out_name;

    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *flow_engine;
    nvinfer1::IExecutionContext *flow_ctx;
    nvinfer1::ICudaEngine       *refine_engine;
    nvinfer1::IExecutionContext *refine_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Derived geometry */
    size_t frame_pixels;

    /* GPU scratch buffers */
    uint8_t *d_src0_rgb8;
    uint8_t *d_src1_rgb8;
    size_t   d_src_cap;

    uint8_t *d_f0_rgb8;          /* [H, W, 3] resized frame 0 */
    uint8_t *d_f1_rgb8;          /* [H, W, 3] resized frame 1 */
    uint8_t *d_out_rgb8;         /* [H, W, 3] synthesized intermediate frame */

    float   *d_pair_nchw_f32;    /* [1, flow_in_ch, H, W] */
    __half  *d_pair_nchw_f16;    /* [1, flow_in_ch, H, W] */
    float   *d_flow_raw_f32;     /* [1, flow_out_ch, H, W] */
    __half  *d_flow_raw_f16;     /* [1, flow_out_ch, H, W] */

    float   *d_flow4_f32;        /* [4, H, W] scaled/clamped flow (fx0, fy0, fx1, fy1) */
    float   *d_mask_f32;         /* [H, W] occlusion mask in [0, 1] */
    float   *d_mag_f32;          /* [H, W] motion magnitude in pixels */
    float   *d_stats_acc;        /* [8] reduction accumulator + finalized stats */

    float   *d_ref_in_f32;       /* [1, 3, H, W] optional refine_net input */
    __half  *d_ref_in_f16;
    float   *d_ref_out_f32;      /* [1, 3, H, W] optional refine_net output */
    __half  *d_ref_out_f16;
};

/* ============================================================================
 * 1. CUDA Kernels (Preprocess, Bilinear Backward-Warp & Occlusion Blend, Stats)
 * ============================================================================ */

__device__ __forceinline__ float flow_sample_rgb8_bilinear(
    const uint8_t *src,
    int            src_w,
    int            src_h,
    float          fx,
    float          fy,
    int            ch
) {
    float x = fminf(fmaxf(fx, 0.0f), (float)(src_w - 1));
    float y = fminf(fmaxf(fy, 0.0f), (float)(src_h - 1));
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    int x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;
    int y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;
    float dx = x - (float)x0;
    float dy = y - (float)y0;

    float v00 = (float)src[((size_t)y0 * (size_t)src_w + (size_t)x0) * 3u + (size_t)ch];
    float v10 = (float)src[((size_t)y0 * (size_t)src_w + (size_t)x1) * 3u + (size_t)ch];
    float v01 = (float)src[((size_t)y1 * (size_t)src_w + (size_t)x0) * 3u + (size_t)ch];
    float v11 = (float)src[((size_t)y1 * (size_t)src_w + (size_t)x1) * 3u + (size_t)ch];

    float top = v00 + (v10 - v00) * dx;
    float bot = v01 + (v11 - v01) * dx;
    return top + (bot - top) * dy;
}

__global__ void k_flow_pack_pair_nchw(
    const uint8_t *src0_rgb8,
    const uint8_t *src1_rgb8,
    int            src_w,
    int            src_h,
    uint8_t       *dst_f0_rgb8,
    uint8_t       *dst_f1_rgb8,
    float         *dst_f32,
    __half        *dst_f16,
    int            dst_w,
    int            dst_h,
    int            in_ch,
    float          timestep
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)dst_w * (size_t)dst_h;
    if (idx >= hw) return;

    int dx = (int)(idx % (size_t)dst_w);
    int dy = (int)(idx / (size_t)dst_w);

    float r0, g0, b0, r1, g1, b1;
    if (src_w == dst_w && src_h == dst_h) {
        size_t off = idx * 3u;
        r0 = (float)src0_rgb8[off + 0u];
        g0 = (float)src0_rgb8[off + 1u];
        b0 = (float)src0_rgb8[off + 2u];
        r1 = (float)src1_rgb8[off + 0u];
        g1 = (float)src1_rgb8[off + 1u];
        b1 = (float)src1_rgb8[off + 2u];
    } else {
        float sx = ((float)dx + 0.5f) * ((float)src_w / (float)dst_w) - 0.5f;
        float sy = ((float)dy + 0.5f) * ((float)src_h / (float)dst_h) - 0.5f;
        r0 = flow_sample_rgb8_bilinear(src0_rgb8, src_w, src_h, sx, sy, 0);
        g0 = flow_sample_rgb8_bilinear(src0_rgb8, src_w, src_h, sx, sy, 1);
        b0 = flow_sample_rgb8_bilinear(src0_rgb8, src_w, src_h, sx, sy, 2);
        r1 = flow_sample_rgb8_bilinear(src1_rgb8, src_w, src_h, sx, sy, 0);
        g1 = flow_sample_rgb8_bilinear(src1_rgb8, src_w, src_h, sx, sy, 1);
        b1 = flow_sample_rgb8_bilinear(src1_rgb8, src_w, src_h, sx, sy, 2);
    }

    size_t out_off = idx * 3u;
    dst_f0_rgb8[out_off + 0u] = (uint8_t)fminf(fmaxf(r0 + 0.5f, 0.0f), 255.0f);
    dst_f0_rgb8[out_off + 1u] = (uint8_t)fminf(fmaxf(g0 + 0.5f, 0.0f), 255.0f);
    dst_f0_rgb8[out_off + 2u] = (uint8_t)fminf(fmaxf(b0 + 0.5f, 0.0f), 255.0f);
    dst_f1_rgb8[out_off + 0u] = (uint8_t)fminf(fmaxf(r1 + 0.5f, 0.0f), 255.0f);
    dst_f1_rgb8[out_off + 1u] = (uint8_t)fminf(fmaxf(g1 + 0.5f, 0.0f), 255.0f);
    dst_f1_rgb8[out_off + 2u] = (uint8_t)fminf(fmaxf(b1 + 0.5f, 0.0f), 255.0f);

    const float inv255 = 1.0f / 255.0f;
    float nr0 = r0 * inv255, ng0 = g0 * inv255, nb0 = b0 * inv255;
    float nr1 = r1 * inv255, ng1 = g1 * inv255, nb1 = b1 * inv255;

    if (dst_f32) {
        dst_f32[0u * hw + idx] = nr0;
        dst_f32[1u * hw + idx] = ng0;
        dst_f32[2u * hw + idx] = nb0;
        dst_f32[3u * hw + idx] = nr1;
        dst_f32[4u * hw + idx] = ng1;
        dst_f32[5u * hw + idx] = nb1;
        if (in_ch >= 7) {
            dst_f32[6u * hw + idx] = timestep;
        }
    }
    if (dst_f16) {
        dst_f16[0u * hw + idx] = __float2half(nr0);
        dst_f16[1u * hw + idx] = __float2half(ng0);
        dst_f16[2u * hw + idx] = __float2half(nb0);
        dst_f16[3u * hw + idx] = __float2half(nr1);
        dst_f16[4u * hw + idx] = __float2half(ng1);
        dst_f16[5u * hw + idx] = __float2half(nb1);
        if (in_ch >= 7) {
            dst_f16[6u * hw + idx] = __float2half(timestep);
        }
    }
}

/* CUDA Bilinear Backward-Warp & Occlusion-Blended Intermediate RGB8 Synthesis Kernel:
 *   Reads bidirectional optical flow F_{t->0} = (fx0, fy0), F_{t->1} = (fx1, fy1)
 *   and occlusion mask logit M (channel 4 if out_ch >= 5, else 1 - t).
 *   Backward-warps frame0 at (x + fx0, y + fy0) and frame1 at (x + fx1, y + fy1),
 *   then blends: I_t = m * W(I_0, F_{t->0}) + (1 - m) * W(I_1, F_{t->1}).
 */
__global__ void k_flow_backward_warp_blend(
    const uint8_t *f0_rgb8,
    const uint8_t *f1_rgb8,
    const float   *flow_raw_f32,
    const __half  *flow_raw_f16,
    int            flow_is_f16,
    int            out_ch,
    int            width,
    int            height,
    float          timestep,
    float          flow_scale,
    float          max_flow_px,
    uint8_t       *out_rgb8,
    float         *out_flow4_f32,
    float         *out_mask_f32,
    float         *out_mag_f32
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)width * (size_t)height;
    if (idx >= hw) return;

    int x = (int)(idx % (size_t)width);
    int y = (int)(idx / (size_t)width);

    auto read_ch = [&](int c) -> float {
        size_t off = (size_t)c * hw + idx;
        float v = flow_is_f16 ? __half2float(flow_raw_f16[off]) : flow_raw_f32[off];
        if (!(v == v) || isinf(v)) v = 0.0f;
        return v;
    };

    float fx0 = read_ch(0) * flow_scale;
    float fy0 = read_ch(1) * flow_scale;
    float fx1 = read_ch(2) * flow_scale;
    float fy1 = read_ch(3) * flow_scale;

    fx0 = fminf(fmaxf(fx0, -max_flow_px), max_flow_px);
    fy0 = fminf(fmaxf(fy0, -max_flow_px), max_flow_px);
    fx1 = fminf(fmaxf(fx1, -max_flow_px), max_flow_px);
    fy1 = fminf(fmaxf(fy1, -max_flow_px), max_flow_px);

    float m;
    if (out_ch >= 5) {
        float logit = read_ch(4);
        /* Blend network occlusion prior gently with temporal position so t=0/1 endpoints stay coherent */
        float net_m = 1.0f / (1.0f + expf(-fminf(fmaxf(logit, -12.0f), 12.0f)));
        float t_prior = 1.0f - fminf(fmaxf(timestep, 0.0f), 1.0f);
        m = 0.7f * net_m + 0.3f * t_prior;
    } else {
        m = 1.0f - fminf(fmaxf(timestep, 0.0f), 1.0f);
    }
    m = fminf(fmaxf(m, 0.0f), 1.0f);
    float om = 1.0f - m;

    float sx0 = (float)x + fx0;
    float sy0 = (float)y + fy0;
    float sx1 = (float)x + fx1;
    float sy1 = (float)y + fy1;

    float r0 = flow_sample_rgb8_bilinear(f0_rgb8, width, height, sx0, sy0, 0);
    float g0 = flow_sample_rgb8_bilinear(f0_rgb8, width, height, sx0, sy0, 1);
    float b0 = flow_sample_rgb8_bilinear(f0_rgb8, width, height, sx0, sy0, 2);

    float r1 = flow_sample_rgb8_bilinear(f1_rgb8, width, height, sx1, sy1, 0);
    float g1 = flow_sample_rgb8_bilinear(f1_rgb8, width, height, sx1, sy1, 1);
    float b1 = flow_sample_rgb8_bilinear(f1_rgb8, width, height, sx1, sy1, 2);

    float ro = m * r0 + om * r1;
    float go = m * g0 + om * g1;
    float bo = m * b0 + om * b1;

    size_t out_off = idx * 3u;
    out_rgb8[out_off + 0u] = (uint8_t)fminf(fmaxf(ro + 0.5f, 0.0f), 255.0f);
    out_rgb8[out_off + 1u] = (uint8_t)fminf(fmaxf(go + 0.5f, 0.0f), 255.0f);
    out_rgb8[out_off + 2u] = (uint8_t)fminf(fmaxf(bo + 0.5f, 0.0f), 255.0f);

    out_flow4_f32[0u * hw + idx] = fx0;
    out_flow4_f32[1u * hw + idx] = fy0;
    out_flow4_f32[2u * hw + idx] = fx1;
    out_flow4_f32[3u * hw + idx] = fy1;
    out_mask_f32[idx] = m;

    float mag0 = hypotf(fx0, fy0);
    float mag1 = hypotf(fx1, fy1);
    out_mag_f32[idx] = 0.5f * (mag0 + mag1);
}

/* Optional refine_net adapters */
__global__ void k_flow_rgb8_to_nchw(
    const uint8_t *src_rgb8,
    float         *dst_f32,
    __half        *dst_f16,
    size_t         hw
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= hw) return;
    const float inv255 = 1.0f / 255.0f;
    float r = (float)src_rgb8[idx * 3u + 0u] * inv255;
    float g = (float)src_rgb8[idx * 3u + 1u] * inv255;
    float b = (float)src_rgb8[idx * 3u + 2u] * inv255;
    if (dst_f32) {
        dst_f32[idx]           = r;
        dst_f32[hw + idx]      = g;
        dst_f32[2u * hw + idx] = b;
    }
    if (dst_f16) {
        dst_f16[idx]           = __float2half(r);
        dst_f16[hw + idx]      = __float2half(g);
        dst_f16[2u * hw + idx] = __float2half(b);
    }
}

__global__ void k_flow_nchw_to_rgb8(
    const float  *src_f32,
    const __half *src_f16,
    int           is_f16,
    uint8_t      *dst_rgb8,
    size_t        hw
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx >= hw) return;
    float r = is_f16 ? __half2float(src_f16[idx])           : src_f32[idx];
    float g = is_f16 ? __half2float(src_f16[hw + idx])      : src_f32[hw + idx];
    float b = is_f16 ? __half2float(src_f16[2u * hw + idx]) : src_f32[2u * hw + idx];
    if (!(r == r)) r = 0.0f;
    if (!(g == g)) g = 0.0f;
    if (!(b == b)) b = 0.0f;
    dst_rgb8[idx * 3u + 0u] = (uint8_t)fminf(fmaxf(r * 255.0f + 0.5f, 0.0f), 255.0f);
    dst_rgb8[idx * 3u + 1u] = (uint8_t)fminf(fmaxf(g * 255.0f + 0.5f, 0.0f), 255.0f);
    dst_rgb8[idx * 3u + 2u] = (uint8_t)fminf(fmaxf(b * 255.0f + 0.5f, 0.0f), 255.0f);
}

/* Block-parallel motion-vector statistics reduction:
 *   stats[0] = mean_mag_px
 *   stats[1] = max_mag_px
 *   stats[2] = mean_fx0
 *   stats[3] = mean_fy0
 *   stats[4] = mean_fx1
 *   stats[5] = mean_fy1
 *   stats[6] = mean_occlusion
 *   stats[7] = high_motion_ratio (fraction of pixels with mag > 2.0 px)
 */
__global__ void k_flow_reduce_stats(
    const float *flow4_f32,
    const float *mask_f32,
    const float *mag_f32,
    size_t       hw,
    float       *stats_acc
) {
    __shared__ float s_mag[256];
    __shared__ float s_max[256];
    __shared__ float s_fx0[256];
    __shared__ float s_fy0[256];
    __shared__ float s_fx1[256];
    __shared__ float s_fy1[256];
    __shared__ float s_occ[256];
    __shared__ float s_hi[256];

    int tid = (int)threadIdx.x;
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)tid;

    if (idx < hw) {
        float mg = mag_f32[idx];
        s_mag[tid] = mg;
        s_max[tid] = mg;
        s_fx0[tid] = flow4_f32[0u * hw + idx];
        s_fy0[tid] = flow4_f32[1u * hw + idx];
        s_fx1[tid] = flow4_f32[2u * hw + idx];
        s_fy1[tid] = flow4_f32[3u * hw + idx];
        s_occ[tid] = mask_f32[idx];
        s_hi[tid]  = (mg > 2.0f) ? 1.0f : 0.0f;
    } else {
        s_mag[tid] = 0.0f;
        s_max[tid] = 0.0f;
        s_fx0[tid] = 0.0f;
        s_fy0[tid] = 0.0f;
        s_fx1[tid] = 0.0f;
        s_fy1[tid] = 0.0f;
        s_occ[tid] = 0.0f;
        s_hi[tid]  = 0.0f;
    }
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_mag[tid] += s_mag[tid + stride];
            if (s_max[tid + stride] > s_max[tid]) s_max[tid] = s_max[tid + stride];
            s_fx0[tid] += s_fx0[tid + stride];
            s_fy0[tid] += s_fy0[tid + stride];
            s_fx1[tid] += s_fx1[tid + stride];
            s_fy1[tid] += s_fy1[tid + stride];
            s_occ[tid] += s_occ[tid + stride];
            s_hi[tid]  += s_hi[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        atomicAdd(&stats_acc[0], s_mag[0]);
        /* Non-negative float atomicMax via ordered bitcast */
        float vmax = fmaxf(s_max[0], 0.0f);
        atomicMax((int *)&stats_acc[1], __float_as_int(vmax));
        atomicAdd(&stats_acc[2], s_fx0[0]);
        atomicAdd(&stats_acc[3], s_fy0[0]);
        atomicAdd(&stats_acc[4], s_fx1[0]);
        atomicAdd(&stats_acc[5], s_fy1[0]);
        atomicAdd(&stats_acc[6], s_occ[0]);
        atomicAdd(&stats_acc[7], s_hi[0]);
    }
}

__global__ void k_flow_finalize_stats(float *stats_acc, size_t hw) {
    if (threadIdx.x == 0 && blockIdx.x == 0 && hw > 0) {
        float inv_n = 1.0f / (float)hw;
        stats_acc[0] *= inv_n;
        /* stats_acc[1] is already max_mag_px */
        stats_acc[2] *= inv_n;
        stats_acc[3] *= inv_n;
        stats_acc[4] *= inv_n;
        stats_acc[5] *= inv_n;
        stats_acc[6] *= inv_n;
        stats_acc[7] *= inv_n;
    }
}

/* ============================================================================
 * 2. Pure C 8-bit RGB PNG Encoder (RFC 1950/1951 Stored DEFLATE, zero PIL/zlib)
 * ============================================================================ */

static void fl_png_write_be32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)((v >> 24) & 0xFFu);
    dst[1] = (uint8_t)((v >> 16) & 0xFFu);
    dst[2] = (uint8_t)((v >> 8) & 0xFFu);
    dst[3] = (uint8_t)(v & 0xFFu);
}

static uint32_t fl_png_crc32(const uint8_t *data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; i++) {
        crc ^= (uint32_t)data[i];
        for (int b = 0; b < 8; b++) {
            uint32_t mask = -(crc & 1u);
            crc = (crc >> 1) ^ (0xEDB88320u & mask);
        }
    }
    return ~crc;
}

static int fl_png_append_chunk(
    uint8_t       *out,
    size_t         cap,
    size_t        *pos,
    const char     type[4],
    const uint8_t *payload,
    size_t         plen
) {
    if (*pos + 12u + plen > cap) return -1;
    uint8_t *p = out + *pos;
    fl_png_write_be32(p, (uint32_t)plen);
    memcpy(p + 4, type, 4);
    if (plen > 0 && payload) memcpy(p + 8, payload, plen);
    uint32_t crc = fl_png_crc32(p + 4, 4u + plen);
    fl_png_write_be32(p + 8 + plen, crc);
    *pos += 12u + plen;
    return 0;
}

extern "C" int awzeal_flow_encode_rgb8_png(
    const uint8_t *rgb8,
    int            width,
    int            height,
    uint8_t       *out_png,
    size_t         out_cap,
    size_t        *out_len
) {
    if (!rgb8 || width <= 0 || height <= 0 || !out_png || !out_len) return -1;

    size_t row_bytes = (size_t)width * 3u;
    size_t raw_len = (size_t)height * (1u + row_bytes);
    size_t n_blocks = (raw_len + 65534u) / 65535u;
    if (n_blocks == 0) n_blocks = 1;
    size_t zlib_len = 2u + raw_len + n_blocks * 5u + 4u;
    size_t total_needed = 8u + (12u + 13u) + (12u + zlib_len) + 12u;
    if (out_cap < total_needed) return -2;

    static const uint8_t kPngSig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    size_t pos = 0;
    memcpy(out_png, kPngSig, 8);
    pos += 8;

    /* IHDR: width, height, bit_depth=8, color_type=2 (RGB), comp=0, filter=0, interlace=0 */
    uint8_t ihdr[13];
    fl_png_write_be32(ihdr + 0, (uint32_t)width);
    fl_png_write_be32(ihdr + 4, (uint32_t)height);
    ihdr[8]  = 8;  /* 8-bit */
    ihdr[9]  = 2;  /* Truecolor RGB */
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    if (fl_png_append_chunk(out_png, out_cap, &pos, "IHDR", ihdr, 13) != 0) return -3;

    /* IDAT: zlib stored-DEFLATE stream built directly in out_png */
    uint8_t *idat_hdr = out_png + pos;
    fl_png_write_be32(idat_hdr, (uint32_t)zlib_len);
    memcpy(idat_hdr + 4, "IDAT", 4);
    uint8_t *z = idat_hdr + 8;
    size_t zp = 0;

    z[zp++] = 0x78;
    z[zp++] = 0x01;

    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    const uint32_t MOD_ADLER = 65521u;

    size_t raw_emitted = 0;
    int cur_y = 0;
    size_t cur_col = 0; /* 0 = filter byte, 1..row_bytes = RGB8 bytes */

    while (raw_emitted < raw_len) {
        size_t rem = raw_len - raw_emitted;
        uint16_t blen = (rem > 65535u) ? 65535u : (uint16_t)rem;
        uint8_t bfinal = (raw_emitted + blen >= raw_len) ? 1u : 0u;
        uint16_t nlen = (uint16_t)(~blen);

        z[zp++] = bfinal;
        z[zp++] = (uint8_t)(blen & 0xFFu);
        z[zp++] = (uint8_t)((blen >> 8) & 0xFFu);
        z[zp++] = (uint8_t)(nlen & 0xFFu);
        z[zp++] = (uint8_t)((nlen >> 8) & 0xFFu);

        size_t left = blen;
        while (left > 0) {
            if (cur_col == 0) {
                z[zp++] = 0u; /* PNG filter type 0 (None) */
                s2 += s1;
                if (s2 >= MOD_ADLER) s2 -= MOD_ADLER;
                cur_col = 1;
                left--;
                raw_emitted++;
            } else {
                size_t byte_in_row = cur_col - 1u;
                size_t avail = row_bytes - byte_in_row;
                size_t take = (left < avail) ? left : avail;
                const uint8_t *src_row = rgb8 + (size_t)cur_y * row_bytes + byte_in_row;
                memcpy(z + zp, src_row, take);
                for (size_t i = 0; i < take; i++) {
                    s1 += src_row[i];
                    if (s1 >= MOD_ADLER) s1 -= MOD_ADLER;
                    s2 += s1;
                    if (s2 >= MOD_ADLER) s2 -= MOD_ADLER;
                }
                zp += take;
                cur_col += take;
                left -= take;
                raw_emitted += take;
                if (cur_col == row_bytes + 1u) {
                    cur_col = 0;
                    cur_y++;
                }
            }
        }
    }

    uint32_t adler = (s2 << 16) | s1;
    fl_png_write_be32(z + zp, adler);
    zp += 4;

    uint32_t idat_crc = fl_png_crc32(idat_hdr + 4, 4u + zp);
    fl_png_write_be32(idat_hdr + 8 + zp, idat_crc);
    pos += 12u + zp;

    if (fl_png_append_chunk(out_png, out_cap, &pos, "IEND", nullptr, 0) != 0) return -4;

    *out_len = pos;
    return 0;
}

/* ============================================================================
 * 3. TRT Helpers, Lifecycle & On-Demand 0-MiB VRAM Management
 * ============================================================================ */

static int fl_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *fl_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (preferred && fl_engine_has_tensor(eng, preferred)) return preferred;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && eng->getTensorIOMode(tn) == mode) return tn;
    }
    return nullptr;
}

static int fl_maybe_set_shape(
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

static void fl_free_gpu(FlowCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_src0_rgb8)     { cudaFree(ctx->d_src0_rgb8);     ctx->d_src0_rgb8 = nullptr; }
    if (ctx->d_src1_rgb8)     { cudaFree(ctx->d_src1_rgb8);     ctx->d_src1_rgb8 = nullptr; }
    ctx->d_src_cap = 0;
    if (ctx->d_f0_rgb8)       { cudaFree(ctx->d_f0_rgb8);       ctx->d_f0_rgb8 = nullptr; }
    if (ctx->d_f1_rgb8)       { cudaFree(ctx->d_f1_rgb8);       ctx->d_f1_rgb8 = nullptr; }
    if (ctx->d_out_rgb8)      { cudaFree(ctx->d_out_rgb8);      ctx->d_out_rgb8 = nullptr; }
    if (ctx->d_pair_nchw_f32) { cudaFree(ctx->d_pair_nchw_f32); ctx->d_pair_nchw_f32 = nullptr; }
    if (ctx->d_pair_nchw_f16) { cudaFree(ctx->d_pair_nchw_f16); ctx->d_pair_nchw_f16 = nullptr; }
    if (ctx->d_flow_raw_f32)  { cudaFree(ctx->d_flow_raw_f32);  ctx->d_flow_raw_f32 = nullptr; }
    if (ctx->d_flow_raw_f16)  { cudaFree(ctx->d_flow_raw_f16);  ctx->d_flow_raw_f16 = nullptr; }
    if (ctx->d_flow4_f32)     { cudaFree(ctx->d_flow4_f32);     ctx->d_flow4_f32 = nullptr; }
    if (ctx->d_mask_f32)      { cudaFree(ctx->d_mask_f32);      ctx->d_mask_f32 = nullptr; }
    if (ctx->d_mag_f32)       { cudaFree(ctx->d_mag_f32);       ctx->d_mag_f32 = nullptr; }
    if (ctx->d_stats_acc)     { cudaFree(ctx->d_stats_acc);     ctx->d_stats_acc = nullptr; }
    if (ctx->d_ref_in_f32)    { cudaFree(ctx->d_ref_in_f32);    ctx->d_ref_in_f32 = nullptr; }
    if (ctx->d_ref_in_f16)    { cudaFree(ctx->d_ref_in_f16);    ctx->d_ref_in_f16 = nullptr; }
    if (ctx->d_ref_out_f32)   { cudaFree(ctx->d_ref_out_f32);   ctx->d_ref_out_f32 = nullptr; }
    if (ctx->d_ref_out_f16)   { cudaFree(ctx->d_ref_out_f16);   ctx->d_ref_out_f16 = nullptr; }

    delete ctx->refine_ctx;    ctx->refine_ctx = nullptr;
    delete ctx->refine_engine; ctx->refine_engine = nullptr;
    delete ctx->flow_ctx;      ctx->flow_ctx = nullptr;
    delete ctx->flow_engine;   ctx->flow_engine = nullptr;
    delete ctx->runtime;       ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int fl_load_gpu(FlowCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_flow_trt_logger);
    if (!ctx->runtime) { fl_free_gpu(ctx); return -4; }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: flow_net (required) */
    ctx->flow_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.flow_offset, (size_t)ctx->hdr.flow_size
    );
    if (!ctx->flow_engine) { fl_free_gpu(ctx); return -5; }
    ctx->flow_ctx = ctx->flow_engine->createExecutionContext();
    if (!ctx->flow_ctx) { fl_free_gpu(ctx); return -6; }

    ctx->flow_in_name  = fl_find_io_tensor(ctx->flow_engine, nvinfer1::TensorIOMode::kINPUT, "frames");
    ctx->flow_out_name = fl_find_io_tensor(ctx->flow_engine, nvinfer1::TensorIOMode::kOUTPUT, "flow_mask");
    if (!ctx->flow_in_name || !ctx->flow_out_name) { fl_free_gpu(ctx); return -7; }

    nvinfer1::Dims fin_dims = ctx->flow_engine->getTensorShape(ctx->flow_in_name);
    nvinfer1::Dims fout_dims = ctx->flow_engine->getTensorShape(ctx->flow_out_name);
    ctx->flow_in_ch  = (fin_dims.nbDims == 4 && fin_dims.d[1] > 0) ? (int)fin_dims.d[1] : 7;
    ctx->flow_out_ch = (fout_dims.nbDims == 4 && fout_dims.d[1] > 0) ? (int)fout_dims.d[1]
                     : (int)(ctx->hdr.out_channels > 0 ? ctx->hdr.out_channels : 5u);

    ctx->flow_in_fp16  = (ctx->flow_engine->getTensorDataType(ctx->flow_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
    ctx->flow_out_fp16 = (ctx->flow_engine->getTensorDataType(ctx->flow_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 1: refine_net (optional) */
    ctx->has_refine = 0;
    if (ctx->hdr.refine_size > 0) {
        ctx->refine_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.refine_offset, (size_t)ctx->hdr.refine_size
        );
        if (!ctx->refine_engine) { fl_free_gpu(ctx); return -8; }
        ctx->refine_ctx = ctx->refine_engine->createExecutionContext();
        if (!ctx->refine_ctx) { fl_free_gpu(ctx); return -9; }

        ctx->refine_in_name  = fl_find_io_tensor(ctx->refine_engine, nvinfer1::TensorIOMode::kINPUT, "warped");
        ctx->refine_out_name = fl_find_io_tensor(ctx->refine_engine, nvinfer1::TensorIOMode::kOUTPUT, "refined");
        if (!ctx->refine_in_name || !ctx->refine_out_name) { fl_free_gpu(ctx); return -10; }

        ctx->refine_in_fp16  = (ctx->refine_engine->getTensorDataType(ctx->refine_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->refine_out_fp16 = (ctx->refine_engine->getTensorDataType(ctx->refine_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_refine = 1;
    }

    /* Allocate VRAM scratch buffers */
    size_t hw = ctx->frame_pixels;
    size_t rgb_b = 3u * hw;
    size_t pair_elems = (size_t)ctx->flow_in_ch * hw;
    size_t raw_elems  = (size_t)ctx->flow_out_ch * hw;
    size_t flow4_b    = 4u * hw * sizeof(float);
    size_t mask_b     = hw * sizeof(float);
    size_t mag_b      = hw * sizeof(float);
    size_t stats_b    = 8u * sizeof(float);
    size_t scratch_b  = 0;

    if (cudaMalloc(&ctx->d_src0_rgb8, rgb_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_src1_rgb8, rgb_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_f0_rgb8, rgb_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_f1_rgb8, rgb_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_out_rgb8, rgb_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_flow4_f32, flow4_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_mask_f32, mask_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_mag_f32, mag_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_stats_acc, stats_b) != cudaSuccess) {
        fl_free_gpu(ctx);
        return -11;
    }
    ctx->d_src_cap = rgb_b;
    scratch_b += 5u * rgb_b + flow4_b + mask_b + mag_b + stats_b;

    if (ctx->flow_in_fp16) {
        if (cudaMalloc(&ctx->d_pair_nchw_f16, pair_elems * sizeof(__half)) != cudaSuccess) {
            fl_free_gpu(ctx); return -12;
        }
        scratch_b += pair_elems * sizeof(__half);
    } else {
        if (cudaMalloc(&ctx->d_pair_nchw_f32, pair_elems * sizeof(float)) != cudaSuccess) {
            fl_free_gpu(ctx); return -12;
        }
        scratch_b += pair_elems * sizeof(float);
    }

    if (ctx->flow_out_fp16) {
        if (cudaMalloc(&ctx->d_flow_raw_f16, raw_elems * sizeof(__half)) != cudaSuccess) {
            fl_free_gpu(ctx); return -13;
        }
        scratch_b += raw_elems * sizeof(__half);
    } else {
        if (cudaMalloc(&ctx->d_flow_raw_f32, raw_elems * sizeof(float)) != cudaSuccess) {
            fl_free_gpu(ctx); return -13;
        }
        scratch_b += raw_elems * sizeof(float);
    }

    if (ctx->has_refine) {
        size_t ref_elems = 3u * hw;
        if (ctx->refine_in_fp16) {
            if (cudaMalloc(&ctx->d_ref_in_f16, ref_elems * sizeof(__half)) != cudaSuccess) {
                fl_free_gpu(ctx); return -14;
            }
            scratch_b += ref_elems * sizeof(__half);
        } else {
            if (cudaMalloc(&ctx->d_ref_in_f32, ref_elems * sizeof(float)) != cudaSuccess) {
                fl_free_gpu(ctx); return -14;
            }
            scratch_b += ref_elems * sizeof(float);
        }
        if (ctx->refine_out_fp16) {
            if (cudaMalloc(&ctx->d_ref_out_f16, ref_elems * sizeof(__half)) != cudaSuccess) {
                fl_free_gpu(ctx); return -15;
            }
            scratch_b += ref_elems * sizeof(__half);
        } else {
            if (cudaMalloc(&ctx->d_ref_out_f32, ref_elems * sizeof(float)) != cudaSuccess) {
                fl_free_gpu(ctx); return -15;
            }
            scratch_b += ref_elems * sizeof(float);
        }
    }

    ctx->scratch_vram_bytes = scratch_b;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->flow_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.flow_size
               + (ctx->refine_engine ? ((size_t)ctx->refine_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.refine_size) : 0u);
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 4. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_flow_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwflHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwflHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwflHeaderV1));
    if (hdr.magic != AWFL_MAGIC || hdr.version != AWFL_VERSION) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.flow_size == 0 ||
        hdr.flow_offset + hdr.flow_size > sz ||
        (hdr.refine_size > 0 && hdr.refine_offset + hdr.refine_size > sz)) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.frame_h == 0 || hdr.frame_w == 0) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }

    FlowCtx *ctx = (FlowCtx *)calloc(1, sizeof(FlowCtx));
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
    ctx->frame_pixels = (size_t)hdr.frame_h * (size_t)hdr.frame_w;

    if (fl_load_gpu(ctx) != 0) {
        munmap(base, sz);
        close(fd);
        free(ctx);
        return nullptr;
    }
    return (void *)ctx;
}

extern "C" int awzeal_flow_reload(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    return fl_load_gpu((FlowCtx *)ctx_ptr);
}

extern "C" int awzeal_flow_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((FlowCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_flow_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    FlowCtx *ctx = (FlowCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_flow_get_dims(
    void *ctx_ptr,
    int  *out_w,
    int  *out_h,
    int  *out_ch,
    int  *out_fps,
    int  *out_has_refine
) {
    if (!ctx_ptr) return -1;
    FlowCtx *ctx = (FlowCtx *)ctx_ptr;
    if (out_w)          *out_w          = (int)ctx->hdr.frame_w;
    if (out_h)          *out_h          = (int)ctx->hdr.frame_h;
    if (out_ch)         *out_ch         = ctx->flow_out_ch > 0 ? ctx->flow_out_ch : (int)ctx->hdr.out_channels;
    if (out_fps)        *out_fps        = (int)(ctx->hdr.default_fps > 0 ? ctx->hdr.default_fps : 60u);
    if (out_has_refine) *out_has_refine = ctx->has_refine;
    return 0;
}

static int fl_ensure_src_upload(
    FlowCtx       *ctx,
    const uint8_t *f0_rgb8,
    const uint8_t *f1_rgb8,
    int            src_w,
    int            src_h
) {
    size_t src_bytes = (size_t)src_w * (size_t)src_h * 3u;
    if (src_bytes > ctx->d_src_cap) {
        if (ctx->d_src0_rgb8) cudaFree(ctx->d_src0_rgb8);
        if (ctx->d_src1_rgb8) cudaFree(ctx->d_src1_rgb8);
        ctx->d_src0_rgb8 = nullptr;
        ctx->d_src1_rgb8 = nullptr;
        ctx->d_src_cap = 0;
        if (cudaMalloc(&ctx->d_src0_rgb8, src_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_src1_rgb8, src_bytes) != cudaSuccess) {
            if (ctx->d_src0_rgb8) { cudaFree(ctx->d_src0_rgb8); ctx->d_src0_rgb8 = nullptr; }
            if (ctx->d_src1_rgb8) { cudaFree(ctx->d_src1_rgb8); ctx->d_src1_rgb8 = nullptr; }
            return -4;
        }
        ctx->d_src_cap = src_bytes;
    }
    if (cudaMemcpyAsync(ctx->d_src0_rgb8, f0_rgb8, src_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
        cudaMemcpyAsync(ctx->d_src1_rgb8, f1_rgb8, src_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }
    return 0;
}

static int fl_run_step_on_device_pair(
    FlowCtx       *ctx,
    int            src_w,
    int            src_h,
    float          timestep,
    volatile int  *preempt_flag,
    uint8_t       *out_rgb8,
    float         *out_flow4_f32,
    float         *out_mask_f32,
    float         *out_stats8
) {
    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_FLOW_ERR_PREEMPTED;
    }

    int fw = (int)ctx->hdr.frame_w;
    int fh = (int)ctx->hdr.frame_h;
    size_t hw = ctx->frame_pixels;
    int blocks = (int)((hw + 255u) / 256u);

    /* 1. Pack pair [1, 6|7, H, W] + resized RGB8 frames */
    k_flow_pack_pair_nchw<<<blocks, 256, 0, ctx->stream>>>(
        ctx->d_src0_rgb8, ctx->d_src1_rgb8,
        src_w, src_h,
        ctx->d_f0_rgb8, ctx->d_f1_rgb8,
        ctx->d_pair_nchw_f32, ctx->d_pair_nchw_f16,
        fw, fh, ctx->flow_in_ch, timestep
    );

    /* 2. Execute flow_net TRT engine */
    nvinfer1::Dims f_in_dims{4, {1, (int64_t)ctx->flow_in_ch, (int64_t)fh, (int64_t)fw}};
    if (!fl_maybe_set_shape(ctx->flow_engine, ctx->flow_ctx, ctx->flow_in_name, f_in_dims)) return -6;
    ctx->flow_ctx->setTensorAddress(
        ctx->flow_in_name,
        ctx->flow_in_fp16 ? (void *)ctx->d_pair_nchw_f16 : (void *)ctx->d_pair_nchw_f32
    );
    ctx->flow_ctx->setTensorAddress(
        ctx->flow_out_name,
        ctx->flow_out_fp16 ? (void *)ctx->d_flow_raw_f16 : (void *)ctx->d_flow_raw_f32
    );
    if (!ctx->flow_ctx->enqueueV3(ctx->stream)) return -7;

    /* P0 preemption boundary #1: after flow_net */
    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -8;
    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_FLOW_ERR_PREEMPTED;
    }

    /* 3. CUDA Bilinear Backward-Warp & Occlusion-Blended RGB8 Synthesis */
    float eff_scale = (ctx->hdr.flow_scale > 0.0f) ? ctx->hdr.flow_scale : 1.0f;
    float eff_max   = (ctx->hdr.max_flow_px > 0.0f) ? ctx->hdr.max_flow_px : 64.0f;

    k_flow_backward_warp_blend<<<blocks, 256, 0, ctx->stream>>>(
        ctx->d_f0_rgb8,
        ctx->d_f1_rgb8,
        ctx->d_flow_raw_f32,
        ctx->d_flow_raw_f16,
        ctx->flow_out_fp16,
        ctx->flow_out_ch,
        fw, fh,
        timestep,
        eff_scale,
        eff_max,
        ctx->d_out_rgb8,
        ctx->d_flow4_f32,
        ctx->d_mask_f32,
        ctx->d_mag_f32
    );

    /* 4. Optional refine_net TRT engine */
    if (ctx->has_refine && ctx->refine_engine && ctx->refine_ctx) {
        k_flow_rgb8_to_nchw<<<blocks, 256, 0, ctx->stream>>>(
            ctx->d_out_rgb8, ctx->d_ref_in_f32, ctx->d_ref_in_f16, hw
        );
        nvinfer1::Dims r_in_dims{4, {1, 3, (int64_t)fh, (int64_t)fw}};
        if (!fl_maybe_set_shape(ctx->refine_engine, ctx->refine_ctx, ctx->refine_in_name, r_in_dims)) return -9;
        ctx->refine_ctx->setTensorAddress(
            ctx->refine_in_name,
            ctx->refine_in_fp16 ? (void *)ctx->d_ref_in_f16 : (void *)ctx->d_ref_in_f32
        );
        ctx->refine_ctx->setTensorAddress(
            ctx->refine_out_name,
            ctx->refine_out_fp16 ? (void *)ctx->d_ref_out_f16 : (void *)ctx->d_ref_out_f32
        );
        if (!ctx->refine_ctx->enqueueV3(ctx->stream)) return -10;
        k_flow_nchw_to_rgb8<<<blocks, 256, 0, ctx->stream>>>(
            ctx->d_ref_out_f32, ctx->d_ref_out_f16, ctx->refine_out_fp16, ctx->d_out_rgb8, hw
        );

        /* P0 preemption boundary #2: after refine_net */
        cudaStreamSynchronize(ctx->stream);
        if (cudaGetLastError() != cudaSuccess) return -11;
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_FLOW_ERR_PREEMPTED;
        }
    }

    /* 5. GPU Motion-Vector Statistics Reduction */
    if (out_stats8) {
        if (cudaMemsetAsync(ctx->d_stats_acc, 0, 8u * sizeof(float), ctx->stream) != cudaSuccess) return -12;
        k_flow_reduce_stats<<<blocks, 256, 0, ctx->stream>>>(
            ctx->d_flow4_f32, ctx->d_mask_f32, ctx->d_mag_f32, hw, ctx->d_stats_acc
        );
        k_flow_finalize_stats<<<1, 1, 0, ctx->stream>>>(ctx->d_stats_acc, hw);
    }

    /* 6. Copy requested outputs D2H */
    if (out_rgb8) {
        if (cudaMemcpyAsync(out_rgb8, ctx->d_out_rgb8, 3u * hw, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }
    if (out_flow4_f32) {
        if (cudaMemcpyAsync(out_flow4_f32, ctx->d_flow4_f32, 4u * hw * sizeof(float),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -14;
        }
    }
    if (out_mask_f32) {
        if (cudaMemcpyAsync(out_mask_f32, ctx->d_mask_f32, hw * sizeof(float),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -15;
        }
    }
    if (out_stats8) {
        if (cudaMemcpyAsync(out_stats8, ctx->d_stats_acc, 8u * sizeof(float),
                            cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -16;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -17;
    }
    return 0;
}

extern "C" int awzeal_flow_interpolate(
    void          *ctx_ptr,
    const uint8_t *f0_rgb8,
    const uint8_t *f1_rgb8,
    int            src_w,
    int            src_h,
    float          timestep,
    volatile int  *preempt_flag,
    uint8_t       *out_rgb8,
    float         *out_flow4_f32,
    float         *out_mask_f32,
    float         *out_stats8
) {
    if (!ctx_ptr || !f0_rgb8 || !f1_rgb8 || src_w <= 0 || src_h <= 0) return -1;
    FlowCtx *ctx = (FlowCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_FLOW_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;

    int urc = fl_ensure_src_upload(ctx, f0_rgb8, f1_rgb8, src_w, src_h);
    if (urc != 0) return urc;

    float t = fminf(fmaxf(timestep, 0.0f), 1.0f);
    return fl_run_step_on_device_pair(
        ctx, src_w, src_h, t, preempt_flag,
        out_rgb8, out_flow4_f32, out_mask_f32, out_stats8
    );
}

/* Multi-step 2x / 4x / Nx interpolation:
 *   factor=2 -> 1 intermediate frame at t = 0.5
 *   factor=4 -> 3 intermediate frames at t = 0.25, 0.50, 0.75
 *   Uploads f0/f1 once to VRAM and runs (factor - 1) steps with P0 preemption checks between steps.
 */
extern "C" int awzeal_flow_interpolate_multi(
    void          *ctx_ptr,
    const uint8_t *f0_rgb8,
    const uint8_t *f1_rgb8,
    int            src_w,
    int            src_h,
    int            factor,
    volatile int  *preempt_flag,
    uint8_t       *out_frames_rgb8,
    float         *out_stats8_array
) {
    if (!ctx_ptr || !f0_rgb8 || !f1_rgb8 || src_w <= 0 || src_h <= 0 || factor < 2 || !out_frames_rgb8) {
        return -1;
    }
    FlowCtx *ctx = (FlowCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_FLOW_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;

    int urc = fl_ensure_src_upload(ctx, f0_rgb8, f1_rgb8, src_w, src_h);
    if (urc != 0) return urc;

    size_t frame_bytes = 3u * ctx->frame_pixels;
    int n_mid = factor - 1;
    for (int k = 1; k <= n_mid; k++) {
        float t = (float)k / (float)factor;
        uint8_t *dst_frame = out_frames_rgb8 + (size_t)(k - 1) * frame_bytes;
        float *dst_stats = out_stats8_array ? (out_stats8_array + (size_t)(k - 1) * 8u) : nullptr;
        int rc = fl_run_step_on_device_pair(
            ctx, src_w, src_h, t, preempt_flag,
            dst_frame, nullptr, nullptr, dst_stats
        );
        if (rc != 0) return rc;
    }
    return 0;
}

extern "C" void awzeal_flow_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    fl_free_gpu((FlowCtx *)ctx_ptr);
}

extern "C" void awzeal_flow_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    FlowCtx *ctx = (FlowCtx *)ctx_ptr;
    fl_free_gpu(ctx);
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
 * 5. Native TensorRT 10.13 Self-Test AWFL Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t fl_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void fl_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((fl_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(fl_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t fl_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_flow_build_selftest_plan(
    const char *out_path,
    int         frame_h,
    int         frame_w,
    int         fp16
) {
    if (!out_path || frame_h <= 0 || frame_w <= 0) return -1;

    uint64_t rng_state = 2026120309ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_flow_trt_logger);
    if (!builder) return -2;

    std::vector<uint8_t> flow_blob;
    {
        nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
        if (!net) { delete builder; return -3; }
        nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
        if (!cfg) { delete net; delete builder; return -4; }
        cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 128ULL << 20);
        if (fp16 && builder->platformHasFastFp16()) {
            cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
        }

        /* RIFE/RAFT-style compact bidirectional flow + occlusion mask network:
         *   Input:  frames [1, 7, H, W] (frame0 RGB + frame1 RGB + timestep plane t)
         *   Conv1:  7 -> 16 (3x3, pad 1) + ReLU
         *   Conv2: 16 -> 16 (3x3, pad 1) + ReLU
         *   Conv3: 16 -> 5  (3x3, pad 1) + Tanh
         *   Output: flow_mask [1, 5, H, W] (fx0, fy0, fx1, fy1, mask_logit)
         */
        const int in_ch = 7;
        const int mid_ch = 16;
        const int out_ch = 5;

        std::vector<float> w1((size_t)mid_ch * (size_t)in_ch * 9u);
        std::vector<float> b1((size_t)mid_ch, 0.02f);
        std::vector<float> w2((size_t)mid_ch * (size_t)mid_ch * 9u);
        std::vector<float> b2((size_t)mid_ch, 0.01f);
        std::vector<float> w3((size_t)out_ch * (size_t)mid_ch * 9u);
        std::vector<float> b3((size_t)out_ch, 0.0f);

        fl_fill_normal(w1, 0.22f, &rng_state);
        fl_fill_normal(w2, 0.16f, &rng_state);
        fl_fill_normal(w3, 0.18f, &rng_state);

        auto *inp = net->addInput("frames", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, in_ch, frame_h, frame_w}});
        auto *c1 = net->addConvolutionNd(
            *inp, mid_ch, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w1.data(), (int64_t)w1.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b1.data(), (int64_t)b1.size()}
        );
        c1->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        auto *r1 = net->addActivation(*c1->getOutput(0), nvinfer1::ActivationType::kRELU);

        auto *c2 = net->addConvolutionNd(
            *r1->getOutput(0), mid_ch, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w2.data(), (int64_t)w2.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b2.data(), (int64_t)b2.size()}
        );
        c2->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        auto *r2 = net->addActivation(*c2->getOutput(0), nvinfer1::ActivationType::kRELU);

        auto *c3 = net->addConvolutionNd(
            *r2->getOutput(0), out_ch, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w3.data(), (int64_t)w3.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b3.data(), (int64_t)b3.size()}
        );
        c3->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        auto *act = net->addActivation(*c3->getOutput(0), nvinfer1::ActivationType::kTANH);
        act->getOutput(0)->setName("flow_mask");
        net->markOutput(*act->getOutput(0));

        nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
        delete cfg;
        delete net;
        if (!mem || mem->size() == 0) {
            delete mem;
            delete builder;
            return -5;
        }
        flow_blob.resize(mem->size());
        memcpy(flow_blob.data(), mem->data(), mem->size());
        delete mem;
    }
    delete builder;

    /* Pack AWFL v1 bundle */
    size_t flow_off = fl_align128(sizeof(AwflHeaderV1));
    size_t total_sz = flow_off + flow_blob.size();

    AwflHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic         = AWFL_MAGIC;
    hdr.version       = AWFL_VERSION;
    hdr.flow_offset   = flow_off;
    hdr.flow_size     = flow_blob.size();
    hdr.refine_offset = 0;
    hdr.refine_size   = 0;
    hdr.frame_h       = (uint32_t)frame_h;
    hdr.frame_w       = (uint32_t)frame_w;
    hdr.out_channels  = 5u;
    hdr.default_fps   = 120u;
    hdr.flow_scale    = 8.0f;  /* Tanh [-1, 1] -> [-8, +8] px optical flow */
    hdr.max_flow_px   = 32.0f;
    hdr.flags         = AWFL_FLAG_NORMALIZED_FLOW | AWFL_FLAG_SUPPORTS_TIMESTEP;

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
    if (flow_off > pos) {
        size_t pad = flow_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = flow_off;
    }
    if (fwrite(flow_blob.data(), 1, flow_blob.size(), fp) != flow_blob.size() || pos + flow_blob.size() != total_sz) {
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
