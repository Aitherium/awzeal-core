/* awzeal_spatial.cu -- Plane 1 Native TensorRT 10.13 + CUDA Real-Time Depth
 * + Single-Image 3D Point-Cloud / Mesh-Out Kernel
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap
 *     + pure C 16-bit depth PNG encoder + pure C binary/ASCII PLY emitter.
 *   - Zero PyTorch, zero onnxruntime, zero PIL, zero Open3D, zero external compression libs.
 *
 * Single bundled `.plan` file ("AWSP" v1):
 *   128-byte header (magic="AWSP", version=1, 2 engine offset/size pairs,
 *                    input/depth/triplane geometry, camera FoV & depth range)
 *   + Engine 0: depth_net    (required: RGB [1, 3, in_h, in_w] -> depth [1, 1, depth_h, depth_w])
 *   + Engine 1: triplane_net (optional: RGB/RGBD -> triplanes [1, 3*C, R, R])
 *
 * Pipeline in VRAM (ZERO host round-trips between depth_net, triplane_net, unprojection):
 *   1. Upload HWC uint8 RGB -> d_src_rgb8
 *   2. CUDA k_spatial_rgb8_resize_to_nchw -> d_rgb_nchw [1, 3, in_h, in_w] (+ d_depth_rgb8 [depth_h, depth_w, 3])
 *   3. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   4. TRT depth_net(d_rgb_nchw) -> d_depth_raw [1, 1, depth_h, depth_w]
 *   5. Sync & check atomic P0 preempt_flag
 *   6. (Optional) TRT triplane_net(d_rgb_nchw or d_rgbd_nchw) -> d_triplane [1, 3*C, R, R]
 *   7. Sync & check atomic P0 preempt_flag
 *   8. CUDA k_spatial_depth_unproject -> d_depth_f32, d_depth_u16, d_xyz [depth_h*depth_w*3]
 *      (pinhole camera intrinsics fx, fy, cx, cy + optional triplane geometric refinement)
 *   9. D2H copy requested outputs + pure-C 16-bit PNG encoder + pure-C binary/ASCII PLY emitter
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_spatial.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_spatial.so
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

#define AWSP_MAGIC   0x50535741u /* "AWSP" little-endian */
#define AWSP_VERSION 1u
#define AWSP_FLAG_DISPARITY (1u << 0)
#define AWSP_FLAG_TRIPLANE  (1u << 1)
#define AWZEAL_SPATIAL_ERR_PREEMPTED (-100)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWSP v1 Bundle Header (128 bytes)
 * ============================================================================ */

class AwzealSpatialTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_spatial TRT ERR] %s\n", msg);
        }
    }
};

static AwzealSpatialTrtLogger g_spatial_trt_logger;

struct AwspHeaderV1 {
    uint32_t magic;             /* 0x50535741 ("AWSP") */
    uint32_t version;           /* 1 */
    uint64_t depth_offset;      /* 128-byte aligned offset to depth_net TRT engine */
    uint64_t depth_size;        /* size in bytes */
    uint64_t triplane_offset;   /* 128-byte aligned offset to triplane_net TRT engine (0 if absent) */
    uint64_t triplane_size;     /* size in bytes */
    uint32_t input_h;           /* RGB input height */
    uint32_t input_w;           /* RGB input width */
    uint32_t depth_h;           /* Depth output height */
    uint32_t depth_w;           /* Depth output width */
    uint32_t triplane_res;      /* Triplane feature map resolution R */
    uint32_t triplane_channels; /* Triplane channels per plane C (output has 3*C channels) */
    float    default_fov_deg;   /* Default horizontal FoV in degrees (e.g. 60.0f) */
    float    depth_min;         /* Min metric depth in meters (e.g. 0.1f) */
    float    depth_max;         /* Max metric depth in meters (e.g. 10.0f) */
    float    depth_scale;       /* Scale factor applied to network output */
    uint32_t flags;             /* bit 0: disparity output, bit 1: has_triplane */
    uint8_t  reserved[44];
};

static_assert(sizeof(AwspHeaderV1) == 128, "AwspHeaderV1 must be 128 bytes");

struct SpatialCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwspHeaderV1 hdr;

    int                          loaded;
    int                          has_triplane;
    int                          depth_in_fp16;
    int                          depth_out_fp16;
    int                          tri_in_fp16;
    int                          tri_out_fp16;
    int                          tri_expects_rgbd;
    const char                  *depth_in_name;
    const char                  *depth_out_name;
    const char                  *tri_in_name;
    const char                  *tri_out_name;

    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *depth_engine;
    nvinfer1::IExecutionContext *depth_ctx;
    nvinfer1::ICudaEngine       *tri_engine;
    nvinfer1::IExecutionContext *tri_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Derived geometry */
    size_t in_pixels;
    size_t depth_pixels;
    size_t tri_elems;

    /* GPU scratch buffers */
    uint8_t *d_src_rgb8;        /* dynamically grown HWC uint8 input buffer */
    size_t   d_src_rgb8_cap;
    float   *d_rgb_nchw_f32;    /* [1, 3, in_h, in_w] */
    __half  *d_rgb_nchw_f16;    /* [1, 3, in_h, in_w] (if fp16 input) */
    float   *d_depth_raw_f32;   /* [1, 1, depth_h, depth_w] */
    __half  *d_depth_raw_f16;   /* [1, 1, depth_h, depth_w] */
    float   *d_rgbd_f32;        /* [1, 4, depth_h, depth_w] (if triplane expects rgbd) */
    __half  *d_rgbd_f16;        /* [1, 4, depth_h, depth_w] */
    float   *d_tri_f32;         /* [1, 3*C, R, R] */
    __half  *d_tri_f16;         /* [1, 3*C, R, R] */
    float   *d_depth_metric;    /* [depth_h * depth_w] */
    uint16_t *d_depth_u16;      /* [depth_h * depth_w] */
    float   *d_xyz;             /* [depth_h * depth_w * 3] */
    uint8_t *d_depth_rgb8;      /* [depth_h * depth_w * 3] */
};

/* ============================================================================
 * 1. CUDA Kernels (RGB8 Bilinear Resize + NCHW, Depth->U16 + XYZ Unprojection)
 * ============================================================================ */

__device__ __forceinline__ float sample_rgb8_bilinear(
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

__global__ void k_spatial_rgb8_to_nchw(
    const uint8_t *src_rgb8,
    int            src_w,
    int            src_h,
    float         *dst_f32,
    __half        *dst_f16,
    int            dst_w,
    int            dst_h
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)dst_w * (size_t)dst_h;
    if (idx >= hw) return;

    int dx = (int)(idx % (size_t)dst_w);
    int dy = (int)(idx / (size_t)dst_w);

    float r, g, b;
    if (src_w == dst_w && src_h == dst_h) {
        size_t off = idx * 3u;
        r = (float)src_rgb8[off + 0u];
        g = (float)src_rgb8[off + 1u];
        b = (float)src_rgb8[off + 2u];
    } else {
        float sx = ((float)dx + 0.5f) * ((float)src_w / (float)dst_w) - 0.5f;
        float sy = ((float)dy + 0.5f) * ((float)src_h / (float)dst_h) - 0.5f;
        r = sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 0);
        g = sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 1);
        b = sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 2);
    }

    /* Normalize to [0, 1] */
    float rn = r * (1.0f / 255.0f);
    float gn = g * (1.0f / 255.0f);
    float bn = b * (1.0f / 255.0f);

    if (dst_f32) {
        dst_f32[idx]           = rn;
        dst_f32[hw + idx]      = gn;
        dst_f32[2u * hw + idx] = bn;
    }
    if (dst_f16) {
        dst_f16[idx]           = __float2half(rn);
        dst_f16[hw + idx]      = __float2half(gn);
        dst_f16[2u * hw + idx] = __float2half(bn);
    }
}

__global__ void k_spatial_resize_rgb8_for_depth(
    const uint8_t *src_rgb8,
    int            src_w,
    int            src_h,
    uint8_t       *dst_rgb8,
    int            dst_w,
    int            dst_h
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)dst_w * (size_t)dst_h;
    if (idx >= hw) return;

    int dx = (int)(idx % (size_t)dst_w);
    int dy = (int)(idx / (size_t)dst_w);
    size_t out_off = idx * 3u;

    if (src_w == dst_w && src_h == dst_h) {
        dst_rgb8[out_off + 0u] = src_rgb8[out_off + 0u];
        dst_rgb8[out_off + 1u] = src_rgb8[out_off + 1u];
        dst_rgb8[out_off + 2u] = src_rgb8[out_off + 2u];
        return;
    }

    float sx = ((float)dx + 0.5f) * ((float)src_w / (float)dst_w) - 0.5f;
    float sy = ((float)dy + 0.5f) * ((float)src_h / (float)dst_h) - 0.5f;
    float r = sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 0);
    float g = sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 1);
    float b = sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 2);

    dst_rgb8[out_off + 0u] = (uint8_t)fminf(fmaxf(r + 0.5f, 0.0f), 255.0f);
    dst_rgb8[out_off + 1u] = (uint8_t)fminf(fmaxf(g + 0.5f, 0.0f), 255.0f);
    dst_rgb8[out_off + 2u] = (uint8_t)fminf(fmaxf(b + 0.5f, 0.0f), 255.0f);
}

__global__ void k_spatial_pack_rgbd(
    const uint8_t *rgb8,
    const float   *depth_f32,
    const __half  *depth_f16,
    int            depth_is_f16,
    float         *dst_f32,
    __half        *dst_f16,
    int            w,
    int            h
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)w * (size_t)h;
    if (idx >= hw) return;

    float r = (float)rgb8[idx * 3u + 0u] * (1.0f / 255.0f);
    float g = (float)rgb8[idx * 3u + 1u] * (1.0f / 255.0f);
    float b = (float)rgb8[idx * 3u + 2u] * (1.0f / 255.0f);
    float d = depth_is_f16 ? __half2float(depth_f16[idx]) : depth_f32[idx];
    if (!(d == d)) d = 0.5f;

    if (dst_f32) {
        dst_f32[idx]           = r;
        dst_f32[hw + idx]      = g;
        dst_f32[2u * hw + idx] = b;
        dst_f32[3u * hw + idx] = d;
    }
    if (dst_f16) {
        dst_f16[idx]           = __float2half(r);
        dst_f16[hw + idx]      = __float2half(g);
        dst_f16[2u * hw + idx] = __float2half(b);
        dst_f16[3u * hw + idx] = __float2half(d);
    }
}

__global__ void k_spatial_f16_to_f32(const __half *src, float *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

/* CUDA Depth-to-Metric + 16-bit Quantization + Pinhole Unprojection Kernel:
 *   X = (u - cx) * Z / fx
 *   Y = (v - cy) * Z / fy
 *   Z = metric_depth in [depth_min, depth_max]
 *   Optional subtle triplane feature-plane refinement when triplane_f32 != nullptr.
 */
__global__ void k_spatial_depth_unproject(
    const float  *depth_raw_f32,
    const __half *depth_raw_f16,
    int           depth_is_f16,
    const float  *triplane_f32,
    int           tri_res,
    int           tri_ch,
    int           width,
    int           height,
    float         fx,
    float         fy,
    float         cx,
    float         cy,
    float         depth_min,
    float         depth_max,
    float         depth_scale,
    int           is_disparity,
    float        *out_depth_metric,
    uint16_t     *out_depth_u16,
    float        *out_xyz
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)width * (size_t)height;
    if (idx >= hw) return;

    int u = (int)(idx % (size_t)width);
    int v = (int)(idx / (size_t)width);

    float raw = depth_is_f16 ? __half2float(depth_raw_f16[idx]) : depth_raw_f32[idx];
    if (!(raw == raw) || isinf(raw)) raw = 0.5f;

    float z;
    if (is_disparity) {
        float disp = fmaxf(raw * depth_scale, 1e-4f);
        z = 1.0f / disp;
    } else {
        /* Map network output into [depth_min, depth_max] */
        z = depth_min + fmaxf(raw, 0.0f) * depth_scale * (depth_max - depth_min);
    }

    /* Optional triplane-guided geometric refinement (samples XY plane channel 0) */
    if (triplane_f32 && tri_res > 0 && tri_ch > 0) {
        int tx = (int)(((float)u + 0.5f) * (float)tri_res / (float)width);
        int ty = (int)(((float)v + 0.5f) * (float)tri_res / (float)height);
        if (tx >= tri_res) tx = tri_res - 1;
        if (ty >= tri_res) ty = tri_res - 1;
        float tri_delta = triplane_f32[(size_t)ty * (size_t)tri_res + (size_t)tx];
        if (tri_delta == tri_delta) {
            z += 0.02f * tri_delta * (depth_max - depth_min);
        }
    }

    if (z < depth_min) z = depth_min;
    if (z > depth_max) z = depth_max;

    float span = fmaxf(depth_max - depth_min, 1e-6f);
    float norm = (z - depth_min) / span;
    if (norm < 0.0f) norm = 0.0f;
    if (norm > 1.0f) norm = 1.0f;
    uint16_t u16 = (uint16_t)(norm * 65535.0f + 0.5f);

    float X = ((float)u - cx) * z / fx;
    float Y = ((float)v - cy) * z / fy;

    out_depth_metric[idx] = z;
    out_depth_u16[idx] = u16;
    size_t v_off = idx * 3u;
    out_xyz[v_off + 0u] = X;
    out_xyz[v_off + 1u] = Y;
    out_xyz[v_off + 2u] = z;
}

/* ============================================================================
 * 2. Pure C 16-bit Grayscale Depth PNG Encoder (RFC 1950/1951 Stored DEFLATE)
 * ============================================================================ */

static void sp_png_write_be32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)((v >> 24) & 0xFFu);
    dst[1] = (uint8_t)((v >> 16) & 0xFFu);
    dst[2] = (uint8_t)((v >> 8) & 0xFFu);
    dst[3] = (uint8_t)(v & 0xFFu);
}

static uint32_t sp_png_crc32(const uint8_t *data, size_t len) {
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

static int sp_png_append_chunk(
    uint8_t       *out,
    size_t         cap,
    size_t        *pos,
    const char     type[4],
    const uint8_t *payload,
    size_t         plen
) {
    if (*pos + 12u + plen > cap) return -1;
    uint8_t *p = out + *pos;
    sp_png_write_be32(p, (uint32_t)plen);
    memcpy(p + 4, type, 4);
    if (plen > 0 && payload) memcpy(p + 8, payload, plen);
    uint32_t crc = sp_png_crc32(p + 4, 4u + plen);
    sp_png_write_be32(p + 8 + plen, crc);
    *pos += 12u + plen;
    return 0;
}

extern "C" int awzeal_spatial_encode_depth_png16(
    const uint16_t *depth_u16,
    int             width,
    int             height,
    uint8_t        *out_png,
    size_t          out_cap,
    size_t         *out_len
) {
    if (!depth_u16 || width <= 0 || height <= 0 || !out_png || !out_len) return -1;

    size_t row_bytes = (size_t)width * 2u;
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

    /* IHDR: width, height, bit_depth=16, color_type=0 (Grayscale), comp=0, filter=0, interlace=0 */
    uint8_t ihdr[13];
    sp_png_write_be32(ihdr + 0, (uint32_t)width);
    sp_png_write_be32(ihdr + 4, (uint32_t)height);
    ihdr[8]  = 16; /* 16-bit depth */
    ihdr[9]  = 0;  /* Grayscale */
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    if (sp_png_append_chunk(out_png, out_cap, &pos, "IHDR", ihdr, 13) != 0) return -3;

    /* IDAT: build zlib stored-DEFLATE stream directly in-place inside out_png */
    uint8_t *idat_hdr = out_png + pos;
    sp_png_write_be32(idat_hdr, (uint32_t)zlib_len);
    memcpy(idat_hdr + 4, "IDAT", 4);
    uint8_t *z = idat_hdr + 8;
    size_t zp = 0;

    /* Zlib header: CMF=0x78, FLG=0x01 */
    z[zp++] = 0x78;
    z[zp++] = 0x01;

    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    const uint32_t MOD_ADLER = 65521u;

    size_t raw_emitted = 0;
    int cur_y = 0;
    size_t cur_col = 0; /* 0 = filter byte, 1..row_bytes = big-endian u16 bytes */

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
                size_t px_x = byte_in_row >> 1;
                uint16_t val = depth_u16[(size_t)cur_y * (size_t)width + px_x];
                uint8_t b = ((byte_in_row & 1u) == 0u)
                          ? (uint8_t)((val >> 8) & 0xFFu) /* MSB first (big-endian) */
                          : (uint8_t)(val & 0xFFu);       /* LSB */
                z[zp++] = b;
                s1 += b;
                if (s1 >= MOD_ADLER) s1 -= MOD_ADLER;
                s2 += s1;
                if (s2 >= MOD_ADLER) s2 -= MOD_ADLER;
                cur_col++;
                left--;
                raw_emitted++;
                if (cur_col == row_bytes + 1u) {
                    cur_col = 0;
                    cur_y++;
                }
            }
        }
    }

    uint32_t adler = (s2 << 16) | s1;
    sp_png_write_be32(z + zp, adler);
    zp += 4;

    uint32_t idat_crc = sp_png_crc32(idat_hdr + 4, 4u + zp);
    sp_png_write_be32(idat_hdr + 8 + zp, idat_crc);
    pos += 12u + zp;

    if (sp_png_append_chunk(out_png, out_cap, &pos, "IEND", nullptr, 0) != 0) return -4;

    *out_len = pos;
    return 0;
}

/* ============================================================================
 * 3. Pure C Binary / ASCII PLY Point-Cloud & Grid-Mesh Emitter
 * ============================================================================ */

extern "C" int awzeal_spatial_emit_ply(
    const float   *xyz,
    const uint8_t *rgb,
    int            width,
    int            height,
    int            stride,
    int            binary,
    int            emit_mesh,
    float          max_edge_jump,
    uint8_t       *out_ply,
    size_t         out_cap,
    size_t        *out_len,
    uint32_t      *out_num_verts,
    uint32_t      *out_num_faces
) {
    if (!xyz || width <= 0 || height <= 0 || !out_ply || !out_len) return -1;
    if (stride < 1) stride = 1;
    if (max_edge_jump <= 0.0f) max_edge_jump = 0.5f;

    int gw = (width + stride - 1) / stride;
    int gh = (height + stride - 1) / stride;
    uint32_t n_verts = (uint32_t)((size_t)gw * (size_t)gh);

    /* Build grid triangle list when emit_mesh != 0 (with depth-discontinuity culling) */
    std::vector<int32_t> faces;
    if (emit_mesh && gw >= 2 && gh >= 2) {
        faces.reserve((size_t)(gw - 1) * (size_t)(gh - 1) * 6u);
        auto z_at = [&](int gx, int gy) -> float {
            int x = gx * stride;
            int y = gy * stride;
            return xyz[((size_t)y * (size_t)width + (size_t)x) * 3u + 2u];
        };
        auto edge_ok = [&](float z0, float z1, float z2) -> int {
            if (!(z0 == z0) || !(z1 == z1) || !(z2 == z2)) return 0;
            if (fabsf(z0 - z1) > max_edge_jump) return 0;
            if (fabsf(z1 - z2) > max_edge_jump) return 0;
            if (fabsf(z2 - z0) > max_edge_jump) return 0;
            return 1;
        };
        for (int gy = 0; gy < gh - 1; gy++) {
            for (int gx = 0; gx < gw - 1; gx++) {
                int32_t i00 = gy * gw + gx;
                int32_t i10 = gy * gw + (gx + 1);
                int32_t i01 = (gy + 1) * gw + gx;
                int32_t i11 = (gy + 1) * gw + (gx + 1);
                float z00 = z_at(gx, gy);
                float z10 = z_at(gx + 1, gy);
                float z01 = z_at(gx, gy + 1);
                float z11 = z_at(gx + 1, gy + 1);

                if (edge_ok(z00, z10, z01)) {
                    faces.push_back(i00);
                    faces.push_back(i10);
                    faces.push_back(i01);
                }
                if (edge_ok(z10, z11, z01)) {
                    faces.push_back(i10);
                    faces.push_back(i11);
                    faces.push_back(i01);
                }
            }
        }
    }
    uint32_t n_faces = (uint32_t)(faces.size() / 3u);

    char hdr_buf[512];
    int hdr_len = 0;
    if (n_faces > 0) {
        hdr_len = snprintf(
            hdr_buf, sizeof(hdr_buf),
            "ply\n"
            "format %s 1.0\n"
            "comment Generated by Awzeal Spatial Plane-1 CUDA+TRT\n"
            "element vertex %u\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "element face %u\n"
            "property list uchar int vertex_indices\n"
            "end_header\n",
            binary ? "binary_little_endian" : "ascii",
            n_verts,
            n_faces
        );
    } else {
        hdr_len = snprintf(
            hdr_buf, sizeof(hdr_buf),
            "ply\n"
            "format %s 1.0\n"
            "comment Generated by Awzeal Spatial Plane-1 CUDA+TRT\n"
            "element vertex %u\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar red\n"
            "property uchar green\n"
            "property uchar blue\n"
            "end_header\n",
            binary ? "binary_little_endian" : "ascii",
            n_verts
        );
    }
    if (hdr_len <= 0 || (size_t)hdr_len >= sizeof(hdr_buf)) return -2;

    size_t pos = 0;
    if (pos + (size_t)hdr_len > out_cap) return -3;
    memcpy(out_ply + pos, hdr_buf, (size_t)hdr_len);
    pos += (size_t)hdr_len;

    if (binary) {
        size_t need = pos + (size_t)n_verts * 15u + (size_t)n_faces * 13u;
        if (need > out_cap) return -3;

        for (int gy = 0; gy < gh; gy++) {
            int y = gy * stride;
            for (int gx = 0; gx < gw; gx++) {
                int x = gx * stride;
                size_t p_off = ((size_t)y * (size_t)width + (size_t)x) * 3u;
                memcpy(out_ply + pos, xyz + p_off, 12u);
                pos += 12u;
                if (rgb) {
                    out_ply[pos + 0u] = rgb[p_off + 0u];
                    out_ply[pos + 1u] = rgb[p_off + 1u];
                    out_ply[pos + 2u] = rgb[p_off + 2u];
                } else {
                    out_ply[pos + 0u] = 200;
                    out_ply[pos + 1u] = 200;
                    out_ply[pos + 2u] = 200;
                }
                pos += 3u;
            }
        }
        for (uint32_t f = 0; f < n_faces; f++) {
            out_ply[pos++] = 3u;
            int32_t tri[3] = {faces[f * 3u + 0u], faces[f * 3u + 1u], faces[f * 3u + 2u]};
            memcpy(out_ply + pos, tri, 12u);
            pos += 12u;
        }
    } else {
        char line[128];
        for (int gy = 0; gy < gh; gy++) {
            int y = gy * stride;
            for (int gx = 0; gx < gw; gx++) {
                int x = gx * stride;
                size_t p_off = ((size_t)y * (size_t)width + (size_t)x) * 3u;
                uint8_t r = rgb ? rgb[p_off + 0u] : 200u;
                uint8_t g = rgb ? rgb[p_off + 1u] : 200u;
                uint8_t b = rgb ? rgb[p_off + 2u] : 200u;
                int n = snprintf(
                    line, sizeof(line), "%.5f %.5f %.5f %u %u %u\n",
                    xyz[p_off + 0u], xyz[p_off + 1u], xyz[p_off + 2u],
                    (unsigned)r, (unsigned)g, (unsigned)b
                );
                if (n <= 0 || pos + (size_t)n > out_cap) return -3;
                memcpy(out_ply + pos, line, (size_t)n);
                pos += (size_t)n;
            }
        }
        for (uint32_t f = 0; f < n_faces; f++) {
            int n = snprintf(
                line, sizeof(line), "3 %d %d %d\n",
                faces[f * 3u + 0u], faces[f * 3u + 1u], faces[f * 3u + 2u]
            );
            if (n <= 0 || pos + (size_t)n > out_cap) return -3;
            memcpy(out_ply + pos, line, (size_t)n);
            pos += (size_t)n;
        }
    }

    *out_len = pos;
    if (out_num_verts) *out_num_verts = n_verts;
    if (out_num_faces) *out_num_faces = n_faces;
    return 0;
}

/* ============================================================================
 * 4. TRT Helpers, Lifecycle & On-Demand 0-MiB VRAM Management
 * ============================================================================ */

static int sp_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *sp_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (preferred && sp_engine_has_tensor(eng, preferred)) return preferred;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && eng->getTensorIOMode(tn) == mode) return tn;
    }
    return nullptr;
}

static int sp_maybe_set_shape(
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

static void sp_free_gpu(SpatialCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_src_rgb8)      { cudaFree(ctx->d_src_rgb8);      ctx->d_src_rgb8 = nullptr; ctx->d_src_rgb8_cap = 0; }
    if (ctx->d_rgb_nchw_f32)  { cudaFree(ctx->d_rgb_nchw_f32);  ctx->d_rgb_nchw_f32 = nullptr; }
    if (ctx->d_rgb_nchw_f16)  { cudaFree(ctx->d_rgb_nchw_f16);  ctx->d_rgb_nchw_f16 = nullptr; }
    if (ctx->d_depth_raw_f32) { cudaFree(ctx->d_depth_raw_f32); ctx->d_depth_raw_f32 = nullptr; }
    if (ctx->d_depth_raw_f16) { cudaFree(ctx->d_depth_raw_f16); ctx->d_depth_raw_f16 = nullptr; }
    if (ctx->d_rgbd_f32)      { cudaFree(ctx->d_rgbd_f32);      ctx->d_rgbd_f32 = nullptr; }
    if (ctx->d_rgbd_f16)      { cudaFree(ctx->d_rgbd_f16);      ctx->d_rgbd_f16 = nullptr; }
    if (ctx->d_tri_f32)       { cudaFree(ctx->d_tri_f32);       ctx->d_tri_f32 = nullptr; }
    if (ctx->d_tri_f16)       { cudaFree(ctx->d_tri_f16);       ctx->d_tri_f16 = nullptr; }
    if (ctx->d_depth_metric)  { cudaFree(ctx->d_depth_metric);  ctx->d_depth_metric = nullptr; }
    if (ctx->d_depth_u16)     { cudaFree(ctx->d_depth_u16);     ctx->d_depth_u16 = nullptr; }
    if (ctx->d_xyz)           { cudaFree(ctx->d_xyz);           ctx->d_xyz = nullptr; }
    if (ctx->d_depth_rgb8)    { cudaFree(ctx->d_depth_rgb8);    ctx->d_depth_rgb8 = nullptr; }

    delete ctx->tri_ctx;      ctx->tri_ctx = nullptr;
    delete ctx->tri_engine;   ctx->tri_engine = nullptr;
    delete ctx->depth_ctx;    ctx->depth_ctx = nullptr;
    delete ctx->depth_engine; ctx->depth_engine = nullptr;
    delete ctx->runtime;      ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int sp_load_gpu(SpatialCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_spatial_trt_logger);
    if (!ctx->runtime) {
        sp_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: depth_net (required) */
    ctx->depth_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.depth_offset, (size_t)ctx->hdr.depth_size
    );
    if (!ctx->depth_engine) { sp_free_gpu(ctx); return -5; }
    ctx->depth_ctx = ctx->depth_engine->createExecutionContext();
    if (!ctx->depth_ctx) { sp_free_gpu(ctx); return -6; }

    ctx->depth_in_name  = sp_find_io_tensor(ctx->depth_engine, nvinfer1::TensorIOMode::kINPUT, "image");
    ctx->depth_out_name = sp_find_io_tensor(ctx->depth_engine, nvinfer1::TensorIOMode::kOUTPUT, "depth");
    if (!ctx->depth_in_name || !ctx->depth_out_name) { sp_free_gpu(ctx); return -7; }

    ctx->depth_in_fp16  = (ctx->depth_engine->getTensorDataType(ctx->depth_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
    ctx->depth_out_fp16 = (ctx->depth_engine->getTensorDataType(ctx->depth_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 1: triplane_net (optional) */
    ctx->has_triplane = 0;
    ctx->tri_expects_rgbd = 0;
    if (ctx->hdr.triplane_size > 0) {
        ctx->tri_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.triplane_offset, (size_t)ctx->hdr.triplane_size
        );
        if (!ctx->tri_engine) { sp_free_gpu(ctx); return -8; }
        ctx->tri_ctx = ctx->tri_engine->createExecutionContext();
        if (!ctx->tri_ctx) { sp_free_gpu(ctx); return -9; }

        ctx->tri_in_name  = sp_find_io_tensor(ctx->tri_engine, nvinfer1::TensorIOMode::kINPUT, "rgbd");
        if (!ctx->tri_in_name) {
            ctx->tri_in_name = sp_find_io_tensor(ctx->tri_engine, nvinfer1::TensorIOMode::kINPUT, "image");
        }
        ctx->tri_out_name = sp_find_io_tensor(ctx->tri_engine, nvinfer1::TensorIOMode::kOUTPUT, "triplanes");
        if (!ctx->tri_in_name || !ctx->tri_out_name) { sp_free_gpu(ctx); return -10; }

        nvinfer1::Dims tin_dims = ctx->tri_engine->getTensorShape(ctx->tri_in_name);
        if (tin_dims.nbDims == 4 && tin_dims.d[1] == 4) {
            ctx->tri_expects_rgbd = 1;
        }
        ctx->tri_in_fp16  = (ctx->tri_engine->getTensorDataType(ctx->tri_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->tri_out_fp16 = (ctx->tri_engine->getTensorDataType(ctx->tri_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_triplane = 1;
    }

    /* Allocate VRAM scratch buffers */
    size_t rgb_nchw_elems = 3u * ctx->in_pixels;
    size_t src_cap        = 3u * ctx->in_pixels;
    size_t depth_f32_b    = ctx->depth_pixels * sizeof(float);
    size_t depth_f16_b    = ctx->depth_pixels * sizeof(__half);
    size_t depth_u16_b    = ctx->depth_pixels * sizeof(uint16_t);
    size_t xyz_b          = 3u * ctx->depth_pixels * sizeof(float);
    size_t drgb_b         = 3u * ctx->depth_pixels * sizeof(uint8_t);
    size_t scratch_b      = 0;

    if (cudaMalloc(&ctx->d_src_rgb8, src_cap) != cudaSuccess ||
        cudaMalloc(&ctx->d_depth_metric, depth_f32_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_depth_u16, depth_u16_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_xyz, xyz_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_depth_rgb8, drgb_b) != cudaSuccess) {
        sp_free_gpu(ctx);
        return -11;
    }
    ctx->d_src_rgb8_cap = src_cap;
    scratch_b += src_cap + depth_f32_b + depth_u16_b + xyz_b + drgb_b;

    if (ctx->depth_in_fp16 || (ctx->has_triplane && !ctx->tri_expects_rgbd && ctx->tri_in_fp16)) {
        if (cudaMalloc(&ctx->d_rgb_nchw_f16, rgb_nchw_elems * sizeof(__half)) != cudaSuccess) {
            sp_free_gpu(ctx); return -12;
        }
        scratch_b += rgb_nchw_elems * sizeof(__half);
    }
    if (!ctx->depth_in_fp16 || (ctx->has_triplane && !ctx->tri_expects_rgbd && !ctx->tri_in_fp16)) {
        if (cudaMalloc(&ctx->d_rgb_nchw_f32, rgb_nchw_elems * sizeof(float)) != cudaSuccess) {
            sp_free_gpu(ctx); return -12;
        }
        scratch_b += rgb_nchw_elems * sizeof(float);
    }
    if (ctx->depth_out_fp16) {
        if (cudaMalloc(&ctx->d_depth_raw_f16, depth_f16_b) != cudaSuccess) {
            sp_free_gpu(ctx); return -13;
        }
        scratch_b += depth_f16_b;
    } else {
        if (cudaMalloc(&ctx->d_depth_raw_f32, depth_f32_b) != cudaSuccess) {
            sp_free_gpu(ctx); return -13;
        }
        scratch_b += depth_f32_b;
    }

    if (ctx->has_triplane && ctx->tri_elems > 0) {
        if (ctx->tri_expects_rgbd) {
            size_t rgbd_elems = 4u * ctx->depth_pixels;
            if (ctx->tri_in_fp16) {
                if (cudaMalloc(&ctx->d_rgbd_f16, rgbd_elems * sizeof(__half)) != cudaSuccess) {
                    sp_free_gpu(ctx); return -14;
                }
                scratch_b += rgbd_elems * sizeof(__half);
            } else {
                if (cudaMalloc(&ctx->d_rgbd_f32, rgbd_elems * sizeof(float)) != cudaSuccess) {
                    sp_free_gpu(ctx); return -14;
                }
                scratch_b += rgbd_elems * sizeof(float);
            }
        }
        if (cudaMalloc(&ctx->d_tri_f32, ctx->tri_elems * sizeof(float)) != cudaSuccess) {
            sp_free_gpu(ctx); return -15;
        }
        scratch_b += ctx->tri_elems * sizeof(float);
        if (ctx->tri_out_fp16) {
            if (cudaMalloc(&ctx->d_tri_f16, ctx->tri_elems * sizeof(__half)) != cudaSuccess) {
                sp_free_gpu(ctx); return -15;
            }
            scratch_b += ctx->tri_elems * sizeof(__half);
        }
    }

    ctx->scratch_vram_bytes = scratch_b;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->depth_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.depth_size
               + (ctx->tri_engine ? ((size_t)ctx->tri_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.triplane_size) : 0u);
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 5. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_spatial_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwspHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwspHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwspHeaderV1));
    if (hdr.magic != AWSP_MAGIC || hdr.version != AWSP_VERSION) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.depth_size == 0 ||
        hdr.depth_offset + hdr.depth_size > sz ||
        (hdr.triplane_size > 0 && hdr.triplane_offset + hdr.triplane_size > sz)) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.input_h == 0 || hdr.input_w == 0 || hdr.depth_h == 0 || hdr.depth_w == 0) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }

    SpatialCtx *ctx = (SpatialCtx *)calloc(1, sizeof(SpatialCtx));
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
    ctx->in_pixels = (size_t)hdr.input_h * (size_t)hdr.input_w;
    ctx->depth_pixels = (size_t)hdr.depth_h * (size_t)hdr.depth_w;
    ctx->tri_elems = (hdr.triplane_size > 0 && hdr.triplane_res > 0 && hdr.triplane_channels > 0)
                   ? (3u * (size_t)hdr.triplane_channels * (size_t)hdr.triplane_res * (size_t)hdr.triplane_res)
                   : 0u;

    if (sp_load_gpu(ctx) != 0) {
        munmap(base, sz);
        close(fd);
        free(ctx);
        return nullptr;
    }
    return (void *)ctx;
}

extern "C" int awzeal_spatial_reload(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    return sp_load_gpu((SpatialCtx *)ctx_ptr);
}

extern "C" int awzeal_spatial_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((SpatialCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_spatial_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    SpatialCtx *ctx = (SpatialCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_spatial_get_dims(
    void *ctx_ptr,
    int  *out_in_w,
    int  *out_in_h,
    int  *out_depth_w,
    int  *out_depth_h,
    int  *out_tri_res,
    int  *out_tri_ch,
    int  *out_has_triplane
) {
    if (!ctx_ptr) return -1;
    SpatialCtx *ctx = (SpatialCtx *)ctx_ptr;
    if (out_in_w)         *out_in_w         = (int)ctx->hdr.input_w;
    if (out_in_h)         *out_in_h         = (int)ctx->hdr.input_h;
    if (out_depth_w)      *out_depth_w      = (int)ctx->hdr.depth_w;
    if (out_depth_h)      *out_depth_h      = (int)ctx->hdr.depth_h;
    if (out_tri_res)      *out_tri_res      = (int)ctx->hdr.triplane_res;
    if (out_tri_ch)       *out_tri_ch       = (int)ctx->hdr.triplane_channels;
    if (out_has_triplane) *out_has_triplane = ctx->has_triplane;
    return 0;
}

extern "C" int awzeal_spatial_infer(
    void          *ctx_ptr,
    const uint8_t *rgb8,
    int            src_w,
    int            src_h,
    float          fov_deg,
    float          depth_min,
    float          depth_max,
    int            run_triplane,
    volatile int  *preempt_flag,
    float         *out_depth_f32,
    uint16_t      *out_depth_u16,
    float         *out_xyz_f32,
    uint8_t       *out_depth_rgb8,
    float         *out_triplane_f32
) {
    if (!ctx_ptr || !rgb8 || src_w <= 0 || src_h <= 0) return -1;
    SpatialCtx *ctx = (SpatialCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_SPATIAL_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;

    /* 1. Ensure device RGB upload buffer capacity and upload HWC uint8 RGB */
    size_t src_bytes = (size_t)src_w * (size_t)src_h * 3u;
    if (src_bytes > ctx->d_src_rgb8_cap) {
        if (ctx->d_src_rgb8) cudaFree(ctx->d_src_rgb8);
        ctx->d_src_rgb8 = nullptr;
        ctx->d_src_rgb8_cap = 0;
        if (cudaMalloc(&ctx->d_src_rgb8, src_bytes) != cudaSuccess) return -4;
        ctx->d_src_rgb8_cap = src_bytes;
    }
    if (cudaMemcpyAsync(ctx->d_src_rgb8, rgb8, src_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    /* 2. Preprocess RGB8 -> NCHW [1, 3, in_h, in_w] + depth-aligned RGB8 [depth_h, depth_w, 3] */
    k_spatial_rgb8_to_nchw<<<(int)((ctx->in_pixels + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_src_rgb8, src_w, src_h,
        ctx->d_rgb_nchw_f32, ctx->d_rgb_nchw_f16,
        (int)ctx->hdr.input_w, (int)ctx->hdr.input_h
    );
    k_spatial_resize_rgb8_for_depth<<<(int)((ctx->depth_pixels + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_src_rgb8, src_w, src_h,
        ctx->d_depth_rgb8,
        (int)ctx->hdr.depth_w, (int)ctx->hdr.depth_h
    );

    /* 3. Execute depth_net TRT engine */
    nvinfer1::Dims d_in_dims{4, {1, 3, (int64_t)ctx->hdr.input_h, (int64_t)ctx->hdr.input_w}};
    if (!sp_maybe_set_shape(ctx->depth_engine, ctx->depth_ctx, ctx->depth_in_name, d_in_dims)) return -6;
    ctx->depth_ctx->setTensorAddress(
        ctx->depth_in_name,
        ctx->depth_in_fp16 ? (void *)ctx->d_rgb_nchw_f16 : (void *)ctx->d_rgb_nchw_f32
    );
    ctx->depth_ctx->setTensorAddress(
        ctx->depth_out_name,
        ctx->depth_out_fp16 ? (void *)ctx->d_depth_raw_f16 : (void *)ctx->d_depth_raw_f32
    );
    if (!ctx->depth_ctx->enqueueV3(ctx->stream)) return -7;

    /* P0 preemption boundary #1: after depth_net */
    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -8;
    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_SPATIAL_ERR_PREEMPTED;
    }

    /* 4. Optional triplane_net TRT engine */
    const float *tri_ptr_for_refine = nullptr;
    if (run_triplane && ctx->has_triplane && ctx->tri_engine && ctx->tri_ctx && ctx->tri_elems > 0) {
        if (ctx->tri_expects_rgbd) {
            k_spatial_pack_rgbd<<<(int)((ctx->depth_pixels + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_depth_rgb8,
                ctx->d_depth_raw_f32, ctx->d_depth_raw_f16, ctx->depth_out_fp16,
                ctx->d_rgbd_f32, ctx->d_rgbd_f16,
                (int)ctx->hdr.depth_w, (int)ctx->hdr.depth_h
            );
            nvinfer1::Dims t_in_dims{4, {1, 4, (int64_t)ctx->hdr.depth_h, (int64_t)ctx->hdr.depth_w}};
            if (!sp_maybe_set_shape(ctx->tri_engine, ctx->tri_ctx, ctx->tri_in_name, t_in_dims)) return -9;
            ctx->tri_ctx->setTensorAddress(
                ctx->tri_in_name,
                ctx->tri_in_fp16 ? (void *)ctx->d_rgbd_f16 : (void *)ctx->d_rgbd_f32
            );
        } else {
            if (!sp_maybe_set_shape(ctx->tri_engine, ctx->tri_ctx, ctx->tri_in_name, d_in_dims)) return -9;
            ctx->tri_ctx->setTensorAddress(
                ctx->tri_in_name,
                ctx->tri_in_fp16 ? (void *)ctx->d_rgb_nchw_f16 : (void *)ctx->d_rgb_nchw_f32
            );
        }

        ctx->tri_ctx->setTensorAddress(
            ctx->tri_out_name,
            ctx->tri_out_fp16 ? (void *)ctx->d_tri_f16 : (void *)ctx->d_tri_f32
        );
        if (!ctx->tri_ctx->enqueueV3(ctx->stream)) return -10;

        if (ctx->tri_out_fp16) {
            k_spatial_f16_to_f32<<<(int)((ctx->tri_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_tri_f16, ctx->d_tri_f32, ctx->tri_elems
            );
        }

        /* P0 preemption boundary #2: after triplane_net */
        cudaStreamSynchronize(ctx->stream);
        if (cudaGetLastError() != cudaSuccess) return -11;
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_SPATIAL_ERR_PREEMPTED;
        }
        tri_ptr_for_refine = ctx->d_tri_f32;
    }

    /* 5. CUDA Depth-to-XYZ Pinhole Unprojection + 16-bit Quantization */
    float eff_fov = (fov_deg > 5.0f && fov_deg < 175.0f)
                  ? fov_deg
                  : ((ctx->hdr.default_fov_deg > 5.0f) ? ctx->hdr.default_fov_deg : 60.0f);
    float eff_dmin = (depth_min > 0.0f) ? depth_min : ((ctx->hdr.depth_min > 0.0f) ? ctx->hdr.depth_min : 0.1f);
    float eff_dmax = (depth_max > eff_dmin) ? depth_max : ((ctx->hdr.depth_max > eff_dmin) ? ctx->hdr.depth_max : 10.0f);
    float eff_scale = (ctx->hdr.depth_scale > 0.0f) ? ctx->hdr.depth_scale : 1.0f;
    int is_disp = (ctx->hdr.flags & AWSP_FLAG_DISPARITY) ? 1 : 0;

    float dw = (float)ctx->hdr.depth_w;
    float dh = (float)ctx->hdr.depth_h;
    float fx = 0.5f * dw / tanf(0.5f * eff_fov * (float)(M_PI / 180.0));
    float fy = fx;
    float cx = 0.5f * (dw - 1.0f);
    float cy = 0.5f * (dh - 1.0f);

    k_spatial_depth_unproject<<<(int)((ctx->depth_pixels + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_depth_raw_f32,
        ctx->d_depth_raw_f16,
        ctx->depth_out_fp16,
        tri_ptr_for_refine,
        (int)ctx->hdr.triplane_res,
        (int)ctx->hdr.triplane_channels,
        (int)ctx->hdr.depth_w,
        (int)ctx->hdr.depth_h,
        fx, fy, cx, cy,
        eff_dmin, eff_dmax, eff_scale, is_disp,
        ctx->d_depth_metric,
        ctx->d_depth_u16,
        ctx->d_xyz
    );

    /* 6. Copy requested outputs D2H */
    if (out_depth_f32) {
        if (cudaMemcpyAsync(out_depth_f32, ctx->d_depth_metric,
                            ctx->depth_pixels * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -12;
        }
    }
    if (out_depth_u16) {
        if (cudaMemcpyAsync(out_depth_u16, ctx->d_depth_u16,
                            ctx->depth_pixels * sizeof(uint16_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }
    if (out_xyz_f32) {
        if (cudaMemcpyAsync(out_xyz_f32, ctx->d_xyz,
                            3u * ctx->depth_pixels * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -14;
        }
    }
    if (out_depth_rgb8) {
        if (cudaMemcpyAsync(out_depth_rgb8, ctx->d_depth_rgb8,
                            3u * ctx->depth_pixels * sizeof(uint8_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -15;
        }
    }
    if (out_triplane_f32 && tri_ptr_for_refine && ctx->tri_elems > 0) {
        if (cudaMemcpyAsync(out_triplane_f32, ctx->d_tri_f32,
                            ctx->tri_elems * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -16;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -17;
    }
    return 0;
}

extern "C" void awzeal_spatial_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    sp_free_gpu((SpatialCtx *)ctx_ptr);
}

extern "C" void awzeal_spatial_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    SpatialCtx *ctx = (SpatialCtx *)ctx_ptr;
    sp_free_gpu(ctx);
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
 * 6. Native TensorRT 10.13 Self-Test AWSP Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t sp_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void sp_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((sp_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(sp_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t sp_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_spatial_build_selftest_plan(
    const char *out_path,
    int         input_h,
    int         input_w,
    int         depth_h,
    int         depth_w,
    int         triplane_res,
    int         triplane_channels,
    int         fp16
) {
    if (!out_path || input_h <= 0 || input_w <= 0 || depth_h <= 0 || depth_w <= 0) {
        return -1;
    }

    uint64_t rng_state = 2026120301ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_spatial_trt_logger);
    if (!builder) return -2;

    auto build_engine = [&](auto &&fn, std::vector<uint8_t> &out_bytes) -> int {
        nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
        if (!net) return -1;
        nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
        if (!cfg) { delete net; return -2; }
        cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 128ULL << 20);
        if (fp16 && builder->platformHasFastFp16()) {
            cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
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

    std::vector<uint8_t> depth_blob, tri_blob;

    /* 1. depth_net: RGB [1, 3, input_h, input_w] -> Depth [1, 1, depth_h, depth_w] in (0, 1) */
    const int mid_ch = 16;
    std::vector<float> d_w1((size_t)mid_ch * 3u * 9u);
    std::vector<float> d_b1((size_t)mid_ch, 0.05f);
    std::vector<float> d_w2((size_t)1u * (size_t)mid_ch * 9u);
    std::vector<float> d_b2(1u, 0.0f);
    sp_fill_normal(d_w1, 0.35f, &rng_state);
    sp_fill_normal(d_w2, 0.25f, &rng_state);

    int rc = build_engine([&](nvinfer1::IBuilder *, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *) {
        auto *img = net->addInput("image", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, 3, input_h, input_w}});
        auto *c1 = net->addConvolutionNd(
            *img, mid_ch, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, d_w1.data(), (int64_t)d_w1.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, d_b1.data(), (int64_t)d_b1.size()}
        );
        c1->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        auto *r1 = net->addActivation(*c1->getOutput(0), nvinfer1::ActivationType::kRELU);
        auto *c2 = net->addConvolutionNd(
            *r1->getOutput(0), 1, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, d_w2.data(), (int64_t)d_w2.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, d_b2.data(), (int64_t)d_b2.size()}
        );
        c2->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        nvinfer1::ITensor *pre_act = c2->getOutput(0);
        if (depth_h != input_h || depth_w != input_w) {
            auto *rsz = net->addResize(*pre_act);
            rsz->setResizeMode(nvinfer1::InterpolationMode::kLINEAR);
            rsz->setOutputDimensions(nvinfer1::Dims{4, {1, 1, depth_h, depth_w}});
            pre_act = rsz->getOutput(0);
        }
        auto *sig = net->addActivation(*pre_act, nvinfer1::ActivationType::kSIGMOID);
        sig->getOutput(0)->setName("depth");
        net->markOutput(*sig->getOutput(0));
    }, depth_blob);
    if (rc != 0) { delete builder; return -3; }

    /* 2. triplane_net (optional when triplane_res > 0 && triplane_channels > 0):
     *    RGBD [1, 4, depth_h, depth_w] -> Triplanes [1, 3*C, R, R] in (-1, 1) */
    if (triplane_res > 0 && triplane_channels > 0) {
        int out_ch = 3 * triplane_channels;
        std::vector<float> t_w1((size_t)out_ch * 4u * 9u);
        std::vector<float> t_b1((size_t)out_ch, 0.0f);
        sp_fill_normal(t_w1, 0.12f, &rng_state);

        rc = build_engine([&](nvinfer1::IBuilder *, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *) {
            auto *rgbd = net->addInput("rgbd", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, 4, depth_h, depth_w}});
            auto *conv = net->addConvolutionNd(
                *rgbd, out_ch, nvinfer1::Dims{2, {3, 3}},
                nvinfer1::Weights{nvinfer1::DataType::kFLOAT, t_w1.data(), (int64_t)t_w1.size()},
                nvinfer1::Weights{nvinfer1::DataType::kFLOAT, t_b1.data(), (int64_t)t_b1.size()}
            );
            conv->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
            auto *rsz = net->addResize(*conv->getOutput(0));
            rsz->setResizeMode(nvinfer1::InterpolationMode::kLINEAR);
            rsz->setOutputDimensions(nvinfer1::Dims{4, {1, out_ch, triplane_res, triplane_res}});
            auto *act = net->addActivation(*rsz->getOutput(0), nvinfer1::ActivationType::kTANH);
            act->getOutput(0)->setName("triplanes");
            net->markOutput(*act->getOutput(0));
        }, tri_blob);
        if (rc != 0) { delete builder; return -4; }
    }
    delete builder;

    /* Pack AWSP v1 bundle */
    size_t cur = sizeof(AwspHeaderV1);
    size_t depth_off = sp_align128(cur);
    cur = depth_off + depth_blob.size();
    size_t tri_off = tri_blob.empty() ? 0u : sp_align128(cur);
    size_t total_sz = tri_blob.empty() ? cur : (tri_off + tri_blob.size());

    AwspHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic             = AWSP_MAGIC;
    hdr.version           = AWSP_VERSION;
    hdr.depth_offset      = depth_off;
    hdr.depth_size        = depth_blob.size();
    hdr.triplane_offset   = tri_off;
    hdr.triplane_size     = tri_blob.size();
    hdr.input_h           = (uint32_t)input_h;
    hdr.input_w           = (uint32_t)input_w;
    hdr.depth_h           = (uint32_t)depth_h;
    hdr.depth_w           = (uint32_t)depth_w;
    hdr.triplane_res      = (uint32_t)(tri_blob.empty() ? 0 : triplane_res);
    hdr.triplane_channels = (uint32_t)(tri_blob.empty() ? 0 : triplane_channels);
    hdr.default_fov_deg   = 60.0f;
    hdr.depth_min         = 0.2f;
    hdr.depth_max         = 8.0f;
    hdr.depth_scale       = 1.0f;
    hdr.flags             = tri_blob.empty() ? 0u : AWSP_FLAG_TRIPLANE;

    std::string tmp_path = std::string(out_path) + ".tmp";
    FILE *fp = fopen(tmp_path.c_str(), "wb");
    if (!fp) return -5;
    std::vector<uint8_t> zeros(128, 0);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); unlink(tmp_path.c_str()); return -6; }
    size_t pos = sizeof(hdr);

    auto write_seg = [&](size_t off, const std::vector<uint8_t> &blob) -> int {
        if (blob.empty()) return 0;
        if (off > pos) {
            size_t pad = off - pos;
            if (fwrite(zeros.data(), 1, pad, fp) != pad) return -1;
            pos = off;
        }
        if (fwrite(blob.data(), 1, blob.size(), fp) != blob.size()) return -1;
        pos += blob.size();
        return 0;
    };

    if (write_seg(depth_off, depth_blob) != 0 ||
        write_seg(tri_off, tri_blob) != 0 ||
        pos != total_sz) {
        fclose(fp);
        unlink(tmp_path.c_str());
        return -7;
    }
    fclose(fp);
    if (rename(tmp_path.c_str(), out_path) != 0) {
        unlink(tmp_path.c_str());
        return -8;
    }
    return 0;
}
