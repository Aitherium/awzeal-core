/* awzeal_seg.cu -- Plane 1 Native TensorRT 10.13 + CUDA Promptable Segmentation
 * & Live Alpha Matting Kernel (SAM-2 / BiRefNet-class, RTX 5090 SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap
 *     + CUDA prompt rasterizer + CUDA RGBA foreground composite/matting kernel
 *     + pure-C RGBA PNG encoder (RFC 1950/1951 stored DEFLATE).
 *   - Zero PyTorch, zero onnxruntime, zero PIL, zero OpenCV, zero external compression libs.
 *
 * Single bundled `.plan` file ("AWSG" v1):
 *   128-byte header (magic="AWSG", version=1, 2 engine offset/size pairs,
 *                    input/feat/mask geometry, prompt channels, threshold & feather)
 *   + Engine 0: img_enc  (required: RGB [1, 3, in_h, in_w] -> image_embed [1, C, fh, fw],
 *                         or single-stage BiRefNet mask [1, 1, mask_h, mask_w] when mask_dec_size==0)
 *   + Engine 1: mask_dec (optional: image_embed [1, C, fh, fw] + prompt_map [1, P, fh, fw]
 *                         -> mask_logits [1, M, mask_h, mask_w])
 *
 * Pipeline in VRAM (ZERO host round-trips between img_enc, prompt raster, mask_dec, matting):
 *   1. Upload HWC uint8 RGB -> d_src_rgb8
 *   2. CUDA k_seg_rgb8_to_nchw -> d_rgb_nchw [1, 3, in_h, in_w] (+ d_mask_rgb8 [mask_h, mask_w, 3])
 *   3. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   4. TRT img_enc(d_rgb_nchw) -> d_embed [1, C, fh, fw] (or d_mask_raw if single-stage)
 *   5. Sync & check atomic P0 preempt_flag
 *   6. CUDA k_seg_rasterize_prompts -> d_prompt_map [1, P, fh, fw] (pos/neg clicks + boxes)
 *   7. (If has_mask_dec) TRT mask_dec(d_embed, d_prompt_map) -> d_mask_raw [1, M, mask_h, mask_w]
 *   8. Sync & check atomic P0 preempt_flag
 *   9. CUDA k_seg_alpha_matte_composite -> d_alpha_f32, d_alpha_u8, d_rgba8
 *      (sigmoid/clamp + edge-aware feathering + fringe despill + RGBA cutout or solid-bg composite)
 *  10. D2H copy requested outputs + pure-C RGBA PNG encoder
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_seg.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_seg.so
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

#define AWSG_MAGIC            0x47535741u /* "AWSG" little-endian */
#define AWSG_VERSION          1u
#define AWSG_FLAG_MASK_DEC    (1u << 0)
#define AWSG_FLAG_LOGITS      (1u << 1)
#define AWSG_FLAG_MATTING     (1u << 2)
#define AWZEAL_SEG_ERR_PREEMPTED (-100)

#define SEG_MAX_POINTS        64
#define SEG_MAX_BOXES         16

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWSG v1 Bundle Header (128 bytes)
 * ============================================================================ */

class AwzealSegTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_seg TRT ERR] %s\n", msg);
        }
    }
};

static AwzealSegTrtLogger g_seg_trt_logger;

struct AwsgHeaderV1 {
    uint32_t magic;            /* 0x47535741 ("AWSG") */
    uint32_t version;          /* 1 */
    uint64_t img_enc_offset;   /* 128-byte aligned offset to img_enc TRT engine */
    uint64_t img_enc_size;     /* size in bytes */
    uint64_t mask_dec_offset;  /* 128-byte aligned offset to mask_dec TRT engine (0 if single-stage) */
    uint64_t mask_dec_size;    /* size in bytes */
    uint32_t input_h;          /* RGB input height */
    uint32_t input_w;          /* RGB input width */
    uint32_t feat_h;           /* Image embedding spatial height */
    uint32_t feat_w;           /* Image embedding spatial width */
    uint32_t embed_dim;        /* Image embedding channels */
    uint32_t prompt_channels;  /* Prompt map channels (default 3: pos_pts, neg_pts, box) */
    uint32_t mask_h;           /* Output mask/alpha height */
    uint32_t mask_w;           /* Output mask/alpha width */
    uint32_t num_masks;        /* Number of output mask channels (default 1) */
    float    mask_threshold;   /* Default foreground threshold (e.g. 0.5f) */
    float    edge_feather;     /* Default alpha feathering softness (e.g. 0.05f) */
    uint32_t flags;            /* bit 0: has_mask_dec, bit 1: logits_output, bit 2: matting_mode */
    uint8_t  reserved[40];
};

static_assert(sizeof(AwsgHeaderV1) == 128, "AwsgHeaderV1 must be 128 bytes");

struct SegCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwsgHeaderV1 hdr;

    int                          loaded;
    int                          has_mask_dec;
    int                          enc_in_fp16;
    int                          enc_out_fp16;
    int                          dec_emb_fp16;
    int                          dec_prm_fp16;
    int                          dec_out_fp16;
    int                          dec_has_prompt_input;

    const char                  *enc_in_name;
    const char                  *enc_out_name;
    const char                  *dec_emb_name;
    const char                  *dec_prm_name;
    const char                  *dec_out_name;

    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *enc_engine;
    nvinfer1::IExecutionContext *enc_ctx;
    nvinfer1::ICudaEngine       *dec_engine;
    nvinfer1::IExecutionContext *dec_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Derived geometry */
    size_t in_pixels;
    size_t feat_pixels;
    size_t embed_elems;
    size_t prompt_elems;
    size_t mask_pixels;
    size_t mask_raw_elems;

    /* GPU scratch buffers */
    uint8_t *d_src_rgb8;        /* dynamically grown HWC uint8 input buffer */
    size_t   d_src_rgb8_cap;
    float   *d_rgb_nchw_f32;    /* [1, 3, in_h, in_w] */
    __half  *d_rgb_nchw_f16;    /* [1, 3, in_h, in_w] */
    float   *d_embed_f32;       /* [1, embed_dim, feat_h, feat_w] */
    __half  *d_embed_f16;       /* [1, embed_dim, feat_h, feat_w] */
    float   *d_prompt_f32;      /* [1, prompt_ch, feat_h, feat_w] */
    __half  *d_prompt_f16;      /* [1, prompt_ch, feat_h, feat_w] */
    float   *d_points_xy;       /* [SEG_MAX_POINTS * 2] normalized (x, y) */
    int32_t *d_points_lbl;      /* [SEG_MAX_POINTS] (1=fg, 0=bg) */
    float   *d_boxes_xyxy;      /* [SEG_MAX_BOXES * 4] normalized (x0, y0, x1, y1) */
    float   *d_mask_raw_f32;    /* [1, num_masks, mask_h, mask_w] */
    __half  *d_mask_raw_f16;    /* [1, num_masks, mask_h, mask_w] */
    uint8_t *d_mask_rgb8;       /* [mask_h, mask_w, 3] */
    float   *d_alpha_f32;       /* [mask_h, mask_w] */
    uint8_t *d_alpha_u8;        /* [mask_h, mask_w] */
    uint8_t *d_rgba8;           /* [mask_h, mask_w, 4] */
};

/* ============================================================================
 * 1. CUDA Kernels (RGB8 Resize+NCHW, Prompt Rasterizer, Alpha Matting/Composite)
 * ============================================================================ */

__device__ __forceinline__ float seg_sample_rgb8_bilinear(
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

__global__ void k_seg_rgb8_to_nchw(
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
        r = seg_sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 0);
        g = seg_sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 1);
        b = seg_sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 2);
    }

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

__global__ void k_seg_resize_rgb8_for_mask(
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
    float r = seg_sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 0);
    float g = seg_sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 1);
    float b = seg_sample_rgb8_bilinear(src_rgb8, src_w, src_h, sx, sy, 2);

    dst_rgb8[out_off + 0u] = (uint8_t)fminf(fmaxf(r + 0.5f, 0.0f), 255.0f);
    dst_rgb8[out_off + 1u] = (uint8_t)fminf(fmaxf(g + 0.5f, 0.0f), 255.0f);
    dst_rgb8[out_off + 2u] = (uint8_t)fminf(fmaxf(b + 0.5f, 0.0f), 255.0f);
}

/* Rasterize click prompts (positive/negative Gaussian blobs) and bounding boxes
 * directly on GPU into dense [1, prompt_ch, feat_h, feat_w] prompt feature map.
 *   Channel 0: positive click heatmap in [0, 1]
 *   Channel 1: negative click heatmap in [0, 1]
 *   Channel 2: box interior mask in [0, 1]
 */
__global__ void k_seg_rasterize_prompts(
    const float   *points_xy,
    const int32_t *points_lbl,
    int            num_points,
    const float   *boxes_xyxy,
    int            num_boxes,
    int            feat_w,
    int            feat_h,
    int            prompt_ch,
    float         *dst_f32,
    __half        *dst_f16
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)feat_w * (size_t)feat_h;
    if (idx >= hw) return;

    int x = (int)(idx % (size_t)feat_w);
    int y = (int)(idx / (size_t)feat_w);
    float u = ((float)x + 0.5f) / (float)feat_w;
    float v = ((float)y + 0.5f) / (float)feat_h;

    float pos_val = 0.0f;
    float neg_val = 0.0f;
    const float inv_2sigma2 = 1.0f / (2.0f * 0.08f * 0.08f);

    for (int i = 0; i < num_points; i++) {
        float px = points_xy[i * 2 + 0];
        float py = points_xy[i * 2 + 1];
        float dx = u - px;
        float dy = v - py;
        float g = expf(-(dx * dx + dy * dy) * inv_2sigma2);
        if (points_lbl[i] > 0) {
            if (g > pos_val) pos_val = g;
        } else {
            if (g > neg_val) neg_val = g;
        }
    }

    float box_val = 0.0f;
    for (int b = 0; b < num_boxes; b++) {
        float x0 = boxes_xyxy[b * 4 + 0];
        float y0 = boxes_xyxy[b * 4 + 1];
        float x1 = boxes_xyxy[b * 4 + 2];
        float y1 = boxes_xyxy[b * 4 + 3];
        if (x0 > x1) { float t = x0; x0 = x1; x1 = t; }
        if (y0 > y1) { float t = y0; y0 = y1; y1 = t; }
        if (u >= x0 && u <= x1 && v >= y0 && v <= y1) {
            box_val = 1.0f;
            break;
        }
    }

    for (int c = 0; c < prompt_ch; c++) {
        float val = 0.0f;
        if (c == 0) val = pos_val;
        else if (c == 1) val = neg_val;
        else if (c == 2) val = box_val;
        size_t off = (size_t)c * hw + idx;
        if (dst_f32) dst_f32[off] = val;
        if (dst_f16) dst_f16[off] = __float2half(val);
    }
}

__global__ void k_seg_cast_f32_to_f16(const float *src, __half *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_seg_cast_f16_to_f32(const __half *src, float *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

/* CUDA RGBA Foreground Composite & Alpha Matting Kernel:
 *   - Converts raw mask logits / probabilities to refined alpha in [0, 1]
 *   - Applies smoothstep edge feathering around mask_threshold (or direct soft matting)
 *   - Optional green-screen / fringe color despill on semi-transparent boundary pixels
 *   - Emits:
 *       out_alpha_f32 [H, W] in [0, 1]
 *       out_alpha_u8  [H, W] in [0, 255]
 *       out_rgba8     [H, W, 4]:
 *         composite_mode == 0: straight RGBA foreground cutout (transparent background)
 *         composite_mode == 1: foreground composited over solid (bg_r, bg_g, bg_b) with A=255
 *         composite_mode == 2: premultiplied RGBA foreground cutout
 */
__global__ void k_seg_alpha_matte_composite(
    const float   *mask_raw_f32,
    const __half  *mask_raw_f16,
    int            mask_is_f16,
    int            mask_index,
    const uint8_t *rgb8,
    int            width,
    int            height,
    int            apply_sigmoid,
    int            matting_mode,
    float          threshold,
    float          feather,
    float          despill_strength,
    int            composite_mode,
    uint8_t        bg_r,
    uint8_t        bg_g,
    uint8_t        bg_b,
    float         *out_alpha_f32,
    uint8_t       *out_alpha_u8,
    uint8_t       *out_rgba8
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)width * (size_t)height;
    if (idx >= hw) return;

    size_t mask_off = (size_t)mask_index * hw + idx;
    float raw = mask_is_f16 ? __half2float(mask_raw_f16[mask_off]) : mask_raw_f32[mask_off];
    if (!(raw == raw) || isinf(raw)) raw = 0.0f;

    float prob = apply_sigmoid ? (1.0f / (1.0f + expf(-fminf(fmaxf(raw, -20.0f), 20.0f)))) : raw;
    prob = fminf(fmaxf(prob, 0.0f), 1.0f);

    float alpha = prob;
    if (!matting_mode) {
        if (feather > 1e-4f) {
            float lo = fmaxf(0.0f, threshold - feather);
            float hi = fminf(1.0f, threshold + feather);
            float t = (hi > lo) ? ((prob - lo) / (hi - lo)) : ((prob >= threshold) ? 1.0f : 0.0f);
            t = fminf(fmaxf(t, 0.0f), 1.0f);
            /* Hermite smoothstep for clean anti-aliased edges */
            alpha = t * t * (3.0f - 2.0f * t);
        } else {
            alpha = (prob >= threshold) ? 1.0f : 0.0f;
        }
    }

    size_t rgb_off = idx * 3u;
    float r = (float)rgb8[rgb_off + 0u];
    float g = (float)rgb8[rgb_off + 1u];
    float b = (float)rgb8[rgb_off + 2u];

    /* Optional fringe despill on semi-transparent boundary pixels */
    if (despill_strength > 0.0f && alpha > 0.01f && alpha < 0.99f) {
        float rb_max = fmaxf(r, b);
        if (g > rb_max) {
            float edge_w = 4.0f * alpha * (1.0f - alpha); /* peaks at alpha=0.5 */
            g = g - (g - rb_max) * fminf(despill_strength * edge_w, 1.0f);
        }
    }

    uint8_t a_u8 = (uint8_t)fminf(fmaxf(alpha * 255.0f + 0.5f, 0.0f), 255.0f);
    out_alpha_f32[idx] = alpha;
    out_alpha_u8[idx] = a_u8;

    size_t rgba_off = idx * 4u;
    if (composite_mode == 1) {
        /* Composite over solid background color */
        float inv_a = 1.0f - alpha;
        float or_f = r * alpha + (float)bg_r * inv_a;
        float og_f = g * alpha + (float)bg_g * inv_a;
        float ob_f = b * alpha + (float)bg_b * inv_a;
        out_rgba8[rgba_off + 0u] = (uint8_t)fminf(fmaxf(or_f + 0.5f, 0.0f), 255.0f);
        out_rgba8[rgba_off + 1u] = (uint8_t)fminf(fmaxf(og_f + 0.5f, 0.0f), 255.0f);
        out_rgba8[rgba_off + 2u] = (uint8_t)fminf(fmaxf(ob_f + 0.5f, 0.0f), 255.0f);
        out_rgba8[rgba_off + 3u] = 255u;
    } else if (composite_mode == 2) {
        /* Premultiplied RGBA cutout */
        out_rgba8[rgba_off + 0u] = (uint8_t)fminf(fmaxf(r * alpha + 0.5f, 0.0f), 255.0f);
        out_rgba8[rgba_off + 1u] = (uint8_t)fminf(fmaxf(g * alpha + 0.5f, 0.0f), 255.0f);
        out_rgba8[rgba_off + 2u] = (uint8_t)fminf(fmaxf(b * alpha + 0.5f, 0.0f), 255.0f);
        out_rgba8[rgba_off + 3u] = a_u8;
    } else {
        /* Straight RGBA cutout (zero RGB when fully transparent for clean compression) */
        if (a_u8 == 0u) {
            out_rgba8[rgba_off + 0u] = 0u;
            out_rgba8[rgba_off + 1u] = 0u;
            out_rgba8[rgba_off + 2u] = 0u;
            out_rgba8[rgba_off + 3u] = 0u;
        } else {
            out_rgba8[rgba_off + 0u] = (uint8_t)fminf(fmaxf(r + 0.5f, 0.0f), 255.0f);
            out_rgba8[rgba_off + 1u] = (uint8_t)fminf(fmaxf(g + 0.5f, 0.0f), 255.0f);
            out_rgba8[rgba_off + 2u] = (uint8_t)fminf(fmaxf(b + 0.5f, 0.0f), 255.0f);
            out_rgba8[rgba_off + 3u] = a_u8;
        }
    }
}

/* ============================================================================
 * 2. Pure C 8-bit RGBA PNG Encoder (RFC 1950/1951 Stored DEFLATE, zero deps)
 * ============================================================================ */

static void seg_png_write_be32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)((v >> 24) & 0xFFu);
    dst[1] = (uint8_t)((v >> 16) & 0xFFu);
    dst[2] = (uint8_t)((v >> 8) & 0xFFu);
    dst[3] = (uint8_t)(v & 0xFFu);
}

static uint32_t seg_png_crc32(const uint8_t *data, size_t len) {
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

static int seg_png_append_chunk(
    uint8_t       *out,
    size_t         cap,
    size_t        *pos,
    const char     type[4],
    const uint8_t *payload,
    size_t         plen
) {
    if (*pos + 12u + plen > cap) return -1;
    uint8_t *p = out + *pos;
    seg_png_write_be32(p, (uint32_t)plen);
    memcpy(p + 4, type, 4);
    if (plen > 0 && payload) memcpy(p + 8, payload, plen);
    uint32_t crc = seg_png_crc32(p + 4, 4u + plen);
    seg_png_write_be32(p + 8 + plen, crc);
    *pos += 12u + plen;
    return 0;
}

extern "C" int awzeal_seg_encode_rgba_png(
    const uint8_t *rgba8,
    int            width,
    int            height,
    uint8_t       *out_png,
    size_t         out_cap,
    size_t        *out_len
) {
    if (!rgba8 || width <= 0 || height <= 0 || !out_png || !out_len) return -1;

    size_t row_bytes = (size_t)width * 4u;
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

    /* IHDR: width, height, bit_depth=8, color_type=6 (RGBA), comp=0, filter=0, interlace=0 */
    uint8_t ihdr[13];
    seg_png_write_be32(ihdr + 0, (uint32_t)width);
    seg_png_write_be32(ihdr + 4, (uint32_t)height);
    ihdr[8]  = 8; /* 8-bit per channel */
    ihdr[9]  = 6; /* RGBA (Truecolor with alpha) */
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    if (seg_png_append_chunk(out_png, out_cap, &pos, "IHDR", ihdr, 13) != 0) return -3;

    /* IDAT: zlib stored-DEFLATE stream written directly in-place */
    uint8_t *idat_hdr = out_png + pos;
    seg_png_write_be32(idat_hdr, (uint32_t)zlib_len);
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
    size_t cur_col = 0; /* 0 = filter byte, 1..row_bytes = RGBA bytes */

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
                size_t chunk = row_bytes - byte_in_row;
                if (chunk > left) chunk = left;
                const uint8_t *src = rgba8 + (size_t)cur_y * row_bytes + byte_in_row;
                memcpy(z + zp, src, chunk);
                for (size_t k = 0; k < chunk; k++) {
                    s1 += src[k];
                    if (s1 >= MOD_ADLER) s1 -= MOD_ADLER;
                    s2 += s1;
                    if (s2 >= MOD_ADLER) s2 -= MOD_ADLER;
                }
                zp += chunk;
                cur_col += chunk;
                left -= chunk;
                raw_emitted += chunk;
                if (cur_col == row_bytes + 1u) {
                    cur_col = 0;
                    cur_y++;
                }
            }
        }
    }

    uint32_t adler = (s2 << 16) | s1;
    seg_png_write_be32(z + zp, adler);
    zp += 4;

    uint32_t idat_crc = seg_png_crc32(idat_hdr + 4, 4u + zp);
    seg_png_write_be32(idat_hdr + 8 + zp, idat_crc);
    pos += 12u + zp;

    if (seg_png_append_chunk(out_png, out_cap, &pos, "IEND", nullptr, 0) != 0) return -4;

    *out_len = pos;
    return 0;
}

/* ============================================================================
 * 3. TRT Helpers, Lifecycle & On-Demand 0-MiB VRAM Management
 * ============================================================================ */

static int seg_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *seg_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred,
    const char            *exclude
) {
    if (preferred && seg_engine_has_tensor(eng, preferred)) {
        if (!exclude || strcmp(preferred, exclude) != 0) return preferred;
    }
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && eng->getTensorIOMode(tn) == mode) {
            if (!exclude || strcmp(tn, exclude) != 0) return tn;
        }
    }
    return nullptr;
}

static int seg_maybe_set_shape(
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

static void seg_free_gpu(SegCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_src_rgb8)     { cudaFree(ctx->d_src_rgb8);     ctx->d_src_rgb8 = nullptr; ctx->d_src_rgb8_cap = 0; }
    if (ctx->d_rgb_nchw_f32) { cudaFree(ctx->d_rgb_nchw_f32); ctx->d_rgb_nchw_f32 = nullptr; }
    if (ctx->d_rgb_nchw_f16) { cudaFree(ctx->d_rgb_nchw_f16); ctx->d_rgb_nchw_f16 = nullptr; }
    if (ctx->d_embed_f32)    { cudaFree(ctx->d_embed_f32);    ctx->d_embed_f32 = nullptr; }
    if (ctx->d_embed_f16)    { cudaFree(ctx->d_embed_f16);    ctx->d_embed_f16 = nullptr; }
    if (ctx->d_prompt_f32)   { cudaFree(ctx->d_prompt_f32);   ctx->d_prompt_f32 = nullptr; }
    if (ctx->d_prompt_f16)   { cudaFree(ctx->d_prompt_f16);   ctx->d_prompt_f16 = nullptr; }
    if (ctx->d_points_xy)    { cudaFree(ctx->d_points_xy);    ctx->d_points_xy = nullptr; }
    if (ctx->d_points_lbl)   { cudaFree(ctx->d_points_lbl);   ctx->d_points_lbl = nullptr; }
    if (ctx->d_boxes_xyxy)   { cudaFree(ctx->d_boxes_xyxy);   ctx->d_boxes_xyxy = nullptr; }
    if (ctx->d_mask_raw_f32) { cudaFree(ctx->d_mask_raw_f32); ctx->d_mask_raw_f32 = nullptr; }
    if (ctx->d_mask_raw_f16) { cudaFree(ctx->d_mask_raw_f16); ctx->d_mask_raw_f16 = nullptr; }
    if (ctx->d_mask_rgb8)    { cudaFree(ctx->d_mask_rgb8);    ctx->d_mask_rgb8 = nullptr; }
    if (ctx->d_alpha_f32)    { cudaFree(ctx->d_alpha_f32);    ctx->d_alpha_f32 = nullptr; }
    if (ctx->d_alpha_u8)     { cudaFree(ctx->d_alpha_u8);     ctx->d_alpha_u8 = nullptr; }
    if (ctx->d_rgba8)        { cudaFree(ctx->d_rgba8);        ctx->d_rgba8 = nullptr; }

    delete ctx->dec_ctx;    ctx->dec_ctx = nullptr;
    delete ctx->dec_engine; ctx->dec_engine = nullptr;
    delete ctx->enc_ctx;    ctx->enc_ctx = nullptr;
    delete ctx->enc_engine; ctx->enc_engine = nullptr;
    delete ctx->runtime;    ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int seg_load_gpu(SegCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_seg_trt_logger);
    if (!ctx->runtime) {
        seg_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: img_enc (required) */
    ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.img_enc_offset, (size_t)ctx->hdr.img_enc_size
    );
    if (!ctx->enc_engine) { seg_free_gpu(ctx); return -5; }
    ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
    if (!ctx->enc_ctx) { seg_free_gpu(ctx); return -6; }

    ctx->enc_in_name  = seg_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "image", nullptr);
    ctx->enc_out_name = seg_find_io_tensor(
        ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT,
        ctx->hdr.mask_dec_size > 0 ? "image_embed" : "mask_logits",
        nullptr
    );
    if (!ctx->enc_in_name || !ctx->enc_out_name) { seg_free_gpu(ctx); return -7; }

    ctx->enc_in_fp16  = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
    ctx->enc_out_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 1: mask_dec (optional: present for SAM-2 promptable mode) */
    ctx->has_mask_dec = 0;
    ctx->dec_has_prompt_input = 0;
    if (ctx->hdr.mask_dec_size > 0) {
        ctx->dec_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.mask_dec_offset, (size_t)ctx->hdr.mask_dec_size
        );
        if (!ctx->dec_engine) { seg_free_gpu(ctx); return -8; }
        ctx->dec_ctx = ctx->dec_engine->createExecutionContext();
        if (!ctx->dec_ctx) { seg_free_gpu(ctx); return -9; }

        ctx->dec_emb_name = seg_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kINPUT, "image_embed", nullptr);
        ctx->dec_prm_name = seg_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kINPUT, "prompt_map", ctx->dec_emb_name);
        ctx->dec_out_name = seg_find_io_tensor(ctx->dec_engine, nvinfer1::TensorIOMode::kOUTPUT, "mask_logits", nullptr);
        if (!ctx->dec_emb_name || !ctx->dec_out_name) { seg_free_gpu(ctx); return -10; }

        ctx->dec_emb_fp16 = (ctx->dec_engine->getTensorDataType(ctx->dec_emb_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->dec_out_fp16 = (ctx->dec_engine->getTensorDataType(ctx->dec_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        if (ctx->dec_prm_name) {
            ctx->dec_has_prompt_input = 1;
            ctx->dec_prm_fp16 = (ctx->dec_engine->getTensorDataType(ctx->dec_prm_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        }
        ctx->has_mask_dec = 1;
    }

    /* Allocate VRAM scratch buffers */
    size_t rgb_nchw_elems = 3u * ctx->in_pixels;
    size_t src_cap        = 3u * ctx->in_pixels;
    size_t mrgb_b         = 3u * ctx->mask_pixels * sizeof(uint8_t);
    size_t af32_b         = ctx->mask_pixels * sizeof(float);
    size_t au8_b          = ctx->mask_pixels * sizeof(uint8_t);
    size_t rgba_b         = 4u * ctx->mask_pixels * sizeof(uint8_t);
    size_t pts_xy_b       = (size_t)SEG_MAX_POINTS * 2u * sizeof(float);
    size_t pts_lbl_b      = (size_t)SEG_MAX_POINTS * sizeof(int32_t);
    size_t boxes_b        = (size_t)SEG_MAX_BOXES * 4u * sizeof(float);
    size_t scratch_b      = 0;

    if (cudaMalloc(&ctx->d_src_rgb8, src_cap) != cudaSuccess ||
        cudaMalloc(&ctx->d_mask_rgb8, mrgb_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_alpha_f32, af32_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_alpha_u8, au8_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_rgba8, rgba_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_points_xy, pts_xy_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_points_lbl, pts_lbl_b) != cudaSuccess ||
        cudaMalloc(&ctx->d_boxes_xyxy, boxes_b) != cudaSuccess) {
        seg_free_gpu(ctx);
        return -11;
    }
    ctx->d_src_rgb8_cap = src_cap;
    scratch_b += src_cap + mrgb_b + af32_b + au8_b + rgba_b + pts_xy_b + pts_lbl_b + boxes_b;

    if (ctx->enc_in_fp16) {
        if (cudaMalloc(&ctx->d_rgb_nchw_f16, rgb_nchw_elems * sizeof(__half)) != cudaSuccess) {
            seg_free_gpu(ctx); return -12;
        }
        scratch_b += rgb_nchw_elems * sizeof(__half);
    } else {
        if (cudaMalloc(&ctx->d_rgb_nchw_f32, rgb_nchw_elems * sizeof(float)) != cudaSuccess) {
            seg_free_gpu(ctx); return -12;
        }
        scratch_b += rgb_nchw_elems * sizeof(float);
    }

    if (ctx->has_mask_dec) {
        int need_emb_f16 = (ctx->enc_out_fp16 || ctx->dec_emb_fp16) ? 1 : 0;
        int need_emb_f32 = (!ctx->enc_out_fp16 || !ctx->dec_emb_fp16) ? 1 : 0;
        if (need_emb_f16) {
            if (cudaMalloc(&ctx->d_embed_f16, ctx->embed_elems * sizeof(__half)) != cudaSuccess) {
                seg_free_gpu(ctx); return -13;
            }
            scratch_b += ctx->embed_elems * sizeof(__half);
        }
        if (need_emb_f32) {
            if (cudaMalloc(&ctx->d_embed_f32, ctx->embed_elems * sizeof(float)) != cudaSuccess) {
                seg_free_gpu(ctx); return -13;
            }
            scratch_b += ctx->embed_elems * sizeof(float);
        }

        if (ctx->dec_has_prompt_input && ctx->prompt_elems > 0) {
            if (ctx->dec_prm_fp16) {
                if (cudaMalloc(&ctx->d_prompt_f16, ctx->prompt_elems * sizeof(__half)) != cudaSuccess) {
                    seg_free_gpu(ctx); return -14;
                }
                scratch_b += ctx->prompt_elems * sizeof(__half);
            } else {
                if (cudaMalloc(&ctx->d_prompt_f32, ctx->prompt_elems * sizeof(float)) != cudaSuccess) {
                    seg_free_gpu(ctx); return -14;
                }
                scratch_b += ctx->prompt_elems * sizeof(float);
            }
        }
    }

    int mask_is_f16 = ctx->has_mask_dec ? ctx->dec_out_fp16 : ctx->enc_out_fp16;
    if (mask_is_f16) {
        if (cudaMalloc(&ctx->d_mask_raw_f16, ctx->mask_raw_elems * sizeof(__half)) != cudaSuccess) {
            seg_free_gpu(ctx); return -15;
        }
        scratch_b += ctx->mask_raw_elems * sizeof(__half);
    } else {
        if (cudaMalloc(&ctx->d_mask_raw_f32, ctx->mask_raw_elems * sizeof(float)) != cudaSuccess) {
            seg_free_gpu(ctx); return -15;
        }
        scratch_b += ctx->mask_raw_elems * sizeof(float);
    }

    ctx->scratch_vram_bytes = scratch_b;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.img_enc_size
               + (ctx->dec_engine ? ((size_t)ctx->dec_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.mask_dec_size) : 0u);
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 4. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_seg_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwsgHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwsgHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwsgHeaderV1));
    if (hdr.magic != AWSG_MAGIC || hdr.version != AWSG_VERSION) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.img_enc_size == 0 ||
        hdr.img_enc_offset + hdr.img_enc_size > sz ||
        (hdr.mask_dec_size > 0 && hdr.mask_dec_offset + hdr.mask_dec_size > sz)) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.input_h == 0 || hdr.input_w == 0 || hdr.mask_h == 0 || hdr.mask_w == 0) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.mask_dec_size > 0 && (hdr.feat_h == 0 || hdr.feat_w == 0 || hdr.embed_dim == 0)) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }

    SegCtx *ctx = (SegCtx *)calloc(1, sizeof(SegCtx));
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
    ctx->feat_pixels = (size_t)hdr.feat_h * (size_t)hdr.feat_w;
    ctx->embed_elems = (size_t)hdr.embed_dim * ctx->feat_pixels;
    uint32_t pch = (hdr.prompt_channels > 0) ? hdr.prompt_channels : 3u;
    ctx->prompt_elems = (size_t)pch * ctx->feat_pixels;
    ctx->mask_pixels = (size_t)hdr.mask_h * (size_t)hdr.mask_w;
    uint32_t nmasks = (hdr.num_masks > 0) ? hdr.num_masks : 1u;
    ctx->mask_raw_elems = (size_t)nmasks * ctx->mask_pixels;

    if (seg_load_gpu(ctx) != 0) {
        munmap(base, sz);
        close(fd);
        free(ctx);
        return nullptr;
    }
    return (void *)ctx;
}

extern "C" int awzeal_seg_reload(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    return seg_load_gpu((SegCtx *)ctx_ptr);
}

extern "C" int awzeal_seg_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((SegCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_seg_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    SegCtx *ctx = (SegCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_seg_get_dims(
    void *ctx_ptr,
    int  *out_in_w,
    int  *out_in_h,
    int  *out_feat_w,
    int  *out_feat_h,
    int  *out_embed_dim,
    int  *out_mask_w,
    int  *out_mask_h,
    int  *out_num_masks,
    int  *out_has_mask_dec
) {
    if (!ctx_ptr) return -1;
    SegCtx *ctx = (SegCtx *)ctx_ptr;
    if (out_in_w)         *out_in_w         = (int)ctx->hdr.input_w;
    if (out_in_h)         *out_in_h         = (int)ctx->hdr.input_h;
    if (out_feat_w)       *out_feat_w       = (int)ctx->hdr.feat_w;
    if (out_feat_h)       *out_feat_h       = (int)ctx->hdr.feat_h;
    if (out_embed_dim)    *out_embed_dim    = (int)ctx->hdr.embed_dim;
    if (out_mask_w)       *out_mask_w       = (int)ctx->hdr.mask_w;
    if (out_mask_h)       *out_mask_h       = (int)ctx->hdr.mask_h;
    if (out_num_masks)    *out_num_masks    = (int)(ctx->hdr.num_masks > 0 ? ctx->hdr.num_masks : 1u);
    if (out_has_mask_dec) *out_has_mask_dec = ctx->has_mask_dec;
    return 0;
}

extern "C" int awzeal_seg_infer(
    void          *ctx_ptr,
    const uint8_t *rgb8,
    int            src_w,
    int            src_h,
    const float   *points_xy,       /* normalized [0,1] pairs [num_points * 2] */
    const int32_t *points_lbl,      /* [num_points] (1=fg, 0=bg) */
    int            num_points,
    const float   *boxes_xyxy,      /* normalized [0,1] quads [num_boxes * 4] */
    int            num_boxes,
    float          threshold,       /* <0 uses header default */
    float          feather,         /* <0 uses header default */
    float          despill_strength,/* [0, 1] green/fringe despill */
    int            composite_mode,  /* 0=straight RGBA, 1=solid bg, 2=premul RGBA */
    uint8_t        bg_r,
    uint8_t        bg_g,
    uint8_t        bg_b,
    volatile int  *preempt_flag,
    float         *out_alpha_f32,   /* optional [mask_h * mask_w] */
    uint8_t       *out_alpha_u8,    /* optional [mask_h * mask_w] */
    uint8_t       *out_rgba8        /* optional [mask_h * mask_w * 4] */
) {
    if (!ctx_ptr || !rgb8 || src_w <= 0 || src_h <= 0) return -1;
    SegCtx *ctx = (SegCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_SEG_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;

    if (num_points < 0) num_points = 0;
    if (num_points > SEG_MAX_POINTS) num_points = SEG_MAX_POINTS;
    if (num_boxes < 0) num_boxes = 0;
    if (num_boxes > SEG_MAX_BOXES) num_boxes = SEG_MAX_BOXES;

    /* 1. Upload HWC uint8 RGB */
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

    /* 2. Preprocess RGB8 -> NCHW [1, 3, in_h, in_w] + mask-aligned RGB8 [mask_h, mask_w, 3] */
    k_seg_rgb8_to_nchw<<<(int)((ctx->in_pixels + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_src_rgb8, src_w, src_h,
        ctx->d_rgb_nchw_f32, ctx->d_rgb_nchw_f16,
        (int)ctx->hdr.input_w, (int)ctx->hdr.input_h
    );
    k_seg_resize_rgb8_for_mask<<<(int)((ctx->mask_pixels + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_src_rgb8, src_w, src_h,
        ctx->d_mask_rgb8,
        (int)ctx->hdr.mask_w, (int)ctx->hdr.mask_h
    );

    /* 3. Execute img_enc TRT engine */
    nvinfer1::Dims e_in_dims{4, {1, 3, (int64_t)ctx->hdr.input_h, (int64_t)ctx->hdr.input_w}};
    if (!seg_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, e_in_dims)) return -6;
    ctx->enc_ctx->setTensorAddress(
        ctx->enc_in_name,
        ctx->enc_in_fp16 ? (void *)ctx->d_rgb_nchw_f16 : (void *)ctx->d_rgb_nchw_f32
    );
    if (ctx->has_mask_dec) {
        ctx->enc_ctx->setTensorAddress(
            ctx->enc_out_name,
            ctx->enc_out_fp16 ? (void *)ctx->d_embed_f16 : (void *)ctx->d_embed_f32
        );
    } else {
        ctx->enc_ctx->setTensorAddress(
            ctx->enc_out_name,
            ctx->enc_out_fp16 ? (void *)ctx->d_mask_raw_f16 : (void *)ctx->d_mask_raw_f32
        );
    }
    if (!ctx->enc_ctx->enqueueV3(ctx->stream)) return -7;

    /* P0 preemption boundary #1: after img_enc */
    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -8;
    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_SEG_ERR_PREEMPTED;
    }

    /* 4. Prompt rasterization + mask_dec TRT engine (SAM-2 promptable mode) */
    if (ctx->has_mask_dec && ctx->dec_engine && ctx->dec_ctx) {
        if (ctx->enc_out_fp16 != ctx->dec_emb_fp16) {
            if (ctx->dec_emb_fp16) {
                k_seg_cast_f32_to_f16<<<(int)((ctx->embed_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->d_embed_f32, ctx->d_embed_f16, ctx->embed_elems
                );
            } else {
                k_seg_cast_f16_to_f32<<<(int)((ctx->embed_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                    ctx->d_embed_f16, ctx->d_embed_f32, ctx->embed_elems
                );
            }
        }

        if (ctx->dec_has_prompt_input) {
            if (num_points > 0 && points_xy && points_lbl) {
                if (cudaMemcpyAsync(ctx->d_points_xy, points_xy, (size_t)num_points * 2u * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess ||
                    cudaMemcpyAsync(ctx->d_points_lbl, points_lbl, (size_t)num_points * sizeof(int32_t),
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                    return -9;
                }
            }
            if (num_boxes > 0 && boxes_xyxy) {
                if (cudaMemcpyAsync(ctx->d_boxes_xyxy, boxes_xyxy, (size_t)num_boxes * 4u * sizeof(float),
                                    cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
                    return -9;
                }
            }

            int pch = (int)(ctx->hdr.prompt_channels > 0 ? ctx->hdr.prompt_channels : 3u);
            k_seg_rasterize_prompts<<<(int)((ctx->feat_pixels + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_points_xy, ctx->d_points_lbl, (points_xy && points_lbl) ? num_points : 0,
                ctx->d_boxes_xyxy, boxes_xyxy ? num_boxes : 0,
                (int)ctx->hdr.feat_w, (int)ctx->hdr.feat_h, pch,
                ctx->d_prompt_f32, ctx->d_prompt_f16
            );

            nvinfer1::Dims p_dims{4, {1, (int64_t)pch, (int64_t)ctx->hdr.feat_h, (int64_t)ctx->hdr.feat_w}};
            if (!seg_maybe_set_shape(ctx->dec_engine, ctx->dec_ctx, ctx->dec_prm_name, p_dims)) return -10;
            ctx->dec_ctx->setTensorAddress(
                ctx->dec_prm_name,
                ctx->dec_prm_fp16 ? (void *)ctx->d_prompt_f16 : (void *)ctx->d_prompt_f32
            );
        }

        nvinfer1::Dims emb_dims{4, {1, (int64_t)ctx->hdr.embed_dim, (int64_t)ctx->hdr.feat_h, (int64_t)ctx->hdr.feat_w}};
        if (!seg_maybe_set_shape(ctx->dec_engine, ctx->dec_ctx, ctx->dec_emb_name, emb_dims)) return -10;
        ctx->dec_ctx->setTensorAddress(
            ctx->dec_emb_name,
            ctx->dec_emb_fp16 ? (void *)ctx->d_embed_f16 : (void *)ctx->d_embed_f32
        );
        ctx->dec_ctx->setTensorAddress(
            ctx->dec_out_name,
            ctx->dec_out_fp16 ? (void *)ctx->d_mask_raw_f16 : (void *)ctx->d_mask_raw_f32
        );
        if (!ctx->dec_ctx->enqueueV3(ctx->stream)) return -11;

        /* P0 preemption boundary #2: after mask_dec */
        cudaStreamSynchronize(ctx->stream);
        if (cudaGetLastError() != cudaSuccess) return -12;
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_SEG_ERR_PREEMPTED;
        }
    }

    /* 5. CUDA Alpha Matting + RGBA Foreground Composite */
    int mask_is_f16   = ctx->has_mask_dec ? ctx->dec_out_fp16 : ctx->enc_out_fp16;
    int apply_sigmoid = (ctx->hdr.flags & AWSG_FLAG_LOGITS) ? 1 : 0;
    int matting_mode  = (ctx->hdr.flags & AWSG_FLAG_MATTING) ? 1 : 0;
    float eff_thresh  = (threshold >= 0.0f) ? threshold : ctx->hdr.mask_threshold;
    float eff_feather = (feather >= 0.0f) ? feather : ctx->hdr.edge_feather;
    if (eff_thresh <= 0.0f || eff_thresh >= 1.0f) eff_thresh = 0.5f;
    if (eff_feather < 0.0f) eff_feather = 0.05f;

    k_seg_alpha_matte_composite<<<(int)((ctx->mask_pixels + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_mask_raw_f32,
        ctx->d_mask_raw_f16,
        mask_is_f16,
        0,
        ctx->d_mask_rgb8,
        (int)ctx->hdr.mask_w,
        (int)ctx->hdr.mask_h,
        apply_sigmoid,
        matting_mode,
        eff_thresh,
        eff_feather,
        despill_strength,
        composite_mode,
        bg_r, bg_g, bg_b,
        ctx->d_alpha_f32,
        ctx->d_alpha_u8,
        ctx->d_rgba8
    );

    /* 6. Copy requested outputs D2H */
    if (out_alpha_f32) {
        if (cudaMemcpyAsync(out_alpha_f32, ctx->d_alpha_f32,
                            ctx->mask_pixels * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -13;
        }
    }
    if (out_alpha_u8) {
        if (cudaMemcpyAsync(out_alpha_u8, ctx->d_alpha_u8,
                            ctx->mask_pixels * sizeof(uint8_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -14;
        }
    }
    if (out_rgba8) {
        if (cudaMemcpyAsync(out_rgba8, ctx->d_rgba8,
                            4u * ctx->mask_pixels * sizeof(uint8_t), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -15;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -16;
    }
    return 0;
}

extern "C" void awzeal_seg_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    seg_free_gpu((SegCtx *)ctx_ptr);
}

extern "C" void awzeal_seg_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    SegCtx *ctx = (SegCtx *)ctx_ptr;
    seg_free_gpu(ctx);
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
 * 5. Native TensorRT 10.13 Self-Test AWSG Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t seg_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void seg_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((seg_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(seg_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t seg_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_seg_build_selftest_plan(
    const char *out_path,
    int         input_h,
    int         input_w,
    int         feat_h,
    int         feat_w,
    int         embed_dim,
    int         mask_h,
    int         mask_w,
    int         fp16
) {
    if (!out_path || input_h <= 0 || input_w <= 0 || feat_h <= 0 || feat_w <= 0 ||
        embed_dim <= 0 || mask_h <= 0 || mask_w <= 0) {
        return -1;
    }

    const int prompt_ch = 3;
    const int num_masks = 1;
    uint64_t rng_state = 2026120401ULL;

    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_seg_trt_logger);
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

    std::vector<uint8_t> enc_blob, dec_blob;

    /* 1. img_enc: RGB [1, 3, input_h, input_w] -> image_embed [1, embed_dim, feat_h, feat_w] */
    const int enc_mid = 16;
    std::vector<float> e_w1((size_t)enc_mid * 3u * 9u);
    std::vector<float> e_b1((size_t)enc_mid, 0.02f);
    std::vector<float> e_w2((size_t)embed_dim * (size_t)enc_mid * 9u);
    std::vector<float> e_b2((size_t)embed_dim, 0.0f);
    seg_fill_normal(e_w1, 0.25f, &rng_state);
    seg_fill_normal(e_w2, 0.18f, &rng_state);

    int rc = build_engine([&](nvinfer1::IBuilder *, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *) {
        auto *img = net->addInput("image", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, 3, input_h, input_w}});
        auto *c1 = net->addConvolutionNd(
            *img, enc_mid, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, e_w1.data(), (int64_t)e_w1.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, e_b1.data(), (int64_t)e_b1.size()}
        );
        c1->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        if (input_h >= feat_h * 2 && input_w >= feat_w * 2) {
            c1->setStrideNd(nvinfer1::Dims{2, {2, 2}});
        }
        auto *r1 = net->addActivation(*c1->getOutput(0), nvinfer1::ActivationType::kRELU);
        auto *c2 = net->addConvolutionNd(
            *r1->getOutput(0), embed_dim, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, e_w2.data(), (int64_t)e_w2.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, e_b2.data(), (int64_t)e_b2.size()}
        );
        c2->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        if (input_h >= feat_h * 4 && input_w >= feat_w * 4) {
            c2->setStrideNd(nvinfer1::Dims{2, {2, 2}});
        }
        nvinfer1::ITensor *feat = c2->getOutput(0);
        nvinfer1::Dims fd = feat->getDimensions();
        if (fd.d[2] != feat_h || fd.d[3] != feat_w) {
            auto *rsz = net->addResize(*feat);
            rsz->setResizeMode(nvinfer1::InterpolationMode::kLINEAR);
            rsz->setOutputDimensions(nvinfer1::Dims{4, {1, embed_dim, feat_h, feat_w}});
            feat = rsz->getOutput(0);
        }
        auto *act = net->addActivation(*feat, nvinfer1::ActivationType::kTANH);
        act->getOutput(0)->setName("image_embed");
        net->markOutput(*act->getOutput(0));
    }, enc_blob);
    if (rc != 0) { delete builder; return -3; }

    /* 2. mask_dec: image_embed [1, embed_dim, feat_h, feat_w] + prompt_map [1, 3, feat_h, feat_w]
     *              -> mask_logits [1, 1, mask_h, mask_w]
     *    Prompt channels are explicitly coupled with positive/negative/box weights so click/box
     *    prompts measurably steer the predicted foreground mask in live GPU selftests. */
    const int in_ch = embed_dim + prompt_ch;
    const int dec_mid = 16;
    std::vector<float> d_w1((size_t)dec_mid * (size_t)in_ch * 9u, 0.0f);
    std::vector<float> d_b1((size_t)dec_mid, 0.0f);
    std::vector<float> d_w2((size_t)num_masks * (size_t)dec_mid * 9u, 0.0f);
    std::vector<float> d_b2((size_t)num_masks, -0.35f);
    seg_fill_normal(d_w1, 0.08f, &rng_state);
    seg_fill_normal(d_w2, 0.08f, &rng_state);

    /* Dedicate filter 0 to positive prompts + box, filter 1 to negative prompts */
    for (int k = 0; k < 9; k++) {
        d_w1[(0 * in_ch + (embed_dim + 0)) * 9 + k] = 0.45f; /* pos click */
        d_w1[(0 * in_ch + (embed_dim + 2)) * 9 + k] = 0.40f; /* box */
        d_w1[(1 * in_ch + (embed_dim + 1)) * 9 + k] = 0.55f; /* neg click */
        d_w2[(0 * dec_mid + 0) * 9 + k] =  0.35f;
        d_w2[(0 * dec_mid + 1) * 9 + k] = -0.45f;
    }

    rc = build_engine([&](nvinfer1::IBuilder *, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *) {
        auto *emb = net->addInput("image_embed", nvinfer1::DataType::kFLOAT,
                                  nvinfer1::Dims{4, {1, embed_dim, feat_h, feat_w}});
        auto *prm = net->addInput("prompt_map", nvinfer1::DataType::kFLOAT,
                                  nvinfer1::Dims{4, {1, prompt_ch, feat_h, feat_w}});
        nvinfer1::ITensor *cat_in[2] = {emb, prm};
        auto *cat = net->addConcatenation(cat_in, 2);
        cat->setAxis(1);

        auto *c1 = net->addConvolutionNd(
            *cat->getOutput(0), dec_mid, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, d_w1.data(), (int64_t)d_w1.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, d_b1.data(), (int64_t)d_b1.size()}
        );
        c1->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        auto *r1 = net->addActivation(*c1->getOutput(0), nvinfer1::ActivationType::kRELU);

        auto *c2 = net->addConvolutionNd(
            *r1->getOutput(0), num_masks, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, d_w2.data(), (int64_t)d_w2.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, d_b2.data(), (int64_t)d_b2.size()}
        );
        c2->setPaddingNd(nvinfer1::Dims{2, {1, 1}});

        nvinfer1::ITensor *out_t = c2->getOutput(0);
        if (mask_h != feat_h || mask_w != feat_w) {
            auto *rsz = net->addResize(*out_t);
            rsz->setResizeMode(nvinfer1::InterpolationMode::kLINEAR);
            rsz->setOutputDimensions(nvinfer1::Dims{4, {1, num_masks, mask_h, mask_w}});
            out_t = rsz->getOutput(0);
        }
        out_t->setName("mask_logits");
        net->markOutput(*out_t);
    }, dec_blob);
    if (rc != 0) { delete builder; return -4; }
    delete builder;

    /* Pack AWSG v1 bundle */
    size_t cur = sizeof(AwsgHeaderV1);
    size_t enc_off = seg_align128(cur);
    cur = enc_off + enc_blob.size();
    size_t dec_off = seg_align128(cur);
    size_t total_sz = dec_off + dec_blob.size();

    AwsgHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = AWSG_MAGIC;
    hdr.version         = AWSG_VERSION;
    hdr.img_enc_offset  = enc_off;
    hdr.img_enc_size    = enc_blob.size();
    hdr.mask_dec_offset = dec_off;
    hdr.mask_dec_size   = dec_blob.size();
    hdr.input_h         = (uint32_t)input_h;
    hdr.input_w         = (uint32_t)input_w;
    hdr.feat_h          = (uint32_t)feat_h;
    hdr.feat_w          = (uint32_t)feat_w;
    hdr.embed_dim       = (uint32_t)embed_dim;
    hdr.prompt_channels = (uint32_t)prompt_ch;
    hdr.mask_h          = (uint32_t)mask_h;
    hdr.mask_w          = (uint32_t)mask_w;
    hdr.num_masks       = (uint32_t)num_masks;
    hdr.mask_threshold  = 0.5f;
    hdr.edge_feather    = 0.08f;
    hdr.flags           = AWSG_FLAG_MASK_DEC | AWSG_FLAG_LOGITS | AWSG_FLAG_MATTING;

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

    if (write_seg(enc_off, enc_blob) != 0 ||
        write_seg(dec_off, dec_blob) != 0 ||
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
