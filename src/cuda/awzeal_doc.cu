/* awzeal_doc.cu -- Plane 1 Native TensorRT 10.13 + CUDA Document Layout + Table
 * + Formula OCR-In Kernel (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap + pure C CTC greedy
 *     decoder + pure C JSON serializer.
 *   - Zero PyTorch, zero onnxruntime, zero PIL, zero external OCR libs.
 *
 * Single bundled `.plan` file ("AWDC" v1):
 *   128-byte header (magic="AWDC", version=1, layout_det + text_rec + optional
 *                    charset offset/size pairs, det/rec geometry, norm params)
 *   + Engine 0: layout_det  (image [1, 3, det_h, det_w] -> detections [1, N, 6])
 *   + Engine 1: text_rec    (crop  [1, 3, rec_h, rec_w] -> logits [1, T, V])
 *   + Optional: charset     (raw UTF-8 single-byte printable charset table)
 *
 * Pipeline in VRAM (ZERO host round-trips for crop/resize/normalize):
 *   1. Upload input RGB8 image once -> d_src_rgb [img_h, img_w, 3]
 *   2. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   3. CUDA k_doc_rgb8_resize_normalize_nchw (full page) -> d_det_in [1, 3, det_h, det_w]
 *   4. TRT layout_det -> d_det_out [1, max_det_boxes, 6]
 *   5. Filter by conf_thresh, clamp to image bounds, sort in reading order
 *   6. For each detected region (skipping figures):
 *        - Check atomic P0 preempt_flag -> abort cleanly (-100)
 *        - CUDA k_doc_rgb8_resize_normalize_nchw (region crop) -> d_rec_in [1, 3, rec_h, rec_w]
 *        - TRT text_rec -> d_rec_out [1, rec_seq_len, rec_vocab_size]
 *        - Pure C CTC greedy decode -> region.text
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_doc.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_doc.so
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

#include <algorithm>
#include <string>
#include <vector>

#define AWDC_MAGIC 0x43445741u /* "AWDC" little-endian */
#define AWDC_VERSION 1u
#define AWZEAL_DOC_ERR_PREEMPTED (-100)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger, AWDC v1 Bundle Header & Region ABI Struct
 * ============================================================================ */

class AwzealDocTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_doc TRT ERR] %s\n", msg);
        }
    }
};

static AwzealDocTrtLogger g_doc_trt_logger;

struct AwdcHeaderV1 {
    uint32_t magic;             /* 0x43445741 ("AWDC") */
    uint32_t version;           /* 1 */
    uint64_t layout_det_offset; /* Engine 0: layout_det TRT plan */
    uint64_t layout_det_size;
    uint64_t text_rec_offset;   /* Engine 1: text_rec TRT plan */
    uint64_t text_rec_size;
    uint64_t charset_offset;    /* Optional charset table (0 if default ASCII) */
    uint64_t charset_size;
    uint32_t det_h;
    uint32_t det_w;
    uint32_t rec_h;
    uint32_t rec_w;
    uint32_t num_det_classes;
    uint32_t max_det_boxes;
    uint32_t rec_seq_len;
    uint32_t rec_vocab_size;
    float    norm_mean[3];
    float    norm_std[3];
    uint8_t  reserved[16];
};

static_assert(sizeof(AwdcHeaderV1) == 128, "AwdcHeaderV1 must be 128 bytes");

enum AwdcRegionKind {
    AWDC_KIND_TEXT       = 0,
    AWDC_KIND_TITLE      = 1,
    AWDC_KIND_TABLE      = 2,
    AWDC_KIND_TABLE_CELL = 3,
    AWDC_KIND_FORMULA    = 4,
    AWDC_KIND_FIGURE     = 5
};

struct AwdcRegion {
    int32_t kind;
    float   x1;
    float   y1;
    float   x2;
    float   y2;
    float   confidence;
    char    text[512];
};

static const char *doc_kind_name(int32_t kind) {
    switch (kind) {
        case AWDC_KIND_TEXT:       return "text";
        case AWDC_KIND_TITLE:      return "title";
        case AWDC_KIND_TABLE:      return "table";
        case AWDC_KIND_TABLE_CELL: return "table_cell";
        case AWDC_KIND_FORMULA:    return "formula";
        case AWDC_KIND_FIGURE:     return "figure";
        default:                   return "text";
    }
}

struct DocCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwdcHeaderV1 hdr;

    int                          loaded;
    int                          det_in_fp16;
    int                          det_out_fp16;
    int                          rec_in_fp16;
    int                          rec_out_fp16;
    const char                  *det_in_name;
    const char                  *det_out_name;
    const char                  *rec_in_name;
    const char                  *rec_out_name;

    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *det_engine;
    nvinfer1::IExecutionContext *det_ctx;
    nvinfer1::ICudaEngine       *rec_engine;
    nvinfer1::IExecutionContext *rec_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU scratch buffers */
    uint8_t *d_src_rgb;
    size_t   d_src_rgb_cap;

    float   *d_det_in;
    __half  *d_det_in_f16;
    float   *d_det_out;
    __half  *d_det_out_f16;

    float   *d_rec_in;
    __half  *d_rec_in_f16;
    float   *d_rec_out;
    __half  *d_rec_out_f16;

    /* Host staging buffers */
    float   *h_det_out;
    float   *h_rec_out;

    /* Optional charset pointer into mmap_base */
    const char *charset_ptr;
    int         charset_len;
};

/* ============================================================================
 * 1. CUDA Kernels (Fused RGB8 Crop + Bilinear Resize + NCHW Normalize, FP16)
 * ============================================================================ */

__global__ void k_doc_rgb8_resize_normalize_nchw(
    const uint8_t *src_rgb,
    float         *dst_nchw,
    int            src_w,
    int            src_h,
    float          crop_x1,
    float          crop_y1,
    float          crop_x2,
    float          crop_y2,
    int            dst_w,
    int            dst_h,
    float          m0,
    float          m1,
    float          m2,
    float          inv_s0,
    float          inv_s1,
    float          inv_s2
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)dst_w * (size_t)dst_h;
    if (idx >= hw) return;

    int dx = (int)(idx % (size_t)dst_w);
    int dy = (int)(idx / (size_t)dst_w);

    float cw = fmaxf(1.0f, crop_x2 - crop_x1);
    float ch = fmaxf(1.0f, crop_y2 - crop_y1);

    float fx = crop_x1 + ((float)dx + 0.5f) * (cw / (float)dst_w) - 0.5f;
    float fy = crop_y1 + ((float)dy + 0.5f) * (ch / (float)dst_h) - 0.5f;

    fx = fminf(fmaxf(fx, 0.0f), (float)(src_w - 1));
    fy = fminf(fmaxf(fy, 0.0f), (float)(src_h - 1));

    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    int x1 = (x0 + 1 < src_w) ? (x0 + 1) : x0;
    int y1 = (y0 + 1 < src_h) ? (y0 + 1) : y0;

    float wx = fx - (float)x0;
    float wy = fy - (float)y0;
    float w00 = (1.0f - wx) * (1.0f - wy);
    float w01 = wx * (1.0f - wy);
    float w10 = (1.0f - wx) * wy;
    float w11 = wx * wy;

    size_t o00 = ((size_t)y0 * (size_t)src_w + (size_t)x0) * 3u;
    size_t o01 = ((size_t)y0 * (size_t)src_w + (size_t)x1) * 3u;
    size_t o10 = ((size_t)y1 * (size_t)src_w + (size_t)x0) * 3u;
    size_t o11 = ((size_t)y1 * (size_t)src_w + (size_t)x1) * 3u;

    const float inv255 = 1.0f / 255.0f;

    float r = (w00 * (float)src_rgb[o00 + 0u] + w01 * (float)src_rgb[o01 + 0u] +
               w10 * (float)src_rgb[o10 + 0u] + w11 * (float)src_rgb[o11 + 0u]) * inv255;
    float g = (w00 * (float)src_rgb[o00 + 1u] + w01 * (float)src_rgb[o01 + 1u] +
               w10 * (float)src_rgb[o10 + 1u] + w11 * (float)src_rgb[o11 + 1u]) * inv255;
    float b = (w00 * (float)src_rgb[o00 + 2u] + w01 * (float)src_rgb[o01 + 2u] +
               w10 * (float)src_rgb[o10 + 2u] + w11 * (float)src_rgb[o11 + 2u]) * inv255;

    dst_nchw[0u * hw + idx] = (r - m0) * inv_s0;
    dst_nchw[1u * hw + idx] = (g - m1) * inv_s1;
    dst_nchw[2u * hw + idx] = (b - m2) * inv_s2;
}

__global__ void k_doc_f32_to_f16(const float *src, __half *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_doc_f16_to_f32(const __half *src, float *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

/* ============================================================================
 * 2. Pure C CTC Greedy Decoder & JSON Serializer
 * ============================================================================ */

extern "C" int awzeal_doc_ctc_greedy_decode(
    const float *logits,
    int          seq_len,
    int          vocab_size,
    int          blank_id,
    const char  *charset,
    int          charset_len,
    char        *out_text,
    size_t       out_cap,
    float       *out_mean_conf
) {
    if (!logits || seq_len <= 0 || vocab_size <= 0 || !out_text || out_cap == 0) {
        return -1;
    }

    size_t pos = 0;
    int prev_id = -1;
    double conf_sum = 0.0;
    int conf_cnt = 0;

    for (int t = 0; t < seq_len; t++) {
        const float *row = logits + (size_t)t * (size_t)vocab_size;
        int best_id = 0;
        float best_val = row[0];
        for (int v = 1; v < vocab_size; v++) {
            if (row[v] > best_val) {
                best_val = row[v];
                best_id = v;
            }
        }

        if (best_id != blank_id && best_id != prev_id) {
            /* Compute softmax probability of best_id for confidence telemetry */
            double sum_exp = 0.0;
            for (int v = 0; v < vocab_size; v++) {
                double diff = (double)row[v] - (double)best_val;
                if (diff > -80.0) {
                    sum_exp += exp(diff);
                }
            }
            double prob = (sum_exp > 0.0) ? (1.0 / sum_exp) : 0.0;
            conf_sum += prob;
            conf_cnt++;

            char ch = '\0';
            if (charset && charset_len > 0) {
                int cidx = (blank_id == 0) ? (best_id - 1) : best_id;
                if (cidx >= 0 && cidx < charset_len) {
                    ch = charset[cidx];
                }
            } else {
                /* Default printable ASCII: index 1 -> 0x20 (' '), ..., index 95 -> 0x7E ('~') */
                int cidx = (blank_id == 0) ? (best_id - 1) : best_id;
                if (cidx >= 0 && cidx < 95) {
                    ch = (char)(0x20 + cidx);
                }
            }

            if (ch != '\0' && pos + 1u < out_cap) {
                out_text[pos++] = ch;
            }
        }
        prev_id = best_id;
    }

    out_text[pos] = '\0';
    if (out_mean_conf) {
        *out_mean_conf = (conf_cnt > 0) ? (float)(conf_sum / (double)conf_cnt) : 0.0f;
    }
    return (int)pos;
}

static int json_append_str(char *buf, size_t cap, size_t *pos, const char *s) {
    size_t n = strlen(s);
    if (*pos + n >= cap) return -1;
    memcpy(buf + *pos, s, n);
    *pos += n;
    buf[*pos] = '\0';
    return 0;
}

static int json_append_escaped(char *buf, size_t cap, size_t *pos, const char *s) {
    if (json_append_str(buf, cap, pos, "\"") != 0) return -1;
    for (const unsigned char *p = (const unsigned char *)s; *p; p++) {
        char esc[8];
        if (*p == '"') {
            if (json_append_str(buf, cap, pos, "\\\"") != 0) return -1;
        } else if (*p == '\\') {
            if (json_append_str(buf, cap, pos, "\\\\") != 0) return -1;
        } else if (*p == '\n') {
            if (json_append_str(buf, cap, pos, "\\n") != 0) return -1;
        } else if (*p == '\r') {
            if (json_append_str(buf, cap, pos, "\\r") != 0) return -1;
        } else if (*p == '\t') {
            if (json_append_str(buf, cap, pos, "\\t") != 0) return -1;
        } else if (*p < 0x20) {
            snprintf(esc, sizeof(esc), "\\u%04x", (unsigned int)*p);
            if (json_append_str(buf, cap, pos, esc) != 0) return -1;
        } else {
            if (*pos + 1u >= cap) return -1;
            buf[(*pos)++] = (char)*p;
            buf[*pos] = '\0';
        }
    }
    return json_append_str(buf, cap, pos, "\"");
}

extern "C" int awzeal_doc_regions_to_json(
    const AwdcRegion *regions,
    int               num_regions,
    char             *out_json,
    size_t            out_cap,
    size_t           *out_len
) {
    if (!out_json || out_cap < 3 || num_regions < 0 || (num_regions > 0 && !regions)) {
        return -1;
    }

    size_t pos = 0;
    out_json[0] = '\0';
    if (json_append_str(out_json, out_cap, &pos, "[") != 0) return -2;

    char numbuf[192];
    for (int i = 0; i < num_regions; i++) {
        if (i > 0 && json_append_str(out_json, out_cap, &pos, ",") != 0) return -2;
        const AwdcRegion &r = regions[i];
        snprintf(
            numbuf,
            sizeof(numbuf),
            "{\"kind\":\"%s\",\"bbox\":[%.2f,%.2f,%.2f,%.2f],\"confidence\":%.4f,\"text\":",
            doc_kind_name(r.kind),
            (double)r.x1,
            (double)r.y1,
            (double)r.x2,
            (double)r.y2,
            (double)r.confidence
        );
        if (json_append_str(out_json, out_cap, &pos, numbuf) != 0) return -2;
        if (json_append_escaped(out_json, out_cap, &pos, r.text) != 0) return -2;
        if (json_append_str(out_json, out_cap, &pos, "}") != 0) return -2;
    }

    if (json_append_str(out_json, out_cap, &pos, "]") != 0) return -2;
    if (out_len) *out_len = pos;
    return 0;
}

/* ============================================================================
 * 3. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static const char *doc_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode target_mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    int n = eng->getNbIOTensors();
    if (preferred) {
        for (int i = 0; i < n; i++) {
            const char *tn = eng->getIOTensorName(i);
            if (tn && strcmp(tn, preferred) == 0 && eng->getTensorIOMode(tn) == target_mode) {
                return tn;
            }
        }
    }
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && eng->getTensorIOMode(tn) == target_mode) {
            return tn;
        }
    }
    return nullptr;
}

static int doc_maybe_set_shape(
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

static void doc_free_gpu(DocCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_src_rgb)     { cudaFree(ctx->d_src_rgb);     ctx->d_src_rgb = nullptr; ctx->d_src_rgb_cap = 0; }
    if (ctx->d_det_in)      { cudaFree(ctx->d_det_in);      ctx->d_det_in = nullptr; }
    if (ctx->d_det_in_f16)  { cudaFree(ctx->d_det_in_f16);  ctx->d_det_in_f16 = nullptr; }
    if (ctx->d_det_out)     { cudaFree(ctx->d_det_out);     ctx->d_det_out = nullptr; }
    if (ctx->d_det_out_f16) { cudaFree(ctx->d_det_out_f16); ctx->d_det_out_f16 = nullptr; }
    if (ctx->d_rec_in)      { cudaFree(ctx->d_rec_in);      ctx->d_rec_in = nullptr; }
    if (ctx->d_rec_in_f16)  { cudaFree(ctx->d_rec_in_f16);  ctx->d_rec_in_f16 = nullptr; }
    if (ctx->d_rec_out)     { cudaFree(ctx->d_rec_out);     ctx->d_rec_out = nullptr; }
    if (ctx->d_rec_out_f16) { cudaFree(ctx->d_rec_out_f16); ctx->d_rec_out_f16 = nullptr; }

    delete ctx->rec_ctx;    ctx->rec_ctx = nullptr;
    delete ctx->rec_engine; ctx->rec_engine = nullptr;
    delete ctx->det_ctx;    ctx->det_ctx = nullptr;
    delete ctx->det_engine; ctx->det_engine = nullptr;
    delete ctx->runtime;    ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int doc_load_gpu(DocCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_doc_trt_logger);
    if (!ctx->runtime) {
        doc_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: layout_det (required) */
    ctx->det_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.layout_det_offset, (size_t)ctx->hdr.layout_det_size
    );
    if (!ctx->det_engine) { doc_free_gpu(ctx); return -5; }
    ctx->det_ctx = ctx->det_engine->createExecutionContext();
    if (!ctx->det_ctx) { doc_free_gpu(ctx); return -6; }

    ctx->det_in_name  = doc_find_io_tensor(ctx->det_engine, nvinfer1::TensorIOMode::kINPUT,  "image");
    ctx->det_out_name = doc_find_io_tensor(ctx->det_engine, nvinfer1::TensorIOMode::kOUTPUT, "detections");
    if (!ctx->det_in_name || !ctx->det_out_name) { doc_free_gpu(ctx); return -7; }
    ctx->det_in_fp16  = (ctx->det_engine->getTensorDataType(ctx->det_in_name)  == nvinfer1::DataType::kHALF) ? 1 : 0;
    ctx->det_out_fp16 = (ctx->det_engine->getTensorDataType(ctx->det_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 1: text_rec (required) */
    ctx->rec_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.text_rec_offset, (size_t)ctx->hdr.text_rec_size
    );
    if (!ctx->rec_engine) { doc_free_gpu(ctx); return -8; }
    ctx->rec_ctx = ctx->rec_engine->createExecutionContext();
    if (!ctx->rec_ctx) { doc_free_gpu(ctx); return -9; }

    ctx->rec_in_name  = doc_find_io_tensor(ctx->rec_engine, nvinfer1::TensorIOMode::kINPUT,  "crop");
    ctx->rec_out_name = doc_find_io_tensor(ctx->rec_engine, nvinfer1::TensorIOMode::kOUTPUT, "logits");
    if (!ctx->rec_in_name || !ctx->rec_out_name) { doc_free_gpu(ctx); return -10; }
    ctx->rec_in_fp16  = (ctx->rec_engine->getTensorDataType(ctx->rec_in_name)  == nvinfer1::DataType::kHALF) ? 1 : 0;
    ctx->rec_out_fp16 = (ctx->rec_engine->getTensorDataType(ctx->rec_out_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t det_in_elems  = 3u * (size_t)ctx->hdr.det_h * (size_t)ctx->hdr.det_w;
    size_t det_out_elems = (size_t)ctx->hdr.max_det_boxes * 6u;
    size_t rec_in_elems  = 3u * (size_t)ctx->hdr.rec_h * (size_t)ctx->hdr.rec_w;
    size_t rec_out_elems = (size_t)ctx->hdr.rec_seq_len * (size_t)ctx->hdr.rec_vocab_size;

    size_t det_in_bytes  = det_in_elems  * sizeof(float);
    size_t det_out_bytes = det_out_elems * sizeof(float);
    size_t rec_in_bytes  = rec_in_elems  * sizeof(float);
    size_t rec_out_bytes = rec_out_elems * sizeof(float);

    if (cudaMalloc(&ctx->d_det_in,  det_in_bytes)  != cudaSuccess ||
        cudaMalloc(&ctx->d_det_out, det_out_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_rec_in,  rec_in_bytes)  != cudaSuccess ||
        cudaMalloc(&ctx->d_rec_out, rec_out_bytes) != cudaSuccess) {
        doc_free_gpu(ctx);
        return -11;
    }

    size_t fp16_bytes = 0;
    if (ctx->det_in_fp16) {
        size_t b = det_in_elems * sizeof(__half);
        if (cudaMalloc(&ctx->d_det_in_f16, b) != cudaSuccess) { doc_free_gpu(ctx); return -12; }
        fp16_bytes += b;
    }
    if (ctx->det_out_fp16) {
        size_t b = det_out_elems * sizeof(__half);
        if (cudaMalloc(&ctx->d_det_out_f16, b) != cudaSuccess) { doc_free_gpu(ctx); return -12; }
        fp16_bytes += b;
    }
    if (ctx->rec_in_fp16) {
        size_t b = rec_in_elems * sizeof(__half);
        if (cudaMalloc(&ctx->d_rec_in_f16, b) != cudaSuccess) { doc_free_gpu(ctx); return -12; }
        fp16_bytes += b;
    }
    if (ctx->rec_out_fp16) {
        size_t b = rec_out_elems * sizeof(__half);
        if (cudaMalloc(&ctx->d_rec_out_f16, b) != cudaSuccess) { doc_free_gpu(ctx); return -12; }
        fp16_bytes += b;
    }

    ctx->scratch_vram_bytes = det_in_bytes + det_out_bytes + rec_in_bytes + rec_out_bytes + fp16_bytes;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->det_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.layout_det_size
               + (size_t)ctx->rec_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.text_rec_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 4. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_doc_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwdcHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwdcHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwdcHeaderV1));
    if (hdr.magic != AWDC_MAGIC || hdr.version != AWDC_VERSION) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.layout_det_size == 0 || hdr.text_rec_size == 0 ||
        hdr.layout_det_offset + hdr.layout_det_size > sz ||
        hdr.text_rec_offset + hdr.text_rec_size > sz ||
        (hdr.charset_size > 0 && hdr.charset_offset + hdr.charset_size > sz)) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.det_h == 0 || hdr.det_w == 0 || hdr.rec_h == 0 || hdr.rec_w == 0 ||
        hdr.max_det_boxes == 0 || hdr.rec_seq_len == 0 || hdr.rec_vocab_size == 0) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }

    DocCtx *ctx = (DocCtx *)calloc(1, sizeof(DocCtx));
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

    if (hdr.charset_size > 0) {
        ctx->charset_ptr = (const char *)((const uint8_t *)base + hdr.charset_offset);
        ctx->charset_len = (int)hdr.charset_size;
    }

    ctx->h_det_out = (float *)malloc((size_t)hdr.max_det_boxes * 6u * sizeof(float));
    ctx->h_rec_out = (float *)malloc((size_t)hdr.rec_seq_len * (size_t)hdr.rec_vocab_size * sizeof(float));
    if (!ctx->h_det_out || !ctx->h_rec_out) {
        free(ctx->h_det_out);
        free(ctx->h_rec_out);
        munmap(base, sz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    if (doc_load_gpu(ctx) != 0) {
        free(ctx->h_det_out);
        free(ctx->h_rec_out);
        munmap(base, sz);
        close(fd);
        free(ctx);
        return nullptr;
    }
    return (void *)ctx;
}

extern "C" int awzeal_doc_reload(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    return doc_load_gpu((DocCtx *)ctx_ptr);
}

extern "C" int awzeal_doc_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((DocCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_doc_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    DocCtx *ctx = (DocCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes + ctx->d_src_rgb_cap;
}

extern "C" int awzeal_doc_get_info(
    void *ctx_ptr,
    int  *out_det_w,
    int  *out_det_h,
    int  *out_rec_w,
    int  *out_rec_h,
    int  *out_num_classes,
    int  *out_max_boxes,
    int  *out_rec_seq_len,
    int  *out_rec_vocab_size
) {
    if (!ctx_ptr) return -1;
    DocCtx *ctx = (DocCtx *)ctx_ptr;
    if (out_det_w)          *out_det_w          = (int)ctx->hdr.det_w;
    if (out_det_h)          *out_det_h          = (int)ctx->hdr.det_h;
    if (out_rec_w)          *out_rec_w          = (int)ctx->hdr.rec_w;
    if (out_rec_h)          *out_rec_h          = (int)ctx->hdr.rec_h;
    if (out_num_classes)    *out_num_classes    = (int)ctx->hdr.num_det_classes;
    if (out_max_boxes)      *out_max_boxes      = (int)ctx->hdr.max_det_boxes;
    if (out_rec_seq_len)    *out_rec_seq_len    = (int)ctx->hdr.rec_seq_len;
    if (out_rec_vocab_size) *out_rec_vocab_size = (int)ctx->hdr.rec_vocab_size;
    return 0;
}

extern "C" int awzeal_doc_infer(
    void          *ctx_ptr,
    const uint8_t *rgb,
    int            img_w,
    int            img_h,
    float          conf_thresh,
    volatile int  *preempt_flag,
    AwdcRegion    *out_regions,
    int            max_regions,
    int           *out_num_regions
) {
    if (!ctx_ptr || !rgb || img_w <= 0 || img_h <= 0 || !out_regions || max_regions <= 0 || !out_num_regions) {
        return -1;
    }
    *out_num_regions = 0;

    DocCtx *ctx = (DocCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_DOC_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;

    /* 1. Upload input RGB8 image once into VRAM */
    size_t rgb_bytes = (size_t)img_w * (size_t)img_h * 3u;
    if (rgb_bytes > ctx->d_src_rgb_cap) {
        if (ctx->d_src_rgb) {
            cudaFree(ctx->d_src_rgb);
            ctx->d_src_rgb = nullptr;
            ctx->d_src_rgb_cap = 0;
        }
        if (cudaMalloc(&ctx->d_src_rgb, rgb_bytes) != cudaSuccess) {
            return -4;
        }
        ctx->d_src_rgb_cap = rgb_bytes;
    }
    if (cudaMemcpyAsync(ctx->d_src_rgb, rgb, rgb_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    float m0 = ctx->hdr.norm_mean[0];
    float m1 = ctx->hdr.norm_mean[1];
    float m2 = ctx->hdr.norm_mean[2];
    float inv_s0 = (ctx->hdr.norm_std[0] > 1e-6f) ? (1.0f / ctx->hdr.norm_std[0]) : 1.0f;
    float inv_s1 = (ctx->hdr.norm_std[1] > 1e-6f) ? (1.0f / ctx->hdr.norm_std[1]) : 1.0f;
    float inv_s2 = (ctx->hdr.norm_std[2] > 1e-6f) ? (1.0f / ctx->hdr.norm_std[2]) : 1.0f;

    /* 2. Full-page CUDA RGB8 -> NCHW normalize for layout_det */
    size_t det_hw = (size_t)ctx->hdr.det_w * (size_t)ctx->hdr.det_h;
    k_doc_rgb8_resize_normalize_nchw<<<(int)((det_hw + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_src_rgb,
        ctx->d_det_in,
        img_w,
        img_h,
        0.0f,
        0.0f,
        (float)img_w,
        (float)img_h,
        (int)ctx->hdr.det_w,
        (int)ctx->hdr.det_h,
        m0, m1, m2, inv_s0, inv_s1, inv_s2
    );

    nvinfer1::Dims det_in_dims{4, {1, 3, (int64_t)ctx->hdr.det_h, (int64_t)ctx->hdr.det_w}};
    if (!doc_maybe_set_shape(ctx->det_engine, ctx->det_ctx, ctx->det_in_name, det_in_dims)) {
        return -6;
    }

    if (ctx->det_in_fp16) {
        size_t n = 3u * det_hw;
        k_doc_f32_to_f16<<<(int)((n + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->d_det_in, ctx->d_det_in_f16, n);
        ctx->det_ctx->setTensorAddress(ctx->det_in_name, ctx->d_det_in_f16);
    } else {
        ctx->det_ctx->setTensorAddress(ctx->det_in_name, ctx->d_det_in);
    }

    size_t det_out_elems = (size_t)ctx->hdr.max_det_boxes * 6u;
    if (ctx->det_out_fp16) {
        ctx->det_ctx->setTensorAddress(ctx->det_out_name, ctx->d_det_out_f16);
    } else {
        ctx->det_ctx->setTensorAddress(ctx->det_out_name, ctx->d_det_out);
    }

    if (!ctx->det_ctx->enqueueV3(ctx->stream)) return -7;

    if (ctx->det_out_fp16) {
        k_doc_f16_to_f32<<<(int)((det_out_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_det_out_f16, ctx->d_det_out, det_out_elems
        );
    }

    if (cudaMemcpyAsync(
            ctx->h_det_out, ctx->d_det_out, det_out_elems * sizeof(float),
            cudaMemcpyDeviceToHost, ctx->stream
        ) != cudaSuccess) {
        return -8;
    }
    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -9;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_DOC_ERR_PREEMPTED;
    }

    /* 3. Filter, clamp, and sort detected layout boxes in reading order */
    std::vector<AwdcRegion> dets;
    dets.reserve(ctx->hdr.max_det_boxes);
    float thresh = (conf_thresh > 0.0f) ? conf_thresh : 0.5f;

    for (uint32_t i = 0; i < ctx->hdr.max_det_boxes; i++) {
        const float *row = ctx->h_det_out + (size_t)i * 6u;
        float bx1 = row[0];
        float by1 = row[1];
        float bx2 = row[2];
        float by2 = row[3];
        float score = row[4];
        float cls_f = row[5];

        if (!(score == score) || score < thresh) continue;
        if (score > 1.0f) score = 1.0f;

        /* Normalize vs pixel coordinate detection */
        if (bx2 <= 1.5f && by2 <= 1.5f) {
            bx1 *= (float)img_w;
            bx2 *= (float)img_w;
            by1 *= (float)img_h;
            by2 *= (float)img_h;
        } else {
            bx1 *= (float)img_w / (float)ctx->hdr.det_w;
            bx2 *= (float)img_w / (float)ctx->hdr.det_w;
            by1 *= (float)img_h / (float)ctx->hdr.det_h;
            by2 *= (float)img_h / (float)ctx->hdr.det_h;
        }

        bx1 = fminf(fmaxf(bx1, 0.0f), (float)img_w);
        by1 = fminf(fmaxf(by1, 0.0f), (float)img_h);
        bx2 = fminf(fmaxf(bx2, 0.0f), (float)img_w);
        by2 = fminf(fmaxf(by2, 0.0f), (float)img_h);
        if (bx2 - bx1 < 1.0f || by2 - by1 < 1.0f) continue;

        int32_t kind = (int32_t)lroundf(cls_f);
        if (kind < 0 || kind >= (int32_t)ctx->hdr.num_det_classes) {
            kind = AWDC_KIND_TEXT;
        }

        AwdcRegion r;
        memset(&r, 0, sizeof(r));
        r.kind = kind;
        r.x1 = bx1;
        r.y1 = by1;
        r.x2 = bx2;
        r.y2 = by2;
        r.confidence = score;
        dets.push_back(r);
    }

    float row_tol = fmaxf(8.0f, (float)img_h * 0.015f);
    std::sort(dets.begin(), dets.end(), [row_tol](const AwdcRegion &a, const AwdcRegion &b) {
        if (fabsf(a.y1 - b.y1) > row_tol) return a.y1 < b.y1;
        if (a.x1 != b.x1) return a.x1 < b.x1;
        return a.kind < b.kind;
    });

    int count = ((int)dets.size() < max_regions) ? (int)dets.size() : max_regions;

    /* 4. Per-region crop -> CUDA normalize -> TRT text_rec -> pure C CTC greedy decode */
    size_t rec_hw = (size_t)ctx->hdr.rec_w * (size_t)ctx->hdr.rec_h;
    size_t rec_out_elems = (size_t)ctx->hdr.rec_seq_len * (size_t)ctx->hdr.rec_vocab_size;
    nvinfer1::Dims rec_in_dims{4, {1, 3, (int64_t)ctx->hdr.rec_h, (int64_t)ctx->hdr.rec_w}};
    if (!doc_maybe_set_shape(ctx->rec_engine, ctx->rec_ctx, ctx->rec_in_name, rec_in_dims)) {
        return -10;
    }

    for (int i = 0; i < count; i++) {
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_DOC_ERR_PREEMPTED;
        }

        AwdcRegion &r = dets[(size_t)i];
        if (r.kind == AWDC_KIND_FIGURE) {
            r.text[0] = '\0';
            out_regions[i] = r;
            continue;
        }

        k_doc_rgb8_resize_normalize_nchw<<<(int)((rec_hw + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_src_rgb,
            ctx->d_rec_in,
            img_w,
            img_h,
            r.x1,
            r.y1,
            r.x2,
            r.y2,
            (int)ctx->hdr.rec_w,
            (int)ctx->hdr.rec_h,
            m0, m1, m2, inv_s0, inv_s1, inv_s2
        );

        if (ctx->rec_in_fp16) {
            size_t n = 3u * rec_hw;
            k_doc_f32_to_f16<<<(int)((n + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->d_rec_in, ctx->d_rec_in_f16, n);
            ctx->rec_ctx->setTensorAddress(ctx->rec_in_name, ctx->d_rec_in_f16);
        } else {
            ctx->rec_ctx->setTensorAddress(ctx->rec_in_name, ctx->d_rec_in);
        }

        if (ctx->rec_out_fp16) {
            ctx->rec_ctx->setTensorAddress(ctx->rec_out_name, ctx->d_rec_out_f16);
        } else {
            ctx->rec_ctx->setTensorAddress(ctx->rec_out_name, ctx->d_rec_out);
        }

        if (!ctx->rec_ctx->enqueueV3(ctx->stream)) return -11;

        if (ctx->rec_out_fp16) {
            k_doc_f16_to_f32<<<(int)((rec_out_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_rec_out_f16, ctx->d_rec_out, rec_out_elems
            );
        }

        if (cudaMemcpyAsync(
                ctx->h_rec_out, ctx->d_rec_out, rec_out_elems * sizeof(float),
                cudaMemcpyDeviceToHost, ctx->stream
            ) != cudaSuccess) {
            return -12;
        }
        cudaStreamSynchronize(ctx->stream);
        if (cudaGetLastError() != cudaSuccess) return -13;

        float ctc_conf = 0.0f;
        awzeal_doc_ctc_greedy_decode(
            ctx->h_rec_out,
            (int)ctx->hdr.rec_seq_len,
            (int)ctx->hdr.rec_vocab_size,
            0,
            ctx->charset_ptr,
            ctx->charset_len,
            r.text,
            sizeof(r.text),
            &ctc_conf
        );
        if (ctc_conf > 0.0f) {
            r.confidence = 0.5f * (r.confidence + ctc_conf);
        }
        out_regions[i] = r;

        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_DOC_ERR_PREEMPTED;
        }
    }

    *out_num_regions = count;
    return 0;
}

extern "C" void awzeal_doc_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    doc_free_gpu((DocCtx *)ctx_ptr);
}

extern "C" void awzeal_doc_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    DocCtx *ctx = (DocCtx *)ctx_ptr;
    doc_free_gpu(ctx);
    if (ctx->h_det_out) { free(ctx->h_det_out); ctx->h_det_out = nullptr; }
    if (ctx->h_rec_out) { free(ctx->h_rec_out); ctx->h_rec_out = nullptr; }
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
 * 5. Native TensorRT 10.13 Self-Test AWDC Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t doc_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void doc_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((doc_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(doc_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t doc_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_doc_build_selftest_plan(
    const char *out_path,
    int         det_h,
    int         det_w,
    int         rec_h,
    int         rec_w,
    int         max_det_boxes,
    int         rec_seq_len,
    int         rec_vocab_size,
    int         fp16
) {
    if (!out_path || det_h <= 0 || det_w <= 0 || rec_h <= 0 || rec_w <= 0 ||
        max_det_boxes < 8 || rec_seq_len < 16 || rec_vocab_size < 96) {
        return -1;
    }

    uint64_t rng_state = 20261204ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_doc_trt_logger);
    if (!builder) return -2;

    auto build_engine = [&](auto &&fn, std::vector<uint8_t> &out_bytes) -> int {
        nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
        if (!net) return -1;
        nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
        if (!cfg) { delete net; return -2; }
        cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 64ULL << 20);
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

    std::vector<uint8_t> det_blob, rec_blob;

    /* 1. layout_det engine: [1, 3, det_h, det_w] -> [1, max_det_boxes, 6] */
    const int det_ch = 8;
    std::vector<float> det_conv_w((size_t)det_ch * 3u * 9u);
    std::vector<float> det_conv_b((size_t)det_ch, 0.05f);
    std::vector<float> det_proj_w((size_t)det_ch * (size_t)max_det_boxes * 6u);
    std::vector<float> det_base((size_t)max_det_boxes * 6u, 0.0f);

    doc_fill_normal(det_conv_w, 0.04f, &rng_state);
    doc_fill_normal(det_proj_w, 0.004f, &rng_state);
    /* Zero out projection on class_id column (col 5) so class indices stay exact */
    for (int c = 0; c < det_ch; c++) {
        for (int b = 0; b < max_det_boxes; b++) {
            det_proj_w[(size_t)c * (size_t)(max_det_boxes * 6) + (size_t)(b * 6 + 5)] = 0.0f;
        }
    }

    /* Seed 8 structured document layout boxes (title, text, table, 4 table_cells, formula) */
    const float templates[8][6] = {
        {0.08f, 0.04f, 0.92f, 0.14f, 0.96f, (float)AWDC_KIND_TITLE},
        {0.08f, 0.18f, 0.92f, 0.34f, 0.93f, (float)AWDC_KIND_TEXT},
        {0.08f, 0.38f, 0.92f, 0.68f, 0.95f, (float)AWDC_KIND_TABLE},
        {0.08f, 0.38f, 0.50f, 0.52f, 0.92f, (float)AWDC_KIND_TABLE_CELL},
        {0.50f, 0.38f, 0.92f, 0.52f, 0.92f, (float)AWDC_KIND_TABLE_CELL},
        {0.08f, 0.52f, 0.50f, 0.68f, 0.91f, (float)AWDC_KIND_TABLE_CELL},
        {0.50f, 0.52f, 0.92f, 0.68f, 0.91f, (float)AWDC_KIND_TABLE_CELL},
        {0.15f, 0.74f, 0.85f, 0.86f, 0.94f, (float)AWDC_KIND_FORMULA},
    };
    for (int i = 0; i < 8; i++) {
        for (int j = 0; j < 6; j++) {
            det_base[(size_t)i * 6u + (size_t)j] = templates[i][j];
        }
    }
    for (int i = 8; i < max_det_boxes; i++) {
        det_base[(size_t)i * 6u + 4u] = 0.05f; /* below default conf_thresh=0.5 */
    }

    int rc = build_engine([&](nvinfer1::IBuilder *, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *) {
        auto *img = net->addInput("image", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, 3, det_h, det_w}});
        auto *conv = net->addConvolutionNd(
            *img, det_ch, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, det_conv_w.data(), (int64_t)det_conv_w.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, det_conv_b.data(), (int64_t)det_conv_b.size()}
        );
        conv->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        auto *relu = net->addActivation(*conv->getOutput(0), nvinfer1::ActivationType::kRELU);
        auto *gap = net->addReduce(*relu->getOutput(0), nvinfer1::ReduceOperation::kAVG, (1u << 2) | (1u << 3), false);
        auto *wproj = net->addConstant(
            nvinfer1::Dims{2, {det_ch, max_det_boxes * 6}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, det_proj_w.data(), (int64_t)det_proj_w.size()}
        );
        auto *mm = net->addMatrixMultiply(
            *gap->getOutput(0), nvinfer1::MatrixOperation::kNONE,
            *wproj->getOutput(0), nvinfer1::MatrixOperation::kNONE
        );
        auto *shuf = net->addShuffle(*mm->getOutput(0));
        shuf->setReshapeDimensions(nvinfer1::Dims{3, {1, max_det_boxes, 6}});
        auto *cbase = net->addConstant(
            nvinfer1::Dims{3, {1, max_det_boxes, 6}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, det_base.data(), (int64_t)det_base.size()}
        );
        auto *out = net->addElementWise(*shuf->getOutput(0), *cbase->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
        out->getOutput(0)->setName("detections");
        net->markOutput(*out->getOutput(0));
    }, det_blob);
    if (rc != 0) { delete builder; return -3; }

    /* 2. text_rec engine: [1, 3, rec_h, rec_w] -> [1, rec_seq_len, rec_vocab_size] */
    const int rec_ch = 8;
    std::vector<float> rec_conv_w((size_t)rec_ch * 3u * 9u);
    std::vector<float> rec_conv_b((size_t)rec_ch, 0.05f);
    std::vector<float> rec_proj_w((size_t)rec_ch * (size_t)rec_vocab_size);
    std::vector<float> rec_base((size_t)rec_seq_len * (size_t)rec_vocab_size, -1.0f);

    doc_fill_normal(rec_conv_w, 0.04f, &rng_state);
    doc_fill_normal(rec_proj_w, 0.06f, &rng_state);

    /* Default blank logit = +0.5f; spell "AWDC-OCR" across timesteps with blanks */
    for (int t = 0; t < rec_seq_len; t++) {
        rec_base[(size_t)t * (size_t)rec_vocab_size + 0u] = 0.5f;
    }
    const char *sample_str = "AWDC-OCR";
    int slen = (int)strlen(sample_str);
    for (int i = 0; i < slen && (i * 2 + 1) < rec_seq_len; i++) {
        int vid = (int)(sample_str[i] - 0x20) + 1;
        if (vid > 0 && vid < rec_vocab_size) {
            rec_base[(size_t)(i * 2 + 1) * (size_t)rec_vocab_size + (size_t)vid] = 5.0f;
        }
    }

    rc = build_engine([&](nvinfer1::IBuilder *, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *) {
        auto *crop = net->addInput("crop", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, 3, rec_h, rec_w}});
        auto *conv = net->addConvolutionNd(
            *crop, rec_ch, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rec_conv_w.data(), (int64_t)rec_conv_w.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rec_conv_b.data(), (int64_t)rec_conv_b.size()}
        );
        conv->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        auto *relu = net->addActivation(*conv->getOutput(0), nvinfer1::ActivationType::kRELU);
        /* Average over height H (axis 2), keeping dims -> [1, rec_ch, 1, rec_w] */
        auto *hpool = net->addReduce(*relu->getOutput(0), nvinfer1::ReduceOperation::kAVG, 1u << 2, true);
        auto *rsz = net->addResize(*hpool->getOutput(0));
        rsz->setResizeMode(nvinfer1::InterpolationMode::kLINEAR);
        rsz->setOutputDimensions(nvinfer1::Dims{4, {1, rec_ch, 1, rec_seq_len}});

        /* Reshape [1, rec_ch, 1, rec_seq_len] -> [1, rec_ch, rec_seq_len] -> transpose [1, rec_seq_len, rec_ch] */
        auto *shuf1 = net->addShuffle(*rsz->getOutput(0));
        shuf1->setReshapeDimensions(nvinfer1::Dims{3, {1, rec_ch, rec_seq_len}});
        shuf1->setSecondTranspose(nvinfer1::Permutation{0, 2, 1});

        auto *wproj = net->addConstant(
            nvinfer1::Dims{3, {1, rec_ch, rec_vocab_size}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rec_proj_w.data(), (int64_t)rec_proj_w.size()}
        );
        auto *mm = net->addMatrixMultiply(
            *shuf1->getOutput(0), nvinfer1::MatrixOperation::kNONE,
            *wproj->getOutput(0), nvinfer1::MatrixOperation::kNONE
        );
        auto *cbase = net->addConstant(
            nvinfer1::Dims{3, {1, rec_seq_len, rec_vocab_size}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, rec_base.data(), (int64_t)rec_base.size()}
        );
        auto *out = net->addElementWise(*mm->getOutput(0), *cbase->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
        out->getOutput(0)->setName("logits");
        net->markOutput(*out->getOutput(0));
    }, rec_blob);
    delete builder;
    if (rc != 0) return -4;

    /* Pack AWDC v1 bundle */
    size_t cur = sizeof(AwdcHeaderV1);
    size_t det_off = doc_align128(cur);
    cur = det_off + det_blob.size();
    size_t rec_off = doc_align128(cur);
    size_t total_sz = rec_off + rec_blob.size();

    AwdcHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = AWDC_MAGIC;
    hdr.version = AWDC_VERSION;
    hdr.layout_det_offset = det_off;
    hdr.layout_det_size = det_blob.size();
    hdr.text_rec_offset = rec_off;
    hdr.text_rec_size = rec_blob.size();
    hdr.charset_offset = 0;
    hdr.charset_size = 0;
    hdr.det_h = (uint32_t)det_h;
    hdr.det_w = (uint32_t)det_w;
    hdr.rec_h = (uint32_t)rec_h;
    hdr.rec_w = (uint32_t)rec_w;
    hdr.num_det_classes = 6;
    hdr.max_det_boxes = (uint32_t)max_det_boxes;
    hdr.rec_seq_len = (uint32_t)rec_seq_len;
    hdr.rec_vocab_size = (uint32_t)rec_vocab_size;
    hdr.norm_mean[0] = 0.485f;
    hdr.norm_mean[1] = 0.456f;
    hdr.norm_mean[2] = 0.406f;
    hdr.norm_std[0]  = 0.229f;
    hdr.norm_std[1]  = 0.224f;
    hdr.norm_std[2]  = 0.225f;

    std::string tmp_path = std::string(out_path) + ".tmp";
    FILE *fp = fopen(tmp_path.c_str(), "wb");
    if (!fp) return -5;
    std::vector<uint8_t> zeros(128, 0);
    if (fwrite(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); unlink(tmp_path.c_str()); return -6; }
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
    if (write_seg(det_off, det_blob) != 0 ||
        write_seg(rec_off, rec_blob) != 0 ||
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
