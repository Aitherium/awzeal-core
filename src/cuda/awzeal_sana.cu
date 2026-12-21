/* awzeal_sana.cu -- Plane 1 Native TensorRT 10.13 + CUDA SANA-Sprint 0.6B
 * Linear DiT + DC-AE 32x Image Generation Kernel
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap + pure C PNG encoder.
 *   - Zero PyTorch, zero onnxruntime, zero PIL, zero external compression libs.
 *
 * Single bundled `.plan` file ("AWSA" v1):
 *   128-byte header (magic="AWSA", version=1, 3 engine offset/size pairs,
 *                    latent/image/cond geometry, TrigFlow sigma_data, DC-AE scale)
 *   + Engine 0: text_enc  (optional: token_ids -> cond [1, L, D])
 *   + Engine 1: dit_step  (2-step TrigFlow/sCM Linear DiT on [1, C, H, W])
 *   + Engine 2: dcae_dec  (DC-AE 32x decoder -> [1, 3, H*S, W*S] RGB in [-1, 1])
 *
 * Pipeline in VRAM (ZERO host round-trips between DiT steps & DC-AE):
 *   1. (Optional) TRT text_enc -> d_cond [1, L, D]
 *   2. CUDA k_sana_init_noise -> d_x [1, C, H, W]
 *   3. Loop k = 0 .. steps-1:
 *        - Check atomic P0 preempt_flag -> abort cleanly (-100)
 *        - TRT dit_step(d_x, d_t, d_cond[, d_cfg]) -> d_pred
 *        - CUDA k_sana_trigflow_step -> in-place update d_x
 *        - Sync & check atomic P0 preempt_flag (~80ms step granularity)
 *   4. TRT dcae_dec(d_x) -> d_rgb_nchw [1, 3, img_h, img_w]
 *   5. CUDA k_sana_nchw_to_rgb8 -> d_rgb8 [img_h, img_w, 3]
 *   6. D2H copy d_rgb8 -> out_rgb_buf (and optional pure-C PNG encode)
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/usr/include/x86_64-linux-gnu \
 *     src/cuda/awzeal_sana.cu -lnvinfer \
 *     -o build/libawzeal_sana.so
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

#define AWSA_MAGIC 0x41535741u /* "AWSA" little-endian */
#define AWSA_VERSION 1u
#define AWLR_MAGIC 0x524C5741u /* "AWLR" little-endian */
#define AWLR_VERSION 1u
#define AWLR_DTYPE_FP32 0u
#define AWLR_DTYPE_FP16 1u
#define AWZEAL_SANA_ERR_PREEMPTED (-100)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & AWSA v1 Bundle Header
 * ============================================================================ */

class AwzealSanaTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_sana TRT ERR] %s\n", msg);
        }
    }
};

static AwzealSanaTrtLogger g_sana_trt_logger;

struct AwsaHeaderV1 {
    uint32_t magic;
    uint32_t version;
    uint64_t text_enc_offset;
    uint64_t text_enc_size;
    uint64_t dit_offset;
    uint64_t dit_size;
    uint64_t dcae_offset;
    uint64_t dcae_size;
    uint32_t latent_channels;
    uint32_t latent_h;
    uint32_t latent_w;
    uint32_t vae_scale;
    uint32_t cond_dim;
    uint32_t max_cond_len;
    float    sigma_data;
    float    vae_scaling_factor;
    uint8_t  reserved[40];
};

static_assert(sizeof(AwsaHeaderV1) == 128, "AwsaHeaderV1 must be 128 bytes");

struct AwlrHeaderV1 {
    uint32_t magic;         /* 0x524C5741 ("AWLR") */
    uint32_t version;       /* 1 */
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
    uint32_t dtype;         /* 0 = FP32, 1 = FP16 */
    uint32_t rows;
    uint32_t cols;
    uint32_t rank;          /* 0 = dense delta [rows, cols]; >0 = A[rank, cols] + B[rows, rank] */
    float    alpha;         /* <= 0 -> header default_alpha */
    uint64_t data_offset;
    uint64_t data_bytes;
};

static_assert(sizeof(AwlrEntryHeaderV1) == 40, "AwlrEntryHeaderV1 must be 40 bytes");

struct BaseWeight {
    nvinfer1::DataType dtype;
    int64_t            count;
    int                has_exact_base;
    std::vector<float> base_f32;
};

struct SanaRefitState {
    nvinfer1::IRefitter *refitter = nullptr;
    std::unordered_map<std::string, BaseWeight> base_weights;
    std::unordered_map<std::string, std::vector<uint8_t>> active_buffers;
    int lora_dirty = 0;
    int any_missing_exact_base = 0;

    ~SanaRefitState() {
        if (refitter) {
            delete refitter;
            refitter = nullptr;
        }
    }
};

struct SanaCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwsaHeaderV1 hdr;

    int                          loaded;
    int                          has_text_enc;
    int                          dit_has_cfg;
    int                          dit_has_mask;
    int                          dit_is_fp16;
    int                          dit_is_sana_sprint;
    int                          dit_refittable;
    int                          dcae_is_fp16;
    int                          text_enc_int64;
    SanaRefitState              *refit;
    const char                  *dit_x_name;
    const char                  *dit_t_name;
    const char                  *dit_cond_name;
    const char                  *dit_cfg_name;
    const char                  *dit_mask_name;
    const char                  *dit_out_name;
    const char                  *dcae_in_name;
    const char                  *dcae_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *text_engine;
    nvinfer1::IExecutionContext *text_ctx;
    nvinfer1::ICudaEngine       *dit_engine;
    nvinfer1::IExecutionContext *dit_ctx;
    nvinfer1::ICudaEngine       *dcae_engine;
    nvinfer1::IExecutionContext *dcae_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Derived geometry */
    int img_h;
    int img_w;
    size_t latent_elems;
    size_t rgb_elems;

    /* GPU scratch buffers */
    void    *d_token_ids;    /* int32 or int64 [1, max_cond_len] */
    float   *d_cond;         /* [1, max_cond_len, cond_dim] */
    __half  *d_cond_f16;     /* [1, max_cond_len, cond_dim] */
    int64_t *d_cond_mask;    /* [1, max_cond_len] */
    float   *d_x;            /* [1, C, H, W] */
    float   *d_x_in_f32;     /* [1, C, H, W] */
    __half  *d_x_in_f16;     /* [1, C, H, W] */
    float   *d_pred;         /* [1, C, H, W] */
    __half  *d_pred_f16;     /* [1, C, H, W] */
    float   *d_t;            /* [1] */
    __half  *d_t_f16;        /* [1] */
    float   *d_cfg;          /* [1] */
    __half  *d_cfg_f16;      /* [1] */
    float   *d_rgb_nchw;     /* [1, 3, img_h, img_w] */
    __half  *d_rgb_nchw_f16; /* [1, 3, img_h, img_w] */
    uint8_t *d_rgb8;         /* [img_h, img_w, 3] */
};

/* ============================================================================
 * 1. CUDA Kernels (Deterministic Noise, TrigFlow/sCM Step, NCHW->RGB8)
 * ============================================================================ */

__device__ __forceinline__ uint64_t sana_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__global__ void k_sana_init_noise(float *d_x, size_t n, uint64_t seed, float sigma_data) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t pair_idx = idx * 2u;
    if (pair_idx >= n) return;

    uint64_t s0 = sana_splitmix64(seed ^ (idx * 0x9e3779b97f4a7c15ULL + 1ULL));
    uint64_t s1 = sana_splitmix64(s0 + 0xbf58476d1ce4e5b9ULL);

    /* Uniform (0, 1] for Box-Muller */
    float u1 = ((float)((s0 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    float u2 = ((float)((s1 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
    float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))) * sigma_data;
    float theta = 2.0f * (float)M_PI * u2;

    d_x[pair_idx] = r * cosf(theta);
    if (pair_idx + 1u < n) {
        d_x[pair_idx + 1u] = r * sinf(theta);
    }
}

/* SANA-Sprint sCM / TrigFlow deterministic Euler update in-VRAM:
 *   x0 = cos(t) * x_t - sin(t) * sigma_data * F_theta
 *   if final: x_out = x0 / vae_scaling_factor
 *   else:     eps = sin(t) * x_t + cos(t) * sigma_data * F_theta
 *             x_out = cos(t_next) * x0 + sin(t_next) * eps
 */
__global__ void k_sana_trigflow_step(
    float       *d_x,
    const float *d_pred,
    float        cos_t,
    float        sin_t,
    float        cos_next,
    float        sin_next,
    float        sigma_data,
    float        inv_vae_scale,
    int          is_final,
    size_t       n
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;

    float x = d_x[i];
    float f = d_pred[i] * sigma_data;
    float x0 = cos_t * x - sin_t * f;
    if (is_final) {
        d_x[i] = x0 * inv_vae_scale;
    } else {
        float eps = sin_t * x + cos_t * f;
        d_x[i] = cos_next * x0 + sin_next * eps;
    }
}

__global__ void k_sana_nchw_to_rgb8(
    const float *d_nchw,
    uint8_t     *d_rgb8,
    int          img_h,
    int          img_w
) {
    size_t px = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)img_h * (size_t)img_w;
    if (px >= hw) return;

    float r = d_nchw[px];
    float g = d_nchw[hw + px];
    float b = d_nchw[2u * hw + px];

    auto to_u8 = [](float v) -> uint8_t {
        float s = (v * 0.5f + 0.5f) * 255.0f;
        if (!(s == s)) return 0; /* NaN guard */
        if (s <= 0.0f) return 0;
        if (s >= 255.0f) return 255;
        return (uint8_t)(s + 0.5f);
    };

    size_t out_off = px * 3u;
    d_rgb8[out_off + 0u] = to_u8(r);
    d_rgb8[out_off + 1u] = to_u8(g);
    d_rgb8[out_off + 2u] = to_u8(b);
}

__global__ void k_f32_to_f16(const float *src, __half *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_f16_to_f32(const __half *src, float *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

__global__ void k_bf16_to_f32(const __nv_bfloat16 *src, float *dst, size_t n) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i < n) dst[i] = __bfloat162float(src[i]);
}

__global__ void k_sana_prep_model_input_f16(
    const float *d_x,
    float       *d_x_in_f32,
    __half      *d_x_in_f16,
    float        inv_sigma_data,
    float        denom,
    size_t       n
) {
    size_t i = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (i >= n) return;
    float v = d_x[i] * inv_sigma_data * denom;
    d_x_in_f32[i] = v;
    d_x_in_f16[i] = __float2half(v);
}

/* Exact SanaSprintPipeline + SCMScheduler TrigFlow step (FP32 state, FP16 DiT/VAE I/O):
 *   c1 = 1 - 2 * scm_t
 *   c2 = 1 - 2 * scm_t + 2 * scm_t^2
 *   noise_pred = ((c1 * lat_in + c2 * raw_pred) / denom) * sigma_data
 *   pred_x0    = cos(s) * latents - sin(s) * noise_pred
 *   if final:  vae_in = (pred_x0 / sigma_data) / vae_scaling_factor
 *   else:      latents = cos(t_next) * pred_x0 + sin(t_next) * (z * sigma_data)
 */
__global__ void k_sana_scm_step_f16(
    float        *d_x,
    const float  *d_x_in_f32,
    const __half *d_pred_f16,
    __half       *d_vae_in_f16,
    float         cos_s,
    float         sin_s,
    float         cos_next,
    float         sin_next,
    float         scm_t,
    float         inv_denom,
    float         sigma_data,
    float         inv_sigma_data,
    float         inv_vae_scale,
    uint64_t      noise_seed,
    int           is_final,
    size_t        n
) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t p0 = idx * 2u;
    if (p0 >= n) return;

    float c1 = 1.0f - 2.0f * scm_t;
    float c2 = c1 + 2.0f * scm_t * scm_t;

    float z0 = 0.0f, z1 = 0.0f;
    if (!is_final) {
        uint64_t s0 = sana_splitmix64(noise_seed ^ (idx * 0x9e3779b97f4a7c15ULL + 1ULL));
        uint64_t s1 = sana_splitmix64(s0 + 0xbf58476d1ce4e5b9ULL);
        float u1 = ((float)((s0 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
        float u2 = ((float)((s1 >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f);
        float r = sqrtf(-2.0f * logf(fmaxf(u1, 1e-7f))) * sigma_data;
        float theta = 2.0f * (float)M_PI * u2;
        z0 = r * cosf(theta);
        z1 = r * sinf(theta);
    }

    auto step_one = [&](size_t i, float z) {
        float x = d_x[i];
        float lat_in = d_x_in_f32[i];
        float raw_pred = __half2float(d_pred_f16[i]);
        float noise_pred = ((c1 * lat_in + c2 * raw_pred) * inv_denom) * sigma_data;
        float pred_x0 = cos_s * x - sin_s * noise_pred;
        if (is_final) {
            float vae_in = (pred_x0 * inv_sigma_data) * inv_vae_scale;
            d_x[i] = vae_in;
            d_vae_in_f16[i] = __float2half(vae_in);
        } else {
            d_x[i] = cos_next * pred_x0 + sin_next * z;
        }
    };

    step_one(p0, z0);
    if (p0 + 1u < n) {
        step_one(p0 + 1u, z1);
    }
}

__global__ void k_sana_nchw_f16_to_rgb8(
    const __half *d_nchw,
    uint8_t      *d_rgb8,
    int           img_h,
    int           img_w
) {
    size_t px = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    size_t hw = (size_t)img_h * (size_t)img_w;
    if (px >= hw) return;

    float r = __half2float(d_nchw[px]);
    float g = __half2float(d_nchw[hw + px]);
    float b = __half2float(d_nchw[2u * hw + px]);

    auto to_u8 = [](float v) -> uint8_t {
        float s = (v * 0.5f + 0.5f) * 255.0f;
        if (!(s == s)) return 0;
        if (s <= 0.0f) return 0;
        if (s >= 255.0f) return 255;
        return (uint8_t)(s + 0.5f);
    };

    size_t out_off = px * 3u;
    d_rgb8[out_off + 0u] = to_u8(r);
    d_rgb8[out_off + 1u] = to_u8(g);
    d_rgb8[out_off + 2u] = to_u8(b);
}

/* ============================================================================
 * 2. Pure C PNG Encoder (Zero External Deps — RFC 1950/1951 Stored DEFLATE)
 * ============================================================================ */

static void png_write_be32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)((v >> 24) & 0xFFu);
    dst[1] = (uint8_t)((v >> 16) & 0xFFu);
    dst[2] = (uint8_t)((v >> 8) & 0xFFu);
    dst[3] = (uint8_t)(v & 0xFFu);
}

static uint32_t png_crc32(const uint8_t *data, size_t len) {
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

static int png_append_chunk(
    uint8_t       *out,
    size_t         cap,
    size_t        *pos,
    const char     type[4],
    const uint8_t *payload,
    size_t         plen
) {
    if (*pos + 12u + plen > cap) return -1;
    uint8_t *p = out + *pos;
    png_write_be32(p, (uint32_t)plen);
    memcpy(p + 4, type, 4);
    if (plen > 0 && payload) memcpy(p + 8, payload, plen);
    uint32_t crc = png_crc32(p + 4, 4u + plen);
    png_write_be32(p + 8 + plen, crc);
    *pos += 12u + plen;
    return 0;
}

extern "C" int awzeal_sana_encode_png(
    const uint8_t *rgb,
    int            width,
    int            height,
    uint8_t       *out_png,
    size_t         out_cap,
    size_t        *out_len
) {
    if (!rgb || width <= 0 || height <= 0 || !out_png || !out_len) return -1;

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
    png_write_be32(ihdr + 0, (uint32_t)width);
    png_write_be32(ihdr + 4, (uint32_t)height);
    ihdr[8] = 8;
    ihdr[9] = 2;
    ihdr[10] = 0;
    ihdr[11] = 0;
    ihdr[12] = 0;
    if (png_append_chunk(out_png, out_cap, &pos, "IHDR", ihdr, 13) != 0) return -3;

    /* IDAT: build zlib stream directly in-place inside out_png */
    uint8_t *idat_hdr = out_png + pos;
    png_write_be32(idat_hdr, (uint32_t)zlib_len);
    memcpy(idat_hdr + 4, "IDAT", 4);
    uint8_t *z = idat_hdr + 8;
    size_t zp = 0;

    /* Zlib header: CMF=0x78 (deflate, 32K window), FLG=0x01 (check bits valid) */
    z[zp++] = 0x78;
    z[zp++] = 0x01;

    uint32_t s1 = 1u;
    uint32_t s2 = 0u;
    const uint32_t MOD_ADLER = 65521u;

    size_t raw_emitted = 0;
    int cur_y = 0;
    size_t cur_col = 0; /* 0 = filter byte, 1..row_bytes = RGB bytes */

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
                s1 = (s1 + 0u) % MOD_ADLER;
                s2 = (s2 + s1) % MOD_ADLER;
                cur_col = 1;
                left--;
                raw_emitted++;
            } else {
                size_t row_rem = (row_bytes + 1u) - cur_col;
                size_t take = (left < row_rem) ? left : row_rem;
                const uint8_t *src = rgb + (size_t)cur_y * row_bytes + (cur_col - 1u);
                memcpy(z + zp, src, take);
                for (size_t k = 0; k < take; k++) {
                    s1 += src[k];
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
    png_write_be32(z + zp, adler);
    zp += 4;

    uint32_t idat_crc = png_crc32(idat_hdr + 4, 4u + zp);
    png_write_be32(idat_hdr + 8 + zp, idat_crc);
    pos += 12u + zp;

    if (png_append_chunk(out_png, out_cap, &pos, "IEND", nullptr, 0) != 0) return -4;

    *out_len = pos;
    return 0;
}

/* ============================================================================
 * 3. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int sana_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static int sana_maybe_set_shape(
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

static void sana_free_gpu(SanaCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_token_ids)    { cudaFree(ctx->d_token_ids);    ctx->d_token_ids = nullptr; }
    if (ctx->d_cond)         { cudaFree(ctx->d_cond);         ctx->d_cond = nullptr; }
    if (ctx->d_cond_f16)     { cudaFree(ctx->d_cond_f16);     ctx->d_cond_f16 = nullptr; }
    if (ctx->d_cond_mask)    { cudaFree(ctx->d_cond_mask);    ctx->d_cond_mask = nullptr; }
    if (ctx->d_x)            { cudaFree(ctx->d_x);            ctx->d_x = nullptr; }
    if (ctx->d_x_in_f32)     { cudaFree(ctx->d_x_in_f32);     ctx->d_x_in_f32 = nullptr; }
    if (ctx->d_x_in_f16)     { cudaFree(ctx->d_x_in_f16);     ctx->d_x_in_f16 = nullptr; }
    if (ctx->d_pred)         { cudaFree(ctx->d_pred);         ctx->d_pred = nullptr; }
    if (ctx->d_pred_f16)     { cudaFree(ctx->d_pred_f16);     ctx->d_pred_f16 = nullptr; }
    if (ctx->d_t)            { cudaFree(ctx->d_t);            ctx->d_t = nullptr; }
    if (ctx->d_t_f16)        { cudaFree(ctx->d_t_f16);        ctx->d_t_f16 = nullptr; }
    if (ctx->d_cfg)          { cudaFree(ctx->d_cfg);          ctx->d_cfg = nullptr; }
    if (ctx->d_cfg_f16)      { cudaFree(ctx->d_cfg_f16);      ctx->d_cfg_f16 = nullptr; }
    if (ctx->d_rgb_nchw)     { cudaFree(ctx->d_rgb_nchw);     ctx->d_rgb_nchw = nullptr; }
    if (ctx->d_rgb_nchw_f16) { cudaFree(ctx->d_rgb_nchw_f16); ctx->d_rgb_nchw_f16 = nullptr; }
    if (ctx->d_rgb8)         { cudaFree(ctx->d_rgb8);         ctx->d_rgb8 = nullptr; }

    if (ctx->refit)          { delete ctx->refit;         ctx->refit = nullptr; }
    delete ctx->dcae_ctx;    ctx->dcae_ctx = nullptr;
    delete ctx->dcae_engine; ctx->dcae_engine = nullptr;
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

static int sana_load_gpu(SanaCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_sana_trt_logger);
    if (!ctx->runtime) {
        sana_free_gpu(ctx);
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
        if (!ctx->text_engine) { sana_free_gpu(ctx); return -5; }
        ctx->text_ctx = ctx->text_engine->createExecutionContext();
        if (!ctx->text_ctx) { sana_free_gpu(ctx); return -6; }
        ctx->has_text_enc = 1;
        if (sana_engine_has_tensor(ctx->text_engine, "input_ids")) {
            if (ctx->text_engine->getTensorDataType("input_ids") == nvinfer1::DataType::kINT64) {
                ctx->text_enc_int64 = 1;
            }
        }
    }

    /* Engine 1: dit_step (required) */
    ctx->dit_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.dit_offset, (size_t)ctx->hdr.dit_size
    );
    if (!ctx->dit_engine) { sana_free_gpu(ctx); return -7; }
    ctx->dit_ctx = ctx->dit_engine->createExecutionContext();
    if (!ctx->dit_ctx) { sana_free_gpu(ctx); return -8; }
    ctx->dit_refittable = ctx->dit_engine->isRefittable() ? 1 : 0;

    /* Detect real SANA-Sprint ONNX tensor names vs legacy self-test names */
    if (sana_engine_has_tensor(ctx->dit_engine, "hidden_states")) {
        ctx->dit_is_sana_sprint = 1;
        ctx->dit_x_name    = "hidden_states";
        ctx->dit_t_name    = "timestep";
        ctx->dit_cond_name = "encoder_hidden_states";
        ctx->dit_cfg_name  = sana_engine_has_tensor(ctx->dit_engine, "guidance") ? "guidance" : nullptr;
        ctx->dit_mask_name = sana_engine_has_tensor(ctx->dit_engine, "encoder_attention_mask") ? "encoder_attention_mask" : nullptr;
        ctx->dit_out_name  = "velocity";
    } else {
        ctx->dit_is_sana_sprint = 0;
        ctx->dit_x_name    = "x";
        ctx->dit_t_name    = "t";
        ctx->dit_cond_name = "cond";
        ctx->dit_cfg_name  = sana_engine_has_tensor(ctx->dit_engine, "cfg") ? "cfg" : nullptr;
        ctx->dit_mask_name = nullptr;
        ctx->dit_out_name  = "pred";
    }
    ctx->dit_has_cfg  = (ctx->dit_cfg_name != nullptr) ? 1 : 0;
    ctx->dit_has_mask = (ctx->dit_mask_name != nullptr) ? 1 : 0;
    ctx->dit_is_fp16  = (ctx->dit_engine->getTensorDataType(ctx->dit_x_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Engine 2: dcae_dec (required) */
    ctx->dcae_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.dcae_offset, (size_t)ctx->hdr.dcae_size
    );
    if (!ctx->dcae_engine) { sana_free_gpu(ctx); return -9; }
    ctx->dcae_ctx = ctx->dcae_engine->createExecutionContext();
    if (!ctx->dcae_ctx) { sana_free_gpu(ctx); return -10; }

    if (sana_engine_has_tensor(ctx->dcae_engine, "latents")) {
        ctx->dcae_in_name  = "latents";
        ctx->dcae_out_name = "image";
    } else {
        ctx->dcae_in_name  = "latent";
        ctx->dcae_out_name = "rgb";
    }
    ctx->dcae_is_fp16 = (ctx->dcae_engine->getTensorDataType(ctx->dcae_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t tok_bytes   = (size_t)ctx->hdr.max_cond_len * (ctx->text_enc_int64 ? sizeof(int64_t) : sizeof(int32_t));
    size_t cond_elems  = (size_t)ctx->hdr.max_cond_len * (size_t)ctx->hdr.cond_dim;
    size_t cond_bytes  = cond_elems * sizeof(float);
    size_t cond16_bytes = cond_elems * sizeof(__half);
    size_t mask_bytes  = (size_t)ctx->hdr.max_cond_len * sizeof(int64_t);
    size_t lat_bytes   = ctx->latent_elems * sizeof(float);
    size_t lat16_bytes = ctx->latent_elems * sizeof(__half);
    size_t nchw_bytes  = ctx->rgb_elems * (ctx->dcae_is_fp16 ? sizeof(__half) : sizeof(float));
    size_t rgb8_bytes  = ctx->rgb_elems * sizeof(uint8_t);

    cudaError_t err = cudaSuccess;
    if (ctx->has_text_enc) {
        err = cudaMalloc(&ctx->d_token_ids, tok_bytes);
        if (err != cudaSuccess) { sana_free_gpu(ctx); return -11; }
    }
    if (cudaMalloc(&ctx->d_cond, cond_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_x, lat_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_pred, lat_bytes) != cudaSuccess ||
        cudaMalloc(&ctx->d_t, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_cfg, sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_rgb8, rgb8_bytes) != cudaSuccess) {
        sana_free_gpu(ctx);
        return -12;
    }
    if (ctx->dcae_is_fp16) {
        if (cudaMalloc(&ctx->d_rgb_nchw_f16, nchw_bytes) != cudaSuccess) { sana_free_gpu(ctx); return -13; }
    } else {
        if (cudaMalloc(&ctx->d_rgb_nchw, nchw_bytes) != cudaSuccess) { sana_free_gpu(ctx); return -13; }
    }
    if (ctx->dit_is_fp16 || ctx->dit_is_sana_sprint) {
        if (cudaMalloc(&ctx->d_cond_f16, cond16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_x_in_f32, lat_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_x_in_f16, lat16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_pred_f16, lat16_bytes) != cudaSuccess ||
            cudaMalloc(&ctx->d_t_f16, sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&ctx->d_cfg_f16, sizeof(__half)) != cudaSuccess) {
            sana_free_gpu(ctx);
            return -14;
        }
    }
    if (ctx->dit_has_mask) {
        if (cudaMalloc(&ctx->d_cond_mask, mask_bytes) != cudaSuccess) { sana_free_gpu(ctx); return -15; }
    }

    ctx->scratch_vram_bytes = (ctx->has_text_enc ? tok_bytes : 0u)
                            + cond_bytes + 2u * lat_bytes + 2u * sizeof(float)
                            + nchw_bytes + rgb8_bytes
                            + ((ctx->dit_is_fp16 || ctx->dit_is_sana_sprint)
                                ? (cond16_bytes + lat_bytes + 2u * lat16_bytes + 2u * sizeof(__half)) : 0u)
                            + (ctx->dit_has_mask ? mask_bytes : 0u);

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->text_engine ? (size_t)ctx->text_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.text_enc_size : 0u)
               + (size_t)ctx->dit_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.dit_size
               + (size_t)ctx->dcae_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.dcae_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 4. Internal Diffusion + DC-AE Execution Core
 * ============================================================================ */

static int sana_run_dit_and_dcae(
    SanaCtx       *ctx,
    int            cond_len,
    const int64_t *cond_mask_host,
    int            steps,
    uint64_t       seed,
    float          cfg,
    volatile int  *preempt_flag,
    uint8_t       *out_rgb_buf,
    size_t        *out_len
) {
    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_SANA_ERR_PREEMPTED;
    }

    if (steps < 1) steps = 2;
    if (steps > 32) steps = 32;

    float sigma_data = (ctx->hdr.sigma_data > 0.0f) ? ctx->hdr.sigma_data : 0.5f;
    float inv_sigma_data = 1.0f / sigma_data;
    float vae_scale_f = (ctx->hdr.vae_scaling_factor > 0.0f) ? ctx->hdr.vae_scaling_factor : 0.41407f;
    float inv_vae_scale = 1.0f / vae_scale_f;

    /* 1. Deterministic Gaussian latent x_T ~ N(0, sigma_data^2 I) [1, C, H, W] */
    uint64_t rng_seed = seed ? seed : 0x5A4A535052494E54ULL;
    size_t n_pairs = (ctx->latent_elems + 1u) / 2u;
    k_sana_init_noise<<<(int)((n_pairs + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_x, ctx->latent_elems, rng_seed, sigma_data
    );

    /* 2. Prepare conditioning (FP16 cast + optional attention mask) */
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
        k_f32_to_f16<<<(int)((total_c + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_cond, ctx->d_cond_f16, total_c
        );
    }

    if (ctx->dit_has_mask) {
        int64_t *h_mask = (int64_t *)calloc((size_t)eff_cond_len, sizeof(int64_t));
        if (!h_mask) return -19;
        if (cond_mask_host) {
            int copy_n = (cond_len < eff_cond_len) ? cond_len : eff_cond_len;
            memcpy(h_mask, cond_mask_host, (size_t)copy_n * sizeof(int64_t));
        } else {
            int ones_n = (cond_len < eff_cond_len) ? cond_len : eff_cond_len;
            for (int i = 0; i < ones_n; i++) h_mask[i] = 1;
        }
        cudaError_t merr = cudaMemcpyAsync(
            ctx->d_cond_mask, h_mask, (size_t)eff_cond_len * sizeof(int64_t),
            cudaMemcpyHostToDevice, ctx->stream
        );
        cudaStreamSynchronize(ctx->stream);
        free(h_mask);
        if (merr != cudaSuccess) return -19;
    }

    /* 3. Bind DiT tensors */
    nvinfer1::Dims d_x_dims{4, {1, (int64_t)ctx->hdr.latent_channels, (int64_t)ctx->hdr.latent_h, (int64_t)ctx->hdr.latent_w}};
    nvinfer1::Dims d_t_dims{1, {1}};
    nvinfer1::Dims d_c_dims{3, {1, (int64_t)eff_cond_len, (int64_t)ctx->hdr.cond_dim}};
    nvinfer1::Dims d_m_dims{2, {1, (int64_t)eff_cond_len}};

    if (!sana_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_x_name, d_x_dims) ||
        !sana_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_t_name, d_t_dims) ||
        !sana_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_cond_name, d_c_dims)) {
        return -20;
    }

    if (ctx->dit_is_fp16) {
        ctx->dit_ctx->setTensorAddress(ctx->dit_x_name,    ctx->d_x_in_f16);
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
        if (!sana_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_cfg_name, d_t_dims)) return -21;
        if (ctx->dit_is_fp16) {
            /* SanaTransformer2DModel guidance_embeds_scale = 0.1 */
            float g_scaled = ctx->dit_is_sana_sprint ? (cfg * 0.1f) : cfg;
            __half g_h = __float2half(g_scaled);
            cudaMemcpy(ctx->d_cfg_f16, &g_h, sizeof(__half), cudaMemcpyHostToDevice);
            ctx->dit_ctx->setTensorAddress(ctx->dit_cfg_name, ctx->d_cfg_f16);
        } else {
            cudaMemcpy(ctx->d_cfg, &cfg, sizeof(float), cudaMemcpyHostToDevice);
            ctx->dit_ctx->setTensorAddress(ctx->dit_cfg_name, ctx->d_cfg);
        }
    }
    if (ctx->dit_has_mask) {
        if (!sana_maybe_set_shape(ctx->dit_engine, ctx->dit_ctx, ctx->dit_mask_name, d_m_dims)) return -21;
        ctx->dit_ctx->setTensorAddress(ctx->dit_mask_name, ctx->d_cond_mask);
    }

    /* 4. SANA-Sprint TrigFlow/sCM schedule */
    float ts[34];
    const float max_t = 1.57080f;
    if (ctx->dit_is_sana_sprint && steps == 2) {
        ts[0] = max_t;
        ts[1] = 1.3f;
        ts[2] = 0.0f;
    } else {
        for (int k = 0; k <= steps; k++) {
            ts[k] = max_t * (1.0f - (float)k / (float)steps);
        }
    }

    for (int s = 0; s < steps; s++) {
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_SANA_ERR_PREEMPTED;
        }

        float t_cur  = ts[s];
        float t_next = ts[s + 1];
        int is_final = (s == steps - 1) ? 1 : 0;

        if (ctx->dit_is_sana_sprint && ctx->dit_is_fp16) {
            float cos_s = cosf(t_cur);
            float sin_s = sinf(t_cur);
            float scm_t = sin_s / (cos_s + sin_s);
            float denom = sqrtf(scm_t * scm_t + (1.0f - scm_t) * (1.0f - scm_t));

            k_sana_prep_model_input_f16<<<(int)((ctx->latent_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_x, ctx->d_x_in_f32, ctx->d_x_in_f16, inv_sigma_data, denom, ctx->latent_elems
            );

            __half t_h = __float2half(scm_t);
            cudaMemcpyAsync(ctx->d_t_f16, &t_h, sizeof(__half), cudaMemcpyHostToDevice, ctx->stream);
            if (!ctx->dit_ctx->enqueueV3(ctx->stream)) return -22;

            uint64_t step_seed = rng_seed ^ ((uint64_t)(s + 1) * 0x9e3779b97f4a7c15ULL);
            k_sana_scm_step_f16<<<(int)((n_pairs + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_x,
                ctx->d_x_in_f32,
                ctx->d_pred_f16,
                ctx->d_x_in_f16,
                cos_s,
                sin_s,
                cosf(t_next),
                sinf(t_next),
                scm_t,
                1.0f / denom,
                sigma_data,
                inv_sigma_data,
                inv_vae_scale,
                step_seed,
                is_final,
                ctx->latent_elems
            );
        } else {
            cudaMemcpyAsync(ctx->d_t, &t_cur, sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
            if (!ctx->dit_ctx->enqueueV3(ctx->stream)) return -22;

            k_sana_trigflow_step<<<(int)((ctx->latent_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_x,
                ctx->d_pred,
                cosf(t_cur),
                sinf(t_cur),
                cosf(t_next),
                sinf(t_next),
                sigma_data,
                inv_vae_scale,
                is_final,
                ctx->latent_elems
            );
        }

        /* Step-level preemption boundary (~80ms on 1024px 0.6B DiT) */
        cudaStreamSynchronize(ctx->stream);
        if (cudaGetLastError() != cudaSuccess) return -23;
        if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
            return AWZEAL_SANA_ERR_PREEMPTED;
        }
    }

    /* 5. DC-AE 32x Decoder: d_x [1, C, H, W] -> d_rgb_nchw [1, 3, img_h, img_w] */
    if (!sana_maybe_set_shape(ctx->dcae_engine, ctx->dcae_ctx, ctx->dcae_in_name, d_x_dims)) return -24;
    size_t hw = (size_t)ctx->img_h * (size_t)ctx->img_w;
    if (ctx->dcae_is_fp16) {
        if (!(ctx->dit_is_sana_sprint && ctx->dit_is_fp16)) {
            k_f32_to_f16<<<(int)((ctx->latent_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
                ctx->d_x, ctx->d_x_in_f16, ctx->latent_elems
            );
        }
        ctx->dcae_ctx->setTensorAddress(ctx->dcae_in_name,  ctx->d_x_in_f16);
        ctx->dcae_ctx->setTensorAddress(ctx->dcae_out_name, ctx->d_rgb_nchw_f16);
        if (!ctx->dcae_ctx->enqueueV3(ctx->stream)) return -25;
        k_sana_nchw_f16_to_rgb8<<<(int)((hw + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_rgb_nchw_f16, ctx->d_rgb8, ctx->img_h, ctx->img_w
        );
    } else {
        ctx->dcae_ctx->setTensorAddress(ctx->dcae_in_name,  ctx->d_x);
        ctx->dcae_ctx->setTensorAddress(ctx->dcae_out_name, ctx->d_rgb_nchw);
        if (!ctx->dcae_ctx->enqueueV3(ctx->stream)) return -25;
        k_sana_nchw_to_rgb8<<<(int)((hw + 255u) / 256u), 256, 0, ctx->stream>>>(
            ctx->d_rgb_nchw, ctx->d_rgb8, ctx->img_h, ctx->img_w
        );
    }

    if (cudaMemcpyAsync(out_rgb_buf, ctx->d_rgb8, ctx->rgb_elems, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -26;
    }
    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -27;

    if (out_len) *out_len = ctx->rgb_elems;
    return 0;
}

/* ============================================================================
 * 5. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_sana_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwsaHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwsaHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwsaHeaderV1));
    if (hdr.magic != AWSA_MAGIC || hdr.version != AWSA_VERSION) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.dit_size == 0 || hdr.dcae_size == 0 ||
        hdr.dit_offset + hdr.dit_size > sz ||
        hdr.dcae_offset + hdr.dcae_size > sz ||
        (hdr.text_enc_size > 0 && hdr.text_enc_offset + hdr.text_enc_size > sz)) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }
    if (hdr.latent_channels == 0 || hdr.latent_h == 0 || hdr.latent_w == 0 ||
        hdr.vae_scale == 0 || hdr.cond_dim == 0 || hdr.max_cond_len == 0) {
        munmap(base, sz);
        close(fd);
        return nullptr;
    }

    SanaCtx *ctx = (SanaCtx *)calloc(1, sizeof(SanaCtx));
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
    ctx->img_h = (int)(hdr.latent_h * hdr.vae_scale);
    ctx->img_w = (int)(hdr.latent_w * hdr.vae_scale);
    ctx->latent_elems = (size_t)hdr.latent_channels * (size_t)hdr.latent_h * (size_t)hdr.latent_w;
    ctx->rgb_elems = 3u * (size_t)ctx->img_h * (size_t)ctx->img_w;

    if (sana_load_gpu(ctx) != 0) {
        munmap(base, sz);
        close(fd);
        free(ctx);
        return nullptr;
    }
    return (void *)ctx;
}

extern "C" int awzeal_sana_reload(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    return sana_load_gpu((SanaCtx *)ctx_ptr);
}

extern "C" int awzeal_sana_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((SanaCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_sana_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_sana_get_dims(
    void *ctx_ptr,
    int  *out_img_w,
    int  *out_img_h,
    int  *out_cond_dim,
    int  *out_max_cond_len,
    int  *out_has_text_enc
) {
    if (!ctx_ptr) return -1;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    if (out_img_w)        *out_img_w        = ctx->img_w;
    if (out_img_h)        *out_img_h        = ctx->img_h;
    if (out_cond_dim)     *out_cond_dim     = (int)ctx->hdr.cond_dim;
    if (out_max_cond_len) *out_max_cond_len = (int)ctx->hdr.max_cond_len;
    if (out_has_text_enc) *out_has_text_enc = ctx->has_text_enc;
    return 0;
}

extern "C" int awzeal_sana_generate_masked(
    void          *ctx_ptr,
    const float   *cond_ptr,
    const int64_t *mask_ptr,
    int            cond_len,
    int            steps,
    uint64_t       seed,
    float          cfg,
    volatile int  *preempt_flag,
    uint8_t       *out_rgb_buf,
    size_t        *out_len
) {
    if (!ctx_ptr || !cond_ptr || !out_rgb_buf || !out_len) return -1;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (cond_len <= 0 || (uint32_t)cond_len > ctx->hdr.max_cond_len) return -3;
    if (*out_len < ctx->rgb_elems) return -4;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -5;

    size_t cond_bytes = (size_t)cond_len * (size_t)ctx->hdr.cond_dim * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_cond, cond_ptr, cond_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -6;
    }

    return sana_run_dit_and_dcae(ctx, cond_len, mask_ptr, steps, seed, cfg, preempt_flag, out_rgb_buf, out_len);
}

extern "C" int awzeal_sana_generate(
    void         *ctx_ptr,
    const float  *cond_ptr,
    int           cond_len,
    int           steps,
    uint64_t      seed,
    float         cfg,
    volatile int *preempt_flag,
    uint8_t      *out_rgb_buf,
    size_t       *out_len
) {
    return awzeal_sana_generate_masked(
        ctx_ptr, cond_ptr, nullptr, cond_len, steps, seed, cfg, preempt_flag, out_rgb_buf, out_len
    );
}

extern "C" int awzeal_sana_generate_tokens(
    void          *ctx_ptr,
    const int32_t *token_ids,
    int            n_tokens,
    int            steps,
    uint64_t       seed,
    float          cfg,
    volatile int  *preempt_flag,
    uint8_t       *out_rgb_buf,
    size_t        *out_len
) {
    if (!ctx_ptr || !token_ids || !out_rgb_buf || !out_len) return -1;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (!ctx->has_text_enc) return -10;
    if (n_tokens <= 0 || (uint32_t)n_tokens > ctx->hdr.max_cond_len) return -3;
    if (*out_len < ctx->rgb_elems) return -4;

    if (preempt_flag && __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0) {
        return AWZEAL_SANA_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -5;

    if (ctx->text_enc_int64) {
        int64_t *tmp = (int64_t *)malloc((size_t)n_tokens * sizeof(int64_t));
        if (!tmp) return -6;
        for (int i = 0; i < n_tokens; i++) tmp[i] = (int64_t)token_ids[i];
        cudaError_t err = cudaMemcpyAsync(ctx->d_token_ids, tmp, (size_t)n_tokens * sizeof(int64_t), cudaMemcpyHostToDevice, ctx->stream);
        cudaStreamSynchronize(ctx->stream);
        free(tmp);
        if (err != cudaSuccess) return -6;
    } else {
        if (cudaMemcpyAsync(ctx->d_token_ids, token_ids, (size_t)n_tokens * sizeof(int32_t), cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
            return -6;
        }
    }

    nvinfer1::Dims d_tok{2, {1, (int64_t)n_tokens}};
    if (!sana_maybe_set_shape(ctx->text_engine, ctx->text_ctx, "input_ids", d_tok)) return -11;
    ctx->text_ctx->setTensorAddress("input_ids", ctx->d_token_ids);
    ctx->text_ctx->setTensorAddress("cond",      ctx->d_cond);
    if (!ctx->text_ctx->enqueueV3(ctx->stream)) return -12;

    return sana_run_dit_and_dcae(ctx, n_tokens, nullptr, steps, seed, cfg, preempt_flag, out_rgb_buf, out_len);
}

extern "C" void awzeal_sana_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    sana_free_gpu((SanaCtx *)ctx_ptr);
}

extern "C" void awzeal_sana_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    sana_free_gpu(ctx);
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
 * 6. Generic Plane-1 TensorRT 10.13 LoRA Refit Loader (AWLR v1 + IRefitter)
 * ============================================================================ */

static inline uint16_t sana_f32_to_bf16(float x) {
    uint32_t bits = 0;
    memcpy(&bits, &x, sizeof(bits));
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return (uint16_t)((bits >> 16) | 0x0040u);
    }
    uint32_t lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return (uint16_t)(bits >> 16);
}

static inline float sana_bf16_to_f32(uint16_t b) {
    uint32_t bits = (uint32_t)b << 16;
    float out = 0.0f;
    memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline float sana_awlr_read_f32(const uint8_t *ptr, size_t idx, uint32_t dtype) {
    if (dtype == AWLR_DTYPE_FP16) {
        __half h;
        memcpy(&h, ptr + idx * sizeof(__half), sizeof(__half));
        return __half2float(h);
    }
    float v = 0.0f;
    memcpy(&v, ptr + idx * sizeof(float), sizeof(float));
    return v;
}

static int sana_pack_trt_weights(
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
        for (size_t i = 0; i < n; i++) {
            dst[i] = __float2half(vals_f32[i]);
        }
        return 0;
    }
    if (dtype == nvinfer1::DataType::kBF16) {
        out_buf.resize(n * sizeof(uint16_t));
        uint16_t *dst = reinterpret_cast<uint16_t *>(out_buf.data());
        for (size_t i = 0; i < n; i++) {
            dst[i] = sana_f32_to_bf16(vals_f32[i]);
        }
        return 0;
    }
    return -1;
}

static int sana_ensure_refit_state(SanaCtx *ctx) {
    if (!ctx || !ctx->loaded || !ctx->dit_engine) return -1;
    if (!ctx->dit_refittable) return -2;
    if (!ctx->refit) {
        ctx->refit = new SanaRefitState();
    }
    if (!ctx->refit->refitter) {
        ctx->refit->refitter = nvinfer1::createInferRefitter(*ctx->dit_engine, g_sana_trt_logger);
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
                BaseWeight bw;
                bw.dtype = proto.type;
                bw.count = proto.count;
                bw.has_exact_base = 0;
                ctx->refit->base_weights.emplace(std::move(wname), std::move(bw));
            }
        }
    }
    return 0;
}

static int sana_recreate_dit_engine(SanaCtx *ctx) {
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

extern "C" int awzeal_sana_is_refittable(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    return (ctx->loaded && ctx->dit_refittable) ? 1 : 0;
}

extern "C" int awzeal_sana_list_refittable_weights(void *ctx_ptr, char *out_buf, size_t buf_cap) {
    if (!ctx_ptr) return -1;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    if (out_buf && buf_cap > 0) out_buf[0] = '\0';
    if (!ctx->loaded || !ctx->dit_refittable || !ctx->dit_engine) return 0;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    int rc = sana_ensure_refit_state(ctx);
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

extern "C" int awzeal_sana_lora_apply_file(void *ctx_ptr, const char *awlora_path, float scale) {
    if (!ctx_ptr || !awlora_path) return -1;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    if (!ctx->loaded || !ctx->dit_engine) return -2;
    if (!ctx->dit_refittable) return -3;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    /* If a prior LoRA mutated weights without exact base snapshots, restore clean
     * base weights from the mmap'd plan before applying the new LoRA so there is
     * zero weight drift across sequential LoRA swaps. */
    if (ctx->refit && ctx->refit->lora_dirty && ctx->refit->any_missing_exact_base) {
        int rrc = sana_recreate_dit_engine(ctx);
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

    int init_rc = sana_ensure_refit_state(ctx);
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
            munmap(fbase, fsz);
            close(fd);
            return -20;
        }
        AwlrEntryHeaderV1 eh;
        memcpy(&eh, raw + cursor, sizeof(AwlrEntryHeaderV1));
        cursor += sizeof(AwlrEntryHeaderV1);

        if (eh.name_len == 0 || eh.name_len > 4096 || cursor + eh.name_len > fsz) {
            munmap(fbase, fsz);
            close(fd);
            return -21;
        }
        std::string wname(reinterpret_cast<const char *>(raw + cursor), eh.name_len);
        cursor += eh.name_len;

        if (eh.dtype != AWLR_DTYPE_FP32 && eh.dtype != AWLR_DTYPE_FP16) {
            munmap(fbase, fsz);
            close(fd);
            return -22;
        }
        if (eh.rows == 0 || eh.cols == 0) {
            munmap(fbase, fsz);
            close(fd);
            return -23;
        }
        if (eh.data_offset > fsz || eh.data_bytes > fsz - eh.data_offset) {
            munmap(fbase, fsz);
            close(fd);
            return -24;
        }

        nvinfer1::Weights proto = ctx->refit->refitter->getWeightsPrototype(wname.c_str());
        if (proto.count <= 0) {
            /* Weight not present/refittable in this engine build — skip gracefully. */
            continue;
        }

        uint64_t total_elems = (uint64_t)eh.rows * (uint64_t)eh.cols;
        if (total_elems != (uint64_t)proto.count) {
            munmap(fbase, fsz);
            close(fd);
            return -25;
        }

        size_t elem_sz = (eh.dtype == AWLR_DTYPE_FP16) ? sizeof(__half) : sizeof(float);
        const uint8_t *data_ptr = raw + eh.data_offset;
        float eff_alpha = (eh.alpha > 0.0f) ? eh.alpha : ((hdr.default_alpha > 0.0f) ? hdr.default_alpha : 1.0f);
        std::vector<float> delta((size_t)total_elems, 0.0f);

        if (eh.rank == 0) {
            uint64_t need_bytes = total_elems * (uint64_t)elem_sz;
            if (eh.data_bytes < need_bytes) {
                munmap(fbase, fsz);
                close(fd);
                return -26;
            }
            float mult = scale * eff_alpha;
            for (size_t j = 0; j < (size_t)total_elems; j++) {
                delta[j] = mult * sana_awlr_read_f32(data_ptr, j, eh.dtype);
            }
        } else {
            uint64_t a_elems = (uint64_t)eh.rank * (uint64_t)eh.cols;
            uint64_t b_elems = (uint64_t)eh.rows * (uint64_t)eh.rank;
            uint64_t need_bytes = (a_elems + b_elems) * (uint64_t)elem_sz;
            if (eh.data_bytes < need_bytes) {
                munmap(fbase, fsz);
                close(fd);
                return -27;
            }
            std::vector<float> A((size_t)a_elems);
            std::vector<float> B((size_t)b_elems);
            for (size_t j = 0; j < (size_t)a_elems; j++) {
                A[j] = sana_awlr_read_f32(data_ptr, j, eh.dtype);
            }
            const uint8_t *b_ptr = data_ptr + a_elems * elem_sz;
            for (size_t j = 0; j < (size_t)b_elems; j++) {
                B[j] = sana_awlr_read_f32(b_ptr, j, eh.dtype);
            }

            float mult = scale * eff_alpha / (float)eh.rank;
            uint32_t R = eh.rows;
            uint32_t C = eh.cols;
            uint32_t K = eh.rank;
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
        if (sana_pack_trt_weights(delta, proto.type, packed) != 0) {
            munmap(fbase, fsz);
            close(fd);
            return -28;
        }

        auto &slot = ctx->refit->active_buffers[wname];
        slot = std::move(packed);
        nvinfer1::Weights w{proto.type, slot.data(), proto.count};
        if (!ctx->refit->refitter->setNamedWeights(wname.c_str(), w)) {
            munmap(fbase, fsz);
            close(fd);
            return -29;
        }
        refitted++;
    }

    munmap(fbase, fsz);
    close(fd);

    if (refitted > 0) {
        if (ctx->refit->refitter->getMissingWeights(0, nullptr) != 0) {
            return -30;
        }
        if (!ctx->refit->refitter->refitCudaEngine()) {
            return -31;
        }
        ctx->refit->lora_dirty = 1;
    }
    return refitted;
}

extern "C" int awzeal_sana_lora_clear(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    SanaCtx *ctx = (SanaCtx *)ctx_ptr;
    if (!ctx->loaded || !ctx->dit_engine) return -2;
    if (!ctx->dit_refittable || !ctx->refit || !ctx->refit->lora_dirty) return 0;
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -3;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (!ctx->refit->any_missing_exact_base) {
        int restored = 0;
        for (const auto &kv : ctx->refit->active_buffers) {
            auto bit = ctx->refit->base_weights.find(kv.first);
            if (bit == ctx->refit->base_weights.end() || !bit->second.has_exact_base) {
                return sana_recreate_dit_engine(ctx);
            }
            std::vector<uint8_t> packed;
            if (sana_pack_trt_weights(bit->second.base_f32, bit->second.dtype, packed) != 0) {
                return sana_recreate_dit_engine(ctx);
            }
            ctx->refit->active_buffers[kv.first] = std::move(packed);
            nvinfer1::Weights w{bit->second.dtype, ctx->refit->active_buffers[kv.first].data(), bit->second.count};
            if (!ctx->refit->refitter->setNamedWeights(kv.first.c_str(), w)) {
                return sana_recreate_dit_engine(ctx);
            }
            restored++;
        }
        if (restored > 0 && !ctx->refit->refitter->refitCudaEngine()) {
            return sana_recreate_dit_engine(ctx);
        }
        ctx->refit->lora_dirty = 0;
        return 0;
    }

    /* Re-deserialize original dit_engine directly from mmap'd AWSA bundle -> bit-exact W_base */
    return sana_recreate_dit_engine(ctx);
}

/* ============================================================================
 * 6b. On-Demand Standalone TRT Text Encoder (Gemma-2-2B text_enc.plan)
 *     Deserializes, runs 1 pass, copies [seq_len, cond_dim] FP32 to host,
 *     and immediately frees all CUDA buffers + TRT engine (0 MiB resident).
 * ============================================================================ */

extern "C" int awzeal_sana_encode_text_plan(
    const char    *text_plan_path,
    int            device_id,
    const int64_t *input_ids,
    const int64_t *attention_mask,
    int            seq_len,
    int            cond_dim,
    float         *out_embeds_f32
) {
    if (!text_plan_path || !input_ids || !attention_mask || !out_embeds_f32 ||
        seq_len <= 0 || cond_dim <= 0) {
        return -1;
    }

    int dev = (device_id >= 0) ? device_id : 0;
    if (cudaSetDevice(dev) != cudaSuccess) {
        return -2;
    }

    int fd = open(text_plan_path, O_RDONLY);
    if (fd < 0) return -3;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) {
        close(fd);
        return -4;
    }

    size_t sz = (size_t)st.st_size;
    void *base = mmap(nullptr, sz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return -5;
    }

    int rc = 0;
    cudaStream_t                 stream   = nullptr;
    nvinfer1::IRuntime          *runtime  = nullptr;
    nvinfer1::ICudaEngine       *engine   = nullptr;
    nvinfer1::IExecutionContext *exec_ctx = nullptr;
    void                        *d_ids    = nullptr;
    void                        *d_mask   = nullptr;
    void                        *d_out    = nullptr;
    float                       *d_out_f32 = nullptr;

    do {
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            rc = -6;
            break;
        }
        runtime = nvinfer1::createInferRuntime(g_sana_trt_logger);
        if (!runtime) {
            rc = -7;
            break;
        }
        engine = runtime->deserializeCudaEngine(base, sz);
        /* Release file mapping immediately after deserialization */
        munmap(base, sz);
        base = nullptr;
        close(fd);
        fd = -1;

        if (!engine) {
            rc = -8;
            break;
        }
        exec_ctx = engine->createExecutionContext();
        if (!exec_ctx) {
            rc = -9;
            break;
        }

        /* Locate input_ids, optional attention_mask, and output tensor */
        const char *ids_name  = sana_engine_has_tensor(engine, "input_ids") ? "input_ids" : nullptr;
        const char *mask_name = sana_engine_has_tensor(engine, "attention_mask") ? "attention_mask" : nullptr;
        const char *out_name  = sana_engine_has_tensor(engine, "last_hidden_state") ? "last_hidden_state" : nullptr;
        int nb_io = engine->getNbIOTensors();
        for (int i = 0; i < nb_io; i++) {
            const char *tn = engine->getIOTensorName(i);
            if (!tn) continue;
            auto mode = engine->getTensorIOMode(tn);
            if (mode == nvinfer1::TensorIOMode::kINPUT && !ids_name) {
                ids_name = tn;
            } else if (mode == nvinfer1::TensorIOMode::kOUTPUT && !out_name) {
                out_name = tn;
            }
        }
        if (!ids_name || !out_name) {
            rc = -10;
            break;
        }

        nvinfer1::Dims seq_dims{2, {1, (int64_t)seq_len}};

        /* Upload input_ids */
        auto ids_dtype = engine->getTensorDataType(ids_name);
        if (!sana_maybe_set_shape(engine, exec_ctx, ids_name, seq_dims)) {
            rc = -11;
            break;
        }
        if (ids_dtype == nvinfer1::DataType::kINT64) {
            size_t bytes = (size_t)seq_len * sizeof(int64_t);
            if (cudaMalloc(&d_ids, bytes) != cudaSuccess ||
                cudaMemcpyAsync(d_ids, input_ids, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                rc = -12;
                break;
            }
        } else if (ids_dtype == nvinfer1::DataType::kINT32) {
            std::vector<int32_t> tmp((size_t)seq_len);
            for (int i = 0; i < seq_len; i++) tmp[(size_t)i] = (int32_t)input_ids[i];
            size_t bytes = (size_t)seq_len * sizeof(int32_t);
            if (cudaMalloc(&d_ids, bytes) != cudaSuccess ||
                cudaMemcpy(d_ids, tmp.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                rc = -12;
                break;
            }
        } else {
            rc = -13;
            break;
        }
        exec_ctx->setTensorAddress(ids_name, d_ids);

        /* Upload attention_mask if present */
        if (mask_name) {
            auto mask_dtype = engine->getTensorDataType(mask_name);
            if (!sana_maybe_set_shape(engine, exec_ctx, mask_name, seq_dims)) {
                rc = -14;
                break;
            }
            if (mask_dtype == nvinfer1::DataType::kINT64) {
                size_t bytes = (size_t)seq_len * sizeof(int64_t);
                if (cudaMalloc(&d_mask, bytes) != cudaSuccess ||
                    cudaMemcpyAsync(d_mask, attention_mask, bytes, cudaMemcpyHostToDevice, stream) != cudaSuccess) {
                    rc = -15;
                    break;
                }
            } else if (mask_dtype == nvinfer1::DataType::kINT32) {
                std::vector<int32_t> tmp((size_t)seq_len);
                for (int i = 0; i < seq_len; i++) tmp[(size_t)i] = (int32_t)attention_mask[i];
                size_t bytes = (size_t)seq_len * sizeof(int32_t);
                if (cudaMalloc(&d_mask, bytes) != cudaSuccess ||
                    cudaMemcpy(d_mask, tmp.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    rc = -15;
                    break;
                }
            } else if (mask_dtype == nvinfer1::DataType::kFLOAT) {
                std::vector<float> tmp((size_t)seq_len);
                for (int i = 0; i < seq_len; i++) tmp[(size_t)i] = (float)attention_mask[i];
                size_t bytes = (size_t)seq_len * sizeof(float);
                if (cudaMalloc(&d_mask, bytes) != cudaSuccess ||
                    cudaMemcpy(d_mask, tmp.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    rc = -15;
                    break;
                }
            } else if (mask_dtype == nvinfer1::DataType::kHALF) {
                std::vector<__half> tmp((size_t)seq_len);
                for (int i = 0; i < seq_len; i++) tmp[(size_t)i] = __float2half((float)attention_mask[i]);
                size_t bytes = (size_t)seq_len * sizeof(__half);
                if (cudaMalloc(&d_mask, bytes) != cudaSuccess ||
                    cudaMemcpy(d_mask, tmp.data(), bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    rc = -15;
                    break;
                }
            } else {
                rc = -16;
                break;
            }
            exec_ctx->setTensorAddress(mask_name, d_mask);
        }

        /* Allocate output buffer according to TRT output dtype */
        auto out_dtype = engine->getTensorDataType(out_name);
        size_t out_elems = (size_t)seq_len * (size_t)cond_dim;
        size_t out_f32_bytes = out_elems * sizeof(float);

        if (out_dtype == nvinfer1::DataType::kFLOAT) {
            if (cudaMalloc(&d_out, out_f32_bytes) != cudaSuccess) {
                rc = -17;
                break;
            }
            exec_ctx->setTensorAddress(out_name, d_out);
            if (!exec_ctx->enqueueV3(stream)) {
                rc = -18;
                break;
            }
            if (cudaMemcpyAsync(out_embeds_f32, d_out, out_f32_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                rc = -19;
                break;
            }
        } else if (out_dtype == nvinfer1::DataType::kHALF) {
            if (cudaMalloc(&d_out, out_elems * sizeof(__half)) != cudaSuccess ||
                cudaMalloc(&d_out_f32, out_f32_bytes) != cudaSuccess) {
                rc = -17;
                break;
            }
            exec_ctx->setTensorAddress(out_name, d_out);
            if (!exec_ctx->enqueueV3(stream)) {
                rc = -18;
                break;
            }
            k_f16_to_f32<<<(int)((out_elems + 255u) / 256u), 256, 0, stream>>>(
                (const __half *)d_out, d_out_f32, out_elems
            );
            if (cudaMemcpyAsync(out_embeds_f32, d_out_f32, out_f32_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                rc = -19;
                break;
            }
        } else if (out_dtype == nvinfer1::DataType::kBF16) {
            if (cudaMalloc(&d_out, out_elems * sizeof(__nv_bfloat16)) != cudaSuccess ||
                cudaMalloc(&d_out_f32, out_f32_bytes) != cudaSuccess) {
                rc = -17;
                break;
            }
            exec_ctx->setTensorAddress(out_name, d_out);
            if (!exec_ctx->enqueueV3(stream)) {
                rc = -18;
                break;
            }
            k_bf16_to_f32<<<(int)((out_elems + 255u) / 256u), 256, 0, stream>>>(
                (const __nv_bfloat16 *)d_out, d_out_f32, out_elems
            );
            if (cudaMemcpyAsync(out_embeds_f32, d_out_f32, out_f32_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                rc = -19;
                break;
            }
        } else {
            rc = -20;
            break;
        }

        if (cudaStreamSynchronize(stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
            rc = -21;
            break;
        }
    } while (0);

    if (stream)    cudaStreamSynchronize(stream);
    if (d_ids)     cudaFree(d_ids);
    if (d_mask)    cudaFree(d_mask);
    if (d_out)     cudaFree(d_out);
    if (d_out_f32) cudaFree(d_out_f32);
    delete exec_ctx;
    delete engine;
    delete runtime;
    if (stream)    cudaStreamDestroy(stream);
    if (base)      munmap(base, sz);
    if (fd >= 0)   close(fd);

    return rc;
}

/* ============================================================================
 * 7. Native TensorRT 10.13 Self-Test AWSA Bundle Builder (zero Python TRT dep)
 * ============================================================================ */

static uint64_t sana_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void sana_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((sana_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(sana_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t sana_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_sana_build_selftest_plan(
    const char *out_path,
    int         latent_channels,
    int         latent_h,
    int         latent_w,
    int         vae_scale,
    int         cond_dim,
    int         max_cond_len,
    int         fp16,
    int         refittable
) {
    if (!out_path || latent_channels <= 0 || latent_h <= 0 || latent_w <= 0 ||
        vae_scale <= 0 || cond_dim <= 0 || max_cond_len <= 0) {
        return -1;
    }

    uint64_t rng_state = 20261203ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_sana_trt_logger);
    if (!builder) return -2;

    auto build_engine = [&](auto &&fn, int make_refit, std::vector<uint8_t> &out_bytes) -> int {
        nvinfer1::INetworkDefinition *net = builder->createNetworkV2(0);
        if (!net) return -1;
        nvinfer1::IBuilderConfig *cfg = builder->createBuilderConfig();
        if (!cfg) { delete net; return -2; }
        cfg->setMemoryPoolLimit(nvinfer1::MemoryPoolType::kWORKSPACE, 256ULL << 20);
#if !defined(NV_TENSORRT_MAJOR) || NV_TENSORRT_MAJOR < 11
        if (fp16 && builder->platformHasFastFp16()) {
            cfg->setFlag(nvinfer1::BuilderFlag::kFP16);
        }
#else
        (void)fp16;
#endif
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

    std::vector<uint8_t> text_blob, dit_blob, dcae_blob;

    /* 1. text_enc */
    std::vector<float> te_scale(1, 0.01f);
    std::vector<float> te_proj((size_t)cond_dim);
    sana_fill_normal(te_proj, 0.05f, &rng_state);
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

    /* 2. dit_step (with named refittable weights when refittable != 0) */
    std::vector<float> dit_conv_w((size_t)latent_channels * (size_t)latent_channels * 9u);
    std::vector<float> dit_conv_b((size_t)latent_channels, 0.0f);
    std::vector<float> dit_cproj_w((size_t)cond_dim * (size_t)latent_channels);
    std::vector<float> dit_gain(1, 0.05f);
    sana_fill_normal(dit_conv_w, 0.04f, &rng_state);
    sana_fill_normal(dit_cproj_w, 0.05f, &rng_state);

    rc = build_engine([&](nvinfer1::IBuilder *b, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *cfg) {
        auto *x = net->addInput("x", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, latent_channels, latent_h, latent_w}});
        auto *t = net->addInput("t", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {1}});
        auto *cond = net->addInput("cond", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, -1, cond_dim}});
        auto *g = net->addInput("cfg", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{1, {1}});

        auto *prof = b->createOptimizationProfile();
        int opt_l = (max_cond_len / 2) > 0 ? (max_cond_len / 2) : 1;
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kMIN, nvinfer1::Dims{3, {1, 1, cond_dim}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kOPT, nvinfer1::Dims{3, {1, opt_l, cond_dim}});
        prof->setDimensions("cond", nvinfer1::OptProfileSelector::kMAX, nvinfer1::Dims{3, {1, max_cond_len, cond_dim}});
        cfg->addOptimizationProfile(prof);

        nvinfer1::Weights w_conv{nvinfer1::DataType::kFLOAT, dit_conv_w.data(), (int64_t)dit_conv_w.size()};
        nvinfer1::Weights b_conv{nvinfer1::DataType::kFLOAT, dit_conv_b.data(), (int64_t)dit_conv_b.size()};
        auto *conv = net->addConvolutionNd(*x, latent_channels, nvinfer1::Dims{2, {3, 3}}, w_conv, b_conv);
        conv->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        conv->setName("dit.conv");
        net->setWeightsName(w_conv, "dit.conv.weight");
        net->setWeightsName(b_conv, "dit.conv.bias");

        auto *red = net->addReduce(*cond, nvinfer1::ReduceOperation::kAVG, 1u << 1, false);
        nvinfer1::Weights w_cproj{nvinfer1::DataType::kFLOAT, dit_cproj_w.data(), (int64_t)dit_cproj_w.size()};
        auto *cproj = net->addConstant(nvinfer1::Dims{2, {cond_dim, latent_channels}}, w_cproj);
        cproj->setName("dit.cproj");
        net->setWeightsName(w_cproj, "dit.cproj.weight");

        auto *mm = net->addMatrixMultiply(*red->getOutput(0), nvinfer1::MatrixOperation::kNONE,
                                          *cproj->getOutput(0), nvinfer1::MatrixOperation::kNONE);
        auto *mm4 = net->addShuffle(*mm->getOutput(0));
        mm4->setReshapeDimensions(nvinfer1::Dims{4, {1, latent_channels, 1, 1}});

        auto *t4 = net->addShuffle(*t);
        t4->setReshapeDimensions(nvinfer1::Dims{4, {1, 1, 1, 1}});
        auto *g4 = net->addShuffle(*g);
        g4->setReshapeDimensions(nvinfer1::Dims{4, {1, 1, 1, 1}});
        auto *tg = net->addElementWise(*t4->getOutput(0), *g4->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *cg = net->addConstant(nvinfer1::Dims{4, {1, 1, 1, 1}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dit_gain.data(), 1});
        auto *mod = net->addElementWise(*tg->getOutput(0), *cg->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *cmod = net->addElementWise(*mm4->getOutput(0), *mod->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
        auto *sum = net->addElementWise(*conv->getOutput(0), *cmod->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
        auto *act = net->addActivation(*sum->getOutput(0), nvinfer1::ActivationType::kTANH);
        act->getOutput(0)->setName("pred");
        net->markOutput(*act->getOutput(0));
    }, refittable, dit_blob);
    if (rc != 0) { delete builder; return -4; }

    /* 3. dcae_dec */
    std::vector<float> dcae_w((size_t)3 * (size_t)latent_channels * 9u);
    std::vector<float> dcae_b = {0.05f, -0.02f, 0.08f};
    sana_fill_normal(dcae_w, 0.15f, &rng_state);

    rc = build_engine([&](nvinfer1::IBuilder *, nvinfer1::INetworkDefinition *net, nvinfer1::IBuilderConfig *) {
        auto *lat = net->addInput("latent", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{4, {1, latent_channels, latent_h, latent_w}});
        auto *conv = net->addConvolutionNd(
            *lat, 3, nvinfer1::Dims{2, {3, 3}},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dcae_w.data(), (int64_t)dcae_w.size()},
            nvinfer1::Weights{nvinfer1::DataType::kFLOAT, dcae_b.data(), (int64_t)dcae_b.size()}
        );
        conv->setPaddingNd(nvinfer1::Dims{2, {1, 1}});
        auto *rsz = net->addResize(*conv->getOutput(0));
        rsz->setResizeMode(nvinfer1::InterpolationMode::kLINEAR);
        rsz->setOutputDimensions(nvinfer1::Dims{4, {1, 3, latent_h * vae_scale, latent_w * vae_scale}});
        auto *act = net->addActivation(*rsz->getOutput(0), nvinfer1::ActivationType::kTANH);
        act->getOutput(0)->setName("rgb");
        net->markOutput(*act->getOutput(0));
    }, 0, dcae_blob);
    delete builder;
    if (rc != 0) return -5;

    /* Pack AWSA v1 bundle */
    size_t cur = sizeof(AwsaHeaderV1);
    size_t text_off = sana_align128(cur);
    cur = text_off + text_blob.size();
    size_t dit_off = sana_align128(cur);
    cur = dit_off + dit_blob.size();
    size_t dcae_off = sana_align128(cur);
    size_t total_sz = dcae_off + dcae_blob.size();

    AwsaHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = AWSA_MAGIC;
    hdr.version = AWSA_VERSION;
    hdr.text_enc_offset = text_off;
    hdr.text_enc_size = text_blob.size();
    hdr.dit_offset = dit_off;
    hdr.dit_size = dit_blob.size();
    hdr.dcae_offset = dcae_off;
    hdr.dcae_size = dcae_blob.size();
    hdr.latent_channels = (uint32_t)latent_channels;
    hdr.latent_h = (uint32_t)latent_h;
    hdr.latent_w = (uint32_t)latent_w;
    hdr.vae_scale = (uint32_t)vae_scale;
    hdr.cond_dim = (uint32_t)cond_dim;
    hdr.max_cond_len = (uint32_t)max_cond_len;
    hdr.sigma_data = 0.5f;
    hdr.vae_scaling_factor = 0.41407f;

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
        write_seg(dcae_off, dcae_blob) != 0 ||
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
