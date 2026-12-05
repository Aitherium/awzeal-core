/* awzeal_chatterbox_s3gen.cu -- Plane 1 Native TensorRT 10.13 + CUDA S3Gen
 * MeanFlow + HiFT-GAN Vocoder for ResembleAI/chatterbox-turbo
 * (RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero extra CUDA context.
 *
 * Single bundled `.plan` file (`s3gen-meanflow-sm120.plan`, "AWCB" v2, ~260 MB FP16):
 *   128-byte header (magic, version=2, 4 engine offset/size pairs, m_source[10])
 *   + Engine 0: s3gen_enc  (tokens, prompt -> mu, spks, conds)
 *   + Engine 1: s3gen_est  (single MeanFlow Euler step; invoked twice with zero weight dup!)
 *   + Engine 2: s3gen_f0   (mel -> f0)
 *   + Engine 3: s3gen_hift (mel, source -> spec[18])
 *
 * Pipeline in VRAM (ZERO host round-trips between stages):
 *   1. TRT enc_engine  -> d_mu, d_spks, d_conds
 *   2. CUDA k_s3gen_fill_noise -> d_x [1, 80, T_tot]
 *   3. TRT est_engine (t=0.0, r=0.5) -> d_dxdt; CUDA d_x += 0.5 * d_dxdt
 *   4. TRT est_engine (t=0.5, r=1.0) -> d_dxdt; CUDA d_x += 0.5 * d_dxdt
 *   5. CUDA k_s3gen_slice_mel (drop prompt prefix) -> d_mel [1, 80, T_mel]
 *   6. TRT f0_engine -> d_f0 [1, T_mel]
 *   7. CUDA k_s3gen_source_gen (480x f0_upsamp + 9-harmonic SineGen + m_source) -> d_source
 *   8. TRT hift_engine -> d_spec [1, 18, T_stft]
 *   9. CUDA k_s3gen_irfft16 + k_s3gen_ola_trim (Hann ISTFT + clamp + trim_fade) -> d_pcm_24k
 *  10. CUDA k_s3gen_downsample_24k_to_16k (41-tap Kaiser-sinc 2/3 LPF) -> d_pcm_16k
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/usr/include/x86_64-linux-gnu \
 *     src/cuda/awzeal_chatterbox_s3gen.cu -lnvinfer \
 *     -o build/libawzeal_chatterbox_s3gen.so
 */

#include <NvInferRuntime.h>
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

#define AWCB_MAGIC 0x42435741u /* "AWCB" little-endian */
#define AWCB_VERSION 2u
#define S3GEN_MEL_DIM 80
#define S3GEN_EMB_DIM 192
#define S3GEN_UPSAMPLE_SCALE 480
#define S3GEN_N_FFT 16
#define S3GEN_HOP 4
#define S3GEN_TRIM_LEN 960
#define S3GEN_FIR_HALF 20
#define S3GEN_FIR_LEN 41

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger & Bundle Header
 * ============================================================================ */

class AwzealTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_s3gen TRT ERR] %s\n", msg);
        }
    }
};

static AwzealTrtLogger g_trt_logger;

struct AwcbHeaderV2 {
    uint32_t magic;
    uint32_t version;
    uint64_t enc_offset;
    uint64_t enc_size;
    uint64_t est_offset;
    uint64_t est_size;
    uint64_t f0_offset;
    uint64_t f0_size;
    uint64_t hift_offset;
    uint64_t hift_size;
    float    msource_w[9];
    float    msource_b;
    uint8_t  reserved[16];
};

static_assert(sizeof(AwcbHeaderV2) == 128, "AwcbHeaderV2 must be 128 bytes");

struct S3GenCtx {
    int          fd;
    void        *mmap_base;
    size_t       mmap_size;
    AwcbHeaderV2 hdr;

    int                          loaded;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *enc_engine;
    nvinfer1::IExecutionContext *enc_ctx;
    nvinfer1::ICudaEngine       *est_engine;
    nvinfer1::IExecutionContext *est_ctx;
    nvinfer1::ICudaEngine       *f0_engine;
    nvinfer1::IExecutionContext *f0_ctx;
    nvinfer1::ICudaEngine       *hift_engine;
    nvinfer1::IExecutionContext *hift_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* Static constants on GPU */
    float *d_msource;   /* [10] */
    float *d_hann16;    /* [16] */
    float *d_trim_fade; /* [960] */
    float *d_fir_2_3;   /* [41] */
    float *d_t_vals;    /* [3]: 0.0f, 0.5f, 1.0f */

    /* Dynamic inference buffers */
    int      cap_tok;
    int      cap_ptok;
    int64_t *d_speech_tokens;
    int64_t *d_prompt_token;
    float   *d_prompt_feat;
    float   *d_embedding;
    float   *d_mu;
    float   *d_spks;
    float   *d_conds;
    float   *d_x;
    float   *d_dxdt;
    float   *d_mel;
    float   *d_f0;
    double  *d_phase_prefix;
    float   *d_source;
    float   *d_spec;
    float   *d_irfft_frames;
    float   *d_pcm_24k;
    float   *d_pcm_16k;

    int last_n_24k;
    int last_n_16k;

    int64_t *h_tok64;
    int      h_tok64_cap;
};

/* ============================================================================
 * 1. CUDA Kernels
 * ============================================================================ */

__device__ __forceinline__ uint64_t s3_splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

__device__ __forceinline__ float s3_u01(uint64_t h) {
    return ((float)((h >> 40) + 1u)) * (1.0f / 16777217.0f);
}

__device__ __forceinline__ float s3_randn(uint64_t seed, uint64_t idx) {
    uint64_t h1 = s3_splitmix64(seed ^ (idx * 0x9e3779b97f4a7c15ULL + 1ULL));
    uint64_t h2 = s3_splitmix64(h1 ^ 0xbf58476d1ce4e5b9ULL);
    float u1 = s3_u01(h1);
    float u2 = s3_u01(h2);
    return sqrtf(-2.0f * logf(u1)) * cosf(6.28318530717958647692f * u2);
}

__global__ void k_s3gen_fill_noise(float * __restrict__ out, size_t n, uint64_t seed) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = s3_randn(seed, (uint64_t)i);
}

__global__ void k_s3gen_euler_step(float * __restrict__ x, const float * __restrict__ dxdt, float dt, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += dt * dxdt[i];
}

/* Slice [80, T_tot] -> [80, T_mel] starting at column offset prompt_frames */
__global__ void k_s3gen_slice_mel(
    const float * __restrict__ x_full,
    float       * __restrict__ mel_out,
    int T_tot, int prompt_frames, int T_mel
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t tot = (size_t)S3GEN_MEL_DIM * (size_t)T_mel;
    if (idx >= tot) return;
    int c = (int)(idx / (size_t)T_mel);
    int t = (int)(idx % (size_t)T_mel);
    mel_out[idx] = x_full[(size_t)c * (size_t)T_tot + (size_t)(prompt_frames + t)];
}

__global__ void k_s3gen_f0_phase_prefix(
    const float * __restrict__ f0,
    double      * __restrict__ prefix,
    int T_mel
) {
    if (threadIdx.x != 0) return;
    double acc = 0.0;
    for (int t = 0; t < T_mel; t++) {
        prefix[t] = acc;
        acc += (double)f0[t] * (480.0 / 24000.0);
        acc -= floor(acc);
    }
}

__global__ void k_s3gen_source_gen(
    const float  * __restrict__ f0,
    const double * __restrict__ phase_prefix,
    const float  * __restrict__ msource,
    float        * __restrict__ out_source,
    int T_mel, int T_wav, uint64_t seed
) {
    int n = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= T_wav) return;

    int t = n / S3GEN_UPSAMPLE_SCALE;
    int r = n - t * S3GEN_UPSAMPLE_SCALE;
    if (t >= T_mel) t = T_mel - 1;

    float f0_val = f0[t];
    float uv = (f0_val > 10.0f) ? 1.0f : 0.0f;
    float noise_amp = uv * 0.003f + (1.0f - uv) * (0.1f / 3.0f);
    double base_ph = phase_prefix[t] + (double)(r + 1) * ((double)f0_val / 24000.0);

    float acc = msource[9];
    uint64_t src_seed = seed ^ 0xA5A55A5A12345678ULL;
    #pragma unroll
    for (int h = 0; h < 9; h++) {
        double cyc = base_ph * (double)(h + 1);
        cyc -= floor(cyc);
        float init_phase = 0.0f;
        if (h > 0) {
            uint64_t ph_h = s3_splitmix64(src_seed ^ ((uint64_t)h * 0x2545F4914F6CDD1DULL));
            init_phase = (s3_u01(ph_h) * 2.0f - 1.0f) * 3.14159265358979323846f;
        }
        float theta = (float)(cyc * 6.28318530717958647692) + init_phase;
        float g = s3_randn(src_seed ^ ((uint64_t)h * 0x9E3779B97F4A7C15ULL), (uint64_t)n);
        float s_h = (0.1f * sinf(theta)) * uv + noise_amp * g;
        acc += msource[h] * s_h;
    }
    out_source[n] = tanhf(acc);
}

__global__ void k_s3gen_irfft16(
    const float * __restrict__ spec,
    const float * __restrict__ hann16,
    float       * __restrict__ frames,
    int T_stft
) {
    int m = blockIdx.x;
    int r = threadIdx.x;
    if (m >= T_stft || r >= 16) return;

    __shared__ float s_re[9];
    __shared__ float s_im[9];
    if (r < 9) {
        float mag = expf(spec[(size_t)r * (size_t)T_stft + (size_t)m]);
        if (mag > 100.0f) mag = 100.0f;
        float ph = sinf(spec[(size_t)(9 + r) * (size_t)T_stft + (size_t)m]);
        s_re[r] = mag * cosf(ph);
        s_im[r] = mag * sinf(ph);
    }
    __syncthreads();

    float val = s_re[0] + ((r & 1) ? -s_re[8] : s_re[8]);
    #pragma unroll
    for (int k = 1; k <= 7; k++) {
        float ang = (float)(k * r) * (6.28318530717958647692f / 16.0f);
        float c, s;
        sincosf(ang, &s, &c);
        val += 2.0f * (s_re[k] * c - s_im[k] * s);
    }
    val *= (1.0f / 16.0f);
    frames[(size_t)m * 16u + (size_t)r] = val * hann16[r];
}

__global__ void k_s3gen_ola_trim(
    const float * __restrict__ frames,
    const float * __restrict__ hann16,
    const float * __restrict__ trim_fade,
    float       * __restrict__ out_24k,
    int T_stft, int T_wav
) {
    int n = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (n >= T_wav) return;

    int p = n + 8;
    int m_lo = (p - 15 + 3) / 4;
    if (m_lo < 0) m_lo = 0;
    int m_hi = p / 4;
    if (m_hi >= T_stft) m_hi = T_stft - 1;

    float num = 0.0f;
    float den = 0.0f;
    for (int m = m_lo; m <= m_hi; m++) {
        int r = p - m * 4;
        if (r >= 0 && r < 16) {
            float w = hann16[r];
            num += frames[(size_t)m * 16u + (size_t)r];
            den += w * w;
        }
    }
    float y = (den > 1e-11f) ? (num / den) : 0.0f;
    if (y > 0.99f) y = 0.99f;
    if (y < -0.99f) y = -0.99f;
    if (n < S3GEN_TRIM_LEN) y *= trim_fade[n];
    out_24k[n] = y;
}

__global__ void k_s3gen_downsample_24k_to_16k(
    const float * __restrict__ in_24k,
    const float * __restrict__ fir,
    float       * __restrict__ out_16k,
    int n_24k, int n_16k
) {
    int j = (int)((size_t)blockIdx.x * blockDim.x + threadIdx.x);
    if (j >= n_16k) return;

    int u = 3 * j;
    float acc = 0.0f;
    for (int k = -S3GEN_FIR_HALF; k <= S3GEN_FIR_HALF; k++) {
        int src_u = u - k;
        if ((src_u & 1) == 0) {
            int i = src_u >> 1;
            if (i >= 0 && i < n_24k) acc += in_24k[i] * fir[k + S3GEN_FIR_HALF];
        }
    }
    out_16k[j] = 2.0f * acc;
}

/* ============================================================================
 * 2. Helpers & Scratch Management
 * ============================================================================ */

static double bessel_i0(double x) {
    double sum = 1.0, term = 1.0;
    double half_x = 0.5 * x;
    for (int k = 1; k <= 25; k++) {
        term *= (half_x / (double)k) * (half_x / (double)k);
        sum += term;
    }
    return sum;
}

static void build_kaiser_sinc_2_3(float *out_fir) {
    const double beta = 5.0;
    const double i0_beta = bessel_i0(beta);
    const double fc = 1.0 / 6.0;
    double sum = 0.0;
    double tmp[S3GEN_FIR_LEN];
    for (int i = 0; i < S3GEN_FIR_LEN; i++) {
        int m = i - S3GEN_FIR_HALF;
        double sinc = (m == 0) ? (2.0 * fc) : (sin(2.0 * M_PI * fc * (double)m) / (M_PI * (double)m));
        double r = (double)m / (double)S3GEN_FIR_HALF;
        double w = bessel_i0(beta * sqrt(fmax(0.0, 1.0 - r * r))) / i0_beta;
        tmp[i] = sinc * w;
        sum += tmp[i];
    }
    for (int i = 0; i < S3GEN_FIR_LEN; i++) out_fir[i] = (float)(tmp[i] / sum);
}

static int s3_alloc_gpu(void **ptr, size_t bytes, size_t *acc) {
    if (cudaMalloc(ptr, bytes) != cudaSuccess) return -1;
    *acc += bytes;
    return 0;
}

static void s3_free_scratch(S3GenCtx *ctx) {
    if (!ctx) return;
    if (ctx->d_speech_tokens) { cudaFree(ctx->d_speech_tokens); ctx->d_speech_tokens = NULL; }
    if (ctx->d_prompt_token)  { cudaFree(ctx->d_prompt_token);  ctx->d_prompt_token = NULL; }
    if (ctx->d_prompt_feat)   { cudaFree(ctx->d_prompt_feat);   ctx->d_prompt_feat = NULL; }
    if (ctx->d_embedding)     { cudaFree(ctx->d_embedding);     ctx->d_embedding = NULL; }
    if (ctx->d_mu)            { cudaFree(ctx->d_mu);            ctx->d_mu = NULL; }
    if (ctx->d_spks)          { cudaFree(ctx->d_spks);          ctx->d_spks = NULL; }
    if (ctx->d_conds)         { cudaFree(ctx->d_conds);         ctx->d_conds = NULL; }
    if (ctx->d_x)             { cudaFree(ctx->d_x);             ctx->d_x = NULL; }
    if (ctx->d_dxdt)          { cudaFree(ctx->d_dxdt);          ctx->d_dxdt = NULL; }
    if (ctx->d_mel)           { cudaFree(ctx->d_mel);           ctx->d_mel = NULL; }
    if (ctx->d_f0)            { cudaFree(ctx->d_f0);            ctx->d_f0 = NULL; }
    if (ctx->d_phase_prefix)  { cudaFree(ctx->d_phase_prefix);  ctx->d_phase_prefix = NULL; }
    if (ctx->d_source)        { cudaFree(ctx->d_source);        ctx->d_source = NULL; }
    if (ctx->d_spec)          { cudaFree(ctx->d_spec);          ctx->d_spec = NULL; }
    if (ctx->d_irfft_frames)  { cudaFree(ctx->d_irfft_frames);  ctx->d_irfft_frames = NULL; }
    if (ctx->d_pcm_24k)       { cudaFree(ctx->d_pcm_24k);       ctx->d_pcm_24k = NULL; }
    if (ctx->d_pcm_16k)       { cudaFree(ctx->d_pcm_16k);       ctx->d_pcm_16k = NULL; }
    ctx->cap_tok = 0;
    ctx->cap_ptok = 0;
    ctx->scratch_vram_bytes = 0;
}

static int s3_ensure_scratch(S3GenCtx *ctx, int n_tok, int n_ptok) {
    if (n_tok <= ctx->cap_tok && n_ptok <= ctx->cap_ptok) return 0;

    int new_tok  = (n_tok > ctx->cap_tok) ? n_tok : ctx->cap_tok;
    int new_ptok = (n_ptok > ctx->cap_ptok) ? n_ptok : ctx->cap_ptok;
    if (new_tok < 256) new_tok = 256;
    if (new_ptok < 250) new_ptok = 250;

    s3_free_scratch(ctx);
    size_t acc = 0;
    size_t t_mel  = (size_t)new_tok * 2u;
    size_t t_tot  = (size_t)(new_ptok + new_tok) * 2u;
    size_t t_wav  = t_mel * (size_t)S3GEN_UPSAMPLE_SCALE;
    size_t t_stft = t_wav / (size_t)S3GEN_HOP + 1u;
    size_t t_16k  = (t_wav * 2u + 2u) / 3u;

    int err = 0;
    err |= s3_alloc_gpu((void **)&ctx->d_speech_tokens, (size_t)new_tok * sizeof(int64_t), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_prompt_token,  (size_t)new_ptok * sizeof(int64_t), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_prompt_feat,   (size_t)new_ptok * 2u * S3GEN_MEL_DIM * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_embedding,     (size_t)S3GEN_EMB_DIM * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_mu,            (size_t)S3GEN_MEL_DIM * t_tot * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_spks,          (size_t)S3GEN_MEL_DIM * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_conds,         (size_t)S3GEN_MEL_DIM * t_tot * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_x,             (size_t)S3GEN_MEL_DIM * t_tot * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_dxdt,          (size_t)S3GEN_MEL_DIM * t_tot * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_mel,           (size_t)S3GEN_MEL_DIM * t_mel * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_f0,            t_mel * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_phase_prefix,  t_mel * sizeof(double), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_source,        t_wav * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_spec,          18u * t_stft * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_irfft_frames,  t_stft * 16u * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_pcm_24k,       t_wav * sizeof(float), &acc);
    err |= s3_alloc_gpu((void **)&ctx->d_pcm_16k,       t_16k * sizeof(float), &acc);

    if (err != 0) { s3_free_scratch(ctx); return -1; }
    ctx->cap_tok = new_tok;
    ctx->cap_ptok = new_ptok;
    ctx->scratch_vram_bytes = acc;

    int max_h = (new_tok > new_ptok) ? new_tok : new_ptok;
    if (max_h > ctx->h_tok64_cap) {
        free(ctx->h_tok64);
        ctx->h_tok64 = (int64_t *)malloc((size_t)max_h * sizeof(int64_t));
        ctx->h_tok64_cap = ctx->h_tok64 ? max_h : 0;
        if (!ctx->h_tok64) return -2;
    }
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_s3gen_open(const char *plan_path) {
    if (!plan_path) return NULL;
    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return NULL;

    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size < (off_t)sizeof(AwcbHeaderV2)) { close(fd); return NULL; }

    void *base = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) { close(fd); return NULL; }

    AwcbHeaderV2 hdr;
    memcpy(&hdr, base, sizeof(AwcbHeaderV2));
    if (hdr.magic != AWCB_MAGIC || hdr.version != AWCB_VERSION ||
        hdr.enc_size == 0 || hdr.est_size == 0 || hdr.f0_size == 0 || hdr.hift_size == 0 ||
        hdr.enc_offset + hdr.enc_size > (uint64_t)st.st_size ||
        hdr.est_offset + hdr.est_size > (uint64_t)st.st_size ||
        hdr.f0_offset + hdr.f0_size > (uint64_t)st.st_size ||
        hdr.hift_offset + hdr.hift_size > (uint64_t)st.st_size) {
        munmap(base, (size_t)st.st_size);
        close(fd);
        return NULL;
    }

    S3GenCtx *ctx = (S3GenCtx *)calloc(1, sizeof(S3GenCtx));
    if (!ctx) { munmap(base, (size_t)st.st_size); close(fd); return NULL; }
    ctx->fd = fd;
    ctx->mmap_base = base;
    ctx->mmap_size = (size_t)st.st_size;
    ctx->hdr = hdr;
    return ctx;
}

extern "C" void awzeal_s3gen_unload(void *ctx_ptr) {
    if (!ctx_ptr) return;
    S3GenCtx *ctx = (S3GenCtx *)ctx_ptr;
    if (!ctx->loaded) return;

    s3_free_scratch(ctx);
    if (ctx->d_msource)   { cudaFree(ctx->d_msource);   ctx->d_msource = NULL; }
    if (ctx->d_hann16)    { cudaFree(ctx->d_hann16);    ctx->d_hann16 = NULL; }
    if (ctx->d_trim_fade) { cudaFree(ctx->d_trim_fade); ctx->d_trim_fade = NULL; }
    if (ctx->d_fir_2_3)   { cudaFree(ctx->d_fir_2_3);   ctx->d_fir_2_3 = NULL; }
    if (ctx->d_t_vals)    { cudaFree(ctx->d_t_vals);    ctx->d_t_vals = NULL; }

    if (ctx->hift_ctx)    { delete ctx->hift_ctx;    ctx->hift_ctx = NULL; }
    if (ctx->f0_ctx)      { delete ctx->f0_ctx;      ctx->f0_ctx = NULL; }
    if (ctx->est_ctx)     { delete ctx->est_ctx;     ctx->est_ctx = NULL; }
    if (ctx->enc_ctx)     { delete ctx->enc_ctx;     ctx->enc_ctx = NULL; }
    if (ctx->hift_engine) { delete ctx->hift_engine; ctx->hift_engine = NULL; }
    if (ctx->f0_engine)   { delete ctx->f0_engine;   ctx->f0_engine = NULL; }
    if (ctx->est_engine)  { delete ctx->est_engine;  ctx->est_engine = NULL; }
    if (ctx->enc_engine)  { delete ctx->enc_engine;  ctx->enc_engine = NULL; }
    if (ctx->runtime)     { delete ctx->runtime;     ctx->runtime = NULL; }
    if (ctx->stream)      { cudaStreamDestroy(ctx->stream); ctx->stream = NULL; }

    ctx->engine_vram_bytes = 0;
    ctx->last_n_24k = 0;
    ctx->last_n_16k = 0;
    ctx->loaded = 0;
}

extern "C" int awzeal_s3gen_load(void *ctx_ptr) {
    if (!ctx_ptr) return -1;
    S3GenCtx *ctx = (S3GenCtx *)ctx_ptr;
    if (ctx->loaded) return 0;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreate(&ctx->stream) != cudaSuccess) return -2;

    ctx->runtime = nvinfer1::createInferRuntime(g_trt_logger);
    if (!ctx->runtime) { ctx->loaded = 1; awzeal_s3gen_unload(ctx); return -3; }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;
    ctx->enc_engine  = ctx->runtime->deserializeCudaEngine(base + ctx->hdr.enc_offset,  (size_t)ctx->hdr.enc_size);
    ctx->est_engine  = ctx->runtime->deserializeCudaEngine(base + ctx->hdr.est_offset,  (size_t)ctx->hdr.est_size);
    ctx->f0_engine   = ctx->runtime->deserializeCudaEngine(base + ctx->hdr.f0_offset,   (size_t)ctx->hdr.f0_size);
    ctx->hift_engine = ctx->runtime->deserializeCudaEngine(base + ctx->hdr.hift_offset, (size_t)ctx->hdr.hift_size);
    if (!ctx->enc_engine || !ctx->est_engine || !ctx->f0_engine || !ctx->hift_engine) {
        ctx->loaded = 1; awzeal_s3gen_unload(ctx); return -4;
    }

    ctx->enc_ctx  = ctx->enc_engine->createExecutionContext();
    ctx->est_ctx  = ctx->est_engine->createExecutionContext();
    ctx->f0_ctx   = ctx->f0_engine->createExecutionContext();
    ctx->hift_ctx = ctx->hift_engine->createExecutionContext();
    if (!ctx->enc_ctx || !ctx->est_ctx || !ctx->f0_ctx || !ctx->hift_ctx) {
        ctx->loaded = 1; awzeal_s3gen_unload(ctx); return -5;
    }

    size_t c_acc = 0;
    float h_ms[10];
    for (int i = 0; i < 9; i++) h_ms[i] = ctx->hdr.msource_w[i];
    h_ms[9] = ctx->hdr.msource_b;

    float h_hann[16];
    for (int i = 0; i < 16; i++) h_hann[i] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * (float)i / 16.0f);

    float h_trim[S3GEN_TRIM_LEN];
    const int n_trim = S3GEN_TRIM_LEN / 2;
    for (int i = 0; i < n_trim; i++) h_trim[i] = 0.0f;
    for (int i = 0; i < n_trim; i++) {
        double theta = M_PI * (1.0 - (double)i / (double)(n_trim - 1));
        h_trim[n_trim + i] = (float)(0.5 * (cos(theta) + 1.0));
    }

    float h_fir[S3GEN_FIR_LEN];
    build_kaiser_sinc_2_3(h_fir);
    float h_tvals[3] = { 0.0f, 0.5f, 1.0f };

    int err = 0;
    err |= s3_alloc_gpu((void **)&ctx->d_msource,   sizeof(h_ms), &c_acc);
    err |= s3_alloc_gpu((void **)&ctx->d_hann16,    sizeof(h_hann), &c_acc);
    err |= s3_alloc_gpu((void **)&ctx->d_trim_fade, sizeof(h_trim), &c_acc);
    err |= s3_alloc_gpu((void **)&ctx->d_fir_2_3,   sizeof(h_fir), &c_acc);
    err |= s3_alloc_gpu((void **)&ctx->d_t_vals,    sizeof(h_tvals), &c_acc);
    if (err != 0) { ctx->loaded = 1; awzeal_s3gen_unload(ctx); return -6; }

    cudaMemcpy(ctx->d_msource,   h_ms,    sizeof(h_ms),    cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_hann16,    h_hann,  sizeof(h_hann),  cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_trim_fade, h_trim,  sizeof(h_trim),  cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_fir_2_3,   h_fir,   sizeof(h_fir),   cudaMemcpyHostToDevice);
    cudaMemcpy(ctx->d_t_vals,    h_tvals, sizeof(h_tvals), cudaMemcpyHostToDevice);

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (size_t)ctx->enc_engine->getDeviceMemorySizeV2()
               + (size_t)ctx->est_engine->getDeviceMemorySizeV2()
               + (size_t)ctx->f0_engine->getDeviceMemorySizeV2()
               + (size_t)ctx->hift_engine->getDeviceMemorySizeV2()
               + (size_t)ctx->hdr.enc_size + (size_t)ctx->hdr.est_size
               + (size_t)ctx->hdr.f0_size + (size_t)ctx->hdr.hift_size + c_acc;
    ctx->engine_vram_bytes = (delta > 0) ? delta : est;
    ctx->loaded = 1;
    return 0;
}

extern "C" int awzeal_s3gen_is_loaded(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    return ((S3GenCtx *)ctx_ptr)->loaded ? 1 : 0;
}

extern "C" size_t awzeal_s3gen_vram_bytes(void *ctx_ptr) {
    if (!ctx_ptr) return 0;
    S3GenCtx *ctx = (S3GenCtx *)ctx_ptr;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" void awzeal_s3gen_close(void *ctx_ptr) {
    if (!ctx_ptr) return;
    S3GenCtx *ctx = (S3GenCtx *)ctx_ptr;
    awzeal_s3gen_unload(ctx);
    free(ctx->h_tok64);
    if (ctx->mmap_base && ctx->mmap_size > 0) munmap(ctx->mmap_base, ctx->mmap_size);
    if (ctx->fd >= 0) close(ctx->fd);
    free(ctx);
}

extern "C" int awzeal_s3gen_infer_dev(
    void          *ctx_ptr,
    const int32_t *speech_tokens,
    int            n_speech_tokens,
    const int32_t *prompt_token,
    int            n_prompt_tokens,
    const float   *prompt_feat,
    int            n_prompt_frames,
    const float   *embedding,
    int            emb_dim,
    uint64_t       seed,
    void         **out_d_pcm_24k,
    int           *out_n_24k,
    void         **out_d_pcm_16k,
    int           *out_n_16k
) {
    if (!ctx_ptr || !speech_tokens || !prompt_token || !prompt_feat || !embedding) return -1;
    S3GenCtx *ctx = (S3GenCtx *)ctx_ptr;
    if (!ctx->loaded) return -2;
    if (n_speech_tokens < 4 || n_prompt_tokens <= 0 ||
        n_prompt_frames != 2 * n_prompt_tokens || emb_dim != S3GEN_EMB_DIM) {
        return -3;
    }

    if (s3_ensure_scratch(ctx, n_speech_tokens, n_prompt_tokens) != 0) return -4;

    int t_mel  = 2 * n_speech_tokens;
    int t_tot  = 2 * (n_prompt_tokens + n_speech_tokens);
    int t_wav  = t_mel * S3GEN_UPSAMPLE_SCALE;
    int t_stft = t_wav / S3GEN_HOP + 1;
    int t_16k  = (t_wav * 2 + 2) / 3;

    for (int i = 0; i < n_speech_tokens; i++) ctx->h_tok64[i] = (int64_t)speech_tokens[i];
    cudaMemcpyAsync(ctx->d_speech_tokens, ctx->h_tok64, (size_t)n_speech_tokens * sizeof(int64_t), cudaMemcpyHostToDevice, ctx->stream);
    for (int i = 0; i < n_prompt_tokens; i++) ctx->h_tok64[i] = (int64_t)prompt_token[i];
    cudaMemcpyAsync(ctx->d_prompt_token, ctx->h_tok64, (size_t)n_prompt_tokens * sizeof(int64_t), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_prompt_feat, prompt_feat, (size_t)n_prompt_frames * S3GEN_MEL_DIM * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);
    cudaMemcpyAsync(ctx->d_embedding, embedding, (size_t)S3GEN_EMB_DIM * sizeof(float), cudaMemcpyHostToDevice, ctx->stream);

    /* 1. Engine 0: UpsampleConformerEncoder -> mu, spks, conds */
    nvinfer1::Dims d_st{2, {1, n_speech_tokens}};
    nvinfer1::Dims d_pt{2, {1, n_prompt_tokens}};
    nvinfer1::Dims d_pf{3, {1, n_prompt_frames, S3GEN_MEL_DIM}};
    nvinfer1::Dims d_em{2, {1, S3GEN_EMB_DIM}};
    if (!ctx->enc_ctx->setInputShape("speech_tokens", d_st) ||
        !ctx->enc_ctx->setInputShape("prompt_token",  d_pt) ||
        !ctx->enc_ctx->setInputShape("prompt_feat",   d_pf) ||
        !ctx->enc_ctx->setInputShape("embedding",     d_em)) return -10;
    ctx->enc_ctx->setTensorAddress("speech_tokens", ctx->d_speech_tokens);
    ctx->enc_ctx->setTensorAddress("prompt_token",  ctx->d_prompt_token);
    ctx->enc_ctx->setTensorAddress("prompt_feat",   ctx->d_prompt_feat);
    ctx->enc_ctx->setTensorAddress("embedding",     ctx->d_embedding);
    ctx->enc_ctx->setTensorAddress("mu",            ctx->d_mu);
    ctx->enc_ctx->setTensorAddress("spks",          ctx->d_spks);
    ctx->enc_ctx->setTensorAddress("conds",         ctx->d_conds);
    if (!ctx->enc_ctx->enqueueV3(ctx->stream)) return -11;

    /* 2. Deterministic Gaussian noise x0 [1, 80, T_tot] */
    size_t x_elems = (size_t)S3GEN_MEL_DIM * (size_t)t_tot;
    uint64_t rng_seed = seed ? seed : 0x1337BEEFCAFEBABEULL;
    k_s3gen_fill_noise<<<(int)((x_elems + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->d_x, x_elems, rng_seed);

    /* 3. Engine 1: MeanFlow 2-step Euler (t=0.0->0.5, t=0.5->1.0) */
    nvinfer1::Dims d_xt{3, {1, S3GEN_MEL_DIM, t_tot}};
    nvinfer1::Dims d_sp{2, {1, S3GEN_MEL_DIM}};
    nvinfer1::Dims d_sc{1, {1}};
    if (!ctx->est_ctx->setInputShape("x",     d_xt) ||
        !ctx->est_ctx->setInputShape("mu",    d_xt) ||
        !ctx->est_ctx->setInputShape("spks",  d_sp) ||
        !ctx->est_ctx->setInputShape("conds", d_xt) ||
        !ctx->est_ctx->setInputShape("t",     d_sc) ||
        !ctx->est_ctx->setInputShape("r",     d_sc)) return -12;
    ctx->est_ctx->setTensorAddress("x",     ctx->d_x);
    ctx->est_ctx->setTensorAddress("mu",    ctx->d_mu);
    ctx->est_ctx->setTensorAddress("spks",  ctx->d_spks);
    ctx->est_ctx->setTensorAddress("conds", ctx->d_conds);
    ctx->est_ctx->setTensorAddress("dxdt",  ctx->d_dxdt);

    /* Step 1: t=0.0, r=0.5 */
    ctx->est_ctx->setTensorAddress("t", ctx->d_t_vals + 0);
    ctx->est_ctx->setTensorAddress("r", ctx->d_t_vals + 1);
    if (!ctx->est_ctx->enqueueV3(ctx->stream)) return -13;
    k_s3gen_euler_step<<<(int)((x_elems + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->d_x, ctx->d_dxdt, 0.5f, x_elems);

    /* Step 2: t=0.5, r=1.0 */
    ctx->est_ctx->setTensorAddress("t", ctx->d_t_vals + 1);
    ctx->est_ctx->setTensorAddress("r", ctx->d_t_vals + 2);
    if (!ctx->est_ctx->enqueueV3(ctx->stream)) return -14;
    k_s3gen_euler_step<<<(int)((x_elems + 255u) / 256u), 256, 0, ctx->stream>>>(ctx->d_x, ctx->d_dxdt, 0.5f, x_elems);

    /* 4. Slice generated mel (drop prompt prefix) */
    size_t mel_elems = (size_t)S3GEN_MEL_DIM * (size_t)t_mel;
    k_s3gen_slice_mel<<<(int)((mel_elems + 255u) / 256u), 256, 0, ctx->stream>>>(
        ctx->d_x, ctx->d_mel, t_tot, n_prompt_frames, t_mel
    );

    /* 5. Engine 2: F0 Predictor */
    nvinfer1::Dims d_mel{3, {1, S3GEN_MEL_DIM, t_mel}};
    if (!ctx->f0_ctx->setInputShape("mel", d_mel)) return -15;
    ctx->f0_ctx->setTensorAddress("mel", ctx->d_mel);
    ctx->f0_ctx->setTensorAddress("f0",  ctx->d_f0);
    if (!ctx->f0_ctx->enqueueV3(ctx->stream)) return -16;

    /* 6. CUDA SineGen Source Module */
    k_s3gen_f0_phase_prefix<<<1, 1, 0, ctx->stream>>>(ctx->d_f0, ctx->d_phase_prefix, t_mel);
    k_s3gen_source_gen<<<(t_wav + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->d_f0, ctx->d_phase_prefix, ctx->d_msource, ctx->d_source, t_mel, t_wav, rng_seed
    );

    /* 7. Engine 3: HiFT-GAN Decode */
    nvinfer1::Dims d_src{3, {1, 1, t_wav}};
    if (!ctx->hift_ctx->setInputShape("mel", d_mel) ||
        !ctx->hift_ctx->setInputShape("source", d_src)) return -17;
    ctx->hift_ctx->setTensorAddress("mel",    ctx->d_mel);
    ctx->hift_ctx->setTensorAddress("source", ctx->d_source);
    ctx->hift_ctx->setTensorAddress("spec",   ctx->d_spec);
    if (!ctx->hift_ctx->enqueueV3(ctx->stream)) return -18;

    /* 8. CUDA ISTFT(16, 4) + clamp + trim_fade -> d_pcm_24k */
    k_s3gen_irfft16<<<t_stft, 16, 0, ctx->stream>>>(ctx->d_spec, ctx->d_hann16, ctx->d_irfft_frames, t_stft);
    k_s3gen_ola_trim<<<(t_wav + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->d_irfft_frames, ctx->d_hann16, ctx->d_trim_fade, ctx->d_pcm_24k, t_stft, t_wav
    );

    /* 9. CUDA 24kHz -> 16kHz anti-aliased polyphase downsampler -> d_pcm_16k */
    k_s3gen_downsample_24k_to_16k<<<(t_16k + 255) / 256, 256, 0, ctx->stream>>>(
        ctx->d_pcm_24k, ctx->d_fir_2_3, ctx->d_pcm_16k, t_wav, t_16k
    );

    cudaStreamSynchronize(ctx->stream);
    if (cudaGetLastError() != cudaSuccess) return -19;

    ctx->last_n_24k = t_wav;
    ctx->last_n_16k = t_16k;
    if (out_d_pcm_24k) *out_d_pcm_24k = ctx->d_pcm_24k;
    if (out_n_24k)     *out_n_24k     = t_wav;
    if (out_d_pcm_16k) *out_d_pcm_16k = ctx->d_pcm_16k;
    if (out_n_16k)     *out_n_16k     = t_16k;
    return 0;
}

extern "C" int awzeal_s3gen_copy_pcm24k(void *ctx_ptr, float *host_out, int max_samples) {
    if (!ctx_ptr || !host_out || max_samples <= 0) return -1;
    S3GenCtx *ctx = (S3GenCtx *)ctx_ptr;
    if (!ctx->loaded || !ctx->d_pcm_24k || ctx->last_n_24k <= 0) return -2;
    int n = (ctx->last_n_24k < max_samples) ? ctx->last_n_24k : max_samples;
    if (cudaMemcpy(host_out, ctx->d_pcm_24k, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -3;
    }
    return n;
}
