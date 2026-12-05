/* awzeal_bio.cu -- Plane 1 Native TensorRT 10.13 + CUDA Biosignal, Wearables &
 * Ambient Presence Fusion Kernel (`libawzeal_bio.so`, `"AWBI"` v1 bundle,
 * RTX 5090 Blackwell SM_120 / Ada SM_89).
 *
 * Plane 1 ONLY (TCB invariant):
 *   - Pure CUDA + TensorRT 10.13 C++ runtime + POSIX mmap.
 *   - Zero PyTorch, zero onnxruntime, zero external ML libs at inference time.
 *
 * Target biosignal & ambient streams:
 *   - `aither-wear` Wear OS PPG / HRV / 6-DoF IMU
 *   - Webcam rPPG (remote photoplethysmography)
 *   - Wi-Fi CSI ambient presence & gesture sensing
 *
 * Single bundled `.plan` file ("AWBI" v1):
 *   128-byte header (magic="AWBI", version=1, optional encoder + required
 *                    1D-CNN/Transformer fusion engine offset/size pairs,
 *                    channel/window/fft/gesture geometry, sample rate, bandpass)
 *   + Engine 0: encoder (optional temporal feature encoder)
 *   + Engine 1: fusion  (1D-CNN + Transformer self-attention fusion head)
 *
 * Pipeline in VRAM (ZERO host round-trips between DSP, FFT, TRT & output fusion):
 *   1. H2D copy raw multi-modal signals [C, seq_len] -> d_raw
 *   2. CUDA k_bio_detrend_bandpass -> linear detrend + zero-phase bandpass +
 *      soft-floor normalization -> d_bp [C, W] + d_fused_in [C_max, W + F]
 *   3. CUDA k_bio_fft_power_and_cardiac -> Hann-windowed radix-2 Cooley-Tukey
 *      FFT in shared memory -> d_fft_power [C, F] + log1p(P) appended into
 *      d_fused_in + parabolic-interpolated cardiac BPM & peak-IBI HRV RMSSD
 *   4. Check atomic P0 preempt_flag -> abort cleanly (-100)
 *   5. (Optional) TRT encoder + TRT 1D-CNN/Transformer fusion -> d_trt_out
 *   6. CUDA k_bio_fuse_outputs -> fuses TRT logits with CUDA DSP priors ->
 *      {bpm, hrv_rmssd_ms, stress_score [0,1], presence_prob [0,1],
 *       gesture_class, gesture_probs[G], cardiac_snr, motion_energy, csi_energy}
 *   7. D2H copy compact result (+ optional FFT power spectrum)
 *
 * Build (inside a CUDA 12.9 + TensorRT 10.13 devel image):
 *   nvcc -O3 -shared -Xcompiler -fPIC \
 *     -gencode arch=compute_89,code=sm_89 -gencode arch=compute_120,code=sm_120 \
 *     -I/opt/awzeal/trtinc \
 *     src/cuda/awzeal_bio.cu /opt/awzeal/trtlibs/tensorrt_libs/libnvinfer.so.10 \
 *     -o build/libawzeal_bio.so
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

#define AWBI_MAGIC 0x49425741u /* "AWBI" little-endian */
#define AWBI_VERSION 1u
#define AWZEAL_BIO_ERR_PREEMPTED (-100)
#define AWBI_MAX_GESTURES 16
#define AWBI_MAX_WINDOW 1024

#define AWBI_MODALITY_PPG_WEAR (1u << 0)
#define AWBI_MODALITY_IMU_WEAR (1u << 1)
#define AWBI_MODALITY_RPPG_CAM (1u << 2)
#define AWBI_MODALITY_WIFI_CSI (1u << 3)
#define AWBI_MODALITY_ALL      (0x0Fu)

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

/* ============================================================================
 * 0. TRT Logger, AWBI v1 128-Byte Header & Output Struct
 * ============================================================================ */

class AwzealBioTrtLogger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char *msg) noexcept override {
        if (severity <= Severity::kERROR) {
            fprintf(stderr, "[awzeal_bio TRT ERR] %s\n", msg);
        }
    }
};

static AwzealBioTrtLogger g_bio_trt_logger;

struct AwbiHeaderV1 {
    uint32_t magic;           /* 0x49425741 ("AWBI") */
    uint32_t version;         /* 1 */
    uint64_t encoder_offset;  /* Engine 0: optional feature encoder */
    uint64_t encoder_size;
    uint64_t fusion_offset;   /* Engine 1: required 1D-CNN/Transformer fusion */
    uint64_t fusion_size;
    uint32_t max_channels;    /* C_max (default 16) */
    uint32_t window_len;      /* W (power of 2, default 256) */
    uint32_t fft_bins;        /* F (default 64) */
    uint32_t num_gestures;    /* G (default 6, max 16) */
    uint32_t modality_flags;  /* AWBI_MODALITY_* */
    uint32_t flags;           /* bit 0: fp16 */
    float    sample_rate_hz;  /* default 64.0f */
    float    bp_low_hz;       /* default 0.70f */
    float    bp_high_hz;      /* default 3.50f */
    float    presence_thresh; /* default 0.50f */
    float    norm_eps;        /* default 1e-4f */
    uint8_t  reserved[44];
};

static_assert(sizeof(AwbiHeaderV1) == 128, "AwbiHeaderV1 must be 128 bytes");

struct AwzealBioResult {
    float   bpm;
    float   hrv_rmssd_ms;
    float   stress_score;
    float   presence_prob;
    int32_t gesture_class;
    float   cardiac_snr;
    float   motion_energy;
    float   csi_energy;
    float   gesture_probs[AWBI_MAX_GESTURES];
};

struct BioCtx {
    int          fd;
    int          device_id;
    void        *mmap_base;
    size_t       mmap_size;
    AwbiHeaderV1 hdr;

    int                          loaded;
    int                          has_encoder;
    int                          enc_is_fp16;
    int                          fus_is_fp16;
    const char                  *enc_in_name;
    const char                  *enc_out_name;
    const char                  *fus_in_name;
    const char                  *fus_out_name;
    cudaStream_t                 stream;
    nvinfer1::IRuntime          *runtime;
    nvinfer1::ICudaEngine       *enc_engine;
    nvinfer1::IExecutionContext *enc_ctx;
    nvinfer1::ICudaEngine       *fus_engine;
    nvinfer1::IExecutionContext *fus_ctx;

    size_t engine_vram_bytes;
    size_t scratch_vram_bytes;

    /* GPU scratch buffers (allocated on load, freed on unload -> 0 MiB idle) */
    float           *d_raw;              /* [C_max, W] */
    float           *d_bp;               /* [C_max, W] */
    float           *d_fft_power;        /* [C_max, F] */
    float           *d_fused_in;         /* [C_max, W + F] */
    __half          *d_fused_in_f16;     /* [C_max, W + F] (if fp16) */
    float           *d_enc_out;          /* [C_max, W + F] (if has_encoder) */
    __half          *d_enc_out_f16;      /* [C_max, W + F] (if has_encoder && fp16) */
    float           *d_trt_out;          /* [3 + G] */
    __half          *d_trt_out_f16;      /* [3 + G] (if fp16) */
    float           *d_chan_rms;         /* [C_max] */
    float           *d_chan_peak;        /* [C_max] */
    float           *d_chan_band_power;  /* [C_max * 4] */
    float           *d_cardiac_stats;    /* [4]: bpm, hrv_rmssd_ms, cardiac_snr, valid_peaks */
    AwzealBioResult *d_result;           /* [1] */
};

/* ============================================================================
 * 1. CUDA Kernels: Detrend + Bandpass, Radix-2 FFT + Cardiac/HRV, Output Fusion
 * ============================================================================ */

/* Per-channel linear detrend + zero-phase bandpass + soft-floor normalization.
 * Grid: (channels,), Block: (256,)
 */
__global__ void k_bio_detrend_bandpass(
    const float *__restrict__ d_raw,       /* [channels, seq_len] */
    float       *__restrict__ d_bp,        /* [C_max, W] */
    float       *__restrict__ d_fused_in,  /* [C_max, W + F] */
    __half      *__restrict__ d_fused_f16, /* optional [C_max, W + F] */
    float       *__restrict__ d_chan_rms,  /* [C_max] */
    float       *__restrict__ d_chan_peak, /* [C_max] */
    int          seq_len,
    int          window_len,
    int          stride_t,                 /* W + F */
    float        sample_rate_hz,
    float        bp_low_hz,
    float        norm_eps
) {
    int c = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    const float *src = d_raw + (size_t)c * (size_t)seq_len;
    float *bp_dst = d_bp + (size_t)c * (size_t)window_len;
    float *in_dst = d_fused_in + (size_t)c * (size_t)stride_t;
    __half *in_f16 = d_fused_f16 ? (d_fused_f16 + (size_t)c * (size_t)stride_t) : nullptr;

    __shared__ float s_buf[AWBI_MAX_WINDOW];
    __shared__ float s_hp[AWBI_MAX_WINDOW];
    __shared__ float s_sum_y[256];
    __shared__ float s_sum_ty[256];

    int pad = window_len - seq_len;
    float first_v = src[0];
    if (!(first_v == first_v)) first_v = 0.0f;

    /* 1. Right-align & edge-pad into shared memory, accumulate linear trend sums */
    float ly = 0.0f;
    float lty = 0.0f;
    for (int t = tid; t < window_len; t += bdim) {
        float v = (t < pad) ? first_v : src[t - pad];
        if (!(v == v)) v = 0.0f;
        s_buf[t] = v;
        ly += v;
        lty += (float)t * v;
    }
    s_sum_y[tid] = ly;
    s_sum_ty[tid] = lty;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum_y[tid] += s_sum_y[tid + s];
            s_sum_ty[tid] += s_sum_ty[tid + s];
        }
        __syncthreads();
    }

    float n = (float)window_len;
    float mean_t = 0.5f * (n - 1.0f);
    float mean_y = s_sum_y[0] / n;
    float var_t = (n * n - 1.0f) / 12.0f;
    float cov_ty = (s_sum_ty[0] / n) - mean_t * mean_y;
    float slope = (var_t > 1e-6f) ? (cov_ty / var_t) : 0.0f;
    float intercept = mean_y - slope * mean_t;

    /* Remove linear trend */
    for (int t = tid; t < window_len; t += bdim) {
        s_buf[t] = s_buf[t] - (intercept + slope * (float)t);
    }
    __syncthreads();

    /* 2. Zero-phase high-pass via centered moving-average subtraction */
    float fs = (sample_rate_hz > 1.0f) ? sample_rate_hz : 64.0f;
    float f_lo = (bp_low_hz > 0.1f) ? bp_low_hz : 0.7f;
    int half_hp = (int)(fs / (2.0f * f_lo));
    if (half_hp < 3) half_hp = 3;
    if (half_hp > window_len / 4) half_hp = window_len / 4;

    for (int t = tid; t < window_len; t += bdim) {
        int lo = t - half_hp;
        int hi = t + half_hp;
        if (lo < 0) lo = 0;
        if (hi >= window_len) hi = window_len - 1;
        float acc = 0.0f;
        int cnt = hi - lo + 1;
        for (int k = lo; k <= hi; k++) {
            acc += s_buf[k];
        }
        s_hp[t] = s_buf[t] - acc / (float)cnt;
    }
    __syncthreads();

    /* 3. Zero-phase 5-tap Gaussian/binomial low-pass [1, 4, 6, 4, 1] / 16 */
    float lsq = 0.0f;
    float lpk = 0.0f;
    for (int t = tid; t < window_len; t += bdim) {
        int tm2 = (t >= 2) ? (t - 2) : 0;
        int tm1 = (t >= 1) ? (t - 1) : 0;
        int tp1 = (t + 1 < window_len) ? (t + 1) : (window_len - 1);
        int tp2 = (t + 2 < window_len) ? (t + 2) : (window_len - 1);
        float y = (s_hp[tm2] + 4.0f * s_hp[tm1] + 6.0f * s_hp[t] + 4.0f * s_hp[tp1] + s_hp[tp2]) * (1.0f / 16.0f);
        s_buf[t] = y;
        bp_dst[t] = y;
        lsq += y * y;
        float ay = fabsf(y);
        if (ay > lpk) lpk = ay;
    }
    s_sum_y[tid] = lsq;
    s_sum_ty[tid] = lpk;
    __syncthreads();

    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum_y[tid] += s_sum_y[tid + s];
            if (s_sum_ty[tid + s] > s_sum_ty[tid]) s_sum_ty[tid] = s_sum_ty[tid + s];
        }
        __syncthreads();
    }

    float rms = sqrtf(s_sum_y[0] / n);
    if (tid == 0) {
        d_chan_rms[c] = rms;
        d_chan_peak[c] = s_sum_ty[0];
    }

    /* Soft-floor normalization preserves zero/quiet channels without blowing up noise */
    float denom = sqrtf(rms * rms + fmaxf(norm_eps, 1e-4f));
    float inv_d = 1.0f / denom;
    for (int t = tid; t < window_len; t += bdim) {
        float zn = s_buf[t] * inv_d;
        in_dst[t] = zn;
        if (in_f16) in_f16[t] = __float2half(zn);
    }
}

/* Per-channel Hann-windowed radix-2 FFT power spectrum + cardiac BPM/HRV RMSSD.
 * Grid: (channels,), Block: (256,)
 */
__global__ void k_bio_fft_power_and_cardiac(
    const float *__restrict__ d_bp,              /* [C_max, W] */
    float       *__restrict__ d_fft_power,       /* [C_max, F] */
    float       *__restrict__ d_fused_in,        /* [C_max, W + F] */
    __half      *__restrict__ d_fused_f16,       /* optional [C_max, W + F] */
    float       *__restrict__ d_chan_band_power, /* [C_max * 4] */
    float       *__restrict__ d_cardiac_stats,   /* [4]: bpm, rmssd_ms, snr, peaks */
    int          window_len,
    int          fft_bins,
    int          stride_t,                       /* W + F */
    float        sample_rate_hz,
    float        bp_low_hz,
    float        bp_high_hz,
    int          ppg_channel
) {
    int c = (int)blockIdx.x;
    int tid = (int)threadIdx.x;
    int bdim = (int)blockDim.x;

    const float *src = d_bp + (size_t)c * (size_t)window_len;
    float *p_dst = d_fft_power + (size_t)c * (size_t)fft_bins;
    float *in_dst = d_fused_in + (size_t)c * (size_t)stride_t + (size_t)window_len;
    __half *in_f16 = d_fused_f16 ? (d_fused_f16 + (size_t)c * (size_t)stride_t + (size_t)window_len) : nullptr;

    __shared__ float s_re[AWBI_MAX_WINDOW];
    __shared__ float s_im[AWBI_MAX_WINDOW];

    int N = window_len;
    int is_pow2 = (N > 0) && ((N & (N - 1)) == 0);
    int log2n = 0;
    if (is_pow2) {
        int tmp = N;
        while (tmp > 1) { tmp >>= 1; log2n++; }
    }

    float inv_nm1 = (N > 1) ? (1.0f / (float)(N - 1)) : 1.0f;

    if (is_pow2) {
        /* Load Hann-windowed signal in bit-reversed order for iterative Cooley-Tukey FFT */
        for (int i = tid; i < N; i += bdim) {
            float w = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i * inv_nm1));
            int rev = 0;
            int x = i;
            for (int b = 0; b < log2n; b++) {
                rev = (rev << 1) | (x & 1);
                x >>= 1;
            }
            s_re[rev] = src[i] * w;
            s_im[rev] = 0.0f;
        }
        __syncthreads();

        for (int len = 2; len <= N; len <<= 1) {
            int half = len >> 1;
            float ang_step = -2.0f * (float)M_PI / (float)len;
            int num_pairs = N >> 1;
            for (int p = tid; p < num_pairs; p += bdim) {
                int group = p / half;
                int j = p - group * half;
                int idx0 = group * len + j;
                int idx1 = idx0 + half;
                float ang = ang_step * (float)j;
                float wr = cosf(ang);
                float wi = sinf(ang);

                float tr = wr * s_re[idx1] - wi * s_im[idx1];
                float ti = wr * s_im[idx1] + wi * s_re[idx1];
                float ur = s_re[idx0];
                float ui = s_im[idx0];

                s_re[idx0] = ur + tr;
                s_im[idx0] = ui + ti;
                s_re[idx1] = ur - tr;
                s_im[idx1] = ui - ti;
            }
            __syncthreads();
        }

        float inv_n = 1.0f / (float)N;
        for (int k = tid; k < fft_bins; k += bdim) {
            float pwr = 0.0f;
            if (k <= N / 2) {
                float re = s_re[k];
                float im = s_im[k];
                pwr = (re * re + im * im) * inv_n;
            }
            p_dst[k] = pwr;
            float lp = log1pf(pwr);
            in_dst[k] = lp;
            if (in_f16) in_f16[k] = __float2half(lp);
        }
    } else {
        /* Fallback direct DFT for non-power-of-2 windows */
        float inv_n = 1.0f / (float)(N > 0 ? N : 1);
        for (int k = tid; k < fft_bins; k += bdim) {
            float re = 0.0f;
            float im = 0.0f;
            float freq_step = -2.0f * (float)M_PI * (float)k * inv_n;
            for (int i = 0; i < N; i++) {
                float w = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i * inv_nm1));
                float v = src[i] * w;
                float ang = freq_step * (float)i;
                re += v * cosf(ang);
                im += v * sinf(ang);
            }
            float pwr = (re * re + im * im) * inv_n;
            p_dst[k] = pwr;
            float lp = log1pf(pwr);
            in_dst[k] = lp;
            if (in_f16) in_f16[k] = __float2half(lp);
        }
    }
    __syncthreads();

    /* Thread 0 summarizes band powers + cardiac BPM & HRV RMSSD for PPG channel */
    if (tid == 0) {
        float fs = (sample_rate_hz > 1.0f) ? sample_rate_hz : 64.0f;
        float df = fs / (float)N;
        int k_lo = (int)ceilf(bp_low_hz / df);
        int k_hi = (int)floorf(bp_high_hz / df);
        if (k_lo < 1) k_lo = 1;
        if (k_hi >= fft_bins) k_hi = fft_bins - 1;

        float p_cardiac = 0.0f;
        float p_motion  = 0.0f;
        float p_total   = 0.0f;
        int   best_k    = k_lo;
        float best_p    = -1.0f;

        for (int k = 1; k < fft_bins; k++) {
            float f = (float)k * df;
            float p = p_dst[k];
            p_total += p;
            if (f >= 0.5f && f <= 8.0f) {
                p_motion += p;
            }
            if (k >= k_lo && k <= k_hi) {
                p_cardiac += p;
                if (p > best_p) {
                    best_p = p;
                    best_k = k;
                }
            }
        }

        /* 3-point parabolic interpolation around spectral peak for sub-bin BPM precision */
        float peak_k = (float)best_k;
        if (best_k > 1 && best_k + 1 < fft_bins) {
            float y_m = logf(fmaxf(p_dst[best_k - 1], 1e-12f));
            float y_0 = logf(fmaxf(p_dst[best_k],     1e-12f));
            float y_p = logf(fmaxf(p_dst[best_k + 1], 1e-12f));
            float denom = (y_m - 2.0f * y_0 + y_p);
            if (fabsf(denom) > 1e-6f) {
                float delta = 0.5f * (y_m - y_p) / denom;
                if (delta > -0.5f && delta < 0.5f) {
                    peak_k += delta;
                }
            }
        }
        float peak_hz = peak_k * df;

        d_chan_band_power[c * 4 + 0] = p_cardiac;
        d_chan_band_power[c * 4 + 1] = p_motion;
        d_chan_band_power[c * 4 + 2] = p_total;
        d_chan_band_power[c * 4 + 3] = peak_hz;

        if (c == ppg_channel) {
            float noise_bins = (float)(k_hi - k_lo > 2 ? (k_hi - k_lo - 1) : 1);
            float avg_other = fmaxf((p_cardiac - best_p) / noise_bins, 1e-7f);
            float snr = (best_p > 1e-5f) ? (best_p / avg_other) : 0.0f;
            float bpm = (best_p > 1e-4f && snr > 1.2f) ? (peak_hz * 60.0f) : 0.0f;

            /* Systolic peak detection with parabolic sub-sample refinement for HRV RMSSD */
            float sum_sq = 0.0f;
            for (int t = 0; t < N; t++) sum_sq += src[t] * src[t];
            float rms = sqrtf(sum_sq / (float)N);
            float thresh = 0.35f * rms;
            int min_dist = (int)(0.30f * fs);
            if (min_dist < 2) min_dist = 2;

            float peak_times[64];
            int num_peaks = 0;
            int last_pk = -min_dist;
            for (int t = 1; t < N - 1 && num_peaks < 64; t++) {
                float v = src[t];
                if (v > thresh && v >= src[t - 1] && v > src[t + 1] && (t - last_pk) >= min_dist) {
                    float ym = src[t - 1];
                    float y0 = v;
                    float yp = src[t + 1];
                    float d = (ym - 2.0f * y0 + yp);
                    float off = (fabsf(d) > 1e-6f) ? (0.5f * (ym - yp) / d) : 0.0f;
                    if (off < -0.5f) off = -0.5f;
                    if (off >  0.5f) off =  0.5f;
                    peak_times[num_peaks++] = ((float)t + off) / fs;
                    last_pk = t;
                }
            }

            float rmssd_ms = 0.0f;
            if (num_peaks >= 3) {
                float sum_diff_sq = 0.0f;
                int n_diffs = 0;
                float prev_rr = peak_times[1] - peak_times[0];
                for (int i = 2; i < num_peaks; i++) {
                    float rr = peak_times[i] - peak_times[i - 1];
                    if (rr >= 0.28f && rr <= 1.60f && prev_rr >= 0.28f && prev_rr <= 1.60f) {
                        float diff = rr - prev_rr;
                        sum_diff_sq += diff * diff;
                        n_diffs++;
                    }
                    prev_rr = rr;
                }
                if (n_diffs > 0) {
                    rmssd_ms = sqrtf(sum_diff_sq / (float)n_diffs) * 1000.0f;
                }
            }
            if (rmssd_ms < 0.0f) rmssd_ms = 0.0f;
            if (rmssd_ms > 300.0f) rmssd_ms = 300.0f;

            d_cardiac_stats[0] = bpm;
            d_cardiac_stats[1] = rmssd_ms;
            d_cardiac_stats[2] = snr;
            d_cardiac_stats[3] = (float)num_peaks;
        }
    }
}

__device__ static inline float bio_sigmoid(float x) {
    if (x > 20.0f) return 1.0f;
    if (x < -20.0f) return 0.0f;
    return 1.0f / (1.0f + expf(-x));
}

/* Fuse TRT 1D-CNN/Transformer output logits with CUDA DSP cardiac/IMU/CSI priors.
 * Grid: (1,), Block: (1,)
 */
__global__ void k_bio_fuse_outputs(
    const float     *__restrict__ d_trt_f32,
    const __half    *__restrict__ d_trt_f16,
    const float     *__restrict__ d_chan_rms,
    const float     *__restrict__ d_chan_band_power,
    const float     *__restrict__ d_cardiac_stats,
    AwzealBioResult *__restrict__ d_out,
    int              channels,
    int              num_gestures,
    int              ppg_channel,
    int              imu_start,
    int              imu_count,
    int              csi_start,
    int              csi_count
) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;

    int G = (num_gestures > 0 && num_gestures <= AWBI_MAX_GESTURES) ? num_gestures : 6;
    auto rd = [&](int idx) -> float {
        float v = d_trt_f16 ? __half2float(d_trt_f16[idx]) : d_trt_f32[idx];
        return (v == v) ? v : 0.0f;
    };

    float trt_stress_logit   = rd(0);
    float trt_presence_logit = rd(1);
    float trt_bpm_delta      = rd(2);

    float raw_bpm   = d_cardiac_stats[0];
    float rmssd_ms  = d_cardiac_stats[1];
    float snr       = d_cardiac_stats[2];

    /* Aggregate IMU motion energy & Wi-Fi CSI presence energy */
    float imu_e = 0.0f;
    int imu_n = 0;
    for (int c = imu_start; c < imu_start + imu_count && c < channels; c++) {
        imu_e += d_chan_rms[c];
        imu_n++;
    }
    if (imu_n > 0) imu_e /= (float)imu_n;

    float csi_e = 0.0f;
    int csi_n = 0;
    for (int c = csi_start; c < csi_start + csi_count && c < channels; c++) {
        csi_e += d_chan_rms[c];
        csi_n++;
    }
    if (csi_n > 0) csi_e /= (float)csi_n;

    float ppg_e = (ppg_channel >= 0 && ppg_channel < channels) ? d_chan_rms[ppg_channel] : 0.0f;

    /* Bounded TRT residual refinement on BPM when cardiac signal is present */
    float bpm = raw_bpm;
    if (bpm > 0.0f) {
        float delta = tanhf(trt_bpm_delta) * 0.35f;
        bpm = fminf(fmaxf(bpm + delta, 30.0f), 220.0f);
    }

    /* Stress score in [0, 1]: fuses TRT logit with physiological HR / HRV / motion prior */
    float hr_prior = (bpm > 0.0f) ? ((bpm - 72.0f) * 0.03f) : 0.0f;
    float hrv_prior = (rmssd_ms > 0.0f) ? ((45.0f - rmssd_ms) * 0.015f) : 0.0f;
    float stress_score = bio_sigmoid(0.35f * trt_stress_logit + hr_prior + hrv_prior + 0.25f * imu_e);

    /* Presence probability in [0, 1]: fuses TRT logit with multi-modal signal energy */
    float signal_score = 3.5f * csi_e + 2.5f * ppg_e + 1.5f * imu_e + (snr > 2.5f ? 1.5f : 0.0f);
    float presence_prob = bio_sigmoid(0.30f * trt_presence_logit + signal_score - 1.8f);

    /* Gesture logits + softmax */
    float logits[AWBI_MAX_GESTURES];
    float max_l = -1e30f;
    float gesture_energy = imu_e + 0.8f * csi_e;
    for (int g = 0; g < G; g++) {
        float lg = rd(3 + g);
        if (g == 0) {
            /* Class 0 ("none"): favored when motion & CSI Doppler energy are low */
            lg += (gesture_energy < 0.20f) ? 2.5f : -1.5f * gesture_energy;
        } else {
            /* Active gesture classes: boosted when motion/CSI energy is strong */
            lg += (gesture_energy >= 0.20f) ? (0.8f * gesture_energy) : -1.0f;
        }
        logits[g] = lg;
        if (lg > max_l) max_l = lg;
    }

    float sum_exp = 0.0f;
    for (int g = 0; g < G; g++) {
        float e = expf(logits[g] - max_l);
        logits[g] = e;
        sum_exp += e;
    }
    float inv_se = (sum_exp > 1e-12f) ? (1.0f / sum_exp) : (1.0f / (float)G);
    int best_g = 0;
    float best_prob = -1.0f;
    for (int g = 0; g < AWBI_MAX_GESTURES; g++) {
        if (g < G) {
            float p = logits[g] * inv_se;
            d_out->gesture_probs[g] = p;
            if (p > best_prob) {
                best_prob = p;
                best_g = g;
            }
        } else {
            d_out->gesture_probs[g] = 0.0f;
        }
    }

    d_out->bpm           = bpm;
    d_out->hrv_rmssd_ms  = rmssd_ms;
    d_out->stress_score  = stress_score;
    d_out->presence_prob = presence_prob;
    d_out->gesture_class = best_g;
    d_out->cardiac_snr   = snr;
    d_out->motion_energy = imu_e;
    d_out->csi_energy    = csi_e;
}

/* ============================================================================
 * 2. TRT Helpers, Lifecycle & On-Demand VRAM Management
 * ============================================================================ */

static int bio_engine_has_tensor(nvinfer1::ICudaEngine *eng, const char *name) {
    if (!eng || !name) return 0;
    int n = eng->getNbIOTensors();
    for (int i = 0; i < n; i++) {
        const char *tn = eng->getIOTensorName(i);
        if (tn && strcmp(tn, name) == 0) return 1;
    }
    return 0;
}

static const char *bio_find_io_tensor(
    nvinfer1::ICudaEngine *eng,
    nvinfer1::TensorIOMode mode,
    const char            *preferred
) {
    if (!eng) return nullptr;
    if (preferred && bio_engine_has_tensor(eng, preferred) &&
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

static int bio_maybe_set_shape(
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

static inline int bio_check_preempt(const int *preempt_flag) {
    if (!preempt_flag) return 0;
    return __atomic_load_n(preempt_flag, __ATOMIC_ACQUIRE) != 0 ? 1 : 0;
}

static void bio_free_gpu(BioCtx *ctx) {
    if (!ctx) return;
    if (ctx->stream) cudaStreamSynchronize(ctx->stream);

    if (ctx->d_raw)             { cudaFree(ctx->d_raw);             ctx->d_raw = nullptr; }
    if (ctx->d_bp)              { cudaFree(ctx->d_bp);              ctx->d_bp = nullptr; }
    if (ctx->d_fft_power)       { cudaFree(ctx->d_fft_power);       ctx->d_fft_power = nullptr; }
    if (ctx->d_fused_in)        { cudaFree(ctx->d_fused_in);        ctx->d_fused_in = nullptr; }
    if (ctx->d_fused_in_f16)    { cudaFree(ctx->d_fused_in_f16);    ctx->d_fused_in_f16 = nullptr; }
    if (ctx->d_enc_out)         { cudaFree(ctx->d_enc_out);         ctx->d_enc_out = nullptr; }
    if (ctx->d_enc_out_f16)     { cudaFree(ctx->d_enc_out_f16);     ctx->d_enc_out_f16 = nullptr; }
    if (ctx->d_trt_out)         { cudaFree(ctx->d_trt_out);         ctx->d_trt_out = nullptr; }
    if (ctx->d_trt_out_f16)     { cudaFree(ctx->d_trt_out_f16);     ctx->d_trt_out_f16 = nullptr; }
    if (ctx->d_chan_rms)        { cudaFree(ctx->d_chan_rms);        ctx->d_chan_rms = nullptr; }
    if (ctx->d_chan_peak)       { cudaFree(ctx->d_chan_peak);       ctx->d_chan_peak = nullptr; }
    if (ctx->d_chan_band_power) { cudaFree(ctx->d_chan_band_power); ctx->d_chan_band_power = nullptr; }
    if (ctx->d_cardiac_stats)   { cudaFree(ctx->d_cardiac_stats);   ctx->d_cardiac_stats = nullptr; }
    if (ctx->d_result)          { cudaFree(ctx->d_result);          ctx->d_result = nullptr; }

    delete ctx->fus_ctx;    ctx->fus_ctx = nullptr;
    delete ctx->fus_engine; ctx->fus_engine = nullptr;
    delete ctx->enc_ctx;    ctx->enc_ctx = nullptr;
    delete ctx->enc_engine; ctx->enc_engine = nullptr;
    delete ctx->runtime;    ctx->runtime = nullptr;

    if (ctx->stream) { cudaStreamDestroy(ctx->stream); ctx->stream = nullptr; }

    ctx->engine_vram_bytes  = 0;
    ctx->scratch_vram_bytes = 0;
    ctx->loaded = 0;
}

static int bio_load_gpu(BioCtx *ctx) {
    if (!ctx || !ctx->mmap_base) return -1;
    if (ctx->loaded) return 0;

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -2;

    size_t free_before = 0, total_mem = 0;
    cudaMemGetInfo(&free_before, &total_mem);

    if (cudaStreamCreateWithFlags(&ctx->stream, cudaStreamNonBlocking) != cudaSuccess) {
        return -3;
    }

    ctx->runtime = nvinfer1::createInferRuntime(g_bio_trt_logger);
    if (!ctx->runtime) {
        bio_free_gpu(ctx);
        return -4;
    }

    const uint8_t *base = (const uint8_t *)ctx->mmap_base;

    /* Engine 0: optional temporal encoder */
    ctx->has_encoder = 0;
    ctx->enc_is_fp16 = 0;
    if (ctx->hdr.encoder_size > 0) {
        ctx->enc_engine = ctx->runtime->deserializeCudaEngine(
            base + ctx->hdr.encoder_offset, (size_t)ctx->hdr.encoder_size
        );
        if (!ctx->enc_engine) { bio_free_gpu(ctx); return -5; }
        ctx->enc_ctx = ctx->enc_engine->createExecutionContext();
        if (!ctx->enc_ctx) { bio_free_gpu(ctx); return -6; }
        ctx->enc_in_name  = bio_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kINPUT, "x");
        ctx->enc_out_name = bio_find_io_tensor(ctx->enc_engine, nvinfer1::TensorIOMode::kOUTPUT, "feat");
        if (!ctx->enc_in_name || !ctx->enc_out_name) { bio_free_gpu(ctx); return -7; }
        ctx->enc_is_fp16 = (ctx->enc_engine->getTensorDataType(ctx->enc_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;
        ctx->has_encoder = 1;
    }

    /* Engine 1: required 1D-CNN/Transformer fusion engine */
    ctx->fus_engine = ctx->runtime->deserializeCudaEngine(
        base + ctx->hdr.fusion_offset, (size_t)ctx->hdr.fusion_size
    );
    if (!ctx->fus_engine) { bio_free_gpu(ctx); return -8; }
    ctx->fus_ctx = ctx->fus_engine->createExecutionContext();
    if (!ctx->fus_ctx) { bio_free_gpu(ctx); return -9; }
    ctx->fus_in_name  = bio_find_io_tensor(ctx->fus_engine, nvinfer1::TensorIOMode::kINPUT, "x");
    ctx->fus_out_name = bio_find_io_tensor(ctx->fus_engine, nvinfer1::TensorIOMode::kOUTPUT, "fusion_out");
    if (!ctx->fus_in_name || !ctx->fus_out_name) { bio_free_gpu(ctx); return -10; }
    ctx->fus_is_fp16 = (ctx->fus_engine->getTensorDataType(ctx->fus_in_name) == nvinfer1::DataType::kHALF) ? 1 : 0;

    /* Allocate VRAM scratch buffers */
    size_t C = (size_t)ctx->hdr.max_channels;
    size_t W = (size_t)ctx->hdr.window_len;
    size_t F = (size_t)ctx->hdr.fft_bins;
    size_t G = (size_t)ctx->hdr.num_gestures;
    size_t T = W + F;

    size_t cw_f32  = C * W * sizeof(float);
    size_t cf_f32  = C * F * sizeof(float);
    size_t ct_f32  = C * T * sizeof(float);
    size_t ct_f16  = C * T * sizeof(__half);
    size_t out_f32 = (3u + G) * sizeof(float);
    size_t out_f16 = (3u + G) * sizeof(__half);
    size_t c_f32   = C * sizeof(float);
    size_t c4_f32  = C * 4u * sizeof(float);

    if (cudaMalloc(&ctx->d_raw, cw_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_bp, cw_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_fft_power, cf_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_fused_in, ct_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_trt_out, out_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_rms, c_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_peak, c_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_chan_band_power, c4_f32) != cudaSuccess ||
        cudaMalloc(&ctx->d_cardiac_stats, 4u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&ctx->d_result, sizeof(AwzealBioResult)) != cudaSuccess) {
        bio_free_gpu(ctx);
        return -11;
    }

    size_t scratch = 2u * cw_f32 + cf_f32 + ct_f32 + out_f32 + 2u * c_f32 + c4_f32 + 4u * sizeof(float) + sizeof(AwzealBioResult);

    if (ctx->fus_is_fp16 || ctx->enc_is_fp16) {
        if (cudaMalloc(&ctx->d_fused_in_f16, ct_f16) != cudaSuccess ||
            cudaMalloc(&ctx->d_trt_out_f16, out_f16) != cudaSuccess) {
            bio_free_gpu(ctx);
            return -12;
        }
        scratch += ct_f16 + out_f16;
    }

    if (ctx->has_encoder) {
        if (cudaMalloc(&ctx->d_enc_out, ct_f32) != cudaSuccess) {
            bio_free_gpu(ctx);
            return -13;
        }
        scratch += ct_f32;
        if (ctx->enc_is_fp16 || ctx->fus_is_fp16) {
            if (cudaMalloc(&ctx->d_enc_out_f16, ct_f16) != cudaSuccess) {
                bio_free_gpu(ctx);
                return -14;
            }
            scratch += ct_f16;
        }
    }

    ctx->scratch_vram_bytes = scratch;

    size_t free_after = 0;
    cudaMemGetInfo(&free_after, &total_mem);
    size_t delta = (free_before > free_after) ? (free_before - free_after) : 0;
    size_t est = (ctx->enc_engine ? (size_t)ctx->enc_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.encoder_size : 0u)
               + (size_t)ctx->fus_engine->getDeviceMemorySizeV2() + (size_t)ctx->hdr.fusion_size;
    ctx->engine_vram_bytes = (delta > ctx->scratch_vram_bytes) ? (delta - ctx->scratch_vram_bytes) : est;
    ctx->loaded = 1;
    return 0;
}

/* ============================================================================
 * 3. Public C ABI
 * ============================================================================ */

extern "C" void *awzeal_bio_load(const char *plan_path, int device_id) {
    if (!plan_path) return nullptr;

    int fd = open(plan_path, O_RDONLY);
    if (fd < 0) return nullptr;

    struct stat st;
    if (fstat(fd, &st) != 0 || (size_t)st.st_size < sizeof(AwbiHeaderV1)) {
        close(fd);
        return nullptr;
    }

    size_t fsz = (size_t)st.st_size;
    void *base = mmap(nullptr, fsz, PROT_READ, MAP_PRIVATE, fd, 0);
    if (base == MAP_FAILED) {
        close(fd);
        return nullptr;
    }

    AwbiHeaderV1 hdr;
    memcpy(&hdr, base, sizeof(AwbiHeaderV1));
    if (hdr.magic != AWBI_MAGIC || hdr.version != AWBI_VERSION ||
        hdr.fusion_size == 0 ||
        hdr.fusion_offset + hdr.fusion_size > fsz ||
        (hdr.encoder_size > 0 && hdr.encoder_offset + hdr.encoder_size > fsz) ||
        hdr.max_channels == 0 || hdr.window_len == 0 || hdr.window_len > AWBI_MAX_WINDOW ||
        hdr.fft_bins == 0 || hdr.num_gestures == 0 || hdr.num_gestures > AWBI_MAX_GESTURES) {
        munmap(base, fsz);
        close(fd);
        return nullptr;
    }

    BioCtx *ctx = (BioCtx *)calloc(1, sizeof(BioCtx));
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

    if (bio_load_gpu(ctx) != 0) {
        munmap(base, fsz);
        close(fd);
        free(ctx);
        return nullptr;
    }

    return (void *)ctx;
}

extern "C" int awzeal_bio_reload(void *handle) {
    if (!handle) return -1;
    return bio_load_gpu((BioCtx *)handle);
}

extern "C" int awzeal_bio_is_loaded(void *handle) {
    if (!handle) return 0;
    return ((BioCtx *)handle)->loaded;
}

extern "C" size_t awzeal_bio_vram_bytes(void *handle) {
    if (!handle) return 0;
    BioCtx *ctx = (BioCtx *)handle;
    if (!ctx->loaded) return 0;
    return ctx->engine_vram_bytes + ctx->scratch_vram_bytes;
}

extern "C" int awzeal_bio_get_dims(
    void  *handle,
    int   *out_max_channels,
    int   *out_window_len,
    int   *out_fft_bins,
    int   *out_num_gestures,
    int   *out_modality_flags,
    float *out_sample_rate_hz
) {
    if (!handle) return -1;
    BioCtx *ctx = (BioCtx *)handle;
    if (out_max_channels)   *out_max_channels   = (int)ctx->hdr.max_channels;
    if (out_window_len)     *out_window_len     = (int)ctx->hdr.window_len;
    if (out_fft_bins)       *out_fft_bins       = (int)ctx->hdr.fft_bins;
    if (out_num_gestures)   *out_num_gestures   = (int)ctx->hdr.num_gestures;
    if (out_modality_flags) *out_modality_flags = (int)ctx->hdr.modality_flags;
    if (out_sample_rate_hz) *out_sample_rate_hz = ctx->hdr.sample_rate_hz > 0.0f ? ctx->hdr.sample_rate_hz : 64.0f;
    return 0;
}

extern "C" void awzeal_bio_unload(void *handle) {
    if (!handle) return;
    bio_free_gpu((BioCtx *)handle);
}

extern "C" void awzeal_bio_close(void *handle) {
    if (!handle) return;
    BioCtx *ctx = (BioCtx *)handle;
    bio_free_gpu(ctx);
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

/* Full VRAM pipeline: CUDA detrend+bandpass -> CUDA radix-2 FFT power & cardiac
 * BPM/HRV -> optional TRT encoder -> TRT 1D-CNN/Transformer fusion -> CUDA output
 * fusion -> D2H result.
 */
extern "C" int awzeal_bio_fuse(
    void            *handle,
    const float     *signals,
    int              channels,
    int              seq_len,
    float            sample_rate_hz,
    int              ppg_channel,
    int              imu_start,
    int              imu_count,
    int              csi_start,
    int              csi_count,
    int             *preempt_flag,
    AwzealBioResult *out_result,
    float           *out_fft_power
) {
    if (!handle || !signals || !out_result) return -1;
    BioCtx *ctx = (BioCtx *)handle;
    if (!ctx->loaded) {
        if (bio_load_gpu(ctx) != 0) return -2;
    }

    int C_max = (int)ctx->hdr.max_channels;
    int W     = (int)ctx->hdr.window_len;
    int F     = (int)ctx->hdr.fft_bins;
    int G     = (int)ctx->hdr.num_gestures;
    int T     = W + F;

    if (channels <= 0 || channels > C_max || seq_len <= 0 || seq_len > W) {
        return -3;
    }

    if (bio_check_preempt(preempt_flag)) {
        return AWZEAL_BIO_ERR_PREEMPTED;
    }

    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float fs    = (sample_rate_hz > 1.0f) ? sample_rate_hz : (ctx->hdr.sample_rate_hz > 1.0f ? ctx->hdr.sample_rate_hz : 64.0f);
    float bp_lo = ctx->hdr.bp_low_hz  > 0.1f ? ctx->hdr.bp_low_hz  : 0.70f;
    float bp_hi = ctx->hdr.bp_high_hz > bp_lo ? ctx->hdr.bp_high_hz : 3.50f;
    float eps   = ctx->hdr.norm_eps   > 0.0f ? ctx->hdr.norm_eps   : 1e-4f;

    /* Zero unused channel slots in d_fused_in & stats */
    if (channels < C_max) {
        size_t zero_off = (size_t)channels * (size_t)T;
        size_t zero_cnt = (size_t)(C_max - channels) * (size_t)T;
        cudaMemsetAsync(ctx->d_fused_in + zero_off, 0, zero_cnt * sizeof(float), ctx->stream);
        if (ctx->d_fused_in_f16) {
            cudaMemsetAsync(ctx->d_fused_in_f16 + zero_off, 0, zero_cnt * sizeof(__half), ctx->stream);
        }
        cudaMemsetAsync(ctx->d_chan_rms + channels, 0, (size_t)(C_max - channels) * sizeof(float), ctx->stream);
    }
    cudaMemsetAsync(ctx->d_cardiac_stats, 0, 4u * sizeof(float), ctx->stream);

    size_t raw_bytes = (size_t)channels * (size_t)seq_len * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_raw, signals, raw_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    /* 1. CUDA linear detrend + zero-phase bandpass + soft-floor normalization */
    k_bio_detrend_bandpass<<<channels, 256, 0, ctx->stream>>>(
        ctx->d_raw,
        ctx->d_bp,
        ctx->d_fused_in,
        (ctx->fus_is_fp16 || ctx->enc_is_fp16) ? ctx->d_fused_in_f16 : nullptr,
        ctx->d_chan_rms,
        ctx->d_chan_peak,
        seq_len,
        W,
        T,
        fs,
        bp_lo,
        eps
    );

    /* 2. CUDA Hann-windowed radix-2 FFT power spectrum + cardiac BPM/HRV RMSSD */
    int eff_ppg = (ppg_channel >= 0 && ppg_channel < channels) ? ppg_channel : 0;
    k_bio_fft_power_and_cardiac<<<channels, 256, 0, ctx->stream>>>(
        ctx->d_bp,
        ctx->d_fft_power,
        ctx->d_fused_in,
        (ctx->fus_is_fp16 || ctx->enc_is_fp16) ? ctx->d_fused_in_f16 : nullptr,
        ctx->d_chan_band_power,
        ctx->d_cardiac_stats,
        W,
        F,
        T,
        fs,
        bp_lo,
        bp_hi,
        eff_ppg
    );

    if (bio_check_preempt(preempt_flag)) {
        cudaStreamSynchronize(ctx->stream);
        return AWZEAL_BIO_ERR_PREEMPTED;
    }

    nvinfer1::Dims in_dims{3, {1, (int64_t)C_max, (int64_t)T}};
    void *fus_in_ptr = ctx->fus_is_fp16 ? (void *)ctx->d_fused_in_f16 : (void *)ctx->d_fused_in;

    /* 3. Optional TRT temporal encoder */
    if (ctx->has_encoder) {
        if (!bio_maybe_set_shape(ctx->enc_engine, ctx->enc_ctx, ctx->enc_in_name, in_dims)) {
            return -6;
        }
        void *enc_in  = ctx->enc_is_fp16 ? (void *)ctx->d_fused_in_f16 : (void *)ctx->d_fused_in;
        void *enc_out = ctx->enc_is_fp16 ? (void *)ctx->d_enc_out_f16 : (void *)ctx->d_enc_out;
        ctx->enc_ctx->setTensorAddress(ctx->enc_in_name, enc_in);
        ctx->enc_ctx->setTensorAddress(ctx->enc_out_name, enc_out);
        if (!ctx->enc_ctx->enqueueV3(ctx->stream)) {
            return -7;
        }
        fus_in_ptr = enc_out;

        if (bio_check_preempt(preempt_flag)) {
            cudaStreamSynchronize(ctx->stream);
            return AWZEAL_BIO_ERR_PREEMPTED;
        }
    }

    /* 4. TRT 1D-CNN + Transformer fusion engine */
    if (!bio_maybe_set_shape(ctx->fus_engine, ctx->fus_ctx, ctx->fus_in_name, in_dims)) {
        return -8;
    }
    void *fus_out_ptr = ctx->fus_is_fp16 ? (void *)ctx->d_trt_out_f16 : (void *)ctx->d_trt_out;
    ctx->fus_ctx->setTensorAddress(ctx->fus_in_name, fus_in_ptr);
    ctx->fus_ctx->setTensorAddress(ctx->fus_out_name, fus_out_ptr);
    if (!ctx->fus_ctx->enqueueV3(ctx->stream)) {
        return -9;
    }

    /* 5. CUDA output fusion (BPM, HRV RMSSD, stress, presence, gesture probs) */
    k_bio_fuse_outputs<<<1, 1, 0, ctx->stream>>>(
        ctx->fus_is_fp16 ? nullptr : ctx->d_trt_out,
        ctx->fus_is_fp16 ? ctx->d_trt_out_f16 : nullptr,
        ctx->d_chan_rms,
        ctx->d_chan_band_power,
        ctx->d_cardiac_stats,
        ctx->d_result,
        channels,
        G,
        eff_ppg,
        imu_start,
        imu_count,
        csi_start,
        csi_count
    );

    /* 6. D2H copies */
    if (cudaMemcpyAsync(out_result, ctx->d_result, sizeof(AwzealBioResult), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -10;
    }
    if (out_fft_power) {
        size_t fft_bytes = (size_t)channels * (size_t)F * sizeof(float);
        if (cudaMemcpyAsync(out_fft_power, ctx->d_fft_power, fft_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
            return -11;
        }
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -12;
    }

    if (bio_check_preempt(preempt_flag)) {
        return AWZEAL_BIO_ERR_PREEMPTED;
    }

    return 0;
}

/* Fast CUDA-only PPG/FFT cardiac + spectral extraction (skips TRT fusion). */
extern "C" int awzeal_bio_extract_fft(
    void        *handle,
    const float *signals,
    int          channels,
    int          seq_len,
    float        sample_rate_hz,
    int          ppg_channel,
    int         *preempt_flag,
    float       *out_fft_power,
    float       *out_bpm,
    float       *out_hrv_rmssd_ms,
    float       *out_cardiac_snr
) {
    if (!handle || !signals || !out_fft_power) return -1;
    BioCtx *ctx = (BioCtx *)handle;
    if (!ctx->loaded) {
        if (bio_load_gpu(ctx) != 0) return -2;
    }

    int C_max = (int)ctx->hdr.max_channels;
    int W     = (int)ctx->hdr.window_len;
    int F     = (int)ctx->hdr.fft_bins;
    int T     = W + F;

    if (channels <= 0 || channels > C_max || seq_len <= 0 || seq_len > W) {
        return -3;
    }
    if (bio_check_preempt(preempt_flag)) {
        return AWZEAL_BIO_ERR_PREEMPTED;
    }
    if (cudaSetDevice(ctx->device_id) != cudaSuccess) return -4;

    float fs    = (sample_rate_hz > 1.0f) ? sample_rate_hz : (ctx->hdr.sample_rate_hz > 1.0f ? ctx->hdr.sample_rate_hz : 64.0f);
    float bp_lo = ctx->hdr.bp_low_hz  > 0.1f ? ctx->hdr.bp_low_hz  : 0.70f;
    float bp_hi = ctx->hdr.bp_high_hz > bp_lo ? ctx->hdr.bp_high_hz : 3.50f;
    float eps   = ctx->hdr.norm_eps   > 0.0f ? ctx->hdr.norm_eps   : 1e-4f;

    cudaMemsetAsync(ctx->d_cardiac_stats, 0, 4u * sizeof(float), ctx->stream);

    size_t raw_bytes = (size_t)channels * (size_t)seq_len * sizeof(float);
    if (cudaMemcpyAsync(ctx->d_raw, signals, raw_bytes, cudaMemcpyHostToDevice, ctx->stream) != cudaSuccess) {
        return -5;
    }

    k_bio_detrend_bandpass<<<channels, 256, 0, ctx->stream>>>(
        ctx->d_raw,
        ctx->d_bp,
        ctx->d_fused_in,
        nullptr,
        ctx->d_chan_rms,
        ctx->d_chan_peak,
        seq_len,
        W,
        T,
        fs,
        bp_lo,
        eps
    );

    int eff_ppg = (ppg_channel >= 0 && ppg_channel < channels) ? ppg_channel : 0;
    k_bio_fft_power_and_cardiac<<<channels, 256, 0, ctx->stream>>>(
        ctx->d_bp,
        ctx->d_fft_power,
        ctx->d_fused_in,
        nullptr,
        ctx->d_chan_band_power,
        ctx->d_cardiac_stats,
        W,
        F,
        T,
        fs,
        bp_lo,
        bp_hi,
        eff_ppg
    );

    size_t fft_bytes = (size_t)channels * (size_t)F * sizeof(float);
    if (cudaMemcpyAsync(out_fft_power, ctx->d_fft_power, fft_bytes, cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -6;
    }
    float host_cardiac[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    if (cudaMemcpyAsync(host_cardiac, ctx->d_cardiac_stats, 4u * sizeof(float), cudaMemcpyDeviceToHost, ctx->stream) != cudaSuccess) {
        return -7;
    }

    if (cudaStreamSynchronize(ctx->stream) != cudaSuccess || cudaGetLastError() != cudaSuccess) {
        return -8;
    }

    if (out_bpm)          *out_bpm          = host_cardiac[0];
    if (out_hrv_rmssd_ms) *out_hrv_rmssd_ms = host_cardiac[1];
    if (out_cardiac_snr)  *out_cardiac_snr  = host_cardiac[2];
    return 0;
}

/* ============================================================================
 * 4. Native TensorRT 10.13 Self-Test AWBI Bundle Builder (1D-CNN + Transformer)
 * ============================================================================ */

static uint64_t bio_host_splitmix64(uint64_t *state) {
    uint64_t z = (*state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void bio_fill_normal(std::vector<float> &v, float stddev, uint64_t *rng_state) {
    for (size_t i = 0; i < v.size(); i += 2) {
        double u1 = ((double)((bio_host_splitmix64(rng_state) >> 11) + 1ULL)) * (1.0 / 9007199254740992.0);
        double u2 = ((double)(bio_host_splitmix64(rng_state) >> 11)) * (1.0 / 9007199254740992.0);
        double r = sqrt(-2.0 * log(u1 > 1e-12 ? u1 : 1e-12)) * (double)stddev;
        double th = 2.0 * M_PI * u2;
        v[i] = (float)(r * cos(th));
        if (i + 1 < v.size()) v[i + 1] = (float)(r * sin(th));
    }
}

static size_t bio_align128(size_t n) {
    return ((n + 127u) / 128u) * 128u;
}

extern "C" int awzeal_bio_build_selftest_plan(
    const char *out_path,
    int         max_channels,
    int         window_len,
    int         fft_bins,
    int         num_gestures,
    float       sample_rate_hz,
    int         modality_flags,
    int         fp16
) {
    if (!out_path || max_channels <= 0 || window_len <= 0 || window_len > AWBI_MAX_WINDOW ||
        fft_bins <= 0 || num_gestures <= 0 || num_gestures > AWBI_MAX_GESTURES) {
        return -1;
    }

    uint64_t rng_state = 2026120477ULL;
    nvinfer1::IBuilder *builder = nvinfer1::createInferBuilder(g_bio_trt_logger);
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

    const int T = window_len + fft_bins;
    const int d_model = 32;
    const int d_ff = 64;
    const int out_dim = 3 + num_gestures;

    /* Input: x [1, max_channels, W + F] */
    auto *x = net->addInput("x", nvinfer1::DataType::kFLOAT, nvinfer1::Dims{3, {1, max_channels, T}});

    /* Reshape to 4D [1, max_channels, 1, T] for 1D-CNN stem */
    auto *sh_in = net->addShuffle(*x);
    sh_in->setReshapeDimensions(nvinfer1::Dims{4, {1, max_channels, 1, T}});

    /* Conv1D #1: [1, C, 1, T] -> [1, 32, 1, ceil(T/4)] (k=5, stride=4, pad=2) */
    std::vector<float> cw1((size_t)d_model * (size_t)max_channels * 5u);
    std::vector<float> cb1((size_t)d_model, 0.0f);
    bio_fill_normal(cw1, 1.0f / sqrtf((float)(max_channels * 5)), &rng_state);

    auto *conv1 = net->addConvolutionNd(
        *sh_in->getOutput(0),
        d_model,
        nvinfer1::Dims{2, {1, 5}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, cw1.data(), (int64_t)cw1.size()},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, cb1.data(), (int64_t)cb1.size()}
    );
    conv1->setStrideNd(nvinfer1::Dims{2, {1, 4}});
    conv1->setPaddingNd(nvinfer1::Dims{2, {0, 2}});
    auto *act1 = net->addActivation(*conv1->getOutput(0), nvinfer1::ActivationType::kRELU);

    /* Conv1D #2: [1, 32, 1, T1] -> [1, 32, 1, S] (k=5, stride=4, pad=2) */
    std::vector<float> cw2((size_t)d_model * (size_t)d_model * 5u);
    std::vector<float> cb2((size_t)d_model, 0.0f);
    bio_fill_normal(cw2, 1.0f / sqrtf((float)(d_model * 5)), &rng_state);

    auto *conv2 = net->addConvolutionNd(
        *act1->getOutput(0),
        d_model,
        nvinfer1::Dims{2, {1, 5}},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, cw2.data(), (int64_t)cw2.size()},
        nvinfer1::Weights{nvinfer1::DataType::kFLOAT, cb2.data(), (int64_t)cb2.size()}
    );
    conv2->setStrideNd(nvinfer1::Dims{2, {1, 4}});
    conv2->setPaddingNd(nvinfer1::Dims{2, {0, 2}});
    auto *act2 = net->addActivation(*conv2->getOutput(0), nvinfer1::ActivationType::kRELU);

    /* Reshape + Transpose to sequence tokens [1, S, d_model] for Transformer Self-Attention */
    nvinfer1::Dims c2_dims = act2->getOutput(0)->getDimensions();
    int64_t S = c2_dims.d[3];
    auto *sh_tok = net->addShuffle(*act2->getOutput(0));
    sh_tok->setReshapeDimensions(nvinfer1::Dims{3, {1, d_model, S}});
    sh_tok->setSecondTranspose(nvinfer1::Permutation{0, 2, 1});
    nvinfer1::ITensor *tok = sh_tok->getOutput(0); /* [1, S, d_model] */

    /* Transformer Self-Attention: Q, K, V projections */
    std::vector<float> wq((size_t)d_model * (size_t)d_model);
    std::vector<float> wk((size_t)d_model * (size_t)d_model);
    std::vector<float> wv((size_t)d_model * (size_t)d_model);
    std::vector<float> wo((size_t)d_model * (size_t)d_model);
    float attn_std = 1.0f / sqrtf((float)d_model);
    bio_fill_normal(wq, attn_std, &rng_state);
    bio_fill_normal(wk, attn_std, &rng_state);
    bio_fill_normal(wv, attn_std, &rng_state);
    bio_fill_normal(wo, attn_std * 0.5f, &rng_state);

    auto *c_wq = net->addConstant(nvinfer1::Dims{3, {1, d_model, d_model}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, wq.data(), (int64_t)wq.size()});
    auto *c_wk = net->addConstant(nvinfer1::Dims{3, {1, d_model, d_model}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, wk.data(), (int64_t)wk.size()});
    auto *c_wv = net->addConstant(nvinfer1::Dims{3, {1, d_model, d_model}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, wv.data(), (int64_t)wv.size()});
    auto *c_wo = net->addConstant(nvinfer1::Dims{3, {1, d_model, d_model}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, wo.data(), (int64_t)wo.size()});

    float inv_sqrt_d = 1.0f / sqrtf((float)d_model);
    auto *c_scale = net->addConstant(nvinfer1::Dims{3, {1, 1, 1}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, &inv_sqrt_d, 1});

    auto *q = net->addMatrixMultiply(*tok, nvinfer1::MatrixOperation::kNONE, *c_wq->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *k = net->addMatrixMultiply(*tok, nvinfer1::MatrixOperation::kNONE, *c_wk->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *v = net->addMatrixMultiply(*tok, nvinfer1::MatrixOperation::kNONE, *c_wv->getOutput(0), nvinfer1::MatrixOperation::kNONE);

    auto *qkt = net->addMatrixMultiply(*q->getOutput(0), nvinfer1::MatrixOperation::kNONE, *k->getOutput(0), nvinfer1::MatrixOperation::kTRANSPOSE);
    auto *scaled = net->addElementWise(*qkt->getOutput(0), *c_scale->getOutput(0), nvinfer1::ElementWiseOperation::kPROD);
    auto *sm = net->addSoftMax(*scaled->getOutput(0));
    sm->setAxes(1u << 2);
    auto *ctx_v = net->addMatrixMultiply(*sm->getOutput(0), nvinfer1::MatrixOperation::kNONE, *v->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *attn_proj = net->addMatrixMultiply(*ctx_v->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wo->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *res1 = net->addElementWise(*tok, *attn_proj->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    /* Transformer Feed-Forward Network (d_model -> d_ff -> d_model) + residual */
    std::vector<float> wff1((size_t)d_model * (size_t)d_ff);
    std::vector<float> bff1((size_t)d_ff, 0.0f);
    std::vector<float> wff2((size_t)d_ff * (size_t)d_model);
    std::vector<float> bff2((size_t)d_model, 0.0f);
    bio_fill_normal(wff1, 1.0f / sqrtf((float)d_model), &rng_state);
    bio_fill_normal(wff2, 0.5f / sqrtf((float)d_ff), &rng_state);

    auto *c_wff1 = net->addConstant(nvinfer1::Dims{3, {1, d_model, d_ff}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, wff1.data(), (int64_t)wff1.size()});
    auto *c_bff1 = net->addConstant(nvinfer1::Dims{3, {1, 1, d_ff}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, bff1.data(), (int64_t)bff1.size()});
    auto *c_wff2 = net->addConstant(nvinfer1::Dims{3, {1, d_ff, d_model}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, wff2.data(), (int64_t)wff2.size()});
    auto *c_bff2 = net->addConstant(nvinfer1::Dims{3, {1, 1, d_model}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, bff2.data(), (int64_t)bff2.size()});

    auto *ff1  = net->addMatrixMultiply(*res1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wff1->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *ffb1 = net->addElementWise(*ff1->getOutput(0), *c_bff1->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *ffa1 = net->addActivation(*ffb1->getOutput(0), nvinfer1::ActivationType::kRELU);
    auto *ff2  = net->addMatrixMultiply(*ffa1->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wff2->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *ffb2 = net->addElementWise(*ff2->getOutput(0), *c_bff2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);
    auto *res2 = net->addElementWise(*res1->getOutput(0), *ffb2->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    /* Global average pool over token axis (axis 1): [1, S, d_model] -> [1, d_model] */
    auto *pool = net->addReduce(*res2->getOutput(0), nvinfer1::ReduceOperation::kAVG, 1u << 1, false);

    /* Fusion output head: [1, d_model] -> [1, 3 + num_gestures] */
    std::vector<float> w_head((size_t)d_model * (size_t)out_dim);
    std::vector<float> b_head((size_t)out_dim, 0.0f);
    bio_fill_normal(w_head, 0.25f / sqrtf((float)d_model), &rng_state);

    auto *c_wh = net->addConstant(nvinfer1::Dims{2, {d_model, out_dim}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, w_head.data(), (int64_t)w_head.size()});
    auto *c_bh = net->addConstant(nvinfer1::Dims{2, {1, out_dim}}, nvinfer1::Weights{nvinfer1::DataType::kFLOAT, b_head.data(), (int64_t)b_head.size()});

    auto *head_mm = net->addMatrixMultiply(*pool->getOutput(0), nvinfer1::MatrixOperation::kNONE, *c_wh->getOutput(0), nvinfer1::MatrixOperation::kNONE);
    auto *head_out = net->addElementWise(*head_mm->getOutput(0), *c_bh->getOutput(0), nvinfer1::ElementWiseOperation::kSUM);

    head_out->getOutput(0)->setName("fusion_out");
    net->markOutput(*head_out->getOutput(0));

    nvinfer1::IHostMemory *mem = builder->buildSerializedNetwork(*net, *cfg);
    delete cfg;
    delete net;
    delete builder;

    if (!mem || mem->size() == 0) {
        delete mem;
        return -5;
    }

    std::vector<uint8_t> fus_blob(mem->size());
    memcpy(fus_blob.data(), mem->data(), mem->size());
    delete mem;

    /* Pack AWBI v1 bundle */
    size_t fus_off = bio_align128(sizeof(AwbiHeaderV1));
    size_t total_sz = fus_off + fus_blob.size();

    AwbiHeaderV1 hdr;
    memset(&hdr, 0, sizeof(hdr));
    hdr.magic           = AWBI_MAGIC;
    hdr.version         = AWBI_VERSION;
    hdr.encoder_offset  = 0;
    hdr.encoder_size    = 0;
    hdr.fusion_offset   = fus_off;
    hdr.fusion_size     = fus_blob.size();
    hdr.max_channels    = (uint32_t)max_channels;
    hdr.window_len      = (uint32_t)window_len;
    hdr.fft_bins        = (uint32_t)fft_bins;
    hdr.num_gestures    = (uint32_t)num_gestures;
    hdr.modality_flags  = (uint32_t)(modality_flags > 0 ? modality_flags : AWBI_MODALITY_ALL);
    hdr.flags           = fp16 ? 1u : 0u;
    hdr.sample_rate_hz  = (sample_rate_hz > 1.0f) ? sample_rate_hz : 64.0f;
    hdr.bp_low_hz       = 0.70f;
    hdr.bp_high_hz      = 3.50f;
    hdr.presence_thresh = 0.50f;
    hdr.norm_eps        = 1e-4f;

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
    if (fus_off > pos) {
        size_t pad = fus_off - pos;
        if (fwrite(zeros.data(), 1, pad, fp) != pad) {
            fclose(fp);
            unlink(tmp_path.c_str());
            return -8;
        }
        pos = fus_off;
    }
    if (fwrite(fus_blob.data(), 1, fus_blob.size(), fp) != fus_blob.size() || pos + fus_blob.size() != total_sz) {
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
