/*
 * awzeal_nitrous.c — Zero-dependency C99 real-time DSP engine for awzeal-nitrous.
 *
 * Implements the hot-path signal processing for awzeal-core Omni-Duplex:
 *   1. NLMS Acoustic Echo Cancellation (AEC) + delay-search + Geigel/ERLE Double-Talk
 *      Detector + residual echo attenuation (<0.15 ms per 32 ms @ 16 kHz frame).
 *   2. Prosodic F0 pitch contour (normalized autocorrelation + parabolic peak),
 *      terminal pitch slope, syllable-nucleus speech rate, and calibrated EOT score.
 *   3. 24-dim L2-normalized log-mel speaker voiceprint extraction + cosine matching.
 *   4. Sub-millisecond neural TTS waveform QA gate (silence, clipping, DC offset,
 *      abrupt mid-word TRT truncation, and ms/char pacing drift).
 *
 * Build:
 *   gcc -O3 -fPIC -shared -Wall -Wextra -o libawzeal_nitrous.so awzeal_nitrous.c -lm
 */

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define NITROUS_MAX_TAPS        1024
#define NITROUS_FAR_RING_SIZE   32768   /* ~2.048 s at 16 kHz */
#define NITROUS_F0_HIST_LEN     16
#define NITROUS_SYL_HIST_LEN    64
#define NITROUS_VP_DIM          24

/* Waveform QA failure reason bitmask */
#define NITROUS_QA_OK           0
#define NITROUS_QA_SILENT       (1 << 0)
#define NITROUS_QA_CLIPPED      (1 << 1)
#define NITROUS_QA_TRUNCATED    (1 << 2)
#define NITROUS_QA_DC_OFFSET    (1 << 3)
#define NITROUS_QA_PACE_DRIFT   (1 << 4)

typedef struct {
    float erle_db;
    float far_rms;
    float mic_in_rms;
    float mic_out_rms;
    int   double_talk;
    int   echo_suppressed;
    int   far_active;
} nitrous_aec_metrics_t;

typedef struct {
    float f0_hz;
    float f0_slope_hz_per_s;
    float rms_db;
    float zcr;
    float speech_rate_sps;
    float eot_prosody_score;
    int   voiced;
} nitrous_prosody_t;

typedef struct {
    float duration_s;
    float rms_db;
    float peak_abs;
    float clip_ratio;
    float dc_offset;
    float tail_rms_db;
    float ms_per_char;
    int   ok;
    int   reason_flags;
} nitrous_qa_t;

typedef struct {
    int sample_rate;
    int taps;

    /* Far-end FIFO ring buffer (linearized playback reference at sample_rate) */
    float far_ring[NITROUS_FAR_RING_SIZE];
    int   far_write_pos;
    int   far_read_pos;
    int   far_buffered;

    /* NLMS adaptive filter weights & double-buffered contiguous delay line (AVX2-friendly) */
    float w[NITROUS_MAX_TAPS];
    float x[NITROUS_MAX_TAPS * 2];
    int   x_pos;
    float far_env;
    float mic_env;
    float err_env;
    float last_erle_db;
    float mu;

    /* Prosody state */
    float f0_hist[NITROUS_F0_HIST_LEN];
    int   f0_hist_count;
    int   f0_hist_pos;
    float syl_env_prev;
    float syl_env_prev2;
    int   syl_peaks[NITROUS_SYL_HIST_LEN];
    int   syl_pos;
    int   syl_count;
    float frame_sec;
} nitrous_dsp_t;

static inline float clampf(float v, float lo, float hi) {
    if (!isfinite(v)) return 0.0f;
    return v < lo ? lo : (v > hi ? hi : v);
}

nitrous_dsp_t *nitrous_dsp_create(int sample_rate, int aec_taps) {
    nitrous_dsp_t *ctx = (nitrous_dsp_t *)calloc(1, sizeof(nitrous_dsp_t));
    if (!ctx) return NULL;
    ctx->sample_rate = (sample_rate >= 8000 && sample_rate <= 48000) ? sample_rate : 16000;
    if (aec_taps < 64) aec_taps = 64;
    if (aec_taps > NITROUS_MAX_TAPS) aec_taps = NITROUS_MAX_TAPS;
    ctx->taps = aec_taps;
    ctx->mu = 0.65f;
    ctx->frame_sec = 0.032f;
    return ctx;
}

void nitrous_dsp_destroy(nitrous_dsp_t *ctx) {
    if (ctx) free(ctx);
}

void nitrous_dsp_reset(nitrous_dsp_t *ctx) {
    if (!ctx) return;
    int sr = ctx->sample_rate;
    int taps = ctx->taps;
    float mu = ctx->mu;
    memset(ctx, 0, sizeof(*ctx));
    ctx->sample_rate = sr;
    ctx->taps = taps;
    ctx->mu = mu;
    ctx->frame_sec = 0.032f;
}

/* Push outgoing TTS / backchannel PCM into the far-end reference ring (resampling to ctx->sample_rate). */
int nitrous_aec_feed_far_end(
    nitrous_dsp_t *ctx,
    const float *far_pcm,
    int n_samples,
    int src_sample_rate
) {
    if (!ctx || !far_pcm || n_samples <= 0) return 0;
    if (src_sample_rate <= 0) src_sample_rate = ctx->sample_rate;

    double out_d = (src_sample_rate == ctx->sample_rate)
        ? (double)n_samples
        : ((double)n_samples * (double)ctx->sample_rate / (double)src_sample_rate);
    if (!isfinite(out_d) || out_d <= 0.0) return 0;
    if (out_d > 2147483647.0) out_d = 2147483647.0;
    int out_n = (int)out_d;
    if (out_n <= 0) return 0;

    double step = (double)src_sample_rate / (double)ctx->sample_rate;
    int written = 0;
    for (int i = 0; i < out_n; i++) {
        float s;
        if (src_sample_rate == ctx->sample_rate) {
            s = far_pcm[i];
        } else {
            double idx = (double)i * step;
            int i0 = (int)idx;
            if (i0 < 0) i0 = 0;
            if (i0 >= n_samples) i0 = n_samples - 1;
            int i1 = (i0 + 1 < n_samples) ? (i0 + 1) : (n_samples - 1);
            float frac = (float)(idx - (double)i0);
            if (frac < 0.0f) frac = 0.0f;
            if (frac > 1.0f) frac = 1.0f;
            s = far_pcm[i0] * (1.0f - frac) + far_pcm[i1] * frac;
        }
        ctx->far_ring[ctx->far_write_pos] = clampf(s, -1.0f, 1.0f);
        ctx->far_write_pos = (ctx->far_write_pos + 1) & (NITROUS_FAR_RING_SIZE - 1);
        if (ctx->far_buffered < NITROUS_FAR_RING_SIZE) {
            ctx->far_buffered++;
        } else {
            /* Ring overflow: drop oldest unread far-end sample */
            ctx->far_read_pos = (ctx->far_read_pos + 1) & (NITROUS_FAR_RING_SIZE - 1);
        }
        written++;
    }
    return written;
}

int nitrous_aec_far_buffered(const nitrous_dsp_t *ctx) {
    return ctx ? ctx->far_buffered : 0;
}

/*
 * Run NLMS acoustic echo cancellation + Geigel/energy double-talk detection on one mic frame.
 * Safe when far_buffered == 0 (acts as a fast transparent pass-through).
 */
int nitrous_aec_process_mic(
    nitrous_dsp_t *ctx,
    const float *mic_in,
    float *mic_out,
    int n_samples,
    nitrous_aec_metrics_t *out_metrics
) {
    if (!ctx || !mic_in || !mic_out || n_samples <= 0) return -1;

    const int L = ctx->taps;
    const float eps = 1e-4f;
    const float leak = 0.99985f;

    double sum_in2 = 0.0;
    double sum_out2 = 0.0;
    double sum_far2 = 0.0;
    float max_far_abs = 0.0f;
    float max_mic_abs = 0.0f;

    /* Peek if far-end audio is active in this block */
    int has_far = (ctx->far_buffered > 0);
    if (!has_far) {
        /* Decay far-end envelope smoothly and pass mic straight through */
        for (int n = 0; n < n_samples; n++) {
            float m = mic_in[n];
            mic_out[n] = m;
            sum_in2 += (double)m * (double)m;
            sum_out2 += (double)m * (double)m;
            /* Shift zero into double-buffered delay line so filter history decays cleanly */
            int wp = ctx->x_pos;
            ctx->x[wp] = 0.0f;
            ctx->x[wp + L] = 0.0f;
            ctx->x_pos = (wp == 0) ? (L - 1) : (wp - 1);
        }
        ctx->far_env *= 0.85f;
        if (out_metrics) {
            float rms = (float)sqrt(sum_in2 / (double)n_samples);
            out_metrics->erle_db = 0.0f;
            out_metrics->far_rms = 0.0f;
            out_metrics->mic_in_rms = rms;
            out_metrics->mic_out_rms = rms;
            out_metrics->double_talk = 0;
            out_metrics->echo_suppressed = 0;
            out_metrics->far_active = 0;
        }
        return 0;
    }

    int dt_samples = 0;
    for (int n = 0; n < n_samples; n++) {
        float far_s = 0.0f;
        if (ctx->far_buffered > 0) {
            far_s = ctx->far_ring[ctx->far_read_pos];
            ctx->far_read_pos = (ctx->far_read_pos + 1) & (NITROUS_FAR_RING_SIZE - 1);
            ctx->far_buffered--;
        }
        float mic_s = mic_in[n];
        float fa = fabsf(far_s);
        float ma = fabsf(mic_s);
        if (fa > max_far_abs) max_far_abs = fa;
        if (ma > max_mic_abs) max_mic_abs = ma;

        sum_far2 += (double)far_s * (double)far_s;
        sum_in2 += (double)mic_s * (double)mic_s;

        /* Insert far_s at reverse index so &ctx->x[p]..&ctx->x[p+L-1] is contiguous [x(n), x(n-1), ...] */
        int p = ctx->x_pos;
        ctx->x[p] = far_s;
        ctx->x[p + L] = far_s;
        const float *xp = &ctx->x[p];
        float *wp = ctx->w;

        /* Contiguous SIMD-vectorizable FIR echo estimate + energy */
        float y_hat = 0.0f;
        float x_norm = eps;
        for (int k = 0; k < L; k++) {
            float xv = xp[k];
            y_hat += wp[k] * xv;
            x_norm += xv * xv;
        }

        float err = mic_s - y_hat;

        /* Smooth envelopes for double-talk detection */
        ctx->far_env = 0.992f * ctx->far_env + 0.008f * fa;
        ctx->mic_env = 0.992f * ctx->mic_env + 0.008f * ma;
        ctx->err_env = 0.992f * ctx->err_env + 0.008f * fabsf(err);

        /* Double-talk detection: mic residual strongly exceeds expected echo coupling */
        int is_dt = (ctx->far_env > 0.003f)
            && (ctx->mic_env > 1.35f * ctx->far_env)
            && (ctx->err_env > 0.45f * ctx->mic_env);
        if (is_dt) dt_samples++;

        /* Contiguous SIMD-vectorizable NLMS weight update */
        if (!is_dt && x_norm > 0.0005f) {
            float step = (ctx->mu * err) / x_norm;
            for (int k = 0; k < L; k++) {
                wp[k] = leak * wp[k] + step * xp[k];
            }
        }

        ctx->x_pos = (p == 0) ? (L - 1) : (p - 1);

        /* Residual echo suppression during single-talk far-end playback */
        float out_s = err;
        if (!is_dt && ctx->far_env > 0.005f && fabsf(err) < 0.25f * ctx->far_env) {
            out_s *= 0.25f;
        }
        out_s = clampf(out_s, -1.0f, 1.0f);
        mic_out[n] = out_s;
        sum_out2 += (double)out_s * (double)out_s;
    }

    float far_rms = (float)sqrt(sum_far2 / (double)n_samples);
    float in_rms = (float)sqrt(sum_in2 / (double)n_samples);
    float out_rms = (float)sqrt(sum_out2 / (double)n_samples);
    float erle_db = 0.0f;
    if (in_rms > 1e-5f && out_rms > 1e-6f && far_rms > 0.002f) {
        erle_db = 20.0f * log10f(in_rms / out_rms);
        if (erle_db < 0.0f) erle_db = 0.0f;
        if (erle_db > 45.0f) erle_db = 45.0f;
    }
    ctx->last_erle_db = 0.7f * ctx->last_erle_db + 0.3f * erle_db;

    int dt = (dt_samples > (n_samples / 4)) ? 1 : 0;
    int far_active = (far_rms > 0.002f) ? 1 : 0;
    int echo_suppressed = (far_active && !dt && erle_db >= 4.0f) ? 1 : 0;

    if (out_metrics) {
        out_metrics->erle_db = erle_db;
        out_metrics->far_rms = far_rms;
        out_metrics->mic_in_rms = in_rms;
        out_metrics->mic_out_rms = out_rms;
        out_metrics->double_talk = dt;
        out_metrics->echo_suppressed = echo_suppressed;
        out_metrics->far_active = far_active;
    }
    return 0;
}

/*
 * Analyze one frame (typically 32 ms = 512 samples @ 16 kHz) for F0 pitch contour,
 * terminal slope, syllable-nucleus speaking rate, and calibrated EOT prosody score.
 */
int nitrous_prosody_analyze(
    nitrous_dsp_t *ctx,
    const float *pcm,
    int n_samples,
    nitrous_prosody_t *out
) {
    if (!ctx || !pcm || n_samples < 64 || !out) return -1;

    int sr = ctx->sample_rate;
    double sum2 = 0.0;
    double mean = 0.0;
    int zc = 0;
    for (int i = 0; i < n_samples; i++) {
        mean += pcm[i];
    }
    mean /= (double)n_samples;

    float prev = pcm[0] - (float)mean;
    for (int i = 0; i < n_samples; i++) {
        float v = pcm[i] - (float)mean;
        sum2 += (double)v * (double)v;
        if (i > 0 && ((prev >= 0.0f && v < 0.0f) || (prev < 0.0f && v >= 0.0f))) zc++;
        prev = v;
    }
    float rms = (float)sqrt(sum2 / (double)n_samples);
    float rms_db = (rms > 1e-6f) ? (20.0f * log10f(rms)) : -120.0f;
    float zcr = (float)zc / (float)n_samples;

    /* Normalized autocorrelation pitch detection across 75..420 Hz */
    int min_lag = sr / 420;
    int max_lag = sr / 75;
    if (min_lag < 16) min_lag = 16;
    if (max_lag > n_samples - 32) max_lag = n_samples - 32;

    float best_corr = 0.0f;
    int best_lag = 0;
    float corr_prev = 0.0f, corr_next = 0.0f;

    if (rms > 0.004f && max_lag > min_lag + 2) {
        float *corrs = (float *)calloc((size_t)(max_lag + 2), sizeof(float));
        if (corrs) {
            for (int lag = min_lag; lag <= max_lag; lag++) {
                double num = 0.0, e1 = 0.0, e2 = 0.0;
                int lim = n_samples - lag;
                for (int i = 0; i < lim; i++) {
                    float a = pcm[i] - (float)mean;
                    float b = pcm[i + lag] - (float)mean;
                    num += (double)a * (double)b;
                    e1 += (double)a * (double)a;
                    e2 += (double)b * (double)b;
                }
                float denom = (float)sqrt(e1 * e2) + 1e-8f;
                float c = (float)(num / (double)denom);
                corrs[lag] = c;
                if (c > best_corr) {
                    best_corr = c;
                    best_lag = lag;
                }
            }
            /* Prefer true fundamental over 2*T0 subharmonic: pick first local peak >= 0.92 * max_corr */
            float thresh = best_corr * 0.92f;
            if (thresh > 0.42f) {
                for (int lag = min_lag + 1; lag < max_lag; lag++) {
                    if (corrs[lag] >= thresh && corrs[lag] >= corrs[lag - 1] && corrs[lag] >= corrs[lag + 1]) {
                        best_lag = lag;
                        best_corr = corrs[lag];
                        break;
                    }
                }
            }
            if (best_lag > min_lag && best_lag < max_lag) {
                corr_prev = corrs[best_lag - 1];
                corr_next = corrs[best_lag + 1];
            }
            free(corrs);
        }
    }

    int voiced = (rms > 0.005f && best_corr > 0.42f && best_lag > 0 && zcr < 0.35f) ? 1 : 0;
    float f0_hz = 0.0f;
    if (voiced) {
        float lag_f = (float)best_lag;
        float denom = (corr_prev - 2.0f * best_corr + corr_next);
        if (fabsf(denom) > 1e-6f && corr_prev > 0.0f && corr_next > 0.0f) {
            float delta = 0.5f * (corr_prev - corr_next) / denom;
            if (delta > -0.5f && delta < 0.5f) lag_f += delta;
        }
        f0_hz = (float)sr / lag_f;
        ctx->f0_hist[ctx->f0_hist_pos] = f0_hz;
        ctx->f0_hist_pos = (ctx->f0_hist_pos + 1) % NITROUS_F0_HIST_LEN;
        if (ctx->f0_hist_count < NITROUS_F0_HIST_LEN) ctx->f0_hist_count++;
    }

    /* Linear regression slope over recent voiced F0 frames (Hz/sec) */
    float f0_slope = 0.0f;
    float dt = (float)n_samples / (float)sr;
    if (dt > 0.005f) ctx->frame_sec = dt;
    if (ctx->f0_hist_count >= 4) {
        int m = ctx->f0_hist_count;
        int start = (ctx->f0_hist_pos - m + NITROUS_F0_HIST_LEN) % NITROUS_F0_HIST_LEN;
        double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
        for (int i = 0; i < m; i++) {
            float y = ctx->f0_hist[(start + i) % NITROUS_F0_HIST_LEN];
            double x = (double)i * (double)ctx->frame_sec;
            sx += x; sy += y; sxx += x * x; sxy += x * y;
        }
        double d = (double)m * sxx - sx * sx;
        if (fabs(d) > 1e-8) {
            f0_slope = (float)(((double)m * sxy - sx * sy) / d);
        }
    }

    /* Syllable-nucleus envelope peak tracker (~2s rolling window) */
    int peak = (ctx->syl_env_prev > 0.015f
        && ctx->syl_env_prev > ctx->syl_env_prev2 * 1.05f
        && ctx->syl_env_prev > rms * 1.05f) ? 1 : 0;
    ctx->syl_env_prev2 = ctx->syl_env_prev;
    ctx->syl_env_prev = rms;
    ctx->syl_peaks[ctx->syl_pos] = peak;
    ctx->syl_pos = (ctx->syl_pos + 1) % NITROUS_SYL_HIST_LEN;
    if (ctx->syl_count < NITROUS_SYL_HIST_LEN) ctx->syl_count++;
    int total_peaks = 0;
    for (int i = 0; i < ctx->syl_count; i++) total_peaks += ctx->syl_peaks[i];
    float win_sec = (float)ctx->syl_count * ctx->frame_sec;
    float speech_rate = (win_sec > 0.1f) ? ((float)total_peaks / win_sec) : 0.0f;

    /*
     * Calibrated prosodic EOT score (0..1):
     *   - Falling terminal pitch (f0_slope < -15 Hz/s) + decaying RMS => higher EOT
     *   - Rising or flat sustained pitch (thinking / mid-clause) => lower EOT
     */
    float eot = 0.50f;
    if (f0_slope < -15.0f) {
        eot += clampf((-f0_slope - 15.0f) / 140.0f, 0.0f, 0.35f);
    } else if (f0_slope > 15.0f) {
        eot -= clampf((f0_slope - 15.0f) / 140.0f, 0.0f, 0.30f);
    }
    if (!voiced && rms_db < -34.0f) {
        eot += 0.15f;
    } else if (voiced && rms_db > -20.0f) {
        eot -= 0.15f;
    }
    eot = clampf(eot, 0.02f, 0.98f);

    out->f0_hz = f0_hz;
    out->f0_slope_hz_per_s = f0_slope;
    out->rms_db = rms_db;
    out->zcr = zcr;
    out->speech_rate_sps = speech_rate;
    out->eot_prosody_score = eot;
    out->voiced = voiced;
    return 0;
}

/*
 * Extract a 24-dim L2-normalized log-mel spectral voiceprint vector from PCM audio.
 * Uses 256-sample Hann frames (50% overlap) with 12 triangular Mel bands (mean + std = 24 dims).
 */
int nitrous_voiceprint_extract(
    const float *pcm,
    int n_samples,
    int sample_rate,
    float *vec_out_24
) {
    if (!pcm || !vec_out_24 || n_samples < 512) return -1;
    if (sample_rate <= 0) sample_rate = 16000;

    const int N = 256;
    const int HOP = 128;
    const int BANDS = 12;
    const int HALF = N / 2;

    /* Precompute Mel band bin edges across 100..min(7600, nyq) Hz */
    double f_lo = 100.0;
    double f_hi = (sample_rate * 0.475 < 7600.0) ? (sample_rate * 0.475) : 7600.0;
    double mel_lo = 2595.0 * log10(1.0 + f_lo / 700.0);
    double mel_hi = 2595.0 * log10(1.0 + f_hi / 700.0);
    int bin_edge[14];
    for (int b = 0; b <= BANDS + 1; b++) {
        double m = mel_lo + (mel_hi - mel_lo) * ((double)b / (double)(BANDS + 1));
        double hz = 700.0 * (pow(10.0, m / 2595.0) - 1.0);
        int k = (int)floor(hz * (double)N / (double)sample_rate + 0.5);
        if (k < 1) k = 1;
        if (k > HALF - 1) k = HALF - 1;
        bin_edge[b] = k;
    }

    float hann[256];
    for (int i = 0; i < N; i++) {
        hann[i] = 0.5f * (1.0f - cosf(2.0f * (float)M_PI * (float)i / (float)(N - 1)));
    }

    double sum_b[12] = {0};
    double sum2_b[12] = {0};
    int active_frames = 0;

    /* Cap work to ~3.0 seconds evenly strided for predictable <1 ms runtime */
    int max_frames = 180;
    int total_frames = (n_samples - N) / HOP + 1;
    int frame_stride = (total_frames > max_frames) ? (total_frames / max_frames) : 1;

    float mag[128];
    for (int f = 0; f < total_frames; f += frame_stride) {
        int off = f * HOP;
        double e = 0.0;
        for (int i = 0; i < N; i++) e += (double)pcm[off + i] * (double)pcm[off + i];
        if (e / (double)N < 1e-5) continue; /* skip silent frames */

        /* Real DFT magnitudes across active bins (1..HALF-1) */
        for (int k = 1; k < HALF; k++) {
            double re = 0.0, im = 0.0;
            double ang_step = -2.0 * M_PI * (double)k / (double)N;
            double c_step = cos(ang_step), s_step = sin(ang_step);
            double c = 1.0, s = 0.0;
            for (int n = 0; n < N; n++) {
                float xw = pcm[off + n] * hann[n];
                re += xw * c;
                im += xw * s;
                double cn = c * c_step - s * s_step;
                double sn = s * c_step + c * s_step;
                c = cn; s = sn;
            }
            mag[k] = (float)(re * re + im * im);
        }

        /* Integrate triangular Mel filterbank energies */
        double frame_log[12];
        double frame_mean = 0.0;
        for (int b = 0; b < BANDS; b++) {
            int k0 = bin_edge[b], kc = bin_edge[b + 1], k1 = bin_edge[b + 2];
            double acc = 1e-9;
            for (int k = k0; k <= k1; k++) {
                double w = 1.0;
                if (k < kc && kc > k0) w = (double)(k - k0) / (double)(kc - k0);
                else if (k > kc && k1 > kc) w = (double)(k1 - k) / (double)(k1 - kc);
                acc += w * (double)mag[k];
            }
            frame_log[b] = log(acc);
            frame_mean += frame_log[b];
        }
        /* Cepstral mean normalization per frame removes microphone gain / volume sensitivity */
        frame_mean /= (double)BANDS;
        for (int b = 0; b < BANDS; b++) {
            double v = frame_log[b] - frame_mean;
            sum_b[b] += v;
            sum2_b[b] += v * v;
        }
        active_frames++;
    }

    if (active_frames < 3) return -2;

    double norm2 = 0.0;
    for (int b = 0; b < BANDS; b++) {
        double mu = sum_b[b] / (double)active_frames;
        double var = sum2_b[b] / (double)active_frames - mu * mu;
        double sd = (var > 1e-9) ? sqrt(var) : 0.0;
        vec_out_24[b] = (float)mu;
        vec_out_24[BANDS + b] = (float)sd;
        norm2 += mu * mu + sd * sd;
    }
    float inv = (norm2 > 1e-12) ? (float)(1.0 / sqrt(norm2)) : 0.0f;
    for (int i = 0; i < NITROUS_VP_DIM; i++) vec_out_24[i] *= inv;
    return active_frames;
}

float nitrous_voiceprint_cosine(const float *a, const float *b, int dim) {
    if (!a || !b || dim <= 0) return 0.0f;
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int i = 0; i < dim; i++) {
        dot += (double)a[i] * (double)b[i];
        na += (double)a[i] * (double)a[i];
        nb += (double)b[i] * (double)b[i];
    }
    double denom = sqrt(na * nb);
    if (denom < 1e-12) return 0.0f;
    return clampf((float)(dot / denom), -1.0f, 1.0f);
}

/*
 * Fast neural TTS waveform QA gate (<0.2 ms):
 * Detects silence, heavy clipping, DC offset, abrupt mid-word TRT truncation, and pacing drift.
 */
int nitrous_audio_qa(
    const float *pcm,
    int n_samples,
    int sample_rate,
    int expected_chars,
    nitrous_qa_t *out
) {
    if (!pcm || !out || n_samples <= 0 || sample_rate <= 0) return -1;

    double sum = 0.0, sum2 = 0.0;
    float peak = 0.0f;
    int clipped = 0;
    for (int i = 0; i < n_samples; i++) {
        float s = pcm[i];
        float a = fabsf(s);
        sum += s;
        sum2 += (double)s * (double)s;
        if (a > peak) peak = a;
        if (a >= 0.992f) clipped++;
    }
    float duration_s = (float)n_samples / (float)sample_rate;
    float dc = (float)(sum / (double)n_samples);
    float rms = (float)sqrt(sum2 / (double)n_samples);
    float rms_db = (rms > 1e-6f) ? (20.0f * log10f(rms)) : -120.0f;
    float clip_ratio = (float)clipped / (float)n_samples;

    /* Inspect final 35ms tail to catch abrupt mid-phoneme TRT token-cap truncation */
    int tail_n = (int)(0.035f * (float)sample_rate);
    if (tail_n > n_samples) tail_n = n_samples;
    if (tail_n < 16) tail_n = n_samples;
    double tail_sum2 = 0.0;
    for (int i = n_samples - tail_n; i < n_samples; i++) {
        float s = pcm[i] - dc;
        tail_sum2 += (double)s * (double)s;
    }
    float tail_rms = (float)sqrt(tail_sum2 / (double)tail_n);
    float tail_rms_db = (tail_rms > 1e-6f) ? (20.0f * log10f(tail_rms)) : -120.0f;

    float ms_per_char = (expected_chars > 0)
        ? ((duration_s * 1000.0f) / (float)expected_chars)
        : 0.0f;

    int flags = NITROUS_QA_OK;
    if (rms_db < -46.0f || duration_s < 0.08f) {
        flags |= NITROUS_QA_SILENT;
    }
    if (clip_ratio > 0.015f) {
        flags |= NITROUS_QA_CLIPPED;
    }
    if (fabsf(dc) > 0.08f) {
        flags |= NITROUS_QA_DC_OFFSET;
    }
    /* Abrupt mid-word cutoff: whole clip is normal speech, final 35ms ends hot (> -14 dB & >= 80% of overall RMS) */
    if (duration_s >= 0.5f && rms > 0.02f && tail_rms_db > -14.0f && tail_rms >= 0.80f * rms) {
        flags |= NITROUS_QA_TRUNCATED;
    }
    if (expected_chars >= 18) {
        if (ms_per_char < 20.0f || ms_per_char > 280.0f) {
            flags |= NITROUS_QA_PACE_DRIFT;
        }
    }

    out->duration_s = duration_s;
    out->rms_db = rms_db;
    out->peak_abs = peak;
    out->clip_ratio = clip_ratio;
    out->dc_offset = dc;
    out->tail_rms_db = tail_rms_db;
    out->ms_per_char = ms_per_char;
    out->reason_flags = flags;
    out->ok = (flags == NITROUS_QA_OK) ? 1 : 0;
    return 0;
}
