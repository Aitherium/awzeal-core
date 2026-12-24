/* awzeal_whisper_portable.h -- Freestanding-friendly Pure C/NEON/AVX2 Portable
 * Whisper Encoder + Slaney Log-Mel + WAV/PCM16 + .audioproj.gguf + .mmproj.gguf
 *
 * Zero CUDA / PyTorch / Python dependencies. Unblocks Android ARM64, Vulkan,
 * and CPU-only awzeal-bonsai hosts without dlopen("libawzeal_whisper.so").
 */
#ifndef AWZEAL_WHISPER_PORTABLE_H
#define AWZEAL_WHISPER_PORTABLE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* WAV / PCM16 decode + 16 kHz mono linear resample + Slaney Whisper log-mel */
int  awzeal_whp_decode_wav(const uint8_t *wav_bytes, size_t wav_len,
                           float **out_pcm16k, int *out_n_samples);
int  awzeal_whp_decode_pcm16(const uint8_t *pcm_bytes, size_t n_bytes,
                             int src_rate, int channels,
                             float **out_pcm16k, int *out_n_samples);
int  awzeal_whp_pcm_to_mel(const float *pcm_16k, int n_samples, int n_mels,
                           float **out_mel_f32, int *out_n_frames);
void awzeal_whp_free_buf(void *ptr);

/* Whisper encoder-only GGUF / GGML loader & forward */
int    awzeal_whp_whisper_load_encoder(const char *model_path, int q8_resident);
void   awzeal_whp_whisper_free(void);
int    awzeal_whp_whisper_is_ready(void);
size_t awzeal_whp_whisper_bytes(void);
int    awzeal_whp_whisper_dims(int *out_n_mels, int *out_d_model, int *out_n_enc_layers,
                               int *out_n_dec_layers, int *out_n_head, int *out_n_vocab,
                               int *out_n_audio_ctx, int *out_n_text_ctx);
int    awzeal_whp_whisper_encode(const float *mel_f32, int n_mels, int n_frames,
                                 float *out_enc_f32);

/* .audioproj.gguf loader + stack_swiglu / stack_gelu / conv_mlp + chunked 300s mel->embd */
int    awzeal_whp_audioproj_load(const char *gguf_path);
void   awzeal_whp_audioproj_free(void);
int    awzeal_whp_audioproj_ready(void);
size_t awzeal_whp_audioproj_bytes(void);
int    awzeal_whp_audioproj_dims(int *out_n_mels, int *out_downsample, int *out_d_in,
                                 int *out_d_hidden, int *out_d_out);
int    awzeal_whp_audioproj_forward(const float *enc_f32, int n_frames_enc,
                                    float *out_embd_f32);
int    awzeal_whp_audio_encode_mel(const float *mel_f32, int n_mels, int n_frames,
                                   float *out_embd_f32, int *out_n_toks);

/* .mmproj.gguf Qwen3-VL ViT + 2x2 merger loader & forward */
int    awzeal_whp_mmproj_load(const char *gguf_path);
void   awzeal_whp_mmproj_free(void);
int    awzeal_whp_mmproj_ready(void);
size_t awzeal_whp_mmproj_bytes(void);
int    awzeal_whp_mmproj_dims(int *out_patch, int *out_merge, int *out_proj_dim,
                              int *out_img_size, float *out_mean3, float *out_std3);
int    awzeal_whp_mmproj_encode_rgb(const float *rgb_chw, int width, int height,
                                    float *out_embd_f32, int *out_nx, int *out_ny);

#ifdef __cplusplus
}
#endif

#endif /* AWZEAL_WHISPER_PORTABLE_H */
