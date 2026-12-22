/* awzeal_stillness_internal.h — private model layout shared by the C core and the CUDA backend.
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 */
#ifndef AWZEAL_STILLNESS_INTERNAL_H
#define AWZEAL_STILLNESS_INTERNAL_H

#include "awzeal_stillness.h"
#include "awzeal_stillness_gguf.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    int in_f;
    int out_f;
    float *a; /* [rank, in_f] */
    float *b; /* [out_f, rank] */
} awz_stillness_lora;

struct awz_stillness {
    awz_stillness_info info;
    float gate_logit;
    /* bridge (FP32 expanded, row-major PyTorch layout) */
    float *norm_prev; /* [H] */
    float *norm_out;  /* [H] (present in checkpoint, unused by the reference forward) */
    float *down;      /* [B, H] */
    float *up;        /* [H, B] */
    float *step;      /* [K+1, H] */
    /* world-model head */
    float *enc_norm;  /* [H] */
    float *enc1_w, *enc1_b; /* [L, H], [L] */
    float *enc2_w, *enc2_b; /* [L, L], [L] */
    float *pred1_w, *pred1_b;
    float *pred2_w, *pred2_b;
    float *halt1_w, *halt1_b; /* [HH, L+2], [HH] */
    float *halt2_w, *halt2_b; /* [1, HH], [1] */
    /* Loop-LoRA */
    int n_core;
    int n_lora;
    awz_stillness_lora *lora; /* [n_core * 7] */
};

const awz_stillness_lora *awz_stillness_lora_get(const awz_stillness *m, int layer, int proj);

#ifdef __cplusplus
}
#endif
#endif /* AWZEAL_STILLNESS_INTERNAL_H */
