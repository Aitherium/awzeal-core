/* awzeal_bench.c — Standalone zero-dependency C benchmark & parity CLI for awzeal.
 * Copyright 2026 Aitherium.
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 * (see LICENSE and docs/LICENSE-COMMERCIAL.md).
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "portable/bonsai.h"

static atomic_int g_worker_stop = 0;

static void *worker_entry(void *arg) {
    int64_t tid = (int64_t)(intptr_t)arg;
    while (!atomic_load_explicit(&g_worker_stop, memory_order_relaxed)) {
        bz_worker(tid);
    }
    return NULL;
}

typedef int   (*fn_cuda_init)(bz_gpu_hooks_t *, uint32_t);
typedef void *(*fn_cuda_load_unified)(const char *, size_t *);
typedef int   (*fn_cuda_attach_model)(const bz_model_desc_t *, bz_gpu_hooks_t *);
typedef int   (*fn_cuda_slot_prefill)(uint32_t, const float *, uint32_t, uint32_t, int, int32_t *);
typedef int   (*fn_cuda_batch_step)(const float *, const uint32_t *, const uint32_t *, uint32_t, int32_t *);
typedef int   (*fn_cuda_slot_reset)(uint32_t);

static double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

static void usage(const char *prog) {
    fprintf(stderr,
        "Usage: %s --model <path.gguf> [options]\n"
        "  --prompt <text>       Prompt text (default: capital of France)\n"
        "  --ctx <N>             Context window size (default: 4096)\n"
        "  --max-tokens <N>      Max generated tokens (default: 64)\n"
        "  --arena-mb <N>        Host C arena in MiB (default: 256)\n"
        "  --threads <N>         CPU threads (default: 1)\n"
        "  --think               Enable model thinking tokens (default: off)\n"
        "  --cpu                 Disable CUDA backend (CPU-only)\n"
        "  --cuda-lib <path>     Path to libawzeal_cuda.so (default: ./build/libawzeal_cuda.so)\n"
        "  --batch <B>           Also run B-way bucketed CUDA Graph bench (1, 2, 4, or 8)\n",
        prog);
}

int main(int argc, char **argv) {
    const char *model_path = NULL;
    const char *prompt = "What is the capital of France? Answer in one short sentence.";
    const char *cuda_lib_path = "./build/libawzeal_cuda.so";
    int64_t ctx = 4096;
    int64_t max_tokens = 64;
    int64_t arena_mb = 256;
    int64_t threads = 1;
    int think = 0;
    int use_gpu = 1;
    int batch_b = 0;

    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--model") && i + 1 < argc) model_path = argv[++i];
        else if (!strcmp(argv[i], "--prompt") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "--ctx") && i + 1 < argc) ctx = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--max-tokens") && i + 1 < argc) max_tokens = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--arena-mb") && i + 1 < argc) arena_mb = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--threads") && i + 1 < argc) threads = atoll(argv[++i]);
        else if (!strcmp(argv[i], "--think")) think = 1;
        else if (!strcmp(argv[i], "--cpu")) use_gpu = 0;
        else if (!strcmp(argv[i], "--cuda-lib") && i + 1 < argc) cuda_lib_path = argv[++i];
        else if (!strcmp(argv[i], "--batch") && i + 1 < argc) batch_b = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-h") || !strcmp(argv[i], "--help")) { usage(argv[0]); return 0; }
        else { fprintf(stderr, "Unknown arg: %s\n", argv[i]); usage(argv[0]); return 2; }
    }
    if (!model_path) { usage(argv[0]); return 2; }

    double t_start = now_ms();

    /* Load optional CUDA backend first (enables unified zero-copy load on integrated ARM64 GPUs) */
    void *cuda_dl = NULL;
    fn_cuda_init p_init = NULL;
    fn_cuda_load_unified p_load_unified = NULL;
    fn_cuda_attach_model p_attach = NULL;
    fn_cuda_slot_prefill p_slot_prefill = NULL;
    fn_cuda_batch_step p_batch_step = NULL;
    fn_cuda_slot_reset p_slot_reset = NULL;

    if (use_gpu) {
        cuda_dl = dlopen(cuda_lib_path, RTLD_NOW | RTLD_LOCAL);
        if (!cuda_dl) {
            fprintf(stderr, "[awzeal-bench] warning: could not load %s (%s); falling back to CPU\n",
                    cuda_lib_path, dlerror());
            use_gpu = 0;
        } else {
            p_init         = (fn_cuda_init)dlsym(cuda_dl, "awzeal_cuda_init");
            p_load_unified = (fn_cuda_load_unified)dlsym(cuda_dl, "awzeal_cuda_load_unified");
            p_attach       = (fn_cuda_attach_model)dlsym(cuda_dl, "awzeal_cuda_attach_model");
            p_slot_prefill = (fn_cuda_slot_prefill)dlsym(cuda_dl, "awzeal_cuda_slot_prefill");
            p_batch_step   = (fn_cuda_batch_step)dlsym(cuda_dl, "awzeal_cuda_batch_step");
            p_slot_reset   = (fn_cuda_slot_reset)dlsym(cuda_dl, "awzeal_cuda_slot_reset");
        }
    }

    const uint8_t *model_buf = NULL;
    size_t model_size = 0;
    int mapped = 0;

    if (use_gpu && p_load_unified) {
        model_buf = (const uint8_t *)p_load_unified(model_path, &model_size);
    }
    if (!model_buf) {
        int fd = open(model_path, O_RDONLY);
        if (fd < 0) { perror("open model"); return 1; }
        struct stat st;
        if (fstat(fd, &st) != 0 || st.st_size <= 0) { perror("fstat model"); close(fd); return 1; }
        model_size = (size_t)st.st_size;
        void *p = mmap(NULL, model_size, PROT_READ, MAP_PRIVATE, fd, 0);
        close(fd);
        if (p == MAP_FAILED) { perror("mmap model"); return 1; }
        model_buf = (const uint8_t *)p;
        mapped = 1;
    }

    uint64_t arena_bytes = (uint64_t)arena_mb * 1024ULL * 1024ULL;
    uint8_t *arena = (uint8_t *)aligned_alloc(64, arena_bytes);
    if (!arena) { fprintf(stderr, "OOM allocating %" PRIu64 " MiB arena\n", (uint64_t)arena_mb); return 1; }
    memset(arena, 0, arena_bytes);

    if (use_gpu) bz_set_gpu_only_kv(1);
    if (threads < 1) threads = 1;
    if (threads > 64) threads = 64;
    bz_threads(threads);

    pthread_t workers[64];
    int n_workers = (int)(threads - 1);
    for (int w = 0; w < n_workers; w++) {
        pthread_create(&workers[w], NULL, worker_entry, (void *)(intptr_t)(w + 1));
    }

    int64_t rc = bz_init(model_buf, (uint64_t)model_size, arena, arena_bytes, ctx);
    if (rc < 0) {
        fprintf(stderr, "bz_init failed: %" PRId64 " (arena needed: %.1f MiB)\n",
                rc, (double)bz_stat(6) / (1024.0 * 1024.0));
        return 1;
    }

    bz_model_desc_t desc;
    memset(&desc, 0, sizeof(desc));
    bz_fill_model_desc(&desc);

    if (use_gpu && p_init && p_attach) {
        bz_gpu_hooks_t hooks;
        memset(&hooks, 0, sizeof(hooks));
        if (p_init(&hooks, 1000u) == 0 && p_attach(&desc, &hooks) == 0) {
            bz_set_gpu_hooks(&hooks);
        } else {
            fprintf(stderr, "[awzeal-bench] GPU attach failed; continuing on CPU\n");
            use_gpu = 0;
        }
    }

    double load_ms = now_ms() - t_start;
    double arena_used_mb = (double)bz_stat(2) / (1024.0 * 1024.0);

    printf("model       : %s (%.2f MiB)\n", model_path, (double)model_size / (1024.0 * 1024.0));
    printf("backend     : %s | layers=%" PRId64 " embd=%" PRId64 " vocab=%" PRId64 " ctx=%" PRId64 "\n",
           use_gpu ? "CUDA (awzeal)" : "CPU (zero-libc C)", desc.n_layer, desc.n_embd, desc.n_vocab, ctx);
    printf("cold_init   : %.2f ms | host_arena_used=%.2f MiB\n", load_ms, arena_used_mb);

    /* Single-agent (batch=1) prefill + decode */
    double t_pf0 = now_ms();
    int64_t n_prompt = bz_begin((const uint8_t *)prompt, think);
    double pf_ms = now_ms() - t_pf0;
    if (n_prompt < 0) { fprintf(stderr, "bz_begin failed: %" PRId64 "\n", n_prompt); return 1; }

    printf("output      : ");
    fflush(stdout);

    uint8_t tok_buf[256];
    int64_t n_gen = 0;
    double t_first_tok = 0.0;
    double t_dec0 = now_ms();

    for (int64_t s = 0; s < max_tokens; s++) {
        int64_t n = bz_next(tok_buf, (int64_t)sizeof(tok_buf) - 1);
        if (n < 0) break;
        if (n_gen == 0) t_first_tok = now_ms();
        tok_buf[n] = '\0';
        fputs((const char *)tok_buf, stdout);
        fflush(stdout);
        n_gen++;
    }
    double dec_ms = now_ms() - t_dec0;
    double ttft_ms = pf_ms + (t_first_tok > t_dec0 ? (t_first_tok - t_dec0) : 0.0);
    double pf_tps = (pf_ms > 0.0) ? ((double)n_prompt * 1000.0 / pf_ms) : 0.0;
    double dec_tps = (dec_ms > 0.0 && n_gen > 0) ? ((double)n_gen * 1000.0 / dec_ms) : 0.0;

    printf("\n\n--- batch=1 metrics ---\n");
    printf("prefill     : %" PRId64 " tok in %.2f ms (%.2f tok/s)\n", n_prompt, pf_ms, pf_tps);
    printf("ttft        : %.2f ms\n", ttft_ms);
    printf("decode_b1   : %" PRId64 " tok in %.2f ms (%.2f tok/s)\n", n_gen, dec_ms, dec_tps);

    /* Optional multi-slot bucketed CUDA Graph batch benchmark */
    if (use_gpu && batch_b > 0 && p_slot_prefill && p_batch_step && p_slot_reset) {
        if (batch_b > 8) batch_b = 8;
        int32_t ids[1024];
        int64_t n_ids = bz_chat_ids((const uint8_t *)prompt, think, ids, 1024);
        if (n_ids > 0) {
            float *x_pf = (float *)calloc((size_t)n_ids * (size_t)desc.n_embd, sizeof(float));
            float *x_step = (float *)calloc((size_t)batch_b * (size_t)desc.n_embd, sizeof(float));
            uint32_t slots[8], pos[8];
            int32_t next_ids[8];
            bz_embed_ids(ids, n_ids, x_pf);
            for (int b = 0; b < batch_b; b++) {
                p_slot_reset((uint32_t)b);
                int32_t first_id = 0;
                p_slot_prefill((uint32_t)b, x_pf, (uint32_t)n_ids, 0u, 1, &first_id);
                slots[b] = (uint32_t)b;
                pos[b] = (uint32_t)n_ids;
                next_ids[b] = first_id;
            }
            /* Warmup 1 step for CUDA Graph capture */
            for (int b = 0; b < batch_b; b++) bz_embed_ids(&next_ids[b], 1, x_step + (size_t)b * (size_t)desc.n_embd);
            p_batch_step(x_step, slots, pos, (uint32_t)batch_b, next_ids);
            for (int b = 0; b < batch_b; b++) pos[b]++;

            int steps = (int)(max_tokens > 1 ? max_tokens : 32);
            double t_b0 = now_ms();
            for (int s = 0; s < steps; s++) {
                for (int b = 0; b < batch_b; b++) {
                    bz_embed_ids(&next_ids[b], 1, x_step + (size_t)b * (size_t)desc.n_embd);
                }
                if (p_batch_step(x_step, slots, pos, (uint32_t)batch_b, next_ids) != 0) break;
                for (int b = 0; b < batch_b; b++) pos[b]++;
            }
            double b_ms = now_ms() - t_b0;
            double agg_tps = (b_ms > 0.0) ? ((double)(steps * batch_b) * 1000.0 / b_ms) : 0.0;
            printf("\n--- batch=%d CUDA Graph metrics ---\n", batch_b);
            printf("decode_b%d   : %d total tok (%d steps x %d slots) in %.2f ms (%.2f tok/s agg | %.2f tok/s per-stream)\n",
                   batch_b, steps * batch_b, steps, batch_b, b_ms, agg_tps, agg_tps / (double)batch_b);
            free(x_pf);
            free(x_step);
        }
    }

    atomic_store_explicit(&g_worker_stop, 1, memory_order_relaxed);
    for (int w = 0; w < n_workers; w++) pthread_join(workers[w], NULL);

    if (mapped) munmap((void *)model_buf, model_size);
    free(arena);
    if (cuda_dl) dlclose(cuda_dl);
    return 0;
}
