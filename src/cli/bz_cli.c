/* bz_cli.c -- standalone greedy smoke test + batch=1 decode timing for libawzeal_bonsai.so
 * (optionally with libawzeal_cuda.so full-GPU forward). Staging only; no server, no slots.
 *
 *   bz_cli <bonsai.so> <model.gguf> "<prompt>" [n_gen=64] [threads=8] [cuda.so|-] [ctx=2048] [think=0]
 */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <pthread.h>
#include <time.h>
#include <unistd.h>

typedef int64_t (*fn_init)(const uint8_t *, uint64_t, uint8_t *, uint64_t, int64_t);
typedef int64_t (*fn_i64)(int64_t);
typedef int64_t (*fn_void)(void);
typedef int64_t (*fn_chat)(const uint8_t *, int64_t, int32_t *, int64_t);
typedef float *(*fn_eval)(const int32_t *, int64_t, int64_t, int64_t);
typedef int64_t (*fn_argmax)(const float *);
typedef int64_t (*fn_piece)(int64_t, uint8_t *, int64_t);
typedef int64_t (*fn_tokid)(const char *);
typedef void (*fn_hooks)(const void *);
typedef int (*fn_desc)(void *);
typedef void (*fn_gpuonly)(int);
typedef int (*fn_cinit)(void *, uint32_t);
typedef int (*fn_cattach)(const void *, void *);

static fn_i64 p_worker;
static volatile int g_stop;
static void *worker(void *arg) {
    int64_t tid = (int64_t)(intptr_t)arg;
    while (!g_stop) p_worker(tid);
    return 0;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

#define SYM(h, T, n) T n = (T)dlsym(h, #n); if (!n) { fprintf(stderr, "missing %s\n", #n); return 2; }

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: %s bonsai.so model.gguf prompt [n_gen] [threads] [cuda.so|-] [ctx] [think]\n", argv[0]); return 1; }
    int n_gen = argc > 4 ? atoi(argv[4]) : 64;
    int default_threads = (int)sysconf(_SC_NPROCESSORS_ONLN);
    if (default_threads < 1) default_threads = 1;
    if (default_threads > 8) default_threads = 8;
    int threads = (argc > 5 && atoi(argv[5]) > 0) ? atoi(argv[5]) : default_threads;
    const char *cuda = (argc > 6 && strcmp(argv[6], "-")) ? argv[6] : 0;
    int64_t ctx = argc > 7 ? atoll(argv[7]) : 2048;
    int think = argc > 8 ? atoi(argv[8]) : 0;

    void *h = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL);
    if (!h) { fprintf(stderr, "dlopen %s: %s\n", argv[1], dlerror()); return 2; }
    SYM(h, fn_init, bz_init); SYM(h, fn_i64, bz_stat); SYM(h, fn_i64, bz_threads); SYM(h, fn_i64, bz_worker);
    SYM(h, fn_chat, bz_chat_ids); SYM(h, fn_eval, bz_eval); SYM(h, fn_argmax, bz_argmax);
    SYM(h, fn_piece, bz_piece); SYM(h, fn_tokid, bz_token_id); SYM(h, fn_hooks, bonsai_set_gpu_hooks);
    SYM(h, fn_desc, bz_fill_model_desc);
    p_worker = bz_worker;

#ifndef MAP_POPULATE
#define MAP_POPULATE 0
#endif

    int fd = open(argv[2], O_RDONLY);
    if (fd < 0) { perror("open model"); return 2; }
    struct stat st; fstat(fd, &st);
    uint8_t *model = mmap(0, st.st_size, PROT_READ, MAP_PRIVATE | MAP_POPULATE, fd, 0);
    if (model == MAP_FAILED) { perror("mmap"); return 2; }
    uint64_t arena_sz = 768ull << 20;
    uint8_t *arena = mmap(0, arena_sz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);

    void *ch = 0;
    fn_cinit p_cinit = 0;
    fn_cattach p_cattach = 0;
    fn_cinit p_vinit = 0;
    if (cuda) {
        ch = dlopen(cuda, RTLD_NOW | RTLD_LOCAL);
        if (!ch) { fprintf(stderr, "dlopen %s: %s\n", cuda, dlerror()); return 2; }
        p_cinit = (fn_cinit)dlsym(ch, "awzeal_cuda_init");
        p_cattach = (fn_cattach)dlsym(ch, "awzeal_cuda_attach_model");
        p_vinit = (fn_cinit)dlsym(ch, "awzeal_vulkan_init");
        if (p_cinit && p_cattach) {
            fn_gpuonly gp = (fn_gpuonly)dlsym(h, "bz_set_gpu_only_kv");
            if (gp) gp(1);
        }
    }
    double t0 = now_s();
    int64_t rc = bz_init(model, st.st_size, arena, arena_sz, ctx);
    if (rc < 0) { fprintf(stderr, "bz_init rc=%lld needed=%lld\n", (long long)rc, (long long)bz_stat(6)); return 3; }
    printf("[cli] bz_init ok %.2fs vocab=%lld arena_used=%.1f MiB ctx=%lld\n", now_s() - t0,
           (long long)bz_stat(3), bz_stat(2) / 1048576.0, (long long)ctx);

    static uint8_t hooks[256];
    static uint8_t desc[1 << 16];
    if (cuda) {
        if (p_cinit && p_cattach) {
            if (p_cinit(hooks, 1000) != 0) { fprintf(stderr, "awzeal_cuda_init failed\n"); return 4; }
            if (bz_fill_model_desc(desc) != 0) { fprintf(stderr, "fill desc failed\n"); return 4; }
            t0 = now_s();
            int arc = p_cattach(desc, hooks);
            if (arc != 0) { fprintf(stderr, "attach_model rc=%d\n", arc); return 4; }
            bonsai_set_gpu_hooks(hooks);
            printf("[cli] CUDA full-GPU forward attached in %.2fs\n", now_s() - t0);
        } else if (p_vinit) {
            t0 = now_s();
            if (p_vinit(hooks, 1000) != 0) { fprintf(stderr, "awzeal_vulkan_init failed\n"); return 4; }
            bonsai_set_gpu_hooks(hooks);
            printf("[cli] Vulkan GPU matmul hooks attached in %.2fs\n", now_s() - t0);
        } else {
            fprintf(stderr, "backend %s missing awzeal_cuda_init / awzeal_vulkan_init\n", cuda);
            return 4;
        }
    }

    pthread_t th[64];
    if (threads > 1) {
        bz_threads(threads);
        for (int i = 1; i < threads && i < 64; i++) pthread_create(&th[i], 0, worker, (void *)(intptr_t)i);
    }

    static int32_t ids[8192];
    int64_t n = bz_chat_ids((const uint8_t *)argv[3], think, ids, 8192);
    if (n <= 0) { fprintf(stderr, "chat_ids rc=%lld\n", (long long)n); return 5; }
    int64_t eos1 = bz_token_id("<|im_end|>"), eos2 = bz_token_id("<|endoftext|>");
    /* BZ_DUMP=<prefix>: <prefix>.ids = int32 [n_prompt, prompt ids..., generated ids...],
     * <prefix>.logits = f32 [n_gen][vocab], row k = the logits that produced generated token k */
    const char *dump = getenv("BZ_DUMP");
    FILE *f_ids = 0, *f_lg = 0;
    int64_t vocab = bz_stat(3);
    if (dump) {
        char pth[1024];
        snprintf(pth, sizeof pth, "%s.ids", dump); f_ids = fopen(pth, "wb");
        snprintf(pth, sizeof pth, "%s.logits", dump); f_lg = fopen(pth, "wb");
        if (!f_ids || !f_lg) { perror("dump"); return 5; }
        int32_t np = (int32_t)n;
        fwrite(&np, 4, 1, f_ids);
        fwrite(ids, 4, (size_t)n, f_ids);
    }

    t0 = now_s();
    float *lg = 0;
    int64_t pos = 0;
    while (pos < n) {   /* prefill in BZ_TMAX chunks */
        int64_t c = n - pos > 32 ? 32 : n - pos;
        lg = bz_eval(ids + pos, c, pos, pos + c == n);
        if (!lg && pos + c == n) { fprintf(stderr, "prefill eval failed\n"); return 6; }
        pos += c;
    }
    double t_pf = now_s() - t0;
    int32_t tok = (int32_t)bz_argmax(lg);
    printf("[cli] prompt_tokens=%lld prefill=%.3fs (%.1f tok/s)\n--- output ---\n", (long long)n, t_pf, n / t_pf);
    fflush(stdout);

    int gen = 0;
    double t_dec0 = now_s(), t_first = 0;
    uint8_t buf[256];
    while (gen < n_gen) {
        if (f_lg) { fwrite(lg, 4, (size_t)vocab, f_lg); fwrite(&tok, 4, 1, f_ids); }
        int64_t l = bz_piece(tok, buf, sizeof(buf) - 1);
        if (l > 0) { fwrite(buf, 1, l, stdout); fflush(stdout); }
        gen++;
        if (tok == eos1 || tok == eos2) break;
        if (gen == 1) t_first = now_s();
        lg = bz_eval(&tok, 1, pos, 1);
        if (!lg) { fprintf(stderr, "\ndecode eval failed at %d\n", gen); return 7; }
        pos++;
        tok = (int32_t)bz_argmax(lg);
    }
    double t_end = now_s();
    int timed = gen - 1;
    printf("\n--- end ---\n[cli] generated=%d decode_steps_timed=%d decode=%.3fs batch1=%.2f tok/s (first-token excluded) total_pos=%lld\n",
           gen, timed > 0 ? timed : 0, t_end - (t_first ? t_first : t_dec0),
           timed > 0 ? timed / (t_end - t_first) : 0.0, (long long)pos);
    (void)t_dec0;
    if (f_ids) { fclose(f_ids); fclose(f_lg); }
    g_stop = 1;
    fflush(stdout);
    fflush(stderr);
    _exit(0);
}
