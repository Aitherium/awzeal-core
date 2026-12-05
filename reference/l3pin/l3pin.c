// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
// Copyright 2026 Aitherium
#include "l3pin.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#if (defined(__x86_64__) || defined(__i386__)) && !defined(L3PIN_GENERIC_PREFETCH)
#include <xmmintrin.h>
#define PF_HOT(p)  _mm_prefetch((const char *)(p), _MM_HINT_T0)
#define PF_COLD(p) _mm_prefetch((const char *)(p), _MM_HINT_NTA)
#else /* aarch64 and other GCC/Clang targets; -DL3PIN_GENERIC_PREFETCH to force */
#define PF_HOT(p)  __builtin_prefetch((p), 0, 3)
#define PF_COLD(p) __builtin_prefetch((p), 0, 0)
#endif

int l3pin_select_layers(const size_t *layer_bytes, int n_layers, size_t l3_bytes,
                        size_t reserve_bytes, int *out_hot)
{
    if (!layer_bytes || !out_hot || n_layers <= 0) return 0;
    for (int i = 0; i < n_layers; i++) out_hot[i] = 0;
    if (l3_bytes <= reserve_bytes) return 0;
    size_t budget = l3_bytes - reserve_bytes, used = 0;
    int k = 0;
    for (int i = 0; i < n_layers; i++) {
        /* used < budget always holds, so this is overflow-free and strict. */
        if (layer_bytes[i] < budget - used) {
            used += layer_bytes[i];
            out_hot[i] = 1;
            k++;
        }
    }
    return k;
}

void *l3pin_map_shared_ro(const char *path, size_t *size_out, int willneed)
{
    int fd = open(path, O_RDONLY | O_CLOEXEC);
    if (fd < 0) return NULL;
    struct stat st;
    if (fstat(fd, &st) != 0 || st.st_size <= 0) { close(fd); return NULL; }
    void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_SHARED, fd, 0);
    close(fd); /* the mapping keeps the file referenced */
    if (p == MAP_FAILED) return NULL;
    if (willneed) (void)madvise(p, (size_t)st.st_size, MADV_WILLNEED);
    if (size_out) *size_out = (size_t)st.st_size;
    return p;
}

void l3pin_unmap(void *p, size_t size) { if (p) munmap(p, size); }

/* One prefetch per 64-byte line (16 floats); 8 independent accumulators,
 * fixed reduction tree. The prefetch hint is the only difference. */
#define DOT_BODY(PF)                                                         \
    float acc[8] = {0};                                                      \
    int i = 0;                                                               \
    for (; i + 8 <= n; i += 8) {                                             \
        if ((i & 15) == 0) PF(w + i + L3PIN_PREFETCH_FLOATS);                \
        for (int j = 0; j < 8; j++) acc[j] += w[i + j] * x[i + j];           \
    }                                                                        \
    float s = ((acc[0] + acc[1]) + (acc[2] + acc[3])) +                      \
              ((acc[4] + acc[5]) + (acc[6] + acc[7]));                       \
    for (; i < n; i++) s += w[i] * x[i];                                     \
    return s;

static float dot_t0(const float *w, const float *x, int n)  { DOT_BODY(PF_HOT) }
static float dot_nta(const float *w, const float *x, int n) { DOT_BODY(PF_COLD) }

float l3pin_dot_row(const float *w, const float *x, int n, int hot)
{
    return hot ? dot_t0(w, x, n) : dot_nta(w, x, n);
}

void l3pin_matvec(const float *w, const float *x, float *y, int rows, int cols, int hot)
{
    for (int r = 0; r < rows; r++)
        y[r] = l3pin_dot_row(w + (size_t)r * cols, x, cols, hot);
}

size_t l3pin_l3_bytes(void)
{
#ifdef _SC_LEVEL3_CACHE_SIZE
    long v = sysconf(_SC_LEVEL3_CACHE_SIZE);
    if (v > 0) return (size_t)v;
#endif
    FILE *f = fopen("/sys/devices/system/cpu/cpu0/cache/index3/size", "r");
    if (f) {
        unsigned long n = 0; char unit = 0;
        int got = fscanf(f, "%lu%c", &n, &unit);
        fclose(f);
        if (got >= 1 && n > 0)
            return (size_t)n * (unit == 'K' ? 1024u : unit == 'M' ? 1048576u : 1u);
    }
    return (size_t)32 << 20;
}

long l3pin_pss_kb(void)
{
    /* smaps_rollup has one "Pss:" line; older kernels: sum over smaps. */
    FILE *f = fopen("/proc/self/smaps_rollup", "r");
    if (!f) f = fopen("/proc/self/smaps", "r");
    if (!f) return -1;
    char line[256];
    long total = 0, v;
    int found = 0;
    while (fgets(line, sizeof line, f))
        if (strncmp(line, "Pss:", 4) == 0 && sscanf(line + 4, "%ld", &v) == 1) {
            total += v;
            found = 1;
        }
    fclose(f);
    return found ? total : -1;
}

int l3pin_make_weight_file(char *path_template, size_t n_floats, unsigned seed)
{
    int fd = mkstemp(path_template);
    if (fd < 0) return -1;
    float buf[4096];
    uint32_t s = seed ? seed : 1u;
    size_t left = n_floats;
    while (left) {
        size_t m = left < 4096 ? left : 4096;
        for (size_t i = 0; i < m; i++) {
            s = s * 1664525u + 1013904223u;            /* LCG */
            buf[i] = (float)((int32_t)(s >> 8) - (1 << 23)) / (float)(1 << 23);
        }
        if (write(fd, buf, m * sizeof(float)) != (ssize_t)(m * sizeof(float))) {
            close(fd);
            return -1;
        }
        left -= m;
    }
    return close(fd);
}

static double now_s(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static int read_full(int fd, void *buf, size_t n)
{
    char *p = buf;
    while (n) {
        ssize_t r = read(fd, p, n);
        if (r <= 0) return -1;
        p += r; n -= (size_t)r;
    }
    return 0;
}

typedef struct { long pss_kb; double pps; double checksum; } worker_msg;

static void worker(const char *path, const l3pin_swarm_cfg *c, const int *hot,
                   int ready_w, int go_r, int res_w, int quit_r)
{
    size_t layer_floats = (size_t)c->rows * c->cols;
    size_t total = layer_floats * (size_t)c->n_layers * sizeof(float), sz = 0;
    const float *W;
    if (c->shared) {
        W = l3pin_map_shared_ro(path, &sz, 1);
        if (!W || sz < total) _exit(2);
    } else {
        float *priv = malloc(total);
        int fd = open(path, O_RDONLY);
        if (!priv || fd < 0 || read_full(fd, priv, total) != 0) _exit(2);
        close(fd);
        W = priv;
    }
    float *x = malloc(sizeof(float) * (size_t)c->cols);
    float *y = malloc(sizeof(float) * (size_t)c->rows);
    if (!x || !y) _exit(2);
    for (int i = 0; i < c->cols; i++) x[i] = (float)((i % 7) - 3) * 0.125f;

    double cs = 0.0, t0 = now_s();
    for (int p = 0; p < c->passes; p++)
        for (int l = 0; l < c->n_layers; l++) {
            l3pin_matvec(W + (size_t)l * layer_floats, x, y, c->rows, c->cols, hot[l]);
            cs += (double)y[0] + (double)y[c->rows - 1];
        }
    double dt = now_s() - t0;

    char b = 'r';
    if (write(ready_w, &b, 1) != 1) _exit(3);
    (void)read(go_r, &b, 1);                   /* EOF once all are ready */
    worker_msg m = { l3pin_pss_kb(), dt > 0 ? c->passes / dt : 0.0, cs };
    if (write(res_w, &m, sizeof m) != (ssize_t)sizeof m) _exit(3);
    (void)read(quit_r, &b, 1);                 /* stay mapped until sampled */
    _exit(0);
}

int l3pin_swarm_run(const char *path, const l3pin_swarm_cfg *c, l3pin_swarm_result *out)
{
    if (!path || !c || !out || c->n_workers <= 0 || c->n_layers <= 0) return -1;
    memset(out, 0, sizeof *out);
    size_t *lb = malloc(sizeof(size_t) * (size_t)c->n_layers);
    int *hot = malloc(sizeof(int) * (size_t)c->n_layers);
    if (!lb || !hot) { free(lb); free(hot); return -1; }
    for (int i = 0; i < c->n_layers; i++) lb[i] = (size_t)c->rows * c->cols * sizeof(float);
    out->n_hot = l3pin_select_layers(lb, c->n_layers, c->l3_bytes, c->reserve_bytes, hot);

    int ready[2], go[2], res[2], quit[2];
    if (pipe(ready) || pipe(go) || pipe(res) || pipe(quit)) return -1;
    pid_t *pids = calloc((size_t)c->n_workers, sizeof(pid_t));
    for (int w = 0; w < c->n_workers; w++) {
        pids[w] = fork();
        if (pids[w] == 0) {
            close(ready[0]); close(go[1]); close(res[0]); close(quit[1]);
            worker(path, c, hot, ready[1], go[0], res[1], quit[0]);
        }
    }
    close(ready[1]); close(go[0]); close(res[1]); close(quit[0]);

    int ok = 1;
    char b;
    for (int w = 0; w < c->n_workers; w++) if (read_full(ready[0], &b, 1)) ok = 0;
    close(go[1]);                              /* release the barrier */
    for (int w = 0; w < c->n_workers; w++) {
        worker_msg m;
        if (read_full(res[0], &m, sizeof m)) { ok = 0; break; }
        if (w == 0) out->checksum = m.checksum;
        else if (m.checksum != out->checksum) ok = 0;
        out->pss_kb_sum += m.pss_kb;
        out->passes_per_s += m.pps;
    }
    close(quit[1]);
    for (int w = 0; w < c->n_workers; w++) {
        int st = 0;
        if (pids[w] <= 0 || waitpid(pids[w], &st, 0) < 0 || !WIFEXITED(st) || WEXITSTATUS(st))
            ok = 0;
    }
    close(ready[0]); close(res[0]);
    free(pids); free(lb); free(hot);
    out->ok = ok;
    return ok ? 0 : -1;
}
