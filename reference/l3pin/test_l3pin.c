// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
// Copyright 2026 Aitherium
#include "l3pin.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fails = 0;
#define CHECK(cond) do { if (!(cond)) { fails++; \
    fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); } } while (0)

static void test_select(void)
{
    int hot[8];
    { size_t lb[] = {50, 60, 70};               /* nothing fits */
      CHECK(l3pin_select_layers(lb, 3, 100, 60, hot) == 0);
      CHECK(!hot[0] && !hot[1] && !hot[2]); }
    { size_t lb[] = {10, 20, 30};               /* everything fits */
      CHECK(l3pin_select_layers(lb, 3, 1000, 100, hot) == 3);
      CHECK(hot[0] && hot[1] && hot[2]); }
    { size_t lb[] = {60, 40};                   /* 60+40 == 100: strict < rejects */
      CHECK(l3pin_select_layers(lb, 2, 110, 10, hot) == 1);
      CHECK(hot[0] == 1 && hot[1] == 0); }
    { size_t lb[] = {60, 39};                   /* 99 < 100: admitted */
      CHECK(l3pin_select_layers(lb, 2, 110, 10, hot) == 2); }
    { size_t lb[] = {100};                      /* single layer == budget */
      CHECK(l3pin_select_layers(lb, 1, 100, 0, hot) == 0); }
    { size_t lb[] = {1};                        /* reserve >= l3 */
      CHECK(l3pin_select_layers(lb, 1, 100, 100, hot) == 0);
      CHECK(l3pin_select_layers(lb, 1, 100, 200, hot) == 0); }
    { size_t lb[] = {30, 80, 30, 30};           /* greedy first-fit, caller order */
      CHECK(l3pin_select_layers(lb, 4, 100, 0, hot) == 3);
      CHECK(hot[0] && !hot[1] && hot[2] && hot[3]); }
    CHECK(l3pin_select_layers(NULL, 3, 100, 0, hot) == 0);
    CHECK(l3pin_select_layers((size_t[]){1}, 0, 100, 0, hot) == 0);
}

static void test_dot_bitexact(void)
{
    const int lens[] = {1, 7, 8, 15, 16, 63, 64, 65, 1000, 4096, 4099};
    float *w = malloc(sizeof(float) * 4200), *x = malloc(sizeof(float) * 4200);
    unsigned s = 7;
    for (int i = 0; i < 4200; i++) {
        s = s * 1103515245u + 12345u; w[i] = (float)(s >> 9) / 4194304.0f - 1.0f;
        s = s * 1103515245u + 12345u; x[i] = (float)(s >> 9) / 4194304.0f - 1.0f;
    }
    for (size_t t = 0; t < sizeof lens / sizeof lens[0]; t++) {
        int n = lens[t];
        float a = l3pin_dot_row(w, x, n, 1), b = l3pin_dot_row(w, x, n, 0);
        CHECK(memcmp(&a, &b, sizeof a) == 0);
        double ref = 0;
        for (int i = 0; i < n; i++) ref += (double)w[i] * x[i];
        CHECK(fabs(ref - a) <= 1e-3 * (1.0 + fabs(ref)));
    }
    float y0[64], y1[64];
    l3pin_matvec(w, x, y0, 64, 64, 1);
    l3pin_matvec(w, x, y1, 64, 64, 0);
    CHECK(memcmp(y0, y1, sizeof y0) == 0);
    free(w); free(x);
}

static void test_shared_pss(void)
{
    const char *tmp = getenv("TMPDIR");
    char path[4096];
    snprintf(path, sizeof path, "%s/l3pin_testXXXXXX", tmp && *tmp ? tmp : "/tmp");
    l3pin_swarm_cfg c = { .n_workers = 4, .passes = 2, .n_layers = 8, .rows = 256,
                          .cols = 1024, .l3_bytes = (size_t)4 << 20,
                          .reserve_bytes = (size_t)1 << 20 };
    size_t n_floats = (size_t)c.n_layers * c.rows * c.cols;   /* 8 MiB */
    CHECK(l3pin_make_weight_file(path, n_floats, 3) == 0);

    size_t sz = 0;
    const float *m = l3pin_map_shared_ro(path, &sz, 1);
    CHECK(m && sz == n_floats * sizeof(float));
    l3pin_unmap((void *)m, sz);
    CHECK(l3pin_map_shared_ro("/nonexistent/l3pin", &sz, 0) == NULL);

    l3pin_swarm_result sh, pr;
    c.shared = 1; CHECK(l3pin_swarm_run(path, &c, &sh) == 0);
    c.shared = 0; CHECK(l3pin_swarm_run(path, &c, &pr) == 0);
    unlink(path);
    CHECK(sh.ok && pr.ok);
    CHECK(sh.n_hot == 2);                       /* 1 MiB layers, budget 3 MiB, strict */
    CHECK(sh.checksum == pr.checksum);          /* same math either way */
    long file_kb = (long)(n_floats * sizeof(float) / 1024);
    printf("N=4 summed PSS: shared=%ld kB private=%ld kB (file %ld kB)\n",
           sh.pss_kb_sum, pr.pss_kb_sum, file_kb);
    CHECK(sh.pss_kb_sum > 0 && pr.pss_kb_sum > 0);
    CHECK(sh.pss_kb_sum < pr.pss_kb_sum);
    /* private holds ~4 copies, shared ~1: expect at least ~2 copies saved */
    CHECK(pr.pss_kb_sum - sh.pss_kb_sum > 2 * file_kb);
}

int main(void)
{
    test_select();
    test_dot_bitexact();
    test_shared_pss();
    if (fails) { printf("l3pin: %d check(s) FAILED\n", fails); return 1; }
    printf("l3pin: all tests passed\n");
    return 0;
}
