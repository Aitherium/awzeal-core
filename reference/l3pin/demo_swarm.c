// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
// Copyright 2026 Aitherium
//
// demo_swarm: N single-core workers over one synthetic weight file, shared RO
// mmap vs private malloc+read copies. Usage:
//   ./demo_swarm [-n workers] [-m passes] [-l layers] [-r rows] [-c cols]
#include "l3pin.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    l3pin_swarm_cfg c = { .n_workers = 4, .passes = 8, .n_layers = 16,
                          .rows = 512, .cols = 1024 };
    int opt;
    while ((opt = getopt(argc, argv, "n:m:l:r:c:")) != -1) {
        int v = atoi(optarg);
        if (v <= 0) { fprintf(stderr, "bad -%c\n", opt); return 2; }
        switch (opt) {
        case 'n': c.n_workers = v; break;
        case 'm': c.passes = v; break;
        case 'l': c.n_layers = v; break;
        case 'r': c.rows = v; break;
        case 'c': c.cols = v; break;
        default: return 2;
        }
    }
    c.l3_bytes = l3pin_l3_bytes();
    /* Reserve room for each worker's activations plus a fixed margin. Because
     * the weights are one shared physical copy, hot layers are counted once,
     * not once per worker. */
    c.reserve_bytes = (size_t)c.n_workers * (c.rows + c.cols) * sizeof(float) * 4
                    + ((size_t)2 << 20);

    const char *tmp = getenv("TMPDIR");
    char path[4096];
    snprintf(path, sizeof path, "%s/l3pin_weightsXXXXXX", tmp && *tmp ? tmp : "/tmp");
    size_t n_floats = (size_t)c.n_layers * c.rows * c.cols;
    if (l3pin_make_weight_file(path, n_floats, 42)) { perror("weights"); return 1; }

    printf("workers=%d passes=%d layers=%d layer=%zu KiB file=%zu MiB L3=%zu KiB reserve=%zu KiB\n",
           c.n_workers, c.passes, c.n_layers, (size_t)c.rows * c.cols * 4 / 1024,
           n_floats * 4 >> 20, c.l3_bytes / 1024, c.reserve_bytes / 1024);
    int rc = 0;
    for (int shared = 1; shared >= 0; shared--) {
        c.shared = shared;
        l3pin_swarm_result r;
        if (l3pin_swarm_run(path, &c, &r)) { fprintf(stderr, "swarm failed\n"); rc = 1; break; }
        printf("%-16s hot=%d/%d  tok-eq passes/s=%9.2f  summed PSS=%8ld kB  checksum=%.6f\n",
               shared ? "shared RO mmap" : "private copies", r.n_hot, c.n_layers,
               r.passes_per_s, r.pss_kb_sum, r.checksum);
    }
    unlink(path);
    return rc;
}
