// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
// Copyright 2026 Aitherium
//
// l3pin: reference implementation of selective last-level-cache (L3) layer
// pinning for N concurrent single-core CPU inference workers that share one
// read-only weight mapping. Reference code for a defensive publication; not
// the production engine.
#ifndef L3PIN_H
#define L3PIN_H

#include <stddef.h>

/* Prefetch distance in floats (256 B = 4 cache lines ahead). */
#define L3PIN_PREFETCH_FLOATS 64

/* Pick the hot (L3-pinned) layer set. Greedy first-fit over the order the
 * caller passes (index 0 first; permute layer_bytes to change priority).
 * A layer is admitted iff (sum_hot + layer_bytes[i]) < l3_bytes - reserve_bytes
 * (strict). out_hot[i] is set to 1 for hot layers, 0 otherwise.
 * Returns k = number of hot layers (0 if l3_bytes <= reserve_bytes). */
int l3pin_select_layers(const size_t *layer_bytes, int n_layers, size_t l3_bytes,
                        size_t reserve_bytes, int *out_hot);

/* open() + mmap(PROT_READ, MAP_SHARED) so that every worker process maps the
 * same physical page-cache copy. willneed != 0 issues madvise(MADV_WILLNEED).
 * Returns NULL on failure. */
void *l3pin_map_shared_ro(const char *path, size_t *size_out, int willneed);
void l3pin_unmap(void *p, size_t size);

/* Float row dot. hot != 0 prefetches with T0 (keep in all cache levels, so
 * the line stays resident in L3 across passes); hot == 0 prefetches with NTA
 * (non-temporal, minimise pollution by streamed layers). Both paths perform
 * the identical arithmetic in the identical order, so results are bit-exact. */
float l3pin_dot_row(const float *w, const float *x, int n, int hot);
void l3pin_matvec(const float *w, const float *x, float *y, int rows, int cols, int hot);

/* Last-level cache size in bytes (sysconf, then sysfs, then 32 MiB). */
size_t l3pin_l3_bytes(void);
/* Proportional set size of the calling process in kB, or -1. */
long l3pin_pss_kb(void);

/* Write n_floats deterministic pseudo-random floats in [-1, 1) to a new file
 * created from path_template (mkstemp syntax, modified in place). 0 = ok. */
int l3pin_make_weight_file(char *path_template, size_t n_floats, unsigned seed);

typedef struct {
    int n_workers, passes, n_layers, rows, cols;
    int shared;               /* 1 = shared RO mmap, 0 = private malloc+read */
    size_t l3_bytes, reserve_bytes;
} l3pin_swarm_cfg;

typedef struct {
    long pss_kb_sum;          /* summed PSS over all workers, all alive */
    double passes_per_s;      /* aggregate token-equivalent passes/s */
    int n_hot;                /* layers pinned */
    double checksum;          /* identical across workers if ok */
    int ok;
} l3pin_swarm_result;

/* Fork cfg->n_workers single-core workers over the weight file at path
 * (n_layers * rows * cols floats, layer-major). Each runs cfg->passes passes
 * over all layers. PSS is sampled only after every worker has touched every
 * page, while all are still alive. Returns 0 on success. */
int l3pin_swarm_run(const char *path, const l3pin_swarm_cfg *cfg, l3pin_swarm_result *out);

#endif
