/* awzeal_stillness_gguf.h — minimal bounds-checked GGUF v2/v3 reader (header-only, static).
 *
 * SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
 *
 * Shared by libawzeal_stillness (sidecar loader) and the Stillness parity tests (fixture loader).
 * Reads the whole file into memory (sidecars are ~21 MB). C99 and C++ compatible.
 */
#ifndef AWZEAL_STILLNESS_GGUF_H
#define AWZEAL_STILLNESS_GGUF_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define AWZ_GGUF_UINT8 0
#define AWZ_GGUF_INT8 1
#define AWZ_GGUF_UINT16 2
#define AWZ_GGUF_INT16 3
#define AWZ_GGUF_UINT32 4
#define AWZ_GGUF_INT32 5
#define AWZ_GGUF_FLOAT32 6
#define AWZ_GGUF_BOOL 7
#define AWZ_GGUF_STRING 8
#define AWZ_GGUF_ARRAY 9
#define AWZ_GGUF_UINT64 10
#define AWZ_GGUF_INT64 11
#define AWZ_GGUF_FLOAT64 12

#define AWZ_GGML_F32 0
#define AWZ_GGML_F16 1
#define AWZ_GGML_I32 26
#define AWZ_GGML_BF16 30

typedef struct {
    const char *key;
    uint64_t key_len;
    uint32_t type;
    const uint8_t *val; /* points at the value payload (after the type tag) */
    uint32_t arr_type;
    uint64_t arr_n;
} awz_gguf_kv;

typedef struct {
    const char *name;
    uint64_t name_len;
    uint32_t n_dims;
    uint64_t ne[4];
    uint32_t type;
    uint64_t offset;
    uint64_t n_elems;
    uint64_t n_bytes;
    const uint8_t *data;
} awz_gguf_tensor;

typedef struct {
    uint8_t *buf;
    size_t size;
    uint32_t version;
    uint64_t n_kv;
    uint64_t n_tensors;
    uint64_t alignment;
    awz_gguf_kv *kv;
    awz_gguf_tensor *t;
} awz_gguf;

typedef struct {
    const uint8_t *p;
    const uint8_t *end;
    int bad;
} awz_gguf_cur;

static inline int awz_gguf_take(awz_gguf_cur *c, void *dst, size_t n) {
    if (c->bad || (size_t)(c->end - c->p) < n) {
        c->bad = 1;
        return -1;
    }
    if (dst) memcpy(dst, c->p, n);
    c->p += n;
    return 0;
}

static inline size_t awz_gguf_scalar_size(uint32_t type) {
    switch (type) {
    case AWZ_GGUF_UINT8: case AWZ_GGUF_INT8: case AWZ_GGUF_BOOL: return 1;
    case AWZ_GGUF_UINT16: case AWZ_GGUF_INT16: return 2;
    case AWZ_GGUF_UINT32: case AWZ_GGUF_INT32: case AWZ_GGUF_FLOAT32: return 4;
    case AWZ_GGUF_UINT64: case AWZ_GGUF_INT64: case AWZ_GGUF_FLOAT64: return 8;
    default: return 0;
    }
}

static inline int awz_gguf_skip_value(awz_gguf_cur *c, uint32_t type, int depth) {
    if (type == AWZ_GGUF_STRING) {
        uint64_t n = 0;
        if (awz_gguf_take(c, &n, 8)) return -1;
        return awz_gguf_take(c, NULL, (size_t)n);
    }
    if (type == AWZ_GGUF_ARRAY) {
        uint32_t et = 0;
        uint64_t n = 0, i;
        if (depth > 2 || awz_gguf_take(c, &et, 4) || awz_gguf_take(c, &n, 8)) return -1;
        if (et != AWZ_GGUF_STRING && et != AWZ_GGUF_ARRAY) {
            size_t es = awz_gguf_scalar_size(et);
            if (!es || n > (uint64_t)(c->end - c->p) / es) { c->bad = 1; return -1; }
            return awz_gguf_take(c, NULL, (size_t)(n * es));
        }
        for (i = 0; i < n; i++)
            if (awz_gguf_skip_value(c, et, depth + 1)) return -1;
        return 0;
    }
    {
        size_t s = awz_gguf_scalar_size(type);
        if (!s) { c->bad = 1; return -1; }
        return awz_gguf_take(c, NULL, s);
    }
}

static inline void awz_gguf_close(awz_gguf *g) {
    if (!g) return;
    free(g->kv);
    free(g->t);
    free(g->buf);
    memset(g, 0, sizeof(*g));
}

static inline size_t awz_gguf_type_size(uint32_t ggml_type) {
    switch (ggml_type) {
    case AWZ_GGML_F32: case AWZ_GGML_I32: return 4;
    case AWZ_GGML_F16: case AWZ_GGML_BF16: return 2;
    default: return 0;
    }
}

/* returns 0 on success; on failure fills err and returns -1 (I/O) or -2 (format) */
static inline int awz_gguf_open(const char *path, awz_gguf *g, char *err, size_t errlen) {
    FILE *f;
    long sz;
    awz_gguf_cur c;
    uint32_t magic = 0;
    uint64_t i, data_start;
    memset(g, 0, sizeof(*g));
    g->alignment = 32;
    f = fopen(path, "rb");
    if (!f) {
        if (err) snprintf(err, errlen, "cannot open %s", path);
        return -1;
    }
    if (fseek(f, 0, SEEK_END) != 0 || (sz = ftell(f)) < 24 || fseek(f, 0, SEEK_SET) != 0) {
        fclose(f);
        if (err) snprintf(err, errlen, "%s: too small / unseekable", path);
        return -1;
    }
    g->buf = (uint8_t *)malloc((size_t)sz);
    if (!g->buf || fread(g->buf, 1, (size_t)sz, f) != (size_t)sz) {
        fclose(f);
        awz_gguf_close(g);
        if (err) snprintf(err, errlen, "%s: read failed", path);
        return -1;
    }
    fclose(f);
    g->size = (size_t)sz;
    c.p = g->buf;
    c.end = g->buf + g->size;
    c.bad = 0;
    awz_gguf_take(&c, &magic, 4);
    awz_gguf_take(&c, &g->version, 4);
    awz_gguf_take(&c, &g->n_tensors, 8);
    awz_gguf_take(&c, &g->n_kv, 8);
    if (c.bad || memcmp(g->buf, "GGUF", 4) != 0 || g->version < 2 || g->version > 3 ||
        g->n_kv > 1000000 || g->n_tensors > 1000000) {
        awz_gguf_close(g);
        if (err) snprintf(err, errlen, "%s: not a GGUF v2/v3 file", path);
        return -2;
    }
    g->kv = (awz_gguf_kv *)calloc(g->n_kv ? (size_t)g->n_kv : 1, sizeof(awz_gguf_kv));
    g->t = (awz_gguf_tensor *)calloc(g->n_tensors ? (size_t)g->n_tensors : 1, sizeof(awz_gguf_tensor));
    if (!g->kv || !g->t) {
        awz_gguf_close(g);
        if (err) snprintf(err, errlen, "out of memory");
        return -1;
    }
    for (i = 0; i < g->n_kv && !c.bad; i++) {
        awz_gguf_kv *kv = &g->kv[i];
        if (awz_gguf_take(&c, &kv->key_len, 8)) break;
        kv->key = (const char *)c.p;
        if (awz_gguf_take(&c, NULL, (size_t)kv->key_len) || awz_gguf_take(&c, &kv->type, 4)) break;
        kv->val = c.p;
        if (kv->type == AWZ_GGUF_ARRAY) {
            if ((size_t)(c.end - c.p) < 12) { c.bad = 1; break; }
            memcpy(&kv->arr_type, c.p, 4);
            memcpy(&kv->arr_n, c.p + 4, 8);
        }
        awz_gguf_skip_value(&c, kv->type, 0);
        if (!c.bad && kv->key_len == 17 && memcmp(kv->key, "general.alignment", 17) == 0 &&
            kv->type == AWZ_GGUF_UINT32) {
            uint32_t a;
            memcpy(&a, kv->val, 4);
            if (a == 0 || (a & (a - 1)) != 0) c.bad = 1;
            else g->alignment = a;
        }
    }
    for (i = 0; i < g->n_tensors && !c.bad; i++) {
        awz_gguf_tensor *t = &g->t[i];
        uint32_t d;
        if (awz_gguf_take(&c, &t->name_len, 8)) break;
        t->name = (const char *)c.p;
        if (awz_gguf_take(&c, NULL, (size_t)t->name_len) || awz_gguf_take(&c, &t->n_dims, 4)) break;
        if (t->n_dims < 1 || t->n_dims > 4) { c.bad = 1; break; }
        t->n_elems = 1;
        for (d = 0; d < 4; d++) t->ne[d] = 1;
        for (d = 0; d < t->n_dims; d++) {
            if (awz_gguf_take(&c, &t->ne[d], 8)) break;
            if (t->ne[d] == 0 || t->ne[d] > (1ull << 40) / t->n_elems) { c.bad = 1; break; }
            t->n_elems *= t->ne[d];
        }
        awz_gguf_take(&c, &t->type, 4);
        awz_gguf_take(&c, &t->offset, 8);
    }
    if (c.bad) {
        awz_gguf_close(g);
        if (err) snprintf(err, errlen, "%s: truncated / malformed GGUF header", path);
        return -2;
    }
    data_start = ((uint64_t)(c.p - g->buf) + g->alignment - 1) / g->alignment * g->alignment;
    for (i = 0; i < g->n_tensors; i++) {
        awz_gguf_tensor *t = &g->t[i];
        size_t ts = awz_gguf_type_size(t->type);
        if (!ts) {
            awz_gguf_close(g);
            if (err) snprintf(err, errlen, "%s: unsupported tensor type %u", path, (unsigned)t->type);
            return -2;
        }
        t->n_bytes = t->n_elems * ts;
        if (data_start + t->offset > g->size || t->n_bytes > g->size - (data_start + t->offset)) {
            awz_gguf_close(g);
            if (err) snprintf(err, errlen, "%s: tensor data out of bounds", path);
            return -2;
        }
        t->data = g->buf + data_start + t->offset;
    }
    return 0;
}

static inline const awz_gguf_kv *awz_gguf_find_kv(const awz_gguf *g, const char *key) {
    uint64_t i, n = strlen(key);
    for (i = 0; i < g->n_kv; i++)
        if (g->kv[i].key_len == n && memcmp(g->kv[i].key, key, (size_t)n) == 0) return &g->kv[i];
    return NULL;
}

static inline int awz_gguf_get_u64(const awz_gguf *g, const char *key, uint64_t *out) {
    const awz_gguf_kv *kv = awz_gguf_find_kv(g, key);
    if (!kv) return -1;
    switch (kv->type) {
    case AWZ_GGUF_UINT8: *out = kv->val[0]; return 0;
    case AWZ_GGUF_UINT16: { uint16_t v; memcpy(&v, kv->val, 2); *out = v; return 0; }
    case AWZ_GGUF_UINT32: { uint32_t v; memcpy(&v, kv->val, 4); *out = v; return 0; }
    case AWZ_GGUF_INT32: { int32_t v; memcpy(&v, kv->val, 4); if (v < 0) return -1; *out = (uint64_t)v; return 0; }
    case AWZ_GGUF_UINT64: memcpy(out, kv->val, 8); return 0;
    case AWZ_GGUF_INT64: { int64_t v; memcpy(&v, kv->val, 8); if (v < 0) return -1; *out = (uint64_t)v; return 0; }
    default: return -1;
    }
}

static inline int awz_gguf_get_f64(const awz_gguf *g, const char *key, double *out) {
    const awz_gguf_kv *kv = awz_gguf_find_kv(g, key);
    if (!kv) return -1;
    if (kv->type == AWZ_GGUF_FLOAT64) { memcpy(out, kv->val, 8); return 0; }
    if (kv->type == AWZ_GGUF_FLOAT32) { float v; memcpy(&v, kv->val, 4); *out = v; return 0; }
    return -1;
}

static inline int awz_gguf_get_str(const awz_gguf *g, const char *key, char *dst, size_t cap) {
    const awz_gguf_kv *kv = awz_gguf_find_kv(g, key);
    uint64_t n;
    if (!kv || kv->type != AWZ_GGUF_STRING || cap == 0) return -1;
    memcpy(&n, kv->val, 8);
    if (n >= cap) n = cap - 1;
    memcpy(dst, kv->val + 8, (size_t)n);
    dst[n] = 0;
    return 0;
}

static inline const awz_gguf_tensor *awz_gguf_find_tensor(const awz_gguf *g, const char *name) {
    uint64_t i, n = strlen(name);
    for (i = 0; i < g->n_tensors; i++)
        if (g->t[i].name_len == n && memcmp(g->t[i].name, name, (size_t)n) == 0) return &g->t[i];
    return NULL;
}

static inline float awz_bf16_to_f32(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    memcpy(&f, &u, 4);
    return f;
}

static inline float awz_f16_to_f32(uint16_t h) {
    uint32_t s = (uint32_t)(h & 0x8000) << 16, e = (h >> 10) & 0x1f, m = h & 0x3ff, u;
    float f;
    if (e == 0) {
        if (m == 0) u = s;
        else {
            e = 127 - 15 + 1;
            while (!(m & 0x400)) { m <<= 1; e--; }
            u = s | (e << 23) | ((m & 0x3ff) << 13);
        }
    } else if (e == 31) u = s | 0x7f800000u | (m << 13);
    else u = s | ((e + 127 - 15) << 23) | (m << 13);
    memcpy(&f, &u, 4);
    return f;
}

/* Expand a float tensor (F32/F16/BF16) to F32; returns 0 on success. */
static inline int awz_gguf_tensor_to_f32(const awz_gguf_tensor *t, float *dst) {
    uint64_t i;
    if (t->type == AWZ_GGML_F32) { memcpy(dst, t->data, (size_t)t->n_bytes); return 0; }
    if (t->type == AWZ_GGML_BF16 || t->type == AWZ_GGML_F16) {
        for (i = 0; i < t->n_elems; i++) {
            uint16_t v;
            memcpy(&v, t->data + 2 * i, 2);
            dst[i] = t->type == AWZ_GGML_BF16 ? awz_bf16_to_f32(v) : awz_f16_to_f32(v);
        }
        return 0;
    }
    return -1;
}

#endif /* AWZEAL_STILLNESS_GGUF_H */
