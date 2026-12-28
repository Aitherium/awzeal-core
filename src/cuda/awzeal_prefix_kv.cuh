/*
 * awzeal_prefix_kv.cuh — Shared-Prefix KV Cache (block-hash radix + copy-on-write) for awzeal_qwen4_v2
 *                        (AitherZeal-35B / Qwen4-35B-A3B "qwen4exp": 30 Gated-DeltaNet + 10 QSA attention layers)
 *
 * Problem: k=4 MCTS branches / k=4 swarm agents send the SAME 1-4k-token system/repo prefix. Without sharing,
 *          every slot re-prefills it (k x GPU time) and stores k identical copies of the QSA KV pages.
 *
 * Hybrid-state design (both halves of the hybrid model are handled):
 *   1. Full-attention QSA layers (KV cache): the engine already addresses KV through a per-slot page table
 *      (64 tok/page, all 10 QSA layers + pooled indexer keys live in one physical page). Sharing therefore
 *      needs ZERO kernel changes: a forked slot's page-table row points at the donor's physical pages for
 *      logical pages [0, P/64) (read-only, refcounted), and every kernel reads [shared prefix | private tail]
 *      transparently via d_page_table. If P is not page-aligned, the boundary page is copied (copy-on-write)
 *      because the fork will write positions >= P into it.
 *        Invariant: a slot only ever writes position `pos` (its decode/prefill cursor) and never rewinds,
 *        so pages strictly below the cursor are immutable -> safe to share.
 *   2. Gated-DeltaNet recurrent layers (+ conv1d tails, PLE dilated-conv history, QSA indexer raw-key pool
 *      accumulator): this state is O(1) in sequence length (66.2 MB/slot) and is the exact summary of
 *      tokens [0, P). It is snapshot-cloned device-to-device at the boundary P (4 cudaMemcpyAsync D2D on the
 *      engine stream, ~0.1 ms), so the fork continues from the bit-identical recurrent state.
 *
 * Prefix cache ("block-hash radix" + decode-time anchor snapshots): detached snapshot entries keyed by
 *   the chained 64-bit hash of the 64-token blocks of the prefix (h_i = mix(h_{i-1}, block_i)), plus an
 *   optional domain-separated tail hash when a decode-time anchor fires mid-block (P % 64 != 0, e.g.
 *   `<tool_call>`, `</tool_call>`, `</think>`, `<|im_end|>`). Lookup walks the query's block chain and
 *   returns the DEEPEST entry (boundary OR anchor) whose hash AND tokens match (full token compare ->
 *   collision-proof). Full prefix pages [0, P/64) are shared via refcount; for mid-block decode anchors
 *   (P % 64 != 0), the single partial tail page is snapshotted async D2D into a private page owned by
 *   the anchor entry so the decoding slot can keep writing positions >= P without stalling or mutating
 *   the frozen anchor. Entries are fully detached from slots: evicting an entry or resetting a slot can
 *   never corrupt the other, and anchor eviction preserves 64-token prefill boundary snapshots.
 *
 * Page refcounting: pages have an implicit first holder; `extra_ref[p]` counts additional holders
 *   (forked slots / cache entries). When the physical KV page pool is exhausted, `ensure_slot_pages()`,
 *   `pkv_cow_range()`, and `pkv_map_prefix()` evict the oldest (LRU) saved prefix entries via
 *   `pkv_evict_oldest()` / `pkv_reclaim_free_pages()` and retry allocation before failing with `-3` (`rc=-103`).
 *   `q4_slot_reset()` returns pages through `pkv_release_page()`, which only frees a page when its last holder
 *   drops it. Every KV writer (prefill chunk, B-row decode, spec-verify rows) additionally calls `pkv_cow_range()`
 *   on its write range, so a page with another holder is copied before it can be written (defence in depth for
 *   speculative rollback / any rewind below the fork boundary; counter: q4_pkv_cow_write_pages()).
 *
 * Kill switch: AWZEAL_PREFIX_KV=0 -> e->pkv stays NULL, every q4_pkv_* entry point returns -1 and
 *   pkv_release_page() is byte-for-byte the legacy free-stack push.
 * Env: AWZEAL_PKV_MAX_ENTRIES (default 4; each entry = 66.2 MB VRAM recurrent-state snapshot, allocated ONCE at
 *      engine creation so the footprint is fixed and accounted for up front — no lazy cudaMalloc that could
 *      silently spill into WDDM shared memory on WSL2 under VRAM pressure).
 *
 * Include point: inside awzeal_qwen4_v2.cu AFTER struct Q4Engine / ensure_slot_pages / run_forward_b and
 * BEFORE the extern "C" API block (Q4Engine must carry a trailing `void *pkv;` field).
 */
#pragma once

#define PKV_BLOCK          Q4_PAGE_SIZE   /* 64-token hash blocks == KV pages */
extern "C" void q4_slot_reset(void *handle, int slot);   /* defined in the extern "C" block of awzeal_qwen4_v2.cu */
#define PKV_MAX_ENTRIES_HARD 64

struct PKVEntry {
    int       used;
    int       P;            /* prefix length in tokens (64-aligned for prefill boundaries, arbitrary >0 for decode anchors) */
    int       n_pages;      /* (P + 63) / 64 physical pages held by this entry */
    int       is_anchor;    /* 0 = 64-tok prefill boundary snapshot, 1 = decode-time anchor snapshot */
    int32_t   anchor_tok;   /* anchor token ID that triggered this snapshot (-1 for boundary snapshots) */
    uint64_t  hash;         /* chained block hash (+ tail hash when P % 64 != 0) of (lora_key, tokens[0..P)) */
    uint64_t  lora_key;     /* 0 = base model; non-zero = canonical active-LoRA/MoE fingerprint */
    uint64_t  lru;
    int32_t  *toks;         /* host copy [P] for collision-proof verification */
    int32_t  *pages;        /* host [n_pages] physical page ids (full pages shared via refcount; partial tail page private CoW) */
    uint8_t  *d_state;      /* device snapshot: conv | ssm | ple | qsa_acc (pkv_state_bytes) */
};

struct PKVState {
    int       max_entries;
    int       max_pages;
    int32_t  *extra_ref;    /* host [max_pages + 1] additional holders per physical page */
    PKVEntry *ent;
    uint64_t  tick;
    /* stats */
    long long n_forks, n_inserts, n_hits, n_misses, n_evicts, n_cow_pages, saved_tokens, shared_page_links;
    long long n_cow_write_pages;   /* write-path CoW guard hits (pkv_cow_range); 0 under the never-rewind invariant */
    long long n_anchor_inserts;    /* decode-time anchor snapshots captured (including off-boundary positions) */
    long long n_anchor_hits;       /* lookup hits landing on a decode-time anchor entry */
    long long n_anchor_cow_pages;  /* partial tail pages CoW-snapshotted at mid-block anchor positions */
};

/* ---- per-slot recurrent-state geometry (must mirror q4_create_v2 / q4_slot_reset) ---- */
static const size_t PKV_CONV_F = (size_t)Q4_N_RECR * 3 * Q4_GDN_CH;
static const size_t PKV_SSM_F  = (size_t)Q4_N_RECR * Q4_GDN_HV * Q4_GDN_S * Q4_GDN_S;
static const size_t PKV_PLE_F  = (size_t)Q4_PLE_HIST * Q4_HC_DIM;
static const size_t PKV_ACC_F  = (size_t)Q4_N_QSA * 4 * Q4_QSA_IDX_D;
static inline size_t pkv_state_bytes(void) { return (PKV_CONV_F + PKV_SSM_F + PKV_PLE_F + PKV_ACC_F) * sizeof(float); }

/* ---- per-physical-page KV geometry (all 10 QSA layers + pooled indexer keys) ---- */
static inline size_t pkv_page_heads(void) { return (size_t)Q4_N_QSA * Q4_PAGE_SIZE * Q4_QSA_HKV; }
static inline size_t pkv_page_bytes(const Q4Engine *e) {
    return q4_kv_page_bytes_impl(e);   /* fp16 / tq2 / tq3 / k16v3 (single source of truth in awzeal_qwen4_v2.cu) */
}

static inline PKVState *pkv_of(const Q4Engine *e) { return (PKVState *)e->pkv; }

static void pkv_init(Q4Engine *e) {
    e->pkv = NULL;
    const char *ev = getenv("AWZEAL_PREFIX_KV");
    if (ev && ev[0] == '0') {
        fprintf(stderr, "[awzeal-qwen4-v2] prefix-KV: disabled (AWZEAL_PREFIX_KV=0)\n");
        return;
    }
    PKVState *s = (PKVState *)calloc(1, sizeof(PKVState));
    if (!s) return;
    int me = 4;
    const char *mv = getenv("AWZEAL_PKV_MAX_ENTRIES");
    if (mv && *mv) me = atoi(mv);
    if (me < 0) me = 0;
    if (me > PKV_MAX_ENTRIES_HARD) me = PKV_MAX_ENTRIES_HARD;
    s->max_entries = me;
    s->max_pages   = e->max_pages;
    s->extra_ref   = (int32_t *)calloc((size_t)e->max_pages + 1, sizeof(int32_t));
    s->ent         = (PKVEntry *)calloc((size_t)(me > 0 ? me : 1), sizeof(PKVEntry));
    if (!s->extra_ref || !s->ent) { free(s->extra_ref); free(s->ent); free(s); return; }
    for (int i = 0; i < me; i++) {   /* fixed snapshot arena */
        if (cudaMalloc(&s->ent[i].d_state, pkv_state_bytes()) != cudaSuccess) {
            cudaGetLastError();
            s->ent[i].d_state = NULL;
            fprintf(stderr, "[awzeal-qwen4-v2] prefix-KV: snapshot arena alloc stopped at %d/%d entries\n", i, me);
            s->max_entries = me = i;
            break;
        }
    }
    e->pkv = s;
    fprintf(stderr, "[awzeal-qwen4-v2] prefix-KV: enabled (CoW shared pages + DeltaNet snapshot clone, max_entries=%d, %.1f MB/entry)\n",
            me, pkv_state_bytes() / 1048576.0);
}

static void pkv_destroy(Q4Engine *e) {
    PKVState *s = pkv_of(e);
    if (!s) return;
    if (s->ent) {
        for (int i = 0; i < s->max_entries; i++) {
            free(s->ent[i].toks);
            free(s->ent[i].pages);
            if (s->ent[i].d_state) cudaFree(s->ent[i].d_state);
        }
        free(s->ent);
    }
    free(s->extra_ref);
    free(s);
    e->pkv = NULL;
}

/* Refcount-aware page return (used by q4_slot_reset). Legacy behaviour when prefix-KV is off. */
static inline void pkv_release_page(Q4Engine *e, int32_t phys) {
    PKVState *s = pkv_of(e);
    if (s && phys >= 0 && phys < e->max_pages && s->extra_ref[phys] > 0) {
        s->extra_ref[phys]--;   /* another holder (fork / cache entry) keeps it alive */
        return;
    }
    e->free_pages[e->free_top++] = phys;
}

static inline void pkv_addref(Q4Engine *e, int32_t phys) {
    PKVState *s = pkv_of(e);
    if (phys >= 0 && phys < e->max_pages) s->extra_ref[phys]++;
}

static void pkv_entry_free(Q4Engine *e, PKVEntry *en) {
    if (!en->used) return;
    for (int i = 0; i < en->n_pages; i++) pkv_release_page(e, en->pages[i]);
    free(en->toks); free(en->pages);
    uint8_t *keep = en->d_state;      /* arena buffer stays allocated for reuse (stream-ordered reuse is safe) */
    memset(en, 0, sizeof(*en));
    en->d_state = keep;
}

/* Evict the single oldest (lowest LRU) saved prefix entry, optionally skipping `skip_entry`.
 * Returns 1 if an entry was evicted, 0 if no evictable entry exists. */
static int pkv_evict_oldest(Q4Engine *e, int skip_entry) {
    PKVState *s = pkv_of(e);
    if (!s || !s->ent) return 0;
    int victim = -1;
    uint64_t best_lru = ~0ull;
    for (int i = 0; i < s->max_entries; i++) {
        if (i == skip_entry || !s->ent[i].used) continue;
        if (s->ent[i].lru < best_lru) {
            best_lru = s->ent[i].lru;
            victim = i;
        }
    }
    if (victim < 0) return 0;
    pkv_entry_free(e, &s->ent[victim]);
    s->n_evicts++;
    return 1;
}

/* Reclaim physical KV pages by evicting oldest saved prefixes until e->free_top >= need_free
 * or no saved prefix entries remain. Returns 1 if e->free_top >= need_free, 0 otherwise. */
static int pkv_reclaim_free_pages(Q4Engine *e, int need_free, int skip_entry) {
    if (!e || need_free <= 0) return 1;
    if (e->free_top >= need_free) return 1;
    if (!pkv_of(e)) return 0;
    while (e->free_top < need_free) {
        if (!pkv_evict_oldest(e, skip_entry)) break;
    }
    return (e->free_top >= need_free) ? 1 : 0;
}

/* Device-to-device copy of ONE physical KV page (all QSA layers, K+V(+scales), pooled indexer keys). */
static void pkv_copy_page(Q4Engine *e, int32_t dst, int32_t src) {
    cudaStream_t st = e->stream;
    const size_t h = pkv_page_heads();
    if (e->kv_quant == Q4_KV_FMT_K16V3) {   /* exact FP16 K + tq3 V (96 B codes + 8 group scales / head) */
        const size_t vb = h * Q4_QSA_HD3B, vn = h * Q4_QSA_TQ3_G;
        cudaMemcpyAsync(e->d_kv_k16 + (size_t)dst * h * Q4_QSA_HD, e->d_kv_k16 + (size_t)src * h * Q4_QSA_HD, h * Q4_QSA_HD * sizeof(__half), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(e->d_kv_vq + (size_t)dst * vb, e->d_kv_vq + (size_t)src * vb, vb, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(e->d_kv_vs + (size_t)dst * vn, e->d_kv_vs + (size_t)src * vn, vn * sizeof(__half), cudaMemcpyDeviceToDevice, st);
    } else if (e->kv_quant >= 1) {   /* tq2 (64 B + 1 scale / head) or tq3 (96 B + 8 group scales / head) */
        const size_t qb = h * q4_kvq_head_bytes(e), sn = h * q4_kvs_head_count(e);
        cudaMemcpyAsync(e->d_kv_kq + (size_t)dst * qb, e->d_kv_kq + (size_t)src * qb, qb, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(e->d_kv_vq + (size_t)dst * qb, e->d_kv_vq + (size_t)src * qb, qb, cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(e->d_kv_ks + (size_t)dst * sn, e->d_kv_ks + (size_t)src * sn, sn * sizeof(__half), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(e->d_kv_vs + (size_t)dst * sn, e->d_kv_vs + (size_t)src * sn, sn * sizeof(__half), cudaMemcpyDeviceToDevice, st);
    } else {
        cudaMemcpyAsync(e->d_kv_k16 + (size_t)dst * h * Q4_QSA_HD, e->d_kv_k16 + (size_t)src * h * Q4_QSA_HD, h * Q4_QSA_HD * sizeof(__half), cudaMemcpyDeviceToDevice, st);
        cudaMemcpyAsync(e->d_kv_v16 + (size_t)dst * h * Q4_QSA_HD, e->d_kv_v16 + (size_t)src * h * Q4_QSA_HD, h * Q4_QSA_HD * sizeof(__half), cudaMemcpyDeviceToDevice, st);
    }
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;
    cudaMemcpyAsync(e->d_pool_k + (size_t)dst * pk, e->d_pool_k + (size_t)src * pk, pk * sizeof(__half), cudaMemcpyDeviceToDevice, st);
}

/* Recurrent-state transfer. dir: 0 = slot->slot, 1 = slot->buffer, 2 = buffer->slot */
static void pkv_state_xfer(Q4Engine *e, int dir, int src_slot, int dst_slot, uint8_t *buf) {
    cudaStream_t st = e->stream;
    float *arr[4] = { e->d_gdn_conv, e->d_gdn_ssm, e->d_ple_hist, e->d_qsa_k_raw_acc };
    const size_t n[4] = { PKV_CONV_F, PKV_SSM_F, PKV_PLE_F, PKV_ACC_F };
    size_t off = 0;
    for (int i = 0; i < 4; i++) {
        size_t nb = n[i] * sizeof(float);
        if (dir == 0)      cudaMemcpyAsync(arr[i] + (size_t)dst_slot * n[i], arr[i] + (size_t)src_slot * n[i], nb, cudaMemcpyDeviceToDevice, st);
        else if (dir == 1) cudaMemcpyAsync(buf + off, arr[i] + (size_t)src_slot * n[i], nb, cudaMemcpyDeviceToDevice, st);
        else               cudaMemcpyAsync(arr[i] + (size_t)dst_slot * n[i], buf + off, nb, cudaMemcpyDeviceToDevice, st);
        off += nb;
    }
}

/* Map shared prefix pages into dst slot's page table. dst must be empty (reset).
 * Full pages [0, P/64) are shared (refcount++); a partial boundary page (P % 64) is copied-on-write.
 * When no free page is available for the partial page, evicts oldest other saved prefixes before failing.
 * Returns number of shared pages, or <0 on error. */
static int pkv_map_prefix(Q4Engine *e, const int32_t *src_pages, int P, int dst_slot, int skip_entry = -1) {
    PKVState *s = pkv_of(e);
    int n_full = P / Q4_PAGE_SIZE;
    int partial = (P % Q4_PAGE_SIZE) ? 1 : 0;
    int need = n_full + partial;
    if (need > e->max_lpages) return -2;
    if (partial && e->free_top < 1) {
        pkv_reclaim_free_pages(e, 1, skip_entry);
        if (e->free_top < 1) return -3;
    }
    int32_t *hrow = e->h_page_table + (size_t)dst_slot * e->max_lpages;
    for (int lp = 0; lp < n_full; lp++) {
        hrow[lp] = src_pages[lp];
        pkv_addref(e, src_pages[lp]);
    }
    s->shared_page_links += n_full;
    if (partial) {
        int32_t np = e->free_pages[--e->free_top];
        pkv_copy_page(e, np, src_pages[n_full]);
        hrow[n_full] = np;
        s->n_cow_pages++;
    }
    e->slot_pages[dst_slot] = need;
    if (need > 0) {
        cudaMemcpyAsync(e->d_page_table + (size_t)dst_slot * e->max_lpages, hrow,
                        (size_t)need * sizeof(int32_t), cudaMemcpyHostToDevice, e->stream);
    }
    return n_full;
}

/* Write-path copy-on-write guard (unified build: prefix-KV + speculative decoding).
 * Called right after ensure_slot_pages() by EVERY KV writer (q4_prefill_chunk, q4_batch_decode[_sampled],
 * spec verify rows) for the logical write range [lo_pos, hi_pos] of `slot`. Any physical page in that range that
 * still has another holder (extra_ref > 0: a forked sibling, the donor, or a radix cache entry) is copied to a
 * fresh private page first and the slot's page-table entry is repointed, so a writer can NEVER mutate a shared
 * read-only prefix page, even if a caller rewinds below the fork boundary (spec rollback past P, a stale
 * start_pos, a multi-turn rewind). Under the normal invariant (writes only at positions >= P, boundary page
 * already CoW'd at fork) the loop finds nothing to do: cost = (hi-lo)/64+1 host int loads, zero GPU work.
 * Returns pages copied (>= 0) or -3 when the free stack is empty. No-op when prefix-KV is disabled. */
static int pkv_cow_range(Q4Engine *e, int slot, int lo_pos, int hi_pos) {
#ifdef PKV_NO_COW_GUARD
    (void)e; (void)slot; (void)lo_pos; (void)hi_pos;   /* counterfactual test build only */
    return 0;
#else
    PKVState *s = pkv_of(e);
    if (!s || slot < 0 || slot >= e->n_slots) return 0;
    if (lo_pos < 0) lo_pos = 0;
    int lp0 = lo_pos / Q4_PAGE_SIZE, lp1 = hi_pos / Q4_PAGE_SIZE;
    if (lp1 >= e->slot_pages[slot]) lp1 = e->slot_pages[slot] - 1;
    int32_t *hrow = e->h_page_table + (size_t)slot * e->max_lpages;
    int n = 0;
    for (int lp = lp0; lp <= lp1; lp++) {
        const int32_t ph = hrow[lp];
        if (ph < 0 || ph >= e->max_pages || s->extra_ref[ph] <= 0) continue;   /* private page: write in place */
        while (e->free_top < 1 && s->extra_ref[ph] > 0) {
            if (!pkv_evict_oldest(e, -1)) break;
        }
        if (s->extra_ref[ph] <= 0) continue;   /* evicting oldest saved prefix(es) made ph private */
        if (e->free_top < 1) return -3;
        if (n == 0) cudaStreamSynchronize(e->stream);   /* rare path: drain queued page-table H2D before editing */
        const int32_t np = e->free_pages[--e->free_top];
        pkv_copy_page(e, np, ph);                        /* stream-ordered: copy lands before the write kernels */
        s->extra_ref[ph]--;                              /* this slot drops its hold; the other holders keep ph */
        hrow[lp] = np;
        cudaMemcpyAsync(e->d_page_table + (size_t)slot * e->max_lpages + lp, hrow + lp, sizeof(int32_t),
                        cudaMemcpyHostToDevice, e->stream);
        s->n_cow_write_pages++;
        n++;
    }
    return n;
#endif
}

/* Chained 64-bit hash over 64-token blocks (splitmix64-style mixing). */
static inline uint64_t pkv_mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    h ^= h >> 31; h *= 0xBF58476D1CE4E5B9ull; h ^= h >> 27; h *= 0x94D049BB133111EBull; h ^= h >> 33;
    return h;
}
static inline uint64_t pkv_hash_block(uint64_t prev, const int32_t *t) {
    uint64_t h = pkv_mix(prev, 0xA17E5EEDull);
    for (int i = 0; i < PKV_BLOCK; i++) h = pkv_mix(h, (uint64_t)(uint32_t)t[i]);
    return h;
}
/* Domain-separated tail hash for mid-block decode anchors (1 <= rem < PKV_BLOCK). */
static inline uint64_t pkv_hash_tail(uint64_t prev, const int32_t *t, int rem) {
    uint64_t h = pkv_mix(prev, 0xA17EA4C0ull ^ (uint64_t)(uint32_t)rem);
    for (int i = 0; i < rem; i++) h = pkv_mix(h, (uint64_t)(uint32_t)t[i]);
    return h;
}

/* Canonical 64-bit key for a slot's active LoRA adapter scales (0 = base / no active LoRA).
 * Matches Rust `compute_lora_key` in zeal-server/src/prefix_kv.rs. */
static inline uint64_t pkv_compute_slot_lora_key(const Q4Engine *e, int slot) {
    const Q4LoraState *ls = e ? q4_lora_of(e) : NULL;
    if (!ls || slot < 0 || slot >= Q4_LORA_MAX_SLOTS) return 0ull;
    uint64_t h = 0xcbf29ce484222325ull;
    int any = 0;
    for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) {
        float s = ls->h_slot_scales[slot][a];
        if (fabsf(s) <= 1e-8f) continue;
        int64_t q = (int64_t)llround((double)s * 10000.0);
        if (q == 0) continue;
        any = 1;
        h = pkv_mix(h, ((uint64_t)(uint32_t)a << 32) | (uint64_t)(uint32_t)(int32_t)q);
    }
    if (!any) return 0ull;
    return (h == 0ull) ? 1ull : h;
}

static inline uint64_t pkv_seed_hash(uint64_t lora_key) {
    return (lora_key == 0ull) ? 0ull : pkv_mix(0x4C6F5241504B5601ull, lora_key);
}

static inline uint64_t pkv_hash_tokens(uint64_t lora_key, const int32_t *toks, int P) {
    uint64_t h = pkv_seed_hash(lora_key);
    const int n_full = P / PKV_BLOCK;
    for (int b = 0; b < n_full; b++) h = pkv_hash_block(h, toks + (size_t)b * PKV_BLOCK);
    const int rem = P % PKV_BLOCK;
    if (rem > 0) h = pkv_hash_tail(h, toks + (size_t)n_full * PKV_BLOCK, rem);
    return h;
}

/* Pick free or LRU victim entry. When inserting a decode-time anchor (is_anchor != 0),
 * preserve up to max_entries/2 existing 64-token prefill boundary snapshots by preferring
 * to recycle older anchor entries first so rapid tool/think anchors never evict shared
 * system-prompt boundary caches. */
static int pkv_pick_victim(const PKVState *s, int is_anchor) {
    for (int i = 0; i < s->max_entries; i++) {
        if (!s->ent[i].used) return i;
    }
    int prefer_anchor_victim = 0;
    if (is_anchor && s->max_entries >= 2) {
        int n_boundary = 0, n_anchor = 0;
        for (int i = 0; i < s->max_entries; i++) {
            if (s->ent[i].is_anchor) n_anchor++; else n_boundary++;
        }
        const int keep_boundary = s->max_entries / 2;
        if (n_boundary <= keep_boundary && n_anchor > 0) prefer_anchor_victim = 1;
    }
    int victim = -1;
    uint64_t best = ~0ull;
    for (int i = 0; i < s->max_entries; i++) {
        if (prefer_anchor_victim && !s->ent[i].is_anchor) continue;
        if (s->ent[i].lru < best) { best = s->ent[i].lru; victim = i; }
    }
    if (victim < 0) {
        for (int i = 0; i < s->max_entries; i++) {
            if (s->ent[i].lru < best) { best = s->ent[i].lru; victim = i; }
        }
    }
    return victim;
}

/* Shared internal snapshot routine for both 64-token prefill boundaries (is_anchor=0) and
 * arbitrary-position decode-time anchors (is_anchor=1, P > 0 need not be a multiple of 64).
 * Full pages [0, P/64) are shared zero-copy via refcount; any partial tail page (P % 64 != 0)
 * is snapshotted stream-ordered async D2D into a private page owned solely by the entry so
 * `slot` can continue decoding into positions >= P with zero synchronization or CoW stall. */
static int pkv_insert_internal(Q4Engine *e, int slot, const int32_t *toks, int P,
                               uint64_t lora_key, int is_anchor, int32_t anchor_tok) {
    PKVState *s = pkv_of(e);
    if (!s) return -1;
    if (s->max_entries <= 0) return -6;
    if (slot < 0 || slot >= e->n_slots) return -4;
    if (!toks || P <= 0) return -5;
    const int n_full = P / Q4_PAGE_SIZE;
    const int partial = (P % Q4_PAGE_SIZE) ? 1 : 0;
    const int need = n_full + partial;
    if (need > e->slot_pages[slot]) return -5;
    const uint64_t h = pkv_hash_tokens(lora_key, toks, P);
    for (int i = 0; i < s->max_entries; i++) {
        PKVEntry *en = &s->ent[i];
        if (en->used && en->P == P && en->lora_key == lora_key && en->hash == h &&
            !memcmp(en->toks, toks, (size_t)P * sizeof(int32_t))) {
            en->lru = ++s->tick;
            return i;
        }
    }
    const int victim = pkv_pick_victim(s, is_anchor);
    if (victim < 0) return -6;
    /* Fail closed before evicting a live entry if we need a private partial tail page and neither
     * the free stack nor the victim owns an unshared page to supply it. */
    if (partial && e->free_top < 1) {
        int will_free = 0;
        if (s->ent[victim].used) {
            for (int i = 0; i < s->ent[victim].n_pages; i++) {
                const int32_t ph = s->ent[victim].pages[i];
                if (ph >= 0 && ph < e->max_pages && s->extra_ref[ph] <= 0) { will_free = 1; break; }
            }
        }
        if (!will_free) return -3;
    }
    if (s->ent[victim].used) {
        pkv_entry_free(e, &s->ent[victim]);
        s->n_evicts++;
    }
    if (partial && e->free_top < 1) return -3;
    PKVEntry *en = &s->ent[victim];
    uint8_t *d = en->d_state;
    if (!d) return -7;
    en->toks  = (int32_t *)malloc((size_t)P * sizeof(int32_t));
    en->pages = (int32_t *)malloc((size_t)need * sizeof(int32_t));
    if (!en->toks || !en->pages) { free(en->toks); free(en->pages); en->toks = NULL; en->pages = NULL; return -8; }
    memcpy(en->toks, toks, (size_t)P * sizeof(int32_t));
    en->n_pages = need;
    const int32_t *srow = e->h_page_table + (size_t)slot * e->max_lpages;
    for (int i = 0; i < n_full; i++) {
        en->pages[i] = srow[i];
        pkv_addref(e, srow[i]);
    }
    if (partial) {
        const int32_t snap_tail = e->free_pages[--e->free_top];
        pkv_copy_page(e, snap_tail, srow[n_full]);   /* stream-ordered async D2D copy of partial tail page */
        en->pages[n_full] = snap_tail;               /* owned exclusively by this anchor entry (extra_ref == 0) */
        s->n_cow_pages++;
        if (is_anchor) s->n_anchor_cow_pages++;
    }
    en->d_state = d;
    pkv_state_xfer(e, 1, slot, -1, d);
    q4_df2_pkv_save_hook(e, victim, slot);
    en->P = P;
    en->is_anchor = is_anchor ? 1 : 0;
    en->anchor_tok = is_anchor ? anchor_tok : -1;
    en->hash = h;
    en->lora_key = lora_key;
    en->used = 1;
    en->lru = ++s->tick;
    s->n_inserts++;
    if (is_anchor) s->n_anchor_inserts++;
    return victim;
}

extern "C" {

int q4_pkv_enabled(void *handle) { return pkv_of((Q4Engine *)handle) ? 1 : 0; }

/* Fork: dst slot continues from src slot's state at boundary P (src must have processed exactly P tokens,
 * i.e. its cursor is at P, and must not have been reset). src keeps running; both share pages [0, P/64). */
int q4_pkv_fork(void *handle, int src_slot, int dst_slot, int P) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = pkv_of(e);
    if (!s) return -1;
    if (src_slot < 0 || src_slot >= e->n_slots || dst_slot < 0 || dst_slot >= e->n_slots || src_slot == dst_slot) return -4;
    if (P <= 0 || ((P + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE) > e->slot_pages[src_slot]) return -5;
    q4_slot_reset(handle, dst_slot);   /* refcount-aware; zeroes dst state */
    if (const Q4LoraState *ls = q4_lora_of(e)) {
        for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) {
            float sc = ls->h_slot_scales[src_slot][a];
            if (sc != 0.0f) q4_lora_set_slot_scale_internal(e, dst_slot, a, sc);
        }
    }
    const int32_t *srow = e->h_page_table + (size_t)src_slot * e->max_lpages;
    int rc = pkv_map_prefix(e, srow, P, dst_slot);
    if (rc < 0) return rc;
    pkv_state_xfer(e, 0, src_slot, dst_slot, NULL);
    q4_df2_pkv_fork_hook(e, src_slot, dst_slot);
    s->n_forks++;
    s->saved_tokens += P;
    return rc;
}

/* Lightweight decode-time anchor check: returns 1 if `token_id` matches any configured
 * anchor token ID (e.g. <tool_call>, </tool_call>, </think>, <|im_end|>), 0 otherwise. */
int awzeal_prefix_kv_should_anchor(int32_t token_id, const int32_t *anchor_ids, int n_anchors) {
    if (token_id < 0 || !anchor_ids || n_anchors <= 0) return 0;
    for (int i = 0; i < n_anchors; i++) {
        if (anchor_ids[i] == token_id) return 1;
    }
    return 0;
}

/* Capture a decode-time PrefixKV anchor snapshot for `slot` at arbitrary token position `P > 0`
 * (off the 64-token prefill boundary!) tagged with `lora_key` and triggering `anchor_tok`.
 * Preserves existing 64-token prefill boundary snapshots while freezing exact GDN/conv/PLE/QSA
 * recurrent state + CoW partial tail page. Returns entry id (>=0) or <0 on error. */
int awzeal_prefix_kv_snapshot_anchor_keyed(void *handle, int slot, const int32_t *toks, int P,
                                           int32_t anchor_tok, uint64_t lora_key) {
    return pkv_insert_internal((Q4Engine *)handle, slot, toks, P, lora_key, 1, anchor_tok);
}

/* Decode-time anchor snapshot deriving `lora_key` from the slot's active LoRA scales. */
int awzeal_prefix_kv_snapshot_anchor(void *handle, int slot, const int32_t *toks, int P,
                                     int32_t anchor_tok) {
    Q4Engine *e = (Q4Engine *)handle;
    return pkv_insert_internal(e, slot, toks, P, pkv_compute_slot_lora_key(e, slot), 1, anchor_tok);
}

/* Insert a detached prefix entry from `slot` tagged with `lora_key` (0 = base, non-zero = LoRA/MoE fingerprint).
 * 64-token aligned positions (P % 64 == 0) are stored as prefill boundary snapshots (is_anchor=0);
 * arbitrary mid-block positions (P % 64 != 0) are stored as decode-time anchor snapshots (is_anchor=1,
 * anchor_tok = toks[P - 1]) so existing FFI callers (`q4_pkv_insert_keyed`) support mid-decode anchors
 * without breaking ABI. Returns entry id (>=0) or <0. */
int q4_pkv_insert_keyed(void *handle, int slot, const int32_t *toks, int P, uint64_t lora_key) {
    if (!handle || !toks || P <= 0) return -5;
    const int is_anchor = ((P % Q4_PAGE_SIZE) != 0) ? 1 : 0;
    const int32_t anchor_tok = is_anchor ? toks[P - 1] : -1;
    return pkv_insert_internal((Q4Engine *)handle, slot, toks, P, lora_key, is_anchor, anchor_tok);
}

/* Legacy ABI wrapper: derives lora_key from the slot's active LoRA scales (0 when no LoRA active). */
int q4_pkv_insert(void *handle, int slot, const int32_t *toks, int P) {
    return q4_pkv_insert_keyed(handle, slot, toks, P, pkv_compute_slot_lora_key((const Q4Engine *)handle, slot));
}

/* Longest cached prefix (64-token boundary OR mid-block decode anchor) of toks[0..n) matching
 * `lora_key` with P <= max_P. Returns P (0 = miss, <0 on disabled/error). */
int q4_pkv_lookup_keyed(void *handle, const int32_t *toks, int n, int max_P, uint64_t lora_key, int *out_entry) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = pkv_of(e);
    if (out_entry) *out_entry = -1;
    if (!s) return -1;
    if (!toks || n <= 0 || max_P <= 0) { s->n_misses++; return 0; }
    if (max_P > n) max_P = n;
    int best_P = 0, best_i = -1;
    uint64_t h = pkv_seed_hash(lora_key);
    for (int b = 0; b * PKV_BLOCK < max_P; b++) {
        /* 1. Check mid-block decode anchor entries whose P falls inside block b: (b*64, min((b+1)*64-1, max_P)]. */
        const int lo_P = b * PKV_BLOCK;
        const int hi_P = ((b + 1) * PKV_BLOCK <= max_P) ? ((b + 1) * PKV_BLOCK - 1) : max_P;
        for (int i = 0; i < s->max_entries; i++) {
            PKVEntry *en = &s->ent[i];
            if (!en->used || en->lora_key != lora_key) continue;
            if (en->P <= best_P || en->P <= lo_P || en->P > hi_P) continue;
            const int rem = en->P - lo_P;
            const uint64_t ah = pkv_hash_tail(h, toks + (size_t)lo_P, rem);
            if (en->hash == ah && !memcmp(en->toks, toks, (size_t)en->P * sizeof(int32_t))) {
                best_P = en->P;
                best_i = i;
            }
        }
        /* 2. Advance chained full-block hash and check 64-token aligned entries (boundary + aligned anchors). */
        if ((b + 1) * PKV_BLOCK <= max_P) {
            h = pkv_hash_block(h, toks + (size_t)b * PKV_BLOCK);
            const int P = (b + 1) * PKV_BLOCK;
            for (int i = 0; i < s->max_entries; i++) {
                PKVEntry *en = &s->ent[i];
                if (en->used && en->P == P && en->lora_key == lora_key && en->hash == h &&
                    !memcmp(en->toks, toks, (size_t)P * sizeof(int32_t))) {
                    best_P = P;
                    best_i = i;
                }
            }
        }
    }
    if (best_i >= 0) {
        s->n_hits++;
        if (s->ent[best_i].is_anchor) s->n_anchor_hits++;
    } else {
        s->n_misses++;
    }
    if (out_entry) *out_entry = best_i;
    return best_P;
}

/* Legacy ABI wrapper: looks up base-model (lora_key == 0) prefix entries. */
int q4_pkv_lookup(void *handle, const int32_t *toks, int n, int max_P, int *out_entry) {
    return q4_pkv_lookup_keyed(handle, toks, n, max_P, 0ull, out_entry);
}

/* Restore entry into dst slot (reset first): shared prefix pages + recurrent snapshot. Returns P or <0.
 * If dst_slot already has active LoRA scales matching en->lora_key (non-zero), preserve them across reset. */
int q4_pkv_restore(void *handle, int entry, int dst_slot) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = pkv_of(e);
    if (!s) return -1;
    if (entry < 0 || entry >= s->max_entries || !s->ent[entry].used) return -9;
    if (dst_slot < 0 || dst_slot >= e->n_slots) return -4;
    PKVEntry *en = &s->ent[entry];
    int preserve_lora = 0;
    float saved_scales[Q4_LORA_MAX_ADAPTERS];
    if (en->lora_key != 0ull && pkv_compute_slot_lora_key(e, dst_slot) == en->lora_key) {
        if (const Q4LoraState *ls = q4_lora_of(e)) {
            memcpy(saved_scales, ls->h_slot_scales[dst_slot], sizeof(saved_scales));
            preserve_lora = 1;
        }
    }
    q4_slot_reset(handle, dst_slot);
    if (preserve_lora) {
        for (int a = 0; a < Q4_LORA_MAX_ADAPTERS; a++) {
            if (saved_scales[a] != 0.0f) {
                q4_lora_set_slot_scale_internal(e, dst_slot, a, saved_scales[a]);
            }
        }
    }
    int rc = pkv_map_prefix(e, en->pages, en->P, dst_slot, entry);
    if (rc < 0) return rc;
    pkv_state_xfer(e, 2, -1, dst_slot, en->d_state);
    q4_df2_pkv_restore_hook(e, entry, dst_slot);
    en->lru = ++s->tick;
    s->saved_tokens += en->P;
    return en->P;
}

int q4_pkv_evict(void *handle, int entry) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = pkv_of(e);
    if (!s) return -1;
    if (entry < 0) { for (int i = 0; i < s->max_entries; i++) if (s->ent[i].used) { pkv_entry_free(e, &s->ent[i]); s->n_evicts++; } return 0; }
    if (entry >= s->max_entries || !s->ent[entry].used) return -9;
    pkv_entry_free(e, &s->ent[entry]);
    s->n_evicts++;
    return 0;
}

/* out[16]: enabled, max_entries, live_entries, snapshot_bytes, extra_page_refs, forks, inserts, hits, misses,
 *          evicts, cow_pages, saved_tokens, shared_page_links, used_pages, total_pages, page_bytes */
void q4_pkv_stats(void *handle, long long *out) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = pkv_of(e);
    memset(out, 0, 16 * sizeof(long long));
    out[13] = e->max_pages - e->free_top; out[14] = e->max_pages; out[15] = (long long)pkv_page_bytes(e);
    if (!s) return;
    long long live = 0, refs = 0;
    for (int i = 0; i < s->max_entries; i++) live += s->ent[i].used;
    for (int p = 0; p < e->max_pages; p++) refs += s->extra_ref[p];
    out[0] = 1; out[1] = s->max_entries; out[2] = live; out[3] = (long long)s->max_entries * (long long)pkv_state_bytes(); out[4] = refs;
    out[5] = s->n_forks; out[6] = s->n_inserts; out[7] = s->n_hits; out[8] = s->n_misses; out[9] = s->n_evicts;
    out[10] = s->n_cow_pages; out[11] = s->saved_tokens; out[12] = s->shared_page_links;
}

/* out[4]: anchor_inserts, anchor_hits, anchor_cow_pages, live_anchor_entries */
void awzeal_prefix_kv_anchor_stats(void *handle, long long *out4) {
    if (!out4) return;
    memset(out4, 0, 4 * sizeof(long long));
    PKVState *s = pkv_of((Q4Engine *)handle);
    if (!s) return;
    long long live_anchors = 0;
    for (int i = 0; i < s->max_entries; i++) {
        if (s->ent[i].used && s->ent[i].is_anchor) live_anchors++;
    }
    out4[0] = s->n_anchor_inserts;
    out4[1] = s->n_anchor_hits;
    out4[2] = s->n_anchor_cow_pages;
    out4[3] = live_anchors;
}

/* Introspection for anchor/boundary entries: returns 1 if entry is live, 0 if empty, <0 on invalid id. */
int awzeal_prefix_kv_entry_info(void *handle, int entry, int *out_P, int *out_is_anchor, int32_t *out_anchor_tok) {
    PKVState *s = pkv_of((Q4Engine *)handle);
    if (!s) return -1;
    if (entry < 0 || entry >= s->max_entries) return -9;
    const PKVEntry *en = &s->ent[entry];
    if (!en->used) {
        if (out_P) *out_P = 0;
        if (out_is_anchor) *out_is_anchor = 0;
        if (out_anchor_tok) *out_anchor_tok = -1;
        return 0;
    }
    if (out_P) *out_P = en->P;
    if (out_is_anchor) *out_is_anchor = en->is_anchor;
    if (out_anchor_tok) *out_anchor_tok = en->anchor_tok;
    return 1;
}

/* Introspection for tests: copy slot's page-table row (returns slot_pages) / refcount of a physical page. */
int q4_pkv_slot_pages(void *handle, int slot, int32_t *out, int max_n) {
    Q4Engine *e = (Q4Engine *)handle;
    if (slot < 0 || slot > e->n_slots) return -4;
    int n = e->slot_pages[slot] < max_n ? e->slot_pages[slot] : max_n;
    memcpy(out, e->h_page_table + (size_t)slot * e->max_lpages, (size_t)n * sizeof(int32_t));
    return e->slot_pages[slot];
}
int q4_pkv_page_refs(void *handle, int phys) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = pkv_of(e);
    if (phys < 0 || phys >= e->max_pages) return -1;
    return 1 + (s ? s->extra_ref[phys] : 0);
}

/* Write-path CoW guard hits since engine creation (unified build regression counter). */
long long q4_pkv_cow_write_pages(void *handle) {
    PKVState *s = pkv_of((Q4Engine *)handle);
    return s ? s->n_cow_write_pages : -1;
}

/* Helper: enumerate device pointers and exact byte sizes of ONE physical KV page
 * across all QSA layers (K + V (+ scales) + pooled indexer keys). Symmetrical for D2H & H2D. */
static int pkv_page_segments(Q4Engine *e, int32_t phys, void *ptrs[5], size_t nbytes[5]) {
    const size_t h = pkv_page_heads();
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;
    int ns = 0;
    if (e->kv_quant == Q4_KV_FMT_K16V3) {
        ptrs[ns] = e->d_kv_k16 + (size_t)phys * h * Q4_QSA_HD;    nbytes[ns++] = h * Q4_QSA_HD * sizeof(__half);
        ptrs[ns] = e->d_kv_vq  + (size_t)phys * h * Q4_QSA_HD3B;  nbytes[ns++] = h * Q4_QSA_HD3B;
        ptrs[ns] = e->d_kv_vs  + (size_t)phys * h * Q4_QSA_TQ3_G; nbytes[ns++] = h * Q4_QSA_TQ3_G * sizeof(__half);
    } else if (e->kv_quant >= 1) {
        const size_t qb = h * q4_kvq_head_bytes(e), sn = h * q4_kvs_head_count(e);
        ptrs[ns] = e->d_kv_kq + (size_t)phys * qb; nbytes[ns++] = qb;
        ptrs[ns] = e->d_kv_vq + (size_t)phys * qb; nbytes[ns++] = qb;
        ptrs[ns] = e->d_kv_ks + (size_t)phys * sn; nbytes[ns++] = sn * sizeof(__half);
        ptrs[ns] = e->d_kv_vs + (size_t)phys * sn; nbytes[ns++] = sn * sizeof(__half);
    } else {
        ptrs[ns] = e->d_kv_k16 + (size_t)phys * h * Q4_QSA_HD; nbytes[ns++] = h * Q4_QSA_HD * sizeof(__half);
        ptrs[ns] = e->d_kv_v16 + (size_t)phys * h * Q4_QSA_HD; nbytes[ns++] = h * Q4_QSA_HD * sizeof(__half);
    }
    ptrs[ns] = e->d_pool_k + (size_t)phys * pk; nbytes[ns++] = pk * sizeof(__half);
    return ns;
}

/* ---- NVMe Disk Prefix-KV Persistence ("AWPKV001") ---- */
#define PKV_DISK_MAGIC      "AWPKV001"
#define PKV_DISK_VERSION    1u
#define PKV_DISK_MAX_BYTES  ((size_t)4ull * 1024ull * 1024ull * 1024ull)

struct PKVDiskHeader {
    char     magic[8];        /* "AWPKV001" */
    uint32_t version;         /* 1 */
    uint32_t kv_quant;        /* Q4Engine::kv_quant (0=fp16, 1=tq2, 2=tq3, 3=k16v3) */
    uint64_t model_sig;       /* caller hash(gguf path/size + kv_quant + max_ctx) */
    uint64_t lora_key;        /* PKVEntry::lora_key (0 = base model) */
    uint64_t hash;            /* PKVEntry::hash (recomputed & verified on load) */
    int32_t  n_tokens;        /* PKVEntry::P (> 0) */
    int32_t  n_pages;         /* PKVEntry::n_pages == (n_tokens + 63) / 64 */
    int32_t  is_anchor;       /* PKVEntry::is_anchor (0 or 1) */
    int32_t  anchor_tok;      /* PKVEntry::anchor_tok (-1 for boundary snapshots) */
    uint64_t kv_page_bytes;   /* pkv_page_bytes(e) */
    uint64_t state_bytes;     /* pkv_state_bytes() */
    uint32_t flags;           /* reserved (0) */
    uint32_t reserved;        /* reserved (0) */
};
static_assert(sizeof(PKVDiskHeader) == 80, "PKVDiskHeader must be 80 bytes with no padding");

/* 4-lane word-striped FNV-1a 64-bit integrity checksum (~30 GB/s on DDR5, detects any bit flip or truncation). */
static uint64_t pkv_fnv64_fast(const uint8_t *data, size_t len) {
    const uint64_t prime = 0x100000001b3ull;
    uint64_t h0 = 0xcbf29ce484222325ull;
    uint64_t h1 = 0x9e3779b97f4a7c15ull;
    uint64_t h2 = 0x517cc1b727220a95ull;
    uint64_t h3 = 0x2545f4914f6cdd1dull;
    size_t i = 0;
    for (; i + 32 <= len; i += 32) {
        uint64_t w0, w1, w2, w3;
        memcpy(&w0, data + i,      8);
        memcpy(&w1, data + i + 8,  8);
        memcpy(&w2, data + i + 16, 8);
        memcpy(&w3, data + i + 24, 8);
        h0 = (h0 ^ w0) * prime;
        h1 = (h1 ^ w1) * prime;
        h2 = (h2 ^ w2) * prime;
        h3 = (h3 ^ w3) * prime;
    }
    uint64_t h = pkv_mix(pkv_mix(h0, h1), pkv_mix(h2, h3));
    for (; i + 8 <= len; i += 8) {
        uint64_t w;
        memcpy(&w, data + i, 8);
        h = (h ^ w) * prime;
    }
    for (; i < len; i++) {
        h = (h ^ (uint64_t)data[i]) * prime;
    }
    return pkv_mix(h, (uint64_t)len);
}

static int pkv_compute_serialized_size(int n_tokens, int n_pages, size_t page_bytes, size_t state_bytes, size_t *out_total) {
    if (n_tokens <= 0 || n_pages <= 0 || page_bytes == 0 || state_bytes == 0) return -1;
    if (n_pages != (n_tokens + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE) return -1;
    const size_t toks_b = (size_t)n_tokens * sizeof(int32_t);
    if ((size_t)n_pages > PKV_DISK_MAX_BYTES / page_bytes) return -1;
    const size_t kv_b = (size_t)n_pages * page_bytes;
    const size_t base = sizeof(PKVDiskHeader) + sizeof(uint64_t);
    if (toks_b > PKV_DISK_MAX_BYTES - base) return -1;
    if (kv_b > PKV_DISK_MAX_BYTES - base - toks_b) return -1;
    if (state_bytes > PKV_DISK_MAX_BYTES - base - toks_b - kv_b) return -1;
    *out_total = base + toks_b + kv_b + state_bytes;
    return 0;
}

static int pkv_serialize_entry_to_buf(
    Q4Engine *e, int entry_id, uint64_t model_sig,
    uint8_t *dst, size_t dst_cap, size_t *out_size
) {
    if (out_size) *out_size = 0;
    PKVState *s = e ? pkv_of(e) : NULL;
    if (!s) return -1;
    if (entry_id < 0 || entry_id >= s->max_entries) return -9;
    const PKVEntry *en = &s->ent[entry_id];
    if (!en->used || !en->toks || !en->pages || !en->d_state || en->P <= 0 || en->n_pages <= 0) return -9;

    const size_t page_bytes  = pkv_page_bytes(e);
    const size_t state_bytes = pkv_state_bytes();
    size_t total_bytes = 0;
    if (pkv_compute_serialized_size(en->P, en->n_pages, page_bytes, state_bytes, &total_bytes) != 0) return -5;
    if (!dst || dst_cap < total_bytes) return -8;

    PKVDiskHeader hdr;
    memset(&hdr, 0, sizeof(hdr));
    memcpy(hdr.magic, PKV_DISK_MAGIC, 8);
    hdr.version       = PKV_DISK_VERSION;
    hdr.kv_quant      = (uint32_t)e->kv_quant;
    hdr.model_sig     = model_sig;
    hdr.lora_key      = en->lora_key;
    hdr.hash          = en->hash;
    hdr.n_tokens      = en->P;
    hdr.n_pages       = en->n_pages;
    hdr.is_anchor     = en->is_anchor ? 1 : 0;
    hdr.anchor_tok    = en->anchor_tok;
    hdr.kv_page_bytes = (uint64_t)page_bytes;
    hdr.state_bytes   = (uint64_t)state_bytes;
    hdr.flags         = 0;
    hdr.reserved      = 0;

    size_t off = 0;
    memcpy(dst + off, &hdr, sizeof(hdr));
    off += sizeof(hdr);

    const size_t toks_b = (size_t)en->P * sizeof(int32_t);
    memcpy(dst + off, en->toks, toks_b);
    off += toks_b;

    cudaStream_t st = e->stream;
    for (int p = 0; p < en->n_pages; p++) {
        const int32_t phys = en->pages[p];
        if (phys < 0 || phys >= e->max_pages) return -5;
        void *ptrs[5]; size_t seg_nb[5];
        const int ns = pkv_page_segments(e, phys, ptrs, seg_nb);
        size_t page_sum = 0;
        for (int k = 0; k < ns; k++) {
            if (cudaMemcpyAsync(dst + off, ptrs[k], seg_nb[k], cudaMemcpyDeviceToHost, st) != cudaSuccess) {
                cudaGetLastError();
                return -24;
            }
            off += seg_nb[k];
            page_sum += seg_nb[k];
        }
        if (page_sum != page_bytes) return -17;
    }

    if (cudaMemcpyAsync(dst + off, en->d_state, state_bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess) {
        cudaGetLastError();
        return -24;
    }
    off += state_bytes;

    if (cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return -24;
    }

    const uint64_t csum = pkv_fnv64_fast(dst, off);
    memcpy(dst + off, &csum, sizeof(csum));
    off += sizeof(csum);
    if (off != total_bytes) return -5;
    if (out_size) *out_size = total_bytes;
    return 0;
}

/* Test introspection: FNV-1a 64 over the FULL device contents of one physical KV page (every QSA layer's K+V
 * (+tq2/tq3 scales) and the pooled indexer keys). Synchronizes the engine stream. Returns 0 on bad page id. */
unsigned long long q4_pkv_page_hash(void *handle, int phys) {
    Q4Engine *e = (Q4Engine *)handle;
    if (phys < 0 || phys >= e->max_pages) return 0ull;
    cudaStreamSynchronize(e->stream);
    void *src[5]; size_t nb[5];
    const int ns = pkv_page_segments(e, phys, src, nb);
    unsigned long long hv = 0xcbf29ce484222325ull;
    for (int i = 0; i < ns; i++) {
        uint8_t *buf = (uint8_t *)malloc(nb[i]);
        if (!buf) return 0ull;
        cudaMemcpy(buf, src[i], nb[i], cudaMemcpyDeviceToHost);
        for (size_t j = 0; j < nb[i]; j++) { hv ^= buf[j]; hv *= 0x100000001b3ull; }
        free(buf);
    }
    return hv;
}

/* Exact byte size required by q4_pkv_serialize_entry() for a live PKV entry (0 if invalid/unused). */
size_t q4_pkv_entry_serialized_size(void *handle, int entry_id) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = e ? pkv_of(e) : NULL;
    if (!s || entry_id < 0 || entry_id >= s->max_entries) return 0;
    const PKVEntry *en = &s->ent[entry_id];
    if (!en->used || en->P <= 0 || en->n_pages <= 0) return 0;
    size_t total = 0;
    if (pkv_compute_serialized_size(en->P, en->n_pages, pkv_page_bytes(e), pkv_state_bytes(), &total) != 0) return 0;
    return total;
}

/* Copy a live PKV entry D2H into a self-describing AWPKV001 binary buffer with trailing FNV64 checksum.
 * Allows callers to execute D2H safely on the scheduler thread and write the buffer to NVMe asynchronously.
 * Returns 0 on success, <0 on error. */
int q4_pkv_serialize_entry(
    void *handle, int entry_id, uint64_t model_sig,
    void *out_buf, size_t out_cap, size_t *out_size
) {
    return pkv_serialize_entry_to_buf((Q4Engine *)handle, entry_id, model_sig,
                                      (uint8_t *)out_buf, out_cap, out_size);
}

/* Copy a live PKV entry D2H and atomically persist it as an AWPKV001 binary file (`path + ".tmp"` -> rename).
 * Returns 0 on success, <0 on error (never leaves a truncated file at `path`). */
int q4_pkv_save_entry(void *handle, int entry_id, const char *path, uint64_t model_sig) {
    Q4Engine *e = (Q4Engine *)handle;
    if (!e || !path || !path[0]) return -4;
    const size_t total_bytes = q4_pkv_entry_serialized_size(handle, entry_id);
    if (total_bytes == 0) return -9;

    uint8_t *buf = (uint8_t *)malloc(total_bytes);
    if (!buf) return -8;

    size_t written_sz = 0;
    int rc = pkv_serialize_entry_to_buf(e, entry_id, model_sig, buf, total_bytes, &written_sz);
    if (rc != 0 || written_sz != total_bytes) {
        free(buf);
        return rc != 0 ? rc : -5;
    }

    const size_t plen = strlen(path);
    char *tmp_path = (char *)malloc(plen + 8);
    if (!tmp_path) { free(buf); return -8; }
    memcpy(tmp_path, path, plen);
    memcpy(tmp_path + plen, ".tmp", 5);

    FILE *fp = fopen(tmp_path, "wb");
    if (!fp) {
        free(tmp_path);
        free(buf);
        return -10;
    }

    size_t done = 0;
    int io_ok = 1;
    while (done < written_sz) {
        const size_t chunk = (written_sz - done > (size_t)(16 * 1024 * 1024))
                           ? (size_t)(16 * 1024 * 1024)
                           : (written_sz - done);
        const size_t nw = fwrite(buf + done, 1, chunk, fp);
        if (nw != chunk) { io_ok = 0; break; }
        done += nw;
    }
    if (io_ok && fflush(fp) != 0) io_ok = 0;
    if (fclose(fp) != 0) io_ok = 0;
    free(buf);

    if (!io_ok) {
        remove(tmp_path);
        free(tmp_path);
        return -11;
    }
    if (rename(tmp_path, path) != 0) {
        remove(tmp_path);
        free(tmp_path);
        return -12;
    }
    free(tmp_path);
    return 0;
}

/* Load an AWPKV001 binary file from disk into a VRAM PKV entry (evicting LRU entries if needed).
 * Fails closed cleanly on any magic/version/model_sig/geometry/checksum/hash/OOM error without mutating
 * GPU state. Returns n_tokens (> 0) on success and sets *out_entry_id, or < 0 error code on failure. */
int q4_pkv_load_entry(void *handle, const char *path, uint64_t expected_model_sig, int *out_entry_id) {
    if (out_entry_id) *out_entry_id = -1;
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = e ? pkv_of(e) : NULL;
    if (!s) return -1;
    if (s->max_entries <= 0) return -6;
    if (!path || !path[0]) return -4;

    FILE *fp = fopen(path, "rb");
    if (!fp) return -10;
    if (fseeko(fp, 0, SEEK_END) != 0) { fclose(fp); return -11; }
    const off_t fsz_off = ftello(fp);
    if (fsz_off < (off_t)(sizeof(PKVDiskHeader) + sizeof(uint64_t)) || (uint64_t)fsz_off > PKV_DISK_MAX_BYTES) {
        fclose(fp);
        return -11;
    }
    const size_t file_size = (size_t)fsz_off;
    if (fseeko(fp, 0, SEEK_SET) != 0) { fclose(fp); return -11; }

    PKVDiskHeader hdr;
    if (fread(&hdr, 1, sizeof(hdr), fp) != sizeof(hdr)) { fclose(fp); return -12; }

    /* Fail-closed header & compatibility validation BEFORE reading body or touching VRAM. */
    if (memcmp(hdr.magic, PKV_DISK_MAGIC, 8) != 0) { fclose(fp); return -13; }
    if (hdr.version != PKV_DISK_VERSION) { fclose(fp); return -14; }
    if (hdr.model_sig != expected_model_sig) { fclose(fp); return -15; }
    if (hdr.kv_quant != (uint32_t)e->kv_quant) { fclose(fp); return -16; }

    const size_t exp_page_bytes  = pkv_page_bytes(e);
    const size_t exp_state_bytes = pkv_state_bytes();
    if (hdr.kv_page_bytes != (uint64_t)exp_page_bytes) { fclose(fp); return -17; }
    if (hdr.state_bytes != (uint64_t)exp_state_bytes) { fclose(fp); return -18; }
    if (hdr.n_tokens <= 0 || hdr.n_tokens > e->max_ctx) { fclose(fp); return -19; }
    const int exp_pages = (hdr.n_tokens + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE;
    if (hdr.n_pages != exp_pages || hdr.n_pages <= 0 || hdr.n_pages > e->max_lpages || hdr.n_pages > e->max_pages) {
        fclose(fp);
        return -19;
    }

    size_t expected_size = 0;
    if (pkv_compute_serialized_size(hdr.n_tokens, hdr.n_pages, exp_page_bytes, exp_state_bytes, &expected_size) != 0 ||
        expected_size != file_size) {
        fclose(fp);
        return -20;
    }

    uint8_t *buf = (uint8_t *)malloc(file_size);
    if (!buf) { fclose(fp); return -8; }
    memcpy(buf, &hdr, sizeof(hdr));
    size_t rem = file_size - sizeof(hdr);
    size_t off = sizeof(hdr);
    while (rem > 0) {
        const size_t chunk = rem > (size_t)(16 * 1024 * 1024) ? (size_t)(16 * 1024 * 1024) : rem;
        const size_t nr = fread(buf + off, 1, chunk, fp);
        if (nr != chunk) { free(buf); fclose(fp); return -21; }
        off += nr;
        rem -= nr;
    }
    fclose(fp);

    /* Verify trailing 64-bit integrity checksum before inspecting payload or allocating VRAM. */
    uint64_t stored_csum = 0;
    memcpy(&stored_csum, buf + file_size - sizeof(uint64_t), sizeof(uint64_t));
    const uint64_t calc_csum = pkv_fnv64_fast(buf, file_size - sizeof(uint64_t));
    if (stored_csum != calc_csum) {
        free(buf);
        return -22;
    }

    const int32_t *toks = (const int32_t *)(buf + sizeof(hdr));
    const size_t toks_b = (size_t)hdr.n_tokens * sizeof(int32_t);
    const uint8_t *kv_blob = buf + sizeof(hdr) + toks_b;
    const uint8_t *state_blob = kv_blob + (size_t)hdr.n_pages * exp_page_bytes;

    /* Recompute chained block/tail token hash and verify it matches header. */
    const uint64_t calc_hash = pkv_hash_tokens(hdr.lora_key, toks, hdr.n_tokens);
    if (calc_hash != hdr.hash) {
        free(buf);
        return -23;
    }

    /* Fast path: identical entry is already live in VRAM -> touch LRU and reuse zero-copy. */
    for (int i = 0; i < s->max_entries; i++) {
        PKVEntry *en = &s->ent[i];
        if (en->used && en->P == hdr.n_tokens && en->lora_key == hdr.lora_key && en->hash == hdr.hash &&
            en->toks && !memcmp(en->toks, toks, toks_b)) {
            en->lru = ++s->tick;
            if (out_entry_id) *out_entry_id = i;
            free(buf);
            return en->P;
        }
    }

    /* Pre-flight victim + KV page capacity check BEFORE evicting any live entry. */
    const int primary_victim = pkv_pick_victim(s, hdr.is_anchor);
    if (primary_victim < 0 || !s->ent[primary_victim].d_state) {
        free(buf);
        return -6;
    }

    int evict_list[PKV_MAX_ENTRIES_HARD];
    int n_evict = 0;
    int avail_pages = e->free_top;
    if (s->ent[primary_victim].used) {
        evict_list[n_evict++] = primary_victim;
    }

    if (avail_pages < hdr.n_pages) {
        /* Build exact page-reclaim simulation across primary victim + additional LRU entries if needed. */
        int32_t *sim_ref = (int32_t *)malloc((size_t)(e->max_pages + 1) * sizeof(int32_t));
        if (!sim_ref) { free(buf); return -8; }
        memcpy(sim_ref, s->extra_ref, (size_t)(e->max_pages + 1) * sizeof(int32_t));

        auto sim_release = [&](int idx) {
            const PKVEntry *ve = &s->ent[idx];
            if (!ve->used || !ve->pages) return;
            for (int j = 0; j < ve->n_pages; j++) {
                const int32_t ph = ve->pages[j];
                if (ph >= 0 && ph < e->max_pages) {
                    if (sim_ref[ph] > 0) sim_ref[ph]--;
                    else avail_pages++;
                }
            }
        };

        if (n_evict == 1) sim_release(primary_victim);

        /* If primary victim alone did not free enough pages, plan additional LRU evictions. */
        int used_mark[PKV_MAX_ENTRIES_HARD];
        memset(used_mark, 0, sizeof(used_mark));
        used_mark[primary_victim] = 1;
        while (avail_pages < hdr.n_pages) {
            int next_v = -1;
            uint64_t best_lru = ~0ull;
            for (int i = 0; i < s->max_entries; i++) {
                if (used_mark[i] || !s->ent[i].used) continue;
                if (s->ent[i].lru < best_lru) { best_lru = s->ent[i].lru; next_v = i; }
            }
            if (next_v < 0) break;
            used_mark[next_v] = 1;
            evict_list[n_evict++] = next_v;
            sim_release(next_v);
        }
        free(sim_ref);
        if (avail_pages < hdr.n_pages) {
            free(buf);
            return -3; /* insufficient KV pool pages: fail closed without evicting live entries */
        }
    }

    /* Pre-allocate host arrays before executing evictions so OOM cannot leave partial state. */
    int32_t *new_toks  = (int32_t *)malloc(toks_b);
    int32_t *new_pages = (int32_t *)malloc((size_t)hdr.n_pages * sizeof(int32_t));
    if (!new_toks || !new_pages) {
        free(new_toks);
        free(new_pages);
        free(buf);
        return -8;
    }
    memcpy(new_toks, toks, toks_b);

    for (int i = 0; i < n_evict; i++) {
        if (s->ent[evict_list[i]].used) {
            pkv_entry_free(e, &s->ent[evict_list[i]]);
            s->n_evicts++;
        }
    }
    if (e->free_top < hdr.n_pages) {
        free(new_toks);
        free(new_pages);
        free(buf);
        return -3;
    }

    for (int p = 0; p < hdr.n_pages; p++) {
        const int32_t phys = e->free_pages[--e->free_top];
        s->extra_ref[phys] = 0; /* owned exclusively by this PKV entry until restored into a slot */
        new_pages[p] = phys;
    }

    PKVEntry *en = &s->ent[primary_victim];
    cudaStream_t st = e->stream;
    int copy_ok = 1;
    size_t kv_off = 0;
    for (int p = 0; p < hdr.n_pages && copy_ok; p++) {
        void *ptrs[5]; size_t seg_nb[5];
        const int ns = pkv_page_segments(e, new_pages[p], ptrs, seg_nb);
        for (int k = 0; k < ns; k++) {
            if (cudaMemcpyAsync(ptrs[k], kv_blob + kv_off, seg_nb[k], cudaMemcpyHostToDevice, st) != cudaSuccess) {
                cudaGetLastError();
                copy_ok = 0;
                break;
            }
            kv_off += seg_nb[k];
        }
    }
    if (copy_ok) {
        if (cudaMemcpyAsync(en->d_state, state_blob, exp_state_bytes, cudaMemcpyHostToDevice, st) != cudaSuccess) {
            cudaGetLastError();
            copy_ok = 0;
        }
    }
    if (copy_ok) {
        if (cudaStreamSynchronize(st) != cudaSuccess) {
            cudaGetLastError();
            copy_ok = 0;
        }
    }
    free(buf);

    if (!copy_ok) {
        for (int p = 0; p < hdr.n_pages; p++) pkv_release_page(e, new_pages[p]);
        free(new_toks);
        free(new_pages);
        return -24;
    }

    en->toks       = new_toks;
    en->pages      = new_pages;
    en->P          = hdr.n_tokens;
    en->n_pages    = hdr.n_pages;
    en->is_anchor  = hdr.is_anchor ? 1 : 0;
    en->anchor_tok = hdr.is_anchor ? hdr.anchor_tok : -1;
    en->hash       = hdr.hash;
    en->lora_key   = hdr.lora_key;
    en->used       = 1;
    en->lru        = ++s->tick;
    s->n_inserts++;
    if (en->is_anchor) s->n_anchor_inserts++;
    if (out_entry_id) *out_entry_id = primary_victim;
    return en->P;
}

/* ---- L2 3FS-KV Tier Export / Import (GPU L1 PKVEntry <-> Host Aligned Blob) ----
 * Enables spilling evicted GPU Prefix-KV snapshots (all QSA physical KV pages +
 * pooled indexer keys + 66.2 MB GDN/conv/PLE/QSA recurrent state + token IDs) to
 * libawzeal_3fs_kv (NVMe io_uring + O_DIRECT / RS(k,m) EC / native hf3fs mount)
 * and restoring them bit-exact back into GPU VRAM with zero prefill recompute. */

#define PKV_3FS_BLOB_MAGIC 0x3130534633564B50ULL /* "PKV3FS01" */
#define PKV_3FS_BLOB_VER   1u

struct PKV3FSBlobHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t kv_quant;
    int32_t  P;
    int32_t  n_pages;
    int32_t  is_anchor;
    int32_t  anchor_tok;
    uint64_t hash;
    uint64_t lora_key;
    uint64_t state_bytes;
    uint64_t page_bytes;
};

static inline size_t pkv_serial_page_bytes(const Q4Engine *e) {
    const size_t h  = pkv_page_heads();
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D * sizeof(__half);
    if (e->kv_quant == Q4_KV_FMT_K16V3) {
        return h * Q4_QSA_HD * sizeof(__half) + h * Q4_QSA_HD3B + h * Q4_QSA_TQ3_G * sizeof(__half) + pk;
    }
    if (e->kv_quant >= 1) {
        const size_t qb = h * q4_kvq_head_bytes(e);
        const size_t sn = h * q4_kvs_head_count(e) * sizeof(__half);
        return 2u * qb + 2u * sn + pk;
    }
    return 2u * h * Q4_QSA_HD * sizeof(__half) + pk;
}

static inline uint64_t pkv_fnv1a_64(const uint8_t *p, size_t n) {
    uint64_t hv = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; i++) {
        hv ^= (uint64_t)p[i];
        hv *= 0x100000001b3ull;
    }
    return hv;
}

/* Query exact serialized byte length for live GPU entry `entry` (or 0 if empty/invalid). */
size_t q4_pkv_export_entry_size(void *handle, int entry) {
    const Q4Engine *e = (const Q4Engine *)handle;
    const PKVState *s = e ? pkv_of(e) : NULL;
    if (!s || entry < 0 || entry >= s->max_entries || !s->ent[entry].used) return 0u;
    const PKVEntry *en = &s->ent[entry];
    return sizeof(PKV3FSBlobHeader)
         + (size_t)en->P * sizeof(int32_t)
         + pkv_state_bytes()
         + (size_t)en->n_pages * pkv_serial_page_bytes(e)
         + sizeof(uint64_t);
}

/* Export entry metadata (P, lora_key, hash) without touching GPU memory. Returns 1 if live, 0 empty, <0 error. */
int q4_pkv_entry_meta(void *handle, int entry, int *out_P, uint64_t *out_lora_key, uint64_t *out_hash) {
    const Q4Engine *e = (const Q4Engine *)handle;
    const PKVState *s = e ? pkv_of(e) : NULL;
    if (!s) return -1;
    if (entry < 0 || entry >= s->max_entries) return -9;
    const PKVEntry *en = &s->ent[entry];
    if (!en->used) return 0;
    if (out_P)        *out_P        = en->P;
    if (out_lora_key) *out_lora_key = en->lora_key;
    if (out_hash)     *out_hash     = en->hash;
    return 1;
}

/* Export live GPU Prefix-KV entry `entry` into caller host buffer `dst[0..cap)`.
 * Returns serialized byte count (>0) on success, or negative error code. */
long long q4_pkv_export_entry(void *handle, int entry, void *dst, size_t cap) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = e ? pkv_of(e) : NULL;
    if (!s || !dst) return -1;
    if (entry < 0 || entry >= s->max_entries || !s->ent[entry].used) return -9;
    const PKVEntry *en = &s->ent[entry];
    const size_t pb   = pkv_serial_page_bytes(e);
    const size_t sb   = pkv_state_bytes();
    const size_t tb   = (size_t)en->P * sizeof(int32_t);
    const size_t need = sizeof(PKV3FSBlobHeader) + tb + sb + (size_t)en->n_pages * pb + sizeof(uint64_t);
    if (cap < need) return -2;

    if (cudaStreamSynchronize(e->stream) != cudaSuccess) return -10;

    uint8_t *out = (uint8_t *)dst;
    PKV3FSBlobHeader hdr;
    hdr.magic       = PKV_3FS_BLOB_MAGIC;
    hdr.version     = PKV_3FS_BLOB_VER;
    hdr.kv_quant    = (uint32_t)e->kv_quant;
    hdr.P           = en->P;
    hdr.n_pages     = en->n_pages;
    hdr.is_anchor   = en->is_anchor;
    hdr.anchor_tok  = en->anchor_tok;
    hdr.hash        = en->hash;
    hdr.lora_key    = en->lora_key;
    hdr.state_bytes = sb;
    hdr.page_bytes  = pb;

    size_t off = 0u;
    memcpy(out + off, &hdr, sizeof(hdr)); off += sizeof(hdr);
    memcpy(out + off, en->toks, tb);      off += tb;
    if (cudaMemcpy(out + off, en->d_state, sb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
    off += sb;

    const size_t h  = pkv_page_heads();
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;
    for (int ip = 0; ip < en->n_pages; ip++) {
        const int32_t phys = en->pages[ip];
        if (phys < 0 || phys >= e->max_pages) return -12;
        if (e->kv_quant == Q4_KV_FMT_K16V3) {
            const size_t kb = h * Q4_QSA_HD * sizeof(__half);
            const size_t vb = h * Q4_QSA_HD3B;
            const size_t vs = h * Q4_QSA_TQ3_G * sizeof(__half);
            if (cudaMemcpy(out + off, e->d_kv_k16 + (size_t)phys * h * Q4_QSA_HD, kb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += kb;
            if (cudaMemcpy(out + off, e->d_kv_vq  + (size_t)phys * h * Q4_QSA_HD3B, vb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += vb;
            if (cudaMemcpy(out + off, e->d_kv_vs  + (size_t)phys * h * Q4_QSA_TQ3_G, vs, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += vs;
        } else if (e->kv_quant >= 1) {
            const size_t qb = h * q4_kvq_head_bytes(e);
            const size_t sn = h * q4_kvs_head_count(e);
            const size_t sb_h = sn * sizeof(__half);
            if (cudaMemcpy(out + off, e->d_kv_kq + (size_t)phys * qb, qb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += qb;
            if (cudaMemcpy(out + off, e->d_kv_vq + (size_t)phys * qb, qb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += qb;
            if (cudaMemcpy(out + off, e->d_kv_ks + (size_t)phys * sn, sb_h, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += sb_h;
            if (cudaMemcpy(out + off, e->d_kv_vs + (size_t)phys * sn, sb_h, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += sb_h;
        } else {
            const size_t kvb = h * Q4_QSA_HD * sizeof(__half);
            if (cudaMemcpy(out + off, e->d_kv_k16 + (size_t)phys * h * Q4_QSA_HD, kvb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += kvb;
            if (cudaMemcpy(out + off, e->d_kv_v16 + (size_t)phys * h * Q4_QSA_HD, kvb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
            off += kvb;
        }
        const size_t pkb = pk * sizeof(__half);
        if (cudaMemcpy(out + off, e->d_pool_k + (size_t)phys * pk, pkb, cudaMemcpyDeviceToHost) != cudaSuccess) return -11;
        off += pkb;
    }

    uint64_t chk = pkv_fnv1a_64(out, off);
    memcpy(out + off, &chk, sizeof(chk));
    off += sizeof(chk);
    return (long long)off;
}

/* Import a serialized L2 3FS-KV Prefix-KV blob back into GPU L1 PKVState.
 * Fails closed on magic, version, kv_quant, geometry, or integrity mismatch.
 * Returns live GPU entry id (>= 0) ready for q4_pkv_restore(), or negative error. */
int q4_pkv_import_entry(void *handle, const void *src, size_t len) {
    Q4Engine *e = (Q4Engine *)handle;
    PKVState *s = e ? pkv_of(e) : NULL;
    if (!s || !src) return -1;
    if (s->max_entries <= 0) return -6;
    if (len < sizeof(PKV3FSBlobHeader) + sizeof(uint64_t)) return -5;

    PKV3FSBlobHeader hdr;
    memcpy(&hdr, src, sizeof(hdr));
    if (hdr.magic != PKV_3FS_BLOB_MAGIC || hdr.version != PKV_3FS_BLOB_VER) return -13;
    if (hdr.kv_quant != (uint32_t)e->kv_quant) return -14;
    if (hdr.P <= 0 || hdr.n_pages != (hdr.P + Q4_PAGE_SIZE - 1) / Q4_PAGE_SIZE) return -5;
    const size_t sb = pkv_state_bytes();
    const size_t pb = pkv_serial_page_bytes(e);
    if (hdr.state_bytes != sb || hdr.page_bytes != pb) return -14;

    const size_t tb = (size_t)hdr.P * sizeof(int32_t);
    const size_t need = sizeof(PKV3FSBlobHeader) + tb + sb + (size_t)hdr.n_pages * pb + sizeof(uint64_t);
    if (len != need) return -5;

    const uint8_t *in = (const uint8_t *)src;
    uint64_t expected_chk = 0ull;
    memcpy(&expected_chk, in + need - sizeof(uint64_t), sizeof(uint64_t));
    if (pkv_fnv1a_64(in, need - sizeof(uint64_t)) != expected_chk) return -15;

    const int32_t *toks = (const int32_t *)(in + sizeof(PKV3FSBlobHeader));
    if (pkv_hash_tokens(hdr.lora_key, toks, hdr.P) != hdr.hash) return -15;

    /* Already resident in GPU L1? Reuse it immediately. */
    for (int i = 0; i < s->max_entries; i++) {
        PKVEntry *en = &s->ent[i];
        if (en->used && en->P == hdr.P && en->lora_key == hdr.lora_key && en->hash == hdr.hash &&
            !memcmp(en->toks, toks, tb)) {
            en->lru = ++s->tick;
            return i;
        }
    }

    const int victim = pkv_pick_victim(s, hdr.is_anchor);
    if (victim < 0) return -6;

    /* Count pages available after evicting victim (fail closed if insufficient free pages) */
    int avail_pages = e->free_top;
    if (s->ent[victim].used) {
        for (int i = 0; i < s->ent[victim].n_pages; i++) {
            const int32_t ph = s->ent[victim].pages[i];
            if (ph >= 0 && ph < e->max_pages && s->extra_ref[ph] <= 0) avail_pages++;
        }
    }
    if (avail_pages < hdr.n_pages) return -3;

    if (s->ent[victim].used) {
        pkv_entry_free(e, &s->ent[victim]);
        s->n_evicts++;
    }
    if (e->free_top < hdr.n_pages) return -3;

    PKVEntry *en = &s->ent[victim];
    uint8_t *d = en->d_state;
    if (!d) return -7;
    int32_t *new_toks  = (int32_t *)malloc(tb);
    int32_t *new_pages = (int32_t *)malloc((size_t)hdr.n_pages * sizeof(int32_t));
    if (!new_toks || !new_pages) { free(new_toks); free(new_pages); return -8; }
    memcpy(new_toks, toks, tb);
    for (int ip = 0; ip < hdr.n_pages; ip++) {
        new_pages[ip] = e->free_pages[--e->free_top];
    }

    size_t off = sizeof(PKV3FSBlobHeader) + tb;
    cudaStream_t st = e->stream;
    int copy_err = 0;
    if (cudaMemcpyAsync(d, in + off, sb, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
    off += sb;

    const size_t h  = pkv_page_heads();
    const size_t pk = (size_t)Q4_N_QSA * Q4_POOL_PER_PAGE * Q4_QSA_IDX_D;
    for (int ip = 0; ip < hdr.n_pages && !copy_err; ip++) {
        const int32_t phys = new_pages[ip];
        if (e->kv_quant == Q4_KV_FMT_K16V3) {
            const size_t kb = h * Q4_QSA_HD * sizeof(__half);
            const size_t vb = h * Q4_QSA_HD3B;
            const size_t vs = h * Q4_QSA_TQ3_G * sizeof(__half);
            if (cudaMemcpyAsync(e->d_kv_k16 + (size_t)phys * h * Q4_QSA_HD, in + off, kb, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += kb;
            if (!copy_err && cudaMemcpyAsync(e->d_kv_vq + (size_t)phys * h * Q4_QSA_HD3B, in + off, vb, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += vb;
            if (!copy_err && cudaMemcpyAsync(e->d_kv_vs + (size_t)phys * h * Q4_QSA_TQ3_G, in + off, vs, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += vs;
        } else if (e->kv_quant >= 1) {
            const size_t qb = h * q4_kvq_head_bytes(e);
            const size_t sn = h * q4_kvs_head_count(e);
            const size_t sb_h = sn * sizeof(__half);
            if (cudaMemcpyAsync(e->d_kv_kq + (size_t)phys * qb, in + off, qb, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += qb;
            if (!copy_err && cudaMemcpyAsync(e->d_kv_vq + (size_t)phys * qb, in + off, qb, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += qb;
            if (!copy_err && cudaMemcpyAsync(e->d_kv_ks + (size_t)phys * sn, in + off, sb_h, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += sb_h;
            if (!copy_err && cudaMemcpyAsync(e->d_kv_vs + (size_t)phys * sn, in + off, sb_h, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += sb_h;
        } else {
            const size_t kvb = h * Q4_QSA_HD * sizeof(__half);
            if (cudaMemcpyAsync(e->d_kv_k16 + (size_t)phys * h * Q4_QSA_HD, in + off, kvb, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += kvb;
            if (!copy_err && cudaMemcpyAsync(e->d_kv_v16 + (size_t)phys * h * Q4_QSA_HD, in + off, kvb, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
            off += kvb;
        }
        const size_t pkb = pk * sizeof(__half);
        if (!copy_err && cudaMemcpyAsync(e->d_pool_k + (size_t)phys * pk, in + off, pkb, cudaMemcpyHostToDevice, st) != cudaSuccess) copy_err = 1;
        off += pkb;
    }
    if (!copy_err && cudaStreamSynchronize(st) != cudaSuccess) copy_err = 1;

    if (copy_err) {
        for (int ip = 0; ip < hdr.n_pages; ip++) e->free_pages[e->free_top++] = new_pages[ip];
        free(new_toks);
        free(new_pages);
        return -11;
    }

    en->toks       = new_toks;
    en->pages      = new_pages;
    en->n_pages    = hdr.n_pages;
    en->d_state    = d;
    en->P          = hdr.P;
    en->is_anchor  = hdr.is_anchor ? 1 : 0;
    en->anchor_tok = hdr.is_anchor ? hdr.anchor_tok : -1;
    en->hash       = hdr.hash;
    en->lora_key   = hdr.lora_key;
    en->used       = 1;
    en->lru        = ++s->tick;
    s->n_inserts++;
    if (en->is_anchor) s->n_anchor_inserts++;
    return victim;
}

} /* extern "C" */
