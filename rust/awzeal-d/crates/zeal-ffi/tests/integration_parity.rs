//! Comprehensive non-GPU unit, FFI, mmap, sampling, and Python token-for-token parity tests
//! for `zeal-ffi`. Strictly read-only on production model files and `.so` libraries; zero GPU alloc.

use std::io::Write;
use std::os::fd::AsRawFd;
use std::path::Path;
use std::process::Command;

use serde_json::json;
use zeal_ffi::{
    extract_reasoning_and_tool_calls, format_qwen4_chat, format_qwen4_messages, ggml_block_size,
    message_contains_vision_input, resolve_ple_profile, sample_logits_f32,
    sample_logits_f32_with_scratch, splitmix64_u01, AwzealLib, ChatMessage, GgufFile,
    IncrementalUtf8Decoder, KvQuant, PleCacheHandle, PleCacheLib, PleHasher, PleMode,
    PleMmapHandle, Qwen4Tokenizer, SafeTensorsFile, SamplerScratch, SamplingParams, SeedStream,
    StreamEvent, StreamingOutputParser, ZealError, DEFAULT_AWZEAL_LIB_PATH,
    DEFAULT_PLE_CACHE_LIB_PATH,
};

const REAL_GGUF: &str = "/srv/aither-models/aitherzeal-35b/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf";
const REAL_DFLASH2: &str =
    "/srv/aither-models/aitherzeal-35b/dflash2/aitherzeal-35b-dflash2-v2-kl.safetensors";

// ---------------------------------------------------------------------------
// 1. Live dlopen FFI binding tests (zero GPU memory allocation!)
// ---------------------------------------------------------------------------

const REQUIRED_LIVE_EXPORTS: &[&str] = &[
    "q4_create_v2",
    "q4_destroy_v2",
    "q4_load_global",
    "q4_load_layer_tensor",
    "q4_capture_graph",
    "q4_prefill_chunk",
    "q4_prefill_mm_chunk",
    "q4_set_slot_rope_delta",
    "q4_batch_decode",
    "q4_batch_decode_sampled",
    "q4_sample_last_gpu",
    "q4_slot_reset",
    "q4_get_kv_stats",
    "q4_get_vram",
    "q4_get_logits",
    "q4_kv_format",
    "q4_kv_page_bytes",
    "q4_set_n_experts",
    "q4_get_n_experts",
    "q4_pkv_enabled",
    "q4_pkv_lookup",
    "q4_pkv_insert",
    "q4_pkv_restore",
    "q4_pkv_fork",
    "q4_pkv_evict",
    "q4_pkv_stats",
    "q4_df2_init",
    "q4_df2_set_cap_layers",
    "q4_df2_load_tensor",
    "q4_df2_finalize",
    "q4_df2_is_ready",
    "q4_df2_weight_bytes",
    "q4_df2_propose",
    "q4_df2_free",
    "q4_mmproj_load",
    "q4_mmproj_free",
    "q4_mmproj_ready",
    "q4_mmproj_vram_bytes",
    "q4_mmproj_dims",
    "q4_mmproj_encode_rgb",
];

const UNIFIED_WRAPPER_EXPORTS: &[&str] = &[
    "q4_unified_abi",
    "q4_unified_features",
    "q4_spec_init",
    "q4_spec_verify",
    "q4_spec_commit",
    "q4_spec_step",
    "q4_spec_stats",
    "q4_spec_state_floats",
    "q4_spec_free",
    "q4_sam_create",
    "q4_sam_reset",
    "q4_sam_append",
    "q4_sam_load_idioms",
    "q4_sam_propose",
    "q4_sam_free",
    "q4_abi_version",
];

fn resolve_lib_path(env_key: &str, build_filename: &str, default_path: &str) -> Option<std::path::PathBuf> {
    if let Ok(v) = std::env::var(env_key) {
        let p = std::path::PathBuf::from(v.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let repo_build = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../../..")
        .join("build")
        .join(build_filename);
    if repo_build.is_file() {
        return Some(repo_build);
    }
    let fallback = std::path::PathBuf::from(default_path);
    if fallback.is_file() {
        return Some(fallback);
    }
    None
}

#[test]
fn test_dlopen_awzeal_qwen4_v2_symbols_and_cpu_sam() {
    let Some(lib_path) = resolve_lib_path(
        "AWZEAL_QWEN4_LIB",
        "libawzeal_qwen4_v2.so",
        DEFAULT_AWZEAL_LIB_PATH,
    ) else {
        eprintln!(
            "skipping live CUDA libawzeal_qwen4_v2.so parity check (not built on CPU-only host)"
        );
        return;
    };

    // Always verify live .so ELF exports match our Rust FFI table (works on any host glibc!)
    let nm_out = Command::new("nm")
        .args(["-D", "--defined-only"])
        .arg(&lib_path)
        .output();
    if let Ok(out) = nm_out {
        if out.status.success() {
            let text = String::from_utf8_lossy(&out.stdout);
            let exported: std::collections::HashSet<&str> = text
                .lines()
                .filter_map(|l| {
                    let mut parts = l.split_whitespace();
                    let _addr = parts.next()?;
                    let kind = parts.next()?;
                    let name = parts.next()?;
                    if kind == "T" {
                        Some(name)
                    } else {
                        None
                    }
                })
                .collect();
            for &sym in REQUIRED_LIVE_EXPORTS {
                assert!(
                    exported.contains(sym),
                    "live {DEFAULT_AWZEAL_LIB_PATH} missing expected export {sym}"
                );
            }
            if exported.contains("q4_unified_abi") {
                for &sym in UNIFIED_WRAPPER_EXPORTS {
                    assert!(
                        exported.contains(sym),
                        "live unified {DEFAULT_AWZEAL_LIB_PATH} missing expected export {sym}"
                    );
                }
            }
        }
    }

    // Attempt live dlopen (succeeds inside cuda12.9 container; on CentOS 9 host without CUDA/GLIBC_2.38,
    // verify the exact dynamic loader reason cleanly — native dlopen is also exercised below via stub .so).
    let lib = match AwzealLib::load(DEFAULT_AWZEAL_LIB_PATH) {
        Ok(l) => l,
        Err(ZealError::Library(msg))
            if msg.contains("libcublas.so.12") || msg.contains("GLIBC_2.38") =>
        {
            eprintln!(
                "[zeal-ffi] note: host lacks CUDA 12 / GLIBC_2.38 ({msg}); verified {} ELF exports directly",
                REQUIRED_LIVE_EXPORTS.len()
            );
            return;
        }
        Err(e) => panic!("unexpected dlopen error for {DEFAULT_AWZEAL_LIB_PATH}: {e}"),
    };

    // Verify core subsystem symbols present in live .so
    assert!(lib.q4_destroy_v2.is_some());
    assert!(lib.q4_kv_format.is_some());
    assert!(lib.q4_kv_page_bytes.is_some());
    assert!(lib.q4_set_n_experts.is_some());
    assert!(lib.q4_get_n_experts.is_some());
    assert!(lib.q4_pkv_enabled.is_some());
    assert!(lib.q4_pkv_lookup.is_some());
    assert!(lib.q4_pkv_insert.is_some());
    assert!(lib.q4_pkv_restore.is_some());
    assert!(lib.q4_pkv_fork.is_some());
    assert!(lib.q4_pkv_evict.is_some());
    assert!(lib.q4_pkv_stats.is_some());
    assert!(lib.q4_df2_init.is_some());
    assert!(lib.q4_df2_set_cap_layers.is_some());
    assert!(lib.q4_df2_load_tensor.is_some());
    assert!(lib.q4_df2_finalize.is_some());
    assert!(lib.q4_df2_is_ready.is_some());
    assert!(lib.q4_df2_propose.is_some());
    assert!(lib.q4_df2_free.is_some());
    assert!(lib.q4_mtp_init.is_some());
    assert!(lib.q4_mmproj_load.is_some());
    assert!(lib.q4_mmproj_encode_rgb.is_some());
    assert!(lib.q4_prefill_mm_chunk.is_some());
    assert_eq!(lib.dynexp_abi(), Some(1));

    // Unified wrapper checks (only when the loaded .so includes awzeal_spec.cuh / unified wrapper)
    if lib.q4_unified_abi.is_some() {
        assert!(lib.q4_unified_features.is_some());
        assert!(lib.q4_spec_init.is_some());
        assert!(lib.q4_spec_verify.is_some());
        assert!(lib.q4_spec_commit.is_some());
        assert!(lib.q4_spec_step.is_some());
        assert!(lib.q4_spec_stats.is_some());
        assert!(lib.q4_spec_free.is_some());
        assert!(lib.q4_sam_create.is_some());
        assert!(lib.q4_sam_append.is_some());
        assert!(lib.q4_sam_propose.is_some());
        assert!(lib.q4_sam_load_idioms.is_some());
        assert!(lib.q4_sam_free.is_some());

        assert_eq!(lib.unified_abi(), Some(1));
        assert_eq!(lib.lb2_v3_abi(), Some(3));
        let feats = lib.compile_time_features();
        assert!(feats.unified);
        assert!(feats.spec_api);
        assert!(feats.det_topk);
        assert!(feats.prefill_race_fix);
        assert!(feats.pkv_cow_write_guard);
        assert!(feats.mmproj_api);

        let state_floats = lib.spec_state_floats().expect("q4_spec_state_floats");
        assert!(state_floats > 1_000_000, "unexpected state_floats={state_floats}");

        // Live CPU-only Suffix Automaton roundtrip (`q4_sam_*`) — zero VRAM!
        let mut sam = lib.create_sam(512).expect("q4_sam_create");
        let seq = [10, 20, 30, 40, 50, 60, 10, 20, 30];
        sam.append(&seq).expect("q4_sam_append");
        assert_eq!(sam.n_seen(), seq.len());
        let (draft, meta) = sam.propose(4, 2, -1.0).expect("q4_sam_propose");
        // Continuation after index 2 (`30`) in `seq` is `[40, 50, 60, 10]`
        assert_eq!(draft, vec![40, 50, 60, 10]);
        assert_eq!(meta.match_len, 3);
        assert_eq!(meta.source, 1);

        // Idiom fallback test
        sam.reset();
        sam.load_idioms(&[vec![100, 101, 102, 103, 104, 105, 106]])
            .expect("q4_sam_load_idioms");
        sam.append(&[100, 101, 102, 103]).expect("append idiom prefix");
        let (idraft, imeta) = sam.propose(4, 2, -1.0).expect("idiom propose");
        assert!(!idraft.is_empty());
        assert_eq!(idraft[0], 104);
        assert_eq!(imeta.source, 2);
    }
}

#[test]
fn test_awzeal_lib_dlopen_abi_roundtrip_via_host_stub_so() {
    // Compile a tiny pure-C ABI stub .so on the host so `AwzealLib::load` + C calling convention
    // is always exercised natively even on hosts without CUDA 12 / GLIBC_2.38.
    let pid = std::process::id();
    let c_path = std::env::temp_dir().join(format!("zeal_ffi_abi_stub_{pid}.c"));
    let so_path = std::env::temp_dir().join(format!("zeal_ffi_abi_stub_{pid}.so"));
    let stub_c = r#"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { int max_ctx; int n_slots; int max_pages; int kv_quant; int moe_top_k; int moe_eq4; int def_top_k; int def_eq4; } StubEng;
void *q4_create_v2(int max_ctx, int n_slots, int max_pages, int kv_quant, float eps, float rope_base) {
    (void)eps; (void)rope_base;
    StubEng *e = (StubEng *)calloc(1, sizeof(StubEng));
    e->max_ctx = max_ctx; e->n_slots = n_slots; e->max_pages = max_pages; e->kv_quant = kv_quant;
    e->moe_top_k = 8; e->moe_eq4 = 0; e->def_top_k = 8; e->def_eq4 = 0;
    return e;
}
void q4_destroy_v2(void *h) { free(h); }
int q4_load_global(void *h, const char *n, const void *p, size_t nb, int t) { (void)h;(void)n;(void)p;(void)nb;(void)t; return 0; }
int q4_load_layer_tensor(void *h, int il, const char *s, const void *p, size_t nb, int t, int kh) { (void)h;(void)il;(void)s;(void)p;(void)nb;(void)t;(void)kh; return 0; }
int q4_capture_graph(void *h) { (void)h; return 0; }
int32_t q4_prefill_chunk(void *h, int slot, const int32_t *toks, int sp, int nt, const void *ple, const int32_t *pr, int cl) {
    (void)h;(void)slot;(void)sp;(void)ple;(void)pr;
    return cl ? (toks[nt - 1] + 1) : -1;
}
int q4_batch_decode(void *h, int B, const int32_t *sl, const int32_t *tk, const int32_t *pos, const void *ple, const int32_t *pr, int32_t *og, float *ol) {
    (void)h;(void)sl;(void)pos;(void)ple;(void)pr;(void)ol;
    for (int i = 0; i < B; i++) og[i] = tk[i] + 2;
    return 0;
}
int q4_batch_decode_sampled(void *h, int B, const int32_t *sl, const int32_t *tk, const int32_t *pos, const void *ple, const int32_t *pr, const float *t, const float *tp, const uint64_t *sd, int32_t *ot) {
    (void)h;(void)sl;(void)pos;(void)ple;(void)pr;(void)t;(void)tp;(void)sd;
    for (int i = 0; i < B; i++) ot[i] = tk[i] + 3;
    return 0;
}
int32_t q4_sample_last_gpu(void *h, float t, float tp, uint64_t sd) { (void)h;(void)t;(void)tp;(void)sd; return 77; }
void q4_slot_reset(void *h, int slot) { (void)h;(void)slot; }
void q4_get_kv_stats(void *h, int *u, int *tot) { StubEng *e = (StubEng *)h; *u = 3; *tot = e->max_pages; }
void q4_get_vram(size_t *f, size_t *t) { *f = 16ULL << 30; *t = 32ULL << 30; }
void q4_get_logits(void *h, float *out) { (void)h; out[0] = 1.25f; }
int q4_unified_abi(void) { return 1; }
int q4_unified_features(void *h) { (void)h; return 1 | 2 | 4 | 8 | 16 | 32 | 64 | 4096; }
int q4_kv_format(void *h) { return ((StubEng *)h)->kv_quant; }
size_t q4_kv_page_bytes(void *h) { (void)h; return 205 * 1024; }
int q4_moe_routing_abi(void) { return 1; }
int q4_set_moe_routing(void *h, int top_k, int eq4) {
    StubEng *e = (StubEng *)h;
    if (!e) return -1;
    if (top_k < 1 || top_k > 16) return -2;
    if (eq4 != 0 && eq4 != 1) return -3;
    e->moe_top_k = top_k; e->moe_eq4 = eq4;
    return 0;
}
int q4_get_moe_routing(void *h, int *tk, int *eq4) {
    StubEng *e = (StubEng *)h;
    if (!e) return -1;
    if (tk) *tk = e->moe_top_k;
    if (eq4) *eq4 = e->moe_eq4;
    return 0;
}
int q4_get_default_moe_routing(void *h, int *tk, int *eq4) {
    StubEng *e = (StubEng *)h;
    if (!e) return -1;
    if (tk) *tk = e->def_top_k;
    if (eq4) *eq4 = e->def_eq4;
    return 0;
}
int q4_reset_moe_routing(void *h) {
    StubEng *e = (StubEng *)h;
    if (!e) return -1;
    e->moe_top_k = e->def_top_k; e->moe_eq4 = e->def_eq4;
    return 0;
}
int q4_abi_version(void) { return 2; }
"#;
    std::fs::write(&c_path, stub_c).expect("write stub c");
    let st = Command::new("gcc")
        .args(["-O2", "-shared", "-fPIC", "-o"])
        .arg(&so_path)
        .arg(&c_path)
        .status()
        .expect("run gcc for ABI stub");
    assert!(st.success(), "gcc failed compiling ABI stub");

    let lib = AwzealLib::load(&so_path).expect("AwzealLib::load stub .so");
    assert_eq!(lib.unified_abi(), Some(1));
    assert_eq!(lib.vram_info(), (16usize << 30, 32usize << 30));
    let feats = lib.compile_time_features();
    assert!(feats.unified && feats.moe_coalesced && feats.prefix_kv && feats.spec_api && feats.mmproj_api);

    let handle = unsafe { (lib.q4_create_v2)(4096, 4, 128, 1, 1e-6, 1e7) };
    assert!(!handle.is_null());
    let mut used = 0;
    let mut total = 0;
    unsafe { (lib.q4_get_kv_stats)(handle, &mut used, &mut total) };
    assert_eq!((used, total), (3, 128));
    let toks = [10i32, 20];
    let ple = [0i32; 32];
    let next = unsafe {
        (lib.q4_prefill_chunk)(handle, 0, toks.as_ptr(), 0, 2, std::ptr::null(), ple.as_ptr(), 1)
    };
    assert_eq!(next, 21);
    let slots = [0i32, 1];
    let pos = [2i32, 2];
    let mut out = [0i32; 2];
    let rc = unsafe {
        (lib.q4_batch_decode)(
            handle,
            2,
            slots.as_ptr(),
            toks.as_ptr(),
            pos.as_ptr(),
            std::ptr::null(),
            ple.as_ptr(),
            out.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    assert_eq!(rc, 0);
    assert_eq!(out, [12, 22]);

    // Verify per-request MoE routing C ABI symbols + bounds checks
    assert_eq!(lib.moe_routing_abi(), Some(1));
    let f_set = lib.q4_set_moe_routing.expect("q4_set_moe_routing");
    let f_get = lib.q4_get_moe_routing.expect("q4_get_moe_routing");
    let f_def = lib.q4_get_default_moe_routing.expect("q4_get_default_moe_routing");
    let f_rst = lib.q4_reset_moe_routing.expect("q4_reset_moe_routing");
    let (mut tk, mut eq4) = (0, 0);
    assert_eq!(unsafe { f_def(handle, &mut tk, &mut eq4) }, 0);
    assert_eq!((tk, eq4), (8, 0));
    assert_eq!(unsafe { f_set(handle, 16, 1) }, 0);
    assert_eq!(unsafe { f_get(handle, &mut tk, &mut eq4) }, 0);
    assert_eq!((tk, eq4), (16, 1));
    assert_eq!(unsafe { f_set(handle, 0, 0) }, -2);
    assert_eq!(unsafe { f_set(handle, 17, 1) }, -2);
    assert_eq!(unsafe { f_set(handle, 8, 2) }, -3);
    assert_eq!(unsafe { f_rst(handle) }, 0);
    assert_eq!(unsafe { f_get(handle, &mut tk, &mut eq4) }, 0);
    assert_eq!((tk, eq4), (8, 0));

    unsafe { (lib.q4_destroy_v2.unwrap())(handle) };

    let _ = std::fs::remove_file(&c_path);
    let _ = std::fs::remove_file(&so_path);
}

#[test]
fn test_dlopen_ple_cache_lib_and_temp_file_remap() {
    let ple_path = resolve_lib_path(
        "AWZEAL_PLE_CACHE_LIB",
        "libawzeal_ple_cache.so",
        DEFAULT_PLE_CACHE_LIB_PATH,
    )
    .expect("missing libawzeal_ple_cache.so (run `make build/libawzeal_ple_cache.so`)");
    let ple_lib = PleCacheLib::load(&ple_path).expect("dlopen ple_cache");

    // Create tiny synthetic PLE file (128 rows x 88 bytes = 11,264 B) to exercise C SSD-LRU & mmap
    let tmp_path = std::env::temp_dir().join(format!(
        "zeal_ffi_ple_test_{}.bin",
        std::process::id()
    ));
    let n_rows = 128usize;
    let row_bytes = 88usize;
    let mut payload = vec![0u8; n_rows * row_bytes];
    for r in 0..n_rows {
        for j in 0..row_bytes {
            payload[r * row_bytes + j] = ((r * 31 + j * 7) & 0xFF) as u8;
        }
    }
    {
        let mut f = std::fs::File::create(&tmp_path).expect("create temp ple file");
        f.write_all(&payload).expect("write temp ple file");
    }

    let f = std::fs::File::open(&tmp_path).expect("open temp ple file");
    let cache = PleCacheHandle::create(
        ple_lib.clone(),
        f.as_raw_fd(),
        true,
        0,
        payload.len() as u64,
        row_bytes as u32,
        4 * 1024 * 1024,
        16,
        0,
    )
    .expect("ple_cache_create");

    let raw_ids = [5i32, 17, 127, 5, 0, 17];
    let mut slots = [0i32; 6];
    cache.remap(&raw_ids, &mut slots).expect("ple_cache_remap");
    assert_eq!(slots[0], slots[3], "duplicate row id must hit same cache slot");
    assert_eq!(slots[1], slots[5], "duplicate row id must hit same cache slot");

    // Verify exact 88-byte payloads landed in cache buffer
    for (&rid, &slot) in raw_ids.iter().zip(slots.iter()) {
        let cached_slice = unsafe {
            std::slice::from_raw_parts(
                (cache.data_ptr() as *const u8).add((slot as usize) * row_bytes),
                row_bytes,
            )
        };
        let expected = &payload[(rid as usize) * row_bytes..(rid as usize + 1) * row_bytes];
        assert_eq!(cached_slice, expected);
    }

    let st = cache.stats();
    assert_eq!(st.misses, 4);
    assert_eq!(st.hits, 2);

    // Also test C mmap helper
    let mm = PleMmapHandle::open(ple_lib, f.as_raw_fd(), 0, payload.len() as u64)
        .expect("ple_mmap_open");
    let mm_slice = unsafe { std::slice::from_raw_parts(mm.data_ptr() as *const u8, payload.len()) };
    assert_eq!(mm_slice, payload.as_slice());

    drop(mm);
    drop(cache);
    drop(f);
    let _ = std::fs::remove_file(&tmp_path);
}

// ---------------------------------------------------------------------------
// 2. Real GGUF v3 + SafeTensors mmap parser tests (read-only, zero GPU)
// ---------------------------------------------------------------------------

#[test]
fn test_real_gguf_v3_and_dflash2_safetensors_mmap() {
    if !Path::new(REAL_GGUF).is_file() || !Path::new(REAL_DFLASH2).is_file() {
        eprintln!(
            "[zeal-ffi] note: {REAL_GGUF} or {REAL_DFLASH2} not present on host; skipping real-GGUF mmap test"
        );
        return;
    }
    let gguf = GgufFile::open(REAL_GGUF).expect("open real GGUF v3");
    assert_eq!(gguf.version(), 3);
    assert_eq!(gguf.get_str("general.architecture"), Some("qwen4exp"));
    assert_eq!(gguf.data_offset(), 11_005_312);
    assert_eq!(gguf.tensors().len(), 882);
    assert_eq!(gguf.expert_count(256), 256);
    assert_eq!(gguf.file_size(), 23_550_832_512);

    // Check PLE tensor descriptor & aligned mmap pointer (do NOT touch full 13.11 GiB!)
    let ple_t = gguf
        .tensor("per_layer_token_embd.weight")
        .expect("PLE tensor");
    assert_eq!(ple_t.dims, vec![128, 160_003_584]);
    assert_eq!(ple_t.ggml_type, 6); // Q5_0
    assert_eq!(ple_t.nbytes, 14_080_315_392);
    let ple_ptr = gguf.tensor_ptr(ple_t).expect("PLE ptr");
    assert!(!ple_ptr.is_null());
    assert_eq!((gguf.tensor_file_offset(ple_t)) % gguf.alignment(), 0);

    // Verify PTQ1_0 and standard GGML block sizes
    assert_eq!(ggml_block_size(143).unwrap(), (128, 28));
    assert_eq!(ggml_block_size(150).unwrap(), (1, 1));
    assert_eq!(ggml_block_size(6).unwrap(), (32, 22));

    // Verify small global tensor via both zero-copy mmap and pread
    let norm_t = gguf.tensor("output_hc_norm.weight").expect("norm tensor");
    let mmap_bytes = gguf.tensor_bytes(norm_t).expect("mmap bytes");
    let mut pread_buf = Vec::new();
    gguf.pread_tensor(norm_t, &mut pread_buf).expect("pread");
    assert_eq!(mmap_bytes, pread_buf.as_slice());

    // Real DFlash2 SafeTensors mmap parse
    let st = SafeTensorsFile::open(REAL_DFLASH2).expect("open real DFlash2 safetensors");
    assert_eq!(st.file_size(), 790_326_352);
    assert_eq!(st.tensors().len(), 81); // 82 keys minus __metadata__
    assert_eq!(st.metadata().get("format").map(String::as_str), Some("pt"));
    let fc = st.tensor("fc.weight").expect("fc.weight");
    assert_eq!(fc.dtype, "BF16");
    assert_eq!(fc.shape, vec![2048, 10240]);
    assert_eq!(fc.nbytes, 2048 * 10240 * 2);
    assert!(!st.tensor_ptr(fc).expect("fc ptr").is_null());

    // Verify tensors are sorted ascending by data offset
    for w in st.tensors().windows(2) {
        assert!(w[0].start <= w[1].start);
    }
}

#[test]
fn test_synthetic_gguf_v2_parsing() {
    // Build a minimal valid GGUF v2 file in /tmp to prove v2 support alongside real v3
    let tmp_path = std::env::temp_dir().join(format!(
        "zeal_ffi_v2_test_{}.gguf",
        std::process::id()
    ));
    let mut data = Vec::new();
    data.extend_from_slice(b"GGUF");
    data.extend_from_slice(&2u32.to_le_bytes()); // v2
    data.extend_from_slice(&1u64.to_le_bytes()); // 1 tensor
    data.extend_from_slice(&1u64.to_le_bytes()); // 1 kv
    // KV: general.architecture = "qwen4exp"
    let k = b"general.architecture";
    data.extend_from_slice(&(k.len() as u64).to_le_bytes());
    data.extend_from_slice(k);
    data.extend_from_slice(&8u32.to_le_bytes()); // STRING
    let v = b"qwen4exp";
    data.extend_from_slice(&(v.len() as u64).to_le_bytes());
    data.extend_from_slice(v);
    // Tensor: "t0", dims=[4], F32 (0), offset=0
    let tn = b"t0";
    data.extend_from_slice(&(tn.len() as u64).to_le_bytes());
    data.extend_from_slice(tn);
    data.extend_from_slice(&1u32.to_le_bytes());
    data.extend_from_slice(&4u64.to_le_bytes());
    data.extend_from_slice(&0u32.to_le_bytes()); // F32
    data.extend_from_slice(&0u64.to_le_bytes()); // offset 0
    // Pad to 32-byte alignment
    while data.len() % 32 != 0 {
        data.push(0);
    }
    for x in [1.5f32, -2.25, 3.0, 4.5] {
        data.extend_from_slice(&x.to_le_bytes());
    }
    std::fs::write(&tmp_path, &data).expect("write v2 gguf");

    let gguf = GgufFile::open(&tmp_path).expect("parse v2 gguf");
    assert_eq!(gguf.version(), 2);
    assert_eq!(gguf.get_str("general.architecture"), Some("qwen4exp"));
    let t0 = gguf.tensor("t0").expect("t0");
    assert_eq!(t0.nbytes, 16);
    let raw = gguf.tensor_bytes(t0).expect("t0 bytes");
    let floats: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect();
    assert_eq!(floats, vec![1.5, -2.25, 3.0, 4.5]);
    let _ = std::fs::remove_file(&tmp_path);
}

// ---------------------------------------------------------------------------
// 3. Token-for-token parity against Python `awzeal_qwen4_engine.py` on real GGUF!
// ---------------------------------------------------------------------------

#[test]
fn test_python_parity_encode_decode_chatml_and_ple_on_real_gguf() {
    if !Path::new(REAL_GGUF).is_file() {
        eprintln!(
            "[zeal-ffi] note: {REAL_GGUF} not present on host; skipping real-GGUF Python parity test"
        );
        return;
    }
    let gguf = GgufFile::open(REAL_GGUF).expect("open real GGUF");
    let tok = Qwen4Tokenizer::from_gguf(&gguf).expect("load Qwen4Tokenizer");
    let ple = PleHasher::from_gguf(&gguf).expect("load PleHasher");

    assert_eq!(tok.vocab_size(), 248_320);
    assert_eq!(tok.eos_id(), 248_046);
    assert_eq!(ple.n_heads(), 16);
    assert_eq!(ple.ngram_size(), 3);
    assert_eq!(ple.eos_token_id(), 248_044);

    let test_strings: Vec<&str> = vec![
        "",
        "Hello, world!",
        "What is 17 * 23 + 41? Reply with the single integer only.",
        "I'm don't you're we've they'll he'd IT'S CAN'T YOU'RE 's 't",
        "   leading spaces\tand\t\ttabs   \n\n  multiple   spaces  \r\nCRLF\n",
        "a,b;c:d.e!f?g/h\\i|j@k#l$m%n^o&p*q(r)s-t_u+v=w[x]{y}<z>",
        "1 12 123 1234 1234567890 3.1415926535 0xDEADBEEF",
        "Write a concise Python function `merge_intervals(intervals)` that merges overlapping intervals.\n```python\ndef merge_intervals(intervals):\n    return sorted(intervals)\n```\n",
        "<|im_start|>system\nYou are Aither.<|im_end|>\n<|im_start|>user\nExplain CUDA graphs.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
        "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>Describe this image.",
        "Unicode mix: 日本語テスト 中文测试 한국어 Кириллица العربية 🚀🔥🤖✨ café naïve résumé",
        "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"San Francisco\", \"unit\": \"celsius\"}}",
        " 's  !  ?   \n  \n   foo   bar   ",
        "a\n\n\nb   \n  c\r\n\r\nd",
        "<think>Let's think step-by-step: 17*23=391, 391+41=432.</think>\n432",
        "<tool_call>\n{\"name\": \"search\", \"arguments\": {\"q\": \"AitherZeal\"}}\n</tool_call>",
    ];

    // Also test ChatML formatting parity (plain, thinking, tools, tool response, assistant tool_calls)
    let msgs_basic = vec![
        ChatMessage::text("system", "You are Aither, a sovereign AI assistant."),
        ChatMessage::text("user", "What is 17 * 23 + 41?"),
    ];
    let tools_def = vec![json!({
        "function": {
            "description": "Get weather for a city",
            "name": "get_weather",
            "parameters": {
                "properties": {
                    "city": {"type": "string"}
                },
                "required": ["city"],
                "type": "object"
            }
        },
        "type": "function"
    })];
    let msgs_with_tools = vec![
        ChatMessage::text("user", "Weather in Tokyo?"),
        ChatMessage {
            role: "assistant".into(),
            content: Some(json!("")),
            reasoning_content: None,
            tool_calls: Some(vec![json!({
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"city\": \"Tokyo\"}"
                }
            })]),
            images: None,
        },
        ChatMessage::text("tool", "{\"temp_c\": 21}"),
    ];
    let msgs_with_reasoning_tools = vec![
        ChatMessage::text("user", "Weather in Tokyo?"),
        ChatMessage {
            role: "assistant".into(),
            content: Some(json!("")),
            reasoning_content: Some("Need to call get_weather for Tokyo.".into()),
            tool_calls: Some(vec![json!({
                "id": "call_1",
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "arguments": "{\"city\": \"Tokyo\"}"
                }
            })]),
            images: None,
        },
        ChatMessage::text("tool", "{\"temp_c\": 21}"),
    ];

    let fmt_no_think =
        format_qwen4_messages(&msgs_basic, false, None, false).expect("format no think");
    let fmt_think = format_qwen4_messages(&msgs_basic, true, None, false).expect("format think");
    let fmt_tools = format_qwen4_messages(&msgs_with_tools, false, Some(&tools_def), false)
        .expect("format tools");
    let fmt_reasoning_tools = format_qwen4_messages(
        &msgs_with_reasoning_tools,
        true,
        Some(&tools_def),
        false,
    )
    .expect("format reasoning tools");

    let mut all_inputs: Vec<String> = test_strings.iter().map(|s| (*s).to_string()).collect();
    all_inputs.push(fmt_no_think.clone());
    all_inputs.push(fmt_think.clone());
    all_inputs.push(fmt_tools.clone());
    all_inputs.push(fmt_reasoning_tools.clone());

    // PLE test sequences including EOS-cut boundaries (248044)
    let ple_seqs: Vec<Vec<i32>> = vec![
        vec![9707],
        vec![9707, 11, 1879],
        vec![248045, 872, 198, 3838, 374, 220, 16, 22],
        vec![100, 248044, 200, 300, 400],       // EOS in middle triggers cut!
        vec![248044, 248044, 42, 43, 248044, 1], // Repeated EOS
        tok.encode(&fmt_tools),
    ];

    let py_req = json!({
        "gguf": REAL_GGUF,
        "strings": all_inputs,
        "ple_seqs": ple_seqs,
        "msgs_basic": msgs_basic,
        "msgs_with_tools": msgs_with_tools,
        "msgs_with_reasoning_tools": msgs_with_reasoning_tools,
        "tools_def": tools_def,
    });

    let py_script = r#"
import json, sys
sys.path.insert(0, "/opt/awzeal")
from awzeal_qwen4_engine import parse_gguf, Qwen4Tokenizer, format_qwen4_messages

req = json.loads(sys.stdin.read())
meta, _, _ = parse_gguf(req["gguf"])
tok = Qwen4Tokenizer(
    meta["tokenizer.ggml.tokens"],
    meta["tokenizer.ggml.merges"],
    meta.get("tokenizer.ggml.token_type"),
)
ple_eos = int(meta["qwen4exp.ple.eos_token_id"])
ple_ngram = int(meta["qwen4exp.ple.ngram_size"])
ple_per_gram = int(meta["qwen4exp.ple.heads_per_ngram"])
ple_mults = tuple(int(x) for x in meta["qwen4exp.ple.layer_multipliers"])
ple_offsets = tuple(int(x) for x in meta["qwen4exp.ple.head_offsets"])
ple_vocabs = tuple(int(x) for x in meta["qwen4exp.ple.head_vocab_sizes"])
MASK64 = (1 << 64) - 1

def ple_rows_for_step(hist):
    hlen = len(hist)
    ctx = [hist[-1]]
    cut = False
    for s in range(1, ple_ngram):
        idx = hlen - 1 - s
        t = -1 if (cut or idx < 0) else hist[idx]
        cut = cut or (t < 0) or (t == ple_eos)
        ctx.append(ple_eos if cut else t)
    rows = [0] * len(ple_offsets)
    m0 = (ctx[0] * ple_mults[0]) & MASK64
    for n in range(2, ple_ngram + 1):
        mixed = m0
        for j in range(1, n):
            mixed ^= (ctx[j] * ple_mults[j]) & MASK64
        base = (n - 2) * ple_per_gram
        for g in range(ple_per_gram):
            hi = base + g
            rows[hi] = int((mixed % ple_vocabs[hi]) + ple_offsets[hi])
    return rows

def ple_rows_for_slice(hist_prefix, new_ids):
    out = []
    win = list(hist_prefix[-(ple_ngram - 1):]) if ple_ngram > 1 else []
    for tid in new_ids:
        win.append(tid)
        if len(win) > ple_ngram:
            del win[0]
        wlen = len(win)
        ctx = [win[-1]]
        cut = False
        for s in range(1, ple_ngram):
            idx = wlen - 1 - s
            t = -1 if (cut or idx < 0) else win[idx]
            cut = cut or (t < 0) or (t == ple_eos)
            ctx.append(ple_eos if cut else t)
        m0 = (ctx[0] * ple_mults[0]) & MASK64
        for n in range(2, ple_ngram + 1):
            mixed = m0
            for j in range(1, n):
                mixed ^= (ctx[j] * ple_mults[j]) & MASK64
            base = (n - 2) * ple_per_gram
            for g in range(ple_per_gram):
                hi = base + g
                out.append(int((mixed % ple_vocabs[hi]) + ple_offsets[hi]))
    return out

encoded = []
decoded = []
for s in req["strings"]:
    ids = tok.encode(s)
    encoded.append(ids)
    decoded.append(tok.decode(ids))

ple_steps = [ple_rows_for_step(seq) for seq in req["ple_seqs"]]
ple_slices = [ple_rows_for_slice([], seq) for seq in req["ple_seqs"]]
ple_split = ple_rows_for_slice(req["ple_seqs"][-1][:10], req["ple_seqs"][-1][10:])

out = {
    "encoded": encoded,
    "decoded": decoded,
    "ple_steps": ple_steps,
    "ple_slices": ple_slices,
    "ple_split": ple_split,
    "fmt_no_think": format_qwen4_messages(req["msgs_basic"], enable_thinking=False),
    "fmt_think": format_qwen4_messages(req["msgs_basic"], enable_thinking=True),
    "fmt_tools": format_qwen4_messages(req["msgs_with_tools"], enable_thinking=False, tools=req["tools_def"]),
    "fmt_reasoning_tools": format_qwen4_messages(req["msgs_with_reasoning_tools"], enable_thinking=True, tools=req["tools_def"]),
}
print(json.dumps(out))
"#;

    let mut child = Command::new("python3")
        .arg("-c")
        .arg(py_script)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .expect("spawn python3 parity oracle");
    child
        .stdin
        .as_mut()
        .unwrap()
        .write_all(py_req.to_string().as_bytes())
        .expect("write stdin");
    let output = child.wait_with_output().expect("wait python3");
    assert!(
        output.status.success(),
        "python3 parity oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let py_res: serde_json::Value =
        serde_json::from_slice(&output.stdout).expect("parse python3 parity output");

    // 1. Exact ChatML formatting parity
    assert_eq!(fmt_no_think, py_res["fmt_no_think"].as_str().unwrap());
    assert_eq!(fmt_think, py_res["fmt_think"].as_str().unwrap());
    assert_eq!(fmt_tools, py_res["fmt_tools"].as_str().unwrap());
    assert_eq!(
        fmt_reasoning_tools,
        py_res["fmt_reasoning_tools"].as_str().unwrap()
    );

    // 2. Exact token-for-token encode(), decode(), and incremental StreamDecoder parity
    let py_encoded = py_res["encoded"].as_array().unwrap();
    let py_decoded = py_res["decoded"].as_array().unwrap();
    for (idx, text) in all_inputs.iter().enumerate() {
        let rust_ids = tok.encode(text);
        let expected_ids: Vec<i32> = py_encoded[idx]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(
            rust_ids, expected_ids,
            "encode() mismatch on sample #{idx}: {text:?}"
        );

        let rust_dec = tok.decode(&rust_ids);
        let expected_dec = py_decoded[idx].as_str().unwrap();
        assert_eq!(
            rust_dec, expected_dec,
            "decode() mismatch on sample #{idx}: {text:?}"
        );

        // Incremental StreamDecoder token-by-token must match batch decode() bit-for-bit!
        let mut sdec = tok.stream_decoder();
        let mut inc_out = String::new();
        for &tid in &rust_ids {
            inc_out.push_str(&sdec.push_token(tid));
        }
        inc_out.push_str(&sdec.finish());
        assert_eq!(
            inc_out, rust_dec,
            "StreamDecoder mismatch on sample #{idx}: {text:?}"
        );
    }

    // 3. Exact PLE row parity (ple_rows_for_step, ple_rows_for_slice, and chunked split)
    let py_ple_steps = py_res["ple_steps"].as_array().unwrap();
    let py_ple_slices = py_res["ple_slices"].as_array().unwrap();
    for (idx, seq) in ple_seqs.iter().enumerate() {
        let rust_step = ple.ple_rows_for_step(seq);
        let expected_step: Vec<i32> = py_ple_steps[idx]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(rust_step, expected_step, "ple_rows_for_step mismatch #{idx}");

        let rust_slice = ple.ple_rows_for_slice(&[], seq);
        let expected_slice: Vec<i32> = py_ple_slices[idx]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap() as i32)
            .collect();
        assert_eq!(
            rust_slice, expected_slice,
            "ple_rows_for_slice mismatch #{idx}"
        );
    }

    let last_seq = ple_seqs.last().unwrap();
    let rust_split = ple.ple_rows_for_slice(&last_seq[..10], &last_seq[10..]);
    let expected_split: Vec<i32> = py_res["ple_split"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap() as i32)
        .collect();
    assert_eq!(rust_split, expected_split, "chunked ple_rows_for_slice mismatch");

    // 4. Verify encode_default_idioms succeeds and produces valid sequences
    let idioms = tok.encode_default_idioms();
    assert!(idioms.len() >= 15);
    assert!(idioms.iter().all(|s| s.len() >= 4));
}

// ---------------------------------------------------------------------------
// 4. Streaming `<think>` + `<tool_call>` parser, UTF-8 incremental, and vision checks
// ---------------------------------------------------------------------------

#[test]
fn test_extract_and_streaming_think_and_tool_calls() {
    // Prompt-opened `<think>` followed by reasoning, `</think>`, content, and two tool calls
    let full = "step 1: check city\nstep 2: call tool</think>\nCalling tools now.\n\
                <tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Boston\"}}\n</tool_call>\n\
                <tool_call>\n{\"name\": \"get_time\", \"arguments\": \"EST\"}\n</tool_call>";

    let ext = extract_reasoning_and_tool_calls(full, true);
    assert_eq!(ext.reasoning, "step 1: check city\nstep 2: call tool");
    assert_eq!(ext.content, "Calling tools now.");
    assert_eq!(ext.tool_calls.len(), 2);
    assert_eq!(ext.tool_calls[0].function.name, "get_weather");
    assert_eq!(ext.tool_calls[0].function.arguments, "{\"city\": \"Boston\"}");
    assert_eq!(ext.tool_calls[1].function.name, "get_time");
    assert_eq!(ext.tool_calls[1].function.arguments, "EST");
    assert!(ext.tool_calls[0].id.starts_with("call_"));

    // Verify StreamingOutputParser across chunk sizes 1, 2, 3, 5, 13 (splits every tag boundary!)
    for chunk_sz in [1usize, 2, 3, 5, 13] {
        let mut parser = StreamingOutputParser::new(true, true);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();

        let bytes = full.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let end = (i + chunk_sz).min(bytes.len());
            let piece = std::str::from_utf8(&bytes[i..end]).unwrap();
            for ev in parser.push(piece) {
                match ev {
                    StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                    StreamEvent::Content(c) => content.push_str(&c),
                    StreamEvent::ToolCall(tc) => calls.push(tc),
                }
            }
            i = end;
        }
        for ev in parser.finish() {
            match ev {
                StreamEvent::Reasoning(r) => reasoning.push_str(&r),
                StreamEvent::Content(c) => content.push_str(&c),
                StreamEvent::ToolCall(tc) => calls.push(tc),
            }
        }
        assert_eq!(reasoning.trim(), ext.reasoning, "chunk_sz={chunk_sz}");
        assert_eq!(content.trim(), ext.content, "chunk_sz={chunk_sz}");
        assert_eq!(calls.len(), 2, "chunk_sz={chunk_sz}");
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[1].function.name, "get_time");
    }

    // Invalid JSON inside `<tool_call>` falls back to raw content cleanly
    let bad_tc = "hi <tool_call>not json</tool_call> bye";
    let ext_bad = extract_reasoning_and_tool_calls(bad_tc, true);
    assert!(ext_bad.tool_calls.is_empty());
    assert_eq!(ext_bad.content, bad_tc);

    // Explicit `<think>...</think>` inside non-prompt-opened stream
    let explicit = "<think>abc</think>def";
    let ext_exp = extract_reasoning_and_tool_calls(explicit, false);
    assert_eq!(ext_exp.reasoning, "abc");
    assert_eq!(ext_exp.content, "def");
}

#[test]
fn test_incremental_utf8_split_emoji_and_vision_gate() {
    // 4-byte emoji 🚀 = F0 9F 9A 80 fed 1 byte at a time
    let emoji_bytes = "🚀".as_bytes();
    let mut dec = IncrementalUtf8Decoder::new();
    assert_eq!(dec.push_bytes(&emoji_bytes[0..1]), "");
    assert_eq!(dec.push_bytes(&emoji_bytes[1..2]), "");
    assert_eq!(dec.push_bytes(&emoji_bytes[2..3]), "");
    assert_eq!(dec.push_bytes(&emoji_bytes[3..4]), "🚀");
    assert_eq!(dec.finish(), "");

    // Truncated trailing byte sequence becomes U+FFFD on finish()
    assert_eq!(dec.push_bytes(&[0xF0, 0x9F]), "");
    assert_eq!(dec.finish(), "\u{FFFD}");

    // Vision gate fails closed when allow_vision == false
    let vision_msg = ChatMessage {
        role: "user".into(),
        content: Some(json!([
            {"type": "text", "text": "What is in this image?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
        ])),
        reasoning_content: None,
        tool_calls: None,
        images: None,
    };
    assert!(message_contains_vision_input(&vision_msg));
    let err = format_qwen4_messages(std::slice::from_ref(&vision_msg), false, None, false).unwrap_err();
    assert!(matches!(err, ZealError::VisionUnavailable(_)));

    // Vision placeholder emitted when allow_vision == true
    let ok = format_qwen4_messages(&[vision_msg], false, None, true).unwrap();
    assert!(ok.contains("<|vision_start|><|image_pad|><|vision_end|>"));

    assert_eq!(
        format_qwen4_chat("hi", true),
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"
    );
}

// ---------------------------------------------------------------------------
// 5. Fast Rust host sampler parity vs C `libawzeal_ple_cache.so::awzeal_sample_logits_f32`
// ---------------------------------------------------------------------------

#[test]
fn test_host_sampler_bit_exact_parity_with_c_lib() {
    let ple_path = resolve_lib_path(
        "AWZEAL_PLE_CACHE_LIB",
        "libawzeal_ple_cache.so",
        DEFAULT_PLE_CACHE_LIB_PATH,
    )
    .expect("missing libawzeal_ple_cache.so (run `make build/libawzeal_ple_cache.so`)");
    let ple_lib = PleCacheLib::load(&ple_path).expect("dlopen ple_cache");

    // Deterministic synthetic 248,320-vocab logit vector
    let vocab = 248_320usize;
    let mut logits = vec![-6.0f32; vocab];
    for (i, slot) in logits.iter_mut().enumerate() {
        *slot = -5.0 + (((i as u64).wrapping_mul(2654435761) >> 20) as f32) * 0.001;
    }
    // Create a sharp multi-peak distribution around known token IDs
    let hot = [
        (42, 11.5f32),
        (1337, 11.2),
        (9999, 10.8),
        (50000, 10.4),
        (120000, 9.9),
        (200000, 9.5),
        (248046, 9.1),
    ];
    for &(id, val) in &hot {
        logits[id] = val;
    }
    let greedy_id = 42i32;
    let hist = vec![42, 1337, 42, 9999, 500];
    let gen_ids = vec![42, 42, 1337];

    let configs = [
        // Pure greedy
        SamplingParams::default(),
        // Temp + top_p
        SamplingParams {
            temperature: 0.7,
            top_p: 0.9,
            ..Default::default()
        },
        // top_k <= 512 min-heap path + min_p + top_p
        SamplingParams {
            temperature: 0.85,
            top_p: 0.95,
            top_k: 20,
            min_p: 0.05,
            ..Default::default()
        },
        // Full penalties + temp + top_k + top_p
        SamplingParams {
            temperature: 0.8,
            top_p: 0.92,
            top_k: 40,
            min_p: 0.02,
            repetition_penalty: 1.25,
            presence_penalty: 0.4,
            frequency_penalty: 0.3,
            seed: Some(777),
        },
        // Greedy with penalties (must demote id 42!)
        SamplingParams {
            temperature: 0.0,
            repetition_penalty: 1.5,
            presence_penalty: 1.0,
            frequency_penalty: 1.0,
            ..Default::default()
        },
    ];

    let mut scratch = SamplerScratch::new();
    let mut seeds = SeedStream::new(123456789);
    for (ci, cfg) in configs.iter().enumerate() {
        for trial in 0..10 {
            let s = seeds.next_seed();
            let rust_tok =
                sample_logits_f32_with_scratch(&mut scratch, &logits, greedy_id, cfg, &hist, &gen_ids, s);
            let rust_tl = sample_logits_f32(&logits, greedy_id, cfg, &hist, &gen_ids, s);
            assert_eq!(rust_tok, rust_tl);

            let c_tok = ple_lib
                .sample_logits_c(
                    &logits,
                    greedy_id,
                    cfg.temperature,
                    cfg.top_p,
                    cfg.top_k,
                    cfg.min_p,
                    cfg.repetition_penalty,
                    cfg.presence_penalty,
                    cfg.frequency_penalty,
                    &hist,
                    &gen_ids,
                    s,
                )
                .expect("C sampler call");
            assert_eq!(
                rust_tok, c_tok,
                "Rust vs C sampler mismatch on config #{ci} trial #{trial} seed={s}"
            );
        }
    }

    // Verify penalty-driven greedy argmax actually demoted token 42
    let demoted = sample_logits_f32(&logits, greedy_id, &configs[4], &hist, &gen_ids, 0);
    assert_ne!(demoted, 42, "penalties should demote repeated token 42");

    // Verify needs_host_sampling & KvQuant & resolve_ple_profile helpers
    assert!(!SamplingParams::default().needs_host_sampling());
    assert!(configs[3].needs_host_sampling());
    assert_eq!(KvQuant::parse("tq2").unwrap().page_bytes(), 205 * 1024);
    assert_eq!(KvQuant::parse("k16v3").unwrap().page_bytes(), 820 * 1024);
    let lp = resolve_ple_profile(PleMode::Auto, 384, false, Some(16.0), Some(8.0), 14_080_000_000);
    assert_eq!(lp.ple_mode, PleMode::SsdLru);
    assert!(splitmix64_u01(42) >= 0.0 && splitmix64_u01(42) < 1.0);
}
