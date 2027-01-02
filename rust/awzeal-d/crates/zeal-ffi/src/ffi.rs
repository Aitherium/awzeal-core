//! Exact `dlopen` C ABI bindings for `libawzeal_qwen4_v2.so` and `libawzeal_ple_cache.so`.
//!
//! All signatures are verified against the live exported symbols (`nm -D --defined-only`)
//! and the CUDA/C sources (`awzeal_qwen4_v2.cu`, `awzeal_prefix_kv.cuh`, `awzeal_spec.cuh`,
//! `awzeal_dflash2.cuh`, `awzeal_mtp.cuh`, `awzeal_qwen4_v2_unified.cu`, `awzeal_ple_cache.c`).

use std::ffi::{c_char, c_float, c_int, c_longlong, c_uint, c_ulonglong, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use libloading::Library;
use serde::{Deserialize, Serialize};

use crate::error::{Result, ZealError};

/// Default path to the unified AitherZeal Qwen4 v2 CUDA shared library.
pub const DEFAULT_AWZEAL_LIB_PATH: &str = "/opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so";

/// Default path to the AitherZeal PLE cache & fast C sampler shared library.
pub const DEFAULT_PLE_CACHE_LIB_PATH: &str = "/opt/awzeal/out-bonsai/libawzeal_ple_cache.so";

/// Vocabulary size of Qwen4-35B-A3B / AitherZeal-35B.
pub const Q4_VOCAB_SIZE: usize = 248_320;

/// Maximum batch size for `q4_batch_decode` / `q4_batch_decode_sampled`.
pub const Q4_MAX_BATCH: usize = 16;

/// Number of transformer layers in Qwen4-35B-A3B.
pub const Q4_N_LAYERS: usize = 40;

/// Tokens per physical KV page.
pub const Q4_PAGE_SIZE: usize = 64;

/// Default number of PLE heads per token.
pub const Q4_PLE_HEADS: usize = 16;

/// Trained / default MoE routed top-k experts per token.
pub const Q4_TOPK_DEFAULT: i32 = 8;

/// Maximum runtime MoE routed top-k experts per token (`Q4_TOPK_MAX`).
pub const Q4_TOPK_MAX: i32 = 16;

// ---------------------------------------------------------------------------
// Function pointer type aliases — 1:1 with extern "C" exports
// ---------------------------------------------------------------------------

pub type FnQ4CreateV2 = unsafe extern "C" fn(
    max_ctx: c_int,
    n_slots: c_int,
    max_pages: c_int,
    kv_quant: c_int,
    eps: c_float,
    rope_base: c_float,
) -> *mut c_void;

pub type FnQ4Create =
    unsafe extern "C" fn(max_ctx: c_int, eps: c_float, rope_base: c_float) -> *mut c_void;

pub type FnQ4DestroyV2 = unsafe extern "C" fn(handle: *mut c_void);

pub type FnQ4LoadGlobal = unsafe extern "C" fn(
    handle: *mut c_void,
    name: *const c_char,
    host_ptr: *const c_void,
    nbytes: usize,
    wtype: c_int,
) -> c_int;

pub type FnQ4LoadLayerTensor = unsafe extern "C" fn(
    handle: *mut c_void,
    il: c_int,
    suffix: *const c_char,
    host_ptr: *const c_void,
    nbytes: usize,
    wtype: c_int,
    keep_on_host: c_int,
) -> c_int;

pub type FnQ4CaptureGraph = unsafe extern "C" fn(handle: *mut c_void) -> c_int;

pub type FnQ4PrefillChunk = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    tok_ids: *const i32,
    start_pos: c_int,
    n_toks: c_int,
    ple_table_mmap: *const c_void,
    ple_rows_flat: *const i32,
    compute_last_logits: c_int,
) -> i32;

pub type FnQ4PrefillMmChunk = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    tok_ids: *const i32,
    vis_embd_base: *const c_float,
    ext_row_ids: *const i32,
    pos_thw_flat: *const i32,
    start_pos: c_int,
    n_toks: c_int,
    ple_table_mmap: *const c_void,
    ple_rows_flat: *const i32,
    compute_last_logits: c_int,
) -> i32;

pub type FnQ4SetSlotRopeDelta =
    unsafe extern "C" fn(handle: *mut c_void, slot: c_int, rope_delta: i32);

pub type FnQ4BatchDecode = unsafe extern "C" fn(
    handle: *mut c_void,
    b: c_int,
    slots: *const i32,
    tok_ids: *const i32,
    positions: *const i32,
    ple_table_mmap: *const c_void,
    ple_rows_flat: *const i32,
    out_greedy: *mut i32,
    out_logits_opt: *mut c_float,
) -> c_int;

pub type FnQ4BatchDecodeSampled = unsafe extern "C" fn(
    handle: *mut c_void,
    b: c_int,
    slots: *const i32,
    tok_ids: *const i32,
    positions: *const i32,
    ple_table_mmap: *const c_void,
    ple_rows_flat: *const i32,
    temps: *const c_float,
    top_ps: *const c_float,
    seeds: *const u64,
    out_toks: *mut i32,
) -> c_int;

pub type FnQ4SampleLastGpu = unsafe extern "C" fn(
    handle: *mut c_void,
    temp: c_float,
    top_p: c_float,
    seed: u64,
) -> i32;

pub type FnQ4Step = unsafe extern "C" fn(
    handle: *mut c_void,
    tok_id: i32,
    pos: i32,
    ple_table_mmap: *const c_void,
    ple_row_ids: *const i32,
    compute_logits: c_int,
) -> i32;

pub type FnQ4SlotReset = unsafe extern "C" fn(handle: *mut c_void, slot: c_int);
pub type FnQ4ResetState = unsafe extern "C" fn(handle: *mut c_void);
pub type FnQ4GetKvStats =
    unsafe extern "C" fn(handle: *mut c_void, used_pages: *mut c_int, total_pages: *mut c_int);
pub type FnQ4GetVram = unsafe extern "C" fn(free_b: *mut usize, total_b: *mut usize);
pub type FnQ4GetLogits = unsafe extern "C" fn(handle: *mut c_void, host_out: *mut c_float);
pub type FnQ4KvFormat = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4KvPageBytes = unsafe extern "C" fn(handle: *mut c_void) -> usize;
pub type FnQ4SetNExperts = unsafe extern "C" fn(handle: *mut c_void, n_experts: c_int) -> c_int;
pub type FnQ4GetNExperts = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4SetPleType = unsafe extern "C" fn(handle: *mut c_void, ple_type: c_int) -> c_int;
pub type FnQ4GetPleType = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4PleRowBytes = unsafe extern "C" fn(ple_type: c_int) -> usize;
pub type FnQ4DequantPleTest = unsafe extern "C" fn(
    ple_mmap: *const c_void,
    ple_type: c_int,
    row_ids_flat: *const i32,
    b: c_int,
    out_flat: *mut c_float,
) -> c_int;
pub type FnQ4MoeRoutingAbi = unsafe extern "C" fn() -> c_int;
pub type FnQ4SetMoeRouting =
    unsafe extern "C" fn(handle: *mut c_void, top_k: c_int, eq4_rescale: c_int) -> c_int;
pub type FnQ4GetMoeRouting = unsafe extern "C" fn(
    handle: *mut c_void,
    out_top_k: *mut c_int,
    out_eq4_rescale: *mut c_int,
) -> c_int;
pub type FnQ4ResetMoeRouting = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4RoutingGraphSlotsUsed = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4AbiVersion = unsafe extern "C" fn() -> c_int;
pub type FnBzAbiVersion = unsafe extern "C" fn() -> c_int;
pub type FnBzAbiStructSizes = unsafe extern "C" fn(
    out_wt: *mut usize,
    out_layer: *mut usize,
    out_model: *mut usize,
    out_gpu_hooks: *mut usize,
) -> c_int;
pub type FnPleCacheAbiVersion = unsafe extern "C" fn() -> c_int;
pub type FnQ4UnifiedFeatures = unsafe extern "C" fn(handle: *mut c_void) -> c_int;

/// Expected C ABI versions matching canonical headers (`awzeal_qwen4_v2.h`, `bonsai.h`, `awzeal_ple_cache.h`).
pub const EXPECTED_Q4_ABI_VERSION: c_int = 2;
pub const EXPECTED_Q4_UNIFIED_ABI_VERSION: c_int = 1;
pub const EXPECTED_BZ_ABI_VERSION: c_int = 1;
pub const EXPECTED_PLE_CACHE_ABI_VERSION: c_int = 1;

fn allow_legacy_unversioned_abi() -> bool {
    matches!(
        std::env::var("AWZEAL_ALLOW_LEGACY_UNVERSIONED_ABI").as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
    )
}

unsafe fn verify_abi_version(
    lib: &Library,
    path: &Path,
    sym_name: &'static str,
    sym_bytes: &'static [u8],
    expected: c_int,
) -> Result<()> {
    match load_opt::<FnQ4AbiVersion>(lib, sym_bytes) {
        Some(fn_ver) => {
            let actual = fn_ver();
            if actual != expected {
                return Err(ZealError::AbiMismatch {
                    lib: path.display().to_string(),
                    expected: format!("{sym_name}=={expected}"),
                    actual: format!("{actual}"),
                });
            }
            Ok(())
        }
        None if allow_legacy_unversioned_abi() => Ok(()),
        None => Err(ZealError::AbiMismatch {
            lib: path.display().to_string(),
            expected: format!("{sym_name}=={expected}"),
            actual: format!("missing symbol `{sym_name}`"),
        }),
    }
}

pub type FnQ4RouteStatsEnable = unsafe extern "C" fn(handle: *mut c_void, on: c_int) -> c_int;
pub type FnQ4RouteStatsReset = unsafe extern "C" fn(handle: *mut c_void);
pub type FnQ4RouteStatsGet = unsafe extern "C" fn(
    handle: *mut c_void,
    soft_mass: *mut c_float,
    topk_mass: *mut c_float,
    topk_cnt: *mut c_uint,
) -> c_longlong;

// Prefix KV (`q4_pkv_*`)
pub type FnQ4PkvEnabled = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4PkvFork =
    unsafe extern "C" fn(handle: *mut c_void, src_slot: c_int, dst_slot: c_int, p: c_int) -> c_int;
pub type FnQ4PkvInsert = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    toks: *const i32,
    p: c_int,
) -> c_int;
pub type FnQ4PkvInsertKeyed = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    toks: *const i32,
    p: c_int,
    lora_key: u64,
) -> c_int;
pub type FnQ4PkvLookup = unsafe extern "C" fn(
    handle: *mut c_void,
    toks: *const i32,
    n: c_int,
    max_p: c_int,
    out_entry: *mut c_int,
) -> c_int;
pub type FnQ4PkvLookupKeyed = unsafe extern "C" fn(
    handle: *mut c_void,
    toks: *const i32,
    n: c_int,
    max_p: c_int,
    lora_key: u64,
    out_entry: *mut c_int,
) -> c_int;
pub type FnQ4PkvRestore =
    unsafe extern "C" fn(handle: *mut c_void, entry: c_int, dst_slot: c_int) -> c_int;
pub type FnQ4PkvEvict = unsafe extern "C" fn(handle: *mut c_void, entry: c_int) -> c_int;
pub type FnQ4PkvStats = unsafe extern "C" fn(handle: *mut c_void, out16: *mut c_longlong);
pub type FnQ4PkvSlotPages = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    out: *mut i32,
    max_n: c_int,
) -> c_int;
pub type FnQ4PkvPageRefs = unsafe extern "C" fn(handle: *mut c_void, phys: c_int) -> c_int;
pub type FnQ4PkvCowWritePages = unsafe extern "C" fn(handle: *mut c_void) -> c_longlong;
pub type FnQ4PkvPageHash = unsafe extern "C" fn(handle: *mut c_void, phys: c_int) -> c_ulonglong;
pub type FnQ4PkvExportEntrySize = unsafe extern "C" fn(handle: *mut c_void, entry: c_int) -> usize;
pub type FnQ4PkvEntryMeta = unsafe extern "C" fn(
    handle: *mut c_void,
    entry: c_int,
    out_p: *mut c_int,
    out_lora_key: *mut u64,
    out_hash: *mut u64,
) -> c_int;
pub type FnQ4PkvExportEntry = unsafe extern "C" fn(
    handle: *mut c_void,
    entry: c_int,
    dst: *mut c_void,
    cap: usize,
) -> c_longlong;
pub type FnQ4PkvImportEntry =
    unsafe extern "C" fn(handle: *mut c_void, src: *const c_void, len: usize) -> c_int;

// DFlash2 (`q4_df2_*`)
pub type FnQ4Df2Init = unsafe extern "C" fn(
    handle: *mut c_void,
    mask_token_id: c_int,
    is_causal: c_int,
    quant_mode: c_int,
) -> c_int;
pub type FnQ4Df2SetCapLayers =
    unsafe extern "C" fn(handle: *mut c_void, layers5: *const i32) -> c_int;
pub type FnQ4Df2LoadTensor = unsafe extern "C" fn(
    handle: *mut c_void,
    name: *const c_char,
    host_ptr: *const c_void,
    nbytes: usize,
) -> c_int;
pub type FnQ4Df2Finalize = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4Df2IsReady = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4Df2WeightBytes = unsafe extern "C" fn(handle: *mut c_void) -> usize;
pub type FnQ4Df2Free = unsafe extern "C" fn(handle: *mut c_void);
pub type FnQ4Df2Propose = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    anchor_tok: i32,
    ctx_pos: c_int,
    block_size: c_int,
    out_toks: *mut i32,
    out_confs: *mut c_float,
) -> c_int;
pub type FnQ4Df2DebugForward = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    host_cap_ctx: *const c_float,
    n_ctx: c_int,
    anchor_tok: i32,
    block_size: c_int,
    out_toks: *mut i32,
    out_confs: *mut c_float,
    out_norm_h_opt: *mut c_float,
) -> c_int;
pub type FnQ4Df2DebugCapture =
    unsafe extern "C" fn(handle: *mut c_void, n_rows: c_int, host_out: *mut c_float) -> c_int;

// Speculative verification (`q4_spec_*`)
pub type FnQ4SpecInit = unsafe extern "C" fn(handle: *mut c_void, max_k: c_int) -> c_int;
pub type FnQ4SpecFree = unsafe extern "C" fn(handle: *mut c_void);
pub type FnQ4SpecVerify = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    toks: *const i32,
    start_pos: c_int,
    k: c_int,
    ple_mmap: *const c_void,
    ple_rows: *const i32,
    temp: c_float,
    top_p: c_float,
    seed: u64,
    out_tok: *mut i32,
    out_p: *mut c_float,
    out_u: *mut c_float,
    out_logits_opt: *mut c_float,
) -> c_int;
pub type FnQ4SpecCommit =
    unsafe extern "C" fn(handle: *mut c_void, slot: c_int, n_keep: c_int, k: c_int) -> c_int;
pub type FnQ4SpecStep = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    toks: *const i32,
    start_pos: c_int,
    k: c_int,
    ple_mmap: *const c_void,
    ple_rows: *const i32,
    temp: c_float,
    top_p: c_float,
    seed: u64,
    out_emit: *mut i32,
) -> c_int;
pub type FnQ4SpecSelfDraftStep = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    tok: i32,
    pos: c_int,
    ple_mmap: *const c_void,
    ple_rows: *const i32,
    top_k_exp: c_int,
    layer_stride: c_int,
) -> i32;
pub type FnQ4SpecStats = unsafe extern "C" fn(handle: *mut c_void, out4: *mut c_ulonglong);
pub type FnQ4SpecStateFloats = unsafe extern "C" fn() -> usize;
pub type FnQ4SpecDumpState =
    unsafe extern "C" fn(handle: *mut c_void, slot: c_int, host_out: *mut c_float) -> c_int;
pub type FnQ4SpecGetLogits =
    unsafe extern "C" fn(handle: *mut c_void, k: c_int, host_out: *mut c_float);

// Suffix Automaton (`q4_sam_*`)
pub type FnQ4SamCreate = unsafe extern "C" fn(max_ctx_hint: c_int) -> *mut c_void;
pub type FnQ4SamFree = unsafe extern "C" fn(sam_ptr: *mut c_void);
pub type FnQ4SamReset = unsafe extern "C" fn(sam_ptr: *mut c_void);
pub type FnQ4SamAppend =
    unsafe extern "C" fn(sam_ptr: *mut c_void, toks: *const i32, n: c_int) -> c_int;
pub type FnQ4SamLoadIdioms = unsafe extern "C" fn(
    sam_ptr: *mut c_void,
    flat_seqs: *const i32,
    lengths: *const i32,
    n_seqs: c_int,
) -> c_int;
pub type FnQ4SamPropose = unsafe extern "C" fn(
    sam_ptr: *mut c_void,
    max_draft: c_int,
    min_ctx_len: c_int,
    ewma_alpha: c_float,
    out_draft: *mut i32,
    out_meta3: *mut i32,
) -> c_int;

// MTP (`q4_mtp_*`)
pub type FnQ4MtpInit = unsafe extern "C" fn(handle: *mut c_void, kv_win: c_int) -> c_int;
pub type FnQ4MtpFree = unsafe extern "C" fn(handle: *mut c_void);
pub type FnQ4MtpLoadTensor = unsafe extern "C" fn(
    handle: *mut c_void,
    name: *const c_char,
    host_ptr: *const c_void,
    nbytes: usize,
    wtype: c_int,
) -> c_int;
pub type FnQ4MtpReadTensor = unsafe extern "C" fn(
    handle: *mut c_void,
    name: *const c_char,
    host_out: *mut c_void,
    max_bytes: usize,
) -> c_longlong;
pub type FnQ4MtpIsReady = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4MtpWeightBytes = unsafe extern "C" fn(handle: *mut c_void) -> usize;
pub type FnQ4MtpPropose = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    pending_tok: i32,
    target_pos: c_int,
    max_draft: c_int,
    adaptive: c_int,
    out_draft: *mut i32,
    out_probs: *mut c_float,
) -> c_int;
pub type FnQ4MtpForwardDebug = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    h_in: *const c_float,
    tok_in: i32,
    eagle_pos: c_int,
    step_s: c_int,
    h_out: *mut c_float,
    top_tok_out: *mut i32,
    top_prob_out: *mut c_float,
) -> c_int;
pub type FnQ4HarvestHiddenSeq = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    tok_ids: *const i32,
    n_toks: c_int,
    ple_table_mmap: *const c_void,
    ple_rows_flat: *const i32,
    out_h_bf16: *mut u16,
) -> c_int;

// Multimodal Vision Projector (`q4_mmproj_*`)
pub type FnQ4MmprojLoad =
    unsafe extern "C" fn(handle: *mut c_void, gguf_path: *const c_char) -> c_int;
pub type FnQ4MmprojFree = unsafe extern "C" fn(handle: *mut c_void);
pub type FnQ4MmprojReady = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4MmprojIsPixtral = unsafe extern "C" fn() -> c_int;
pub type FnQ4MmprojVramBytes = unsafe extern "C" fn(handle: *mut c_void) -> usize;
pub type FnQ4MmprojDims = unsafe extern "C" fn(
    handle: *mut c_void,
    out_patch: *mut c_int,
    out_merge: *mut c_int,
    out_proj_dim: *mut c_int,
    out_img_size: *mut c_int,
    out_mean3: *mut c_float,
    out_std3: *mut c_float,
) -> c_int;
pub type FnQ4MmprojEncodeRgb = unsafe extern "C" fn(
    handle: *mut c_void,
    rgb_chw: *const c_float,
    width: c_int,
    height: c_int,
    out_embd_f32: *mut c_float,
    out_nx: *mut c_int,
    out_ny: *mut c_int,
) -> c_int;

// Multimodal Audio Projector (`q4_audioproj_*`, `q4_whisper_load_encoder`)
pub type FnQ4AudioprojLoad =
    unsafe extern "C" fn(handle: *mut c_void, gguf_path: *const c_char) -> c_int;
pub type FnQ4AudioprojFree = unsafe extern "C" fn(handle: *mut c_void);
pub type FnQ4AudioprojReady = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnQ4AudioprojVramBytes = unsafe extern "C" fn(handle: *mut c_void) -> usize;
pub type FnQ4AudioprojDims = unsafe extern "C" fn(
    handle: *mut c_void,
    out_n_mels: *mut c_int,
    out_downsample: *mut c_int,
    out_d_in: *mut c_int,
    out_d_hidden: *mut c_int,
    out_d_out: *mut c_int,
) -> c_int;
pub type FnQ4AudioprojEncodeMel = unsafe extern "C" fn(
    handle: *mut c_void,
    mel_f32: *const c_float,
    n_mels: c_int,
    n_frames: c_int,
    out_embd_f32: *mut c_float,
    out_n_toks: *mut c_int,
) -> c_int;
pub type FnQ4WhisperLoadEncoder = unsafe extern "C" fn(
    handle: *mut c_void,
    gguf_path: *const c_char,
    q8_resident: c_int,
) -> c_int;

// Bonsai (`libawzeal_bonsai.so` + `libawzeal_cuda.so` / `libawzeal_vulkan.so`, `bonsai.h`)
pub type FnBzInit = unsafe extern "C" fn(
    model: *const u8,
    size: u64,
    arena: *mut u8,
    arena_size: u64,
    ctx: i64,
) -> i64;
pub type FnBzSetGpuOnlyKv = unsafe extern "C" fn(on: c_int);
pub type FnBzReset = unsafe extern "C" fn() -> i64;
pub type FnBzStat = unsafe extern "C" fn(which: i64) -> i64;
pub type FnBzThreads = unsafe extern "C" fn(n: i64) -> i64;
pub type FnBzEval = unsafe extern "C" fn(
    ids: *const i32,
    n: i64,
    pos: i64,
    want_logits: i64,
) -> *mut c_float;
pub type FnBzEmbedIds =
    unsafe extern "C" fn(ids: *const i32, n: i64, out_x: *mut c_float) -> i64;
pub type FnBzEvalEmb = unsafe extern "C" fn(
    x_in: *const c_float,
    n: i64,
    pos: i64,
    want_logits: i64,
) -> *mut c_float;
pub type FnBzEvalMm = unsafe extern "C" fn(
    ids: *const i32,
    ext_emb: *const c_float,
    ext_row_ids: *const i32,
    n: i64,
    pos: i64,
    want_logits: i64,
) -> *mut c_float;
pub type FnBzSetRopeDelta = unsafe extern "C" fn(rope_delta: i64);
pub type FnBzEvalMmEx = unsafe extern "C" fn(
    ids: *const i32,
    ext_emb: *const c_float,
    ext_row_ids: *const i32,
    pos_thw_flat: *const i32,
    rope_delta: i64,
    n: i64,
    pos: i64,
    want_logits: i64,
) -> *mut c_float;
pub type FnBzEmbedMmStep = unsafe extern "C" fn(
    ids: *const i32,
    ext_emb: *const c_float,
    ext_row_ids: *const i32,
    n: i64,
    out_x: *mut c_float,
) -> i64;
pub type FnBzArgmax = unsafe extern "C" fn(logits: *const c_float) -> i64;
pub type FnBzFillModelDesc = unsafe extern "C" fn(out: *mut BzModelDesc) -> c_int;
pub type FnBzSetGpuHooks = unsafe extern "C" fn(hooks: *const BzGpuHooks);

// Pre-Hadamard Bonsai/Mistral-3 LoRA ABI (`bonsai.h` & `awzeal_gpu_fwd.cu`)
pub type FnBzLoraRegister =
    unsafe extern "C" fn(adapter_id: c_int, alpha: c_float, rank: c_int) -> c_int;
pub type FnBzLoraSetTensor = unsafe extern "C" fn(
    adapter_id: c_int,
    layer: c_int,
    target: c_int,
    a: *const c_float,
    b: *const c_float,
    in_dim: c_int,
    out_dim: c_int,
    rank: c_int,
) -> c_int;
pub type FnBzLoraSetScale = unsafe extern "C" fn(adapter_id: c_int, scale: c_float) -> c_int;
pub type FnBzLoraUnregister = unsafe extern "C" fn(adapter_id: c_int) -> c_int;
pub type FnBzLoraMaxAdapters = unsafe extern "C" fn() -> c_int;
pub type FnBzLoraClearAll = unsafe extern "C" fn();

pub type FnAwzealCudaInit =
    unsafe extern "C" fn(out_hooks: *mut BzGpuHooks, gpu_permille: u32) -> c_int;
pub type FnAwzealCudaAttachModel =
    unsafe extern "C" fn(desc: *const BzModelDesc, hooks: *mut BzGpuHooks) -> c_int;
pub type FnAwzealVulkanInit =
    unsafe extern "C" fn(out_hooks: *mut BzGpuHooks, gpu_permille: u32) -> c_int;
pub type FnAwzealVulkanDeviceName = unsafe extern "C" fn() -> *const c_char;
pub type FnAwzealCudaNumSlots = unsafe extern "C" fn() -> c_int;
pub type FnAwzealCudaSlotReset = unsafe extern "C" fn(slot: u32) -> c_int;
pub type FnAwzealCudaSlotSetRopeDelta = unsafe extern "C" fn(slot: u32, delta: i32) -> c_int;
pub type FnAwzealCudaSlotPrefillEx = unsafe extern "C" fn(
    slot: u32,
    x_in: *const c_float,
    pos_thw: *const i32,
    t: u32,
    pos: u32,
    rope_delta: i32,
    want_argmax: c_int,
    out_argmax: *mut i32,
) -> c_int;
pub type FnAwzealCudaBatchStep = unsafe extern "C" fn(
    x_in: *const c_float,
    slot_ids: *const u32,
    positions: *const u32,
    b: u32,
    out_argmax: *mut i32,
) -> c_int;
pub type FnAwzealCudaSampleLogits = unsafe extern "C" fn(
    row_idx: u32,
    temperature: c_float,
    top_k: i32,
    top_p: c_float,
    min_p: c_float,
    repeat_penalty: c_float,
    presence_penalty: c_float,
    recent_ids: *const i32,
    n_recent: u32,
    seed: u64,
    out_token_id: *mut i32,
) -> c_int;

#[repr(C)]
#[derive(Clone, Copy)]
pub struct BatchSampleCtrl {
    pub seed: [u64; 8],
    pub temperature: [c_float; 8],
    pub top_k: [i32; 8],
    pub top_p: [c_float; 8],
    pub min_p: [c_float; 8],
    pub repeat_penalty: [c_float; 8],
    pub presence_penalty: [c_float; 8],
    pub n_recent: [u32; 8],
    pub do_sample: [u32; 8],
    pub recent_ids: [[i32; 256]; 8],
}

impl Default for BatchSampleCtrl {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

pub type FnAwzealCudaSetKvFp16 = unsafe extern "C" fn(kv_fp16: c_int);
pub type FnAwzealCudaReadLogits = unsafe extern "C" fn(b: u32, out_logits: *mut c_float) -> c_int;
pub type FnAwzealCudaBatchSample = unsafe extern "C" fn(
    b: u32,
    ctrl: *const BatchSampleCtrl,
    out_token_ids: *mut i32,
) -> c_int;
pub type FnBzWhisperLoadEncoder = unsafe extern "C" fn(gguf_path: *const c_char) -> c_int;
pub type FnBzAudioprojLoad = unsafe extern "C" fn(gguf_path: *const c_char) -> c_int;
pub type FnBzAudioprojFree = unsafe extern "C" fn();
pub type FnBzAudioprojReady = unsafe extern "C" fn() -> c_int;
pub type FnBzAudioprojVramBytes = unsafe extern "C" fn() -> usize;
pub type FnBzAudioprojDims = unsafe extern "C" fn(
    out_n_mels: *mut c_int,
    out_downsample: *mut c_int,
    out_d_in: *mut c_int,
    out_d_hidden: *mut c_int,
    out_d_out: *mut c_int,
) -> c_int;
pub type FnBzAudioprojEncodeMel = unsafe extern "C" fn(
    mel_f32: *const c_float,
    n_mels: c_int,
    n_frames: c_int,
    out_embd_f32: *mut c_float,
    out_n_toks: *mut c_int,
) -> c_int;
pub type FnBzMmprojLoad = unsafe extern "C" fn(gguf_path: *const c_char) -> c_int;
pub type FnBzMmprojFree = unsafe extern "C" fn();
pub type FnBzMmprojReady = unsafe extern "C" fn() -> c_int;
pub type FnBzMmprojIsPixtral = unsafe extern "C" fn() -> c_int;
pub type FnBzMmprojVramBytes = unsafe extern "C" fn() -> usize;
pub type FnBzMmprojDims = unsafe extern "C" fn(
    out_patch: *mut c_int,
    out_merge: *mut c_int,
    out_proj_dim: *mut c_int,
    out_img_size: *mut c_int,
    out_mean3: *mut c_float,
    out_std3: *mut c_float,
) -> c_int;
pub type FnBzMmprojEncodeRgb = unsafe extern "C" fn(
    rgb_chw: *const c_float,
    width: c_int,
    height: c_int,
    out_embd_f32: *mut c_float,
    out_nx: *mut c_int,
    out_ny: *mut c_int,
) -> c_int;

// Per-Request Pre-Hadamard LoRA (`q4_lora_*`)
pub type FnQ4LoraRegister = unsafe extern "C" fn(
    handle: *mut c_void,
    adapter_id: c_int,
    name: *const c_char,
    alpha: c_float,
    rank: c_int,
) -> c_int;
pub type FnQ4LoraSetTensor = unsafe extern "C" fn(
    handle: *mut c_void,
    adapter_id: c_int,
    layer: c_int,
    target_id: c_int,
    h_a: *const c_float,
    h_b: *const c_float,
    in_dim: c_int,
    out_dim: c_int,
    rank: c_int,
) -> c_int;
pub type FnQ4LoraSetSlotScale = unsafe extern "C" fn(
    handle: *mut c_void,
    slot: c_int,
    adapter_id: c_int,
    scale: c_float,
) -> c_int;
pub type FnQ4LoraClearSlot = unsafe extern "C" fn(handle: *mut c_void, slot: c_int) -> c_int;
pub type FnQ4LoraSlotHasActive = unsafe extern "C" fn(handle: *mut c_void, slot: c_int) -> c_int;
pub type FnQ4LoraUnregister = unsafe extern "C" fn(handle: *mut c_void, adapter_id: c_int) -> c_int;
pub type FnQ4LoraMaxAdapters = unsafe extern "C" fn() -> c_int;

// DeepSeek-V4 / V4.1 (`dsv4_*`)
pub type FnDsv4Configure = unsafe extern "C" fn(
    handle: *mut c_void,
    n_layer: c_int,
    n_embd: c_int,
    n_vocab: c_int,
    n_head: c_int,
    n_head_dim: c_int,
    n_rot: c_int,
    q_lora_rank: c_int,
    o_groups: c_int,
    o_lora_rank: c_int,
    n_swa: c_int,
    n_experts: c_int,
    n_expert_used: c_int,
    n_ff_exp: c_int,
    n_expert_shared: c_int,
    expert_weights_scale: c_float,
    expert_weights_norm: c_int,
    hc_mult: c_int,
    hc_sinkhorn_iters: c_int,
    hc_eps: c_float,
    hash_layer_count: c_int,
    compress_rope_base: c_float,
    yarn_factor: c_float,
    yarn_orig_ctx: c_int,
    yarn_beta_fast: c_float,
    yarn_beta_slow: c_float,
    indexer_n_head: c_int,
    indexer_head_size: c_int,
    indexer_top_k: c_int,
    is_v41: c_int,
);
pub type FnDsv4SetLayerArrays = unsafe extern "C" fn(
    handle: *mut c_void,
    compress_ratios: *const i32,
    swiglu_clamp_exp: *const c_float,
    swiglu_clamp_shexp: *const c_float,
    count: c_int,
);

// PLE Cache & C Sampler (`libawzeal_ple_cache.so`)
pub type FnPleCacheCreate = unsafe extern "C" fn(
    fd: c_int,
    dup_fd: c_int,
    ple_file_off: u64,
    ple_nbytes: u64,
    row_bytes: u32,
    cache_bytes: u64,
    pin_window: u32,
    dontneed_every: u64,
) -> *mut c_void;
pub type FnPleCacheDestroy = unsafe extern "C" fn(c: *mut c_void);
pub type FnPleCacheDataPtr = unsafe extern "C" fn(c: *mut c_void) -> *mut c_void;
pub type FnPleCacheTotalSlots = unsafe extern "C" fn(c: *mut c_void) -> u32;
pub type FnPleCacheRemap = unsafe extern "C" fn(
    c: *mut c_void,
    raw_ids: *const i32,
    n: c_int,
    out_slots: *mut i32,
) -> c_int;
pub type FnPleCacheStats = unsafe extern "C" fn(
    c: *mut c_void,
    hits: *mut u64,
    misses: *mut u64,
    overflows: *mut u64,
    evictions: *mut u64,
    fadvise_drops: *mut u64,
    ram_bytes: *mut u64,
    capacity_slots: *mut u32,
);
pub type FnPleCacheIoStats = unsafe extern "C" fn(c: *mut c_void, out: *mut PleCacheIoStats);
pub type FnPleMmapOpen =
    unsafe extern "C" fn(fd: c_int, ple_file_off: u64, ple_nbytes: u64) -> *mut c_void;
pub type FnPleMmapPtr = unsafe extern "C" fn(m: *mut c_void) -> *mut c_void;
pub type FnPleMmapPrefetch = unsafe extern "C" fn(
    m: *mut c_void,
    raw_ids: *const i32,
    n: c_int,
    row_bytes: u32,
) -> c_int;
pub type FnPleMmapDropPages = unsafe extern "C" fn(m: *mut c_void) -> c_int;
pub type FnPleMmapClose = unsafe extern "C" fn(m: *mut c_void);
pub type FnAwzealSampleLogitsF32 = unsafe extern "C" fn(
    logits_in: *const c_float,
    vocab_size: i32,
    greedy_id: i32,
    temperature: c_float,
    top_p: c_float,
    top_k: i32,
    min_p: c_float,
    repetition_penalty: c_float,
    presence_penalty: c_float,
    frequency_penalty: c_float,
    hist_ids: *const i32,
    n_hist: i32,
    gen_ids: *const i32,
    n_gen: i32,
    seed: u64,
) -> i32;

// ---------------------------------------------------------------------------
// Decoded FFI telemetry / metadata structs
// ---------------------------------------------------------------------------

/// Feature bitmask decoded from `q4_unified_features(handle)`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EngineFeatures {
    pub unified: bool,
    pub bits: i32,
    pub n_experts: i32,
    pub moe_coalesced: bool,
    pub prefix_kv: bool,
    pub spec_api: bool,
    pub det_topk: bool,
    pub lb2b_kernels: bool,
    pub prefill_race_fix: bool,
    pub pkv_cow_write_guard: bool,
    pub spec_ready: bool,
    pub lb2b_loaded: bool,
    pub lb2_v3_kernels: bool,
    pub lb2_hybrid_loaded: bool,
    pub mtp_ready: bool,
    pub mmproj_api: bool,
    pub vision_ready: bool,
    pub dflash2_ready: bool,
    pub pp_multi_gpu_api: bool,
}

impl EngineFeatures {
    pub fn from_bits(bits: i32, n_experts: i32) -> Self {
        Self {
            unified: true,
            bits,
            n_experts,
            moe_coalesced: (bits & 1) != 0,
            prefix_kv: (bits & 2) != 0,
            spec_api: (bits & 4) != 0,
            det_topk: (bits & 8) != 0,
            lb2b_kernels: (bits & 16) != 0,
            prefill_race_fix: (bits & 32) != 0,
            pkv_cow_write_guard: (bits & 64) != 0,
            spec_ready: (bits & 128) != 0,
            lb2b_loaded: (bits & 256) != 0,
            lb2_v3_kernels: (bits & 512) != 0,
            lb2_hybrid_loaded: (bits & 1024) != 0,
            mtp_ready: (bits & 2048) != 0,
            mmproj_api: (bits & 4096) != 0,
            vision_ready: (bits & 8192) != 0,
            dflash2_ready: (bits & 16384) != 0,
            pp_multi_gpu_api: (bits & 32768) != 0,
        }
    }
}

/// Statistics returned by `q4_pkv_stats` (16 `long long` values).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PkvEngineStats {
    pub enabled: bool,
    pub max_entries: i64,
    pub live_entries: i64,
    pub snapshot_arena_bytes: i64,
    pub extra_page_refs: i64,
    pub forks: i64,
    pub inserts: i64,
    pub hits: i64,
    pub misses: i64,
    pub evicts: i64,
    pub cow_pages: i64,
    pub saved_tokens: i64,
    pub shared_page_links: i64,
    pub used_pages: i64,
    pub total_pages: i64,
    pub page_bytes: i64,
}

impl PkvEngineStats {
    pub fn from_raw(buf: &[c_longlong; 16]) -> Self {
        Self {
            enabled: buf[0] != 0,
            max_entries: buf[1],
            live_entries: buf[2],
            snapshot_arena_bytes: buf[3],
            extra_page_refs: buf[4],
            forks: buf[5],
            inserts: buf[6],
            hits: buf[7],
            misses: buf[8],
            evicts: buf[9],
            cow_pages: buf[10],
            saved_tokens: buf[11],
            shared_page_links: buf[12],
            used_pages: buf[13],
            total_pages: buf[14],
            page_bytes: buf[15],
        }
    }
}

/// Statistics returned by `q4_spec_stats` (4 `unsigned long long` values).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SpecEngineStats {
    pub n_verify: u64,
    pub n_rows: u64,
    pub n_emit: u64,
    pub n_rollback: u64,
}

/// Metadata returned by `q4_sam_propose` (`out_meta3`).
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct SamProposeMeta {
    pub match_len: i32,
    pub occ_count: i32,
    /// `0 = none`, `1 = ctx_sam`, `2 = idiom`
    pub source: i32,
}

/// Dimensions returned by `q4_mmproj_dims`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct MmProjDims {
    pub patch: i32,
    pub merge: i32,
    pub proj_dim: i32,
    pub img_size: i32,
    pub mean: [f32; 3],
    pub std: [f32; 3],
}

impl Default for MmProjDims {
    fn default() -> Self {
        Self {
            patch: 16,
            merge: 2,
            proj_dim: 2048,
            img_size: 768,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
        }
    }
}

/// Dimensions returned by `q4_audioproj_dims` / `bz_audioproj_dims`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct AudioProjDims {
    pub n_mels: i32,
    pub downsample: i32,
    pub d_in: i32,
    pub d_hidden: i32,
    pub d_out: i32,
}

impl Default for AudioProjDims {
    fn default() -> Self {
        Self {
            n_mels: 80,
            downsample: 4,
            d_in: 512,
            d_hidden: 2048,
            d_out: 2048,
        }
    }
}

/// C-ABI `bz_wt_desc_t` matching `src/portable/bonsai.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BzWtDesc {
    pub data: *const u8,
    pub ne0: i64,
    pub ne1: i64,
    pub r#type: u32,
    pub folded: c_int,
}

/// C-ABI `bz_layer_desc_t` matching `src/portable/bonsai.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BzLayerDesc {
    pub rec: c_int,
    pub slot: c_int,
    pub attn_norm: *const c_float,
    pub post_norm: *const c_float,
    pub wq: BzWtDesc,
    pub wk: BzWtDesc,
    pub wv: BzWtDesc,
    pub wo: BzWtDesc,
    pub q_norm: *const c_float,
    pub k_norm: *const c_float,
    pub wqkv: BzWtDesc,
    pub wgate: BzWtDesc,
    pub wout: BzWtDesc,
    pub alpha: *const c_float,
    pub beta: *const c_float,
    pub conv: *const c_float,
    pub dt: *const c_float,
    pub ssm_a: *const c_float,
    pub ssm_norm: *const c_float,
    pub fgate: BzWtDesc,
    pub fup: BzWtDesc,
    pub fdown: BzWtDesc,
}

/// C-ABI `bz_model_desc_t` matching `src/portable/bonsai.h` (including Mistral-3 extensions).
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BzModelDesc {
    pub n_layer: i64,
    pub n_embd: i64,
    pub n_ff: i64,
    pub n_head: i64,
    pub n_head_kv: i64,
    pub head_dim: i64,
    pub n_rot: i64,
    pub conv_k: i64,
    pub d_state: i64,
    pub n_group: i64,
    pub dt_rank: i64,
    pub d_inner: i64,
    pub n_attn: i64,
    pub n_rec: i64,
    pub key_dim: i64,
    pub conv_ch: i64,
    pub v_dim: i64,
    pub n_vocab: i64,
    pub ctx: i64,
    pub rope_base: c_float,
    pub eps: c_float,
    pub gdn_grouped: c_int,
    pub dense: c_int,
    pub yarn: c_int,
    pub had_block: i64,
    pub n_sign: i64,
    pub sign: [*const c_float; 8],
    pub sign_w: [i64; 8],
    pub y_fs: c_float,
    pub y_ext: c_float,
    pub y_attn: c_float,
    pub y_corr0: c_float,
    pub y_corr1: c_float,
    pub y_mscale: c_float,
    pub output: BzWtDesc,
    pub out_norm: *const c_float,
    pub layers: [BzLayerDesc; 64],
    pub rope_sections: [i32; 4],
    pub mistral3: c_int,
    pub llama4_beta: c_float,
    pub llama4_orig_ctx: i64,
}

/// C-ABI `bz_gpu_hooks_t` matching `src/portable/bonsai.h`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct BzGpuHooks {
    pub ctx: *mut c_void,
    pub split_rows: Option<unsafe extern "C" fn(ctx: *mut c_void, total_rows: u32) -> u32>,
    pub matmul_submit: Option<
        unsafe extern "C" fn(
            ctx: *mut c_void,
            w_data: *const c_void,
            w_type: u32,
            m: u32,
            k: u32,
            r0: u32,
            r1: u32,
            act_d: *const u32,
            act_qs: *const i8,
            t: u32,
            out: *mut c_float,
            ostride: u32,
        ) -> c_int,
    >,
    pub matmul_sync: Option<unsafe extern "C" fn(ctx: *mut c_void, out_gpu_us: *mut u64) -> c_int>,
    pub report_timing: Option<unsafe extern "C" fn(ctx: *mut c_void, gpu_us: u64, cpu_us: u64)>,
    pub gpu_permille: u32,
    pub gpu_chunk: u32,
    pub matmul_subset: Option<
        unsafe extern "C" fn(
            ctx: *mut c_void,
            w_data: *const c_void,
            w_type: u32,
            m: u32,
            k: u32,
            cand_ids: *const i32,
            n_cand: u32,
            act_d: *const u32,
            act_qs: *const i8,
            out_scores: *mut c_float,
        ) -> c_int,
    >,
    pub gpu_forward: Option<
        unsafe extern "C" fn(
            ctx: *mut c_void,
            x_in: *const c_float,
            t: i64,
            pos: i64,
            want_logits: c_int,
            logits_out: *mut c_float,
            cand_ids: *const i32,
            n_cand: i64,
            cand_scores: *mut c_float,
        ) -> c_int,
    >,
    pub gpu_reset: Option<unsafe extern "C" fn(ctx: *mut c_void)>,
    pub gpu_forward_argmax: Option<
        unsafe extern "C" fn(ctx: *mut c_void, x_in: *const c_float, t: i64, pos: i64) -> i32,
    >,
}

impl Default for BzGpuHooks {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

/// Statistics returned by `ple_cache_stats`.
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PleCacheRawStats {
    pub hits: u64,
    pub misses: u64,
    pub overflows: u64,
    pub evictions: u64,
    pub fadvise_drops: u64,
    pub ram_bytes: u64,
    pub capacity_slots: u32,
}

/// Extended PLE cache + `io_uring`/`O_DIRECT` telemetry returned by `awzeal_ple_cache_io_stats`
/// (exact 96-byte C ABI match with `AwzealPleCacheIoStats` in `awzeal_iouring_reader.h`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct PleCacheIoStats {
    pub lru_hits: u64,
    pub lru_misses: u64,
    pub iouring_reads: u64,
    pub pread_reads: u64,
    pub dedup_saved: u64,
    pub overflows: u64,
    pub evictions: u64,
    pub fadvise_drops: u64,
    pub ram_bytes: u64,
    pub bytes_disk_read: u64,
    pub odirect_active: u32,
    pub iouring_active: u32,
    pub capacity_slots: u32,
    pub queue_depth: u32,
}

const _: () = assert!(std::mem::size_of::<PleCacheIoStats>() == 96);

// ---------------------------------------------------------------------------
// Dynamic library wrapper: libawzeal_qwen4_v2.so
// ---------------------------------------------------------------------------

unsafe fn load_req<T: Copy>(lib: &Library, sym_name: &'static str, c_name: &'static [u8]) -> Result<T> {
    let sym = lib
        .get::<T>(c_name)
        .map_err(|_| ZealError::MissingSymbol(sym_name))?;
    Ok(*sym)
}

unsafe fn load_opt<T: Copy>(lib: &Library, name: &'static [u8]) -> Option<T> {
    lib.get::<T>(name).ok().map(|s| *s)
}

/// Dynamically loaded `libawzeal_qwen4_v2.so` with every C ABI symbol resolved once at load time.
///
/// `_lib` is stored last so function pointers remain valid for the entire lifetime of `AwzealLib`.
pub struct AwzealLib {
    path: PathBuf,

    // Core engine lifecycle & loading
    pub q4_create_v2: FnQ4CreateV2,
    pub q4_create: Option<FnQ4Create>,
    pub q4_destroy_v2: Option<FnQ4DestroyV2>,
    pub q4_load_global: FnQ4LoadGlobal,
    pub q4_load_layer_tensor: FnQ4LoadLayerTensor,
    pub q4_capture_graph: FnQ4CaptureGraph,
    pub q4_prefill_chunk: FnQ4PrefillChunk,
    pub q4_prefill_mm_chunk: Option<FnQ4PrefillMmChunk>,
    pub q4_set_slot_rope_delta: Option<FnQ4SetSlotRopeDelta>,
    pub q4_batch_decode: FnQ4BatchDecode,
    pub q4_batch_decode_sampled: FnQ4BatchDecodeSampled,
    pub q4_sample_last_gpu: FnQ4SampleLastGpu,
    pub q4_step: Option<FnQ4Step>,
    pub q4_slot_reset: FnQ4SlotReset,
    pub q4_reset_state: Option<FnQ4ResetState>,
    pub q4_get_kv_stats: FnQ4GetKvStats,
    pub q4_get_vram: FnQ4GetVram,
    pub q4_get_logits: FnQ4GetLogits,
    pub q4_kv_format: Option<FnQ4KvFormat>,
    pub q4_kv_page_bytes: Option<FnQ4KvPageBytes>,
    pub q4_set_n_experts: Option<FnQ4SetNExperts>,
    pub q4_get_n_experts: Option<FnQ4GetNExperts>,
    pub q4_set_ple_type: Option<FnQ4SetPleType>,
    pub q4_get_ple_type: Option<FnQ4GetPleType>,
    pub q4_ple_row_bytes: Option<FnQ4PleRowBytes>,
    pub q4_dequant_ple_test: Option<FnQ4DequantPleTest>,
    pub q4_moe_routing_abi: Option<FnQ4MoeRoutingAbi>,
    pub q4_set_moe_routing: Option<FnQ4SetMoeRouting>,
    pub q4_get_moe_routing: Option<FnQ4GetMoeRouting>,
    pub q4_get_default_moe_routing: Option<FnQ4GetMoeRouting>,
    pub q4_reset_moe_routing: Option<FnQ4ResetMoeRouting>,
    pub q4_routing_graph_slots_used: Option<FnQ4RoutingGraphSlotsUsed>,
    pub q4_dynexp_abi: Option<FnQ4AbiVersion>,
    pub q4_unified_abi: Option<FnQ4AbiVersion>,
    pub q4_unified_features: Option<FnQ4UnifiedFeatures>,
    pub q4_lb2_v3_abi: Option<FnQ4AbiVersion>,
    pub q4_route_stats_enable: Option<FnQ4RouteStatsEnable>,
    pub q4_route_stats_reset: Option<FnQ4RouteStatsReset>,
    pub q4_route_stats_get: Option<FnQ4RouteStatsGet>,

    // Prefix KV (`q4_pkv_*`)
    pub q4_pkv_enabled: Option<FnQ4PkvEnabled>,
    pub q4_pkv_fork: Option<FnQ4PkvFork>,
    pub q4_pkv_insert: Option<FnQ4PkvInsert>,
    pub q4_pkv_insert_keyed: Option<FnQ4PkvInsertKeyed>,
    pub q4_pkv_lookup: Option<FnQ4PkvLookup>,
    pub q4_pkv_lookup_keyed: Option<FnQ4PkvLookupKeyed>,
    pub q4_pkv_restore: Option<FnQ4PkvRestore>,
    pub q4_pkv_evict: Option<FnQ4PkvEvict>,
    pub q4_pkv_stats: Option<FnQ4PkvStats>,
    pub q4_pkv_slot_pages: Option<FnQ4PkvSlotPages>,
    pub q4_pkv_page_refs: Option<FnQ4PkvPageRefs>,
    pub q4_pkv_cow_write_pages: Option<FnQ4PkvCowWritePages>,
    pub q4_pkv_page_hash: Option<FnQ4PkvPageHash>,
    pub q4_pkv_export_entry_size: Option<FnQ4PkvExportEntrySize>,
    pub q4_pkv_entry_meta: Option<FnQ4PkvEntryMeta>,
    pub q4_pkv_export_entry: Option<FnQ4PkvExportEntry>,
    pub q4_pkv_import_entry: Option<FnQ4PkvImportEntry>,

    // DFlash2 (`q4_df2_*`)
    pub q4_df2_init: Option<FnQ4Df2Init>,
    pub q4_df2_set_cap_layers: Option<FnQ4Df2SetCapLayers>,
    pub q4_df2_load_tensor: Option<FnQ4Df2LoadTensor>,
    pub q4_df2_finalize: Option<FnQ4Df2Finalize>,
    pub q4_df2_is_ready: Option<FnQ4Df2IsReady>,
    pub q4_df2_weight_bytes: Option<FnQ4Df2WeightBytes>,
    pub q4_df2_free: Option<FnQ4Df2Free>,
    pub q4_df2_propose: Option<FnQ4Df2Propose>,
    pub q4_df2_debug_forward: Option<FnQ4Df2DebugForward>,
    pub q4_df2_debug_capture: Option<FnQ4Df2DebugCapture>,

    // Speculative verification (`q4_spec_*`)
    pub q4_spec_init: Option<FnQ4SpecInit>,
    pub q4_spec_free: Option<FnQ4SpecFree>,
    pub q4_spec_verify: Option<FnQ4SpecVerify>,
    pub q4_spec_commit: Option<FnQ4SpecCommit>,
    pub q4_spec_step: Option<FnQ4SpecStep>,
    pub q4_spec_self_draft_step: Option<FnQ4SpecSelfDraftStep>,
    pub q4_spec_stats: Option<FnQ4SpecStats>,
    pub q4_spec_state_floats: Option<FnQ4SpecStateFloats>,
    pub q4_spec_dump_state: Option<FnQ4SpecDumpState>,
    pub q4_spec_get_logits: Option<FnQ4SpecGetLogits>,

    // Suffix Automaton (`q4_sam_*`)
    pub q4_sam_create: Option<FnQ4SamCreate>,
    pub q4_sam_free: Option<FnQ4SamFree>,
    pub q4_sam_reset: Option<FnQ4SamReset>,
    pub q4_sam_append: Option<FnQ4SamAppend>,
    pub q4_sam_load_idioms: Option<FnQ4SamLoadIdioms>,
    pub q4_sam_propose: Option<FnQ4SamPropose>,

    // MTP (`q4_mtp_*`)
    pub q4_mtp_init: Option<FnQ4MtpInit>,
    pub q4_mtp_free: Option<FnQ4MtpFree>,
    pub q4_mtp_load_tensor: Option<FnQ4MtpLoadTensor>,
    pub q4_mtp_read_tensor: Option<FnQ4MtpReadTensor>,
    pub q4_mtp_is_ready: Option<FnQ4MtpIsReady>,
    pub q4_mtp_weight_bytes: Option<FnQ4MtpWeightBytes>,
    pub q4_mtp_propose: Option<FnQ4MtpPropose>,
    pub q4_mtp_forward_debug: Option<FnQ4MtpForwardDebug>,
    pub q4_harvest_hidden_seq: Option<FnQ4HarvestHiddenSeq>,

    // Multimodal Vision (`q4_mmproj_*`)
    pub q4_mmproj_load: Option<FnQ4MmprojLoad>,
    pub q4_mmproj_free: Option<FnQ4MmprojFree>,
    pub q4_mmproj_ready: Option<FnQ4MmprojReady>,
    pub q4_mmproj_is_pixtral: Option<FnQ4MmprojIsPixtral>,
    pub q4_mmproj_vram_bytes: Option<FnQ4MmprojVramBytes>,
    pub q4_mmproj_dims: Option<FnQ4MmprojDims>,
    pub q4_mmproj_encode_rgb: Option<FnQ4MmprojEncodeRgb>,

    // Multimodal Audio (`q4_audioproj_*`, `q4_whisper_load_encoder`)
    pub q4_audioproj_load: Option<FnQ4AudioprojLoad>,
    pub q4_audioproj_free: Option<FnQ4AudioprojFree>,
    pub q4_audioproj_ready: Option<FnQ4AudioprojReady>,
    pub q4_audioproj_vram_bytes: Option<FnQ4AudioprojVramBytes>,
    pub q4_audioproj_dims: Option<FnQ4AudioprojDims>,
    pub q4_audioproj_encode_mel: Option<FnQ4AudioprojEncodeMel>,
    pub q4_whisper_load_encoder: Option<FnQ4WhisperLoadEncoder>,

    // Per-Request Pre-Hadamard LoRA (`q4_lora_*`)
    pub q4_lora_register: Option<FnQ4LoraRegister>,
    pub q4_lora_set_tensor: Option<FnQ4LoraSetTensor>,
    pub q4_lora_set_slot_scale: Option<FnQ4LoraSetSlotScale>,
    pub q4_lora_clear_slot: Option<FnQ4LoraClearSlot>,
    pub q4_lora_slot_has_active: Option<FnQ4LoraSlotHasActive>,
    pub q4_lora_graph_ready: Option<FnQ4PkvEnabled>,
    pub q4_lora_unregister: Option<FnQ4LoraUnregister>,
    pub q4_lora_max_adapters: Option<FnQ4LoraMaxAdapters>,

    // DeepSeek-V4 / V4.1 (`dsv4_*`)
    pub dsv4_configure: Option<FnDsv4Configure>,
    pub dsv4_set_layer_arrays: Option<FnDsv4SetLayerArrays>,

    // Must remain last so the shared library stays mapped while any fn pointers exist.
    _lib: Library,
}

// SAFETY: Resolved function pointers and `libloading::Library` are immutable after load.
unsafe impl Send for AwzealLib {}
unsafe impl Sync for AwzealLib {}

impl std::fmt::Debug for AwzealLib {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AwzealLib")
            .field("path", &self.path)
            .field("has_pkv", &self.q4_pkv_enabled.is_some())
            .field("has_spec", &self.q4_spec_step.is_some())
            .field("has_sam", &self.q4_sam_create.is_some())
            .field("has_df2", &self.q4_df2_init.is_some())
            .field("has_mtp", &self.q4_mtp_init.is_some())
            .field("has_mmproj", &self.q4_mmproj_load.is_some())
            .field("has_lora", &self.q4_lora_register.is_some())
            .field("has_moe_routing", &self.q4_set_moe_routing.is_some())
            .finish()
    }
}

impl AwzealLib {
    /// Dynamically load `libawzeal_qwen4_v2.so` from `path` and bind all exported `extern "C"` symbols.
    ///
    /// If `LD_LIBRARY_PATH` is unset in a CUDA container and initial `dlopen` fails on `libcublas.so.12`,
    /// automatically attempts to preload `libcublasLt.so.12` / `libcublas.so.12` from standard CUDA paths
    /// with `RTLD_GLOBAL` before retrying.
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let path_buf = path.as_ref().to_path_buf();
        // SAFETY: Loading a verified native CUDA inference library into the Plane 1 process.
        let lib = match unsafe { Library::new(&path_buf) } {
            Ok(l) => l,
            Err(first_err) => {
                let err_msg = first_err.to_string();
                if err_msg.contains("libcublas") || err_msg.contains("libcudart") {
                    for dir in [
                        "/usr/local/cuda/lib64",
                        "/usr/local/cuda-12.9/lib64",
                        "/usr/local/cuda-12.8/lib64",
                        "/usr/local/cuda-12/lib64",
                    ] {
                        for dep in ["libcudart.so.12", "libcublasLt.so.12", "libcublas.so.12"] {
                            let cand = Path::new(dir).join(dep);
                            if cand.is_file() {
                                if let Ok(cstr) = CString::new(cand.to_string_lossy().as_bytes()) {
                                    unsafe {
                                        libc::dlopen(
                                            cstr.as_ptr(),
                                            libc::RTLD_LAZY | libc::RTLD_GLOBAL,
                                        );
                                    }
                                }
                            }
                        }
                    }
                    unsafe {
                        Library::new(&path_buf).map_err(|e| {
                            ZealError::Library(format!("dlopen({}) failed: {e}", path_buf.display()))
                        })?
                    }
                } else {
                    return Err(ZealError::Library(format!(
                        "dlopen({}) failed: {first_err}",
                        path_buf.display()
                    )));
                }
            }
        };

        unsafe {
            verify_abi_version(
                &lib,
                &path_buf,
                "q4_abi_version",
                b"q4_abi_version\0",
                EXPECTED_Q4_ABI_VERSION,
            )?;
            if let Some(u_ver) = load_opt::<FnQ4AbiVersion>(&lib, b"q4_unified_abi\0") {
                let actual = u_ver();
                if actual != EXPECTED_Q4_UNIFIED_ABI_VERSION {
                    return Err(ZealError::AbiMismatch {
                        lib: path_buf.display().to_string(),
                        expected: format!("q4_unified_abi=={EXPECTED_Q4_UNIFIED_ABI_VERSION}"),
                        actual: format!("{actual}"),
                    });
                }
            }
            let this = Self {
                path: path_buf,
                q4_create_v2: load_req(&lib, "q4_create_v2", b"q4_create_v2\0")?,
                q4_create: load_opt(&lib, b"q4_create\0"),
                q4_destroy_v2: load_opt(&lib, b"q4_destroy_v2\0"),
                q4_load_global: load_req(&lib, "q4_load_global", b"q4_load_global\0")?,
                q4_load_layer_tensor: load_req(&lib, "q4_load_layer_tensor", b"q4_load_layer_tensor\0")?,
                q4_capture_graph: load_req(&lib, "q4_capture_graph", b"q4_capture_graph\0")?,
                q4_prefill_chunk: load_req(&lib, "q4_prefill_chunk", b"q4_prefill_chunk\0")?,
                q4_prefill_mm_chunk: load_opt(&lib, b"q4_prefill_mm_chunk\0"),
                q4_set_slot_rope_delta: load_opt(&lib, b"q4_set_slot_rope_delta\0"),
                q4_batch_decode: load_req(&lib, "q4_batch_decode", b"q4_batch_decode\0")?,
                q4_batch_decode_sampled: load_req(&lib, "q4_batch_decode_sampled", b"q4_batch_decode_sampled\0")?,
                q4_sample_last_gpu: load_req(&lib, "q4_sample_last_gpu", b"q4_sample_last_gpu\0")?,
                q4_step: load_opt(&lib, b"q4_step\0"),
                q4_slot_reset: load_req(&lib, "q4_slot_reset", b"q4_slot_reset\0")?,
                q4_reset_state: load_opt(&lib, b"q4_reset_state\0"),
                q4_get_kv_stats: load_req(&lib, "q4_get_kv_stats", b"q4_get_kv_stats\0")?,
                q4_get_vram: load_req(&lib, "q4_get_vram", b"q4_get_vram\0")?,
                q4_get_logits: load_req(&lib, "q4_get_logits", b"q4_get_logits\0")?,
                q4_kv_format: load_opt(&lib, b"q4_kv_format\0"),
                q4_kv_page_bytes: load_opt(&lib, b"q4_kv_page_bytes\0"),
                q4_set_n_experts: load_opt(&lib, b"q4_set_n_experts\0"),
                q4_get_n_experts: load_opt(&lib, b"q4_get_n_experts\0"),
                q4_set_ple_type: load_opt(&lib, b"q4_set_ple_type\0"),
                q4_get_ple_type: load_opt(&lib, b"q4_get_ple_type\0"),
                q4_ple_row_bytes: load_opt(&lib, b"q4_ple_row_bytes\0"),
                q4_dequant_ple_test: load_opt(&lib, b"q4_dequant_ple_test\0"),
                q4_moe_routing_abi: load_opt(&lib, b"q4_moe_routing_abi\0"),
                q4_set_moe_routing: load_opt(&lib, b"q4_set_moe_routing\0"),
                q4_get_moe_routing: load_opt(&lib, b"q4_get_moe_routing\0"),
                q4_get_default_moe_routing: load_opt(&lib, b"q4_get_default_moe_routing\0"),
                q4_reset_moe_routing: load_opt(&lib, b"q4_reset_moe_routing\0"),
                q4_routing_graph_slots_used: load_opt(&lib, b"q4_routing_graph_slots_used\0"),
                q4_dynexp_abi: load_opt(&lib, b"q4_dynexp_abi\0"),
                q4_unified_abi: load_opt(&lib, b"q4_unified_abi\0"),
                q4_unified_features: load_opt(&lib, b"q4_unified_features\0"),
                q4_lb2_v3_abi: load_opt(&lib, b"q4_lb2_v3_abi\0"),
                q4_route_stats_enable: load_opt(&lib, b"q4_route_stats_enable\0"),
                q4_route_stats_reset: load_opt(&lib, b"q4_route_stats_reset\0"),
                q4_route_stats_get: load_opt(&lib, b"q4_route_stats_get\0"),

                q4_pkv_enabled: load_opt(&lib, b"q4_pkv_enabled\0"),
                q4_pkv_fork: load_opt(&lib, b"q4_pkv_fork\0"),
                q4_pkv_insert: load_opt(&lib, b"q4_pkv_insert\0"),
                q4_pkv_insert_keyed: load_opt(&lib, b"q4_pkv_insert_keyed\0"),
                q4_pkv_lookup: load_opt(&lib, b"q4_pkv_lookup\0"),
                q4_pkv_lookup_keyed: load_opt(&lib, b"q4_pkv_lookup_keyed\0"),
                q4_pkv_restore: load_opt(&lib, b"q4_pkv_restore\0"),
                q4_pkv_evict: load_opt(&lib, b"q4_pkv_evict\0"),
                q4_pkv_stats: load_opt(&lib, b"q4_pkv_stats\0"),
                q4_pkv_slot_pages: load_opt(&lib, b"q4_pkv_slot_pages\0"),
                q4_pkv_page_refs: load_opt(&lib, b"q4_pkv_page_refs\0"),
                q4_pkv_cow_write_pages: load_opt(&lib, b"q4_pkv_cow_write_pages\0"),
                q4_pkv_page_hash: load_opt(&lib, b"q4_pkv_page_hash\0"),
                q4_pkv_export_entry_size: load_opt(&lib, b"q4_pkv_export_entry_size\0"),
                q4_pkv_entry_meta: load_opt(&lib, b"q4_pkv_entry_meta\0"),
                q4_pkv_export_entry: load_opt(&lib, b"q4_pkv_export_entry\0"),
                q4_pkv_import_entry: load_opt(&lib, b"q4_pkv_import_entry\0"),

                q4_df2_init: load_opt(&lib, b"q4_df2_init\0"),
                q4_df2_set_cap_layers: load_opt(&lib, b"q4_df2_set_cap_layers\0"),
                q4_df2_load_tensor: load_opt(&lib, b"q4_df2_load_tensor\0"),
                q4_df2_finalize: load_opt(&lib, b"q4_df2_finalize\0"),
                q4_df2_is_ready: load_opt(&lib, b"q4_df2_is_ready\0"),
                q4_df2_weight_bytes: load_opt(&lib, b"q4_df2_weight_bytes\0"),
                q4_df2_free: load_opt(&lib, b"q4_df2_free\0"),
                q4_df2_propose: load_opt(&lib, b"q4_df2_propose\0"),
                q4_df2_debug_forward: load_opt(&lib, b"q4_df2_debug_forward\0"),
                q4_df2_debug_capture: load_opt(&lib, b"q4_df2_debug_capture\0"),

                q4_spec_init: load_opt(&lib, b"q4_spec_init\0"),
                q4_spec_free: load_opt(&lib, b"q4_spec_free\0"),
                q4_spec_verify: load_opt(&lib, b"q4_spec_verify\0"),
                q4_spec_commit: load_opt(&lib, b"q4_spec_commit\0"),
                q4_spec_step: load_opt(&lib, b"q4_spec_step\0"),
                q4_spec_self_draft_step: load_opt(&lib, b"q4_spec_self_draft_step\0"),
                q4_spec_stats: load_opt(&lib, b"q4_spec_stats\0"),
                q4_spec_state_floats: load_opt(&lib, b"q4_spec_state_floats\0"),
                q4_spec_dump_state: load_opt(&lib, b"q4_spec_dump_state\0"),
                q4_spec_get_logits: load_opt(&lib, b"q4_spec_get_logits\0"),

                q4_sam_create: load_opt(&lib, b"q4_sam_create\0"),
                q4_sam_free: load_opt(&lib, b"q4_sam_free\0"),
                q4_sam_reset: load_opt(&lib, b"q4_sam_reset\0"),
                q4_sam_append: load_opt(&lib, b"q4_sam_append\0"),
                q4_sam_load_idioms: load_opt(&lib, b"q4_sam_load_idioms\0"),
                q4_sam_propose: load_opt(&lib, b"q4_sam_propose\0"),

                q4_mtp_init: load_opt(&lib, b"q4_mtp_init\0"),
                q4_mtp_free: load_opt(&lib, b"q4_mtp_free\0"),
                q4_mtp_load_tensor: load_opt(&lib, b"q4_mtp_load_tensor\0"),
                q4_mtp_read_tensor: load_opt(&lib, b"q4_mtp_read_tensor\0"),
                q4_mtp_is_ready: load_opt(&lib, b"q4_mtp_is_ready\0"),
                q4_mtp_weight_bytes: load_opt(&lib, b"q4_mtp_weight_bytes\0"),
                q4_mtp_propose: load_opt(&lib, b"q4_mtp_propose\0"),
                q4_mtp_forward_debug: load_opt(&lib, b"q4_mtp_forward_debug\0"),
                q4_harvest_hidden_seq: load_opt(&lib, b"q4_harvest_hidden_seq\0"),

                q4_mmproj_load: load_opt(&lib, b"q4_mmproj_load\0")
                    .or_else(|| load_opt(&lib, b"dsv4_mmproj_load\0")),
                q4_mmproj_free: load_opt(&lib, b"q4_mmproj_free\0")
                    .or_else(|| load_opt(&lib, b"dsv4_mmproj_free\0")),
                q4_mmproj_ready: load_opt(&lib, b"q4_mmproj_ready\0")
                    .or_else(|| load_opt(&lib, b"dsv4_mmproj_ready\0")),
                q4_mmproj_is_pixtral: load_opt(&lib, b"q4_mmproj_is_pixtral\0")
                    .or_else(|| load_opt(&lib, b"awzeal_mmproj_is_pixtral\0")),
                q4_mmproj_vram_bytes: load_opt(&lib, b"q4_mmproj_vram_bytes\0")
                    .or_else(|| load_opt(&lib, b"dsv4_mmproj_vram_bytes\0")),
                q4_mmproj_dims: load_opt(&lib, b"q4_mmproj_dims\0")
                    .or_else(|| load_opt(&lib, b"dsv4_mmproj_dims\0")),
                q4_mmproj_encode_rgb: load_opt(&lib, b"q4_mmproj_encode_rgb\0")
                    .or_else(|| load_opt(&lib, b"dsv4_mmproj_encode_rgb\0")),

                q4_audioproj_load: load_opt(&lib, b"q4_audioproj_load\0")
                    .or_else(|| load_opt(&lib, b"dsv4_audioproj_load\0")),
                q4_audioproj_free: load_opt(&lib, b"q4_audioproj_free\0")
                    .or_else(|| load_opt(&lib, b"dsv4_audioproj_free\0")),
                q4_audioproj_ready: load_opt(&lib, b"q4_audioproj_ready\0")
                    .or_else(|| load_opt(&lib, b"dsv4_audioproj_ready\0")),
                q4_audioproj_vram_bytes: load_opt(&lib, b"q4_audioproj_vram_bytes\0")
                    .or_else(|| load_opt(&lib, b"dsv4_audioproj_vram_bytes\0")),
                q4_audioproj_dims: load_opt(&lib, b"q4_audioproj_dims\0")
                    .or_else(|| load_opt(&lib, b"dsv4_audioproj_dims\0")),
                q4_audioproj_encode_mel: load_opt(&lib, b"q4_audioproj_encode_mel\0")
                    .or_else(|| load_opt(&lib, b"dsv4_audioproj_encode_mel\0")),
                q4_whisper_load_encoder: load_opt(&lib, b"q4_whisper_load_encoder\0")
                    .or_else(|| load_opt(&lib, b"dsv4_whisper_load_encoder\0")),

                q4_lora_register: load_opt(&lib, b"q4_lora_register\0"),
                q4_lora_set_tensor: load_opt(&lib, b"q4_lora_set_tensor\0"),
                q4_lora_set_slot_scale: load_opt(&lib, b"q4_lora_set_slot_scale\0"),
                q4_lora_clear_slot: load_opt(&lib, b"q4_lora_clear_slot\0"),
                q4_lora_slot_has_active: load_opt(&lib, b"q4_lora_slot_has_active\0"),
                q4_lora_graph_ready: load_opt(&lib, b"q4_lora_graph_ready\0"),
                q4_lora_unregister: load_opt(&lib, b"q4_lora_unregister\0"),
                q4_lora_max_adapters: load_opt(&lib, b"q4_lora_max_adapters\0"),

                dsv4_configure: load_opt(&lib, b"dsv4_configure\0"),
                dsv4_set_layer_arrays: load_opt(&lib, b"dsv4_set_layer_arrays\0"),

                _lib: lib,
            };
            Ok(Arc::new(this))
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Query compile-time unified ABI version (no GPU handle required).
    pub fn unified_abi(&self) -> Option<i32> {
        self.q4_unified_abi.map(|f| unsafe { f() })
    }

    /// Query compile-time dynexp ABI version (no GPU handle required).
    pub fn dynexp_abi(&self) -> Option<i32> {
        self.q4_dynexp_abi.map(|f| unsafe { f() })
    }

    /// Query compile-time dynamic MoE top-k / Eq. 4 routing ABI version (no GPU handle required).
    pub fn moe_routing_abi(&self) -> Option<i32> {
        self.q4_moe_routing_abi.map(|f| unsafe { f() })
    }

    /// Query compile-time LB2 v3 ABI version (no GPU handle required).
    pub fn lb2_v3_abi(&self) -> Option<i32> {
        self.q4_lb2_v3_abi.map(|f| unsafe { f() })
    }

    /// Query compile-time feature bits (`handle == NULL`).
    pub fn compile_time_features(&self) -> EngineFeatures {
        if let Some(f) = self.q4_unified_features {
            let bits = unsafe { f(std::ptr::null_mut()) };
            EngineFeatures::from_bits(bits, 256)
        } else {
            EngineFeatures {
                unified: false,
                prefix_kv: self.q4_pkv_enabled.is_some(),
                spec_api: self.q4_spec_step.is_some(),
                mmproj_api: self.q4_mmproj_load.is_some(),
                n_experts: 256,
                ..Default::default()
            }
        }
    }

    /// Query runtime feature bits for an active engine handle.
    ///
    /// # Safety
    /// `handle` must be null or a valid handle returned by `q4_create_v2`.
    pub unsafe fn features_for_handle(&self, handle: *mut c_void, n_experts: i32) -> EngineFeatures {
        if let Some(f) = self.q4_unified_features {
            let bits = f(handle);
            EngineFeatures::from_bits(bits, n_experts)
        } else {
            EngineFeatures {
                unified: false,
                prefix_kv: self.q4_pkv_enabled.is_some(),
                spec_api: self.q4_spec_step.is_some(),
                mmproj_api: self.q4_mmproj_load.is_some(),
                n_experts,
                ..Default::default()
            }
        }
    }

    /// Query free and total VRAM bytes on the current CUDA device.
    pub fn vram_info(&self) -> (usize, usize) {
        let mut free_b: usize = 0;
        let mut total_b: usize = 0;
        unsafe {
            (self.q4_get_vram)(&mut free_b, &mut total_b);
        }
        (free_b, total_b)
    }

    /// Number of float32 elements in one slot's recurrent checkpoint state (`q4_spec_state_floats`).
    pub fn spec_state_floats(&self) -> Option<usize> {
        self.q4_spec_state_floats.map(|f| unsafe { f() })
    }

    /// Create a CPU-only C Suffix Automaton drafter (`q4_sam_create`). Zero GPU usage.
    pub fn create_sam(self: &Arc<Self>, max_ctx_hint: i32) -> Result<SamDrafter> {
        SamDrafter::new(Arc::clone(self), max_ctx_hint)
    }
}

// ---------------------------------------------------------------------------
// Safe RAII wrapper for C Suffix Automaton (`q4_sam_*`) — pure CPU!
// ---------------------------------------------------------------------------

/// RAII wrapper around `q4_sam_*` O(1) Suffix Automaton drafter (CPU-only, zero VRAM).
pub struct SamDrafter {
    lib: Arc<AwzealLib>,
    ptr: *mut c_void,
    n_seen: usize,
}

// SAFETY: `SpecSAM` is heap-allocated plain C state with no thread-local affinity.
unsafe impl Send for SamDrafter {}

impl SamDrafter {
    pub fn new(lib: Arc<AwzealLib>, max_ctx_hint: i32) -> Result<Self> {
        let create = lib.q4_sam_create.ok_or(ZealError::MissingSymbol("q4_sam_create"))?;
        let ptr = unsafe { create(max_ctx_hint.max(64)) };
        if ptr.is_null() {
            return Err(ZealError::NullHandle { func: "q4_sam_create" });
        }
        Ok(Self { lib, ptr, n_seen: 0 })
    }

    pub fn n_seen(&self) -> usize {
        self.n_seen
    }

    pub fn reset(&mut self) {
        if let Some(f) = self.lib.q4_sam_reset {
            unsafe { f(self.ptr) };
        }
        self.n_seen = 0;
    }

    pub fn append(&mut self, toks: &[i32]) -> Result<()> {
        if toks.is_empty() {
            return Ok(());
        }
        let f = self.lib.q4_sam_append.ok_or(ZealError::MissingSymbol("q4_sam_append"))?;
        let rc = unsafe { f(self.ptr, toks.as_ptr(), toks.len() as c_int) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_sam_append",
                rc: rc as i64,
            });
        }
        self.n_seen += toks.len();
        Ok(())
    }

    pub fn load_idioms(&mut self, sequences: &[Vec<i32>]) -> Result<()> {
        if sequences.is_empty() {
            return Ok(());
        }
        let f = self
            .lib
            .q4_sam_load_idioms
            .ok_or(ZealError::MissingSymbol("q4_sam_load_idioms"))?;
        let mut flat = Vec::new();
        let mut lens = Vec::with_capacity(sequences.len());
        for seq in sequences {
            if !seq.is_empty() {
                flat.extend_from_slice(seq);
                lens.push(seq.len() as i32);
            }
        }
        if lens.is_empty() {
            return Ok(());
        }
        let rc = unsafe { f(self.ptr, flat.as_ptr(), lens.as_ptr(), lens.len() as c_int) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_sam_load_idioms",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    /// Propose up to `max_draft` tokens (clamped to 32).
    /// Pass `ewma_alpha < 0.0` for ungated mode, or `>= 0.0` for adaptive confidence-calibrated mode.
    pub fn propose(
        &mut self,
        max_draft: i32,
        min_ctx_len: i32,
        ewma_alpha: f32,
    ) -> Result<(Vec<i32>, SamProposeMeta)> {
        if max_draft <= 0 {
            return Ok((Vec::new(), SamProposeMeta::default()));
        }
        let f = self.lib.q4_sam_propose.ok_or(ZealError::MissingSymbol("q4_sam_propose"))?;
        let cap = max_draft.min(32);
        let mut out_draft = [0i32; 32];
        let mut meta3 = [0i32; 3];
        let n = unsafe {
            f(
                self.ptr,
                cap,
                min_ctx_len.max(1),
                ewma_alpha,
                out_draft.as_mut_ptr(),
                meta3.as_mut_ptr(),
            )
        };
        let meta = SamProposeMeta {
            match_len: meta3[0],
            occ_count: meta3[1],
            source: meta3[2],
        };
        if n <= 0 {
            return Ok((Vec::new(), meta));
        }
        Ok((out_draft[..(n as usize).min(32)].to_vec(), meta))
    }
}

impl Drop for SamDrafter {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Some(f) = self.lib.q4_sam_free {
                unsafe { f(self.ptr) };
            }
            self.ptr = std::ptr::null_mut();
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic library wrappers for Bonsai (`libawzeal_bonsai.so` + CUDA/Vulkan hooks)
// ---------------------------------------------------------------------------

pub struct BonsaiLib {
    path: PathBuf,
    pub bz_init: FnBzInit,
    pub bz_set_gpu_only_kv: Option<FnBzSetGpuOnlyKv>,
    pub bz_reset: FnBzReset,
    pub bz_stat: FnBzStat,
    pub bz_threads: FnBzThreads,
    pub bz_eval: FnBzEval,
    pub bz_embed_ids: FnBzEmbedIds,
    pub bz_eval_emb: Option<FnBzEvalEmb>,
    pub bz_eval_mm: Option<FnBzEvalMm>,
    pub bz_set_rope_delta: Option<FnBzSetRopeDelta>,
    pub bz_eval_mm_ex: Option<FnBzEvalMmEx>,
    pub bz_embed_mm_step: Option<FnBzEmbedMmStep>,
    pub bz_argmax: FnBzArgmax,
    pub bz_fill_model_desc: FnBzFillModelDesc,
    pub bz_set_gpu_hooks: FnBzSetGpuHooks,
    pub bz_lora_register: Option<FnBzLoraRegister>,
    pub bz_lora_set_tensor: Option<FnBzLoraSetTensor>,
    pub bz_lora_set_scale: Option<FnBzLoraSetScale>,
    pub bz_lora_unregister: Option<FnBzLoraUnregister>,
    pub bz_lora_max_adapters: Option<FnBzLoraMaxAdapters>,
    pub bz_lora_clear_all: Option<FnBzLoraClearAll>,
    _lib: Library,
}

unsafe impl Send for BonsaiLib {}
unsafe impl Sync for BonsaiLib {}

impl BonsaiLib {
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let path_buf = path.as_ref().to_path_buf();
        let lib = unsafe {
            Library::new(&path_buf)
                .map_err(|e| ZealError::Library(format!("dlopen({}) failed: {e}", path_buf.display())))?
        };
        unsafe {
            verify_abi_version(
                &lib,
                &path_buf,
                "bz_abi_version",
                b"bz_abi_version\0",
                EXPECTED_BZ_ABI_VERSION,
            )?;
            match load_opt::<FnBzAbiStructSizes>(&lib, b"bz_abi_struct_sizes\0") {
                Some(fn_sizes) => {
                    let (mut wt, mut layer, mut model, mut gpu_hooks) = (0usize, 0usize, 0usize, 0usize);
                    let rc = fn_sizes(&mut wt, &mut layer, &mut model, &mut gpu_hooks);
                    let exp = (
                        std::mem::size_of::<BzWtDesc>(),
                        std::mem::size_of::<BzLayerDesc>(),
                        std::mem::size_of::<BzModelDesc>(),
                        std::mem::size_of::<BzGpuHooks>(),
                    );
                    if rc != 0 || (wt, layer, model, gpu_hooks) != exp {
                        return Err(ZealError::AbiMismatch {
                            lib: path_buf.display().to_string(),
                            expected: format!("struct_sizes={exp:?}"),
                            actual: format!("rc={rc}, sizes=({wt}, {layer}, {model}, {gpu_hooks})"),
                        });
                    }
                }
                None if allow_legacy_unversioned_abi() => {}
                None => {
                    return Err(ZealError::AbiMismatch {
                        lib: path_buf.display().to_string(),
                        expected: "bz_abi_struct_sizes symbol".to_string(),
                        actual: "missing symbol `bz_abi_struct_sizes`".to_string(),
                    });
                }
            }
            let bz_set_gpu_hooks = load_opt(&lib, b"bz_set_gpu_hooks\0")
                .or_else(|| load_opt(&lib, b"bonsai_set_gpu_hooks\0"))
                .ok_or(ZealError::MissingSymbol("bz_set_gpu_hooks"))?;
            Ok(Arc::new(Self {
                path: path_buf,
                bz_init: load_req(&lib, "bz_init", b"bz_init\0")?,
                bz_set_gpu_only_kv: load_opt(&lib, b"bz_set_gpu_only_kv\0"),
                bz_reset: load_req(&lib, "bz_reset", b"bz_reset\0")?,
                bz_stat: load_req(&lib, "bz_stat", b"bz_stat\0")?,
                bz_threads: load_req(&lib, "bz_threads", b"bz_threads\0")?,
                bz_eval: load_req(&lib, "bz_eval", b"bz_eval\0")?,
                bz_embed_ids: load_req(&lib, "bz_embed_ids", b"bz_embed_ids\0")?,
                bz_eval_emb: load_opt(&lib, b"bz_eval_emb\0"),
                bz_eval_mm: load_opt(&lib, b"bz_eval_mm\0"),
                bz_set_rope_delta: load_opt(&lib, b"bz_set_rope_delta\0"),
                bz_eval_mm_ex: load_opt(&lib, b"bz_eval_mm_ex\0"),
                bz_embed_mm_step: load_opt(&lib, b"bz_embed_mm_step\0"),
                bz_argmax: load_req(&lib, "bz_argmax", b"bz_argmax\0")?,
                bz_fill_model_desc: load_req(&lib, "bz_fill_model_desc", b"bz_fill_model_desc\0")?,
                bz_set_gpu_hooks,
                bz_lora_register: load_opt(&lib, b"bz_lora_register\0"),
                bz_lora_set_tensor: load_opt(&lib, b"bz_lora_set_tensor\0"),
                bz_lora_set_scale: load_opt(&lib, b"bz_lora_set_scale\0"),
                bz_lora_unregister: load_opt(&lib, b"bz_lora_unregister\0"),
                bz_lora_max_adapters: load_opt(&lib, b"bz_lora_max_adapters\0"),
                bz_lora_clear_all: load_opt(&lib, b"bz_lora_clear_all\0"),
                _lib: lib,
            }))
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

pub struct BonsaiGpuLib {
    path: PathBuf,
    pub awzeal_cuda_init: Option<FnAwzealCudaInit>,
    pub awzeal_cuda_attach_model: Option<FnAwzealCudaAttachModel>,
    pub awzeal_cuda_set_kv_fp16: Option<FnAwzealCudaSetKvFp16>,
    pub awzeal_vulkan_init: Option<FnAwzealVulkanInit>,
    pub awzeal_vulkan_device_name: Option<FnAwzealVulkanDeviceName>,
    pub awzeal_cuda_num_slots: Option<FnAwzealCudaNumSlots>,
    pub awzeal_cuda_slot_reset: Option<FnAwzealCudaSlotReset>,
    pub awzeal_cuda_slot_set_rope_delta: Option<FnAwzealCudaSlotSetRopeDelta>,
    pub awzeal_cuda_slot_prefill_ex: Option<FnAwzealCudaSlotPrefillEx>,
    pub awzeal_cuda_batch_step: Option<FnAwzealCudaBatchStep>,
    pub awzeal_cuda_read_logits: Option<FnAwzealCudaReadLogits>,
    pub awzeal_cuda_batch_sample: Option<FnAwzealCudaBatchSample>,
    pub awzeal_cuda_sample_logits: Option<FnAwzealCudaSampleLogits>,
    pub awzeal_cuda_lora_register: Option<FnBzLoraRegister>,
    pub awzeal_cuda_lora_set_tensor: Option<FnBzLoraSetTensor>,
    pub awzeal_cuda_lora_set_scale: Option<FnBzLoraSetScale>,
    pub awzeal_cuda_lora_unregister: Option<FnBzLoraUnregister>,
    pub awzeal_cuda_lora_max_adapters: Option<FnBzLoraMaxAdapters>,
    pub awzeal_cuda_lora_clear: Option<FnBzLoraClearAll>,
    pub bz_whisper_load_encoder: Option<FnBzWhisperLoadEncoder>,
    pub bz_audioproj_load: Option<FnBzAudioprojLoad>,
    pub bz_audioproj_free: Option<FnBzAudioprojFree>,
    pub bz_audioproj_ready: Option<FnBzAudioprojReady>,
    pub bz_audioproj_vram_bytes: Option<FnBzAudioprojVramBytes>,
    pub bz_audioproj_dims: Option<FnBzAudioprojDims>,
    pub bz_audioproj_encode_mel: Option<FnBzAudioprojEncodeMel>,
    pub bz_mmproj_load: Option<FnBzMmprojLoad>,
    pub bz_mmproj_free: Option<FnBzMmprojFree>,
    pub bz_mmproj_ready: Option<FnBzMmprojReady>,
    pub bz_mmproj_is_pixtral: Option<FnBzMmprojIsPixtral>,
    pub bz_mmproj_vram_bytes: Option<FnBzMmprojVramBytes>,
    pub bz_mmproj_dims: Option<FnBzMmprojDims>,
    pub bz_mmproj_encode_rgb: Option<FnBzMmprojEncodeRgb>,
    _lib: Library,
}

unsafe impl Send for BonsaiGpuLib {}
unsafe impl Sync for BonsaiGpuLib {}

impl BonsaiGpuLib {
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let path_buf = path.as_ref().to_path_buf();
        let lib = unsafe {
            Library::new(&path_buf)
                .map_err(|e| ZealError::Library(format!("dlopen({}) failed: {e}", path_buf.display())))?
        };
        unsafe {
            Ok(Arc::new(Self {
                path: path_buf,
                awzeal_cuda_init: load_opt(&lib, b"awzeal_cuda_init\0"),
                awzeal_cuda_attach_model: load_opt(&lib, b"awzeal_cuda_attach_model\0"),
                awzeal_cuda_set_kv_fp16: load_opt(&lib, b"awzeal_cuda_set_kv_fp16\0"),
                awzeal_vulkan_init: load_opt(&lib, b"awzeal_vulkan_init\0"),
                awzeal_vulkan_device_name: load_opt(&lib, b"awzeal_vulkan_device_name\0"),
                awzeal_cuda_num_slots: load_opt(&lib, b"awzeal_cuda_num_slots\0"),
                awzeal_cuda_slot_reset: load_opt(&lib, b"awzeal_cuda_slot_reset\0"),
                awzeal_cuda_slot_set_rope_delta: load_opt(&lib, b"awzeal_cuda_slot_set_rope_delta\0"),
                awzeal_cuda_slot_prefill_ex: load_opt(&lib, b"awzeal_cuda_slot_prefill_ex\0"),
                awzeal_cuda_batch_step: load_opt(&lib, b"awzeal_cuda_batch_step\0"),
                awzeal_cuda_read_logits: load_opt(&lib, b"awzeal_cuda_read_logits\0"),
                awzeal_cuda_batch_sample: load_opt(&lib, b"awzeal_cuda_batch_sample\0"),
                awzeal_cuda_sample_logits: load_opt(&lib, b"awzeal_cuda_sample_logits\0"),
                awzeal_cuda_lora_register: load_opt(&lib, b"awzeal_cuda_lora_register\0"),
                awzeal_cuda_lora_set_tensor: load_opt(&lib, b"awzeal_cuda_lora_set_tensor\0"),
                awzeal_cuda_lora_set_scale: load_opt(&lib, b"awzeal_cuda_lora_set_scale\0"),
                awzeal_cuda_lora_unregister: load_opt(&lib, b"awzeal_cuda_lora_unregister\0"),
                awzeal_cuda_lora_max_adapters: load_opt(&lib, b"awzeal_cuda_lora_max_adapters\0"),
                awzeal_cuda_lora_clear: load_opt(&lib, b"awzeal_cuda_lora_clear\0"),
                bz_whisper_load_encoder: load_opt(&lib, b"bz_whisper_load_encoder\0"),
                bz_audioproj_load: load_opt(&lib, b"bz_audioproj_load\0"),
                bz_audioproj_free: load_opt(&lib, b"bz_audioproj_free\0"),
                bz_audioproj_ready: load_opt(&lib, b"bz_audioproj_ready\0"),
                bz_audioproj_vram_bytes: load_opt(&lib, b"bz_audioproj_vram_bytes\0"),
                bz_audioproj_dims: load_opt(&lib, b"bz_audioproj_dims\0"),
                bz_audioproj_encode_mel: load_opt(&lib, b"bz_audioproj_encode_mel\0"),
                bz_mmproj_load: load_opt(&lib, b"bz_mmproj_load\0")
                    .or_else(|| load_opt(&lib, b"awzeal_mmproj_load\0")),
                bz_mmproj_free: load_opt(&lib, b"bz_mmproj_free\0")
                    .or_else(|| load_opt(&lib, b"awzeal_mmproj_free\0")),
                bz_mmproj_ready: load_opt(&lib, b"bz_mmproj_ready\0"),
                bz_mmproj_is_pixtral: load_opt(&lib, b"bz_mmproj_is_pixtral\0")
                    .or_else(|| load_opt(&lib, b"awzeal_mmproj_is_pixtral\0")),
                bz_mmproj_vram_bytes: load_opt(&lib, b"bz_mmproj_vram_bytes\0"),
                bz_mmproj_dims: load_opt(&lib, b"bz_mmproj_dims\0")
                    .or_else(|| load_opt(&lib, b"awzeal_mmproj_dims\0")),
                bz_mmproj_encode_rgb: load_opt(&lib, b"bz_mmproj_encode_rgb\0")
                    .or_else(|| load_opt(&lib, b"awzeal_mmproj_encode_rgb\0")),
                _lib: lib,
            }))
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

// ---------------------------------------------------------------------------
// Dynamic library wrapper: libawzeal_ple_cache.so
// ---------------------------------------------------------------------------

/// Dynamically loaded `libawzeal_ple_cache.so` (bounded SSD-LRU PLE cache, MADV_RANDOM mmap, C sampler).
pub struct PleCacheLib {
    path: PathBuf,
    pub ple_cache_create: FnPleCacheCreate,
    pub ple_cache_destroy: FnPleCacheDestroy,
    pub ple_cache_data_ptr: FnPleCacheDataPtr,
    pub ple_cache_total_slots: FnPleCacheTotalSlots,
    pub ple_cache_remap: FnPleCacheRemap,
    pub ple_cache_stats: FnPleCacheStats,
    pub awzeal_ple_cache_io_stats: Option<FnPleCacheIoStats>,
    pub ple_mmap_open: FnPleMmapOpen,
    pub ple_mmap_ptr: FnPleMmapPtr,
    pub ple_mmap_prefetch: Option<FnPleMmapPrefetch>,
    pub ple_mmap_drop_pages: FnPleMmapDropPages,
    pub ple_mmap_close: FnPleMmapClose,
    pub awzeal_sample_logits_f32: Option<FnAwzealSampleLogitsF32>,
    _lib: Library,
}

unsafe impl Send for PleCacheLib {}
unsafe impl Sync for PleCacheLib {}

impl std::fmt::Debug for PleCacheLib {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PleCacheLib")
            .field("path", &self.path)
            .field("has_mmap_prefetch", &self.ple_mmap_prefetch.is_some())
            .field("has_c_sampler", &self.awzeal_sample_logits_f32.is_some())
            .finish()
    }
}

impl PleCacheLib {
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let path_buf = path.as_ref().to_path_buf();
        let lib = unsafe {
            Library::new(&path_buf)
                .map_err(|e| ZealError::Library(format!("dlopen({}) failed: {e}", path_buf.display())))?
        };
        unsafe {
            verify_abi_version(
                &lib,
                &path_buf,
                "ple_cache_abi_version",
                b"ple_cache_abi_version\0",
                EXPECTED_PLE_CACHE_ABI_VERSION,
            )?;
            let this = Self {
                path: path_buf,
                ple_cache_create: load_req(&lib, "ple_cache_create", b"ple_cache_create\0")?,
                ple_cache_destroy: load_req(&lib, "ple_cache_destroy", b"ple_cache_destroy\0")?,
                ple_cache_data_ptr: load_req(&lib, "ple_cache_data_ptr", b"ple_cache_data_ptr\0")?,
                ple_cache_total_slots: load_req(&lib, "ple_cache_total_slots", b"ple_cache_total_slots\0")?,
                ple_cache_remap: load_req(&lib, "ple_cache_remap", b"ple_cache_remap\0")?,
                ple_cache_stats: load_req(&lib, "ple_cache_stats", b"ple_cache_stats\0")?,
                awzeal_ple_cache_io_stats: load_opt(&lib, b"awzeal_ple_cache_io_stats\0"),
                ple_mmap_open: load_req(&lib, "ple_mmap_open", b"ple_mmap_open\0")?,
                ple_mmap_ptr: load_req(&lib, "ple_mmap_ptr", b"ple_mmap_ptr\0")?,
                ple_mmap_prefetch: load_opt(&lib, b"ple_mmap_prefetch\0"),
                ple_mmap_drop_pages: load_req(&lib, "ple_mmap_drop_pages", b"ple_mmap_drop_pages\0")?,
                ple_mmap_close: load_req(&lib, "ple_mmap_close", b"ple_mmap_close\0")?,
                awzeal_sample_logits_f32: load_opt(&lib, b"awzeal_sample_logits_f32\0"),
                _lib: lib,
            };
            Ok(Arc::new(this))
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Invoke the C `awzeal_sample_logits_f32` sampler directly (useful for parity checks or optional C fast path).
    #[allow(clippy::too_many_arguments)]
    pub fn sample_logits_c(
        &self,
        logits: &[f32],
        greedy_id: i32,
        temperature: f32,
        top_p: f32,
        top_k: i32,
        min_p: f32,
        repetition_penalty: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
        hist_ids: &[i32],
        gen_ids: &[i32],
        seed: u64,
    ) -> Result<i32> {
        let f = self
            .awzeal_sample_logits_f32
            .ok_or(ZealError::MissingSymbol("awzeal_sample_logits_f32"))?;
        let hist_ptr = if hist_ids.is_empty() {
            std::ptr::null()
        } else {
            hist_ids.as_ptr()
        };
        let gen_ptr = if gen_ids.is_empty() {
            std::ptr::null()
        } else {
            gen_ids.as_ptr()
        };
        let tok = unsafe {
            f(
                logits.as_ptr(),
                logits.len() as i32,
                greedy_id,
                temperature,
                top_p,
                top_k,
                min_p,
                repetition_penalty,
                presence_penalty,
                frequency_penalty,
                hist_ptr,
                hist_ids.len() as i32,
                gen_ptr,
                gen_ids.len() as i32,
                seed,
            )
        };
        Ok(tok)
    }
}

/// RAII handle for C `AwzealPleCache` (4-way set-associative QD=8 parallel `pread` cache).
pub struct PleCacheHandle {
    lib: Arc<PleCacheLib>,
    ptr: *mut c_void,
    data_ptr: *mut c_void,
    total_slots: u32,
    row_bytes: u32,
}

unsafe impl Send for PleCacheHandle {}

impl PleCacheHandle {
    #[allow(clippy::too_many_arguments)]
    pub fn create(
        lib: Arc<PleCacheLib>,
        fd: c_int,
        dup_fd: bool,
        ple_file_off: u64,
        ple_nbytes: u64,
        row_bytes: u32,
        cache_bytes: u64,
        pin_window: u32,
        dontneed_every: u64,
    ) -> Result<Self> {
        let ptr = unsafe {
            (lib.ple_cache_create)(
                fd,
                if dup_fd { 1 } else { 0 },
                ple_file_off,
                ple_nbytes,
                row_bytes,
                cache_bytes,
                pin_window,
                dontneed_every,
            )
        };
        if ptr.is_null() {
            return Err(ZealError::NullHandle {
                func: "ple_cache_create",
            });
        }
        let data_ptr = unsafe { (lib.ple_cache_data_ptr)(ptr) };
        let total_slots = unsafe { (lib.ple_cache_total_slots)(ptr) };
        Ok(Self {
            lib,
            ptr,
            data_ptr,
            total_slots,
            row_bytes,
        })
    }

    pub fn data_ptr(&self) -> *const c_void {
        self.data_ptr as *const c_void
    }

    pub fn total_slots(&self) -> u32 {
        self.total_slots
    }

    pub fn row_bytes(&self) -> u32 {
        self.row_bytes
    }

    pub fn remap(&self, raw_ids: &[i32], out_slots: &mut [i32]) -> Result<()> {
        if raw_ids.len() != out_slots.len() {
            return Err(ZealError::InvalidArgument(format!(
                "ple_cache_remap length mismatch: raw_ids={} out_slots={}",
                raw_ids.len(),
                out_slots.len()
            )));
        }
        if raw_ids.is_empty() {
            return Ok(());
        }
        let rc = unsafe {
            (self.lib.ple_cache_remap)(
                self.ptr,
                raw_ids.as_ptr(),
                raw_ids.len() as c_int,
                out_slots.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "ple_cache_remap",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    pub fn stats(&self) -> PleCacheRawStats {
        let mut s = PleCacheRawStats::default();
        unsafe {
            (self.lib.ple_cache_stats)(
                self.ptr,
                &mut s.hits,
                &mut s.misses,
                &mut s.overflows,
                &mut s.evictions,
                &mut s.fadvise_drops,
                &mut s.ram_bytes,
                &mut s.capacity_slots,
            );
        }
        s
    }

    pub fn io_stats(&self) -> Option<PleCacheIoStats> {
        let f = self.lib.awzeal_ple_cache_io_stats?;
        let mut out = PleCacheIoStats::default();
        unsafe { f(self.ptr, &mut out) };
        Some(out)
    }
}

impl Drop for PleCacheHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.lib.ple_cache_destroy)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// RAII handle for C `AwzealPleMmap` (`MAP_SHARED` + `MADV_RANDOM`).
pub struct PleMmapHandle {
    lib: Arc<PleCacheLib>,
    ptr: *mut c_void,
    ple_ptr: *mut c_void,
    ple_nbytes: u64,
    page_sz: usize,
    prefetch_enabled: bool,
}

unsafe impl Send for PleMmapHandle {}
unsafe impl Sync for PleMmapHandle {}

impl PleMmapHandle {
    pub fn open(lib: Arc<PleCacheLib>, fd: c_int, ple_file_off: u64, ple_nbytes: u64) -> Result<Self> {
        let ptr = unsafe { (lib.ple_mmap_open)(fd, ple_file_off, ple_nbytes) };
        if ptr.is_null() {
            return Err(ZealError::NullHandle {
                func: "ple_mmap_open",
            });
        }
        let ple_ptr = unsafe { (lib.ple_mmap_ptr)(ptr) };
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_sz = if ps > 0 { ps as usize } else { 4096 };
        Ok(Self {
            lib,
            ptr,
            ple_ptr,
            ple_nbytes,
            page_sz,
            prefetch_enabled: crate::ple::ple_mmap_prefetch_env_enabled(),
        })
    }

    pub fn data_ptr(&self) -> *const c_void {
        self.ple_ptr as *const c_void
    }

    pub fn nbytes(&self) -> u64 {
        self.ple_nbytes
    }

    /// Issue async `MADV_WILLNEED` prefetch for all pages backing `raw_ids` (each `row_bytes` wide).
    /// Uses C `ple_mmap_prefetch` when exported by `libawzeal_ple_cache.so`, falling back to
    /// direct `libc::madvise` so older `.so` deployments also benefit.
    pub fn prefetch(&self, raw_ids: &[i32], row_bytes: u32) -> i32 {
        if raw_ids.is_empty() || row_bytes == 0 || !self.prefetch_enabled {
            return 0;
        }
        if let Some(f) = self.lib.ple_mmap_prefetch {
            return unsafe { f(self.ptr, raw_ids.as_ptr(), raw_ids.len() as c_int, row_bytes) };
        }
        crate::ple::prefetch_mmap_rows(
            self.ple_ptr as *const u8,
            self.ple_nbytes,
            raw_ids,
            row_bytes,
            self.page_sz,
        )
    }

    pub fn drop_pages(&self) -> i32 {
        unsafe { (self.lib.ple_mmap_drop_pages)(self.ptr) }
    }
}

impl Drop for PleMmapHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe { (self.lib.ple_mmap_close)(self.ptr) };
            self.ptr = std::ptr::null_mut();
        }
    }
}

/// Convert a Rust `&str` to `CString` cleanly.
pub(crate) fn to_cstring(s: &str) -> Result<CString> {
    CString::new(s).map_err(|_| ZealError::InvalidArgument(format!("interior NUL in string: {s:?}")))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bonsai_abi_structs_match_c_header_layout() {
        assert_eq!(std::mem::size_of::<BzWtDesc>(), 32);
        assert_eq!(std::mem::size_of::<BzLayerDesc>(), 408);
        assert_eq!(std::mem::size_of::<BzModelDesc>(), 26528);
        assert_eq!(std::mem::size_of::<BzGpuHooks>(), 80);
    }

    #[cfg(target_os = "linux")]
    fn compile_temp_so(tag: &str, c_src: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "zeal_ffi_abi_test_{}_{}",
            std::process::id(),
            tag
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        let c_path = dir.join("stub.c");
        let so_path = dir.join("libstub.so");
        std::fs::write(&c_path, c_src).expect("write stub.c");
        let status = std::process::Command::new("cc")
            .args(["-shared", "-fPIC", "-O2", "-o"])
            .arg(&so_path)
            .arg(&c_path)
            .status()
            .expect("invoke cc");
        assert!(status.success(), "cc failed for {tag}");
        so_path
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn injected_abi_version_bump_fails_closed_at_dlopen() {
        let bad_q4 = compile_temp_so("bad_q4", "int q4_abi_version(void) { return 999; }\n");
        let err = AwzealLib::load(&bad_q4).expect_err("mismatched q4 ABI must fail closed");
        assert!(matches!(err, ZealError::AbiMismatch { .. }), "got {err:?}");

        let bad_bz = compile_temp_so("bad_bz", "int bz_abi_version(void) { return 999; }\n");
        let err = match BonsaiLib::load(&bad_bz) {
            Err(e) => e,
            Ok(_) => panic!("mismatched bonsai ABI must fail closed"),
        };
        assert!(matches!(err, ZealError::AbiMismatch { .. }), "got {err:?}");

        let bad_bz_sz = compile_temp_so(
            "bad_bz_sz",
            "#include <stddef.h>\n\
             int bz_abi_version(void) { return 1; }\n\
             int bz_abi_struct_sizes(size_t *a, size_t *b, size_t *c, size_t *d) {\n\
               *a = 99; *b = 408; *c = 26528; *d = 80; return 0;\n\
             }\n",
        );
        let err = match BonsaiLib::load(&bad_bz_sz) {
            Err(e) => e,
            Ok(_) => panic!("mismatched bonsai struct sizes must fail closed"),
        };
        assert!(matches!(err, ZealError::AbiMismatch { .. }), "got {err:?}");

        let bad_ple = compile_temp_so(
            "bad_ple",
            "int ple_cache_abi_version(void) { return 42; }\n",
        );
        let err =
            PleCacheLib::load(&bad_ple).expect_err("mismatched ple_cache ABI must fail closed");
        assert!(matches!(err, ZealError::AbiMismatch { .. }), "got {err:?}");
    }
}
