//! Zero-PyTorch Rust FFI bindings for `libawzeal_superintelligence.so`.
//!
//! Wraps `src/cpu/awzeal_superintelligence.h` via dynamic `libloading::Library` so
//! `awzeal-d` serves `general.architecture == "superintelligence"` natively on CPU
//! with FP16 multi-slot KV caches and zero GPU/CUDA dependency.

use libloading::Library;
use std::ffi::CStr;
use std::os::raw::{c_char, c_float, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{Result, ZealError};

pub const DEFAULT_SUPERINTELLIGENCE_LIB_PATH: &str =
    "/opt/awzeal/out-bonsai/libawzeal_superintelligence.so";

type FnSiCreate = unsafe extern "C" fn(
    *const c_char,
    c_int,
    c_int,
    c_int,
    *mut c_char,
    c_int,
) -> *mut c_void;
type FnSiDestroy = unsafe extern "C" fn(*mut c_void);
type FnSiI64 = unsafe extern "C" fn(*const c_void) -> i64;
type FnSiF32 = unsafe extern "C" fn(*const c_void) -> c_float;
type FnSiSlotReset = unsafe extern "C" fn(*mut c_void, c_int);
type FnSiSlotPos = unsafe extern "C" fn(*const c_void, c_int) -> c_int;
type FnSiKvStats = unsafe extern "C" fn(*const c_void, *mut c_int, *mut c_int) -> c_int;
type FnSiPrefillChunk = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const i32,
    c_int,
    c_int,
    c_int,
    *mut c_float,
) -> c_int;
type FnSiBatchDecode = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    *const c_int,
    *const i32,
    *const i32,
    *mut i32,
    *mut c_float,
) -> c_int;
type FnSiGetLogits = unsafe extern "C" fn(*const c_void, c_int, *mut c_float, c_int) -> c_int;
type FnSiArgmax = unsafe extern "C" fn(*const c_float, c_int) -> i32;

/// Dynamically loaded `libawzeal_superintelligence.so` function table.
pub struct SuperintelligenceLib {
    _lib: Library,
    path: PathBuf,
    pub si_create: FnSiCreate,
    pub si_destroy: FnSiDestroy,
    pub si_n_vocab: FnSiI64,
    pub si_n_embd: FnSiI64,
    pub si_n_layer: FnSiI64,
    pub si_n_head: FnSiI64,
    pub si_n_head_kv: FnSiI64,
    pub si_max_ctx: FnSiI64,
    pub si_n_slots: FnSiI64,
    pub si_attn_res_block_size: FnSiI64,
    pub si_sliding_window: FnSiI64,
    pub si_logit_softcap: FnSiF32,
    pub si_slot_reset: FnSiSlotReset,
    pub si_slot_pos: FnSiSlotPos,
    pub si_kv_stats: FnSiKvStats,
    pub si_prefill_chunk: FnSiPrefillChunk,
    pub si_batch_decode: FnSiBatchDecode,
    pub si_get_logits: FnSiGetLogits,
    pub si_argmax: FnSiArgmax,
}

unsafe impl Send for SuperintelligenceLib {}
unsafe impl Sync for SuperintelligenceLib {}

impl SuperintelligenceLib {
    pub fn load(path: impl AsRef<Path>) -> Result<Arc<Self>> {
        let p = path.as_ref();
        let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
        let lib = unsafe { Library::new(&canon) }.map_err(|e| {
            ZealError::Library(format!("dlopen({}) failed: {e}", canon.display()))
        })?;

        unsafe {
            let si_create: FnSiCreate = *lib
                .get::<FnSiCreate>(b"si_create\0")
                .map_err(|_| ZealError::MissingSymbol("si_create"))?;
            let si_destroy: FnSiDestroy = *lib
                .get::<FnSiDestroy>(b"si_destroy\0")
                .map_err(|_| ZealError::MissingSymbol("si_destroy"))?;
            let si_n_vocab: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_n_vocab\0")
                .map_err(|_| ZealError::MissingSymbol("si_n_vocab"))?;
            let si_n_embd: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_n_embd\0")
                .map_err(|_| ZealError::MissingSymbol("si_n_embd"))?;
            let si_n_layer: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_n_layer\0")
                .map_err(|_| ZealError::MissingSymbol("si_n_layer"))?;
            let si_n_head: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_n_head\0")
                .map_err(|_| ZealError::MissingSymbol("si_n_head"))?;
            let si_n_head_kv: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_n_head_kv\0")
                .map_err(|_| ZealError::MissingSymbol("si_n_head_kv"))?;
            let si_max_ctx: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_max_ctx\0")
                .map_err(|_| ZealError::MissingSymbol("si_max_ctx"))?;
            let si_n_slots: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_n_slots\0")
                .map_err(|_| ZealError::MissingSymbol("si_n_slots"))?;
            let si_attn_res_block_size: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_attn_res_block_size\0")
                .map_err(|_| ZealError::MissingSymbol("si_attn_res_block_size"))?;
            let si_sliding_window: FnSiI64 = *lib
                .get::<FnSiI64>(b"si_sliding_window\0")
                .map_err(|_| ZealError::MissingSymbol("si_sliding_window"))?;
            let si_logit_softcap: FnSiF32 = *lib
                .get::<FnSiF32>(b"si_logit_softcap\0")
                .map_err(|_| ZealError::MissingSymbol("si_logit_softcap"))?;
            let si_slot_reset: FnSiSlotReset = *lib
                .get::<FnSiSlotReset>(b"si_slot_reset\0")
                .map_err(|_| ZealError::MissingSymbol("si_slot_reset"))?;
            let si_slot_pos: FnSiSlotPos = *lib
                .get::<FnSiSlotPos>(b"si_slot_pos\0")
                .map_err(|_| ZealError::MissingSymbol("si_slot_pos"))?;
            let si_kv_stats: FnSiKvStats = *lib
                .get::<FnSiKvStats>(b"si_kv_stats\0")
                .map_err(|_| ZealError::MissingSymbol("si_kv_stats"))?;
            let si_prefill_chunk: FnSiPrefillChunk = *lib
                .get::<FnSiPrefillChunk>(b"si_prefill_chunk\0")
                .map_err(|_| ZealError::MissingSymbol("si_prefill_chunk"))?;
            let si_batch_decode: FnSiBatchDecode = *lib
                .get::<FnSiBatchDecode>(b"si_batch_decode\0")
                .map_err(|_| ZealError::MissingSymbol("si_batch_decode"))?;
            let si_get_logits: FnSiGetLogits = *lib
                .get::<FnSiGetLogits>(b"si_get_logits\0")
                .map_err(|_| ZealError::MissingSymbol("si_get_logits"))?;
            let si_argmax: FnSiArgmax = *lib
                .get::<FnSiArgmax>(b"si_argmax\0")
                .map_err(|_| ZealError::MissingSymbol("si_argmax"))?;

            Ok(Arc::new(Self {
                _lib: lib,
                path: canon,
                si_create,
                si_destroy,
                si_n_vocab,
                si_n_embd,
                si_n_layer,
                si_n_head,
                si_n_head_kv,
                si_max_ctx,
                si_n_slots,
                si_attn_res_block_size,
                si_sliding_window,
                si_logit_softcap,
                si_slot_reset,
                si_slot_pos,
                si_kv_stats,
                si_prefill_chunk,
                si_batch_decode,
                si_get_logits,
                si_argmax,
            }))
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }
}

pub fn c_err_to_string(buf: &[c_char]) -> String {
    let bytes = unsafe { CStr::from_ptr(buf.as_ptr()) }.to_bytes();
    String::from_utf8_lossy(bytes).into_owned()
}
