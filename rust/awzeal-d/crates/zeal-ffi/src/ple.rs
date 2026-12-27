//! Exact Qwen4 Layer-1 Per-Layer Embedding (PLE) n-gram row hashing & residency management.
//!
//! Matches `awzeal_qwen4_v2_serve.py::ple_rows_for_step` / `ple_rows_for_slice`
//! and `awzeal_ple_cache.py` (`ram`, `ssd-lru`, `mmap`) bit-for-bit.

use std::ffi::c_void;
use std::fs::File;
use std::os::fd::RawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::error::{Result, ZealError};
use crate::ffi::{PleCacheHandle, PleCacheIoStats, PleCacheLib, PleCacheRawStats, PleMmapHandle};
use crate::gguf::{GgufFile, MmapRegion};

/// Default Q5_0 PLE row width: 4 x `block_q5_0` (22 B) = 88 bytes per head row (128 dims).
pub const DEFAULT_PLE_ROW_BYTES: u32 = 88;

/// GGML tensor type ID for `Q5_0` (legacy default PLE format).
pub const GGML_TYPE_Q5_0: u32 = 6;

/// Default `POSIX_FADV_DONTNEED` miss cadence for small-RAM laptop SSD-LRU caches (`< 1024 MiB`).
pub const SMALL_CACHE_DONTNEED_EVERY: u64 = 65_536;

/// Resolve `dontneed_every` for `PleTable::open_ssd_lru`:
/// - Honors explicit `AWZEAL_PLE_DONTNEED_EVERY` env override (`0` disables full-file drops).
/// - Defaults to `0` when `ple_cache_mb >= 1024` so large workstation/server caches do not call
///   `posix_fadvise(POSIX_FADV_DONTNEED)` across all 41 GB every 65k misses and thrash page cache.
/// - Preserves `65_536` for small-RAM laptop caches (`< 1024 MiB`).
pub fn resolve_ple_dontneed_every(ple_cache_mb: usize, env_override: Option<&str>) -> u64 {
    if let Some(raw) = env_override {
        if let Ok(v) = raw.trim().parse::<u64>() {
            return v;
        }
    }
    if ple_cache_mb >= 1024 {
        0
    } else {
        SMALL_CACHE_DONTNEED_EVERY
    }
}

/// Whether async `MADV_WILLNEED` mmap prefetch is enabled (`AWZEAL_PLE_MMAP_PREFETCH`, default `true`).
pub(crate) fn ple_mmap_prefetch_env_enabled() -> bool {
    match std::env::var("AWZEAL_PLE_MMAP_PREFETCH") {
        Ok(v) => !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "false" | "off" | "no"
        ),
        Err(_) => true,
    }
}

/// Direct `libc::madvise(..., MADV_WILLNEED)` async prefetch fallback for `MmapDirect`
/// (and `MmapLib` when running against an older `libawzeal_ple_cache.so` without `ple_mmap_prefetch`).
pub(crate) fn prefetch_mmap_rows(
    ple_ptr: *const u8,
    ple_nbytes: u64,
    raw_ids: &[i32],
    row_bytes: u32,
    page_sz: usize,
) -> i32 {
    if ple_ptr.is_null() || ple_nbytes == 0 || raw_ids.is_empty() || row_bytes == 0 {
        return 0;
    }
    let ps = if page_sz > 0 { page_sz } else { 4096 };
    let pmask = ps - 1;
    let total_rows = ple_nbytes / (row_bytes as u64);
    if total_rows == 0 {
        return 0;
    }
    let ple_addr = ple_ptr as usize;
    let base_addr = ple_addr & !pmask;
    let end_addr = ple_addr.saturating_add(ple_nbytes as usize);

    let mut seen = [0usize; 64];
    let mut advised: i32 = 0;

    for &raw_id in raw_ids {
        let rid = raw_id as u32;
        if (rid as u64) >= total_rows {
            continue;
        }
        let row_start = ple_addr + (rid as usize) * (row_bytes as usize);
        let row_end = row_start + (row_bytes as usize);
        let p_start = (row_start & !pmask).max(base_addr);
        let p_end = (((row_end - 1) & !pmask) + ps).min(end_addr);
        if p_end <= p_start {
            continue;
        }
        let len = p_end - p_start;
        if len == ps {
            let h = (((p_start >> 12) ^ (p_start >> 18)).wrapping_mul(2_654_435_761usize)) & 63;
            let tag = p_start | 1;
            if seen[h] == tag {
                continue;
            }
            seen[h] = tag;
        }
        unsafe {
            libc::madvise(p_start as *mut c_void, len, libc::MADV_WILLNEED);
        }
        advised += 1;
    }
    advised
}

/// Exact byte width of one 128-dim PLE head row for a supported GGML tensor type.
pub fn ple_row_bytes_for_ggml_type(ggml_type: u32) -> Result<u32> {
    match ggml_type {
        0 => Ok(512),  // F32: 128 * 4
        1 => Ok(256),  // F16: 128 * 2
        6 => Ok(88),   // Q5_0: 4 * 22
        7 => Ok(96),   // Q5_1: 4 * 24
        8 => Ok(136),  // Q8_0: 4 * 34
        20 => Ok(72),  // IQ4_NL: 4 * 18
        30 => Ok(256), // BF16: 128 * 2
        145 => Ok(40), // PTQ2_A32: 4 * 10 (g=32 asymmetric 2-bit)
        other => Err(ZealError::InvalidGguf(format!(
            "unsupported per_layer_token_embd.weight ggml_type={other}; supported: Q5_0(6), Q5_1(7), Q8_0(8), IQ4_NL(20), BF16(30), F16(1), F32(0), PTQ2_A32(145)"
        ))),
    }
}

/// Human-readable GGML dtype label for a PLE tensor type ID.
pub fn ple_type_name(ggml_type: u32) -> &'static str {
    match ggml_type {
        0 => "F32",
        1 => "F16",
        6 => "Q5_0",
        7 => "Q5_1",
        8 => "Q8_0",
        20 => "IQ4_NL",
        30 => "BF16",
        145 => "PTQ2_A32",
        _ => "UNKNOWN",
    }
}

/// PLE table residency mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PleMode {
    Auto,
    Ram,
    SsdLru,
    Mmap,
}

impl PleMode {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => Ok(Self::Auto),
            "ram" => Ok(Self::Ram),
            "ssd-lru" | "ssd_lru" => Ok(Self::SsdLru),
            "mmap" => Ok(Self::Mmap),
            other => Err(ZealError::InvalidArgument(format!(
                "unsupported ple_mode={other:?}; expected one of auto|ram|ssd-lru|mmap"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ram => "ram",
            Self::SsdLru => "ssd-lru",
            Self::Mmap => "mmap",
        }
    }
}

/// Resolved PLE + KV sizing profile (mirrors `awzeal_ple_cache.py::LaptopProfile`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleProfile {
    pub ple_mode: PleMode,
    pub ple_cache_mb: usize,
    pub kv_quant: String,
    pub n_slots: usize,
    pub max_ctx: usize,
    pub vram_headroom_gib: f64,
    pub host_ram_gib: f64,
    pub reason: String,
}

/// Read total host RAM in GiB from `/proc/meminfo` (fallback 32.0 GiB).
pub fn read_host_ram_gib() -> f64 {
    if let Ok(content) = std::fs::read_to_string("/proc/meminfo") {
        for line in content.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb_str) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb_str.parse::<u64>() {
                        return ((kb as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0;
                    }
                }
            }
        }
    }
    32.0
}

/// Read currently available host RAM (`MemAvailable`) in GiB from `/proc/meminfo`.
pub fn read_available_ram_gib() -> Option<f64> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb_str) = rest.split_whitespace().next() {
                if let Ok(kb) = kb_str.parse::<u64>() {
                    return Some(((kb as f64) / (1024.0 * 1024.0) * 100.0).round() / 100.0);
                }
            }
        }
    }
    None
}

/// Choose safe PLE + KV settings from host RAM & VRAM so 16 GB laptops never OOM.
pub fn resolve_ple_profile(
    requested_mode: PleMode,
    ple_cache_mb: usize,
    laptop_8gb: bool,
    host_ram_gib: Option<f64>,
    gpu_vram_gib: Option<f64>,
    ple_nbytes: u64,
) -> PleProfile {
    let ram_gib = host_ram_gib.unwrap_or_else(read_host_ram_gib);
    let avail_gib = if host_ram_gib.is_none() {
        read_available_ram_gib().unwrap_or(ram_gib)
    } else {
        ram_gib
    };
    let ple_gib = (ple_nbytes as f64) / (1024.0 * 1024.0 * 1024.0);

    if laptop_8gb {
        let mut cache_mb = ple_cache_mb.clamp(64, 384);
        if ram_gib <= 12.5 {
            cache_mb = cache_mb.min(192);
        }
        return PleProfile {
            ple_mode: PleMode::SsdLru,
            ple_cache_mb: cache_mb,
            kv_quant: "tq2".into(),
            n_slots: 2,
            max_ctx: 32768,
            vram_headroom_gib: 0.5,
            host_ram_gib: ram_gib,
            reason: format!(
                "laptop-8gb preset (host_ram={ram_gib:.1} GiB, cache={cache_mb} MiB)"
            ),
        };
    }

    if requested_mode == PleMode::Auto {
        let effective_ram_gib = if ple_gib > 20.0 {
            ram_gib.min(avail_gib)
        } else {
            ram_gib
        };
        if effective_ram_gib < (ple_gib + 10.0) {
            let cache_mb = if ram_gib <= 16.5 {
                256
            } else if ple_gib > 20.0 {
                ple_cache_mb.max(2048)
            } else {
                ple_cache_mb.max(256)
            };
            let small_vram = gpu_vram_gib.map(|v| v <= 10.0).unwrap_or(false);
            return PleProfile {
                ple_mode: PleMode::SsdLru,
                ple_cache_mb: cache_mb,
                kv_quant: "fp16".into(),
                n_slots: if small_vram { 2 } else { 4 },
                max_ctx: if small_vram { 32768 } else { 131072 },
                vram_headroom_gib: if small_vram { 0.5 } else { 0.45 },
                host_ram_gib: ram_gib,
                reason: format!(
                    "auto ssd-lru (effective_ram={effective_ram_gib:.1} GiB < {:.1} GiB safe preload threshold for {:.2} GiB PLE)",
                    ple_gib + 10.0,
                    ple_gib
                ),
            };
        }
        return PleProfile {
            ple_mode: PleMode::Ram,
            ple_cache_mb: 0,
            kv_quant: "fp16".into(),
            n_slots: 4,
            max_ctx: 131072,
            vram_headroom_gib: 0.45,
            host_ram_gib: ram_gib,
            reason: format!(
                "auto ram preload (host_ram={ram_gib:.1} GiB >= {:.1} GiB)",
                ple_gib + 10.0
            ),
        };
    }

    PleProfile {
        ple_mode: requested_mode,
        ple_cache_mb: if requested_mode == PleMode::SsdLru {
            ple_cache_mb.max(16)
        } else {
            0
        },
        kv_quant: "fp16".into(),
        n_slots: 4,
        max_ctx: 131072,
        vram_headroom_gib: 0.45,
        host_ram_gib: ram_gib,
        reason: format!("explicit --ple-mode={}", requested_mode.as_str()),
    }
}

// ---------------------------------------------------------------------------
// Exact PLE n-gram row hasher
// ---------------------------------------------------------------------------

/// Metadata parameters extracted from `qwen4exp.ple.*` GGUF keys.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleConfig {
    pub eos_token_id: i32,
    pub image_token_id: i32,
    pub audio_token_id: i32,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub layer_multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl PleConfig {
    /// Extract PLE configuration from a parsed GGUF file.
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let eos_token_id = gguf
            .get_i64("qwen4exp.ple.eos_token_id")
            .ok_or_else(|| ZealError::MissingMetadata("qwen4exp.ple.eos_token_id".into()))?
            as i32;
        let image_token_id = gguf
            .get_i64("qwen4exp.ple.image_token_id")
            .unwrap_or(248_056) as i32;
        let audio_token_id = gguf
            .get_i64("qwen4exp.ple.audio_token_id")
            .map(|v| v as i32)
            .unwrap_or_else(|| {
                gguf.get_string_slice("tokenizer.ggml.tokens")
                    .and_then(|toks| toks.iter().position(|t| t == "<|audio_pad|>"))
                    .map(|idx| idx as i32)
                    .unwrap_or(-1)
            });
        let ngram_size = gguf
            .get_u64("qwen4exp.ple.ngram_size")
            .ok_or_else(|| ZealError::MissingMetadata("qwen4exp.ple.ngram_size".into()))?
            as usize;
        let heads_per_ngram = gguf
            .get_u64("qwen4exp.ple.heads_per_ngram")
            .ok_or_else(|| ZealError::MissingMetadata("qwen4exp.ple.heads_per_ngram".into()))?
            as usize;
        let layer_multipliers = gguf
            .get_u64_vec("qwen4exp.ple.layer_multipliers")
            .ok_or_else(|| ZealError::MissingMetadata("qwen4exp.ple.layer_multipliers".into()))?;
        let head_offsets = gguf
            .get_u64_vec("qwen4exp.ple.head_offsets")
            .ok_or_else(|| ZealError::MissingMetadata("qwen4exp.ple.head_offsets".into()))?;
        let head_vocab_sizes = gguf
            .get_u64_vec("qwen4exp.ple.head_vocab_sizes")
            .ok_or_else(|| ZealError::MissingMetadata("qwen4exp.ple.head_vocab_sizes".into()))?;

        if ngram_size < 2 || layer_multipliers.len() < ngram_size {
            return Err(ZealError::InvalidGguf(format!(
                "invalid PLE ngram_size={ngram_size}, multipliers={}",
                layer_multipliers.len()
            )));
        }
        let expected_heads = (ngram_size - 1) * heads_per_ngram;
        if head_offsets.len() < expected_heads || head_vocab_sizes.len() < expected_heads {
            return Err(ZealError::InvalidGguf(format!(
                "PLE head arrays too short: expected {expected_heads}, offsets={}, vocabs={}",
                head_offsets.len(),
                head_vocab_sizes.len()
            )));
        }
        if head_vocab_sizes.contains(&0) {
            return Err(ZealError::InvalidGguf(
                "PLE head_vocab_sizes contains zero".into(),
            ));
        }

        Ok(Self {
            eos_token_id,
            image_token_id,
            audio_token_id,
            ngram_size,
            heads_per_ngram,
            layer_multipliers,
            head_offsets,
            head_vocab_sizes,
        })
    }

    #[inline]
    pub fn n_heads(&self) -> usize {
        self.head_offsets.len()
    }

    /// Minimum number of rows required in `per_layer_token_embd.weight`.
    pub fn required_rows(&self) -> u64 {
        self.head_offsets
            .iter()
            .zip(self.head_vocab_sizes.iter())
            .map(|(&off, &voc)| off.saturating_add(voc))
            .max()
            .unwrap_or(0)
    }
}

/// Stateless, `Send + Sync` exact Qwen4 PLE n-gram row hasher.
#[derive(Debug, Clone)]
pub struct PleHasher {
    cfg: PleConfig,
}

impl PleHasher {
    pub fn new(cfg: PleConfig) -> Self {
        Self { cfg }
    }

    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        Ok(Self::new(PleConfig::from_gguf(gguf)?))
    }

    /// Empty no-op PLE hasher for architectures without Qwen4 PLE tables (e.g. `deepseek4` / `deepseek41`).
    pub fn empty() -> Self {
        Self {
            cfg: PleConfig {
                eos_token_id: 1,
                image_token_id: -1,
                audio_token_id: -1,
                ngram_size: 2,
                heads_per_ngram: 0,
                layer_multipliers: Vec::new(),
                head_offsets: Vec::new(),
                head_vocab_sizes: Vec::new(),
            },
        }
    }

    #[inline]
    pub fn config(&self) -> &PleConfig {
        &self.cfg
    }

    #[inline]
    pub fn n_heads(&self) -> usize {
        self.cfg.n_heads()
    }

    #[inline]
    pub fn ngram_size(&self) -> usize {
        self.cfg.ngram_size
    }

    #[inline]
    pub fn eos_token_id(&self) -> i32 {
        self.cfg.eos_token_id
    }

    #[inline]
    pub fn image_token_id(&self) -> i32 {
        self.cfg.image_token_id
    }

    #[inline]
    pub fn audio_token_id(&self) -> i32 {
        self.cfg.audio_token_id
    }

    pub fn set_audio_token_id(&mut self, id: i32) {
        self.cfg.audio_token_id = id;
    }

    #[inline]
    fn is_multimodal_pad(&self, t: i32) -> bool {
        (self.cfg.image_token_id >= 0 && t == self.cfg.image_token_id)
            || (self.cfg.audio_token_id >= 0 && t == self.cfg.audio_token_id)
    }

    /// Compute the `n_heads` raw PLE row IDs for the final token in `hist`, writing into `out`.
    ///
    /// Bit-exact with `awzeal_qwen4_v2_serve.py::ple_rows_for_step`.
    pub fn ple_rows_for_step_into(&self, hist: &[i32], out: &mut [i32]) {
        let n_heads = self.cfg.head_offsets.len();
        if n_heads == 0 {
            return;
        }
        debug_assert!(out.len() >= n_heads);
        if hist.is_empty() {
            for x in &mut out[..n_heads] {
                *x = 0;
            }
            return;
        }

        let eos = self.cfg.eos_token_id;
        let ngram = self.cfg.ngram_size;
        let per_gram = self.cfg.heads_per_ngram;
        let mults = &self.cfg.layer_multipliers;
        let offsets = &self.cfg.head_offsets;
        let vocabs = &self.cfg.head_vocab_sizes;

        // Stack buffer for common ngram <= 16 (Qwen4 uses ngram=3).
        let mut ctx_stack = [0i32; 16];
        let mut ctx_heap;
        let ctx: &mut [i32] = if ngram <= 16 {
            &mut ctx_stack[..ngram]
        } else {
            ctx_heap = vec![0i32; ngram];
            &mut ctx_heap[..ngram]
        };

        let hlen = hist.len();
        let raw0 = hist[hlen - 1];
        let mut cut = self.is_multimodal_pad(raw0);
        ctx[0] = if cut { eos } else { raw0 };
        for s in 1..ngram {
            let t = if cut || s >= hlen {
                -1
            } else {
                hist[hlen - 1 - s]
            };
            cut = cut || (t < 0) || (t == eos) || self.is_multimodal_pad(t);
            ctx[s] = if cut { eos } else { t };
        }

        let m0 = (ctx[0] as i64 as u64).wrapping_mul(mults[0]);
        for n in 2..=ngram {
            let mut mixed = m0;
            for j in 1..n {
                mixed ^= (ctx[j] as i64 as u64).wrapping_mul(mults[j]);
            }
            let base = (n - 2) * per_gram;
            for g in 0..per_gram {
                let hi = base + g;
                out[hi] = ((mixed % vocabs[hi]) + offsets[hi]) as i32;
            }
        }
    }

    /// Compute the `n_heads` raw PLE row IDs for the final token in `hist`.
    pub fn ple_rows_for_step(&self, hist: &[i32]) -> Vec<i32> {
        let mut out = vec![0i32; self.n_heads()];
        self.ple_rows_for_step_into(hist, &mut out);
        out
    }

    /// Compute flattened `[new_ids.len() * n_heads]` raw PLE row IDs for a contiguous slice
    /// `new_ids` following `hist_prefix`, appending into `out` (after clearing `out`).
    ///
    /// Bit-exact with `awzeal_qwen4_v2_serve.py::ple_rows_for_slice`.
    pub fn ple_rows_for_slice_into(
        &self,
        hist_prefix: &[i32],
        new_ids: &[i32],
        out: &mut Vec<i32>,
    ) {
        let n_heads = self.n_heads();
        out.clear();
        if n_heads == 0 || new_ids.is_empty() {
            return;
        }
        out.reserve(new_ids.len() * n_heads);

        let eos = self.cfg.eos_token_id;
        let ngram = self.cfg.ngram_size;
        let per_gram = self.cfg.heads_per_ngram;
        let mults = &self.cfg.layer_multipliers;
        let offsets = &self.cfg.head_offsets;
        let vocabs = &self.cfg.head_vocab_sizes;

        let mut win: Vec<i32> = Vec::with_capacity(ngram + 1);
        if ngram > 1 && !hist_prefix.is_empty() {
            let keep = (ngram - 1).min(hist_prefix.len());
            win.extend_from_slice(&hist_prefix[hist_prefix.len() - keep..]);
        }

        let mut ctx_stack = [0i32; 16];
        let mut ctx_heap;
        let ctx: &mut [i32] = if ngram <= 16 {
            &mut ctx_stack[..ngram]
        } else {
            ctx_heap = vec![0i32; ngram];
            &mut ctx_heap[..ngram]
        };

        for &tid in new_ids {
            win.push(tid);
            if win.len() > ngram {
                win.remove(0);
            }
            let wlen = win.len();
            let raw0 = win[wlen - 1];
            let mut cut = self.is_multimodal_pad(raw0);
            ctx[0] = if cut { eos } else { raw0 };
            for s in 1..ngram {
                let t = if cut || s >= wlen {
                    -1
                } else {
                    win[wlen - 1 - s]
                };
                cut = cut || (t < 0) || (t == eos) || self.is_multimodal_pad(t);
                ctx[s] = if cut { eos } else { t };
            }
            let m0 = (ctx[0] as i64 as u64).wrapping_mul(mults[0]);
            for n in 2..=ngram {
                let mut mixed = m0;
                for j in 1..n {
                    mixed ^= (ctx[j] as i64 as u64).wrapping_mul(mults[j]);
                }
                let base = (n - 2) * per_gram;
                for g in 0..per_gram {
                    let hi = base + g;
                    out.push(((mixed % vocabs[hi]) + offsets[hi]) as i32);
                }
            }
        }
    }

    /// Compute flattened `[new_ids.len() * n_heads]` raw PLE row IDs for `new_ids` after `hist_prefix`.
    pub fn ple_rows_for_slice(&self, hist_prefix: &[i32], new_ids: &[i32]) -> Vec<i32> {
        let mut out = Vec::with_capacity(new_ids.len() * self.n_heads());
        self.ple_rows_for_slice_into(hist_prefix, new_ids, &mut out);
        out
    }
}

// ---------------------------------------------------------------------------
// PLE table backing store (RAM preload / C SSD-LRU cache / MADV_RANDOM mmap)
// ---------------------------------------------------------------------------

/// Telemetry snapshot for the active PLE table backing store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PleTableStats {
    pub mode: String,
    pub row_bytes: u32,
    pub ram_bytes: u64,
    pub ram_gib: f64,
    pub mapped_gib: f64,
    pub cache: Option<PleCacheRawStats>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub io: Option<PleCacheIoStats>,
}

impl PleTableStats {
    /// Structured JSON snapshot suitable for `/health` (`ple_io` field), surfacing live
    /// `io_uring` / `O_DIRECT` status, 4-way LRU hit rate, and physical I/O amplification.
    pub fn to_health_json(&self) -> serde_json::Value {
        if let Some(io) = self.io {
            let total = io.lru_hits.saturating_add(io.lru_misses);
            let lru_hit_pct = if total > 0 {
                ((io.lru_hits as f64 / total as f64) * 10_000.0).round() / 100.0
            } else {
                0.0
            };
            let cold_reads = io.iouring_reads.saturating_add(io.pread_reads);
            let bytes_useful_cold = cold_reads.saturating_mul(self.row_bytes as u64);
            let io_amplification = if bytes_useful_cold > 0 && io.bytes_disk_read > 0 {
                Some(((io.bytes_disk_read as f64 / bytes_useful_cold as f64) * 100.0).round() / 100.0)
            } else {
                None
            };
            serde_json::json!({
                "mode": self.mode,
                "row_bytes": self.row_bytes,
                "iouring_active": io.iouring_active != 0,
                "odirect_active": io.odirect_active != 0,
                "queue_depth": io.queue_depth,
                "capacity_slots": io.capacity_slots,
                "lru_hits": io.lru_hits,
                "lru_misses": io.lru_misses,
                "lru_hit_pct": lru_hit_pct,
                "iouring_reads": io.iouring_reads,
                "pread_reads": io.pread_reads,
                "dedup_saved": io.dedup_saved,
                "overflows": io.overflows,
                "evictions": io.evictions,
                "fadvise_drops": io.fadvise_drops,
                "bytes_disk_read": io.bytes_disk_read,
                "bytes_useful_cold": bytes_useful_cold,
                "io_amplification": io_amplification,
            })
        } else if let Some(c) = self.cache {
            let total = c.hits.saturating_add(c.misses);
            let lru_hit_pct = if total > 0 {
                ((c.hits as f64 / total as f64) * 10_000.0).round() / 100.0
            } else {
                0.0
            };
            serde_json::json!({
                "mode": self.mode,
                "row_bytes": self.row_bytes,
                "iouring_active": false,
                "odirect_active": false,
                "capacity_slots": c.capacity_slots,
                "lru_hits": c.hits,
                "lru_misses": c.misses,
                "lru_hit_pct": lru_hit_pct,
                "overflows": c.overflows,
                "evictions": c.evictions,
                "fadvise_drops": c.fadvise_drops,
            })
        } else {
            serde_json::json!({
                "mode": self.mode,
                "row_bytes": self.row_bytes,
                "ram_gib": self.ram_gib,
                "mapped_gib": self.mapped_gib,
            })
        }
    }
}

/// Active host backing store for `per_layer_token_embd.weight` (always 0 B VRAM).
pub enum PleTable {
    /// No PLE table (for architectures without PLE, e.g. `deepseek4` / `deepseek41`).
    Empty,
    /// Full table preloaded into anonymous host DDR RAM (fastest when host RAM >= 24 GiB).
    Ram { data: Vec<u8> },
    /// Fixed-RAM 4-way set-associative QD=8 parallel `pread` cache via `libawzeal_ple_cache.so`.
    SsdLru { cache: PleCacheHandle },
    /// Read-only `MAP_SHARED` + `MADV_RANDOM` via `libawzeal_ple_cache.so`.
    MmapLib {
        mmap: PleMmapHandle,
        row_bytes: u32,
    },
    /// Direct `MAP_SHARED` + `MADV_RANDOM` via `libc::mmap` (works even without `libawzeal_ple_cache.so`).
    MmapDirect {
        region: MmapRegion,
        delta: usize,
        ple_nbytes: u64,
        row_bytes: u32,
        page_sz: usize,
        prefetch_enabled: bool,
    },
}

// SAFETY: `PleTable` is owned by the single GPU scheduler thread (`Qwen4Engine: Send`).
unsafe impl Send for PleTable {}

impl PleTable {
    /// Preload the entire PLE tensor into host RAM via 64 MiB sequential `pread` chunks.
    pub fn load_ram(path: impl AsRef<Path>, ple_file_off: u64, ple_nbytes: usize) -> Result<Self> {
        let file = File::open(path)?;
        let mut data = vec![0u8; ple_nbytes];
        let mut done = 0usize;
        let chunk = 64 * 1024 * 1024;
        while done < ple_nbytes {
            let take = chunk.min(ple_nbytes - done);
            file.read_exact_at(&mut data[done..done + take], ple_file_off + done as u64)?;
            done += take;
        }
        Ok(Self::Ram { data })
    }

    /// Attach a bounded-RAM SSD-LRU hot-row cache via `libawzeal_ple_cache.so`.
    #[allow(clippy::too_many_arguments)]
    pub fn open_ssd_lru(
        lib: Arc<PleCacheLib>,
        fd: RawFd,
        ple_file_off: u64,
        ple_nbytes: u64,
        row_bytes: u32,
        cache_mb: usize,
        pin_window: u32,
        dontneed_every: u64,
    ) -> Result<Self> {
        let cache = PleCacheHandle::create(
            lib,
            fd,
            true,
            ple_file_off,
            ple_nbytes,
            row_bytes,
            (cache_mb as u64) * 1024 * 1024,
            pin_window,
            dontneed_every,
        )?;
        Ok(Self::SsdLru { cache })
    }

    /// Attach read-only `MAP_SHARED` + `MADV_RANDOM` mmap (uses `libawzeal_ple_cache.so` if provided,
    /// otherwise direct `libc::mmap`) assuming `DEFAULT_PLE_ROW_BYTES` (88 B) for prefetch sizing.
    pub fn open_mmap(
        lib: Option<Arc<PleCacheLib>>,
        fd: RawFd,
        ple_file_off: u64,
        ple_nbytes: u64,
    ) -> Result<Self> {
        Self::open_mmap_with_row_bytes(lib, fd, ple_file_off, ple_nbytes, DEFAULT_PLE_ROW_BYTES)
    }

    /// Attach read-only `MAP_SHARED` + `MADV_RANDOM` mmap with exact `row_bytes` for async
    /// `MADV_WILLNEED` prefetch (`ple_mmap_prefetch`).
    pub fn open_mmap_with_row_bytes(
        lib: Option<Arc<PleCacheLib>>,
        fd: RawFd,
        ple_file_off: u64,
        ple_nbytes: u64,
        row_bytes: u32,
    ) -> Result<Self> {
        if let Some(ple_lib) = lib {
            let mmap = PleMmapHandle::open(ple_lib, fd, ple_file_off, ple_nbytes)?;
            return Ok(Self::MmapLib { mmap, row_bytes });
        }
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        let page_sz = if ps > 0 { ps as u64 } else { 4096 };
        let aligned_off = (ple_file_off / page_sz) * page_sz;
        let delta = (ple_file_off - aligned_off) as usize;
        let map_len = (ple_nbytes as usize) + delta;
        let region = MmapRegion::map_range(fd, aligned_off, map_len, true)?;
        Ok(Self::MmapDirect {
            region,
            delta,
            ple_nbytes,
            row_bytes,
            page_sz: page_sz as usize,
            prefetch_enabled: ple_mmap_prefetch_env_enabled(),
        })
    }

    /// Pointer to pass as `ple_table_mmap` to `q4_prefill_chunk` / `q4_batch_decode*` / `q4_spec_*`.
    #[inline]
    pub fn data_ptr(&self) -> *const c_void {
        match self {
            Self::Empty => std::ptr::null(),
            Self::Ram { data } => data.as_ptr() as *const c_void,
            Self::SsdLru { cache } => cache.data_ptr(),
            Self::MmapLib { mmap, .. } => mmap.data_ptr(),
            Self::MmapDirect { region, delta, .. } => unsafe {
                region.as_ptr().add(*delta) as *const c_void
            },
        }
    }

    pub fn mode(&self) -> PleMode {
        match self {
            Self::Empty => PleMode::Mmap,
            Self::Ram { .. } => PleMode::Ram,
            Self::SsdLru { .. } => PleMode::SsdLru,
            Self::MmapLib { .. } | Self::MmapDirect { .. } => PleMode::Mmap,
        }
    }

    /// Remap raw PLE row IDs into cache slot indices in-place when `SsdLru` is active
    /// (zero heap allocation for `rows.len() <= 256`), or issue async `MADV_WILLNEED`
    /// prefetch for `MmapLib` / `MmapDirect` so cold lookups overlap at full hardware QD.
    /// Zero-cost no-op for `Empty` and `Ram`.
    pub fn remap_in_place(&self, rows: &mut [i32]) -> Result<()> {
        if rows.is_empty() {
            return Ok(());
        }
        match self {
            Self::SsdLru { cache } => {
                if rows.len() <= 256 {
                    let mut stack_buf = [0i32; 256];
                    let dst = &mut stack_buf[..rows.len()];
                    cache.remap(rows, dst)?;
                    rows.copy_from_slice(dst);
                } else {
                    let mut remapped = vec![0i32; rows.len()];
                    cache.remap(rows, &mut remapped)?;
                    rows.copy_from_slice(&remapped);
                }
            }
            Self::MmapLib { mmap, row_bytes } => {
                mmap.prefetch(rows, *row_bytes);
            }
            Self::MmapDirect {
                region,
                delta,
                ple_nbytes,
                row_bytes,
                page_sz,
                prefetch_enabled,
            } => {
                if *prefetch_enabled {
                    let ple_ptr = unsafe { region.as_ptr().add(*delta) };
                    prefetch_mmap_rows(ple_ptr, *ple_nbytes, rows, *row_bytes, *page_sz);
                }
            }
            Self::Empty | Self::Ram { .. } => {}
        }
        Ok(())
    }

    pub fn stats(&self) -> PleTableStats {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        match self {
            Self::Empty => PleTableStats {
                mode: "none".into(),
                row_bytes: 0,
                ram_bytes: 0,
                ram_gib: 0.0,
                mapped_gib: 0.0,
                cache: None,
                io: None,
            },
            Self::Ram { data } => {
                let ram_bytes = data.len() as u64;
                PleTableStats {
                    mode: "ram".into(),
                    row_bytes: 0,
                    ram_bytes,
                    ram_gib: ((ram_bytes as f64 / GIB) * 1000.0).round() / 1000.0,
                    mapped_gib: 0.0,
                    cache: None,
                    io: None,
                }
            }
            Self::SsdLru { cache } => {
                let st = cache.stats();
                let io = cache.io_stats();
                PleTableStats {
                    mode: "ssd-lru".into(),
                    row_bytes: cache.row_bytes(),
                    ram_bytes: st.ram_bytes,
                    ram_gib: ((st.ram_bytes as f64 / GIB) * 1000.0).round() / 1000.0,
                    mapped_gib: 0.0,
                    cache: Some(st),
                    io,
                }
            }
            Self::MmapLib { mmap, row_bytes } => PleTableStats {
                mode: "mmap".into(),
                row_bytes: *row_bytes,
                ram_bytes: 0,
                ram_gib: 0.0,
                mapped_gib: ((mmap.nbytes() as f64 / GIB) * 1000.0).round() / 1000.0,
                cache: None,
                io: None,
            },
            Self::MmapDirect {
                ple_nbytes,
                row_bytes,
                ..
            } => PleTableStats {
                mode: "mmap".into(),
                row_bytes: *row_bytes,
                ram_bytes: 0,
                ram_gib: 0.0,
                mapped_gib: ((*ple_nbytes as f64 / GIB) * 1000.0).round() / 1000.0,
                cache: None,
                io: None,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::os::fd::AsRawFd;

    fn load_test_ple_lib() -> Option<Arc<PleCacheLib>> {
        for cand in [
            "/opt/_itarchitect/awzeal-core/build/libawzeal_ple_cache.so",
            crate::ffi::DEFAULT_PLE_CACHE_LIB_PATH,
        ] {
            if Path::new(cand).is_file() {
                if let Ok(lib) = PleCacheLib::load(cand) {
                    return Some(lib);
                }
            }
        }
        None
    }

    #[test]
    fn test_resolve_ple_dontneed_every() {
        // Small-RAM laptop caches (< 1024 MiB) keep 65_536 periodic page-cache drops.
        assert_eq!(resolve_ple_dontneed_every(256, None), SMALL_CACHE_DONTNEED_EVERY);
        assert_eq!(resolve_ple_dontneed_every(384, None), SMALL_CACHE_DONTNEED_EVERY);
        assert_eq!(resolve_ple_dontneed_every(1023, None), SMALL_CACHE_DONTNEED_EVERY);
        // Workstation / server caches (>= 1024 MiB) disable full-file DONTNEED thrashing.
        assert_eq!(resolve_ple_dontneed_every(1024, None), 0);
        assert_eq!(resolve_ple_dontneed_every(4096, None), 0);
        // Explicit AWZEAL_PLE_DONTNEED_EVERY env override always wins.
        assert_eq!(resolve_ple_dontneed_every(4096, Some("131072")), 131_072);
        assert_eq!(resolve_ple_dontneed_every(256, Some("0")), 0);
        assert_eq!(resolve_ple_dontneed_every(4096, Some("  42 ")), 42);
        // Malformed env falls back to cache-size heuristic.
        assert_eq!(resolve_ple_dontneed_every(4096, Some("not-a-number")), 0);
        assert_eq!(
            resolve_ple_dontneed_every(384, Some("")),
            SMALL_CACHE_DONTNEED_EVERY
        );
    }

    #[test]
    fn test_ple_table_remap_stack_and_heap_and_mmap_prefetch() {
        // Build a synthetic PLE tensor at non-page-aligned offset (32 B) with 1024 BF16 rows (256 B).
        let ple_off: u64 = 32;
        let row_bytes: usize = 256;
        let n_rows: usize = 1024;
        let ple_nbytes: u64 = (n_rows * row_bytes) as u64;

        let tmp_path = std::env::temp_dir().join(format!(
            "zeal_ple_unit_{}_{}.bin",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        {
            let mut f = File::create(&tmp_path).expect("create temp ple");
            f.write_all(&vec![0xAAu8; ple_off as usize]).unwrap();
            let mut row = vec![0u8; row_bytes];
            for r in 0..n_rows {
                for (j, b) in row.iter_mut().enumerate() {
                    *b = ((r.wrapping_mul(31).wrapping_add(j)) & 0xFF) as u8;
                }
                f.write_all(&row).unwrap();
            }
            f.sync_all().unwrap();
        }

        let file = File::open(&tmp_path).expect("open temp ple");

        // 1. MmapDirect: remap_in_place leaves row IDs untouched while issuing MADV_WILLNEED safely
        //    (including out-of-range and negative row IDs).
        let mmap_direct = PleTable::open_mmap_with_row_bytes(
            None,
            file.as_raw_fd(),
            ple_off,
            ple_nbytes,
            row_bytes as u32,
        )
        .expect("open_mmap_direct");
        let mut ids_direct = vec![0i32, 15, 16, 1023, -1, 999_999];
        let orig_direct = ids_direct.clone();
        mmap_direct.remap_in_place(&mut ids_direct).unwrap();
        assert_eq!(ids_direct, orig_direct);
        unsafe {
            let base = mmap_direct.data_ptr() as *const u8;
            let row_77 = std::slice::from_raw_parts(base.add(77 * row_bytes), row_bytes);
            for (j, &b) in row_77.iter().enumerate() {
                assert_eq!(b, ((77usize.wrapping_mul(31).wrapping_add(j)) & 0xFF) as u8);
            }
        }

        // 2. If libawzeal_ple_cache.so is available, test both MmapLib prefetch and SsdLru
        //    (stack path len=16, boundary len=256, heap path len=512).
        if let Some(ple_lib) = load_test_ple_lib() {
            let mmap_lib = PleTable::open_mmap_with_row_bytes(
                Some(Arc::clone(&ple_lib)),
                file.as_raw_fd(),
                ple_off,
                ple_nbytes,
                row_bytes as u32,
            )
            .expect("open_mmap_lib");
            let mut ids_lib = vec![0i32, 1, 17, 512, 1023, -5, 5_000_000];
            let orig_lib = ids_lib.clone();
            mmap_lib.remap_in_place(&mut ids_lib).unwrap();
            assert_eq!(ids_lib, orig_lib);

            let ssd = PleTable::open_ssd_lru(
                Arc::clone(&ple_lib),
                file.as_raw_fd(),
                ple_off,
                ple_nbytes,
                row_bytes as u32,
                16,
                32,
                0,
            )
            .expect("open_ssd_lru");

            for len in [16usize, 256usize, 512usize] {
                let mut rows: Vec<i32> = (0..len).map(|i| ((i * 7) % n_rows) as i32).collect();
                let raw_copy = rows.clone();
                ssd.remap_in_place(&mut rows).expect("ssd remap");
                let base = ssd.data_ptr() as *const u8;
                for (&raw_r, &slot) in raw_copy.iter().zip(rows.iter()) {
                    assert!(slot >= 0);
                    let got = unsafe {
                        std::slice::from_raw_parts(
                            base.add((slot as usize) * row_bytes),
                            row_bytes,
                        )
                    };
                    for (j, &b) in got.iter().enumerate() {
                        assert_eq!(
                            b,
                            (((raw_r as usize).wrapping_mul(31).wrapping_add(j)) & 0xFF) as u8,
                            "byte mismatch for len={len} raw_r={raw_r} slot={slot} j={j}"
                        );
                    }
                }
            }

            // Re-access same 16 rows -> must be 100% cache hits with 0 fadvise_drops.
            let before = ssd.stats().cache.unwrap();
            let mut hot: Vec<i32> = (0..16).map(|i| ((i * 7) % n_rows) as i32).collect();
            ssd.remap_in_place(&mut hot).unwrap();
            let after = ssd.stats().cache.unwrap();
            assert_eq!(after.hits - before.hits, 16);
            assert_eq!(after.misses, before.misses);
            assert_eq!(after.fadvise_drops, 0);

            // Verify non-pow2 cache sizing uses >= 90% of requested budget (when using new .so).
            if ple_lib.ple_mmap_prefetch.is_some() {
                let st = ssd.stats();
                assert!(
                    st.ram_bytes >= (15 * 1024 * 1024),
                    "expected >= 15 MiB allocated for 16 MiB budget, got {} B",
                    st.ram_bytes
                );
                if let Some(io) = st.io {
                    assert_eq!(io.lru_hits, after.hits);
                    assert_eq!(io.lru_misses, after.misses);
                    assert!(io.iouring_reads + io.pread_reads > 0);
                    let hj = st.to_health_json();
                    assert_eq!(hj["mode"], "ssd-lru");
                    assert_eq!(hj["row_bytes"], row_bytes as u64);
                    assert_eq!(hj["lru_hits"], io.lru_hits);
                    assert_eq!(hj["lru_misses"], io.lru_misses);
                    assert!(hj["lru_hit_pct"].as_f64().unwrap() > 0.0);
                    assert!(hj["bytes_useful_cold"].as_u64().unwrap() > 0);
                }
            }
        }

        let _ = std::fs::remove_file(&tmp_path);
    }

    #[test]
    fn test_ptq2_a32_and_ple_audio_masking() {
        assert_eq!(ple_row_bytes_for_ggml_type(145).unwrap(), 40);
        assert_eq!(ple_type_name(145), "PTQ2_A32");

        let cfg = PleConfig {
            eos_token_id: 248_044,
            image_token_id: 248_056,
            audio_token_id: 248_060,
            ngram_size: 3,
            heads_per_ngram: 2,
            layer_multipliers: vec![17, 31, 53],
            head_offsets: vec![0, 100, 200, 300],
            head_vocab_sizes: vec![97, 97, 97, 97],
        };
        let hasher = PleHasher::new(cfg);

        let after_audio = hasher.ple_rows_for_step(&[100, 248_060, 248_060, 42]);
        let after_eos = hasher.ple_rows_for_step(&[248_044, 42]);
        assert_eq!(after_audio, after_eos);

        let at_audio = hasher.ple_rows_for_step(&[100, 248_060]);
        let at_eos = hasher.ple_rows_for_step(&[248_044]);
        assert_eq!(at_audio, at_eos);

        let slice_rows = hasher.ple_rows_for_slice(&[], &[100, 248_060, 42]);
        assert_eq!(slice_rows.len(), 3 * 4);
        assert_eq!(&slice_rows[4..8], at_audio.as_slice());
        assert_eq!(&slice_rows[8..12], after_audio.as_slice());
    }
}
