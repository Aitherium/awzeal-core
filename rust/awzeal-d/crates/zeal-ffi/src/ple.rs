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
use crate::ffi::{PleCacheHandle, PleCacheLib, PleCacheRawStats, PleMmapHandle};
use crate::gguf::{GgufFile, MmapRegion};

/// Default Q5_0 PLE row width: 4 x `block_q5_0` (22 B) = 88 bytes per head row (128 dims).
pub const DEFAULT_PLE_ROW_BYTES: u32 = 88;

/// GGML tensor type ID for `Q5_0` (legacy default PLE format).
pub const GGML_TYPE_Q5_0: u32 = 6;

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
        other => Err(ZealError::InvalidGguf(format!(
            "unsupported per_layer_token_embd.weight ggml_type={other}; supported: Q5_0(6), Q5_1(7), Q8_0(8), IQ4_NL(20), BF16(30), F16(1), F32(0)"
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
                kv_quant: "tq2".into(),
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
            kv_quant: "tq2".into(),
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
        kv_quant: "tq2".into(),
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
        ctx[0] = hist[hlen - 1];
        let mut cut = false;
        for s in 1..ngram {
            let t = if cut || s >= hlen {
                -1
            } else {
                hist[hlen - 1 - s]
            };
            cut = cut || (t < 0) || (t == eos);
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
            ctx[0] = win[wlen - 1];
            let mut cut = false;
            for s in 1..ngram {
                let t = if cut || s >= wlen {
                    -1
                } else {
                    win[wlen - 1 - s]
                };
                cut = cut || (t < 0) || (t == eos);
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
    pub ram_bytes: u64,
    pub ram_gib: f64,
    pub mapped_gib: f64,
    pub cache: Option<PleCacheRawStats>,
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
    MmapLib { mmap: PleMmapHandle },
    /// Direct `MAP_SHARED` + `MADV_RANDOM` via `libc::mmap` (works even without `libawzeal_ple_cache.so`).
    MmapDirect {
        region: MmapRegion,
        delta: usize,
        ple_nbytes: u64,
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
    /// otherwise direct `libc::mmap`).
    pub fn open_mmap(
        lib: Option<Arc<PleCacheLib>>,
        fd: RawFd,
        ple_file_off: u64,
        ple_nbytes: u64,
    ) -> Result<Self> {
        if let Some(ple_lib) = lib {
            let mmap = PleMmapHandle::open(ple_lib, fd, ple_file_off, ple_nbytes)?;
            return Ok(Self::MmapLib { mmap });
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
        })
    }

    /// Pointer to pass as `ple_table_mmap` to `q4_prefill_chunk` / `q4_batch_decode*` / `q4_spec_*`.
    #[inline]
    pub fn data_ptr(&self) -> *const c_void {
        match self {
            Self::Empty => std::ptr::null(),
            Self::Ram { data } => data.as_ptr() as *const c_void,
            Self::SsdLru { cache } => cache.data_ptr(),
            Self::MmapLib { mmap } => mmap.data_ptr(),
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

    /// Remap raw PLE row IDs into cache slot indices in-place when `SsdLru` is active;
    /// zero-cost no-op for `Ram` and `Mmap`.
    pub fn remap_in_place(&self, rows: &mut [i32]) -> Result<()> {
        if let Self::SsdLru { cache } = self {
            if rows.is_empty() {
                return Ok(());
            }
            let mut remapped = vec![0i32; rows.len()];
            cache.remap(rows, &mut remapped)?;
            rows.copy_from_slice(&remapped);
        }
        Ok(())
    }

    pub fn stats(&self) -> PleTableStats {
        const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
        match self {
            Self::Empty => PleTableStats {
                mode: "none".into(),
                ram_bytes: 0,
                ram_gib: 0.0,
                mapped_gib: 0.0,
                cache: None,
            },
            Self::Ram { data } => {
                let ram_bytes = data.len() as u64;
                PleTableStats {
                    mode: "ram".into(),
                    ram_bytes,
                    ram_gib: ((ram_bytes as f64 / GIB) * 1000.0).round() / 1000.0,
                    mapped_gib: 0.0,
                    cache: None,
                }
            }
            Self::SsdLru { cache } => {
                let st = cache.stats();
                PleTableStats {
                    mode: "ssd-lru".into(),
                    ram_bytes: st.ram_bytes,
                    ram_gib: ((st.ram_bytes as f64 / GIB) * 1000.0).round() / 1000.0,
                    mapped_gib: 0.0,
                    cache: Some(st),
                }
            }
            Self::MmapLib { mmap } => PleTableStats {
                mode: "mmap".into(),
                ram_bytes: 0,
                ram_gib: 0.0,
                mapped_gib: ((mmap.nbytes() as f64 / GIB) * 1000.0).round() / 1000.0,
                cache: None,
            },
            Self::MmapDirect { ple_nbytes, .. } => PleTableStats {
                mode: "mmap".into(),
                ram_bytes: 0,
                ram_gib: 0.0,
                mapped_gib: ((*ple_nbytes as f64 / GIB) * 1000.0).round() / 1000.0,
                cache: None,
            },
        }
    }
}
