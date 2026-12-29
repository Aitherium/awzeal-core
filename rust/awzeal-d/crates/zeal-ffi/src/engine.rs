//! High-level safe RAII `Qwen4Engine` wrapper over `AwzealLib`, `GgufFile`,
//! `Qwen4Tokenizer`, `PleHasher`, `PleTable`, DFlash2, MTP, PrefixKV, Spec, and mmproj.

use std::ffi::{c_float, c_int, c_longlong, c_ulonglong, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::{Result, ZealError};
use crate::ffi::{
    to_cstring, AudioProjDims, AwzealLib, BonsaiGpuLib, BonsaiLib, BzGpuHooks, BzModelDesc,
    EngineFeatures, MmProjDims, PkvEngineStats, PleCacheLib, SamDrafter, SpecEngineStats,
    DEFAULT_AWZEAL_LIB_PATH, DEFAULT_PLE_CACHE_LIB_PATH, Q4_MAX_BATCH, Q4_TOPK_DEFAULT,
    Q4_TOPK_MAX,
};
use crate::gguf::{GgufFile, MmapRegion, SafeTensorsFile};
use crate::ple::{
    ple_row_bytes_for_ggml_type, ple_type_name, resolve_ple_dontneed_every, resolve_ple_profile,
    PleHasher, PleMode, PleTable, PleTableStats, GGML_TYPE_Q5_0,
};
use crate::superintelligence::{c_err_to_string, SuperintelligenceLib};
use crate::tokenizer::Qwen4Tokenizer;

/// KV cache quantization mode matching `q4_create_v2`'s `kv_quant` parameter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum KvQuant {
    Fp16 = 0,
    Tq2 = 1,
    Tq3 = 2,
    K16V3 = 3,
}

impl KvQuant {
    pub fn parse(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "fp16" | "16" | "" => Ok(Self::Fp16),
            "tq2" | "2" => Ok(Self::Tq2),
            "tq3" | "3" => Ok(Self::Tq3),
            "k16v3" => Ok(Self::K16V3),
            other => Err(ZealError::InvalidArgument(format!(
                "unsupported kv_quant={other:?}; expected fp16|tq2|tq3|k16v3"
            ))),
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Fp16 => "fp16",
            Self::Tq2 => "tq2",
            Self::Tq3 => "tq3",
            Self::K16V3 => "k16v3",
        }
    }

    pub fn as_int(&self) -> c_int {
        *self as c_int
    }

    /// Exact device bytes per 64-token physical KV page across all 10 QSA layers (incl. 40 KiB pooled keys).
    pub fn page_bytes(&self) -> usize {
        match self {
            Self::Fp16 => 1320 * 1024,
            Self::Tq2 => 205 * 1024,
            Self::Tq3 => 320 * 1024,
            Self::K16V3 => 820 * 1024,
        }
    }

    /// `(k_format, v_format)` display strings matching `awzeal_qwen4_v2_serve.py::KV_KV_FORMATS`.
    pub fn kv_format_names(&self) -> (&'static str, &'static str) {
        match self {
            Self::Fp16 => ("fp16", "fp16"),
            Self::Tq2 => ("tq2-1.58b", "tq2-1.58b"),
            Self::Tq3 => ("tq3-3b", "tq3-3b"),
            Self::K16V3 => ("fp16-exact", "tq3-3b"),
        }
    }
}

/// Configuration for initializing a live GPU `Qwen4Engine`.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    pub gguf_path: PathBuf,
    pub lib_path: PathBuf,
    pub ple_cache_lib_path: Option<PathBuf>,
    pub max_ctx: usize,
    pub n_slots: usize,
    pub max_pages: usize,
    pub kv_quant: KvQuant,
    /// True when `--kv-quant` or `AWZEAL_KV_BITS` was explicitly specified by the caller.
    pub kv_quant_explicit: bool,
    pub vram_headroom_gib: f64,
    pub ple_mode: PleMode,
    pub ple_cache_mb: usize,
    /// Optional external GGUF file holding `per_layer_token_embd.weight` (e.g. BF16 or Q8_0 engram sidecar).
    pub ple_file_path: Option<PathBuf>,
    pub laptop_8gb: bool,
    pub dflash2_path: Option<PathBuf>,
    pub dflash2_quant: i32,
    pub mtp_gguf_path: Option<PathBuf>,
    pub mmproj_path: Option<PathBuf>,
    /// Optional `.audioproj.gguf` audio projector sidecar path (`--audio-proj`).
    pub audio_proj_path: Option<PathBuf>,
    /// Optional Whisper encoder GGUF path (`--whisper-gguf`).
    pub whisper_gguf_path: Option<PathBuf>,
    /// Optional GGUF LoRA adapter paths to load onto GPU at startup (default scale 1.0).
    pub lora_paths: Vec<PathBuf>,
    /// Reserve VRAM for PKV snapshot entries (default from `AWZEAL_PKV_MAX_ENTRIES` or 4).
    pub pkv_reserve_entries: usize,
    /// Reserve VRAM for speculative checkpoints `spec_k` (0 = do not reserve).
    pub spec_reserve_k: usize,
}

impl EngineConfig {
    pub fn new(gguf_path: impl Into<PathBuf>) -> Self {
        Self {
            gguf_path: gguf_path.into(),
            lib_path: PathBuf::from(DEFAULT_AWZEAL_LIB_PATH),
            ple_cache_lib_path: Some(PathBuf::from(DEFAULT_PLE_CACHE_LIB_PATH)),
            max_ctx: 131_072,
            n_slots: 4,
            max_pages: 0,
            kv_quant: KvQuant::Fp16,
            kv_quant_explicit: false,
            vram_headroom_gib: 0.45,
            ple_mode: PleMode::Auto,
            ple_cache_mb: 384,
            ple_file_path: None,
            laptop_8gb: false,
            dflash2_path: None,
            dflash2_quant: 0,
            mtp_gguf_path: None,
            mmproj_path: None,
            audio_proj_path: None,
            whisper_gguf_path: None,
            lora_paths: Vec::new(),
            pkv_reserve_entries: 4,
            spec_reserve_k: 7,
        }
    }
}

/// Metadata summary for a loaded DFlash2 5-layer block-diffusion draft head.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DFlash2Info {
    pub path: PathBuf,
    pub tensors_loaded: usize,
    pub weight_bytes: usize,
    pub weight_mib: f64,
    pub weight_gib: f64,
    pub quant_mode: i32,
    pub load_s: f64,
    pub ready: bool,
    pub file_bytes: u64,
}

/// Metadata summary for a loaded `.mtp.gguf` draft head.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MtpInfo {
    pub path: PathBuf,
    pub tensors_loaded: usize,
    pub weight_bytes: usize,
    pub weight_mib: f64,
    pub weight_gib: f64,
    pub file_bytes: u64,
}

/// Metadata summary for a loaded `mmproj` vision projector.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MmProjInfo {
    pub path: PathBuf,
    pub vram_bytes: usize,
    pub dims: MmProjDims,
    #[serde(default)]
    pub mmproj_is_pixtral: bool,
}

/// Metadata summary for a loaded `.audioproj.gguf` + Whisper acoustic encoder.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AudioProjInfo {
    pub path: PathBuf,
    pub whisper_path: Option<PathBuf>,
    pub vram_bytes: usize,
    pub dims: AudioProjDims,
}

struct AnonArena {
    ptr: *mut u8,
    len: usize,
}

impl AnonArena {
    fn new(len: usize) -> Result<Self> {
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_PRIVATE | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(ZealError::Io(std::io::Error::last_os_error()));
        }
        Ok(Self {
            ptr: ptr as *mut u8,
            len,
        })
    }
}

impl Drop for AnonArena {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr as *mut libc::c_void, self.len);
            }
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

struct BonsaiRuntime {
    bonsai: Arc<BonsaiLib>,
    gpu_lib: Option<Arc<BonsaiGpuLib>>,
    _model_mmap: MmapRegion,
    _arena: AnonArena,
    has_cuda_resident: bool,
    has_vulkan: bool,
    n_embd: usize,
    vocab_size: usize,
    last_argmax: std::cell::Cell<i32>,
    last_logits_ptr: std::cell::Cell<*const c_float>,
    slot_rope_delta: [std::cell::Cell<i32>; 33],
    active_lora_scales: Vec<f32>,
    _loaded_loras: Vec<Option<crate::lora::LoraAdapterGguf>>,
    whisper_lib: Option<Arc<libloading::Library>>,
}

struct SuperintelligenceRuntime {
    lib: Arc<SuperintelligenceLib>,
    handle: *mut c_void,
    vocab_size: usize,
    last_argmax: std::cell::Cell<i32>,
    last_slot: std::cell::Cell<i32>,
}

/// High-level Plane 1 GPU/CPU inference engine owning a live `Q4Engine` / `Bonsai` / `Superintelligence` handle.
///
/// Designed to be owned exclusively by a dedicated OS scheduler thread (`Send`, lock-free launch),
/// while exposing `Arc<Qwen4Tokenizer>` for concurrent HTTP-thread tokenization.
pub struct Qwen4Engine {
    lib: Option<Arc<AwzealLib>>,
    bonsai: Option<BonsaiRuntime>,
    superintelligence: Option<SuperintelligenceRuntime>,
    handle: *mut c_void,
    gguf: GgufFile,
    tokenizer: Arc<Qwen4Tokenizer>,
    ple_hasher: PleHasher,
    ple_table: PleTable,
    ple_ggml_type: u32,
    ple_file_path: Option<PathBuf>,
    ple_tensor_bytes: u64,
    max_ctx: usize,
    n_slots: usize,
    max_pages: usize,
    kv_quant: KvQuant,
    kv_bytes_per_page: usize,
    n_layers: usize,
    n_embd: usize,
    n_experts: i32,
    exp_type: u32,
    gpu_weight_bytes: usize,
    graph_captured: bool,
    load_seconds: f64,
    dflash2_info: Option<DFlash2Info>,
    mtp_info: Option<MtpInfo>,
    mmproj_info: Option<MmProjInfo>,
    audio_proj_info: Option<AudioProjInfo>,
    lora_adapters: Vec<crate::lora::LoraAdapterInfo>,
    is_bonsai: bool,
    arch: String,
}

// SAFETY: `Qwen4Engine` is moved onto the dedicated GPU scheduler OS thread and never accessed concurrently.
unsafe impl Send for Qwen4Engine {}

impl Qwen4Engine {
    /// Load GGUF weights, allocate GPU KV pool, upload tensors via sequential `pread`,
    /// capture CUDA decode graphs, and attach optional DFlash2 / MTP / mmproj modules.
    pub fn load(cfg: EngineConfig) -> Result<Self> {
        let t0 = Instant::now();
        let gguf = GgufFile::open(&cfg.gguf_path)?;
        let arch = gguf.get_str("general.architecture").unwrap_or("").to_string();
        let is_dsv4 = arch == "deepseek4" || arch == "deepseek41";
        let is_bonsai =
            arch == "qwen35" || arch == "qwen35_dense" || arch == "qwen3" || arch == "mistral3";
        let is_superintelligence = arch == "superintelligence";
        if arch != "qwen4exp" && !is_dsv4 && !is_bonsai && !is_superintelligence {
            return Err(ZealError::InvalidGguf(format!(
                "unsupported general.architecture {arch:?}; expected \"qwen4exp\", \"deepseek4\", \"deepseek41\", \"qwen35\", \"qwen35_dense\", \"qwen3\", \"mistral3\", or \"superintelligence\""
            )));
        }

        if is_superintelligence {
            let mhc = gguf.get_u64("superintelligence.mhc_streams").unwrap_or(0);
            if mhc > 0 {
                return Err(ZealError::InvalidGguf(format!(
                    "superintelligence: superintelligence.mhc_streams={mhc} is unsupported (Superintelligence-4 4-stream mHC not implemented)"
                )));
            }
        }

        let tokenizer = Arc::new(Qwen4Tokenizer::from_gguf(&gguf)?);
        let n_embd = gguf
            .get_u64(&format!("{arch}.embedding_length"))
            .unwrap_or(if is_dsv4 {
                7168
            } else if arch == "mistral3" {
                5120
            } else if is_superintelligence {
                512
            } else if is_bonsai {
                2560
            } else {
                2048
            }) as usize;

        if is_superintelligence {
            if cfg.mmproj_path.is_some() || cfg.audio_proj_path.is_some() || cfg.whisper_gguf_path.is_some() {
                return Err(ZealError::InvalidArgument(
                    "superintelligence engine is text-only and does not support mmproj/audioproj/whisper".into(),
                ));
            }
            if !cfg.lora_paths.is_empty() {
                return Err(ZealError::InvalidArgument(
                    "superintelligence engine does not support LoRA adapters".into(),
                ));
            }
            let mut engine = Self::load_superintelligence(cfg, gguf, arch, tokenizer, n_embd)?;
            engine.load_seconds = t0.elapsed().as_secs_f64();
            return Ok(engine);
        }

        if is_bonsai {
            let mut engine = Self::load_bonsai(cfg.clone(), gguf, arch, tokenizer, n_embd, t0)?;
            if let Some(mm_path) = &cfg.mmproj_path {
                engine.attach_mmproj(mm_path)?;
            }
            if let Some(ap_path) = &cfg.audio_proj_path {
                engine.attach_audioproj(ap_path, cfg.whisper_gguf_path.as_deref())?;
            } else if cfg.whisper_gguf_path.is_some() {
                return Err(ZealError::InvalidArgument(
                    "--whisper-gguf requires --audio-proj to be specified".into(),
                ));
            }
            for lora_path in &cfg.lora_paths {
                engine.load_lora_adapter(lora_path)?;
            }
            engine.load_seconds = t0.elapsed().as_secs_f64();
            return Ok(engine);
        }

        let ple_hasher = if is_dsv4 {
            PleHasher::empty()
        } else {
            let mut ph = PleHasher::from_gguf(&gguf)?;
            if ph.audio_token_id() < 0 {
                if let Some(aid) = tokenizer.token_to_id("<|audio_pad|>") {
                    ph.set_audio_token_id(aid);
                }
            }
            ph
        };

        // Auto-select libawzeal_deepseek_v4*.so when loading deepseek4/41 with the default qwen4 lib path.
        let resolved_lib_path = if is_dsv4
            && cfg.lib_path.file_name().and_then(|s| s.to_str()).unwrap_or("").contains("qwen4")
        {
            let dir = cfg.lib_path.parent().unwrap_or_else(|| Path::new("/opt/awzeal/out-bonsai"));
            let cands = [
                dir.join("libawzeal_deepseek_v4_sm121.so"),
                dir.join("libawzeal_deepseek_v4.so"),
            ];
            cands
                .into_iter()
                .find(|p| p.is_file())
                .unwrap_or_else(|| cfg.lib_path.clone())
        } else {
            cfg.lib_path.clone()
        };
        let lib = AwzealLib::load(&resolved_lib_path)?;

        // Resolve PLE tensor source: optional external sidecar GGUF (`--ple-file`) or embedded in primary GGUF.
        let mut ext_ple_gguf: Option<GgufFile> = None;
        let ple_info = if is_dsv4 {
            None
        } else {
            let (ple_src_path, ple_tensor, ple_file_off) = if let Some(ext_path) = &cfg.ple_file_path
            {
                let ext = GgufFile::open(ext_path)?;
                let t = ext
                    .tensor("per_layer_token_embd.weight")
                    .ok_or_else(|| {
                        ZealError::MissingTensor(format!(
                            "per_layer_token_embd.weight in external --ple-file {}",
                            ext_path.display()
                        ))
                    })?
                    .clone();
                let off = ext.tensor_file_offset(&t);
                ext_ple_gguf = Some(ext);
                (ext_path.clone(), t, off)
            } else {
                let t = gguf
                    .tensor("per_layer_token_embd.weight")
                    .ok_or_else(|| ZealError::MissingTensor("per_layer_token_embd.weight".into()))?
                    .clone();
                let off = gguf.tensor_file_offset(&t);
                (cfg.gguf_path.clone(), t, off)
            };

            let req_rows = ple_hasher.config().required_rows();
            if ple_tensor.dims.len() != 2 || ple_tensor.dims[0] != 128 {
                return Err(ZealError::InvalidGguf(format!(
                    "unexpected per_layer_token_embd.weight dims {:?} in {} (expected [128, >= {req_rows}])",
                    ple_tensor.dims,
                    ple_src_path.display()
                )));
            }
            if req_rows > 0 && ple_tensor.dims[1] < req_rows {
                return Err(ZealError::InvalidGguf(format!(
                    "per_layer_token_embd.weight in {} has {} rows, but model requires at least {req_rows} rows",
                    ple_src_path.display(),
                    ple_tensor.dims[1]
                )));
            }
            let row_bytes = ple_row_bytes_for_ggml_type(ple_tensor.ggml_type)?;
            let ple_nbytes = ple_tensor.nbytes as u64;
            Some((
                ple_src_path,
                ple_file_off,
                ple_tensor.nbytes,
                ple_nbytes,
                ple_tensor.ggml_type,
                row_bytes,
            ))
        };

        let (free_b, total_b) = lib.vram_info();
        let gpu_vram_gib = if total_b > 0 {
            Some((total_b as f64) / (1024.0 * 1024.0 * 1024.0))
        } else {
            None
        };
        let prof = resolve_ple_profile(
            cfg.ple_mode,
            cfg.ple_cache_mb,
            cfg.laptop_8gb,
            None,
            gpu_vram_gib,
            ple_info.as_ref().map(|x| x.3).unwrap_or(0),
        );

        let mut kv_quant = cfg.kv_quant;
        let mut n_slots = cfg.n_slots.max(1);
        let mut max_ctx = cfg.max_ctx.max(256);
        let mut headroom_gib = cfg.vram_headroom_gib;
        if cfg.laptop_8gb {
            kv_quant = KvQuant::parse(&prof.kv_quant).unwrap_or(KvQuant::Tq2);
            n_slots = n_slots.min(prof.n_slots);
            max_ctx = max_ctx.min(prof.max_ctx);
            headroom_gib = headroom_gib.max(prof.vram_headroom_gib);
        }

        if kv_quant.as_int() >= 2 && lib.q4_kv_format.is_none() {
            return Err(ZealError::Library(format!(
                "{} has no {} KV kernels",
                cfg.lib_path.display(),
                kv_quant.as_str()
            )));
        }

        let weights_bytes: usize = gguf
            .tensors()
            .iter()
            .filter(|t| t.name != "per_layer_token_embd.weight")
            .map(|t| t.nbytes)
            .sum();
        let exp_type = gguf
            .tensor("blk.0.ffn_gate_exps.weight")
            .map(|t| t.ggml_type)
            .unwrap_or(12);

        let mut bytes_per_page = if is_dsv4 {
            64 * 1024
        } else {
            kv_quant.page_bytes()
        };
        let mut state_overhead: usize =
            (n_slots + 1) * (66 * 1024 * 1024) + (110 * 1024 * 1024);
        let pkv_entry_bytes: usize = 66_179_072;
        let mut effective_pkv_entries = if lib.q4_pkv_enabled.is_some() {
            cfg.pkv_reserve_entries
        } else {
            0
        };
        if lib.q4_spec_step.is_some() && cfg.spec_reserve_k >= 2 {
            state_overhead =
                state_overhead.saturating_add((cfg.spec_reserve_k - 1) * 66_179_072);
        }
        if let Some(mtp_p) = &cfg.mtp_gguf_path {
            if let Ok(md) = std::fs::metadata(mtp_p) {
                state_overhead = state_overhead.saturating_add(
                    md.len() as usize + (n_slots + 1) * (24 * 1024 * 1024) + (32 * 1024 * 1024),
                );
            }
        }
        if let Some(df2_p) = &cfg.dflash2_path {
            if let Ok(md) = std::fs::metadata(df2_p) {
                let df2_est = if cfg.dflash2_quant == 1 {
                    560 * 1024 * 1024
                } else {
                    md.len() as usize
                };
                state_overhead = state_overhead.saturating_add(
                    df2_est + (n_slots + 1) * (11 * 1024 * 1024) + (48 * 1024 * 1024),
                );
            }
        }
        if let Some(mm_p) = &cfg.mmproj_path {
            if let Ok(md) = std::fs::metadata(mm_p) {
                let sz = md.len() as usize;
                state_overhead =
                    state_overhead.saturating_add(sz.max(900 * 1024 * 1024) + 96 * 1024 * 1024);
            }
        }

        let headroom_bytes = (headroom_gib * (1024.0 * 1024.0 * 1024.0)) as usize;
        // Never let the Prefix-KV DeltaNet snapshot arena starve the physical KV page pool
        // down to the 64 MiB floor (319 pages). Automatically shrink AWZEAL_PKV_MAX_ENTRIES
        // first until at least max(n_slots * 32 pages, 256 MiB) is available for KV pages.
        let min_kv_bytes = (n_slots.saturating_mul(32).saturating_mul(bytes_per_page))
            .max(256 * 1024 * 1024);
        let base_budget = free_b
            .saturating_sub(weights_bytes)
            .saturating_sub(state_overhead)
            .saturating_sub(headroom_bytes);
        if effective_pkv_entries > 0 {
            let pkv_bytes = effective_pkv_entries.saturating_mul(pkv_entry_bytes);
            if base_budget.saturating_sub(pkv_bytes) < min_kv_bytes {
                let max_pkv_bytes = base_budget.saturating_sub(min_kv_bytes);
                let shrunk = max_pkv_bytes / pkv_entry_bytes;
                eprintln!(
                    "[awzeal-ffi] VRAM tight at boot (free={:.2} GiB, base_budget={:.2} GiB): shrinking AWZEAL_PKV_MAX_ENTRIES {} -> {} to protect KV page pool",
                    free_b as f64 / (1024.0 * 1024.0 * 1024.0),
                    base_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                    effective_pkv_entries,
                    shrunk,
                );
                effective_pkv_entries = shrunk;
                std::env::set_var("AWZEAL_PKV_MAX_ENTRIES", effective_pkv_entries.to_string());
            }
            state_overhead =
                state_overhead.saturating_add(effective_pkv_entries.saturating_mul(pkv_entry_bytes));
        }

        let avail_for_kv = free_b
            .saturating_sub(weights_bytes)
            .saturating_sub(state_overhead)
            .saturating_sub(headroom_bytes)
            .max(64 * 1024 * 1024);
        let max_fit_pages = (avail_for_kv / bytes_per_page).max(16);
        let desired_pages = if cfg.max_pages > 0 {
            cfg.max_pages.min(max_fit_pages)
        } else {
            let slot_mul = n_slots.clamp(1, 4);
            (max_ctx.div_ceil(64) * slot_mul).min(max_fit_pages)
        };
        let effective_max_ctx = max_ctx.min(desired_pages * 64);

        let eps_key = format!("{arch}.attention.layer_norm_rms_epsilon");
        let eps = gguf
            .get_f32(&eps_key)
            .ok_or_else(|| ZealError::MissingMetadata(eps_key))?;
        let rope_key = format!("{arch}.rope.freq_base");
        let rope_base = gguf
            .get_f32(&rope_key)
            .ok_or_else(|| ZealError::MissingMetadata(rope_key))?;
        let n_layers = gguf
            .get_u64(&format!("{arch}.block_count"))
            .unwrap_or(if is_dsv4 { 43 } else { 40 }) as usize;

        let handle = unsafe {
            (lib.q4_create_v2)(
                effective_max_ctx as c_int,
                n_slots as c_int,
                desired_pages as c_int,
                kv_quant.as_int(),
                eps,
                rope_base,
            )
        };
        if handle.is_null() {
            return Err(ZealError::NullHandle {
                func: "q4_create_v2",
            });
        }

        // Configure DeepSeek-V4 / V4.1 hyperparameters from GGUF metadata before tensor upload.
        if is_dsv4 {
            if let Some(f_cfg) = lib.dsv4_configure {
                let n_embd = gguf.get_u64(&format!("{arch}.embedding_length")).unwrap_or(4096) as c_int;
                let n_vocab = tokenizer.vocab_size() as c_int;
                let n_head = gguf.get_u64(&format!("{arch}.attention.head_count")).unwrap_or(64) as c_int;
                let n_head_dim = gguf.get_u64(&format!("{arch}.attention.key_length")).unwrap_or(512) as c_int;
                let n_rot = gguf.get_u64(&format!("{arch}.rope.dimension_count")).unwrap_or(64) as c_int;
                let q_lora_rank = gguf.get_u64(&format!("{arch}.attention.q_lora_rank")).unwrap_or(1024) as c_int;
                let o_groups = gguf.get_u64(&format!("{arch}.attention.output_group_count")).unwrap_or(8) as c_int;
                let o_lora_rank = gguf.get_u64(&format!("{arch}.attention.output_lora_rank")).unwrap_or(1024) as c_int;
                let n_swa = gguf.get_u64(&format!("{arch}.attention.sliding_window")).unwrap_or(128) as c_int;
                let n_exp = gguf.get_u64(&format!("{arch}.expert_count")).unwrap_or(256) as c_int;
                let n_exp_used = gguf.get_u64(&format!("{arch}.expert_used_count")).unwrap_or(6) as c_int;
                let n_ff_exp = gguf.get_u64(&format!("{arch}.expert_feed_forward_length")).unwrap_or(2048) as c_int;
                let n_exp_sh = gguf.get_u64(&format!("{arch}.expert_shared_count")).unwrap_or(1) as c_int;
                let exp_w_scale = gguf.get_f32(&format!("{arch}.expert_weights_scale")).unwrap_or(1.5);
                let exp_w_norm = gguf.get_u64(&format!("{arch}.expert_weights_norm")).unwrap_or(1) as c_int;
                let hc_mult = gguf.get_u64(&format!("{arch}.hyper_connection.count")).unwrap_or(4) as c_int;
                let hc_sinkhorn = gguf.get_u64(&format!("{arch}.hyper_connection.sinkhorn_iterations")).unwrap_or(20) as c_int;
                let hc_eps = gguf.get_f32(&format!("{arch}.hyper_connection.epsilon")).unwrap_or(1e-6);
                let hash_layers = gguf.get_u64(&format!("{arch}.hash_layer_count")).unwrap_or(3) as c_int;
                let comp_rope_base = gguf.get_f32(&format!("{arch}.attention.compress_rope_freq_base")).unwrap_or(160_000.0);
                let yarn_factor = gguf.get_f32(&format!("{arch}.rope.scaling.factor")).unwrap_or(16.0);
                let yarn_orig_ctx = gguf.get_u64(&format!("{arch}.rope.scaling.original_context_length")).unwrap_or(65_536) as c_int;
                let yarn_beta_fast = gguf.get_f32(&format!("{arch}.rope.scaling.yarn_beta_fast")).unwrap_or(32.0);
                let yarn_beta_slow = gguf.get_f32(&format!("{arch}.rope.scaling.yarn_beta_slow")).unwrap_or(1.0);
                let idx_n_head = gguf.get_u64(&format!("{arch}.attention.indexer.head_count")).unwrap_or(64) as c_int;
                let idx_hdim = gguf.get_u64(&format!("{arch}.attention.indexer.key_length")).unwrap_or(128) as c_int;
                let idx_topk = gguf.get_u64(&format!("{arch}.attention.indexer.top_k")).unwrap_or(512) as c_int;
                let is_v41 = if arch == "deepseek41" { 1 } else { 0 };
                unsafe {
                    f_cfg(
                        handle,
                        n_layers as c_int,
                        n_embd,
                        n_vocab,
                        n_head,
                        n_head_dim,
                        n_rot,
                        q_lora_rank,
                        o_groups,
                        o_lora_rank,
                        n_swa,
                        n_exp,
                        n_exp_used,
                        n_ff_exp,
                        n_exp_sh,
                        exp_w_scale,
                        exp_w_norm,
                        hc_mult,
                        hc_sinkhorn,
                        hc_eps,
                        hash_layers,
                        comp_rope_base,
                        yarn_factor,
                        yarn_orig_ctx,
                        yarn_beta_fast,
                        yarn_beta_slow,
                        idx_n_head,
                        idx_hdim,
                        idx_topk,
                        is_v41,
                    );
                }
            }
            if let Some(f_arr) = lib.dsv4_set_layer_arrays {
                let ratios = gguf.get_i32_vec(&format!("{arch}.attention.compress_ratios"));
                let clamp_exp = gguf.get_f32_vec(&format!("{arch}.swiglu_clamp_exp"));
                let clamp_sh = gguf
                    .get_f32_vec(&format!("{arch}.swiglu_clamp_shexp"))
                    .or_else(|| clamp_exp.clone());
                let cnt = n_layers.min(
                    ratios.as_ref().map(|v| v.len()).unwrap_or(n_layers),
                );
                unsafe {
                    f_arr(
                        handle,
                        ratios.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null()),
                        clamp_exp.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null()),
                        clamp_sh.as_ref().map(|v| v.as_ptr()).unwrap_or(std::ptr::null()),
                        cnt as c_int,
                    );
                }
            }
        }

        // Cross-check engine's KV page byte count.
        if let Some(f_pb) = lib.q4_kv_page_bytes {
            let pb = unsafe { f_pb(handle) };
            if pb != bytes_per_page && pb > 0 {
                if is_dsv4
                    || (std::env::var("AWZEAL_ALLOW_SLICE_KV").ok().as_deref() == Some("1")
                        && bytes_per_page.is_multiple_of(pb))
                {
                    bytes_per_page = pb;
                } else {
                    if let Some(destroy) = lib.q4_destroy_v2 {
                        unsafe { destroy(handle) };
                    }
                    return Err(ZealError::Library(format!(
                        "KV page bytes mismatch for {}: engine={pb} expected={bytes_per_page}",
                        kv_quant.as_str()
                    )));
                }
            }
        }

        // Bind dynamic expert count before any tensor uploads.
        let n_experts = gguf.expert_count(256) as i32;
        if let Some(f_ne) = lib.q4_set_n_experts {
            let rc = unsafe { f_ne(handle, n_experts) };
            if rc != 0 {
                if let Some(destroy) = lib.q4_destroy_v2 {
                    unsafe { destroy(handle) };
                }
                return Err(ZealError::FfiCallFailed {
                    func: "q4_set_n_experts",
                    rc: rc as i64,
                });
            }
        } else if n_experts != 256 {
            if let Some(destroy) = lib.q4_destroy_v2 {
                unsafe { destroy(handle) };
            }
            return Err(ZealError::Library(format!(
                "engine is fixed-256-expert but GGUF has expert_count={n_experts}"
            )));
        }

        // Attach PLE table (0 B VRAM) for qwen4exp; Empty for deepseek4/41.
        let (ple_table, ple_ggml_type, ple_tensor_bytes) = if let Some((
            ple_src_path,
            ple_file_off,
            ple_tensor_nbytes,
            ple_nbytes,
            ple_ggml_type,
            ple_row_bytes,
        )) = ple_info
        {
            if let Some(f_ple) = lib.q4_set_ple_type {
                let rc = unsafe { f_ple(handle, ple_ggml_type as c_int) };
                if rc != 0 {
                    if let Some(destroy) = lib.q4_destroy_v2 {
                        unsafe { destroy(handle) };
                    }
                    return Err(ZealError::FfiCallFailed {
                        func: "q4_set_ple_type",
                        rc: rc as i64,
                    });
                }
            } else if ple_ggml_type != GGML_TYPE_Q5_0 {
                if let Some(destroy) = lib.q4_destroy_v2 {
                    unsafe { destroy(handle) };
                }
                return Err(ZealError::Library(format!(
                    "PLE dtype {} (ggml_type={ple_ggml_type}) requires libawzeal_qwen4_v2.so with q4_set_ple_type support",
                    ple_type_name(ple_ggml_type)
                )));
            }

            let ple_lib_cand = cfg
                .ple_cache_lib_path
                .as_ref()
                .filter(|p| p.is_file())
                .cloned()
                .or_else(|| {
                    resolved_lib_path
                        .parent()
                        .map(|d| d.join("libawzeal_ple_cache.so"))
                        .filter(|p| p.is_file())
                });
            let ple_lib = ple_lib_cand
                .as_ref()
                .and_then(|p| PleCacheLib::load(p).ok());
            let ple_fd = ext_ple_gguf
                .as_ref()
                .map(GgufFile::raw_fd)
                .unwrap_or_else(|| gguf.raw_fd());

            let tbl = match prof.ple_mode {
                PleMode::Ram => PleTable::load_ram(&ple_src_path, ple_file_off, ple_tensor_nbytes)?,
                PleMode::SsdLru => {
                    let pl = ple_lib.ok_or_else(|| {
                        ZealError::Library(
                            "ple_mode=ssd-lru requires libawzeal_ple_cache.so".into(),
                        )
                    })?;
                    let dontneed_every = resolve_ple_dontneed_every(
                        prof.ple_cache_mb,
                        std::env::var("AWZEAL_PLE_DONTNEED_EVERY").ok().as_deref(),
                    );
                    PleTable::open_ssd_lru(
                        pl,
                        ple_fd,
                        ple_file_off,
                        ple_nbytes,
                        ple_row_bytes,
                        prof.ple_cache_mb,
                        (n_slots * 2).max(32) as u32,
                        dontneed_every,
                    )?
                }
                PleMode::Mmap | PleMode::Auto => PleTable::open_mmap_with_row_bytes(
                    ple_lib,
                    ple_fd,
                    ple_file_off,
                    ple_nbytes,
                    ple_row_bytes,
                )?,
            };
            // Drop external header-mmap GGUF now that PleTable owns its dup'd fd / MADV_RANDOM map / RAM buffer.
            drop(ext_ple_gguf);
            (tbl, ple_ggml_type, ple_nbytes)
        } else {
            (PleTable::Empty, 0, 0)
        };

        // Upload globals and 40 transformer layers sequentially via pread.
        let mut gpu_weight_bytes = 0usize;
        let mut scratch_buf = Vec::new();
        for tensor in gguf.tensors() {
            if tensor.name == "per_layer_token_embd.weight"
                || tensor.name.ends_with(".engram_embd.weight")
                || tensor.name.ends_with(".engram_keys.weight")
            {
                continue;
            }
            gguf.pread_tensor(tensor, &mut scratch_buf)?;
            if !tensor.name.starts_with("blk.") {
                let cname = to_cstring(&tensor.name)?;
                let rc = unsafe {
                    (lib.q4_load_global)(
                        handle,
                        cname.as_ptr(),
                        scratch_buf.as_ptr() as *const c_void,
                        tensor.nbytes,
                        tensor.ggml_type as c_int,
                    )
                };
                if rc < 0 {
                    if let Some(destroy) = lib.q4_destroy_v2 {
                        unsafe { destroy(handle) };
                    }
                    return Err(ZealError::FfiCallFailed {
                        func: "q4_load_global",
                        rc: rc as i64,
                    });
                }
                if rc == 0 {
                    gpu_weight_bytes += tensor.nbytes;
                }
            } else {
                let mut parts = tensor.name.splitn(3, '.');
                let _blk = parts.next();
                let il_str = parts.next().ok_or_else(|| {
                    ZealError::InvalidGguf(format!("malformed layer tensor name {}", tensor.name))
                })?;
                let suffix = parts.next().ok_or_else(|| {
                    ZealError::InvalidGguf(format!("malformed layer tensor name {}", tensor.name))
                })?;
                let il: c_int = il_str.parse().map_err(|_| {
                    ZealError::InvalidGguf(format!("bad layer index in {}", tensor.name))
                })?;
                let csuf = to_cstring(suffix)?;
                let rc = unsafe {
                    (lib.q4_load_layer_tensor)(
                        handle,
                        il,
                        csuf.as_ptr(),
                        scratch_buf.as_ptr() as *const c_void,
                        tensor.nbytes,
                        tensor.ggml_type as c_int,
                        0,
                    )
                };
                if rc < 0 {
                    if let Some(destroy) = lib.q4_destroy_v2 {
                        unsafe { destroy(handle) };
                    }
                    return Err(ZealError::FfiCallFailed {
                        func: "q4_load_layer_tensor",
                        rc: rc as i64,
                    });
                }
                if rc == 0 {
                    gpu_weight_bytes += tensor.nbytes;
                }
            }
        }
        drop(scratch_buf);

        let mut engine = Self {
            lib: Some(lib),
            bonsai: None,
            superintelligence: None,
            handle,
            gguf,
            tokenizer,
            ple_hasher,
            ple_table,
            ple_ggml_type,
            ple_file_path: cfg.ple_file_path.clone(),
            ple_tensor_bytes,
            max_ctx: effective_max_ctx,
            n_slots,
            max_pages: desired_pages,
            kv_quant,
            kv_bytes_per_page: bytes_per_page,
            n_layers,
            n_embd,
            n_experts,
            exp_type,
            gpu_weight_bytes,
            graph_captured: false,
            load_seconds: 0.0,
            dflash2_info: None,
            mtp_info: None,
            mmproj_info: None,
            audio_proj_info: None,
            lora_adapters: Vec::new(),
            is_bonsai: false,
            arch,
        };

        // Load DFlash2 BEFORE CUDA graph capture so decode graphs include target hidden-state capture.
        if let Some(df2_path) = &cfg.dflash2_path {
            let info = engine.load_dflash2(df2_path, 248_077, true, cfg.dflash2_quant, None)?;
            engine.gpu_weight_bytes += info.weight_bytes;
        }

        let awz_lib = engine.awz_lib()?.clone();
        let rc_graph = unsafe { (awz_lib.q4_capture_graph)(engine.handle) };
        engine.graph_captured = rc_graph == 0;

        if let Some(mtp_path) = &cfg.mtp_gguf_path {
            let info = engine.load_mtp(mtp_path, 0)?;
            engine.gpu_weight_bytes += info.weight_bytes;
        }
        if let Some(mm_path) = &cfg.mmproj_path {
            engine.attach_mmproj(mm_path)?;
        }
        if let Some(ap_path) = &cfg.audio_proj_path {
            engine.attach_audioproj(ap_path, cfg.whisper_gguf_path.as_deref())?;
        } else if cfg.whisper_gguf_path.is_some() {
            return Err(ZealError::InvalidArgument(
                "--whisper-gguf requires --audio-proj to be specified".into(),
            ));
        }
        for lora_path in &cfg.lora_paths {
            engine.load_lora_adapter(lora_path)?;
        }

        engine.load_seconds = t0.elapsed().as_secs_f64();
        Ok(engine)
    }

    fn load_bonsai(
        cfg: EngineConfig,
        primary_gguf: GgufFile,
        arch: String,
        tokenizer: Arc<Qwen4Tokenizer>,
        n_embd: usize,
        _t0: Instant,
    ) -> Result<Self> {
        let n_layers = primary_gguf
            .get_u64(&format!("{arch}.block_count"))
            .unwrap_or(32) as usize;
        let effective_max_ctx = cfg.max_ctx.max(256);

        let dir = cfg
            .lib_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("/opt/awzeal/out-bonsai"));
        let lib_fname = cfg
            .lib_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let bonsai_path = if lib_fname.contains("bonsai") && cfg.lib_path.is_file() {
            cfg.lib_path.clone()
        } else {
            [
                dir.join("libawzeal_bonsai.so"),
                PathBuf::from("/opt/awzeal/out-bonsai/libawzeal_bonsai.so"),
                PathBuf::from("build/libawzeal_bonsai.so"),
            ]
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                ZealError::Library(format!(
                    "could not find libawzeal_bonsai.so for {arch}"
                ))
            })?
        };
        let bonsai = BonsaiLib::load(&bonsai_path)?;

        let want_cpu_only = lib_fname.contains("bonsai");
        let want_vulkan = lib_fname.contains("vulkan");
        let gpu_lib = if want_cpu_only {
            None
        } else if want_vulkan {
            Some(BonsaiGpuLib::load(&cfg.lib_path)?)
        } else {
            let cuda_cand = if lib_fname.contains("cuda") && cfg.lib_path.is_file() {
                Some(cfg.lib_path.clone())
            } else {
                [
                    dir.join("libawzeal_cuda.so"),
                    PathBuf::from("/opt/awzeal/out-bonsai/libawzeal_cuda.so"),
                    PathBuf::from("build/libawzeal_cuda.so"),
                ]
                .into_iter()
                .find(|p| p.is_file())
            };
            if let Some(cp) = cuda_cand {
                Some(BonsaiGpuLib::load(&cp)?)
            } else {
                let vk_cand = [
                    dir.join("libawzeal_vulkan.so"),
                    PathBuf::from("/opt/awzeal/out-bonsai/libawzeal_vulkan.so"),
                    PathBuf::from("build/libawzeal_vulkan.so"),
                ]
                .into_iter()
                .find(|p| p.is_file());
                match vk_cand {
                    Some(vp) => Some(BonsaiGpuLib::load(&vp)?),
                    None => None,
                }
            }
        };

        let use_cuda_resident = gpu_lib
            .as_ref()
            .is_some_and(|g| g.awzeal_cuda_init.is_some() && g.awzeal_cuda_attach_model.is_some());
        if use_cuda_resident {
            if let Some(f_gpu_kv) = bonsai.bz_set_gpu_only_kv {
                unsafe { f_gpu_kv(1) };
            }
        }

        let arena_bytes: usize = if use_cuda_resident {
            256 * 1024 * 1024
        } else {
            4 * 1024 * 1024 * 1024
        };
        let mut arena = AnonArena::new(arena_bytes)?;
        let f_model = std::fs::File::open(primary_gguf.path())?;
        let model_mmap = MmapRegion::map_file(&f_model, false)?;

        let mut rc_init = unsafe {
            (bonsai.bz_init)(
                model_mmap.as_ptr(),
                model_mmap.len() as u64,
                arena.ptr,
                arena.len as u64,
                effective_max_ctx as i64,
            )
        };
        if rc_init < 0 {
            let needed = unsafe { (bonsai.bz_stat)(6) };
            if needed > arena.len as i64 && needed <= 16 * 1024 * 1024 * 1024 {
                let grown = (needed as usize).saturating_add(64 * 1024 * 1024);
                arena = AnonArena::new(grown)?;
                rc_init = unsafe {
                    (bonsai.bz_init)(
                        model_mmap.as_ptr(),
                        model_mmap.len() as u64,
                        arena.ptr,
                        arena.len as u64,
                        effective_max_ctx as i64,
                    )
                };
            }
            if rc_init < 0 {
                return Err(ZealError::InvalidGguf(format!(
                    "bz_init failed with rc={rc_init} (arena_needed={needed} bytes)"
                )));
            }
        }

        let mut has_cuda_resident = false;
        let mut has_vulkan = false;
        let mut n_slots = 1usize;
        if let Some(glib) = &gpu_lib {
            let mut hooks = BzGpuHooks::default();
            if use_cuda_resident {
                if let Some(f_kv) = glib.awzeal_cuda_set_kv_fp16 {
                    let want_fp16 = if cfg.kv_quant_explicit && cfg.kv_quant == KvQuant::Tq2 {
                        0
                    } else {
                        1
                    };
                    unsafe { f_kv(want_fp16) };
                }
                let f_cinit = glib.awzeal_cuda_init.expect("checked");
                let f_attach = glib.awzeal_cuda_attach_model.expect("checked");
                if unsafe { f_cinit(&mut hooks, 1000) } != 0 {
                    return Err(ZealError::Library("awzeal_cuda_init failed".into()));
                }
                let mut desc: Box<BzModelDesc> =
                    unsafe { Box::new(std::mem::zeroed::<BzModelDesc>()) };
                if unsafe { (bonsai.bz_fill_model_desc)(desc.as_mut()) } != 0 {
                    return Err(ZealError::Library("bz_fill_model_desc failed".into()));
                }
                let arc = unsafe { f_attach(desc.as_ref(), &mut hooks) };
                if arc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "awzeal_cuda_attach_model",
                        rc: arc as i64,
                    });
                }
                unsafe { (bonsai.bz_set_gpu_hooks)(&hooks) };
                has_cuda_resident = true;
                if let Some(f_ns) = glib.awzeal_cuda_num_slots {
                    let ns = unsafe { f_ns() };
                    if ns > 0 {
                        n_slots = ns as usize;
                    }
                }
            } else if let Some(f_vinit) = glib.awzeal_vulkan_init {
                let vrc = unsafe { f_vinit(&mut hooks, 1000) };
                if vrc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "awzeal_vulkan_init",
                        rc: vrc as i64,
                    });
                }
                unsafe { (bonsai.bz_set_gpu_hooks)(&hooks) };
                has_vulkan = true;
            }
        }

        let vocab_size = tokenizer.vocab_size();
        let gpu_weight_bytes = if has_cuda_resident || has_vulkan {
            primary_gguf.file_size() as usize
        } else {
            0
        };
        let eff_kv_quant =
            if has_cuda_resident && (!cfg.kv_quant_explicit || cfg.kv_quant != KvQuant::Tq2) {
                KvQuant::Fp16
            } else {
                cfg.kv_quant
            };
        let rt = BonsaiRuntime {
            bonsai,
            gpu_lib,
            _model_mmap: model_mmap,
            _arena: arena,
            has_cuda_resident,
            has_vulkan,
            n_embd,
            vocab_size,
            last_argmax: std::cell::Cell::new(0),
            last_logits_ptr: std::cell::Cell::new(std::ptr::null()),
            slot_rope_delta: std::array::from_fn(|_| std::cell::Cell::new(0)),
            active_lora_scales: Vec::new(),
            _loaded_loras: Vec::new(),
            whisper_lib: None,
        };

        Ok(Self {
            lib: None,
            bonsai: Some(rt),
            superintelligence: None,
            handle: std::ptr::null_mut(),
            gguf: primary_gguf,
            tokenizer,
            ple_hasher: PleHasher::empty(),
            ple_table: PleTable::Empty,
            ple_ggml_type: 0,
            ple_file_path: None,
            ple_tensor_bytes: 0,
            max_ctx: effective_max_ctx,
            n_slots,
            max_pages: effective_max_ctx / 64,
            kv_quant: eff_kv_quant,
            kv_bytes_per_page: 0,
            n_layers,
            n_embd,
            n_experts: 0,
            exp_type: 0,
            gpu_weight_bytes,
            graph_captured: has_cuda_resident,
            load_seconds: 0.0,
            dflash2_info: None,
            mtp_info: None,
            mmproj_info: None,
            audio_proj_info: None,
            lora_adapters: Vec::new(),
            is_bonsai: true,
            arch,
        })
    }

    fn load_superintelligence(
        cfg: EngineConfig,
        primary_gguf: GgufFile,
        arch: String,
        tokenizer: Arc<Qwen4Tokenizer>,
        n_embd: usize,
    ) -> Result<Self> {
        let dir = cfg
            .lib_path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("/opt/awzeal/out-bonsai"));
        let lib_fname = cfg
            .lib_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("");
        let si_path = if lib_fname.contains("superintelligence") && cfg.lib_path.is_file() {
            cfg.lib_path.clone()
        } else {
            [
                dir.join("libawzeal_superintelligence.so"),
                PathBuf::from("/opt/awzeal/out-bonsai/libawzeal_superintelligence.so"),
                PathBuf::from("build/libawzeal_superintelligence.so"),
            ]
            .into_iter()
            .find(|p| p.is_file())
            .ok_or_else(|| {
                ZealError::Library(format!(
                    "could not find libawzeal_superintelligence.so for {arch}"
                ))
            })?
        };
        let lib = SuperintelligenceLib::load(&si_path)?;

        let gguf_str = primary_gguf
            .path()
            .to_str()
            .ok_or_else(|| ZealError::InvalidArgument("non-UTF-8 GGUF path".into()))?;
        let c_gguf = to_cstring(gguf_str)?;
        let req_ctx = cfg.max_ctx.max(1) as c_int;
        let req_slots = cfg.n_slots.clamp(1, 32) as c_int;
        let n_threads = std::env::var("AWZEAL_SI_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<c_int>().ok())
            .unwrap_or(0);
        let mut err_buf = vec![0 as std::os::raw::c_char; 512];
        let handle = unsafe {
            (lib.si_create)(
                c_gguf.as_ptr(),
                req_ctx,
                req_slots,
                n_threads,
                err_buf.as_mut_ptr(),
                err_buf.len() as c_int,
            )
        };
        if handle.is_null() {
            let msg = c_err_to_string(&err_buf);
            return Err(ZealError::InvalidGguf(if msg.is_empty() {
                "si_create failed".into()
            } else {
                msg
            }));
        }

        let effective_max_ctx = unsafe { (lib.si_max_ctx)(handle) }.max(1) as usize;
        let n_slots = unsafe { (lib.si_n_slots)(handle) }.max(1) as usize;
        let n_layers = unsafe { (lib.si_n_layer)(handle) }.max(1) as usize;
        let eff_n_embd = unsafe { (lib.si_n_embd)(handle) }.max(n_embd as i64) as usize;
        let vocab_size = unsafe { (lib.si_n_vocab)(handle) }.max(1) as usize;

        let rt = SuperintelligenceRuntime {
            lib,
            handle,
            vocab_size,
            last_argmax: std::cell::Cell::new(0),
            last_slot: std::cell::Cell::new(0),
        };

        Ok(Self {
            lib: None,
            bonsai: None,
            superintelligence: Some(rt),
            handle: std::ptr::null_mut(),
            gguf: primary_gguf,
            tokenizer,
            ple_hasher: PleHasher::empty(),
            ple_table: PleTable::Empty,
            ple_ggml_type: 0,
            ple_file_path: None,
            ple_tensor_bytes: 0,
            max_ctx: effective_max_ctx,
            n_slots,
            max_pages: effective_max_ctx.div_ceil(64) * n_slots,
            kv_quant: KvQuant::Fp16,
            kv_bytes_per_page: 0,
            n_layers,
            n_embd: eff_n_embd,
            n_experts: 0,
            exp_type: 0,
            gpu_weight_bytes: 0,
            graph_captured: false,
            load_seconds: 0.0,
            dflash2_info: None,
            mtp_info: None,
            mmproj_info: None,
            audio_proj_info: None,
            lora_adapters: Vec::new(),
            is_bonsai: false,
            arch,
        })
    }

    // ------------------------------------------------------------------ Introspection

    fn awz_lib(&self) -> Result<&Arc<AwzealLib>> {
        self.lib
            .as_ref()
            .ok_or(ZealError::Library("operation requires Qwen4/DeepSeek4 AwzealLib".into()))
    }

    pub fn lib(&self) -> Option<&Arc<AwzealLib>> {
        self.lib.as_ref()
    }

    pub fn is_bonsai(&self) -> bool {
        self.is_bonsai
    }

    pub fn is_superintelligence(&self) -> bool {
        self.superintelligence.is_some()
    }

    pub fn is_mistral3(&self) -> bool {
        self.arch == "mistral3"
    }

    pub fn architecture(&self) -> &str {
        &self.arch
    }

    pub fn is_vulkan(&self) -> bool {
        self.bonsai.as_ref().is_some_and(|r| r.has_vulkan)
    }

    pub fn n_embd(&self) -> usize {
        self.n_embd
    }

    pub fn raw_handle(&self) -> *mut c_void {
        self.handle
    }

    pub fn ple_ptr(&self) -> *const c_void {
        self.ple_table.data_ptr()
    }

    pub fn gguf(&self) -> &GgufFile {
        &self.gguf
    }

    pub fn tokenizer(&self) -> Arc<Qwen4Tokenizer> {
        Arc::clone(&self.tokenizer)
    }

    pub fn ple_hasher(&self) -> &PleHasher {
        &self.ple_hasher
    }

    pub fn ple_mode(&self) -> PleMode {
        self.ple_table.mode()
    }

    pub fn ple_stats(&self) -> PleTableStats {
        self.ple_table.stats()
    }

    pub fn ple_ggml_type(&self) -> u32 {
        self.ple_ggml_type
    }

    pub fn ple_type_name(&self) -> &'static str {
        if self.ple_tensor_bytes == 0 {
            "none"
        } else {
            ple_type_name(self.ple_ggml_type)
        }
    }

    pub fn ple_file_path(&self) -> Option<&Path> {
        self.ple_file_path.as_deref()
    }

    pub fn ple_tensor_bytes(&self) -> u64 {
        self.ple_tensor_bytes
    }

    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    pub fn n_slots(&self) -> usize {
        self.n_slots
    }

    pub fn max_pages(&self) -> usize {
        self.max_pages
    }

    pub fn kv_quant(&self) -> KvQuant {
        self.kv_quant
    }

    pub fn kv_bytes_per_page(&self) -> usize {
        self.kv_bytes_per_page
    }

    pub fn n_experts(&self) -> i32 {
        self.n_experts
    }

    pub fn exp_type(&self) -> u32 {
        self.exp_type
    }

    pub fn gpu_weight_bytes(&self) -> usize {
        self.gpu_weight_bytes
    }

    pub fn n_layers(&self) -> usize {
        self.n_layers
    }

    pub fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    pub fn graph_captured(&self) -> bool {
        self.graph_captured
    }

    pub fn load_seconds(&self) -> f64 {
        self.load_seconds
    }

    pub fn dflash2_info(&self) -> Option<&DFlash2Info> {
        self.dflash2_info.as_ref()
    }

    pub fn mtp_info(&self) -> Option<&MtpInfo> {
        self.mtp_info.as_ref()
    }

    pub fn mmproj_info(&self) -> Option<&MmProjInfo> {
        self.mmproj_info.as_ref()
    }

    pub fn mmproj_is_pixtral(&self) -> bool {
        self.mmproj_info.as_ref().is_some_and(|m| m.mmproj_is_pixtral)
    }

    pub fn audio_proj_info(&self) -> Option<&AudioProjInfo> {
        self.audio_proj_info.as_ref()
    }

    pub fn features(&self) -> EngineFeatures {
        if self.superintelligence.is_some() {
            return EngineFeatures::default();
        }
        if self.is_bonsai {
            let mut bits = 0i32;
            if self.mmproj_ready() {
                bits |= 4096 | 8192;
            }
            return EngineFeatures::from_bits(bits, 0);
        }
        let Some(lib) = self.lib.as_ref() else {
            return EngineFeatures::default();
        };
        unsafe { lib.features_for_handle(self.handle, self.n_experts) }
    }

    pub fn vram_info(&self) -> (usize, usize) {
        self.lib.as_ref().map(|l| l.vram_info()).unwrap_or((0, 0))
    }

    pub fn kv_stats(&self) -> (i32, i32) {
        if let Some(rt) = &self.superintelligence {
            let mut used: c_int = 0;
            let mut total: c_int = 0;
            unsafe {
                (rt.lib.si_kv_stats)(rt.handle, &mut used, &mut total);
            }
            return (used, total);
        }
        if let Some(rt) = &self.bonsai {
            let pos = unsafe { (rt.bonsai.bz_stat)(0) } as i32;
            return ((pos.max(0) + 63) / 64, self.max_pages as i32);
        }
        let Some(lib) = self.lib.as_ref() else {
            return (0, self.max_pages as i32);
        };
        let mut used: c_int = 0;
        let mut total: c_int = 0;
        unsafe {
            (lib.q4_get_kv_stats)(self.handle, &mut used, &mut total);
        }
        (used, total)
    }

    // ------------------------------------------------------------------ PLE helpers (with SSD-LRU remap)

    pub fn ple_rows_for_step(&self, hist: &[i32]) -> Result<Vec<i32>> {
        let mut rows = self.ple_hasher.ple_rows_for_step(hist);
        self.ple_table.remap_in_place(&mut rows)?;
        Ok(rows)
    }

    pub fn ple_rows_for_step_into(&self, hist: &[i32], out: &mut [i32]) -> Result<()> {
        let n = self.ple_hasher.n_heads();
        if out.len() < n {
            return Err(ZealError::InvalidArgument(format!(
                "ple output buffer len {} < {n}",
                out.len()
            )));
        }
        self.ple_hasher.ple_rows_for_step_into(hist, &mut out[..n]);
        self.ple_table.remap_in_place(&mut out[..n])?;
        Ok(())
    }

    pub fn ple_rows_for_slice(&self, hist_prefix: &[i32], new_ids: &[i32]) -> Result<Vec<i32>> {
        let mut rows = self.ple_hasher.ple_rows_for_slice(hist_prefix, new_ids);
        self.ple_table.remap_in_place(&mut rows)?;
        Ok(rows)
    }

    pub fn ple_rows_for_slice_into(
        &self,
        hist_prefix: &[i32],
        new_ids: &[i32],
        out: &mut Vec<i32>,
    ) -> Result<()> {
        self.ple_hasher.ple_rows_for_slice_into(hist_prefix, new_ids, out);
        self.ple_table.remap_in_place(out)?;
        Ok(())
    }

    // ------------------------------------------------------------------ Core slot / prefill / decode

    pub fn slot_reset(&self, slot: i32) {
        if let Some(rt) = &self.superintelligence {
            unsafe { (rt.lib.si_slot_reset)(rt.handle, slot as c_int) };
            return;
        }
        if let Some(rt) = &self.bonsai {
            if let Some(c) = rt.slot_rope_delta.get(slot as usize) {
                c.set(0);
            }
            if rt.has_cuda_resident {
                if let Some(f) = rt.gpu_lib.as_ref().and_then(|g| g.awzeal_cuda_slot_reset) {
                    unsafe { f(slot as u32) };
                }
            } else {
                if let Some(f) = rt.bonsai.bz_set_rope_delta {
                    unsafe { f(0) };
                }
                unsafe { (rt.bonsai.bz_reset)() };
            }
            return;
        }
        if let Some(lib) = self.lib.as_ref() {
            unsafe {
                (lib.q4_slot_reset)(self.handle, slot as c_int);
            }
        }
    }

    pub fn set_slot_rope_delta(&self, slot: i32, rope_delta: i32) {
        if self.superintelligence.is_some() {
            return;
        }
        if let Some(rt) = &self.bonsai {
            if let Some(c) = rt.slot_rope_delta.get(slot as usize) {
                c.set(rope_delta);
            }
            if rt.has_cuda_resident {
                if let Some(f) = rt
                    .gpu_lib
                    .as_ref()
                    .and_then(|g| g.awzeal_cuda_slot_set_rope_delta)
                {
                    unsafe { f(slot as u32, rope_delta) };
                }
            } else if let Some(f) = rt.bonsai.bz_set_rope_delta {
                unsafe { f(rope_delta as i64) };
            }
            return;
        }
        if let Some(f) = self.lib.as_ref().and_then(|l| l.q4_set_slot_rope_delta) {
            unsafe { f(self.handle, slot as c_int, rope_delta) };
        }
    }

    /// Run one bounded prefill chunk (`tok_ids` at `start_pos`) for `slot`.
    /// Returns greedy next token ID if `compute_last_logits == true`, else `-1`.
    pub fn prefill_chunk(
        &self,
        slot: i32,
        tok_ids: &[i32],
        start_pos: i32,
        ple_rows_flat: &[i32],
        compute_last_logits: bool,
    ) -> Result<i32> {
        let n_toks = tok_ids.len();
        if n_toks == 0 {
            return Err(ZealError::InvalidArgument("empty prefill_chunk".into()));
        }
        if let Some(rt) = &self.superintelligence {
            let want = if compute_last_logits { 1 } else { 0 };
            let rc = unsafe {
                (rt.lib.si_prefill_chunk)(
                    rt.handle,
                    slot as c_int,
                    tok_ids.as_ptr(),
                    start_pos as c_int,
                    n_toks as c_int,
                    want,
                    std::ptr::null_mut(),
                )
            };
            if rc <= -200 {
                return Err(ZealError::FfiCallFailed {
                    func: "si_prefill_chunk",
                    rc: rc as i64,
                });
            }
            if rc < -50 {
                return Err(ZealError::KvPoolExhausted(rc));
            }
            if compute_last_logits && rc >= 0 {
                rt.last_argmax.set(rc);
                rt.last_slot.set(slot);
            }
            return Ok(rc);
        }
        if let Some(rt) = &self.bonsai {
            return self.bonsai_prefill_internal(
                rt,
                slot,
                tok_ids,
                None,
                None,
                None,
                start_pos,
                compute_last_logits,
            );
        }
        let lib = self.awz_lib()?;
        let expected_ple = n_toks * self.ple_hasher.n_heads();
        if ple_rows_flat.len() < expected_ple {
            return Err(ZealError::InvalidArgument(format!(
                "ple_rows_flat len {} < expected {expected_ple}",
                ple_rows_flat.len()
            )));
        }
        let rc = unsafe {
            (lib.q4_prefill_chunk)(
                self.handle,
                slot as c_int,
                tok_ids.as_ptr(),
                start_pos as c_int,
                n_toks as c_int,
                self.ple_ptr(),
                ple_rows_flat.as_ptr(),
                if compute_last_logits { 1 } else { 0 },
            )
        };
        if rc <= -200 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_prefill_chunk",
                rc: rc as i64,
            });
        }
        if rc < -50 {
            return Err(ZealError::KvPoolExhausted(rc));
        }
        Ok(rc)
    }

    #[allow(clippy::too_many_arguments)]
    fn bonsai_prefill_internal(
        &self,
        rt: &BonsaiRuntime,
        slot: i32,
        tok_ids: &[i32],
        ext_emb_base: Option<&[f32]>,
        ext_row_ids: Option<&[i32]>,
        pos_thw_flat: Option<&[i32]>,
        start_pos: i32,
        compute_last_logits: bool,
    ) -> Result<i32> {
        let n_toks = tok_ids.len();
        if rt.has_cuda_resident {
            let f_pref = rt
                .gpu_lib
                .as_ref()
                .and_then(|g| g.awzeal_cuda_slot_prefill_ex)
                .ok_or(ZealError::MissingSymbol("awzeal_cuda_slot_prefill_ex"))?;
            let max_chunk = 128usize;
            let mut x_buf = vec![0.0f32; max_chunk.min(n_toks) * rt.n_embd];
            let mut done = 0usize;
            let mut last_argmax = -1i32;
            while done < n_toks {
                let take = (n_toks - done).min(max_chunk);
                let sub_ids = &tok_ids[done..done + take];
                let is_tail = done + take == n_toks;
                let want = if is_tail && compute_last_logits { 1 } else { 0 };
                let emb_rc = match (ext_emb_base, ext_row_ids, rt.bonsai.bz_embed_mm_step) {
                    (Some(emb), Some(rows), Some(f_mm)) => unsafe {
                        f_mm(
                            sub_ids.as_ptr(),
                            emb.as_ptr(),
                            rows[done..done + take].as_ptr(),
                            take as i64,
                            x_buf.as_mut_ptr(),
                        )
                    },
                    _ => unsafe {
                        (rt.bonsai.bz_embed_ids)(sub_ids.as_ptr(), take as i64, x_buf.as_mut_ptr())
                    },
                };
                if emb_rc <= 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "bz_embed_ids",
                        rc: emb_rc as i64,
                    });
                }
                let thw_ptr = pos_thw_flat
                    .map(|p| unsafe { p.as_ptr().add(3 * done) })
                    .unwrap_or(std::ptr::null());
                let rope_delta = rt
                    .slot_rope_delta
                    .get(slot as usize)
                    .map(|c| c.get())
                    .unwrap_or(0);
                let mut argmax: i32 = -1;
                let rc = unsafe {
                    f_pref(
                        slot as u32,
                        x_buf.as_ptr(),
                        thw_ptr,
                        take as u32,
                        (start_pos + done as i32) as u32,
                        rope_delta,
                        want,
                        &mut argmax,
                    )
                };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "awzeal_cuda_slot_prefill_ex",
                        rc: rc as i64,
                    });
                }
                if want != 0 {
                    last_argmax = argmax;
                    rt.last_argmax.set(argmax);
                }
                done += take;
            }
            return Ok(last_argmax);
        }

        // CPU or Vulkan hooks path via bonsai.c (BZ_TMAX = 32)
        let cpu_rope_delta = rt
            .slot_rope_delta
            .get(slot as usize)
            .map(|c| c.get() as i64)
            .unwrap_or(0);
        let mut done = 0usize;
        let mut last_argmax = -1i32;
        while done < n_toks {
            let take = (n_toks - done).min(32);
            let sub_ids = &tok_ids[done..done + take];
            let is_tail = done + take == n_toks;
            let want = if is_tail && compute_last_logits { 1 } else { 0 };
            let logits = match (
                ext_emb_base,
                ext_row_ids,
                rt.bonsai.bz_eval_mm_ex,
                rt.bonsai.bz_eval_mm,
            ) {
                (Some(emb), Some(rows), Some(f_mm_ex), _) => {
                    let thw_ptr = pos_thw_flat
                        .map(|p| unsafe { p.as_ptr().add(3 * done) })
                        .unwrap_or(std::ptr::null());
                    unsafe {
                        f_mm_ex(
                            sub_ids.as_ptr(),
                            emb.as_ptr(),
                            rows[done..done + take].as_ptr(),
                            thw_ptr,
                            cpu_rope_delta,
                            take as i64,
                            (start_pos + done as i32) as i64,
                            want,
                        )
                    }
                }
                (Some(emb), Some(rows), None, Some(f_mm)) => unsafe {
                    f_mm(
                        sub_ids.as_ptr(),
                        emb.as_ptr(),
                        rows[done..done + take].as_ptr(),
                        take as i64,
                        (start_pos + done as i32) as i64,
                        want,
                    )
                },
                _ => unsafe {
                    (rt.bonsai.bz_eval)(
                        sub_ids.as_ptr(),
                        take as i64,
                        (start_pos + done as i32) as i64,
                        want,
                    )
                },
            };
            if want != 0 {
                if logits.is_null() {
                    return Err(ZealError::NullHandle { func: "bz_eval" });
                }
                rt.last_logits_ptr.set(logits as *const c_float);
                last_argmax = unsafe { (rt.bonsai.bz_argmax)(logits) } as i32;
                rt.last_argmax.set(last_argmax);
            }
            done += take;
        }
        Ok(last_argmax)
    }

    /// Run one multimodal prefill chunk with optional external ViT+merger/audio embeddings and 3D M-RoPE positions.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_mm_chunk(
        &self,
        slot: i32,
        tok_ids: &[i32],
        vis_embd_base: Option<&[f32]>,
        ext_row_ids: &[i32],
        pos_thw_flat: &[i32],
        start_pos: i32,
        ple_rows_flat: &[i32],
        compute_last_logits: bool,
    ) -> Result<i32> {
        let n_toks = tok_ids.len();
        if n_toks == 0
            || ext_row_ids.len() < n_toks
            || pos_thw_flat.len() < 3 * n_toks
            || ple_rows_flat.len() < n_toks * self.ple_hasher.n_heads()
        {
            return Err(ZealError::InvalidArgument(
                "invalid buffer sizes for prefill_mm_chunk".into(),
            ));
        }
        if let Some(rt) = &self.bonsai {
            return self.bonsai_prefill_internal(
                rt,
                slot,
                tok_ids,
                vis_embd_base,
                Some(ext_row_ids),
                Some(pos_thw_flat),
                start_pos,
                compute_last_logits,
            );
        }
        let lib = self.awz_lib()?;
        let f = lib
            .q4_prefill_mm_chunk
            .ok_or(ZealError::MissingSymbol("q4_prefill_mm_chunk"))?;
        let vis_ptr = vis_embd_base
            .map(|s| s.as_ptr())
            .unwrap_or(std::ptr::null());
        let rc = unsafe {
            f(
                self.handle,
                slot as c_int,
                tok_ids.as_ptr(),
                vis_ptr,
                ext_row_ids.as_ptr(),
                pos_thw_flat.as_ptr(),
                start_pos as c_int,
                n_toks as c_int,
                self.ple_ptr(),
                ple_rows_flat.as_ptr(),
                if compute_last_logits { 1 } else { 0 },
            )
        };
        if rc <= -200 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_prefill_mm_chunk",
                rc: rc as i64,
            });
        }
        if rc < -50 {
            return Err(ZealError::KvPoolExhausted(rc));
        }
        Ok(rc)
    }

    /// Multi-slot continuous-batch decode returning greedy IDs and optional host logits `[B * vocab_size]`.
    pub fn batch_decode(
        &self,
        slots: &[i32],
        tok_ids: &[i32],
        positions: &[i32],
        ple_rows_flat: &[i32],
        out_greedy: &mut [i32],
        mut out_logits_opt: Option<&mut [f32]>,
    ) -> Result<()> {
        let b = slots.len();
        if b == 0 || b > Q4_MAX_BATCH {
            return Err(ZealError::InvalidArgument(format!("invalid batch size B={b}")));
        }
        if tok_ids.len() < b
            || positions.len() < b
            || out_greedy.len() < b
            || ple_rows_flat.len() < b * self.ple_hasher.n_heads()
        {
            return Err(ZealError::InvalidArgument(
                "buffer too small for batch_decode".into(),
            ));
        }
        if let Some(rt) = &self.superintelligence {
            let logits_ptr = match out_logits_opt {
                Some(buf) => {
                    if buf.len() < b * rt.vocab_size {
                        return Err(ZealError::InvalidArgument(format!(
                            "out_logits_opt len {} < {}",
                            buf.len(),
                            b * rt.vocab_size
                        )));
                    }
                    buf.as_mut_ptr()
                }
                None => std::ptr::null_mut(),
            };
            let rc = unsafe {
                (rt.lib.si_batch_decode)(
                    rt.handle,
                    b as c_int,
                    slots.as_ptr(),
                    tok_ids.as_ptr(),
                    positions.as_ptr(),
                    out_greedy.as_mut_ptr(),
                    logits_ptr,
                )
            };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "si_batch_decode",
                    rc: rc as i64,
                });
            }
            rt.last_argmax.set(out_greedy[0]);
            rt.last_slot.set(slots[0]);
            return Ok(());
        }
        if let Some(rt) = &self.bonsai {
            if rt.has_cuda_resident {
                let f_step = rt
                    .gpu_lib
                    .as_ref()
                    .and_then(|g| g.awzeal_cuda_batch_step)
                    .ok_or(ZealError::MissingSymbol("awzeal_cuda_batch_step"))?;
                if b > 8 {
                    return Err(ZealError::InvalidArgument(format!(
                        "Bonsai CUDA batch_step max B=8, got B={b}"
                    )));
                }
                let mut x_buf = vec![0.0f32; b * rt.n_embd];
                let mut slots_u32 = [0u32; 8];
                let mut pos_u32 = [0u32; 8];
                for bi in 0..b {
                    let emb_rc = unsafe {
                        (rt.bonsai.bz_embed_ids)(
                            &tok_ids[bi],
                            1,
                            x_buf[bi * rt.n_embd..].as_mut_ptr(),
                        )
                    };
                    if emb_rc <= 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "bz_embed_ids",
                            rc: emb_rc as i64,
                        });
                    }
                    slots_u32[bi] = slots[bi] as u32;
                    pos_u32[bi] = positions[bi] as u32;
                }
                let rc = unsafe {
                    f_step(
                        x_buf.as_ptr(),
                        slots_u32.as_ptr(),
                        pos_u32.as_ptr(),
                        b as u32,
                        out_greedy.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "awzeal_cuda_batch_step",
                        rc: rc as i64,
                    });
                }
                rt.last_argmax.set(out_greedy[0]);
                if let Some(buf) = out_logits_opt.as_deref_mut() {
                    let f_read = rt
                        .gpu_lib
                        .as_ref()
                        .and_then(|g| g.awzeal_cuda_read_logits)
                        .ok_or(ZealError::MissingSymbol("awzeal_cuda_read_logits"))?;
                    let rc_r = unsafe { f_read(b as u32, buf.as_mut_ptr()) };
                    if rc_r != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "awzeal_cuda_read_logits",
                            rc: rc_r as i64,
                        });
                    }
                }
                return Ok(());
            }
            for bi in 0..b {
                let logits =
                    unsafe { (rt.bonsai.bz_eval)(&tok_ids[bi], 1, positions[bi] as i64, 1) };
                if logits.is_null() {
                    return Err(ZealError::NullHandle { func: "bz_eval" });
                }
                rt.last_logits_ptr.set(logits as *const c_float);
                let g = unsafe { (rt.bonsai.bz_argmax)(logits) } as i32;
                out_greedy[bi] = g;
                rt.last_argmax.set(g);
                if let Some(buf) = out_logits_opt.as_deref_mut() {
                    let row = unsafe { std::slice::from_raw_parts(logits, rt.vocab_size) };
                    buf[bi * rt.vocab_size..(bi + 1) * rt.vocab_size].copy_from_slice(row);
                }
            }
            return Ok(());
        }
        let lib = self.awz_lib()?;
        let vsz = self.vocab_size();
        let logits_ptr = match out_logits_opt {
            Some(buf) => {
                if buf.len() < b * vsz {
                    return Err(ZealError::InvalidArgument(format!(
                        "out_logits_opt len {} < {}",
                        buf.len(),
                        b * vsz
                    )));
                }
                buf.as_mut_ptr()
            }
            None => std::ptr::null_mut(),
        };
        let rc = unsafe {
            (lib.q4_batch_decode)(
                self.handle,
                b as c_int,
                slots.as_ptr(),
                tok_ids.as_ptr(),
                positions.as_ptr(),
                self.ple_ptr(),
                ple_rows_flat.as_ptr(),
                out_greedy.as_mut_ptr(),
                logits_ptr,
            )
        };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_batch_decode",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    /// Multi-slot continuous-batch decode with on-GPU temperature + top-p sampling (zero logits D2H).
    #[allow(clippy::too_many_arguments)]
    pub fn batch_decode_sampled(
        &self,
        slots: &[i32],
        tok_ids: &[i32],
        positions: &[i32],
        ple_rows_flat: &[i32],
        temps: &[f32],
        top_ps: &[f32],
        seeds: &[u64],
        out_toks: &mut [i32],
    ) -> Result<()> {
        let b = slots.len();
        if b == 0 || b > Q4_MAX_BATCH {
            return Err(ZealError::InvalidArgument(format!("invalid batch size B={b}")));
        }
        if tok_ids.len() < b
            || positions.len() < b
            || temps.len() < b
            || top_ps.len() < b
            || seeds.len() < b
            || out_toks.len() < b
            || ple_rows_flat.len() < b * self.ple_hasher.n_heads()
        {
            return Err(ZealError::InvalidArgument(
                "buffer too small for batch_decode_sampled".into(),
            ));
        }
        if self.superintelligence.is_some() {
            let vsz = self.vocab_size();
            let mut logits_buf = vec![0.0f32; b * vsz];
            self.batch_decode(
                slots,
                tok_ids,
                positions,
                ple_rows_flat,
                out_toks,
                Some(&mut logits_buf),
            )?;
            for bi in 0..b {
                if temps[bi] > 1e-5 {
                    let sp = crate::sampling::SamplingParams {
                        temperature: temps[bi],
                        top_p: top_ps[bi],
                        ..Default::default()
                    };
                    out_toks[bi] = crate::sampling::sample_logits_f32(
                        &logits_buf[bi * vsz..(bi + 1) * vsz],
                        out_toks[bi],
                        &sp,
                        &[],
                        &[],
                        seeds[bi],
                    );
                }
            }
            return Ok(());
        }
        if let Some(rt) = &self.bonsai {
            if rt.has_cuda_resident {
                self.batch_decode(slots, tok_ids, positions, ple_rows_flat, out_toks, None)?;
                if let Some(f_samp) = rt.gpu_lib.as_ref().and_then(|g| g.awzeal_cuda_sample_logits)
                {
                    for bi in 0..b {
                        if temps[bi] > 1e-5 {
                            let mut sampled = out_toks[bi];
                            let rc = unsafe {
                                f_samp(
                                    bi as u32,
                                    temps[bi],
                                    0,
                                    top_ps[bi],
                                    0.0,
                                    1.0,
                                    0.0,
                                    std::ptr::null(),
                                    0,
                                    seeds[bi],
                                    &mut sampled,
                                )
                            };
                            if rc == 0 {
                                out_toks[bi] = sampled;
                            }
                        }
                    }
                }
                return Ok(());
            }
            let vsz = self.vocab_size();
            let mut logits_buf = vec![0.0f32; b * vsz];
            self.batch_decode(
                slots,
                tok_ids,
                positions,
                ple_rows_flat,
                out_toks,
                Some(&mut logits_buf),
            )?;
            for bi in 0..b {
                if temps[bi] > 1e-5 {
                    let sp = crate::sampling::SamplingParams {
                        temperature: temps[bi],
                        top_p: top_ps[bi],
                        ..Default::default()
                    };
                    out_toks[bi] = crate::sampling::sample_logits_f32(
                        &logits_buf[bi * vsz..(bi + 1) * vsz],
                        out_toks[bi],
                        &sp,
                        &[],
                        &[],
                        seeds[bi],
                    );
                }
            }
            return Ok(());
        }
        let lib = self.awz_lib()?;
        let rc = unsafe {
            (lib.q4_batch_decode_sampled)(
                self.handle,
                b as c_int,
                slots.as_ptr(),
                tok_ids.as_ptr(),
                positions.as_ptr(),
                self.ple_ptr(),
                ple_rows_flat.as_ptr(),
                temps.as_ptr(),
                top_ps.as_ptr(),
                seeds.as_ptr(),
                out_toks.as_mut_ptr(),
            )
        };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_batch_decode_sampled",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    /// True when GPU sampling natively supports repetition/presence penalties + top_k/min_p/top_p.
    pub fn gpu_penalties_supported(&self) -> bool {
        self.bonsai.as_ref().is_some_and(|rt| {
            rt.has_cuda_resident
                && rt.gpu_lib.as_ref().is_some_and(|g| {
                    g.awzeal_cuda_sample_logits.is_some() && g.awzeal_cuda_batch_sample.is_some()
                })
        })
    }

    /// On-GPU sampling with full `SamplingParams` (including repeat/presence penalties + recent_ids).
    pub fn sample_last_gpu_ex(
        &self,
        params: &crate::sampling::SamplingParams,
        recent_ids: &[i32],
        seed: u64,
    ) -> i32 {
        if let Some(rt) = &self.bonsai {
            if rt.has_cuda_resident {
                if let Some(f_samp) = rt.gpu_lib.as_ref().and_then(|g| g.awzeal_cuda_sample_logits)
                {
                    let mut tok = rt.last_argmax.get();
                    let n_rec = recent_ids.len().min(256) as u32;
                    let rec_ptr = if n_rec > 0 {
                        recent_ids[recent_ids.len() - n_rec as usize..].as_ptr()
                    } else {
                        std::ptr::null()
                    };
                    let rc = unsafe {
                        f_samp(
                            0,
                            params.temperature,
                            params.top_k,
                            params.top_p,
                            params.min_p,
                            params.repetition_penalty,
                            params.presence_penalty,
                            rec_ptr,
                            n_rec,
                            seed,
                            &mut tok,
                        )
                    };
                    if rc == 0 {
                        return tok;
                    }
                }
                return rt.last_argmax.get();
            }
        }
        self.sample_last_gpu(params.effective_gpu_temperature(), params.top_p, seed)
    }

    /// Multi-slot continuous-batch decode with full GPU penalty/top_k/min_p/top_p sampling on Bonsai CUDA.
    #[allow(clippy::too_many_arguments)]
    pub fn batch_decode_sampled_ex(
        &self,
        slots: &[i32],
        tok_ids: &[i32],
        positions: &[i32],
        ple_rows_flat: &[i32],
        params: &[&crate::sampling::SamplingParams],
        recent_hists: &[&[i32]],
        seeds: &[u64],
        out_toks: &mut [i32],
    ) -> Result<()> {
        let b = slots.len();
        if let Some(rt) = &self.bonsai {
            if rt.has_cuda_resident && b > 0 && b <= 8 {
                if let Some(f_bsamp) = rt.gpu_lib.as_ref().and_then(|g| g.awzeal_cuda_batch_sample)
                {
                    self.batch_decode(slots, tok_ids, positions, ple_rows_flat, out_toks, None)?;
                    let mut ctrl = crate::ffi::BatchSampleCtrl::default();
                    for bi in 0..b {
                        let p = params[bi];
                        ctrl.seed[bi] = seeds[bi];
                        ctrl.temperature[bi] = p.temperature;
                        ctrl.top_k[bi] = p.top_k;
                        ctrl.top_p[bi] = p.top_p;
                        ctrl.min_p[bi] = p.min_p;
                        ctrl.repeat_penalty[bi] = p.repetition_penalty;
                        ctrl.presence_penalty[bi] = p.presence_penalty;
                        let needs_gpu_samp = p.has_penalties()
                            || p.temperature > 1e-5
                            || p.top_k > 1
                            || p.min_p > 0.0;
                        ctrl.do_sample[bi] = if needs_gpu_samp { 1 } else { 0 };
                        let hist = recent_hists.get(bi).copied().unwrap_or(&[]);
                        let take = hist.len().min(256);
                        if take > 0 {
                            ctrl.n_recent[bi] = take as u32;
                            ctrl.recent_ids[bi][..take]
                                .copy_from_slice(&hist[hist.len() - take..]);
                        }
                    }
                    let rc = unsafe { f_bsamp(b as u32, &ctrl, out_toks.as_mut_ptr()) };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "awzeal_cuda_batch_sample",
                            rc: rc as i64,
                        });
                    }
                    return Ok(());
                }
            }
        }
        let temps: Vec<f32> = params.iter().map(|p| p.effective_gpu_temperature()).collect();
        let top_ps: Vec<f32> = params.iter().map(|p| p.top_p).collect();
        self.batch_decode_sampled(
            slots,
            tok_ids,
            positions,
            ple_rows_flat,
            &temps,
            &top_ps,
            seeds,
            out_toks,
        )
    }

    /// On-GPU temperature + top-p sampling of the last prefill token's logits.
    pub fn sample_last_gpu(&self, temp: f32, top_p: f32, seed: u64) -> i32 {
        if let Some(rt) = &self.superintelligence {
            if temp > 1e-5 {
                let mut buf = vec![0.0f32; rt.vocab_size];
                if self.get_logits(&mut buf).is_ok() {
                    let sp = crate::sampling::SamplingParams {
                        temperature: temp,
                        top_p,
                        ..Default::default()
                    };
                    return crate::sampling::sample_logits_f32(
                        &buf,
                        rt.last_argmax.get(),
                        &sp,
                        &[],
                        &[],
                        seed,
                    );
                }
            }
            return rt.last_argmax.get();
        }
        if let Some(rt) = &self.bonsai {
            if rt.has_cuda_resident {
                if temp > 1e-5 {
                    if let Some(f_samp) =
                        rt.gpu_lib.as_ref().and_then(|g| g.awzeal_cuda_sample_logits)
                    {
                        let mut tok = rt.last_argmax.get();
                        let rc = unsafe {
                            f_samp(
                                0,
                                temp,
                                0,
                                top_p,
                                0.0,
                                1.0,
                                0.0,
                                std::ptr::null(),
                                0,
                                seed,
                                &mut tok,
                            )
                        };
                        if rc == 0 {
                            return tok;
                        }
                    }
                }
                return rt.last_argmax.get();
            }
            if temp > 1e-5 {
                let ptr = rt.last_logits_ptr.get();
                if !ptr.is_null() {
                    let row = unsafe { std::slice::from_raw_parts(ptr, rt.vocab_size) };
                    let sp = crate::sampling::SamplingParams {
                        temperature: temp,
                        top_p,
                        ..Default::default()
                    };
                    return crate::sampling::sample_logits_f32(
                        row,
                        rt.last_argmax.get(),
                        &sp,
                        &[],
                        &[],
                        seed,
                    );
                }
            }
            return rt.last_argmax.get();
        }
        let Some(lib) = self.lib.as_ref() else {
            return self.tokenizer.eos_id();
        };
        unsafe { (lib.q4_sample_last_gpu)(self.handle, temp, top_p, seed) }
    }

    /// Copy `[vocab_size]` float32 logits of the last prefill/step row from GPU to host.
    pub fn get_logits(&self, out_logits: &mut [f32]) -> Result<()> {
        let vsz = self.vocab_size();
        if out_logits.len() < vsz {
            return Err(ZealError::InvalidArgument(format!(
                "out_logits len {} < {vsz}",
                out_logits.len()
            )));
        }
        if let Some(rt) = &self.superintelligence {
            let rc = unsafe {
                (rt.lib.si_get_logits)(
                    rt.handle,
                    rt.last_slot.get(),
                    out_logits[..vsz].as_mut_ptr(),
                    vsz as c_int,
                )
            };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "si_get_logits",
                    rc: rc as i64,
                });
            }
            return Ok(());
        }
        if let Some(rt) = &self.bonsai {
            if rt.has_cuda_resident {
                let f_read = rt
                    .gpu_lib
                    .as_ref()
                    .and_then(|g| g.awzeal_cuda_read_logits)
                    .ok_or(ZealError::MissingSymbol("awzeal_cuda_read_logits"))?;
                let rc = unsafe { f_read(1, out_logits[..vsz].as_mut_ptr()) };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "awzeal_cuda_read_logits",
                        rc: rc as i64,
                    });
                }
                return Ok(());
            }
            let ptr = rt.last_logits_ptr.get();
            if ptr.is_null() {
                return Err(ZealError::Library(
                    "host logits unavailable before Bonsai eval".into(),
                ));
            }
            let row = unsafe { std::slice::from_raw_parts(ptr, vsz) };
            out_logits[..vsz].copy_from_slice(row);
            return Ok(());
        }
        let lib = self.awz_lib()?;
        unsafe {
            (lib.q4_get_logits)(self.handle, out_logits.as_mut_ptr());
        }
        Ok(())
    }

    // ------------------------------------------------------------------ Prefix KV (`q4_pkv_*`)

    pub fn pkv_enabled(&self) -> bool {
        if self.is_bonsai {
            return false;
        }
        self.lib
            .as_ref()
            .and_then(|l| l.q4_pkv_enabled)
            .map(|f| unsafe { f(self.handle) != 0 })
            .unwrap_or(false)
    }

    /// True if the loaded `.so` supports LoRA-keyed Prefix-KV entries (`q4_pkv_{lookup,insert}_keyed`).
    pub fn pkv_lora_keyed_supported(&self) -> bool {
        self.pkv_enabled()
            && self
                .lib
                .as_ref()
                .is_some_and(|l| l.q4_pkv_lookup_keyed.is_some() && l.q4_pkv_insert_keyed.is_some())
    }

    /// Bitmask of lazily captured LoRA CUDA Graph buckets (`1 << bi` for B in `{1,2,4,8,16}`).
    pub fn lora_graph_ready_mask(&self) -> i32 {
        if self.is_bonsai {
            return 0;
        }
        self.lib
            .as_ref()
            .and_then(|l| l.q4_lora_graph_ready)
            .map(|f| unsafe { f(self.handle) })
            .unwrap_or(0)
    }

    /// Lookup longest cached page-aligned prefix `<= max_p` (base model, `lora_key == 0`).
    pub fn pkv_lookup(&self, toks: &[i32], max_p: i32) -> Option<(i32, i32)> {
        self.pkv_lookup_keyed(toks, max_p, 0)
    }

    /// Lookup longest cached page-aligned prefix `<= max_p` matching `lora_key` (`0` = base).
    pub fn pkv_lookup_keyed(&self, toks: &[i32], max_p: i32, lora_key: u64) -> Option<(i32, i32)> {
        let lib = self.lib.as_ref()?;
        let n = (toks.len() as i32).min(max_p);
        if n <= 0 {
            return None;
        }
        let mut entry: c_int = -1;
        let p = if let Some(f_keyed) = lib.q4_pkv_lookup_keyed {
            unsafe {
                f_keyed(
                    self.handle,
                    toks.as_ptr(),
                    n as c_int,
                    max_p as c_int,
                    lora_key,
                    &mut entry,
                )
            }
        } else if lora_key == 0 {
            let f = lib.q4_pkv_lookup?;
            unsafe { f(self.handle, toks.as_ptr(), n as c_int, max_p as c_int, &mut entry) }
        } else {
            return None;
        };
        if p > 0 && entry >= 0 {
            Some((p, entry))
        } else {
            None
        }
    }

    pub fn pkv_restore(&self, entry: i32, dst_slot: i32) -> Result<i32> {
        let f = self
            .awz_lib()?
            .q4_pkv_restore
            .ok_or(ZealError::MissingSymbol("q4_pkv_restore"))?;
        let rc = unsafe { f(self.handle, entry as c_int, dst_slot as c_int) };
        if rc < 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_pkv_restore",
                rc: rc as i64,
            });
        }
        Ok(rc)
    }

    pub fn pkv_insert(&self, slot: i32, toks: &[i32], p: i32) -> Result<i32> {
        self.pkv_insert_keyed(slot, toks, p, 0)
    }

    pub fn pkv_insert_keyed(&self, slot: i32, toks: &[i32], p: i32, lora_key: u64) -> Result<i32> {
        let lib = self.awz_lib()?;
        if p <= 0 || (p as usize) > toks.len() {
            return Err(ZealError::InvalidArgument(format!(
                "invalid pkv_insert p={p} for toks.len()={}",
                toks.len()
            )));
        }
        let rc = if let Some(f_keyed) = lib.q4_pkv_insert_keyed {
            unsafe { f_keyed(self.handle, slot as c_int, toks.as_ptr(), p as c_int, lora_key) }
        } else if lora_key == 0 {
            let f = lib
                .q4_pkv_insert
                .ok_or(ZealError::MissingSymbol("q4_pkv_insert"))?;
            unsafe { f(self.handle, slot as c_int, toks.as_ptr(), p as c_int) }
        } else {
            return Err(ZealError::MissingSymbol("q4_pkv_insert_keyed"));
        };
        if rc < 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_pkv_insert_keyed",
                rc: rc as i64,
            });
        }
        Ok(rc)
    }

    pub fn pkv_fork(&self, src_slot: i32, dst_slot: i32, p: i32) -> Result<i32> {
        let f = self
            .awz_lib()?
            .q4_pkv_fork
            .ok_or(ZealError::MissingSymbol("q4_pkv_fork"))?;
        let rc = unsafe { f(self.handle, src_slot as c_int, dst_slot as c_int, p as c_int) };
        if rc < 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_pkv_fork",
                rc: rc as i64,
            });
        }
        Ok(rc)
    }

    pub fn pkv_evict(&self, entry: i32) -> Result<()> {
        let f = self
            .awz_lib()?
            .q4_pkv_evict
            .ok_or(ZealError::MissingSymbol("q4_pkv_evict"))?;
        let rc = unsafe { f(self.handle, entry as c_int) };
        if rc < 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_pkv_evict",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    pub fn pkv_l2_export_supported(&self) -> bool {
        self.lib.as_ref().is_some_and(|l| {
            l.q4_pkv_export_entry_size.is_some()
                && l.q4_pkv_export_entry.is_some()
                && l.q4_pkv_import_entry.is_some()
        })
    }

    pub fn pkv_export_entry(&self, entry: i32) -> Result<Vec<u8>> {
        let lib = self.awz_lib()?;
        let f_sz = lib
            .q4_pkv_export_entry_size
            .ok_or(ZealError::MissingSymbol("q4_pkv_export_entry_size"))?;
        let f_exp = lib
            .q4_pkv_export_entry
            .ok_or(ZealError::MissingSymbol("q4_pkv_export_entry"))?;
        let sz = unsafe { f_sz(self.handle, entry as c_int) };
        if sz == 0 {
            return Err(ZealError::InvalidArgument(format!(
                "pkv entry {entry} is empty or out of range"
            )));
        }
        let mut buf = vec![0u8; sz];
        let written = unsafe {
            f_exp(
                self.handle,
                entry as c_int,
                buf.as_mut_ptr() as *mut c_void,
                buf.len(),
            )
        };
        if written < 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_pkv_export_entry",
                rc: written as i64,
            });
        }
        buf.truncate(written as usize);
        Ok(buf)
    }

    pub fn pkv_import_entry(&self, blob: &[u8]) -> Result<i32> {
        let f_imp = self
            .awz_lib()?
            .q4_pkv_import_entry
            .ok_or(ZealError::MissingSymbol("q4_pkv_import_entry"))?;
        let rc = unsafe { f_imp(self.handle, blob.as_ptr() as *const c_void, blob.len()) };
        if rc < 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_pkv_import_entry",
                rc: rc as i64,
            });
        }
        Ok(rc)
    }

    pub fn pkv_stats(&self) -> PkvEngineStats {
        if self.is_bonsai {
            return PkvEngineStats::default();
        }
        if let Some(f) = self.lib.as_ref().and_then(|l| l.q4_pkv_stats) {
            let mut buf = [0 as c_longlong; 16];
            unsafe { f(self.handle, buf.as_mut_ptr()) };
            PkvEngineStats::from_raw(&buf)
        } else {
            PkvEngineStats::default()
        }
    }

    // ------------------------------------------------------------------ Speculative decoding (`q4_spec_*`)

    pub fn spec_init(&self, max_k: i32) -> Result<()> {
        let f = self
            .awz_lib()?
            .q4_spec_init
            .ok_or(ZealError::MissingSymbol("q4_spec_init"))?;
        let rc = unsafe { f(self.handle, max_k as c_int) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_spec_init",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    pub fn spec_free(&self) {
        if let Some(f) = self.lib.as_ref().and_then(|l| l.q4_spec_free) {
            unsafe { f(self.handle) };
        }
    }

    /// Fused speculative verify + accept + rollback. Returns `n_emit` (`1..=toks.len()`) written into `out_emit`.
    #[allow(clippy::too_many_arguments)]
    pub fn spec_step(
        &self,
        slot: i32,
        toks: &[i32],
        start_pos: i32,
        ple_rows_flat: &[i32],
        temp: f32,
        top_p: f32,
        seed: u64,
        out_emit: &mut [i32],
    ) -> Result<usize> {
        let f = self
            .awz_lib()?
            .q4_spec_step
            .ok_or(ZealError::MissingSymbol("q4_spec_step"))?;
        let k = toks.len();
        if k == 0 || out_emit.len() < k || ple_rows_flat.len() < k * self.ple_hasher.n_heads() {
            return Err(ZealError::InvalidArgument(
                "invalid buffer sizes for spec_step".into(),
            ));
        }
        let n = unsafe {
            f(
                self.handle,
                slot as c_int,
                toks.as_ptr(),
                start_pos as c_int,
                k as c_int,
                self.ple_ptr(),
                ple_rows_flat.as_ptr(),
                temp,
                top_p,
                seed,
                out_emit.as_mut_ptr(),
            )
        };
        if n <= 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_spec_step",
                rc: n as i64,
            });
        }
        Ok(n as usize)
    }

    pub fn spec_commit(&self, slot: i32, n_keep: i32, k: i32) -> Result<()> {
        let f = self
            .awz_lib()?
            .q4_spec_commit
            .ok_or(ZealError::MissingSymbol("q4_spec_commit"))?;
        let rc = unsafe { f(self.handle, slot as c_int, n_keep as c_int, k as c_int) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_spec_commit",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    pub fn spec_stats(&self) -> SpecEngineStats {
        if let Some(f) = self.lib.as_ref().and_then(|l| l.q4_spec_stats) {
            let mut out4 = [0 as c_ulonglong; 4];
            unsafe { f(self.handle, out4.as_mut_ptr()) };
            SpecEngineStats {
                n_verify: out4[0],
                n_rows: out4[1],
                n_emit: out4[2],
                n_rollback: out4[3],
            }
        } else {
            SpecEngineStats::default()
        }
    }

    pub fn create_sam(&self, max_ctx_hint: i32) -> Result<SamDrafter> {
        self.awz_lib()?.create_sam(max_ctx_hint)
    }

    // ------------------------------------------------------------------ DFlash2 (`q4_df2_*`)

    pub fn load_dflash2(
        &mut self,
        safetensors_path: impl AsRef<Path>,
        mask_token_id: i32,
        is_causal: bool,
        quant_mode: i32,
        cap_layers: Option<[i32; 5]>,
    ) -> Result<DFlash2Info> {
        let lib = self.awz_lib()?.clone();
        let f_init = lib
            .q4_df2_init
            .ok_or(ZealError::MissingSymbol("q4_df2_init"))?;
        let f_load = lib
            .q4_df2_load_tensor
            .ok_or(ZealError::MissingSymbol("q4_df2_load_tensor"))?;
        let f_fin = lib
            .q4_df2_finalize
            .ok_or(ZealError::MissingSymbol("q4_df2_finalize"))?;

        let t0 = Instant::now();
        let rc = unsafe {
            f_init(
                self.handle,
                mask_token_id as c_int,
                if is_causal { 1 } else { 0 },
                quant_mode as c_int,
            )
        };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_df2_init",
                rc: rc as i64,
            });
        }

        if let Some(layers) = cap_layers {
            if let Some(f_cap) = lib.q4_df2_set_cap_layers {
                let rc = unsafe { f_cap(self.handle, layers.as_ptr()) };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "q4_df2_set_cap_layers",
                        rc: rc as i64,
                    });
                }
            }
        }

        let st = SafeTensorsFile::open(safetensors_path.as_ref())?;
        let mut loaded = 0usize;
        for entry in st.tensors() {
            let bytes = st.tensor_bytes(entry)?;
            let cname = to_cstring(&entry.name)?;
            let rc = unsafe {
                f_load(
                    self.handle,
                    cname.as_ptr(),
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                )
            };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "q4_df2_load_tensor",
                    rc: rc as i64,
                });
            }
            loaded += 1;
        }

        let rc = unsafe { f_fin(self.handle) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_df2_finalize",
                rc: rc as i64,
            });
        }

        let weight_bytes = lib
            .q4_df2_weight_bytes
            .map(|f| unsafe { f(self.handle) })
            .unwrap_or(0);
        let ready = self.df2_is_ready();
        let info = DFlash2Info {
            path: safetensors_path.as_ref().to_path_buf(),
            tensors_loaded: loaded,
            weight_bytes,
            weight_mib: ((weight_bytes as f64 / 1_048_576.0) * 100.0).round() / 100.0,
            weight_gib: ((weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 10_000.0).round()
                / 10_000.0,
            quant_mode,
            load_s: (t0.elapsed().as_secs_f64() * 1000.0).round() / 1000.0,
            ready,
            file_bytes: st.file_size(),
        };
        self.dflash2_info = Some(info.clone());
        Ok(info)
    }

    pub fn df2_is_ready(&self) -> bool {
        if self.is_bonsai {
            return false;
        }
        self.lib
            .as_ref()
            .and_then(|l| l.q4_df2_is_ready)
            .map(|f| unsafe { f(self.handle) == 1 })
            .unwrap_or(false)
    }

    /// Run DFlash2 block-diffusion proposal. Returns `P = block_size - 1` proposed tokens
    /// (written into `out_toks[1..=P]` with anchor at `out_toks[0]`, and confidences in `out_confs[0..P]`).
    pub fn df2_propose(
        &self,
        slot: i32,
        anchor_tok: i32,
        ctx_pos: i32,
        block_size: i32,
        out_toks: &mut [i32],
        out_confs: &mut [f32],
    ) -> Result<usize> {
        let f = self
            .awz_lib()?
            .q4_df2_propose
            .ok_or(ZealError::MissingSymbol("q4_df2_propose"))?;
        if block_size < 2 || out_toks.len() < block_size as usize || out_confs.len() < (block_size - 1) as usize {
            return Err(ZealError::InvalidArgument(
                "invalid block_size or output buffer for df2_propose".into(),
            ));
        }
        let n = unsafe {
            f(
                self.handle,
                slot as c_int,
                anchor_tok,
                ctx_pos as c_int,
                block_size as c_int,
                out_toks.as_mut_ptr(),
                out_confs.as_mut_ptr(),
            )
        };
        if n < 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_df2_propose",
                rc: n as i64,
            });
        }
        Ok(n as usize)
    }

    // ------------------------------------------------------------------ MTP (`q4_mtp_*`)

    pub fn load_mtp(&mut self, mtp_gguf_path: impl AsRef<Path>, kv_win: i32) -> Result<MtpInfo> {
        let lib = self.awz_lib()?.clone();
        let f_init = lib
            .q4_mtp_init
            .ok_or(ZealError::MissingSymbol("q4_mtp_init"))?;
        let f_load = lib
            .q4_mtp_load_tensor
            .ok_or(ZealError::MissingSymbol("q4_mtp_load_tensor"))?;
        let f_ready = lib
            .q4_mtp_is_ready
            .ok_or(ZealError::MissingSymbol("q4_mtp_is_ready"))?;

        let mtp = GgufFile::open(mtp_gguf_path.as_ref())?;
        let rc = unsafe { f_init(self.handle, kv_win as c_int) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_mtp_init",
                rc: rc as i64,
            });
        }
        let mut loaded = 0usize;
        let mut buf = Vec::new();
        for t in mtp.tensors() {
            mtp.pread_tensor(t, &mut buf)?;
            let cname = to_cstring(&t.name)?;
            let rc = unsafe {
                f_load(
                    self.handle,
                    cname.as_ptr(),
                    buf.as_ptr() as *const c_void,
                    t.nbytes,
                    t.ggml_type as c_int,
                )
            };
            if rc < 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "q4_mtp_load_tensor",
                    rc: rc as i64,
                });
            }
            if rc == 0 {
                loaded += 1;
            }
        }
        if unsafe { f_ready(self.handle) } != 1 {
            return Err(ZealError::Library(format!(
                "MTP draft head incomplete after loading {loaded} tensors"
            )));
        }
        let weight_bytes = lib
            .q4_mtp_weight_bytes
            .map(|f| unsafe { f(self.handle) })
            .unwrap_or(0);
        let info = MtpInfo {
            path: mtp_gguf_path.as_ref().to_path_buf(),
            tensors_loaded: loaded,
            weight_bytes,
            weight_mib: ((weight_bytes as f64 / 1_048_576.0) * 1000.0).round() / 1000.0,
            weight_gib: ((weight_bytes as f64 / (1024.0 * 1024.0 * 1024.0)) * 10_000.0).round()
                / 10_000.0,
            file_bytes: mtp.file_size(),
        };
        self.mtp_info = Some(info.clone());
        Ok(info)
    }

    pub fn mtp_is_ready(&self) -> bool {
        if self.is_bonsai {
            return false;
        }
        self.lib
            .as_ref()
            .and_then(|l| l.q4_mtp_is_ready)
            .map(|f| unsafe { f(self.handle) == 1 })
            .unwrap_or(false)
    }

    // ------------------------------------------------------------------ Vision (`q4_mmproj_*` / `bz_mmproj_*`)

    pub fn attach_mmproj(&mut self, mmproj_path: impl AsRef<Path>) -> Result<MmProjInfo> {
        let cpath = to_cstring(
            mmproj_path
                .as_ref()
                .to_str()
                .ok_or_else(|| ZealError::InvalidArgument("non-UTF-8 mmproj path".into()))?,
        )?;
        if let Some(rt) = &self.bonsai {
            let glib = rt.gpu_lib.as_ref().ok_or_else(|| {
                ZealError::VisionUnavailable("mmproj requires CUDA or Vulkan backend".into())
            })?;
            let f_load = glib
                .bz_mmproj_load
                .ok_or(ZealError::MissingSymbol("bz_mmproj_load"))?;
            let rc = unsafe { f_load(cpath.as_ptr()) };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "bz_mmproj_load",
                    rc: rc as i64,
                });
            }
            let mut dims = MmProjDims::default();
            if let Some(f_dims) = glib.bz_mmproj_dims {
                let mut p = dims.patch as c_int;
                let mut m = dims.merge as c_int;
                let mut d = dims.proj_dim as c_int;
                let mut sz = dims.img_size as c_int;
                let mut mean = dims.mean;
                let mut std = dims.std;
                if unsafe {
                    f_dims(
                        &mut p,
                        &mut m,
                        &mut d,
                        &mut sz,
                        mean.as_mut_ptr(),
                        std.as_mut_ptr(),
                    )
                } == 0
                {
                    dims = MmProjDims {
                        patch: p,
                        merge: m,
                        proj_dim: d,
                        img_size: sz,
                        mean,
                        std,
                    };
                }
            }
            let vram_bytes = glib
                .bz_mmproj_vram_bytes
                .map(|f| unsafe { f() })
                .unwrap_or(0);
            let mmproj_is_pixtral = glib
                .bz_mmproj_is_pixtral
                .map(|f| unsafe { f() != 0 })
                .unwrap_or(false);
            let info = MmProjInfo {
                path: mmproj_path.as_ref().to_path_buf(),
                vram_bytes,
                dims,
                mmproj_is_pixtral,
            };
            self.mmproj_info = Some(info.clone());
            return Ok(info);
        }

        let lib = self.awz_lib()?.clone();
        let f_load = lib
            .q4_mmproj_load
            .ok_or(ZealError::MissingSymbol("q4_mmproj_load"))?;
        let rc = unsafe { f_load(self.handle, cpath.as_ptr()) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_mmproj_load",
                rc: rc as i64,
            });
        }
        let mut dims = MmProjDims::default();
        if let Some(f_dims) = lib.q4_mmproj_dims {
            let mut p = dims.patch as c_int;
            let mut m = dims.merge as c_int;
            let mut d = dims.proj_dim as c_int;
            let mut sz = dims.img_size as c_int;
            let mut mean = dims.mean;
            let mut std = dims.std;
            if unsafe {
                f_dims(
                    self.handle,
                    &mut p,
                    &mut m,
                    &mut d,
                    &mut sz,
                    mean.as_mut_ptr(),
                    std.as_mut_ptr(),
                )
            } == 0
            {
                dims = MmProjDims {
                    patch: p,
                    merge: m,
                    proj_dim: d,
                    img_size: sz,
                    mean,
                    std,
                };
            }
        }
        let vram_bytes = lib
            .q4_mmproj_vram_bytes
            .map(|f| unsafe { f(self.handle) })
            .unwrap_or(0);
        let mmproj_is_pixtral = lib
            .q4_mmproj_is_pixtral
            .map(|f| unsafe { f() != 0 })
            .unwrap_or(false);
        let info = MmProjInfo {
            path: mmproj_path.as_ref().to_path_buf(),
            vram_bytes,
            dims,
            mmproj_is_pixtral,
        };
        self.mmproj_info = Some(info.clone());
        Ok(info)
    }

    pub fn mmproj_ready(&self) -> bool {
        if let Some(rt) = &self.bonsai {
            return rt
                .gpu_lib
                .as_ref()
                .and_then(|g| g.bz_mmproj_ready)
                .map(|f| unsafe { f() != 0 })
                .unwrap_or(false)
                || self.mmproj_info.is_some();
        }
        self.lib
            .as_ref()
            .and_then(|l| l.q4_mmproj_ready)
            .map(|f| unsafe { f(self.handle) != 0 })
            .unwrap_or(false)
    }

    /// Encode a preprocessed planar float32 CHW RGB image (`[3, height, width]`) into ViT+merger embeddings.
    pub fn encode_image_rgb(
        &self,
        rgb_chw: &[f32],
        width: i32,
        height: i32,
    ) -> Result<(Vec<f32>, i32, i32)> {
        let info = self
            .mmproj_info
            .as_ref()
            .ok_or_else(|| ZealError::VisionUnavailable("no mmproj loaded".into()))?;
        let factor = info.dims.patch * info.dims.merge;
        if factor <= 0 || width <= 0 || height <= 0 || width % factor != 0 || height % factor != 0 {
            return Err(ZealError::InvalidArgument(format!(
                "image dimensions {width}x{height} not divisible by {factor}"
            )));
        }
        if rgb_chw.len() < (3 * width * height) as usize {
            return Err(ZealError::InvalidArgument(
                "rgb_chw buffer smaller than 3 * width * height".into(),
            ));
        }
        let nx_exp = width / factor;
        let ny_exp = height / factor;
        let n_vis_exp = (nx_exp * ny_exp) as usize;
        let mut out_embd = vec![0.0f32; n_vis_exp * (info.dims.proj_dim as usize)];
        let mut nx: c_int = 0;
        let mut ny: c_int = 0;
        let n_vis = if let Some(rt) = &self.bonsai {
            let f_enc = rt
                .gpu_lib
                .as_ref()
                .and_then(|g| g.bz_mmproj_encode_rgb)
                .ok_or(ZealError::MissingSymbol("bz_mmproj_encode_rgb"))?;
            unsafe {
                f_enc(
                    rgb_chw.as_ptr(),
                    width as c_int,
                    height as c_int,
                    out_embd.as_mut_ptr(),
                    &mut nx,
                    &mut ny,
                )
            }
        } else {
            let f_enc = self
                .awz_lib()?
                .q4_mmproj_encode_rgb
                .ok_or(ZealError::MissingSymbol("q4_mmproj_encode_rgb"))?;
            unsafe {
                f_enc(
                    self.handle,
                    rgb_chw.as_ptr(),
                    width as c_int,
                    height as c_int,
                    out_embd.as_mut_ptr(),
                    &mut nx,
                    &mut ny,
                )
            }
        };
        if n_vis as usize != n_vis_exp {
            return Err(ZealError::FfiCallFailed {
                func: "q4_mmproj_encode_rgb",
                rc: n_vis as i64,
            });
        }
        Ok((out_embd, nx, ny))
    }

    // ------------------------------------------------------------------ Audio (`q4_audioproj_*` / `bz_audioproj_*`)

    pub fn attach_audioproj(
        &mut self,
        audioproj_path: impl AsRef<Path>,
        whisper_path: Option<&Path>,
    ) -> Result<AudioProjInfo> {
        let ap_path = audioproj_path.as_ref();
        let ap_gguf = GgufFile::open(ap_path)?;
        let ap_arch = ap_gguf.get_str("general.architecture").unwrap_or("");
        if ap_arch != "awzeal_audioproj" {
            return Err(ZealError::InvalidGguf(format!(
                "invalid audio projector architecture {ap_arch:?} in {} (expected \"awzeal_audioproj\")",
                ap_path.display()
            )));
        }
        let ap_d_out_meta = ap_gguf
            .get_u64("audio.d_out")
            .ok_or_else(|| ZealError::MissingMetadata("audio.d_out".into()))?
            as usize;
        if ap_d_out_meta != self.n_embd {
            return Err(ZealError::InvalidArgument(format!(
                "audio projector d_out={ap_d_out_meta} mismatches LLM n_embd={}",
                self.n_embd
            )));
        }
        let ap_n_mels_meta = ap_gguf.get_u64("audio.n_mels").unwrap_or(80) as i32;
        let ap_d_in_meta = ap_gguf.get_u64("audio.d_in").unwrap_or(0) as i32;
        drop(ap_gguf);

        let c_ap = to_cstring(
            ap_path
                .to_str()
                .ok_or_else(|| ZealError::InvalidArgument("non-UTF-8 audio-proj path".into()))?,
        )?;

        if let Some(wp) = whisper_path {
            if !wp.is_file() {
                return Err(ZealError::InvalidArgument(format!(
                    "whisper GGUF not found: {}",
                    wp.display()
                )));
            }
            let wh_gguf = GgufFile::open(wp)?;
            if let Some(wh_mels) = wh_gguf
                .get_u64("whisper.n_mels")
                .or_else(|| wh_gguf.get_u64("audio.n_mels"))
            {
                if wh_mels as i32 != ap_n_mels_meta {
                    return Err(ZealError::InvalidArgument(format!(
                        "whisper n_mels={wh_mels} mismatches audio-proj audio.n_mels={ap_n_mels_meta}"
                    )));
                }
            }
            if let Some(wh_d_model) = wh_gguf
                .get_u64("whisper.embedding_length")
                .or_else(|| wh_gguf.get_u64("audio.d_model"))
            {
                if ap_d_in_meta > 0 && wh_d_model as i32 != ap_d_in_meta {
                    return Err(ZealError::InvalidArgument(format!(
                        "whisper d_model={wh_d_model} mismatches audio-proj audio.d_in={ap_d_in_meta}"
                    )));
                }
            }
            drop(wh_gguf);
            let c_wp = to_cstring(
                wp.to_str()
                    .ok_or_else(|| ZealError::InvalidArgument("non-UTF-8 whisper path".into()))?,
            )?;
            if let Some(rt) = self.bonsai.as_mut() {
                let direct_bz_wh = rt.gpu_lib.as_ref().and_then(|g| g.bz_whisper_load_encoder);
                let wh_lib_opt = if let Some(existing) = &rt.whisper_lib {
                    Some(Arc::clone(existing))
                } else {
                    let base_dir = rt
                        .gpu_lib
                        .as_ref()
                        .and_then(|g| g.path().parent())
                        .unwrap_or_else(|| Path::new("/opt/awzeal/out-bonsai"));
                    [
                        base_dir.join("libawzeal_whisper.so"),
                        PathBuf::from("/opt/awzeal/out-bonsai/libawzeal_whisper.so"),
                        PathBuf::from("build/libawzeal_whisper.so"),
                    ]
                    .into_iter()
                    .find(|p| p.is_file())
                    .map(|wh_path| {
                        let canon = std::fs::canonicalize(&wh_path).unwrap_or(wh_path);
                        let lib = unsafe { libloading::Library::new(&canon) }.map_err(|e| {
                            ZealError::Library(format!("dlopen({}) failed: {e}", canon.display()))
                        })?;
                        let arc = Arc::new(lib);
                        rt.whisper_lib = Some(Arc::clone(&arc));
                        Ok::<_, ZealError>(arc)
                    })
                    .transpose()?
                };
                if let Some(wh_lib) = wh_lib_opt {
                    let f_wh: libloading::Symbol<
                        unsafe extern "C" fn(*const std::ffi::c_char, c_int) -> c_int,
                    > = unsafe { wh_lib.get(b"awzeal_whisper_load_encoder\0") }
                        .map_err(|_| ZealError::MissingSymbol("awzeal_whisper_load_encoder"))?;
                    let rc = unsafe { f_wh(c_wp.as_ptr(), 1) };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "awzeal_whisper_load_encoder",
                            rc: rc as i64,
                        });
                    }
                    if let Ok(f_dims) = unsafe {
                        wh_lib.get::<unsafe extern "C" fn(
                            *mut c_int,
                            *mut c_int,
                            *mut c_int,
                            *mut c_int,
                            *mut c_int,
                            *mut c_int,
                            *mut c_int,
                            *mut c_int,
                        ) -> c_int>(b"awzeal_whisper_dims\0")
                    } {
                        let (mut nm, mut dm, mut ne, mut nd, mut nh, mut nv, mut nac, mut ntc) =
                            (0, 0, 0, 0, 0, 0, 0, 0);
                        if unsafe {
                            f_dims(
                                &mut nm, &mut dm, &mut ne, &mut nd, &mut nh, &mut nv, &mut nac,
                                &mut ntc,
                            )
                        } == 0
                        {
                            if nm != ap_n_mels_meta {
                                return Err(ZealError::InvalidArgument(format!(
                                    "whisper n_mels={nm} mismatches audio-proj audio.n_mels={ap_n_mels_meta}"
                                )));
                            }
                            if ap_d_in_meta > 0 && dm != ap_d_in_meta {
                                return Err(ZealError::InvalidArgument(format!(
                                    "whisper d_model={dm} mismatches audio-proj audio.d_in={ap_d_in_meta}"
                                )));
                            }
                        }
                    }
                } else if let Some(f_bz_wh) = direct_bz_wh {
                    let rc = unsafe { f_bz_wh(c_wp.as_ptr()) };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "bz_whisper_load_encoder",
                            rc: rc as i64,
                        });
                    }
                } else {
                    return Err(ZealError::Library(
                        "could not locate libawzeal_whisper.so or bz_whisper_load_encoder".into(),
                    ));
                }
            } else {
                let f_wh = self
                    .awz_lib()?
                    .q4_whisper_load_encoder
                    .ok_or(ZealError::MissingSymbol("q4_whisper_load_encoder"))?;
                let rc = unsafe { f_wh(self.handle, c_wp.as_ptr(), 1) };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "q4_whisper_load_encoder",
                        rc: rc as i64,
                    });
                }
            }
        }

        let (dims, vram_bytes) = if let Some(rt) = &self.bonsai {
            let glib = rt.gpu_lib.as_ref().ok_or_else(|| {
                ZealError::Library("audioproj requires CUDA or Vulkan backend".into())
            })?;
            let f_load = glib
                .bz_audioproj_load
                .ok_or(ZealError::MissingSymbol("bz_audioproj_load"))?;
            let rc = unsafe { f_load(c_ap.as_ptr()) };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "bz_audioproj_load",
                    rc: rc as i64,
                });
            }
            let mut dims = AudioProjDims::default();
            if let Some(f_dims) = glib.bz_audioproj_dims {
                let (mut nm, mut ds, mut di, mut dh, mut dout) = (0, 0, 0, 0, 0);
                if unsafe { f_dims(&mut nm, &mut ds, &mut di, &mut dh, &mut dout) } == 0 {
                    dims = AudioProjDims {
                        n_mels: nm,
                        downsample: ds,
                        d_in: di,
                        d_hidden: dh,
                        d_out: dout,
                    };
                }
            }
            let vram = glib
                .bz_audioproj_vram_bytes
                .map(|f| unsafe { f() })
                .unwrap_or(0);
            (dims, vram)
        } else {
            let lib = self.awz_lib()?.clone();
            let f_load = lib
                .q4_audioproj_load
                .ok_or(ZealError::MissingSymbol("q4_audioproj_load"))?;
            let rc = unsafe { f_load(self.handle, c_ap.as_ptr()) };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "q4_audioproj_load",
                    rc: rc as i64,
                });
            }
            let mut dims = AudioProjDims::default();
            if let Some(f_dims) = lib.q4_audioproj_dims {
                let (mut nm, mut ds, mut di, mut dh, mut dout) = (0, 0, 0, 0, 0);
                if unsafe { f_dims(self.handle, &mut nm, &mut ds, &mut di, &mut dh, &mut dout) }
                    == 0
                {
                    dims = AudioProjDims {
                        n_mels: nm,
                        downsample: ds,
                        d_in: di,
                        d_hidden: dh,
                        d_out: dout,
                    };
                }
            }
            let vram = lib
                .q4_audioproj_vram_bytes
                .map(|f| unsafe { f(self.handle) })
                .unwrap_or(0);
            (dims, vram)
        };

        if dims.d_out as usize != self.n_embd {
            return Err(ZealError::InvalidArgument(format!(
                "loaded audio projector d_out={} mismatches LLM n_embd={}",
                dims.d_out, self.n_embd
            )));
        }

        let info = AudioProjInfo {
            path: ap_path.to_path_buf(),
            whisper_path: whisper_path.map(Path::to_path_buf),
            vram_bytes,
            dims,
        };
        self.audio_proj_info = Some(info.clone());
        Ok(info)
    }

    pub fn audio_ready(&self) -> bool {
        if let Some(rt) = &self.bonsai {
            return rt
                .gpu_lib
                .as_ref()
                .and_then(|g| g.bz_audioproj_ready)
                .map(|f| unsafe { f() != 0 })
                .unwrap_or(false)
                && self.audio_proj_info.is_some();
        }
        self.lib
            .as_ref()
            .and_then(|l| l.q4_audioproj_ready)
            .map(|f| unsafe { f(self.handle) != 0 })
            .unwrap_or(false)
    }

    /// Encode a Whisper log-mel spectrogram (`[n_mels, n_frames]` row-major f32) into LLM input embeddings.
    pub fn encode_mel(
        &self,
        mel_f32: &[f32],
        n_mels: i32,
        n_frames: i32,
    ) -> Result<(Vec<f32>, i32)> {
        let info = self.audio_proj_info.as_ref().ok_or_else(|| {
            ZealError::InvalidArgument("audio_unavailable: no audioproj loaded".into())
        })?;
        if n_mels != info.dims.n_mels {
            return Err(ZealError::InvalidArgument(format!(
                "mel n_mels={n_mels} != expected {}",
                info.dims.n_mels
            )));
        }
        if n_frames <= 0 || n_frames > 30_000 {
            return Err(ZealError::InvalidArgument(format!(
                "mel n_frames={n_frames} out of range (1..=30000)"
            )));
        }
        let need = (n_mels as usize) * (n_frames as usize);
        if mel_f32.len() < need {
            return Err(ZealError::InvalidArgument(format!(
                "mel_f32 len {} < expected {need}",
                mel_f32.len()
            )));
        }
        let ds = info.dims.downsample.max(1) as usize;
        let enc_frames = (n_frames as usize + 1) / 2;
        let max_toks = (enc_frames + ds - 1) / ds + 16;
        let d_out = info.dims.d_out as usize;
        let mut out_embd = vec![0.0f32; max_toks * d_out];
        let mut out_n_toks: c_int = 0;

        let rc = if let Some(rt) = &self.bonsai {
            let f_enc = rt
                .gpu_lib
                .as_ref()
                .and_then(|g| g.bz_audioproj_encode_mel)
                .ok_or(ZealError::MissingSymbol("bz_audioproj_encode_mel"))?;
            unsafe {
                f_enc(
                    mel_f32.as_ptr(),
                    n_mels as c_int,
                    n_frames as c_int,
                    out_embd.as_mut_ptr(),
                    &mut out_n_toks,
                )
            }
        } else {
            let f_enc = self
                .awz_lib()?
                .q4_audioproj_encode_mel
                .ok_or(ZealError::MissingSymbol("q4_audioproj_encode_mel"))?;
            unsafe {
                f_enc(
                    self.handle,
                    mel_f32.as_ptr(),
                    n_mels as c_int,
                    n_frames as c_int,
                    out_embd.as_mut_ptr(),
                    &mut out_n_toks,
                )
            }
        };
        if rc != 0 || out_n_toks <= 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_audioproj_encode_mel",
                rc: rc as i64,
            });
        }
        out_embd.truncate((out_n_toks as usize) * d_out);
        Ok((out_embd, out_n_toks))
    }

    // ------------------------------------------------------------------ Per-Request / Pre-Hadamard LoRA

    pub fn lora_supported(&self) -> bool {
        if let Some(rt) = &self.bonsai {
            if rt.has_cuda_resident {
                return rt.gpu_lib.as_ref().is_some_and(|g| {
                    g.awzeal_cuda_lora_register.is_some()
                        && g.awzeal_cuda_lora_set_tensor.is_some()
                        && g.awzeal_cuda_lora_set_scale.is_some()
                });
            }
            return rt.bonsai.bz_lora_register.is_some()
                && rt.bonsai.bz_lora_set_tensor.is_some()
                && rt.bonsai.bz_lora_set_scale.is_some();
        }
        self.lib.as_ref().is_some_and(|l| {
            l.q4_lora_register.is_some()
                && l.q4_lora_set_tensor.is_some()
                && l.q4_lora_set_slot_scale.is_some()
                && l.q4_lora_clear_slot.is_some()
        })
    }

    pub fn lora_adapters(&self) -> &[crate::lora::LoraAdapterInfo] {
        &self.lora_adapters
    }

    /// Maximum hardware LoRA adapter slots supported by the loaded shared library.
    pub fn lora_max_adapters(&self) -> usize {
        if let Some(rt) = &self.bonsai {
            let gpu_max = if rt.has_cuda_resident {
                rt.gpu_lib
                    .as_ref()
                    .and_then(|g| g.awzeal_cuda_lora_max_adapters)
                    .map(|f| unsafe { f() }.max(0) as usize)
            } else {
                None
            };
            let cpu_max = rt
                .bonsai
                .bz_lora_max_adapters
                .map(|f| unsafe { f() }.max(0) as usize);
            return match (gpu_max, cpu_max) {
                (Some(g), Some(c)) => g.min(c),
                (Some(g), None) => g,
                (None, Some(c)) => c,
                (None, None) => crate::lora::BZ_LORA_DEFAULT_MAX_ADAPTERS,
            };
        }
        if let Some(lib) = &self.lib {
            if let Some(f) = lib.q4_lora_max_adapters {
                let v = unsafe { f() };
                if v > 0 {
                    return v as usize;
                }
            }
            return crate::lora::Q4_LORA_LEGACY_MAX_ADAPTERS;
        }
        0
    }

    /// Load a GGUF v2/v3 LoRA adapter onto GPU/CPU at boot time into the next free slot.
    /// On Bonsai/Mistral-3, startup adapters are immediately activated at `scale = 1.0`.
    pub fn load_lora_adapter(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<crate::lora::LoraAdapterInfo> {
        let aid = self.lora_adapters.len();
        let adapter = crate::lora::load_lora_gguf(path.as_ref())?;
        let initial_scale = if self.is_bonsai { 1.0 } else { 0.0 };
        self.load_lora_adapter_into_slot(aid, adapter, initial_scale)
    }

    /// Load an already-parsed `LoraAdapterGguf` directly into a specific hardware slot `aid`.
    /// Existing tensors in `aid` (if any) are freed cleanly before uploading.
    pub fn load_lora_adapter_into_slot(
        &mut self,
        aid: usize,
        adapter: crate::lora::LoraAdapterGguf,
        initial_scale: f32,
    ) -> Result<crate::lora::LoraAdapterInfo> {
        let max_adapters = self.lora_max_adapters();
        if aid >= max_adapters {
            return Err(ZealError::InvalidArgument(format!(
                "maximum LoRA adapters ({max_adapters}) exceeded (slot={aid})"
            )));
        }

        if let Some(rt) = &mut self.bonsai {
            let mut uploaded = 0usize;
            if rt.has_cuda_resident {
                let glib = rt
                    .gpu_lib
                    .as_ref()
                    .ok_or(ZealError::MissingSymbol("awzeal_cuda_lora_register"))?;
                let f_reg = glib
                    .awzeal_cuda_lora_register
                    .ok_or(ZealError::MissingSymbol("awzeal_cuda_lora_register"))?;
                let f_set = glib
                    .awzeal_cuda_lora_set_tensor
                    .ok_or(ZealError::MissingSymbol("awzeal_cuda_lora_set_tensor"))?;
                let rc = unsafe {
                    f_reg(
                        aid as c_int,
                        adapter.alpha as c_float,
                        adapter.rank as c_int,
                    )
                };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "awzeal_cuda_lora_register",
                        rc: rc as i64,
                    });
                }
                for pair in &adapter.pairs {
                    let rc = unsafe {
                        f_set(
                            aid as c_int,
                            pair.layer as c_int,
                            pair.target_id as c_int,
                            pair.lora_a.as_ptr(),
                            pair.lora_b.as_ptr(),
                            pair.in_dim as c_int,
                            pair.out_dim as c_int,
                            pair.rank as c_int,
                        )
                    };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "awzeal_cuda_lora_set_tensor",
                            rc: rc as i64,
                        });
                    }
                    uploaded += 1;
                }
                if let Some(f_scale) = glib.awzeal_cuda_lora_set_scale {
                    let rc = unsafe { f_scale(aid as c_int, initial_scale as c_float) };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "awzeal_cuda_lora_set_scale",
                            rc: rc as i64,
                        });
                    }
                }
            }
            if let (Some(f_reg), Some(f_set)) =
                (rt.bonsai.bz_lora_register, rt.bonsai.bz_lora_set_tensor)
            {
                let rc = unsafe {
                    f_reg(
                        aid as c_int,
                        adapter.alpha as c_float,
                        adapter.rank as c_int,
                    )
                };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "bz_lora_register",
                        rc: rc as i64,
                    });
                }
                let mut cpu_cnt = 0usize;
                for pair in &adapter.pairs {
                    let rc = unsafe {
                        f_set(
                            aid as c_int,
                            pair.layer as c_int,
                            pair.target_id as c_int,
                            pair.lora_a.as_ptr(),
                            pair.lora_b.as_ptr(),
                            pair.in_dim as c_int,
                            pair.out_dim as c_int,
                            pair.rank as c_int,
                        )
                    };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "bz_lora_set_tensor",
                            rc: rc as i64,
                        });
                    }
                    cpu_cnt += 1;
                }
                if let Some(f_scale) = rt.bonsai.bz_lora_set_scale {
                    let rc = unsafe { f_scale(aid as c_int, initial_scale as c_float) };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "bz_lora_set_scale",
                            rc: rc as i64,
                        });
                    }
                }
                if uploaded == 0 {
                    uploaded = cpu_cnt;
                }
            }
            let info = crate::lora::LoraAdapterInfo {
                id: aid,
                path: adapter.path.clone(),
                architecture: adapter.architecture.clone(),
                alpha: adapter.alpha,
                rank: adapter.rank,
                n_tensors: uploaded,
            };
            if rt.active_lora_scales.len() <= aid {
                rt.active_lora_scales.resize(aid + 1, 0.0);
            }
            if rt._loaded_loras.len() <= aid {
                rt._loaded_loras.resize_with(aid + 1, || None);
            }
            rt.active_lora_scales[aid] = initial_scale;
            rt._loaded_loras[aid] = Some(adapter);
            if let Some(existing) = self.lora_adapters.iter_mut().find(|a| a.id == aid) {
                *existing = info.clone();
            } else {
                self.lora_adapters.push(info.clone());
            }
            return Ok(info);
        }

        let lib = self.awz_lib()?.clone();
        let f_reg = lib
            .q4_lora_register
            .ok_or(ZealError::MissingSymbol("q4_lora_register"))?;
        let f_set = lib
            .q4_lora_set_tensor
            .ok_or(ZealError::MissingSymbol("q4_lora_set_tensor"))?;
        let basename = adapter
            .path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("adapter");
        let c_name = CString::new(basename)
            .map_err(|e| ZealError::InvalidArgument(format!("invalid LoRA filename: {e}")))?;

        let rc = unsafe {
            f_reg(
                self.handle,
                aid as c_int,
                c_name.as_ptr(),
                adapter.alpha as c_float,
                adapter.rank as c_int,
            )
        };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_lora_register",
                rc: rc as i64,
            });
        }

        let mut uploaded = 0usize;
        for pair in &adapter.pairs {
            let rc = unsafe {
                f_set(
                    self.handle,
                    aid as c_int,
                    pair.layer as c_int,
                    pair.target_id as c_int,
                    pair.lora_a.as_ptr(),
                    pair.lora_b.as_ptr(),
                    pair.in_dim as c_int,
                    pair.out_dim as c_int,
                    pair.rank as c_int,
                )
            };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "q4_lora_set_tensor",
                    rc: rc as i64,
                });
            }
            uploaded += 1;
        }

        let info = crate::lora::LoraAdapterInfo {
            id: aid,
            path: adapter.path,
            architecture: adapter.architecture,
            alpha: adapter.alpha,
            rank: adapter.rank,
            n_tensors: uploaded,
        };
        if let Some(existing) = self.lora_adapters.iter_mut().find(|a| a.id == aid) {
            *existing = info.clone();
        } else {
            self.lora_adapters.push(info.clone());
        }
        Ok(info)
    }

    /// Unload a LoRA adapter from hardware slot `aid`, freeing all GPU VRAM and CPU backing memory.
    /// Uses native `*_lora_unregister` when exported by the `.so`, falling back cleanly on legacy
    /// `.so` binaries by zeroing slot scales and re-registering an empty dummy (which runs `cudaFree`).
    pub fn unload_lora_adapter_slot(&mut self, aid: usize) -> Result<()> {
        let max_adapters = self.lora_max_adapters();
        if aid >= max_adapters {
            return Err(ZealError::InvalidArgument(format!(
                "LoRA hardware slot {aid} out of bounds (max={max_adapters})"
            )));
        }
        if let Some(rt) = &mut self.bonsai {
            if rt.has_cuda_resident {
                if let Some(glib) = rt.gpu_lib.as_ref() {
                    if let Some(f_unreg) = glib.awzeal_cuda_lora_unregister {
                        let rc = unsafe { f_unreg(aid as c_int) };
                        if rc != 0 {
                            return Err(ZealError::FfiCallFailed {
                                func: "awzeal_cuda_lora_unregister",
                                rc: rc as i64,
                            });
                        }
                    } else {
                        if let Some(f_scale) = glib.awzeal_cuda_lora_set_scale {
                            let _ = unsafe { f_scale(aid as c_int, 0.0 as c_float) };
                        }
                        if let Some(f_reg) = glib.awzeal_cuda_lora_register {
                            let _ = unsafe { f_reg(aid as c_int, 1.0 as c_float, 1) };
                        }
                    }
                }
            }
            if let Some(f_unreg) = rt.bonsai.bz_lora_unregister {
                let rc = unsafe { f_unreg(aid as c_int) };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "bz_lora_unregister",
                        rc: rc as i64,
                    });
                }
            } else {
                if let Some(f_scale) = rt.bonsai.bz_lora_set_scale {
                    let _ = unsafe { f_scale(aid as c_int, 0.0 as c_float) };
                }
                if let Some(f_reg) = rt.bonsai.bz_lora_register {
                    let _ = unsafe { f_reg(aid as c_int, 1.0 as c_float, 1) };
                }
            }
            if let Some(s) = rt.active_lora_scales.get_mut(aid) {
                *s = 0.0;
            }
            if let Some(slot_opt) = rt._loaded_loras.get_mut(aid) {
                *slot_opt = None;
            }
            self.lora_adapters.retain(|a| a.id != aid);
            return Ok(());
        }

        let lib = self.awz_lib()?.clone();
        if let Some(f_unreg) = lib.q4_lora_unregister {
            let rc = unsafe { f_unreg(self.handle, aid as c_int) };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "q4_lora_unregister",
                    rc: rc as i64,
                });
            }
        } else {
            if let Some(f_scale) = lib.q4_lora_set_slot_scale {
                for s in 0..self.n_slots {
                    let _ = unsafe { f_scale(self.handle, s as c_int, aid as c_int, 0.0) };
                }
            }
            if let Some(f_reg) = lib.q4_lora_register {
                let c_name = CString::new("__unloaded__").unwrap();
                let rc = unsafe { f_reg(self.handle, aid as c_int, c_name.as_ptr(), 1.0, 1) };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "q4_lora_register",
                        rc: rc as i64,
                    });
                }
            }
        }
        self.lora_adapters.retain(|a| a.id != aid);
        Ok(())
    }

    /// Apply active LoRA scales for a slot without needlessly invalidating CUDA decode graphs
    /// on Bonsai/Mistral-3 when an adapter's scale is unchanged.
    pub fn lora_apply_slot(&mut self, slot: i32, scales: &[(usize, f32)]) -> Result<()> {
        if let Some(rt) = &mut self.bonsai {
            let n = rt.active_lora_scales.len();
            for aid in 0..n {
                if !rt._loaded_loras.get(aid).is_some_and(Option::is_some) {
                    rt.active_lora_scales[aid] = 0.0;
                    continue;
                }
                let target = scales
                    .iter()
                    .find(|&&(id, _)| id == aid)
                    .map(|&(_, s)| s)
                    .unwrap_or(0.0);
                if (target - rt.active_lora_scales[aid]).abs() <= 1e-8 {
                    continue;
                }
                if rt.has_cuda_resident {
                    if let Some(f_scale) = rt
                        .gpu_lib
                        .as_ref()
                        .and_then(|g| g.awzeal_cuda_lora_set_scale)
                    {
                        let rc = unsafe { f_scale(aid as c_int, target as c_float) };
                        if rc != 0 {
                            return Err(ZealError::FfiCallFailed {
                                func: "awzeal_cuda_lora_set_scale",
                                rc: rc as i64,
                            });
                        }
                    }
                }
                if let Some(f_scale) = rt.bonsai.bz_lora_set_scale {
                    let rc = unsafe { f_scale(aid as c_int, target as c_float) };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "bz_lora_set_scale",
                            rc: rc as i64,
                        });
                    }
                }
                rt.active_lora_scales[aid] = target;
            }
            return Ok(());
        }
        self.lora_clear_slot(slot)?;
        for &(aid, scale) in scales {
            if scale.abs() > 1e-8 {
                self.lora_set_slot_scale(slot, aid as i32, scale)?;
            }
        }
        Ok(())
    }

    pub fn lora_clear_slot(&mut self, slot: i32) -> Result<()> {
        if self.bonsai.is_some() {
            return self.lora_apply_slot(slot, &[]);
        }
        let Some(f_clear) = self.lib.as_ref().and_then(|l| l.q4_lora_clear_slot) else {
            return Ok(());
        };
        let rc = unsafe { f_clear(self.handle, slot as c_int) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_lora_clear_slot",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    pub fn lora_set_slot_scale(&mut self, slot: i32, adapter_id: i32, scale: f32) -> Result<()> {
        if let Some(rt) = &mut self.bonsai {
            let mut applied = false;
            if rt.has_cuda_resident {
                if let Some(f_scale) = rt
                    .gpu_lib
                    .as_ref()
                    .and_then(|g| g.awzeal_cuda_lora_set_scale)
                {
                    let rc = unsafe { f_scale(adapter_id as c_int, scale as c_float) };
                    if rc != 0 {
                        return Err(ZealError::FfiCallFailed {
                            func: "awzeal_cuda_lora_set_scale",
                            rc: rc as i64,
                        });
                    }
                    applied = true;
                }
            }
            if let Some(f_scale) = rt.bonsai.bz_lora_set_scale {
                let rc = unsafe { f_scale(adapter_id as c_int, scale as c_float) };
                if rc != 0 {
                    return Err(ZealError::FfiCallFailed {
                        func: "bz_lora_set_scale",
                        rc: rc as i64,
                    });
                }
                applied = true;
            }
            if !applied {
                return Err(ZealError::MissingSymbol("bz_lora_set_scale"));
            }
            if let Some(slot_s) = rt.active_lora_scales.get_mut(adapter_id as usize) {
                *slot_s = scale;
            }
            return Ok(());
        }
        let Some(f_scale) = self.lib.as_ref().and_then(|l| l.q4_lora_set_slot_scale) else {
            return Err(ZealError::MissingSymbol("q4_lora_set_slot_scale"));
        };
        let rc = unsafe { f_scale(self.handle, slot as c_int, adapter_id as c_int, scale as c_float) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_lora_set_slot_scale",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    // ------------------------------------------------------------------ Dynamic MoE Top-K / Eq. 4 Routing

    pub fn moe_routing_supported(&self) -> bool {
        !self.is_bonsai
            && !self.is_superintelligence()
            && self
                .lib
                .as_ref()
                .is_some_and(|l| l.q4_set_moe_routing.is_some())
    }

    /// Set active per-call MoE routing `(top_k, eq4_rescale)` on the live CUDA engine.
    /// `top_k` must be in `1..=min(Q4_TOPK_MAX, n_experts)`.
    pub fn set_moe_routing(&mut self, top_k: i32, eq4_rescale: bool) -> Result<()> {
        if self.is_bonsai || self.is_superintelligence() {
            return Err(ZealError::InvalidArgument(
                "dynamic MoE top-k routing is not supported on Bonsai / Mistral-3 / Superintelligence models".into(),
            ));
        }
        let Some(f_set) = self.lib.as_ref().and_then(|l| l.q4_set_moe_routing) else {
            return Err(ZealError::MissingSymbol("q4_set_moe_routing"));
        };
        if top_k < 1 || top_k > Q4_TOPK_MAX || top_k > self.n_experts {
            return Err(ZealError::InvalidArgument(format!(
                "moe_top_k={top_k} out of bounds (expected 1..={})",
                Q4_TOPK_MAX.min(self.n_experts)
            )));
        }
        let rc = unsafe { f_set(self.handle, top_k as c_int, if eq4_rescale { 1 } else { 0 }) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_set_moe_routing",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    /// Query the currently active MoE routing `(top_k, eq4_rescale)` on the live engine.
    pub fn moe_routing(&self) -> (i32, bool) {
        if !self.is_bonsai {
            if let Some(f_get) = self.lib.as_ref().and_then(|l| l.q4_get_moe_routing) {
                let mut tk: c_int = Q4_TOPK_DEFAULT;
                let mut eq4: c_int = 0;
                if unsafe { f_get(self.handle, &mut tk, &mut eq4) } == 0 {
                    return (tk, eq4 != 0);
                }
            }
        }
        self.default_moe_routing()
    }

    /// Query the env-initialized default MoE routing `(top_k, eq4_rescale)` on the live engine.
    pub fn default_moe_routing(&self) -> (i32, bool) {
        if !self.is_bonsai {
            if let Some(f_def) = self
                .lib
                .as_ref()
                .and_then(|l| l.q4_get_default_moe_routing)
            {
                let mut tk: c_int = Q4_TOPK_DEFAULT;
                let mut eq4: c_int = 0;
                if unsafe { f_def(self.handle, &mut tk, &mut eq4) } == 0 {
                    return (tk, eq4 != 0);
                }
            }
        }
        let tk = std::env::var("AWZEAL_MOE_TOPK")
            .ok()
            .and_then(|v| v.trim().parse::<i32>().ok())
            .unwrap_or(Q4_TOPK_DEFAULT)
            .clamp(1, Q4_TOPK_MAX.min(self.n_experts.max(1)));
        let eq4 = std::env::var("AWZEAL_MOE_EQ4_RESCALE")
            .ok()
            .map(|v| {
                let t = v.trim();
                !t.is_empty() && t != "0"
            })
            .unwrap_or(false);
        (tk, eq4)
    }

    pub fn reset_moe_routing(&mut self) -> Result<()> {
        if self.is_bonsai || self.is_superintelligence() {
            return Ok(());
        }
        let Some(f_rst) = self.lib.as_ref().and_then(|l| l.q4_reset_moe_routing) else {
            return Ok(());
        };
        let rc = unsafe { f_rst(self.handle) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_reset_moe_routing",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    pub fn routing_graph_slots_used(&self) -> i32 {
        if self.is_bonsai {
            return 0;
        }
        self.lib
            .as_ref()
            .and_then(|l| l.q4_routing_graph_slots_used)
            .map(|f| unsafe { f(self.handle) })
            .unwrap_or(0)
    }
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        if let Some(rt) = &mut self.superintelligence {
            if !rt.handle.is_null() {
                unsafe { (rt.lib.si_destroy)(rt.handle) };
                rt.handle = std::ptr::null_mut();
            }
        }
        if let Some(rt) = &self.bonsai {
            if let Some(glib) = &rt.gpu_lib {
                if let Some(f) = glib.awzeal_cuda_lora_clear {
                    unsafe { f() };
                }
                if let Some(f) = glib.bz_audioproj_free {
                    unsafe { f() };
                }
                if let Some(f) = glib.bz_mmproj_free {
                    unsafe { f() };
                }
            }
            if let Some(f) = rt.bonsai.bz_lora_clear_all {
                unsafe { f() };
            }
        }
        if !self.handle.is_null() {
            if let Some(lib) = self.lib.as_ref() {
                if let Some(f) = lib.q4_spec_free {
                    unsafe { f(self.handle) };
                }
                if let Some(f) = lib.q4_df2_free {
                    unsafe { f(self.handle) };
                }
                if let Some(f) = lib.q4_mtp_free {
                    unsafe { f(self.handle) };
                }
                if let Some(f) = lib.q4_mmproj_free {
                    unsafe { f(self.handle) };
                }
                if let Some(f) = lib.q4_audioproj_free {
                    unsafe { f(self.handle) };
                }
                if let Some(f) = lib.q4_destroy_v2 {
                    unsafe { f(self.handle) };
                }
            }
            self.handle = std::ptr::null_mut();
        }
    }
}
