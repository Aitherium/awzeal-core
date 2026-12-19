//! High-level safe RAII `Qwen4Engine` wrapper over `AwzealLib`, `GgufFile`,
//! `Qwen4Tokenizer`, `PleHasher`, `PleTable`, DFlash2, MTP, PrefixKV, Spec, and mmproj.

use std::ffi::{c_float, c_int, c_longlong, c_ulonglong, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::error::{Result, ZealError};
use crate::ffi::{
    to_cstring, AwzealLib, EngineFeatures, MmProjDims, PkvEngineStats, PleCacheLib, SamDrafter,
    SpecEngineStats, DEFAULT_AWZEAL_LIB_PATH, DEFAULT_PLE_CACHE_LIB_PATH, Q4_MAX_BATCH,
    Q4_TOPK_DEFAULT, Q4_TOPK_MAX,
};
use crate::gguf::{GgufFile, SafeTensorsFile};
use crate::ple::{
    ple_row_bytes_for_ggml_type, ple_type_name, resolve_ple_dontneed_every, resolve_ple_profile,
    PleHasher, PleMode, PleTable, PleTableStats, GGML_TYPE_Q5_0,
};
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
            "fp16" | "16" => Ok(Self::Fp16),
            "tq2" | "2" | "" => Ok(Self::Tq2),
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
    /// Optional GGUF LoRA adapter paths to load onto GPU at startup (default scale 0.0).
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
            kv_quant: KvQuant::Tq2,
            vram_headroom_gib: 0.45,
            ple_mode: PleMode::Auto,
            ple_cache_mb: 384,
            ple_file_path: None,
            laptop_8gb: false,
            dflash2_path: None,
            dflash2_quant: 0,
            mtp_gguf_path: None,
            mmproj_path: None,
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
}

/// High-level Plane 1 GPU inference engine owning a live `Q4Engine` handle.
///
/// Designed to be owned exclusively by a dedicated OS scheduler thread (`Send`, lock-free CUDA launch),
/// while exposing `Arc<Qwen4Tokenizer>` for concurrent HTTP-thread tokenization.
pub struct Qwen4Engine {
    lib: Arc<AwzealLib>,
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
    n_experts: i32,
    exp_type: u32,
    gpu_weight_bytes: usize,
    graph_captured: bool,
    load_seconds: f64,
    dflash2_info: Option<DFlash2Info>,
    mtp_info: Option<MtpInfo>,
    mmproj_info: Option<MmProjInfo>,
    lora_adapters: Vec<crate::lora::LoraAdapterInfo>,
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
        if arch != "qwen4exp" && !is_dsv4 {
            return Err(ZealError::InvalidGguf(format!(
                "unsupported general.architecture {arch:?}; expected \"qwen4exp\", \"deepseek4\", or \"deepseek41\""
            )));
        }

        let tokenizer = Arc::new(Qwen4Tokenizer::from_gguf(&gguf)?);
        let ple_hasher = if is_dsv4 {
            PleHasher::empty()
        } else {
            PleHasher::from_gguf(&gguf)?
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
        if lib.q4_pkv_enabled.is_some() && cfg.pkv_reserve_entries > 0 {
            state_overhead =
                state_overhead.saturating_add(cfg.pkv_reserve_entries * 66_179_072);
        }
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
            lib,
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
            n_experts,
            exp_type,
            gpu_weight_bytes,
            graph_captured: false,
            load_seconds: 0.0,
            dflash2_info: None,
            mtp_info: None,
            mmproj_info: None,
            lora_adapters: Vec::new(),
        };

        // Load DFlash2 BEFORE CUDA graph capture so decode graphs include target hidden-state capture.
        if let Some(df2_path) = &cfg.dflash2_path {
            let info = engine.load_dflash2(df2_path, 248_077, true, cfg.dflash2_quant, None)?;
            engine.gpu_weight_bytes += info.weight_bytes;
        }

        let rc_graph = unsafe { (engine.lib.q4_capture_graph)(engine.handle) };
        engine.graph_captured = rc_graph == 0;

        if let Some(mtp_path) = &cfg.mtp_gguf_path {
            let info = engine.load_mtp(mtp_path, 0)?;
            engine.gpu_weight_bytes += info.weight_bytes;
        }
        if let Some(mm_path) = &cfg.mmproj_path {
            engine.attach_mmproj(mm_path)?;
        }
        for lora_path in &cfg.lora_paths {
            engine.load_lora_adapter(lora_path)?;
        }

        engine.load_seconds = t0.elapsed().as_secs_f64();
        Ok(engine)
    }

    // ------------------------------------------------------------------ Introspection

    pub fn lib(&self) -> &Arc<AwzealLib> {
        &self.lib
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

    pub fn features(&self) -> EngineFeatures {
        unsafe { self.lib.features_for_handle(self.handle, self.n_experts) }
    }

    pub fn vram_info(&self) -> (usize, usize) {
        self.lib.vram_info()
    }

    pub fn kv_stats(&self) -> (i32, i32) {
        let mut used: c_int = 0;
        let mut total: c_int = 0;
        unsafe {
            (self.lib.q4_get_kv_stats)(self.handle, &mut used, &mut total);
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
        unsafe {
            (self.lib.q4_slot_reset)(self.handle, slot as c_int);
        }
    }

    pub fn set_slot_rope_delta(&self, slot: i32, rope_delta: i32) {
        if let Some(f) = self.lib.q4_set_slot_rope_delta {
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
        let expected_ple = n_toks * self.ple_hasher.n_heads();
        if ple_rows_flat.len() < expected_ple {
            return Err(ZealError::InvalidArgument(format!(
                "ple_rows_flat len {} < expected {expected_ple}",
                ple_rows_flat.len()
            )));
        }
        let rc = unsafe {
            (self.lib.q4_prefill_chunk)(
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
        if rc < -50 {
            return Err(ZealError::KvPoolExhausted(rc));
        }
        Ok(rc)
    }

    /// Run one multimodal prefill chunk with optional external ViT+merger embeddings and 3D M-RoPE positions.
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
        let f = self
            .lib
            .q4_prefill_mm_chunk
            .ok_or(ZealError::MissingSymbol("q4_prefill_mm_chunk"))?;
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
        if rc < -50 {
            return Err(ZealError::KvPoolExhausted(rc));
        }
        Ok(rc)
    }

    /// Multi-slot continuous-batch decode returning greedy IDs and optional host logits `[B * 248320]`.
    pub fn batch_decode(
        &self,
        slots: &[i32],
        tok_ids: &[i32],
        positions: &[i32],
        ple_rows_flat: &[i32],
        out_greedy: &mut [i32],
        out_logits_opt: Option<&mut [f32]>,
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
            (self.lib.q4_batch_decode)(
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
        let rc = unsafe {
            (self.lib.q4_batch_decode_sampled)(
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

    /// On-GPU temperature + top-p sampling of the last prefill token's logits.
    pub fn sample_last_gpu(&self, temp: f32, top_p: f32, seed: u64) -> i32 {
        unsafe { (self.lib.q4_sample_last_gpu)(self.handle, temp, top_p, seed) }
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
        unsafe {
            (self.lib.q4_get_logits)(self.handle, out_logits.as_mut_ptr());
        }
        Ok(())
    }

    // ------------------------------------------------------------------ Prefix KV (`q4_pkv_*`)

    pub fn pkv_enabled(&self) -> bool {
        self.lib
            .q4_pkv_enabled
            .map(|f| unsafe { f(self.handle) != 0 })
            .unwrap_or(false)
    }

    /// True if the loaded `.so` supports LoRA-keyed Prefix-KV entries (`q4_pkv_{lookup,insert}_keyed`).
    pub fn pkv_lora_keyed_supported(&self) -> bool {
        self.pkv_enabled()
            && self.lib.q4_pkv_lookup_keyed.is_some()
            && self.lib.q4_pkv_insert_keyed.is_some()
    }

    /// Bitmask of lazily captured LoRA CUDA Graph buckets (`1 << bi` for B in `{1,2,4,8,16}`).
    pub fn lora_graph_ready_mask(&self) -> i32 {
        self.lib
            .q4_lora_graph_ready
            .map(|f| unsafe { f(self.handle) })
            .unwrap_or(0)
    }

    /// Lookup longest cached page-aligned prefix `<= max_p` (base model, `lora_key == 0`).
    pub fn pkv_lookup(&self, toks: &[i32], max_p: i32) -> Option<(i32, i32)> {
        self.pkv_lookup_keyed(toks, max_p, 0)
    }

    /// Lookup longest cached page-aligned prefix `<= max_p` matching `lora_key` (`0` = base).
    pub fn pkv_lookup_keyed(&self, toks: &[i32], max_p: i32, lora_key: u64) -> Option<(i32, i32)> {
        let n = (toks.len() as i32).min(max_p);
        if n <= 0 {
            return None;
        }
        let mut entry: c_int = -1;
        let p = if let Some(f_keyed) = self.lib.q4_pkv_lookup_keyed {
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
            let f = self.lib.q4_pkv_lookup?;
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
            .lib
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
        if p <= 0 || (p as usize) > toks.len() {
            return Err(ZealError::InvalidArgument(format!(
                "invalid pkv_insert p={p} for toks.len()={}",
                toks.len()
            )));
        }
        let rc = if let Some(f_keyed) = self.lib.q4_pkv_insert_keyed {
            unsafe { f_keyed(self.handle, slot as c_int, toks.as_ptr(), p as c_int, lora_key) }
        } else if lora_key == 0 {
            let f = self
                .lib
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
            .lib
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
            .lib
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
        self.lib.q4_pkv_export_entry_size.is_some()
            && self.lib.q4_pkv_export_entry.is_some()
            && self.lib.q4_pkv_import_entry.is_some()
    }

    pub fn pkv_export_entry(&self, entry: i32) -> Result<Vec<u8>> {
        let f_sz = self
            .lib
            .q4_pkv_export_entry_size
            .ok_or(ZealError::MissingSymbol("q4_pkv_export_entry_size"))?;
        let f_exp = self
            .lib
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
            .lib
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
        if let Some(f) = self.lib.q4_pkv_stats {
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
            .lib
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
        if let Some(f) = self.lib.q4_spec_free {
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
            .lib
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
            .lib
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
        if let Some(f) = self.lib.q4_spec_stats {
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
        self.lib.create_sam(max_ctx_hint)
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
        let f_init = self
            .lib
            .q4_df2_init
            .ok_or(ZealError::MissingSymbol("q4_df2_init"))?;
        let f_load = self
            .lib
            .q4_df2_load_tensor
            .ok_or(ZealError::MissingSymbol("q4_df2_load_tensor"))?;
        let f_fin = self
            .lib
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
            if let Some(f_cap) = self.lib.q4_df2_set_cap_layers {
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

        let weight_bytes = self
            .lib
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
        self.lib
            .q4_df2_is_ready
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
            .lib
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
        let f_init = self
            .lib
            .q4_mtp_init
            .ok_or(ZealError::MissingSymbol("q4_mtp_init"))?;
        let f_load = self
            .lib
            .q4_mtp_load_tensor
            .ok_or(ZealError::MissingSymbol("q4_mtp_load_tensor"))?;
        let f_ready = self
            .lib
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
        let weight_bytes = self
            .lib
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
        self.lib
            .q4_mtp_is_ready
            .map(|f| unsafe { f(self.handle) == 1 })
            .unwrap_or(false)
    }

    // ------------------------------------------------------------------ Vision (`q4_mmproj_*`)

    pub fn attach_mmproj(&mut self, mmproj_path: impl AsRef<Path>) -> Result<MmProjInfo> {
        let f_load = self
            .lib
            .q4_mmproj_load
            .ok_or(ZealError::MissingSymbol("q4_mmproj_load"))?;
        let cpath = to_cstring(
            mmproj_path
                .as_ref()
                .to_str()
                .ok_or_else(|| ZealError::InvalidArgument("non-UTF-8 mmproj path".into()))?,
        )?;
        let rc = unsafe { f_load(self.handle, cpath.as_ptr()) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "q4_mmproj_load",
                rc: rc as i64,
            });
        }
        let mut dims = MmProjDims::default();
        if let Some(f_dims) = self.lib.q4_mmproj_dims {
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
        let vram_bytes = self
            .lib
            .q4_mmproj_vram_bytes
            .map(|f| unsafe { f(self.handle) })
            .unwrap_or(0);
        let info = MmProjInfo {
            path: mmproj_path.as_ref().to_path_buf(),
            vram_bytes,
            dims,
        };
        self.mmproj_info = Some(info.clone());
        Ok(info)
    }

    pub fn mmproj_ready(&self) -> bool {
        self.lib
            .q4_mmproj_ready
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
        let f_enc = self
            .lib
            .q4_mmproj_encode_rgb
            .ok_or(ZealError::MissingSymbol("q4_mmproj_encode_rgb"))?;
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
        let n_vis = unsafe {
            f_enc(
                self.handle,
                rgb_chw.as_ptr(),
                width as c_int,
                height as c_int,
                out_embd.as_mut_ptr(),
                &mut nx,
                &mut ny,
            )
        };
        if n_vis as usize != n_vis_exp {
            return Err(ZealError::FfiCallFailed {
                func: "q4_mmproj_encode_rgb",
                rc: n_vis as i64,
            });
        }
        Ok((out_embd, nx, ny))
    }

    // ------------------------------------------------------------------ Per-Request LoRA

    pub fn lora_supported(&self) -> bool {
        self.lib.q4_lora_register.is_some()
            && self.lib.q4_lora_set_tensor.is_some()
            && self.lib.q4_lora_set_slot_scale.is_some()
            && self.lib.q4_lora_clear_slot.is_some()
    }

    pub fn lora_adapters(&self) -> &[crate::lora::LoraAdapterInfo] {
        &self.lora_adapters
    }

    /// Load a GGUF v2/v3 LoRA adapter onto GPU via `q4_lora_register` + `q4_lora_set_tensor`.
    pub fn load_lora_adapter(
        &mut self,
        path: impl AsRef<Path>,
    ) -> Result<crate::lora::LoraAdapterInfo> {
        let f_reg = self
            .lib
            .q4_lora_register
            .ok_or(ZealError::MissingSymbol("q4_lora_register"))?;
        let f_set = self
            .lib
            .q4_lora_set_tensor
            .ok_or(ZealError::MissingSymbol("q4_lora_set_tensor"))?;
        let aid = self.lora_adapters.len();
        if aid >= crate::lora::Q4_LORA_MAX_ADAPTERS {
            return Err(ZealError::InvalidArgument(format!(
                "maximum LoRA adapters ({}) exceeded",
                crate::lora::Q4_LORA_MAX_ADAPTERS
            )));
        }
        let adapter = crate::lora::load_lora_gguf(path.as_ref())?;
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
        self.lora_adapters.push(info.clone());
        Ok(info)
    }

    pub fn lora_clear_slot(&mut self, slot: i32) -> Result<()> {
        let Some(f_clear) = self.lib.q4_lora_clear_slot else {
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
        let Some(f_scale) = self.lib.q4_lora_set_slot_scale else {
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
        self.lib.q4_set_moe_routing.is_some()
    }

    /// Set active per-call MoE routing `(top_k, eq4_rescale)` on the live CUDA engine.
    /// `top_k` must be in `1..=min(Q4_TOPK_MAX, n_experts)`.
    pub fn set_moe_routing(&mut self, top_k: i32, eq4_rescale: bool) -> Result<()> {
        let Some(f_set) = self.lib.q4_set_moe_routing else {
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
        if let Some(f_get) = self.lib.q4_get_moe_routing {
            let mut tk: c_int = Q4_TOPK_DEFAULT;
            let mut eq4: c_int = 0;
            if unsafe { f_get(self.handle, &mut tk, &mut eq4) } == 0 {
                return (tk, eq4 != 0);
            }
        }
        self.default_moe_routing()
    }

    /// Query the env-initialized default MoE routing `(top_k, eq4_rescale)` on the live engine.
    pub fn default_moe_routing(&self) -> (i32, bool) {
        if let Some(f_def) = self.lib.q4_get_default_moe_routing {
            let mut tk: c_int = Q4_TOPK_DEFAULT;
            let mut eq4: c_int = 0;
            if unsafe { f_def(self.handle, &mut tk, &mut eq4) } == 0 {
                return (tk, eq4 != 0);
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
        let Some(f_rst) = self.lib.q4_reset_moe_routing else {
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
        self.lib
            .q4_routing_graph_slots_used
            .map(|f| unsafe { f(self.handle) })
            .unwrap_or(0)
    }
}

impl Drop for Qwen4Engine {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            if let Some(f) = self.lib.q4_spec_free {
                unsafe { f(self.handle) };
            }
            if let Some(f) = self.lib.q4_df2_free {
                unsafe { f(self.handle) };
            }
            if let Some(f) = self.lib.q4_mtp_free {
                unsafe { f(self.handle) };
            }
            if let Some(f) = self.lib.q4_mmproj_free {
                unsafe { f(self.handle) };
            }
            if let Some(f) = self.lib.q4_destroy_v2 {
                unsafe { f(self.handle) };
            }
            self.handle = std::ptr::null_mut();
        }
    }
}
