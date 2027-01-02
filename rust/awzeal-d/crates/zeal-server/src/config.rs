//! CLI configuration matching `aither-awzeal-35b.service` and `awzeal_qwen4_v2_serve.py`.

use clap::{Parser, ValueEnum};
use std::env;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum KvQuant {
    #[value(name = "tq2")]
    Tq2,
    #[value(name = "tq3")]
    Tq3,
    #[value(name = "k16v3")]
    K16v3,
    #[value(name = "fp16")]
    Fp16,
}

impl KvQuant {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Tq2 => "tq2",
            Self::Tq3 => "tq3",
            Self::K16v3 => "k16v3",
            Self::Fp16 => "fp16",
        }
    }

    pub fn as_c_int(self) -> i32 {
        match self {
            Self::Fp16 => 0,
            Self::Tq2 => 1,
            Self::Tq3 => 2,
            Self::K16v3 => 3,
        }
    }

    pub fn page_bytes(self) -> usize {
        match self {
            Self::Fp16 => 1320 * 1024,
            Self::Tq2 => 205 * 1024,
            Self::Tq3 => 320 * 1024,
            Self::K16v3 => 820 * 1024,
        }
    }

    pub fn kv_format_pair(self) -> (&'static str, &'static str) {
        match self {
            Self::Fp16 => ("fp16", "fp16"),
            Self::Tq2 => ("tq2-1.58b", "tq2-1.58b"),
            Self::Tq3 => ("tq3-3b", "tq3-3b"),
            Self::K16v3 => ("fp16-exact", "tq3-3b"),
        }
    }

    pub fn from_env_default() -> Self {
        match env::var("AWZEAL_KV_BITS")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "2" | "tq2" => Self::Tq2,
            "3" | "tq3" => Self::Tq3,
            "k16v3" => Self::K16v3,
            _ => Self::Fp16,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub enum PleMode {
    #[value(name = "auto")]
    Auto,
    #[value(name = "ram")]
    Ram,
    #[value(name = "ssd-lru")]
    SsdLru,
    #[value(name = "mmap")]
    Mmap,
}

impl PleMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Ram => "ram",
            Self::SsdLru => "ssd-lru",
            Self::Mmap => "mmap",
        }
    }
}

#[derive(Debug, Clone, Parser)]
#[command(
    name = "awzeal-d",
    version,
    about = "AitherOS native Rust Plane 1 continuous-batching inference daemon"
)]
pub struct Cli {
    /// Path to GGUF model file
    #[arg(long, default_value = "/models/Qwen4-35B-A3B-PTQ1_0-MoTE.gguf")]
    pub gguf: String,

    /// Optional GGUF vision projector path
    #[arg(long, env = "AWZEAL_MMPROJ", default_value = "")]
    pub mmproj: String,

    /// Optional GGUF audio projector path (`*.audioproj.gguf`)
    #[arg(long = "audio-proj", env = "AWZEAL_AUDIO_PROJ", default_value = "")]
    pub audio_proj: String,

    /// Optional Whisper encoder GGUF path (`--whisper-gguf`)
    #[arg(long = "whisper-gguf", env = "AWZEAL_WHISPER_GGUF", default_value = "")]
    pub whisper_gguf: String,

    /// Optional GGUF LoRA adapter path(s) loaded onto GPU at startup (repeatable; default scale 1.0)
    #[arg(long = "lora")]
    pub lora: Vec<String>,

    /// Path to libawzeal_qwen4_v2.so shared library
    #[arg(long, env = "AWZEAL_QWEN4_LIB", default_value = "/opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so")]
    pub lib: String,

    /// Primary served model ID
    #[arg(long = "model-id", default_value = "aitherzeal-35b")]
    pub model_id: String,

    /// Comma-separated model aliases advertised on /v1/models
    #[arg(long = "extra-aliases", default_value = "")]
    pub extra_aliases: String,

    /// HTTP listen address (defaults to loopback 127.0.0.1; non-loopback binds require an API token unless --allow-unauthenticated is set)
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,

    /// HTTP listen port
    #[arg(long, default_value_t = 8126)]
    pub port: u16,

    /// Maximum sequence context length
    #[arg(long = "max-ctx", default_value_t = 131072)]
    pub max_ctx: usize,

    /// Total concurrent KV slots
    #[arg(long = "n-slots", alias = "slots", default_value_t = 4)]
    pub n_slots: usize,

    /// Maximum physical 64-token KV pages (0 = auto-size from free VRAM)
    #[arg(long = "max-pages", default_value_t = 0)]
    pub max_pages: usize,

    /// KV cache quantization format (default: fp16 exact for full answer/tool-call accuracy; opt-in tq2 for low-VRAM mode)
    #[arg(long = "kv-quant", alias = "kv-cache", value_enum)]
    pub kv_quant: Option<KvQuant>,

    /// VRAM headroom in GiB kept free during KV auto-sizing
    #[arg(long = "vram-headroom-gib", default_value_t = 0.45)]
    pub vram_headroom_gib: f64,

    /// Disable DDR5 RAM PLE preload (use mmap instead)
    #[arg(long = "no-ple-ram", default_value_t = false)]
    pub no_ple_ram: bool,

    /// PLE residency mode
    #[arg(long = "ple-mode", env = "AWZEAL_PLE_MODE", value_enum, default_value = "auto")]
    pub ple_mode: PleMode,

    /// Fixed RAM budget in MiB for --ple-mode ssd-lru
    #[arg(long = "ple-cache-mb", env = "AWZEAL_PLE_CACHE_MB", default_value_t = 384)]
    pub ple_cache_mb: usize,

    /// Optional L2 3FS-compatible Chunk KV tier directory (or native hf3fs mount)
    #[arg(long = "kv-3fs-dir", env = "AWZEAL_3FS_KV_DIR", default_value = "")]
    pub kv_3fs_dir: String,

    /// L2 3FS-KV slab capacity in MiB
    #[arg(long = "kv-3fs-max-mb", env = "AWZEAL_3FS_KV_MAX_MB", default_value_t = 4096)]
    pub kv_3fs_max_mb: usize,

    /// Minimum prefix length in tokens eligible to spill into L2 3FS-KV (avoids NVMe churn on short prompts)
    #[arg(long = "kv-3fs-min-tokens", env = "AWZEAL_3FS_MIN_TOKENS", default_value_t = 2048)]
    pub kv_3fs_min_tokens: usize,

    /// Minimum sightings before spilling an eligible prefix to L2 3FS-KV (1 = immediate, 2 = repeat-only)
    #[arg(long = "kv-3fs-admission-hits", env = "AWZEAL_3FS_ADMISSION_HITS", default_value_t = 1)]
    pub kv_3fs_admission_hits: u32,

    /// Optional external GGUF file holding per_layer_token_embd.weight (e.g. BF16 or Q8_0 engram sidecar)
    #[arg(long = "ple-file", alias = "ple", env = "AWZEAL_PLE_FILE", default_value = "")]
    pub ple_file: String,

    /// 8 GB VRAM / 16 GB RAM laptop preset
    #[arg(long = "laptop-8gb", default_value_t = false)]
    pub laptop_8gb: bool,

    /// Optional .mtp.gguf draft head path
    #[arg(long = "mtp-gguf", env = "AWZEAL_MTP_GGUF", default_value = "")]
    pub mtp_gguf: String,

    /// Optional RadixArk DFlash2 safetensors path
    #[arg(long = "dflash2-path", env = "AWZEAL_DFLASH2_PATH", default_value = "")]
    pub dflash2_path: String,

    /// DFlash2 weight precision: 0=BF16, 1=Q8_0
    #[arg(long = "dflash2-quant", env = "AWZEAL_DFLASH2_QUANT", default_value_t = 0)]
    pub dflash2_quant: i32,

    /// Max prompt tokens per prefill chunk when idle or interactive
    #[arg(long = "prefill-chunk", env = "AWZEAL_PREFILL_CHUNK", default_value_t = 128)]
    pub prefill_chunk: usize,

    /// Max background prompt tokens per prefill chunk while streams decode
    #[arg(long = "prefill-chunk-busy", env = "AWZEAL_PREFILL_CHUNK_BUSY", default_value_t = 32)]
    pub prefill_chunk_busy: usize,

    /// Slots reserved exclusively for critical/interactive/user priority requests
    #[arg(long = "interactive-slots", env = "AWZEAL_INTERACTIVE_SLOTS", default_value_t = 1)]
    pub interactive_slots: usize,

    /// GPU-time share of background prefill while background streams decode
    #[arg(long = "bg-prefill-share", env = "AWZEAL_BG_PREFILL_SHARE", default_value_t = 0.5)]
    pub bg_prefill_share: f64,

    /// GPU-time share of background prefill while interactive streams decode
    #[arg(long = "bg-prefill-share-interactive", env = "AWZEAL_BG_PREFILL_SHARE_INTERACTIVE", default_value_t = 0.2)]
    pub bg_prefill_share_interactive: f64,

    /// Shortest-remaining-first aging: tokens of priority credit per second waited
    #[arg(long = "prefill-aging-tps", env = "AWZEAL_PREFILL_AGING_TPS", default_value_t = 64.0)]
    pub prefill_aging_tps: f64,

    /// Run with an in-process mock inference engine (zero GPU allocation, for HTTP/SSE/scheduler testing)
    #[arg(long = "mock-engine", default_value_t = false)]
    pub mock_engine: bool,

    /// Per-decode-step simulated latency in ms (only used with --mock-engine)
    #[arg(long = "mock-step-delay-ms", default_value_t = 2)]
    pub mock_step_delay_ms: u64,

    /// Per-prefill-chunk simulated latency in ms (only used with --mock-engine)
    #[arg(long = "mock-prefill-delay-ms", default_value_t = 2)]
    pub mock_prefill_delay_ms: u64,

    /// Disable NVML GPU polling
    #[arg(long = "disable-nvml", default_value_t = false)]
    pub disable_nvml: bool,

    /// NVML GPU device index
    #[arg(long = "nvml-device", default_value_t = 0)]
    pub nvml_device: u32,

    /// Internal isolated NVML sidecar mode (used automatically on WSL2 to avoid /dev/dxg deadlocks)
    #[arg(long = "nvml-helper", hide = true, default_value_t = false)]
    pub nvml_helper: bool,

    /// NVML poll interval in seconds
    #[arg(long = "nvml-interval-s", hide = true, default_value_t = 3.0)]
    pub nvml_interval_s: f64,

    /// Optional AWWM v1 TensorRT world-model .plan bundle (embedded native Plane 1 world model)
    #[arg(long = "wm-plan", env = "AWZEAL_WM_PLAN", default_value = "")]
    pub wm_plan: String,

    /// Path to libawzeal_worldmodel.so shared library
    #[arg(long = "wm-lib", env = "AWZEAL_WM_LIB", default_value = "/opt/awzeal/out-bonsai/libawzeal_worldmodel.so")]
    pub wm_lib: String,

    /// Optional directory containing TensorRT shared libraries (libnvinfer.so.10)
    #[arg(long = "wm-trt-lib-dir", env = "AWZEAL_TRT_LIB_DIR", default_value = "/opt/awzeal/trtlibs/tensorrt_libs")]
    pub wm_trt_lib_dir: String,

    /// CUDA device index for embedded world model
    #[arg(long = "wm-device", env = "AWZEAL_WM_DEVICE", default_value_t = 0)]
    pub wm_device: i32,

    /// Release world-model VRAM immediately after each rollout (0 MiB idle VRAM)
    #[arg(long = "wm-on-demand", env = "AWZEAL_WM_ON_DEMAND", default_value_t = false)]
    pub wm_on_demand: bool,

    /// Optional Anima Stillness (*.anima-stillness.gguf) Level 2 recurrent-depth bridge + JEPA halting sidecar
    #[arg(long = "stillness", env = "AWZEAL_STILLNESS", default_value = "")]
    pub stillness: String,

    /// Path to libawzeal_stillness.so (or libawzeal_stillness_cpu.so) shared library
    #[arg(long = "stillness-lib", env = "AWZEAL_STILLNESS_LIB", default_value = "")]
    pub stillness_lib: String,

    /// Maximum adaptive latent recurrent loops K for Anima Stillness (overrides sidecar default)
    #[arg(long = "stillness-max-k", env = "AWZEAL_STILLNESS_MAX_K")]
    pub stillness_max_k: Option<usize>,

    /// Correctness probability halting threshold tau in [0, 1] for Anima Stillness
    #[arg(long = "stillness-halt-threshold", env = "AWZEAL_STILLNESS_HALT_THRESHOLD")]
    pub stillness_halt_threshold: Option<f64>,

    /// Optional Tier-1 Reflex Vision BlazeGaze weights (`blazegaze.awrv`); empty auto-loads `~/.local/share/awxr/models/blazegaze.awrv` if present (`off` disables)
    #[arg(long = "reflex-vision-model", env = "AWZEAL_REFLEX_VISION_MODEL", default_value = "")]
    pub reflex_vision_model: String,

    /// Optional persisted user few-shot gaze adaptation head (`blazegaze_user_head.awrv`)
    #[arg(long = "reflex-vision-head", env = "AWZEAL_REFLEX_VISION_HEAD", default_value = "")]
    pub reflex_vision_head: String,

    /// Optional comma-separated bearer/API token(s) enforced uniformly across all `/v1/*` routes
    #[arg(long = "api-token", env = "AWZEAL_API_TOKEN", default_value = "")]
    pub api_token: String,

    /// Explicitly permit unauthenticated binding on non-loopback interfaces (unsafe; defaults to false)
    #[arg(long = "allow-unauthenticated", env = "AWZEAL_ALLOW_UNAUTHENTICATED", default_value_t = false)]
    pub allow_unauthenticated: bool,

    /// Optional PEM server certificate chain path to enable native rustls TLS
    #[arg(long = "tls-cert", env = "AWZEAL_TLS_CERT", default_value = "")]
    pub tls_cert: String,

    /// Optional PEM private key path to enable native rustls TLS (required when --tls-cert is set)
    #[arg(long = "tls-key", env = "AWZEAL_TLS_KEY", default_value = "")]
    pub tls_key: String,

    /// Optional PEM CA bundle path to require client-certificate mTLS on TLS connections
    #[arg(long = "tls-ca", env = "AWZEAL_TLS_CA", default_value = "")]
    pub tls_ca: String,
}

/// True when `host` resolves strictly to loopback (`127.0.0.0/8`, `::1`, `localhost`).
pub fn is_loopback_host(host: &str) -> bool {
    let h = host.trim().trim_start_matches('[').trim_end_matches(']');
    if h.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if let Ok(ip) = h.parse::<std::net::IpAddr>() {
        return ip.is_loopback();
    }
    false
}

/// Enforce fail-closed startup when binding a non-loopback interface with zero configured auth tokens.
pub fn validate_bind_security(
    host: &str,
    has_tokens: bool,
    allow_unauthenticated: bool,
) -> Result<(), String> {
    if is_loopback_host(host) || has_tokens || allow_unauthenticated {
        return Ok(());
    }
    Err(format!(
        "refusing unauthenticated non-loopback bind on '{host}': set AWZEAL_API_TOKEN / AWZEAL_ADMIN_TOKEN / --api-token, bind --host 127.0.0.1, or pass --allow-unauthenticated explicitly"
    ))
}

#[derive(Debug, Clone)]
pub struct SpecConfig {
    pub enabled: bool,
    pub drafter: String,
    pub k: usize,
    pub min_ngram: usize,
    pub max_ngram: usize,
    pub max_batch: usize,
    pub idioms: bool,
}

impl SpecConfig {
    pub fn from_env() -> Self {
        let enabled = env::var("AWZEAL_SPEC").unwrap_or_else(|_| "1".into()).trim() != "0";
        let drafter = env::var("AWZEAL_SPEC_DRAFTER")
            .unwrap_or_else(|_| "sam".into())
            .trim()
            .to_lowercase();
        let default_k: usize = if drafter == "dflash2_copy" {
            16
        } else if matches!(drafter.as_str(), "dflash2" | "dflash2_dcut") {
            8
        } else {
            7
        };
        let k = env::var("AWZEAL_SPEC_K")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(default_k)
            .clamp(2, 16);
        let min_ngram = env::var("AWZEAL_SPEC_MIN_NGRAM")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(2)
            .max(1);
        let max_ngram = env::var("AWZEAL_SPEC_MAX_NGRAM")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4)
            .max(min_ngram);
        let max_batch = env::var("AWZEAL_SPEC_MAX_BATCH")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(1)
            .max(1);
        let idioms = env::var("AWZEAL_SPEC_IDIOMS").unwrap_or_else(|_| "1".into()).trim() != "0";
        Self {
            enabled,
            drafter,
            k,
            min_ngram,
            max_ngram,
            max_batch,
            idioms,
        }
    }
}

#[derive(Debug, Clone)]
pub struct PkvConfig {
    pub enabled: bool,
    pub max_entries: usize,
    pub min_tokens: usize,
}

impl PkvConfig {
    pub fn from_env() -> Self {
        let enabled = env::var("AWZEAL_PREFIX_KV").unwrap_or_else(|_| "1".into()).trim() != "0";
        let max_entries = env::var("AWZEAL_PKV_MAX_ENTRIES")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(4);
        let min_tokens = env::var("AWZEAL_PKV_MIN_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(256)
            .max(64);
        Self {
            enabled,
            max_entries,
            min_tokens,
        }
    }
}

impl Cli {
    pub fn resolved_kv_quant(&self) -> KvQuant {
        self.kv_quant.unwrap_or_else(KvQuant::from_env_default)
    }

    pub fn kv_quant_explicit(&self) -> bool {
        self.kv_quant.is_some() || env::var_os("AWZEAL_KV_BITS").is_some()
    }

    pub fn parsed_extra_aliases(&self) -> Vec<String> {
        self.extra_aliases
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty() && s != &self.model_id)
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cli_matches_systemd_aither_awzeal_35b_unit() {
        let args = [
            "awzeal-d",
            "--host",
            "0.0.0.0",
            "--port",
            "8126",
            "--max-ctx",
            "131072",
            "--n-slots",
            "8",
            "--interactive-slots",
            "2",
            "--max-pages",
            "2048",
            "--kv-quant",
            "tq2",
            "--model-id",
            "aitherzeal-35b",
            "--extra-aliases",
            "aitherzeal-35b-v2,aitherzeal-35b-v2-256e,aitherzeal-35b-5090,qwen4-35b-a3b-ptq1-mote,aither-zeal-35b",
            "--gguf",
            "/models/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf",
            "--lib",
            "/opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so",
        ];
        let cli = Cli::try_parse_from(args).expect("systemd CLI args must parse cleanly");
        assert_eq!(cli.host, "0.0.0.0");
        assert_eq!(cli.port, 8126);
        assert_eq!(cli.max_ctx, 131072);
        assert_eq!(cli.n_slots, 8);
        assert_eq!(cli.interactive_slots, 2);
        assert_eq!(cli.max_pages, 2048);
        assert_eq!(cli.resolved_kv_quant(), KvQuant::Tq2);
        assert_eq!(cli.model_id, "aitherzeal-35b");
        assert_eq!(cli.parsed_extra_aliases().len(), 5);
        assert_eq!(cli.gguf, "/models/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf");
        assert_eq!(cli.lib, "/opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so");
        assert!(!cli.mock_engine);
    }

    #[test]
    fn cli_accepts_kv_cache_alias_and_mock_engine() {
        let cli = Cli::try_parse_from([
            "awzeal-d",
            "--mock-engine",
            "--kv-cache",
            "k16v3",
            "--slots",
            "6",
            "--interactive-slots",
            "2",
        ])
        .expect("alias args must parse");
        assert!(cli.mock_engine);
        assert_eq!(cli.resolved_kv_quant(), KvQuant::K16v3);
        assert_eq!(cli.n_slots, 6);
        assert_eq!(cli.interactive_slots, 2);
    }

    #[test]
    fn cli_accepts_worldmodel_flags() {
        let cli = Cli::try_parse_from([
            "awzeal-d",
            "--mock-engine",
            "--wm-plan",
            "/opt/awzeal/out-bonsai/wm-jepa-sm120.plan",
            "--wm-lib",
            "/opt/awzeal/out-bonsai/libawzeal_worldmodel.so",
            "--wm-device",
            "0",
            "--wm-on-demand",
        ])
        .expect("--wm-* args must parse");
        assert_eq!(cli.wm_plan, "/opt/awzeal/out-bonsai/wm-jepa-sm120.plan");
        assert_eq!(cli.wm_lib, "/opt/awzeal/out-bonsai/libawzeal_worldmodel.so");
        assert_eq!(cli.wm_device, 0);
        assert!(cli.wm_on_demand);
    }

    #[test]
    fn cli_accepts_repeatable_lora_flags() {
        let cli = Cli::try_parse_from([
            "awzeal-d",
            "--mock-engine",
            "--lora",
            "/models/lora-a.gguf",
            "--lora",
            "/models/lora-b.gguf",
        ])
        .expect("--lora args must parse");
        assert_eq!(
            cli.lora,
            vec![
                "/models/lora-a.gguf".to_string(),
                "/models/lora-b.gguf".to_string()
            ]
        );
    }

    #[test]
    fn cli_parses_gkd_sidecar_flags_cleanly() {
        let cli = Cli::try_parse_from([
            "awzeal-d",
            "--host",
            "127.0.0.1",
            "--port",
            "8126",
            "--gguf",
            "/tmp/pre_gkd_student.gguf",
            "--lib",
            "/tmp/libawzeal_qwen4_v2.so",
            "--model-id",
            "aitherzeal-35b",
            "--max-ctx",
            "16384",
            "--n-slots",
            "2",
            "--interactive-slots",
            "1",
            "--kv-quant",
            "tq2",
            "--ple-mode",
            "mmap",
            "--disable-nvml",
        ])
        .expect("GKD sidecar CLI flags must parse cleanly");
        assert_eq!(cli.host, "127.0.0.1");
        assert_eq!(cli.port, 8126);
        assert_eq!(cli.gguf, "/tmp/pre_gkd_student.gguf");
        assert_eq!(cli.lib, "/tmp/libawzeal_qwen4_v2.so");
        assert_eq!(cli.model_id, "aitherzeal-35b");
        assert_eq!(cli.max_ctx, 16384);
        assert_eq!(cli.n_slots, 2);
        assert_eq!(cli.interactive_slots, 1);
        assert_eq!(cli.resolved_kv_quant(), KvQuant::Tq2);
        assert_eq!(cli.ple_mode, PleMode::Mmap);
        assert!(cli.disable_nvml);
    }

    #[test]
    fn cli_accepts_3fs_kv_tier_flags() {
        let cli = Cli::try_parse_from([
            "awzeal-d",
            "--mock-engine",
            "--kv-3fs-dir",
            "/var/lib/aither/3fs-kv",
            "--kv-3fs-max-mb",
            "8192",
        ])
        .expect("--kv-3fs-* args must parse");
        assert_eq!(cli.kv_3fs_dir, "/var/lib/aither/3fs-kv");
        assert_eq!(cli.kv_3fs_max_mb, 8192);
    }

    #[test]
    fn cli_accepts_stillness_flags() {
        let cli = Cli::try_parse_from([
            "awzeal-d",
            "--mock-engine",
            "--stillness",
            "/models/recurrent_bridge_wm.anima-stillness.gguf",
            "--stillness-max-k",
            "3",
            "--stillness-halt-threshold",
            "0.72",
        ])
        .expect("--stillness* args must parse");
        assert_eq!(cli.stillness, "/models/recurrent_bridge_wm.anima-stillness.gguf");
        assert_eq!(cli.stillness_max_k, Some(3));
        assert_eq!(cli.stillness_halt_threshold, Some(0.72));
    }
}
