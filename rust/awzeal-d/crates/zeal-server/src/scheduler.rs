//! Dedicated OS-thread continuous-batching GPU scheduler.
//!
//! Architecture:
//! - Exclusively owns the `InferenceBackend` on a dedicated `std::thread` (`awzeal-gpu-sched`).
//! - Zero Tokio/async locks are EVER held across CUDA launches.
//! - Async HTTP handlers submit requests via a lightweight Mutex+Condvar inbox (sub-microsecond
//!   lock hold), cancel via `Arc<AtomicBool>`, and receive streamed deltas over bounded
//!   `tokio::sync::mpsc::Sender<StreamEvent>` (`try_send` — GPU thread never stalls on slow sockets!).
//! - Implements:
//!   * Priority admission (`critical`/`interactive`/`user` reserved slots + prefill-0 reclamation)
//!   * Prefix KV cache lookup/restore/insert + in-flight leader/follower dedupe
//!   * Deficit round-robin chunked prefill with interactive preemption & shortest-remaining-first aging
//!   * DFlash2 + SAM speculative decoding (`q4_df2_*`, `q4_spec_*`, `q4_sam_*`)
//!   * Automatic GPU sampling (`q4_batch_decode_sampled`) vs fast Rust host sampling ONLY when needed
//!   * Non-blocking snapshot cache (`Arc<RwLock<SchedulerSnapshot>>`) for `/health`, `/slots`, `/v1/plane/status`.

use crate::backend::{
    EngineInfo, InferenceBackend, MoeRoutingConfig, PromptTokenizer, SamplingParams,
};
use crate::config::{PkvConfig, SpecConfig};
use crate::flux::{FluxEventBus, RollingPerfTracker, UsageLedger};
use crate::loop_steer::{
    LoopSteerConfig, LoopSteerGlobalStats, LoopSteerState, LoopSteerSummary, LoopSteerTokens,
    append_harvest_record,
};
use crate::lora_manager::{
    LoraHotloadConfig, LoraLoadRequest, LoraLoadResponse, LoraRegistry, LoraSlotRecord,
    LoraUnloadResponse, contains_control_chars, default_adapter_name, validate_lora_path,
    verify_awseal_dir,
};
use crate::train_plane::TrainPlaneCoordinator;
use crate::prefix_kv::{
    L2PollOutcome, PrefillView, PrefixKvPolicy, PrefixKvReqState, compute_pkv_key,
    resolve_anchor_token_ids_from_env,
};
use crate::priority::{PRIORITY_LABELS, PrioritySpec};
use crate::audio::AudioPrefillData;
use crate::speculative::{DCutController, ReqDrafter, RustNgramDrafter, SpecStats};
use crate::vision::VisionPrefillData;
use http::StatusCode;
use parking_lot::{Condvar, Mutex, RwLock};
use serde::Serialize;
use serde_json::{Value, json};
use std::cmp::Ordering as CmpOrdering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};
use tokio::sync::{mpsc, oneshot};
use uuid::Uuid;
use zeal_ffi::IncrementalUtf8Decoder;

const MAX_BATCH: usize = 16;
const CHANNEL_CAP: usize = 512;

#[derive(Debug, Clone)]
pub struct SchedulerConfig {
    pub model_id: String,
    pub extra_aliases: Vec<String>,
    pub prefill_chunk: usize,
    pub prefill_chunk_busy: usize,
    pub interactive_slots: usize,
    pub bg_prefill_share: f64,
    pub bg_prefill_share_interactive: f64,
    pub prefill_aging_tps: f64,
    pub spec: SpecConfig,
    pub pkv: PkvConfig,
    pub loop_steer: LoopSteerConfig,
}

#[derive(Debug, Clone)]
pub struct DoneStats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prefill_ms: f64,
    pub decode_ms: f64,
    pub decode_tps: f64,
    pub ttft_ms: f64,
    pub finish_reason: String,
    pub text: String,
    pub loop_steer: LoopSteerSummary,
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Delta(String),
    Error(String),
    Done(DoneStats),
}

pub struct SubmitParams {
    pub prompt_ids: Vec<i32>,
    pub max_new_tokens: usize,
    pub sampling: SamplingParams,
    pub stop_strs: Vec<String>,
    pub priority: PrioritySpec,
    pub vision: Option<VisionPrefillData>,
    pub audio: Option<AudioPrefillData>,
    pub lora_scales: Vec<(usize, f32)>,
    pub moe_routing: MoeRoutingConfig,
    pub enable_thinking: bool,
    pub loop_steer_enabled: bool,
    pub pkv_max_snap_pos: Option<usize>,
}

pub struct RequestHandle {
    pub req_id: String,
    pub rx: mpsc::Receiver<StreamEvent>,
    pub cancelled: Arc<AtomicBool>,
}

impl RequestHandle {
    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct SlotInfo {
    pub id: usize,
    pub is_processing: bool,
    pub pos: usize,
    pub n_ctx: usize,
    pub state: String,
    pub priority: Option<u8>,
    pub priority_label: Option<String>,
    pub is_interactive: bool,
    pub is_reserved_slot: bool,
    pub n_prompt: usize,
    pub req_id: Option<String>,
    pub source: Option<String>,
    pub age_s: f64,
    pub moe_top_k: Option<i32>,
    pub moe_eq4_rescale: Option<bool>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SchedulerCounters {
    pub prefill_chunks: u64,
    pub prefill_tokens: u64,
    pub prefill_gpu_s: f64,
    pub decode_steps: u64,
    pub decode_gpu_s: f64,
    pub slot_reclaims: u64,
    pub preempted_bg_prefills: u64,
    pub cancelled_pending: u64,
    pub cancelled_prefill: u64,
    pub cancelled_decode: u64,
    pub max_tick_gpu_s: f64,
    pub requests_admitted: u64,
    pub requests_served: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct PrefillEntrySnapshot {
    pub slot: usize,
    pub priority: u8,
    pub priority_label: String,
    pub pos: usize,
    pub n_prompt: usize,
}

#[derive(Debug, Clone)]
pub struct SchedulerSnapshot {
    pub slots: Vec<SlotInfo>,
    pub kv_pages_used: usize,
    pub kv_pages_total: usize,
    pub pending_interactive: usize,
    pub pending_background: usize,
    pub queued_by_priority: HashMap<String, usize>,
    pub prefilling: Vec<PrefillEntrySnapshot>,
    pub decoding: usize,
    pub decoding_interactive: usize,
    pub last_single_tps: f64,
    pub last_batch_tps: f64,
    pub last_batch_size: usize,
    pub last_prefill_tps: f64,
    pub stats: SchedulerCounters,
    pub prefix_kv: Value,
    pub speculative: Value,
    pub active_moe_routing: MoeRoutingConfig,
    pub loop_steer: Value,
    pub ple_io: Value,
}

struct GenRequest {
    req_id: String,
    priority: PrioritySpec,
    seq_no: u64,
    prompt_ids: Vec<i32>,
    max_new_tokens: usize,
    sampling: SamplingParams,
    seed_state: Option<u64>,
    stop_strs: Vec<String>,
    out_tx: mpsc::Sender<StreamEvent>,
    cancelled: Arc<AtomicBool>,
    t_submit: Instant,

    // Runtime state (owned exclusively by GPU scheduler thread)
    slot: Option<usize>,
    prefill_pos: usize,
    hist: Vec<i32>,
    gen_ids: Vec<i32>,
    emitted: String,
    next_tok: i32,
    t_prefill_start: Option<Instant>,
    prefill_s: f64,
    t_decode_start: Option<Instant>,
    ttft_ms: f64,
    first_token_sent: bool,
    decode_steps: usize,
    finish_reason: String,
    reclaimed: usize,
    pkv: PrefixKvReqState,
    drafter: Option<ReqDrafter>,
    utf8_dec: IncrementalUtf8Decoder,
    vision: Option<VisionPrefillData>,
    audio: Option<AudioPrefillData>,
    lora_scales: Vec<(usize, f32)>,
    lora_key: u64,
    moe_routing: MoeRoutingConfig,
    loop_steer: LoopSteerState,
}

impl GenRequest {
    fn is_interactive(&self) -> bool {
        self.priority.is_interactive
    }

    fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Acquire) || self.out_tx.is_closed()
    }

    fn send_event(&self, ev: StreamEvent) {
        // Non-blocking send: GPU thread NEVER waits on Tokio or slow clients.
        if let Err(mpsc::error::TrySendError::Closed(_)) = self.out_tx.try_send(ev) {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

/// Wrapper for min-heap ordering by `(priority.rank, seq_no)`.
struct PendingItem(Box<GenRequest>);

impl PartialEq for PendingItem {
    fn eq(&self, other: &Self) -> bool {
        self.0.priority.rank == other.0.priority.rank && self.0.seq_no == other.0.seq_no
    }
}
impl Eq for PendingItem {}
impl PartialOrd for PendingItem {
    fn partial_cmp(&self, other: &Self) -> Option<CmpOrdering> {
        Some(self.cmp(other))
    }
}
impl Ord for PendingItem {
    fn cmp(&self, other: &Self) -> CmpOrdering {
        // Reverse for min-heap (lower rank, then lower seq_no pops first)
        other
            .0
            .priority
            .rank
            .cmp(&self.0.priority.rank)
            .then_with(|| other.0.seq_no.cmp(&self.0.seq_no))
    }
}

enum LoraAdminCmd {
    Load {
        adapter: zeal_ffi::lora::LoraAdapterGguf,
        canonical_path: PathBuf,
        sha256: String,
        name: String,
        tenant_id: Option<String>,
        scale: f32,
        awseal_verified: bool,
        started_at: Instant,
        reply: oneshot::Sender<Result<LoraLoadResponse, (StatusCode, String)>>,
    },
    Unload {
        id: usize,
        reply: oneshot::Sender<Result<LoraUnloadResponse, (StatusCode, String)>>,
    },
}

struct Inbox {
    pending: BinaryHeap<PendingItem>,
    admin_cmds: VecDeque<LoraAdminCmd>,
    seq_counter: u64,
    stop: bool,
}

pub struct ContinuousBatchScheduler {
    pub model_id: String,
    pub extra_aliases: Vec<String>,
    pub started_unix_s: f64,
    pub engine_info: EngineInfo,
    pub tokenizer: Arc<dyn PromptTokenizer>,
    pub flux: Arc<FluxEventBus>,
    pub perf: Arc<RollingPerfTracker>,
    pub usage: Arc<UsageLedger>,
    pub loop_steer_cfg: LoopSteerConfig,

    prefill_chunk: usize,
    prefill_chunk_busy: usize,
    interactive_slots: usize,
    bg_prefill_share: f64,
    bg_prefill_share_interactive: f64,
    prefill_aging_tps: f64,

    inbox: Arc<(Mutex<Inbox>, Condvar)>,
    snapshot: Arc<RwLock<SchedulerSnapshot>>,
    lora_registry: Arc<RwLock<LoraRegistry>>,
    lora_hotload_cfg: Arc<RwLock<LoraHotloadConfig>>,
    train_plane: Arc<TrainPlaneCoordinator>,
    worker: Mutex<Option<JoinHandle<()>>>,
}

impl ContinuousBatchScheduler {
    pub fn spawn<B: InferenceBackend>(
        mut backend: B,
        tokenizer: Arc<dyn PromptTokenizer>,
        cfg: SchedulerConfig,
    ) -> Arc<Self> {
        let info = backend.info().clone();
        let n_slots = info.n_slots.max(1);
        let interactive_slots = cfg.interactive_slots.min(n_slots.saturating_sub(1));
        let prefill_chunk = cfg.prefill_chunk.max(1);
        let prefill_chunk_busy = cfg.prefill_chunk_busy.clamp(1, prefill_chunk);
        let bg_prefill_share = cfg.bg_prefill_share.clamp(0.05, 0.95);
        let bg_prefill_share_interactive = cfg.bg_prefill_share_interactive.clamp(0.05, 0.95);
        let prefill_aging_tps = cfg.prefill_aging_tps.max(0.0);

        let started_unix_s = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(0.0);

        let flux = Arc::new(FluxEventBus::new(64));
        let perf = Arc::new(RollingPerfTracker::new(64));
        let usage = Arc::new(UsageLedger::new(
            cfg.model_id.clone(),
            info.engine_name.clone(),
            n_slots,
        ));

        let general_slots = n_slots - interactive_slots;
        let initial_slots: Vec<SlotInfo> = (0..n_slots)
            .map(|i| SlotInfo {
                id: i,
                is_processing: false,
                pos: 0,
                n_ctx: info.max_ctx,
                state: "idle".to_string(),
                priority: None,
                priority_label: None,
                is_interactive: false,
                is_reserved_slot: i >= general_slots,
                n_prompt: 0,
                req_id: None,
                source: None,
                age_s: 0.0,
                moe_top_k: None,
                moe_eq4_rescale: None,
            })
            .collect();

        let (kv_used, kv_tot) = backend.kv_stats();
        let ple_io = backend.ple_io_json();
        let mut q_by_prio = HashMap::new();
        for lbl in PRIORITY_LABELS {
            q_by_prio.insert(lbl.to_string(), 0);
        }

        let initial_snap = SchedulerSnapshot {
            slots: initial_slots.clone(),
            kv_pages_used: kv_used,
            kv_pages_total: kv_tot,
            pending_interactive: 0,
            pending_background: 0,
            queued_by_priority: q_by_prio,
            prefilling: Vec::new(),
            decoding: 0,
            decoding_interactive: 0,
            last_single_tps: 0.0,
            last_batch_tps: 0.0,
            last_batch_size: 0,
            last_prefill_tps: 0.0,
            stats: SchedulerCounters::default(),
            prefix_kv: json!({ "enabled": cfg.pkv.enabled && backend.pkv_enabled() }),
            speculative: json!({ "enabled": false }),
            active_moe_routing: info.default_moe_routing,
            loop_steer: LoopSteerGlobalStats::default().to_health_json(&cfg.loop_steer),
            ple_io,
        };

        let inbox = Arc::new((
            Mutex::new(Inbox {
                pending: BinaryHeap::new(),
                admin_cmds: VecDeque::new(),
                seq_counter: 0,
                stop: false,
            }),
            Condvar::new(),
        ));
        let snapshot = Arc::new(RwLock::new(initial_snap));
        let lora_registry = Arc::new(RwLock::new(LoraRegistry::new(
            &info.lora_adapters,
            backend.lora_max_adapters(),
        )));
        let lora_hotload_cfg = Arc::new(RwLock::new(LoraHotloadConfig::from_env()));

        // Prepare dedicated OS thread state
        let inbox_t = Arc::clone(&inbox);
        let snap_t = Arc::clone(&snapshot);
        let lora_reg_t = Arc::clone(&lora_registry);
        let lora_cfg_t = Arc::clone(&lora_hotload_cfg);
        let tok_t = Arc::clone(&tokenizer);
        let flux_t = Arc::clone(&flux);
        let perf_t = Arc::clone(&perf);
        let usage_t = Arc::clone(&usage);
        let model_id_t = cfg.model_id.clone();
        let spec_cfg = cfg.spec.clone();
        let pkv_cfg = cfg.pkv.clone();
        let loop_steer_cfg_t = cfg.loop_steer.clone();

        let default_moe_routing = info.default_moe_routing;
        let handle = thread::Builder::new()
            .name("awzeal-gpu-sched".into())
            .spawn(move || {
                // Pre-resolve tokenizer IDs for AWZEAL_LOOP_STEER once on GPU thread startup.
                let pivot_ids = tok_t.encode(&loop_steer_cfg_t.think_pivot_text);
                let think_open_ids = tok_t.encode("<think>");
                let think_close_ids = tok_t.encode("</think>");
                let mut protected_ids: std::collections::HashSet<i32> =
                    tok_t.stop_ids().iter().copied().collect();
                protected_ids.insert(tok_t.eos_id());
                if think_close_ids.len() == 1 {
                    protected_ids.insert(think_close_ids[0]);
                }
                for ws in &["\n", "\n\n", " ", ".", ",", ":", ";"] {
                    let enc = tok_t.encode(ws);
                    if enc.len() == 1 {
                        protected_ids.insert(enc[0]);
                    }
                }
                let loop_steer_tokens = LoopSteerTokens {
                    pivot_ids,
                    eos_id: tok_t.eos_id(),
                    protected_ids,
                    think_open_id: (think_open_ids.len() == 1).then(|| think_open_ids[0]),
                    think_close_id: (think_close_ids.len() == 1).then(|| think_close_ids[0]),
                };

                // Initialize speculative engine state on the GPU thread
                let mut spec_enabled = spec_cfg.enabled && backend.spec_available();
                let mut spec_drafter = spec_cfg.drafter.clone();
                if spec_enabled {
                    if !backend.spec_init(spec_cfg.k) {
                        spec_enabled = false;
                    } else if matches!(
                        spec_drafter.as_str(),
                        "dflash2" | "dflash2_dcut" | "dflash2_copy"
                    ) && !backend.df2_ready()
                    {
                        tracing::info!(
                            drafter = %spec_drafter,
                            "DFlash2 not loaded on backend -> falling back to sam drafter"
                        );
                        spec_drafter = "sam".to_string();
                    }
                }

                let pkv_enabled = pkv_cfg.enabled && backend.pkv_enabled();
                let anchor_token_ids = resolve_anchor_token_ids_from_env(|s| tok_t.encode(s));
                if pkv_enabled && !anchor_token_ids.is_empty() {
                    tracing::info!(
                        anchor_token_ids = ?anchor_token_ids,
                        "PrefixKV decode-time anchor snapshots enabled"
                    );
                }
                let mut runner = SchedRunner {
                    backend,
                    tokenizer: tok_t,
                    flux: flux_t,
                    perf: perf_t,
                    usage: usage_t,
                    model_id: model_id_t,
                    inbox: inbox_t,
                    snapshot: snap_t,
                    lora_registry: lora_reg_t,
                    lora_hotload_cfg: lora_cfg_t,
                    general_slots,
                    prefill_chunk,
                    prefill_chunk_busy,
                    bg_prefill_share,
                    bg_prefill_share_interactive,
                    prefill_aging_tps,
                    free_slots: (0..n_slots).collect(),
                    slot_info: initial_slots,
                    slot_is_interactive: vec![false; n_slots],
                    slot_acquired_at: vec![None; n_slots],
                    prefilling: Vec::new(),
                    decoding: Vec::new(),
                    bg_credit: 0.0,
                    stats: SchedulerCounters::default(),
                    last_single_tps: 0.0,
                    last_batch_tps: 0.0,
                    last_batch_size: 0,
                    last_prefill_tps: 0.0,
                    pkv: PrefixKvPolicy::new(pkv_enabled, pkv_cfg.min_tokens)
                        .with_anchor_tokens(anchor_token_ids),
                    spec_enabled,
                    spec_k: spec_cfg.k,
                    spec_drafter,
                    spec_min_ngram: spec_cfg.min_ngram,
                    spec_max_ngram: spec_cfg.max_ngram,
                    spec_max_batch: spec_cfg.max_batch,
                    spec_stats: SpecStats::default(),
                    dcut: DCutController::new(2),
                    active_moe_routing: default_moe_routing,
                    loop_steer_cfg: loop_steer_cfg_t,
                    loop_steer_tokens,
                    loop_steer_stats: LoopSteerGlobalStats::default(),
                    rng_counter: SystemTime::now()
                        .duration_since(UNIX_EPOCH)
                        .map(|d| d.as_nanos() as u64)
                        .unwrap_or(0x1234_5678_9ABC_DEF0),
                };
                runner.run_loop();
            })
            .expect("failed to spawn dedicated GPU scheduler OS thread");

        Arc::new(Self {
            model_id: cfg.model_id,
            extra_aliases: cfg.extra_aliases,
            started_unix_s,
            engine_info: info,
            tokenizer,
            flux,
            perf,
            usage,
            loop_steer_cfg: cfg.loop_steer,
            prefill_chunk,
            prefill_chunk_busy,
            interactive_slots,
            bg_prefill_share,
            bg_prefill_share_interactive,
            prefill_aging_tps,
            inbox,
            snapshot,
            lora_registry,
            lora_hotload_cfg,
            train_plane: Arc::new(TrainPlaneCoordinator::new()),
            worker: Mutex::new(Some(handle)),
        })
    }

    pub fn train_plane(&self) -> &TrainPlaneCoordinator {
        &self.train_plane
    }

    pub fn lora_hotload_config(&self) -> LoraHotloadConfig {
        self.lora_hotload_cfg.read().clone()
    }

    pub fn set_lora_hotload_config(&self, cfg: LoraHotloadConfig) {
        *self.lora_hotload_cfg.write() = cfg;
    }

    pub fn list_lora_adapters(&self) -> Vec<crate::backend::LoraAdapterEntry> {
        self.lora_registry.read().list_entries()
    }

    pub fn set_default_lora_scales(
        &self,
        items: &[(usize, f32)],
    ) -> Result<Vec<crate::backend::LoraAdapterEntry>, String> {
        self.lora_registry.write().set_default_scales(items)
    }

    pub fn resolve_request_lora(
        &self,
        req_lora: Option<&Value>,
    ) -> Result<Vec<(usize, f32)>, String> {
        let mut reg = self.lora_registry.write();
        if let Some(arr) = req_lora.and_then(Value::as_array) {
            let mut resolved: Vec<(usize, f32)> = Vec::new();
            for item in arr {
                let Some(obj) = item.as_object() else {
                    continue;
                };
                let Some(aid_u64) = obj.get("id").and_then(Value::as_u64) else {
                    continue;
                };
                let aid = aid_u64 as usize;
                if reg.get(aid).is_none() {
                    return Err(format!("Unknown LoRA adapter id {aid}"));
                }
                let scale = obj
                    .get("scale")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32;
                if !scale.is_finite() {
                    return Err(format!("Invalid non-finite LoRA scale for id {aid}"));
                }
                if scale.abs() > 1e-8 {
                    reg.touch(aid);
                    if let Some(pos) = resolved.iter().position(|(id, _)| *id == aid) {
                        resolved[pos].1 = scale;
                    } else {
                        resolved.push((aid, scale));
                    }
                }
            }
            return Ok(resolved);
        }
        let defaults = reg.active_default_scales();
        for &(aid, _) in &defaults {
            reg.touch(aid);
        }
        Ok(defaults)
    }

    /// Dynamically load a GGUF v2/v3 LoRA adapter into the running engine without restart.
    pub async fn hotload_lora(
        &self,
        req: LoraLoadRequest,
    ) -> Result<LoraLoadResponse, (StatusCode, String)> {
        if !self.engine_info.lora_supported {
            return Err((
                StatusCode::BAD_REQUEST,
                "LoRA adapters are not supported by this backend".to_string(),
            ));
        }

        let scale = req.scale.unwrap_or(1.0);
        if !scale.is_finite() {
            return Err((
                StatusCode::BAD_REQUEST,
                "invalid non-finite LoRA scale".to_string(),
            ));
        }
        if let Some(ref n) = req.name {
            if contains_control_chars(n) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "name contains forbidden control characters".to_string(),
                ));
            }
        }
        if let Some(ref t) = req.tenant_id {
            if contains_control_chars(t) {
                return Err((
                    StatusCode::BAD_REQUEST,
                    "tenant_id contains forbidden control characters".to_string(),
                ));
            }
        }

        let cfg = self.lora_hotload_config();
        let started_at = Instant::now();
        let raw_path = req.path.clone();
        let need_awseal = req.verify_awseal.unwrap_or(false) || cfg.require_awseal;
        let req_pubkey = req
            .awseal_pubkey
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let expected_pubkey = match (&cfg.awseal_pubkey, &req_pubkey) {
            (Some(pinned), Some(supplied)) if !pinned.eq_ignore_ascii_case(supplied) => {
                return Err((
                    StatusCode::FORBIDDEN,
                    "requested awseal_pubkey does not match server-pinned AWZEAL_LORA_AWSEAL_PUBKEY"
                        .to_string(),
                ));
            }
            (Some(pinned), _) => Some(pinned.clone()),
            (None, Some(supplied)) => Some(supplied.clone()),
            (None, None) => None,
        };
        let allowed_roots = cfg.allowed_roots.clone();
        let awseal_bin = cfg.awseal_bin.clone();

        // Step 1: Validate path safety, optional awseal signature, and compute SHA-256 OFF the GPU thread.
        let (canon_path, sha256) = tokio::task::spawn_blocking(move || {
            let canon = validate_lora_path(&raw_path, &allowed_roots)?;
            if need_awseal {
                verify_awseal_dir(&canon, &awseal_bin, expected_pubkey.as_deref())?;
            }
            let digest = zeal_ffi::lora::compute_file_sha256(&canon).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    format!("failed to hash LoRA GGUF '{}': {e}", canon.display()),
                )
            })?;
            Ok::<(PathBuf, String), (StatusCode, String)>((canon, digest))
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("LoRA validation task panicked: {e}"),
            )
        })??;

        let tenant_id = req
            .tenant_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string);

        // Step 2: Fast-path idempotency check (canonical path / SHA-256 within same tenant scope).
        {
            let mut reg = self.lora_registry.write();
            if let Some(existing) = reg
                .find_idempotent(&canon_path, &sha256, tenant_id.as_deref())
                .cloned()
            {
                reg.touch(existing.id);
                let api_entry = existing.to_api_entry();
                let load_ms = (started_at.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
                return Ok(LoraLoadResponse {
                    ok: true,
                    id: existing.id,
                    name: existing.name,
                    tenant_id: existing.tenant_id,
                    path: existing.path,
                    architecture: existing.architecture,
                    rank: existing.rank,
                    alpha: existing.alpha,
                    n_tensors: existing.n_tensors,
                    scale: api_entry.scale,
                    dynamic: existing.dynamic,
                    sha256: existing.sha256.unwrap_or(sha256),
                    already_loaded: true,
                    awseal_verified: need_awseal || existing.awseal_verified,
                    load_ms,
                    evicted_id: None,
                });
            }
        }

        // Step 3: Parse & decode GGUF LoRA tensors OFF the GPU thread so active inference never stalls.
        let canon_for_parse = canon_path.clone();
        let adapter = tokio::task::spawn_blocking(move || {
            zeal_ffi::lora::load_lora_gguf(&canon_for_parse).map_err(|e| {
                (
                    StatusCode::BAD_REQUEST,
                    format!("invalid LoRA GGUF '{}': {e}", canon_for_parse.display()),
                )
            })
        })
        .await
        .map_err(|e| {
            (
                StatusCode::INTERNAL_SERVER_ERROR,
                format!("LoRA GGUF decode task panicked: {e}"),
            )
        })??;

        let name = req
            .name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| default_adapter_name(&canon_path));

        // Step 4: Dispatch GPU/CPU upload + LRU management cleanly onto the dedicated scheduler thread.
        let (reply_tx, reply_rx) = oneshot::channel();
        {
            let (lock, cv) = &*self.inbox;
            let mut inbox = lock.lock();
            if inbox.stop {
                return Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    "scheduler is shutting down".to_string(),
                ));
            }
            inbox.admin_cmds.push_back(LoraAdminCmd::Load {
                adapter,
                canonical_path: canon_path,
                sha256,
                name,
                tenant_id,
                scale,
                awseal_verified: need_awseal,
                started_at,
                reply: reply_tx,
            });
            cv.notify_one();
        }

        reply_rx.await.map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "scheduler terminated before completing LoRA load".to_string(),
            )
        })?
    }

    /// Dynamically unload a runtime-mounted LoRA adapter and free its VRAM slot.
    pub async fn unload_lora(
        &self,
        id: usize,
    ) -> Result<LoraUnloadResponse, (StatusCode, String)> {
        let (reply_tx, reply_rx) = oneshot::channel();
        {
            let (lock, cv) = &*self.inbox;
            let mut inbox = lock.lock();
            if inbox.stop {
                return Err((
                    StatusCode::SERVICE_UNAVAILABLE,
                    "scheduler is shutting down".to_string(),
                ));
            }
            inbox.admin_cmds.push_back(LoraAdminCmd::Unload {
                id,
                reply: reply_tx,
            });
            cv.notify_one();
        }
        reply_rx.await.map_err(|_| {
            (
                StatusCode::SERVICE_UNAVAILABLE,
                "scheduler terminated before completing LoRA unload".to_string(),
            )
        })?
    }

    pub fn submit(&self, params: SubmitParams) -> RequestHandle {
        let max_ctx = self.engine_info.max_ctx;
        let mut prompt_ids = params.prompt_ids;
        if prompt_ids.is_empty() {
            prompt_ids.push(self.engine_info.eos_id);
        }
        let mut pkv_max_snap_pos = params.pkv_max_snap_pos;
        let max_prompt = max_ctx.saturating_sub(8).max(1);
        if prompt_ids.len() > max_prompt {
            let drop_n = prompt_ids.len() - max_prompt;
            prompt_ids.drain(..drop_n);
            pkv_max_snap_pos = pkv_max_snap_pos.map(|p| p.saturating_sub(drop_n));
        }
        let max_new = params
            .max_new_tokens
            .min(max_ctx.saturating_sub(prompt_ids.len() + 1).max(1));

        let (tx, rx) = mpsc::channel(CHANNEL_CAP);
        let cancelled = Arc::new(AtomicBool::new(false));
        let req_id = Uuid::new_v4().simple().to_string()[..12].to_string();

        self.flux.emit(
            "request_start",
            &[
                ("req_id", json!(req_id)),
                ("priority", json!(params.priority.label)),
                ("source", json!(params.priority.source)),
                ("model", json!(self.model_id)),
                ("prompt_tokens", json!(prompt_ids.len())),
                ("moe_top_k", json!(params.moe_routing.top_k)),
                ("moe_eq4_rescale", json!(params.moe_routing.eq4_rescale)),
            ],
        );

        let seed_state = params.sampling.seed;
        let pkv_key = compute_pkv_key(
            &params.lora_scales,
            params.moe_routing,
            self.engine_info.default_moe_routing,
        );
        let (lock, cv) = &*self.inbox;
        {
            let mut inbox = lock.lock();
            inbox.seq_counter += 1;
            let seq_no = inbox.seq_counter;
            let req = Box::new(GenRequest {
                req_id: req_id.clone(),
                priority: params.priority,
                seq_no,
                prompt_ids,
                max_new_tokens: max_new,
                sampling: params.sampling,
                seed_state,
                stop_strs: params
                    .stop_strs
                    .into_iter()
                    .filter(|s| !s.is_empty())
                    .collect(),
                out_tx: tx,
                cancelled: Arc::clone(&cancelled),
                t_submit: Instant::now(),
                slot: None,
                prefill_pos: 0,
                hist: Vec::new(),
                gen_ids: Vec::new(),
                emitted: String::new(),
                next_tok: -1,
                t_prefill_start: None,
                prefill_s: 0.0,
                t_decode_start: None,
                ttft_ms: 0.0,
                first_token_sent: false,
                decode_steps: 0,
                finish_reason: "length".to_string(),
                reclaimed: 0,
                pkv: PrefixKvReqState {
                    max_snap_len: pkv_max_snap_pos,
                    ..PrefixKvReqState::default()
                },
                drafter: None,
                utf8_dec: IncrementalUtf8Decoder::new(),
                vision: params.vision,
                audio: params.audio,
                lora_key: pkv_key,
                lora_scales: params.lora_scales,
                moe_routing: params.moe_routing,
                loop_steer: LoopSteerState::new(params.loop_steer_enabled, params.enable_thinking),
            });
            inbox.pending.push(PendingItem(req));
            cv.notify_one();
        }

        RequestHandle {
            req_id,
            rx,
            cancelled,
        }
    }

    pub fn snapshot(&self) -> SchedulerSnapshot {
        self.snapshot.read().clone()
    }

    pub fn uptime_s(&self) -> f64 {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs_f64())
            .unwrap_or(self.started_unix_s);
        ((now - self.started_unix_s).max(0.0) * 10.0).round() / 10.0
    }

    pub fn scheduler_status_json(&self) -> Value {
        let snap = self.snapshot();
        json!({
            "policy": "interleaved-chunked-prefill/v1",
            "total_slots": self.engine_info.n_slots,
            "interactive_slots": self.interactive_slots,
            "general_slots": self.engine_info.n_slots.saturating_sub(self.interactive_slots),
            "prefill_chunk": self.prefill_chunk,
            "prefill_chunk_busy": self.prefill_chunk_busy,
            "bg_prefill_share": self.bg_prefill_share,
            "bg_prefill_share_interactive": self.bg_prefill_share_interactive,
            "prefill_aging_tps": self.prefill_aging_tps,
            "pending_interactive": snap.pending_interactive,
            "pending_background": snap.pending_background,
            "queued_total": snap.pending_interactive + snap.pending_background,
            "queued_by_priority": snap.queued_by_priority,
            "prefilling": snap.prefilling,
            "decoding": snap.decoding,
            "decoding_interactive": snap.decoding_interactive,
            "last_prefill_tps": snap.last_prefill_tps,
            "stats": {
                "prefill_chunks": snap.stats.prefill_chunks,
                "prefill_tokens": snap.stats.prefill_tokens,
                "prefill_gpu_s": (snap.stats.prefill_gpu_s * 100.0).round() / 100.0,
                "decode_steps": snap.stats.decode_steps,
                "decode_gpu_s": (snap.stats.decode_gpu_s * 100.0).round() / 100.0,
                "slot_reclaims": snap.stats.slot_reclaims,
                "preempted_bg_prefills": snap.stats.preempted_bg_prefills,
                "cancelled_pending": snap.stats.cancelled_pending,
                "cancelled_prefill": snap.stats.cancelled_prefill,
                "cancelled_decode": snap.stats.cancelled_decode,
                "max_tick_gpu_s": (snap.stats.max_tick_gpu_s * 1000.0).round() / 1000.0,
                "requests_admitted": snap.stats.requests_admitted,
                "requests_served": snap.stats.requests_served,
            },
            "prefix_kv": snap.prefix_kv,
            "speculative": snap.speculative,
            "engine_features": self.engine_info.features,
        })
    }

    pub fn shutdown(&self) {
        let (lock, cv) = &*self.inbox;
        {
            let mut inbox = lock.lock();
            inbox.stop = true;
            cv.notify_all();
        }
        if let Some(handle) = self.worker.lock().take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ContinuousBatchScheduler {
    fn drop(&mut self) {
        self.shutdown();
    }
}

struct SchedRunner<B: InferenceBackend> {
    backend: B,
    tokenizer: Arc<dyn PromptTokenizer>,
    flux: Arc<FluxEventBus>,
    perf: Arc<RollingPerfTracker>,
    usage: Arc<UsageLedger>,
    model_id: String,
    inbox: Arc<(Mutex<Inbox>, Condvar)>,
    snapshot: Arc<RwLock<SchedulerSnapshot>>,
    lora_registry: Arc<RwLock<LoraRegistry>>,
    lora_hotload_cfg: Arc<RwLock<LoraHotloadConfig>>,

    general_slots: usize,
    prefill_chunk: usize,
    prefill_chunk_busy: usize,
    bg_prefill_share: f64,
    bg_prefill_share_interactive: f64,
    prefill_aging_tps: f64,

    free_slots: Vec<usize>,
    slot_info: Vec<SlotInfo>,
    slot_is_interactive: Vec<bool>,
    slot_acquired_at: Vec<Option<Instant>>,
    #[allow(clippy::vec_box)]
    prefilling: Vec<Box<GenRequest>>,
    #[allow(clippy::vec_box)]
    decoding: Vec<Box<GenRequest>>,
    bg_credit: f64,
    stats: SchedulerCounters,
    last_single_tps: f64,
    last_batch_tps: f64,
    last_batch_size: usize,
    last_prefill_tps: f64,

    pkv: PrefixKvPolicy,
    spec_enabled: bool,
    spec_k: usize,
    spec_drafter: String,
    spec_min_ngram: usize,
    spec_max_ngram: usize,
    spec_max_batch: usize,
    spec_stats: SpecStats,
    dcut: DCutController,
    active_moe_routing: MoeRoutingConfig,
    loop_steer_cfg: LoopSteerConfig,
    loop_steer_tokens: LoopSteerTokens,
    loop_steer_stats: LoopSteerGlobalStats,

    rng_counter: u64,
}

impl<B: InferenceBackend> SchedRunner<B> {
    fn apply_req_lora(&mut self, slot: usize, external_scales: &[(usize, f32)]) {
        let hw_scales = self.lora_registry.read().map_to_hw_scales(external_scales);
        self.backend.apply_slot_lora(slot, &hw_scales);
    }

    fn collect_in_use_lora_ids(&self) -> HashSet<usize> {
        let mut used = HashSet::new();
        for r in &self.prefilling {
            for &(aid, sc) in &r.lora_scales {
                if sc.abs() > 1e-8 {
                    used.insert(aid);
                }
            }
        }
        for r in &self.decoding {
            for &(aid, sc) in &r.lora_scales {
                if sc.abs() > 1e-8 {
                    used.insert(aid);
                }
            }
        }
        let (lock, _) = &*self.inbox;
        let inbox = lock.lock();
        for item in inbox.pending.iter() {
            if !item.0.is_cancelled() {
                for &(aid, sc) in &item.0.lora_scales {
                    if sc.abs() > 1e-8 {
                        used.insert(aid);
                    }
                }
            }
        }
        used
    }

    fn process_admin_cmds(&mut self) {
        let cmds: Vec<LoraAdminCmd> = {
            let (lock, _) = &*self.inbox;
            let mut inbox = lock.lock();
            if inbox.admin_cmds.is_empty() {
                return;
            }
            inbox.admin_cmds.drain(..).collect()
        };

        for cmd in cmds {
            match cmd {
                LoraAdminCmd::Load {
                    adapter,
                    canonical_path,
                    sha256,
                    name,
                    tenant_id,
                    scale,
                    awseal_verified,
                    started_at,
                    reply,
                } => {
                    let res = self.exec_load_lora(
                        adapter,
                        canonical_path,
                        sha256,
                        name,
                        tenant_id,
                        scale,
                        awseal_verified,
                        started_at,
                    );
                    let _ = reply.send(res);
                }
                LoraAdminCmd::Unload { id, reply } => {
                    let res = self.exec_unload_lora(id);
                    let _ = reply.send(res);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn exec_load_lora(
        &mut self,
        adapter: zeal_ffi::lora::LoraAdapterGguf,
        canonical_path: PathBuf,
        sha256: String,
        name: String,
        tenant_id: Option<String>,
        scale: f32,
        awseal_verified: bool,
        started_at: Instant,
    ) -> Result<LoraLoadResponse, (StatusCode, String)> {
        // Re-check idempotency on GPU thread (prevents duplicate loads under concurrent HTTP races).
        {
            let mut reg = self.lora_registry.write();
            if let Some(existing) = reg
                .find_idempotent(&canonical_path, &sha256, tenant_id.as_deref())
                .cloned()
            {
                reg.touch(existing.id);
                let api_entry = existing.to_api_entry();
                let load_ms = (started_at.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
                return Ok(LoraLoadResponse {
                    ok: true,
                    id: existing.id,
                    name: existing.name,
                    tenant_id: existing.tenant_id,
                    path: existing.path,
                    architecture: existing.architecture,
                    rank: existing.rank,
                    alpha: existing.alpha,
                    n_tensors: existing.n_tensors,
                    scale: api_entry.scale,
                    dynamic: existing.dynamic,
                    sha256: existing.sha256.unwrap_or(sha256),
                    already_loaded: true,
                    awseal_verified: awseal_verified || existing.awseal_verified,
                    load_ms,
                    evicted_id: None,
                });
            }
        }

        let max_dynamic = self.lora_hotload_cfg.read().max_dynamic_loras.max(1);
        let (effective_cap, needs_evict) = {
            let reg = self.lora_registry.read();
            let eff = reg.effective_dynamic_cap(max_dynamic);
            let need = reg.dynamic_count() >= eff || reg.allocate_free_hw_slot().is_none();
            (eff, need)
        };
        if effective_cap == 0 {
            return Err((
                StatusCode::CONFLICT,
                "no dynamic LoRA slots available (all engine adapter slots are pinned at boot)"
                    .to_string(),
            ));
        }

        let mut evicted_id: Option<usize> = None;
        if needs_evict {
            let in_use = self.collect_in_use_lora_ids();
            let victim = self
                .lora_registry
                .read()
                .pick_lru_eviction_victim(&in_use)
                .ok_or_else(|| {
                    (
                        StatusCode::CONFLICT,
                        "all dynamic LoRA slots are currently in use by active requests; cannot evict"
                            .to_string(),
                    )
                })?;

            self.backend
                .unload_lora_hw_slot(victim.hw_slot)
                .map_err(|e| {
                    (
                        StatusCode::INTERNAL_SERVER_ERROR,
                        format!("failed to evict LoRA slot {} (hw={}): {e}", victim.id, victim.hw_slot),
                    )
                })?;
            self.lora_registry.write().remove(victim.id);
            evicted_id = Some(victim.id);
            self.flux.emit(
                "lora_evicted",
                &[
                    ("id", json!(victim.id)),
                    ("hw_slot", json!(victim.hw_slot)),
                    ("name", json!(victim.name)),
                    ("tenant_id", json!(victim.tenant_id)),
                ],
            );
        }

        let hw_slot = self
            .lora_registry
            .read()
            .allocate_free_hw_slot()
            .ok_or_else(|| {
                (
                    StatusCode::CONFLICT,
                    "no free hardware LoRA slot available".to_string(),
                )
            })?;

        let info = self
            .backend
            .load_lora_hw_slot(hw_slot, adapter)
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to upload LoRA tensors into hw_slot {hw_slot}: {e}"),
                )
            })?;

        let canon_str = canonical_path.to_string_lossy().to_string();
        let inserted = {
            let mut reg = self.lora_registry.write();
            let new_id = reg.next_external_id();
            reg.insert(LoraSlotRecord {
                id: new_id,
                hw_slot,
                path: canon_str.clone(),
                canonical_path: Some(canonical_path),
                sha256: Some(sha256.clone()),
                name: name.clone(),
                tenant_id: tenant_id.clone(),
                dynamic: true,
                architecture: info.architecture.clone(),
                alpha: info.alpha,
                rank: info.rank.max(0) as usize,
                n_tensors: info.n_tensors,
                configured_scale: scale,
                active_default_scale: 0.0,
                last_used_seq: 0,
                awseal_verified,
            })
        };

        let load_ms = (started_at.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
        self.flux.emit(
            "lora_loaded",
            &[
                ("id", json!(inserted.id)),
                ("hw_slot", json!(inserted.hw_slot)),
                ("name", json!(inserted.name)),
                ("tenant_id", json!(inserted.tenant_id)),
                ("rank", json!(inserted.rank)),
                ("n_tensors", json!(inserted.n_tensors)),
                ("load_ms", json!(load_ms)),
                ("evicted_id", json!(evicted_id)),
            ],
        );

        Ok(LoraLoadResponse {
            ok: true,
            id: inserted.id,
            name: inserted.name,
            tenant_id: inserted.tenant_id,
            path: inserted.path,
            architecture: inserted.architecture,
            rank: inserted.rank,
            alpha: inserted.alpha,
            n_tensors: inserted.n_tensors,
            scale: inserted.configured_scale,
            dynamic: true,
            sha256,
            already_loaded: false,
            awseal_verified,
            load_ms,
            evicted_id,
        })
    }

    fn exec_unload_lora(
        &mut self,
        id: usize,
    ) -> Result<LoraUnloadResponse, (StatusCode, String)> {
        let rec = {
            let reg = self.lora_registry.read();
            reg.get(id).cloned()
        };
        let Some(rec) = rec else {
            return Err((
                StatusCode::NOT_FOUND,
                format!("unknown LoRA adapter id {id}"),
            ));
        };
        if !rec.dynamic {
            return Err((
                StatusCode::BAD_REQUEST,
                format!("cannot unload boot-time pinned LoRA adapter {id}"),
            ));
        }
        let in_use = self.collect_in_use_lora_ids();
        if in_use.contains(&id) {
            return Err((
                StatusCode::CONFLICT,
                format!("LoRA adapter {id} is currently in use by active requests"),
            ));
        }

        self.backend
            .unload_lora_hw_slot(rec.hw_slot)
            .map_err(|e| {
                (
                    StatusCode::INTERNAL_SERVER_ERROR,
                    format!("failed to unload LoRA adapter {id} (hw={}): {e}", rec.hw_slot),
                )
            })?;
        self.lora_registry.write().remove(id);
        self.flux.emit(
            "lora_unloaded",
            &[
                ("id", json!(id)),
                ("hw_slot", json!(rec.hw_slot)),
                ("name", json!(rec.name)),
                ("tenant_id", json!(rec.tenant_id)),
            ],
        );
        Ok(LoraUnloadResponse {
            ok: true,
            id,
            unloaded: true,
        })
    }

    fn apply_moe_routing(&mut self, routing: MoeRoutingConfig) -> Result<(), String> {
        if routing != self.active_moe_routing {
            self.backend.set_moe_routing(routing)?;
            self.active_moe_routing = routing;
        }
        Ok(())
    }

    fn next_seed(&mut self) -> u64 {
        self.rng_counter = self.rng_counter.wrapping_add(0x9E3779B97F4A7C15);
        self.rng_counter
    }

    fn make_req_drafter(&mut self, hint_len: usize, slot: usize) -> ReqDrafter {
        if matches!(
            self.spec_drafter.as_str(),
            "dflash2" | "dflash2_dcut" | "dflash2_copy"
        ) && self.backend.df2_ready()
        {
            return ReqDrafter::DFlash2 {
                slot,
                use_dcut: matches!(self.spec_drafter.as_str(), "dflash2_dcut" | "dflash2_copy"),
                use_climb7: self.spec_drafter == "dflash2_copy",
                hm: Default::default(),
                n_seen: 0,
                pending_tok: -1,
                last_source: 0,
                last_used_copy: false,
                last_draft_ms: 0.0,
            };
        }
        if self.spec_drafter == "ngram" {
            return ReqDrafter::Ngram {
                inner: RustNgramDrafter::new(self.spec_max_ngram, self.spec_min_ngram, false),
                n_seen: 0,
                last_source: 0,
            };
        }
        let sam_handle = if self.backend.sam_available() {
            self.backend.sam_create((hint_len + 512).max(512))
        } else {
            None
        };
        let fallback = if sam_handle.is_none() {
            Some(RustNgramDrafter::new(12, self.spec_min_ngram, self.spec_drafter != "sam_ungated"))
        } else {
            None
        };
        ReqDrafter::Sam {
            sam_handle,
            fallback,
            min_ctx_len: self.spec_min_ngram,
            adaptive: self.spec_drafter != "sam_ungated",
            ewma_alpha: 0.55,
            n_seen: 0,
            last_source: 0,
        }
    }

    fn release_slot(&mut self, req: &mut GenRequest) {
        let Some(slot) = req.slot.take() else {
            return;
        };
        self.backend.slot_reset(slot);
        let info = &mut self.slot_info[slot];
        info.is_processing = false;
        info.pos = 0;
        info.state = "idle".to_string();
        info.priority = None;
        info.priority_label = None;
        info.is_interactive = false;
        info.n_prompt = 0;
        info.req_id = None;
        info.source = None;
        info.age_s = 0.0;
        info.moe_top_k = None;
        info.moe_eq4_rescale = None;
        self.slot_is_interactive[slot] = false;
        self.slot_acquired_at[slot] = None;
        self.free_slots.push(slot);
        self.free_slots.sort_unstable();
    }

    fn finish_req(&mut self, mut req: Box<GenRequest>, reason_override: Option<&str>) {
        if let Some(mut d) = req.drafter.take() {
            d.close(&mut self.backend);
        }
        if let Some(reason) = reason_override {
            req.finish_reason = reason.to_string();
        }
        let tail = req.utf8_dec.finish();
        if !tail.is_empty() {
            req.emitted.push_str(&tail);
            req.send_event(StreamEvent::Delta(tail));
        }
        let dec_s = req
            .t_decode_start
            .map(|t| t.elapsed().as_secs_f64().max(1e-6))
            .unwrap_or(1e-6);
        let dec_steps = req.decode_steps.max(1);
        let tps = ((dec_steps as f64 / dec_s) * 100.0).round() / 100.0;
        let cached_tok = req.pkv.cached_tokens.min(req.prompt_ids.len());
        let prefill_ms = (req.prefill_s * 1000.0 * 10.0).round() / 10.0;
        let decode_ms = (dec_s * 1000.0 * 10.0).round() / 10.0;
        let ttft_ms = if req.ttft_ms > 0.0 {
            req.ttft_ms
        } else {
            prefill_ms
        };
        let slot_id = req.slot;
        self.release_slot(&mut req);
        self.stats.requests_served += 1;

        let is_b1 = self.decoding.len() <= 1 && self.prefilling.is_empty();
        if req.finish_reason != "cancelled" && req.finish_reason != "error" {
            self.perf.record(Some(ttft_ms), Some(tps), is_b1);
            self.usage.record(
                req.prompt_ids.len() as u64,
                cached_tok as u64,
                req.gen_ids.len() as u64,
                prefill_ms,
                decode_ms,
                tps,
                if is_b1 { Some(tps) } else { None },
            );
        }

        self.flux.emit(
            "request_done",
            &[
                ("req_id", json!(req.req_id)),
                ("priority", json!(req.priority.label)),
                ("slot_id", slot_id.map(|s| json!(s)).unwrap_or(Value::Null)),
                ("model", json!(self.model_id)),
                ("prompt_tokens", json!(req.prompt_ids.len())),
                ("cached_tokens", json!(cached_tok)),
                ("completion_tokens", json!(req.gen_ids.len())),
                ("ttft_ms", json!(ttft_ms)),
                ("decode_tps", json!(tps)),
                ("finish_reason", json!(req.finish_reason)),
                ("cancelled", json!(req.finish_reason == "cancelled")),
            ],
        );

        let loop_steer_summary = req.loop_steer.summary();
        let done = DoneStats {
            prompt_tokens: req.prompt_ids.len(),
            cached_tokens: cached_tok,
            completion_tokens: req.gen_ids.len(),
            prefill_ms,
            decode_ms,
            decode_tps: tps,
            ttft_ms,
            finish_reason: req.finish_reason.clone(),
            text: std::mem::take(&mut req.emitted),
            loop_steer: loop_steer_summary,
        };
        // Publish the updated scheduler & PrefixKV snapshot BEFORE emitting Done so callers
        // that query `/health` or `snapshot()` right after a single-tick completion never read
        // stale counters from the previous tick.
        self.publish_snapshot();
        req.send_event(StreamEvent::Done(done));
    }

    fn decode_tok_inc(&mut self, req: &mut GenRequest, tok_id: i32) -> String {
        self.tokenizer.decode_token_inc(tok_id, &mut req.utf8_dec)
    }

    fn emit_tokens_batch(&mut self, req: &mut GenRequest, tok_ids: &[i32]) -> (bool, usize) {
        let mut parts = String::new();
        let mut finished = false;
        let mut n_kept = 0usize;
        let tok_ref = Arc::clone(&self.tokenizer);
        let stop_ids = tok_ref.stop_ids();

        for &tok_id in tok_ids {
            if tok_id < 0 || stop_ids.contains(&tok_id) {
                req.finish_reason = "stop".to_string();
                finished = true;
                break;
            }
            req.gen_ids.push(tok_id);
            n_kept += 1;
            let piece = self.decode_tok_inc(req, tok_id);
            if !piece.is_empty() {
                parts.push_str(&piece);
            }
            if req.gen_ids.len() >= req.max_new_tokens {
                req.finish_reason = "length".to_string();
                finished = true;
                break;
            }
        }

        if !parts.is_empty() {
            let prev_len = req.emitted.len();
            let mut full_text = req.emitted.clone();
            full_text.push_str(&parts);
            if !req.stop_strs.is_empty() {
                let mut earliest: Option<usize> = None;
                for ss in &req.stop_strs {
                    let mut search_from = prev_len.saturating_sub(ss.len().saturating_sub(1));
                    while search_from > 0 && !full_text.is_char_boundary(search_from) {
                        search_from -= 1;
                    }
                    if let Some(rel) = full_text[search_from..].find(ss.as_str()) {
                        let abs = search_from + rel;
                        if earliest.map(|e| abs < e).unwrap_or(true) {
                            earliest = Some(abs);
                        }
                    }
                }
                if let Some(cut) = earliest {
                    full_text.truncate(cut);
                    req.finish_reason = "stop".to_string();
                    finished = true;
                }
            }
            if full_text.len() > prev_len {
                let out_delta = full_text[prev_len..].to_string();
                req.emitted = full_text;
                if !req.first_token_sent {
                    req.first_token_sent = true;
                    req.ttft_ms = (req.t_submit.elapsed().as_secs_f64() * 1000.0 * 10.0).round() / 10.0;
                    self.flux.emit(
                        "first_token",
                        &[
                            ("req_id", json!(req.req_id)),
                            ("priority", json!(req.priority.label)),
                            ("slot_id", req.slot.map(|s| json!(s)).unwrap_or(Value::Null)),
                            ("ttft_ms", json!(req.ttft_ms)),
                            ("model", json!(self.model_id)),
                        ],
                    );
                }
                req.send_event(StreamEvent::Delta(out_delta));
            } else if full_text.len() < prev_len {
                req.emitted = full_text;
            }
        }

        if !finished && n_kept > 0 {
            let new_slice = &req.gen_ids[req.gen_ids.len() - n_kept..];
            if let Some(ev) = req.loop_steer.observe_after_emit(
                &req.gen_ids,
                new_slice,
                &req.emitted,
                &self.loop_steer_cfg,
                &self.loop_steer_tokens,
            ) {
                self.loop_steer_stats.steers_total += 1;
                if ev.injected_think_pivot {
                    self.loop_steer_stats.think_pivots_total += 1;
                } else {
                    self.loop_steer_stats.content_escapes_total += 1;
                }
                if ev.forced_eos {
                    self.loop_steer_stats.forced_eos_total += 1;
                }
                self.flux.emit(
                    "loop_steer",
                    &[
                        ("req_id", json!(req.req_id)),
                        ("model", json!(self.model_id)),
                        ("steer_num", json!(ev.steer_num)),
                        ("in_think", json!(ev.in_think)),
                        ("injected_think_pivot", json!(ev.injected_think_pivot)),
                        ("forced_eos", json!(ev.forced_eos)),
                        ("reason", json!(ev.detection.reason)),
                        ("period", json!(ev.detection.period)),
                        ("trigger_pos", json!(ev.trigger_pos)),
                    ],
                );
                if let Some(ref log_path) = self.loop_steer_cfg.harvest_log_path {
                    let preview_start = req.emitted.len().saturating_sub(240);
                    let mut boundary = preview_start;
                    while boundary < req.emitted.len() && !req.emitted.is_char_boundary(boundary) {
                        boundary += 1;
                    }
                    append_harvest_record(
                        log_path,
                        &self.model_id,
                        &req.req_id,
                        req.prompt_ids.len(),
                        &ev,
                        &req.emitted[boundary..],
                    );
                }
            }
        }

        (finished, n_kept)
    }

    /// Give an interactive arrival a slot held by a background request that has not started prefill yet.
    fn reclaim_slot_for_interactive(&mut self, pending: &mut BinaryHeap<PendingItem>) -> bool {
        let victim_pos = self
            .prefilling
            .iter()
            .enumerate()
            .filter(|(_, r)| !r.is_interactive() && r.prefill_pos == 0)
            .max_by_key(|(_, r)| r.seq_no)
            .map(|(idx, _)| idx);

        let Some(idx) = victim_pos else {
            return false;
        };
        let mut victim = self.prefilling.remove(idx);
        self.release_slot(&mut victim);
        victim.reclaimed += 1;
        pending.push(PendingItem(victim));
        self.stats.slot_reclaims += 1;
        true
    }

    fn take_slot_for(&mut self, is_interactive: bool) -> Option<usize> {
        // Prefer general slots [0..general_slots) first so reserved slots stay clean for interactive bursts.
        if let Some(pos) = self.free_slots.iter().position(|&s| s < self.general_slots) {
            return Some(self.free_slots.remove(pos));
        }
        if is_interactive {
            if let Some(pos) = self.free_slots.iter().position(|&s| s >= self.general_slots) {
                return Some(self.free_slots.remove(pos));
            }
        }
        None
    }

    fn admit_pending(&mut self) {
        let inbox_arc = Arc::clone(&self.inbox);
        let (lock, _) = &*inbox_arc;
        let mut inbox = lock.lock();
        let mut deferred: Vec<PendingItem> = Vec::new();

        while let Some(top) = inbox.pending.peek() {
            if top.0.is_cancelled() {
                let item = inbox.pending.pop().unwrap();
                self.stats.cancelled_pending += 1;
                let mut req = item.0;
                req.finish_reason = "cancelled".to_string();
                let done = DoneStats {
                    prompt_tokens: req.prompt_ids.len(),
                    cached_tokens: 0,
                    completion_tokens: 0,
                    prefill_ms: 0.0,
                    decode_ms: 0.0,
                    decode_tps: 0.0,
                    ttft_ms: 0.0,
                    finish_reason: "cancelled".to_string(),
                    text: String::new(),
                    loop_steer: req.loop_steer.summary(),
                };
                req.send_event(StreamEvent::Done(done));
                continue;
            }

            let interactive = top.0.is_interactive();
            let prompt_len = top.0.prompt_ids.len();

            if self.free_slots.is_empty() {
                if interactive && self.reclaim_slot_for_interactive(&mut inbox.pending) {
                    continue;
                }
                break;
            }

            if !interactive {
                let bg_busy = self
                    .slot_info
                    .iter()
                    .enumerate()
                    .filter(|(sid, info)| info.is_processing && !self.slot_is_interactive[*sid])
                    .count();
                if bg_busy >= self.general_slots {
                    // Do not starve an interactive waiter behind this background item:
                    // pop non-interactive items only if there could be higher priority?
                    // Note: heap is min-ordered by priority rank, so all interactive items are ALREADY ahead of background!
                    break;
                }
            }

            // Check KV page headroom before admitting long prompts when pool is nearly full
            let (used_p, tot_p) = self.backend.kv_stats();
            let need_p = prompt_len.div_ceil(64) + 1;
            if (!self.decoding.is_empty() || !self.prefilling.is_empty())
                && tot_p.saturating_sub(used_p) < need_p
            {
                let item = inbox.pending.pop().unwrap();
                deferred.push(item);
                continue;
            }

            let Some(slot) = self.take_slot_for(interactive) else {
                break;
            };

            let mut req = inbox.pending.pop().unwrap().0;
            // Fail-closed TOCTOU guard: verify every requested LoRA adapter is still mounted.
            let missing_lora = {
                let reg = self.lora_registry.read();
                req.lora_scales
                    .iter()
                    .find(|&&(aid, sc)| sc.abs() > 1e-8 && reg.get(aid).is_none())
                    .map(|&(aid, _)| aid)
            };
            if let Some(missing_id) = missing_lora {
                self.free_slots.push(slot);
                self.free_slots.sort_unstable();
                req.send_event(StreamEvent::Error(format!(
                    "requested LoRA adapter {missing_id} was unloaded before execution"
                )));
                self.finish_req(req, Some("error"));
                continue;
            }
            let wait_ms = (req.t_submit.elapsed().as_secs_f64() * 1000.0 * 100.0).round() / 100.0;
            req.slot = Some(slot);
            req.t_prefill_start = Some(Instant::now());
            self.backend.slot_reset(slot);
            self.apply_req_lora(slot, &req.lora_scales);
            self.slot_is_interactive[slot] = interactive;
            self.slot_acquired_at[slot] = Some(Instant::now());
            self.stats.requests_admitted += 1;
            if req.loop_steer.enabled {
                self.loop_steer_stats.requests_enabled += 1;
            }

            let info = &mut self.slot_info[slot];
            info.is_processing = true;
            info.pos = 0;
            info.state = "prefill".to_string();
            info.priority = Some(req.priority.rank);
            info.priority_label = Some(req.priority.label.clone());
            info.is_interactive = interactive;
            info.n_prompt = req.prompt_ids.len();
            info.req_id = Some(req.req_id.clone());
            info.source = Some(req.priority.source.clone());
            info.age_s = 0.0;
            info.moe_top_k = Some(req.moe_routing.top_k);
            info.moe_eq4_rescale = Some(req.moe_routing.eq4_rescale);

            let views: Vec<PrefillView<'_>> = self
                .prefilling
                .iter()
                .map(|r| PrefillView {
                    seq_no: r.seq_no,
                    slot: r.slot,
                    is_interactive: r.is_interactive(),
                    has_multimodal: r.vision.is_some() || r.audio.is_some(),
                    lora_key: r.lora_key,
                    prefill_pos: r.prefill_pos,
                    prompt_ids: &r.prompt_ids,
                    pkv_wait: r.pkv.wait_leader,
                    max_snap_len: r.pkv.max_snap_len,
                })
                .collect();

            let (p_hit, add_leader_snap) = self.pkv.admit(
                &mut self.backend,
                req.seq_no,
                slot,
                req.vision.is_some() || req.audio.is_some(),
                req.lora_key,
                &req.prompt_ids,
                &mut req.prefill_pos,
                &mut req.hist,
                &mut req.pkv,
                &views,
            );
            if p_hit > 0 {
                self.slot_info[slot].pos = p_hit;
                // Re-apply slot LoRA scales in case q4_pkv_restore called q4_slot_reset.
                if !req.lora_scales.is_empty() {
                    self.apply_req_lora(slot, &req.lora_scales);
                }
            }
            if let Some((lead_seq, pb)) = add_leader_snap {
                if let Some(lead) = self.prefilling.iter_mut().find(|r| r.seq_no == lead_seq) {
                    if !matches!(lead.pkv.max_snap_len, Some(cap) if pb > cap) {
                        lead.pkv.snaps.insert(pb);
                    }
                }
            }

            self.flux.emit(
                "slot_acquired",
                &[
                    ("req_id", json!(req.req_id)),
                    ("priority", json!(req.priority.label)),
                    ("slot_id", json!(slot)),
                    ("wait_ms", json!(wait_ms)),
                    ("cached_tokens", json!(p_hit)),
                    ("model", json!(self.model_id)),
                ],
            );

            self.prefilling.push(req);
        }

        for d in deferred {
            inbox.pending.push(d);
        }
    }

    fn prune_cancelled(&mut self) {
        if !self.prefilling.is_empty() {
            let mut keep = Vec::with_capacity(self.prefilling.len());
            let old = std::mem::take(&mut self.prefilling);
            for r in old {
                if r.is_cancelled() {
                    self.stats.cancelled_prefill += 1;
                    self.finish_req(r, Some("cancelled"));
                } else {
                    keep.push(r);
                }
            }
            self.prefilling = keep;
        }
        if !self.decoding.is_empty() {
            let mut alive = Vec::with_capacity(self.decoding.len());
            let old = std::mem::take(&mut self.decoding);
            for r in old {
                if r.is_cancelled() {
                    self.stats.cancelled_decode += 1;
                    self.finish_req(r, Some("cancelled"));
                } else {
                    alive.push(r);
                }
            }
            self.decoding = alive;
        }
    }

    fn pick_prefill_idx(&mut self) -> Option<usize> {
        if self.prefilling.is_empty() {
            return None;
        }
        let views: Vec<PrefillView<'_>> = self
            .prefilling
            .iter()
            .map(|r| PrefillView {
                seq_no: r.seq_no,
                slot: r.slot,
                is_interactive: r.is_interactive(),
                has_multimodal: r.vision.is_some() || r.audio.is_some(),
                lora_key: r.lora_key,
                prefill_pos: r.prefill_pos,
                prompt_ids: &r.prompt_ids,
                pkv_wait: r.pkv.wait_leader,
                max_snap_len: r.pkv.max_snap_len,
            })
            .collect();
        let boosted_leaders = PrefixKvPolicy::leaders_of_waiting_interactive(&views);

        // Determine runnable indices (polls async L2 NVMe rehydrations & leader-waiting followers)
        let mut runnable_indices = Vec::new();
        for idx in 0..self.prefilling.len() {
            let Some(slot) = self.prefilling[idx].slot else {
                continue;
            };
            if self.prefilling[idx].pkv.pending_l2.is_some() {
                let r = &mut self.prefilling[idx];
                match self.pkv.poll_pending_l2(
                    &mut self.backend,
                    slot,
                    r.lora_key,
                    &r.prompt_ids,
                    &mut r.prefill_pos,
                    &mut r.hist,
                    &mut r.pkv,
                ) {
                    L2PollOutcome::Pending => continue,
                    L2PollOutcome::Ready(restored) => {
                        if restored > 0 {
                            self.slot_info[slot].pos = restored;
                            if !r.lora_scales.is_empty() {
                                let scales = r.lora_scales.clone();
                                self.apply_req_lora(slot, &scales);
                            }
                        }
                    }
                }
            }
            let ok = if self.prefilling[idx].pkv.wait_leader.is_some() {
                // Borrow without conflicting with views by cloning only needed summary
                let lead_info: Vec<(u64, Option<usize>, usize)> = self
                    .prefilling
                    .iter()
                    .map(|r| (r.seq_no, r.slot, r.prefill_pos))
                    .collect();
                let (lead_seq, pb) = self.prefilling[idx].pkv.wait_leader.unwrap();
                let still_waiting = lead_info
                    .iter()
                    .find(|(s, _, _)| *s == lead_seq)
                    .map(|(_, sl, pp)| sl.is_some() && *pp < pb)
                    .unwrap_or(false);
                if still_waiting {
                    false
                } else {
                    let r = &mut self.prefilling[idx];
                    r.pkv.wait_leader = None;
                    if r.prefill_pos == 0 {
                        let restored = self.pkv.try_restore(
                            &mut self.backend,
                            slot,
                            r.lora_key,
                            &r.prompt_ids,
                            &mut r.prefill_pos,
                            &mut r.hist,
                            &mut r.pkv,
                        );
                        if restored > 0 {
                            self.slot_info[slot].pos = restored;
                            if !r.lora_scales.is_empty() {
                                let scales = r.lora_scales.clone();
                                self.apply_req_lora(slot, &scales);
                            }
                        } else {
                            self.pkv.stats.follower_fallbacks += 1;
                        }
                    }
                    true
                }
            } else {
                true
            };
            if ok {
                runnable_indices.push(idx);
            }
        }
        if runnable_indices.is_empty() {
            return None;
        }

        // Interactive (or leader of waiting interactive follower) ALWAYS goes first!
        if let Some(&idx) = runnable_indices
            .iter()
            .filter(|&&i| {
                self.prefilling[i].is_interactive()
                    || boosted_leaders.contains(&self.prefilling[i].seq_no)
            })
            .min_by_key(|&&i| (self.prefilling[i].priority.rank, self.prefilling[i].seq_no))
        {
            return Some(idx);
        }

        // Background prefills: shortest-remaining-first with aging
        let now = Instant::now();
        let aging = self.prefill_aging_tps;
        runnable_indices.into_iter().min_by(|&a, &b| {
            let ra = &self.prefilling[a];
            let rb = &self.prefilling[b];
            let sa = (ra.prompt_ids.len().saturating_sub(ra.prefill_pos) as f64)
                - aging * now.duration_since(ra.t_submit).as_secs_f64();
            let sb = (rb.prompt_ids.len().saturating_sub(rb.prefill_pos) as f64)
                - aging * now.duration_since(rb.t_submit).as_secs_f64();
            sa.total_cmp(&sb).then_with(|| ra.seq_no.cmp(&rb.seq_no))
        })
    }

    fn run_prefill_chunk(&mut self, idx: usize, chunk: usize) -> f64 {
        let mut req = self.prefilling.remove(idx);
        let Some(slot) = req.slot else {
            return 0.0;
        };
        let rem = req.prompt_ids.len().saturating_sub(req.prefill_pos);
        let take = self.pkv.clamp(&req.pkv, req.prefill_pos, chunk.min(rem));
        let sub_ids = &req.prompt_ids[req.prefill_pos..req.prefill_pos + take];
        let is_last = req.prefill_pos + take == req.prompt_ids.len();

        if self.backend.lora_is_global_scale() {
            self.apply_req_lora(slot, &req.lora_scales);
        }

        let t0 = Instant::now();
        let res = if let Err(err) = self.apply_moe_routing(req.moe_routing) {
            Err(err)
        } else if let Some(vis) = req.vision.as_mut() {
            let mut encode_err: Option<String> = None;
            if !vis.encoded {
                let mut combined: Vec<f32> = Vec::new();
                for img in &vis.raw_images {
                    match self.backend.encode_image_rgb(&img.chw, img.width, img.height) {
                        Ok((embd, nx, ny)) => {
                            if nx * ny != img.nx_exp * img.ny_exp {
                                encode_err = Some(format!(
                                    "mmproj_encode_rgb returned {} tokens, expected {}",
                                    nx * ny,
                                    img.nx_exp * img.ny_exp
                                ));
                                break;
                            }
                            combined.extend_from_slice(&embd);
                        }
                        Err(e) => {
                            encode_err = Some(e);
                            break;
                        }
                    }
                }
                if encode_err.is_none() {
                    vis.vis_embd = combined;
                    vis.raw_images.clear();
                    vis.encoded = true;
                }
            }
            if encode_err.is_none() {
                if let Some(aud) = req.audio.as_mut() {
                    if !aud.encoded {
                        let mut aud_combined: Vec<f32> = Vec::new();
                        for clip in &aud.raw_clips {
                            match self.backend.encode_mel(&clip.mel_f32, clip.n_mels, clip.n_frames) {
                                Ok((embd, n_toks)) => {
                                    if n_toks as usize != clip.n_toks_exp {
                                        encode_err = Some(format!(
                                            "audioproj encode_mel returned {n_toks} tokens, expected {}",
                                            clip.n_toks_exp
                                        ));
                                        break;
                                    }
                                    aud_combined.extend_from_slice(&embd);
                                }
                                Err(e) => {
                                    encode_err = Some(e);
                                    break;
                                }
                            }
                        }
                        if encode_err.is_none() {
                            vis.vis_embd.extend_from_slice(&aud_combined);
                            aud.raw_clips.clear();
                            aud.encoded = true;
                        }
                    }
                }
            }
            if let Some(e) = encode_err {
                Err(e)
            } else {
                let p0 = req.prefill_pos;
                let sub_ext = &vis.ext_row_ids[p0..p0 + take];
                let sub_thw = &vis.pos_thw_flat[3 * p0..3 * (p0 + take)];
                let r = self.backend.prefill_mm_chunk(
                    slot,
                    sub_ids,
                    &req.hist,
                    &vis.vis_embd,
                    sub_ext,
                    sub_thw,
                    p0,
                    is_last,
                );
                if is_last && r.is_ok() {
                    self.backend.set_slot_rope_delta(slot, vis.rope_delta);
                }
                r
            }
        } else {
            self.backend
                .prefill_chunk(slot, sub_ids, &req.hist, req.prefill_pos, is_last)
        };
        let dt = t0.elapsed().as_secs_f64();

        self.stats.prefill_chunks += 1;
        self.stats.prefill_tokens += take as u64;
        self.stats.prefill_gpu_s += dt;
        self.last_prefill_tps = ((take as f64 / dt.max(1e-6)) * 10.0).round() / 10.0;

        let greedy = match res {
            Ok(g) => g,
            Err(err) => {
                req.send_event(StreamEvent::Error(err));
                self.finish_req(req, Some("error"));
                return dt;
            }
        };

        let prev_hist_len = req.hist.len();
        req.hist.extend_from_slice(sub_ids);
        req.prefill_pos += take;
        self.pkv.after_chunk(
            &mut self.backend,
            slot,
            req.lora_key,
            &req.prompt_ids,
            req.prefill_pos,
            &mut req.pkv,
        );
        self.slot_info[slot].pos = req.prefill_pos;

        if self.spec_enabled && req.hist.len() > prev_hist_len {
            if req.drafter.is_none() {
                let mut d = self.make_req_drafter(req.prompt_ids.len() + req.max_new_tokens, slot);
                d.append(&mut self.backend, &req.hist);
                req.drafter = Some(d);
            } else if let Some(d) = req.drafter.as_mut() {
                let seen = d.n_seen();
                if seen < req.hist.len() {
                    d.append(&mut self.backend, &req.hist[seen..]);
                }
            }
        }

        if is_last {
            req.prefill_s = req
                .t_prefill_start
                .map(|t| t.elapsed().as_secs_f64())
                .unwrap_or(dt);

            let gpu_penalties_ok = self.backend.gpu_penalties_supported();
            let first_host_only = req.sampling.frequency_penalty.abs() > 1e-6
                || !req.sampling.logit_biases.is_empty()
                || (req.sampling.needs_host_sampling() && !gpu_penalties_ok);
            let first_gpu_ex = !first_host_only
                && gpu_penalties_ok
                && (req.sampling.has_penalties()
                    || req.sampling.top_k > 1
                    || req.sampling.min_p > 0.0
                    || req.sampling.seed.is_some());
            let first_tok = if first_host_only {
                let step_seed = match req.seed_state.as_mut() {
                    Some(st) => {
                        *st = st.wrapping_add(0x9E3779B97F4A7C15);
                        *st
                    }
                    None => self.next_seed(),
                };
                self.backend.sample_last_host(
                    greedy,
                    &req.sampling,
                    &req.hist,
                    &req.gen_ids,
                    step_seed,
                )
            } else if first_gpu_ex {
                let step_seed = match req.seed_state.as_mut() {
                    Some(st) => {
                        *st = st.wrapping_add(0x9E3779B97F4A7C15);
                        *st
                    }
                    None => self.next_seed(),
                };
                match self
                    .backend
                    .sample_last_gpu_ex(&req.sampling, &req.hist, step_seed)
                {
                    Ok(tok) => tok,
                    Err(err) => {
                        req.send_event(StreamEvent::Error(err));
                        self.finish_req(req, Some("error"));
                        return dt;
                    }
                }
            } else if req.sampling.effective_gpu_temperature() > 1e-5 {
                let seed = self.next_seed();
                self.backend.sample_last_gpu(
                    req.sampling.effective_gpu_temperature(),
                    req.sampling.top_p,
                    seed,
                )
            } else {
                greedy
            };

            req.t_decode_start = Some(Instant::now());
            req.decode_steps += 1;
            let has_multimodal = req.vision.is_some() || req.audio.is_some();
            let (finished, _) = self.emit_tokens_batch(&mut req, &[first_tok]);
            if finished {
                if self.pkv.is_anchor_token(first_tok) {
                    let snap_pos = req.hist.len();
                    self.pkv.snapshot_anchor_now(
                        &mut self.backend,
                        slot,
                        has_multimodal,
                        req.lora_key,
                        &req.hist,
                        snap_pos,
                        &mut req.pkv,
                    );
                }
                self.finish_req(req, None);
            } else {
                req.next_tok = first_tok;
                req.hist.push(first_tok);
                let target_len = req.hist.len();
                self.pkv
                    .arm_decode_anchor(has_multimodal, first_tok, target_len, &mut req.pkv);
                self.slot_info[slot].state = "decode".to_string();
                self.decoding.push(req);
            }
        } else {
            self.prefilling.push(req);
        }

        dt
    }

    fn try_spec_step(&mut self, req: &mut GenRequest) -> (bool, f64, bool) {
        let Some(slot) = req.slot else {
            return (false, 0.0, false);
        };
        let room = req.max_new_tokens.saturating_sub(req.gen_ids.len());
        if room <= 1 {
            return (false, 0.0, false);
        }
        if req.drafter.is_none() {
            let mut d = self.make_req_drafter(req.hist.len() + req.max_new_tokens, slot);
            d.append(&mut self.backend, &req.hist);
            req.drafter = Some(d);
        } else if let Some(d) = req.drafter.as_mut() {
            let seen = d.n_seen();
            if seen < req.hist.len() {
                d.append(&mut self.backend, &req.hist[seen..]);
            }
        }
        let k_req = (self.spec_k - 1).min(room - 1);
        let (draft, draft_dt) = {
            let d = req.drafter.as_mut().unwrap();
            d.propose(&mut self.backend, &self.dcut, k_req)
        };
        self.spec_stats.draft_gpu_s += draft_dt;
        if draft.is_empty() {
            return (false, draft_dt, false);
        }

        let mut toks = Vec::with_capacity(1 + draft.len());
        toks.push(req.next_tok);
        toks.extend_from_slice(&draft);
        let kw = toks.len();
        let pos = req.hist.len().saturating_sub(1);
        let eff_temp = req.sampling.effective_gpu_temperature();
        let seed = self.next_seed();
        let mut out_emit = [0i32; 16];

        let t0 = Instant::now();
        if self.backend.lora_is_global_scale() {
            self.apply_req_lora(slot, &req.lora_scales);
        }
        if let Err(err) = self.apply_moe_routing(req.moe_routing) {
            tracing::warn!(error = %err, "apply_moe_routing failed before spec_step");
            return (false, draft_dt, false);
        }
        let n = self.backend.spec_step(
            slot,
            &toks,
            &req.hist[..pos],
            pos,
            eff_temp,
            req.sampling.top_p,
            seed,
            &mut out_emit,
        );
        let dt = t0.elapsed().as_secs_f64();
        if n <= 0 {
            return (false, draft_dt + dt, false);
        }
        let n_u = (n as usize).min(16);
        self.spec_stats.spec_steps += 1;
        self.spec_stats.drafted += (kw - 1) as u64;
        self.spec_stats.accepted += (n_u - 1) as u64;
        self.spec_stats.emitted += n_u as u64;
        self.spec_stats.spec_gpu_s += dt;

        if let Some(d) = req.drafter.as_mut() {
            match d.last_source() {
                2 => self.spec_stats.idiom_steps += 1,
                4 => self.spec_stats.dflash2_steps += 1,
                5 => {
                    self.spec_stats.dflash2_steps += 1;
                    self.spec_stats.copy_steps += 1;
                }
                _ => {}
            }
            d.observe(&mut self.dcut, kw - 1, n_u - 1, dt * 1000.0);
        }

        self.stats.decode_steps += 1;
        self.stats.decode_gpu_s += dt;
        let step_tps = ((n_u as f64 / dt.max(1e-6)) * 100.0).round() / 100.0;
        self.last_single_tps = step_tps;
        self.last_batch_tps = step_tps;
        self.last_batch_size = 1;
        self.slot_info[slot].pos = pos + n_u;

        let burst = &out_emit[..n_u];
        let has_multimodal = req.vision.is_some() || req.audio.is_some();
        let (finished, n_kept) = self.emit_tokens_batch(req, burst);
        req.decode_steps += n_kept + usize::from(finished && n_kept < n_u);
        if !finished && n_kept > 0 {
            req.hist.extend_from_slice(&burst[..n_kept]);
            req.next_tok = burst[n_kept - 1];
            // GPU slot state holds `req.hist[..req.hist.len() - 1]` (last forwarded token is
            // `burst[n_kept - 2]` when `n_kept >= 2`); snapshot immediately if that token is an anchor.
            if n_kept >= 2 && self.pkv.is_anchor_token(burst[n_kept - 2]) {
                let snap_pos = req.hist.len() - 1;
                self.pkv.snapshot_anchor_now(
                    &mut self.backend,
                    slot,
                    has_multimodal,
                    req.lora_key,
                    &req.hist,
                    snap_pos,
                    &mut req.pkv,
                );
            }
            let target_len = req.hist.len();
            self.pkv
                .arm_decode_anchor(has_multimodal, req.next_tok, target_len, &mut req.pkv);
        } else if finished && n_kept + 1 == n_u && self.pkv.is_anchor_token(burst[n_kept]) {
            // Bonus token was a stop anchor (e.g. <|im_end|>): slot state holds exact committed prefix.
            req.hist.extend_from_slice(&burst[..n_kept]);
            let snap_pos = req.hist.len();
            self.pkv.snapshot_anchor_now(
                &mut self.backend,
                slot,
                has_multimodal,
                req.lora_key,
                &req.hist,
                snap_pos,
                &mut req.pkv,
            );
        }
        (true, draft_dt + dt, finished)
    }

    fn publish_snapshot(&mut self) {
        let (kv_used, kv_tot) = self.backend.kv_stats();
        let now = Instant::now();
        for (sid, info) in self.slot_info.iter_mut().enumerate() {
            if let Some(acq) = self.slot_acquired_at[sid] {
                info.age_s = (now.duration_since(acq).as_secs_f64() * 100.0).round() / 100.0;
            }
        }
        let (pending_interactive, pending_background, queued_by_priority) = {
            let (lock, _) = &*self.inbox;
            let inbox = lock.lock();
            let mut p_int = 0usize;
            let mut p_bg = 0usize;
            let mut by_prio = HashMap::new();
            for lbl in PRIORITY_LABELS {
                by_prio.insert(lbl.to_string(), 0usize);
            }
            for item in inbox.pending.iter() {
                if item.0.is_interactive() {
                    p_int += 1;
                } else {
                    p_bg += 1;
                }
                *by_prio.entry(item.0.priority.label.clone()).or_insert(0) += 1;
            }
            (p_int, p_bg, by_prio)
        };

        let prefilling: Vec<PrefillEntrySnapshot> = self
            .prefilling
            .iter()
            .filter_map(|r| {
                r.slot.map(|slot| PrefillEntrySnapshot {
                    slot,
                    priority: r.priority.rank,
                    priority_label: r.priority.label.clone(),
                    pos: r.prefill_pos,
                    n_prompt: r.prompt_ids.len(),
                })
            })
            .collect();
        let decoding_interactive = self.decoding.iter().filter(|r| r.is_interactive()).count();

        let snap = SchedulerSnapshot {
            slots: self.slot_info.clone(),
            kv_pages_used: kv_used,
            kv_pages_total: kv_tot,
            pending_interactive,
            pending_background,
            queued_by_priority,
            prefilling,
            decoding: self.decoding.len(),
            decoding_interactive,
            last_single_tps: self.last_single_tps,
            last_batch_tps: self.last_batch_tps,
            last_batch_size: self.last_batch_size,
            last_prefill_tps: self.last_prefill_tps,
            stats: self.stats.clone(),
            prefix_kv: self.pkv.stats_json(&self.backend),
            speculative: self
                .spec_stats
                .to_json(self.spec_enabled, self.spec_k, &self.spec_drafter),
            active_moe_routing: self.active_moe_routing,
            loop_steer: self.loop_steer_stats.to_health_json(&self.loop_steer_cfg),
            ple_io: self.backend.ple_io_json(),
        };
        *self.snapshot.write() = snap;
    }

    fn run_loop(&mut self) {
        let mut c_slots = [0i32; MAX_BATCH];
        let mut c_toks = [0i32; MAX_BATCH];
        let mut c_pos = [0i32; MAX_BATCH];
        let mut c_temps = [0.0f32; MAX_BATCH];
        let mut c_top_ps = [0.0f32; MAX_BATCH];
        let mut c_seeds = [0u64; MAX_BATCH];
        let mut c_out = [0i32; MAX_BATCH];

        loop {
            self.process_admin_cmds();
            self.admit_pending();
            self.prune_cancelled();

            if self.prefilling.is_empty() && self.decoding.is_empty() {
                self.bg_credit = 0.0;
                self.publish_snapshot();
                let (lock, cv) = &*self.inbox;
                let mut inbox = lock.lock();
                if inbox.stop {
                    break;
                }
                if inbox.pending.is_empty() && inbox.admin_cmds.is_empty() {
                    cv.wait_for(&mut inbox, Duration::from_millis(25));
                }
                if inbox.stop {
                    break;
                }
                continue;
            }

            {
                let (lock, _) = &*self.inbox;
                if lock.lock().stop {
                    break;
                }
            }

            let mut tick_gpu_s = 0.0f64;

            // 1. At most ONE bounded prefill chunk per scheduler tick (interactive preempts background)
            if let Some(pf_idx) = self.pick_prefill_idx() {
                let pf_interactive = self.prefilling[pf_idx].is_interactive();
                let has_bg_prefill = self.prefilling.iter().any(|r| !r.is_interactive());
                if pf_interactive && has_bg_prefill {
                    self.stats.preempted_bg_prefills += 1;
                }

                if pf_interactive || self.decoding.is_empty() {
                    let dt = self.run_prefill_chunk(pf_idx, self.prefill_chunk);
                    tick_gpu_s += dt;
                    if self.decoding.is_empty() {
                        self.bg_credit = 0.0;
                    }
                } else if self.bg_credit >= 0.0 {
                    let dt = self.run_prefill_chunk(pf_idx, self.prefill_chunk_busy);
                    tick_gpu_s += dt;
                    self.bg_credit -= dt;
                } else {
                    self.stats.preempted_bg_prefills += 1;
                }
            }

            // 2. Step active decoding slots (speculative B=1 branch OR batched GPU/host decode)
            if !self.decoding.is_empty() {
                if self.decoding.len() > MAX_BATCH {
                    self.decoding
                        .sort_by_key(|r| (r.priority.rank, r.seq_no));
                }
                let batch_len = self.decoding.len().min(MAX_BATCH);
                let mut handled_spec = false;

                if self.spec_enabled
                    && batch_len <= self.spec_max_batch
                    && batch_len == 1
                    && !self.decoding[0].sampling.needs_host_sampling()
                    && !self.decoding[0].loop_steer.needs_non_spec_step()
                    && !self.decoding[0].pkv.has_pending_anchor()
                {
                    let mut req = self.decoding.remove(0);
                    let req_interactive = req.is_interactive();
                    let (handled, dt, finished) = self.try_spec_step(&mut req);
                    tick_gpu_s += dt;
                    if handled {
                        handled_spec = true;
                        if finished {
                            self.finish_req(req, None);
                        } else {
                            self.decoding.insert(0, req);
                        }
                        if self.prefilling.iter().any(|r| !r.is_interactive()) {
                            let share = if req_interactive {
                                self.bg_prefill_share_interactive
                            } else {
                                self.bg_prefill_share
                            };
                            self.bg_credit =
                                (self.bg_credit + dt * share / (1.0 - share)).min(1.0);
                        }
                    } else {
                        self.decoding.insert(0, req);
                    }
                }

                if !handled_spec {
                    if self.spec_enabled {
                        self.spec_stats.plain_steps += 1;
                    }
                    let batch_all: Vec<Box<GenRequest>> =
                        self.decoding.drain(..batch_len).collect();

                    // Group active decoding requests by homogeneous MoE routing profile (and by
                    // active LoRA signature on global-scale backends such as Bonsai/Qwen3.5) so
                    // mixed concurrent batches always run with exact routing and LoRA scales.
                    let global_lora = self.backend.lora_is_global_scale();
                    let mut routing_groups: Vec<(MoeRoutingConfig, u64, Vec<Box<GenRequest>>)> =
                        Vec::new();
                    for r in batch_all {
                        let lk = if global_lora { r.lora_key } else { 0 };
                        if let Some((_, _, grp)) = routing_groups
                            .iter_mut()
                            .find(|(cfg, k, _)| *cfg == r.moe_routing && *k == lk)
                        {
                            grp.push(r);
                        } else {
                            routing_groups.push((r.moe_routing, lk, vec![r]));
                        }
                    }

                    let mut still_alive = Vec::with_capacity(batch_len);
                    for (group_routing, _group_lk, mut batch) in routing_groups {
                        if global_lora {
                            let sl = batch[0].slot.unwrap_or(0);
                            let scales = batch[0].lora_scales.clone();
                            self.apply_req_lora(sl, &scales);
                        }
                        let g_len = batch.len();
                        let mut eff_sampling: Vec<Option<SamplingParams>> =
                            Vec::with_capacity(g_len);
                        for r in batch.iter_mut() {
                            eff_sampling.push(r.loop_steer.next_escape_sampling(&r.sampling));
                        }
                        let gpu_penalties_ok = self.backend.gpu_penalties_supported();
                        let use_host_sample = batch.iter().enumerate().any(|(bi, r)| {
                            let sp = eff_sampling[bi].as_ref().unwrap_or(&r.sampling);
                            sp.frequency_penalty.abs() > 1e-6
                                || !sp.logit_biases.is_empty()
                                || (sp.needs_host_sampling() && !gpu_penalties_ok)
                        });
                        let use_gpu_ex = !use_host_sample
                            && gpu_penalties_ok
                            && batch.iter().enumerate().any(|(bi, r)| {
                                let sp = eff_sampling[bi].as_ref().unwrap_or(&r.sampling);
                                sp.has_penalties()
                                    || sp.top_k > 1
                                    || sp.min_p > 0.0
                                    || sp.seed.is_some()
                            });

                        for (bi, r) in batch.iter_mut().enumerate() {
                            let sp = eff_sampling[bi].as_ref().unwrap_or(&r.sampling);
                            c_slots[bi] = r.slot.unwrap_or(0) as i32;
                            c_toks[bi] = r.next_tok;
                            c_pos[bi] = r.hist.len().saturating_sub(1) as i32;
                            c_temps[bi] = sp.effective_gpu_temperature();
                            c_top_ps[bi] = sp.top_p;
                            c_seeds[bi] = if let Some(st) = r.seed_state.as_mut() {
                                *st = st.wrapping_add(0x9E3779B97F4A7C15);
                                *st
                            } else {
                                self.next_seed()
                            };
                        }

                        let t0 = Instant::now();
                        let rc = if let Err(err) = self.apply_moe_routing(group_routing) {
                            Err(err)
                        } else if use_host_sample {
                            let hists: Vec<&[i32]> =
                                batch.iter().map(|r| r.hist.as_slice()).collect();
                            let params: Vec<&SamplingParams> = batch
                                .iter()
                                .enumerate()
                                .map(|(bi, r)| eff_sampling[bi].as_ref().unwrap_or(&r.sampling))
                                .collect();
                            let gen_ids: Vec<&[i32]> =
                                batch.iter().map(|r| r.gen_ids.as_slice()).collect();
                            self.backend.batch_decode_host_sampled(
                                &c_slots[..g_len],
                                &c_toks[..g_len],
                                &c_pos[..g_len],
                                &hists,
                                &params,
                                &gen_ids,
                                &c_seeds[..g_len],
                                &mut c_out[..g_len],
                            )
                        } else if use_gpu_ex {
                            let hists: Vec<&[i32]> =
                                batch.iter().map(|r| r.hist.as_slice()).collect();
                            let params: Vec<&SamplingParams> = batch
                                .iter()
                                .enumerate()
                                .map(|(bi, r)| eff_sampling[bi].as_ref().unwrap_or(&r.sampling))
                                .collect();
                            self.backend.batch_decode_sampled_ex(
                                &c_slots[..g_len],
                                &c_toks[..g_len],
                                &c_pos[..g_len],
                                &hists,
                                &params,
                                &c_temps[..g_len],
                                &c_top_ps[..g_len],
                                &c_seeds[..g_len],
                                &mut c_out[..g_len],
                            )
                        } else {
                            let hists: Vec<&[i32]> =
                                batch.iter().map(|r| r.hist.as_slice()).collect();
                            self.backend.batch_decode_sampled(
                                &c_slots[..g_len],
                                &c_toks[..g_len],
                                &c_pos[..g_len],
                                &hists,
                                &c_temps[..g_len],
                                &c_top_ps[..g_len],
                                &c_seeds[..g_len],
                                &mut c_out[..g_len],
                            )
                        };
                        let step_s = t0.elapsed().as_secs_f64().max(1e-6);
                        tick_gpu_s += step_s;
                        self.stats.decode_steps += 1;
                        self.stats.decode_gpu_s += step_s;

                        if let Err(err) = rc {
                            for r in batch {
                                r.send_event(StreamEvent::Error(err.clone()));
                                self.finish_req(r, Some("error"));
                            }
                        } else {
                            if g_len == 1 {
                                self.last_single_tps = ((1.0 / step_s) * 100.0).round() / 100.0;
                            }
                            self.last_batch_tps =
                                ((g_len as f64 / step_s) * 100.0).round() / 100.0;
                            self.last_batch_size = g_len;

                            if self.prefilling.iter().any(|r| !r.is_interactive()) {
                                let any_inter = batch.iter().any(|r| r.is_interactive());
                                let share = if any_inter {
                                    self.bg_prefill_share_interactive
                                } else {
                                    self.bg_prefill_share
                                };
                                self.bg_credit =
                                    (self.bg_credit + step_s * share / (1.0 - share)).min(1.0);
                            }

                            for (bi, mut r) in batch.into_iter().enumerate() {
                                r.decode_steps += 1;
                                let has_multimodal = r.vision.is_some() || r.audio.is_some();
                                if let Some(slot) = r.slot {
                                    self.slot_info[slot].pos = r.hist.len();
                                    // GPU slot now holds exact GDN/SWA state through `r.next_tok`
                                    // (`r.hist[..r.hist.len()]`). Flush any armed decode-time anchor
                                    // snapshot before advancing or resetting the slot.
                                    self.pkv.flush_pending_anchor(
                                        &mut self.backend,
                                        slot,
                                        has_multimodal,
                                        r.lora_key,
                                        &r.hist,
                                        &mut r.pkv,
                                    );
                                }
                                // Substitute queued reflection-pivot or clean-EOS token AFTER
                                // decode_batch has updated the KV cache for the previous r.next_tok.
                                let tok_id = r.loop_steer.pop_forced().unwrap_or(c_out[bi]);
                                let (finished, _) = self.emit_tokens_batch(&mut r, &[tok_id]);
                                if finished {
                                    // If finishing on a stop anchor (e.g. <|im_end|>), snapshot
                                    // the exact completed-turn GDN/SWA state before slot_reset.
                                    if let Some(slot) = r.slot {
                                        if self.pkv.is_anchor_token(tok_id) {
                                            let snap_pos = r.hist.len();
                                            self.pkv.snapshot_anchor_now(
                                                &mut self.backend,
                                                slot,
                                                has_multimodal,
                                                r.lora_key,
                                                &r.hist,
                                                snap_pos,
                                                &mut r.pkv,
                                            );
                                        }
                                    }
                                    self.finish_req(r, None);
                                } else {
                                    r.next_tok = tok_id;
                                    r.hist.push(tok_id);
                                    let target_len = r.hist.len();
                                    self.pkv.arm_decode_anchor(
                                        has_multimodal,
                                        tok_id,
                                        target_len,
                                        &mut r.pkv,
                                    );
                                    still_alive.push(r);
                                }
                            }
                        }
                    }
                    still_alive.append(&mut self.decoding);
                    self.decoding = still_alive;
                }
            }

            if tick_gpu_s > self.stats.max_tick_gpu_s {
                self.stats.max_tick_gpu_s = tick_gpu_s;
            }
            self.publish_snapshot();
            if tick_gpu_s == 0.0 && self.decoding.is_empty() && !self.prefilling.is_empty() {
                // Only async L2 NVMe rehydrations or waiting followers are in flight: yield briefly
                // instead of spinning 100% CPU while disk I/O finishes on the worker pool.
                let (lock, cv) = &*self.inbox;
                let mut inbox = lock.lock();
                if !inbox.stop && inbox.pending.is_empty() && inbox.admin_cmds.is_empty() {
                    cv.wait_for(&mut inbox, Duration::from_millis(2));
                }
            }
        }

        // Graceful shutdown: drain remaining requests cleanly
        let prefill_rem = std::mem::take(&mut self.prefilling);
        for r in prefill_rem {
            self.finish_req(r, Some("cancelled"));
        }
        let decode_rem = std::mem::take(&mut self.decoding);
        for r in decode_rem {
            self.finish_req(r, Some("cancelled"));
        }
        self.publish_snapshot();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{MockBackend, MockTokenizer};
    use crate::config::KvQuant;

    fn test_scheduler(prefill_chunk: usize, prefill_delay_ms: u64) -> Arc<ContinuousBatchScheduler> {
        let backend = MockBackend::new(4, 16384, 512, KvQuant::Tq2, 1, prefill_delay_ms, true);
        let tok = Arc::new(MockTokenizer::default());
        let cfg = SchedulerConfig {
            model_id: "test-pkv".to_string(),
            extra_aliases: Vec::new(),
            prefill_chunk,
            prefill_chunk_busy: prefill_chunk,
            interactive_slots: 1,
            bg_prefill_share: 0.5,
            bg_prefill_share_interactive: 0.2,
            prefill_aging_tps: 64.0,
            spec: SpecConfig {
                enabled: false,
                drafter: "sam".to_string(),
                k: 4,
                min_ngram: 2,
                max_ngram: 4,
                max_batch: 1,
                idioms: false,
            },
            pkv: PkvConfig {
                enabled: true,
                max_entries: 8,
                min_tokens: 128,
            },
            loop_steer: LoopSteerConfig::default(),
        };
        ContinuousBatchScheduler::spawn(backend, tok, cfg)
    }

    fn make_params(prompt_ids: Vec<i32>, pkv_max_snap_pos: Option<usize>) -> SubmitParams {
        SubmitParams {
            prompt_ids,
            max_new_tokens: 2,
            sampling: SamplingParams::default(),
            stop_strs: Vec::new(),
            priority: PrioritySpec::default(),
            vision: None,
            audio: None,
            lora_scales: Vec::new(),
            moe_routing: MoeRoutingConfig::default(),
            enable_thinking: false,
            loop_steer_enabled: false,
            pkv_max_snap_pos,
        }
    }

    async fn wait_done(mut handle: RequestHandle) -> DoneStats {
        while let Some(ev) = handle.rx.recv().await {
            match ev {
                StreamEvent::Done(done) => return done,
                StreamEvent::Error(err) => panic!("unexpected scheduler error: {err}"),
                StreamEvent::Delta(_) => {}
            }
        }
        panic!("request stream closed before Done");
    }

    #[tokio::test]
    async fn scheduler_concurrent_ephemeral_recall_clamps_leader_snap() {
        // Case 1: 128-token clean conversation prefix + 96 identical ephemeral recall tokens
        // (lcp_len == 224). Unclamped in-flight dedupe would insert pb = 192 (recall pollution);
        // clamped dedupe MUST cap snapshots at 128 and NEVER cache recall tokens.
        let sched = test_scheduler(64, 30);

        let mut lead_prompt: Vec<i32> = (0..128).collect();
        lead_prompt.extend(10_000..10_096);
        lead_prompt.extend(20_000..20_026);

        let mut foll_prompt: Vec<i32> = (0..128).collect();
        foll_prompt.extend(10_000..10_096);
        foll_prompt.extend(30_000..30_026);

        let h_lead = sched.submit(make_params(lead_prompt.clone(), Some(128)));
        let h_foll = sched.submit(make_params(foll_prompt.clone(), Some(128)));

        let (done_lead, done_foll) = tokio::join!(wait_done(h_lead), wait_done(h_foll));
        assert_eq!(done_lead.cached_tokens, 0);
        assert_eq!(done_foll.cached_tokens, 128);
        assert_eq!(sched.snapshot().prefix_kv["policy_inserts"], json!(1));

        // Probe sharing the full 224 tokens (clean + recall) MUST hit only 128, NEVER 192.
        let mut probe_prompt: Vec<i32> = (0..128).collect();
        probe_prompt.extend(10_000..10_096);
        probe_prompt.extend(40_000..40_026);
        let done_probe = wait_done(sched.submit(make_params(probe_prompt, None))).await;
        assert_eq!(done_probe.cached_tokens, 128);
        sched.shutdown();

        // Case 2: 96-token clean prefix (< min_tokens 128) + 128 identical recall tokens
        // (lcp_len == 224). Neither leader nor follower may insert any snapshot into Prefix-KV.
        let sched2 = test_scheduler(64, 30);
        let mut short_lead: Vec<i32> = (1000..1096).collect();
        short_lead.extend(10_000..10_128);
        short_lead.extend(20_000..20_026);

        let mut short_foll: Vec<i32> = (1000..1096).collect();
        short_foll.extend(10_000..10_128);
        short_foll.extend(30_000..30_026);

        let h1 = sched2.submit(make_params(short_lead, Some(96)));
        let h2 = sched2.submit(make_params(short_foll, Some(96)));
        let (d1, d2) = tokio::join!(wait_done(h1), wait_done(h2));
        assert_eq!(d1.cached_tokens, 0);
        assert_eq!(d2.cached_tokens, 0);

        let mut short_probe: Vec<i32> = (1000..1096).collect();
        short_probe.extend(10_000..10_128);
        short_probe.extend(40_000..40_026);
        let d_probe = wait_done(sched2.submit(make_params(short_probe, Some(96)))).await;
        assert_eq!(d_probe.cached_tokens, 0);
        let snap2 = sched2.snapshot();
        assert_eq!(snap2.prefix_kv["policy_followers"], json!(0));
        assert_eq!(snap2.prefix_kv["policy_inserts"], json!(0));
        sched2.shutdown();
    }

    #[tokio::test]
    async fn scheduler_decode_time_anchor_snapshots_hit_on_subsequent_turn() {
        use crate::backend::format_basic_qwen4_messages;
        use crate::prefix_kv::PrefixKvOps;
        use crate::speculative::SpecBackendOps;

        const TOK_IM_END: i32 = 256;
        const TOK_TOOL_CALL: i32 = 300;
        const TOK_TOOL_CALL_END: i32 = 301;
        const TOK_THINK_END: i32 = 302;

        struct AnchorMockTokenizer {
            stop_ids: Vec<i32>,
        }
        impl PromptTokenizer for AnchorMockTokenizer {
            fn format_chat_messages(
                &self,
                messages: &[Value],
                enable_thinking: bool,
                tools: Option<&[Value]>,
            ) -> Result<String, String> {
                Ok(format_basic_qwen4_messages(messages, enable_thinking, tools))
            }
            fn encode(&self, text: &str) -> Vec<i32> {
                match text {
                    "<tool_call>" => vec![TOK_TOOL_CALL],
                    "</tool_call>" => vec![TOK_TOOL_CALL_END],
                    "</think>" => vec![TOK_THINK_END],
                    "<|im_end|>" => vec![TOK_IM_END],
                    _ => text.as_bytes().iter().map(|&b| b as i32).collect(),
                }
            }
            fn decode_token_inc(&self, tok_id: i32, dec: &mut IncrementalUtf8Decoder) -> String {
                match tok_id {
                    TOK_IM_END => dec.push_special("<|im_end|>"),
                    TOK_TOOL_CALL => dec.push_special("<tool_call>"),
                    TOK_TOOL_CALL_END => dec.push_special("</tool_call>"),
                    TOK_THINK_END => dec.push_special("</think>"),
                    0..=255 => dec.push_bytes(&[tok_id as u8]),
                    _ => dec.push_bytes(b"?"),
                }
            }
            fn eos_id(&self) -> i32 {
                TOK_IM_END
            }
            fn stop_ids(&self) -> &[i32] {
                &self.stop_ids
            }
        }

        struct AnchorScriptBackend {
            inner: MockBackend,
            script: Vec<i32>,
            cursors: Vec<usize>,
        }
        impl AnchorScriptBackend {
            fn next_tok(&mut self, slot: usize) -> i32 {
                let c = self.cursors[slot];
                if c < self.script.len() {
                    self.cursors[slot] = c + 1;
                    self.script[c]
                } else {
                    TOK_IM_END
                }
            }
        }
        impl PrefixKvOps for AnchorScriptBackend {
            fn pkv_enabled(&self) -> bool {
                self.inner.pkv_enabled()
            }
            fn pkv_lora_keyed(&self) -> bool {
                self.inner.pkv_lora_keyed()
            }
            fn pkv_lookup(&self, ids: &[i32], max_p: usize, lora_key: u64) -> Option<(usize, i32)> {
                self.inner.pkv_lookup(ids, max_p, lora_key)
            }
            fn pkv_restore(&mut self, entry_id: i32, slot: usize) -> i32 {
                self.inner.pkv_restore(entry_id, slot)
            }
            fn pkv_insert(&mut self, slot: usize, ids: &[i32], p: usize, lora_key: u64) -> i32 {
                self.inner.pkv_insert(slot, ids, p, lora_key)
            }
            fn pkv_stats(&self) -> Option<[i64; 16]> {
                self.inner.pkv_stats()
            }
        }
        impl SpecBackendOps for AnchorScriptBackend {
            fn spec_available(&self) -> bool {
                false
            }
            fn df2_ready(&self) -> bool {
                false
            }
            fn sam_available(&self) -> bool {
                false
            }
            fn df2_propose(
                &mut self,
                _: usize,
                _: i32,
                _: usize,
                _: usize,
                _: &mut [i32; 16],
                _: &mut [f32; 16],
            ) -> i32 {
                0
            }
            fn sam_create(&mut self, _: usize) -> Option<usize> {
                None
            }
            fn sam_free(&mut self, _: usize) {}
            fn sam_reset(&mut self, _: usize) {}
            fn sam_append(&mut self, _: usize, _: &[i32]) -> i32 {
                0
            }
            fn sam_propose(
                &mut self,
                _: usize,
                _: usize,
                _: usize,
                _: f32,
                _: &mut [i32; 32],
                _: &mut [i32; 3],
            ) -> i32 {
                0
            }
        }
        impl InferenceBackend for AnchorScriptBackend {
            fn info(&self) -> &EngineInfo {
                self.inner.info()
            }
            fn kv_stats(&self) -> (usize, usize) {
                self.inner.kv_stats()
            }
            fn ple_io_json(&self) -> Value {
                self.inner.ple_io_json()
            }
            fn slot_reset(&mut self, slot: usize) {
                self.inner.slot_reset(slot);
                if let Some(c) = self.cursors.get_mut(slot) {
                    *c = 0;
                }
            }
            fn prefill_chunk(
                &mut self,
                slot: usize,
                tokens: &[i32],
                hist_prefix: &[i32],
                start_pos: usize,
                is_last: bool,
            ) -> Result<i32, String> {
                let _ = self
                    .inner
                    .prefill_chunk(slot, tokens, hist_prefix, start_pos, is_last)?;
                if is_last {
                    self.cursors[slot] = 0;
                    Ok(self.next_tok(slot))
                } else {
                    Ok(0)
                }
            }
            fn sample_last_gpu(&mut self, _: f32, _: f32, _: u64) -> i32 {
                TOK_IM_END
            }
            fn sample_last_host(
                &mut self,
                greedy_id: i32,
                _: &SamplingParams,
                _: &[i32],
                _: &[i32],
                _: u64,
            ) -> i32 {
                greedy_id
            }
            fn batch_decode_sampled(
                &mut self,
                slots: &[i32],
                _: &[i32],
                _: &[i32],
                _: &[&[i32]],
                _: &[f32],
                _: &[f32],
                _: &[u64],
                out_ids: &mut [i32],
            ) -> Result<(), String> {
                for (bi, &sl) in slots.iter().enumerate() {
                    out_ids[bi] = self.next_tok(sl as usize);
                }
                Ok(())
            }
            fn batch_decode_host_sampled(
                &mut self,
                slots: &[i32],
                toks: &[i32],
                positions: &[i32],
                hists: &[&[i32]],
                _: &[&SamplingParams],
                _: &[&[i32]],
                seeds: &[u64],
                out_ids: &mut [i32],
            ) -> Result<(), String> {
                let z = vec![0.0f32; slots.len()];
                let o = vec![1.0f32; slots.len()];
                self.batch_decode_sampled(slots, toks, positions, hists, &z, &o, seeds, out_ids)
            }
            fn spec_init(&mut self, _: usize) -> bool {
                false
            }
            fn spec_step(
                &mut self,
                _: usize,
                _: &[i32],
                _: &[i32],
                _: usize,
                _: f32,
                _: f32,
                _: u64,
                _: &mut [i32; 16],
            ) -> i32 {
                0
            }
        }

        let script = vec![
            65,
            66,
            TOK_THINK_END, // pos 73 (off 64-tok boundary!)
            67,
            68,
            69,
            70,
            TOK_TOOL_CALL, // pos 78
            71,
            72,
            TOK_TOOL_CALL_END, // pos 81
            73,
            TOK_IM_END, // stop anchor snapshots completed turn at pos 82
        ];
        let backend = AnchorScriptBackend {
            inner: MockBackend::new(4, 16384, 512, KvQuant::Tq2, 0, 0, true),
            script,
            cursors: vec![0; 4],
        };
        let tok = Arc::new(AnchorMockTokenizer {
            stop_ids: vec![TOK_IM_END],
        });
        let cfg = SchedulerConfig {
            model_id: "test-pkv-anchor".to_string(),
            extra_aliases: Vec::new(),
            prefill_chunk: 64,
            prefill_chunk_busy: 64,
            interactive_slots: 1,
            bg_prefill_share: 0.5,
            bg_prefill_share_interactive: 0.2,
            prefill_aging_tps: 64.0,
            spec: SpecConfig {
                enabled: false,
                drafter: "sam".to_string(),
                k: 4,
                min_ngram: 2,
                max_ngram: 4,
                max_batch: 1,
                idioms: false,
            },
            pkv: PkvConfig {
                enabled: true,
                max_entries: 8,
                min_tokens: 128,
            },
            loop_steer: LoopSteerConfig::default(),
        };
        let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);

        let prompt_t1: Vec<i32> = (10..80).collect(); // 70 tokens (< min_tokens=128)
        let mut p1 = make_params(prompt_t1.clone(), None);
        p1.max_new_tokens = 32;
        let d1 = wait_done(sched.submit(p1)).await;
        assert_eq!(d1.cached_tokens, 0);
        assert_eq!(d1.finish_reason, "stop");

        // Turn 2a: agent rewrites continuation right after `</think>` (exact mid-block anchor pos 73!)
        let mut prompt_t2a = prompt_t1.clone();
        prompt_t2a.extend_from_slice(&[65, 66, TOK_THINK_END, 90, 91, 92]);
        let d2a = wait_done(sched.submit(make_params(prompt_t2a, None))).await;
        assert_eq!(d2a.cached_tokens, 73);

        // Turn 2b: agent rewrites payload right after `<tool_call>` (exact mid-block anchor pos 78!)
        let mut prompt_t2b = prompt_t1.clone();
        prompt_t2b.extend_from_slice(&[65, 66, TOK_THINK_END, 67, 68, 69, 70, TOK_TOOL_CALL, 95, 96]);
        let d2b = wait_done(sched.submit(make_params(prompt_t2b, None))).await;
        assert_eq!(d2b.cached_tokens, 78);

        // Turn 2c: agent continues after full Turn 1 (`<|im_end|>` turn-end anchor at pos 82!)
        let mut prompt_t2c = prompt_t1.clone();
        prompt_t2c.extend_from_slice(&[
            65,
            66,
            TOK_THINK_END,
            67,
            68,
            69,
            70,
            TOK_TOOL_CALL,
            71,
            72,
            TOK_TOOL_CALL_END,
            73,
            99,
            100,
        ]);
        let d2c = wait_done(sched.submit(make_params(prompt_t2c, None))).await;
        assert_eq!(d2c.cached_tokens, 82);

        let snap = sched.snapshot();
        assert_eq!(snap.prefix_kv["anchors_enabled"], json!(true));
        assert_eq!(snap.prefix_kv["policy_anchor_inserts"], json!(4));
        assert_eq!(snap.prefix_kv["policy_anchor_hits"], json!(3));
        sched.shutdown();
    }
}
