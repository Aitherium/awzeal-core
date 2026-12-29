//! Live CUDA `Qwen4Engine` adapter over `zeal-ffi` (`libawzeal_qwen4_v2.so`).
//!
//! Exclusively owned by the dedicated GPU OS thread (`awzeal-gpu-sched`).
//! Zero Python, zero Tokio locks across CUDA launches, zero per-step heap allocations.

use crate::backend::{EngineInfo, InferenceBackend, MoeRoutingConfig, PromptTokenizer, SamplingParams};
use crate::config::{Cli, KvQuant, PkvConfig, PleMode, SpecConfig};
use crate::prefix_kv::{
    L2FetchResult, PKV_PAGE, PendingL2Rehydrate, PrefixKvOps, pkv_hash_block, pkv_l2_blob_key,
    pkv_l2_root_key, pkv_seed_hash,
};
use crate::speculative::SpecBackendOps;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{Sender, SyncSender, TrySendError, channel, sync_channel};
use std::time::Instant;
use zeal_ffi::kv_3fs::{
    AWZEAL_3FS_FLAG_SYNC_ON_WRITE, DEFAULT_3FS_KV_LIB_PATH, ThreeFsDetectInfo, ThreeFsKvLib,
    ThreeFsKvStore, ThreeFsReadMode,
};
use zeal_ffi::{
    ChatMessage, EngineConfig, IncrementalUtf8Decoder, Q4_MAX_BATCH, Qwen4Engine,
    Qwen4Tokenizer, SamDrafter as FfiSamDrafter, SamplerScratch,
    SamplingParams as FfiSamplingParams, format_mistral3_messages, format_qwen4_messages,
    format_superintelligence_messages, sample_logits_f32_with_scratch,
};

fn to_ffi_kv(kv: KvQuant) -> zeal_ffi::KvQuant {
    match kv {
        KvQuant::Fp16 => zeal_ffi::KvQuant::Fp16,
        KvQuant::Tq2 => zeal_ffi::KvQuant::Tq2,
        KvQuant::Tq3 => zeal_ffi::KvQuant::Tq3,
        KvQuant::K16v3 => zeal_ffi::KvQuant::K16V3,
    }
}

fn from_ffi_kv(kv: zeal_ffi::KvQuant) -> KvQuant {
    match kv {
        zeal_ffi::KvQuant::Fp16 => KvQuant::Fp16,
        zeal_ffi::KvQuant::Tq2 => KvQuant::Tq2,
        zeal_ffi::KvQuant::Tq3 => KvQuant::Tq3,
        zeal_ffi::KvQuant::K16V3 => KvQuant::K16v3,
    }
}

fn to_ffi_ple(mode: PleMode, no_ple_ram: bool) -> zeal_ffi::PleMode {
    if no_ple_ram && mode == PleMode::Auto {
        return zeal_ffi::PleMode::Mmap;
    }
    match mode {
        PleMode::Auto => zeal_ffi::PleMode::Auto,
        PleMode::Ram => zeal_ffi::PleMode::Ram,
        PleMode::SsdLru => zeal_ffi::PleMode::SsdLru,
        PleMode::Mmap => zeal_ffi::PleMode::Mmap,
    }
}

fn to_ffi_sampling(p: &SamplingParams) -> FfiSamplingParams {
    FfiSamplingParams {
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k,
        min_p: p.min_p,
        repetition_penalty: p.repetition_penalty,
        presence_penalty: p.presence_penalty,
        frequency_penalty: p.frequency_penalty,
        seed: p.seed,
    }
}

/// Thread-safe wrapper around `zeal_ffi::Qwen4Tokenizer` for async HTTP prompt formatting & encoding.
pub struct RealTokenizer {
    inner: Arc<Qwen4Tokenizer>,
    is_deepseek4: bool,
}

impl RealTokenizer {
    pub fn new(inner: Arc<Qwen4Tokenizer>) -> Self {
        Self {
            inner,
            is_deepseek4: false,
        }
    }

    pub fn new_with_arch(inner: Arc<Qwen4Tokenizer>, is_deepseek4: bool) -> Self {
        Self {
            inner,
            is_deepseek4,
        }
    }

    pub fn inner(&self) -> &Arc<Qwen4Tokenizer> {
        &self.inner
    }
}

fn dsv4_content_text(c: &Option<Value>) -> String {
    match c {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.get("text").and_then(|t| t.as_str()))
            .collect::<Vec<_>>()
            .join("\n"),
        Some(other) => other.to_string(),
        None => String::new(),
    }
}

fn format_deepseek_v4_messages(
    messages: &[ChatMessage],
    enable_thinking: bool,
    tools: Option<&[Value]>,
) -> String {
    let mut out = String::from("<｜begin▁of▁sentence｜>");
    let mut sys_parts: Vec<String> = Vec::new();
    for m in messages {
        if m.role.eq_ignore_ascii_case("system") {
            let txt = dsv4_content_text(&m.content);
            if !txt.is_empty() {
                sys_parts.push(txt);
            }
        }
    }
    if let Some(tlist) = tools.filter(|t| !t.is_empty()) {
        if let Ok(tj) = serde_json::to_string(tlist) {
            sys_parts.push(format!("Available tools (JSON schema):\n{tj}"));
        }
    }
    if !sys_parts.is_empty() {
        out.push_str(&sys_parts.join("\n\n"));
        out.push_str("\n\n");
    }
    for m in messages {
        let role = m.role.to_ascii_lowercase();
        let txt = dsv4_content_text(&m.content);
        match role.as_str() {
            "system" => {}
            "user" => {
                out.push_str("<｜User｜>");
                out.push_str(&txt);
            }
            "tool" => {
                out.push_str("<｜User｜><tool_response>\n");
                out.push_str(&txt);
                out.push_str("\n</tool_response>");
            }
            "assistant" => {
                out.push_str("<｜Assistant｜>");
                out.push_str(&txt);
                out.push_str("<｜end▁of▁sentence｜>");
            }
            _ => {
                out.push_str("<｜User｜>");
                out.push_str(&txt);
            }
        }
    }
    if enable_thinking {
        out.push_str("<｜Assistant｜><think>\n");
    } else {
        out.push_str("<｜Assistant｜><think>\n</think>");
    }
    out
}

impl PromptTokenizer for RealTokenizer {
    fn format_chat_messages(
        &self,
        messages: &[Value],
        enable_thinking: bool,
        tools: Option<&[Value]>,
    ) -> Result<String, String> {
        let mut parsed = Vec::with_capacity(messages.len());
        for m in messages {
            let cm: ChatMessage = serde_json::from_value(m.clone())
                .map_err(|e| format!("invalid chat message object: {e}"))?;
            parsed.push(cm);
        }
        if self.inner.is_superintelligence() {
            return format_superintelligence_messages(&parsed, enable_thinking, tools, false)
                .map_err(|e| e.to_string());
        }
        if self.inner.is_mistral3() {
            return format_mistral3_messages(&parsed, tools, false).map_err(|e| e.to_string());
        }
        if self.is_deepseek4 {
            return Ok(format_deepseek_v4_messages(&parsed, enable_thinking, tools));
        }
        format_qwen4_messages(&parsed, enable_thinking, tools, false).map_err(|e| e.to_string())
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        self.inner.encode(text)
    }

    fn decode_token_inc(&self, tok_id: i32, dec: &mut IncrementalUtf8Decoder) -> String {
        self.inner.decode_token_inc(tok_id, dec)
    }

    fn eos_id(&self) -> i32 {
        self.inner.eos_id()
    }

    fn stop_ids(&self) -> &[i32] {
        self.inner.stop_ids()
    }

    fn token_to_id(&self, tok: &str) -> Option<i32> {
        self.inner.token_to_id(tok)
    }
}

struct L2SpillJob {
    key: [u8; 24],
    root: [u8; 16],
    depth: u32,
    lora_key: u64,
    blob: Vec<u8>,
}

struct L2ReadJob {
    key: [u8; 24],
    lora_key: u64,
    reply_tx: Sender<L2FetchResult>,
}

#[derive(Default)]
struct L2Counters {
    spills_enqueued: AtomicU64,
    spills_written: AtomicU64,
    spills_deduped: AtomicU64,
    spills_skipped_short: AtomicU64,
    spills_skipped_admission: AtomicU64,
    spills_dropped: AtomicU64,
    spill_errors: AtomicU64,
    rehydrate_hits: AtomicU64,
    rehydrate_misses: AtomicU64,
    rehydrate_errors: AtomicU64,
    rehydrate_bytes: AtomicU64,
    last_rehydrate_io_ms_x10: AtomicU64,
    last_rehydrate_gpu_ms_x10: AtomicU64,
}

const L2_ADMISSION_CAP: usize = 4096;

/// Non-blocking L2 3FS/NVMe Prefix-KV spill & async rehydration tier backed by `libawzeal_3fs_kv.so`.
struct L2ThreeFsTier {
    store: Arc<ThreeFsKvStore>,
    dir: String,
    max_mb: usize,
    min_tokens: usize,
    admission_hits: u32,
    detect: Option<ThreeFsDetectInfo>,
    model_sig: u64,
    counters: Arc<L2Counters>,
    pending_keys: Arc<Mutex<HashSet<([u8; 24], u64)>>>,
    seen_counts: Mutex<(HashMap<([u8; 24], u64), u32>, VecDeque<([u8; 24], u64)>)>,
    spill_tx: Option<SyncSender<L2SpillJob>>,
    read_tx: Option<SyncSender<L2ReadJob>>,
    workers: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for L2ThreeFsTier {
    fn drop(&mut self) {
        self.spill_tx.take();
        self.read_tx.take();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        let _ = self.store.sync_footer();
    }
}

fn compute_l2_model_sig(gguf_basename: &str, gguf_bytes: u64, kv_quant: KvQuant) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in gguf_basename.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    for b in gguf_bytes.to_le_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x1000_0000_01b3);
    }
    let q = match kv_quant {
        KvQuant::Fp16 => 0u8,
        KvQuant::Tq2 => 1u8,
        KvQuant::Tq3 => 2u8,
        KvQuant::K16v3 => 3u8,
    };
    h ^= q as u64;
    h = h.wrapping_mul(0x1000_0000_01b3);
    if h == 0 { 1 } else { h }
}

fn resolve_3fs_kv_lib_path(qwen_lib: &str) -> Option<PathBuf> {
    if let Ok(env_p) = std::env::var("AWZEAL_3FS_KV_LIB") {
        let p = PathBuf::from(env_p.trim());
        if p.exists() {
            return Some(p);
        }
    }
    let default_p = PathBuf::from(DEFAULT_3FS_KV_LIB_PATH);
    if default_p.exists() {
        return Some(default_p);
    }
    if let Some(parent) = Path::new(qwen_lib).parent() {
        let sibling = parent.join("libawzeal_3fs_kv.so");
        if sibling.exists() {
            return Some(sibling);
        }
    }
    None
}

impl L2ThreeFsTier {
    fn open(
        dir: &str,
        max_mb: usize,
        min_tokens: usize,
        admission_hits: u32,
        qwen_lib: &str,
        model_sig: u64,
    ) -> Result<Self, String> {
        let lib_path = resolve_3fs_kv_lib_path(qwen_lib).ok_or_else(|| {
            format!(
                "libawzeal_3fs_kv.so not found (checked AWZEAL_3FS_KV_LIB, {DEFAULT_3FS_KV_LIB_PATH}, sibling of {qwen_lib})"
            )
        })?;
        std::fs::create_dir_all(dir)
            .map_err(|e| format!("failed to create L2 3FS-KV dir '{dir}': {e}"))?;
        let lib = ThreeFsKvLib::load(&lib_path).map_err(|e| e.to_string())?;
        let detect = lib.detect_mount(dir).ok();
        let max_bytes = (max_mb.max(256) as u64) * 1024 * 1024;
        let min_tokens = min_tokens.max(PKV_PAGE);
        let admission_hits = admission_hits.max(1);
        let store = Arc::new(
            ThreeFsKvStore::open(lib, Some(dir), max_bytes, AWZEAL_3FS_FLAG_SYNC_ON_WRITE)
                .map_err(|e| e.to_string())?,
        );
        let counters = Arc::new(L2Counters::default());
        let pending_keys = Arc::new(Mutex::new(HashSet::<([u8; 24], u64)>::new()));
        let (spill_tx, spill_rx) = sync_channel::<L2SpillJob>(8);
        let (read_tx, read_rx) = sync_channel::<L2ReadJob>(8);
        let shared_read_rx = Arc::new(Mutex::new(read_rx));
        let mut workers = Vec::with_capacity(3);

        let w_store = Arc::clone(&store);
        let w_counters = Arc::clone(&counters);
        let w_pending = Arc::clone(&pending_keys);
        workers.push(
            std::thread::Builder::new()
                .name("awzeal-l2-3fs-spill".to_string())
                .spawn(move || {
                    while let Ok(job) = spill_rx.recv() {
                        let res =
                            w_store.put(&job.key, &job.root, job.depth, job.lora_key, &job.blob);
                        w_pending.lock().remove(&(job.key, job.lora_key));
                        match res {
                            Ok(_etag) => {
                                w_counters.spills_written.fetch_add(1, Ordering::Relaxed);
                            }
                            Err(err) => {
                                w_counters.spill_errors.fetch_add(1, Ordering::Relaxed);
                                tracing::warn!(error = %err, depth = job.depth, "L2 3FS-KV spill write failed");
                            }
                        }
                    }
                })
                .map_err(|e| format!("failed to spawn L2 3FS-KV spill worker: {e}"))?,
        );

        for wi in 0..2 {
            let r_store = Arc::clone(&store);
            let r_rx = Arc::clone(&shared_read_rx);
            workers.push(
                std::thread::Builder::new()
                    .name(format!("awzeal-l2-3fs-read-{wi}"))
                    .spawn(move || loop {
                        let job = {
                            let guard = r_rx.lock();
                            guard.recv()
                        };
                        let Ok(job) = job else { break };
                        let res = r_store
                            .get(&job.key, job.lora_key, ThreeFsReadMode::Normal)
                            .map_err(|e| e.to_string());
                        let _ = job.reply_tx.send(res);
                    })
                    .map_err(|e| format!("failed to spawn L2 3FS-KV read worker: {e}"))?,
            );
        }

        let st = store.stats();
        tracing::info!(
            dir = %dir,
            lib = %lib_path.display(),
            max_mb = max_mb.max(256),
            min_tokens,
            admission_hits,
            iouring = st.iouring_active != 0,
            odirect = st.odirect_active != 0,
            recovered_entries = st.active_entries,
            backend = detect.as_ref().map(|d| d.resolved_backend.as_str()).unwrap_or("local-slab"),
            "L2 3FS-KV Prefix-KV tier enabled (async spill + async rehydrate)"
        );

        Ok(Self {
            store,
            dir: dir.to_string(),
            max_mb: max_mb.max(256),
            min_tokens,
            admission_hits,
            detect,
            model_sig,
            counters,
            pending_keys,
            seen_counts: Mutex::new((HashMap::new(), VecDeque::new())),
            spill_tx: Some(spill_tx),
            read_tx: Some(read_tx),
            workers,
        })
    }

    fn maybe_spill(&self, engine: &Qwen4Engine, entry_id: i32, ids: &[i32], lora_key: u64) {
        let p = ids.len();
        if p < PKV_PAGE || (p % PKV_PAGE) != 0 {
            return;
        }
        if p < self.min_tokens {
            self.counters.spills_skipped_short.fetch_add(1, Ordering::Relaxed);
            return;
        }
        let n_blocks = p / PKV_PAGE;
        let mut h = pkv_seed_hash(lora_key);
        let mut root_hash = 0u64;
        for b in 0..n_blocks {
            h = pkv_hash_block(h, &ids[b * PKV_PAGE..(b + 1) * PKV_PAGE]);
            if b == 0 {
                root_hash = h;
            }
        }
        let key = pkv_l2_blob_key(self.model_sig, p, h);
        if self.store.exists(&key, lora_key).is_some() {
            self.counters.spills_deduped.fetch_add(1, Ordering::Relaxed);
            return;
        }
        if self.admission_hits > 1 {
            let mut guard = self.seen_counts.lock();
            let (map, order) = &mut *guard;
            let k = (key, lora_key);
            let cnt = map.entry(k).or_insert_with(|| {
                order.push_back(k);
                0
            });
            *cnt = cnt.saturating_add(1);
            let cur = *cnt;
            while order.len() > L2_ADMISSION_CAP {
                if let Some(old) = order.pop_front() {
                    map.remove(&old);
                }
            }
            if cur < self.admission_hits {
                self.counters.spills_skipped_admission.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        {
            let mut pend = self.pending_keys.lock();
            if !pend.insert((key, lora_key)) {
                self.counters.spills_deduped.fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        let blob = match engine.pkv_export_entry(entry_id) {
            Ok(b) => b,
            Err(err) => {
                self.pending_keys.lock().remove(&(key, lora_key));
                self.counters.spill_errors.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(entry_id, p, error = %err, "L2 3FS-KV export failed");
                return;
            }
        };
        let root = pkv_l2_root_key(self.model_sig, root_hash);
        let job = L2SpillJob {
            key,
            root,
            depth: n_blocks as u32,
            lora_key,
            blob,
        };
        if let Some(tx) = &self.spill_tx {
            match tx.try_send(job) {
                Ok(()) => {
                    self.counters.spills_enqueued.fetch_add(1, Ordering::Relaxed);
                }
                Err(TrySendError::Full(dropped)) | Err(TrySendError::Disconnected(dropped)) => {
                    self.pending_keys.lock().remove(&(dropped.key, dropped.lora_key));
                    self.counters.spills_dropped.fetch_add(1, Ordering::Relaxed);
                }
            }
        }
    }

    fn start_rehydrate(
        &self,
        ids: &[i32],
        max_p: usize,
        min_p: usize,
        lora_key: u64,
        fallback_l1: Option<(usize, i32)>,
    ) -> Option<PendingL2Rehydrate> {
        let usable = ids.len().min(max_p);
        let n_blocks = usable / PKV_PAGE;
        let min_blocks = min_p / PKV_PAGE;
        if n_blocks <= min_blocks {
            return None;
        }
        let mut block_hashes = Vec::with_capacity(n_blocks);
        let mut h = pkv_seed_hash(lora_key);
        for b in 0..n_blocks {
            h = pkv_hash_block(h, &ids[b * PKV_PAGE..(b + 1) * PKV_PAGE]);
            block_hashes.push(h);
        }
        for b in (min_blocks + 1..=n_blocks).rev() {
            let p = b * PKV_PAGE;
            let key = pkv_l2_blob_key(self.model_sig, p, block_hashes[b - 1]);
            if self.store.exists(&key, lora_key).is_none() {
                continue;
            }
            let Some(tx) = &self.read_tx else {
                return None;
            };
            let (reply_tx, reply_rx) = channel();
            let job = L2ReadJob {
                key,
                lora_key,
                reply_tx,
            };
            if tx.try_send(job).is_ok() {
                return Some(PendingL2Rehydrate::new(p, lora_key, fallback_l1, reply_rx));
            }
            self.counters.rehydrate_errors.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        self.counters.rehydrate_misses.fetch_add(1, Ordering::Relaxed);
        None
    }

    fn import_blob(
        &self,
        engine: &Qwen4Engine,
        blob: &[u8],
        expected_p: usize,
        io_elapsed_ms: f64,
    ) -> Option<i32> {
        let t0 = Instant::now();
        match engine.pkv_import_entry(blob) {
            Ok(ent) => {
                let gpu_ms_x10 = (t0.elapsed().as_secs_f64() * 10_000.0).round() as u64;
                let io_ms_x10 = (io_elapsed_ms.max(0.0) * 10.0).round() as u64;
                self.counters.rehydrate_hits.fetch_add(1, Ordering::Relaxed);
                self.counters.rehydrate_bytes.fetch_add(blob.len() as u64, Ordering::Relaxed);
                self.counters.last_rehydrate_io_ms_x10.store(io_ms_x10, Ordering::Relaxed);
                self.counters.last_rehydrate_gpu_ms_x10.store(gpu_ms_x10, Ordering::Relaxed);
                Some(ent)
            }
            Err(err) => {
                self.counters.rehydrate_errors.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(expected_p, error = %err, "L2 3FS-KV import into GPU L1 failed");
                None
            }
        }
    }

    fn stats_json(&self) -> Value {
        let st = self.store.stats();
        let used_mib = (st.used_blocks as f64 * 4096.0) / (1024.0 * 1024.0);
        let cap_mib = (st.total_blocks as f64 * 4096.0) / (1024.0 * 1024.0);
        let io_ms = self.counters.last_rehydrate_io_ms_x10.load(Ordering::Relaxed) as f64 / 10.0;
        let gpu_ms = self.counters.last_rehydrate_gpu_ms_x10.load(Ordering::Relaxed) as f64 / 10.0;
        json!({
            "enabled": true,
            "async_rehydrate": true,
            "dir": self.dir,
            "max_mb": self.max_mb,
            "min_tokens": self.min_tokens,
            "admission_hits": self.admission_hits,
            "backend": self.detect.as_ref().map(|d| d.resolved_backend.as_str()).unwrap_or("local-slab"),
            "is_native_3fs_mount": self.detect.as_ref().is_some_and(|d| d.is_native_3fs_mount),
            "iouring_active": st.iouring_active != 0,
            "odirect_active": st.odirect_active != 0,
            "active_entries": st.active_entries,
            "used_blocks": st.used_blocks,
            "total_blocks": st.total_blocks,
            "used_mib": (used_mib * 10.0).round() / 10.0,
            "capacity_mib": (cap_mib * 10.0).round() / 10.0,
            "store_hits": st.hits,
            "store_misses": st.misses,
            "store_writes": st.writes,
            "store_evictions": st.evictions,
            "crc_errors": st.crc_errors,
            "bytes_disk_read": st.bytes_disk_read,
            "bytes_disk_written": st.bytes_disk_written,
            "spills_enqueued": self.counters.spills_enqueued.load(Ordering::Relaxed),
            "spills_written": self.counters.spills_written.load(Ordering::Relaxed),
            "spills_deduped": self.counters.spills_deduped.load(Ordering::Relaxed),
            "spills_skipped_short": self.counters.spills_skipped_short.load(Ordering::Relaxed),
            "spills_skipped_admission": self.counters.spills_skipped_admission.load(Ordering::Relaxed),
            "spills_dropped": self.counters.spills_dropped.load(Ordering::Relaxed),
            "spill_errors": self.counters.spill_errors.load(Ordering::Relaxed),
            "rehydrate_hits": self.counters.rehydrate_hits.load(Ordering::Relaxed),
            "rehydrate_misses": self.counters.rehydrate_misses.load(Ordering::Relaxed),
            "rehydrate_errors": self.counters.rehydrate_errors.load(Ordering::Relaxed),
            "rehydrate_bytes": self.counters.rehydrate_bytes.load(Ordering::Relaxed),
            "last_rehydrate_io_ms": io_ms,
            "last_rehydrate_gpu_ms": gpu_ms,
            "last_rehydrate_ms": ((io_ms + gpu_ms) * 10.0).round() / 10.0,
        })
    }
}

/// Live GPU backend driving `zeal_ffi::Qwen4Engine` on the dedicated scheduler OS thread.
pub struct RealQwen4Backend {
    engine: Qwen4Engine,
    info: EngineInfo,
    l2_3fs: Option<L2ThreeFsTier>,
    ple_n_heads: usize,
    ple_ngram: usize,
    ple_slice_buf: Vec<i32>,
    ple_batch_buf: Vec<i32>,
    host_logits_1: Vec<f32>,
    host_logits_b: Vec<f32>,
    sampler_scratch: SamplerScratch,
    sam_pool: HashMap<usize, FfiSamDrafter>,
    next_sam_id: usize,
    idiom_bank: Option<Vec<Vec<i32>>>,
    active_moe_routing: MoeRoutingConfig,
    warned_unsupported_moe_routing: bool,
}

impl RealQwen4Backend {
    pub fn load(
        cli: &Cli,
        pkv_cfg: &PkvConfig,
        spec_cfg: &SpecConfig,
    ) -> Result<(Self, Arc<RealTokenizer>), String> {
        let mut cfg = EngineConfig::new(&cli.gguf);
        cfg.lib_path = PathBuf::from(&cli.lib);
        cfg.max_ctx = cli.max_ctx;
        cfg.n_slots = cli.n_slots;
        cfg.max_pages = cli.max_pages;
        cfg.kv_quant = to_ffi_kv(cli.resolved_kv_quant());
        cfg.kv_quant_explicit = cli.kv_quant_explicit();
        cfg.vram_headroom_gib = cli.vram_headroom_gib;
        cfg.ple_mode = to_ffi_ple(cli.ple_mode, cli.no_ple_ram);
        cfg.ple_cache_mb = cli.ple_cache_mb;
        cfg.ple_file_path = (!cli.ple_file.trim().is_empty())
            .then(|| PathBuf::from(cli.ple_file.trim()));
        cfg.laptop_8gb = cli.laptop_8gb;
        cfg.dflash2_path = (!cli.dflash2_path.trim().is_empty())
            .then(|| PathBuf::from(cli.dflash2_path.trim()));
        cfg.dflash2_quant = cli.dflash2_quant;
        cfg.mtp_gguf_path =
            (!cli.mtp_gguf.trim().is_empty()).then(|| PathBuf::from(cli.mtp_gguf.trim()));
        cfg.mmproj_path =
            (!cli.mmproj.trim().is_empty()).then(|| PathBuf::from(cli.mmproj.trim()));
        cfg.audio_proj_path =
            (!cli.audio_proj.trim().is_empty()).then(|| PathBuf::from(cli.audio_proj.trim()));
        cfg.whisper_gguf_path =
            (!cli.whisper_gguf.trim().is_empty()).then(|| PathBuf::from(cli.whisper_gguf.trim()));
        cfg.lora_paths = cli
            .lora
            .iter()
            .map(|s| s.trim())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();
        cfg.pkv_reserve_entries = if pkv_cfg.enabled {
            pkv_cfg.max_entries
        } else {
            0
        };
        cfg.spec_reserve_k = if spec_cfg.enabled { spec_cfg.k } else { 0 };

        let engine = Qwen4Engine::load(cfg).map_err(|e| e.to_string())?;
        let tok_arc = engine.tokenizer();
        let idiom_bank = if spec_cfg.idioms {
            let enc = tok_arc.encode_default_idioms();
            if enc.is_empty() { None } else { Some(enc) }
        } else {
            None
        };

        let gguf_basename = Path::new(&cli.gguf)
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or(&cli.gguf)
            .to_string();
        let gguf_bytes = Some(engine.gguf().file_size());
        let mmproj_info = engine.mmproj_info().cloned();
        let audio_proj_info = engine.audio_proj_info().cloned();
        let df2_info = engine.dflash2_info().cloned();
        let mtp_info = engine.mtp_info().cloned();
        let ple_stats = engine.ple_stats();
        let features = serde_json::to_value(engine.features()).unwrap_or_else(|_| json!({}));
        let hadamard_block = engine.gguf().get_u64("prism.hadamard.block_size");
        let quant_policy = engine
            .gguf()
            .get_str("awzeal.quant.policy")
            .map(str::to_string);

        let mut stop_ids = HashSet::new();
        for &id in tok_arc.stop_ids() {
            stop_ids.insert(id);
        }

        let arch_str = engine
            .gguf()
            .get_str("general.architecture")
            .unwrap_or("qwen4exp");
        let is_deepseek4 = arch_str.starts_with("deepseek4");
        let engine_label = if engine.is_superintelligence() {
            "awzeal-superintelligence"
        } else if engine.is_bonsai() {
            "awzeal-bonsai"
        } else if is_deepseek4 {
            "awzeal-deepseek-v4"
        } else {
            "awzeal-qwen4-v2"
        };
        let (def_top_k, def_eq4) = engine.default_moe_routing();
        let default_moe_routing = MoeRoutingConfig {
            top_k: def_top_k,
            eq4_rescale: def_eq4,
        };
        let moe_routing_supported = engine.moe_routing_supported();
        let info = EngineInfo {
            engine_name: engine_label.to_string(),
            gguf_path: cli.gguf.clone(),
            gguf_basename,
            gguf_bytes,
            mmproj_basename: mmproj_info.as_ref().and_then(|m| {
                m.path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
            }),
            vision_ready: engine.mmproj_ready(),
            mmproj_is_pixtral: engine.mmproj_is_pixtral(),
            mmproj_vram_bytes: mmproj_info.as_ref().map(|m| m.vram_bytes).unwrap_or(0),
            mmproj_dims: mmproj_info.as_ref().map(|m| m.dims),
            audio_proj_basename: audio_proj_info.as_ref().and_then(|a| {
                a.path
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
            }),
            audio_ready: engine.audio_ready(),
            audio_vram_bytes: audio_proj_info.as_ref().map(|a| a.vram_bytes).unwrap_or(0),
            audio_dims: audio_proj_info.as_ref().map(|a| a.dims),
            lora_supported: engine.lora_supported(),
            pkv_lora_keyed: engine.pkv_lora_keyed_supported(),
            lora_adapters: engine
                .lora_adapters()
                .iter()
                .map(|a| {
                    let name = crate::lora_manager::default_adapter_name(&a.path);
                    let sha256 = zeal_ffi::lora::compute_file_sha256(&a.path).ok();
                    crate::backend::LoraAdapterEntry {
                        id: a.id,
                        path: a.path.to_string_lossy().to_string(),
                        name,
                        tenant_id: None,
                        dynamic: false,
                        architecture: a.architecture.clone(),
                        alpha: a.alpha,
                        rank: a.rank as usize,
                        n_tensors: a.n_tensors,
                        scale: if engine.is_bonsai() { 1.0 } else { 0.0 },
                        sha256,
                    }
                })
                .collect(),
            exp_type: engine.exp_type() as i32,
            gpu_exp_layers: engine.n_layers(),
            gpu_weights_bytes: engine.gpu_weight_bytes() as u64,
            mtp_ready: engine.mtp_is_ready(),
            mtp_weights_bytes: mtp_info.as_ref().map(|m| m.weight_bytes as u64).unwrap_or(0),
            dflash2_ready: engine.df2_is_ready(),
            dflash2_weights_bytes: df2_info.as_ref().map(|d| d.weight_bytes as u64).unwrap_or(0),
            dflash2_quant_mode: df2_info.as_ref().map(|d| d.quant_mode),
            ple_mode: engine.ple_mode().as_str().to_string(),
            ple_type: engine.ple_type_name().to_string(),
            ple_file: engine.ple_file_path().and_then(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .map(str::to_string)
            }),
            ple_table_bytes: engine.ple_tensor_bytes(),
            ple_ram_bytes: ple_stats.ram_bytes,
            cuda_graph: engine.graph_captured(),
            max_ctx: engine.max_ctx(),
            n_slots: engine.n_slots(),
            kv_quant: from_ffi_kv(engine.kv_quant()),
            kv_bytes_per_page: engine.kv_bytes_per_page(),
            vocab_size: engine.vocab_size(),
            eos_id: tok_arc.eos_id(),
            stop_ids,
            n_experts: engine.n_experts().max(1) as usize,
            moe_routing_supported,
            default_moe_routing,
            hadamard_block,
            quant_policy,
            features,
        };

        let ple_n_heads = engine.ple_hasher().n_heads();
        let ple_ngram = engine.ple_hasher().config().ngram_size;
        let l2_3fs = if !cli.kv_3fs_dir.trim().is_empty()
            && pkv_cfg.enabled
            && engine.pkv_enabled()
            && engine.pkv_l2_export_supported()
        {
            let model_sig = compute_l2_model_sig(
                &info.gguf_basename,
                info.gguf_bytes.unwrap_or(0),
                info.kv_quant,
            );
            match L2ThreeFsTier::open(
                cli.kv_3fs_dir.trim(),
                cli.kv_3fs_max_mb,
                cli.kv_3fs_min_tokens,
                cli.kv_3fs_admission_hits,
                &cli.lib,
                model_sig,
            ) {
                Ok(tier) => Some(tier),
                Err(err) => {
                    tracing::warn!(
                        dir = %cli.kv_3fs_dir.trim(),
                        error = %err,
                        "L2 3FS-KV tier disabled (falling back to L1 GPU Prefix-KV only)"
                    );
                    None
                }
            }
        } else {
            None
        };
        let backend = Self {
            engine,
            info,
            l2_3fs,
            ple_n_heads,
            ple_ngram,
            ple_slice_buf: Vec::with_capacity(128 * ple_n_heads),
            ple_batch_buf: vec![0i32; Q4_MAX_BATCH * ple_n_heads],
            host_logits_1: Vec::new(),
            host_logits_b: Vec::new(),
            sampler_scratch: SamplerScratch::new(),
            sam_pool: HashMap::new(),
            next_sam_id: 1,
            idiom_bank,
            active_moe_routing: default_moe_routing,
            warned_unsupported_moe_routing: false,
        };

        Ok((
            backend,
            Arc::new(RealTokenizer::new_with_arch(tok_arc, is_deepseek4)),
        ))
    }
}

impl PrefixKvOps for RealQwen4Backend {
    fn pkv_enabled(&self) -> bool {
        self.engine.pkv_enabled()
    }

    fn pkv_lora_keyed(&self) -> bool {
        self.engine.pkv_lora_keyed_supported()
    }

    fn pkv_lookup(&self, ids: &[i32], max_p: usize, lora_key: u64) -> Option<(usize, i32)> {
        self.engine
            .pkv_lookup_keyed(ids, max_p as i32, lora_key)
            .map(|(p, ent)| (p as usize, ent))
    }

    fn pkv_restore(&mut self, entry_id: i32, slot: usize) -> i32 {
        self.engine.pkv_restore(entry_id, slot as i32).unwrap_or(-1)
    }

    fn pkv_insert(&mut self, slot: usize, ids: &[i32], p: usize, lora_key: u64) -> i32 {
        let rc = self
            .engine
            .pkv_insert_keyed(slot as i32, ids, p as i32, lora_key)
            .unwrap_or(-1);
        if rc >= 0 {
            if let Some(l2) = &self.l2_3fs {
                l2.maybe_spill(&self.engine, rc, &ids[..p.min(ids.len())], lora_key);
            }
        }
        rc
    }

    fn pkv_l2_start_rehydrate(
        &mut self,
        ids: &[i32],
        max_p: usize,
        min_p: usize,
        lora_key: u64,
        fallback_l1: Option<(usize, i32)>,
    ) -> Option<PendingL2Rehydrate> {
        self.l2_3fs
            .as_ref()?
            .start_rehydrate(ids, max_p, min_p, lora_key, fallback_l1)
    }

    fn pkv_l2_import_blob(
        &mut self,
        blob: &[u8],
        expected_p: usize,
        _lora_key: u64,
        io_elapsed_ms: f64,
    ) -> Option<i32> {
        self.l2_3fs
            .as_ref()?
            .import_blob(&self.engine, blob, expected_p, io_elapsed_ms)
    }

    fn pkv_l2_stats(&self) -> Option<Value> {
        self.l2_3fs.as_ref().map(|l2| l2.stats_json())
    }

    fn pkv_stats(&self) -> Option<[i64; 16]> {
        let s = self.engine.pkv_stats();
        Some([
            if s.enabled { 1 } else { 0 },
            s.max_entries,
            s.live_entries,
            s.snapshot_arena_bytes,
            s.extra_page_refs,
            s.forks,
            s.inserts,
            s.hits,
            s.misses,
            s.evicts,
            s.cow_pages,
            s.saved_tokens,
            s.shared_page_links,
            s.used_pages,
            s.total_pages,
            s.page_bytes,
        ])
    }
}

impl SpecBackendOps for RealQwen4Backend {
    fn spec_available(&self) -> bool {
        self.engine
            .lib()
            .is_some_and(|l| l.q4_spec_step.is_some())
    }

    fn df2_ready(&self) -> bool {
        self.engine.df2_is_ready()
    }

    fn sam_available(&self) -> bool {
        self.engine
            .lib()
            .is_some_and(|l| l.q4_sam_create.is_some())
    }

    fn df2_propose(
        &mut self,
        slot: usize,
        anchor_tok: i32,
        ctx_pos: usize,
        b_prop: usize,
        out_block: &mut [i32; 16],
        out_confs: &mut [f32; 16],
    ) -> i32 {
        match self.engine.df2_propose(
            slot as i32,
            anchor_tok,
            ctx_pos as i32,
            b_prop as i32,
            out_block,
            out_confs,
        ) {
            Ok(n) => n as i32,
            Err(_) => 0,
        }
    }

    fn sam_create(&mut self, max_ctx_hint: usize) -> Option<usize> {
        let mut sam = self.engine.create_sam(max_ctx_hint as i32).ok()?;
        if let Some(ref bank) = self.idiom_bank {
            let _ = sam.load_idioms(bank);
        }
        let id = self.next_sam_id;
        self.next_sam_id += 1;
        self.sam_pool.insert(id, sam);
        Some(id)
    }

    fn sam_free(&mut self, sam_handle: usize) {
        self.sam_pool.remove(&sam_handle);
    }

    fn sam_reset(&mut self, sam_handle: usize) {
        if let Some(sam) = self.sam_pool.get_mut(&sam_handle) {
            sam.reset();
        }
    }

    fn sam_append(&mut self, sam_handle: usize, toks: &[i32]) -> i32 {
        if let Some(sam) = self.sam_pool.get_mut(&sam_handle) {
            if sam.append(toks).is_ok() { 0 } else { -1 }
        } else {
            -1
        }
    }

    fn sam_propose(
        &mut self,
        sam_handle: usize,
        k_req: usize,
        min_ctx_len: usize,
        ewma_alpha: f32,
        out_buf: &mut [i32; 32],
        meta3: &mut [i32; 3],
    ) -> i32 {
        let Some(sam) = self.sam_pool.get_mut(&sam_handle) else {
            return 0;
        };
        match sam.propose(k_req as i32, min_ctx_len as i32, ewma_alpha) {
            Ok((toks, meta)) => {
                meta3[0] = meta.match_len;
                meta3[1] = meta.occ_count;
                meta3[2] = meta.source;
                let n = toks.len().min(32);
                out_buf[..n].copy_from_slice(&toks[..n]);
                n as i32
            }
            Err(_) => 0,
        }
    }
}

impl InferenceBackend for RealQwen4Backend {
    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn kv_stats(&self) -> (usize, usize) {
        let (u, t) = self.engine.kv_stats();
        (u.max(0) as usize, t.max(0) as usize)
    }

    fn ple_io_json(&self) -> Value {
        self.engine.ple_stats().to_health_json()
    }

    fn slot_reset(&mut self, slot: usize) {
        self.engine.slot_reset(slot as i32);
    }

    fn prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[i32],
        hist_prefix: &[i32],
        start_pos: usize,
        is_last: bool,
    ) -> Result<i32, String> {
        self.ple_slice_buf.clear();
        self.engine
            .ple_rows_for_slice_into(hist_prefix, tokens, &mut self.ple_slice_buf)
            .map_err(|e| e.to_string())?;
        self.engine
            .prefill_chunk(
                slot as i32,
                tokens,
                start_pos as i32,
                &self.ple_slice_buf,
                is_last,
            )
            .map_err(|e| e.to_string())
    }

    fn encode_image_rgb(
        &mut self,
        rgb_chw: &[f32],
        width: i32,
        height: i32,
    ) -> Result<(Vec<f32>, i32, i32), String> {
        self.engine
            .encode_image_rgb(rgb_chw, width, height)
            .map_err(|e| e.to_string())
    }

    fn encode_mel(
        &mut self,
        mel_f32: &[f32],
        n_mels: i32,
        n_frames: i32,
    ) -> Result<(Vec<f32>, i32), String> {
        self.engine
            .encode_mel(mel_f32, n_mels, n_frames)
            .map_err(|e| e.to_string())
    }

    fn prefill_mm_chunk(
        &mut self,
        slot: usize,
        tokens: &[i32],
        hist_prefix: &[i32],
        vis_embd: &[f32],
        ext_row_ids: &[i32],
        pos_thw_flat: &[i32],
        start_pos: usize,
        is_last: bool,
    ) -> Result<i32, String> {
        self.ple_slice_buf.clear();
        self.engine
            .ple_rows_for_slice_into(hist_prefix, tokens, &mut self.ple_slice_buf)
            .map_err(|e| e.to_string())?;
        let vis_opt = if vis_embd.is_empty() {
            None
        } else {
            Some(vis_embd)
        };
        self.engine
            .prefill_mm_chunk(
                slot as i32,
                tokens,
                vis_opt,
                ext_row_ids,
                pos_thw_flat,
                start_pos as i32,
                &self.ple_slice_buf,
                is_last,
            )
            .map_err(|e| e.to_string())
    }

    fn set_slot_rope_delta(&mut self, slot: usize, rope_delta: i32) {
        self.engine.set_slot_rope_delta(slot as i32, rope_delta);
    }

    fn apply_slot_lora(&mut self, slot: usize, scales: &[(usize, f32)]) {
        if !self.engine.lora_supported() {
            return;
        }
        if let Err(e) = self.engine.lora_apply_slot(slot as i32, scales) {
            tracing::warn!(slot, error = %e, "lora_apply_slot failed");
        }
    }

    fn lora_max_adapters(&self) -> usize {
        self.engine.lora_max_adapters()
    }

    fn lora_is_global_scale(&self) -> bool {
        self.engine.is_bonsai()
    }

    fn load_lora_hw_slot(
        &mut self,
        hw_slot: usize,
        adapter: zeal_ffi::lora::LoraAdapterGguf,
    ) -> Result<zeal_ffi::lora::LoraAdapterInfo, String> {
        self.engine
            .load_lora_adapter_into_slot(hw_slot, adapter, 0.0)
            .map_err(|e| e.to_string())
    }

    fn unload_lora_hw_slot(&mut self, hw_slot: usize) -> Result<(), String> {
        self.engine
            .unload_lora_adapter_slot(hw_slot)
            .map_err(|e| e.to_string())
    }

    fn set_moe_routing(&mut self, routing: MoeRoutingConfig) -> Result<(), String> {
        if routing == self.active_moe_routing {
            return Ok(());
        }
        if !self.engine.moe_routing_supported() {
            if !self.warned_unsupported_moe_routing {
                self.warned_unsupported_moe_routing = true;
                tracing::warn!(
                    requested_top_k = routing.top_k,
                    requested_eq4 = routing.eq4_rescale,
                    default_top_k = self.info.default_moe_routing.top_k,
                    default_eq4 = self.info.default_moe_routing.eq4_rescale,
                    "loaded libawzeal_qwen4_v2.so does not export q4_set_moe_routing; using engine default"
                );
            }
            return Ok(());
        }
        self.engine
            .set_moe_routing(routing.top_k, routing.eq4_rescale)
            .map_err(|e| e.to_string())?;
        self.active_moe_routing = routing;
        Ok(())
    }

    fn sample_last_gpu(&mut self, temperature: f32, top_p: f32, seed: u64) -> i32 {
        self.engine.sample_last_gpu(temperature, top_p, seed)
    }

    fn gpu_penalties_supported(&self) -> bool {
        self.engine.gpu_penalties_supported()
    }

    fn sample_last_gpu_ex(
        &mut self,
        params: &SamplingParams,
        recent_ids: &[i32],
        seed: u64,
    ) -> Result<i32, String> {
        let ffi_p = to_ffi_sampling(params);
        Ok(self.engine.sample_last_gpu_ex(&ffi_p, recent_ids, seed))
    }

    fn batch_decode_sampled_ex(
        &mut self,
        slots: &[i32],
        toks: &[i32],
        positions: &[i32],
        hists: &[&[i32]],
        params: &[&SamplingParams],
        _temps: &[f32],
        _top_ps: &[f32],
        seeds: &[u64],
        out_ids: &mut [i32],
    ) -> Result<(), String> {
        let b = slots.len();
        let nh = self.ple_n_heads;
        if self.ple_batch_buf.len() < b * nh {
            self.ple_batch_buf.resize(b * nh, 0);
        }
        for (bi, h) in hists.iter().enumerate() {
            let slice = &mut self.ple_batch_buf[bi * nh..(bi + 1) * nh];
            self.engine
                .ple_rows_for_step_into(h, slice)
                .map_err(|e| e.to_string())?;
        }
        let ffi_owned: Vec<zeal_ffi::sampling::SamplingParams> =
            params.iter().map(|p| to_ffi_sampling(p)).collect();
        let ffi_refs: Vec<&zeal_ffi::sampling::SamplingParams> = ffi_owned.iter().collect();
        self.engine
            .batch_decode_sampled_ex(
                slots,
                toks,
                positions,
                &self.ple_batch_buf[..b * nh],
                &ffi_refs,
                hists,
                seeds,
                out_ids,
            )
            .map_err(|e| e.to_string())
    }

    fn sample_last_host(
        &mut self,
        greedy_id: i32,
        params: &SamplingParams,
        hist: &[i32],
        gen_ids: &[i32],
        seed: u64,
    ) -> i32 {
        let vsz = self.engine.vocab_size();
        if self.host_logits_1.len() < vsz {
            self.host_logits_1.resize(vsz, 0.0);
        }
        if self.engine.get_logits(&mut self.host_logits_1[..vsz]).is_err() {
            return greedy_id;
        }
        if !params.logit_biases.is_empty() {
            crate::loop_steer::apply_logit_biases(
                &mut self.host_logits_1[..vsz],
                &params.logit_biases,
            );
        }
        let ffi_p = to_ffi_sampling(params);
        sample_logits_f32_with_scratch(
            &mut self.sampler_scratch,
            &self.host_logits_1[..vsz],
            greedy_id,
            &ffi_p,
            hist,
            gen_ids,
            seed,
        )
    }

    fn batch_decode_sampled(
        &mut self,
        slots: &[i32],
        toks: &[i32],
        positions: &[i32],
        hists: &[&[i32]],
        temps: &[f32],
        top_ps: &[f32],
        seeds: &[u64],
        out_ids: &mut [i32],
    ) -> Result<(), String> {
        let b = slots.len();
        let nh = self.ple_n_heads;
        if self.ple_batch_buf.len() < b * nh {
            self.ple_batch_buf.resize(b * nh, 0);
        }
        for (bi, h) in hists.iter().enumerate() {
            let slice = &mut self.ple_batch_buf[bi * nh..(bi + 1) * nh];
            self.engine
                .ple_rows_for_step_into(h, slice)
                .map_err(|e| e.to_string())?;
        }
        self.engine
            .batch_decode_sampled(
                slots,
                toks,
                positions,
                &self.ple_batch_buf[..b * nh],
                temps,
                top_ps,
                seeds,
                out_ids,
            )
            .map_err(|e| e.to_string())
    }

    fn batch_decode_host_sampled(
        &mut self,
        slots: &[i32],
        toks: &[i32],
        positions: &[i32],
        hists: &[&[i32]],
        params: &[&SamplingParams],
        gen_ids: &[&[i32]],
        seeds: &[u64],
        out_ids: &mut [i32],
    ) -> Result<(), String> {
        let b = slots.len();
        let nh = self.ple_n_heads;
        if self.ple_batch_buf.len() < b * nh {
            self.ple_batch_buf.resize(b * nh, 0);
        }
        for (bi, h) in hists.iter().enumerate() {
            let slice = &mut self.ple_batch_buf[bi * nh..(bi + 1) * nh];
            self.engine
                .ple_rows_for_step_into(h, slice)
                .map_err(|e| e.to_string())?;
        }
        let vsz = self.engine.vocab_size();
        let need_logits = b * vsz;
        if self.host_logits_b.len() < need_logits {
            self.host_logits_b.resize(need_logits, 0.0);
        }
        self.engine
            .batch_decode(
                slots,
                toks,
                positions,
                &self.ple_batch_buf[..b * nh],
                out_ids,
                Some(&mut self.host_logits_b[..need_logits]),
            )
            .map_err(|e| e.to_string())?;

        for bi in 0..b {
            let p = params[bi];
            if p.needs_host_sampling() || p.effective_gpu_temperature() > 1e-5 {
                let row = &mut self.host_logits_b[bi * vsz..(bi + 1) * vsz];
                if !p.logit_biases.is_empty() {
                    crate::loop_steer::apply_logit_biases(row, &p.logit_biases);
                }
                let ffi_p = to_ffi_sampling(p);
                out_ids[bi] = sample_logits_f32_with_scratch(
                    &mut self.sampler_scratch,
                    row,
                    out_ids[bi],
                    &ffi_p,
                    hists[bi],
                    gen_ids[bi],
                    seeds[bi],
                );
            }
        }
        Ok(())
    }

    fn spec_init(&mut self, k: usize) -> bool {
        self.engine.spec_init(k as i32).is_ok()
    }

    fn spec_step(
        &mut self,
        slot: usize,
        toks: &[i32],
        hist_prefix: &[i32],
        pos: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        out_emit: &mut [i32; 16],
    ) -> i32 {
        let win = self.ple_ngram.saturating_sub(1);
        let tail_start = hist_prefix.len().saturating_sub(win);
        self.ple_slice_buf.clear();
        if self
            .engine
            .ple_rows_for_slice_into(&hist_prefix[tail_start..], toks, &mut self.ple_slice_buf)
            .is_err()
        {
            return -1;
        }
        match self.engine.spec_step(
            slot as i32,
            toks,
            pos as i32,
            &self.ple_slice_buf,
            temperature,
            top_p,
            seed,
            out_emit,
        ) {
            Ok(n) => n as i32,
            Err(_) => -1,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn real_tokenizer_parses_live_gguf_readonly_when_present() {
        let path = Path::new("/srv/aither-models/aitherzeal-35b/AitherZeal-35B-v2-PTQ1_0-MoTE.gguf");
        if !path.is_file() {
            return;
        }
        let gguf = zeal_ffi::GgufFile::open(path).expect("open read-only GGUF");
        let tok = Arc::new(Qwen4Tokenizer::from_gguf(&gguf).expect("load tokenizer from GGUF"));
        let rt = RealTokenizer::new(tok);

        let msgs = vec![json!({"role": "user", "content": "Hello AitherOS!"})];
        let prompt = rt
            .format_chat_messages(&msgs, false, None)
            .expect("format messages");
        assert!(prompt.contains("Hello AitherOS!"));
        let ids = rt.encode(&prompt);
        assert!(ids.len() >= 5);

        let mut dec = IncrementalUtf8Decoder::new();
        let mut rebuilt = String::new();
        for &id in &ids {
            rebuilt.push_str(&rt.decode_token_inc(id, &mut dec));
        }
        rebuilt.push_str(&dec.finish());
        assert_eq!(rebuilt, prompt);
    }
}
