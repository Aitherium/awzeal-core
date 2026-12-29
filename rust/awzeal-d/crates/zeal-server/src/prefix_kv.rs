//! Shared-Prefix KV Cache host policy matching `awzeal_prefix_kv.py`.
//!
//! Coordinates radix lookup/restore, snapshot boundary planning, chunk clamping,
//! and in-flight leader/follower deduplication on the dedicated GPU scheduler thread.

use crate::backend::MoeRoutingConfig;
use parking_lot::Mutex;
use serde_json::{Value, json};
use std::collections::BTreeSet;
use std::sync::Arc;
use std::sync::mpsc::Receiver;
use std::time::Instant;

pub const PKV_PAGE: usize = 64;

/// Default single-token semantic anchor markers auto-detected from the loaded GGUF vocabulary.
/// When emitted during decode, `PrefixKvPolicy` triggers an exact-offset recurrent GDN/SWA + KV
/// snapshot (off the 64-token prefill boundary) so subsequent agent turns that strip `<think>...</think>`
/// or rewrite post-tool-call continuations restore the exact GDN state without full prefix recompute.
pub const DEFAULT_ANCHOR_TOKEN_STRS: [&str; 4] = [
    "<tool_call>",
    "</tool_call>",
    "</think>",
    "<|im_end|>",
];

/// Default per-request cap on decode-time anchor snapshots to prevent arena thrashing on pathological loops.
pub const DEFAULT_MAX_ANCHORS_PER_REQ: usize = 8;

/// Lightweight O(n) check mirroring `awzeal_prefix_kv_should_anchor()` in `src/cuda/awzeal_prefix_kv.cuh`.
#[inline]
pub fn should_anchor_token(token_id: i32, anchor_ids: &[i32]) -> bool {
    token_id >= 0 && anchor_ids.contains(&token_id)
}

/// Resolve decode-time anchor token IDs from the loaded GGUF vocabulary (via `encode_fn`)
/// with optional `AWZEAL_PREFIX_ANCHOR_TOKENS` override.
///
/// - `env_override == None`: auto-detect `DEFAULT_ANCHOR_TOKEN_STRS` (`<tool_call>`, `</tool_call>`,
///   `</think>`, `<|im_end|>`), accepting only markers that encode to a single non-negative token ID.
/// - `env_override == Some("" | "0" | "off" | "none" | "false" | "disabled")`: explicitly disabled.
/// - `env_override == Some(csv)`: comma-separated token IDs (parsed as non-negative `i32`) and/or
///   literal token strings resolved via `encode_fn` (single-token matches only).
pub fn resolve_anchor_token_ids<F>(env_override: Option<&str>, mut encode_fn: F) -> Vec<i32>
where
    F: FnMut(&str) -> Vec<i32>,
{
    let mut ids = BTreeSet::new();
    match env_override {
        Some(raw) => {
            let trimmed = raw.trim();
            if trimmed.is_empty()
                || matches!(
                    trimmed.to_ascii_lowercase().as_str(),
                    "0" | "off" | "none" | "false" | "disabled"
                )
            {
                return Vec::new();
            }
            for part in trimmed.split(',') {
                let item = part.trim();
                if item.is_empty() {
                    continue;
                }
                if let Ok(id) = item.parse::<i32>() {
                    if id >= 0 {
                        ids.insert(id);
                    }
                    continue;
                }
                let enc = encode_fn(item);
                if enc.len() == 1 && enc[0] >= 0 {
                    ids.insert(enc[0]);
                }
            }
        }
        None => {
            for marker in DEFAULT_ANCHOR_TOKEN_STRS {
                let enc = encode_fn(marker);
                if enc.len() == 1 && enc[0] >= 0 {
                    ids.insert(enc[0]);
                }
            }
        }
    }
    ids.into_iter().collect()
}

/// Resolve decode-time anchor token IDs honoring `AWZEAL_PREFIX_ANCHOR_TOKENS` from process env.
pub fn resolve_anchor_token_ids_from_env<F>(encode_fn: F) -> Vec<i32>
where
    F: FnMut(&str) -> Vec<i32>,
{
    let env_val = std::env::var("AWZEAL_PREFIX_ANCHOR_TOKENS").ok();
    resolve_anchor_token_ids(env_val.as_deref(), encode_fn)
}

#[inline]
fn pkv_mix(mut h: u64, v: u64) -> u64 {
    h ^= v
        .wrapping_add(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= h >> 31;
    h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= h >> 27;
    h = h.wrapping_mul(0x94D0_49BB_1331_11EB);
    h ^= h >> 33;
    h
}

#[inline]
pub fn pkv_seed_hash(lora_key: u64) -> u64 {
    if lora_key == 0 {
        0
    } else {
        pkv_mix(0x4C6F_5241_504B_5601, lora_key)
    }
}

/// Chained 64-token block hash matching `pkv_hash_block()` in `src/cuda/awzeal_prefix_kv.cuh` bit-for-bit.
#[inline]
pub fn pkv_hash_block(prev: u64, block: &[i32]) -> u64 {
    debug_assert_eq!(block.len(), PKV_PAGE);
    let mut h = pkv_mix(prev, 0xA17E_5EED);
    for &t in block {
        h = pkv_mix(h, (t as u32) as u64);
    }
    h
}

/// Deterministic 24-byte L2 3FS-KV blob key scoped by `(model_sig, prefix_len, chained_block_hash)`.
#[inline]
pub fn pkv_l2_blob_key(model_sig: u64, prefix_len: usize, block_hash: u64) -> [u8; 24] {
    let mut out = [0u8; 24];
    out[0..4].copy_from_slice(b"PKV1");
    out[4..12].copy_from_slice(&model_sig.to_le_bytes());
    out[12..16].copy_from_slice(&(prefix_len as u32).to_le_bytes());
    out[16..24].copy_from_slice(&block_hash.to_le_bytes());
    out
}

/// Deterministic 16-byte L2 3FS-KV radix root key `(model_sig, first_block_hash)`.
#[inline]
pub fn pkv_l2_root_key(model_sig: u64, first_block_hash: u64) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&model_sig.to_le_bytes());
    out[8..16].copy_from_slice(&first_block_hash.to_le_bytes());
    out
}

/// Canonical 64-bit Prefix-KV fingerprint for active per-request LoRA scales.
/// Returns `0` when no adapter has non-zero scale (base model).
/// Matches `pkv_compute_slot_lora_key()` in `src/cuda/awzeal_prefix_kv.cuh` bit-for-bit.
pub fn compute_lora_key(scales: &[(usize, f32)]) -> u64 {
    let mut active: Vec<(u32, i32)> = scales
        .iter()
        .filter_map(|&(aid, s)| {
            if s.abs() <= 1e-8 {
                return None;
            }
            let q = ((s as f64) * 10000.0).round() as i64;
            if q == 0 {
                return None;
            }
            Some((aid as u32, q as i32))
        })
        .collect();
    if active.is_empty() {
        return 0;
    }
    active.sort_unstable_by_key(|&(aid, _)| aid);
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for (aid, q) in active {
        h = pkv_mix(h, ((aid as u64) << 32) | ((q as u32) as u64));
    }
    if h == 0 { 1 } else { h }
}

/// Canonical 64-bit Prefix-KV isolation key combining active LoRA scales AND per-request MoE routing.
/// Returns `0` when no LoRA is active AND `routing == default_routing`, preserving full legacy base-key parity.
/// Non-default `(moe_top_k, moe_eq4_rescale)` gets an isolated non-zero key so k=8 and k=16+Eq.4 prefixes
/// NEVER cross-contaminate KV/GDN recurrent state while still getting full Prefix-KV hits within the same mode.
pub fn compute_pkv_key(
    scales: &[(usize, f32)],
    routing: MoeRoutingConfig,
    default_routing: MoeRoutingConfig,
) -> u64 {
    let lora_k = compute_lora_key(scales);
    if routing == default_routing {
        return lora_k;
    }
    let tag: u64 = 0x4D4F_4552_0000_0000u64
        | (((routing.top_k as u32) as u64) << 8)
        | u64::from(routing.eq4_rescale);
    let base = if lora_k == 0 {
        0x517C_C1B7_2722_0A95u64
    } else {
        lora_k
    };
    let h = pkv_mix(base, tag);
    if h == 0 { 2 } else { h }
}

/// Result delivered by a background L2 3FS-KV read worker thread.
pub type L2FetchResult = Result<Option<Vec<u8>>, String>;

/// In-flight non-blocking L2 3FS-KV NVMe read handle attached to a prefilling request
/// so active GPU decode slots never stall while disk I/O runs.
#[derive(Clone)]
pub struct PendingL2Rehydrate {
    pub prefix_len: usize,
    pub lora_key: u64,
    pub fallback_l1: Option<(usize, i32)>,
    pub started_at: Instant,
    rx: Arc<Mutex<Option<Receiver<L2FetchResult>>>>,
}

impl std::fmt::Debug for PendingL2Rehydrate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PendingL2Rehydrate")
            .field("prefix_len", &self.prefix_len)
            .field("lora_key", &self.lora_key)
            .field("fallback_l1", &self.fallback_l1)
            .finish()
    }
}

impl PendingL2Rehydrate {
    pub fn new(
        prefix_len: usize,
        lora_key: u64,
        fallback_l1: Option<(usize, i32)>,
        rx: Receiver<L2FetchResult>,
    ) -> Self {
        Self {
            prefix_len,
            lora_key,
            fallback_l1,
            started_at: Instant::now(),
            rx: Arc::new(Mutex::new(Some(rx))),
        }
    }

    pub fn try_take(&self) -> Option<L2FetchResult> {
        let mut guard = self.rx.lock();
        let rx = guard.as_ref()?;
        match rx.try_recv() {
            Ok(res) => {
                *guard = None;
                Some(res)
            }
            Err(std::sync::mpsc::TryRecvError::Empty) => None,
            Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                *guard = None;
                Some(Err("L2 read worker disconnected".to_string()))
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum L2PollOutcome {
    /// Background NVMe read is still in flight; scheduler should run other active slots.
    Pending,
    /// Request is ready to proceed with prefill (`restored_tokens == 0` on fallback miss).
    Ready(usize),
}

#[derive(Debug, Default, Clone)]
pub struct PrefixKvReqState {
    pub snaps: BTreeSet<usize>,
    pub wait_leader: Option<(u64, usize)>, // (leader_seq_no, shared_boundary_pos)
    pub pending_l2: Option<PendingL2Rehydrate>,
    pub cached_tokens: usize,
    /// Optional upper bound on snapshot positions (set when `recall_context` is active so
    /// turn-local ephemeral recall tokens never pollute the shared Prefix-KV radix tree).
    pub max_snap_len: Option<usize>,
    /// Pending decode-time anchor `(anchor_token_id, target_hist_len)` armed when an anchor
    /// token is sampled and awaiting its forward pass into GPU GDN/SWA state on the next step.
    pub pending_anchor: Option<(i32, usize)>,
    /// Decode positions already anchor-snapshotted for this request (dedup + budget tracking).
    pub anchor_snapped: BTreeSet<usize>,
}

impl PrefixKvReqState {
    #[inline]
    pub fn has_pending_anchor(&self) -> bool {
        self.pending_anchor.is_some()
    }
}

#[derive(Debug, Default, Clone)]
pub struct PrefixKvPolicyStats {
    pub hits: u64,
    pub hit_tokens: u64,
    pub followers: u64,
    pub follower_fallbacks: u64,
    pub inserts: u64,
    pub insert_fail: u64,
    pub anchor_inserts: u64,
    pub anchor_insert_fail: u64,
    pub anchor_hits: u64,
    pub anchor_hit_tokens: u64,
    pub l2_hits: u64,
    pub l2_hit_tokens: u64,
}

pub trait PrefixKvOps {
    fn pkv_enabled(&self) -> bool;
    fn pkv_lora_keyed(&self) -> bool {
        false
    }
    fn pkv_lookup(&self, ids: &[i32], max_p: usize, lora_key: u64) -> Option<(usize, i32)>;
    fn pkv_restore(&mut self, entry_id: i32, slot: usize) -> i32;
    fn pkv_insert(&mut self, slot: usize, ids: &[i32], p: usize, lora_key: u64) -> i32;
    fn pkv_stats(&self) -> Option<[i64; 16]>;
    /// Optional synchronous L2 NVMe/3FS rehydration fallback (used by tests / non-async backends).
    fn pkv_l2_rehydrate(
        &mut self,
        _ids: &[i32],
        _max_p: usize,
        _min_p: usize,
        _lora_key: u64,
    ) -> Option<(usize, i32)> {
        None
    }
    /// Optional non-blocking L2 probe + background NVMe read launcher.
    /// Runs only an in-memory index check on the GPU thread and offloads disk I/O to a worker thread.
    fn pkv_l2_start_rehydrate(
        &mut self,
        _ids: &[i32],
        _max_p: usize,
        _min_p: usize,
        _lora_key: u64,
        _fallback_l1: Option<(usize, i32)>,
    ) -> Option<PendingL2Rehydrate> {
        None
    }
    /// Import a background-fetched L2 blob into GPU L1 on the GPU thread (fast H2D DMA only).
    fn pkv_l2_import_blob(
        &mut self,
        _blob: &[u8],
        _expected_p: usize,
        _lora_key: u64,
        _io_elapsed_ms: f64,
    ) -> Option<i32> {
        None
    }
    /// Optional L2 NVMe/3FS tier telemetry JSON object surfaced under `prefix_kv.l2_3fs`.
    fn pkv_l2_stats(&self) -> Option<Value> {
        None
    }
}

pub struct PrefillView<'a> {
    pub seq_no: u64,
    pub slot: Option<usize>,
    pub is_interactive: bool,
    pub has_multimodal: bool,
    pub lora_key: u64,
    pub prefill_pos: usize,
    pub prompt_ids: &'a [i32],
    pub pkv_wait: Option<(u64, usize)>,
    pub max_snap_len: Option<usize>,
}

pub fn lcp_len(a: &[i32], b: &[i32]) -> usize {
    let n = a.len().min(b.len());
    let mut i = 0;
    while i + PKV_PAGE <= n && a[i..i + PKV_PAGE] == b[i..i + PKV_PAGE] {
        i += PKV_PAGE;
    }
    while i < n && a[i] == b[i] {
        i += 1;
    }
    i
}

pub struct PrefixKvPolicy {
    pub enabled: bool,
    pub min_tokens: usize,
    pub anchor_token_ids: Vec<i32>,
    pub max_anchors_per_req: usize,
    pub stats: PrefixKvPolicyStats,
    anchor_entries: BTreeSet<i32>,
}

impl PrefixKvPolicy {
    pub fn new(enabled: bool, min_tokens: usize) -> Self {
        Self {
            enabled,
            min_tokens: min_tokens.max(PKV_PAGE),
            anchor_token_ids: Vec::new(),
            max_anchors_per_req: DEFAULT_MAX_ANCHORS_PER_REQ,
            stats: PrefixKvPolicyStats::default(),
            anchor_entries: BTreeSet::new(),
        }
    }

    pub fn with_anchor_tokens(mut self, anchor_token_ids: Vec<i32>) -> Self {
        self.set_anchor_tokens(anchor_token_ids);
        self
    }

    pub fn set_anchor_tokens(&mut self, mut anchor_token_ids: Vec<i32>) {
        anchor_token_ids.retain(|&id| id >= 0);
        anchor_token_ids.sort_unstable();
        anchor_token_ids.dedup();
        self.anchor_token_ids = anchor_token_ids;
    }

    #[inline]
    pub fn anchors_enabled(&self) -> bool {
        self.enabled && !self.anchor_token_ids.is_empty()
    }

    #[inline]
    pub fn is_anchor_token(&self, token_id: i32) -> bool {
        self.anchors_enabled() && should_anchor_token(token_id, &self.anchor_token_ids)
    }

    /// Arm a decode-time anchor snapshot when `tok_id` is an anchor token that has been
    /// appended to `hist` (so `target_hist_len == hist.len()`) and will be forwarded into
    /// GPU GDN/SWA state on the next decode step.
    pub fn arm_decode_anchor(
        &self,
        has_multimodal: bool,
        tok_id: i32,
        target_hist_len: usize,
        state: &mut PrefixKvReqState,
    ) -> bool {
        if !self.is_anchor_token(tok_id) || has_multimodal || target_hist_len == 0 {
            return false;
        }
        if matches!(state.max_snap_len, Some(cap) if target_hist_len > cap) {
            return false;
        }
        if state.anchor_snapped.contains(&target_hist_len)
            || state.anchor_snapped.len() >= self.max_anchors_per_req
        {
            return false;
        }
        state.pending_anchor = Some((tok_id, target_hist_len));
        true
    }

    /// Capture a decode-time Prefix-KV anchor snapshot of `slot` at arbitrary token length `pos`
    /// (off the 64-token prefill boundary!). Caller guarantees the GPU slot currently holds the
    /// exact GDN/SWA recurrent state and KV pages for `tokens[..pos]`.
    #[allow(clippy::too_many_arguments)]
    pub fn snapshot_anchor_now<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        slot: usize,
        has_multimodal: bool,
        lora_key: u64,
        tokens: &[i32],
        pos: usize,
        state: &mut PrefixKvReqState,
    ) -> Option<i32> {
        if !self.anchors_enabled() || has_multimodal || pos == 0 || pos > tokens.len() {
            return None;
        }
        if lora_key != 0 && !backend.pkv_lora_keyed() {
            return None;
        }
        if matches!(state.max_snap_len, Some(cap) if pos > cap) {
            return None;
        }
        if state.anchor_snapped.contains(&pos)
            || state.anchor_snapped.len() >= self.max_anchors_per_req
        {
            return None;
        }
        let rc = backend.pkv_insert(slot, &tokens[..pos], pos, lora_key);
        if rc >= 0 {
            state.anchor_snapped.insert(pos);
            self.anchor_entries.insert(rc);
            self.stats.anchor_inserts += 1;
            Some(rc)
        } else {
            self.stats.anchor_insert_fail += 1;
            None
        }
    }

    /// Snapshot any armed decode-time anchor whose token was just forwarded into `slot`.
    /// Must run immediately after the decode forward pass completes while `slot` holds
    /// the exact state for `hist[..hist.len()]`.
    #[allow(clippy::too_many_arguments)]
    pub fn flush_pending_anchor<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        slot: usize,
        has_multimodal: bool,
        lora_key: u64,
        hist: &[i32],
        state: &mut PrefixKvReqState,
    ) -> Option<i32> {
        let Some((_tok_id, target_len)) = state.pending_anchor.take() else {
            return None;
        };
        if hist.len() != target_len {
            return None;
        }
        self.snapshot_anchor_now(backend, slot, has_multimodal, lora_key, hist, target_len, state)
    }

    /// Highest page-aligned snapshot boundary valid for a prompt of length `prompt_len`
    /// with optional `max_snap_len` upper bound.
    ///
    /// Leaves >= 1 prompt token to prefill (`<= prompt_len - 1`) and strictly excludes
    /// token index `cap` and beyond when `max_snap_len == Some(cap)` because `after_chunk`
    /// snapshots `prompt_ids[..prefill_pos]`.
    pub fn max_snap_boundary(prompt_len: usize, max_snap_len: Option<usize>) -> usize {
        if prompt_len <= 1 {
            return 0;
        }
        let upper = match max_snap_len {
            Some(cap) => cap.min(prompt_len - 1),
            None => prompt_len - 1,
        };
        (upper / PKV_PAGE) * PKV_PAGE
    }

    /// Attempt lookup + restore for a request at its current `prefill_pos`.
    /// Returns restored prefix length (0 on miss). Supports both 64-token boundary snapshots
    /// and arbitrary-offset decode-time anchor snapshots.
    #[allow(clippy::too_many_arguments)]
    pub fn try_restore<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        slot: usize,
        lora_key: u64,
        prompt_ids: &[i32],
        prefill_pos: &mut usize,
        hist: &mut Vec<i32>,
        state: &mut PrefixKvReqState,
    ) -> usize {
        let min_prompt_len = if self.anchors_enabled() { 2 } else { PKV_PAGE + 1 };
        if !self.enabled || prompt_ids.len() < min_prompt_len {
            return 0;
        }
        if lora_key != 0 && !backend.pkv_lora_keyed() {
            return 0;
        }
        let max_p = prompt_ids.len() - 1;
        let l1 = backend.pkv_lookup(&prompt_ids[..max_p], max_p, lora_key);
        let l1_p = l1.map(|(p, _)| p).unwrap_or(0);
        let min_l2_p = l1_p.max(*prefill_pos);
        if max_p >= min_l2_p + PKV_PAGE {
            if let Some(pending) =
                backend.pkv_l2_start_rehydrate(&prompt_ids[..max_p], max_p, min_l2_p, lora_key, l1)
            {
                state.pending_l2 = Some(pending);
                state.wait_leader = None;
                return 0;
            }
        }
        let (p, ent, from_l2) = if max_p >= min_l2_p + PKV_PAGE {
            if let Some((lp, lent)) =
                backend.pkv_l2_rehydrate(&prompt_ids[..max_p], max_p, min_l2_p, lora_key)
            {
                if lp > min_l2_p {
                    (lp, lent, true)
                } else if let Some((p1, e1)) = l1 {
                    (p1, e1, false)
                } else {
                    return 0;
                }
            } else if let Some((p1, e1)) = l1 {
                (p1, e1, false)
            } else {
                return 0;
            }
        } else if let Some((p1, e1)) = l1 {
            (p1, e1, false)
        } else {
            return 0;
        };
        self.apply_restored_entry(
            backend,
            slot,
            prompt_ids,
            prefill_pos,
            hist,
            state,
            p,
            ent,
            from_l2,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_restored_entry<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        slot: usize,
        prompt_ids: &[i32],
        prefill_pos: &mut usize,
        hist: &mut Vec<i32>,
        state: &mut PrefixKvReqState,
        p: usize,
        ent: i32,
        from_l2: bool,
    ) -> usize {
        if p <= *prefill_pos {
            return 0;
        }
        let rp = backend.pkv_restore(ent, slot);
        if rp <= 0 || rp as usize != p {
            return 0;
        }
        *prefill_pos = p;
        state.cached_tokens = p;
        hist.clear();
        hist.extend_from_slice(&prompt_ids[..p]);
        state.wait_leader = None;
        state.snaps.retain(|&s| s > p);
        self.stats.hits += 1;
        self.stats.hit_tokens += p as u64;
        if from_l2 {
            self.stats.l2_hits += 1;
            self.stats.l2_hit_tokens += p as u64;
        }
        if (p % PKV_PAGE) != 0 || self.anchor_entries.contains(&ent) {
            self.stats.anchor_hits += 1;
            self.stats.anchor_hit_tokens += p as u64;
        }
        p
    }

    /// Poll an in-flight async L2 rehydration without blocking the GPU scheduler thread.
    #[allow(clippy::too_many_arguments)]
    pub fn poll_pending_l2<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        slot: usize,
        lora_key: u64,
        prompt_ids: &[i32],
        prefill_pos: &mut usize,
        hist: &mut Vec<i32>,
        state: &mut PrefixKvReqState,
    ) -> L2PollOutcome {
        let Some(pending) = state.pending_l2.clone() else {
            return L2PollOutcome::Ready(0);
        };
        let Some(fetch_res) = pending.try_take() else {
            return L2PollOutcome::Pending;
        };
        state.pending_l2 = None;
        let io_ms = pending.started_at.elapsed().as_secs_f64() * 1000.0;
        if let Ok(Some(blob)) = fetch_res {
            if let Some(ent) = backend.pkv_l2_import_blob(&blob, pending.prefix_len, lora_key, io_ms)
            {
                let restored = self.apply_restored_entry(
                    backend,
                    slot,
                    prompt_ids,
                    prefill_pos,
                    hist,
                    state,
                    pending.prefix_len,
                    ent,
                    true,
                );
                if restored > 0 {
                    return L2PollOutcome::Ready(restored);
                }
            }
        }
        if let Some((p1, _)) = pending.fallback_l1 {
            if p1 > *prefill_pos && prompt_ids.len() > 1 {
                let max_p = prompt_ids.len() - 1;
                if let Some((lp, lent)) = backend.pkv_lookup(&prompt_ids[..max_p], max_p, lora_key)
                {
                    let restored = self.apply_restored_entry(
                        backend,
                        slot,
                        prompt_ids,
                        prefill_pos,
                        hist,
                        state,
                        lp,
                        lent,
                        false,
                    );
                    return L2PollOutcome::Ready(restored);
                }
            }
        }
        L2PollOutcome::Ready(0)
    }

    /// Called immediately after slot assignment & reset.
    /// Returns `(restored_tokens, optional (leader_seq_no, boundary_to_add_on_leader))`.
    #[allow(clippy::too_many_arguments)]
    pub fn admit<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        req_seq: u64,
        slot: usize,
        has_multimodal: bool,
        lora_key: u64,
        prompt_ids: &[i32],
        prefill_pos: &mut usize,
        hist: &mut Vec<i32>,
        state: &mut PrefixKvReqState,
        other_prefilling: &[PrefillView<'_>],
    ) -> (usize, Option<(u64, usize)>) {
        state.snaps.clear();
        state.wait_leader = None;
        state.pending_l2 = None;
        state.cached_tokens = 0;
        state.pending_anchor = None;
        state.anchor_snapped.clear();

        if !self.enabled || has_multimodal || (lora_key != 0 && !backend.pkv_lora_keyed()) {
            return (0, None);
        }
        let n = prompt_ids.len();
        if n <= self.min_tokens && !self.anchors_enabled() {
            return (0, None);
        }
        let own = Self::max_snap_boundary(n, state.max_snap_len);
        if n > self.min_tokens && own >= self.min_tokens {
            state.snaps.insert(own);
        }

        let restored = self.try_restore(backend, slot, lora_key, prompt_ids, prefill_pos, hist, state);
        if restored > 0 || state.pending_l2.is_some() {
            return (restored, None);
        }
        if n <= self.min_tokens {
            return (0, None);
        }

        // In-flight dedupe: follow a leader with identical lora_key still before the shared page boundary,
        // clamped by both follower and leader `max_snap_len` so turn-local ephemeral recall tokens
        // never pollute the shared Prefix-KV radix tree via leader snapshots.
        let req_cap = state.max_snap_len.unwrap_or(n - 1).min(n - 1);
        let mut best: Option<(u64, usize)> = None;
        for lead in other_prefilling {
            if lead.seq_no == req_seq
                || lead.slot.is_none()
                || lead.has_multimodal
                || lead.lora_key != lora_key
            {
                continue;
            }
            let lead_cap = lead
                .max_snap_len
                .unwrap_or(lead.prompt_ids.len())
                .min(lead.prompt_ids.len());
            let shared = lcp_len(prompt_ids, lead.prompt_ids)
                .min(req_cap)
                .min(lead_cap);
            let pb = (shared / PKV_PAGE) * PKV_PAGE;
            if pb < self.min_tokens || lead.prefill_pos > pb {
                continue;
            }
            if best.map(|(_, bpb)| pb > bpb).unwrap_or(true) {
                best = Some((lead.seq_no, pb));
            }
        }
        if let Some((lead_seq, pb)) = best {
            state.wait_leader = Some((lead_seq, pb));
            self.stats.followers += 1;
            return (0, Some((lead_seq, pb)));
        }
        (0, None)
    }

    /// Check whether a prefilling request can advance now; resolves waiting followers cleanly.
    #[allow(clippy::too_many_arguments)]
    pub fn check_runnable<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        slot: usize,
        lora_key: u64,
        prompt_ids: &[i32],
        prefill_pos: &mut usize,
        hist: &mut Vec<i32>,
        state: &mut PrefixKvReqState,
        all_prefilling: &[PrefillView<'_>],
    ) -> bool {
        let Some((lead_seq, pb)) = state.wait_leader else {
            return true;
        };
        if let Some(lead) = all_prefilling.iter().find(|v| v.seq_no == lead_seq) {
            if lead.slot.is_some() && lead.prefill_pos < pb {
                return false;
            }
        }
        // Leader reached boundary, passed without snapshot, or vanished -> try restore or fallback
        state.wait_leader = None;
        if *prefill_pos == 0 {
            let r = self.try_restore(backend, slot, lora_key, prompt_ids, prefill_pos, hist, state);
            if r == 0 {
                self.stats.follower_fallbacks += 1;
            }
        }
        true
    }

    /// Leader seq_nos that have an interactive follower waiting on them.
    pub fn leaders_of_waiting_interactive(all_prefilling: &[PrefillView<'_>]) -> Vec<u64> {
        let mut out = Vec::new();
        for v in all_prefilling {
            if v.is_interactive {
                if let Some((lead_seq, _)) = v.pkv_wait {
                    if !out.contains(&lead_seq) {
                        out.push(lead_seq);
                    }
                }
            }
        }
        out
    }

    /// Clamp chunk size so leader lands exactly on its next planned snapshot boundary.
    pub fn clamp(&self, state: &PrefixKvReqState, prefill_pos: usize, take: usize) -> usize {
        if !self.enabled || state.snaps.is_empty() {
            return take;
        }
        if let Some(&nxt) = state.snaps.range((prefill_pos + 1)..).next() {
            if prefill_pos + take > nxt {
                return nxt - prefill_pos;
            }
        }
        take
    }

    /// Snapshot KV + recurrent state if `prefill_pos` just landed on a planned boundary.
    pub fn after_chunk<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        slot: usize,
        lora_key: u64,
        prompt_ids: &[i32],
        prefill_pos: usize,
        state: &mut PrefixKvReqState,
    ) {
        if !self.enabled || (lora_key != 0 && !backend.pkv_lora_keyed()) {
            return;
        }
        if state.snaps.remove(&prefill_pos) {
            if matches!(state.max_snap_len, Some(cap) if prefill_pos > cap) {
                return;
            }
            let rc = backend.pkv_insert(slot, &prompt_ids[..prefill_pos], prefill_pos, lora_key);
            if rc >= 0 {
                self.anchor_entries.remove(&rc);
                self.stats.inserts += 1;
            } else {
                self.stats.insert_fail += 1;
            }
        }
    }

    pub fn stats_json<B: PrefixKvOps + ?Sized>(&self, backend: &B) -> Value {
        if !self.enabled {
            return json!({ "enabled": false });
        }
        let mut obj = serde_json::Map::new();
        if let Some(buf) = backend.pkv_stats() {
            const KEYS: [&str; 16] = [
                "enabled",
                "max_entries",
                "live_entries",
                "snapshot_arena_bytes",
                "extra_page_refs",
                "forks",
                "inserts",
                "hits",
                "misses",
                "evicts",
                "cow_pages",
                "saved_tokens",
                "shared_page_links",
                "used_pages",
                "total_pages",
                "page_bytes",
            ];
            for (k, v) in KEYS.iter().zip(buf.iter()) {
                obj.insert((*k).to_string(), json!(*v));
            }
        } else {
            obj.insert("enabled".into(), json!(true));
        }
        obj.insert("policy_hits".into(), json!(self.stats.hits));
        obj.insert("policy_hit_tokens".into(), json!(self.stats.hit_tokens));
        obj.insert("policy_followers".into(), json!(self.stats.followers));
        obj.insert(
            "policy_follower_fallbacks".into(),
            json!(self.stats.follower_fallbacks),
        );
        obj.insert("policy_inserts".into(), json!(self.stats.inserts));
        obj.insert("policy_insert_fail".into(), json!(self.stats.insert_fail));
        obj.insert("policy_anchor_inserts".into(), json!(self.stats.anchor_inserts));
        obj.insert(
            "policy_anchor_insert_fail".into(),
            json!(self.stats.anchor_insert_fail),
        );
        obj.insert("policy_anchor_hits".into(), json!(self.stats.anchor_hits));
        obj.insert(
            "policy_anchor_hit_tokens".into(),
            json!(self.stats.anchor_hit_tokens),
        );
        obj.insert("policy_l2_hits".into(), json!(self.stats.l2_hits));
        obj.insert(
            "policy_l2_hit_tokens".into(),
            json!(self.stats.l2_hit_tokens),
        );
        obj.insert("anchors_enabled".into(), json!(self.anchors_enabled()));
        obj.insert("anchor_token_ids".into(), json!(self.anchor_token_ids));
        obj.insert("min_tokens".into(), json!(self.min_tokens));
        if let Some(l2) = backend.pkv_l2_stats() {
            obj.insert("l2_3fs".into(), l2);
        }
        Value::Object(obj)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummyPkv {
        stored: Vec<(u64, Vec<i32>, usize)>,
    }
    impl PrefixKvOps for DummyPkv {
        fn pkv_enabled(&self) -> bool {
            true
        }
        fn pkv_lora_keyed(&self) -> bool {
            true
        }
        fn pkv_lookup(&self, ids: &[i32], max_p: usize, lora_key: u64) -> Option<(usize, i32)> {
            let mut best: Option<(usize, i32)> = None;
            for (idx, (lk, toks, p)) in self.stored.iter().enumerate() {
                if *lk == lora_key
                    && *p <= max_p
                    && ids.len() >= *p
                    && ids[..*p] == toks[..*p]
                    && best.map(|(bp, _)| *p > bp).unwrap_or(true)
                {
                    best = Some((*p, idx as i32));
                }
            }
            best
        }
        fn pkv_restore(&mut self, entry_id: i32, _slot: usize) -> i32 {
            self.stored
                .get(entry_id as usize)
                .map(|(_, _, p)| *p as i32)
                .unwrap_or(0)
        }
        fn pkv_insert(&mut self, _slot: usize, ids: &[i32], p: usize, lora_key: u64) -> i32 {
            self.stored.push((lora_key, ids[..p].to_vec(), p));
            (self.stored.len() - 1) as i32
        }
        fn pkv_stats(&self) -> Option<[i64; 16]> {
            None
        }
    }

    #[test]
    fn pkv_clamps_inserts_and_restores_on_second_request() {
        let mut pkv = PrefixKvPolicy::new(true, 128);
        let mut backend = DummyPkv { stored: Vec::new() };
        let prompt: Vec<i32> = (0..150).collect();

        let mut pos1 = 0;
        let mut hist1 = Vec::new();
        let mut st1 = PrefixKvReqState::default();
        let (hit1, _) = pkv.admit(
            &mut backend,
            1,
            0,
            false,
            0,
            &prompt,
            &mut pos1,
            &mut hist1,
            &mut st1,
            &[],
        );
        assert_eq!(hit1, 0);
        // Last boundary before 150 is 128; chunk of 150 must clamp to 128!
        assert_eq!(pkv.clamp(&st1, 0, 150), 128);
        pos1 = 128;
        pkv.after_chunk(&mut backend, 0, 0, &prompt, pos1, &mut st1);
        assert_eq!(pkv.stats.inserts, 1);

        // Second request with same 128-token prefix restores immediately!
        let mut pos2 = 0;
        let mut hist2 = Vec::new();
        let mut st2 = PrefixKvReqState::default();
        let (hit2, _) = pkv.admit(
            &mut backend,
            2,
            1,
            false,
            0,
            &prompt,
            &mut pos2,
            &mut hist2,
            &mut st2,
            &[],
        );
        assert_eq!(hit2, 128);
        assert_eq!(pos2, 128);
        assert_eq!(st2.cached_tokens, 128);
        assert_eq!(pkv.stats.hits, 1);
    }

    #[test]
    fn pkv_lora_keyed_isolates_adapters_and_hits_matching_lora() {
        let mut pkv = PrefixKvPolicy::new(true, 128);
        let mut backend = DummyPkv { stored: Vec::new() };
        let prompt: Vec<i32> = (0..150).collect();

        let k_base = compute_lora_key(&[]);
        let k_a0 = compute_lora_key(&[(0, 1.0)]);
        let k_a0_half = compute_lora_key(&[(0, 0.5)]);
        let k_a1 = compute_lora_key(&[(1, 1.0)]);
        assert_eq!(k_base, 0);
        assert_ne!(k_a0, 0);
        assert_ne!(k_a0, k_a0_half);
        assert_ne!(k_a0, k_a1);
        // Order invariance for multi-adapter mixes
        assert_eq!(
            compute_lora_key(&[(0, 0.7), (2, 0.3)]),
            compute_lora_key(&[(2, 0.3), (0, 0.7)])
        );

        // 1. Insert base prefix
        let (mut pos, mut hist, mut st) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit, _) = pkv.admit(&mut backend, 1, 0, false, k_base, &prompt, &mut pos, &mut hist, &mut st, &[]);
        assert_eq!(hit, 0);
        pkv.after_chunk(&mut backend, 0, k_base, &prompt, 128, &mut st);

        // 2. LoRA adapter 0 must NOT hit base prefix (zero cross-contamination!)
        let (mut pos_l1, mut hist_l1, mut st_l1) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit_l1, _) = pkv.admit(&mut backend, 2, 0, false, k_a0, &prompt, &mut pos_l1, &mut hist_l1, &mut st_l1, &[]);
        assert_eq!(hit_l1, 0);
        pkv.after_chunk(&mut backend, 0, k_a0, &prompt, 128, &mut st_l1);

        // 3. Second request with SAME LoRA adapter 0 @ 1.0 HITS immediately!
        let (mut pos_l2, mut hist_l2, mut st_l2) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit_l2, _) = pkv.admit(&mut backend, 3, 1, false, k_a0, &prompt, &mut pos_l2, &mut hist_l2, &mut st_l2, &[]);
        assert_eq!(hit_l2, 128);

        // 4. Different scale (0.5) or different adapter (1) must NOT hit adapter 0 @ 1.0!
        let (mut pos_h, mut hist_h, mut st_h) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit_h, _) = pkv.admit(&mut backend, 4, 1, false, k_a0_half, &prompt, &mut pos_h, &mut hist_h, &mut st_h, &[]);
        assert_eq!(hit_h, 0);
        let (mut pos_b, mut hist_b, mut st_b) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit_b, _) = pkv.admit(&mut backend, 5, 1, false, k_a1, &prompt, &mut pos_b, &mut hist_b, &mut st_b, &[]);
        assert_eq!(hit_b, 0);

        // 5. Multimodal (vision/audio) requests bypass PrefixKV lookup & insert completely
        let (mut pos_mm, mut hist_mm, mut st_mm) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit_mm, _) = pkv.admit(&mut backend, 6, 1, true, k_base, &prompt, &mut pos_mm, &mut hist_mm, &mut st_mm, &[]);
        assert_eq!(hit_mm, 0);
        assert!(st_mm.snaps.is_empty());
    }

    #[test]
    fn pkv_max_snap_boundary_and_after_chunk_enforce_exact_cap() {
        // Without cap: identical to ((n - 1) / PKV_PAGE) * PKV_PAGE
        assert_eq!(PrefixKvPolicy::max_snap_boundary(0, None), 0);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(1, None), 0);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(128, None), 64);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(129, None), 128);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(150, None), 128);

        // With cap on prompt_len = 250: captures prompt_ids[..pb] (exclusive of index cap)
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(0)), 0);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(63)), 0);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(64)), 64);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(127)), 64);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(128)), 128);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(129)), 128);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(191)), 128);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(192)), 192);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(250)), 192);
        assert_eq!(PrefixKvPolicy::max_snap_boundary(250, Some(500)), 192);
        // Degenerate cap == prompt_len still leaves >= 1 prompt token
        assert_eq!(PrefixKvPolicy::max_snap_boundary(128, Some(128)), 64);

        // Defense-in-depth: after_chunk refuses to insert past max_snap_len even if snaps contains it
        let mut pkv = PrefixKvPolicy::new(true, 128);
        let mut backend = DummyPkv { stored: Vec::new() };
        let prompt: Vec<i32> = (0..250).collect();
        let mut st = PrefixKvReqState {
            max_snap_len: Some(128),
            ..PrefixKvReqState::default()
        };
        st.snaps.insert(192);
        pkv.after_chunk(&mut backend, 0, 0, &prompt, 192, &mut st);
        assert!(backend.stored.is_empty());
        assert_eq!(pkv.stats.inserts, 0);
    }

    #[test]
    fn pkv_concurrent_ephemeral_recall_clamps_leader_snap_to_conversation_prefix() {
        let mut pkv = PrefixKvPolicy::new(true, 128);
        let mut backend = DummyPkv { stored: Vec::new() };

        // Case 1: Shared 128-token conversation prefix + 96 identical ephemeral recall tokens
        // (lcp_len == 224 >= 192, exceeding max_snap_len == 128 by more than 1 full PKV_PAGE).
        let mut lead_prompt: Vec<i32> = (0..128).collect();
        lead_prompt.extend(10_000..10_096); // identical recall block
        lead_prompt.extend(20_000..20_026); // leader final user turn (total 250)

        let mut foll_prompt: Vec<i32> = (0..128).collect();
        foll_prompt.extend(10_000..10_096); // identical recall block
        foll_prompt.extend(30_000..30_026); // follower final user turn (total 250)
        assert_eq!(lcp_len(&lead_prompt, &foll_prompt), 224);

        let mut lead_pos = 0;
        let mut lead_hist = Vec::new();
        let mut lead_st = PrefixKvReqState {
            max_snap_len: Some(128),
            ..PrefixKvReqState::default()
        };
        let (lead_hit, lead_add) = pkv.admit(
            &mut backend,
            1,
            0,
            false,
            0,
            &lead_prompt,
            &mut lead_pos,
            &mut lead_hist,
            &mut lead_st,
            &[],
        );
        assert_eq!(lead_hit, 0);
        assert_eq!(lead_add, None);
        assert_eq!(lead_st.snaps, BTreeSet::from([128]));

        let lead_view = PrefillView {
            seq_no: 1,
            slot: Some(0),
            is_interactive: true,
            has_multimodal: false,
            lora_key: 0,
            prefill_pos: lead_pos,
            prompt_ids: &lead_prompt,
            pkv_wait: lead_st.wait_leader,
            max_snap_len: lead_st.max_snap_len,
        };

        let mut foll_pos = 0;
        let mut foll_hist = Vec::new();
        let mut foll_st = PrefixKvReqState {
            max_snap_len: Some(128),
            ..PrefixKvReqState::default()
        };
        let (foll_hit, foll_add) = pkv.admit(
            &mut backend,
            2,
            1,
            false,
            0,
            &foll_prompt,
            &mut foll_pos,
            &mut foll_hist,
            &mut foll_st,
            &[lead_view],
        );
        assert_eq!(foll_hit, 0);
        // Must clamp leader snap to clean conversation prefix 128, NEVER 192 (recall pollution)!
        assert_eq!(foll_add, Some((1, 128)));
        assert_eq!(foll_st.wait_leader, Some((1, 128)));
        assert_eq!(foll_st.snaps, BTreeSet::from([128]));

        // Simulate leader prefilling to 128 and completing the rest of the prompt
        lead_st.snaps.insert(128);
        assert_eq!(pkv.clamp(&lead_st, 0, 250), 128);
        lead_pos = 128;
        pkv.after_chunk(&mut backend, 0, 0, &lead_prompt, lead_pos, &mut lead_st);
        assert_eq!(backend.stored.len(), 1);
        assert_eq!(backend.stored[0].2, 128);
        assert_eq!(backend.stored[0].1, lead_prompt[..128]);
        assert!(
            backend.stored[0].1.iter().all(|&tok| tok < 10_000),
            "cached prefix must contain zero ephemeral recall tokens"
        );
        // No further snapshot boundary planned in recall region (128..250)
        assert_eq!(pkv.clamp(&lead_st, 128, 122), 122);
        pkv.after_chunk(&mut backend, 0, 0, &lead_prompt, 192, &mut lead_st);
        pkv.after_chunk(&mut backend, 0, 0, &lead_prompt, 250, &mut lead_st);
        assert_eq!(backend.stored.len(), 1);

        // Follower wakes up once leader hits 128 and restores exactly the clean 128-token prefix
        let lead_view_done = PrefillView {
            seq_no: 1,
            slot: Some(0),
            is_interactive: true,
            has_multimodal: false,
            lora_key: 0,
            prefill_pos: 128,
            prompt_ids: &lead_prompt,
            pkv_wait: None,
            max_snap_len: lead_st.max_snap_len,
        };
        assert!(pkv.check_runnable(
            &mut backend,
            1,
            0,
            &foll_prompt,
            &mut foll_pos,
            &mut foll_hist,
            &mut foll_st,
            &[lead_view_done],
        ));
        assert_eq!(foll_pos, 128);
        assert_eq!(foll_st.cached_tokens, 128);

        // Case 2: Conversation prefix < min_tokens (96 < 128), but shared recall pushes lcp_len
        // to 224 >= 128. Clamped pb = 64 < 128, so admit MUST return None (zero leader snap).
        let mut short_lead: Vec<i32> = (1000..1096).collect();
        short_lead.extend(10_000..10_128);
        short_lead.extend(20_000..20_026);
        let mut short_foll: Vec<i32> = (1000..1096).collect();
        short_foll.extend(10_000..10_128);
        short_foll.extend(30_000..30_026);
        assert_eq!(lcp_len(&short_lead, &short_foll), 224);

        let (mut p_sl, mut h_sl) = (0, Vec::new());
        let mut st_sl = PrefixKvReqState {
            max_snap_len: Some(96),
            ..PrefixKvReqState::default()
        };
        let (_, add_sl) = pkv.admit(&mut backend, 3, 0, false, 0, &short_lead, &mut p_sl, &mut h_sl, &mut st_sl, &[]);
        assert_eq!(add_sl, None);
        assert!(st_sl.snaps.is_empty());

        let short_lead_view = PrefillView {
            seq_no: 3,
            slot: Some(0),
            is_interactive: true,
            has_multimodal: false,
            lora_key: 0,
            prefill_pos: 0,
            prompt_ids: &short_lead,
            pkv_wait: None,
            max_snap_len: Some(96),
        };
        let (mut p_sf, mut h_sf) = (0, Vec::new());
        let mut st_sf = PrefixKvReqState {
            max_snap_len: Some(96),
            ..PrefixKvReqState::default()
        };
        let (_, add_sf) = pkv.admit(
            &mut backend,
            4,
            1,
            false,
            0,
            &short_foll,
            &mut p_sf,
            &mut h_sf,
            &mut st_sf,
            &[short_lead_view],
        );
        assert_eq!(add_sf, None);
        assert_eq!(st_sf.wait_leader, None);
        assert!(st_sf.snaps.is_empty());
    }

    #[test]
    fn pkv_concurrent_asymmetric_max_snap_len_honors_stricter_bound() {
        let mut pkv = PrefixKvPolicy::new(true, 128);
        let mut backend = DummyPkv { stored: Vec::new() };

        // Two 260-token prompts sharing 224 tokens (unclamped pb would be 192).
        let mut lead_prompt: Vec<i32> = (0..224).collect();
        lead_prompt.extend(20_000..20_036);
        let mut foll_prompt: Vec<i32> = (0..224).collect();
        foll_prompt.extend(30_000..30_036);

        let check = |pkv: &mut PrefixKvPolicy,
                     backend: &mut DummyPkv,
                     lead_cap: Option<usize>,
                     foll_cap: Option<usize>|
         -> Option<(u64, usize)> {
            let lead_view = PrefillView {
                seq_no: 10,
                slot: Some(0),
                is_interactive: true,
                has_multimodal: false,
                lora_key: 0,
                prefill_pos: 0,
                prompt_ids: &lead_prompt,
                pkv_wait: None,
                max_snap_len: lead_cap,
            };
            let (mut pos, mut hist) = (0, Vec::new());
            let mut st = PrefixKvReqState {
                max_snap_len: foll_cap,
                ..PrefixKvReqState::default()
            };
            let (hit, add_snap) = pkv.admit(
                backend,
                11,
                1,
                false,
                0,
                &foll_prompt,
                &mut pos,
                &mut hist,
                &mut st,
                &[lead_view],
            );
            assert_eq!(hit, 0);
            add_snap
        };

        // Baseline: neither capped -> 192
        assert_eq!(check(&mut pkv, &mut backend, None, None), Some((10, 192)));

        // lead.max_snap_len < follower.max_snap_len -> clamped to leader's cap
        assert_eq!(check(&mut pkv, &mut backend, Some(128), Some(192)), Some((10, 128)));
        assert_eq!(check(&mut pkv, &mut backend, Some(128), None), Some((10, 128)));
        assert_eq!(check(&mut pkv, &mut backend, Some(127), None), None);
        assert_eq!(check(&mut pkv, &mut backend, Some(0), None), None);

        // follower.max_snap_len < lead.max_snap_len -> clamped to follower's cap
        assert_eq!(check(&mut pkv, &mut backend, Some(192), Some(128)), Some((10, 128)));
        assert_eq!(check(&mut pkv, &mut backend, None, Some(128)), Some((10, 128)));
        assert_eq!(check(&mut pkv, &mut backend, None, Some(127)), None);
        assert_eq!(check(&mut pkv, &mut backend, None, Some(0)), None);
    }

    #[test]
    fn pkv_anchor_resolution_autodetects_vocab_and_honors_env_override() {
        let qwen_encode = |s: &str| -> Vec<i32> {
            match s {
                "<tool_call>" => vec![151_657],
                "</tool_call>" => vec![151_658],
                "</think>" => vec![151_668],
                "<|im_end|>" => vec![151_645],
                "<custom_anchor>" => vec![200_001],
                _ => vec![27, 42, 99], // multi-token -> must NOT be accepted as single-token anchor
            }
        };

        // 1. Default auto-detection resolves all 4 single-token GGUF markers sorted & deduplicated
        let auto = resolve_anchor_token_ids(None, qwen_encode);
        assert_eq!(auto, vec![151_645, 151_657, 151_658, 151_668]);
        assert!(should_anchor_token(151_657, &auto));
        assert!(should_anchor_token(151_668, &auto));
        assert!(!should_anchor_token(999, &auto));
        assert!(!should_anchor_token(-1, &auto));

        // 2. Partial vocab (e.g. model without <tool_call> as single token) skips multi-token entries
        let partial = resolve_anchor_token_ids(None, |s| match s {
            "</think>" => vec![151_668],
            "<|im_end|>" => vec![151_645],
            _ => vec![1, 2],
        });
        assert_eq!(partial, vec![151_645, 151_668]);

        // 3. Explicit AWZEAL_PREFIX_ANCHOR_TOKENS override supports numeric IDs, strings, mixed CSV, dedup
        let overridden = resolve_anchor_token_ids(
            Some("151657, </think>, <custom_anchor>, 151657, multi_tok_ignored, -5"),
            qwen_encode,
        );
        assert_eq!(overridden, vec![151_657, 151_668, 200_001]);

        // 4. Explicit disable tokens return empty
        for off in ["", "0", "off", "OFF", "none", "false", "disabled"] {
            assert!(
                resolve_anchor_token_ids(Some(off), qwen_encode).is_empty(),
                "override '{off}' must disable anchor snapshots"
            );
        }
    }

    #[test]
    fn pkv_decode_anchor_snapshots_mid_block_and_hits_on_agent_rewrite() {
        const TOK_THINK_END: i32 = 151_668;
        const TOK_TOOL_CALL: i32 = 151_657;
        const TOK_IM_END: i32 = 151_645;

        let mut pkv = PrefixKvPolicy::new(true, 128)
            .with_anchor_tokens(vec![TOK_TOOL_CALL, TOK_THINK_END, TOK_IM_END]);
        let mut backend = DummyPkv { stored: Vec::new() };

        // Turn 1: 70-token prompt (< min_tokens=128) + decode 3 tokens ending in </think> at pos 73,
        // then 55 tokens + <tool_call> at pos 131 (both OFF the 64-token prefill boundary!).
        let prompt_t1: Vec<i32> = (100..170).collect();
        let (mut pos1, mut hist1, mut st1) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit1, _) = pkv.admit(
            &mut backend,
            1,
            0,
            false,
            0,
            &prompt_t1,
            &mut pos1,
            &mut hist1,
            &mut st1,
            &[],
        );
        assert_eq!(hit1, 0);
        hist1 = prompt_t1.clone();

        // Decode tokens 70, 71, 72 where token 72 is </think> -> arm at len 73
        hist1.push(500);
        assert!(!pkv.arm_decode_anchor(false, 500, hist1.len(), &mut st1));
        hist1.push(501);
        assert!(!pkv.arm_decode_anchor(false, 501, hist1.len(), &mut st1));
        hist1.push(TOK_THINK_END);
        assert_eq!(hist1.len(), 73);
        assert!(pkv.arm_decode_anchor(false, TOK_THINK_END, hist1.len(), &mut st1));
        assert!(st1.has_pending_anchor());

        // Next decode step forwards TOK_THINK_END into slot 0 -> flush snapshots exact len 73!
        let snap73 = pkv.flush_pending_anchor(&mut backend, 0, false, 0, &hist1, &mut st1);
        assert!(snap73.is_some());
        assert!(!st1.has_pending_anchor());
        assert_eq!(pkv.stats.anchor_inserts, 1);

        // Continue decoding to pos 131 where token 130 is <tool_call>
        for i in 73..130 {
            hist1.push(1000 + i as i32);
        }
        hist1.push(TOK_TOOL_CALL);
        assert_eq!(hist1.len(), 131);
        assert!(pkv.arm_decode_anchor(false, TOK_TOOL_CALL, hist1.len(), &mut st1));
        let snap131 = pkv.flush_pending_anchor(&mut backend, 0, false, 0, &hist1, &mut st1);
        assert!(snap131.is_some());
        assert_eq!(pkv.stats.anchor_inserts, 2);

        // Turn 2a: agent keeps prompt + thinking up to </think> (len 73) and rewrites post-think answer
        let mut prompt_t2a = hist1[..73].to_vec();
        prompt_t2a.extend(9000..9020);
        let (mut pos2a, mut hist2a, mut st2a) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit2a, _) = pkv.admit(
            &mut backend,
            2,
            1,
            false,
            0,
            &prompt_t2a,
            &mut pos2a,
            &mut hist2a,
            &mut st2a,
            &[],
        );
        assert_eq!(hit2a, 73);
        assert_eq!(pos2a, 73);
        assert_eq!(st2a.cached_tokens, 73);
        assert_eq!(hist2a, hist1[..73]);
        assert_eq!(pkv.stats.anchor_hits, 1);
        assert_eq!(pkv.stats.anchor_hit_tokens, 73);

        // Turn 2b: agent keeps up to <tool_call> (len 131) and rewrites tool-call JSON body
        let mut prompt_t2b = hist1[..131].to_vec();
        prompt_t2b.extend(8000..8025);
        let (mut pos2b, mut hist2b, mut st2b) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit2b, _) = pkv.admit(
            &mut backend,
            3,
            1,
            false,
            0,
            &prompt_t2b,
            &mut pos2b,
            &mut hist2b,
            &mut st2b,
            &[],
        );
        assert_eq!(hit2b, 131);
        assert_eq!(pos2b, 131);
        assert_eq!(pkv.stats.anchor_hits, 2);
        assert_eq!(pkv.stats.anchor_hit_tokens, 73 + 131);

        let stats = pkv.stats_json(&backend);
        assert_eq!(stats["anchors_enabled"], json!(true));
        assert_eq!(stats["policy_anchor_inserts"], json!(2));
        assert_eq!(stats["policy_anchor_hits"], json!(2));
    }

    #[test]
    fn pkv_decode_anchors_preserve_64tok_boundaries_and_pick_deepest_match() {
        const TOK_TOOL_CALL: i32 = 151_657;
        let mut pkv = PrefixKvPolicy::new(true, 128).with_anchor_tokens(vec![TOK_TOOL_CALL]);
        let mut backend = DummyPkv { stored: Vec::new() };

        // Prompt of 150 tokens -> 64-tok boundary snapshot at 128
        let prompt: Vec<i32> = (0..150).collect();
        let (mut pos, mut hist, mut st) = (0, Vec::new(), PrefixKvReqState::default());
        let _ = pkv.admit(&mut backend, 1, 0, false, 0, &prompt, &mut pos, &mut hist, &mut st, &[]);
        assert_eq!(pkv.clamp(&st, 0, 150), 128);
        pkv.after_chunk(&mut backend, 0, 0, &prompt, 128, &mut st);
        assert_eq!(pkv.stats.inserts, 1);

        // Decode 7 tokens, emitting <tool_call> at pos 157 (mid-block!)
        hist = prompt.clone();
        hist.extend(200..206);
        hist.push(TOK_TOOL_CALL);
        assert_eq!(hist.len(), 157);
        assert!(pkv.arm_decode_anchor(false, TOK_TOOL_CALL, hist.len(), &mut st));
        assert!(pkv.flush_pending_anchor(&mut backend, 0, false, 0, &hist, &mut st).is_some());

        // Request diverging at pos 135 (after 128 boundary, before 157 anchor) -> hits boundary 128!
        let mut q_boundary = prompt[..135].to_vec();
        q_boundary.extend(5000..5020);
        let (mut p_b, mut h_b, mut st_b) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit_b, _) = pkv.admit(&mut backend, 2, 1, false, 0, &q_boundary, &mut p_b, &mut h_b, &mut st_b, &[]);
        assert_eq!(hit_b, 128);
        assert_eq!(pkv.stats.anchor_hits, 0);

        // Request matching through <tool_call> (pos 157) -> hits deeper anchor 157 (NOT 128)!
        let mut q_anchor = hist.clone();
        q_anchor.extend(6000..6015);
        let (mut p_a, mut h_a, mut st_a) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit_a, _) = pkv.admit(&mut backend, 3, 1, false, 0, &q_anchor, &mut p_a, &mut h_a, &mut st_a, &[]);
        assert_eq!(hit_a, 157);
        assert_eq!(pkv.stats.anchor_hits, 1);
    }

    #[test]
    fn pkv_decode_anchors_enforce_lora_recall_vision_and_budget_guards() {
        const TOK_THINK_END: i32 = 151_668;
        let mut pkv = PrefixKvPolicy::new(true, 128).with_anchor_tokens(vec![TOK_THINK_END]);
        pkv.max_anchors_per_req = 2;
        let mut backend = DummyPkv { stored: Vec::new() };

        let mut toks: Vec<i32> = (0..80).collect();
        toks[72] = TOK_THINK_END;

        // 1. Ephemeral recall cap (max_snap_len = 64) blocks decode anchor at pos 73
        let mut st_rec = PrefixKvReqState {
            max_snap_len: Some(64),
            ..PrefixKvReqState::default()
        };
        assert!(!pkv.arm_decode_anchor(false, TOK_THINK_END, 73, &mut st_rec));
        assert!(pkv.snapshot_anchor_now(&mut backend, 0, false, 0, &toks, 73, &mut st_rec).is_none());

        // 2. Vision request never snapshots decode anchors
        let mut st_vis = PrefixKvReqState::default();
        assert!(!pkv.arm_decode_anchor(true, TOK_THINK_END, 73, &mut st_vis));
        assert!(pkv.snapshot_anchor_now(&mut backend, 0, true, 0, &toks, 73, &mut st_vis).is_none());

        // 3. LoRA-keyed isolation for decode anchors
        let k_lora = compute_lora_key(&[(0, 1.0)]);
        let mut st_lora = PrefixKvReqState::default();
        assert!(pkv.snapshot_anchor_now(&mut backend, 0, false, k_lora, &toks, 73, &mut st_lora).is_some());
        // Duplicate pos 73 is deduplicated cleanly
        assert!(pkv.snapshot_anchor_now(&mut backend, 0, false, k_lora, &toks, 73, &mut st_lora).is_none());
        // Second distinct pos 75 succeeds; third pos 78 hits max_anchors_per_req=2 cap
        assert!(pkv.snapshot_anchor_now(&mut backend, 0, false, k_lora, &toks, 75, &mut st_lora).is_some());
        assert!(pkv.snapshot_anchor_now(&mut backend, 0, false, k_lora, &toks, 78, &mut st_lora).is_none());

        // Base request (lora_key = 0) must NOT hit LoRA anchor; matching LoRA request hits 75!
        let (mut p0, mut h0, mut s0) = (0, Vec::new(), PrefixKvReqState::default());
        assert_eq!(pkv.admit(&mut backend, 10, 1, false, 0, &toks, &mut p0, &mut h0, &mut s0, &[]).0, 0);
        let (mut p1, mut h1, mut s1) = (0, Vec::new(), PrefixKvReqState::default());
        assert_eq!(pkv.admit(&mut backend, 11, 1, false, k_lora, &toks, &mut p1, &mut h1, &mut s1, &[]).0, 75);
    }

    #[test]
    fn pkv_l2_rehydrates_on_l1_miss_and_beats_shorter_l1_hit() {
        struct L2DummyPkv {
            l1: Vec<(u64, Vec<i32>, usize)>,
            l2: Vec<(u64, Vec<i32>, usize)>,
            rehydrates: usize,
        }
        impl PrefixKvOps for L2DummyPkv {
            fn pkv_enabled(&self) -> bool { true }
            fn pkv_lora_keyed(&self) -> bool { true }
            fn pkv_lookup(&self, ids: &[i32], max_p: usize, lora_key: u64) -> Option<(usize, i32)> {
                let mut best: Option<(usize, i32)> = None;
                for (idx, (lk, toks, p)) in self.l1.iter().enumerate() {
                    if *lk == lora_key && *p <= max_p && ids.len() >= *p && ids[..*p] == toks[..*p]
                        && best.map(|(bp, _)| *p > bp).unwrap_or(true) {
                        best = Some((*p, idx as i32));
                    }
                }
                best
            }
            fn pkv_restore(&mut self, entry_id: i32, _slot: usize) -> i32 {
                self.l1.get(entry_id as usize).map(|(_, _, p)| *p as i32).unwrap_or(0)
            }
            fn pkv_insert(&mut self, _slot: usize, ids: &[i32], p: usize, lora_key: u64) -> i32 {
                self.l1.push((lora_key, ids[..p].to_vec(), p));
                (self.l1.len() - 1) as i32
            }
            fn pkv_stats(&self) -> Option<[i64; 16]> { None }
            fn pkv_l2_rehydrate(&mut self, ids: &[i32], max_p: usize, min_p: usize, lora_key: u64) -> Option<(usize, i32)> {
                let mut best: Option<(usize, Vec<i32>)> = None;
                for (lk, toks, p) in &self.l2 {
                    if *lk == lora_key && *p > min_p && *p <= max_p && ids.len() >= *p && ids[..*p] == toks[..*p]
                        && best.as_ref().map(|(bp, _)| *p > *bp).unwrap_or(true) {
                        best = Some((*p, toks.clone()));
                    }
                }
                let (p, toks) = best?;
                self.rehydrates += 1;
                self.l1.push((lora_key, toks, p));
                Some((p, (self.l1.len() - 1) as i32))
            }
            fn pkv_l2_stats(&self) -> Option<Value> {
                Some(json!({ "enabled": true, "rehydrate_hits": self.rehydrates }))
            }
        }
        let prompt: Vec<i32> = (0..300).collect();
        let mut backend = L2DummyPkv {
            l1: vec![(0, prompt[..128].to_vec(), 128)],
            l2: vec![(0, prompt[..256].to_vec(), 256)],
            rehydrates: 0,
        };
        let mut pkv = PrefixKvPolicy::new(true, 128);
        let (mut pos, mut hist, mut st) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit, _) = pkv.admit(&mut backend, 1, 0, false, 0, &prompt, &mut pos, &mut hist, &mut st, &[]);
        assert_eq!(hit, 256);
        assert_eq!(pkv.stats.l2_hits, 1);
        assert_eq!(pkv.stats.l2_hit_tokens, 256);
        let stats = pkv.stats_json(&backend);
        assert_eq!(stats["policy_l2_hits"], json!(1));
        assert_eq!(stats["l2_3fs"]["enabled"], json!(true));
    }

    #[test]
    fn pkv_async_l2_rehydrate_yields_until_ready_then_restores() {
        struct AsyncL2Dummy {
            l1: Vec<(u64, Vec<i32>, usize)>,
            tx_hold: Option<std::sync::mpsc::Sender<L2FetchResult>>,
        }
        impl PrefixKvOps for AsyncL2Dummy {
            fn pkv_enabled(&self) -> bool { true }
            fn pkv_lora_keyed(&self) -> bool { true }
            fn pkv_lookup(&self, _ids: &[i32], _max_p: usize, _lk: u64) -> Option<(usize, i32)> { None }
            fn pkv_restore(&mut self, entry_id: i32, _slot: usize) -> i32 {
                self.l1.get(entry_id as usize).map(|(_, _, p)| *p as i32).unwrap_or(0)
            }
            fn pkv_insert(&mut self, _slot: usize, ids: &[i32], p: usize, lk: u64) -> i32 {
                self.l1.push((lk, ids[..p].to_vec(), p));
                (self.l1.len() - 1) as i32
            }
            fn pkv_stats(&self) -> Option<[i64; 16]> { None }
            fn pkv_l2_start_rehydrate(
                &mut self, _ids: &[i32], _max_p: usize, _min_p: usize, lora_key: u64, fallback_l1: Option<(usize, i32)>,
            ) -> Option<PendingL2Rehydrate> {
                let (tx, rx) = std::sync::mpsc::channel();
                self.tx_hold = Some(tx);
                Some(PendingL2Rehydrate::new(256, lora_key, fallback_l1, rx))
            }
            fn pkv_l2_import_blob(&mut self, _blob: &[u8], expected_p: usize, lora_key: u64, _io_ms: f64) -> Option<i32> {
                self.l1.push((lora_key, vec![0; expected_p], expected_p));
                Some((self.l1.len() - 1) as i32)
            }
        }
        let prompt: Vec<i32> = (0..300).collect();
        let mut backend = AsyncL2Dummy { l1: Vec::new(), tx_hold: None };
        let mut pkv = PrefixKvPolicy::new(true, 128);
        let (mut pos, mut hist, mut st) = (0, Vec::new(), PrefixKvReqState::default());
        let (hit, _) = pkv.admit(&mut backend, 1, 0, false, 0, &prompt, &mut pos, &mut hist, &mut st, &[]);
        assert_eq!(hit, 0);
        assert!(st.pending_l2.is_some());
        assert_eq!(pkv.poll_pending_l2(&mut backend, 0, 0, &prompt, &mut pos, &mut hist, &mut st), L2PollOutcome::Pending);
        backend.tx_hold.take().unwrap().send(Ok(Some(vec![1, 2, 3, 4]))).unwrap();
        assert_eq!(pkv.poll_pending_l2(&mut backend, 0, 0, &prompt, &mut pos, &mut hist, &mut st), L2PollOutcome::Ready(256));
        assert_eq!(pos, 256);
        assert_eq!(pkv.stats.l2_hits, 1);
    }
}
