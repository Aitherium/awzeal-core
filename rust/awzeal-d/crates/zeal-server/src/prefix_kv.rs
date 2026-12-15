//! Shared-Prefix KV Cache host policy matching `awzeal_prefix_kv.py`.
//!
//! Coordinates radix lookup/restore, snapshot boundary planning, chunk clamping,
//! and in-flight leader/follower deduplication on the dedicated GPU scheduler thread.

use crate::backend::MoeRoutingConfig;
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub const PKV_PAGE: usize = 64;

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

#[derive(Debug, Default, Clone)]
pub struct PrefixKvReqState {
    pub snaps: BTreeSet<usize>,
    pub wait_leader: Option<(u64, usize)>, // (leader_seq_no, shared_boundary_pos)
    pub cached_tokens: usize,
    /// Optional upper bound on snapshot positions (set when `recall_context` is active so
    /// turn-local ephemeral recall tokens never pollute the shared Prefix-KV radix tree).
    pub max_snap_len: Option<usize>,
}

#[derive(Debug, Default, Clone)]
pub struct PrefixKvPolicyStats {
    pub hits: u64,
    pub hit_tokens: u64,
    pub followers: u64,
    pub follower_fallbacks: u64,
    pub inserts: u64,
    pub insert_fail: u64,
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
}

pub struct PrefillView<'a> {
    pub seq_no: u64,
    pub slot: Option<usize>,
    pub is_interactive: bool,
    pub has_vision: bool,
    pub lora_key: u64,
    pub prefill_pos: usize,
    pub prompt_ids: &'a [i32],
    pub pkv_wait: Option<(u64, usize)>,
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
    pub stats: PrefixKvPolicyStats,
}

impl PrefixKvPolicy {
    pub fn new(enabled: bool, min_tokens: usize) -> Self {
        Self {
            enabled,
            min_tokens: min_tokens.max(PKV_PAGE),
            stats: PrefixKvPolicyStats::default(),
        }
    }

    fn last_boundary(n: usize) -> usize {
        if n <= 1 {
            return 0;
        }
        ((n - 1) / PKV_PAGE) * PKV_PAGE
    }

    /// Attempt lookup + restore for a request at its current `prefill_pos`.
    /// Returns restored prefix length (0 on miss).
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
        if !self.enabled || prompt_ids.len() <= PKV_PAGE {
            return 0;
        }
        if lora_key != 0 && !backend.pkv_lora_keyed() {
            return 0;
        }
        let max_p = prompt_ids.len() - 1;
        let Some((p, ent)) = backend.pkv_lookup(&prompt_ids[..max_p], max_p, lora_key) else {
            return 0;
        };
        if p <= *prefill_pos {
            return 0;
        }
        let rp = backend.pkv_restore(ent, slot);
        if rp as usize != p {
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
        p
    }

    /// Called immediately after slot assignment & reset.
    /// Returns `(restored_tokens, optional (leader_seq_no, boundary_to_add_on_leader))`.
    #[allow(clippy::too_many_arguments)]
    pub fn admit<B: PrefixKvOps + ?Sized>(
        &mut self,
        backend: &mut B,
        req_seq: u64,
        slot: usize,
        has_vision: bool,
        lora_key: u64,
        prompt_ids: &[i32],
        prefill_pos: &mut usize,
        hist: &mut Vec<i32>,
        state: &mut PrefixKvReqState,
        other_prefilling: &[PrefillView<'_>],
    ) -> (usize, Option<(u64, usize)>) {
        state.snaps.clear();
        state.wait_leader = None;
        state.cached_tokens = 0;

        if !self.enabled || has_vision || (lora_key != 0 && !backend.pkv_lora_keyed()) {
            return (0, None);
        }
        let n = prompt_ids.len();
        if n <= self.min_tokens {
            return (0, None);
        }
        let snap_cap = state.max_snap_len.unwrap_or(n).min(n);
        let own = Self::last_boundary(snap_cap);
        if own >= self.min_tokens {
            state.snaps.insert(own);
        }

        let restored = self.try_restore(backend, slot, lora_key, prompt_ids, prefill_pos, hist, state);
        if restored > 0 {
            return (restored, None);
        }

        // In-flight dedupe: follow a leader with identical lora_key still before the shared page boundary
        let mut best: Option<(u64, usize)> = None;
        for lead in other_prefilling {
            if lead.seq_no == req_seq
                || lead.slot.is_none()
                || lead.has_vision
                || lead.lora_key != lora_key
            {
                continue;
            }
            let shared = lcp_len(prompt_ids, lead.prompt_ids).min(n - 1);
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
            let rc = backend.pkv_insert(slot, &prompt_ids[..prefill_pos], prefill_pos, lora_key);
            if rc >= 0 {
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
        obj.insert("min_tokens".into(), json!(self.min_tokens));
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
            for (idx, (lk, toks, p)) in self.stored.iter().enumerate() {
                if *lk == lora_key && *p <= max_p && ids.len() >= *p && ids[..*p] == toks[..*p] {
                    return Some((*p, idx as i32));
                }
            }
            None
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
    }
}
