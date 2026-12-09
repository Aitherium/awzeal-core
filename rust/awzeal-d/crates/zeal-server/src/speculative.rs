//! Speculative decoding drafters & statistics matching `awzeal_qwen4_v2_spec_serve.py`
//! and `awzeal_spec_verify.py`:
//!   - `DFlash2Drafter` with `Climb7HistoryMatcher` (pre-draft & draft-verified M=16 copy escalation)
//!     and `DCutController` (confidence-based dynamic verify width selection)
//!   - `SamDrafter` (native C Suffix Automaton via `q4_sam_*` or fast Rust n-gram fallback)
//!   - `NgramDrafter` (pure Rust prompt-lookup drafter)

use serde_json::{Value, json};
use std::collections::HashMap;
use std::time::Instant;

pub trait SpecBackendOps {
    fn spec_available(&self) -> bool;
    fn df2_ready(&self) -> bool;
    fn sam_available(&self) -> bool;

    fn df2_propose(
        &mut self,
        slot: usize,
        anchor_tok: i32,
        ctx_pos: usize,
        b_prop: usize,
        out_block: &mut [i32; 16],
        out_confs: &mut [f32; 16],
    ) -> i32;

    fn sam_create(&mut self, max_ctx_hint: usize) -> Option<usize>;
    fn sam_free(&mut self, sam_handle: usize);
    fn sam_reset(&mut self, sam_handle: usize);
    fn sam_append(&mut self, sam_handle: usize, toks: &[i32]) -> i32;
    fn sam_propose(
        &mut self,
        sam_handle: usize,
        k_req: usize,
        min_ctx_len: usize,
        ewma_alpha: f32,
        out_buf: &mut [i32; 32],
        meta3: &mut [i32; 3],
    ) -> i32;
}

/// Port of `Climb7HistoryMatcher` from `awzeal_spec_verify.py`.
#[derive(Debug, Default)]
pub struct Climb7HistoryMatcher {
    toks: Vec<i32>,
    table4: HashMap<[i32; 4], Vec<usize>>,
}

impl Climb7HistoryMatcher {
    pub fn reset(&mut self, ids: &[i32]) {
        self.toks.clear();
        self.table4.clear();
        self.append(ids);
    }

    pub fn append(&mut self, ids: &[i32]) {
        for &tok in ids {
            let idx = self.toks.len();
            self.toks.push(tok);
            if idx >= 3 {
                let key = [
                    self.toks[idx - 3],
                    self.toks[idx - 2],
                    self.toks[idx - 1],
                    self.toks[idx],
                ];
                let bucket = self.table4.entry(key).or_default();
                bucket.push(idx);
                if bucket.len() > 8 {
                    bucket.remove(0);
                }
            }
        }
    }

    pub fn match_long_ngram(
        &self,
        anchor: i32,
        min_ngram: usize,
        draft: &[i32],
        min_agree: usize,
        min_copy: usize,
        max_out: usize,
    ) -> Vec<i32> {
        let n = self.toks.len();
        if max_out < min_copy
            || min_copy < 2
            || min_ngram < 4
            || n + 1 < min_ngram
            || n < 3
            || draft.len() < min_agree
        {
            return Vec::new();
        }
        let key = [self.toks[n - 3], self.toks[n - 2], self.toks[n - 1], anchor];
        let Some(cands) = self.table4.get(&key) else {
            return Vec::new();
        };
        let mut best: Option<(usize, usize, usize, usize)> = None; // (back, agree, len, idx)
        for &idx in cands.iter().rev() {
            let avail = 1 + n.saturating_sub(idx + 1);
            let cand_len = max_out.min(avail);
            if cand_len < min_copy {
                continue;
            }
            let mut back = 4usize;
            while back < 32 && idx >= back && n >= back && self.toks[idx - back] == self.toks[n - back] {
                back += 1;
            }
            if back < min_ngram {
                continue;
            }
            let lim = draft.len().min(cand_len - 1);
            let mut agree = 0usize;
            while agree < lim && self.toks[idx + 1 + agree] == draft[agree] {
                agree += 1;
            }
            if agree < min_agree {
                continue;
            }
            let better = match best {
                None => true,
                Some((bb, ba, bl, _)) => {
                    back > bb || (back == bb && (agree > ba || (agree == ba && cand_len > bl)))
                }
            };
            if better {
                best = Some((back, agree, cand_len, idx));
            }
        }
        let Some((_, _, best_len, best_idx)) = best else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(best_len);
        out.push(anchor);
        out.extend_from_slice(&self.toks[best_idx + 1..best_idx + best_len]);
        out
    }

    pub fn match_draft_verified(
        &self,
        anchor: i32,
        draft: &[i32],
        min_agree: usize,
        min_copy: usize,
        max_out: usize,
    ) -> Vec<i32> {
        self.match_long_ngram(anchor, 4, draft, min_agree, min_copy, max_out)
    }

    pub fn match_long_ngram_predraft(
        &self,
        anchor: i32,
        min_ngram: usize,
        min_copy: usize,
        max_out: usize,
    ) -> Vec<i32> {
        let n = self.toks.len();
        if max_out < min_copy || min_copy < 2 || min_ngram < 6 || n + 1 < min_ngram || n < 3 {
            return Vec::new();
        }
        let key = [self.toks[n - 3], self.toks[n - 2], self.toks[n - 1], anchor];
        let Some(cands) = self.table4.get(&key) else {
            return Vec::new();
        };
        let mut best: Option<(usize, usize, usize)> = None; // (back, len, idx)
        for &idx in cands.iter().rev() {
            let avail = 1 + n.saturating_sub(idx + 1);
            let cand_len = max_out.min(avail);
            if cand_len < min_copy {
                continue;
            }
            let mut back = 4usize;
            while back < 32 && idx >= back && n >= back && self.toks[idx - back] == self.toks[n - back] {
                back += 1;
            }
            if back < min_ngram {
                continue;
            }
            let better = match best {
                None => true,
                Some((bb, bl, _)) => back > bb || (back == bb && cand_len > bl),
            };
            if better {
                best = Some((back, cand_len, idx));
            }
        }
        let Some((_, best_len, best_idx)) = best else {
            return Vec::new();
        };
        let mut out = Vec::with_capacity(best_len);
        out.push(anchor);
        out.extend_from_slice(&self.toks[best_idx + 1..best_idx + best_len]);
        out
    }
}

/// Port of `DCutController` from `awzeal_spec_verify.py`.
#[derive(Debug, Clone)]
pub struct DCutController {
    r_min: usize,
    draft_ms: f64,
    verify_ms: [f64; 16],
    gamma: f64,
}

impl DCutController {
    pub fn new(r_min: usize) -> Self {
        let mut verify_ms = [0.0f64; 16];
        for (k, slot) in verify_ms.iter_mut().enumerate() {
            *slot = 6.74 + 1.15 * (k as f64);
        }
        Self {
            r_min: r_min.max(1),
            draft_ms: 2.0,
            verify_ms,
            gamma: 1.0,
        }
    }

    pub fn select_verify_len(&self, confs: &[f32], max_len: usize) -> usize {
        if max_len <= 1 {
            return max_len;
        }
        let r_min = self.r_min.clamp(1, max_len);
        let mut surv = vec![1.0f64; max_len];
        let mut util = vec![1.0f64; max_len];
        for k in 1..max_len {
            let c = confs
                .get(k - 1)
                .copied()
                .unwrap_or(0.0)
                .clamp(1e-6, 1.0) as f64;
            surv[k] = surv[k - 1] * c.powf(self.gamma);
            util[k] = util[k - 1] + surv[k];
        }
        let mut best_r = max_len;
        let mut best_tp = -1.0f64;
        for r in r_min..=max_len {
            let denom = (self.draft_ms + self.verify_ms[(r - 1).min(15)]).max(0.01);
            let tp = util[r - 1] / denom;
            if tp > best_tp {
                best_tp = tp;
                best_r = r;
            }
        }
        best_r
    }

    pub fn observe(&mut self, draft_ms: f64, verify_size: usize, verify_ms: f64) {
        let a = 0.15;
        self.draft_ms = (1.0 - a) * self.draft_ms + a * draft_ms;
        if (1..=16).contains(&verify_size) {
            let idx = verify_size - 1;
            self.verify_ms[idx] = (1.0 - a) * self.verify_ms[idx] + a * verify_ms;
        }
    }
}

/// Pure-Rust prompt-lookup n-gram drafter (used directly or as fallback when `q4_sam_*` is absent).
#[derive(Debug)]
pub struct RustNgramDrafter {
    max_n: usize,
    min_n: usize,
    adaptive: bool,
    toks: Vec<i32>,
    idx: HashMap<Vec<i32>, usize>,
    occ: HashMap<Vec<i32>, usize>,
}

impl RustNgramDrafter {
    pub fn new(max_n: usize, min_n: usize, adaptive: bool) -> Self {
        let max_n = max_n.max(1);
        let min_n = min_n.clamp(1, max_n);
        Self {
            max_n,
            min_n,
            adaptive,
            toks: Vec::new(),
            idx: HashMap::new(),
            occ: HashMap::new(),
        }
    }

    pub fn reset(&mut self, ids: &[i32]) {
        self.toks.clear();
        self.idx.clear();
        self.occ.clear();
        self.append(ids);
    }

    pub fn append(&mut self, new: &[i32]) {
        for &tok in new {
            if !self.toks.is_empty() {
                let last_i = self.toks.len() - 1;
                for n in self.min_n..=self.max_n.min(last_i + 1) {
                    let key = self.toks[last_i + 1 - n..=last_i].to_vec();
                    self.idx.insert(key.clone(), last_i);
                    *self.occ.entry(key).or_insert(0) += 1;
                }
            }
            self.toks.push(tok);
        }
    }

    pub fn propose(&self, k: usize) -> (Vec<i32>, i32) {
        if k == 0 || self.toks.is_empty() {
            return (Vec::new(), 0);
        }
        let last_i = self.toks.len() - 1;
        for n in (self.min_n..=self.max_n.min(last_i + 1)).rev() {
            let key = &self.toks[last_i + 1 - n..=last_i];
            if let Some(&j) = self.idx.get(key) {
                let occ = self.occ.get(key).copied().unwrap_or(1);
                let cap = if self.adaptive && self.min_n >= 2 {
                    match n {
                        2 => {
                            if occ < 2 {
                                0
                            } else {
                                k.min(if occ >= 5 { 3 } else { 2 })
                            }
                        }
                        3 => k.min(if occ >= 3 { 5 } else { 3 }),
                        4 | 5 => k.min(if occ >= 2 { k } else { 5 }),
                        _ => k,
                    }
                } else {
                    k
                };
                if cap > 0 {
                    let end = (j + 1 + cap).min(self.toks.len());
                    return (self.toks[j + 1..end].to_vec(), 1);
                }
                break;
            }
        }
        (Vec::new(), 0)
    }
}

pub enum ReqDrafter {
    DFlash2 {
        slot: usize,
        use_dcut: bool,
        use_climb7: bool,
        hm: Climb7HistoryMatcher,
        n_seen: usize,
        pending_tok: i32,
        last_source: i32,
        last_used_copy: bool,
        last_draft_ms: f64,
    },
    Sam {
        sam_handle: Option<usize>,
        fallback: Option<RustNgramDrafter>,
        min_ctx_len: usize,
        adaptive: bool,
        ewma_alpha: f32,
        n_seen: usize,
        last_source: i32,
    },
    Ngram {
        inner: RustNgramDrafter,
        n_seen: usize,
        last_source: i32,
    },
}

impl ReqDrafter {
    pub fn n_seen(&self) -> usize {
        match self {
            Self::DFlash2 { n_seen, .. }
            | Self::Sam { n_seen, .. }
            | Self::Ngram { n_seen, .. } => *n_seen,
        }
    }

    pub fn last_source(&self) -> i32 {
        match self {
            Self::DFlash2 { last_source, .. }
            | Self::Sam { last_source, .. }
            | Self::Ngram { last_source, .. } => *last_source,
        }
    }

    pub fn append<B: SpecBackendOps + ?Sized>(&mut self, backend: &mut B, new: &[i32]) {
        if new.is_empty() {
            return;
        }
        match self {
            Self::DFlash2 {
                hm,
                n_seen,
                pending_tok,
                ..
            } => {
                if *pending_tok >= 0 {
                    let mut chunk = Vec::with_capacity(new.len());
                    chunk.push(*pending_tok);
                    chunk.extend_from_slice(&new[..new.len() - 1]);
                    hm.append(&chunk);
                } else if new.len() > 1 {
                    hm.append(&new[..new.len() - 1]);
                }
                *pending_tok = *new.last().unwrap();
                *n_seen += new.len();
            }
            Self::Sam {
                sam_handle,
                fallback,
                n_seen,
                ..
            } => {
                if let Some(h) = *sam_handle {
                    let _ = backend.sam_append(h, new);
                } else if let Some(fb) = fallback.as_mut() {
                    fb.append(new);
                }
                *n_seen += new.len();
            }
            Self::Ngram { inner, n_seen, .. } => {
                inner.append(new);
                *n_seen += new.len();
            }
        }
    }

    pub fn propose<B: SpecBackendOps + ?Sized>(
        &mut self,
        backend: &mut B,
        dcut: &DCutController,
        k: usize,
    ) -> (Vec<i32>, f64) {
        if k == 0 {
            return (Vec::new(), 0.0);
        }
        match self {
            Self::DFlash2 {
                slot,
                use_dcut,
                use_climb7,
                hm,
                n_seen,
                pending_tok,
                last_source,
                last_used_copy,
                last_draft_ms,
            } => {
                if *n_seen < 2 || *pending_tok < 0 {
                    *last_source = 0;
                    *last_used_copy = false;
                    return (Vec::new(), 0.0);
                }
                let max_block = (k + 1).min(16);
                let min_copy_k = if max_block < 12 { 8 } else { 10 };
                if *use_climb7 && max_block >= 10 {
                    let pre = hm.match_long_ngram_predraft(*pending_tok, 8, min_copy_k, max_block);
                    if pre.len() >= 2 {
                        *last_draft_ms = 0.0;
                        *last_used_copy = true;
                        *last_source = 5;
                        let end = pre.len().min(max_block);
                        return (pre[1..end].to_vec(), 0.0);
                    }
                }
                let b_prop = max_block.min(8);
                let ctx_pos = *n_seen - 1;
                let mut out_block = [0i32; 16];
                let mut out_confs = [0.0f32; 16];
                let t0 = Instant::now();
                let n_prop = backend.df2_propose(
                    *slot,
                    *pending_tok,
                    ctx_pos,
                    b_prop,
                    &mut out_block,
                    &mut out_confs,
                );
                let dt_s = t0.elapsed().as_secs_f64();
                *last_draft_ms = dt_s * 1000.0;
                if n_prop <= 0 {
                    *last_source = 0;
                    *last_used_copy = false;
                    return (Vec::new(), dt_s);
                }
                let np = (n_prop as usize).min(15);
                let mut draft: Vec<i32> = out_block[1..=np].to_vec();
                let confs = &out_confs[..np];
                *last_used_copy = false;

                if *use_climb7 && max_block >= 10 {
                    let mut cand =
                        hm.match_long_ngram(*pending_tok, 6, &draft, 1, min_copy_k, max_block);
                    if cand.is_empty() {
                        cand = hm.match_draft_verified(
                            *pending_tok,
                            &draft,
                            draft.len().min(4),
                            min_copy_k,
                            max_block,
                        );
                    }
                    if cand.len() >= 2 {
                        *last_used_copy = true;
                        *last_source = 5;
                        let end = cand.len().min(max_block);
                        return (cand[1..end].to_vec(), dt_s);
                    }
                }

                if *use_dcut {
                    let vlen = dcut.select_verify_len(confs, draft.len() + 1);
                    let keep = vlen.saturating_sub(1).max(1);
                    draft.truncate(keep);
                }
                *last_source = 4;
                (draft, dt_s)
            }
            Self::Sam {
                sam_handle,
                fallback,
                min_ctx_len,
                adaptive,
                ewma_alpha,
                last_source,
                ..
            } => {
                let k_req = k.min(32);
                let t0 = Instant::now();
                if let Some(h) = *sam_handle {
                    let mut out_buf = [0i32; 32];
                    let mut meta3 = [0i32; 3];
                    let ewma = if *adaptive { *ewma_alpha } else { -1.0 };
                    let n = backend.sam_propose(h, k_req, *min_ctx_len, ewma, &mut out_buf, &mut meta3);
                    *last_source = meta3[2];
                    let dt = t0.elapsed().as_secs_f64();
                    if n > 0 {
                        return (out_buf[..(n as usize).min(32)].to_vec(), dt);
                    }
                    return (Vec::new(), dt);
                }
                if let Some(fb) = fallback.as_ref() {
                    let (d, src) = fb.propose(k_req);
                    *last_source = src;
                    return (d, t0.elapsed().as_secs_f64());
                }
                (Vec::new(), 0.0)
            }
            Self::Ngram {
                inner, last_source, ..
            } => {
                let t0 = Instant::now();
                let (d, src) = inner.propose(k);
                *last_source = src;
                (d, t0.elapsed().as_secs_f64())
            }
        }
    }

    pub fn observe(&mut self, dcut: &mut DCutController, drafted: usize, accepted: usize, verify_ms: f64) {
        match self {
            Self::DFlash2 {
                use_dcut,
                last_used_copy,
                last_draft_ms,
                ..
            } => {
                if *use_dcut && !*last_used_copy {
                    dcut.observe(*last_draft_ms, drafted + 1, verify_ms);
                }
            }
            Self::Sam { ewma_alpha, .. } => {
                if drafted > 0 {
                    let r = accepted as f32 / drafted as f32;
                    *ewma_alpha = 0.82 * *ewma_alpha + 0.18 * r;
                }
            }
            Self::Ngram { .. } => {}
        }
    }

    pub fn close<B: SpecBackendOps + ?Sized>(&mut self, backend: &mut B) {
        if let Self::Sam { sam_handle, .. } = self {
            if let Some(h) = sam_handle.take() {
                backend.sam_free(h);
            }
        }
    }
}

#[derive(Debug, Default, Clone)]
pub struct SpecStats {
    pub spec_steps: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub emitted: u64,
    pub plain_steps: u64,
    pub idiom_steps: u64,
    pub dflash2_steps: u64,
    pub copy_steps: u64,
    pub draft_gpu_s: f64,
    pub spec_gpu_s: f64,
}

impl SpecStats {
    pub fn to_json(&self, enabled: bool, k: usize, drafter: &str) -> Value {
        let alpha = if self.drafted > 0 {
            ((self.accepted as f64 / self.drafted as f64) * 10000.0).round() / 10000.0
        } else {
            0.0
        };
        let tps_step = if self.spec_steps > 0 {
            ((self.emitted as f64 / self.spec_steps as f64) * 1000.0).round() / 1000.0
        } else {
            0.0
        };
        json!({
            "enabled": enabled,
            "k": k,
            "drafter": drafter,
            "spec_steps": self.spec_steps,
            "drafted": self.drafted,
            "accepted": self.accepted,
            "emitted": self.emitted,
            "plain_steps": self.plain_steps,
            "idiom_steps": self.idiom_steps,
            "dflash2_steps": self.dflash2_steps,
            "copy_steps": self.copy_steps,
            "alpha": alpha,
            "tokens_per_spec_step": tps_step,
            "draft_gpu_s": (self.draft_gpu_s * 10000.0).round() / 10000.0,
            "spec_gpu_s": (self.spec_gpu_s * 10000.0).round() / 10000.0,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn climb7_predraft_matches_long_repeated_suffix() {
        let mut hm = Climb7HistoryMatcher::default();
        // Repeat a 10-token phrase followed by a 12-token continuation
        let mut seq: Vec<i32> = (100..125).collect();
        seq.extend_from_slice(&[999, 998]);
        // Append prefix 100..107 into history; anchor = 107
        seq.extend_from_slice(&[100, 101, 102, 103, 104, 105, 106]);
        hm.reset(&seq);
        let matched = hm.match_long_ngram_predraft(107, 8, 10, 16);
        assert!(matched.len() >= 10);
        assert_eq!(matched[0], 107);
        assert_eq!(matched[1], 108);
        assert_eq!(matched[2], 109);
    }

    #[test]
    fn dcut_selects_shorter_width_when_confidence_drops() {
        let ctrl = DCutController::new(2);
        let high = [0.98f32; 7];
        let low = [0.1f32; 7];
        let r_high = ctrl.select_verify_len(&high, 8);
        let r_low = ctrl.select_verify_len(&low, 8);
        assert!(r_high > r_low);
        assert_eq!(r_low, 2);
    }
}
