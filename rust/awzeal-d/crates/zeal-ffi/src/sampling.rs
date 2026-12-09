//! Fast zero-Python host fallback sampler for 248K-vocab logits.
//!
//! Bit-exact port of `awzeal_ple_cache.c::awzeal_sample_logits_f32`:
//! supports `temperature`, `top_p`, `top_k`, `min_p`, `repetition_penalty`,
//! `presence_penalty`, `frequency_penalty`, and deterministic SplitMix64 `seed`.

use std::cell::RefCell;
use std::cmp::Ordering;

use serde::{Deserialize, Serialize};

/// SplitMix64 step constant matching `awzeal_qwen4_v2_serve.py` and `awzeal_spec_verify.py`.
pub const SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;

/// Sampling parameters for a single generation request.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            seed: None,
        }
    }
}

impl SamplingParams {
    /// True if any host-only token penalty is active.
    #[inline]
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
            || (self.repetition_penalty - 1.0).abs() > 1e-6
    }

    /// True if this request requires host logit sampling instead of GPU-only `q4_batch_decode_sampled`.
    /// Matches `awzeal_qwen4_v2_serve.py::_GenRequest::needs_host_sampling`.
    #[inline]
    pub fn needs_host_sampling(&self) -> bool {
        if self.has_penalties() {
            return true;
        }
        if self.temperature <= 1e-5 || self.top_k == 1 {
            return false;
        }
        self.top_k > 1 || self.min_p > 0.0 || self.seed.is_some()
    }

    /// Temperature passed to GPU sampling (`q4_batch_decode_sampled` / `q4_sample_last_gpu`).
    #[inline]
    pub fn effective_gpu_temperature(&self) -> f32 {
        if self.top_k == 1 && !self.has_penalties() {
            0.0
        } else {
            self.temperature
        }
    }
}

/// Deterministic per-step seed sequence matching `awzeal_qwen4_v2_serve.py`.
#[derive(Debug, Clone, Copy)]
pub struct SeedStream {
    state: u64,
}

impl SeedStream {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    /// Initialize from current monotonic/wall nanoseconds when no explicit seed was provided.
    pub fn from_entropy() -> Self {
        let ns = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x517C_C1B7_2722_0A95);
        Self { state: ns }
    }

    #[inline]
    pub fn next_seed(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SEED_STEP);
        self.state
    }
}

/// SplitMix64 uniform `[0.0, 1.0)` matching `awzeal_ple_cache.c::splitmix64_u01` bit-for-bit.
#[inline]
pub fn splitmix64_u01(seed: u64) -> f64 {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    ((z >> 11) as f64) * (1.0 / 9_007_199_254_740_992.0)
}

#[derive(Clone, Copy)]
struct Cand {
    val: f32,
    id: i32,
}

#[inline]
fn cmp_cand_desc(a: &Cand, b: &Cand) -> Ordering {
    if a.val > b.val {
        Ordering::Less
    } else if a.val < b.val {
        Ordering::Greater
    } else {
        a.id.cmp(&b.id)
    }
}

#[inline]
fn minheap_sift_down(h: &mut [Cand], mut i: usize) {
    let n = h.len();
    loop {
        let l = (i << 1) + 1;
        let r = l + 1;
        let mut sm = i;
        if l < n && (h[l].val < h[sm].val || (h[l].val == h[sm].val && h[l].id > h[sm].id)) {
            sm = l;
        }
        if r < n && (h[r].val < h[sm].val || (h[r].val == h[sm].val && h[r].id > h[sm].id)) {
            sm = r;
        }
        if sm == i {
            break;
        }
        h.swap(i, sm);
        i = sm;
    }
}

/// Reusable scratch buffers to eliminate per-token heap allocations during 248K-vocab host sampling.
#[derive(Default)]
pub struct SamplerScratch {
    work_logits: Vec<f32>,
    cands: Vec<Cand>,
    probs: Vec<f64>,
    id_buf: Vec<i32>,
}

impl SamplerScratch {
    pub fn new() -> Self {
        Self::default()
    }
}

thread_local! {
    static TL_SCRATCH: RefCell<SamplerScratch> = RefCell::new(SamplerScratch::new());
}

/// Sample one token ID from `logits` using thread-local reusable scratch buffers.
///
/// Mirrors `awzeal_ple_cache.c::awzeal_sample_logits_f32` in pure Rust (~100-150 µs on 248K vocab).
pub fn sample_logits_f32(
    logits: &[f32],
    greedy_id: i32,
    params: &SamplingParams,
    hist_ids: &[i32],
    gen_ids: &[i32],
    seed: u64,
) -> i32 {
    TL_SCRATCH.with(|cell| {
        let mut scratch = cell.borrow_mut();
        sample_logits_f32_with_scratch(
            &mut scratch,
            logits,
            greedy_id,
            params,
            hist_ids,
            gen_ids,
            seed,
        )
    })
}

/// Sample one token ID from `logits` using caller-owned `SamplerScratch` (zero allocation in steady state).
pub fn sample_logits_f32_with_scratch(
    scratch: &mut SamplerScratch,
    logits: &[f32],
    greedy_id: i32,
    params: &SamplingParams,
    hist_ids: &[i32],
    gen_ids: &[i32],
    seed: u64,
) -> i32 {
    let vocab_size = logits.len();
    if vocab_size == 0 {
        return greedy_id;
    }

    let temperature = params.temperature;
    let top_p = params.top_p;
    let top_k = params.top_k;
    let min_p = params.min_p;
    let repetition_penalty = params.repetition_penalty;
    let presence_penalty = params.presence_penalty;
    let frequency_penalty = params.frequency_penalty;

    let has_rep = (repetition_penalty - 1.0).abs() > 1e-6 && !hist_ids.is_empty();
    let has_pf =
        (presence_penalty.abs() > 1e-6 || frequency_penalty.abs() > 1e-6) && !gen_ids.is_empty();
    let has_pen = has_rep || has_pf;

    if !has_pen && (temperature <= 1e-5 || top_k == 1) {
        return greedy_id;
    }

    let lg: &[f32] = if has_pen {
        scratch.work_logits.clear();
        scratch.work_logits.extend_from_slice(logits);
        let work = &mut scratch.work_logits;

        if has_rep {
            let take = hist_ids.len().min(2048);
            let src = &hist_ids[hist_ids.len() - take..];
            scratch.id_buf.clear();
            for &id in src {
                if id >= 0 && (id as usize) < vocab_size {
                    scratch.id_buf.push(id);
                }
            }
            if !scratch.id_buf.is_empty() {
                scratch.id_buf.sort_unstable();
                let rp = repetition_penalty.max(1e-3);
                let mut prev = -1i32;
                for &id in &scratch.id_buf {
                    if id == prev {
                        continue;
                    }
                    prev = id;
                    let idx = id as usize;
                    let v = work[idx];
                    work[idx] = if v > 0.0 { v / rp } else { v * rp };
                }
            }
        }

        if has_pf {
            scratch.id_buf.clear();
            for &id in gen_ids {
                if id >= 0 && (id as usize) < vocab_size {
                    scratch.id_buf.push(id);
                }
            }
            if !scratch.id_buf.is_empty() {
                scratch.id_buf.sort_unstable();
                let mut i = 0usize;
                let m = scratch.id_buf.len();
                while i < m {
                    let id = scratch.id_buf[i];
                    let mut j = i + 1;
                    while j < m && scratch.id_buf[j] == id {
                        j += 1;
                    }
                    let cnt = (j - i) as f32;
                    work[id as usize] -= presence_penalty + frequency_penalty * cnt;
                    i = j;
                }
            }
        }
        scratch.work_logits.as_slice()
    } else {
        logits
    };

    if temperature <= 1e-5 || top_k == 1 {
        let mut best_id = 0i32;
        let mut best_v = lg[0];
        for (i, &v) in lg.iter().enumerate().skip(1) {
            if v > best_v {
                best_v = v;
                best_id = i as i32;
            }
        }
        return best_id;
    }

    scratch.cands.clear();
    if top_k > 1 && top_k <= 512 && (top_k as usize) < vocab_size {
        let k = top_k as usize;
        scratch.cands.reserve(k);
        for (i, &v) in lg[..k].iter().enumerate() {
            scratch.cands.push(Cand {
                val: v,
                id: i as i32,
            });
        }
        for i in (0..(k >> 1)).rev() {
            minheap_sift_down(&mut scratch.cands, i);
        }
        let mut root_v = scratch.cands[0].val;
        for (i, &v) in lg.iter().enumerate().skip(k) {
            if v > root_v {
                scratch.cands[0] = Cand {
                    val: v,
                    id: i as i32,
                };
                minheap_sift_down(&mut scratch.cands, 0);
                root_v = scratch.cands[0].val;
            }
        }
        scratch.cands.sort_unstable_by(cmp_cand_desc);
    } else {
        let mut max_v = lg[0];
        let mut max_id = 0i32;
        for (i, &v) in lg.iter().enumerate().skip(1) {
            if v > max_v {
                max_v = v;
                max_id = i as i32;
            }
        }
        let thresh = max_v - 20.0 * temperature;
        for (i, &v) in lg.iter().enumerate() {
            if v >= thresh {
                scratch.cands.push(Cand {
                    val: v,
                    id: i as i32,
                });
            }
        }
        if scratch.cands.is_empty() {
            return max_id;
        }
        scratch.cands.sort_unstable_by(cmp_cand_desc);
        if top_k > 1 && scratch.cands.len() > top_k as usize {
            scratch.cands.truncate(top_k as usize);
        }
    }

    let mut n_cand = scratch.cands.len();
    scratch.probs.clear();
    scratch.probs.reserve(n_cand);

    let inv_t = 1.0f64 / (temperature as f64);
    let top_v = scratch.cands[0].val as f64;
    let mut sum_p = 0.0f64;
    for c in &scratch.cands[..n_cand] {
        let p = (((c.val as f64) - top_v) * inv_t).exp();
        scratch.probs.push(p);
        sum_p += p;
    }
    if !sum_p.is_finite() || sum_p <= 0.0 {
        return scratch.cands[0].id;
    }
    let inv_sum = 1.0 / sum_p;
    for p in &mut scratch.probs[..n_cand] {
        *p *= inv_sum;
    }

    if min_p > 0.0 && min_p < 1.0 && n_cand > 1 {
        let cut_p = (min_p as f64) * scratch.probs[0];
        let mut keep = 1usize;
        while keep < n_cand && scratch.probs[keep] >= cut_p {
            keep += 1;
        }
        if keep < n_cand {
            n_cand = keep;
            let s2: f64 = scratch.probs[..n_cand].iter().sum();
            if s2 > 0.0 {
                let is2 = 1.0 / s2;
                for p in &mut scratch.probs[..n_cand] {
                    *p *= is2;
                }
            }
        }
    }

    if top_p > 0.0 && top_p < 1.0 && n_cand > 1 {
        let mut acc = 0.0f64;
        let mut keep = n_cand;
        for (i, &p) in scratch.probs[..n_cand].iter().enumerate() {
            acc += p;
            if acc >= top_p as f64 {
                keep = i + 1;
                break;
            }
        }
        if keep < n_cand {
            n_cand = keep;
            let s2: f64 = scratch.probs[..n_cand].iter().sum();
            if s2 > 0.0 {
                let is2 = 1.0 / s2;
                for p in &mut scratch.probs[..n_cand] {
                    *p *= is2;
                }
            }
        }
    }

    let u = splitmix64_u01(seed);
    let mut cdf = 0.0f64;
    let mut chosen = scratch.cands[n_cand - 1].id;
    for i in 0..n_cand {
        cdf += scratch.probs[i];
        if cdf >= u {
            chosen = scratch.cands[i].id;
            break;
        }
    }
    chosen
}
