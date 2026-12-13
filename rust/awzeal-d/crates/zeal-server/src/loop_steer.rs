//! Controlled Reflection & Loop-Escape Steerer (`AWZEAL_LOOP_STEER`).
//!
//! Zero-CUDA-ABI-break Rust sampler/scheduler guard that detects autoregressive
//! repetition loops in `< 1 µs/tok` and steers the slot out of the attractor basin:
//!
//! - **Inside `<think>` (`in_think == true`):** queues a natural reflective pivot
//!   ending in `</think>\n` token-by-token through `decode_batch` so the KV cache stays
//!   100% synced, paired with a decaying negative logit bias on repeated span tokens.
//! - **Outside `<think>` (content/code/lyrics):** never injects `<think>` prose; engages
//!   a decaying host-sampling escape window (direct negative logit biases on repeated
//!   span tokens + boosted presence/frequency/repetition penalties + temporary
//!   temperature/top_k relaxation), escalating to clean EOS termination only if the slot
//!   re-enters a loop `max_steers` times.
//! - **Benchmark transparency:** controlled per-request via JSON `"loop_steer": true|false`
//!   or HTTP header `X-Awzeal-Loop-Steer: 0|1` (defaulting to `AWZEAL_LOOP_STEER` env) and
//!   disclosed in `/health`, response JSON (`awzeal_loop_steer`), and `X-Awzeal-Loop-Steers`.

use crate::backend::SamplingParams;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet, VecDeque};
use std::env;
use std::fs::OpenOptions;
use std::io::Write;
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_THINK_PIVOT_TEXT: &str = "\nWait — I'm circling on that phrasing. Let me step back, commit to the clean structure, and write the final answer now.\n</think>\n";

fn parse_env_bool(key: &str, default: bool) -> bool {
    match env::var(key) {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "1" | "true" | "yes" | "on" => true,
            "0" | "false" | "no" | "off" => false,
            _ => default,
        },
        Err(_) => default,
    }
}

#[derive(Debug, Clone)]
pub struct LoopSteerConfig {
    pub default_enabled: bool,
    pub max_steers: u32,
    pub cooldown_tokens: usize,
    pub escape_steps: usize,
    pub base_penalty: f32,
    pub escape_temp: f32,
    pub think_pivot_text: String,
    pub harvest_log_path: Option<String>,
}

impl Default for LoopSteerConfig {
    fn default() -> Self {
        Self {
            default_enabled: false,
            max_steers: 3,
            cooldown_tokens: 32,
            escape_steps: 36,
            base_penalty: -8.0,
            escape_temp: 0.45,
            think_pivot_text: DEFAULT_THINK_PIVOT_TEXT.to_string(),
            harvest_log_path: None,
        }
    }
}

impl LoopSteerConfig {
    pub fn from_env() -> Self {
        let mut cfg = Self::default();
        cfg.default_enabled = parse_env_bool("AWZEAL_LOOP_STEER", false);
        if let Ok(v) = env::var("AWZEAL_LOOP_STEER_MAX") {
            if let Ok(n) = v.trim().parse::<u32>() {
                cfg.max_steers = n.clamp(1, 8);
            }
        }
        if let Ok(v) = env::var("AWZEAL_LOOP_STEER_COOLDOWN") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.cooldown_tokens = n.clamp(8, 256);
            }
        }
        if let Ok(v) = env::var("AWZEAL_LOOP_STEER_ESCAPE_STEPS") {
            if let Ok(n) = v.trim().parse::<usize>() {
                cfg.escape_steps = n.clamp(8, 128);
            }
        }
        if let Ok(v) = env::var("AWZEAL_LOOP_STEER_PENALTY") {
            if let Ok(f) = v.trim().parse::<f32>() {
                if f.is_finite() {
                    let neg = if f > 0.0 { -f } else { f };
                    cfg.base_penalty = neg.clamp(-20.0, -1.0);
                }
            }
        }
        if let Ok(v) = env::var("AWZEAL_LOOP_STEER_ESCAPE_TEMP") {
            if let Ok(f) = v.trim().parse::<f32>() {
                if f.is_finite() {
                    cfg.escape_temp = f.clamp(0.10, 1.20);
                }
            }
        }
        if let Ok(v) = env::var("AWZEAL_LOOP_STEER_PIVOT_TEXT") {
            if !v.trim().is_empty() {
                cfg.think_pivot_text = v;
            }
        }
        if let Ok(v) = env::var("AWZEAL_LOOP_STEER_LOG") {
            let trimmed = v.trim();
            if !trimmed.is_empty() {
                cfg.harvest_log_path = Some(trimmed.to_string());
            }
        }
        cfg
    }
}

/// Pre-resolved tokenizer IDs shared across all requests on the GPU scheduler thread.
#[derive(Debug, Clone, Default)]
pub struct LoopSteerTokens {
    pub pivot_ids: Vec<i32>,
    pub eos_id: i32,
    pub protected_ids: HashSet<i32>,
    pub think_open_id: Option<i32>,
    pub think_close_id: Option<i32>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum LoopReason {
    ExactSuffixRepeat,
    LowBigramNovelty,
    RollingNgramRepeat,
}

#[derive(Debug, Clone, Copy)]
pub struct LoopDetection {
    pub reason: LoopReason,
    pub period: usize,
    pub novelty: f32,
    pub span_len: usize,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LoopSteerSummary {
    pub enabled: bool,
    pub steers: u32,
    pub think_pivots: u32,
    pub content_escapes: u32,
    pub forced_eos: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct LoopSteerGlobalStats {
    pub requests_enabled: u64,
    pub steers_total: u64,
    pub think_pivots_total: u64,
    pub content_escapes_total: u64,
    pub forced_eos_total: u64,
}

impl LoopSteerGlobalStats {
    pub fn to_health_json(&self, cfg: &LoopSteerConfig) -> Value {
        json!({
            "default_enabled": cfg.default_enabled,
            "max_steers": cfg.max_steers,
            "cooldown_tokens": cfg.cooldown_tokens,
            "escape_steps": cfg.escape_steps,
            "base_penalty": cfg.base_penalty,
            "escape_temp": cfg.escape_temp,
            "log_enabled": cfg.harvest_log_path.is_some(),
            "requests_enabled": self.requests_enabled,
            "steers_total": self.steers_total,
            "think_pivots_total": self.think_pivots_total,
            "content_escapes_total": self.content_escapes_total,
            "forced_eos_total": self.forced_eos_total,
            "request_field": "loop_steer",
            "request_header": "X-Awzeal-Loop-Steer",
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DetectMode {
    /// Inside `<think>...</think>`: keep sharp thresholds so thinking canaries pivot cleanly.
    Think,
    /// Normal content prose outside `<think>`: tightened short-period (4×) and rolling
    /// n-gram overlap (0.72) to avoid false positives on 3-line choruses/tables/prose.
    Prose,
    /// Structured JSON / code / markdown-table output outside `<think>`: requires verbatim
    /// exact suffix repetition (`3..=11` repeated 4×, `12..=128` repeated 2×) or extreme
    /// verbatim collapse (bigram novelty < 0.16 / n-gram overlap >= 0.85, skipping fuzzy
    /// rolling n-gram checks when distinct JSON objects are actively being emitted).
    Structured,
}

#[inline]
fn content_after_think(emitted_text: &str) -> &str {
    if let Some(idx) = emitted_text.rfind("</think>") {
        &emitted_text[idx + "</think>".len()..]
    } else {
        emitted_text
    }
}

#[inline]
fn tail_slice(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut start = s.len() - max_bytes;
    while start < s.len() && !s.is_char_boundary(start) {
        start += 1;
    }
    &s[start..]
}

/// Count JSON key-value colons (`"key":`) in a byte slice, ignoring escaped quotes (`\"`).
fn count_json_kv_colons(bytes: &[u8]) -> usize {
    let mut count = 0usize;
    let n = bytes.len();
    let mut i = 0usize;
    while i < n {
        if bytes[i] == b'"' {
            // Skip escaped quotes `\"` (odd number of preceding backslashes)
            let mut bs = 0usize;
            let mut j = i;
            while j > 0 && bytes[j - 1] == b'\\' {
                bs += 1;
                j -= 1;
            }
            if bs % 2 == 0 {
                let mut k = i + 1;
                while k < n && (bytes[k] == b' ' || bytes[k] == b'\t') {
                    k += 1;
                }
                if k < n && bytes[k] == b':' {
                    count += 1;
                    i = k + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    count
}

/// Detect whether the emitted content (after any `</think>`) is structured JSON, JSONL,
/// source code, or a markdown table.
pub fn is_structured_output(emitted_text: &str) -> bool {
    let content = content_after_think(emitted_text);
    let trimmed = content.trim_start();
    if trimmed.is_empty() {
        return false;
    }

    // 1. Currently inside an open markdown fenced code/data block (``` ... )
    if content.matches("```").count() % 2 == 1 {
        return true;
    }

    let tail = tail_slice(content, 2048);
    let bytes = tail.as_bytes();
    let kv_colons = count_json_kv_colons(bytes);
    let mut braces = 0usize;
    let mut brackets = 0usize;
    let mut semicolons = 0usize;
    for &b in bytes {
        match b {
            b'{' | b'}' => braces += 1,
            b'[' | b']' => brackets += 1,
            b';' => semicolons += 1,
            _ => {}
        }
    }

    // 2. JSON / JSONL object or array key-value density
    let starts_json = trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.starts_with("```json")
        || trimmed.starts_with("```JSON")
        || trimmed.starts_with("```jsonl");
    if (starts_json && kv_colons >= 2) || (kv_colons >= 3 && (braces >= 2 || brackets >= 2)) {
        return true;
    }

    // 3. Markdown pipe tables and unfenced source code
    let mut pipe_table_lines = 0usize;
    let mut code_kw_lines = 0usize;
    for line in tail.lines() {
        let lt = line.trim();
        if lt.starts_with('|') && lt.bytes().filter(|&b| b == b'|').count() >= 2 {
            pipe_table_lines += 1;
        }
        if lt.starts_with("def ")
            || lt.starts_with("fn ")
            || lt.starts_with("pub fn ")
            || lt.starts_with("pub struct ")
            || lt.starts_with("pub enum ")
            || lt.starts_with("struct ")
            || lt.starts_with("impl ")
            || lt.starts_with("class ")
            || lt.starts_with("import ")
            || lt.starts_with("from ")
            || lt.starts_with("const ")
            || lt.starts_with("let ")
            || lt.starts_with("var ")
            || lt.starts_with("function ")
            || lt.starts_with("interface ")
            || lt.starts_with("type ")
            || lt.starts_with("package ")
            || lt.starts_with("#include ")
            || lt.starts_with("SELECT ")
            || lt.starts_with("CREATE TABLE ")
            || lt.starts_with("return ")
        {
            code_kw_lines += 1;
        }
    }
    if pipe_table_lines >= 3 {
        return true;
    }
    if code_kw_lines >= 3 && (braces >= 4 || semicolons >= 4 || code_kw_lines >= 5) {
        return true;
    }

    false
}

/// Normalize a JSON object slice by stripping ASCII whitespace outside string literals so
/// object-equality checks ignore indentation differences.
fn normalize_json_fragment(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_str = false;
    let mut escaped = false;
    for ch in s.chars() {
        if in_str {
            out.push(ch);
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_str = false;
            }
        } else if ch == '"' {
            in_str = true;
            out.push(ch);
        } else if !ch.is_ascii_whitespace() {
            out.push(ch);
        }
    }
    out
}

/// Return `true` when the recent content tail is actively emitting distinct, non-cycling
/// JSON objects whose values vary (e.g., Kimodo clip arrays, Plutus multi-agent arrays,
/// code-review JSONL findings). Returns `false` if objects repeat verbatim, form a
/// multi-object cycle (e.g. `A, B, A, B` or restarting an earlier sequence), or if the
/// model has stalled for >= 512 bytes without closing an object.
pub fn has_distinct_recent_json_objects(emitted_text: &str) -> bool {
    let content = content_after_think(emitted_text);
    let tail = tail_slice(content, 4096);
    let bytes = tail.as_bytes();

    let mut in_str = false;
    let mut escaped = false;
    let mut open_stack: Vec<usize> = Vec::new();
    let mut completed: Vec<(usize, usize, usize)> = Vec::new();

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_str = false;
            }
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'{' => open_stack.push(i),
            b'}' => {
                if let Some(start) = open_stack.pop() {
                    let depth = open_stack.len();
                    let slice = &bytes[start..=i];
                    if slice.len() >= 12 && count_json_kv_colons(slice) >= 1 {
                        completed.push((depth, start, i));
                    }
                }
            }
            _ => {}
        }
    }

    if completed.is_empty() {
        return false;
    }

    let min_depth = completed.iter().map(|&(d, _, _)| d).min().unwrap();
    let items: Vec<(usize, usize)> = completed
        .into_iter()
        .filter(|&(d, _, _)| d == min_depth)
        .map(|(_, s, e)| (s, e))
        .collect();

    if items.len() < 2 {
        return false;
    }

    let last_end = items.last().unwrap().1;
    let trailing = &tail[last_end + 1..];
    if trailing.len() >= 512 {
        return false;
    }

    // Keep at most the last 16 complete item objects to bound work to O(1).
    let keep_from = items.len().saturating_sub(16);
    let norm_items: Vec<String> = items[keep_from..]
        .iter()
        .map(|&(s, e)| normalize_json_fragment(&tail[s..=e]))
        .collect();
    let m = norm_items.len();

    // 1. Reject any immediate or k-object suffix cycle (A, A or A, B, A, B or A, B, C, A, B, C)
    for k in 1..=(m / 2) {
        if norm_items[m - 2 * k..m - k] == norm_items[m - k..m] {
            return false;
        }
    }

    // 2. Reject a repeated consecutive pair (e.g. [A, B, C, D, A, B] restarting an array)
    if m >= 3 {
        let last_pair = (&norm_items[m - 2], &norm_items[m - 1]);
        for i in 0..m - 2 {
            if (&norm_items[i], &norm_items[i + 1]) == last_pair {
                return false;
            }
        }
    }

    // 3. Reject when the last closed object appeared earlier AND the in-progress trailing
    //    object is already reproducing the object that followed it (e.g. [A, B, C, A, B_prefix]).
    if let Some(open_rel) = trailing.find('{') {
        let trailing_norm = normalize_json_fragment(&trailing[open_rel..]);
        if trailing_norm.len() >= 24 {
            let last_obj = &norm_items[m - 1];
            for i in 0..m - 1 {
                if &norm_items[i] == last_obj
                    && i + 1 < m - 1
                    && norm_items[i + 1].starts_with(&trailing_norm)
                {
                    return false;
                }
            }
        }
    }

    true
}

/// Fast `< 1 µs/tok` rolling loop detector over generated token IDs.
///
/// Defaults to `DetectMode::Prose` (tightened content thresholds). Callers with `<think>`
/// state and `emitted_text` should use [`detect_loop_in_context`].
pub fn detect_loop(gen_ids: &[i32]) -> Option<LoopDetection> {
    detect_loop_with_mode(gen_ids, DetectMode::Prose)
}

/// Run the loop detector under an explicit [`DetectMode`].
pub fn detect_loop_with_mode(gen_ids: &[i32], mode: DetectMode) -> Option<LoopDetection> {
    detect_loop_inner(gen_ids, mode, false)
}

/// Context-aware loop detector used by [`LoopSteerState::observe_after_emit`]:
/// - Keeps `<think>` mode sharp (`DetectMode::Think`) for clean canary pivots.
/// - Runs tightened `DetectMode::Prose` on normal content outside `<think>`.
/// - Lazily classifies structured JSON / code / table output (`is_structured_output`) ONLY
///   when `Prose` fires (zero overhead on normal non-looping steps), re-checking under
///   strict `DetectMode::Structured` and suppressing fuzzy n-gram overlap when distinct
///   structured JSON objects are actively being emitted.
pub fn detect_loop_in_context(
    gen_ids: &[i32],
    in_think: bool,
    emitted_text: &str,
) -> Option<LoopDetection> {
    if in_think {
        return detect_loop_inner(gen_ids, DetectMode::Think, false);
    }
    let prose_det = detect_loop_inner(gen_ids, DetectMode::Prose, false)?;
    if !is_structured_output(emitted_text) {
        return Some(prose_det);
    }
    let distinct_json = has_distinct_recent_json_objects(emitted_text);
    detect_loop_inner(gen_ids, DetectMode::Structured, distinct_json)
}

fn detect_loop_inner(
    gen_ids: &[i32],
    mode: DetectMode,
    skip_fuzzy_ngram: bool,
) -> Option<LoopDetection> {
    let n = gen_ids.len();
    if n < 12 {
        return None;
    }

    let (short_max_p, short_reps, long_min_p, bigram_thresh, r3_thresh, r4_thresh) = match mode {
        DetectMode::Think => (7usize, 3usize, 8usize, 0.32f32, 0.50f32, 0.55f32),
        DetectMode::Prose => (7usize, 4usize, 8usize, 0.32f32, 0.72f32, 0.72f32),
        DetectMode::Structured => (11usize, 4usize, 12usize, 0.16f32, 0.85f32, 0.85f32),
    };

    // 1a. Short exact suffix repeats (Think: 3..=7 × 3; Prose: 3..=7 × 4; Structured: 3..=11 × 4)
    let max_short = (n / short_reps).min(short_max_p);
    if max_short >= 3 {
        for p in 3..=max_short {
            let tail = &gen_ids[n - p..n];
            let mut all_match = true;
            for r in 2..=short_reps {
                if &gen_ids[n - r * p..n - (r - 1) * p] != tail {
                    all_match = false;
                    break;
                }
            }
            if all_match {
                return Some(LoopDetection {
                    reason: LoopReason::ExactSuffixRepeat,
                    period: p,
                    novelty: 0.0,
                    span_len: short_reps * p,
                });
            }
        }
    }

    // 1b. Medium & long exact suffix repeats (Think/Prose: 8..=128 × 2; Structured: 12..=128 × 2)
    let max_long = (n / 2).min(128);
    if max_long >= long_min_p {
        for p in long_min_p..=max_long {
            let a = &gen_ids[n - 2 * p..n - p];
            let b = &gen_ids[n - p..n];
            if a == b {
                return Some(LoopDetection {
                    reason: LoopReason::ExactSuffixRepeat,
                    period: p,
                    novelty: 0.0,
                    span_len: 2 * p,
                });
            }
        }
    }

    // 2. Rolling bigram novelty over the last 96 generated tokens
    const BIGRAM_WIN: usize = 96;
    if n >= BIGRAM_WIN {
        let win = &gen_ids[n - BIGRAM_WIN..n];
        let mut seen: HashSet<(i32, i32)> = HashSet::with_capacity(BIGRAM_WIN);
        for pair in win.windows(2) {
            seen.insert((pair[0], pair[1]));
        }
        let novelty = seen.len() as f32 / (BIGRAM_WIN - 1) as f32;
        if novelty < bigram_thresh {
            return Some(LoopDetection {
                reason: LoopReason::LowBigramNovelty,
                period: seen.len(),
                novelty,
                span_len: BIGRAM_WIN,
            });
        }
    }

    if skip_fuzzy_ngram {
        return None;
    }

    // 3. Rolling 4-gram overlap across two consecutive 80-token halves (160 tokens total)
    const HALF: usize = 80;
    if n >= HALF * 2 {
        let prev = &gen_ids[n - 2 * HALF..n - HALF];
        let curr = &gen_ids[n - HALF..n];
        let mut prev_4g: HashSet<[i32; 4]> = HashSet::with_capacity(HALF);
        for g in prev.windows(4) {
            prev_4g.insert([g[0], g[1], g[2], g[3]]);
        }
        let mut hits = 0usize;
        let total = HALF - 3;
        for g in curr.windows(4) {
            if prev_4g.contains(&[g[0], g[1], g[2], g[3]]) {
                hits += 1;
            }
        }
        let overlap = hits as f32 / total as f32;
        if overlap >= r3_thresh {
            return Some(LoopDetection {
                reason: LoopReason::RollingNgramRepeat,
                period: HALF,
                novelty: 1.0 - overlap,
                span_len: HALF * 2,
            });
        }
    }

    // 4. Long-horizon 5-gram repeat check (catches multi-paragraph essay cycles 129..=900 tokens
    //    long where two adjacent 80-token halves are different paragraphs of the same repeating essay).
    const LONG_TAIL: usize = 128;
    const LONG_CTX: usize = 1024;
    if n >= 384 && (n & 7) == 0 {
        let ctx_start = n.saturating_sub(LONG_CTX + LONG_TAIL);
        let ctx_end = n - LONG_TAIL;
        let ctx = &gen_ids[ctx_start..ctx_end];
        let tail = &gen_ids[ctx_end..n];
        let mut ctx_5g: HashSet<[i32; 5]> = HashSet::with_capacity(ctx.len());
        for g in ctx.windows(5) {
            ctx_5g.insert([g[0], g[1], g[2], g[3], g[4]]);
        }
        let mut hits = 0usize;
        let total = LONG_TAIL - 4;
        for g in tail.windows(5) {
            if ctx_5g.contains(&[g[0], g[1], g[2], g[3], g[4]]) {
                hits += 1;
            }
        }
        let overlap = hits as f32 / total as f32;
        if overlap >= r4_thresh {
            return Some(LoopDetection {
                reason: LoopReason::RollingNgramRepeat,
                period: LONG_TAIL,
                novelty: 1.0 - overlap,
                span_len: LONG_TAIL,
            });
        }
    }

    None
}

/// Outcome of a loop-steer trigger (used for global stats + optional JSONL harvest log).
#[derive(Debug, Clone)]
pub struct SteerEvent {
    pub steer_num: u32,
    pub in_think: bool,
    pub injected_think_pivot: bool,
    pub forced_eos: bool,
    pub detection: LoopDetection,
    pub trigger_pos: usize,
    pub penalized_tokens: usize,
}

/// Per-request loop-steerer state owned exclusively by the GPU scheduler thread.
#[derive(Debug, Clone)]
pub struct LoopSteerState {
    pub enabled: bool,
    pub in_think: bool,
    pub steers: u32,
    pub think_pivots: u32,
    pub content_escapes: u32,
    pub forced_eos: bool,
    pending_forced: VecDeque<i32>,
    escape_steps_left: usize,
    escape_steps_total: usize,
    escape_base_biases: Vec<(i32, f32)>,
    escape_min_temp: f32,
    last_trigger_gen_len: usize,
    forced_skip_observe: usize,
}

impl LoopSteerState {
    pub fn new(enabled: bool, initial_in_think: bool) -> Self {
        Self {
            enabled,
            in_think: initial_in_think,
            steers: 0,
            think_pivots: 0,
            content_escapes: 0,
            forced_eos: false,
            pending_forced: VecDeque::new(),
            escape_steps_left: 0,
            escape_steps_total: 0,
            escape_base_biases: Vec::new(),
            escape_min_temp: 0.45,
            last_trigger_gen_len: 0,
            forced_skip_observe: 0,
        }
    }

    pub fn summary(&self) -> LoopSteerSummary {
        LoopSteerSummary {
            enabled: self.enabled,
            steers: self.steers,
            think_pivots: self.think_pivots,
            content_escapes: self.content_escapes,
            forced_eos: self.forced_eos,
        }
    }

    pub fn has_pending_forced(&self) -> bool {
        !self.pending_forced.is_empty()
    }

    pub fn has_escape_override(&self) -> bool {
        self.escape_steps_left > 0
    }

    /// True whenever DFlash2/SAM speculative multi-token drafting must pause for this slot.
    pub fn needs_non_spec_step(&self) -> bool {
        self.has_pending_forced() || self.has_escape_override()
    }

    /// Pop the next forced pivot (or clean EOS) token to emit after running `decode_batch`.
    pub fn pop_forced(&mut self) -> Option<i32> {
        let tok = self.pending_forced.pop_front()?;
        self.forced_skip_observe = self.forced_skip_observe.saturating_add(1);
        Some(tok)
    }

    /// Build effective per-step sampling parameters when an escape window is active,
    /// decaying the escape step counter by 1. Returns `None` when no override is active
    /// (allowing the normal fast GPU CUDA graph path with zero overhead).
    pub fn next_escape_sampling(&mut self, base: &SamplingParams) -> Option<SamplingParams> {
        if self.escape_steps_left == 0 || self.has_pending_forced() {
            return None;
        }
        let frac = self.escape_steps_left as f32 / self.escape_steps_total.max(1) as f32;
        self.escape_steps_left -= 1;

        let mut p = base.clone();
        // Smooth linear decay of negative biases from 100% down to 30% across the escape window;
        // positive biases (e.g. gentle EOS nudge on 2nd escape) keep full strength.
        let scale = 0.30 + 0.70 * frac;
        for &(tid, bias) in &self.escape_base_biases {
            let eff = if bias < 0.0 { bias * scale } else { bias };
            p.logit_biases.push((tid, eff));
        }
        p.presence_penalty = p.presence_penalty.max(1.35);
        p.frequency_penalty = p.frequency_penalty.max(0.35);
        p.repetition_penalty = p.repetition_penalty.max(1.18);
        p.temperature = p.temperature.max(self.escape_min_temp);
        if p.top_k == 1 {
            p.top_k = 40;
        }
        if p.top_p >= 0.999 || p.top_p <= 0.0 {
            p.top_p = 0.92;
        }
        Some(p)
    }

    /// Update `in_think` tracking from newly emitted token IDs and emitted text,
    /// then run the `< 1 µs` loop detector and trigger steering if needed.
    pub fn observe_after_emit(
        &mut self,
        gen_ids: &[i32],
        new_tok_ids: &[i32],
        emitted_text: &str,
        cfg: &LoopSteerConfig,
        toks: &LoopSteerTokens,
    ) -> Option<SteerEvent> {
        // Track <think> / </think> transitions even when disabled or during forced pivots
        for &tid in new_tok_ids {
            if toks.think_open_id == Some(tid) {
                self.in_think = true;
            } else if toks.think_close_id == Some(tid) {
                self.in_think = false;
            }
        }
        // Fallback text check (covers byte-level MockTokenizer or split tag tokens)
        if toks.think_open_id.is_none() || toks.think_close_id.is_none() {
            let last_open = emitted_text.rfind("<think>");
            let last_close = emitted_text.rfind("</think>");
            match (last_open, last_close) {
                (Some(o), Some(c)) => self.in_think = o > c,
                (None, Some(_)) => self.in_think = false,
                (Some(_), None) => self.in_think = true,
                (None, None) => {}
            }
        }

        if !self.enabled {
            return None;
        }

        // Skip loop re-detection while draining our own forced pivot tokens
        if self.forced_skip_observe > 0 {
            self.forced_skip_observe = self.forced_skip_observe.saturating_sub(new_tok_ids.len());
            if self.forced_skip_observe == 0 && !self.has_pending_forced() {
                self.last_trigger_gen_len = gen_ids.len();
            }
            return None;
        }
        if self.has_pending_forced() {
            return None;
        }

        // Enforce cooldown since last trigger
        if self.steers > 0
            && gen_ids.len().saturating_sub(self.last_trigger_gen_len) < cfg.cooldown_tokens
        {
            return None;
        }

        let det = detect_loop_in_context(gen_ids, self.in_think, emitted_text)?;

        self.steers += 1;
        self.last_trigger_gen_len = gen_ids.len();
        let was_in_think = self.in_think;

        // Collect repeated tokens in the looping tail to suppress during escape
        let span_start = gen_ids.len().saturating_sub(det.span_len.max(64).min(240));
        let span = &gen_ids[span_start..];
        let mut counts: HashMap<i32, u32> = HashMap::new();
        for &tid in span {
            if tid >= 0 && tid != toks.eos_id && !toks.protected_ids.contains(&tid) {
                *counts.entry(tid).or_insert(0) += 1;
            }
        }

        let strength = match self.steers {
            1 => cfg.base_penalty,
            2 => (cfg.base_penalty * 1.45).clamp(-20.0, -2.0),
            _ => (cfg.base_penalty * 1.75).clamp(-20.0, -3.0),
        };
        let mut biases: Vec<(i32, f32)> = counts
            .into_iter()
            .filter(|&(_, c)| c >= 2)
            .map(|(tid, c)| {
                let extra = ((c.saturating_sub(2)) as f32 * 0.5).min(3.0);
                (tid, (strength - extra).clamp(-20.0, -1.0))
            })
            .collect();
        // Sort deterministically by token id for reproducible behavior
        biases.sort_unstable_by_key(|&(tid, _)| tid);

        let mut injected_think_pivot = false;
        let mut forced_eos = false;

        if was_in_think && !toks.pivot_ids.is_empty() {
            // Controlled reflection inside <think>: inject natural pivot + </think>\n
            self.think_pivots += 1;
            injected_think_pivot = true;
            for &pid in &toks.pivot_ids {
                self.pending_forced.push_back(pid);
            }
            self.escape_base_biases = biases;
            self.escape_steps_total = cfg.escape_steps;
            self.escape_steps_left = cfg.escape_steps;
            self.escape_min_temp = cfg.escape_temp;
        } else if self.steers >= cfg.max_steers {
            // Persistent degenerate attractor outside <think> after repeated escape attempts:
            // cleanly terminate on EOS rather than burning thousands of garbage tokens.
            self.content_escapes += 1;
            self.forced_eos = true;
            forced_eos = true;
            self.pending_forced.push_back(toks.eos_id);
            self.escape_base_biases.clear();
            self.escape_steps_left = 0;
        } else {
            // Outside <think>: decaying escape sampling override (never inject fake <think> text)
            self.content_escapes += 1;
            if self.steers >= 2 && gen_ids.len() >= 120 && toks.eos_id >= 0 {
                // Gentle positive bias toward EOS on 2nd content loop so already-finished
                // responses close naturally with finish_reason="stop".
                biases.push((toks.eos_id, 4.5));
            }
            self.escape_base_biases = biases;
            self.escape_steps_total = cfg.escape_steps;
            self.escape_steps_left = cfg.escape_steps;
            self.escape_min_temp = if self.steers >= 2 {
                (cfg.escape_temp + 0.15).min(0.85)
            } else {
                cfg.escape_temp
            };
        }

        Some(SteerEvent {
            steer_num: self.steers,
            in_think: was_in_think,
            injected_think_pivot,
            forced_eos,
            detection: det,
            trigger_pos: gen_ids.len(),
            penalized_tokens: self.escape_base_biases.len(),
        })
    }
}

/// Apply `(token_id, additive_bias)` adjustments directly onto a mutable logits slice.
#[inline]
pub fn apply_logit_biases(logits: &mut [f32], biases: &[(i32, f32)]) {
    let vsz = logits.len();
    for &(tid, bias) in biases {
        if tid >= 0 && (tid as usize) < vsz && bias.is_finite() {
            logits[tid as usize] += bias;
        }
    }
}

/// Fail-soft JSONL harvest writer for collecting loop-steer events toward future GKD training.
pub fn append_harvest_record(
    path: &str,
    model_id: &str,
    req_id: &str,
    prompt_tokens: usize,
    ev: &SteerEvent,
    tail_preview: &str,
) {
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);
    let rec = json!({
        "ts_ms": ts_ms,
        "model": model_id,
        "req_id": req_id,
        "prompt_tokens": prompt_tokens,
        "steer_num": ev.steer_num,
        "in_think": ev.in_think,
        "injected_think_pivot": ev.injected_think_pivot,
        "forced_eos": ev.forced_eos,
        "reason": ev.detection.reason,
        "period": ev.detection.period,
        "novelty": (ev.detection.novelty * 10000.0).round() / 10000.0,
        "trigger_pos": ev.trigger_pos,
        "penalized_tokens": ev.penalized_tokens,
        "tail_preview": tail_preview,
    });
    if let Ok(mut fh) = OpenOptions::new().create(true).append(true).open(path) {
        let _ = writeln!(fh, "{}", rec);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_tokens() -> LoopSteerTokens {
        let mut protected = HashSet::new();
        protected.insert(10); // '\n'
        protected.insert(32); // ' '
        LoopSteerTokens {
            pivot_ids: vec![900, 901, 902, 999],
            eos_id: 256,
            protected_ids: protected,
            think_open_id: Some(998),
            think_close_id: Some(999),
        }
    }

    #[test]
    fn detects_short_and_long_exact_suffix_repeats() {
        // Short period 4 repeated 3x (like a 3-line chorus "Make a sandwich\n"):
        // Think mode stays sharp (catches 3x); Prose & Structured allow 3x and catch at 4x.
        let mut ids3 = vec![100, 101, 102];
        for _ in 0..3 {
            ids3.extend_from_slice(&[50, 51, 52, 53]);
        }
        assert!(
            detect_loop(&ids3).is_none(),
            "Prose mode must not false-trigger on 3x short chorus"
        );
        let d_think = detect_loop_with_mode(&ids3, DetectMode::Think)
            .expect("Think mode must still catch 3x period-4 loop");
        assert_eq!(d_think.reason, LoopReason::ExactSuffixRepeat);
        assert_eq!(d_think.period, 4);

        // 4x period-4 (16 tokens) triggers in Prose and Structured too
        let mut ids4 = ids3.clone();
        ids4.extend_from_slice(&[50, 51, 52, 53]);
        let d4 = detect_loop(&ids4).expect("Prose mode must catch 4x period-4 loop");
        assert_eq!(d4.reason, LoopReason::ExactSuffixRepeat);
        assert_eq!(d4.period, 4);
        let d4_struct = detect_loop_with_mode(&ids4, DetectMode::Structured)
            .expect("Structured mode must catch 4x period-4 loop");
        assert_eq!(d4_struct.reason, LoopReason::ExactSuffixRepeat);

        // Period 9 repeated 2x: caught in Prose/Think (8..=128 × 2), allowed in Structured (needs 4x for 3..=11)
        let mut p9_2x = vec![1, 2];
        let seg9: Vec<i32> = (300..309).collect();
        p9_2x.extend_from_slice(&seg9);
        p9_2x.extend_from_slice(&seg9);
        assert!(detect_loop(&p9_2x).is_some());
        assert!(detect_loop_with_mode(&p9_2x, DetectMode::Structured).is_none());
        let mut p9_4x = p9_2x.clone();
        p9_4x.extend_from_slice(&seg9);
        p9_4x.extend_from_slice(&seg9);
        let d_p9 = detect_loop_with_mode(&p9_4x, DetectMode::Structured)
            .expect("Structured mode must catch 4x period-9 loop");
        assert_eq!(d_p9.reason, LoopReason::ExactSuffixRepeat);
        assert_eq!(d_p9.period, 9);

        // Long period 40 repeated 2x triggers across all modes
        let mut long_ids = vec![1, 2, 3, 4, 5];
        let cycle: Vec<i32> = (100..140).collect();
        long_ids.extend_from_slice(&cycle);
        long_ids.extend_from_slice(&cycle);
        let d2 = detect_loop(&long_ids).expect("should detect 2x period-40 loop");
        assert_eq!(d2.reason, LoopReason::ExactSuffixRepeat);
        assert_eq!(d2.period, 40);
        assert!(detect_loop_with_mode(&long_ids, DetectMode::Structured).is_some());

        // Multi-paragraph 224-token essay cycle (exceeds 128-tok suffix & 80-tok adjacent half)
        let essay: Vec<i32> = (2000..2224).collect();
        let mut essay_loop = Vec::new();
        essay_loop.extend_from_slice(&essay);
        essay_loop.extend_from_slice(&essay);
        assert_eq!(essay_loop.len() % 8, 0);
        let d3 = detect_loop(&essay_loop).expect("should detect 224-tok essay cycle");
        assert_eq!(d3.reason, LoopReason::RollingNgramRepeat);
    }

    #[test]
    fn detects_counting_loop_via_bigram_or_4gram() {
        // Counting loop: "Verse <k>\nI'm hungry for a sandwich\n" where <k> increments every verse
        let mut ids = Vec::new();
        for k in 0..20 {
            ids.extend_from_slice(&[200, 500 + k, 10, 201, 202, 203, 204, 205, 10]);
        }
        let d = detect_loop(&ids).expect("should detect counting loop");
        assert!(matches!(
            d.reason,
            LoopReason::LowBigramNovelty | LoopReason::RollingNgramRepeat
        ));
    }

    #[test]
    fn normal_diverse_generation_does_not_trigger() {
        let diverse: Vec<i32> = (1000..1400).collect();
        assert!(detect_loop(&diverse).is_none());
    }

    #[test]
    fn think_mode_queues_reflection_pivot_and_exits_think() {
        let cfg = LoopSteerConfig {
            default_enabled: true,
            ..LoopSteerConfig::default()
        };
        let toks = test_tokens();
        let mut st = LoopSteerState::new(true, true);

        let mut gen = Vec::new();
        for _ in 0..2 {
            gen.extend_from_slice(&[11, 12, 13, 14, 15, 16, 17, 18, 19, 20]);
        }
        let ev = st
            .observe_after_emit(&gen, &[20], "reasoning...", &cfg, &toks)
            .expect("should trigger inside think");
        assert!(ev.in_think);
        assert!(ev.injected_think_pivot);
        assert!(!ev.forced_eos);
        assert!(st.has_pending_forced());
        assert_eq!(st.think_pivots, 1);

        // Drain forced tokens through simulated decode steps
        let mut drained = Vec::new();
        while let Some(pid) = st.pop_forced() {
            drained.push(pid);
            gen.push(pid);
            let re = st.observe_after_emit(&gen, &[pid], "reasoning...</think>\n", &cfg, &toks);
            assert!(re.is_none(), "forced pivot must never self-trigger");
        }
        assert_eq!(drained, vec![900, 901, 902, 999]);
        assert!(!st.in_think, "closing </think> token must exit think state");
        assert!(st.has_escape_override());
    }

    #[test]
    fn content_mode_never_injects_think_and_escalates_cleanly() {
        let cfg = LoopSteerConfig {
            default_enabled: true,
            max_steers: 3,
            cooldown_tokens: 8,
            escape_steps: 4,
            ..LoopSteerConfig::default()
        };
        let toks = test_tokens();
        let mut st = LoopSteerState::new(true, false);

        let mut gen = Vec::new();
        for _ in 0..2 {
            gen.extend_from_slice(&[60, 61, 62, 63, 64, 65, 66, 67]);
        }

        // Steer 1: escape override, NO forced pivot tokens
        let ev1 = st
            .observe_after_emit(&gen, &[67], "content", &cfg, &toks)
            .expect("steer 1");
        assert!(!ev1.injected_think_pivot);
        assert!(!ev1.forced_eos);
        assert!(!st.has_pending_forced());
        let base = SamplingParams {
            temperature: 0.0,
            top_k: 1,
            ..SamplingParams::default()
        };
        let esc = st.next_escape_sampling(&base).expect("escape sampling active");
        assert!(esc.temperature >= cfg.escape_temp);
        assert_ne!(esc.top_k, 1);
        assert!(!esc.logit_biases.is_empty());

        // Advance past cooldown and loop again -> Steer 2 (escape + EOS nudge)
        for _ in 0..2 {
            gen.extend_from_slice(&[70, 71, 72, 73, 74, 75, 76, 77]);
        }
        let ev2 = st
            .observe_after_emit(&gen, &[77], "content", &cfg, &toks)
            .expect("steer 2");
        assert!(!ev2.forced_eos);

        // Advance past cooldown and loop a 3rd time -> Steer 3 (clean forced EOS)
        for _ in 0..2 {
            gen.extend_from_slice(&[80, 81, 82, 83, 84, 85, 86, 87]);
        }
        let ev3 = st
            .observe_after_emit(&gen, &[87], "content", &cfg, &toks)
            .expect("steer 3");
        assert!(ev3.forced_eos);
        assert_eq!(st.pop_forced(), Some(toks.eos_id));
    }

    #[test]
    fn apply_logit_biases_adjusts_in_bounds_only() {
        let mut logits = vec![1.0, 2.0, 3.0, 4.0];
        apply_logit_biases(&mut logits, &[(1, -5.0), (3, 2.5), (-1, 9.0), (99, -9.0)]);
        assert!((logits[0] - 1.0).abs() < 1e-6);
        assert!((logits[1] - (-3.0)).abs() < 1e-6);
        assert!((logits[2] - 3.0).abs() < 1e-6);
        assert!((logits[3] - 6.5).abs() < 1e-6);
    }

    /// Simple deterministic word/punctuation BPE-like tokenizer for unit-testing real
    /// JSON / prose streams at realistic ~30-60 token/object granularity.
    fn approx_bpe_tokenize(text: &str) -> Vec<(i32, String)> {
        let mut vocab: HashMap<String, i32> = HashMap::new();
        let mut out = Vec::new();
        let bytes = text.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            let start = i;
            let b = bytes[i];
            if b.is_ascii_alphanumeric() || b == b'_' {
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
            } else if b.is_ascii_whitespace() {
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
            } else {
                i += 1;
            }
            let piece = text[start..i].to_string();
            let next_id = 1000 + vocab.len() as i32;
            let tid = *vocab.entry(piece.clone()).or_insert(next_id);
            out.push((tid, piece));
        }
        out
    }

    #[test]
    fn structured_output_classifier_handles_json_code_tables_and_prose() {
        let kimodo = r#"[
  {
    "clip": "kimodo_point_crowd",
    "dur_s": 1.8,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 2.0,
    "walk_dz": 0.0
  },
  {
    "clip": "kimodo_walk_wave",
    "dur_s": 2.0,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.0,
    "walk_dz": 0.3
  }
]"#;
        assert!(is_structured_output(kimodo));
        assert!(is_structured_output(&format!(
            "<think>Planning clips carefully.</think>\n{kimodo}"
        )));

        let plutus = r#"{"votes":[{"agent":"greed","stance":"BEARISH","confidence":0.65,"thesis":"Drawdown."},{"agent":"umbra","stance":"BEARISH","confidence":0.65,"thesis":"Volatility."}]}"#;
        assert!(is_structured_output(plutus));

        let table = "| Name | Score | Latency |\n|---|---|---|\n| fast | 0.83 | 138 |\n| eq4 | 0.87 | 125 |\n";
        assert!(is_structured_output(table));

        let fenced = "Here is the script:\n```python\ndef run(x):\n    return x + 1\n";
        assert!(is_structured_output(fenced));

        let prose = "Verse 1\nGrab a slice of bread\nSpread the peanut butter\nSpread the jelly\nPut it together\n\nChorus\nMake a sandwich\nMake a sandwich\nMake a sandwich\n";
        assert!(!is_structured_output(prose));
    }

    #[test]
    fn kimodo_plutus_and_review_json_arrays_trigger_zero_steers() {
        let cfg = LoopSteerConfig {
            default_enabled: true,
            ..LoopSteerConfig::default()
        };
        let toks = test_tokens();

        // 1. Exact Kimodo multi-object JSON array shape from loop_steer_harvest.jsonl
        //    including tight-default clips differing primarily in clip name & a single float.
        let kimodo_json = r#"[
  {
    "clip": "kimodo_point_crowd",
    "dur_s": 1.8,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 2.0,
    "walk_dz": 0.0
  },
  {
    "clip": "kimodo_walk_wave",
    "dur_s": 2.0,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.0,
    "walk_dz": 0.3
  },
  {
    "clip": "kimodo_pose_flow",
    "dur_s": 1.5,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.0,
    "walk_dz": 0.0
  },
  {
    "clip": "kimodo_stretch",
    "dur_s": 2.0,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.0,
    "walk_dz": 0.0
  },
  {
    "clip": "kimodo_step_back",
    "dur_s": 2.0,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.6,
    "walk_dz": -0.35
  },
  {
    "clip": "kimodo_bow_crowd",
    "dur_s": 2.0,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.0,
    "walk_dz": 0.0
  },
  {
    "clip": "kimodo_side_step",
    "dur_s": 1.8,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.0,
    "walk_dz": 0.0
  }
]"#;

        // 2. Exact Plutus multi-agent JSON array shape from loop_steer_harvest.jsonl
        let plutus_json = r#"{"expected_return_pct":-12.0,"votes":[{"agent":"plutus","stance":"BEARISH","confidence":0.75,"thesis":"Quant model predicts -2.844% and the 5-day return is -8.126%, confirming a sustained downtrend."},{"agent":"greed","stance":"BEARISH","confidence":0.65,"thesis":"The 5-day return of -8.126% and the 1.561% daily move indicate a shock-driven drawdown rather than a stable trend."},{"agent":"umbra","stance":"BEARISH","confidence":0.65,"thesis":"The live snapshot shows a 5-day return of -8.126% and a 5-day ATR of 2.0%, indicating elevated volatility."},{"agent":"athena","stance":"NEUTRAL","confidence":0.55,"thesis":"The 500B backlog target and towed-array win are positive catalysts, but the 2.0% ATR means risk is not yet clear enough to buy."},{"agent":"analyst","stance":"BEARISH","confidence":0.75,"thesis":"Kalshi shows no contract and the world model has no prediction, so the market is not confirming a bullish catalyst."}]}"#;

        // 3. Exact Code-review JSONL findings shape from loop_steer_harvest.jsonl
        let review_jsonl = concat!(
            "{\"severity\": \"minor\", \"file\": \"AitherOS/Library/packs/aitherium_collective_core/collective_areas.py\", \"line\": 10, \"quote\": \"def _csv(value: Any) -> List[str]:\", \"problem\": \"Rename function to match intended name.\"}\n",
            "{\"severity\": \"minor\", \"file\": \"AitherOS/Library/packs/aitherium_collective_profile/jobcmds.py\", \"line\": 21, \"quote\": \"if not isinstance(item, dict) or \\\"pull_request\\\" in item:\", \"problem\": \"Guard silently drops non-dict items.\"}\n",
            "{\"severity\": \"minor\", \"file\": \"AitherOS/Library/packs/aitherium_collective_profile/jobcmds.py\", \"line\": 112, \"quote\": \"def jobs_list(ctx, deps):\", \"problem\": \"Unused ctx parameter inside handler.\"}\n",
            "{\"severity\": \"minor\", \"file\": \"AitherOS/Library/packs/aitherium_collective_work/collective_ops.py\", \"line\": 10, \"quote\": \"def _remind(host, guild: str):\", \"problem\": \"Wire reminder helper into event path.\"}\n",
            "{\"severity\": \"major\", \"file\": \"AitherOS/Library/packs/aitherium_collective_work/collective_ops.py\", \"line\": 100, \"quote\": \"if not question or len(choices) < 2:\", \"problem\": \"Off-by-one choice validation threshold.\"}\n"
        );

        for (label, sample) in [
            ("kimodo_bpe", kimodo_json),
            ("plutus_bpe", plutus_json),
            ("review_jsonl_bpe", review_jsonl),
        ] {
            let mut st = LoopSteerState::new(true, false);
            let mut gen = Vec::new();
            let mut emitted = String::new();
            for (tid, piece) in approx_bpe_tokenize(sample) {
                gen.push(tid);
                emitted.push_str(&piece);
                let ev = st.observe_after_emit(&gen, &[tid], &emitted, &cfg, &toks);
                assert!(
                    ev.is_none(),
                    "{label} false-triggered at pos={} with {ev:?}",
                    gen.len()
                );
            }
            assert_eq!(st.steers, 0, "{label} must produce 0 steers");

            // Also verify byte-level tokenization (MockTokenizer granularity)
            let mut st_b = LoopSteerState::new(true, false);
            let mut gen_b = Vec::new();
            let mut emitted_b = String::new();
            for ch in sample.chars() {
                let mut buf = [0u8; 4];
                let s = ch.encode_utf8(&mut buf);
                emitted_b.push_str(s);
                let mut new_ids = Vec::new();
                for &b in s.as_bytes() {
                    gen_b.push(b as i32);
                    new_ids.push(b as i32);
                }
                let ev = st_b.observe_after_emit(&gen_b, &new_ids, &emitted_b, &cfg, &toks);
                assert!(
                    ev.is_none(),
                    "{label} (bytes) false-triggered at pos={} with {ev:?}",
                    gen_b.len()
                );
            }
            assert_eq!(st_b.steers, 0, "{label} (bytes) must produce 0 steers");
        }
    }

    #[test]
    fn catches_verbatim_json_object_loop_and_multi_object_cycle_and_all_four_families() {
        let cfg = LoopSteerConfig {
            default_enabled: true,
            ..LoopSteerConfig::default()
        };
        let toks = test_tokens();

        // 1. Verbatim identical Kimodo JSON object repeated 2x (exact harvest Line 10 case)
        let dup_kimodo = r#"[
  {
    "clip": "kimodo_point_crowd",
    "dur_s": 1.8,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.0,
    "walk_dz": 0.0
  },
  {
    "clip": "kimodo_point_crowd",
    "dur_s": 1.8,
    "jump_vy": 0.0,
    "slam": false,
    "spin": 0.0,
    "walk_dz": 0.0
  },"#;
        let mut st = LoopSteerState::new(true, false);
        let mut gen = Vec::new();
        let mut emitted = String::new();
        let mut triggered = None;
        for (tid, piece) in approx_bpe_tokenize(dup_kimodo) {
            gen.push(tid);
            emitted.push_str(&piece);
            if let Some(ev) = st.observe_after_emit(&gen, &[tid], &emitted, &cfg, &toks) {
                triggered = Some(ev);
                break;
            }
        }
        let ev = triggered.expect("verbatim duplicate Kimodo JSON object must still trigger");
        assert_eq!(ev.detection.reason, LoopReason::ExactSuffixRepeat);

        // 2. Multi-object Plutus JSON array restart cycle (A, B, C, A, B, C)
        let obj_a = r#"{"agent":"plutus","stance":"BEARISH","confidence":0.75,"thesis":"Quant predicts -2.844% and 5-day return is -8.126% confirming downtrend."}"#;
        let obj_b = r#"{"agent":"greed","stance":"BEARISH","confidence":0.65,"thesis":"Shock of -0.343 and 5-day return of -8.126% indicate a shock-driven drawdown."}"#;
        let obj_c = r#"{"agent":"analyst","stance":"BEARISH","confidence":0.75,"thesis":"Kalshi shows no contract and world model has no prediction so no bullish catalyst."}"#;
        let cycle_plutus = format!("[{obj_a},{obj_b},{obj_c},{obj_a},{obj_b},{obj_c}]");
        assert!(
            !has_distinct_recent_json_objects(&cycle_plutus),
            "cycling Plutus JSON array must not be classified as distinct"
        );
        let mut st_cyc = LoopSteerState::new(true, false);
        let mut gen_c = Vec::new();
        let mut emitted_c = String::new();
        let mut cyc_ev = None;
        for (tid, piece) in approx_bpe_tokenize(&cycle_plutus) {
            gen_c.push(tid);
            emitted_c.push_str(&piece);
            if let Some(ev) = st_cyc.observe_after_emit(&gen_c, &[tid], &emitted_c, &cfg, &toks) {
                cyc_ev = Some(ev);
                break;
            }
        }
        assert!(
            cyc_ev.is_some(),
            "restarting multi-object Plutus JSON cycle must be caught"
        );

        // 3. Extreme verbatim collapse in Structured mode (bigram novelty < 0.16)
        //    Build an aperiodic 96-token sequence with only 9 unique bigrams (9/95 = 0.095 < 0.16)
        //    and no exact suffix repeat of period <= 128.
        let bits: [i32; 16] = [505, 506, 505, 505, 506, 505, 506, 506, 505, 505, 505, 506, 505, 506, 505, 505];
        let mut collapse_ids = Vec::new();
        for &sep in &bits {
            collapse_ids.extend_from_slice(&[500, 501, 502, 503, 504, sep]);
        }
        let d_col = detect_loop_with_mode(&collapse_ids, DetectMode::Structured)
            .expect("extreme bigram novelty < 0.16 must trigger in Structured mode");
        assert_eq!(d_col.reason, LoopReason::LowBigramNovelty);

        // 4. Tightened Rule 3 threshold check: 60% adjacent 4-gram overlap triggers Think
        //    (>= 0.50) but NOT Prose (< 0.72), while 80% overlap triggers Prose (>= 0.72)
        //    but NOT Structured (< 0.85), and 90% triggers all three!
        let make_overlap_160 = |shared_prefix: usize| -> Vec<i32> {
            let mut v: Vec<i32> = (1000..1080).collect();
            v.extend_from_slice(&(1000..1000 + shared_prefix as i32).collect::<Vec<_>>());
            v.extend_from_slice(&(2000..2000 + (80 - shared_prefix) as i32).collect::<Vec<_>>());
            v
        };
        let ov_60 = make_overlap_160(50); // ~47/77 = 0.610
        assert!(detect_loop_with_mode(&ov_60, DetectMode::Think).is_some());
        assert!(detect_loop_with_mode(&ov_60, DetectMode::Prose).is_none());
        assert!(detect_loop_with_mode(&ov_60, DetectMode::Structured).is_none());

        let ov_80 = make_overlap_160(64); // 61/77 = 0.792
        assert!(detect_loop_with_mode(&ov_80, DetectMode::Think).is_some());
        assert!(detect_loop_with_mode(&ov_80, DetectMode::Prose).is_some());
        assert!(detect_loop_with_mode(&ov_80, DetectMode::Structured).is_none());

        let ov_90 = make_overlap_160(73); // 70/77 = 0.909
        assert!(detect_loop_with_mode(&ov_90, DetectMode::Think).is_some());
        assert!(detect_loop_with_mode(&ov_90, DetectMode::Prose).is_some());
        assert!(detect_loop_with_mode(&ov_90, DetectMode::Structured).is_some());
    }
}
