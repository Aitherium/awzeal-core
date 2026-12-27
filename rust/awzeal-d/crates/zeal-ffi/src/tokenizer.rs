//! Fast Rust Qwen4 GPT-2 byte-level BPE tokenizer, incremental UTF-8 stream decoder,
//! ChatML / tool / multimodal prompt formatter, and `<think>` + `<tool_call>` parsers.
//!
//! Engineered for 100% token-for-token parity with `/opt/awzeal/awzeal_qwen4_engine.py`
//! and `/opt/awzeal/awzeal_qwen4_v2_serve.py`.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::RwLock;

use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use rustc_hash::FxHashMap;
use serde::{Deserialize, Serialize};

use crate::error::{Result, ZealError};
use crate::gguf::GgufFile;

/// Generic language/JSON syntactic idioms aligned to BPE token boundaries
/// (mirrors `awzeal_spec_verify.py::DEFAULT_SYNTAX_IDIOMS`).
pub const DEFAULT_SYNTAX_IDIOMS: &[&str] = &[
    "```python\nfrom __future__ import annotations\n\n",
    "\nfrom typing import Any, Callable, Dict, Generic, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, TypeVar\n",
    "\nfrom collections import Counter, defaultdict, deque\n",
    "\nfrom dataclasses import dataclass, field\n",
    "\n    def __init__(self, ",
    ") -> None:\n        self.",
    "\n    def __repr__(self) -> str:\n        return f\"",
    "\nif __name__ == \"__main__\":\n    ",
    "raise ValueError(\"",
    "raise IndexError(\"",
    "raise RuntimeError(\"",
    "raise KeyError(\"",
    "raise TypeError(\"",
    "isinstance(",
    "\n    for i, v in enumerate(",
    "\n        for ",
    "```json\n{\n  \"",
    "```typescript\nexport interface ",
    "```rust\npub fn ",
    "```cpp\n#include <",
    "{\"name\": \"",
    "\", \"arguments\": {\"",
    "{\"type\": \"object\", \"properties\": {\"",
    "\"type\": \"string\", \"description\": \"",
    "\"required\": [\"",
    "cudaError_t err = cuda",
    "cudaStreamSynchronize(",
    "cudaMemcpyAsync(",
];

const ALWAYS_SPECIAL_TOKENS: &[&str] = &[
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<think>",
    "</think>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|audio_start|>",
    "<|audio_pad|>",
    "<|audio_end|>",
    "<｜begin▁of▁sentence｜>",
    "<｜end▁of▁sentence｜>",
    "<｜User｜>",
    "<｜Assistant｜>",
    "<s>",
    "</s>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
    "[INST]",
    "[/INST]",
    "[SYSTEM_PROMPT]",
    "[/SYSTEM_PROMPT]",
    "[IMG]",
    "[IMG_BREAK]",
    "[IMG_END]",
    "[BEGIN_AUDIO]",
    "[AUDIO]",
    "[TOOL_CALLS]",
    "[AVAILABLE_TOOLS]",
    "[/AVAILABLE_TOOLS]",
    "[TOOL_RESULTS]",
    "[/TOOL_RESULTS]",
];

// ---------------------------------------------------------------------------
// GPT-2 bytes <-> unicode table
// ---------------------------------------------------------------------------

fn build_bytes_to_unicode() -> ([char; 256], FxHashMap<char, u8>) {
    let mut bs: Vec<u32> = Vec::with_capacity(256);
    for b in (b'!' as u32)..=(b'~' as u32) {
        bs.push(b);
    }
    for b in 0xA1u32..=0xACu32 {
        bs.push(b);
    }
    for b in 0xAEu32..=0xFFu32 {
        bs.push(b);
    }
    let mut in_bs = [false; 256];
    for &b in &bs {
        in_bs[b as usize] = true;
    }
    let mut cs = bs.clone();
    let mut n = 0u32;
    for b in 0u32..256u32 {
        if !in_bs[b as usize] {
            bs.push(b);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2u = ['\0'; 256];
    let mut u2b = FxHashMap::default();
    u2b.reserve(256);
    for (&b, &c) in bs.iter().zip(cs.iter()) {
        let ch = char::from_u32(c).expect("valid GPT-2 byte-unicode char");
        b2u[b as usize] = ch;
        u2b.insert(ch, b as u8);
    }
    (b2u, u2b)
}

// ---------------------------------------------------------------------------
// Exact pre-tokenizer scanner matching Python `Qwen4Tokenizer._PAT`
//
// _PAT = re.compile(
//     r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?\w+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
// )
// ---------------------------------------------------------------------------

#[inline]
fn is_py_word(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

#[inline]
fn is_py_space(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\x1c'..='\x1f')
}

#[inline]
fn match_contraction(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.len() < 2 || bytes[0] != b'\'' {
        return None;
    }
    match bytes[1] {
        b's' | b'S' | b't' | b'T' | b'm' | b'M' | b'd' | b'D' => Some(2),
        b'r' | b'R' if bytes.len() >= 3 && matches!(bytes[2], b'e' | b'E') => Some(3),
        b'v' | b'V' if bytes.len() >= 3 && matches!(bytes[2], b'e' | b'E') => Some(3),
        b'l' | b'L' if bytes.len() >= 3 && matches!(bytes[2], b'l' | b'L') => Some(3),
        _ => None,
    }
}

/// Iterate pre-tokenized pieces of `text` with exact parity to `Qwen4Tokenizer._PAT.findall(text)`.
pub struct PreTokenIter<'a> {
    s: &'a str,
    pos: usize,
}

impl<'a> PreTokenIter<'a> {
    pub fn new(s: &'a str) -> Self {
        Self { s, pos: 0 }
    }
}

impl<'a> Iterator for PreTokenIter<'a> {
    type Item = &'a str;

    fn next(&mut self) -> Option<&'a str> {
        let rem = &self.s[self.pos..];
        if rem.is_empty() {
            return None;
        }
        let start = self.pos;

        // Branch 1: (?i:'s|'t|'re|'ve|'m|'ll|'d)
        if let Some(len) = match_contraction(rem) {
            self.pos = start + len;
            return Some(&self.s[start..self.pos]);
        }

        let mut chars = rem.char_indices();
        let (_, c0) = chars.next()?;
        let c0_len = c0.len_utf8();

        // Branch 2: [^\r\n\w]?\w+
        if is_py_word(c0) {
            let mut end = c0_len;
            for (idx, c) in chars {
                if is_py_word(c) {
                    end = idx + c.len_utf8();
                } else {
                    break;
                }
            }
            self.pos = start + end;
            return Some(&self.s[start..self.pos]);
        } else if c0 != '\r' && c0 != '\n' {
            if let Some((i1, c1)) = chars.clone().next() {
                if is_py_word(c1) {
                    let mut end = i1 + c1.len_utf8();
                    let mut after = chars;
                    after.next(); // consume c1
                    for (idx, c) in after {
                        if is_py_word(c) {
                            end = idx + c.len_utf8();
                        } else {
                            break;
                        }
                    }
                    self.pos = start + end;
                    return Some(&self.s[start..self.pos]);
                }
            }
        }

        // Branch 3: \d{1,3} (only reachable for non-alphanumeric numeric codepoints, if any)
        if c0.is_numeric() {
            let mut end = c0_len;
            let mut count = 1usize;
            for (idx, c) in chars {
                if count < 3 && c.is_numeric() {
                    end = idx + c.len_utf8();
                    count += 1;
                } else {
                    break;
                }
            }
            self.pos = start + end;
            return Some(&self.s[start..self.pos]);
        }

        // Branch 4:  ?[^\s\w]+[\r\n]*
        let b4_start = if c0 == ' ' {
            if let Some((i1, c1)) = chars.clone().next() {
                if !is_py_space(c1) && !is_py_word(c1) {
                    Some(i1)
                } else {
                    None
                }
            } else {
                None
            }
        } else if !is_py_space(c0) && !is_py_word(c0) {
            Some(0)
        } else {
            None
        };

        if let Some(off) = b4_start {
            let mut end = off;
            let mut it = rem[off..].char_indices();
            while let Some((idx, c)) = it.next() {
                if !is_py_space(c) && !is_py_word(c) {
                    end = off + idx + c.len_utf8();
                } else {
                    // Consume trailing [\r\n]*
                    if c == '\r' || c == '\n' {
                        end = off + idx + c.len_utf8();
                        for (idx2, c2) in it {
                            if c2 == '\r' || c2 == '\n' {
                                end = off + idx2 + c2.len_utf8();
                            } else {
                                break;
                            }
                        }
                    }
                    break;
                }
            }
            self.pos = start + end;
            return Some(&self.s[start..self.pos]);
        }

        // Branches 5, 6, 7 all start with \s
        if is_py_space(c0) {
            let mut ws_end = c0_len;
            let mut last_rn_end: Option<usize> = if c0 == '\r' || c0 == '\n' {
                Some(c0_len)
            } else {
                None
            };
            let mut prev_ws_end = 0usize;
            for (idx, c) in chars {
                if is_py_space(c) {
                    prev_ws_end = ws_end;
                    ws_end = idx + c.len_utf8();
                    if c == '\r' || c == '\n' {
                        last_rn_end = Some(ws_end);
                    }
                } else {
                    break;
                }
            }

            // Branch 5: \s*[\r\n]+
            if let Some(rn_end) = last_rn_end {
                self.pos = start + rn_end;
                return Some(&self.s[start..self.pos]);
            }

            // Branch 6: \s+(?!\S)
            if ws_end == rem.len() {
                self.pos = start + ws_end;
                return Some(&self.s[start..self.pos]);
            }
            if prev_ws_end > 0 {
                self.pos = start + prev_ws_end;
                return Some(&self.s[start..self.pos]);
            }

            // Branch 7: \s+
            self.pos = start + ws_end;
            return Some(&self.s[start..self.pos]);
        }

        // Fallback (should be unreachable since every char is \w, \s, or [^\s\w])
        self.pos = start + c0_len;
        Some(&self.s[start..self.pos])
    }
}

// ---------------------------------------------------------------------------
// Qwen4Tokenizer
// ---------------------------------------------------------------------------

#[derive(Debug, Clone)]
enum DecodedPiece {
    Special(String),
    Bytes(Vec<u8>),
}

const PIECE_CACHE_MAX_ENTRIES: usize = 65_536;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenizerModel {
    Gpt2Bpe,
    SentencePieceLlama,
}

#[derive(Debug, Clone, Copy)]
struct SpmSymbol {
    tok_id: i32,
    prev: isize,
    next: isize,
    gen: u32,
}

#[derive(Debug, Clone, Copy)]
struct SpmBigram {
    score: f32,
    left: usize,
    right: usize,
    merged_id: i32,
    gen_left: u32,
    gen_right: u32,
}

impl PartialEq for SpmBigram {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.left == other.left
    }
}
impl Eq for SpmBigram {}
impl PartialOrd for SpmBigram {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for SpmBigram {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.score
            .total_cmp(&other.score)
            .then_with(|| other.left.cmp(&self.left))
    }
}

/// Fast, thread-safe (`Send + Sync`) Qwen4 / Mistral-3 / SentencePiece tokenizer.
pub struct Qwen4Tokenizer {
    id_to_tok: Vec<String>,
    tok_to_id: FxHashMap<String, i32>,
    tokenizer_model: TokenizerModel,
    scores: Vec<f32>,
    token_types: Vec<i32>,
    byte_fallback_ids: [i32; 256],
    b2u: [char; 256],
    /// Direct byte -> single-byte token ID table for zero-allocation integer-ID BPE.
    byte_to_id: [i32; 256],
    all_bytes_mapped: bool,
    /// Packed `((id_a as u64) << 32) | (id_b as u64)` -> `(rank, merged_id)`.
    pair_merges: FxHashMap<u64, (u32, i32)>,
    /// String-keyed fallback merge table (used only if a custom/synthetic vocab lacks byte/merged IDs).
    str_merges: FxHashMap<(String, String), u32>,
    use_fast_id_bpe: bool,
    specials: HashMap<String, i32>,
    special_ac: Option<AhoCorasick>,
    special_ids: Vec<i32>,
    decoded_table: Vec<DecodedPiece>,
    piece_cache: RwLock<FxHashMap<String, Vec<i32>>>,
    eos_id: i32,
    eot_id: Option<i32>,
    bos_id: Option<i32>,
    add_bos_token: bool,
    is_mistral3: bool,
    is_superintelligence: bool,
    stop_ids: Vec<i32>,
}

impl std::fmt::Debug for Qwen4Tokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Qwen4Tokenizer")
            .field("vocab_size", &self.id_to_tok.len())
            .field("tokenizer_model", &self.tokenizer_model)
            .field("specials", &self.specials.len())
            .field("fast_id_bpe", &self.use_fast_id_bpe)
            .field("eos_id", &self.eos_id)
            .field("is_superintelligence", &self.is_superintelligence)
            .finish()
    }
}

impl Qwen4Tokenizer {
    /// Load tokenizer directly from GGUF metadata (`tokenizer.ggml.tokens`, `merges`/`scores`, `token_type`).
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self> {
        let tokens = gguf
            .get_string_slice("tokenizer.ggml.tokens")
            .ok_or_else(|| ZealError::MissingMetadata("tokenizer.ggml.tokens".into()))?;
        let tok_model = gguf.get_str("tokenizer.ggml.model").unwrap_or("");
        let arch = gguf.get_str("general.architecture").unwrap_or("");
        let merges_opt = gguf.get_string_slice("tokenizer.ggml.merges");
        let scores_opt = gguf.get_f32_vec("tokenizer.ggml.scores");
        let token_types = gguf.get_i32_vec("tokenizer.ggml.token_type");
        let eos_id = gguf
            .get_i64("tokenizer.ggml.eos_token_id")
            .unwrap_or(248_046) as i32;
        let eot_id = gguf.get_i64("tokenizer.ggml.eot_token_id").map(|v| v as i32);
        let bos_id_override = gguf.get_i64("tokenizer.ggml.bos_token_id").map(|v| v as i32);
        let add_bos_token = gguf
            .get_u64("tokenizer.ggml.add_bos_token")
            .map(|v| v != 0)
            .unwrap_or(false);

        let use_spm = tok_model == "llama" && merges_opt.is_none();
        if !use_spm && merges_opt.is_none() {
            return Err(ZealError::MissingMetadata("tokenizer.ggml.merges".into()));
        }
        let merges = merges_opt.unwrap_or(&[]);

        Self::new_with_options(
            tokens,
            merges,
            token_types.as_deref(),
            scores_opt.as_deref(),
            use_spm,
            eos_id,
            eot_id,
            bos_id_override,
            add_bos_token,
            arch == "superintelligence",
        )
    }

    /// Construct from explicit token list, BPE merge rules, optional GGUF `token_type` array, and `eos_id`.
    pub fn new(
        tokens: &[String],
        merges: &[String],
        token_types: Option<&[i32]>,
        eos_id: i32,
    ) -> Result<Self> {
        Self::new_with_options(
            tokens,
            merges,
            token_types,
            None,
            false,
            eos_id,
            None,
            None,
            false,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn new_with_options(
        tokens: &[String],
        merges: &[String],
        token_types: Option<&[i32]>,
        scores_opt: Option<&[f32]>,
        use_spm: bool,
        eos_id: i32,
        eot_id: Option<i32>,
        bos_id_override: Option<i32>,
        add_bos_token: bool,
        force_superintelligence: bool,
    ) -> Result<Self> {
        let tokenizer_model = if use_spm {
            TokenizerModel::SentencePieceLlama
        } else {
            TokenizerModel::Gpt2Bpe
        };
        let (b2u, u2b) = build_bytes_to_unicode();

        let mut tok_to_id = FxHashMap::default();
        tok_to_id.reserve(tokens.len());
        for (i, t) in tokens.iter().enumerate() {
            tok_to_id.insert(t.clone(), i as i32);
        }

        let mut byte_fallback_ids = [-1i32; 256];
        if tokenizer_model == TokenizerModel::SentencePieceLlama {
            for b in 0..256u32 {
                let name = format!("<0x{b:02X}>");
                if let Some(&id) = tok_to_id.get(&name) {
                    byte_fallback_ids[b as usize] = id;
                }
            }
        }

        let mut byte_to_id = [-1i32; 256];
        let mut all_bytes_mapped = true;
        let mut tmp_utf8 = [0u8; 4];
        for b in 0..256 {
            let s = b2u[b].encode_utf8(&mut tmp_utf8);
            if let Some(&id) = tok_to_id.get(s) {
                byte_to_id[b] = id;
            } else {
                all_bytes_mapped = false;
            }
        }

        let mut pair_merges = FxHashMap::default();
        pair_merges.reserve(merges.len());
        let mut all_merges_mapped = true;
        let mut concat_buf = String::with_capacity(64);
        for (rank, m) in merges.iter().enumerate() {
            if let Some((a, b)) = m.split_once(' ') {
                if !b.contains(' ') {
                    if let (Some(&ia), Some(&ib)) = (tok_to_id.get(a), tok_to_id.get(b)) {
                        concat_buf.clear();
                        concat_buf.push_str(a);
                        concat_buf.push_str(b);
                        if let Some(&iab) = tok_to_id.get(concat_buf.as_str()) {
                            let key = ((ia as u32 as u64) << 32) | (ib as u32 as u64);
                            pair_merges.insert(key, (rank as u32, iab));
                            continue;
                        }
                    }
                    all_merges_mapped = false;
                }
            }
        }

        let use_fast_id_bpe = all_bytes_mapped && all_merges_mapped;
        let mut str_merges = FxHashMap::default();
        if !use_fast_id_bpe {
            str_merges.reserve(merges.len());
            for (rank, m) in merges.iter().enumerate() {
                if let Some((a, b)) = m.split_once(' ') {
                    if !b.contains(' ') {
                        str_merges.insert((a.to_string(), b.to_string()), rank as u32);
                    }
                }
            }
        }

        let mut specials: HashMap<String, i32> = HashMap::new();
        if let Some(tts) = token_types {
            for (i, &tt) in tts.iter().enumerate() {
                if (tt == 3 || tt == 4) && i < tokens.len() && !tokens[i].is_empty() {
                    specials.insert(tokens[i].clone(), i as i32);
                }
            }
        } else {
            for &s in &["<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"] {
                if let Some(&id) = tok_to_id.get(s) {
                    specials.insert(s.to_string(), id);
                }
            }
        }
        for &s in ALWAYS_SPECIAL_TOKENS {
            if let Some(&id) = tok_to_id.get(s) {
                specials.insert(s.to_string(), id);
            }
        }

        let is_mistral3 =
            tok_to_id.contains_key("[INST]") && tok_to_id.contains_key("[/INST]");
        let is_superintelligence = force_superintelligence
            || (tokenizer_model == TokenizerModel::SentencePieceLlama
                && tok_to_id.contains_key("<|system|>")
                && tok_to_id.contains_key("<|user|>")
                && tok_to_id.contains_key("<|assistant|>")
                && tok_to_id.contains_key("<|end|>"));
        let bos_id = if let Some(b) = bos_id_override {
            Some(b)
        } else if is_mistral3 {
            tok_to_id.get("<s>").copied()
        } else {
            tok_to_id
                .get("<｜begin▁of▁sentence｜>")
                .or_else(|| tok_to_id.get("<s>"))
                .copied()
        };

        // Allocate distinct reserved/padding slots for Qwen4/DeepSeek4 multimodal special tokens
        // when missing from the GGUF vocabulary (never needed for Mistral-3 Tekken or Superintelligence).
        let mut allocated_specials: HashMap<usize, String> = HashMap::new();
        if !is_mistral3 && !is_superintelligence {
            let mut used_ids: std::collections::HashSet<i32> = std::collections::HashSet::new();
            used_ids.insert(eos_id);
            if let Some(b) = bos_id {
                used_ids.insert(b);
            }
            for &id in specials.values() {
                used_ids.insert(id);
            }
            for &st in &["<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>"] {
                if let Some(&id) = tok_to_id.get(st) {
                    used_ids.insert(id);
                }
            }
            for &mm_tok in &[
                "<|audio_start|>",
                "<|audio_pad|>",
                "<|audio_end|>",
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
            ] {
                if specials.contains_key(mm_tok) || tok_to_id.contains_key(mm_tok) {
                    continue;
                }
                let mut picked: Option<usize> = None;
                for i in (0..tokens.len()).rev() {
                    let id = i as i32;
                    if used_ids.contains(&id) {
                        continue;
                    }
                    let t = tokens[i].as_str();
                    if t.is_empty()
                        || t.starts_with("[PAD")
                        || t.starts_with("<|reserved")
                        || t.starts_with("<|extra")
                        || t.starts_with("<｜unused")
                    {
                        picked = Some(i);
                        break;
                    }
                }
                if picked.is_none() && tokens.len() >= 1024 {
                    let floor = tokens.len().saturating_sub(256);
                    for i in (floor..tokens.len()).rev() {
                        let id = i as i32;
                        if !used_ids.contains(&id) {
                            picked = Some(i);
                            break;
                        }
                    }
                }
                if let Some(slot_idx) = picked {
                    let id = slot_idx as i32;
                    used_ids.insert(id);
                    specials.insert(mm_tok.to_string(), id);
                    tok_to_id.insert(mm_tok.to_string(), id);
                    allocated_specials.insert(slot_idx, mm_tok.to_string());
                }
            }
        }

        let mut sorted_specials: Vec<(&String, &i32)> = specials.iter().collect();
        sorted_specials.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(b.0)));

        let (special_ac, special_ids) = if !sorted_specials.is_empty() {
            let patterns: Vec<&str> = sorted_specials.iter().map(|(k, _)| k.as_str()).collect();
            let ids: Vec<i32> = sorted_specials.iter().map(|(_, &v)| v).collect();
            let ac = AhoCorasickBuilder::new()
                .match_kind(MatchKind::LeftmostLongest)
                .build(&patterns)
                .map_err(|e| ZealError::Tokenizer(format!("special token matcher failed: {e}")))?;
            (Some(ac), ids)
        } else {
            (None, Vec::new())
        };

        // Precompute per-token byte/special table for O(1) decoding & streaming detokenization.
        let mut decoded_table = Vec::with_capacity(tokens.len());
        let resolved_types: Vec<i32> = match token_types {
            Some(tts) if tts.len() == tokens.len() => tts.to_vec(),
            _ => vec![1i32; tokens.len()],
        };
        let resolved_scores: Vec<f32> = match scores_opt {
            Some(sc) if sc.len() == tokens.len() => sc.to_vec(),
            _ => vec![0.0f32; tokens.len()],
        };
        for (idx, tok) in tokens.iter().enumerate() {
            if let Some(alloc_sp) = allocated_specials.get(&idx) {
                decoded_table.push(DecodedPiece::Special(alloc_sp.clone()));
            } else if specials.contains_key(tok) {
                decoded_table.push(DecodedPiece::Special(tok.clone()));
            } else if tokenizer_model == TokenizerModel::SentencePieceLlama {
                let tt = resolved_types[idx];
                if tt == 6 && tok.len() == 6 && tok.starts_with("<0x") && tok.ends_with('>') {
                    if let Ok(b) = u8::from_str_radix(&tok[3..5], 16) {
                        decoded_table.push(DecodedPiece::Bytes(vec![b]));
                        continue;
                    }
                }
                if tt == 5 || tt == 2 {
                    decoded_table.push(DecodedPiece::Bytes(Vec::new()));
                } else {
                    let replaced = tok.replace('▁', " ");
                    decoded_table.push(DecodedPiece::Bytes(replaced.into_bytes()));
                }
            } else {
                let mut buf = Vec::with_capacity(tok.len());
                let mut utf8_tmp = [0u8; 4];
                for ch in tok.chars() {
                    if let Some(&b) = u2b.get(&ch) {
                        buf.push(b);
                    } else {
                        let enc = ch.encode_utf8(&mut utf8_tmp);
                        buf.extend_from_slice(enc.as_bytes());
                    }
                }
                decoded_table.push(DecodedPiece::Bytes(buf));
            }
        }

        let mut stop_ids = vec![eos_id];
        if let Some(eid) = eot_id {
            if !stop_ids.contains(&eid) {
                stop_ids.push(eid);
            }
        }
        for &st in &["<|im_end|>", "<|endoftext|>", "<｜end▁of▁sentence｜>", "<|end|>"] {
            if let Some(&id) = tok_to_id.get(st) {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }
        if is_mistral3 {
            if let Some(&id) = tok_to_id.get("</s>") {
                if !stop_ids.contains(&id) {
                    stop_ids.push(id);
                }
            }
        }

        Ok(Self {
            id_to_tok: tokens.to_vec(),
            tok_to_id,
            tokenizer_model,
            scores: resolved_scores,
            token_types: resolved_types,
            byte_fallback_ids,
            b2u,
            byte_to_id,
            all_bytes_mapped,
            pair_merges,
            str_merges,
            use_fast_id_bpe,
            specials,
            special_ac,
            special_ids,
            decoded_table,
            piece_cache: RwLock::new(FxHashMap::default()),
            eos_id,
            eot_id,
            bos_id,
            add_bos_token,
            is_mistral3,
            is_superintelligence,
            stop_ids,
        })
    }

    #[inline]
    pub fn vocab_size(&self) -> usize {
        self.id_to_tok.len()
    }

    #[inline]
    pub fn eos_id(&self) -> i32 {
        self.eos_id
    }

    #[inline]
    pub fn eot_id(&self) -> Option<i32> {
        self.eot_id
    }

    #[inline]
    pub fn bos_id(&self) -> Option<i32> {
        self.bos_id
    }

    #[inline]
    pub fn add_bos_token(&self) -> bool {
        self.add_bos_token
    }

    #[inline]
    pub fn is_mistral3(&self) -> bool {
        self.is_mistral3
    }

    #[inline]
    pub fn is_superintelligence(&self) -> bool {
        self.is_superintelligence
    }

    #[inline]
    pub fn stop_ids(&self) -> &[i32] {
        &self.stop_ids
    }

    /// Format chat messages using the active model's chat template (Superintelligence Phi-3,
    /// Mistral-3 Tekken, or Qwen4 ChatML).
    pub fn format_chat_messages(
        &self,
        messages: &[ChatMessage],
        enable_thinking: bool,
        tools: Option<&[serde_json::Value]>,
        allow_vision: bool,
    ) -> Result<String> {
        if self.is_superintelligence {
            format_superintelligence_messages(messages, enable_thinking, tools, allow_vision)
        } else if self.is_mistral3 {
            format_mistral3_messages(messages, tools, allow_vision)
        } else {
            format_qwen4_messages(messages, enable_thinking, tools, allow_vision)
        }
    }

    #[inline]
    pub fn token_to_id(&self, token: &str) -> Option<i32> {
        self.tok_to_id.get(token).copied()
    }

    #[inline]
    pub fn id_to_token(&self, id: i32) -> Option<&str> {
        if id < 0 {
            return None;
        }
        self.id_to_tok.get(id as usize).map(String::as_str)
    }

    #[inline]
    pub fn is_special_id(&self, id: i32) -> bool {
        if id < 0 {
            return false;
        }
        matches!(
            self.decoded_table.get(id as usize),
            Some(DecodedPiece::Special(_))
        )
    }

    /// Encode a single pre-tokenized piece via zero-allocation integer-ID BPE.
    fn bpe_piece_fast(&self, piece: &str) -> Vec<i32> {
        let bytes = piece.as_bytes();
        if bytes.is_empty() {
            return Vec::new();
        }
        let mut word: Vec<i32> = bytes.iter().map(|&b| self.byte_to_id[b as usize]).collect();
        if word.len() <= 1 {
            return word;
        }

        let mut next = Vec::with_capacity(word.len());
        while word.len() > 1 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0i32, 0i32);
            let mut best_merged = 0i32;

            for w in word.windows(2) {
                let key = ((w[0] as u32 as u64) << 32) | (w[1] as u32 as u64);
                if let Some(&(rank, merged)) = self.pair_merges.get(&key) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = (w[0], w[1]);
                        best_merged = merged;
                    }
                }
            }
            if best_rank == u32::MAX {
                break;
            }

            next.clear();
            let mut i = 0;
            let n = word.len();
            while i < n {
                if i + 1 < n && word[i] == best_pair.0 && word[i + 1] == best_pair.1 {
                    next.push(best_merged);
                    i += 2;
                } else {
                    next.push(word[i]);
                    i += 1;
                }
            }
            std::mem::swap(&mut word, &mut next);
        }
        word
    }

    /// Fallback string-based BPE when a synthetic test vocab does not map all 256 byte tokens.
    fn bpe_piece_str(&self, piece: &str) -> Result<Vec<i32>> {
        let mut word: Vec<String> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.b2u[b as usize].to_string())
            .collect();
        if word.len() > 1 {
            while word.len() > 1 {
                let mut best_rank = u32::MAX;
                let mut best_pair: Option<(String, String)> = None;
                for i in 0..word.len() - 1 {
                    let pair = (word[i].clone(), word[i + 1].clone());
                    if let Some(&r) = self.str_merges.get(&pair) {
                        if r < best_rank {
                            best_rank = r;
                            best_pair = Some(pair);
                        }
                    }
                }
                let Some((a, b)) = best_pair else {
                    break;
                };
                let mut next = Vec::with_capacity(word.len());
                let mut i = 0;
                while i < word.len() {
                    if i + 1 < word.len() && word[i] == a && word[i + 1] == b {
                        let mut ab = String::with_capacity(a.len() + b.len());
                        ab.push_str(&a);
                        ab.push_str(&b);
                        next.push(ab);
                        i += 2;
                    } else {
                        next.push(word[i].clone());
                        i += 1;
                    }
                }
                word = next;
            }
        }
        let mut out = Vec::with_capacity(word.len());
        for t in word {
            let id = self
                .tok_to_id
                .get(&t)
                .copied()
                .ok_or_else(|| ZealError::Tokenizer(format!("unknown BPE token {t:?}")))?;
            out.push(id);
        }
        Ok(out)
    }

    fn bpe_spm_segment(&self, segment: &str, out: &mut Vec<i32>) {
        if segment.is_empty() {
            return;
        }
        if segment.len() <= 128 {
            if let Ok(guard) = self.piece_cache.read() {
                if let Some(cached) = guard.get(segment) {
                    out.extend_from_slice(cached);
                    return;
                }
            }
        }

        let mut norm = String::with_capacity(segment.len() + 4);
        norm.push('▁');
        for ch in segment.chars() {
            if ch == ' ' {
                norm.push('▁');
            } else {
                norm.push(ch);
            }
        }

        let mut syms: Vec<SpmSymbol> = Vec::with_capacity(norm.len());
        let mut utf8_tmp = [0u8; 4];
        for ch in norm.chars() {
            let s = ch.encode_utf8(&mut utf8_tmp);
            let mut pushed = false;
            if let Some(&id) = self.tok_to_id.get(s) {
                let tt = self.token_types.get(id as usize).copied().unwrap_or(1);
                if tt == 1 || tt == 4 {
                    let idx = syms.len();
                    syms.push(SpmSymbol {
                        tok_id: id,
                        prev: if idx == 0 { -1 } else { idx as isize - 1 },
                        next: -1,
                        gen: 0,
                    });
                    if idx > 0 {
                        syms[idx - 1].next = idx as isize;
                    }
                    pushed = true;
                }
            }
            if !pushed {
                for &b in s.as_bytes() {
                    let bid = self.byte_fallback_ids[b as usize];
                    let id = if bid >= 0 { bid } else { 0 };
                    let idx = syms.len();
                    syms.push(SpmSymbol {
                        tok_id: id,
                        prev: if idx == 0 { -1 } else { idx as isize - 1 },
                        next: -1,
                        gen: 0,
                    });
                    if idx > 0 {
                        syms[idx - 1].next = idx as isize;
                    }
                }
            }
        }

        if syms.is_empty() {
            return;
        }

        let mut heap: std::collections::BinaryHeap<SpmBigram> =
            std::collections::BinaryHeap::with_capacity(syms.len());
        let mut concat_buf = String::with_capacity(64);

        let try_push = |left: usize,
                        right: usize,
                        syms: &[SpmSymbol],
                        heap: &mut std::collections::BinaryHeap<SpmBigram>,
                        buf: &mut String| {
            let ta = &self.id_to_tok[syms[left].tok_id as usize];
            let tb = &self.id_to_tok[syms[right].tok_id as usize];
            buf.clear();
            buf.push_str(ta);
            buf.push_str(tb);
            if let Some(&mid) = self.tok_to_id.get(buf.as_str()) {
                let tt = self.token_types.get(mid as usize).copied().unwrap_or(1);
                if tt == 1 || tt == 4 {
                    let score = self.scores.get(mid as usize).copied().unwrap_or(0.0);
                    heap.push(SpmBigram {
                        score,
                        left,
                        right,
                        merged_id: mid,
                        gen_left: syms[left].gen,
                        gen_right: syms[right].gen,
                    });
                }
            }
        };

        for i in 0..syms.len().saturating_sub(1) {
            try_push(i, i + 1, &syms, &mut heap, &mut concat_buf);
        }

        while let Some(bg) = heap.pop() {
            let l = bg.left;
            let r = bg.right;
            if syms[l].tok_id < 0
                || syms[r].tok_id < 0
                || syms[l].gen != bg.gen_left
                || syms[r].gen != bg.gen_right
                || syms[l].next != r as isize
            {
                continue;
            }
            syms[l].tok_id = bg.merged_id;
            syms[l].gen = syms[l].gen.wrapping_add(1);
            syms[r].tok_id = -1;
            let r_next = syms[r].next;
            syms[l].next = r_next;
            if r_next >= 0 {
                syms[r_next as usize].prev = l as isize;
            }
            if syms[l].prev >= 0 {
                try_push(syms[l].prev as usize, l, &syms, &mut heap, &mut concat_buf);
            }
            if syms[l].next >= 0 {
                try_push(l, syms[l].next as usize, &syms, &mut heap, &mut concat_buf);
            }
        }

        let mut seg_ids = Vec::with_capacity(syms.len());
        let mut cur: isize = 0;
        while cur >= 0 {
            let s = &syms[cur as usize];
            if s.tok_id >= 0 {
                seg_ids.push(s.tok_id);
            }
            cur = s.next;
        }

        if segment.len() <= 128 {
            if let Ok(mut guard) = self.piece_cache.write() {
                if guard.len() < PIECE_CACHE_MAX_ENTRIES {
                    guard.insert(segment.to_string(), seg_ids.clone());
                }
            }
        }
        out.extend_from_slice(&seg_ids);
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<i32>) {
        if self.tokenizer_model == TokenizerModel::SentencePieceLlama {
            self.bpe_spm_segment(segment, out);
            return;
        }
        for piece in PreTokenIter::new(segment) {
            if let Ok(guard) = self.piece_cache.read() {
                if let Some(cached) = guard.get(piece) {
                    out.extend_from_slice(cached);
                    continue;
                }
            }
            let ids = if self.use_fast_id_bpe && self.all_bytes_mapped {
                self.bpe_piece_fast(piece)
            } else {
                self.bpe_piece_str(piece).unwrap_or_default()
            };
            if piece.len() <= 128 {
                if let Ok(mut guard) = self.piece_cache.write() {
                    if guard.len() < PIECE_CACHE_MAX_ENTRIES {
                        guard.insert(piece.to_string(), ids.clone());
                    }
                }
            }
            out.extend_from_slice(&ids);
        }
    }

    /// Encode UTF-8 text into Qwen4 token IDs (splitting special tokens first, then GPT-2 byte-BPE).
    ///
    /// Token-for-token identical to `awzeal_qwen4_engine.py::Qwen4Tokenizer.encode`.
    pub fn encode(&self, text: &str) -> Vec<i32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut ids = Vec::with_capacity(text.len() / 3 + 8);
        if let Some(ac) = &self.special_ac {
            let mut cursor = 0usize;
            for mat in ac.find_iter(text) {
                if mat.start() > cursor {
                    self.encode_plain_segment(&text[cursor..mat.start()], &mut ids);
                }
                ids.push(self.special_ids[mat.pattern().as_usize()]);
                cursor = mat.end();
            }
            if cursor < text.len() {
                self.encode_plain_segment(&text[cursor..], &mut ids);
            }
        } else {
            self.encode_plain_segment(text, &mut ids);
        }
        ids
    }

    /// Decode a slice of token IDs into a UTF-8 string (matching `Qwen4Tokenizer.decode` bit-for-bit).
    pub fn decode(&self, ids: &[i32]) -> String {
        let mut buf: Vec<u8> = Vec::with_capacity(ids.len() * 4);
        let mut out = String::with_capacity(ids.len() * 4);
        for &id in ids {
            if id < 0 {
                continue;
            }
            match self.decoded_table.get(id as usize) {
                Some(DecodedPiece::Special(s)) => {
                    if !buf.is_empty() {
                        out.push_str(&String::from_utf8_lossy(&buf));
                        buf.clear();
                    }
                    out.push_str(s);
                }
                Some(DecodedPiece::Bytes(b)) => {
                    buf.extend_from_slice(b);
                }
                None => {}
            }
        }
        if !buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&buf));
        }
        out
    }

    /// Create an incremental UTF-8 streaming detokenizer matching Python's
    /// `codecs.getincrementaldecoder("utf-8")("replace")`.
    pub fn stream_decoder(&self) -> StreamDecoder<'_> {
        StreamDecoder::new(self)
    }

    /// Decode a single generated token ID incrementally using a caller-owned `IncrementalUtf8Decoder`
    /// (zero lifetime parameters — ideal for per-request state structs in `zeal-server`).
    pub fn decode_token_inc(&self, tok_id: i32, dec: &mut IncrementalUtf8Decoder) -> String {
        if tok_id < 0 {
            return String::new();
        }
        match self.decoded_table.get(tok_id as usize) {
            Some(DecodedPiece::Special(s)) => dec.push_special(s),
            Some(DecodedPiece::Bytes(b)) => dec.push_bytes(b),
            None => String::new(),
        }
    }

    /// Decode a batch of generated token IDs incrementally using a caller-owned `IncrementalUtf8Decoder`.
    pub fn decode_tokens_inc(&self, tok_ids: &[i32], dec: &mut IncrementalUtf8Decoder) -> String {
        let mut out = String::new();
        for &tid in tok_ids {
            let piece = self.decode_token_inc(tid, dec);
            if !piece.is_empty() {
                out.push_str(&piece);
            }
        }
        out
    }

    /// Encode `DEFAULT_SYNTAX_IDIOMS` (filtering sequences `< 4` tokens) for `SamDrafter::load_idioms`.
    pub fn encode_default_idioms(&self) -> Vec<Vec<i32>> {
        DEFAULT_SYNTAX_IDIOMS
            .iter()
            .map(|s| self.encode(s))
            .filter(|ids| ids.len() >= 4)
            .collect()
    }
}

// ---------------------------------------------------------------------------
// Incremental UTF-8 streaming detokenizer
// ---------------------------------------------------------------------------

/// Stateful UTF-8 byte decoder that buffers incomplete multi-byte sequences across token boundaries.
///
/// Matches Python's `codecs.getincrementaldecoder("utf-8")("replace")` bit-for-bit.
#[derive(Debug, Default, Clone)]
pub struct IncrementalUtf8Decoder {
    pending: Vec<u8>,
}

impl IncrementalUtf8Decoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(16),
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        self.pending.extend_from_slice(bytes);
        self.drain(false)
    }

    pub fn push_special(&mut self, special: &str) -> String {
        let mut out = self.finish();
        out.push_str(special);
        out
    }

    pub fn finish(&mut self) -> String {
        self.drain(true)
    }

    pub fn reset(&mut self) {
        self.pending.clear();
    }

    fn drain(&mut self, final_flush: bool) -> String {
        let mut out = String::new();
        while !self.pending.is_empty() {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        // SAFETY: `valid_up_to` is guaranteed valid UTF-8 by `Utf8Error`.
                        let valid = unsafe {
                            std::str::from_utf8_unchecked(&self.pending[..valid_up_to])
                        };
                        out.push_str(valid);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            self.pending.drain(..valid_up_to + bad_len);
                        }
                        None => {
                            if final_flush {
                                out.push('\u{FFFD}');
                                self.pending.clear();
                            } else if valid_up_to > 0 {
                                self.pending.drain(..valid_up_to);
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}

/// Token-ID streaming detokenizer borrowing a `Qwen4Tokenizer`.
pub struct StreamDecoder<'a> {
    tok: &'a Qwen4Tokenizer,
    utf8: IncrementalUtf8Decoder,
}

impl<'a> StreamDecoder<'a> {
    pub fn new(tok: &'a Qwen4Tokenizer) -> Self {
        Self {
            tok,
            utf8: IncrementalUtf8Decoder::new(),
        }
    }

    /// Decode a single generated token ID incrementally (O(1)).
    pub fn push_token(&mut self, tok_id: i32) -> String {
        if tok_id < 0 {
            return String::new();
        }
        match self.tok.decoded_table.get(tok_id as usize) {
            Some(DecodedPiece::Special(s)) => self.utf8.push_special(s),
            Some(DecodedPiece::Bytes(b)) => self.utf8.push_bytes(b),
            None => String::new(),
        }
    }

    /// Decode a batch of generated token IDs into one coalesced string delta.
    pub fn push_tokens(&mut self, tok_ids: &[i32]) -> String {
        let mut out = String::new();
        for &tid in tok_ids {
            let piece = self.push_token(tid);
            if !piece.is_empty() {
                out.push_str(&piece);
            }
        }
        out
    }

    /// Flush any trailing incomplete UTF-8 bytes at end-of-stream.
    pub fn finish(&mut self) -> String {
        self.utf8.finish()
    }
}

// ---------------------------------------------------------------------------
// ChatML / Tool / Multimodal prompt formatting
// ---------------------------------------------------------------------------

/// OpenAI-compatible chat message accepted by `format_qwen4_messages`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    #[serde(default)]
    pub content: Option<serde_json::Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default)]
    pub tool_calls: Option<Vec<serde_json::Value>>,
    #[serde(default)]
    pub images: Option<Vec<serde_json::Value>>,
}

impl ChatMessage {
    pub fn text(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: Some(serde_json::Value::String(content.into())),
            reasoning_content: None,
            tool_calls: None,
            images: None,
        }
    }
}

fn is_vision_part_type(pt: &str) -> bool {
    matches!(
        pt,
        "image_url" | "image" | "input_image" | "video_url" | "video" | "input_video"
    )
}

/// Return true if an OpenAI/multimodal chat message carries any image or video block.
pub fn message_contains_vision_input(msg: &ChatMessage) -> bool {
    if let Some(imgs) = &msg.images {
        if !imgs.is_empty() {
            return true;
        }
    }
    if let Some(serde_json::Value::Array(parts)) = &msg.content {
        for part in parts {
            if let Some(obj) = part.as_object() {
                let ptype = obj
                    .get("type")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .trim()
                    .to_ascii_lowercase();
                if is_vision_part_type(&ptype)
                    || obj.contains_key("image_url")
                    || obj.contains_key("image")
                    || obj.contains_key("video_url")
                {
                    return true;
                }
            }
        }
    }
    false
}

/// Serialize a `serde_json::Value` with Python `json.dumps(..., ensure_ascii=False)` spacing (`", "` / `": "`).
fn to_python_json(val: &serde_json::Value, out: &mut String) {
    match val {
        serde_json::Value::Null => out.push_str("null"),
        serde_json::Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        serde_json::Value::Number(n) => out.push_str(&n.to_string()),
        serde_json::Value::String(s) => {
            if let Ok(escaped) = serde_json::to_string(s) {
                out.push_str(&escaped);
            }
        }
        serde_json::Value::Array(arr) => {
            out.push('[');
            for (i, item) in arr.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                to_python_json(item, out);
            }
            out.push(']');
        }
        serde_json::Value::Object(map) => {
            out.push('{');
            for (i, (k, v)) in map.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                if let Ok(ek) = serde_json::to_string(k) {
                    out.push_str(&ek);
                }
                out.push_str(": ");
                to_python_json(v, out);
            }
            out.push('}');
        }
    }
}

fn json_to_python_string(val: &serde_json::Value) -> String {
    let mut out = String::new();
    to_python_json(val, &mut out);
    out
}

/// Format a single user turn in Qwen4 ChatML format (`format_qwen4_chat`).
pub fn format_qwen4_chat(user_prompt: &str, enable_thinking: bool) -> String {
    if enable_thinking {
        format!("<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n")
    } else {
        format!(
            "<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
    }
}

fn extract_content_text(content: Option<&serde_json::Value>, allow_vision_placeholders: bool) -> String {
    match content {
        None | Some(serde_json::Value::Null) => String::new(),
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(serde_json::Value::Array(parts)) => {
            let mut acc = String::new();
            for p in parts {
                match p {
                    serde_json::Value::String(s) => acc.push_str(s),
                    serde_json::Value::Object(obj) => {
                        let ptype = obj
                            .get("type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_ascii_lowercase();
                        if allow_vision_placeholders
                            && (is_vision_part_type(&ptype)
                                || obj.contains_key("image_url")
                                || obj.contains_key("image"))
                        {
                            acc.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                        } else if let Some(t) = obj.get("text").and_then(|v| v.as_str()) {
                            acc.push_str(t);
                        }
                    }
                    other => acc.push_str(&other.to_string()),
                }
            }
            acc
        }
        Some(other) => other.to_string(),
    }
}

/// Format an OpenAI messages list into a Qwen4 ChatML prompt string.
///
/// Mirrors `awzeal_qwen4_engine.py::format_qwen4_messages`, supporting:
/// - `enable_thinking` (`<think>\n` vs `<think>\n\n</think>\n\n`)
/// - `tools` XML `<tools>...</tools>` system prompt injection
/// - `role == "tool"` `<tool_response>` wrapping & assistant `tool_calls` `<tool_call>` wrapping
/// - `allow_vision == false` fails closed with `ZealError::VisionUnavailable` if any message has vision input;
///   `allow_vision == true` emits `<|vision_start|><|image_pad|><|vision_end|>` placeholders.
pub fn format_qwen4_messages(
    messages: &[ChatMessage],
    enable_thinking: bool,
    tools: Option<&[serde_json::Value]>,
    allow_vision: bool,
) -> Result<String> {
    let sys_tool_block = if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        let tool_lines = tool_list
            .iter()
            .map(json_to_python_string)
            .collect::<Vec<_>>()
            .join("\n");
        format!(
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n\
             <tools>\n{tool_lines}\n</tools>\n\n\
             For each function call, return a json object with function name and arguments within \
             <tool_call></tool_call> XML tags:\n\
             <tool_call>\n{{\"name\": <function-name>, \"arguments\": <args-json-object>}}\n</tool_call>"
        )
    } else {
        String::new()
    };

    let mut parts: Vec<String> = Vec::with_capacity(messages.len() + 2);
    let mut injected_tools = false;

    for msg in messages {
        if !allow_vision && message_contains_vision_input(msg) {
            return Err(ZealError::VisionUnavailable(
                "Vision input (`image_url`) is not supported because this text-only engine has no `mmproj` loaded."
                    .into(),
            ));
        }

        let role = {
            let r = msg.role.trim();
            if r.is_empty() {
                "user"
            } else {
                r
            }
        };

        let mut content = extract_content_text(msg.content.as_ref(), allow_vision);
        if allow_vision {
            if let Some(imgs) = &msg.images {
                if !imgs.is_empty() {
                    let mut prefix = String::new();
                    for _ in imgs {
                        prefix.push_str("<|vision_start|><|image_pad|><|vision_end|>");
                    }
                    content.insert_str(0, &prefix);
                }
            }
        }

        if role == "tool" {
            parts.push(format!(
                "<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n"
            ));
            continue;
        }

        if role == "assistant" {
            if let Some(tc_list) = msg.tool_calls.as_ref().filter(|v| !v.is_empty()) {
                let mut tc_blocks = Vec::with_capacity(tc_list.len());
                for tc in tc_list {
                    if let Some(fn_obj) = tc.get("function").and_then(|v| v.as_object()) {
                        let fn_name = fn_obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let fn_args_val = match fn_obj.get("arguments") {
                            Some(serde_json::Value::String(s)) => {
                                serde_json::from_str::<serde_json::Value>(s)
                                    .unwrap_or_else(|_| serde_json::Value::String(s.clone()))
                            }
                            Some(v) => v.clone(),
                            None => serde_json::Value::Object(serde_json::Map::new()),
                        };
                        let name_json =
                            serde_json::to_string(fn_name).unwrap_or_else(|_| "\"\"".into());
                        let args_json = json_to_python_string(&fn_args_val);
                        tc_blocks.push(format!(
                            "<tool_call>\n{{\"name\": {name_json}, \"arguments\": {args_json}}}\n</tool_call>"
                        ));
                    }
                }
                if !tc_blocks.is_empty() {
                    let joined = tc_blocks.join("\n");
                    if content.trim().is_empty() {
                        content = joined;
                    } else {
                        content = format!("{content}\n{joined}").trim().to_string();
                    }
                }
            }

            if let Some(rc) = msg
                .reasoning_content
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let trimmed = content.trim_start();
                let already_has_think = trimmed.len() >= 7
                    && trimmed.as_bytes()[..7].eq_ignore_ascii_case(b"<think>");
                if !already_has_think {
                    if content.trim().is_empty() {
                        content = format!("<think>\n{rc}\n</think>");
                    } else {
                        let body = content.trim_start_matches(['\r', '\n']);
                        content = format!("<think>\n{rc}\n</think>\n{body}");
                    }
                }
            }
        }

        if role == "system" && !sys_tool_block.is_empty() && !injected_tools {
            content.push_str(&sys_tool_block);
            injected_tools = true;
        }

        parts.push(format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
    }

    if !sys_tool_block.is_empty() && !injected_tools {
        parts.insert(
            0,
            format!("<|im_start|>system\nYou are a helpful assistant.{sys_tool_block}<|im_end|>\n"),
        );
    }

    if enable_thinking {
        parts.push("<|im_start|>assistant\n<think>\n".to_string());
    } else {
        parts.push("<|im_start|>assistant\n<think>\n\n</think>\n\n".to_string());
    }

    Ok(parts.concat())
}

/// Format an OpenAI messages list into the exact Mistral-3 Tekken template:
/// `<s>` (`bos_id`, 1), optional `[SYSTEM_PROMPT]` (17) + text + `[/SYSTEM_PROMPT]` (18),
/// `[INST]` (3) + user + `[/INST]` (4), assistant + `</s>` (2).
pub fn format_mistral3_messages(
    messages: &[ChatMessage],
    tools: Option<&[serde_json::Value]>,
    allow_vision: bool,
) -> Result<String> {
    let mut sys_chunks: Vec<String> = Vec::new();
    for msg in messages {
        if !allow_vision && message_contains_vision_input(msg) {
            return Err(ZealError::VisionUnavailable(
                "Vision input (`image_url`) is not supported because this text-only engine has no `mmproj` loaded."
                    .into(),
            ));
        }
        if msg.role.trim().eq_ignore_ascii_case("system") {
            let txt = extract_content_text(msg.content.as_ref(), false);
            if !txt.is_empty() {
                sys_chunks.push(txt);
            }
        }
    }
    if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        let tool_lines = tool_list
            .iter()
            .map(json_to_python_string)
            .collect::<Vec<_>>()
            .join("\n");
        sys_chunks.push(format!("Available tools (JSON schema):\n{tool_lines}"));
    }

    let mut out = String::from("<s>");
    if !sys_chunks.is_empty() {
        out.push_str("[SYSTEM_PROMPT]");
        out.push_str(&sys_chunks.join("\n\n"));
        out.push_str("[/SYSTEM_PROMPT]");
    }

    for msg in messages {
        let role = {
            let r = msg.role.trim();
            if r.is_empty() { "user" } else { r }
        };
        if role.eq_ignore_ascii_case("system") {
            continue;
        }
        let mut content = extract_content_text(msg.content.as_ref(), false);
        if allow_vision {
            let mut n_imgs = msg.images.as_ref().map(|v| v.len()).unwrap_or(0);
            if let Some(serde_json::Value::Array(parts)) = &msg.content {
                for p in parts {
                    if let Some(obj) = p.as_object() {
                        let ptype = obj
                            .get("type")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_ascii_lowercase();
                        if is_vision_part_type(&ptype)
                            || obj.contains_key("image_url")
                            || obj.contains_key("image")
                        {
                            n_imgs += 1;
                        }
                    }
                }
            }
            if n_imgs > 0 {
                let prefix = "[IMG][IMG_END]".repeat(n_imgs);
                content.insert_str(0, &prefix);
            }
        }

        if role.eq_ignore_ascii_case("assistant") {
            if let Some(tc_list) = msg.tool_calls.as_ref().filter(|v| !v.is_empty()) {
                let mut tc_blocks = Vec::with_capacity(tc_list.len());
                for tc in tc_list {
                    if let Some(fn_obj) = tc.get("function").and_then(|v| v.as_object()) {
                        let fn_name = fn_obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let fn_args_val = match fn_obj.get("arguments") {
                            Some(serde_json::Value::String(s)) => {
                                serde_json::from_str::<serde_json::Value>(s)
                                    .unwrap_or_else(|_| serde_json::Value::String(s.clone()))
                            }
                            Some(v) => v.clone(),
                            None => serde_json::Value::Object(serde_json::Map::new()),
                        };
                        let name_json =
                            serde_json::to_string(fn_name).unwrap_or_else(|_| "\"\"".into());
                        let args_json = json_to_python_string(&fn_args_val);
                        tc_blocks.push(format!(
                            "<tool_call>\n{{\"name\": {name_json}, \"arguments\": {args_json}}}\n</tool_call>"
                        ));
                    }
                }
                if !tc_blocks.is_empty() {
                    let joined = tc_blocks.join("\n");
                    if content.trim().is_empty() {
                        content = joined;
                    } else {
                        content = format!("{content}\n{joined}").trim().to_string();
                    }
                }
            }
            out.push_str(&content);
            out.push_str("</s>");
        } else if role.eq_ignore_ascii_case("tool") {
            out.push_str("[INST]<tool_response>\n");
            out.push_str(&content);
            out.push_str("\n</tool_response>[/INST]");
        } else {
            out.push_str("[INST]");
            out.push_str(&content);
            out.push_str("[/INST]");
        }
    }

    Ok(out)
}

/// Format an OpenAI messages list into the exact Superintelligence-1 Phi-3 template:
/// `<|system|>{content}<|end|><|user|>{content}<|end|><|assistant|>{content_after_</think>}<|end|>`
/// followed by `<|assistant|>`.
///
/// Preserves explicit `"Reasoning effort: ..."` system prompts verbatim. When
/// `enable_thinking == false` and no explicit `"Reasoning effort:"` system message is provided,
/// prepends `<|system|>Reasoning effort: none<|end|>` (never injects Qwen `<think>\n` prefixes).
pub fn format_superintelligence_messages(
    messages: &[ChatMessage],
    enable_thinking: bool,
    tools: Option<&[serde_json::Value]>,
    allow_vision: bool,
) -> Result<String> {
    let sys_tool_block = if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        let tool_lines = tool_list
            .iter()
            .map(json_to_python_string)
            .collect::<Vec<_>>()
            .join("\n");
        format!("Available tools (JSON schema):\n{tool_lines}")
    } else {
        String::new()
    };

    let has_reasoning_effort = messages.iter().any(|m| {
        m.role.trim().eq_ignore_ascii_case("system")
            && extract_content_text(m.content.as_ref(), false)
                .to_ascii_lowercase()
                .contains("reasoning effort:")
    });

    let mut out = String::with_capacity(256);
    if !enable_thinking && !has_reasoning_effort {
        out.push_str("<|system|>Reasoning effort: none<|end|>");
    }

    let mut injected_tools = false;
    for msg in messages {
        if !allow_vision && message_contains_vision_input(msg) {
            return Err(ZealError::VisionUnavailable(
                "Vision input (`image_url`) is not supported because this text-only engine has no `mmproj` loaded."
                    .into(),
            ));
        }
        let role = {
            let r = msg.role.trim();
            if r.is_empty() { "user" } else { r }
        };
        let mut content = extract_content_text(msg.content.as_ref(), false);

        if role.eq_ignore_ascii_case("system") {
            if !sys_tool_block.is_empty() && !injected_tools {
                if !content.is_empty() {
                    content.push_str("\n\n");
                }
                content.push_str(&sys_tool_block);
                injected_tools = true;
            }
            out.push_str("<|system|>");
            out.push_str(&content);
            out.push_str("<|end|>");
        } else if role.eq_ignore_ascii_case("assistant") {
            if let Some(tc_list) = msg.tool_calls.as_ref().filter(|v| !v.is_empty()) {
                let mut tc_blocks = Vec::with_capacity(tc_list.len());
                for tc in tc_list {
                    if let Some(fn_obj) = tc.get("function").and_then(|v| v.as_object()) {
                        let fn_name = fn_obj
                            .get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let fn_args_val = match fn_obj.get("arguments") {
                            Some(serde_json::Value::String(s)) => {
                                serde_json::from_str::<serde_json::Value>(s)
                                    .unwrap_or_else(|_| serde_json::Value::String(s.clone()))
                            }
                            Some(v) => v.clone(),
                            None => serde_json::Value::Object(serde_json::Map::new()),
                        };
                        let name_json =
                            serde_json::to_string(fn_name).unwrap_or_else(|_| "\"\"".into());
                        let args_json = json_to_python_string(&fn_args_val);
                        tc_blocks.push(format!(
                            "<tool_call>\n{{\"name\": {name_json}, \"arguments\": {args_json}}}\n</tool_call>"
                        ));
                    }
                }
                if !tc_blocks.is_empty() {
                    let joined = tc_blocks.join("\n");
                    if content.trim().is_empty() {
                        content = joined;
                    } else {
                        content = format!("{content}\n{joined}").trim().to_string();
                    }
                }
            }
            // Strip prior </think> reasoning prefix matching tokenizer.chat_template.
            if let Some(pos) = content.rfind("</think>") {
                content = content[pos + "</think>".len()..].trim_start().to_string();
            }
            out.push_str("<|assistant|>");
            out.push_str(&content);
            out.push_str("<|end|>");
        } else if role.eq_ignore_ascii_case("tool") {
            out.push_str("<|user|><tool_response>\n");
            out.push_str(&content);
            out.push_str("\n</tool_response><|end|>");
        } else {
            out.push_str("<|user|>");
            out.push_str(&content);
            out.push_str("<|end|>");
        }
    }

    if !sys_tool_block.is_empty() && !injected_tools {
        out = format!("<|system|>{sys_tool_block}<|end|>{out}");
    }

    out.push_str("<|assistant|>");
    Ok(out)
}

// ---------------------------------------------------------------------------
// `<think>` and `<tool_call>` extraction (batch & streaming)
// ---------------------------------------------------------------------------

static CALL_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_call_id() -> String {
    let seq = CALL_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    let ts = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let mut z = (ts ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15)).wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    format!("call_{:012x}", z & 0xFFFF_FFFF_FFFF)
}

/// OpenAI function payload inside a parsed `<tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolFunction {
    pub name: String,
    pub arguments: String,
}

/// OpenAI tool call object extracted from `<tool_call>...</tool_call>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub call_type: String,
    pub function: ParsedToolFunction,
}

/// Non-streaming extraction result matching `awzeal_qwen4_v2_serve.py::_extract_reasoning_and_tool_calls`.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ExtractedOutput {
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

/// Case-insensitive ASCII substring search returning byte index in `haystack`.
/// Works safely on UTF-8 because ASCII tags (`<think>`, `</think>`, `<tool_call>`, `</tool_call>`)
/// only contain bytes `< 0x80`, which can never occur inside a multi-byte UTF-8 sequence.
fn find_ascii_ci(haystack: &str, needle_lower: &[u8]) -> Option<usize> {
    let hb = haystack.as_bytes();
    let n = needle_lower.len();
    if n == 0 || hb.len() < n {
        return None;
    }
    'outer: for i in 0..=hb.len() - n {
        for j in 0..n {
            if hb[i + j].to_ascii_lowercase() != needle_lower[j] {
                continue 'outer;
            }
        }
        return Some(i);
    }
    None
}

fn parse_tool_call_json(raw: &str) -> Option<ParsedToolCall> {
    let obj: serde_json::Value = serde_json::from_str(raw.trim()).ok()?;
    let map = obj.as_object()?;
    let name = map.get("name")?.as_str()?.to_string();
    let arguments = match map.get("arguments") {
        Some(serde_json::Value::String(s)) => s.clone(),
        Some(v) => json_to_python_string(v),
        None => "{}".to_string(),
    };
    Some(ParsedToolCall {
        id: next_call_id(),
        call_type: "function".to_string(),
        function: ParsedToolFunction { name, arguments },
    })
}

/// Extract `<think>...</think>` reasoning and `<tool_call>...</tool_call>` function calls from a
/// completed generation string.
///
/// Exact match to `awzeal_qwen4_v2_serve.py::_extract_reasoning_and_tool_calls`.
pub fn extract_reasoning_and_tool_calls(text: &str, parse_tools: bool) -> ExtractedOutput {
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut cleaned = String::with_capacity(text.len());

    // Step 1: Extract all complete <think>...</think> pairs (case-insensitive).
    let mut rest = text;
    while let Some(s_idx) = find_ascii_ci(rest, b"<think>") {
        let after_open = &rest[s_idx + 7..];
        if let Some(e_rel) = find_ascii_ci(after_open, b"</think>") {
            cleaned.push_str(&rest[..s_idx]);
            let inner = after_open[..e_rel].trim();
            if !inner.is_empty() {
                reasoning_parts.push(inner.to_string());
            }
            rest = &after_open[e_rel + 8..];
        } else {
            break;
        }
    }
    cleaned.push_str(rest);

    // Step 2: Handle prompt-opened `</think>` or unclosed `<think>`.
    let end_idx = find_ascii_ci(&cleaned, b"</think>");
    let start_idx = find_ascii_ci(&cleaned, b"<think>");
    if let Some(ei) = end_idx {
        if start_idx.map(|si| ei < si).unwrap_or(true) {
            let part = cleaned[..ei].trim();
            if !part.is_empty() {
                reasoning_parts.push(part.to_string());
            }
            cleaned = cleaned[ei + 8..].to_string();
        }
    } else if let Some(si) = start_idx {
        let part = cleaned[si + 7..].trim();
        if !part.is_empty() {
            reasoning_parts.push(part.to_string());
        }
        cleaned.truncate(si);
    }

    // Step 3: Extract `<tool_call>...</tool_call>` blocks when `parse_tools == true`.
    let mut tool_calls = Vec::new();
    if parse_tools {
        let mut tc_cleaned = String::with_capacity(cleaned.len());
        let mut cur = cleaned.as_str();
        while let Some(s_idx) = find_ascii_ci(cur, b"<tool_call>") {
            let after_open = &cur[s_idx + 11..];
            if let Some(e_rel) = find_ascii_ci(after_open, b"</tool_call>") {
                tc_cleaned.push_str(&cur[..s_idx]);
                let raw_inner = &after_open[..e_rel];
                if let Some(tc) = parse_tool_call_json(raw_inner) {
                    tool_calls.push(tc);
                } else {
                    tc_cleaned.push_str(&cur[s_idx..s_idx + 11 + e_rel + 12]);
                }
                cur = &after_open[e_rel + 12..];
            } else {
                break;
            }
        }
        tc_cleaned.push_str(cur);
        cleaned = tc_cleaned;
    }

    let content = if !reasoning_parts.is_empty() || !tool_calls.is_empty() {
        cleaned.trim().to_string()
    } else {
        cleaned
    };
    let reasoning = reasoning_parts.join("\n\n").trim().to_string();

    ExtractedOutput {
        content,
        reasoning,
        tool_calls,
    }
}

/// Incremental SSE event emitted by `StreamingOutputParser`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum StreamEvent {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StreamState {
    Normal,
    InThink,
    InToolCall,
}

/// Compute length of the longest suffix of `buf` that is a case-insensitive ASCII prefix of any tag in `tags`.
fn partial_tag_tail_len(buf: &str, tags: &[&[u8]]) -> usize {
    let bytes = buf.as_bytes();
    let max_tag = tags.iter().map(|t| t.len()).max().unwrap_or(0);
    if max_tag <= 1 || bytes.is_empty() {
        return 0;
    }
    let check_max = (max_tag - 1).min(bytes.len());
    for len in (1..=check_max).rev() {
        let start = bytes.len() - len;
        if bytes[start] != b'<' {
            continue;
        }
        let suffix = &bytes[start..];
        for tag in tags {
            if len < tag.len()
                && suffix
                    .iter()
                    .zip(tag.iter())
                    .all(|(a, b)| a.to_ascii_lowercase() == *b)
            {
                return len;
            }
        }
    }
    0
}

/// Incremental streaming parser that splits token deltas into `Reasoning`, `Content`, and `ToolCall`
/// events without leaking partial `<think>`, `</think>`, `<tool_call>`, or `</tool_call>` tag fragments.
#[derive(Debug, Clone)]
pub struct StreamingOutputParser {
    state: StreamState,
    parse_tools: bool,
    buf: String,
    tool_buf: String,
}

impl StreamingOutputParser {
    /// Create a new streaming parser.
    /// Set `prompt_opened_think = true` when `enable_thinking == true` (prompt ended with `<think>\n`).
    pub fn new(prompt_opened_think: bool, parse_tools: bool) -> Self {
        Self {
            state: if prompt_opened_think {
                StreamState::InThink
            } else {
                StreamState::Normal
            },
            parse_tools,
            buf: String::new(),
            tool_buf: String::new(),
        }
    }

    pub fn push(&mut self, delta: &str) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        if delta.is_empty() {
            return events;
        }
        self.buf.push_str(delta);

        loop {
            match self.state {
                StreamState::Normal => {
                    let think_pos = find_ascii_ci(&self.buf, b"<think>");
                    let tc_pos = if self.parse_tools {
                        find_ascii_ci(&self.buf, b"<tool_call>")
                    } else {
                        None
                    };

                    match (think_pos, tc_pos) {
                        (Some(ti), Some(ci)) if ci < ti => {
                            if ci > 0 {
                                events.push(StreamEvent::Content(self.buf[..ci].to_string()));
                            }
                            self.buf.drain(..ci + 11);
                            self.tool_buf.clear();
                            self.state = StreamState::InToolCall;
                        }
                        (Some(ti), _) => {
                            if ti > 0 {
                                events.push(StreamEvent::Content(self.buf[..ti].to_string()));
                            }
                            self.buf.drain(..ti + 7);
                            self.state = StreamState::InThink;
                        }
                        (None, Some(ci)) => {
                            if ci > 0 {
                                events.push(StreamEvent::Content(self.buf[..ci].to_string()));
                            }
                            self.buf.drain(..ci + 11);
                            self.tool_buf.clear();
                            self.state = StreamState::InToolCall;
                        }
                        (None, None) => {
                            let tags: &[&[u8]] = if self.parse_tools {
                                &[b"<think>", b"<tool_call>"]
                            } else {
                                &[b"<think>"]
                            };
                            let hold = partial_tag_tail_len(&self.buf, tags);
                            let emit_len = self.buf.len() - hold;
                            if emit_len > 0 {
                                events.push(StreamEvent::Content(self.buf[..emit_len].to_string()));
                                self.buf.drain(..emit_len);
                            }
                            break;
                        }
                    }
                }
                StreamState::InThink => {
                    if let Some(ei) = find_ascii_ci(&self.buf, b"</think>") {
                        if ei > 0 {
                            events.push(StreamEvent::Reasoning(self.buf[..ei].to_string()));
                        }
                        self.buf.drain(..ei + 8);
                        self.state = StreamState::Normal;
                    } else {
                        let hold = partial_tag_tail_len(&self.buf, &[b"</think>"]);
                        let emit_len = self.buf.len() - hold;
                        if emit_len > 0 {
                            events.push(StreamEvent::Reasoning(self.buf[..emit_len].to_string()));
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                StreamState::InToolCall => {
                    if let Some(ei) = find_ascii_ci(&self.buf, b"</tool_call>") {
                        self.tool_buf.push_str(&self.buf[..ei]);
                        self.buf.drain(..ei + 12);
                        if let Some(tc) = parse_tool_call_json(&self.tool_buf) {
                            events.push(StreamEvent::ToolCall(tc));
                        } else {
                            events.push(StreamEvent::Content(format!(
                                "<tool_call>{}</tool_call>",
                                self.tool_buf
                            )));
                        }
                        self.tool_buf.clear();
                        self.state = StreamState::Normal;
                    } else {
                        let hold = partial_tag_tail_len(&self.buf, &[b"</tool_call>"]);
                        let move_len = self.buf.len() - hold;
                        if move_len > 0 {
                            self.tool_buf.push_str(&self.buf[..move_len]);
                            self.buf.drain(..move_len);
                        }
                        break;
                    }
                }
            }
        }

        events
    }

    /// Flush any remaining buffered bytes at end-of-stream.
    pub fn finish(&mut self) -> Vec<StreamEvent> {
        let mut events = Vec::new();
        match self.state {
            StreamState::Normal => {
                if !self.buf.is_empty() {
                    events.push(StreamEvent::Content(std::mem::take(&mut self.buf)));
                }
            }
            StreamState::InThink => {
                if !self.buf.is_empty() {
                    events.push(StreamEvent::Reasoning(std::mem::take(&mut self.buf)));
                }
            }
            StreamState::InToolCall => {
                self.tool_buf.push_str(&self.buf);
                self.buf.clear();
                if !self.tool_buf.is_empty() {
                    events.push(StreamEvent::Content(format!(
                        "<tool_call>{}",
                        std::mem::take(&mut self.tool_buf)
                    )));
                }
            }
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn chat_message_serde_reasoning_content_optional() {
        let m_missing: ChatMessage =
            serde_json::from_value(json!({"role": "assistant", "content": "hi"})).unwrap();
        assert_eq!(m_missing.reasoning_content, None);
        let ser_missing = serde_json::to_value(&m_missing).unwrap();
        assert!(ser_missing.get("reasoning_content").is_none());

        let m_null: ChatMessage = serde_json::from_value(
            json!({"role": "assistant", "content": "hi", "reasoning_content": null}),
        )
        .unwrap();
        assert_eq!(m_null.reasoning_content, None);

        let m_some: ChatMessage = serde_json::from_value(
            json!({"role": "assistant", "content": "ans", "reasoning_content": "plan step 1"}),
        )
        .unwrap();
        assert_eq!(m_some.reasoning_content.as_deref(), Some("plan step 1"));
    }

    #[test]
    fn format_qwen4_messages_assistant_reasoning_and_content() {
        let msgs = vec![
            ChatMessage::text("user", "What is 2+2?"),
            ChatMessage {
                role: "assistant".into(),
                content: Some(json!("4")),
                reasoning_content: Some("Add 2 and 2.".into()),
                tool_calls: None,
                images: None,
            },
            ChatMessage::text("user", "And +1?"),
        ];
        let out = format_qwen4_messages(&msgs, true, None, false).unwrap();
        assert_eq!(
            out,
            "<|im_start|>user\nWhat is 2+2?<|im_end|>\n\
             <|im_start|>assistant\n<think>\nAdd 2 and 2.\n</think>\n4<|im_end|>\n\
             <|im_start|>user\nAnd +1?<|im_end|>\n\
             <|im_start|>assistant\n<think>\n"
        );
    }

    #[test]
    fn format_qwen4_messages_assistant_reasoning_tool_calls_empty_content() {
        let tools = vec![json!({
            "type": "function",
            "function": {
                "name": "sieve_primes",
                "description": "List primes up to limit",
                "parameters": {
                    "type": "object",
                    "properties": {"limit": {"type": "integer"}},
                    "required": ["limit"]
                }
            }
        })];
        let msgs = vec![
            ChatMessage::text("user", "Find primes up to 10."),
            ChatMessage {
                role: "assistant".into(),
                content: Some(json!("")),
                reasoning_content: Some("Call sieve_primes(10).".into()),
                tool_calls: Some(vec![json!({
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "sieve_primes",
                        "arguments": "{\"limit\": 10}"
                    }
                })]),
                images: None,
            },
            ChatMessage::text("tool", "{\"primes\": [2, 3, 5, 7]}"),
        ];
        let out = format_qwen4_messages(&msgs, true, Some(&tools), false).unwrap();
        assert!(out.starts_with("<|im_start|>system\nYou are a helpful assistant.\n\n# Tools\n"));
        assert!(out.contains("<tools>\n"));
        assert!(out.contains(
            "<|im_start|>assistant\n<think>\nCall sieve_primes(10).\n</think>\n\
             <tool_call>\n{\"name\": \"sieve_primes\", \"arguments\": {\"limit\": 10}}\n</tool_call><|im_end|>\n"
        ));
        assert!(out.contains(
            "<|im_start|>user\n<tool_response>\n{\"primes\": [2, 3, 5, 7]}\n</tool_response><|im_end|>\n"
        ));
        assert!(out.ends_with("<|im_start|>assistant\n<think>\n"));
    }

    #[test]
    fn format_qwen4_messages_assistant_reasoning_content_and_tool_calls() {
        let msgs = vec![ChatMessage {
            role: "assistant".into(),
            content: Some(json!("Running check now.")),
            reasoning_content: Some("Need to inspect logs.".into()),
            tool_calls: Some(vec![json!({
                "type": "function",
                "function": {"name": "probe", "arguments": {"target": "gpu0"}}
            })]),
            images: None,
        }];
        let out = format_qwen4_messages(&msgs, false, None, false).unwrap();
        assert!(out.starts_with(
            "<|im_start|>assistant\n<think>\nNeed to inspect logs.\n</think>\n\
             Running check now.\n\
             <tool_call>\n{\"name\": \"probe\", \"arguments\": {\"target\": \"gpu0\"}}\n</tool_call><|im_end|>\n"
        ));
    }

    #[test]
    fn format_qwen4_messages_assistant_reasoning_only_no_trailing_newline() {
        let msgs = vec![ChatMessage {
            role: "assistant".into(),
            content: None,
            reasoning_content: Some("  Mid-loop thought  ".into()),
            tool_calls: None,
            images: None,
        }];
        let out = format_qwen4_messages(&msgs, false, None, false).unwrap();
        assert!(out.starts_with("<|im_start|>assistant\n<think>\nMid-loop thought\n</think><|im_end|>\n"));
    }

    #[test]
    fn format_qwen4_messages_no_double_wrap_existing_think_prefix() {
        let prewrapped = vec![ChatMessage {
            role: "assistant".into(),
            content: Some(json!("  <THINK>\nOrig\n</THINK>\nAns")),
            reasoning_content: Some("Dup".into()),
            tool_calls: None,
            images: None,
        }];
        let out_pre = format_qwen4_messages(&prewrapped, false, None, false).unwrap();
        assert!(out_pre.starts_with("<|im_start|>assistant\n  <THINK>\nOrig\n</THINK>\nAns<|im_end|>\n"));

        let mentions_mid = vec![ChatMessage {
            role: "assistant".into(),
            content: Some(json!("Model uses <think> tags.")),
            reasoning_content: Some("Meta note".into()),
            tool_calls: None,
            images: None,
        }];
        let out_mid = format_qwen4_messages(&mentions_mid, false, None, false).unwrap();
        assert!(out_mid.starts_with(
            "<|im_start|>assistant\n<think>\nMeta note\n</think>\nModel uses <think> tags.<|im_end|>\n"
        ));
    }

    #[test]
    fn format_qwen4_messages_ignores_blank_reasoning_and_non_assistant_reasoning() {
        let msgs = vec![
            ChatMessage {
                role: "system".into(),
                content: Some(json!("Sys")),
                reasoning_content: Some("Ignored sys".into()),
                tool_calls: None,
                images: None,
            },
            ChatMessage {
                role: "user".into(),
                content: Some(json!("Q")),
                reasoning_content: Some("Ignored user".into()),
                tool_calls: None,
                images: None,
            },
            ChatMessage {
                role: "assistant".into(),
                content: Some(json!("Hi")),
                reasoning_content: Some("  \n\t ".into()),
                tool_calls: None,
                images: None,
            },
            ChatMessage {
                role: "tool".into(),
                content: Some(json!("ok")),
                reasoning_content: Some("Ignored tool".into()),
                tool_calls: None,
                images: None,
            },
        ];
        let out = format_qwen4_messages(&msgs, false, None, false).unwrap();
        assert!(!out.contains("Ignored"));
        assert!(out.contains("<|im_start|>assistant\nHi<|im_end|>\n"));
    }

    #[test]
    fn allocates_distinct_audio_and_vision_special_ids_when_missing() {
        let mut tokens = Vec::with_capacity(140);
        for i in 0..130 {
            tokens.push(format!("tok_{i}"));
        }
        tokens.push("<|endoftext|>".to_string());
        tokens.push("<|im_start|>".to_string());
        tokens.push("<|im_end|>".to_string());
        tokens.push("[PAD0]".to_string());
        tokens.push("[PAD1]".to_string());
        tokens.push("[PAD2]".to_string());
        tokens.push("<|reserved_0|>".to_string());
        tokens.push("<|reserved_1|>".to_string());
        tokens.push("<|reserved_2|>".to_string());
        tokens.push("<|reserved_3|>".to_string());

        let tok = Qwen4Tokenizer::new(&tokens, &[], None, 130).expect("tokenizer init");
        let ids: Vec<i32> = [
            "<|audio_start|>",
            "<|audio_pad|>",
            "<|audio_end|>",
            "<|vision_start|>",
            "<|image_pad|>",
            "<|vision_end|>",
        ]
        .iter()
        .map(|s| tok.token_to_id(s).expect("allocated special id"))
        .collect();

        for &id in &ids {
            assert!(id >= 0 && (id as usize) < tokens.len(), "id {id} out of range");
            assert_ne!(id, 130, "must not collide with eos_id");
            assert!(tok.is_special_id(id), "id {id} must be marked special");
        }
        let uniq: std::collections::HashSet<i32> = ids.iter().copied().collect();
        assert_eq!(uniq.len(), ids.len(), "allocated special IDs must be distinct: {ids:?}");
    }

    #[test]
    fn mistral3_tekken_template_and_stop_ids() {
        let mut tokens = vec![String::new(); 300];
        for i in 0..300 {
            tokens[i] = format!("<SPECIAL_{i}>");
        }
        tokens[0] = "<unk>".to_string();
        tokens[1] = "<s>".to_string();
        tokens[2] = "</s>".to_string();
        tokens[3] = "[INST]".to_string();
        tokens[4] = "[/INST]".to_string();
        tokens[10] = "[IMG]".to_string();
        tokens[12] = "[IMG_BREAK]".to_string();
        tokens[13] = "[IMG_END]".to_string();
        tokens[17] = "[SYSTEM_PROMPT]".to_string();
        tokens[18] = "[/SYSTEM_PROMPT]".to_string();
        tokens[24] = "[AUDIO]".to_string();
        tokens[25] = "[BEGIN_AUDIO]".to_string();
        // Add ASCII single-byte tokens starting at 40
        let (b2u, _) = build_bytes_to_unicode();
        for b in 0u8..=127u8 {
            tokens[40 + b as usize] = b2u[b as usize].to_string();
        }

        let tok = Qwen4Tokenizer::new(&tokens, &[], None, 2).expect("mistral3 tok");
        assert!(tok.is_mistral3());
        assert_eq!(tok.bos_id(), Some(1));
        assert!(tok.stop_ids().contains(&2));

        // Even if eos_id were something else, </s> (2) must be in stop_ids when is_mistral3
        let tok_other_eos = Qwen4Tokenizer::new(&tokens, &[], None, 99).expect("mistral3 tok");
        assert!(tok_other_eos.stop_ids().contains(&2));

        let msgs = vec![
            ChatMessage::text("system", "Be brief."),
            ChatMessage::text("user", "Hi"),
            ChatMessage::text("assistant", "Yo"),
            ChatMessage::text("user", "Next"),
        ];
        let rendered = tok
            .format_chat_messages(&msgs, false, None, false)
            .expect("format mistral3");
        assert_eq!(
            rendered,
            "<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][INST]Hi[/INST]Yo</s>[INST]Next[/INST]"
        );

        let encoded = tok.encode(&rendered);
        assert_eq!(encoded[0], 1); // <s>
        assert_eq!(encoded[1], 17); // [SYSTEM_PROMPT]
        assert!(encoded.contains(&18)); // [/SYSTEM_PROMPT]
        assert!(encoded.contains(&3)); // [INST]
        assert!(encoded.contains(&4)); // [/INST]
        assert!(encoded.contains(&2)); // </s>
        assert_eq!(*encoded.last().unwrap(), 4); // ends with [/INST]

        // Without system message, [SYSTEM_PROMPT] is omitted
        let no_sys = tok
            .format_chat_messages(&[ChatMessage::text("user", "Hello")], true, None, false)
            .expect("format mistral3 no sys");
        assert_eq!(no_sys, "<s>[INST]Hello[/INST]");
        assert!(!no_sys.contains("<|im_start|>"));
        assert!(!no_sys.contains("<think>"));
    }

    #[test]
    fn superintelligence_phi3_template_and_stop_ids() {
        let msgs_plain = vec![ChatMessage::text("user", "What is 2+2?")];
        // enable_thinking == false without Reasoning effort: -> prepends <|system|>Reasoning effort: none<|end|>
        let p_none = format_superintelligence_messages(&msgs_plain, false, None, false).unwrap();
        assert_eq!(
            p_none,
            "<|system|>Reasoning effort: none<|end|><|user|>What is 2+2?<|end|><|assistant|>"
        );
        // enable_thinking == true without explicit system -> no injected system, ends with <|assistant|>
        let p_think = format_superintelligence_messages(&msgs_plain, true, None, false).unwrap();
        assert_eq!(p_think, "<|user|>What is 2+2?<|end|><|assistant|>");
        assert!(!p_think.contains("<think>"));

        // Explicit Reasoning effort preserved verbatim even if enable_thinking == false
        let msgs_eff = vec![
            ChatMessage::text("system", "Reasoning effort: medium"),
            ChatMessage::text("user", "Solve x+1=3."),
            ChatMessage::text("assistant", "<think>\nstep\n</think>\n\nx = 2"),
            ChatMessage::text("user", "Check it."),
        ];
        let p_eff = format_superintelligence_messages(&msgs_eff, false, None, false).unwrap();
        assert_eq!(
            p_eff,
            "<|system|>Reasoning effort: medium<|end|><|user|>Solve x+1=3.<|end|><|assistant|>x = 2<|end|><|user|>Check it.<|end|><|assistant|>"
        );
    }

    #[test]
    fn superintelligence_live_gguf_tokenizer_parity() {
        let path = std::path::Path::new("/srv/aither-models/superintelligence-1/Superintelligence-1-Q8_0.gguf");
        if !path.is_file() {
            return;
        }
        let gguf = GgufFile::open(path).expect("open SI-1 Q8_0 GGUF");
        let tok = Qwen4Tokenizer::from_gguf(&gguf).expect("load SI-1 tokenizer");
        assert!(tok.is_superintelligence());
        assert!(!tok.add_bos_token());
        assert_eq!(tok.eos_id(), 32000);
        assert_eq!(tok.eot_id(), Some(32007));
        assert!(tok.stop_ids().contains(&32000));
        assert!(tok.stop_ids().contains(&32007));

        // Exact token IDs verified against HuggingFace tokenizers (plasmova/Superintelligence-1)
        let prompt = "<|system|>Reasoning effort: medium<|end|><|user|>What is 2+2?<|end|><|assistant|>";
        let ids = tok.encode(prompt);
        assert_eq!(
            ids,
            vec![32006, 830, 1658, 292, 7225, 29901, 18350, 32007, 32010, 1724, 338, 29871, 29906, 29974, 29906, 29973, 32007, 32001]
        );

        assert_eq!(tok.encode("Hello world"), vec![15043, 3186]);
        assert_eq!(
            tok.encode("emoji: 🚀 café"),
            vec![953, 29877, 2397, 29901, 29871, 243, 162, 157, 131, 274, 28059]
        );

        // Incremental UTF-8 decode of byte-fallback emoji
        let mut dec = IncrementalUtf8Decoder::new();
        let mut out = String::new();
        for &id in &[243, 162, 157, 131] {
            out.push_str(&tok.decode_token_inc(id, &mut dec));
        }
        out.push_str(&dec.finish());
        assert_eq!(out, "🚀");
    }
}
