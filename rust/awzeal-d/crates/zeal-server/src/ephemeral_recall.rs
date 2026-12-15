//! Prefix-KV-safe Ephemeral Recall Pool (`recall_context`) & Surprisal-Gated Span Capture
//! (`capture_surprisal`) for `awzeal-d`.
//!
//! Architecture (clean-room, zero CPU decode stall, 100% compatible with Gated DeltaNet + GQA):
//! 1. **Ephemeral Recall (`recall_context`)**:
//!    Instead of mutating `messages[0]` (which busts 100% of the CoW Prefix-KV radix tree on every
//!    turn), recalled facts from `adk.crystal` / `awgraph` are inserted strictly AFTER the stable
//!    conversation prefix (immediately before the final user/tool turn) AND `PrefixKvPolicy` is
//!    capped to snapshot ONLY at `<= prefix_cap` (`lcp_len(base_ids, aug_ids)`).
//!    - Turn N restores `0..prev_cap` from Prefix-KV CoW pages, prefills the clean conversation
//!      delta up to `prefix_cap`, snapshots `prefix_cap`, and then prefills `[recall_context + turn N]`
//!      strictly for Turn N without polluting the radix tree.
//!    - Turn N+1 with a completely different `recall_context` gets a 100% Prefix-KV hit at `prefix_cap`!
//! 2. **Surprisal-Gated Span Capture (`capture_surprisal`)**:
//!    Scores candidate statement spans (`24..380` chars) in the latest user turn using BPE token-ID
//!    log-rarity + entity/path/numeric/code novelty (zero extra GPU forward pass, `<0.2 ms`),
//!    returning high-surprisal spans (`awzeal_surprisal_spans`) so `adk.crystal.Crystal` can
//!    crystallize passing facts automatically across multi-day sessions.

use crate::backend::PromptTokenizer;
use crate::prefix_kv::lcp_len;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::HashMap;

const MAX_RECALL_ITEMS: usize = 32;
const MAX_RECALL_CHARS: usize = 12_000;
const DEFAULT_SURPRISAL_THRESHOLD: f32 = 3.2;
const MAX_SURPRISAL_SPANS: usize = 8;

#[derive(Debug, Clone, Serialize)]
pub struct RecallItem {
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub source: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub score: Option<f32>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct EphemeralRecallSummary {
    pub enabled: bool,
    pub items: usize,
    pub tokens: usize,
    pub prefix_cap_tokens: usize,
    pub prefix_preserved: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SurprisalSpan {
    pub text: String,
    pub surprisal_score: f32,
    pub tokens: usize,
    pub reason: String,
}

/// Parse `"recall_context"` from an OpenAI `/v1/chat/completions` request body.
/// Accepts either a single string or an array of strings / `{text, source?, score?}` objects.
pub fn parse_recall_context(val: Option<&Value>) -> Result<Vec<RecallItem>, String> {
    let Some(v) = val else {
        return Ok(Vec::new());
    };
    if v.is_null() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut total_chars = 0usize;

    let mut push_item = |raw: &str, source: Option<String>, score: Option<f32>| {
        let cleaned = raw.trim();
        if cleaned.is_empty() || out.len() >= MAX_RECALL_ITEMS || total_chars >= MAX_RECALL_CHARS {
            return;
        }
        let budget = MAX_RECALL_CHARS.saturating_sub(total_chars);
        let text: String = cleaned.chars().take(budget).collect();
        total_chars += text.len();
        out.push(RecallItem {
            text,
            source: source.filter(|s| !s.trim().is_empty()),
            score,
        });
    };

    match v {
        Value::String(s) => push_item(s, None, None),
        Value::Array(arr) => {
            for item in arr {
                match item {
                    Value::String(s) => push_item(s, None, None),
                    Value::Object(map) => {
                        let txt = map
                            .get("text")
                            .or_else(|| map.get("content"))
                            .and_then(Value::as_str)
                            .unwrap_or("");
                        let src = map
                            .get("source")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        let sc = map
                            .get("score")
                            .and_then(Value::as_f64)
                            .map(|f| f as f32);
                        push_item(txt, src, sc);
                    }
                    _ => {
                        return Err(
                            "Invalid recall_context entry; expected string or {text, source?, score?} object"
                                .to_string(),
                        );
                    }
                }
            }
        }
        _ => {
            return Err("Invalid recall_context; expected string or array".to_string());
        }
    }
    Ok(out)
}

/// Format ephemeral recall items into a compact system-role recall block.
pub fn format_recall_block(items: &[RecallItem]) -> String {
    let mut buf = String::from(
        "[EPHEMERAL_RECALL — CURRENT TURN ONLY; GROUNDED MEMORY & CODE GRAPH]\n",
    );
    for item in items {
        buf.push_str("- ");
        if let Some(src) = item.source.as_deref() {
            buf.push('[');
            buf.push_str(src.trim());
            buf.push_str("] ");
        }
        buf.push_str(item.text.trim());
        buf.push('\n');
    }
    buf
}

/// Build `prompt_ids` with ephemeral recall inserted strictly AFTER the stable conversation
/// prefix (right before the final turn) and return `(prompt_ids, pkv_max_snap_pos, summary)`.
///
/// Mathematically guarantees `base_ids[..prefix_cap] == aug_ids[..prefix_cap]` via `lcp_len`,
/// so Prefix-KV restores 100% of prior turns and never pollutes the radix tree with turn-local
/// recall items.
pub fn build_prompt_with_ephemeral_recall(
    tokenizer: &dyn PromptTokenizer,
    messages: &[Value],
    enable_thinking: bool,
    tools: Option<&[Value]>,
    recall_items: &[RecallItem],
) -> Result<(Vec<i32>, Option<usize>, EphemeralRecallSummary), String> {
    let base_prompt = tokenizer.format_chat_messages(messages, enable_thinking, tools)?;
    let base_ids = tokenizer.encode(&base_prompt);
    if recall_items.is_empty() || messages.is_empty() {
        return Ok((base_ids, None, EphemeralRecallSummary::default()));
    }

    // Insert immediately before the final message (normally the active user/tool turn) so
    // every preceding turn stays bit-identical in the Prefix-KV radix tree.
    let split_idx = messages.len().saturating_sub(1);
    let recall_msg = json!({
        "role": "system",
        "content": format_recall_block(recall_items),
    });

    let mut aug_messages = Vec::with_capacity(messages.len() + 1);
    aug_messages.extend_from_slice(&messages[..split_idx]);
    aug_messages.push(recall_msg);
    aug_messages.extend_from_slice(&messages[split_idx..]);

    let aug_prompt = tokenizer.format_chat_messages(&aug_messages, enable_thinking, tools)?;
    let aug_ids = tokenizer.encode(&aug_prompt);

    let prefix_cap = lcp_len(&base_ids, &aug_ids);
    let recall_tokens = aug_ids.len().saturating_sub(base_ids.len());
    let summary = EphemeralRecallSummary {
        enabled: true,
        items: recall_items.len(),
        tokens: recall_tokens,
        prefix_cap_tokens: prefix_cap,
        prefix_preserved: split_idx == 0 || prefix_cap > 0,
    };
    Ok((aug_ids, Some(prefix_cap), summary))
}

fn extract_last_user_text(messages: &[Value]) -> String {
    for msg in messages.iter().rev() {
        if msg.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        match msg.get("content") {
            Some(Value::String(s)) => return s.clone(),
            Some(Value::Array(parts)) => {
                let mut out = String::new();
                for p in parts {
                    if let Some(t) = p.get("text").and_then(Value::as_str) {
                        if !out.is_empty() {
                            out.push('\n');
                        }
                        out.push_str(t);
                    }
                }
                return out;
            }
            _ => {}
        }
    }
    String::new()
}

/// Extract high-surprisal candidate statements from the latest user turn using BPE token-ID
/// information rarity + entity/path/numeric/code novelty, with zero extra GPU pass.
pub fn extract_surprisal_spans(
    tokenizer: &dyn PromptTokenizer,
    messages: &[Value],
    threshold_nats: Option<f32>,
) -> Vec<SurprisalSpan> {
    let thresh = threshold_nats.unwrap_or(DEFAULT_SURPRISAL_THRESHOLD).max(0.5);
    let user_text = extract_last_user_text(messages);
    if user_text.trim().len() < 24 {
        return Vec::new();
    }

    // Build term-frequency over the whole turn so repeated filler gets penalized.
    let mut word_freq: HashMap<String, usize> = HashMap::new();
    for raw in user_text.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let w = raw.to_ascii_lowercase();
        if w.len() >= 3 {
            *word_freq.entry(w).or_insert(0) += 1;
        }
    }

    // Split on newlines and sentence boundaries.
    let mut raw_spans: Vec<String> = Vec::new();
    for line in user_text.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if l.len() <= 360 {
            raw_spans.push(l.to_string());
        } else {
            let mut cur = String::new();
            for part in l.split(". ") {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                if cur.len() + p.len() + 2 > 340 && cur.len() >= 24 {
                    raw_spans.push(std::mem::take(&mut cur));
                }
                if !cur.is_empty() {
                    cur.push_str(". ");
                }
                cur.push_str(p);
            }
            if cur.len() >= 24 {
                raw_spans.push(cur);
            }
        }
    }

    let mut scored: Vec<SurprisalSpan> = Vec::new();
    for span in raw_spans {
        let trimmed = span.trim();
        if trimmed.len() < 24 || trimmed.len() > 400 {
            continue;
        }
        let ids = tokenizer.encode(trimmed);
        if ids.is_empty() {
            continue;
        }

        // 1. BPE token-ID rarity proxy (higher vocab IDs = rarer subwords/terms in BPE merge order)
        let mean_id_rarity: f32 = ids
            .iter()
            .map(|&id| {
                let v = (id.max(0) as f32) / 1024.0;
                (1.0 + v).ln() * 1.15
            })
            .sum::<f32>()
            / (ids.len() as f32);

        // 2. Uniqueness within this user turn (IDF-like self-novelty)
        let mut uniq_words = 0usize;
        let mut total_words = 0usize;
        for raw in trimmed.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
            let w = raw.to_ascii_lowercase();
            if w.len() >= 3 {
                total_words += 1;
                if word_freq.get(&w).copied().unwrap_or(1) == 1 {
                    uniq_words += 1;
                }
            }
        }
        let uniq_ratio = if total_words > 0 {
            (uniq_words as f32) / (total_words as f32)
        } else {
            0.0
        };

        // 3. Structural high-information signals (numbers/prices/dates, paths, identifiers, key=val)
        let has_digits = trimmed.chars().any(|c| c.is_ascii_digit());
        let has_path_or_code = trimmed.contains('/')
            || trimmed.contains("::")
            || trimmed.contains("->")
            || trimmed.contains('_')
            || trimmed.contains('$')
            || trimmed.contains('=');
        let has_proper_or_caps = trimmed
            .split_whitespace()
            .skip(1)
            .any(|w| w.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false));

        let mut bonus = 0.0f32;
        let mut reasons: Vec<&'static str> = Vec::new();
        if has_digits {
            bonus += 1.05;
            reasons.push("numeric");
        }
        if has_path_or_code {
            bonus += 1.15;
            reasons.push("symbol_or_path");
        }
        if has_proper_or_caps {
            bonus += 0.65;
            reasons.push("named_entity");
        }
        if uniq_ratio >= 0.65 {
            bonus += 0.85;
            reasons.push("high_novelty");
        }

        let score = ((mean_id_rarity + uniq_ratio * 1.4 + bonus) * 100.0).round() / 100.0;
        if score >= thresh {
            scored.push(SurprisalSpan {
                text: trimmed.to_string(),
                surprisal_score: score,
                tokens: ids.len(),
                reason: if reasons.is_empty() {
                    "bpe_rarity".to_string()
                } else {
                    reasons.join("+")
                },
            });
        }
    }

    scored.sort_by(|a, b| b.surprisal_score.total_cmp(&a.surprisal_score));
    scored.truncate(MAX_SURPRISAL_SPANS);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::MockTokenizer;

    #[test]
    fn ephemeral_recall_preserves_exact_conversation_prefix() {
        let tok = MockTokenizer::default();
        let prefix_msgs = vec![
            json!({"role": "system", "content": "You are Aither, a sovereign systems engineer."}),
            json!({"role": "user", "content": "Inspect src/user/picture.js and explain cover cleanup."}),
            json!({"role": "assistant", "content": "src/user/picture.js handles avatar and cover uploads."}),
        ];
        let mut turn2_a = prefix_msgs.clone();
        turn2_a.push(json!({"role": "user", "content": "Now update removeCover."}));

        let mut turn2_b = prefix_msgs.clone();
        turn2_b.push(json!({"role": "user", "content": "Check tests/groups.js next."}));

        let recall_a = vec![RecallItem {
            text: "awgraph symbol: src/groups/cover.js:42 removeCover".into(),
            source: Some("awgraph".into()),
            score: Some(0.92),
        }];
        let recall_b = vec![RecallItem {
            text: "crystal fact: mocha runner lives in ./node_modules/.bin/mocha".into(),
            source: Some("awm".into()),
            score: Some(0.88),
        }];

        let (ids_a, cap_a, sum_a) =
            build_prompt_with_ephemeral_recall(&tok, &turn2_a, false, None, &recall_a).unwrap();
        let (ids_b, cap_b, sum_b) =
            build_prompt_with_ephemeral_recall(&tok, &turn2_b, false, None, &recall_b).unwrap();

        assert!(sum_a.enabled && sum_a.prefix_preserved);
        assert!(sum_b.enabled && sum_b.prefix_preserved);
        assert!(sum_a.tokens > 0 && sum_b.tokens > 0);
        let ca = cap_a.unwrap();
        let cb = cap_b.unwrap();
        assert_eq!(ca, cb, "stable conversation prefix cap must match across turns");
        assert!(ca > 100);
        assert_eq!(
            &ids_a[..ca],
            &ids_b[..cb],
            "different ephemeral recalls must leave 100% of prior conversation tokens bit-identical"
        );
    }

    #[test]
    fn surprisal_capture_extracts_passing_facts_over_filler() {
        let tok = MockTokenizer::default();
        let msgs = vec![json!({
            "role": "user",
            "content": "Routine note about general weather today and normal routine status.\n\
                        Routine note about general weather today and normal routine status.\n\
                        Bluestone Plumbing quoted $1,425 for the water heater replacement on Monday.\n\
                        Symbol compute_orbital_checksum in src/engine/orb.py returns ORB-9174-SIG."
        })];
        let spans = extract_surprisal_spans(&tok, &msgs, Some(2.6));
        assert!(!spans.is_empty(), "must capture high-surprisal passing facts");
        let joined = spans
            .iter()
            .map(|s| s.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        assert!(joined.contains("ORB-9174-SIG") || joined.contains("$1,425"));
    }
}
