//! Incremental & batch parser separating `reasoning_content` (`<think>...</think>`),
//! normal `content`, and OpenAI `tool_calls` (`<tool_call>...</tool_call>` / `<function=...>`)
//! matching `awzeal_qwen4_v2_serve.py` and `awzeal_serve.py`.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use uuid::Uuid;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolCall {
    pub id: String,
    #[serde(rename = "type")]
    pub kind: String,
    pub function: ParsedToolFunction,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ParsedToolFunction {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParsedDelta {
    Reasoning(String),
    Content(String),
    ToolCall(ParsedToolCall),
}

fn new_call_id() -> String {
    let hex = Uuid::new_v4().simple().to_string();
    format!("call_{}", &hex[..12])
}

fn find_ascii_ci(haystack: &str, needle_lower: &str) -> Option<usize> {
    let low = haystack.to_ascii_lowercase();
    low.find(needle_lower)
}

/// Parse a single `<tool_call>...</tool_call>` or `<function=name>...</function>` block.
fn parse_single_tool_block(inner: &str) -> Option<ParsedToolCall> {
    let trimmed = inner.trim();
    // 1. JSON format: {"name": "...", "arguments": {...}}
    if let Ok(Value::Object(obj)) = serde_json::from_str::<Value>(trimmed) {
        if let Some(name) = obj.get("name").and_then(Value::as_str) {
            let args_val = obj
                .get("arguments")
                .cloned()
                .unwrap_or_else(|| Value::Object(Map::new()));
            let args_str = match args_val {
                Value::String(s) => s,
                other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".to_string()),
            };
            return Some(ParsedToolCall {
                id: new_call_id(),
                kind: "function".to_string(),
                function: ParsedToolFunction {
                    name: name.to_string(),
                    arguments: args_str,
                },
            });
        }
    }

    // 2. Bracketed format: [tool_name]\n{"arg": ...} (emitted occasionally by Qwen4 with enable_thinking=false)
    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(close_br) = rest.find(']') {
            let fn_name = rest[..close_br].trim();
            let valid_name = !fn_name.is_empty()
                && fn_name
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.');
            if valid_name {
                let after = rest[close_br + 1..].trim();
                let args_val = if after.is_empty() {
                    Some(Value::Object(Map::new()))
                } else {
                    serde_json::from_str::<Value>(after).ok().filter(|v| v.is_object())
                };
                if let Some(av) = args_val {
                    let args_str = serde_json::to_string(&av).unwrap_or_else(|_| "{}".to_string());
                    return Some(ParsedToolCall {
                        id: new_call_id(),
                        kind: "function".to_string(),
                        function: ParsedToolFunction {
                            name: fn_name.to_string(),
                            arguments: args_str,
                        },
                    });
                }
            }
        }
    }

    // 3. Qwen XML-style format: <function=name><parameter=k>val</parameter></function>
    if let Some(fn_pos) = trimmed.find("<function=") {
        let rest = &trimmed[fn_pos + "<function=".len()..];
        let name_end = rest.find('>')?;
        let fn_name = rest[..name_end].trim().to_string();
        if fn_name.is_empty() {
            return None;
        }
        let body_start = &rest[name_end + 1..];
        let body_end = body_start.find("</function>").unwrap_or(body_start.len());
        let body = &body_start[..body_end];

        let mut params = Map::new();
        let mut cursor = body;
        while let Some(p_start) = cursor.find("<parameter=") {
            let after_eq = &cursor[p_start + "<parameter=".len()..];
            let Some(gt) = after_eq.find('>') else { break };
            let key = after_eq[..gt].trim().to_string();
            let val_rest = &after_eq[gt + 1..];
            let Some(p_end) = val_rest.find("</parameter>") else { break };
            let raw_val = val_rest[..p_end].trim();
            let parsed_val = serde_json::from_str::<Value>(raw_val)
                .unwrap_or_else(|_| Value::String(raw_val.to_string()));
            params.insert(key, parsed_val);
            cursor = &val_rest[p_end + "</parameter>".len()..];
        }

        let args_str =
            serde_json::to_string(&Value::Object(params)).unwrap_or_else(|_| "{}".to_string());
        return Some(ParsedToolCall {
            id: new_call_id(),
            kind: "function".to_string(),
            function: ParsedToolFunction {
                name: fn_name,
                arguments: args_str,
            },
        });
    }

    None
}

/// Non-streaming extractor matching `_extract_reasoning_and_tool_calls` in `awzeal_qwen4_v2_serve.py`.
pub fn extract_reasoning_and_tool_calls(
    text: &str,
    parse_tools: bool,
) -> (String, String, Vec<ParsedToolCall>) {
    let mut reasoning_parts: Vec<String> = Vec::new();
    let mut cleaned = String::with_capacity(text.len());
    let mut rest = text;

    // Extract all paired <think>...</think> blocks (case-insensitive)
    while let Some(open_idx) = find_ascii_ci(rest, "<think>") {
        let after_open = &rest[open_idx + "<think>".len()..];
        if let Some(close_rel) = find_ascii_ci(after_open, "</think>") {
            cleaned.push_str(&rest[..open_idx]);
            let part = after_open[..close_rel].trim();
            if !part.is_empty() {
                reasoning_parts.push(part.to_string());
            }
            rest = &after_open[close_rel + "</think>".len()..];
        } else {
            break;
        }
    }
    cleaned.push_str(rest);

    // Handle prompt-opened `<think>` (closes with `</think>`) or unclosed `<think>`
    let end_idx = find_ascii_ci(&cleaned, "</think>");
    let start_idx = find_ascii_ci(&cleaned, "<think>");
    if let Some(ei) = end_idx {
        if start_idx.is_none() || ei < start_idx.unwrap() {
            let part = cleaned[..ei].trim();
            if !part.is_empty() {
                reasoning_parts.push(part.to_string());
            }
            cleaned = cleaned[ei + "</think>".len()..].to_string();
        }
    } else if let Some(si) = start_idx {
        let part = cleaned[si + "<think>".len()..].trim();
        if !part.is_empty() {
            reasoning_parts.push(part.to_string());
        }
        cleaned.truncate(si);
    }

    let mut tool_calls: Vec<ParsedToolCall> = Vec::new();
    if parse_tools {
        let mut out = String::with_capacity(cleaned.len());
        let mut cursor: &str = &cleaned;
        while let Some(open_idx) = find_ascii_ci(cursor, "<tool_call>") {
            let after_open = &cursor[open_idx + "<tool_call>".len()..];
            let Some(close_rel) = find_ascii_ci(after_open, "</tool_call>") else {
                break;
            };
            let inner = &after_open[..close_rel];
            if let Some(tc) = parse_single_tool_block(inner) {
                out.push_str(&cursor[..open_idx]);
                tool_calls.push(tc);
            } else {
                let full_end = open_idx + "<tool_call>".len() + close_rel + "</tool_call>".len();
                out.push_str(&cursor[..full_end]);
            }
            cursor = &after_open[close_rel + "</tool_call>".len()..];
        }
        out.push_str(cursor);

        // Also support bare `<function=...>...</function>` blocks if no `<tool_call>` wrapper
        if tool_calls.is_empty() && out.contains("<function=") {
            let mut out2 = String::with_capacity(out.len());
            let mut cur2: &str = &out;
            while let Some(f_idx) = cur2.find("<function=") {
                let after = &cur2[f_idx..];
                let Some(end_rel) = after.find("</function>") else { break };
                let block = &after[..end_rel + "</function>".len()];
                if let Some(tc) = parse_single_tool_block(block) {
                    out2.push_str(&cur2[..f_idx]);
                    tool_calls.push(tc);
                } else {
                    out2.push_str(&cur2[..f_idx + block.len()]);
                }
                cur2 = &after[end_rel + "</function>".len()..];
            }
            out2.push_str(cur2);
            out = out2;
        }

        // Also support bare `[tool_name]\n{json}\n</tool_call>` blocks when `<tool_call>` opener was dropped
        if tool_calls.is_empty() && out.contains('[') && find_ascii_ci(&out, "</tool_call>").is_some() {
            let mut out3 = String::with_capacity(out.len());
            let mut cur3: &str = &out;
            while let Some(close_idx) = find_ascii_ci(cur3, "</tool_call>") {
                let prefix = &cur3[..close_idx];
                let mut matched = false;
                if let Some(open_br) = prefix.rfind('[') {
                    let cand = &prefix[open_br..];
                    if let Some(tc) = parse_single_tool_block(cand) {
                        out3.push_str(&prefix[..open_br]);
                        tool_calls.push(tc);
                        matched = true;
                    }
                }
                if !matched {
                    out3.push_str(&cur3[..close_idx + "</tool_call>".len()]);
                }
                cur3 = &cur3[close_idx + "</tool_call>".len()..];
            }
            out3.push_str(cur3);
            out = out3;
        }

        // Strip any orphaned closing `</tool_call>` tag when tool calls were extracted
        if !tool_calls.is_empty() && find_ascii_ci(&out, "</tool_call>").is_some() {
            let mut stripped = String::with_capacity(out.len());
            let mut c = out.as_str();
            while let Some(pos) = find_ascii_ci(c, "</tool_call>") {
                stripped.push_str(&c[..pos]);
                c = &c[pos + "</tool_call>".len()..];
            }
            stripped.push_str(c);
            out = stripped;
        }
        cleaned = out;
    }

    let final_content = if !reasoning_parts.is_empty() || !tool_calls.is_empty() {
        cleaned.trim().to_string()
    } else {
        cleaned
    };
    let final_reasoning = reasoning_parts.join("\n\n").trim().to_string();
    (final_content, final_reasoning, tool_calls)
}

/// Incremental SSE parser separating `reasoning_content`, `content`, and `tool_calls`.
///
/// Never leaks partial `<think>`, `</think>`, `<tool_call>`, or `<function=` tags across
/// chunk boundaries, and emits OpenAI `tool_call` deltas immediately when closing tags complete.
pub struct StreamDeltaParser {
    parse_tools: bool,
    in_think: bool,
    trim_post_think_nl: bool,
    in_tool_call: bool,
    tc_end_tag: &'static str,
    buf: String,
    emitted_content: bool,
    pub emitted_tool_calls: usize,
}

impl StreamDeltaParser {
    const OPEN_GUARD: usize = 11; // max(len("<tool_call>"), len("<function="), len("<think>"))

    pub fn new(parse_tools: bool, started_in_think: bool) -> Self {
        Self {
            parse_tools,
            in_think: started_in_think,
            trim_post_think_nl: false,
            in_tool_call: false,
            tc_end_tag: "</tool_call>",
            buf: String::new(),
            emitted_content: false,
            emitted_tool_calls: 0,
        }
    }

    fn safe_split_before(s: &str, keep_bytes: usize) -> usize {
        if s.len() <= keep_bytes {
            return 0;
        }
        let mut idx = s.len() - keep_bytes;
        while idx > 0 && !s.is_char_boundary(idx) {
            idx -= 1;
        }
        idx
    }

    pub fn feed(&mut self, chunk: &str) -> Vec<ParsedDelta> {
        if chunk.is_empty() {
            return Vec::new();
        }
        self.buf.push_str(chunk);
        let mut events = Vec::new();

        loop {
            if self.buf.is_empty() {
                break;
            }
            if self.in_think {
                if let Some(end_idx) = find_ascii_ci(&self.buf, "</think>") {
                    let before = self.buf[..end_idx].to_string();
                    if !before.is_empty() {
                        events.push(ParsedDelta::Reasoning(before));
                    }
                    let tail = self.buf[end_idx + "</think>".len()..].to_string();
                    self.buf = tail;
                    self.in_think = false;
                    self.trim_post_think_nl = true;
                    continue;
                } else {
                    let keep = "</think>".len() - 1;
                    let split = Self::safe_split_before(&self.buf, keep);
                    if split > 0 {
                        let emit = self.buf[..split].to_string();
                        self.buf = self.buf[split..].to_string();
                        events.push(ParsedDelta::Reasoning(emit));
                    }
                    break;
                }
            }

            if self.trim_post_think_nl {
                let trimmed = self.buf.trim_start_matches(['\r', '\n']);
                if trimmed.is_empty() {
                    self.buf.clear();
                    break;
                }
                if trimmed.len() != self.buf.len() {
                    self.buf = trimmed.to_string();
                }
                self.trim_post_think_nl = false;
            }

            if self.in_tool_call {
                if let Some(end_pos) = find_ascii_ci(&self.buf, self.tc_end_tag) {
                    let block_end = end_pos + self.tc_end_tag.len();
                    let block = self.buf[..block_end].to_string();
                    self.buf = self.buf[block_end..].to_string();
                    self.in_tool_call = false;

                    let inner = if self.tc_end_tag == "</tool_call>" {
                        &block["<tool_call>".len()..block.len() - "</tool_call>".len()]
                    } else {
                        &block
                    };
                    if let Some(tc) = parse_single_tool_block(inner) {
                        self.emitted_tool_calls += 1;
                        events.push(ParsedDelta::ToolCall(tc));
                    } else {
                        self.emitted_content = true;
                        events.push(ParsedDelta::Content(block));
                    }
                    continue;
                } else {
                    break;
                }
            }

            // Look for earliest opening/orphan tag: <think>, </think>, or (if tools) <tool_call> / <function=
            let idx_think = find_ascii_ci(&self.buf, "<think>");
            let idx_close_think = find_ascii_ci(&self.buf, "</think>");
            let idx_tc = if self.parse_tools {
                find_ascii_ci(&self.buf, "<tool_call>")
            } else {
                None
            };
            let idx_fn = if self.parse_tools {
                find_ascii_ci(&self.buf, "<function=")
            } else {
                None
            };

            let earliest = [
                idx_think.map(|p| (p, 0u8)),
                idx_close_think.map(|p| (p, 3u8)),
                idx_tc.map(|p| (p, 1u8)),
                idx_fn.map(|p| (p, 2u8)),
            ]
            .into_iter()
            .flatten()
            .min_by_key(|&(pos, _)| pos);

            if let Some((pos, kind)) = earliest {
                let prefix = self.buf[..pos].to_string();
                if !prefix.is_empty() && (self.emitted_content || !prefix.trim().is_empty()) {
                    self.emitted_content = true;
                    events.push(ParsedDelta::Content(prefix));
                }
                match kind {
                    0 => {
                        self.buf = self.buf[pos + "<think>".len()..].to_string();
                        self.in_think = true;
                    }
                    3 => {
                        self.buf = self.buf[pos + "</think>".len()..].to_string();
                        if !self.emitted_content {
                            self.trim_post_think_nl = true;
                        }
                    }
                    1 => {
                        self.buf = self.buf[pos..].to_string();
                        self.in_tool_call = true;
                        self.tc_end_tag = "</tool_call>";
                    }
                    _ => {
                        self.buf = self.buf[pos..].to_string();
                        self.in_tool_call = true;
                        self.tc_end_tag = "</function>";
                    }
                }
                continue;
            }

            // Hold back `[tool_name]\n{json}\n</tool_call>` when `parse_tools` is active
            if self.parse_tools {
                if let Some(br_pos) = self.buf.find('[') {
                    let after_br = &self.buf[br_pos + 1..];
                    let looks_like_tc = match after_br.find(']') {
                        None => after_br.len() <= 64
                            && after_br
                                .bytes()
                                .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.'),
                        Some(cb) => {
                            let fname = after_br[..cb].trim();
                            let valid_name = !fname.is_empty()
                                && fname
                                    .bytes()
                                    .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'.');
                            let tail = after_br[cb + 1..].trim_start();
                            valid_name && (tail.is_empty() || tail.starts_with('{'))
                        }
                    };
                    if looks_like_tc && (self.buf.len() - br_pos) < 4096 {
                        if br_pos > 0 {
                            let safe = self.buf[..br_pos].to_string();
                            if self.emitted_content || !safe.trim().is_empty() {
                                self.emitted_content = true;
                                events.push(ParsedDelta::Content(safe));
                            }
                            self.buf = self.buf[br_pos..].to_string();
                        }
                        if let Some(end_pos) = find_ascii_ci(&self.buf, "</tool_call>") {
                            let cand = self.buf[..end_pos].to_string();
                            let rest = self.buf[end_pos + "</tool_call>".len()..].to_string();
                            if let Some(tc) = parse_single_tool_block(&cand) {
                                self.buf = rest;
                                self.emitted_tool_calls += 1;
                                events.push(ParsedDelta::ToolCall(tc));
                                continue;
                            }
                        }
                        break;
                    }
                }
            }

            // Hold back up to OPEN_GUARD bytes if a partial '<...' tag might be starting.
            if self.buf.contains('<') {
                let split = Self::safe_split_before(&self.buf, Self::OPEN_GUARD);
                if split > 0 {
                    let safe = self.buf[..split].to_string();
                    if self.emitted_content || !safe.trim().is_empty() || self.buf.len() > 32 {
                        self.emitted_content = true;
                        self.buf = self.buf[split..].to_string();
                        events.push(ParsedDelta::Content(safe));
                    }
                }
                break;
            }

            // No '<' present in buffer -> safe to flush immediately with zero latency!
            let flush = std::mem::take(&mut self.buf);
            if !flush.is_empty() {
                if self.emitted_content || !flush.trim().is_empty() || !self.parse_tools {
                    self.emitted_content = true;
                    events.push(ParsedDelta::Content(flush));
                } else {
                    // Hold tiny leading whitespace if tools are active
                    self.buf = flush;
                }
            }
            break;
        }

        events
    }

    pub fn finalize(&mut self) -> Vec<ParsedDelta> {
        let mut events = Vec::new();
        if self.buf.is_empty() {
            return events;
        }
        let rem = std::mem::take(&mut self.buf);
        if self.in_think {
            if !rem.is_empty() {
                events.push(ParsedDelta::Reasoning(rem));
            }
            return events;
        }
        let rem = if find_ascii_ci(&rem, "</think>").is_some() {
            let mut stripped = String::with_capacity(rem.len());
            let mut cur = rem.as_str();
            while let Some(pos) = find_ascii_ci(cur, "</think>") {
                stripped.push_str(&cur[..pos]);
                cur = &cur[pos + "</think>".len()..];
            }
            stripped.push_str(cur);
            if !self.emitted_content {
                stripped.trim_start_matches(['\r', '\n']).to_string()
            } else {
                stripped
            }
        } else {
            rem
        };
        if self.parse_tools {
            let (cleaned, _r, calls) = extract_reasoning_and_tool_calls(&rem, true);
            if !calls.is_empty() {
                if !cleaned.is_empty() {
                    self.emitted_content = true;
                    events.push(ParsedDelta::Content(cleaned));
                }
                for tc in calls {
                    self.emitted_tool_calls += 1;
                    events.push(ParsedDelta::ToolCall(tc));
                }
                return events;
            }
            if self.emitted_tool_calls > 0 && rem.trim().is_empty() {
                return events;
            }
        }
        if !rem.is_empty() {
            self.emitted_content = true;
            events.push(ParsedDelta::Content(rem));
        }
        events
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extracts_think_and_json_tool_calls_non_streaming() {
        let raw = "<think>step 1\nstep 2</think>\nCalling tool.<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"SF\"}}</tool_call>";
        let (content, reasoning, calls) = extract_reasoning_and_tool_calls(raw, true);
        assert_eq!(reasoning, "step 1\nstep 2");
        assert_eq!(content, "Calling tool.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "get_weather");
        assert_eq!(calls[0].function.arguments, "{\"city\":\"SF\"}");
    }

    #[test]
    fn extracts_prompt_opened_think_and_xml_tool_call() {
        let raw = "checking carefully</think>\n<tool_call><function=search><parameter=q>aither</parameter></function></tool_call>";
        let (content, reasoning, calls) = extract_reasoning_and_tool_calls(raw, true);
        assert_eq!(reasoning, "checking carefully");
        assert_eq!(content, "");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "search");
        assert_eq!(calls[0].function.arguments, "{\"q\":\"aither\"}");
    }

    #[test]
    fn streaming_parser_splits_tags_across_tiny_chunks() {
        let mut p = StreamDeltaParser::new(true, true);
        let input = "plan A</th" .to_string() + "ink>\nHello <tool_" + "call>{\"name\":\"ping\",\"arguments\":{}}</tool_call>";
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in input.chars() {
            for ev in p.feed(&ch.to_string()) {
                match ev {
                    ParsedDelta::Reasoning(s) => reasoning.push_str(&s),
                    ParsedDelta::Content(s) => content.push_str(&s),
                    ParsedDelta::ToolCall(tc) => calls.push(tc),
                }
            }
        }
        for ev in p.finalize() {
            match ev {
                ParsedDelta::Reasoning(s) => reasoning.push_str(&s),
                ParsedDelta::Content(s) => content.push_str(&s),
                ParsedDelta::ToolCall(tc) => calls.push(tc),
            }
        }
        assert_eq!(reasoning, "plan A");
        assert_eq!(content, "Hello ");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "ping");
    }

    #[test]
    fn extracts_bracketed_tool_call_with_missing_open_tag() {
        let raw = "I'll look into that now.\n\n[transfer_to_identity]\n{\"next_intent\": \"billing\"}\n</tool_call>";
        let (content, reasoning, calls) = extract_reasoning_and_tool_calls(raw, true);
        assert_eq!(reasoning, "");
        assert_eq!(content, "I'll look into that now.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "transfer_to_identity");
        assert_eq!(calls[0].function.arguments, "{\"next_intent\":\"billing\"}");
    }

    #[test]
    fn streaming_parser_extracts_bracketed_tool_call_cleanly() {
        let mut p = StreamDeltaParser::new(true, false);
        let input = "Sure —\n[transfer_to_identity]\n{\"next_intent\": \"billing\"}\n</tool_call>";
        let mut content = String::new();
        let mut calls = Vec::new();
        for ch in input.chars() {
            for ev in p.feed(&ch.to_string()) {
                match ev {
                    ParsedDelta::Content(s) => content.push_str(&s),
                    ParsedDelta::ToolCall(tc) => calls.push(tc),
                    ParsedDelta::Reasoning(_) => {}
                }
            }
        }
        for ev in p.finalize() {
            match ev {
                ParsedDelta::Content(s) => content.push_str(&s),
                ParsedDelta::ToolCall(tc) => calls.push(tc),
                ParsedDelta::Reasoning(_) => {}
            }
        }
        assert_eq!(content.trim(), "Sure —");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "transfer_to_identity");
        assert_eq!(calls[0].function.arguments, "{\"next_intent\":\"billing\"}");
    }

    #[test]
    fn streaming_parser_strips_orphan_close_think_when_not_in_think() {
        // Case 1: orphan </think> mid-stream across tiny chunks
        let mut p = StreamDeltaParser::new(false, false);
        let input = "2 + 2 is 4.\n</th".to_string() + "ink>\n\n4";
        let mut content = String::new();
        let mut reasoning = String::new();
        for ch in input.chars() {
            for ev in p.feed(&ch.to_string()) {
                match ev {
                    ParsedDelta::Content(s) => content.push_str(&s),
                    ParsedDelta::Reasoning(s) => reasoning.push_str(&s),
                    ParsedDelta::ToolCall(_) => panic!("unexpected tool call"),
                }
            }
        }
        for ev in p.finalize() {
            match ev {
                ParsedDelta::Content(s) => content.push_str(&s),
                ParsedDelta::Reasoning(s) => reasoning.push_str(&s),
                ParsedDelta::ToolCall(_) => panic!("unexpected tool call"),
            }
        }
        assert!(!content.contains("</think>"), "leaked </think> in content: {content:?}");
        assert!(!content.contains("</THINK>"));
        assert_eq!(content, "2 + 2 is 4.\n\n\n4");
        assert!(reasoning.is_empty());

        // Case 2: leading whitespace + orphan </think> + answer -> trims leading post-think newlines
        let mut p2 = StreamDeltaParser::new(false, false);
        let mut content2 = String::new();
        for chunk in ["  </TH", "INK>\n\n4"] {
            for ev in p2.feed(chunk) {
                if let ParsedDelta::Content(s) = ev {
                    content2.push_str(&s);
                }
            }
        }
        for ev in p2.finalize() {
            if let ParsedDelta::Content(s) = ev {
                content2.push_str(&s);
            }
        }
        assert!(!content2.to_ascii_lowercase().contains("</think>"));
        assert_eq!(content2, "4");
    }
}
