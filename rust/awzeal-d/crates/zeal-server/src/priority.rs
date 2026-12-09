//! Request priority parsing with exact `awzeal_plane.py` parity.
//!
//! Resolves urgency across `X-Priority`, `X-Caller-Priority`, `body["priority"]`,
//! and `body["metadata"]["priority"]`. Lowest numeric rank (highest urgency) wins.

use http::HeaderMap;
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const PRIORITY_LABELS: [&str; 6] = [
    "critical",
    "interactive",
    "user",
    "normal",
    "background",
    "batch",
];

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PrioritySpec {
    pub label: String,
    pub rank: u8,
    pub is_interactive: bool,
    pub source: String,
}

impl Default for PrioritySpec {
    fn default() -> Self {
        Self {
            label: "normal".to_string(),
            rank: 3,
            is_interactive: false,
            source: "direct".to_string(),
        }
    }
}

fn lookup_priority_label(raw: &str) -> Option<(&'static str, u8, bool)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "critical" | "realtime" | "p0" | "0" => Some(("critical", 0, true)),
        "interactive" | "high" | "p1" => Some(("interactive", 1, true)),
        "user" => Some(("user", 2, true)),
        "normal" | "default" | "medium" | "p2" => Some(("normal", 3, false)),
        "agent" | "background" | "low" | "p3" => Some(("background", 4, false)),
        "batch" | "bulk" => Some(("batch", 5, false)),
        _ => None,
    }
}

fn lookup_caller_priority(raw: &str) -> Option<(&'static str, u8, bool)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "0" => Some(("critical", 0, true)),
        "1" => Some(("normal", 3, false)),
        "2" => Some(("background", 4, false)),
        other => lookup_priority_label(other),
    }
}

fn sanitize_source(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return "direct".to_string();
    }
    let cleaned: String = trimmed
        .chars()
        .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '.' | ':' | '/' | '-'))
        .take(64)
        .collect();
    if cleaned.is_empty() {
        "direct".to_string()
    } else {
        cleaned
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> &'a str {
    headers
        .get(name)
        .and_then(|v| v.to_str().ok())
        .map(str::trim)
        .unwrap_or("")
}

fn json_priority_str(val: &Value) -> Option<String> {
    match val {
        Value::String(s) => Some(s.trim().to_string()),
        Value::Number(n) => Some(n.to_string()),
        _ => None,
    }
}

pub fn parse_request_priority(headers: &HeaderMap, body: Option<&Value>) -> PrioritySpec {
    let mut best: Option<(&'static str, u8, bool)> = None;
    let mut consider = |cand: Option<(&'static str, u8, bool)>| {
        if let Some(c) = cand {
            match best {
                None => best = Some(c),
                Some(prev) if c.1 < prev.1 => best = Some(c),
                _ => {}
            }
        }
    };

    let xp = header_str(headers, "x-priority");
    if !xp.is_empty() {
        consider(lookup_priority_label(xp));
    }

    let xcp = header_str(headers, "x-caller-priority");
    if !xcp.is_empty() {
        consider(lookup_caller_priority(xcp));
    }

    let mut source = header_str(headers, "x-caller-source").to_string();

    if let Some(Value::Object(map)) = body {
        if let Some(bp) = map.get("priority").and_then(json_priority_str) {
            consider(lookup_priority_label(&bp));
        }
        if let Some(Value::Object(md)) = map.get("metadata") {
            if let Some(mp) = md.get("priority").and_then(json_priority_str) {
                consider(lookup_priority_label(&mp));
            }
            if source.is_empty() {
                if let Some(s) = md.get("source").and_then(Value::as_str) {
                    source = s.to_string();
                }
            }
        }
    }

    let (label, rank, is_interactive) = best.unwrap_or(("normal", 3, false));
    PrioritySpec {
        label: label.to_string(),
        rank,
        is_interactive,
        source: sanitize_source(&source),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderValue;
    use serde_json::json;

    #[test]
    fn defaults_to_normal_non_interactive() {
        let hdrs = HeaderMap::new();
        let p = parse_request_priority(&hdrs, None);
        assert_eq!(p.label, "normal");
        assert_eq!(p.rank, 3);
        assert!(!p.is_interactive);
        assert_eq!(p.source, "direct");
    }

    #[test]
    fn highest_urgency_wins_across_headers_and_body() {
        let mut hdrs = HeaderMap::new();
        hdrs.insert("X-Priority", HeaderValue::from_static("background"));
        hdrs.insert("X-Caller-Priority", HeaderValue::from_static("0"));
        hdrs.insert("X-Caller-Source", HeaderValue::from_static("veil/ui?foo=bar"));
        let body = json!({"priority": "interactive"});
        let p = parse_request_priority(&hdrs, Some(&body));
        assert_eq!(p.label, "critical");
        assert_eq!(p.rank, 0);
        assert!(p.is_interactive);
        assert_eq!(p.source, "veil/uifoobar");
    }

    #[test]
    fn body_numeric_zero_and_metadata_priority() {
        let hdrs = HeaderMap::new();
        let b1 = json!({"priority": 0});
        let p1 = parse_request_priority(&hdrs, Some(&b1));
        assert_eq!(p1.label, "critical");
        assert!(p1.is_interactive);

        let b2 = json!({"metadata": {"priority": "background", "source": "swarm-worker"}});
        let p2 = parse_request_priority(&hdrs, Some(&b2));
        assert_eq!(p2.label, "background");
        assert_eq!(p2.rank, 4);
        assert!(!p2.is_interactive);
        assert_eq!(p2.source, "swarm-worker");
    }
}
