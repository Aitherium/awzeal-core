//! Inference-plane Flux SSE event bus (strict zero-content metadata schema),
//! rolling TTFT/decode-TPS tracker, and lightweight Plane 1 token usage ledger.
//!
//! Hard TCB Boundary: NEVER records or emits prompt text, response text, tool arguments,
//! or sensitive payloads. Only numeric telemetry and allowlisted identifiers are retained.

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use std::collections::VecDeque;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::broadcast;

const FLUX_VALID_EVENTS: &[&str] = &[
    "request_start",
    "slot_acquired",
    "first_token",
    "tool_call",
    "bg_preempted",
    "slot_reaped",
    "request_done",
];

const FLUX_ALLOWED_FIELDS: &[&str] = &[
    "req_id",
    "priority",
    "slot_id",
    "ttft_ms",
    "decode_tps",
    "model",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "finish_reason",
    "tool_name",
    "tool_index",
    "tool_count",
    "wait_ms",
    "reason",
    "source",
    "paused_bg",
    "age_s",
    "spec_accepted",
    "spec_drafted",
    "cancelled",
];

const FLUX_STR_CLAMP_FIELDS: &[&str] = &[
    "source",
    "tool_name",
    "model",
    "priority",
    "reason",
    "finish_reason",
    "req_id",
];

fn now_unix_s() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| (d.as_secs_f64() * 1000.0).round() / 1000.0)
        .unwrap_or(0.0)
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FluxEvent {
    pub seq: u64,
    pub event: String,
    pub ts: f64,
    pub payload: Value,
}

impl FluxEvent {
    pub fn to_sse_frame(&self) -> String {
        let data = serde_json::to_string(&self.payload).unwrap_or_else(|_| "{}".to_string());
        format!("id: {}\nevent: {}\ndata: {}\n\n", self.seq, self.event, data)
    }
}

struct FluxInner {
    ring: VecDeque<FluxEvent>,
    maxlen: usize,
    seq: u64,
}

pub struct FluxEventBus {
    inner: Mutex<FluxInner>,
    tx: broadcast::Sender<FluxEvent>,
}

impl FluxEventBus {
    pub fn new(maxlen: usize) -> Self {
        let cap = maxlen.max(1);
        let (tx, _) = broadcast::channel(256);
        Self {
            inner: Mutex::new(FluxInner {
                ring: VecDeque::with_capacity(cap),
                maxlen: cap,
                seq: 0,
            }),
            tx,
        }
    }

    /// Emit a strictly allowlisted metadata-only Flux event.
    pub fn emit(&self, event_type: &str, fields: &[(&str, Value)]) -> FluxEvent {
        let ev_name = if FLUX_VALID_EVENTS.contains(&event_type) {
            event_type
        } else {
            "request_done"
        };
        let ts = now_unix_s();
        let mut obj = Map::new();
        obj.insert("event".into(), Value::String(ev_name.to_string()));
        obj.insert("ts".into(), json!(ts));

        for (k, v) in fields {
            if !FLUX_ALLOWED_FIELDS.contains(k) || v.is_null() {
                continue;
            }
            let cleaned = if FLUX_STR_CLAMP_FIELDS.contains(k) {
                match v {
                    Value::String(s) => Value::String(s.chars().take(96).collect()),
                    other => Value::String(other.to_string().chars().take(96).collect()),
                }
            } else {
                v.clone()
            };
            obj.insert((*k).to_string(), cleaned);
        }

        let ev = {
            let mut inner = self.inner.lock();
            inner.seq += 1;
            let seq = inner.seq;
            obj.insert("seq".into(), json!(seq));
            let ev = FluxEvent {
                seq,
                event: ev_name.to_string(),
                ts,
                payload: Value::Object(obj),
            };
            if inner.ring.len() >= inner.maxlen {
                inner.ring.pop_front();
            }
            inner.ring.push_back(ev.clone());
            ev
        };

        let _ = self.tx.send(ev.clone());
        ev
    }

    pub fn subscribe(
        &self,
        replay: usize,
        last_event_id: Option<u64>,
    ) -> (Vec<FluxEvent>, broadcast::Receiver<FluxEvent>) {
        // Subscribe BEFORE reading the ring so no event is missed between replay and live stream.
        let rx = self.tx.subscribe();
        let inner = self.inner.lock();
        let items: Vec<FluxEvent> = if let Some(last_id) = last_event_id {
            inner
                .ring
                .iter()
                .filter(|ev| ev.seq > last_id)
                .cloned()
                .collect()
        } else if replay == 0 {
            Vec::new()
        } else {
            let len = inner.ring.len();
            let skip = len.saturating_sub(replay);
            inner.ring.iter().skip(skip).cloned().collect()
        };
        (items, rx)
    }

    pub fn subscriber_count(&self) -> usize {
        self.tx.receiver_count()
    }

    pub fn recent(&self, limit: usize) -> Vec<FluxEvent> {
        let inner = self.inner.lock();
        let skip = inner.ring.len().saturating_sub(limit);
        inner.ring.iter().skip(skip).cloned().collect()
    }
}

/// Rolling TTFT (ms) and decode TPS tracker (all requests + batch=1 isolated).
pub struct RollingPerfTracker {
    maxlen: usize,
    inner: Mutex<PerfInner>,
}

struct PerfInner {
    all_ttft: VecDeque<f64>,
    all_tps: VecDeque<f64>,
    b1_ttft: VecDeque<f64>,
    b1_tps: VecDeque<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PerfStatsBucket {
    pub samples: usize,
    pub last: Option<f64>,
    pub p50: Option<f64>,
    pub p95: Option<f64>,
    pub mean: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PerfGroup {
    pub ttft_ms: PerfStatsBucket,
    pub decode_tps: PerfStatsBucket,
}

#[derive(Debug, Clone, Serialize)]
pub struct PerfSnapshot {
    pub batch1: PerfGroup,
    pub all: PerfGroup,
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn compute_bucket(dq: &VecDeque<f64>) -> PerfStatsBucket {
    if dq.is_empty() {
        return PerfStatsBucket {
            samples: 0,
            last: None,
            p50: None,
            p95: None,
            mean: None,
        };
    }
    let last = *dq.back().unwrap_or(&0.0);
    let mut vals: Vec<f64> = dq.iter().copied().collect();
    vals.sort_by(|a, b| a.total_cmp(b));
    let n = vals.len();
    let p50 = vals[n / 2];
    let p95_idx = ((0.95 * (n.saturating_sub(1) as f64)) as usize).min(n - 1);
    let p95 = vals[p95_idx];
    let mean = vals.iter().sum::<f64>() / (n as f64);
    PerfStatsBucket {
        samples: n,
        last: Some(round2(last)),
        p50: Some(round2(p50)),
        p95: Some(round2(p95)),
        mean: Some(round2(mean)),
    }
}

impl RollingPerfTracker {
    pub fn new(maxlen: usize) -> Self {
        let cap = maxlen.max(1);
        Self {
            maxlen: cap,
            inner: Mutex::new(PerfInner {
                all_ttft: VecDeque::with_capacity(cap),
                all_tps: VecDeque::with_capacity(cap),
                b1_ttft: VecDeque::with_capacity(cap),
                b1_tps: VecDeque::with_capacity(cap),
            }),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(&self, ttft_ms: Option<f64>, decode_tps: Option<f64>, is_batch1: bool) {
        let mut inner = self.inner.lock();
        if let Some(t) = ttft_ms {
            if t.is_finite() && t >= 0.0 {
                if inner.all_ttft.len() >= self.maxlen {
                    inner.all_ttft.pop_front();
                }
                inner.all_ttft.push_back(t);
                if is_batch1 {
                    if inner.b1_ttft.len() >= self.maxlen {
                        inner.b1_ttft.pop_front();
                    }
                    inner.b1_ttft.push_back(t);
                }
            }
        }
        if let Some(tps) = decode_tps {
            if tps.is_finite() && tps > 0.0 {
                if inner.all_tps.len() >= self.maxlen {
                    inner.all_tps.pop_front();
                }
                inner.all_tps.push_back(tps);
                if is_batch1 {
                    if inner.b1_tps.len() >= self.maxlen {
                        inner.b1_tps.pop_front();
                    }
                    inner.b1_tps.push_back(tps);
                }
            }
        }
    }

    pub fn snapshot(&self) -> PerfSnapshot {
        let inner = self.inner.lock();
        PerfSnapshot {
            batch1: PerfGroup {
                ttft_ms: compute_bucket(&inner.b1_ttft),
                decode_tps: compute_bucket(&inner.b1_tps),
            },
            all: PerfGroup {
                ttft_ms: compute_bucket(&inner.all_ttft),
                decode_tps: compute_bucket(&inner.all_tps),
            },
        }
    }
}

/// In-memory rolling usage ledger for `/v1/usage` (Plane 1 token counters only, zero DB).
pub struct UsageLedger {
    model_id: String,
    engine_name: String,
    n_slots: usize,
    rows: Mutex<VecDeque<UsageRow>>,
}

#[derive(Clone)]
struct UsageRow {
    ts: f64,
    prompt_tokens: u64,
    cached_tokens: u64,
    output_tokens: u64,
    _prefill_ms: f64,
    _decode_ms: f64,
    decode_tps: f64,
    batch1_tps: Option<f64>,
}

impl UsageLedger {
    const RETAIN_S: f64 = 168.0 * 3600.0;

    pub fn new(model_id: String, engine_name: String, n_slots: usize) -> Self {
        Self {
            model_id,
            engine_name,
            n_slots: n_slots.max(1),
            rows: Mutex::new(VecDeque::new()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        prompt_tokens: u64,
        cached_tokens: u64,
        output_tokens: u64,
        prefill_ms: f64,
        decode_ms: f64,
        decode_tps: f64,
        batch1_tps: Option<f64>,
    ) {
        let now = now_unix_s();
        let row = UsageRow {
            ts: now,
            prompt_tokens,
            cached_tokens: cached_tokens.min(prompt_tokens),
            output_tokens,
            _prefill_ms: prefill_ms.max(0.0),
            _decode_ms: decode_ms.max(0.0),
            decode_tps: decode_tps.max(0.0),
            batch1_tps,
        };
        let mut rows = self.rows.lock();
        rows.push_back(row);
        let cutoff = now - Self::RETAIN_S;
        while let Some(front) = rows.front() {
            if front.ts < cutoff {
                rows.pop_front();
            } else {
                break;
            }
        }
    }

    pub fn summary(&self, hours: f64, last_single_tps: f64, prefill_tps: f64) -> Value {
        let h = hours.clamp(0.1, 168.0);
        let now = now_unix_s();
        let cutoff = now - h * 3600.0;
        let rows = self.rows.lock();

        let mut reqs = 0u64;
        let mut pt = 0u64;
        let mut ct = 0u64;
        let mut ot = 0u64;
        let mut first_ts: Option<f64> = None;
        let mut b1_samples: Vec<f64> = Vec::new();
        let mut dtps_samples: Vec<f64> = Vec::new();

        for r in rows.iter() {
            if r.ts < cutoff {
                continue;
            }
            reqs += 1;
            pt += r.prompt_tokens;
            ct += r.cached_tokens;
            ot += r.output_tokens;
            if first_ts.is_none() || Some(r.ts) < first_ts {
                first_ts = Some(r.ts);
            }
            if r.output_tokens >= 8 && r.decode_tps > 0.0 {
                dtps_samples.push(r.decode_tps);
            }
            if r.output_tokens >= 8 {
                if let Some(b1) = r.batch1_tps {
                    if b1 > 0.0 {
                        b1_samples.push(b1);
                    }
                }
            }
        }

        let unc = pt.saturating_sub(ct);
        let tot = pt + ot;
        let cached_pct = if pt > 0 {
            round2(100.0 * (ct as f64) / (pt as f64))
        } else {
            0.0
        };
        let obs_s = if reqs > 0 {
            (now - first_ts.unwrap_or(now)).clamp(1.0, h * 3600.0)
        } else {
            0.0
        };

        b1_samples.sort_by(|a, b| a.total_cmp(b));
        dtps_samples.sort_by(|a, b| a.total_cmp(b));
        let b1_decode_tps = if !b1_samples.is_empty() {
            b1_samples[b1_samples.len() / 2]
        } else if last_single_tps > 0.0 {
            last_single_tps
        } else if !dtps_samples.is_empty() {
            dtps_samples[dtps_samples.len() / 2]
        } else {
            0.0
        };

        json!({
            "ok": true,
            "window_hours": round2(h),
            "observed_hours": (obs_s / 3600.0 * 1000.0).round() / 1000.0,
            "engine": self.engine_name,
            "model": self.model_id,
            "n_slots": self.n_slots,
            "requests": reqs,
            "prompt_tokens": pt,
            "cached_tokens": ct,
            "cached_pct": cached_pct,
            "uncached_prompt_tokens": unc,
            "output_tokens": ot,
            "total_tokens": tot,
            "batch1_decode_tps": round2(b1_decode_tps),
            "prefill_tps": round2(prefill_tps),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flux_strips_disallowed_content_fields_and_replays() {
        let bus = FluxEventBus::new(4);
        let ev1 = bus.emit(
            "request_start",
            &[
                ("req_id", json!("abc")),
                ("priority", json!("interactive")),
                ("prompt", json!("SENSITIVE PROMPT MUST BE DROPPED")),
                ("tool_arguments", json!("SENSITIVE ARGS")),
            ],
        );
        assert_eq!(ev1.seq, 1);
        assert!(ev1.payload.get("prompt").is_none());
        assert!(ev1.payload.get("tool_arguments").is_none());
        assert_eq!(ev1.payload["priority"], "interactive");

        bus.emit("request_done", &[("req_id", json!("abc")), ("completion_tokens", json!(12))]);
        let (replayed, _rx) = bus.subscribe(64, Some(1));
        assert_eq!(replayed.len(), 1);
        assert_eq!(replayed[0].seq, 2);
        assert_eq!(replayed[0].event, "request_done");
    }

    #[test]
    fn rolling_perf_tracks_batch1_separately() {
        let p = RollingPerfTracker::new(16);
        p.record(Some(10.0), Some(150.0), true);
        p.record(Some(40.0), Some(80.0), false);
        let snap = p.snapshot();
        assert_eq!(snap.batch1.ttft_ms.samples, 1);
        assert_eq!(snap.batch1.decode_tps.p50, Some(150.0));
        assert_eq!(snap.all.ttft_ms.samples, 2);
    }
}
