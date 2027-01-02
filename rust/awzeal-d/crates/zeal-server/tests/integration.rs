//! End-to-end HTTP/SSE/scheduler integration tests using `--mock-engine` on ephemeral ports.

use bytes::Bytes;
use http::{Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use zeal_server::backend::{MockBackend, MockTokenizer};
use zeal_server::config::{KvQuant, PkvConfig, SpecConfig};
use zeal_server::http::{AppState, ServerHandle, spawn_http_server};
use zeal_server::loop_steer::LoopSteerConfig;
use zeal_server::nvml::NvmlReader;
use zeal_server::scheduler::{ContinuousBatchScheduler, SchedulerConfig};

async fn start_mock_server(
    n_slots: usize,
    interactive_slots: usize,
    prefill_chunk: usize,
    prefill_chunk_busy: usize,
    step_delay_ms: u64,
    prefill_delay_ms: u64,
) -> (SocketAddr, Arc<ContinuousBatchScheduler>, ServerHandle) {
    let backend = MockBackend::new(
        n_slots,
        16384,
        512,
        KvQuant::Tq2,
        step_delay_ms,
        prefill_delay_ms,
        true,
    );
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![
            "aitherzeal-35b-v2".to_string(),
            "aither-zeal-35b".to_string(),
        ],
        prefill_chunk,
        prefill_chunk_busy,
        interactive_slots,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: false,
            drafter: "sam".to_string(),
            k: 4,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: true,
            max_entries: 4,
            min_tokens: 128,
        },
        loop_steer: LoopSteerConfig::default(),
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml: Arc::new(NvmlReader::disabled()),
            worldmodel: None,
            stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state)
        .await
        .expect("bind ephemeral port");
    let addr = srv.local_addr;
    (addr, sched, srv)
}

async fn http_get_json(addr: SocketAddr, path: &str) -> (StatusCode, Value) {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let uri = format!("http://{addr}{path}");
    let resp = client.get(uri.parse().unwrap()).await.expect("GET failed");
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&body).expect("valid JSON");
    (status, val)
}

async fn http_post_raw(
    addr: SocketAddr,
    path: &str,
    headers: &[(&str, &str)],
    payload: &Value,
) -> (StatusCode, Bytes) {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let uri = format!("http://{addr}{path}");
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json");
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let req = builder
        .body(Full::new(Bytes::from(serde_json::to_vec(payload).unwrap())))
        .unwrap();
    let resp = client.request(req).await.expect("POST failed");
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, body)
}

#[tokio::test]
async fn endpoints_and_blocking_chat_with_reasoning_and_tools() {
    let (addr, sched, srv) = start_mock_server(4, 1, 128, 32, 1, 1).await;

    // 1. /health, /v1/models, /props, /slots, /v1/plane/status
    let (st, health) = http_get_json(addr, "/health").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(health["status"], "ok");
    assert_eq!(health["model"], "aitherzeal-35b");
    assert_eq!(health["n_slots"], 4);
    assert_eq!(health["ple_io"]["mode"], "mock");

    let (st, models) = http_get_json(addr, "/v1/models").await;
    assert_eq!(st, StatusCode::OK);
    let ids: Vec<&str> = models["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, vec!["aitherzeal-35b", "aitherzeal-35b-v2", "aither-zeal-35b"]);

    let (st, props) = http_get_json(addr, "/props").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(props["total_slots"], 4);
    assert_eq!(props["model_alias"], "aitherzeal-35b");

    let (st, slots) = http_get_json(addr, "/slots").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(slots.as_array().unwrap().len(), 4);

    let (st, plane) = http_get_json(addr, "/v1/plane/status").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(plane["plane"], "plane1-inference");
    assert_eq!(plane["slots"]["total"], 4);

    // 2. Blocking completion with enable_thinking=true -> reasoning_content + content
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "max_tokens": 256
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    let msg = &resp["choices"][0]["message"];
    assert!(msg["reasoning_content"].as_str().unwrap().contains("Aither"));
    assert!(msg["content"].as_str().unwrap().contains("Hello from awzeal-d"));
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");

    // 3. Blocking completion with tools -> tool_calls + finish_reason="tool_calls"
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "check status"}],
            "tools": [{"type": "function", "function": {"name": "get_status", "parameters": {}}}],
            "max_tokens": 256
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(resp["choices"][0]["finish_reason"], "tool_calls");
    let tcs = resp["choices"][0]["message"]["tool_calls"].as_array().unwrap();
    assert_eq!(tcs.len(), 1);
    assert_eq!(tcs[0]["function"]["name"], "get_status");

    // 4. Vision input without mmproj fails closed with 400 vision_unavailable
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "describe"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let err: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(err["error"]["code"], "vision_unavailable");

    // 5. /v1/usage reflects served requests
    let (st, usage) = http_get_json(addr, "/v1/usage?hours=1").await;
    assert_eq!(st, StatusCode::OK);
    assert!(usage["requests"].as_u64().unwrap() >= 2);

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn sse_streaming_emits_reasoning_content_and_tool_calls_cleanly() {
    let (addr, sched, srv) = start_mock_server(4, 1, 128, 32, 1, 1).await;

    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[("X-Priority", "interactive")],
        &json!({
            "model": "aitherzeal-35b",
            "stream": true,
            "messages": [{"role": "user", "content": "[THINK] call tool"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "tools": [{"type": "function", "function": {"name": "get_status", "parameters": {}}}],
            "max_tokens": 256
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let body_str = String::from_utf8(raw.to_vec()).unwrap();
    assert!(body_str.contains("data: [DONE]\n\n"), "missing SSE [DONE] trailer");

    let mut reasoning = String::new();
    let mut content = String::new();
    let mut tool_names = Vec::new();
    let mut final_finish = String::new();
    let mut saw_usage = false;

    for frame in body_str.split("\n\n") {
        let Some(data) = frame.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let obj: Value = serde_json::from_str(data).expect("valid SSE JSON chunk");
        assert_eq!(obj["object"], "chat.completion.chunk");
        let choice = &obj["choices"][0];
        let delta = &choice["delta"];
        if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
            reasoning.push_str(r);
        }
        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            content.push_str(c);
        }
        if let Some(tcs) = delta.get("tool_calls").and_then(Value::as_array) {
            for tc in tcs {
                tool_names.push(tc["function"]["name"].as_str().unwrap().to_string());
            }
        }
        if let Some(fr) = choice.get("finish_reason").and_then(Value::as_str) {
            final_finish = fr.to_string();
        }
        if obj.get("usage").is_some() {
            saw_usage = true;
        }
    }

    assert!(reasoning.contains("Inspecting requested tool"), "got reasoning={reasoning:?}");
    assert!(!content.contains("<tool_call>"), "leaked raw tag into content={content:?}");
    assert!(!content.contains("</think>"), "leaked closing think tag into content={content:?}");
    assert_eq!(tool_names, vec!["get_status"]);
    assert_eq!(final_finish, "tool_calls");
    assert!(saw_usage);

    // Verify /v1/plane/flux replays metadata-only events without leaking prompt content
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let resp = client
        .get(format!("http://{addr}/v1/plane/flux?once=1&replay=32").parse().unwrap())
        .await
        .unwrap();
    assert_eq!(resp.status(), StatusCode::OK);
    let flux_str = String::from_utf8(resp.into_body().collect().await.unwrap().to_bytes().to_vec()).unwrap();
    assert!(flux_str.contains("event: request_start"));
    assert!(flux_str.contains("event: request_done"));
    assert!(!flux_str.contains("[THINK] call tool"), "flux MUST NEVER leak prompt content");

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn interactive_slot_reservation_and_prefill_preemption() {
    // 3 slots total: 2 general + 1 reserved interactive; slow prefill chunks so background occupies both general slots
    let (addr, sched, srv) = start_mock_server(3, 1, 64, 16, 4, 18).await;

    let long_prompt = format!("[LONG_STREAM] {}", "background-work-item ".repeat(40));

    // Fire 3 background requests: 2 enter general slots, 3rd MUST queue because slot 2 is reserved for interactive!
    let mut bg_tasks = Vec::new();
    for i in 0..3 {
        let p = format!("bg-{i} {long_prompt}");
        bg_tasks.push(tokio::spawn(async move {
            let t0 = Instant::now();
            let (st, _raw) = http_post_raw(
                addr,
                "/v1/chat/completions",
                &[("X-Priority", "background")],
                &json!({
                    "model": "aitherzeal-35b",
                    "messages": [{"role": "user", "content": p}],
                    "max_tokens": 48
                }),
            )
            .await;
            assert_eq!(st, StatusCode::OK);
            (i, Instant::now(), t0.elapsed())
        }));
    }

    // Give background requests enough time to occupy both general slots and queue the 3rd
    tokio::time::sleep(Duration::from_millis(45)).await;

    // Confirm slot reservation invariant: pending_background >= 1 while 1 slot stays reserved!
    let snap_mid = sched.snapshot();
    assert!(
        snap_mid.pending_background >= 1,
        "expected 3rd bg request queued due to reserved interactive slot, got pending_bg={}",
        snap_mid.pending_background
    );
    let active_bg = snap_mid
        .slots
        .iter()
        .filter(|s| s.is_processing && !s.is_interactive)
        .count();
    assert!(active_bg <= 2, "background must never exceed general_slots=2, got {active_bg}");

    // Now send an interactive request — it MUST take the reserved slot and preempt background prefill!
    let t_inter_start = Instant::now();
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[("X-Caller-Priority", "0")],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "urgent interactive ping"}],
            "max_tokens": 16
        }),
    )
    .await;
    let t_inter_done = Instant::now();
    let inter_dur = t_inter_start.elapsed();
    assert_eq!(st, StatusCode::OK);
    let inter_resp: Value = serde_json::from_slice(&raw).unwrap();
    assert!(!inter_resp["choices"][0]["message"]["content"].as_str().unwrap().is_empty());

    let mut bg_finish_times = Vec::new();
    for h in bg_tasks {
        let (_i, fin, _dur) = h.await.unwrap();
        bg_finish_times.push(fin);
    }

    // Interactive request MUST finish well before the last (queued) background request!
    let last_bg_done = bg_finish_times.into_iter().max().unwrap();
    assert!(
        t_inter_done < last_bg_done,
        "interactive ({inter_dur:?}) should beat queued background request"
    );

    let snap_end = sched.snapshot();
    assert!(
        snap_end.stats.preempted_bg_prefills > 0,
        "expected background prefill preemption counter > 0, got {}",
        snap_end.stats.preempted_bg_prefills
    );

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn client_disconnect_cancels_stream_and_frees_slot() {
    let (addr, sched, srv) = start_mock_server(2, 1, 64, 32, 20, 10).await;

    // Open raw TCP connection for SSE stream so we can drop it mid-generation
    let mut stream = TcpStream::connect(addr).await.expect("connect");
    let body = serde_json::to_string(&json!({
        "model": "aitherzeal-35b",
        "stream": true,
        "messages": [{"role": "user", "content": "[LONG_STREAM] keep generating"}],
        "max_tokens": 200
    }))
    .unwrap();
    let raw_req = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
        body.len(),
        body
    );
    stream.write_all(raw_req.as_bytes()).await.unwrap();

    // Read until we receive HTTP 200 + first SSE data chunk
    let mut buf = vec![0u8; 2048];
    let mut acc = String::new();
    let deadline = Instant::now() + Duration::from_secs(3);
    while Instant::now() < deadline {
        let n = tokio::time::timeout(Duration::from_millis(500), stream.read(&mut buf))
            .await
            .expect("read timeout")
            .expect("read err");
        if n == 0 {
            break;
        }
        acc.push_str(&String::from_utf8_lossy(&buf[..n]));
        if acc.contains("data: {") {
            break;
        }
    }
    assert!(acc.contains("200 OK"), "expected 200 OK header, got: {acc}");
    assert!(acc.contains("data: {"), "expected at least one SSE chunk before disconnect");

    // Abruptly disconnect TCP client mid-stream!
    drop(stream);

    // Wait briefly for scheduler to detect drop/cancellation and release the slot
    let mut freed = false;
    for _ in 0..40 {
        tokio::time::sleep(Duration::from_millis(25)).await;
        let snap = sched.snapshot();
        let active = snap.slots.iter().filter(|s| s.is_processing).count();
        let cancelled = snap.stats.cancelled_decode + snap.stats.cancelled_prefill;
        if active == 0 && cancelled >= 1 {
            freed = true;
            break;
        }
    }
    let snap = sched.snapshot();
    assert!(
        freed,
        "slot should be cancelled and freed promptly after client disconnect; active={}, cancelled_decode={}, cancelled_prefill={}",
        snap.slots.iter().filter(|s| s.is_processing).count(),
        snap.stats.cancelled_decode,
        snap.stats.cancelled_prefill
    );

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn prefix_kv_cache_hits_on_shared_prompt_prefix() {
    let (addr, sched, srv) = start_mock_server(4, 1, 128, 32, 1, 1).await;

    let shared_prefix = "AitherOS sovereign architecture system instructions. ".repeat(8);
    let p1 = format!("{shared_prefix} Question A?");
    let p2 = format!("{shared_prefix} Question B?");

    let (st1, raw1) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": p1}],
            "max_tokens": 16
        }),
    )
    .await;
    assert_eq!(st1, StatusCode::OK);
    let r1: Value = serde_json::from_slice(&raw1).unwrap();
    assert_eq!(r1["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    let (st2, raw2) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": p2}],
            "max_tokens": 16
        }),
    )
    .await;
    assert_eq!(st2, StatusCode::OK);
    let r2: Value = serde_json::from_slice(&raw2).unwrap();
    let cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
        .as_u64()
        .unwrap();
    assert!(
        cached >= 128,
        "expected prefix KV hit >= 128 cached tokens on shared prefix, got {cached}"
    );
    assert_eq!(r2["timings"]["cache_n"].as_u64().unwrap(), cached);

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn speculative_decoding_emits_verified_bursts_and_reports_stats() {
    let backend = MockBackend::new(2, 16384, 512, KvQuant::Tq2, 1, 1, true);
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 128,
        prefill_chunk_busy: 32,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: true,
            drafter: "ngram".to_string(),
            k: 6,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: true,
            max_entries: 4,
            min_tokens: 128,
        },
        loop_steer: LoopSteerConfig::default(),
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml: Arc::new(NvmlReader::disabled()),
            worldmodel: None,
            stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    // Seed prompt with phrase appearing in mock reply so n-gram drafter triggers spec_step!
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Hello from awzeal-d native Rust engine."}],
            "max_tokens": 128
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(
        resp["choices"][0]["message"]["content"],
        "Hello from awzeal-d native Rust engine."
    );

    let (st, plane) = http_get_json(addr, "/v1/plane/status").await;
    assert_eq!(st, StatusCode::OK);
    let spec = &plane["scheduler"]["speculative"];
    assert_eq!(spec["enabled"], true);
    assert!(
        spec["spec_steps"].as_u64().unwrap() >= 1,
        "expected >=1 speculative verify steps, got {spec}"
    );
    assert!(
        spec["accepted"].as_u64().unwrap() >= 1,
        "expected >=1 accepted draft tokens, got {spec}"
    );

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn lora_adapters_endpoints_and_per_request_validation() {
    let backend = MockBackend::new(2, 16384, 512, KvQuant::Tq2, 1, 1, true).with_lora_adapters(
        vec![zeal_server::backend::LoraAdapterEntry {
            id: 0,
            path: "/models/test-lora.gguf".to_string(),
            name: "test-lora".to_string(),
            tenant_id: None,
            dynamic: false,
            architecture: "qwen4exp".to_string(),
            alpha: 16.0,
            rank: 8,
            n_tensors: 12,
            scale: 0.0,
            sha256: None,
        }],
    );
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 128,
        prefill_chunk_busy: 32,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig::from_env(),
        pkv: PkvConfig::from_env(),
        loop_steer: LoopSteerConfig::default(),
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let nvml = Arc::new(NvmlReader::start(0, 1.0, false, false));
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml,
            worldmodel: None,
            stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    // 1. GET /props advertises lora_supported + lora_keyed prefix_kv_cache
    let (st, props) = http_get_json(addr, "/props").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(props["lora_supported"], true);
    assert_eq!(props["prefix_kv_cache"], "lora_keyed");

    // 2. GET /lora-adapters returns loaded adapter with default scale 0.0
    let (st, list) = http_get_json(addr, "/lora-adapters").await;
    assert_eq!(st, StatusCode::OK);
    let arr = list.as_array().expect("expected array");
    assert_eq!(arr.len(), 1);
    assert_eq!(arr[0]["id"], 0);
    assert_eq!(arr[0]["scale"], 0.0);

    // 3. POST /lora-adapters updates default scale
    let (st, raw) = http_post_raw(
        addr,
        "/lora-adapters",
        &[],
        &json!([{"id": 0, "scale": 0.75}]),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let updated: Value = serde_json::from_slice(&raw).unwrap();
    assert!((updated[0]["scale"].as_f64().unwrap() - 0.75).abs() < 1e-6);

    // 4. POST /lora-adapters rejects unknown adapter id
    let (st, _) = http_post_raw(
        addr,
        "/lora-adapters",
        &[],
        &json!([{"id": 99, "scale": 1.0}]),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 5. Chat completion with valid per-request lora succeeds, unknown id fails 400
    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 16,
            "lora": [{"id": 0, "scale": 0.5}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 16,
            "lora": [{"id": 42, "scale": 1.0}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn prefix_kv_cache_is_lora_keyed_with_zero_cross_contamination() {
    let backend = MockBackend::new(2, 16384, 512, KvQuant::Tq2, 1, 1, true).with_lora_adapters(
        vec![
            zeal_server::backend::LoraAdapterEntry {
                id: 0,
                path: "/models/lora-a.gguf".to_string(),
                name: "lora-a".to_string(),
                tenant_id: None,
                dynamic: false,
                architecture: "qwen4exp".to_string(),
                alpha: 32.0,
                rank: 16,
                n_tensors: 220,
                scale: 0.0,
                sha256: None,
            },
            zeal_server::backend::LoraAdapterEntry {
                id: 1,
                path: "/models/lora-b.gguf".to_string(),
                name: "lora-b".to_string(),
                tenant_id: None,
                dynamic: false,
                architecture: "qwen4exp".to_string(),
                alpha: 32.0,
                rank: 16,
                n_tensors: 220,
                scale: 0.0,
                sha256: None,
            },
        ],
    );
    let tok = Arc::new(MockTokenizer::default());
    let mut pkv = PkvConfig::from_env();
    pkv.enabled = true;
    pkv.min_tokens = 128;
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 256,
        prefill_chunk_busy: 64,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig::from_env(),
        pkv,
        loop_steer: LoopSteerConfig::default(),
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let nvml = Arc::new(NvmlReader::start(0, 1.0, false, false));
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml,
            worldmodel: None,
            stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    let long_prefix =
        "AitherZeal shared system prompt block for LoRA-keyed Prefix-KV testing. ".repeat(6);

    let send = |lora: Value, suffix: &str| {
        let prompt = format!("{long_prefix}{suffix}");
        async move {
            let mut body = json!({
                "model": "aitherzeal-35b",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 8,
            });
            if !lora.is_null() {
                body["lora"] = lora;
            }
            let (st, raw) = http_post_raw(addr, "/v1/chat/completions", &[], &body).await;
            assert_eq!(st, StatusCode::OK);
            let resp: Value = serde_json::from_slice(&raw).unwrap();
            resp["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap_or(0)
        }
    };

    // 1. Base cold -> miss (0), then base warm -> hit (>= 128)
    assert_eq!(send(Value::Null, "turn-1").await, 0);
    assert!(send(Value::Null, "turn-2").await >= 128);

    // 2. Adapter 0 @ 1.0 cold -> MUST NOT reuse base entry (0), then warm -> HIT (>= 128)!
    assert_eq!(send(json!([{"id": 0, "scale": 1.0}]), "turn-3").await, 0);
    assert!(send(json!([{"id": 0, "scale": 1.0}]), "turn-4").await >= 128);

    // 3. Adapter 0 @ 0.5 and Adapter 1 @ 1.0 -> MUST NOT reuse Adapter 0 @ 1.0 (both 0)
    assert_eq!(send(json!([{"id": 0, "scale": 0.5}]), "turn-5").await, 0);
    assert_eq!(send(json!([{"id": 1, "scale": 1.0}]), "turn-6").await, 0);
    // 4. Second request on Adapter 1 @ 1.0 -> HIT (>= 128)!
    assert!(send(json!([{"id": 1, "scale": 1.0}]), "turn-7").await >= 128);

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn dynamic_moe_topk_and_eq4_per_request_headers_json_health_and_pkv_isolation() {
    use parking_lot::Mutex;
    use zeal_server::backend::MoeRoutingConfig;

    let routing_log: Arc<Mutex<Vec<(&'static str, Vec<usize>, MoeRoutingConfig)>>> =
        Arc::new(Mutex::new(Vec::new()));
    let backend = MockBackend::new(4, 16384, 512, KvQuant::Tq2, 2, 2, true)
        .with_moe_routing_log(Arc::clone(&routing_log));
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 256,
        prefill_chunk_busy: 64,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: false,
            drafter: "sam".to_string(),
            k: 4,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: true,
            max_entries: 8,
            min_tokens: 128,
        },
        loop_steer: LoopSteerConfig::default(),
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml: Arc::new(NvmlReader::disabled()),
            worldmodel: None,
            stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    // 1. /health exposes active default + supported dynamic MoE routing modes
    let (st, health) = http_get_json(addr, "/health").await;
    assert_eq!(st, StatusCode::OK);
    let mr = &health["moe_routing"];
    assert_eq!(mr["dynamic_per_request"], true);
    assert_eq!(mr["default_top_k"], 8);
    assert_eq!(mr["default_eq4_rescale"], false);
    assert_eq!(mr["min_top_k"], 1);
    assert_eq!(mr["max_top_k"], 16);
    assert!(mr["supported_modes"].as_array().unwrap().len() >= 2);
    assert_eq!(mr["request_fields"], json!(["moe_top_k", "moe_eq4_rescale"]));
    assert_eq!(mr["request_headers"], json!(["X-Awzeal-MoE-TopK", "X-Awzeal-MoE-Eq4"]));

    // 2. JSON body overrides to k=16 + Eq. 4
    routing_log.lock().clear();
    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "high effort logic check"}],
            "moe_top_k": 16,
            "moe_eq4_rescale": true,
            "max_tokens": 12
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    {
        let entries = routing_log.lock();
        assert!(!entries.is_empty());
        assert!(
            entries.iter().all(|(_, _, c)| *c == MoeRoutingConfig::eq4_high_effort()),
            "expected all ops on k=16/eq4=true, got {entries:?}"
        );
    }

    // 3. HTTP headers X-Awzeal-MoE-TopK + X-Awzeal-MoE-Eq4 propagate cleanly
    routing_log.lock().clear();
    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[("X-Awzeal-MoE-TopK", "16"), ("X-Awzeal-MoE-Eq4", "1")],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "header routed eq4"}],
            "max_tokens": 12
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    {
        let entries = routing_log.lock();
        assert!(!entries.is_empty());
        assert!(
            entries.iter().all(|(_, _, c)| *c == MoeRoutingConfig::eq4_high_effort()),
            "expected header routing k=16/eq4=true, got {entries:?}"
        );
    }

    // 4. JSON body overrides HTTP header when both are supplied
    routing_log.lock().clear();
    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[("X-Awzeal-MoE-TopK", "16"), ("X-Awzeal-MoE-Eq4", "1")],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "json overrides header"}],
            "moe_top_k": 8,
            "moe_eq4_rescale": false,
            "max_tokens": 12
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    {
        let entries = routing_log.lock();
        assert!(!entries.is_empty());
        assert!(
            entries.iter().all(|(_, _, c)| *c == MoeRoutingConfig::fast()),
            "expected JSON override k=8/eq4=false, got {entries:?}"
        );
    }

    // 5. Out-of-bounds / malformed routing parameters return 400 Bad Request
    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "bad k"}],
            "moe_top_k": 32,
            "max_tokens": 8
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[("X-Awzeal-MoE-Eq4", "invalid")],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "bad eq4"}],
            "max_tokens": 8
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 6. Concurrent mixed batch (k=8 fast + k=16 Eq.4) runs simultaneously with homogeneous grouping
    routing_log.lock().clear();
    let t_fast = tokio::spawn(async move {
        http_post_raw(
            addr,
            "/v1/chat/completions",
            &[("X-Awzeal-MoE-TopK", "8"), ("X-Awzeal-MoE-Eq4", "0")],
            &json!({
                "model": "aitherzeal-35b",
                "messages": [{"role": "user", "content": "[LONG_STREAM] concurrent fast"}],
                "max_tokens": 24
            }),
        )
        .await
    });
    let t_eq4 = tokio::spawn(async move {
        http_post_raw(
            addr,
            "/v1/chat/completions",
            &[("X-Awzeal-MoE-TopK", "16"), ("X-Awzeal-MoE-Eq4", "1")],
            &json!({
                "model": "aitherzeal-35b",
                "messages": [{"role": "user", "content": "[LONG_STREAM] concurrent eq4"}],
                "max_tokens": 24
            }),
        )
        .await
    });
    let (st_fast, _) = t_fast.await.unwrap();
    let (st_eq4, _) = t_eq4.await.unwrap();
    assert_eq!(st_fast, StatusCode::OK);
    assert_eq!(st_eq4, StatusCode::OK);
    {
        let entries = routing_log.lock();
        let saw_fast = entries.iter().any(|(op, _, c)| *op == "decode" && *c == MoeRoutingConfig::fast());
        let saw_eq4 = entries.iter().any(|(op, _, c)| *op == "decode" && *c == MoeRoutingConfig::eq4_high_effort());
        assert!(saw_fast && saw_eq4, "expected both fast and eq4 decode groups in {entries:?}");
    }

    // 7. Prefix-KV cache isolates k=8 vs k=16+Eq.4 (zero cross-contamination) while hitting within same mode
    let long_prefix = "AitherZeal dynamic MoE top-k prefix KV isolation test block. ".repeat(6);
    let send_pkv = |hdrs: &'static [(&'static str, &'static str)], suffix: &'static str| {
        let prompt = format!("{long_prefix}{suffix}");
        async move {
            let (st, raw) = http_post_raw(
                addr,
                "/v1/chat/completions",
                hdrs,
                &json!({
                    "model": "aitherzeal-35b",
                    "messages": [{"role": "user", "content": prompt}],
                    "max_tokens": 8
                }),
            )
            .await;
            assert_eq!(st, StatusCode::OK);
            let resp: Value = serde_json::from_slice(&raw).unwrap();
            resp["usage"]["prompt_tokens_details"]["cached_tokens"]
                .as_u64()
                .unwrap_or(0)
        }
    };

    const H_FAST: &[(&str, &str)] = &[("X-Awzeal-MoE-TopK", "8"), ("X-Awzeal-MoE-Eq4", "0")];
    const H_EQ4: &[(&str, &str)] = &[("X-Awzeal-MoE-TopK", "16"), ("X-Awzeal-MoE-Eq4", "1")];
    assert_eq!(send_pkv(H_FAST, "t1").await, 0);
    assert!(send_pkv(H_FAST, "t2").await >= 128);
    // k=16+Eq.4 MUST NOT reuse k=8 prefix KV!
    assert_eq!(send_pkv(H_EQ4, "t3").await, 0);
    // Second k=16+Eq.4 request with same prefix HITS its own isolated entry!
    assert!(send_pkv(H_EQ4, "t4").await >= 128);

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn loop_steer_controlled_reflection_content_escape_and_toggle() {
    let backend = MockBackend::new(4, 16384, 512, KvQuant::Tq2, 1, 1, true);
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 256,
        prefill_chunk_busy: 64,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: false,
            drafter: "sam".to_string(),
            k: 4,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: false,
            max_entries: 4,
            min_tokens: 128,
        },
        loop_steer: LoopSteerConfig {
            default_enabled: true,
            max_steers: 3,
            cooldown_tokens: 12,
            escape_steps: 12,
            ..LoopSteerConfig::default()
        },
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml: Arc::new(NvmlReader::disabled()),
            worldmodel: None,
            stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    // 1. /health reports loop_steer configuration and telemetry
    let (st, health) = http_get_json(addr, "/health").await;
    assert_eq!(st, StatusCode::OK);
    assert_eq!(health["loop_steer"]["default_enabled"], true);
    assert_eq!(health["loop_steer"]["request_field"], "loop_steer");
    assert_eq!(health["loop_steer"]["request_header"], "X-Awzeal-Loop-Steer");

    // 2. Thinking-mode loop injects controlled reflection pivot + </think>\n
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "[LOOP_THINK] solve this"}],
            "chat_template_kwargs": {"enable_thinking": true},
            "max_tokens": 400
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    let ls = &resp["awzeal_loop_steer"];
    assert_eq!(ls["enabled"], true);
    assert!(ls["think_pivots"].as_u64().unwrap() >= 1, "expected think pivot in {resp}");
    let reasoning = resp["choices"][0]["message"]["reasoning_content"]
        .as_str()
        .unwrap_or("");
    assert!(
        reasoning.contains("circling on that phrasing"),
        "expected reflective pivot in reasoning_content={reasoning:?}"
    );

    // 3. Content-mode loop NEVER injects fake <think> prose and cleanly terminates on EOS
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "[LOOP_CONTENT] write song"}],
            "max_tokens": 500
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    let ls = &resp["awzeal_loop_steer"];
    assert_eq!(ls["enabled"], true);
    assert_eq!(ls["think_pivots"], 0, "content mode must never inject think pivot");
    assert!(ls["content_escapes"].as_u64().unwrap() >= 1);
    assert_eq!(ls["forced_eos"], true);
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");
    let content = resp["choices"][0]["message"]["content"].as_str().unwrap_or("");
    assert!(!content.contains("</think>"));
    assert!(
        resp["usage"]["completion_tokens"].as_u64().unwrap() < 450,
        "loop steerer must stop runaway content loop well before max_tokens"
    );

    // 4. Per-request loop_steer: false disables steering cleanly for raw-weight benchmarks
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "[LOOP_CONTENT] raw benchmark"}],
            "loop_steer": false,
            "max_tokens": 200
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(resp["awzeal_loop_steer"]["enabled"], false);
    assert_eq!(resp["awzeal_loop_steer"]["steers"], 0);

    // 5. Header X-Awzeal-Loop-Steer: 0 disables steering; malformed value returns 400
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[("X-Awzeal-Loop-Steer", "0")],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "[LOOP_CONTENT] header off"}],
            "max_tokens": 120
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(resp["awzeal_loop_steer"]["enabled"], false);
    assert_eq!(resp["awzeal_loop_steer"]["steers"], 0);

    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[("X-Awzeal-Loop-Steer", "bogus")],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "bad header"}],
            "max_tokens": 16
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 6. /health reflects accumulated steer counters
    let (st, health2) = http_get_json(addr, "/health").await;
    assert_eq!(st, StatusCode::OK);
    assert!(health2["loop_steer"]["steers_total"].as_u64().unwrap() >= 4);
    assert!(health2["loop_steer"]["think_pivots_total"].as_u64().unwrap() >= 1);
    assert!(health2["loop_steer"]["forced_eos_total"].as_u64().unwrap() >= 1);

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn loop_steer_structured_json_zero_false_positives_and_catches_verbatim_json_loop() {
    use zeal_server::backend::{EngineInfo, InferenceBackend, SamplingParams};
    use zeal_server::prefix_kv::PrefixKvOps;
    use zeal_server::speculative::SpecBackendOps;

    struct ScriptedJsonBackend {
        inner: MockBackend,
        scripts: Vec<Vec<i32>>,
        cursors: Vec<usize>,
        prompt_bufs: Vec<Vec<u8>>,
    }

    impl ScriptedJsonBackend {
        fn new(n_slots: usize) -> Self {
            Self {
                inner: MockBackend::new(n_slots, 16384, 512, KvQuant::Tq2, 0, 0, false),
                scripts: vec![Vec::new(); n_slots],
                cursors: vec![0; n_slots],
                prompt_bufs: vec![Vec::new(); n_slots],
            }
        }

        fn build_script(prompt: &str, eos_id: i32) -> Vec<i32> {
            let reply = if prompt.contains("[KIMODO_JSON]") {
                r#"[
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
  }
]"#
                .to_string()
            } else if prompt.contains("[PLUTUS_JSON]") {
                r#"{"expected_return_pct":-12.0,"votes":[{"agent":"plutus","stance":"BEARISH","confidence":0.75,"thesis":"Quant model predicts -2.844% and the 5-day return is -8.126%, confirming a sustained downtrend."},{"agent":"greed","stance":"BEARISH","confidence":0.65,"thesis":"The 5-day return of -8.126% and the 1.561% daily move indicate a shock-driven drawdown rather than a stable trend."},{"agent":"umbra","stance":"BEARISH","confidence":0.65,"thesis":"The live snapshot shows a 5-day return of -8.126% and a 5-day ATR of 2.0%, indicating elevated volatility."},{"agent":"athena","stance":"NEUTRAL","confidence":0.55,"thesis":"The 500B backlog target and towed-array win are positive catalysts, but the 2.0% ATR means risk is not yet clear enough to buy."},{"agent":"analyst","stance":"BEARISH","confidence":0.75,"thesis":"Kalshi shows no contract and the world model has no prediction, so the market is not confirming a bullish catalyst."}]}"#
                    .to_string()
            } else if prompt.contains("[JSON_VERBATIM_LOOP]") {
                let dup_obj = r#"{"clip":"kimodo_point_crowd","dur_s":1.8,"jump_vy":0.0,"slam":false,"spin":0.0,"walk_dz":0.0},"#;
                format!("[{}", dup_obj.repeat(12))
            } else {
                "{}".to_string()
            };
            let mut ids: Vec<i32> = reply.as_bytes().iter().map(|&b| b as i32).collect();
            ids.push(eos_id);
            ids
        }

        fn next_tok(&mut self, slot: usize) -> i32 {
            let eos = self.inner.info().eos_id;
            let cur = self.cursors[slot];
            if cur < self.scripts[slot].len() {
                let t = self.scripts[slot][cur];
                self.cursors[slot] += 1;
                t
            } else {
                eos
            }
        }
    }

    impl PrefixKvOps for ScriptedJsonBackend {
        fn pkv_enabled(&self) -> bool {
            false
        }
        fn pkv_lora_keyed(&self) -> bool {
            false
        }
        fn pkv_lookup(&self, _: &[i32], _: usize, _: u64) -> Option<(usize, i32)> {
            None
        }
        fn pkv_restore(&mut self, _: i32, _: usize) -> i32 {
            0
        }
        fn pkv_insert(&mut self, _: usize, _: &[i32], _: usize, _: u64) -> i32 {
            -1
        }
        fn pkv_stats(&self) -> Option<[i64; 16]> {
            None
        }
    }

    impl SpecBackendOps for ScriptedJsonBackend {
        fn spec_available(&self) -> bool {
            false
        }
        fn df2_ready(&self) -> bool {
            false
        }
        fn sam_available(&self) -> bool {
            false
        }
        fn df2_propose(&mut self, _: usize, _: i32, _: usize, _: usize, _: &mut [i32; 16], _: &mut [f32; 16]) -> i32 {
            0
        }
        fn sam_create(&mut self, _: usize) -> Option<usize> {
            None
        }
        fn sam_free(&mut self, _: usize) {}
        fn sam_reset(&mut self, _: usize) {}
        fn sam_append(&mut self, _: usize, _: &[i32]) -> i32 {
            0
        }
        fn sam_propose(&mut self, _: usize, _: usize, _: usize, _: f32, _: &mut [i32; 32], _: &mut [i32; 3]) -> i32 {
            0
        }
    }

    impl InferenceBackend for ScriptedJsonBackend {
        fn info(&self) -> &EngineInfo {
            self.inner.info()
        }
        fn kv_stats(&self) -> (usize, usize) {
            self.inner.kv_stats()
        }
        fn slot_reset(&mut self, slot: usize) {
            self.inner.slot_reset(slot);
            self.scripts[slot].clear();
            self.cursors[slot] = 0;
            self.prompt_bufs[slot].clear();
        }
        fn prefill_chunk(
            &mut self,
            slot: usize,
            tokens: &[i32],
            _hist_prefix: &[i32],
            _start_pos: usize,
            is_last: bool,
        ) -> Result<i32, String> {
            for &t in tokens {
                self.prompt_bufs[slot].push((t & 0xFF) as u8);
            }
            if is_last {
                let prompt = String::from_utf8_lossy(&self.prompt_bufs[slot]).into_owned();
                let eos = self.inner.info().eos_id;
                self.scripts[slot] = Self::build_script(&prompt, eos);
                self.cursors[slot] = 0;
                Ok(self.next_tok(slot))
            } else {
                Ok(0)
            }
        }
        fn sample_last_gpu(&mut self, _: f32, _: f32, _: u64) -> i32 {
            b' ' as i32
        }
        fn sample_last_host(&mut self, greedy_id: i32, _: &SamplingParams, _: &[i32], _: &[i32], _: u64) -> i32 {
            greedy_id
        }
        fn batch_decode_sampled(
            &mut self,
            slots: &[i32],
            _toks: &[i32],
            _positions: &[i32],
            _hists: &[&[i32]],
            _temps: &[f32],
            _top_ps: &[f32],
            _seeds: &[u64],
            out_ids: &mut [i32],
        ) -> Result<(), String> {
            for (bi, &slot_i32) in slots.iter().enumerate() {
                out_ids[bi] = self.next_tok(slot_i32 as usize);
            }
            Ok(())
        }
        fn batch_decode_host_sampled(
            &mut self,
            slots: &[i32],
            toks: &[i32],
            positions: &[i32],
            hists: &[&[i32]],
            _params: &[&SamplingParams],
            _gen_ids: &[&[i32]],
            seeds: &[u64],
            out_ids: &mut [i32],
        ) -> Result<(), String> {
            let temps = vec![0.0f32; slots.len()];
            let top_ps = vec![1.0f32; slots.len()];
            self.batch_decode_sampled(slots, toks, positions, hists, &temps, &top_ps, seeds, out_ids)
        }
        fn spec_init(&mut self, _k: usize) -> bool {
            false
        }
        fn spec_step(&mut self, _: usize, _: &[i32], _: &[i32], _: usize, _: f32, _: f32, _: u64, _: &mut [i32; 16]) -> i32 {
            0
        }
    }

    let backend = ScriptedJsonBackend::new(4);
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 256,
        prefill_chunk_busy: 64,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: false,
            drafter: "sam".to_string(),
            k: 4,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: false,
            max_entries: 4,
            min_tokens: 128,
        },
        loop_steer: LoopSteerConfig {
            default_enabled: true,
            max_steers: 3,
            cooldown_tokens: 16,
            escape_steps: 16,
            ..LoopSteerConfig::default()
        },
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml: Arc::new(NvmlReader::disabled()),
            worldmodel: None,
            stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    // 1. Valid multi-object Kimodo JSON array -> 0 steers and valid JSON
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "[KIMODO_JSON] generate 6 choreography clips"}],
            "max_tokens": 2048
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(resp["awzeal_loop_steer"]["enabled"], true);
    assert_eq!(
        resp["awzeal_loop_steer"]["steers"], 0,
        "valid Kimodo JSON array must have 0 steers, got {resp}"
    );
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");
    let kimodo_text = resp["choices"][0]["message"]["content"].as_str().unwrap();
    let kimodo_parsed: Value = serde_json::from_str(kimodo_text).expect("valid Kimodo JSON");
    assert_eq!(kimodo_parsed.as_array().unwrap().len(), 6);

    // 2. Valid multi-agent Plutus JSON array -> 0 steers and valid JSON
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "[PLUTUS_JSON] return multi-agent votes"}],
            "max_tokens": 2048
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(resp["awzeal_loop_steer"]["enabled"], true);
    assert_eq!(
        resp["awzeal_loop_steer"]["steers"], 0,
        "valid Plutus JSON array must have 0 steers, got {resp}"
    );
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");
    let plutus_text = resp["choices"][0]["message"]["content"].as_str().unwrap();
    let plutus_parsed: Value = serde_json::from_str(plutus_text).expect("valid Plutus JSON");
    assert_eq!(plutus_parsed["votes"].as_array().unwrap().len(), 5);

    // 3. Verbatim duplicate JSON object loop -> STILL caught & terminated cleanly on EOS
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "[JSON_VERBATIM_LOOP] repeat same object"}],
            "max_tokens": 1200
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let resp: Value = serde_json::from_slice(&raw).unwrap();
    let ls = &resp["awzeal_loop_steer"];
    assert_eq!(ls["enabled"], true);
    assert_eq!(ls["think_pivots"], 0);
    assert!(
        ls["steers"].as_u64().unwrap() >= 1,
        "verbatim JSON object loop must still trigger loop_steer: {resp}"
    );
    assert_eq!(ls["forced_eos"], true);
    assert_eq!(resp["choices"][0]["finish_reason"], "stop");
    assert!(
        resp["usage"]["completion_tokens"].as_u64().unwrap() < 600,
        "verbatim JSON object loop must stop well before max_tokens"
    );

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn reasoning_effort_activates_thinking_unless_explicitly_disabled() {
    let (addr, sched, srv) = start_mock_server(4, 1, 128, 32, 1, 1).await;

    // 1. chat_template_kwargs.reasoning_effort = "high" (no enable_thinking) -> emits reasoning_content
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Solve this."}],
            "max_tokens": 128,
            "chat_template_kwargs": {"reasoning_effort": "high"}
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let r1: Value = serde_json::from_slice(&raw).unwrap();
    assert!(
        r1["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "expected ctk.reasoning_effort='high' to emit reasoning_content, got {r1}"
    );

    // 2. Top-level reasoning_effort = "high" -> emits reasoning_content
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Solve this."}],
            "max_tokens": 128,
            "reasoning_effort": "high"
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let r2: Value = serde_json::from_slice(&raw).unwrap();
    assert!(
        r2["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "expected top-level reasoning_effort='high' to emit reasoning_content, got {r2}"
    );

    // 3. chat_template_kwargs.reasoning_effort = "none" -> omits reasoning_content
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Solve this."}],
            "max_tokens": 128,
            "chat_template_kwargs": {"reasoning_effort": "none"}
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let r3: Value = serde_json::from_slice(&raw).unwrap();
    assert!(
        r3["choices"][0]["message"].get("reasoning_content").is_none()
            || r3["choices"][0]["message"]["reasoning_content"].is_null(),
        "expected reasoning_effort='none' to omit reasoning_content, got {r3}"
    );

    // 4. Explicit enable_thinking: false overrides reasoning_effort: "high"
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Solve this."}],
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let r4: Value = serde_json::from_slice(&raw).unwrap();
    assert!(
        r4["choices"][0]["message"].get("reasoning_content").is_none()
            || r4["choices"][0]["message"]["reasoning_content"].is_null(),
        "expected explicit enable_thinking=false to suppress reasoning_content, got {r4}"
    );

    // 5. Explicit enable_thinking: true overrides reasoning_effort: "none"
    let (st, raw) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Solve this."}],
            "max_tokens": 128,
            "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "none"}
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let r5: Value = serde_json::from_slice(&raw).unwrap();
    assert!(
        r5["choices"][0]["message"]["reasoning_content"]
            .as_str()
            .is_some_and(|s| !s.is_empty()),
        "expected explicit enable_thinking=true to emit reasoning_content, got {r5}"
    );

    srv.shutdown().await;
    sched.shutdown();
}


#[tokio::test]
async fn embedded_worldmodel_rollout_status_unload_reload_and_health() {
    use zeal_server::worldmodel::WorldModelRuntime;

    let backend = MockBackend::new(4, 4096, 64, KvQuant::Tq2, 1, 1, false);
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 128,
        prefill_chunk_busy: 32,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: false,
            drafter: "sam".to_string(),
            k: 4,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: false,
            max_entries: 4,
            min_tokens: 128,
        },
        loop_steer: LoopSteerConfig::default(),
    };
    let scheduler = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let nvml = Arc::new(NvmlReader::disabled());
    let wm = WorldModelRuntime::mock_default();
    let state = Arc::new(AppState {
        scheduler,
        nvml,
        worldmodel: Some(wm),
        stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    let (status, h) = http_get_json(addr, "/health").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(h["worldmodel_ready"], true);
    assert_eq!(h["worldmodel_loaded"], true);
    assert_eq!(h["worldmodel_arch"], "jepa");

    let (status, raw) = http_post_raw(
        addr,
        "/v1/worldmodel/rollout",
        &[],
        &json!({ "batch": 16, "horizon": 5, "gamma": 0.99, "return_trajectory": true }),
    )
    .await;
    let r: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(status, StatusCode::OK, "rollout failed: {r}");
    assert_eq!(r["z_final"].as_array().unwrap().len(), 16);
    assert_eq!(r["z_trajectory"].as_array().unwrap().len(), 16);
    assert_eq!(r["awzeal"]["runtime"], "rust-awzeal-d");

    let (status, _) = http_post_raw(
        addr,
        "/v1/worldmodel/rollout",
        &[],
        &json!({ "batch": 99999, "horizon": 5 }),
    )
    .await;
    assert_eq!(status, StatusCode::BAD_REQUEST);

    let (status, raw) = http_post_raw(addr, "/v1/worldmodel/unload", &[], &json!({})).await;
    let u: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(u["worldmodel"]["loaded"], false);

    let (status, raw) = http_post_raw(addr, "/v1/worldmodel/reload", &[], &json!({})).await;
    let rl: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(status, StatusCode::OK);
    assert_eq!(rl["worldmodel"]["loaded"], true);
}

#[tokio::test]
async fn worldmodel_unconfigured_returns_503() {
    let (addr, _sched, _srv) = start_mock_server(2, 1, 64, 16, 1, 1).await;
    let (status, _) = http_get_json(addr, "/v1/worldmodel/status").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let (status, _) = http_post_raw(addr, "/v1/worldmodel/rollout", &[], &json!({})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let (status, _) = http_get_json(addr, "/v1/stillness/status").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    let (status, _) = http_post_raw(addr, "/v1/stillness/eval", &[], &json!({})).await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
}

#[tokio::test]
async fn audio_fail_closed_and_mock_multimodal_pipeline() {
    use base64::Engine as _;

    // 1. Audio input without --audio-proj fails closed with 400 audio_unavailable
    let (addr_no_aud, sched_no_aud, srv_no_aud) = start_mock_server(2, 1, 128, 32, 1, 1).await;
    let (st, raw) = http_post_raw(
        addr_no_aud,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "transcribe"},
                    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "pcm16"}}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);
    let err: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(err["error"]["code"], "audio_unavailable");
    srv_no_aud.shutdown().await;
    sched_no_aud.shutdown();

    // 2. Audio-enabled mock backend validates bad formats / remote URLs AND serves valid WAV clips
    let backend = MockBackend::new(2, 512, 64, KvQuant::Tq2, 1, 1, true).with_audio(
        zeal_ffi::ffi::AudioProjDims {
            n_mels: 80,
            downsample: 4,
            d_in: 512,
            d_hidden: 2048,
            d_out: 2048,
        },
    );
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 64,
        prefill_chunk_busy: 32,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: false,
            drafter: "sam".to_string(),
            k: 4,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: true,
            max_entries: 4,
            min_tokens: 64,
        },
        loop_steer: LoopSteerConfig::default(),
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml: Arc::new(NvmlReader::disabled()),
        worldmodel: None,
        stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    let (st_h, health) = http_get_json(addr, "/health").await;
    assert_eq!(st_h, StatusCode::OK);
    assert_eq!(health["audio"], true);
    assert_eq!(health["audio_ready"], true);

    // Reject http:// audio URL
    let (st_url, raw_url) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "input_audio",
                    "input_audio": {"data": "https://example.com/clip.wav", "format": "wav"}
                }]
            }]
        }),
    )
    .await;
    assert_eq!(st_url, StatusCode::BAD_REQUEST);
    let err_url: Value = serde_json::from_slice(&raw_url).unwrap();
    assert_eq!(err_url["error"]["code"], "invalid_audio_input");

    // Reject corrupt base64
    let (st_bad, raw_bad) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "input_audio",
                    "input_audio": {"data": "!!!not-base64!!!", "format": "wav"}
                }]
            }]
        }),
    )
    .await;
    assert_eq!(st_bad, StatusCode::BAD_REQUEST);
    let err_bad: Value = serde_json::from_slice(&raw_bad).unwrap();
    assert_eq!(err_bad["error"]["code"], "invalid_audio_input");

    // Build minimal 0.5s 16 kHz mono WAV PCM16 -> 50 mel frames -> 7 audio tokens
    let n_samp = 8000usize;
    let data_bytes = (n_samp * 2) as u32;
    let mut wav = Vec::with_capacity(44 + n_samp * 2);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&16000u32.to_le_bytes());
    wav.extend_from_slice(&32000u32.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for i in 0..n_samp {
        let s = ((i as f32 * 0.05).sin() * 8000.0) as i16;
        wav.extend_from_slice(&s.to_le_bytes());
    }
    let wav_b64 = base64::engine::general_purpose::STANDARD.encode(&wav);

    // Valid WAV succeeds AND bypasses PrefixKV insert even when prompt repeats
    for _ in 0..2 {
        let (st_ok, raw_ok) = http_post_raw(
            addr,
            "/v1/chat/completions",
            &[],
            &json!({
                "model": "aitherzeal-35b",
                "max_tokens": 16,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Listen carefully to this prompt and repeat what you hear cleanly."},
                        {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}}
                    ]
                }]
            }),
        )
        .await;
        assert_eq!(st_ok, StatusCode::OK);
        let resp: Value = serde_json::from_slice(&raw_ok).unwrap();
        assert!(!resp["choices"][0]["message"]["content"].as_str().unwrap_or("").is_empty());
    }
    let (_, stats_json) = http_get_json(addr, "/stats").await;
    assert_eq!(stats_json["prefix_kv"]["policy_hits"].as_u64().unwrap_or(0), 0);

    srv.shutdown().await;
    sched.shutdown();
}

async fn http_delete_raw(
    addr: SocketAddr,
    path: &str,
    headers: &[(&str, &str)],
) -> (StatusCode, Bytes) {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let uri = format!("http://{addr}{path}");
    let mut builder = Request::builder().method(Method::DELETE).uri(uri);
    for &(k, v) in headers {
        builder = builder.header(k, v);
    }
    let req = builder.body(Full::new(Bytes::new())).unwrap();
    let resp = client.request(req).await.expect("DELETE failed");
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    (status, body)
}

fn write_valid_lora_gguf(path: &std::path::Path, arch: &str, alpha: f32, seed: f32) {
    let push_str = |out: &mut Vec<u8>, s: &str| {
        out.extend_from_slice(&(s.len() as u64).to_le_bytes());
        out.extend_from_slice(s.as_bytes());
    };
    let a_vals: Vec<f32> = vec![
        0.5 * seed, -0.25 * seed, 0.75 * seed, 0.125 * seed,
        -0.5 * seed, 0.5 * seed, 0.25 * seed, -0.75 * seed,
    ];
    let b_vals: Vec<f32> = vec![
        1.0 * seed, -0.5 * seed,
        0.5 * seed, 1.0 * seed,
        -0.75 * seed, 0.25 * seed,
        0.25 * seed, 0.75 * seed,
    ];
    let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
    let tensors: [(&str, [u64; 2], u32, &[u8]); 2] = [
        ("blk.0.attn_q.weight.lora_a", [4, 2], 0, &a_bytes),
        ("blk.0.attn_q.weight.lora_b", [2, 4], 0, &b_bytes),
    ];

    let mut buf = Vec::new();
    buf.extend_from_slice(b"GGUF");
    buf.extend_from_slice(&3u32.to_le_bytes());
    buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    buf.extend_from_slice(&3u64.to_le_bytes());

    push_str(&mut buf, "general.type");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, "adapter");
    push_str(&mut buf, "general.architecture");
    buf.extend_from_slice(&8u32.to_le_bytes());
    push_str(&mut buf, arch);
    push_str(&mut buf, "adapter.lora.alpha");
    buf.extend_from_slice(&6u32.to_le_bytes());
    buf.extend_from_slice(&alpha.to_le_bytes());

    let mut rel_off = 0u64;
    let mut data = Vec::new();
    for (name, dims, dtype, raw) in tensors {
        push_str(&mut buf, name);
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&dims[0].to_le_bytes());
        buf.extend_from_slice(&dims[1].to_le_bytes());
        buf.extend_from_slice(&dtype.to_le_bytes());
        buf.extend_from_slice(&rel_off.to_le_bytes());
        data.extend_from_slice(raw);
        while !data.len().is_multiple_of(32) {
            data.push(0);
        }
        rel_off = data.len() as u64;
    }
    while !buf.len().is_multiple_of(32) {
        buf.push(0);
    }
    buf.extend_from_slice(&data);
    std::fs::write(path, buf).unwrap();
}

#[tokio::test]
async fn dynamic_lora_hotload_idempotency_lru_eviction_unload_and_logit_delta() {
    let tmp = std::env::temp_dir().join(format!(
        "zeal_hotload_e2e_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let lora_a = tmp.join("tenant-a-v1.lora.gguf");
    let lora_a_dup = tmp.join("tenant-a-copy.lora.gguf");
    let lora_b = tmp.join("tenant-b-v1.lora.gguf");
    let lora_c = tmp.join("tenant-c-v1.lora.gguf");
    write_valid_lora_gguf(&lora_a, "qwen35", 32.0, 1.0);
    std::fs::copy(&lora_a, &lora_a_dup).unwrap();
    write_valid_lora_gguf(&lora_b, "qwen35", 16.0, 2.0);
    write_valid_lora_gguf(&lora_c, "qwen4exp", 64.0, -1.5);

    // Boot with 1 pinned adapter (id=0) + max_dynamic_loras = 2
    let backend = MockBackend::new(4, 16384, 512, KvQuant::Tq2, 1, 1, true).with_lora_adapters(
        vec![zeal_server::backend::LoraAdapterEntry {
            id: 0,
            path: "/models/boot-pinned.gguf".to_string(),
            name: "boot-pinned".to_string(),
            tenant_id: None,
            dynamic: false,
            architecture: "qwen4exp".to_string(),
            alpha: 32.0,
            rank: 16,
            n_tensors: 220,
            scale: 0.0,
            sha256: Some("boot-pinned-sha".to_string()),
        }],
    );
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec![],
        prefill_chunk: 128,
        prefill_chunk_busy: 32,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: false,
            drafter: "sam".to_string(),
            k: 4,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: true,
            max_entries: 4,
            min_tokens: 128,
        },
        loop_steer: LoopSteerConfig::default(),
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    sched.set_lora_hotload_config(zeal_server::lora_manager::LoraHotloadConfig {
        max_dynamic_loras: 2,
        allowed_roots: vec![tmp.clone()],
        ..Default::default()
    });
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml: Arc::new(NvmlReader::disabled()),
        worldmodel: None,
        stillness: None,
            reflex_vision: None,
    });
    let srv = spawn_http_server("127.0.0.1:0", state).await.unwrap();
    let addr = srv.local_addr;

    // 1. Load adapter A -> id=1
    let (st, raw) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({
            "path": lora_a.to_str().unwrap(),
            "name": "tenant-a-skill",
            "tenant_id": "tnt_alpha",
            "scale": 1.0
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={}", String::from_utf8_lossy(&raw));
    let res_a: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(res_a["ok"], true);
    assert_eq!(res_a["id"], 1);
    assert_eq!(res_a["name"], "tenant-a-skill");
    assert_eq!(res_a["tenant_id"], "tnt_alpha");
    assert_eq!(res_a["rank"], 2);
    assert_eq!(res_a["alpha"], 32.0);
    assert_eq!(res_a["n_tensors"], 1);
    assert_eq!(res_a["scale"], 1.0);
    assert_eq!(res_a["dynamic"], true);
    assert_eq!(res_a["already_loaded"], false);
    assert!(res_a.get("evicted_id").is_none());

    // 2. Idempotency: loading same canonical path OR different path with identical SHA-256 returns same id=1
    let (st, raw) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({ "path": lora_a.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let dup1: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(dup1["id"], 1);
    assert_eq!(dup1["already_loaded"], true);

    let (st, raw) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({ "path": lora_a_dup.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let dup2: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(dup2["id"], 1);
    assert_eq!(dup2["already_loaded"], true);

    // 3. GET /lora-adapters immediately shows pinned id=0 AND dynamic id=1 with dynamic/tenant_id/name
    let (st, list) = http_get_json(addr, "/lora-adapters").await;
    assert_eq!(st, StatusCode::OK);
    let arr = list.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["id"], 0);
    assert_eq!(arr[0]["dynamic"], false);
    assert_eq!(arr[1]["id"], 1);
    assert_eq!(arr[1]["dynamic"], true);
    assert_eq!(arr[1]["tenant_id"], "tnt_alpha");
    assert_eq!(arr[1]["name"], "tenant-a-skill");

    // 4. Non-zero logit/token delta when scale=1.0 vs scale=0.0 AND zero bleed when "lora" omitted!
    let (st_base, raw_base) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Evaluate tenant adapter delta"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "lora": []
        }),
    )
    .await;
    assert_eq!(st_base, StatusCode::OK);
    let base_text = serde_json::from_slice::<Value>(&raw_base).unwrap()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();

    let (st_omit, raw_omit) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Evaluate tenant adapter delta"}],
            "max_tokens": 64,
            "temperature": 0.0
        }),
    )
    .await;
    assert_eq!(st_omit, StatusCode::OK);
    let omit_text = serde_json::from_slice::<Value>(&raw_omit).unwrap()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(
        base_text, omit_text,
        "dynamic tenant LoRA must NEVER bleed into requests omitting 'lora'"
    );

    let (st_s0, raw_s0) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Evaluate tenant adapter delta"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "lora": [{"id": 1, "scale": 0.0}]
        }),
    )
    .await;
    assert_eq!(st_s0, StatusCode::OK);
    let s0_text = serde_json::from_slice::<Value>(&raw_s0).unwrap()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert_eq!(s0_text, base_text, "scale=0.0 must match base output");

    let (st_s1, raw_s1) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Evaluate tenant adapter delta"}],
            "max_tokens": 64,
            "temperature": 0.0,
            "lora": [{"id": 1, "scale": 1.0}]
        }),
    )
    .await;
    assert_eq!(st_s1, StatusCode::OK);
    let s1_text = serde_json::from_slice::<Value>(&raw_s1).unwrap()["choices"][0]["message"]["content"]
        .as_str()
        .unwrap()
        .to_string();
    assert_ne!(
        s1_text, s0_text,
        "LoRA scale=1.0 MUST produce a non-zero logit/token delta vs scale=0.0"
    );
    assert!(s1_text.contains("lora-active"), "got s1_text={s1_text:?}");

    // 5. Load adapter B (id=2), then touch adapter A (id=1) via inference so B becomes LRU!
    let (st, raw) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({ "path": lora_b.to_str().unwrap(), "tenant_id": "tnt_beta" }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let res_b: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(res_b["id"], 2);
    assert!(res_b.get("evicted_id").is_none());

    // Use id=1 so id=2 is the least recently used dynamic adapter
    let (st, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "Touch A"}],
            "max_tokens": 8,
            "lora": [{"id": 1, "scale": 1.0}]
        }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);

    // 6. Load adapter C -> exceeds cap=2, MUST evict LRU unused dynamic id=2 (NEVER pinned id=0!), assign monotonic id=3
    let (st, raw) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({ "path": lora_c.to_str().unwrap(), "tenant_id": "tnt_gamma" }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={}", String::from_utf8_lossy(&raw));
    let res_c: Value = serde_json::from_slice(&raw).unwrap();
    assert_eq!(res_c["id"], 3);
    assert_eq!(res_c["evicted_id"], 2);

    // Stale evicted id=2 must fail closed with 400
    let (st_stale, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &[],
        &json!({
            "model": "aitherzeal-35b",
            "messages": [{"role": "user", "content": "stale"}],
            "max_tokens": 8,
            "lora": [{"id": 2, "scale": 1.0}]
        }),
    )
    .await;
    assert_eq!(st_stale, StatusCode::BAD_REQUEST);

    // 7. DELETE /v1/loras/0 refuses boot-time pinned adapter with 400
    let (st_pin, _) = http_delete_raw(addr, "/v1/loras/0", &[]).await;
    assert_eq!(st_pin, StatusCode::BAD_REQUEST);

    // 8. DELETE /v1/loras/999 returns 404
    let (st_404, _) = http_delete_raw(addr, "/v1/loras/999", &[]).await;
    assert_eq!(st_404, StatusCode::NOT_FOUND);

    // 9. DELETE /v1/loras/3 cleanly unloads dynamic adapter
    let (st_del, raw_del) = http_delete_raw(addr, "/v1/loras/3", &[]).await;
    assert_eq!(st_del, StatusCode::OK);
    let del_json: Value = serde_json::from_slice(&raw_del).unwrap();
    assert_eq!(del_json, json!({ "ok": true, "id": 3, "unloaded": true }));

    // Verify id=3 is gone from GET /lora-adapters (only pinned 0 and dynamic 1 remain)
    let (st, list2) = http_get_json(addr, "/lora-adapters").await;
    assert_eq!(st, StatusCode::OK);
    let ids: Vec<u64> = list2
        .as_array()
        .unwrap()
        .iter()
        .map(|r| r["id"].as_u64().unwrap())
        .collect();
    assert_eq!(ids, vec![0, 1]);

    srv.shutdown().await;
    sched.shutdown();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn dynamic_lora_hotload_auth_guard_path_safety_gguf_validation_and_awseal() {
    let tmp = std::env::temp_dir().join(format!(
        "zeal_hotload_sec_{}",
        std::process::id()
    ));
    let outside = std::env::temp_dir().join(format!(
        "zeal_hotload_out_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&outside);
    std::fs::create_dir_all(&tmp).unwrap();
    std::fs::create_dir_all(&outside).unwrap();

    let good_gguf = tmp.join("good.lora.gguf");
    let bad_gguf = tmp.join("corrupt.lora.gguf");
    let outside_gguf = outside.join("escape.lora.gguf");
    write_valid_lora_gguf(&good_gguf, "qwen35", 16.0, 1.0);
    std::fs::write(&bad_gguf, b"NOT_A_GGUF_FILE_CONTENT").unwrap();
    write_valid_lora_gguf(&outside_gguf, "qwen35", 16.0, 1.0);

    let (addr, sched, srv) = start_mock_server(2, 1, 128, 32, 1, 1).await;
    sched.set_lora_hotload_config(zeal_server::lora_manager::LoraHotloadConfig {
        max_dynamic_loras: 4,
        allowed_roots: vec![tmp.clone()],
        require_awseal: false,
        awseal_bin: std::path::PathBuf::from("/usr/local/bin/awseal"),
        awseal_pubkey: None,
        admin_tokens: vec!["top-secret-admin-key".to_string()],
    });

    // 1. Auth guard: missing or wrong token -> fail-closed 401 on BOTH load and unload
    let (st, _) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({ "path": good_gguf.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let (st, _) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[("X-Aither-Internal-Secret", "wrong-secret")],
        &json!({ "path": good_gguf.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let (st, _) = http_delete_raw(addr, "/v1/loras/0", &[]).await;
    assert_eq!(st, StatusCode::UNAUTHORIZED);

    let auth = [("X-Aither-Internal-Secret", "top-secret-admin-key")];

    // 2. Path safety: traversal, non-gguf, missing, outside allowed_roots, corrupt GGUF
    let (st, _) = http_post_raw(
        addr,
        "/v1/loras/load",
        &auth,
        &json!({ "path": "/tmp/../etc/passwd.gguf" }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = http_post_raw(
        addr,
        "/v1/loras/load",
        &auth,
        &json!({ "path": "/tmp/not_gguf.bin" }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    let (st, _) = http_post_raw(
        addr,
        "/v1/loras/load",
        &auth,
        &json!({ "path": tmp.join("missing.gguf").to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::NOT_FOUND);

    let (st, _) = http_post_raw(
        addr,
        "/v1/loras/load",
        &auth,
        &json!({ "path": outside_gguf.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::FORBIDDEN);

    let (st, _) = http_post_raw(
        addr,
        "/v1/loras/load",
        &auth,
        &json!({ "path": bad_gguf.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::BAD_REQUEST);

    // 3. verify_awseal=true on unsigned directory -> fail-closed 403!
    let (st, raw_seal) = http_post_raw(
        addr,
        "/v1/loras/load",
        &auth,
        &json!({
            "path": good_gguf.to_str().unwrap(),
            "verify_awseal": true
        }),
    )
    .await;
    assert_eq!(
        st,
        StatusCode::FORBIDDEN,
        "unsigned dir must fail closed with 403, body={}",
        String::from_utf8_lossy(&raw_seal)
    );

    // 4. Valid auth + allowed root (without awseal) loads cleanly via Bearer header too
    let (st, raw_ok) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[("Authorization", "Bearer top-secret-admin-key")],
        &json!({ "path": good_gguf.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::OK, "body={}", String::from_utf8_lossy(&raw_ok));
    let id = serde_json::from_slice::<Value>(&raw_ok).unwrap()["id"]
        .as_u64()
        .unwrap();

    // 5. Authorized DELETE succeeds
    let (st_del, _) = http_delete_raw(addr, &format!("/v1/loras/{id}"), &auth).await;
    assert_eq!(st_del, StatusCode::OK);

    srv.shutdown().await;
    sched.shutdown();
    let _ = std::fs::remove_dir_all(&tmp);
    let _ = std::fs::remove_dir_all(&outside);
}

#[tokio::test]
async fn dynamic_lora_hotload_verifies_real_awseal_and_rejects_tampered_or_in_use_eviction() {
    let tmp = std::env::temp_dir().join(format!(
        "zeal_hotload_inuse_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp);
    let sealed_dir = tmp.join("sealed");
    let dir_b = tmp.join("other");
    std::fs::create_dir_all(&sealed_dir).unwrap();
    std::fs::create_dir_all(&dir_b).unwrap();

    let lora_a = sealed_dir.join("sealed_a.lora.gguf");
    let lora_b = dir_b.join("second_b.lora.gguf");
    write_valid_lora_gguf(&lora_a, "qwen35", 32.0, 1.0);
    write_valid_lora_gguf(&lora_b, "qwen35", 32.0, 2.0);

    // Slow step delay so we can hold an active streaming request while attempting unload/eviction.
    let (addr, sched, srv) = start_mock_server(2, 1, 128, 32, 30, 30).await;
    sched.set_lora_hotload_config(zeal_server::lora_manager::LoraHotloadConfig {
        max_dynamic_loras: 1,
        allowed_roots: vec![tmp.clone()],
        require_awseal: false,
        awseal_bin: std::path::PathBuf::from("/usr/local/bin/awseal"),
        awseal_pubkey: None,
        admin_tokens: Vec::new(),
    });

    // If /usr/local/bin/awseal is installed, test REAL Ed25519 sign -> verify PASS -> 1-byte tamper -> 403!
    let awseal_path = std::path::Path::new("/usr/local/bin/awseal");
    if awseal_path.is_file() {
        let sign_status = std::process::Command::new(awseal_path)
            .arg("sign")
            .arg(&sealed_dir)
            .arg("--subject")
            .arg("zeal-integration-test")
            .output();
        if let Ok(out) = sign_status {
            if out.status.success() {
                let (st_ok, raw_ok) = http_post_raw(
                    addr,
                    "/v1/loras/load",
                    &[],
                    &json!({
                        "path": lora_a.to_str().unwrap(),
                        "verify_awseal": true
                    }),
                )
                .await;
                assert_eq!(
                    st_ok,
                    StatusCode::OK,
                    "signed dir should verify cleanly, body={}",
                    String::from_utf8_lossy(&raw_ok)
                );
                let ok_v: Value = serde_json::from_slice(&raw_ok).unwrap();
                assert_eq!(ok_v["awseal_verified"], true);
                let loaded_id = ok_v["id"].as_u64().unwrap();

                // Unload, tamper 1 byte of the sealed GGUF, and assert fail-closed 403!
                let (st_u, _) = http_delete_raw(addr, &format!("/v1/loras/{loaded_id}"), &[]).await;
                assert_eq!(st_u, StatusCode::OK);

                let mut bytes = std::fs::read(&lora_a).unwrap();
                let last = bytes.len() - 1;
                bytes[last] ^= 0xFF;
                std::fs::write(&lora_a, &bytes).unwrap();

                let (st_tamper, raw_t) = http_post_raw(
                    addr,
                    "/v1/loras/load",
                    &[],
                    &json!({
                        "path": lora_a.to_str().unwrap(),
                        "verify_awseal": true
                    }),
                )
                .await;
                assert_eq!(
                    st_tamper,
                    StatusCode::FORBIDDEN,
                    "tampered sealed dir MUST fail closed 403, body={}",
                    String::from_utf8_lossy(&raw_t)
                );
                // Rewrite valid GGUF for in-use test below
                write_valid_lora_gguf(&lora_a, "qwen35", 32.0, 1.0);
            }
        }
    }

    // Load lora_a into the single dynamic slot (cap=1)
    let (st, raw) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({ "path": lora_a.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st, StatusCode::OK);
    let id_a = serde_json::from_slice::<Value>(&raw).unwrap()["id"]
        .as_u64()
        .unwrap();

    // Launch an in-flight long generation using id_a
    let inflight = tokio::spawn(async move {
        http_post_raw(
            addr,
            "/v1/chat/completions",
            &[],
            &json!({
                "model": "aitherzeal-35b",
                "messages": [{"role": "user", "content": "[LONG_STREAM] hold lora"}],
                "max_tokens": 48,
                "lora": [{"id": id_a, "scale": 1.0}]
            }),
        )
        .await
    });

    // Give the request a moment to enter active decoding on the GPU scheduler thread
    tokio::time::sleep(Duration::from_millis(80)).await;

    // While id_a is in-use, DELETE must fail with 409 Conflict AND loading lora_b (cap=1) must fail 409!
    let (st_del_busy, raw_del_busy) =
        http_delete_raw(addr, &format!("/v1/loras/{id_a}"), &[]).await;
    assert_eq!(
        st_del_busy,
        StatusCode::CONFLICT,
        "cannot unload active in-use adapter, body={}",
        String::from_utf8_lossy(&raw_del_busy)
    );

    let (st_evict_busy, raw_evict_busy) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({ "path": lora_b.to_str().unwrap() }),
    )
    .await;
    assert_eq!(
        st_evict_busy,
        StatusCode::CONFLICT,
        "cannot evict active in-use adapter, body={}",
        String::from_utf8_lossy(&raw_evict_busy)
    );

    // Wait for in-flight request to complete cleanly
    let (st_inf, _) = inflight.await.unwrap();
    assert_eq!(st_inf, StatusCode::OK);

    // Now that id_a is idle, loading lora_b cleanly evicts id_a!
    let (st_evict_ok, raw_evict_ok) = http_post_raw(
        addr,
        "/v1/loras/load",
        &[],
        &json!({ "path": lora_b.to_str().unwrap() }),
    )
    .await;
    assert_eq!(st_evict_ok, StatusCode::OK);
    let ev_json: Value = serde_json::from_slice(&raw_evict_ok).unwrap();
    assert_eq!(ev_json["evicted_id"], id_a);

    srv.shutdown().await;
    sched.shutdown();
    let _ = std::fs::remove_dir_all(&tmp);
}

#[tokio::test]
async fn uniform_v1_bearer_auth_and_completions_and_gpu_drain_lease_release() {
    let (addr, sched, srv) = start_mock_server(4, 1, 128, 32, 1, 1).await;
    sched.set_lora_hotload_config(zeal_server::lora_manager::LoraHotloadConfig {
        max_dynamic_loras: 4,
        allowed_roots: Vec::new(),
        require_awseal: false,
        awseal_bin: std::path::PathBuf::from("/usr/local/bin/awseal"),
        awseal_pubkey: None,
        admin_tokens: vec!["zeal-v1-secret-token".to_string()],
    });

    // 1. /health remains accessible for liveness probes without auth
    let (st_health, _) = http_get_json(addr, "/health").await;
    assert_eq!(st_health, StatusCode::OK);

    // 2. Unauthenticated requests to /v1/* endpoints MUST fail closed with 401
    for path in ["/v1/models", "/v1/gpu/status", "/v1/worldmodel/status", "/v1/vision/reflex"] {
        let (st, _) = http_get_json(addr, path).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED, "GET {path} must require auth");
    }
    for (path, payload) in [
        (
            "/v1/chat/completions",
            json!({ "model": "aitherzeal-35b", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8 }),
        ),
        (
            "/v1/completions",
            json!({ "model": "aitherzeal-35b", "prompt": "Hello", "max_tokens": 8 }),
        ),
        ("/v1/gpu/drain", json!({ "ttl_s": 60 })),
        ("/v1/gpu/lease", json!({ "lease_token": "tok-1", "ttl_s": 60 })),
        ("/v1/gpu/release", json!({ "lease_token": "tok-1" })),
    ] {
        let (st, _) = http_post_raw(addr, path, &[], &payload).await;
        assert_eq!(st, StatusCode::UNAUTHORIZED, "POST {path} must require auth");
    }

    let auth = [("Authorization", "Bearer zeal-v1-secret-token")];

    // 3. Authenticated /v1/completions blocking JSON
    let (st_c, raw_c) = http_post_raw(
        addr,
        "/v1/completions",
        &auth,
        &json!({ "model": "aitherzeal-35b", "prompt": "Once upon a time", "max_tokens": 12 }),
    )
    .await;
    assert_eq!(st_c, StatusCode::OK, "body={}", String::from_utf8_lossy(&raw_c));
    let vc: Value = serde_json::from_slice(&raw_c).unwrap();
    assert_eq!(vc["object"], "text_completion");
    assert!(vc["choices"][0]["text"].is_string());

    // 4. Authenticated /v1/completions SSE streaming
    let (st_cs, raw_cs) = http_post_raw(
        addr,
        "/v1/completions",
        &auth,
        &json!({ "model": "aitherzeal-35b", "prompt": "Stream test", "max_tokens": 8, "stream": true }),
    )
    .await;
    assert_eq!(st_cs, StatusCode::OK);
    let sse_text = String::from_utf8_lossy(&raw_cs);
    assert!(sse_text.contains("\"object\":\"text_completion\""));
    assert!(sse_text.contains("data: [DONE]"));

    // 5. Authenticated /v1/gpu/drain -> conflict on competing /v1/gpu/lease -> /v1/gpu/release
    let (st_d, raw_d) = http_post_raw(
        addr,
        "/v1/gpu/drain",
        &auth,
        &json!({ "reason": "maintenance", "ttl_s": 120 }),
    )
    .await;
    assert_eq!(st_d, StatusCode::OK, "body={}", String::from_utf8_lossy(&raw_d));
    let vd: Value = serde_json::from_slice(&raw_d).unwrap();
    assert_eq!(vd["drained"], true);
    let tok = vd["lease_token"].as_str().unwrap().to_string();
    assert!(!tok.is_empty());

    let (st_conflict, _) = http_post_raw(
        addr,
        "/v1/gpu/lease",
        &auth,
        &json!({ "lease_token": "other-lease", "ttl_s": 60 }),
    )
    .await;
    assert_eq!(st_conflict, StatusCode::CONFLICT);

    let (st_rel, raw_rel) = http_post_raw(
        addr,
        "/v1/gpu/release",
        &auth,
        &json!({ "lease_token": tok }),
    )
    .await;
    assert_eq!(st_rel, StatusCode::OK, "body={}", String::from_utf8_lossy(&raw_rel));
    let vrel: Value = serde_json::from_slice(&raw_rel).unwrap();
    assert_eq!(vrel["drained"], false);

    // 6. Bind-security fail-closed validation
    assert!(zeal_server::config::validate_bind_security("127.0.0.1", false, false).is_ok());
    assert!(zeal_server::config::validate_bind_security("::1", false, false).is_ok());
    assert!(zeal_server::config::validate_bind_security("0.0.0.0", false, false).is_err());
    assert!(zeal_server::config::validate_bind_security("0.0.0.0", true, false).is_ok());
    assert!(zeal_server::config::validate_bind_security("0.0.0.0", false, true).is_ok());

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn native_rustls_https_listener_serves_verified_tls() {
    use rustls::pki_types::ServerName;

    let tmp = std::env::temp_dir().join(format!("zeal_tls_test_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(&tmp).unwrap();

    let cert = rcgen::generate_simple_self_signed(vec!["localhost".to_string()]).unwrap();
    let cert_pem = cert.cert.pem();
    let key_pem = cert.key_pair.serialize_pem();
    let cert_path = tmp.join("server.crt");
    let key_path = tmp.join("server.key");
    std::fs::write(&cert_path, &cert_pem).unwrap();
    std::fs::write(&key_path, &key_pem).unwrap();

    let backend = MockBackend::new(2, 4096, 128, KvQuant::Tq2, 1, 1, true);
    let tok = Arc::new(MockTokenizer::default());
    let cfg = SchedulerConfig {
        model_id: "aitherzeal-35b".to_string(),
        extra_aliases: vec!["aitherzeal-35b-v3".to_string()],
        prefill_chunk: 128,
        prefill_chunk_busy: 32,
        interactive_slots: 1,
        bg_prefill_share: 0.5,
        bg_prefill_share_interactive: 0.2,
        prefill_aging_tps: 64.0,
        spec: SpecConfig {
            enabled: false,
            drafter: "sam".to_string(),
            k: 4,
            min_ngram: 2,
            max_ngram: 4,
            max_batch: 1,
            idioms: false,
        },
        pkv: PkvConfig {
            enabled: true,
            max_entries: 4,
            min_tokens: 128,
        },
        loop_steer: LoopSteerConfig::default(),
    };
    let sched = ContinuousBatchScheduler::spawn(backend, tok, cfg);
    let state = Arc::new(AppState {
        scheduler: Arc::clone(&sched),
        nvml: Arc::new(NvmlReader::disabled()),
        worldmodel: None,
        stillness: None,
        reflex_vision: None,
    });
    let tls_cfg = zeal_server::http::TlsServerConfig {
        cert_path: cert_path.clone(),
        key_path,
        ca_path: None,
    };
    let srv = zeal_server::http::spawn_https_server("127.0.0.1:0", state, tls_cfg)
        .await
        .expect("spawn_https_server");

    let mut roots = rustls::RootCertStore::empty();
    for c in rustls_pemfile::certs(&mut std::io::BufReader::new(cert_pem.as_bytes())) {
        roots.add(c.unwrap()).unwrap();
    }
    let client_cfg = rustls::ClientConfig::builder_with_provider(Arc::new(
        rustls::crypto::ring::default_provider(),
    ))
    .with_safe_default_protocol_versions()
    .unwrap()
    .with_root_certificates(roots)
    .with_no_client_auth();
    let connector = tokio_rustls::TlsConnector::from(Arc::new(client_cfg));

    let tcp = TcpStream::connect(srv.local_addr).await.unwrap();
    let mut tls_stream = connector
        .connect(ServerName::try_from("localhost").unwrap(), tcp)
        .await
        .expect("TLS handshake");
    tls_stream
        .write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .await
        .unwrap();
    let mut resp_bytes = Vec::new();
    tls_stream.read_to_end(&mut resp_bytes).await.unwrap();
    let resp_str = String::from_utf8_lossy(&resp_bytes);
    assert!(resp_str.starts_with("HTTP/1.1 200 OK"), "resp={resp_str}");
    assert!(resp_str.contains("\"status\":\"ok\""), "resp={resp_str}");

    srv.shutdown().await;
    sched.shutdown();
    let _ = std::fs::remove_dir_all(&tmp);
}
