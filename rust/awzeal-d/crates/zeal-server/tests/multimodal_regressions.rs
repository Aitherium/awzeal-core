//! Gate 2 regression tests for audio edge validation, >30s chunking, and PrefixKV multimodal isolation.

use base64::Engine as _;
use bytes::Bytes;
use http::{Method, Request, StatusCode};
use http_body_util::{BodyExt, Full};
use hyper_util::client::legacy::Client;
use hyper_util::rt::TokioExecutor;
use serde_json::{Value, json};
use std::net::SocketAddr;
use std::sync::Arc;
use zeal_server::backend::{MockBackend, MockTokenizer};
use zeal_server::config::{KvQuant, PkvConfig, SpecConfig};
use zeal_server::http::{AppState, ServerHandle, spawn_http_server};
use zeal_server::loop_steer::LoopSteerConfig;
use zeal_server::nvml::NvmlReader;
use zeal_server::scheduler::{ContinuousBatchScheduler, SchedulerConfig};

async fn http_get_json(addr: SocketAddr, path: &str) -> (StatusCode, Value) {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let uri = format!("http://{addr}{path}");
    let resp = client.get(uri.parse().unwrap()).await.expect("GET failed");
    let status = resp.status();
    let body = resp.into_body().collect().await.unwrap().to_bytes();
    let val: Value = serde_json::from_slice(&body).expect("valid JSON");
    (status, val)
}

async fn http_post_raw(addr: SocketAddr, path: &str, payload: &Value) -> (StatusCode, Vec<u8>) {
    let client = Client::builder(TokioExecutor::new()).build_http::<Full<Bytes>>();
    let uri = format!("http://{addr}{path}");
    let body = serde_json::to_vec(payload).unwrap();
    let req = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(body)))
        .unwrap();
    let resp = client.request(req).await.expect("POST failed");
    let status = resp.status();
    let raw = resp.into_body().collect().await.unwrap().to_bytes().to_vec();
    (status, raw)
}

fn build_pcm16_wav(samples: &[i16], sr: u32, ch: u16) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_bytes as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
    wav.extend_from_slice(b"WAVEfmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&1u16.to_le_bytes());
    wav.extend_from_slice(&ch.to_le_bytes());
    wav.extend_from_slice(&sr.to_le_bytes());
    wav.extend_from_slice(&(sr * u32::from(ch) * 2).to_le_bytes());
    wav.extend_from_slice(&(ch * 2).to_le_bytes());
    wav.extend_from_slice(&16u16.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

fn sine_wav_b64(dur_s: f32, freq_hz: f32, sr: u32) -> String {
    let n = (dur_s * sr as f32) as usize;
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        let phase = 2.0 * std::f32::consts::PI * freq_hz * (i as f32) / (sr as f32);
        samples.push((phase.sin() * 8000.0) as i16);
    }
    base64::engine::general_purpose::STANDARD.encode(build_pcm16_wav(&samples, sr, 1))
}

async fn start_audio_mock_server(
    min_tokens: usize,
) -> (SocketAddr, Arc<ContinuousBatchScheduler>, ServerHandle) {
    let backend = MockBackend::new(4, 2048, 64, KvQuant::Tq2, 1, 1, true).with_audio(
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
        prefill_chunk: 128,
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
            min_tokens,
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
    (addr, sched, srv)
}

#[tokio::test]
async fn audio_validation_corrupt_wav_overlong_and_multichunk() {
    let (addr, sched, srv) = start_audio_mock_server(64).await;

    // 1. Corrupt WAV variants fail closed with 400 invalid_audio_input
    let non_riff = base64::engine::general_purpose::STANDARD.encode(b"NOT_RIFF_GARBAGE_BYTES_12345");
    let trunc_fmt = base64::engine::general_purpose::STANDARD
        .encode(b"RIFF\x20\x00\x00\x00WAVEfmt \x10\x00\x00\x00\x01\x00");
    let empty_wav = base64::engine::general_purpose::STANDARD.encode(build_pcm16_wav(&[], 16000, 1));
    let valid_1s = sine_wav_b64(1.0, 440.0, 16000);

    for (label, data, fmt) in [
        ("non_riff", non_riff.as_str(), "wav"),
        ("trunc_fmt", trunc_fmt.as_str(), "wav"),
        ("empty_wav", empty_wav.as_str(), "wav"),
        ("unsupported_mp3", valid_1s.as_str(), "mp3"),
    ] {
        let (st, raw) = http_post_raw(
            addr,
            "/v1/chat/completions",
            &json!({
                "model": "aitherzeal-35b",
                "max_tokens": 8,
                "messages": [{
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": data, "format": fmt}}]
                }]
            }),
        )
        .await;
        assert_eq!(st, StatusCode::BAD_REQUEST, "{label} should return 400");
        let err: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(err["error"]["code"], "invalid_audio_input", "{label} error code mismatch");
    }

    // 2. >300s audio clip (301s at 16 kHz) fails closed with 400 invalid_audio_input
    let over_300s = base64::engine::general_purpose::STANDARD
        .encode(build_pcm16_wav(&vec![0i16; 301 * 16000], 16000, 1));
    let (st_301, raw_301) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "aitherzeal-35b",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [{"type": "input_audio", "input_audio": {"data": over_300s, "format": "wav"}}]
            }]
        }),
    )
    .await;
    assert_eq!(st_301, StatusCode::BAD_REQUEST);
    let err_301: Value = serde_json::from_slice(&raw_301).unwrap();
    assert_eq!(err_301["error"]["code"], "invalid_audio_input");

    // 3. >30s audio clip (34s = 3400 frames -> 2 Whisper windows -> 425 tokens) succeeds
    let wav_34s = sine_wav_b64(34.0, 440.0, 16000);
    let (st_34, raw_34) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "aitherzeal-35b",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": "Summarize this long clip."},
                    {"type": "input_audio", "input_audio": {"data": wav_34s, "format": "wav"}}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st_34, StatusCode::OK);
    let resp_34: Value = serde_json::from_slice(&raw_34).unwrap();
    assert!(
        resp_34["usage"]["prompt_tokens"].as_u64().unwrap_or(0) >= 425,
        "expected >= 425 audio tokens for 34s clip, got {:?}",
        resp_34["usage"]
    );

    srv.shutdown().await;
    sched.shutdown();
}

#[tokio::test]
async fn pkv_multimodal_isolation_above_min_tokens_concurrent_and_text_seeded() {
    let (addr, sched, srv) = start_audio_mock_server(64).await;

    // Long prompt > min_tokens (64) so PrefixKV would trigger if multimodal bypass failed
    let long_prompt = "alpha beta gamma delta epsilon zeta eta theta ".repeat(20);
    let wav_440 = sine_wav_b64(0.5, 440.0, 16000);
    let wav_880 = sine_wav_b64(0.5, 880.0, 16000);

    // 1. Concurrent audio requests with identical long text prompt must never hit or insert PrefixKV
    let payload_a = json!({
        "model": "aitherzeal-35b",
        "max_tokens": 8,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": long_prompt},
                {"type": "input_audio", "input_audio": {"data": wav_440, "format": "wav"}}
            ]
        }]
    });
    let payload_b = json!({
        "model": "aitherzeal-35b",
        "max_tokens": 8,
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": long_prompt},
                {"type": "input_audio", "input_audio": {"data": wav_880, "format": "wav"}}
            ]
        }]
    });
    let req_a = http_post_raw(addr, "/v1/chat/completions", &payload_a);
    let req_b = http_post_raw(addr, "/v1/chat/completions", &payload_b);
    let ((st_a, raw_a), (st_b, raw_b)) = tokio::join!(req_a, req_b);
    assert_eq!(st_a, StatusCode::OK);
    assert_eq!(st_b, StatusCode::OK);
    let resp_a: Value = serde_json::from_slice(&raw_a).unwrap();
    let resp_b: Value = serde_json::from_slice(&raw_b).unwrap();
    assert_eq!(resp_a["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(resp_b["usage"]["prompt_tokens_details"]["cached_tokens"], 0);

    let (_, h_after_mm) = http_get_json(addr, "/health").await;
    assert_eq!(h_after_mm["audio"], true);
    assert_eq!(h_after_mm["audio_ready"], true);
    assert_eq!(h_after_mm["scheduler"]["prefix_kv"]["policy_hits"], 0);
    assert_eq!(h_after_mm["scheduler"]["prefix_kv"]["policy_inserts"], 0);

    // 2. Seed PrefixKV with an identical long text-only prompt (>64 tokens)
    let (st_txt, _) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "aitherzeal-35b",
            "max_tokens": 8,
            "messages": [{"role": "user", "content": long_prompt}]
        }),
    )
    .await;
    assert_eq!(st_txt, StatusCode::OK);
    let (_, h_after_txt) = http_get_json(addr, "/health").await;
    assert!(
        h_after_txt["scheduler"]["prefix_kv"]["policy_inserts"].as_u64().unwrap() >= 1,
        "text-only prompt >= min_tokens should populate PrefixKV: {:?}",
        h_after_txt["scheduler"]["prefix_kv"]
    );

    // 3. Subsequent multimodal request with same long text MUST still bypass PrefixKV (0 cached tokens, 0 hits)
    let (st_mm2, raw_mm2) = http_post_raw(
        addr,
        "/v1/chat/completions",
        &json!({
            "model": "aitherzeal-35b",
            "max_tokens": 8,
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": long_prompt},
                    {"type": "input_audio", "input_audio": {"data": wav_440, "format": "wav"}}
                ]
            }]
        }),
    )
    .await;
    assert_eq!(st_mm2, StatusCode::OK);
    let resp_mm2: Value = serde_json::from_slice(&raw_mm2).unwrap();
    assert_eq!(resp_mm2["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    let (_, h_final) = http_get_json(addr, "/health").await;
    assert_eq!(h_final["scheduler"]["prefix_kv"]["policy_hits"], 0);

    srv.shutdown().await;
    sched.shutdown();
}
