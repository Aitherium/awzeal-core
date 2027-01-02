//! Async Tokio + Hyper HTTP/1.1 inference server implementing drop-in OpenAI endpoints
//! plus Plane 1 telemetry (`/v1/plane/status`, `/v1/plane/flux`).
//!
//! Zero Tokio locks ever block the GPU scheduler thread; client disconnects immediately
//! trigger request cancellation via `CancelOnDrop` (both blocking and SSE streaming).

use crate::backend::{
    MOE_TOPK_DEFAULT, MOE_TOPK_MAX, MOE_TOPK_MIN, MoeRoutingConfig, SamplingParams,
    message_contains_vision_input,
};
use crate::ephemeral_recall::{
    EphemeralRecallSummary, SurprisalSpan, build_prompt_with_ephemeral_recall,
    extract_surprisal_spans, parse_recall_context,
};
use crate::lora_manager::{LoraLoadRequest, check_admin_auth};
use crate::train_plane::{
    TrainKlProbeRequest, TrainPlaneCoordinator, TrainResumeRequest, TrainYieldRequest,
};
use crate::nvml::NvmlReader;
use crate::reflex_vision::{EYE_PATCH_BYTES, ReflexVisionRuntime};
use crate::stillness::StillnessRuntime;
use crate::worldmodel::WorldModelRuntime;
use crate::priority::parse_request_priority;
use crate::scheduler::{ContinuousBatchScheduler, DoneStats, StreamEvent, SubmitParams};
use crate::stream_parser::{ParsedDelta, StreamDeltaParser, extract_reasoning_and_tool_calls};
use bytes::Bytes;
use futures_util::stream;
use http::{HeaderMap, Method, Request, Response, StatusCode, header};
use http_body_util::{BodyExt, Full, StreamBody, combinators::BoxBody};
use hyper::body::{Frame, Incoming};
use hyper::service::service_fn;
use hyper_util::rt::TokioIo;
use hyper::server::conn::http1;
use serde_json::{Map, Value, json};
use std::collections::HashMap;
use std::convert::Infallible;
use std::net::SocketAddr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use uuid::Uuid;

pub type RespBody = BoxBody<Bytes, Infallible>;

pub struct AppState {
    pub scheduler: Arc<ContinuousBatchScheduler>,
    pub nvml: Arc<NvmlReader>,
    pub worldmodel: Option<Arc<WorldModelRuntime>>,
    pub stillness: Option<Arc<StillnessRuntime>>,
    pub reflex_vision: Option<Arc<ReflexVisionRuntime>>,
}

/// Drops immediately on TCP disconnect / future cancellation -> frees GPU slot on next tick.
struct CancelOnDrop {
    flag: Arc<AtomicBool>,
    armed: bool,
}

impl CancelOnDrop {
    fn new(flag: Arc<AtomicBool>) -> Self {
        Self { flag, armed: true }
    }
    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if self.armed {
            self.flag.store(true, Ordering::Release);
        }
    }
}

fn json_response(status: StatusCode, body: &Value) -> Response<RespBody> {
    let raw = serde_json::to_vec(body).unwrap_or_else(|_| b"{}".to_vec());
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::CONTENT_LENGTH, raw.len())
        .body(Full::new(Bytes::from(raw)).boxed())
        .unwrap()
}

fn parse_query(query: Option<&str>) -> HashMap<String, String> {
    let mut map = HashMap::new();
    let Some(q) = query else {
        return map;
    };
    for pair in q.split('&') {
        if pair.is_empty() {
            continue;
        }
        if let Some((k, v)) = pair.split_once('=') {
            map.insert(k.to_string(), v.to_string());
        } else {
            map.insert(pair.to_string(), String::new());
        }
    }
    map
}

fn unix_now_i64() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn sse_data_frame(obj: &Value) -> Bytes {
    let s = serde_json::to_string(obj).unwrap_or_else(|_| "{}".to_string());
    Bytes::from(format!("data: {s}\n\n"))
}

pub async fn handle_request(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Result<Response<RespBody>, Infallible> {
    let method = req.method().clone();
    let path = req.uri().path().to_string();
    let query = req.uri().query().map(str::to_string);
    let headers = req.headers().clone();

    let is_public_health = method == Method::GET && matches!(path.as_str(), "/health" | "/healthz");
    if !is_public_health {
        let cfg = state.scheduler.lora_hotload_config();
        if let Err((status, msg)) = check_admin_auth(&headers, &cfg.admin_tokens) {
            return Ok(json_response(
                status,
                &json!({
                    "ok": false,
                    "error": {
                        "type": "authentication_error",
                        "message": msg,
                    }
                }),
            ));
        }
    }

    let resp = match (method, path.as_str()) {
        (Method::GET, "/health" | "/healthz") => handle_health(&state),
        (Method::GET, "/v1/models" | "/models") => handle_models(&state),
        (Method::GET, "/props") => handle_props(&state),
        (Method::GET, "/slots") => handle_slots(&state),
        (Method::GET, "/lora-adapters") => handle_get_lora_adapters(&state),
        (Method::POST, "/lora-adapters") => handle_post_lora_adapters(req, &headers, state).await,
        (Method::POST, "/v1/loras/load") => handle_post_v1_lora_load(req, &headers, state).await,
        (Method::DELETE, p) if p.starts_with("/v1/loras/") => {
            handle_delete_v1_lora(p, &headers, state).await
        }
        (Method::GET, "/v1/train/status") => handle_get_v1_train_status(&state),
        (Method::POST, "/v1/train/yield") => handle_post_v1_train_yield(req, &headers, state).await,
        (Method::POST, "/v1/train/resume") => {
            handle_post_v1_train_resume(req, &headers, state).await
        }
        (Method::POST, "/v1/train/kl-probe") => {
            handle_post_v1_train_kl_probe(req, &headers, state).await
        }
        (Method::GET, "/v1/gpu/status") => handle_get_v1_gpu_status(&state),
        (Method::POST, "/v1/gpu/drain") => handle_post_v1_gpu_drain(req, &headers, state, true).await,
        (Method::POST, "/v1/gpu/lease") => handle_post_v1_gpu_drain(req, &headers, state, false).await,
        (Method::POST, "/v1/gpu/release") => handle_post_v1_gpu_release(req, &headers, state).await,
        (Method::GET, "/v1/usage" | "/usage") => handle_usage(&state, query.as_deref()),
        (Method::GET, "/v1/scheduler/status" | "/scheduler") => handle_scheduler_status(&state),
        (Method::GET, "/v1/compute/status") => handle_compute_status(&state),
        (Method::GET, "/v1/plane/status") => handle_plane_status(&state),
        (Method::GET, "/v1/plane/flux" | "/v1/flux/events") => {
            handle_plane_flux(&state, query.as_deref(), &headers)
        }
        (Method::GET, "/llm/queue/detail") => handle_queue_detail(&state),
        (Method::GET, "/llm/backend-health") => handle_backend_health(&state),
        (Method::POST, "/v1/chat/completions" | "/chat/completions") => {
            handle_chat_completions(req, headers, state).await
        }
        (Method::POST, "/v1/completions" | "/completions") => {
            handle_completions(req, headers, state).await
        }
        (Method::POST, "/v1/worldmodel/rollout") => handle_worldmodel_rollout(req, state).await,
        (Method::GET, "/v1/worldmodel/status") => handle_worldmodel_status(&state),
        (Method::POST, "/v1/worldmodel/unload") => handle_worldmodel_unload(&state),
        (Method::POST, "/v1/worldmodel/reload") => handle_worldmodel_reload(state).await,
        (Method::GET, "/v1/stillness/status") => handle_stillness_status(&state),
        (Method::POST, "/v1/stillness/eval") => handle_stillness_eval(req, state).await,
        (Method::GET, "/v1/vision/reflex") => handle_reflex_status(&state),
        (Method::POST, "/v1/vision/reflex") => handle_reflex_infer_json(req, state).await,
        (Method::POST, "/v1/vision/reflex/raw") => {
            handle_reflex_infer_raw(req, query.as_deref(), &headers, state).await
        }
        (Method::POST, "/v1/vision/reflex/adapt") => handle_reflex_adapt(req, state).await,
        (Method::POST, "/v1/vision/reflex/reset") => handle_reflex_reset(&state),
        _ => json_response(
            StatusCode::NOT_FOUND,
            &json!({ "error": format!("Unknown path: {path}") }),
        ),
    };
    Ok(resp)
}

fn handle_health(state: &AppState) -> Response<RespBody> {
    let sched = &state.scheduler;
    let info = &sched.engine_info;
    let snap = sched.snapshot();
    let gpu = state.nvml.read();
    let active_slots = snap.slots.iter().filter(|s| s.is_processing).count();
    let (kv_k, kv_v) = info.kv_quant.kv_format_pair();
    let gib = (1024u64 * 1024 * 1024) as f64;
    let round3 = |x: f64| (x * 1000.0).round() / 1000.0;

    let prefill_tps = if snap.stats.prefill_gpu_s > 0.1 && snap.stats.prefill_tokens >= 64 {
        snap.stats.prefill_tokens as f64 / snap.stats.prefill_gpu_s
    } else {
        snap.last_prefill_tps
    };

    let kv_pool_critical = snap.kv_pages_total < 64
        || (snap.kv_pages_total > 0 && snap.kv_pages_used >= snap.kv_pages_total && active_slots == 0);
    let kv_pool_healthy = !kv_pool_critical && snap.kv_pages_total >= info.n_slots.max(1) * 32;
    let http_status = if kv_pool_critical {
        StatusCode::SERVICE_UNAVAILABLE
    } else {
        StatusCode::OK
    };

    json_response(
        http_status,
        &json!({
            "status": if kv_pool_critical { "degraded" } else { "ok" },
            "kv_pool_healthy": kv_pool_healthy,
            "engine": info.engine_name,
            "runtime": "rust-awzeal-d",
            "model": sched.model_id,
            "gguf": info.gguf_basename,
            "mmproj": info.mmproj_basename,
            "vision": info.vision_ready,
            "vision_ready": info.vision_ready,
            "mmproj_is_pixtral": info.mmproj_is_pixtral,
            "mmproj_vram_mib": ((info.mmproj_vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
            "audioproj": info.audio_proj_basename,
            "audio": info.audio_ready,
            "audio_ready": info.audio_ready,
            "audioproj_vram_mib": ((info.audio_vram_bytes as f64 / (1024.0 * 1024.0)) * 10.0).round() / 10.0,
            "exp_type": info.exp_type,
            "gpu_exp_layers": info.gpu_exp_layers,
            "gpu_weights_gib": round3(info.gpu_weights_bytes as f64 / gib),
            "mtp_ready": info.mtp_ready,
            "mtp_weights_gib": round3(info.mtp_weights_bytes as f64 / gib),
            "dflash2_ready": info.dflash2_ready,
            "dflash2_weights_gib": round3(info.dflash2_weights_bytes as f64 / gib),
            "dflash2_quant_mode": info.dflash2_quant_mode,
            "worldmodel_ready": state.worldmodel.is_some(),
            "stillness_ready": state.stillness.is_some(),
            "reflex_vision_ready": state.reflex_vision.is_some(),
            "reflex_vision_adapted": state.reflex_vision.as_ref().map(|r| r.status().adapted).unwrap_or(false),
            "reflex_vision_vram_mib": 0.0,
            "reflex_fovea": state.reflex_vision.as_ref().map(|r| r.status().fovea),
            "worldmodel_loaded": state.worldmodel.as_ref().map(|w| w.status().loaded).unwrap_or(false),
            "worldmodel_vram_mib": state.worldmodel.as_ref().map(|w| w.status().vram_mb).unwrap_or(0.0),
            "worldmodel_arch": state.worldmodel.as_ref().map(|w| w.status().arch).unwrap_or("none"),
            "worldmodel_rollouts_total": state.worldmodel.as_ref().map(|w| w.status().total_rollouts).unwrap_or(0),
            "ple_mode": info.ple_mode,
            "ple_type": info.ple_type,
            "ple_file": info.ple_file,
            "ple_table_gib": round3(info.ple_table_bytes as f64 / gib),
            "ple_ram_gib": round3(info.ple_ram_bytes as f64 / gib),
            "ple_vram_bytes": 0,
            "ple_io": snap.ple_io,
            "cuda_graph": info.cuda_graph,
            "max_ctx": info.max_ctx,
            "n_slots": info.n_slots,
            "active_slots": active_slots,
            "kv_quant": info.kv_quant.as_str(),
            "kv_k_format": kv_k,
            "kv_v_format": kv_v,
            "kv_bytes_per_page": info.kv_bytes_per_page,
            "kv_bytes_per_token": info.kv_bytes_per_page / 64,
            "kv_pool_gib": round3((snap.kv_pages_total * info.kv_bytes_per_page) as f64 / gib),
            "kv_gib_at_1m_ctx": round3((16384 * info.kv_bytes_per_page) as f64 / gib),
            "kv_pages_used": snap.kv_pages_used,
            "kv_pages_total": snap.kv_pages_total,
            "kv_tokens_capacity": snap.kv_pages_total * 64,
            "qsa_sparse_indexer": true,
            "sampling_features": [
                "temperature", "top_p", "top_k", "min_p",
                "repetition_penalty", "presence_penalty", "frequency_penalty", "seed"
            ],
            "moe_routing": {
                "dynamic_per_request": info.moe_routing_supported,
                "default_top_k": info.default_moe_routing.top_k,
                "default_eq4_rescale": info.default_moe_routing.eq4_rescale,
                "default_mode": info.default_moe_routing.mode_label(),
                "active_top_k": snap.active_moe_routing.top_k,
                "active_eq4_rescale": snap.active_moe_routing.eq4_rescale,
                "active_mode": snap.active_moe_routing.mode_label(),
                "trained_top_k": MOE_TOPK_DEFAULT,
                "min_top_k": MOE_TOPK_MIN,
                "max_top_k": MOE_TOPK_MAX.min(info.n_experts.max(1) as i32),
                "supported_modes": [
                    { "name": "fast", "moe_top_k": 8, "moe_eq4_rescale": false },
                    { "name": "eq4_high_effort", "moe_top_k": 16, "moe_eq4_rescale": true },
                    { "name": "custom", "moe_top_k_range": [MOE_TOPK_MIN, MOE_TOPK_MAX.min(info.n_experts.max(1) as i32)], "moe_eq4_rescale": [false, true] }
                ],
                "request_fields": ["moe_top_k", "moe_eq4_rescale"],
                "request_headers": ["X-Awzeal-MoE-TopK", "X-Awzeal-MoE-Eq4"],
            },
            "hadamard_block": info.hadamard_block,
            "quant_policy": info.quant_policy,
            "loop_steer": snap.loop_steer,
            "last_single_tps": snap.last_single_tps,
            "last_batch_tps": snap.last_batch_tps,
            "last_batch_size": snap.last_batch_size,
            "requests_served": snap.stats.requests_served,
            "uptime_s": sched.uptime_s(),
            "gpu": gpu,
            "usage_72h": sched.usage.summary(72.0, snap.last_single_tps, prefill_tps),
            "scheduler": sched.scheduler_status_json(),
        }),
    )
}

fn handle_models(state: &AppState) -> Response<RespBody> {
    let sched = &state.scheduler;
    let created = sched.started_unix_s as i64;
    let mut ids = Vec::with_capacity(1 + sched.extra_aliases.len());
    ids.push(sched.model_id.as_str());
    for a in &sched.extra_aliases {
        ids.push(a.as_str());
    }
    let data: Vec<Value> = ids
        .into_iter()
        .map(|mid| {
            json!({
                "id": mid,
                "object": "model",
                "created": created,
                "owned_by": "aitherium-awzeal",
            })
        })
        .collect();
    json_response(
        StatusCode::OK,
        &json!({
            "object": "list",
            "data": data,
        }),
    )
}

fn handle_props(state: &AppState) -> Response<RespBody> {
    let sched = &state.scheduler;
    json_response(
        StatusCode::OK,
        &json!({
            "model_alias": sched.model_id,
            "total_slots": sched.engine_info.n_slots,
            "default_generation_settings": {
                "n_ctx": sched.engine_info.max_ctx,
            },
            "lora_supported": sched.engine_info.lora_supported,
            "lora_cuda_graph": sched.engine_info.cuda_graph && sched.engine_info.lora_supported,
            "prefix_kv_cache": if sched.engine_info.pkv_lora_keyed {
                "lora_keyed"
            } else {
                "bypassed_when_lora_active"
            },
        }),
    )
}

fn handle_get_lora_adapters(state: &AppState) -> Response<RespBody> {
    let adapters = state.scheduler.list_lora_adapters();
    json_response(StatusCode::OK, &json!(adapters))
}

async fn handle_post_lora_adapters(
    req: Request<Incoming>,
    headers: &HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let cfg = state.scheduler.lora_hotload_config();
    if let Err((status, msg)) = check_admin_auth(headers, &cfg.admin_tokens) {
        return json_response(status, &json!({ "ok": false, "error": msg }));
    }
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: Value = if raw.is_empty() {
        json!([])
    } else {
        match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    &json!({ "error": format!("Invalid JSON: {e}") }),
                );
            }
        }
    };
    let Some(arr) = parsed.as_array() else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "error": "Expected JSON list of {id, scale} objects" }),
        );
    };
    let mut updates: Vec<(usize, f32)> = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else {
            continue;
        };
        let Some(aid_u64) = obj.get("id").and_then(Value::as_u64) else {
            continue;
        };
        let scale = obj
            .get("scale")
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        updates.push((aid_u64 as usize, scale));
    }
    match state.scheduler.set_default_lora_scales(&updates) {
        Ok(updated) => json_response(StatusCode::OK, &json!(updated)),
        Err(msg) => json_response(StatusCode::BAD_REQUEST, &json!({ "error": msg })),
    }
}

async fn handle_post_v1_lora_load(
    req: Request<Incoming>,
    headers: &HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let cfg = state.scheduler.lora_hotload_config();
    if let Err((status, msg)) = check_admin_auth(headers, &cfg.admin_tokens) {
        return json_response(status, &json!({ "ok": false, "error": msg }));
    }

    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: LoraLoadRequest = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Invalid JSON body: {e}") }),
            );
        }
    };

    match state.scheduler.hotload_lora(parsed).await {
        Ok(resp) => json_response(StatusCode::OK, &json!(resp)),
        Err((status, msg)) => json_response(status, &json!({ "ok": false, "error": msg })),
    }
}

async fn handle_delete_v1_lora(
    path: &str,
    headers: &HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let cfg = state.scheduler.lora_hotload_config();
    if let Err((status, msg)) = check_admin_auth(headers, &cfg.admin_tokens) {
        return json_response(status, &json!({ "ok": false, "error": msg }));
    }

    let id_str = path.trim_start_matches("/v1/loras/").trim_end_matches('/');
    if id_str.is_empty() || id_str.contains('/') {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "ok": false, "error": format!("Invalid LoRA adapter id path: {path}") }),
        );
    }
    let Ok(id) = id_str.parse::<usize>() else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "ok": false, "error": format!("Invalid integer LoRA adapter id: '{id_str}'") }),
        );
    };

    match state.scheduler.unload_lora(id).await {
        Ok(resp) => json_response(StatusCode::OK, &json!(resp)),
        Err((status, msg)) => json_response(status, &json!({ "ok": false, "error": msg })),
    }
}

fn handle_get_v1_train_status(state: &AppState) -> Response<RespBody> {
    let st = state.scheduler.train_plane().status();
    let nv = state.nvml.read();
    let loras = state.scheduler.list_lora_adapters();
    let vram_free_mb = match (nv.vram_total_mb, nv.vram_used_mb) {
        (Some(tot), Some(used)) => Some((tot - used).max(0.0)),
        _ => None,
    };
    json_response(
        StatusCode::OK,
        &json!({
            "ok": true,
            "yield": st,
            "loaded_loras": loras.len(),
            "nvml": {
                "available": nv.nvml_available,
                "gpu_name": nv.gpu_name,
                "vram_used_mb": nv.vram_used_mb,
                "vram_total_mb": nv.vram_total_mb,
                "vram_free_mb": vram_free_mb,
            },
        }),
    )
}

async fn handle_post_v1_train_yield(
    req: Request<Incoming>,
    headers: &HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let cfg = state.scheduler.lora_hotload_config();
    if let Err((status, msg)) = check_admin_auth(headers, &cfg.admin_tokens) {
        return json_response(status, &json!({ "ok": false, "error": msg }));
    }
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: TrainYieldRequest = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Invalid JSON body: {e}") }),
            );
        }
    };
    match state.scheduler.train_plane().acquire_yield(parsed) {
        Ok(st) => json_response(StatusCode::OK, &json!({ "ok": true, "yield": st })),
        Err((code, msg)) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::CONFLICT);
            json_response(status, &json!({ "ok": false, "error": msg }))
        }
    }
}

async fn handle_post_v1_train_resume(
    req: Request<Incoming>,
    headers: &HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let cfg = state.scheduler.lora_hotload_config();
    if let Err((status, msg)) = check_admin_auth(headers, &cfg.admin_tokens) {
        return json_response(status, &json!({ "ok": false, "error": msg }));
    }
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: TrainResumeRequest = if raw.is_empty() {
        TrainResumeRequest {
            lease_token: String::new(),
            force: false,
        }
    } else {
        match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    &json!({ "ok": false, "error": format!("Invalid JSON body: {e}") }),
                );
            }
        }
    };
    match state.scheduler.train_plane().release_yield(parsed) {
        Ok(st) => json_response(StatusCode::OK, &json!({ "ok": true, "yield": st })),
        Err((code, msg)) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::CONFLICT);
            json_response(status, &json!({ "ok": false, "error": msg }))
        }
    }
}

async fn handle_post_v1_train_kl_probe(
    req: Request<Incoming>,
    headers: &HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let cfg = state.scheduler.lora_hotload_config();
    if let Err((status, msg)) = check_admin_auth(headers, &cfg.admin_tokens) {
        return json_response(status, &json!({ "ok": false, "error": msg }));
    }
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: TrainKlProbeRequest = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Invalid JSON body: {e}") }),
            );
        }
    };
    match TrainPlaneCoordinator::evaluate_kl_probe(&parsed) {
        Ok(verdict) => json_response(StatusCode::OK, &json!({ "ok": true, "verdict": verdict })),
        Err(msg) => json_response(StatusCode::BAD_REQUEST, &json!({ "ok": false, "error": msg })),
    }
}

fn handle_get_v1_gpu_status(state: &AppState) -> Response<RespBody> {
    let st = state.scheduler.train_plane().status();
    let nv = state.nvml.read();
    let vram_free_mb = match (nv.vram_total_mb, nv.vram_used_mb) {
        (Some(tot), Some(used)) => Some((tot - used).max(0.0)),
        _ => None,
    };
    json_response(
        StatusCode::OK,
        &json!({
            "ok": true,
            "drained": st.yielded,
            "lease_token": st.lease_token,
            "ttl_remaining_s": st.ttl_remaining_s,
            "yield": st,
            "nvml": {
                "available": nv.nvml_available,
                "gpu_name": nv.gpu_name,
                "vram_used_mb": nv.vram_used_mb,
                "vram_total_mb": nv.vram_total_mb,
                "vram_free_mb": vram_free_mb,
            },
        }),
    )
}

async fn handle_post_v1_gpu_drain(
    req: Request<Incoming>,
    headers: &HeaderMap,
    state: Arc<AppState>,
    allow_auto_token: bool,
) -> Response<RespBody> {
    let cfg = state.scheduler.lora_hotload_config();
    if let Err((status, msg)) = check_admin_auth(headers, &cfg.admin_tokens) {
        return json_response(status, &json!({ "ok": false, "error": msg }));
    }
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let val: Value = if raw.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    &json!({ "ok": false, "error": format!("Invalid JSON body: {e}") }),
                );
            }
        }
    };
    let lease_token = val
        .get("lease_token")
        .or_else(|| val.get("token"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| {
            if allow_auto_token {
                format!("drain-{}", &Uuid::new_v4().simple().to_string()[..12])
            } else {
                String::new()
            }
        });
    let job_id = val
        .get("job_id")
        .or_else(|| val.get("owner"))
        .and_then(Value::as_str)
        .unwrap_or(if allow_auto_token { "gpu-drain" } else { "gpu-lease" })
        .to_string();
    let reason = val
        .get("reason")
        .and_then(Value::as_str)
        .unwrap_or(if allow_auto_token { "gpu_drain" } else { "gpu_lease" })
        .to_string();
    let ttl_s = val
        .get("ttl_s")
        .or_else(|| val.get("ttl_seconds"))
        .and_then(Value::as_u64);

    let yreq = TrainYieldRequest {
        lease_token,
        job_id,
        reason,
        ttl_s,
    };
    match state.scheduler.train_plane().acquire_yield(yreq) {
        Ok(st) => json_response(
            StatusCode::OK,
            &json!({
                "ok": true,
                "drained": st.yielded,
                "lease_token": st.lease_token,
                "ttl_remaining_s": st.ttl_remaining_s,
                "yield": st,
            }),
        ),
        Err((code, msg)) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::CONFLICT);
            json_response(status, &json!({ "ok": false, "error": msg }))
        }
    }
}

async fn handle_post_v1_gpu_release(
    req: Request<Incoming>,
    headers: &HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let cfg = state.scheduler.lora_hotload_config();
    if let Err((status, msg)) = check_admin_auth(headers, &cfg.admin_tokens) {
        return json_response(status, &json!({ "ok": false, "error": msg }));
    }
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: TrainResumeRequest = if raw.is_empty() {
        TrainResumeRequest {
            lease_token: String::new(),
            force: false,
        }
    } else {
        match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    &json!({ "ok": false, "error": format!("Invalid JSON body: {e}") }),
                );
            }
        }
    };
    match state.scheduler.train_plane().release_yield(parsed) {
        Ok(st) => json_response(
            StatusCode::OK,
            &json!({
                "ok": true,
                "drained": st.yielded,
                "yield": st,
            }),
        ),
        Err((code, msg)) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::CONFLICT);
            json_response(status, &json!({ "ok": false, "error": msg }))
        }
    }
}

async fn handle_completions(
    req: Request<Incoming>,
    headers: HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let raw_bytes = match req.into_body().collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let body_val: Value = match serde_json::from_slice(&raw_bytes) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": format!("Invalid JSON: {e}") }),
            );
        }
    };
    let Some(body) = body_val.as_object() else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "error": "JSON body must be an object" }),
        );
    };

    let prompt_text = match body.get("prompt") {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(arr)) => {
            let mut parts = Vec::with_capacity(arr.len());
            for item in arr {
                if let Some(s) = item.as_str() {
                    parts.push(s);
                }
            }
            parts.join("\n")
        }
        _ => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": "prompt string is required" }),
            );
        }
    };
    if prompt_text.is_empty() {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "error": "prompt must not be empty" }),
        );
    }

    let max_tokens = body
        .get("max_tokens")
        .and_then(Value::as_u64)
        .map(|n| n as usize)
        .unwrap_or(256)
        .clamp(1, 32768);
    let temperature = body
        .get("temperature")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let top_p = body
        .get("top_p")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.95);
    let top_k = body
        .get("top_k")
        .and_then(Value::as_i64)
        .map(|v| v as i32)
        .unwrap_or(40);
    let min_p = body
        .get("min_p")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let repetition_penalty = body
        .get("repetition_penalty")
        .or_else(|| body.get("repeat_penalty"))
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(1.0);
    let presence_penalty = body
        .get("presence_penalty")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let frequency_penalty = body
        .get("frequency_penalty")
        .and_then(Value::as_f64)
        .map(|v| v as f32)
        .unwrap_or(0.0);
    let seed = body.get("seed").and_then(Value::as_u64);
    let echo = body.get("echo").and_then(Value::as_bool).unwrap_or(false);
    let stream_flag = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let stop_strs = match body.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .collect(),
        _ => Vec::new(),
    };
    let priority = parse_request_priority(&headers, Some(&body_val));
    let moe_routing = match parse_request_moe_routing(
        &headers,
        body,
        state.scheduler.engine_info.default_moe_routing,
        state.scheduler.engine_info.n_experts,
    ) {
        Ok(m) => m,
        Err(msg) => return json_response(StatusCode::BAD_REQUEST, &json!({ "error": msg })),
    };

    let prompt_ids = state.scheduler.tokenizer.encode(&prompt_text);
    let cid = format!("cmpl-{}", &Uuid::new_v4().simple().to_string()[..16]);
    let created = unix_now_i64();
    let model_id = state.scheduler.model_id.clone();

    let handle = state.scheduler.submit(SubmitParams {
        prompt_ids,
        max_new_tokens: max_tokens,
        sampling: SamplingParams {
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            seed,
            logit_biases: Vec::new(),
        },
        stop_strs,
        priority,
        vision: None,
        audio: None,
        lora_scales: Vec::new(),
        moe_routing,
        enable_thinking: false,
        loop_steer_enabled: false,
        pkv_max_snap_pos: None,
    });

    if !stream_flag {
        let mut guard = CancelOnDrop::new(Arc::clone(&handle.cancelled));
        let mut rx = handle.rx;
        let mut err_msg: Option<String> = None;
        let mut done_stats: Option<DoneStats> = None;
        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Delta(_) => {}
                StreamEvent::Error(e) => err_msg = Some(e),
                StreamEvent::Done(st) => {
                    done_stats = Some(st);
                    break;
                }
            }
        }
        guard.disarm();
        if let Some(e) = err_msg {
            return json_response(StatusCode::SERVICE_UNAVAILABLE, &json!({ "error": e }));
        }
        let stats = done_stats.unwrap_or(DoneStats {
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_tps: 0.0,
            ttft_ms: 0.0,
            finish_reason: "stop".to_string(),
            text: String::new(),
            loop_steer: crate::loop_steer::LoopSteerSummary::default(),
        });
        let out_text = if echo {
            format!("{prompt_text}{}", stats.text)
        } else {
            stats.text
        };
        return json_response(
            StatusCode::OK,
            &json!({
                "id": cid,
                "object": "text_completion",
                "created": created,
                "model": model_id,
                "choices": [{
                    "text": out_text,
                    "index": 0,
                    "logprobs": Value::Null,
                    "finish_reason": stats.finish_reason,
                }],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                },
            }),
        );
    }

    // SSE streaming for /v1/completions
    struct CmplStreamState {
        rx: tokio::sync::mpsc::Receiver<StreamEvent>,
        guard: CancelOnDrop,
        cid: String,
        created: i64,
        model_id: String,
        done: bool,
        queued: std::collections::VecDeque<Bytes>,
    }

    let mut queued = std::collections::VecDeque::new();
    if echo {
        let echo_chunk = json!({
            "id": cid,
            "object": "text_completion",
            "created": created,
            "model": model_id,
            "choices": [{
                "text": prompt_text,
                "index": 0,
                "logprobs": Value::Null,
                "finish_reason": Value::Null,
            }],
        });
        queued.push_back(sse_data_frame(&echo_chunk));
    }

    let init = CmplStreamState {
        rx: handle.rx,
        guard: CancelOnDrop::new(Arc::clone(&handle.cancelled)),
        cid,
        created,
        model_id,
        done: false,
        queued,
    };

    let event_stream = stream::unfold(init, |mut st| async move {
        loop {
            if let Some(frame) = st.queued.pop_front() {
                return Some((Ok::<Frame<Bytes>, Infallible>(Frame::data(frame)), st));
            }
            if st.done {
                return None;
            }
            match st.rx.recv().await {
                Some(StreamEvent::Delta(delta)) => {
                    if !delta.is_empty() {
                        let chunk = json!({
                            "id": st.cid,
                            "object": "text_completion",
                            "created": st.created,
                            "model": st.model_id,
                            "choices": [{
                                "text": delta,
                                "index": 0,
                                "logprobs": Value::Null,
                                "finish_reason": Value::Null,
                            }],
                        });
                        st.queued.push_back(sse_data_frame(&chunk));
                    }
                }
                Some(StreamEvent::Error(e)) => {
                    st.done = true;
                    st.guard.disarm();
                    st.queued.push_back(sse_data_frame(&json!({ "error": e })));
                    st.queued
                        .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                }
                Some(StreamEvent::Done(stats)) => {
                    st.done = true;
                    st.guard.disarm();
                    let final_chunk = json!({
                        "id": st.cid,
                        "object": "text_completion",
                        "created": st.created,
                        "model": st.model_id,
                        "choices": [{
                            "text": "",
                            "index": 0,
                            "logprobs": Value::Null,
                            "finish_reason": stats.finish_reason,
                        }],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                        },
                    });
                    st.queued.push_back(sse_data_frame(&final_chunk));
                    st.queued
                        .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                }
                None => {
                    st.guard.disarm();
                    return None;
                }
            }
        }
    });

    let body = StreamBody::new(event_stream).boxed();
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("X-Accel-Buffering", "no")
        .body(body)
        .unwrap()
}

fn handle_slots(state: &AppState) -> Response<RespBody> {
    let snap = state.scheduler.snapshot();
    json_response(StatusCode::OK, &json!(snap.slots))
}

fn handle_usage(state: &AppState, query: Option<&str>) -> Response<RespBody> {
    let qs = parse_query(query);
    let hours = qs
        .get("hours")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(72.0);
    let snap = state.scheduler.snapshot();
    let prefill_tps = if snap.stats.prefill_gpu_s > 0.1 && snap.stats.prefill_tokens >= 64 {
        snap.stats.prefill_tokens as f64 / snap.stats.prefill_gpu_s
    } else {
        snap.last_prefill_tps
    };
    let summary = state
        .scheduler
        .usage
        .summary(hours, snap.last_single_tps, prefill_tps);
    json_response(StatusCode::OK, &summary)
}

fn handle_scheduler_status(state: &AppState) -> Response<RespBody> {
    let mut obj = match state.scheduler.scheduler_status_json() {
        Value::Object(m) => m,
        _ => Map::new(),
    };
    let snap = state.scheduler.snapshot();
    obj.insert("slots".into(), json!(snap.slots));
    json_response(StatusCode::OK, &Value::Object(obj))
}

fn handle_compute_status(state: &AppState) -> Response<RespBody> {
    let sched = &state.scheduler;
    let info = &sched.engine_info;
    let snap = sched.snapshot();
    let gpu = state.nvml.read();
    let perf = sched.perf.snapshot();
    let active_slots = snap.slots.iter().filter(|s| s.is_processing).count();
    let active_inter = snap
        .slots
        .iter()
        .filter(|s| s.is_processing && s.is_interactive)
        .count();
    let gib = (1024u64 * 1024 * 1024) as f64;
    let gguf_gb = info
        .gguf_bytes
        .map(|b| ((b as f64 / gib) * 1000.0).round() / 1000.0);

    json_response(
        StatusCode::OK,
        &json!({
            "ok": true,
            "engine": info.engine_name,
            "runtime": "rust-awzeal-d",
            "model": sched.model_id,
            "gpu": gpu,
            "gguf": {
                "filename": info.gguf_basename,
                "bytes": info.gguf_bytes,
                "gb": gguf_gb,
            },
            "mmproj": {
                "ready": info.vision_ready,
                "is_pixtral": info.mmproj_is_pixtral,
                "filename": info.mmproj_basename,
                "vram_bytes": info.mmproj_vram_bytes,
            },
            "audioproj": {
                "ready": info.audio_ready,
                "filename": info.audio_proj_basename,
                "vram_bytes": info.audio_vram_bytes,
                "dims": info.audio_dims,
            },
            "slots": {
                "total": info.n_slots,
                "active": active_slots,
                "active_interactive": active_inter,
                "active_general": active_slots.saturating_sub(active_inter),
                "free": info.n_slots.saturating_sub(active_slots),
                "queued": snap.pending_interactive + snap.pending_background,
            },
            "perf": perf,
        }),
    )
}

fn handle_plane_status(state: &AppState) -> Response<RespBody> {
    let sched = &state.scheduler;
    let info = &sched.engine_info;
    let snap = sched.snapshot();
    let gpu = state.nvml.read();
    let perf = sched.perf.snapshot();
    let active_slots = snap.slots.iter().filter(|s| s.is_processing).count();
    let active_inter = snap
        .slots
        .iter()
        .filter(|s| s.is_processing && s.is_interactive)
        .count();

    json_response(
        StatusCode::OK,
        &json!({
            "ok": true,
            "plane": "plane1-inference",
            "runtime": "rust-awzeal-d",
            "engine": info.engine_name,
            "model": sched.model_id,
            "uptime_s": sched.uptime_s(),
            "gpu": gpu,
            "slots": {
                "total": info.n_slots,
                "active": active_slots,
                "active_interactive": active_inter,
                "active_general": active_slots.saturating_sub(active_inter),
                "free": info.n_slots.saturating_sub(active_slots),
                "queued": snap.pending_interactive + snap.pending_background,
                "queued_by_priority": snap.queued_by_priority,
                "detail": snap.slots,
            },
            "kv": {
                "quant": info.kv_quant.as_str(),
                "pages_used": snap.kv_pages_used,
                "pages_total": snap.kv_pages_total,
                "tokens_capacity": snap.kv_pages_total * 64,
            },
            "perf": perf,
            "scheduler": sched.scheduler_status_json(),
            "flux_subscribers": sched.flux.subscriber_count(),
        }),
    )
}

fn handle_queue_detail(state: &AppState) -> Response<RespBody> {
    let sched = &state.scheduler;
    let snap = sched.snapshot();
    let inflight: Vec<Value> = snap
        .slots
        .iter()
        .filter(|s| s.is_processing)
        .map(|s| {
            json!({
                "request_id": s.req_id,
                "slot_id": s.id,
                "priority": s.priority_label.as_deref().unwrap_or("normal").to_uppercase(),
                "is_interactive": s.is_interactive,
                "source": s.source.as_deref().unwrap_or("direct"),
                "model": sched.model_id,
                "age_s": s.age_s,
            })
        })
        .collect();
    json_response(
        StatusCode::OK,
        &json!({
            "ok": true,
            "engine": "awzeal-native-plane",
            "total_slots": sched.engine_info.n_slots,
            "inflight": inflight,
            "queued_total": snap.pending_interactive + snap.pending_background,
            "queued_by_priority": snap.queued_by_priority,
        }),
    )
}

fn handle_backend_health(state: &AppState) -> Response<RespBody> {
    let sched = &state.scheduler;
    let snap = sched.snapshot();
    let perf = sched.perf.snapshot();
    let active_slots = snap.slots.iter().filter(|s| s.is_processing).count();
    json_response(
        StatusCode::OK,
        &json!({
            "ok": true,
            "engine": "awzeal-native-plane",
            "backends": {
                "local": {
                    "status": "healthy",
                    "model": sched.model_id,
                    "total_slots": sched.engine_info.n_slots,
                    "active_slots": active_slots,
                    "free_slots": sched.engine_info.n_slots.saturating_sub(active_slots),
                    "queued": snap.pending_interactive + snap.pending_background,
                    "batch1_ttft_ms_p50": perf.batch1.ttft_ms.p50,
                    "batch1_decode_tps_p50": perf.batch1.decode_tps.p50,
                }
            }
        }),
    )
}

fn handle_plane_flux(
    state: &AppState,
    query: Option<&str>,
    headers: &HeaderMap,
) -> Response<RespBody> {
    let qs = parse_query(query);
    let replay = qs
        .get("replay")
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(64)
        .min(64);
    let once = qs
        .get("once")
        .map(|s| matches!(s.to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
        .unwrap_or(false);
    let last_id = headers
        .get("last-event-id")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.trim().parse::<u64>().ok());

    let (replayed, mut rx) = state.scheduler.flux.subscribe(replay, last_id);

    let (tx, stream_rx) = tokio::sync::mpsc::channel::<Result<Frame<Bytes>, Infallible>>(128);
    tokio::spawn(async move {
        let mut last_sent_seq = last_id.unwrap_or(0);
        for ev in replayed {
            last_sent_seq = last_sent_seq.max(ev.seq);
            let frame = Bytes::from(ev.to_sse_frame());
            if tx.send(Ok(Frame::data(frame))).await.is_err() {
                return;
            }
        }
        if once {
            return;
        }
        loop {
            match tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
                Ok(Ok(ev)) => {
                    if ev.seq <= last_sent_seq {
                        continue;
                    }
                    last_sent_seq = ev.seq;
                    let frame = Bytes::from(ev.to_sse_frame());
                    if tx.send(Ok(Frame::data(frame))).await.is_err() {
                        break;
                    }
                }
                Ok(Err(tokio::sync::broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(tokio::sync::broadcast::error::RecvError::Closed)) => break,
                Err(_) => {
                    if tx
                        .send(Ok(Frame::data(Bytes::from_static(b": keepalive\n\n"))))
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
            }
        }
    });

    let body = StreamBody::new(tokio_stream::wrappers::ReceiverStream::new(stream_rx)).boxed();
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("X-Accel-Buffering", "no")
        .header("X-Awzeal-Engine", "awzeal-d-rust")
        .body(body)
        .unwrap()
}

fn parse_f32_field(body: &Map<String, Value>, key: &str, default: f32) -> f32 {
    body.get(key)
        .and_then(|v| v.as_f64())
        .map(|f| f as f32)
        .unwrap_or(default)
}

fn parse_bool_str(raw: &str) -> Option<bool> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Some(true),
        "0" | "false" | "no" | "off" => Some(false),
        _ => None,
    }
}

/// Resolve per-request MoE routing `(moe_top_k, moe_eq4_rescale)` from optional JSON body fields
/// (`moe_top_k`, `moe_eq4_rescale`) and HTTP headers (`X-Awzeal-MoE-TopK`, `X-Awzeal-MoE-Eq4`).
/// Explicit JSON body fields take precedence over HTTP headers; omitted fields fall back to
/// `default_cfg`. Returns an error string (mapped to HTTP 400) on out-of-range or malformed values.
pub fn parse_request_moe_routing(
    headers: &HeaderMap,
    body: &Map<String, Value>,
    default_cfg: MoeRoutingConfig,
    n_experts: usize,
) -> Result<MoeRoutingConfig, String> {
    let max_k = MOE_TOPK_MAX.min(n_experts.max(1) as i32);

    let mut top_k = default_cfg.top_k;
    let mut eq4_rescale = default_cfg.eq4_rescale;

    if let Some(hv) = headers.get("x-awzeal-moe-topk") {
        let s = hv
            .to_str()
            .map_err(|_| "Invalid non-UTF-8 X-Awzeal-MoE-TopK header".to_string())?
            .trim();
        if !s.is_empty() {
            let parsed = s.parse::<i32>().map_err(|_| {
                format!("Invalid X-Awzeal-MoE-TopK={s:?}; expected integer in {MOE_TOPK_MIN}..={max_k}")
            })?;
            top_k = parsed;
        }
    }

    if let Some(hv) = headers.get("x-awzeal-moe-eq4") {
        let s = hv
            .to_str()
            .map_err(|_| "Invalid non-UTF-8 X-Awzeal-MoE-Eq4 header".to_string())?
            .trim();
        if !s.is_empty() {
            eq4_rescale = parse_bool_str(s).ok_or_else(|| {
                format!("Invalid X-Awzeal-MoE-Eq4={s:?}; expected 0|1|false|true")
            })?;
        }
    }

    if let Some(val) = body.get("moe_top_k") {
        if !val.is_null() {
            let parsed = match val {
                Value::Number(n) => n
                    .as_i64()
                    .and_then(|v| i32::try_from(v).ok())
                    .ok_or_else(|| {
                        format!(
                            "Invalid moe_top_k={val}; expected integer in {MOE_TOPK_MIN}..={max_k}"
                        )
                    })?,
                _ => {
                    return Err(format!(
                        "Invalid moe_top_k={val}; expected integer in {MOE_TOPK_MIN}..={max_k}"
                    ));
                }
            };
            top_k = parsed;
        }
    }

    if let Some(val) = body.get("moe_eq4_rescale") {
        if !val.is_null() {
            eq4_rescale = match val {
                Value::Bool(b) => *b,
                Value::Number(n) => match n.as_i64() {
                    Some(0) => false,
                    Some(1) => true,
                    _ => {
                        return Err(format!(
                            "Invalid moe_eq4_rescale={val}; expected boolean (true|false)"
                        ));
                    }
                },
                Value::String(s) => parse_bool_str(s).ok_or_else(|| {
                    format!("Invalid moe_eq4_rescale={val}; expected boolean (true|false)")
                })?,
                _ => {
                    return Err(format!(
                        "Invalid moe_eq4_rescale={val}; expected boolean (true|false)"
                    ));
                }
            };
        }
    }

    if top_k < MOE_TOPK_MIN || top_k > max_k {
        return Err(format!(
            "moe_top_k={top_k} out of range; expected integer in {MOE_TOPK_MIN}..={max_k}"
        ));
    }

    Ok(MoeRoutingConfig { top_k, eq4_rescale })
}

/// Resolve per-request `loop_steer` toggle from JSON body `"loop_steer"` and HTTP header
/// `X-Awzeal-Loop-Steer`. Explicit JSON body takes precedence over header; omitted falls back
/// to server default (`AWZEAL_LOOP_STEER`).
pub fn parse_request_loop_steer(
    headers: &HeaderMap,
    body: &Map<String, Value>,
    default_enabled: bool,
) -> Result<bool, String> {
    let mut enabled = default_enabled;
    if let Some(hv) = headers.get("x-awzeal-loop-steer") {
        let s = hv
            .to_str()
            .map_err(|_| "Invalid non-UTF-8 X-Awzeal-Loop-Steer header".to_string())?
            .trim();
        if !s.is_empty() {
            enabled = parse_bool_str(s).ok_or_else(|| {
                format!("Invalid X-Awzeal-Loop-Steer={s:?}; expected 0|1|false|true")
            })?;
        }
    }
    if let Some(val) = body.get("loop_steer") {
        if !val.is_null() {
            enabled = match val {
                Value::Bool(b) => *b,
                Value::Number(n) => match n.as_i64() {
                    Some(0) => false,
                    Some(1) => true,
                    _ => {
                        return Err(format!(
                            "Invalid loop_steer={val}; expected boolean (true|false)"
                        ));
                    }
                },
                Value::String(s) => parse_bool_str(s).ok_or_else(|| {
                    format!("Invalid loop_steer={val}; expected boolean (true|false)")
                })?,
                _ => {
                    return Err(format!(
                        "Invalid loop_steer={val}; expected boolean (true|false)"
                    ));
                }
            };
        }
    }
    Ok(enabled)
}

fn is_reasoning_effort_enabled(raw: &str) -> bool {
    let norm = raw.trim().to_ascii_lowercase();
    !norm.is_empty() && !matches!(norm.as_str(), "none" | "off" | "disabled" | "0" | "false")
}

/// Resolve whether `<think>` mode is active for a `/v1/chat/completions` JSON request body.
///
/// Precedence:
/// 1. Explicit `chat_template_kwargs.enable_thinking` bool ALWAYS wins (`true` or `false`).
/// 2. Explicit top-level `enable_thinking` bool wins if `chat_template_kwargs.enable_thinking` is omitted.
/// 3. Non-empty `chat_template_kwargs.reasoning_effort` string (when non-empty after trim) decides
///    thinking (`true` unless lowercase value is `"none" | "off" | "disabled" | "0" | "false"`),
///    overriding any top-level `reasoning_effort`.
/// 4. Top-level `reasoning_effort` string (same disabled-value set).
/// 5. Defaults to `false`.
pub fn resolve_enable_thinking(body: &Value) -> bool {
    let Some(map) = body.as_object() else {
        return false;
    };
    let ctk = map.get("chat_template_kwargs").and_then(Value::as_object);

    if let Some(explicit) = ctk
        .and_then(|c| c.get("enable_thinking"))
        .and_then(Value::as_bool)
    {
        return explicit;
    }
    if let Some(explicit) = map.get("enable_thinking").and_then(Value::as_bool) {
        return explicit;
    }

    if let Some(effort) = ctk
        .and_then(|c| c.get("reasoning_effort"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return is_reasoning_effort_enabled(effort);
    }

    if let Some(effort) = map
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        return is_reasoning_effort_enabled(effort);
    }

    false
}

async fn handle_chat_completions(
    req: Request<Incoming>,
    headers: HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let raw_bytes = match req.into_body().collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let body_val: Value = match serde_json::from_slice(&raw_bytes) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": format!("Invalid JSON: {e}") }),
            );
        }
    };
    let Some(body) = body_val.as_object() else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "error": "JSON body must be an object" }),
        );
    };

    let Some(messages) = body.get("messages").and_then(Value::as_array) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "error": "messages list is required" }),
        );
    };
    if messages.is_empty() {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "error": "messages list is required" }),
        );
    }

    let has_vision = messages.iter().any(message_contains_vision_input);
    if has_vision && !state.scheduler.engine_info.vision_ready {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({
                "error": {
                    "code": "vision_unavailable",
                    "type": "invalid_request_error",
                    "message": format!(
                        "Model '{}' on engine '{}' has no `mmproj` vision projector loaded; refusing to silently strip `image_url` input.",
                        state.scheduler.model_id,
                        state.scheduler.engine_info.engine_name,
                    ),
                }
            }),
        );
    }

    let has_audio = messages.iter().any(crate::audio::message_contains_audio_input);
    if has_audio && !state.scheduler.engine_info.audio_ready {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({
                "error": {
                    "code": "audio_unavailable",
                    "type": "invalid_request_error",
                    "message": format!(
                        "Model '{}' on engine '{}' has no `--audio-proj` / `--whisper-gguf` audio projector loaded; refusing to silently strip `input_audio` input.",
                        state.scheduler.model_id,
                        state.scheduler.engine_info.engine_name,
                    ),
                }
            }),
        );
    }

    let max_tokens = body
        .get("max_tokens")
        .or_else(|| body.get("max_completion_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(512)
        .max(1) as usize;
    let temperature = parse_f32_field(body, "temperature", 0.0);
    let top_p = parse_f32_field(body, "top_p", 1.0);
    let top_k = body.get("top_k").and_then(Value::as_i64).unwrap_or(0).max(0) as i32;
    let min_p = parse_f32_field(body, "min_p", 0.0).clamp(0.0, 1.0);
    let repetition_penalty = parse_f32_field(body, "repetition_penalty", 1.0).max(1e-3);
    let presence_penalty = parse_f32_field(body, "presence_penalty", 0.0);
    let frequency_penalty = parse_f32_field(body, "frequency_penalty", 0.0);
    let seed = body
        .get("seed")
        .and_then(|v| v.as_u64().or_else(|| v.as_i64().map(|x| x as u64)));
    let stream_flag = body
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false);

    let stop_strs: Vec<String> = match body.get("stop") {
        Some(Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().map(str::to_string))
            .filter(|s| !s.is_empty())
            .collect(),
        _ => Vec::new(),
    };

    let enable_thinking = resolve_enable_thinking(&body_val);
    let tools_opt = body.get("tools").and_then(Value::as_array).cloned();
    let has_tools = tools_opt.as_ref().map(|t| !t.is_empty()).unwrap_or(false);

    let priority = parse_request_priority(&headers, Some(&body_val));
    let moe_routing = match parse_request_moe_routing(
        &headers,
        body,
        state.scheduler.engine_info.default_moe_routing,
        state.scheduler.engine_info.n_experts,
    ) {
        Ok(cfg) => cfg,
        Err(msg) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": { "type": "invalid_request_error", "message": msg } }),
            );
        }
    };
    let loop_steer_enabled = match parse_request_loop_steer(
        &headers,
        body,
        state.scheduler.loop_steer_cfg.default_enabled,
    ) {
        Ok(flag) => flag,
        Err(msg) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": { "type": "invalid_request_error", "message": msg } }),
            );
        }
    };
    let lora_scales = match state.scheduler.resolve_request_lora(body.get("lora")) {
        Ok(s) => s,
        Err(msg) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": msg }),
            );
        }
    };
    let recall_items = match parse_recall_context(body.get("recall_context")) {
        Ok(items) => items,
        Err(msg) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "error": { "type": "invalid_request_error", "message": msg } }),
            );
        }
    };
    let capture_surprisal = body
        .get("capture_surprisal")
        .and_then(Value::as_bool)
        .or_else(|| {
            headers
                .get("x-awzeal-capture-surprisal")
                .and_then(|v| v.to_str().ok())
                .and_then(parse_bool_str)
        })
        .unwrap_or(false);
    let surprisal_threshold = body
        .get("surprisal_threshold_nats")
        .and_then(Value::as_f64)
        .map(|f| f as f32);

    // Format, tokenize, and decode image/audio inputs OFF the GPU scheduler thread
    // (including native Qwen4-VL / Pixtral image preprocessing, Whisper log-mel spectrogram,
    // and Prefix-KV-safe ephemeral recall injection).
    let (prompt_ids, vision_data, audio_data, pkv_max_snap_pos, recall_summary, fovea_meta) =
        if has_vision || has_audio {
            let mut vcfg = crate::vision::VisionConfig::default();
            if let Some(dims) = state.scheduler.engine_info.mmproj_dims {
                vcfg.patch = dims.patch;
                vcfg.merge = dims.merge;
                vcfg.proj_dim = dims.proj_dim;
                vcfg.img_size = dims.img_size;
                vcfg.mean = dims.mean;
                vcfg.std = dims.std;
            }
            vcfg.is_pixtral = state.scheduler.engine_info.mmproj_is_pixtral;
            if vcfg.is_pixtral {
                let factor = (vcfg.patch * vcfg.merge).max(1) as usize;
                vcfg.min_pixels = factor * factor;
                if vcfg.img_size > 0 {
                    vcfg.max_pixels = (vcfg.img_size as usize) * (vcfg.img_size as usize);
                }
            }
            if let Ok(v) = std::env::var("AWZEAL_MMPROJ_MAX_PIXELS") {
                if let Ok(n) = v.trim().parse::<usize>() {
                    if n >= 8192 {
                        vcfg.max_pixels = n;
                    }
                }
            }
            if let Ok(v) = std::env::var("AWZEAL_MMPROJ_MIN_PIXELS") {
                if let Ok(n) = v.trim().parse::<usize>() {
                    if n >= 784 {
                        vcfg.min_pixels = n;
                    }
                }
            }
            let acfg = state.scheduler.engine_info.audio_dims.map(|d| {
                crate::audio::AudioConfig {
                    n_mels: d.n_mels.max(1) as usize,
                    downsample: d.downsample.max(1) as usize,
                    d_out: d.d_out.max(1) as usize,
                }
            });
            let explicit_fovea: Option<(f32, f32, f32)> = parse_request_fovea(body);
            let auto_fovea_flag = body
                .get("auto_fovea")
                .and_then(Value::as_bool)
                .or_else(|| {
                    headers
                        .get("x-awzeal-auto-fovea")
                        .and_then(|v| v.to_str().ok())
                        .and_then(parse_bool_str)
                })
                .unwrap_or(false);
            let fovea_max_age_ms = body
                .get("fovea_max_age_ms")
                .and_then(Value::as_u64)
                .unwrap_or(3000)
                .clamp(100, 60_000);
            let fovea_crop_frac = body
                .get("fovea_crop_fraction")
                .and_then(Value::as_f64)
                .map(|v| v as f32)
                .unwrap_or(0.38)
                .clamp(0.20, 0.70);
            let (fovea_spec, fovea_source): (Option<crate::vision::FoveaSpec>, &'static str) =
                if let Some((nx, ny, frac)) = explicit_fovea {
                    (
                        Some(crate::vision::FoveaSpec {
                            nx: nx.clamp(0.0, 1.0),
                            ny: ny.clamp(0.0, 1.0),
                            crop_fraction: frac.clamp(0.20, 0.70),
                        }),
                        "request",
                    )
                } else if auto_fovea_flag {
                    if let Some((nx, ny)) = state
                        .reflex_vision
                        .as_ref()
                        .and_then(|rv| rv.fresh_fovea(fovea_max_age_ms))
                    {
                        (
                            Some(crate::vision::FoveaSpec {
                                nx,
                                ny,
                                crop_fraction: fovea_crop_frac,
                            }),
                            "live_reflex",
                        )
                    } else {
                        (None, "stale_or_unavailable")
                    }
                } else {
                    (None, "disabled")
                };
            let msgs_owned = messages.to_vec();
            let tok_arc = Arc::clone(&state.scheduler.tokenizer);
            let tools_owned = tools_opt.clone();
            let max_ctx = state.scheduler.engine_info.max_ctx;
            let prep_res = tokio::task::spawn_blocking(move || {
                crate::vision::prepare_multimodal_request_with_audio_and_fovea(
                    &msgs_owned,
                    tok_arc.as_ref(),
                    enable_thinking,
                    tools_owned.as_deref(),
                    max_ctx,
                    &vcfg,
                    acfg.as_ref(),
                    fovea_spec,
                )
            })
            .await;
            match prep_res {
                Ok(Ok((ids, vd, ad))) => {
                    let fovea_meta = fovea_spec.map(|fs| {
                        json!({
                            "enabled": true,
                            "source": fovea_source,
                            "nx": (fs.nx * 10000.0).round() / 10000.0,
                            "ny": (fs.ny * 10000.0).round() / 10000.0,
                            "crop_fraction": fs.crop_fraction,
                            "image_tiles": vd.raw_images.len(),
                        })
                    });
                    (ids, Some(vd), ad, None, EphemeralRecallSummary::default(), fovea_meta)
                }
                Ok(Err(crate::vision::MultimodalError::InvalidAudioInput(msg))) => {
                    return json_response(
                        StatusCode::BAD_REQUEST,
                        &json!({
                            "error": {
                                "code": "invalid_audio_input",
                                "type": "invalid_request_error",
                                "message": msg
                            }
                        }),
                    );
                }
                Ok(Err(crate::vision::MultimodalError::ContextLengthExceeded(msg))) => {
                    return json_response(
                        StatusCode::BAD_REQUEST,
                        &json!({
                            "error": {
                                "code": "context_length_exceeded",
                                "type": "invalid_request_error",
                                "message": msg
                            }
                        }),
                    );
                }
                Ok(Err(crate::vision::MultimodalError::InvalidInput(msg))) => {
                    return json_response(
                        StatusCode::BAD_REQUEST,
                        &json!({ "error": { "type": "invalid_request_error", "message": msg } }),
                    );
                }
                Err(e) => {
                    return json_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        &json!({ "error": { "type": "internal_error", "message": e.to_string() } }),
                    );
                }
            }
        } else {
            match build_prompt_with_ephemeral_recall(
                state.scheduler.tokenizer.as_ref(),
                messages,
                enable_thinking,
                tools_opt.as_deref(),
                &recall_items,
            ) {
                Ok((ids, cap, sum)) => (ids, None, None, cap, sum, None),
                Err(msg) => {
                    return json_response(
                        StatusCode::BAD_REQUEST,
                        &json!({ "error": { "type": "invalid_request_error", "message": msg } }),
                    );
                }
            }
        };
    let surprisal_spans: Vec<SurprisalSpan> = if capture_surprisal {
        extract_surprisal_spans(
            state.scheduler.tokenizer.as_ref(),
            messages,
            surprisal_threshold,
        )
    } else {
        Vec::new()
    };

    let cid = format!("chatcmpl-{}", &Uuid::new_v4().simple().to_string()[..16]);
    let created = unix_now_i64();
    let model_id = state.scheduler.model_id.clone();

    let handle = state.scheduler.submit(SubmitParams {
        prompt_ids,
        max_new_tokens: max_tokens,
        sampling: SamplingParams {
            temperature,
            top_p,
            top_k,
            min_p,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            seed,
            logit_biases: Vec::new(),
        },
        stop_strs,
        priority,
        vision: vision_data,
        audio: audio_data,
        lora_scales,
        moe_routing,
        enable_thinking,
        loop_steer_enabled,
        pkv_max_snap_pos,
    });

    if !stream_flag {
        // Blocking completion (auto-cancels if peer drops connection!)
        let mut guard = CancelOnDrop::new(Arc::clone(&handle.cancelled));
        let mut rx = handle.rx;
        let mut err_msg: Option<String> = None;
        let mut done_stats: Option<DoneStats> = None;

        while let Some(ev) = rx.recv().await {
            match ev {
                StreamEvent::Delta(_) => {}
                StreamEvent::Error(e) => err_msg = Some(e),
                StreamEvent::Done(st) => {
                    done_stats = Some(st);
                    break;
                }
            }
        }
        guard.disarm();

        if let Some(e) = err_msg {
            return json_response(StatusCode::SERVICE_UNAVAILABLE, &json!({ "error": e }));
        }
        let stats = done_stats.unwrap_or(DoneStats {
            prompt_tokens: 0,
            cached_tokens: 0,
            completion_tokens: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_tps: 0.0,
            ttft_ms: 0.0,
            finish_reason: "stop".to_string(),
            text: String::new(),
            loop_steer: crate::loop_steer::LoopSteerSummary {
                enabled: loop_steer_enabled,
                ..Default::default()
            },
        });

        let (cleaned, reasoning, parsed_calls) =
            extract_reasoning_and_tool_calls(&stats.text, has_tools);
        let mut msg_obj = Map::new();
        msg_obj.insert("role".into(), json!("assistant"));
        msg_obj.insert("content".into(), json!(cleaned));
        if !reasoning.is_empty() {
            msg_obj.insert("reasoning_content".into(), json!(reasoning));
        }
        let mut finish_reason = stats.finish_reason.clone();
        if !parsed_calls.is_empty() {
            msg_obj.insert("tool_calls".into(), json!(parsed_calls));
            finish_reason = "tool_calls".to_string();
        }

        let mut resp = json_response(
            StatusCode::OK,
            &json!({
                "id": cid,
                "object": "chat.completion",
                "created": created,
                "model": model_id,
                "choices": [{
                    "index": 0,
                    "message": Value::Object(msg_obj),
                    "finish_reason": finish_reason,
                }],
                "usage": {
                    "prompt_tokens": stats.prompt_tokens,
                    "completion_tokens": stats.completion_tokens,
                    "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                    "prompt_tokens_details": {
                        "cached_tokens": stats.cached_tokens,
                    },
                },
                "timings": {
                    "cache_n": stats.cached_tokens,
                    "prompt_ms": stats.prefill_ms,
                    "predicted_ms": stats.decode_ms,
                    "predicted_per_second": stats.decode_tps,
                },
                "awzeal_loop_steer": stats.loop_steer,
                "awzeal_ephemeral_recall": recall_summary,
                "awzeal_surprisal_spans": surprisal_spans,
                "awzeal_fovea": fovea_meta,
            }),
        );
        if let Ok(hv) = http::HeaderValue::from_str(&stats.loop_steer.steers.to_string()) {
            resp.headers_mut().insert("x-awzeal-loop-steers", hv);
        }
        if let Some(ref fm) = fovea_meta {
            if let Ok(hv) = http::HeaderValue::from_str(&format!(
                "{:.4},{:.4}",
                fm.get("nx").and_then(Value::as_f64).unwrap_or(0.5),
                fm.get("ny").and_then(Value::as_f64).unwrap_or(0.5)
            )) {
                resp.headers_mut().insert("x-awzeal-fovea", hv);
            }
        }
        return resp;
    }

    // Streaming SSE response: `CancelOnDrop` lives inside the response body stream so Hyper
    // dropping the stream on client TCP close immediately cancels the GPU slot!
    struct SseState {
        rx: tokio::sync::mpsc::Receiver<StreamEvent>,
        guard: CancelOnDrop,
        parser: StreamDeltaParser,
        cid: String,
        created: i64,
        model_id: String,
        tool_idx: usize,
        queued_frames: std::collections::VecDeque<Bytes>,
        recall_summary: EphemeralRecallSummary,
        surprisal_spans: Vec<SurprisalSpan>,
        done: bool,
    }

    let started_in_think =
        enable_thinking && state.scheduler.engine_info.engine_name != "awzeal-superintelligence";
    let sse_state = SseState {
        rx: handle.rx,
        guard: CancelOnDrop::new(Arc::clone(&handle.cancelled)),
        parser: StreamDeltaParser::new(has_tools, started_in_think),
        cid,
        created,
        model_id,
        tool_idx: 0,
        queued_frames: std::collections::VecDeque::new(),
        recall_summary,
        surprisal_spans,
        done: false,
    };

    let event_stream = stream::unfold(sse_state, |mut st| async move {
        loop {
            if let Some(frame) = st.queued_frames.pop_front() {
                return Some((Ok::<Frame<Bytes>, Infallible>(Frame::data(frame)), st));
            }
            if st.done {
                return None;
            }
            match st.rx.recv().await {
                Some(StreamEvent::Delta(raw_piece)) => {
                    for ev in st.parser.feed(&raw_piece) {
                        enqueue_parsed_delta(&mut st.queued_frames, &st.cid, st.created, &st.model_id, &mut st.tool_idx, ev);
                    }
                }
                Some(StreamEvent::Error(err)) => {
                    st.guard.disarm();
                    st.done = true;
                    let chunk = json!({
                        "error": { "message": err, "type": "server_error" }
                    });
                    st.queued_frames.push_back(sse_data_frame(&chunk));
                    st.queued_frames
                        .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                }
                Some(StreamEvent::Done(stats)) => {
                    st.guard.disarm();
                    st.done = true;
                    for ev in st.parser.finalize() {
                        enqueue_parsed_delta(&mut st.queued_frames, &st.cid, st.created, &st.model_id, &mut st.tool_idx, ev);
                    }
                    let finish_reason = if st.parser.emitted_tool_calls > 0 {
                        "tool_calls".to_string()
                    } else {
                        stats.finish_reason.clone()
                    };
                    let final_chunk = json!({
                        "id": st.cid,
                        "object": "chat.completion.chunk",
                        "created": st.created,
                        "model": st.model_id,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": finish_reason,
                        }],
                        "usage": {
                            "prompt_tokens": stats.prompt_tokens,
                            "completion_tokens": stats.completion_tokens,
                            "total_tokens": stats.prompt_tokens + stats.completion_tokens,
                            "prompt_tokens_details": {
                                "cached_tokens": stats.cached_tokens,
                            },
                        },
                        "timings": {
                            "cache_n": stats.cached_tokens,
                            "prompt_ms": stats.prefill_ms,
                            "predicted_ms": stats.decode_ms,
                            "predicted_per_second": stats.decode_tps,
                        },
                        "awzeal_loop_steer": stats.loop_steer,
                        "awzeal_ephemeral_recall": st.recall_summary,
                        "awzeal_surprisal_spans": st.surprisal_spans,
                    });
                    st.queued_frames.push_back(sse_data_frame(&final_chunk));
                    st.queued_frames
                        .push_back(Bytes::from_static(b"data: [DONE]\n\n"));
                }
                None => {
                    st.guard.disarm();
                    return None;
                }
            }
        }
    });

    let body = StreamBody::new(event_stream).boxed();
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .header("X-Accel-Buffering", "no")
        .body(body)
        .unwrap()
}

fn enqueue_parsed_delta(
    queue: &mut std::collections::VecDeque<Bytes>,
    cid: &str,
    created: i64,
    model_id: &str,
    tool_idx: &mut usize,
    ev: ParsedDelta,
) {
    let delta = match ev {
        ParsedDelta::Reasoning(r) => json!({ "reasoning_content": r }),
        ParsedDelta::Content(c) => json!({ "content": c }),
        ParsedDelta::ToolCall(tc) => {
            let idx = *tool_idx;
            *tool_idx += 1;
            json!({
                "tool_calls": [{
                    "index": idx,
                    "id": tc.id,
                    "type": tc.kind,
                    "function": {
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                }]
            })
        }
    };
    let chunk = json!({
        "id": cid,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": delta,
            "finish_reason": Value::Null,
        }],
    });
    queue.push_back(sse_data_frame(&chunk));
}

pub struct ServerHandle {
    pub local_addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
    join: Option<tokio::task::JoinHandle<()>>,
}

impl ServerHandle {
    pub async fn shutdown(mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
        if let Some(j) = self.join.take() {
            let _ = j.await;
        }
    }
}

/// Bind and serve HTTP/1.1 until `shutdown` fires. Returns actual bound `SocketAddr` (supports port 0).
pub async fn spawn_http_server(
    bind_addr: &str,
    state: Arc<AppState>,
) -> std::io::Result<ServerHandle> {
    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

    let join = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    break;
                }
                accept_res = listener.accept() => {
                    let (stream, _peer) = match accept_res {
                        Ok(pair) => pair,
                        Err(e) => {
                            tracing::warn!(error = %e, "accept error");
                            continue;
                        }
                    };
                    let _ = stream.set_nodelay(true);
                    let st = Arc::clone(&state);
                    tokio::spawn(async move {
                        let io = TokioIo::new(stream);
                        let svc = service_fn(move |req| {
                            let st_inner = Arc::clone(&st);
                            async move { handle_request(req, st_inner).await }
                        });
                        if let Err(err) = http1::Builder::new()
                            .keep_alive(true)
                            .serve_connection(io, svc)
                            .await
                        {
                            tracing::debug!(error = %err, "connection closed");
                        }
                    });
                }
            }
        }
    });

    Ok(ServerHandle {
        local_addr,
        shutdown_tx: Some(shutdown_tx),
        join: Some(join),
    })
}

/// Native rustls TLS/mTLS listener configuration for `awzeal-d`.
#[derive(Debug, Clone)]
pub struct TlsServerConfig {
    pub cert_path: std::path::PathBuf,
    pub key_path: std::path::PathBuf,
    pub ca_path: Option<std::path::PathBuf>,
}

fn build_rustls_server_config(cfg: &TlsServerConfig) -> std::io::Result<Arc<rustls::ServerConfig>> {
    use rustls::pki_types::{CertificateDer, PrivateKeyDer};
    use std::io::BufReader;

    let cert_file = std::fs::File::open(&cfg.cert_path)?;
    let certs: Vec<CertificateDer<'static>> = rustls_pemfile::certs(&mut BufReader::new(cert_file))
        .collect::<Result<Vec<_>, _>>()?;
    if certs.is_empty() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("no PEM certificates found in {}", cfg.cert_path.display()),
        ));
    }

    let key_file = std::fs::File::open(&cfg.key_path)?;
    let key: PrivateKeyDer<'static> =
        rustls_pemfile::private_key(&mut BufReader::new(key_file))?.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("no PEM private key found in {}", cfg.key_path.display()),
            )
        })?;

    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let builder = rustls::ServerConfig::builder_with_provider(Arc::clone(&provider))
        .with_safe_default_protocol_versions()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;

    let server_cfg = if let Some(ca_path) = &cfg.ca_path {
        let ca_file = std::fs::File::open(ca_path)?;
        let mut roots = rustls::RootCertStore::empty();
        for cert_res in rustls_pemfile::certs(&mut BufReader::new(ca_file)) {
            let cert = cert_res?;
            roots
                .add(cert)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        }
        if roots.is_empty() {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("no CA certificates found in {}", ca_path.display()),
            ));
        }
        let verifier = rustls::server::WebPkiClientVerifier::builder_with_provider(
            Arc::new(roots),
            Arc::clone(&provider),
        )
        .build()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?;
        builder
            .with_client_cert_verifier(verifier)
            .with_single_cert(certs, key)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?
    } else {
        builder
            .with_no_client_auth()
            .with_single_cert(certs, key)
            .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e.to_string()))?
    };

    Ok(Arc::new(server_cfg))
}

/// Bind and serve HTTP/1.1 over native `rustls` TLS (with optional client-cert mTLS) until `shutdown`.
pub async fn spawn_https_server(
    bind_addr: &str,
    state: Arc<AppState>,
    tls_cfg: TlsServerConfig,
) -> std::io::Result<ServerHandle> {
    let rustls_cfg = build_rustls_server_config(&tls_cfg)?;
    let acceptor = tokio_rustls::TlsAcceptor::from(rustls_cfg);
    let listener = TcpListener::bind(bind_addr).await?;
    let local_addr = listener.local_addr()?;
    let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

    let join = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = &mut shutdown_rx => {
                    break;
                }
                accept_res = listener.accept() => {
                    let (stream, _peer) = match accept_res {
                        Ok(pair) => pair,
                        Err(e) => {
                            tracing::warn!(error = %e, "tls accept error");
                            continue;
                        }
                    };
                    let _ = stream.set_nodelay(true);
                    let st = Arc::clone(&state);
                    let acc = acceptor.clone();
                    tokio::spawn(async move {
                        let tls_stream = match acc.accept(stream).await {
                            Ok(s) => s,
                            Err(err) => {
                                tracing::debug!(error = %err, "tls handshake failed");
                                return;
                            }
                        };
                        let io = TokioIo::new(tls_stream);
                        let svc = service_fn(move |req| {
                            let st_inner = Arc::clone(&st);
                            async move { handle_request(req, st_inner).await }
                        });
                        if let Err(err) = http1::Builder::new()
                            .keep_alive(true)
                            .serve_connection(io, svc)
                            .await
                        {
                            tracing::debug!(error = %err, "tls connection closed");
                        }
                    });
                }
            }
        }
    });

    Ok(ServerHandle {
        local_addr,
        shutdown_tx: Some(shutdown_tx),
        join: Some(join),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderValue;

    #[test]
    fn parse_moe_routing_defaults_headers_json_and_validation() {
        let def = MoeRoutingConfig {
            top_k: 8,
            eq4_rescale: false,
        };
        let empty_hdrs = HeaderMap::new();
        let empty_body = Map::new();

        // 1. Omitted -> engine defaults
        assert_eq!(
            parse_request_moe_routing(&empty_hdrs, &empty_body, def, 256).unwrap(),
            def
        );

        // 2. Headers only
        let mut hdrs = HeaderMap::new();
        hdrs.insert("X-Awzeal-MoE-TopK", HeaderValue::from_static("16"));
        hdrs.insert("X-Awzeal-MoE-Eq4", HeaderValue::from_static("1"));
        assert_eq!(
            parse_request_moe_routing(&hdrs, &empty_body, def, 256).unwrap(),
            MoeRoutingConfig {
                top_k: 16,
                eq4_rescale: true
            }
        );

        // 3. JSON body overrides headers
        let body: Map<String, Value> = serde_json::from_value(json!({
            "moe_top_k": 8,
            "moe_eq4_rescale": false
        }))
        .unwrap();
        assert_eq!(
            parse_request_moe_routing(&hdrs, &body, def, 256).unwrap(),
            MoeRoutingConfig {
                top_k: 8,
                eq4_rescale: false
            }
        );

        // 4. Bounds & malformed rejections
        let bad_hi: Map<String, Value> = serde_json::from_value(json!({"moe_top_k": 17})).unwrap();
        assert!(parse_request_moe_routing(&empty_hdrs, &bad_hi, def, 256).is_err());

        let bad_lo: Map<String, Value> = serde_json::from_value(json!({"moe_top_k": 0})).unwrap();
        assert!(parse_request_moe_routing(&empty_hdrs, &bad_lo, def, 256).is_err());

        let mut bad_hdr = HeaderMap::new();
        bad_hdr.insert("X-Awzeal-MoE-Eq4", HeaderValue::from_static("maybe"));
        assert!(parse_request_moe_routing(&bad_hdr, &empty_body, def, 256).is_err());
    }

    #[test]
    fn resolve_enable_thinking_explicit_flag_always_wins() {
        assert!(!resolve_enable_thinking(&json!({})));
        assert!(!resolve_enable_thinking(&json!({"chat_template_kwargs": {}})));
        assert!(resolve_enable_thinking(&json!({
            "chat_template_kwargs": {"enable_thinking": true}
        })));
        assert!(!resolve_enable_thinking(&json!({
            "chat_template_kwargs": {"enable_thinking": false}
        })));
        assert!(!resolve_enable_thinking(&json!({
            "chat_template_kwargs": {"enable_thinking": false, "reasoning_effort": "high"}
        })));
        assert!(!resolve_enable_thinking(&json!({
            "chat_template_kwargs": {"enable_thinking": false},
            "reasoning_effort": "high"
        })));
        assert!(resolve_enable_thinking(&json!({
            "chat_template_kwargs": {"enable_thinking": true, "reasoning_effort": "none"}
        })));
        assert!(resolve_enable_thinking(&json!({"enable_thinking": true})));
        assert!(!resolve_enable_thinking(&json!({
            "enable_thinking": false,
            "reasoning_effort": "high"
        })));
        assert!(!resolve_enable_thinking(&json!({
            "enable_thinking": true,
            "chat_template_kwargs": {"enable_thinking": false}
        })));
    }

    #[test]
    fn resolve_enable_thinking_honors_reasoning_effort_when_omitted() {
        for eff in ["high", "medium", "low", "  HIGH  ", "minimal"] {
            assert!(
                resolve_enable_thinking(&json!({
                    "chat_template_kwargs": {"reasoning_effort": eff}
                })),
                "expected ctk.reasoning_effort={eff:?} to enable thinking"
            );
            assert!(
                resolve_enable_thinking(&json!({"reasoning_effort": eff})),
                "expected top-level reasoning_effort={eff:?} to enable thinking"
            );
        }
        assert!(resolve_enable_thinking(&json!({
            "chat_template_kwargs": {"enable_thinking": null, "reasoning_effort": "high"}
        })));
    }

    #[test]
    fn resolve_enable_thinking_disabled_and_malformed_values() {
        for eff in ["", "   ", "none", "NONE", " off ", "disabled", "0", "false", "FALSE"] {
            assert!(
                !resolve_enable_thinking(&json!({
                    "chat_template_kwargs": {"reasoning_effort": eff}
                })),
                "expected ctk.reasoning_effort={eff:?} to keep thinking disabled"
            );
            assert!(
                !resolve_enable_thinking(&json!({"reasoning_effort": eff})),
                "expected top-level reasoning_effort={eff:?} to keep thinking disabled"
            );
        }
        // Explicit ctk.reasoning_effort="none" overrides top-level "high"
        assert!(!resolve_enable_thinking(&json!({
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "none"}
        })));
        // Empty/null ctk.reasoning_effort falls through to top-level "high"
        assert!(resolve_enable_thinking(&json!({
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": ""}
        })));
        assert!(resolve_enable_thinking(&json!({
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": null}
        })));
        // Malformed shapes never panic and default to false
        assert!(!resolve_enable_thinking(&json!({"chat_template_kwargs": "bad"})));
        assert!(!resolve_enable_thinking(&json!({"reasoning_effort": 123})));
        assert!(!resolve_enable_thinking(&Value::Null));
    }
}


// ---------------------------------------------------------------------------
// Native Plane 1 World Model endpoints (`/v1/worldmodel/*`)
// ---------------------------------------------------------------------------

fn handle_worldmodel_status(state: &AppState) -> Response<RespBody> {
    match &state.worldmodel {
        Some(wm) => json_response(StatusCode::OK, &json!({ "ok": true, "worldmodel": wm.status() })),
        None => json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "worldmodel not configured (pass --wm-plan)" }),
        ),
    }
}

fn handle_worldmodel_unload(state: &AppState) -> Response<RespBody> {
    match &state.worldmodel {
        Some(wm) => {
            wm.unload();
            json_response(StatusCode::OK, &json!({ "ok": true, "worldmodel": wm.status() }))
        }
        None => json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "worldmodel not configured (pass --wm-plan)" }),
        ),
    }
}

async fn handle_worldmodel_reload(state: Arc<AppState>) -> Response<RespBody> {
    let Some(wm) = state.worldmodel.clone() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "worldmodel not configured (pass --wm-plan)" }),
        );
    };
    let wm_task = Arc::clone(&wm);
    match tokio::task::spawn_blocking(move || wm_task.reload()).await {
        Ok(Ok(())) => json_response(StatusCode::OK, &json!({ "ok": true, "worldmodel": wm.status() })),
        Ok(Err(e)) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "ok": false, "error": e }),
        ),
        Err(e) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "ok": false, "error": format!("worldmodel reload task panicked: {e}") }),
        ),
    }
}

async fn handle_worldmodel_rollout(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let Some(wm) = state.worldmodel.clone() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "worldmodel not configured (pass --wm-plan)" }),
        );
    };
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: Value = if raw.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(&raw) {
            Ok(v) => v,
            Err(e) => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    &json!({ "ok": false, "error": format!("Invalid JSON: {e}") }),
                );
            }
        }
    };

    match tokio::task::spawn_blocking(move || wm.rollout_from_json(&parsed)).await {
        Ok(Ok(val)) => json_response(StatusCode::OK, &val),
        Ok(Err((code, msg))) => {
            let status = StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR);
            json_response(status, &json!({ "ok": false, "error": msg }))
        }
        Err(e) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "ok": false, "error": format!("worldmodel rollout task panicked: {e}") }),
        ),
    }
}

// ---------------------------------------------------------------------------
// Native Anima Stillness endpoints (`/v1/stillness/*`)
// ---------------------------------------------------------------------------

fn handle_stillness_status(state: &AppState) -> Response<RespBody> {
    match &state.stillness {
        Some(st) => json_response(StatusCode::OK, &json!({ "ok": true, "stillness": st.status() })),
        None => json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "stillness not configured (pass --stillness <path>)" }),
        ),
    }
}

async fn handle_stillness_eval(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let Some(st) = state.stillness.clone() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "stillness not configured (pass --stillness <path>)" }),
        );
    };
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Invalid JSON: {e}") }),
            );
        }
    };
    let loop_k = parsed
        .get("loop_k")
        .and_then(Value::as_i64)
        .unwrap_or(1) as i32;
    let Some(arr) = parsed.get("pooled").and_then(Value::as_array) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "ok": false, "error": "missing float array field 'pooled'" }),
        );
    };
    let pooled: Vec<f32> = arr
        .iter()
        .filter_map(|v| v.as_f64().map(|x| x as f32))
        .collect();
    if pooled.len() != arr.len() {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "ok": false, "error": "non-numeric element in 'pooled'" }),
        );
    }
    match tokio::task::spawn_blocking(move || st.eval_wm(&pooled, loop_k)).await {
        Ok(Ok(res)) => json_response(StatusCode::OK, &json!({ "ok": true, "result": res })),
        Ok(Err(e)) => json_response(StatusCode::BAD_REQUEST, &json!({ "ok": false, "error": e })),
        Err(e) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "ok": false, "error": format!("stillness eval task panicked: {e}") }),
        ),
    }
}

// ---------------------------------------------------------------------------
// Tier-1 Reflex Vision endpoints (`/v1/vision/reflex*`, 0 MiB VRAM CPU lane)
// ---------------------------------------------------------------------------

fn parse_request_fovea(body: &Map<String, Value>) -> Option<(f32, f32, f32)> {
    let v = body.get("fovea")?;
    let default_frac = body
        .get("fovea_crop_fraction")
        .and_then(Value::as_f64)
        .map(|f| f as f32)
        .unwrap_or(0.38);
    if let Some(arr) = v.as_array() {
        if arr.len() >= 2 {
            let x = arr[0].as_f64()? as f32;
            let y = arr[1].as_f64()? as f32;
            let frac = arr
                .get(2)
                .and_then(Value::as_f64)
                .map(|f| f as f32)
                .unwrap_or(default_frac);
            return Some((x, y, frac));
        }
    } else if let Some(obj) = v.as_object() {
        let x = obj
            .get("x")
            .or_else(|| obj.get("nx"))
            .and_then(Value::as_f64)? as f32;
        let y = obj
            .get("y")
            .or_else(|| obj.get("ny"))
            .and_then(Value::as_f64)? as f32;
        let frac = obj
            .get("crop_fraction")
            .and_then(Value::as_f64)
            .map(|f| f as f32)
            .unwrap_or(default_frac);
        return Some((x, y, frac));
    }
    None
}

fn handle_reflex_status(state: &AppState) -> Response<RespBody> {
    match &state.reflex_vision {
        Some(rv) => json_response(StatusCode::OK, &json!({ "ok": true, "reflex": rv.status() })),
        None => json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({
                "ok": false,
                "error": "reflex vision not loaded (place blazegaze.awrv at ~/.local/share/awxr/models/blazegaze.awrv or pass --reflex-vision-model)"
            }),
        ),
    }
}

async fn handle_reflex_infer_raw(
    req: Request<Incoming>,
    query: Option<&str>,
    headers: &HeaderMap,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let Some(rv) = state.reflex_vision.clone() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "reflex vision not loaded" }),
        );
    };
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read raw body: {e}") }),
            );
        }
    };
    const HEADER_LEN: usize = 24;
    if raw.len() != HEADER_LEN + EYE_PATCH_BYTES {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({
                "ok": false,
                "error": format!("expected {} bytes (24B pose header + {}B 128x512x3 pixels), got {}", HEADER_LEN + EYE_PATCH_BYTES, EYE_PATCH_BYTES, raw.len())
            }),
        );
    }
    let f32_at = |i: usize| f32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap());
    let head_vec = [f32_at(0), f32_at(1), f32_at(2)];
    let face_o3d = [f32_at(3), f32_at(4), f32_at(5)];

    let is_bgr = !headers
        .get("x-pixel-format")
        .and_then(|v| v.to_str().ok())
        .map(|s| s.trim().eq_ignore_ascii_case("rgb"))
        .unwrap_or(false);
    let qmap = parse_query(query);
    let include_emb = qmap
        .get("no_embedding")
        .map(|v| !matches!(v.as_str(), "1" | "true"))
        .unwrap_or(true)
        && headers
            .get("x-return-embedding")
            .and_then(|v| v.to_str().ok())
            .and_then(parse_bool_str)
            .unwrap_or(true);
    let commit_fovea = qmap
        .get("commit_fovea")
        .and_then(|v| parse_bool_str(v))
        .unwrap_or(true);

    let pixels = raw.slice(HEADER_LEN..);
    match tokio::task::spawn_blocking(move || {
        rv.infer_eye_patch(&pixels, is_bgr, head_vec, face_o3d, commit_fovea, include_emb)
    })
    .await
    {
        Ok(Ok(res)) => json_response(StatusCode::OK, &json!({ "ok": true, "result": res })),
        Ok(Err(e)) => json_response(StatusCode::BAD_REQUEST, &json!({ "ok": false, "error": e })),
        Err(e) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "ok": false, "error": format!("reflex vision task panicked: {e}") }),
        ),
    }
}

async fn handle_reflex_infer_json(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let Some(rv) = state.reflex_vision.clone() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "reflex vision not loaded" }),
        );
    };
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Invalid JSON: {e}") }),
            );
        }
    };
    let Some(b64) = parsed.get("image_b64").and_then(Value::as_str) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "ok": false, "error": "missing string field 'image_b64'" }),
        );
    };
    use base64::Engine as _;
    let decoded = match base64::engine::general_purpose::STANDARD.decode(b64.trim()) {
        Ok(b) => b,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("invalid base64: {e}") }),
            );
        }
    };
    let fmt = parsed
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("bgr")
        .to_ascii_lowercase();
    let (pixels, is_bgr) = if fmt == "bgr" || fmt == "rgb" {
        (decoded, fmt == "bgr")
    } else {
        match image::load_from_memory(&decoded) {
            Ok(img) => {
                let rgb = img.to_rgb8();
                let rgb = if rgb.width() != 512 || rgb.height() != 128 {
                    image::imageops::resize(&rgb, 512, 128, image::imageops::FilterType::Triangle)
                } else {
                    rgb
                };
                (rgb.into_raw(), false)
            }
            Err(e) => {
                return json_response(
                    StatusCode::BAD_REQUEST,
                    &json!({ "ok": false, "error": format!("failed to decode image: {e}") }),
                );
            }
        }
    };
    let parse_vec3 = |k: &str, default: [f32; 3]| -> [f32; 3] {
        parsed
            .get(k)
            .and_then(Value::as_array)
            .filter(|a| a.len() >= 3)
            .map(|a| {
                [
                    a[0].as_f64().unwrap_or(default[0] as f64) as f32,
                    a[1].as_f64().unwrap_or(default[1] as f64) as f32,
                    a[2].as_f64().unwrap_or(default[2] as f64) as f32,
                ]
            })
            .unwrap_or(default)
    };
    let head_vec = parse_vec3("head_vector", [0.0, 0.0, -1.0]);
    let face_o3d = parse_vec3("face_origin_3d", [0.0, 0.0, 50.0]);
    let commit_fovea = parsed
        .get("commit_fovea")
        .and_then(Value::as_bool)
        .unwrap_or(true);
    let include_emb = parsed
        .get("include_embedding")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    match tokio::task::spawn_blocking(move || {
        rv.infer_eye_patch(&pixels, is_bgr, head_vec, face_o3d, commit_fovea, include_emb)
    })
    .await
    {
        Ok(Ok(res)) => json_response(StatusCode::OK, &json!({ "ok": true, "result": res })),
        Ok(Err(e)) => json_response(StatusCode::BAD_REQUEST, &json!({ "ok": false, "error": e })),
        Err(e) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "ok": false, "error": format!("reflex vision task panicked: {e}") }),
        ),
    }
}

async fn handle_reflex_adapt(
    req: Request<Incoming>,
    state: Arc<AppState>,
) -> Response<RespBody> {
    let Some(rv) = state.reflex_vision.clone() else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "reflex vision not loaded" }),
        );
    };
    let raw = match req.collect().await {
        Ok(c) => c.to_bytes(),
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Failed to read body: {e}") }),
            );
        }
    };
    let parsed: Value = match serde_json::from_slice(&raw) {
        Ok(v) => v,
        Err(e) => {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": format!("Invalid JSON: {e}") }),
            );
        }
    };
    let Some(f_arr) = parsed.get("features").and_then(Value::as_array) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "ok": false, "error": "missing array field 'features'" }),
        );
    };
    let Some(t_arr) = parsed.get("targets").and_then(Value::as_array) else {
        return json_response(
            StatusCode::BAD_REQUEST,
            &json!({ "ok": false, "error": "missing array field 'targets'" }),
        );
    };
    let mut features: Vec<Vec<f32>> = Vec::with_capacity(f_arr.len());
    for row in f_arr {
        let Some(cols) = row.as_array() else {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": "feature row must be numeric array" }),
            );
        };
        features.push(
            cols.iter()
                .map(|v| v.as_f64().unwrap_or(0.0) as f32)
                .collect(),
        );
    }
    let mut targets: Vec<[f32; 2]> = Vec::with_capacity(t_arr.len());
    for row in t_arr {
        let Some(cols) = row.as_array().filter(|a| a.len() >= 2) else {
            return json_response(
                StatusCode::BAD_REQUEST,
                &json!({ "ok": false, "error": "target row must be [nx, ny]" }),
            );
        };
        targets.push([
            cols[0].as_f64().unwrap_or(0.5) as f32,
            cols[1].as_f64().unwrap_or(0.5) as f32,
        ]);
    }
    let epochs = parsed.get("epochs").and_then(Value::as_u64).unwrap_or(80) as usize;
    let lr = parsed.get("lr").and_then(Value::as_f64).unwrap_or(0.008) as f32;
    let persist = parsed
        .get("persist")
        .and_then(Value::as_bool)
        .unwrap_or(true);

    match tokio::task::spawn_blocking(move || rv.adapt(&features, &targets, epochs, lr, persist))
        .await
    {
        Ok(Ok(res)) => json_response(StatusCode::OK, &serde_json::to_value(res).unwrap_or_default()),
        Ok(Err(e)) => json_response(StatusCode::BAD_REQUEST, &json!({ "ok": false, "error": e })),
        Err(e) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "ok": false, "error": format!("reflex adapt task panicked: {e}") }),
        ),
    }
}

fn handle_reflex_reset(state: &AppState) -> Response<RespBody> {
    let Some(rv) = &state.reflex_vision else {
        return json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            &json!({ "ok": false, "error": "reflex vision not loaded" }),
        );
    };
    match rv.reset() {
        Ok(()) => json_response(StatusCode::OK, &json!({ "ok": true, "reflex": rv.status() })),
        Err(e) => json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "ok": false, "error": e }),
        ),
    }
}
