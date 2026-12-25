//! Inference backend abstraction (`InferenceBackend` + `PromptTokenizer`) and deterministic
//! `--mock-engine` implementation for full HTTP/SSE/scheduler integration testing without GPU allocation.

use crate::config::KvQuant;
use crate::prefix_kv::PrefixKvOps;
use crate::speculative::SpecBackendOps;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use zeal_ffi::IncrementalUtf8Decoder;

pub const MOE_TOPK_MIN: i32 = 1;
pub const MOE_TOPK_DEFAULT: i32 = 8;
pub const MOE_TOPK_MAX: i32 = 16;

/// Per-request MoE top-k routing configuration (EMNLP 2026 Eq. 4 rescale support).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct MoeRoutingConfig {
    pub top_k: i32,
    pub eq4_rescale: bool,
}

impl Default for MoeRoutingConfig {
    fn default() -> Self {
        Self {
            top_k: MOE_TOPK_DEFAULT,
            eq4_rescale: false,
        }
    }
}

impl MoeRoutingConfig {
    pub fn fast() -> Self {
        Self {
            top_k: MOE_TOPK_DEFAULT,
            eq4_rescale: false,
        }
    }

    pub fn eq4_high_effort() -> Self {
        Self {
            top_k: MOE_TOPK_MAX,
            eq4_rescale: true,
        }
    }

    pub fn mode_label(self) -> &'static str {
        match (self.top_k, self.eq4_rescale) {
            (8, false) => "fast",
            (16, true) => "eq4_high_effort",
            _ => "custom",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: i32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    pub seed: Option<u64>,
    #[serde(default)]
    pub logit_biases: Vec<(i32, f32)>,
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
            logit_biases: Vec::new(),
        }
    }
}

impl SamplingParams {
    pub fn has_penalties(&self) -> bool {
        self.presence_penalty.abs() > 1e-6
            || self.frequency_penalty.abs() > 1e-6
            || (self.repetition_penalty - 1.0).abs() > 1e-6
            || !self.logit_biases.is_empty()
    }

    pub fn needs_host_sampling(&self) -> bool {
        if self.has_penalties() {
            return true;
        }
        if self.temperature <= 1e-5 || self.top_k == 1 {
            return false;
        }
        self.top_k > 1 || self.min_p > 0.0 || self.seed.is_some()
    }

    pub fn effective_gpu_temperature(&self) -> f32 {
        if self.top_k == 1 && !self.has_penalties() {
            0.0
        } else {
            self.temperature
        }
    }
}

/// Thread-safe tokenizer + chat template interface usable from async HTTP handlers
/// without touching the dedicated GPU thread.
pub trait PromptTokenizer: Send + Sync {
    fn format_chat_messages(
        &self,
        messages: &[Value],
        enable_thinking: bool,
        tools: Option<&[Value]>,
    ) -> Result<String, String>;

    fn encode(&self, text: &str) -> Vec<i32>;

    fn decode_token_inc(&self, tok_id: i32, dec: &mut IncrementalUtf8Decoder) -> String;

    fn eos_id(&self) -> i32;

    fn stop_ids(&self) -> &[i32];

    fn token_to_id(&self, tok: &str) -> Option<i32> {
        let ids = self.encode(tok);
        (ids.len() == 1).then_some(ids[0])
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct LoraAdapterEntry {
    pub id: usize,
    pub path: String,
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub dynamic: bool,
    pub architecture: String,
    pub alpha: f32,
    pub rank: usize,
    pub n_tensors: usize,
    pub scale: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
}

#[derive(Debug, Clone)]
pub struct EngineInfo {
    pub engine_name: String,
    pub gguf_path: String,
    pub gguf_basename: String,
    pub gguf_bytes: Option<u64>,
    pub mmproj_basename: Option<String>,
    pub vision_ready: bool,
    pub mmproj_is_pixtral: bool,
    pub mmproj_vram_bytes: usize,
    pub mmproj_dims: Option<zeal_ffi::MmProjDims>,
    pub audio_proj_basename: Option<String>,
    pub audio_ready: bool,
    pub audio_vram_bytes: usize,
    pub audio_dims: Option<zeal_ffi::ffi::AudioProjDims>,
    pub lora_supported: bool,
    pub pkv_lora_keyed: bool,
    pub lora_adapters: Vec<LoraAdapterEntry>,
    pub exp_type: i32,
    pub gpu_exp_layers: usize,
    pub gpu_weights_bytes: u64,
    pub mtp_ready: bool,
    pub mtp_weights_bytes: u64,
    pub dflash2_ready: bool,
    pub dflash2_weights_bytes: u64,
    pub dflash2_quant_mode: Option<i32>,
    pub ple_mode: String,
    pub ple_type: String,
    pub ple_file: Option<String>,
    pub ple_table_bytes: u64,
    pub ple_ram_bytes: u64,
    pub cuda_graph: bool,
    pub max_ctx: usize,
    pub n_slots: usize,
    pub kv_quant: KvQuant,
    pub kv_bytes_per_page: usize,
    pub vocab_size: usize,
    pub eos_id: i32,
    pub stop_ids: HashSet<i32>,
    pub n_experts: usize,
    pub moe_routing_supported: bool,
    pub default_moe_routing: MoeRoutingConfig,
    pub hadamard_block: Option<u64>,
    pub quant_policy: Option<String>,
    pub features: Value,
}

/// GPU / inference backend trait owned exclusively by the dedicated OS scheduler thread.
pub trait InferenceBackend: PrefixKvOps + SpecBackendOps + Send + 'static {
    fn info(&self) -> &EngineInfo;
    fn kv_stats(&self) -> (usize, usize);
    fn ple_io_json(&self) -> Value {
        json!({ "mode": self.info().ple_mode })
    }
    fn slot_reset(&mut self, slot: usize);

    fn prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[i32],
        hist_prefix: &[i32],
        start_pos: usize,
        is_last: bool,
    ) -> Result<i32, String>;

    fn encode_image_rgb(
        &mut self,
        _rgb_chw: &[f32],
        _width: i32,
        _height: i32,
    ) -> Result<(Vec<f32>, i32, i32), String> {
        Err("vision mmproj not supported on this backend".into())
    }

    fn encode_mel(
        &mut self,
        _mel_f32: &[f32],
        _n_mels: i32,
        _n_frames: i32,
    ) -> Result<(Vec<f32>, i32), String> {
        Err("audio audioproj not supported on this backend".into())
    }

    #[allow(clippy::too_many_arguments)]
    fn prefill_mm_chunk(
        &mut self,
        _slot: usize,
        _tokens: &[i32],
        _hist_prefix: &[i32],
        _vis_embd: &[f32],
        _ext_row_ids: &[i32],
        _pos_thw_flat: &[i32],
        _start_pos: usize,
        _is_last: bool,
    ) -> Result<i32, String> {
        Err("vision prefill_mm_chunk not supported on this backend".into())
    }

    fn set_slot_rope_delta(&mut self, _slot: usize, _rope_delta: i32) {}

    fn apply_slot_lora(&mut self, _slot: usize, _scales: &[(usize, f32)]) {}

    /// Maximum hardware LoRA adapter slots supported by this backend.
    fn lora_max_adapters(&self) -> usize {
        0
    }

    /// True if LoRA scales are applied engine-globally (e.g. Bonsai/Qwen3.5) rather than per-KV-slot (Qwen4).
    fn lora_is_global_scale(&self) -> bool {
        false
    }

    /// Upload a parsed GGUF LoRA adapter into hardware slot `hw_slot` on the GPU scheduler thread.
    fn load_lora_hw_slot(
        &mut self,
        _hw_slot: usize,
        _adapter: zeal_ffi::lora::LoraAdapterGguf,
    ) -> Result<zeal_ffi::lora::LoraAdapterInfo, String> {
        Err("dynamic LoRA hot-loading not supported on this backend".into())
    }

    /// Unload a LoRA adapter from hardware slot `hw_slot`, freeing VRAM/CPU backing tensors.
    fn unload_lora_hw_slot(&mut self, _hw_slot: usize) -> Result<(), String> {
        Err("dynamic LoRA unloading not supported on this backend".into())
    }

    fn set_moe_routing(&mut self, _routing: MoeRoutingConfig) -> Result<(), String> {
        Ok(())
    }

    fn sample_last_gpu(&mut self, temperature: f32, top_p: f32, seed: u64) -> i32;

    fn gpu_penalties_supported(&self) -> bool {
        false
    }

    fn sample_last_gpu_ex(
        &mut self,
        params: &SamplingParams,
        _recent_ids: &[i32],
        seed: u64,
    ) -> Result<i32, String> {
        Ok(self.sample_last_gpu(params.effective_gpu_temperature(), params.top_p, seed))
    }

    #[allow(clippy::too_many_arguments)]
    fn batch_decode_sampled_ex(
        &mut self,
        slots: &[i32],
        toks: &[i32],
        positions: &[i32],
        hists: &[&[i32]],
        params: &[&SamplingParams],
        temps: &[f32],
        top_ps: &[f32],
        seeds: &[u64],
        out_ids: &mut [i32],
    ) -> Result<(), String> {
        let _ = params;
        self.batch_decode_sampled(slots, toks, positions, hists, temps, top_ps, seeds, out_ids)
    }

    fn sample_last_host(
        &mut self,
        greedy_id: i32,
        params: &SamplingParams,
        hist: &[i32],
        gen_ids: &[i32],
        seed: u64,
    ) -> i32;

    #[allow(clippy::too_many_arguments)]
    fn batch_decode_sampled(
        &mut self,
        slots: &[i32],
        toks: &[i32],
        positions: &[i32],
        hists: &[&[i32]],
        temps: &[f32],
        top_ps: &[f32],
        seeds: &[u64],
        out_ids: &mut [i32],
    ) -> Result<(), String>;

    #[allow(clippy::too_many_arguments)]
    fn batch_decode_host_sampled(
        &mut self,
        slots: &[i32],
        toks: &[i32],
        positions: &[i32],
        hists: &[&[i32]],
        params: &[&SamplingParams],
        gen_ids: &[&[i32]],
        seeds: &[u64],
        out_ids: &mut [i32],
    ) -> Result<(), String>;

    fn spec_init(&mut self, k: usize) -> bool;

    #[allow(clippy::too_many_arguments)]
    fn spec_step(
        &mut self,
        slot: usize,
        toks: &[i32],
        hist_prefix: &[i32],
        pos: usize,
        temperature: f32,
        top_p: f32,
        seed: u64,
        out_emit: &mut [i32; 16],
    ) -> i32;
}

/// Detect whether an OpenAI message contains vision/multimodal image or video inputs.
pub fn message_contains_vision_input(msg: &Value) -> bool {
    let Some(obj) = msg.as_object() else {
        return false;
    };
    if let Some(arr) = obj.get("images").and_then(Value::as_array) {
        if !arr.is_empty() {
            return true;
        }
    }
    if let Some(parts) = obj.get("content").and_then(Value::as_array) {
        for part in parts {
            if let Some(po) = part.as_object() {
                if po.contains_key("image_url") || po.contains_key("image") {
                    return true;
                }
                if let Some(pt) = po.get("type").and_then(Value::as_str) {
                    let low = pt.trim().to_ascii_lowercase();
                    if matches!(
                        low.as_str(),
                        "image_url" | "image" | "input_image" | "video_url" | "video" | "input_video"
                    ) {
                        return true;
                    }
                }
            }
        }
    }
    false
}

/// Simple Qwen4-compatible chat message formatter (used by MockTokenizer; RealBackend delegates to `zeal-ffi`).
pub fn format_basic_qwen4_messages(
    messages: &[Value],
    enable_thinking: bool,
    tools: Option<&[Value]>,
) -> String {
    let mut out = String::new();
    if let Some(tools_list) = tools {
        if !tools_list.is_empty() {
            out.push_str("<|im_start|>system\nYou have access to tools:\n");
            for t in tools_list {
                if let Ok(s) = serde_json::to_string(t) {
                    out.push_str(&s);
                    out.push('\n');
                }
            }
            out.push_str("<|im_end|>\n");
        }
    }
    for m in messages {
        let role = m
            .get("role")
            .and_then(Value::as_str)
            .unwrap_or("user");
        let mut content = match m.get("content") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Array(parts)) => parts
                .iter()
                .filter_map(|p| p.get("text").and_then(Value::as_str))
                .collect::<Vec<_>>()
                .join("\n"),
            _ => String::new(),
        };
        if role == "assistant" {
            if let Some(rc) = m
                .get("reasoning_content")
                .and_then(Value::as_str)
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
        out.push_str("<|im_start|>");
        out.push_str(role);
        out.push('\n');
        out.push_str(&content);
        out.push_str("<|im_end|>\n");
    }
    out.push_str("<|im_start|>assistant\n");
    if enable_thinking {
        out.push_str("<think>\n");
    }
    out
}

/// Fast pure-Rust host logits sampler (fallback / mock use).
pub fn sample_logits_host(
    logits: &[f32],
    greedy_id: i32,
    params: &SamplingParams,
    hist: &[i32],
    gen_ids: &[i32],
    seed: u64,
) -> i32 {
    let vocab = logits.len();
    if vocab == 0 {
        return greedy_id;
    }
    let has_penalties = params.has_penalties();
    if (params.temperature <= 1e-5 || params.top_k == 1) && !has_penalties {
        return greedy_id;
    }

    let adjusted: Vec<f32> = if has_penalties {
        let mut buf = logits.to_vec();
        if (params.repetition_penalty - 1.0).abs() > 1e-6 && !hist.is_empty() {
            let start = hist.len().saturating_sub(2048);
            let mut seen = HashSet::with_capacity(hist.len() - start);
            for &tid in &hist[start..] {
                if tid >= 0 && (tid as usize) < vocab && seen.insert(tid) {
                    let v = &mut buf[tid as usize];
                    if *v > 0.0 {
                        *v /= params.repetition_penalty;
                    } else {
                        *v *= params.repetition_penalty;
                    }
                }
            }
        }
        if (params.presence_penalty.abs() > 1e-6 || params.frequency_penalty.abs() > 1e-6)
            && !gen_ids.is_empty()
        {
            let mut counts: HashMap<i32, u32> = HashMap::new();
            for &tid in gen_ids {
                if tid >= 0 && (tid as usize) < vocab {
                    *counts.entry(tid).or_insert(0) += 1;
                }
            }
            for (tid, cnt) in counts {
                buf[tid as usize] -=
                    params.presence_penalty + params.frequency_penalty * (cnt as f32);
            }
        }
        if !params.logit_biases.is_empty() {
            crate::loop_steer::apply_logit_biases(&mut buf, &params.logit_biases);
        }
        buf
    } else {
        Vec::new()
    };
    let slice: &[f32] = if has_penalties { &adjusted } else { logits };

    if params.temperature <= 1e-5 || params.top_k == 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in slice.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as i32;
    }

    let temp = params.temperature.max(1e-5) as f64;
    let inv_t = 1.0 / temp;
    let mut max_v = f32::NEG_INFINITY;
    for &v in slice {
        if v > max_v {
            max_v = v;
        }
    }
    let thresh = max_v - (20.0 * temp) as f32;
    let mut cands: Vec<(f32, usize)> = slice
        .iter()
        .enumerate()
        .filter_map(|(i, &v)| if v >= thresh { Some((v, i)) } else { None })
        .collect();
    if cands.is_empty() {
        return greedy_id;
    }
    cands.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    if params.top_k > 1 && (params.top_k as usize) < cands.len() {
        cands.truncate(params.top_k as usize);
    }

    let mx = cands[0].0 as f64;
    let mut probs: Vec<(f64, usize)> = Vec::with_capacity(cands.len());
    let mut sum = 0.0f64;
    for (v, idx) in cands {
        let p = ((v as f64 - mx) * inv_t).exp();
        sum += p;
        probs.push((p, idx));
    }
    if !sum.is_finite() || sum <= 0.0 {
        return probs[0].1 as i32;
    }
    for (p, _) in &mut probs {
        *p /= sum;
    }

    if params.min_p > 0.0 && params.min_p < 1.0 && probs.len() > 1 {
        let cut = (params.min_p as f64) * probs[0].0;
        probs.retain(|(p, _)| *p >= cut);
        if probs.is_empty() {
            return greedy_id;
        }
        let s: f64 = probs.iter().map(|(p, _)| *p).sum();
        if s > 0.0 {
            for (p, _) in &mut probs {
                *p /= s;
            }
        }
    }

    if params.top_p > 0.0 && params.top_p < 1.0 && probs.len() > 1 {
        let mut cdf = 0.0f64;
        let mut keep = 0usize;
        for (p, _) in &probs {
            cdf += *p;
            keep += 1;
            if cdf >= params.top_p as f64 {
                break;
            }
        }
        probs.truncate(keep.max(1));
        let s: f64 = probs.iter().map(|(p, _)| *p).sum();
        if s > 0.0 {
            for (p, _) in &mut probs {
                *p /= s;
            }
        }
    }

    // SplitMix64 uniform [0, 1)
    let mut z = seed.wrapping_add(0x9E3779B97F4A7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
    z ^= z >> 31;
    let u = ((z >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));

    let mut acc = 0.0f64;
    for (p, idx) in &probs {
        acc += *p;
        if acc >= u {
            return *idx as i32;
        }
    }
    probs.last().map(|(_, idx)| *idx as i32).unwrap_or(greedy_id)
}

// ===========================================================================
// Deterministic Mock Engine (for `--mock-engine` & full integration testing)
// ===========================================================================

const MOCK_EOS_ID: i32 = 256;
const MOCK_VOCAB_SIZE: usize = 512;

/// Byte-level mock tokenizer: bytes 0..255 map to token IDs 0..255, EOS = 256.
pub struct MockTokenizer {
    stop_ids: Vec<i32>,
}

impl Default for MockTokenizer {
    fn default() -> Self {
        Self {
            stop_ids: vec![MOCK_EOS_ID],
        }
    }
}

impl PromptTokenizer for MockTokenizer {
    fn format_chat_messages(
        &self,
        messages: &[Value],
        enable_thinking: bool,
        tools: Option<&[Value]>,
    ) -> Result<String, String> {
        Ok(format_basic_qwen4_messages(messages, enable_thinking, tools))
    }

    fn encode(&self, text: &str) -> Vec<i32> {
        text.as_bytes().iter().map(|&b| b as i32).collect()
    }

    fn decode_token_inc(&self, tok_id: i32, dec: &mut IncrementalUtf8Decoder) -> String {
        if tok_id == MOCK_EOS_ID {
            dec.push_special("<|im_end|>")
        } else if (0..256).contains(&tok_id) {
            dec.push_bytes(&[tok_id as u8])
        } else {
            dec.push_bytes(b"?")
        }
    }

    fn eos_id(&self) -> i32 {
        MOCK_EOS_ID
    }

    fn stop_ids(&self) -> &[i32] {
        &self.stop_ids
    }
}

#[derive(Default)]
struct MockSlotState {
    prompt_bytes: Vec<u8>,
    script: Vec<i32>,
    cursor: usize,
    pages_used: usize,
    lora_scales: Vec<(usize, f32)>,
}

pub struct MockBackend {
    info: EngineInfo,
    step_delay: Duration,
    prefill_delay: Duration,
    slots: Vec<MockSlotState>,
    total_pages: usize,
    pkv_enabled: bool,
    pkv_entries: Vec<(u64, Vec<i32>)>,
    pkv_hits: i64,
    pkv_misses: i64,
    pkv_inserts: i64,
    pkv_saved_tokens: i64,
    spec_ready: bool,
    active_moe_routing: MoeRoutingConfig,
    moe_routing_log: Option<Arc<Mutex<Vec<(&'static str, Vec<usize>, MoeRoutingConfig)>>>>,
    max_lora_adapters: usize,
    loaded_loras: HashMap<usize, zeal_ffi::lora::LoraAdapterGguf>,
}

impl MockBackend {
    pub fn new(
        n_slots: usize,
        max_ctx: usize,
        max_pages: usize,
        kv_quant: KvQuant,
        step_delay_ms: u64,
        prefill_delay_ms: u64,
        pkv_enabled: bool,
    ) -> Self {
        let n_slots = n_slots.max(1);
        let total_pages = if max_pages > 0 {
            max_pages
        } else {
            max_ctx.div_ceil(64).max(64)
        };
        let mut stop_ids = HashSet::new();
        stop_ids.insert(MOCK_EOS_ID);

        let info = EngineInfo {
            engine_name: "awzeal-qwen4-v2-mock".to_string(),
            gguf_path: "mock://AitherZeal-35B-Mock.gguf".to_string(),
            gguf_basename: "AitherZeal-35B-Mock.gguf".to_string(),
            gguf_bytes: Some(0),
            mmproj_basename: None,
            vision_ready: false,
            mmproj_is_pixtral: false,
            mmproj_vram_bytes: 0,
            mmproj_dims: None,
            audio_proj_basename: None,
            audio_ready: false,
            audio_vram_bytes: 0,
            audio_dims: None,
            lora_supported: true,
            pkv_lora_keyed: pkv_enabled,
            lora_adapters: Vec::new(),
            exp_type: 12,
            gpu_exp_layers: 40,
            gpu_weights_bytes: 0,
            mtp_ready: false,
            mtp_weights_bytes: 0,
            dflash2_ready: false,
            dflash2_weights_bytes: 0,
            dflash2_quant_mode: None,
            ple_mode: "mock".to_string(),
            ple_type: "Q5_0".to_string(),
            ple_file: None,
            ple_table_bytes: 0,
            ple_ram_bytes: 0,
            cuda_graph: false,
            max_ctx,
            n_slots,
            kv_quant,
            kv_bytes_per_page: kv_quant.page_bytes(),
            vocab_size: MOCK_VOCAB_SIZE,
            eos_id: MOCK_EOS_ID,
            stop_ids,
            n_experts: 256,
            moe_routing_supported: true,
            default_moe_routing: MoeRoutingConfig::default(),
            hadamard_block: Some(512),
            quant_policy: Some("PTQ1_0-mock".to_string()),
            features: json!({
                "unified": true,
                "mock": true,
                "prefix_kv": pkv_enabled,
                "spec_api": true,
                "dflash2_ready": false,
                "n_experts": 256,
            }),
        };

        Self {
            info,
            step_delay: Duration::from_millis(step_delay_ms),
            prefill_delay: Duration::from_millis(prefill_delay_ms),
            slots: (0..n_slots).map(|_| MockSlotState::default()).collect(),
            total_pages,
            pkv_enabled,
            pkv_entries: Vec::new(),
            pkv_hits: 0,
            pkv_misses: 0,
            pkv_inserts: 0,
            pkv_saved_tokens: 0,
            spec_ready: false,
            active_moe_routing: MoeRoutingConfig::default(),
            moe_routing_log: None,
            max_lora_adapters: 64,
            loaded_loras: HashMap::new(),
        }
    }

    pub fn with_max_lora_adapters(mut self, max_adapters: usize) -> Self {
        self.max_lora_adapters = max_adapters;
        self
    }

    /// Compute deterministic low-rank LoRA logit delta `sum_i scale_i * (alpha_i / rank_i) * B_i * (A_i * x)`
    /// across all active loaded GGUF LoRA adapters on a slot.
    pub fn compute_lora_logit_delta(
        &self,
        prompt_bytes: &[u8],
        lora_scales: &[(usize, f32)],
    ) -> [f32; 16] {
        let mut delta = [0.0f32; 16];
        for &(hw_slot, scale) in lora_scales {
            if scale.abs() <= 1e-8 {
                continue;
            }
            let Some(ad) = self.loaded_loras.get(&hw_slot) else {
                continue;
            };
            let base_scale = if ad.rank > 0 {
                scale * (ad.alpha / (ad.rank as f32))
            } else {
                0.0
            };
            if base_scale.abs() <= 1e-8 {
                continue;
            }
            for pair in &ad.pairs {
                let in_dim = pair.in_dim.max(0) as usize;
                let out_dim = pair.out_dim.max(0) as usize;
                let rank = pair.rank.max(0) as usize;
                if in_dim == 0 || out_dim == 0 || rank == 0 {
                    continue;
                }
                let mut h = vec![0.0f32; rank];
                for r in 0..rank {
                    let row = &pair.lora_a[r * in_dim..(r + 1) * in_dim];
                    let mut acc = 0.0f32;
                    for (k, &a_val) in row.iter().enumerate() {
                        let b = if prompt_bytes.is_empty() {
                            1.0f32
                        } else {
                            let byte = prompt_bytes[k % prompt_bytes.len()] as f32;
                            (byte - 64.0) / 64.0 + 0.25
                        };
                        acc += a_val * b;
                    }
                    h[r] = acc;
                }
                for o in 0..out_dim {
                    let b_row = &pair.lora_b[o * rank..(o + 1) * rank];
                    let mut y = 0.0f32;
                    for r in 0..rank {
                        y += b_row[r] * h[r];
                    }
                    delta[o % delta.len()] += base_scale * y;
                }
            }
        }
        delta
    }

    pub fn with_lora_adapters(mut self, adapters: Vec<LoraAdapterEntry>) -> Self {
        self.info.lora_adapters = adapters;
        self
    }

    pub fn with_default_moe_routing(mut self, cfg: MoeRoutingConfig) -> Self {
        self.info.default_moe_routing = cfg;
        self.active_moe_routing = cfg;
        self
    }

    pub fn with_moe_routing_log(
        mut self,
        log: Arc<Mutex<Vec<(&'static str, Vec<usize>, MoeRoutingConfig)>>>,
    ) -> Self {
        self.moe_routing_log = Some(log);
        self
    }

    pub fn with_audio(mut self, dims: zeal_ffi::ffi::AudioProjDims) -> Self {
        self.info.audio_proj_basename = Some("mock-audioproj.gguf".to_string());
        self.info.audio_ready = true;
        self.info.audio_vram_bytes = 64 * 1024 * 1024;
        self.info.audio_dims = Some(dims);
        self
    }

    pub fn with_vision(mut self, dims: zeal_ffi::MmProjDims, is_pixtral: bool) -> Self {
        self.info.mmproj_basename = Some("mock-mmproj.gguf".to_string());
        self.info.vision_ready = true;
        self.info.mmproj_is_pixtral = is_pixtral;
        self.info.mmproj_vram_bytes = 256 * 1024 * 1024;
        self.info.mmproj_dims = Some(dims);
        self
    }

    fn build_script_for_prompt(prompt_bytes: &[u8]) -> Vec<i32> {
        let prompt = String::from_utf8_lossy(prompt_bytes);
        let reply = if prompt.contains("[LOOP_THINK]") {
            "Wait let me check again. ".repeat(24)
        } else if prompt.contains("[LOOP_CONTENT]") {
            "Make a sandwich\n".repeat(36)
        } else if prompt.contains("[TOOL]") || prompt.contains("You have access to tools:") {
            if prompt.ends_with("<think>\n") || prompt.contains("[THINK]") {
                "Inspecting requested tool.</think>\n<tool_call>{\"name\":\"get_status\",\"arguments\":{\"target\":\"gpu0\"}}</tool_call>".to_string()
            } else {
                "<tool_call>{\"name\":\"get_status\",\"arguments\":{\"target\":\"gpu0\"}}</tool_call>".to_string()
            }
        } else if prompt.ends_with("<think>\n") {
            "Evaluating prompt on Aither native Rust engine.</think>\nHello from awzeal-d native Rust Plane 1.".to_string()
        } else if prompt.contains("[THINK]") {
            "<think>Evaluating prompt on Aither native Rust engine.</think>\nHello from awzeal-d native Rust Plane 1.".to_string()
        } else if prompt.contains("[LONG_STREAM]") {
            "AitherOS native Rust streaming token sequence 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20.".to_string()
        } else {
            "Hello from awzeal-d native Rust engine.".to_string()
        };
        let mut ids: Vec<i32> = reply.as_bytes().iter().map(|&b| b as i32).collect();
        ids.push(MOCK_EOS_ID);
        ids
    }

    fn next_script_token(st: &mut MockSlotState) -> i32 {
        if st.cursor < st.script.len() {
            let tok = st.script[st.cursor];
            st.cursor += 1;
            tok
        } else {
            MOCK_EOS_ID
        }
    }
}

impl PrefixKvOps for MockBackend {
    fn pkv_enabled(&self) -> bool {
        self.pkv_enabled
    }

    fn pkv_lora_keyed(&self) -> bool {
        self.pkv_enabled
    }

    fn pkv_lookup(&self, ids: &[i32], max_p: usize, lora_key: u64) -> Option<(usize, i32)> {
        if !self.pkv_enabled {
            return None;
        }
        let mut best: Option<(usize, i32)> = None;
        for (idx, (lk, ent)) in self.pkv_entries.iter().enumerate() {
            let p = ent.len();
            if *lk == lora_key
                && p <= max_p
                && p <= ids.len()
                && ids[..p] == ent[..]
                && best.map(|(bp, _)| p > bp).unwrap_or(true)
            {
                best = Some((p, idx as i32));
            }
        }
        best
    }

    fn pkv_restore(&mut self, entry_id: i32, slot: usize) -> i32 {
        let Some((_, ent)) = self.pkv_entries.get(entry_id as usize) else {
            self.pkv_misses += 1;
            return 0;
        };
        let p = ent.len();
        if let Some(st) = self.slots.get_mut(slot) {
            st.prompt_bytes = ent.iter().map(|&x| (x & 0xFF) as u8).collect();
            st.pages_used = p.div_ceil(64);
        }
        self.pkv_hits += 1;
        self.pkv_saved_tokens += p as i64;
        p as i32
    }

    fn pkv_insert(&mut self, _slot: usize, ids: &[i32], p: usize, lora_key: u64) -> i32 {
        if !self.pkv_enabled || p == 0 || p > ids.len() {
            return -1;
        }
        let slice = ids[..p].to_vec();
        if let Some(pos) = self
            .pkv_entries
            .iter()
            .position(|(lk, e)| *lk == lora_key && e == &slice)
        {
            return pos as i32;
        }
        if self.pkv_entries.len() >= 8 {
            self.pkv_entries.remove(0);
        }
        self.pkv_entries.push((lora_key, slice));
        self.pkv_inserts += 1;
        (self.pkv_entries.len() - 1) as i32
    }

    fn pkv_stats(&self) -> Option<[i64; 16]> {
        let (used, total) = self.kv_stats();
        Some([
            if self.pkv_enabled { 1 } else { 0 },
            8,
            self.pkv_entries.len() as i64,
            0,
            0,
            0,
            self.pkv_inserts,
            self.pkv_hits,
            self.pkv_misses,
            0,
            0,
            self.pkv_saved_tokens,
            0,
            used as i64,
            total as i64,
            self.info.kv_bytes_per_page as i64,
        ])
    }
}

impl SpecBackendOps for MockBackend {
    fn spec_available(&self) -> bool {
        true
    }
    fn df2_ready(&self) -> bool {
        false
    }
    fn sam_available(&self) -> bool {
        false
    }
    fn df2_propose(
        &mut self,
        _slot: usize,
        _anchor_tok: i32,
        _ctx_pos: usize,
        _b_prop: usize,
        _out_block: &mut [i32; 16],
        _out_confs: &mut [f32; 16],
    ) -> i32 {
        0
    }
    fn sam_create(&mut self, _max_ctx_hint: usize) -> Option<usize> {
        None
    }
    fn sam_free(&mut self, _sam_handle: usize) {}
    fn sam_reset(&mut self, _sam_handle: usize) {}
    fn sam_append(&mut self, _sam_handle: usize, _toks: &[i32]) -> i32 {
        0
    }
    fn sam_propose(
        &mut self,
        _sam_handle: usize,
        _k_req: usize,
        _min_ctx_len: usize,
        _ewma_alpha: f32,
        _out_buf: &mut [i32; 32],
        _meta3: &mut [i32; 3],
    ) -> i32 {
        0
    }
}

impl InferenceBackend for MockBackend {
    fn info(&self) -> &EngineInfo {
        &self.info
    }

    fn kv_stats(&self) -> (usize, usize) {
        let used: usize = self.slots.iter().map(|s| s.pages_used).sum();
        (used.min(self.total_pages), self.total_pages)
    }

    fn slot_reset(&mut self, slot: usize) {
        if let Some(st) = self.slots.get_mut(slot) {
            st.prompt_bytes.clear();
            st.script.clear();
            st.cursor = 0;
            st.pages_used = 0;
            st.lora_scales.clear();
        }
    }

    fn apply_slot_lora(&mut self, slot: usize, scales: &[(usize, f32)]) {
        if let Some(st) = self.slots.get_mut(slot) {
            st.lora_scales = scales
                .iter()
                .copied()
                .filter(|(_, s)| s.abs() > 1e-8)
                .collect();
        }
    }

    fn lora_max_adapters(&self) -> usize {
        self.max_lora_adapters
    }

    fn load_lora_hw_slot(
        &mut self,
        hw_slot: usize,
        adapter: zeal_ffi::lora::LoraAdapterGguf,
    ) -> Result<zeal_ffi::lora::LoraAdapterInfo, String> {
        if hw_slot >= self.max_lora_adapters {
            return Err(format!(
                "mock LoRA hw_slot {hw_slot} exceeds max {}",
                self.max_lora_adapters
            ));
        }
        let info = zeal_ffi::lora::LoraAdapterInfo {
            id: hw_slot,
            path: adapter.path.clone(),
            architecture: adapter.architecture.clone(),
            alpha: adapter.alpha,
            rank: adapter.rank,
            n_tensors: adapter.pairs.len(),
        };
        self.loaded_loras.insert(hw_slot, adapter);
        Ok(info)
    }

    fn unload_lora_hw_slot(&mut self, hw_slot: usize) -> Result<(), String> {
        self.loaded_loras.remove(&hw_slot);
        for st in &mut self.slots {
            st.lora_scales.retain(|(id, _)| *id != hw_slot);
        }
        Ok(())
    }

    fn set_moe_routing(&mut self, routing: MoeRoutingConfig) -> Result<(), String> {
        if routing.top_k < MOE_TOPK_MIN || routing.top_k > MOE_TOPK_MAX {
            return Err(format!("invalid mock moe_top_k={}", routing.top_k));
        }
        self.active_moe_routing = routing;
        Ok(())
    }

    fn prefill_chunk(
        &mut self,
        slot: usize,
        tokens: &[i32],
        _hist_prefix: &[i32],
        start_pos: usize,
        is_last: bool,
    ) -> Result<i32, String> {
        if let Some(ref log) = self.moe_routing_log {
            log.lock().push(("prefill", vec![slot], self.active_moe_routing));
        }
        if !self.prefill_delay.is_zero() {
            thread::sleep(self.prefill_delay);
        }
        let st = self
            .slots
            .get_mut(slot)
            .ok_or_else(|| format!("invalid mock slot {slot}"))?;
        for &t in tokens {
            st.prompt_bytes.push((t & 0xFF) as u8);
        }
        st.pages_used = (start_pos + tokens.len()).div_ceil(64);
        if is_last {
            let prompt_clone = st.prompt_bytes.clone();
            let lora_scales = st.lora_scales.clone();
            let lora_delta = self.compute_lora_logit_delta(&prompt_clone, &lora_scales);
            let max_delta = lora_delta
                .iter()
                .map(|v| v.abs())
                .fold(0.0f32, f32::max);
            let st = self
                .slots
                .get_mut(slot)
                .ok_or_else(|| format!("invalid mock slot {slot}"))?;
            st.script = if max_delta > 1e-6 {
                let sum_signed: f32 = lora_delta.iter().sum();
                let perturbed = format!(
                    "[lora-active max_delta={max_delta:.4} sum={sum_signed:.4}] Adapted output from awzeal-d."
                );
                let mut ids: Vec<i32> = perturbed.as_bytes().iter().map(|&b| b as i32).collect();
                ids.push(MOCK_EOS_ID);
                ids
            } else {
                Self::build_script_for_prompt(&st.prompt_bytes)
            };
            st.cursor = 0;
            Ok(Self::next_script_token(st))
        } else {
            Ok(0)
        }
    }

    fn encode_image_rgb(
        &mut self,
        _rgb_chw: &[f32],
        width: i32,
        height: i32,
    ) -> Result<(Vec<f32>, i32, i32), String> {
        let Some(dims) = self.info.mmproj_dims else {
            return Err("vision mmproj not loaded".into());
        };
        let factor = (dims.patch * dims.merge).max(1);
        let nx = width / factor;
        let ny = height / factor;
        Ok((
            vec![0.01f32; (nx * ny) as usize * (dims.proj_dim as usize)],
            nx,
            ny,
        ))
    }

    fn encode_mel(
        &mut self,
        _mel_f32: &[f32],
        n_mels: i32,
        n_frames: i32,
    ) -> Result<(Vec<f32>, i32), String> {
        let Some(dims) = self.info.audio_dims else {
            return Err("audio audioproj not loaded".into());
        };
        if n_mels != dims.n_mels {
            return Err(format!("mel n_mels={n_mels} != {}", dims.n_mels));
        }
        let n_toks = crate::audio::expected_audio_tokens(
            n_frames as usize,
            dims.downsample.max(1) as usize,
        );
        Ok((vec![0.01f32; n_toks * (dims.d_out as usize)], n_toks as i32))
    }

    fn prefill_mm_chunk(
        &mut self,
        slot: usize,
        tokens: &[i32],
        hist_prefix: &[i32],
        _vis_embd: &[f32],
        _ext_row_ids: &[i32],
        _pos_thw_flat: &[i32],
        start_pos: usize,
        is_last: bool,
    ) -> Result<i32, String> {
        self.prefill_chunk(slot, tokens, hist_prefix, start_pos, is_last)
    }

    fn sample_last_gpu(&mut self, _temperature: f32, _top_p: f32, _seed: u64) -> i32 {
        // In mock mode, first token was already returned as greedy by prefill_chunk; return fallback if invoked
        b' ' as i32
    }

    fn sample_last_host(
        &mut self,
        greedy_id: i32,
        _params: &SamplingParams,
        _hist: &[i32],
        _gen_ids: &[i32],
        _seed: u64,
    ) -> i32 {
        greedy_id
    }

    fn batch_decode_sampled(
        &mut self,
        slots: &[i32],
        _toks: &[i32],
        positions: &[i32],
        _hists: &[&[i32]],
        _temps: &[f32],
        _top_ps: &[f32],
        _seeds: &[u64],
        out_ids: &mut [i32],
    ) -> Result<(), String> {
        if let Some(ref log) = self.moe_routing_log {
            let slot_vec: Vec<usize> = slots.iter().map(|&s| s.max(0) as usize).collect();
            log.lock().push(("decode", slot_vec, self.active_moe_routing));
        }
        if !self.step_delay.is_zero() {
            thread::sleep(self.step_delay);
        }
        for (bi, &slot_i32) in slots.iter().enumerate() {
            let st = self
                .slots
                .get_mut(slot_i32 as usize)
                .ok_or_else(|| format!("invalid mock slot {slot_i32}"))?;
            st.pages_used = ((positions[bi].max(0) as usize) + 64) / 64;
            out_ids[bi] = Self::next_script_token(st);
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
        self.spec_ready = true;
        true
    }

    fn spec_step(
        &mut self,
        slot: usize,
        toks: &[i32],
        _hist_prefix: &[i32],
        pos: usize,
        _temperature: f32,
        _top_p: f32,
        _seed: u64,
        out_emit: &mut [i32; 16],
    ) -> i32 {
        if let Some(ref log) = self.moe_routing_log {
            log.lock().push(("spec", vec![slot], self.active_moe_routing));
        }
        if !self.step_delay.is_zero() {
            thread::sleep(self.step_delay);
        }
        let Some(st) = self.slots.get_mut(slot) else {
            return -1;
        };
        let mut emitted = 0usize;
        // Verify drafted tokens against mock script (accept matching prefix + 1 bonus token)
        for &draft_tok in toks.iter().skip(1) {
            let target = Self::next_script_token(st);
            out_emit[emitted] = target;
            emitted += 1;
            if target != draft_tok || target == MOCK_EOS_ID || emitted >= 15 {
                st.pages_used = (pos + emitted).div_ceil(64);
                return emitted as i32;
            }
        }
        let bonus = Self::next_script_token(st);
        out_emit[emitted] = bonus;
        emitted += 1;
        st.pages_used = (pos + emitted).div_ceil(64);
        emitted as i32
    }
}
