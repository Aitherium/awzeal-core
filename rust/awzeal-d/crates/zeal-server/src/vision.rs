//! Native Qwen4-VL multimodal image decoding, smart-resize, CHW normalization,
//! and 3D IM-RoPE prefill plan construction for `awzeal-d`.

use base64::Engine as _;
use image::imageops::FilterType;
use serde_json::Value;

use crate::audio::{decode_input_audio_part, AudioConfig, AudioPrefillData, RawAudioClip};
use crate::backend::PromptTokenizer;

#[derive(Debug, Clone)]
pub enum MultimodalError {
    InvalidInput(String),
    InvalidAudioInput(String),
    ContextLengthExceeded(String),
}

impl std::fmt::Display for MultimodalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidInput(s) | Self::InvalidAudioInput(s) | Self::ContextLengthExceeded(s) => {
                f.write_str(s)
            }
        }
    }
}

pub const DEFAULT_VISION_START_ID: i32 = 248_053;
pub const DEFAULT_VISION_END_ID: i32 = 248_054;
pub const DEFAULT_IMAGE_PAD_ID: i32 = 248_056;

// Mistral-3 Tekken multimodal special token defaults
pub const MISTRAL3_BOS_ID: i32 = 1;
pub const MISTRAL3_EOS_ID: i32 = 2;
pub const MISTRAL3_INST_START_ID: i32 = 3;
pub const MISTRAL3_INST_END_ID: i32 = 4;
pub const MISTRAL3_IMG_ID: i32 = 10;
pub const MISTRAL3_IMG_BREAK_ID: i32 = 12;
pub const MISTRAL3_IMG_END_ID: i32 = 13;
pub const MISTRAL3_SYS_START_ID: i32 = 17;
pub const MISTRAL3_SYS_END_ID: i32 = 18;
pub const MISTRAL3_AUDIO_ID: i32 = 24;
pub const MISTRAL3_BEGIN_AUDIO_ID: i32 = 25;

#[derive(Debug, Clone)]
pub struct PreprocessedImage {
    pub chw: Vec<f32>,
    pub width: i32,
    pub height: i32,
    pub nx_exp: i32,
    pub ny_exp: i32,
}

#[derive(Debug, Clone)]
pub struct VisionPrefillData {
    pub raw_images: Vec<PreprocessedImage>,
    /// Populated on the GPU scheduler thread via `encode_image_rgb` before chunk 0.
    pub vis_embd: Vec<f32>,
    pub encoded: bool,
    pub ext_row_ids: Vec<i32>,
    pub pos_thw_flat: Vec<i32>,
    pub rope_delta: i32,
}

#[derive(Debug, Clone)]
pub struct VisionConfig {
    pub patch: i32,
    pub merge: i32,
    pub proj_dim: i32,
    pub img_size: i32,
    pub is_pixtral: bool,
    pub mean: [f32; 3],
    pub std: [f32; 3],
    pub min_pixels: usize,
    pub max_pixels: usize,
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            patch: 16,
            merge: 2,
            proj_dim: 2048,
            img_size: 768,
            is_pixtral: false,
            mean: [0.5, 0.5, 0.5],
            std: [0.5, 0.5, 0.5],
            min_pixels: 8192,
            max_pixels: 1_048_576,
        }
    }
}

fn round_by_factor(n: f64, factor: i32) -> i32 {
    let f = factor.max(1) as f64;
    ((n / f).round() as i32).max(1) * factor.max(1)
}

fn ceil_by_factor(n: f64, factor: i32) -> i32 {
    let f = factor.max(1) as f64;
    ((n / f).ceil() as i32).max(1) * factor.max(1)
}

fn floor_by_factor(n: f64, factor: i32) -> i32 {
    let f = factor.max(1) as f64;
    ((n / f).floor() as i32).max(1) * factor.max(1)
}

/// Exact Qwen2.5-VL / Qwen4-VL smart-resize to multiples of `factor = patch * merge`.
pub fn smart_resize(
    height: u32,
    width: u32,
    factor: i32,
    min_pixels: usize,
    max_pixels: usize,
) -> (i32, i32) {
    let f = factor.max(1);
    let mut h = (height as i32).max(f);
    let mut w = (width as i32).max(f);
    let mut h_bar = round_by_factor(h as f64, f);
    let mut w_bar = round_by_factor(w as f64, f);
    if (h_bar as usize) * (w_bar as usize) > max_pixels {
        let beta = (((h as f64) * (w as f64)) / (max_pixels as f64)).sqrt();
        h_bar = floor_by_factor((h as f64) / beta, f).max(f);
        w_bar = floor_by_factor((w as f64) / beta, f).max(f);
    } else if (h_bar as usize) * (w_bar as usize) < min_pixels {
        let beta = ((min_pixels as f64) / ((h as f64) * (w as f64))).sqrt();
        h_bar = ceil_by_factor((h as f64) * beta, f).max(f);
        w_bar = ceil_by_factor((w as f64) * beta, f).max(f);
    }
    h = h_bar.max(f);
    w = w_bar.max(f);
    (h, w)
}

fn decode_image_bytes(part: &Value) -> Result<Vec<u8>, String> {
    let raw_str = if let Some(s) = part.as_str() {
        s.trim()
    } else if let Some(obj) = part.as_object() {
        if let Some(iu) = obj.get("image_url") {
            if let Some(s) = iu.as_str() {
                s.trim()
            } else if let Some(u) = iu.get("url").and_then(Value::as_str) {
                u.trim()
            } else {
                return Err("image_url object missing `url` string".into());
            }
        } else if let Some(b64) = obj.get("image_base64").and_then(Value::as_str) {
            b64.trim()
        } else if let Some(img) = obj.get("image").and_then(Value::as_str) {
            img.trim()
        } else {
            return Err("image content part missing image_url/image_base64/image".into());
        }
    } else {
        return Err("unsupported image content part".into());
    };

    if raw_str.is_empty() {
        return Err("empty image_url".into());
    }

    let b64_payload = if let Some(rest) = raw_str.strip_prefix("data:") {
        let comma = rest
            .find(',')
            .ok_or_else(|| "invalid data: URI in image_url".to_string())?;
        &rest[comma + 1..]
    } else if raw_str.starts_with("http://") || raw_str.starts_with("https://") {
        return Err(
            "remote HTTP(S) image_url fetch is disabled in Plane-1 awzeal-d; pass a data:image/...;base64,... URI"
                .into(),
        );
    } else {
        raw_str
    };

    let clean: String = b64_payload
        .chars()
        .filter(|c| !c.is_ascii_whitespace())
        .collect();
    base64::engine::general_purpose::STANDARD
        .decode(&clean)
        .or_else(|_| base64::engine::general_purpose::URL_SAFE.decode(&clean))
        .map_err(|e| format!("invalid base64 image data: {e}"))
}

/// Gaze-foveated crop specification (`nx`, `ny` normalized in `[0, 1]`).
#[derive(Debug, Clone, Copy)]
pub struct FoveaSpec {
    pub nx: f32,
    pub ny: f32,
    pub crop_fraction: f32,
}

impl FoveaSpec {
    pub fn new(nx: f32, ny: f32) -> Self {
        Self {
            nx: nx.clamp(0.0, 1.0),
            ny: ny.clamp(0.0, 1.0),
            crop_fraction: 0.38,
        }
    }
}

fn preprocess_rgb(
    rgb: &image::RgbImage,
    cfg: &VisionConfig,
    respect_img_size: bool,
) -> PreprocessedImage {
    let factor = (cfg.patch * cfg.merge).max(1);
    let (mut h_bar, mut w_bar) = smart_resize(
        rgb.height(),
        rgb.width(),
        factor,
        cfg.min_pixels,
        cfg.max_pixels,
    );
    if (cfg.is_pixtral || respect_img_size) && cfg.img_size > 0 {
        let max_side = floor_by_factor(cfg.img_size as f64, factor).max(factor);
        if h_bar > max_side || w_bar > max_side {
            let scale = (h_bar.max(w_bar) as f64) / (max_side as f64);
            h_bar = floor_by_factor((h_bar as f64) / scale, factor).max(factor);
            w_bar = floor_by_factor((w_bar as f64) / scale, factor).max(factor);
        }
    }
    let resized_owned;
    let raw: &[u8] = if rgb.width() != w_bar as u32 || rgb.height() != h_bar as u32 {
        resized_owned =
            image::imageops::resize(rgb, w_bar as u32, h_bar as u32, FilterType::CatmullRom);
        resized_owned.as_raw()
    } else {
        rgb.as_raw()
    };
    let w = w_bar as usize;
    let h = h_bar as usize;
    let total_px = w * h;
    let mut chw = vec![0.0f32; 3 * total_px];
    let inv255 = 1.0f32 / 255.0f32;
    for idx in 0..total_px {
        let r = raw[idx * 3] as f32 * inv255;
        let g = raw[idx * 3 + 1] as f32 * inv255;
        let b = raw[idx * 3 + 2] as f32 * inv255;
        chw[idx] = (r - cfg.mean[0]) / cfg.std[0];
        chw[total_px + idx] = (g - cfg.mean[1]) / cfg.std[1];
        chw[2 * total_px + idx] = (b - cfg.mean[2]) / cfg.std[2];
    }
    PreprocessedImage {
        chw,
        width: w_bar,
        height: h_bar,
        nx_exp: w_bar / factor,
        ny_exp: h_bar / factor,
    }
}

#[allow(dead_code)]
fn preprocess_image(
    raw_bytes: &[u8],
    cfg: &VisionConfig,
    respect_img_size: bool,
) -> Result<PreprocessedImage, String> {
    let mut tiles = preprocess_image_tiles(raw_bytes, cfg, respect_img_size, None)?;
    Ok(tiles.remove(0))
}

pub fn preprocess_image_tiles(
    raw_bytes: &[u8],
    cfg: &VisionConfig,
    respect_img_size: bool,
    fovea: Option<FoveaSpec>,
) -> Result<Vec<PreprocessedImage>, String> {
    let img = image::load_from_memory(raw_bytes)
        .map_err(|e| format!("failed to decode image bytes: {e}"))?;
    let rgb = img.to_rgb8();
    if let Some(spec) = fovea {
        if rgb.width() >= 800 && rgb.height() >= 500 {
            let mut global_cfg = cfg.clone();
            global_cfg.max_pixels = global_cfg.max_pixels.min(327_680);
            let global_tile = preprocess_rgb(&rgb, &global_cfg, respect_img_size);

            let frac = spec.crop_fraction.clamp(0.20, 0.70);
            let cw = ((rgb.width() as f32 * frac).round() as u32)
                .clamp(384u32.min(rgb.width()), rgb.width());
            let ch = ((rgb.height() as f32 * frac).round() as u32)
                .clamp(256u32.min(rgb.height()), rgb.height());
            let cx = (spec.nx.clamp(0.0, 1.0) * rgb.width() as f32).round() as i64;
            let cy = (spec.ny.clamp(0.0, 1.0) * rgb.height() as f32).round() as i64;
            let x0 = (cx - (cw as i64) / 2).clamp(0, (rgb.width() - cw) as i64) as u32;
            let y0 = (cy - (ch as i64) / 2).clamp(0, (rgb.height() - ch) as i64) as u32;
            let crop = image::imageops::crop_imm(&rgb, x0, y0, cw, ch).to_image();
            let fovea_tile = preprocess_rgb(&crop, cfg, respect_img_size);
            return Ok(vec![global_tile, fovea_tile]);
        }
    }
    Ok(vec![preprocess_rgb(&rgb, cfg, respect_img_size)])
}

/// Build multimodal prompt token IDs, preprocessed CHW images, `ext_row_ids`,
/// 3D IM-RoPE `pos_thw_flat`, and `rope_delta` off the GPU thread.
pub fn prepare_multimodal_request(
    messages: &[Value],
    tokenizer: &dyn PromptTokenizer,
    enable_thinking: bool,
    tools: Option<&[Value]>,
    max_ctx: usize,
    cfg: &VisionConfig,
) -> Result<(Vec<i32>, VisionPrefillData), String> {
    let (ids, vis, _aud) = prepare_multimodal_request_with_audio(
        messages,
        tokenizer,
        enable_thinking,
        tools,
        max_ctx,
        cfg,
        None,
    )
    .map_err(|e| e.to_string())?;
    Ok((ids, vis))
}

/// Build multimodal prompt token IDs, preprocessed CHW images, `RawAudioClip` log-mels,
/// unified `ext_row_ids` (`[vis_embd; aud_embd]`), 3D IM-RoPE `pos_thw_flat`, and `rope_delta`
/// off the GPU thread. Supports Qwen4-VL, DeepSeek4, and Mistral-3 Tekken (Pixtral + Audio).
pub fn prepare_multimodal_request_with_audio(
    messages: &[Value],
    tokenizer: &dyn PromptTokenizer,
    enable_thinking: bool,
    tools: Option<&[Value]>,
    max_ctx: usize,
    cfg: &VisionConfig,
    audio_cfg: Option<&AudioConfig>,
) -> Result<(Vec<i32>, VisionPrefillData, Option<AudioPrefillData>), MultimodalError> {
    prepare_multimodal_request_with_audio_and_fovea(
        messages,
        tokenizer,
        enable_thinking,
        tools,
        max_ctx,
        cfg,
        audio_cfg,
        None,
    )
}

pub fn prepare_multimodal_request_with_audio_and_fovea(
    messages: &[Value],
    tokenizer: &dyn PromptTokenizer,
    enable_thinking: bool,
    tools: Option<&[Value]>,
    max_ctx: usize,
    cfg: &VisionConfig,
    audio_cfg: Option<&AudioConfig>,
    fovea: Option<FoveaSpec>,
) -> Result<(Vec<i32>, VisionPrefillData, Option<AudioPrefillData>), MultimodalError> {
    let sys_tool_block = if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
        let tool_lines = tool_list
            .iter()
            .map(|t| serde_json::to_string(t).unwrap_or_default())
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

    let mut prompt_ids: Vec<i32> = Vec::new();
    let mut ext_row_ids: Vec<i32> = Vec::new();
    let mut pos_thw_flat: Vec<i32> = Vec::new();
    let mut raw_images: Vec<PreprocessedImage> = Vec::new();
    let mut raw_audio: Vec<RawAudioClip> = Vec::new();
    let mut logical_pos: i32 = 0;
    let mut vis_row_cursor: i32 = 0;
    let mut aud_row_cursor: i32 = 0;

    let is_mistral3 =
        tokenizer.token_to_id("[INST]").is_some() && tokenizer.token_to_id("[IMG]").is_some();
    let is_deepseek = !is_mistral3
        && (tokenizer.token_to_id("<｜begin▁of▁sentence｜>").is_some()
            || tokenizer.token_to_id("<｜User｜>").is_some());

    let append_ids = |ids: &[i32],
                      prompt_ids: &mut Vec<i32>,
                      ext_row_ids: &mut Vec<i32>,
                      pos_thw_flat: &mut Vec<i32>,
                      logical_pos: &mut i32| {
        for &tid in ids {
            let p = *logical_pos;
            prompt_ids.push(tid);
            ext_row_ids.push(-1);
            pos_thw_flat.extend_from_slice(&[p, p, p]);
            *logical_pos += 1;
        }
    };

    let append_text = |text: &str,
                       prompt_ids: &mut Vec<i32>,
                       ext_row_ids: &mut Vec<i32>,
                       pos_thw_flat: &mut Vec<i32>,
                       logical_pos: &mut i32| {
        if !text.is_empty() {
            let ids = tokenizer.encode(text);
            append_ids(&ids, prompt_ids, ext_row_ids, pos_thw_flat, logical_pos);
        }
    };

    if is_mistral3 {
        let bos_id = tokenizer.token_to_id("<s>").unwrap_or(MISTRAL3_BOS_ID);
        let eos_id = tokenizer.token_to_id("</s>").unwrap_or(MISTRAL3_EOS_ID);
        let inst_start_id = tokenizer.token_to_id("[INST]").unwrap_or(MISTRAL3_INST_START_ID);
        let inst_end_id = tokenizer.token_to_id("[/INST]").unwrap_or(MISTRAL3_INST_END_ID);
        let sys_start_id = tokenizer
            .token_to_id("[SYSTEM_PROMPT]")
            .unwrap_or(MISTRAL3_SYS_START_ID);
        let sys_end_id = tokenizer
            .token_to_id("[/SYSTEM_PROMPT]")
            .unwrap_or(MISTRAL3_SYS_END_ID);
        let img_tok_id = tokenizer.token_to_id("[IMG]").unwrap_or(MISTRAL3_IMG_ID);
        let img_break_id = tokenizer
            .token_to_id("[IMG_BREAK]")
            .unwrap_or(MISTRAL3_IMG_BREAK_ID);
        let img_end_id = tokenizer
            .token_to_id("[IMG_END]")
            .unwrap_or(MISTRAL3_IMG_END_ID);
        let audio_tok_id = tokenizer
            .token_to_id("[AUDIO]")
            .unwrap_or(MISTRAL3_AUDIO_ID);
        let begin_audio_id = tokenizer
            .token_to_id("[BEGIN_AUDIO]")
            .unwrap_or(MISTRAL3_BEGIN_AUDIO_ID);

        append_ids(
            &[bos_id],
            &mut prompt_ids,
            &mut ext_row_ids,
            &mut pos_thw_flat,
            &mut logical_pos,
        );

        let mut sys_chunks: Vec<String> = Vec::new();
        for m in messages {
            if m.get("role")
                .and_then(Value::as_str)
                .map(|r| r.trim().eq_ignore_ascii_case("system"))
                .unwrap_or(false)
            {
                let s = extract_plain_text(m.get("content"));
                if !s.is_empty() {
                    sys_chunks.push(s);
                }
            }
        }
        if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
            if let Ok(tj) = serde_json::to_string(tool_list) {
                sys_chunks.push(format!("Available tools (JSON schema):\n{tj}"));
            }
        }
        if !sys_chunks.is_empty() {
            append_ids(
                &[sys_start_id],
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
            append_text(
                &sys_chunks.join("\n\n"),
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
            append_ids(
                &[sys_end_id],
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
        }

        for msg in messages {
            let role = msg
                .get("role")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|r| !r.is_empty())
                .unwrap_or("user");
            let content = msg.get("content");

            if let Some(parts) = content.and_then(Value::as_array) {
                for part in parts {
                    if let Some(po) = part.as_object() {
                        let pt = po
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_ascii_lowercase();
                        if po.contains_key("video_url")
                            || matches!(pt.as_str(), "video_url" | "video" | "input_video")
                        {
                            return Err(MultimodalError::InvalidInput(
                                "Video input (`video_url`) is not supported; pass image frames via `image_url`."
                                    .into(),
                            ));
                        }
                    }
                }
            }

            if role.eq_ignore_ascii_case("system") {
                continue;
            }

            if role.eq_ignore_ascii_case("tool") {
                let txt = extract_plain_text(content);
                append_ids(
                    &[inst_start_id],
                    &mut prompt_ids,
                    &mut ext_row_ids,
                    &mut pos_thw_flat,
                    &mut logical_pos,
                );
                append_text(
                    &format!("<tool_response>\n{txt}\n</tool_response>"),
                    &mut prompt_ids,
                    &mut ext_row_ids,
                    &mut pos_thw_flat,
                    &mut logical_pos,
                );
                append_ids(
                    &[inst_end_id],
                    &mut prompt_ids,
                    &mut ext_row_ids,
                    &mut pos_thw_flat,
                    &mut logical_pos,
                );
                continue;
            }

            if role.eq_ignore_ascii_case("assistant") {
                let mut txt = extract_plain_text(content);
                if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                    let mut blocks = Vec::new();
                    for tc in tcs {
                        if let Some(fn_obj) = tc.get("function").and_then(Value::as_object) {
                            let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
                            let args_val = match fn_obj.get("arguments") {
                                Some(Value::String(s)) => serde_json::from_str::<Value>(s)
                                    .unwrap_or_else(|_| Value::String(s.clone())),
                                Some(v) => v.clone(),
                                None => Value::Object(Default::default()),
                            };
                            blocks.push(format!(
                                "<tool_call>\n{}\n</tool_call>",
                                serde_json::json!({"name": name, "arguments": args_val})
                            ));
                        }
                    }
                    if !blocks.is_empty() {
                        let joined = blocks.join("\n");
                        txt = if txt.trim().is_empty() {
                            joined
                        } else {
                            format!("{txt}\n{joined}").trim().to_string()
                        };
                    }
                }
                append_text(
                    &txt,
                    &mut prompt_ids,
                    &mut ext_row_ids,
                    &mut pos_thw_flat,
                    &mut logical_pos,
                );
                append_ids(
                    &[eos_id],
                    &mut prompt_ids,
                    &mut ext_row_ids,
                    &mut pos_thw_flat,
                    &mut logical_pos,
                );
                continue;
            }

            // User turn wrapped in [INST] ... [/INST]
            append_ids(
                &[inst_start_id],
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );

            if let Some(imgs) = msg.get("images").and_then(Value::as_array) {
                for im in imgs {
                    push_mistral3_image_part(
                        im,
                        cfg,
                        fovea,
                        max_ctx,
                        img_tok_id,
                        img_break_id,
                        img_end_id,
                        &mut prompt_ids,
                        &mut ext_row_ids,
                        &mut pos_thw_flat,
                        &mut raw_images,
                        &mut logical_pos,
                        &mut vis_row_cursor,
                    )?;
                }
            }

            if let Some(parts) = content.and_then(Value::as_array) {
                for part in parts {
                    if let Some(s) = part.as_str() {
                        append_text(
                            s,
                            &mut prompt_ids,
                            &mut ext_row_ids,
                            &mut pos_thw_flat,
                            &mut logical_pos,
                        );
                    } else if let Some(po) = part.as_object() {
                        let pt = po
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_ascii_lowercase();
                        if matches!(pt.as_str(), "image_url" | "image" | "input_image")
                            || po.contains_key("image_url")
                            || po.contains_key("image_base64")
                            || po.contains_key("image")
                        {
                            push_mistral3_image_part(
                                part,
                                cfg,
                                fovea,
                                max_ctx,
                                img_tok_id,
                                img_break_id,
                                img_end_id,
                                &mut prompt_ids,
                                &mut ext_row_ids,
                                &mut pos_thw_flat,
                                &mut raw_images,
                                &mut logical_pos,
                                &mut vis_row_cursor,
                            )?;
                        } else if matches!(pt.as_str(), "input_audio" | "audio")
                            || po.contains_key("input_audio")
                            || po.contains_key("audio")
                        {
                            let acfg = audio_cfg.ok_or_else(|| {
                                MultimodalError::InvalidAudioInput(
                                    "audio input provided without AudioConfig".into(),
                                )
                            })?;
                            let clip = decode_input_audio_part(part, acfg)
                                .map_err(MultimodalError::InvalidAudioInput)?;
                            let n_aud = clip.n_toks_exp;
                            if prompt_ids.len() + 1 + n_aud + 16 >= max_ctx {
                                return Err(MultimodalError::ContextLengthExceeded(format!(
                                    "Multimodal prompt ({} tokens) exceeds max_ctx ({max_ctx})",
                                    prompt_ids.len() + 1 + n_aud
                                )));
                            }
                            append_ids(
                                &[begin_audio_id],
                                &mut prompt_ids,
                                &mut ext_row_ids,
                                &mut pos_thw_flat,
                                &mut logical_pos,
                            );
                            for _ in 0..n_aud {
                                let p = logical_pos;
                                prompt_ids.push(audio_tok_id);
                                ext_row_ids.push(-(aud_row_cursor + 2));
                                aud_row_cursor += 1;
                                pos_thw_flat.extend_from_slice(&[p, p, p]);
                                logical_pos += 1;
                            }
                            raw_audio.push(clip);
                        } else if let Some(t) = po.get("text").and_then(Value::as_str) {
                            append_text(
                                t,
                                &mut prompt_ids,
                                &mut ext_row_ids,
                                &mut pos_thw_flat,
                                &mut logical_pos,
                            );
                        }
                    }
                }
            } else {
                append_text(
                    &extract_plain_text(content),
                    &mut prompt_ids,
                    &mut ext_row_ids,
                    &mut pos_thw_flat,
                    &mut logical_pos,
                );
            }

            append_ids(
                &[inst_end_id],
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
        }

        if prompt_ids.len() + 8 >= max_ctx {
            return Err(MultimodalError::ContextLengthExceeded(format!(
                "Multimodal prompt ({} tokens) exceeds max_ctx ({max_ctx})",
                prompt_ids.len()
            )));
        }

        for r in &mut ext_row_ids {
            if *r <= -2 {
                *r = vis_row_cursor + ((-*r) - 2);
            }
        }

        let rope_delta = (prompt_ids.len() as i32) - logical_pos;
        let aud_opt = if raw_audio.is_empty() {
            None
        } else {
            Some(AudioPrefillData {
                raw_clips: raw_audio,
                aud_embd: Vec::new(),
                encoded: false,
            })
        };
        return Ok((
            prompt_ids,
            VisionPrefillData {
                raw_images,
                vis_embd: Vec::new(),
                encoded: false,
                ext_row_ids,
                pos_thw_flat,
                rope_delta,
            },
            aud_opt,
        ));
    }

    let audio_pad_id: i32 = tokenizer
        .token_to_id("<|audio_pad|>")
        .or_else(|| tokenizer.token_to_id("<|image_pad|>"))
        .unwrap_or(if is_deepseek { 0 } else { DEFAULT_IMAGE_PAD_ID });
    let audio_start_id_opt = tokenizer.token_to_id("<|audio_start|>").or_else(|| {
        let enc = tokenizer.encode("<|audio_start|>");
        (enc.len() == 1).then_some(enc[0])
    });
    let audio_end_id_opt = tokenizer.token_to_id("<|audio_end|>").or_else(|| {
        let enc = tokenizer.encode("<|audio_end|>");
        (enc.len() == 1).then_some(enc[0])
    });
    let vision_start_id = tokenizer
        .token_to_id("<|vision_start|>")
        .unwrap_or(if is_deepseek { 0 } else { DEFAULT_VISION_START_ID });
    let vision_end_id = tokenizer
        .token_to_id("<|vision_end|>")
        .unwrap_or(if is_deepseek { 0 } else { DEFAULT_VISION_END_ID });
    let image_pad_id = tokenizer
        .token_to_id("<|image_pad|>")
        .unwrap_or(if is_deepseek { 0 } else { DEFAULT_IMAGE_PAD_ID });

    let has_first_system = messages
        .first()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        .map(|r| r.trim() == "system")
        .unwrap_or(false);
    let mut injected_tools = false;
    if is_deepseek {
        append_text(
            "<｜begin▁of▁sentence｜>",
            &mut prompt_ids,
            &mut ext_row_ids,
            &mut pos_thw_flat,
            &mut logical_pos,
        );
        let mut sys_chunks: Vec<String> = Vec::new();
        for m in messages {
            if m.get("role")
                .and_then(Value::as_str)
                .map(|r| r.trim().eq_ignore_ascii_case("system"))
                .unwrap_or(false)
            {
                let s = extract_plain_text(m.get("content"));
                if !s.is_empty() {
                    sys_chunks.push(s);
                }
            }
        }
        if let Some(tool_list) = tools.filter(|t| !t.is_empty()) {
            if let Ok(tj) = serde_json::to_string(tool_list) {
                sys_chunks.push(format!("Available tools (JSON schema):\n{tj}"));
            }
        }
        if !sys_chunks.is_empty() {
            append_text(
                &format!("{}\n\n", sys_chunks.join("\n\n")),
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
        }
        injected_tools = true;
    } else if !sys_tool_block.is_empty() && !has_first_system {
        append_text(
            &format!("<|im_start|>system\nYou are a helpful assistant.{sys_tool_block}<|im_end|>\n"),
            &mut prompt_ids,
            &mut ext_row_ids,
            &mut pos_thw_flat,
            &mut logical_pos,
        );
        injected_tools = true;
    }

    for msg in messages {
        let role = msg
            .get("role")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|r| !r.is_empty())
            .unwrap_or("user");
        let content = msg.get("content");

        if let Some(parts) = content.and_then(Value::as_array) {
            for part in parts {
                if let Some(po) = part.as_object() {
                    let pt = po
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase();
                    if po.contains_key("video_url")
                        || matches!(pt.as_str(), "video_url" | "video" | "input_video")
                    {
                        return Err(MultimodalError::InvalidInput(
                            "Video input (`video_url`) is not supported on awzeal-qwen4-v2; pass image frames via `image_url`."
                                .into(),
                        ));
                    }
                }
            }
        }

        if is_deepseek && role.eq_ignore_ascii_case("system") {
            continue;
        }

        if role == "tool" {
            let txt = extract_plain_text(content);
            let formatted = if is_deepseek {
                format!("<｜User｜><tool_response>\n{txt}\n</tool_response>")
            } else {
                format!("<|im_start|>user\n<tool_response>\n{txt}\n</tool_response><|im_end|>\n")
            };
            append_text(
                &formatted,
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
            continue;
        }

        if role == "assistant" {
            let mut txt = extract_plain_text(content);
            if let Some(tcs) = msg.get("tool_calls").and_then(Value::as_array) {
                let mut blocks = Vec::new();
                for tc in tcs {
                    if let Some(fn_obj) = tc.get("function").and_then(Value::as_object) {
                        let name = fn_obj.get("name").and_then(Value::as_str).unwrap_or("");
                        let args_val = match fn_obj.get("arguments") {
                            Some(Value::String(s)) => {
                                serde_json::from_str::<Value>(s).unwrap_or_else(|_| Value::String(s.clone()))
                            }
                            Some(v) => v.clone(),
                            None => Value::Object(Default::default()),
                        };
                        blocks.push(format!(
                            "<tool_call>\n{}\n</tool_call>",
                            serde_json::json!({"name": name, "arguments": args_val})
                        ));
                    }
                }
                if !blocks.is_empty() {
                    let joined = blocks.join("\n");
                    txt = if txt.trim().is_empty() {
                        joined
                    } else {
                        format!("{txt}\n{joined}").trim().to_string()
                    };
                }
            }
            if let Some(rc) = msg
                .get("reasoning_content")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let trimmed = txt.trim_start();
                let already_has_think = trimmed.len() >= 7
                    && trimmed.as_bytes()[..7].eq_ignore_ascii_case(b"<think>");
                if !already_has_think {
                    if txt.trim().is_empty() {
                        txt = format!("<think>\n{rc}\n</think>");
                    } else {
                        let body = txt.trim_start_matches(['\r', '\n']);
                        txt = format!("<think>\n{rc}\n</think>\n{body}");
                    }
                }
            }
            let formatted = if is_deepseek {
                format!("<｜Assistant｜>{txt}<｜end▁of▁sentence｜>")
            } else {
                format!("<|im_start|>assistant\n{txt}<|im_end|>\n")
            };
            append_text(
                &formatted,
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
            continue;
        }

        if is_deepseek {
            append_text(
                "<｜User｜>",
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
        } else {
            append_text(
                &format!("<|im_start|>{role}\n"),
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
        }

        if let Some(imgs) = msg.get("images").and_then(Value::as_array) {
            for im in imgs {
                push_image_part(
                    im,
                    cfg,
                    fovea,
                    max_ctx,
                    vision_start_id,
                    image_pad_id,
                    vision_end_id,
                    &mut prompt_ids,
                    &mut ext_row_ids,
                    &mut pos_thw_flat,
                    &mut raw_images,
                    &mut logical_pos,
                    &mut vis_row_cursor,
                )?;
            }
        }

        if let Some(parts) = content.and_then(Value::as_array) {
            for part in parts {
                if let Some(s) = part.as_str() {
                    append_text(s, &mut prompt_ids, &mut ext_row_ids, &mut pos_thw_flat, &mut logical_pos);
                } else if let Some(po) = part.as_object() {
                    let pt = po
                        .get("type")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_ascii_lowercase();
                    if matches!(pt.as_str(), "image_url" | "image" | "input_image")
                        || po.contains_key("image_url")
                        || po.contains_key("image_base64")
                        || po.contains_key("image")
                    {
                        push_image_part(
                            part,
                            cfg,
                            fovea,
                            max_ctx,
                            vision_start_id,
                            image_pad_id,
                            vision_end_id,
                            &mut prompt_ids,
                            &mut ext_row_ids,
                            &mut pos_thw_flat,
                            &mut raw_images,
                            &mut logical_pos,
                            &mut vis_row_cursor,
                        )?;
                    } else if matches!(pt.as_str(), "input_audio" | "audio")
                        || po.contains_key("input_audio")
                        || po.contains_key("audio")
                    {
                        let acfg = audio_cfg.ok_or_else(|| {
                            MultimodalError::InvalidAudioInput(
                                "audio input provided without AudioConfig".into(),
                            )
                        })?;
                        let clip = decode_input_audio_part(part, acfg)
                            .map_err(MultimodalError::InvalidAudioInput)?;
                        let n_aud = clip.n_toks_exp;
                        if prompt_ids.len() + n_aud + 16 >= max_ctx {
                            return Err(MultimodalError::ContextLengthExceeded(format!(
                                "Multimodal prompt ({} tokens) exceeds max_ctx ({max_ctx})",
                                prompt_ids.len() + n_aud
                            )));
                        }
                        if let Some(sid) = audio_start_id_opt {
                            append_ids(
                                &[sid],
                                &mut prompt_ids,
                                &mut ext_row_ids,
                                &mut pos_thw_flat,
                                &mut logical_pos,
                            );
                        }
                        for _ in 0..n_aud {
                            let p = logical_pos;
                            prompt_ids.push(audio_pad_id);
                            // Temporary negative sentinel remapped after loop once total vis tokens is known
                            ext_row_ids.push(-(aud_row_cursor + 2));
                            aud_row_cursor += 1;
                            pos_thw_flat.extend_from_slice(&[p, p, p]);
                            logical_pos += 1;
                        }
                        if let Some(eid) = audio_end_id_opt {
                            append_ids(
                                &[eid],
                                &mut prompt_ids,
                                &mut ext_row_ids,
                                &mut pos_thw_flat,
                                &mut logical_pos,
                            );
                        }
                        raw_audio.push(clip);
                    } else if let Some(t) = po.get("text").and_then(Value::as_str) {
                        append_text(t, &mut prompt_ids, &mut ext_row_ids, &mut pos_thw_flat, &mut logical_pos);
                    }
                }
            }
            if !is_deepseek && role == "system" && !sys_tool_block.is_empty() && !injected_tools {
                append_text(
                    &sys_tool_block,
                    &mut prompt_ids,
                    &mut ext_row_ids,
                    &mut pos_thw_flat,
                    &mut logical_pos,
                );
                injected_tools = true;
            }
        } else {
            let mut txt = extract_plain_text(content);
            if !is_deepseek && role == "system" && !sys_tool_block.is_empty() && !injected_tools {
                txt.push_str(&sys_tool_block);
                injected_tools = true;
            }
            append_text(&txt, &mut prompt_ids, &mut ext_row_ids, &mut pos_thw_flat, &mut logical_pos);
        }

        if !is_deepseek {
            append_text(
                "<|im_end|>\n",
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
        }
    }

    if is_deepseek {
        let tail = if enable_thinking {
            "<｜Assistant｜><think>\n"
        } else {
            "<｜Assistant｜><think>\n</think>"
        };
        append_text(
            tail,
            &mut prompt_ids,
            &mut ext_row_ids,
            &mut pos_thw_flat,
            &mut logical_pos,
        );
    } else if enable_thinking {
        append_text(
            "<|im_start|>assistant\n<think>\n",
            &mut prompt_ids,
            &mut ext_row_ids,
            &mut pos_thw_flat,
            &mut logical_pos,
        );
    } else {
        append_text(
            "<|im_start|>assistant\n<think>\n\n</think>\n\n",
            &mut prompt_ids,
            &mut ext_row_ids,
            &mut pos_thw_flat,
            &mut logical_pos,
        );
    }

    if prompt_ids.len() + 8 >= max_ctx {
        return Err(MultimodalError::ContextLengthExceeded(format!(
            "Multimodal prompt ({} tokens) exceeds max_ctx ({max_ctx})",
            prompt_ids.len()
        )));
    }

    // Remap audio row sentinels (<= -2) cleanly right after all vision rows [vis_embd; aud_embd].
    for r in &mut ext_row_ids {
        if *r <= -2 {
            *r = vis_row_cursor + ((-*r) - 2);
        }
    }

    let rope_delta = (prompt_ids.len() as i32) - logical_pos;
    let aud_opt = if raw_audio.is_empty() {
        None
    } else {
        Some(AudioPrefillData {
            raw_clips: raw_audio,
            aud_embd: Vec::new(),
            encoded: false,
        })
    };
    Ok((
        prompt_ids,
        VisionPrefillData {
            raw_images,
            vis_embd: Vec::new(),
            encoded: false,
            ext_row_ids,
            pos_thw_flat,
            rope_delta,
        },
        aud_opt,
    ))
}

#[allow(clippy::too_many_arguments)]
fn push_mistral3_image_part(
    part: &Value,
    cfg: &VisionConfig,
    fovea: Option<FoveaSpec>,
    max_ctx: usize,
    img_tok_id: i32,
    img_break_id: i32,
    img_end_id: i32,
    prompt_ids: &mut Vec<i32>,
    ext_row_ids: &mut Vec<i32>,
    pos_thw_flat: &mut Vec<i32>,
    raw_images: &mut Vec<PreprocessedImage>,
    logical_pos: &mut i32,
    vis_row_cursor: &mut i32,
) -> Result<(), MultimodalError> {
    let raw = decode_image_bytes(part).map_err(MultimodalError::InvalidInput)?;
    let tiles = preprocess_image_tiles(&raw, cfg, true, fovea).map_err(MultimodalError::InvalidInput)?;
    for pre in tiles {
        let total_toks = ((pre.nx_exp + 1) * pre.ny_exp) as usize;
        if prompt_ids.len() + total_toks + 16 >= max_ctx {
            return Err(MultimodalError::ContextLengthExceeded(format!(
                "Multimodal prompt ({} tokens) exceeds max_ctx ({max_ctx})",
                prompt_ids.len() + total_toks
            )));
        }
        for r in 0..pre.ny_exp {
            for _ in 0..pre.nx_exp {
                let p = *logical_pos;
                prompt_ids.push(img_tok_id);
                ext_row_ids.push(*vis_row_cursor);
                *vis_row_cursor += 1;
                pos_thw_flat.extend_from_slice(&[p, p, p]);
                *logical_pos += 1;
            }
            let p = *logical_pos;
            prompt_ids.push(if r + 1 < pre.ny_exp {
                img_break_id
            } else {
                img_end_id
            });
            ext_row_ids.push(-1);
            pos_thw_flat.extend_from_slice(&[p, p, p]);
            *logical_pos += 1;
        }
        raw_images.push(pre);
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn push_image_part(
    part: &Value,
    cfg: &VisionConfig,
    fovea: Option<FoveaSpec>,
    max_ctx: usize,
    vision_start_id: i32,
    image_pad_id: i32,
    vision_end_id: i32,
    prompt_ids: &mut Vec<i32>,
    ext_row_ids: &mut Vec<i32>,
    pos_thw_flat: &mut Vec<i32>,
    raw_images: &mut Vec<PreprocessedImage>,
    logical_pos: &mut i32,
    vis_row_cursor: &mut i32,
) -> Result<(), MultimodalError> {
    let raw = decode_image_bytes(part).map_err(MultimodalError::InvalidInput)?;
    let tiles = preprocess_image_tiles(&raw, cfg, false, fovea).map_err(MultimodalError::InvalidInput)?;
    for pre in tiles {
        let n_vis = (pre.nx_exp * pre.ny_exp) as usize;
        if prompt_ids.len() + n_vis + 16 >= max_ctx {
            return Err(MultimodalError::ContextLengthExceeded(format!(
                "Multimodal prompt ({} tokens) exceeds max_ctx ({max_ctx})",
                prompt_ids.len() + n_vis
            )));
        }
        let ps = *logical_pos;
        prompt_ids.push(vision_start_id);
        ext_row_ids.push(-1);
        pos_thw_flat.extend_from_slice(&[ps, ps, ps]);
        *logical_pos += 1;

        let p0 = *logical_pos;
        for yy in 0..pre.ny_exp {
            let hy = p0 + yy;
            for xx in 0..pre.nx_exp {
                prompt_ids.push(image_pad_id);
                ext_row_ids.push(*vis_row_cursor);
                *vis_row_cursor += 1;
                pos_thw_flat.extend_from_slice(&[p0, hy, p0 + xx]);
            }
        }
        *logical_pos += pre.nx_exp.max(pre.ny_exp);

        let pe = *logical_pos;
        prompt_ids.push(vision_end_id);
        ext_row_ids.push(-1);
        pos_thw_flat.extend_from_slice(&[pe, pe, pe]);
        *logical_pos += 1;

        raw_images.push(pre);
    }
    Ok(())
}

fn extract_plain_text(content: Option<&Value>) -> String {
    match content {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::collections::HashMap;
    use std::io::Cursor;

    struct MockDeepSeekTok {
        vocab: HashMap<String, i32>,
        stops: Vec<i32>,
    }

    impl MockDeepSeekTok {
        fn new() -> Self {
            let mut vocab = HashMap::new();
            for (i, s) in [
                "<｜begin▁of▁sentence｜>",
                "<｜end▁of▁sentence｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<|audio_start|>",
                "<|audio_pad|>",
                "<|audio_end|>",
                "<|vision_start|>",
                "<|image_pad|>",
                "<|vision_end|>",
            ]
            .iter()
            .enumerate()
            {
                vocab.insert((*s).to_string(), i as i32 + 500);
            }
            Self {
                vocab,
                stops: vec![501],
            }
        }
    }

    impl PromptTokenizer for MockDeepSeekTok {
        fn format_chat_messages(
            &self,
            _messages: &[Value],
            _enable_thinking: bool,
            _tools: Option<&[Value]>,
        ) -> Result<String, String> {
            Ok(String::new())
        }
        fn encode(&self, text: &str) -> Vec<i32> {
            if let Some(&id) = self.vocab.get(text) {
                return vec![id];
            }
            text.bytes().map(|b| b as i32 + 1).collect()
        }
        fn decode_token_inc(
            &self,
            _tok_id: i32,
            _dec: &mut zeal_ffi::tokenizer::IncrementalUtf8Decoder,
        ) -> String {
            String::new()
        }
        fn token_to_id(&self, token: &str) -> Option<i32> {
            self.vocab.get(token).copied()
        }
        fn eos_id(&self) -> i32 {
            501
        }
        fn stop_ids(&self) -> &[i32] {
            &self.stops
        }
    }

    struct MockMistral3Tok {
        vocab: HashMap<String, i32>,
        stops: Vec<i32>,
    }

    impl MockMistral3Tok {
        fn new() -> Self {
            let mut vocab = HashMap::new();
            vocab.insert("<s>".into(), 1);
            vocab.insert("</s>".into(), 2);
            vocab.insert("[INST]".into(), 3);
            vocab.insert("[/INST]".into(), 4);
            vocab.insert("[IMG]".into(), 10);
            vocab.insert("[IMG_BREAK]".into(), 12);
            vocab.insert("[IMG_END]".into(), 13);
            vocab.insert("[SYSTEM_PROMPT]".into(), 17);
            vocab.insert("[/SYSTEM_PROMPT]".into(), 18);
            vocab.insert("[AUDIO]".into(), 24);
            vocab.insert("[BEGIN_AUDIO]".into(), 25);
            Self {
                vocab,
                stops: vec![2],
            }
        }
    }

    impl PromptTokenizer for MockMistral3Tok {
        fn format_chat_messages(
            &self,
            _messages: &[Value],
            _enable_thinking: bool,
            _tools: Option<&[Value]>,
        ) -> Result<String, String> {
            Ok(String::new())
        }
        fn encode(&self, text: &str) -> Vec<i32> {
            if let Some(&id) = self.vocab.get(text) {
                return vec![id];
            }
            // Shift text byte IDs above special tokens [0..99] so assertions on exact Tekken IDs are unambiguous.
            text.bytes().map(|b| b as i32 + 1000).collect()
        }
        fn decode_token_inc(
            &self,
            _tok_id: i32,
            _dec: &mut zeal_ffi::tokenizer::IncrementalUtf8Decoder,
        ) -> String {
            String::new()
        }
        fn token_to_id(&self, token: &str) -> Option<i32> {
            self.vocab.get(token).copied()
        }
        fn eos_id(&self) -> i32 {
            2
        }
        fn stop_ids(&self) -> &[i32] {
            &self.stops
        }
    }

    fn make_png_data_uri(width: u32, height: u32) -> String {
        let img = image::RgbImage::from_pixel(width, height, image::Rgb([128, 64, 32]));
        let mut bytes = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut Cursor::new(&mut bytes), image::ImageFormat::Png)
            .expect("encode png");
        format!(
            "data:image/png;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(&bytes)
        )
    }

    fn make_wav_b64(n_samples_16k: usize) -> String {
        let sr = 16000u32;
        let pcm = vec![0u8; n_samples_16k * 2];
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36u32 + pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
        wav.extend_from_slice(&pcm);
        base64::engine::general_purpose::STANDARD.encode(&wav)
    }

    fn pixtral_cfg() -> VisionConfig {
        VisionConfig {
            patch: 14,
            merge: 2,
            proj_dim: 5120,
            img_size: 1540,
            is_pixtral: true,
            mean: [0.48145466, 0.4578275, 0.40821073],
            std: [0.26862954, 0.26130258, 0.27577711],
            min_pixels: 28 * 28,
            max_pixels: 1540 * 1540,
        }
    }

    #[test]
    fn deepseek_audio_prompt_uses_deepseek_chatml_and_distinct_audio_tokens() {
        let tok = MockDeepSeekTok::new();
        let b64 = make_wav_b64(1600); // 0.1s 16kHz PCM16
        let msgs = vec![json!({
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
                {"type": "text", "text": "hear"}
            ]
        })];
        let vcfg = VisionConfig::default();
        let acfg = AudioConfig::default();
        let (ids, vis, aud_opt) = prepare_multimodal_request_with_audio(
            &msgs,
            &tok,
            false,
            None,
            512,
            &vcfg,
            Some(&acfg),
        )
        .expect("prepare_multimodal_request_with_audio");

        let bos = tok.token_to_id("<｜begin▁of▁sentence｜>").unwrap();
        let a_start = tok.token_to_id("<|audio_start|>").unwrap();
        let a_pad = tok.token_to_id("<|audio_pad|>").unwrap();
        let a_end = tok.token_to_id("<|audio_end|>").unwrap();
        assert_eq!(ids[0], bos);
        assert!(ids.contains(&a_start));
        assert!(ids.contains(&a_pad));
        assert!(ids.contains(&a_end));
        assert!(aud_opt.is_some());
        assert_eq!(vis.ext_row_ids.len(), ids.len());
        let n_audio_pads = ids.iter().filter(|&&id| id == a_pad).count();
        assert!(n_audio_pads > 0);
        assert_eq!(
            vis.ext_row_ids.iter().filter(|&&r| r >= 0).count(),
            n_audio_pads
        );
    }

    #[test]
    fn mistral3_pixtral_image_layout_nx3_ny2_and_28_alignment() {
        let tok = MockMistral3Tok::new();
        let vcfg = pixtral_cfg();
        // 84x56 = (3*28) x (2*28) -> nx=3, ny=2 without any 32-alignment distortion
        let png_uri = make_png_data_uri(84, 56);
        let msgs = vec![
            json!({"role": "system", "content": "S"}),
            json!({
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": png_uri}},
                    {"type": "text", "text": "Hi"}
                ]
            }),
        ];
        let (ids, vis, aud_opt) = prepare_multimodal_request_with_audio(
            &msgs,
            &tok,
            true, // enable_thinking ignored on Mistral-3 (no ChatML/<think> tags)
            None,
            512,
            &vcfg,
            None,
        )
        .expect("mistral3 pixtral plan");

        assert!(aud_opt.is_none());
        assert_eq!(vis.raw_images.len(), 1);
        assert_eq!(vis.raw_images[0].width, 84);
        assert_eq!(vis.raw_images[0].height, 56);
        assert_eq!(vis.raw_images[0].nx_exp, 3);
        assert_eq!(vis.raw_images[0].ny_exp, 2);
        assert_eq!(vis.rope_delta, 0);

        // Expected exact sequence:
        // <s>(1) [SYSTEM_PROMPT](17) 'S'(1083) [/SYSTEM_PROMPT](18) [INST](3)
        // [IMG](10) [IMG](10) [IMG](10) [IMG_BREAK](12)
        // [IMG](10) [IMG](10) [IMG](10) [IMG_END](13)
        // 'H'(1072) 'i'(1105) [/INST](4)
        let expected_ids = vec![
            1, 17, 1083, 18, 3, 10, 10, 10, 12, 10, 10, 10, 13, 1072, 1105, 4,
        ];
        let expected_rows = vec![
            -1, -1, -1, -1, -1, 0, 1, 2, -1, 3, 4, 5, -1, -1, -1, -1,
        ];
        assert_eq!(ids, expected_ids);
        assert_eq!(vis.ext_row_ids, expected_rows);

        // Verify smart_resize + image_size=1540 clamping keeps 28-alignment (not 32)
        let tall_png = make_png_data_uri(2800, 1400);
        let pre = preprocess_image(&decode_image_bytes(&json!(tall_png)).unwrap(), &vcfg, true)
            .expect("preprocess tall");
        assert_eq!(pre.width % 28, 0);
        assert_eq!(pre.height % 28, 0);
        assert!(pre.width <= 1540 && pre.height <= 1540);
        assert_eq!(pre.width, 1540);
    }

    #[test]
    fn mistral3_audio_layout_begin_audio_and_audio_tokens() {
        let tok = MockMistral3Tok::new();
        let vcfg = pixtral_cfg();
        let acfg = AudioConfig {
            n_mels: 80,
            downsample: 4,
            d_out: 5120,
        };
        // 0.32s @ 16kHz = 5120 samples -> 32 mel frames -> 16 enc frames -> 4 audio tokens
        let wav_b64 = make_wav_b64(5120);
        let msgs = vec![json!({
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                {"type": "text", "text": "A"}
            ]
        })];
        let (ids, vis, aud_opt) = prepare_multimodal_request_with_audio(
            &msgs,
            &tok,
            false,
            None,
            512,
            &vcfg,
            Some(&acfg),
        )
        .expect("mistral3 audio plan");

        let aud = aud_opt.expect("audio data");
        assert_eq!(aud.raw_clips.len(), 1);
        assert_eq!(aud.raw_clips[0].n_toks_exp, 4);

        // <s>(1) [INST](3) [BEGIN_AUDIO](25) [AUDIO]*4(24) 'A'(1065) [/INST](4)
        assert_eq!(ids, vec![1, 3, 25, 24, 24, 24, 24, 1065, 4]);
        assert_eq!(vis.ext_row_ids, vec![-1, -1, -1, 0, 1, 2, 3, -1, -1]);
    }

    #[test]
    fn mistral3_combined_pixtral_image_and_audio_non_overlapping_vis_aud_rows() {
        let tok = MockMistral3Tok::new();
        let vcfg = pixtral_cfg();
        let acfg = AudioConfig {
            n_mels: 80,
            downsample: 4,
            d_out: 5120,
        };
        let png_uri = make_png_data_uri(84, 56); // nx=3, ny=2 -> 6 vision rows [0..6)
        let wav_b64 = make_wav_b64(5120); // 4 audio rows -> remapped to [6..10)

        // Test BOTH orders: audio-before-image AND image-before-audio must map vis=[0..6), aud=[6..10)!
        let msgs_aud_first = vec![json!({
            "role": "user",
            "content": [
                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                {"type": "image_url", "image_url": {"url": png_uri}},
            ]
        })];
        let (ids1, vis1, aud1) = prepare_multimodal_request_with_audio(
            &msgs_aud_first,
            &tok,
            false,
            None,
            512,
            &vcfg,
            Some(&acfg),
        )
        .expect("combined aud-first");
        assert!(aud1.is_some());
        assert_eq!(
            ids1,
            vec![1, 3, 25, 24, 24, 24, 24, 10, 10, 10, 12, 10, 10, 10, 13, 4]
        );
        assert_eq!(
            vis1.ext_row_ids,
            vec![-1, -1, -1, 6, 7, 8, 9, 0, 1, 2, -1, 3, 4, 5, -1, -1]
        );

        let msgs_img_first = vec![json!({
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": png_uri}},
                {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
            ]
        })];
        let (ids2, vis2, aud2) = prepare_multimodal_request_with_audio(
            &msgs_img_first,
            &tok,
            false,
            None,
            512,
            &vcfg,
            Some(&acfg),
        )
        .expect("combined img-first");
        assert!(aud2.is_some());
        assert_eq!(
            ids2,
            vec![1, 3, 10, 10, 10, 12, 10, 10, 10, 13, 25, 24, 24, 24, 24, 4]
        );
        assert_eq!(
            vis2.ext_row_ids,
            vec![-1, -1, 0, 1, 2, -1, 3, 4, 5, -1, -1, 6, 7, 8, 9, -1]
        );
    }

    #[test]
    fn fovea_tiling_splits_large_screenshot_and_preserves_small() {
        let mut cfg = VisionConfig::default();
        cfg.patch = 14;
        cfg.merge = 2;
        cfg.img_size = 784;
        cfg.is_pixtral = true;

        // Small image stays 1 tile even with fovea enabled
        let small = image::RgbImage::from_fn(320, 240, |x, y| {
            image::Rgb([(x % 255) as u8, (y % 255) as u8, 64])
        });
        let mut small_png = Vec::new();
        small
            .write_to(&mut Cursor::new(&mut small_png), image::ImageFormat::Png)
            .unwrap();
        let t_small = preprocess_image_tiles(&small_png, &cfg, true, Some(FoveaSpec::new(0.7, 0.3)))
            .expect("small fovea");
        assert_eq!(t_small.len(), 1);

        // Large 1280x720 desktop frame expands to [global, fovea_crop]
        let large = image::RgbImage::from_fn(1280, 720, |x, y| {
            image::Rgb([(x % 255) as u8, (y % 255) as u8, 128])
        });
        let mut large_png = Vec::new();
        large
            .write_to(&mut Cursor::new(&mut large_png), image::ImageFormat::Png)
            .unwrap();
        let t_off = preprocess_image_tiles(&large_png, &cfg, true, None).expect("large no fovea");
        assert_eq!(t_off.len(), 1);
        let t_on = preprocess_image_tiles(&large_png, &cfg, true, Some(FoveaSpec::new(0.85, 0.15)))
            .expect("large with fovea");
        assert_eq!(t_on.len(), 2);
        assert!(t_on[0].width > 0 && t_on[1].width > 0);
    }
}
