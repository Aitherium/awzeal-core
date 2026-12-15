//! Native Qwen4-VL multimodal image decoding, smart-resize, CHW normalization,
//! and 3D IM-RoPE prefill plan construction for `awzeal-d`.

use base64::Engine as _;
use image::imageops::FilterType;
use serde_json::Value;

use crate::backend::PromptTokenizer;

pub const DEFAULT_VISION_START_ID: i32 = 248_053;
pub const DEFAULT_VISION_END_ID: i32 = 248_054;
pub const DEFAULT_IMAGE_PAD_ID: i32 = 248_056;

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

fn preprocess_image(raw_bytes: &[u8], cfg: &VisionConfig) -> Result<PreprocessedImage, String> {
    let img = image::load_from_memory(raw_bytes)
        .map_err(|e| format!("failed to decode image bytes: {e}"))?;
    let rgb = img.to_rgb8();
    let factor = (cfg.patch * cfg.merge).max(1);
    let (h_bar, w_bar) = smart_resize(
        rgb.height(),
        rgb.width(),
        factor,
        cfg.min_pixels,
        cfg.max_pixels,
    );
    let resized = if rgb.width() != w_bar as u32 || rgb.height() != h_bar as u32 {
        image::imageops::resize(&rgb, w_bar as u32, h_bar as u32, FilterType::CatmullRom)
    } else {
        rgb
    };
    let w = w_bar as usize;
    let h = h_bar as usize;
    let total_px = w * h;
    let mut chw = vec![0.0f32; 3 * total_px];
    let inv255 = 1.0f32 / 255.0f32;
    let raw = resized.as_raw();
    for idx in 0..total_px {
        let r = raw[idx * 3] as f32 * inv255;
        let g = raw[idx * 3 + 1] as f32 * inv255;
        let b = raw[idx * 3 + 2] as f32 * inv255;
        chw[idx] = (r - cfg.mean[0]) / cfg.std[0];
        chw[total_px + idx] = (g - cfg.mean[1]) / cfg.std[1];
        chw[2 * total_px + idx] = (b - cfg.mean[2]) / cfg.std[2];
    }
    Ok(PreprocessedImage {
        chw,
        width: w_bar,
        height: h_bar,
        nx_exp: w_bar / factor,
        ny_exp: h_bar / factor,
    })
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
    let mut logical_pos: i32 = 0;
    let mut vis_row_cursor: i32 = 0;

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

    let has_first_system = messages
        .first()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        .map(|r| r.trim() == "system")
        .unwrap_or(false);
    let mut injected_tools = false;
    if !sys_tool_block.is_empty() && !has_first_system {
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
                        return Err(
                            "Video input (`video_url`) is not supported on awzeal-qwen4-v2; pass image frames via `image_url`."
                                .into(),
                        );
                    }
                }
            }
        }

        if role == "tool" {
            let txt = extract_plain_text(content);
            append_text(
                &format!("<|im_start|>user\n<tool_response>\n{txt}\n</tool_response><|im_end|>\n"),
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
            append_text(
                &format!("<|im_start|>assistant\n{txt}<|im_end|>\n"),
                &mut prompt_ids,
                &mut ext_row_ids,
                &mut pos_thw_flat,
                &mut logical_pos,
            );
            continue;
        }

        append_text(
            &format!("<|im_start|>{role}\n"),
            &mut prompt_ids,
            &mut ext_row_ids,
            &mut pos_thw_flat,
            &mut logical_pos,
        );

        if let Some(imgs) = msg.get("images").and_then(Value::as_array) {
            for im in imgs {
                push_image_part(
                    im,
                    cfg,
                    max_ctx,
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
                            max_ctx,
                            &mut prompt_ids,
                            &mut ext_row_ids,
                            &mut pos_thw_flat,
                            &mut raw_images,
                            &mut logical_pos,
                            &mut vis_row_cursor,
                        )?;
                    } else if let Some(t) = po.get("text").and_then(Value::as_str) {
                        append_text(t, &mut prompt_ids, &mut ext_row_ids, &mut pos_thw_flat, &mut logical_pos);
                    }
                }
            }
            if role == "system" && !sys_tool_block.is_empty() && !injected_tools {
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
            if role == "system" && !sys_tool_block.is_empty() && !injected_tools {
                txt.push_str(&sys_tool_block);
                injected_tools = true;
            }
            append_text(&txt, &mut prompt_ids, &mut ext_row_ids, &mut pos_thw_flat, &mut logical_pos);
        }

        append_text(
            "<|im_end|>\n",
            &mut prompt_ids,
            &mut ext_row_ids,
            &mut pos_thw_flat,
            &mut logical_pos,
        );
    }

    if enable_thinking {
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
        return Err(format!(
            "Multimodal prompt ({} tokens) exceeds max_ctx ({max_ctx})",
            prompt_ids.len()
        ));
    }

    let rope_delta = (prompt_ids.len() as i32) - logical_pos;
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
    ))
}

#[allow(clippy::too_many_arguments)]
fn push_image_part(
    part: &Value,
    cfg: &VisionConfig,
    max_ctx: usize,
    prompt_ids: &mut Vec<i32>,
    ext_row_ids: &mut Vec<i32>,
    pos_thw_flat: &mut Vec<i32>,
    raw_images: &mut Vec<PreprocessedImage>,
    logical_pos: &mut i32,
    vis_row_cursor: &mut i32,
) -> Result<(), String> {
    let raw = decode_image_bytes(part)?;
    let pre = preprocess_image(&raw, cfg)?;
    let n_vis = (pre.nx_exp * pre.ny_exp) as usize;
    if prompt_ids.len() + n_vis + 16 >= max_ctx {
        return Err(format!(
            "Multimodal prompt ({} tokens) exceeds max_ctx ({max_ctx})",
            prompt_ids.len() + n_vis
        ));
    }
    let ps = *logical_pos;
    prompt_ids.push(DEFAULT_VISION_START_ID);
    ext_row_ids.push(-1);
    pos_thw_flat.extend_from_slice(&[ps, ps, ps]);
    *logical_pos += 1;

    let p0 = *logical_pos;
    for yy in 0..pre.ny_exp {
        let hy = p0 + yy;
        for xx in 0..pre.nx_exp {
            prompt_ids.push(DEFAULT_IMAGE_PAD_ID);
            ext_row_ids.push(*vis_row_cursor);
            *vis_row_cursor += 1;
            pos_thw_flat.extend_from_slice(&[p0, hy, p0 + xx]);
        }
    }
    *logical_pos += pre.nx_exp.max(pre.ny_exp);

    let pe = *logical_pos;
    prompt_ids.push(DEFAULT_VISION_END_ID);
    ext_row_ids.push(-1);
    pos_thw_flat.extend_from_slice(&[pe, pe, pe]);
    *logical_pos += 1;

    raw_images.push(pre);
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
