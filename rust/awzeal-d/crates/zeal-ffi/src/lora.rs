//! Pure-Rust GGUF v2/v3 LoRA adapter reader matching `python/awzeal_lora_gguf.py`,
//! `src/cuda/awzeal_lora.cuh` (`enum Q4LoraTarget`), and `src/portable/bonsai.h` (`enum bz_lora_target`).
//!
//! Supported pre-Hadamard targets:
//!   0: attn_q
//!   1: attn_k
//!   2: attn_v
//!   3: attn_output
//!   4: ssm_qkv_gate (alias attn_qkv_gate)
//!   5: ssm_out
//!   6: ffn_gate_shexp / ffn_gate (dense Bonsai & Mistral-3)
//!   7: ffn_up_shexp / ffn_up (dense Bonsai & Mistral-3)
//!   8: ffn_down_shexp / ffn_down (dense Bonsai & Mistral-3)
//!
//! Routed PTQ1_0 MoE experts (`blk.<N>.ffn_{gate,up,down}_exps.*`) are explicitly rejected.

use crate::error::{Result, ZealError};
use crate::gguf::GgufFile;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

pub const GGML_TYPE_F32: u32 = 0;
pub const GGML_TYPE_F16: u32 = 1;
pub const GGML_TYPE_BF16: u32 = 30;
pub const Q4_LORA_MAX_ADAPTERS: usize = 16;

/// Map canonical GGUF target name to `enum Q4LoraTarget` / `enum bz_lora_target` ID.
pub fn lora_target_id(name: &str) -> Option<i32> {
    match name {
        "attn_q" => Some(0),
        "attn_k" => Some(1),
        "attn_v" => Some(2),
        "attn_output" => Some(3),
        "ssm_qkv_gate" | "attn_qkv_gate" => Some(4),
        "ssm_out" => Some(5),
        "ffn_gate_shexp" | "ffn_gate" => Some(6),
        "ffn_up_shexp" | "ffn_up" => Some(7),
        "ffn_down_shexp" | "ffn_down" => Some(8),
        "attn_qkv" => Some(9),
        "attn_gate" => Some(10),
        _ => None,
    }
}

/// Decoded float32 LoRA `(A, B)` pair for a single `(layer, target)` projection.
#[derive(Debug, Clone)]
pub struct LoraPair {
    pub layer: i32,
    pub target_name: String,
    pub target_id: i32,
    /// Row-major `[rank, in_dim]`
    pub lora_a: Vec<f32>,
    /// Row-major `[out_dim, rank]`
    pub lora_b: Vec<f32>,
    pub in_dim: i32,
    pub out_dim: i32,
    pub rank: i32,
}

/// Parsed GGUF LoRA adapter ready to upload via `q4_lora_register` + `q4_lora_set_tensor`.
#[derive(Debug, Clone)]
pub struct LoraAdapterGguf {
    pub path: PathBuf,
    pub architecture: String,
    pub alpha: f32,
    pub rank: i32,
    pub pairs: Vec<LoraPair>,
}

/// Metadata summary for a LoRA adapter registered on `Qwen4Engine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraAdapterInfo {
    pub id: usize,
    pub path: PathBuf,
    pub architecture: String,
    pub alpha: f32,
    pub rank: i32,
    pub n_tensors: usize,
}

fn is_routed_expert_tensor(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("blk.") else {
        return false;
    };
    let Some((layer_str, suffix)) = rest.split_once('.') else {
        return false;
    };
    if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    suffix.starts_with("ffn_gate_exps.")
        || suffix.starts_with("ffn_up_exps.")
        || suffix.starts_with("ffn_down_exps.")
}

/// Parse `blk.<layer>.<target>[.weight].lora_<a|b>` into `(layer, target, side)`.
fn parse_lora_tensor_name(name: &str) -> Option<(i32, &str, char)> {
    let rest = name.strip_prefix("blk.")?;
    let (layer_str, tail) = rest.split_once('.')?;
    if layer_str.is_empty() || !layer_str.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let layer: i32 = layer_str.parse().ok()?;
    let (before_lora, side) = if let Some(p) = tail.strip_suffix(".lora_a") {
        (p, 'a')
    } else if let Some(p) = tail.strip_suffix(".lora_b") {
        (p, 'b')
    } else {
        return None;
    };
    let target = before_lora.strip_suffix(".weight").unwrap_or(before_lora);
    if target.is_empty()
        || !target
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_')
    {
        return None;
    }
    Some((layer, target, side))
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            // Subnormal IEEE-754 half
            let mut e = 127i32 - 14;
            let mut m = frac;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03ff;
            f32::from_bits(sign | ((e as u32) << 23) | (m << 13))
        }
    } else if exp == 31 {
        // Inf / NaN
        f32::from_bits(sign | (0xff << 23) | (frac << 13))
    } else {
        f32::from_bits(sign | ((exp + (127 - 15)) << 23) | (frac << 13))
    }
}

#[inline]
fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

fn decode_tensor_f32(raw: &[u8], ggml_type: u32, ne: &[u64]) -> Result<(Vec<f32>, usize, usize)> {
    if ne.len() != 2 {
        return Err(ZealError::InvalidGguf(format!(
            "LoRA tensor must be 2D, got dims {ne:?}"
        )));
    }
    let cols = ne[0] as usize;
    let rows = ne[1] as usize;
    let numel = rows
        .checked_mul(cols)
        .ok_or_else(|| ZealError::InvalidGguf("LoRA tensor dimension overflow".into()))?;

    match ggml_type {
        GGML_TYPE_F32 => {
            let need = numel * 4;
            if raw.len() < need {
                return Err(ZealError::InvalidGguf(format!(
                    "truncated F32 LoRA tensor: need {need} bytes, got {}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in raw[..need].chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            Ok((out, rows, cols))
        }
        GGML_TYPE_F16 => {
            let need = numel * 2;
            if raw.len() < need {
                return Err(ZealError::InvalidGguf(format!(
                    "truncated F16 LoRA tensor: need {need} bytes, got {}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in raw[..need].chunks_exact(2) {
                out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok((out, rows, cols))
        }
        GGML_TYPE_BF16 => {
            let need = numel * 2;
            if raw.len() < need {
                return Err(ZealError::InvalidGguf(format!(
                    "truncated BF16 LoRA tensor: need {need} bytes, got {}",
                    raw.len()
                )));
            }
            let mut out = Vec::with_capacity(numel);
            for chunk in raw[..need].chunks_exact(2) {
                out.push(bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
            }
            Ok((out, rows, cols))
        }
        other => Err(ZealError::InvalidGguf(format!(
            "unsupported LoRA tensor dtype {other}; expected F32(0), F16(1), or BF16(30)"
        ))),
    }
}

/// Read and validate an awzeal/llama.cpp LoRA adapter GGUF.
pub fn load_lora_gguf(path: impl AsRef<Path>) -> Result<LoraAdapterGguf> {
    let path_ref = path.as_ref();
    let gguf = GgufFile::open(path_ref)?;

    let gtype = gguf
        .get_str("general.type")
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if gtype != "adapter" {
        return Err(ZealError::InvalidGguf(format!(
            "{}: expected general.type='adapter', got '{gtype}'",
            path_ref.display()
        )));
    }

    let architecture = gguf
        .get_str("general.architecture")
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("qwen4exp")
        .to_string();

    let mut alpha = gguf
        .get_f32("adapter.lora.alpha")
        .or_else(|| gguf.get_f64("adapter.lora.alpha").map(|v| v as f32))
        .unwrap_or(0.0);

    let mut grouped: BTreeMap<(i32, String), (Option<(Vec<f32>, usize, usize)>, Option<(Vec<f32>, usize, usize)>)> =
        BTreeMap::new();

    for t in gguf.tensors() {
        if is_routed_expert_tensor(&t.name) {
            return Err(ZealError::InvalidGguf(format!(
                "{}: tensor '{}' targets routed PTQ1_0 MoE experts, which are unsupported in awzeal LoRA",
                path_ref.display(),
                t.name
            )));
        }
        let Some((layer, target_name, side)) = parse_lora_tensor_name(&t.name) else {
            return Err(ZealError::InvalidGguf(format!(
                "{}: unrecognized LoRA tensor name '{}'",
                path_ref.display(),
                t.name
            )));
        };
        if lora_target_id(target_name).is_none() {
            return Err(ZealError::InvalidGguf(format!(
                "{}: unsupported LoRA target '{}' in '{}'",
                path_ref.display(),
                target_name,
                t.name
            )));
        }
        let raw = gguf.tensor_bytes(t)?;
        let decoded = decode_tensor_f32(raw, t.ggml_type, &t.dims)?;
        let entry = grouped
            .entry((layer, target_name.to_string()))
            .or_insert((None, None));
        if side == 'a' {
            entry.0 = Some(decoded);
        } else {
            entry.1 = Some(decoded);
        }
    }

    let mut pairs = Vec::with_capacity(grouped.len());
    let mut global_rank: i32 = 0;

    for ((layer, target_name), (a_opt, b_opt)) in grouped {
        let (a_data, a_rows, a_cols) = a_opt.ok_or_else(|| {
            ZealError::InvalidGguf(format!(
                "{}: incomplete LoRA pair for blk.{layer}.{target_name} (missing lora_a)",
                path_ref.display()
            ))
        })?;
        let (b_data, b_rows, b_cols) = b_opt.ok_or_else(|| {
            ZealError::InvalidGguf(format!(
                "{}: incomplete LoRA pair for blk.{layer}.{target_name} (missing lora_b)",
                path_ref.display()
            ))
        })?;
        // A is [rank, in_dim], B is [out_dim, rank]
        if a_rows != b_cols {
            return Err(ZealError::InvalidGguf(format!(
                "{}: rank mismatch for blk.{layer}.{target_name}: lora_a=({a_rows}, {a_cols}), lora_b=({b_rows}, {b_cols})",
                path_ref.display()
            )));
        }
        let rank = a_rows as i32;
        if rank <= 0 {
            return Err(ZealError::InvalidGguf(format!(
                "{}: invalid zero rank for blk.{layer}.{target_name}",
                path_ref.display()
            )));
        }
        if global_rank == 0 {
            global_rank = rank;
        }
        let target_id = lora_target_id(&target_name).unwrap();
        pairs.push(LoraPair {
            layer,
            target_name,
            target_id,
            lora_a: a_data,
            lora_b: b_data,
            in_dim: a_cols as i32,
            out_dim: b_rows as i32,
            rank,
        });
    }

    if pairs.is_empty() {
        return Err(ZealError::InvalidGguf(format!(
            "{}: LoRA adapter GGUF contains no LoRA tensor pairs",
            path_ref.display()
        )));
    }
    if alpha <= 0.0 && global_rank > 0 {
        alpha = global_rank as f32;
    }

    Ok(LoraAdapterGguf {
        path: path_ref.to_path_buf(),
        architecture,
        alpha,
        rank: global_rank,
        pairs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

    fn write_test_gguf(
        meta_type: &str,
        alpha: f32,
        tensors: &[(&str, [u64; 2], u32, Vec<u8>)],
    ) -> PathBuf {
        write_test_gguf_arch(meta_type, "qwen4exp", alpha, tensors)
    }

    fn write_test_gguf_arch(
        meta_type: &str,
        arch: &str,
        alpha: f32,
        tensors: &[(&str, [u64; 2], u32, Vec<u8>)],
    ) -> PathBuf {
        let mut buf: Vec<u8> = Vec::new();
        let push_str = |out: &mut Vec<u8>, s: &str| {
            out.extend_from_slice(&(s.len() as u64).to_le_bytes());
            out.extend_from_slice(s.as_bytes());
        };

        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes()); // n_kv

        // general.type
        push_str(&mut buf, "general.type");
        buf.extend_from_slice(&8u32.to_le_bytes()); // STRING
        push_str(&mut buf, meta_type);
        // general.architecture
        push_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_str(&mut buf, arch);
        // adapter.lora.alpha
        push_str(&mut buf, "adapter.lora.alpha");
        buf.extend_from_slice(&6u32.to_le_bytes()); // FLOAT32
        buf.extend_from_slice(&alpha.to_le_bytes());

        let mut rel_off: u64 = 0;
        let mut data_section: Vec<u8> = Vec::new();
        for (name, dims, dtype, bytes) in tensors {
            push_str(&mut buf, name);
            buf.extend_from_slice(&2u32.to_le_bytes());
            buf.extend_from_slice(&dims[0].to_le_bytes());
            buf.extend_from_slice(&dims[1].to_le_bytes());
            buf.extend_from_slice(&dtype.to_le_bytes());
            buf.extend_from_slice(&rel_off.to_le_bytes());

            data_section.extend_from_slice(bytes);
            while !data_section.len().is_multiple_of(32) {
                data_section.push(0);
            }
            rel_off = data_section.len() as u64;
        }
        while !buf.len().is_multiple_of(32) {
            buf.push(0);
        }
        buf.extend_from_slice(&data_section);

        let id = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!(
            "zeal_lora_test_{}_{}.gguf",
            std::process::id(),
            id
        ));
        fs::write(&p, buf).unwrap();
        p
    }

    #[test]
    fn loads_valid_f32_and_bf16_lora_gguf() {
        // A: [rank=2, in_dim=4] -> ggml ne=[4, 2]
        let a_vals: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        // B: [out_dim=3, rank=2] -> ggml ne=[2, 3], encoded as BF16
        let b_vals: Vec<f32> = vec![0.5, -0.5, 1.0, -1.0, 2.0, -2.0];
        let b_bytes: Vec<u8> = b_vals
            .iter()
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();

        let p = write_test_gguf(
            "adapter",
            16.0,
            &[
                ("blk.3.attn_q.weight.lora_a", [4, 2], GGML_TYPE_F32, a_bytes),
                ("blk.3.attn_q.weight.lora_b", [2, 3], GGML_TYPE_BF16, b_bytes),
            ],
        );
        let ad = load_lora_gguf(&p).expect("load_lora_gguf should succeed");
        let _ = fs::remove_file(&p);

        assert_eq!(ad.architecture, "qwen4exp");
        assert!((ad.alpha - 16.0).abs() < 1e-6);
        assert_eq!(ad.rank, 2);
        assert_eq!(ad.pairs.len(), 1);
        let pair = &ad.pairs[0];
        assert_eq!(pair.layer, 3);
        assert_eq!(pair.target_id, 0);
        assert_eq!(pair.in_dim, 4);
        assert_eq!(pair.out_dim, 3);
        assert_eq!(pair.lora_a, a_vals);
        assert_eq!(pair.lora_b, b_vals);
    }

    #[test]
    fn rejects_routed_moe_expert_tensors() {
        let zeros = vec![0u8; 32];
        let p = write_test_gguf(
            "adapter",
            8.0,
            &[("blk.0.ffn_gate_exps.lora_a", [4, 2], GGML_TYPE_F32, zeros)],
        );
        let err = load_lora_gguf(&p).unwrap_err().to_string();
        let _ = fs::remove_file(&p);
        assert!(err.contains("routed PTQ1_0 MoE experts"), "got: {err}");
    }

    #[test]
    fn f16_decode_handles_common_values() {
        assert_eq!(f16_to_f32(0x0000), 0.0);
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert!((f16_to_f32(0x3800) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn mistral3_and_bonsai_dense_lora_targets_match_bz_lora_target_enum() {
        assert_eq!(lora_target_id("attn_q"), Some(0));
        assert_eq!(lora_target_id("attn_k"), Some(1));
        assert_eq!(lora_target_id("attn_v"), Some(2));
        assert_eq!(lora_target_id("attn_output"), Some(3));
        assert_eq!(lora_target_id("ffn_gate"), Some(6));
        assert_eq!(lora_target_id("ffn_up"), Some(7));
        assert_eq!(lora_target_id("ffn_down"), Some(8));

        let a_vals: Vec<f32> = vec![1.0, 0.0, 0.0, 1.0];
        let b_vals: Vec<f32> = vec![0.25, -0.25, 0.5, -0.5, 0.1, 0.2];
        let a_bytes: Vec<u8> = a_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let b_bytes: Vec<u8> = b_vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p = write_test_gguf_arch(
            "adapter",
            "mistral3",
            32.0,
            &[
                ("blk.0.attn_q.weight.lora_a", [2, 2], GGML_TYPE_F32, a_bytes.clone()),
                ("blk.0.attn_q.weight.lora_b", [2, 3], GGML_TYPE_F32, b_bytes.clone()),
                ("blk.0.attn_k.weight.lora_a", [2, 2], GGML_TYPE_F32, a_bytes.clone()),
                ("blk.0.attn_k.weight.lora_b", [2, 3], GGML_TYPE_F32, b_bytes.clone()),
                ("blk.0.attn_v.weight.lora_a", [2, 2], GGML_TYPE_F32, a_bytes.clone()),
                ("blk.0.attn_v.weight.lora_b", [2, 3], GGML_TYPE_F32, b_bytes.clone()),
                ("blk.0.attn_output.weight.lora_a", [2, 2], GGML_TYPE_F32, a_bytes.clone()),
                ("blk.0.attn_output.weight.lora_b", [2, 3], GGML_TYPE_F32, b_bytes.clone()),
                ("blk.1.ffn_gate.weight.lora_a", [2, 2], GGML_TYPE_F32, a_bytes.clone()),
                ("blk.1.ffn_gate.weight.lora_b", [2, 3], GGML_TYPE_F32, b_bytes.clone()),
                ("blk.1.ffn_up.weight.lora_a", [2, 2], GGML_TYPE_F32, a_bytes.clone()),
                ("blk.1.ffn_up.weight.lora_b", [2, 3], GGML_TYPE_F32, b_bytes.clone()),
                ("blk.1.ffn_down.weight.lora_a", [2, 2], GGML_TYPE_F32, a_bytes),
                ("blk.1.ffn_down.weight.lora_b", [2, 3], GGML_TYPE_F32, b_bytes),
            ],
        );
        let ad = load_lora_gguf(&p).expect("load_lora_gguf should load mistral3 targets");
        let _ = fs::remove_file(&p);
        assert_eq!(ad.architecture, "mistral3");
        assert!((ad.alpha - 32.0).abs() < 1e-6);
        assert_eq!(ad.rank, 2);
        assert_eq!(ad.pairs.len(), 7);
        let ids: Vec<i32> = ad.pairs.iter().map(|p| p.target_id).collect();
        assert!(ids.contains(&0));
        assert!(ids.contains(&1));
        assert!(ids.contains(&2));
        assert!(ids.contains(&3));
        assert!(ids.contains(&6));
        assert!(ids.contains(&7));
        assert!(ids.contains(&8));
    }
}
