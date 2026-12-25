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
pub const Q4_LORA_MAX_ADAPTERS: usize = 32;
pub const Q4_LORA_LEGACY_MAX_ADAPTERS: usize = 16;
pub const BZ_LORA_DEFAULT_MAX_ADAPTERS: usize = 8;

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

/// Pure-Rust FIPS 180-4 SHA-256 hasher (zero external crate dependencies).
pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];

    pub fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[4 * i],
                block[4 * i + 1],
                block[4 * i + 2],
                block[4 * i + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16].wrapping_add(s0).wrapping_add(w[i - 7]).wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h.wrapping_add(s1).wrapping_add(ch).wrapping_add(Self::K[i]).wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);
        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let blk = self.buf;
                self.compress(&blk);
                self.buf_len = 0;
            }
        }
        while data.len() >= 64 {
            let mut blk = [0u8; 64];
            blk.copy_from_slice(&data[..64]);
            self.compress(&blk);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        if self.buf_len > 56 {
            let pad = [0u8; 64];
            let rem = 64 - self.buf_len;
            self.update(&pad[..rem]);
        }
        if self.buf_len < 56 {
            let pad = [0u8; 56];
            let rem = 56 - self.buf_len;
            self.buf[self.buf_len..self.buf_len + rem].copy_from_slice(&pad[..rem]);
            self.buf_len += rem;
        }
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let blk = self.buf;
        self.compress(&blk);
        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[4 * i..4 * i + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    pub fn finalize_hex(self) -> String {
        let digest = self.finalize();
        let mut s = String::with_capacity(64);
        for b in digest {
            use std::fmt::Write;
            let _ = write!(&mut s, "{b:02x}");
        }
        s
    }
}

/// Compute lowercase hex SHA-256 digest of a file using streaming 64 KiB reads.
pub fn compute_file_sha256(path: impl AsRef<Path>) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path.as_ref())?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hasher.finalize_hex())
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

    #[test]
    fn sha256_matches_nist_test_vectors() {
        let mut h_empty = Sha256::new();
        h_empty.update(b"");
        assert_eq!(
            h_empty.finalize_hex(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );

        let mut h_abc = Sha256::new();
        h_abc.update(b"abc");
        assert_eq!(
            h_abc.finalize_hex(),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );

        let mut h_448 = Sha256::new();
        h_448.update(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq");
        assert_eq!(
            h_448.finalize_hex(),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }
}
