//! `zeal-quant-stream` — Native zero-staging sliding-window streaming GGUF quantizer for `awzeal`.
//!
//! Architecture:
//! 1. Analytic single-pass GGUF v3 header pre-computation for heterogeneous variable-rank MoE
//!    (hot `PTQ1_0` experts + cold variable-rank `LB2` v3 binary experts + verbatim Engram/MLA).
//! 2. Monotonic offset-sorted forward-only sliding-window network ring buffer (`SplitPartStream`)
//!    that bounds transient disk cache to `<= (1 + prefetch)` parts and evicts drained parts
//!    immediately so the full source checkpoint never exists on disk.
//! 3. Bit-exact `GGML_TYPE_MXFP4` (type 39) and `GGML_TYPE_Q8_0` (type 8) decoders + native
//!    `TYPE_PTQ1_0` (143) and `TYPE_LB2_BIN` (150, `LB2B` v3 `HYBRID_SPARSE`) packers.
//! 4. Per-tensor resumable checkpointing (`.state.json`) and manifest generation.

use parking_lot::{Condvar, Mutex};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

// ── GGUF / GGML Constants ────────────────────────────────────────────────────

pub const GGUF_MAGIC: &[u8; 4] = b"GGUF";
pub const GGUF_VERSION: u32 = 3;
pub const GGUF_ALIGNMENT: u64 = 32;

pub const TYPE_F32: u32 = 0;
pub const TYPE_F16: u32 = 1;
pub const TYPE_Q4_0: u32 = 2;
pub const TYPE_Q4_1: u32 = 3;
pub const TYPE_Q5_0: u32 = 6;
pub const TYPE_Q5_1: u32 = 7;
pub const TYPE_Q8_0: u32 = 8;
pub const TYPE_Q8_1: u32 = 9;
pub const TYPE_Q2_K: u32 = 10;
pub const TYPE_Q3_K: u32 = 11;
pub const TYPE_Q4_K: u32 = 12;
pub const TYPE_Q5_K: u32 = 13;
pub const TYPE_Q6_K: u32 = 14;
pub const TYPE_Q8_K: u32 = 15;
pub const TYPE_IQ2_XXS: u32 = 16;
pub const TYPE_IQ2_XS: u32 = 17;
pub const TYPE_IQ3_XXS: u32 = 18;
pub const TYPE_IQ1_S: u32 = 19;
pub const TYPE_IQ4_NL: u32 = 20;
pub const TYPE_IQ3_S: u32 = 21;
pub const TYPE_IQ2_S: u32 = 22;
pub const TYPE_IQ4_XS: u32 = 23;
pub const TYPE_I8: u32 = 24;
pub const TYPE_I16: u32 = 25;
pub const TYPE_I32: u32 = 26;
pub const TYPE_I64: u32 = 27;
pub const TYPE_F64: u32 = 28;
pub const TYPE_IQ1_M: u32 = 29;
pub const TYPE_BF16: u32 = 30;
pub const TYPE_TQ1_0: u32 = 34;
pub const TYPE_TQ2_0: u32 = 35;
pub const TYPE_MXFP4: u32 = 39;
pub const TYPE_NVFP4: u32 = 40;
pub const TYPE_Q1_0: u32 = 41;
pub const TYPE_Q2_0: u32 = 42;
pub const TYPE_F8_E4M3: u32 = 43;
pub const TYPE_PTQ1_0: u32 = 143;
pub const TYPE_LB2_BIN: u32 = 150;

pub const LB2_MAGIC: u32 = 0x4232_424C; // "LB2B"
pub const LB2_VER_V3: u32 = 3;
pub const LB2_FLAG_VAR_RANK: u32 = 1;
pub const LB2_FLAG_HYBRID_SPARSE: u32 = 2;
pub const LB2_NO_OFFSET: u64 = u64::MAX;
pub const PTQ1_GROUP_SIZE: usize = 128;

#[inline]
pub fn align_up(v: u64, align: u64) -> u64 {
    let rem = v % align;
    if rem == 0 { v } else { v + (align - rem) }
}

pub fn ggml_block_info(ggml_type: u32) -> io::Result<(u64, u64)> {
    match ggml_type {
        TYPE_F32 => Ok((1, 4)),
        TYPE_F16 => Ok((1, 2)),
        TYPE_Q4_0 => Ok((32, 18)),
        TYPE_Q4_1 => Ok((32, 20)),
        TYPE_Q5_0 => Ok((32, 22)),
        TYPE_Q5_1 => Ok((32, 24)),
        TYPE_Q8_0 => Ok((32, 34)),
        TYPE_Q8_1 => Ok((32, 36)),
        TYPE_Q2_K => Ok((256, 84)),
        TYPE_Q3_K => Ok((256, 110)),
        TYPE_Q4_K => Ok((256, 144)),
        TYPE_Q5_K => Ok((256, 176)),
        TYPE_Q6_K => Ok((256, 210)),
        TYPE_Q8_K => Ok((256, 292)),
        TYPE_IQ2_XXS => Ok((256, 66)),
        TYPE_IQ2_XS => Ok((256, 74)),
        TYPE_IQ3_XXS => Ok((256, 98)),
        TYPE_IQ1_S => Ok((256, 50)),
        TYPE_IQ4_NL => Ok((32, 18)),
        TYPE_IQ3_S => Ok((256, 110)),
        TYPE_IQ2_S => Ok((256, 82)),
        TYPE_IQ4_XS => Ok((256, 136)),
        TYPE_I8 => Ok((1, 1)),
        TYPE_I16 => Ok((1, 2)),
        TYPE_I32 => Ok((1, 4)),
        TYPE_I64 => Ok((1, 8)),
        TYPE_F64 => Ok((1, 8)),
        TYPE_IQ1_M => Ok((256, 56)),
        TYPE_BF16 => Ok((1, 2)),
        TYPE_TQ1_0 => Ok((256, 54)),
        TYPE_TQ2_0 => Ok((256, 66)),
        TYPE_MXFP4 => Ok((32, 17)),
        TYPE_NVFP4 => Ok((64, 36)),
        TYPE_Q1_0 => Ok((128, 18)),
        TYPE_Q2_0 => Ok((128, 34)),
        TYPE_F8_E4M3 => Ok((1, 1)),
        TYPE_PTQ1_0 => Ok((128, 28)),
        TYPE_LB2_BIN => Ok((1, 1)),
        other => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGML type: {other}"),
        )),
    }
}

pub fn tensor_nbytes(ggml_type: u32, dims: &[u64]) -> io::Result<u64> {
    if dims.is_empty() {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Empty tensor dims"));
    }
    let (blck, tsize) = ggml_block_info(ggml_type)?;
    if dims[0] % blck != 0 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("ne0={} not divisible by block size {} for type {}", dims[0], blck, ggml_type),
        ));
    }
    let n_elem: u64 = dims.iter().copied().product();
    Ok((n_elem / blck) * tsize)
}

pub fn is_routed_expert_tensor(name: &str) -> bool {
    if name.to_ascii_lowercase().contains("engram") {
        return false;
    }
    let rest = match name.strip_prefix("blk.") {
        Some(r) => r,
        None => return false,
    };
    let dot = match rest.find('.') {
        Some(i) if i > 0 => i,
        _ => return false,
    };
    if !rest[..dot].bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    matches!(
        &rest[dot + 1..],
        "ffn_gate_exps.weight" | "ffn_up_exps.weight" | "ffn_down_exps.weight"
    )
}

// ── IEEE-754 f16 <-> f32 Helpers (zero external crate) ───────────────────────

#[inline]
pub fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) as u32) << 31;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let frac = (bits & 0x03FF) as u32;
    if exp == 0 {
        if frac == 0 {
            f32::from_bits(sign)
        } else {
            let mut f = frac;
            let mut e: i32 = -14;
            while (f & 0x0400) == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03FF;
            let out_exp = ((e + 127) as u32) << 23;
            f32::from_bits(sign | out_exp | (f << 13))
        }
    } else if exp == 31 {
        let out_exp = 0xFFu32 << 23;
        f32::from_bits(sign | out_exp | (frac << 13))
    } else {
        let out_exp = (exp + 112) << 23;
        f32::from_bits(sign | out_exp | (frac << 13))
    }
}

#[inline]
pub fn f32_to_f16(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if frac != 0 { 0x0200 } else { 0 };
    }
    let new_exp = exp - 112;
    if new_exp >= 31 {
        return sign | 0x7C00;
    }
    if new_exp <= 0 {
        if new_exp < -10 {
            return sign;
        }
        let mant = (frac | 0x0080_0000) >> (14 - new_exp);
        return sign | ((mant + 1) >> 1) as u16;
    }
    let rounded = (frac + 0x0000_1000) >> 13;
    if rounded == 0x0400 {
        sign | (((new_exp + 1) as u16) << 10)
    } else {
        sign | ((new_exp as u16) << 10) | (rounded as u16)
    }
}

// ── GGUF v3 Header Parser & Analytic Layout Planner ──────────────────────────

#[derive(Debug, Clone)]
pub struct GgufTensorEntry {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    pub rel_offset: u64,
    pub data_start: u64,
    pub nbytes: u64,
}

#[derive(Debug, Clone)]
pub struct ParsedGgufHeader {
    pub raw_kv: Vec<u8>,
    pub kv_count: u64,
    pub entries: Vec<GgufTensorEntry>,
    pub data_start: u64,
}

struct SliceCursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> SliceCursor<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }
    fn read_bytes(&mut self, n: usize) -> io::Result<&'a [u8]> {
        if self.pos + n > self.buf.len() {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "Truncated GGUF header"));
        }
        let s = &self.buf[self.pos..self.pos + n];
        self.pos += n;
        Ok(s)
    }
    fn read_u32(&mut self) -> io::Result<u32> {
        let b = self.read_bytes(4)?;
        Ok(u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn read_u64(&mut self) -> io::Result<u64> {
        let b = self.read_bytes(8)?;
        Ok(u64::from_le_bytes(b.try_into().unwrap()))
    }
    fn read_string(&mut self) -> io::Result<String> {
        let len = self.read_u64()? as usize;
        let b = self.read_bytes(len)?;
        String::from_utf8(b.to_vec())
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, format!("UTF-8 error: {e}")))
    }
    fn skip_gguf_value(&mut self, vtype: u32) -> io::Result<()> {
        match vtype {
            0 | 1 | 7 => {
                self.read_bytes(1)?;
            }
            2 | 3 => {
                self.read_bytes(2)?;
            }
            4 | 5 | 6 => {
                self.read_bytes(4)?;
            }
            8 => {
                let len = self.read_u64()? as usize;
                self.read_bytes(len)?;
            }
            9 => {
                let elem_type = self.read_u32()?;
                let n = self.read_u64()?;
                for _ in 0..n {
                    self.skip_gguf_value(elem_type)?;
                }
            }
            10 | 11 | 12 => {
                self.read_bytes(8)?;
            }
            other => {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Unknown GGUF KV value type: {other}"),
                ));
            }
        }
        Ok(())
    }
}

pub fn parse_gguf_header(buf: &[u8]) -> io::Result<ParsedGgufHeader> {
    let mut cur = SliceCursor::new(buf);
    let magic = cur.read_bytes(4)?;
    if magic != GGUF_MAGIC {
        return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid GGUF magic"));
    }
    let version = cur.read_u32()?;
    if version != GGUF_VERSION {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Unsupported GGUF version {version} (expected 3)"),
        ));
    }
    let tensor_count = cur.read_u64()?;
    let kv_count = cur.read_u64()?;

    let kv_start = cur.pos;
    for _ in 0..kv_count {
        let _key = cur.read_string()?;
        let vtype = cur.read_u32()?;
        cur.skip_gguf_value(vtype)?;
    }
    let raw_kv = buf[kv_start..cur.pos].to_vec();

    let mut entries = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = cur.read_string()?;
        let ndims = cur.read_u32()? as usize;
        let mut dims = Vec::with_capacity(ndims);
        for _ in 0..ndims {
            dims.push(cur.read_u64()?);
        }
        let ggml_type = cur.read_u32()?;
        let rel_offset = cur.read_u64()?;
        let nbytes = tensor_nbytes(ggml_type, &dims)?;
        entries.push(GgufTensorEntry {
            name,
            dims,
            ggml_type,
            rel_offset,
            data_start: 0,
            nbytes,
        });
    }
    let data_start = align_up(cur.pos as u64, GGUF_ALIGNMENT);
    for e in &mut entries {
        e.data_start = data_start;
    }
    Ok(ParsedGgufHeader {
        raw_kv,
        kv_count,
        entries,
        data_start,
    })
}

/// Analytic closed-form byte size of an `LB2 v3 HYBRID_SPARSE` tensor before any weights are fetched.
pub fn compute_lb2_v3_hybrid_nbytes(
    n_in: u64,
    n_out: u64,
    n_exp: u64,
    hot_experts: u64,
    cold_rank: u64,
) -> u64 {
    let n_hot = hot_experts.min(n_exp);
    let n_cold = if cold_rank > 0 { n_exp - n_hot } else { 0 };
    let rec_bytes = if n_cold > 0 {
        let r_eff = (cold_rank.min(n_out).min(n_in) / 32) * 32;
        let off_h = 64u64;
        let off_g = align_up(off_h + n_out * 2, 16);
        let off_l = align_up(off_g + n_in * 2, 16);
        let off_vt = align_up(off_l + r_eff * 2, 16);
        let off_u = align_up(off_vt + r_eff * (n_in / 32) * 4, 16);
        align_up(off_u + n_out * (r_eff / 32) * 4, 64)
    } else {
        0
    };

    let header_end = 64 + 8 * n_exp + 4 * n_exp + if n_hot > 0 { 4 * n_exp } else { 0 };
    let off_records = align_up(header_end, 64);
    let cur_end = off_records + n_cold * rec_bytes;
    if n_hot > 0 {
        let off_ptq1 = align_up(cur_end, 64);
        let ptq1_bytes = n_hot * n_out * (n_in / 128) * 28;
        align_up(off_ptq1 + ptq1_bytes, 64)
    } else {
        align_up(cur_end, 64)
    }
}

#[derive(Debug, Clone)]
pub struct OutputTensorSpec {
    pub src: GgufTensorEntry,
    pub out_dims: Vec<u64>,
    pub out_type: u32,
    pub out_rel_offset: u64,
    pub out_nbytes: u64,
    pub is_routed: bool,
}

pub fn plan_output_layout(
    parsed: &ParsedGgufHeader,
    hot_experts: u64,
    cold_rank: u64,
) -> (Vec<OutputTensorSpec>, Vec<u8>, u64, u64) {
    // Strictly sort by source rel_offset so our sliding-window stream is monotonic forward-only!
    let mut sorted = parsed.entries.clone();
    sorted.sort_by_key(|e| e.rel_offset);

    let mut specs = Vec::with_capacity(sorted.len());
    let mut rel_off = 0u64;

    for ent in sorted {
        let routed = is_routed_expert_tensor(&ent.name) && ent.dims.len() == 3;
        if routed {
            let (n_in, n_out, n_exp) = (ent.dims[0], ent.dims[1], ent.dims[2]);
            let nbytes = compute_lb2_v3_hybrid_nbytes(n_in, n_out, n_exp, hot_experts, cold_rank);
            specs.push(OutputTensorSpec {
                src: ent,
                out_dims: vec![nbytes],
                out_type: TYPE_LB2_BIN,
                out_rel_offset: rel_off,
                out_nbytes: nbytes,
                is_routed: true,
            });
            rel_off = align_up(rel_off + nbytes, GGUF_ALIGNMENT);
        } else {
            let nbytes = ent.nbytes;
            let dims = ent.dims.clone();
            let gtype = ent.ggml_type;
            specs.push(OutputTensorSpec {
                src: ent,
                out_dims: dims,
                out_type: gtype,
                out_rel_offset: rel_off,
                out_nbytes: nbytes,
                is_routed: false,
            });
            rel_off = align_up(rel_off + nbytes, GGUF_ALIGNMENT);
        }
    }

    let mut hdr = Vec::with_capacity(parsed.raw_kv.len() + specs.len() * 96 + 64);
    hdr.extend_from_slice(GGUF_MAGIC);
    hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    hdr.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    hdr.extend_from_slice(&parsed.kv_count.to_le_bytes());
    hdr.extend_from_slice(&parsed.raw_kv);

    for sp in &specs {
        let nb = sp.src.name.as_bytes();
        hdr.extend_from_slice(&(nb.len() as u64).to_le_bytes());
        hdr.extend_from_slice(nb);
        hdr.extend_from_slice(&(sp.out_dims.len() as u32).to_le_bytes());
        for &d in &sp.out_dims {
            hdr.extend_from_slice(&d.to_le_bytes());
        }
        hdr.extend_from_slice(&sp.out_type.to_le_bytes());
        hdr.extend_from_slice(&sp.out_rel_offset.to_le_bytes());
    }
    let aligned_hdr = align_up(hdr.len() as u64, GGUF_ALIGNMENT) as usize;
    hdr.resize(aligned_hdr, 0);
    let data_base = hdr.len() as u64;
    let total_out_bytes = data_base + rel_off;
    (specs, hdr, data_base, total_out_bytes)
}

// ── Bit-Exact Dequantizers (GGML MXFP4 type 39 & Q8_0 type 8) ────────────────

const GGML_KVALUES_MXFP4: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

#[inline]
fn ggml_e8m0_to_fp32_half(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000), // 2^-128 (subnormal, matches ggml-quants.c)
        1 => f32::from_bits(0x0080_0000), // 2^-127
        255 => 0.0,
        v => f32::from_bits(((v as u32) - 1) << 23), // 2^(e - 128)
    }
}

/// Bit-exact Rust port of GGML `dequantize_row_mxfp4` (type=39, 17B per 32 elems).
/// Low nibbles `qs & 0x0F` -> `[0..15]`; high nibbles `qs >> 4` -> `[16..31]` (NOT interleaved).
pub fn dequant_ggml_mxfp4(raw: &[u8], n_elem: usize) -> io::Result<Vec<f32>> {
    let n_blk = n_elem / 32;
    if raw.len() != n_blk * 17 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("MXFP4 byte mismatch: {} != {}", raw.len(), n_blk * 17),
        ));
    }
    let mut out = vec![0.0f32; n_elem];
    for b in 0..n_blk {
        let blk = &raw[b * 17..(b + 1) * 17];
        let d = ggml_e8m0_to_fp32_half(blk[0]);
        let dst = &mut out[b * 32..(b + 1) * 32];
        for i in 0..16 {
            let q = blk[1 + i];
            dst[i] = GGML_KVALUES_MXFP4[(q & 0x0F) as usize] * d;
            dst[16 + i] = GGML_KVALUES_MXFP4[(q >> 4) as usize] * d;
        }
    }
    Ok(out)
}

/// Bit-exact Rust port of GGML `dequantize_row_q8_0` (type=8, 34B per 32 elems).
pub fn dequant_q8_0(raw: &[u8], n_elem: usize) -> io::Result<Vec<f32>> {
    let n_blk = n_elem / 32;
    if raw.len() != n_blk * 34 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Q8_0 byte mismatch: {} != {}", raw.len(), n_blk * 34),
        ));
    }
    let mut out = vec![0.0f32; n_elem];
    for b in 0..n_blk {
        let blk = &raw[b * 34..(b + 1) * 34];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dst = &mut out[b * 32..(b + 1) * 32];
        for i in 0..32 {
            dst[i] = (blk[2 + i] as i8) as f32 * d;
        }
    }
    Ok(out)
}

// ── Bit-Exact PTQ1_0 (143) Quantizer & Packer ────────────────────────────────

fn build_ptq1_enc5() -> [u8; 243] {
    let mut lut = [0u8; 243];
    for k in 0..243usize {
        lut[k] = ((k * 256 + 242) / 243) as u8;
    }
    lut
}

fn build_ptq1_enc4() -> [u8; 81] {
    let mut lut = [0u8; 81];
    for k in 0..81usize {
        lut[k] = ((k * 256 + 80) / 81) as u8;
    }
    lut
}

/// Quantize `w_f32` (`n_elem % 128 == 0`) into bit-exact `TYPE_PTQ1_0` (28 B / 128 elems).
pub fn quantize_ptq1_0(w_f32: &[f32], iters: usize) -> Vec<u8> {
    let enc5 = build_ptq1_enc5();
    let enc4 = build_ptq1_enc4();
    let n_blk = w_f32.len() / PTQ1_GROUP_SIZE;
    let mut out = vec![0u8; n_blk * 28];
    let n_iters = iters.max(1);

    for b in 0..n_blk {
        let blk = &w_f32[b * 128..(b + 1) * 128];
        let mut mean_abs = 0.0f32;
        for &v in blk {
            mean_abs += v.abs();
        }
        let mut d = mean_abs / 128.0;
        if d < 1e-12 {
            d = 0.0;
        }
        let mut trits = [0i8; 128];
        for _ in 0..n_iters {
            let thr = 0.5 * d;
            let mut nz = 0u32;
            let mut num = 0.0f32;
            for i in 0..128 {
                let v = blk[i];
                let t = if v > thr {
                    1i8
                } else if v < -thr {
                    -1i8
                } else {
                    0i8
                };
                trits[i] = t;
                if t != 0 {
                    nz += 1;
                    num += v * (t as f32);
                }
            }
            d = if nz > 0 { num / (nz as f32) } else { 0.0 };
        }
        let dst = &mut out[b * 28..(b + 1) * 28];
        // Pack 80 trits -> 16 bytes (5 trits per byte, stride 16)
        for j in 0..16 {
            let idx = ((trits[j] + 1) as usize) * 81
                + ((trits[16 + j] + 1) as usize) * 27
                + ((trits[32 + j] + 1) as usize) * 9
                + ((trits[48 + j] + 1) as usize) * 3
                + ((trits[64 + j] + 1) as usize);
            dst[j] = enc5[idx];
        }
        // Pack 40 trits -> 8 bytes (5 trits per byte, stride 8)
        for j in 0..8 {
            let idx = ((trits[80 + j] + 1) as usize) * 81
                + ((trits[88 + j] + 1) as usize) * 27
                + ((trits[96 + j] + 1) as usize) * 9
                + ((trits[104 + j] + 1) as usize) * 3
                + ((trits[112 + j] + 1) as usize);
            dst[16 + j] = enc5[idx];
        }
        // Pack 8 trits -> 2 bytes (4 trits per byte, stride 2)
        for j in 0..2 {
            let idx = ((trits[120 + j] + 1) as usize) * 27
                + ((trits[122 + j] + 1) as usize) * 9
                + ((trits[124 + j] + 1) as usize) * 3
                + ((trits[126 + j] + 1) as usize);
            dst[24 + j] = enc4[idx];
        }
        let d_f16 = f32_to_f16(d).to_le_bytes();
        dst[26] = d_f16[0];
        dst[27] = d_f16[1];
    }
    out
}

/// Bit-exact reference unpacker for `TYPE_PTQ1_0` (used in tests & parity verification).
pub fn unpack_ptq1_0(raw: &[u8]) -> Vec<f32> {
    let n_blk = raw.len() / 28;
    let mut out = vec![0.0f32; n_blk * 128];
    let decode_byte = |byte: u8, n: usize| -> [i8; 5] {
        let mut res = [0i8; 5];
        let mut m = 1u32;
        for k in 0..n {
            let v = ((((byte as u32) * m) & 0xFF) * 3) >> 8;
            res[k] = (v as i8) - 1;
            m *= 3;
        }
        res
    };
    for b in 0..n_blk {
        let src = &raw[b * 28..(b + 1) * 28];
        let d = f16_to_f32(u16::from_le_bytes([src[26], src[27]]));
        let dst = &mut out[b * 128..(b + 1) * 128];
        for j in 0..16 {
            let t = decode_byte(src[j], 5);
            for k in 0..5 {
                dst[k * 16 + j] = (t[k] as f32) * d;
            }
        }
        for j in 0..8 {
            let t = decode_byte(src[16 + j], 5);
            for k in 0..5 {
                dst[80 + k * 8 + j] = (t[k] as f32) * d;
            }
        }
        for j in 0..2 {
            let t = decode_byte(src[24 + j], 4);
            for k in 0..4 {
                dst[120 + k * 2 + j] = (t[k] as f32) * d;
            }
        }
    }
    out
}

// ── Bit-Exact LB2 v3 HYBRID_SPARSE Factorization & Packer ────────────────────

fn pack_sign_bits(mat: &[f32], rows: usize, cols: usize) -> Vec<u8> {
    assert_eq!(cols % 32, 0);
    let words_per_row = cols / 32;
    let mut out = Vec::with_capacity(rows * words_per_row * 4);
    for r in 0..rows {
        let row = &mat[r * cols..(r + 1) * cols];
        for w in 0..words_per_row {
            let mut word = 0u32;
            for bit in 0..32 {
                if row[w * 32 + bit] >= 0.0 {
                    word |= 1u32 << bit;
                }
            }
            out.extend_from_slice(&word.to_le_bytes());
        }
    }
    out
}

pub fn pack_lb2_record(
    h: &[f32],
    g: &[f32],
    l: &[f32],
    u_sign: &[f32],
    vt_sign: &[f32],
    version: u32,
    flags: u32,
) -> Vec<u8> {
    let n_out = h.len();
    let n_in = g.len();
    let r = l.len();
    let vt_b = pack_sign_bits(vt_sign, r, n_in);
    let u_b = pack_sign_bits(u_sign, n_out, r);

    let off_h = 64u64;
    let off_g = align_up(off_h + (n_out * 2) as u64, 16);
    let off_l = align_up(off_g + (n_in * 2) as u64, 16);
    let off_vt = align_up(off_l + (r * 2) as u64, 16);
    let off_u = align_up(off_vt + vt_b.len() as u64, 16);
    let rec_bytes = align_up(off_u + u_b.len() as u64, 64) as usize;

    let mut buf = vec![0u8; rec_bytes];
    let header_words: [u32; 12] = [
        LB2_MAGIC,
        n_out as u32,
        n_in as u32,
        r as u32,
        off_h as u32,
        off_g as u32,
        off_l as u32,
        off_vt as u32,
        off_u as u32,
        rec_bytes as u32,
        version,
        flags,
    ];
    for (i, w) in header_words.iter().enumerate() {
        buf[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    for (i, &v) in h.iter().enumerate() {
        let b = f32_to_f16(v).to_le_bytes();
        buf[off_h as usize + i * 2..off_h as usize + i * 2 + 2].copy_from_slice(&b);
    }
    for (i, &v) in g.iter().enumerate() {
        let b = f32_to_f16(v).to_le_bytes();
        buf[off_g as usize + i * 2..off_g as usize + i * 2 + 2].copy_from_slice(&b);
    }
    for (i, &v) in l.iter().enumerate() {
        let b = f32_to_f16(v).to_le_bytes();
        buf[off_l as usize + i * 2..off_l as usize + i * 2 + 2].copy_from_slice(&b);
    }
    buf[off_vt as usize..off_vt as usize + vt_b.len()].copy_from_slice(&vt_b);
    buf[off_u as usize..off_u as usize + u_b.len()].copy_from_slice(&u_b);
    buf
}

/// Pure-Rust randomized low-rank binary factorization (`W ≈ diag(h) U_b diag(l) Vt_b diag(g)`).
/// Uses deterministic Rademacher sketching + Modified Gram-Schmidt + alternating `(h, g, l)` refinement.
pub fn factorize_lb2_matrix(
    w_f32: &[f32],
    n_out: usize,
    n_in: usize,
    rank: usize,
    refine_iters: usize,
) -> (Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>, Vec<f32>) {
    let r = (rank.min(n_out).min(n_in) / 32) * 32;
    assert!(r >= 32, "Effective rank {r} < 32 for shape ({n_out}, {n_in})");

    // 1. Row/col RMS equilibration
    let mut g = vec![0.0f32; n_in];
    for i in 0..n_out {
        let row = &w_f32[i * n_in..(i + 1) * n_in];
        for j in 0..n_in {
            g[j] += row[j] * row[j];
        }
    }
    for v in &mut g {
        *v = (*v / (n_out as f32)).sqrt().max(1e-6);
    }

    let mut w_eq = vec![0.0f32; n_out * n_in];
    let mut h = vec![0.0f32; n_out];
    for i in 0..n_out {
        let row = &w_f32[i * n_in..(i + 1) * n_in];
        let mut s2 = 0.0f32;
        for j in 0..n_in {
            let v = row[j] / g[j];
            w_eq[i * n_in + j] = v;
            s2 += v * v;
        }
        let hi = (s2 / (n_in as f32)).sqrt().max(1e-6);
        h[i] = hi;
        for j in 0..n_in {
            w_eq[i * n_in + j] /= hi;
        }
    }

    // 2. Deterministic Rademacher sketch Y = W_eq * Omega  [n_out, r]
    let mut q = vec![0.0f32; n_out * r];
    let mut state: u64 = 0x9E37_79B9_7F4A_7C15 ^ ((n_out as u64) << 16) ^ (n_in as u64);
    let mut omega = vec![0.0f32; n_in * r];
    for v in &mut omega {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        *v = if (state & 1) == 0 { 1.0 } else { -1.0 };
    }
    for i in 0..n_out {
        let wrow = &w_eq[i * n_in..(i + 1) * n_in];
        let qrow = &mut q[i * r..(i + 1) * r];
        for k in 0..n_in {
            let wk = wrow[k];
            let orow = &omega[k * r..(k + 1) * r];
            for j in 0..r {
                qrow[j] += wk * orow[j];
            }
        }
    }

    // Modified Gram-Schmidt on columns of Q -> orthonormal U_r [n_out, r]
    for col in 0..r {
        for prev in 0..col {
            let mut dot = 0.0f32;
            for i in 0..n_out {
                dot += q[i * r + prev] * q[i * r + col];
            }
            for i in 0..n_out {
                q[i * r + col] -= dot * q[i * r + prev];
            }
        }
        let mut norm = 0.0f32;
        for i in 0..n_out {
            let v = q[i * r + col];
            norm += v * v;
        }
        norm = norm.sqrt();
        if norm > 1e-8 {
            let inv = 1.0 / norm;
            for i in 0..n_out {
                q[i * r + col] *= inv;
            }
        }
    }

    // B = U_r^T * W_eq [r, n_in]
    let mut vt_r = vec![0.0f32; r * n_in];
    for i in 0..n_out {
        let wrow = &w_eq[i * n_in..(i + 1) * n_in];
        let qrow = &q[i * r..(i + 1) * r];
        for c in 0..r {
            let qc = qrow[c];
            let brow = &mut vt_r[c * n_in..(c + 1) * n_in];
            for j in 0..n_in {
                brow[j] += qc * wrow[j];
            }
        }
    }

    // 3. Binarize signs to {-1, +1}
    let u_b: Vec<f32> = q.iter().map(|&v| if v >= 0.0 { 1.0 } else { -1.0 }).collect();
    let vt_b: Vec<f32> = vt_r.iter().map(|&v| if v >= 0.0 { 1.0 } else { -1.0 }).collect();

    // 4. Initial latent scales l_c = sum_j (U_b^T W_eq)_{c,j} * Vt_b_{c,j} / (n_out * n_in)
    let mut l = vec![0.0f32; r];
    let inv_area = 1.0 / ((n_out * n_in) as f32);
    for c in 0..r {
        let mut acc = 0.0f32;
        let vt_row = &vt_b[c * n_in..(c + 1) * n_in];
        for i in 0..n_out {
            let uic = u_b[i * r + c];
            let wrow = &w_eq[i * n_in..(i + 1) * n_in];
            let mut dot = 0.0f32;
            for j in 0..n_in {
                dot += wrow[j] * vt_row[j];
            }
            acc += uic * dot;
        }
        l[c] = acc * inv_area;
    }

    // 5. Alternating (h, g) refinement
    let mut m_mat = vec![0.0f32; n_out * n_in];
    for _ in 0..refine_iters.max(1) {
        m_mat.fill(0.0);
        for i in 0..n_out {
            let mrow = &mut m_mat[i * n_in..(i + 1) * n_in];
            for c in 0..r {
                let s = u_b[i * r + c] * l[c];
                let vt_row = &vt_b[c * n_in..(c + 1) * n_in];
                for j in 0..n_in {
                    mrow[j] += s * vt_row[j];
                }
            }
        }
        for i in 0..n_out {
            let wrow = &w_f32[i * n_in..(i + 1) * n_in];
            let mrow = &m_mat[i * n_in..(i + 1) * n_in];
            let (mut num, mut den) = (0.0f32, 0.0f32);
            for j in 0..n_in {
                let mg = mrow[j] * g[j];
                num += wrow[j] * mg;
                den += mg * mg;
            }
            h[i] = num / den.max(1e-8);
        }
        for j in 0..n_in {
            let (mut num, mut den) = (0.0f32, 0.0f32);
            for i in 0..n_out {
                let hm = h[i] * m_mat[i * n_in + j];
                num += w_f32[i * n_in + j] * hm;
                den += hm * hm;
            }
            g[j] = num / den.max(1e-8);
        }
    }

    (h, g, l, u_b, vt_b)
}

/// Expert-by-expert low-memory `MXFP4`/`Q8_0` -> `LB2 v3 HYBRID_SPARSE` packer.
pub fn pack_lb2_v3_from_raw_lowmem(
    raw_bytes: &[u8],
    src_ggml_type: u32,
    n_experts: usize,
    n_out: usize,
    n_in: usize,
    hot_experts_per_layer: usize,
    cold_rank: usize,
    refine_iters: usize,
    ptq1_iters: usize,
) -> io::Result<Vec<u8>> {
    let n_elem = n_out * n_in;
    let exp_bytes = match src_ggml_type {
        TYPE_Q8_0 => (n_elem / 32) * 34,
        TYPE_MXFP4 => (n_elem / 32) * 17,
        other => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Unsupported routed expert ggml_type={other} (expected Q8_0=8 or MXFP4=39)"),
            ));
        }
    };
    if raw_bytes.len() != n_experts * exp_bytes {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Source byte mismatch: {} != {}", raw_bytes.len(), n_experts * exp_bytes),
        ));
    }

    let dequant_one = |eid: usize| -> io::Result<Vec<f32>> {
        let slice = &raw_bytes[eid * exp_bytes..(eid + 1) * exp_bytes];
        match src_ggml_type {
            TYPE_Q8_0 => dequant_q8_0(slice, n_elem),
            TYPE_MXFP4 => dequant_ggml_mxfp4(slice, n_elem),
            _ => unreachable!(),
        }
    };

    // Pass 1: per-expert Frobenius norm (1 expert in RAM at a time)
    let mut norms: Vec<(usize, f64)> = Vec::with_capacity(n_experts);
    for eid in 0..n_experts {
        let w = dequant_one(eid)?;
        let n2: f64 = w.iter().map(|&v| (v as f64) * (v as f64)).sum();
        norms.push((eid, n2.sqrt()));
    }
    norms.sort_by(|a, b| a.1.total_cmp(&b.1));
    let n_hot = hot_experts_per_layer.min(n_experts);
    let hot_ids: HashSet<usize> = norms[n_experts - n_hot..].iter().map(|&(id, _)| id).collect();

    let flags = LB2_FLAG_VAR_RANK | if !hot_ids.is_empty() { LB2_FLAG_HYBRID_SPARSE } else { 0 };
    let off_offsets = 64u64;
    let off_ranks = off_offsets + 8 * (n_experts as u64);
    let off_dense_slots = if !hot_ids.is_empty() {
        off_ranks + 4 * (n_experts as u64)
    } else {
        0
    };
    let header_end = if !hot_ids.is_empty() {
        off_dense_slots + 4 * (n_experts as u64)
    } else {
        off_ranks + 4 * (n_experts as u64)
    };
    let off_records = align_up(header_end, 64);

    let mut rec_offsets = vec![LB2_NO_OFFSET; n_experts];
    let mut rec_ranks = vec![0u32; n_experts];
    let mut dense_slots = vec![-1i32; n_experts];

    let mut lb2_chunks: Vec<Vec<u8>> = Vec::new();
    let mut ptq1_chunks: Vec<Vec<u8>> = Vec::new();
    let mut cur_off = off_records;
    let mut n_lb2 = 0u32;
    let mut r_max = 0u32;
    let mut next_dense_slot = 0i32;

    // Pass 2: quantize/factorize 1 expert at a time
    for eid in 0..n_experts {
        let w = dequant_one(eid)?;
        if hot_ids.contains(&eid) {
            dense_slots[eid] = next_dense_slot;
            next_dense_slot += 1;
            ptq1_chunks.push(quantize_ptq1_0(&w, ptq1_iters));
        } else if cold_rank > 0 {
            let (h, g, l, u_b, vt_b) = factorize_lb2_matrix(&w, n_out, n_in, cold_rank, refine_iters);
            let r_e = l.len() as u32;
            let rec = pack_lb2_record(&h, &g, &l, &u_b, &vt_b, LB2_VER_V3, LB2_FLAG_VAR_RANK);
            rec_offsets[eid] = cur_off;
            rec_ranks[eid] = r_e;
            cur_off += rec.len() as u64;
            lb2_chunks.push(rec);
            n_lb2 += 1;
            r_max = r_max.max(r_e);
        }
        // else (cold_rank == 0): pruned expert (rec_offsets[eid] stays LB2_NO_OFFSET, dense_slots[eid] == -1)
    }

    let off_ptq1_data = if !ptq1_chunks.is_empty() {
        align_up(cur_off, 64)
    } else {
        0
    };
    let ptq1_len: u64 = ptq1_chunks.iter().map(|c| c.len() as u64).sum();
    let total_bytes = align_up(
        if !ptq1_chunks.is_empty() {
            off_ptq1_data + ptq1_len
        } else {
            cur_off
        },
        64,
    );

    let mut out = vec![0u8; total_bytes as usize];
    let hdr_u32: [u32; 12] = [
        LB2_MAGIC,
        n_out as u32,
        n_in as u32,
        r_max,
        n_experts as u32,
        off_offsets as u32,
        off_ranks as u32,
        off_records as u32,
        n_lb2,
        off_dense_slots as u32,
        LB2_VER_V3,
        flags,
    ];
    for (i, w) in hdr_u32.iter().enumerate() {
        out[i * 4..(i + 1) * 4].copy_from_slice(&w.to_le_bytes());
    }
    out[48..56].copy_from_slice(&total_bytes.to_le_bytes());
    out[56..64].copy_from_slice(&off_ptq1_data.to_le_bytes());

    for (i, &o) in rec_offsets.iter().enumerate() {
        let p = off_offsets as usize + i * 8;
        out[p..p + 8].copy_from_slice(&o.to_le_bytes());
    }
    for (i, &rk) in rec_ranks.iter().enumerate() {
        let p = off_ranks as usize + i * 4;
        out[p..p + 4].copy_from_slice(&rk.to_le_bytes());
    }
    if !hot_ids.is_empty() {
        for (i, &slot) in dense_slots.iter().enumerate() {
            let p = off_dense_slots as usize + i * 4;
            out[p..p + 4].copy_from_slice(&slot.to_le_bytes());
        }
    }
    let mut pos = off_records as usize;
    for chunk in &lb2_chunks {
        out[pos..pos + chunk.len()].copy_from_slice(chunk);
        pos += chunk.len();
    }
    if !ptq1_chunks.is_empty() {
        let mut ppos = off_ptq1_data as usize;
        for chunk in &ptq1_chunks {
            out[ppos..ppos + chunk.len()].copy_from_slice(chunk);
            ppos += chunk.len();
        }
    }
    Ok(out)
}

// ── Zero-Staging Monotonic Sliding-Window Ring Buffer ────────────────────────

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PartManifestEntry {
    pub name: String,
    pub size: u64,
    pub url: String,
}

#[derive(Debug, Clone)]
struct IndexedPart {
    name: String,
    size: u64,
    url: String,
    start: u64,
    end: u64,
}

struct StreamShared {
    downloading: HashSet<usize>,
    failed: HashMap<usize, String>,
    queue: VecDeque<usize>,
    stop: bool,
    peak_cached_parts: usize,
    peak_cached_bytes: u64,
}

pub struct SplitPartStream {
    parts: Arc<Vec<IndexedPart>>,
    total_size: u64,
    cache_dir: PathBuf,
    prefetch: usize,
    shared: Arc<(Mutex<StreamShared>, Condvar)>,
    workers: Vec<JoinHandle<()>>,
    pos: u64,
    active_part_idx: Option<usize>,
    active_fh: Option<File>,
}

fn part_index_from_name(name: &str) -> io::Result<usize> {
    let idx = name.rfind(".part").ok_or_else(|| {
        io::Error::new(io::ErrorKind::InvalidData, format!("Non-part asset in manifest: {name}"))
    })?;
    name[idx + 5..].parse::<usize>().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Bad part index in {name}: {e}"),
        )
    })
}

fn download_part_once(
    part: &IndexedPart,
    dst: &Path,
    token_file: Option<&Path>,
) -> io::Result<()> {
    if let Ok(meta) = fs::metadata(dst) {
        if meta.len() == part.size {
            return Ok(());
        }
    }
    let tmp = dst.with_extension("part.tmp");
    if let Some(local_path) = part.url.strip_prefix("file://") {
        fs::copy(local_path, &tmp)?;
        if fs::metadata(&tmp)?.len() != part.size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Local part size mismatch for {}", part.name),
            ));
        }
        fs::rename(&tmp, dst)?;
        return Ok(());
    }

    let mut last_err = String::new();
    for attempt in 1..=6u64 {
        let mut cmd = Command::new("curl");
        cmd.args([
            "-fsSL",
            "--retry",
            "3",
            "--retry-delay",
            "2",
            "--connect-timeout",
            "15",
            "--max-time",
            "900",
            "-H",
            "Accept: application/octet-stream",
        ]);
        if let Some(tf) = token_file {
            if let Ok(tok) = fs::read_to_string(tf) {
                let t = tok.trim();
                if !t.is_empty() {
                    cmd.args(["-H", &format!("Authorization: Bearer {t}")]);
                }
            }
        }
        cmd.arg("-o").arg(&tmp).arg(&part.url);
        match cmd.output() {
            Ok(out) if out.status.success() => {
                if let Ok(meta) = fs::metadata(&tmp) {
                    if meta.len() == part.size {
                        fs::rename(&tmp, dst)?;
                        return Ok(());
                    }
                    last_err = format!("size={} != {}", meta.len(), part.size);
                }
            }
            Ok(out) => {
                last_err = format!(
                    "curl rc={:?} err={}",
                    out.status.code(),
                    String::from_utf8_lossy(&out.stderr).trim()
                );
            }
            Err(e) => last_err = e.to_string(),
        }
        thread::sleep(Duration::from_secs((2 * attempt).min(20)));
    }
    Err(io::Error::new(
        io::ErrorKind::Other,
        format!("Failed downloading {}: {last_err}", part.name),
    ))
}

impl SplitPartStream {
    pub fn new(
        mut raw_parts: Vec<PartManifestEntry>,
        cache_dir: PathBuf,
        token_file: Option<PathBuf>,
        prefetch: usize,
    ) -> io::Result<Self> {
        if raw_parts.is_empty() {
            return Err(io::Error::new(io::ErrorKind::InvalidInput, "Empty parts manifest"));
        }
        raw_parts.sort_by_key(|p| part_index_from_name(&p.name).unwrap_or(usize::MAX));
        let mut parts = Vec::with_capacity(raw_parts.len());
        let mut off = 0u64;
        for (i, p) in raw_parts.into_iter().enumerate() {
            let idx = part_index_from_name(&p.name)?;
            if idx != i {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Missing part index {i} (got {})", p.name),
                ));
            }
            let end = off + p.size;
            parts.push(IndexedPart {
                name: p.name,
                size: p.size,
                url: p.url,
                start: off,
                end,
            });
            off = end;
        }
        fs::create_dir_all(&cache_dir)?;
        let parts = Arc::new(parts);
        let shared = Arc::new((
            Mutex::new(StreamShared {
                downloading: HashSet::new(),
                failed: HashMap::new(),
                queue: VecDeque::new(),
                stop: false,
                peak_cached_parts: 0,
                peak_cached_bytes: 0,
            }),
            Condvar::new(),
        ));

        let n_workers = if prefetch == 0 { 1 } else { 2 };
        let mut workers = Vec::with_capacity(n_workers);
        for _ in 0..n_workers {
            let parts_c = Arc::clone(&parts);
            let shared_c = Arc::clone(&shared);
            let cdir = cache_dir.clone();
            let tfile = token_file.clone();
            workers.push(thread::spawn(move || loop {
                let next_idx = {
                    let (lock, cvar) = &*shared_c;
                    let mut st = lock.lock();
                    while st.queue.is_empty() && !st.stop {
                        cvar.wait(&mut st);
                    }
                    if st.stop {
                        return;
                    }
                    st.queue.pop_front()
                };
                if let Some(idx) = next_idx {
                    let dst = cdir.join(&parts_c[idx].name);
                    let res = download_part_once(&parts_c[idx], &dst, tfile.as_deref());
                    let (lock, cvar) = &*shared_c;
                    let mut st = lock.lock();
                    st.downloading.remove(&idx);
                    if let Err(e) = res {
                        st.failed.insert(idx, e.to_string());
                    }
                    cvar.notify_all();
                }
            }));
        }

        Ok(Self {
            parts,
            total_size: off,
            cache_dir,
            prefetch,
            shared,
            workers,
            pos: 0,
            active_part_idx: None,
            active_fh: None,
        })
    }

    fn record_cache_hwm(&self) {
        let mut count = 0usize;
        let mut bytes = 0u64;
        for p in self.parts.iter() {
            if let Ok(m) = fs::metadata(self.cache_dir.join(&p.name)) {
                count += 1;
                bytes += m.len();
            }
        }
        let mut st = self.shared.0.lock();
        if count > st.peak_cached_parts {
            st.peak_cached_parts = count;
        }
        if bytes > st.peak_cached_bytes {
            st.peak_cached_bytes = bytes;
        }
    }

    pub fn peak_cache_stats(&self) -> (usize, u64) {
        let st = self.shared.0.lock();
        (st.peak_cached_parts, st.peak_cached_bytes)
    }

    fn schedule(&self, idx: usize) {
        if idx >= self.parts.len() {
            return;
        }
        let dst = self.cache_dir.join(&self.parts[idx].name);
        if let Ok(m) = fs::metadata(&dst) {
            if m.len() == self.parts[idx].size {
                return;
            }
        }
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock();
        if st.downloading.contains(&idx) {
            return;
        }
        st.failed.remove(&idx);
        st.downloading.insert(idx);
        st.queue.push_back(idx);
        cvar.notify_one();
    }

    pub fn ensure_part(&self, idx: usize) -> io::Result<PathBuf> {
        let end = (idx + 1 + self.prefetch).min(self.parts.len());
        for look in idx..end {
            self.schedule(look);
        }
        let dst = self.cache_dir.join(&self.parts[idx].name);
        let expected = self.parts[idx].size;
        let (lock, cvar) = &*self.shared;
        let mut st = lock.lock();
        loop {
            if let Ok(m) = fs::metadata(&dst) {
                if m.len() == expected {
                    drop(st);
                    self.record_cache_hwm();
                    return Ok(dst);
                }
            }
            if let Some(err) = st.failed.get(&idx) {
                return Err(io::Error::new(io::ErrorKind::Other, err.clone()));
            }
            cvar.wait_for(&mut st, Duration::from_millis(250));
        }
    }

    fn evict_before(&self, keep_from_idx: usize) {
        for idx in 0..keep_from_idx {
            let p = self.cache_dir.join(&self.parts[idx].name);
            if p.exists() {
                let _ = fs::remove_file(p);
            }
        }
    }

    fn find_part(&self, pos: u64) -> io::Result<usize> {
        let (mut lo, mut hi) = (0usize, self.parts.len());
        while lo < hi {
            let mid = (lo + hi) / 2;
            let p = &self.parts[mid];
            if pos < p.start {
                hi = mid;
            } else if pos >= p.end {
                lo = mid + 1;
            } else {
                return Ok(mid);
            }
        }
        Err(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            format!("Position {pos} out of range (total={})", self.total_size),
        ))
    }

    pub fn seek(&mut self, pos: u64) -> io::Result<()> {
        if pos > self.total_size {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!("Invalid seek {pos} > {}", self.total_size),
            ));
        }
        self.pos = pos;
        if pos < self.total_size {
            let pidx = self.find_part(pos)?;
            if self.active_part_idx != Some(pidx) {
                self.active_fh = None;
                self.active_part_idx = None;
            }
            self.evict_before(pidx);
        }
        Ok(())
    }

    pub fn read_exact(&mut self, nbytes: usize) -> io::Result<Vec<u8>> {
        let mut buf = vec![0u8; nbytes];
        let mut got = 0usize;
        while got < nbytes {
            let pidx = self.find_part(self.pos)?;
            if self.active_part_idx != Some(pidx) || self.active_fh.is_none() {
                self.active_fh = None;
                self.evict_before(pidx);
                let ppath = self.ensure_part(pidx)?;
                self.active_fh = Some(File::open(ppath)?);
                self.active_part_idx = Some(pidx);
            }
            let part = &self.parts[pidx];
            let in_part = self.pos - part.start;
            let avail = (part.end - self.pos) as usize;
            let take = (nbytes - got).min(avail);
            let fh = self.active_fh.as_mut().unwrap();
            fh.seek(SeekFrom::Start(in_part))?;
            fh.read_exact(&mut buf[got..got + take])?;
            got += take;
            self.pos += take as u64;
        }
        Ok(buf)
    }

    pub fn stream_copy<W: Write>(&mut self, mut nbytes: u64, fout: &mut W) -> io::Result<()> {
        let chunk_max: u64 = 16 * 1024 * 1024;
        while nbytes > 0 {
            let take = nbytes.min(chunk_max) as usize;
            let chunk = self.read_exact(take)?;
            fout.write_all(&chunk)?;
            nbytes -= take as u64;
        }
        Ok(())
    }
}

impl Drop for SplitPartStream {
    fn drop(&mut self) {
        self.active_fh = None;
        {
            let (lock, cvar) = &*self.shared;
            let mut st = lock.lock();
            st.stop = true;
            cvar.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

// ── End-to-End Streaming Quantization Pipeline ───────────────────────────────

#[derive(Debug, Clone)]
pub struct QuantStreamConfig {
    pub parts_json: PathBuf,
    pub token_file: Option<PathBuf>,
    pub cache_dir: PathBuf,
    pub output_gguf: PathBuf,
    pub hot_experts: usize,
    pub cold_rank: usize,
    pub refine_iters: usize,
    pub ptq1_iters: usize,
    pub prefetch: usize,
    pub resume: bool,
    pub max_tensors_stop: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantStreamState {
    pub next_idx: usize,
    pub data_base: u64,
    pub total_out_bytes: u64,
    pub last_tensor: String,
    pub written_gib: f64,
    pub elapsed_s: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantStreamManifest {
    pub mode: String,
    pub output_gguf: String,
    pub output_bytes: u64,
    pub total_tensors: usize,
    pub quantized_routed_tensors: usize,
    pub engram_tensors_preserved: usize,
    pub protected_preserved_tensors: usize,
    pub hot_experts_per_layer: usize,
    pub cold_rank: usize,
    pub peak_cached_parts: usize,
    pub peak_cached_bytes: u64,
    pub elapsed_s: f64,
}

pub fn run_quant_stream(cfg: &QuantStreamConfig) -> io::Result<QuantStreamManifest> {
    let t0 = Instant::now();
    let raw_parts: Vec<PartManifestEntry> =
        serde_json::from_str(&fs::read_to_string(&cfg.parts_json)?)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;

    if let Some(parent) = cfg.output_gguf.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let state_path = cfg.output_gguf.with_extension("state.json");
    let header_cache = cfg.output_gguf.with_extension("part0.hdr");

    let mut stream = SplitPartStream::new(
        raw_parts,
        cfg.cache_dir.clone(),
        cfg.token_file.clone(),
        cfg.prefetch,
    )?;

    // 1. Parse GGUF v3 header from part0 (cached locally so resumes never re-fetch part0)
    let hdr_bytes = if header_cache.exists() {
        fs::read(&header_cache)?
    } else {
        let p0 = stream.ensure_part(0)?;
        let mut f = File::open(p0)?;
        let len = f.metadata()?.len().min(16 * 1024 * 1024) as usize;
        let mut b = vec![0u8; len];
        f.read_exact(&mut b)?;
        fs::write(&header_cache, &b)?;
        b
    };

    let parsed = parse_gguf_header(&hdr_bytes)?;
    let (specs, out_hdr, data_base, total_out_bytes) =
        plan_output_layout(&parsed, cfg.hot_experts as u64, cfg.cold_rank as u64);

    let mut n_routed = 0usize;
    let mut n_engram = 0usize;
    let mut n_protected = 0usize;
    for sp in &specs {
        if sp.is_routed {
            n_routed += 1;
        } else {
            if sp.src.name.to_ascii_lowercase().contains("engram") {
                n_engram += 1;
            }
            n_protected += 1;
        }
    }

    let mut start_idx = 0usize;
    if cfg.resume && state_path.exists() && cfg.output_gguf.exists() {
        if let Ok(raw_st) = fs::read_to_string(&state_path) {
            if let Ok(st) = serde_json::from_str::<QuantStreamState>(&raw_st) {
                if st.data_base == data_base && st.total_out_bytes == total_out_bytes {
                    start_idx = st.next_idx;
                }
            }
        }
    }

    let mut fout = if start_idx > 0 && cfg.output_gguf.exists() {
        OpenOptions::new().read(true).write(true).open(&cfg.output_gguf)?
    } else {
        File::create(&cfg.output_gguf)?
    };

    if start_idx == 0 {
        fout.seek(SeekFrom::Start(0))?;
        fout.write_all(&out_hdr)?;
        fout.flush()?;
        let init_st = QuantStreamState {
            next_idx: 0,
            data_base,
            total_out_bytes,
            last_tensor: String::new(),
            written_gib: 0.0,
            elapsed_s: 0.0,
        };
        fs::write(&state_path, serde_json::to_string_pretty(&init_st).unwrap())?;
    }

    let limit = cfg.max_tensors_stop.unwrap_or(specs.len()).min(specs.len());
    for idx in start_idx..limit {
        let sp = &specs[idx];
        let expected_pos = data_base + sp.out_rel_offset;
        fout.seek(SeekFrom::Start(expected_pos))?;

        let src_pos = sp.src.data_start + sp.src.rel_offset;
        stream.seek(src_pos)?;

        let out_len = if !sp.is_routed {
            stream.stream_copy(sp.src.nbytes, &mut fout)?;
            sp.src.nbytes
        } else {
            let (n_in, n_out, n_exp) = (
                sp.src.dims[0] as usize,
                sp.src.dims[1] as usize,
                sp.src.dims[2] as usize,
            );
            let raw_src = stream.read_exact(sp.src.nbytes as usize)?;
            let blob = pack_lb2_v3_from_raw_lowmem(
                &raw_src,
                sp.src.ggml_type,
                n_exp,
                n_out,
                n_in,
                cfg.hot_experts,
                cfg.cold_rank,
                cfg.refine_iters,
                cfg.ptq1_iters,
            )?;
            if blob.len() as u64 != sp.out_nbytes {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Size mismatch {}: {} != {}", sp.src.name, blob.len(), sp.out_nbytes),
                ));
            }
            fout.write_all(&blob)?;
            blob.len() as u64
        };

        let next_pos = data_base + align_up(sp.out_rel_offset + out_len, GGUF_ALIGNMENT);
        let cur_pos = fout.stream_position()?;
        if next_pos > cur_pos {
            let pad = vec![0u8; (next_pos - cur_pos) as usize];
            fout.write_all(&pad)?;
        }

        if sp.is_routed || (idx % 25 == 0) || (idx + 1 == limit) {
            fout.flush()?;
            let st = QuantStreamState {
                next_idx: idx + 1,
                data_base,
                total_out_bytes,
                last_tensor: sp.src.name.clone(),
                written_gib: (fout.stream_position()? as f64) / (1024.0 * 1024.0 * 1024.0),
                elapsed_s: t0.elapsed().as_secs_f64(),
            };
            fs::write(&state_path, serde_json::to_string_pretty(&st).unwrap())?;
        }
    }

    fout.flush()?;
    let final_bytes = fs::metadata(&cfg.output_gguf)?.len();
    let (peak_parts, peak_bytes) = stream.peak_cache_stats();
    let manifest = QuantStreamManifest {
        mode: "lb2_sub1bit".to_string(),
        output_gguf: cfg.output_gguf.display().to_string(),
        output_bytes: final_bytes,
        total_tensors: specs.len(),
        quantized_routed_tensors: n_routed,
        engram_tensors_preserved: n_engram,
        protected_preserved_tensors: n_protected,
        hot_experts_per_layer: cfg.hot_experts,
        cold_rank: cfg.cold_rank,
        peak_cached_parts: peak_parts,
        peak_cached_bytes: peak_bytes,
        elapsed_s: t0.elapsed().as_secs_f64(),
    };
    let manifest_path = cfg.output_gguf.with_extension("gguf.manifest.json");
    fs::write(&manifest_path, serde_json::to_string_pretty(&manifest).unwrap())?;
    Ok(manifest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicBool, Ordering};

    #[test]
    fn test_mxfp4_bit_exact_dequant() {
        // Block: e=128 (d=1.0), qs=[0x12, ...] -> low nibble 2 -> +2.0 at idx 0, high nibble 1 -> +1.0 at idx 16
        let mut raw = [0u8; 17];
        raw[0] = 128; // 2^(128-128) = 1.0
        raw[1] = 0x92; // low=2 (+2.0), high=9 (-1.0)
        raw[2] = 0xF7; // low=7 (+12.0), high=15 (-12.0)
        let out = dequant_ggml_mxfp4(&raw, 32).unwrap();
        assert_eq!(out[0], 2.0);
        assert_eq!(out[16], -1.0);
        assert_eq!(out[1], 12.0);
        assert_eq!(out[17], -12.0);
        assert_eq!(out[2], 0.0);
    }

    #[test]
    fn test_ptq1_0_roundtrip_fidelity() {
        let mut w = vec![0.0f32; 256];
        for i in 0..256 {
            w[i] = match i % 3 {
                0 => 1.5,
                1 => -1.5,
                _ => 0.0,
            };
        }
        let packed = quantize_ptq1_0(&w, 3);
        assert_eq!(packed.len(), 56); // 2 * 28B
        let unpacked = unpack_ptq1_0(&packed);
        for (a, b) in w.iter().zip(unpacked.iter()) {
            assert!((a - b).abs() < 1e-2, "mismatch: {a} vs {b}");
        }
    }

    fn build_synthetic_gguf(engram_payload: &[u8]) -> Vec<u8> {
        // 3 tensors:
        //  0: blk.0.ffn_gate_exps.weight [128, 64, 4] TYPE_MXFP4 (39)
        //  1: blk.0.engram_table.weight  [64, 4]      TYPE_Q8_0 (8)
        //  2: blk.0.attn_norm.weight     [64]         TYPE_F32 (0)
        let routed_dims = [128u64, 64, 4];
        let routed_nbytes = tensor_nbytes(TYPE_MXFP4, &routed_dims).unwrap();
        let engram_dims = [64u64, 4];
        let engram_nbytes = tensor_nbytes(TYPE_Q8_0, &engram_dims).unwrap();
        assert_eq!(engram_payload.len() as u64, engram_nbytes);
        let norm_dims = [64u64];
        let norm_nbytes = tensor_nbytes(TYPE_F32, &norm_dims).unwrap();

        let off0 = 0u64;
        let off1 = align_up(off0 + routed_nbytes, GGUF_ALIGNMENT);
        let off2 = align_up(off1 + engram_nbytes, GGUF_ALIGNMENT);
        let total_data = align_up(off2 + norm_nbytes, GGUF_ALIGNMENT);

        let mut hdr = Vec::new();
        hdr.extend_from_slice(GGUF_MAGIC);
        hdr.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        hdr.extend_from_slice(&3u64.to_le_bytes()); // tensor_count
        hdr.extend_from_slice(&0u64.to_le_bytes()); // kv_count

        let add_info = |h: &mut Vec<u8>, name: &str, dims: &[u64], ty: u32, off: u64| {
            h.extend_from_slice(&(name.len() as u64).to_le_bytes());
            h.extend_from_slice(name.as_bytes());
            h.extend_from_slice(&(dims.len() as u32).to_le_bytes());
            for &d in dims {
                h.extend_from_slice(&d.to_le_bytes());
            }
            h.extend_from_slice(&ty.to_le_bytes());
            h.extend_from_slice(&off.to_le_bytes());
        };
        add_info(&mut hdr, "blk.0.ffn_gate_exps.weight", &routed_dims, TYPE_MXFP4, off0);
        add_info(&mut hdr, "blk.0.engram_table.weight", &engram_dims, TYPE_Q8_0, off1);
        add_info(&mut hdr, "blk.0.attn_norm.weight", &norm_dims, TYPE_F32, off2);

        let data_base = align_up(hdr.len() as u64, GGUF_ALIGNMENT) as usize;
        hdr.resize(data_base + total_data as usize, 0);

        // Fill MXFP4 routed tensor with deterministic non-zero blocks (hot expert 3 has larger scale)
        for eid in 0..4usize {
            let exp_blks = (128 * 64) / 32;
            let base = data_base + off0 as usize + eid * exp_blks * 17;
            let e_scale = if eid == 3 { 130u8 } else { 127u8 };
            for b in 0..exp_blks {
                hdr[base + b * 17] = e_scale;
                for j in 0..16 {
                    hdr[base + b * 17 + 1 + j] = (((b + j + eid) as u8 & 0x07) << 4) | (((b + j + 1) as u8) & 0x07);
                }
            }
        }
        // Copy verbatim Engram payload
        hdr[data_base + off1 as usize..data_base + off1 as usize + engram_payload.len()]
            .copy_from_slice(engram_payload);
        // Fill norm payload
        for i in 0..64usize {
            let v = (1.0f32 + i as f32 * 0.01).to_le_bytes();
            let p = data_base + off2 as usize + i * 4;
            hdr[p..p + 4].copy_from_slice(&v);
        }
        hdr
    }

    #[test]
    fn test_http_sliding_window_zero_staging_and_resume() {
        let engram_bytes: Vec<u8> = (0..(256 / 32) * 34).map(|i| (i * 13 + 7) as u8).collect();
        let src_gguf = build_synthetic_gguf(&engram_bytes);

        // Split synthetic GGUF into 4 parts served over a real local HTTP server
        let chunk_sz = (src_gguf.len() + 3) / 4;
        let parts_data: Vec<Vec<u8>> = src_gguf.chunks(chunk_sz).map(|c| c.to_vec()).collect();
        assert_eq!(parts_data.len(), 4);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_c = Arc::clone(&stop);
        let parts_srv = parts_data.clone();

        let srv_handle = thread::spawn(move || {
            while !stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut stream, _)) => {
                        let mut req = [0u8; 1024];
                        let n = stream.read(&mut req).unwrap_or(0);
                        let req_str = String::from_utf8_lossy(&req[..n]);
                        let path = req_str
                            .lines()
                            .next()
                            .and_then(|l| l.split_whitespace().nth(1))
                            .unwrap_or("/");
                        if let Some(pidx) = path.strip_prefix("/model.gguf.part").and_then(|s| s.parse::<usize>().ok()) {
                            if let Some(body) = parts_srv.get(pidx) {
                                let resp = format!(
                                    "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                                    body.len()
                                );
                                let _ = stream.write_all(resp.as_bytes());
                                let _ = stream.write_all(body);
                            }
                        }
                    }
                    Err(ref e) if e.kind() == io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let tmp_dir = std::env::temp_dir().join(format!("awzeal_qs_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp_dir);
        fs::create_dir_all(&tmp_dir).unwrap();

        let manifest_entries: Vec<PartManifestEntry> = parts_data
            .iter()
            .enumerate()
            .map(|(i, b)| PartManifestEntry {
                name: format!("model.gguf.part{i}"),
                size: b.len() as u64,
                url: format!("http://{addr}/model.gguf.part{i}"),
            })
            .collect();
        let parts_json = tmp_dir.join("parts.json");
        fs::write(&parts_json, serde_json::to_string_pretty(&manifest_entries).unwrap()).unwrap();

        // Step 1: Run partial (stop after tensor 1) to prove --resume works
        let out_gguf = tmp_dir.join("out.gguf");
        let cfg_partial = QuantStreamConfig {
            parts_json: parts_json.clone(),
            token_file: None,
            cache_dir: tmp_dir.join("cache"),
            output_gguf: out_gguf.clone(),
            hot_experts: 1,
            cold_rank: 32,
            refine_iters: 2,
            ptq1_iters: 2,
            prefetch: 0, // strict 1-part window -> peak_cached_parts <= 2 (never all 4!)
            resume: false,
            max_tensors_stop: Some(1),
        };
        let _ = run_quant_stream(&cfg_partial).unwrap();

        // Step 2: Resume to completion
        let mut cfg_resume = cfg_partial.clone();
        cfg_resume.resume = true;
        cfg_resume.max_tensors_stop = None;
        let res = run_quant_stream(&cfg_resume).unwrap();

        stop.store(true, Ordering::Relaxed);
        let _ = srv_handle.join();

        assert_eq!(res.total_tensors, 3);
        assert_eq!(res.quantized_routed_tensors, 1);
        assert_eq!(res.engram_tensors_preserved, 1);
        assert_eq!(res.protected_preserved_tensors, 2);
        assert!(
            res.peak_cached_parts <= 2,
            "Zero-staging violated: peak_cached_parts={} (expected <= 2 of 4)",
            res.peak_cached_parts
        );

        // Verify output GGUF v3 parses cleanly and preserves Engram byte-for-byte
        let out_bytes = fs::read(&out_gguf).unwrap();
        let out_hdr = parse_gguf_header(&out_bytes).unwrap();
        assert_eq!(out_hdr.entries.len(), 3);

        let routed_ent = out_hdr.entries.iter().find(|e| e.name == "blk.0.ffn_gate_exps.weight").unwrap();
        assert_eq!(routed_ent.ggml_type, TYPE_LB2_BIN);
        let lb2_off = (routed_ent.data_start + routed_ent.rel_offset) as usize;
        let magic = u32::from_le_bytes(out_bytes[lb2_off..lb2_off + 4].try_into().unwrap());
        assert_eq!(magic, LB2_MAGIC);
        let ver = u32::from_le_bytes(out_bytes[lb2_off + 40..lb2_off + 44].try_into().unwrap());
        assert_eq!(ver, LB2_VER_V3);
        let flags = u32::from_le_bytes(out_bytes[lb2_off + 44..lb2_off + 48].try_into().unwrap());
        assert_eq!(flags, LB2_FLAG_VAR_RANK | LB2_FLAG_HYBRID_SPARSE);

        let engram_ent = out_hdr.entries.iter().find(|e| e.name == "blk.0.engram_table.weight").unwrap();
        assert_eq!(engram_ent.ggml_type, TYPE_Q8_0);
        let eo = (engram_ent.data_start + engram_ent.rel_offset) as usize;
        assert_eq!(&out_bytes[eo..eo + engram_bytes.len()], &engram_bytes[..]);

        let _ = fs::remove_dir_all(&tmp_dir);
    }
}
