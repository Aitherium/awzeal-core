#![no_std]

//! Zero-dependency `#![no_std]` pure-CPU hot kernels extracted from AitherOS / awzeal
//! for micro-architectural profiling under `psemu` + unikernel (`UK`) + `pathdb`:
//!
//! 1. `mrl64_*`: 64-dim Matryoshka FNV-1a trigram embedding & cosine-delta wake-gate
//!    arena scan (extracted from `awzeal-mux`).
//! 2. `ptq1_0_*`: Bit-exact `TYPE_PTQ1_0` (28 B / 128 elems) iterative ternary
//!    quantizer, base-3 LUT packer, and unpacker (extracted from `zeal-quant-stream`).
//! 3. `mxfp4_dequant_slice`: Bit-exact GGML `MXFP4` (type 39, 17 B / 32 elems)
//!    nibble dequantizer (extracted from `zeal-quant-stream`).

pub const MRL_DIM: usize = 64;
pub const PTQ1_GROUP_SIZE: usize = 128;
pub const PTQ1_BLOCK_BYTES: usize = 28;
pub const MXFP4_GROUP_SIZE: usize = 32;
pub const MXFP4_BLOCK_BYTES: usize = 17;

#[inline]
fn abs_f32(v: f32) -> f32 {
    f32::from_bits(v.to_bits() & 0x7FFF_FFFF)
}

/// `#![no_std]` fast IEEE-754 inverse square root (Quake initial guess + 2 Newton steps,
/// accurate to ~1 ULP for normal positive `f32`).
#[inline]
fn rsqrt_f32(x: f32) -> f32 {
    let half = 0.5f32 * x;
    let i = 0x5f37_5a86u32.wrapping_sub(x.to_bits() >> 1);
    let mut y = f32::from_bits(i);
    y = y * (1.5f32 - half * y * y);
    y = y * (1.5f32 - half * y * y);
    y = y * (1.5f32 - half * y * y);
    y
}

// ── 1. MRL-64 Wake-Gate Kernel (from awzeal-mux) ─────────────────────────────

#[inline]
pub fn mrl64_embed(bytes: &[u8]) -> [f32; MRL_DIM] {
    let mut v = [0.0f32; MRL_DIM];
    if bytes.is_empty() {
        return v;
    }
    for i in 0..bytes.len() {
        let b0 = bytes[i] as u64;
        let b1 = if i + 1 < bytes.len() { bytes[i + 1] as u64 } else { 0 };
        let b2 = if i + 2 < bytes.len() { bytes[i + 2] as u64 } else { 0 };
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        h ^= b0;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= b1;
        h = h.wrapping_mul(0x0100_0000_01b3);
        h ^= b2;
        h = h.wrapping_mul(0x0100_0000_01b3);
        let idx = (h as usize) & (MRL_DIM - 1);
        let sign = if ((h >> 6) & 1) == 0 { 1.0f32 } else { -1.0f32 };
        v[idx] += sign;
    }
    let mut norm_sq = 0.0f32;
    for &x in &v {
        norm_sq += x * x;
    }
    if norm_sq > 1e-12 {
        let inv = rsqrt_f32(norm_sq);
        for x in &mut v {
            *x *= inv;
        }
    }
    v
}

#[inline]
pub fn cosine_delta_64(a: &[f32; MRL_DIM], b: &[f32; MRL_DIM]) -> f32 {
    let mut dot = 0.0f32;
    for i in 0..MRL_DIM {
        dot += a[i] * b[i];
    }
    let delta = 1.0f32 - dot;
    if delta < 0.0 {
        0.0
    } else if delta > 2.0 {
        2.0
    } else {
        delta
    }
}

/// Scan `n` neurons laid out contiguously in `prev` and `curr` (`n * 64` f32s each),
/// returning `(woken_count, delta_checksum)` for neurons with `cosine_delta >= threshold`.
#[inline(never)]
pub fn mrl64_wake_gate_scan(prev: &[f32], curr: &[f32], threshold: f32) -> (u64, f32) {
    let n = prev.len().min(curr.len()) / MRL_DIM;
    let mut woken = 0u64;
    let mut acc = 0.0f32;
    for i in 0..n {
        let off = i * MRL_DIM;
        let a = &prev[off..off + MRL_DIM];
        let b = &curr[off..off + MRL_DIM];
        let mut dot = 0.0f32;
        for k in 0..MRL_DIM {
            dot += a[k] * b[k];
        }
        let delta = 1.0f32 - dot;
        if delta >= threshold {
            woken += 1;
            acc += delta;
        }
    }
    (woken, acc)
}

// ── IEEE-754 F16 Helpers (bit-exact with zeal-quant-stream) ──────────────────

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

// ── 2. PTQ1_0 Ternary Quantizer & Packer (from zeal-quant-stream) ────────────

pub const fn build_ptq1_enc5() -> [u8; 243] {
    let mut lut = [0u8; 243];
    let mut k = 0usize;
    while k < 243 {
        lut[k] = ((k * 256 + 242) / 243) as u8;
        k += 1;
    }
    lut
}

pub const fn build_ptq1_enc4() -> [u8; 81] {
    let mut lut = [0u8; 81];
    let mut k = 0usize;
    while k < 81 {
        lut[k] = ((k * 256 + 80) / 81) as u8;
        k += 1;
    }
    lut
}

const PTQ1_ENC5: [u8; 243] = build_ptq1_enc5();
const PTQ1_ENC4: [u8; 81] = build_ptq1_enc4();

/// Zero-alloc slice quantizer for `TYPE_PTQ1_0` (28 B per 128 f32 elements).
#[inline(never)]
pub fn ptq1_0_quantize_slice(w_f32: &[f32], out: &mut [u8], iters: usize) -> usize {
    let n_blk = (w_f32.len() / PTQ1_GROUP_SIZE).min(out.len() / PTQ1_BLOCK_BYTES);
    let n_iters = if iters == 0 { 1 } else { iters };

    for b in 0..n_blk {
        let blk = &w_f32[b * 128..(b + 1) * 128];
        let mut mean_abs = 0.0f32;
        for &v in blk {
            mean_abs += abs_f32(v);
        }
        let mut d = mean_abs * (1.0f32 / 128.0f32);
        if d < 1e-12 {
            d = 0.0;
        }
        let mut trits = [0i8; 128];
        for _ in 0..n_iters {
            let thr = 0.5f32 * d;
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
        for j in 0..16 {
            let idx = ((trits[j] + 1) as usize) * 81
                + ((trits[16 + j] + 1) as usize) * 27
                + ((trits[32 + j] + 1) as usize) * 9
                + ((trits[48 + j] + 1) as usize) * 3
                + ((trits[64 + j] + 1) as usize);
            dst[j] = PTQ1_ENC5[idx];
        }
        for j in 0..8 {
            let idx = ((trits[80 + j] + 1) as usize) * 81
                + ((trits[88 + j] + 1) as usize) * 27
                + ((trits[96 + j] + 1) as usize) * 9
                + ((trits[104 + j] + 1) as usize) * 3
                + ((trits[112 + j] + 1) as usize);
            dst[16 + j] = PTQ1_ENC5[idx];
        }
        for j in 0..2 {
            let idx = ((trits[120 + j] + 1) as usize) * 27
                + ((trits[122 + j] + 1) as usize) * 9
                + ((trits[124 + j] + 1) as usize) * 3
                + ((trits[126 + j] + 1) as usize);
            dst[24 + j] = PTQ1_ENC4[idx];
        }
        let d_f16 = f32_to_f16(d).to_le_bytes();
        dst[26] = d_f16[0];
        dst[27] = d_f16[1];
    }
    n_blk * PTQ1_BLOCK_BYTES
}

/// Zero-alloc slice unpacker for `TYPE_PTQ1_0`.
#[inline(never)]
pub fn ptq1_0_unpack_slice(raw: &[u8], out: &mut [f32]) -> usize {
    let n_blk = (raw.len() / PTQ1_BLOCK_BYTES).min(out.len() / PTQ1_GROUP_SIZE);
    for b in 0..n_blk {
        let src = &raw[b * 28..(b + 1) * 28];
        let d = f16_to_f32(u16::from_le_bytes([src[26], src[27]]));
        let dst = &mut out[b * 128..(b + 1) * 128];
        for j in 0..16 {
            let byte = src[j] as u32;
            let mut m = 1u32;
            for k in 0..5 {
                let v = (((byte * m) & 0xFF) * 3) >> 8;
                dst[k * 16 + j] = ((v as i8 - 1) as f32) * d;
                m *= 3;
            }
        }
        for j in 0..8 {
            let byte = src[16 + j] as u32;
            let mut m = 1u32;
            for k in 0..5 {
                let v = (((byte * m) & 0xFF) * 3) >> 8;
                dst[80 + k * 8 + j] = ((v as i8 - 1) as f32) * d;
                m *= 3;
            }
        }
        for j in 0..2 {
            let byte = src[24 + j] as u32;
            let mut m = 1u32;
            for k in 0..4 {
                let v = (((byte * m) & 0xFF) * 3) >> 8;
                dst[120 + k * 2 + j] = ((v as i8 - 1) as f32) * d;
                m *= 3;
            }
        }
    }
    n_blk * PTQ1_GROUP_SIZE
}

// ── 3. GGML MXFP4 Dequantizer (from zeal-quant-stream) ───────────────────────

const GGML_KVALUES_MXFP4: [f32; 16] = [
    0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0,
];

#[inline]
fn ggml_e8m0_to_fp32_half(e: u8) -> f32 {
    match e {
        0 => f32::from_bits(0x0040_0000),
        1 => f32::from_bits(0x0080_0000),
        255 => 0.0,
        v => f32::from_bits(((v as u32) - 1) << 23),
    }
}

/// Zero-alloc slice dequantizer for GGML `MXFP4` (type 39, 17 B per 32 elements).
#[inline(never)]
pub fn mxfp4_dequant_slice(raw: &[u8], out: &mut [f32]) -> usize {
    let n_blk = (raw.len() / MXFP4_BLOCK_BYTES).min(out.len() / MXFP4_GROUP_SIZE);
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
    n_blk * MXFP4_GROUP_SIZE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_f16_roundtrip() {
        for &x in &[0.0f32, 1.0, -1.0, 0.5, 3.25, -42.5, 0.0009765625] {
            let h = f32_to_f16(x);
            let y = f16_to_f32(h);
            assert!(abs_f32(x - y) <= 1e-3, "x={x} y={y}");
        }
    }

    #[test]
    fn test_mrl64_wake_gate() {
        let base = mrl64_embed(b"nominal host telemetry cpu=12% mem=48% gpu=ok");
        let alert = mrl64_embed(b"ALERT critical anomaly spike cpu=99% mem=96% thermal=92C");
        assert!(cosine_delta_64(&base, &base) < 1e-4);
        assert!(cosine_delta_64(&base, &alert) > 0.25);

        let mut prev = [0.0f32; MRL_DIM * 8];
        let mut curr = [0.0f32; MRL_DIM * 8];
        for i in 0..8 {
            prev[i * MRL_DIM..(i + 1) * MRL_DIM].copy_from_slice(&base);
            curr[i * MRL_DIM..(i + 1) * MRL_DIM].copy_from_slice(&base);
        }
        curr[3 * MRL_DIM..4 * MRL_DIM].copy_from_slice(&alert);
        curr[7 * MRL_DIM..8 * MRL_DIM].copy_from_slice(&alert);
        let (woken, acc) = mrl64_wake_gate_scan(&prev, &curr, 0.20);
        assert_eq!(woken, 2);
        assert!(acc > 0.5);
    }

    #[test]
    fn test_ptq1_0_roundtrip_trits() {
        let mut w = [0.0f32; 256];
        for i in 0..256 {
            w[i] = match i % 3 {
                0 => 1.5,
                1 => -1.5,
                _ => 0.0,
            };
        }
        let mut packed = [0u8; 56];
        let n_b = ptq1_0_quantize_slice(&w, &mut packed, 3);
        assert_eq!(n_b, 56);
        let mut unpacked = [0.0f32; 256];
        let n_e = ptq1_0_unpack_slice(&packed, &mut unpacked);
        assert_eq!(n_e, 256);
        for i in 0..256 {
            assert!(abs_f32(w[i] - unpacked[i]) < 1e-2, "idx={i} w={} u={}", w[i], unpacked[i]);
        }
    }

    #[test]
    fn test_mxfp4_dequant() {
        // e = 128 -> scale = 2^0 = 1.0 (e - 128 = 0, biased exp 127)
        let mut blk = [0u8; 17];
        blk[0] = 128;
        blk[1] = 0x91; // low=1 (+1.0), high=9 (-1.0)
        blk[2] = 0xF7; // low=7 (+12.0), high=15 (-12.0)
        let mut out = [0.0f32; 32];
        let n = mxfp4_dequant_slice(&blk, &mut out);
        assert_eq!(n, 32);
        assert_eq!(out[0], 1.0);
        assert_eq!(out[16], -1.0);
        assert_eq!(out[1], 12.0);
        assert_eq!(out[17], -12.0);
    }
}
