// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
// awzeal-core Vulkan 1.1+ Compute MoE kernel (v2) for AitherZeal-35B / Qwen4-35B-A3B:
//   - op = 0: Fused expert Gate+Up+SwiGLU -> out_buf[(b * top_k + slot) * M + row]
//   - op = 1: Fused weighted Down-Projection + accumulate -> out_buf[b * M + row]
//   - op = 2: GPU Q8_0 activation quantizer: src_f32[M, K] -> act_d[M, K/32] + act_qs[M, K/4]
//   - Uses 32-byte Vulkan push constants, 4 rows/workgroup (128 threads), vectorized
//     dot(unpack4xI8(a), unpack4xI8(b)), and Vulkan 1.1 subgroupAdd/subgroupMax fast paths
//     (zero reduction barriers on 32-wide NVIDIA/AMD/Apple; portable fallback on llvmpipe).
//   - Supports PTQ1_0 (143), PQ2_0 (142), and Q8_0 (8).

struct MoeParams {
    op     : u32,   // 0 = gate+up+silu, 1 = weighted down+accum, 2 = quant_act_q8
    w_type : u32,   // 8 = Q8_0, 142 = PQ2_0, 143 = PTQ1_0
    B      : u32,   // batch tokens
    top_k  : u32,   // active experts per token (1..=32)
    M      : u32,   // rows (inter for op=0, H for op=1, n_rows for op=2)
    K      : u32,   // cols (H for op=0, inter for op=1, K for op=2)
    flags  : u32,   // bit 0: accumulate (+=) on op=1
    _pad   : u32,
};

var<push_constant> p : MoeParams;

@group(0) @binding(0) var<storage, read>       w_a      : array<u32>;
@group(0) @binding(1) var<storage, read>       w_b      : array<u32>;
@group(0) @binding(2) var<storage, read_write> act_d    : array<u32>;
@group(0) @binding(3) var<storage, read_write> act_qs   : array<u32>;
@group(0) @binding(4) var<storage, read>       topk_ids : array<i32>;
@group(0) @binding(5) var<storage, read>       topk_w   : array<f32>;
@group(0) @binding(6) var<storage, read>       src_f32  : array<f32>;
@group(0) @binding(7) var<storage, read_write> out_buf  : array<f32>;

var<workgroup> s_a : array<f32, 128>;
var<workgroup> s_b : array<f32, 128>;
var<workgroup> s_q : array<u32, 128>;

fn d1_f16(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

fn ld_u16_a(half_idx: u32) -> u32 {
    let word = w_a[half_idx >> 1u];
    return (word >> ((half_idx & 1u) * 16u)) & 0xFFFFu;
}

fn ld_u32_a(half_idx: u32) -> u32 {
    return ld_u16_a(half_idx) | (ld_u16_a(half_idx + 1u) << 16u);
}

fn ld_u16_b(half_idx: u32) -> u32 {
    let word = w_b[half_idx >> 1u];
    return (word >> ((half_idx & 1u) * 16u)) & 0xFFFFu;
}

fn ld_u32_b(half_idx: u32) -> u32 {
    return ld_u16_b(half_idx) | (ld_u16_b(half_idx + 1u) << 16u);
}

fn dp4a_s8(a: u32, b: u32, acc: i32) -> i32 {
    return acc + dot(unpack4xI8(a), unpack4xI8(b));
}

fn trits4_dp4a(ev: u32, od: u32, p3: u32) -> u32 {
    let e = ((ev * p3) & 0x00FF00FFu) * 3u;
    let o = ((od * p3) & 0x00FF00FFu) * 3u;
    let b0 = ((e >> 8u) & 0xFFu) - 1u;
    let b1 = ((o >> 8u) & 0xFFu) - 1u;
    let b2 = ((e >> 24u) & 0xFFu) - 1u;
    let b3 = ((o >> 24u) & 0xFFu) - 1u;
    return (b0 & 0xFFu) | ((b1 & 0xFFu) << 8u) | ((b2 & 0xFFu) << 16u) | ((b3 & 0xFFu) << 24u);
}

fn pq2_byte_dp4a(b: u32) -> u32 {
    let w0 = ((b >> 0u) & 3u) - 1u;
    let w1 = ((b >> 2u) & 3u) - 1u;
    let w2 = ((b >> 4u) & 3u) - 1u;
    let w3 = ((b >> 6u) & 3u) - 1u;
    return (w0 & 0xFFu) | ((w1 & 0xFFu) << 8u) | ((w2 & 0xFFu) << 16u) | ((w3 & 0xFFu) << 24u);
}

fn ptq1_block_dot(
    w0: u32, w1: u32, w2: u32, w3: u32, w4: u32, w5: u32, w6: u32,
    ad_off: u32, qa: u32
) -> f32 {
    let d0 = d1_f16(w6 >> 16u);

    let ev0 = w0 & 0x00FF00FFu; let od0 = (w0 >> 8u) & 0x00FF00FFu;
    let ev1 = w1 & 0x00FF00FFu; let od1 = (w1 >> 8u) & 0x00FF00FFu;
    let ev2 = w2 & 0x00FF00FFu; let od2 = (w2 >> 8u) & 0x00FF00FFu;
    let ev3 = w3 & 0x00FF00FFu; let od3 = (w3 >> 8u) & 0x00FF00FFu;
    let ev4 = w4 & 0x00FF00FFu; let od4 = (w4 >> 8u) & 0x00FF00FFu;
    let ev5 = w5 & 0x00FF00FFu; let od5 = (w5 >> 8u) & 0x00FF00FFu;

    var s0: i32 = 0;
    s0 = dp4a_s8(trits4_dp4a(ev0, od0, 1u),  act_qs[qa + 0u], s0);
    s0 = dp4a_s8(trits4_dp4a(ev1, od1, 1u),  act_qs[qa + 1u], s0);
    s0 = dp4a_s8(trits4_dp4a(ev2, od2, 1u),  act_qs[qa + 2u], s0);
    s0 = dp4a_s8(trits4_dp4a(ev3, od3, 1u),  act_qs[qa + 3u], s0);
    s0 = dp4a_s8(trits4_dp4a(ev0, od0, 3u),  act_qs[qa + 4u], s0);
    s0 = dp4a_s8(trits4_dp4a(ev1, od1, 3u),  act_qs[qa + 5u], s0);
    s0 = dp4a_s8(trits4_dp4a(ev2, od2, 3u),  act_qs[qa + 6u], s0);
    s0 = dp4a_s8(trits4_dp4a(ev3, od3, 3u),  act_qs[qa + 7u], s0);

    var s1: i32 = 0;
    s1 = dp4a_s8(trits4_dp4a(ev0, od0, 9u),  act_qs[qa + 8u], s1);
    s1 = dp4a_s8(trits4_dp4a(ev1, od1, 9u),  act_qs[qa + 9u], s1);
    s1 = dp4a_s8(trits4_dp4a(ev2, od2, 9u),  act_qs[qa + 10u], s1);
    s1 = dp4a_s8(trits4_dp4a(ev3, od3, 9u),  act_qs[qa + 11u], s1);
    s1 = dp4a_s8(trits4_dp4a(ev0, od0, 27u), act_qs[qa + 12u], s1);
    s1 = dp4a_s8(trits4_dp4a(ev1, od1, 27u), act_qs[qa + 13u], s1);
    s1 = dp4a_s8(trits4_dp4a(ev2, od2, 27u), act_qs[qa + 14u], s1);
    s1 = dp4a_s8(trits4_dp4a(ev3, od3, 27u), act_qs[qa + 15u], s1);

    var s2: i32 = 0;
    s2 = dp4a_s8(trits4_dp4a(ev0, od0, 81u), act_qs[qa + 16u], s2);
    s2 = dp4a_s8(trits4_dp4a(ev1, od1, 81u), act_qs[qa + 17u], s2);
    s2 = dp4a_s8(trits4_dp4a(ev2, od2, 81u), act_qs[qa + 18u], s2);
    s2 = dp4a_s8(trits4_dp4a(ev3, od3, 81u), act_qs[qa + 19u], s2);
    s2 = dp4a_s8(trits4_dp4a(ev4, od4, 1u),  act_qs[qa + 20u], s2);
    s2 = dp4a_s8(trits4_dp4a(ev5, od5, 1u),  act_qs[qa + 21u], s2);
    s2 = dp4a_s8(trits4_dp4a(ev4, od4, 3u),  act_qs[qa + 22u], s2);
    s2 = dp4a_s8(trits4_dp4a(ev5, od5, 3u),  act_qs[qa + 23u], s2);

    var s3: i32 = 0;
    s3 = dp4a_s8(trits4_dp4a(ev4, od4, 9u),  act_qs[qa + 24u], s3);
    s3 = dp4a_s8(trits4_dp4a(ev5, od5, 9u),  act_qs[qa + 25u], s3);
    s3 = dp4a_s8(trits4_dp4a(ev4, od4, 27u), act_qs[qa + 26u], s3);
    s3 = dp4a_s8(trits4_dp4a(ev5, od5, 27u), act_qs[qa + 27u], s3);
    s3 = dp4a_s8(trits4_dp4a(ev4, od4, 81u), act_qs[qa + 28u], s3);
    s3 = dp4a_s8(trits4_dp4a(ev5, od5, 81u), act_qs[qa + 29u], s3);

    let qh01  = ((w6 & 0xFFFFu) << 16u) | (w6 & 0xFFFFu);
    let qev   = qh01 & 0x00FF00FFu;
    let qod   = (qh01 >> 8u) & 0x00FF00FFu;
    let t01   = trits4_dp4a(qev, qod, 1u);
    let t11   = trits4_dp4a(qev, qod, 3u);
    let t21   = trits4_dp4a(qev, qod, 9u);
    let t31   = trits4_dp4a(qev, qod, 27u);
    let qh_lo = (t01 & 0xFFFFu) | ((t11 & 0xFFFFu) << 16u);
    let qh_hi = (t21 & 0xFFFFu) | ((t31 & 0xFFFFu) << 16u);
    s3 = dp4a_s8(qh_lo, act_qs[qa + 30u], s3);
    s3 = dp4a_s8(qh_hi, act_qs[qa + 31u], s3);

    let blk_sum = d1_f16(act_d[ad_off + 0u]) * f32(s0)
                + d1_f16(act_d[ad_off + 1u]) * f32(s1)
                + d1_f16(act_d[ad_off + 2u]) * f32(s2)
                + d1_f16(act_d[ad_off + 3u]) * f32(s3);
    return d0 * blk_sum;
}

fn dot_ptq1_a(row_global: u32, n_blk: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_w = row_global * n_blk * 7u;
    for (var i: u32 = lane; i < n_blk; i += 32u) {
        let wb = row_w + i * 7u;
        acc_f += ptq1_block_dot(
            w_a[wb + 0u], w_a[wb + 1u], w_a[wb + 2u], w_a[wb + 3u],
            w_a[wb + 4u], w_a[wb + 5u], w_a[wb + 6u],
            ad_base + i * 4u, aq_base + i * 32u
        );
    }
    return acc_f;
}

fn dot_ptq1_b(row_global: u32, n_blk: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_w = row_global * n_blk * 7u;
    for (var i: u32 = lane; i < n_blk; i += 32u) {
        let wb = row_w + i * 7u;
        acc_f += ptq1_block_dot(
            w_b[wb + 0u], w_b[wb + 1u], w_b[wb + 2u], w_b[wb + 3u],
            w_b[wb + 4u], w_b[wb + 5u], w_b[wb + 6u],
            ad_base + i * 4u, aq_base + i * 32u
        );
    }
    return acc_f;
}

fn dot_pq2_a(row_global: u32, n_blk: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_h = row_global * n_blk * 17u;
    for (var i: u32 = lane; i < n_blk; i += 32u) {
        let wb = row_h + i * 17u;
        let d0 = d1_f16(ld_u16_a(wb));
        let qs = wb + 1u;
        var blk_sum: f32 = 0.0;
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            let qa = aq_base + (i * 8u + k * 2u) * 4u;
            let q0 = ld_u32_a(qs + k * 4u + 0u);
            let q1 = ld_u32_a(qs + k * 4u + 2u);
            var s: i32 = 0;
            s = dp4a_s8(pq2_byte_dp4a((q0 >>  0u) & 0xFFu), act_qs[qa + 0u], s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >>  8u) & 0xFFu), act_qs[qa + 1u], s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >> 16u) & 0xFFu), act_qs[qa + 2u], s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >> 24u) & 0xFFu), act_qs[qa + 3u], s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >>  0u) & 0xFFu), act_qs[qa + 4u], s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >>  8u) & 0xFFu), act_qs[qa + 5u], s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >> 16u) & 0xFFu), act_qs[qa + 6u], s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >> 24u) & 0xFFu), act_qs[qa + 7u], s);
            blk_sum += d1_f16(act_d[ad_base + i * 4u + k]) * f32(s);
        }
        acc_f += d0 * blk_sum;
    }
    return acc_f;
}

fn dot_pq2_b(row_global: u32, n_blk: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_h = row_global * n_blk * 17u;
    for (var i: u32 = lane; i < n_blk; i += 32u) {
        let wb = row_h + i * 17u;
        let d0 = d1_f16(ld_u16_b(wb));
        let qs = wb + 1u;
        var blk_sum: f32 = 0.0;
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            let qa = aq_base + (i * 8u + k * 2u) * 4u;
            let q0 = ld_u32_b(qs + k * 4u + 0u);
            let q1 = ld_u32_b(qs + k * 4u + 2u);
            var s: i32 = 0;
            s = dp4a_s8(pq2_byte_dp4a((q0 >>  0u) & 0xFFu), act_qs[qa + 0u], s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >>  8u) & 0xFFu), act_qs[qa + 1u], s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >> 16u) & 0xFFu), act_qs[qa + 2u], s);
            s = dp4a_s8(pq2_byte_dp4a((q0 >> 24u) & 0xFFu), act_qs[qa + 3u], s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >>  0u) & 0xFFu), act_qs[qa + 4u], s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >>  8u) & 0xFFu), act_qs[qa + 5u], s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >> 16u) & 0xFFu), act_qs[qa + 6u], s);
            s = dp4a_s8(pq2_byte_dp4a((q1 >> 24u) & 0xFFu), act_qs[qa + 7u], s);
            blk_sum += d1_f16(act_d[ad_base + i * 4u + k]) * f32(s);
        }
        acc_f += d0 * blk_sum;
    }
    return acc_f;
}

fn dot_q8_a(row_global: u32, n_q8: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_h = row_global * n_q8 * 17u;
    for (var sb_i: u32 = lane; sb_i < n_q8; sb_i += 32u) {
        let sb = row_h + sb_i * 17u;
        let qa = aq_base + sb_i * 8u;
        var s: i32 = 0;
        s = dp4a_s8(ld_u32_a(sb + 1u),  act_qs[qa + 0u], s);
        s = dp4a_s8(ld_u32_a(sb + 3u),  act_qs[qa + 1u], s);
        s = dp4a_s8(ld_u32_a(sb + 5u),  act_qs[qa + 2u], s);
        s = dp4a_s8(ld_u32_a(sb + 7u),  act_qs[qa + 3u], s);
        s = dp4a_s8(ld_u32_a(sb + 9u),  act_qs[qa + 4u], s);
        s = dp4a_s8(ld_u32_a(sb + 11u), act_qs[qa + 5u], s);
        s = dp4a_s8(ld_u32_a(sb + 13u), act_qs[qa + 6u], s);
        s = dp4a_s8(ld_u32_a(sb + 15u), act_qs[qa + 7u], s);
        acc_f += d1_f16(ld_u16_a(sb)) * d1_f16(act_d[ad_base + sb_i]) * f32(s);
    }
    return acc_f;
}

fn dot_q8_b(row_global: u32, n_q8: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_h = row_global * n_q8 * 17u;
    for (var sb_i: u32 = lane; sb_i < n_q8; sb_i += 32u) {
        let sb = row_h + sb_i * 17u;
        let qa = aq_base + sb_i * 8u;
        var s: i32 = 0;
        s = dp4a_s8(ld_u32_b(sb + 1u),  act_qs[qa + 0u], s);
        s = dp4a_s8(ld_u32_b(sb + 3u),  act_qs[qa + 1u], s);
        s = dp4a_s8(ld_u32_b(sb + 5u),  act_qs[qa + 2u], s);
        s = dp4a_s8(ld_u32_b(sb + 7u),  act_qs[qa + 3u], s);
        s = dp4a_s8(ld_u32_b(sb + 9u),  act_qs[qa + 4u], s);
        s = dp4a_s8(ld_u32_b(sb + 11u), act_qs[qa + 5u], s);
        s = dp4a_s8(ld_u32_b(sb + 13u), act_qs[qa + 6u], s);
        s = dp4a_s8(ld_u32_b(sb + 15u), act_qs[qa + 7u], s);
        acc_f += d1_f16(ld_u16_b(sb)) * d1_f16(act_d[ad_base + sb_i]) * f32(s);
    }
    return acc_f;
}

@compute @workgroup_size(128, 1, 1)
fn main(
    @builtin(local_invocation_id)  lid     : vec3<u32>,
    @builtin(workgroup_id)         wid     : vec3<u32>,
    @builtin(subgroup_size)        sg_size : u32,
) {
    let lane      = lid.x & 31u;
    let row_in_wg = lid.x >> 5u;
    let base_idx  = row_in_wg * 32u;

    // ── op = 2: GPU Q8_0 activation quantization (4 blocks of 32 per workgroup) ──
    if (p.op == 2u) {
        let blk   = wid.x * 4u + row_in_wg;
        let row   = wid.y;
        let n_blk = p.K >> 5u;
        let live  = (blk < n_blk) && (row < p.M);
        let v     = select(0.0, src_f32[row * p.K + blk * 32u + lane], live);

        var amax: f32 = abs(v);
        if (sg_size == 32u) {
            amax = subgroupMax(amax);
        } else {
            s_a[lid.x] = amax;
            workgroupBarrier();
            if (lane < 16u) { s_a[base_idx + lane] = max(s_a[base_idx + lane], s_a[base_idx + lane + 16u]); }
            workgroupBarrier();
            if (lane < 8u)  { s_a[base_idx + lane] = max(s_a[base_idx + lane], s_a[base_idx + lane + 8u]); }
            workgroupBarrier();
            if (lane < 4u)  { s_a[base_idx + lane] = max(s_a[base_idx + lane], s_a[base_idx + lane + 4u]); }
            workgroupBarrier();
            if (lane < 2u)  { s_a[base_idx + lane] = max(s_a[base_idx + lane], s_a[base_idx + lane + 2u]); }
            workgroupBarrier();
            if (lane == 0u) { s_a[base_idx] = max(s_a[base_idx], s_a[base_idx + 1u]); }
            workgroupBarrier();
            amax = s_a[base_idx];
        }

        let d   = amax / 127.0;
        let inv = select(0.0, 127.0 / amax, amax > 0.0);
        let q   = i32(clamp(round(v * inv), -127.0, 127.0));
        s_q[lid.x] = u32(q) & 0xFFu;
        workgroupBarrier();

        if (live) {
            if (lane == 0u) {
                act_d[row * n_blk + blk] = pack2x16float(vec2<f32>(d, 0.0)) & 0xFFFFu;
            }
            if (lane < 8u) {
                let b0 = s_q[base_idx + lane * 4u + 0u];
                let b1 = s_q[base_idx + lane * 4u + 1u];
                let b2 = s_q[base_idx + lane * 4u + 2u];
                let b3 = s_q[base_idx + lane * 4u + 3u];
                act_qs[row * (p.K >> 2u) + blk * 8u + lane] =
                    b0 | (b1 << 8u) | (b2 << 16u) | (b3 << 24u);
            }
        }
        return;
    }

    // ── op = 0 (Gate+Up+SwiGLU) & op = 1 (Weighted Down+Accum): 4 rows/workgroup ──
    let row   = wid.x * 4u + row_in_wg;
    let slot  = wid.y;
    let b     = wid.z;
    let n_q8  = p.K >> 5u;
    let n_blk = p.K >> 7u;

    var val_a: f32 = 0.0;
    var val_b: f32 = 0.0;

    if (p.op == 0u) {
        if ((row < p.M) && (slot < p.top_k) && (b < p.B)) {
            let eid        = u32(topk_ids[b * p.top_k + slot]);
            let row_global = eid * p.M + row;
            let ad_base    = b * n_q8;
            let aq_base    = b * (p.K >> 2u);
            if (p.w_type == 143u) {
                val_a = dot_ptq1_a(row_global, n_blk, ad_base, aq_base, lane);
                val_b = dot_ptq1_b(row_global, n_blk, ad_base, aq_base, lane);
            } else if (p.w_type == 142u) {
                val_a = dot_pq2_a(row_global, n_blk, ad_base, aq_base, lane);
                val_b = dot_pq2_b(row_global, n_blk, ad_base, aq_base, lane);
            } else if (p.w_type == 8u) {
                val_a = dot_q8_a(row_global, n_q8, ad_base, aq_base, lane);
                val_b = dot_q8_b(row_global, n_q8, ad_base, aq_base, lane);
            }
        }
    } else {
        if ((row < p.M) && (b < p.B)) {
            for (var k: u32 = 0u; k < p.top_k; k += 1u) {
                let idx        = b * p.top_k + k;
                let eid        = u32(topk_ids[idx]);
                let wt         = topk_w[idx];
                let row_global = eid * p.M + row;
                let ad_base    = idx * n_q8;
                let aq_base    = idx * (p.K >> 2u);
                var d: f32 = 0.0;
                if (p.w_type == 143u) {
                    d = dot_ptq1_a(row_global, n_blk, ad_base, aq_base, lane);
                } else if (p.w_type == 142u) {
                    d = dot_pq2_a(row_global, n_blk, ad_base, aq_base, lane);
                } else if (p.w_type == 8u) {
                    d = dot_q8_a(row_global, n_q8, ad_base, aq_base, lane);
                }
                val_a += wt * d;
            }
        }
    }

    var sum_a: f32 = 0.0;
    var sum_b: f32 = 0.0;
    if (sg_size == 32u) {
        sum_a = subgroupAdd(val_a);
        if (p.op == 0u) {
            sum_b = subgroupAdd(val_b);
        }
    } else {
        s_a[lid.x] = val_a;
        s_b[lid.x] = val_b;
        workgroupBarrier();
        if (lane < 16u) {
            s_a[base_idx + lane] += s_a[base_idx + lane + 16u];
            s_b[base_idx + lane] += s_b[base_idx + lane + 16u];
        }
        workgroupBarrier();
        if (lane < 8u) {
            s_a[base_idx + lane] += s_a[base_idx + lane + 8u];
            s_b[base_idx + lane] += s_b[base_idx + lane + 8u];
        }
        workgroupBarrier();
        if (lane < 4u) {
            s_a[base_idx + lane] += s_a[base_idx + lane + 4u];
            s_b[base_idx + lane] += s_b[base_idx + lane + 4u];
        }
        workgroupBarrier();
        if (lane < 2u) {
            s_a[base_idx + lane] += s_a[base_idx + lane + 2u];
            s_b[base_idx + lane] += s_b[base_idx + lane + 2u];
        }
        workgroupBarrier();
        sum_a = s_a[base_idx] + s_a[base_idx + 1u];
        sum_b = s_b[base_idx] + s_b[base_idx + 1u];
    }

    if (lane == 0u) {
        if (p.op == 0u) {
            if ((row < p.M) && (slot < p.top_k) && (b < p.B)) {
                let silu = sum_a / (1.0 + exp(-sum_a));
                out_buf[(b * p.top_k + slot) * p.M + row] = silu * sum_b;
            }
        } else {
            if ((row < p.M) && (b < p.B)) {
                let oidx = b * p.M + row;
                if ((p.flags & 1u) != 0u) {
                    out_buf[oidx] = out_buf[oidx] + sum_a;
                } else {
                    out_buf[oidx] = sum_a;
                }
            }
        }
    }
}
