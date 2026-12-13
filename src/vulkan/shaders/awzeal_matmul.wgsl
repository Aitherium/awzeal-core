// SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
// awzeal-core Vulkan Compute matmul kernel for all 5 bonsai.c weight formats:
//   TYPE_Q8_0   = 8   (34 B / 32 weights:  f16 d + 32 int8)
//   TYPE_Q1_0   = 41  (18 B / 128 weights: f16 d + 16 B 1-bit)
//   TYPE_Q2_0   = 42  (34 B / 128 weights: f16 d + 32 B 2-bit)
//   TYPE_PQ2_0  = 142 (34 B / 128 weights: f16 d + 32 B 2-bit packed ternary)
//   TYPE_PTQ1_0 = 143 (28 B / 128 weights: 6*u32 + u16 packed base-3 trits + f16 d)
//
// Universal Vulkan 1.1+ compute shader (zero vendor extensions required):
//   - Workgroup: 64 threads = 2 rows x 32 lanes (shared reduction in workgroup memory)
//   - Binding 0: weights (array<u32>, byte-addressable via 16-bit/32-bit helpers)
//   - Binding 1: act_d   (array<u32>, fp16 activation scales per 32-elem sub-block)
//   - Binding 2: act_qs  (array<u32>, packed int8 activations, 4 per u32)
//   - Binding 3: out_buf (array<f32>, [T, ostride])
//   - Binding 4: cand_ids (array<i32>, subset mode row indices; dummy in dense mode)
//   - Binding 5 (uniform): Params { w_type, T, r0, r1, K, ostride, mode, n_cand }

struct Params {
    w_type: u32,
    T: u32,
    r0: u32,
    r1: u32,
    K: u32,
    ostride: u32,
    mode: u32,    // 0 = dense [r0..r1), 1 = subset cand_ids[0..n_cand)
    n_cand: u32,
};

@group(0) @binding(0) var<storage, read>       w_buf    : array<u32>;
@group(0) @binding(1) var<storage, read>       act_d    : array<u32>;
@group(0) @binding(2) var<storage, read>       act_qs   : array<u32>;
@group(0) @binding(3) var<storage, read_write> out_buf  : array<f32>;
@group(0) @binding(4) var<storage, read>       cand_ids : array<i32>;
@group(0) @binding(5) var<uniform>             p        : Params;

var<workgroup> s_sum : array<f32, 64>;

fn d1_f16(bits: u32) -> f32 {
    return unpack2x16float(bits & 0xFFFFu).x;
}

fn ld_u16(half_idx: u32) -> u32 {
    let word = w_buf[half_idx >> 1u];
    return (word >> ((half_idx & 1u) * 16u)) & 0xFFFFu;
}

fn ld_u32_align2(half_idx: u32) -> u32 {
    return ld_u16(half_idx) | (ld_u16(half_idx + 1u) << 16u);
}

fn sext8(x: u32) -> i32 {
    let b = i32(x & 0xFFu);
    return (b << 24) >> 24;
}

fn dp4a_s8(a: u32, b: u32, acc: i32) -> i32 {
    var s: i32 = acc;
    s += sext8(a) * sext8(b);
    s += sext8(a >> 8u) * sext8(b >> 8u);
    s += sext8(a >> 16u) * sext8(b >> 16u);
    s += sext8(a >> 24u) * sext8(b >> 24u);
    return s;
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

fn q1_nib_dp4a(nib: u32) -> u32 {
    let w0 = select(0xFFu, 1u, (nib & 1u) != 0u);
    let w1 = select(0xFFu, 1u, (nib & 2u) != 0u);
    let w2 = select(0xFFu, 1u, (nib & 4u) != 0u);
    let w3 = select(0xFFu, 1u, (nib & 8u) != 0u);
    return w0 | (w1 << 8u) | (w2 << 16u) | (w3 << 24u);
}

fn dot_pq2_lane(col: u32, n_blk: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_h = col * n_blk * 17u;
    for (var i: u32 = lane; i < n_blk; i += 32u) {
        let wb = row_h + i * 17u;
        let d0 = d1_f16(ld_u16(wb));
        let qs = wb + 1u;
        var blk_sum: f32 = 0.0;
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            let qa = aq_base + (i * 8u + k * 2u) * 4u;
            let q0 = ld_u32_align2(qs + k * 4u + 0u);
            let q1 = ld_u32_align2(qs + k * 4u + 2u);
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

fn dot_ptq1_lane(col: u32, n_blk: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_w = col * n_blk * 7u;
    for (var i: u32 = lane; i < n_blk; i += 32u) {
        let wb = row_w + i * 7u;
        let w0 = w_buf[wb + 0u];
        let w1 = w_buf[wb + 1u];
        let w2 = w_buf[wb + 2u];
        let w3 = w_buf[wb + 3u];
        let w4 = w_buf[wb + 4u];
        let w5 = w_buf[wb + 5u];
        let w6 = w_buf[wb + 6u];
        let d0 = d1_f16(w6 >> 16u);

        let ev0 = w0 & 0x00FF00FFu; let od0 = (w0 >> 8u) & 0x00FF00FFu;
        let ev1 = w1 & 0x00FF00FFu; let od1 = (w1 >> 8u) & 0x00FF00FFu;
        let ev2 = w2 & 0x00FF00FFu; let od2 = (w2 >> 8u) & 0x00FF00FFu;
        let ev3 = w3 & 0x00FF00FFu; let od3 = (w3 >> 8u) & 0x00FF00FFu;
        let ev4 = w4 & 0x00FF00FFu; let od4 = (w4 >> 8u) & 0x00FF00FFu;
        let ev5 = w5 & 0x00FF00FFu; let od5 = (w5 >> 8u) & 0x00FF00FFu;

        let qa = aq_base + i * 32u;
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

        let qh01 = ((w6 & 0xFFFFu) << 16u) | (w6 & 0xFFFFu);
        let qev  = qh01 & 0x00FF00FFu;
        let qod  = (qh01 >> 8u) & 0x00FF00FFu;
        let t01  = trits4_dp4a(qev, qod, 1u);
        let t11  = trits4_dp4a(qev, qod, 3u);
        let t21  = trits4_dp4a(qev, qod, 9u);
        let t31  = trits4_dp4a(qev, qod, 27u);
        let qh_lo = (t01 & 0xFFFFu) | ((t11 & 0xFFFFu) << 16u);
        let qh_hi = (t21 & 0xFFFFu) | ((t31 & 0xFFFFu) << 16u);
        s3 = dp4a_s8(qh_lo, act_qs[qa + 30u], s3);
        s3 = dp4a_s8(qh_hi, act_qs[qa + 31u], s3);

        let blk_sum = d1_f16(act_d[ad_base + i * 4u + 0u]) * f32(s0)
                    + d1_f16(act_d[ad_base + i * 4u + 1u]) * f32(s1)
                    + d1_f16(act_d[ad_base + i * 4u + 2u]) * f32(s2)
                    + d1_f16(act_d[ad_base + i * 4u + 3u]) * f32(s3);
        acc_f += d0 * blk_sum;
    }
    return acc_f;
}

fn dot_q1_lane(col: u32, n_blk: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_h = col * n_blk * 9u;
    for (var i: u32 = lane; i < n_blk; i += 32u) {
        let wb = row_h + i * 9u;
        let d0 = d1_f16(ld_u16(wb));
        let qs = wb + 1u;
        var blk_sum: f32 = 0.0;
        for (var k: u32 = 0u; k < 4u; k += 1u) {
            let qa = aq_base + (i * 8u + k * 2u) * 4u;
            let q = ld_u32_align2(qs + k * 2u);
            var s: i32 = 0;
            s = dp4a_s8(q1_nib_dp4a((q >>  0u) & 0xFu), act_qs[qa + 0u], s);
            s = dp4a_s8(q1_nib_dp4a((q >>  4u) & 0xFu), act_qs[qa + 1u], s);
            s = dp4a_s8(q1_nib_dp4a((q >>  8u) & 0xFu), act_qs[qa + 2u], s);
            s = dp4a_s8(q1_nib_dp4a((q >> 12u) & 0xFu), act_qs[qa + 3u], s);
            s = dp4a_s8(q1_nib_dp4a((q >> 16u) & 0xFu), act_qs[qa + 4u], s);
            s = dp4a_s8(q1_nib_dp4a((q >> 20u) & 0xFu), act_qs[qa + 5u], s);
            s = dp4a_s8(q1_nib_dp4a((q >> 24u) & 0xFu), act_qs[qa + 6u], s);
            s = dp4a_s8(q1_nib_dp4a((q >> 28u) & 0xFu), act_qs[qa + 7u], s);
            blk_sum += d1_f16(act_d[ad_base + i * 4u + k]) * f32(s);
        }
        acc_f += d0 * blk_sum;
    }
    return acc_f;
}

fn dot_q8_lane(col: u32, n_q8: u32, ad_base: u32, aq_base: u32, lane: u32) -> f32 {
    var acc_f: f32 = 0.0;
    let row_h = col * n_q8 * 17u;
    for (var sb_i: u32 = lane; sb_i < n_q8; sb_i += 32u) {
        let sb = row_h + sb_i * 17u;
        let qa = aq_base + sb_i * 8u;
        var s: i32 = 0;
        s = dp4a_s8(ld_u32_align2(sb + 1u),  act_qs[qa + 0u], s);
        s = dp4a_s8(ld_u32_align2(sb + 3u),  act_qs[qa + 1u], s);
        s = dp4a_s8(ld_u32_align2(sb + 5u),  act_qs[qa + 2u], s);
        s = dp4a_s8(ld_u32_align2(sb + 7u),  act_qs[qa + 3u], s);
        s = dp4a_s8(ld_u32_align2(sb + 9u),  act_qs[qa + 4u], s);
        s = dp4a_s8(ld_u32_align2(sb + 11u), act_qs[qa + 5u], s);
        s = dp4a_s8(ld_u32_align2(sb + 13u), act_qs[qa + 6u], s);
        s = dp4a_s8(ld_u32_align2(sb + 15u), act_qs[qa + 7u], s);
        acc_f += d1_f16(ld_u16(sb)) * d1_f16(act_d[ad_base + sb_i]) * f32(s);
    }
    return acc_f;
}

@compute @workgroup_size(64, 1, 1)
fn main(
    @builtin(local_invocation_id)  lid : vec3<u32>,
    @builtin(workgroup_id)         wid : vec3<u32>,
) {
    let lane      = lid.x & 31u;
    let row_in_wg = lid.x >> 5u;
    let local_col = wid.x * 2u + row_in_wg;
    let tok       = wid.y;

    let n_cols = select(p.r1 - p.r0, p.n_cand, p.mode != 0u);
    let is_active = (local_col < n_cols) && (tok < p.T);

    var partial: f32 = 0.0;
    if (is_active) {
        var col: u32 = p.r0 + local_col;
        if (p.mode != 0u) {
            col = u32(cand_ids[local_col]);
        }
        let n_blk   = p.K >> 7u;
        let n_q8    = p.K >> 5u;
        let ad_base = tok * n_q8;
        let aq_base = tok * n_q8 * 8u;

        if (p.w_type == 142u || p.w_type == 42u) {
            partial = dot_pq2_lane(col, n_blk, ad_base, aq_base, lane);
        } else if (p.w_type == 143u) {
            partial = dot_ptq1_lane(col, n_blk, ad_base, aq_base, lane);
        } else if (p.w_type == 8u) {
            partial = dot_q8_lane(col, n_q8, ad_base, aq_base, lane);
        } else {
            partial = dot_q1_lane(col, n_blk, ad_base, aq_base, lane);
        }
    }

    let base = row_in_wg * 32u;
    s_sum[base + lane] = partial;
    workgroupBarrier();

    if (lane < 16u) { s_sum[base + lane] += s_sum[base + lane + 16u]; }
    workgroupBarrier();
    if (lane < 8u)  { s_sum[base + lane] += s_sum[base + lane + 8u]; }
    workgroupBarrier();
    if (lane < 4u)  { s_sum[base + lane] += s_sum[base + lane + 4u]; }
    workgroupBarrier();
    if (lane < 2u)  { s_sum[base + lane] += s_sum[base + lane + 2u]; }
    workgroupBarrier();
    if (lane == 0u && is_active) {
        out_buf[tok * p.ostride + local_col] = s_sum[base] + s_sum[base + 1u];
    }
}
