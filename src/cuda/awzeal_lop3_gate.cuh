/*
 * awzeal_lop3_gate.cuh — LOP3-NET Zero-VRAM Compiled Logic-Gate CUDA Library
 *
 * Auto-generated & verified by tools/lop3_gate_compiler.py (deterministic training).
 *
 * Key properties:
 *   1. ZERO bytes of VRAM weight storage: every learned 3-input boolean function (LUT8)
 *      is baked directly into the immediate `imm8` operand of inline PTX `lop3.b32`.
 *   2. 32 parallel evaluations per `uint32_t` register (1 `LOP3.LUT` instruction = 32 lanes).
 *   3. Single-instruction `lop3.b32` bit-sliced `PTQ1_0` 3-bitplane ternary unpack &
 *      integrity verification helpers (`0x16` 1-hot check, `0xD8`/`0xE4` signed product
 *      unpack, `0x12`/`0x21` 2-bit-trit + activation-sign unpack).
 *   4. Three compiled zero-VRAM micro-networks:
 *        - ThinkGate (`awzeal_lop3_thinkgate_eval_kernel`, >= 256 `LOP3.LUT` gates)
 *        - MoE Hot-Expert Prefetch (`awzeal_lop3_expert_prefetch_kernel`, >= 256 `LOP3.LUT` gates)
 *        - MicroSec Triage Gate (`awzeal_lop3_microsec_eval_kernel`, 256 `LOP3.LUT` gates)
 */
#pragma once

#include "awzeal_hip_compat.h"
#include <stdint.h>

/* ============================================================================
 * 1. Core Inline PTX `lop3.b32` Primitive (Zero-VRAM Immediate LUT8)
 * ============================================================================ */

/* Standard 3-input basis masks: a = 0xF0, b = 0xCC, c = 0xAA */
#define AWZEAL_LOP3_IMM_A      0xF0u
#define AWZEAL_LOP3_IMM_B      0xCCu
#define AWZEAL_LOP3_IMM_C      0xAAu
#define AWZEAL_LOP3_IMM_XOR3   0x96u  /* a ^ b ^ c (CSA full-adder sum) */
#define AWZEAL_LOP3_IMM_MAJ3   0xE8u  /* (a&b)|(b&c)|(a&c) (CSA carry)  */
#define AWZEAL_LOP3_IMM_MUX    0xCAu  /* (a & b) | (~a & c)             */
#define AWZEAL_LOP3_IMM_BORROW 0x8Eu  /* (~a&b)|(~a&c)|(b&c) (B > A)    */
#define AWZEAL_LOP3_IMM_ONEHOT 0x16u  /* exactly 1 of {a, b, c} is 1    */

template <uint32_t IMM8>
static __device__ __forceinline__ uint32_t awzeal_lop3_b32(
    uint32_t a,
    uint32_t b,
    uint32_t c
) {
    uint32_t out;
    asm("lop3.b32 %0, %1, %2, %3, %4;"
        : "=r"(out)
        : "r"(a), "r"(b), "r"(c), "n"(IMM8 & 0xFFu));
    return out;
}

/* Host/device reference fallback for verification against hardware LOP3.LUT */
static __host__ __device__ __forceinline__ uint32_t awzeal_lop3_ref_b32(
    uint32_t a,
    uint32_t b,
    uint32_t c,
    uint32_t imm8
) {
    uint32_t na = ~a, nb = ~b, nc = ~c;
    uint32_t out = 0u;
    if (imm8 & 0x01u) out |= (na & nb & nc);
    if (imm8 & 0x02u) out |= (na & nb &  c);
    if (imm8 & 0x04u) out |= (na &  b & nc);
    if (imm8 & 0x08u) out |= (na &  b &  c);
    if (imm8 & 0x10u) out |= ( a & nb & nc);
    if (imm8 & 0x20u) out |= ( a & nb &  c);
    if (imm8 & 0x40u) out |= ( a &  b & nc);
    if (imm8 & 0x80u) out |= ( a &  b &  c);
    return out;
}

/* ============================================================================
 * 2. Bit-Sliced 1-Instruction PTQ1_0 3-Bitplane Ternary Unpack Helpers
 * ============================================================================
 * A 128-trit PTQ1_0 block splits into 4 slices of 32 trits. Each 32-trit slice
 * can be stored across 3 bitplanes:
 *   - 1-hot balanced form: (p_pos, p_neg, p_zero) where exactly one plane is 1 per lane.
 *   - Shifted-u2 + aux form: (u_hi = (u>>1), u_lo = (u&1), x_sign) where u = w + 1 in {0,1,2}.
 *
 * Every ternary integrity check and signed activation-product unpack executes
 * across 32 weights simultaneously in ONE `lop3.b32` instruction!
 */

struct AwzealPtq1Bitplanes32 {
    uint32_t p_pos;   /* bit i == 1 iff trit w_i == +1 */
    uint32_t p_neg;   /* bit i == 1 iff trit w_i == -1 */
    uint32_t p_zero;  /* bit i == 1 iff trit w_i ==  0 */
};

/* Pack 32 signed trits {-1, 0, +1} into 3-bitplane representation (host or device). */
static __host__ __device__ __forceinline__ AwzealPtq1Bitplanes32 awzeal_ptq1_pack_3bitplane32(
    const int8_t trits[32]
) {
    AwzealPtq1Bitplanes32 bp = {0u, 0u, 0u};
    for (uint32_t i = 0u; i < 32u; ++i) {
        uint32_t bit = 1u << i;
        if (trits[i] > 0)      bp.p_pos  |= bit;
        else if (trits[i] < 0) bp.p_neg  |= bit;
        else                   bp.p_zero |= bit;
    }
    return bp;
}

/* 1-instruction LOP3.B32 1-hot integrity check across all 32 trits (imm8 = 0x16).
 * Returns 0xFFFFFFFFu iff every lane has exactly one of {p_pos, p_neg, p_zero} set. */
static __device__ __forceinline__ uint32_t awzeal_ptq1_3plane_valid_b32(
    uint32_t p_pos,
    uint32_t p_neg,
    uint32_t p_zero
) {
    return awzeal_lop3_b32<0x16u>(p_pos, p_neg, p_zero);
}

/* 1-instruction LOP3.B32 ternary product unpack: bit i == 1 iff (w_i * sgn(x_i) == +1).
 * act_sign bit i: 0 => +1, 1 => -1. Formula: (p_pos & ~act_sign) | (p_neg & act_sign) => 0xD8. */
static __device__ __forceinline__ uint32_t awzeal_ptq1_3plane_unpack_pos_b32(
    uint32_t p_pos,
    uint32_t p_neg,
    uint32_t act_sign
) {
    return awzeal_lop3_b32<0xD8u>(p_pos, p_neg, act_sign);
}

/* 1-instruction LOP3.B32 ternary product unpack: bit i == 1 iff (w_i * sgn(x_i) == -1).
 * Formula: (p_pos & act_sign) | (p_neg & ~act_sign) => 0xE4. */
static __device__ __forceinline__ uint32_t awzeal_ptq1_3plane_unpack_neg_b32(
    uint32_t p_pos,
    uint32_t p_neg,
    uint32_t act_sign
) {
    return awzeal_lop3_b32<0xE4u>(p_pos, p_neg, act_sign);
}

/* 1-instruction LOP3.B32 unpack directly from 2-bit shifted PTQ1_0 trits u = w + 1 in {0,1,2}
 * (`u_hi = (u>>1)`, `u_lo = (u&1)`) fused with activation sign plane `act_sign`:
 *   pos_mask = ~u_lo & (u_hi ^ act_sign)  => imm8 = 0x12
 *   neg_mask = ~u_lo & ~(u_hi ^ act_sign) => imm8 = 0x21 (with invalid u=3 safely masked to 0!) */
static __device__ __forceinline__ uint32_t awzeal_ptq1_u2_unpack_pos_b32(
    uint32_t u_hi,
    uint32_t u_lo,
    uint32_t act_sign
) {
    return awzeal_lop3_b32<0x12u>(u_hi, u_lo, act_sign);
}

static __device__ __forceinline__ uint32_t awzeal_ptq1_u2_unpack_neg_b32(
    uint32_t u_hi,
    uint32_t u_lo,
    uint32_t act_sign
) {
    return awzeal_lop3_b32<0x21u>(u_hi, u_lo, act_sign);
}

/* 1-instruction LOP3.B32 gated trit unpack: recover signed trit (+1/-1) with zero-plane guard.
 * `p_pos & ~p_neg & ~p_zero` => imm8 = 0x10; `p_neg & ~p_pos & ~p_zero` => imm8 = 0x04. */
static __device__ __forceinline__ int awzeal_ptq1_3plane_dot32_b32(
    uint32_t p_pos,
    uint32_t p_neg,
    uint32_t act_sign
) {
    uint32_t pos = awzeal_ptq1_3plane_unpack_pos_b32(p_pos, p_neg, act_sign);
    uint32_t neg = awzeal_ptq1_3plane_unpack_neg_b32(p_pos, p_neg, act_sign);
    return __popc(pos) - __popc(neg);
}

/* ============================================================================
 * 3. Shared Bit-Sliced I/O Register Structs (32 Parallel Samples per Tile)
 * ============================================================================ */

struct AwzealLop3Input16 {
    uint32_t w[16];
};

struct AwzealLop3BinaryOut {
    uint32_t verdict_mask;  /* bit lane == 1 iff class 1 (DEEP_THINK) > class 0 (FAST_SHED) */
    uint32_t s0[5];         /* 5-bit bit-sliced vote count for class 0 (0..16) */
    uint32_t s1[5];         /* 5-bit bit-sliced vote count for class 1 (0..16) */
};

struct AwzealLop3Mask8 {
    uint32_t m[8];          /* m[e] bit lane == 1 iff hot expert cluster e should prefetch */
};

struct AwzealLop3QuadOut {
    uint32_t cls_lo;        /* bit 0 of 4-class argmax verdict across 32 lanes */
    uint32_t cls_hi;        /* bit 1 of 4-class argmax verdict across 32 lanes */
    uint32_t s[4][4];       /* 4-bit bit-sliced vote counts (0..8) for classes 0..3 */
};

/* === Compiled Zero-VRAM LOP3-NET: thinkgate (352 gates, 352 non-trivial, 16 inputs -> 2 classes, 0 bytes weight VRAM) === */
#define AWZEAL_LOP3_THINKGATE_N_INPUTS 16
#define AWZEAL_LOP3_THINKGATE_N_CLASSES 2
#define AWZEAL_LOP3_THINKGATE_TOTAL_GATES 352
#define AWZEAL_LOP3_THINKGATE_NONTRIVIAL_GATES 352
#define AWZEAL_LOP3_THINKGATE_GROUP_SIZE 16

static __device__ __forceinline__ uint32_t awzeal_lop3_thinkgate_eval_inline(AwzealLop3Input16 x) {
    /* Layer 0: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l0_0 = awzeal_lop3_b32<0xDBu>(x.w[0], x.w[2], x.w[7]);
    uint32_t l0_1 = awzeal_lop3_b32<0xB2u>(x.w[6], x.w[1], x.w[12]);
    uint32_t l0_2 = awzeal_lop3_b32<0x0Au>(x.w[15], x.w[12], x.w[10]);
    uint32_t l0_3 = awzeal_lop3_b32<0x77u>(x.w[9], x.w[7], x.w[15]);
    uint32_t l0_4 = awzeal_lop3_b32<0x02u>(x.w[2], x.w[3], x.w[4]);
    uint32_t l0_5 = awzeal_lop3_b32<0x21u>(x.w[10], x.w[11], x.w[13]);
    uint32_t l0_6 = awzeal_lop3_b32<0xF3u>(x.w[11], x.w[13], x.w[14]);
    uint32_t l0_7 = awzeal_lop3_b32<0x1Fu>(x.w[13], x.w[8], x.w[5]);
    uint32_t l0_8 = awzeal_lop3_b32<0xDDu>(x.w[3], x.w[5], x.w[0]);
    uint32_t l0_9 = awzeal_lop3_b32<0xC3u>(x.w[7], x.w[11], x.w[1]);
    uint32_t l0_10 = awzeal_lop3_b32<0xC8u>(x.w[4], x.w[0], x.w[5]);
    uint32_t l0_11 = awzeal_lop3_b32<0x51u>(x.w[14], x.w[15], x.w[11]);
    uint32_t l0_12 = awzeal_lop3_b32<0x80u>(x.w[1], x.w[4], x.w[9]);
    uint32_t l0_13 = awzeal_lop3_b32<0x0Au>(x.w[12], x.w[6], x.w[7]);
    uint32_t l0_14 = awzeal_lop3_b32<0xCFu>(x.w[5], x.w[14], x.w[8]);
    uint32_t l0_15 = awzeal_lop3_b32<0xC0u>(x.w[8], x.w[9], x.w[3]);
    uint32_t l0_16 = awzeal_lop3_b32<0x9Bu>(x.w[10], x.w[5], x.w[7]);
    uint32_t l0_17 = awzeal_lop3_b32<0x31u>(x.w[4], x.w[2], x.w[10]);
    uint32_t l0_18 = awzeal_lop3_b32<0x32u>(x.w[7], x.w[9], x.w[11]);
    uint32_t l0_19 = awzeal_lop3_b32<0x5Cu>(x.w[5], x.w[6], x.w[2]);
    uint32_t l0_20 = awzeal_lop3_b32<0x01u>(x.w[0], x.w[4], x.w[14]);
    uint32_t l0_21 = awzeal_lop3_b32<0x07u>(x.w[9], x.w[3], x.w[4]);
    uint32_t l0_22 = awzeal_lop3_b32<0xFEu>(x.w[12], x.w[14], x.w[15]);
    uint32_t l0_23 = awzeal_lop3_b32<0x5Du>(x.w[11], x.w[8], x.w[9]);
    uint32_t l0_24 = awzeal_lop3_b32<0xFDu>(x.w[15], x.w[11], x.w[6]);
    uint32_t l0_25 = awzeal_lop3_b32<0xBFu>(x.w[1], x.w[0], x.w[2]);
    uint32_t l0_26 = awzeal_lop3_b32<0x56u>(x.w[8], x.w[15], x.w[3]);
    uint32_t l0_27 = awzeal_lop3_b32<0xBBu>(x.w[14], x.w[7], x.w[13]);
    uint32_t l0_28 = awzeal_lop3_b32<0x75u>(x.w[3], x.w[1], x.w[12]);
    uint32_t l0_29 = awzeal_lop3_b32<0xB5u>(x.w[2], x.w[12], x.w[5]);
    uint32_t l0_30 = awzeal_lop3_b32<0xF1u>(x.w[13], x.w[14], x.w[1]);
    uint32_t l0_31 = awzeal_lop3_b32<0x28u>(x.w[6], x.w[10], x.w[8]);
    uint32_t l0_32 = awzeal_lop3_b32<0x13u>(x.w[0], x.w[9], x.w[1]);
    uint32_t l0_33 = awzeal_lop3_b32<0x20u>(x.w[12], x.w[8], x.w[0]);
    uint32_t l0_34 = awzeal_lop3_b32<0x3Bu>(x.w[7], x.w[10], x.w[14]);
    uint32_t l0_35 = awzeal_lop3_b32<0x77u>(x.w[6], x.w[11], x.w[12]);
    uint32_t l0_36 = awzeal_lop3_b32<0x60u>(x.w[5], x.w[6], x.w[15]);
    uint32_t l0_37 = awzeal_lop3_b32<0xAEu>(x.w[11], x.w[0], x.w[12]);
    uint32_t l0_38 = awzeal_lop3_b32<0xEAu>(x.w[8], x.w[1], x.w[7]);
    uint32_t l0_39 = awzeal_lop3_b32<0x2Au>(x.w[13], x.w[14], x.w[5]);
    uint32_t l0_40 = awzeal_lop3_b32<0x72u>(x.w[3], x.w[12], x.w[10]);
    uint32_t l0_41 = awzeal_lop3_b32<0x50u>(x.w[14], x.w[3], x.w[9]);
    uint32_t l0_42 = awzeal_lop3_b32<0xBFu>(x.w[4], x.w[6], x.w[7]);
    uint32_t l0_43 = awzeal_lop3_b32<0x05u>(x.w[9], x.w[14], x.w[8]);
    uint32_t l0_44 = awzeal_lop3_b32<0x0Cu>(x.w[10], x.w[7], x.w[2]);
    uint32_t l0_45 = awzeal_lop3_b32<0x7Fu>(x.w[15], x.w[4], x.w[13]);
    uint32_t l0_46 = awzeal_lop3_b32<0x2Fu>(x.w[2], x.w[15], x.w[3]);
    uint32_t l0_47 = awzeal_lop3_b32<0xFCu>(x.w[1], x.w[2], x.w[4]);
    uint32_t l0_48 = awzeal_lop3_b32<0x42u>(x.w[3], x.w[1], x.w[8]);
    uint32_t l0_49 = awzeal_lop3_b32<0x3Au>(x.w[15], x.w[9], x.w[14]);
    uint32_t l0_50 = awzeal_lop3_b32<0x23u>(x.w[9], x.w[0], x.w[5]);
    uint32_t l0_51 = awzeal_lop3_b32<0x54u>(x.w[6], x.w[14], x.w[12]);
    uint32_t l0_52 = awzeal_lop3_b32<0x07u>(x.w[11], x.w[2], x.w[10]);
    uint32_t l0_53 = awzeal_lop3_b32<0xCDu>(x.w[1], x.w[13], x.w[4]);
    uint32_t l0_54 = awzeal_lop3_b32<0x7Fu>(x.w[14], x.w[4], x.w[6]);
    uint32_t l0_55 = awzeal_lop3_b32<0xEAu>(x.w[10], x.w[6], x.w[7]);
    uint32_t l0_56 = awzeal_lop3_b32<0x2Au>(x.w[8], x.w[15], x.w[1]);
    uint32_t l0_57 = awzeal_lop3_b32<0xEAu>(x.w[12], x.w[8], x.w[15]);
    uint32_t l0_58 = awzeal_lop3_b32<0x08u>(x.w[0], x.w[5], x.w[11]);
    uint32_t l0_59 = awzeal_lop3_b32<0xDDu>(x.w[4], x.w[11], x.w[13]);
    uint32_t l0_60 = awzeal_lop3_b32<0x3Fu>(x.w[5], x.w[3], x.w[2]);
    uint32_t l0_61 = awzeal_lop3_b32<0xF8u>(x.w[7], x.w[12], x.w[3]);
    uint32_t l0_62 = awzeal_lop3_b32<0x03u>(x.w[2], x.w[7], x.w[9]);
    uint32_t l0_63 = awzeal_lop3_b32<0x8Au>(x.w[13], x.w[10], x.w[0]);
    /* Layer 1: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l1_0 = awzeal_lop3_b32<0x74u>(l0_0, l0_17, l0_27);
    uint32_t l1_1 = awzeal_lop3_b32<0x84u>(l0_1, l0_49, l0_23);
    uint32_t l1_2 = awzeal_lop3_b32<0xACu>(l0_2, l0_33, l0_50);
    uint32_t l1_3 = awzeal_lop3_b32<0xDFu>(l0_3, l0_7, l0_41);
    uint32_t l1_4 = awzeal_lop3_b32<0x44u>(l0_4, l0_21, l0_22);
    uint32_t l1_5 = awzeal_lop3_b32<0xA0u>(l0_5, l0_4, l0_26);
    uint32_t l1_6 = awzeal_lop3_b32<0xE4u>(l0_6, l0_28, l0_45);
    uint32_t l1_7 = awzeal_lop3_b32<0xDCu>(l0_7, l0_47, l0_3);
    uint32_t l1_8 = awzeal_lop3_b32<0xD5u>(l0_8, l0_24, l0_7);
    uint32_t l1_9 = awzeal_lop3_b32<0x59u>(l0_9, l0_46, l0_60);
    uint32_t l1_10 = awzeal_lop3_b32<0x14u>(l0_10, l0_39, l0_30);
    uint32_t l1_11 = awzeal_lop3_b32<0xEFu>(l0_11, l0_12, l0_17);
    uint32_t l1_12 = awzeal_lop3_b32<0xEFu>(l0_12, l0_60, l0_24);
    uint32_t l1_13 = awzeal_lop3_b32<0xBFu>(l0_13, l0_38, l0_31);
    uint32_t l1_14 = awzeal_lop3_b32<0x37u>(l0_14, l0_50, l0_54);
    uint32_t l1_15 = awzeal_lop3_b32<0xC0u>(l0_15, l0_63, l0_29);
    uint32_t l1_16 = awzeal_lop3_b32<0x3Bu>(l0_16, l0_59, l0_0);
    uint32_t l1_17 = awzeal_lop3_b32<0xC0u>(l0_17, l0_3, l0_1);
    uint32_t l1_18 = awzeal_lop3_b32<0x85u>(l0_18, l0_43, l0_12);
    uint32_t l1_19 = awzeal_lop3_b32<0x22u>(l0_19, l0_61, l0_40);
    uint32_t l1_20 = awzeal_lop3_b32<0xDFu>(l0_20, l0_26, l0_36);
    uint32_t l1_21 = awzeal_lop3_b32<0x4Fu>(l0_21, l0_51, l0_16);
    uint32_t l1_22 = awzeal_lop3_b32<0xE8u>(l0_22, l0_32, l0_51);
    uint32_t l1_23 = awzeal_lop3_b32<0xFEu>(l0_23, l0_25, l0_35);
    uint32_t l1_24 = awzeal_lop3_b32<0x08u>(l0_24, l0_36, l0_48);
    uint32_t l1_25 = awzeal_lop3_b32<0x23u>(l0_25, l0_30, l0_32);
    uint32_t l1_26 = awzeal_lop3_b32<0x40u>(l0_26, l0_44, l0_10);
    uint32_t l1_27 = awzeal_lop3_b32<0xC4u>(l0_27, l0_19, l0_47);
    uint32_t l1_28 = awzeal_lop3_b32<0xC5u>(l0_28, l0_37, l0_18);
    uint32_t l1_29 = awzeal_lop3_b32<0xFAu>(l0_29, l0_53, l0_55);
    uint32_t l1_30 = awzeal_lop3_b32<0xABu>(l0_30, l0_8, l0_19);
    uint32_t l1_31 = awzeal_lop3_b32<0x10u>(l0_31, l0_55, l0_8);
    uint32_t l1_32 = awzeal_lop3_b32<0x0Du>(l0_32, l0_34, l0_33);
    uint32_t l1_33 = awzeal_lop3_b32<0xDBu>(l0_33, l0_56, l0_52);
    uint32_t l1_34 = awzeal_lop3_b32<0x1Cu>(l0_34, l0_12, l0_42);
    uint32_t l1_35 = awzeal_lop3_b32<0xF7u>(l0_35, l0_45, l0_43);
    uint32_t l1_36 = awzeal_lop3_b32<0x77u>(l0_36, l0_5, l0_61);
    uint32_t l1_37 = awzeal_lop3_b32<0xA8u>(l0_37, l0_27, l0_34);
    uint32_t l1_38 = awzeal_lop3_b32<0x31u>(l0_38, l0_52, l0_46);
    uint32_t l1_39 = awzeal_lop3_b32<0xF7u>(l0_39, l0_35, l0_15);
    uint32_t l1_40 = awzeal_lop3_b32<0x15u>(l0_40, l0_2, l0_53);
    uint32_t l1_41 = awzeal_lop3_b32<0xC4u>(l0_41, l0_23, l0_11);
    uint32_t l1_42 = awzeal_lop3_b32<0xCDu>(l0_42, l0_58, l0_6);
    uint32_t l1_43 = awzeal_lop3_b32<0x82u>(l0_43, l0_14, l0_44);
    uint32_t l1_44 = awzeal_lop3_b32<0x58u>(l0_44, l0_62, l0_9);
    uint32_t l1_45 = awzeal_lop3_b32<0xEEu>(l0_45, l0_29, l0_56);
    uint32_t l1_46 = awzeal_lop3_b32<0xB0u>(l0_46, l0_1, l0_39);
    uint32_t l1_47 = awzeal_lop3_b32<0xFBu>(l0_47, l0_13, l0_25);
    uint32_t l1_48 = awzeal_lop3_b32<0x11u>(l0_48, l0_41, l0_22);
    uint32_t l1_49 = awzeal_lop3_b32<0x09u>(l0_49, l0_31, l0_20);
    uint32_t l1_50 = awzeal_lop3_b32<0x0Au>(l0_50, l0_40, l0_28);
    uint32_t l1_51 = awzeal_lop3_b32<0xAEu>(l0_51, l0_48, l0_62);
    uint32_t l1_52 = awzeal_lop3_b32<0xBAu>(l0_52, l0_54, l0_49);
    uint32_t l1_53 = awzeal_lop3_b32<0xD1u>(l0_53, l0_18, l0_37);
    uint32_t l1_54 = awzeal_lop3_b32<0xF7u>(l0_54, l0_20, l0_4);
    uint32_t l1_55 = awzeal_lop3_b32<0x5Bu>(l0_55, l0_10, l0_13);
    uint32_t l1_56 = awzeal_lop3_b32<0x80u>(l0_56, l0_9, l0_2);
    uint32_t l1_57 = awzeal_lop3_b32<0x03u>(l0_57, l0_42, l0_38);
    uint32_t l1_58 = awzeal_lop3_b32<0x83u>(l0_58, l0_15, l0_63);
    uint32_t l1_59 = awzeal_lop3_b32<0xFAu>(l0_59, l0_0, l0_57);
    uint32_t l1_60 = awzeal_lop3_b32<0xEEu>(l0_60, l0_6, l0_5);
    uint32_t l1_61 = awzeal_lop3_b32<0xEAu>(l0_61, l0_57, l0_14);
    uint32_t l1_62 = awzeal_lop3_b32<0xF8u>(l0_62, l0_16, l0_58);
    uint32_t l1_63 = awzeal_lop3_b32<0xE8u>(l0_63, l0_22, l0_59);
    /* Layer 2: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l2_0 = awzeal_lop3_b32<0xECu>(l1_0, l1_21, l1_62);
    uint32_t l2_1 = awzeal_lop3_b32<0x11u>(l1_1, l1_38, l1_40);
    uint32_t l2_2 = awzeal_lop3_b32<0xF7u>(l1_2, l1_61, l1_3);
    uint32_t l2_3 = awzeal_lop3_b32<0xDDu>(l1_3, l1_39, l1_50);
    uint32_t l2_4 = awzeal_lop3_b32<0x9Fu>(l1_4, l1_60, l1_49);
    uint32_t l2_5 = awzeal_lop3_b32<0xDFu>(l1_5, l1_59, l1_48);
    uint32_t l2_6 = awzeal_lop3_b32<0xC0u>(l1_6, l1_2, l1_27);
    uint32_t l2_7 = awzeal_lop3_b32<0xC5u>(l1_7, l1_12, l1_13);
    uint32_t l2_8 = awzeal_lop3_b32<0xDAu>(l1_8, l1_23, l1_2);
    uint32_t l2_9 = awzeal_lop3_b32<0x65u>(l1_9, l1_62, l1_1);
    uint32_t l2_10 = awzeal_lop3_b32<0xDBu>(l1_10, l1_28, l1_4);
    uint32_t l2_11 = awzeal_lop3_b32<0x04u>(l1_11, l1_6, l1_43);
    uint32_t l2_12 = awzeal_lop3_b32<0xA0u>(l1_12, l1_20, l1_42);
    uint32_t l2_13 = awzeal_lop3_b32<0x51u>(l1_13, l1_24, l1_38);
    uint32_t l2_14 = awzeal_lop3_b32<0x40u>(l1_14, l1_52, l1_44);
    uint32_t l2_15 = awzeal_lop3_b32<0x3Au>(l1_15, l1_14, l1_16);
    uint32_t l2_16 = awzeal_lop3_b32<0x8Bu>(l1_16, l1_7, l1_22);
    uint32_t l2_17 = awzeal_lop3_b32<0xA4u>(l1_17, l1_31, l1_18);
    uint32_t l2_18 = awzeal_lop3_b32<0x77u>(l1_18, l1_26, l1_34);
    uint32_t l2_19 = awzeal_lop3_b32<0x07u>(l1_19, l1_37, l1_8);
    uint32_t l2_20 = awzeal_lop3_b32<0x0Cu>(l1_20, l1_56, l1_45);
    uint32_t l2_21 = awzeal_lop3_b32<0x12u>(l1_21, l1_47, l1_39);
    uint32_t l2_22 = awzeal_lop3_b32<0xB2u>(l1_22, l1_48, l1_58);
    uint32_t l2_23 = awzeal_lop3_b32<0x79u>(l1_23, l1_27, l1_36);
    uint32_t l2_24 = awzeal_lop3_b32<0xEFu>(l1_24, l1_11, l1_41);
    uint32_t l2_25 = awzeal_lop3_b32<0x32u>(l1_25, l1_36, l1_19);
    uint32_t l2_26 = awzeal_lop3_b32<0xEFu>(l1_26, l1_55, l1_25);
    uint32_t l2_27 = awzeal_lop3_b32<0xDDu>(l1_27, l1_46, l1_63);
    uint32_t l2_28 = awzeal_lop3_b32<0xAEu>(l1_28, l1_45, l1_5);
    uint32_t l2_29 = awzeal_lop3_b32<0xFAu>(l1_29, l1_19, l1_47);
    uint32_t l2_30 = awzeal_lop3_b32<0xFDu>(l1_30, l1_3, l1_46);
    uint32_t l2_31 = awzeal_lop3_b32<0x7Fu>(l1_31, l1_5, l1_16);
    uint32_t l2_32 = awzeal_lop3_b32<0x5Cu>(l1_32, l1_41, l1_28);
    uint32_t l2_33 = awzeal_lop3_b32<0x8Cu>(l1_33, l1_9, l1_32);
    uint32_t l2_34 = awzeal_lop3_b32<0x73u>(l1_34, l1_44, l1_30);
    uint32_t l2_35 = awzeal_lop3_b32<0x01u>(l1_35, l1_32, l1_54);
    uint32_t l2_36 = awzeal_lop3_b32<0xA0u>(l1_36, l1_50, l1_37);
    uint32_t l2_37 = awzeal_lop3_b32<0xAFu>(l1_37, l1_34, l1_55);
    uint32_t l2_38 = awzeal_lop3_b32<0xA0u>(l1_38, l1_33, l1_52);
    uint32_t l2_39 = awzeal_lop3_b32<0x02u>(l1_39, l1_58, l1_57);
    uint32_t l2_40 = awzeal_lop3_b32<0x13u>(l1_40, l1_15, l1_14);
    uint32_t l2_41 = awzeal_lop3_b32<0x2Bu>(l1_41, l1_53, l1_17);
    uint32_t l2_42 = awzeal_lop3_b32<0x44u>(l1_42, l1_43, l1_33);
    uint32_t l2_43 = awzeal_lop3_b32<0x4Eu>(l1_43, l1_16, l1_7);
    uint32_t l2_44 = awzeal_lop3_b32<0x90u>(l1_44, l1_13, l1_23);
    uint32_t l2_45 = awzeal_lop3_b32<0xFCu>(l1_45, l1_54, l1_29);
    uint32_t l2_46 = awzeal_lop3_b32<0xAFu>(l1_46, l1_17, l1_61);
    uint32_t l2_47 = awzeal_lop3_b32<0xABu>(l1_47, l1_1, l1_60);
    uint32_t l2_48 = awzeal_lop3_b32<0xB1u>(l1_48, l1_22, l1_9);
    uint32_t l2_49 = awzeal_lop3_b32<0x1Fu>(l1_49, l1_40, l1_26);
    uint32_t l2_50 = awzeal_lop3_b32<0xCFu>(l1_50, l1_18, l1_53);
    uint32_t l2_51 = awzeal_lop3_b32<0x7Fu>(l1_51, l1_25, l1_11);
    uint32_t l2_52 = awzeal_lop3_b32<0x04u>(l1_52, l1_63, l1_59);
    uint32_t l2_53 = awzeal_lop3_b32<0xDFu>(l1_53, l1_57, l1_24);
    uint32_t l2_54 = awzeal_lop3_b32<0x03u>(l1_54, l1_35, l1_31);
    uint32_t l2_55 = awzeal_lop3_b32<0xE6u>(l1_55, l1_8, l1_21);
    uint32_t l2_56 = awzeal_lop3_b32<0xBFu>(l1_56, l1_0, l1_20);
    uint32_t l2_57 = awzeal_lop3_b32<0x9Fu>(l1_57, l1_10, l1_0);
    uint32_t l2_58 = awzeal_lop3_b32<0xFCu>(l1_58, l1_29, l1_56);
    uint32_t l2_59 = awzeal_lop3_b32<0xBAu>(l1_59, l1_4, l1_12);
    uint32_t l2_60 = awzeal_lop3_b32<0x72u>(l1_60, l1_51, l1_10);
    uint32_t l2_61 = awzeal_lop3_b32<0xD5u>(l1_61, l1_43, l1_51);
    uint32_t l2_62 = awzeal_lop3_b32<0x08u>(l1_62, l1_49, l1_6);
    uint32_t l2_63 = awzeal_lop3_b32<0xB1u>(l1_63, l1_30, l1_35);
    /* Layer 3: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l3_0 = awzeal_lop3_b32<0xC5u>(l2_0, l2_30, l2_11);
    uint32_t l3_1 = awzeal_lop3_b32<0x08u>(l2_1, l2_46, l2_60);
    uint32_t l3_2 = awzeal_lop3_b32<0xCFu>(l2_2, l2_4, l2_14);
    uint32_t l3_3 = awzeal_lop3_b32<0x45u>(l2_3, l2_11, l2_13);
    uint32_t l3_4 = awzeal_lop3_b32<0x75u>(l2_4, l2_34, l2_39);
    uint32_t l3_5 = awzeal_lop3_b32<0xB1u>(l2_5, l2_43, l2_4);
    uint32_t l3_6 = awzeal_lop3_b32<0xCDu>(l2_6, l2_10, l2_3);
    uint32_t l3_7 = awzeal_lop3_b32<0x70u>(l2_7, l2_40, l2_52);
    uint32_t l3_8 = awzeal_lop3_b32<0xC9u>(l2_8, l2_13, l2_25);
    uint32_t l3_9 = awzeal_lop3_b32<0x71u>(l2_9, l2_62, l2_58);
    uint32_t l3_10 = awzeal_lop3_b32<0xDCu>(l2_10, l2_26, l2_30);
    uint32_t l3_11 = awzeal_lop3_b32<0x4Du>(l2_11, l2_63, l2_36);
    uint32_t l3_12 = awzeal_lop3_b32<0xB2u>(l2_12, l2_60, l2_53);
    uint32_t l3_13 = awzeal_lop3_b32<0x2Bu>(l2_13, l2_15, l2_7);
    uint32_t l3_14 = awzeal_lop3_b32<0x7Fu>(l2_14, l2_22, l2_16);
    uint32_t l3_15 = awzeal_lop3_b32<0xBFu>(l2_15, l2_39, l2_59);
    uint32_t l3_16 = awzeal_lop3_b32<0x4Du>(l2_16, l2_48, l2_19);
    uint32_t l3_17 = awzeal_lop3_b32<0x05u>(l2_17, l2_21, l2_55);
    uint32_t l3_18 = awzeal_lop3_b32<0xFCu>(l2_18, l2_56, l2_50);
    uint32_t l3_19 = awzeal_lop3_b32<0x32u>(l2_19, l2_9, l2_49);
    uint32_t l3_20 = awzeal_lop3_b32<0x30u>(l2_20, l2_29, l2_10);
    uint32_t l3_21 = awzeal_lop3_b32<0x01u>(l2_21, l2_7, l2_18);
    uint32_t l3_22 = awzeal_lop3_b32<0xE4u>(l2_22, l2_19, l2_51);
    uint32_t l3_23 = awzeal_lop3_b32<0xD2u>(l2_23, l2_3, l2_8);
    uint32_t l3_24 = awzeal_lop3_b32<0xD4u>(l2_24, l2_58, l2_48);
    uint32_t l3_25 = awzeal_lop3_b32<0x71u>(l2_25, l2_50, l2_2);
    uint32_t l3_26 = awzeal_lop3_b32<0xBBu>(l2_26, l2_44, l2_5);
    uint32_t l3_27 = awzeal_lop3_b32<0x8Cu>(l2_27, l2_28, l2_38);
    uint32_t l3_28 = awzeal_lop3_b32<0xD4u>(l2_28, l2_38, l2_44);
    uint32_t l3_29 = awzeal_lop3_b32<0x47u>(l2_29, l2_42, l2_46);
    uint32_t l3_30 = awzeal_lop3_b32<0x73u>(l2_30, l2_14, l2_23);
    uint32_t l3_31 = awzeal_lop3_b32<0xEEu>(l2_31, l2_36, l2_9);
    uint32_t l3_32 = awzeal_lop3_b32<0xF1u>(l2_32, l2_53, l2_41);
    uint32_t l3_33 = awzeal_lop3_b32<0x4Eu>(l2_33, l2_16, l2_54);
    uint32_t l3_34 = awzeal_lop3_b32<0x41u>(l2_34, l2_54, l2_57);
    uint32_t l3_35 = awzeal_lop3_b32<0xD3u>(l2_35, l2_41, l2_33);
    uint32_t l3_36 = awzeal_lop3_b32<0x8Eu>(l2_36, l2_32, l2_61);
    uint32_t l3_37 = awzeal_lop3_b32<0xB8u>(l2_37, l2_31, l2_20);
    uint32_t l3_38 = awzeal_lop3_b32<0xD4u>(l2_38, l2_47, l2_12);
    uint32_t l3_39 = awzeal_lop3_b32<0x53u>(l2_39, l2_57, l2_37);
    uint32_t l3_40 = awzeal_lop3_b32<0x17u>(l2_40, l2_2, l2_1);
    uint32_t l3_41 = awzeal_lop3_b32<0x6Fu>(l2_41, l2_12, l2_21);
    uint32_t l3_42 = awzeal_lop3_b32<0x86u>(l2_42, l2_23, l2_43);
    uint32_t l3_43 = awzeal_lop3_b32<0x04u>(l2_43, l2_1, l2_24);
    uint32_t l3_44 = awzeal_lop3_b32<0x65u>(l2_44, l2_55, l2_29);
    uint32_t l3_45 = awzeal_lop3_b32<0x74u>(l2_45, l2_59, l2_32);
    uint32_t l3_46 = awzeal_lop3_b32<0xFCu>(l2_46, l2_52, l2_31);
    uint32_t l3_47 = awzeal_lop3_b32<0x19u>(l2_47, l2_5, l2_0);
    uint32_t l3_48 = awzeal_lop3_b32<0x11u>(l2_48, l2_20, l2_22);
    uint32_t l3_49 = awzeal_lop3_b32<0x20u>(l2_49, l2_51, l2_62);
    uint32_t l3_50 = awzeal_lop3_b32<0xABu>(l2_50, l2_24, l2_47);
    uint32_t l3_51 = awzeal_lop3_b32<0xEEu>(l2_51, l2_25, l2_26);
    uint32_t l3_52 = awzeal_lop3_b32<0x10u>(l2_52, l2_6, l2_40);
    uint32_t l3_53 = awzeal_lop3_b32<0xF3u>(l2_53, l2_37, l2_17);
    uint32_t l3_54 = awzeal_lop3_b32<0x7Fu>(l2_54, l2_0, l2_35);
    uint32_t l3_55 = awzeal_lop3_b32<0xF1u>(l2_55, l2_33, l2_43);
    uint32_t l3_56 = awzeal_lop3_b32<0x01u>(l2_56, l2_8, l2_45);
    uint32_t l3_57 = awzeal_lop3_b32<0xEAu>(l2_57, l2_61, l2_34);
    uint32_t l3_58 = awzeal_lop3_b32<0xB0u>(l2_58, l2_27, l2_28);
    uint32_t l3_59 = awzeal_lop3_b32<0xE0u>(l2_59, l2_45, l2_56);
    uint32_t l3_60 = awzeal_lop3_b32<0x31u>(l2_60, l2_17, l2_15);
    uint32_t l3_61 = awzeal_lop3_b32<0x22u>(l2_61, l2_18, l2_63);
    uint32_t l3_62 = awzeal_lop3_b32<0x47u>(l2_62, l2_49, l2_28);
    uint32_t l3_63 = awzeal_lop3_b32<0x71u>(l2_63, l2_35, l2_6);
    /* Layer 4: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l4_0 = awzeal_lop3_b32<0xB2u>(l3_0, l3_60, l3_12);
    uint32_t l4_1 = awzeal_lop3_b32<0x74u>(l3_1, l3_51, l3_55);
    uint32_t l4_2 = awzeal_lop3_b32<0x27u>(l3_2, l3_9, l3_34);
    uint32_t l4_3 = awzeal_lop3_b32<0xD8u>(l3_3, l3_32, l3_46);
    uint32_t l4_4 = awzeal_lop3_b32<0x2Eu>(l3_4, l3_47, l3_61);
    uint32_t l4_5 = awzeal_lop3_b32<0x5Au>(l3_5, l3_11, l3_6);
    uint32_t l4_6 = awzeal_lop3_b32<0x4Bu>(l3_6, l3_41, l3_13);
    uint32_t l4_7 = awzeal_lop3_b32<0x2Eu>(l3_7, l3_50, l3_31);
    uint32_t l4_8 = awzeal_lop3_b32<0x2Eu>(l3_8, l3_59, l3_9);
    uint32_t l4_9 = awzeal_lop3_b32<0x95u>(l3_9, l3_61, l3_23);
    uint32_t l4_10 = awzeal_lop3_b32<0x4Du>(l3_10, l3_1, l3_2);
    uint32_t l4_11 = awzeal_lop3_b32<0x3Cu>(l3_11, l3_22, l3_39);
    uint32_t l4_12 = awzeal_lop3_b32<0x2Bu>(l3_12, l3_55, l3_2);
    uint32_t l4_13 = awzeal_lop3_b32<0xD1u>(l3_13, l3_63, l3_4);
    uint32_t l4_14 = awzeal_lop3_b32<0xC9u>(l3_14, l3_36, l3_10);
    uint32_t l4_15 = awzeal_lop3_b32<0x8Du>(l3_15, l3_35, l3_60);
    uint32_t l4_16 = awzeal_lop3_b32<0x5Au>(l3_16, l3_24, l3_26);
    uint32_t l4_17 = awzeal_lop3_b32<0xE8u>(l3_17, l3_6, l3_3);
    uint32_t l4_18 = awzeal_lop3_b32<0x74u>(l3_18, l3_2, l3_11);
    uint32_t l4_19 = awzeal_lop3_b32<0x63u>(l3_19, l3_46, l3_15);
    uint32_t l4_20 = awzeal_lop3_b32<0x65u>(l3_20, l3_52, l3_24);
    uint32_t l4_21 = awzeal_lop3_b32<0x53u>(l3_21, l3_43, l3_56);
    uint32_t l4_22 = awzeal_lop3_b32<0xACu>(l3_22, l3_4, l3_16);
    uint32_t l4_23 = awzeal_lop3_b32<0xA9u>(l3_23, l3_18, l3_51);
    uint32_t l4_24 = awzeal_lop3_b32<0x56u>(l3_24, l3_53, l3_29);
    uint32_t l4_25 = awzeal_lop3_b32<0xE8u>(l3_25, l3_16, l3_17);
    uint32_t l4_26 = awzeal_lop3_b32<0xC6u>(l3_26, l3_45, l3_20);
    uint32_t l4_27 = awzeal_lop3_b32<0xE2u>(l3_27, l3_21, l3_28);
    uint32_t l4_28 = awzeal_lop3_b32<0x8Bu>(l3_28, l3_17, l3_21);
    uint32_t l4_29 = awzeal_lop3_b32<0x2Bu>(l3_29, l3_20, l3_22);
    uint32_t l4_30 = awzeal_lop3_b32<0x88u>(l3_30, l3_37, l3_49);
    uint32_t l4_31 = awzeal_lop3_b32<0x69u>(l3_31, l3_34, l3_50);
    uint32_t l4_32 = awzeal_lop3_b32<0x2Eu>(l3_32, l3_0, l3_62);
    uint32_t l4_33 = awzeal_lop3_b32<0x56u>(l3_33, l3_8, l3_38);
    uint32_t l4_34 = awzeal_lop3_b32<0x8Fu>(l3_34, l3_7, l3_53);
    uint32_t l4_35 = awzeal_lop3_b32<0x59u>(l3_35, l3_44, l3_32);
    uint32_t l4_36 = awzeal_lop3_b32<0x56u>(l3_36, l3_58, l3_59);
    uint32_t l4_37 = awzeal_lop3_b32<0xCAu>(l3_37, l3_40, l3_28);
    uint32_t l4_38 = awzeal_lop3_b32<0xD8u>(l3_38, l3_13, l3_30);
    uint32_t l4_39 = awzeal_lop3_b32<0x4Eu>(l3_39, l3_10, l3_18);
    uint32_t l4_40 = awzeal_lop3_b32<0x1Bu>(l3_40, l3_27, l3_37);
    uint32_t l4_41 = awzeal_lop3_b32<0x2Du>(l3_41, l3_23, l3_59);
    uint32_t l4_42 = awzeal_lop3_b32<0x47u>(l3_42, l3_54, l3_45);
    uint32_t l4_43 = awzeal_lop3_b32<0x87u>(l3_43, l3_42, l3_44);
    uint32_t l4_44 = awzeal_lop3_b32<0x72u>(l3_44, l3_48, l3_33);
    uint32_t l4_45 = awzeal_lop3_b32<0x8Du>(l3_45, l3_25, l3_41);
    uint32_t l4_46 = awzeal_lop3_b32<0x5Au>(l3_46, l3_14, l3_48);
    uint32_t l4_47 = awzeal_lop3_b32<0xA6u>(l3_47, l3_28, l3_54);
    uint32_t l4_48 = awzeal_lop3_b32<0x72u>(l3_48, l3_29, l3_42);
    uint32_t l4_49 = awzeal_lop3_b32<0xC0u>(l3_49, l3_38, l3_52);
    uint32_t l4_50 = awzeal_lop3_b32<0xC3u>(l3_50, l3_62, l3_19);
    uint32_t l4_51 = awzeal_lop3_b32<0x3Au>(l3_51, l3_26, l3_25);
    uint32_t l4_52 = awzeal_lop3_b32<0xE0u>(l3_52, l3_57, l3_7);
    uint32_t l4_53 = awzeal_lop3_b32<0x4Eu>(l3_53, l3_3, l3_5);
    uint32_t l4_54 = awzeal_lop3_b32<0x56u>(l3_54, l3_31, l3_40);
    uint32_t l4_55 = awzeal_lop3_b32<0x27u>(l3_55, l3_15, l3_14);
    uint32_t l4_56 = awzeal_lop3_b32<0xD2u>(l3_56, l3_33, l3_44);
    uint32_t l4_57 = awzeal_lop3_b32<0x1Eu>(l3_57, l3_12, l3_47);
    uint32_t l4_58 = awzeal_lop3_b32<0x1Bu>(l3_58, l3_49, l3_57);
    uint32_t l4_59 = awzeal_lop3_b32<0x5Au>(l3_59, l3_56, l3_9);
    uint32_t l4_60 = awzeal_lop3_b32<0xC5u>(l3_60, l3_19, l3_63);
    uint32_t l4_61 = awzeal_lop3_b32<0x1Du>(l3_61, l3_39, l3_36);
    uint32_t l4_62 = awzeal_lop3_b32<0xD4u>(l3_62, l3_30, l3_35);
    uint32_t l4_63 = awzeal_lop3_b32<0x66u>(l3_63, l3_5, l3_0);
    /* Layer 5: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l5_0 = awzeal_lop3_b32<0x4Du>(l4_15, l4_6, l4_38);
    uint32_t l5_1 = awzeal_lop3_b32<0x47u>(l4_3, l4_55, l4_14);
    uint32_t l5_2 = awzeal_lop3_b32<0x71u>(l4_7, l4_45, l4_44);
    uint32_t l5_3 = awzeal_lop3_b32<0x71u>(l4_9, l4_31, l4_53);
    uint32_t l5_4 = awzeal_lop3_b32<0x99u>(l4_1, l4_52, l4_37);
    uint32_t l5_5 = awzeal_lop3_b32<0x8Eu>(l4_39, l4_35, l4_26);
    uint32_t l5_6 = awzeal_lop3_b32<0xCAu>(l4_56, l4_47, l4_61);
    uint32_t l5_7 = awzeal_lop3_b32<0x5Au>(l4_58, l4_2, l4_51);
    uint32_t l5_8 = awzeal_lop3_b32<0x99u>(l4_48, l4_51, l4_1);
    uint32_t l5_9 = awzeal_lop3_b32<0xC3u>(l4_38, l4_49, l4_33);
    uint32_t l5_10 = awzeal_lop3_b32<0x1Du>(l4_27, l4_23, l4_60);
    uint32_t l5_11 = awzeal_lop3_b32<0xE8u>(l4_61, l4_40, l4_36);
    uint32_t l5_12 = awzeal_lop3_b32<0xD8u>(l4_5, l4_26, l4_24);
    uint32_t l5_13 = awzeal_lop3_b32<0x36u>(l4_34, l4_37, l4_62);
    uint32_t l5_14 = awzeal_lop3_b32<0x5Au>(l4_22, l4_59, l4_30);
    uint32_t l5_15 = awzeal_lop3_b32<0xD8u>(l4_11, l4_0, l4_9);
    uint32_t l5_16 = awzeal_lop3_b32<0xCAu>(l4_25, l4_42, l4_3);
    uint32_t l5_17 = awzeal_lop3_b32<0x95u>(l4_8, l4_4, l4_54);
    uint32_t l5_18 = awzeal_lop3_b32<0xD1u>(l4_13, l4_29, l4_16);
    uint32_t l5_19 = awzeal_lop3_b32<0x3Cu>(l4_43, l4_32, l4_20);
    uint32_t l5_20 = awzeal_lop3_b32<0x1Du>(l4_41, l4_60, l4_28);
    uint32_t l5_21 = awzeal_lop3_b32<0xD8u>(l4_10, l4_14, l4_23);
    uint32_t l5_22 = awzeal_lop3_b32<0x99u>(l4_46, l4_24, l4_15);
    uint32_t l5_23 = awzeal_lop3_b32<0xC3u>(l4_36, l4_28, l4_6);
    uint32_t l5_24 = awzeal_lop3_b32<0x5Au>(l4_54, l4_57, l4_21);
    uint32_t l5_25 = awzeal_lop3_b32<0xC5u>(l4_62, l4_63, l4_0);
    uint32_t l5_26 = awzeal_lop3_b32<0x99u>(l4_18, l4_53, l4_41);
    uint32_t l5_27 = awzeal_lop3_b32<0xC5u>(l4_19, l4_30, l4_32);
    uint32_t l5_28 = awzeal_lop3_b32<0xD1u>(l4_44, l4_12, l4_43);
    uint32_t l5_29 = awzeal_lop3_b32<0x59u>(l4_16, l4_50, l4_11);
    uint32_t l5_30 = awzeal_lop3_b32<0xC3u>(l4_33, l4_20, l4_18);
    uint32_t l5_31 = awzeal_lop3_b32<0xC3u>(l4_21, l4_17, l4_10);
    uint32_t c0_lo_s1 = awzeal_lop3_b32<0x96u>(l5_0, l5_1, l5_2);
    uint32_t c0_lo_c1 = awzeal_lop3_b32<0xE8u>(l5_0, l5_1, l5_2);
    uint32_t c0_lo_s2 = awzeal_lop3_b32<0x96u>(l5_3, l5_4, l5_5);
    uint32_t c0_lo_c2 = awzeal_lop3_b32<0xE8u>(l5_3, l5_4, l5_5);
    uint32_t c0_lo_s3 = awzeal_lop3_b32<0x96u>(c0_lo_s1, c0_lo_s2, l5_6);
    uint32_t c0_lo_c3 = awzeal_lop3_b32<0xE8u>(c0_lo_s1, c0_lo_s2, l5_6);
    uint32_t c0_a0 = c0_lo_s3 ^ l5_7;
    uint32_t c0_lo_c4 = c0_lo_s3 & l5_7;
    uint32_t c0_lo_t1 = awzeal_lop3_b32<0x96u>(c0_lo_c1, c0_lo_c2, c0_lo_c3);
    uint32_t c0_lo_d1 = awzeal_lop3_b32<0xE8u>(c0_lo_c1, c0_lo_c2, c0_lo_c3);
    uint32_t c0_a1 = c0_lo_t1 ^ c0_lo_c4;
    uint32_t c0_lo_d2 = c0_lo_t1 & c0_lo_c4;
    uint32_t c0_a2 = c0_lo_d1 ^ c0_lo_d2;
    uint32_t c0_a3 = c0_lo_d1 & c0_lo_d2;
    uint32_t c0_hi_s1 = awzeal_lop3_b32<0x96u>(l5_8, l5_9, l5_10);
    uint32_t c0_hi_c1 = awzeal_lop3_b32<0xE8u>(l5_8, l5_9, l5_10);
    uint32_t c0_hi_s2 = awzeal_lop3_b32<0x96u>(l5_11, l5_12, l5_13);
    uint32_t c0_hi_c2 = awzeal_lop3_b32<0xE8u>(l5_11, l5_12, l5_13);
    uint32_t c0_hi_s3 = awzeal_lop3_b32<0x96u>(c0_hi_s1, c0_hi_s2, l5_14);
    uint32_t c0_hi_c3 = awzeal_lop3_b32<0xE8u>(c0_hi_s1, c0_hi_s2, l5_14);
    uint32_t c0_b0 = c0_hi_s3 ^ l5_15;
    uint32_t c0_hi_c4 = c0_hi_s3 & l5_15;
    uint32_t c0_hi_t1 = awzeal_lop3_b32<0x96u>(c0_hi_c1, c0_hi_c2, c0_hi_c3);
    uint32_t c0_hi_d1 = awzeal_lop3_b32<0xE8u>(c0_hi_c1, c0_hi_c2, c0_hi_c3);
    uint32_t c0_b1 = c0_hi_t1 ^ c0_hi_c4;
    uint32_t c0_hi_d2 = c0_hi_t1 & c0_hi_c4;
    uint32_t c0_b2 = c0_hi_d1 ^ c0_hi_d2;
    uint32_t c0_b3 = c0_hi_d1 & c0_hi_d2;
    uint32_t s0_0 = c0_a0 ^ c0_b0;
    uint32_t c0_k0 = c0_a0 & c0_b0;
    uint32_t s0_1 = awzeal_lop3_b32<0x96u>(c0_a1, c0_b1, c0_k0);
    uint32_t c0_k1 = awzeal_lop3_b32<0xE8u>(c0_a1, c0_b1, c0_k0);
    uint32_t s0_2 = awzeal_lop3_b32<0x96u>(c0_a2, c0_b2, c0_k1);
    uint32_t c0_k2 = awzeal_lop3_b32<0xE8u>(c0_a2, c0_b2, c0_k1);
    uint32_t s0_3 = awzeal_lop3_b32<0x96u>(c0_a3, c0_b3, c0_k2);
    uint32_t s0_4 = awzeal_lop3_b32<0xE8u>(c0_a3, c0_b3, c0_k2);
    uint32_t c1_lo_s1 = awzeal_lop3_b32<0x96u>(l5_16, l5_17, l5_18);
    uint32_t c1_lo_c1 = awzeal_lop3_b32<0xE8u>(l5_16, l5_17, l5_18);
    uint32_t c1_lo_s2 = awzeal_lop3_b32<0x96u>(l5_19, l5_20, l5_21);
    uint32_t c1_lo_c2 = awzeal_lop3_b32<0xE8u>(l5_19, l5_20, l5_21);
    uint32_t c1_lo_s3 = awzeal_lop3_b32<0x96u>(c1_lo_s1, c1_lo_s2, l5_22);
    uint32_t c1_lo_c3 = awzeal_lop3_b32<0xE8u>(c1_lo_s1, c1_lo_s2, l5_22);
    uint32_t c1_a0 = c1_lo_s3 ^ l5_23;
    uint32_t c1_lo_c4 = c1_lo_s3 & l5_23;
    uint32_t c1_lo_t1 = awzeal_lop3_b32<0x96u>(c1_lo_c1, c1_lo_c2, c1_lo_c3);
    uint32_t c1_lo_d1 = awzeal_lop3_b32<0xE8u>(c1_lo_c1, c1_lo_c2, c1_lo_c3);
    uint32_t c1_a1 = c1_lo_t1 ^ c1_lo_c4;
    uint32_t c1_lo_d2 = c1_lo_t1 & c1_lo_c4;
    uint32_t c1_a2 = c1_lo_d1 ^ c1_lo_d2;
    uint32_t c1_a3 = c1_lo_d1 & c1_lo_d2;
    uint32_t c1_hi_s1 = awzeal_lop3_b32<0x96u>(l5_24, l5_25, l5_26);
    uint32_t c1_hi_c1 = awzeal_lop3_b32<0xE8u>(l5_24, l5_25, l5_26);
    uint32_t c1_hi_s2 = awzeal_lop3_b32<0x96u>(l5_27, l5_28, l5_29);
    uint32_t c1_hi_c2 = awzeal_lop3_b32<0xE8u>(l5_27, l5_28, l5_29);
    uint32_t c1_hi_s3 = awzeal_lop3_b32<0x96u>(c1_hi_s1, c1_hi_s2, l5_30);
    uint32_t c1_hi_c3 = awzeal_lop3_b32<0xE8u>(c1_hi_s1, c1_hi_s2, l5_30);
    uint32_t c1_b0 = c1_hi_s3 ^ l5_31;
    uint32_t c1_hi_c4 = c1_hi_s3 & l5_31;
    uint32_t c1_hi_t1 = awzeal_lop3_b32<0x96u>(c1_hi_c1, c1_hi_c2, c1_hi_c3);
    uint32_t c1_hi_d1 = awzeal_lop3_b32<0xE8u>(c1_hi_c1, c1_hi_c2, c1_hi_c3);
    uint32_t c1_b1 = c1_hi_t1 ^ c1_hi_c4;
    uint32_t c1_hi_d2 = c1_hi_t1 & c1_hi_c4;
    uint32_t c1_b2 = c1_hi_d1 ^ c1_hi_d2;
    uint32_t c1_b3 = c1_hi_d1 & c1_hi_d2;
    uint32_t s1_0 = c1_a0 ^ c1_b0;
    uint32_t c1_k0 = c1_a0 & c1_b0;
    uint32_t s1_1 = awzeal_lop3_b32<0x96u>(c1_a1, c1_b1, c1_k0);
    uint32_t c1_k1 = awzeal_lop3_b32<0xE8u>(c1_a1, c1_b1, c1_k0);
    uint32_t s1_2 = awzeal_lop3_b32<0x96u>(c1_a2, c1_b2, c1_k1);
    uint32_t c1_k2 = awzeal_lop3_b32<0xE8u>(c1_a2, c1_b2, c1_k1);
    uint32_t s1_3 = awzeal_lop3_b32<0x96u>(c1_a3, c1_b3, c1_k2);
    uint32_t s1_4 = awzeal_lop3_b32<0xE8u>(c1_a3, c1_b3, c1_k2);
    uint32_t cmp_bw = (~s0_0) & s1_0;
    cmp_bw = awzeal_lop3_b32<0x8Eu>(s0_1, s1_1, cmp_bw);
    cmp_bw = awzeal_lop3_b32<0x8Eu>(s0_2, s1_2, cmp_bw);
    cmp_bw = awzeal_lop3_b32<0x8Eu>(s0_3, s1_3, cmp_bw);
    cmp_bw = awzeal_lop3_b32<0x8Eu>(s0_4, s1_4, cmp_bw);
    uint32_t verdict_mask = cmp_bw;
    return verdict_mask;
}

extern "C" __device__ __noinline__ uint32_t awzeal_lop3_thinkgate_eval_body(AwzealLop3Input16 x) {
    return awzeal_lop3_thinkgate_eval_inline(x);
}

/* Raw 5-bit bit-sliced scores (s0_0..4, s1_0..4) + verdict for bit-exact parity */
static __device__ __forceinline__ AwzealLop3BinaryOut awzeal_lop3_thinkgate_eval_detailed(AwzealLop3Input16 x) {
    /* Layer 0: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l0_0 = awzeal_lop3_b32<0xDBu>(x.w[0], x.w[2], x.w[7]);
    uint32_t l0_1 = awzeal_lop3_b32<0xB2u>(x.w[6], x.w[1], x.w[12]);
    uint32_t l0_2 = awzeal_lop3_b32<0x0Au>(x.w[15], x.w[12], x.w[10]);
    uint32_t l0_3 = awzeal_lop3_b32<0x77u>(x.w[9], x.w[7], x.w[15]);
    uint32_t l0_4 = awzeal_lop3_b32<0x02u>(x.w[2], x.w[3], x.w[4]);
    uint32_t l0_5 = awzeal_lop3_b32<0x21u>(x.w[10], x.w[11], x.w[13]);
    uint32_t l0_6 = awzeal_lop3_b32<0xF3u>(x.w[11], x.w[13], x.w[14]);
    uint32_t l0_7 = awzeal_lop3_b32<0x1Fu>(x.w[13], x.w[8], x.w[5]);
    uint32_t l0_8 = awzeal_lop3_b32<0xDDu>(x.w[3], x.w[5], x.w[0]);
    uint32_t l0_9 = awzeal_lop3_b32<0xC3u>(x.w[7], x.w[11], x.w[1]);
    uint32_t l0_10 = awzeal_lop3_b32<0xC8u>(x.w[4], x.w[0], x.w[5]);
    uint32_t l0_11 = awzeal_lop3_b32<0x51u>(x.w[14], x.w[15], x.w[11]);
    uint32_t l0_12 = awzeal_lop3_b32<0x80u>(x.w[1], x.w[4], x.w[9]);
    uint32_t l0_13 = awzeal_lop3_b32<0x0Au>(x.w[12], x.w[6], x.w[7]);
    uint32_t l0_14 = awzeal_lop3_b32<0xCFu>(x.w[5], x.w[14], x.w[8]);
    uint32_t l0_15 = awzeal_lop3_b32<0xC0u>(x.w[8], x.w[9], x.w[3]);
    uint32_t l0_16 = awzeal_lop3_b32<0x9Bu>(x.w[10], x.w[5], x.w[7]);
    uint32_t l0_17 = awzeal_lop3_b32<0x31u>(x.w[4], x.w[2], x.w[10]);
    uint32_t l0_18 = awzeal_lop3_b32<0x32u>(x.w[7], x.w[9], x.w[11]);
    uint32_t l0_19 = awzeal_lop3_b32<0x5Cu>(x.w[5], x.w[6], x.w[2]);
    uint32_t l0_20 = awzeal_lop3_b32<0x01u>(x.w[0], x.w[4], x.w[14]);
    uint32_t l0_21 = awzeal_lop3_b32<0x07u>(x.w[9], x.w[3], x.w[4]);
    uint32_t l0_22 = awzeal_lop3_b32<0xFEu>(x.w[12], x.w[14], x.w[15]);
    uint32_t l0_23 = awzeal_lop3_b32<0x5Du>(x.w[11], x.w[8], x.w[9]);
    uint32_t l0_24 = awzeal_lop3_b32<0xFDu>(x.w[15], x.w[11], x.w[6]);
    uint32_t l0_25 = awzeal_lop3_b32<0xBFu>(x.w[1], x.w[0], x.w[2]);
    uint32_t l0_26 = awzeal_lop3_b32<0x56u>(x.w[8], x.w[15], x.w[3]);
    uint32_t l0_27 = awzeal_lop3_b32<0xBBu>(x.w[14], x.w[7], x.w[13]);
    uint32_t l0_28 = awzeal_lop3_b32<0x75u>(x.w[3], x.w[1], x.w[12]);
    uint32_t l0_29 = awzeal_lop3_b32<0xB5u>(x.w[2], x.w[12], x.w[5]);
    uint32_t l0_30 = awzeal_lop3_b32<0xF1u>(x.w[13], x.w[14], x.w[1]);
    uint32_t l0_31 = awzeal_lop3_b32<0x28u>(x.w[6], x.w[10], x.w[8]);
    uint32_t l0_32 = awzeal_lop3_b32<0x13u>(x.w[0], x.w[9], x.w[1]);
    uint32_t l0_33 = awzeal_lop3_b32<0x20u>(x.w[12], x.w[8], x.w[0]);
    uint32_t l0_34 = awzeal_lop3_b32<0x3Bu>(x.w[7], x.w[10], x.w[14]);
    uint32_t l0_35 = awzeal_lop3_b32<0x77u>(x.w[6], x.w[11], x.w[12]);
    uint32_t l0_36 = awzeal_lop3_b32<0x60u>(x.w[5], x.w[6], x.w[15]);
    uint32_t l0_37 = awzeal_lop3_b32<0xAEu>(x.w[11], x.w[0], x.w[12]);
    uint32_t l0_38 = awzeal_lop3_b32<0xEAu>(x.w[8], x.w[1], x.w[7]);
    uint32_t l0_39 = awzeal_lop3_b32<0x2Au>(x.w[13], x.w[14], x.w[5]);
    uint32_t l0_40 = awzeal_lop3_b32<0x72u>(x.w[3], x.w[12], x.w[10]);
    uint32_t l0_41 = awzeal_lop3_b32<0x50u>(x.w[14], x.w[3], x.w[9]);
    uint32_t l0_42 = awzeal_lop3_b32<0xBFu>(x.w[4], x.w[6], x.w[7]);
    uint32_t l0_43 = awzeal_lop3_b32<0x05u>(x.w[9], x.w[14], x.w[8]);
    uint32_t l0_44 = awzeal_lop3_b32<0x0Cu>(x.w[10], x.w[7], x.w[2]);
    uint32_t l0_45 = awzeal_lop3_b32<0x7Fu>(x.w[15], x.w[4], x.w[13]);
    uint32_t l0_46 = awzeal_lop3_b32<0x2Fu>(x.w[2], x.w[15], x.w[3]);
    uint32_t l0_47 = awzeal_lop3_b32<0xFCu>(x.w[1], x.w[2], x.w[4]);
    uint32_t l0_48 = awzeal_lop3_b32<0x42u>(x.w[3], x.w[1], x.w[8]);
    uint32_t l0_49 = awzeal_lop3_b32<0x3Au>(x.w[15], x.w[9], x.w[14]);
    uint32_t l0_50 = awzeal_lop3_b32<0x23u>(x.w[9], x.w[0], x.w[5]);
    uint32_t l0_51 = awzeal_lop3_b32<0x54u>(x.w[6], x.w[14], x.w[12]);
    uint32_t l0_52 = awzeal_lop3_b32<0x07u>(x.w[11], x.w[2], x.w[10]);
    uint32_t l0_53 = awzeal_lop3_b32<0xCDu>(x.w[1], x.w[13], x.w[4]);
    uint32_t l0_54 = awzeal_lop3_b32<0x7Fu>(x.w[14], x.w[4], x.w[6]);
    uint32_t l0_55 = awzeal_lop3_b32<0xEAu>(x.w[10], x.w[6], x.w[7]);
    uint32_t l0_56 = awzeal_lop3_b32<0x2Au>(x.w[8], x.w[15], x.w[1]);
    uint32_t l0_57 = awzeal_lop3_b32<0xEAu>(x.w[12], x.w[8], x.w[15]);
    uint32_t l0_58 = awzeal_lop3_b32<0x08u>(x.w[0], x.w[5], x.w[11]);
    uint32_t l0_59 = awzeal_lop3_b32<0xDDu>(x.w[4], x.w[11], x.w[13]);
    uint32_t l0_60 = awzeal_lop3_b32<0x3Fu>(x.w[5], x.w[3], x.w[2]);
    uint32_t l0_61 = awzeal_lop3_b32<0xF8u>(x.w[7], x.w[12], x.w[3]);
    uint32_t l0_62 = awzeal_lop3_b32<0x03u>(x.w[2], x.w[7], x.w[9]);
    uint32_t l0_63 = awzeal_lop3_b32<0x8Au>(x.w[13], x.w[10], x.w[0]);
    /* Layer 1: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l1_0 = awzeal_lop3_b32<0x74u>(l0_0, l0_17, l0_27);
    uint32_t l1_1 = awzeal_lop3_b32<0x84u>(l0_1, l0_49, l0_23);
    uint32_t l1_2 = awzeal_lop3_b32<0xACu>(l0_2, l0_33, l0_50);
    uint32_t l1_3 = awzeal_lop3_b32<0xDFu>(l0_3, l0_7, l0_41);
    uint32_t l1_4 = awzeal_lop3_b32<0x44u>(l0_4, l0_21, l0_22);
    uint32_t l1_5 = awzeal_lop3_b32<0xA0u>(l0_5, l0_4, l0_26);
    uint32_t l1_6 = awzeal_lop3_b32<0xE4u>(l0_6, l0_28, l0_45);
    uint32_t l1_7 = awzeal_lop3_b32<0xDCu>(l0_7, l0_47, l0_3);
    uint32_t l1_8 = awzeal_lop3_b32<0xD5u>(l0_8, l0_24, l0_7);
    uint32_t l1_9 = awzeal_lop3_b32<0x59u>(l0_9, l0_46, l0_60);
    uint32_t l1_10 = awzeal_lop3_b32<0x14u>(l0_10, l0_39, l0_30);
    uint32_t l1_11 = awzeal_lop3_b32<0xEFu>(l0_11, l0_12, l0_17);
    uint32_t l1_12 = awzeal_lop3_b32<0xEFu>(l0_12, l0_60, l0_24);
    uint32_t l1_13 = awzeal_lop3_b32<0xBFu>(l0_13, l0_38, l0_31);
    uint32_t l1_14 = awzeal_lop3_b32<0x37u>(l0_14, l0_50, l0_54);
    uint32_t l1_15 = awzeal_lop3_b32<0xC0u>(l0_15, l0_63, l0_29);
    uint32_t l1_16 = awzeal_lop3_b32<0x3Bu>(l0_16, l0_59, l0_0);
    uint32_t l1_17 = awzeal_lop3_b32<0xC0u>(l0_17, l0_3, l0_1);
    uint32_t l1_18 = awzeal_lop3_b32<0x85u>(l0_18, l0_43, l0_12);
    uint32_t l1_19 = awzeal_lop3_b32<0x22u>(l0_19, l0_61, l0_40);
    uint32_t l1_20 = awzeal_lop3_b32<0xDFu>(l0_20, l0_26, l0_36);
    uint32_t l1_21 = awzeal_lop3_b32<0x4Fu>(l0_21, l0_51, l0_16);
    uint32_t l1_22 = awzeal_lop3_b32<0xE8u>(l0_22, l0_32, l0_51);
    uint32_t l1_23 = awzeal_lop3_b32<0xFEu>(l0_23, l0_25, l0_35);
    uint32_t l1_24 = awzeal_lop3_b32<0x08u>(l0_24, l0_36, l0_48);
    uint32_t l1_25 = awzeal_lop3_b32<0x23u>(l0_25, l0_30, l0_32);
    uint32_t l1_26 = awzeal_lop3_b32<0x40u>(l0_26, l0_44, l0_10);
    uint32_t l1_27 = awzeal_lop3_b32<0xC4u>(l0_27, l0_19, l0_47);
    uint32_t l1_28 = awzeal_lop3_b32<0xC5u>(l0_28, l0_37, l0_18);
    uint32_t l1_29 = awzeal_lop3_b32<0xFAu>(l0_29, l0_53, l0_55);
    uint32_t l1_30 = awzeal_lop3_b32<0xABu>(l0_30, l0_8, l0_19);
    uint32_t l1_31 = awzeal_lop3_b32<0x10u>(l0_31, l0_55, l0_8);
    uint32_t l1_32 = awzeal_lop3_b32<0x0Du>(l0_32, l0_34, l0_33);
    uint32_t l1_33 = awzeal_lop3_b32<0xDBu>(l0_33, l0_56, l0_52);
    uint32_t l1_34 = awzeal_lop3_b32<0x1Cu>(l0_34, l0_12, l0_42);
    uint32_t l1_35 = awzeal_lop3_b32<0xF7u>(l0_35, l0_45, l0_43);
    uint32_t l1_36 = awzeal_lop3_b32<0x77u>(l0_36, l0_5, l0_61);
    uint32_t l1_37 = awzeal_lop3_b32<0xA8u>(l0_37, l0_27, l0_34);
    uint32_t l1_38 = awzeal_lop3_b32<0x31u>(l0_38, l0_52, l0_46);
    uint32_t l1_39 = awzeal_lop3_b32<0xF7u>(l0_39, l0_35, l0_15);
    uint32_t l1_40 = awzeal_lop3_b32<0x15u>(l0_40, l0_2, l0_53);
    uint32_t l1_41 = awzeal_lop3_b32<0xC4u>(l0_41, l0_23, l0_11);
    uint32_t l1_42 = awzeal_lop3_b32<0xCDu>(l0_42, l0_58, l0_6);
    uint32_t l1_43 = awzeal_lop3_b32<0x82u>(l0_43, l0_14, l0_44);
    uint32_t l1_44 = awzeal_lop3_b32<0x58u>(l0_44, l0_62, l0_9);
    uint32_t l1_45 = awzeal_lop3_b32<0xEEu>(l0_45, l0_29, l0_56);
    uint32_t l1_46 = awzeal_lop3_b32<0xB0u>(l0_46, l0_1, l0_39);
    uint32_t l1_47 = awzeal_lop3_b32<0xFBu>(l0_47, l0_13, l0_25);
    uint32_t l1_48 = awzeal_lop3_b32<0x11u>(l0_48, l0_41, l0_22);
    uint32_t l1_49 = awzeal_lop3_b32<0x09u>(l0_49, l0_31, l0_20);
    uint32_t l1_50 = awzeal_lop3_b32<0x0Au>(l0_50, l0_40, l0_28);
    uint32_t l1_51 = awzeal_lop3_b32<0xAEu>(l0_51, l0_48, l0_62);
    uint32_t l1_52 = awzeal_lop3_b32<0xBAu>(l0_52, l0_54, l0_49);
    uint32_t l1_53 = awzeal_lop3_b32<0xD1u>(l0_53, l0_18, l0_37);
    uint32_t l1_54 = awzeal_lop3_b32<0xF7u>(l0_54, l0_20, l0_4);
    uint32_t l1_55 = awzeal_lop3_b32<0x5Bu>(l0_55, l0_10, l0_13);
    uint32_t l1_56 = awzeal_lop3_b32<0x80u>(l0_56, l0_9, l0_2);
    uint32_t l1_57 = awzeal_lop3_b32<0x03u>(l0_57, l0_42, l0_38);
    uint32_t l1_58 = awzeal_lop3_b32<0x83u>(l0_58, l0_15, l0_63);
    uint32_t l1_59 = awzeal_lop3_b32<0xFAu>(l0_59, l0_0, l0_57);
    uint32_t l1_60 = awzeal_lop3_b32<0xEEu>(l0_60, l0_6, l0_5);
    uint32_t l1_61 = awzeal_lop3_b32<0xEAu>(l0_61, l0_57, l0_14);
    uint32_t l1_62 = awzeal_lop3_b32<0xF8u>(l0_62, l0_16, l0_58);
    uint32_t l1_63 = awzeal_lop3_b32<0xE8u>(l0_63, l0_22, l0_59);
    /* Layer 2: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l2_0 = awzeal_lop3_b32<0xECu>(l1_0, l1_21, l1_62);
    uint32_t l2_1 = awzeal_lop3_b32<0x11u>(l1_1, l1_38, l1_40);
    uint32_t l2_2 = awzeal_lop3_b32<0xF7u>(l1_2, l1_61, l1_3);
    uint32_t l2_3 = awzeal_lop3_b32<0xDDu>(l1_3, l1_39, l1_50);
    uint32_t l2_4 = awzeal_lop3_b32<0x9Fu>(l1_4, l1_60, l1_49);
    uint32_t l2_5 = awzeal_lop3_b32<0xDFu>(l1_5, l1_59, l1_48);
    uint32_t l2_6 = awzeal_lop3_b32<0xC0u>(l1_6, l1_2, l1_27);
    uint32_t l2_7 = awzeal_lop3_b32<0xC5u>(l1_7, l1_12, l1_13);
    uint32_t l2_8 = awzeal_lop3_b32<0xDAu>(l1_8, l1_23, l1_2);
    uint32_t l2_9 = awzeal_lop3_b32<0x65u>(l1_9, l1_62, l1_1);
    uint32_t l2_10 = awzeal_lop3_b32<0xDBu>(l1_10, l1_28, l1_4);
    uint32_t l2_11 = awzeal_lop3_b32<0x04u>(l1_11, l1_6, l1_43);
    uint32_t l2_12 = awzeal_lop3_b32<0xA0u>(l1_12, l1_20, l1_42);
    uint32_t l2_13 = awzeal_lop3_b32<0x51u>(l1_13, l1_24, l1_38);
    uint32_t l2_14 = awzeal_lop3_b32<0x40u>(l1_14, l1_52, l1_44);
    uint32_t l2_15 = awzeal_lop3_b32<0x3Au>(l1_15, l1_14, l1_16);
    uint32_t l2_16 = awzeal_lop3_b32<0x8Bu>(l1_16, l1_7, l1_22);
    uint32_t l2_17 = awzeal_lop3_b32<0xA4u>(l1_17, l1_31, l1_18);
    uint32_t l2_18 = awzeal_lop3_b32<0x77u>(l1_18, l1_26, l1_34);
    uint32_t l2_19 = awzeal_lop3_b32<0x07u>(l1_19, l1_37, l1_8);
    uint32_t l2_20 = awzeal_lop3_b32<0x0Cu>(l1_20, l1_56, l1_45);
    uint32_t l2_21 = awzeal_lop3_b32<0x12u>(l1_21, l1_47, l1_39);
    uint32_t l2_22 = awzeal_lop3_b32<0xB2u>(l1_22, l1_48, l1_58);
    uint32_t l2_23 = awzeal_lop3_b32<0x79u>(l1_23, l1_27, l1_36);
    uint32_t l2_24 = awzeal_lop3_b32<0xEFu>(l1_24, l1_11, l1_41);
    uint32_t l2_25 = awzeal_lop3_b32<0x32u>(l1_25, l1_36, l1_19);
    uint32_t l2_26 = awzeal_lop3_b32<0xEFu>(l1_26, l1_55, l1_25);
    uint32_t l2_27 = awzeal_lop3_b32<0xDDu>(l1_27, l1_46, l1_63);
    uint32_t l2_28 = awzeal_lop3_b32<0xAEu>(l1_28, l1_45, l1_5);
    uint32_t l2_29 = awzeal_lop3_b32<0xFAu>(l1_29, l1_19, l1_47);
    uint32_t l2_30 = awzeal_lop3_b32<0xFDu>(l1_30, l1_3, l1_46);
    uint32_t l2_31 = awzeal_lop3_b32<0x7Fu>(l1_31, l1_5, l1_16);
    uint32_t l2_32 = awzeal_lop3_b32<0x5Cu>(l1_32, l1_41, l1_28);
    uint32_t l2_33 = awzeal_lop3_b32<0x8Cu>(l1_33, l1_9, l1_32);
    uint32_t l2_34 = awzeal_lop3_b32<0x73u>(l1_34, l1_44, l1_30);
    uint32_t l2_35 = awzeal_lop3_b32<0x01u>(l1_35, l1_32, l1_54);
    uint32_t l2_36 = awzeal_lop3_b32<0xA0u>(l1_36, l1_50, l1_37);
    uint32_t l2_37 = awzeal_lop3_b32<0xAFu>(l1_37, l1_34, l1_55);
    uint32_t l2_38 = awzeal_lop3_b32<0xA0u>(l1_38, l1_33, l1_52);
    uint32_t l2_39 = awzeal_lop3_b32<0x02u>(l1_39, l1_58, l1_57);
    uint32_t l2_40 = awzeal_lop3_b32<0x13u>(l1_40, l1_15, l1_14);
    uint32_t l2_41 = awzeal_lop3_b32<0x2Bu>(l1_41, l1_53, l1_17);
    uint32_t l2_42 = awzeal_lop3_b32<0x44u>(l1_42, l1_43, l1_33);
    uint32_t l2_43 = awzeal_lop3_b32<0x4Eu>(l1_43, l1_16, l1_7);
    uint32_t l2_44 = awzeal_lop3_b32<0x90u>(l1_44, l1_13, l1_23);
    uint32_t l2_45 = awzeal_lop3_b32<0xFCu>(l1_45, l1_54, l1_29);
    uint32_t l2_46 = awzeal_lop3_b32<0xAFu>(l1_46, l1_17, l1_61);
    uint32_t l2_47 = awzeal_lop3_b32<0xABu>(l1_47, l1_1, l1_60);
    uint32_t l2_48 = awzeal_lop3_b32<0xB1u>(l1_48, l1_22, l1_9);
    uint32_t l2_49 = awzeal_lop3_b32<0x1Fu>(l1_49, l1_40, l1_26);
    uint32_t l2_50 = awzeal_lop3_b32<0xCFu>(l1_50, l1_18, l1_53);
    uint32_t l2_51 = awzeal_lop3_b32<0x7Fu>(l1_51, l1_25, l1_11);
    uint32_t l2_52 = awzeal_lop3_b32<0x04u>(l1_52, l1_63, l1_59);
    uint32_t l2_53 = awzeal_lop3_b32<0xDFu>(l1_53, l1_57, l1_24);
    uint32_t l2_54 = awzeal_lop3_b32<0x03u>(l1_54, l1_35, l1_31);
    uint32_t l2_55 = awzeal_lop3_b32<0xE6u>(l1_55, l1_8, l1_21);
    uint32_t l2_56 = awzeal_lop3_b32<0xBFu>(l1_56, l1_0, l1_20);
    uint32_t l2_57 = awzeal_lop3_b32<0x9Fu>(l1_57, l1_10, l1_0);
    uint32_t l2_58 = awzeal_lop3_b32<0xFCu>(l1_58, l1_29, l1_56);
    uint32_t l2_59 = awzeal_lop3_b32<0xBAu>(l1_59, l1_4, l1_12);
    uint32_t l2_60 = awzeal_lop3_b32<0x72u>(l1_60, l1_51, l1_10);
    uint32_t l2_61 = awzeal_lop3_b32<0xD5u>(l1_61, l1_43, l1_51);
    uint32_t l2_62 = awzeal_lop3_b32<0x08u>(l1_62, l1_49, l1_6);
    uint32_t l2_63 = awzeal_lop3_b32<0xB1u>(l1_63, l1_30, l1_35);
    /* Layer 3: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l3_0 = awzeal_lop3_b32<0xC5u>(l2_0, l2_30, l2_11);
    uint32_t l3_1 = awzeal_lop3_b32<0x08u>(l2_1, l2_46, l2_60);
    uint32_t l3_2 = awzeal_lop3_b32<0xCFu>(l2_2, l2_4, l2_14);
    uint32_t l3_3 = awzeal_lop3_b32<0x45u>(l2_3, l2_11, l2_13);
    uint32_t l3_4 = awzeal_lop3_b32<0x75u>(l2_4, l2_34, l2_39);
    uint32_t l3_5 = awzeal_lop3_b32<0xB1u>(l2_5, l2_43, l2_4);
    uint32_t l3_6 = awzeal_lop3_b32<0xCDu>(l2_6, l2_10, l2_3);
    uint32_t l3_7 = awzeal_lop3_b32<0x70u>(l2_7, l2_40, l2_52);
    uint32_t l3_8 = awzeal_lop3_b32<0xC9u>(l2_8, l2_13, l2_25);
    uint32_t l3_9 = awzeal_lop3_b32<0x71u>(l2_9, l2_62, l2_58);
    uint32_t l3_10 = awzeal_lop3_b32<0xDCu>(l2_10, l2_26, l2_30);
    uint32_t l3_11 = awzeal_lop3_b32<0x4Du>(l2_11, l2_63, l2_36);
    uint32_t l3_12 = awzeal_lop3_b32<0xB2u>(l2_12, l2_60, l2_53);
    uint32_t l3_13 = awzeal_lop3_b32<0x2Bu>(l2_13, l2_15, l2_7);
    uint32_t l3_14 = awzeal_lop3_b32<0x7Fu>(l2_14, l2_22, l2_16);
    uint32_t l3_15 = awzeal_lop3_b32<0xBFu>(l2_15, l2_39, l2_59);
    uint32_t l3_16 = awzeal_lop3_b32<0x4Du>(l2_16, l2_48, l2_19);
    uint32_t l3_17 = awzeal_lop3_b32<0x05u>(l2_17, l2_21, l2_55);
    uint32_t l3_18 = awzeal_lop3_b32<0xFCu>(l2_18, l2_56, l2_50);
    uint32_t l3_19 = awzeal_lop3_b32<0x32u>(l2_19, l2_9, l2_49);
    uint32_t l3_20 = awzeal_lop3_b32<0x30u>(l2_20, l2_29, l2_10);
    uint32_t l3_21 = awzeal_lop3_b32<0x01u>(l2_21, l2_7, l2_18);
    uint32_t l3_22 = awzeal_lop3_b32<0xE4u>(l2_22, l2_19, l2_51);
    uint32_t l3_23 = awzeal_lop3_b32<0xD2u>(l2_23, l2_3, l2_8);
    uint32_t l3_24 = awzeal_lop3_b32<0xD4u>(l2_24, l2_58, l2_48);
    uint32_t l3_25 = awzeal_lop3_b32<0x71u>(l2_25, l2_50, l2_2);
    uint32_t l3_26 = awzeal_lop3_b32<0xBBu>(l2_26, l2_44, l2_5);
    uint32_t l3_27 = awzeal_lop3_b32<0x8Cu>(l2_27, l2_28, l2_38);
    uint32_t l3_28 = awzeal_lop3_b32<0xD4u>(l2_28, l2_38, l2_44);
    uint32_t l3_29 = awzeal_lop3_b32<0x47u>(l2_29, l2_42, l2_46);
    uint32_t l3_30 = awzeal_lop3_b32<0x73u>(l2_30, l2_14, l2_23);
    uint32_t l3_31 = awzeal_lop3_b32<0xEEu>(l2_31, l2_36, l2_9);
    uint32_t l3_32 = awzeal_lop3_b32<0xF1u>(l2_32, l2_53, l2_41);
    uint32_t l3_33 = awzeal_lop3_b32<0x4Eu>(l2_33, l2_16, l2_54);
    uint32_t l3_34 = awzeal_lop3_b32<0x41u>(l2_34, l2_54, l2_57);
    uint32_t l3_35 = awzeal_lop3_b32<0xD3u>(l2_35, l2_41, l2_33);
    uint32_t l3_36 = awzeal_lop3_b32<0x8Eu>(l2_36, l2_32, l2_61);
    uint32_t l3_37 = awzeal_lop3_b32<0xB8u>(l2_37, l2_31, l2_20);
    uint32_t l3_38 = awzeal_lop3_b32<0xD4u>(l2_38, l2_47, l2_12);
    uint32_t l3_39 = awzeal_lop3_b32<0x53u>(l2_39, l2_57, l2_37);
    uint32_t l3_40 = awzeal_lop3_b32<0x17u>(l2_40, l2_2, l2_1);
    uint32_t l3_41 = awzeal_lop3_b32<0x6Fu>(l2_41, l2_12, l2_21);
    uint32_t l3_42 = awzeal_lop3_b32<0x86u>(l2_42, l2_23, l2_43);
    uint32_t l3_43 = awzeal_lop3_b32<0x04u>(l2_43, l2_1, l2_24);
    uint32_t l3_44 = awzeal_lop3_b32<0x65u>(l2_44, l2_55, l2_29);
    uint32_t l3_45 = awzeal_lop3_b32<0x74u>(l2_45, l2_59, l2_32);
    uint32_t l3_46 = awzeal_lop3_b32<0xFCu>(l2_46, l2_52, l2_31);
    uint32_t l3_47 = awzeal_lop3_b32<0x19u>(l2_47, l2_5, l2_0);
    uint32_t l3_48 = awzeal_lop3_b32<0x11u>(l2_48, l2_20, l2_22);
    uint32_t l3_49 = awzeal_lop3_b32<0x20u>(l2_49, l2_51, l2_62);
    uint32_t l3_50 = awzeal_lop3_b32<0xABu>(l2_50, l2_24, l2_47);
    uint32_t l3_51 = awzeal_lop3_b32<0xEEu>(l2_51, l2_25, l2_26);
    uint32_t l3_52 = awzeal_lop3_b32<0x10u>(l2_52, l2_6, l2_40);
    uint32_t l3_53 = awzeal_lop3_b32<0xF3u>(l2_53, l2_37, l2_17);
    uint32_t l3_54 = awzeal_lop3_b32<0x7Fu>(l2_54, l2_0, l2_35);
    uint32_t l3_55 = awzeal_lop3_b32<0xF1u>(l2_55, l2_33, l2_43);
    uint32_t l3_56 = awzeal_lop3_b32<0x01u>(l2_56, l2_8, l2_45);
    uint32_t l3_57 = awzeal_lop3_b32<0xEAu>(l2_57, l2_61, l2_34);
    uint32_t l3_58 = awzeal_lop3_b32<0xB0u>(l2_58, l2_27, l2_28);
    uint32_t l3_59 = awzeal_lop3_b32<0xE0u>(l2_59, l2_45, l2_56);
    uint32_t l3_60 = awzeal_lop3_b32<0x31u>(l2_60, l2_17, l2_15);
    uint32_t l3_61 = awzeal_lop3_b32<0x22u>(l2_61, l2_18, l2_63);
    uint32_t l3_62 = awzeal_lop3_b32<0x47u>(l2_62, l2_49, l2_28);
    uint32_t l3_63 = awzeal_lop3_b32<0x71u>(l2_63, l2_35, l2_6);
    /* Layer 4: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l4_0 = awzeal_lop3_b32<0xB2u>(l3_0, l3_60, l3_12);
    uint32_t l4_1 = awzeal_lop3_b32<0x74u>(l3_1, l3_51, l3_55);
    uint32_t l4_2 = awzeal_lop3_b32<0x27u>(l3_2, l3_9, l3_34);
    uint32_t l4_3 = awzeal_lop3_b32<0xD8u>(l3_3, l3_32, l3_46);
    uint32_t l4_4 = awzeal_lop3_b32<0x2Eu>(l3_4, l3_47, l3_61);
    uint32_t l4_5 = awzeal_lop3_b32<0x5Au>(l3_5, l3_11, l3_6);
    uint32_t l4_6 = awzeal_lop3_b32<0x4Bu>(l3_6, l3_41, l3_13);
    uint32_t l4_7 = awzeal_lop3_b32<0x2Eu>(l3_7, l3_50, l3_31);
    uint32_t l4_8 = awzeal_lop3_b32<0x2Eu>(l3_8, l3_59, l3_9);
    uint32_t l4_9 = awzeal_lop3_b32<0x95u>(l3_9, l3_61, l3_23);
    uint32_t l4_10 = awzeal_lop3_b32<0x4Du>(l3_10, l3_1, l3_2);
    uint32_t l4_11 = awzeal_lop3_b32<0x3Cu>(l3_11, l3_22, l3_39);
    uint32_t l4_12 = awzeal_lop3_b32<0x2Bu>(l3_12, l3_55, l3_2);
    uint32_t l4_13 = awzeal_lop3_b32<0xD1u>(l3_13, l3_63, l3_4);
    uint32_t l4_14 = awzeal_lop3_b32<0xC9u>(l3_14, l3_36, l3_10);
    uint32_t l4_15 = awzeal_lop3_b32<0x8Du>(l3_15, l3_35, l3_60);
    uint32_t l4_16 = awzeal_lop3_b32<0x5Au>(l3_16, l3_24, l3_26);
    uint32_t l4_17 = awzeal_lop3_b32<0xE8u>(l3_17, l3_6, l3_3);
    uint32_t l4_18 = awzeal_lop3_b32<0x74u>(l3_18, l3_2, l3_11);
    uint32_t l4_19 = awzeal_lop3_b32<0x63u>(l3_19, l3_46, l3_15);
    uint32_t l4_20 = awzeal_lop3_b32<0x65u>(l3_20, l3_52, l3_24);
    uint32_t l4_21 = awzeal_lop3_b32<0x53u>(l3_21, l3_43, l3_56);
    uint32_t l4_22 = awzeal_lop3_b32<0xACu>(l3_22, l3_4, l3_16);
    uint32_t l4_23 = awzeal_lop3_b32<0xA9u>(l3_23, l3_18, l3_51);
    uint32_t l4_24 = awzeal_lop3_b32<0x56u>(l3_24, l3_53, l3_29);
    uint32_t l4_25 = awzeal_lop3_b32<0xE8u>(l3_25, l3_16, l3_17);
    uint32_t l4_26 = awzeal_lop3_b32<0xC6u>(l3_26, l3_45, l3_20);
    uint32_t l4_27 = awzeal_lop3_b32<0xE2u>(l3_27, l3_21, l3_28);
    uint32_t l4_28 = awzeal_lop3_b32<0x8Bu>(l3_28, l3_17, l3_21);
    uint32_t l4_29 = awzeal_lop3_b32<0x2Bu>(l3_29, l3_20, l3_22);
    uint32_t l4_30 = awzeal_lop3_b32<0x88u>(l3_30, l3_37, l3_49);
    uint32_t l4_31 = awzeal_lop3_b32<0x69u>(l3_31, l3_34, l3_50);
    uint32_t l4_32 = awzeal_lop3_b32<0x2Eu>(l3_32, l3_0, l3_62);
    uint32_t l4_33 = awzeal_lop3_b32<0x56u>(l3_33, l3_8, l3_38);
    uint32_t l4_34 = awzeal_lop3_b32<0x8Fu>(l3_34, l3_7, l3_53);
    uint32_t l4_35 = awzeal_lop3_b32<0x59u>(l3_35, l3_44, l3_32);
    uint32_t l4_36 = awzeal_lop3_b32<0x56u>(l3_36, l3_58, l3_59);
    uint32_t l4_37 = awzeal_lop3_b32<0xCAu>(l3_37, l3_40, l3_28);
    uint32_t l4_38 = awzeal_lop3_b32<0xD8u>(l3_38, l3_13, l3_30);
    uint32_t l4_39 = awzeal_lop3_b32<0x4Eu>(l3_39, l3_10, l3_18);
    uint32_t l4_40 = awzeal_lop3_b32<0x1Bu>(l3_40, l3_27, l3_37);
    uint32_t l4_41 = awzeal_lop3_b32<0x2Du>(l3_41, l3_23, l3_59);
    uint32_t l4_42 = awzeal_lop3_b32<0x47u>(l3_42, l3_54, l3_45);
    uint32_t l4_43 = awzeal_lop3_b32<0x87u>(l3_43, l3_42, l3_44);
    uint32_t l4_44 = awzeal_lop3_b32<0x72u>(l3_44, l3_48, l3_33);
    uint32_t l4_45 = awzeal_lop3_b32<0x8Du>(l3_45, l3_25, l3_41);
    uint32_t l4_46 = awzeal_lop3_b32<0x5Au>(l3_46, l3_14, l3_48);
    uint32_t l4_47 = awzeal_lop3_b32<0xA6u>(l3_47, l3_28, l3_54);
    uint32_t l4_48 = awzeal_lop3_b32<0x72u>(l3_48, l3_29, l3_42);
    uint32_t l4_49 = awzeal_lop3_b32<0xC0u>(l3_49, l3_38, l3_52);
    uint32_t l4_50 = awzeal_lop3_b32<0xC3u>(l3_50, l3_62, l3_19);
    uint32_t l4_51 = awzeal_lop3_b32<0x3Au>(l3_51, l3_26, l3_25);
    uint32_t l4_52 = awzeal_lop3_b32<0xE0u>(l3_52, l3_57, l3_7);
    uint32_t l4_53 = awzeal_lop3_b32<0x4Eu>(l3_53, l3_3, l3_5);
    uint32_t l4_54 = awzeal_lop3_b32<0x56u>(l3_54, l3_31, l3_40);
    uint32_t l4_55 = awzeal_lop3_b32<0x27u>(l3_55, l3_15, l3_14);
    uint32_t l4_56 = awzeal_lop3_b32<0xD2u>(l3_56, l3_33, l3_44);
    uint32_t l4_57 = awzeal_lop3_b32<0x1Eu>(l3_57, l3_12, l3_47);
    uint32_t l4_58 = awzeal_lop3_b32<0x1Bu>(l3_58, l3_49, l3_57);
    uint32_t l4_59 = awzeal_lop3_b32<0x5Au>(l3_59, l3_56, l3_9);
    uint32_t l4_60 = awzeal_lop3_b32<0xC5u>(l3_60, l3_19, l3_63);
    uint32_t l4_61 = awzeal_lop3_b32<0x1Du>(l3_61, l3_39, l3_36);
    uint32_t l4_62 = awzeal_lop3_b32<0xD4u>(l3_62, l3_30, l3_35);
    uint32_t l4_63 = awzeal_lop3_b32<0x66u>(l3_63, l3_5, l3_0);
    /* Layer 5: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l5_0 = awzeal_lop3_b32<0x4Du>(l4_15, l4_6, l4_38);
    uint32_t l5_1 = awzeal_lop3_b32<0x47u>(l4_3, l4_55, l4_14);
    uint32_t l5_2 = awzeal_lop3_b32<0x71u>(l4_7, l4_45, l4_44);
    uint32_t l5_3 = awzeal_lop3_b32<0x71u>(l4_9, l4_31, l4_53);
    uint32_t l5_4 = awzeal_lop3_b32<0x99u>(l4_1, l4_52, l4_37);
    uint32_t l5_5 = awzeal_lop3_b32<0x8Eu>(l4_39, l4_35, l4_26);
    uint32_t l5_6 = awzeal_lop3_b32<0xCAu>(l4_56, l4_47, l4_61);
    uint32_t l5_7 = awzeal_lop3_b32<0x5Au>(l4_58, l4_2, l4_51);
    uint32_t l5_8 = awzeal_lop3_b32<0x99u>(l4_48, l4_51, l4_1);
    uint32_t l5_9 = awzeal_lop3_b32<0xC3u>(l4_38, l4_49, l4_33);
    uint32_t l5_10 = awzeal_lop3_b32<0x1Du>(l4_27, l4_23, l4_60);
    uint32_t l5_11 = awzeal_lop3_b32<0xE8u>(l4_61, l4_40, l4_36);
    uint32_t l5_12 = awzeal_lop3_b32<0xD8u>(l4_5, l4_26, l4_24);
    uint32_t l5_13 = awzeal_lop3_b32<0x36u>(l4_34, l4_37, l4_62);
    uint32_t l5_14 = awzeal_lop3_b32<0x5Au>(l4_22, l4_59, l4_30);
    uint32_t l5_15 = awzeal_lop3_b32<0xD8u>(l4_11, l4_0, l4_9);
    uint32_t l5_16 = awzeal_lop3_b32<0xCAu>(l4_25, l4_42, l4_3);
    uint32_t l5_17 = awzeal_lop3_b32<0x95u>(l4_8, l4_4, l4_54);
    uint32_t l5_18 = awzeal_lop3_b32<0xD1u>(l4_13, l4_29, l4_16);
    uint32_t l5_19 = awzeal_lop3_b32<0x3Cu>(l4_43, l4_32, l4_20);
    uint32_t l5_20 = awzeal_lop3_b32<0x1Du>(l4_41, l4_60, l4_28);
    uint32_t l5_21 = awzeal_lop3_b32<0xD8u>(l4_10, l4_14, l4_23);
    uint32_t l5_22 = awzeal_lop3_b32<0x99u>(l4_46, l4_24, l4_15);
    uint32_t l5_23 = awzeal_lop3_b32<0xC3u>(l4_36, l4_28, l4_6);
    uint32_t l5_24 = awzeal_lop3_b32<0x5Au>(l4_54, l4_57, l4_21);
    uint32_t l5_25 = awzeal_lop3_b32<0xC5u>(l4_62, l4_63, l4_0);
    uint32_t l5_26 = awzeal_lop3_b32<0x99u>(l4_18, l4_53, l4_41);
    uint32_t l5_27 = awzeal_lop3_b32<0xC5u>(l4_19, l4_30, l4_32);
    uint32_t l5_28 = awzeal_lop3_b32<0xD1u>(l4_44, l4_12, l4_43);
    uint32_t l5_29 = awzeal_lop3_b32<0x59u>(l4_16, l4_50, l4_11);
    uint32_t l5_30 = awzeal_lop3_b32<0xC3u>(l4_33, l4_20, l4_18);
    uint32_t l5_31 = awzeal_lop3_b32<0xC3u>(l4_21, l4_17, l4_10);
    uint32_t c0_lo_s1 = awzeal_lop3_b32<0x96u>(l5_0, l5_1, l5_2);
    uint32_t c0_lo_c1 = awzeal_lop3_b32<0xE8u>(l5_0, l5_1, l5_2);
    uint32_t c0_lo_s2 = awzeal_lop3_b32<0x96u>(l5_3, l5_4, l5_5);
    uint32_t c0_lo_c2 = awzeal_lop3_b32<0xE8u>(l5_3, l5_4, l5_5);
    uint32_t c0_lo_s3 = awzeal_lop3_b32<0x96u>(c0_lo_s1, c0_lo_s2, l5_6);
    uint32_t c0_lo_c3 = awzeal_lop3_b32<0xE8u>(c0_lo_s1, c0_lo_s2, l5_6);
    uint32_t c0_a0 = c0_lo_s3 ^ l5_7;
    uint32_t c0_lo_c4 = c0_lo_s3 & l5_7;
    uint32_t c0_lo_t1 = awzeal_lop3_b32<0x96u>(c0_lo_c1, c0_lo_c2, c0_lo_c3);
    uint32_t c0_lo_d1 = awzeal_lop3_b32<0xE8u>(c0_lo_c1, c0_lo_c2, c0_lo_c3);
    uint32_t c0_a1 = c0_lo_t1 ^ c0_lo_c4;
    uint32_t c0_lo_d2 = c0_lo_t1 & c0_lo_c4;
    uint32_t c0_a2 = c0_lo_d1 ^ c0_lo_d2;
    uint32_t c0_a3 = c0_lo_d1 & c0_lo_d2;
    uint32_t c0_hi_s1 = awzeal_lop3_b32<0x96u>(l5_8, l5_9, l5_10);
    uint32_t c0_hi_c1 = awzeal_lop3_b32<0xE8u>(l5_8, l5_9, l5_10);
    uint32_t c0_hi_s2 = awzeal_lop3_b32<0x96u>(l5_11, l5_12, l5_13);
    uint32_t c0_hi_c2 = awzeal_lop3_b32<0xE8u>(l5_11, l5_12, l5_13);
    uint32_t c0_hi_s3 = awzeal_lop3_b32<0x96u>(c0_hi_s1, c0_hi_s2, l5_14);
    uint32_t c0_hi_c3 = awzeal_lop3_b32<0xE8u>(c0_hi_s1, c0_hi_s2, l5_14);
    uint32_t c0_b0 = c0_hi_s3 ^ l5_15;
    uint32_t c0_hi_c4 = c0_hi_s3 & l5_15;
    uint32_t c0_hi_t1 = awzeal_lop3_b32<0x96u>(c0_hi_c1, c0_hi_c2, c0_hi_c3);
    uint32_t c0_hi_d1 = awzeal_lop3_b32<0xE8u>(c0_hi_c1, c0_hi_c2, c0_hi_c3);
    uint32_t c0_b1 = c0_hi_t1 ^ c0_hi_c4;
    uint32_t c0_hi_d2 = c0_hi_t1 & c0_hi_c4;
    uint32_t c0_b2 = c0_hi_d1 ^ c0_hi_d2;
    uint32_t c0_b3 = c0_hi_d1 & c0_hi_d2;
    uint32_t s0_0 = c0_a0 ^ c0_b0;
    uint32_t c0_k0 = c0_a0 & c0_b0;
    uint32_t s0_1 = awzeal_lop3_b32<0x96u>(c0_a1, c0_b1, c0_k0);
    uint32_t c0_k1 = awzeal_lop3_b32<0xE8u>(c0_a1, c0_b1, c0_k0);
    uint32_t s0_2 = awzeal_lop3_b32<0x96u>(c0_a2, c0_b2, c0_k1);
    uint32_t c0_k2 = awzeal_lop3_b32<0xE8u>(c0_a2, c0_b2, c0_k1);
    uint32_t s0_3 = awzeal_lop3_b32<0x96u>(c0_a3, c0_b3, c0_k2);
    uint32_t s0_4 = awzeal_lop3_b32<0xE8u>(c0_a3, c0_b3, c0_k2);
    uint32_t c1_lo_s1 = awzeal_lop3_b32<0x96u>(l5_16, l5_17, l5_18);
    uint32_t c1_lo_c1 = awzeal_lop3_b32<0xE8u>(l5_16, l5_17, l5_18);
    uint32_t c1_lo_s2 = awzeal_lop3_b32<0x96u>(l5_19, l5_20, l5_21);
    uint32_t c1_lo_c2 = awzeal_lop3_b32<0xE8u>(l5_19, l5_20, l5_21);
    uint32_t c1_lo_s3 = awzeal_lop3_b32<0x96u>(c1_lo_s1, c1_lo_s2, l5_22);
    uint32_t c1_lo_c3 = awzeal_lop3_b32<0xE8u>(c1_lo_s1, c1_lo_s2, l5_22);
    uint32_t c1_a0 = c1_lo_s3 ^ l5_23;
    uint32_t c1_lo_c4 = c1_lo_s3 & l5_23;
    uint32_t c1_lo_t1 = awzeal_lop3_b32<0x96u>(c1_lo_c1, c1_lo_c2, c1_lo_c3);
    uint32_t c1_lo_d1 = awzeal_lop3_b32<0xE8u>(c1_lo_c1, c1_lo_c2, c1_lo_c3);
    uint32_t c1_a1 = c1_lo_t1 ^ c1_lo_c4;
    uint32_t c1_lo_d2 = c1_lo_t1 & c1_lo_c4;
    uint32_t c1_a2 = c1_lo_d1 ^ c1_lo_d2;
    uint32_t c1_a3 = c1_lo_d1 & c1_lo_d2;
    uint32_t c1_hi_s1 = awzeal_lop3_b32<0x96u>(l5_24, l5_25, l5_26);
    uint32_t c1_hi_c1 = awzeal_lop3_b32<0xE8u>(l5_24, l5_25, l5_26);
    uint32_t c1_hi_s2 = awzeal_lop3_b32<0x96u>(l5_27, l5_28, l5_29);
    uint32_t c1_hi_c2 = awzeal_lop3_b32<0xE8u>(l5_27, l5_28, l5_29);
    uint32_t c1_hi_s3 = awzeal_lop3_b32<0x96u>(c1_hi_s1, c1_hi_s2, l5_30);
    uint32_t c1_hi_c3 = awzeal_lop3_b32<0xE8u>(c1_hi_s1, c1_hi_s2, l5_30);
    uint32_t c1_b0 = c1_hi_s3 ^ l5_31;
    uint32_t c1_hi_c4 = c1_hi_s3 & l5_31;
    uint32_t c1_hi_t1 = awzeal_lop3_b32<0x96u>(c1_hi_c1, c1_hi_c2, c1_hi_c3);
    uint32_t c1_hi_d1 = awzeal_lop3_b32<0xE8u>(c1_hi_c1, c1_hi_c2, c1_hi_c3);
    uint32_t c1_b1 = c1_hi_t1 ^ c1_hi_c4;
    uint32_t c1_hi_d2 = c1_hi_t1 & c1_hi_c4;
    uint32_t c1_b2 = c1_hi_d1 ^ c1_hi_d2;
    uint32_t c1_b3 = c1_hi_d1 & c1_hi_d2;
    uint32_t s1_0 = c1_a0 ^ c1_b0;
    uint32_t c1_k0 = c1_a0 & c1_b0;
    uint32_t s1_1 = awzeal_lop3_b32<0x96u>(c1_a1, c1_b1, c1_k0);
    uint32_t c1_k1 = awzeal_lop3_b32<0xE8u>(c1_a1, c1_b1, c1_k0);
    uint32_t s1_2 = awzeal_lop3_b32<0x96u>(c1_a2, c1_b2, c1_k1);
    uint32_t c1_k2 = awzeal_lop3_b32<0xE8u>(c1_a2, c1_b2, c1_k1);
    uint32_t s1_3 = awzeal_lop3_b32<0x96u>(c1_a3, c1_b3, c1_k2);
    uint32_t s1_4 = awzeal_lop3_b32<0xE8u>(c1_a3, c1_b3, c1_k2);
    uint32_t cmp_bw = (~s0_0) & s1_0;
    cmp_bw = awzeal_lop3_b32<0x8Eu>(s0_1, s1_1, cmp_bw);
    cmp_bw = awzeal_lop3_b32<0x8Eu>(s0_2, s1_2, cmp_bw);
    cmp_bw = awzeal_lop3_b32<0x8Eu>(s0_3, s1_3, cmp_bw);
    cmp_bw = awzeal_lop3_b32<0x8Eu>(s0_4, s1_4, cmp_bw);
    uint32_t verdict_mask = cmp_bw;
    AwzealLop3BinaryOut res;
    res.verdict_mask = verdict_mask;
    res.s0[0]=s0_0; res.s0[1]=s0_1; res.s0[2]=s0_2; res.s0[3]=s0_3; res.s0[4]=s0_4;
    res.s1[0]=s1_0; res.s1[1]=s1_1; res.s1[2]=s1_2; res.s1[3]=s1_3; res.s1[4]=s1_4;
    return res;
}

__global__ void awzeal_lop3_thinkgate_eval_kernel(
    const AwzealLop3Input16 * __restrict__ d_in,
    uint32_t * __restrict__ d_out,
    uint32_t n_tiles
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_tiles) {
        d_out[tid] = awzeal_lop3_thinkgate_eval_inline(d_in[tid]);
    }
}

/* Register-passed gate body kernel: 0 LDG loads total in SASS (proves 0-byte weight VRAM) */
__global__ void awzeal_lop3_thinkgate_reg_kernel(
    AwzealLop3Input16 x,
    uint32_t * __restrict__ d_out
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_out[0] = awzeal_lop3_thinkgate_eval_inline(x);
    }
}

/* === Compiled Zero-VRAM LOP3-NET: expert_prefetch (352 gates, 336 non-trivial, 16 inputs -> 8 classes, 0 bytes weight VRAM) === */
#define AWZEAL_LOP3_EXPERT_PREFETCH_N_INPUTS 16
#define AWZEAL_LOP3_EXPERT_PREFETCH_N_CLASSES 8
#define AWZEAL_LOP3_EXPERT_PREFETCH_TOTAL_GATES 352
#define AWZEAL_LOP3_EXPERT_PREFETCH_NONTRIVIAL_GATES 336
#define AWZEAL_LOP3_EXPERT_PREFETCH_GROUP_SIZE 4

static __device__ __forceinline__ AwzealLop3Mask8 awzeal_lop3_expert_prefetch_eval_inline(AwzealLop3Input16 x) {
    /* Layer 0: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l0_0 = awzeal_lop3_b32<0x7Fu>(x.w[13], x.w[1], x.w[6]);
    uint32_t l0_1 = awzeal_lop3_b32<0xEFu>(x.w[5], x.w[11], x.w[2]);
    uint32_t l0_2 = awzeal_lop3_b32<0xBBu>(x.w[1], x.w[2], x.w[12]);
    uint32_t l0_3 = awzeal_lop3_b32<0x88u>(x.w[10], x.w[12], x.w[1]);
    uint32_t l0_4 = awzeal_lop3_b32<0x5Fu>(x.w[4], x.w[10], x.w[11]);
    uint32_t l0_5 = awzeal_lop3_b32<0xAEu>(x.w[11], x.w[6], x.w[10]);
    uint32_t l0_6 = awzeal_lop3_b32<0x50u>(x.w[3], x.w[7], x.w[14]);
    uint32_t l0_7 = awzeal_lop3_b32<0x32u>(x.w[9], x.w[3], x.w[0]);
    uint32_t l0_8 = awzeal_lop3_b32<0xEAu>(x.w[8], x.w[15], x.w[0]);
    uint32_t l0_9 = awzeal_lop3_b32<0x3Eu>(x.w[12], x.w[0], x.w[5]);
    uint32_t l0_10 = awzeal_lop3_b32<0xCCu>(x.w[0], x.w[4], x.w[9]);
    uint32_t l0_11 = awzeal_lop3_b32<0xEFu>(x.w[7], x.w[9], x.w[13]);
    uint32_t l0_12 = awzeal_lop3_b32<0x04u>(x.w[6], x.w[8], x.w[9]);
    uint32_t l0_13 = awzeal_lop3_b32<0x07u>(x.w[15], x.w[13], x.w[7]);
    uint32_t l0_14 = awzeal_lop3_b32<0x37u>(x.w[2], x.w[14], x.w[4]);
    uint32_t l0_15 = awzeal_lop3_b32<0xC0u>(x.w[14], x.w[5], x.w[3]);
    uint32_t l0_16 = awzeal_lop3_b32<0x55u>(x.w[0], x.w[1], x.w[13]);
    uint32_t l0_17 = awzeal_lop3_b32<0xAAu>(x.w[7], x.w[6], x.w[5]);
    uint32_t l0_18 = awzeal_lop3_b32<0x0Cu>(x.w[1], x.w[13], x.w[3]);
    uint32_t l0_19 = awzeal_lop3_b32<0xE6u>(x.w[12], x.w[5], x.w[13]);
    uint32_t l0_20 = awzeal_lop3_b32<0xAAu>(x.w[8], x.w[7], x.w[1]);
    uint32_t l0_21 = awzeal_lop3_b32<0x9Fu>(x.w[14], x.w[10], x.w[2]);
    uint32_t l0_22 = awzeal_lop3_b32<0x40u>(x.w[13], x.w[15], x.w[10]);
    uint32_t l0_23 = awzeal_lop3_b32<0x98u>(x.w[3], x.w[2], x.w[0]);
    uint32_t l0_24 = awzeal_lop3_b32<0x30u>(x.w[2], x.w[11], x.w[14]);
    uint32_t l0_25 = awzeal_lop3_b32<0xB3u>(x.w[11], x.w[12], x.w[13]);
    uint32_t l0_26 = awzeal_lop3_b32<0x7Bu>(x.w[6], x.w[9], x.w[15]);
    uint32_t l0_27 = awzeal_lop3_b32<0x05u>(x.w[5], x.w[8], x.w[9]);
    uint32_t l0_28 = awzeal_lop3_b32<0x1Du>(x.w[15], x.w[4], x.w[9]);
    uint32_t l0_29 = awzeal_lop3_b32<0x03u>(x.w[10], x.w[3], x.w[4]);
    uint32_t l0_30 = awzeal_lop3_b32<0x57u>(x.w[4], x.w[1], x.w[6]);
    uint32_t l0_31 = awzeal_lop3_b32<0xF0u>(x.w[9], x.w[14], x.w[7]);
    uint32_t l0_32 = awzeal_lop3_b32<0xCDu>(x.w[13], x.w[11], x.w[14]);
    uint32_t l0_33 = awzeal_lop3_b32<0x2Eu>(x.w[4], x.w[13], x.w[1]);
    uint32_t l0_34 = awzeal_lop3_b32<0x5Fu>(x.w[3], x.w[2], x.w[6]);
    uint32_t l0_35 = awzeal_lop3_b32<0xC4u>(x.w[2], x.w[14], x.w[8]);
    uint32_t l0_36 = awzeal_lop3_b32<0x07u>(x.w[11], x.w[9], x.w[12]);
    uint32_t l0_37 = awzeal_lop3_b32<0x05u>(x.w[6], x.w[0], x.w[3]);
    uint32_t l0_38 = awzeal_lop3_b32<0xEAu>(x.w[14], x.w[6], x.w[10]);
    uint32_t l0_39 = awzeal_lop3_b32<0x51u>(x.w[15], x.w[7], x.w[0]);
    uint32_t l0_40 = awzeal_lop3_b32<0xF0u>(x.w[9], x.w[1], x.w[2]);
    uint32_t l0_41 = awzeal_lop3_b32<0x3Bu>(x.w[1], x.w[8], x.w[11]);
    uint32_t l0_42 = awzeal_lop3_b32<0x72u>(x.w[5], x.w[4], x.w[7]);
    uint32_t l0_43 = awzeal_lop3_b32<0x0Bu>(x.w[10], x.w[12], x.w[9]);
    uint32_t l0_44 = awzeal_lop3_b32<0xCCu>(x.w[7], x.w[3], x.w[15]);
    uint32_t l0_45 = awzeal_lop3_b32<0x5Du>(x.w[0], x.w[5], x.w[4]);
    uint32_t l0_46 = awzeal_lop3_b32<0xAAu>(x.w[12], x.w[15], x.w[13]);
    uint32_t l0_47 = awzeal_lop3_b32<0x2Fu>(x.w[8], x.w[10], x.w[5]);
    uint32_t l0_48 = awzeal_lop3_b32<0xD5u>(x.w[2], x.w[9], x.w[14]);
    uint32_t l0_49 = awzeal_lop3_b32<0xC0u>(x.w[0], x.w[2], x.w[4]);
    uint32_t l0_50 = awzeal_lop3_b32<0xAFu>(x.w[9], x.w[0], x.w[3]);
    uint32_t l0_51 = awzeal_lop3_b32<0xEAu>(x.w[12], x.w[5], x.w[2]);
    uint32_t l0_52 = awzeal_lop3_b32<0xB3u>(x.w[1], x.w[10], x.w[9]);
    uint32_t l0_53 = awzeal_lop3_b32<0xF7u>(x.w[8], x.w[14], x.w[11]);
    uint32_t l0_54 = awzeal_lop3_b32<0xD5u>(x.w[5], x.w[15], x.w[12]);
    uint32_t l0_55 = awzeal_lop3_b32<0x0Fu>(x.w[11], x.w[13], x.w[1]);
    uint32_t l0_56 = awzeal_lop3_b32<0x2Au>(x.w[10], x.w[8], x.w[6]);
    uint32_t l0_57 = awzeal_lop3_b32<0x89u>(x.w[14], x.w[7], x.w[15]);
    uint32_t l0_58 = awzeal_lop3_b32<0xF3u>(x.w[4], x.w[5], x.w[10]);
    uint32_t l0_59 = awzeal_lop3_b32<0x45u>(x.w[6], x.w[7], x.w[5]);
    uint32_t l0_60 = awzeal_lop3_b32<0xB4u>(x.w[7], x.w[3], x.w[0]);
    uint32_t l0_61 = awzeal_lop3_b32<0xCFu>(x.w[15], x.w[11], x.w[8]);
    uint32_t l0_62 = awzeal_lop3_b32<0x67u>(x.w[3], x.w[1], x.w[13]);
    uint32_t l0_63 = awzeal_lop3_b32<0x4Du>(x.w[13], x.w[12], x.w[7]);
    uint32_t l0_64 = awzeal_lop3_b32<0xF0u>(x.w[7], x.w[9], x.w[3]);
    uint32_t l0_65 = awzeal_lop3_b32<0xC3u>(x.w[0], x.w[12], x.w[14]);
    uint32_t l0_66 = awzeal_lop3_b32<0xE8u>(x.w[5], x.w[3], x.w[2]);
    uint32_t l0_67 = awzeal_lop3_b32<0x73u>(x.w[9], x.w[11], x.w[10]);
    uint32_t l0_68 = awzeal_lop3_b32<0x22u>(x.w[11], x.w[2], x.w[12]);
    uint32_t l0_69 = awzeal_lop3_b32<0x73u>(x.w[1], x.w[4], x.w[5]);
    uint32_t l0_70 = awzeal_lop3_b32<0xA2u>(x.w[10], x.w[15], x.w[0]);
    uint32_t l0_71 = awzeal_lop3_b32<0x0Bu>(x.w[12], x.w[5], x.w[13]);
    uint32_t l0_72 = awzeal_lop3_b32<0xAFu>(x.w[6], x.w[8], x.w[7]);
    uint32_t l0_73 = awzeal_lop3_b32<0xD0u>(x.w[8], x.w[14], x.w[1]);
    uint32_t l0_74 = awzeal_lop3_b32<0x77u>(x.w[4], x.w[7], x.w[8]);
    uint32_t l0_75 = awzeal_lop3_b32<0x31u>(x.w[15], x.w[10], x.w[11]);
    uint32_t l0_76 = awzeal_lop3_b32<0x7Fu>(x.w[14], x.w[6], x.w[5]);
    uint32_t l0_77 = awzeal_lop3_b32<0xAAu>(x.w[2], x.w[13], x.w[0]);
    uint32_t l0_78 = awzeal_lop3_b32<0x44u>(x.w[3], x.w[1], x.w[13]);
    uint32_t l0_79 = awzeal_lop3_b32<0xAAu>(x.w[13], x.w[0], x.w[6]);
    uint32_t l0_80 = awzeal_lop3_b32<0xD5u>(x.w[1], x.w[14], x.w[7]);
    uint32_t l0_81 = awzeal_lop3_b32<0xA8u>(x.w[12], x.w[0], x.w[6]);
    uint32_t l0_82 = awzeal_lop3_b32<0xE0u>(x.w[10], x.w[4], x.w[8]);
    uint32_t l0_83 = awzeal_lop3_b32<0xFAu>(x.w[2], x.w[12], x.w[15]);
    uint32_t l0_84 = awzeal_lop3_b32<0xA8u>(x.w[7], x.w[10], x.w[5]);
    uint32_t l0_85 = awzeal_lop3_b32<0xF5u>(x.w[15], x.w[2], x.w[3]);
    uint32_t l0_86 = awzeal_lop3_b32<0x31u>(x.w[9], x.w[11], x.w[13]);
    uint32_t l0_87 = awzeal_lop3_b32<0xAAu>(x.w[14], x.w[6], x.w[1]);
    uint32_t l0_88 = awzeal_lop3_b32<0xC8u>(x.w[5], x.w[3], x.w[10]);
    uint32_t l0_89 = awzeal_lop3_b32<0xA8u>(x.w[6], x.w[8], x.w[14]);
    uint32_t l0_90 = awzeal_lop3_b32<0x0Bu>(x.w[8], x.w[9], x.w[4]);
    uint32_t l0_91 = awzeal_lop3_b32<0xE8u>(x.w[11], x.w[5], x.w[9]);
    uint32_t l0_92 = awzeal_lop3_b32<0x55u>(x.w[3], x.w[15], x.w[11]);
    uint32_t l0_93 = awzeal_lop3_b32<0x05u>(x.w[4], x.w[1], x.w[12]);
    uint32_t l0_94 = awzeal_lop3_b32<0xDDu>(x.w[13], x.w[7], x.w[0]);
    uint32_t l0_95 = awzeal_lop3_b32<0x9Au>(x.w[0], x.w[13], x.w[2]);
    /* Layer 1: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l1_0 = awzeal_lop3_b32<0xA2u>(l0_0, l0_53, l0_18);
    uint32_t l1_1 = awzeal_lop3_b32<0xAEu>(l0_1, l0_37, l0_41);
    uint32_t l1_2 = awzeal_lop3_b32<0xFDu>(l0_2, l0_41, l0_3);
    uint32_t l1_3 = awzeal_lop3_b32<0x80u>(l0_3, l0_95, l0_51);
    uint32_t l1_4 = awzeal_lop3_b32<0x02u>(l0_4, l0_60, l0_33);
    uint32_t l1_5 = awzeal_lop3_b32<0x30u>(l0_5, l0_35, l0_42);
    uint32_t l1_6 = awzeal_lop3_b32<0xAFu>(l0_6, l0_21, l0_5);
    uint32_t l1_7 = awzeal_lop3_b32<0x40u>(l0_7, l0_49, l0_21);
    uint32_t l1_8 = awzeal_lop3_b32<0x32u>(l0_8, l0_61, l0_9);
    uint32_t l1_9 = awzeal_lop3_b32<0x8Au>(l0_9, l0_63, l0_50);
    uint32_t l1_10 = awzeal_lop3_b32<0xC2u>(l0_10, l0_92, l0_73);
    uint32_t l1_11 = awzeal_lop3_b32<0x02u>(l0_11, l0_10, l0_19);
    uint32_t l1_12 = awzeal_lop3_b32<0x08u>(l0_12, l0_78, l0_24);
    uint32_t l1_13 = awzeal_lop3_b32<0x02u>(l0_13, l0_94, l0_82);
    uint32_t l1_14 = awzeal_lop3_b32<0x60u>(l0_14, l0_71, l0_25);
    uint32_t l1_15 = awzeal_lop3_b32<0x01u>(l0_15, l0_76, l0_87);
    uint32_t l1_16 = awzeal_lop3_b32<0x0Eu>(l0_16, l0_84, l0_66);
    uint32_t l1_17 = awzeal_lop3_b32<0x88u>(l0_17, l0_50, l0_94);
    uint32_t l1_18 = awzeal_lop3_b32<0x7Du>(l0_18, l0_55, l0_12);
    uint32_t l1_19 = awzeal_lop3_b32<0x54u>(l0_19, l0_28, l0_85);
    uint32_t l1_20 = awzeal_lop3_b32<0xE0u>(l0_20, l0_44, l0_60);
    uint32_t l1_21 = awzeal_lop3_b32<0x3Au>(l0_21, l0_87, l0_92);
    uint32_t l1_22 = awzeal_lop3_b32<0x37u>(l0_22, l0_88, l0_31);
    uint32_t l1_23 = awzeal_lop3_b32<0xF1u>(l0_23, l0_9, l0_4);
    uint32_t l1_24 = awzeal_lop3_b32<0x3Fu>(l0_24, l0_11, l0_54);
    uint32_t l1_25 = awzeal_lop3_b32<0x57u>(l0_25, l0_19, l0_15);
    uint32_t l1_26 = awzeal_lop3_b32<0xABu>(l0_26, l0_1, l0_57);
    uint32_t l1_27 = awzeal_lop3_b32<0x8Eu>(l0_27, l0_20, l0_84);
    uint32_t l1_28 = awzeal_lop3_b32<0x2Au>(l0_28, l0_93, l0_55);
    uint32_t l1_29 = awzeal_lop3_b32<0x70u>(l0_29, l0_74, l0_89);
    uint32_t l1_30 = awzeal_lop3_b32<0xEAu>(l0_30, l0_73, l0_80);
    uint32_t l1_31 = awzeal_lop3_b32<0xE0u>(l0_31, l0_59, l0_38);
    uint32_t l1_32 = awzeal_lop3_b32<0x5Fu>(l0_32, l0_72, l0_33);
    uint32_t l1_33 = awzeal_lop3_b32<0x0Bu>(l0_33, l0_82, l0_53);
    uint32_t l1_34 = awzeal_lop3_b32<0x5Fu>(l0_34, l0_16, l0_64);
    uint32_t l1_35 = awzeal_lop3_b32<0x22u>(l0_35, l0_62, l0_1);
    uint32_t l1_36 = awzeal_lop3_b32<0xE0u>(l0_36, l0_0, l0_2);
    uint32_t l1_37 = awzeal_lop3_b32<0x8Au>(l0_37, l0_51, l0_6);
    uint32_t l1_38 = awzeal_lop3_b32<0xF1u>(l0_38, l0_85, l0_27);
    uint32_t l1_39 = awzeal_lop3_b32<0xBFu>(l0_39, l0_6, l0_74);
    uint32_t l1_40 = awzeal_lop3_b32<0xF2u>(l0_40, l0_5, l0_76);
    uint32_t l1_41 = awzeal_lop3_b32<0x2Fu>(l0_41, l0_64, l0_62);
    uint32_t l1_42 = awzeal_lop3_b32<0x80u>(l0_42, l0_54, l0_77);
    uint32_t l1_43 = awzeal_lop3_b32<0x0Au>(l0_43, l0_24, l0_47);
    uint32_t l1_44 = awzeal_lop3_b32<0x8Au>(l0_44, l0_23, l0_43);
    uint32_t l1_45 = awzeal_lop3_b32<0x3Bu>(l0_45, l0_14, l0_20);
    uint32_t l1_46 = awzeal_lop3_b32<0x0Bu>(l0_46, l0_17, l0_14);
    uint32_t l1_47 = awzeal_lop3_b32<0xE0u>(l0_47, l0_29, l0_34);
    uint32_t l1_48 = awzeal_lop3_b32<0x15u>(l0_48, l0_90, l0_65);
    uint32_t l1_49 = awzeal_lop3_b32<0xDFu>(l0_49, l0_70, l0_71);
    uint32_t l1_50 = awzeal_lop3_b32<0x37u>(l0_50, l0_77, l0_67);
    uint32_t l1_51 = awzeal_lop3_b32<0xA8u>(l0_51, l0_81, l0_49);
    uint32_t l1_52 = awzeal_lop3_b32<0x54u>(l0_52, l0_15, l0_81);
    uint32_t l1_53 = awzeal_lop3_b32<0x7Du>(l0_53, l0_56, l0_63);
    uint32_t l1_54 = awzeal_lop3_b32<0x31u>(l0_54, l0_68, l0_17);
    uint32_t l1_55 = awzeal_lop3_b32<0xDFu>(l0_55, l0_31, l0_71);
    uint32_t l1_56 = awzeal_lop3_b32<0x1Bu>(l0_56, l0_57, l0_29);
    uint32_t l1_57 = awzeal_lop3_b32<0x32u>(l0_57, l0_13, l0_91);
    uint32_t l1_58 = awzeal_lop3_b32<0xB2u>(l0_58, l0_8, l0_78);
    uint32_t l1_59 = awzeal_lop3_b32<0x27u>(l0_59, l0_27, l0_46);
    uint32_t l1_60 = awzeal_lop3_b32<0xF2u>(l0_60, l0_86, l0_79);
    uint32_t l1_61 = awzeal_lop3_b32<0xF3u>(l0_61, l0_4, l0_62);
    uint32_t l1_62 = awzeal_lop3_b32<0xEAu>(l0_62, l0_48, l0_59);
    uint32_t l1_63 = awzeal_lop3_b32<0xEAu>(l0_63, l0_67, l0_30);
    uint32_t l1_64 = awzeal_lop3_b32<0x8Au>(l0_64, l0_42, l0_13);
    uint32_t l1_65 = awzeal_lop3_b32<0x0Bu>(l0_65, l0_22, l0_11);
    uint32_t l1_66 = awzeal_lop3_b32<0xBAu>(l0_66, l0_83, l0_40);
    uint32_t l1_67 = awzeal_lop3_b32<0xBAu>(l0_67, l0_45, l0_9);
    uint32_t l1_68 = awzeal_lop3_b32<0xA0u>(l0_68, l0_18, l0_22);
    uint32_t l1_69 = awzeal_lop3_b32<0x88u>(l0_69, l0_39, l0_45);
    uint32_t l1_70 = awzeal_lop3_b32<0x50u>(l0_70, l0_52, l0_28);
    uint32_t l1_71 = awzeal_lop3_b32<0xA8u>(l0_71, l0_80, l0_86);
    uint32_t l1_72 = awzeal_lop3_b32<0x50u>(l0_72, l0_30, l0_37);
    uint32_t l1_73 = awzeal_lop3_b32<0x2Au>(l0_73, l0_91, l0_48);
    uint32_t l1_74 = awzeal_lop3_b32<0x17u>(l0_74, l0_69, l0_83);
    uint32_t l1_75 = awzeal_lop3_b32<0xD5u>(l0_75, l0_2, l0_88);
    uint32_t l1_76 = awzeal_lop3_b32<0xA2u>(l0_76, l0_7, l0_36);
    uint32_t l1_77 = awzeal_lop3_b32<0x10u>(l0_77, l0_66, l0_0);
    uint32_t l1_78 = awzeal_lop3_b32<0x2Au>(l0_78, l0_46, l0_95);
    uint32_t l1_79 = awzeal_lop3_b32<0x31u>(l0_79, l0_3, l0_56);
    uint32_t l1_80 = awzeal_lop3_b32<0x20u>(l0_80, l0_43, l0_52);
    uint32_t l1_81 = awzeal_lop3_b32<0x44u>(l0_81, l0_38, l0_26);
    uint32_t l1_82 = awzeal_lop3_b32<0xF2u>(l0_82, l0_33, l0_44);
    uint32_t l1_83 = awzeal_lop3_b32<0xC4u>(l0_83, l0_32, l0_72);
    uint32_t l1_84 = awzeal_lop3_b32<0xCEu>(l0_84, l0_26, l0_68);
    uint32_t l1_85 = awzeal_lop3_b32<0x5Du>(l0_85, l0_65, l0_90);
    uint32_t l1_86 = awzeal_lop3_b32<0x9Au>(l0_86, l0_47, l0_35);
    uint32_t l1_87 = awzeal_lop3_b32<0x8Eu>(l0_87, l0_25, l0_39);
    uint32_t l1_88 = awzeal_lop3_b32<0x2Bu>(l0_88, l0_89, l0_7);
    uint32_t l1_89 = awzeal_lop3_b32<0x2Fu>(l0_89, l0_79, l0_58);
    uint32_t l1_90 = awzeal_lop3_b32<0x2Eu>(l0_90, l0_58, l0_69);
    uint32_t l1_91 = awzeal_lop3_b32<0x74u>(l0_91, l0_40, l0_16);
    uint32_t l1_92 = awzeal_lop3_b32<0xECu>(l0_92, l0_34, l0_10);
    uint32_t l1_93 = awzeal_lop3_b32<0x80u>(l0_93, l0_36, l0_23);
    uint32_t l1_94 = awzeal_lop3_b32<0x22u>(l0_94, l0_75, l0_93);
    uint32_t l1_95 = awzeal_lop3_b32<0x70u>(l0_95, l0_12, l0_75);
    /* Layer 2: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l2_0 = awzeal_lop3_b32<0xB0u>(l1_27, l1_15, l1_54);
    uint32_t l2_1 = awzeal_lop3_b32<0x1Au>(l1_42, l1_49, l1_43);
    uint32_t l2_2 = awzeal_lop3_b32<0x20u>(l1_36, l1_48, l1_70);
    uint32_t l2_3 = awzeal_lop3_b32<0x73u>(l1_24, l1_30, l1_36);
    uint32_t l2_4 = awzeal_lop3_b32<0x13u>(l1_68, l1_47, l1_7);
    uint32_t l2_5 = awzeal_lop3_b32<0x51u>(l1_39, l1_3, l1_67);
    uint32_t l2_6 = awzeal_lop3_b32<0xCFu>(l1_84, l1_46, l1_10);
    uint32_t l2_7 = awzeal_lop3_b32<0x4Fu>(l1_65, l1_1, l1_21);
    uint32_t l2_8 = awzeal_lop3_b32<0x88u>(l1_37, l1_14, l1_28);
    uint32_t l2_9 = awzeal_lop3_b32<0x07u>(l1_85, l1_92, l1_6);
    uint32_t l2_10 = awzeal_lop3_b32<0xF1u>(l1_56, l1_22, l1_26);
    uint32_t l2_11 = awzeal_lop3_b32<0xB3u>(l1_11, l1_82, l1_78);
    uint32_t l2_12 = awzeal_lop3_b32<0x45u>(l1_94, l1_69, l1_81);
    uint32_t l2_13 = awzeal_lop3_b32<0xC8u>(l1_53, l1_21, l1_73);
    uint32_t l2_14 = awzeal_lop3_b32<0x0Du>(l1_33, l1_60, l1_86);
    uint32_t l2_15 = awzeal_lop3_b32<0x3Fu>(l1_59, l1_78, l1_39);
    uint32_t l2_16 = awzeal_lop3_b32<0x2Bu>(l1_52, l1_86, l1_38);
    uint32_t l2_17 = awzeal_lop3_b32<0x57u>(l1_16, l1_77, l1_13);
    uint32_t l2_18 = awzeal_lop3_b32<0x53u>(l1_38, l1_45, l1_47);
    uint32_t l2_19 = awzeal_lop3_b32<0xDCu>(l1_81, l1_64, l1_57);
    uint32_t l2_20 = awzeal_lop3_b32<0xEAu>(l1_71, l1_17, l1_9);
    uint32_t l2_21 = awzeal_lop3_b32<0x77u>(l1_25, l1_87, l1_33);
    uint32_t l2_22 = awzeal_lop3_b32<0xF5u>(l1_73, l1_43, l1_27);
    uint32_t l2_23 = awzeal_lop3_b32<0x93u>(l1_4, l1_41, l1_42);
    uint32_t l2_24 = awzeal_lop3_b32<0x45u>(l1_62, l1_63, l1_72);
    uint32_t l2_25 = awzeal_lop3_b32<0x54u>(l1_44, l1_61, l1_24);
    uint32_t l2_26 = awzeal_lop3_b32<0x2Fu>(l1_10, l1_70, l1_94);
    uint32_t l2_27 = awzeal_lop3_b32<0xA0u>(l1_66, l1_83, l1_91);
    uint32_t l2_28 = awzeal_lop3_b32<0xFDu>(l1_35, l1_32, l1_20);
    uint32_t l2_29 = awzeal_lop3_b32<0x71u>(l1_7, l1_51, l1_95);
    uint32_t l2_30 = awzeal_lop3_b32<0x11u>(l1_19, l1_2, l1_22);
    uint32_t l2_31 = awzeal_lop3_b32<0x4Fu>(l1_74, l1_95, l1_53);
    uint32_t l2_32 = awzeal_lop3_b32<0xB2u>(l1_93, l1_18, l1_90);
    uint32_t l2_33 = awzeal_lop3_b32<0x45u>(l1_6, l1_48, l1_87);
    uint32_t l2_34 = awzeal_lop3_b32<0x3Bu>(l1_12, l1_30, l1_34);
    uint32_t l2_35 = awzeal_lop3_b32<0xFAu>(l1_34, l1_32, l1_8);
    uint32_t l2_36 = awzeal_lop3_b32<0x1Fu>(l1_90, l1_0, l1_93);
    uint32_t l2_37 = awzeal_lop3_b32<0x23u>(l1_40, l1_52, l1_82);
    uint32_t l2_38 = awzeal_lop3_b32<0x3Bu>(l1_67, l1_31, l1_4);
    uint32_t l2_39 = awzeal_lop3_b32<0x8Fu>(l1_31, l1_75, l1_46);
    uint32_t l2_40 = awzeal_lop3_b32<0x8Eu>(l1_75, l1_3, l1_14);
    uint32_t l2_41 = awzeal_lop3_b32<0x1Fu>(l1_26, l1_19, l1_60);
    uint32_t l2_42 = awzeal_lop3_b32<0x10u>(l1_13, l1_49, l1_2);
    uint32_t l2_43 = awzeal_lop3_b32<0xCEu>(l1_88, l1_89, l1_61);
    uint32_t l2_44 = awzeal_lop3_b32<0x31u>(l1_0, l1_84, l1_35);
    uint32_t l2_45 = awzeal_lop3_b32<0x45u>(l1_54, l1_29, l1_17);
    uint32_t l2_46 = awzeal_lop3_b32<0x70u>(l1_23, l1_12, l1_58);
    uint32_t l2_47 = awzeal_lop3_b32<0x0Bu>(l1_50, l1_56, l1_51);
    uint32_t l2_48 = awzeal_lop3_b32<0xB1u>(l1_91, l1_80, l1_62);
    uint32_t l2_49 = awzeal_lop3_b32<0x4Cu>(l1_18, l1_83, l1_45);
    uint32_t l2_50 = awzeal_lop3_b32<0x3Bu>(l1_80, l1_37, l1_11);
    uint32_t l2_51 = awzeal_lop3_b32<0x5Du>(l1_29, l1_77, l1_74);
    uint32_t l2_52 = awzeal_lop3_b32<0xF1u>(l1_8, l1_16, l1_23);
    uint32_t l2_53 = awzeal_lop3_b32<0xAEu>(l1_57, l1_59, l1_63);
    uint32_t l2_54 = awzeal_lop3_b32<0x8Eu>(l1_9, l1_50, l1_79);
    uint32_t l2_55 = awzeal_lop3_b32<0xA9u>(l1_55, l1_65, l1_66);
    uint32_t l2_56 = awzeal_lop3_b32<0xDCu>(l1_58, l1_88, l1_69);
    uint32_t l2_57 = awzeal_lop3_b32<0xB3u>(l1_72, l1_44, l1_64);
    uint32_t l2_58 = awzeal_lop3_b32<0x53u>(l1_20, l1_5, l1_55);
    uint32_t l2_59 = awzeal_lop3_b32<0xD5u>(l1_79, l1_15, l1_40);
    uint32_t l2_60 = awzeal_lop3_b32<0xFCu>(l1_28, l1_76, l1_71);
    uint32_t l2_61 = awzeal_lop3_b32<0xBAu>(l1_76, l1_1, l1_25);
    uint32_t l2_62 = awzeal_lop3_b32<0x88u>(l1_89, l1_85, l1_41);
    uint32_t l2_63 = awzeal_lop3_b32<0x8Cu>(l1_5, l1_92, l1_68);
    /* Layer 3: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l3_0 = awzeal_lop3_b32<0x0Du>(l2_0, l2_36, l2_29);
    uint32_t l3_1 = awzeal_lop3_b32<0x37u>(l2_1, l2_26, l2_43);
    uint32_t l3_2 = awzeal_lop3_b32<0x8Cu>(l2_2, l2_14, l2_60);
    uint32_t l3_3 = awzeal_lop3_b32<0x45u>(l2_3, l2_10, l2_51);
    uint32_t l3_4 = awzeal_lop3_b32<0x0Fu>(l2_4, l2_37, l2_33);
    uint32_t l3_5 = awzeal_lop3_b32<0xA2u>(l2_5, l2_2, l2_22);
    uint32_t l3_6 = awzeal_lop3_b32<0x57u>(l2_6, l2_28, l2_55);
    uint32_t l3_7 = awzeal_lop3_b32<0x88u>(l2_7, l2_19, l2_17);
    uint32_t l3_8 = awzeal_lop3_b32<0x45u>(l2_8, l2_53, l2_46);
    uint32_t l3_9 = awzeal_lop3_b32<0x6Cu>(l2_9, l2_41, l2_48);
    uint32_t l3_10 = awzeal_lop3_b32<0xC8u>(l2_10, l2_9, l2_11);
    uint32_t l3_11 = awzeal_lop3_b32<0xAFu>(l2_11, l2_40, l2_36);
    uint32_t l3_12 = awzeal_lop3_b32<0x1Du>(l2_12, l2_24, l2_25);
    uint32_t l3_13 = awzeal_lop3_b32<0x23u>(l2_13, l2_4, l2_3);
    uint32_t l3_14 = awzeal_lop3_b32<0xCBu>(l2_14, l2_29, l2_52);
    uint32_t l3_15 = awzeal_lop3_b32<0x6Eu>(l2_15, l2_20, l2_2);
    uint32_t l3_16 = awzeal_lop3_b32<0x75u>(l2_16, l2_35, l2_10);
    uint32_t l3_17 = awzeal_lop3_b32<0xE0u>(l2_17, l2_33, l2_35);
    uint32_t l3_18 = awzeal_lop3_b32<0xA2u>(l2_18, l2_50, l2_31);
    uint32_t l3_19 = awzeal_lop3_b32<0xAEu>(l2_19, l2_8, l2_14);
    uint32_t l3_20 = awzeal_lop3_b32<0x1Fu>(l2_20, l2_0, l2_1);
    uint32_t l3_21 = awzeal_lop3_b32<0x77u>(l2_21, l2_43, l2_41);
    uint32_t l3_22 = awzeal_lop3_b32<0x2Bu>(l2_22, l2_63, l2_16);
    uint32_t l3_23 = awzeal_lop3_b32<0x2Au>(l2_23, l2_51, l2_19);
    uint32_t l3_24 = awzeal_lop3_b32<0x1Fu>(l2_24, l2_18, l2_61);
    uint32_t l3_25 = awzeal_lop3_b32<0xA8u>(l2_25, l2_17, l2_26);
    uint32_t l3_26 = awzeal_lop3_b32<0x44u>(l2_26, l2_12, l2_37);
    uint32_t l3_27 = awzeal_lop3_b32<0x2Au>(l2_27, l2_28, l2_6);
    uint32_t l3_28 = awzeal_lop3_b32<0x0Au>(l2_28, l2_58, l2_45);
    uint32_t l3_29 = awzeal_lop3_b32<0xA8u>(l2_29, l2_52, l2_53);
    uint32_t l3_30 = awzeal_lop3_b32<0x37u>(l2_30, l2_59, l2_54);
    uint32_t l3_31 = awzeal_lop3_b32<0xA2u>(l2_31, l2_45, l2_15);
    uint32_t l3_32 = awzeal_lop3_b32<0x68u>(l2_32, l2_46, l2_42);
    uint32_t l3_33 = awzeal_lop3_b32<0x32u>(l2_33, l2_44, l2_45);
    uint32_t l3_34 = awzeal_lop3_b32<0x51u>(l2_34, l2_32, l2_50);
    uint32_t l3_35 = awzeal_lop3_b32<0x0Bu>(l2_35, l2_47, l2_9);
    uint32_t l3_36 = awzeal_lop3_b32<0x3Bu>(l2_36, l2_61, l2_32);
    uint32_t l3_37 = awzeal_lop3_b32<0xF2u>(l2_37, l2_13, l2_30);
    uint32_t l3_38 = awzeal_lop3_b32<0xB3u>(l2_38, l2_7, l2_8);
    uint32_t l3_39 = awzeal_lop3_b32<0x50u>(l2_39, l2_22, l2_13);
    uint32_t l3_40 = awzeal_lop3_b32<0x0Du>(l2_40, l2_25, l2_49);
    uint32_t l3_41 = awzeal_lop3_b32<0xDCu>(l2_41, l2_54, l2_39);
    uint32_t l3_42 = awzeal_lop3_b32<0x44u>(l2_42, l2_38, l2_62);
    uint32_t l3_43 = awzeal_lop3_b32<0xC0u>(l2_43, l2_60, l2_58);
    uint32_t l3_44 = awzeal_lop3_b32<0x15u>(l2_44, l2_21, l2_27);
    uint32_t l3_45 = awzeal_lop3_b32<0x70u>(l2_45, l2_15, l2_18);
    uint32_t l3_46 = awzeal_lop3_b32<0xC4u>(l2_46, l2_39, l2_0);
    uint32_t l3_47 = awzeal_lop3_b32<0xD5u>(l2_47, l2_30, l2_5);
    uint32_t l3_48 = awzeal_lop3_b32<0x37u>(l2_48, l2_5, l2_63);
    uint32_t l3_49 = awzeal_lop3_b32<0x8Fu>(l2_49, l2_31, l2_28);
    uint32_t l3_50 = awzeal_lop3_b32<0xDCu>(l2_50, l2_6, l2_12);
    uint32_t l3_51 = awzeal_lop3_b32<0xA8u>(l2_51, l2_16, l2_26);
    uint32_t l3_52 = awzeal_lop3_b32<0x23u>(l2_52, l2_57, l2_47);
    uint32_t l3_53 = awzeal_lop3_b32<0x2Fu>(l2_53, l2_49, l2_7);
    uint32_t l3_54 = awzeal_lop3_b32<0xF1u>(l2_54, l2_1, l2_21);
    uint32_t l3_55 = awzeal_lop3_b32<0x0Du>(l2_55, l2_34, l2_35);
    uint32_t l3_56 = awzeal_lop3_b32<0x70u>(l2_56, l2_55, l2_23);
    uint32_t l3_57 = awzeal_lop3_b32<0x32u>(l2_57, l2_48, l2_4);
    uint32_t l3_58 = awzeal_lop3_b32<0x23u>(l2_58, l2_11, l2_59);
    uint32_t l3_59 = awzeal_lop3_b32<0xDDu>(l2_59, l2_62, l2_38);
    uint32_t l3_60 = awzeal_lop3_b32<0xCFu>(l2_60, l2_23, l2_40);
    uint32_t l3_61 = awzeal_lop3_b32<0xCEu>(l2_61, l2_3, l2_56);
    uint32_t l3_62 = awzeal_lop3_b32<0x5Du>(l2_62, l2_56, l2_20);
    uint32_t l3_63 = awzeal_lop3_b32<0xBBu>(l2_63, l2_42, l2_57);
    /* Layer 4: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l4_0 = awzeal_lop3_b32<0x51u>(l3_49, l3_61, l3_25);
    uint32_t l4_1 = awzeal_lop3_b32<0xB0u>(l3_38, l3_15, l3_44);
    uint32_t l4_2 = awzeal_lop3_b32<0x14u>(l3_10, l3_47, l3_13);
    uint32_t l4_3 = awzeal_lop3_b32<0x0Eu>(l3_51, l3_17, l3_62);
    uint32_t l4_4 = awzeal_lop3_b32<0x0Du>(l3_44, l3_41, l3_52);
    uint32_t l4_5 = awzeal_lop3_b32<0x54u>(l3_30, l3_42, l3_46);
    uint32_t l4_6 = awzeal_lop3_b32<0x0Du>(l3_31, l3_12, l3_2);
    uint32_t l4_7 = awzeal_lop3_b32<0x54u>(l3_19, l3_8, l3_0);
    uint32_t l4_8 = awzeal_lop3_b32<0x2Au>(l3_36, l3_40, l3_22);
    uint32_t l4_9 = awzeal_lop3_b32<0xE0u>(l3_58, l3_59, l3_15);
    uint32_t l4_10 = awzeal_lop3_b32<0x51u>(l3_11, l3_56, l3_4);
    uint32_t l4_11 = awzeal_lop3_b32<0x0Eu>(l3_26, l3_9, l3_48);
    uint32_t l4_12 = awzeal_lop3_b32<0x45u>(l3_28, l3_22, l3_29);
    uint32_t l4_13 = awzeal_lop3_b32<0x44u>(l3_1, l3_62, l3_40);
    uint32_t l4_14 = awzeal_lop3_b32<0xA8u>(l3_4, l3_18, l3_61);
    uint32_t l4_15 = awzeal_lop3_b32<0x44u>(l3_0, l3_60, l3_23);
    uint32_t l4_16 = awzeal_lop3_b32<0x13u>(l3_45, l3_54, l3_39);
    uint32_t l4_17 = awzeal_lop3_b32<0xF0u>(l3_39, l3_27, l3_20);
    uint32_t l4_18 = awzeal_lop3_b32<0x74u>(l3_52, l3_6, l3_41);
    uint32_t l4_19 = awzeal_lop3_b32<0xA2u>(l3_13, l3_23, l3_33);
    uint32_t l4_20 = awzeal_lop3_b32<0x31u>(l3_55, l3_5, l3_60);
    uint32_t l4_21 = awzeal_lop3_b32<0x13u>(l3_57, l3_14, l3_1);
    uint32_t l4_22 = awzeal_lop3_b32<0x2Au>(l3_35, l3_37, l3_36);
    uint32_t l4_23 = awzeal_lop3_b32<0x54u>(l3_63, l3_29, l3_27);
    uint32_t l4_24 = awzeal_lop3_b32<0xD0u>(l3_24, l3_16, l3_9);
    uint32_t l4_25 = awzeal_lop3_b32<0xA2u>(l3_25, l3_33, l3_21);
    uint32_t l4_26 = awzeal_lop3_b32<0xB0u>(l3_21, l3_46, l3_47);
    uint32_t l4_27 = awzeal_lop3_b32<0x8Au>(l3_43, l3_2, l3_53);
    uint32_t l4_28 = awzeal_lop3_b32<0x0Bu>(l3_20, l3_32, l3_42);
    uint32_t l4_29 = awzeal_lop3_b32<0x8Au>(l3_3, l3_53, l3_10);
    uint32_t l4_30 = awzeal_lop3_b32<0x08u>(l3_7, l3_48, l3_57);
    uint32_t l4_31 = awzeal_lop3_b32<0x4Du>(l3_50, l3_34, l3_59);
    AwzealLop3Mask8 out;
    uint32_t maj_0 = awzeal_lop3_b32<0xE8u>(l4_0, l4_1, l4_2);
    uint32_t any_0 = awzeal_lop3_b32<0xFEu>(l4_0, l4_1, l4_2);
    out.m[0] = awzeal_lop3_b32<0xF8u>(maj_0, any_0, l4_3);
    uint32_t maj_1 = awzeal_lop3_b32<0xE8u>(l4_4, l4_5, l4_6);
    uint32_t any_1 = awzeal_lop3_b32<0xFEu>(l4_4, l4_5, l4_6);
    out.m[1] = awzeal_lop3_b32<0xF8u>(maj_1, any_1, l4_7);
    uint32_t maj_2 = awzeal_lop3_b32<0xE8u>(l4_8, l4_9, l4_10);
    uint32_t any_2 = awzeal_lop3_b32<0xFEu>(l4_8, l4_9, l4_10);
    out.m[2] = awzeal_lop3_b32<0xF8u>(maj_2, any_2, l4_11);
    uint32_t maj_3 = awzeal_lop3_b32<0xE8u>(l4_12, l4_13, l4_14);
    uint32_t any_3 = awzeal_lop3_b32<0xFEu>(l4_12, l4_13, l4_14);
    out.m[3] = awzeal_lop3_b32<0xF8u>(maj_3, any_3, l4_15);
    uint32_t maj_4 = awzeal_lop3_b32<0xE8u>(l4_16, l4_17, l4_18);
    uint32_t any_4 = awzeal_lop3_b32<0xFEu>(l4_16, l4_17, l4_18);
    out.m[4] = awzeal_lop3_b32<0xF8u>(maj_4, any_4, l4_19);
    uint32_t maj_5 = awzeal_lop3_b32<0xE8u>(l4_20, l4_21, l4_22);
    uint32_t any_5 = awzeal_lop3_b32<0xFEu>(l4_20, l4_21, l4_22);
    out.m[5] = awzeal_lop3_b32<0xF8u>(maj_5, any_5, l4_23);
    uint32_t maj_6 = awzeal_lop3_b32<0xE8u>(l4_24, l4_25, l4_26);
    uint32_t any_6 = awzeal_lop3_b32<0xFEu>(l4_24, l4_25, l4_26);
    out.m[6] = awzeal_lop3_b32<0xF8u>(maj_6, any_6, l4_27);
    uint32_t maj_7 = awzeal_lop3_b32<0xE8u>(l4_28, l4_29, l4_30);
    uint32_t any_7 = awzeal_lop3_b32<0xFEu>(l4_28, l4_29, l4_30);
    out.m[7] = awzeal_lop3_b32<0xF8u>(maj_7, any_7, l4_31);
    return out;
}

extern "C" __device__ __noinline__ AwzealLop3Mask8 awzeal_lop3_expert_prefetch_eval_body(AwzealLop3Input16 x) {
    return awzeal_lop3_expert_prefetch_eval_inline(x);
}

__global__ void awzeal_lop3_expert_prefetch_kernel(
    const AwzealLop3Input16 * __restrict__ d_in,
    AwzealLop3Mask8 * __restrict__ d_out,
    uint32_t n_tiles
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_tiles) {
        d_out[tid] = awzeal_lop3_expert_prefetch_eval_inline(d_in[tid]);
    }
}

/* Register-passed gate body kernel: 0 LDG loads total in SASS */
__global__ void awzeal_lop3_expert_prefetch_reg_kernel(
    AwzealLop3Input16 x,
    AwzealLop3Mask8 * __restrict__ d_out
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_out[0] = awzeal_lop3_expert_prefetch_eval_inline(x);
    }
}

/* === Compiled Zero-VRAM LOP3-NET: microsec (288 gates, 288 non-trivial, 16 inputs -> 4 classes, 0 bytes weight VRAM) === */
#define AWZEAL_LOP3_MICROSEC_N_INPUTS 16
#define AWZEAL_LOP3_MICROSEC_N_CLASSES 4
#define AWZEAL_LOP3_MICROSEC_TOTAL_GATES 288
#define AWZEAL_LOP3_MICROSEC_NONTRIVIAL_GATES 288
#define AWZEAL_LOP3_MICROSEC_GROUP_SIZE 8

static __device__ __forceinline__ AwzealLop3QuadOut awzeal_lop3_microsec_eval_inline(AwzealLop3Input16 x) {
    /* Layer 0: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l0_0 = awzeal_lop3_b32<0xFCu>(x.w[12], x.w[10], x.w[4]);
    uint32_t l0_1 = awzeal_lop3_b32<0x19u>(x.w[3], x.w[8], x.w[13]);
    uint32_t l0_2 = awzeal_lop3_b32<0x03u>(x.w[9], x.w[12], x.w[7]);
    uint32_t l0_3 = awzeal_lop3_b32<0x83u>(x.w[14], x.w[4], x.w[15]);
    uint32_t l0_4 = awzeal_lop3_b32<0xFEu>(x.w[0], x.w[7], x.w[1]);
    uint32_t l0_5 = awzeal_lop3_b32<0xC8u>(x.w[5], x.w[9], x.w[2]);
    uint32_t l0_6 = awzeal_lop3_b32<0x7Cu>(x.w[6], x.w[1], x.w[5]);
    uint32_t l0_7 = awzeal_lop3_b32<0x52u>(x.w[11], x.w[13], x.w[9]);
    uint32_t l0_8 = awzeal_lop3_b32<0xFAu>(x.w[10], x.w[14], x.w[12]);
    uint32_t l0_9 = awzeal_lop3_b32<0x40u>(x.w[1], x.w[6], x.w[8]);
    uint32_t l0_10 = awzeal_lop3_b32<0x01u>(x.w[4], x.w[2], x.w[6]);
    uint32_t l0_11 = awzeal_lop3_b32<0x34u>(x.w[2], x.w[5], x.w[3]);
    uint32_t l0_12 = awzeal_lop3_b32<0xDFu>(x.w[13], x.w[0], x.w[14]);
    uint32_t l0_13 = awzeal_lop3_b32<0xAEu>(x.w[15], x.w[0], x.w[11]);
    uint32_t l0_14 = awzeal_lop3_b32<0xFAu>(x.w[7], x.w[3], x.w[1]);
    uint32_t l0_15 = awzeal_lop3_b32<0x7Eu>(x.w[8], x.w[11], x.w[10]);
    uint32_t l0_16 = awzeal_lop3_b32<0x01u>(x.w[14], x.w[13], x.w[6]);
    uint32_t l0_17 = awzeal_lop3_b32<0x8Cu>(x.w[3], x.w[14], x.w[10]);
    uint32_t l0_18 = awzeal_lop3_b32<0x6Au>(x.w[8], x.w[5], x.w[3]);
    uint32_t l0_19 = awzeal_lop3_b32<0x0Eu>(x.w[10], x.w[8], x.w[4]);
    uint32_t l0_20 = awzeal_lop3_b32<0x03u>(x.w[0], x.w[3], x.w[11]);
    uint32_t l0_21 = awzeal_lop3_b32<0x7Fu>(x.w[4], x.w[2], x.w[0]);
    uint32_t l0_22 = awzeal_lop3_b32<0xC4u>(x.w[13], x.w[9], x.w[14]);
    uint32_t l0_23 = awzeal_lop3_b32<0x2Au>(x.w[2], x.w[7], x.w[9]);
    uint32_t l0_24 = awzeal_lop3_b32<0x1Fu>(x.w[9], x.w[1], x.w[8]);
    uint32_t l0_25 = awzeal_lop3_b32<0xFAu>(x.w[6], x.w[11], x.w[5]);
    uint32_t l0_26 = awzeal_lop3_b32<0x60u>(x.w[7], x.w[15], x.w[2]);
    uint32_t l0_27 = awzeal_lop3_b32<0x80u>(x.w[1], x.w[4], x.w[14]);
    uint32_t l0_28 = awzeal_lop3_b32<0xEFu>(x.w[12], x.w[6], x.w[7]);
    uint32_t l0_29 = awzeal_lop3_b32<0x0Bu>(x.w[5], x.w[10], x.w[15]);
    uint32_t l0_30 = awzeal_lop3_b32<0x52u>(x.w[11], x.w[0], x.w[12]);
    uint32_t l0_31 = awzeal_lop3_b32<0x31u>(x.w[15], x.w[12], x.w[1]);
    uint32_t l0_32 = awzeal_lop3_b32<0xE5u>(x.w[10], x.w[5], x.w[0]);
    uint32_t l0_33 = awzeal_lop3_b32<0x35u>(x.w[5], x.w[15], x.w[1]);
    uint32_t l0_34 = awzeal_lop3_b32<0xBCu>(x.w[1], x.w[4], x.w[6]);
    uint32_t l0_35 = awzeal_lop3_b32<0x44u>(x.w[3], x.w[8], x.w[9]);
    uint32_t l0_36 = awzeal_lop3_b32<0x31u>(x.w[15], x.w[2], x.w[13]);
    uint32_t l0_37 = awzeal_lop3_b32<0xF8u>(x.w[7], x.w[13], x.w[12]);
    uint32_t l0_38 = awzeal_lop3_b32<0x1Au>(x.w[4], x.w[12], x.w[3]);
    uint32_t l0_39 = awzeal_lop3_b32<0x4Fu>(x.w[0], x.w[1], x.w[7]);
    uint32_t l0_40 = awzeal_lop3_b32<0xB3u>(x.w[12], x.w[14], x.w[11]);
    uint32_t l0_41 = awzeal_lop3_b32<0xFEu>(x.w[13], x.w[7], x.w[14]);
    uint32_t l0_42 = awzeal_lop3_b32<0xB3u>(x.w[6], x.w[9], x.w[2]);
    uint32_t l0_43 = awzeal_lop3_b32<0xFCu>(x.w[11], x.w[12], x.w[5]);
    uint32_t l0_44 = awzeal_lop3_b32<0x11u>(x.w[14], x.w[6], x.w[4]);
    uint32_t l0_45 = awzeal_lop3_b32<0x09u>(x.w[2], x.w[10], x.w[11]);
    uint32_t l0_46 = awzeal_lop3_b32<0xF5u>(x.w[9], x.w[1], x.w[10]);
    uint32_t l0_47 = awzeal_lop3_b32<0xFEu>(x.w[8], x.w[3], x.w[15]);
    uint32_t l0_48 = awzeal_lop3_b32<0x8Bu>(x.w[2], x.w[13], x.w[12]);
    uint32_t l0_49 = awzeal_lop3_b32<0xC1u>(x.w[3], x.w[0], x.w[5]);
    uint32_t l0_50 = awzeal_lop3_b32<0x01u>(x.w[8], x.w[4], x.w[11]);
    uint32_t l0_51 = awzeal_lop3_b32<0xFCu>(x.w[12], x.w[9], x.w[13]);
    uint32_t l0_52 = awzeal_lop3_b32<0x05u>(x.w[14], x.w[3], x.w[2]);
    uint32_t l0_53 = awzeal_lop3_b32<0x80u>(x.w[9], x.w[7], x.w[0]);
    uint32_t l0_54 = awzeal_lop3_b32<0x73u>(x.w[0], x.w[12], x.w[1]);
    uint32_t l0_55 = awzeal_lop3_b32<0xB3u>(x.w[13], x.w[8], x.w[6]);
    uint32_t l0_56 = awzeal_lop3_b32<0xEEu>(x.w[10], x.w[1], x.w[9]);
    uint32_t l0_57 = awzeal_lop3_b32<0xFDu>(x.w[6], x.w[5], x.w[10]);
    uint32_t l0_58 = awzeal_lop3_b32<0xAFu>(x.w[7], x.w[15], x.w[8]);
    uint32_t l0_59 = awzeal_lop3_b32<0x20u>(x.w[5], x.w[14], x.w[15]);
    uint32_t l0_60 = awzeal_lop3_b32<0xD0u>(x.w[11], x.w[6], x.w[15]);
    uint32_t l0_61 = awzeal_lop3_b32<0x68u>(x.w[1], x.w[2], x.w[7]);
    uint32_t l0_62 = awzeal_lop3_b32<0xECu>(x.w[15], x.w[10], x.w[3]);
    uint32_t l0_63 = awzeal_lop3_b32<0x32u>(x.w[4], x.w[11], x.w[5]);
    /* Layer 1: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l1_0 = awzeal_lop3_b32<0xBAu>(l0_0, l0_48, l0_19);
    uint32_t l1_1 = awzeal_lop3_b32<0x75u>(l0_1, l0_16, l0_2);
    uint32_t l1_2 = awzeal_lop3_b32<0x5Bu>(l0_2, l0_60, l0_49);
    uint32_t l1_3 = awzeal_lop3_b32<0xFCu>(l0_3, l0_24, l0_16);
    uint32_t l1_4 = awzeal_lop3_b32<0xFEu>(l0_4, l0_18, l0_17);
    uint32_t l1_5 = awzeal_lop3_b32<0x80u>(l0_5, l0_27, l0_28);
    uint32_t l1_6 = awzeal_lop3_b32<0xE2u>(l0_6, l0_1, l0_46);
    uint32_t l1_7 = awzeal_lop3_b32<0xA0u>(l0_7, l0_56, l0_42);
    uint32_t l1_8 = awzeal_lop3_b32<0xD0u>(l0_8, l0_25, l0_3);
    uint32_t l1_9 = awzeal_lop3_b32<0x7Fu>(l0_9, l0_17, l0_38);
    uint32_t l1_10 = awzeal_lop3_b32<0xCFu>(l0_10, l0_38, l0_40);
    uint32_t l1_11 = awzeal_lop3_b32<0xA8u>(l0_11, l0_47, l0_60);
    uint32_t l1_12 = awzeal_lop3_b32<0x32u>(l0_12, l0_54, l0_47);
    uint32_t l1_13 = awzeal_lop3_b32<0x40u>(l0_13, l0_5, l0_30);
    uint32_t l1_14 = awzeal_lop3_b32<0xCDu>(l0_14, l0_43, l0_57);
    uint32_t l1_15 = awzeal_lop3_b32<0xF3u>(l0_15, l0_49, l0_13);
    uint32_t l1_16 = awzeal_lop3_b32<0x7Fu>(l0_16, l0_20, l0_31);
    uint32_t l1_17 = awzeal_lop3_b32<0x8Au>(l0_17, l0_41, l0_7);
    uint32_t l1_18 = awzeal_lop3_b32<0xC7u>(l0_18, l0_9, l0_56);
    uint32_t l1_19 = awzeal_lop3_b32<0xCFu>(l0_19, l0_13, l0_59);
    uint32_t l1_20 = awzeal_lop3_b32<0x13u>(l0_20, l0_46, l0_11);
    uint32_t l1_21 = awzeal_lop3_b32<0xFBu>(l0_21, l0_53, l0_58);
    uint32_t l1_22 = awzeal_lop3_b32<0xB9u>(l0_22, l0_51, l0_0);
    uint32_t l1_23 = awzeal_lop3_b32<0xD0u>(l0_23, l0_57, l0_41);
    uint32_t l1_24 = awzeal_lop3_b32<0xFAu>(l0_24, l0_33, l0_50);
    uint32_t l1_25 = awzeal_lop3_b32<0xDFu>(l0_25, l0_12, l0_23);
    uint32_t l1_26 = awzeal_lop3_b32<0x80u>(l0_26, l0_39, l0_40);
    uint32_t l1_27 = awzeal_lop3_b32<0x48u>(l0_27, l0_2, l0_10);
    uint32_t l1_28 = awzeal_lop3_b32<0x5Du>(l0_28, l0_29, l0_30);
    uint32_t l1_29 = awzeal_lop3_b32<0x7Fu>(l0_29, l0_50, l0_33);
    uint32_t l1_30 = awzeal_lop3_b32<0x54u>(l0_30, l0_8, l0_48);
    uint32_t l1_31 = awzeal_lop3_b32<0xAEu>(l0_31, l0_32, l0_51);
    uint32_t l1_32 = awzeal_lop3_b32<0x21u>(l0_32, l0_61, l0_18);
    uint32_t l1_33 = awzeal_lop3_b32<0x08u>(l0_33, l0_36, l0_22);
    uint32_t l1_34 = awzeal_lop3_b32<0x1Du>(l0_34, l0_59, l0_9);
    uint32_t l1_35 = awzeal_lop3_b32<0xA5u>(l0_35, l0_32, l0_15);
    uint32_t l1_36 = awzeal_lop3_b32<0x5Bu>(l0_36, l0_37, l0_32);
    uint32_t l1_37 = awzeal_lop3_b32<0x8Cu>(l0_37, l0_40, l0_62);
    uint32_t l1_38 = awzeal_lop3_b32<0xCBu>(l0_38, l0_22, l0_25);
    uint32_t l1_39 = awzeal_lop3_b32<0xDEu>(l0_39, l0_23, l0_6);
    uint32_t l1_40 = awzeal_lop3_b32<0xF7u>(l0_40, l0_19, l0_26);
    uint32_t l1_41 = awzeal_lop3_b32<0x17u>(l0_41, l0_34, l0_63);
    uint32_t l1_42 = awzeal_lop3_b32<0x51u>(l0_42, l0_4, l0_5);
    uint32_t l1_43 = awzeal_lop3_b32<0x75u>(l0_43, l0_29, l0_20);
    uint32_t l1_44 = awzeal_lop3_b32<0x7Fu>(l0_44, l0_3, l0_55);
    uint32_t l1_45 = awzeal_lop3_b32<0x0Du>(l0_45, l0_30, l0_54);
    uint32_t l1_46 = awzeal_lop3_b32<0xFBu>(l0_46, l0_44, l0_34);
    uint32_t l1_47 = awzeal_lop3_b32<0x3Bu>(l0_47, l0_0, l0_27);
    uint32_t l1_48 = awzeal_lop3_b32<0x72u>(l0_48, l0_14, l0_36);
    uint32_t l1_49 = awzeal_lop3_b32<0x7Du>(l0_49, l0_11, l0_5);
    uint32_t l1_50 = awzeal_lop3_b32<0x0Au>(l0_50, l0_42, l0_43);
    uint32_t l1_51 = awzeal_lop3_b32<0xD5u>(l0_51, l0_26, l0_2);
    uint32_t l1_52 = awzeal_lop3_b32<0xC1u>(l0_52, l0_6, l0_35);
    uint32_t l1_53 = awzeal_lop3_b32<0xBAu>(l0_53, l0_21, l0_54);
    uint32_t l1_54 = awzeal_lop3_b32<0x44u>(l0_54, l0_62, l0_14);
    uint32_t l1_55 = awzeal_lop3_b32<0xBBu>(l0_55, l0_7, l0_8);
    uint32_t l1_56 = awzeal_lop3_b32<0x8Eu>(l0_56, l0_10, l0_45);
    uint32_t l1_57 = awzeal_lop3_b32<0xEBu>(l0_57, l0_45, l0_52);
    uint32_t l1_58 = awzeal_lop3_b32<0xDFu>(l0_58, l0_63, l0_44);
    uint32_t l1_59 = awzeal_lop3_b32<0x10u>(l0_59, l0_35, l0_21);
    uint32_t l1_60 = awzeal_lop3_b32<0xA0u>(l0_60, l0_52, l0_24);
    uint32_t l1_61 = awzeal_lop3_b32<0x7Fu>(l0_61, l0_15, l0_62);
    uint32_t l1_62 = awzeal_lop3_b32<0xE0u>(l0_62, l0_58, l0_37);
    uint32_t l1_63 = awzeal_lop3_b32<0x04u>(l0_63, l0_55, l0_12);
    /* Layer 2: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l2_0 = awzeal_lop3_b32<0x80u>(l1_0, l1_54, l1_7);
    uint32_t l2_1 = awzeal_lop3_b32<0x38u>(l1_1, l1_25, l1_56);
    uint32_t l2_2 = awzeal_lop3_b32<0xFEu>(l1_2, l1_15, l1_0);
    uint32_t l2_3 = awzeal_lop3_b32<0xCDu>(l1_3, l1_22, l1_52);
    uint32_t l2_4 = awzeal_lop3_b32<0xA2u>(l1_4, l1_48, l1_62);
    uint32_t l2_5 = awzeal_lop3_b32<0x80u>(l1_5, l1_20, l1_12);
    uint32_t l2_6 = awzeal_lop3_b32<0x9Fu>(l1_6, l1_63, l1_17);
    uint32_t l2_7 = awzeal_lop3_b32<0x0Eu>(l1_7, l1_52, l1_2);
    uint32_t l2_8 = awzeal_lop3_b32<0xA8u>(l1_8, l1_17, l1_1);
    uint32_t l2_9 = awzeal_lop3_b32<0xD5u>(l1_9, l1_50, l1_47);
    uint32_t l2_10 = awzeal_lop3_b32<0x5Du>(l1_10, l1_39, l1_22);
    uint32_t l2_11 = awzeal_lop3_b32<0x3Fu>(l1_11, l1_27, l1_53);
    uint32_t l2_12 = awzeal_lop3_b32<0xCDu>(l1_12, l1_61, l1_11);
    uint32_t l2_13 = awzeal_lop3_b32<0xBFu>(l1_13, l1_7, l1_57);
    uint32_t l2_14 = awzeal_lop3_b32<0xEFu>(l1_14, l1_44, l1_63);
    uint32_t l2_15 = awzeal_lop3_b32<0xFAu>(l1_15, l1_13, l1_16);
    uint32_t l2_16 = awzeal_lop3_b32<0xE8u>(l1_16, l1_43, l1_8);
    uint32_t l2_17 = awzeal_lop3_b32<0xFDu>(l1_17, l1_62, l1_34);
    uint32_t l2_18 = awzeal_lop3_b32<0xC8u>(l1_18, l1_0, l1_19);
    uint32_t l2_19 = awzeal_lop3_b32<0x06u>(l1_19, l1_60, l1_24);
    uint32_t l2_20 = awzeal_lop3_b32<0x2Au>(l1_20, l1_34, l1_14);
    uint32_t l2_21 = awzeal_lop3_b32<0x84u>(l1_21, l1_5, l1_27);
    uint32_t l2_22 = awzeal_lop3_b32<0x8Cu>(l1_22, l1_51, l1_5);
    uint32_t l2_23 = awzeal_lop3_b32<0x02u>(l1_23, l1_9, l1_25);
    uint32_t l2_24 = awzeal_lop3_b32<0x4Cu>(l1_24, l1_30, l1_60);
    uint32_t l2_25 = awzeal_lop3_b32<0xF6u>(l1_25, l1_40, l1_20);
    uint32_t l2_26 = awzeal_lop3_b32<0x2Au>(l1_26, l1_3, l1_13);
    uint32_t l2_27 = awzeal_lop3_b32<0x4Cu>(l1_27, l1_47, l1_44);
    uint32_t l2_28 = awzeal_lop3_b32<0x04u>(l1_28, l1_33, l1_40);
    uint32_t l2_29 = awzeal_lop3_b32<0xB2u>(l1_29, l1_56, l1_43);
    uint32_t l2_30 = awzeal_lop3_b32<0x3Bu>(l1_30, l1_26, l1_38);
    uint32_t l2_31 = awzeal_lop3_b32<0xB0u>(l1_31, l1_12, l1_32);
    uint32_t l2_32 = awzeal_lop3_b32<0xD8u>(l1_32, l1_45, l1_49);
    uint32_t l2_33 = awzeal_lop3_b32<0x63u>(l1_33, l1_28, l1_34);
    uint32_t l2_34 = awzeal_lop3_b32<0xCAu>(l1_34, l1_6, l1_28);
    uint32_t l2_35 = awzeal_lop3_b32<0xF4u>(l1_35, l1_36, l1_19);
    uint32_t l2_36 = awzeal_lop3_b32<0x57u>(l1_36, l1_38, l1_23);
    uint32_t l2_37 = awzeal_lop3_b32<0x40u>(l1_37, l1_35, l1_36);
    uint32_t l2_38 = awzeal_lop3_b32<0x42u>(l1_38, l1_4, l1_10);
    uint32_t l2_39 = awzeal_lop3_b32<0xD5u>(l1_39, l1_16, l1_42);
    uint32_t l2_40 = awzeal_lop3_b32<0x57u>(l1_40, l1_42, l1_3);
    uint32_t l2_41 = awzeal_lop3_b32<0x71u>(l1_41, l1_58, l1_4);
    uint32_t l2_42 = awzeal_lop3_b32<0xDFu>(l1_42, l1_11, l1_55);
    uint32_t l2_43 = awzeal_lop3_b32<0x37u>(l1_43, l1_8, l1_50);
    uint32_t l2_44 = awzeal_lop3_b32<0x0Du>(l1_44, l1_18, l1_61);
    uint32_t l2_45 = awzeal_lop3_b32<0xF3u>(l1_45, l1_49, l1_37);
    uint32_t l2_46 = awzeal_lop3_b32<0xF2u>(l1_46, l1_59, l1_9);
    uint32_t l2_47 = awzeal_lop3_b32<0xB1u>(l1_47, l1_57, l1_54);
    uint32_t l2_48 = awzeal_lop3_b32<0x10u>(l1_48, l1_19, l1_39);
    uint32_t l2_49 = awzeal_lop3_b32<0x02u>(l1_49, l1_46, l1_30);
    uint32_t l2_50 = awzeal_lop3_b32<0x68u>(l1_50, l1_2, l1_6);
    uint32_t l2_51 = awzeal_lop3_b32<0xFEu>(l1_51, l1_23, l1_32);
    uint32_t l2_52 = awzeal_lop3_b32<0x05u>(l1_52, l1_14, l1_58);
    uint32_t l2_53 = awzeal_lop3_b32<0xD3u>(l1_53, l1_10, l1_59);
    uint32_t l2_54 = awzeal_lop3_b32<0xFDu>(l1_54, l1_29, l1_45);
    uint32_t l2_55 = awzeal_lop3_b32<0xFDu>(l1_55, l1_24, l1_41);
    uint32_t l2_56 = awzeal_lop3_b32<0x2Au>(l1_56, l1_41, l1_35);
    uint32_t l2_57 = awzeal_lop3_b32<0x80u>(l1_57, l1_37, l1_48);
    uint32_t l2_58 = awzeal_lop3_b32<0x9Fu>(l1_58, l1_32, l1_26);
    uint32_t l2_59 = awzeal_lop3_b32<0x11u>(l1_59, l1_21, l1_46);
    uint32_t l2_60 = awzeal_lop3_b32<0x18u>(l1_60, l1_55, l1_51);
    uint32_t l2_61 = awzeal_lop3_b32<0x15u>(l1_61, l1_1, l1_29);
    uint32_t l2_62 = awzeal_lop3_b32<0x01u>(l1_62, l1_53, l1_21);
    uint32_t l2_63 = awzeal_lop3_b32<0x62u>(l1_63, l1_31, l1_16);
    /* Layer 3: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l3_0 = awzeal_lop3_b32<0x6Bu>(l2_0, l2_62, l2_30);
    uint32_t l3_1 = awzeal_lop3_b32<0xFEu>(l2_1, l2_21, l2_22);
    uint32_t l3_2 = awzeal_lop3_b32<0x1Fu>(l2_2, l2_39, l2_17);
    uint32_t l3_3 = awzeal_lop3_b32<0xC6u>(l2_3, l2_15, l2_59);
    uint32_t l3_4 = awzeal_lop3_b32<0x4Eu>(l2_4, l2_59, l2_36);
    uint32_t l3_5 = awzeal_lop3_b32<0x93u>(l2_5, l2_46, l2_20);
    uint32_t l3_6 = awzeal_lop3_b32<0x35u>(l2_6, l2_48, l2_61);
    uint32_t l3_7 = awzeal_lop3_b32<0x4Du>(l2_7, l2_63, l2_52);
    uint32_t l3_8 = awzeal_lop3_b32<0xA2u>(l2_8, l2_57, l2_63);
    uint32_t l3_9 = awzeal_lop3_b32<0x65u>(l2_9, l2_13, l2_15);
    uint32_t l3_10 = awzeal_lop3_b32<0x30u>(l2_10, l2_47, l2_54);
    uint32_t l3_11 = awzeal_lop3_b32<0xCAu>(l2_11, l2_29, l2_32);
    uint32_t l3_12 = awzeal_lop3_b32<0x8Bu>(l2_12, l2_36, l2_56);
    uint32_t l3_13 = awzeal_lop3_b32<0xAFu>(l2_13, l2_45, l2_29);
    uint32_t l3_14 = awzeal_lop3_b32<0xB2u>(l2_14, l2_12, l2_18);
    uint32_t l3_15 = awzeal_lop3_b32<0x8Bu>(l2_15, l2_38, l2_62);
    uint32_t l3_16 = awzeal_lop3_b32<0xDCu>(l2_16, l2_41, l2_53);
    uint32_t l3_17 = awzeal_lop3_b32<0xFEu>(l2_17, l2_18, l2_42);
    uint32_t l3_18 = awzeal_lop3_b32<0x74u>(l2_18, l2_7, l2_45);
    uint32_t l3_19 = awzeal_lop3_b32<0x1Du>(l2_19, l2_49, l2_3);
    uint32_t l3_20 = awzeal_lop3_b32<0x70u>(l2_20, l2_8, l2_38);
    uint32_t l3_21 = awzeal_lop3_b32<0x71u>(l2_21, l2_26, l2_33);
    uint32_t l3_22 = awzeal_lop3_b32<0xCEu>(l2_22, l2_2, l2_60);
    uint32_t l3_23 = awzeal_lop3_b32<0x39u>(l2_23, l2_0, l2_31);
    uint32_t l3_24 = awzeal_lop3_b32<0xCDu>(l2_24, l2_16, l2_6);
    uint32_t l3_25 = awzeal_lop3_b32<0xA9u>(l2_25, l2_30, l2_19);
    uint32_t l3_26 = awzeal_lop3_b32<0x1Du>(l2_26, l2_20, l2_39);
    uint32_t l3_27 = awzeal_lop3_b32<0xB2u>(l2_27, l2_42, l2_23);
    uint32_t l3_28 = awzeal_lop3_b32<0x8Eu>(l2_28, l2_14, l2_51);
    uint32_t l3_29 = awzeal_lop3_b32<0x87u>(l2_29, l2_27, l2_28);
    uint32_t l3_30 = awzeal_lop3_b32<0xB8u>(l2_30, l2_31, l2_44);
    uint32_t l3_31 = awzeal_lop3_b32<0x3Au>(l2_31, l2_56, l2_58);
    uint32_t l3_32 = awzeal_lop3_b32<0x32u>(l2_32, l2_11, l2_50);
    uint32_t l3_33 = awzeal_lop3_b32<0xB3u>(l2_33, l2_52, l2_37);
    uint32_t l3_34 = awzeal_lop3_b32<0x5Cu>(l2_34, l2_1, l2_13);
    uint32_t l3_35 = awzeal_lop3_b32<0xDFu>(l2_35, l2_9, l2_10);
    uint32_t l3_36 = awzeal_lop3_b32<0xFBu>(l2_36, l2_33, l2_16);
    uint32_t l3_37 = awzeal_lop3_b32<0xC3u>(l2_37, l2_28, l2_47);
    uint32_t l3_38 = awzeal_lop3_b32<0xD4u>(l2_38, l2_5, l2_46);
    uint32_t l3_39 = awzeal_lop3_b32<0x17u>(l2_39, l2_35, l2_7);
    uint32_t l3_40 = awzeal_lop3_b32<0x02u>(l2_40, l2_60, l2_35);
    uint32_t l3_41 = awzeal_lop3_b32<0x4Du>(l2_41, l2_18, l2_49);
    uint32_t l3_42 = awzeal_lop3_b32<0xDDu>(l2_42, l2_50, l2_43);
    uint32_t l3_43 = awzeal_lop3_b32<0xCAu>(l2_43, l2_54, l2_25);
    uint32_t l3_44 = awzeal_lop3_b32<0x04u>(l2_44, l2_23, l2_22);
    uint32_t l3_45 = awzeal_lop3_b32<0xFAu>(l2_45, l2_53, l2_24);
    uint32_t l3_46 = awzeal_lop3_b32<0xFBu>(l2_46, l2_43, l2_4);
    uint32_t l3_47 = awzeal_lop3_b32<0xF7u>(l2_47, l2_55, l2_41);
    uint32_t l3_48 = awzeal_lop3_b32<0x4Fu>(l2_48, l2_58, l2_55);
    uint32_t l3_49 = awzeal_lop3_b32<0x71u>(l2_49, l2_51, l2_2);
    uint32_t l3_50 = awzeal_lop3_b32<0x17u>(l2_50, l2_10, l2_40);
    uint32_t l3_51 = awzeal_lop3_b32<0x71u>(l2_51, l2_61, l2_48);
    uint32_t l3_52 = awzeal_lop3_b32<0x4Du>(l2_52, l2_34, l2_26);
    uint32_t l3_53 = awzeal_lop3_b32<0x47u>(l2_53, l2_3, l2_8);
    uint32_t l3_54 = awzeal_lop3_b32<0xE2u>(l2_54, l2_22, l2_9);
    uint32_t l3_55 = awzeal_lop3_b32<0xD8u>(l2_55, l2_25, l2_1);
    uint32_t l3_56 = awzeal_lop3_b32<0x8Eu>(l2_56, l2_6, l2_12);
    uint32_t l3_57 = awzeal_lop3_b32<0xD8u>(l2_57, l2_19, l2_28);
    uint32_t l3_58 = awzeal_lop3_b32<0x5Fu>(l2_58, l2_40, l2_57);
    uint32_t l3_59 = awzeal_lop3_b32<0x20u>(l2_59, l2_37, l2_0);
    uint32_t l3_60 = awzeal_lop3_b32<0x1Bu>(l2_60, l2_44, l2_14);
    uint32_t l3_61 = awzeal_lop3_b32<0x15u>(l2_61, l2_4, l2_34);
    uint32_t l3_62 = awzeal_lop3_b32<0xA3u>(l2_62, l2_24, l2_11);
    uint32_t l3_63 = awzeal_lop3_b32<0xB2u>(l2_63, l2_32, l2_5);
    /* Layer 4: compiled LOP3.B32 gates (0 bytes VRAM) */
    uint32_t l4_0 = awzeal_lop3_b32<0xD1u>(l3_39, l3_1, l3_30);
    uint32_t l4_1 = awzeal_lop3_b32<0x53u>(l3_18, l3_37, l3_62);
    uint32_t l4_2 = awzeal_lop3_b32<0x74u>(l3_5, l3_34, l3_51);
    uint32_t l4_3 = awzeal_lop3_b32<0x4Eu>(l3_35, l3_44, l3_23);
    uint32_t l4_4 = awzeal_lop3_b32<0x8Eu>(l3_55, l3_9, l3_15);
    uint32_t l4_5 = awzeal_lop3_b32<0x71u>(l3_32, l3_22, l3_41);
    uint32_t l4_6 = awzeal_lop3_b32<0x4Eu>(l3_36, l3_15, l3_12);
    uint32_t l4_7 = awzeal_lop3_b32<0x3Cu>(l3_43, l3_3, l3_14);
    uint32_t l4_8 = awzeal_lop3_b32<0x47u>(l3_7, l3_21, l3_13);
    uint32_t l4_9 = awzeal_lop3_b32<0x2Du>(l3_51, l3_58, l3_55);
    uint32_t l4_10 = awzeal_lop3_b32<0x53u>(l3_30, l3_17, l3_24);
    uint32_t l4_11 = awzeal_lop3_b32<0x65u>(l3_57, l3_11, l3_22);
    uint32_t l4_12 = awzeal_lop3_b32<0x8Bu>(l3_42, l3_14, l3_34);
    uint32_t l4_13 = awzeal_lop3_b32<0xA5u>(l3_49, l3_24, l3_33);
    uint32_t l4_14 = awzeal_lop3_b32<0xC3u>(l3_13, l3_38, l3_4);
    uint32_t l4_15 = awzeal_lop3_b32<0xA5u>(l3_47, l3_10, l3_9);
    uint32_t l4_16 = awzeal_lop3_b32<0x5Cu>(l3_61, l3_60, l3_62);
    uint32_t l4_17 = awzeal_lop3_b32<0xB1u>(l3_63, l3_33, l3_36);
    uint32_t l4_18 = awzeal_lop3_b32<0x8Bu>(l3_19, l3_31, l3_8);
    uint32_t l4_19 = awzeal_lop3_b32<0x5Au>(l3_53, l3_28, l3_20);
    uint32_t l4_20 = awzeal_lop3_b32<0xA5u>(l3_52, l3_23, l3_21);
    uint32_t l4_21 = awzeal_lop3_b32<0xA6u>(l3_12, l3_29, l3_53);
    uint32_t l4_22 = awzeal_lop3_b32<0xA5u>(l3_20, l3_56, l3_10);
    uint32_t l4_23 = awzeal_lop3_b32<0x66u>(l3_26, l3_16, l3_0);
    uint32_t l4_24 = awzeal_lop3_b32<0xD8u>(l3_41, l3_54, l3_60);
    uint32_t l4_25 = awzeal_lop3_b32<0x4Du>(l3_40, l3_45, l3_38);
    uint32_t l4_26 = awzeal_lop3_b32<0x17u>(l3_25, l3_50, l3_57);
    uint32_t l4_27 = awzeal_lop3_b32<0x66u>(l3_62, l3_4, l3_43);
    uint32_t l4_28 = awzeal_lop3_b32<0xC3u>(l3_27, l3_59, l3_50);
    uint32_t l4_29 = awzeal_lop3_b32<0xA6u>(l3_48, l3_46, l3_3);
    uint32_t l4_30 = awzeal_lop3_b32<0x3Cu>(l3_2, l3_6, l3_39);
    uint32_t l4_31 = awzeal_lop3_b32<0x65u>(l3_8, l3_0, l3_29);
    uint32_t c0_s1 = awzeal_lop3_b32<0x96u>(l4_0, l4_1, l4_2);
    uint32_t c0_c1 = awzeal_lop3_b32<0xE8u>(l4_0, l4_1, l4_2);
    uint32_t c0_s2 = awzeal_lop3_b32<0x96u>(l4_3, l4_4, l4_5);
    uint32_t c0_c2 = awzeal_lop3_b32<0xE8u>(l4_3, l4_4, l4_5);
    uint32_t c0_s3 = awzeal_lop3_b32<0x96u>(c0_s1, c0_s2, l4_6);
    uint32_t c0_c3 = awzeal_lop3_b32<0xE8u>(c0_s1, c0_s2, l4_6);
    uint32_t s0_0 = c0_s3 ^ l4_7;
    uint32_t c0_c4 = c0_s3 & l4_7;
    uint32_t c0_t1 = awzeal_lop3_b32<0x96u>(c0_c1, c0_c2, c0_c3);
    uint32_t c0_d1 = awzeal_lop3_b32<0xE8u>(c0_c1, c0_c2, c0_c3);
    uint32_t s0_1 = c0_t1 ^ c0_c4;
    uint32_t c0_d2 = c0_t1 & c0_c4;
    uint32_t s0_2 = c0_d1 ^ c0_d2;
    uint32_t s0_3 = c0_d1 & c0_d2;
    uint32_t c1_s1 = awzeal_lop3_b32<0x96u>(l4_8, l4_9, l4_10);
    uint32_t c1_c1 = awzeal_lop3_b32<0xE8u>(l4_8, l4_9, l4_10);
    uint32_t c1_s2 = awzeal_lop3_b32<0x96u>(l4_11, l4_12, l4_13);
    uint32_t c1_c2 = awzeal_lop3_b32<0xE8u>(l4_11, l4_12, l4_13);
    uint32_t c1_s3 = awzeal_lop3_b32<0x96u>(c1_s1, c1_s2, l4_14);
    uint32_t c1_c3 = awzeal_lop3_b32<0xE8u>(c1_s1, c1_s2, l4_14);
    uint32_t s1_0 = c1_s3 ^ l4_15;
    uint32_t c1_c4 = c1_s3 & l4_15;
    uint32_t c1_t1 = awzeal_lop3_b32<0x96u>(c1_c1, c1_c2, c1_c3);
    uint32_t c1_d1 = awzeal_lop3_b32<0xE8u>(c1_c1, c1_c2, c1_c3);
    uint32_t s1_1 = c1_t1 ^ c1_c4;
    uint32_t c1_d2 = c1_t1 & c1_c4;
    uint32_t s1_2 = c1_d1 ^ c1_d2;
    uint32_t s1_3 = c1_d1 & c1_d2;
    uint32_t c2_s1 = awzeal_lop3_b32<0x96u>(l4_16, l4_17, l4_18);
    uint32_t c2_c1 = awzeal_lop3_b32<0xE8u>(l4_16, l4_17, l4_18);
    uint32_t c2_s2 = awzeal_lop3_b32<0x96u>(l4_19, l4_20, l4_21);
    uint32_t c2_c2 = awzeal_lop3_b32<0xE8u>(l4_19, l4_20, l4_21);
    uint32_t c2_s3 = awzeal_lop3_b32<0x96u>(c2_s1, c2_s2, l4_22);
    uint32_t c2_c3 = awzeal_lop3_b32<0xE8u>(c2_s1, c2_s2, l4_22);
    uint32_t s2_0 = c2_s3 ^ l4_23;
    uint32_t c2_c4 = c2_s3 & l4_23;
    uint32_t c2_t1 = awzeal_lop3_b32<0x96u>(c2_c1, c2_c2, c2_c3);
    uint32_t c2_d1 = awzeal_lop3_b32<0xE8u>(c2_c1, c2_c2, c2_c3);
    uint32_t s2_1 = c2_t1 ^ c2_c4;
    uint32_t c2_d2 = c2_t1 & c2_c4;
    uint32_t s2_2 = c2_d1 ^ c2_d2;
    uint32_t s2_3 = c2_d1 & c2_d2;
    uint32_t c3_s1 = awzeal_lop3_b32<0x96u>(l4_24, l4_25, l4_26);
    uint32_t c3_c1 = awzeal_lop3_b32<0xE8u>(l4_24, l4_25, l4_26);
    uint32_t c3_s2 = awzeal_lop3_b32<0x96u>(l4_27, l4_28, l4_29);
    uint32_t c3_c2 = awzeal_lop3_b32<0xE8u>(l4_27, l4_28, l4_29);
    uint32_t c3_s3 = awzeal_lop3_b32<0x96u>(c3_s1, c3_s2, l4_30);
    uint32_t c3_c3 = awzeal_lop3_b32<0xE8u>(c3_s1, c3_s2, l4_30);
    uint32_t s3_0 = c3_s3 ^ l4_31;
    uint32_t c3_c4 = c3_s3 & l4_31;
    uint32_t c3_t1 = awzeal_lop3_b32<0x96u>(c3_c1, c3_c2, c3_c3);
    uint32_t c3_d1 = awzeal_lop3_b32<0xE8u>(c3_c1, c3_c2, c3_c3);
    uint32_t s3_1 = c3_t1 ^ c3_c4;
    uint32_t c3_d2 = c3_t1 & c3_c4;
    uint32_t s3_2 = c3_d1 ^ c3_d2;
    uint32_t s3_3 = c3_d1 & c3_d2;
    uint32_t gt01_bw = (~s0_0) & s1_0;
    gt01_bw = awzeal_lop3_b32<0x8Eu>(s0_1, s1_1, gt01_bw);
    gt01_bw = awzeal_lop3_b32<0x8Eu>(s0_2, s1_2, gt01_bw);
    gt01_bw = awzeal_lop3_b32<0x8Eu>(s0_3, s1_3, gt01_bw);
    uint32_t w01 = gt01_bw;
    uint32_t m01_0 = awzeal_lop3_b32<0xCAu>(w01, s1_0, s0_0);
    uint32_t m01_1 = awzeal_lop3_b32<0xCAu>(w01, s1_1, s0_1);
    uint32_t m01_2 = awzeal_lop3_b32<0xCAu>(w01, s1_2, s0_2);
    uint32_t m01_3 = awzeal_lop3_b32<0xCAu>(w01, s1_3, s0_3);
    uint32_t gt23_bw = (~s2_0) & s3_0;
    gt23_bw = awzeal_lop3_b32<0x8Eu>(s2_1, s3_1, gt23_bw);
    gt23_bw = awzeal_lop3_b32<0x8Eu>(s2_2, s3_2, gt23_bw);
    gt23_bw = awzeal_lop3_b32<0x8Eu>(s2_3, s3_3, gt23_bw);
    uint32_t w23 = gt23_bw;
    uint32_t m23_0 = awzeal_lop3_b32<0xCAu>(w23, s3_0, s2_0);
    uint32_t m23_1 = awzeal_lop3_b32<0xCAu>(w23, s3_1, s2_1);
    uint32_t m23_2 = awzeal_lop3_b32<0xCAu>(w23, s3_2, s2_2);
    uint32_t m23_3 = awzeal_lop3_b32<0xCAu>(w23, s3_3, s2_3);
    uint32_t gtf_bw = (~m01_0) & m23_0;
    gtf_bw = awzeal_lop3_b32<0x8Eu>(m01_1, m23_1, gtf_bw);
    gtf_bw = awzeal_lop3_b32<0x8Eu>(m01_2, m23_2, gtf_bw);
    gtf_bw = awzeal_lop3_b32<0x8Eu>(m01_3, m23_3, gtf_bw);
    uint32_t cls_hi = gtf_bw;
    uint32_t cls_lo = awzeal_lop3_b32<0xCAu>(cls_hi, w23, w01);
    AwzealLop3QuadOut out;
    out.cls_lo = cls_lo;
    out.cls_hi = cls_hi;
    out.s[0][0] = s0_0;
    out.s[0][1] = s0_1;
    out.s[0][2] = s0_2;
    out.s[0][3] = s0_3;
    out.s[1][0] = s1_0;
    out.s[1][1] = s1_1;
    out.s[1][2] = s1_2;
    out.s[1][3] = s1_3;
    out.s[2][0] = s2_0;
    out.s[2][1] = s2_1;
    out.s[2][2] = s2_2;
    out.s[2][3] = s2_3;
    out.s[3][0] = s3_0;
    out.s[3][1] = s3_1;
    out.s[3][2] = s3_2;
    out.s[3][3] = s3_3;
    return out;
}

extern "C" __device__ __noinline__ AwzealLop3QuadOut awzeal_lop3_microsec_eval_body(AwzealLop3Input16 x) {
    return awzeal_lop3_microsec_eval_inline(x);
}

__global__ void awzeal_lop3_microsec_eval_kernel(
    const AwzealLop3Input16 * __restrict__ d_in,
    AwzealLop3QuadOut * __restrict__ d_out,
    uint32_t n_tiles
) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < n_tiles) {
        d_out[tid] = awzeal_lop3_microsec_eval_inline(d_in[tid]);
    }
}

/* Register-passed gate body kernel: 0 LDG loads total in SASS */
__global__ void awzeal_lop3_microsec_reg_kernel(
    AwzealLop3Input16 x,
    AwzealLop3QuadOut * __restrict__ d_out
) {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        d_out[0] = awzeal_lop3_microsec_eval_inline(x);
    }
}
