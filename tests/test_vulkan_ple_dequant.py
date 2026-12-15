#!/usr/bin/env python3
"""Bit-exact ctypes unit test for all 7 PLE dtypes in build/libawzeal_qwen4_vulkan.so.

Verifies 0.00000000 max absolute error against exact IEEE-754 reference dequantization
for Q5_0 (6), Q5_1 (7), Q8_0 (8), IQ4_NL (20), BF16 (30), F16 (1), and F32 (0),
matching the CUDA awzeal_qwen4_v2.cu ABI and bit-exactness standard.
"""
from __future__ import annotations

import ctypes
import math
import random
import struct
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
VK_LIB_PATH = REPO_ROOT / "build" / "libawzeal_qwen4_vulkan.so"

PLE_HEADS = 16
PLE_HDIM = 128
PLE_DIM = PLE_HEADS * PLE_HDIM

IQ4_NL_LUT = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)

ALL_PLE_DTYPES = [
    (0, "F32", 512),
    (1, "F16", 256),
    (6, "Q5_0", 88),
    (7, "Q5_1", 96),
    (8, "Q8_0", 136),
    (20, "IQ4_NL", 72),
    (30, "BF16", 256),
]


def _fp16_to_f32(h: int) -> float:
    return struct.unpack("<e", struct.pack("<H", h & 0xFFFF))[0]


def _f32_round(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def _f32_to_fp16_bits(x: float) -> int:
    return struct.unpack("<H", struct.pack("<e", x))[0]


def _load_vk_lib() -> ctypes.CDLL:
    if not VK_LIB_PATH.is_file():
        pytest.skip(f"{VK_LIB_PATH} not built; run `make vulkan-moe`")
    lib = ctypes.CDLL(str(VK_LIB_PATH))
    lib.q4_set_ple_type.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.q4_set_ple_type.restype = ctypes.c_int
    lib.q4_get_ple_type.argtypes = [ctypes.c_void_p]
    lib.q4_get_ple_type.restype = ctypes.c_int
    lib.q4_ple_row_bytes.argtypes = [ctypes.c_int]
    lib.q4_ple_row_bytes.restype = ctypes.c_size_t
    lib.q4_dequant_ple_test.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.q4_dequant_ple_test.restype = ctypes.c_int
    lib.awzeal_vk_ple_gather_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_vk_ple_gather_batch.restype = ctypes.c_int
    return lib


def _ref_dequant_row(ple_type: int, raw: bytes) -> list[float]:
    out = [0.0] * PLE_HDIM
    if ple_type == 30:  # BF16
        for i in range(PLE_HDIM):
            (bf,) = struct.unpack_from("<H", raw, i * 2)
            out[i] = struct.unpack("<f", struct.pack("<I", bf << 16))[0]
    elif ple_type == 1:  # F16
        for i in range(PLE_HDIM):
            (fp,) = struct.unpack_from("<H", raw, i * 2)
            out[i] = _fp16_to_f32(fp)
    elif ple_type == 0:  # F32
        out = list(struct.unpack(f"<{PLE_HDIM}f", raw))
    elif ple_type == 8:  # Q8_0 (4 x 34 B)
        for bi in range(4):
            off = bi * 34
            (d_bits,) = struct.unpack_from("<H", raw, off)
            d = _fp16_to_f32(d_bits)
            qs = struct.unpack_from("<32b", raw, off + 2)
            for j in range(32):
                out[bi * 32 + j] = _f32_round(float(qs[j]) * d)
    elif ple_type == 6:  # Q5_0 (4 x 22 B)
        for bi in range(4):
            off = bi * 22
            d_bits, qh = struct.unpack_from("<HI", raw, off)
            d = _fp16_to_f32(d_bits)
            qs = raw[off + 6 : off + 22]
            for j in range(16):
                xh0 = ((qh >> (j + 0)) << 4) & 0x10
                xh1 = (qh >> (j + 12)) & 0x10
                x0 = ((qs[j] & 0x0F) | xh0) - 16
                x1 = ((qs[j] >> 4) | xh1) - 16
                out[bi * 32 + j + 0] = _f32_round(float(x0) * d)
                out[bi * 32 + j + 16] = _f32_round(float(x1) * d)
    elif ple_type == 7:  # Q5_1 (4 x 24 B)
        for bi in range(4):
            off = bi * 24
            d_bits, m_bits, qh = struct.unpack_from("<HHI", raw, off)
            d = _fp16_to_f32(d_bits)
            m = _fp16_to_f32(m_bits)
            qs = raw[off + 8 : off + 24]
            for j in range(16):
                xh0 = ((qh >> (j + 0)) << 4) & 0x10
                xh1 = (qh >> (j + 12)) & 0x10
                x0 = (qs[j] & 0x0F) | xh0
                x1 = (qs[j] >> 4) | xh1
                out[bi * 32 + j + 0] = _f32_round(_f32_round(float(x0) * d) + m)
                out[bi * 32 + j + 16] = _f32_round(_f32_round(float(x1) * d) + m)
    elif ple_type == 20:  # IQ4_NL (4 x 18 B)
        for bi in range(4):
            off = bi * 18
            (d_bits,) = struct.unpack_from("<H", raw, off)
            d = _fp16_to_f32(d_bits)
            qs = raw[off + 2 : off + 18]
            for j in range(16):
                out[bi * 32 + j + 0] = _f32_round(float(IQ4_NL_LUT[qs[j] & 0x0F]) * d)
                out[bi * 32 + j + 16] = _f32_round(float(IQ4_NL_LUT[qs[j] >> 4]) * d)
    else:
        raise ValueError(ple_type)
    return out


def _make_random_table(ple_type: int, n_rows: int, seed: int) -> bytes:
    rng = random.Random(seed)
    buf = bytearray()
    for _ in range(n_rows):
        if ple_type == 0:  # F32
            vals = [rng.uniform(-4.0, 4.0) for _ in range(PLE_HDIM)]
            buf += struct.pack(f"<{PLE_HDIM}f", *vals)
        elif ple_type == 1:  # F16 (include normals + subnormal + negative zero)
            vals = [_f32_to_fp16_bits(rng.uniform(-4.0, 4.0)) for _ in range(PLE_HDIM)]
            vals[0] = 0x0001  # smallest positive FP16 subnormal
            vals[1] = 0x8000  # -0.0
            vals[2] = 0x03FF  # largest FP16 subnormal
            buf += struct.pack(f"<{PLE_HDIM}H", *vals)
        elif ple_type == 30:  # BF16
            vals = [
                (struct.unpack("<I", struct.pack("<f", rng.uniform(-4.0, 4.0)))[0] >> 16)
                for _ in range(PLE_HDIM)
            ]
            buf += struct.pack(f"<{PLE_HDIM}H", *vals)
        elif ple_type == 8:  # Q8_0
            for _ in range(4):
                d = _f32_to_fp16_bits(rng.uniform(0.01, 0.5))
                qs = [rng.randint(-128, 127) for _ in range(32)]
                buf += struct.pack("<H32b", d, *qs)
        elif ple_type == 6:  # Q5_0
            for _ in range(4):
                d = _f32_to_fp16_bits(rng.uniform(0.01, 0.5))
                qh = rng.getrandbits(32)
                qs = bytes(rng.getrandbits(8) for _ in range(16))
                buf += struct.pack("<HI", d, qh) + qs
        elif ple_type == 7:  # Q5_1
            for _ in range(4):
                d = _f32_to_fp16_bits(rng.uniform(0.01, 0.5))
                m = _f32_to_fp16_bits(rng.uniform(-1.0, 1.0))
                qh = rng.getrandbits(32)
                qs = bytes(rng.getrandbits(8) for _ in range(16))
                buf += struct.pack("<HHI", d, m, qh) + qs
        elif ple_type == 20:  # IQ4_NL
            for _ in range(4):
                d = _f32_to_fp16_bits(rng.uniform(0.01, 0.5))
                qs = bytes(rng.getrandbits(8) for _ in range(16))
                buf += struct.pack("<H", d) + qs
    return bytes(buf)


def test_ple_api_state_and_validation() -> None:
    lib = _load_vk_lib()
    for pt, _, expected_rb in ALL_PLE_DTYPES:
        assert lib.q4_ple_row_bytes(pt) == expected_rb
        assert lib.q4_set_ple_type(None, pt) == 0
        assert lib.q4_get_ple_type(None) == pt

    # Unknown dtype rejected cleanly
    assert lib.q4_ple_row_bytes(99) == 0
    assert lib.q4_set_ple_type(None, 99) == -1
    # Reset back to default Q5_0
    assert lib.q4_set_ple_type(None, 6) == 0
    assert lib.q4_get_ple_type(None) == 6

    # Invalid arguments to q4_dequant_ple_test
    dummy_ids = (ctypes.c_int32 * PLE_HEADS)()
    dummy_out = (ctypes.c_float * PLE_DIM)()
    dummy_buf = (ctypes.c_uint8 * 512)()
    assert lib.q4_dequant_ple_test(None, 6, dummy_ids, 1, dummy_out) == -1
    assert lib.q4_dequant_ple_test(dummy_buf, 6, dummy_ids, 0, dummy_out) == -1
    assert lib.q4_dequant_ple_test(dummy_buf, 99, dummy_ids, 1, dummy_out) == -2


@pytest.mark.parametrize("ple_type,name,row_bytes", ALL_PLE_DTYPES)
def test_vulkan_ple_bit_exact_all_7_dtypes(ple_type: int, name: str, row_bytes: int) -> None:
    lib = _load_vk_lib()
    n_rows = 48
    B = 3
    table = _make_random_table(ple_type, n_rows, seed=1000 + ple_type)
    assert len(table) == n_rows * row_bytes

    rng = random.Random(2000 + ple_type)
    row_ids = [rng.randint(0, n_rows - 1) for _ in range(B * PLE_HEADS)]
    c_table = (ctypes.c_uint8 * len(table)).from_buffer_copy(table)
    c_ids = (ctypes.c_int32 * len(row_ids))(*row_ids)
    c_out = (ctypes.c_float * (B * PLE_DIM))()

    rc = lib.q4_dequant_ple_test(c_table, ple_type, c_ids, B, c_out)
    assert rc == 0, f"{name}: q4_dequant_ple_test returned {rc}"

    max_err = 0.0
    for b in range(B):
        for h in range(PLE_HEADS):
            rid = row_ids[b * PLE_HEADS + h]
            ref = _ref_dequant_row(ple_type, table[rid * row_bytes : (rid + 1) * row_bytes])
            base = b * PLE_DIM + h * PLE_HDIM
            for i in range(PLE_HDIM):
                got = float(c_out[base + i])
                exp = float(ref[i])
                assert not math.isnan(got), f"{name} NaN at b={b}, h={h}, i={i}"
                err = abs(got - exp)
                if err > max_err:
                    max_err = err
    assert max_err == 0.0, f"{name}: max_err={max_err:.8f} (expected 0.00000000)"

    # Also verify awzeal_vk_ple_gather_batch with ple_type=-1 uses g_vk_ple_type
    assert lib.q4_set_ple_type(None, ple_type) == 0
    c_out2 = (ctypes.c_float * (B * PLE_DIM))()
    assert lib.awzeal_vk_ple_gather_batch(c_table, -1, c_ids, B, c_out2) == 0
    assert bytes(c_out2) == bytes(c_out)
