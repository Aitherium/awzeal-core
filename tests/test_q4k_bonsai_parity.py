"""Numerical parity tests for TYPE_Q4_K (12) embeddings/LM-head and Qwen3.5 PTQ2_A32 on CPU."""
from __future__ import annotations

import ctypes
import math
import struct
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from awzeal_lora_gguf import (  # noqa: E402
    GGUF_MAGIC,
    GGUF_TYPE_ARRAY,
    GGUF_TYPE_FLOAT32,
    GGUF_TYPE_INT32,
    GGUF_TYPE_STRING,
    GGUF_TYPE_UINT32,
    GGUF_VERSION,
)

GGUF_TYPE_BOOL = 7
TYPE_F32 = 0
TYPE_Q8_0 = 8
TYPE_Q4_K = 12
TYPE_PTQ2_A32 = 145


def _pack_q4_k(w: np.ndarray) -> bytes:
    """Pack float32 [M, K] (K % 256 == 0) into standard ggml block_q4_K (144 B / 256)."""
    assert w.ndim == 2 and w.shape[1] % 256 == 0
    M, K = w.shape
    nb = K // 256
    blks = w.astype(np.float32).reshape(M * nb, 8, 32)
    out = bytearray(M * nb * 144)
    for bi in range(M * nb):
        subs = blks[bi]  # [8, 32]
        mins = np.maximum(0.0, -np.min(subs, axis=1))
        maxs = np.max(subs, axis=1)
        scales_f = np.maximum(0.0, (maxs + mins) / 15.0)
        d_super = float(np.max(scales_f)) / 63.0
        dm_super = float(np.max(mins)) / 63.0
        d_f16 = np.float16(d_super)
        dm_f16 = np.float16(dm_super)
        d_eff = float(np.float32(d_f16))
        dm_eff = float(np.float32(dm_f16))

        ls = np.zeros(8, dtype=np.uint8)
        lm = np.zeros(8, dtype=np.uint8)
        for s in range(8):
            ls[s] = int(np.clip(round(scales_f[s] / d_eff), 0, 63)) if d_eff > 0 else 0
            lm[s] = int(np.clip(round(mins[s] / dm_eff), 0, 63)) if dm_eff > 0 else 0

        sc = bytearray(12)
        for i in range(4):
            sc[i] = int(ls[i] & 63) | ((int(ls[i + 4]) >> 4) << 6)
            sc[i + 4] = int(lm[i] & 63) | ((int(lm[i + 4]) >> 4) << 6)
            sc[i + 8] = int(ls[i + 4] & 0x0F) | ((int(lm[i + 4]) & 0x0F) << 4)

        qs = bytearray(128)
        for g in range(4):
            d0 = d_eff * float(ls[2 * g])
            m0 = dm_eff * float(lm[2 * g])
            d1 = d_eff * float(ls[2 * g + 1])
            m1 = dm_eff * float(lm[2 * g + 1])
            q0 = np.clip(np.round((subs[2 * g] + m0) / d0), 0, 15).astype(np.uint8) if d0 > 0 else np.zeros(32, dtype=np.uint8)
            q1 = np.clip(np.round((subs[2 * g + 1] + m1) / d1), 0, 15).astype(np.uint8) if d1 > 0 else np.zeros(32, dtype=np.uint8)
            for j in range(32):
                qs[g * 32 + j] = int(q0[j] & 0x0F) | ((int(q1[j]) & 0x0F) << 4)

        off = bi * 144
        out[off : off + 2] = np.array([d_f16], dtype="<f2").tobytes()
        out[off + 2 : off + 4] = np.array([dm_f16], dtype="<f2").tobytes()
        out[off + 4 : off + 16] = sc
        out[off + 16 : off + 144] = qs
    return bytes(out)


def _dequant_q4_k(raw: bytes, shape: Tuple[int, int]) -> np.ndarray:
    M, K = shape
    nb = K // 256
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(M * nb, 144)
    out = np.zeros((M * nb, 256), dtype=np.float32)
    for bi in range(M * nb):
        blk = buf[bi]
        d = float(blk[0:2].copy().view("<f2")[0])
        dmin = float(blk[2:4].copy().view("<f2")[0])
        sc = blk[4:16]
        qs = blk[16:144]
        ls = np.zeros(8, dtype=np.uint8)
        lm = np.zeros(8, dtype=np.uint8)
        for i in range(4):
            ls[i] = sc[i] & 63
            lm[i] = sc[i + 4] & 63
            ls[i + 4] = (sc[i + 8] & 0x0F) | ((sc[i] >> 6) << 4)
            lm[i + 4] = (sc[i + 8] >> 4) | ((sc[i + 4] >> 6) << 4)
        for g in range(4):
            d0 = d * float(ls[2 * g])
            m0 = dmin * float(lm[2 * g])
            d1 = d * float(ls[2 * g + 1])
            m1 = dmin * float(lm[2 * g + 1])
            qg = qs[g * 32 : (g + 1) * 32]
            out[bi, (2 * g) * 32 : (2 * g + 1) * 32] = d0 * (qg & 0x0F).astype(np.float32) - m0
            out[bi, (2 * g + 1) * 32 : (2 * g + 2) * 32] = d1 * (qg >> 4).astype(np.float32) - m1
    return out.reshape(M, K)


def _pack_ptq2_a32(w: np.ndarray) -> bytes:
    M, K = w.shape
    nb = K // 128
    blks = w.astype(np.float32).reshape(M * nb, 4, 32)
    mn = np.min(blks, axis=2)
    mx = np.max(blks, axis=2)
    m_s = np.maximum(0.0, -mn)
    d_s = np.maximum(0.0, (mx + m_s) / 3.0)
    d_f16 = np.max(d_s, axis=1).astype(np.float16)
    dm_f16 = np.max(m_s, axis=1).astype(np.float16)
    d0 = d_f16.astype(np.float32) / 15.0
    dm0 = dm_f16.astype(np.float32) / 15.0
    sc_q = np.where(d0[:, None] > 0, np.clip(np.round(d_s / np.maximum(d0[:, None], 1e-30)), 0, 15), 0).astype(np.uint8)
    mn_q = np.where(dm0[:, None] > 0, np.clip(np.round(m_s / np.maximum(dm0[:, None], 1e-30)), 0, 15), 0).astype(np.uint8)
    sc_mn = (sc_q & 0x0F) | ((mn_q & 0x0F) << 4)
    sub_d = d0[:, None] * sc_q.astype(np.float32)
    sub_m = dm0[:, None] * mn_q.astype(np.float32)
    q = np.where(
        sub_d[:, :, None] > 0,
        np.clip(np.round((blks + sub_m[:, :, None]) / np.maximum(sub_d[:, :, None], 1e-30)), 0, 3),
        0,
    ).astype(np.uint8)
    q4 = q.reshape(M * nb, 4, 8, 4)
    qs = (q4[:, :, :, 0] | (q4[:, :, :, 1] << 2) | (q4[:, :, :, 2] << 4) | (q4[:, :, :, 3] << 6)).reshape(M * nb, 32)
    out = np.empty((M * nb, 40), dtype=np.uint8)
    out[:, 0:2] = d_f16.astype("<f2").view(np.uint8).reshape(M * nb, 2)
    out[:, 2:4] = dm_f16.astype("<f2").view(np.uint8).reshape(M * nb, 2)
    out[:, 4:8] = sc_mn
    out[:, 8:40] = qs
    return out.tobytes()


def _dequant_ptq2_a32(raw: bytes, shape: Tuple[int, int]) -> np.ndarray:
    M, K = shape
    nb = K // 128
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(M * nb, 40)
    d0 = blk[:, 0:2].copy().view("<f2").reshape(-1).astype(np.float32) * np.float32(1.0 / 15.0)
    dm0 = blk[:, 2:4].copy().view("<f2").reshape(-1).astype(np.float32) * np.float32(1.0 / 15.0)
    sc_mn = blk[:, 4:8]
    qs = blk[:, 8:40].reshape(M * nb, 4, 8)
    sub_d = d0[:, None] * (sc_mn & 0x0F).astype(np.float32)
    sub_m = dm0[:, None] * (sc_mn >> 4).astype(np.float32)
    q = np.stack([(qs >> 0) & 3, (qs >> 2) & 3, (qs >> 4) & 3, (qs >> 6) & 3], axis=-1).reshape(M * nb, 4, 32)
    return (q.astype(np.float32) * sub_d[:, :, None] - sub_m[:, :, None]).reshape(M, K)


def _fwht_128(x: np.ndarray) -> np.ndarray:
    orig = x.shape
    a = x.astype(np.float32, copy=True).reshape(-1, 128)
    a *= np.float32(1.0 / math.sqrt(128.0))
    step = 1
    while step < 128:
        a = a.reshape(-1, 128 // (2 * step), 2, step)
        u = a[:, :, 0, :].copy()
        v = a[:, :, 1, :].copy()
        a[:, :, 0, :] = u + v
        a[:, :, 1, :] = u - v
        a = a.reshape(-1, 128)
        step <<= 1
    return a.reshape(orig)


def _write_gguf(path: Path, kvs: list, tensors: Dict[str, Tuple[int, Tuple[int, ...], bytes]]) -> None:
    def _s(txt: str) -> bytes:
        b = txt.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", GGUF_MAGIC, GGUF_VERSION, len(tensors), len(kvs))
    for k, ty, val in kvs:
        hdr += _s(k) + struct.pack("<I", ty)
        if ty == GGUF_TYPE_STRING:
            hdr += _s(val)
        elif ty == GGUF_TYPE_UINT32:
            hdr += struct.pack("<I", val)
        elif ty == GGUF_TYPE_INT32:
            hdr += struct.pack("<i", val)
        elif ty == GGUF_TYPE_FLOAT32:
            hdr += struct.pack("<f", val)
        elif ty == GGUF_TYPE_BOOL:
            hdr += struct.pack("<B", 1 if val else 0)
        elif ty == GGUF_TYPE_ARRAY:
            et, arr = val
            hdr += struct.pack("<IQ", et, len(arr))
            if et == GGUF_TYPE_STRING:
                for x in arr:
                    hdr += _s(x)
            elif et == GGUF_TYPE_INT32:
                for x in arr:
                    hdr += struct.pack("<i", x)
            else:
                raise ValueError(et)
        else:
            raise ValueError(ty)

    align = 32
    offset = 0
    ordered = list(tensors.items())
    for name, (ttype, dims, raw) in ordered:
        hdr += _s(name) + struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", ttype, offset)
        offset += (len(raw) + align - 1) & ~(align - 1)

    pad0 = ((len(hdr) + align - 1) & ~(align - 1)) - len(hdr)
    hdr += b"\x00" * pad0
    with path.open("wb") as fh:
        fh.write(hdr)
        for _name, (_ttype, _dims, raw) in ordered:
            fh.write(raw)
            pad = ((len(raw) + align - 1) & ~(align - 1)) - len(raw)
            if pad:
                fh.write(b"\x00" * pad)


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps).astype(np.float32)) * w


def test_qwen3_q4k_tied_embd_and_ptq2_a32_cpu_parity(tmp_path: Path):
    """Build a synthetic dense qwen3 GGUF with TYPE_Q4_K tied token_embd/output + Hadamard PTQ2_A32
    (matching AitherBits-4B-v3-Omni's Q4_K + PTQ2_A32 layout) and verify CPU parity."""
    lib_path = REPO_ROOT / "build" / "libawzeal_bonsai.so"
    if not lib_path.is_file():
        pytest.skip("build/libawzeal_bonsai.so not built")

    rng = np.random.default_rng(20261220)
    E, F, H, HK, D, V = 256, 512, 4, 2, 64, 64
    tokens = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] + [f"t{i}" for i in range(4, V)]
    tok_types = [3, 3, 4, 4] + [1] * (V - 4)

    def _f32(arr: np.ndarray) -> Tuple[int, Tuple[int, ...], bytes]:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        return TYPE_F32, (a.shape[0],), a.tobytes()

    emb_f = rng.normal(0.0, 0.25, size=(V, E)).astype(np.float32)
    emb_raw = _pack_q4_k(emb_f)
    emb_deq = _dequant_q4_k(emb_raw, (V, E))

    out_norm = (1.0 + rng.normal(0.0, 0.05, size=(E,))).astype(np.float32)
    attn_norm = (1.0 + rng.normal(0.0, 0.05, size=(E,))).astype(np.float32)
    ffn_norm = (1.0 + rng.normal(0.0, 0.05, size=(E,))).astype(np.float32)
    q_norm = (1.0 + rng.normal(0.0, 0.05, size=(D,))).astype(np.float32)
    k_norm = (1.0 + rng.normal(0.0, 0.05, size=(D,))).astype(np.float32)

    def _make_ptq2(rows: int, cols: int) -> Tuple[bytes, np.ndarray]:
        w = rng.normal(0.0, 0.12, size=(rows, cols)).astype(np.float32)
        raw = _pack_ptq2_a32(w)
        return raw, _dequant_ptq2_a32(raw, (rows, cols))

    wq_raw, wq_deq = _make_ptq2(H * D, E)
    wk_raw, wk_deq = _make_ptq2(HK * D, E)
    wv_raw, wv_deq = _make_ptq2(HK * D, E)
    wo_raw, wo_deq = _make_ptq2(E, H * D)
    fg_raw, fg_deq = _make_ptq2(F, E)
    fu_raw, fu_deq = _make_ptq2(F, E)
    fd_raw, fd_deq = _make_ptq2(E, F)

    folded_names = [
        "blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.0.attn_output.weight",
        "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight",
    ]
    tensors = {
        "token_embd.weight": (TYPE_Q4_K, (E, V), emb_raw),
        "output_norm.weight": _f32(out_norm),
        "blk.0.attn_norm.weight": _f32(attn_norm),
        "blk.0.ffn_norm.weight": _f32(ffn_norm),
        "blk.0.attn_q_norm.weight": _f32(q_norm),
        "blk.0.attn_k_norm.weight": _f32(k_norm),
        "blk.0.attn_q.weight": (TYPE_PTQ2_A32, (E, H * D), wq_raw),
        "blk.0.attn_k.weight": (TYPE_PTQ2_A32, (E, HK * D), wk_raw),
        "blk.0.attn_v.weight": (TYPE_PTQ2_A32, (E, HK * D), wv_raw),
        "blk.0.attn_output.weight": (TYPE_PTQ2_A32, (H * D, E), wo_raw),
        "blk.0.ffn_gate.weight": (TYPE_PTQ2_A32, (E, F), fg_raw),
        "blk.0.ffn_up.weight": (TYPE_PTQ2_A32, (E, F), fu_raw),
        "blk.0.ffn_down.weight": (TYPE_PTQ2_A32, (F, E), fd_raw),
    }
    kvs = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen3"),
        ("qwen3.block_count", GGUF_TYPE_UINT32, 1),
        ("qwen3.context_length", GGUF_TYPE_UINT32, 512),
        ("qwen3.embedding_length", GGUF_TYPE_UINT32, E),
        ("qwen3.feed_forward_length", GGUF_TYPE_UINT32, F),
        ("qwen3.attention.head_count", GGUF_TYPE_UINT32, H),
        ("qwen3.attention.head_count_kv", GGUF_TYPE_UINT32, HK),
        ("qwen3.attention.key_length", GGUF_TYPE_UINT32, D),
        ("qwen3.rope.freq_base", GGUF_TYPE_FLOAT32, 1000000.0),
        ("qwen3.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("prism.hadamard.block_size", GGUF_TYPE_INT32, 128),
        ("prism.hadamard.version", GGUF_TYPE_INT32, 1),
        ("prism.hadamard.tied_output", GGUF_TYPE_BOOL, False),
        ("prism.hadamard.weight_names", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, folded_names)),
        ("prism.hadamard.sign_widths", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [E, F])),
        ("prism.hadamard.sign_values", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, [1] * (E + F))),
        ("tokenizer.ggml.pre", GGUF_TYPE_STRING, "qwen35"),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, tokens)),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, tok_types)),
        ("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, [])),
    ]
    gguf_path = tmp_path / "mini_q4k_ptq2.gguf"
    _write_gguf(gguf_path, kvs, tensors)

    model_bytes = gguf_path.read_bytes()
    model_buf = (ctypes.c_uint8 * len(model_bytes)).from_buffer_copy(model_bytes)
    arena_sz = 64 << 20
    arena_buf = (ctypes.c_uint8 * arena_sz)()

    lib = ctypes.CDLL(str(lib_path))
    lib.bz_init.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64]
    lib.bz_init.restype = ctypes.c_int64
    lib.bz_embed_ids.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    lib.bz_embed_ids.restype = ctypes.c_int64
    lib.bz_eval.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.bz_eval.restype = ctypes.POINTER(ctypes.c_float)

    rc = int(lib.bz_init(model_buf, len(model_bytes), arena_buf, arena_sz, 256))
    assert rc == 0, f"bz_init failed rc={rc}"

    # 1. Exact Q4_K embedding dequant parity
    tok_id = 7
    ids1 = (ctypes.c_int32 * 1)(tok_id)
    got_emb = np.zeros(E, dtype=np.float32)
    assert int(lib.bz_embed_ids(ids1, 1, got_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))) == E
    max_emb_err = float(np.max(np.abs(got_emb - emb_deq[tok_id])))
    assert max_emb_err < 1e-5, f"Q4_K embed max_err={max_emb_err}"

    # 2. Full 1-token forward pass (H_128 PTQ2_A32 AVX2 + Q4_K tied LM head AVX2) vs NumPy reference
    logits_ptr = lib.bz_eval(ids1, 1, 0, 1)
    assert logits_ptr
    got_logits = np.ctypeslib.as_array(logits_ptr, shape=(V,)).copy()

    # Reference forward at pos=0 (RoPE is identity at pos=0, single token softmax=1 -> attn_out = v)
    x = emb_deq[tok_id].copy()
    xn = _rmsnorm(x, attn_norm)
    xh = _fwht_128(xn)
    v = (wv_deq @ xh).reshape(HK, D)
    o = np.repeat(v, H // HK, axis=0).reshape(H * D)
    x = x + (wo_deq @ _fwht_128(o))
    xn2 = _rmsnorm(x, ffn_norm)
    xh2 = _fwht_128(xn2)
    g = fg_deq @ xh2
    u = fu_deq @ xh2
    silu_g = g / (1.0 + np.exp(-g))
    x = x + (fd_deq @ _fwht_128(silu_g * u))
    ref_logits = emb_deq @ _rmsnorm(x, out_norm)

    cos = float(np.dot(got_logits, ref_logits) / (np.linalg.norm(got_logits) * np.linalg.norm(ref_logits)))
    assert cos > 0.999, f"Q4_K+PTQ2_A32 forward cos_sim={cos}"
    assert int(np.argmax(got_logits)) == int(np.argmax(ref_logits))
