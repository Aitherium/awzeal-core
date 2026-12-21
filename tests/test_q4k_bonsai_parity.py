"""End-to-end Q4_K numerical parity & Docker entrypoint tests for awzeal-core CPU (bonsai.c).

Validates:
  1. Exact GGML_TYPE_Q4_K (type 12, 144 B / 256 weights) embedding dequantization via
     `bz_embed_ids` across all 8 6-bit scale/min sub-blocks (including split upper bits j=4..7).
  2. Full `qwen35` hybrid forward pass (Gated DeltaNet + full GQA attention + Hadamard-128
     PTQ2_A32 + Q8_0 ssm_alpha/beta + tied Q4_K `token_embd.weight` lm_head) matching the
     exact structure of `AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf`:
     - T=1 decode & T=5 prefill vs pure-NumPy reference (cos_sim > 0.998, exact argmax)
     - `bz_eval_subset` candidate scoring parity vs full `bz_eval`
     - Multi-threaded `bz_threads(4)` + `bz_worker` bit-exact parity vs 1 thread
  3. Untied Q4_K `output.weight` + Q4_K layer matmul weights (`attn_q`, `ffn_down`) in both
     T=1 decode and T=6 batched prefill (`mm_q4k_rows` batched path).
  4. Shape guard: Q4_K with K % 256 != 0 (e.g. K=128) cleanly fails `bz_init` with E_SHAPE (-5).
  5. `aithercore_docker_entrypoint.py` preset/alias resolution (`aitherbits-4b-omni`,
     `aitherbits-4b-v3-omni`, `bits`) and safe CPU/CUDA wiring for optional `LORA`, `MMPROJ`,
     `AUDIO_PROJ`, and `ARENA_MB`.
"""
from __future__ import annotations

import ctypes
import math
import struct
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import aithercore_docker_entrypoint as entrypoint  # noqa: E402

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9

TYPE_F32 = 0
TYPE_Q8_0 = 8
TYPE_Q4_K = 12
TYPE_PTQ2_A32 = 145


def _find_bonsai_lib() -> Path | None:
    for cand in (
        REPO_ROOT / "build" / "libawzeal_bonsai.so",
        REPO_ROOT / "build" / "libawzeal_bonsai.dylib",
    ):
        if cand.is_file():
            return cand
    return None


def _pack_q4_k(w: np.ndarray) -> bytes:
    """Pack float32 [M, K] (K % 256 == 0) into standard ggml block_q4_K (144 B / 256)."""
    assert w.ndim == 2 and w.shape[1] % 256 == 0
    M, K = w.shape
    nb = K // 256
    blks = w.astype(np.float32).reshape(M * nb, 8, 32)
    out = bytearray(M * nb * 144)

    for bi in range(M * nb):
        subs = blks[bi]  # [8, 32]
        mins = np.maximum(0.0, -np.min(subs, axis=1))  # non-negative offsets
        maxs = np.max(subs, axis=1)
        scales = np.maximum(0.0, (maxs + mins) / 15.0)

        max_sc = float(np.max(scales))
        max_mn = float(np.max(mins))
        d = max_sc / 63.0 if max_sc > 0.0 else 0.0
        dmin = max_mn / 63.0 if max_mn > 0.0 else 0.0

        d_f16 = np.float16(d)
        dm_f16 = np.float16(dmin)
        d_eff = float(np.float32(d_f16))
        dm_eff = float(np.float32(dm_f16))

        sc_q = np.zeros(8, dtype=np.uint8)
        mn_q = np.zeros(8, dtype=np.uint8)
        for j in range(8):
            sc_q[j] = int(np.clip(round(scales[j] / d_eff), 0, 63)) if d_eff > 0.0 else 0
            mn_q[j] = int(np.clip(round(mins[j] / dm_eff), 0, 63)) if dm_eff > 0.0 else 0

        sc_bytes = bytearray(12)
        for j in range(4):
            sc_bytes[j] = (int(sc_q[j]) & 63) | ((int(sc_q[j + 4]) >> 4) << 6)
            sc_bytes[j + 4] = (int(mn_q[j]) & 63) | ((int(mn_q[j + 4]) >> 4) << 6)
            sc_bytes[j + 8] = (int(sc_q[j + 4]) & 0x0F) | ((int(mn_q[j + 4]) & 0x0F) << 4)

        qs = bytearray(128)
        for g in range(4):
            d0 = d_eff * float(sc_q[2 * g + 0])
            m0 = dm_eff * float(mn_q[2 * g + 0])
            d1 = d_eff * float(sc_q[2 * g + 1])
            m1 = dm_eff * float(mn_q[2 * g + 1])
            q0 = (
                np.clip(np.round((subs[2 * g + 0] + m0) / d0), 0, 15).astype(np.uint8)
                if d0 > 0.0
                else np.zeros(32, dtype=np.uint8)
            )
            q1 = (
                np.clip(np.round((subs[2 * g + 1] + m1) / d1), 0, 15).astype(np.uint8)
                if d1 > 0.0
                else np.zeros(32, dtype=np.uint8)
            )
            for idx in range(32):
                qs[g * 32 + idx] = int(q0[idx]) | (int(q1[idx]) << 4)

        off = bi * 144
        out[off : off + 2] = np.array([d_f16], dtype="<f2").tobytes()
        out[off + 2 : off + 4] = np.array([dm_f16], dtype="<f2").tobytes()
        out[off + 4 : off + 16] = sc_bytes
        out[off + 16 : off + 144] = qs
    return bytes(out)


def _dequant_q4_k(raw: bytes, shape: Tuple[int, int]) -> np.ndarray:
    """Reference ggml dequantize_row_q4_K."""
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
        for g in range(4):
            def _sc_mn(j: int) -> Tuple[int, int]:
                if j < 4:
                    return int(sc[j] & 63), int(sc[j + 4] & 63)
                return (
                    int((sc[j + 4] & 0x0F) | ((sc[j - 4] >> 6) << 4)),
                    int((sc[j + 4] >> 4) | ((sc[j] >> 6) << 4)),
                )

            s0, m0 = _sc_mn(2 * g + 0)
            s1, m1 = _sc_mn(2 * g + 1)
            d0, mn0 = d * s0, dmin * m0
            d1, mn1 = d * s1, dmin * m1
            qg = qs[g * 32 : (g + 1) * 32]
            out[bi, g * 64 : g * 64 + 32] = d0 * (qg & 0x0F).astype(np.float32) - mn0
            out[bi, g * 64 + 32 : g * 64 + 64] = d1 * (qg >> 4).astype(np.float32) - mn1
    return out.reshape(M, K)


def _pack_q8_0(w: np.ndarray) -> bytes:
    """Pack float32 [M, K] (K % 32 == 0) into ggml block_q8_0 (34 B / 32)."""
    M, K = w.shape
    blks = w.astype(np.float32).reshape(-1, 32)
    amax = np.max(np.abs(blks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    qs = np.where(d_f32[:, None] > 0, np.clip(np.round(blks / np.maximum(d_f32[:, None], 1e-30)), -127, 127), 0).astype(np.int8)
    out = np.empty((blks.shape[0], 34), dtype=np.uint8)
    out[:, 0:2] = d.astype("<f2").view(np.uint8).reshape(-1, 2)
    out[:, 2:34] = qs.view(np.uint8)
    return out.tobytes()


def _dequant_q8_0(raw: bytes, shape: Tuple[int, int]) -> np.ndarray:
    M, K = shape
    blk = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 34)
    d = blk[:, 0:2].copy().view("<f2").astype(np.float32)
    qs = blk[:, 2:34].view(np.int8).astype(np.float32)
    return (qs * d).reshape(M, K)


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
    d0 = blk[:, 0:2].copy().view("<f2").astype(np.float32) * np.float32(1.0 / 15.0)
    dm0 = blk[:, 2:4].copy().view("<f2").astype(np.float32) * np.float32(1.0 / 15.0)
    sc_mn = blk[:, 4:8]
    qs = blk[:, 8:40]
    out = np.empty((M * nb, 128), dtype=np.float32)
    for s in range(4):
        sub_d = d0 * (sc_mn[:, s : s + 1] & 0x0F).astype(np.float32)
        sub_m = dm0 * (sc_mn[:, s : s + 1] >> 4).astype(np.float32)
        q = qs[:, s * 8 : (s + 1) * 8]
        base = s * 32
        out[:, base + 0 : base + 32 : 4] = ((q >> 0) & 3).astype(np.float32) * sub_d - sub_m
        out[:, base + 1 : base + 32 : 4] = ((q >> 2) & 3).astype(np.float32) * sub_d - sub_m
        out[:, base + 2 : base + 32 : 4] = ((q >> 4) & 3).astype(np.float32) * sub_d - sub_m
        out[:, base + 3 : base + 32 : 4] = ((q >> 6) & 3).astype(np.float32) * sub_d - sub_m
    return out.reshape(M, K)


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(k: str, vtype: int, val: Any) -> bytes:
    out = _pack_str(k) + struct.pack("<I", vtype)
    if vtype == GGUF_TYPE_UINT32:
        return out + struct.pack("<I", int(val))
    if vtype == GGUF_TYPE_INT32:
        return out + struct.pack("<i", int(val))
    if vtype == GGUF_TYPE_FLOAT32:
        return out + struct.pack("<f", float(val))
    if vtype == GGUF_TYPE_BOOL:
        return out + struct.pack("<B", 1 if val else 0)
    if vtype == GGUF_TYPE_STRING:
        return out + _pack_str(str(val))
    if vtype == GGUF_TYPE_ARRAY:
        et, items = val
        buf = bytearray(out + struct.pack("<IQ", int(et), len(items)))
        for item in items:
            if et == GGUF_TYPE_STRING:
                buf.extend(_pack_str(str(item)))
            elif et == GGUF_TYPE_INT32:
                buf.extend(struct.pack("<i", int(item)))
            elif et == GGUF_TYPE_UINT32:
                buf.extend(struct.pack("<I", int(item)))
            else:
                raise ValueError(f"Unsupported array elem type {et}")
        return bytes(buf)
    raise ValueError(f"Unsupported GGUF KV type {vtype}")


def _write_gguf(
    path: Path,
    kvs: List[Tuple[str, int, Any]],
    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] | Dict[str, Tuple[int, Tuple[int, ...], bytes]],
    alignment: int = 32,
) -> Path:
    if isinstance(tensors, dict):
        tensor_items: List[Tuple[str, Tuple[int, ...], int, bytes]] = [
            (name, ne, tt, payload) for name, (tt, ne, payload) in tensors.items()
        ]
    else:
        tensor_items = list(tensors)

    hdr = bytearray()
    hdr.extend(GGUF_MAGIC)
    hdr.extend(struct.pack("<IQQ", GGUF_VERSION, len(tensor_items), len(kvs)))
    for k, vt, val in kvs:
        hdr.extend(_pack_kv(k, vt, val))

    data_parts: List[bytes] = []
    cur_off = 0
    for name, ne, tt, payload in tensor_items:
        pad = (alignment - (cur_off % alignment)) % alignment
        if pad:
            data_parts.append(b"\x00" * pad)
            cur_off += pad
        hdr.extend(_pack_str(name))
        hdr.extend(struct.pack("<I", len(ne)))
        for d in ne:
            hdr.extend(struct.pack("<Q", int(d)))
        hdr.extend(struct.pack("<IQ", int(tt), cur_off))
        data_parts.append(payload)
        cur_off += len(payload)

    hdr_pad = (alignment - (len(hdr) % alignment)) % alignment
    if hdr_pad:
        hdr.extend(b"\x00" * hdr_pad)

    path.write_bytes(bytes(hdr) + b"".join(data_parts))
    return path


def _make_vocab_kvs(n_vocab: int = 64) -> List[Tuple[str, int, Any]]:
    toks = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    while len(toks) < n_vocab:
        toks.append(f"t{len(toks)}")
    ttypes = [3, 3, 3, 3, 3] + [1] * (n_vocab - 5)
    return [
        ("tokenizer.ggml.model", GGUF_TYPE_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GGUF_TYPE_STRING, "qwen35"),
        ("tokenizer.ggml.eos_token_id", GGUF_TYPE_UINT32, 2),
        ("tokenizer.ggml.padding_token_id", GGUF_TYPE_UINT32, 0),
        ("tokenizer.ggml.tokens", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, toks)),
        ("tokenizer.ggml.token_type", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, ttypes)),
        ("tokenizer.ggml.merges", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, ["t5 t6"])),
    ]


def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(np.dot(a.astype(np.float64), b.astype(np.float64)) / (na * nb))


def _rmsnorm(x: np.ndarray, w: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    ms = float(np.mean(x.astype(np.float64) ** 2))
    return (x / math.sqrt(ms + eps)).astype(np.float32) * w


def _l2norm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    nr = math.sqrt(float(np.sum(x.astype(np.float64) ** 2)))
    return (x / max(nr, eps)).astype(np.float32)


def _silu(x: np.ndarray) -> np.ndarray:
    return (x / (1.0 + np.exp(-x.astype(np.float64)))).astype(np.float32)


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def _softplus(x: float) -> float:
    return x if x > 20.0 else math.log1p(math.exp(x))


def _rope_neox(x: np.ndarray, pos: int, n_rot: int, base: float) -> np.ndarray:
    out = x.copy()
    half = n_rot // 2
    for i in range(half):
        theta = pos * (base ** (-2.0 * i / n_rot))
        c, s = math.cos(theta), math.sin(theta)
        x0, x1 = float(out[i]), float(out[i + half])
        out[i] = x0 * c - x1 * s
        out[i + half] = x0 * s + x1 * c
    return out


def _load_bonsai_ctypes(so_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(so_path))
    lib.bz_init.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_uint64, ctypes.c_int64]
    lib.bz_init.restype = ctypes.c_int64
    lib.bz_eval.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.c_int64, ctypes.c_int64]
    lib.bz_eval.restype = ctypes.POINTER(ctypes.c_float)
    lib.bz_eval_subset.argtypes = [
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.bz_eval_subset.restype = ctypes.c_int64
    lib.bz_embed_ids.argtypes = [ctypes.POINTER(ctypes.c_int32), ctypes.c_int64, ctypes.POINTER(ctypes.c_float)]
    lib.bz_embed_ids.restype = ctypes.c_int64
    lib.bz_reset.argtypes = []
    lib.bz_reset.restype = ctypes.c_int64
    lib.bz_threads.argtypes = [ctypes.c_int64]
    lib.bz_threads.restype = ctypes.c_int64
    lib.bz_worker.argtypes = [ctypes.c_int64]
    lib.bz_worker.restype = ctypes.c_int64
    lib.bz_set_gpu_hooks.argtypes = [ctypes.c_void_p]
    lib.bz_set_gpu_hooks.restype = None
    return lib


def _build_qwen3_fixture(
    path: Path,
    *,
    E: int = 512,
    F: int = 512,
    V: int = 64,
    embd_type: int = TYPE_Q4_K,
    untied_output: bool = True,
    q4k_layers: bool = True,
    seed: int = 101,
) -> Tuple[Path, Dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    H, HK, D = 4, 2, 128
    kvs: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen3"),
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("qwen3.block_count", GGUF_TYPE_UINT32, 1),
        ("qwen3.context_length", GGUF_TYPE_UINT32, 256),
        ("qwen3.embedding_length", GGUF_TYPE_UINT32, E),
        ("qwen3.feed_forward_length", GGUF_TYPE_UINT32, F),
        ("qwen3.attention.head_count", GGUF_TYPE_UINT32, H),
        ("qwen3.attention.head_count_kv", GGUF_TYPE_UINT32, HK),
        ("qwen3.attention.key_length", GGUF_TYPE_UINT32, D),
        ("qwen3.rope.freq_base", GGUF_TYPE_FLOAT32, 1000000.0),
        ("qwen3.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
    ] + _make_vocab_kvs(V)

    deq: Dict[str, np.ndarray] = {}
    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, arr: np.ndarray) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        deq[name] = a
        tensors.append((name, (a.size,), TYPE_F32, a.tobytes()))

    def add_mat(name: str, M: int, K: int, tt: int, scale: float = 0.25) -> None:
        w = (rng.standard_normal((M, K)) * scale).astype(np.float32)
        if tt == TYPE_Q4_K:
            if K % 256 == 0:
                raw = _pack_q4_k(w)
                deq[name] = _dequant_q4_k(raw, (M, K))
            else:
                # Deliberately invalid K % 256 != 0 test fixture
                raw = b"\x00" * (M * (K // 128) * 72)
                deq[name] = w
        elif tt == TYPE_Q8_0:
            raw = _pack_q8_0(w)
            deq[name] = _dequant_q8_0(raw, (M, K))
        else:
            raise ValueError(tt)
        tensors.append((name, (K, M), tt, raw))

    add_mat("token_embd.weight", V, E, embd_type, scale=0.4)
    if untied_output:
        add_mat("output.weight", V, E, TYPE_Q4_K if E % 256 == 0 else TYPE_Q8_0, scale=0.3)
    add_f32("output_norm.weight", np.ones(E, dtype=np.float32) + rng.uniform(-0.1, 0.1, E).astype(np.float32))
    add_f32("blk.0.attn_norm.weight", np.ones(E, dtype=np.float32) + rng.uniform(-0.1, 0.1, E).astype(np.float32))
    add_f32("blk.0.ffn_norm.weight", np.ones(E, dtype=np.float32) + rng.uniform(-0.1, 0.1, E).astype(np.float32))
    add_f32("blk.0.attn_q_norm.weight", np.ones(D, dtype=np.float32))
    add_f32("blk.0.attn_k_norm.weight", np.ones(D, dtype=np.float32))

    lt_q4 = TYPE_Q4_K if (q4k_layers and E % 256 == 0) else TYPE_Q8_0
    add_mat("blk.0.attn_q.weight", H * D, E, lt_q4)
    add_mat("blk.0.attn_k.weight", HK * D, E, TYPE_Q8_0)
    add_mat("blk.0.attn_v.weight", HK * D, E, TYPE_Q8_0)
    add_mat("blk.0.attn_output.weight", E, H * D, TYPE_Q8_0)
    add_mat("blk.0.ffn_gate.weight", F, E, TYPE_Q8_0)
    add_mat("blk.0.ffn_up.weight", F, E, TYPE_Q8_0)
    add_mat("blk.0.ffn_down.weight", E, F, TYPE_Q4_K if (q4k_layers and F % 256 == 0) else TYPE_Q8_0)

    _write_gguf(path, kvs, tensors)
    return path, deq


def _ref_qwen3_forward(deq: Dict[str, np.ndarray], ids: List[int]) -> np.ndarray:
    H, HK, D = 4, 2, 128
    eps = 1e-6
    base = 1000000.0
    xs = [deq["token_embd.weight"][tid].copy() for tid in ids]
    T = len(ids)

    k_cache = []
    v_cache = []
    for t in range(T):
        xn = _rmsnorm(xs[t], deq["blk.0.attn_norm.weight"], eps)
        q = deq["blk.0.attn_q.weight"] @ xn
        k = deq["blk.0.attn_k.weight"] @ xn
        v = deq["blk.0.attn_v.weight"] @ xn
        qh = []
        for h in range(H):
            seg = _rmsnorm(q[h * D : (h + 1) * D], deq["blk.0.attn_q_norm.weight"], eps)
            qh.append(_rope_neox(seg, t, D, base))
        kh = []
        for h in range(HK):
            seg = _rmsnorm(k[h * D : (h + 1) * D], deq["blk.0.attn_k_norm.weight"], eps)
            kh.append(_rope_neox(seg, t, D, base))
        k_cache.append(np.concatenate(kh).astype(np.float16).astype(np.float32))
        v_cache.append(v.astype(np.float16).astype(np.float32))
        o = np.zeros(H * D, dtype=np.float32)
        grp = H // HK
        for h in range(H):
            k_idx = h // grp
            scores = np.array(
                [float(np.dot(qh[h], k_cache[p][k_idx * D : (k_idx + 1) * D])) / math.sqrt(D) for p in range(t + 1)],
                dtype=np.float64,
            )
            scores -= np.max(scores)
            probs = np.exp(scores)
            probs /= np.sum(probs)
            oh = np.zeros(D, dtype=np.float32)
            for p in range(t + 1):
                oh += float(probs[p]) * v_cache[p][k_idx * D : (k_idx + 1) * D]
            o[h * D : (h + 1) * D] = oh
        xs[t] = xs[t] + (deq["blk.0.attn_output.weight"] @ o)
        xn2 = _rmsnorm(xs[t], deq["blk.0.ffn_norm.weight"], eps)
        g = _silu(deq["blk.0.ffn_gate.weight"] @ xn2) * (deq["blk.0.ffn_up.weight"] @ xn2)
        xs[t] = xs[t] + (deq["blk.0.ffn_down.weight"] @ g)

    x_out = _rmsnorm(xs[-1], deq["output_norm.weight"], eps)
    head = deq.get("output.weight", deq["token_embd.weight"])
    return (head @ x_out).astype(np.float32)


def _build_qwen35_omni_fixture(path: Path, seed: int = 202) -> Tuple[Path, Dict[str, np.ndarray], Dict[int, np.ndarray]]:
    """Build a minimal qwen35 fixture matching AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf structure:
    tied Q4_K token_embd.weight + Hadamard-128 PTQ2_A32 weights + Q8_0 ssm_alpha/beta.
    """
    rng = np.random.default_rng(seed)
    E, F, V = 512, 512, 64
    H, HK, D, n_rot = 4, 2, 64, 64
    d_state, n_group, dt_rank, conv_k = 64, 4, 4, 4
    key_dim = d_state * n_group  # 256
    v_dim = d_state * dt_rank    # 256
    conv_ch = 2 * key_dim + v_dim  # 768

    signs = {
        E: rng.choice([-1, 1], size=E).astype(np.int32),
        v_dim: rng.choice([-1, 1], size=v_dim).astype(np.int32),
    }

    folded_names: List[str] = []
    deq: Dict[str, np.ndarray] = {}
    tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    def add_f32(name: str, arr: np.ndarray, dims: Tuple[int, ...] | None = None) -> None:
        a = np.ascontiguousarray(arr, dtype=np.float32)
        deq[name] = a
        ne = dims if dims is not None else (a.size,)
        tensors.append((name, ne, TYPE_F32, a.tobytes()))

    def add_ptq2_had(name: str, M: int, K: int, scale: float = 0.25) -> None:
        w = (rng.standard_normal((M, K)) * scale).astype(np.float32)
        s = signs[K].astype(np.float32)
        w_rot = _fwht_128(w * s[None, :])
        raw = _pack_ptq2_a32(w_rot)
        w_rot_deq = _dequant_ptq2_a32(raw, (M, K))
        # Effective unrotated weight: (w_rot_deq @ H) * s
        deq[name] = _fwht_128(w_rot_deq) * s[None, :]
        folded_names.append(name)
        tensors.append((name, (K, M), TYPE_PTQ2_A32, raw))

    def add_q8(name: str, M: int, K: int, scale: float = 0.2) -> None:
        w = (rng.standard_normal((M, K)) * scale).astype(np.float32)
        raw = _pack_q8_0(w)
        deq[name] = _dequant_q8_0(raw, (M, K))
        tensors.append((name, (K, M), TYPE_Q8_0, raw))

    # Tied Q4_K embedding / lm_head (no output.weight tensor, not folded)
    emb = (rng.standard_normal((V, E)) * 0.4).astype(np.float32)
    emb_raw = _pack_q4_k(emb)
    deq["token_embd.weight"] = _dequant_q4_k(emb_raw, (V, E))
    tensors.append(("token_embd.weight", (E, V), TYPE_Q4_K, emb_raw))
    add_f32("output_norm.weight", np.ones(E, dtype=np.float32) + rng.uniform(-0.1, 0.1, E).astype(np.float32))

    # Layer 0: Gated DeltaNet recurrent (il=0, (0+1)%2 != 0)
    add_f32("blk.0.attn_norm.weight", np.ones(E, dtype=np.float32))
    add_f32("blk.0.post_attention_norm.weight", np.ones(E, dtype=np.float32))
    add_ptq2_had("blk.0.attn_qkv.weight", conv_ch, E)
    add_ptq2_had("blk.0.attn_gate.weight", v_dim, E)
    add_ptq2_had("blk.0.ssm_out.weight", E, v_dim)
    add_q8("blk.0.ssm_alpha.weight", dt_rank, E)
    add_q8("blk.0.ssm_beta.weight", dt_rank, E)
    add_f32("blk.0.ssm_conv1d.weight", (rng.standard_normal((conv_ch, conv_k)) * 0.2).astype(np.float32), dims=(conv_k, conv_ch))
    add_f32("blk.0.ssm_dt.bias", rng.uniform(-0.5, 0.5, dt_rank).astype(np.float32))
    add_f32("blk.0.ssm_a", -rng.uniform(0.2, 1.0, dt_rank).astype(np.float32))
    add_f32("blk.0.ssm_norm.weight", np.ones(d_state, dtype=np.float32))
    add_ptq2_had("blk.0.ffn_gate.weight", F, E)
    add_ptq2_had("blk.0.ffn_up.weight", F, E)
    add_ptq2_had("blk.0.ffn_down.weight", E, F)

    # Layer 1: Full GQA gated attention (il=1, (1+1)%2 == 0)
    add_f32("blk.1.attn_norm.weight", np.ones(E, dtype=np.float32))
    add_f32("blk.1.post_attention_norm.weight", np.ones(E, dtype=np.float32))
    add_ptq2_had("blk.1.attn_q.weight", H * D * 2, E)
    add_ptq2_had("blk.1.attn_k.weight", HK * D, E)
    add_ptq2_had("blk.1.attn_v.weight", HK * D, E)
    add_ptq2_had("blk.1.attn_output.weight", E, H * D)
    add_f32("blk.1.attn_q_norm.weight", np.ones(D, dtype=np.float32))
    add_f32("blk.1.attn_k_norm.weight", np.ones(D, dtype=np.float32))
    add_ptq2_had("blk.1.ffn_gate.weight", F, E)
    add_ptq2_had("blk.1.ffn_up.weight", F, E)
    add_ptq2_had("blk.1.ffn_down.weight", E, F)

    sign_widths = [E, v_dim]
    sign_values = list(signs[E].tolist()) + list(signs[v_dim].tolist())

    kvs: List[Tuple[str, int, Any]] = [
        ("general.architecture", GGUF_TYPE_STRING, "qwen35"),
        ("general.alignment", GGUF_TYPE_UINT32, 32),
        ("qwen35.block_count", GGUF_TYPE_UINT32, 2),
        ("qwen35.context_length", GGUF_TYPE_UINT32, 256),
        ("qwen35.embedding_length", GGUF_TYPE_UINT32, E),
        ("qwen35.feed_forward_length", GGUF_TYPE_UINT32, F),
        ("qwen35.attention.head_count", GGUF_TYPE_UINT32, H),
        ("qwen35.attention.head_count_kv", GGUF_TYPE_UINT32, HK),
        ("qwen35.attention.key_length", GGUF_TYPE_UINT32, D),
        ("qwen35.rope.dimension_count", GGUF_TYPE_UINT32, n_rot),
        ("qwen35.rope.freq_base", GGUF_TYPE_FLOAT32, 10000000.0),
        ("qwen35.attention.layer_norm_rms_epsilon", GGUF_TYPE_FLOAT32, 1e-6),
        ("qwen35.ssm.conv_kernel", GGUF_TYPE_UINT32, conv_k),
        ("qwen35.ssm.state_size", GGUF_TYPE_UINT32, d_state),
        ("qwen35.ssm.group_count", GGUF_TYPE_UINT32, n_group),
        ("qwen35.ssm.time_step_rank", GGUF_TYPE_UINT32, dt_rank),
        ("qwen35.ssm.inner_size", GGUF_TYPE_UINT32, v_dim),
        ("qwen35.full_attention_interval", GGUF_TYPE_UINT32, 2),
        ("awzeal.quant.policy", GGUF_TYPE_STRING, "dense-v3-hadamard-ptq2-a32"),
        ("prism.hadamard.block_size", GGUF_TYPE_UINT32, 128),
        ("prism.hadamard.version", GGUF_TYPE_UINT32, 1),
        ("prism.hadamard.tied_output", GGUF_TYPE_BOOL, False),
        ("prism.hadamard.weight_names", GGUF_TYPE_ARRAY, (GGUF_TYPE_STRING, folded_names)),
        ("prism.hadamard.sign_widths", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, sign_widths)),
        ("prism.hadamard.sign_values", GGUF_TYPE_ARRAY, (GGUF_TYPE_INT32, sign_values)),
    ] + _make_vocab_kvs(V)

    _write_gguf(path, kvs, tensors)
    return path, deq, {k: v.astype(np.float32) for k, v in signs.items()}


def _ref_qwen35_forward(deq: Dict[str, np.ndarray], ids: List[int]) -> np.ndarray:
    H, HK, D, n_rot = 4, 2, 64, 64
    S, n_group, HV, CK = 64, 4, 4, 4
    KD, VD, CH = S * n_group, S * HV, 2 * S * n_group + S * HV
    eps, base = 1e-6, 10000000.0
    xs = [deq["token_embd.weight"][tid].copy() for tid in ids]
    T = len(ids)

    # Layer 0: Gated DeltaNet recurrent
    conv_state = np.zeros((CK - 1, CH), dtype=np.float32)
    ssm_state = np.zeros((HV, S, S), dtype=np.float32)
    conv_w = deq["blk.0.ssm_conv1d.weight"].reshape(CH, CK)
    for t in range(T):
        xn = _rmsnorm(xs[t], deq["blk.0.attn_norm.weight"], eps)
        qkv = deq["blk.0.attn_qkv.weight"] @ xn
        z = deq["blk.0.attn_gate.weight"] @ xn
        al = deq["blk.0.ssm_alpha.weight"] @ xn
        be = deq["blk.0.ssm_beta.weight"] @ xn

        win = np.vstack([conv_state, qkv[None, :]])  # [CK, CH]
        w_conv = _silu(np.sum(win * conv_w.T, axis=0))
        conv_state[:-1] = conv_state[1:]
        conv_state[-1] = qkv

        qv = w_conv[:KD].copy()
        kv = w_conv[KD : 2 * KD].copy()
        vv = w_conv[2 * KD :].copy()
        for h in range(n_group):
            qv[h * S : (h + 1) * S] = _l2norm(qv[h * S : (h + 1) * S], eps)
            kv[h * S : (h + 1) * S] = _l2norm(kv[h * S : (h + 1) * S], eps)

        o = np.zeros(VD, dtype=np.float32)
        for h in range(HV):
            q = qv[(h % n_group) * S : (h % n_group + 1) * S]
            k = kv[(h % n_group) * S : (h % n_group + 1) * S]
            v = vv[h * S : (h + 1) * S]
            beta = _sigmoid(float(be[h]))
            eg = math.exp(_softplus(float(al[h] + deq["blk.0.ssm_dt.bias"][h])) * float(deq["blk.0.ssm_a"][h]))
            ssm_state[h] *= eg
            delta = (v - ssm_state[h] @ k) * beta
            ssm_state[h] += np.outer(delta, k)
            oh = (ssm_state[h] @ q) / math.sqrt(S)
            oh = _rmsnorm(oh, deq["blk.0.ssm_norm.weight"], eps)
            oh = _silu(z[h * S : (h + 1) * S]) * oh
            o[h * S : (h + 1) * S] = oh

        xs[t] = xs[t] + (deq["blk.0.ssm_out.weight"] @ o)
        xn2 = _rmsnorm(xs[t], deq["blk.0.post_attention_norm.weight"], eps)
        g = _silu(deq["blk.0.ffn_gate.weight"] @ xn2) * (deq["blk.0.ffn_up.weight"] @ xn2)
        xs[t] = xs[t] + (deq["blk.0.ffn_down.weight"] @ g)

    # Layer 1: Full gated GQA attention
    k_cache, v_cache = [], []
    for t in range(T):
        xn = _rmsnorm(xs[t], deq["blk.1.attn_norm.weight"], eps)
        qf = deq["blk.1.attn_q.weight"] @ xn  # [H * 2*D]
        k = deq["blk.1.attn_k.weight"] @ xn
        v = deq["blk.1.attn_v.weight"] @ xn
        qh, gates = [], []
        for h in range(H):
            seg = qf[h * 2 * D : (h + 1) * 2 * D]
            q_part = _rmsnorm(seg[:D], deq["blk.1.attn_q_norm.weight"], eps)
            qh.append(_rope_neox(q_part, t, n_rot, base))
            gates.append(seg[D:])
        kh = []
        for h in range(HK):
            seg = _rmsnorm(k[h * D : (h + 1) * D], deq["blk.1.attn_k_norm.weight"], eps)
            kh.append(_rope_neox(seg, t, n_rot, base))
        k_cache.append(np.concatenate(kh).astype(np.float16).astype(np.float32))
        v_cache.append(v.astype(np.float16).astype(np.float32))
        o = np.zeros(H * D, dtype=np.float32)
        grp = H // HK
        for h in range(H):
            k_idx = h // grp
            scores = np.array(
                [float(np.dot(qh[h], k_cache[p][k_idx * D : (k_idx + 1) * D])) / math.sqrt(D) for p in range(t + 1)],
                dtype=np.float64,
            )
            scores -= np.max(scores)
            probs = np.exp(scores)
            probs /= np.sum(probs)
            oh = np.zeros(D, dtype=np.float32)
            for p in range(t + 1):
                oh += float(probs[p]) * v_cache[p][k_idx * D : (k_idx + 1) * D]
            sig_g = (1.0 / (1.0 + np.exp(-gates[h].astype(np.float64)))).astype(np.float32)
            o[h * D : (h + 1) * D] = oh * sig_g
        xs[t] = xs[t] + (deq["blk.1.attn_output.weight"] @ o)
        xn2 = _rmsnorm(xs[t], deq["blk.1.post_attention_norm.weight"], eps)
        g = _silu(deq["blk.1.ffn_gate.weight"] @ xn2) * (deq["blk.1.ffn_up.weight"] @ xn2)
        xs[t] = xs[t] + (deq["blk.1.ffn_down.weight"] @ g)

    x_out = _rmsnorm(xs[-1], deq["output_norm.weight"], eps)
    return (deq["token_embd.weight"] @ x_out).astype(np.float32)


def test_q4k_embed_dequant_exact(tmp_path: Path) -> None:
    so = _find_bonsai_lib()
    if so is None:
        pytest.skip("libawzeal_bonsai.so not built")
    gguf_path, deq = _build_qwen3_fixture(tmp_path / "q4k_embed.gguf", E=512, V=64, untied_output=False, q4k_layers=False)
    lib = _load_bonsai_ctypes(so)
    raw = gguf_path.read_bytes()
    model_buf = ctypes.create_string_buffer(raw, len(raw))
    arena = (ctypes.c_uint8 * (32 * 1024 * 1024))()
    lib.bz_set_gpu_hooks(None)
    assert lib.bz_init(ctypes.addressof(model_buf), len(raw), ctypes.addressof(arena), len(arena), 128) == 0

    ids = (ctypes.c_int32 * 64)(*range(64))
    out = np.zeros((64, 512), dtype=np.float32)
    rc = lib.bz_embed_ids(ids, 64, out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    assert rc == 512
    max_err = float(np.max(np.abs(out - deq["token_embd.weight"])))
    assert max_err < 1e-6, f"Q4_K dequant_row mismatch: max_err={max_err}"


def test_q4k_qwen35_tied_lm_head_parity(tmp_path: Path) -> None:
    so = _find_bonsai_lib()
    if so is None:
        pytest.skip("libawzeal_bonsai.so not built")
    gguf_path, deq, _ = _build_qwen35_omni_fixture(tmp_path / "qwen35_q4k_tied.gguf")
    lib = _load_bonsai_ctypes(so)
    raw = gguf_path.read_bytes()
    model_buf = ctypes.create_string_buffer(raw, len(raw))
    arena = (ctypes.c_uint8 * (32 * 1024 * 1024))()
    lib.bz_set_gpu_hooks(None)
    lib.bz_threads(1)
    assert lib.bz_init(ctypes.addressof(model_buf), len(raw), ctypes.addressof(arena), len(arena), 128) == 0

    # Prefill T=5 + decode T=1 (exercises tied Q4_K lm_head & embedding + GDN + PTQ2_A32)
    prompt = [1, 5, 12, 23, 37]
    c_pf = (ctypes.c_int32 * len(prompt))(*prompt)
    lg_pf_ptr = lib.bz_eval(c_pf, len(prompt), 0, 1)
    assert lg_pf_ptr
    lg_pf = np.ctypeslib.as_array(lg_pf_ptr, shape=(64,)).copy()
    ref_pf = _ref_qwen35_forward(deq, prompt)
    assert _cos_sim(lg_pf, ref_pf) > 0.998
    assert int(np.argmax(lg_pf)) == int(np.argmax(ref_pf))

    nxt = [41]
    c_dec = (ctypes.c_int32 * 1)(*nxt)
    lg_dec_ptr = lib.bz_eval(c_dec, 1, len(prompt), 1)
    assert lg_dec_ptr
    lg_dec = np.ctypeslib.as_array(lg_dec_ptr, shape=(64,)).copy()
    ref_dec = _ref_qwen35_forward(deq, prompt + nxt)
    assert _cos_sim(lg_dec, ref_dec) > 0.998
    assert int(np.argmax(lg_dec)) == int(np.argmax(ref_dec))

    # Candidate subset scoring parity on tied Q4_K lm_head
    lib.bz_reset()
    cands = [0, 3, 17, 31, 63]
    c_cands = (ctypes.c_int32 * len(cands))(*cands)
    sub_scores = np.zeros(len(cands), dtype=np.float32)
    c_all = (ctypes.c_int32 * (len(prompt) + 1))(*(prompt + nxt))
    rc_sub = lib.bz_eval_subset(
        c_all, len(prompt) + 1, 0, c_cands, len(cands), sub_scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
    )
    assert rc_sub == len(cands)
    assert np.allclose(sub_scores, lg_dec[cands], atol=1e-5)

    # Multi-threaded (4 threads) bit-exact parity vs 1 thread
    lib.bz_reset()
    lib.bz_threads(4)
    workers = [threading.Thread(target=lib.bz_worker, args=(tid,), daemon=True) for tid in range(1, 4)]
    for w in workers:
        w.start()
    try:
        lg_mt_ptr = lib.bz_eval(c_all, len(prompt) + 1, 0, 1)
        assert lg_mt_ptr
        lg_mt = np.ctypeslib.as_array(lg_mt_ptr, shape=(64,)).copy()
    finally:
        lib.bz_threads(1)
        for w in workers:
            w.join(timeout=2.0)
    assert np.allclose(lg_mt, lg_dec, atol=1e-6)


def test_q4k_untied_output_and_layer_weights_parity(tmp_path: Path) -> None:
    so = _find_bonsai_lib()
    if so is None:
        pytest.skip("libawzeal_bonsai.so not built")
    gguf_path, deq = _build_qwen3_fixture(
        tmp_path / "qwen3_q4k_untied.gguf", E=512, F=512, V=64, untied_output=True, q4k_layers=True
    )
    lib = _load_bonsai_ctypes(so)
    raw = gguf_path.read_bytes()
    model_buf = ctypes.create_string_buffer(raw, len(raw))
    arena = (ctypes.c_uint8 * (32 * 1024 * 1024))()
    lib.bz_set_gpu_hooks(None)
    lib.bz_threads(1)
    assert lib.bz_init(ctypes.addressof(model_buf), len(raw), ctypes.addressof(arena), len(arena), 128) == 0

    # Batched T=6 exercises batched mm_q4k_rows on attn_q and ffn_down + T=1 on untied Q4_K output.weight
    prompt = [1, 7, 14, 21, 28, 35]
    c_ids = (ctypes.c_int32 * len(prompt))(*prompt)
    lg_ptr = lib.bz_eval(c_ids, len(prompt), 0, 1)
    assert lg_ptr
    got = np.ctypeslib.as_array(lg_ptr, shape=(64,)).copy()
    ref = _ref_qwen3_forward(deq, prompt)
    assert _cos_sim(got, ref) > 0.998
    assert int(np.argmax(got)) == int(np.argmax(ref))


def test_q4k_rejects_non_multiple_of_256(tmp_path: Path) -> None:
    so = _find_bonsai_lib()
    if so is None:
        pytest.skip("libawzeal_bonsai.so not built")
    gguf_path, _ = _build_qwen3_fixture(
        tmp_path / "q4k_bad_k128.gguf", E=128, F=256, V=64, embd_type=TYPE_Q4_K, untied_output=False, q4k_layers=False
    )
    lib = _load_bonsai_ctypes(so)
    raw = gguf_path.read_bytes()
    model_buf = ctypes.create_string_buffer(raw, len(raw))
    arena = (ctypes.c_uint8 * (16 * 1024 * 1024))()
    lib.bz_set_gpu_hooks(None)
    rc = lib.bz_init(ctypes.addressof(model_buf), len(raw), ctypes.addressof(arena), len(arena), 128)
    assert rc == -5, f"Expected E_SHAPE (-5) for Q4_K K=128, got rc={rc}"


def test_docker_entrypoint_aitherbits_4b_omni(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Verify preset & alias resolution against a dummy cached file (SKIP_SHA256=1)
    cached = tmp_path / "AitherBits-4B-v3-Hadamard-PTQ2_A32.gguf"
    cached.write_bytes(b"GGUF")
    monkeypatch.setenv("SKIP_SHA256", "1")
    for spec in ("aitherbits-4b-omni", "aitherbits-4b-v3-omni", "bits"):
        p, alias, engine = entrypoint._ensure_model(spec, tmp_path)
        assert p == cached
        assert alias == "aitherbits-4b-v3-omni"
        assert engine == "bonsai"

    # CPU command wiring: LORA + ARENA_MB supported, MMPROJ & AUDIO_PROJ warn safely without crashing
    cmd_cpu, backend_cpu, warns_cpu, api_key = entrypoint._build_bonsai_cmd(
        python_exe="/usr/bin/python3",
        serve_py=Path("/opt/awzeal/awzeal_serve.py"),
        bonsai_so=Path("/opt/awzeal/out-bonsai/libawzeal_bonsai.so"),
        cuda_so=Path("/opt/awzeal/out-bonsai/libawzeal_cuda.so"),
        model_path=cached,
        alias="aitherbits-4b-v3-omni",
        host="0.0.0.0",
        port=18000,
        ctx=4096,
        slots=1,
        threads=4,
        gpu_permille=1000,
        use_cuda=False,
        env={
            "LORA": "a=/models/a.gguf, /models/b.gguf",
            "MMPROJ": "/models/mmproj.gguf",
            "AUDIO_PROJ": "/models/audio.audioproj.gguf",
            "ARENA_MB": "768",
        },
    )
    assert backend_cpu == "CPU (4 threads)"
    assert api_key is None
    assert "--no-auth" in cmd_cpu
    assert "--cuda-lib" not in cmd_cpu
    assert "--mmproj" not in cmd_cpu
    assert ["--lora", "a=/models/a.gguf"] == cmd_cpu[cmd_cpu.index("--lora") : cmd_cpu.index("--lora") + 2]
    assert "/models/b.gguf" in cmd_cpu
    assert ["--arena-mb", "768"] == cmd_cpu[cmd_cpu.index("--arena-mb") : cmd_cpu.index("--arena-mb") + 2]
    assert any("MMPROJ" in w for w in warns_cpu)
    assert any("AUDIO_PROJ" in w for w in warns_cpu)

    # CUDA command wiring: MMPROJ is forwarded on CUDA
    cmd_cuda, backend_cuda, warns_cuda, _ = entrypoint._build_bonsai_cmd(
        python_exe="/usr/bin/python3",
        serve_py=Path("/opt/awzeal/awzeal_serve.py"),
        bonsai_so=Path("/opt/awzeal/out-bonsai/libawzeal_bonsai.so"),
        cuda_so=Path("/opt/awzeal/out-bonsai/libawzeal_cuda.so"),
        model_path=cached,
        alias="aitherbits-4b-v3-omni",
        host="0.0.0.0",
        port=18000,
        ctx=4096,
        slots=1,
        threads=4,
        gpu_permille=1000,
        use_cuda=True,
        env={"MMPROJ": "/models/mmproj.gguf"},
    )
    assert backend_cuda.startswith("CUDA")
    assert ["--mmproj", "/models/mmproj.gguf"] == cmd_cuda[cmd_cuda.index("--mmproj") : cmd_cuda.index("--mmproj") + 2]
    assert not warns_cuda


def test_qwen3_q4k_tied_embd_and_ptq2_a32_cpu_parity(tmp_path: Path) -> None:
    """Build a synthetic dense qwen3 GGUF with TYPE_Q4_K tied token_embd/output + Hadamard PTQ2_A32
    and verify CPU parity."""
    lib_path = _find_bonsai_lib()
    if lib_path is None:
        pytest.skip("libawzeal_bonsai.so not built")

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

    wq_raw, _wq_deq = _make_ptq2(H * D, E)
    wk_raw, _wk_deq = _make_ptq2(HK * D, E)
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

    lib = _load_bonsai_ctypes(lib_path)
    lib.bz_set_gpu_hooks(None)
    lib.bz_threads(1)
    rc = int(lib.bz_init(ctypes.addressof(model_buf), len(model_bytes), ctypes.addressof(arena_buf), arena_sz, 256))
    assert rc == 0, f"bz_init failed rc={rc}"

    tok_id = 7
    ids1 = (ctypes.c_int32 * 1)(tok_id)
    got_emb = np.zeros(E, dtype=np.float32)
    assert int(lib.bz_embed_ids(ids1, 1, got_emb.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))) == E
    max_emb_err = float(np.max(np.abs(got_emb - emb_deq[tok_id])))
    assert max_emb_err < 1e-5, f"Q4_K embed max_err={max_emb_err}"

    logits_ptr = lib.bz_eval(ids1, 1, 0, 1)
    assert logits_ptr
    got_logits = np.ctypeslib.as_array(logits_ptr, shape=(V,)).copy()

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

    cos = _cos_sim(got_logits, ref_logits)
    assert cos > 0.999, f"Q4_K+PTQ2_A32 forward cos_sim={cos}"
    assert int(np.argmax(got_logits)) == int(np.argmax(ref_logits))
