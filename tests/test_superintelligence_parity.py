#!/usr/bin/env python3
"""Parity and integration test suite for the native `superintelligence` engine in awzeal-core / awzeal-d.

Uses pure Python stdlib so both `python3` and `python3.11` can run it without third-party dependencies.
"""
from __future__ import annotations

import ctypes
import json
import math
import random
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = REPO_ROOT / "build" / "libawzeal_superintelligence.so"
BIN_PATH = REPO_ROOT / "rust" / "awzeal-d" / "target" / "release" / "awzeal-d"
MODEL_DIR = Path("/srv/aither-models/superintelligence-1")
Q8_GGUF = MODEL_DIR / "Superintelligence-1-Q8_0.gguf"
Q4_GGUF = MODEL_DIR / "Superintelligence-1-Q4_K_M.gguf"
F16_GGUF = MODEL_DIR / "Superintelligence-1-F16.gguf"


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _write_gguf_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    buf.extend(struct.pack("<Q", len(b)))
    buf.extend(b)


def _rand_mat(rng: random.Random, rows: int, cols: int, scale: float) -> list[list[float]]:
    return [[rng.gauss(0.0, scale) for _ in range(cols)] for _ in range(rows)]


def _rand_vec(rng: random.Random, n: int, base: float, scale: float) -> list[float]:
    return [base + rng.gauss(0.0, scale) for _ in range(n)]


def _write_synthetic_si_gguf(
    out_path: Path,
    *,
    mhc_streams: int = 0,
    attn_res_block_size: int = 0,
    n_layer: int = 4,
    d_model: int = 32,
    n_head: int = 4,
    n_head_kv: int = 2,
    d_ff: int = 64,
    n_vocab: int = 64,
    max_ctx: int = 64,
    elementwise_gate: bool = False,
) -> dict:
    """Write a minimal deterministic `superintelligence` F32 GGUF and return weights for pure-Python check."""
    rng = random.Random(42)
    head_dim = d_model // n_head
    n_kv = n_head_kv * head_dim

    kvs = [
        ("general.architecture", 8, "superintelligence"),
        ("general.name", 8, "Synthetic-SI-Test"),
        ("superintelligence.block_count", 4, n_layer),
        ("superintelligence.context_length", 4, max_ctx),
        ("superintelligence.embedding_length", 4, d_model),
        ("superintelligence.feed_forward_length", 4, d_ff),
        ("superintelligence.attention.head_count", 4, n_head),
        ("superintelligence.attention.head_count_kv", 4, n_head_kv),
        ("superintelligence.vocab_size", 4, n_vocab),
        ("superintelligence.rope.dimension_count", 4, head_dim),
        ("superintelligence.attention.layer_norm_rms_epsilon", 6, 1e-6),
        ("superintelligence.rope.freq_base", 6, 100000.0),
        ("superintelligence.rope.freq_base_swa", 6, 10000.0),
        ("superintelligence.attention.sliding_window", 4, 16),
        ("superintelligence.final_logit_softcapping", 6, 30.0),
        ("tokenizer.ggml.model", 8, "llama"),
        ("tokenizer.ggml.bos_token_id", 4, 1),
        ("tokenizer.ggml.eos_token_id", 4, 2),
        ("tokenizer.ggml.eot_token_id", 4, 3),
        ("tokenizer.ggml.add_bos_token", 7, False),
    ]
    if attn_res_block_size > 0:
        kvs.append(("superintelligence.attn_res_block_size", 4, attn_res_block_size))
    if mhc_streams > 0:
        kvs.append(("superintelligence.mhc_streams", 4, mhc_streams))

    tokens = ["<unk>", "<s>", "<|endoftext|>", "<|end|>", "<|system|>", "<|user|>", "<|assistant|>"]
    for i in range(len(tokens), n_vocab):
        tokens.append(chr(ord("a") + (i % 26)) if i < len(tokens) + 26 else f"tok{i}")
    tok_types = [2, 3, 3, 3, 3, 3, 3] + [1] * (n_vocab - 7)
    scores = [0.0] * 7 + [-float(i) for i in range(n_vocab - 7)]

    tensors: list[tuple[str, tuple[int, ...], list[float]]] = []
    weights: dict = {}

    def add_mat(name: str, rows: int, cols: int, scale: float = 0.05):
        m = _rand_mat(rng, rows, cols, scale)
        flat = [v for row in m for v in row]
        tensors.append((name, (cols, rows), flat))  # GGML dims are [cols, rows]
        weights[name] = m

    def add_vec(name: str, n: int, base: float = 0.0, scale: float = 0.05):
        v = _rand_vec(rng, n, base, scale)
        tensors.append((name, (n,), v))
        weights[name] = v

    add_mat("token_embd.weight", n_vocab, d_model, 0.1)
    add_vec("output_norm.weight", d_model, 1.0, 0.02)
    if attn_res_block_size > 0:
        add_vec("output_res_query.weight", d_model, 0.0, 0.05)

    for il in range(n_layer):
        add_vec(f"blk.{il}.attn_norm.weight", d_model, 1.0, 0.02)
        add_mat(f"blk.{il}.attn_q.weight", d_model, d_model)
        add_mat(f"blk.{il}.attn_k.weight", n_kv, d_model)
        add_mat(f"blk.{il}.attn_v.weight", n_kv, d_model)
        add_mat(f"blk.{il}.attn_output.weight", d_model, d_model)
        add_vec(f"blk.{il}.attn_q_norm.weight", head_dim, 1.0, 0.02)
        add_vec(f"blk.{il}.attn_k_norm.weight", head_dim, 1.0, 0.02)
        gate_out = d_model if elementwise_gate else n_head
        add_mat(f"blk.{il}.attn_gate.weight", gate_out, d_model)
        if il > 0:
            add_vec(f"blk.{il}.attn_vres_lambda.weight", 1, 0.0, 0.5)
        add_vec(f"blk.{il}.post_attention_norm.weight", d_model, 1.0, 0.02)
        add_vec(f"blk.{il}.ffn_norm.weight", d_model, 1.0, 0.02)
        add_mat(f"blk.{il}.ffn_gate.weight", d_ff, d_model)
        add_mat(f"blk.{il}.ffn_up.weight", d_ff, d_model)
        add_mat(f"blk.{il}.ffn_down.weight", d_model, d_ff)
        add_vec(f"blk.{il}.post_ffw_norm.weight", d_model, 1.0, 0.02)
        if attn_res_block_size > 0:
            add_vec(f"blk.{il}.attn_res_query.weight", d_model, 0.0, 0.05)
            add_vec(f"blk.{il}.ffn_res_query.weight", d_model, 0.0, 0.05)

    extra_kv_cnt = 4
    hdr = bytearray()
    hdr.extend(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs) + extra_kv_cnt))
    for k, vt, v in kvs:
        _write_gguf_str(hdr, k)
        hdr.extend(struct.pack("<I", vt))
        if vt == 4:
            hdr.extend(struct.pack("<I", int(v)))
        elif vt == 6:
            hdr.extend(struct.pack("<f", float(v)))
        elif vt == 7:
            hdr.extend(struct.pack("<B", 1 if v else 0))
        elif vt == 8:
            _write_gguf_str(hdr, str(v))
    _write_gguf_str(hdr, "superintelligence.attention.sliding_window_pattern")
    hdr.extend(struct.pack("<IIQ", 9, 7, n_layer))
    for il in range(n_layer):
        hdr.extend(struct.pack("<B", 1 if (il + 1) % 4 != 0 else 0))
    _write_gguf_str(hdr, "tokenizer.ggml.tokens")
    hdr.extend(struct.pack("<IIQ", 9, 8, len(tokens)))
    for t in tokens:
        _write_gguf_str(hdr, t)
    _write_gguf_str(hdr, "tokenizer.ggml.scores")
    hdr.extend(struct.pack("<IIQ", 9, 6, len(scores)))
    for s in scores:
        hdr.extend(struct.pack("<f", s))
    _write_gguf_str(hdr, "tokenizer.ggml.token_type")
    hdr.extend(struct.pack("<IIQ", 9, 5, len(tok_types)))
    for tt in tok_types:
        hdr.extend(struct.pack("<i", tt))

    data_buf = bytearray()
    for name, dims, flat in tensors:
        raw = struct.pack(f"<{len(flat)}f", *flat)
        off = len(data_buf)
        data_buf.extend(raw)
        pad = (32 - (len(data_buf) % 32)) % 32
        data_buf.extend(b"\x00" * pad)

        _write_gguf_str(hdr, name)
        hdr.extend(struct.pack("<I", len(dims)))
        for d in dims:
            hdr.extend(struct.pack("<Q", d))
        hdr.extend(struct.pack("<IQ", 0, off))

    hdr_pad = (32 - (len(hdr) % 32)) % 32
    hdr.extend(b"\x00" * hdr_pad)
    out_path.write_bytes(bytes(hdr) + bytes(data_buf))
    return weights


def _py_si_forward(
    weights: dict,
    tok_ids: list[int],
    *,
    n_layer: int,
    d_model: int,
    n_head: int,
    n_head_kv: int,
    attn_res_block_size: int,
) -> list[float]:
    head_dim = d_model // n_head
    n_rep = n_head // n_head_kv
    T = len(tok_ids)
    eps = 1e-6

    def dot(a: list[float], b: list[float]) -> float:
        return sum(x * y for x, y in zip(a, b))

    def matvec(W: list[list[float]], x: list[float]) -> list[float]:
        return [dot(row, x) for row in W]

    def rms(x: list[float], w: list[float] | None = None) -> list[float]:
        inv = 1.0 / math.sqrt(sum(v * v for v in x) / len(x) + eps)
        if w is None:
            return [v * inv for v in x]
        return [v * inv * wi for v, wi in zip(x, w)]

    def rope(vec: list[float], pos: int, theta: float, n_h: int) -> list[float]:
        out = vec[:]
        half = head_dim // 2
        for h in range(n_h):
            off = h * head_dim
            for i in range(half):
                ang = pos / (theta ** (2.0 * i / head_dim))
                c, s = math.cos(ang), math.sin(ang)
                x0, x1 = vec[off + i], vec[off + i + half]
                out[off + i] = x0 * c - x1 * s
                out[off + i + half] = x1 * c + x0 * s
        return out

    def attn_res(blocks: list[list[list[float]]], partial: list[list[float]] | None, q: list[float]) -> list[list[float]]:
        srcs = blocks + ([partial] if partial is not None else [])
        if len(srcs) == 1:
            return [row[:] for row in srcs[0]]
        res = []
        for t in range(T):
            logits = [dot(rms(src[t]), q) for src in srcs]
            mx = max(logits)
            exps = [math.exp(l - mx) for l in logits]
            s = sum(exps)
            alphas = [e / s for e in exps]
            mixed = [0.0] * d_model
            for a, src in zip(alphas, srcs):
                for d in range(d_model):
                    mixed[d] += a * src[t][d]
            res.append(mixed)
        return res

    x = [weights["token_embd.weight"][tid][:] for tid in tok_ids]
    blocks = [x] if attn_res_block_size > 0 else None
    partial = None
    v0 = None

    for il in range(n_layer):
        is_swa = (il + 1) % 4 != 0
        theta = 10000.0 if is_swa else 100000.0
        src = attn_res(blocks, partial, weights[f"blk.{il}.attn_res_query.weight"]) if blocks is not None else x
        h_in = [rms(src[t], weights[f"blk.{il}.attn_norm.weight"]) for t in range(T)]
        qs = [matvec(weights[f"blk.{il}.attn_q.weight"], h_in[t]) for t in range(T)]
        ks = [matvec(weights[f"blk.{il}.attn_k.weight"], h_in[t]) for t in range(T)]
        vs = [matvec(weights[f"blk.{il}.attn_v.weight"], h_in[t]) for t in range(T)]

        if il == 0:
            v0 = [row[:] for row in vs]
        else:
            lam = 1.0 / (1.0 + math.exp(-weights[f"blk.{il}.attn_vres_lambda.weight"][0]))
            for t in range(T):
                vs[t] = [(1.0 - lam) * vs[t][i] + lam * v0[t][i] for i in range(len(vs[t]))]

        qn = weights[f"blk.{il}.attn_q_norm.weight"]
        kn = weights[f"blk.{il}.attn_k_norm.weight"]
        for t in range(T):
            q_normed = []
            for h in range(n_head):
                q_normed.extend(rms(qs[t][h * head_dim : (h + 1) * head_dim], qn))
            qs[t] = rope(q_normed, t, theta, n_head)
            k_normed = []
            for hk in range(n_head_kv):
                k_normed.extend(rms(ks[t][hk * head_dim : (hk + 1) * head_dim], kn))
            ks[t] = rope(k_normed, t, theta, n_head_kv)

        ys = []
        for t in range(T):
            k_start = max(0, t - 15) if is_swa else 0
            yt = [0.0] * d_model
            for h in range(n_head):
                hk = h // n_rep
                qh = qs[t][h * head_dim : (h + 1) * head_dim]
                sc = [dot(qh, ks[pk][hk * head_dim : (hk + 1) * head_dim]) / math.sqrt(head_dim) for pk in range(k_start, t + 1)]
                mx = max(sc)
                exps = [math.exp(v - mx) for v in sc]
                sm = sum(exps)
                probs = [e / sm for e in exps]
                for ki, pk in enumerate(range(k_start, t + 1)):
                    a = probs[ki]
                    vh = vs[pk][hk * head_dim : (hk + 1) * head_dim]
                    for d in range(head_dim):
                        yt[h * head_dim + d] += a * vh[d]
            g_raw = matvec(weights[f"blk.{il}.attn_gate.weight"], h_in[t])
            g = [1.0 / (1.0 + math.exp(-v)) for v in g_raw]
            if len(g) == n_head:
                for h in range(n_head):
                    for d in range(head_dim):
                        yt[h * head_dim + d] *= g[h]
            else:
                yt = [yv * gv for yv, gv in zip(yt, g)]
            ao = rms(matvec(weights[f"blk.{il}.attn_output.weight"], yt), weights[f"blk.{il}.post_attention_norm.weight"])
            ys.append(ao)

        if blocks is not None:
            if partial is None:
                partial = [row[:] for row in ys]
            else:
                partial = [[a + b for a, b in zip(pa, pb)] for pa, pb in zip(partial, ys)]
            ffn_inp = attn_res(blocks, partial, weights[f"blk.{il}.ffn_res_query.weight"])
        else:
            ffn_inp = [[a + b for a, b in zip(xa, yb)] for xa, yb in zip(x, ys)]

        ffn_outs = []
        for t in range(T):
            fn = rms(ffn_inp[t], weights[f"blk.{il}.ffn_norm.weight"])
            fg = matvec(weights[f"blk.{il}.ffn_gate.weight"], fn)
            fu = matvec(weights[f"blk.{il}.ffn_up.weight"], fn)
            fmid = [(g / (1.0 + math.exp(-g))) * u for g, u in zip(fg, fu)]
            fo = rms(matvec(weights[f"blk.{il}.ffn_down.weight"], fmid), weights[f"blk.{il}.post_ffw_norm.weight"])
            ffn_outs.append(fo)

        if blocks is not None:
            partial = [[a + b for a, b in zip(pa, pb)] for pa, pb in zip(partial, ffn_outs)]
            if (il + 1) % attn_res_block_size == 0 and (il + 1) < n_layer:
                blocks.append(partial)
                partial = None
        else:
            x = [[a + b for a, b in zip(fa, fb)] for fa, fb in zip(ffn_inp, ffn_outs)]

    final_x = attn_res(blocks, partial, weights["output_res_query.weight"]) if blocks is not None else x
    normed = rms(final_x[-1], weights["output_norm.weight"])
    logits = matvec(weights["token_embd.weight"], normed)
    return [30.0 * math.tanh(v / 30.0) for v in logits]


def _load_c_lib():
    assert LIB_PATH.is_file(), f"Missing {LIB_PATH}; run `make superintelligence`"
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.si_create.restype = ctypes.c_void_p
    lib.si_create.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.si_destroy.argtypes = [ctypes.c_void_p]
    for fn in ("si_n_vocab", "si_n_embd", "si_n_layer", "si_n_head", "si_n_head_kv", "si_max_ctx", "si_n_slots", "si_attn_res_block_size", "si_sliding_window"):
        getattr(lib, fn).restype = ctypes.c_int64
        getattr(lib, fn).argtypes = [ctypes.c_void_p]
    lib.si_logit_softcap.restype = ctypes.c_float
    lib.si_logit_softcap.argtypes = [ctypes.c_void_p]
    lib.si_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.si_slot_pos.restype = ctypes.c_int
    lib.si_slot_pos.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.si_prefill_chunk.restype = ctypes.c_int
    lib.si_prefill_chunk.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.si_batch_decode.restype = ctypes.c_int
    lib.si_batch_decode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float)]
    return lib


def test_c_engine_and_multislot_parity():
    lib = _load_c_lib()
    # Prompt: "<|system|>Reasoning effort: none<|end|><|user|>What is 2 + 2?<|end|><|assistant|>"
    prompt_ids = [32006, 830, 1658, 292, 7225, 29901, 5642, 32007, 32010, 1724, 338, 29871, 29906, 718, 29871, 29906, 29973, 32007, 32001]
    # Exact PyTorch reference greedy continuation: '<think></think>\n\n2 + 2 = 4'
    expected_prefix = [529, 386, 682, 2565, 386, 682, 29958, 13, 13, 29906, 718, 29871, 29906, 353, 29871, 29946]

    for gguf in (F16_GGUF, Q8_GGUF, Q4_GGUF):
        assert gguf.is_file(), f"Missing GGUF: {gguf}"
        err = ctypes.create_string_buffer(512)
        m = lib.si_create(str(gguf).encode(), 2048, 4, 4, err, 512)
        assert m, f"si_create failed for {gguf.name}: {err.value.decode()}"
        try:
            assert lib.si_n_vocab(m) == 32064
            assert lib.si_n_embd(m) == 512
            assert lib.si_n_layer(m) == 20
            assert lib.si_n_head(m) == 8
            assert lib.si_n_head_kv(m) == 2
            assert lib.si_max_ctx(m) == 2048
            assert lib.si_n_slots(m) == 4
            assert lib.si_sliding_window(m) == 1024
            assert abs(lib.si_logit_softcap(m) - 30.0) < 1e-4

            nv = lib.si_n_vocab(m)
            c_logits = (ctypes.c_float * nv)()
            c_ids = (ctypes.c_int32 * len(prompt_ids))(*prompt_ids)
            t1 = lib.si_prefill_chunk(m, 0, c_ids, 0, len(prompt_ids), 1, c_logits)
            assert t1 == expected_prefix[0], f"{gguf.name}: first token {t1} != {expected_prefix[0]}"

            # Multi-slot concurrent batch decode test: slot 0 and slot 1 interleaved
            slot1_ids = [32006, 830, 1658, 292, 7225, 29901, 5642, 32007, 32010, 15043, 32007, 32001]
            c_ids1 = (ctypes.c_int32 * len(slot1_ids))(*slot1_ids)
            s1_t1 = lib.si_prefill_chunk(m, 1, c_ids1, 0, len(slot1_ids), 1, None)
            assert s1_t1 >= 0

            gen0 = [t1]
            cur0, cur1 = t1, s1_t1
            pos0, pos1 = len(prompt_ids), len(slot1_ids)
            slots_b = (ctypes.c_int32 * 2)(0, 1)
            toks_b = (ctypes.c_int32 * 2)()
            pos_b = (ctypes.c_int32 * 2)()
            out_g = (ctypes.c_int32 * 2)()
            for _ in range(len(expected_prefix) - 1):
                toks_b[0], toks_b[1] = cur0, cur1
                pos_b[0], pos_b[1] = pos0, pos1
                rc = lib.si_batch_decode(m, 2, slots_b, toks_b, pos_b, out_g, None)
                assert rc == 0
                cur0, cur1 = int(out_g[0]), int(out_g[1])
                gen0.append(cur0)
                pos0 += 1
                pos1 += 1
            assert gen0 == expected_prefix, f"{gguf.name}: {gen0} != {expected_prefix}"
            assert lib.si_slot_pos(m, 0) == len(prompt_ids) + len(expected_prefix) - 1
            assert lib.si_slot_pos(m, 1) == len(slot1_ids) + len(expected_prefix) - 1
            print(f"[PASS] C engine + multi-slot greedy parity: {gguf.name} ({len(gen0)}/16 tokens exact)")
        finally:
            lib.si_destroy(m)


def test_synthetic_block_attnres_and_mhc_fail_closed():
    lib = _load_c_lib()
    with tempfile.TemporaryDirectory(prefix="si_synth_") as td:
        td_path = Path(td)
        # 1. Block AttnRes (block_size=2, 4 layers) + elementwise g_proj parity vs pure-Python ref
        ares_gguf = td_path / "synth_ares.gguf"
        weights = _write_synthetic_si_gguf(
            ares_gguf,
            mhc_streams=0,
            attn_res_block_size=2,
            n_layer=4,
            d_model=32,
            n_head=4,
            n_head_kv=2,
            d_ff=64,
            n_vocab=64,
            max_ctx=64,
            elementwise_gate=True,
        )
        toks = [4, 7, 12, 19, 25, 31]
        ref_logits = _py_si_forward(
            weights, toks, n_layer=4, d_model=32, n_head=4, n_head_kv=2, attn_res_block_size=2
        )
        err = ctypes.create_string_buffer(512)
        m = lib.si_create(str(ares_gguf).encode(), 64, 2, 1, err, 512)
        assert m, f"si_create synthetic BlockAttnRes failed: {err.value.decode()}"
        try:
            assert lib.si_attn_res_block_size(m) == 2
            c_logits = (ctypes.c_float * 64)()
            c_toks = (ctypes.c_int32 * len(toks))(*toks)
            g = lib.si_prefill_chunk(m, 0, c_toks, 0, len(toks), 1, c_logits)
            c_arr = [float(c_logits[i]) for i in range(64)]
            dot_rv = sum(a * b for a, b in zip(ref_logits, c_arr))
            norm_r = math.sqrt(sum(a * a for a in ref_logits))
            norm_c = math.sqrt(sum(a * a for a in c_arr))
            cos = dot_rv / (norm_r * norm_c)
            max_diff = max(abs(a - b) for a, b in zip(ref_logits, c_arr))
            assert cos > 0.99999 and max_diff < 1e-3, f"BlockAttnRes mismatch: cos={cos} max_diff={max_diff}"
            ref_arg = max(range(64), key=lambda i: ref_logits[i])
            assert g == ref_arg, f"argmax {g} != {ref_arg}"
            print(f"[PASS] BlockAttnRes + elementwise g_proj parity: cos={cos:.6f} max_diff={max_diff:.6e}")
        finally:
            lib.si_destroy(m)

        # 2. Fail-closed on superintelligence.mhc_streams > 0
        mhc_gguf = td_path / "synth_mhc.gguf"
        _write_synthetic_si_gguf(mhc_gguf, mhc_streams=4)
        err = ctypes.create_string_buffer(512)
        m_bad = lib.si_create(str(mhc_gguf).encode(), 64, 1, 1, err, 512)
        assert not m_bad, "si_create MUST fail closed when mhc_streams > 0"
        msg = err.value.decode()
        assert "mhc_streams" in msg, f"unexpected mhc_streams error: {msg}"
        print(f"[PASS] C engine fail-closed on mhc_streams=4: {msg}")

        if BIN_PATH.is_file():
            proc = subprocess.run(
                [str(BIN_PATH), "--gguf", str(mhc_gguf), "--lib", str(LIB_PATH), "--disable-nvml", "--port", str(_free_port())],
                capture_output=True,
                text=True,
                timeout=15,
            )
            assert proc.returncode != 0, "awzeal-d MUST fail closed on mhc_streams > 0"
            combined = proc.stdout + proc.stderr
            assert "mhc_streams" in combined, f"awzeal-d stderr missing mhc_streams: {combined}"
            print("[PASS] awzeal-d fail-closed on mhc_streams=4")


def _http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers)
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
        return json.loads(resp.read().decode("utf-8"))


def _http_sse(url: str, payload: dict) -> tuple[list[dict], bool]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    chunks = []
    saw_done = False
    with urllib.request.urlopen(req, timeout=30) as resp:
        assert resp.status == 200
        for raw_line in resp:
            line = raw_line.decode("utf-8").strip()
            if not line.startswith("data:"):
                continue
            body = line[5:].strip()
            if body == "[DONE]":
                saw_done = True
                break
            chunks.append(json.loads(body))
    return chunks, saw_done


def test_awzeal_d_server_e2e():
    assert BIN_PATH.is_file(), f"Missing {BIN_PATH}; build awzeal-d first"
    for gguf, model_id in ((Q8_GGUF, "superintelligence-1-q8"), (Q4_GGUF, "superintelligence-1-q4")):
        port = _free_port()
        proc = subprocess.Popen(
            [
                str(BIN_PATH),
                "--host", "127.0.0.1",
                "--port", str(port),
                "--max-ctx", "2048",
                "--n-slots", "4",
                "--interactive-slots", "1",
                "--kv-quant", "fp16",
                "--model-id", model_id,
                "--extra-aliases", "superintelligence-1,aithercore-nano-73m",
                "--gguf", str(gguf),
                "--lib", str(LIB_PATH),
                "--disable-nvml",
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        base = f"http://127.0.0.1:{port}"
        try:
            deadline = time.time() + 20.0
            health = None
            while time.time() < deadline:
                try:
                    health = _http_json(f"{base}/health")
                    break
                except Exception:
                    if proc.poll() is not None:
                        out, err = proc.communicate(timeout=2)
                        raise AssertionError(f"awzeal-d exited early ({proc.returncode}): {out}\n{err}")
                    time.sleep(0.2)
            assert health is not None, "timed out waiting for /health"
            assert health["status"] == "ok"
            assert health["engine"] == "awzeal-superintelligence"
            assert health["model"] == model_id
            assert health["gguf"] == gguf.name
            assert health["kv_quant"] == "fp16"
            assert health["cuda_graph"] is False
            assert health["dflash2_ready"] is False
            assert health["mtp_ready"] is False

            models = _http_json(f"{base}/v1/models")
            ids = [m["id"] for m in models["data"]]
            assert model_id in ids and "superintelligence-1" in ids and "aithercore-nano-73m" in ids

            # 1. Non-streaming with enable_thinking=false -> Reasoning effort: none
            r1 = _http_json(
                f"{base}/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            msg1 = r1["choices"][0]["message"]
            assert "4" in msg1["content"], f"unexpected content for 2+2: {r1}"
            assert "<|end|>" not in msg1["content"]
            assert r1["choices"][0]["finish_reason"] in ("stop", "length")

            # 2. Streaming SSE with Reasoning effort: medium + <|end|> stop
            chunks, saw_done = _http_sse(
                f"{base}/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {"role": "system", "content": "Reasoning effort: medium"},
                        {"role": "user", "content": "What is 7 * 8?"},
                    ],
                    "max_tokens": 128,
                    "temperature": 0.0,
                    "stream": True,
                },
            )
            assert saw_done, "missing SSE [DONE] terminator"
            content_parts = []
            reason_parts = []
            for ch in chunks:
                c0 = ch["choices"][0]
                d = c0.get("delta", {})
                if d.get("content"):
                    content_parts.append(d["content"])
                if d.get("reasoning_content"):
                    reason_parts.append(d["reasoning_content"])
            full_content = "".join(content_parts)
            full_reason = "".join(reason_parts)
            assert "<|end|>" not in full_content and "<|end|>" not in full_reason
            assert "<think>" not in full_reason, f"leaked <think> tag into reasoning_content: {full_reason!r}"
            assert full_content or full_reason, f"empty streaming output: {chunks}"

            # 3. Multi-turn with </think> stripped from assistant history
            r3 = _http_json(
                f"{base}/v1/chat/completions",
                {
                    "model": model_id,
                    "messages": [
                        {"role": "user", "content": "What is 2 + 2?"},
                        {"role": "assistant", "content": "<think>\ninternal\n</think>\n\n4"},
                        {"role": "user", "content": "Add 3 to that."},
                    ],
                    "max_tokens": 32,
                    "temperature": 0.0,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                },
            )
            assert r3["choices"][0]["message"]["content"], f"empty multi-turn reply: {r3}"
            print(f"[PASS] awzeal-d HTTP+SSE E2E: {gguf.name} -> content={msg1['content']!r}")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


if __name__ == "__main__":
    test_c_engine_and_multislot_parity()
    test_synthetic_block_attnres_and_mhc_fail_closed()
    test_awzeal_d_server_e2e()
    print("ALL SUPERINTELLIGENCE PARITY TESTS PASSED")
