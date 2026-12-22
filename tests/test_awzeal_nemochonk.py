"""Unit & live-GGUF parity tests for awzeal `nemochonk` (Mistral 5 MoE / AitherGale-95B) engine."""
from __future__ import annotations

import hashlib
import math
import os
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import awzeal_nemochonk_engine as nc  # noqa: E402

HADA_GGUF = Path(
    os.environ.get(
        "AITHERGALE_HADA_GGUF",
        "/home/wzns/.local/share/awnix/models/aithergale-95b/AitherGale-95B-MixedV3-Hadamard.gguf",
    )
)
EXPECTED_HADA_BYTES = 30978106944
EXPECTED_HADA_SHA256 = "82376fa55b16762f6c7beab2be7f2bda4802e379dcd2055768d9114f4f91275d"


def _fwht_128_np(w: np.ndarray) -> np.ndarray:
    arr = np.ascontiguousarray(w, dtype=np.float32)
    orig = arr.shape
    y = arr.reshape(-1, 128).copy()
    h = 1
    while h < 128:
        y = y.reshape(-1, 128 // (2 * h), 2, h)
        a = y[:, :, 0, :].copy()
        b = y[:, :, 1, :].copy()
        y[:, :, 0, :] = a + b
        y[:, :, 1, :] = a - b
        y = y.reshape(-1, 128)
        h <<= 1
    y *= np.float32(1.0 / math.sqrt(128.0))
    return y.reshape(orig)


def _unpack_ptq2_0(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    n_blk = (shape[0] * shape[1]) // 128
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 34)
    scales = buf[:, :2].copy().view(np.float16).reshape(n_blk, 1).astype(np.float32)
    qs = buf[:, 2:]
    c = np.stack([(qs >> 0) & 3, (qs >> 2) & 3, (qs >> 4) & 3, (qs >> 6) & 3], axis=2).reshape(n_blk, 128)
    q = (c.astype(np.int8) * 2) - 3
    return (q.astype(np.float32) * scales).reshape(shape)


def _unpack_ptq2_a32(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    n_blk = (shape[0] * shape[1]) // 128
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 40)
    d = buf[:, 0:2].copy().view(np.float16).reshape(n_blk, 1).astype(np.float32) * (1.0 / 15.0)
    dm = buf[:, 2:4].copy().view(np.float16).reshape(n_blk, 1).astype(np.float32) * (1.0 / 15.0)
    sc_mn = buf[:, 4:8]
    sub_d = (d * (sc_mn & 0x0F).astype(np.float32))[:, :, None]
    sub_m = (dm * (sc_mn >> 4).astype(np.float32))[:, :, None]
    qs = buf[:, 8:40]
    q = np.stack([(qs >> 0) & 3, (qs >> 2) & 3, (qs >> 4) & 3, (qs >> 6) & 3], axis=2).reshape(n_blk, 4, 32)
    return (sub_d * q.astype(np.float32) - sub_m).reshape(shape)


_KVALUES_MXFP4 = np.array(
    [0.0, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, -0.0, -1.0, -2.0, -3.0, -4.0, -6.0, -8.0, -12.0],
    dtype=np.float32,
)


def _unpack_mxfp4(raw: bytes, shape: tuple[int, int]) -> np.ndarray:
    n_blk = (shape[0] * shape[1]) // 32
    buf = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 17)
    e = buf[:, 0].astype(np.uint32)
    bits = np.where(
        e < 2,
        np.uint32(0x00200000) << e,
        np.where(e == 255, np.uint32(0), (e - np.uint32(1)) << np.uint32(23)),
    )
    d = bits.view(np.float32)[:, None]
    qs = buf[:, 1:]
    vals = np.empty((n_blk, 32), dtype=np.float32)
    vals[:, :16] = _KVALUES_MXFP4[qs & 0x0F] * d
    vals[:, 16:] = _KVALUES_MXFP4[(qs >> 4) & 0x0F] * d
    return vals.reshape(shape)


def _find_gguf_tensor_offset(path: Path, target_name: str) -> tuple[int, int]:
    """Minimal GGUF v3 header parser to locate a tensor's absolute byte offset and ne0."""
    sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

    def skip_val(f, t):
        if t in sizes:
            f.seek(sizes[t], 1)
        elif t == 8:
            (n,) = struct.unpack("<Q", f.read(8))
            f.seek(n, 1)
        elif t == 9:
            et, n = struct.unpack("<IQ", f.read(12))
            for _ in range(n):
                skip_val(f, et)

    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        _, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        align = 32
        for _ in range(n_kv):
            (kl,) = struct.unpack("<Q", f.read(8))
            k = f.read(kl).decode("utf-8", "replace")
            (t,) = struct.unpack("<I", f.read(4))
            if k == "general.alignment":
                (align,) = struct.unpack("<I", f.read(4))
            else:
                skip_val(f, t)
        found = None
        for _ in range(n_tensors):
            (nl,) = struct.unpack("<Q", f.read(8))
            name = f.read(nl).decode("utf-8", "replace")
            (nd,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<" + "Q" * nd, f.read(8 * nd))
            _, rel_off = struct.unpack("<IQ", f.read(12))
            if name == target_name:
                found = (rel_off, dims[0])
        pos = f.tell()
        data_off = (pos + align - 1) // align * align
        assert found is not None, f"tensor {target_name} not found"
        return data_off + found[0], int(found[1])


def test_c_kernel_selftest():
    ok, report = nc.run_selftest()
    assert ok, f"awzeal_nc_selftest failed: {report}"


@pytest.mark.skipif(not HADA_GGUF.exists(), reason="AitherGale-95B-MixedV3-Hadamard.gguf not present")
def test_nemochonk_metadata_and_nextn_subtraction():
    assert HADA_GGUF.stat().st_size == EXPECTED_HADA_BYTES
    with nc.NemochonkEngine(HADA_GGUF, n_ctx=512, n_threads=4) as eng:
        info = eng.info()
        assert info["block_count"] == 41
        assert info["nextn_predict_layers"] == 1
        assert info["active_layers"] == 40
        assert info["n_gdp"] == 32
        assert info["n_mqa"] == 8
        assert info["n_moe"] == 28
        assert info["n_dense_ffn"] == 4
        assert info["n_embd"] == 3072
        assert info["n_vocab"] == 262144
        assert info["n_expert"] == 512
        assert info["n_expert_used"] == 10
        assert info["lb2_trunk_tensors"] == 56
        assert info["lb2_all_tensors"] == 58
        assert info["lb2_hadamard_128"] == 1
        assert info["lb2_all_ptq1"] == 0
        assert info["lb2_all_ptq2"] == 24307
        assert info["lb2_all_ptq2_a32"] == 5096
        assert info["lb2_all_mxfp4"] == 293


@pytest.mark.skipif(not HADA_GGUF.exists(), reason="AitherGale-95B-MixedV3-Hadamard.gguf not present")
def test_nemochonk_tokenizer_and_chat_template():
    with nc.NemochonkEngine(HADA_GGUF, n_ctx=512, n_threads=4) as eng:
        # Exact match against upstream llama.cpp llama-tokenize on tekken-num3
        assert eng.tokenize("The capital of France is", add_bos=True) == [1, 2599, 9056, 1398, 10188, 1460]
        chat_ids = eng.format_chat("Write is_prime in Python.", reasoning_effort="low")
        assert chat_ids[0] == 1  # <s>
        assert eng.token_id("[MODEL_SETTINGS]") in chat_ids
        assert eng.token_id("[/MODEL_SETTINGS]") in chat_ids
        assert eng.token_id("[INST]") in chat_ids
        assert chat_ids[-1] == eng.token_id("[/INST]")


@pytest.mark.skipif(not HADA_GGUF.exists(), reason="AitherGale-95B-MixedV3-Hadamard.gguf not present")
def test_lb2_v3_hadamard_mixed_expert_parity():
    """Verify C engine matvec matches pure-Python reference unpacker across PTQ2_0, PTQ2_A32, and MXFP4 experts."""
    abs_off, _ = _find_gguf_tensor_offset(HADA_GGUF, "blk.3.ffn_up_exps.weight")
    with open(HADA_GGUF, "rb") as f:
        f.seek(abs_off)
        hdr = struct.unpack("<12I2Q", f.read(64))
        magic, n_out, n_in, _, n_exp, off_offsets, off_ranks, _, _, _, ver, flags, _, _ = hdr
        assert magic == 0x4232424C and ver == 3 and flags == 13
        assert (n_out, n_in, n_exp) == (4096, 768, 512)
        f.seek(abs_off + off_offsets)
        offsets = np.frombuffer(f.read(8 * n_exp), dtype="<u8")
        f.seek(abs_off + off_ranks)
        ranks = np.frombuffer(f.read(4 * n_exp), dtype="<u4")
        fmts = (ranks >> 28) & 0xF

        # Pick one expert of each format present in blk.3.ffn_up_exps (PTQ2_0=2, PTQ2_A32=4, MXFP4=3)
        samples: list[tuple[int, int]] = []
        for target_fmt in (2, 4, 3):
            idxs = np.where(fmts == target_fmt)[0]
            if len(idxs) > 0:
                samples.append((target_fmt, int(idxs[0])))
        assert len(samples) >= 2, f"expected multiple mixed formats, got {samples}"

        rng = np.random.default_rng(42)
        x = rng.standard_normal(n_in).astype(np.float32) * 0.25

        with nc.NemochonkEngine(HADA_GGUF, n_ctx=256, n_threads=4) as eng:
            for fmt, eid in samples:
                c_fmt, y_c = eng.expert_matvec(3, 0, eid, x)
                assert c_fmt == fmt
                f.seek(abs_off + int(offsets[eid]))
                if fmt == 2:
                    raw = f.read((n_out * n_in // 128) * 34)
                    w = _fwht_128_np(_unpack_ptq2_0(raw, (n_out, n_in)))
                elif fmt == 4:
                    raw = f.read((n_out * n_in // 128) * 40)
                    w = _fwht_128_np(_unpack_ptq2_a32(raw, (n_out, n_in)))
                elif fmt == 3:
                    raw = f.read((n_out * n_in // 32) * 17)
                    w = _unpack_mxfp4(raw, (n_out, n_in))
                else:
                    raise AssertionError(f"unexpected fmt {fmt}")
                y_ref = w @ x
                cos = float(np.dot(y_c, y_ref) / (np.linalg.norm(y_c) * np.linalg.norm(y_ref) + 1e-12))
                max_abs = float(np.max(np.abs(y_c - y_ref)))
                assert cos >= 0.999999, f"fmt={fmt} eid={eid} cos={cos}"
                assert max_abs < 1e-4, f"fmt={fmt} eid={eid} max_abs={max_abs}"
