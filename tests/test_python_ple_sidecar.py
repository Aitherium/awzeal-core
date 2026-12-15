#!/usr/bin/env python3
"""Zero-GPU unit tests for Python GGUF PLE sidecar loading, multi-dtype row sizing,
fail-fast q4_set_ple_type binding, and libawzeal_ple_cache.so SSD-LRU / mmap-prefetch."""
from __future__ import annotations

import ctypes
import os
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from awzeal_ple_cache import (
    PLE_TYPE_NAMES,
    PLE_TYPE_ROW_BYTES,
    AwzealMmapPle,
    AwzealSsdPleCache,
    ple_row_bytes,
)
from awzeal_qwen4_engine import (
    GGML_BLOCK,
    bind_ple_type,
    parse_gguf,
    resolve_ple_source,
)

# GGUF v3 value type tags
_GGUF_UINT32 = 4
_GGUF_STRING = 8
_GGUF_ARRAY = 9


def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv_str(k: str, v: str) -> bytes:
    return _pack_str(k) + struct.pack("<I", _GGUF_STRING) + _pack_str(v)


def _pack_kv_u32(k: str, v: int) -> bytes:
    return _pack_str(k) + struct.pack("<II", _GGUF_UINT32, v)


def _pack_kv_u32_arr(k: str, vals: list[int]) -> bytes:
    return (
        _pack_str(k)
        + struct.pack("<IIQ", _GGUF_ARRAY, _GGUF_UINT32, len(vals))
        + struct.pack(f"<{len(vals)}I", *vals)
    )


def _write_synthetic_gguf(
    path: Path,
    *,
    kvs: list[bytes],
    tensors: list[tuple[str, tuple[int, ...], int, bytes]],
    alignment: int = 32,
) -> None:
    """Write a minimal valid GGUF v3 file with given metadata KVs and tensor payloads."""
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for kv in kvs:
        header += kv

    rel_off = 0
    tensor_blobs: list[tuple[int, bytes]] = []
    for name, dims, tt, payload in tensors:
        header += _pack_str(name)
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", tt, rel_off)
        tensor_blobs.append((rel_off, payload))
        rel_off = ((rel_off + len(payload) + alignment - 1) // alignment) * alignment

    data_off = ((len(header) + alignment - 1) // alignment) * alignment
    pad = data_off - len(header)
    with open(path, "wb") as f:
        f.write(header)
        if pad:
            f.write(b"\x00" * pad)
        for off, blob in tensor_blobs:
            f.seek(data_off + off)
            f.write(blob)


def _make_body_gguf(path: Path) -> None:
    """Body-only qwen4exp GGUF with NO per_layer_token_embd.weight."""
    dummy_weight = struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)
    _write_synthetic_gguf(
        path,
        kvs=[
            _pack_kv_str("general.architecture", "qwen4exp"),
            _pack_kv_u32("general.alignment", 32),
        ],
        tensors=[
            ("output_norm.weight", (4,), 0, dummy_weight),
        ],
    )


def _make_ple_sidecar(path: Path, ple_type: int, n_rows: int = 64) -> bytes:
    """Sidecar GGUF containing per_layer_token_embd.weight with deterministic row bytes."""
    rb = ple_row_bytes(ple_type)
    payload = bytearray(n_rows * rb)
    for r in range(n_rows):
        for j in range(rb):
            payload[r * rb + j] = (r * 37 + j * 13 + ple_type) & 0xFF
    _write_synthetic_gguf(
        path,
        kvs=[
            _pack_kv_str("general.architecture", "qwen4exp"),
            _pack_kv_u32("general.alignment", 32),
            _pack_kv_u32("qwen4exp.ple.eos_token_id", 248046),
            _pack_kv_u32("qwen4exp.ple.ngram_size", 3),
            _pack_kv_u32("qwen4exp.ple.heads_per_ngram", 8),
            _pack_kv_u32_arr("qwen4exp.ple.layer_multipliers", [1, 3, 5]),
            _pack_kv_u32_arr("qwen4exp.ple.head_offsets", list(range(0, 16 * 4, 4))),
            _pack_kv_u32_arr("qwen4exp.ple.head_vocab_sizes", [4] * 16),
        ],
        tensors=[
            ("per_layer_token_embd.weight", (128, n_rows), ple_type, bytes(payload)),
        ],
    )
    return bytes(payload)


def test_body_only_gguf_requires_ple_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_PLE_FILE", raising=False)
    body = tmp_path / "body.gguf"
    _make_body_gguf(body)
    meta, tensors, data_off = parse_gguf(str(body))
    assert "per_layer_token_embd.weight" not in tensors
    with pytest.raises(RuntimeError, match="--ple-file"):
        resolve_ple_source(str(body), meta, tensors, data_off)


@pytest.mark.parametrize(
    "ple_type,expected_rb",
    [
        (0, 512),   # F32
        (1, 256),   # F16
        (6, 88),    # Q5_0
        (7, 96),    # Q5_1
        (8, 136),   # Q8_0
        (20, 72),   # IQ4_NL
        (30, 256),  # BF16
    ],
)
def test_all_seven_ple_dtypes_sidecar_parse(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ple_type: int, expected_rb: int
) -> None:
    monkeypatch.delenv("AWZEAL_PLE_FILE", raising=False)
    assert ple_type in GGML_BLOCK
    assert PLE_TYPE_ROW_BYTES[ple_type] == expected_rb
    assert ple_row_bytes(ple_type) == expected_rb

    body = tmp_path / "body.gguf"
    sidecar = tmp_path / f"ple_{PLE_TYPE_NAMES[ple_type]}.gguf"
    _make_body_gguf(body)
    n_rows = 32
    _make_ple_sidecar(sidecar, ple_type, n_rows=n_rows)

    meta, tensors, data_off = parse_gguf(str(body))
    ple_path, got_type, got_rb, got_off, got_nbytes, got_dims, is_sidecar = resolve_ple_source(
        str(body), meta, tensors, data_off, ple_file=str(sidecar)
    )
    assert ple_path == str(sidecar)
    assert got_type == ple_type
    assert got_rb == expected_rb
    assert got_nbytes == n_rows * expected_rb
    assert got_dims == (128, n_rows)
    assert is_sidecar is True
    assert got_off >= 32 and got_off % 32 == 0
    # Sidecar PLE metadata merged into body meta
    assert meta["qwen4exp.ple.eos_token_id"] == 248046
    assert meta["qwen4exp.ple.ngram_size"] == 3


def test_env_awzeal_ple_file_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    body = tmp_path / "body.gguf"
    sidecar = tmp_path / "ple_bf16.gguf"
    _make_body_gguf(body)
    _make_ple_sidecar(sidecar, 30, n_rows=16)

    monkeypatch.setenv("AWZEAL_PLE_FILE", str(sidecar))
    meta, tensors, data_off = parse_gguf(str(body))
    ple_path, got_type, got_rb, _, _, _, is_sidecar = resolve_ple_source(
        str(body), meta, tensors, data_off, ple_file=""
    )
    assert ple_path == str(sidecar)
    assert got_type == 30
    assert got_rb == 256
    assert is_sidecar is True


def test_bind_ple_type_fail_fast() -> None:
    calls: list[tuple[object, int]] = []

    def _fake_set(handle, pt):
        calls.append((handle, pt))
        return 0

    fake_lib_ok = SimpleNamespace(q4_set_ple_type=_fake_set)
    bind_ple_type(fake_lib_ok, ctypes.c_void_p(0x1234), 30, "fake_ok.so")
    assert len(calls) == 1 and calls[0][1] == 30

    # Missing symbol: Q5_0 (6) allowed for legacy libs
    fake_lib_legacy = SimpleNamespace()
    bind_ple_type(fake_lib_legacy, ctypes.c_void_p(0x1234), 6, "legacy.so")

    # Missing symbol: non-Q5_0 MUST fail fast!
    for non_q5 in (0, 1, 7, 8, 20, 30):
        with pytest.raises(RuntimeError, match="q4_set_ple_type"):
            bind_ple_type(fake_lib_legacy, ctypes.c_void_p(0x1234), non_q5, "legacy.so")

    # Non-zero return code fails fast
    fake_lib_err = SimpleNamespace(q4_set_ple_type=lambda h, pt: -1)
    with pytest.raises(RuntimeError, match="rejected"):
        bind_ple_type(fake_lib_err, ctypes.c_void_p(0x1234), 30, "err.so")


@pytest.mark.parametrize("ple_type,expected_rb", [(30, 256), (8, 136)])
def test_ssd_lru_and_mmap_prefetch_on_sidecar(
    tmp_path: Path, ple_type: int, expected_rb: int
) -> None:
    lib_path = REPO_ROOT / "build" / "libawzeal_ple_cache.so"
    if not lib_path.is_file():
        pytest.skip("build/libawzeal_ple_cache.so not built yet")

    body = tmp_path / "body.gguf"
    sidecar = tmp_path / f"ple_{PLE_TYPE_NAMES[ple_type]}.gguf"
    _make_body_gguf(body)
    n_rows = 64
    raw_payload = _make_ple_sidecar(sidecar, ple_type, n_rows=n_rows)

    meta, tensors, data_off = parse_gguf(str(body))
    ple_path, got_type, got_rb, ple_off, ple_nbytes, _, _ = resolve_ple_source(
        str(body), meta, tensors, data_off, ple_file=str(sidecar)
    )
    assert got_type == ple_type and got_rb == expected_rb

    fd = os.open(ple_path, os.O_RDONLY)
    try:
        # 1. SSD-LRU cache with true row_bytes
        cache = AwzealSsdPleCache(
            fd, ple_off, ple_nbytes, row_bytes=got_rb, cache_mb=16, lib_path=lib_path
        )
        try:
            probe_ids = [0, 7, 15, 31, 63, 7, 0]
            slots = cache.remap_rows(probe_ids)
            assert len(slots) == len(probe_ids)
            base_ptr = cache.ple_ptr.value
            for rid, slot in zip(probe_ids, slots):
                got_bytes = ctypes.string_at(base_ptr + slot * got_rb, got_rb)
                exp_bytes = raw_payload[rid * got_rb : (rid + 1) * got_rb]
                assert got_bytes == exp_bytes
            st = cache.stats()
            assert st["row_bytes"] == expected_rb
            assert st["hits"] >= 2
        finally:
            cache.close()

        # 2. Mmap + MADV_WILLNEED prefetch with true row_bytes
        mm = AwzealMmapPle(fd, ple_off, ple_nbytes, row_bytes=got_rb, lib_path=lib_path)
        try:
            assert mm._has_prefetch is True
            advised = mm.prefetch([0, 10, 20, 63])
            assert advised >= 1
            base_ptr = mm.ple_ptr.value
            for rid in (0, 10, 20, 63):
                got_bytes = ctypes.string_at(base_ptr + rid * got_rb, got_rb)
                exp_bytes = raw_payload[rid * got_rb : (rid + 1) * got_rb]
                assert got_bytes == exp_bytes
        finally:
            mm.close()
    finally:
        os.close(fd)
