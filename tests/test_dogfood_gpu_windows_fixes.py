#!/usr/bin/env python3
"""Comprehensive regression suite for 2026-12-27 GPU/Windows dogfood findings.

Covers:
  - G1:  Default KV cache is fp16 (exact) across awzeal_serve, awzeal_qwen4_v2_serve,
         awzeal_ple_cache, and Rust awzeal-d, while tq2 remains opt-in low-VRAM mode.
  - G4:  Windows libawzeal_cuda.dll build support (awzeal_win_compat.h, tools/libawzeal_cuda.def,
         tools/build_windows.ps1, .github/workflows/windows-cuda-build.yml).
  - G5:  Windows compatibility in Python servers (no Unix-only mmap.PROT_READ, binary O_BINARY
         opens, read-only ACCESS_READ mmap base pointer, thread-safe seek+read pread fallback).
  - G12: Complete tools/awzeal_qwen4_v2.def exporting 100% of compiled C-ABI q4_* / awzeal_*
         symbols from src/cuda/awzeal_qwen4_v2.cu (including q4_set_slot_rope_delta).
  - G13: AitherZeal v2.1 <function=name><parameter=k>v</parameter></function> XML tool-call
         parsing (bare, wrapped, multi-param, whitespace/newlines, int/float/bool/JSON coercion,
         plus JSON and bracketed formats).
  - G14: 16 GB GPU guide recommends 256-expert AitherZeal 35B v2 (~10.5 GB VRAM, 19/20).
  - G15: Windows --ple-mode defaults to ram and falls back cleanly from ssd-lru to ram.
  - G17: GGUF tensor type 150 (TYPE_LB2_BIN) in Python GGML_BLOCK opens without KeyError: 150.
  - G18: Actionable human-readable bz_init error messages for every negative rc in bonsai.c.
  - N45: Client disconnect cancellation promptly halts decode in both Python servers.
"""
from __future__ import annotations

import ctypes
import json
import mmap
import os
import queue
import re
import socket
import struct
import sys
import threading
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

import awzeal_ple_cache as ple_cache  # noqa: E402
import awzeal_qwen4_engine as q4_eng  # noqa: E402
import awzeal_qwen4_v2_serve as q4_serve  # noqa: E402
import awzeal_serve as bz_serve  # noqa: E402


def _extract_extern_c_defs(files: list[Path], *, skip_ifdefs: set[str] | None = None) -> set[str]:
    """Extract all non-static extern \"C\" function definitions from a CUDA/C++ translation unit."""
    skip_ifdefs = skip_ifdefs or set()
    found: set[str] = set()
    for path in files:
        src = path.read_text(encoding="utf-8", errors="replace")
        src_nc = re.sub(r"/\*.*?\*/", lambda m: "\n" * m.group(0).count("\n"), src, flags=re.S)
        src_nc = re.sub(r"//.*", "", src_nc)
        lines = src_nc.splitlines()
        guards: dict[int, list[str]] = {}
        stack: list[str] = []
        for idx, line in enumerate(lines, 1):
            s = line.strip()
            if s.startswith("#if"):
                stack.append(s)
            elif s.startswith("#elif") and stack:
                stack[-1] = s
            elif s.startswith("#else") and stack:
                stack[-1] = f"ELSE:{stack[-1]}"
            elif s.startswith("#endif") and stack:
                stack.pop()
            guards[idx] = list(stack)

        def _is_skipped(lineno: int) -> bool:
            return any(any(tok in g for tok in skip_ifdefs) for g in guards.get(lineno, []))

        for m in re.finditer(
            r'extern\s+"C"\s+(?!\{)([^{;]+?)\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*\{',
            src_nc,
            flags=re.S,
        ):
            ln = src_nc[: m.start()].count("\n") + 1
            if not _is_skipped(ln):
                found.add(m.group(2))

        for m in re.finditer(r'extern\s+"C"\s*\{', src_nc):
            depth = 1
            i = m.end()
            while i < len(src_nc) and depth > 0:
                if src_nc[i] == "{":
                    depth += 1
                elif src_nc[i] == "}":
                    depth -= 1
                i += 1
            block = src_nc[m.end() : i - 1]
            base_line = src_nc[: m.end()].count("\n")
            d = 0
            stmt_start = 0
            for idx, ch in enumerate(block):
                if ch == "{":
                    if d == 0:
                        header = block[stmt_start:idx].strip()
                        header_clean = "\n".join(
                            l for l in header.splitlines() if not l.strip().startswith("#")
                        ).strip()
                        fm = re.search(
                            r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^)]*\)\s*$",
                            header_clean,
                            flags=re.S,
                        )
                        if fm and not re.search(r"\bstatic\b", header_clean.split(fm.group(1))[0]):
                            ln = base_line + block[:idx].count("\n") + 1
                            if not _is_skipped(ln):
                                found.add(fm.group(1))
                    d += 1
                elif ch == "}":
                    d -= 1
                    if d == 0:
                        stmt_start = idx + 1
                elif ch == ";" and d == 0:
                    stmt_start = idx + 1
    return found


def _parse_def_exports(def_path: Path) -> set[str]:
    exports: set[str] = set()
    in_exports = False
    for raw in def_path.read_text(encoding="utf-8").splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line:
            continue
        if line.upper().startswith("LIBRARY "):
            continue
        if line.upper() == "EXPORTS":
            in_exports = True
            continue
        if in_exports:
            exports.add(line.split()[0])
    return exports


# ---------------------------------------------------------------------------
# G1: Default KV cache fp16 (with opt-in tq2)
# ---------------------------------------------------------------------------


def test_g1_default_kv_quant_fp16_in_python_servers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AWZEAL_KV_QUANT", raising=False)
    monkeypatch.delenv("AWZEAL_KV_FP16", raising=False)
    monkeypatch.delenv("AWZEAL_KV_BITS", raising=False)

    # awzeal_serve.py CLI default is fp16; tq2 remains opt-in
    ap = bz_serve.build_arg_parser()
    args_default = ap.parse_args(["--model", "dummy.gguf"])
    assert args_default.kv_quant == "fp16"
    args_tq2 = ap.parse_args(["--model", "dummy.gguf", "--kv-quant", "tq2"])
    assert args_tq2.kv_quant == "tq2"

    # Geometry & sizing defaults resolve to fp16, while explicit tq2 still compresses
    bpt_def, fp16_bpt, eff_def = bz_serve.kv_bytes_per_token_for_geometry(8, 4, 256)
    assert eff_def == "fp16"
    assert bpt_def == fp16_bpt

    bpt_tq2, _, eff_tq2 = bz_serve.kv_bytes_per_token_for_geometry(8, 4, 256, "tq2")
    assert eff_tq2 == "tq2"
    assert bpt_tq2 < fp16_bpt

    meta = {
        "arch": "qwen35",
        "model_bytes": 1_500_000_000,
        "n_layer": 32,
        "n_attn": 8,
        "n_rec": 24,
        "n_head_kv": 4,
        "head_dim": 256,
        "n_ctx_train": 32768,
        "has_yarn": False,
        "rope_scaling_type": "none",
        "conv_k": 4,
        "conv_ch": 6144,
        "d_state": 128,
        "dt_rank": 32,
    }
    res_def = bz_serve.resolve_bonsai_ctx_and_arena(
        "dummy.gguf",
        meta_override=meta,
        free_ram_override=32 * 1024**3,
    )
    assert res_def["kv_quant"] == "fp16"
    res_auto = bz_serve.resolve_bonsai_ctx_and_arena(
        "dummy.gguf",
        kv_quant="auto",
        meta_override=meta,
        free_ram_override=32 * 1024**3,
    )
    assert res_auto["kv_quant"] == "fp16"
    res_tq2 = bz_serve.resolve_bonsai_ctx_and_arena(
        "dummy.gguf",
        kv_quant="tq2",
        meta_override=meta,
        free_ram_override=32 * 1024**3,
    )
    assert res_tq2["kv_quant"] == "tq2"

    # awzeal_qwen4_v2_serve.py budget defaults to fp16; tq2 remains opt-in
    q4_budget = q4_serve.compute_qwen4_kv_budget(
        free_vram_bytes=16 * 1024**3,
        weights_bytes=9 * 1024**3,
        state_overhead=512 * 1024**2,
        max_ctx=32768,
        n_slots=1,
    )
    assert q4_budget["kv_quant"] == "fp16"
    q4_budget_tq2 = q4_serve.compute_qwen4_kv_budget(
        free_vram_bytes=16 * 1024**3,
        weights_bytes=9 * 1024**3,
        state_overhead=512 * 1024**2,
        max_ctx=32768,
        n_slots=1,
        kv_quant="tq2",
    )
    assert q4_budget_tq2["kv_quant"] == "tq2"

    # Verify CLI default in awzeal_qwen4_v2_serve.py source resolves to fp16
    q4_src = (REPO_ROOT / "python" / "awzeal_qwen4_v2_serve.py").read_text(encoding="utf-8")
    assert '.get(os.environ.get("AWZEAL_KV_BITS", "").strip().lower(), "fp16")' in q4_src

    # Verify Rust awzeal-d defaults to Fp16
    rs_cfg = (REPO_ROOT / "rust" / "awzeal-d" / "crates" / "zeal-server" / "src" / "config.rs").read_text(encoding="utf-8")
    assert "_ => Self::Fp16," in rs_cfg
    rs_eng = (REPO_ROOT / "rust" / "awzeal-d" / "crates" / "zeal-ffi" / "src" / "engine.rs").read_text(encoding="utf-8")
    assert "kv_quant: KvQuant::Fp16," in rs_eng


# ---------------------------------------------------------------------------
# G13: AitherZeal v2.1 XML <function=...><parameter=...> tool-call parsing
# ---------------------------------------------------------------------------


def test_g13_xml_function_tool_calls_bare_wrapped_and_coerced() -> None:
    # 1. Bare AitherZeal v2.1 format (single param)
    raw_bare = "<function=get_weather><parameter=city>Paris</parameter></function>"
    cleaned, reasoning, calls = q4_serve._extract_reasoning_and_tool_calls(raw_bare, True)
    assert cleaned == ""
    assert reasoning == ""
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Paris"}

    # 2. Wrapped in <tool_call> with newlines, whitespace, and int/float/bool/JSON coercion
    raw_wrapped = (
        "Let me check.\n"
        "<tool_call>\n"
        "<function=search_flights>\n"
        "  <parameter=origin>\n    JFK\n  </parameter>\n"
        "  <parameter=passengers>2</parameter>\n"
        "  <parameter=max_price>499.5</parameter>\n"
        "  <parameter=nonstop>true</parameter>\n"
        "  <parameter=airlines>[\"DL\", \"AF\"]</parameter>\n"
        "</function>\n"
        "</tool_call>"
    )
    cleaned2, reasoning2, calls2 = q4_serve._extract_reasoning_and_tool_calls(raw_wrapped, True)
    assert cleaned2 == "Let me check."
    assert reasoning2 == ""
    assert len(calls2) == 1
    assert calls2[0]["function"]["name"] == "search_flights"
    assert json.loads(calls2[0]["function"]["arguments"]) == {
        "origin": "JFK",
        "passengers": 2,
        "max_price": 499.5,
        "nonstop": True,
        "airlines": ["DL", "AF"],
    }

    # 3. Prompt-opened <think> + multiple bare <function=...> blocks
    raw_multi = (
        "thinking step</think>\n"
        "<function=get_weather><parameter=city>Paris</parameter></function>\n"
        "<function=get_time><parameter=tz>Europe/Paris</parameter></function>"
    )
    cleaned3, reasoning3, calls3 = q4_serve._extract_reasoning_and_tool_calls(raw_multi, True)
    assert reasoning3 == "thinking step"
    assert cleaned3 == ""
    assert [c["function"]["name"] for c in calls3] == ["get_weather", "get_time"]
    assert json.loads(calls3[0]["function"]["arguments"]) == {"city": "Paris"}
    assert json.loads(calls3[1]["function"]["arguments"]) == {"tz": "Europe/Paris"}

    # 4. Existing JSON format still works identically
    raw_json = '<tool_call>{"name": "get_weather", "arguments": {"city": "Tokyo"}}</tool_call>'
    cleaned4, _, calls4 = q4_serve._extract_reasoning_and_tool_calls(raw_json, True)
    assert cleaned4 == ""
    assert len(calls4) == 1
    assert calls4[0]["function"]["name"] == "get_weather"
    assert json.loads(calls4[0]["function"]["arguments"]) == {"city": "Tokyo"}

    # 5. Bracketed format with dropped opening tag
    raw_bracket = 'Checking now.\n[get_weather]\n{"city": "London"}\n</tool_call>'
    cleaned5, _, calls5 = q4_serve._extract_reasoning_and_tool_calls(raw_bracket, True)
    assert cleaned5 == "Checking now."
    assert len(calls5) == 1
    assert calls5[0]["function"]["name"] == "get_weather"
    assert json.loads(calls5[0]["function"]["arguments"]) == {"city": "London"}

    # 6. parse_tools=False leaves tags untouched as content
    cleaned_off, _, calls_off = q4_serve._extract_reasoning_and_tool_calls(raw_bare, False)
    assert calls_off == []
    assert "<function=get_weather>" in cleaned_off


# ---------------------------------------------------------------------------
# G12: Complete tools/awzeal_qwen4_v2.def export verification
# ---------------------------------------------------------------------------


def test_g12_awzeal_qwen4_v2_def_exports_all_q4_symbols() -> None:
    cu_files = [
        REPO_ROOT / "src" / "cuda" / "awzeal_qwen4_v2.cu",
        REPO_ROOT / "src" / "cuda" / "awzeal_moe_coalesced.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_lb2.cu",
        REPO_ROOT / "src" / "cuda" / "awzeal_qwen4_mmproj.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_lora.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_det_topk.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_prefix_kv.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_mtp.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_dflash2.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_spec.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_qwen4_v2_unified.cu",
    ]
    source_syms = _extract_extern_c_defs(cu_files, skip_ifdefs={"AWZEAL_KV_TAP"})
    q4_syms = {s for s in source_syms if s.startswith("q4_")}
    def_syms = _parse_def_exports(REPO_ROOT / "tools" / "awzeal_qwen4_v2.def")

    missing_q4 = sorted(q4_syms - def_syms)
    missing_all = sorted(source_syms - def_syms)
    extra_def = sorted(def_syms - source_syms)

    assert "q4_set_slot_rope_delta" in def_syms
    assert not missing_q4, f"Missing q4_* exports in tools/awzeal_qwen4_v2.def: {missing_q4}"
    assert not missing_all, f"Missing extern C exports in tools/awzeal_qwen4_v2.def: {missing_all}"
    assert not extra_def, f"Stale/undefined exports in tools/awzeal_qwen4_v2.def: {extra_def}"
    assert "q4_kv_tap_read" not in def_syms  # behind optional #ifdef AWZEAL_KV_TAP


# ---------------------------------------------------------------------------
# G4: Windows libawzeal_cuda.dll header, DEF, build script & CI workflow
# ---------------------------------------------------------------------------


def test_g4_windows_libawzeal_cuda_build_artifacts() -> None:
    compat_h = REPO_ROOT / "src" / "cuda" / "awzeal_win_compat.h"
    assert compat_h.is_file()
    h_txt = compat_h.read_text(encoding="utf-8")
    for token in ("_fseeki64", "_ftelli64", "__int64", "_ReadWriteBarrier", "__atomic_load_n", "__atomic_store_n"):
        assert token in h_txt, f"awzeal_win_compat.h missing {token}"

    cuda_files = [
        REPO_ROOT / "src" / "cuda" / "awzeal_cuda_hooks.cu",
        REPO_ROOT / "src" / "cuda" / "awzeal_gpu_fwd.cu",
        REPO_ROOT / "src" / "cuda" / "awzeal_mistral3_scaling.cuh",
        REPO_ROOT / "src" / "cuda" / "awzeal_batch.cu",
        REPO_ROOT / "src" / "cuda" / "awzeal_mmproj.cu",
        REPO_ROOT / "src" / "cuda" / "awzeal_worldmodel.cu",
    ]
    source_syms = _extract_extern_c_defs(cuda_files)
    def_path = REPO_ROOT / "tools" / "libawzeal_cuda.def"
    assert def_path.is_file()
    def_syms = _parse_def_exports(def_path)

    missing = sorted(source_syms - def_syms)
    extra = sorted(def_syms - source_syms)
    assert not missing, f"Missing exports in tools/libawzeal_cuda.def: {missing}"
    assert not extra, f"Stale/undefined exports in tools/libawzeal_cuda.def: {extra}"
    assert len(def_syms) >= 68
    assert {"awzeal_cuda_init", "awzeal_cuda_attach_model", "bz_mmproj_load"}.issubset(def_syms)

    ps1 = (REPO_ROOT / "tools" / "build_windows.ps1").read_text(encoding="utf-8")
    assert "libawzeal_cuda.dll" in ps1
    assert "awzeal_win_compat.h" in ps1
    assert "libawzeal_cuda.def" in ps1

    wf = (REPO_ROOT / ".github" / "workflows" / "windows-cuda-build.yml").read_text(encoding="utf-8")
    assert "build-win/libawzeal_cuda.dll" in wf


# ---------------------------------------------------------------------------
# G5: Windows mmap, O_BINARY, and thread-safe seek+read pread fallback
# ---------------------------------------------------------------------------


def test_g5_windows_mmap_and_pread_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # No Unix-only mmap.PROT_READ / mmap.PROT_WRITE in either Python server
    for rel in ("python/awzeal_serve.py", "python/awzeal_qwen4_v2_serve.py", "python/awzeal_qwen4_engine.py"):
        src = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "mmap.PROT_READ" not in src, f"Unix-only mmap.PROT_READ still present in {rel}"
        assert "mmap.PROT_WRITE" not in src, f"Unix-only mmap.PROT_WRITE still present in {rel}"

    # Anonymous RW arena mmap works without PROT_READ/PROT_WRITE
    mm_ar = bz_serve._mmap_anonymous_rw(4096)
    try:
        ptr_ar = bz_serve._mmap_base_addr(mm_ar)
        assert ptr_ar != 0
    finally:
        mm_ar.close()

    # Binary open + ACCESS_READ mmap + base pointer + thread-safe seek+read pread fallback
    sample = bytes(range(256)) * 32  # 8192 bytes including \r\n and 0x1A (Ctrl-Z)
    fpath = tmp_path / "binary_model.bin"
    fpath.write_bytes(sample)

    fd = q4_eng.open_binary_ro(fpath)
    try:
        mm_ro = q4_eng.mmap_readonly(fd, 0)
        try:
            ptr_ro = q4_eng.mmap_base_addr(mm_ro)
            assert ctypes.string_at(ptr_ro, 16) == sample[:16]
        finally:
            mm_ro.close()

        # Simulate Windows environment lacking os.pread
        monkeypatch.delattr(os, "pread", raising=False)
        for fn in (q4_eng.pread_portable, bz_serve._pread):
            errors: list[Exception] = []

            def _worker(tid: int, _fn=fn) -> None:
                try:
                    for step in range(40):
                        off = (tid * 137 + step * 53) % (len(sample) - 128)
                        got = _fn(fd, 128, off)
                        assert got == sample[off : off + 128]
                except Exception as exc:  # pragma: no cover
                    errors.append(exc)

            threads = [threading.Thread(target=_worker, args=(i,)) for i in range(6)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            assert not errors, f"Thread-safe pread fallback failed for {fn}: {errors}"
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# G15: Windows --ple-mode defaults to ram and falls back cleanly from ssd-lru
# ---------------------------------------------------------------------------


def test_g15_windows_ple_mode_default_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    prof_win = ple_cache.resolve_ple_profile("auto", host_ram_gib=16.0, platform="win32")
    assert prof_win.ple_mode == "mmap"
    assert prof_win.kv_quant == "fp16"

    prof_win_32 = ple_cache.resolve_ple_profile("auto", host_ram_gib=32.0, platform="win32")
    assert prof_win_32.ple_mode == "mmap"

    prof_win_64 = ple_cache.resolve_ple_profile("auto", host_ram_gib=64.0, platform="win32")
    assert prof_win_64.ple_mode == "ram"

    prof_win_laptop = ple_cache.resolve_ple_profile("auto", laptop_8gb=True, host_ram_gib=16.0, platform="win32")
    assert prof_win_laptop.ple_mode == "mmap"

    # On Linux, auto with 16 GB RAM still picks ssd-lru
    prof_linux = ple_cache.resolve_ple_profile("auto", host_ram_gib=16.0, platform="linux")
    assert prof_linux.ple_mode == "ssd-lru"

    # ensure_ple_cache_lib fails cleanly on Windows instead of invoking gcc -fPIC into /tmp
    monkeypatch.setattr(ple_cache.sys, "platform", "win32")
    monkeypatch.setattr(ple_cache, "_LIB_CANDIDATES", ())
    with pytest.raises(RuntimeError, match="Windows"):
        ple_cache.ensure_ple_cache_lib(lib_path=None)

    # Verify awzeal_qwen4_v2_serve.py defaults --ple-mode to auto and falls back cleanly to mmap on win32
    q4_src = (REPO_ROOT / "python" / "awzeal_qwen4_v2_serve.py").read_text(encoding="utf-8")
    assert 'os.environ.get("AWZEAL_PLE_MODE", "auto")' in q4_src
    assert "falling back to --ple-mode mmap" in q4_src


# ---------------------------------------------------------------------------
# G17: GGUF tensor type 150 (TYPE_LB2_BIN) in Python server
# ---------------------------------------------------------------------------


def test_g17_gguf_type_150_parses_without_keyerror(tmp_path: Path) -> None:
    assert q4_eng.GGML_BLOCK[150] == (1, 1)

    # Build a synthetic GGUF v3 file containing a type-150 (LB2_BIN) tensor
    def _pack_str(s: str) -> bytes:
        b = s.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    payload = b"LB2B" + bytes(range(60))
    header = bytearray()
    header += b"GGUF"
    header += struct.pack("<IQQ", 3, 1, 1)  # ver=3, 1 tensor, 1 kv
    header += _pack_str("general.architecture") + struct.pack("<I", 8) + _pack_str("qwen4exp")
    header += _pack_str("blk.0.ffn_gate_exps.weight")
    header += struct.pack("<IQ", 1, len(payload))
    header += struct.pack("<IQ", 150, 0)
    data_off = ((len(header) + 31) // 32) * 32
    gguf_path = tmp_path / "lb2_type150.gguf"
    with gguf_path.open("wb") as fh:
        fh.write(header)
        fh.write(b"\x00" * (data_off - len(header)))
        fh.write(payload)

    meta, tensors, got_off = q4_eng.parse_gguf(str(gguf_path))
    assert meta["general.architecture"] == "qwen4exp"
    assert "blk.0.ffn_gate_exps.weight" in tensors
    dims, tt, off, nbytes = tensors["blk.0.ffn_gate_exps.weight"]
    assert dims == (len(payload),)
    assert tt == 150
    assert off == 0
    assert nbytes == len(payload)
    assert got_off == data_off


# ---------------------------------------------------------------------------
# G18: Actionable bz_init error messages for every negative rc in bonsai.c
# ---------------------------------------------------------------------------


def test_g18_all_bonsai_bz_init_error_codes_mapped() -> None:
    bonsai_c = (REPO_ROOT / "src" / "portable" / "bonsai.c").read_text(encoding="utf-8")
    defined_rcs = {
        int(m.group(2))
        for m in re.finditer(r"#define\s+(E_[A-Z0-9_]+)\s+(-\d+)", bonsai_c)
    }
    assert defined_rcs, "Failed to parse E_* constants from src/portable/bonsai.c"
    for rc in sorted(defined_rcs):
        assert rc in bz_serve.BZ_INIT_ERROR_MESSAGES, f"Missing BZ_INIT_ERROR_MESSAGES entry for rc={rc}"
        msg = bz_serve.format_bz_init_error(
            rc,
            ctx=8192,
            arena_mb=512,
            needed_bytes=123456,
            model_path="/models/test-model.gguf",
            arch="superintelligence",
        )
        assert f"rc={rc}" in msg
        assert "test-model.gguf" in msg
        assert len(msg) > 60  # actionable sentence, never bare `bz_init failed rc=-4`

    # Unknown negative rc still yields a clear message
    unknown_msg = bz_serve.format_bz_init_error(-99, ctx=4096, arena_mb=256)
    assert "rc=-99" in unknown_msg
    assert "unknown" in unknown_msg.lower()


# ---------------------------------------------------------------------------
# G14: 16 GB GPU guide recommends 256-expert AitherZeal 35B v2
# ---------------------------------------------------------------------------


def test_g14_16gb_gpu_guide_recommends_256e_and_documents_fp16_default() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    rust_readme = (REPO_ROOT / "rust" / "awzeal-d" / "README.md").read_text(encoding="utf-8")
    assert "10.5 GB" in readme
    assert "16 GB+" in readme
    assert "19/20" in readme
    assert "--kv-quant fp16" in readme
    assert "10.5 GB" in rust_readme
    assert "16 GB+" in rust_readme
    assert "--kv-quant fp16" in rust_readme


# ---------------------------------------------------------------------------
# N45: Client disconnect cancellation in awzeal_serve & awzeal_qwen4_v2_serve
# ---------------------------------------------------------------------------


def test_n45_awzeal_serve_stops_decode_immediately_on_disconnect() -> None:
    # Build a lightweight AwzealBonsaiEngine without loading native C libraries
    eng = object.__new__(bz_serve.AwzealBonsaiEngine)
    eng.ctx = 1024
    eng.vocab_size = 16
    eng._lock = threading.RLock()
    eng._cuda_lib = None
    eng._batch_ready = False
    eng.draft_url = ""
    eng._eos_ids = {2}
    eng._is_mistral3 = False
    eng._apply_lora_key_locked = lambda _k: None  # type: ignore[method-assign]
    eng._format_prompt = lambda msgs, **kw: "hi"  # type: ignore[method-assign]

    # Case 1: fast greedy bz_begin/bz_next loop stops on disconnect
    calls = {"next": 0, "end": 0}
    disconnected = {"flag": False}

    class _FakeLibFast:
        def bz_reset(self) -> int:
            return 0

        def bz_stat(self, _x: int) -> int:
            return 0

        def bz_begin(self, _p: bytes, _t: int) -> int:
            return 4

        def bz_next(self, buf: Any, _cap: int) -> int:
            calls["next"] += 1
            buf[0] = b"a"
            if calls["next"] >= 3:
                disconnected["flag"] = True
            return 1

        def bz_end(self) -> int:
            calls["end"] += 1
            return 0

    eng.lib = _FakeLibFast()
    out = list(
        eng.generate_stream(
            [{"role": "user", "content": "hi"}],
            max_tokens=100,
            temperature=0.0,
            cancel_check=lambda: disconnected["flag"],
        )
    )
    assert len(out) == 3
    assert calls["next"] == 3
    assert calls["end"] == 1

    # Case 2: native-token bz_eval prefill/decode loop stops on disconnect
    eval_calls = {"n": 0}
    disconnected2 = {"flag": False}
    dummy_logits = (ctypes.c_float * 16)(*([0.0] * 5 + [10.0] + [0.0] * 10))
    dummy_logits_ptr = ctypes.cast(dummy_logits, ctypes.c_void_p).value

    class _FakeLibEval:
        def bz_reset(self) -> int:
            return 0

        def bz_tokenize(self, *_a: Any) -> int:
            return 1

        def bz_eval(self, *_a: Any) -> int:
            eval_calls["n"] += 1
            if eval_calls["n"] >= 3:
                disconnected2["flag"] = True
            return int(dummy_logits_ptr)

        def bz_argmax(self, _p: Any) -> int:
            return 5

        def bz_piece(self, _tid: int, buf: Any, _cap: int) -> int:
            buf[0] = b"x"
            return 1

    eng.lib = _FakeLibEval()
    eng._piece_bytes = lambda _tid, _buf: b"x"  # type: ignore[method-assign]
    out2 = list(
        eng.generate_stream(
            [{"role": "user", "content": "hi"}],
            max_tokens=100,
            temperature=0.0,
            prompt_ids_override=[1, 2, 3],
            cancel_check=lambda: disconnected2["flag"],
        )
    )
    # 1 prefill call + 2 decode eval calls -> stopped promptly instead of running 100 steps
    assert eval_calls["n"] <= 4
    assert len(out2) <= 3


def test_n45_awzeal_qwen4_v2_cancels_on_disconnect_and_closed_socket() -> None:
    # 1. Scheduler _prune_cancelled checks cancel_check between decode steps
    sched = object.__new__(q4_serve._ContinuousBatchScheduler)
    sched.stats = {"cancelled_prefill": 0, "cancelled_decode": 0, "cancelled_pending": 0}
    finished: list[tuple[str, str | None]] = []
    sched._finish_req = lambda r, reason=None: finished.append((r.req_id, reason))  # type: ignore[method-assign]

    req_alive = q4_serve._GenRequest(
        req_id="alive", priority=1, seq_no=1, prompt_ids=[1, 2],
        max_new_tokens=64, temperature=0.0, top_p=1.0, stop_strs=[],
        cancel_check=lambda: False,
    )
    req_gone = q4_serve._GenRequest(
        req_id="gone", priority=1, seq_no=2, prompt_ids=[1, 2],
        max_new_tokens=64, temperature=0.0, top_p=1.0, stop_strs=[],
        cancel_check=lambda: True,
    )
    sched._prefilling = []
    sched._decoding = [req_alive, req_gone]
    sched._prune_cancelled()

    assert [r.req_id for r in sched._decoding] == ["alive"]
    assert req_gone.cancelled.is_set()
    assert sched.stats["cancelled_decode"] == 1
    assert finished == [("gone", "cancelled")]

    # 2. Handler _client_gone + _next_event detects a closed peer TCP socket immediately even with queued tokens
    HandlerCls = q4_serve._make_handler(sched)
    s_client, s_server = socket.socketpair()
    try:
        h = object.__new__(HandlerCls)
        h.connection = s_server
        assert h._client_gone() is False

        req = q4_serve._GenRequest(
            req_id="stream1", priority=1, seq_no=3, prompt_ids=[1],
            max_new_tokens=64, temperature=0.0, top_p=1.0, stop_strs=[],
        )
        req.out_q.put(("delta", "hello"))
        assert h._next_event(req) == ("delta", "hello")

        # Client disconnects (FIN) while more events are already queued
        s_client.close()
        req.out_q.put(("delta", "world"))
        assert h._client_gone() is True
        assert h._next_event(req) is None
        assert req.cancelled.is_set()
    finally:
        try:
            s_client.close()
        except OSError:
            pass
        try:
            s_server.close()
        except OSError:
            pass
