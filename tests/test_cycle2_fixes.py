"""Regression tests for Cycle-2 awzeal-core fixes: N49 (auto CPU threads), R6 (Windows CUDA DLL dirs), N52 (default alias)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "python"))

import awzeal_serve
import awzeal_qwen4_v2_serve


def test_n49_default_cpu_threads_matches_4_core_host_never_oversubscribes(monkeypatch):
    monkeypatch.delenv("AWZEAL_THREADS", raising=False)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert awzeal_serve.default_cpu_threads() == 4

    # Parser defaults --threads to 0 (auto), never hardcoded 8
    ap = awzeal_serve.build_arg_parser()
    args = ap.parse_args(["--model", "/tmp/AitherCore-8B-Mixed.gguf"])
    assert args.threads == 0


def test_n49_env_override_honored(monkeypatch):
    monkeypatch.setenv("AWZEAL_THREADS", "6")
    assert awzeal_serve.default_cpu_threads() == 6


def test_n52_default_alias_uses_model_filename_stem():
    ap = awzeal_serve.build_arg_parser()
    args = ap.parse_args(["--model", "/models/AitherCore-8B-Mixed-PTQ2_A32.gguf"])
    assert args.alias == ""
    assert awzeal_serve.default_model_alias(args.model, args.alias) == "AitherCore-8B-Mixed-PTQ2_A32"
    assert awzeal_serve.default_model_alias(args.model, "custom-alias") == "custom-alias"


def test_r6_windows_dll_directory_registration(tmp_path, monkeypatch):
    dll_dir = tmp_path / "build-win"
    dll_dir.mkdir()
    cuda_bin = tmp_path / "cuda" / "bin"
    cuda_bin.mkdir(parents=True)
    (cuda_bin / "cublas64_12.dll").write_bytes(b"")

    added = []
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(os, "add_dll_directory", lambda d: (added.append(d), object())[1], raising=False)
    monkeypatch.setenv("CUDA_PATH", str(tmp_path / "cuda"))
    monkeypatch.setenv("PATH", str(cuda_bin))

    res1 = awzeal_serve.register_windows_dll_dirs(str(dll_dir / "libawzeal_cuda.dll"))
    assert str(dll_dir.resolve()) in res1
    assert str(cuda_bin.resolve()) in res1

    res2 = awzeal_qwen4_v2_serve.register_windows_dll_dirs(str(dll_dir / "libawzeal_qwen4_v2.dll"))
    assert str(dll_dir.resolve()) in res2
    assert str(cuda_bin.resolve()) in res2


def test_r6_build_windows_ps1_copies_cuda_runtime_dlls():
    ps1 = (REPO_ROOT / "tools" / "build_windows.ps1").read_text(encoding="utf-8")
    assert "cublas64_*.dll" in ps1
    assert "cublasLt64_*.dll" in ps1
    assert "cudart64_*.dll" in ps1
