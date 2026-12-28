"""Regression tests for published speculative-decoding & MTP runtime files
(awzeal_spec_verify.py, awzeal_qwen4_v2_spec_serve.py, awzeal_qwen4_v2_unified.cu,
and Windows/Linux build exports).
"""
from __future__ import annotations

import ctypes
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import awzeal_qwen4_v2_serve as q4_srv
import awzeal_qwen4_v2_spec_serve as spec_srv
import awzeal_spec_verify as spec_ver


def test_spec_modules_importable_and_portable() -> None:
    assert callable(spec_ver.load_mtp_gguf)
    assert callable(spec_ver.load_dflash2_safetensors)
    assert issubclass(spec_srv.SpecScheduler, q4_srv._ContinuousBatchScheduler)
    # Windows portability: load_mtp_gguf must use open_binary_ro / pread_portable, not os.pread
    src = (ROOT / "python" / "awzeal_spec_verify.py").read_text(encoding="utf-8")
    assert "os.pread(" not in src
    assert "pread_portable(" in src


def test_unified_cuda_tu_and_windows_def_export_spec_and_mtp() -> None:
    unified_cu = (ROOT / "src" / "cuda" / "awzeal_qwen4_v2_unified.cu").read_text(encoding="utf-8")
    assert '#include "awzeal_spec.cuh"' in unified_cu
    assert "q4_unified_features" in unified_cu

    def_txt = (ROOT / "tools" / "awzeal_qwen4_v2.def").read_text(encoding="utf-8")
    for sym in (
        "q4_mtp_init",
        "q4_mtp_load_tensor",
        "q4_mtp_propose",
        "q4_spec_init",
        "q4_spec_step",
        "q4_sam_create",
        "q4_unified_features",
    ):
        assert sym in def_txt, f"missing Windows export: {sym}"

    ps1 = (ROOT / "tools" / "build_windows.ps1").read_text(encoding="utf-8")
    assert "awzeal_qwen4_v2_unified.cu" in ps1


def test_select_scheduler_cls_picks_spec_scheduler_when_q4_spec_step_present(monkeypatch) -> None:
    monkeypatch.setenv("AWZEAL_SPEC", "1")
    fake_lib = type("_Lib", (), {"q4_spec_step": lambda *a: 0})()
    fake_eng = type("_Eng", (), {"lib": fake_lib})()
    cls = q4_srv._select_scheduler_cls(fake_eng)
    assert cls is spec_srv.SpecScheduler


def test_spec_scheduler_auto_selects_mtp_drafter_when_mtp_ready(monkeypatch) -> None:
    monkeypatch.delenv("AWZEAL_SPEC_DRAFTER", raising=False)

    class _Fn:
        def __init__(self, fn: Any) -> None:
            self._fn = fn
            self.argtypes: Any = None
            self.restype: Any = None

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            return self._fn(*args, **kwargs)

    class _FakeLib:
        q4_spec_init = _Fn(lambda _h, _k: 0)
        q4_spec_free = _Fn(lambda _h: None)
        q4_spec_step = _Fn(lambda *a: 1)
        q4_spec_verify = _Fn(lambda *a: 0)
        q4_spec_commit = _Fn(lambda *a: 0)
        q4_spec_stats = _Fn(lambda *a: None)
        q4_spec_state_floats = _Fn(lambda: 0)
        q4_spec_dump_state = _Fn(lambda *a: 0)
        q4_spec_get_logits = _Fn(lambda *a: None)
        q4_mtp_init = _Fn(lambda *a: 0)
        q4_mtp_free = _Fn(lambda *a: None)
        q4_mtp_load_tensor = _Fn(lambda *a: 0)
        q4_mtp_read_tensor = _Fn(lambda *a: 0)
        q4_mtp_is_ready = _Fn(lambda _h: 1)
        q4_mtp_weight_bytes = _Fn(lambda _h: 247552032)
        q4_mtp_propose = _Fn(lambda *a: 0)
        q4_mtp_forward_debug = _Fn(lambda *a: 0)
        q4_slot_reset = _Fn(lambda *a: None)
        q4_prefill_chunk = _Fn(lambda *a: 0)
        q4_batch_decode = _Fn(lambda *a: 0)
        q4_batch_decode_sampled = _Fn(lambda *a: 0)
        q4_sample_last_gpu = _Fn(lambda *a: 0)

    sched = object.__new__(spec_srv.SpecScheduler)
    sched.engine = type("_E", (), {"lib": _FakeLib(), "handle": ctypes.c_void_p(1), "ple_n_heads": 16, "tok": None})()
    sched._spec_ready = False
    sched.spec_enabled = True
    sched.spec_drafter = "sam"
    sched.spec_k = 7
    sched.spec_idioms = False
    sched.spec_depth_ctrl_env = ""
    sched._spec_init()
    assert sched.spec_drafter == "mtp"
    assert sched.spec_enabled is True
