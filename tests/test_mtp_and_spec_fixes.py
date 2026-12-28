"""Regression tests for awzeal_spec.cuh, awzeal_mtp.cuh, awzeal_qwen4_v2_unified.cu, and SpecScheduler PLE prep."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_spec_cuh_passes_layer_index_to_moe_launcher() -> None:
    text = (ROOT / "src" / "cuda" / "awzeal_spec.cuh").read_text(encoding="utf-8")
    calls = re.findall(r"q4_launch_moe_routed_and_shared\(([^)]+)\)", text)
    assert len(calls) >= 2, f"expected >=2 q4_launch_moe_routed_and_shared calls, got {calls}"
    for arg_str in calls:
        args = [a.strip() for a in arg_str.split(",")]
        assert len(args) == 6, f"expected 6 args (e, L, il, B, mch, st), got {args}"
        assert args[2] == "il", f"third arg must be layer index il, got {args}"


def test_mtp_cuh_matches_q4_max_b_and_tiles_q8_gemm() -> None:
    text = (ROOT / "src" / "cuda" / "awzeal_mtp.cuh").read_text(encoding="utf-8")
    assert "#define MTP_MAX_B      Q4_MAX_B" in text
    assert "mtp_launch_q8_b_tile(" in text
    assert "for (int off = 0; off < B; off += 16)" in text
    assert "q4_mtp_on_prefill_subchunk_slice(" in text
    assert "[awzeal-mtp] propose stage1 CUDA error:" in text


def test_qwen4_v2_cu_checks_stream_sync_errors() -> None:
    text = (ROOT / "src" / "cuda" / "awzeal_qwen4_v2.cu").read_text(encoding="utf-8")
    assert "[awzeal-qwen4-v2] q4_prefill_chunk CUDA error:" in text
    assert "[awzeal-qwen4-v2] q4_batch_decode CUDA error:" in text
    assert "[awzeal-qwen4-v2] q4_batch_decode_sampled CUDA error:" in text


def test_unified_cu_exports_mtp_dflash2_feature_bits() -> None:
    text = (ROOT / "src" / "cuda" / "awzeal_qwen4_v2_unified.cu").read_text(encoding="utf-8")
    assert "q4_mtp_is_ready(handle)" in text
    assert "q4_df2_is_ready(handle)" in text
    assert "q4_lb2_v3_abi" in text


def test_spec_serve_prepares_ple_carray_before_spec_and_decode() -> None:
    text = (ROOT / "python" / "awzeal_qwen4_v2_spec_serve.py").read_text(encoding="utf-8")
    assert text.count("eng.prepare_ple_carray(") >= 2
