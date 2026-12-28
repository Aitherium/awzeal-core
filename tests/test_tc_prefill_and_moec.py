"""Regression tests for cuBLAS TensorCore dense prefill and high-coalesce MoE prefill."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_qwen4_v2_wires_cublas_tc_prefill() -> None:
    text = (ROOT / "src" / "cuda" / "awzeal_qwen4_v2.cu").read_text(encoding="utf-8")
    assert "#include <cublas_v2.h>" in text or '#include "awzeal_blas_compat.h"' in text
    assert "k_dequant_q4k_to_fp16" in text
    assert "k_dequant_q6k_to_fp16" in text
    assert "k_f32_to_fp16_tc" in text
    assert "CUDA_R_16F" in text
    assert "launch_gemm_prefill_tc(" in text
    assert "AWZEAL_PREFILL_TC" in text
    assert "cublasDestroy(e->cublas)" in text
    # Guarded strictly to chunked prefill B >= 16 so B<=16 decode CUDA graphs stay untouched
    assert "if (!is_chunk || !e || !e->use_tc_prefill" in text
    assert text.count("launch_gemm_prefill_tc(e, is_chunk,") >= 15


def test_moec_keeps_ada_safe_defaults() -> None:
    text = (ROOT / "src" / "cuda" / "awzeal_moe_coalesced.cuh").read_text(encoding="utf-8")
    assert "ch = env > 0 ? env : 2;" in text
    assert "return B <= 1 ? 1 : B <= 2 ? 2 : 4;" in text
