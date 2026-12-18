"""Tests for Mistral 3 (AitherCore-14B) llama_4_scaling, YaRN math, and awzeal-core loader check."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "tools"))

import check_mistral3_loader as cml


def test_llama4_attn_scale_exact_buckets() -> None:
    assert cml.llama4_attn_scale(0) == pytest.approx(1.0)
    assert cml.llama4_attn_scale(16383) == pytest.approx(1.0)
    assert cml.llama4_attn_scale(16384) == pytest.approx(1.0 + 0.1 * math.log(2.0))
    assert cml.llama4_attn_scale(32768) == pytest.approx(1.0 + 0.1 * math.log(3.0))
    assert cml.llama4_attn_scale(262144) == pytest.approx(1.0 + 0.1 * math.log(17.0))


def test_yarn_inv_freq_monotonic_and_interpolated() -> None:
    freqs = [cml.yarn_inv_freq(i) for i in range(64)]
    assert freqs[0] == pytest.approx(1.0)
    assert freqs[-1] < freqs[0]
    # Lowest frequency (highest pair_idx) is fully interpolated by yarn_factor=16
    raw_last = 1.0 / (1_000_000_000.0 ** ((2.0 * 63) / 128.0))
    assert freqs[-1] == pytest.approx(raw_last / 16.0, rel=1e-5)


def test_ministral3_14b_footprints_and_h128_alignment() -> None:
    cfg = {
        "text_config": {
            "hidden_size": 5120,
            "intermediate_size": 16384,
            "num_hidden_layers": 40,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "vocab_size": 131072,
        }
    }
    fp = cml.estimate_mistral3_footprints_gib(cfg)
    assert fp["h128_compatible"] is True
    assert 13.0 < fp["text_params_b"] < 14.2
    assert 3.2 <= fp["ptq1_0_gib"] <= 4.5
    assert 4.0 <= fp["hadamard_ptq2_a32_gib"] <= 5.5
    assert fp["fits_8gb_gpu_ptq1"] is True
    assert fp["fits_12gb_laptop_ptq2_a32"] is True


def test_awzeal_core_seams_report_new_headers() -> None:
    seams = cml.check_awzeal_core_seams(REPO_ROOT)
    assert seams["cpu_scaling_header_present"] is True
    assert seams["cuda_scaling_kernel_present"] is True
    assert seams["portable_dense_gqa_base_present"] is True
