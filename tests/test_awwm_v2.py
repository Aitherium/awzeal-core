"""Unit tests for AWWM v2 128-byte header & v1 backward compatibility."""

from __future__ import annotations

import struct
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from awzeal_awwm_v2 import (
    AWWM_ARCH_HJEPA,
    AWWM_ARCH_JEPA,
    AWWM_ARCH_LVJEPA,
    AWWM_ARCH_SLOT_CJEPA,
    AWWM_FLAG_FP16,
    AWWM_FLAG_HIERARCHICAL,
    AWWM_FLAG_RESIDUAL_Z,
    AWWM_FLAG_SLOT_FACTORED,
    AWWM_FLAG_STOCHASTIC,
    AWWM_HEADER_SIZE,
    AWWM_MAGIC,
    AWWM_VERSION_V1,
    AWWM_VERSION_V2,
    AwwmHeader,
    pack_bundle,
    unpack_bundle,
)


def test_v1_binary_compatibility() -> None:
    """Raw 128-byte AWWM v1 header unpacks identically with v2 defaults."""
    raw_v1 = struct.pack(
        "<2I4Q6I4f48s",
        AWWM_MAGIC,
        AWWM_VERSION_V1,
        0,
        0,
        128,
        4,
        1024,
        256,
        25,
        20,
        AWWM_ARCH_JEPA,
        AWWM_FLAG_FP16 | AWWM_FLAG_RESIDUAL_Z,
        0.99,
        1e-4,
        10.0,
        10.0,
        b"\x00" * 48,
    )
    assert len(raw_v1) == AWWM_HEADER_SIZE
    hdr, enc, tr, macro = unpack_bundle(raw_v1 + b"TRT1")
    assert hdr.version == 1
    assert hdr.arch_name == "jepa"
    assert hdr.macro_stride == 0
    assert hdr.num_modes == 1
    assert enc == b"" and tr == b"TRT1" and macro == b""


def test_v2_hjepa_bundle_roundtrip() -> None:
    hdr = AwwmHeader(
        version=AWWM_VERSION_V2,
        max_batch=1024,
        latent_dim=256,
        action_dim=25,
        max_horizon=20,
        arch_flags=AWWM_ARCH_HJEPA,
        flags=AWWM_FLAG_FP16 | AWWM_FLAG_RESIDUAL_Z | AWWM_FLAG_HIERARCHICAL,
        macro_stride=10,
        num_options=16,
    )
    blob = pack_bundle(hdr, b"FAST_TRT", b"ENC_TRT", b"MACRO_TRT")
    h2, enc, tr, macro = unpack_bundle(blob)
    assert h2.arch_name == "hjepa"
    assert h2.macro_stride == 10
    assert h2.num_options == 16
    assert enc == b"ENC_TRT" and tr == b"FAST_TRT" and macro == b"MACRO_TRT"


def test_v2_lvjepa_and_slot_validation() -> None:
    lv = AwwmHeader(
        arch_flags=AWWM_ARCH_LVJEPA,
        flags=AWWM_FLAG_RESIDUAL_Z | AWWM_FLAG_STOCHASTIC,
        num_modes=4,
        cvar_alpha=0.25,
    )
    assert AwwmHeader.unpack(lv.pack()).num_modes == 4

    slot = AwwmHeader(
        latent_dim=256,
        arch_flags=AWWM_ARCH_SLOT_CJEPA,
        flags=AWWM_FLAG_RESIDUAL_Z | AWWM_FLAG_SLOT_FACTORED,
        num_slots=8,
        slot_dim=32,
    )
    assert AwwmHeader.unpack(slot.pack()).num_slots == 8

    bad_slot = AwwmHeader(
        latent_dim=256,
        arch_flags=AWWM_ARCH_SLOT_CJEPA,
        flags=AWWM_FLAG_SLOT_FACTORED,
        num_slots=7,
        slot_dim=32,
    )
    with pytest.raises(ValueError, match="latent_dim"):
        bad_slot.pack()
