"""AWWM v2 binary bundle header (128-byte backward-compatible superset of AWWM v1).

Extends the 48 reserved bytes of ``AwwmHeaderV1`` in
``src/cuda/awzeal_worldmodel_trt.cu`` without breaking any v1 ``.plan`` file:

  Bytes   0..79 : Identical to AWWM v1 (magic, version, encoder/transition
                  engine offsets & sizes, max_batch, latent_dim, action_dim,
                  max_horizon, arch_flags, flags, gamma, sigma_min/max,
                  latent_clip).
  Bytes  80..95 : Engine 2 (optional Level-1 H-JEPA macro transition engine
                  offset & size).
  Bytes  96..115: v2 geometry (macro_stride, num_options, num_modes, num_slots,
                  slot_dim).
  Bytes 116..119: default CVaR tail quantile ``cvar_alpha`` (float32).
  Bytes 120..127: 8 bytes reserved (zero-filled).
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Tuple

AWWM_MAGIC = 0x4D575741  # "AWWM" little-endian
AWWM_VERSION_V1 = 1
AWWM_VERSION_V2 = 2
AWWM_HEADER_SIZE = 128

AWWM_ARCH_GENERIC = 0
AWWM_ARCH_JEPA = 1
AWWM_ARCH_DREAMER = 2
AWWM_ARCH_RSSM = 3
AWWM_ARCH_HJEPA = 4
AWWM_ARCH_LVJEPA = 5
AWWM_ARCH_SLOT_CJEPA = 6

AWWM_FLAG_FP16 = 1 << 0
AWWM_FLAG_RESIDUAL_Z = 1 << 1
AWWM_FLAG_HIERARCHICAL = 1 << 2
AWWM_FLAG_STOCHASTIC = 1 << 3
AWWM_FLAG_SLOT_FACTORED = 1 << 4

ARCH_NAMES = {
    AWWM_ARCH_GENERIC: "generic",
    AWWM_ARCH_JEPA: "jepa",
    AWWM_ARCH_DREAMER: "dreamer",
    AWWM_ARCH_RSSM: "rssm",
    AWWM_ARCH_HJEPA: "hjepa",
    AWWM_ARCH_LVJEPA: "lvjepa",
    AWWM_ARCH_SLOT_CJEPA: "slot_cjepa",
}

# Exact C layout (little-endian, 128 bytes total):
# <2I 4Q 6I 4f 2Q 5I f 8s
# 8 + 32 + 24 + 16 + 16 + 20 + 4 + 8 = 128 bytes
_HEADER_FMT = "<2I4Q6I4f2Q5If8s"
assert struct.calcsize(_HEADER_FMT) == AWWM_HEADER_SIZE


@dataclass(frozen=True)
class AwwmHeader:
    """Typed representation of an AWWM v1/v2 128-byte binary header."""

    version: int = AWWM_VERSION_V2
    encoder_offset: int = 0
    encoder_size: int = 0
    transition_offset: int = AWWM_HEADER_SIZE
    transition_size: int = 0
    max_batch: int = 1024
    latent_dim: int = 256
    action_dim: int = 25
    max_horizon: int = 20
    arch_flags: int = AWWM_ARCH_JEPA
    flags: int = AWWM_FLAG_RESIDUAL_Z
    gamma: float = 0.99
    sigma_min: float = 1e-4
    sigma_max: float = 10.0
    latent_clip: float = 10.0
    # v2 extension fields (all 0 in v1 bundles)
    macro_transition_offset: int = 0
    macro_transition_size: int = 0
    macro_stride: int = 0
    num_options: int = 0
    num_modes: int = 1
    num_slots: int = 0
    slot_dim: int = 0
    cvar_alpha: float = 0.0

    @property
    def arch_name(self) -> str:
        return ARCH_NAMES.get(self.arch_flags & 0xFF, "generic")

    def validate(self) -> None:
        if self.version not in (AWWM_VERSION_V1, AWWM_VERSION_V2):
            raise ValueError(f"unsupported AWWM version: {self.version}")
        if self.max_batch <= 0 or self.latent_dim <= 0 or self.action_dim <= 0:
            raise ValueError("max_batch, latent_dim, and action_dim must be > 0")
        if self.max_horizon <= 0:
            raise ValueError("max_horizon must be > 0")
        if not (0.0 < self.gamma <= 1.0):
            raise ValueError(f"gamma={self.gamma} outside (0, 1]")
        if self.flags & AWWM_FLAG_HIERARCHICAL:
            if self.macro_stride <= 1 or self.num_options <= 0:
                raise ValueError(
                    "hierarchical flag requires macro_stride > 1 and num_options > 0"
                )
        if self.flags & AWWM_FLAG_STOCHASTIC:
            if self.num_modes < 2:
                raise ValueError("stochastic flag requires num_modes >= 2")
            if self.cvar_alpha < 0.0 or self.cvar_alpha > 1.0:
                raise ValueError(f"cvar_alpha={self.cvar_alpha} outside [0, 1]")
        if self.flags & AWWM_FLAG_SLOT_FACTORED:
            if self.num_slots < 2 or self.slot_dim <= 0:
                raise ValueError(
                    "slot-factored flag requires num_slots >= 2 and slot_dim > 0"
                )
            if self.num_slots * self.slot_dim != self.latent_dim:
                raise ValueError(
                    f"num_slots ({self.num_slots}) * slot_dim ({self.slot_dim}) "
                    f"!= latent_dim ({self.latent_dim})"
                )

    def pack(self) -> bytes:
        self.validate()
        return struct.pack(
            _HEADER_FMT,
            AWWM_MAGIC,
            self.version,
            self.encoder_offset,
            self.encoder_size,
            self.transition_offset,
            self.transition_size,
            self.max_batch,
            self.latent_dim,
            self.action_dim,
            self.max_horizon,
            self.arch_flags,
            self.flags,
            float(self.gamma),
            float(self.sigma_min),
            float(self.sigma_max),
            float(self.latent_clip),
            self.macro_transition_offset,
            self.macro_transition_size,
            self.macro_stride,
            self.num_options,
            self.num_modes,
            self.num_slots,
            self.slot_dim,
            float(self.cvar_alpha),
            b"\x00" * 8,
        )

    @classmethod
    def unpack(cls, raw: bytes) -> "AwwmHeader":
        if len(raw) < AWWM_HEADER_SIZE:
            raise ValueError(f"buffer too short: {len(raw)} < {AWWM_HEADER_SIZE}")
        fields = struct.unpack(_HEADER_FMT, raw[:AWWM_HEADER_SIZE])
        magic = fields[0]
        if magic != AWWM_MAGIC:
            raise ValueError(f"invalid AWWM magic: 0x{magic:08x}")
        version = fields[1]
        hdr = cls(
            version=version,
            encoder_offset=fields[2],
            encoder_size=fields[3],
            transition_offset=fields[4],
            transition_size=fields[5],
            max_batch=fields[6],
            latent_dim=fields[7],
            action_dim=fields[8],
            max_horizon=fields[9],
            arch_flags=fields[10],
            flags=fields[11],
            gamma=fields[12],
            sigma_min=fields[13],
            sigma_max=fields[14],
            latent_clip=fields[15],
            macro_transition_offset=fields[16] if version >= 2 else 0,
            macro_transition_size=fields[17] if version >= 2 else 0,
            macro_stride=fields[18] if version >= 2 else 0,
            num_options=fields[19] if version >= 2 else 0,
            num_modes=fields[20] if version >= 2 else 1,
            num_slots=fields[21] if version >= 2 else 0,
            slot_dim=fields[22] if version >= 2 else 0,
            cvar_alpha=fields[23] if version >= 2 else 0.0,
        )
        hdr.validate()
        return hdr


def pack_bundle(
    header: AwwmHeader,
    transition_engine: bytes,
    encoder_engine: bytes = b"",
    macro_transition_engine: bytes = b"",
) -> bytes:
    """Pack up to 3 TensorRT plan blobs into one self-describing AWWM bundle."""
    offset = AWWM_HEADER_SIZE
    enc_off = offset if encoder_engine else 0
    enc_sz = len(encoder_engine)
    offset += enc_sz

    tr_off = offset
    tr_sz = len(transition_engine)
    offset += tr_sz

    macro_off = offset if macro_transition_engine else 0
    macro_sz = len(macro_transition_engine)

    final_hdr = AwwmHeader(
        version=header.version,
        encoder_offset=enc_off,
        encoder_size=enc_sz,
        transition_offset=tr_off,
        transition_size=tr_sz,
        max_batch=header.max_batch,
        latent_dim=header.latent_dim,
        action_dim=header.action_dim,
        max_horizon=header.max_horizon,
        arch_flags=header.arch_flags,
        flags=header.flags,
        gamma=header.gamma,
        sigma_min=header.sigma_min,
        sigma_max=header.sigma_max,
        latent_clip=header.latent_clip,
        macro_transition_offset=macro_off,
        macro_transition_size=macro_sz,
        macro_stride=header.macro_stride,
        num_options=header.num_options,
        num_modes=header.num_modes,
        num_slots=header.num_slots,
        slot_dim=header.slot_dim,
        cvar_alpha=header.cvar_alpha,
    )
    return final_hdr.pack() + encoder_engine + transition_engine + macro_transition_engine


def unpack_bundle(raw: bytes) -> Tuple[AwwmHeader, bytes, bytes, bytes]:
    """Unpack an AWWM v1 or v2 bundle into (header, encoder, transition, macro)."""
    hdr = AwwmHeader.unpack(raw)
    enc = (
        raw[hdr.encoder_offset : hdr.encoder_offset + hdr.encoder_size]
        if hdr.encoder_size
        else b""
    )
    tr = raw[hdr.transition_offset : hdr.transition_offset + hdr.transition_size]
    macro = (
        raw[
            hdr.macro_transition_offset : hdr.macro_transition_offset
            + hdr.macro_transition_size
        ]
        if hdr.macro_transition_size
        else b""
    )
    if len(enc) != hdr.encoder_size or len(tr) != hdr.transition_size or len(macro) != hdr.macro_transition_size:
        raise ValueError("truncated AWWM bundle payload")
    return hdr, enc, tr, macro
