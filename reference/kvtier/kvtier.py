# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
# Copyright 2026 Aitherium
"""kvtier: reference implementation of semantic KV-block tiering.

Each KV block carries a 64-dim FP16 Matryoshka (MRL) tag (128 B) and a pin
class. Under memory pressure the lowest-relevance, non-pinned blocks are
demoted to a host tier (dict) or a disk tier (directory), leaving a tombstone.
Restore fails closed on tenant or integrity mismatch and re-applies RoPE by the
position delta. Reference code for a defensive publication, not the production
engine.
"""
from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path

import numpy as np

MRL_DIM = 64
ROPE_BASE = 10000.0


class PinClass(IntEnum):
    PINNED_SYSTEM = 0
    PINNED_ONTOLOGY = 1
    NORMAL = 2
    EPHEMERAL_LOG = 3


PINNED = frozenset({PinClass.PINNED_SYSTEM, PinClass.PINNED_ONTOLOGY})


class TenantMismatch(PermissionError):
    """Restore attempted by a tenant that does not own the block."""


class IntegrityError(ValueError):
    """Demoted K/V bytes do not match the tombstone's sha256."""


@dataclass
class KVBlock:
    block_id: str
    tenant_id: str
    seq_start: int
    pos: int              # RoPE position of the block's first token
    k: np.ndarray         # (seq_len, n_kv_heads, head_dim), RoPE already applied
    v: np.ndarray         # same shape as k
    tag: np.ndarray       # (MRL_DIM,) float16
    pin: PinClass = PinClass.NORMAL

    def __post_init__(self):
        self.tag = np.asarray(self.tag, dtype=np.float16).reshape(MRL_DIM)
        if self.k.shape != self.v.shape or self.k.dtype != self.v.dtype:
            raise ValueError("k and v must share shape and dtype")

    @property
    def seq_len(self) -> int:
        return int(self.k.shape[0])

    @property
    def nbytes(self) -> int:
        return self.k.nbytes + self.v.nbytes


@dataclass(frozen=True)
class Tombstone:
    block_id: str
    seq_start: int
    seq_len: int
    original_pos: int
    sha256: str           # over raw K bytes || raw V bytes
    tenant_id: str
    tier: str             # "host" | "disk"
    pin: PinClass
    tag: bytes            # 128 B FP16 MRL tag, kept for future scoring
    shape: tuple
    dtype: str


def score(query_mrl, tags) -> np.ndarray:
    """Cosine similarity of one query against (n, MRL_DIM) FP16 tags."""
    q = np.asarray(query_mrl, dtype=np.float16).astype(np.float32).reshape(-1)
    t = np.asarray(tags, dtype=np.float16).astype(np.float32).reshape(-1, q.size)
    denom = np.linalg.norm(t, axis=1) * np.linalg.norm(q)
    return np.divide(t @ q, denom, out=np.zeros(t.shape[0], np.float32), where=denom > 0)


def rope_rotate(x: np.ndarray, pos, base: float = ROPE_BASE) -> np.ndarray:
    """Standard rotary embedding (half-split / NeoX layout) by position(s) pos.

    x: (seq, heads, head_dim). pos: scalar (same shift for all tokens) or (seq,).
    Rotations compose: rope_rotate(rope_rotate(x, a), b) == rope_rotate(x, a+b).
    """
    d = x.shape[-1]
    if d % 2:
        raise ValueError("head_dim must be even")
    half = d // 2
    inv_freq = base ** (-np.arange(half, dtype=np.float64) * 2.0 / d)
    p = np.broadcast_to(np.asarray(pos, dtype=np.float64), (x.shape[0],))
    ang = (p[:, None] * inv_freq[None, :])[:, None, :]           # (seq, 1, half)
    c, s = np.cos(ang), np.sin(ang)
    xf = x.astype(np.float64)
    x1, x2 = xf[..., :half], xf[..., half:]
    out = np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)
    return out.astype(x.dtype)


def _sha(k: np.ndarray, v: np.ndarray) -> str:
    return hashlib.sha256(k.tobytes() + v.tobytes()).hexdigest()


class KVTierStore:
    """Device-resident blocks plus host (dict) and disk (directory) tiers."""

    def __init__(self, disk_dir: str | os.PathLike | None = None):
        self.device: dict[str, KVBlock] = {}
        self.host: dict[str, bytes] = {}
        self.disk_dir = Path(disk_dir) if disk_dir is not None else None
        self.tombstones: dict[str, Tombstone] = {}
        if self.disk_dir is not None:
            self.disk_dir.mkdir(parents=True, exist_ok=True)

    # -- residency -----------------------------------------------------------
    def insert(self, block: KVBlock) -> None:
        if block.block_id in self.device or block.block_id in self.tombstones:
            raise KeyError(f"duplicate block_id {block.block_id!r}")
        self.device[block.block_id] = block

    def resident_bytes(self) -> int:
        return sum(b.nbytes for b in self.device.values())

    def _disk_path(self, block_id: str) -> Path:
        # Hashed filename: block ids never become path components.
        return self.disk_dir / (hashlib.sha256(block_id.encode()).hexdigest()[:32] + ".kv")

    # -- eviction ------------------------------------------------------------
    def evict(self, pressure: float, query_mrl=None, tier: str = "host") -> list[Tombstone]:
        """Free >= pressure * resident_bytes by demoting non-pinned blocks.

        Order: lowest cosine score vs query_mrl first; on equal score,
        EPHEMERAL_LOG before NORMAL. Pinned classes are never evicted, so the
        target may be unmet. Returns the tombstones created.
        """
        if not 0.0 <= pressure <= 1.0:
            raise ValueError("pressure must be in [0, 1]")
        if tier not in ("host", "disk") or (tier == "disk" and self.disk_dir is None):
            raise ValueError(f"tier {tier!r} unavailable")
        target = pressure * self.resident_bytes()
        cands = [b for b in self.device.values() if b.pin not in PINNED]
        if not cands or target <= 0:
            return []
        if query_mrl is None:
            s = np.zeros(len(cands), np.float32)
        else:
            s = score(query_mrl, np.stack([b.tag for b in cands]))
        s = np.round(s.astype(np.float64), 6)                   # tie tolerance
        log_first = np.array([0 if b.pin == PinClass.EPHEMERAL_LOG else 1 for b in cands])
        order = np.lexsort((log_first, s))                        # primary: score
        freed, out = 0, []
        for i in order:
            if freed >= target:
                break
            freed += cands[i].nbytes
            out.append(self._demote(cands[i], tier))
        return out

    def _demote(self, b: KVBlock, tier: str) -> Tombstone:
        raw = b.k.tobytes() + b.v.tobytes()
        if tier == "host":
            self.host[b.block_id] = raw
        else:
            path = self._disk_path(b.block_id)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(raw)
            os.replace(tmp, path)
        t = Tombstone(b.block_id, b.seq_start, b.seq_len, b.pos, _sha(b.k, b.v),
                      b.tenant_id, tier, b.pin, b.tag.tobytes(), tuple(b.k.shape),
                      b.k.dtype.str)
        self.tombstones[b.block_id] = t
        del self.device[b.block_id]
        return t

    # -- restore -------------------------------------------------------------
    def restore(self, block_id: str, new_pos: int, tenant_id: str) -> KVBlock:
        """Verify tenant and sha256, re-apply RoPE by delta, reinsert.

        Fails closed: on any error the block stays demoted and nothing is
        reinserted.
        """
        t = self.tombstones[block_id]
        if tenant_id != t.tenant_id:
            raise TenantMismatch(f"block {block_id!r} not owned by requesting tenant")
        raw = self.host[block_id] if t.tier == "host" else self._disk_path(block_id).read_bytes()
        if hashlib.sha256(raw).hexdigest() != t.sha256:
            raise IntegrityError(f"block {block_id!r} failed sha256 verification")
        dt = np.dtype(t.dtype)
        n = int(np.prod(t.shape)) * dt.itemsize
        if len(raw) != 2 * n:
            raise IntegrityError("payload size mismatch")
        k = np.frombuffer(raw[:n], dtype=dt).reshape(t.shape).copy()
        v = np.frombuffer(raw[n:], dtype=dt).reshape(t.shape).copy()
        delta = int(new_pos) - t.original_pos
        if delta:
            k = rope_rotate(k, delta)
        b = KVBlock(block_id, t.tenant_id, t.seq_start, int(new_pos), k, v,
                    np.frombuffer(t.tag, dtype=np.float16).copy(), t.pin)
        self.device[block_id] = b
        del self.tombstones[block_id]
        if t.tier == "host":
            del self.host[block_id]
        else:
            self._disk_path(block_id).unlink(missing_ok=True)
        return b
