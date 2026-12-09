"""awzeal_prefix_kv.py — Shared-Prefix KV Cache policy for the awzeal_qwen4_v2 continuous-batch scheduler.

Pairs with awzeal_prefix_kv.cuh (libawzeal_qwen4_v2_pkv.so). Pure host-side policy; the engine does the work:
  * q4_pkv_lookup / q4_pkv_restore : longest cached page-aligned prefix -> slot (shared read-only KV pages +
                                     D2D clone of the Gated-DeltaNet / conv / PLE / indexer recurrent state)
  * q4_pkv_insert                  : snapshot a slot whose cursor sits exactly on a 64-token boundary
  * q4_pkv_fork                    : slot -> slot CoW fork (MCTS branches of one prompt)

Scheduler policy (all on the scheduler thread):
  1. admit(req)      : radix lookup -> restore -> req starts prefill at P (tail only).
                       Otherwise, if another request is prefilling a prompt that shares >= min_tokens with this one
                       and has not yet passed that page boundary, plan a snapshot there on the LEADER and park this
                       request as a FOLLOWER (it is not prefilled until the leader's entry exists).
                       Every prompt >= min_tokens also plans a snapshot at its own last page boundary
                       (exact repeats, k=4 MCTS fan-out, multi-turn continuation).
  2. clamp(req, take): prefill chunks are cut so a leader lands exactly on its planned boundaries.
  3. after_chunk(req): leader on a boundary -> insert entry (followers then restore on their next pick).
  4. runnable(req)   : followers wait until their leader's entry exists, the leader passed the boundary without
                       one, or the leader is gone (then they simply prefill themselves: never a deadlock).
Kill switch: AWZEAL_PREFIX_KV=0 (engine side) -> PrefixKV.enabled is False and every hook is a no-op.
"""
from __future__ import annotations

import ctypes
import os
from typing import Any, List, Optional

PAGE = 64


def _lcp(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i + PAGE <= n and a[i:i + PAGE] == b[i:i + PAGE]:
        i += PAGE
    while i < n and a[i] == b[i]:
        i += 1
    return i


class PrefixKV:
    def __init__(self, lib: Any, handle: Any, min_tokens: Optional[int] = None) -> None:
        self.lib = lib
        self.handle = handle
        self.min_tokens = int(min_tokens if min_tokens is not None else os.environ.get("AWZEAL_PKV_MIN_TOKENS", "256"))
        self.enabled = False
        if hasattr(lib, "q4_pkv_enabled"):
            lib.q4_pkv_enabled.argtypes = [ctypes.c_void_p]
            lib.q4_pkv_enabled.restype = ctypes.c_int
            lib.q4_pkv_lookup.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_int)]
            lib.q4_pkv_lookup.restype = ctypes.c_int
            lib.q4_pkv_restore.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.q4_pkv_restore.restype = ctypes.c_int
            lib.q4_pkv_insert.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
            lib.q4_pkv_insert.restype = ctypes.c_int
            lib.q4_pkv_fork.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.q4_pkv_fork.restype = ctypes.c_int
            lib.q4_pkv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
            lib.q4_pkv_stats.restype = None
            self.enabled = bool(lib.q4_pkv_enabled(handle))
        self.stats = {"hits": 0, "hit_tokens": 0, "followers": 0, "follower_fallbacks": 0, "inserts": 0, "insert_fail": 0}

    # ------------------------------------------------------------------ engine wrappers
    @staticmethod
    def _arr(ids: List[int]):
        return (ctypes.c_int32 * len(ids))(*ids)

    def lookup(self, ids: List[int], max_p: int) -> tuple[int, int]:
        if not self.enabled or max_p < PAGE:
            return 0, -1
        ent = ctypes.c_int(-1)
        n = min(len(ids), max_p)
        p = int(self.lib.q4_pkv_lookup(self.handle, self._arr(ids[:n]), n, max_p, ctypes.byref(ent)))
        return (p, int(ent.value)) if p > 0 else (0, -1)

    def insert(self, slot: int, ids: List[int], p: int) -> int:
        rc = int(self.lib.q4_pkv_insert(self.handle, slot, self._arr(ids[:p]), p))
        if rc >= 0:
            self.stats["inserts"] += 1
        else:
            self.stats["insert_fail"] += 1
        return rc

    def engine_stats(self) -> dict[str, Any]:
        if not self.enabled:
            return {"enabled": False}
        buf = (ctypes.c_longlong * 16)()
        self.lib.q4_pkv_stats(self.handle, buf)
        keys = ["enabled", "max_entries", "live_entries", "snapshot_arena_bytes", "extra_page_refs", "forks", "inserts",
                "hits", "misses", "evicts", "cow_pages", "saved_tokens", "shared_page_links", "used_pages", "total_pages",
                "page_bytes"]
        out = {k: int(buf[i]) for i, k in enumerate(keys)}
        out.update({"policy_" + k: v for k, v in self.stats.items()})
        out["min_tokens"] = self.min_tokens
        return out

    # ------------------------------------------------------------------ scheduler hooks
    def _boundary(self, n: int) -> int:
        """Last page boundary that still leaves >= 1 prompt token to prefill (needed for first-token logits)."""
        return ((n - 1) // PAGE) * PAGE

    def admit(self, req: Any, prefilling: List[Any]) -> int:
        """Call right after the slot is assigned & reset. Returns the restored prefix length (0 = miss)."""
        req.pkv_snaps = set()
        req.pkv_wait = None
        req.pkv_cached_tokens = 0
        if not self.enabled or getattr(req, "has_vision", False):
            return 0
        ids = req.prompt_ids
        n = len(ids)
        if n - 1 < self.min_tokens:
            return 0
        own = self._boundary(n)
        if own >= self.min_tokens:
            req.pkv_snaps.add(own)
        restored = self.try_restore(req)
        if restored:
            return restored
        # in-flight dedupe: follow a leader that is still before the shared boundary
        best = None
        for lead in prefilling:
            if lead is req or lead.slot < 0 or getattr(lead, "has_vision", False):
                continue
            pb = (min(_lcp(ids, lead.prompt_ids), n - 1) // PAGE) * PAGE
            if pb < self.min_tokens or lead.prefill_pos > pb:
                continue
            if best is None or pb > best[1]:
                best = (lead, pb)
        if best is not None:
            lead, pb = best
            if not hasattr(lead, "pkv_snaps"):
                lead.pkv_snaps = set()
            lead.pkv_snaps.add(pb)
            req.pkv_wait = (lead, pb)
            self.stats["followers"] += 1
        return 0

    def try_restore(self, req: Any) -> int:
        p, ent = self.lookup(req.prompt_ids, len(req.prompt_ids) - 1)
        if p <= req.prefill_pos:
            return 0
        rp = int(self.lib.q4_pkv_restore(self.handle, ent, req.slot))
        if rp != p:
            return 0
        req.prefill_pos = p
        req.pkv_cached_tokens = p
        req.hist = list(req.prompt_ids[:p])
        req.pkv_wait = None
        req.pkv_snaps = {s for s in getattr(req, "pkv_snaps", set()) if s > p}
        self.stats["hits"] += 1
        self.stats["hit_tokens"] += p
        return p

    def runnable(self, req: Any, prefilling: List[Any]) -> bool:
        w = getattr(req, "pkv_wait", None)
        if not w:
            return True
        lead, pb = w
        if lead in prefilling and lead.slot >= 0 and lead.prefill_pos < pb:
            return False  # leader still computing the shared prefix: don't duplicate it
        # leader reached (entry should exist), passed without snapshot, or vanished -> restore if possible
        req.pkv_wait = None
        if req.prefill_pos == 0 and not self.try_restore(req):
            self.stats["follower_fallbacks"] += 1
        return True

    def leader_of_waiting(self, prefilling: List[Any]) -> List[Any]:
        """Leaders that have an interactive follower waiting (scheduler should prefill them at interactive priority)."""
        out = []
        for r in prefilling:
            w = getattr(r, "pkv_wait", None)
            if w and r.priority <= 0 and w[0] not in out:
                out.append(w[0])
        return out

    def clamp(self, req: Any, take: int) -> int:
        snaps = getattr(req, "pkv_snaps", None)
        if not self.enabled or not snaps:
            return take
        pos = req.prefill_pos
        nxt = min((s for s in snaps if s > pos), default=None)
        if nxt is not None and pos + take > nxt:
            return nxt - pos
        return take

    def after_chunk(self, req: Any) -> None:
        snaps = getattr(req, "pkv_snaps", None)
        if not self.enabled or not snaps:
            return
        pos = req.prefill_pos
        if pos in snaps:
            snaps.discard(pos)
            self.insert(req.slot, req.prompt_ids, pos)
