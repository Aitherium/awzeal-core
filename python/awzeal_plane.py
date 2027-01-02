#!/usr/bin/env python3
"""awzeal_plane — Native GPU inference scheduling, compute telemetry, and Flux SSE plane.

Collapses local MicroScheduler priority queuing, local AitherCompute NVML/slot
telemetry, and inference-plane AitherFlux SSE events natively into awzeal.

Hard TCB boundary:
- Pure Python 3.10+ stdlib + ctypes NVML (zero external deps, zero subprocess polling).
- Zero secrets, lockbox, vault, Postgres, Chronicle, Strata, or Watchdog logic.
- Zero prompt, response, tool-argument, or credential content ever recorded or emitted.
"""
from __future__ import annotations

import collections
import ctypes
import heapq
import http.client
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


# ---------------------------------------------------------------------------
# Priority parsing & lane reservation
# ---------------------------------------------------------------------------

PRIORITY_LABELS: tuple[str, ...] = (
    "critical",
    "interactive",
    "user",
    "normal",
    "background",
    "batch",
)

_PRIORITY_MAP: dict[str, tuple[str, int, bool]] = {
    "critical": ("critical", 0, True),
    "realtime": ("critical", 0, True),
    "p0": ("critical", 0, True),
    "0": ("critical", 0, True),
    "interactive": ("interactive", 1, True),
    "high": ("interactive", 1, True),
    "p1": ("interactive", 1, True),
    "user": ("user", 2, True),
    "normal": ("normal", 3, False),
    "default": ("normal", 3, False),
    "medium": ("normal", 3, False),
    "p2": ("normal", 3, False),
    "agent": ("background", 4, False),
    "background": ("background", 4, False),
    "low": ("background", 4, False),
    "p3": ("background", 4, False),
    "batch": ("batch", 5, False),
    "bulk": ("batch", 5, False),
}

_CALLER_PRIORITY_MAP: dict[str, tuple[str, int, bool]] = {
    "0": ("critical", 0, True),
    "1": ("normal", 3, False),
    "2": ("background", 4, False),
}

_SAFE_SOURCE_RE = re.compile(r"[^a-zA-Z0-9_.:/\-]")


@dataclass(frozen=True)
class PrioritySpec:
    label: str
    rank: int
    is_interactive: bool
    source: str = "direct"


def _get_header_ci(headers: Any, name: str) -> str:
    if headers is None:
        return ""
    if hasattr(headers, "get"):
        val = headers.get(name)
        if val is not None:
            return str(val).strip()
        low = name.lower()
        for k in headers.keys():
            if str(k).lower() == low:
                v = headers.get(k)
                return str(v).strip() if v is not None else ""
    return ""


def _sanitize_source(raw: Any) -> str:
    s = str(raw or "").strip()
    if not s:
        return "direct"
    cleaned = _SAFE_SOURCE_RE.sub("", s)[:64]
    return cleaned or "direct"


def parse_request_priority(headers: Any = None, body: dict[str, Any] | None = None) -> PrioritySpec:
    """Resolve priority from X-Priority, X-Caller-Priority, body['priority'], or metadata['priority'].

    When multiple signals are present, the highest urgency (lowest rank) wins so an
    interactive caller setting both X-Caller-Priority: 0 and priority: interactive always
    receives interactive lane admission.
    """
    candidates: list[tuple[str, int, bool]] = []

    xp = _get_header_ci(headers, "X-Priority").lower()
    if xp in _PRIORITY_MAP:
        candidates.append(_PRIORITY_MAP[xp])

    xcp = _get_header_ci(headers, "X-Caller-Priority").lower()
    if xcp in _CALLER_PRIORITY_MAP:
        candidates.append(_CALLER_PRIORITY_MAP[xcp])
    elif xcp in _PRIORITY_MAP:
        candidates.append(_PRIORITY_MAP[xcp])

    src = _get_header_ci(headers, "X-Caller-Source")
    if isinstance(body, dict):
        bp = body.get("priority")
        if bp is not None:
            key = str(bp).strip().lower()
            if key in _PRIORITY_MAP:
                candidates.append(_PRIORITY_MAP[key])
        md = body.get("metadata")
        if isinstance(md, dict):
            mp = md.get("priority")
            if mp is not None:
                key = str(mp).strip().lower()
                if key in _PRIORITY_MAP:
                    candidates.append(_PRIORITY_MAP[key])
            if not src and md.get("source"):
                src = str(md.get("source"))

    if candidates:
        label, rank, is_interactive = min(candidates, key=lambda item: item[1])
    else:
        label, rank, is_interactive = ("normal", 3, False)

    return PrioritySpec(
        label=label,
        rank=rank,
        is_interactive=is_interactive,
        source=_sanitize_source(src),
    )


def _wants_explicit_cascade(headers: Any = None, body: dict[str, Any] | None = None) -> bool:
    for hname in ("X-Awzeal-Cascade", "X-Cascade"):
        v = _get_header_ci(headers, hname).lower()
        if v in ("1", "true", "yes", "on"):
            return True
    if isinstance(body, dict):
        if bool(body.get("cascade")):
            return True
        md = body.get("metadata")
        if isinstance(md, dict) and bool(md.get("cascade")):
            return True
    return False


@dataclass
class SlotLease:
    req_id: str
    slot_id: int
    priority: PrioritySpec
    model: str
    acquired_at: float
    wait_ms: float
    is_reserved_slot: bool
    concurrent_at_start: int
    released: bool = False


class _QueueWaiter:
    __slots__ = ("req_id", "priority", "model", "enqueued_at", "seq", "event", "lease", "cancelled")

    def __init__(self, req_id: str, priority: PrioritySpec, model: str, seq: int) -> None:
        self.req_id = req_id
        self.priority = priority
        self.model = model
        self.enqueued_at = time.monotonic()
        self.seq = seq
        self.event = threading.Event()
        self.lease: SlotLease | None = None
        self.cancelled = False


class PriorityLaneScheduler:
    """Slot-reserving priority scheduler for awzeal physical KV slots.

    Splits slots [0 .. total_slots-1] into:
    - general slots:  [0 .. general_slots-1]   (usable by all priorities)
    - reserved slots: [general_slots .. total_slots-1] (interactive/user/critical ONLY)
    """

    def __init__(
        self,
        total_slots: int,
        interactive_slots: int | None = None,
        queue_timeout_s: float = 60.0,
        interactive_preempt: bool | None = None,
        max_slot_age_s: float | None = None,
        busy_no_think: bool | None = None,
    ) -> None:
        self.total_slots = max(1, int(total_slots))
        if interactive_slots is None:
            env_val = os.environ.get("AWZEAL_INTERACTIVE_SLOTS", "").strip()
            if env_val:
                try:
                    interactive_slots = int(env_val)
                except ValueError:
                    interactive_slots = 1 if self.total_slots >= 2 else 0
            else:
                interactive_slots = 1 if self.total_slots >= 2 else 0
        # Always keep >=1 general slot when total_slots >= 2; when total_slots == 1, 0 reserved
        max_reserved = max(0, self.total_slots - 1)
        self.interactive_slots = max(0, min(int(interactive_slots), max_reserved))
        self.general_slots = self.total_slots - self.interactive_slots

        if interactive_preempt is None:
            env_p = os.environ.get("AWZEAL_INTERACTIVE_PREEMPT", "").strip().lower()
            if env_p in ("0", "false", "no", "off"):
                interactive_preempt = False
            elif env_p in ("1", "true", "yes", "on"):
                interactive_preempt = True
            else:
                interactive_preempt = self.interactive_slots >= 1
        self.interactive_preempt = bool(interactive_preempt)

        if busy_no_think is None:
            env_bnt = os.environ.get("AWZEAL_BUSY_NO_THINK", "").strip().lower()
            if env_bnt in ("0", "false", "no", "off"):
                busy_no_think = False
            elif env_bnt in ("1", "true", "yes", "on"):
                busy_no_think = True
            else:
                busy_no_think = True
        self.busy_no_think = bool(busy_no_think)

        env_timeout = os.environ.get("AWZEAL_QUEUE_TIMEOUT_S", "").strip()
        if env_timeout:
            try:
                queue_timeout_s = float(env_timeout)
            except ValueError:
                pass
        self.queue_timeout_s = max(0.05, float(queue_timeout_s))

        if max_slot_age_s is None:
            env_age = os.environ.get("AWZEAL_MAX_SLOT_AGE_S", "").strip()
            if env_age:
                try:
                    max_slot_age_s = float(env_age)
                except ValueError:
                    max_slot_age_s = 600.0
            else:
                max_slot_age_s = 600.0
        self.max_slot_age_s = max(0.0, float(max_slot_age_s))

        self._lock = threading.Lock()
        self._free_general: list[int] = list(range(self.general_slots))
        self._free_reserved: list[int] = list(range(self.general_slots, self.total_slots))
        self._active: dict[int, SlotLease] = {}
        self._wait_heap: list[tuple[int, int, _QueueWaiter]] = []
        self._seq = 0
        self._slot_tokens: dict[int, list[int]] = {i: [] for i in range(self.total_slots)}

        self._admitted = 0
        self._completed = 0
        self._overflowed = 0
        self._timed_out = 0
        self._prefix_hits = 0
        self._prefix_misses = 0
        self._prefix_saved_tokens = 0
        self._preempted_bg_steps = 0
        self._interactive_exclusive_steps = 0
        self._preempted_bg_prefills = 0
        self._reaped_slots = 0
        self._disconnected_slots = 0
        self._busy_no_think_shed = 0

    def is_under_general_pressure(self) -> bool:
        """Return True when all general slots are saturated or waiters are queued."""
        with self._lock:
            self._prune_cancelled_unlocked()
            return len(self._free_general) == 0 or len(self._wait_heap) > 0

    def record_busy_no_think_shed(self) -> None:
        with self._lock:
            self._busy_no_think_shed += 1

    def record_preemption(self, paused_bg_slots: int = 0, prefill_preempt: bool = False) -> None:
        with self._lock:
            if prefill_preempt:
                self._preempted_bg_prefills += 1
            else:
                self._interactive_exclusive_steps += 1
                self._preempted_bg_steps += max(0, int(paused_bg_slots))

    def record_slot_reaped(self, reason: str = "max_age") -> None:
        with self._lock:
            if reason == "client_disconnected":
                self._disconnected_slots += 1
            else:
                self._reaped_slots += 1

    def _release_lease_unlocked(self, lease: SlotLease) -> None:
        if lease.released:
            return
        lease.released = True
        cur = self._active.get(lease.slot_id)
        if cur is lease:
            del self._active[lease.slot_id]
        self._completed += 1

        slot_id = lease.slot_id
        is_reserved_slot = slot_id >= self.general_slots

        # Find highest-priority eligible waiter
        next_waiter = self._pop_eligible_waiter_unlocked(reserved_only=is_reserved_slot)
        if next_waiter is not None:
            now = time.monotonic()
            new_lease = SlotLease(
                req_id=next_waiter.req_id,
                slot_id=slot_id,
                priority=next_waiter.priority,
                model=next_waiter.model,
                acquired_at=now,
                wait_ms=round((now - next_waiter.enqueued_at) * 1000.0, 2),
                is_reserved_slot=is_reserved_slot,
                concurrent_at_start=len(self._active) + 1,
            )
            self._active[slot_id] = new_lease
            self._admitted += 1
            next_waiter.lease = new_lease
            next_waiter.event.set()
        else:
            if is_reserved_slot:
                self._free_reserved.append(slot_id)
                self._free_reserved.sort()
            else:
                self._free_general.append(slot_id)
                self._free_general.sort()

    def _reap_stale_leases_unlocked(self, now: float) -> list[tuple[int, float]]:
        """Defense-in-depth reaper for any SlotLease that outlives max_slot_age_s + grace."""
        if self.max_slot_age_s <= 0.0 or not self._active:
            return []
        grace_s = min(15.0, max(0.5, self.max_slot_age_s * 0.25))
        hard_limit = self.max_slot_age_s + grace_s
        stale: list[tuple[SlotLease, float]] = []
        for ls in list(self._active.values()):
            age = now - ls.acquired_at
            if age >= hard_limit:
                stale.append((ls, age))
        reaped: list[tuple[int, float]] = []
        for ls, age in stale:
            self._reaped_slots += 1
            reaped.append((ls.slot_id, round(age, 2)))
            self._release_lease_unlocked(ls)
        return reaped

    def update_slot_tokens(self, slot_id: int, tokens: list[int] | None) -> None:
        """Record the exact token sequence currently evaluated in a slot's KV + DeltaNet state."""
        with self._lock:
            if 0 <= slot_id < self.total_slots:
                self._slot_tokens[slot_id] = list(tokens) if tokens else []

    def record_prefix_reuse(self, saved_tokens: int) -> None:
        with self._lock:
            if saved_tokens > 0:
                self._prefix_hits += 1
                self._prefix_saved_tokens += int(saved_tokens)
            else:
                self._prefix_misses += 1

    def _exact_prefix_match_len_unlocked(self, slot_id: int, prompt_ids: list[int] | None) -> int:
        if not prompt_ids:
            return 0
        cached = self._slot_tokens.get(slot_id)
        if not cached:
            return 0
        clen = len(cached)
        if len(prompt_ids) > clen and prompt_ids[:clen] == cached:
            return clen
        return 0

    def _try_take_slot_unlocked(
        self,
        is_interactive: bool,
        prompt_ids: list[int] | None = None,
    ) -> tuple[int, bool] | None:
        # 1. Exact-tail KV+DeltaNet prefix affinity across eligible free slots
        if prompt_ids:
            best_sid: int | None = None
            best_is_res = False
            best_len = 0
            for sid in self._free_general:
                mlen = self._exact_prefix_match_len_unlocked(sid, prompt_ids)
                if mlen > best_len:
                    best_len = mlen
                    best_sid = sid
                    best_is_res = False
            if is_interactive:
                for sid in self._free_reserved:
                    mlen = self._exact_prefix_match_len_unlocked(sid, prompt_ids)
                    if mlen > best_len:
                        best_len = mlen
                        best_sid = sid
                        best_is_res = True
            if best_sid is not None:
                pool = self._free_reserved if best_is_res else self._free_general
                pool.remove(best_sid)
                return best_sid, best_is_res

        # 2. Coldest-slot eviction (prefer shortest cached prefix so hot multi-turn sessions stay warm)
        if self._free_general:
            sid = min(self._free_general, key=lambda s: (len(self._slot_tokens.get(s) or ()), s))
            self._free_general.remove(sid)
            return sid, False
        if is_interactive and self._free_reserved:
            sid = min(self._free_reserved, key=lambda s: (len(self._slot_tokens.get(s) or ()), s))
            self._free_reserved.remove(sid)
            return sid, True
        return None

    def acquire(
        self,
        req_id: str,
        priority: PrioritySpec,
        model: str,
        timeout_s: float | None = None,
        prompt_ids: list[int] | None = None,
        cancel_check: Callable[[], bool] | None = None,
    ) -> SlotLease | None:
        """Acquire a slot respecting interactive reservations, prefix affinity, and priority ordering.

        Returns SlotLease on success or None if wait timed out or caller disconnected.
        """
        t0 = time.monotonic()
        wait_budget = self.queue_timeout_s if timeout_s is None else max(0.0, float(timeout_s))

        with self._lock:
            self._reap_stale_leases_unlocked(t0)
            picked = self._try_take_slot_unlocked(priority.is_interactive, prompt_ids=prompt_ids)
            if picked is not None:
                slot_id, is_res = picked
                now = time.monotonic()
                lease = SlotLease(
                    req_id=req_id,
                    slot_id=slot_id,
                    priority=priority,
                    model=model,
                    acquired_at=now,
                    wait_ms=round((now - t0) * 1000.0, 2),
                    is_reserved_slot=is_res,
                    concurrent_at_start=len(self._active) + 1,
                )
                self._active[slot_id] = lease
                self._admitted += 1
                return lease

            if wait_budget <= 0.0:
                self._timed_out += 1
                return None

            self._seq += 1
            waiter = _QueueWaiter(req_id=req_id, priority=priority, model=model, seq=self._seq)
            heapq.heappush(self._wait_heap, (priority.rank, waiter.seq, waiter))

        deadline = t0 + wait_budget
        signaled = False
        aborted = False
        while True:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                break
            step = min(rem, 0.25) if cancel_check is not None else rem
            if waiter.event.wait(timeout=step):
                signaled = True
                break
            if cancel_check is not None:
                try:
                    if cancel_check():
                        aborted = True
                        break
                except Exception:
                    pass

        with self._lock:
            if waiter.lease is not None:
                if aborted:
                    self._disconnected_slots += 1
                    self._release_lease_unlocked(waiter.lease)
                    return None
                return waiter.lease
            waiter.cancelled = True
            self._prune_cancelled_unlocked()
            if aborted:
                self._disconnected_slots += 1
            elif not signaled:
                self._timed_out += 1
            return None

    def release(self, lease: SlotLease) -> None:
        """Release a SlotLease and immediately hand the slot to the highest-priority eligible waiter."""
        with self._lock:
            self._release_lease_unlocked(lease)

    def record_overflow(self) -> None:
        with self._lock:
            self._overflowed += 1

    def _prune_cancelled_unlocked(self) -> None:
        if not self._wait_heap:
            return
        kept = [item for item in self._wait_heap if not item[2].cancelled]
        if len(kept) != len(self._wait_heap):
            heapq.heapify(kept)
            self._wait_heap = kept

    def _pop_eligible_waiter_unlocked(self, reserved_only: bool) -> _QueueWaiter | None:
        deferred: list[tuple[int, int, _QueueWaiter]] = []
        chosen: _QueueWaiter | None = None
        while self._wait_heap:
            item = heapq.heappop(self._wait_heap)
            w = item[2]
            if w.cancelled:
                continue
            if reserved_only and not w.priority.is_interactive:
                deferred.append(item)
                continue
            chosen = w
            break
        for item in deferred:
            heapq.heappush(self._wait_heap, item)
        return chosen

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            self._reap_stale_leases_unlocked(now)
            self._prune_cancelled_unlocked()
            active_list = []
            active_interactive = 0
            active_general = 0
            for sid in sorted(self._active):
                ls = self._active[sid]
                if ls.is_reserved_slot:
                    active_interactive += 1
                else:
                    active_general += 1
                active_list.append({
                    "slot_id": ls.slot_id,
                    "req_id": ls.req_id,
                    "priority": ls.priority.label,
                    "is_interactive": ls.priority.is_interactive,
                    "is_reserved_slot": ls.is_reserved_slot,
                    "source": ls.priority.source,
                    "model": ls.model,
                    "age_s": round(max(0.0, now - ls.acquired_at), 2),
                    "wait_ms": ls.wait_ms,
                })

            q_by_prio = {lbl: 0 for lbl in PRIORITY_LABELS}
            queued_list = []
            for _rank, _seq, w in sorted(self._wait_heap, key=lambda x: (x[0], x[1])):
                if w.cancelled:
                    continue
                q_by_prio[w.priority.label] = q_by_prio.get(w.priority.label, 0) + 1
                queued_list.append({
                    "request_id": w.req_id,
                    "priority": w.priority.label.upper(),
                    "source": w.priority.source,
                    "model": w.model,
                    "age_s": round(max(0.0, now - w.enqueued_at), 2),
                })

            return {
                "total_slots": self.total_slots,
                "interactive_slots": self.interactive_slots,
                "general_slots": self.general_slots,
                "active_count": len(active_list),
                "free_slots": self.total_slots - len(active_list),
                "free_general_slots": len(self._free_general),
                "free_reserved_slots": len(self._free_reserved),
                "active_interactive": active_interactive,
                "active_general": active_general,
                "queued_total": len(queued_list),
                "queued_by_priority": q_by_prio,
                "active_slots": active_list,
                "queued": queued_list,
                "queue_timeout_s": self.queue_timeout_s,
                "max_slot_age_s": self.max_slot_age_s,
                "counters": {
                    "admitted": self._admitted,
                    "completed": self._completed,
                    "overflowed": self._overflowed,
                    "timed_out": self._timed_out,
                    "prefix_hits": self._prefix_hits,
                    "prefix_misses": self._prefix_misses,
                    "prefix_saved_tokens": self._prefix_saved_tokens,
                    "preempted_bg_steps": self._preempted_bg_steps,
                    "interactive_exclusive_steps": self._interactive_exclusive_steps,
                    "preempted_bg_prefills": self._preempted_bg_prefills,
                    "reaped_slots": self._reaped_slots,
                    "disconnected_slots": self._disconnected_slots,
                    "busy_no_think_shed": self._busy_no_think_shed,
                },
                "interactive_preempt": self.interactive_preempt,
                "busy_no_think": self.busy_no_think,
                "slot_cached_tokens": {str(i): len(self._slot_tokens.get(i) or ()) for i in range(self.total_slots)},
            }


# ---------------------------------------------------------------------------
# Native Inference-Plane Flux SSE Event Bus (strict zero-content schema)
# ---------------------------------------------------------------------------

_FLUX_ALLOWED_FIELDS = frozenset({
    "req_id",
    "priority",
    "slot_id",
    "ttft_ms",
    "decode_tps",
    "model",
    "prompt_tokens",
    "cached_tokens",
    "completion_tokens",
    "finish_reason",
    "tool_name",
    "tool_index",
    "tool_count",
    "wait_ms",
    "target_url",
    "reason",
    "source",
    "paused_bg",
    "age_s",
    "shed",
    "lane",
    "n_items",
    "kernel_us",
    "tenant_id",
    "latency_ms",
    "duration_s",
    "passed",
    "measured",
    "backend",
    "n_phones",
    "failed_count",
    "check_digits",
    "language",
    "audio_bytes",
    "voice",
    "ear_qa",
    "ear_passed",
    "response_format",
    "sample_rate",
    "attempts",
    "rerolls",
    "zero_copy_ear",
    "session_id",
    "turn_id",
    "active_sessions",
    "barge_in_count",
    "turns_count",
    "chunks",
    "cancelled",
})

_FLUX_VALID_EVENTS = frozenset({
    "request_start",
    "slot_acquired",
    "first_token",
    "tool_call",
    "cascade_overflow",
    "bg_preempted",
    "slot_reaped",
    "think_shed",
    "request_done",
    "embed_request",
    "kv_evict_score",
    "ontology_resolve",
    "audio.transcribe",
    "audio.phoneme_timeline",
    "audio.phoneme_verify",
    "audio.speech",
    "audio.duplex_start",
    "audio.duplex_turn",
    "audio.duplex_barge_in",
    "audio.duplex_end",
})


# ---------------------------------------------------------------------------
# 3-Tier MicroScheduler Lanes for Co-Resident Embedding & Surgical KV Scoring
# ---------------------------------------------------------------------------

EMBED_LANE_P0 = 0  # P0: Interactive decode / query-embed / ontology-resolve (preemptive)
EMBED_LANE_P1 = 1  # P1: Inline KV-block MRL-64 tagging & surgical eviction scoring
EMBED_LANE_P2 = 2  # P2: Background bulk embedding (yields to P0/P1 between micro-batches)

EMBED_LANE_NAMES: dict[int, str] = {
    EMBED_LANE_P0: "P0_interactive",
    EMBED_LANE_P1: "P1_kv_surgical",
    EMBED_LANE_P2: "P2_bulk_embed",
}


def resolve_embed_lane(
    kind: str,
    headers: Any = None,
    body: dict[str, Any] | None = None,
    n_inputs: int = 1,
) -> int:
    """Resolve 3-tier MicroScheduler lane (P0, P1, P2) for embed/context/ontology ops."""
    explicit = _get_header_ci(headers, "X-Awzeal-Lane").strip().upper()
    if not explicit and isinstance(body, dict) and body.get("lane"):
        explicit = str(body.get("lane")).strip().upper()
    if explicit in ("P0", "0", "P0_INTERACTIVE"):
        return EMBED_LANE_P0
    if explicit in ("P1", "1", "P1_KV_SURGICAL"):
        return EMBED_LANE_P1
    if explicit in ("P2", "2", "P2_BULK_EMBED"):
        return EMBED_LANE_P2

    if kind == "kv_evict_score":
        return EMBED_LANE_P1
    if kind == "ontology_resolve":
        return EMBED_LANE_P0

    prio = parse_request_priority(headers, body)
    if prio.is_interactive:
        return EMBED_LANE_P0
    if prio.label in ("background", "batch") or n_inputs > 4:
        return EMBED_LANE_P2
    return EMBED_LANE_P0 if n_inputs == 1 else EMBED_LANE_P2


AUDIO_LANE_NAMES: dict[int, str] = {
    EMBED_LANE_P0: "P0_interactive",
    EMBED_LANE_P1: "P1_normal",
    EMBED_LANE_P2: "P2_background",
}


def resolve_audio_lane(
    headers: Any = None,
    body: dict[str, Any] | None = None,
    default_lane: int = EMBED_LANE_P1,
) -> int:
    """Resolve 3-tier MicroScheduler lane (P0 interactive, P1 normal, P2 background) for audio ops."""
    explicit = _get_header_ci(headers, "X-Awzeal-Lane").strip().upper()
    if not explicit and isinstance(body, dict) and body.get("lane"):
        explicit = str(body.get("lane")).strip().upper()
    if explicit in ("P0", "0", "P0_INTERACTIVE"):
        return EMBED_LANE_P0
    if explicit in ("P1", "1", "P1_NORMAL", "P1_KV_SURGICAL"):
        return EMBED_LANE_P1
    if explicit in ("P2", "2", "P2_BACKGROUND", "P2_BULK_EMBED"):
        return EMBED_LANE_P2

    prio = parse_request_priority(headers, body)
    if prio.is_interactive:
        return EMBED_LANE_P0
    if prio.label in ("background", "batch"):
        return EMBED_LANE_P2
    return default_lane


class _EmbedWaiter:
    __slots__ = ("lane", "seq", "enqueued_at", "event", "granted", "cancelled")

    def __init__(self, lane: int, seq: int) -> None:
        self.lane = lane
        self.seq = seq
        self.enqueued_at = time.monotonic()
        self.event = threading.Event()
        self.granted = False
        self.cancelled = False


class EmbedMicroScheduler:
    """Strict 3-tier priority MicroScheduler for co-resident embed & surgical KV GPU lanes.

    - P0 (interactive query-embed / ontology-resolve): preemptive, jumps ahead of P1 & P2.
    - P1 (inline KV-block MRL-64 tagging & surgical eviction scoring): ahead of P2 bulk.
    - P2 (background bulk embed): runs in yieldable micro-chunks; yields immediately when
      `should_yield(EMBED_LANE_P2)` reports a waiting P0 or P1 request.
    """

    def __init__(self, queue_timeout_s: float = 30.0) -> None:
        self.queue_timeout_s = max(0.05, float(queue_timeout_s))
        self._lock = threading.Lock()
        self._busy = False
        self._active_lane: int | None = None
        self._wait_heap: list[tuple[int, int, _EmbedWaiter]] = []
        self._seq = 0
        self._counts = {EMBED_LANE_P0: 0, EMBED_LANE_P1: 0, EMBED_LANE_P2: 0}
        self._preemptions = 0
        self._timeouts = 0
        self._wait_ms: dict[int, collections.deque[float]] = {
            EMBED_LANE_P0: collections.deque(maxlen=64),
            EMBED_LANE_P1: collections.deque(maxlen=64),
            EMBED_LANE_P2: collections.deque(maxlen=64),
        }

    def acquire(self, lane: int, timeout_s: float | None = None) -> tuple[bool, float]:
        lane = EMBED_LANE_P0 if lane <= 0 else (EMBED_LANE_P1 if lane == 1 else EMBED_LANE_P2)
        budget = self.queue_timeout_s if timeout_s is None else max(0.01, float(timeout_s))
        t0 = time.monotonic()
        with self._lock:
            if not self._busy and not self._wait_heap:
                self._busy = True
                self._active_lane = lane
                self._counts[lane] += 1
                self._wait_ms[lane].append(0.0)
                return True, 0.0
            self._seq += 1
            w = _EmbedWaiter(lane, self._seq)
            heapq.heappush(self._wait_heap, (lane, w.seq, w))

        if w.event.wait(timeout=budget):
            waited_ms = round((time.monotonic() - t0) * 1000.0, 3)
            with self._lock:
                if w.granted:
                    self._wait_ms[lane].append(waited_ms)
                    return True, waited_ms
            return False, waited_ms

        with self._lock:
            if w.granted:
                waited_ms = round((time.monotonic() - t0) * 1000.0, 3)
                self._wait_ms[lane].append(waited_ms)
                return True, waited_ms
            w.cancelled = True
            self._timeouts += 1
        return False, round((time.monotonic() - t0) * 1000.0, 3)

    def should_yield(self, my_lane: int) -> bool:
        """Return True if a strictly higher-priority lane is waiting."""
        with self._lock:
            while self._wait_heap and self._wait_heap[0][2].cancelled:
                heapq.heappop(self._wait_heap)
            if self._wait_heap and self._wait_heap[0][0] < my_lane:
                return True
            return False

    def record_yield(self) -> None:
        with self._lock:
            self._preemptions += 1

    def release(self) -> None:
        with self._lock:
            while self._wait_heap:
                _lane, _seq, w = heapq.heappop(self._wait_heap)
                if w.cancelled:
                    continue
                w.granted = True
                self._active_lane = w.lane
                self._counts[w.lane] += 1
                w.event.set()
                return
            self._busy = False
            self._active_lane = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            queued = {EMBED_LANE_NAMES[k]: 0 for k in (EMBED_LANE_P0, EMBED_LANE_P1, EMBED_LANE_P2)}
            for lane, _seq, w in self._wait_heap:
                if not w.cancelled:
                    queued[EMBED_LANE_NAMES[lane]] += 1
            p50 = {}
            for lane, dq in self._wait_ms.items():
                if dq:
                    s = sorted(dq)
                    p50[EMBED_LANE_NAMES[lane]] = round(s[len(s) // 2], 3)
                else:
                    p50[EMBED_LANE_NAMES[lane]] = None
            return {
                "active_lane": EMBED_LANE_NAMES.get(self._active_lane) if self._active_lane is not None else None,
                "queued_by_lane": queued,
                "requests_by_lane": {EMBED_LANE_NAMES[k]: v for k, v in self._counts.items()},
                "wait_ms_p50_by_lane": p50,
                "p2_preemptions": self._preemptions,
                "timeouts": self._timeouts,
            }


class FluxEventBus:
    """In-memory ring buffer (64 events) + live SSE fan-out with strict metadata-only schema."""

    def __init__(self, maxlen: int = 64) -> None:
        self._lock = threading.Lock()
        self._ring: collections.deque[dict[str, Any]] = collections.deque(maxlen=max(1, int(maxlen)))
        self._subs: set[queue.Queue] = set()
        self._seq = 0

    def emit(self, event_type: str, **fields: Any) -> dict[str, Any]:
        ev_name = event_type if event_type in _FLUX_VALID_EVENTS else "request_done"
        payload: dict[str, Any] = {
            "event": ev_name,
            "ts": round(time.time(), 3),
        }
        for k, v in fields.items():
            if k not in _FLUX_ALLOWED_FIELDS or v is None:
                continue
            if k == "target_url":
                # Strip any credentials or query params from URL
                try:
                    u = urllib.parse.urlparse(str(v))
                    v = f"{u.scheme}://{u.hostname}{f':{u.port}' if u.port else ''}{u.path}"
                except Exception:
                    v = ""
            elif k in ("source", "tool_name", "model", "priority", "reason", "finish_reason", "req_id", "backend", "language", "lane", "session_id", "turn_id", "voice", "ear_qa"):
                v = str(v)[:96]
            payload[k] = v

        with self._lock:
            self._seq += 1
            payload["seq"] = self._seq
            self._ring.append(payload)
            subs = list(self._subs)

        for q in subs:
            try:
                q.put_nowait(payload)
            except queue.Full:
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                try:
                    q.put_nowait(payload)
                except queue.Full:
                    pass
        return payload

    def subscribe(self, replay: int = 64, last_event_id: int | None = None) -> tuple[list[dict[str, Any]], queue.Queue]:
        q: queue.Queue = queue.Queue(maxsize=128)
        with self._lock:
            self._subs.add(q)
            items = list(self._ring)
        if last_event_id is not None:
            items = [ev for ev in items if int(ev.get("seq", 0)) > last_event_id]
        elif replay <= 0:
            items = []
        elif replay < len(items):
            items = items[-replay:]
        return items, q

    def unsubscribe(self, q: queue.Queue) -> None:
        with self._lock:
            self._subs.discard(q)

    def recent(self, limit: int = 64) -> list[dict[str, Any]]:
        with self._lock:
            items = list(self._ring)
        return items[-max(0, int(limit)) :] if limit > 0 else []

    def subscriber_count(self) -> int:
        with self._lock:
            return len(self._subs)


# ---------------------------------------------------------------------------
# Native Local Compute Telemetry (non-blocking cached ctypes NVML + rolling perf)
# ---------------------------------------------------------------------------

class _NVMLMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NVMLUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


_NVML_HELPER_CODE = r"""
import ctypes, json, sys, time

class _Mem(ctypes.Structure):
    _fields_ = [("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong)]

class _Util(ctypes.Structure):
    _fields_ = [("gpu", ctypes.c_uint), ("memory", ctypes.c_uint)]

dev_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 0
interval = max(0.5, float(sys.argv[2])) if len(sys.argv) > 2 else 3.0
cands = (
    "libnvidia-ml.so.1",
    "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
    "/usr/lib/aarch64-linux-gnu/libnvidia-ml.so.1",
    "/usr/lib/wsl/lib/libnvidia-ml.so.1",
)
lib = None
handle = ctypes.c_void_p()
gpu_name = None
compute_cap = None

for p in cands:
    try:
        l = ctypes.CDLL(p)
        l.nvmlInit_v2.restype = ctypes.c_int
        if l.nvmlInit_v2() != 0:
            continue
        l.nvmlDeviceGetHandleByIndex_v2.argtypes = [ctypes.c_uint, ctypes.POINTER(ctypes.c_void_p)]
        l.nvmlDeviceGetHandleByIndex_v2.restype = ctypes.c_int
        h = ctypes.c_void_p()
        if l.nvmlDeviceGetHandleByIndex_v2(dev_idx, ctypes.byref(h)) != 0:
            continue
        l.nvmlDeviceGetName.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint]
        l.nvmlDeviceGetName.restype = ctypes.c_int
        buf = ctypes.create_string_buffer(96)
        if l.nvmlDeviceGetName(h, buf, 96) == 0:
            gpu_name = buf.value.decode("utf-8", errors="replace").strip()
        try:
            l.nvmlDeviceGetCudaComputeCapability.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.POINTER(ctypes.c_int),
            ]
            l.nvmlDeviceGetCudaComputeCapability.restype = ctypes.c_int
            maj, mn = ctypes.c_int(0), ctypes.c_int(0)
            if l.nvmlDeviceGetCudaComputeCapability(h, ctypes.byref(maj), ctypes.byref(mn)) == 0:
                compute_cap = f"{maj.value}.{mn.value}"
        except Exception:
            pass
        l.nvmlDeviceGetMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Mem)]
        l.nvmlDeviceGetMemoryInfo.restype = ctypes.c_int
        l.nvmlDeviceGetUtilizationRates.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Util)]
        l.nvmlDeviceGetUtilizationRates.restype = ctypes.c_int
        l.nvmlDeviceGetTemperature.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_uint)]
        l.nvmlDeviceGetTemperature.restype = ctypes.c_int
        lib = l
        handle = h
        break
    except Exception:
        continue

if lib is None:
    sys.exit(0)

while True:
    m = _Mem()
    u = _Util()
    tc = ctypes.c_uint(0)
    vt = vu = vf = gu = mu = temp = None
    try:
        if lib.nvmlDeviceGetMemoryInfo(handle, ctypes.byref(m)) == 0:
            vt = round(m.total / (1024.0 * 1024.0), 1)
            vu = round(m.used / (1024.0 * 1024.0), 1)
            vf = round(m.free / (1024.0 * 1024.0), 1)
    except Exception:
        pass
    try:
        if lib.nvmlDeviceGetUtilizationRates(handle, ctypes.byref(u)) == 0:
            gu = int(u.gpu)
            mu = int(u.memory)
    except Exception:
        pass
    try:
        if lib.nvmlDeviceGetTemperature(handle, 0, ctypes.byref(tc)) == 0:
            temp = int(tc.value)
    except Exception:
        pass
    sys.stdout.write(json.dumps({
        "nvml_available": True,
        "gpu_name": gpu_name,
        "compute_cap": compute_cap,
        "vram_total_mb": vt,
        "vram_used_mb": vu,
        "vram_free_mb": vf,
        "gpu_util_pct": gu,
        "mem_util_pct": mu,
        "temp_c": temp,
    }) + "\n")
    sys.stdout.flush()
    time.sleep(interval)
"""


class NVMLReader:
    """Non-blocking cached ctypes NVML reader isolated from the CUDA process.

    Runs one persistent background ctypes-NVML sidecar process (zero per-request spawn,
    zero nvidia-smi CLI, zero shared /dev/dxg fd with CUDA Graphs so WSL2 DXG can never
    deadlock active GPU inference or block /health). `read()` is always an O(1) memory copy.
    """

    def __init__(self, device_index: int = 0, cache_ttl_s: float = 3.0, enabled: bool = True) -> None:
        self._device_index = max(0, int(device_index))
        self._poll_interval_s = max(0.5, float(cache_ttl_s))
        self._lock = threading.Lock()
        self._stop = False
        self._proc: subprocess.Popen | None = None
        self._cached: dict[str, Any] = {
            "nvml_available": False,
            "gpu_name": None,
            "vram_total_mb": None,
            "vram_used_mb": None,
            "vram_free_mb": None,
            "gpu_util_pct": None,
            "mem_util_pct": None,
            "temp_c": None,
        }
        if enabled:
            self._start_helper()

    def _start_helper(self) -> None:
        try:
            proc = subprocess.Popen(
                [sys.executable, "-u", "-c", _NVML_HELPER_CODE, str(self._device_index), str(self._poll_interval_s)],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                bufsize=1,
            )
            self._proc = proc
        except Exception:
            return

        def _reader() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    if self._stop:
                        break
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        data = json.loads(s)
                        if isinstance(data, dict):
                            with self._lock:
                                self._cached = data
                    except Exception:
                        continue
            except Exception:
                pass
            finally:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
                try:
                    proc.wait(timeout=1.0)
                except Exception:
                    pass

        t = threading.Thread(target=_reader, daemon=True, name="awzeal-nvml-reader")
        t.start()

    def close(self) -> None:
        self._stop = True
        proc = self._proc
        self._proc = None
        if proc is not None:
            try:
                proc.terminate()
            except Exception:
                pass
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            try:
                proc.wait(timeout=1.0)
            except Exception:
                pass

    def read(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._cached)


class RollingPerfTracker:
    """Rolling TTFT (ms) and decode TPS tracker (all requests + batch=1 isolated)."""

    def __init__(self, maxlen: int = 64) -> None:
        self._lock = threading.Lock()
        self._all_ttft: collections.deque[float] = collections.deque(maxlen=maxlen)
        self._all_tps: collections.deque[float] = collections.deque(maxlen=maxlen)
        self._b1_ttft: collections.deque[float] = collections.deque(maxlen=maxlen)
        self._b1_tps: collections.deque[float] = collections.deque(maxlen=maxlen)

    def record(self, ttft_ms: float | None, decode_tps: float | None, concurrent_at_start: int = 1) -> None:
        with self._lock:
            if ttft_ms is not None and ttft_ms >= 0.0:
                self._all_ttft.append(float(ttft_ms))
                if concurrent_at_start <= 1:
                    self._b1_ttft.append(float(ttft_ms))
            if decode_tps is not None and decode_tps > 0.0:
                self._all_tps.append(float(decode_tps))
                if concurrent_at_start <= 1:
                    self._b1_tps.append(float(decode_tps))

    @staticmethod
    def _stats(vals: list[float]) -> dict[str, Any]:
        if not vals:
            return {"samples": 0, "last": None, "p50": None, "p95": None, "mean": None}
        s = sorted(vals)
        n = len(s)
        p50 = s[n // 2]
        p95 = s[min(n - 1, int(0.95 * (n - 1)))]
        return {
            "samples": n,
            "last": round(vals[-1], 2),
            "p50": round(p50, 2),
            "p95": round(p95, 2),
            "mean": round(sum(s) / n, 2),
        }

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "batch1": {
                    "ttft_ms": self._stats(list(self._b1_ttft)),
                    "decode_tps": self._stats(list(self._b1_tps)),
                },
                "all": {
                    "ttft_ms": self._stats(list(self._all_ttft)),
                    "decode_tps": self._stats(list(self._all_tps)),
                },
            }


def _safe_file_bytes(path_str: str | None) -> int | None:
    if not path_str:
        return None
    try:
        return int(os.path.getsize(path_str))
    except OSError:
        return None


class AudioLatencyTracker:
    """Rolling wall-clock latency tracker for Plane 1 audio endpoints (zero content stored)."""

    def __init__(self, maxlen: int = 64) -> None:
        self._lock = threading.Lock()
        self._buckets: dict[str, collections.deque[float]] = {
            "whisper": collections.deque(maxlen=maxlen),
            "phoneme_timeline": collections.deque(maxlen=maxlen),
            "phoneme_verify": collections.deque(maxlen=maxlen),
            "kokoro": collections.deque(maxlen=maxlen),
            "chatterbox": collections.deque(maxlen=maxlen),
            "speech": collections.deque(maxlen=maxlen),
            "duplex": collections.deque(maxlen=maxlen),
        }
        self._counts: dict[str, int] = {k: 0 for k in self._buckets}

    def record(self, kind: str, latency_ms: float) -> None:
        if latency_ms is None or latency_ms < 0.0:
            return
        with self._lock:
            if kind not in self._buckets:
                self._buckets[kind] = collections.deque(maxlen=64)
                self._counts[kind] = 0
            self._buckets[kind].append(float(latency_ms))
            self._counts[kind] += 1

    def snapshot(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        with self._lock:
            for k, dq in self._buckets.items():
                vals = list(dq)
                if not vals:
                    out[k] = {"count": self._counts[k], "last_ms": None, "p50_ms": None, "p95_ms": None}
                else:
                    s = sorted(vals)
                    n = len(s)
                    out[k] = {
                        "count": self._counts[k],
                        "last_ms": round(vals[-1], 2),
                        "p50_ms": round(s[n // 2], 2),
                        "p95_ms": round(s[min(n - 1, int(0.95 * (n - 1)))], 2),
                    }
        return out


class DuplexSessionTracker:
    """Thread-safe metadata tracker for active Plane 1 WS /v1/audio/duplex sessions."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._active: set[str] = set()
        self._total_sessions = 0
        self._total_turns = 0
        self._total_barge_ins = 0

    def register(self, session_id: str) -> int:
        with self._lock:
            if session_id not in self._active:
                self._active.add(session_id)
                self._total_sessions += 1
            return len(self._active)

    def unregister(self, session_id: str) -> int:
        with self._lock:
            self._active.discard(session_id)
            return len(self._active)

    def record_turn(self) -> int:
        with self._lock:
            self._total_turns += 1
            return self._total_turns

    def record_barge_in(self) -> int:
        with self._lock:
            self._total_barge_ins += 1
            return self._total_barge_ins

    def active_count(self) -> int:
        with self._lock:
            return len(self._active)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {
                "ready": True,
                "active_sessions": len(self._active),
                "total_sessions": self._total_sessions,
                "total_turns": self._total_turns,
                "total_barge_ins": self._total_barge_ins,
            }


def _extract_sub_audio_status(sub_eng: Any) -> tuple[dict[str, Any], bool, float]:
    """Normalize status, readiness, and VRAM MiB for an optional Plane 1 audio engine."""
    if sub_eng is not None and hasattr(sub_eng, "status"):
        try:
            st = dict(sub_eng.status() or {})
        except Exception:
            st = {"ready": False, "loaded": False, "configured": False}
    elif sub_eng is not None:
        st = {
            "ready": bool(getattr(sub_eng, "ready", False)),
            "loaded": bool(getattr(sub_eng, "loaded", False)),
            "configured": bool(getattr(sub_eng, "configured", False)),
        }
    else:
        st = {"ready": False, "loaded": False, "configured": False, "vram_bytes": 0, "vram_mb": 0.0}

    ready = bool(st.get("ready") or st.get("loaded") or st.get("configured"))
    if "vram_mb" in st and st["vram_mb"] is not None:
        vram_mb = float(st["vram_mb"])
    else:
        vram_mb = round(float(st.get("vram_bytes") or 0) / (1024.0 * 1024.0), 2)
        st["vram_mb"] = vram_mb
    return st, ready, vram_mb


def get_audio_engine_status(
    engine: Any,
    audio_scheduler: EmbedMicroScheduler | None = None,
    audio_latency: AudioLatencyTracker | None = None,
    duplex_tracker: DuplexSessionTracker | None = None,
) -> dict[str, Any]:
    """Build normalized live status for optional Whisper STT, Phoneme Ear, and TTS engines."""
    w_eng = getattr(engine, "_whisper_engine", None)
    p_eng = getattr(engine, "_phoneme_engine", None)
    k_eng = getattr(engine, "_kokoro_engine", None)
    c_eng = getattr(engine, "_chatterbox_engine", None)

    if w_eng is not None and hasattr(w_eng, "status"):
        try:
            w_st = dict(w_eng.status() or {})
        except Exception:
            w_st = {"ready": False, "configured": False}
    elif w_eng is not None:
        w_st = {
            "ready": bool(getattr(w_eng, "ready", False)),
            "configured": bool(getattr(w_eng, "configured", False)),
        }
    else:
        w_st = {"ready": False, "configured": False, "vram_mb": 0.0}

    w_ready = bool(w_st.get("ready") or w_st.get("configured"))
    w_vram_mb = float(w_st.get("vram_mb") or 0.0)
    if "vram_mb" not in w_st:
        w_st["vram_mb"] = round(w_vram_mb, 2)

    p_st, p_ready, p_vram_mb = _extract_sub_audio_status(p_eng)
    k_st, k_ready, k_vram_mb = _extract_sub_audio_status(k_eng)
    c_st, c_ready, c_vram_mb = _extract_sub_audio_status(c_eng)

    lat_snap = audio_latency.snapshot() if audio_latency is not None else None
    if lat_snap is not None:
        w_st.setdefault("infer_count", lat_snap["whisper"]["count"])
        w_st.setdefault("last_ms", lat_snap["whisper"]["last_ms"])
        w_st.setdefault("p50_ms", lat_snap["whisper"]["p50_ms"])
        if "kokoro" in lat_snap:
            k_st.setdefault("infer_count", lat_snap["kokoro"]["count"])
            k_st.setdefault("last_ms", lat_snap["kokoro"]["last_ms"])
            k_st.setdefault("p50_ms", lat_snap["kokoro"]["p50_ms"])
        if "chatterbox" in lat_snap:
            c_st.setdefault("infer_count", lat_snap["chatterbox"]["count"])
            c_st.setdefault("last_ms", lat_snap["chatterbox"]["last_ms"])
            c_st.setdefault("p50_ms", lat_snap["chatterbox"]["p50_ms"])

    duplex_snap = (
        duplex_tracker.snapshot()
        if duplex_tracker is not None
        else {"ready": True, "active_sessions": 0, "total_sessions": 0, "total_turns": 0, "total_barge_ins": 0}
    )

    return {
        "ok": True,
        "ready": bool(w_ready or p_ready or k_ready or c_ready),
        "whisper_ready": w_ready,
        "phoneme_ready": p_ready,
        "kokoro_ready": k_ready,
        "chatterbox_ready": c_ready,
        "tts_ready": bool(k_ready or c_ready),
        "duplex_ready": bool(duplex_snap["ready"]),
        "duplex_active_sessions": int(duplex_snap["active_sessions"]),
        "duplex": duplex_snap,
        "vram_mb": round(w_vram_mb + p_vram_mb + k_vram_mb + c_vram_mb, 2),
        "whisper": w_st,
        "phoneme": p_st,
        "kokoro": k_st,
        "chatterbox": c_st,
        "latency": lat_snap,
        "lanes": audio_scheduler.snapshot() if audio_scheduler is not None else None,
    }


class ComputeTelemetry:
    """Aggregates cached NVML GPU state, GGUF/mmproj metadata, slot usage, and rolling perf."""

    def __init__(
        self,
        engine: Any,
        scheduler: PriorityLaneScheduler,
        nvml_reader: NVMLReader | None = None,
        audio_scheduler: EmbedMicroScheduler | None = None,
        audio_latency: AudioLatencyTracker | None = None,
        duplex_tracker: DuplexSessionTracker | None = None,
    ) -> None:
        self._engine = engine
        self._scheduler = scheduler
        self._nvml = nvml_reader if nvml_reader is not None else NVMLReader()
        self._audio_scheduler = audio_scheduler
        self._audio_latency = audio_latency
        self._duplex_tracker = duplex_tracker
        self.perf = RollingPerfTracker()
        self._gguf_path = str(getattr(engine, "model_path", "") or "")
        self._gguf_bytes = _safe_file_bytes(self._gguf_path)
        self._mmproj_path = getattr(engine, "mmproj_path", None)
        self._mmproj_bytes = _safe_file_bytes(self._mmproj_path)

    def status(self) -> dict[str, Any]:
        gpu = self._nvml.read()
        sched = self._scheduler.snapshot()
        perf = self.perf.snapshot()
        cuda_stats = {}
        if hasattr(self._engine, "cuda_stats"):
            try:
                cuda_stats = self._engine.cuda_stats()
            except Exception:
                cuda_stats = {}
        audio_st = get_audio_engine_status(
            self._engine,
            audio_scheduler=self._audio_scheduler,
            audio_latency=self._audio_latency,
            duplex_tracker=self._duplex_tracker,
        )
        vision_ready = bool(getattr(self._engine, "mmproj_ready", False))
        audio_ready = bool(audio_st["ready"])
        return {
            "ok": True,
            "engine": "awzeal-bonsai-c",
            "model": getattr(self._engine, "alias", ""),
            "gpu": gpu,
            "gguf": {
                "filename": Path(self._gguf_path).name if self._gguf_path else None,
                "bytes": self._gguf_bytes,
                "gb": round(self._gguf_bytes / (1024.0 ** 3), 3) if self._gguf_bytes is not None else None,
            },
            "mmproj": {
                "ready": vision_ready,
                "filename": Path(self._mmproj_path).name if self._mmproj_path else None,
                "bytes": self._mmproj_bytes,
            },
            "modalities": {
                "vision": vision_ready,
                "audio": audio_ready,
            },
            "audio": {
                "ready": audio_ready,
                "whisper_ready": bool(audio_st["whisper_ready"]),
                "phoneme_ready": bool(audio_st["phoneme_ready"]),
                "kokoro_ready": bool(audio_st["kokoro_ready"]),
                "chatterbox_ready": bool(audio_st["chatterbox_ready"]),
                "tts_ready": bool(audio_st["tts_ready"]),
                "duplex_ready": bool(audio_st["duplex_ready"]),
                "duplex_active_sessions": int(audio_st["duplex_active_sessions"]),
                "duplex": audio_st["duplex"],
                "vram_mb": audio_st["vram_mb"],
                "whisper": audio_st["whisper"],
                "phoneme": audio_st["phoneme"],
                "kokoro": audio_st["kokoro"],
                "chatterbox": audio_st["chatterbox"],
                "latency": audio_st["latency"],
                "lanes": audio_st["lanes"],
            },
            "slots": {
                "total": sched["total_slots"],
                "interactive_reserved": sched["interactive_slots"],
                "general": sched["general_slots"],
                "active": sched["active_count"],
                "active_interactive": sched["active_interactive"],
                "active_general": sched["active_general"],
                "free": sched["free_slots"],
                "queued": sched["queued_total"],
            },
            "perf": perf,
            "cuda": cuda_stats,
        }

    def health_summary(self) -> dict[str, Any]:
        st = self.status()
        gpu = st["gpu"]
        b1 = st["perf"]["batch1"]
        return {
            "gpu_name": gpu.get("gpu_name"),
            "nvml_available": gpu.get("nvml_available"),
            "vram_total_mb": gpu.get("vram_total_mb"),
            "vram_used_mb": gpu.get("vram_used_mb"),
            "vram_free_mb": gpu.get("vram_free_mb"),
            "gguf_bytes": st["gguf"]["bytes"],
            "slots_active": st["slots"]["active"],
            "slots_total": st["slots"]["total"],
            "slots_interactive_reserved": st["slots"]["interactive_reserved"],
            "queued_total": st["slots"]["queued"],
            "batch1_ttft_ms_p50": b1["ttft_ms"]["p50"],
            "batch1_decode_tps_p50": b1["decode_tps"]["p50"],
        }


# ---------------------------------------------------------------------------
# Direct Busy-Fallback & Cascade Upstream Router (HTTP + SSE proxy)
# ---------------------------------------------------------------------------

def _normalize_sse_overflow_line(line: bytes) -> bytes | None:
    """Normalize upstream SSE lines so trailing usage-only frames never emit empty choices: [].

    Matches local awzeal_serve.py streaming chunks so clients assuming ev["choices"][0]
    never crash on llama-server fallback/cascade tails while preserving usage telemetry.
    """
    if not line.startswith(b"data:"):
        return line
    raw = line[5:].strip()
    if not raw or raw == b"[DONE]":
        return line
    try:
        obj = json.loads(raw.decode("utf-8"))
    except Exception:
        return line
    if not isinstance(obj, dict):
        return line
    choices = obj.get("choices")
    if isinstance(choices, list) and len(choices) == 0:
        if obj.get("usage") is not None:
            obj["choices"] = [{"index": 0, "delta": {}, "finish_reason": None}]
            ending = b"\r\n" if line.endswith(b"\r\n") else b"\n"
            return b"data: " + json.dumps(obj, separators=(",", ":")).encode("utf-8") + ending
        return None
    return line


def _probe_remote_slots(base_url: str, timeout_s: float = 1.0) -> dict[str, Any] | None:
    """Best-effort probe of remote llama-server /slots or awzeal /v1/scheduler/status."""
    u = urllib.parse.urlparse(base_url.rstrip("/"))
    if not u.hostname:
        return None
    conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
    port = u.port or (443 if u.scheme == "https" else 80)
    for path in ("/v1/scheduler/status", "/slots"):
        try:
            conn = conn_cls(u.hostname, port, timeout=timeout_s)
            try:
                conn.request("GET", path)
                resp = conn.getresponse()
                body = resp.read(65536)
                if not (200 <= resp.status < 300):
                    continue
                data = json.loads(body.decode("utf-8"))
                if isinstance(data, dict) and "total_slots" in data:
                    return {
                        "total_slots": int(data.get("total_slots", 0)),
                        "free_slots": int(data.get("free_slots", 0)),
                        "active_slots": len(data.get("active_slots") or []),
                        "source": path,
                    }
                if isinstance(data, list):
                    total = len(data)
                    busy = sum(1 for s in data if isinstance(s, dict) and (s.get("is_processing") or s.get("state") == 1))
                    return {
                        "total_slots": total,
                        "free_slots": max(0, total - busy),
                        "active_slots": busy,
                        "source": path,
                    }
            finally:
                conn.close()
        except Exception:
            continue
    return None


def _normalize_completions_url(base_url: str) -> str:
    u = (base_url or "").strip().rstrip("/")
    if not u:
        return ""
    if u.endswith("/chat/completions"):
        return u
    if u.endswith("/v1"):
        return f"{u}/chat/completions"
    return f"{u}/v1/chat/completions"


def _normalize_health_url(base_url: str) -> str:
    u = (base_url or "").strip().rstrip("/")
    if not u:
        return ""
    if u.endswith("/chat/completions"):
        u = u[: -len("/chat/completions")]
    if u.endswith("/v1"):
        u = u[: -len("/v1")]
    return f"{u}/health"


class UpstreamRouter:
    """Direct HTTP/SSE proxy to busy-fallback or cascade upstream without MicroScheduler hop."""

    def __init__(
        self,
        busy_fallback_url: str = "",
        busy_fallback_model: str = "",
        busy_wait_s: float = 3.0,
        cascade_url: str = "",
        cascade_model: str = "",
        upstream_timeout_s: float = 300.0,
    ) -> None:
        self.busy_fallback_url = (busy_fallback_url or os.environ.get("AWZEAL_BUSY_FALLBACK_URL", "")).strip()
        self.busy_fallback_model = (busy_fallback_model or os.environ.get("AWZEAL_BUSY_FALLBACK_MODEL", "")).strip()
        env_bw = os.environ.get("AWZEAL_BUSY_WAIT_S", "").strip()
        if env_bw:
            try:
                busy_wait_s = float(env_bw)
            except ValueError:
                pass
        self.busy_wait_s = max(0.01, float(busy_wait_s))

        self.cascade_url = (cascade_url or os.environ.get("AWZEAL_CASCADE_URL", "")).strip()
        self.cascade_model = (cascade_model or os.environ.get("AWZEAL_CASCADE_MODEL", "")).strip()
        self.upstream_timeout_s = max(1.0, float(upstream_timeout_s))

        self._health_lock = threading.Lock()
        self._health_cache: dict[str, tuple[float, dict[str, Any]]] = {}

    def select_explicit_cascade(self, headers: Any, body: dict[str, Any]) -> tuple[str, str] | None:
        if not self.cascade_url:
            return None
        req_model = str(body.get("model") or "").strip()
        if _wants_explicit_cascade(headers, body) or (self.cascade_model and req_model == self.cascade_model):
            return self.cascade_url, (self.cascade_model or req_model)
        return None

    def select_overflow_target(self, req_model: str, is_interactive: bool = False) -> tuple[str, str, str] | None:
        """Return (base_url, target_model, target_kind) for saturation overflow, or None.

        Interactive requests MUST NOT silently downgrade to a smaller busy-fallback model (e.g. bonsai-4b).
        """
        if not is_interactive and self.busy_fallback_url:
            return self.busy_fallback_url, (self.busy_fallback_model or req_model), "busy_fallback"
        if self.cascade_url:
            return self.cascade_url, (self.cascade_model or req_model), "cascade"
        return None

    def acquire_wait_budget(self, default_queue_timeout_s: float, is_interactive: bool = False) -> float:
        if not is_interactive and self.busy_fallback_url:
            return min(self.busy_wait_s, default_queue_timeout_s)
        return default_queue_timeout_s

    def config_summary(self) -> dict[str, Any]:
        return {
            "busy_fallback": {
                "configured": bool(self.busy_fallback_url),
                "url": self.busy_fallback_url or None,
                "model": self.busy_fallback_model or None,
                "busy_wait_s": self.busy_wait_s if self.busy_fallback_url else None,
            },
            "cascade": {
                "configured": bool(self.cascade_url),
                "url": self.cascade_url or None,
                "model": self.cascade_model or None,
            },
        }

    def check_backend_health(self, kind: str, base_url: str, model: str) -> dict[str, Any]:
        if not base_url:
            return {"configured": False, "status": "unconfigured"}
        now = time.monotonic()
        with self._health_lock:
            cached = self._health_cache.get(kind)
            if cached and (now - cached[0]) < 5.0:
                return dict(cached[1])
        h_url = _normalize_health_url(base_url)
        t0 = time.monotonic()
        status = "degraded"
        http_code = None
        try:
            u = urllib.parse.urlparse(h_url)
            conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
            conn = conn_cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=1.5)
            try:
                conn.request("GET", u.path or "/health")
                resp = conn.getresponse()
                http_code = resp.status
                resp.read(1024)
                status = "healthy" if 200 <= resp.status < 300 else "degraded"
            finally:
                conn.close()
        except Exception:
            status = "unreachable"
        slots_info = _probe_remote_slots(base_url) if status == "healthy" else None
        res = {
            "configured": True,
            "status": status,
            "http_status": http_code,
            "model": model or None,
            "latency_ms": round((time.monotonic() - t0) * 1000.0, 1),
            "slots": slots_info,
        }
        with self._health_lock:
            self._health_cache[kind] = (now, res)
        return dict(res)

    def proxy_chat_completions(
        self,
        handler: Any,
        target_base_url: str,
        target_model: str,
        req_body: dict[str, Any],
        extra_headers: dict[str, str] | None = None,
    ) -> tuple[int, bool]:
        """Forward a /v1/chat/completions request (blocking or streaming SSE) to upstream."""
        url = _normalize_completions_url(target_base_url)
        u = urllib.parse.urlparse(url)
        fwd_body = dict(req_body)
        if target_model:
            fwd_body["model"] = target_model
        fwd_body.pop("cascade", None)
        payload = json.dumps(fwd_body).encode("utf-8")
        stream = bool(fwd_body.get("stream", False))

        hdrs = {
            "Content-Type": "application/json",
            "Content-Length": str(len(payload)),
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if extra_headers:
            hdrs.update(extra_headers)

        conn_cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = conn_cls(u.hostname, u.port or (443 if u.scheme == "https" else 80), timeout=self.upstream_timeout_s)
        try:
            path = u.path + (f"?{u.query}" if u.query else "")
            conn.request("POST", path, body=payload, headers=hdrs)
            resp = conn.getresponse()
            ctype = resp.getheader("Content-Type") or ("text/event-stream" if stream else "application/json")

            if stream and 200 <= resp.status < 300:
                handler.send_response(resp.status)
                handler.send_header("Content-Type", ctype)
                handler.send_header("Cache-Control", "no-cache")
                handler.send_header("X-Accel-Buffering", "no")
                handler.send_header("X-Awzeal-Routed", target_model or "upstream")
                handler.end_headers()
                while True:
                    line = resp.readline()
                    if not line:
                        break
                    out_line = _normalize_sse_overflow_line(line)
                    if out_line is None:
                        continue
                    try:
                        handler.wfile.write(out_line)
                        handler.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        break
                return resp.status, True

            raw = resp.read()
            try:
                handler.send_response(resp.status)
                handler.send_header("Content-Type", ctype)
                handler.send_header("Content-Length", str(len(raw)))
                handler.send_header("X-Awzeal-Routed", target_model or "upstream")
                handler.end_headers()
                handler.wfile.write(raw)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return resp.status, False
        finally:
            conn.close()


# ---------------------------------------------------------------------------
# Unified Control-Plane Facade
# ---------------------------------------------------------------------------

class AwzealControlPlane:
    """Wires PriorityLaneScheduler, ComputeTelemetry, FluxEventBus, and UpstreamRouter."""

    def __init__(
        self,
        engine: Any,
        interactive_slots: int | None = None,
        queue_timeout_s: float = 60.0,
        busy_fallback_url: str = "",
        busy_fallback_model: str = "",
        busy_wait_s: float = 3.0,
        cascade_url: str = "",
        cascade_model: str = "",
        nvml_reader: NVMLReader | None = None,
        interactive_preempt: bool | None = None,
        max_slot_age_s: float | None = None,
        busy_no_think: bool | None = None,
    ) -> None:
        self.engine = engine
        total_slots = max(1, int(getattr(engine, "num_slots", 1) or 1))
        self.scheduler = PriorityLaneScheduler(
            total_slots=total_slots,
            interactive_slots=interactive_slots,
            queue_timeout_s=queue_timeout_s,
            interactive_preempt=interactive_preempt,
            max_slot_age_s=max_slot_age_s,
            busy_no_think=busy_no_think,
        )
        self.flux = FluxEventBus(maxlen=64)
        self.embed_scheduler = EmbedMicroScheduler(queue_timeout_s=queue_timeout_s)
        self.audio_scheduler = EmbedMicroScheduler(queue_timeout_s=queue_timeout_s)
        self.audio_latency = AudioLatencyTracker()
        self.duplex_tracker = DuplexSessionTracker()
        self._last_preempt_flux_ts = 0.0
        self.telemetry = ComputeTelemetry(
            engine=engine,
            scheduler=self.scheduler,
            nvml_reader=nvml_reader,
            audio_scheduler=self.audio_scheduler,
            audio_latency=self.audio_latency,
            duplex_tracker=self.duplex_tracker,
        )
        self.router = UpstreamRouter(
            busy_fallback_url=busy_fallback_url,
            busy_fallback_model=busy_fallback_model,
            busy_wait_s=busy_wait_s,
            cascade_url=cascade_url,
            cascade_model=cascade_model,
        )
        # Attach preemption + reaper callbacks & config onto engine
        if hasattr(engine, "attach_preemption_hooks"):
            engine.attach_preemption_hooks(
                enabled=self.scheduler.interactive_preempt,
                on_preempt=self.on_bg_preempt,
                max_slot_age_s=self.scheduler.max_slot_age_s,
                on_reap=self.on_slot_reaped,
            )

    def on_bg_preempt(self, paused_bg_slots: int = 0, prefill_preempt: bool = False) -> None:
        self.scheduler.record_preemption(paused_bg_slots=paused_bg_slots, prefill_preempt=prefill_preempt)
        now = time.monotonic()
        if paused_bg_slots > 0 and (now - self._last_preempt_flux_ts) >= 1.0:
            self._last_preempt_flux_ts = now
            self.flux.emit(
                "bg_preempted",
                paused_bg=int(paused_bg_slots),
                reason="prefill_preempt" if prefill_preempt else "decode_preempt",
                model=getattr(self.engine, "alias", ""),
            )

    def on_slot_reaped(self, slot_id: int | None = None, reason: str = "max_age", age_s: float = 0.0) -> None:
        self.scheduler.record_slot_reaped(reason=reason)
        self.flux.emit(
            "slot_reaped",
            slot_id=slot_id,
            reason=reason,
            age_s=round(max(0.0, float(age_s)), 2),
            model=getattr(self.engine, "alias", ""),
        )

    def on_busy_no_think_shed(
        self,
        req_id: str,
        priority: str,
        slot_id: int,
        wait_ms: float = 0.0,
        reason: str = "queue_pressure",
        source: str = "",
    ) -> None:
        self.scheduler.record_busy_no_think_shed()
        self.flux.emit(
            "think_shed",
            req_id=req_id,
            priority=priority,
            slot_id=slot_id,
            wait_ms=round(max(0.0, float(wait_ms)), 2),
            shed="no-think",
            reason=reason,
            source=source,
            model=getattr(self.engine, "alias", ""),
        )

    def scheduler_status(self) -> dict[str, Any]:
        snap = self.scheduler.snapshot()
        cfg = self.router.config_summary()
        return {
            "ok": True,
            "engine": "awzeal-native-plane",
            "total_slots": snap["total_slots"],
            "interactive_slots": snap["interactive_slots"],
            "general_slots": snap["general_slots"],
            "active_count": snap["active_count"],
            "free_slots": snap["free_slots"],
            "free_general_slots": snap["free_general_slots"],
            "free_reserved_slots": snap["free_reserved_slots"],
            "active_interactive": snap["active_interactive"],
            "active_general": snap["active_general"],
            "queued_total": snap["queued_total"],
            "queued_by_priority": snap["queued_by_priority"],
            "active_slots": snap["active_slots"],
            "queue_timeout_s": snap["queue_timeout_s"],
            "max_slot_age_s": snap["max_slot_age_s"],
            "busy_fallback": cfg["busy_fallback"],
            "cascade": cfg["cascade"],
            "counters": snap["counters"],
            "interactive_preempt": snap["interactive_preempt"],
            "busy_no_think": snap["busy_no_think"],
            "slot_cached_tokens": snap["slot_cached_tokens"],
            "flux_subscribers": self.flux.subscriber_count(),
            "embed_lanes": self.embed_scheduler.snapshot(),
            "audio_lanes": self.audio_scheduler.snapshot(),
        }

    def audio_status(self) -> dict[str, Any]:
        return get_audio_engine_status(
            self.engine,
            audio_scheduler=self.audio_scheduler,
            audio_latency=self.audio_latency,
            duplex_tracker=self.duplex_tracker,
        )

    def record_audio_latency(self, kind: str, latency_ms: float) -> None:
        self.audio_latency.record(kind, latency_ms)

    def register_duplex_session(self, session_id: str, *, voice: str = "") -> int:
        active = self.duplex_tracker.register(session_id)
        self.flux.emit(
            "audio.duplex_start",
            session_id=session_id,
            voice=voice or None,
            active_sessions=active,
            lane=AUDIO_LANE_NAMES[EMBED_LANE_P0],
        )
        return active

    def unregister_duplex_session(
        self,
        session_id: str,
        *,
        turns: int = 0,
        barge_ins: int = 0,
        duration_s: float = 0.0,
        reason: str = "closed",
    ) -> int:
        active = self.duplex_tracker.unregister(session_id)
        self.flux.emit(
            "audio.duplex_end",
            session_id=session_id,
            active_sessions=active,
            turns_count=int(turns),
            barge_in_count=int(barge_ins),
            duration_s=round(max(0.0, float(duration_s)), 3),
            reason=reason,
        )
        return active

    def record_duplex_turn(
        self,
        session_id: str,
        *,
        turn_id: str | None = None,
        latency_ms: float = 0.0,
        voice: str = "",
        ear_qa: str = "off",
        ear_passed: bool | None = None,
        chunks: int = 0,
        duration_s: float = 0.0,
        cancelled: bool = False,
    ) -> None:
        self.duplex_tracker.record_turn()
        self.audio_latency.record("duplex", latency_ms)
        self.flux.emit(
            "audio.duplex_turn",
            session_id=session_id,
            turn_id=turn_id,
            latency_ms=round(max(0.0, float(latency_ms)), 2),
            voice=voice or None,
            ear_qa=ear_qa,
            ear_passed=ear_passed,
            passed=ear_passed,
            chunks=int(chunks),
            duration_s=round(max(0.0, float(duration_s)), 4),
            cancelled=bool(cancelled),
            lane=AUDIO_LANE_NAMES[EMBED_LANE_P0],
        )

    def record_duplex_barge_in(
        self,
        session_id: str,
        *,
        turn_id: str | None = None,
        reason: str = "barge_in",
    ) -> None:
        total_bi = self.duplex_tracker.record_barge_in()
        self.flux.emit(
            "audio.duplex_barge_in",
            session_id=session_id,
            turn_id=turn_id,
            reason=reason,
            barge_in_count=total_bi,
            lane=AUDIO_LANE_NAMES[EMBED_LANE_P0],
        )

    def queue_detail(self) -> dict[str, Any]:
        snap = self.scheduler.snapshot()
        inflight = [
            {
                "request_id": s["req_id"],
                "slot_id": s["slot_id"],
                "priority": s["priority"].upper(),
                "is_interactive": s["is_interactive"],
                "source": s["source"],
                "model": s["model"],
                "age_s": s["age_s"],
            }
            for s in snap["active_slots"]
        ]
        return {
            "ok": True,
            "engine": "awzeal-native-plane",
            "total_slots": snap["total_slots"],
            "interactive_slots": snap["interactive_slots"],
            "inflight": inflight,
            "queued": snap["queued"],
            "queued_by_priority": snap["queued_by_priority"],
        }

    def backend_health(self) -> dict[str, Any]:
        snap = self.scheduler.snapshot()
        perf = self.telemetry.perf.snapshot()
        b1 = perf["batch1"]
        return {
            "ok": True,
            "engine": "awzeal-native-plane",
            "backends": {
                "local": {
                    "status": "healthy",
                    "model": getattr(self.engine, "alias", ""),
                    "total_slots": snap["total_slots"],
                    "interactive_slots": snap["interactive_slots"],
                    "active_slots": snap["active_count"],
                    "free_slots": snap["free_slots"],
                    "queued": snap["queued_total"],
                    "batch1_ttft_ms_p50": b1["ttft_ms"]["p50"],
                    "batch1_decode_tps_p50": b1["decode_tps"]["p50"],
                },
                "busy_fallback": self.router.check_backend_health(
                    "busy_fallback", self.router.busy_fallback_url, self.router.busy_fallback_model
                ),
                "cascade": self.router.check_backend_health(
                    "cascade", self.router.cascade_url, self.router.cascade_model
                ),
            },
        }

    def serve_flux_sse(self, handler: Any, query_string: str = "", last_event_id_hdr: str = "") -> None:
        """Serve GET /v1/flux/events SSE stream (ring replay + live push, metadata only)."""
        qs = urllib.parse.parse_qs(query_string or "")
        replay = 64
        if "replay" in qs and qs["replay"]:
            try:
                replay = max(0, min(64, int(qs["replay"][0])))
            except ValueError:
                replay = 64
        once = str((qs.get("once") or ["0"])[0]).strip().lower() in ("1", "true", "yes")
        last_id: int | None = None
        if last_event_id_hdr:
            try:
                last_id = int(last_event_id_hdr.strip())
            except ValueError:
                last_id = None

        replayed, sub_q = self.flux.subscribe(replay=replay, last_event_id=last_id)
        try:
            handler.send_response(200)
            handler.send_header("Content-Type", "text/event-stream")
            handler.send_header("Cache-Control", "no-cache")
            handler.send_header("X-Accel-Buffering", "no")
            handler.send_header("X-Awzeal-Engine", "bonsai-c")
            handler.end_headers()

            for ev in replayed:
                frame = f"id: {ev['seq']}\nevent: {ev['event']}\ndata: {json.dumps(ev)}\n\n"
                handler.wfile.write(frame.encode("utf-8"))
            handler.wfile.flush()

            if once:
                return

            stop_fn: Callable[[], bool] = lambda: bool(getattr(self.engine, "_stop", False))
            while not stop_fn():
                try:
                    ev = sub_q.get(timeout=5.0)
                except queue.Empty:
                    handler.wfile.write(b": keepalive\n\n")
                    handler.wfile.flush()
                    continue
                frame = f"id: {ev['seq']}\nevent: {ev['event']}\ndata: {json.dumps(ev)}\n\n"
                handler.wfile.write(frame.encode("utf-8"))
                handler.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return
        finally:
            self.flux.unsubscribe(sub_q)
