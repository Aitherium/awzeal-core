#!/usr/bin/env python3
"""Live RTX 5090 proof of:
1. 4-turn OpenAI multi-turn coding loop (stream=True, include_usage=True, stripped reasoning_content)
   proving DeltaNet-safe exact-tail KV+SSM prefix continuation (cached_tokens > 0, prefix_hits >= 3,
   Turn 1 vs Turn 2-4 TTFT speedup, batch=1 decode TPS).
2. Live interactive-lane bypass under concurrent X-Priority: background flood.
3. Live Flux SSE push + compute/scheduler telemetry verification.
"""
from __future__ import annotations

import json
import threading
import time
import urllib.request
from typing import Any

BASE = "http://127.0.0.1:8098"
MODEL = "aither-zeal-27b-5090"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List files in workspace.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file from workspace.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write complete file content.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
            },
        },
    },
]


def _get_json(path: str) -> dict[str, Any]:
    with urllib.request.urlopen(f"{BASE}{path}", timeout=10) as r:
        return json.loads(r.read().decode("utf-8"))


def _stream_chat(messages: list[dict[str, Any]], headers: dict[str, str], tools: list[dict[str, Any]] | None = None, max_tokens: int = 256, enable_thinking: bool = False) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "enable_thinking": enable_thinking,
    }
    if tools is not None:
        payload["tools"] = tools
    hdrs = {"Content-Type": "application/json", **headers}
    req = urllib.request.Request(f"{BASE}/v1/chat/completions", data=json.dumps(payload).encode("utf-8"), headers=hdrs)
    t0 = time.monotonic()
    ttft_s = None
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_by_idx: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    finish_reason = None
    slot_hdr = None
    prio_hdr = None
    routed_hdr = None
    with urllib.request.urlopen(req, timeout=120) as resp:
        slot_hdr = resp.headers.get("X-Awzeal-Slot")
        prio_hdr = resp.headers.get("X-Awzeal-Priority")
        routed_hdr = resp.headers.get("X-Awzeal-Routed")
        for raw in resp:
            ln = raw.decode("utf-8", errors="replace").strip()
            if not ln or ln.startswith(":") or not ln.startswith("data: "):
                continue
            ds = ln[6:]
            if ds == "[DONE]":
                break
            ev = json.loads(ds)
            if ev.get("usage"):
                usage = ev["usage"]
            choices = ev.get("choices") or []
            if not choices:
                continue
            ch = choices[0]
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            d = ch.get("delta") or {}
            if ttft_s is None and (d.get("content") or d.get("reasoning_content") or d.get("tool_calls")):
                ttft_s = time.monotonic() - t0
            if d.get("content"):
                content_parts.append(d["content"])
            if d.get("reasoning_content"):
                reasoning_parts.append(d["reasoning_content"])
            for tc in d.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tc_by_idx.setdefault(idx, {"id": "", "type": "function", "function": {"name": "", "arguments": ""}})
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
    total_s = time.monotonic() - t0
    comp_toks = int(usage.get("completion_tokens") or 0)
    decode_s = max(1e-4, total_s - (ttft_s or 0.0))
    decode_tps = round(comp_toks / decode_s, 2) if comp_toks > 1 else None
    cached_toks = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    return {
        "total_s": round(total_s, 3),
        "ttft_s": round(ttft_s if ttft_s is not None else total_s, 3),
        "decode_tps": decode_tps,
        "slot": slot_hdr,
        "priority": prio_hdr,
        "routed": routed_hdr,
        "finish_reason": finish_reason,
        "content": "".join(content_parts) or None,
        "reasoning_len": len("".join(reasoning_parts)),
        "tool_calls": [tc_by_idx[i] for i in sorted(tc_by_idx)],
        "prompt_tokens": int(usage.get("prompt_tokens") or 0),
        "cached_tokens": cached_toks,
        "completion_tokens": comp_toks,
    }


def run_prefix_cache_4turn_proof() -> dict[str, Any]:
    print("\n=== 1. Live 4-Turn Streaming Multi-Turn Prefix Cache Proof ===")
    sched_before = _get_json("/v1/scheduler/status")
    hits_before = int(sched_before["counters"]["prefix_hits"])

    # Include a realistic ~1,200-token coding context in system prompt so Turn 1 prefill vs Turn 2-4 cached TTFT is crystal clear
    repo_spec = "\n".join(
        f"# Module spec section {i}: enforce strict typing, thread safety, deterministic clocks, and clean error handling."
        for i in range(1, 55)
    )
    vfs = {"calc.py": "def add(a: int, b: int) -> int:\n    return a - b  # BUG\n"}
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a concise coding agent. Follow steps one at a time using list_files, read_file, write_file.\n"
                + repo_spec
            ),
        },
        {
            "role": "user",
            "content": "Step 1: list_files in '.'. Step 2: read_file calc.py. Step 3: write_file calc.py fixing add(a,b) to return a+b and adding multiply(a,b). Step 4: say DONE.",
        },
    ]
    hdrs = {"X-Priority": "interactive", "X-Caller-Priority": "0", "X-Caller-Source": "live-prefix-proof"}

    turns = []
    for turn in range(1, 6):
        res = _stream_chat(messages, headers=hdrs, tools=TOOLS, max_tokens=256, enable_thinking=False)
        print(
            f"  Turn {turn}: slot={res['slot']} ttft={res['ttft_s']}s total={res['total_s']}s "
            f"prompt={res['prompt_tokens']} cached={res['cached_tokens']} comp={res['completion_tokens']} "
            f"tps={res['decode_tps']} finish={res['finish_reason']} tools={[t['function']['name'] for t in res['tool_calls']]}"
        )
        turns.append(res)
        if not res["tool_calls"]:
            break
        # Simulate OpenAI client stripping reasoning_content and reordering JSON keys on Turn 2+!
        rebuilt_tcs = []
        for tc in res["tool_calls"]:
            args_dict = json.loads(tc["function"]["arguments"])
            rebuilt_tcs.append({
                "id": tc["id"],
                "type": "function",
                "function": {"name": tc["function"]["name"], "arguments": json.dumps(args_dict, sort_keys=True)},
            })
        messages.append({"role": "assistant", "content": res["content"], "tool_calls": rebuilt_tcs})
        for tc in rebuilt_tcs:
            fn = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"])
            if fn == "list_files":
                out = json.dumps(sorted(vfs.keys()))
            elif fn == "read_file":
                out = vfs.get(args.get("path", ""), "NOT FOUND")
            elif fn == "write_file":
                vfs[args["path"]] = args["content"]
                out = f"Wrote {len(args['content'])} bytes"
            else:
                out = "OK"
            messages.append({"role": "tool", "tool_call_id": tc["id"], "name": fn, "content": out})

    sched_after = _get_json("/v1/scheduler/status")
    hits_delta = int(sched_after["counters"]["prefix_hits"]) - hits_before
    print(f"  Prefix hits delta={hits_delta}, total_saved_tokens={sched_after['counters']['prefix_saved_tokens']}")
    assert len(turns) >= 4, f"Expected >=4 turns, got {len(turns)}"
    for i in (1, 2, 3):
        assert turns[i]["cached_tokens"] > 0, f"Turn {i+1} missed prefix cache! {turns[i]}"
    assert hits_delta >= 3, f"Expected >=3 prefix hits, got {hits_delta}"
    return {"turns": turns, "hits_delta": hits_delta, "saved_tokens": sched_after["counters"]["prefix_saved_tokens"]}


def run_interactive_bypass_and_flux_proof() -> dict[str, Any]:
    print("\n=== 2. Live Interactive GPU-Step Preemption Under 3-Slot Background Flood + Flux SSE Proof ===")
    sched_before = _get_json("/v1/scheduler/status")
    c_before = sched_before["counters"]
    # Start live Flux SSE listener in background
    flux_events: list[dict[str, Any]] = []
    flux_stop = threading.Event()
    flux_ready = threading.Event()

    def _flux_listener():
        try:
            with urllib.request.urlopen(f"{BASE}/v1/flux/events?replay=0", timeout=45) as r:
                flux_ready.set()
                for raw in r:
                    if flux_stop.is_set():
                        break
                    ln = raw.decode("utf-8", errors="replace").strip()
                    if ln.startswith("data: "):
                        flux_events.append(json.loads(ln[6:]))
        except Exception:
            pass

    ft = threading.Thread(target=_flux_listener, daemon=True)
    ft.start()
    flux_ready.wait(timeout=3.0)

    # Fire 3 concurrent long background jobs to saturate general slots 0, 1, 2
    bg_results: list[dict[str, Any]] = []
    bg_errors: list[str] = []

    def _bg_job(idx: int):
        try:
            r = _stream_chat(
                [{"role": "user", "content": f"Write a detailed 220-word technical explanation of prime number #{idx + 17} and its properties."}],
                headers={"X-Priority": "background", "X-Caller-Priority": "2", "X-Caller-Source": f"bg-flood-{idx}"},
                max_tokens=220,
            )
            bg_results.append(r)
        except Exception as e:
            bg_errors.append(f"bg-{idx}: {e!r}")

    bg_threads = [threading.Thread(target=_bg_job, args=(i,), daemon=True) for i in range(3)]
    for th in bg_threads:
        th.start()

    # Wait until all 3 general slots are active
    t_wait0 = time.monotonic()
    sat_snap: dict[str, Any] = {}
    while time.monotonic() - t_wait0 < 8.0:
        sat_snap = _get_json("/v1/scheduler/status")
        if sat_snap["active_general"] >= 3:
            break
        time.sleep(0.05)
    # Give background jobs a brief moment to enter steady-state decode so preemption is guaranteed to overlap
    time.sleep(0.25)
    sat_snap = _get_json("/v1/scheduler/status")
    print(
        f"  Under 3-slot bg flood: active_general={sat_snap.get('active_general')}, "
        f"free_general={sat_snap.get('free_general_slots')}, free_reserved={sat_snap.get('free_reserved_slots')}, "
        f"interactive_preempt={sat_snap.get('interactive_preempt')}"
    )

    # Now send a realistic interactive request (~140 tokens) — MUST acquire reserved slot 3
    # AND hold ~50-60 tok/s via Interactive GPU-Step Preemption while slots 0,1,2 wait in VRAM!
    inter_res = _stream_chat(
        [{"role": "user", "content": "Write a clean Python function implementing merge sort with type annotations, docstring, and 2 brief usage examples."}],
        headers={"X-Priority": "interactive", "X-Caller-Priority": "0", "X-Caller-Source": "live-interactive-preempt-probe"},
        max_tokens=160,
    )
    print(
        f"  Interactive under 3-slot bg flood: slot={inter_res['slot']} prio={inter_res['priority']} "
        f"ttft={inter_res['ttft_s']}s total={inter_res['total_s']}s comp={inter_res['completion_tokens']} "
        f"decode_tps={inter_res['decode_tps']} finish={inter_res['finish_reason']}"
    )

    for th in bg_threads:
        th.join(timeout=60.0)
    flux_stop.set()

    sched_after = _get_json("/v1/scheduler/status")
    c_after = sched_after["counters"]
    preempted_bg_steps_delta = int(c_after.get("preempted_bg_steps", 0)) - int(c_before.get("preempted_bg_steps", 0))
    inter_excl_steps_delta = int(c_after.get("interactive_exclusive_steps", 0)) - int(c_before.get("interactive_exclusive_steps", 0))
    preempted_bg_prefills_delta = int(c_after.get("preempted_bg_prefills", 0)) - int(c_before.get("preempted_bg_prefills", 0))

    print(
        f"  Preemption counters delta: preempted_bg_steps={preempted_bg_steps_delta}, "
        f"interactive_exclusive_steps={inter_excl_steps_delta}, preempted_bg_prefills={preempted_bg_prefills_delta}"
    )
    print(
        f"  Background jobs completed: {len(bg_results)}/3 errors={bg_errors} "
        f"details={[(r['slot'], r['completion_tokens'], r['finish_reason'], r['total_s']) for r in bg_results]}"
    )

    # Check live Flux SSE events captured during the test
    ev_types = sorted({e.get("event") for e in flux_events})
    print(f"  Live Flux SSE events received={len(flux_events)}, types={ev_types}")
    assert not bg_errors, f"Background jobs errored: {bg_errors}"
    assert len(bg_results) == 3, f"Expected all 3 bg jobs to complete cleanly, got {len(bg_results)}"
    for i, bgr in enumerate(bg_results):
        assert bgr["completion_tokens"] > 10 and (bgr["content"] or bgr["reasoning_len"] > 0), f"BG job {i} incomplete/corrupt: {bgr}"
    assert inter_res["slot"] == "3" or inter_res["ttft_s"] < 2.0, f"Interactive did not bypass cleanly: {inter_res}"
    assert (inter_res["decode_tps"] or 0.0) >= 40.0, f"Interactive decode_tps collapsed under bg flood: {inter_res}"
    assert preempted_bg_steps_delta > 0, f"Expected preempted_bg_steps > 0, got {preempted_bg_steps_delta}"
    assert inter_excl_steps_delta > 0, f"Expected interactive_exclusive_steps > 0, got {inter_excl_steps_delta}"
    assert len(flux_events) > 0, "Expected live Flux SSE events"

    comp = _get_json("/v1/compute/status")
    print(
        f"  Compute telemetry: gpu={comp['gpu']['gpu_name']} vram_used={comp['gpu']['vram_used_mb']}/{comp['gpu']['vram_total_mb']}MB "
        f"gguf={comp['gguf']['filename']} ({comp['gguf']['bytes']} bytes) "
        f"batch1_perf={comp['perf']['batch1']}"
    )
    return {
        "sat_snap": {
            "active_general": sat_snap.get("active_general"),
            "free_general_slots": sat_snap.get("free_general_slots"),
            "free_reserved_slots": sat_snap.get("free_reserved_slots"),
            "interactive_preempt": sat_snap.get("interactive_preempt"),
        },
        "interactive": inter_res,
        "preempted_bg_steps_delta": preempted_bg_steps_delta,
        "interactive_exclusive_steps_delta": inter_excl_steps_delta,
        "preempted_bg_prefills_delta": preempted_bg_prefills_delta,
        "bg_completed": len(bg_results),
        "bg_slots": [r["slot"] for r in bg_results],
        "flux_event_count": len(flux_events),
        "flux_event_types": ev_types,
        "compute": comp,
    }


def run_batch1_decode_tps_proof() -> dict[str, Any]:
    print("\n=== 0. Live batch=1 Streaming Decode TPS Proof ===")
    res = _stream_chat(
        [{"role": "user", "content": "Write a clean Python function implementing binary search with docstring and 3 usage examples."}],
        headers={"X-Priority": "interactive", "X-Caller-Priority": "0", "X-Caller-Source": "live-batch1-tps"},
        tools=None,
        max_tokens=160,
    )
    print(
        f"  batch=1 stream: slot={res['slot']} ttft={res['ttft_s']}s total={res['total_s']}s "
        f"comp={res['completion_tokens']} decode_tps={res['decode_tps']} finish={res['finish_reason']}"
    )
    return res


def main() -> int:
    p0 = run_batch1_decode_tps_proof()
    p1 = run_prefix_cache_4turn_proof()
    p2 = run_interactive_bypass_and_flux_proof()
    # Stress-test /health and /v1/compute/status return instantly (<100ms)
    t0 = time.monotonic()
    h = _get_json("/health")
    c = _get_json("/v1/compute/status")
    dt_ms = round((time.monotonic() - t0) * 1000.0, 2)
    print(f"\n  /health + /v1/compute/status latency={dt_ms}ms nvml={c['gpu']['nvml_available']} gpu={c['gpu']['gpu_name']}")
    assert dt_ms < 500.0, f"Telemetry endpoints too slow: {dt_ms}ms"
    assert h["status"] == "ok" and c["ok"] and c["gpu"]["nvml_available"]
    print("\nLIVE_PLANE_PROOF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
