#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-or-later OR LicenseRef-Aitherium-Commercial
# Copyright 2026 Aitherium
"""Reproducible batch=1 decode benchmark against an awzeal OpenAI-compatible server.

Measures one isolated stream at a time and refuses to report a run as batch=1 unless
the server's /health reports zero other active slots immediately before AND after it.

    python3 tools/bench_b1_http.py --base http://127.0.0.1:8126 --model aitherzeal-35b \
        --trials 3 --max-tokens 256 --out bench_b1.json

Decode tok/s = (completion_tokens - 1) / (t_last_token - t_first_token): prefill/TTFT is
excluded and reported separately. Raw per-trial records (timestamps, health snapshots)
are written to --out so every published number traces to a log.
"""
from __future__ import annotations

import argparse
import json
import platform
import shutil
import subprocess
import time
import urllib.request

PROMPTS = [
    "Explain, in about two hundred words, how a CPU cache hierarchy reduces memory latency.",
    "Write a short Python function that returns the n-th Fibonacci number iteratively, then explain it.",
    "Describe the water cycle for a ten-year-old, step by step.",
]


def get_json(url: str, timeout: float = 30.0, retries: int = 5) -> dict:
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as r:
                return json.loads(r.read().decode())
        except Exception:
            if i == retries - 1:
                raise
            time.sleep(3.0)
    return {}


def gpu_snapshot() -> list[dict] | None:
    """Local nvidia-smi view of whole-GPU load (other processes share the GPU)."""
    if not shutil.which("nvidia-smi"):
        return None
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total",
                              "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return None
    rows = []
    for ln in out.strip().splitlines():
        n, u, mu, mt = [x.strip() for x in ln.split(",")]
        rows.append({"name": n, "util_pct": int(u), "mem_used_mib": int(mu), "mem_total_mib": int(mt)})
    return rows


def active(h: dict) -> int:
    for k in ("active_slots", "slots_active", "busy_slots"):
        if k in h:
            return int(h[k])
    return -1


def one_trial(base: str, model: str, prompt: str, max_tokens: int) -> dict:
    body = json.dumps({
        "model": model, "stream": True, "temperature": 0, "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": prompt}],
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode()
    req = urllib.request.Request(f"{base}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    stamps, usage, text, timings = [], None, [], None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            if ev.get("timings"):
                timings = ev["timings"]
            for ch in ev.get("choices") or []:
                d = ch.get("delta") or {}
                piece = (d.get("content") or "") + (d.get("reasoning_content") or "")
                if piece:
                    stamps.append(time.perf_counter() - t0)
                    text.append(piece)
    n = int(usage["completion_tokens"]) if usage else len(stamps)
    ttft = stamps[0] if stamps else None
    span = (stamps[-1] - stamps[0]) if len(stamps) > 1 else None
    return {
        "prompt": prompt, "completion_tokens": n, "stream_events": len(stamps),
        "ttft_s": ttft, "decode_span_s": span,
        "decode_tok_s": ((n - 1) / span) if span else None,
        "usage": usage, "server_timings": timings, "text_head": "".join(text)[:200],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8126")
    ap.add_argument("--model", default="aitherzeal-35b")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--wait-idle-s", type=float, default=600.0)
    ap.add_argument("--out", default="bench_b1.json")
    ap.add_argument("--gpu-snapshot", action="store_true", help="record local nvidia-smi load before each trial (server on this host)")
    ap.add_argument("--base-label", default=None, help="what to record instead of --base (e.g. hide a LAN address)")
    ap.add_argument("--box", default="unspecified", help="label for the machine, e.g. rtx5090-sm120")
    a = ap.parse_args()
    rec = {"base": a.base_label or a.base, "model": a.model, "box": a.box,
           "machine": platform.machine(), "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "trials": []}
    for i in range(a.trials):
        deadline = time.time() + a.wait_idle_s
        while True:
            h0 = get_json(f"{a.base}/health")
            if active(h0) == 0 or time.time() > deadline:
                break
            time.sleep(2.0)
        g0 = gpu_snapshot() if a.gpu_snapshot else None
        t = one_trial(a.base, a.model, PROMPTS[i % len(PROMPTS)], a.max_tokens)
        t["gpu_before"] = g0
        h1 = get_json(f"{a.base}/health")
        t["health_before"], t["health_after"] = h0, h1
        t["isolated_batch1"] = active(h0) == 0 and active(h1) == 0
        rec["trials"].append(t)
        print(f"trial {i}: isolated={t['isolated_batch1']} n={t['completion_tokens']} "
              f"ttft={t['ttft_s']:.3f}s decode={t['decode_tok_s']:.2f} tok/s", flush=True)
    iso = [t["decode_tok_s"] for t in rec["trials"] if t["isolated_batch1"] and t["decode_tok_s"]]
    rec["isolated_batch1_decode_tok_s"] = iso
    rec["isolated_batch1_median"] = sorted(iso)[len(iso) // 2] if iso else None
    rec["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    with open(a.out, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps({"isolated_batch1_decode_tok_s": iso, "median": rec["isolated_batch1_median"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
