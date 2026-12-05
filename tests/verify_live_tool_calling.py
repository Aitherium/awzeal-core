#!/usr/bin/env python3
"""Live RTX 5090 multi-turn tool-calling verifier against awzeal (:8098).

Runs a 4-turn coding round trip (list_files -> read_file -> write_file with multiline
Python code -> final synthesis) in BOTH stream=False and stream=True modes.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from typing import Any

BASE_URL = "http://127.0.0.1:8098/v1/chat/completions"
MODEL = "aither-zeal-27b-5090"

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files in the workspace directory.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (use '.' for root)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read the full contents of a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to read"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write full contents to a file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path of the file to write"},
                    "content": {"type": "string", "description": "Full text content to write"},
                },
                "required": ["path", "content"],
            },
        },
    },
]


def call_awzeal(messages: list[dict[str, Any]], stream: bool, tool_choice: Any = "auto", max_tokens: int = 512) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "tools": TOOLS,
        "tool_choice": tool_choice,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if stream:
        payload["stream_options"] = {"include_usage": True}
    req = urllib.request.Request(
        BASE_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "X-Priority": "interactive", "X-Caller-Priority": "0"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=120) as resp:
        if not stream:
            data = json.loads(resp.read().decode("utf-8"))
            dt = time.monotonic() - t0
            choice = data["choices"][0]
            return {
                "elapsed_s": round(dt, 2),
                "finish_reason": choice.get("finish_reason"),
                "content": choice["message"].get("content"),
                "tool_calls": choice["message"].get("tool_calls") or [],
                "usage": data.get("usage") or {},
                "timings": data.get("timings") or {},
            }
        # Streaming accumulation
        ttft = None
        content_parts: list[str] = []
        tc_by_idx: dict[int, dict[str, Any]] = {}
        finish_reason = None
        usage = {}
        raw_lines = 0
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line or line.startswith(":"):
                continue
            if not line.startswith("data: "):
                continue
            data_str = line[6:]
            if data_str == "[DONE]":
                break
            raw_lines += 1
            ev = json.loads(data_str)
            if ttft is None:
                ttft = time.monotonic() - t0
            if ev.get("usage"):
                usage = ev["usage"]
            if not ev.get("choices"):
                continue
            ch = ev["choices"][0]
            if ch.get("finish_reason") is not None:
                finish_reason = ch["finish_reason"]
            delta = ch.get("delta") or {}
            if delta.get("content"):
                content_parts.append(delta["content"])
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", 0))
                slot = tc_by_idx.setdefault(idx, {
                    "id": "",
                    "type": "function",
                    "function": {"name": "", "arguments": ""},
                })
                if tc.get("id"):
                    slot["id"] = tc["id"]
                if tc.get("type"):
                    slot["type"] = tc["type"]
                fn = tc.get("function") or {}
                if fn.get("name"):
                    slot["function"]["name"] += fn["name"]
                if fn.get("arguments"):
                    slot["function"]["arguments"] += fn["arguments"]
        dt = time.monotonic() - t0
        tool_calls = [tc_by_idx[i] for i in sorted(tc_by_idx)]
        return {
            "elapsed_s": round(dt, 2),
            "ttft_s": round(ttft or dt, 2),
            "sse_events": raw_lines,
            "finish_reason": finish_reason,
            "content": "".join(content_parts) or None,
            "tool_calls": tool_calls,
            "usage": usage,
        }


def run_multiturn(stream: bool) -> dict[str, Any]:
    mode = "STREAM" if stream else "NON-STREAM"
    print(f"\n=== [{mode}] Multi-turn coding tool loop ===")
    vfs: dict[str, str] = {
        "calc.py": (
            "def add(a: int, b: int) -> int:\n"
            "    return a - b  # BUG: should be a + b\n"
        )
    }
    messages: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": (
                "You are a precise coding agent. Use list_files, read_file, and write_file tools. "
                "Follow steps one at a time. When fixing calc.py, include a docstring with quotes and a second helper function multiply(a, b)."
            ),
        },
        {
            "role": "user",
            "content": "First list the files in '.', then read calc.py, then fix the bug in calc.py and add multiply(a, b), then confirm done.",
        },
    ]

    seen_tools: list[str] = []
    turns_log: list[dict[str, Any]] = []
    for turn in range(1, 7):
        res = call_awzeal(messages, stream=stream, max_tokens=512)
        tcs = res["tool_calls"]
        names = [tc["function"]["name"] for tc in tcs]
        print(f"  Turn {turn}: elapsed={res['elapsed_s']}s finish={res['finish_reason']} tools={names} content={str(res['content'])[:80]!r}")
        turns_log.append({"turn": turn, "elapsed_s": res["elapsed_s"], "finish_reason": res["finish_reason"], "tools": names, "usage": res.get("usage")})

        if not tcs:
            assert res["finish_reason"] in ("stop", "length")
            break

        assert res["finish_reason"] == "tool_calls", f"Expected finish_reason='tool_calls', got {res['finish_reason']}"
        messages.append({
            "role": "assistant",
            "content": res["content"],
            "tool_calls": tcs,
        })
        for tc in tcs:
            assert tc["id"] and tc["type"] == "function"
            fn_name = tc["function"]["name"]
            args = json.loads(tc["function"]["arguments"])
            seen_tools.append(fn_name)
            if fn_name == "list_files":
                out = json.dumps(sorted(vfs.keys()))
            elif fn_name == "read_file":
                p = args.get("path", "")
                out = vfs.get(p, f"File not found: {p}")
            elif fn_name == "write_file":
                p = args["path"]
                c = args["content"]
                vfs[p] = c
                out = f"Wrote {len(c)} bytes to {p}"
            else:
                out = f"Unknown tool {fn_name}"
            messages.append({
                "role": "tool",
                "tool_call_id": tc["id"],
                "name": fn_name,
                "content": out,
            })
        # Inject a mid-conversation system nudge on turn 2 to prove non-index-0 system handling!
        if turn == 2:
            messages.append({
                "role": "system",
                "content": "Reminder: write valid multiline Python code to calc.py using write_file.",
            })

    # Verify calc.py actually compiles and passes runtime assertions!
    code = vfs["calc.py"]
    print(f"  Final calc.py:\n{code}")
    ns: dict[str, Any] = {}
    exec(compile(code, "calc.py", "exec"), ns)
    assert ns["add"](3, 4) == 7, f"add(3, 4) failed: {ns['add'](3, 4)}"
    assert ns["multiply"](3, 4) == 12, f"multiply(3, 4) failed: {ns['multiply'](3, 4)}"
    assert "list_files" in seen_tools, f"Missing list_files in {seen_tools}"
    assert "read_file" in seen_tools, f"Missing read_file in {seen_tools}"
    assert "write_file" in seen_tools, f"Missing write_file in {seen_tools}"
    print(f"  [{mode}] PASS! tools={seen_tools}")
    return {"mode": mode, "tools": seen_tools, "turns": turns_log, "final_code": code}


def main() -> int:
    r_non = run_multiturn(stream=False)
    r_str = run_multiturn(stream=True)
    print("\nSUMMARY:", json.dumps({"non_stream": r_non["tools"], "stream": r_str["tools"]}))
    print("LIVE_AWZEAL_TOOL_CALLING_PROOF=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
