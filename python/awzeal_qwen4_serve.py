#!/usr/bin/env python3
"""
awzeal_qwen4_serve.py — OpenAI-compatible loopback HTTP server for Qwen4-35B-A3B on awzeal.

Serves Qwen4-35B-A3B-PTQ1_0-MoTE.gguf (type 143 ternary MoE + CUDA Graph) or Q4_K_M.gguf
directly via pure-CUDA libawzeal_qwen4_gguf.so with zero PyTorch / llama.cpp runtime deps.

Endpoints (default 127.0.0.1:8126):
  GET  /health               -> engine telemetry (model, VRAM, CUDA graph, exp_type)
  GET  /v1/models            -> OpenAI models list
  POST /v1/chat/completions  -> streaming SSE & non-streaming JSON + tok/s timings
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from awzeal_qwen4_engine import AwzealQwen4Engine, format_qwen4_messages


_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>", re.IGNORECASE)


def _extract_reasoning_and_tool_calls(text: str, parse_tools: bool) -> tuple[str, str, list[dict[str, Any]]]:
    """Split optional <think> reasoning and (when OpenAI tools=[] was sent) <tool_call> blocks."""
    reasoning_parts: list[str] = []
    cleaned = text
    if parse_tools:
        def _keep_think(m: re.Match) -> str:
            part = m.group(1).strip()
            if part:
                reasoning_parts.append(part)
            return ""
        cleaned = _THINK_BLOCK_RE.sub(_keep_think, cleaned)
        if "<think>" in cleaned and "</think>" not in cleaned:
            idx = cleaned.find("<think>")
            part = cleaned[idx + len("<think>"):].strip()
            if part:
                reasoning_parts.append(part)
            cleaned = cleaned[:idx]
        tool_calls: list[dict[str, Any]] = []
        def _keep_tc(m: re.Match) -> str:
            raw = m.group(1).strip()
            try:
                obj = json.loads(raw)
                if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                    args_val = obj.get("arguments", {})
                    args_str = args_val if isinstance(args_val, str) else json.dumps(args_val, ensure_ascii=False)
                    tool_calls.append(
                        {
                            "id": f"call_{uuid.uuid4().hex[:12]}",
                            "type": "function",
                            "function": {"name": obj["name"], "arguments": args_str},
                        }
                    )
                    return ""
            except Exception:
                pass
            return m.group(0)
        cleaned = _TOOL_CALL_RE.sub(_keep_tc, cleaned).strip()
        return cleaned, "\n\n".join(reasoning_parts).strip(), tool_calls
    return text, "", []


class _ServerState:
    def __init__(
        self,
        engine: Optional[AwzealQwen4Engine],
        model_id: str,
        gguf_path: str,
        dry_run: bool = False,
        extra_aliases: Optional[list[str]] = None,
        max_ctx: int = 4096,
    ) -> None:
        self.engine = engine
        self.model_id = model_id
        self.extra_aliases = [a.strip() for a in (extra_aliases or []) if a.strip() and a.strip() != model_id]
        self.gguf_path = gguf_path
        self.dry_run = dry_run
        self.max_ctx = getattr(engine, "max_ctx", max_ctx) if engine is not None else max_ctx
        self.lock = threading.Lock()
        self.busy = False
        self.started_at = time.time()
        self.requests_served = 0


def _make_handler(state: _ServerState):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[awzeal-qwen4-serve] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: dict) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            if path in ("/health", "/healthz"):
                eng = state.engine
                self._send_json(
                    200,
                    {
                        "status": "ok" if (eng is not None or state.dry_run) else "loading",
                        "dry_run": state.dry_run,
                        "model": state.model_id,
                        "gguf": os.path.basename(state.gguf_path),
                        "exp_type": getattr(eng, "exp_type", None),
                        "gpu_exp_layers": getattr(eng, "gpu_exp_layers", 0),
                        "gpu_weights_gib": round(getattr(eng, "gpu_bytes", 0) / 1024**3, 3),
                        "ple_ram_gib": round(len(getattr(eng, "_ple_buf", b"") or b"") / 1024**3, 3),
                        "ple_vram_bytes": 0,
                        "cuda_graph": getattr(eng, "graph_captured", False),
                        "max_ctx": getattr(eng, "max_ctx", 0),
                        "hadamard_block": (eng.meta.get("prism.hadamard.block_size") if eng else None),
                        "quant_policy": (eng.meta.get("awzeal.quant.policy") if eng else None),
                        "requests_served": state.requests_served,
                        "uptime_s": round(time.time() - state.started_at, 1),
                    },
                )
                return
            if path in ("/v1/models", "/models"):
                ids = [state.model_id, *state.extra_aliases]
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": mid,
                                "object": "model",
                                "created": int(state.started_at),
                                "owned_by": "aitherium-awzeal",
                            }
                            for mid in ids
                        ],
                    },
                )
                return
            if path == "/slots":
                self._send_json(
                    200,
                    [
                        {
                            "id": 0,
                            "is_processing": bool(state.busy),
                            "n_ctx": int(state.max_ctx),
                        }
                    ],
                )
                return
            if path == "/props":
                self._send_json(
                    200,
                    {
                        "model_alias": state.model_id,
                        "total_slots": 1,
                        "default_generation_settings": {
                            "n_ctx": int(state.max_ctx),
                        },
                    },
                )
                return
            self._send_json(404, {"error": f"Unknown path: {path}"})

        def do_POST(self) -> None:
            path = self.path.split("?", 1)[0]
            if path not in ("/v1/chat/completions", "/chat/completions"):
                self._send_json(404, {"error": f"Unknown path: {path}"})
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw_body.decode("utf-8"))
            except Exception as exc:
                self._send_json(400, {"error": f"Invalid JSON: {exc}"})
                return

            messages = body.get("messages") or []
            if not isinstance(messages, list) or not messages:
                self._send_json(400, {"error": "messages list is required"})
                return

            max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 512)
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 1.0))
            stream = bool(body.get("stream", False))
            stop_raw = body.get("stop")
            stop = [stop_raw] if isinstance(stop_raw, str) else (list(stop_raw) if isinstance(stop_raw, list) else None)
            ctk = body.get("chat_template_kwargs") or {}
            enable_thinking = bool(ctk.get("enable_thinking", False))
            tools = body.get("tools") if isinstance(body.get("tools"), list) else None
            prompt_text = format_qwen4_messages(messages, enable_thinking=enable_thinking, tools=tools)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())

            if state.dry_run or state.engine is None:
                self._send_json(503, {"error": "Engine running in dry-check mode without loaded GGUF"})
                return

            if not stream:
                with state.lock:
                    state.busy = True
                    try:
                        stats = {}
                        for kind, payload in state.engine.generate_stream(
                            prompt_text,
                            max_new_tokens=max_tokens,
                            temperature=temperature,
                            top_p=top_p,
                            stop=stop,
                        ):
                            if kind == "done":
                                stats = payload
                        state.requests_served += 1
                    finally:
                        state.busy = False
                raw_text = stats.get("text", "")
                cleaned, reasoning, parsed_calls = _extract_reasoning_and_tool_calls(raw_text, bool(tools))
                msg_obj: dict[str, Any] = {"role": "assistant", "content": cleaned}
                if reasoning:
                    msg_obj["reasoning_content"] = reasoning
                finish_reason = stats.get("finish_reason", "stop")
                if parsed_calls:
                    msg_obj["tool_calls"] = parsed_calls
                    finish_reason = "tool_calls"
                self._send_json(
                    200,
                    {
                        "id": cid,
                        "object": "chat.completion",
                        "created": created,
                        "model": state.model_id,
                        "choices": [
                            {
                                "index": 0,
                                "message": msg_obj,
                                "finish_reason": finish_reason,
                            }
                        ],
                        "usage": {
                            "prompt_tokens": stats.get("prompt_tokens", 0),
                            "completion_tokens": stats.get("completion_tokens", 0),
                            "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                        },
                        "timings": {
                            "prompt_ms": stats.get("prefill_ms", 0.0),
                            "predicted_ms": stats.get("decode_ms", 0.0),
                            "predicted_per_second": stats.get("decode_tps", 0.0),
                        },
                    },
                )
                return

            # SSE streaming response
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            with state.lock:
                state.busy = True
                stats = {}
                client_gone = False
                full_streamed: list[str] = []
                try:
                    for kind, payload in state.engine.generate_stream(
                        prompt_text,
                        max_new_tokens=max_tokens,
                        temperature=temperature,
                        top_p=top_p,
                        stop=stop,
                    ):
                        if kind == "delta":
                            full_streamed.append(payload)
                            chunk = {
                                "id": cid,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": state.model_id,
                                "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                            }
                            try:
                                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                                self.wfile.flush()
                            except (BrokenPipeError, ConnectionResetError, OSError):
                                client_gone = True
                                break
                        elif kind == "done":
                            stats = payload
                    state.requests_served += 1
                finally:
                    state.busy = False

            if client_gone:
                return

            finish_reason = stats.get("finish_reason", "stop")
            if tools:
                raw_text = "".join(full_streamed) or stats.get("text", "")
                _cleaned, _reasoning, parsed_calls = _extract_reasoning_and_tool_calls(raw_text, True)
                if parsed_calls:
                    finish_reason = "tool_calls"
                    for idx, tc in enumerate(parsed_calls):
                        tc_delta = dict(tc, index=idx)
                        t_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": state.model_id,
                            "choices": [{"index": 0, "delta": {"tool_calls": [tc_delta]}, "finish_reason": None}],
                        }
                        try:
                            self.wfile.write(f"data: {json.dumps(t_chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        except (BrokenPipeError, ConnectionResetError, OSError):
                            return

            final_chunk = {
                "id": cid,
                "object": "chat.completion.chunk",
                "created": created,
                "model": state.model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": stats.get("prompt_tokens", 0),
                    "completion_tokens": stats.get("completion_tokens", 0),
                    "total_tokens": stats.get("prompt_tokens", 0) + stats.get("completion_tokens", 0),
                },
                "timings": {
                    "prompt_ms": stats.get("prefill_ms", 0.0),
                    "predicted_ms": stats.get("decode_ms", 0.0),
                    "predicted_per_second": stats.get("decode_tps", 0.0),
                },
            }
            try:
                self.wfile.write(f"data: {json.dumps(final_chunk)}\n\ndata: [DONE]\n\n".encode("utf-8"))
                self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="awzeal Qwen4-35B-A3B OpenAI-compatible HTTP server")
    ap.add_argument("--gguf", default="/models/Qwen4-35B-A3B-PTQ1_0-MoTE.gguf")
    ap.add_argument("--lib", default="/opt/awzeal/out-bonsai/libawzeal_qwen4_gguf.so")
    ap.add_argument("--model-id", default="aitherzeal-35b")
    ap.add_argument("--extra-aliases", default="", help="Comma-separated extra model aliases advertised on /v1/models")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8126)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--gpu-exp-layers", type=int, default=-1)
    ap.add_argument("--no-ple-ram", action="store_true", help="Keep PLE mmap-backed instead of preloading into DDR5 RAM")
    ap.add_argument("--dry-check", action="store_true", help="Bind server without loading GGUF to verify HTTP contract")
    args = ap.parse_args()

    engine = None
    if not args.dry_check:
        engine = AwzealQwen4Engine(
            args.gguf,
            lib_path=args.lib,
            max_ctx=args.max_ctx,
            gpu_exp_layers=args.gpu_exp_layers,
            ple_in_ram=(not args.no_ple_ram),
        )

    extra_aliases = [s.strip() for s in args.extra_aliases.split(",") if s.strip()]
    state = _ServerState(
        engine=engine,
        model_id=args.model_id,
        gguf_path=args.gguf,
        dry_run=args.dry_check,
        extra_aliases=extra_aliases,
        max_ctx=args.max_ctx,
    )
    srv = ThreadingHTTPServer((args.host, args.port), _make_handler(state))
    print(
        f"[awzeal-qwen4-serve] Listening on http://{args.host}:{args.port} "
        f"(model={args.model_id}, dry_check={args.dry_check})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
