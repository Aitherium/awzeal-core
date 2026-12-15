#!/usr/bin/env python3
"""awzeal_embed_serve -- standalone pure-CUDA aither-code-embed / aither-omni-embed server.

Drop-in replacement for the llama.cpp `llama-server --embedding` instance (:8229)
on hosts that do not run the full awzeal_serve.py chat engine (e.g. DGX Spark GB10 sm_121).
Wraps libawzeal_embed.so through OmniEmbedEngine (zero PyTorch, zero llama.cpp).

Routes (llama-server compatible):
  GET  /health                       -> {"status": "ok"}
  GET  /v1/models, /models           -> OpenAI model list
  POST /v1/embeddings, /embeddings   -> OpenAI embeddings ({"input": str | [str]})
  POST /embedding                    -> llama.cpp native ({"content": str | [str]})
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from awzeal_embed_engine import EMBED_COMPAT_ALIASES, OmniEmbedEngine  # noqa: E402

MAX_INPUTS = 256
MAX_BODY = 16 * 1024 * 1024


def _texts(v) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, list) and all(isinstance(t, str) for t in v):
        return list(v)
    raise ValueError("input must be a string or a list of strings")


def make_handler(eng: OmniEmbedEngine, alias: str, aliases: list[str], started: float):
    gate = threading.Semaphore(1)

    class Handler(BaseHTTPRequestHandler):
        server_version = "awzeal-embed/1.0"
        timeout = 30.0

        def log_message(self, fmt, *args):  # quiet; one line per request on stderr is enough
            sys.stderr.write("[awzeal-embed] %s %s\n" % (self.address_string(), fmt % args))

        def _json(self, code: int, obj) -> None:
            body = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            p = self.path.split("?", 1)[0]
            if p in ("/health", "/v1/health"):
                st = eng.status()
                code = 200 if st.get("ready") else 503
                return self._json(code, {"status": "ok" if code == 200 else "loading", "engine": "awzeal-embed-cuda",
                                         "model": alias, "uptime_s": round(time.time() - started, 1), "embed": st})
            if p in ("/v1/models", "/models"):
                now = int(started)
                return self._json(200, {"object": "list", "data": [
                    {"id": a, "object": "model", "created": now, "owned_by": "awzeal",
                     "meta": {"n_embd": eng.status().get("full_dim")}} for a in aliases]})
            return self._json(404, {"error": {"message": f"unknown route {p}", "type": "not_found"}})

        def do_POST(self):
            p = self.path.split("?", 1)[0]
            if p not in ("/v1/embeddings", "/embeddings", "/embedding"):
                return self._json(404, {"error": {"message": f"unknown route {p}", "type": "not_found"}})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if n <= 0 or n > MAX_BODY:
                    raise ValueError("missing or oversized body")
                req = json.loads(self.rfile.read(n))
                if not isinstance(req, dict):
                    raise ValueError("body must be a JSON object")
                model = req.get("model")
                if model and model not in aliases:
                    return self._json(400, {"error": {"message": f"unsupported model {model!r}; expected {aliases}",
                                                      "type": "invalid_request_error"}})
                native = p == "/embedding"
                texts = _texts(req.get("content") if native and "content" in req else req.get("input"))
                if not texts or len(texts) > MAX_INPUTS:
                    raise ValueError(f"need 1..{MAX_INPUTS} inputs")
                dims = req.get("dimensions")
            except (ValueError, json.JSONDecodeError) as exc:
                return self._json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            with gate:
                try:
                    out = eng.embed_texts(texts, dimensions=int(dims) if dims else None)
                except Exception as exc:  # GPU/engine failure -> 500, never a hang
                    return self._json(500, {"error": {"message": str(exc), "type": "server_error"}})
            if native:
                return self._json(200, [{"index": d["index"], "embedding": [d["embedding"]]} for d in out["data"]])
            out["model"] = model or alias
            return self._json(200, out)

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="Qwen3 0.6B embed Q8_0 GGUF")
    ap.add_argument("--lib", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "libawzeal_embed.so"))
    ap.add_argument("--alias", default="aither-code-embed")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8229)
    a = ap.parse_args()

    aliases = [a.alias] + [x for x in EMBED_COMPAT_ALIASES if x != a.alias]
    eng = OmniEmbedEngine(lib_path=a.lib)
    t0 = time.monotonic()
    info = eng.load_model(a.model, q8_resident=1)
    print(f"[awzeal-embed] loaded {a.model} in {(time.monotonic() - t0) * 1000:.0f} ms: {json.dumps(info)}", flush=True)
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(eng, a.alias, aliases, time.time()))
    srv.daemon_threads = True
    print(f"[awzeal-embed] READY http://{a.host}:{a.port} aliases={aliases}", flush=True)
    try:
        srv.serve_forever()
    finally:
        eng_free = getattr(eng, "_lib", None)
        if eng_free is not None:
            eng_free.awzeal_embed_free()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
