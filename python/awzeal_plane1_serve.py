#!/usr/bin/env python3
"""Standalone Plane-1 multi-modality inference HTTP server (#040).

Serves the Plane-1 TensorRT cartridge registry (`awzeal_plane1_registry.Plane1Registry`)
as a clean, zero-PyTorch HTTP service for `aither-awzeal-plane1.container` and GHCR
`ghcr.io/aitherium/awzeal-plane1` images.

Security & fail-closed guarantees:
- Defaults to loopback (`127.0.0.1:8098`) unless `--host` / `AWZEAL_HOST` is specified.
- Supports optional Bearer auth (`AWZEAL_API_KEY` / `--api-key`) on all `/v1/*` routes.
- Supports native TLS (`--tls-cert` / `--tls-key` or `AWZEAL_TLS_CERT` / `AWZEAL_TLS_KEY`).
- Maps `ValueError` -> HTTP 400 and `Plane1UnavailableError` -> HTTP 503 with structured JSON.
"""

from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import ssl
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

_PYTHON_DIR = Path(__file__).resolve().parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from awzeal_plane1_registry import (  # noqa: E402
    PLANE1_POST_ROUTES,
    Plane1Registry,
    Plane1UnavailableError,
)


def _make_handler(registry: Plane1Registry, api_key: str) -> type[BaseHTTPRequestHandler]:
    class Plane1Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[awzeal-plane1] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            if not api_key:
                return True
            hdr = self.headers.get("Authorization", "")
            if hdr.startswith("Bearer "):
                tok = hdr[7:].strip()
                return hmac.compare_digest(tok, api_key)
            x_key = self.headers.get("X-API-Key", "").strip()
            if x_key:
                return hmac.compare_digest(x_key, api_key)
            return False

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in ("/health", "/healthz"):
                st = registry.status()
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "service": "awzeal-plane1",
                        "plane": st.get("plane"),
                        "sm_tag": st.get("sm_tag"),
                        "trt_version": st.get("trt_version"),
                        "cartridge_count": st.get("cartridge_count", 0),
                        "plan_present_count": st.get("plan_present_count", 0),
                    },
                )
                return
            if not self._authorized():
                self._send_json(401, {"error": {"message": "unauthorized", "type": "auth_error"}})
                return
            if path == "/v1/plane1/status":
                self._send_json(200, registry.status())
                return
            self._send_json(404, {"error": {"message": f"unknown route: {path}", "type": "not_found"}})

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if not self._authorized():
                self._send_json(401, {"error": {"message": "unauthorized", "type": "auth_error"}})
                return
            if path not in PLANE1_POST_ROUTES:
                self._send_json(404, {"error": {"message": f"unknown route: {path}", "type": "not_found"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                self._send_json(400, {"error": {"message": "invalid Content-Length", "type": "bad_request"}})
                return
            if length > 64 * 1024 * 1024:
                self._send_json(413, {"error": {"message": "payload too large", "type": "payload_too_large"}})
                return
            raw_body = self.rfile.read(length) if length > 0 else b"{}"
            try:
                req = json.loads(raw_body.decode("utf-8")) if raw_body.strip() else {}
                if not isinstance(req, dict):
                    raise ValueError("JSON body must be an object")
            except Exception as exc:
                self._send_json(400, {"error": {"message": f"invalid JSON: {exc}", "type": "bad_request"}})
                return
            try:
                result = registry.handle_post(path, req)
                self._send_json(200, result)
            except ValueError as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "bad_request"}})
            except Plane1UnavailableError as exc:
                self._send_json(503, {"error": {"message": str(exc), "type": "service_unavailable"}})
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc), "type": "internal_error"}})

    return Plane1Handler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8098,
    *,
    registry: Plane1Registry | None = None,
    api_key: str = "",
    tls_cert: str | None = None,
    tls_key: str | None = None,
) -> ThreadingHTTPServer:
    reg = registry if registry is not None else Plane1Registry()
    srv = ThreadingHTTPServer((host, port), _make_handler(reg, api_key))
    if tls_cert and tls_key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.minimum_version = ssl.TLSVersion.TLSv1_2
        ctx.load_cert_chain(certfile=tls_cert, keyfile=tls_key)
        srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
    return srv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="awzeal Plane-1 media/voice inference server")
    ap.add_argument("--host", default=os.environ.get("AWZEAL_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("AWZEAL_PORT", "8098")))
    ap.add_argument("--idle-unload-s", type=float, default=float(os.environ.get("AWZEAL_IDLE_UNLOAD_S", "60")))
    ap.add_argument("--allow-selftest", action="store_true", default=False)
    ap.add_argument("--api-key", default=os.environ.get("AWZEAL_API_KEY", ""))
    ap.add_argument("--tls-cert", default=os.environ.get("AWZEAL_TLS_CERT", ""))
    ap.add_argument("--tls-key", default=os.environ.get("AWZEAL_TLS_KEY", ""))
    ap.add_argument("--smoke-test", action="store_true", help="Verify startup wiring and exit 0")
    args = ap.parse_args(argv)

    reg = Plane1Registry(
        idle_unload_s=args.idle_unload_s,
        allow_selftest=True if args.allow_selftest else None,
    )
    if args.smoke_test:
        print(json.dumps({"ok": True, "smoke_test": "plane1", "status": reg.status()}))
        return 0

    srv = create_server(
        args.host,
        args.port,
        registry=reg,
        api_key=args.api_key,
        tls_cert=args.tls_cert or None,
        tls_key=args.tls_key or None,
    )

    def _shutdown(_signum: int, _frame: Any) -> None:
        reg.close_all()
        srv.shutdown()

    signal.signal(signal.SIGTERM, _shutdown)
    signal.signal(signal.SIGINT, _shutdown)
    try:
        srv.serve_forever()
    finally:
        reg.close_all()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
