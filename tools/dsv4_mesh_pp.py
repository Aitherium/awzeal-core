#!/usr/bin/env python3
"""dsv4_mesh_pp.py — Zero-overhead 40 KiB FP16 / 80 KiB F32 Layer-Split Pipeline Parallelism
for AitherApex-552B / 284B across AitherMesh (DGX Spark + RTX 5090 + optional awnix0 RTX 5070).

Wire protocol (persistent TCP_NODELAY socket):
  Req:  struct("<4i") (slot, tok_id, pos, flags)
        + H payload (hc*n_embd*2 B if fp16 else hc*n_embd*4 B)
        + pre_prev (hc*4 B)
  Resp: struct("<i") (out_tok) when final stage (has_head=1),
        else H payload + pre_prev for multi-hop 3-node chaining.
"""
from __future__ import annotations

import argparse
import ctypes
import socket
import struct
import time
import numpy as np


def bind_dsv4_lib(lib_path: str):
    lib = ctypes.CDLL(lib_path)
    lib.q4_create_v2.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
    lib.q4_create_v2.restype = ctypes.c_void_p
    lib.dsv4_configure.argtypes = (
        [ctypes.c_void_p] + [ctypes.c_int] * 14
        + [ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
           ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_float, ctypes.c_float,
           ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    )
    lib.dsv4_set_layer_arrays.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.dsv4_set_layer_range.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.q4_load_global.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.q4_load_layer_tensor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    lib.q4_capture_graph.argtypes = [ctypes.c_void_p]
    lib.dsv4_pp_step_f32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.dsv4_pp_step_fp16.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.q4_destroy_v2.argtypes = [ctypes.c_void_p]
    return lib


def recv_exact(sock: socket.socket, n: int) -> bytes:
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        r = sock.recv_into(mv[got:])
        if r == 0:
            raise ConnectionError("peer closed socket")
        got += r
    return bytes(buf)


def run_ping_bench_server(host: str, port: int, hc_dim: int, fp16: bool) -> None:
    """Zero-model TCP_NODELAY 40 KiB / 80 KiB wire-hop latency benchmark server."""
    h_bytes = hc_dim * (2 if fp16 else 4)
    req_bytes = 16 + h_bytes + 16
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(4)
    print(f"[pp-bench-srv] listening {host}:{port} req={req_bytes}B ({'FP16 40KiB' if fp16 else 'F32 80KiB'})", flush=True)
    conn, addr = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            data = recv_exact(conn, req_bytes)
            slot, tid, pos, flags = struct.unpack_from("<4i", data, 0)
            if tid < 0:
                break
            conn.sendall(struct.pack("<i", tid + 1))
    finally:
        conn.close()
        srv.close()


def run_ping_bench_client(host: str, port: int, hc_dim: int, fp16: bool, iters: int) -> None:
    h_bytes = hc_dim * (2 if fp16 else 4)
    payload = b"\x00" * (h_bytes + 16)
    sock = socket.create_connection((host, port), timeout=10)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    lat_ms = []
    try:
        # Warmup
        for i in range(5):
            sock.sendall(struct.pack("<4i", 0, i, i, 3 if fp16 else 1) + payload)
            recv_exact(sock, 4)
        for i in range(iters):
            t0 = time.perf_counter()
            sock.sendall(struct.pack("<4i", 0, i, i, 3 if fp16 else 1) + payload)
            out_tok = struct.unpack("<i", recv_exact(sock, 4))[0]
            assert out_tok == i + 1
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        sock.sendall(struct.pack("<4i", 0, -1, 0, 0) + payload)
    finally:
        sock.close()
    lat_ms.sort()
    p50 = lat_ms[len(lat_ms) // 2]
    p95 = lat_ms[int(len(lat_ms) * 0.95)]
    print(
        f"[pp-bench-cli] {iters} hops ({'FP16 40KiB' if fp16 else 'F32 80KiB'}) to {host}:{port}: "
        f"p50={p50:.3f} ms, p95={p95:.3f} ms, min={lat_ms[0]:.3f} ms",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="AitherMesh 40 KiB / 80 KiB Layer-Split PP Transport")
    ap.add_argument("--mode", choices=["bench-server", "bench-client"], required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8139)
    ap.add_argument("--hc-dim", type=int, default=4 * 5120)
    ap.add_argument("--fp16", action="store_true")
    ap.add_argument("--iters", type=int, default=50)
    args = ap.parse_args()
    if args.mode == "bench-server":
        run_ping_bench_server(args.host, args.port, args.hc_dim, args.fp16)
    else:
        run_ping_bench_client(args.host, args.port, args.hc_dim, args.fp16, args.iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
