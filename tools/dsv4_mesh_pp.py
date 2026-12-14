#!/usr/bin/env python3
"""dsv4_mesh_pp.py — Zero-overhead 80 KiB F32 (default) / 40 KiB FP16 (--fp16 opt-in)
Layer-Split Pipeline Parallelism for AitherApex-552B / 284B across AitherMesh & 2×80GB hosts.

Wire protocol (persistent TCP_NODELAY socket):
  Req:  struct("<4i") (slot, tok_id, pos, flags)
          flags & 1: compute_logits
          flags & 2: fp16_mode (40 KiB FP16 H payload vs default 80 KiB F32 H payload)
        + H payload (hc*n_embd*2 B if fp16 else hc*n_embd*4 B)
        + pre_prev (hc*4 B)
  Resp: struct("<i") (out_tok) when worker has_head=1,
        else H payload + pre_prev for multi-hop 3-node chaining.

Supports comma-separated multi-GGUF shards (--gguf stage0.gguf,stage1.gguf) in load_pp_stage()
and GgufBpeTokenizer so balanced 20+20 splits work out of the box on 2× H100 / 2× A100-80GB.
"""
from __future__ import annotations

import argparse
import ctypes
import os
import socket
import struct
import time
import urllib.request
import numpy as np


class _HttpRangeReader:
    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        # Buffer the first 24 MiB in ONE request so parse_gguf() does zero per-field HTTP hops
        req = urllib.request.Request(self.url, headers={"Range": "bytes=0-25165823"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self._hdr = r.read()

    def seek(self, off: int, whence: int = 0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        else:
            raise ValueError("unsupported whence")

    def tell(self) -> int:
        return self.pos

    def read(self, n: int) -> bytes:
        if n <= 0:
            return b""
        if self.pos + n <= len(self._hdr):
            data = self._hdr[self.pos : self.pos + n]
            self.pos += len(data)
            return data
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
        with urllib.request.urlopen(req, timeout=60) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def pread(self, n: int, off: int) -> bytes:
        if n <= 0:
            return b""
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={off}-{off + n - 1}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            return r.read()

    def __enter__(self): return self
    def __exit__(self, *a): pass


def _open_gguf_src(path: str):
    if path.startswith("http://") or path.startswith("https://"):
        return _HttpRangeReader(path)
    return open(path, "rb")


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
    lib.dsv4_configure_engram.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_int,
    ]
    lib.dsv4_configure_engram.restype = ctypes.c_int
    lib.q4_load_global.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.q4_load_layer_tensor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
    lib.q4_capture_graph.argtypes = [ctypes.c_void_p]
    lib.dsv4_pp_step_f32.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    lib.dsv4_pp_step_fp16.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int]
    if hasattr(lib, "dsv4_configure_v41_sparse"):
        lib.dsv4_configure_v41_sparse.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ]
        lib.dsv4_configure_v41_sparse.restype = None
    if hasattr(lib, "q4_slot_reset"):
        lib.q4_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.q4_slot_reset.restype = None
    lib.q4_destroy_v2.argtypes = [ctypes.c_void_p]
    return lib


def _reset_slot(lib, h, slot: int) -> None:
    fn = getattr(lib, "q4_slot_reset", None)
    if fn is not None:
        fn(h, slot)


def split_gguf_paths(gguf_spec: str) -> list[str]:
    paths = [p.strip() for p in gguf_spec.split(",") if p.strip()]
    if not paths:
        raise ValueError("gguf path specification is empty")
    return paths


def parse_gguf(path: str):
    with _open_gguf_src(path) as f:
        magic, ver, n_tensors, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def read_val(t):
            if t == 0: return struct.unpack("<B", f.read(1))[0]
            if t == 1: return struct.unpack("<b", f.read(1))[0]
            if t == 2: return struct.unpack("<H", f.read(2))[0]
            if t == 3: return struct.unpack("<h", f.read(2))[0]
            if t == 4: return struct.unpack("<I", f.read(4))[0]
            if t == 5: return struct.unpack("<i", f.read(4))[0]
            if t == 6: return struct.unpack("<f", f.read(4))[0]
            if t == 7: return struct.unpack("<?", f.read(1))[0]
            if t == 8: return read_str()
            if t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in (4, 5, 6):
                    fmt = {4: "I", 5: "i", 6: "f"}[et]
                    return list(struct.unpack(f"<{cnt}{fmt}", f.read(cnt * 4)))
                return [read_val(et) for _ in range(cnt)]
            if t == 10: return struct.unpack("<Q", f.read(8))[0]
            if t == 11: return struct.unpack("<q", f.read(8))[0]
            if t == 12: return struct.unpack("<d", f.read(8))[0]

        kvs = {}
        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if k.startswith("tokenizer."):
                if vt == 8:
                    f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                elif vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in (4, 5, 6):
                        f.seek(cnt * 4, 1)
                    elif et == 8:
                        for _ in range(cnt):
                            f.seek(struct.unpack("<Q", f.read(8))[0], 1)
                    else:
                        for _ in range(cnt):
                            read_val(et)
                else:
                    read_val(vt)
            else:
                kvs[k] = read_val(vt)

        tensors = {}
        for _ in range(n_tensors):
            name = read_str()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = [struct.unpack("<Q", f.read(8))[0] for _ in range(nd)]
            tt, off = struct.unpack("<IQ", f.read(12))
            tensors[name] = (dims, tt, off)
        data_start = (f.tell() + 31) & ~31
    return kvs, tensors, data_start


def parse_gguf_sources(gguf_spec: str) -> tuple[list[str], dict, dict[str, tuple[int, list[int], int, int]], list[int]]:
    """Parse one or more comma-separated GGUF shards into a unified KV + tensor map.

    Earlier shards win on duplicate KVs or tensor names; missing keys/tensors are
    merged from subsequent shards so e.g. `--gguf stage0.gguf,stage1.gguf` exposes
    all layers [0..39] plus token_embd/output_norm/output transparently.
    """
    paths = split_gguf_paths(gguf_spec)
    merged_kvs: dict = {}
    tensor_sources: dict[str, tuple[int, list[int], int, int]] = {}
    data_starts: list[int] = []
    for src_idx, path in enumerate(paths):
        kvs, tensors, data_start = parse_gguf(path)
        for k, v in kvs.items():
            if k not in merged_kvs:
                merged_kvs[k] = v
        for name, (dims, tt, off) in tensors.items():
            if name not in tensor_sources:
                tensor_sources[name] = (src_idx, dims, tt, off)
        data_starts.append(data_start)
    return paths, merged_kvs, tensor_sources, data_starts


def tensor_nbytes(dims, tt: int) -> int:
    ne = 1
    for d in dims:
        ne *= d
    if tt == 0: return ne * 4
    if tt in (1, 30): return ne * 2
    if tt == 8: return (ne // 32) * 34
    if tt == 12: return (ne // 256) * 144
    if tt == 13: return (ne // 256) * 176
    if tt == 14: return (ne // 256) * 210
    if tt == 26: return ne * 4
    if tt == 143: return (ne // 128) * 28
    if tt == 150: return dims[0]
    raise ValueError(f"unsupported ggml_type={tt} dims={dims}")


def load_pp_stage(
    lib,
    gguf_path: str,
    layer_start: int,
    layer_end: int | None,
    has_embed: int,
    has_head: int,
    max_ctx: int = 4096,
    n_slots: int = 1,
    capture: bool = False,
    engram_gguf: str = "",
    no_engram: bool = False,
):
    paths, kvs, tensor_sources, data_starts = parse_gguf_sources(gguf_path)
    arch = kvs.get("general.architecture", "deepseek41")
    is_v41 = 1 if arch == "deepseek41" else 0
    n_layer = int(kvs[f"{arch}.block_count"])
    if layer_end is None:
        layer_end = n_layer
    n_embd = int(kvs[f"{arch}.embedding_length"])
    if "token_embd.weight" in tensor_sources:
        n_vocab = int(tensor_sources["token_embd.weight"][1][1])
    elif "output.weight" in tensor_sources:
        n_vocab = int(tensor_sources["output.weight"][1][1])
    else:
        n_vocab = int(kvs.get(f"{arch}.vocab_size", 129280))
    n_head = int(kvs[f"{arch}.attention.head_count"])
    hd = int(kvs[f"{arch}.attention.key_length"])
    n_rot = int(kvs[f"{arch}.rope.dimension_count"])
    q_rank = int(kvs[f"{arch}.attention.q_lora_rank"])
    o_groups = int(kvs[f"{arch}.attention.output_group_count"])
    o_rank = int(kvs[f"{arch}.attention.output_lora_rank"])
    n_swa = int(kvs[f"{arch}.attention.sliding_window"])
    n_exp = int(kvs[f"{arch}.expert_count"])
    top_k = int(kvs[f"{arch}.expert_used_count"])
    n_ff = int(kvs[f"{arch}.expert_feed_forward_length"])
    n_sh = int(kvs.get(f"{arch}.expert_shared_count", 1))
    w_scale = float(kvs.get(f"{arch}.expert_weights_scale", 1.5))
    w_norm = int(bool(kvs.get(f"{arch}.expert_weights_norm", True)))
    hc = int(kvs.get(f"{arch}.hyper_connection.count", 4))
    hc_sk = int(kvs.get(f"{arch}.hyper_connection.sinkhorn_iterations", 20))
    hc_eps = float(kvs.get(f"{arch}.hyper_connection.epsilon", 1e-6))
    hash_l = int(kvs.get(f"{arch}.hash_layer_count", 0 if is_v41 else 3))
    rms_eps = float(kvs[f"{arch}.attention.layer_norm_rms_epsilon"])
    rope_base = float(kvs.get(f"{arch}.rope.freq_base", 10000.0))
    comp_base = float(kvs.get(f"{arch}.attention.compress_rope_freq_base", 160000.0))
    y_fac = float(kvs.get(f"{arch}.rope.scaling.factor", 16.0))
    y_orig = int(kvs.get(f"{arch}.rope.scaling.original_context_length", 65536))
    y_bf = float(kvs.get(f"{arch}.rope.scaling.yarn_beta_fast", 32.0))
    y_bs = float(kvs.get(f"{arch}.rope.scaling.yarn_beta_slow", 1.0))
    idx_nh = int(kvs.get(f"{arch}.attention.indexer.head_count", 32))
    idx_hd = int(kvs.get(f"{arch}.attention.indexer.key_length", 128))
    idx_tk = int(kvs.get(f"{arch}.attention.indexer.top_k", 512))

    if is_v41 and layer_start > 0:
        kv_srcs = [int(x) for x in kvs.get(f"{arch}.attention.kv_source_layer_ids", [])]
        if kv_srcs and layer_start >= min(kv_srcs) and layer_start not in kv_srcs:
            owner = max(s for s in kv_srcs if s < layer_start)
            print(
                f"[pp-stage] WARNING: layer_start={layer_start} splits inside kv_source group owned by L{owner} "
                f"(kv_source_layer_ids={kv_srcs}); use a kv_source-aligned split such as 20+20 "
                f"(--layer-start 20 --gguf stage0.gguf,stage1.gguf) for full shared-KV fidelity",
                flush=True,
            )

    h = lib.q4_create_v2(max_ctx, n_slots, max(4, (max_ctx + 63) // 64), 0, rms_eps, rope_base)
    lib.dsv4_configure(
        h, n_layer, n_embd, n_vocab, n_head, hd, n_rot, q_rank, o_groups, o_rank,
        n_swa, n_exp, top_k, n_ff, n_sh, w_scale, w_norm,
        hc, hc_sk, hc_eps, hash_l, comp_base, y_fac, y_orig, y_bf, y_bs,
        idx_nh, idx_hd, idx_tk, is_v41,
    )
    ratios_raw = list(kvs.get(f"{arch}.attention.compress_ratios", [0] * n_layer))
    if len(ratios_raw) < n_layer:
        ratios_raw.extend([0] * (n_layer - len(ratios_raw)))
    ratios = [int(x) for x in ratios_raw[:n_layer]]
    ce_raw = list(kvs.get(f"{arch}.swiglu_clamp_exp", [10.0] * n_layer))
    if len(ce_raw) < n_layer:
        ce_raw.extend([ce_raw[-1] if ce_raw else 10.0] * (n_layer - len(ce_raw)))
    ce = [float(x) for x in ce_raw[:n_layer]]
    cs_raw = list(kvs.get(f"{arch}.swiglu_clamp_shexp", ce))
    if len(cs_raw) < n_layer:
        cs_raw.extend([cs_raw[-1] if cs_raw else 10.0] * (n_layer - len(cs_raw)))
    cs = [float(x) for x in cs_raw[:n_layer]]
    lib.dsv4_set_layer_arrays(
        h,
        (ctypes.c_int32 * n_layer)(*ratios),
        (ctypes.c_float * n_layer)(*ce),
        (ctypes.c_float * n_layer)(*cs),
        n_layer,
    )
    fn_v41_sparse = getattr(lib, "dsv4_configure_v41_sparse", None)
    if is_v41 and fn_v41_sparse is not None:
        kv_srcs_cfg = [int(x) for x in kvs.get(f"{arch}.attention.kv_source_layer_ids", [])]
        idx_srcs_cfg = [int(x) for x in kvs.get(f"{arch}.attention.index_source_layer_ids", [])]
        if kv_srcs_cfg or idx_srcs_cfg:
            cand_src = int(kvs.get(f"{arch}.attention.candidate_source_layer_id", kv_srcs_cfg[-1] if kv_srcs_cfg else -1))
            cand_topk = int(kvs.get(f"{arch}.attention.candidate_topk_blocks", 2048))
            cand_bsz = int(kvs.get(f"{arch}.attention.candidate_block_size", 8))
            kv_arr = (ctypes.c_int32 * len(kv_srcs_cfg))(*kv_srcs_cfg) if kv_srcs_cfg else None
            idx_arr = (ctypes.c_int32 * len(idx_srcs_cfg))(*idx_srcs_cfg) if idx_srcs_cfg else None
            fn_v41_sparse(
                h,
                kv_arr, len(kv_srcs_cfg),
                idx_arr, len(idx_srcs_cfg),
                cand_src, cand_topk, cand_bsz,
            )
    lib.dsv4_set_layer_range(h, layer_start, layer_end, has_embed, has_head)

    # Open per-source readers lazily and guarantee cleanup
    fds: dict[int, int] = {}
    http_rdrs: dict[int, _HttpRangeReader] = {}

    def _ensure_src(src_idx: int) -> None:
        if src_idx in fds or src_idx in http_rdrs:
            return
        p = paths[src_idx]
        if p.startswith("http://") or p.startswith("https://"):
            http_rdrs[src_idx] = _HttpRangeReader(p)
        else:
            fds[src_idx] = os.open(p, os.O_RDONLY)

    def _pread(src_idx: int, nb: int, off: int) -> bytes:
        _ensure_src(src_idx)
        if src_idx in http_rdrs:
            return http_rdrs[src_idx].pread(nb, off)
        return os.pread(fds[src_idx], nb, off)

    engram_fd = -1
    t0 = time.time()
    loaded = 0
    try:
        # Configure Engram if any Engram layer falls in [layer_start, layer_end)
        e_lids = kvs.get(f"{arch}.engram.layer_ids", [])
        if e_lids and any(layer_start <= lid < layer_end for lid in e_lids):
            inline_entries = [tensor_sources.get(f"blk.{lid}.engram_embd.weight") for lid in e_lids]
            inline_srcs = {ent[0] for ent in inline_entries if ent is not None}
            inline_src = next(iter(inline_srcs)) if (all(ent is not None for ent in inline_entries) and len(inline_srcs) == 1) else -1
            has_inline_engram = (
                inline_src >= 0
                and not (paths[inline_src].startswith("http://") or paths[inline_src].startswith("https://"))
            )
            if no_engram:
                print(f"[pp-stage] Engram disabled via --no-engram (layers={e_lids})", flush=True)
            elif not engram_gguf and not has_inline_engram:
                print(
                    f"[pp-stage] Engram tables absent from {gguf_path} and --engram-gguf not set; "
                    f"running in no-Engram mode (layers={e_lids})",
                    flush=True,
                )
            else:
                if engram_gguf:
                    _, e_tensors, e_data_start = parse_gguf(engram_gguf)
                    engram_fd = os.open(engram_gguf, os.O_RDONLY)
                    e_offs = [e_data_start + e_tensors[f"blk.{lid}.engram_embd.weight"][2] for lid in e_lids]
                    e_wt = [e_tensors[f"blk.{lid}.engram_embd.weight"][1] for lid in e_lids]
                    engram_src_label = engram_gguf
                else:
                    _ensure_src(inline_src)
                    engram_fd = os.dup(fds[inline_src])
                    e_offs = [data_starts[inline_src] + tensor_sources[f"blk.{lid}.engram_embd.weight"][3] for lid in e_lids]
                    e_wt = [tensor_sources[f"blk.{lid}.engram_embd.weight"][2] for lid in e_lids]
                    engram_src_label = paths[inline_src]
                mults = [int(x) for x in kvs[f"{arch}.engram.multipliers"]]
                primes = [int(x) for x in kvs[f"{arch}.engram.primes"]]
                offs = [int(x) for x in kvs[f"{arch}.engram.offsets"]]
                tmap = [int(x) for x in kvs[f"{arch}.engram.token_map"]]
                rc_engram = lib.dsv4_configure_engram(
                    h, engram_fd, len(e_lids),
                    (ctypes.c_int32 * len(e_lids))(*e_lids),
                    (ctypes.c_uint64 * len(e_offs))(*e_offs),
                    (ctypes.c_int32 * len(e_wt))(*e_wt),
                    int(kvs[f"{arch}.engram.max_ngram_size"]),
                    int(kvs[f"{arch}.engram.n_heads"]),
                    int(kvs[f"{arch}.engram.head_dim"]),
                    int(kvs[f"{arch}.engram.pad_id"]),
                    (ctypes.c_uint64 * len(mults))(*mults), len(mults),
                    (ctypes.c_uint32 * len(primes))(*primes),
                    (ctypes.c_uint32 * len(offs))(*offs), len(primes),
                    (ctypes.c_int32 * len(tmap))(*tmap), len(tmap),
                )
                assert rc_engram == 0, f"dsv4_configure_engram failed with rc={rc_engram}"
                print(f"[pp-stage] Engram configured from {engram_src_label} (fd={engram_fd}, layers={e_lids})", flush=True)

        for name, (src_idx, dims, tt, off) in tensor_sources.items():
            if name.endswith(".engram_embd.weight") or name.endswith(".engram_keys.weight"):
                continue
            if not name.startswith("blk."):
                if (name == "token_embd.weight" and not has_embed) or (
                    name in ("output_norm.weight", "output.weight") and not has_head
                ):
                    continue
                nb = tensor_nbytes(dims, tt)
                raw = _pread(src_idx, nb, data_starts[src_idx] + off)
                assert lib.q4_load_global(h, name.encode(), raw, nb, tt) == 0
                loaded += 1
            else:
                il = int(name.split(".")[1])
                if il < layer_start or il >= layer_end:
                    continue
                suf = ".".join(name.split(".")[2:])
                nb = tensor_nbytes(dims, tt)
                raw = _pread(src_idx, nb, data_starts[src_idx] + off)
                assert lib.q4_load_layer_tensor(h, il, suf.encode(), raw, nb, tt, 0) == 0
                loaded += 1
    finally:
        for sfd in fds.values():
            if sfd >= 0:
                os.close(sfd)

    if capture:
        assert lib.q4_capture_graph(h) == 0
    print(
        f"[pp-stage] loaded [{layer_start},{layer_end}) embed={has_embed} head={has_head} "
        f"sources={len(paths)} tensors={loaded} in {time.time()-t0:.1f}s (hc_dim={hc*n_embd})",
        flush=True,
    )
    return h, hc, n_embd, engram_fd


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


def run_worker(args) -> None:
    lib = bind_dsv4_lib(args.lib)
    h, hc, n_embd, engram_fd = load_pp_stage(
        lib, args.gguf, args.layer_start, args.layer_end,
        has_embed=0, has_head=args.has_head, max_ctx=args.max_ctx, capture=args.capture,
        engram_gguf=args.engram_gguf,
        no_engram=getattr(args, "no_engram", False),
    )
    hc_dim = hc * n_embd
    in_h_f32 = np.empty(hc_dim, dtype=np.float32)
    out_h_f32 = np.empty(hc_dim, dtype=np.float32)
    in_h_f16 = np.empty(hc_dim, dtype=np.uint16)
    out_h_f16 = np.empty(hc_dim, dtype=np.uint16)
    in_pre = np.empty(hc, dtype=np.float32)
    out_pre = np.empty(hc, dtype=np.float32)
    out_tok = ctypes.c_int32(0)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((args.host, args.port))
    srv.listen(4)
    print(f"[pp-worker] READY on {args.host}:{args.port} layers=[{args.layer_start},{args.layer_end}) head={args.has_head}", flush=True)

    try:
        while True:
            conn, addr = srv.accept()
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            print(f"[pp-worker] peer connected: {addr}", flush=True)
            try:
                while True:
                    hdr = recv_exact(conn, 16)
                    slot, tid, pos, flags = struct.unpack("<4i", hdr)
                    if tid < 0:
                        return
                    comp_log = flags & 1
                    is_fp16 = bool(flags & 2)
                    h_bytes = hc_dim * (2 if is_fp16 else 4)
                    body = recv_exact(conn, h_bytes + hc * 4)
                    if pos == 0:
                        _reset_slot(lib, h, slot)
                    in_pre[:] = np.frombuffer(body[h_bytes:], dtype=np.float32)
                    if is_fp16:
                        in_h_f16[:] = np.frombuffer(body[:h_bytes], dtype=np.uint16)
                        rc = lib.dsv4_pp_step_fp16(
                            h, slot, tid, pos,
                            in_h_f16.ctypes.data, in_pre.ctypes.data,
                            0 if args.has_head else out_h_f16.ctypes.data,
                            0 if args.has_head else out_pre.ctypes.data,
                            ctypes.byref(out_tok) if args.has_head else 0,
                            comp_log,
                        )
                        assert rc == 0
                        if args.has_head:
                            conn.sendall(struct.pack("<i", out_tok.value))
                        else:
                            conn.sendall(out_h_f16.tobytes() + out_pre.tobytes())
                    else:
                        in_h_f32[:] = np.frombuffer(body[:h_bytes], dtype=np.float32)
                        rc = lib.dsv4_pp_step_f32(
                            h, slot, tid, pos,
                            in_h_f32.ctypes.data, in_pre.ctypes.data,
                            0 if args.has_head else out_h_f32.ctypes.data,
                            0 if args.has_head else out_pre.ctypes.data,
                            ctypes.byref(out_tok) if args.has_head else 0,
                            comp_log,
                        )
                        assert rc == 0
                        if args.has_head:
                            conn.sendall(struct.pack("<i", out_tok.value))
                        else:
                            conn.sendall(out_h_f32.tobytes() + out_pre.tobytes())
            except ConnectionError:
                pass
            finally:
                conn.close()
    finally:
        srv.close()
        lib.q4_destroy_v2(h)
        if engram_fd >= 0:
            os.close(engram_fd)


def _load_single_gguf_tokenizer_meta(path: str) -> tuple[list[str], list[str], str, int | None, int | None, str]:
    tokens, merges = [], []
    chat_template = ""
    bos_id: int | None = None
    eos_id: int | None = None
    general_name = ""
    with _open_gguf_src(path) as f:
        magic, ver, _, n_kv = struct.unpack("<4sIQQ", f.read(24))
        assert magic == b"GGUF" and ver == 3

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def skip_val(t):
            if t in (0, 1, 7): f.seek(1, 1)
            elif t in (2, 3): f.seek(2, 1)
            elif t in (4, 5, 6): f.seek(4, 1)
            elif t in (10, 11, 12): f.seek(8, 1)
            elif t == 8: f.seek(struct.unpack("<Q", f.read(8))[0], 1)
            elif t == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                if et in (4, 5, 6): f.seek(cnt * 4, 1)
                elif et in (0, 1, 7): f.seek(cnt, 1)
                elif et in (10, 11, 12): f.seek(cnt * 8, 1)
                else:
                    for _ in range(cnt):
                        skip_val(et)

        for _ in range(n_kv):
            k = read_str()
            vt = struct.unpack("<I", f.read(4))[0]
            if k == "tokenizer.ggml.tokens" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et == 8
                tokens = [read_str() for _ in range(cnt)]
            elif k == "tokenizer.ggml.merges" and vt == 9:
                et, cnt = struct.unpack("<IQ", f.read(12))
                assert et == 8
                merges = [read_str() for _ in range(cnt)]
            elif k == "tokenizer.chat_template" and vt == 8:
                chat_template = read_str()
            elif k == "tokenizer.ggml.bos_token_id" and vt in (4, 5):
                bos_id = struct.unpack("<I" if vt == 4 else "<i", f.read(4))[0]
            elif k == "tokenizer.ggml.eos_token_id" and vt in (4, 5):
                eos_id = struct.unpack("<I" if vt == 4 else "<i", f.read(4))[0]
            elif k == "general.name" and vt == 8:
                general_name = read_str()
            else:
                skip_val(vt)
    return tokens, merges, chat_template, bos_id, eos_id, general_name


def load_gguf_tokenizer_meta(path: str) -> tuple[list[str], list[str], str, int | None, int | None, str]:
    fallback = ([], [], "", None, None, "")
    for idx, src_path in enumerate(split_gguf_paths(path)):
        meta = _load_single_gguf_tokenizer_meta(src_path)
        if idx == 0:
            fallback = meta
        if meta[0]:
            return meta
    return fallback


def load_gguf_tokenizer(path: str) -> tuple[list[str], list[str]]:
    tokens, merges, _, _, _, _ = load_gguf_tokenizer_meta(path)
    return tokens, merges


class GgufBpeTokenizer:
    def __init__(self, path: str):
        import json
        import re
        self.vocab, merges, self.chat_template, bos_meta, eos_meta, self.general_name = load_gguf_tokenizer_meta(path)
        self.tok2id = {s: i for i, s in enumerate(self.vocab)}
        self.ranks = {tuple(m.split(" ", 1)): i for i, m in enumerate(merges) if " " in m}
        bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        cs = bs[:]
        n = 0
        for b in range(256):
            if b not in bs:
                bs.append(b)
                cs.append(256 + n)
                n += 1
        self.b2u = {b: chr(c) for b, c in zip(bs, cs)}
        self.u2b = {chr(c): b for b, c in zip(bs, cs)}
        self.bos_id = bos_meta if bos_meta is not None else self.tok2id.get("<｜begin▁of▁sentence｜>", 0)
        self.eos_id = eos_meta if eos_meta is not None else self.tok2id.get("<｜end▁of▁sentence｜>", 1)
        self._bpe_cache: dict[str, list[str]] = {}
        self._pre_re = re.compile(r"\r\n|\n+|\s+(?!\S)| ?(?:[^\W\d_]+(?:'[^\W\d_]+)?|\d{1,3}|[^\s\w]+|_)|\s+")

        # Collect active special/control tokens (excluding placeholder slots) for atomic tokenization
        special_strs = []
        for idx, s in enumerate(self.vocab):
            if not s or "place▁holder" in s or "place_holder" in s:
                continue
            if idx in (0, 1, 2) or (128799 <= idx <= 128846) or (s.startswith("<｜") and s.endswith("｜>")):
                special_strs.append(s)
        for extra in ("<think>", "</think>", "｜DSML｜"):
            if extra in self.tok2id and extra not in special_strs:
                special_strs.append(extra)
        special_strs.sort(key=len, reverse=True)
        self._special_set = set(special_strs)
        self._special_ids = {self.tok2id[s] for s in special_strs}
        self._special_re = re.compile("(" + "|".join(re.escape(s) for s in special_strs) + ")") if special_strs else None

        self._jinja_tmpl = None
        self.chat_template_source = "1214-fallback"
        if self.chat_template:
            try:
                import jinja2
                env = jinja2.Environment(
                    autoescape=False,
                    trim_blocks=False,
                    lstrip_blocks=False,
                    extensions=["jinja2.ext.loopcontrols"],
                )
                def _raise_exc(msg):
                    raise ValueError(str(msg))
                env.globals["raise_exception"] = _raise_exc
                env.filters["tojson"] = lambda v: json.dumps(v, ensure_ascii=False)
                self._jinja_tmpl = env.from_string(self.chat_template)
                self.chat_template_source = "gguf-jinja2"
            except Exception as exc:
                print(f"[tok] jinja2 chat_template compile fallback ({exc}); using built-in 1214 formatter", flush=True)

    def _bpe(self, word: str) -> list[str]:
        cached = self._bpe_cache.get(word)
        if cached is not None:
            return cached
        syms = list(word)
        while len(syms) > 1:
            best_i, best_r = -1, 10**9
            for i in range(len(syms) - 1):
                r = self.ranks.get((syms[i], syms[i + 1]))
                if r is not None and r < best_r:
                    best_r, best_i = r, i
            if best_i < 0:
                break
            syms = syms[:best_i] + [syms[best_i] + syms[best_i + 1]] + syms[best_i + 2 :]
        if len(self._bpe_cache) < 65536:
            self._bpe_cache[word] = syms
        return syms

    def encode_text(self, text: str) -> list[int]:
        ids = []
        for chunk in self._pre_re.findall(text):
            u = "".join(self.b2u[b] for b in chunk.encode("utf-8"))
            for p in self._bpe(u):
                tid = self.tok2id.get(p)
                if tid is not None:
                    ids.append(tid)
        return ids

    def encode_with_special(self, text: str) -> list[int]:
        if not self._special_re:
            return self.encode_text(text)
        ids = []
        for part in self._special_re.split(text):
            if not part:
                continue
            if part in self._special_set:
                ids.append(self.tok2id[part])
            else:
                ids.extend(self.encode_text(part))
        return ids

    def render_chat_prompt(
        self,
        messages: list[dict],
        enable_thinking: bool = False,
        reasoning_effort: str | int | None = None,
        tools: list[dict] | None = None,
        drop_thinking: bool = True,
    ) -> str:
        if self._jinja_tmpl is not None:
            effort = reasoning_effort if reasoning_effort is not None else ("high" if enable_thinking else "none")
            return self._jinja_tmpl.render(
                messages=messages,
                add_generation_prompt=True,
                thinking_mode="thinking" if enable_thinking else "chat",
                enable_thinking=enable_thinking,
                drop_thinking=drop_thinking,
                reasoning_effort=effort,
                tools=tools,
            )
        parts = ["<｜begin▁of▁sentence｜>"]
        has_leading_sys = bool(messages) and messages[0].get("role") == "system"
        if enable_thinking or has_leading_sys:
            parts.append("<｜System｜>")
        if enable_thinking:
            effort_map = {"none": 75, "minimal": 50, "low": 50, "medium": 75, "high": 75, "xhigh": 75, "max": 100}
            budget = reasoning_effort if isinstance(reasoning_effort, int) else effort_map.get(str(reasoning_effort or "high"), 75)
            parts.append(f"Reasoning Effort: {budget} (range 1-100, the higher the value, the more thorough the reasoning)\n\n")
        for idx, m in enumerate(messages):
            role = m.get("role", "user")
            content = m.get("content") or ""
            if isinstance(content, list):
                content = "\n\n".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
            if role == "system":
                if idx > 0:
                    parts.append("<｜System｜>")
                parts.append(content)
            elif role == "user":
                parts.append("<｜User｜>" + content)
            elif role == "assistant":
                parts.append(content + "<｜end▁of▁sentence｜>")
            if idx == len(messages) - 1 or messages[idx + 1].get("role") == "assistant":
                if role == "user" or (role == "system" and idx > 0):
                    is_last = (idx == len(messages) - 1)
                    parts.append("<｜Assistant｜>" + ("<think>" if (enable_thinking and is_last) else "</think>"))
        return "".join(parts)

    def encode_chat(
        self,
        messages: list[dict],
        enable_thinking: bool = False,
        reasoning_effort: str | int | None = None,
        tools: list[dict] | None = None,
        drop_thinking: bool = True,
    ) -> list[int]:
        prompt = self.render_chat_prompt(
            messages,
            enable_thinking=enable_thinking,
            reasoning_effort=reasoning_effort,
            tools=tools,
            drop_thinking=drop_thinking,
        )
        return self.encode_with_special(prompt)

    def decode_token_bytes(self, tid: int) -> bytes:
        if not (0 <= tid < len(self.vocab)):
            return b""
        if tid in (self.bos_id, self.eos_id, 0, 1, 2):
            return b""
        tok = self.vocab[tid]
        if tid in self._special_ids:
            return tok.encode("utf-8")
        raw = bytearray()
        for ch in tok:
            b = self.u2b.get(ch)
            if b is not None:
                raw.append(b)
        return bytes(raw)

    def decode(self, ids: list[int]) -> str:
        raw = bytearray()
        for tid in ids:
            raw.extend(self.decode_token_bytes(tid))
        return raw.decode("utf-8", "replace")


def load_gguf_vocab(path: str) -> list[str]:
    return load_gguf_tokenizer(path)[0]


def pack_pp_request(
    slot: int,
    tid: int,
    pos: int,
    comp_log: int,
    fp16: bool,
    h_arr: np.ndarray,
    pre_arr: np.ndarray,
) -> bytes:
    flags = (1 if comp_log else 0) | (2 if fp16 else 0)
    return struct.pack("<4i", slot, tid, pos, flags) + h_arr.tobytes() + pre_arr.tobytes()


class PpRemoteClient:
    """Persistent TCP_NODELAY PP transport with F32 default wire, slot reset at pos=0,
    and depth-1 pipelined prefill overlapping Stage 0 and Stage 1."""

    def __init__(
        self,
        lib,
        handle,
        hc: int,
        n_embd: int,
        connect_fn,
        fp16: bool = False,
        pipeline_prefill: bool = True,
    ):
        self.lib = lib
        self.h = handle
        self.hc = hc
        self.hc_dim = hc * n_embd
        self.fp16 = bool(fp16)
        self.pipeline_prefill = bool(pipeline_prefill)
        self._connect_fn = connect_fn
        self.sock: socket.socket = connect_fn()
        self.out_h_f32 = np.empty(self.hc_dim, dtype=np.float32)
        self.out_h_f16 = np.empty(self.hc_dim, dtype=np.uint16)
        self.out_pre = np.empty(hc, dtype=np.float32)

    def _local_step_and_pack(self, slot: int, tid: int, pos: int, comp_log: int) -> bytes:
        if pos == 0:
            _reset_slot(self.lib, self.h, slot)
        if self.fp16:
            rc = self.lib.dsv4_pp_step_fp16(
                self.h, slot, tid, pos, 0, 0,
                self.out_h_f16.ctypes.data, self.out_pre.ctypes.data, 0, 0,
            )
            assert rc == 0
            return pack_pp_request(slot, tid, pos, comp_log, True, self.out_h_f16, self.out_pre)
        rc = self.lib.dsv4_pp_step_f32(
            self.h, slot, tid, pos, 0, 0,
            self.out_h_f32.ctypes.data, self.out_pre.ctypes.data, 0, 0,
        )
        assert rc == 0
        return pack_pp_request(slot, tid, pos, comp_log, False, self.out_h_f32, self.out_pre)

    def step(self, slot: int, tid: int, pos: int, comp_log: int) -> tuple[int, float, float]:
        t0 = time.perf_counter()
        pkt = self._local_step_and_pack(slot, tid, pos, comp_log)
        t1 = time.perf_counter()
        for attempt in range(2):
            try:
                self.sock.sendall(pkt)
                next_tok = struct.unpack("<i", recv_exact(self.sock, 4))[0]
                t2 = time.perf_counter()
                return next_tok, (t1 - t0) * 1000.0, (t2 - t1) * 1000.0
            except (ConnectionError, OSError):
                if attempt == 1:
                    raise
                try:
                    self.sock.close()
                except OSError:
                    pass
                self.sock = self._connect_fn()
        raise RuntimeError("unreachable")

    def prefill(self, slot: int, prompt_ids: list[int]) -> tuple[int, int]:
        n = len(prompt_ids)
        if n == 0:
            raise ValueError("prompt_ids must be non-empty")
        if (not self.pipeline_prefill) or n <= 2:
            next_tok = 0
            for i, tid in enumerate(prompt_ids):
                next_tok, _, _ = self.step(slot, tid, i, 1 if (i + 1 == n) else 0)
            return next_tok, n

        # Token 0 runs synchronously so any stale idle TCP socket reconnects cleanly
        # and worker executes pos==0 slot reset before we pipeline tokens 1..n-1.
        self.step(slot, prompt_ids[0], 0, 0)

        # Depth-1 overlap: compute Stage 0 for token i while Stage 1 processes token i-1.
        pkt_prev = self._local_step_and_pack(slot, prompt_ids[1], 1, 0)
        self.sock.sendall(pkt_prev)
        for i in range(2, n):
            comp_log = 1 if (i + 1 == n) else 0
            pkt_cur = self._local_step_and_pack(slot, prompt_ids[i], i, comp_log)
            recv_exact(self.sock, 4)
            self.sock.sendall(pkt_cur)
        next_tok = struct.unpack("<i", recv_exact(self.sock, 4))[0]
        return next_tok, n

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:
            pass


def run_coordinator(args) -> None:
    lib = bind_dsv4_lib(args.lib)
    vocab = load_gguf_vocab(args.gguf)
    h, hc, n_embd, engram_fd = load_pp_stage(
        lib, args.gguf, args.layer_start, args.layer_end,
        has_embed=1, has_head=0, max_ctx=args.max_ctx, capture=args.capture,
        engram_gguf=args.engram_gguf,
        no_engram=getattr(args, "no_engram", False),
    )
    prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]

    def _connect_peer() -> socket.socket:
        s = socket.create_connection((args.peer_host, args.peer_port), timeout=30)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    client = PpRemoteClient(
        lib, h, hc, n_embd, _connect_peer,
        fp16=args.fp16,
        pipeline_prefill=not getattr(args, "no_pipeline_prefill", False),
    )
    print(
        f"[pp-coord] connected to {args.peer_host}:{args.peer_port} "
        f"wire={'fp16' if args.fp16 else 'f32'} pipeline_prefill={client.pipeline_prefill} "
        f"prompt_len={len(prompt_ids)} max_tokens={args.max_tokens}",
        flush=True,
    )

    try:
        t_start = time.perf_counter()
        next_tok, pos = client.prefill(0, prompt_ids)
        ttft_ms = (time.perf_counter() - t_start) * 1000.0
        gen_ids = [next_tok]
        s0_list, s1_list = [], []
        t_dec0 = time.perf_counter()
        for _ in range(args.max_tokens - 1):
            if next_tok in (1, 2) or pos >= args.max_ctx:
                break
            next_tok, s0_ms, s1_ms = client.step(0, next_tok, pos, 1)
            pos += 1
            gen_ids.append(next_tok)
            s0_list.append(s0_ms)
            s1_list.append(s1_ms)
        dec_s = time.perf_counter() - t_dec0
        tps = len(s0_list) / dec_s if dec_s > 0 and s0_list else 0.0
        text = "".join(vocab[t].replace("Ġ", " ").replace("Ċ", "\n") for t in gen_ids if 0 <= t < len(vocab))
        print(f"[pp-coord] TTFT={ttft_ms:.1f} ms | batch=1 decode={tps:.2f} tok/s ({len(gen_ids)} tok)", flush=True)
        if s0_list:
            print(
                f"[pp-coord] median stage0={np.median(s0_list):.2f} ms | median hop+stage1={np.median(s1_list):.2f} ms",
                flush=True,
            )
        print(f"[pp-coord] generated_ids={gen_ids}", flush=True)
        print(f"[pp-coord] text={text!r}", flush=True)
    finally:
        client.close()
        lib.q4_destroy_v2(h)
        if engram_fd >= 0:
            os.close(engram_fd)


def run_ping_bench_server(host: str, port: int, hc_dim: int, fp16: bool) -> None:
    h_bytes = hc_dim * (2 if fp16 else 4)
    req_bytes = 16 + h_bytes + 16
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind((host, port))
    srv.listen(4)
    conn, _ = srv.accept()
    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    try:
        while True:
            data = recv_exact(conn, req_bytes)
            _, tid, _, _ = struct.unpack_from("<4i", data, 0)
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
        for i in range(5):
            sock.sendall(struct.pack("<4i", 0, i, i, 3 if fp16 else 1) + payload)
            recv_exact(sock, 4)
        for i in range(iters):
            t0 = time.perf_counter()
            sock.sendall(struct.pack("<4i", 0, i, i, 3 if fp16 else 1) + payload)
            assert struct.unpack("<i", recv_exact(sock, 4))[0] == i + 1
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
        sock.sendall(struct.pack("<4i", 0, -1, 0, 0) + payload)
    finally:
        sock.close()
    lat_ms.sort()
    print(
        f"[pp-bench-cli] {iters} hops ({'FP16 40KiB' if fp16 else 'F32 80KiB'}) to {host}:{port}: "
        f"p50={lat_ms[len(lat_ms)//2]:.3f} ms, p95={lat_ms[int(len(lat_ms)*0.95)]:.3f} ms, min={lat_ms[0]:.3f} ms",
        flush=True,
    )


def run_single(args) -> None:
    lib = bind_dsv4_lib(args.lib)
    vocab = load_gguf_vocab(args.engram_gguf or args.gguf)
    h, hc, n_embd, engram_fd = load_pp_stage(
        lib, args.gguf, 0, None,
        has_embed=1, has_head=1, max_ctx=args.max_ctx, capture=args.capture,
        engram_gguf=args.engram_gguf,
        no_engram=getattr(args, "no_engram", False),
    )
    out_tok = ctypes.c_int32(0)
    prompt_ids = [int(x) for x in args.prompt_ids.split(",") if x.strip()]
    try:
        _reset_slot(lib, h, 0)
        t0 = time.perf_counter()
        pos = 0
        for i, tid in enumerate(prompt_ids):
            comp_log = 1 if (i + 1 == len(prompt_ids)) else 0
            rc = lib.dsv4_pp_step_f32(h, 0, tid, pos, 0, 0, 0, 0, ctypes.byref(out_tok), comp_log)
            assert rc == 0
            pos += 1
        ttft_ms = (time.perf_counter() - t0) * 1000.0
        gen_ids = [out_tok.value]
        t_dec0 = time.perf_counter()
        for _ in range(args.max_tokens - 1):
            if out_tok.value in (1, 2) or pos >= args.max_ctx:
                break
            rc = lib.dsv4_pp_step_f32(h, 0, out_tok.value, pos, 0, 0, 0, 0, ctypes.byref(out_tok), 1)
            assert rc == 0
            pos += 1
            gen_ids.append(out_tok.value)
        dec_s = time.perf_counter() - t_dec0
        tps = (len(gen_ids) - 1) / dec_s if dec_s > 0 and len(gen_ids) > 1 else 0.0
        text = "".join(vocab[t].replace("Ġ", " ").replace("Ċ", "\n") for t in gen_ids if 0 <= t < len(vocab))
        print(f"[single] TTFT={ttft_ms:.1f} ms | batch=1 decode={tps:.2f} tok/s ({len(gen_ids)} tok)", flush=True)
        print(f"[single] generated_ids={gen_ids}", flush=True)
        print(f"[single] text={text!r}", flush=True)
    finally:
        lib.q4_destroy_v2(h)
        if engram_fd >= 0:
            os.close(engram_fd)


def run_serve_gguf(args) -> None:
    import re
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
    target_path = os.path.abspath(args.gguf)
    target_name = os.path.basename(target_path)

    class RangeHandler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def do_GET(self):
            if os.path.basename(self.path) != target_name:
                self.send_error(404); return
            sz = os.path.getsize(target_path)
            rng = self.headers.get("Range")
            start, end = 0, sz - 1
            if rng and rng.startswith("bytes="):
                m = re.match(r"bytes=(\d+)-(\d*)", rng)
                if m:
                    start = int(m.group(1))
                    end = int(m.group(2)) if m.group(2) else sz - 1
            length = end - start + 1
            self.send_response(206 if rng else 200)
            self.send_header("Content-Length", str(length))
            self.send_header("Accept-Ranges", "bytes")
            if rng:
                self.send_header("Content-Range", f"bytes {start}-{end}/{sz}")
            self.end_headers()
            with open(target_path, "rb") as f:
                f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(4 * 1024 * 1024, rem))
                    if not chunk: break
                    self.wfile.write(chunk)
                    rem -= len(chunk)

    print(f"[serve-gguf] READY on {args.host}:{args.port} serving {target_name}", flush=True)
    ThreadingHTTPServer((args.host, args.port), RangeHandler).serve_forever()


def run_openai_coordinator(args) -> None:
    import codecs
    import json
    import threading
    from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

    lib = bind_dsv4_lib(args.lib)
    tok = GgufBpeTokenizer(args.gguf)
    h, hc, n_embd, engram_fd = load_pp_stage(
        lib, args.gguf, args.layer_start, args.layer_end,
        has_embed=1, has_head=0, max_ctx=args.max_ctx, capture=args.capture,
        engram_gguf=args.engram_gguf,
        no_engram=getattr(args, "no_engram", False),
    )
    primary_gguf = split_gguf_paths(args.gguf)[0]
    use_fp16 = bool(getattr(args, "fp16", False))
    pipeline_prefill = not bool(getattr(args, "no_pipeline_prefill", False))
    wire_dtype = "fp16" if use_fp16 else "f32"

    default_model_id = getattr(args, "model_id", "") or (
        "aitherapex-552b-1214-full384"
        if ("1214" in (tok.general_name or "") or "1214" in args.gguf)
        else "aitherapex-552b-full384"
    )
    started_ts = int(time.time())

    def _connect_peer() -> socket.socket:
        s = socket.create_connection((args.peer_host, args.peer_port), timeout=30)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return s

    client = PpRemoteClient(
        lib, h, hc, n_embd, _connect_peer,
        fp16=use_fp16,
        pipeline_prefill=pipeline_prefill,
    )
    lock = threading.Lock()
    stats = {"requests": 0, "last_tps": 0.0, "last_prefill_tps": 0.0, "last_ttft_ms": 0.0}

    def step_remote(tid: int, pos: int, comp_log: int) -> int:
        next_tok, _, _ = client.step(0, tid, pos, comp_log)
        return next_tok

    def _resolve_thinking(body: dict) -> bool:
        if "enable_thinking" in body and body["enable_thinking"] is not None:
            return bool(body["enable_thinking"])
        if "thinking" in body and body["thinking"] is not None:
            return bool(body["thinking"])
        if body.get("thinking_mode") in ("thinking", "chat"):
            return body["thinking_mode"] == "thinking"
        ctk = body.get("chat_template_kwargs") or {}
        if "enable_thinking" in ctk and ctk["enable_thinking"] is not None:
            return bool(ctk["enable_thinking"])
        return False

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def _send(self, code: int, obj: dict):
            raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path == "/health":
                self._send(200, {
                    "status": "ok",
                    "model": default_model_id,
                    "gguf_name": tok.general_name or os.path.basename(primary_gguf),
                    "gguf_path": args.gguf,
                    "mode": f"2node-pp-{wire_dtype}",
                    "wire_dtype": wire_dtype,
                    "pipeline_prefill": pipeline_prefill,
                    "peer": f"{args.peer_host}:{args.peer_port}",
                    "max_ctx": args.max_ctx,
                    "engram_enabled": engram_fd >= 0,
                    "chat_template": tok.chat_template_source,
                    **stats,
                })
            elif path == "/v1/models":
                self._send(200, {
                    "object": "list",
                    "status": "ok",
                    "model": default_model_id,
                    "engram_enabled": engram_fd >= 0,
                    "chat_template": tok.chat_template_source,
                    "data": [{
                        "id": default_model_id,
                        "object": "model",
                        "created": started_ts,
                        "owned_by": "aitherium",
                        "max_model_len": args.max_ctx,
                        "gguf_name": tok.general_name or os.path.basename(primary_gguf),
                    }],
                })
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            path = self.path.split("?", 1)[0].rstrip("/")
            if path != "/v1/chat/completions":
                self._send(404, {"error": "not found"}); return
            n = int(self.headers.get("Content-Length", "0"))
            try:
                body = json.loads(self.rfile.read(n))
            except Exception as exc:
                self._send(400, {"error": f"invalid json: {exc}"}); return
            msgs = body.get("messages") or []
            req_max = body.get("max_tokens") or body.get("max_completion_tokens") or 512
            enable_think = _resolve_thinking(body)
            reasoning_effort = body.get("reasoning_effort")
            tools = body.get("tools")
            stream = bool(body.get("stream", False))
            stop_raw = body.get("stop")
            stop_seqs = [stop_raw] if isinstance(stop_raw, str) else ([s for s in stop_raw if isinstance(s, str) and s] if isinstance(stop_raw, list) else [])
            resp_model = body.get("model") or default_model_id

            prompt_ids = tok.encode_chat(
                msgs,
                enable_thinking=enable_think,
                reasoning_effort=reasoning_effort,
                tools=tools,
            )
            if not prompt_ids:
                prompt_ids = [tok.bos_id]
            if len(prompt_ids) >= args.max_ctx - 8:
                keep = max(1, args.max_ctx - 64) if args.max_ctx > 64 else max(1, args.max_ctx - 8)
                prompt_ids = prompt_ids[-keep:]
            max_toks = min(int(req_max), max(1, args.max_ctx - len(prompt_ids)))
            created = int(time.time())

            with lock:
                req_num = stats["requests"] + 1
                req_id = f"chatcmpl-pp-{req_num}"
                t0 = time.perf_counter()
                next_tok, pos = client.prefill(0, prompt_ids)
                ttft_s = time.perf_counter() - t0
                ttft_ms = ttft_s * 1000.0
                prefill_tps = len(prompt_ids) / ttft_s if ttft_s > 0 else 0.0

                eos_ids = {tok.eos_id, 1, 2}
                inc_dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
                gen_ids: list[int] = []
                full_text = ""
                finish = "length"

                if stream:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("X-Accel-Buffering", "no")
                    self.send_header("Connection", "close")
                    self.end_headers()

                    def _emit_chunk(delta: dict, finish_reason=None, usage=None):
                        payload = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
                        }
                        if usage is not None:
                            payload["usage"] = usage
                        self.wfile.write(("data: " + json.dumps(payload, ensure_ascii=False) + "\n\n").encode("utf-8"))
                        self.wfile.flush()

                    t_dec = time.perf_counter()
                    sent_role = False
                    try:
                        if next_tok in eos_ids:
                            finish = "stop"
                        else:
                            gen_ids.append(next_tok)
                            piece = inc_dec.decode(tok.decode_token_bytes(next_tok), final=False)
                            full_text += piece
                            _emit_chunk({"role": "assistant", "content": piece}, None)
                            sent_role = True
                            if stop_seqs and any(s in full_text for s in stop_seqs):
                                finish = "stop"
                            else:
                                for _ in range(max_toks - 1):
                                    if pos >= args.max_ctx:
                                        break
                                    next_tok = step_remote(next_tok, pos, 1)
                                    pos += 1
                                    if next_tok in eos_ids:
                                        finish = "stop"
                                        break
                                    gen_ids.append(next_tok)
                                    piece = inc_dec.decode(tok.decode_token_bytes(next_tok), final=False)
                                    full_text += piece
                                    if piece:
                                        _emit_chunk({"content": piece}, None)
                                    if stop_seqs and any(s in full_text for s in stop_seqs):
                                        finish = "stop"
                                        break
                        tail = inc_dec.decode(b"", final=True)
                        if tail:
                            _emit_chunk({"role": "assistant", "content": tail} if not sent_role else {"content": tail}, None)
                            sent_role = True
                        if not sent_role:
                            _emit_chunk({"role": "assistant", "content": ""}, None)
                        dec_s = time.perf_counter() - t_dec
                        decode_toks = max(0, len(gen_ids) - 1)
                        tps = (decode_toks / dec_s) if (dec_s > 0 and decode_toks > 0) else (len(gen_ids) / dec_s if dec_s > 0 and gen_ids else 0.0)
                        stats["requests"] = req_num
                        stats["last_tps"] = round(tps, 2)
                        stats["last_prefill_tps"] = round(prefill_tps, 2)
                        stats["last_ttft_ms"] = round(ttft_ms, 1)
                        usage = {
                            "prompt_tokens": len(prompt_ids),
                            "completion_tokens": len(gen_ids),
                            "total_tokens": len(prompt_ids) + len(gen_ids),
                        }
                        _emit_chunk({}, finish, usage=usage)
                        self.wfile.write(b"data: [DONE]\n\n")
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError):
                        dec_s = time.perf_counter() - t_dec
                        tps = len(gen_ids) / dec_s if dec_s > 0 and gen_ids else 0.0
                    print(
                        f"[openai-pp] req#{req_num} stream=1 prompt={len(prompt_ids)} gen={len(gen_ids)} "
                        f"finish={finish} ttft={ttft_ms:.0f}ms prefill={prefill_tps:.1f}t/s dec={tps:.2f}t/s",
                        flush=True,
                    )
                    return

                t_dec = time.perf_counter()
                if next_tok in eos_ids:
                    finish = "stop"
                else:
                    gen_ids.append(next_tok)
                    full_text += inc_dec.decode(tok.decode_token_bytes(next_tok), final=False)
                    if stop_seqs and any(s in full_text for s in stop_seqs):
                        finish = "stop"
                    else:
                        for _ in range(max_toks - 1):
                            if pos >= args.max_ctx:
                                break
                            next_tok = step_remote(next_tok, pos, 1)
                            pos += 1
                            if next_tok in eos_ids:
                                finish = "stop"
                                break
                            gen_ids.append(next_tok)
                            full_text += inc_dec.decode(tok.decode_token_bytes(next_tok), final=False)
                            if stop_seqs and any(s in full_text for s in stop_seqs):
                                finish = "stop"
                                break
                full_text += inc_dec.decode(b"", final=True)
                for s in stop_seqs:
                    idx = full_text.find(s)
                    if idx >= 0:
                        full_text = full_text[:idx]
                dec_s = time.perf_counter() - t_dec
                decode_toks = max(0, len(gen_ids) - 1)
                tps = (decode_toks / dec_s) if (dec_s > 0 and decode_toks > 0) else (len(gen_ids) / dec_s if dec_s > 0 and gen_ids else 0.0)
                stats["requests"] = req_num
                stats["last_tps"] = round(tps, 2)
                stats["last_prefill_tps"] = round(prefill_tps, 2)
                stats["last_ttft_ms"] = round(ttft_ms, 1)

            print(
                f"[openai-pp] req#{req_num} stream=0 prompt={len(prompt_ids)} gen={len(gen_ids)} "
                f"finish={finish} ttft={ttft_ms:.0f}ms prefill={prefill_tps:.1f}t/s dec={tps:.2f}t/s",
                flush=True,
            )
            self._send(200, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": resp_model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": full_text}, "finish_reason": finish}],
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": len(gen_ids),
                    "total_tokens": len(prompt_ids) + len(gen_ids),
                },
                "timings": {
                    "ttft_ms": round(ttft_ms, 1),
                    "prefill_tok_per_sec": round(prefill_tps, 2),
                    "decode_tok_per_sec": round(tps, 2),
                },
            })

    class _ReuseThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True

    srv = _ReuseThreadingHTTPServer((args.host, args.port), Handler)
    print(
        f"[openai-pp] READY on http://{args.host}:{args.port}/v1/chat/completions "
        f"model={default_model_id} wire={wire_dtype} pipeline_prefill={pipeline_prefill} "
        f"gguf={args.gguf} template={tok.chat_template_source} "
        f"engram={engram_fd >= 0} max_ctx={args.max_ctx} -> peer {args.peer_host}:{args.peer_port}",
        flush=True,
    )
    try:
        srv.serve_forever()
    finally:
        srv.server_close()
        client.close()
        lib.q4_destroy_v2(h)
        if engram_fd >= 0:
            os.close(engram_fd)


def main() -> int:
    ap = argparse.ArgumentParser(description="AitherMesh 80 KiB F32 (default) / 40 KiB FP16 Layer-Split PP Transport")
    ap.add_argument("--mode", choices=["bench-server", "bench-client", "worker", "coordinator", "openai-coordinator", "single", "serve-gguf"], required=True)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8139)
    ap.add_argument("--peer-host", default="100.64.0.2")
    ap.add_argument("--peer-port", type=int, default=8139)
    ap.add_argument("--hc-dim", type=int, default=4 * 5120)
    ap.add_argument("--fp16", action="store_true", help="Opt in to legacy 40 KiB FP16 activation hop (default: 80 KiB F32)")
    ap.add_argument("--no-pipeline-prefill", action="store_true", help="Disable depth-1 Stage0/Stage1 prefill overlap (use serial prefill)")
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--lib", default="")
    ap.add_argument("--gguf", default="", help="GGUF path or comma-separated multi-GGUF shard list (e.g. stage0.gguf,stage1.gguf)")
    ap.add_argument("--engram-gguf", default="")
    ap.add_argument("--no-engram", action="store_true", help="Disable Engram table loading (clean no-Engram mode)")
    ap.add_argument("--model-id", default="", help="Served OpenAI model ID (auto-detected from GGUF if omitted)")
    ap.add_argument("--layer-start", type=int, default=30)
    ap.add_argument("--layer-end", type=int, default=40)
    ap.add_argument("--has-head", type=int, default=1)
    ap.add_argument("--max-ctx", type=int, default=4096)
    ap.add_argument("--capture", action="store_true")
    ap.add_argument("--prompt-ids", default="0,128803,1492,374,279,6864,315,9822,30,128804")
    ap.add_argument("--max-tokens", type=int, default=48)
    args = ap.parse_args()
    if args.mode == "bench-server":
        run_ping_bench_server(args.host, args.port, args.hc_dim, args.fp16)
    elif args.mode == "bench-client":
        run_ping_bench_client(args.host, args.port, args.hc_dim, args.fp16, args.iters)
    elif args.mode == "worker":
        run_worker(args)
    elif args.mode == "coordinator":
        run_coordinator(args)
    elif args.mode == "openai-coordinator":
        run_openai_coordinator(args)
    elif args.mode == "single":
        run_single(args)
    elif args.mode == "serve-gguf":
        run_serve_gguf(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
