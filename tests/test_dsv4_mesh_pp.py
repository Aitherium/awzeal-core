#!/usr/bin/env python3
"""Unit tests for tools/dsv4_mesh_pp.py:
  1. Multi-GGUF comma-separated shard parsing & tensor loading (20+20 split across Stage0+Stage1)
  2. Default 80 KiB F32 wire protocol vs --fp16 opt-in (40 KiB)
  3. pos > 128 state handling (pos=0..619), pre_prev transfer, q4_slot_reset across requests,
     and pipelined vs serial prefill bit-exact parity + overlap speedup
  4. V4.1 kv_source split-boundary warning and optional dsv4_configure_v41_sparse hook
"""
from __future__ import annotations

import ctypes
import io
import os
import socket
import struct
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "tools"))
import dsv4_mesh_pp as pp  # noqa: E402


# ---------------------------- Synthetic GGUF v3 Writer ----------------------------

def _pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _pack_kv(k: str, v) -> bytes:
    out = _pack_str(k)
    if isinstance(v, bool):
        return out + struct.pack("<I?", 7, v)
    if isinstance(v, int):
        return out + struct.pack("<Ii", 5, v)
    if isinstance(v, float):
        return out + struct.pack("<If", 6, v)
    if isinstance(v, str):
        return out + struct.pack("<I", 8) + _pack_str(v)
    if isinstance(v, list):
        if not v:
            return out + struct.pack("<IIQ", 9, 5, 0)
        if isinstance(v[0], str):
            return out + struct.pack("<IIQ", 9, 8, len(v)) + b"".join(_pack_str(x) for x in v)
        if isinstance(v[0], float):
            return out + struct.pack("<IIQ", 9, 6, len(v)) + struct.pack(f"<{len(v)}f", *v)
        if isinstance(v[0], int):
            return out + struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
    raise TypeError(f"unsupported kv {k}={v!r}")


def write_synthetic_gguf(
    path: Path,
    kvs: dict,
    tensors: list[tuple[str, list[int], int, bytes]],
) -> None:
    """Write a valid GGUF v3 file with 32-byte aligned tensor data."""
    hdr = bytearray()
    hdr += struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kvs))
    for k, v in kvs.items():
        hdr += _pack_kv(k, v)

    offsets = []
    cur_off = 0
    for _, _, _, raw in tensors:
        offsets.append(cur_off)
        cur_off = (cur_off + len(raw) + 31) & ~31

    for (name, dims, tt, _), off in zip(tensors, offsets):
        hdr += _pack_str(name)
        hdr += struct.pack("<I", len(dims))
        for d in dims:
            hdr += struct.pack("<Q", d)
        hdr += struct.pack("<IQ", tt, off)

    pad = ((len(hdr) + 31) & ~31) - len(hdr)
    hdr += b"\x00" * pad

    with open(path, "wb") as f:
        f.write(hdr)
        for (_, _, _, raw), off in zip(tensors, offsets):
            f.write(raw)
            tpad = ((len(raw) + 31) & ~31) - len(raw)
            if tpad:
                f.write(b"\x00" * tpad)


def _base_v41_kvs(n_layer: int = 40, include_tokenizer: bool = True) -> dict:
    ratios = [0, 0] + [2] * 18 + [1] * (n_layer - 20)
    kvs = {
        "general.architecture": "deepseek41",
        "general.name": "AitherApex-552B-1214-PTQ1_0-Full384",
        "deepseek41.block_count": n_layer,
        "deepseek41.embedding_length": 16,
        "deepseek41.attention.head_count": 4,
        "deepseek41.attention.key_length": 16,
        "deepseek41.rope.dimension_count": 8,
        "deepseek41.attention.q_lora_rank": 8,
        "deepseek41.attention.output_group_count": 2,
        "deepseek41.attention.output_lora_rank": 8,
        "deepseek41.attention.sliding_window": 128,
        "deepseek41.expert_count": 8,
        "deepseek41.expert_used_count": 2,
        "deepseek41.expert_feed_forward_length": 32,
        "deepseek41.expert_shared_count": 1,
        "deepseek41.expert_weights_scale": 1.5,
        "deepseek41.expert_weights_norm": True,
        "deepseek41.hyper_connection.count": 4,
        "deepseek41.hyper_connection.sinkhorn_iterations": 20,
        "deepseek41.hyper_connection.epsilon": 1e-6,
        "deepseek41.hash_layer_count": 0,
        "deepseek41.attention.layer_norm_rms_epsilon": 1e-6,
        "deepseek41.rope.freq_base": 10000.0,
        "deepseek41.attention.compress_rope_freq_base": 160000.0,
        "deepseek41.rope.scaling.factor": 16.0,
        "deepseek41.rope.scaling.original_context_length": 65536,
        "deepseek41.rope.scaling.yarn_beta_fast": 32.0,
        "deepseek41.rope.scaling.yarn_beta_slow": 1.0,
        "deepseek41.attention.indexer.head_count": 32,
        "deepseek41.attention.indexer.key_length": 128,
        "deepseek41.attention.indexer.top_k": 512,
        "deepseek41.attention.compress_ratios": ratios,
        "deepseek41.attention.kv_source_layer_ids": [2, 8, 14, 20],
        "deepseek41.attention.index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
        "deepseek41.attention.candidate_source_layer_id": 20,
        "deepseek41.attention.candidate_topk_blocks": 2048,
        "deepseek41.attention.candidate_block_size": 8,
        "deepseek41.swiglu_clamp_exp": [10.0] * n_layer,
        "deepseek41.swiglu_clamp_shexp": [10.0] * n_layer,
        "deepseek41.engram.layer_ids": [1, 14],
        "deepseek41.engram.max_ngram_size": 4,
        "deepseek41.engram.n_heads": 2,
        "deepseek41.engram.head_dim": 8,
        "deepseek41.engram.pad_id": 2,
        "deepseek41.engram.multipliers": ["7", "11", "13", "17", "19", "23", "29", "31"],
        "deepseek41.engram.primes": [101, 103, 107, 109, 113, 127] * 2,
        "deepseek41.engram.offsets": [0, 10, 20, 30, 40, 50] * 2,
        "deepseek41.engram.token_map": [0, 1, 2, 3, 4, 5, 6, 7],
    }
    if include_tokenizer:
        kvs["tokenizer.ggml.tokens"] = ["<bos>", "<eos>", "<pad>", "hello", "world", "!", "a", "b"]
        kvs["tokenizer.ggml.merges"] = ["a b"]
        kvs["tokenizer.ggml.bos_token_id"] = 0
        kvs["tokenizer.ggml.eos_token_id"] = 1
    return kvs


# ---------------------------- Mock Native Library ----------------------------

class MockDsv4Lib:
    """In-memory fake of libawzeal_deepseek_v4.so for deterministic unit tests."""

    def __init__(self, hc: int = 4, n_embd: int = 16, stage_delay_s: float = 0.0):
        self.hc = hc
        self.n_embd = n_embd
        self.hc_dim = hc * n_embd
        self.stage_delay_s = stage_delay_s
        self.created = []
        self.configured = []
        self.layer_arrays = []
        self.v41_sparse = []
        self.layer_ranges = []
        self.engram_cfg = []
        self.globals_loaded: dict[str, bytes] = {}
        self.layers_loaded: dict[tuple[int, str], bytes] = {}
        self.captured = 0
        self.destroyed = 0
        self.resets: list[int] = []
        self.steps: list[dict] = []
        self._running_hash: dict[int, int] = {}

    def q4_create_v2(self, max_ctx, n_slots, max_pages, kv_quant, rms_eps, rope_base):
        self.created.append((max_ctx, n_slots, max_pages, kv_quant, rms_eps, rope_base))
        return 0x1234

    def dsv4_configure(self, *args):
        self.configured.append(args)

    def dsv4_set_layer_arrays(self, h, ratios, ce, cs, n_layer):
        self.layer_arrays.append((list(ratios), list(ce), list(cs), n_layer))

    def dsv4_configure_v41_sparse(self, h, kv_arr, n_kv, idx_arr, n_idx, cand_src, cand_topk, cand_bsz):
        kv_list = list(kv_arr) if kv_arr is not None else []
        idx_list = list(idx_arr) if idx_arr is not None else []
        self.v41_sparse.append((kv_list, n_kv, idx_list, n_idx, cand_src, cand_topk, cand_bsz))

    def dsv4_set_layer_range(self, h, ls, le, he, hh):
        self.layer_ranges.append((ls, le, he, hh))

    def dsv4_configure_engram(self, h, fd, n_layers, lids, offs, wts, *rest):
        self.engram_cfg.append((fd, n_layers, list(lids), list(offs), list(wts)))
        return 0

    def q4_load_global(self, h, name_b, raw, nb, tt):
        self.globals_loaded[name_b.decode()] = bytes(raw)
        return 0

    def q4_load_layer_tensor(self, h, il, suf_b, raw, nb, tt, keep_host):
        self.layers_loaded[(il, suf_b.decode())] = bytes(raw)
        return 0

    def q4_capture_graph(self, h):
        self.captured += 1
        return 0

    def q4_slot_reset(self, h, slot):
        self.resets.append(slot)
        self._running_hash[slot] = 0

    def q4_destroy_v2(self, h):
        self.destroyed += 1

    def _step_common(self, is_fp16, h, slot, tid, pos, in_h_ptr, in_pre_ptr, out_h_ptr, out_pre_ptr, out_tok_ref, comp_log):
        if self.stage_delay_s > 0.0:
            time.sleep(self.stage_delay_s)

        in_h_vals = None
        in_pre_vals = None
        if in_h_ptr:
            if is_fp16:
                buf = (ctypes.c_uint16 * self.hc_dim).from_address(in_h_ptr)
                in_h_vals = np.array(buf, dtype=np.uint16).view(np.float16).astype(np.float32).copy()
            else:
                buf = (ctypes.c_float * self.hc_dim).from_address(in_h_ptr)
                in_h_vals = np.array(buf, dtype=np.float32).copy()
        if in_pre_ptr:
            pbuf = (ctypes.c_float * self.hc).from_address(in_pre_ptr)
            in_pre_vals = np.array(pbuf, dtype=np.float32).copy()

        # Maintain per-slot rolling state that verifies monotonic pos progression
        prev = self._running_hash.get(slot, 0)
        cur = ((prev * 131 + tid * 17 + pos * 31) & 0x7FFFFFFF)
        self._running_hash[slot] = cur

        self.steps.append({
            "is_fp16": is_fp16,
            "slot": slot,
            "tid": tid,
            "pos": pos,
            "comp_log": comp_log,
            "in_h": in_h_vals,
            "in_pre": in_pre_vals,
        })

        # Produce deterministic Stage0 outputs (exact FP32 values with sub-fp16 precision!)
        if out_h_ptr:
            vals = np.arange(self.hc_dim, dtype=np.float32) * 1e-4 + float(tid) * 0.001 + float(pos) * 0.1234567
            if is_fp16:
                dst = (ctypes.c_uint16 * self.hc_dim).from_address(out_h_ptr)
                f16_u16 = vals.astype(np.float16).view(np.uint16)
                ctypes.memmove(dst, f16_u16.ctypes.data, f16_u16.nbytes)
            else:
                dst = (ctypes.c_float * self.hc_dim).from_address(out_h_ptr)
                ctypes.memmove(dst, vals.ctypes.data, vals.nbytes)
        if out_pre_ptr:
            pre = np.array([0.25 + 1e-5 * pos, 0.50, 0.75, 1.0 + 1e-4 * tid], dtype=np.float32)
            dst = (ctypes.c_float * self.hc).from_address(out_pre_ptr)
            ctypes.memmove(dst, pre.ctypes.data, pre.nbytes)
        if out_tok_ref:
            # Output token incorporates in_h[0], in_pre[0], pos, and rolling state
            checksum = cur
            if in_h_vals is not None:
                checksum ^= int(round(float(in_h_vals[0]) * 1000.0)) & 0xFFFF
            if in_pre_vals is not None:
                checksum ^= int(round(float(in_pre_vals[0]) * 100000.0)) & 0xFFFF
            out_tok_ref._obj.value = 10 + (checksum % 1000)
        return 0

    def dsv4_pp_step_f32(self, *args):
        return self._step_common(False, *args)

    def dsv4_pp_step_fp16(self, *args):
        return self._step_common(True, *args)


# ---------------------------- Test Cases ----------------------------

class TestMultiGgufLoading(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.s0 = self.root / "stage0-L0_29.gguf"
        self.s1 = self.root / "stage1-L30_39.gguf"
        self.engram = self.root / "engram-L1-L14.gguf"

        # Stage 0: token_embd + L0..L29 (each with attn_norm + indexer.attn_k on kv_sources)
        s0_tensors = [
            ("token_embd.weight", [16, 8], 0, np.full(16 * 8, 1.0, dtype=np.float32).tobytes()),
        ]
        for il in range(30):
            s0_tensors.append((f"blk.{il}.attn_norm.weight", [16], 0, np.full(16, float(il), dtype=np.float32).tobytes()))
            if il in (2, 8, 14, 20):
                s0_tensors.append((f"blk.{il}.indexer.attn_k.weight", [16], 0, np.full(16, float(il + 100), dtype=np.float32).tobytes()))
        write_synthetic_gguf(self.s0, _base_v41_kvs(40, include_tokenizer=True), s0_tensors)

        # Stage 1: L30..L39 + output_norm + output (no tokenizer KVs)
        s1_tensors = [
            ("output_norm.weight", [16], 0, np.full(16, 99.0, dtype=np.float32).tobytes()),
            ("output.weight", [16, 8], 0, np.full(16 * 8, 88.0, dtype=np.float32).tobytes()),
        ]
        for il in range(30, 40):
            s1_tensors.append((f"blk.{il}.attn_norm.weight", [16], 0, np.full(16, float(il), dtype=np.float32).tobytes()))
        write_synthetic_gguf(self.s1, _base_v41_kvs(40, include_tokenizer=False), s1_tensors)

        # Separate Engram GGUF for L1 and L14
        e_tensors = [
            ("blk.1.engram_embd.weight", [8, 4], 0, np.full(32, 1.5, dtype=np.float32).tobytes()),
            ("blk.14.engram_embd.weight", [8, 4], 0, np.full(32, 2.5, dtype=np.float32).tobytes()),
        ]
        write_synthetic_gguf(self.engram, {"general.architecture": "deepseek41"}, e_tensors)

    def tearDown(self):
        self.tmp.cleanup()

    def test_balanced_20_20_multi_gguf_worker_loads_both_shards(self):
        lib = MockDsv4Lib()
        spec = f"{self.s0},{self.s1}"
        fds_before = set(os.listdir("/proc/self/fd"))
        buf = io.StringIO()
        with redirect_stdout(buf):
            h, hc, n_embd, engram_fd = pp.load_pp_stage(
                lib, spec, layer_start=20, layer_end=40,
                has_embed=0, has_head=1, max_ctx=4096,
            )
        fds_after = set(os.listdir("/proc/self/fd"))
        self.assertEqual(fds_before, fds_after, "load_pp_stage leaked a file descriptor")
        self.assertEqual((h, hc, n_embd, engram_fd), (0x1234, 4, 16, -1))

        # Globals: head loaded from stage1, embed skipped
        self.assertIn("output_norm.weight", lib.globals_loaded)
        self.assertIn("output.weight", lib.globals_loaded)
        self.assertNotIn("token_embd.weight", lib.globals_loaded)

        # Layers: L20..L29 from stage0 AND L30..L39 from stage1, L0..L19 skipped
        loaded_layers = {il for (il, _) in lib.layers_loaded}
        self.assertEqual(loaded_layers, set(range(20, 40)))
        self.assertIn((20, "indexer.attn_k.weight"), lib.layers_loaded)
        val_l20 = np.frombuffer(lib.layers_loaded[(20, "attn_norm.weight")], dtype=np.float32)[0]
        val_l35 = np.frombuffer(lib.layers_loaded[(35, "attn_norm.weight")], dtype=np.float32)[0]
        self.assertEqual(val_l20, 20.0)
        self.assertEqual(val_l35, 35.0)

        # V4.1 sparse metadata hook passed cleanly, and NO warning for kv_source-aligned split at L20
        self.assertEqual(len(lib.v41_sparse), 1)
        self.assertEqual(lib.v41_sparse[0][0], [2, 8, 14, 20])
        self.assertEqual(lib.v41_sparse[0][2], [2, 8, 14, 20, 24, 28, 32, 36])
        self.assertEqual(lib.v41_sparse[0][4:], (20, 2048, 8))
        self.assertNotIn("WARNING", buf.getvalue())

    def test_stage0_with_engram_and_unaligned_split_warning(self):
        lib0 = MockDsv4Lib()
        spec = f"{self.s0},{self.s1}"
        h, hc, n_embd, engram_fd = pp.load_pp_stage(
            lib0, spec, layer_start=0, layer_end=20,
            has_embed=1, has_head=0, max_ctx=4096, engram_gguf=str(self.engram),
        )
        try:
            self.assertGreaterEqual(engram_fd, 0)
            self.assertEqual(len(lib0.engram_cfg), 1)
            self.assertEqual(lib0.engram_cfg[0][2], [1, 14])
            self.assertIn("token_embd.weight", lib0.globals_loaded)
            self.assertNotIn("output.weight", lib0.globals_loaded)
            self.assertEqual({il for (il, _) in lib0.layers_loaded}, set(range(0, 20)))
        finally:
            if engram_fd >= 0:
                os.close(engram_fd)

        # Splitting at L30 cuts inside L20's kv_source group -> must emit a clear warning
        lib1 = MockDsv4Lib()
        buf = io.StringIO()
        with redirect_stdout(buf):
            pp.load_pp_stage(lib1, str(self.s1), layer_start=30, layer_end=40, has_embed=0, has_head=1)
        self.assertIn("WARNING: layer_start=30 splits inside kv_source group owned by L20", buf.getvalue())

    def test_tokenizer_resolves_across_multi_gguf_order(self):
        # Stage1 has no tokenizer KVs; Stage0 does. Both orders must succeed.
        for spec in (f"{self.s0},{self.s1}", f"{self.s1},{self.s0}"):
            toks, _, _, bos, eos, name = pp.load_gguf_tokenizer_meta(spec)
            self.assertEqual(toks, ["<bos>", "<eos>", "<pad>", "hello", "world", "!", "a", "b"])
            self.assertEqual((bos, eos), (0, 1))
            self.assertIn("1214", name)

    def test_tensor_nbytes_extended_types(self):
        self.assertEqual(pp.tensor_nbytes([128, 4], 26), 128 * 4 * 4)   # I32
        self.assertEqual(pp.tensor_nbytes([128, 4], 143), 4 * 28)       # PTQ1_0
        self.assertEqual(pp.tensor_nbytes([990910528], 150), 990910528) # LB2_BIN

    def test_v41_sparse_ctypes_c_abi_signature(self):
        """Ensure dsv4_configure_v41_sparse ctypes argtypes accept (c_int32*N) arrays cleanly."""
        captured = {}
        CB = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        )

        def _impl(h, kv_ptr, n_kv, idx_ptr, n_idx, cand_src, cand_topk, cand_bsz):
            captured["h"] = h
            captured["kv"] = [kv_ptr[i] for i in range(n_kv)]
            captured["idx"] = [idx_ptr[i] for i in range(n_idx)]
            captured["cand"] = (cand_src, cand_topk, cand_bsz)

        cb = CB(_impl)
        # Re-bind with c_void_p pointers exactly like bind_dsv4_lib() does on CDLL
        fn = ctypes.CFUNCTYPE(
            None,
            ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_void_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
        )(ctypes.cast(cb, ctypes.c_void_p).value)

        lib = MockDsv4Lib()
        lib.dsv4_configure_v41_sparse = fn
        pp.load_pp_stage(lib, f"{self.s0},{self.s1}", 20, 40, has_embed=0, has_head=1)
        self.assertEqual(captured["h"], 0x1234)
        self.assertEqual(captured["kv"], [2, 8, 14, 20])
        self.assertEqual(captured["idx"], [2, 8, 14, 20, 24, 28, 32, 36])
        self.assertEqual(captured["cand"], (20, 2048, 8))


class TestWireProtocolAndLongContextState(unittest.TestCase):
    def _start_mock_worker(self, worker_lib: MockDsv4Lib, has_head: int = 1):
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind(("127.0.0.1", 0))
        port = srv.getsockname()[1]
        srv.listen(4)
        received_packets: list[dict] = []
        stop_evt = threading.Event()

        def _serve():
            hc = worker_lib.hc
            hc_dim = worker_lib.hc_dim
            in_h_f32 = np.empty(hc_dim, dtype=np.float32)
            in_h_f16 = np.empty(hc_dim, dtype=np.uint16)
            in_pre = np.empty(hc, dtype=np.float32)
            out_tok = ctypes.c_int32(0)
            srv.settimeout(0.5)
            while not stop_evt.is_set():
                try:
                    conn, _ = srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                try:
                    while True:
                        hdr = pp.recv_exact(conn, 16)
                        slot, tid, pos, flags = struct.unpack("<4i", hdr)
                        if tid < 0:
                            return
                        comp_log = flags & 1
                        is_fp16 = bool(flags & 2)
                        h_bytes = hc_dim * (2 if is_fp16 else 4)
                        body = pp.recv_exact(conn, h_bytes + hc * 4)
                        if pos == 0:
                            pp._reset_slot(worker_lib, 0x2222, slot)
                        received_packets.append({
                            "slot": slot, "tid": tid, "pos": pos, "flags": flags,
                            "is_fp16": is_fp16, "body_len": len(body),
                        })
                        in_pre[:] = np.frombuffer(body[h_bytes:], dtype=np.float32)
                        if is_fp16:
                            in_h_f16[:] = np.frombuffer(body[:h_bytes], dtype=np.uint16)
                            rc = worker_lib.dsv4_pp_step_fp16(
                                0x2222, slot, tid, pos,
                                in_h_f16.ctypes.data, in_pre.ctypes.data,
                                0, 0, ctypes.byref(out_tok), comp_log,
                            )
                        else:
                            in_h_f32[:] = np.frombuffer(body[:h_bytes], dtype=np.float32)
                            rc = worker_lib.dsv4_pp_step_f32(
                                0x2222, slot, tid, pos,
                                in_h_f32.ctypes.data, in_pre.ctypes.data,
                                0, 0, ctypes.byref(out_tok), comp_log,
                            )
                        assert rc == 0
                        conn.sendall(struct.pack("<i", out_tok.value))
                except ConnectionError:
                    pass
                finally:
                    conn.close()

        th = threading.Thread(target=_serve, daemon=True)
        th.start()
        return srv, port, received_packets, stop_evt, th

    def test_f32_default_and_fp16_optin_wire_format(self):
        # Verify exact payload sizes for 552B dimensions (hc=4, n_embd=5120)
        h_f32 = np.zeros(4 * 5120, dtype=np.float32)
        h_f16 = np.zeros(4 * 5120, dtype=np.uint16)
        pre = np.zeros(4, dtype=np.float32)
        pkt_f32 = pp.pack_pp_request(0, 42, 300, comp_log=1, fp16=False, h_arr=h_f32, pre_arr=pre)
        pkt_f16 = pp.pack_pp_request(0, 42, 300, comp_log=1, fp16=True, h_arr=h_f16, pre_arr=pre)
        self.assertEqual(len(pkt_f32), 16 + 81920 + 16)
        self.assertEqual(len(pkt_f16), 16 + 40960 + 16)
        self.assertEqual(struct.unpack_from("<4i", pkt_f32, 0), (0, 42, 300, 1))
        self.assertEqual(struct.unpack_from("<4i", pkt_f16, 0), (0, 42, 300, 3))

        # Verify PpRemoteClient defaults to fp16=False (F32)
        coord_lib = MockDsv4Lib(hc=4, n_embd=16)
        worker_lib = MockDsv4Lib(hc=4, n_embd=16)
        srv, port, pkts, stop_evt, th = self._start_mock_worker(worker_lib)
        try:
            def _conn():
                s = socket.create_connection(("127.0.0.1", port), timeout=5)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return s

            cli_default = pp.PpRemoteClient(coord_lib, 0x1111, 4, 16, _conn)
            self.assertFalse(cli_default.fp16)
            tok_f32, _, _ = cli_default.step(0, 7, 0, 1)
            cli_default.close()

            self.assertEqual(pkts[-1]["flags"], 1)  # bit 1 (fp16) MUST be 0 by default!
            self.assertFalse(pkts[-1]["is_fp16"])
            self.assertEqual(pkts[-1]["body_len"], 4 * 16 * 4 + 4 * 4)
            # Confirm sub-FP16 precision survived F32 hop intact
            expected_h0 = 0.007  # tid=7 * 0.001
            self.assertAlmostEqual(float(worker_lib.steps[-1]["in_h"][0]), expected_h0, places=6)

            # Now verify opt-in fp16=True sets flags & 2 == 2
            cli_fp16 = pp.PpRemoteClient(coord_lib, 0x1111, 4, 16, _conn, fp16=True)
            self.assertTrue(cli_fp16.fp16)
            cli_fp16.step(0, 7, 0, 1)
            cli_fp16.close()
            self.assertEqual(pkts[-1]["flags"], 3)
            self.assertTrue(pkts[-1]["is_fp16"])
            self.assertEqual(pkts[-1]["body_len"], 4 * 16 * 2 + 4 * 4)
            self.assertGreaterEqual(tok_f32, 10)
        finally:
            stop_evt.set()
            srv.close()
            th.join(timeout=2)

    def test_long_context_pos_gt_128_slot_reset_and_pipelined_parity(self):
        prompt1 = [(i * 37 + 5) % 1000 for i in range(600)]  # crosses 128, 256, 421, 512!
        prompt2 = [(i * 19 + 3) % 1000 for i in range(200)]  # second request must reset slot at pos=0

        def _run_sequence(pipeline_prefill: bool):
            coord_lib = MockDsv4Lib(hc=4, n_embd=16)
            worker_lib = MockDsv4Lib(hc=4, n_embd=16)
            srv, port, pkts, stop_evt, th = self._start_mock_worker(worker_lib)
            try:
                def _conn():
                    s = socket.create_connection(("127.0.0.1", port), timeout=5)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    return s

                cli = pp.PpRemoteClient(coord_lib, 0x1111, 4, 16, _conn, fp16=False, pipeline_prefill=pipeline_prefill)
                tok1, pos1 = cli.prefill(0, prompt1)
                gen1 = [tok1]
                for _ in range(20):
                    tok1, _, _ = cli.step(0, tok1, pos1, 1)
                    pos1 += 1
                    gen1.append(tok1)

                tok2, pos2 = cli.prefill(0, prompt2)
                cli.close()
                return gen1, pos1, tok2, pos2, coord_lib, worker_lib, pkts
            finally:
                stop_evt.set()
                srv.close()
                th.join(timeout=2)

        g1_ser, p1_ser, t2_ser, p2_ser, c_ser, w_ser, pkts_ser = _run_sequence(pipeline_prefill=False)
        g1_pip, p1_pip, t2_pip, p2_pip, c_pip, w_pip, pkts_pip = _run_sequence(pipeline_prefill=True)

        # Bit-exact parity between pipelined and serial prefill across pos > 128 & multi-request reset!
        self.assertEqual(g1_pip, g1_ser)
        self.assertEqual((p1_pip, t2_pip, p2_pip), (p1_ser, t2_ser, p2_ser))
        self.assertEqual((p1_pip, p2_pip), (620, 200))

        # q4_slot_reset MUST fire on both coordinator and worker for each request (pos == 0)
        self.assertEqual(c_pip.resets, [0, 0])
        self.assertEqual(w_pip.resets, [0, 0])

        # Every pos 0..619 (req1) and 0..199 (req2) delivered in exact monotonic order with exact F32 pre_prev
        expected_pos = list(range(620)) + list(range(200))
        self.assertEqual([s["pos"] for s in c_pip.steps], expected_pos)
        self.assertEqual([s["pos"] for s in w_pip.steps], expected_pos)
        self.assertEqual([p["flags"] for p in pkts_pip[:600]], [0] * 599 + [1])
        self.assertEqual([p["flags"] for p in pkts_pip[600:620]], [1] * 20)
        self.assertEqual([p["flags"] for p in pkts_pip[620:]], [0] * 199 + [1])

        # Verify exact pre_prev values survived at pos=512 (well past 128!)
        st512 = w_pip.steps[512]
        self.assertAlmostEqual(float(st512["in_pre"][0]), 0.25 + 1e-5 * 512, places=6)
        self.assertAlmostEqual(float(st512["in_h"][0]), float(prompt1[512]) * 0.001 + 512 * 0.1234567, places=4)

    def test_pipelined_prefill_actually_overlaps_stage0_and_stage1(self):
        prompt = list(range(1, 25))
        delay = 0.008

        def _time_mode(pipeline_prefill: bool) -> float:
            coord_lib = MockDsv4Lib(hc=4, n_embd=16, stage_delay_s=delay)
            worker_lib = MockDsv4Lib(hc=4, n_embd=16, stage_delay_s=delay)
            srv, port, _, stop_evt, th = self._start_mock_worker(worker_lib)
            try:
                def _conn():
                    s = socket.create_connection(("127.0.0.1", port), timeout=5)
                    s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    return s

                cli = pp.PpRemoteClient(coord_lib, 0x1111, 4, 16, _conn, fp16=False, pipeline_prefill=pipeline_prefill)
                t0 = time.perf_counter()
                cli.prefill(0, prompt)
                dt = time.perf_counter() - t0
                cli.close()
                return dt
            finally:
                stop_evt.set()
                srv.close()
                th.join(timeout=2)

        dt_serial = _time_mode(False)
        dt_pipe = _time_mode(True)
        # 24 tokens * 2 * 8ms ~= 384ms serial vs ~208ms pipelined (>1.4x speedup easily)
        self.assertLess(dt_pipe, dt_serial * 0.78, f"pipelined ({dt_pipe:.3f}s) not meaningfully faster than serial ({dt_serial:.3f}s)")

    def test_idle_socket_reconnect_on_pos_zero(self):
        coord_lib = MockDsv4Lib(hc=4, n_embd=16)
        worker_lib = MockDsv4Lib(hc=4, n_embd=16)
        srv, port, pkts, stop_evt, th = self._start_mock_worker(worker_lib)
        conn_count = [0]
        try:
            def _conn():
                conn_count[0] += 1
                s = socket.create_connection(("127.0.0.1", port), timeout=5)
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                return s

            cli = pp.PpRemoteClient(coord_lib, 0x1111, 4, 16, _conn, fp16=False, pipeline_prefill=True)
            tok1, pos1 = cli.prefill(0, [10, 11, 12, 13])
            self.assertEqual(pos1, 4)
            # Simulate idle socket drop before next request
            cli.sock.close()
            tok2, pos2 = cli.prefill(0, [20, 21, 22, 23, 24])
            self.assertEqual(pos2, 5)
            self.assertEqual(conn_count[0], 2)
            self.assertEqual(worker_lib.resets, [0, 0])
            self.assertGreaterEqual(tok1, 10)
            self.assertGreaterEqual(tok2, 10)
            cli.close()
        finally:
            stop_evt.set()
            srv.close()
            th.join(timeout=2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
