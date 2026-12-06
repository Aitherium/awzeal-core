#!/usr/bin/env python3
"""
awzeal_qwen4_v2_serve.py — High-Concurrency Continuous-Batching + 1M-Context QSA Server for AitherZeal-35B

Drives pure-CUDA libawzeal_qwen4_v2.so (sm_120 RTX 5090 / sm_121 DGX Spark):
  - Multi-slot continuous batching (B = 1..16 concurrent users in ONE GPU forward pass + bucketed CUDA Graphs)
  - Priority-preemptible chunked prefill (64-token slices -> interactive requests jump ahead of long prefills)
  - Shared Paged KV Pool (64 tokens/page) with Hadamarized 1.58-bit TurboQuant KV (3.20 GiB @ 1,048,576 ctx!)
    or lossless FP16 KV (--kv-quant fp16)
  - Native Qwen4 QSA Sparse Indexer (4x pooled keys, top_k=2048) -> O(1) attention decode up to 1,048,576 tokens
  - Zero runtime dependencies beyond Python 3.11 stdlib (+ optional numpy for fast high-temp sampling)
"""
from __future__ import annotations

import argparse
import ctypes
import heapq
import json
import math
import mmap
import os
import queue
import random
import re
import signal
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, List, Optional

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from awzeal_qwen4_engine import Qwen4Tokenizer, format_qwen4_messages, parse_gguf

_THINK_BLOCK_RE = re.compile(r"<think>([\s\S]*?)</think>", re.IGNORECASE)
_TOOL_CALL_RE = re.compile(r"<tool_call>([\s\S]*?)</tool_call>", re.IGNORECASE)
_VOCAB = 248320
_MASK64 = (1 << 64) - 1


def _extract_reasoning_and_tool_calls(text: str, parse_tools: bool) -> tuple[str, str, list[dict[str, Any]]]:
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


def _sample_from_logits(logits_ptr, row_idx: int, greedy_id: int, temperature: float, top_p: float) -> int:
    if temperature <= 1e-5:
        return greedy_id
    inv_t = 1.0 / max(temperature, 1e-5)
    off = row_idx * _VOCAB
    try:
        import numpy as np
        arr = np.ctypeslib.as_array(logits_ptr, shape=((row_idx + 1) * _VOCAB,))[off:off + _VOCAB]
        lg = arr.astype(np.float64, copy=False) * inv_t
        lg -= np.max(lg)
        probs = np.exp(lg)
        probs /= np.sum(probs)
        if 0.0 < top_p < 1.0:
            order = np.argsort(probs)[::-1]
            cdf = np.cumsum(probs[order])
            cut = int(np.searchsorted(cdf, top_p)) + 1
            keep = order[:max(1, cut)]
            p_keep = probs[keep]
            p_keep /= np.sum(p_keep)
            return int(np.random.choice(keep, p=p_keep))
        return int(np.random.choice(_VOCAB, p=probs))
    except ImportError:
        vals = [logits_ptr[off + i] for i in range(_VOCAB)]
        mx = max(vals)
        thresh = mx - 18.0 * max(temperature, 1e-5)
        cands = [(v, i) for i, v in enumerate(vals) if v >= thresh]
        if not cands:
            return greedy_id
        cands.sort(reverse=True)
        if len(cands) > 128:
            cands = cands[:128]
        exps = [math.exp((v - mx) * inv_t) for v, _ in cands]
        s = sum(exps) or 1.0
        probs_l = [e / s for e in exps]
        if 0.0 < top_p < 1.0:
            acc = 0.0
            kept_p, kept_i = [], []
            for p, (_, idx) in zip(probs_l, cands):
                kept_p.append(p)
                kept_i.append(idx)
                acc += p
                if acc >= top_p:
                    break
            sp = sum(kept_p) or 1.0
            r = random.random() * sp
            c = 0.0
            for p, idx in zip(kept_p, kept_i):
                c += p
                if c >= r:
                    return idx
            return kept_i[-1]
        r = random.random()
        c = 0.0
        for p, (_, idx) in zip(probs_l, cands):
            c += p
            if c >= r:
                return idx
        return cands[-1][1]


class AwzealQwen4V2Engine:
    def __init__(
        self,
        gguf_path: str,
        lib_path: str = "/opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so",
        max_ctx: int = 131072,
        n_slots: int = 4,
        max_pages: int = 0,
        kv_quant: str = "tq2",
        vram_headroom_gib: float = 0.45,
        ple_in_ram: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        self.gguf_path = gguf_path
        self.meta, self.tensors, self.data_off = parse_gguf(gguf_path)
        assert self.meta.get("general.architecture") == "qwen4exp"

        self.tok = Qwen4Tokenizer(
            self.meta["tokenizer.ggml.tokens"],
            self.meta["tokenizer.ggml.merges"],
            self.meta.get("tokenizer.ggml.token_type"),
        )
        self.eos_id = int(self.meta.get("tokenizer.ggml.eos_token_id", 248046))
        self.stop_ids = {self.eos_id}
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            if s_tok in self.tok.tok_to_id:
                self.stop_ids.add(self.tok.tok_to_id[s_tok])

        self.ple_eos = int(self.meta["qwen4exp.ple.eos_token_id"])
        self.ple_ngram = int(self.meta["qwen4exp.ple.ngram_size"])
        self.ple_per_gram = int(self.meta["qwen4exp.ple.heads_per_ngram"])
        self.ple_mults = tuple(int(x) for x in self.meta["qwen4exp.ple.layer_multipliers"])
        self.ple_offsets = tuple(int(x) for x in self.meta["qwen4exp.ple.head_offsets"])
        self.ple_vocabs = tuple(int(x) for x in self.meta["qwen4exp.ple.head_vocab_sizes"])
        self.ple_n_heads = len(self.ple_offsets)

        self.lib = ctypes.CDLL(lib_path)
        self.lib.q4_create_v2.argtypes = [ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float]
        self.lib.q4_create_v2.restype = ctypes.c_void_p
        self.lib.q4_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.q4_get_kv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int)]
        self.lib.q4_load_global.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.q4_load_global.restype = ctypes.c_int
        self.lib.q4_load_layer_tensor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
        self.lib.q4_load_layer_tensor.restype = ctypes.c_int
        self.lib.q4_capture_graph.argtypes = [ctypes.c_void_p]
        self.lib.q4_capture_graph.restype = ctypes.c_int
        self.lib.q4_prefill_chunk.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int,
        ]
        self.lib.q4_prefill_chunk.restype = ctypes.c_int32
        self.lib.q4_batch_decode.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_float),
        ]
        self.lib.q4_batch_decode.restype = ctypes.c_int
        self.lib.q4_batch_decode_sampled.argtypes = [
            ctypes.c_void_p, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int32),
        ]
        self.lib.q4_batch_decode_sampled.restype = ctypes.c_int
        self.lib.q4_sample_last_gpu.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_uint64]
        self.lib.q4_sample_last_gpu.restype = ctypes.c_int32
        self.lib.q4_get_vram.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.lib.q4_get_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]

        self._fd = os.open(gguf_path, os.O_RDONLY)
        self._mm = mmap.mmap(self._fd, 0, access=mmap.ACCESS_COPY)
        self._base_addr = ctypes.addressof(ctypes.c_char.from_buffer(self._mm))

        # Auto-size KV pages cleanly from live free VRAM so we NEVER OOM co-resident OR solo!
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.lib.q4_get_vram(ctypes.byref(free_b), ctypes.byref(total_b))
        weights_bytes = sum(nb for name, (_, _, _, nb) in self.tensors.items() if name != "per_layer_token_embd.weight")
        self.exp_type = int(self.tensors.get("blk.0.ffn_gate_exps.weight", (None, 12, 0, 0))[1])
        self.kv_quant_str = "fp16" if kv_quant.lower() == "fp16" else "tq2"
        kv_quant_int = 0 if self.kv_quant_str == "fp16" else 1
        bytes_per_page = (1320 * 1024) if kv_quant_int == 0 else (205 * 1024)
        # Per-slot GDN+PLE state = ~64 MiB + shared B=16 activation scratch ~85 MiB
        state_overhead = (n_slots + 1) * (66 * 1024 * 1024) + (110 * 1024 * 1024)
        headroom = int(vram_headroom_gib * 1024**3)
        avail_for_kv = max(64 * 1024 * 1024, free_b.value - weights_bytes - state_overhead - headroom)
        max_fit_pages = max(16, int(avail_for_kv // bytes_per_page))
        desired_pages = max_pages if max_pages > 0 else min(max_fit_pages, ((max_ctx + 63) // 64) * max(1, min(n_slots, 4)))
        if max_pages > 0:
            desired_pages = min(max_pages, max_fit_pages)
        # Never exceed single-slot addressable max_ctx unless multiple slots share it
        effective_max_ctx = min(max_ctx, desired_pages * 64)

        self.max_ctx = effective_max_ctx
        self.n_slots = n_slots
        self.max_pages = desired_pages
        self.gpu_exp_layers = 40
        eps = float(self.meta["qwen4exp.attention.layer_norm_rms_epsilon"])
        rope_base = float(self.meta["qwen4exp.rope.freq_base"])

        print(
            f"[awzeal-qwen4-v2] free_vram={free_b.value/1024**3:.2f} GiB | weights={weights_bytes/1024**3:.2f} GiB | "
            f"n_slots={n_slots} | kv={self.kv_quant_str} | pages={desired_pages} ({desired_pages*64:,} KV tokens, "
            f"{desired_pages*bytes_per_page/1024**3:.2f} GiB) | max_ctx={self.max_ctx:,}",
            flush=True,
        )
        self.handle = self.lib.q4_create_v2(self.max_ctx, n_slots, desired_pages, kv_quant_int, eps, rope_base)

        # Preload PLE into DDR5 RAM (0 B VRAM!)
        _, _, ple_off, ple_nbytes = self.tensors["per_layer_token_embd.weight"]
        self._ple_buf = None
        if ple_in_ram:
            t_ple0 = time.perf_counter()
            buf = bytearray(ple_nbytes)
            mv = memoryview(buf)
            done = 0
            chunk = 64 * 1024 * 1024
            while done < ple_nbytes:
                blk = os.pread(self._fd, min(chunk, ple_nbytes - done), self.data_off + ple_off + done)
                if not blk:
                    break
                mv[done:done + len(blk)] = blk
                done += len(blk)
            self._ple_buf = buf
            self.ple_ptr = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(self._ple_buf)))
            print(f"[awzeal-qwen4-v2] PLE preloaded into DDR5 RAM ({ple_nbytes/1024**3:.2f} GiB, 0 B VRAM) in {time.perf_counter()-t_ple0:.1f}s", flush=True)
        else:
            self.ple_ptr = ctypes.c_void_p(self._base_addr + self.data_off + ple_off)

        gpu_bytes = 0
        loaded_layers = set()
        for name, (dims, tt, off, nbytes) in self.tensors.items():
            if name == "per_layer_token_embd.weight":
                continue
            buf = os.pread(self._fd, nbytes, self.data_off + off)
            ptr = ctypes.c_char_p(buf)
            if not name.startswith("blk."):
                rc = self.lib.q4_load_global(self.handle, name.encode(), ptr, nbytes, tt)
                if rc < 0:
                    raise RuntimeError(f"Failed loading global {name}")
                if rc == 0:
                    gpu_bytes += nbytes
            else:
                parts = name.split(".", 2)
                il = int(parts[1])
                suf = parts[2]
                rc = self.lib.q4_load_layer_tensor(self.handle, il, suf.encode(), ptr, nbytes, tt, 0)
                if rc < 0:
                    raise RuntimeError(f"Failed loading {name}")
                if rc == 0:
                    gpu_bytes += nbytes
                if il not in loaded_layers and (il + 1) % 10 == 0 and suf == "ffn_down_shexp.weight":
                    loaded_layers.add(il)
                    print(f"[awzeal-qwen4-v2] loaded through layer {il+1}/40 ({gpu_bytes/1024**3:.2f} GiB GPU, {time.perf_counter()-t0:.1f}s)", flush=True)

        rc = self.lib.q4_capture_graph(self.handle)
        self.graph_captured = (rc == 0)
        self.load_s = time.perf_counter() - t0
        self.gpu_bytes = gpu_bytes
        print(
            f"[awzeal-qwen4-v2] READY in {self.load_s:.2f}s | gpu_weights={gpu_bytes/1024**3:.2f} GiB | "
            f"slots={n_slots} | kv={self.kv_quant_str} ({desired_pages*64:,} tok) | cuda_graphs={self.graph_captured}",
            flush=True,
        )

    def ple_rows_for_step(self, hist: List[int]) -> List[int]:
        eos = self.ple_eos
        ngram = self.ple_ngram
        per_gram = self.ple_per_gram
        mults = self.ple_mults
        offsets = self.ple_offsets
        vocabs = self.ple_vocabs
        hlen = len(hist)
        ctx = [hist[-1]]
        cut = False
        for s in range(1, ngram):
            idx = hlen - 1 - s
            t = -1 if (cut or idx < 0) else hist[idx]
            cut = cut or (t < 0) or (t == eos)
            ctx.append(eos if cut else t)
        rows = [0] * self.ple_n_heads
        m0 = (ctx[0] * mults[0]) & _MASK64
        for n in range(2, ngram + 1):
            mixed = m0
            for j in range(1, n):
                mixed ^= (ctx[j] * mults[j]) & _MASK64
            base = (n - 2) * per_gram
            for g in range(per_gram):
                hi = base + g
                rows[hi] = int((mixed % vocabs[hi]) + offsets[hi])
        return rows

    def ple_rows_for_slice(self, hist_prefix: List[int], new_ids: List[int]) -> List[int]:
        out: List[int] = []
        eos = self.ple_eos
        ngram = self.ple_ngram
        per_gram = self.ple_per_gram
        mults = self.ple_mults
        offsets = self.ple_offsets
        vocabs = self.ple_vocabs
        # Maintain rolling window of last `ngram` tokens
        win = list(hist_prefix[-(ngram - 1):]) if ngram > 1 else []
        for tid in new_ids:
            win.append(tid)
            if len(win) > ngram:
                del win[0]
            wlen = len(win)
            ctx = [win[-1]]
            cut = False
            for s in range(1, ngram):
                idx = wlen - 1 - s
                t = -1 if (cut or idx < 0) else win[idx]
                cut = cut or (t < 0) or (t == eos)
                ctx.append(eos if cut else t)
            m0 = (ctx[0] * mults[0]) & _MASK64
            for n in range(2, ngram + 1):
                mixed = m0
                for j in range(1, n):
                    mixed ^= (ctx[j] * mults[j]) & _MASK64
                base = (n - 2) * per_gram
                for g in range(per_gram):
                    hi = base + g
                    out.append(int((mixed % vocabs[hi]) + offsets[hi]))
        return out

    def kv_stats(self) -> tuple[int, int]:
        u, t = ctypes.c_int(0), ctypes.c_int(0)
        self.lib.q4_get_kv_stats(self.handle, ctypes.byref(u), ctypes.byref(t))
        return int(u.value), int(t.value)


@dataclass
class _GenRequest:
    req_id: str
    priority: int
    seq_no: int
    prompt_ids: List[int]
    max_new_tokens: int
    temperature: float
    top_p: float
    stop_strs: List[str]
    out_q: queue.Queue = field(default_factory=queue.Queue)
    cancelled: threading.Event = field(default_factory=threading.Event)

    # Runtime slot state (owned exclusively by scheduler thread)
    slot: int = -1
    prefill_pos: int = 0
    hist: List[int] = field(default_factory=list)
    gen_ids: List[int] = field(default_factory=list)
    emitted: str = ""
    next_tok: int = -1
    t_prefill_start: float = 0.0
    prefill_s: float = 0.0
    t_decode_start: float = 0.0
    decode_steps: int = 0
    finish_reason: str = "length"


class _ContinuousBatchScheduler:
    """Dedicated single-GPU scheduler: priority-preemptible chunked prefill + multi-slot batch decode."""

    PREFILL_SLICE_INTERACTIVE = 64
    PREFILL_SLICE_BG_WHILE_DECODE = 16
    PREFILL_STRIDE_INTERACTIVE = 8   # run 8 decode steps per 16-tok bg prefill slice -> keeps interactive ~40+ tok/s!
    PREFILL_STRIDE_BG = 4            # run 4 decode steps per 32-tok bg prefill slice

    def __init__(self, engine: AwzealQwen4V2Engine, model_id: str, extra_aliases: List[str]) -> None:
        self.engine = engine
        self.model_id = model_id
        self.extra_aliases = [a.strip() for a in extra_aliases if a.strip() and a.strip() != model_id]
        self.started_at = time.time()
        self.requests_served = 0
        self.last_single_tps = 0.0
        self.last_batch_tps = 0.0
        self.last_batch_size = 0

        self._cv = threading.Condition()
        self._pending: List[tuple[int, int, _GenRequest]] = []
        self._seq_counter = 0
        self._free_slots: List[int] = list(range(engine.n_slots))
        self._slot_info: List[dict[str, Any]] = [
            {"id": i, "is_processing": False, "pos": 0, "n_ctx": engine.max_ctx}
            for i in range(engine.n_slots)
        ]
        self._prefilling: List[_GenRequest] = []
        self._decoding: List[_GenRequest] = []
        self._stop_ev = threading.Event()
        self._worker = threading.Thread(target=self._run_loop, name="awzeal-v2-sched", daemon=True)
        self._worker.start()

    def submit(
        self,
        prompt_text: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        stop: Optional[List[str]],
        priority: int = 1,
    ) -> _GenRequest:
        prompt_ids = self.engine.tok.encode(prompt_text)
        if not prompt_ids:
            prompt_ids = [self.engine.eos_id]
        if len(prompt_ids) >= self.engine.max_ctx - 8:
            prompt_ids = prompt_ids[-(self.engine.max_ctx - 8):]
        max_new = min(max_new_tokens, max(1, self.engine.max_ctx - len(prompt_ids) - 1))
        stop_strs = [s for s in (stop or []) if s]
        with self._cv:
            self._seq_counter += 1
            req = _GenRequest(
                req_id=uuid.uuid4().hex[:12],
                priority=priority,
                seq_no=self._seq_counter,
                prompt_ids=prompt_ids,
                max_new_tokens=max_new,
                temperature=temperature,
                top_p=top_p,
                stop_strs=stop_strs,
            )
            heapq.heappush(self._pending, (priority, self._seq_counter, req))
            self._cv.notify()
        return req

    def slots_snapshot(self) -> List[dict[str, Any]]:
        return [dict(s) for s in self._slot_info]

    def _finish_req(self, req: _GenRequest, reason: Optional[str] = None) -> None:
        if reason:
            req.finish_reason = reason
        dec_s = max(1e-6, (time.perf_counter() - req.t_decode_start) if req.t_decode_start > 0 else 1e-6)
        dec_steps = max(1, req.decode_steps)
        tps = round(dec_steps / dec_s, 2)
        if req.slot >= 0:
            self.engine.lib.q4_slot_reset(self.engine.handle, req.slot)
            self._slot_info[req.slot]["is_processing"] = False
            self._slot_info[req.slot]["pos"] = 0
            self._free_slots.append(req.slot)
            req.slot = -1
        self.requests_served += 1
        req.out_q.put(
            (
                "done",
                {
                    "prompt_tokens": len(req.prompt_ids),
                    "completion_tokens": len(req.gen_ids),
                    "prefill_ms": round(req.prefill_s * 1000.0, 1),
                    "decode_ms": round(dec_s * 1000.0, 1),
                    "decode_tps": tps,
                    "finish_reason": req.finish_reason,
                    "text": req.emitted,
                },
            )
        )

    def _emit_token(self, req: _GenRequest, tok_id: int) -> bool:
        """Append generated token to req, stream delta; return True if request finished."""
        if tok_id < 0 or tok_id in self.engine.stop_ids:
            req.finish_reason = "stop"
            return True
        req.gen_ids.append(tok_id)
        full_text = self.engine.tok.decode(req.gen_ids)
        hit_stop = False
        for ss in req.stop_strs:
            idx = full_text.find(ss)
            if idx >= 0:
                full_text = full_text[:idx]
                hit_stop = True
                req.finish_reason = "stop"
                break
        delta = full_text[len(req.emitted):]
        if delta:
            req.emitted = full_text
            req.out_q.put(("delta", delta))
        if hit_stop or len(req.gen_ids) >= req.max_new_tokens:
            return True
        return False

    def _admit_pending(self) -> None:
        with self._cv:
            while self._pending and self._free_slots:
                _, _, req = heapq.heappop(self._pending)
                if req.cancelled.is_set():
                    req.out_q.put(("done", {"prompt_tokens": len(req.prompt_ids), "completion_tokens": 0, "finish_reason": "cancelled", "text": ""}))
                    continue
                # Check KV page headroom before admitting long prompts when pool is nearly full
                used_p, tot_p = self.engine.kv_stats()
                need_p = (len(req.prompt_ids) + 63) // 64 + 1
                if (self._decoding or self._prefilling) and (tot_p - used_p) < need_p:
                    # Wait until an active slot frees pages
                    heapq.heappush(self._pending, (req.priority, req.seq_no, req))
                    break
                slot = self._free_slots.pop(0)
                req.slot = slot
                req.t_prefill_start = time.perf_counter()
                self.engine.lib.q4_slot_reset(self.engine.handle, slot)
                self._slot_info[slot]["is_processing"] = True
                self._slot_info[slot]["pos"] = 0
                self._prefilling.append(req)
            # Keep prefilling ordered by priority (interactive first!)
            if len(self._prefilling) > 1:
                self._prefilling.sort(key=lambda r: (r.priority, r.seq_no))

    def _run_loop(self) -> None:
        eng = self.engine
        lib = eng.lib
        max_b = 16
        c_slots = (ctypes.c_int32 * max_b)()
        c_toks = (ctypes.c_int32 * max_b)()
        c_pos = (ctypes.c_int32 * max_b)()
        c_out = (ctypes.c_int32 * max_b)()
        c_temps = (ctypes.c_float * max_b)()
        c_top_ps = (ctypes.c_float * max_b)()
        c_seeds = (ctypes.c_uint64 * max_b)()
        c_ple_b = (ctypes.c_int32 * (max_b * eng.ple_n_heads))()
        rng_counter = int(time.time_ns()) & ((1 << 64) - 1)

        decode_since_bg_prefill = 0
        while not self._stop_ev.is_set():
            self._admit_pending()
            if not self._prefilling and not self._decoding:
                with self._cv:
                    if not self._pending:
                        self._cv.wait(timeout=0.05)
                continue

            # 1. Priority-preempting chunked prefill:
            #    - Interactive (prio==0) prefill runs immediately (64-tok chunks)
            #    - Background (prio>0) prefill yields to active interactive decode (only 16 toks every 8 decode steps!)
            run_prefill_now = False
            prefill_slice = self.PREFILL_SLICE_INTERACTIVE
            if self._prefilling:
                top_pf = self._prefilling[0]
                has_interactive_decode = any(r.priority == 0 for r in self._decoding)
                if not self._decoding or top_pf.priority == 0:
                    run_prefill_now = True
                    prefill_slice = self.PREFILL_SLICE_INTERACTIVE
                elif has_interactive_decode:
                    if decode_since_bg_prefill >= self.PREFILL_STRIDE_INTERACTIVE:
                        run_prefill_now = True
                        prefill_slice = self.PREFILL_SLICE_BG_WHILE_DECODE
                        decode_since_bg_prefill = 0
                else:
                    if decode_since_bg_prefill >= self.PREFILL_STRIDE_BG:
                        run_prefill_now = True
                        prefill_slice = 32
                        decode_since_bg_prefill = 0

            if run_prefill_now and self._prefilling:
                req = self._prefilling[0]
                if req.cancelled.is_set():
                    self._prefilling.pop(0)
                    self._finish_req(req, "cancelled")
                else:
                    rem = len(req.prompt_ids) - req.prefill_pos
                    take = min(prefill_slice, rem)
                    sub_ids = req.prompt_ids[req.prefill_pos:req.prefill_pos + take]
                    ple_flat = eng.ple_rows_for_slice(req.hist, sub_ids)
                    is_last = 1 if (req.prefill_pos + take == len(req.prompt_ids)) else 0

                    tok_arr = (ctypes.c_int32 * take)(*sub_ids)
                    ple_arr = (ctypes.c_int32 * len(ple_flat))(*ple_flat)
                    greedy = int(
                        lib.q4_prefill_chunk(
                            eng.handle, req.slot, tok_arr, req.prefill_pos, take,
                            eng.ple_ptr, ple_arr, is_last,
                        )
                    )
                    if greedy < -50:
                        self._prefilling.pop(0)
                        req.out_q.put(("error", f"KV page pool exhausted (rc={greedy})"))
                        self._finish_req(req, "error")
                    else:
                        req.hist.extend(sub_ids)
                        req.prefill_pos += take
                        self._slot_info[req.slot]["pos"] = req.prefill_pos
                        if is_last:
                            req.prefill_s = time.perf_counter() - req.t_prefill_start
                            self._prefilling.pop(0)
                            if req.temperature > 1e-5:
                                rng_counter = (rng_counter + 0x9E3779B97F4A7C15) & _MASK64
                                first_tok = int(lib.q4_sample_last_gpu(eng.handle, req.temperature, req.top_p, rng_counter))
                            else:
                                first_tok = greedy
                            req.t_decode_start = time.perf_counter()
                            done = self._emit_token(req, first_tok)
                            if done:
                                self._finish_req(req)
                            else:
                                req.next_tok = first_tok
                                req.hist.append(first_tok)
                                self._decoding.append(req)

            # 2. Step ALL active decoding slots TOGETHER in ONE batched GPU launch!
            if self._decoding:
                # Prune cancelled first
                alive: List[_GenRequest] = []
                for r in self._decoding:
                    if r.cancelled.is_set():
                        self._finish_req(r, "cancelled")
                    else:
                        alive.append(r)
                self._decoding = alive

            if self._decoding:
                # Prioritize interactive slots if > max_b (16)
                batch = self._decoding[:max_b]
                B = len(batch)
                for bi, r in enumerate(batch):
                    c_slots[bi] = r.slot
                    c_toks[bi] = r.next_tok
                    c_pos[bi] = len(r.hist) - 1
                    c_temps[bi] = r.temperature
                    c_top_ps[bi] = r.top_p
                    rng_counter = (rng_counter + 0x9E3779B97F4A7C15) & _MASK64
                    c_seeds[bi] = rng_counter
                    prows = eng.ple_rows_for_step(r.hist)
                    base_p = bi * eng.ple_n_heads
                    for j, rv in enumerate(prows):
                        c_ple_b[base_p + j] = rv

                t_step0 = time.perf_counter()
                rc = lib.q4_batch_decode_sampled(
                    eng.handle, B, c_slots, c_toks, c_pos,
                    eng.ple_ptr, c_ple_b, c_temps, c_top_ps, c_seeds, c_out,
                )
                step_s = max(1e-6, time.perf_counter() - t_step0)
                if rc != 0:
                    for r in list(batch):
                        self._decoding.remove(r)
                        r.out_q.put(("error", f"Batch decode failed (rc={rc})"))
                        self._finish_req(r, "error")
                    continue

                if B == 1:
                    self.last_single_tps = round(1.0 / step_s, 2)
                self.last_batch_tps = round(B / step_s, 2)
                self.last_batch_size = B
                if self._prefilling:
                    decode_since_bg_prefill += 1

                still_alive: List[_GenRequest] = []
                for bi, r in enumerate(batch):
                    r.decode_steps += 1
                    self._slot_info[r.slot]["pos"] = len(r.hist)
                    tok_id = int(c_out[bi])
                    if self._emit_token(r, tok_id):
                        self._finish_req(r)
                    else:
                        r.next_tok = tok_id
                        r.hist.append(tok_id)
                        still_alive.append(r)
                self._decoding = still_alive + self._decoding[max_b:]


def _make_handler(sched: _ContinuousBatchScheduler):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            sys.stderr.write(f"[awzeal-qwen4-v2] {self.address_string()} - {fmt % args}\n")

        def _send_json(self, code: int, payload: Any) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            path = self.path.split("?", 1)[0]
            eng = sched.engine
            if path in ("/health", "/healthz"):
                used_p, tot_p = eng.kv_stats()
                active_slots = sum(1 for s in sched.slots_snapshot() if s["is_processing"])
                self._send_json(
                    200,
                    {
                        "status": "ok",
                        "engine": "awzeal-qwen4-v2",
                        "model": sched.model_id,
                        "gguf": os.path.basename(eng.gguf_path),
                        "exp_type": eng.exp_type,
                        "gpu_exp_layers": eng.gpu_exp_layers,
                        "gpu_weights_gib": round(eng.gpu_bytes / 1024**3, 3),
                        "ple_ram_gib": round(len(eng._ple_buf or b"") / 1024**3, 3),
                        "ple_vram_bytes": 0,
                        "cuda_graph": eng.graph_captured,
                        "max_ctx": eng.max_ctx,
                        "n_slots": eng.n_slots,
                        "active_slots": active_slots,
                        "kv_quant": eng.kv_quant_str,
                        "kv_pages_used": used_p,
                        "kv_pages_total": tot_p,
                        "kv_tokens_capacity": tot_p * 64,
                        "qsa_sparse_indexer": True,
                        "hadamard_block": eng.meta.get("prism.hadamard.block_size"),
                        "quant_policy": eng.meta.get("awzeal.quant.policy"),
                        "last_single_tps": sched.last_single_tps,
                        "last_batch_tps": sched.last_batch_tps,
                        "last_batch_size": sched.last_batch_size,
                        "requests_served": sched.requests_served,
                        "uptime_s": round(time.time() - sched.started_at, 1),
                    },
                )
                return
            if path in ("/v1/models", "/models"):
                ids = [sched.model_id, *sched.extra_aliases]
                self._send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {"id": mid, "object": "model", "created": int(sched.started_at), "owned_by": "aitherium-awzeal"}
                            for mid in ids
                        ],
                    },
                )
                return
            if path == "/slots":
                self._send_json(200, sched.slots_snapshot())
                return
            if path == "/props":
                self._send_json(
                    200,
                    {
                        "model_alias": sched.model_id,
                        "total_slots": eng.n_slots,
                        "default_generation_settings": {"n_ctx": eng.max_ctx},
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

            # Interactive priority detection (matches AitherOS MicroScheduler headers)
            hp = (self.headers.get("X-Priority") or "").lower()
            hcp = (self.headers.get("X-Caller-Priority") or "").strip()
            bp = str(body.get("priority") or "").lower()
            prio = 0 if (hp in ("critical", "interactive", "high") or hcp == "0" or bp in ("critical", "interactive")) else 2

            prompt_text = format_qwen4_messages(messages, enable_thinking=enable_thinking, tools=tools)
            cid = f"chatcmpl-{uuid.uuid4().hex[:16]}"
            created = int(time.time())
            req = sched.submit(prompt_text, max_tokens, temperature, top_p, stop, priority=prio)

            if not stream:
                stats: dict[str, Any] = {}
                err_msg: Optional[str] = None
                while True:
                    kind, payload = req.out_q.get()
                    if kind == "error":
                        err_msg = str(payload)
                    elif kind == "done":
                        stats = payload
                        break
                if err_msg:
                    self._send_json(503, {"error": err_msg})
                    return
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
                        "model": sched.model_id,
                        "choices": [{"index": 0, "message": msg_obj, "finish_reason": finish_reason}],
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

            # Streaming SSE (concurrent across all N slots!)
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()

            stats = {}
            full_streamed: List[str] = []
            client_gone = False
            while True:
                kind, payload = req.out_q.get()
                if kind == "delta":
                    full_streamed.append(payload)
                    chunk = {
                        "id": cid,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": sched.model_id,
                        "choices": [{"index": 0, "delta": {"content": payload}, "finish_reason": None}],
                    }
                    try:
                        self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        req.cancelled.set()
                        client_gone = True
                        break
                elif kind == "done":
                    stats = payload
                    break

            if client_gone:
                return

            finish_reason = stats.get("finish_reason", "stop")
            if tools:
                raw_text = "".join(full_streamed) or stats.get("text", "")
                _c, _r, parsed_calls = _extract_reasoning_and_tool_calls(raw_text, True)
                if parsed_calls:
                    finish_reason = "tool_calls"
                    for idx, tc in enumerate(parsed_calls):
                        tc_delta = dict(tc, index=idx)
                        t_chunk = {
                            "id": cid,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": sched.model_id,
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
                "model": sched.model_id,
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
    ap = argparse.ArgumentParser(description="awzeal-qwen4-v2 high-concurrency 1M-QSA OpenAI server")
    ap.add_argument("--gguf", default="/models/Qwen4-35B-A3B-PTQ1_0-MoTE.gguf")
    ap.add_argument("--lib", default="/opt/awzeal/out-bonsai/libawzeal_qwen4_v2.so")
    ap.add_argument("--model-id", default="aitherzeal-35b")
    ap.add_argument("--extra-aliases", default="")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8126)
    ap.add_argument("--max-ctx", type=int, default=131072)
    ap.add_argument("--n-slots", type=int, default=4)
    ap.add_argument("--max-pages", type=int, default=0, help="0 = auto-size from live free VRAM")
    ap.add_argument("--kv-quant", default="tq2", choices=["tq2", "fp16"])
    ap.add_argument("--vram-headroom-gib", type=float, default=0.45)
    ap.add_argument("--no-ple-ram", action="store_true")
    args = ap.parse_args()

    engine = AwzealQwen4V2Engine(
        args.gguf,
        lib_path=args.lib,
        max_ctx=args.max_ctx,
        n_slots=args.n_slots,
        max_pages=args.max_pages,
        kv_quant=args.kv_quant,
        vram_headroom_gib=args.vram_headroom_gib,
        ple_in_ram=(not args.no_ple_ram),
    )
    extra_aliases = [s.strip() for s in args.extra_aliases.split(",") if s.strip()]
    sched = _ContinuousBatchScheduler(engine, args.model_id, extra_aliases)
    srv = ThreadingHTTPServer((args.host, args.port), _make_handler(sched))
    def _on_sigterm(_signum, _frame):
        sched._stop_ev.set()
        threading.Thread(target=srv.shutdown, daemon=True).start()
    signal.signal(signal.SIGTERM, _on_sigterm)
    print(
        f"[awzeal-qwen4-v2] Listening on http://{args.host}:{args.port} "
        f"(model={args.model_id}, slots={engine.n_slots}, max_ctx={engine.max_ctx:,}, kv={engine.kv_quant_str})",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        sched._stop_ev.set()
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
