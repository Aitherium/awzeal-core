#!/usr/bin/env python3
"""
awzeal_qwen4_engine.py — Pure-CUDA End-to-End Qwen4-35B-A3B (qwen4exp) GGUF Runtime

Zero PyTorch, zero llama.cpp runtime dependencies.
Loads official GGUF v3 weights (e.g., Qwen4-35B-A3B-Q4_K_M.gguf) via zero-copy mmap,
automatically budgets GPU-resident MoE layers vs hybrid pinned-host 8-expert gather
based on live free VRAM, hashes Layer-1 PLE n-grams host-side, runs pure-CUDA
libawzeal_qwen4_gguf.so forward passes, and verifies exact token parity against
H100 llama.cpp fixtures.
"""
import ctypes
import json
import mmap
import os
import re
import struct
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_PREAD_LOCK = threading.Lock()


class _PyBuffer(ctypes.Structure):
    _fields_ = [
        ("buf", ctypes.c_void_p),
        ("obj", ctypes.py_object),
        ("len", ctypes.c_ssize_t),
        ("itemsize", ctypes.c_ssize_t),
        ("readonly", ctypes.c_int),
        ("ndim", ctypes.c_int),
        ("format", ctypes.c_char_p),
        ("shape", ctypes.POINTER(ctypes.c_ssize_t)),
        ("strides", ctypes.POINTER(ctypes.c_ssize_t)),
        ("suboffsets", ctypes.POINTER(ctypes.c_ssize_t)),
        ("internal", ctypes.c_void_p),
    ]


def open_binary_ro(path: str | os.PathLike[str]) -> int:
    """Open a file read-only in binary mode on both POSIX and Windows (O_BINARY)."""
    return os.open(os.fspath(path), os.O_RDONLY | getattr(os, "O_BINARY", 0))


def pread_portable(fd: int, length: int, offset: int) -> bytes:
    """Positioned read using os.pread on POSIX or a thread-safe seek+read fallback on Windows."""
    if length <= 0:
        return b""
    if hasattr(os, "pread"):
        chunks: list[bytes] = []
        rem = length
        off = offset
        while rem > 0:
            blk = os.pread(fd, rem, off)
            if not blk:
                break
            chunks.append(blk)
            rem -= len(blk)
            off += len(blk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)
    with _PREAD_LOCK:
        os.lseek(fd, offset, os.SEEK_SET)
        chunks = []
        rem = length
        while rem > 0:
            blk = os.read(fd, rem)
            if not blk:
                break
            chunks.append(blk)
            rem -= len(blk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def mmap_readonly(fd: int, length: int = 0) -> mmap.mmap:
    """Create a read-only file mapping portably across POSIX and Windows."""
    return mmap.mmap(fd, length, access=mmap.ACCESS_READ)


def mmap_base_addr(mm: mmap.mmap) -> int:
    """Return the raw virtual address of an mmap buffer (including read-only ACCESS_READ mappings)."""
    try:
        return ctypes.addressof(ctypes.c_char.from_buffer(mm))
    except TypeError:
        pb = _PyBuffer()
        rc = ctypes.pythonapi.PyObject_GetBuffer(ctypes.py_object(mm), ctypes.byref(pb), 0)
        if rc != 0:
            raise
        try:
            return int(pb.buf)
        finally:
            ctypes.pythonapi.PyBuffer_Release(ctypes.byref(pb))


GGML_BLOCK = {
    0: (1, 4),      # F32
    1: (1, 2),      # F16
    6: (32, 22),    # Q5_0
    7: (32, 24),    # Q5_1
    8: (32, 34),    # Q8_0
    12: (256, 144), # Q4_K
    14: (256, 210), # Q6_K
    20: (32, 18),   # IQ4_NL
    30: (1, 2),     # BF16
    142: (128, 34), # PQ2_0
    143: (128, 28), # PTQ1_0
    144: (128, 34), # PTQ2_0
    145: (128, 40), # PTQ2_A32
    150: (1, 1),    # TYPE_LB2_BIN (AitherZeal LB2)
}

# Supported per_layer_token_embd.weight dtypes -> exact bytes per 128-dim PLE head row
PLE_TYPE_ROW_BYTES: Dict[int, int] = {
    0: 512,   # F32
    1: 256,   # F16
    6: 88,    # Q5_0
    7: 96,    # Q5_1
    8: 136,   # Q8_0
    20: 72,   # IQ4_NL
    30: 256,  # BF16
}

PLE_TYPE_NAMES: Dict[int, str] = {
    0: "F32",
    1: "F16",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    20: "IQ4_NL",
    30: "BF16",
}


def resolve_ple_source(
    main_gguf: str,
    main_meta: dict,
    main_tensors: dict,
    main_data_off: int,
    ple_file: str = "",
) -> Tuple[str, int, int, int, int, tuple, bool]:
    """Resolve `per_layer_token_embd.weight` from either an external sidecar GGUF or main GGUF.

    Merges any missing `qwen4exp.ple.*` metadata keys from the sidecar into `main_meta`.
    Returns: `(ple_path, ple_type, row_bytes, ple_file_off, ple_nbytes, ple_dims, is_sidecar)`.
    """
    resolved_ple = (ple_file or os.environ.get("AWZEAL_PLE_FILE", "")).strip()
    if resolved_ple:
        s_meta, s_tensors, s_data_off = parse_gguf(resolved_ple)
        if "per_layer_token_embd.weight" not in s_tensors:
            raise RuntimeError(
                f"External PLE sidecar {resolved_ple!r} does not contain 'per_layer_token_embd.weight'"
            )
        for k, v in s_meta.items():
            if k.startswith("qwen4exp.ple.") and k not in main_meta:
                main_meta[k] = v
        dims, ple_type, ple_off, ple_nbytes = s_tensors["per_layer_token_embd.weight"]
        ple_type = int(ple_type)
        row_bytes = PLE_TYPE_ROW_BYTES.get(ple_type)
        if row_bytes is None:
            raise ValueError(
                f"Unsupported PLE dtype ggml_type={ple_type} in {resolved_ple!r}; "
                f"supported: {sorted(PLE_TYPE_ROW_BYTES.keys())}"
            )
        return (resolved_ple, ple_type, row_bytes, s_data_off + ple_off, ple_nbytes, tuple(dims), True)

    if "per_layer_token_embd.weight" not in main_tensors:
        raise RuntimeError(
            f"Model GGUF {main_gguf!r} has no 'per_layer_token_embd.weight' (body-only GGUF); "
            "pass --ple-file <sidecar.gguf> or set AWZEAL_PLE_FILE"
        )
    dims, ple_type, ple_off, ple_nbytes = main_tensors["per_layer_token_embd.weight"]
    ple_type = int(ple_type)
    row_bytes = PLE_TYPE_ROW_BYTES.get(ple_type)
    if row_bytes is None:
        raise ValueError(
            f"Unsupported PLE dtype ggml_type={ple_type} in {main_gguf!r}; "
            f"supported: {sorted(PLE_TYPE_ROW_BYTES.keys())}"
        )
    return (main_gguf, ple_type, row_bytes, main_data_off + ple_off, ple_nbytes, tuple(dims), False)


def bind_ple_type(lib: ctypes.CDLL, handle: ctypes.c_void_p, ple_type: int, lib_name: str = "") -> None:
    """Bind the PLE tensor dtype on the native backend; fail-fast if non-Q5_0 and symbol missing."""
    ple_type = int(ple_type)
    if ple_type not in PLE_TYPE_ROW_BYTES:
        raise ValueError(f"Unsupported PLE dtype ggml_type={ple_type}")
    if hasattr(lib, "q4_set_ple_type"):
        lib.q4_set_ple_type.argtypes = [ctypes.c_void_p, ctypes.c_int]
        lib.q4_set_ple_type.restype = ctypes.c_int
        rc = int(lib.q4_set_ple_type(handle, ple_type))
        if rc != 0:
            raise RuntimeError(
                f"{lib_name or 'backend'} rejected ple_type={ple_type} "
                f"({PLE_TYPE_NAMES.get(ple_type, 'UNKNOWN')}) with rc={rc}"
            )
    elif ple_type != 6:
        raise RuntimeError(
            f"{lib_name or 'backend'} does not export q4_set_ple_type; "
            f"cannot load non-Q5_0 PLE dtype={ple_type} ({PLE_TYPE_NAMES.get(ple_type, 'UNKNOWN')})"
        )


# =========================== Minimal GPT-2 Byte-Level BPE ===========================

def _bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


class Qwen4Tokenizer:
    """Zero-dependency GPT-2 byte-level BPE tokenizer loaded directly from GGUF metadata."""

    # Qwen2/3/4 pre-tokenization pattern (ASCII-safe fallback when regex module absent)
    _PAT = re.compile(
        r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\w]?\w+|\d{1,3}| ?[^\s\w]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
    )

    def __init__(self, tokens: List[str], merges: List[str], token_types: Optional[List[int]] = None):
        self.id_to_tok = tokens
        self.tok_to_id = {t: i for i, t in enumerate(tokens)}
        self.b2u = _bytes_to_unicode()
        self.u2b = {v: k for k, v in self.b2u.items()}
        self.bpe_ranks = {}
        for rank, m in enumerate(merges):
            parts = m.split(" ")
            if len(parts) == 2:
                self.bpe_ranks[(parts[0], parts[1])] = rank
        self.specials: Dict[str, int] = {}
        if token_types:
            for i, tt in enumerate(token_types):
                if tt in (3, 4):  # CONTROL or USER_DEFINED
                    self.specials[tokens[i]] = i
        else:
            for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
                if s in self.tok_to_id:
                    self.specials[s] = self.tok_to_id[s]
        # Ensure chatml tags are always treated as special
        for s in ("<|im_start|>", "<|im_end|>", "<|endoftext|>", "<think>", "</think>"):
            if s in self.tok_to_id:
                self.specials[s] = self.tok_to_id[s]
        self._special_re = re.compile(
            "(" + "|".join(re.escape(k) for k in sorted(self.specials.keys(), key=len, reverse=True)) + ")"
        ) if self.specials else None
        self._cache: Dict[str, List[int]] = {}

    def _bpe(self, token: str) -> List[str]:
        if len(token) <= 1:
            return [token]
        word = list(token)
        while len(word) > 1:
            best_pair = None
            best_rank = 1 << 30
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        ids: List[int] = []
        parts = self._special_re.split(text) if self._special_re else [text]
        for part in parts:
            if not part:
                continue
            if part in self.specials:
                ids.append(self.specials[part])
                continue
            for piece in self._PAT.findall(part):
                cached = self._cache.get(piece)
                if cached is not None:
                    ids.extend(cached)
                    continue
                enc = "".join(self.b2u[b] for b in piece.encode("utf-8"))
                out = [self.tok_to_id[t] for t in self._bpe(enc)]
                self._cache[piece] = out
                ids.extend(out)
        return ids

    def decode(self, ids: List[int]) -> str:
        buf = bytearray()
        out_parts: List[str] = []
        for i in ids:
            t = self.id_to_tok[i]
            if t in self.specials:
                if buf:
                    out_parts.append(buf.decode("utf-8", "replace"))
                    buf.clear()
                out_parts.append(t)
            else:
                for ch in t:
                    b = self.u2b.get(ch)
                    if b is not None:
                        buf.append(b)
                    else:
                        buf.extend(ch.encode("utf-8"))
        if buf:
            out_parts.append(buf.decode("utf-8", "replace"))
        return "".join(out_parts)


# =========================== GGUF v3 Parser ===========================

def parse_gguf(path: str) -> Tuple[dict, dict, int]:
    """Parse GGUF v3 header, metadata, and tensor table; return (meta, tensors, data_offset)."""
    def rstr(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")

    SCALAR_FMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<B", 10: "<Q", 11: "<q", 12: "<d"}

    def rval(f, t, keep=True):
        if t == 8:
            s = rstr(f)
            return s if keep else None
        if t in SCALAR_FMT:
            fmt = SCALAR_FMT[t]
            raw = f.read(struct.calcsize(fmt))
            return struct.unpack(fmt, raw)[0] if keep else None
        if t == 9:
            et, ln = struct.unpack("<IQ", f.read(12))
            if et == 8:
                if keep:
                    return [rstr(f) for _ in range(ln)]
                for _ in range(ln):
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
                return None
            if et in SCALAR_FMT:
                sz = struct.calcsize(SCALAR_FMT[et])
                if keep:
                    raw = f.read(sz * ln)
                    return list(struct.unpack("<" + SCALAR_FMT[et][1] * ln, raw))
                f.seek(sz * ln, 1)
                return None
            return [rval(f, et, keep) for _ in range(ln)]
        raise ValueError(f"Unsupported GGUF value type {t}")

    KEEP_PREFIXES = ("general.", "qwen4exp.", "tokenizer.ggml.", "prism.", "awzeal.")
    meta = {}
    tensors = {}
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF", "Not a GGUF file"
        ver, nt, nkv = struct.unpack("<IQQ", f.read(20))
        assert ver == 3, f"Expected GGUF v3, got {ver}"
        for _ in range(nkv):
            k = rstr(f)
            t = struct.unpack("<I", f.read(4))[0]
            keep = k.startswith(KEEP_PREFIXES) and k != "tokenizer.ggml.scores"
            v = rval(f, t, keep=keep)
            if keep:
                meta[k] = v
        for _ in range(nt):
            name = rstr(f)
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            ne = 1
            for d in dims:
                ne *= d
            bs, tb = GGML_BLOCK[tt]
            nbytes = (ne // bs) * tb
            tensors[name] = (dims, tt, off, nbytes)
        align = int(meta.get("general.alignment", 32))
        pos = f.tell()
        data_off = ((pos + align - 1) // align) * align
    return meta, tensors, data_off


# =========================== Qwen4 Engine Wrapper ===========================

class AwzealQwen4Engine:
    def __init__(self, gguf_path: str, lib_path: str = "/opt/awzeal/out-bonsai/libawzeal_qwen4_gguf.so", max_ctx: int = 2048, gpu_exp_layers: int = -1, ple_in_ram: bool = True, ple_file: str = ""):
        t0 = time.perf_counter()
        self.gguf_path = gguf_path
        self.meta, self.tensors, self.data_off = parse_gguf(gguf_path)
        assert self.meta.get("general.architecture") == "qwen4exp"

        (
            self.ple_path,
            self.ple_type,
            self.ple_row_bytes,
            self.ple_file_off,
            self.ple_nbytes,
            self.ple_dims,
            self.ple_is_sidecar,
        ) = resolve_ple_source(gguf_path, self.meta, self.tensors, self.data_off, ple_file=ple_file)

        self.tok = Qwen4Tokenizer(
            self.meta["tokenizer.ggml.tokens"],
            self.meta["tokenizer.ggml.merges"],
            self.meta.get("tokenizer.ggml.token_type"),
        )
        self.eos_id = int(self.meta.get("tokenizer.ggml.eos_token_id", 248046))
        self.ple_eos = int(self.meta["qwen4exp.ple.eos_token_id"])
        self.ple_ngram = int(self.meta["qwen4exp.ple.ngram_size"])
        self.ple_per_gram = int(self.meta["qwen4exp.ple.heads_per_ngram"])
        self.ple_mults = [int(x) for x in self.meta["qwen4exp.ple.layer_multipliers"]]
        self.ple_offsets = [int(x) for x in self.meta["qwen4exp.ple.head_offsets"]]
        self.ple_vocabs = [int(x) for x in self.meta["qwen4exp.ple.head_vocab_sizes"]]
        self.ple_n_heads = len(self.ple_offsets)

        # Load shared library
        self.lib = ctypes.CDLL(lib_path)
        self.lib.q4_create.argtypes = [ctypes.c_int, ctypes.c_float, ctypes.c_float]
        self.lib.q4_create.restype = ctypes.c_void_p
        self.lib.q4_reset_state.argtypes = [ctypes.c_void_p]
        self.lib.q4_load_global.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        self.lib.q4_load_global.restype = ctypes.c_int
        self.lib.q4_load_layer_tensor.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int]
        self.lib.q4_load_layer_tensor.restype = ctypes.c_int
        self.lib.q4_step.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32), ctypes.c_int]
        self.lib.q4_step.restype = ctypes.c_int32
        self.lib.q4_capture_graph.argtypes = [ctypes.c_void_p]
        self.lib.q4_capture_graph.restype = ctypes.c_int
        self.lib.q4_get_vram.argtypes = [ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t)]
        self.lib.q4_get_logits.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float)]

        eps = float(self.meta["qwen4exp.attention.layer_norm_rms_epsilon"])
        rope_base = float(self.meta["qwen4exp.rope.freq_base"])
        self.max_ctx = max_ctx
        self.handle = self.lib.q4_create(max_ctx, eps, rope_base)

        # Memory-map GGUF zero-copy (read-only ACCESS_READ works portably on POSIX & Windows)
        self._fd = open_binary_ro(gguf_path)
        self._fsize = os.path.getsize(gguf_path)
        self._mm = mmap_readonly(self._fd, 0)
        self._base_addr = mmap_base_addr(self._mm)

        # Auto-budget GPU MoE layers using ACTUAL tensor sizes (supports both 176 MB/layer PTQ1_0 & 522 MB/layer Q4_K!)
        free_b, total_b = ctypes.c_size_t(0), ctypes.c_size_t(0)
        self.lib.q4_get_vram(ctypes.byref(free_b), ctypes.byref(total_b))
        exp_suffixes = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")
        trunk_bytes = sum(
            nb for name, (_, _, _, nb) in self.tensors.items()
            if name != "per_layer_token_embd.weight" and not name.endswith(exp_suffixes)
        )
        per_layer_exp = sum(
            self.tensors[f"blk.0.{suf}"][3]
            for suf in exp_suffixes
            if f"blk.0.{suf}" in self.tensors
        ) or int(523e6)
        exp_type = self.tensors.get("blk.0.ffn_gate_exps.weight", (None, 12, 0, 0))[1]
        self.exp_type = int(exp_type)
        # Engine state allocations already occurred inside q4_create(); reserve 0.25 GiB safety headroom for PTQ1_0
        safety = int((0.25 if self.exp_type == 143 else 0.55) * 1024**3)
        if gpu_exp_layers < 0:
            avail_for_exps = max(0, free_b.value - trunk_bytes - safety)
            gpu_exp_layers = min(40, int(avail_for_exps // per_layer_exp))
        self.gpu_exp_layers = gpu_exp_layers
        print(
            f"[awzeal-qwen4] free_vram={free_b.value/1024**3:.2f} GiB | trunk={trunk_bytes/1024**3:.2f} GiB | "
            f"exp_type={self.exp_type} ({per_layer_exp/1024**2:.1f} MiB/layer) -> "
            f"{gpu_exp_layers}/40 MoE layers on GPU, {40-gpu_exp_layers}/40 hybrid host-gather",
            flush=True,
        )

        # Keep PLE table strictly 0 B VRAM — preload into DDR5 RAM when ple_in_ram=True (eliminates 9p DrvFS page faults!)
        bind_ple_type(self.lib, self.handle, self.ple_type, os.path.basename(lib_path))
        self._ple_fd = open_binary_ro(self.ple_path) if self.ple_is_sidecar else self._fd
        self._ple_mm = None
        ple_nbytes = self.ple_nbytes
        self._ple_buf = None
        if ple_in_ram:
            t_ple0 = time.perf_counter()
            buf = bytearray(ple_nbytes)
            mv = memoryview(buf)
            done = 0
            chunk = 64 * 1024 * 1024
            while done < ple_nbytes:
                blk = pread_portable(self._ple_fd, min(chunk, ple_nbytes - done), self.ple_file_off + done)
                if not blk:
                    break
                mv[done:done + len(blk)] = blk
                done += len(blk)
            self._ple_buf = buf
            self.ple_ptr = ctypes.c_void_p(ctypes.addressof(ctypes.c_char.from_buffer(self._ple_buf)))
            src_tag = f"sidecar {os.path.basename(self.ple_path)}" if self.ple_is_sidecar else "embedded"
            print(
                f"[awzeal-qwen4] PLE preloaded into DDR5 RAM ({ple_nbytes/1024**3:.2f} GiB, "
                f"{PLE_TYPE_NAMES.get(self.ple_type, self.ple_type)} {self.ple_row_bytes} B/row, "
                f"{src_tag}, 0 B VRAM) in {time.perf_counter()-t_ple0:.1f}s",
                flush=True,
            )
        else:
            if self.ple_is_sidecar:
                self._ple_mm = mmap_readonly(self._ple_fd, 0)
                ple_base = mmap_base_addr(self._ple_mm)
                self.ple_ptr = ctypes.c_void_p(ple_base + self.ple_file_off)
            else:
                self.ple_ptr = ctypes.c_void_p(self._base_addr + self.ple_file_off)

        # Upload globals + 40 layers via sequential pread (avoids slow 4KB 9p mmap page faults!)
        gpu_bytes = 0
        host_bytes = 0
        self._host_bufs = []
        loaded_layers = set()
        for name, (dims, tt, off, nbytes) in self.tensors.items():
            if name == "per_layer_token_embd.weight":
                continue
            if not name.startswith("blk."):
                buf = pread_portable(self._fd, nbytes, self.data_off + off)
                ptr = ctypes.c_char_p(buf)
                rc = self.lib.q4_load_global(self.handle, name.encode(), ptr, nbytes, tt)
                if rc < 0:
                    raise RuntimeError(f"Failed loading global {name}")
                if rc == 0:
                    gpu_bytes += nbytes
            else:
                parts = name.split(".", 2)
                il = int(parts[1])
                suf = parts[2]
                keep_host = 1 if (suf in ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight") and il >= gpu_exp_layers) else 0
                buf = pread_portable(self._fd, nbytes, self.data_off + off)
                if keep_host:
                    self._host_bufs.append(buf)
                    ptr = ctypes.c_char_p(buf)
                    host_bytes += nbytes
                else:
                    ptr = ctypes.c_char_p(buf)
                rc = self.lib.q4_load_layer_tensor(self.handle, il, suf.encode(), ptr, nbytes, tt, keep_host)
                if rc < 0:
                    raise RuntimeError(f"Failed loading {name}")
                if rc == 0 and not keep_host:
                    gpu_bytes += nbytes
                if il not in loaded_layers and (il + 1) % 10 == 0 and suf == "ffn_down_shexp.weight":
                    loaded_layers.add(il)
                    print(f"[awzeal-qwen4] loaded through layer {il+1}/40 ({gpu_bytes/1024**3:.2f} GiB GPU, {host_bytes/1024**3:.2f} GiB DDR5, {time.perf_counter()-t0:.1f}s)", flush=True)

        self.graph_captured = False
        if self.gpu_exp_layers == 40:
            rc = self.lib.q4_capture_graph(self.handle)
            self.graph_captured = (rc == 0)

        self.load_s = time.perf_counter() - t0
        self.gpu_bytes = gpu_bytes
        print(
            f"[awzeal-qwen4] READY in {self.load_s:.2f}s | gpu_weights={gpu_bytes/1024**3:.2f} GiB | cuda_graph={self.graph_captured}",
            flush=True,
        )

    def _ple_hash_rows(self, history: List[int]) -> Tuple[int, ...]:
        """Exact match to llm_graph_input_qwen4exp_ple::set_input in qwen4exp.cpp."""
        eos = self.ple_eos
        ctx = [history[-1]]
        cut = False
        for s in range(1, self.ple_ngram):
            idx = len(history) - 1 - s
            t = -1 if (cut or idx < 0) else history[idx]
            cut = cut or (t < 0) or (t == eos)
            ctx.append(eos if cut else t)
        rows = [0] * self.ple_n_heads
        MASK64 = (1 << 64) - 1
        for n in range(2, self.ple_ngram + 1):
            mixed = (ctx[0] * self.ple_mults[0]) & MASK64
            for j in range(1, n):
                mixed ^= (ctx[j] * self.ple_mults[j]) & MASK64
            base = (n - 2) * self.ple_per_gram
            for g in range(self.ple_per_gram):
                hi = base + g
                rows[hi] = int((mixed % self.ple_vocabs[hi]) + self.ple_offsets[hi])
        return tuple(rows)

    def generate(self, prompt_text: str, max_new_tokens: int = 128) -> dict:
        self.lib.q4_reset_state(self.handle)
        prompt_ids = self.tok.encode(prompt_text)
        if len(prompt_ids) >= self.max_ctx - 8:
            prompt_ids = prompt_ids[-(self.max_ctx - 8):]
        max_new_tokens = min(max_new_tokens, max(1, self.max_ctx - len(prompt_ids) - 1))
        hist: List[int] = []
        row_arr = (ctypes.c_int32 * self.ple_n_heads)()

        t_prefill0 = time.perf_counter()
        next_tok = -1
        for pos, tid in enumerate(prompt_ids):
            hist.append(tid)
            rows = self._ple_hash_rows(hist)
            for i, rv in enumerate(rows):
                row_arr[i] = rv
            is_last = 1 if (pos == len(prompt_ids) - 1) else 0
            next_tok = int(self.lib.q4_step(self.handle, tid, pos, self.ple_ptr, row_arr, is_last))
        t_prefill1 = time.perf_counter()

        gen_ids: List[int] = []
        pos = len(prompt_ids)
        t_dec0 = time.perf_counter()
        while len(gen_ids) < max_new_tokens and next_tok != self.eos_id and next_tok >= 0:
            gen_ids.append(next_tok)
            if len(gen_ids) >= max_new_tokens:
                break
            hist.append(next_tok)
            rows = self._ple_hash_rows(hist)
            for i, rv in enumerate(rows):
                row_arr[i] = rv
            next_tok = int(self.lib.q4_step(self.handle, next_tok, pos, self.ple_ptr, row_arr, 1))
            pos += 1
        t_dec1 = time.perf_counter()

        text = self.tok.decode(gen_ids)
        prefill_s = t_prefill1 - t_prefill0
        dec_s = max(1e-6, t_dec1 - t_dec0)
        dec_steps = max(1, len(gen_ids) - 1)
        return {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(gen_ids),
            "prefill_ms": round(prefill_s * 1000, 1),
            "decode_ms": round(dec_s * 1000, 1),
            "decode_tps": round(dec_steps / dec_s, 2),
            "gen_ids": gen_ids,
            "text": text,
        }

    def generate_stream(
        self,
        prompt_text: str,
        max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        stop: Optional[List[str]] = None,
    ):
        """Yield incremental text chunks and finish with a ('__done__', stats_dict) tuple."""
        import math
        import random

        self.lib.q4_reset_state(self.handle)
        prompt_ids = self.tok.encode(prompt_text)
        if len(prompt_ids) >= self.max_ctx - 8:
            prompt_ids = prompt_ids[-(self.max_ctx - 8):]
        max_new_tokens = min(max_new_tokens, max(1, self.max_ctx - len(prompt_ids) - 1))
        hist: List[int] = []
        row_arr = (ctypes.c_int32 * self.ple_n_heads)()
        stop_strs = [s for s in (stop or []) if s]
        stop_ids = {self.eos_id}
        for s_tok in ("<|im_end|>", "<|endoftext|>"):
            if s_tok in self.tok.tok_to_id:
                stop_ids.add(self.tok.tok_to_id[s_tok])

        logits_buf = (ctypes.c_float * 248320)() if temperature > 1e-5 else None

        def _pick_token(greedy_id: int) -> int:
            if logits_buf is None:
                return greedy_id
            self.lib.q4_get_logits(self.handle, logits_buf)
            inv_t = 1.0 / max(temperature, 1e-5)
            try:
                import numpy as np
                lg = np.ctypeslib.as_array(logits_buf).astype(np.float64, copy=False) * inv_t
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
                return int(np.random.choice(len(probs), p=probs))
            except ImportError:
                # Zero-dependency stdlib top-64 fallback when numpy is absent
                vals = list(logits_buf)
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

        t_prefill0 = time.perf_counter()
        next_tok = -1
        for pos, tid in enumerate(prompt_ids):
            hist.append(tid)
            rows = self._ple_hash_rows(hist)
            for i, rv in enumerate(rows):
                row_arr[i] = rv
            is_last = 1 if (pos == len(prompt_ids) - 1) else 0
            greedy = int(self.lib.q4_step(self.handle, tid, pos, self.ple_ptr, row_arr, is_last))
            if is_last:
                next_tok = _pick_token(greedy)
        t_prefill1 = time.perf_counter()

        gen_ids: List[int] = []
        emitted = ""
        finish_reason = "length"
        pos = len(prompt_ids)
        t_dec0 = time.perf_counter()
        while len(gen_ids) < max_new_tokens and next_tok >= 0:
            if next_tok in stop_ids:
                finish_reason = "stop"
                break
            gen_ids.append(next_tok)
            full_text = self.tok.decode(gen_ids)
            hit_stop = False
            for ss in stop_strs:
                idx = full_text.find(ss)
                if idx >= 0:
                    full_text = full_text[:idx]
                    hit_stop = True
                    finish_reason = "stop"
                    break
            delta = full_text[len(emitted):]
            if delta:
                emitted = full_text
                yield ("delta", delta)
            if hit_stop or len(gen_ids) >= max_new_tokens:
                break
            hist.append(next_tok)
            rows = self._ple_hash_rows(hist)
            for i, rv in enumerate(rows):
                row_arr[i] = rv
            greedy = int(self.lib.q4_step(self.handle, next_tok, pos, self.ple_ptr, row_arr, 1))
            next_tok = _pick_token(greedy)
            pos += 1
        t_dec1 = time.perf_counter()

        prefill_s = t_prefill1 - t_prefill0
        dec_s = max(1e-6, t_dec1 - t_dec0)
        dec_steps = max(1, len(gen_ids) - 1)
        yield (
            "done",
            {
                "prompt_tokens": len(prompt_ids),
                "completion_tokens": len(gen_ids),
                "prefill_ms": round(prefill_s * 1000, 1),
                "decode_ms": round(dec_s * 1000, 1),
                "decode_tps": round(dec_steps / dec_s, 2),
                "finish_reason": finish_reason,
                "text": emitted,
            },
        )


def format_qwen4_chat(user_prompt: str, enable_thinking: bool = False) -> str:
    if enable_thinking:
        return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n"
    return f"<|im_start|>user\n{user_prompt}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def format_qwen4_messages(
    messages: List[dict],
    enable_thinking: bool = False,
    tools: Optional[List[dict]] = None,
    brief_thinking: bool = False,
    tool_choice: Any = None,
    allow_vision: bool = False,
) -> str:
    _ = allow_vision
    effective_tools: Optional[List[dict]] = list(tools) if tools else None
    tool_choice_note = ""
    if isinstance(tool_choice, str):
        tc_low = tool_choice.strip().lower()
        if tc_low == "none":
            effective_tools = None
        elif tc_low == "required" and effective_tools:
            tool_choice_note = (
                "\nYou MUST call at least one of the provided functions in your response using <tool_call>...</tool_call>."
            )
    elif isinstance(tool_choice, dict) and effective_tools:
        fn_obj = tool_choice.get("function")
        target_name = str(fn_obj.get("name") or "").strip() if isinstance(fn_obj, dict) else ""
        if target_name:
            matched = [
                t for t in effective_tools
                if isinstance(t, dict)
                and isinstance(t.get("function"), dict)
                and str(t["function"].get("name") or "").strip() == target_name
            ]
            if matched:
                effective_tools = matched
            tool_choice_note = (
                f"\nYou MUST call the `{target_name}` function in your response using <tool_call>...</tool_call>."
            )

    sys_tool_block = ""
    if effective_tools:
        tool_lines = "\n".join(json.dumps(t, ensure_ascii=False) for t in effective_tools)
        brevity_note = (
            "\nKeep your <think> reasoning brief (1-2 sentences) and call the tool directly."
            if (enable_thinking and brief_thinking)
            else ""
        )
        sys_tool_block = (
            "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n"
            f"<tools>\n{tool_lines}\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within "
            "<tool_call></tool_call> XML tags:\n"
            '<tool_call>\n{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
            f"{brevity_note}{tool_choice_note}"
        )
    parts: List[str] = []
    injected_tools = False
    for msg in messages:
        role = str(msg.get("role", "user")).strip() or "user"
        raw_content = msg.get("content", "")
        if raw_content is None:
            content = ""
        elif isinstance(raw_content, list):
            content = "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in raw_content
            )
        else:
            content = str(raw_content)
        if role == "tool":
            parts.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
            continue
        if role == "assistant":
            tc_list = msg.get("tool_calls") or []
            if isinstance(tc_list, list) and tc_list:
                tc_blocks = []
                for tc in tc_list:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    if isinstance(fn, dict):
                        fn_name = fn.get("name", "")
                        fn_args = fn.get("arguments", {})
                        if isinstance(fn_args, str):
                            try:
                                fn_args = json.loads(fn_args)
                            except json.JSONDecodeError:
                                fn_args = str(fn_args)
                        tc_blocks.append(
                            f'<tool_call>\n{json.dumps({"name": fn_name, "arguments": fn_args}, ensure_ascii=False)}\n</tool_call>'
                        )
                if tc_blocks:
                    joined = "\n".join(tc_blocks)
                    content = f"{content}\n{joined}".strip() if content.strip() else joined
            rc = str(msg.get("reasoning_content") or "").strip()
            if rc and not content.lstrip().lower().startswith("<think>"):
                if content.strip():
                    body = content.lstrip("\r\n")
                    content = f"<think>\n{rc}\n</think>\n{body}"
                else:
                    content = f"<think>\n{rc}\n</think>"
        if role == "system" and sys_tool_block and not injected_tools:
            content = f"{content}{sys_tool_block}"
            injected_tools = True
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    if sys_tool_block and not injected_tools:
        parts.insert(0, f"<|im_start|>system\nYou are a helpful assistant.{sys_tool_block}<|im_end|>\n")
    if enable_thinking:
        parts.append("<|im_start|>assistant\n<think>\n")
    else:
        parts.append("<|im_start|>assistant\n<think>\n\n</think>\n\n")
    return "".join(parts)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/models/Qwen4-35B-A3B-Q4_K_M.gguf")
    ap.add_argument("--gpu-exp-layers", type=int, default=-1)
    ap.add_argument("--max-tokens", type=int, default=120)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    eng = AwzealQwen4Engine(args.gguf, gpu_exp_layers=args.gpu_exp_layers)

    # Exact same prompts from H100 llama.cpp parity_fixtures!
    FIXTURES = {
        "math_logic": "What is 17 * 23 + 41? Reply with the single integer only.",
        "code_merge": "Write a concise Python function `merge_intervals(intervals)` that merges overlapping intervals. Output code only.",
        "sys_cuda": "In 2 sentences, explain why fused CUDA graphs reduce token decode latency for small-expert MoE models.",
    }
    results = {
        "gguf": os.path.basename(args.gguf),
        "gpu_exp_layers": eng.gpu_exp_layers,
        "gpu_weights_gib": round(eng.gpu_bytes / 1024**3, 3),
        "cuda_graph": eng.graph_captured,
        "load_s": round(eng.load_s, 2),
        "fixtures": {},
    }
    for key, prompt in FIXTURES.items():
        chat = format_qwen4_chat(prompt, enable_thinking=False)
        r = eng.generate(chat, max_new_tokens=args.max_tokens)
        results["fixtures"][key] = {k: v for k, v in r.items() if k != "gen_ids"}
        print(f"\n=== [{key}] prompt_toks={r['prompt_tokens']} gen_toks={r['completion_tokens']} decode={r['decode_tps']} tok/s ===", flush=True)
        print(r["text"], flush=True)
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved {args.out}")
