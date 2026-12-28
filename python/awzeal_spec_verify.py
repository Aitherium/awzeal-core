#!/usr/bin/env python3
"""
awzeal_spec_verify.py — Speculative decoding driver + verification bench for AitherZeal-35B (awzeal_qwen4_v2).

Drafter : prompt-lookup / n-gram self-speculation (zero VRAM, zero extra model). The draft for the next K-1
          tokens is the continuation of the most recent earlier occurrence of the longest matching suffix
          n-gram (max_ngram..min_ngram) in prompt+generated history.
Verifier: libawzeal_qwen4_v2_spec.so  q4_spec_step()  — one K-row batched forward of the target model
          (expert-coalesced MoE), lossless accept (greedy: argmax match; sampled: Leviathan rejection
          sampling against awzeal's own target distribution), DeltaNet/conv/PLE/QSA-acc state rollback to the
          accepted prefix from per-row on-GPU checkpoints.

Library use (inside a server loop):
    sr = SpecRunner(lib, handle, ple_ptr, ple_rows_for_slice, max_k=4)
    toks, stats = sr.generate(slot, prompt_ids, max_new=256, temperature=0.0)

CLI (full model; needs ~9.4 GiB free VRAM — i.e. a quiet window, never alongside a live :8126 instance):
    python3 awzeal_spec_verify.py --gguf /models/Qwen4-35B-A3B-PTQ1_0-MoTE.gguf \
        --lib /opt/awzeal/out-bonsai/libawzeal_qwen4_v2_spec.so --max-new 256 --k 4 --json out.json
Offline acceptance simulation from greedy transcripts (no GPU):
    python3 awzeal_spec_verify.py --simulate transcripts.jsonl --gguf ...   (rows: {"prompt_ids":[...],"out_ids":[...]})
"""
from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import struct
import sys
import threading
import time
from collections import deque
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

_MASK64 = (1 << 64) - 1


# ----------------------------------------------------------------------------------------------- drafter
class NgramDrafter:
    """Prompt-lookup drafter: O(1) amortized propose/append via an n-gram -> last-end-index map."""

    def __init__(self, max_ngram: int = 4, min_ngram: int = 2, len_by_n: Optional[Dict[int, int]] = None) -> None:
        self.max_n = max(1, int(max_ngram))
        self.min_n = max(1, min(int(min_ngram), self.max_n))
        self.toks: List[int] = []
        self.idx: Dict[Tuple[int, ...], int] = {}
        self.len_by_n = dict(len_by_n or {})  # optional cap on draft length given the matched n-gram length
        self.last_n = 0

    def reset(self, ids: Sequence[int]) -> None:
        self.toks = []
        self.idx = {}
        self.append(ids)

    def append(self, new: Sequence[int]) -> None:
        t = self.toks
        for tok in new:
            # n-grams ending at the CURRENT last index now have a known continuation (tok) -> index them
            last_i = len(t) - 1
            if last_i >= 0:
                for n in range(self.min_n, self.max_n + 1):
                    if last_i - n + 1 < 0:
                        break
                    self.idx[tuple(t[last_i - n + 1:last_i + 1])] = last_i
            t.append(int(tok))

    def propose(self, k: int) -> List[int]:
        if k <= 0:
            return []
        t = self.toks
        last_i = len(t) - 1
        for n in range(self.max_n, self.min_n - 1, -1):
            if last_i - n + 1 < 0:
                continue
            j = self.idx.get(tuple(t[last_i - n + 1:last_i + 1]))
            if j is not None:
                self.last_n = n
                return t[j + 1:j + 1 + min(k, self.len_by_n.get(n, k))]
        self.last_n = 0
        return []


# Generic language/JSON syntactic idioms aligned to BPE token boundaries (zero benchmark prompt/task strings).
DEFAULT_SYNTAX_IDIOMS: Tuple[str, ...] = (
    "```python\nfrom __future__ import annotations\n\n",
    "\nfrom typing import Any, Callable, Dict, Generic, Iterable, Iterator, List, Optional, Sequence, Set, Tuple, TypeVar\n",
    "\nfrom collections import Counter, defaultdict, deque\n",
    "\nfrom dataclasses import dataclass, field\n",
    "\n    def __init__(self, ",
    ") -> None:\n        self.",
    "\n    def __repr__(self) -> str:\n        return f\"",
    "\nif __name__ == \"__main__\":\n    ",
    "raise ValueError(\"",
    "raise IndexError(\"",
    "raise RuntimeError(\"",
    "raise KeyError(\"",
    "raise TypeError(\"",
    "isinstance(",
    "\n    for i, v in enumerate(",
    "\n        for ",
    "```json\n{\n  \"",
    "```typescript\nexport interface ",
    "```rust\npub fn ",
    "```cpp\n#include <",
    "{\"name\": \"",
    "\", \"arguments\": {\"",
    "{\"type\": \"object\", \"properties\": {\"",
    "\"type\": \"string\", \"description\": \"",
    "\"required\": [\"",
    "cudaError_t err = cuda",
    "cudaStreamSynchronize(",
    "cudaMemcpyAsync(",
)

_IDIOM_CACHE: Dict[int, Tuple[ctypes.Array, ctypes.Array, int, List[List[int]]]] = {}


def encode_idiom_bank(tok) -> Tuple[ctypes.Array, ctypes.Array, int, List[List[int]]]:
    key = id(tok)
    cached = _IDIOM_CACHE.get(key)
    if cached is not None:
        return cached
    seqs: List[List[int]] = []
    flat: List[int] = []
    lens: List[int] = []
    for s in DEFAULT_SYNTAX_IDIOMS:
        try:
            ids = tok.encode(s)
        except Exception:
            continue
        if len(ids) >= 4:
            seqs.append(ids)
            flat.extend(ids)
            lens.append(len(ids))
    c_flat = (ctypes.c_int32 * len(flat))(*flat)
    c_lens = (ctypes.c_int32 * len(lens))(*lens)
    res = (c_flat, c_lens, len(lens), seqs)
    _IDIOM_CACHE[key] = res
    return res


class SamDrafter:
    """C-accelerated O(1) Suffix Automaton + multiplicity + syntax-idiom fallback drafter with adaptive K.
    Falls back to pure Python when `lib` has no `q4_sam_*` symbols (e.g. unit-test mock engines)."""

    def __init__(self, lib=None, min_ctx_len: int = 2, adaptive: bool = True,
                 idiom_bank: Optional[Tuple[ctypes.Array, ctypes.Array, int, List[List[int]]]] = None,
                 max_ctx_hint: int = 4096) -> None:
        self.min_ctx_len = max(1, int(min_ctx_len))
        self.adaptive = bool(adaptive)
        self.ewma_alpha = 0.55
        self.last_n = 0
        self.last_occ = 0
        self.last_source = 0
        self.n_seen = 0
        self._lib = lib if (lib is not None and hasattr(lib, "q4_sam_create")) else None
        self._sam = None
        self._out_buf = (ctypes.c_int32 * 32)()
        self._meta3 = (ctypes.c_int32 * 3)()
        self._py_ng: Optional[NgramDrafter] = None
        self._py_occ: Dict[Tuple[int, ...], int] = {}
        if self._lib is not None:
            bind_sam_api(self._lib)
            self._sam = self._lib.q4_sam_create(int(max_ctx_hint))
            if not self._sam:
                raise MemoryError("q4_sam_create returned NULL")
            if idiom_bank is not None and idiom_bank[2] > 0:
                self._lib.q4_sam_load_idioms(self._sam, idiom_bank[0], idiom_bank[1], idiom_bank[2])
        else:
            self._py_ng = NgramDrafter(max_ngram=12, min_ngram=self.min_ctx_len)

    def close(self) -> None:
        if self._sam is not None and self._lib is not None:
            self._lib.q4_sam_free(self._sam)
            self._sam = None

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def reset(self, ids: Sequence[int]) -> None:
        self.ewma_alpha = 0.55
        self.last_n = self.last_occ = self.last_source = 0
        self.n_seen = 0
        if self._sam is not None:
            self._lib.q4_sam_reset(self._sam)
            if ids:
                self.append(ids)
        elif self._py_ng is not None:
            self._py_occ.clear()
            self._py_ng.reset(ids)
            self.n_seen = len(self._py_ng.toks)

    def append(self, new: Sequence[int]) -> None:
        m = len(new)
        if m == 0:
            return
        if self._sam is not None:
            arr = (ctypes.c_int32 * m)(*new)
            rc = self._lib.q4_sam_append(self._sam, arr, m)
            if rc != 0:
                raise RuntimeError(f"q4_sam_append failed rc={rc}")
            self.n_seen += m
        elif self._py_ng is not None:
            t = self._py_ng.toks
            for tok in new:
                last_i = len(t) - 1
                if last_i >= 0:
                    for n in range(self.min_ctx_len, min(12, last_i + 1) + 1):
                        key = tuple(t[last_i - n + 1:last_i + 1])
                        self._py_ng.idx[key] = last_i
                        self._py_occ[key] = self._py_occ.get(key, 0) + 1
                t.append(int(tok))
            self.n_seen = len(t)

    def observe(self, drafted: int, accepted: int) -> None:
        if drafted > 0:
            r = accepted / float(drafted)
            self.ewma_alpha = 0.82 * self.ewma_alpha + 0.18 * r

    def propose(self, k: int) -> List[int]:
        if k <= 0:
            self.last_n = self.last_occ = self.last_source = 0
            return []
        k_req = min(int(k), 32)
        ewma = float(self.ewma_alpha) if self.adaptive else -1.0
        if self._sam is not None:
            n = int(self._lib.q4_sam_propose(self._sam, k_req, self.min_ctx_len, ewma, self._out_buf, self._meta3))
            self.last_n = int(self._meta3[0])
            self.last_occ = int(self._meta3[1])
            self.last_source = int(self._meta3[2])
            return [int(self._out_buf[i]) for i in range(n)] if n > 0 else []
        # Pure-Python fallback (mock/fake engine tests)
        assert self._py_ng is not None
        t = self._py_ng.toks
        last_i = len(t) - 1
        for n in range(min(12, last_i + 1), self.min_ctx_len - 1, -1):
            key = tuple(t[last_i - n + 1:last_i + 1])
            j = self._py_ng.idx.get(key)
            if j is not None:
                occ = self._py_occ.get(key, 1)
                cap = k_req
                if self.adaptive and self.min_ctx_len >= 2:
                    if n == 2:
                        cap = 0 if occ < 2 else min(k_req, 3 if occ >= 5 else 2)
                    elif n == 3:
                        cap = min(k_req, 5 if occ >= 3 else 3)
                    elif n <= 5:
                        cap = min(k_req, k_req if occ >= 2 else 5)
                if cap > 0:
                    self.last_n, self.last_occ, self.last_source = n, occ, 1
                    return t[j + 1:j + 1 + cap]
                break
        self.last_n = self.last_occ = self.last_source = 0
        return []


def bind_sam_api(lib) -> None:
    if getattr(lib, "_sam_api_bound", False) or not hasattr(lib, "q4_sam_create"):
        return
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    lib.q4_sam_create.argtypes = [ctypes.c_int]
    lib.q4_sam_create.restype = ctypes.c_void_p
    lib.q4_sam_free.argtypes = [ctypes.c_void_p]
    lib.q4_sam_free.restype = None
    lib.q4_sam_reset.argtypes = [ctypes.c_void_p]
    lib.q4_sam_reset.restype = None
    lib.q4_sam_append.argtypes = [ctypes.c_void_p, c_i32p, ctypes.c_int]
    lib.q4_sam_append.restype = ctypes.c_int
    lib.q4_sam_load_idioms.argtypes = [ctypes.c_void_p, c_i32p, c_i32p, ctypes.c_int]
    lib.q4_sam_load_idioms.restype = ctypes.c_int
    lib.q4_sam_propose.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, c_i32p, c_i32p]
    lib.q4_sam_propose.restype = ctypes.c_int
    lib._sam_api_bound = True


def bind_mtp_api(lib) -> None:
    if getattr(lib, "_mtp_api_bound", False) or not hasattr(lib, "q4_mtp_init"):
        return
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    lib.q4_mtp_init.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.q4_mtp_init.restype = ctypes.c_int
    lib.q4_mtp_free.argtypes = [ctypes.c_void_p]
    lib.q4_mtp_free.restype = None
    lib.q4_mtp_load_tensor.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    lib.q4_mtp_load_tensor.restype = ctypes.c_int
    lib.q4_mtp_read_tensor.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.q4_mtp_read_tensor.restype = ctypes.c_longlong
    lib.q4_mtp_is_ready.argtypes = [ctypes.c_void_p]
    lib.q4_mtp_is_ready.restype = ctypes.c_int
    lib.q4_mtp_weight_bytes.argtypes = [ctypes.c_void_p]
    lib.q4_mtp_weight_bytes.restype = ctypes.c_size_t
    lib.q4_mtp_propose.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int,
                                   ctypes.c_int, ctypes.c_int, c_i32p, c_f32p]
    lib.q4_mtp_propose.restype = ctypes.c_int
    lib.q4_mtp_forward_debug.argtypes = [ctypes.c_void_p, ctypes.c_int, c_f32p, ctypes.c_int32, ctypes.c_int,
                                         ctypes.c_int, c_f32p, c_i32p, c_f32p]
    lib.q4_mtp_forward_debug.restype = ctypes.c_int
    if hasattr(lib, "q4_harvest_hidden_seq"):
        lib.q4_harvest_hidden_seq.argtypes = [ctypes.c_void_p, ctypes.c_int, c_i32p, ctypes.c_int,
                                              ctypes.c_void_p, c_i32p, ctypes.POINTER(ctypes.c_uint16)]
        lib.q4_harvest_hidden_seq.restype = ctypes.c_int
    lib._mtp_api_bound = True


def load_mtp_gguf(lib, handle, mtp_gguf_path: str, kv_win: int = 0, verify_readback: bool = False) -> dict:
    """Load a .mtp.gguf 1-layer PTQ1_0 Eagle/MTP draft head into an active Q4Engine and optionally verify byte-exact VRAM readback."""
    import hashlib

    from awzeal_qwen4_engine import open_binary_ro, parse_gguf, pread_portable

    bind_mtp_api(lib)
    bind_df2_api(lib)
    meta, tensors, data_off = parse_gguf(mtp_gguf_path)
    rc = int(lib.q4_mtp_init(handle, int(kv_win)))
    if rc != 0:
        raise RuntimeError(f"q4_mtp_init failed rc={rc}")
    fd = open_binary_ro(mtp_gguf_path)
    loaded = 0
    readback_verified = 0
    try:
        for name, (_dims, tt, off, nb) in tensors.items():
            raw = pread_portable(fd, nb, data_off + off)
            if len(raw) != nb:
                raise RuntimeError(f"short read on {name}: {len(raw)} != {nb}")
            rc = int(lib.q4_mtp_load_tensor(handle, name.encode("utf-8"), raw, nb, int(tt)))
            if rc < 0:
                raise RuntimeError(f"q4_mtp_load_tensor({name}) failed rc={rc}")
            if rc == 0:
                loaded += 1
                if verify_readback:
                    rb = ctypes.create_string_buffer(nb)
                    copied = int(lib.q4_mtp_read_tensor(handle, name.encode("utf-8"), rb, nb))
                    if copied <= 0 or rb.raw[:copied] != raw[:copied]:
                        raise RuntimeError(f"VRAM byte-readback mismatch on {name} (copied={copied}, nb={nb})")
                    readback_verified += 1
    finally:
        os.close(fd)
    if int(lib.q4_mtp_is_ready(handle)) != 1:
        raise RuntimeError(f"MTP draft head incomplete after loading {loaded} tensors from {mtp_gguf_path}")
    w_bytes = int(lib.q4_mtp_weight_bytes(handle))
    return {
        "path": mtp_gguf_path,
        "arch": meta.get("general.architecture"),
        "tensors_loaded": loaded,
        "readback_verified": readback_verified,
        "weight_bytes": w_bytes,
        "weight_mib": round(w_bytes / (1024.0 * 1024.0), 3),
        "weight_gib": round(w_bytes / (1024.0 ** 3), 4),
        "file_bytes": os.path.getsize(mtp_gguf_path),
        "file_sha256_head16": hashlib.sha256(open(mtp_gguf_path, "rb").read(65536)).hexdigest()[:16],
    }


class MtpDrafter:
    """1-Layer PTQ1_0 Eagle/MTP neural draft head driver (with optional high-confidence SpecSAM long-clone assist)."""

    def __init__(self, lib, handle, slot: int, adaptive: bool = True,
                 sam_assist: Optional[SamDrafter] = None, sam_min_len: int = 4) -> None:
        bind_mtp_api(lib)
        self._lib = lib
        self._h = handle
        self.slot = int(slot)
        self.adaptive = 1 if adaptive else 0
        self._sam = sam_assist
        self._sam_min_len = int(sam_min_len)
        self._out_draft = (ctypes.c_int32 * 16)()
        self._out_probs = (ctypes.c_float * 16)()
        self.n_seen = 0
        self.pending_tok = -1
        self.last_probs: List[float] = []
        self.last_source = 0  # 3 = mtp, 1 = ctx_sam_assist, 2 = idiom_sam_assist
        self.last_exec_steps = 0
        self.draft_s = 0.0

    def close(self) -> None:
        if self._sam is not None:
            self._sam.close()
            self._sam = None

    def reset(self, ids: Sequence[int]) -> None:
        self.n_seen = len(ids)
        self.pending_tok = int(ids[-1]) if ids else -1
        self.last_probs = []
        self.last_source = 0
        if self._sam is not None:
            self._sam.reset(ids)

    def append(self, new: Sequence[int]) -> None:
        if not new:
            return
        self.n_seen += len(new)
        self.pending_tok = int(new[-1])
        if self._sam is not None:
            self._sam.append(new)

    def observe(self, drafted: int, accepted: int) -> None:
        if self._sam is not None:
            self._sam.observe(drafted, accepted)

    def try_sam_propose(self, max_k: int) -> List[int]:
        """Probe high-confidence SpecSAM copy match without touching neural MTP state."""
        if self._sam is None or max_k <= 0 or self.n_seen < 2 or self.pending_tok < 0:
            return []
        k_req = min(int(max_k), 7)
        t0 = time.perf_counter()
        sd = self._sam.propose(k_req)
        if sd and (
            (self._sam.last_source == 1 and self._sam.last_n >= self._sam_min_len)
            or (self._sam.last_source == 2 and self._sam.last_n >= 4)
        ):
            self.draft_s += time.perf_counter() - t0
            self.last_source = int(self._sam.last_source)
            self.last_exec_steps = 0
            return sd[:k_req]
        return []

    def propose(self, k: int, *, allow_sam: bool = True) -> List[int]:
        if k <= 0 or self.n_seen < 2 or self.pending_tok < 0:
            self.last_source = 0
            self.last_exec_steps = 0
            return []
        k_req = min(int(k), 7)
        if allow_sam and self._sam is not None:
            sd = self.try_sam_propose(k_req)
            if sd:
                return sd
        t0 = time.perf_counter()
        target_pos = self.n_seen - 1
        self._out_probs[7] = 0.0
        n = int(self._lib.q4_mtp_propose(
            self._h, self.slot, int(self.pending_tok), int(target_pos),
            k_req, self.adaptive, self._out_draft, self._out_probs,
        ))
        self.draft_s += time.perf_counter() - t0
        self.last_exec_steps = max(1, int(round(float(self._out_probs[7]))))
        self.last_probs = [round(float(self._out_probs[i]), 4) for i in range(min(k_req, 7))]
        if n <= 0:
            self.last_source = 3  # executed Stage-1 neural probe & bailed out to B=1
            return []
        self.last_source = 3
        return [int(self._out_draft[i]) for i in range(n)]


# ----------------------------------------------- DFlash2 5-Layer Block-Diffusion + Climb 7 Copy + DCut
_DFLASH2_DRAFTER_KINDS = ("dflash2", "dflash2_dcut", "dflash2_copy")


def bind_df2_api(lib) -> None:
    if getattr(lib, "_df2_api_bound", False) or not hasattr(lib, "q4_df2_init"):
        return
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    c_f32p = ctypes.POINTER(ctypes.c_float)
    lib.q4_df2_init.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.q4_df2_init.restype = ctypes.c_int
    lib.q4_df2_set_cap_layers.argtypes = [ctypes.c_void_p, c_i32p]
    lib.q4_df2_set_cap_layers.restype = ctypes.c_int
    lib.q4_df2_load_tensor.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_void_p, ctypes.c_size_t]
    lib.q4_df2_load_tensor.restype = ctypes.c_int
    lib.q4_df2_finalize.argtypes = [ctypes.c_void_p]
    lib.q4_df2_finalize.restype = ctypes.c_int
    lib.q4_df2_is_ready.argtypes = [ctypes.c_void_p]
    lib.q4_df2_is_ready.restype = ctypes.c_int
    lib.q4_df2_weight_bytes.argtypes = [ctypes.c_void_p]
    lib.q4_df2_weight_bytes.restype = ctypes.c_size_t
    lib.q4_df2_free.argtypes = [ctypes.c_void_p]
    lib.q4_df2_free.restype = None
    lib.q4_df2_propose.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int, ctypes.c_int, c_i32p, c_f32p,
    ]
    lib.q4_df2_propose.restype = ctypes.c_int
    if hasattr(lib, "q4_df2_debug_forward"):
        lib.q4_df2_debug_forward.argtypes = [
            ctypes.c_void_p, ctypes.c_int, c_f32p, ctypes.c_int,
            ctypes.c_int32, ctypes.c_int, c_i32p, c_f32p, c_f32p,
        ]
        lib.q4_df2_debug_forward.restype = ctypes.c_int
    lib._df2_api_bound = True


def load_dflash2_safetensors(
    lib,
    handle,
    safetensors_path: str,
    *,
    mask_token_id: int = 248077,
    is_causal: int = 1,
    quant_mode: int = 0,
    cap_layers: Optional[Sequence[int]] = None,
) -> Dict[str, Any]:
    """Load RadixArk/Qwen4-35B-A3B-Dflash2 safetensors into Q4Engine (zero-PyTorch, ~0.4-1.1s sequential read)."""
    import hashlib

    bind_df2_api(lib)
    if not hasattr(lib, "q4_df2_init"):
        raise RuntimeError("Loaded awzeal library has no q4_df2_* symbols")
    t0 = time.perf_counter()
    rc = int(lib.q4_df2_init(handle, int(mask_token_id), int(is_causal), int(quant_mode)))
    if rc != 0:
        raise RuntimeError(f"q4_df2_init failed rc={rc}")
    if cap_layers is not None:
        arr = (ctypes.c_int32 * 5)(*[int(x) for x in cap_layers])
        lib.q4_df2_set_cap_layers(handle, arr)
    loaded = 0
    with open(safetensors_path, "rb") as fh:
        hdr_len = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(hdr_len).decode("utf-8"))
        base = 8 + hdr_len
        items = [
            (meta["data_offsets"][0], meta["data_offsets"][1], name)
            for name, meta in hdr.items()
            if name != "__metadata__"
        ]
        items.sort(key=lambda x: x[0])
        for lo, hi, name in items:
            nbytes = int(hi - lo)
            fh.seek(base + lo)
            raw = fh.read(nbytes)
            if len(raw) != nbytes:
                raise RuntimeError(f"short read for {name}: {len(raw)} != {nbytes}")
            rc = int(lib.q4_df2_load_tensor(handle, name.encode("utf-8"), ctypes.c_char_p(raw), nbytes))
            if rc != 0:
                raise RuntimeError(f"q4_df2_load_tensor({name}) failed rc={rc}")
            loaded += 1
    rc = int(lib.q4_df2_finalize(handle))
    if rc != 0:
        raise RuntimeError(f"q4_df2_finalize failed rc={rc}")
    w_bytes = int(lib.q4_df2_weight_bytes(handle))
    with open(safetensors_path, "rb") as fh:
        head_sha = hashlib.sha256(fh.read(65536)).hexdigest()[:16]
    return {
        "path": safetensors_path,
        "tensors_loaded": loaded,
        "weight_bytes": w_bytes,
        "weight_mib": round(w_bytes / 1048576.0, 2),
        "weight_gib": round(w_bytes / (1024.0 ** 3), 4),
        "quant_mode": int(quant_mode),
        "load_s": round(time.perf_counter() - t0, 3),
        "ready": int(lib.q4_df2_is_ready(handle)),
        "file_bytes": os.path.getsize(safetensors_path),
        "file_sha256_head16": head_sha,
    }


class Climb7HistoryMatcher:
    """Port of nanoattention v0.3.75 Climb 5B-7 HistoryMatcher (long-ngram + draft-verified M=16 copy escalation)."""

    def __init__(self) -> None:
        self.toks: List[int] = []
        self.table4: Dict[Tuple[int, int, int, int], List[int]] = {}

    def reset(self, ids: Sequence[int]) -> None:
        self.toks = []
        self.table4 = {}
        self.append(ids)

    def append(self, ids: Sequence[int]) -> None:
        t = self.toks
        for tok in ids:
            idx = len(t)
            t.append(int(tok))
            if idx >= 3:
                key = (t[idx - 3], t[idx - 2], t[idx - 1], t[idx])
                bucket = self.table4.get(key)
                if bucket is None:
                    self.table4[key] = [idx]
                else:
                    bucket.append(idx)
                    if len(bucket) > 8:
                        del bucket[0]

    def match_long_ngram(
        self, anchor: int, min_ngram: int, draft: Sequence[int], min_agree: int, min_copy: int, max_out: int
    ) -> List[int]:
        t = self.toks
        n = len(t)
        if max_out < min_copy or min_copy < 2 or min_ngram < 4 or n + 1 < min_ngram or len(draft) < min_agree:
            return []
        key = (t[n - 3], t[n - 2], t[n - 1], int(anchor))
        cands = self.table4.get(key)
        if not cands:
            return []
        best_back, best_agree, best_len, best_idx = 0, 0, 0, -1
        for idx in reversed(cands):
            avail = 1 + (n - (idx + 1))
            cand_len = min(max_out, avail)
            if cand_len < min_copy:
                continue
            back = 4
            while idx - back >= 0 and n - back >= 0 and t[idx - back] == t[n - back]:
                back += 1
                if back >= 32:
                    break
            if back < min_ngram:
                continue
            agree = 0
            lim = min(len(draft), cand_len - 1)
            while agree < lim and t[idx + 1 + agree] == draft[agree]:
                agree += 1
            if agree < min_agree:
                continue
            if (back > best_back) or (back == best_back and (agree > best_agree or (agree == best_agree and cand_len > best_len))):
                best_back, best_agree, best_len, best_idx = back, agree, cand_len, idx
        if best_idx < 0:
            return []
        return [int(anchor)] + t[best_idx + 1:best_idx + best_len]

    def match_draft_verified(self, anchor: int, draft: Sequence[int], min_agree: int, min_copy: int, max_out: int) -> List[int]:
        return self.match_long_ngram(anchor, 4, draft, min_agree, min_copy, max_out)

    def match_long_ngram_predraft(self, anchor: int, min_ngram: int = 8, min_copy: int = 10, max_out: int = 16) -> List[int]:
        """Zero-GPU-cost pre-draft bypass: when history has a high-confidence >=8-gram suffix match with >=10
        continuation tokens available, return the copy block immediately without invoking q4_df2_propose()."""
        t = self.toks
        n = len(t)
        if max_out < min_copy or min_copy < 2 or min_ngram < 6 or n + 1 < min_ngram:
            return []
        key = (t[n - 3], t[n - 2], t[n - 1], int(anchor))
        cands = self.table4.get(key)
        if not cands:
            return []
        best_back, best_len, best_idx = 0, 0, -1
        for idx in reversed(cands):
            avail = 1 + (n - (idx + 1))
            cand_len = min(max_out, avail)
            if cand_len < min_copy:
                continue
            back = 4
            while idx - back >= 0 and n - back >= 0 and t[idx - back] == t[n - back]:
                back += 1
                if back >= 32:
                    break
            if back < min_ngram:
                continue
            if (back > best_back) or (back == best_back and cand_len > best_len):
                best_back, best_len, best_idx = back, cand_len, idx
        if best_idx < 0:
            return []
        return [int(anchor)] + t[best_idx + 1:best_idx + best_len]


class DCutController:
    """Port of nanoattention v0.3.75 DCut confidence-based verify width selector (`dcut_r_min=2`)."""

    def __init__(self, r_min: int = 2) -> None:
        self.r_min = max(1, int(r_min))
        self.draft_ms = 2.0
        self.verify_ms = [6.74 + 1.15 * k for k in range(16)]
        self.gamma = 1.0

    def select_verify_len(self, confs: Sequence[float], max_len: int) -> int:
        if max_len <= 1:
            return max_len
        r_min = min(max_len, max(1, self.r_min))
        surv = [1.0] * max_len
        util = [1.0] * max_len
        for k in range(1, max_len):
            c = min(1.0, max(1e-6, float(confs[k - 1]) if k - 1 < len(confs) else 0.0))
            surv[k] = surv[k - 1] * (c ** self.gamma)
            util[k] = util[k - 1] + surv[k]
        best_r, best_tp = max_len, -1.0
        for r in range(r_min, max_len + 1):
            tp = util[r - 1] / max(0.01, self.draft_ms + self.verify_ms[r - 1])
            if tp > best_tp:
                best_tp, best_r = tp, r
        return best_r

    def observe(self, draft_ms: float, verify_size: int, verify_ms: float) -> None:
        a = 0.15
        self.draft_ms = (1.0 - a) * self.draft_ms + a * float(draft_ms)
        if 1 <= verify_size <= 16:
            self.verify_ms[verify_size - 1] = (1.0 - a) * self.verify_ms[verify_size - 1] + a * float(verify_ms)


class DFlash2Drafter:
    """5-layer pure-CUDA DFlash2 block-diffusion drafter with DCut width selection and Climb-7 M=16 copy escalation."""

    def __init__(
        self,
        lib,
        handle,
        slot: int,
        *,
        use_dcut: bool = True,
        use_climb7: bool = True,
        dcut_r_min: int = 2,
        dcut_shared: Optional[DCutController] = None,
    ) -> None:
        bind_df2_api(lib)
        self._lib = lib
        self._h = handle
        self.slot = int(slot)
        self.use_dcut = bool(use_dcut)
        self.use_climb7 = bool(use_climb7)
        self._hm = Climb7HistoryMatcher()
        self._dcut = dcut_shared if dcut_shared is not None else DCutController(r_min=dcut_r_min)
        self._out_block = (ctypes.c_int32 * 16)()
        self._out_confs = (ctypes.c_float * 16)()
        self.n_seen = 0
        self.pending_tok = -1
        self.last_source = 0  # 4 = dflash2, 5 = climb7_copy
        self.last_confs: List[float] = []
        self.last_used_copy = False
        self.last_draft_ms = 0.0
        self.copy_steps = 0
        self.predraft_copy_steps = 0
        self.draft_s = 0.0

    def close(self) -> None:
        pass

    def reset(self, ids: Sequence[int]) -> None:
        self.n_seen = 0
        self.pending_tok = -1
        self.last_source = 0
        self.last_confs = []
        self.last_used_copy = False
        self._hm.reset([])
        if ids:
            self.append(ids)

    def append(self, new: Sequence[int]) -> None:
        if not new:
            return
        if self.pending_tok >= 0:
            self._hm.append([self.pending_tok] + [int(x) for x in new[:-1]])
        elif len(new) > 1:
            self._hm.append([int(x) for x in new[:-1]])
        self.pending_tok = int(new[-1])
        self.n_seen += len(new)

    def observe(self, drafted: int, accepted: int) -> None:
        pass

    def observe_timing(self, verify_size: int, verify_ms: float) -> None:
        if self.use_dcut and not self.last_used_copy:
            self._dcut.observe(self.last_draft_ms, verify_size, verify_ms)

    def propose(self, k: int) -> List[int]:
        if k <= 0 or self.n_seen < 2 or self.pending_tok < 0:
            self.last_source = 0
            self.last_used_copy = False
            return []
        max_block = min(16, int(k) + 1)
        # Pre-draft >=8-gram Climb-7 bypass: 0.00 ms GPU draft when exact long history suffix matches!
        min_copy_k = 8 if max_block < 12 else 10
        if self.use_climb7 and max_block >= 10:
            pre = self._hm.match_long_ngram_predraft(self.pending_tok, 8, min_copy_k, max_block)
            if pre and len(pre) >= 2:
                self.last_draft_ms = 0.0
                self.last_confs = []
                self.last_used_copy = True
                self.last_source = 5
                self.copy_steps += 1
                self.predraft_copy_steps += 1
                return pre[1:max_block]

        b_prop = min(8, max_block)
        ctx_pos = self.n_seen - 1
        t0 = time.perf_counter()
        n_prop = int(self._lib.q4_df2_propose(
            self._h, self.slot, int(self.pending_tok), int(ctx_pos), int(b_prop),
            self._out_block, self._out_confs,
        ))
        dt_s = time.perf_counter() - t0
        self.draft_s += dt_s
        self.last_draft_ms = dt_s * 1000.0
        if n_prop <= 0:
            self.last_source = 0
            self.last_used_copy = False
            return []
        draft = [int(self._out_block[i]) for i in range(1, n_prop + 1)]
        confs = [float(self._out_confs[i]) for i in range(n_prop)]
        self.last_confs = confs
        self.last_used_copy = False

        if self.use_climb7 and max_block >= 10:
            cand = self._hm.match_long_ngram(self.pending_tok, 6, draft, 1, min_copy_k, max_block)
            if not cand:
                cand = self._hm.match_draft_verified(self.pending_tok, draft, min(4, len(draft)), min_copy_k, max_block)
            if cand and len(cand) >= 2:
                self.last_used_copy = True
                self.last_source = 5
                self.copy_steps += 1
                return cand[1:max_block]

        if self.use_dcut:
            vlen = self._dcut.select_verify_len(confs, len(draft) + 1)
            draft = draft[:max(1, vlen - 1)]

        self.last_source = 4
        return draft


# ----------------------------------------------- Shared-Cost Verify Depth Controller (ported from jundot/omlx#6059)
class AcceptanceRates:
    """Empirical conditional acceptance rate p_i per draft position, split on whether prior block accepted in full."""

    LABELS = 512
    PRIOR_LABELS = 8.0

    def __init__(
        self,
        positions: int,
        after_reject: Tuple[float, ...] = (0.72, 0.70, 0.69, 0.75),
        after_full: Tuple[float, ...] = (0.91, 0.86, 0.82),
    ) -> None:
        self.positions = max(1, int(positions))
        self._prior: Dict[Tuple[bool, int], float] = {}
        self._labels: Dict[Tuple[bool, int], deque] = {}
        self._accepted: Dict[Tuple[bool, int], int] = {}
        for full, rates in ((False, after_reject), (True, after_full)):
            for j in range(self.positions):
                key = (full, j)
                self._prior[key] = float(rates[min(j, len(rates) - 1)])
                self._labels[key] = deque(maxlen=self.LABELS)
                self._accepted[key] = 0

    def _key(self, position: int, full: bool) -> Tuple[bool, int]:
        return bool(full), max(0, min(int(position), self.positions - 1))

    def label_count(self, position: int, full: bool = False) -> int:
        return len(self._labels[self._key(position, full)])

    def rate(self, position: int, full: bool = False) -> float:
        key = self._key(position, full)
        labels = self._labels[key]
        return (self._accepted[key] + self.PRIOR_LABELS * self._prior[key]) / (
            len(labels) + self.PRIOR_LABELS
        )

    def add(self, position: int, full: bool, accepted: bool) -> None:
        key = self._key(position, full)
        labels = self._labels[key]
        if len(labels) == labels.maxlen:
            self._accepted[key] -= labels[0]
        val = 1 if accepted else 0
        labels.append(val)
        self._accepted[key] += val

    def snapshot(self) -> Dict[str, List[float]]:
        return {
            "after_reject": [round(self.rate(j, False), 4) for j in range(self.positions)],
            "after_full": [round(self.rate(j, True), 4) for j in range(self.positions)],
            "counts_after_reject": [len(self._labels[(False, j)]) for j in range(self.positions)],
            "counts_after_full": [len(self._labels[(True, j)]) for j in range(self.positions)],
        }


class CostTable:
    """Empirical cycle time T(k) per verify depth over one context bucket (0 = plain B=1, k >= 1 = K=k+1 verify rows)."""

    def __init__(self, costs: Optional[Dict[int, float]] = None, rollback: float = 0.0) -> None:
        self.clean: Dict[int, float] = dict(costs or {})
        self.after_reject: Dict[int, float] = {}
        self.counts: Dict[Tuple[int, bool], int] = {}
        self.samples: Dict[int, int] = {}
        self.measured_at: Dict[int, float] = {}
        self.rollback: float = float(rollback)

    @property
    def costs(self) -> Dict[int, float]:
        """Each measured depth's cycle time stripped of post-rejection rollback overhead."""
        rollback = max(0.0, self.rollback)
        out: Dict[int, float] = {}
        for d in set(self.clean) | set(self.after_reject):
            clean = self.counts.get((d, False), 0) if d in self.clean else 0
            rejected = self.counts.get((d, True), 0) if d in self.after_reject else 0
            total = clean + rejected
            if not total:
                out[d] = self.clean.get(d, self.after_reject.get(d, 0.0) - rollback)
                continue
            out[d] = (
                clean * self.clean.get(d, 0.0)
                + rejected * (self.after_reject.get(d, 0.0) - rollback)
            ) / total
        return out


class DepthStats:
    """Cross-request shared empirical cycle-time tables T(k, ctx_bucket) and per-position acceptance rates p_i.

    Context buckets default to the 3 regimes of Qwen4-35B-A3B QSA:
      - bucket 0 (`0-4K`)  : 0 <= context < 4,096     (dense local QSA, short/medium coding & JSON)
      - bucket 1 (`4K-16K`): 4,096 <= context < 16,384 (sparse top-512-pool QSA transition)
      - bucket 2 (`16K+`)  : context >= 16,384         (long-context sparse QSA regime)
    """

    RATES: Tuple[Tuple[float, ...], Tuple[float, ...]] = (
        (0.72, 0.70, 0.69, 0.75),
        (0.91, 0.86, 0.82),
    )
    CONTEXT_STEP = 4096
    CONTEXT_RANGES = 3
    BUCKET_NAMES = ("0-4K", "4K-16K", "16K+", "64K+")

    def __init__(self, positions: int, context_ranges: int = CONTEXT_RANGES) -> None:
        self.positions = max(1, int(positions))
        self.context_ranges = max(1, int(context_ranges))
        self.tables: Dict[int, CostTable] = {}
        self.clock_ms: float = 0.0
        self.acceptance = AcceptanceRates(self.positions, *self.RATES)
        self.free_k1_labels: int = 0
        self.free_k1_hits: int = 0
        self._lock = threading.RLock()

    def bucket_index(self, context: int) -> int:
        idx = 0
        ctx = max(0, int(context))
        while idx < self.context_ranges - 1 and ctx >= self.CONTEXT_STEP * (4 ** idx):
            idx += 1
        return idx

    def bucket_name(self, context: int) -> str:
        idx = self.bucket_index(context)
        return self.BUCKET_NAMES[min(idx, len(self.BUCKET_NAMES) - 1)]

    def table(self, context: int) -> CostTable:
        """Return the CostTable for `context`'s bucket, warm-copying nearest bucket costs on first touch."""
        with self._lock:
            index = self.bucket_index(context)
            tbl = self.tables.get(index)
            if tbl is None:
                near = min(self.tables, key=lambda k: abs(k - index), default=None)
                tbl = (
                    CostTable()
                    if near is None
                    else CostTable(self.tables[near].costs, self.tables[near].rollback)
                )
                self.tables[index] = tbl
            return tbl

    def snapshot(self) -> Dict[str, Any]:
        with self._lock:
            buckets = {}
            tot_obs = 0
            for idx, tbl in sorted(self.tables.items()):
                nm = self.BUCKET_NAMES[min(idx, len(self.BUCKET_NAMES) - 1)]
                tot_obs += sum(int(c) for c in tbl.samples.values())
                buckets[nm] = {
                    "costs_ms": {str(d): round(v, 3) for d, v in sorted(tbl.costs.items())},
                    "samples": {str(d): int(c) for d, c in sorted(tbl.samples.items())},
                    "rollback_ms": round(tbl.rollback, 3),
                }
            return {
                "positions": self.positions,
                "total_obs": tot_obs,
                "clock_ms": round(self.clock_ms, 2),
                "free_k1_labels": self.free_k1_labels,
                "free_k1_hits": self.free_k1_hits,
                "buckets": buckets,
                "acceptance": self.acceptance.snapshot(),
            }


class DraftDepthController:
    """Shared-cost verify depth controller (`k* = argmax_k E[emitted(k)] / T(k, ctx_bucket)`).

    Ported from `jundot/omlx#6059` (Apache-2.0):
      - Shares per-bucket `CostTable` `T(k, ctx_bucket)` and per-position `AcceptanceRates` `p_i` across requests,
        blended with exponentially decayed per-request statistics (`_own`) so content shifts adapt within cycles.
      - Prunes deeper probes via monotone cost-floor upper bounds (`_plausible()`), permanently avoiding the
        256E MoE `K >= 4..5` verify-cost cliff when acceptance cannot pay back the extra MoE wave.
      - Supports drafting `k* + 1` proposals when cheap so full-accept cycles (`accepted == k*`) compare the
        unverified `k* + 1`-th draft against the target verifier's bonus token (`emitted[k*]`), harvesting an
        exact ground-truth acceptance label at position `k*` without paying `K = k* + 2` MoE verify cost.
    """

    TAU_MS = 400.0
    SPIKE_RATIO = 2.0
    SPIKE_DAMP = 0.25
    ROW_COST = 0.15
    SETTLE_CYCLES = 16
    MIN_SAMPLES = 3
    PROBE_GAP = 8
    STALE_MS = 4000.0
    PROBE_WEIGHT = 0.5
    ROLLBACK_RATE = 0.02
    REQUEST_PRIOR = 8.0
    REQUEST_MEMORY = 0.97
    EXIT_MARGIN = 1.15
    EXIT_STREAK = 16
    EXIT_CONFIRM = 16
    STD_TAX_MAX = 2.0

    def __init__(
        self,
        stats: DepthStats,
        max_depth: int,
        *,
        context: int = 0,
        exit_margin: Optional[float] = None,
        free_label_budget: int = 32,
    ) -> None:
        if exit_margin is not None:
            self.EXIT_MARGIN = min(self.STD_TAX_MAX, max(1.0, float(exit_margin)))
        self.stats = stats
        self.max_depth = max(1, min(int(max_depth), stats.positions))
        self.free_label_budget = max(0, int(free_label_budget))
        self.rates = stats.acceptance
        self.started_ts = time.monotonic()
        self.cycles = 0
        self.exit_streak = 0
        self._streak_spec = 0
        self._warmup: List[int] = [self.max_depth]
        self._plan: List[int] = []
        self._last_probe = 0
        self._last_used = -1
        self._rejected = False
        self._rejecting = False
        self.context = max(0, int(context))
        self.table = stats.table(self.context)
        self.after_full = False
        self._own: Dict[Tuple[bool, int], List[float]] = {}
        self.free_k1_labels = 0
        self.free_k1_hits = 0
        self.cur = self._best()

    @property
    def t(self) -> Dict[int, float]:
        return dict(self.table.costs)

    def advance_context(self, n_tokens: int) -> None:
        """Advance tracked context length on copy-assist cycles without polluting neural acceptance labels."""
        self.context += max(0, int(n_tokens))
        self.table = self.stats.table(self.context)
        self.after_full = False
        self._rejecting = False

    def note_block(self, state_or_drafts: Any, k: int, accepted: Optional[int], emitted: int) -> None:
        """Label the `k` verified draft positions and, on full accept, the first unverified (`k+1`-th) draft."""
        with self.stats._lock:
            self.context += 1 + (int(k) if accepted is None else int(accepted))
            self.table = self.stats.table(self.context)
            raw = getattr(state_or_drafts, "block_drafts", state_or_drafts)
            tokens: Optional[List[int]] = None
            if raw is not None:
                if hasattr(raw, "tolist"):
                    tokens = [int(x) for x in raw.tolist()]
                elif isinstance(raw, (list, tuple)):
                    tokens = [int(x) for x in raw]
            full = False
            if tokens is not None and accepted is not None:
                k_clamped = min(int(k), len(tokens))
                for j in range(min(k_clamped, int(accepted) + 1, self.max_depth)):
                    self._label(j, j < int(accepted))
                if int(accepted) == k_clamped < len(tokens):
                    full = int(tokens[k_clamped]) == int(emitted)
                    if k_clamped < self.max_depth:
                        self._label(k_clamped, full)
                        self.free_k1_labels += 1
                        self.stats.free_k1_labels += 1
                        if full:
                            self.free_k1_hits += 1
                            self.stats.free_k1_hits += 1
                elif int(accepted) == k_clamped > 0:
                    full = True
            self.after_full = full
            self._rejecting = accepted is not None and int(accepted) < int(k)

    def _label(self, position: int, accepted: bool) -> None:
        own = self._own.setdefault((self.after_full, position), [0.0, 0.0])
        own[0] = own[0] * self.REQUEST_MEMORY + (1.0 if accepted else 0.0)
        own[1] = own[1] * self.REQUEST_MEMORY + 1.0
        self.rates.add(position, self.after_full, accepted)

    def _chance(self, position: int) -> float:
        shared = self.rates.rate(position, self.after_full)
        accepted, seen = self._own.get((self.after_full, position), (0.0, 0.0))
        return (accepted + self.REQUEST_PRIOR * shared) / (seen + self.REQUEST_PRIOR)

    def observe(self, used: int, accepted: int, cycle_ms: float, time_sample: bool = True) -> None:
        with self.stats._lock:
            self.cycles += 1
            used = max(0, min(int(used), self.max_depth))
            if time_sample:
                self._measure(used, max(0.0, float(cycle_ms)))
            self._rejected = self._rejecting
            if self._losing():
                self.exit_streak += 1
                if used > 0 and time_sample:
                    self._streak_spec += 1
            else:
                self.exit_streak = 0
                self._streak_spec = 0
            if self._plan:
                self._plan.pop(0)
                if self._plan:
                    self.cur = self._plan[0]
                    return
                self._last_probe = self.cycles
            self.cur = self._best()
            if (
                self.cycles >= self.SETTLE_CYCLES
                and self.cycles - self._last_probe >= self.PROBE_GAP
            ):
                self._plan = self._probe_plan()
                if self._plan:
                    self.cur = self._plan[0]
            if not self._plan and self.cycles >= self.SETTLE_CYCLES:
                self._warmup = []

    def _probe_plan(self) -> List[int]:
        table = self.table
        unmeasured = [d for d in range(self.max_depth, 0, -1) if not table.samples.get(d)]
        plain = table.samples.get(0, 0)
        if unmeasured or not plain:
            plan = unmeasured[:1] + [d for d in unmeasured for _ in range(2)]
            return plan + [0] * (0 if plain >= 2 else 3 - plain)
        costs = table.costs
        shallower = list(range(self.cur - 1, 0, -1))
        candidates = shallower + [d for d in self._plausible() if d > self.cur or not d]
        stale = [
            d
            for d in candidates
            if table.samples.get(d, 0) < self.MIN_SAMPLES
            or self.stats.clock_ms - table.measured_at.get(d, -math.inf) > self.STALE_MS
            or (d < self.cur and costs.get(d, 0.0) > costs.get(self.cur, math.inf))
        ]
        if not stale:
            return []
        d = stale[0]
        return [d] * (3 if d > self._last_used + 1 else 2)

    def _plausible(self) -> List[int]:
        expected, costs = self._expected(), self._costs()
        best = max(expected[d] / costs[d] for d in range(1, self.max_depth + 1))
        floor = [min(costs[1], costs[0]) if self.table.samples.get(0) else costs[1]]
        for d in range(2, self.max_depth + 1):
            floor.append(min(costs[d], max(costs[1:d])))
        hopes = {
            d: expected[d] / max(1e-6, floor[d - 1])
            for d in range(1, self.max_depth + 1)
        }
        depths = sorted((d for d in hopes if hopes[d] >= best), key=lambda d: hopes[d], reverse=True)
        return depths + [0]

    def _measure(self, depth: int, ms: float) -> None:
        table = self.table
        self.stats.clock_ms += ms
        steady, self._last_used = (depth == self._last_used), depth
        if not steady:
            return
        count = table.samples.get(depth, 0)
        table.samples[depth] = count + 1
        table.measured_at[depth] = self.stats.clock_ms
        book = table.after_reject if self._rejected else table.clean
        key = (depth, self._rejected)
        seen = table.counts.get(key, 0)
        table.counts[key] = seen + 1
        if not seen or depth not in book:
            book[depth] = ms
        else:
            rate = max(1.0 - math.exp(-ms / self.TAU_MS), 1.0 / (seen + 1))
            if self._plan:
                rate = max(rate, self.PROBE_WEIGHT)
            if ms > self.SPIKE_RATIO * book[depth]:
                rate *= self.SPIKE_DAMP
            book[depth] += rate * (ms - book[depth])
        if depth in table.clean and depth in table.after_reject:
            gap = table.after_reject[depth] - table.clean[depth]
            table.rollback += self.ROLLBACK_RATE * (gap - table.rollback)

    def _cost(self, depth: int, costs: Dict[int, float]) -> float:
        if depth in costs:
            return costs[depth]
        known = sorted(d for d in costs if d > 0)
        if depth == 0:
            return min((costs[d] for d in known), default=1.0)
        lower = [d for d in known if d < depth]
        upper = [d for d in known if d > depth]
        if lower and upper:
            lo, hi = lower[-1], upper[0]
            return costs[lo] + (costs[hi] - costs[lo]) * (depth - lo) / (hi - lo)
        side = lower[-2:] if lower else upper[:2]
        if len(side) == 2 and costs[side[1]] > costs[side[0]]:
            slope = (costs[side[1]] - costs[side[0]]) / (side[1] - side[0])
        elif side:
            slope = self.ROW_COST * costs[side[0]]
        else:
            return 1.0 + self.ROW_COST * (depth - 1)
        ref = side[-1] if lower else side[0]
        return max(1e-3, costs[ref] + slope * (depth - ref))

    def _expected(self) -> List[float]:
        expected = [1.0]
        run = 1.0
        for j in range(self.max_depth):
            run *= self._chance(j)
            expected.append(expected[-1] + run)
        return expected

    def _costs(self) -> List[float]:
        costs = self.table.costs
        return [max(1e-6, self._cost(d, costs)) for d in range(self.max_depth + 1)]

    def _scores(self) -> List[float]:
        costs = self._costs()
        rollback = max(0.0, self.table.rollback)
        scores = [1.0 / costs[0]]
        expected = run = 1.0
        for j in range(self.max_depth):
            run *= self._chance(j)
            expected += run
            scores.append(expected / (costs[j + 1] + rollback * (1.0 - run)))
        return scores

    def _best(self) -> int:
        scores = self._scores()
        return max(range(1, self.max_depth + 1), key=scores.__getitem__)

    def _losing(self) -> bool:
        if not self.table.samples.get(0):
            return False
        scores = self._scores()
        return max(scores[1:]) < scores[0] * self.EXIT_MARGIN

    def should_exit(self) -> bool:
        return (
            not self._warmup
            and self.exit_streak >= self.EXIT_STREAK
            and self._streak_spec >= self.EXIT_CONFIRM
        )

    def proposal_count(self) -> int:
        """Selected number of draft proposals `k*` to verify on the next cycle (`0` = plain B=1 decode)."""
        if self.should_exit():
            return 0
        return max(0, min(int(self.cur), self.max_depth))

    def draft_plan(self, room_drafts: int, *, cheap_extra_row: bool = True) -> Tuple[int, int]:
        """Return `(k_verify, k_draft)`.

        When `0 < k_verify < max_depth` and drafting one extra proposal is cheap (`cheap_extra_row=True` for
        block/lookup/SAM drafters, or during `after_full` / label-warming for chained MTP), requests `k_draft = k_verify + 1`
        proposals while verifying only `k_verify` (`K = k_verify + 1` target rows). Whenever all `k_verify` rows
        accept, `emitted[k_verify]` yields a free ground-truth label for position `k_verify` via `note_block()`.
        """
        room = max(0, int(room_drafts))
        if room <= 0:
            return 0, 0
        k_verify = min(self.proposal_count(), room)
        if k_verify <= 0:
            return 0, 0
        k_draft = k_verify
        if k_verify < self.max_depth:
            want_extra = (
                cheap_extra_row
                or self.rates.label_count(k_verify, self.after_full) < self.free_label_budget
            )
            if want_extra:
                k_draft = min(self.max_depth, k_verify + 1)
        return k_verify, k_draft


# ----------------------------------------------------------------------------------------------- ctypes
def bind_spec_api(lib) -> None:
    c_i32p = ctypes.POINTER(ctypes.c_int32)
    lib.q4_spec_init.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.q4_spec_init.restype = ctypes.c_int
    lib.q4_spec_free.argtypes = [ctypes.c_void_p]
    lib.q4_spec_free.restype = None
    lib.q4_spec_step.argtypes = [ctypes.c_void_p, ctypes.c_int, c_i32p, ctypes.c_int, ctypes.c_int,
                                 ctypes.c_void_p, c_i32p, ctypes.c_float, ctypes.c_float, ctypes.c_uint64, c_i32p]
    lib.q4_spec_step.restype = ctypes.c_int
    lib.q4_spec_verify.argtypes = [ctypes.c_void_p, ctypes.c_int, c_i32p, ctypes.c_int, ctypes.c_int,
                                   ctypes.c_void_p, c_i32p, ctypes.c_float, ctypes.c_float, ctypes.c_uint64,
                                   c_i32p, ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_float),
                                   ctypes.POINTER(ctypes.c_float)]
    lib.q4_spec_verify.restype = ctypes.c_int
    lib.q4_spec_commit.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.q4_spec_commit.restype = ctypes.c_int
    lib.q4_spec_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulonglong)]
    lib.q4_spec_stats.restype = None
    lib.q4_spec_state_floats.argtypes = []
    lib.q4_spec_state_floats.restype = ctypes.c_size_t
    lib.q4_spec_dump_state.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.q4_spec_dump_state.restype = ctypes.c_int
    lib.q4_spec_get_logits.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.POINTER(ctypes.c_float)]
    lib.q4_spec_get_logits.restype = None
    # base API used by the runner (idempotent with the serve module's bindings)
    lib.q4_slot_reset.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.q4_prefill_chunk.argtypes = [ctypes.c_void_p, ctypes.c_int, c_i32p, ctypes.c_int, ctypes.c_int,
                                     ctypes.c_void_p, c_i32p, ctypes.c_int]
    lib.q4_prefill_chunk.restype = ctypes.c_int32
    lib.q4_batch_decode.argtypes = [ctypes.c_void_p, ctypes.c_int, c_i32p, c_i32p, c_i32p, ctypes.c_void_p,
                                    c_i32p, c_i32p, ctypes.POINTER(ctypes.c_float)]
    lib.q4_batch_decode.restype = ctypes.c_int
    lib.q4_batch_decode_sampled.argtypes = [ctypes.c_void_p, ctypes.c_int, c_i32p, c_i32p, c_i32p,
                                            ctypes.c_void_p, c_i32p, ctypes.POINTER(ctypes.c_float),
                                            ctypes.POINTER(ctypes.c_float), ctypes.POINTER(ctypes.c_uint64), c_i32p]
    lib.q4_batch_decode_sampled.restype = ctypes.c_int
    lib.q4_sample_last_gpu.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_uint64]
    lib.q4_sample_last_gpu.restype = ctypes.c_int32
    if hasattr(lib, "q4_spec_self_draft_step"):
        lib.q4_spec_self_draft_step.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int32, ctypes.c_int,
                                                ctypes.c_void_p, c_i32p, ctypes.c_int, ctypes.c_int]
        lib.q4_spec_self_draft_step.restype = ctypes.c_int32
        bind_sam_api(lib)
    bind_mtp_api(lib)
    bind_df2_api(lib)


# ----------------------------------------------------------------------------------------------- runner
_DC_DRAFTER_KINDS = ("mtp_dc", "mtp_v2", "mtp_sam_dc", "mtp_v2_sam", "sam_dc")


class SpecRunner:
    """Single-slot generation with optional speculative decoding. use_spec=False is the exact production
    non-speculative path (chunked prefill + B=1 graph decode) and serves as the parity baseline."""

    def __init__(self, lib, handle, ple_ptr, ple_rows_for_slice: Callable[[List[int], List[int]], List[int]],
                 ple_n_heads: int = 16, max_k: int = 8, stop_ids: Optional[set] = None,
                 prefill_chunk: int = 128, max_ngram: int = 4, min_ngram: int = 2,
                 drafter_kind: str = "sam", tok=None, mtp_gguf: str = "",
                 depth_controller: Optional[bool] = None,
                 depth_stats: Optional[DepthStats] = None,
                 exit_margin: float = 1.02,
                 free_label_budget: int = 32) -> None:
        self.lib, self.h, self.ple_ptr = lib, handle, ple_ptr
        self.ple_rows_for_slice = ple_rows_for_slice
        self.nh = ple_n_heads
        self.max_k = int(max_k)
        self.stop_ids = set(stop_ids or ())
        self.prefill_chunk = prefill_chunk
        self.max_ngram, self.min_ngram = max_ngram, min_ngram
        self.drafter_kind = drafter_kind
        self.use_depth_controller = (
            (drafter_kind in _DC_DRAFTER_KINDS) if depth_controller is None else bool(depth_controller)
        )
        self.exit_margin = float(exit_margin)
        self.free_label_budget = int(free_label_budget)
        self.depth_stats: Optional[DepthStats] = (
            depth_stats if depth_stats is not None
            else (DepthStats(max(1, self.max_k - 1)) if self.use_depth_controller else None)
        )
        self.idiom_bank = (
            encode_idiom_bank(tok)
            if (tok is not None and drafter_kind in ("sam", "sam_dc", "mtp_sam", "mtp_sam_dc"))
            else None
        )
        bind_spec_api(lib)
        if mtp_gguf:
            self.mtp_info = load_mtp_gguf(lib, handle, mtp_gguf)
        else:
            self.mtp_info = None
        rc = lib.q4_spec_init(handle, self.max_k)
        if rc != 0:
            raise RuntimeError(f"q4_spec_init failed rc={rc}")
        self._emit = (ctypes.c_int32 * 16)()
        self._one_slot = (ctypes.c_int32 * 1)()
        self._one_tok = (ctypes.c_int32 * 1)()
        self._one_pos = (ctypes.c_int32 * 1)()
        self._one_out = (ctypes.c_int32 * 1)()
        self._one_t = (ctypes.c_float * 1)()
        self._one_p = (ctypes.c_float * 1)()
        self._one_s = (ctypes.c_uint64 * 1)()
        self._ple1 = (ctypes.c_int32 * ple_n_heads)()

    def _make_drafter(self, ctx_hint: int = 4096, slot: int = 0):
        if self.drafter_kind in _DFLASH2_DRAFTER_KINDS:
            return DFlash2Drafter(
                self.lib, self.h, slot=slot,
                use_dcut=(self.drafter_kind in ("dflash2_dcut", "dflash2_copy")),
                use_climb7=(self.drafter_kind == "dflash2_copy"),
            )
        if self.drafter_kind in ("mtp", "mtp_fixed", "mtp_sam", "mtp_dc", "mtp_v2", "mtp_sam_dc", "mtp_v2_sam"):
            sam_assist = None
            sam_min_len = 8 if self.drafter_kind == "mtp_v2_sam" else 4
            if self.drafter_kind in ("mtp_sam", "mtp_sam_dc", "mtp_v2_sam"):
                sam_assist = SamDrafter(self.lib, min_ctx_len=2, adaptive=True,
                                        idiom_bank=self.idiom_bank, max_ctx_hint=max(512, ctx_hint + 512))
            # When governed by Shared-Cost DraftDepthController, run single-CUDA-graph fixed chain (`adaptive=0`)
            c_adaptive = (self.drafter_kind not in ("mtp_fixed", "mtp_dc", "mtp_v2", "mtp_sam_dc", "mtp_v2_sam")) and not self.use_depth_controller
            return MtpDrafter(self.lib, self.h, slot=slot, adaptive=c_adaptive, sam_assist=sam_assist, sam_min_len=sam_min_len)
        if self.drafter_kind == "ngram":
            return NgramDrafter(self.max_ngram, self.min_ngram)
        adaptive = (self.drafter_kind != "sam_ungated") and not self.use_depth_controller
        idioms = self.idiom_bank if self.drafter_kind in ("sam", "sam_dc") else None
        return SamDrafter(self.lib, min_ctx_len=self.min_ngram, adaptive=adaptive,
                          idiom_bank=idioms, max_ctx_hint=max(512, ctx_hint + 512))

    def prefill(self, slot: int, prompt_ids: List[int], temperature: float, top_p: float, seed: int,
                drafter_obj=None) -> int:
        lib = self.lib
        lib.q4_slot_reset(self.h, slot)
        pos = 0
        tail: List[int] = []
        greedy = -1
        n = len(prompt_ids)
        while pos < n:
            take = min(self.prefill_chunk, n - pos)
            sub = prompt_ids[pos:pos + take]
            ple = self.ple_rows_for_slice(tail, sub)
            last = 1 if pos + take == n else 0
            greedy = int(lib.q4_prefill_chunk(self.h, slot, (ctypes.c_int32 * take)(*sub), pos, take, self.ple_ptr,
                                              (ctypes.c_int32 * len(ple))(*ple), last))
            if greedy < -50:
                raise RuntimeError(f"prefill failed rc={greedy}")
            if drafter_obj is not None:
                drafter_obj.append(sub)
            tail = (tail + sub)[-8:]
            pos += take
        if temperature > 1e-5:
            return int(lib.q4_sample_last_gpu(self.h, temperature, top_p, seed & _MASK64))
        return greedy

    def decode_one(self, slot: int, tok: int, pos: int, hist: List[int], temperature: float, top_p: float,
                   seed: int) -> int:
        # O(1) 7-token slice instead of O(ctx) hist[:-1] copy (critical at 16K-128K context!)
        ple = self.ple_rows_for_slice(hist[-8:-1], [tok])
        for j in range(self.nh):
            self._ple1[j] = ple[j]
        self._one_slot[0], self._one_tok[0], self._one_pos[0] = slot, tok, pos
        self._one_t[0], self._one_p[0], self._one_s[0] = temperature, top_p, seed & _MASK64
        rc = self.lib.q4_batch_decode_sampled(self.h, 1, self._one_slot, self._one_tok, self._one_pos, self.ple_ptr,
                                              self._ple1, self._one_t, self._one_p, self._one_s, self._one_out)
        if rc != 0:
            raise RuntimeError(f"decode failed rc={rc}")
        return int(self._one_out[0])

    def generate(self, slot: int, prompt_ids: List[int], max_new: int = 256, temperature: float = 0.0,
                 top_p: float = 1.0, seed: int = 1234, use_spec: bool = True,
                 drafter: Optional[Callable[[List[int], int], List[int]]] = None) -> Tuple[List[int], dict]:
        """Returns (generated token ids, stats). `drafter(hist, k)` overrides the built-in drafter (tests)."""
        rng = (seed * 0x9E3779B97F4A7C15 + 1) & _MASK64

        def next_seed() -> int:
            nonlocal rng
            rng = (rng + 0x9E3779B97F4A7C15) & _MASK64
            return rng

        ng = self._make_drafter(len(prompt_ids) + max_new, slot=slot) if (use_spec and drafter is None) else None
        use_dc = bool(use_spec and self.use_depth_controller and temperature <= 1e-5 and self.max_k >= 2)
        if use_dc and self.depth_stats is None:
            self.depth_stats = DepthStats(max(1, self.max_k - 1))
        ctrl: Optional[DraftDepthController] = (
            DraftDepthController(
                self.depth_stats,
                self.max_k - 1,
                context=len(prompt_ids) + 1,
                exit_margin=self.exit_margin,
                free_label_budget=self.free_label_budget,
            )
            if use_dc and self.depth_stats is not None
            else None
        )
        cheap_extra = (drafter is not None) or not isinstance(ng, MtpDrafter)
        t0 = time.perf_counter()
        first = self.prefill(slot, list(prompt_ids), temperature, top_p, next_seed(), drafter_obj=ng)
        t_prefill = time.perf_counter() - t0
        out: List[int] = [first]
        hist: List[int] = list(prompt_ids) + [first]
        if ng is not None:
            ng.append([first])
        st = {"steps": 0, "spec_steps": 0, "plain_steps": 0, "drafted": 0, "accepted": 0, "emitted_spec": 0,
              "idiom_steps": 0, "mtp_steps": 0, "free_k1_labels": 0, "free_k1_hits": 0,
              "draft_s": 0.0, "verify_s": 0.0,
              "accept_hist": [0] * (self.max_k + 1), "k_hist": {}, "k_star_hist": {}}
        t1 = time.perf_counter()
        done = first in self.stop_ids
        while not done and len(out) < max_new:
            pending = hist[-1]
            pos = len(hist) - 1
            room = max_new - len(out)
            draft: List[int] = []
            full_draft: List[int] = []
            copy_cycle = False
            dt_draft = 0.0
            k_verify = 0
            if use_spec and room > 1:
                if ctrl is not None:
                    # High-confidence SpecSAM copy assist (zero neural draft cost, never pollutes neural DepthStats)
                    if isinstance(ng, MtpDrafter) and ng._sam is not None:
                        td0 = time.perf_counter()
                        sd = ng.try_sam_propose(min(self.max_k - 1, room - 1))
                        if sd:
                            dt_draft = time.perf_counter() - td0
                            st["draft_s"] += dt_draft
                            sam_cap = (self.max_k - 1) if ng._sam.last_n >= 12 else min(3, self.max_k - 1)
                            draft = sd[:min(sam_cap, room - 1)]
                            full_draft = draft
                            k_verify = len(draft)
                            copy_cycle = True
                    if not copy_cycle:
                        k_verify, k_draft = ctrl.draft_plan(min(self.max_k - 1, room - 1), cheap_extra_row=cheap_extra)
                        st["k_star_hist"][k_verify] = st["k_star_hist"].get(k_verify, 0) + 1
                        if k_verify > 0:
                            td0 = time.perf_counter()
                            raw_d = (
                                drafter(hist, k_draft)
                                if drafter is not None
                                else (ng.propose(k_draft, allow_sam=False) if isinstance(ng, MtpDrafter) else ng.propose(k_draft))
                            )
                            dt_draft = time.perf_counter() - td0
                            st["draft_s"] += dt_draft
                            full_draft = list(raw_d[:k_draft])
                            draft = full_draft[:k_verify]
                else:
                    kd = min(self.max_k - 1, room - 1)
                    td0 = time.perf_counter()
                    draft = (drafter(hist, kd) if drafter is not None else ng.propose(kd))[:kd]
                    dt_draft = time.perf_counter() - td0
                    st["draft_s"] += dt_draft
                    full_draft = draft
                    k_verify = len(draft)
            st["steps"] += 1
            if draft:
                toks = [pending] + [int(x) for x in draft]
                kw = len(toks)
                st["k_hist"][kw] = st["k_hist"].get(kw, 0) + 1
                ple = self.ple_rows_for_slice(hist[-8:-1], toks)
                tv0 = time.perf_counter()
                n = self.lib.q4_spec_step(self.h, slot, (ctypes.c_int32 * kw)(*toks), pos, kw, self.ple_ptr,
                                          (ctypes.c_int32 * len(ple))(*ple), temperature, top_p, next_seed(),
                                          self._emit)
                dt_verify = time.perf_counter() - tv0
                st["verify_s"] += dt_verify
                if n <= 0:
                    raise RuntimeError(f"q4_spec_step failed rc={n}")
                emitted = [int(self._emit[i]) for i in range(n)]
                st["spec_steps"] += 1
                st["drafted"] += kw - 1
                st["accepted"] += n - 1
                st["emitted_spec"] += n
                st["accept_hist"][n - 1] += 1
                if ng is not None:
                    src = getattr(ng, "last_source", 0)
                    if src == 2:
                        st["idiom_steps"] += 1
                    elif src == 3:
                        st["mtp_steps"] += 1
                    if hasattr(ng, "observe"):
                        ng.observe(kw - 1, n - 1)
                if ctrl is not None:
                    if copy_cycle:
                        ctrl.advance_context(n)
                        ctrl.observe(kw - 1, n - 1, (dt_draft + dt_verify) * 1000.0, time_sample=False)
                    else:
                        dt_d_steady = (
                            dt_draft * ((kw - 1) / float(len(full_draft)))
                            if (not cheap_extra and len(full_draft) > (kw - 1) > 0)
                            else dt_draft
                        )
                        ctrl.note_block(full_draft, kw - 1, n - 1, emitted[-1])
                        ctrl.observe(kw - 1, n - 1, (dt_d_steady + dt_verify) * 1000.0, time_sample=True)
            else:
                st["k_hist"][1] = st["k_hist"].get(1, 0) + 1
                tv0 = time.perf_counter()
                emitted = [self.decode_one(slot, pending, pos, hist, temperature, top_p, next_seed())]
                dt_verify = time.perf_counter() - tv0
                st["verify_s"] += dt_verify
                st["plain_steps"] += 1
                if ctrl is not None and room > 1:
                    ctrl.note_block([], 0, 0, emitted[0])
                    ctrl.observe(0, 0, (dt_draft + dt_verify) * 1000.0, time_sample=(k_verify == 0))
            for tkn in emitted:
                out.append(tkn)
                hist.append(tkn)
                if tkn in self.stop_ids or len(out) >= max_new:
                    done = True
                    break
            if ng is not None:
                ng.append(emitted)
        t_dec = time.perf_counter() - t1
        if ng is not None and hasattr(ng, "close"):
            ng.close()
        if ctrl is not None:
            st["free_k1_labels"] = ctrl.free_k1_labels
            st["free_k1_hits"] = ctrl.free_k1_hits
            st["ctx_bucket"] = self.depth_stats.bucket_name(ctrl.context) if self.depth_stats is not None else "0-4K"
            st["depth_controller"] = self.depth_stats.snapshot() if self.depth_stats is not None else None
        else:
            st["depth_controller"] = None
        st["prefill_s"] = round(t_prefill, 4)
        st["decode_s"] = round(t_dec, 4)
        st["draft_s"] = round(st["draft_s"], 5)
        st["verify_s"] = round(st["verify_s"], 5)
        st["mean_draft_ms"] = round((st["draft_s"] * 1000.0) / max(1, st["steps"]), 3)
        st["mean_verify_ms"] = round((st["verify_s"] * 1000.0) / max(1, st["steps"]), 3)
        st["n_out"] = len(out)
        st["decode_tps"] = round((len(out) - 1) / max(t_dec, 1e-9), 2)
        st["alpha"] = round(st["accepted"] / max(1, st["drafted"]), 4)
        st["tokens_per_step"] = round((len(out) - 1) / max(1, st["steps"]), 3)
        st["tokens_per_spec_step"] = round(st["emitted_spec"] / max(1, st["spec_steps"]), 3)
        return out, st


# ----------------------------------------------------------------------------------------------- simulation
def simulate_acceptance(prompt_ids: List[int], out_ids: List[int], max_k: int = 8, max_ngram: int = 4,
                        min_ngram: int = 2, drafter_kind: str = "sam", lib=None, idiom_bank=None) -> dict:
    """Exact greedy spec-decode replay on a greedy transcript (out_ids[0] = first sampled token)."""
    hist = list(prompt_ids) + [out_ids[0]]
    if drafter_kind == "ngram":
        ng = NgramDrafter(max_ngram, min_ngram)
    else:
        ng = SamDrafter(lib=lib, min_ctx_len=min_ngram, adaptive=(drafter_kind != "sam_ungated"),
                        idiom_bank=(idiom_bank if drafter_kind == "sam" else None),
                        max_ctx_hint=len(prompt_ids) + len(out_ids) + 64)
    ng.reset(hist)
    i = 0  # index in out_ids of the pending token
    steps = spec_steps = drafted = accepted = idiom_steps = 0
    k_hist: Dict[int, int] = {}
    while i < len(out_ids) - 1:
        room = len(out_ids) - 1 - i
        draft = ng.propose(min(max_k - 1, room))
        n_acc = 0
        while n_acc < len(draft) and draft[n_acc] == out_ids[i + 1 + n_acc]:
            n_acc += 1
        steps += 1
        if draft:
            kw = len(draft) + 1
            k_hist[kw] = k_hist.get(kw, 0) + 1
            spec_steps += 1
            drafted += len(draft)
            accepted += n_acc
            if getattr(ng, "last_source", 0) == 2:
                idiom_steps += 1
            if hasattr(ng, "observe"):
                ng.observe(len(draft), n_acc)
        else:
            k_hist[1] = k_hist.get(1, 0) + 1
        n_emit = min(n_acc + 1, room)
        new = out_ids[i + 1:i + 1 + n_emit]
        hist.extend(new)
        ng.append(new)
        i += n_emit
    if hasattr(ng, "close"):
        ng.close()
    gen = len(out_ids) - 1
    return {"tokens": gen, "steps": steps, "spec_steps": spec_steps, "plain_steps": steps - spec_steps,
            "idiom_steps": idiom_steps, "drafted": drafted, "accepted": accepted,
            "alpha": round(accepted / max(1, drafted), 4), "tokens_per_step": round(gen / max(1, steps), 3),
            "draft_coverage": round(spec_steps / max(1, steps), 3), "k_hist": k_hist}


# ----------------------------------------------------------------------------------------------- bench
BENCH_PROMPTS = [
    ("code", [{"role": "user", "content":
        "Here is a Python function:\n\n```python\ndef moving_average(values, window):\n    if window <= 0:\n"
        "        raise ValueError('window must be positive')\n    out = []\n    total = 0.0\n    for i, v in enumerate(values):\n"
        "        total += v\n        if i >= window:\n            total -= values[i - window]\n        if i >= window - 1:\n"
        "            out.append(total / window)\n    return out\n```\n\nRewrite it with full type hints and a docstring, "
        "add a `min_periods` parameter, and keep the same variable names. Output only the code."}]),
    ("json_tool", [{"role": "system", "content": "You are a tool-calling assistant. Reply ONLY with a JSON object "
        "{\"name\": ..., \"arguments\": {...}} calling the right tool."},
        {"role": "user", "content": "Tools: get_weather(city: str, unit: 'c'|'f'), search_flights(origin: str, "
        "destination: str, date: str, passengers: int), book_hotel(city: str, check_in: str, check_out: str, "
        "guests: int). Request: find flights from San Francisco (SFO) to Tokyo (HND) on 2026-12-19 for 2 "
        "passengers, then give me the JSON for the call. Repeat the call JSON 3 times, once per date "
        "2026-12-19, 2026-12-20, 2026-12-21."}]),
    ("prose", [{"role": "user", "content": "Write a 200-word explanation of how speculative decoding speeds up "
        "large language model inference, for a technical blog."}]),
    ("code_edit", [{"role": "user", "content":
        "```python\nclass RingBuffer:\n    def __init__(self, capacity):\n        self.capacity = capacity\n"
        "        self.items = [None] * capacity\n        self.head = 0\n        self.size = 0\n\n    def push(self, item):\n"
        "        self.items[(self.head + self.size) % self.capacity] = item\n        if self.size < self.capacity:\n"
        "            self.size += 1\n        else:\n            self.head = (self.head + 1) % self.capacity\n\n"
        "    def pop(self):\n        if self.size == 0:\n            raise IndexError('pop from empty buffer')\n"
        "        item = self.items[self.head]\n        self.items[self.head] = None\n"
        "        self.head = (self.head + 1) % self.capacity\n        self.size -= 1\n        return item\n```\n\n"
        "Rename `items` to `slots` and `size` to `count` everywhere, add type hints, and output the full class only."}]),
    ("json_extract", [{"role": "user", "content": "Convert this into a JSON array of objects with keys name, role, "
        "team, start_year:\n- Alice Chen, staff engineer, infra, 2019\n- Bob Ortiz, designer, product, 2021\n- "
        "Carol Singh, manager, infra, 2017\n- Dan Wu, data scientist, research, 2022\n- Eve Park, SRE, infra, 2020\n"
        "- Frank Li, PM, product, 2018\nOutput JSON only."}]),
    ("prose_qa", [{"role": "user", "content": "In about 150 words, what are the trade-offs between mixture-of-"
        "experts and dense transformer models?"}]),
]


def run_bench(args) -> int:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from awzeal_qwen4_engine import format_qwen4_messages  # noqa: E402
    from awzeal_qwen4_v2_serve import AwzealQwen4V2Engine  # noqa: E402

    t_load = time.perf_counter()
    eng = AwzealQwen4V2Engine(args.gguf, lib_path=args.lib, max_ctx=args.max_ctx, n_slots=2,
                              max_pages=args.max_pages, kv_quant=args.kv_quant, ple_in_ram=False)
    t_load = time.perf_counter() - t_load
    cfgs = [(int(k), int(m)) for k, m in (c.split(":") for c in args.configs.split(","))] if args.configs else [(args.k, args.min_ngram)]
    kmax = max(k for k, _ in cfgs)
    runners = {c: SpecRunner(eng.lib, eng.handle, eng.ple_ptr, eng.ple_rows_for_slice, ple_n_heads=eng.ple_n_heads,
                             max_k=c[0], stop_ids=eng.stop_ids, max_ngram=args.max_ngram, min_ngram=c[1],
                             drafter_kind=args.drafter, tok=eng.tok, mtp_gguf=args.mtp_gguf)
               for c in sorted(set(cfgs), key=lambda c: -c[0])}  # first init sizes checkpoints for kmax
    sr0 = runners[cfgs[0]]
    results = []
    all_ok = True
    for name, msgs in BENCH_PROMPTS:
        ids = eng.tok.encode(format_qwen4_messages(msgs, enable_thinking=False))
        # warm: full-length baseline (CUDA graphs, allocs, PLE mmap page cache for exactly these rows) + spec graphs
        sr0.generate(0, ids, max_new=args.max_new, temperature=0.0, use_spec=False)
        for c, sr in runners.items():
            sr.generate(1, ids, max_new=24, temperature=0.0, use_spec=True)
        base, sb = sr0.generate(0, ids, max_new=args.max_new, temperature=0.0, use_spec=False)
        for c in cfgs:
            spec, ss = runners[c].generate(1, ids, max_new=args.max_new, temperature=0.0, use_spec=True)
            n_same = 0
            for a, b in zip(base, spec):
                if a != b:
                    break
                n_same += 1
            ok = base == spec
            all_ok &= ok
            row = {"prompt": name, "k": c[0], "min_ngram": c[1], "prompt_tokens": len(ids), "parity": ok,
                   "match_prefix": n_same, "base_tokens": len(base), "spec_tokens": len(spec),
                   "base_tps": sb["decode_tps"], "spec_tps": ss["decode_tps"],
                   "speedup": round(ss["decode_tps"] / max(1e-9, sb["decode_tps"]), 3),
                   "alpha": ss["alpha"], "tokens_per_step": ss["tokens_per_step"],
                   "tokens_per_spec_step": ss["tokens_per_spec_step"], "spec_steps": ss["spec_steps"],
                   "plain_steps": ss["plain_steps"], "accept_hist": ss["accept_hist"],
                   "sim": simulate_acceptance(ids, base, c[0], args.max_ngram, c[1], drafter_kind=args.drafter,
                                              lib=eng.lib, idiom_bank=runners[c].idiom_bank),
                   "text_head": eng.tok.decode(spec[:40])}
            results.append(row)
            print(json.dumps(row), flush=True)
    # kernel-level step costs on the full model: B=1 graph decode vs K-row verify (+ worst-case rollback commit)
    micro = {}
    if args.micro:
        ids = eng.tok.encode(format_qwen4_messages(BENCH_PROMPTS[0][1], enable_thinking=False))
        first = sr0.prefill(1, ids, 0.0, 1.0, 0)
        pos = len(ids)
        one = lambda a: (ctypes.c_int32 * 1)(a)  # noqa: E731
        outg = (ctypes.c_int32 * 1)()
        p1 = (ctypes.c_int32 * 16)(*eng.ple_rows_for_slice(ids, [first]))
        tk = (ctypes.c_int32 * 16)()

        def med(fn, n=args.micro):
            ts = []
            for _ in range(n):
                t0 = time.perf_counter()
                fn()
                ts.append(time.perf_counter() - t0)
            ts.sort()
            return round(ts[len(ts) // 2] * 1e3, 4)
        micro["decode_B1_ms"] = med(lambda: eng.lib.q4_batch_decode(eng.handle, 1, one(1), one(first), one(pos), eng.ple_ptr, p1, outg, None))
        for kw in range(2, kmax + 1):
            toks = [first] * kw
            pk = eng.ple_rows_for_slice(ids, toks)
            ta, tp_ = (ctypes.c_int32 * kw)(*toks), (ctypes.c_int32 * len(pk))(*pk)

            def step(kw=kw, ta=ta, tp_=tp_):
                eng.lib.q4_spec_verify(eng.handle, 1, ta, pos, kw, eng.ple_ptr, tp_, 0.0, 1.0, 0, tk, None, None, None)
                eng.lib.q4_spec_commit(eng.handle, 1, 1, kw)
            micro[f"verify_K{kw}_ms"] = med(step)
        print(json.dumps({"micro": micro}), flush=True)
    summary = {"all_parity": all_ok, "configs": cfgs, "load_s": round(t_load, 1), "results": results, "micro": micro}
    if args.json:
        with open(args.json, "w") as f:
            json.dump(summary, f, indent=1)
    print(json.dumps({"all_parity": all_ok}), flush=True)
    return 0 if all_ok else 1


def run_simulate(args) -> int:
    rows = [json.loads(line) for line in open(args.simulate) if line.strip()]
    tot = {"tokens": 0, "steps": 0, "drafted": 0, "accepted": 0}
    for r in rows:
        s = simulate_acceptance(r["prompt_ids"], r["out_ids"], args.k, args.max_ngram, args.min_ngram)
        s["name"] = r.get("name", "")
        for k in tot:
            tot[k] += s[k]
        print(json.dumps(s))
    tot["alpha"] = round(tot["accepted"] / max(1, tot["drafted"]), 4)
    tot["tokens_per_step"] = round(tot["tokens"] / max(1, tot["steps"]), 3)
    print(json.dumps({"total": tot}))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default="/models/Qwen4-35B-A3B-PTQ1_0-MoTE.gguf")
    ap.add_argument("--lib", default="/opt/awzeal/out-bonsai/libawzeal_qwen4_v2_spec.so")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--drafter", default="sam",
                    choices=["sam", "sam_dc", "sam_no_idioms", "sam_ungated", "ngram",
                             "mtp", "mtp_fixed", "mtp_sam", "mtp_dc", "mtp_v2", "mtp_sam_dc", "mtp_v2_sam"])
    ap.add_argument("--mtp-gguf", default=os.environ.get("AWZEAL_MTP_GGUF", ""))
    ap.add_argument("--max-new", type=int, default=256)
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--max-pages", type=int, default=320)
    ap.add_argument("--kv-quant", default="tq2")
    ap.add_argument("--max-ngram", type=int, default=4)
    ap.add_argument("--min-ngram", type=int, default=2)
    ap.add_argument("--json", default="")
    ap.add_argument("--configs", default="", help="comma list of K:min_ngram, e.g. 2:1,4:2,8:3")
    ap.add_argument("--micro", type=int, default=0, help="N iterations of the B=1 vs K-row step microbench (0=off)")
    ap.add_argument("--simulate", default="")
    args = ap.parse_args()
    if args.simulate:
        return run_simulate(args)
    return run_bench(args)


if __name__ == "__main__":
    sys.exit(main())
