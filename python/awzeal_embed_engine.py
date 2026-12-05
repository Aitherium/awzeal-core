#!/usr/bin/env python3
"""awzeal_embed_engine — Plane 1 Co-Resident Omni-Embed, Surgical KV Scorer & Signed Slab Resolver.

Wraps `/opt/awzeal/out-bonsai/libawzeal_embed.so` with:
- Pure-stdlib Qwen2/Qwen3 Byte-Level BPE tokenizer loaded directly from GGUF metadata
- Co-resident Q8_0 GPU forward pass (`aither-omni-embed`, compat alias `aither-code-embed`)
- On-GPU FP16 surgical KV-block scoring (`awzeal_score_mrl64_gpu`)
- Fail-closed Ed25519-verified read-only mmap ontology slab resolver (`awzeal_resolve_slab_gpu`)

Strict 3-Plane TCB boundary:
- Plane 1 ONLY (GPU inference, co-resident CUDA kernels, read-only signed memory slabs).
- Zero DB drivers, zero credentials, zero secrets-manager code, zero audit/ops-plane code.
"""
from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import re
import struct
import threading
import time
from pathlib import Path
from typing import Any

EMBED_PRIMARY_MODEL = "aither-omni-embed"
EMBED_COMPAT_ALIASES = ("aither-omni-embed", "aither-code-embed")
DEFAULT_CLARIFY_MAX_DISTANCE = 0.40
DEFAULT_SLAB_DIR = "/var/lib/awzeal/ontologies"

# Qwen2 / GPT-2 byte-to-unicode table (exact match to llama.cpp / HuggingFace Qwen2Tokenizer)
def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_BYTE_ENC = _bytes_to_unicode()
# Qwen2 pre-tokenization pattern (matches llama.cpp qwen2: [^\r\n\p{L}\p{N}]?\p{L}+ where '_' is NOT a letter)
_QWEN2_PRE_RE = re.compile(
    r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\nA-Za-zÀ-ÖØ-öø-ÿ0-9]?[A-Za-zÀ-ÖØ-öø-ÿ]+|[0-9]| ?[^\sA-Za-zÀ-ÖØ-öø-ÿ0-9]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"""
)


def _f32_to_f16_u16(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", max(-65504.0, min(65504.0, float(val)))))[0]


def _f16_u16_to_f32(u16: int) -> float:
    return float(struct.unpack("<e", struct.pack("<H", u16 & 0xFFFF))[0])


class Qwen3GgufTokenizer:
    """Zero-dependency Qwen2/Qwen3 Byte-Level BPE tokenizer parsed directly from GGUF v3."""

    def __init__(self, gguf_path: str) -> None:
        self.gguf_path = str(gguf_path)
        self.vocab: dict[str, int] = {}
        self.merges: dict[tuple[str, str], int] = {}
        self.eos_token_id: int = 151643
        self.add_eos_token: bool = True
        self._bpe_cache: dict[str, tuple[str, ...]] = {}
        self._load_from_gguf(gguf_path)

    def _load_from_gguf(self, path: str) -> None:
        with open(path, "rb") as f:
            magic = f.read(4)
            if magic != b"GGUF":
                raise ValueError(f"Not a GGUF file: {path}")
            _ver, _n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))

            def read_str() -> str:
                n = struct.unpack("<Q", f.read(8))[0]
                return f.read(n).decode("utf-8", errors="surrogateescape")

            def skip_val(vt: int) -> None:
                if vt in (0, 1, 7):
                    f.seek(1, 1)
                elif vt in (2, 3):
                    f.seek(2, 1)
                elif vt in (4, 5, 6):
                    f.seek(4, 1)
                elif vt in (10, 11, 12):
                    f.seek(8, 1)
                elif vt == 8:
                    n = struct.unpack("<Q", f.read(8))[0]
                    f.seek(n, 1)
                elif vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et in (8, 9):
                        for _ in range(cnt):
                            skip_val(et)
                    else:
                        sz = {0: 1, 1: 1, 7: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 10: 8, 11: 8, 12: 8}[et]
                        f.seek(cnt * sz, 1)

            for _ in range(n_kv):
                k = read_str()
                vt = struct.unpack("<I", f.read(4))[0]
                if k == "tokenizer.ggml.tokens" and vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et != 8:
                        raise ValueError("Expected string array for tokenizer.ggml.tokens")
                    for idx in range(cnt):
                        tok = read_str()
                        self.vocab[tok] = idx
                elif k == "tokenizer.ggml.merges" and vt == 9:
                    et, cnt = struct.unpack("<IQ", f.read(12))
                    if et != 8:
                        raise ValueError("Expected string array for tokenizer.ggml.merges")
                    for rank in range(cnt):
                        m = read_str()
                        parts = m.split(" ", 1)
                        if len(parts) == 2:
                            self.merges[(parts[0], parts[1])] = rank
                elif k == "tokenizer.ggml.eos_token_id" and vt in (4, 5, 10, 11):
                    fmt = {4: "<I", 5: "<i", 10: "<Q", 11: "<q"}[vt]
                    self.eos_token_id = int(struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0])
                elif k == "tokenizer.ggml.add_eos_token" and vt == 7:
                    self.add_eos_token = bool(struct.unpack("<?", f.read(1))[0])
                else:
                    skip_val(vt)

    def _bpe(self, token: str) -> tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word
        merges = self.merges
        while len(word) > 1:
            best_rank = None
            best_pair = None
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = merges.get(pair)
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word: list[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
        if len(self._bpe_cache) < 32768:
            self._bpe_cache[token] = word
        return word

    def encode(self, text: str, max_tokens: int = 8192, add_eos: bool | None = None) -> list[int]:
        ids: list[int] = []
        vocab = self.vocab
        if text:
            for m in _QWEN2_PRE_RE.finditer(text):
                piece = "".join(_BYTE_ENC[b] for b in m.group(0).encode("utf-8"))
                for sub in self._bpe(piece):
                    tid = vocab.get(sub)
                    if tid is not None:
                        ids.append(tid)
                        if len(ids) >= max_tokens - 1:
                            break
                if len(ids) >= max_tokens - 1:
                    break
        use_eos = self.add_eos_token if add_eos is None else bool(add_eos)
        if use_eos or not ids:
            ids.append(self.eos_token_id)
        return ids


class OmniEmbedEngine:
    """Plane 1 GPU Embedding, Surgical KV Scoring, and Signed Ontology Slab Engine."""

    def __init__(
        self,
        lib_path: str = "/opt/awzeal/out-bonsai/libawzeal_embed.so",
        slab_dir: str = DEFAULT_SLAB_DIR,
        expected_pubkey_hex: str | None = None,
    ) -> None:
        self.lib_path = str(lib_path)
        self.slab_dir = Path(slab_dir)
        self.expected_pubkey_bytes: bytes | None = (
            bytes.fromhex(expected_pubkey_hex.strip()) if expected_pubkey_hex else None
        )
        self._lib: ctypes.CDLL | None = None
        self._lock = threading.Lock()
        self._model_path: str | None = None
        self._tokenizer: Qwen3GgufTokenizer | None = None
        self._ready = False
        self._full_dim = 1024
        self._mrl_dim = 64
        self._n_layer = 28
        self._vocab_size = 151669
        self._vram_bytes = 0
        self._load_ms = 0.0
        # Cached verified ontology slab handles by tenant_id
        self._slabs: dict[str, dict[str, Any]] = {}

    def _ensure_lib(self) -> ctypes.CDLL:
        if self._lib is not None:
            return self._lib
        if not os.path.exists(self.lib_path):
            raise RuntimeError(f"libawzeal_embed.so not found at {self.lib_path}")
        lib = ctypes.CDLL(self.lib_path)
        lib.awzeal_embed_load.argtypes = [ctypes.c_char_p, ctypes.c_int]
        lib.awzeal_embed_load.restype = ctypes.c_int
        lib.awzeal_embed_free.argtypes = []
        lib.awzeal_embed_is_ready.restype = ctypes.c_int
        lib.awzeal_embed_vram_bytes.restype = ctypes.c_size_t
        lib.awzeal_embed_dims.argtypes = [
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
        ]
        lib.awzeal_embed_dims.restype = ctypes.c_int
        lib.awzeal_embed_forward_batch_ids.argtypes = [
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint16),
        ]
        lib.awzeal_embed_forward_batch_ids.restype = ctypes.c_int
        lib.awzeal_score_mrl64_gpu.argtypes = [
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
        ]
        lib.awzeal_score_mrl64_gpu.restype = ctypes.c_int
        lib.awzeal_slab_load.argtypes = [
            ctypes.c_char_p,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        lib.awzeal_slab_load.restype = ctypes.c_int
        lib.awzeal_slab_free.argtypes = [ctypes.c_void_p]
        lib.awzeal_slab_info.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_char_p,
            ctypes.c_int,
        ]
        lib.awzeal_slab_info.restype = ctypes.c_int
        lib.awzeal_slab_meta_json.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint64)]
        lib.awzeal_slab_meta_json.restype = ctypes.c_void_p
        lib.awzeal_resolve_slab_gpu.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        lib.awzeal_resolve_slab_gpu.restype = ctypes.c_int
        self._lib = lib
        return lib

    @property
    def ready(self) -> bool:
        return self._ready

    def load_model(self, gguf_path: str, q8_resident: int = 1) -> dict[str, Any]:
        lib = self._ensure_lib()
        t0 = time.monotonic()
        tok = Qwen3GgufTokenizer(gguf_path)
        with self._lock:
            rc = lib.awzeal_embed_load(str(gguf_path).encode("utf-8"), int(q8_resident))
            if rc != 0:
                raise RuntimeError(f"awzeal_embed_load failed rc={rc} path={gguf_path}")
            fd, md, nl, vs = ctypes.c_int(), ctypes.c_int(), ctypes.c_int(), ctypes.c_int()
            lib.awzeal_embed_dims(ctypes.byref(fd), ctypes.byref(md), ctypes.byref(nl), ctypes.byref(vs))
            self._full_dim = int(fd.value)
            self._mrl_dim = int(md.value)
            self._n_layer = int(nl.value)
            self._vocab_size = int(vs.value)
            self._vram_bytes = int(lib.awzeal_embed_vram_bytes())
            self._tokenizer = tok
            self._model_path = str(gguf_path)
            self._load_ms = round((time.monotonic() - t0) * 1000.0, 1)
            self._ready = True
        return self.status()

    def status(self) -> dict[str, Any]:
        return {
            "ready": self._ready,
            "model": EMBED_PRIMARY_MODEL,
            "aliases": list(EMBED_COMPAT_ALIASES),
            "gguf": Path(self._model_path).name if self._model_path else None,
            "full_dim": self._full_dim,
            "mrl_dim": self._mrl_dim,
            "n_layer": self._n_layer,
            "vram_mb": round(self._vram_bytes / (1024 * 1024), 2),
            "load_ms": self._load_ms,
            "loaded_slabs": sorted(self._slabs.keys()),
        }

    def embed_texts(
        self,
        texts: list[str],
        dimensions: int | None = None,
        include_mrl64: bool = False,
        embed_scheduler: Any = None,
        lane: int = 0,
        chunk_size: int = 8,
    ) -> dict[str, Any]:
        if not self._ready or self._tokenizer is None:
            raise RuntimeError("aither-omni-embed model not loaded (start with --embed-model)")
        lib = self._ensure_lib()
        dim = self._full_dim if dimensions is None else max(1, min(self._full_dim, int(dimensions)))

        encoded = [self._tokenizer.encode(str(t)) for t in texts]
        total_tokens = sum(len(ids) for ids in encoded)
        full_vecs: list[list[float]] = []
        mrl_b64s: list[str] = []
        t0 = time.monotonic()

        idx = 0
        n_texts = len(encoded)
        step = max(1, chunk_size if lane >= 2 else n_texts)
        while idx < n_texts:
            sub = encoded[idx : idx + step]
            if embed_scheduler is not None:
                ok, _ = embed_scheduler.acquire(lane)
                if not ok:
                    raise TimeoutError("embed microscheduler queue timeout")
            try:
                flat_ids = [tid for seq in sub for tid in seq]
                lens = [len(seq) for seq in sub]
                b = len(sub)
                arr_ids = (ctypes.c_int32 * len(flat_ids))(*flat_ids)
                arr_lens = (ctypes.c_int32 * b)(*lens)
                out_f32 = (ctypes.c_float * (b * self._full_dim))()
                out_mrl = (ctypes.c_uint16 * (b * 64))()
                with self._lock:
                    rc = lib.awzeal_embed_forward_batch_ids(arr_ids, arr_lens, b, out_f32, out_mrl)
                if rc != 0:
                    raise RuntimeError(f"awzeal_embed_forward_batch_ids failed rc={rc}")
                for bi in range(b):
                    base = bi * self._full_dim
                    vec = [float(out_f32[base + j]) for j in range(dim)]
                    if dim < self._full_dim:
                        nrm = math.sqrt(sum(v * v for v in vec))
                        if nrm > 1e-12:
                            vec = [v / nrm for v in vec]
                    full_vecs.append(vec)
                    if include_mrl64:
                        mbase = bi * 64
                        raw_mrl = struct.pack("<64H", *(int(out_mrl[mbase + j]) for j in range(64)))
                        mrl_b64s.append(base64.b64encode(raw_mrl).decode("ascii"))
            finally:
                if embed_scheduler is not None:
                    if lane >= 2 and (idx + step) < n_texts and embed_scheduler.should_yield(lane):
                        embed_scheduler.record_yield()
                    embed_scheduler.release()
            idx += step

        elapsed_ms = round((time.monotonic() - t0) * 1000.0, 3)
        data = []
        for i, vec in enumerate(full_vecs):
            item: dict[str, Any] = {"object": "embedding", "index": i, "embedding": vec}
            if include_mrl64:
                item["mrl64_fp16_b64"] = mrl_b64s[i]
            data.append(item)
        return {
            "object": "list",
            "data": data,
            "model": EMBED_PRIMARY_MODEL,
            "usage": {"prompt_tokens": total_tokens, "total_tokens": total_tokens},
            "timings": {"elapsed_ms": elapsed_ms, "batch_size": n_texts},
        }

    def score_context_blocks(
        self,
        query_vec: list[float] | None,
        blocks_vecs: list[list[float]],
        *,
        query_text: str | None = None,
        attn_mass: list[float] | None = None,
        recency: list[float] | None = None,
        noise_penalty: list[float] | None = None,
        pinned_mask: list[int] | None = None,
        w_s: float = 0.50,
        w_a: float = 0.25,
        w_r: float = 0.15,
        w_c: float = 0.10,
        keep_count: int | None = None,
    ) -> dict[str, Any]:
        lib = self._ensure_lib()
        if not blocks_vecs:
            return {"scores": [], "cos_sims": [], "ranked_indices": [], "keep_indices": [], "evict_indices": []}
        N = len(blocks_vecs)
        D = len(blocks_vecs[0])
        if query_vec is None:
            if not query_text:
                raise ValueError("Provide either query_vec or query_text")
            res = self.embed_texts([query_text], dimensions=D)
            query_vec = res["data"][0]["embedding"]
        if len(query_vec) != D:
            raise ValueError(f"query_vec dim {len(query_vec)} != block dim {D}")

        q_u16 = (ctypes.c_uint16 * D)(*(_f32_to_f16_u16(x) for x in query_vec))
        flat_b = [_f32_to_f16_u16(x) for row in blocks_vecs for x in row]
        b_u16 = (ctypes.c_uint16 * (N * D))(*flat_b)

        c_attn = (ctypes.c_float * N)(*(float(x) for x in attn_mass)) if attn_mass is not None else None
        c_rec = (ctypes.c_float * N)(*(float(x) for x in recency)) if recency is not None else None
        c_noise = (ctypes.c_float * N)(*(float(x) for x in noise_penalty)) if noise_penalty is not None else None
        c_pin = (ctypes.c_uint8 * N)(*(1 if int(x) else 0 for x in pinned_mask)) if pinned_mask is not None else None

        out_scores = (ctypes.c_float * N)()
        out_cos = (ctypes.c_float * N)()
        out_rank = (ctypes.c_int32 * N)()

        t0 = time.monotonic()
        with self._lock:
            rc = lib.awzeal_score_mrl64_gpu(
                q_u16, b_u16, c_attn, c_rec, c_noise, c_pin,
                N, D, float(w_s), float(w_a), float(w_r), float(w_c),
                out_scores, out_cos, out_rank,
            )
        if rc != 0:
            raise RuntimeError(f"awzeal_score_mrl64_gpu failed rc={rc}")
        elapsed_us = round((time.monotonic() - t0) * 1e6, 2)

        scores = [float(out_scores[i]) for i in range(N)]
        cos_sims = [float(out_cos[i]) for i in range(N)]
        ranked = [int(out_rank[i]) for i in range(N)]
        pin_set = {i for i in range(N) if pinned_mask and int(pinned_mask[i]) != 0}
        if keep_count is None:
            keep_indices = ranked
            evict_indices: list[int] = []
        else:
            k_eff = max(len(pin_set), min(N, int(keep_count)))
            keep_indices = ranked[:k_eff]
            evict_indices = [idx for idx in ranked[k_eff:] if idx not in pin_set]

        return {
            "n_blocks": N,
            "dim": D,
            "scores": scores,
            "cos_sims": cos_sims,
            "ranked_indices": ranked,
            "keep_indices": keep_indices,
            "evict_indices": evict_indices,
            "pinned_protected": len(pin_set),
            "elapsed_us": elapsed_us,
        }

    def load_ontology_slab(
        self,
        tenant_id: str,
        slab_path: str | None = None,
        expected_pubkey_hex: str | None = None,
        require_signature: bool = True,
    ) -> dict[str, Any]:
        lib = self._ensure_lib()
        safe_tenant = re.sub(r"[^a-zA-Z0-9_.\-]", "", str(tenant_id).strip())
        if not safe_tenant:
            raise ValueError("tenant_id is required")
        path = Path(slab_path) if slab_path else (self.slab_dir / f"{safe_tenant}.ont.bin")
        if not path.is_file():
            raise FileNotFoundError(f"Ontology slab not found: {path}")

        pk_bytes = bytes.fromhex(expected_pubkey_hex.strip()) if expected_pubkey_hex else self.expected_pubkey_bytes
        c_pk = (ctypes.c_uint8 * 32)(*pk_bytes) if pk_bytes is not None else None
        handle = ctypes.c_void_p()

        with self._lock:
            rc = lib.awzeal_slab_load(
                str(path).encode("utf-8"),
                c_pk,
                1 if require_signature else 0,
                ctypes.byref(handle),
            )
            if rc != 0:
                raise PermissionError(f"Signed ontology slab verification/load failed rc={rc} path={path}")

            n_terms, dim_full, dim_mrl = ctypes.c_uint32(), ctypes.c_uint32(), ctypes.c_uint32()
            clarify = ctypes.c_float()
            tbuf = ctypes.create_string_buffer(65)
            lib.awzeal_slab_info(
                handle, ctypes.byref(n_terms), ctypes.byref(dim_full), ctypes.byref(dim_mrl),
                ctypes.byref(clarify), tbuf, 65,
            )
            meta_len = ctypes.c_uint64()
            meta_ptr = lib.awzeal_slab_meta_json(handle, ctypes.byref(meta_len))
            terms_meta: list[dict[str, Any]] = []
            if meta_ptr and meta_len.value > 0:
                raw_json = ctypes.string_at(meta_ptr, int(meta_len.value))
                terms_meta = json.loads(raw_json.decode("utf-8"))

            prev = self._slabs.get(safe_tenant)
            if prev is not None:
                lib.awzeal_slab_free(prev["handle"])
            rec = {
                "handle": handle,
                "path": str(path),
                "tenant_id": tbuf.value.decode("utf-8", errors="replace") or safe_tenant,
                "n_terms": int(n_terms.value),
                "dim_full": int(dim_full.value),
                "dim_mrl": int(dim_mrl.value),
                "clarify_max_dist": round(float(clarify.value), 4),
                "terms": terms_meta,
            }
            self._slabs[safe_tenant] = rec

        return {k: v for k, v in rec.items() if k not in ("handle", "terms")}

    def resolve_ontology(
        self,
        tenant_id: str,
        *,
        query_vec: list[float] | None = None,
        query_text: str | None = None,
        top_k: int = 5,
        use_full: bool = False,
        clarify_max_dist: float = DEFAULT_CLARIFY_MAX_DISTANCE,
        slab_path: str | None = None,
        expected_pubkey_hex: str | None = None,
        require_signature: bool = True,
    ) -> dict[str, Any]:
        lib = self._ensure_lib()
        safe_tenant = re.sub(r"[^a-zA-Z0-9_.\-]", "", str(tenant_id).strip())
        if safe_tenant not in self._slabs or slab_path is not None:
            self.load_ontology_slab(
                safe_tenant,
                slab_path=slab_path,
                expected_pubkey_hex=expected_pubkey_hex,
                require_signature=require_signature,
            )
        rec = self._slabs[safe_tenant]
        dim = rec["dim_full"] if use_full else rec["dim_mrl"]
        if query_vec is None:
            if not query_text:
                raise ValueError("Provide either query_vec or query_text")
            res = self.embed_texts([query_text], dimensions=dim)
            query_vec = res["data"][0]["embedding"]
        if len(query_vec) != dim:
            raise ValueError(f"query_vec dim {len(query_vec)} != slab dim {dim}")

        k_req = max(1, min(rec["n_terms"], int(top_k)))
        q_u16 = (ctypes.c_uint16 * dim)(*(_f32_to_f16_u16(x) for x in query_vec))
        out_ids = (ctypes.c_int32 * k_req)()
        out_sims = (ctypes.c_float * k_req)()
        out_dists = (ctypes.c_float * k_req)()
        out_clarify = ctypes.c_int32()
        out_us = ctypes.c_float()

        with self._lock:
            n_hits = lib.awzeal_resolve_slab_gpu(
                rec["handle"], q_u16, 1 if use_full else 0, k_req, float(clarify_max_dist),
                out_ids, out_sims, out_dists, ctypes.byref(out_clarify), ctypes.byref(out_us),
            )
        if n_hits < 0:
            raise RuntimeError(f"awzeal_resolve_slab_gpu failed rc={n_hits}")

        terms_meta = rec["terms"]
        matches = []
        for i in range(n_hits):
            tid = int(out_ids[i])
            meta = terms_meta[tid] if 0 <= tid < len(terms_meta) else {"term_id": tid}
            matches.append({
                "term_id": tid,
                "cosine_similarity": round(float(out_sims[i]), 6),
                "cosine_distance": round(float(out_dists[i]), 6),
                "term": meta,
            })
        return {
            "tenant_id": rec["tenant_id"],
            "n_terms": rec["n_terms"],
            "dim": dim,
            "use_full": bool(use_full),
            "clarify_max_distance": float(clarify_max_dist),
            "needs_clarification": bool(out_clarify.value),
            "kernel_us": round(float(out_us.value), 2),
            "matches": matches,
        }
