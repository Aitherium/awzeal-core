#!/usr/bin/env python3
"""awzeal_sana_text_enc — Pure-Python Gemma-2-2B BPE Tokenizer + On-Demand TRT Text Encoder.

Plane 1 ONLY (zero PyTorch, zero transformers, zero tokenizers Rust wheel):
  - Parses `/var/lib/awzeal/sana-text-enc/tokenizer/tokenizer.json` directly in pure Python.
  - Wraps `awzeal_sana_encode_text_plan` from `libawzeal_sana.so` which mmaps `text_enc.plan`,
    runs 1 pass (`[1, 300]` int64 -> `[1, 300, 2304]` fp32), and immediately frees all VRAM.
  - Maintains a 64-entry RAM LRU cache (`OrderedDict`) so repeat prompts (different seeds,
    steps, cfg, or LoRAs) hit 0 ms text encode.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SANA_TEXT_ENC_PLAN = "/var/lib/awzeal/sana-text-enc/trt/text_enc.plan"
DEFAULT_SANA_TOKENIZER_JSON = "/var/lib/awzeal/sana-text-enc/tokenizer/tokenizer.json"
DEFAULT_MAX_SEQ_LEN = 300
DEFAULT_COND_DIM = 2304
DEFAULT_LRU_CAPACITY = 64


class Gemma2BPETokenizer:
    """Pure-Python Gemma-2 BPE tokenizer reading HuggingFace `tokenizer.json` directly."""

    def __init__(self, tokenizer_json_path: str | Path = DEFAULT_SANA_TOKENIZER_JSON) -> None:
        self.path = Path(tokenizer_json_path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Gemma-2 tokenizer.json not found: {self.path}")

        self._lock = threading.Lock()
        self._loaded = False
        self.vocab: dict[str, int] = {}
        self.merges: dict[tuple[str, str], int] = {}
        self.bos_id: int = 2
        self.pad_id: int = 0
        self.eos_id: int = 1
        self.unk_id: int = 3
        self.byte_fallback: bool = True
        self.replace_space_char: str = "\u2581"  # '▁'

    def _ensure_loaded(self) -> None:
        if self._loaded:
            return
        with self._lock:
            if self._loaded:
                return
            with open(self.path, "r", encoding="utf-8") as fp:
                data = json.load(fp)

            model = data.get("model") or {}
            vocab = model.get("vocab") or {}
            if not isinstance(vocab, dict) or not vocab:
                raise ValueError(f"Invalid vocab in {self.path}")
            self.vocab = {str(k): int(v) for k, v in vocab.items()}

            raw_merges = model.get("merges") or []
            merges: dict[tuple[str, str], int] = {}
            for rank, item in enumerate(raw_merges):
                if isinstance(item, (list, tuple)) and len(item) == 2:
                    merges[(str(item[0]), str(item[1]))] = rank
                elif isinstance(item, str):
                    parts = item.split(" ", 1)
                    if len(parts) == 2:
                        merges[(parts[0], parts[1])] = rank
            self.merges = merges

            self.byte_fallback = bool(model.get("byte_fallback", True))
            self.bos_id = int(self.vocab.get("<bos>", 2))
            self.pad_id = int(self.vocab.get("<pad>", 0))
            self.eos_id = int(self.vocab.get("<eos>", 1))
            unk_tok = str(model.get("unk_token") or "<unk>")
            self.unk_id = int(self.vocab.get(unk_tok, 3))

            norm = data.get("normalizer") or {}
            if norm.get("type") == "Replace" and isinstance(norm.get("content"), str):
                self.replace_space_char = norm["content"]

            self._loaded = True

    def _bpe_piece(self, text: str) -> list[str]:
        if not text:
            return []
        vocab = self.vocab
        merges = self.merges

        # Initial symbols: characters in vocab, or UTF-8 byte-fallback <0xXX> tokens
        symbols: list[str] = []
        for ch in text:
            if ch in vocab:
                symbols.append(ch)
            elif self.byte_fallback:
                for b in ch.encode("utf-8"):
                    btok = f"<0x{b:02X}>"
                    symbols.append(btok if btok in vocab else "<unk>")
            else:
                symbols.append("<unk>")

        if len(symbols) <= 1:
            return symbols

        while True:
            best_rank = None
            best_pair = None
            n = len(symbols)
            for i in range(n - 1):
                pair = (symbols[i], symbols[i + 1])
                rank = merges.get(pair)
                if rank is not None and (best_rank is None or rank < best_rank):
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break

            a, b = best_pair
            merged = a + b
            new_symbols: list[str] = []
            i = 0
            while i < n:
                if i < n - 1 and symbols[i] == a and symbols[i + 1] == b:
                    new_symbols.append(merged)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
            if len(symbols) <= 1:
                break

        return symbols

    def encode(self, prompt: str, *, max_length: int = DEFAULT_MAX_SEQ_LEN) -> tuple[np.ndarray, np.ndarray, int]:
        """Encode prompt -> (input_ids[max_length] int64, attention_mask[max_length] int64, active_len)."""
        self._ensure_loaded()
        norm_text = (prompt or "").replace(" ", self.replace_space_char)
        pieces = self._bpe_piece(norm_text)

        ids: list[int] = [self.bos_id]
        vocab = self.vocab
        unk_id = self.unk_id
        for p in pieces:
            ids.append(vocab.get(p, unk_id))

        if len(ids) > max_length:
            ids = ids[:max_length]
        active_len = len(ids)

        input_ids = np.full((max_length,), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((max_length,), dtype=np.int64)
        input_ids[:active_len] = ids
        attention_mask[:active_len] = 1
        return input_ids, attention_mask, active_len


class AwzealSanaTextEncoder:
    """On-demand Gemma-2-2B TensorRT text encoder with 64-entry RAM LRU cache.

    Never stays resident in VRAM: each cache miss mmaps `text_enc.plan`, executes
    1 pass, copies `[seq_len, cond_dim]` FP32 to host, and destroys the TRT engine
    before returning (0 MiB resident VRAM).
    """

    def __init__(
        self,
        lib: ctypes.CDLL,
        text_plan_path: str | Path = DEFAULT_SANA_TEXT_ENC_PLAN,
        tokenizer_json_path: str | Path = DEFAULT_SANA_TOKENIZER_JSON,
        *,
        lib_path: str | Path | None = None,
        device_id: int = 0,
        seq_len: int = DEFAULT_MAX_SEQ_LEN,
        cond_dim: int = DEFAULT_COND_DIM,
        cache_size: int = DEFAULT_LRU_CAPACITY,
        use_subprocess: bool = True,
    ) -> None:
        self._lib = lib
        self.lib_path = str(lib_path) if lib_path else getattr(lib, "_name", "/opt/awzeal/out-bonsai/libawzeal_sana.so")
        self.text_plan_path = str(text_plan_path)
        self.tokenizer_json_path = str(tokenizer_json_path)
        self.device_id = int(device_id)
        self.seq_len = int(seq_len)
        self.cond_dim = int(cond_dim)
        self.cache_size = max(1, int(cache_size))
        self.use_subprocess = bool(use_subprocess)

        if not Path(self.text_plan_path).is_file():
            raise FileNotFoundError(f"SANA text_enc.plan not found: {self.text_plan_path}")
        if not hasattr(self._lib, "awzeal_sana_encode_text_plan"):
            raise RuntimeError("libawzeal_sana.so does not export awzeal_sana_encode_text_plan")

        self._lib.awzeal_sana_encode_text_plan.argtypes = [
            ctypes.c_char_p,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_int64),
            ctypes.POINTER(ctypes.c_int64),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_float),
        ]
        self._lib.awzeal_sana_encode_text_plan.restype = ctypes.c_int

        self.tokenizer = Gemma2BPETokenizer(self.tokenizer_json_path)
        self._cache: OrderedDict[str, tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._lock = threading.Lock()
        self._hits = 0
        self._misses = 0
        self._last_encode_ms = 0.0
        self.disk_cache_dir = Path(
            os.environ.get("AWZEAL_SANA_LRU_CACHE_DIR", "/var/lib/awzeal/sana-text-enc/lru_cache")
        )
        self._load_disk_cache()

    def _disk_cache_path(self, prompt: str) -> Path:
        import hashlib
        h = hashlib.sha256((prompt or "").encode("utf-8")).hexdigest()
        return self.disk_cache_dir / f"{h}.npz"

    def _load_one_from_disk_locked(self, key: str) -> tuple[np.ndarray, np.ndarray] | None:
        if not self.disk_cache_dir.is_dir():
            return None
        import hashlib
        full_h = hashlib.sha256(key.encode("utf-8")).hexdigest()
        candidates = (
            self.disk_cache_dir / f"{full_h}.npz",
            self.disk_cache_dir / f"{full_h[:24]}.npz",
        )
        for p in candidates:
            if not p.is_file():
                continue
            try:
                with np.load(p, allow_pickle=False) as z:
                    stored_key = str(z["prompt"].item())
                    if stored_key != key:
                        continue
                    embeds = np.ascontiguousarray(z["embeds"], dtype=np.float32)
                    mask = np.ascontiguousarray(z["mask"], dtype=np.int64)
                    if embeds.shape == (self.seq_len, self.cond_dim) and mask.shape == (self.seq_len,):
                        self._cache[key] = (embeds, mask)
                        self._cache.move_to_end(key)
                        while len(self._cache) > self.cache_size:
                            self._cache.popitem(last=False)
                        return (embeds, mask)
            except Exception:
                continue
        return None

    def _load_disk_cache(self) -> int:
        if not self.disk_cache_dir.is_dir():
            return 0
        loaded = 0
        try:
            files = sorted(self.disk_cache_dir.glob("*.npz"), key=lambda p: p.stat().st_mtime)
            for p in files[-self.cache_size:]:
                try:
                    with np.load(p, allow_pickle=False) as z:
                        key = str(z["prompt"].item())
                        embeds = np.ascontiguousarray(z["embeds"], dtype=np.float32)
                        mask = np.ascontiguousarray(z["mask"], dtype=np.int64)
                        if embeds.shape == (self.seq_len, self.cond_dim) and mask.shape == (self.seq_len,):
                            self._cache[key] = (embeds, mask)
                            loaded += 1
                except Exception:
                    continue
        except Exception:
            pass
        return loaded

    def _save_disk_cache(self, prompt: str, embeds: np.ndarray, mask: np.ndarray) -> None:
        try:
            self.disk_cache_dir.mkdir(parents=True, exist_ok=True)
            dst = self._disk_cache_path(prompt)
            tmp = dst.with_suffix(".tmp.npz")
            np.savez(
                tmp,
                prompt=np.array(prompt or ""),
                embeds=np.ascontiguousarray(embeds, dtype=np.float32),
                mask=np.ascontiguousarray(mask, dtype=np.int64),
            )
            os.replace(tmp, dst)
        except Exception:
            pass

    def has_cached(self, prompt: str) -> bool:
        key = prompt or ""
        with self._lock:
            if key in self._cache:
                return True
            return self._load_one_from_disk_locked(key) is not None

    def get_cached(self, prompt: str) -> tuple[np.ndarray, np.ndarray] | None:
        key = prompt or ""
        with self._lock:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
                self._hits += 1
                return hit
            disk_hit = self._load_one_from_disk_locked(key)
            if disk_hit is not None:
                self._hits += 1
                return disk_hit
            return None

    def _encode_via_subprocess(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
    ) -> np.ndarray:
        """Run `awzeal_sana_encode_text_plan` in a short-lived isolated CUDA process.

        Guarantees 100% CUDA context + TRT driver memory release on exit (0 MiB leak)
        and avoids CUDA context lock contention with Bonsai 27B CUDA Graphs.
        """
        with tempfile.TemporaryDirectory(prefix="awzeal_sana_te_") as tmpdir:
            ids_p = os.path.join(tmpdir, "ids.npy")
            msk_p = os.path.join(tmpdir, "mask.npy")
            out_p = os.path.join(tmpdir, "embeds.npy")
            np.save(ids_p, input_ids)
            np.save(msk_p, attention_mask)

            cmd = [
                sys.executable,
                "-m",
                "awzeal_sana_text_enc",
                "--lib",
                self.lib_path,
                "--plan",
                self.text_plan_path,
                "--device",
                str(self.device_id),
                "--seq-len",
                str(self.seq_len),
                "--cond-dim",
                str(self.cond_dim),
                "--ids",
                ids_p,
                "--mask",
                msk_p,
                "--out",
                out_p,
            ]
            env = dict(os.environ)
            pp = env.get("PYTHONPATH", "")
            awzeal_dir = str(Path(__file__).resolve().parent)
            if awzeal_dir not in pp.split(os.pathsep):
                env["PYTHONPATH"] = f"{awzeal_dir}{os.pathsep}{pp}" if pp else awzeal_dir
            proc = subprocess.run(
                cmd,
                env=env,
                capture_output=True,
                text=True,
                timeout=120,
                check=False,
            )
            if proc.returncode != 0 or not os.path.isfile(out_p):
                err_tail = (proc.stderr or proc.stdout or "").strip()[-400:]
                raise RuntimeError(
                    f"awzeal_sana_encode_text_plan subprocess failed (rc={proc.returncode}): {err_tail}"
                )
            embeds = np.load(out_p)
            return np.ascontiguousarray(embeds, dtype=np.float32)

    def encode(self, prompt: str) -> tuple[np.ndarray, np.ndarray, float, bool]:
        """Return (embeds_f32[seq_len, cond_dim], mask_i64[seq_len], encode_ms, cache_hit)."""
        key = prompt or ""
        cached = self.get_cached(key)
        if cached is not None:
            return cached[0], cached[1], 0.0, True

        t0 = time.perf_counter()
        input_ids, attention_mask, _active = self.tokenizer.encode(key, max_length=self.seq_len)
        input_ids = np.ascontiguousarray(input_ids, dtype=np.int64)
        attention_mask = np.ascontiguousarray(attention_mask, dtype=np.int64)

        if self.use_subprocess:
            out_embeds = self._encode_via_subprocess(input_ids, attention_mask)
        else:
            out_embeds = np.empty((self.seq_len, self.cond_dim), dtype=np.float32)
            rc = self._lib.awzeal_sana_encode_text_plan(
                self.text_plan_path.encode("utf-8"),
                ctypes.c_int(self.device_id),
                input_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                attention_mask.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
                ctypes.c_int(self.seq_len),
                ctypes.c_int(self.cond_dim),
                out_embeds.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            )
            if rc != 0:
                raise RuntimeError(f"awzeal_sana_encode_text_plan failed (rc={rc}) for {self.text_plan_path}")

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        with self._lock:
            self._misses += 1
            self._last_encode_ms = dt_ms
            self._cache[key] = (out_embeds, attention_mask)
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

        self._save_disk_cache(key, out_embeds, attention_mask)
        return out_embeds, attention_mask, dt_ms, False

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "text_plan_path": self.text_plan_path,
                "tokenizer_json_path": self.tokenizer_json_path,
                "seq_len": self.seq_len,
                "cond_dim": self.cond_dim,
                "cache_entries": len(self._cache),
                "cache_capacity": self.cache_size,
                "cache_hits": self._hits,
                "cache_misses": self._misses,
                "last_encode_ms": self._last_encode_ms,
            }


def _main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Isolated Plane-1 TRT text_enc.plan worker")
    ap.add_argument("--lib", required=True)
    ap.add_argument("--plan", required=True)
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--seq-len", type=int, default=DEFAULT_MAX_SEQ_LEN)
    ap.add_argument("--cond-dim", type=int, default=DEFAULT_COND_DIM)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--mask", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    # Preload libnvinfer.so.10 with RTLD_GLOBAL before libawzeal_sana.so
    trt_dir = Path(os.environ.get("AWZEAL_TRT_LIB_DIR", "/opt/awzeal/trtlibs/tensorrt_libs"))
    nv_p = trt_dir / "libnvinfer.so.10"
    if nv_p.is_file():
        try:
            ctypes.CDLL(str(nv_p), mode=ctypes.RTLD_GLOBAL)
        except OSError:
            pass

    lib = ctypes.CDLL(args.lib)
    lib.awzeal_sana_encode_text_plan.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_sana_encode_text_plan.restype = ctypes.c_int

    ids = np.ascontiguousarray(np.load(args.ids), dtype=np.int64)
    mask = np.ascontiguousarray(np.load(args.mask), dtype=np.int64)
    out = np.empty((args.seq_len, args.cond_dim), dtype=np.float32)

    rc = lib.awzeal_sana_encode_text_plan(
        args.plan.encode("utf-8"),
        ctypes.c_int(args.device),
        ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        mask.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        ctypes.c_int(args.seq_len),
        ctypes.c_int(args.cond_dim),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    if rc != 0:
        sys.stderr.write(f"awzeal_sana_encode_text_plan returned rc={rc}\n")
        return abs(int(rc)) or 1

    np.save(args.out, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
