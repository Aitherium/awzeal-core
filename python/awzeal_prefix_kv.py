"""awzeal_prefix_kv.py — Shared-Prefix KV Cache policy for the awzeal_qwen4_v2 continuous-batch scheduler.

Pairs with awzeal_prefix_kv.cuh (libawzeal_qwen4_v2_pkv.so). Pure host-side policy; the engine does the work:
  * q4_pkv_lookup / q4_pkv_restore : longest cached prefix (64-tok boundary OR mid-block decode anchor) -> slot
                                     (shared read-only KV pages + CoW partial tail page + D2D clone of the
                                      Gated-DeltaNet / conv / PLE / indexer recurrent state)
  * q4_pkv_insert                  : snapshot a slot on a 64-token prefill boundary (or arbitrary anchor pos)
  * awzeal_prefix_kv_should_anchor : lightweight O(n_anchors) decode-time anchor token check
  * awzeal_prefix_kv_snapshot_anchor[_keyed] : decode-time single-token anchor snapshot at arbitrary offset P > 0
  * q4_pkv_fork                    : slot -> slot CoW fork (MCTS branches of one prompt)

Scheduler policy (all on the scheduler thread):
  1. admit(req)          : radix lookup -> restore -> req starts prefill at P (tail only, including mid-block
                           decode anchors such as <tool_call>, </tool_call>, </think>, <|im_end|>).
                           Otherwise, if another request is prefilling a prompt that shares >= min_tokens with
                           this one and has not yet passed that page boundary, plan a snapshot there on the
                           LEADER and park this request as a FOLLOWER (never a deadlock).
                           Every prompt >= min_tokens also plans a snapshot at its own last page boundary.
  2. clamp(req, take)    : prefill chunks are cut so a leader lands exactly on its planned boundaries.
  3. after_chunk(req)    : leader on a boundary -> insert entry (followers then restore on their next pick).
  4. runnable(req)       : followers wait until their leader's entry exists, the leader passed the boundary
                           without one, or the leader is gone (then they simply prefill themselves).
  5. on_decode_step(req) : decode-time anchor checkpointing — arms when an anchor token (<tool_call>,
                           </tool_call>, </think>) is emitted, flushes immediately after the anchor token is
                           forwarded into GPU GDN/SWA state on the next decode step, and snapshots completed
                           turns on stop anchors (<|im_end|>) before slot reset.
Kill switch: AWZEAL_PREFIX_KV=0 (engine side) -> PrefixKV.enabled is False and every hook is a no-op.
Env override: AWZEAL_PREFIX_ANCHOR_TOKENS (CSV of token IDs and/or literal tokens; "0"/"off"/"none" disables).
"""
from __future__ import annotations

import array
import ctypes
import hashlib
import json
import os
import queue
import struct
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from typing import Any, List, Optional

PAGE = 64
TAIL_GUARD_TOKENS = 16
DEFAULT_ANCHOR_TOKENS: tuple[str, ...] = (
    "<tool_call>",
    "</tool_call>",
    "</think>",
    "<|im_end|>",
)
DEFAULT_MAX_ANCHORS_PER_REQ = 8
DEFAULT_DISK_MIN_TOKENS = 512
DEFAULT_MAX_DISK_GIB = 8.0


def _atomic_replace(src: str, dst: str) -> None:
    """Atomically replace `dst` with `src`, retrying transient Windows sharing locks."""
    if sys.platform != "win32":
        os.replace(src, dst)
        return
    delay = 0.005
    for attempt in range(5):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt == 4:
                raise
            time.sleep(delay)
            delay *= 2.0
PKV_DISK_INDEX_FILENAME = "index.json"
PKV_DISK_INDEX_VERSION = 1
_DISABLE_TOKENS = frozenset({"", "0", "off", "none", "false", "disabled"})
_UNSET = object()


def compute_model_sig(
    gguf_path: str,
    kv_quant: str,
    max_ctx: int,
    *,
    gguf_size: Optional[int] = None,
) -> int:
    """Compute deterministic 64-bit model signature from GGUF path/size + kv_quant + max_ctx.

    Used as `model_sig` in AWPKV001 disk headers so cache files from a different model,
    quantization, or context geometry fail closed safely on load.
    """
    real_path = os.path.realpath(gguf_path) if gguf_path else ""
    if gguf_size is None:
        try:
            size = int(os.path.getsize(real_path)) if real_path and os.path.isfile(real_path) else 0
        except OSError:
            size = 0
    else:
        size = int(gguf_size)
    payload = f"awpkv-sig-v1|{real_path}|{size}|{str(kv_quant).strip().lower()}|{int(max_ctx)}".encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    sig = struct.unpack("<Q", digest[:8])[0]
    return sig if sig != 0 else 1


def compute_prefix_hash(tokens: Sequence[int], lora_key: int = 0) -> int:
    """Deterministic 64-bit hash over `(lora_key, tokens)` for disk cache filenames and index keys."""
    arr = array.array("i", (int(t) for t in tokens))
    if sys.byteorder != "little":
        arr.byteswap()
    h = hashlib.sha256()
    h.update(struct.pack("<QQ", int(lora_key) & 0xFFFFFFFFFFFFFFFF, len(arr)))
    h.update(arr.tobytes())
    return struct.unpack("<Q", h.digest()[:8])[0]


def _lcp(a: List[int], b: List[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i + PAGE <= n and a[i:i + PAGE] == b[i:i + PAGE]:
        i += PAGE
    while i < n and a[i] == b[i]:
        i += 1
    return i


def _encode_single_token(tokenizer: Any, marker: str) -> Optional[int]:
    """Resolve `marker` to a single non-negative token ID using any common tokenizer interface."""
    if tokenizer is None or not marker:
        return None
    if isinstance(tokenizer, Mapping):
        val = tokenizer.get(marker)
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return int(val)
        return None
    tok_to_id = getattr(tokenizer, "token_to_id", None)
    if callable(tok_to_id):
        try:
            tid = tok_to_id(marker)
            if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                return int(tid)
        except Exception:
            pass
    enc_fn = getattr(tokenizer, "encode", None)
    if callable(enc_fn):
        try:
            ids = enc_fn(marker, add_special_tokens=False)
        except TypeError:
            try:
                ids = enc_fn(marker)
            except Exception:
                return None
        except Exception:
            return None
        if isinstance(ids, (list, tuple)) and len(ids) == 1:
            tid = ids[0]
            if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                return int(tid)
        return None
    if callable(tokenizer):
        try:
            ids = tokenizer(marker)
        except Exception:
            return None
        if isinstance(ids, (list, tuple)) and len(ids) == 1:
            tid = ids[0]
            if isinstance(tid, int) and not isinstance(tid, bool) and tid >= 0:
                return int(tid)
    return None


def should_anchor_token(token_id: int, anchor_ids: Sequence[int]) -> bool:
    """Pure check mirroring `awzeal_prefix_kv_should_anchor()` in `src/cuda/awzeal_prefix_kv.cuh`."""
    return isinstance(token_id, int) and not isinstance(token_id, bool) and token_id >= 0 and token_id in anchor_ids


def resolve_anchor_token_ids(
    tokenizer: Any = None,
    env_override: Any = _UNSET,
    default_tokens: Sequence[str] = DEFAULT_ANCHOR_TOKENS,
) -> List[int]:
    """Resolve decode-time anchor token IDs from a loaded tokenizer vocabulary + optional env override.

    - `env_override is _UNSET`: reads `os.environ.get("AWZEAL_PREFIX_ANCHOR_TOKENS")`.
    - Resolved override is `None`: auto-detect `default_tokens` (`<tool_call>`, `</tool_call>`,
      `</think>`, `<|im_end|>`) via `tokenizer`, accepting only single-token non-negative IDs.
    - Resolved override is `""`/`"0"`/`"off"`/`"none"`/`"false"`/`"disabled"`: returns `[]`.
    - Resolved override is CSV: parses integer IDs directly and resolves literal tokens via `tokenizer`.
    """
    raw: Optional[str]
    if env_override is _UNSET:
        raw = os.environ.get("AWZEAL_PREFIX_ANCHOR_TOKENS")
    else:
        raw = env_override

    resolved: set[int] = set()
    if raw is not None:
        trimmed = str(raw).strip()
        if trimmed.lower() in _DISABLE_TOKENS:
            return []
        for part in trimmed.split(","):
            item = part.strip()
            if not item:
                continue
            try:
                tid = int(item)
            except ValueError:
                tid = _encode_single_token(tokenizer, item)
                if tid is not None and tid >= 0:
                    resolved.add(tid)
            else:
                if tid >= 0:
                    resolved.add(tid)
        return sorted(resolved)

    for marker in default_tokens:
        tid = _encode_single_token(tokenizer, marker)
        if tid is not None and tid >= 0:
            resolved.add(tid)
    return sorted(resolved)


class PrefixKV:
    def __init__(
        self,
        lib: Any,
        handle: Any,
        min_tokens: Optional[int] = None,
        *,
        tokenizer: Any = None,
        anchor_token_ids: Optional[Sequence[int]] = None,
        max_anchors_per_req: int = DEFAULT_MAX_ANCHORS_PER_REQ,
        disk_dir: Any = _UNSET,
        max_disk_gib: Any = _UNSET,
        disk_min_tokens: Any = _UNSET,
        model_sig: Optional[int] = None,
        l2_store: Any = None,
        model_fp: str = "",
    ) -> None:
        self.lib = lib
        self.handle = handle
        self.min_tokens = int(min_tokens if min_tokens is not None else os.environ.get("AWZEAL_PKV_MIN_TOKENS", "256"))
        self.max_anchors_per_req = max(1, int(max_anchors_per_req))
        self.model_fp = str(model_fp or "")
        self.l2_store = l2_store
        self._owns_l2_store = False
        if self.l2_store is None:
            env_dir = os.environ.get("AWZEAL_3FS_KV_DIR", "").strip()
            if env_dir:
                try:
                    from awzeal_3fs_kv import Awzeal3FSKVStore
                    max_mb = int(os.environ.get("AWZEAL_3FS_KV_MAX_MB", "4096"))
                    self.l2_store = Awzeal3FSKVStore(env_dir, max_disk_bytes=max(64, max_mb) * 1024 * 1024)
                    self._owns_l2_store = True
                except Exception:
                    self.l2_store = None
        self.enabled = False
        self._has_keyed_lookup = False
        self._has_keyed_insert = False
        self._has_native_should_anchor = False
        self._has_native_snapshot_anchor = False
        self._has_native_snapshot_anchor_keyed = False
        self._has_native_anchor_stats = False
        self._has_save_entry = False
        self._has_load_entry = False
        self._has_serialize_entry = False
        self._has_l2_export_import = False
        self._anchor_entries: set[int] = set()
        self._im_end_id: Optional[int] = _encode_single_token(tokenizer, "<|im_end|>")

        if hasattr(lib, "q4_pkv_enabled"):
            lib.q4_pkv_enabled.argtypes = [ctypes.c_void_p]
            lib.q4_pkv_enabled.restype = ctypes.c_int
            lib.q4_pkv_lookup.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int),
            ]
            lib.q4_pkv_lookup.restype = ctypes.c_int
            lib.q4_pkv_restore.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
            lib.q4_pkv_restore.restype = ctypes.c_int
            lib.q4_pkv_insert.argtypes = [
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.POINTER(ctypes.c_int32),
                ctypes.c_int,
            ]
            lib.q4_pkv_insert.restype = ctypes.c_int
            lib.q4_pkv_fork.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int]
            lib.q4_pkv_fork.restype = ctypes.c_int
            lib.q4_pkv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_longlong)]
            lib.q4_pkv_stats.restype = None

            if hasattr(lib, "q4_pkv_lookup_keyed"):
                lib.q4_pkv_lookup_keyed.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_int),
                ]
                lib.q4_pkv_lookup_keyed.restype = ctypes.c_int
                self._has_keyed_lookup = True

            if hasattr(lib, "q4_pkv_insert_keyed"):
                lib.q4_pkv_insert_keyed.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int,
                    ctypes.c_uint64,
                ]
                lib.q4_pkv_insert_keyed.restype = ctypes.c_int
                self._has_keyed_insert = True

            if hasattr(lib, "awzeal_prefix_kv_should_anchor"):
                lib.awzeal_prefix_kv_should_anchor.argtypes = [
                    ctypes.c_int32,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int,
                ]
                lib.awzeal_prefix_kv_should_anchor.restype = ctypes.c_int
                self._has_native_should_anchor = True

            if hasattr(lib, "awzeal_prefix_kv_snapshot_anchor"):
                lib.awzeal_prefix_kv_snapshot_anchor.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int,
                    ctypes.c_int32,
                ]
                lib.awzeal_prefix_kv_snapshot_anchor.restype = ctypes.c_int
                self._has_native_snapshot_anchor = True

            if hasattr(lib, "awzeal_prefix_kv_snapshot_anchor_keyed"):
                lib.awzeal_prefix_kv_snapshot_anchor_keyed.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.POINTER(ctypes.c_int32),
                    ctypes.c_int,
                    ctypes.c_int32,
                    ctypes.c_uint64,
                ]
                lib.awzeal_prefix_kv_snapshot_anchor_keyed.restype = ctypes.c_int
                self._has_native_snapshot_anchor_keyed = True

            if hasattr(lib, "awzeal_prefix_kv_anchor_stats"):
                lib.awzeal_prefix_kv_anchor_stats.argtypes = [
                    ctypes.c_void_p,
                    ctypes.POINTER(ctypes.c_longlong),
                ]
                lib.awzeal_prefix_kv_anchor_stats.restype = None
                self._has_native_anchor_stats = True

            if hasattr(lib, "q4_pkv_save_entry"):
                lib.q4_pkv_save_entry.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                ]
                lib.q4_pkv_save_entry.restype = ctypes.c_int
                self._has_save_entry = True

            if hasattr(lib, "q4_pkv_load_entry"):
                lib.q4_pkv_load_entry.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_char_p,
                    ctypes.c_uint64,
                    ctypes.POINTER(ctypes.c_int),
                ]
                lib.q4_pkv_load_entry.restype = ctypes.c_int
                self._has_load_entry = True

            if hasattr(lib, "q4_pkv_entry_serialized_size") and hasattr(lib, "q4_pkv_serialize_entry"):
                lib.q4_pkv_entry_serialized_size.argtypes = [ctypes.c_void_p, ctypes.c_int]
                lib.q4_pkv_entry_serialized_size.restype = ctypes.c_size_t
                lib.q4_pkv_serialize_entry.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_uint64,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                    ctypes.POINTER(ctypes.c_size_t),
                ]
                lib.q4_pkv_serialize_entry.restype = ctypes.c_int
                self._has_serialize_entry = True

            if (
                hasattr(lib, "q4_pkv_export_entry_size")
                and hasattr(lib, "q4_pkv_export_entry")
                and hasattr(lib, "q4_pkv_import_entry")
            ):
                lib.q4_pkv_export_entry_size.argtypes = [ctypes.c_void_p, ctypes.c_int]
                lib.q4_pkv_export_entry_size.restype = ctypes.c_size_t
                lib.q4_pkv_export_entry.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_int,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                lib.q4_pkv_export_entry.restype = ctypes.c_longlong
                lib.q4_pkv_import_entry.argtypes = [
                    ctypes.c_void_p,
                    ctypes.c_void_p,
                    ctypes.c_size_t,
                ]
                lib.q4_pkv_import_entry.restype = ctypes.c_int
                self._has_l2_export_import = True

            self.enabled = bool(lib.q4_pkv_enabled(handle))

        self.anchor_token_ids: List[int] = []
        self._anchor_set: frozenset[int] = frozenset()
        self._anchor_c_arr: Any = None
        if anchor_token_ids is not None:
            self.set_anchor_tokens(anchor_token_ids)
        else:
            self.set_anchor_tokens(resolve_anchor_token_ids(tokenizer=tokenizer))

        self.stats = {
            "hits": 0,
            "hit_tokens": 0,
            "followers": 0,
            "follower_fallbacks": 0,
            "inserts": 0,
            "insert_fail": 0,
            "anchor_inserts": 0,
            "anchor_insert_fail": 0,
            "anchor_hits": 0,
            "anchor_hit_tokens": 0,
            "disk_hits": 0,
            "disk_hit_tokens": 0,
            "disk_saves": 0,
            "disk_save_fail": 0,
            "disk_evicts": 0,
            "disk_load_errors": 0,
            "l2_3fs_spills": 0,
            "l2_3fs_spill_bytes": 0,
            "l2_3fs_spill_fail": 0,
            "l2_3fs_hits": 0,
            "l2_3fs_hit_tokens": 0,
        }

        # NVMe disk Prefix-KV persistence (optional; active when AWZEAL_PKV_DIR / disk_dir is set)
        raw_dir = os.environ.get("AWZEAL_PKV_DIR", "") if disk_dir is _UNSET else disk_dir
        raw_dir_str = "" if raw_dir is None else str(raw_dir).strip()
        if raw_dir_str.lower() in _DISABLE_TOKENS:
            self.disk_dir: Optional[str] = None
        else:
            self.disk_dir = os.path.expanduser(raw_dir_str)

        raw_gib = os.environ.get("AWZEAL_PKV_MAX_DISK_GIB", str(DEFAULT_MAX_DISK_GIB)) if max_disk_gib is _UNSET else max_disk_gib
        try:
            self.max_disk_gib = max(0.0, float(raw_gib))
        except (TypeError, ValueError):
            self.max_disk_gib = DEFAULT_MAX_DISK_GIB
        self.max_disk_bytes = int(self.max_disk_gib * (1024 ** 3))

        raw_dmin = os.environ.get("AWZEAL_PKV_DISK_MIN_TOKENS", str(DEFAULT_DISK_MIN_TOKENS)) if disk_min_tokens is _UNSET else disk_min_tokens
        try:
            self.disk_min_tokens = max(PAGE, int(raw_dmin))
        except (TypeError, ValueError):
            self.disk_min_tokens = DEFAULT_DISK_MIN_TOKENS

        self.model_sig = int(model_sig) & 0xFFFFFFFFFFFFFFFF if model_sig is not None else 1
        self._disk_lock = threading.Lock()
        self._disk_index: dict[str, dict[str, Any]] = {}
        self._disk_in_flight: set[str] = set()
        self._disk_bytes: int = 0
        self._disk_q: queue.Queue = queue.Queue(maxsize=8)
        self._disk_stop = threading.Event()
        self._disk_worker: Optional[threading.Thread] = None
        self.disk_enabled = bool(
            self.enabled
            and self.disk_dir is not None
            and self._has_load_entry
            and (self._has_serialize_entry or self._has_save_entry)
        )
        if self.disk_enabled and self.disk_dir is not None:
            try:
                os.makedirs(self.disk_dir, exist_ok=True)
                self._load_disk_index()
                self._disk_worker = threading.Thread(
                    target=self._disk_io_loop,
                    name="awzeal-pkv-disk-io",
                    daemon=True,
                )
                self._disk_worker.start()
            except OSError:
                self.disk_enabled = False

    @property
    def anchors_enabled(self) -> bool:
        return self.enabled and bool(self.anchor_token_ids)

    def close(self, timeout: float = 5.0) -> None:
        """Flush pending NVMe saves, stop the background disk worker, and close owned L2 3FS store."""
        self.flush_disk_saves(timeout=timeout)
        self._disk_stop.set()
        if self._disk_worker is not None and self._disk_worker.is_alive():
            self._disk_worker.join(timeout=min(timeout, 2.0))
        if self._owns_l2_store and self.l2_store is not None:
            try:
                self.l2_store.close()
            except Exception:
                pass
            self.l2_store = None
            self._owns_l2_store = False

    def flush_disk_saves(self, timeout: float = 10.0) -> bool:
        """Wait for all queued background NVMe writes to finish (returns True if drained)."""
        if not self.disk_enabled:
            return True
        deadline = time.monotonic() + max(0.0, float(timeout))
        while True:
            with self._disk_lock:
                pending = bool(self._disk_in_flight) or not self._disk_q.empty()
            if not pending:
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.005)

    def set_anchor_tokens(self, anchor_token_ids: Sequence[int]) -> List[int]:
        cleaned = sorted({int(t) for t in anchor_token_ids if isinstance(t, int) and not isinstance(t, bool) and int(t) >= 0})
        self.anchor_token_ids = cleaned
        self._anchor_set = frozenset(cleaned)
        self._anchor_c_arr = (ctypes.c_int32 * len(cleaned))(*cleaned) if cleaned else None
        return list(cleaned)

    def should_anchor(self, token_id: int) -> bool:
        if not self.anchors_enabled or not isinstance(token_id, int) or isinstance(token_id, bool) or token_id < 0:
            return False
        if self._has_native_should_anchor and self._anchor_c_arr is not None:
            return bool(self.lib.awzeal_prefix_kv_should_anchor(token_id, self._anchor_c_arr, len(self.anchor_token_ids)))
        return token_id in self._anchor_set

    # ------------------------------------------------------------------ NVMe disk persistence
    def _disk_index_path(self) -> str:
        assert self.disk_dir is not None
        return os.path.join(self.disk_dir, PKV_DISK_INDEX_FILENAME)

    def _load_disk_index(self) -> None:
        if not self.disk_dir:
            return
        # Clean stale temporary files left by any abrupt process termination
        try:
            for name in os.listdir(self.disk_dir):
                if name.endswith(".tmp"):
                    try:
                        os.unlink(os.path.join(self.disk_dir, name))
                    except OSError:
                        pass
        except OSError:
            return

        loaded: dict[str, dict[str, Any]] = {}
        idx_path = self._disk_index_path()
        if os.path.isfile(idx_path):
            try:
                with open(idx_path, "r", encoding="utf-8") as fh:
                    raw = json.load(fh)
                entries = raw.get("entries") if isinstance(raw, dict) else None
                if isinstance(entries, dict):
                    for key, meta in entries.items():
                        if not isinstance(key, str) or not isinstance(meta, dict):
                            continue
                        fname = os.path.basename(str(meta.get("file") or ""))
                        if not fname or not fname.endswith(".pkv"):
                            continue
                        fpath = os.path.join(self.disk_dir, fname)
                        if not os.path.isfile(fpath):
                            continue
                        toks = meta.get("tokens")
                        n_tok = int(meta.get("n_tokens") or 0)
                        if not isinstance(toks, list) or n_tok <= 0 or len(toks) != n_tok:
                            continue
                        try:
                            st = os.stat(fpath)
                        except OSError:
                            continue
                        loaded[key] = {
                            "file": fname,
                            "prefix_hash": str(meta.get("prefix_hash") or ""),
                            "n_tokens": n_tok,
                            "lora_key": int(meta.get("lora_key") or 0),
                            "model_sig": int(meta.get("model_sig") or 0),
                            "is_anchor": bool(meta.get("is_anchor", False)),
                            "tokens": [int(t) for t in toks],
                            "size_bytes": int(st.st_size),
                            "mtime": float(meta.get("mtime") or st.st_mtime),
                        }
            except Exception:
                loaded = {}

        with self._disk_lock:
            self._disk_index = loaded
            self._enforce_disk_budget_locked()
            if loaded:
                self._write_disk_index_locked()

    def _write_disk_index_locked(self) -> None:
        if not self.disk_dir:
            return
        idx_path = self._disk_index_path()
        tmp_path = idx_path + ".tmp"
        by_prefix_hash = {
            meta["prefix_hash"]: key
            for key, meta in self._disk_index.items()
            if meta.get("prefix_hash")
        }
        payload = {
            "version": PKV_DISK_INDEX_VERSION,
            "model_sig": self.model_sig,
            "by_prefix_hash": by_prefix_hash,
            "entries": self._disk_index,
        }
        try:
            with open(tmp_path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh, separators=(",", ":"))
                fh.flush()
            _atomic_replace(tmp_path, idx_path)
        except OSError:
            try:
                if os.path.exists(tmp_path):
                    os.unlink(tmp_path)
            except OSError:
                pass

    def _enforce_disk_budget_locked(self, protected_keys: Sequence[str] = ()) -> None:
        if not self.disk_dir:
            self._disk_bytes = 0
            return
        protected = set(protected_keys)
        file_to_key = {meta["file"]: key for key, meta in self._disk_index.items()}
        items: list[tuple[float, int, str, Optional[str]]] = []
        total = 0
        try:
            for name in os.listdir(self.disk_dir):
                if not name.endswith(".pkv"):
                    continue
                fpath = os.path.join(self.disk_dir, name)
                try:
                    st = os.stat(fpath)
                except OSError:
                    continue
                if not os.path.isfile(fpath):
                    continue
                key = file_to_key.get(name)
                mtime = float(self._disk_index[key]["mtime"]) if key and key in self._disk_index else float(st.st_mtime)
                sz = int(st.st_size)
                total += sz
                items.append((mtime, sz, name, key))
        except OSError:
            return

        if self.max_disk_bytes > 0 and total > self.max_disk_bytes:
            items.sort(key=lambda it: (it[0], it[2]))
            for _mtime, sz, name, key in items:
                if total <= self.max_disk_bytes:
                    break
                if key is not None and key in protected:
                    continue
                fpath = os.path.join(self.disk_dir, name)
                try:
                    os.unlink(fpath)
                except OSError:
                    continue
                total = max(0, total - sz)
                if key is not None:
                    self._disk_index.pop(key, None)
                self.stats["disk_evicts"] += 1
        self._disk_bytes = total

    def _disk_io_loop(self) -> None:
        while not self._disk_stop.is_set() or not self._disk_q.empty():
            try:
                job = self._disk_q.get(timeout=0.1)
            except queue.Empty:
                continue
            key, fname, fpath, raw_bytes, toks, p, lora_key, is_anchor, phash_hex = job
            try:
                if raw_bytes is not None:
                    tmp_path = fpath + ".tmp"
                    try:
                        with open(tmp_path, "wb") as fh:
                            fh.write(raw_bytes)
                            fh.flush()
                        _atomic_replace(tmp_path, fpath)
                    except OSError:
                        try:
                            if os.path.exists(tmp_path):
                                os.unlink(tmp_path)
                        except OSError:
                            pass
                        with self._disk_lock:
                            self.stats["disk_save_fail"] += 1
                        continue
                try:
                    st = os.stat(fpath)
                except OSError:
                    with self._disk_lock:
                        self.stats["disk_save_fail"] += 1
                    continue
                now_ts = time.time()
                with self._disk_lock:
                    self._disk_index[key] = {
                        "file": fname,
                        "prefix_hash": phash_hex,
                        "n_tokens": int(p),
                        "lora_key": int(lora_key),
                        "model_sig": int(self.model_sig),
                        "is_anchor": bool(is_anchor),
                        "tokens": toks,
                        "size_bytes": int(st.st_size),
                        "mtime": now_ts,
                    }
                    self.stats["disk_saves"] += 1
                    self._enforce_disk_budget_locked(protected_keys=(key,))
                    self._write_disk_index_locked()
            finally:
                with self._disk_lock:
                    self._disk_in_flight.discard(key)
                self._disk_q.task_done()

    def _maybe_schedule_disk_save(
        self,
        entry_id: int,
        ids: List[int],
        p: int,
        lora_key: int,
        is_anchor: bool,
    ) -> bool:
        """D2H-serialize `entry_id` safely on scheduler thread, then enqueue non-blocking NVMe write."""
        if not self.disk_enabled or self.disk_dir is None or entry_id < 0 or p < self.disk_min_tokens:
            return False
        toks = [int(t) for t in ids[:p]]
        phash = compute_prefix_hash(toks, lora_key)
        phash_hex = f"{phash:016x}"
        key = f"{int(lora_key) & 0xFFFFFFFFFFFFFFFF:016x}_{p}_{phash_hex}"
        fname = f"{key}.pkv"
        fpath = os.path.join(self.disk_dir, fname)

        with self._disk_lock:
            if key in self._disk_in_flight:
                return False
            existing = self._disk_index.get(key)
            if existing is not None and existing.get("model_sig") == self.model_sig and os.path.isfile(fpath):
                existing["mtime"] = time.time()
                try:
                    os.utime(fpath, None)
                except OSError:
                    pass
                return False
            self._disk_in_flight.add(key)

        raw_bytes: Optional[bytes] = None
        try:
            if self._has_serialize_entry:
                sz = int(self.lib.q4_pkv_entry_serialized_size(self.handle, int(entry_id)))
                if sz <= 0:
                    raise RuntimeError(f"invalid serialized size {sz}")
                buf = (ctypes.c_ubyte * sz)()
                written = ctypes.c_size_t(0)
                rc = int(
                    self.lib.q4_pkv_serialize_entry(
                        self.handle,
                        int(entry_id),
                        ctypes.c_uint64(self.model_sig),
                        buf,
                        ctypes.c_size_t(sz),
                        ctypes.byref(written),
                    )
                )
                if rc != 0 or written.value <= 0:
                    raise RuntimeError(f"q4_pkv_serialize_entry rc={rc}")
                raw_bytes = bytes(memoryview(buf)[:written.value])
            elif self._has_save_entry:
                rc = int(
                    self.lib.q4_pkv_save_entry(
                        self.handle,
                        int(entry_id),
                        fpath.encode("utf-8"),
                        ctypes.c_uint64(self.model_sig),
                    )
                )
                if rc != 0:
                    raise RuntimeError(f"q4_pkv_save_entry rc={rc}")
                raw_bytes = None
            else:
                raise RuntimeError("no native PKV save symbol")

            self._disk_q.put_nowait((key, fname, fpath, raw_bytes, toks, p, lora_key, is_anchor, phash_hex))
            return True
        except Exception:
            with self._disk_lock:
                self._disk_in_flight.discard(key)
                self.stats["disk_save_fail"] += 1
            return False

    def _disk_candidates(self, ids: List[int], max_p: int, lora_key: int) -> List[tuple[str, dict[str, Any], str]]:
        """Return matching on-disk index entries ordered by descending prefix length."""
        if not self.disk_enabled or self.disk_dir is None:
            return []
        limit = min(len(ids), max_p)
        if limit <= 0:
            return []
        with self._disk_lock:
            snap = [
                (k, meta)
                for k, meta in self._disk_index.items()
                if meta.get("lora_key", 0) == lora_key
                and meta.get("model_sig") == self.model_sig
                and 0 < int(meta.get("n_tokens", 0)) <= limit
            ]
        snap.sort(key=lambda kv: int(kv[1]["n_tokens"]), reverse=True)
        out: List[tuple[str, dict[str, Any], str]] = []
        missing_keys: List[str] = []
        for key, meta in snap:
            p = int(meta["n_tokens"])
            toks = meta["tokens"]
            if toks[0] != ids[0] or toks[p - 1] != ids[p - 1]:
                continue
            if ids[:p] != toks:
                continue
            fpath = os.path.join(self.disk_dir, meta["file"])
            if not os.path.isfile(fpath):
                missing_keys.append(key)
                continue
            out.append((key, meta, fpath))
        if missing_keys:
            with self._disk_lock:
                for mk in missing_keys:
                    self._disk_index.pop(mk, None)
                self._enforce_disk_budget_locked()
                self._write_disk_index_locked()
        return out

    def save_entry_to_disk(self, entry_id: int, path: str, model_sig: Optional[int] = None) -> int:
        """Direct wrapper over `q4_pkv_save_entry()`."""
        if not self.enabled or not self._has_save_entry:
            return -1
        sig = self.model_sig if model_sig is None else (int(model_sig) & 0xFFFFFFFFFFFFFFFF)
        return int(self.lib.q4_pkv_save_entry(self.handle, int(entry_id), str(path).encode("utf-8"), ctypes.c_uint64(sig)))

    def load_entry_from_disk(self, path: str, expected_model_sig: Optional[int] = None) -> tuple[int, int]:
        """Direct wrapper over `q4_pkv_load_entry()`. Returns `(n_tokens_or_err, entry_id)`."""
        if not self.enabled or not self._has_load_entry:
            return -1, -1
        sig = self.model_sig if expected_model_sig is None else (int(expected_model_sig) & 0xFFFFFFFFFFFFFFFF)
        out_ent = ctypes.c_int(-1)
        rc = int(
            self.lib.q4_pkv_load_entry(
                self.handle,
                str(path).encode("utf-8"),
                ctypes.c_uint64(sig),
                ctypes.byref(out_ent),
            )
        )
        return (rc, int(out_ent.value)) if rc > 0 else (rc, -1)

    # ------------------------------------------------------------------ engine wrappers
    @staticmethod
    def _arr(ids: List[int]):
        return (ctypes.c_int32 * len(ids))(*ids)

    def lookup(self, ids: List[int], max_p: int, lora_key: int = 0, *, allow_disk: bool = True) -> tuple[int, int]:
        min_p = 1 if self.anchors_enabled else PAGE
        if not self.enabled or max_p < min_p:
            return 0, -1
        if lora_key != 0 and not self._has_keyed_lookup:
            return 0, -1
        ent = ctypes.c_int(-1)
        n = min(len(ids), max_p)
        if n < min_p:
            return 0, -1
        arr = self._arr(ids[:n])
        if self._has_keyed_lookup:
            vram_p = int(self.lib.q4_pkv_lookup_keyed(self.handle, arr, n, max_p, ctypes.c_uint64(lora_key), ctypes.byref(ent)))
        else:
            vram_p = int(self.lib.q4_pkv_lookup(self.handle, arr, n, max_p, ctypes.byref(ent)))
        vram_ent = int(ent.value) if vram_p > 0 else -1
        if vram_p <= 0:
            vram_p = 0

        if allow_disk and self.disk_enabled:
            for key, meta, fpath in self._disk_candidates(ids, max_p, lora_key):
                if int(meta["n_tokens"]) <= vram_p:
                    break
                rc, loaded_ent = self.load_entry_from_disk(fpath, expected_model_sig=self.model_sig)
                if rc > 0 and loaded_ent >= 0:
                    now_ts = time.time()
                    try:
                        os.utime(fpath, None)
                    except OSError:
                        pass
                    with self._disk_lock:
                        if key in self._disk_index:
                            self._disk_index[key]["mtime"] = now_ts
                        self.stats["disk_hits"] += 1
                        self.stats["disk_hit_tokens"] += rc
                    if meta.get("is_anchor") or (rc % PAGE) != 0:
                        self._anchor_entries.add(loaded_ent)
                    else:
                        self._anchor_entries.discard(loaded_ent)
                    return rc, loaded_ent
                with self._disk_lock:
                    self.stats["disk_load_errors"] += 1
                    if -23 <= rc <= -10:
                        self._disk_index.pop(key, None)
                        self._write_disk_index_locked()
        return (vram_p, vram_ent) if vram_p > 0 else (0, -1)

    def insert(self, slot: int, ids: List[int], p: int, lora_key: int = 0) -> int:
        if not self.enabled or p <= 0 or p > len(ids):
            self.stats["insert_fail"] += 1
            return -5
        if lora_key != 0 and not self._has_keyed_insert:
            self.stats["insert_fail"] += 1
            return -1
        arr = self._arr(ids[:p])
        if self._has_keyed_insert:
            rc = int(self.lib.q4_pkv_insert_keyed(self.handle, slot, arr, p, ctypes.c_uint64(lora_key)))
        else:
            rc = int(self.lib.q4_pkv_insert(self.handle, slot, arr, p))
        if rc >= 0:
            self._anchor_entries.discard(rc)
            self.stats["inserts"] += 1
            self._maybe_schedule_disk_save(rc, ids, p, lora_key, is_anchor=((p % PAGE) != 0))
            self.spill_entry_to_l2(rc, ids, p, lora_key=lora_key)
        else:
            self.stats["insert_fail"] += 1
        return rc

    def snapshot_anchor(
        self,
        slot: int,
        ids: List[int],
        p: int,
        anchor_tok: Optional[int] = None,
        lora_key: int = 0,
    ) -> int:
        """Capture a decode-time anchor snapshot at arbitrary offset `p > 0` (need not be 64-aligned)."""
        if not self.anchors_enabled or p <= 0 or p > len(ids):
            self.stats["anchor_insert_fail"] += 1
            return -5
        tok = int(ids[p - 1]) if anchor_tok is None else int(anchor_tok)
        arr = self._arr(ids[:p])
        if lora_key != 0:
            if self._has_native_snapshot_anchor_keyed:
                rc = int(self.lib.awzeal_prefix_kv_snapshot_anchor_keyed(
                    self.handle, slot, arr, p, ctypes.c_int32(tok), ctypes.c_uint64(lora_key)
                ))
            elif self._has_keyed_insert:
                rc = int(self.lib.q4_pkv_insert_keyed(self.handle, slot, arr, p, ctypes.c_uint64(lora_key)))
            else:
                self.stats["anchor_insert_fail"] += 1
                return -1
        elif self._has_native_snapshot_anchor:
            rc = int(self.lib.awzeal_prefix_kv_snapshot_anchor(self.handle, slot, arr, p, ctypes.c_int32(tok)))
        elif self._has_keyed_insert:
            rc = int(self.lib.q4_pkv_insert_keyed(self.handle, slot, arr, p, ctypes.c_uint64(0)))
        else:
            rc = int(self.lib.q4_pkv_insert(self.handle, slot, arr, p))
        if rc >= 0:
            self._anchor_entries.add(rc)
            self.stats["anchor_inserts"] += 1
            self._maybe_schedule_disk_save(rc, ids, p, lora_key, is_anchor=True)
            self.spill_entry_to_l2(rc, ids, p, lora_key=lora_key)
        else:
            self.stats["anchor_insert_fail"] += 1
        return rc

    def spill_entry_to_l2(self, entry: int, ids: Sequence[int], p: int, lora_key: int = 0) -> bool:
        """Spill a live GPU L1 Prefix-KV entry to the L2 3FS-KV chunk store."""
        if self.l2_store is None or not self._has_l2_export_import or entry < 0 or p <= 0:
            return False
        try:
            from awzeal_3fs_kv import make_prefix_blob_key
            sz = int(self.lib.q4_pkv_export_entry_size(self.handle, int(entry)))
            if sz <= 0:
                return False
            buf = ctypes.create_string_buffer(sz)
            written = int(self.lib.q4_pkv_export_entry(self.handle, int(entry), buf, sz))
            if written <= 0:
                self.stats["l2_3fs_spill_fail"] += 1
                return False
            key_b, root_b, depth = make_prefix_blob_key(ids, p, lora_key=lora_key, model_fp=self.model_fp)
            self.l2_store.put(key_b, buf.raw[:written], root=root_b, depth=depth, lora_key=lora_key)
            self.stats["l2_3fs_spills"] += 1
            self.stats["l2_3fs_spill_bytes"] += written
            return True
        except Exception:
            self.stats["l2_3fs_spill_fail"] += 1
            return False

    def lookup_l2_and_import(
        self,
        ids: Sequence[int],
        max_p: int,
        lora_key: int = 0,
        *,
        min_p: int = 0,
        without_touch: bool = False,
    ) -> tuple[int, int]:
        """Search L2 3FS-KV from longest 64-token boundary down and import into GPU L1."""
        if self.l2_store is None or not self._has_l2_export_import or max_p < PAGE:
            return 0, -1
        try:
            from awzeal_3fs_kv import ReadMode, make_prefix_blob_key
            bound = (min(len(ids), max_p) // PAGE) * PAGE
            floor_p = max(self.min_tokens, min_p + 1, PAGE)
            mode = ReadMode.WITHOUT_TOUCH if without_touch else ReadMode.NORMAL
            p = bound
            while p >= floor_p:
                key_b, _, _ = make_prefix_blob_key(ids, p, lora_key=lora_key, model_fp=self.model_fp)
                ok, _, _ = self.l2_store.exists(key_b, lora_key=lora_key)
                if ok:
                    blob = self.l2_store.get(key_b, lora_key=lora_key, mode=mode)
                    if blob:
                        ent = int(self.lib.q4_pkv_import_entry(self.handle, blob, len(blob)))
                        if ent >= 0:
                            self.stats["l2_3fs_hits"] += 1
                            self.stats["l2_3fs_hit_tokens"] += p
                            return p, ent
                p -= PAGE
        except Exception:
            return 0, -1
        return 0, -1

    def engine_stats(self) -> dict[str, Any]:
        with self._disk_lock:
            disk_entries = len(self._disk_index)
            disk_bytes = int(self._disk_bytes)
            stats_snap = dict(self.stats)
        if not self.enabled:
            return {
                "enabled": False,
                "ram_entries": 0,
                "hits": 0,
                "hit_tokens": 0,
                "disk_enabled": False,
                "disk_dir": self.disk_dir,
                "disk_entries": disk_entries,
                "disk_bytes": disk_bytes,
                "disk_max_bytes": self.max_disk_bytes,
                "disk_hits": stats_snap["disk_hits"],
                "disk_hit_tokens": stats_snap["disk_hit_tokens"],
                "disk_saves": stats_snap["disk_saves"],
                "disk_evicts": stats_snap["disk_evicts"],
                "disk_load_errors": stats_snap["disk_load_errors"],
            }
        buf = (ctypes.c_longlong * 16)()
        self.lib.q4_pkv_stats(self.handle, buf)
        keys = [
            "enabled", "max_entries", "live_entries", "snapshot_arena_bytes", "extra_page_refs", "forks",
            "inserts", "hits", "misses", "evicts", "cow_pages", "saved_tokens", "shared_page_links",
            "used_pages", "total_pages", "page_bytes",
        ]
        out: dict[str, Any] = {k: int(buf[i]) for i, k in enumerate(keys)}
        if self._has_native_anchor_stats:
            abuf = (ctypes.c_longlong * 4)()
            self.lib.awzeal_prefix_kv_anchor_stats(self.handle, abuf)
            out["engine_anchor_inserts"] = int(abuf[0])
            out["engine_anchor_hits"] = int(abuf[1])
            out["engine_anchor_cow_pages"] = int(abuf[2])
            out["live_anchor_entries"] = int(abuf[3])
        out["ram_entries"] = int(buf[2])
        out["hits"] = max(int(buf[7]), int(stats_snap["hits"]))
        out["hit_tokens"] = max(int(buf[11]), int(stats_snap["hit_tokens"]))
        out["disk_enabled"] = self.disk_enabled
        out["disk_dir"] = self.disk_dir
        out["disk_entries"] = disk_entries
        out["disk_bytes"] = disk_bytes
        out["disk_max_bytes"] = self.max_disk_bytes
        out["disk_min_tokens"] = self.disk_min_tokens
        out["disk_hits"] = int(stats_snap["disk_hits"])
        out["disk_hit_tokens"] = int(stats_snap["disk_hit_tokens"])
        out["disk_saves"] = int(stats_snap["disk_saves"])
        out["disk_evicts"] = int(stats_snap["disk_evicts"])
        out["disk_load_errors"] = int(stats_snap["disk_load_errors"])
        out["model_sig"] = f"{self.model_sig:016x}"
        out.update({"policy_" + k: v for k, v in stats_snap.items()})
        out["anchors_enabled"] = self.anchors_enabled
        out["anchor_token_ids"] = list(self.anchor_token_ids)
        out["min_tokens"] = self.min_tokens
        if self.l2_store is not None:
            try:
                out["l2_3fs"] = self.l2_store.stats()
            except Exception:
                out["l2_3fs"] = {"enabled": True}
        return out

    # ------------------------------------------------------------------ scheduler hooks
    def _boundary(self, n: int, max_snap_len: Optional[int] = None) -> int:
        """Last page boundary that still leaves >= 1 prompt token to prefill (needed for first-token logits)."""
        if n <= 1:
            return 0
        upper = min(max_snap_len, n - 1) if max_snap_len is not None else (n - 1)
        return (upper // PAGE) * PAGE

    def admit(self, req: Any, prefilling: List[Any]) -> int:
        """Call right after the slot is assigned & reset. Returns the restored prefix length (0 = miss)."""
        req.pkv_snaps = set()
        req.pkv_wait = None
        req.pkv_cached_tokens = 0
        req.pkv_pending_anchor = None
        req.pkv_anchor_snapped = set()
        lora_key = int(getattr(req, "lora_key", 0))
        if not self.enabled or getattr(req, "has_vision", False):
            return 0
        if lora_key != 0 and not (self._has_keyed_lookup and self._has_keyed_insert):
            return 0
        ids = req.prompt_ids
        n = len(ids)
        if n - 1 < self.min_tokens and not self.anchors_enabled:
            return 0
        max_snap_len = getattr(req, "pkv_max_snap_len", None)
        own = self._boundary(n, max_snap_len)
        if n - 1 >= self.min_tokens and own >= self.min_tokens:
            req.pkv_snaps.add(own)
            # Tail-boundary guard: when `own` falls inside the closing assistant turn opener
            # (`<|im_end|>\n<|im_start|>assistant\n<think>\n`, typically 4-10 tokens), the last
            # page boundary changes on the next turn (e.g. n=3971 -> own=3968 -> 0% reuse).
            # Also snapshot one page earlier (`own - PAGE`) so multi-turn & tool continuations hit.
            if (n - own) < TAIL_GUARD_TOKENS and (own - PAGE) >= self.min_tokens:
                req.pkv_snaps.add(own - PAGE)
        # System-prompt prefix snapshot: cache the shared system+tools block (ended by the first
        # `<|im_end|>` or explicit `req.pkv_system_end`) on a 64-token page boundary so every NEW
        # conversation with the same system prompt + tools restores ~80-85% of the prompt instantly.
        sys_end = int(getattr(req, "pkv_system_end", 0) or 0)
        if sys_end <= 0 and self._im_end_id is not None and n >= self.min_tokens:
            try:
                first_end = ids.index(self._im_end_id)
                if first_end >= self.min_tokens:
                    sys_end = first_end + 1
            except ValueError:
                sys_end = 0
        if sys_end >= self.min_tokens:
            sys_cap = min(sys_end, max_snap_len) if max_snap_len is not None else sys_end
            sys_page = (min(sys_cap, n - 1) // PAGE) * PAGE
            if sys_page >= self.min_tokens and (own == 0 or sys_page < own):
                req.pkv_snaps.add(sys_page)
        restored = self.try_restore(req)
        if restored:
            return restored
        if n - 1 < self.min_tokens:
            return 0
        # in-flight dedupe: follow a leader that is still before the shared boundary
        req_cap = min(max_snap_len, n - 1) if max_snap_len is not None else (n - 1)
        best = None
        for lead in prefilling:
            if (
                lead is req
                or lead.slot < 0
                or getattr(lead, "has_vision", False)
                or int(getattr(lead, "lora_key", 0)) != lora_key
            ):
                continue
            lead_max = getattr(lead, "pkv_max_snap_len", None)
            lead_cap = min(lead_max, len(lead.prompt_ids)) if lead_max is not None else len(lead.prompt_ids)
            pb = (min(_lcp(ids, lead.prompt_ids), req_cap, lead_cap) // PAGE) * PAGE
            if pb < self.min_tokens or lead.prefill_pos > pb:
                continue
            if best is None or pb > best[1]:
                best = (lead, pb)
        if best is not None:
            lead, pb = best
            if not hasattr(lead, "pkv_snaps"):
                lead.pkv_snaps = set()
            lead.pkv_snaps.add(pb)
            req.pkv_wait = (lead, pb)
            self.stats["followers"] += 1
        return 0

    def try_restore(self, req: Any) -> int:
        lora_key = int(getattr(req, "lora_key", 0))
        max_p = len(req.prompt_ids) - 1
        p, ent = self.lookup(req.prompt_ids, max_p, lora_key=lora_key)
        if self.l2_store is not None and self._has_l2_export_import:
            l2_p, l2_ent = self.lookup_l2_and_import(
                req.prompt_ids,
                max_p,
                lora_key=lora_key,
                min_p=max(p, req.prefill_pos),
                without_touch=bool(getattr(req, "kv_without_touch", False)),
            )
            if l2_p > p and l2_ent >= 0:
                p, ent = l2_p, l2_ent
        if p <= req.prefill_pos:
            return 0
        rp = int(self.lib.q4_pkv_restore(self.handle, ent, req.slot))
        if rp != p:
            return 0
        req.prefill_pos = p
        req.pkv_cached_tokens = p
        req.hist = list(req.prompt_ids[:p])
        req.pkv_wait = None
        req.pkv_snaps = {s for s in getattr(req, "pkv_snaps", set()) if s > p}
        self.stats["hits"] += 1
        self.stats["hit_tokens"] += p
        if (p % PAGE) != 0 or ent in self._anchor_entries:
            self.stats["anchor_hits"] += 1
            self.stats["anchor_hit_tokens"] += p
        return p

    def runnable(self, req: Any, prefilling: List[Any]) -> bool:
        w = getattr(req, "pkv_wait", None)
        if not w:
            return True
        lead, pb = w
        if lead in prefilling and lead.slot >= 0 and lead.prefill_pos < pb:
            return False  # leader still computing the shared prefix: don't duplicate it
        # leader reached (entry should exist), passed without snapshot, or vanished -> restore if possible
        req.pkv_wait = None
        if req.prefill_pos == 0 and not self.try_restore(req):
            self.stats["follower_fallbacks"] += 1
        return True

    def leader_of_waiting(self, prefilling: List[Any]) -> List[Any]:
        """Leaders that have an interactive follower waiting (scheduler should prefill them at interactive priority)."""
        out = []
        for r in prefilling:
            w = getattr(r, "pkv_wait", None)
            if w and r.priority <= 0 and w[0] not in out:
                out.append(w[0])
        return out

    def clamp(self, req: Any, take: int) -> int:
        snaps = getattr(req, "pkv_snaps", None)
        if not self.enabled or not snaps:
            return take
        pos = req.prefill_pos
        nxt = min((s for s in snaps if s > pos), default=None)
        if nxt is not None and pos + take > nxt:
            return nxt - pos
        return take

    def after_chunk(self, req: Any) -> None:
        snaps = getattr(req, "pkv_snaps", None)
        if not self.enabled or not snaps:
            return
        pos = req.prefill_pos
        if pos in snaps:
            snaps.discard(pos)
            max_snap_len = getattr(req, "pkv_max_snap_len", None)
            if max_snap_len is not None and pos > max_snap_len:
                return
            lora_key = int(getattr(req, "lora_key", 0))
            self.insert(req.slot, req.prompt_ids, pos, lora_key=lora_key)

    # ------------------------------------------------------------------ decode-time anchor hooks
    def arm_decode_anchor(self, req: Any, tok_id: int, target_hist_len: Optional[int] = None) -> bool:
        """Arm an anchor snapshot when `tok_id` is emitted and scheduled to be forwarded next step."""
        if not self.should_anchor(tok_id) or getattr(req, "has_vision", False):
            return False
        target = len(req.hist) if target_hist_len is None else int(target_hist_len)
        if target <= 0:
            return False
        max_snap_len = getattr(req, "pkv_max_snap_len", None)
        if max_snap_len is not None and target > max_snap_len:
            return False
        snapped = getattr(req, "pkv_anchor_snapped", None)
        if snapped is None:
            snapped = set()
            req.pkv_anchor_snapped = snapped
        if target in snapped or len(snapped) >= self.max_anchors_per_req:
            return False
        req.pkv_pending_anchor = (int(tok_id), target)
        return True

    def snapshot_anchor_now(
        self,
        req: Any,
        pos: Optional[int] = None,
        anchor_tok: Optional[int] = None,
    ) -> int:
        """Snapshot `req.slot`'s current GPU GDN/SWA + KV state at arbitrary offset `pos`."""
        if not self.anchors_enabled or getattr(req, "has_vision", False):
            return -1
        slot = getattr(req, "slot", -1)
        if slot is None or slot < 0:
            return -1
        hist = getattr(req, "hist", None)
        if not hist:
            return -1
        p = len(hist) if pos is None else int(pos)
        if p <= 0 or p > len(hist):
            return -1
        max_snap_len = getattr(req, "pkv_max_snap_len", None)
        if max_snap_len is not None and p > max_snap_len:
            return -1
        snapped = getattr(req, "pkv_anchor_snapped", None)
        if snapped is None:
            snapped = set()
            req.pkv_anchor_snapped = snapped
        if p in snapped or len(snapped) >= self.max_anchors_per_req:
            return -1
        lora_key = int(getattr(req, "lora_key", 0))
        rc = self.snapshot_anchor(slot, hist, p, anchor_tok=anchor_tok, lora_key=lora_key)
        if rc >= 0:
            snapped.add(p)
        return rc

    def flush_pending_anchor(self, req: Any) -> int:
        """Snapshot any armed decode-time anchor whose token was just forwarded into `req.slot`."""
        pending = getattr(req, "pkv_pending_anchor", None)
        if not pending:
            return -1
        req.pkv_pending_anchor = None
        tok_id, target_len = pending
        hist = getattr(req, "hist", None)
        if not hist or len(hist) != target_len:
            return -1
        return self.snapshot_anchor_now(req, pos=target_len, anchor_tok=tok_id)

    def on_decode_step(
        self,
        req: Any,
        emitted_tok: int,
        *,
        finished: bool = False,
        already_appended: bool = False,
    ) -> int:
        """Combined decode-step hook matching `awzeal-d`'s Rust scheduler lifecycle.

        Call immediately after a decode forward pass completes for `req` and yields `emitted_tok`:
        1. Flushes any pending anchor from the previous step (whose token was JUST forwarded into GPU state).
        2. If `finished` and `emitted_tok` is a stop anchor (e.g. `<|im_end|>`), snapshots the exact
           completed-turn state currently in the slot before `slot_reset`.
        3. Otherwise, if `emitted_tok` is an anchor (`<tool_call>`, `</tool_call>`, `</think>`),
           arms `req.pkv_pending_anchor` so the next decode step snapshots immediately after it is forwarded.
        """
        if not self.anchors_enabled or getattr(req, "has_vision", False):
            return -1
        hist = getattr(req, "hist", None) or []
        state_len = (len(hist) - 1) if (already_appended and len(hist) > 0) else len(hist)

        # Flush pending anchor whose token was just consumed into slot state
        rc = -1
        pending = getattr(req, "pkv_pending_anchor", None)
        if pending is not None:
            req.pkv_pending_anchor = None
            tok_id, target_len = pending
            if state_len == target_len:
                rc = self.snapshot_anchor_now(req, pos=target_len, anchor_tok=tok_id)

        if finished:
            if self.should_anchor(emitted_tok) and state_len > 0:
                stop_rc = self.snapshot_anchor_now(req, pos=state_len, anchor_tok=emitted_tok)
                if stop_rc >= 0:
                    rc = stop_rc
        else:
            next_target = len(hist) if already_appended else (len(hist) + 1)
            self.arm_decode_anchor(req, emitted_tok, target_hist_len=next_target)
        return rc
