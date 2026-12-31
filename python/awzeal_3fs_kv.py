"""awzeal_3fs_kv.py — Python ctypes bridge for libawzeal_3fs_kv (3FS-compatible L2 Chunk KV Engine).

Wraps `src/kvstore/{awzeal_3fs_ec,awzeal_3fs_kv,awzeal_3fs_usrbio}.{h,c}`:
  - Prefix-tree-aware BlobKey { key, root, depth, lora_key }
  - Raw-syscall Linux io_uring + O_DIRECT (transparent pread/pwrite & macOS F_NOCACHE fallback)
  - 256-block group bitset slab allocator + Parquet-style AW3FSKV1 ChunkFooter + CRC32C
  - ReadBinPacker coalesced batch reads + ReadMode.WITHOUT_TOUCH (evals never pollute LRU)
  - Cauchy GF(2^8) Reed-Solomon RS(k,m) erasure coding + ETag CAS reconstructOnRead guard
  - Native 3FS mount detector (`statfs().f_type == 0x8f3f5fff`) + 272-byte USRBIO shm ring

Also exposes a deterministic pure-Python fallback (`InMemoryFallback3FSKV`) when the native
shared library is not compiled on a host (e.g., Windows CI) so callers keep one uniform API.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import struct
import sys
import threading
from collections import OrderedDict
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ── Constants & Status Codes (mirroring awzeal_3fs_ec.h / awzeal_3fs_kv.h) ──

AWZEAL_3FS_OK = 0
AWZEAL_3FS_ERR_INVAL = -1
AWZEAL_3FS_ERR_NOMEM = -2
AWZEAL_3FS_ERR_IO = -3
AWZEAL_3FS_ERR_NOTFOUND = -4
AWZEAL_3FS_ERR_CRC = -5
AWZEAL_3FS_ERR_FULL = -6
AWZEAL_3FS_ERR_ETAG_RACE = -7
AWZEAL_3FS_ERR_UNRECOV = -8

AWZEAL_3FS_FLAG_NONE = 0
AWZEAL_3FS_FLAG_DISABLE_URING = 1 << 0
AWZEAL_3FS_FLAG_DISABLE_DIRECT = 1 << 1
AWZEAL_3FS_FLAG_IN_MEMORY = 1 << 2
AWZEAL_3FS_FLAG_SYNC_ON_WRITE = 1 << 3

AWZEAL_HF3FS_SUPER_MAGIC = 0x8F3F5FFF
AWZEAL_HF3FS_BLOB_IO_HDR_SIZE = 272


class ReadMode(IntEnum):
    NORMAL = 0
    WITHOUT_TOUCH = 1


class BlobIoOp(IntEnum):
    READ = 1
    PUT = 2
    PUT_EXCL = 3
    DELETE = 4


# ── ctypes Struct Definitions ───────────────────────────────────────────────

class _CConfig(ctypes.Structure):
    _fields_ = [
        ("dir_path", ctypes.c_char_p),
        ("max_disk_bytes", ctypes.c_uint64),
        ("queue_depth", ctypes.c_uint32),
        ("merge_gap_bytes", ctypes.c_uint32),
        ("max_merged_bytes", ctypes.c_uint32),
        ("flags", ctypes.c_uint32),
    ]


class _CBlobKey(ctypes.Structure):
    _fields_ = [
        ("key", ctypes.POINTER(ctypes.c_uint8)),
        ("key_len", ctypes.c_uint32),
        ("root", ctypes.POINTER(ctypes.c_uint8)),
        ("root_len", ctypes.c_uint32),
        ("depth", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
        ("lora_key", ctypes.c_uint64),
    ]


class _CWriteReq(ctypes.Structure):
    _fields_ = [
        ("key", _CBlobKey),
        ("data", ctypes.c_void_p),
        ("data_len", ctypes.c_uint64),
        ("flags", ctypes.c_uint32),
        ("_pad", ctypes.c_uint32),
    ]


class _CWriteRes(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("crc32c", ctypes.c_uint32),
        ("etag", ctypes.c_uint64),
        ("bytes_written", ctypes.c_uint64),
    ]


class _CReadReq(ctypes.Structure):
    _fields_ = [
        ("key", _CBlobKey),
        ("dst", ctypes.c_void_p),
        ("dst_cap", ctypes.c_uint64),
    ]


class _CReadRes(ctypes.Structure):
    _fields_ = [
        ("status", ctypes.c_int32),
        ("crc32c", ctypes.c_uint32),
        ("data_len", ctypes.c_uint64),
        ("etag", ctypes.c_uint64),
        ("create_ts_us", ctypes.c_uint64),
    ]


class _CStats(ctypes.Structure):
    _fields_ = [
        ("hits", ctypes.c_uint64),
        ("misses", ctypes.c_uint64),
        ("without_touch_reads", ctypes.c_uint64),
        ("writes", ctypes.c_uint64),
        ("overwrites", ctypes.c_uint64),
        ("removes", ctypes.c_uint64),
        ("evictions", ctypes.c_uint64),
        ("crc_errors", ctypes.c_uint64),
        ("binpack_requests", ctypes.c_uint64),
        ("binpack_merged_ios", ctypes.c_uint64),
        ("bytes_read", ctypes.c_uint64),
        ("bytes_written", ctypes.c_uint64),
        ("bytes_disk_read", ctypes.c_uint64),
        ("bytes_disk_written", ctypes.c_uint64),
        ("active_entries", ctypes.c_uint64),
        ("used_blocks", ctypes.c_uint64),
        ("total_blocks", ctypes.c_uint64),
        ("iouring_active", ctypes.c_uint32),
        ("odirect_active", ctypes.c_uint32),
        ("in_memory", ctypes.c_uint32),
        ("queue_depth", ctypes.c_uint32),
    ]


class _CDetectInfo(ctypes.Structure):
    _fields_ = [
        ("caps", ctypes.c_uint32),
        ("fs_magic", ctypes.c_uint32),
        ("is_native_3fs_mount", ctypes.c_int32),
        ("has_blob_usrbio_ctrl", ctypes.c_int32),
        ("has_lib_usrbio", ctypes.c_int32),
        ("has_lib_kvcache", ctypes.c_int32),
        ("resolved_backend", ctypes.c_char * 64),
    ]


class _CChainSelection(ctypes.Structure):
    _fields_ = [
        ("primary_target", ctypes.c_uint32),
        ("ec_group_id", ctypes.c_uint32),
        ("ec_offset", ctypes.c_uint8),
        ("_pad", ctypes.c_uint8 * 3),
    ]


# ── Library Discovery ───────────────────────────────────────────────────────

def _find_3fs_lib(explicit: Optional[str] = None) -> Optional[str]:
    ext = "dylib" if sys.platform == "darwin" else "so"
    libname = f"libawzeal_3fs_kv.{ext}"
    cands: List[Path] = []
    if explicit:
        cands.append(Path(explicit))
    env_p = os.environ.get("AWZEAL_3FS_KV_LIB")
    if env_p:
        cands.append(Path(env_p))
    here = Path(__file__).resolve().parent
    cands.extend([
        here.parent / "build" / libname,
        here / "out-bonsai" / libname,
        here / "out-v3" / libname,
        Path("/opt/awzeal/out-bonsai") / libname,
        Path.home() / "awzeal-dyn" / "out-bonsai" / libname,
        Path.home() / "awzeal-dyn" / "out-v3" / libname,
    ])
    for c in cands:
        if c.is_file():
            return str(c)
    return None


def _bind_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.awzeal_3fs_crc32c.argtypes = [ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t]
    lib.awzeal_3fs_crc32c.restype = ctypes.c_uint32

    lib.awzeal_3fs_ec_shard_len.argtypes = [ctypes.c_size_t, ctypes.c_uint32, ctypes.c_size_t]
    lib.awzeal_3fs_ec_shard_len.restype = ctypes.c_size_t

    lib.awzeal_3fs_ec_encode.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p, ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t,
    ]
    lib.awzeal_3fs_ec_encode.restype = ctypes.c_int

    lib.awzeal_3fs_ec_decode.argtypes = [
        ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p,
    ]
    lib.awzeal_3fs_ec_decode.restype = ctypes.c_int

    lib.awzeal_3fs_ec_check_repair_etag.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64]
    lib.awzeal_3fs_ec_check_repair_etag.restype = ctypes.c_int

    lib.awzeal_3fs_chain_select.argtypes = [
        ctypes.c_void_p, ctypes.c_size_t, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.POINTER(_CChainSelection),
    ]
    lib.awzeal_3fs_chain_select.restype = ctypes.c_int

    lib.awzeal_3fs_ec_fragment_target.argtypes = [
        ctypes.POINTER(_CChainSelection), ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32,
    ]
    lib.awzeal_3fs_ec_fragment_target.restype = ctypes.c_uint32

    lib.awzeal_3fs_config_default.argtypes = [ctypes.POINTER(_CConfig), ctypes.c_char_p]
    lib.awzeal_3fs_config_default.restype = None

    lib.awzeal_3fs_kv_open.argtypes = [ctypes.POINTER(_CConfig)]
    lib.awzeal_3fs_kv_open.restype = ctypes.c_void_p

    lib.awzeal_3fs_kv_close.argtypes = [ctypes.c_void_p]
    lib.awzeal_3fs_kv_close.restype = None

    lib.awzeal_3fs_kv_sync_footer.argtypes = [ctypes.c_void_p]
    lib.awzeal_3fs_kv_sync_footer.restype = ctypes.c_int

    lib.awzeal_3fs_kv_put.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_uint32, ctypes.c_uint64,
        ctypes.c_void_p, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.awzeal_3fs_kv_put.restype = ctypes.c_int

    lib.awzeal_3fs_kv_get.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_uint64, ctypes.c_int,
        ctypes.c_void_p, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.awzeal_3fs_kv_get.restype = ctypes.c_int

    lib.awzeal_3fs_kv_exists.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p, ctypes.c_uint32,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_uint64),
    ]
    lib.awzeal_3fs_kv_exists.restype = ctypes.c_int

    lib.awzeal_3fs_kv_delete.argtypes = [
        ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_uint64,
    ]
    lib.awzeal_3fs_kv_delete.restype = ctypes.c_int

    lib.awzeal_3fs_kv_stats.argtypes = [ctypes.c_void_p, ctypes.POINTER(_CStats)]
    lib.awzeal_3fs_kv_stats.restype = None

    lib.awzeal_3fs_detect_mount.argtypes = [ctypes.c_char_p, ctypes.POINTER(_CDetectInfo)]
    lib.awzeal_3fs_detect_mount.restype = ctypes.c_int

    return lib


def load_3fs_library(lib_path: Optional[str] = None) -> Optional[ctypes.CDLL]:
    path = _find_3fs_lib(lib_path)
    if not path:
        return None
    try:
        return _bind_lib(ctypes.CDLL(path))
    except OSError:
        return None


# ── Prefix Key Helpers (match awzeal_prefix_kv.cuh 64-token block chaining) ─

def make_prefix_blob_key(
    token_ids: Sequence[int],
    p: int,
    lora_key: int = 0,
    model_fp: str = "",
) -> Tuple[bytes, bytes, int]:
    """Compute deterministic `(key_bytes, root_bytes, depth)` for a prefix of length `p`.

    - `root`: first 64-token block hash (or full prefix when `p < 64`), used by 3FS
      chain mapping so all descendants of the same system prompt co-locate cleanly.
    - `depth`: `p // 64` (0 for root block).
    - `key`: 16-byte binary SHA-256 digest of `(model_fp, lora_key, p, token_ids[:p])`.
    """
    prefix = token_ids[:p]
    depth = p // 64
    root_slice = prefix[:64] if len(prefix) >= 64 else prefix
    h_root = hashlib.sha256(
        f"aw3fs-root:{model_fp}:{lora_key}:".encode()
        + struct.pack(f"<{len(root_slice)}i", *root_slice)
    ).digest()[:16]
    h_key = hashlib.sha256(
        f"aw3fs-key:{model_fp}:{lora_key}:{p}:".encode()
        + struct.pack(f"<{len(prefix)}i", *prefix)
    ).digest()[:16]
    return h_key, h_root, depth


# ── Main Python Facade ──────────────────────────────────────────────────────

def detect_3fs_mount(path: str, lib_path: Optional[str] = None) -> Dict[str, Any]:
    lib = load_3fs_library(lib_path)
    if lib is not None:
        info = _CDetectInfo()
        lib.awzeal_3fs_detect_mount(path.encode("utf-8"), ctypes.byref(info))
        return {
            "native_c_lib": True,
            "caps": int(info.caps),
            "fs_magic": hex(int(info.fs_magic)),
            "is_native_3fs_mount": bool(info.is_native_3fs_mount),
            "has_blob_usrbio_ctrl": bool(info.has_blob_usrbio_ctrl),
            "has_lib_usrbio": bool(info.has_lib_usrbio),
            "has_lib_kvcache": bool(info.has_lib_kvcache),
            "resolved_backend": info.resolved_backend.decode("utf-8", errors="replace"),
        }
    has_ctrl = os.path.exists(os.path.join(path, ".hf3fs_usrbio")) if path else False
    return {
        "native_c_lib": False,
        "caps": 0,
        "fs_magic": "0x0",
        "is_native_3fs_mount": False,
        "has_blob_usrbio_ctrl": has_ctrl,
        "has_lib_usrbio": False,
        "has_lib_kvcache": False,
        "resolved_backend": "python-fallback-3fs-kv",
    }


@dataclass
class ECStripe:
    k: int
    m: int
    orig_len: int
    shard_len: int
    shards: List[bytes]


class ThreeFSECCodec:
    """Cauchy GF(2^8) Reed-Solomon RS(k,m) backed by libawzeal_3fs_kv."""

    def __init__(self, k: int = 4, m: int = 2, lib_path: Optional[str] = None) -> None:
        self.k = int(k)
        self.m = int(m)
        self._lib = load_3fs_library(lib_path)
        if self._lib is None:
            raise RuntimeError("libawzeal_3fs_kv shared library not found; run `make cpu`")

    def encode(self, data: bytes) -> ECStripe:
        slen = int(self._lib.awzeal_3fs_ec_shard_len(len(data), self.k, 64))
        total = self.k + self.m
        bufs = [ctypes.create_string_buffer(slen) for _ in range(total)]
        ptrs = (ctypes.c_void_p * total)(*(ctypes.cast(b, ctypes.c_void_p) for b in bufs))
        rc = self._lib.awzeal_3fs_ec_encode(
            self.k, self.m, data, len(data), ptrs, slen
        )
        if rc != AWZEAL_3FS_OK:
            raise RuntimeError(f"awzeal_3fs_ec_encode failed: {rc}")
        return ECStripe(
            k=self.k,
            m=self.m,
            orig_len=len(data),
            shard_len=slen,
            shards=[b.raw for b in bufs],
        )

    def decode(self, shards: Sequence[Optional[bytes]], shard_len: int, orig_len: int) -> bytes:
        total = self.k + self.m
        if len(shards) != total:
            raise ValueError(f"expected {total} shard slots, got {len(shards)}")
        present = (ctypes.c_uint8 * total)(*(1 if s is not None else 0 for s in shards))
        keep = [ctypes.create_string_buffer(s, shard_len) if s is not None else None for s in shards]
        ptrs = (ctypes.c_void_p * total)(
            *(ctypes.cast(b, ctypes.c_void_p) if b is not None else 0 for b in keep)
        )
        out = ctypes.create_string_buffer(orig_len)
        rc = self._lib.awzeal_3fs_ec_decode(
            self.k, self.m, ptrs, present, shard_len, orig_len, out
        )
        if rc != AWZEAL_3FS_OK:
            raise RuntimeError(f"awzeal_3fs_ec_decode failed: {rc}")
        return out.raw

    def check_repair_etag(self, meta_exists: bool, current_etag: int, expected_etag: int) -> bool:
        return self._lib.awzeal_3fs_ec_check_repair_etag(
            1 if meta_exists else 0, int(current_etag), int(expected_etag)
        ) == AWZEAL_3FS_OK

    def select_targets(self, root: bytes, depth: int, n_targets: int) -> Tuple[int, List[int]]:
        sel = _CChainSelection()
        rc = self._lib.awzeal_3fs_chain_select(
            root, len(root), int(depth), int(n_targets), self.k + self.m, ctypes.byref(sel)
        )
        if rc != AWZEAL_3FS_OK:
            raise RuntimeError(f"awzeal_3fs_chain_select failed: {rc}")
        frags = [
            int(self._lib.awzeal_3fs_ec_fragment_target(ctypes.byref(sel), f, self.k + self.m, int(n_targets)))
            for f in range(self.k + self.m)
        ]
        return int(sel.primary_target), frags


class Awzeal3FSKVStore:
    """High-level L2 3FS-compatible Chunk KV store for awzeal-d / awzeal_qwen4_v2_serve."""

    def __init__(
        self,
        dir_path: Optional[str] = None,
        *,
        max_disk_bytes: int = 4 * 1024**3,
        queue_depth: int = 64,
        merge_gap_bytes: int = 65536,
        flags: int = AWZEAL_3FS_FLAG_NONE,
        lib_path: Optional[str] = None,
    ) -> None:
        self.dir_path = dir_path
        self.max_disk_bytes = int(max_disk_bytes)
        self._lib = load_3fs_library(lib_path)
        self._handle: Any = None
        self._closed = False
        self._lock = threading.RLock()

        # Fallback pure-Python in-memory LRU if native library unavailable
        self._py_entries: "OrderedDict[Tuple[bytes, int], Tuple[bytes, int]]" = OrderedDict()
        self._py_bytes = 0
        self._py_etag = 1
        self._py_stats = {
            "hits": 0, "misses": 0, "without_touch_reads": 0,
            "writes": 0, "evictions": 0, "bytes_read": 0, "bytes_written": 0,
        }

        if self._lib is not None:
            cfg = _CConfig()
            self._lib.awzeal_3fs_config_default(
                ctypes.byref(cfg),
                dir_path.encode("utf-8") if dir_path else None,
            )
            cfg.max_disk_bytes = int(max_disk_bytes)
            cfg.queue_depth = int(queue_depth)
            cfg.merge_gap_bytes = int(merge_gap_bytes)
            cfg.flags = int(flags) if dir_path else int(flags | AWZEAL_3FS_FLAG_IN_MEMORY)
            self._handle = self._lib.awzeal_3fs_kv_open(ctypes.byref(cfg))
            if not self._handle:
                raise RuntimeError(f"awzeal_3fs_kv_open failed for dir_path={dir_path!r}")

    @property
    def native(self) -> bool:
        return self._handle is not None

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("Awzeal3FSKVStore is closed")

    def put(
        self,
        key: bytes,
        data: bytes,
        *,
        root: Optional[bytes] = None,
        depth: int = 0,
        lora_key: int = 0,
    ) -> int:
        self._ensure_open()
        if self._handle is not None:
            r = root if root is not None else key
            etag = ctypes.c_uint64(0)
            rc = self._lib.awzeal_3fs_kv_put(
                self._handle,
                key, len(key),
                r, len(r),
                int(depth), int(lora_key),
                data, len(data),
                ctypes.byref(etag),
            )
            if rc != AWZEAL_3FS_OK:
                raise RuntimeError(f"awzeal_3fs_kv_put failed: rc={rc}")
            return int(etag.value)

        with self._lock:
            k = (bytes(key), int(lora_key))
            if k in self._py_entries:
                old_b, _ = self._py_entries.pop(k)
                self._py_bytes -= len(old_b)
            while self._py_entries and self._py_bytes + len(data) > self.max_disk_bytes:
                _, (ev_b, _) = self._py_entries.popitem(last=False)
                self._py_bytes -= len(ev_b)
                self._py_stats["evictions"] += 1
            etag_v = self._py_etag
            self._py_etag += 1
            self._py_entries[k] = (bytes(data), etag_v)
            self._py_bytes += len(data)
            self._py_stats["writes"] += 1
            self._py_stats["bytes_written"] += len(data)
            return etag_v

    def exists(self, key: bytes, *, lora_key: int = 0) -> Tuple[bool, int, int]:
        self._ensure_open()
        if self._handle is not None:
            olen = ctypes.c_uint64(0)
            oetag = ctypes.c_uint64(0)
            ex = int(self._lib.awzeal_3fs_kv_exists(
                self._handle, key, len(key), int(lora_key),
                ctypes.byref(olen), ctypes.byref(oetag),
            ))
            return (ex > 0, int(olen.value), int(oetag.value))
        with self._lock:
            val = self._py_entries.get((bytes(key), int(lora_key)))
            if val is None:
                return (False, 0, 0)
            return (True, len(val[0]), val[1])

    def get(
        self,
        key: bytes,
        *,
        lora_key: int = 0,
        mode: ReadMode = ReadMode.NORMAL,
    ) -> Optional[bytes]:
        self._ensure_open()
        if self._handle is not None:
            ok, sz, _ = self.exists(key, lora_key=lora_key)
            if not ok:
                # Call get with empty cap so miss counter increments accurately
                olen = ctypes.c_uint64(0)
                oetag = ctypes.c_uint64(0)
                self._lib.awzeal_3fs_kv_get(
                    self._handle, key, len(key), int(lora_key), int(mode),
                    None, 0, ctypes.byref(olen), ctypes.byref(oetag),
                )
                return None
            buf = ctypes.create_string_buffer(max(sz, 1))
            olen = ctypes.c_uint64(0)
            oetag = ctypes.c_uint64(0)
            rc = int(self._lib.awzeal_3fs_kv_get(
                self._handle, key, len(key), int(lora_key), int(mode),
                buf, sz, ctypes.byref(olen), ctypes.byref(oetag),
            ))
            if rc == AWZEAL_3FS_ERR_NOTFOUND:
                return None
            if rc != AWZEAL_3FS_OK:
                raise RuntimeError(f"awzeal_3fs_kv_get failed: rc={rc}")
            return buf.raw[: int(olen.value)]

        with self._lock:
            k = (bytes(key), int(lora_key))
            val = self._py_entries.get(k)
            if val is None:
                self._py_stats["misses"] += 1
                return None
            if mode == ReadMode.NORMAL:
                self._py_entries.move_to_end(k)
                self._py_stats["hits"] += 1
            else:
                self._py_stats["without_touch_reads"] += 1
            self._py_stats["bytes_read"] += len(val[0])
            return val[0]

    def delete(self, key: bytes, *, lora_key: int = 0) -> bool:
        self._ensure_open()
        if self._handle is not None:
            return int(self._lib.awzeal_3fs_kv_delete(
                self._handle, key, len(key), int(lora_key)
            )) == AWZEAL_3FS_OK
        with self._lock:
            val = self._py_entries.pop((bytes(key), int(lora_key)), None)
            if val is None:
                return False
            self._py_bytes -= len(val[0])
            return True

    def sync_footer(self) -> None:
        self._ensure_open()
        if self._handle is not None:
            rc = int(self._lib.awzeal_3fs_kv_sync_footer(self._handle))
            if rc != AWZEAL_3FS_OK:
                raise RuntimeError(f"awzeal_3fs_kv_sync_footer failed: rc={rc}")

    def stats(self) -> Dict[str, Any]:
        if self._handle is not None:
            st = _CStats()
            self._lib.awzeal_3fs_kv_stats(self._handle, ctypes.byref(st))
            return {
                "native": True,
                "dir_path": self.dir_path,
                "hits": int(st.hits),
                "misses": int(st.misses),
                "without_touch_reads": int(st.without_touch_reads),
                "writes": int(st.writes),
                "overwrites": int(st.overwrites),
                "removes": int(st.removes),
                "evictions": int(st.evictions),
                "crc_errors": int(st.crc_errors),
                "binpack_requests": int(st.binpack_requests),
                "binpack_merged_ios": int(st.binpack_merged_ios),
                "bytes_read": int(st.bytes_read),
                "bytes_written": int(st.bytes_written),
                "bytes_disk_read": int(st.bytes_disk_read),
                "bytes_disk_written": int(st.bytes_disk_written),
                "active_entries": int(st.active_entries),
                "used_blocks": int(st.used_blocks),
                "total_blocks": int(st.total_blocks),
                "iouring_active": bool(st.iouring_active),
                "odirect_active": bool(st.odirect_active),
                "in_memory": bool(st.in_memory),
                "queue_depth": int(st.queue_depth),
            }
        with self._lock:
            return {
                "native": False,
                "dir_path": self.dir_path,
                **self._py_stats,
                "active_entries": len(self._py_entries),
                "used_bytes": self._py_bytes,
                "in_memory": True,
            }

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._handle is not None:
            self._lib.awzeal_3fs_kv_close(self._handle)
            self._handle = None

    def __enter__(self) -> "Awzeal3FSKVStore":
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass
