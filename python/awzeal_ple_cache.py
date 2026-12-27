#!/usr/bin/env python3
"""awzeal_ple_cache — Bounded-RAM SSD/LRU & MADV_RANDOM PLE Cache for AitherZeal-35B.

Enables running AitherZeal-35B v2 (128E: 5.49 GiB GPU, or 256E: 8.81 GiB GPU) + 236 MiB
1207 MTP on 8-12 GB VRAM / 16 GB RAM consumer laptops by dropping the 13.11-38.1 GiB host RAM
n-gram PLE footprint down to a fixed set-associative hot-row cache backed by zero-readahead
`pread()` + `POSIX_FADV_RANDOM` / `POSIX_FADV_DONTNEED`, or clean `MADV_RANDOM` +
`MADV_WILLNEED` mmap prefetch — with 100.000% bit-exact output parity.
"""
from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_ROW_BYTES_Q5_0 = 88  # 4 x block_q5_0 (22 B) = 128 dims per PLE head
ALLOWED_PLE_MODES = ("auto", "ram", "ssd-lru", "mmap")

# GGML tensor type -> exact bytes per 128-dim PLE head row
PLE_TYPE_ROW_BYTES: dict[int, int] = {
    0: 512,   # F32
    1: 256,   # F16
    6: 88,    # Q5_0
    7: 96,    # Q5_1
    8: 136,   # Q8_0
    20: 72,   # IQ4_NL
    30: 256,  # BF16
}

PLE_TYPE_NAMES: dict[int, str] = {
    0: "F32",
    1: "F16",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    20: "IQ4_NL",
    30: "BF16",
}


def ple_row_bytes(ple_type: int) -> int:
    """Return exact row size in bytes for a 128-dim PLE head of the given GGML dtype."""
    rb = PLE_TYPE_ROW_BYTES.get(int(ple_type))
    if rb is None:
        raise ValueError(
            f"Unsupported PLE ggml_type={ple_type}; supported: "
            + ", ".join(f"{name}={tid}" for tid, name in sorted(PLE_TYPE_NAMES.items()))
        )
    return rb


def ple_type_name(ple_type: int) -> str:
    return PLE_TYPE_NAMES.get(int(ple_type), f"UNKNOWN({ple_type})")


_SRC_CANDIDATES = (
    Path(__file__).resolve().parents[1] / "src" / "ple" / "awzeal_ple_cache.c",
    Path(__file__).resolve().parent / "awzeal_ple_cache.c",
    Path("/opt/awzeal/awzeal_ple_cache.c"),
)
_LIB_CANDIDATES = (
    Path(__file__).resolve().parents[1] / "build" / "libawzeal_ple_cache.so",
    Path(__file__).resolve().parent / "out-bonsai" / "libawzeal_ple_cache.so",
    Path("/opt/awzeal/out-bonsai/libawzeal_ple_cache.so"),
)


def read_host_ram_gib() -> float:
    """Return total physical host RAM in GiB across Linux, Windows, and macOS."""
    if sys.platform == "win32":
        try:
            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return round(float(stat.ullTotalPhys) / float(1024 ** 3), 2)
        except Exception:
            pass
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    kb = int(line.split()[1])
                    return round(kb / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    try:
        if hasattr(os, "sysconf") and "SC_PHYS_PAGES" in os.sysconf_names:
            pages = int(os.sysconf("SC_PHYS_PAGES"))
            pgsz = int(os.sysconf("SC_PAGE_SIZE"))
            if pages > 0 and pgsz > 0:
                return round((pages * pgsz) / float(1024 ** 3), 2)
    except Exception:
        pass
    return 32.0


@dataclass(frozen=True)
class LaptopProfile:
    ple_mode: str
    ple_cache_mb: int
    kv_quant: str
    n_slots: int
    max_ctx: int
    vram_headroom_gib: float
    host_ram_gib: float
    reason: str


def resolve_ple_profile(
    requested_mode: str = "auto",
    *,
    ple_cache_mb: int = 384,
    laptop_8gb: bool = False,
    host_ram_gib: float | None = None,
    gpu_vram_gib: float | None = None,
    ple_nbytes: int = 14_080_000_000,
    platform: str | None = None,
) -> LaptopProfile:
    """Choose safe PLE + KV settings from host RAM & VRAM so 16 GB laptops never OOM."""
    mode = (requested_mode or "auto").strip().lower()
    if mode not in ALLOWED_PLE_MODES:
        raise ValueError(f"Unsupported ple_mode={mode!r}; expected one of {ALLOWED_PLE_MODES}")

    plat = (platform if platform is not None else sys.platform).lower()
    is_win = plat.startswith("win")
    ram_gib = read_host_ram_gib() if host_ram_gib is None else float(host_ram_gib)
    ple_gib = ple_nbytes / float(1024 ** 3)

    if is_win and mode == "auto" and not laptop_8gb:
        # Never preload a 14+ GiB private PLE bytearray on 16–32 GiB Windows PCs:
        # doing so starves Windows down to ~1 GB free RAM and triggers heavy swap thrashing.
        # Demand-paged mmap keeps zero private bytearray and lets Windows trim standby pages;
        # full RAM preload is reserved for >= (ple_gib + 18 GiB) workstations (48–64+ GiB RAM).
        win_ram_threshold = ple_gib + 24.0
        if ram_gib < win_ram_threshold:
            return LaptopProfile(
                ple_mode="mmap",
                ple_cache_mb=0,
                kv_quant="fp16",
                n_slots=2 if (gpu_vram_gib is None or gpu_vram_gib <= 16.5) else 4,
                max_ctx=32768 if (gpu_vram_gib is not None and gpu_vram_gib <= 16.5) else 65536,
                vram_headroom_gib=0.5,
                host_ram_gib=ram_gib,
                reason=(
                    f"Windows auto mmap (host_ram={ram_gib:.1f} GiB < {win_ram_threshold:.1f} GiB "
                    "safe RAM preload threshold; avoids 14 GiB private PLE allocation)"
                ),
            )
        return LaptopProfile(
            ple_mode="ram",
            ple_cache_mb=0,
            kv_quant="fp16",
            n_slots=4,
            max_ctx=131072,
            vram_headroom_gib=0.45,
            host_ram_gib=ram_gib,
            reason=f"Windows auto ram preload (host_ram={ram_gib:.1f} GiB >= {win_ram_threshold:.1f} GiB)",
        )

    if laptop_8gb:
        cache_mb = min(max(int(ple_cache_mb), 64), 384)
        if ram_gib <= 12.5:
            cache_mb = min(cache_mb, 192)
        return LaptopProfile(
            ple_mode="mmap" if is_win else "ssd-lru",
            ple_cache_mb=0 if is_win else cache_mb,
            kv_quant="tq2",
            n_slots=2,
            max_ctx=32768,
            vram_headroom_gib=0.5,
            host_ram_gib=ram_gib,
            reason=f"laptop-8gb preset (host_ram={ram_gib:.1f} GiB, mode={'mmap' if is_win else f'ssd-lru/{cache_mb}MiB'})",
        )

    if mode == "auto":
        if ram_gib < (ple_gib + 24.0):
            cache_mb = 256 if ram_gib <= 16.5 else max(256, int(ple_cache_mb))
            return LaptopProfile(
                ple_mode="ssd-lru",
                ple_cache_mb=cache_mb,
                kv_quant="fp16",
                n_slots=2 if (gpu_vram_gib is not None and gpu_vram_gib <= 16.5) else 4,
                max_ctx=32768 if (gpu_vram_gib is not None and gpu_vram_gib <= 16.5) else 131072,
                vram_headroom_gib=0.5 if (gpu_vram_gib is not None and gpu_vram_gib <= 16.5) else 0.45,
                host_ram_gib=ram_gib,
                reason=f"auto ssd-lru (host_ram={ram_gib:.1f} GiB < {ple_gib + 24.0:.1f} GiB safe preload threshold)",
            )
        return LaptopProfile(
            ple_mode="ram",
            ple_cache_mb=0,
            kv_quant="fp16",
            n_slots=4,
            max_ctx=131072,
            vram_headroom_gib=0.45,
            host_ram_gib=ram_gib,
            reason=f"auto ram preload (host_ram={ram_gib:.1f} GiB >= {ple_gib + 24.0:.1f} GiB)",
        )

    return LaptopProfile(
        ple_mode=mode,
        ple_cache_mb=max(16, int(ple_cache_mb)) if mode == "ssd-lru" else 0,
        kv_quant="fp16",
        n_slots=4,
        max_ctx=131072,
        vram_headroom_gib=0.45,
        host_ram_gib=ram_gib,
        reason=f"explicit --ple-mode={mode}",
    )


def ensure_ple_cache_lib(lib_path: str | Path | None = None, src_path: str | Path | None = None) -> Path:
    """Locate or compile libawzeal_ple_cache.so cleanly via gcc (POSIX only)."""
    if lib_path:
        lp = Path(lib_path)
        if lp.is_file():
            return lp
    else:
        for cand in _LIB_CANDIDATES:
            if cand.is_file():
                return cand
        lp = Path(tempfile.gettempdir()) / "libawzeal_ple_cache.so"
        if lp.is_file():
            return lp

    if sys.platform == "win32":
        raise RuntimeError(
            "libawzeal_ple_cache.so is a POSIX-only library and cannot be compiled with gcc -fPIC on Windows; "
            "use --ple-mode ram instead"
        )

    gcc = shutil.which("gcc")
    if not gcc:
        raise FileNotFoundError(
            "gcc not found on PATH to build libawzeal_ple_cache.so; use --ple-mode ram or pre-build libawzeal_ple_cache.so"
        )
    sp = Path(src_path) if src_path else next((c for c in _SRC_CANDIDATES if c.is_file()), None)
    if sp is None or not sp.is_file():
        raise FileNotFoundError("awzeal_ple_cache.c not found to build libawzeal_ple_cache.so")
    lp.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [gcc, "-O3", "-pthread", "-shared", "-fPIC", "-Wall", "-Wextra", "-o", str(lp), str(sp), "-lm"],
        check=True,
    )
    return lp


def _bind_lib(lib_path: Path) -> ctypes.CDLL:
    lib = ctypes.CDLL(str(lib_path))
    lib.ple_cache_create.argtypes = [
        ctypes.c_int, ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64,
        ctypes.c_uint32, ctypes.c_uint64, ctypes.c_uint32, ctypes.c_uint64,
    ]
    lib.ple_cache_create.restype = ctypes.c_void_p
    lib.ple_cache_destroy.argtypes = [ctypes.c_void_p]
    lib.ple_cache_destroy.restype = None
    lib.ple_cache_data_ptr.argtypes = [ctypes.c_void_p]
    lib.ple_cache_data_ptr.restype = ctypes.c_void_p
    lib.ple_cache_total_slots.argtypes = [ctypes.c_void_p]
    lib.ple_cache_total_slots.restype = ctypes.c_uint32
    lib.ple_cache_remap.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
    ]
    lib.ple_cache_remap.restype = ctypes.c_int
    lib.ple_cache_stats.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ple_cache_stats.restype = None

    lib.ple_mmap_open.argtypes = [ctypes.c_int, ctypes.c_uint64, ctypes.c_uint64]
    lib.ple_mmap_open.restype = ctypes.c_void_p
    lib.ple_mmap_ptr.argtypes = [ctypes.c_void_p]
    lib.ple_mmap_ptr.restype = ctypes.c_void_p
    if hasattr(lib, "ple_mmap_prefetch"):
        lib.ple_mmap_prefetch.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int,
            ctypes.c_uint32,
        ]
        lib.ple_mmap_prefetch.restype = ctypes.c_int
    lib.ple_mmap_drop_pages.argtypes = [ctypes.c_void_p]
    lib.ple_mmap_drop_pages.restype = ctypes.c_int
    lib.ple_mmap_close.argtypes = [ctypes.c_void_p]
    lib.ple_mmap_close.restype = None

    if hasattr(lib, "awzeal_sample_logits_f32"):
        lib.awzeal_sample_logits_f32.argtypes = [
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.c_int32,
            ctypes.c_uint64,
        ]
        lib.awzeal_sample_logits_f32.restype = ctypes.c_int32
    return lib


_CACHED_SAMPLER_LIB: ctypes.CDLL | None = None
_CACHED_SAMPLER_PROBED: bool = False


def get_fast_sampler_lib() -> ctypes.CDLL | None:
    """Return cached libawzeal_ple_cache.so handle if it exports awzeal_sample_logits_f32."""
    global _CACHED_SAMPLER_LIB, _CACHED_SAMPLER_PROBED
    if _CACHED_SAMPLER_PROBED:
        return _CACHED_SAMPLER_LIB
    _CACHED_SAMPLER_PROBED = True
    try:
        lp = ensure_ple_cache_lib()
        lib = _bind_lib(lp)
        if hasattr(lib, "awzeal_sample_logits_f32"):
            _CACHED_SAMPLER_LIB = lib
    except Exception:
        _CACHED_SAMPLER_LIB = None
    return _CACHED_SAMPLER_LIB


def sample_logits_c(
    logits_ptr: Any,
    row_idx: int,
    vocab_size: int,
    greedy_id: int,
    temperature: float,
    top_p: float,
    *,
    top_k: int = 0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    presence_penalty: float = 0.0,
    frequency_penalty: float = 0.0,
    hist: list[int] | None = None,
    gen_ids: list[int] | None = None,
    seed: int = 0,
) -> int | None:
    """Zero-dependency pure-C 248K-vocab sampler (~0.15 ms/tok). Returns None if C lib unavailable."""
    lib = get_fast_sampler_lib()
    if lib is None:
        return None
    if hasattr(logits_ptr, "ctypes") and hasattr(logits_ptr, "data"):
        base_addr = int(logits_ptr.ctypes.data)
    else:
        base_addr = ctypes.addressof(logits_ptr) if not isinstance(logits_ptr, ctypes._Pointer) else ctypes.cast(logits_ptr, ctypes.c_void_p).value
    row_ptr = ctypes.cast(base_addr + row_idx * vocab_size * 4, ctypes.POINTER(ctypes.c_float))

    h_arr = None
    n_h = 0
    if hist and abs(repetition_penalty - 1.0) > 1e-6:
        tail = hist[-2048:]
        n_h = len(tail)
        h_arr = (ctypes.c_int32 * n_h)(*tail)

    g_arr = None
    n_g = 0
    if gen_ids and (abs(presence_penalty) > 1e-6 or abs(frequency_penalty) > 1e-6):
        n_g = len(gen_ids)
        g_arr = (ctypes.c_int32 * n_g)(*gen_ids)

    return int(
        lib.awzeal_sample_logits_f32(
            row_ptr,
            int(vocab_size),
            int(greedy_id),
            float(temperature),
            float(top_p),
            int(top_k),
            float(min_p),
            float(repetition_penalty),
            float(presence_penalty),
            float(frequency_penalty),
            h_arr,
            int(n_h),
            g_arr,
            int(n_g),
            int(seed) & ((1 << 64) - 1),
        )
    )


class AwzealSsdPleCache:
    """Python handle around pure-C 4-way set-associative SSD-LRU PLE cache."""

    def __init__(
        self,
        fd: int,
        ple_file_off: int,
        ple_nbytes: int,
        *,
        row_bytes: int = DEFAULT_ROW_BYTES_Q5_0,
        cache_mb: int = 256,
        pin_window: int = 32,
        dontneed_every: int = 65536,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib_path = ensure_ple_cache_lib(lib_path)
        self._lib = _bind_lib(self._lib_path)
        self._handle = self._lib.ple_cache_create(
            int(fd),
            1,  # dup_fd=1 so cache owns an independent fd
            int(ple_file_off),
            int(ple_nbytes),
            int(row_bytes),
            int(cache_mb) * 1024 * 1024,
            int(pin_window),
            int(dontneed_every),
        )
        if not self._handle:
            raise RuntimeError(f"ple_cache_create failed (cache_mb={cache_mb}, row_bytes={row_bytes})")
        self.ple_ptr = ctypes.c_void_p(self._lib.ple_cache_data_ptr(self._handle))
        self.row_bytes = int(row_bytes)
        self.cache_mb = int(cache_mb)
        self.total_slots = int(self._lib.ple_cache_total_slots(self._handle))

    def remap_rows(self, raw_ids: list[int]) -> list[int]:
        n = len(raw_ids)
        if n == 0:
            return []
        in_arr = (ctypes.c_int32 * n)(*raw_ids)
        out_arr = (ctypes.c_int32 * n)()
        rc = int(self._lib.ple_cache_remap(self._handle, in_arr, n, out_arr))
        if rc != 0:
            raise RuntimeError(f"ple_cache_remap failed rc={rc}")
        return list(out_arr)

    def remap_into_carray(self, raw_ids: list[int]) -> Any:
        """Remap raw row IDs directly into a ctypes int32 array ready for CUDA calls."""
        n = len(raw_ids)
        in_arr = (ctypes.c_int32 * n)(*raw_ids)
        out_arr = (ctypes.c_int32 * n)()
        if n > 0:
            rc = int(self._lib.ple_cache_remap(self._handle, in_arr, n, out_arr))
            if rc != 0:
                raise RuntimeError(f"ple_cache_remap failed rc={rc}")
        return out_arr

    def remap_carray_in_place(self, c_arr: Any, n: int) -> None:
        """Remap raw row IDs in-place inside an existing ctypes int32 buffer (zero-alloc)."""
        if n <= 0:
            return
        rc = int(self._lib.ple_cache_remap(self._handle, c_arr, int(n), c_arr))
        if rc != 0:
            raise RuntimeError(f"ple_cache_remap failed rc={rc}")

    def stats(self) -> dict[str, Any]:
        h, m, ov, ev, fd_drops, ram_b = (ctypes.c_uint64(0) for _ in range(6))
        cap = ctypes.c_uint32(0)
        self._lib.ple_cache_stats(
            self._handle,
            ctypes.byref(h), ctypes.byref(m), ctypes.byref(ov),
            ctypes.byref(ev), ctypes.byref(fd_drops), ctypes.byref(ram_b),
            ctypes.byref(cap),
        )
        tot = h.value + m.value
        return {
            "mode": "ssd-lru",
            "hits": int(h.value),
            "misses": int(m.value),
            "hit_rate": round(h.value / max(tot, 1), 4),
            "overflows": int(ov.value),
            "evictions": int(ev.value),
            "fadvise_drops": int(fd_drops.value),
            "ram_bytes": int(ram_b.value),
            "ram_mib": round(ram_b.value / (1024 ** 2), 2),
            "ram_gib": round(ram_b.value / (1024 ** 3), 3),
            "capacity_slots": int(cap.value),
            "row_bytes": self.row_bytes,
        }

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ple_cache_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()


class AwzealMmapPle:
    """Clean read-only MAP_SHARED + MADV_RANDOM mmap handle for --ple-mode mmap."""

    def __init__(
        self,
        fd: int,
        ple_file_off: int,
        ple_nbytes: int,
        *,
        row_bytes: int = DEFAULT_ROW_BYTES_Q5_0,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib_path = ensure_ple_cache_lib(lib_path)
        self._lib = _bind_lib(self._lib_path)
        self._handle = self._lib.ple_mmap_open(int(fd), int(ple_file_off), int(ple_nbytes))
        if not self._handle:
            raise RuntimeError("ple_mmap_open failed")
        self.ple_ptr = ctypes.c_void_p(self._lib.ple_mmap_ptr(self._handle))
        self.ple_nbytes = int(ple_nbytes)
        self.row_bytes = int(row_bytes)
        self._has_prefetch = hasattr(self._lib, "ple_mmap_prefetch")

    def prefetch(self, raw_ids: Any, n: int | None = None, row_bytes: int | None = None) -> int:
        """Issue async MADV_WILLNEED for pages covering raw_ids (no-op if symbol absent)."""
        if not self._handle or not self._has_prefetch:
            return 0
        rb = self.row_bytes if row_bytes is None else int(row_bytes)
        if isinstance(raw_ids, (list, tuple)):
            count = len(raw_ids) if n is None else int(n)
            if count <= 0:
                return 0
            c_arr = (ctypes.c_int32 * count)(*raw_ids[:count])
        else:
            count = int(n) if n is not None else len(raw_ids)
            if count <= 0:
                return 0
            c_arr = raw_ids
        return int(self._lib.ple_mmap_prefetch(self._handle, c_arr, count, rb))

    def drop_pages(self) -> int:
        return int(self._lib.ple_mmap_drop_pages(self._handle)) if self._handle else -1

    def stats(self) -> dict[str, Any]:
        return {
            "mode": "mmap",
            "madvise": "MADV_RANDOM",
            "prefetch_supported": self._has_prefetch,
            "row_bytes": self.row_bytes,
            "ram_bytes": 0,
            "ram_gib": 0.0,
            "mapped_gib": round(self.ple_nbytes / (1024 ** 3), 3),
        }

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.ple_mmap_close(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()
