"""awzeal_block_qat — NVMe-backed Block-Coordinate QAT + Multi-Turn GKD for Single-GPU / Unified-Memory Hardware.

Enables full 256-expert 35B KL Ternary QAT + fast `awzeal-d` multi-turn reverse-KL GKD
with $0 cloud spend on owned local silicon (e.g. DGX Spark GB10 121.7 GiB unified memory
or RTX 5090 32 GiB):

  1. **Zero-spike streaming load (`load_model_block_qat_streaming`):**
     Materializes only the non-expert trunk (~7 GiB BF16) onto GPU; streams each routed
     MoE expert tensor one at a time from local HF safetensors, computes its initial
     Hadamard-512 group-128 scale and exact 2-bit packed ternary trits (4 trits/byte =
     0.1875 GiB/layer -> ~7.5 GiB for all 40 layers!), and frees the BF16 buffer.
  2. **Exact NVMe-streamed frozen BF16 teacher (0 GiB resident RAM):**
     Original untouched HF safetensors shards serve as the undrifting BF16 teacher,
     streamed one layer (~1.5 GiB transient) at a time during teacher forward.
  3. **Block-coordinate rotation (`plan_layer_blocks`, `BlockQatManager`):**
     Activates `B` layers at a time in BF16 (`B=8` on 121 GiB GB10 -> ~57 GiB peak;
     `B=1..2` on 32 GiB RTX 5090 -> ~20-24 GiB peak) with per-block `AdamW8bit` state
     persisted to NVMe between cycles, while all other layers run exact Hadamard-512
     PTQ1_0 forward via on-the-fly 2-bit trit unpacking (exact activation grads flow
     through frozen quantized layers under gradient checkpointing).
  4. **Seamless resume (`block_qat_state.json`):**
     Persists shadow weights, packed trits, scales, optimizer state, and step index after
     every block so long runs resume cleanly across quiet windows.
"""
from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import numpy as np
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import torch
    from torch import nn
    from torch.nn.utils import parametrize
except ImportError:  # pragma: no cover
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    parametrize = None  # type: ignore[assignment]


_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)(?:\.|$)")
_CPU_PIN_TOKENS = ("ple_embedding", "visual", "vision_tower", "mtp")


def _require_torch(what: str) -> None:
    if torch is None or nn is None or parametrize is None:
        raise ImportError(f"PyTorch is required for {what}")


def _require_numpy(what: str) -> None:
    if np is None:
        raise ImportError(f"NumPy is required for {what}")


def extract_layer_id(module_or_param_name: str) -> int:
    """Return integer transformer layer index from a dotted module/parameter name, or -1."""
    m = _LAYER_RE.search(str(module_or_param_name or ""))
    if m:
        return int(m.group(1))
    digits = [int(tok) for tok in str(module_or_param_name or "").split(".") if tok.isdigit()]
    return digits[0] if digits else -1


def is_routed_moe_expert_key(param_name: str) -> bool:
    """True for text routed MoE expert weight tensors (excludes shared experts, routers, visual, mtp)."""
    s = str(param_name or "")
    parts = set(s.split("."))
    if parts & {"mtp", "visual", "vision_tower"}:
        return False
    if "experts" not in s or "shared" in s or "parametrizations" in s:
        return False
    return any(tok in s for tok in ("gate_up", "gate_proj", "up_proj", "down_proj", "w1", "w2", "w3"))


def is_cpu_pinned_key(param_name: str) -> bool:
    parts = set(str(param_name or "").split("."))
    return any(tok in parts for tok in _CPU_PIN_TOKENS)


def is_ple_buffer_key(buf_name: str) -> bool:
    """PLE hash/offset buffers must reside on GPU alongside input_ids even while ngram_embedding sits on CPU."""
    parts = set(str(buf_name or "").split("."))
    return "ple_embedding" in parts


def drop_file_page_cache(path: Path | str, *, flush_dirty: bool = False) -> bool:
    """Evict a cold checkpoint/shard file from the Linux cgroup page cache.

    On unified-memory systems inside a cgroup memory cap (e.g. 100-108 GiB on DGX Spark),
    accumulating tens of GiB of cold shadow/optimizer/export files in page cache evicts the
    hot 38.15 GiB file-backed PLE mmap and triggers 5-15x NVMe page-fault thrashing.
    Calling `fdatasync` before `POSIX_FADV_DONTNEED` guarantees dirty pages become clean
    and are immediately reclaimed by the kernel.
    """
    if not hasattr(os, "posix_fadvise") or not hasattr(os, "POSIX_FADV_DONTNEED"):
        return False
    p = Path(path)
    if not p.is_file():
        return False
    try:
        fd = os.open(str(p), os.O_RDONLY)
        try:
            if flush_dirty and hasattr(os, "fdatasync"):
                try:
                    os.fdatasync(fd)
                except OSError:
                    pass
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            return True
        finally:
            os.close(fd)
    except OSError:
        return False


def advise_mmap_random(tensor: Any) -> bool:
    """Advise Linux kernel `MADV_RANDOM` on a file-backed mmap tensor to avoid 128 KB readahead waste."""
    try:
        import ctypes

        addr = int(tensor.data_ptr())
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if addr <= 0 or nbytes <= 0:
            return False
        libc = ctypes.CDLL(None)
        libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
        libc.madvise.restype = ctypes.c_int
        # MADV_RANDOM == 1 on Linux (both x86_64 and aarch64)
        return libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes), ctypes.c_int(1)) == 0
    except (OSError, AttributeError, ValueError, TypeError):
        return False


def process_rss_gib() -> float:
    """Return current process resident set size (GiB) from `/proc/self/statm`, or 0.0."""
    try:
        parts = Path("/proc/self/statm").read_text(encoding="utf-8").split()
        if len(parts) >= 2:
            pages = int(parts[1])
            page_sz = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096
            return (pages * int(page_sz)) / float(1024**3)
    except (OSError, ValueError):
        pass
    return 0.0


def cgroup_memory_gib() -> float:
    """Return current cgroup v2 memory usage (GiB) from `/sys/fs/cgroup/memory.current`, or 0.0."""
    for p in ("/sys/fs/cgroup/memory.current", "/sys/fs/cgroup/memory/memory.usage_in_bytes"):
        try:
            raw = Path(p).read_text(encoding="utf-8").strip()
            if raw.isdigit():
                return int(raw) / float(1024**3)
        except (OSError, ValueError):
            continue
    return 0.0


def malloc_trim_best_effort() -> bool:
    """Return freed glibc heap arenas to the Linux OS after large block checkpoints."""
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6")
        libc.malloc_trim.argtypes = [ctypes.c_size_t]
        libc.malloc_trim.restype = ctypes.c_int
        return int(libc.malloc_trim(0)) >= 0
    except (OSError, AttributeError, ValueError, TypeError):
        return False


# =========================== Bit-Exact 2-Bit Trit Packing (4 trits / uint8) ===========================


def pack_trits_2bit_np(trits: np.ndarray) -> np.ndarray:
    """Pack int8 trits in {-1, 0, +1} along last dim (divisible by 4) into uint8 (4 trits/byte)."""
    _require_numpy("pack_trits_2bit_np")
    arr = np.asarray(trits, dtype=np.int8)
    if arr.ndim < 1 or (arr.shape[-1] % 4) != 0:
        raise ValueError(f"Last dimension must be divisible by 4, got shape {arr.shape}")
    u = (np.clip(arr, -1, 1) + 1).astype(np.uint8)
    grouped = u.reshape(*arr.shape[:-1], arr.shape[-1] // 4, 4)
    packed = (
        grouped[..., 0]
        | (grouped[..., 1] << np.uint8(2))
        | (grouped[..., 2] << np.uint8(4))
        | (grouped[..., 3] << np.uint8(6))
    )
    return np.ascontiguousarray(packed, dtype=np.uint8)


def unpack_trits_2bit_np(packed: np.ndarray, orig_shape: Sequence[int]) -> np.ndarray:
    """Unpack uint8 (4 trits/byte) back into exact int8 trits in {-1, 0, +1}."""
    _require_numpy("unpack_trits_2bit_np")
    shape = tuple(int(d) for d in orig_shape)
    p = np.asarray(packed, dtype=np.uint8)
    out = np.empty((*p.shape, 4), dtype=np.int8)
    out[..., 0] = (p & np.uint8(0x03)).astype(np.int8) - 1
    out[..., 1] = ((p >> np.uint8(2)) & np.uint8(0x03)).astype(np.int8) - 1
    out[..., 2] = ((p >> np.uint8(4)) & np.uint8(0x03)).astype(np.int8) - 1
    out[..., 3] = ((p >> np.uint8(6)) & np.uint8(0x03)).astype(np.int8) - 1
    return out.reshape(shape)


def pack_trits_2bit_torch(trits: torch.Tensor) -> torch.Tensor:
    """Vectorized GPU/CPU packing of trits in {-1, 0, +1} into uint8 (4 trits/byte)."""
    _require_torch("pack_trits_2bit_torch")
    if trits.ndim < 1 or (trits.shape[-1] % 4) != 0:
        raise ValueError(f"Last dimension must be divisible by 4, got shape {tuple(trits.shape)}")
    u = (trits.clamp(-1, 1).to(torch.int8) + 1).to(torch.uint8)
    g = u.reshape(*trits.shape[:-1], trits.shape[-1] // 4, 4)
    packed = g[..., 0] | (g[..., 1] << 2) | (g[..., 2] << 4) | (g[..., 3] << 6)
    return packed.contiguous()


def unpack_trits_2bit_torch(
    packed: torch.Tensor,
    orig_shape: Sequence[int],
    *,
    dtype: Any = None,
) -> torch.Tensor:
    """Vectorized GPU/CPU unpacking of uint8 (4 trits/byte) to {-1, 0, +1} tensor."""
    _require_torch("unpack_trits_2bit_torch")
    out_dtype = torch.bfloat16 if dtype is None else dtype
    p = packed.to(torch.uint8)
    t0 = (p & 0x03).to(torch.int8) - 1
    t1 = ((p >> 2) & 0x03).to(torch.int8) - 1
    t2 = ((p >> 4) & 0x03).to(torch.int8) - 1
    t3 = ((p >> 6) & 0x03).to(torch.int8) - 1
    stacked = torch.stack((t0, t1, t2, t3), dim=-1)
    return stacked.reshape(tuple(int(d) for d in orig_shape)).to(out_dtype)


# =========================== Block Schedule & Memory Estimator ===========================


@dataclass(frozen=True)
class BlockWindow:
    cycle: int
    block_idx: int
    layer_ids: tuple[int, ...]
    steps: int


def plan_layer_blocks(
    layer_ids: Sequence[int],
    *,
    block_size: int,
    total_steps: int,
    steps_per_block: int = 0,
) -> list[BlockWindow]:
    """Partition `layer_ids` into contiguous blocks and plan a balanced round-robin schedule.

    Guarantees `sum(w.steps for w in windows) == total_steps` (when `total_steps > 0` and
    `layer_ids` is non-empty) and covers every layer evenly across cycles.
    """
    uniq = sorted({int(x) for x in layer_ids})
    if not uniq or total_steps <= 0:
        return []
    bs = max(1, min(int(block_size), len(uniq)))
    blocks = [tuple(uniq[i : i + bs]) for i in range(0, len(uniq), bs)]
    n_blocks = len(blocks)

    if steps_per_block <= 0:
        # Target 2 full cycles across all blocks when total_steps allows, else 1 full sweep
        target_cycles = 2 if total_steps >= n_blocks * 4 else 1
        spb = max(1, total_steps // (n_blocks * target_cycles))
    else:
        spb = max(1, int(steps_per_block))

    windows: list[BlockWindow] = []
    remaining = int(total_steps)
    cycle = 0
    while remaining > 0:
        for b_idx, lids in enumerate(blocks):
            if remaining <= 0:
                break
            take = min(spb, remaining)
            windows.append(BlockWindow(cycle=cycle, block_idx=b_idx, layer_ids=lids, steps=take))
            remaining -= take
        cycle += 1
    return windows


def recommend_block_size(
    avail_mem_gib: float,
    *,
    n_layers: int = 40,
    expert_bf16_gib_per_layer: float = 1.50,
    dense_bf16_gib: float = 7.5,
    activations_gib: float = 5.0,
    safety_headroom_gib: float = 18.0,
) -> int:
    """Choose the largest safe `block_size` fitting inside `avail_mem_gib`."""
    packed_all_gib = n_layers * (expert_bf16_gib_per_layer / 8.0) + 1.0  # 2-bit trits + fp32 scales
    teacher_stream_gib = expert_bf16_gib_per_layer
    fixed_gib = dense_bf16_gib + packed_all_gib + activations_gib + teacher_stream_gib + safety_headroom_gib
    # Each active layer needs BF16 shadow (1x) + BF16 grad (1x) + AdamW8bit (1x) = 3x expert_bf16_gib_per_layer
    per_active_gib = 3.0 * expert_bf16_gib_per_layer
    budget_for_active = max(0.0, float(avail_mem_gib) - fixed_gib)
    k = math.floor(budget_for_active / max(per_active_gib, 1e-6))
    return max(1, min(n_layers, k))


def estimate_block_qat_memory_gib(
    *,
    n_layers: int = 40,
    block_size: int = 8,
    expert_bf16_gib_per_layer: float = 1.50,
    dense_bf16_gib: float = 7.5,
    activations_gib: float = 5.0,
) -> dict[str, float]:
    """Return a transparent breakdown of peak memory (GiB) for block-coordinate QAT."""
    bs = max(1, min(int(block_size), int(n_layers)))
    packed_trits_gib = n_layers * (expert_bf16_gib_per_layer / 8.0)
    scales_gib = n_layers * (expert_bf16_gib_per_layer / 64.0)
    active_weights_gib = bs * expert_bf16_gib_per_layer
    active_grads_gib = bs * expert_bf16_gib_per_layer
    active_opt_gib = bs * expert_bf16_gib_per_layer  # AdamW8bit: ~2 B/param (same as BF16)
    teacher_transient_gib = expert_bf16_gib_per_layer
    peak_total = (
        dense_bf16_gib
        + packed_trits_gib
        + scales_gib
        + active_weights_gib
        + active_grads_gib
        + active_opt_gib
        + activations_gib
        + teacher_transient_gib
    )
    return {
        "dense_bf16_gib": round(dense_bf16_gib, 2),
        "packed_trits_gib": round(packed_trits_gib, 2),
        "scales_gib": round(scales_gib, 2),
        "active_weights_gib": round(active_weights_gib, 2),
        "active_grads_gib": round(active_grads_gib, 2),
        "active_opt_gib": round(active_opt_gib, 2),
        "activations_gib": round(activations_gib, 2),
        "teacher_transient_gib": round(teacher_transient_gib, 2),
        "peak_total_gib": round(peak_total, 2),
    }


# =========================== Safetensors Index & NVMe Shadow Store ===========================


class SafetensorsIndex:
    """Lightweight read-only index over local HF safetensors shards (zero permanent RAM)."""

    def __init__(self, model_dir: Path, weight_map: Mapping[str, str]):
        self.model_dir = Path(model_dir)
        self.weight_map: dict[str, str] = {str(k): str(v) for k, v in weight_map.items()}

    @classmethod
    def from_model_dir(cls, model_dir: Path | str) -> SafetensorsIndex:
        root = Path(model_dir)
        idx_file = root / "model.safetensors.index.json"
        if idx_file.is_file():
            doc = json.loads(idx_file.read_text(encoding="utf-8"))
            wmap = doc.get("weight_map") or {}
            if not isinstance(wmap, dict) or not wmap:
                raise RuntimeError(f"Empty weight_map in {idx_file}")
            return cls(root, wmap)
        single = root / "model.safetensors"
        if single.is_file():
            from safetensors import safe_open

            with safe_open(str(single), framework="pt", device="cpu") as sf:
                keys = list(sf.keys())
            return cls(root, {k: "model.safetensors" for k in keys})
        shards = sorted(root.glob("*.safetensors"))
        if shards:
            from safetensors import safe_open

            wmap_scan: dict[str, str] = {}
            for sh in shards:
                with safe_open(str(sh), framework="pt", device="cpu") as sf:
                    for k in list(sf.keys()):
                        wmap_scan[k] = sh.name
            if wmap_scan:
                return cls(root, wmap_scan)
        raise FileNotFoundError(f"No safetensors index or shards found in {root}")

    def keys(self) -> list[str]:
        return list(self.weight_map.keys())

    @property
    def shards(self) -> dict[str, Path]:
        return {name: self.model_dir / name for name in sorted(set(self.weight_map.values()))}

    def shard_path(self, key: str) -> Path:
        if key not in self.weight_map:
            raise KeyError(f"Tensor key not in safetensors index: {key}")
        return self.model_dir / self.weight_map[key]

    def resolve_key(self, param_name: str) -> str | None:
        if param_name in self.weight_map:
            return param_name
        # Handle optional model.language_model.* vs model.* prefix differences
        alt_candidates = [
            f"model.{param_name}" if not param_name.startswith("model.") else param_name[6:],
            f"model.language_model.{param_name}" if not param_name.startswith("model.") else "",
            param_name.replace("model.language_model.", "model.", 1),
            param_name.replace("model.", "model.language_model.", 1),
        ]
        for cand in alt_candidates:
            if cand and cand in self.weight_map:
                return cand
        return None

    def resolve_sharded_keys(self, param_name: str) -> list[str]:
        """Resolve HF sharded tensor keys (`<prefix>.shard_0.<leaf> .. shard_{N-1}.<leaf>`)
        in strict numeric order when a checkpoint stores split PLE/embedding tables."""
        s = str(param_name or "")
        if "." not in s:
            return []
        prefix, leaf = s.rsplit(".", 1)
        cand_prefixes = [prefix]
        if not prefix.startswith("model."):
            cand_prefixes.append(f"model.{prefix}")
            cand_prefixes.append(f"model.language_model.{prefix}")
        else:
            cand_prefixes.append(prefix[6:])
            cand_prefixes.append(prefix.replace("model.language_model.", "model.", 1))
            cand_prefixes.append(prefix.replace("model.", "model.language_model.", 1))

        seen_prefixes: set[str] = set()
        for cp in cand_prefixes:
            if not cp or cp in seen_prefixes:
                continue
            seen_prefixes.add(cp)
            pat = re.compile(rf"^{re.escape(cp)}\.shard_(\d+)\.{re.escape(leaf)}$")
            matches: list[tuple[int, str]] = []
            for k in self.weight_map:
                m = pat.match(k)
                if m:
                    matches.append((int(m.group(1)), k))
            if matches:
                matches.sort(key=lambda pair: pair[0])
                indices = [idx for idx, _ in matches]
                if indices != list(range(len(indices))):
                    raise RuntimeError(
                        f"Non-contiguous shard indices for {param_name}: "
                        f"got {indices[:5]}..{indices[-3:]} (len={len(indices)})"
                    )
                return [k for _, k in matches]
        return []

    def load_tensor(self, key: str, *, device: str = "cpu", dtype: Any = None) -> torch.Tensor:
        _require_torch("SafetensorsIndex.load_tensor")
        from safetensors import safe_open

        path = self.shard_path(key)
        dev_str = str(device or "cpu")
        if dev_str != "cpu":
            try:
                with safe_open(str(path), framework="pt", device=dev_str) as sf:
                    t = sf.get_tensor(key)
                if dtype is not None and t.dtype != dtype:
                    t = t.to(dtype=dtype)
                return t
            except (RuntimeError, ValueError, TypeError):
                pass
        with safe_open(str(path), framework="pt", device="cpu") as sf:
            t = sf.get_tensor(key)
        if dtype is not None and t.dtype != dtype:
            t = t.to(dtype=dtype)
        if dev_str != "cpu":
            t = t.to(device=dev_str, non_blocking=False)
        return t


class NvmeShadowStore:
    """NVMe persistence for updated BF16 shadow weights, packed trits, scales & optimizer state.

    Untouched layers read directly from the read-only HF `SafetensorsIndex` (zero 60 GiB
    upfront duplication!). Only modified layers write to `work_dir/block_qat/shadow_bf16/`.
    """

    def __init__(self, work_dir: Path | str, sf_index: SafetensorsIndex):
        self.root = Path(work_dir) / "block_qat"
        self.shadow_dir = self.root / "shadow_bf16"
        self.trits_dir = self.root / "packed_trits"
        self.opt_dir = self.root / "opt_state"
        self.mmap_dir = self.root / "mmap_tensors"
        self.state_file = self.root / "block_qat_state.json"
        self.sf_index = sf_index
        for d in (self.shadow_dir, self.trits_dir, self.opt_dir, self.mmap_dir):
            d.mkdir(parents=True, exist_ok=True)

    def mmap_path(self, key: str) -> Path:
        shared = self.sf_index.model_dir / ".awzeal_mmap_cache"
        try:
            shared.mkdir(parents=True, exist_ok=True)
            return shared / f"{self._safe_stem(key)}.raw"
        except OSError:
            return self.mmap_dir / f"{self._safe_stem(key)}.raw"

    def find_reusable_mmap(
        self,
        key: str,
        want_meta: Mapping[str, Any],
        expected_bytes: int,
    ) -> Path | None:
        """Locate an already-built immutable mmap tensor in shared model cache, local work dir,
        or sibling run dirs (e.g. from a prior smoke-inspect run) to avoid 18m rebuilds."""
        fname = f"{self._safe_stem(key)}.raw"
        candidates: list[Path] = [
            self.sf_index.model_dir / ".awzeal_mmap_cache" / fname,
            self.mmap_dir / fname,
        ]
        runs_parent = self.root.parent.parent
        if runs_parent.is_dir():
            for sib in sorted(runs_parent.iterdir()):
                cand = sib / "block_qat" / "mmap_tensors" / fname
                if cand not in candidates:
                    candidates.append(cand)
        for cand in candidates:
            mpath = cand.with_suffix(".meta.json")
            if not (cand.is_file() and mpath.is_file()):
                continue
            try:
                if cand.stat().st_size != expected_bytes:
                    continue
                cur_meta = json.loads(mpath.read_text(encoding="utf-8"))
                if cur_meta == dict(want_meta):
                    return cand
            except (OSError, ValueError):
                continue
        return None

    def materialize_sharded_mmap_tensor(
        self,
        key: str,
        shard_keys: Sequence[str],
        expected_shape: Sequence[int],
        *,
        dtype: Any = None,
    ) -> torch.Tensor:
        """Stream-concatenate sharded (or single huge) CPU-pinned tensors into a clean
        NVMe file-backed `torch.from_file` mapping (~0 GiB non-reclaimable anonymous RAM)."""
        _require_torch("NvmeShadowStore.materialize_sharded_mmap_tensor")
        if not shard_keys:
            raise ValueError(f"No shard_keys provided for {key}")
        target_dtype = torch.bfloat16 if dtype is None else dtype
        shape = tuple(int(d) for d in expected_shape)
        elem_bytes = int(torch.empty((), dtype=target_dtype).element_size())
        numel = 1
        for d in shape:
            numel *= d
        expected_bytes = numel * elem_bytes

        raw_path = self.mmap_path(key)
        meta_path = raw_path.with_suffix(".meta.json")
        want_meta = {
            "key": str(key),
            "shape": list(shape),
            "dtype": str(target_dtype),
            "shard_count": len(shard_keys),
            "first_shard": str(shard_keys[0]),
            "last_shard": str(shard_keys[-1]),
            "expected_bytes": expected_bytes,
        }
        existing = self.find_reusable_mmap(key, want_meta, expected_bytes)
        if existing is not None:
            if existing != raw_path and not raw_path.exists():
                try:
                    os.link(str(existing), str(raw_path))
                    tmp_m = meta_path.with_suffix(".meta.json.tmp")
                    tmp_m.write_text(json.dumps(want_meta, indent=2), encoding="utf-8")
                    os.replace(str(tmp_m), str(meta_path))
                    existing = raw_path
                except OSError:
                    pass
            print(
                f"[BLOCK-QAT] Reusing NVMe mmap {existing} ({expected_bytes / 1024**3:.2f} GiB)",
                flush=True,
            )
            raw_path = existing
        else:
            tmp_raw = raw_path.with_suffix(".raw.tmp")
            written_bytes = 0
            written_rows = 0
            print(
                f"[BLOCK-QAT] Streaming {len(shard_keys)} shards into NVMe mmap "
                f"{raw_path.name} ({expected_bytes / 1024**3:.2f} GiB)...",
                flush=True,
            )
            with open(tmp_raw, "wb") as fh:
                for sh_key in shard_keys:
                    t = self.sf_index.load_tensor(sh_key, device="cpu", dtype=target_dtype).contiguous()
                    if t.ndim >= 1:
                        written_rows += int(t.shape[0])
                    u8 = t.reshape(-1).view(torch.uint8)
                    buf = memoryview(u8.numpy())
                    fh.write(buf)
                    written_bytes += len(buf)
                    del buf, u8, t
                fh.flush()
                os.fsync(fh.fileno())
            if written_bytes != expected_bytes:
                tmp_raw.unlink(missing_ok=True)
                raise RuntimeError(
                    f"Sharded mmap byte mismatch for {key}: wrote {written_bytes} bytes "
                    f"(rows={written_rows}), expected {expected_bytes} bytes for shape={shape}"
                )
            os.replace(str(tmp_raw), str(raw_path))
            tmp_meta = meta_path.with_suffix(".meta.json.tmp")
            tmp_meta.write_text(json.dumps(want_meta, indent=2), encoding="utf-8")
            os.replace(str(tmp_meta), str(meta_path))

        raw_u8 = torch.from_file(str(raw_path), shared=True, size=expected_bytes, dtype=torch.uint8)
        advise_mmap_random(raw_u8)
        return raw_u8.view(target_dtype).view(*shape)

    @staticmethod
    def _safe_stem(key: str) -> str:
        clean = re.sub(r"[^A-Za-z0-9._-]+", "_", str(key))
        digest = hashlib.sha256(str(key).encode("utf-8")).hexdigest()[:10]
        return f"{clean[:90]}_{digest}"

    def shadow_path(self, key: str) -> Path:
        return self.shadow_dir / f"{self._safe_stem(key)}.pt"

    def trits_path(self, key: str) -> Path:
        return self.trits_dir / f"{self._safe_stem(key)}.pt"

    def opt_path(self, block_idx: int) -> Path:
        return self.opt_dir / f"block_{int(block_idx):02d}.pt"

    def has_shadow(self, key: str) -> bool:
        return self.shadow_path(key).is_file()

    def load_shadow(self, key: str, sf_key: str, *, device: str, dtype: Any) -> torch.Tensor:
        _require_torch("NvmeShadowStore.load_shadow")
        sp = self.shadow_path(key)
        if sp.is_file():
            t = torch.load(str(sp), map_location="cpu", weights_only=True)
            drop_file_page_cache(sp, flush_dirty=False)
            if dtype is not None and t.dtype != dtype:
                t = t.to(dtype=dtype)
            return t.to(device=device)
        out = self.sf_index.load_tensor(sf_key, device=device, dtype=dtype)
        try:
            drop_file_page_cache(self.sf_index.shard_path(sf_key), flush_dirty=False)
        except KeyError:
            pass
        return out

    def save_shadow(self, key: str, tensor: torch.Tensor) -> Path:
        _require_torch("NvmeShadowStore.save_shadow")
        dst = self.shadow_path(key)
        tmp = dst.with_suffix(".pt.tmp")
        cpu_t = tensor.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        torch.save(cpu_t, str(tmp))
        del cpu_t
        os.replace(str(tmp), str(dst))
        drop_file_page_cache(dst, flush_dirty=True)
        return dst

    def save_packed_trits_and_scale(
        self,
        key: str,
        packed_trits: torch.Tensor,
        scale: torch.Tensor,
        orig_shape: Sequence[int],
    ) -> Path:
        _require_torch("NvmeShadowStore.save_packed_trits_and_scale")
        dst = self.trits_path(key)
        tmp = dst.with_suffix(".pt.tmp")
        payload = {
            "packed_trits": packed_trits.detach().to(device="cpu", dtype=torch.uint8).contiguous(),
            "scale": scale.detach().to(device="cpu", dtype=torch.float32).contiguous(),
            "orig_shape": [int(d) for d in orig_shape],
        }
        torch.save(payload, str(tmp))
        del payload
        os.replace(str(tmp), str(dst))
        drop_file_page_cache(dst, flush_dirty=True)
        return dst

    def load_packed_trits_and_scale(self, key: str, *, device: str) -> dict[str, Any] | None:
        _require_torch("NvmeShadowStore.load_packed_trits_and_scale")
        p = self.trits_path(key)
        if not p.is_file():
            return None
        doc = torch.load(str(p), map_location="cpu", weights_only=True)
        drop_file_page_cache(p, flush_dirty=False)
        return {
            "packed_trits": doc["packed_trits"].to(device=device),
            "scale": doc["scale"].to(device=device, dtype=torch.float32),
            "orig_shape": tuple(int(d) for d in doc["orig_shape"]),
        }

    def load_teacher(self, sf_key: str, *, device: str, dtype: Any) -> torch.Tensor:
        return self.sf_index.load_tensor(sf_key, device=device, dtype=dtype)

    def save_opt_state(self, block_idx: int, state_dict: dict[str, Any]) -> Path:
        _require_torch("NvmeShadowStore.save_opt_state")
        dst = self.opt_path(block_idx)
        tmp = dst.with_suffix(".pt.tmp")
        torch.save(state_dict, str(tmp))
        os.replace(str(tmp), str(dst))
        drop_file_page_cache(dst, flush_dirty=True)
        return dst

    def load_opt_state(self, block_idx: int) -> dict[str, Any] | None:
        _require_torch("NvmeShadowStore.load_opt_state")
        p = self.opt_path(block_idx)
        if not p.is_file():
            return None
        sd = torch.load(str(p), map_location="cpu", weights_only=False)
        drop_file_page_cache(p, flush_dirty=False)
        return sd

    def read_state(self) -> dict[str, Any]:
        if not self.state_file.is_file():
            return {}
        try:
            return json.loads(self.state_file.read_text(encoding="utf-8"))
        except ValueError:
            return {}

    def write_state(self, state: Mapping[str, Any]) -> None:
        tmp = self.state_file.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(dict(state), indent=2), encoding="utf-8")
        os.replace(str(tmp), str(self.state_file))


# =========================== Block-Aware Parametrization & Streaming Loader ===========================


def _quantize_to_packed_trits(
    w_bf16: torch.Tensor,
    scale: torch.Tensor,
    *,
    k_axis: int,
    hadamard_block: int,
    group_size: int,
    fwht_fn: Callable[[torch.Tensor, int], torch.Tensor],
) -> torch.Tensor:
    """Compute rotated ternary trits {-1, 0, +1} and return 2-bit packed uint8 tensor."""
    with torch.no_grad():
        transposed = k_axis != -1 and k_axis != (w_bf16.ndim - 1)
        w = w_bf16.detach()
        if transposed:
            w = w.transpose(k_axis, -1).contiguous()
        w_rot = fwht_fn(w, hadamard_block)
        wg = w_rot.reshape(*w_rot.shape[:-1], w_rot.shape[-1] // group_size, group_size)
        s = scale.detach().to(device=w.device, dtype=w.dtype).abs().clamp(min=1e-5)
        q = torch.clamp(torch.round(wg / s), -1.0, 1.0).to(torch.int8).reshape_as(w_rot)
        return pack_trits_2bit_torch(q)


def _dequantize_from_packed_trits(
    packed_trits: torch.Tensor,
    scale: torch.Tensor,
    *,
    rot_shape: tuple[int, ...],
    k_axis: int,
    hadamard_block: int,
    group_size: int,
    dtype: Any,
    fwht_fn: Callable[[torch.Tensor, int], torch.Tensor],
) -> torch.Tensor:
    """Reconstruct exact Hadamard-inverted PTQ1_0 weight tensor from 2-bit trits + scales."""
    q = unpack_trits_2bit_torch(packed_trits, rot_shape, dtype=dtype)
    qg = q.reshape(*rot_shape[:-1], rot_shape[-1] // group_size, group_size)
    s = scale.detach().to(device=q.device, dtype=dtype).abs().clamp(min=1e-5)
    w_q_rot = (qg * s).reshape(rot_shape)
    w_q = fwht_fn(w_q_rot, hadamard_block)
    transposed = k_axis != -1 and k_axis != (len(rot_shape) - 1)
    return w_q.transpose(k_axis, -1).contiguous() if transposed else w_q


def load_model_block_qat_streaming(
    auto_cls: Any,
    cfg: Any,
    model_dir: Path | str,
    store: NvmeShadowStore,
    *,
    hadamard_block: int,
    group_size: int,
    fwht_fn: Callable[[torch.Tensor, int], torch.Tensor],
    ste_apply_fn: Callable[..., torch.Tensor],
    hook_cls: type,
    target_device: str = "cuda:0",
    resume: bool = False,
) -> tuple[Any, list[Any], list[dict[str, Any]], dict[int, list[dict[str, Any]]]]:
    """Stream-load a 35B MoE model onto a single GPU / unified-memory node with <18 GiB peak.

    Returns `(model, hooks, meta_records, layer_entries)` where `layer_entries[lid]` holds
    the block-management descriptors for every wrapped expert tensor in layer `lid`.
    """
    _require_torch("load_model_block_qat_streaming")
    sf_index = store.sf_index

    with torch.device("meta"):
        try:
            model = auto_cls.from_config(cfg, trust_remote_code=True)
        except TypeError:
            model = auto_cls.from_config(cfg)

    # First pass: materialize non-expert parameters and persistent checkpoint buffers
    expert_specs: list[tuple[str, Any, str, tuple[int, ...], str, int]] = []
    loaded_dense_bytes = 0
    mmap_cpu_bytes = 0
    loaded_ckpt_buffers = 0
    unresolved_meta_params: list[str] = []
    for mod_name, mod in list(model.named_modules()):
        for pname in list(getattr(mod, "_parameters", {}).keys()):
            p = mod._parameters.get(pname)
            if p is None:
                continue
            full_name = f"{mod_name}.{pname}" if mod_name else pname
            sf_key = sf_index.resolve_key(full_name)
            if is_routed_moe_expert_key(full_name) and p.ndim in (2, 3) and sf_key is not None:
                shape = tuple(int(d) for d in p.shape)
                if p.ndim == 3:
                    if "down" in full_name:
                        k_axis = 2 if shape[2] == 512 else (1 if shape[1] == 512 else 2)
                    else:
                        k_axis = 2 if shape[2] == 2048 else (1 if shape[1] == 2048 else 2)
                else:
                    k_axis = 1
                if shape[k_axis] % group_size == 0:
                    expert_specs.append((mod_name, mod, pname, shape, sf_key, k_axis))
                    continue

            dest_dev = "cpu" if is_cpu_pinned_key(full_name) else target_device
            load_dtype = torch.bfloat16 if p.is_floating_point() else None
            shard_keys = [] if sf_key is not None else sf_index.resolve_sharded_keys(full_name)
            est_bytes = int(p.numel()) * (2 if load_dtype == torch.bfloat16 else int(p.element_size()))

            if shard_keys:
                # Sharded large table (e.g. Qwen4 38.15 GiB PLE ngram_embedding.shard_0..127)
                t = store.materialize_sharded_mmap_tensor(
                    full_name,
                    shard_keys,
                    p.shape,
                    dtype=load_dtype,
                )
                if dest_dev != "cpu":
                    t = t.to(device=dest_dev)
                    loaded_dense_bytes += t.nbytes
                else:
                    mmap_cpu_bytes += t.nbytes
                mod._parameters[pname] = nn.Parameter(t, requires_grad=False)
            elif sf_key is not None:
                if dest_dev == "cpu" and est_bytes >= 512 * 1024 * 1024:
                    t = store.materialize_sharded_mmap_tensor(
                        full_name,
                        [sf_key],
                        p.shape,
                        dtype=load_dtype,
                    )
                    mmap_cpu_bytes += t.nbytes
                else:
                    t = sf_index.load_tensor(sf_key, device=dest_dev, dtype=load_dtype)
                    loaded_dense_bytes += t.nbytes
                mod._parameters[pname] = nn.Parameter(t, requires_grad=False)
            elif p.device.type == "meta":
                # Tied weight (e.g. lm_head.weight) or optional unstored param
                unresolved_meta_params.append(full_name)
                t = torch.empty(p.shape, dtype=(load_dtype or p.dtype), device=dest_dev)
                mod._parameters[pname] = nn.Parameter(t, requires_grad=False)

        # Load persistent checkpoint buffers (e.g. PLE int64 layer_multipliers/offsets/vocab_sizes)
        # with exact dtype (NEVER cast int64 buffers to bf16!) and keep PLE hash buffers on GPU.
        for bname in list(getattr(mod, "_buffers", {}).keys()):
            buf = mod._buffers.get(bname)
            if buf is None:
                continue
            full_buf = f"{mod_name}.{bname}" if mod_name else bname
            if is_ple_buffer_key(full_buf):
                buf_dev = target_device
            else:
                buf_dev = "cpu" if is_cpu_pinned_key(full_buf) else target_device
            sf_bkey = sf_index.resolve_key(full_buf)
            if sf_bkey is not None:
                mod._buffers[bname] = sf_index.load_tensor(sf_bkey, device=buf_dev, dtype=None)
                loaded_ckpt_buffers += 1
            elif buf.device.type != "meta":
                mod._buffers[bname] = buf.to(device=buf_dev)

    t_pass1 = time.monotonic()
    print(
        f"[BLOCK-QAT] Pass 1 dense loaded: dense={loaded_dense_bytes / 1024**3:.2f} GiB, "
        f"mmap_cpu={mmap_cpu_bytes / 1024**3:.2f} GiB, ckpt_buffers={loaded_ckpt_buffers}, "
        f"routed_experts={len(expert_specs)}",
        flush=True,
    )
    if unresolved_meta_params:
        print(
            f"[BLOCK-QAT] Note: {len(unresolved_meta_params)} meta param(s) absent from safetensors "
            f"(tied/optional): {unresolved_meta_params[:6]}",
            flush=True,
        )

    # Re-initialize any remaining non-persistent meta buffers (e.g., rotary inv_freq) safely
    _materialize_meta_buffers(model, cfg, target_device=target_device)

    if hasattr(model, "tie_weights"):
        try:
            model.tie_weights()
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            print(f"[BLOCK-QAT] tie_weights skipped: {exc}", flush=True)
    print(f"[BLOCK-QAT] Meta buffers + tie_weights done in {time.monotonic() - t_pass1:.2f}s", flush=True)

    # Shared immutable initial PTQ1 cache (deterministic from untouched HF weights + hadamard/group)
    init_cache_dir = sf_index.model_dir / f".awzeal_ptq1_init_h{hadamard_block}_g{group_size}"
    try:
        init_cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        init_cache_dir = None  # type: ignore[assignment]

    # Second pass: stream each routed MoE expert tensor 1-by-1 -> 2-bit packed trits + fp32 scales
    hooks: list[Any] = []
    meta_records: list[dict[str, Any]] = []
    layer_entries: dict[int, list[dict[str, Any]]] = {}
    packed_total_bytes = 0
    t_pass2 = time.monotonic()

    for exp_idx, (mod_name, mod, pname, shape, sf_key, k_axis) in enumerate(expert_specs, start=1):
        full_name = f"{mod_name}.{pname}"
        lid = extract_layer_id(full_name)
        rot_shape = (
            tuple(shape[i] if i != k_axis and i != len(shape) - 1 else (shape[-1] if i == k_axis else shape[k_axis]) for i in range(len(shape)))
            if (k_axis != -1 and k_axis != len(shape) - 1)
            else shape
        )

        te0 = time.monotonic()
        t_load_s = 0.0
        t_scale_s = 0.0
        t_pack_s = 0.0
        src_tag = "fresh"

        cached = store.load_packed_trits_and_scale(full_name, device=target_device) if resume else None
        if cached is not None:
            packed_trits = cached["packed_trits"]
            scale_t = cached["scale"]
            src_tag = "resume_cache"
            t_load_s = time.monotonic() - te0
        else:
            init_p = (
                init_cache_dir / f"{store._safe_stem(full_name)}.pt"
                if init_cache_dir is not None and not store.has_shadow(full_name)
                else None
            )
            if init_p is not None and init_p.is_file():
                doc = torch.load(str(init_p), map_location="cpu", weights_only=True)
                drop_file_page_cache(init_p, flush_dirty=False)
                packed_trits = doc["packed_trits"].to(device=target_device)
                scale_t = doc["scale"].to(device=target_device, dtype=torch.float32)
                src_tag = "init_cache"
                t_load_s = time.monotonic() - te0
            else:
                w_init = store.load_shadow(full_name, sf_key, device=target_device, dtype=torch.bfloat16)
                t_load_s = time.monotonic() - te0
                ts0 = time.monotonic()
                with torch.no_grad():
                    w_rot_in = (
                        w_init.transpose(k_axis, -1).contiguous()
                        if (k_axis != -1 and k_axis != (w_init.ndim - 1))
                        else w_init
                    )
                    chunks = []
                    step_e = 32 if w_rot_in.ndim == 3 and w_rot_in.shape[0] >= 32 else max(1, w_rot_in.shape[0])
                    for i in range(0, w_rot_in.shape[0], step_e):
                        wc = w_rot_in[i : i + step_e].detach().float()
                        wc_rot = fwht_fn(wc, hadamard_block)
                        wg = wc_rot.reshape(*wc_rot.shape[:-1], wc_rot.shape[-1] // group_size, group_size)
                        chunks.append((wg.abs().mean(dim=-1, keepdim=True).clamp(min=1e-5) * 1.35).to(torch.float32))
                    scale_t = torch.cat(chunks, dim=0).to(device=target_device)
                    t_scale_s = time.monotonic() - ts0
                    tp0 = time.monotonic()
                    packed_trits = _quantize_to_packed_trits(
                        w_init,
                        scale_t,
                        k_axis=k_axis,
                        hadamard_block=hadamard_block,
                        group_size=group_size,
                        fwht_fn=fwht_fn,
                    )
                    t_pack_s = time.monotonic() - tp0
                del w_init
                if init_p is not None:
                    try:
                        tmp_ip = init_p.with_suffix(".pt.tmp")
                        torch.save(
                            {
                                "packed_trits": packed_trits.detach().to(device="cpu", dtype=torch.uint8).contiguous(),
                                "scale": scale_t.detach().to(device="cpu", dtype=torch.float32).contiguous(),
                            },
                            str(tmp_ip),
                        )
                        os.replace(str(tmp_ip), str(init_p))
                        drop_file_page_cache(init_p, flush_dirty=True)
                    except OSError:
                        pass

        packed_total_bytes += packed_trits.nbytes
        # Replace meta parameter with a 0-element placeholder on target_device until block activation
        placeholder = nn.Parameter(
            torch.empty(0, dtype=torch.bfloat16, device=target_device),
            requires_grad=False,
        )
        mod._parameters[pname] = placeholder

        hook = hook_cls.__new__(hook_cls)
        nn.Module.__init__(hook)
        hook.k_axis = k_axis
        hook.hadamard_block = hadamard_block
        hook.group_size = group_size
        hook.quant_enabled = False
        hook.frozen_teacher = True
        hook.cpu_frozen_teacher = False
        hook._cpu_teacher_w = None
        hook.scale = nn.Parameter(scale_t, requires_grad=False)
        # Block-QAT attributes
        hook._block_qat = True
        hook._active_in_block = False
        hook._full_name = full_name
        hook._sf_key = sf_key
        hook._orig_shape = shape
        hook._rot_shape = rot_shape
        hook._target_device = target_device
        hook._packed_trits = packed_trits
        hook._nvme_store = store
        hook._fwht_fn = fwht_fn
        hook._ste_apply_fn = ste_apply_fn

        parametrize.register_parametrization(mod, pname, hook, unsafe=True)
        if exp_idx <= 3 or exp_idx % 10 == 0 or exp_idx == len(expert_specs):
            print(
                f"[BLOCK-QAT] Expert {exp_idx}/{len(expert_specs)} ({src_tag}) "
                f"L{lid} {pname} dev={packed_trits.device} "
                f"load={t_load_s:.2f}s scale={t_scale_s:.2f}s pack={t_pack_s:.2f}s "
                f"tot={time.monotonic() - t_pass2:.1f}s",
                flush=True,
            )
        hooks.append(hook)
        meta_records.append(
            {
                "module": mod_name,
                "param": pname,
                "shape": list(shape),
                "k_axis": k_axis,
                "layer_id": lid,
                "sf_key": sf_key,
            }
        )
        layer_entries.setdefault(lid, []).append(
            {
                "full_name": full_name,
                "mod_name": mod_name,
                "mod": mod,
                "pname": pname,
                "hook": hook,
                "sf_key": sf_key,
                "shape": shape,
            }
        )

        if not getattr(mod, "_awzeal_cached_wrapped", False):
            orig_fwd = mod.forward

            def _cached_fwd(*f_args: Any, _orig: Any = orig_fwd, **f_kwargs: Any) -> Any:
                with parametrize.cached():
                    return _orig(*f_args, **f_kwargs)

            mod.forward = _cached_fwd
            mod._awzeal_cached_wrapped = True

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    print(
        f"[BLOCK-QAT] Streamed model ready: dense={loaded_dense_bytes / 1024**3:.2f} GiB, "
        f"mmap_cpu={mmap_cpu_bytes / 1024**3:.2f} GiB, "
        f"packed_2bit_experts={packed_total_bytes / 1024**3:.2f} GiB, "
        f"ckpt_buffers={loaded_ckpt_buffers} "
        f"({len(hooks)} tensors across {len(layer_entries)} layers, resume={resume})",
        flush=True,
    )
    return model, hooks, meta_records, layer_entries


def _materialize_meta_buffers(model: Any, cfg: Any, *, target_device: str) -> None:
    """Re-initialize non-persistent buffers left on `meta` (notably RotaryEmbedding inv_freq)."""
    _require_torch("_materialize_meta_buffers")
    text_cfg = getattr(cfg, "text_config", cfg)
    vis_cfg = getattr(cfg, "vision_config", text_cfg)
    zero_fallbacks: list[str] = []
    for mod_name, mod in model.named_modules():
        if is_ple_buffer_key(mod_name):
            dest_dev = target_device
        else:
            dest_dev = "cpu" if is_cpu_pinned_key(mod_name) else target_device
        meta_bufs = [
            bname for bname, buf in list(getattr(mod, "_buffers", {}).items())
            if buf is not None and buf.device.type == "meta"
        ]
        if not meta_bufs:
            continue
        # Re-instantiate rotary embedding modules cleanly on dest_dev so inv_freq is exact
        cls_name = type(mod).__name__
        if "RotaryEmbedding" in cls_name:
            rot_cfg = vis_cfg if ("visual" in mod_name or "vision" in mod_name) else text_cfg
            try:
                fresh = type(mod)(config=rot_cfg, device=dest_dev)
            except TypeError:
                try:
                    fresh = type(mod)(rot_cfg)
                    fresh = fresh.to(dest_dev)
                except (AttributeError, RuntimeError, TypeError, ValueError):
                    fresh = None
            if fresh is not None:
                for bname in meta_bufs:
                    if bname in fresh._buffers and fresh._buffers[bname] is not None:
                        mod._buffers[bname] = fresh._buffers[bname].to(dest_dev)
                continue
        for bname in meta_bufs:
            old = mod._buffers[bname]
            zero_fallbacks.append(f"{mod_name}.{bname}")
            mod._buffers[bname] = torch.zeros(old.shape, dtype=old.dtype, device=dest_dev)
    if zero_fallbacks:
        print(
            f"[BLOCK-QAT] Warning: zero-initialized {len(zero_fallbacks)} non-checkpoint meta buffer(s): "
            f"{zero_fallbacks[:8]}",
            flush=True,
        )


def block_hook_forward(hook: Any, W: torch.Tensor) -> torch.Tensor:
    """Forward dispatch for a block-QAT `AwzealPTQ1ExpertParam` hook."""
    if not hook.quant_enabled:
        return hook._nvme_store.load_teacher(
            hook._sf_key,
            device=hook._target_device,
            dtype=torch.bfloat16,
        )
    if hook._active_in_block and W.numel() > 0:
        transposed = hook.k_axis != -1 and hook.k_axis != (W.ndim - 1)
        w = W.transpose(hook.k_axis, -1).contiguous() if transposed else W
        w_q = hook._ste_apply_fn(w, hook.scale, hook.hadamard_block, hook.group_size)
        return w_q.transpose(hook.k_axis, -1).contiguous() if transposed else w_q
    return _dequantize_from_packed_trits(
        hook._packed_trits,
        hook.scale,
        rot_shape=hook._rot_shape,
        k_axis=hook.k_axis,
        hadamard_block=hook.hadamard_block,
        group_size=hook.group_size,
        dtype=torch.bfloat16,
        fwht_fn=hook._fwht_fn,
    )


class BlockQatManager:
    """Activates/deactivates layer blocks in BF16 and persists shadow + optimizer state to NVMe."""

    def __init__(
        self,
        layer_entries: dict[int, list[dict[str, Any]]],
        store: NvmeShadowStore,
        *,
        lr_weights: float,
        lr_scales: float,
        use_paged_adamw: bool = False,
        persist_opt_state: bool = False,
    ):
        _require_torch("BlockQatManager")
        self.layer_entries = layer_entries
        self.store = store
        self.lr_weights = float(lr_weights)
        self.lr_scales = float(lr_scales)
        self.use_paged_adamw = bool(use_paged_adamw)
        self.persist_opt_state = bool(persist_opt_state)
        self.active_layers: tuple[int, ...] = ()
        self.active_block_idx: int = -1
        self.active_w_params: list[Any] = []
        self.active_s_params: list[Any] = []
        self.active_opt: Any = None

    def activate_block(
        self,
        block_idx: int,
        layer_ids: Sequence[int],
        *,
        lr_scale: float = 1.0,
    ) -> tuple[list[Any], list[Any], Any]:
        target = tuple(sorted(int(x) for x in layer_ids))
        if self.active_layers == target and self.active_opt is not None:
            for pg, base_lr in zip(self.active_opt.param_groups, (self.lr_weights, self.lr_scales)):
                pg["lr"] = base_lr * float(lr_scale)
            return self.active_w_params, self.active_s_params, self.active_opt

        if self.active_layers:
            self.deactivate_block()

        w_params: list[Any] = []
        s_params: list[Any] = []
        for lid in target:
            for ent in self.layer_entries.get(lid, ()):
                hook = ent["hook"]
                plist = ent["mod"].parametrizations[ent["pname"]]
                shadow = self.store.load_shadow(
                    ent["full_name"],
                    ent["sf_key"],
                    device=hook._target_device,
                    dtype=torch.bfloat16,
                )
                plist.original.data = shadow
                plist.original.requires_grad_(True)
                hook.scale.requires_grad_(True)
                hook._active_in_block = True
                w_params.append(plist.original)
                s_params.append(hook.scale)

        opt = self._make_optimizer(w_params, s_params, lr_scale=lr_scale)
        if self.persist_opt_state:
            saved_opt = self.store.load_opt_state(block_idx)
            if saved_opt is not None:
                try:
                    opt.load_state_dict(saved_opt)
                except (OSError, RuntimeError, ValueError, KeyError, TypeError) as exc:
                    print(f"[BLOCK-QAT] Starting fresh optimizer state for block {block_idx}: {exc}", flush=True)
                del saved_opt
        for pg, base_lr in zip(opt.param_groups, (self.lr_weights, self.lr_scales)):
            pg["lr"] = base_lr * float(lr_scale)

        self.active_layers = target
        self.active_block_idx = int(block_idx)
        self.active_w_params = w_params
        self.active_s_params = s_params
        self.active_opt = opt
        if torch.cuda.is_available():
            vram = torch.cuda.memory_allocated(0) / 1024**3
            print(
                f"[BLOCK-QAT] Activated block {block_idx} layers={list(target)} "
                f"(VRAM={vram:.2f} GiB, rss={process_rss_gib():.1f}G, cg={cgroup_memory_gib():.1f}G, "
                f"opt={type(opt).__name__}, lr_scale={lr_scale:.3f})",
                flush=True,
            )
        return w_params, s_params, opt

    def deactivate_block(self, *, save_opt: bool = True, save_weights: bool = True) -> None:
        if not self.active_layers:
            return
        prev_idx = self.active_block_idx
        if self.persist_opt_state and save_opt and self.active_opt is not None and self.active_block_idx >= 0:
            try:
                opt_sd = self.active_opt.state_dict()
                self.store.save_opt_state(self.active_block_idx, opt_sd)
                del opt_sd
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                print(f"[BLOCK-QAT] Warning: could not persist opt state for block {self.active_block_idx}: {exc}", flush=True)

        if self.active_opt is not None:
            try:
                self.active_opt.state.clear()
                self.active_opt.param_groups.clear()
            except (AttributeError, RuntimeError):
                pass

        for lid in self.active_layers:
            for ent in self.layer_entries.get(lid, ()):
                hook = ent["hook"]
                plist = ent["mod"].parametrizations[ent["pname"]]
                w_cur = plist.original.detach()
                if save_weights and w_cur.numel() > 0:
                    hook._packed_trits = _quantize_to_packed_trits(
                        w_cur,
                        hook.scale,
                        k_axis=hook.k_axis,
                        hadamard_block=hook.hadamard_block,
                        group_size=hook.group_size,
                        fwht_fn=hook._fwht_fn,
                    )
                    self.store.save_shadow(ent["full_name"], w_cur)
                    self.store.save_packed_trits_and_scale(
                        ent["full_name"],
                        hook._packed_trits,
                        hook.scale,
                        hook._orig_shape,
                    )
                plist.original.grad = None
                plist.original.requires_grad_(False)
                plist.original.data = torch.empty(0, dtype=torch.bfloat16, device=hook._target_device)
                hook.scale.grad = None
                hook.scale.requires_grad_(False)
                hook._active_in_block = False

        self.active_opt = None
        self.active_w_params = []
        self.active_s_params = []
        self.active_layers = ()
        self.active_block_idx = -1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        malloc_trim_best_effort()
        if torch.cuda.is_available():
            vram = torch.cuda.memory_allocated(0) / 1024**3
            print(
                f"[BLOCK-QAT] Deactivated block {prev_idx} "
                f"(VRAM={vram:.2f} GiB, rss={process_rss_gib():.1f}G, cg={cgroup_memory_gib():.1f}G)",
                flush=True,
            )

    def _make_optimizer(self, w_params: list[Any], s_params: list[Any], *, lr_scale: float) -> Any:
        groups = [
            {"params": w_params, "lr": self.lr_weights * float(lr_scale)},
            {"params": s_params, "lr": self.lr_scales * float(lr_scale)},
        ]
        try:
            import bitsandbytes as bnb

            if self.use_paged_adamw and hasattr(bnb.optim, "PagedAdamW8bit"):
                opt = bnb.optim.PagedAdamW8bit(groups, weight_decay=0.0)
                opt._awzeal_paged = True
                return opt
            opt = bnb.optim.AdamW8bit(groups, weight_decay=0.0)
            opt._awzeal_paged = False
            return opt
        except (ImportError, OSError, RuntimeError, AttributeError):
            opt = torch.optim.AdamW(groups, weight_decay=0.0)
            opt._awzeal_paged = False
            return opt

    def export_hook_rotated_ternary_and_scales(
        self,
        hook: Any,
        orig_w: torch.Tensor,
        *,
        scale_mode: str = "trained",
    ) -> tuple[np.ndarray, np.ndarray]:
        """Export `(trits int8, scales fp16)` for a block-QAT hook without blowing memory."""
        _require_numpy("export_hook_rotated_ternary_and_scales")
        with torch.no_grad():
            if str(scale_mode).lower() == "trained":
                if hook._active_in_block and orig_w.numel() > 0:
                    packed = _quantize_to_packed_trits(
                        orig_w,
                        hook.scale,
                        k_axis=hook.k_axis,
                        hadamard_block=hook.hadamard_block,
                        group_size=hook.group_size,
                        fwht_fn=hook._fwht_fn,
                    )
                else:
                    packed = hook._packed_trits
                trits_t = unpack_trits_2bit_torch(packed, hook._rot_shape, dtype=torch.int8)
                s_out = hook.scale.detach().float().abs().clamp(min=1e-6).squeeze(-1).to(torch.float16)
                return trits_t.cpu().numpy(), s_out.cpu().numpy()

            # refit mode: stream shadow BF16 for this single tensor, refit optimal scales, free
            w_src = (
                orig_w
                if (hook._active_in_block and orig_w.numel() > 0)
                else self.store.load_shadow(
                    hook._full_name,
                    hook._sf_key,
                    device=hook._target_device,
                    dtype=torch.bfloat16,
                )
            )
            transposed = hook.k_axis != -1 and hook.k_axis != (w_src.ndim - 1)
            w = w_src.detach().float()
            if transposed:
                w = w.transpose(hook.k_axis, -1).contiguous()
            w_rot = hook._fwht_fn(w, hook.hadamard_block)
            g = hook.group_size
            wg = w_rot.reshape(*w_rot.shape[:-1], w_rot.shape[-1] // g, g)
            s = hook.scale.detach().float().abs().clamp(min=1e-5)
            q = torch.clamp(torch.round(wg / s), -1.0, 1.0).to(torch.int8)
            num = (wg * q.float()).sum(dim=-1)
            den = (q.float() * q.float()).sum(dim=-1).clamp(min=1.0)
            s_out = (num / den).clamp(min=1e-6).to(torch.float16)
            return q.reshape_as(w_rot).cpu().numpy(), s_out.cpu().numpy()


# =========================== Exact Pre-lm_head Teacher Hidden Cache (50x Faster, 0 Approx Error) ===========================


class TeacherHiddenCache:
    """Persistent NVMe cache of exact BF16 pre-`lm_head` teacher hidden states `[L, D]`.

    At `d_model=2048, seq_len=2048`, each sequence is only 8.0 MiB in BF16 (~8 GiB for
    1,000 unique corpus chunks). Multiplying by the frozen `lm_head` in 64-token chunks
    yields bit-exact 248,320-vocab forward/reverse/symmetric KL with 0 teacher transformer
    passes during all 360 QAT steps and all 100 GKD steps!
    """

    def __init__(self, work_dir: Path | str, *, model_tag: str = ""):
        self.root = Path(work_dir) / "block_qat" / "teacher_hiddens"
        self.root.mkdir(parents=True, exist_ok=True)
        self.model_tag = str(model_tag or "")

    def seq_key(self, seq_ids: Sequence[int]) -> str:
        import struct as _struct

        h = hashlib.sha256()
        if self.model_tag:
            h.update(self.model_tag.encode("utf-8"))
            h.update(b"\x00")
        h.update(_struct.pack(f"<{len(seq_ids)}I", *(int(t) & 0xFFFFFFFF for t in seq_ids)))
        return h.hexdigest()[:24]

    def path_for(self, seq_ids: Sequence[int]) -> Path:
        return self.root / f"{self.seq_key(seq_ids)}.pt"

    def has(self, seq_ids: Sequence[int]) -> bool:
        return self.path_for(seq_ids).is_file()

    def save(self, seq_ids: Sequence[int], hidden: torch.Tensor) -> Path:
        _require_torch("TeacherHiddenCache.save")
        dst = self.path_for(seq_ids)
        tmp = dst.with_suffix(".pt.tmp")
        t = hidden.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
        torch.save(t, str(tmp))
        del t
        os.replace(str(tmp), str(dst))
        drop_file_page_cache(dst, flush_dirty=True)
        return dst

    def load(self, seq_ids: Sequence[int], *, device: Any = "cuda:0") -> torch.Tensor:
        _require_torch("TeacherHiddenCache.load")
        p = self.path_for(seq_ids)
        if not p.is_file():
            raise FileNotFoundError(f"Teacher hidden not cached: {p}")
        t = torch.load(str(p), map_location="cpu", weights_only=True)
        drop_file_page_cache(p, flush_dirty=False)
        return t.to(device=device, dtype=torch.bfloat16, non_blocking=False)

    def load_batch(self, batch_seqs: Sequence[Sequence[int]], *, device: Any = "cuda:0") -> torch.Tensor:
        _require_torch("TeacherHiddenCache.load_batch")
        items = [self.load(seq, device=device) for seq in batch_seqs]
        return torch.stack(items, dim=0)


def resolve_lm_head(model: Any) -> Any | None:
    """Resolve the frozen linear `lm_head` projection module (supports CausalLM & VLM)."""
    _require_torch("resolve_lm_head")
    candidates: list[Any] = []
    get_out = getattr(model, "get_output_embeddings", None)
    if callable(get_out):
        try:
            candidates.append(get_out())
        except (AttributeError, RuntimeError, TypeError, ValueError) as exc:
            print(f"[BLOCK-QAT] get_output_embeddings skipped: {exc}", flush=True)
    candidates.append(getattr(model, "lm_head", None))
    lm = getattr(model, "language_model", None)
    if lm is not None:
        candidates.append(getattr(lm, "lm_head", None))
    for cand in candidates:
        if cand is not None and isinstance(cand, nn.Module) and hasattr(cand, "weight"):
            w = getattr(cand, "weight", None)
            if isinstance(w, torch.Tensor) and w.ndim == 2:
                return cand
    return None


def capture_pre_lm_head_hidden(
    model: Any,
    inp: torch.Tensor,
    lm_head: Any,
) -> torch.Tensor:
    """Run `model(inp)` while intercepting `lm_head` to capture `[B, L, D]` with 0 GiB logit alloc."""
    _require_torch("capture_pre_lm_head_hidden")
    captured: list[torch.Tensor] = []
    orig_fwd = lm_head.forward

    def _intercept(x: torch.Tensor) -> torch.Tensor:
        captured.append(x)
        return x.new_empty((x.shape[0], 1, 1))

    lm_head.forward = _intercept
    try:
        try:
            model(inp, use_cache=False)
        except TypeError:
            model(inp)
    finally:
        lm_head.forward = orig_fwd

    if not captured:
        raise RuntimeError("lm_head was not invoked during capture_pre_lm_head_hidden")
    h = captured[0]
    if h.ndim != 3 or h.shape[0] != inp.shape[0] or h.shape[1] != inp.shape[1]:
        raise RuntimeError(
            f"Captured pre-lm_head hidden shape {tuple(h.shape)} mismatches input {tuple(inp.shape)}"
        )
    return h


def harvest_teacher_hiddens(
    model: Any,
    hooks: Sequence[Any],
    seqs: Sequence[Sequence[int]],
    cache: TeacherHiddenCache,
    *,
    lm_head: Any,
    device_in: Any,
    set_quant_mode_fn: Callable[..., None],
    batch_size: int = 8,
    label: str = "qat",
) -> dict[str, Any]:
    """Pre-compute exact frozen BF16 teacher pre-`lm_head` hiddens for all uncached sequences."""
    _require_torch("harvest_teacher_hiddens")
    import time as _time

    t0 = _time.monotonic()
    # Deduplicate while preserving order
    unique_missing: list[list[int]] = []
    seen_keys: set[str] = set()
    already_cached = 0
    for seq in seqs:
        key = cache.seq_key(seq)
        if key in seen_keys:
            continue
        seen_keys.add(key)
        if cache.has(seq):
            already_cached += 1
        else:
            unique_missing.append([int(x) for x in seq])

    if not unique_missing:
        print(
            f"[TEACHER-CACHE:{label}] All {already_cached} unique sequences already cached on NVMe!",
            flush=True,
        )
        return {"total_unique": already_cached, "already_cached": already_cached, "harvested": 0, "elapsed_s": 0.0}

    # Group missing sequences by length so equal-length sequences batch cleanly with zero padding
    by_len: dict[int, list[list[int]]] = {}
    for seq in unique_missing:
        by_len.setdefault(len(seq), []).append(seq)

    model.eval()
    set_quant_mode_fn(hooks, False, router_dropout=False)
    bs = max(1, int(batch_size))
    done = 0
    total_missing = len(unique_missing)
    print(
        f"[TEACHER-CACHE:{label}] Harvesting {total_missing} uncached teacher hidden states "
        f"(already_cached={already_cached}, batch_size={bs})...",
        flush=True,
    )

    with torch.no_grad():
        for _slen, group in sorted(by_len.items()):
            pos = 0
            cur_bs = bs
            while pos < len(group):
                chunk = group[pos : pos + cur_bs]
                inp = torch.tensor(chunk, dtype=torch.long, device=device_in)
                try:
                    h_batch = capture_pre_lm_head_hidden(model, inp, lm_head)
                except RuntimeError as exc:
                    if "out of memory" in str(exc).lower() and cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        print(f"[TEACHER-CACHE:{label}] OOM at batch={len(chunk)}; backing off to batch_size={cur_bs}", flush=True)
                        del inp
                        gc.collect()
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                        continue
                    raise
                for b_i, seq in enumerate(chunk):
                    cache.save(seq, h_batch[b_i])
                del h_batch, inp
                done += len(chunk)
                pos += len(chunk)
                if done == total_missing or done <= cur_bs or (done % max(cur_bs * 4, 16)) < cur_bs:
                    dt = _time.monotonic() - t0
                    rate = done / max(dt, 1e-6)
                    eta_m = ((total_missing - done) / max(rate, 1e-6)) / 60.0
                    print(
                        f"[TEACHER-CACHE:{label}] {done}/{total_missing} ({100.0 * done / total_missing:.1f}%) "
                        f"dt={dt:.1f}s ({rate:.2f} seq/s, eta={eta_m:.1f}m)",
                        flush=True,
                    )

    # Reclaim read-only HF safetensors shards from cgroup page cache so the PLE mmap stays hot
    seen_shards: set[Path] = set()
    for h in hooks:
        nv = getattr(h, "_nvme_store", None)
        sfi = getattr(nv, "sf_index", None) if nv is not None else None
        if sfi is not None:
            for shard_name in set(getattr(sfi, "weight_map", {}).values()):
                sp = Path(sfi.model_dir) / shard_name
                if sp not in seen_shards:
                    seen_shards.add(sp)
                    drop_file_page_cache(sp, flush_dirty=False)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    elapsed_s = round(_time.monotonic() - t0, 1)
    return {
        "total_unique": already_cached + total_missing,
        "already_cached": already_cached,
        "harvested": done,
        "elapsed_s": elapsed_s,
    }


def chunked_kl_ce_from_hidden_backward(
    student_h: torch.Tensor,
    teacher_h: torch.Tensor,
    lm_head: Any,
    labels: torch.Tensor,
    *,
    chunk_tokens: int = 64,
    ce_weight: float = 0.05,
    kl_mode: str = "symmetric",
    loss_mask: torch.Tensor | None = None,
    loss_divisor: float = 1.0,
    compute_teacher_ce: bool = False,
) -> tuple[float, float, float, float]:
    """Memory-optimal exact full-vocab KL+CE loss & backward from pre-`lm_head` hiddens.

    Never materializes `[B, L, vocab_size]` — projects 64 tokens at a time through frozen
    `lm_head` (~190 MiB peak instead of ~5 GiB) and accumulates exact `dL/d(student_h)`
    chunk-by-chunk before a single `student_h.backward(grad_sh)`.

    Returns `(loss_val, kl_metric_val, student_ce_val, teacher_ce_val)`.
    """
    _require_torch("chunked_kl_ce_from_hidden_backward")
    import torch.nn.functional as _F

    lm_w = lm_head.weight
    lm_b = getattr(lm_head, "bias", None)
    dev = lm_w.device

    sh_full = student_h[:, :-1, :]
    sh_flat = sh_full.reshape(-1, sh_full.size(-1))
    th_flat = teacher_h[:, :-1, :].reshape(-1, teacher_h.size(-1)).to(dev)
    y_flat = labels[:, 1:].reshape(-1).to(dev)
    n_tok = sh_flat.size(0)

    if loss_mask is not None:
        m_flat = loss_mask[:, 1:].reshape(-1).to(device=dev, dtype=torch.float32)
        denom = float(m_flat.sum().item())
        if denom <= 0.0:
            return 0.0, 0.0, 0.0, 0.0
    else:
        m_flat = None
        denom = float(n_tok)

    need_grad = bool(sh_flat.requires_grad and torch.is_grad_enabled())
    grad_sh = torch.zeros_like(sh_flat) if need_grad else None
    mode = str(kl_mode or "symmetric").lower()
    div = max(float(loss_divisor), 1e-12)

    loss_acc = 0.0
    kl_metric_acc = 0.0
    ce_acc = 0.0
    t_ce_acc = 0.0

    for i in range(0, n_tok, chunk_tokens):
        j = min(i + chunk_tokens, n_tok)
        mc = m_flat[i:j] if m_flat is not None else None
        if mc is not None and float(mc.sum().item()) <= 0.0:
            continue

        sh_c_src = sh_flat[i:j].to(dev)
        sh_c = sh_c_src.detach().requires_grad_(True) if need_grad else sh_c_src.detach()
        th_c = th_flat[i:j]
        yc = y_flat[i:j]

        with torch.enable_grad() if need_grad else torch.no_grad():
            sc = _F.linear(sh_c.to(lm_w.dtype), lm_w, lm_b).float()
            with torch.no_grad():
                tc = _F.linear(th_c.to(lm_w.dtype), lm_w, lm_b).float()

            log_ps = _F.log_softmax(sc, dim=-1)
            log_pt = _F.log_softmax(tc, dim=-1)
            ps = log_ps.exp()
            pt = log_pt.exp()
            kl_fwd_tok = (pt * (log_pt - log_ps)).sum(dim=-1)
            kl_rev_tok = (ps * (log_ps - log_pt)).sum(dim=-1)
            ce_tok = _F.cross_entropy(sc, yc, reduction="none")
            if compute_teacher_ce:
                with torch.no_grad():
                    t_ce_tok = _F.cross_entropy(tc, yc, reduction="none")
            else:
                t_ce_tok = None

            if mode == "reverse":
                kl_tok = kl_rev_tok
            elif mode == "forward":
                kl_tok = kl_fwd_tok
            else:
                kl_tok = 0.5 * kl_fwd_tok + 0.5 * kl_rev_tok

            if mc is not None:
                kl_sum = (kl_tok * mc).sum() / denom
                ce_sum = (ce_tok * mc).sum() / denom
                chunk_loss = kl_sum + ce_weight * ce_sum
                metric_tok = (kl_rev_tok if mode == "reverse" else kl_fwd_tok) * mc
                kl_metric_acc += float(metric_tok.sum().detach()) / denom
                ce_acc += float(ce_sum.detach())
                if t_ce_tok is not None:
                    t_ce_acc += float(((t_ce_tok * mc).sum() / denom).detach())
            else:
                weight = sc.size(0) / denom
                kl_mean = kl_tok.mean()
                ce_mean = ce_tok.mean()
                chunk_loss = weight * (kl_mean + ce_weight * ce_mean)
                metric_mean = kl_rev_tok.mean() if mode == "reverse" else kl_fwd_tok.mean()
                kl_metric_acc += weight * float(metric_mean.detach())
                ce_acc += weight * float(ce_mean.detach())
                if t_ce_tok is not None:
                    t_ce_acc += weight * float(t_ce_tok.mean().detach())

            loss_acc += float(chunk_loss.detach())
            if need_grad and grad_sh is not None:
                (g_c,) = torch.autograd.grad(chunk_loss / div, sh_c)
                grad_sh[i:j] = g_c.to(device=grad_sh.device, dtype=grad_sh.dtype)
        del sc, tc, chunk_loss

    if need_grad and grad_sh is not None:
        sh_flat.backward(grad_sh)

    return loss_acc, kl_metric_acc, ce_acc, t_ce_acc

