#!/usr/bin/env python3
"""Zero-dependency GGUF v2/v3 tensor stripper for AitherZeal body-only models.

Strips ``per_layer_token_embd.weight`` (or custom ``--drop-tensor`` names) from
a GGUF v2/v3 file so multiple nodes can share an external lossless BF16 PLE
sidecar via ``awzeal-d --ple-file <path>`` while reclaiming ~13.11 GiB of disk.

Design guarantees:
  * Header + metadata KV section is preserved bit-for-bit by streaming the raw
    KV byte slice verbatim from the source file (never re-encoding any KV key
    or value, including ``qwen4exp.ple.*`` and tokenizer arrays).
  * Retained tensors keep their exact order, raw names, dims, and ggml_type,
    with relative offsets recomputed against ``general.alignment`` (default 32).
  * All copies and SHA-256 verification stream in fixed 16 MiB chunks using a
    single preallocated buffer so peak RAM stays minimal on 20-30+ GiB models.
  * Output is written to a sibling ``.tmp.<pid>`` file, fsynced, chmod 0644,
    and atomically moved into place with ``os.replace``.

Modes:
  Strip:     strip_ple_gguf.py <source.gguf> <output-body.gguf> [--verify-after]
  Verify:    strip_ple_gguf.py --verify <source.gguf> <stripped-body.gguf>
  Self-test: strip_ple_gguf.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import os
import struct
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import BinaryIO, Dict, Iterable, List, Optional, Sequence, Set, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
DEFAULT_DROP_TENSOR = "per_layer_token_embd.weight"
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming buffer

# GGUF metadata value type IDs (GGUF v2/v3 spec)
GGUF_TYPE_UINT8 = 0
GGUF_TYPE_INT8 = 1
GGUF_TYPE_UINT16 = 2
GGUF_TYPE_INT16 = 3
GGUF_TYPE_UINT32 = 4
GGUF_TYPE_INT32 = 5
GGUF_TYPE_FLOAT32 = 6
GGUF_TYPE_BOOL = 7
GGUF_TYPE_STRING = 8
GGUF_TYPE_ARRAY = 9
GGUF_TYPE_UINT64 = 10
GGUF_TYPE_INT64 = 11
GGUF_TYPE_FLOAT64 = 12

SCALAR_TYPE_SIZES: Dict[int, int] = {
    GGUF_TYPE_UINT8: 1,
    GGUF_TYPE_INT8: 1,
    GGUF_TYPE_UINT16: 2,
    GGUF_TYPE_INT16: 2,
    GGUF_TYPE_UINT32: 4,
    GGUF_TYPE_INT32: 4,
    GGUF_TYPE_FLOAT32: 4,
    GGUF_TYPE_BOOL: 1,
    GGUF_TYPE_UINT64: 8,
    GGUF_TYPE_INT64: 8,
    GGUF_TYPE_FLOAT64: 8,
}

INT_TYPE_STRUCT: Dict[int, str] = {
    GGUF_TYPE_UINT8: "<B",
    GGUF_TYPE_INT8: "<b",
    GGUF_TYPE_UINT16: "<H",
    GGUF_TYPE_INT16: "<h",
    GGUF_TYPE_UINT32: "<I",
    GGUF_TYPE_INT32: "<i",
    GGUF_TYPE_UINT64: "<Q",
    GGUF_TYPE_INT64: "<q",
}

# GGML tensor type table: type_id -> (name, block_elements, block_bytes)
# Matches rust/awzeal-d/crates/zeal-ffi/src/gguf.rs + bonsai.c + standard GGML.
GGML_TYPE_INFO: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    1: ("F16", 1, 2),
    2: ("Q4_0", 32, 18),
    3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22),
    7: ("Q5_1", 32, 24),
    8: ("Q8_0", 32, 34),
    9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84),
    11: ("Q3_K", 256, 110),
    12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176),
    14: ("Q6_K", 256, 210),
    15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74),
    18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18),
    21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136),
    24: ("I8", 1, 1),
    25: ("I16", 1, 2),
    26: ("I32", 1, 4),
    27: ("I64", 1, 8),
    28: ("F64", 1, 8),
    29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2),
    34: ("TQ1_0", 256, 54),
    35: ("TQ2_0", 256, 66),
    39: ("MXFP4", 32, 17),
    41: ("Q1_0", 128, 18),
    42: ("Q2_0", 128, 34),
    142: ("PQ2_0", 128, 34),
    143: ("PTQ1_0", 128, 28),
    150: ("LB2_BIN", 1, 1),
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    name_raw: bytes
    dims: Tuple[int, ...]
    ggml_type: int
    offset: int  # relative to data_offset
    nbytes: int


@dataclass(frozen=True)
class ParsedGguf:
    path: str
    file_size: int
    version: int
    n_tensors: int
    n_kv: int
    alignment: int
    kv_start: int
    kv_end: int
    ti_end: int
    data_offset: int
    tensors: Tuple[TensorInfo, ...]


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError(f"alignment must be positive, got {alignment}")
    rem = value % alignment
    return value if rem == 0 else value + (alignment - rem)


def read_exact(f: BinaryIO, n: int) -> bytes:
    data = f.read(n)
    if len(data) != n:
        raise ValueError(
            f"unexpected EOF at offset {f.tell() - len(data)} (needed {n} bytes, got {len(data)})"
        )
    return data


def read_gguf_string_raw(f: BinaryIO) -> bytes:
    (length,) = struct.unpack("<Q", read_exact(f, 8))
    return read_exact(f, length)


def skip_gguf_value(f: BinaryIO, vtype: int, file_size: int) -> None:
    scalar_sz = SCALAR_TYPE_SIZES.get(vtype)
    if scalar_sz is not None:
        pos = f.tell() + scalar_sz
        if pos > file_size:
            raise ValueError(f"unexpected EOF skipping scalar type {vtype} at {f.tell()}")
        f.seek(scalar_sz, os.SEEK_CUR)
        return

    if vtype == GGUF_TYPE_STRING:
        (slen,) = struct.unpack("<Q", read_exact(f, 8))
        pos = f.tell() + slen
        if pos > file_size:
            raise ValueError(f"unexpected EOF skipping string of len {slen} at {f.tell()}")
        f.seek(slen, os.SEEK_CUR)
        return

    if vtype == GGUF_TYPE_ARRAY:
        elem_type, count = struct.unpack("<IQ", read_exact(f, 12))
        elem_sz = SCALAR_TYPE_SIZES.get(elem_type)
        if elem_sz is not None:
            skip_bytes = count * elem_sz
            pos = f.tell() + skip_bytes
            if pos > file_size:
                raise ValueError(
                    f"unexpected EOF skipping array of {count} x type {elem_type} at {f.tell()}"
                )
            f.seek(skip_bytes, os.SEEK_CUR)
            return
        if elem_type == GGUF_TYPE_STRING:
            for _ in range(count):
                (slen,) = struct.unpack("<Q", read_exact(f, 8))
                pos = f.tell() + slen
                if pos > file_size:
                    raise ValueError(
                        f"unexpected EOF skipping string array element of len {slen}"
                    )
                f.seek(slen, os.SEEK_CUR)
            return
        for _ in range(count):
            skip_gguf_value(f, elem_type, file_size)
        return

    raise ValueError(f"unsupported GGUF value type {vtype}")


def tensor_nbytes(dims: Sequence[int], ggml_type: int, name: str = "") -> int:
    info = GGML_TYPE_INFO.get(ggml_type)
    if info is None:
        raise ValueError(f"unsupported GGML tensor type {ggml_type} on tensor {name!r}")
    type_name, block_elems, block_bytes = info
    ne = 1
    for d in dims:
        ne *= d
    if ne % block_elems != 0:
        raise ValueError(
            f"tensor {name!r} (type={type_name}/{ggml_type}) element count {ne} "
            f"is not divisible by block size {block_elems}"
        )
    return (ne // block_elems) * block_bytes


def parse_gguf(path: str) -> ParsedGguf:
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"{path}: bad GGUF magic {magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", read_exact(f, 20))
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(
                f"{path}: unsupported GGUF version {version} (supported: {SUPPORTED_VERSIONS})"
            )

        kv_start = f.tell()
        alignment = DEFAULT_ALIGNMENT
        for _ in range(n_kv):
            key_raw = read_gguf_string_raw(f)
            (vtype,) = struct.unpack("<I", read_exact(f, 4))
            if key_raw == b"general.alignment" and vtype in INT_TYPE_STRUCT:
                fmt = INT_TYPE_STRUCT[vtype]
                (val,) = struct.unpack(fmt, read_exact(f, struct.calcsize(fmt)))
                if val > 0:
                    alignment = int(val)
            else:
                skip_gguf_value(f, vtype, file_size)
        kv_end = f.tell()

        tensors: List[TensorInfo] = []
        seen_names: Set[str] = set()
        for _ in range(n_tensors):
            name_raw = read_gguf_string_raw(f)
            name = name_raw.decode("utf-8")
            if name in seen_names:
                raise ValueError(f"{path}: duplicate tensor name {name!r}")
            seen_names.add(name)
            (n_dims,) = struct.unpack("<I", read_exact(f, 4))
            dims = struct.unpack(f"<{n_dims}Q", read_exact(f, 8 * n_dims))
            ggml_type, offset = struct.unpack("<IQ", read_exact(f, 12))
            nbytes = tensor_nbytes(dims, ggml_type, name=name)
            tensors.append(
                TensorInfo(
                    name=name,
                    name_raw=name_raw,
                    dims=dims,
                    ggml_type=ggml_type,
                    offset=offset,
                    nbytes=nbytes,
                )
            )
        ti_end = f.tell()
        data_offset = align_up(ti_end, alignment)

    # Validate bounds, alignment, and non-overlap of tensor payloads
    spans: List[Tuple[int, int, str]] = []
    for t in tensors:
        if t.offset % alignment != 0:
            raise ValueError(
                f"{path}: tensor {t.name!r} offset {t.offset} not aligned to {alignment}"
            )
        abs_start = data_offset + t.offset
        abs_end = abs_start + t.nbytes
        if abs_end > file_size:
            raise ValueError(
                f"{path}: tensor {t.name!r} [{abs_start}..{abs_end}) exceeds file size {file_size}"
            )
        spans.append((abs_start, abs_end, t.name))
    spans.sort()
    for i in range(1, len(spans)):
        prev_start, prev_end, prev_name = spans[i - 1]
        cur_start, _cur_end, cur_name = spans[i]
        if cur_start < prev_end:
            raise ValueError(
                f"{path}: overlapping tensor payloads: {prev_name!r} ends at {prev_end}, "
                f"{cur_name!r} starts at {cur_start}"
            )

    return ParsedGguf(
        path=path,
        file_size=file_size,
        version=version,
        n_tensors=n_tensors,
        n_kv=n_kv,
        alignment=alignment,
        kv_start=kv_start,
        kv_end=kv_end,
        ti_end=ti_end,
        data_offset=data_offset,
        tensors=tuple(tensors),
    )


def stream_copy(
    src: BinaryIO,
    dst: BinaryIO,
    nbytes: int,
    buf: bytearray,
    hasher: Optional["hashlib._Hash"] = None,
) -> None:
    """Copy exact ``nbytes`` from ``src`` to ``dst`` using a reusable buffer."""
    remaining = nbytes
    mv = memoryview(buf)
    buf_len = len(buf)
    while remaining > 0:
        want = buf_len if remaining >= buf_len else remaining
        nread = src.readinto(mv[:want])  # type: ignore[attr-defined]
        if not nread:
            raise ValueError(f"unexpected EOF during stream copy ({remaining} bytes left)")
        chunk = mv[:nread]
        dst.write(chunk)
        if hasher is not None:
            hasher.update(chunk)
        remaining -= nread


def stream_sha256(f: BinaryIO, offset: int, nbytes: int, buf: bytearray) -> str:
    """Compute hex SHA-256 of ``nbytes`` starting at ``offset`` in ``f``."""
    f.seek(offset, os.SEEK_SET)
    h = hashlib.sha256()
    remaining = nbytes
    mv = memoryview(buf)
    buf_len = len(buf)
    while remaining > 0:
        want = buf_len if remaining >= buf_len else remaining
        nread = f.readinto(mv[:want])  # type: ignore[attr-defined]
        if not nread:
            raise ValueError(f"unexpected EOF while hashing at offset {f.tell()}")
        h.update(mv[:nread])
        remaining -= nread
    return h.hexdigest()


def check_zero_range(f: BinaryIO, offset: int, nbytes: int) -> bool:
    if nbytes <= 0:
        return True
    f.seek(offset, os.SEEK_SET)
    data = read_exact(f, nbytes)
    return data == b"\x00" * nbytes


def format_bytes(n: int) -> str:
    gib = n / (1024 ** 3)
    if abs(gib) >= 1.0:
        return f"{n:,} B ({gib:.3f} GiB)"
    mib = n / (1024 ** 2)
    if abs(mib) >= 1.0:
        return f"{n:,} B ({mib:.2f} MiB)"
    return f"{n:,} B"


def strip_gguf(
    src_path: str,
    dst_path: str,
    drop_tensors: Iterable[str] = (DEFAULT_DROP_TENSOR,),
    *,
    allow_missing: bool = False,
    force: bool = False,
    chunk_bytes: int = CHUNK_BYTES,
    quiet: bool = False,
) -> Dict[str, object]:
    if os.path.realpath(src_path) == os.path.realpath(dst_path):
        raise ValueError("Refusing in-place overwrite: source and output resolve to same path")
    if os.path.exists(dst_path) and not force:
        raise FileExistsError(
            f"Output path already exists: {dst_path} (pass --force to overwrite)"
        )

    drop_set = set(drop_tensors)
    if not drop_set:
        raise ValueError("drop_tensors must not be empty")

    t0 = time.monotonic()
    src_meta = parse_gguf(src_path)

    retained: List[TensorInfo] = []
    dropped: List[TensorInfo] = []
    for t in src_meta.tensors:
        if t.name in drop_set:
            dropped.append(t)
        else:
            retained.append(t)

    found_dropped = {t.name for t in dropped}
    missing = sorted(drop_set - found_dropped)
    if missing and not allow_missing:
        raise ValueError(
            f"Requested tensor(s) to drop not found in {src_path}: {missing} "
            f"(pass --allow-missing to override)"
        )

    # Recompute aligned relative offsets for retained tensors
    new_offsets: List[int] = []
    cur_rel = 0
    for t in retained:
        new_offsets.append(cur_rel)
        cur_rel = align_up(cur_rel + t.nbytes, src_meta.alignment)
    total_aligned_data = cur_rel

    # Build new tensor info table in memory (small: ~50 KB for 881 tensors)
    ti_parts: List[bytes] = []
    for t, new_off in zip(retained, new_offsets):
        ti_parts.append(struct.pack("<Q", len(t.name_raw)))
        ti_parts.append(t.name_raw)
        ti_parts.append(struct.pack("<I", len(t.dims)))
        if t.dims:
            ti_parts.append(struct.pack(f"<{len(t.dims)}Q", *t.dims))
        ti_parts.append(struct.pack("<IQ", t.ggml_type, new_off))
    ti_bytes = b"".join(ti_parts)

    kv_len = src_meta.kv_end - src_meta.kv_start
    header_bytes = struct.pack(
        "<4sIQQ", GGUF_MAGIC, src_meta.version, len(retained), src_meta.n_kv
    )
    new_ti_end = len(header_bytes) + kv_len + len(ti_bytes)
    new_data_offset = align_up(new_ti_end, src_meta.alignment)
    header_pad = new_data_offset - new_ti_end
    expected_dst_size = new_data_offset + total_aligned_data

    dst_dir = os.path.dirname(os.path.abspath(dst_path))
    os.makedirs(dst_dir, exist_ok=True)
    tmp_path = f"{dst_path}.tmp.{os.getpid()}"

    buf = bytearray(chunk_bytes)
    file_hasher = hashlib.sha256()

    try:
        with open(src_path, "rb") as fsrc, open(tmp_path, "wb") as fdst:
            # 1. Header
            fdst.write(header_bytes)
            file_hasher.update(header_bytes)

            # 2. Exact raw metadata KV byte slice
            fsrc.seek(src_meta.kv_start, os.SEEK_SET)
            stream_copy(fsrc, fdst, kv_len, buf, hasher=file_hasher)

            # 3. Updated tensor info table + alignment padding to data_offset
            fdst.write(ti_bytes)
            file_hasher.update(ti_bytes)
            if header_pad:
                pad = b"\x00" * header_pad
                fdst.write(pad)
                file_hasher.update(pad)

            if fdst.tell() != new_data_offset:
                raise RuntimeError(
                    f"internal error: header end {fdst.tell()} != expected {new_data_offset}"
                )

            # 4. Stream-copy retained tensor payloads
            copied_bytes = 0
            total_retained_bytes = sum(t.nbytes for t in retained)
            last_report = time.monotonic()
            for idx, (t, new_off) in enumerate(zip(retained, new_offsets)):
                expected_pos = new_data_offset + new_off
                if fdst.tell() != expected_pos:
                    raise RuntimeError(
                        f"internal error on tensor {t.name!r}: pos {fdst.tell()} != {expected_pos}"
                    )
                fsrc.seek(src_meta.data_offset + t.offset, os.SEEK_SET)
                stream_copy(fsrc, fdst, t.nbytes, buf, hasher=file_hasher)
                copied_bytes += t.nbytes

                pad_len = align_up(t.nbytes, src_meta.alignment) - t.nbytes
                if pad_len:
                    pad = b"\x00" * pad_len
                    fdst.write(pad)
                    file_hasher.update(pad)

                now = time.monotonic()
                if not quiet and (now - last_report >= 5.0):
                    pct = (copied_bytes / total_retained_bytes * 100.0) if total_retained_bytes else 100.0
                    rate_mib = copied_bytes / max(now - t0, 1e-6) / (1024 ** 2)
                    print(
                        f"[strip] {idx + 1}/{len(retained)} tensors | "
                        f"{copied_bytes / (1024 ** 3):.2f}/{total_retained_bytes / (1024 ** 3):.2f} GiB "
                        f"({pct:.1f}%) @ {rate_mib:.0f} MiB/s",
                        file=sys.stderr,
                        flush=True,
                    )
                    last_report = now

            if fdst.tell() != expected_dst_size:
                raise RuntimeError(
                    f"internal error: final size {fdst.tell()} != expected {expected_dst_size}"
                )
            fdst.flush()
            os.fsync(fdst.fileno())

        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst_path)
    except BaseException:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    elapsed = time.monotonic() - t0
    saved = src_meta.file_size - expected_dst_size
    dst_sha256 = file_hasher.hexdigest()

    result = {
        "src_path": src_path,
        "dst_path": dst_path,
        "src_bytes": src_meta.file_size,
        "dst_bytes": expected_dst_size,
        "saved_bytes": saved,
        "dst_sha256": dst_sha256,
        "n_kv": src_meta.n_kv,
        "kv_bytes": kv_len,
        "alignment": src_meta.alignment,
        "src_tensors": src_meta.n_tensors,
        "retained_tensors": len(retained),
        "dropped_tensors": [
            {
                "name": t.name,
                "dims": list(t.dims),
                "ggml_type": t.ggml_type,
                "nbytes": t.nbytes,
            }
            for t in dropped
        ],
        "elapsed_sec": elapsed,
    }

    if not quiet:
        print(f"Stripped GGUF written: {dst_path}")
        print(f"  Source   : {format_bytes(src_meta.file_size)} ({src_meta.n_tensors} tensors, {src_meta.n_kv} KVs, v{src_meta.version}, align={src_meta.alignment})")
        print(f"  Stripped : {format_bytes(expected_dst_size)} ({len(retained)} tensors, {src_meta.n_kv} KVs, v{src_meta.version}, align={src_meta.alignment})")
        print(f"  Reclaimed: {format_bytes(saved)}")
        for t in dropped:
            tname = GGML_TYPE_INFO.get(t.ggml_type, (str(t.ggml_type), 0, 0))[0]
            print(f"  Dropped  : {t.name} dims={list(t.dims)} type={tname}({t.ggml_type}) size={format_bytes(t.nbytes)}")
        print(f"  SHA-256  : {dst_sha256}")
        rate = expected_dst_size / max(elapsed, 1e-6) / (1024 ** 2)
        print(f"  Elapsed  : {elapsed:.2f}s ({rate:.0f} MiB/s)")

    return result


def verify_gguf(
    src_path: str,
    dst_path: str,
    drop_tensors: Iterable[str] = (DEFAULT_DROP_TENSOR,),
    *,
    allow_missing: bool = False,
    chunk_bytes: int = CHUNK_BYTES,
    quiet: bool = False,
) -> Dict[str, object]:
    """Independently read both files from disk and prove bit-exact parity."""
    t0 = time.monotonic()
    drop_set = set(drop_tensors)

    src = parse_gguf(src_path)
    dst = parse_gguf(dst_path)

    errors: List[str] = []

    if src.version != dst.version:
        errors.append(f"GGUF version mismatch: src={src.version} dst={dst.version}")
    if src.n_kv != dst.n_kv:
        errors.append(f"KV count mismatch: src={src.n_kv} dst={dst.n_kv}")
    if src.alignment != dst.alignment:
        errors.append(f"alignment mismatch: src={src.alignment} dst={dst.alignment}")

    src_kv_len = src.kv_end - src.kv_start
    dst_kv_len = dst.kv_end - dst.kv_start
    if src_kv_len != dst_kv_len:
        errors.append(f"KV byte slice length mismatch: src={src_kv_len} dst={dst_kv_len}")

    expected_retained = [t for t in src.tensors if t.name not in drop_set]
    dropped = [t for t in src.tensors if t.name in drop_set]

    found_dropped = {t.name for t in dropped}
    missing = sorted(drop_set - found_dropped)
    if missing and not allow_missing:
        errors.append(f"expected dropped tensor(s) not present in source: {missing}")

    dst_names = {t.name for t in dst.tensors}
    still_present = sorted(drop_set & dst_names)
    if still_present:
        errors.append(f"dropped tensor(s) still present in stripped file: {still_present}")

    if len(dst.tensors) != len(expected_retained):
        errors.append(
            f"retained tensor count mismatch: expected {len(expected_retained)}, got {len(dst.tensors)}"
        )

    if errors:
        raise ValueError("; ".join(errors))

    buf = bytearray(chunk_bytes)
    manifest_hasher = hashlib.sha256()
    total_payload_bytes = 0

    with open(src_path, "rb") as fsrc, open(dst_path, "rb") as fdst:
        # 1. Verify bit-exact raw KV metadata slice
        src_kv_sha = stream_sha256(fsrc, src.kv_start, src_kv_len, buf)
        dst_kv_sha = stream_sha256(fdst, dst.kv_start, dst_kv_len, buf)
        if src_kv_sha != dst_kv_sha:
            raise ValueError(
                f"metadata KV byte slice SHA-256 mismatch: src={src_kv_sha} dst={dst_kv_sha}"
            )

        # 2. Verify zero padding between tensor info table and data_offset in dst
        hdr_pad = dst.data_offset - dst.ti_end
        if not check_zero_range(fdst, dst.ti_end, hdr_pad):
            raise ValueError(
                f"non-zero header padding bytes in stripped file [{dst.ti_end}..{dst.data_offset})"
            )

        # 3. Compare EVERY retained tensor's metadata + payload SHA-256
        last_report = time.monotonic()
        verified_count = 0
        for idx, (st, dt) in enumerate(zip(expected_retained, dst.tensors)):
            if st.name_raw != dt.name_raw:
                raise ValueError(
                    f"tensor #{idx} name mismatch: src={st.name!r} dst={dt.name!r}"
                )
            if st.dims != dt.dims:
                raise ValueError(
                    f"tensor {st.name!r} dims mismatch: src={st.dims} dst={dt.dims}"
                )
            if st.ggml_type != dt.ggml_type:
                raise ValueError(
                    f"tensor {st.name!r} ggml_type mismatch: src={st.ggml_type} dst={dt.ggml_type}"
                )
            if st.nbytes != dt.nbytes:
                raise ValueError(
                    f"tensor {st.name!r} nbytes mismatch: src={st.nbytes} dst={dt.nbytes}"
                )

            src_sha = stream_sha256(fsrc, src.data_offset + st.offset, st.nbytes, buf)
            dst_sha = stream_sha256(fdst, dst.data_offset + dt.offset, dt.nbytes, buf)
            if src_sha != dst_sha:
                raise ValueError(
                    f"tensor {st.name!r} payload SHA-256 mismatch: src={src_sha} dst={dst_sha}"
                )

            # Verify alignment padding after tensor in stripped file is clean zeros
            pad_start = dst.data_offset + dt.offset + dt.nbytes
            pad_end = min(dst.file_size, dst.data_offset + align_up(dt.offset + dt.nbytes, dst.alignment))
            if pad_end > pad_start and not check_zero_range(fdst, pad_start, pad_end - pad_start):
                raise ValueError(
                    f"non-zero trailing padding after tensor {dt.name!r} [{pad_start}..{pad_end})"
                )

            manifest_hasher.update(
                f"{st.name}|{list(st.dims)}|{st.ggml_type}|{st.nbytes}|{dst_sha}\n".encode("utf-8")
            )
            verified_count += 1
            total_payload_bytes += st.nbytes

            now = time.monotonic()
            if not quiet and (now - last_report >= 5.0):
                print(
                    f"[verify] {verified_count}/{len(expected_retained)} tensors verified "
                    f"({total_payload_bytes / (1024 ** 3):.2f} GiB)...",
                    file=sys.stderr,
                    flush=True,
                )
                last_report = now

        # 4. Verify no unexpected trailing bytes beyond last tensor's aligned end
        max_rel_end = max((t.offset + t.nbytes for t in dst.tensors), default=0)
        max_allowed_size = dst.data_offset + align_up(max_rel_end, dst.alignment)
        if dst.file_size > max_allowed_size:
            raise ValueError(
                f"unexpected trailing bytes in stripped file: size={dst.file_size} > max_aligned={max_allowed_size}"
            )

        # 5. Full stripped file SHA-256
        dst_file_sha256 = stream_sha256(fdst, 0, dst.file_size, buf)

    elapsed = time.monotonic() - t0
    saved = src.file_size - dst.file_size
    manifest_sha = manifest_hasher.hexdigest()

    summary = {
        "status": "PASS",
        "src_path": src_path,
        "dst_path": dst_path,
        "src_bytes": src.file_size,
        "dst_bytes": dst.file_size,
        "saved_bytes": saved,
        "dst_sha256": dst_file_sha256,
        "n_kv": dst.n_kv,
        "kv_bytes": dst_kv_len,
        "kv_sha256": dst_kv_sha,
        "alignment": dst.alignment,
        "verified_tensors": verified_count,
        "total_expected_tensors": len(expected_retained),
        "dropped_tensors": [t.name for t in dropped],
        "payload_bytes": total_payload_bytes,
        "tensor_manifest_sha256": manifest_sha,
        "elapsed_sec": elapsed,
    }

    if not quiet:
        print(f"VERIFY PASS: {dst_path}")
        print(f"  Source            : {src_path} ({format_bytes(src.file_size)})")
        print(f"  Stripped          : {dst_path} ({format_bytes(dst.file_size)})")
        print(f"  Reclaimed         : {format_bytes(saved)}")
        print(f"  Header & KV slice : v{dst.version}, {dst.n_kv} KVs, {dst_kv_len:,} B, align={dst.alignment}, SHA-256={dst_kv_sha} (EXACT MATCH)")
        print(f"  Dropped tensors   : {len(dropped)} ({', '.join(t.name for t in dropped)})")
        print(f"  Retained tensors  : {verified_count}/{len(expected_retained)} bit-exact SHA-256 + dims + ggml_type MATCH ({format_bytes(total_payload_bytes)})")
        print(f"  Manifest SHA-256  : {manifest_sha}")
        print(f"  Stripped SHA-256  : {dst_file_sha256}")
        print(f"  Elapsed           : {elapsed:.2f}s")

    return summary


# ---------------------------------------------------------------------------
# Synthetic GGUF writer + built-in --self-test
# ---------------------------------------------------------------------------

def _pack_gguf_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(
    path: str,
    *,
    version: int,
    alignment: Optional[int],
    tensors: Sequence[Tuple[str, Tuple[int, ...], int, bytes]],
) -> None:
    """Create a valid synthetic GGUF v2/v3 file exercising all KV & tensor types."""
    kv_entries: List[Tuple[str, int, bytes]] = [
        ("general.architecture", GGUF_TYPE_STRING, _pack_gguf_str("qwen4exp")),
        ("qwen4exp.ple.hash_seed", GGUF_TYPE_UINT64, struct.pack("<Q", 0x9E3779B97F4A7C15)),
        ("qwen4exp.ple.n_hashes", GGUF_TYPE_UINT32, struct.pack("<I", 4)),
        ("qwen4exp.ple.scale", GGUF_TYPE_FLOAT32, struct.pack("<f", 0.125)),
        ("qwen4exp.ple.flag_bool", GGUF_TYPE_BOOL, struct.pack("<B", 1)),
        ("test.u8", GGUF_TYPE_UINT8, struct.pack("<B", 250)),
        ("test.i8", GGUF_TYPE_INT8, struct.pack("<b", -42)),
        ("test.u16", GGUF_TYPE_UINT16, struct.pack("<H", 65000)),
        ("test.i16", GGUF_TYPE_INT16, struct.pack("<h", -12345)),
        ("test.i32", GGUF_TYPE_INT32, struct.pack("<i", -999999)),
        ("test.i64", GGUF_TYPE_INT64, struct.pack("<q", -1234567890123)),
        ("test.f64", GGUF_TYPE_FLOAT64, struct.pack("<d", 3.141592653589793)),
        (
            "tokenizer.ggml.tokens",
            GGUF_TYPE_ARRAY,
            struct.pack("<IQ", GGUF_TYPE_STRING, 3)
            + _pack_gguf_str("<|endoftext|>")
            + _pack_gguf_str("hello")
            + _pack_gguf_str(" world"),
        ),
        (
            "qwen4exp.ple.layer_ids",
            GGUF_TYPE_ARRAY,
            struct.pack("<IQ", GGUF_TYPE_UINT32, 4) + struct.pack("<4I", 1, 5, 11, 23),
        ),
        (
            "test.nested_array",
            GGUF_TYPE_ARRAY,
            struct.pack("<IQ", GGUF_TYPE_ARRAY, 2)
            + struct.pack("<IQ", GGUF_TYPE_UINT16, 2) + struct.pack("<2H", 10, 20)
            + struct.pack("<IQ", GGUF_TYPE_UINT16, 1) + struct.pack("<1H", 30),
        ),
    ]
    if alignment is not None:
        kv_entries.append(("general.alignment", GGUF_TYPE_UINT32, struct.pack("<I", alignment)))

    eff_align = alignment if alignment is not None else DEFAULT_ALIGNMENT

    kv_blob = b"".join(_pack_gguf_str(k) + struct.pack("<I", vt) + val for k, vt, val in kv_entries)

    offsets: List[int] = []
    cur = 0
    for name, dims, gtype, payload in tensors:
        expected_nbytes = tensor_nbytes(dims, gtype, name=name)
        assert len(payload) == expected_nbytes, f"bad payload len for {name}"
        offsets.append(cur)
        cur = align_up(cur + len(payload), eff_align)

    ti_parts: List[bytes] = []
    for (name, dims, gtype, _payload), off in zip(tensors, offsets):
        ti_parts.append(_pack_gguf_str(name))
        ti_parts.append(struct.pack("<I", len(dims)))
        ti_parts.append(struct.pack(f"<{len(dims)}Q", *dims))
        ti_parts.append(struct.pack("<IQ", gtype, off))
    ti_blob = b"".join(ti_parts)

    header = struct.pack("<4sIQQ", GGUF_MAGIC, version, len(tensors), len(kv_entries))
    pre_data_len = len(header) + len(kv_blob) + len(ti_blob)
    data_off = align_up(pre_data_len, eff_align)

    with open(path, "wb") as f:
        f.write(header)
        f.write(kv_blob)
        f.write(ti_blob)
        f.write(b"\x00" * (data_off - pre_data_len))
        for (_name, _dims, _gtype, payload), off in zip(tensors, offsets):
            assert f.tell() == data_off + off
            f.write(payload)
            pad = align_up(len(payload), eff_align) - len(payload)
            if pad:
                f.write(b"\x00" * pad)


def run_self_test() -> None:
    print("Running strip_ple_gguf.py --self-test in /tmp ...")
    with tempfile.TemporaryDirectory(prefix="strip_ple_gguf_selftest_", dir="/tmp") as tmpdir:
        # Build deterministic test payloads covering unaligned sizes + custom PTQ1_0 (143)
        def make_bytes(seed: int, n: int) -> bytes:
            out = bytearray(n)
            for i in range(n):
                out[i] = (seed * 31 + i * 17 + (i >> 8)) & 0xFF
            return bytes(out)

        synth_tensors = [
            # Unaligned F32 (3 elements = 12 B) before PLE
            ("token_embd.norm.weight", (3,), 0, make_bytes(1, 12)),
            # BF16 (5x7 = 35 elements = 70 B, unaligned for both 32 & 64)
            ("blk.0.attn_norm.weight", (5, 7), 30, make_bytes(2, 70)),
            # PTQ1_0 (128x4 = 512 elements = 4 blocks * 28 B = 112 B, unaligned for 64)
            ("blk.0.ffn_gate_exps.weight", (128, 4), 143, make_bytes(3, 112)),
            # The PLE tensor to strip (Q5_0: 128x16 = 2048 elements = 64 blocks * 22 B = 1408 B)
            (DEFAULT_DROP_TENSOR, (128, 16), 6, make_bytes(4, 1408)),
            # Retained PLE projection tensors AFTER dropped tensor (must NOT be stripped!)
            ("blk.1.ple_conv1d.weight", (4, 8), 30, make_bytes(5, 64)),
            ("blk.1.ple_key.weight", (256, 2), 12, make_bytes(6, 288)),
            ("blk.1.ffn_down_shexp.weight", (256, 1), 14, make_bytes(7, 210)),
        ]

        # Test cases: (GGUF version, explicit alignment or None for default 32)
        for version, align_opt in ((3, None), (3, 64), (2, 128)):
            tag = f"v{version}_align{align_opt or 'default32'}"
            src = os.path.join(tmpdir, f"src_{tag}.gguf")
            dst = os.path.join(tmpdir, f"dst_{tag}-body.gguf")
            _write_synthetic_gguf(src, version=version, alignment=align_opt, tensors=synth_tensors)

            # Use a tiny chunk size (64 B) during self-test to exercise multi-chunk loops
            strip_res = strip_gguf(src, dst, chunk_bytes=64, quiet=True)
            assert strip_res["retained_tensors"] == len(synth_tensors) - 1
            assert strip_res["saved_bytes"] > 1408  # tensor payload + descriptor bytes

            ver_res = verify_gguf(src, dst, chunk_bytes=64, quiet=True)
            assert ver_res["status"] == "PASS"
            assert ver_res["verified_tensors"] == len(synth_tensors) - 1
            assert ver_res["dropped_tensors"] == [DEFAULT_DROP_TENSOR]
            assert ver_res["dst_sha256"] == strip_res["dst_sha256"]

            # Adversarial check 1: flip 1 bit in a retained tensor payload -> verify MUST fail
            bad_payload = os.path.join(tmpdir, f"bad_payload_{tag}.gguf")
            with open(dst, "rb") as fi:
                raw = bytearray(fi.read())
            parsed_dst = parse_gguf(dst)
            target_t = parsed_dst.tensors[-1]
            corrupt_pos = parsed_dst.data_offset + target_t.offset + target_t.nbytes // 2
            raw[corrupt_pos] ^= 0x01
            with open(bad_payload, "wb") as fo:
                fo.write(raw)
            try:
                verify_gguf(src, bad_payload, chunk_bytes=64, quiet=True)
                raise AssertionError(f"{tag}: verify failed to catch 1-bit tensor payload flip")
            except ValueError as exc:
                assert "payload SHA-256 mismatch" in str(exc), f"unexpected error: {exc}"

            # Adversarial check 2: flip 1 bit inside metadata KV slice -> verify MUST fail
            bad_kv = os.path.join(tmpdir, f"bad_kv_{tag}.gguf")
            with open(dst, "rb") as fi:
                raw = bytearray(fi.read())
            # Flip 1 bit in qwen4exp.ple.hash_seed value (safe scalar payload inside KV slice)
            marker = b"qwen4exp.ple.hash_seed"
            idx = raw.index(marker) + len(marker) + 4  # skip uint32 value type
            raw[idx] ^= 0x01
            with open(bad_kv, "wb") as fo:
                fo.write(raw)
            try:
                verify_gguf(src, bad_kv, chunk_bytes=64, quiet=True)
                raise AssertionError(f"{tag}: verify failed to catch 1-bit KV metadata flip")
            except ValueError as exc:
                assert "KV byte slice SHA-256 mismatch" in str(exc), f"unexpected error: {exc}"

            print(
                f"  [PASS] {tag}: src={strip_res['src_bytes']}B -> dst={strip_res['dst_bytes']}B "
                f"(6/6 retained verified, payload+KV bit-flip traps caught)"
            )

    print("SELF-TEST PASS: all GGUF v2/v3 stripping, alignment, verification, and tamper tests passed.")


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Strip per_layer_token_embd.weight from GGUF v2/v3 files with bit-exact KV & tensor preservation."
    )
    p.add_argument(
        "source",
        nargs="?",
        help="Path to source full GGUF file (required unless --self-test).",
    )
    p.add_argument(
        "output",
        nargs="?",
        help="Path to stripped body-only GGUF file (required unless --self-test).",
    )
    p.add_argument(
        "--verify",
        action="store_true",
        help="Read-only verification mode: compare source and stripped GGUF bit-for-bit.",
    )
    p.add_argument(
        "--verify-after",
        action="store_true",
        help="After stripping, immediately run full disk read-back --verify.",
    )
    p.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic GGUF v2/v3 strip + verify + tamper tests in /tmp.",
    )
    p.add_argument(
        "--drop-tensor",
        action="append",
        dest="drop_tensors",
        default=None,
        help=f"Tensor name to remove (repeatable; default: {DEFAULT_DROP_TENSOR}).",
    )
    p.add_argument(
        "--allow-missing",
        action="store_true",
        help="Do not fail if a requested --drop-tensor is absent from source.",
    )
    p.add_argument(
        "--force",
        action="store_true",
        help="Overwrite output file if it already exists.",
    )
    p.add_argument(
        "--chunk-mb",
        type=int,
        default=16,
        help="Streaming I/O buffer size in MiB (default: 16).",
    )
    p.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress progress and summary output.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        run_self_test()
        return 0

    if not args.source or not args.output:
        parser.error("both <source> and <output> paths are required (or pass --self-test)")

    if args.chunk_mb <= 0:
        parser.error("--chunk-mb must be a positive integer")

    drop_tensors = tuple(args.drop_tensors) if args.drop_tensors else (DEFAULT_DROP_TENSOR,)
    chunk_bytes = args.chunk_mb * 1024 * 1024

    if args.verify:
        verify_gguf(
            args.source,
            args.output,
            drop_tensors=drop_tensors,
            allow_missing=args.allow_missing,
            chunk_bytes=chunk_bytes,
            quiet=args.quiet,
        )
        return 0

    strip_gguf(
        args.source,
        args.output,
        drop_tensors=drop_tensors,
        allow_missing=args.allow_missing,
        force=args.force,
        chunk_bytes=chunk_bytes,
        quiet=args.quiet,
    )
    if args.verify_after:
        verify_gguf(
            args.source,
            args.output,
            drop_tensors=drop_tensors,
            allow_missing=args.allow_missing,
            chunk_bytes=chunk_bytes,
            quiet=args.quiet,
        )
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(1)
