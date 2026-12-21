#!/usr/bin/env python3
"""Zero-dependency merge-safe GGUF v2/v3 vocabulary pruner ("vocab surgery").

Prunes multilingual/unused rows from ``token_embd.weight`` (and ``output.weight``
when untied) along with ``tokenizer.ggml.tokens``, ``tokenizer.ggml.token_type``,
``tokenizer.ggml.scores`` (if present), and ``tokenizer.ggml.merges``, while
preserving:

  * All control / special / user-defined / byte tokens and every token ID
    referenced by ``tokenizer.ggml.*_token_id`` metadata keys (remapped cleanly
    to compacted IDs).
  * All 256 GPT-2 byte-level base tokens so UTF-8 byte fallback remains 100%
    lossless on unseen inputs.
  * All pure whitespace / indentation tokens (multi-space & newline runs).
  * Unbroken BPE merge-ancestor chains from single bytes up (supports both
    single-parent Qwen BPE tables and multi-parent Mistral 3 Tekken DAGs).
  * Tensor-Core-friendly vocabulary alignment (default multiple of 128).
  * Bit-exact untouched tensors streamed in 16 MiB chunks, and exact block-row
    slicing on quantized embedding/output matrices with zero requantization.

Modes:
  Inspect:   prune_vocab_gguf.py --inspect <model.gguf>
  Prune:     prune_vocab_gguf.py <src.gguf> <dst.gguf> --target-vocab 49152
               [--corpus-dir <path> ...] [--keep-scripts ascii|ascii+latin]
               [--map-out <remap.json>] [--backfill-out <backfill.json>]
  Self-test: prune_vocab_gguf.py --self-test
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import tempfile
import time
from collections import Counter
from dataclasses import dataclass
from typing import BinaryIO, Dict, Iterable, List, Optional, Sequence, Set, Tuple

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)
DEFAULT_ALIGNMENT = 32
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MiB streaming buffer

# GGUF metadata value type IDs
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

SCALAR_FMT: Dict[int, Tuple[str, int]] = {
    GGUF_TYPE_UINT8: ("<B", 1),
    GGUF_TYPE_INT8: ("<b", 1),
    GGUF_TYPE_UINT16: ("<H", 2),
    GGUF_TYPE_INT16: ("<h", 2),
    GGUF_TYPE_UINT32: ("<I", 4),
    GGUF_TYPE_INT32: ("<i", 4),
    GGUF_TYPE_FLOAT32: ("<f", 4),
    GGUF_TYPE_BOOL: ("<?", 1),
    GGUF_TYPE_UINT64: ("<Q", 8),
    GGUF_TYPE_INT64: ("<q", 8),
    GGUF_TYPE_FLOAT64: ("<d", 8),
}

# GGML tensor type -> (name, block_elems, block_bytes)
GGML_BLOCKS: Dict[int, Tuple[str, int, int]] = {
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
    20: ("IQ4_NL", 32, 18),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}

VOCAB_TENSOR_NAMES = {"token_embd.weight", "output.weight"}
TOKEN_ID_KV_SUFFIX = "_token_id"
CORPUS_EXTS = {
    ".rs", ".py", ".c", ".h", ".cu", ".cuh", ".cpp", ".hpp",
    ".ts", ".tsx", ".js", ".md", ".toml", ".yaml", ".yml", ".json", ".sh",
}


def _gpt2_maps() -> Tuple[Dict[int, str], Dict[str, int]]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    b2u = {b: chr(c) for b, c in zip(bs, cs)}
    u2b = {chr(c): b for b, c in zip(bs, cs)}
    return b2u, u2b


B2U, U2B = _gpt2_maps()


def align_up(offset: int, alignment: int) -> int:
    if alignment <= 1:
        return offset
    rem = offset % alignment
    return offset if rem == 0 else offset + (alignment - rem)


def read_exact(f: BinaryIO, n: int) -> bytes:
    buf = f.read(n)
    if len(buf) != n:
        raise EOFError(f"unexpected EOF: wanted {n} bytes, got {len(buf)}")
    return buf


def read_gguf_str(f: BinaryIO) -> bytes:
    (n,) = struct.unpack("<Q", read_exact(f, 8))
    return read_exact(f, n)


def write_gguf_str(f: BinaryIO, raw: bytes) -> None:
    f.write(struct.pack("<Q", len(raw)))
    f.write(raw)


def decode_gpt2_token(raw: bytes, token_type: int = 1) -> Tuple[str, object]:
    """Decode a GGUF GPT-2 byte-level BPE token into (kind, payload)."""
    s = raw.decode("utf-8", "replace")
    if token_type != 1:
        return ("special", s)
    if (s.startswith("<") and s.endswith(">")) or (s.startswith("[") and s.endswith("]")):
        return ("special_like", s)
    out = bytearray()
    for ch in s:
        if ch in U2B:
            out.append(U2B[ch])
        else:
            out.extend(ch.encode("utf-8"))
    try:
        return ("text", out.decode("utf-8"))
    except UnicodeDecodeError:
        return ("partial_utf8", bytes(out))


def classify_token(raw: bytes, token_type: int = 1) -> str:
    kind, val = decode_gpt2_token(raw, token_type)
    if kind == "special":
        return "special"
    if kind == "partial_utf8":
        return "partial_utf8"
    txt = str(val)
    if all(ord(c) < 128 for c in txt):
        return "ascii"
    if any(
        0x3000 <= ord(c) <= 0x9FFF
        or 0xAC00 <= ord(c) <= 0xD7AF
        or 0xF900 <= ord(c) <= 0xFAFF
        or 0x3400 <= ord(c) <= 0x4DBF
        for c in txt
    ):
        return "cjk"
    if any(0x0400 <= ord(c) <= 0x052F for c in txt):
        return "cyrillic"
    if any(0x0590 <= ord(c) <= 0x06FF or 0x0750 <= ord(c) <= 0x077F for c in txt):
        return "arabic_hebrew"
    if any(
        0x0900 <= ord(c) <= 0x109F
        or 0x0E00 <= ord(c) <= 0x0E7F
        or 0x1780 <= ord(c) <= 0x17FF
        for c in txt
    ):
        return "indic_se_asia"
    if any(ord(c) >= 0x1F000 or 0x2600 <= ord(c) <= 0x27BF for c in txt):
        return "emoji_sym"
    if any(0x00C0 <= ord(c) <= 0x024F or 0x1E00 <= ord(c) <= 0x1EFF for c in txt):
        return "latin_ext"
    return "other_unicode"


@dataclass
class KvRecord:
    key: str
    vtype: int
    raw_start: int
    raw_end: int
    parsed: object = None


@dataclass
class TensorInfo:
    name: str
    dims: Tuple[int, ...]
    ggml_type: int
    rel_offset: int
    span_bytes: int


@dataclass
class GgufIndex:
    version: int
    alignment: int
    data_start: int
    file_size: int
    kvs: List[KvRecord]
    tensors: List[TensorInfo]
    tokens: List[bytes]
    token_types: Optional[List[int]]
    scores: Optional[List[float]]
    merges: List[bytes]


def _skip_value(f: BinaryIO, vtype: int) -> None:
    if vtype == GGUF_TYPE_STRING:
        (n,) = struct.unpack("<Q", read_exact(f, 8))
        f.seek(n, os.SEEK_CUR)
    elif vtype == GGUF_TYPE_ARRAY:
        et, cnt = struct.unpack("<IQ", read_exact(f, 12))
        if et in SCALAR_FMT:
            f.seek(SCALAR_FMT[et][1] * cnt, os.SEEK_CUR)
        elif et == GGUF_TYPE_STRING:
            for _ in range(cnt):
                (n,) = struct.unpack("<Q", read_exact(f, 8))
                f.seek(n, os.SEEK_CUR)
        else:
            for _ in range(cnt):
                _skip_value(f, et)
    elif vtype in SCALAR_FMT:
        f.seek(SCALAR_FMT[vtype][1], os.SEEK_CUR)
    else:
        raise ValueError(f"unsupported GGUF KV type {vtype}")


def parse_gguf(path: str) -> GgufIndex:
    file_size = os.path.getsize(path)
    with open(path, "rb") as f:
        magic = read_exact(f, 4)
        if magic != GGUF_MAGIC:
            raise ValueError(f"not a GGUF file: magic={magic!r}")
        version, n_tensors, n_kv = struct.unpack("<IQQ", read_exact(f, 20))
        if version not in SUPPORTED_VERSIONS:
            raise ValueError(f"unsupported GGUF version {version}")

        kvs: List[KvRecord] = []
        alignment = DEFAULT_ALIGNMENT
        tokens: List[bytes] = []
        token_types: Optional[List[int]] = None
        scores: Optional[List[float]] = None
        merges: List[bytes] = []

        for _ in range(n_kv):
            raw_start = f.tell()
            key = read_gguf_str(f).decode("utf-8", "replace")
            (vtype,) = struct.unpack("<I", read_exact(f, 4))
            parsed: object = None
            if key == "general.alignment" and vtype in SCALAR_FMT:
                fmt, sz = SCALAR_FMT[vtype]
                alignment = int(struct.unpack(fmt, read_exact(f, sz))[0])
                parsed = alignment
            elif key == "tokenizer.ggml.tokens" and vtype == GGUF_TYPE_ARRAY:
                et, cnt = struct.unpack("<IQ", read_exact(f, 12))
                if et != GGUF_TYPE_STRING:
                    raise ValueError(f"unexpected tokens elem_type={et}")
                tokens = [read_gguf_str(f) for _ in range(cnt)]
            elif key == "tokenizer.ggml.token_type" and vtype == GGUF_TYPE_ARRAY:
                et, cnt = struct.unpack("<IQ", read_exact(f, 12))
                if et != GGUF_TYPE_INT32:
                    raise ValueError(f"unexpected token_type elem_type={et}")
                token_types = list(struct.unpack("<" + "i" * cnt, read_exact(f, 4 * cnt)))
            elif key == "tokenizer.ggml.scores" and vtype == GGUF_TYPE_ARRAY:
                et, cnt = struct.unpack("<IQ", read_exact(f, 12))
                if et != GGUF_TYPE_FLOAT32:
                    raise ValueError(f"unexpected scores elem_type={et}")
                scores = list(struct.unpack("<" + "f" * cnt, read_exact(f, 4 * cnt)))
            elif key == "tokenizer.ggml.merges" and vtype == GGUF_TYPE_ARRAY:
                et, cnt = struct.unpack("<IQ", read_exact(f, 12))
                if et != GGUF_TYPE_STRING:
                    raise ValueError(f"unexpected merges elem_type={et}")
                merges = [read_gguf_str(f) for _ in range(cnt)]
            elif key.startswith("tokenizer.ggml.") and key.endswith(TOKEN_ID_KV_SUFFIX) and vtype in SCALAR_FMT:
                fmt, sz = SCALAR_FMT[vtype]
                parsed = int(struct.unpack(fmt, read_exact(f, sz))[0])
            else:
                _skip_value(f, vtype)
            raw_end = f.tell()
            kvs.append(KvRecord(key=key, vtype=vtype, raw_start=raw_start, raw_end=raw_end, parsed=parsed))

        raw_tensors = []
        for _ in range(n_tensors):
            name = read_gguf_str(f).decode("utf-8", "replace")
            (nd,) = struct.unpack("<I", read_exact(f, 4))
            dims = struct.unpack("<" + "Q" * nd, read_exact(f, 8 * nd))
            ggml_type, rel_offset = struct.unpack("<IQ", read_exact(f, 12))
            raw_tensors.append((name, dims, ggml_type, rel_offset))

        data_start = align_up(f.tell(), alignment)
        by_off = sorted(raw_tensors, key=lambda t: t[3])
        span_map: Dict[str, int] = {}
        for i, (name, _dims, _gt, off) in enumerate(by_off):
            nxt = by_off[i + 1][3] if i + 1 < len(by_off) else (file_size - data_start)
            span_map[name] = nxt - off

        tensors = [
            TensorInfo(name=n, dims=d, ggml_type=g, rel_offset=o, span_bytes=span_map[n])
            for (n, d, g, o) in raw_tensors
        ]
    return GgufIndex(
        version=version,
        alignment=alignment,
        data_start=data_start,
        file_size=file_size,
        kvs=kvs,
        tensors=tensors,
        tokens=tokens,
        token_types=token_types,
        scores=scores,
        merges=merges,
    )


def calc_row_bytes(ne0: int, ggml_type: int) -> int:
    if ggml_type not in GGML_BLOCKS:
        raise ValueError(f"unsupported ggml_type={ggml_type} for row-wise vocab slicing")
    _name, blk_elems, blk_bytes = GGML_BLOCKS[ggml_type]
    if ne0 % blk_elems != 0:
        raise ValueError(f"ne0={ne0} not divisible by block_elems={blk_elems} for {_name}")
    return (ne0 // blk_elems) * blk_bytes


def scan_corpus_tokens(corpus_dirs: Sequence[str], tokens: Sequence[bytes]) -> Counter:
    """Fast substring/word occurrence counter over local code+docs corpus.

    Scores candidate vocabulary tokens by counting literal occurrences of their
    decoded UTF-8 text (stripping leading space) across corpus files. This is
    fast (pure stdlib, ~seconds on megabytes of code) and surfaces real domain
    tokens (e.g., Rust keywords/stdlib/crates) ahead of generic BPE frequency.
    """
    counts: Counter = Counter()
    if not corpus_dirs:
        return counts
    # Collect corpus word + identifier + punctuation n-gram frequencies
    word_counts: Counter = Counter()
    max_bytes = 24 * 1024 * 1024  # cap at 24 MiB of source text
    read_bytes = 0
    for root in corpus_dirs:
        if os.path.isfile(root):
            files = [root]
        else:
            files = []
            for dp, dns, fns in os.walk(root):
                dns[:] = [
                    d for d in dns
                    if d not in {".git", "target", "node_modules", "__pycache__", "build", ".venv", ".worktrees"}
                ]
                for fn in fns:
                    if os.path.splitext(fn)[1].lower() in CORPUS_EXTS:
                        files.append(os.path.join(dp, fn))
        for fp in files:
            if read_bytes >= max_bytes:
                break
            try:
                with open(fp, "r", encoding="utf-8", errors="ignore") as f:
                    text = f.read(256 * 1024)
            except OSError:
                continue
            read_bytes += len(text)
            # Split into rough pieces preserving whitespace runs and identifiers
            buf: List[str] = []
            mode = 0  # 1=alnum_, 2=ws, 3=other
            for ch in text:
                cm = 1 if (ch.isalnum() or ch == "_") else (2 if ch in " \t\n\r" else 3)
                if cm != mode and buf:
                    piece = "".join(buf)
                    word_counts[piece] += 1
                    buf.clear()
                buf.append(ch)
                mode = cm
            if buf:
                word_counts["".join(buf)] += 1

    # Map word_counts onto candidate tokens (match exact and leading-space forms)
    for tid, raw in enumerate(tokens):
        kind, val = decode_gpt2_token(raw, 1)
        if kind != "text":
            continue
        s = str(val)
        c = word_counts.get(s, 0)
        if s.startswith(" ") and len(s) > 1:
            c += word_counts.get(s[1:], 0)
        if c > 0:
            counts[tid] = c
    return counts


def select_pruned_vocab(
    idx: GgufIndex,
    target_vocab: int,
    keep_scripts: str = "ascii",
    corpus_dirs: Sequence[str] = (),
) -> Tuple[List[int], List[bytes], Dict[int, int], Counter]:
    """Select target_vocab token IDs with 100% unbroken BPE merge closure."""
    n_tok = len(idx.tokens)
    if target_vocab <= 0 or target_vocab > n_tok:
        raise ValueError(f"target_vocab={target_vocab} must be in (0, {n_tok}]")
    if target_vocab % 64 != 0:
        print(f"WARNING: target_vocab={target_vocab} is not a multiple of 64/128 (Tensor Core alignment)", file=sys.stderr)

    ttypes = idx.token_types if idx.token_types is not None else [1] * n_tok
    tok_to_id: Dict[bytes, int] = {t: i for i, t in enumerate(idx.tokens)}

    # Canonical earliest merge parent for each merged token (handles Tekken multi-parent DAGs)
    parents: Dict[bytes, Tuple[bytes, bytes]] = {}
    merge_rank: Dict[bytes, int] = {}
    for rank, m in enumerate(idx.merges):
        parts = m.split(b" ")
        if len(parts) != 2:
            continue
        a, b = parts
        ab = a + b
        if ab not in parents:
            parents[ab] = (a, b)
            merge_rank[ab] = rank

    # Mandatory IDs:
    #  1) All *_token_id KVs
    #  2) All token_type != 1 EXCEPT token_type == 5 (unused pad slots)
    #  3) All 256 single-byte GPT-2 tokens
    #  4) All pure whitespace/indentation tokens
    mandatory: Set[int] = set()
    for kv in idx.kvs:
        if kv.key.startswith("tokenizer.ggml.") and kv.key.endswith(TOKEN_ID_KV_SUFFIX) and isinstance(kv.parsed, int):
            if 0 <= kv.parsed < n_tok:
                mandatory.add(kv.parsed)

    allowed_scripts = {"ascii"} if keep_scripts == "ascii" else {"ascii", "latin_ext"}
    candidates: List[int] = []
    fallback_candidates: List[int] = []

    for tid, raw in enumerate(idx.tokens):
        tt = ttypes[tid]
        if tt != 1 and tt != 5:
            mandatory.add(tid)
            continue
        if tt == 5:
            # Unused pad slot — only keep if explicitly referenced by a KV (already handled)
            continue
        s = raw.decode("utf-8", "replace")
        if len(s) == 1 and s in U2B:
            mandatory.add(tid)
            continue
        kind, val = decode_gpt2_token(raw, tt)
        if kind == "text" and len(str(val)) > 0 and all(ch in " \t\n\r" for ch in str(val)):
            mandatory.add(tid)
            continue
        cls = classify_token(raw, tt)
        if cls in allowed_scripts:
            candidates.append(tid)
        else:
            fallback_candidates.append(tid)

    def ancestors_needed(seed_id: int, already: Set[int]) -> Set[int]:
        needed = {seed_id}
        stack = [idx.tokens[seed_id]]
        while stack:
            cur = stack.pop()
            if cur in parents:
                a, b = parents[cur]
                for p in (a, b):
                    pid = tok_to_id.get(p)
                    if pid is not None and pid not in already and pid not in needed:
                        needed.add(pid)
                        stack.append(p)
        return needed

    keep: Set[int] = set()
    for mid in sorted(mandatory):
        if mid not in keep:
            keep |= ancestors_needed(mid, keep)

    if len(keep) > target_vocab:
        raise ValueError(
            f"mandatory base + merge ancestors ({len(keep)}) exceeds target_vocab={target_vocab}"
        )

    corpus_counts = scan_corpus_tokens(corpus_dirs, idx.tokens) if corpus_dirs else Counter()

    # Sort candidates: if corpus provided, corpus-hit tokens first (by hits desc, then merge rank asc),
    # followed by remaining allowed-script tokens by BPE merge rank asc (highest pretraining frequency).
    def cand_sort_key(tid: int) -> Tuple[int, int, int]:
        hits = corpus_counts.get(tid, 0)
        rank = merge_rank.get(idx.tokens[tid], 10**9)
        return (0 if hits > 0 else 1, -hits, rank)

    ordered = sorted(candidates, key=cand_sort_key) + sorted(
        fallback_candidates, key=lambda tid: merge_rank.get(idx.tokens[tid], 10**9)
    )

    for tid in ordered:
        if len(keep) >= target_vocab:
            break
        if tid in keep:
            continue
        needed = ancestors_needed(tid, keep)
        if len(keep) + len(needed) <= target_vocab:
            keep |= needed

    # If exact target_vocab wasn't hit due to multi-ancestor jumps, top up with single-step leaves
    if len(keep) < target_vocab:
        for tid in range(n_tok):
            if len(keep) >= target_vocab:
                break
            if tid in keep:
                continue
            needed = ancestors_needed(tid, keep)
            if len(keep) + len(needed) <= target_vocab:
                keep |= needed

    kept_ids = sorted(keep)
    if len(kept_ids) != target_vocab:
        raise RuntimeError(f"could not reach exact target_vocab={target_vocab} (got {len(kept_ids)})")

    remap = {old_id: new_id for new_id, old_id in enumerate(kept_ids)}
    kept_bytes = {idx.tokens[i] for i in kept_ids}

    # Filter merges: keep rules where a, b, and a+b are all in kept_bytes
    pruned_merges: List[bytes] = []
    for m in idx.merges:
        parts = m.split(b" ")
        if len(parts) != 2:
            continue
        a, b = parts
        if a in kept_bytes and b in kept_bytes and (a + b) in kept_bytes:
            pruned_merges.append(m)

    # Verify every surviving non-mandatory, non-single-byte merged token has a valid merge rule
    producible = {idx.tokens[i] for i in mandatory if i in keep}
    for tid in kept_ids:
        raw = idx.tokens[tid]
        s = raw.decode("utf-8", "replace")
        if len(s) == 1 and s in U2B:
            producible.add(raw)
    merged_targets = {m.replace(b" ", b"", 1) for m in pruned_merges}
    missing_merges = 0
    for tid in kept_ids:
        raw = idx.tokens[tid]
        if raw in parents and raw not in merged_targets:
            missing_merges += 1
    if missing_merges > 0:
        raise RuntimeError(f"merge closure invariant violated: {missing_merges} orphan merged tokens")

    return kept_ids, pruned_merges, remap, corpus_counts


@dataclass
class PruneStats:
    src_bytes: int
    dst_bytes: int
    saved_bytes: int
    old_vocab: int
    new_vocab: int
    old_merges: int
    new_merges: int
    sliced_tensors: List[str]


def write_pruned_gguf(
    src_path: str,
    dst_path: str,
    idx: GgufIndex,
    kept_ids: List[int],
    pruned_merges: List[bytes],
    remap: Dict[int, int],
) -> PruneStats:
    old_vocab = len(idx.tokens)
    new_vocab = len(kept_ids)

    # Validate sliced tensors up front
    row_bytes_map: Dict[str, int] = {}
    new_tensor_sizes: Dict[str, int] = {}
    for t in idx.tensors:
        if t.name in VOCAB_TENSOR_NAMES:
            if len(t.dims) != 2 or t.dims[1] != old_vocab:
                raise ValueError(f"unexpected dims for {t.name}: {t.dims} (expected ne1={old_vocab})")
            rb = calc_row_bytes(t.dims[0], t.ggml_type)
            expected_min = rb * old_vocab
            if not (expected_min <= t.span_bytes < expected_min + idx.alignment):
                raise ValueError(
                    f"tensor {t.name} span={t.span_bytes} inconsistent with {old_vocab} * {rb} B"
                )
            row_bytes_map[t.name] = rb
            new_tensor_sizes[t.name] = rb * new_vocab
        else:
            new_tensor_sizes[t.name] = t.span_bytes

    # Compute new relative offsets
    new_offsets: Dict[str, int] = {}
    cur_off = 0
    for t in idx.tensors:
        cur_off = align_up(cur_off, idx.alignment)
        new_offsets[t.name] = cur_off
        cur_off += new_tensor_sizes[t.name]

    tmp_path = f"{dst_path}.tmp.{os.getpid()}"
    os.makedirs(os.path.dirname(os.path.abspath(dst_path)), exist_ok=True)
    buf = bytearray(CHUNK_BYTES)
    mv = memoryview(buf)

    try:
        with open(src_path, "rb") as fin, open(tmp_path, "wb") as fout:
            # 1. Header
            fout.write(GGUF_MAGIC)
            fout.write(struct.pack("<IQQ", idx.version, len(idx.tensors), len(idx.kvs)))

            # 2. Metadata KVs (verbatim copy for untouched keys, rewritten for tokenizer keys)
            for kv in idx.kvs:
                if kv.key == "tokenizer.ggml.tokens":
                    write_gguf_str(fout, kv.key.encode("utf-8"))
                    fout.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, new_vocab))
                    for old_id in kept_ids:
                        write_gguf_str(fout, idx.tokens[old_id])
                elif kv.key == "tokenizer.ggml.token_type" and idx.token_types is not None:
                    write_gguf_str(fout, kv.key.encode("utf-8"))
                    fout.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, new_vocab))
                    fout.write(struct.pack("<" + "i" * new_vocab, *(idx.token_types[i] for i in kept_ids)))
                elif kv.key == "tokenizer.ggml.scores" and idx.scores is not None:
                    write_gguf_str(fout, kv.key.encode("utf-8"))
                    fout.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_FLOAT32, new_vocab))
                    fout.write(struct.pack("<" + "f" * new_vocab, *(idx.scores[i] for i in kept_ids)))
                elif kv.key == "tokenizer.ggml.merges":
                    write_gguf_str(fout, kv.key.encode("utf-8"))
                    fout.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(pruned_merges)))
                    for m in pruned_merges:
                        write_gguf_str(fout, m)
                elif kv.key.startswith("tokenizer.ggml.") and kv.key.endswith(TOKEN_ID_KV_SUFFIX) and isinstance(kv.parsed, int):
                    new_id = remap[kv.parsed]
                    fmt, _sz = SCALAR_FMT[kv.vtype]
                    write_gguf_str(fout, kv.key.encode("utf-8"))
                    fout.write(struct.pack("<I", kv.vtype))
                    fout.write(struct.pack(fmt, new_id))
                else:
                    fin.seek(kv.raw_start)
                    remaining = kv.raw_end - kv.raw_start
                    while remaining > 0:
                        take = min(remaining, CHUNK_BYTES)
                        got = fin.readinto(mv[:take])
                        if got != take:
                            raise EOFError("short read copying KV")
                        fout.write(mv[:got])
                        remaining -= got

            # 3. Tensor info table
            for t in idx.tensors:
                write_gguf_str(fout, t.name.encode("utf-8"))
                dims = (t.dims[0], new_vocab) if t.name in VOCAB_TENSOR_NAMES else t.dims
                fout.write(struct.pack("<I", len(dims)))
                fout.write(struct.pack("<" + "Q" * len(dims), *dims))
                fout.write(struct.pack("<IQ", t.ggml_type, new_offsets[t.name]))

            # 4. Alignment pad before tensor data section
            new_data_start = align_up(fout.tell(), idx.alignment)
            pad = new_data_start - fout.tell()
            if pad:
                fout.write(b"\x00" * pad)

            # 5. Tensor data section
            for t in idx.tensors:
                target_pos = new_data_start + new_offsets[t.name]
                cur_pos = fout.tell()
                if target_pos > cur_pos:
                    fout.write(b"\x00" * (target_pos - cur_pos))
                src_abs = idx.data_start + t.rel_offset
                if t.name in VOCAB_TENSOR_NAMES:
                    rb = row_bytes_map[t.name]
                    # Read full source embedding tensor once (or seek row-by-row for giant files)
                    # Contiguous read into memory is ~300 MiB max and 100x faster than 49K seeks
                    fin.seek(src_abs)
                    raw_mat = read_exact(fin, rb * old_vocab)
                    out_chunk = bytearray()
                    for old_id in kept_ids:
                        s_off = old_id * rb
                        out_chunk.extend(raw_mat[s_off : s_off + rb])
                        if len(out_chunk) >= CHUNK_BYTES:
                            fout.write(out_chunk)
                            out_chunk.clear()
                    if out_chunk:
                        fout.write(out_chunk)
                else:
                    fin.seek(src_abs)
                    remaining = t.span_bytes
                    while remaining > 0:
                        take = min(remaining, CHUNK_BYTES)
                        got = fin.readinto(mv[:take])
                        if got != take:
                            raise EOFError(f"short read copying tensor {t.name}")
                        fout.write(mv[:got])
                        remaining -= got

            fout.flush()
            os.fsync(fout.fileno())
        os.chmod(tmp_path, 0o644)
        os.replace(tmp_path, dst_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise

    dst_size = os.path.getsize(dst_path)
    return PruneStats(
        src_bytes=idx.file_size,
        dst_bytes=dst_size,
        saved_bytes=idx.file_size - dst_size,
        old_vocab=old_vocab,
        new_vocab=new_vocab,
        old_merges=len(idx.merges),
        new_merges=len(pruned_merges),
        sliced_tensors=sorted(row_bytes_map.keys()),
    )


def cmd_inspect(path: str) -> None:
    idx = parse_gguf(path)
    n_tok = len(idx.tokens)
    ttypes = idx.token_types if idx.token_types is not None else [1] * n_tok

    total_data = sum(t.span_bytes for t in idx.tensors)
    emb_bytes = sum(t.span_bytes for t in idx.tensors if t.name in VOCAB_TENSOR_NAMES)
    print(f"FILE: {path} ({idx.file_size / (1024**3):.3f} GiB)")
    print(f"GGUF v{idx.version} | tensors={len(idx.tensors)} | vocab={n_tok:,} | merges={len(idx.merges):,}")
    for t in idx.tensors:
        if t.name in VOCAB_TENSOR_NAMES:
            gname = GGML_BLOCKS.get(t.ggml_type, (f"TYPE_{t.ggml_type}", 0, 0))[0]
            print(
                f"  {t.name:20s} dims={t.dims} type={gname}({t.ggml_type}) "
                f"{t.span_bytes / (1024**2):.2f} MiB ({100.0 * t.span_bytes / total_data:.2f}% of weights)"
            )

    cls_counts = Counter(classify_token(raw, ttypes[i]) for i, raw in enumerate(idx.tokens))
    print("Vocab script composition:")
    for k in ("ascii", "special", "partial_utf8", "cjk", "latin_ext", "cyrillic", "arabic_hebrew", "indic_se_asia", "emoji_sym", "other_unicode"):
        if cls_counts[k]:
            print(f"  {k:15s}: {cls_counts[k]:7,d} ({100.0 * cls_counts[k] / n_tok:5.1f}%)")

    print("Projected savings (exact row slicing):")
    for target in (32768, 49152, 65536):
        if target >= n_tok:
            continue
        new_emb = emb_bytes * (target / n_tok)
        saved = emb_bytes - new_emb
        new_total = total_data - saved
        bw_gain = (total_data / new_total - 1.0) * 100.0
        print(
            f"  V={target:6,d}: emb {emb_bytes/(1024**2):.1f} -> {new_emb/(1024**2):.1f} MiB "
            f"(save {saved/(1024**2):.1f} MiB / {100*saved/total_data:.1f}% total; "
            f"batch=1 weight-BW headroom +{bw_gain:.1f}%)"
        )


def cmd_self_test() -> None:
    """Build a tiny synthetic GGUF v3, prune 512 -> 320, verify bit-exact rows & remapping."""
    with tempfile.TemporaryDirectory() as td:
        src = os.path.join(td, "src.gguf")
        dst = os.path.join(td, "dst.gguf")
        n_embd = 32
        old_vocab = 512
        # Build synthetic vocab: 0..2 special, 3..258 base bytes, 259..383 ascii merges, 384..511 cjk merges
        toks: List[bytes] = [b"<unk>", b"<s>", b"</s>"]
        ttypes: List[int] = [3, 3, 3]
        merges: List[bytes] = []
        for b in range(256):
            toks.append(B2U[b].encode("utf-8"))
            ttypes.append(1)
        # Add 125 ASCII 2-byte merged tokens ("aa", "ab", ...)
        a_u = B2U[ord("a")].encode("utf-8")
        for i in range(125):
            ch = B2U[ord("a") + (i % 26)].encode("utf-8")
            # Build chained merges so we test ancestor closure
            if i < 26:
                tok = a_u + ch
                merges.append(a_u + b" " + ch)
            else:
                prev = toks[259 + (i - 26)]
                tok = prev + ch
                merges.append(prev + b" " + ch)
            toks.append(tok)
            ttypes.append(1)
        # Fill remaining up to 512 with synthetic CJK tokens
        while len(toks) < old_vocab:
            idx_c = len(toks) - 384
            ch_bytes = chr(0x4E00 + idx_c).encode("utf-8")
            g = "".join(B2U[b] for b in ch_bytes).encode("utf-8")
            toks.append(g)
            ttypes.append(1)

        with open(src, "wb") as f:
            f.write(GGUF_MAGIC)
            f.write(struct.pack("<IQQ", 3, 2, 7))
            # KVs
            write_gguf_str(f, b"general.alignment")
            f.write(struct.pack("<II", GGUF_TYPE_UINT32, 32))
            write_gguf_str(f, b"tokenizer.ggml.bos_token_id")
            f.write(struct.pack("<II", GGUF_TYPE_UINT32, 1))
            write_gguf_str(f, b"tokenizer.ggml.eos_token_id")
            f.write(struct.pack("<II", GGUF_TYPE_UINT32, 2))
            write_gguf_str(f, b"tokenizer.ggml.tokens")
            f.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, old_vocab))
            for t in toks:
                write_gguf_str(f, t)
            write_gguf_str(f, b"tokenizer.ggml.token_type")
            f.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_INT32, old_vocab))
            f.write(struct.pack("<" + "i" * old_vocab, *ttypes))
            write_gguf_str(f, b"tokenizer.ggml.merges")
            f.write(struct.pack("<IIQ", GGUF_TYPE_ARRAY, GGUF_TYPE_STRING, len(merges)))
            for m in merges:
                write_gguf_str(f, m)
            write_gguf_str(f, b"general.name")
            f.write(struct.pack("<I", GGUF_TYPE_STRING))
            write_gguf_str(f, b"synthetic-self-test")

            emb_bytes = old_vocab * n_embd * 4  # F32
            other_off = align_up(emb_bytes, 32)
            # Tensor 0: token_embd.weight [32, 512] F32
            write_gguf_str(f, b"token_embd.weight")
            f.write(struct.pack("<IQQIQ", 2, n_embd, old_vocab, 0, 0))
            # Tensor 1: blk.0.attn_norm.weight [32] F32
            write_gguf_str(f, b"blk.0.attn_norm.weight")
            f.write(struct.pack("<IQIQ", 1, n_embd, 0, other_off))

            pad = align_up(f.tell(), 32) - f.tell()
            if pad:
                f.write(b"\x00" * pad)
            # Write unique row marker = float(row_id) across each row
            for r in range(old_vocab):
                f.write(struct.pack("<" + "f" * n_embd, *([float(r)] * n_embd)))
            f.write(struct.pack("<" + "f" * n_embd, *([42.5] * n_embd)))

        idx = parse_gguf(src)
        kept, p_merges, remap, _ = select_pruned_vocab(idx, target_vocab=320, keep_scripts="ascii")
        stats = write_pruned_gguf(src, dst, idx, kept, p_merges, remap)
        out_idx = parse_gguf(dst)
        assert len(out_idx.tokens) == 320, len(out_idx.tokens)
        assert out_idx.tensors[0].dims == (n_embd, 320), out_idx.tensors[0].dims
        # Verify row contents match kept old IDs bit-for-bit
        with open(dst, "rb") as f:
            f.seek(out_idx.data_start + out_idx.tensors[0].rel_offset)
            for new_id, old_id in enumerate(kept):
                row = struct.unpack("<" + "f" * n_embd, read_exact(f, n_embd * 4))
                assert row[0] == float(old_id), f"row {new_id}: expected {old_id}, got {row[0]}"
            f.seek(out_idx.data_start + out_idx.tensors[1].rel_offset)
            norm = struct.unpack("<" + "f" * n_embd, read_exact(f, n_embd * 4))
            assert norm[0] == 42.5
        print(f"SELF-TEST PASSED: {stats}")


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Merge-safe GGUF v2/v3 vocabulary pruner.")
    ap.add_argument("source", nargs="?", help="Source GGUF path")
    ap.add_argument("output", nargs="?", help="Output pruned GGUF path")
    ap.add_argument("--inspect", metavar="GGUF", help="Inspect vocab composition and projected savings")
    ap.add_argument("--self-test", action="store_true", help="Run synthetic round-trip self-test")
    ap.add_argument("--target-vocab", type=int, default=49152, help="Target vocab size (multiple of 128 recommended)")
    ap.add_argument("--keep-scripts", choices=("ascii", "ascii+latin"), default="ascii")
    ap.add_argument("--corpus-dir", action="append", default=[], help="Optional corpus dir/file to prioritize domain tokens")
    ap.add_argument("--map-out", help="Write old_id -> new_id JSON remap file")
    ap.add_argument("--backfill-out", help="Write under-represented surviving tokens JSON for LoRA backfill")
    ap.add_argument("--min-corpus-hits", type=int, default=50, help="Threshold for --backfill-out report")
    args = ap.parse_args(argv)

    if args.self_test:
        cmd_self_test()
        return 0
    if args.inspect:
        cmd_inspect(args.inspect)
        return 0
    if not args.source or not args.output:
        ap.error("provide <source.gguf> <output.gguf>, or --inspect, or --self-test")

    t0 = time.monotonic()
    idx = parse_gguf(args.source)
    kept_ids, pruned_merges, remap, corpus_counts = select_pruned_vocab(
        idx,
        target_vocab=args.target_vocab,
        keep_scripts=args.keep_scripts,
        corpus_dirs=args.corpus_dir,
    )
    stats = write_pruned_gguf(args.source, args.output, idx, kept_ids, pruned_merges, remap)
    dt = time.monotonic() - t0

    if args.map_out:
        with open(args.map_out, "w", encoding="utf-8") as mf:
            json.dump(
                {
                    "old_vocab": len(idx.tokens),
                    "new_vocab": len(kept_ids),
                    "kept_old_ids": kept_ids,
                },
                mf,
            )

    if args.backfill_out:
        under = []
        ttypes = idx.token_types if idx.token_types is not None else [1] * len(idx.tokens)
        for new_id, old_id in enumerate(kept_ids):
            if ttypes[old_id] != 1:
                continue
            hits = corpus_counts.get(old_id, 0)
            if hits < args.min_corpus_hits:
                _k, val = decode_gpt2_token(idx.tokens[old_id], 1)
                under.append({"new_id": new_id, "old_id": old_id, "hits": hits, "token": str(val)})
        with open(args.backfill_out, "w", encoding="utf-8") as bf:
            json.dump(
                {
                    "min_corpus_hits": args.min_corpus_hits,
                    "under_represented_count": len(under),
                    "total_surviving_vocab": len(kept_ids),
                    "tokens": under,
                },
                bf,
                indent=2,
            )

    print(
        f"PRUNED {args.source} -> {args.output} in {dt:.2f}s | "
        f"vocab {stats.old_vocab:,} -> {stats.new_vocab:,} | "
        f"merges {stats.old_merges:,} -> {stats.new_merges:,} | "
        f"size {stats.src_bytes/(1024**2):.1f} -> {stats.dst_bytes/(1024**2):.1f} MiB "
        f"(saved {stats.saved_bytes/(1024**2):.1f} MiB) | sliced={stats.sliced_tensors}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
