"""Python ctypes wrapper for native awzeal `nemochonk` (Mistral 5 MoE / AitherGale-95B) CPU engine."""
from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

# Info enum values matching src/cpu/awzeal_nemochonk.h
INFO_N_VOCAB = 0
INFO_N_CTX = 1
INFO_POS = 2
INFO_N_LAYER_ALL = 3
INFO_N_LAYER_NEXTN = 4
INFO_N_LAYER = 5
INFO_N_GDP = 6
INFO_N_MQA = 7
INFO_N_MOE = 8
INFO_N_DENSE_FFN = 9
INFO_N_EMBD = 10
INFO_N_EXPERT = 11
INFO_N_EXPERT_USED = 12
INFO_LB2_TENSORS = 13
INFO_LB2_PTQ1 = 14
INFO_LB2_PTQ2 = 15
INFO_LB2_MXFP4 = 16
INFO_LB2_PTQ2_A32 = 17
INFO_LB2_HADAMARD = 18
INFO_THREADS = 19
INFO_FILE_BYTES = 20
INFO_BOS = 21
INFO_EOS = 22
INFO_LB2_ALL_TENSORS = 23
INFO_LB2_ALL_PTQ1 = 24
INFO_LB2_ALL_PTQ2 = 25
INFO_LB2_ALL_MXFP4 = 26
INFO_LB2_ALL_PTQ2_A32 = 27


def _default_lib_path() -> Path:
    env = os.environ.get("AWZEAL_NEMOCHONK_LIB")
    if env:
        return Path(env)
    here = Path(__file__).resolve().parent.parent
    for cand in (
        here / "build" / "libawzeal_nemochonk.so",
        here / "build" / "libawzeal_nemochonk.dylib",
        Path("/opt/awzeal/out-bonsai/libawzeal_nemochonk.so"),
    ):
        if cand.exists():
            return cand
    return here / "build" / "libawzeal_nemochonk.so"


def _load_lib(lib_path: str | Path | None = None) -> ctypes.CDLL:
    path = Path(lib_path) if lib_path else _default_lib_path()
    lib = ctypes.CDLL(str(path))
    lib.awzeal_nc_load.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_nc_load.restype = ctypes.c_void_p
    lib.awzeal_nc_free.argtypes = [ctypes.c_void_p]
    lib.awzeal_nc_free.restype = None
    lib.awzeal_nc_reset.argtypes = [ctypes.c_void_p]
    lib.awzeal_nc_reset.restype = None
    lib.awzeal_nc_info.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.awzeal_nc_info.restype = ctypes.c_int64
    lib.awzeal_nc_eval.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_nc_eval.restype = ctypes.c_int
    lib.awzeal_nc_prof.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.awzeal_nc_prof.restype = ctypes.c_double
    lib.awzeal_nc_token_id.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
    lib.awzeal_nc_token_id.restype = ctypes.c_int
    lib.awzeal_nc_piece.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_nc_piece.restype = ctypes.c_int
    lib.awzeal_nc_tokenize.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.awzeal_nc_tokenize.restype = ctypes.c_int
    lib.awzeal_nc_format_chat.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
    ]
    lib.awzeal_nc_format_chat.restype = ctypes.c_int
    lib.awzeal_nc_expert_matvec.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.awzeal_nc_expert_matvec.restype = ctypes.c_int
    lib.awzeal_nc_selftest.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.awzeal_nc_selftest.restype = ctypes.c_int
    return lib


def run_selftest(lib_path: str | Path | None = None) -> tuple[bool, str]:
    lib = _load_lib(lib_path)
    buf = ctypes.create_string_buffer(512)
    rc = lib.awzeal_nc_selftest(buf, 512)
    return (rc == 0, buf.value.decode("utf-8", errors="replace"))


class NemochonkEngine:
    """Native CPU inference wrapper for `nemochonk` GGUFs (including TYPE_LB2_BIN v3 Hadamard)."""

    def __init__(
        self,
        model_path: str | Path,
        n_ctx: int = 2048,
        n_threads: int = 12,
        lib_path: str | Path | None = None,
    ) -> None:
        self._lib = _load_lib(lib_path)
        err = ctypes.create_string_buffer(512)
        ptr = self._lib.awzeal_nc_load(str(model_path).encode("utf-8"), int(n_ctx), int(n_threads), err, 512)
        if not ptr:
            raise RuntimeError(f"awzeal_nc_load failed: {err.value.decode('utf-8', errors='replace')}")
        self._ptr = ptr
        self.model_path = str(model_path)

    def close(self) -> None:
        if getattr(self, "_ptr", None):
            self._lib.awzeal_nc_free(self._ptr)
            self._ptr = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "NemochonkEngine":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def reset(self) -> None:
        self._lib.awzeal_nc_reset(self._ptr)

    def info(self) -> dict[str, int]:
        g = lambda k: int(self._lib.awzeal_nc_info(self._ptr, k))
        return {
            "n_vocab": g(INFO_N_VOCAB),
            "n_ctx": g(INFO_N_CTX),
            "pos": g(INFO_POS),
            "block_count": g(INFO_N_LAYER_ALL),
            "nextn_predict_layers": g(INFO_N_LAYER_NEXTN),
            "active_layers": g(INFO_N_LAYER),
            "n_gdp": g(INFO_N_GDP),
            "n_mqa": g(INFO_N_MQA),
            "n_moe": g(INFO_N_MOE),
            "n_dense_ffn": g(INFO_N_DENSE_FFN),
            "n_embd": g(INFO_N_EMBD),
            "n_expert": g(INFO_N_EXPERT),
            "n_expert_used": g(INFO_N_EXPERT_USED),
            "lb2_trunk_tensors": g(INFO_LB2_TENSORS),
            "lb2_all_tensors": g(INFO_LB2_ALL_TENSORS),
            "lb2_hadamard_128": g(INFO_LB2_HADAMARD),
            "lb2_all_ptq1": g(INFO_LB2_ALL_PTQ1),
            "lb2_all_ptq2": g(INFO_LB2_ALL_PTQ2),
            "lb2_all_ptq2_a32": g(INFO_LB2_ALL_PTQ2_A32),
            "lb2_all_mxfp4": g(INFO_LB2_ALL_MXFP4),
            "threads": g(INFO_THREADS),
            "file_bytes": g(INFO_FILE_BYTES),
            "bos_id": g(INFO_BOS),
            "eos_id": g(INFO_EOS),
        }

    def token_id(self, text: str) -> int:
        return int(self._lib.awzeal_nc_token_id(self._ptr, text.encode("utf-8")))

    def piece(self, tok_id: int) -> str:
        buf = ctypes.create_string_buffer(256)
        n = self._lib.awzeal_nc_piece(self._ptr, int(tok_id), buf, 256)
        if n < 0:
            return ""
        return buf.raw[:n].decode("utf-8", errors="replace")

    def tokenize(self, text: str, add_bos: bool = True, parse_special: bool = True) -> list[int]:
        raw = text.encode("utf-8")
        cap = max(len(raw) + 16, 256)
        out = (ctypes.c_int32 * cap)()
        n = self._lib.awzeal_nc_tokenize(self._ptr, raw, len(raw), int(add_bos), int(parse_special), out, cap)
        if n < 0:
            raise RuntimeError(f"awzeal_nc_tokenize failed ({n})")
        return [int(out[i]) for i in range(n)]

    def format_chat(
        self,
        user_prompt: str,
        system_prompt: str | None = None,
        reasoning_effort: str = "low",
    ) -> list[int]:
        cap = max(len(user_prompt) + (len(system_prompt) if system_prompt else 0) + 256, 512)
        out = (ctypes.c_int32 * cap)()
        n = self._lib.awzeal_nc_format_chat(
            self._ptr,
            system_prompt.encode("utf-8") if system_prompt else None,
            user_prompt.encode("utf-8"),
            reasoning_effort.encode("utf-8"),
            out,
            cap,
        )
        if n < 0:
            raise RuntimeError(f"awzeal_nc_format_chat failed ({n})")
        return [int(out[i]) for i in range(n)]

    def eval_logits(self, token_ids: list[int]) -> np.ndarray:
        n_vocab = int(self._lib.awzeal_nc_info(self._ptr, INFO_N_VOCAB))
        arr = (ctypes.c_int32 * len(token_ids))(*token_ids)
        logits = np.empty(n_vocab, dtype=np.float32)
        rc = self._lib.awzeal_nc_eval(
            self._ptr,
            arr,
            len(token_ids),
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if rc != 0:
            raise RuntimeError(f"awzeal_nc_eval failed ({rc})")
        return logits

    def expert_matvec(self, layer: int, which: int, expert: int, x: np.ndarray) -> tuple[int, np.ndarray]:
        xf = np.ascontiguousarray(x, dtype=np.float32)
        out_dim = 4096 if which == 0 else 768
        y = np.empty(out_dim, dtype=np.float32)
        fmt = self._lib.awzeal_nc_expert_matvec(
            self._ptr,
            int(layer),
            int(which),
            int(expert),
            xf.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            y.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        if fmt < 0:
            raise RuntimeError(f"awzeal_nc_expert_matvec failed ({fmt})")
        return int(fmt), y

    def generate(
        self,
        user_prompt: str,
        max_tokens: int = 128,
        system_prompt: str | None = None,
        reasoning_effort: str = "low",
        raw: bool = False,
    ) -> dict[str, Any]:
        self.reset()
        ids = (
            self.tokenize(user_prompt, add_bos=True, parse_special=True)
            if raw
            else self.format_chat(user_prompt, system_prompt=system_prompt, reasoning_effort=reasoning_effort)
        )
        eos_id = int(self._lib.awzeal_nc_info(self._ptr, INFO_EOS))
        t0 = time.perf_counter()
        logits = self.eval_logits(ids)
        ttft_ms = (time.perf_counter() - t0) * 1e3

        gen_ids: list[int] = []
        pieces: list[str] = []
        dec_ms = 0.0
        next_id = int(np.argmax(logits))
        for step in range(max_tokens):
            if next_id == eos_id:
                break
            gen_ids.append(next_id)
            pieces.append(self.piece(next_id))
            if step + 1 >= max_tokens:
                break
            td0 = time.perf_counter()
            logits = self.eval_logits([next_id])
            dec_ms += (time.perf_counter() - td0) * 1e3
            next_id = int(np.argmax(logits))

        dec_steps = max(len(gen_ids) - 1, 0)
        decode_tps = (dec_steps * 1000.0 / dec_ms) if (dec_steps > 0 and dec_ms > 0) else 0.0
        return {
            "prompt_tokens": len(ids),
            "generated_tokens": len(gen_ids),
            "ttft_ms": ttft_ms,
            "decode_ms": dec_ms,
            "decode_tps": decode_tps,
            "token_ids": gen_ids,
            "text": "".join(pieces),
        }
