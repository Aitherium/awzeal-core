#!/usr/bin/env python3
"""Offline boundary and negative regression tests for the native `superintelligence` engine.

Covers uncovered edge cases probed during Gate 2 review:
  1. Missing, empty, directory, truncated, bad-magic, corrupt-KV, and wrong-arch GGUFs fail closed.
  2. SWA window boundary (1024+ tokens) chunked prefill + batch_decode vs single-call logits parity.
  3. Exact `max_ctx=2048` boundary acceptance and `-100` overflow / `-200` invalid-slot fail-closed.
  4. `ModelLicenseRegistry` fail-closed status for `superintelligence-2..4` vs `superintelligence-1`.
"""
from __future__ import annotations

import ctypes
import os
import struct
import subprocess
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
LIB_PATH = REPO_ROOT / "build" / "libawzeal_superintelligence.so"
BIN_PATH = REPO_ROOT / "rust" / "awzeal-d" / "target" / "release" / "awzeal-d"
Q8_GGUF = Path(os.environ.get("AWZEAL_SI_Q8_GGUF", "/srv/aither-models/superintelligence-1/Superintelligence-1-Q8_0.gguf"))
AITHEROS_ROOT = Path(os.environ.get("AITHEROS_ROOT", "")) if os.environ.get("AITHEROS_ROOT") else Path("/nonexistent/aitheros")


def _load_c_lib() -> ctypes.CDLL:
    assert LIB_PATH.is_file(), f"Missing {LIB_PATH}; run `make superintelligence`"
    lib = ctypes.CDLL(str(LIB_PATH))
    lib.si_create.restype = ctypes.c_void_p
    lib.si_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.si_destroy.argtypes = [ctypes.c_void_p]
    for fn in ("si_n_vocab", "si_max_ctx", "si_n_slots", "si_sliding_window"):
        getattr(lib, fn).restype = ctypes.c_int64
        getattr(lib, fn).argtypes = [ctypes.c_void_p]
    lib.si_slot_pos.restype = ctypes.c_int
    lib.si_slot_pos.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.si_prefill_chunk.restype = ctypes.c_int
    lib.si_prefill_chunk.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.si_batch_decode.restype = ctypes.c_int
    lib.si_batch_decode.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_float),
    ]
    return lib


class TestSuperintelligenceBoundaries(unittest.TestCase):
    def test_01_fail_closed_bad_gguf_paths_and_headers(self) -> None:
        lib = _load_c_lib()
        err = ctypes.create_string_buffer(512)

        self.assertIsNone(lib.si_create(b"", 2048, 1, 1, err, 512))
        self.assertIn("empty", err.value.decode())

        self.assertIsNone(lib.si_create(b"/nonexistent/missing_si.gguf", 2048, 1, 1, err, 512))
        self.assertIsNone(lib.si_create(b"/tmp", 2048, 1, 1, err, 512))

        with tempfile.TemporaryDirectory(prefix="si_bad_") as td:
            td_p = Path(td)
            tiny = td_p / "tiny.gguf"
            tiny.write_bytes(b"GGUF\x03\x00\x00\x00")
            self.assertIsNone(lib.si_create(str(tiny).encode(), 2048, 1, 1, err, 512))

            bad_magic = td_p / "badmagic.gguf"
            bad_magic.write_bytes(b"NOPE" + b"\x00" * 64)
            self.assertIsNone(lib.si_create(str(bad_magic).encode(), 2048, 1, 1, err, 512))

            bad_kv = td_p / "badkv.gguf"
            bad_kv.write_bytes(struct.pack("<4sIQQ", b"GGUF", 3, 1, 999) + b"\x00" * 64)
            self.assertIsNone(lib.si_create(str(bad_kv).encode(), 2048, 1, 1, err, 512))

            bad_arch = td_p / "badarch.gguf"
            buf = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 0, 1))
            k = b"general.architecture"
            v = b"qwen4exp"
            buf.extend(struct.pack("<Q", len(k)) + k + struct.pack("<IQ", 8, len(v)) + v)
            buf.extend(b"\x00" * 32)
            bad_arch.write_bytes(bytes(buf))
            self.assertIsNone(lib.si_create(str(bad_arch).encode(), 2048, 1, 1, err, 512))
            self.assertIn("superintelligence", err.value.decode())

            if BIN_PATH.is_file():
                r = subprocess.run(
                    [str(BIN_PATH), "--gguf", str(bad_magic), "--disable-nvml"],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                self.assertNotEqual(r.returncode, 0)

    def test_02_swa_window_1024_crossing_and_max_ctx_2048_boundary(self) -> None:
        if not Q8_GGUF.is_file():
            self.skipTest(f"Missing {Q8_GGUF}")
        lib = _load_c_lib()
        err = ctypes.create_string_buffer(512)
        m = lib.si_create(str(Q8_GGUF).encode(), 2048, 2, 4, err, 512)
        self.assertTrue(m, f"si_create failed: {err.value.decode()}")
        try:
            nv = lib.si_n_vocab(m)
            logits_a = (ctypes.c_float * nv)()
            logits_b = (ctypes.c_float * nv)()

            # 1030 tokens crosses SWA window=1024; compare single prefill vs chunked prefill + decode
            seq = ([32006, 830, 1658, 292, 7225, 29901, 5642, 32007, 32010] + [15043, 3186, 29871, 29906] * 256)[:1030]
            c_seq = (ctypes.c_int32 * len(seq))(*seq)
            g_single = lib.si_prefill_chunk(m, 0, c_seq, 0, len(seq), 1, logits_a)
            self.assertGreaterEqual(g_single, 0)
            self.assertEqual(lib.si_slot_pos(m, 0), 1030)

            c_s1_a = (ctypes.c_int32 * 1020)(*seq[:1020])
            c_s1_b = (ctypes.c_int32 * 9)(*seq[1020:1029])
            self.assertEqual(lib.si_prefill_chunk(m, 1, c_s1_a, 0, 1020, 0, None), -1)
            self.assertEqual(lib.si_prefill_chunk(m, 1, c_s1_b, 1020, 9, 0, None), -1)

            slots = (ctypes.c_int32 * 1)(1)
            toks = (ctypes.c_int32 * 1)(seq[1029])
            poss = (ctypes.c_int32 * 1)(1029)
            out_g = (ctypes.c_int32 * 1)()
            self.assertEqual(lib.si_batch_decode(m, 1, slots, toks, poss, out_g, logits_b), 0)
            self.assertEqual(lib.si_slot_pos(m, 1), 1030)
            self.assertEqual(int(out_g[0]), g_single)
            max_diff = max(abs(float(logits_a[i]) - float(logits_b[i])) for i in range(nv))
            self.assertLess(max_diff, 1e-4)

            # Exact max_ctx=2048 boundary
            tail = ([15043, 3186] * 509)[:1018]
            c_tail = (ctypes.c_int32 * len(tail))(*tail)
            g_2048 = lib.si_prefill_chunk(m, 0, c_tail, 1030, 1018, 1, logits_a)
            self.assertGreaterEqual(g_2048, 0)
            self.assertEqual(lib.si_slot_pos(m, 0), 2048)

            # Overflow by 1 token fails closed with -100
            one = (ctypes.c_int32 * 1)(15043)
            self.assertEqual(lib.si_prefill_chunk(m, 0, one, 2048, 1, 1, logits_a), -100)
            self.assertEqual(
                lib.si_batch_decode(
                    m,
                    1,
                    (ctypes.c_int32 * 1)(0),
                    one,
                    (ctypes.c_int32 * 1)(2048),
                    out_g,
                    None,
                ),
                -100,
            )
            # Invalid slot / invalid n_toks fail closed with -200
            self.assertEqual(lib.si_prefill_chunk(m, 99, one, 0, 1, 1, None), -200)
            self.assertEqual(lib.si_prefill_chunk(m, 0, one, 0, 0, 1, None), -200)
            self.assertEqual(lib.si_slot_pos(m, 99), -1)
        finally:
            lib.si_destroy(m)

    def test_03_model_license_registry_fail_closed(self) -> None:
        lic_yaml = AITHEROS_ROOT / "config" / "model_licenses.yaml"
        if not lic_yaml.is_file():
            self.skipTest(f"Missing {lic_yaml}")
        try:
            import yaml  # noqa: F401
        except ImportError:
            self.skipTest("PyYAML not installed in current interpreter")
        import sys

        sys.path.insert(0, str(AITHEROS_ROOT))
        from lib.compliance.ModelLicenseRegistry import ModelLicenseRegistry

        reg = ModelLicenseRegistry(lic_yaml)
        for allowed in ("superintelligence-1", "superintelligence-1-q8", "aithercore-nano-73m"):
            info = reg.get_license(allowed)
            self.assertIsNotNone(info)
            self.assertTrue(reg.check_commercial_use(allowed))
            self.assertTrue(info.license_flags.get("redistribution_ok"))

        for denied in (
            "superintelligence-2",
            "superintelligence-3",
            "superintelligence-4",
            "aithercore-nano-152m",
            "aithercore-nano-349m",
            "aithercore-nano-1b",
        ):
            info = reg.get_license(denied)
            self.assertIsNotNone(info)
            self.assertFalse(reg.check_commercial_use(denied))
            self.assertFalse(info.license_flags.get("redistribution_ok"))
            self.assertIn("weights-unpublished", info.compliance_tags)


if __name__ == "__main__":
    unittest.main(verbosity=2)
