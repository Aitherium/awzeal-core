"""Tests for LOP3-NET Zero-VRAM Compiled Logic-Gate Engine (`tools/lop3_gate_compiler.py`,
`src/cuda/awzeal_lop3_gate.cuh`, `src/cpu/awzeal_vpternlog_gate.h`, `tests/test_lop3_gate.cu`).
"""
from __future__ import annotations

import ctypes
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS_DIR = _REPO_ROOT / "tools"
if str(_TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLS_DIR))

import lop3_gate_compiler as lgc  # noqa: E402


def _find_cuda_tool(name: str) -> str:
    direct = Path("/usr/local/cuda/bin") / name
    if direct.exists():
        return str(direct)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(f"CUDA tool {name!r} not found")


def _cpu_supports_avx512f() -> bool:
    try:
        return "avx512f" in Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False


def _gpu_free_mib() -> int:
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            check=True,
        )
        return int(proc.stdout.strip().splitlines()[0].strip())
    except Exception:
        return 0


def _parse_readelf_sections(so_path: Path) -> dict[str, int]:
    proc = subprocess.run(["readelf", "-SW", str(so_path)], capture_output=True, text=True, check=True)
    sizes: dict[str, int] = {}
    for line in proc.stdout.splitlines():
        m = re.match(
            r"^\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+[0-9a-fA-F]+\s+[0-9a-fA-F]+\s+([0-9a-fA-F]+)\s+",
            line,
        )
        if m:
            sizes[m.group(1)] = int(m.group(2), 16)
    return sizes


def _split_sass_functions(sass_text: str) -> dict[str, str]:
    """Split `cuobjdump --dump-sass` output into `{function_name: body_text}`."""
    funcs: dict[str, list[str]] = {}
    current: str | None = None
    for line in sass_text.splitlines():
        m = re.match(r"^\s*Function\s*:\s*(\S+)", line)
        if m:
            current = m.group(1)
            funcs[current] = []
            continue
        if current is not None:
            funcs[current].append(line)
    return {k: "\n".join(v) for k, v in funcs.items()}


def test_all_256_lop3_truth_tables_and_ptq1_3plane_cpu_parity(tmp_path: Path) -> None:
    tt = lgc.build_lop3_truth_table()
    assert tt.shape == (256, 8)
    templates = lgc.synthesize_lop3_c_templates()
    assert len(templates) == 256

    wrapper_c = tmp_path / "wrap_lop3.c"
    wrapper_so = tmp_path / "libwrap_lop3.so"
    wrapper_c.write_text(
        '#include "cpu/awzeal_vpternlog_gate.h"\n'
        "uint32_t run_lop3(uint32_t a, uint32_t b, uint32_t c, uint32_t imm8) {\n"
        "    return awzeal_lop3_eval_scalar_u32(a, b, c, imm8);\n"
        "}\n"
        "uint32_t run_ptq1_valid(uint32_t p, uint32_t n, uint32_t z) {\n"
        "    return awzeal_ptq1_3plane_valid_cpu(p, n, z);\n"
        "}\n"
        "int32_t run_ptq1_dot(uint32_t p, uint32_t n, uint32_t asgn) {\n"
        "    return awzeal_ptq1_3plane_dot32_cpu(p, n, asgn);\n"
        "}\n"
        "uint32_t run_ptq1_u2_pos(uint32_t uhi, uint32_t ulo, uint32_t asgn) {\n"
        "    return awzeal_ptq1_u2_unpack_pos_cpu(uhi, ulo, asgn);\n"
        "}\n"
        "uint32_t run_ptq1_u2_neg(uint32_t uhi, uint32_t ulo, uint32_t asgn) {\n"
        "    return awzeal_ptq1_u2_unpack_neg_cpu(uhi, ulo, asgn);\n"
        "}\n",
        encoding="utf-8",
    )
    subprocess.run(
        [
            "gcc", "-O3", "-std=c11", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
            f"-I{_REPO_ROOT / 'src'}", str(wrapper_c), "-o", str(wrapper_so),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(wrapper_so))
    lib.run_lop3.argtypes = [ctypes.c_uint32] * 4
    lib.run_lop3.restype = ctypes.c_uint32
    lib.run_ptq1_valid.argtypes = [ctypes.c_uint32] * 3
    lib.run_ptq1_valid.restype = ctypes.c_uint32
    lib.run_ptq1_dot.argtypes = [ctypes.c_uint32] * 3
    lib.run_ptq1_dot.restype = ctypes.c_int32
    lib.run_ptq1_u2_pos.argtypes = [ctypes.c_uint32] * 3
    lib.run_ptq1_u2_pos.restype = ctypes.c_uint32
    lib.run_ptq1_u2_neg.argtypes = [ctypes.c_uint32] * 3
    lib.run_ptq1_u2_neg.restype = ctypes.c_uint32

    a, b, c = 0xF0F0A55A, 0xCCCC3C69, 0xAAAA96C3
    for imm8 in range(256):
        py_val = lgc.lop3_eval_u32(a, b, c, imm8)
        c_val = int(lib.run_lop3(a, b, c, imm8))
        assert c_val == py_val, f"Mismatch on imm8=0x{imm8:02X}: C={c_val:#x} != Py={py_val:#x}"

    # Verify PTQ1_0 3-bitplane 1-instruction unpack & fault detection across 256 slices
    rng = np.random.default_rng(12345)
    for _ in range(256):
        trits = rng.integers(-1, 2, size=32)
        asgn = int(rng.integers(0, 2**32, dtype=np.uint64))
        p_pos = sum((1 << i) for i in range(32) if trits[i] == 1)
        p_neg = sum((1 << i) for i in range(32) if trits[i] == -1)
        p_zero = sum((1 << i) for i in range(32) if trits[i] == 0)
        assert int(lib.run_ptq1_valid(p_pos, p_neg, p_zero)) == 0xFFFFFFFF
        assert int(lib.run_ptq1_valid(p_pos ^ 0x10, p_neg, p_zero)) == (0xFFFFFFFF ^ 0x10)

        ref_dot = sum(int(trits[i]) * (-1 if ((asgn >> i) & 1) else 1) for i in range(32))
        assert int(lib.run_ptq1_dot(p_pos, p_neg, asgn)) == ref_dot
        u2_dot = bin(int(lib.run_ptq1_u2_pos(p_pos, p_zero, asgn))).count("1") - bin(
            int(lib.run_ptq1_u2_neg(p_pos, p_zero, asgn))
        ).count("1")
        assert u2_dot == ref_dot


def test_train_difflogic_net_and_codegen_parity(tmp_path: Path) -> None:
    """Train a fresh 3-input difflogic gate network and verify Python <-> C11 <-> AVX-512 parity."""
    X_train, y_train = lgc.make_thinkgate_dataset(n_samples=2048, seed=7001)
    res = lgc.train_difflogic_net(
        X_train,
        y_train,
        name="thinkgate_unit",
        n_inputs=16,
        layer_widths=[64, 64, 64, 32],  # 224 gates for fast unit test
        n_classes=2,
        task_type="multiclass",
        epochs=110,
        lr=0.10,
        batch_size=512,
        tau_start=1.2,
        tau_end=0.08,
        gumbel_scale=0.10,
        ste_start_frac=0.80,
        readout_temp=1.0,
        nontrivial_penalty=0.005,
        residual_bias=0.9,
        seed=7001,
        device="cpu",
    )
    assert res.loss_history[-1] < res.loss_history[0]
    assert res.discrete_acc >= 0.90, f"Expected >=90% discrete accuracy, got {res.discrete_acc:.4f}"
    assert res.net.nontrivial_gates >= 150

    # Emit standalone C code for this freshly trained net & compile into tmp_path
    c_body = lgc.emit_c_network_code(res.net, "unit_tg", include_avx512=True, static_inline=False)
    for forbidden in ("<stdio.h>", "<stdlib.h>", "<string.h>", "static const"):
        assert forbidden not in c_body

    c_src = (
        "#include <stdint.h>\n"
        "#if defined(__AVX512F__)\n#include <immintrin.h>\n#endif\n"
        "#define AWZEAL_XOR_U32(a, b) ((uint32_t)((a) ^ (b)))\n"
        "#define AWZEAL_AND_U32(a, b) ((uint32_t)((a) & (b)))\n"
        "#define AWZEAL_ANDNOT_U32(a, b) ((uint32_t)((~(a)) & (b)))\n"
        "#define AWZEAL_LOP3_U32(a, b, c, imm8) ( \\\n"
        "    ((((imm8) & 0x01u) ? ((~(a)) & (~(b)) & (~(c))) : 0u) | \\\n"
        "     (((imm8) & 0x02u) ? ((~(a)) & (~(b)) &   (c) ) : 0u) | \\\n"
        "     (((imm8) & 0x04u) ? ((~(a)) &   (b)  & (~(c))) : 0u) | \\\n"
        "     (((imm8) & 0x08u) ? ((~(a)) &   (b)  &   (c) ) : 0u) | \\\n"
        "     (((imm8) & 0x10u) ? (  (a)  & (~(b)) & (~(c))) : 0u) | \\\n"
        "     (((imm8) & 0x20u) ? (  (a)  & (~(b)) &   (c) ) : 0u) | \\\n"
        "     (((imm8) & 0x40u) ? (  (a)  &   (b)  & (~(c))) : 0u) | \\\n"
        "     (((imm8) & 0x80u) ? (  (a)  &   (b)  &   (c) ) : 0u)))\n"
        + c_body
    )
    c_file = tmp_path / "unit_tg.c"
    so_file = tmp_path / "libunit_tg.so"
    c_file.write_text(c_src, encoding="utf-8")
    subprocess.run(
        [
            "gcc", "-O3", "-std=c11", "-shared", "-fPIC",
            "-fno-asynchronous-unwind-tables", "-Wall", "-Wextra", "-Werror",
            str(c_file), "-o", str(so_file),
        ],
        check=True,
    )
    assert _parse_readelf_sections(so_file).get(".rodata", 0) == 0

    lib = ctypes.CDLL(str(so_file))
    lib.unit_tg_eval_u32.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.unit_tg_eval_u32.restype = ctypes.c_uint32

    rng = np.random.default_rng(4242)
    for _ in range(32):
        planes = [int(v) for v in rng.integers(0, 2**32, size=16, dtype=np.uint64)]
        _, _, py_preds = lgc.eval_compiled_net_bitpacked(res.net, planes)
        expected_mask = sum((int(py_preds[i]) << i) for i in range(32))
        c_arr = (ctypes.c_uint32 * 16)(*planes)
        c_mask = int(lib.unit_tg_eval_u32(c_arr))
        assert c_mask == expected_mask


def test_compiled_cpu_header_accuracy_zero_rodata_and_avx512(tmp_path: Path) -> None:
    """Verify `src/cpu/awzeal_vpternlog_gate.h` compiles cleanly (C11 & AVX-512), has 0 B .rodata,
    achieves high held-out accuracy, and maintains bit-exact parity across all 3 compiled nets.
    """
    driver_c = tmp_path / "cpu_gate_driver.c"
    driver_c.write_text(
        '#include "cpu/awzeal_vpternlog_gate.h"\n'
        "uint32_t tg_eval(const uint32_t x[16]) { return awzeal_lop3_thinkgate_eval_u32(x); }\n"
        "void tg_scores(const uint32_t x[16], uint8_t s[32][2], uint8_t p[32]) {\n"
        "    awzeal_lop3_thinkgate_eval_scores_u32(x, s, p);\n"
        "}\n"
        "void ep_eval(const uint32_t x[16], uint32_t out[8]) {\n"
        "    awzeal_lop3_expert_prefetch_eval_u32(x, out);\n"
        "}\n"
        "void ms_eval(const uint32_t x[16], uint32_t *lo, uint32_t *hi) {\n"
        "    awzeal_lop3_microsec_eval_u32(x, lo, hi);\n"
        "}\n"
        "void ms_scores(const uint32_t x[16], uint8_t s[32][4], uint8_t p[32]) {\n"
        "    awzeal_lop3_microsec_eval_scores_u32(x, s, p);\n"
        "}\n"
        "#if defined(__AVX512F__)\n"
        "void tg_avx512(const uint32_t in_p[256], uint32_t out_m[16]) {\n"
        "    __m512i x[16];\n"
        "    for (int i = 0; i < 16; ++i) x[i] = _mm512_loadu_si512((const void *)(in_p + i * 16));\n"
        "    __m512i v = awzeal_lop3_thinkgate_eval_avx512(x);\n"
        "    _mm512_storeu_si512((void *)out_m, v);\n"
        "}\n"
        "void ep_avx512(const uint32_t in_p[256], uint32_t out_m[8 * 16]) {\n"
        "    __m512i x[16], om[8];\n"
        "    for (int i = 0; i < 16; ++i) x[i] = _mm512_loadu_si512((const void *)(in_p + i * 16));\n"
        "    awzeal_lop3_expert_prefetch_eval_avx512(x, om);\n"
        "    for (int e = 0; e < 8; ++e) _mm512_storeu_si512((void *)(out_m + e * 16), om[e]);\n"
        "}\n"
        "#endif\n",
        encoding="utf-8",
    )

    so_c11 = tmp_path / "libcpu_gates_c11.so"
    subprocess.run(
        [
            "gcc", "-O3", "-std=c11", "-shared", "-fPIC",
            "-fno-asynchronous-unwind-tables", "-Wall", "-Wextra", "-Werror",
            f"-I{_REPO_ROOT / 'src'}", str(driver_c), "-o", str(so_c11),
        ],
        check=True,
    )
    assert _parse_readelf_sections(so_c11).get(".rodata", 0) == 0

    lib = ctypes.CDLL(str(so_c11))
    lib.tg_eval.argtypes = [ctypes.POINTER(ctypes.c_uint32)]
    lib.tg_eval.restype = ctypes.c_uint32
    lib.tg_scores.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]
    lib.ep_eval.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
    lib.ms_eval.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.ms_scores.argtypes = [
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_uint8),
    ]

    # Held-out validation accuracy on ThinkGate, MoE Prefetch, and MicroSec
    X_tg, y_tg = lgc.make_thinkgate_dataset(n_samples=2048, seed=88801)
    tg_correct = 0
    for idx, tile in enumerate(lgc.pack_samples_to_bitplanes(X_tg)):
        c_in = (ctypes.c_uint32 * 16)(*tile)
        mask = int(lib.tg_eval(c_in))
        sc = (ctypes.c_uint8 * 64)()
        pr = (ctypes.c_uint8 * 32)()
        lib.tg_scores(c_in, sc, pr)
        for lane in range(32):
            pred = (mask >> lane) & 1
            assert pred == int(pr[lane]), "Bit-parallel CSA mask mismatch vs explicit scores"
            tg_correct += int(pred == int(y_tg[idx * 32 + lane]))
    assert tg_correct / len(y_tg) >= 0.90

    X_ep, y_ep = lgc.make_expert_prefetch_dataset(n_samples=2048, seed=88802)
    ep_correct = 0
    for idx, tile in enumerate(lgc.pack_samples_to_bitplanes(X_ep)):
        c_in = (ctypes.c_uint32 * 16)(*tile)
        out8 = (ctypes.c_uint32 * 8)()
        lib.ep_eval(c_in, out8)
        for lane in range(32):
            for e in range(8):
                pred = (int(out8[e]) >> lane) & 1
                ep_correct += int(pred == int(y_ep[idx * 32 + lane, e]))
    assert ep_correct / y_ep.size >= 0.85

    X_ms, y_ms = lgc.make_microsec_dataset(n_samples=2048, seed=88803)
    ms_correct = 0
    for idx, tile in enumerate(lgc.pack_samples_to_bitplanes(X_ms)):
        c_in = (ctypes.c_uint32 * 16)(*tile)
        lo, hi = ctypes.c_uint32(0), ctypes.c_uint32(0)
        lib.ms_eval(c_in, ctypes.byref(lo), ctypes.byref(hi))
        sc = (ctypes.c_uint8 * 128)()
        pr = (ctypes.c_uint8 * 32)()
        lib.ms_scores(c_in, sc, pr)
        for lane in range(32):
            pred = (((hi.value >> lane) & 1) << 1) | ((lo.value >> lane) & 1)
            assert pred == int(pr[lane])
            ms_correct += int(pred == int(y_ms[idx * 32 + lane]))
    assert ms_correct / len(y_ms) >= 0.88

    # AVX-512F hardware VPTERNLOGD compilation, disassembly, and 512-lane bit-exact parity
    if _cpu_supports_avx512f():
        so_avx = tmp_path / "libcpu_gates_avx512.so"
        subprocess.run(
            [
                "gcc", "-O3", "-std=c11", "-mavx512f", "-shared", "-fPIC",
                "-fno-asynchronous-unwind-tables", "-Wall", "-Wextra", "-Werror",
                f"-I{_REPO_ROOT / 'src'}", str(driver_c), "-o", str(so_avx),
            ],
            check=True,
        )
        dis_tg = subprocess.run(
            ["objdump", "-d", "--disassemble=tg_avx512", str(so_avx)],
            capture_output=True, text=True, check=True,
        ).stdout
        vptern_tg = len(re.findall(r"\bvpternlogd\b", dis_tg))
        assert vptern_tg >= 256, f"Expected >=256 vpternlogd ops in tg_avx512, got {vptern_tg}"
        assert ".rodata" not in dis_tg and "(%rip)" not in dis_tg

        lib_avx = ctypes.CDLL(str(so_avx))
        lib_avx.tg_avx512.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]
        lib_avx.ep_avx512.argtypes = [ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32)]

        rng = np.random.default_rng(512512)
        in_p = (ctypes.c_uint32 * 256)()
        exp_tg = []
        exp_ep = [[] for _ in range(8)]
        for w in range(16):
            tile = [int(v) for v in rng.integers(0, 2**32, size=16, dtype=np.uint64)]
            for f in range(16):
                in_p[f * 16 + w] = tile[f]
            c_in = (ctypes.c_uint32 * 16)(*tile)
            exp_tg.append(int(lib.tg_eval(c_in)))
            o8 = (ctypes.c_uint32 * 8)()
            lib.ep_eval(c_in, o8)
            for e in range(8):
                exp_ep[e].append(int(o8[e]))

        out_tg = (ctypes.c_uint32 * 16)()
        out_ep = (ctypes.c_uint32 * (8 * 16))()
        lib_avx.tg_avx512(in_p, out_tg)
        lib_avx.ep_avx512(in_p, out_ep)
        assert list(out_tg) == exp_tg
        for e in range(8):
            assert list(out_ep[e * 16 : (e + 1) * 16]) == exp_ep[e]


def test_cuda_nvcc_compile_ptx_and_sass_lop3_zero_ldg(tmp_path: Path) -> None:
    """Compile `tests/test_lop3_gate.cu` for Blackwell `sm_120` (0 errors, 0 warnings),
    prove inline PTX `lop3.b32`, and inspect `cuobjdump --dump-sass` asserting >=256 `LOP3.LUT`
    instructions and 0 `LDG` weight loads inside the compiled gate bodies.
    """
    nvcc = _find_cuda_tool("nvcc")
    cuobjdump = _find_cuda_tool("cuobjdump")
    src_cu = _REPO_ROOT / "tests" / "test_lop3_gate.cu"
    out_bin = tmp_path / "test_lop3_gate"
    out_ptx = tmp_path / "test_lop3_gate.ptx"

    # 1. Compile binary with 0 errors and 0 warnings
    build = subprocess.run(
        [
            nvcc, "-O3", "-std=c++17",
            "-gencode", "arch=compute_120,code=sm_120",
            f"-I{_REPO_ROOT / 'src'}",
            str(src_cu), "-o", str(out_bin),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert build.returncode == 0, f"nvcc failed:\n{build.stderr}\n{build.stdout}"
    assert "warning:" not in build.stderr.lower(), f"nvcc produced warnings:\n{build.stderr}"

    # 2. Emit PTX and verify inline `lop3.b32`
    ptx_build = subprocess.run(
        [
            nvcc, "-O3", "-std=c++17", "--ptx",
            "-arch=compute_120",
            f"-I{_REPO_ROOT / 'src'}",
            str(src_cu), "-o", str(out_ptx),
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert ptx_build.returncode == 0
    ptx_text = out_ptx.read_text(encoding="utf-8")
    assert len(re.findall(r"\blop3\.b32\b", ptx_text)) >= 600

    # 3. Inspect Blackwell `sm_120` SASS via `cuobjdump --dump-sass`
    sass_proc = subprocess.run(
        [cuobjdump, "--dump-sass", str(out_bin)],
        capture_output=True,
        text=True,
        check=True,
    )
    funcs = _split_sass_functions(sass_proc.stdout)

    def _find_fn(substr: str) -> tuple[str, str]:
        for name, body in funcs.items():
            if substr in name:
                return name, body
        raise AssertionError(f"SASS symbol matching {substr!r} not found in {sorted(funcs.keys())}")

    # Verify strictly 0-LDG register-passed gate body kernels (0 LDG, 0 LDL, 0 STL, >=256 LOP3.LUT!)
    for sym, min_lop3 in (
        ("awzeal_lop3_thinkgate_reg_kernel", 256),
        ("awzeal_lop3_expert_prefetch_reg_kernel", 256),
        ("awzeal_lop3_microsec_reg_kernel", 256),
    ):
        fn_name, body = _find_fn(sym)
        lop3_cnt = len(re.findall(r"\bLOP3\.LUT\b", body))
        ldg_cnt = len(re.findall(r"\bLDG(?:\.[A-Z0-9]+)?\b", body))
        ldl_cnt = len(re.findall(r"\bLDL(?:\.[A-Z0-9]+)?\b", body))
        stl_cnt = len(re.findall(r"\bSTL(?:\.[A-Z0-9]+)?\b", body))
        assert lop3_cnt >= min_lop3, f"{fn_name}: expected >={min_lop3} LOP3.LUT, got {lop3_cnt}"
        assert ldg_cnt == 0, f"{fn_name}: expected 0 LDG weight loads, got {ldg_cnt}"
        assert ldl_cnt == 0 and stl_cnt == 0, f"{fn_name}: expected 0 spills, got LDL={ldl_cnt} STL={stl_cnt}"

    # Verify production batched kernels: >= 256 LOP3.LUT, strictly <= 16 input LDGs (0 weight loads), 0 spills
    for sym, min_lop3 in (
        ("awzeal_lop3_thinkgate_eval_kernel", 256),
        ("awzeal_lop3_expert_prefetch_kernel", 256),
        ("awzeal_lop3_microsec_eval_kernel", 256),
    ):
        k_name, k_body = _find_fn(sym)
        k_lop3 = len(re.findall(r"\bLOP3\.LUT\b", k_body))
        k_ldg = len(re.findall(r"\bLDG(?:\.[A-Z0-9]+)?\b", k_body))
        k_ldl = len(re.findall(r"\bLDL(?:\.[A-Z0-9]+)?\b", k_body))
        assert k_lop3 >= min_lop3, f"{k_name}: expected >={min_lop3} LOP3.LUT, got {k_lop3}"
        assert k_ldg <= 16, f"{k_name}: expected <=16 input LDG loads (0 weight loads), got {k_ldg}"
        assert k_ldl == 0, f"{k_name}: expected 0 LDL register spills, got {k_ldl}"

    # 4. If GPU VRAM is free (>=512 MiB), execute live Blackwell binary & assert Gevals/s output
    if _gpu_free_mib() >= 512:
        run_proc = subprocess.run([str(out_bin)], capture_output=True, text=True, check=False)
        assert run_proc.returncode == 0, f"Live GPU run failed:\n{run_proc.stdout}\n{run_proc.stderr}"
        assert "ALL LOP3-NET ZERO-VRAM SILICON TESTS PASSED!" in run_proc.stdout
        assert "Gevals/s" in run_proc.stdout
