"""ref_parity.py -- CPU-only transformers reference for AitherBits-4B-Qwen35-PTQ1_0.gguf parity.

Reference = HF Qwen3.5-4B (FP32 compute on CPU) with the 96 PTQ1_0 FFN tensors from the GGUF
unpacked (trits * f16 scale) and inverse-rotated (W = W_rot @ H512), exactly like the Spark
bench_server / task-4487 verifier; every other weight stays the original HF BF16 value.

For each engine dump <p>.ids / <p>.logits (written by bz_cli BZ_DUMP):
  * teacher-forced: one forward over prompt + engine tokens; per generated position compare
    argmax and full-vocab logits against the engine row
  * free-running: HF greedy generate from the same prompt ids, compare token ids
No GPU is touched (run with no --device and CUDA_VISIBLE_DEVICES='').
"""
import json, struct, sys, time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/workspace")
import awzeal_qwen4_qat_cluster as qat  # noqa: E402
from transformers import AutoModelForCausalLM  # noqa: E402

torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 8)
MODEL_DIR = "/workspace/models/qwen35-4b"
GGUF = sys.argv[1]
DUMPS = sys.argv[2].split(",")


def build_inverse_luts():
    dec5 = np.zeros((256, 5), dtype=np.int8)
    for k, b in enumerate(qat._PTQ1_ENC5):
        t = k
        for j in (4, 3, 2, 1, 0):
            dec5[b, j] = (t % 3) - 1
            t //= 3
    dec4 = np.zeros((256, 4), dtype=np.int8)
    for k, b in enumerate(qat._PTQ1_ENC4):
        t = k
        for j in (3, 2, 1, 0):
            dec4[b, j] = (t % 3) - 1
            t //= 3
    return dec5, dec4


DEC5, DEC4 = build_inverse_luts()


def unpack_ptq1(M, K, raw):
    n_blk = (M * K) // 128
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(n_blk, 28)
    t = np.empty((n_blk, 128), dtype=np.int8)
    t[:, :80] = DEC5[arr[:, :16]].transpose(0, 2, 1).reshape(n_blk, 80)
    t[:, 80:120] = DEC5[arr[:, 16:24]].transpose(0, 2, 1).reshape(n_blk, 40)
    t[:, 120:128] = DEC4[arr[:, 24:26]].transpose(0, 2, 1).reshape(n_blk, 8)
    sc = arr[:, 26:28].copy().view(np.float16).reshape(M, K // 128)
    return t.reshape(M, K), sc


def read_ptq1(path):
    SC = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    out, had, align = {}, 512, 32
    with open(path, "rb") as f:
        assert f.read(4) == b"GGUF"
        _, nt, nkv = struct.unpack("<IQQ", f.read(20))

        def rs():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def rv(t):
            if t == 8:
                return rs()
            if t in SC:
                return f.read(SC[t])
            if t == 9:
                et, ln = struct.unpack("<IQ", f.read(12))
                if et in SC:
                    f.read(SC[et] * ln)
                else:
                    for _ in range(ln):
                        rv(et)

        for _ in range(nkv):
            k = rs()
            t = struct.unpack("<I", f.read(4))[0]
            v = rv(t)
            if k == "prism.hadamard.block_size":
                had = struct.unpack("<I", v)[0]
            if k == "general.alignment":
                align = struct.unpack("<I", v)[0]
        tl = []
        for _ in range(nt):
            nm = rs()
            nd = struct.unpack("<I", f.read(4))[0]
            dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
            tt, off = struct.unpack("<IQ", f.read(12))
            tl.append((nm, dims, tt, off))
        ds = ((f.tell() + align - 1) // align) * align
        for nm, dims, tt, off in tl:
            if tt == 143:
                ne = int(np.prod(dims))
                f.seek(ds + off)
                out[nm] = (dims, f.read((ne // 128) * 28))
    return out, had


t0 = time.monotonic()
ptq1, had = read_ptq1(GGUF)
assert len(ptq1) == 96, len(ptq1)
model = AutoModelForCausalLM.from_pretrained(MODEL_DIR, torch_dtype=torch.float32, local_files_only=True, use_kernels=False)
model.eval()
rep = 0
for li, layer in enumerate(model.model.layers):
    for proj, suf in (("gate_proj", "ffn_gate.weight"), ("up_proj", "ffn_up.weight"), ("down_proj", "ffn_down.weight")):
        dims, raw = ptq1[f"blk.{li}.{suf}"]
        K, M = dims
        tr, sc = unpack_ptq1(M, K, raw)
        w_rot = (torch.from_numpy(tr).float().view(M, K // 128, 128) * torch.from_numpy(sc.astype(np.float32)).unsqueeze(-1)).view(M, K)
        w = qat.fwht_last_dim(w_rot, had)
        mod = getattr(layer.mlp, proj)
        assert tuple(mod.weight.shape) == tuple(w.shape)
        mod.weight.data.copy_(w)
        rep += 1
print(f"[ref] loaded HF fp32 + {rep}/96 PTQ1_0 FFN (H{had}) in {time.monotonic()-t0:.1f}s", flush=True)

V = model.config.get_text_config().vocab_size if hasattr(model.config, "get_text_config") else model.config.vocab_size
results = []
for d in DUMPS:
    raw = np.fromfile(d + ".ids", dtype=np.int32)
    n_p = int(raw[0])
    prompt = raw[1 : 1 + n_p].tolist()
    gen = raw[1 + n_p :].tolist()
    eng = np.fromfile(d + ".logits", dtype=np.float32)
    vocab = eng.size // len(gen)
    eng = eng.reshape(len(gen), vocab)
    with torch.no_grad():
        seq = torch.tensor([prompt + gen[:-1]], dtype=torch.long)
        lg = model(input_ids=seq, use_cache=False).logits[0, n_p - 1 :, :vocab].float().numpy()
    assert lg.shape == eng.shape, (lg.shape, eng.shape)
    ref_arg = lg.argmax(-1)
    eng_arg = eng.argmax(-1)
    tf_agree = int((ref_arg == eng_arg).sum())
    diff = np.abs(lg - eng)
    top1_diff = np.abs(lg[np.arange(len(gen)), eng_arg] - eng[np.arange(len(gen)), eng_arg])
    with torch.no_grad():
        g = model.generate(torch.tensor([prompt]), max_new_tokens=len(gen), do_sample=False, use_cache=True)[0, n_p:].tolist()
    same = 0
    for a, b in zip(g, gen):
        if a != b:
            break
        same += 1
    r = {
        "dump": Path(d).name,
        "n_prompt": n_p,
        "n_gen": len(gen),
        "greedy_identical_prefix": same,
        "greedy_identical_all": same == len(gen) and len(g) >= len(gen),
        "teacher_forced_argmax_agree": f"{tf_agree}/{len(gen)}",
        "first_pos_max_abs_logit_diff_fullvocab": float(diff[0].max()),
        "max_abs_logit_diff_fullvocab_all_pos": float(diff.max()),
        "mean_abs_logit_diff": float(diff.mean()),
        "max_abs_top1_logit_diff": float(top1_diff.max()),
        "ref_ids_head": g[:16],
        "eng_ids_head": gen[:16],
    }
    if same < len(gen):
        r["first_divergence"] = {"pos": same, "ref": g[same] if same < len(g) else None, "eng": gen[same],
                                 "eng_top2_margin": float(np.sort(eng[same])[-1] - np.sort(eng[same])[-2])}
    print(json.dumps(r), flush=True)
    results.append(r)
Path(DUMPS[0]).with_name("parity_results.json").write_text(json.dumps(results, indent=1))
