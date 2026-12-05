# Build proof

The release tarball was extracted into an empty directory with no access to the original development tree and built as follows. Source identity:

- `git rev-parse v1.0.0:src` = `5b460cf21de7e6a29a5df3c04dd9d5caca397cd9`
- `git rev-parse v1.0.0:Makefile` = `7c05c8272421d76ea5c9eb318d43507a59285e65`

Later documentation-only commits do not change these hashes.

The CPU build is bit-reproducible. `libawzeal_bonsai.so` below has the same SHA-256 as the copy built independently from the same source and verified by a second reviewer (`555f8af1…`). The aarch64 CPU path was checked separately on GB10 against x86 (see `docs/benchmarks/raw/gb10-aitherbits-4b/aarch64_cpu_parity.log`). The CUDA builds are not, because `nvcc` output differs between runs; an independent rebuild matches the byte *sizes* below but not the SHA-256s.

| Step | Command | Result |
|---|---|---|
| CPU core, CLI, nitrous | `make cpu` (host gcc) | OK |
| CUDA, sm_120 + sm_121 | `make cuda CUDA_ARCHS="120 121"` in `nvidia/cuda:12.9.0-devel-ubuntu24.04`, `--network=none` | 8 of 8 libraries |
| TensorRT engines, sm_120 | `make trt` with TensorRT 10.13 headers and `libnvinfer.so.10` mounted read-only (not shipped) | 22 of 22 libraries |
| Reference impls | `make -C reference/l3pin test`; `pytest reference/kvtier` | `l3pin: all tests passed` / `18 passed in 0.27s` |
| Python | `python -m compileall python tools tests reference` | `compileall OK` |

## Artifacts

```
tarball: (release tarball of this source tree; see the Zenodo deposit for its SHA-256)
image:   docker.io/nvidia/cuda:12.9.0-devel-ubuntu24.04 sha256:f418bff454b1ac74a4d9d39279f2cf664fbb9b5d5f21de104b79745ea29bf2cb
gcc:     gcc (GCC) 11.5.0 20240719 (Red Hat 11.5.0-15)
--- artifacts (sha256  bytes  file)
66c901a19780a50fca17b210262708bd6f01c2fccc069b81d534e9e2469e4599  23520  awzeal-bench
eb38602db118d64a7a2db3923f48945093b46343dccb811d47ab05ebf08db557  18752  bz_cli
9c5b91abfeec0f19875f1d88aa9ab4071eea833333ff71c0fd24417c97e44377  1063240  libawzeal_a2f.so
ca55db7a6dc63af0f005387ff475136f70e9f0e213b57707abb0df67e75851f2  1099080  libawzeal_acestep.so
837ff31be617615d8cecfd7d9ac9504e222b034ab5045c762199c549ef4b78b4  1071304  libawzeal_act.so
cdb3123a787440952d69dcbeab66fcb68bdc3e6019d4bec62580c7ea9bd2f372  1153408  libawzeal_bio.so
555f8af1738a490bc1bdf374e0172d23a062c90d8716692adb6d48e4b7a3f6f0  102248  libawzeal_bonsai.so
6f8211ce20ba700b6bb4b441005647641234e72c41be9a8a33af0199cfda06dd  1180640  libawzeal_chatterbox_s3gen.so
8edd8b9a2ad6ce42f36708f62beac3201c85c44b026e859450fbc27d7ad99988  1267144  libawzeal_chatterbox_t3.so
d901bd2d67c628b117c0c5dbc483d8f123d906e8dd85fe633f5e28ae83f8dde8  1080120  libawzeal_codec.so
798d8834755632b1bc27b6aabd48766670d8712bf4999f9f2d4616d9fa353c35  3240272  libawzeal_cuda.so
a6b9dfa0a0a786be80be2e3493aff86c80f82aa0edaa2b32e311040f4c4a874a  1069072  libawzeal_doc.so
b2d35d474be6a9dee00ec8056909934d927ad7c153775823f728b89fffae8591  1336784  libawzeal_embed.so
fe7c4dc31a32aa9b4a363e4d1b95bc37b75627bcf02229fe0f71391d4a281fb3  1096824  libawzeal_flow.so
fde85e9980b3cfcfa04db6b4b6657c58e89139fde4f8c0fd796177594d053b17  1179416  libawzeal_gnn.so
f1c2675069c1d83f30a6861e6f8d1f9b9dca8c16335e859de94e2e4ba899b920  1075616  libawzeal_guard.so
ebf4e4a40b35af48bbefa44ed59e19dea0d55fbd2a1310011fd4f9e2d33d1fa2  1141584  libawzeal_kimodo.so
7c7df6a1fb03dc3a58a3ee8787413a3b4c30133f99f582905fab4ac8705e601d  1059832  libawzeal_kokoro.so
70a8408b74da594c247f78c2f23363a575f1ce8320630072835cdcb6a9960b04  1165816  libawzeal_mcts.so
86025c733fe718f2b9e23127fdc44add6346e608fa277d126508b1d612b963ea  25440  libawzeal_nitrous.so
5ad4662d8897e0c61276bdf4f4e2887cd0153dab2e2a12a904170bb8224bc6cd  1422552  libawzeal_phoneme.so
ad40c4f797784721deda047a48cee43423aa5d3ad7d7d40cfee7120b878a6165  1825832  libawzeal_qwen4_gguf.so
7824adda6ba192be42738c8e70bacda1e0a74b8c8a93cbed1b3ae1eb79e5d833  1421152  libawzeal_qwen4_moe.so
ab9a0253b2c3138d75454fd789f36b32add5e99378bc184d7ec1a0fe7547d563  2652776  libawzeal_qwen4_v2.so
7a46a96ac7f74f2f45246585cc9b076ad73b5e71422d764a9bfb5939a927b61c  1059056  libawzeal_rerank.so
ca7b0beb7e9fb33fd56d741db6815b5aa207d5c44359471de1d02d46e43cfd96  1128824  libawzeal_sana.so
9a295fc1b356313e52195ade3522f0c8d104f040898ef6a25df7d49028f098ed  1112896  libawzeal_seg.so
77e74bd5436cb13ccff9b5df2a53224a7ece94ab59cb31edc175e93b3f7bba72  1092696  libawzeal_spatial.so
38237952979157b93e8f3840c7692d20005c5b0ceccdd70da311ab68a2c4e0d4  1117456  libawzeal_stems.so
e566b80d4f3436a26739a5a173f9f0f26c48f7b73c7b458df8d593d58c3914fd  1133400  libawzeal_tabular.so
89df49de6d96129ff7e60de17d2f64088001ac347d3c324c883d895ac060e590  1075440  libawzeal_ts.so
e1ba531326ed5dde0b93c1effd14d8b0e8f6fafa802d55fd3e9d16395dadc7fd  1221184  libawzeal_whisper.so
7b5cfb190a861d092ca01cf0fb3ac98b26f15d887b8bfc7cbf5e4fbdc77151fa  1087688  libawzeal_worldengine.so
e2b444e72dfab7ddff49477b3c65dfb11773dfc1fed8a401986f3b03de73293b  1083664  libawzeal_worldmodel_trt.so
count: 34 artifacts
```

## D18: combined GPU runtime size (single architecture, sm_120)

```
2199872 /tmp/b/libawzeal_cuda.so
1189312 /tmp/b/libawzeal_embed.so
1131056 /tmp/b/libawzeal_whisper.so
total 4520240 bytes (4.31 MiB): LM + vision projector (inside libawzeal_cuda.so), embedder/MRL scorer, Whisper STT
```

## Functional CPU run of the freshly built core

This is a functional check, not a performance claim. It was measured on a shared host under load.

```
model       : /srv/aither-models/bonsai2-4b/Ternary-Bonsai-2-4B-PTQ1_0.gguf (905.56 MiB)
backend     : CPU (zero-libc C) | layers=32 embd=2560 vocab=248320 ctx=4096
cold_init   : 136.33 ms | host_arena_used=202.13 MiB
output      : The capital of France is Paris.

--- batch=1 metrics ---
prefill     : 25 tok in 1640.95 ms (15.24 tok/s)
ttft        : 1752.38 ms
decode_b1   : 7 tok in 676.41 ms (10.35 tok/s)
```
