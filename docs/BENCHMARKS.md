# Benchmark method

Rules for every number published in `README.md`:

1. **Raw log or it doesn't ship.** Each figure links to a file under `docs/benchmarks/raw/`. Each raw file's SHA-256 is listed below.
2. **Batch=1 per box.** Single-stream decode throughput is reported separately for each machine. An aggregate (multi-slot) figure is only ever printed next to the batch=1 figure from the same box and build.
3. **Decode excludes prefill.** `decode tok/s = (completion_tokens − 1) / (t_last_token − t_first_token)`. Time to first token is reported separately.
4. **Isolation is checked, not assumed.** `tools/bench_b1_http.py` reads the server's `/health` immediately before and after each trial. A trial counts as batch=1 only if `active_slots == 0` both times; otherwise it is recorded but labelled `isolated_batch1: false` and not quoted as batch=1.

Reproduce:

```bash
python3 tools/bench_b1_http.py --base http://127.0.0.1:8126 --model aitherzeal-35b \
    --box rtx5090-sm120 --trials 3 --max-tokens 256 --out docs/benchmarks/raw/<file>.json
```

CPU functional check (not a performance claim):

```bash
./build/awzeal-bench --cpu --threads 4 --max-tokens 32 --model Ternary-Bonsai-2-4B-PTQ1_0.gguf
```

## Raw files

| File | SHA-256 | Bytes |
|---|---|---|
| `docs/benchmarks/raw/aitherbits-4b/QAT_COMPLETE` | `a22eafefa194939d6eb812fcd5bdb8d1cfeed10918749f0f70b6850263bbdac9` | 55 |
| `docs/benchmarks/raw/aitherbits-4b/qat_final_summary.json` | `473e6b4e16ca6ab86e242574cbd0b1ecb5845085cbf48c8b9916340bfcc8b70d` | 804 |
| `docs/benchmarks/raw/aitherbits-4b/qat_metrics.jsonl` | `9b94d64d27b6b1eb2440edbb7e4531a5abcbecf15434dcba4c1b06f7da5faa98` | 2587 |
| `docs/benchmarks/raw/build-proof/build-cpu.log` | `87f539335a84c17915b8edc588b3b7e78d88cd3126b9f9dbcfef3778f706bf5e` | 433 |
| `docs/benchmarks/raw/build-proof/build-cuda-sm120-sm121.log` | `dbf97bb078612daebe95356684b909e480076f4a8d140138d4d3e9bc04d61047` | 4215 |
| `docs/benchmarks/raw/build-proof/build-trt-sm120.log` | `9a101b14c77b59a2961dcafb75afed9cf3e11eb5ae1b9b94492a001d90c0fbca` | 454106 |
| `docs/benchmarks/raw/build-proof/cpu-functional-bonsai2-4b.txt` | `fe37e046b2d013abf5c90fcab31b64de4e94be3220115cc6e74186f92d0e0480` | 635 |
| `docs/benchmarks/raw/build-proof/manifest.txt` | `c78ab0e51692dac5ed014f0298e23c15004c93d6e8762c8a67aa0ef387bdc2e0` | 3563 |
| `docs/benchmarks/raw/build-proof/pycompile.log` | `1d3a777ee0ca4376ea03a7bbb0db1aec95ecb0cba4520971016bda11200c9861` | 14 |
| `docs/benchmarks/raw/build-proof/reference-kvtier.log` | `698315a8d5097c1956ada27f43ede75c8c5a928b91659079876276bd700d8581` | 99 |
| `docs/benchmarks/raw/build-proof/reference-l3pin.log` | `6646c7f8e4a2ec6c9ecb76a51f1255e8068683a8b593792a10e1d8a7bcfe1338` | 183 |
| `docs/benchmarks/raw/build-proof/run-cpu.log` | `26e153e5f174c5df0087b315d6f07d592a8d6b41e16ddb8adeeffd1ef90c1777` | 410 |
| `docs/benchmarks/raw/build-proof/size-sm120.txt` | `3c5311e6fc81ac99d83d3d231b742ad69110867337109b56d71864626520dbc2` | 850 |
| `docs/benchmarks/raw/gb10-aitherbits-4b/aarch64_cpu_parity.log` | `ad577858db4b553e355a9f9d70e3c4b2a3b4cb1738a4f976851928c7e0f60b9a` | 1443 |
| `docs/benchmarks/raw/gb10-aitherbits-4b/gb10_cuda_bench.log` | `8f816353b20c7487b151649f6bd7a29cb1884d28f3a47e0af5096458f0fc2312` | 2681 |
| `docs/benchmarks/raw/gb10-aitherbits-4b/http_8128_parity.log` | `1af4e011796d22cc930235b70605be989ab5015e61a085fdb3f9bfe45e3ad518` | 3275 |
| `docs/benchmarks/raw/gb10-aitherbits-4b/parity_results.json` | `8632fcab825471c584c92e29446de1c55bad558d5a300f00a64a9ebebaa832ae` | 2010 |
| `docs/benchmarks/raw/kernels/rtx5090-mrl64-scorer-20261205T023846Z.json` | `4b6cc29b3c17723dbf46f472aeb947bbb5ae7213f0356a26dda8db4484b47e43` | 1936 |
| `docs/benchmarks/raw/throughput/rtx5090-aitherzeal35b-b1-20261205T022515Z.json` | `b47a0dc4bf0af69af46a82c8af2b08f6e9796106913733e0799fc63906cd32e4` | 13676 |
