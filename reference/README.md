# awzeal reference implementations

These are small, self-contained reference implementations written for the awzeal
defensive publication. They demonstrate disclosed mechanisms in readable form.
They are **not** the production engine: they are not tuned or hardened, and the
engine itself does not ship them.

**`l3pin/` (C11, gcc or clang, x86-64 with an aarch64 fallback).** This module shows
selective last-level-cache layer pinning for N concurrent single-core CPU inference
workers. `l3pin_select_layers` greedily picks a hot layer set whose total size is
strictly below `L3 - reserve`. `l3pin_map_shared_ro` maps the weight file with
`PROT_READ`/`MAP_SHARED`, so every worker shares one physical copy, and the hot layers
count against L3 once, not once per worker. The matvec row loop prefetches hot layers
with `_MM_HINT_T0` and streamed layers with `_MM_HINT_NTA`. On aarch64 it uses
`__builtin_prefetch` locality 3 for hot layers and 0 for streamed ones. Both paths do
the same arithmetic, so their results are bit-exact. `demo_swarm` forks N workers
over a synthetic weight file in `$TMPDIR` (default `/tmp`). It reports
token-equivalent passes/s and summed PSS for the shared mapping and for private
copies. Run `make -C l3pin test`, or `make -C l3pin demo` for the demo.

**`kvtier/` (Python 3.10+, numpy, pytest).** This module shows semantic KV-block
tiering. Each block carries a 64-dim FP16 Matryoshka tag (128 B) and a pin class.
Under pressure, `evict` demotes the non-pinned blocks with the lowest cosine
relevance to a host dict or a disk directory. On equal scores, `EPHEMERAL_LOG` blocks
go first. Each demoted block leaves a tombstone with its id, sequence span, original
position, tenant, and the sha256 of its raw K/V bytes. Pinned classes are never
evicted. `restore` fails closed on a tenant mismatch or an integrity mismatch. It
re-applies rotary position embedding to K by `new_pos - original_pos`, and the tests
check that rotations compose. A block restored at its original position is
bit-identical. Run `python3 -m pytest -q kvtier`.
