# Memory profile: CPU sampling plans and GPU/torch `VineSampler` (v0.3.0)

Scope: `cpp/src/sample.cpp`, `cpp/src/hfunc.cpp` (table layout/export/build), `src/atomvine/_vinecop.py`
(plan compile, simulate/Bicop paths), `src/atomvine/_core.cpp` (`run_plan`, `export_tables`, Bicop
batch bindings), `src/atomvine/torch/_sampling.py`, `src/atomvine/torch/_triton.py`, and the
sampling benchmarks. Branch `v03/memory-profile`, base `origin/v0.3.0`. No production source was
edited. Torch is not installed in this environment, so the torch/Triton numbers are exact
storage/algorithm accounting from the source (table layout, schedules, tensor shapes), not GPU
measurements.

## How to reproduce

All CPU numbers below come from `benchmarks/memory/sampling-gpu.py`, which runs every measurement
in a fresh subprocess (model JSON is passed on stdin, so no fit memory is in the child baseline),
using `psutil` RSS, `/proc/self/clear_refs` (`VmHWM` reset) and `malloc_trim(0)`.
`python` below is `/tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/python`, cwd `/tmp/boats/bf8dc1e4c/work`.

```bash
$ python benchmarks/memory/sampling-gpu.py all    # 68 CPU/export child measurements + summary
$ python benchmarks/memory/sampling-gpu.py gpu    # exact torch/VineSampler storage accounting
$ python benchmarks/memory/sampling-gpu.py cpu-child --d 20 --n 1000000 --threads 16 --op inverse
$ python benchmarks/memory/sampling-gpu.py export-child --d 20 --dtype float64
```

The model is a 1500-row, 4-dof equicorrelated-t sample rank-transformed to uniforms (numpy only,
same dense structure as `tests/test_sampling.py`; independent of pyvinecopulib). It has 1/10/40/109
non-independence edges at d = 2/5/10/20 (the benchmark's `parametric_vine` has slightly more
edges at d = 20: 596 MB fp64 device table vs 452 MB here; scaling is the same).

Cross-check with `/usr/bin/time -v` on a standalone d = 20, n = 1e6, 16-thread `simulate`
(including fit in the same process): `Maximum resident set size (kbytes): 1529580` (1,566 MB
decimal), matching the isolated child's peak (1,561 MB).

## Fixed layout and per-object constants

From `_core.table_layout()`: `NC=384, NT=256, CO=8, MS=392, NS=1176, GK=64, ZCLIP=3.5`
(`cpp/include/atomvine/pair.hpp:34-61`). One h-table direction (h1 or h2 of one pair copula) is
`(NT+1) * 3 * MS = 257 * 1176 = 302,232` doubles = **2,417,856 B = 2.418 MB** (`TSZ`). One guide
is `(NC+1)*(GK+1) = 385*65 = 25,025` float32 = **100,100 B** per direction.
Table build grid `Grid` (`cpp/src/hfunc.cpp:114-127, 184-185`) is `At` 385*8*1025*8 = 25.26 MB +
`AtdB` 385*8*257*8 = 6.33 MB + small vectors = **~31.6 MB**, lazily allocated once per process.

## Model/plan/table metadata

`CPU tables` = both directions of every edge touched by a plan, because `run_plan` calls
`PairCopula::prepare_many(..., dir_mask=3)` (`sample.cpp:93`, `hfunc.cpp:620-625`). `GPU keys` = E,
the union of `(tree, edge, direction)` tables actually used by forward + inverse schedules.
`CPU slots` are `_allocate` slots; `GPU slots` are `_sampling._schedule` slots (level-boundary slot
reuse, so slightly larger).

| d | non-indep edges | fwd ops / slots (CPU/GPU) | inv ops / slots (CPU/GPU) | dirs used | edges touched | dirs built by C++ | wasted dirs (MB) | CPU tables MB | GPU keys E | GPU table fp64 / fp32 MB | GPU guide MB | GPU levels fwd/inv | levels device const KB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | 1 | 1 / 2 / 3 | 1 / 2 / 3 | 1 | 1 | 2 | 1 (2.4, 50%) | 4.8 | 1 | 2.4 / 1.2 | 0.1 | 1 / 1 | 0.1 |
| 5 | 10 | 13 / 9 / 10 | 17 / 8 / 9 | 13 | 10 | 20 | 7 (16.9, 35%) | 48.4 | 13 | 31.4 / 15.7 | 1.3 | 4 / 16 | 1.1 |
| 10 | 40 | 62 / 32 / 26 | 97 / 31 / 25 | 62 | 40 | 80 | 18 (43.5, 22.5%) | 193.4 | 62 | 149.9 / 75.0 | 6.2 | 7 / 69 | 5.9 |
| 20 | 109 | 187 / 41 / 62 | 284 / 39 / 50 | 187 | 109 | 218 | 31 (75.0, 14.2%) | 527.1 | 187 | 452.1 / 226.1 | 18.7 | 9 / 191 | 17.5 |

Guides are 4.1% of fp64 tables, 8.3% of fp32 tables. Plan op arrays are tiny (`ops` int32
`(steps,7)`: 5–8 KB at d = 20); GPU level op arrays total < 20 KB. Z-required slots are 29/31
(inverse) and 30/32 (forward) at d = 10, 37/39 and 37/41 at d = 20, so compacting Z saves only 5–10%
of scratch.

### Table build / host memory (`fresh` model)

Table-build deltas are from the CPU phase (1T / 16T); the export child itself uses 4 threads.
Table build is dtype-independent, so the fp32 rows reuse the fp64 table-build delta (the export
arrays are still float64, only the staging buffer shrinks).

| d | dtype | table build delta MB (T1 / T16; incl ~31.6 Grid + ~0.5 MB/worker scratch) | `export_tables` arrays MB | host staging buf MB | peak absolute RSS MB | peak delta MB | RSS delta after deleting model (BlockPool+Grid) | device table+guide MB |
|---|---|---|---|---|---|---|---|---|
| 2 | fp64 | 37.0 (T1) / 40.7 (T16) | 4.8 | 2.4 | 81.5 | 44.9 | 42.3 | 2.4 + 0.1 |
| 5 | fp64 | 81.3 / 89.6 | 48.4 | 31.4 | 200.1 | 162.3 | 86.5 | 31.4 + 1.3 |
| 10 | fp64 | 229.6 / 237.8 | 193.4 | 149.9 | 615.1 | 571.3 | 231.1 | 149.9 + 6.2 |
| 10 | fp32 | 229.6 / 237.8 | 193.4 | 75.0 | 540.3 | 496.4 | 231.2 | 75.0 + 6.2 |
| 20 | fp64 | 569.9 / 578.2 | 527.1 | 452.1 | 1589.4 | 1540.7 | 236.6 | 452.1 + 18.7 |
| 20 | fp32 | 569.9 / 578.2 | 527.1 | 226.1 | 1363.5 | 1314.7 | 236.7 | 226.1 + 18.7 |

`table build delta` = 2.418 MB * 2 * edges + 31.6 MB Grid + ~0.54 MB per active table-build worker
(measured d = 10: +4.1 MB at T1 vs +12.2 MB at T16 over the bounds; `prepare_many_dirs` allocates
`eta/deta/rowsbuf` per chunk on each worker, `hfunc.cpp:682-685`). `export_tables` arrays are an
additional full copy of **both** directions of every edge, even though only the `keys` directions
are copied into the staging buffer (`_core.cpp:640-642`; `torch/_sampling.py:386-394`). Deleting the
model does not return table memory: `AlignedVector::BlockPool` caches freed table blocks up to
**192 MiB** (`pair.hpp:225-263`, `POOL_CAP=192<<20`), and `Grid` stays (d = 10: 231 MB retained;
d = 20: 236.6 MB = 192 MiB pool + 31.6 Grid + allocator).

## CPU `inverse_rosenblatt` memory (measured, MB)

`peak` is absolute process VmHWM during the call; `delta` is from the pre-call baseline with tables
and input present; `out` = returned `n*d*8`; `scratch` = retained process delta after dropping input
and output (measured retained scratch, not peak) vs formula
`min(workers, nblocks) * 16 * nslots * stride` (upper bound; dynamic dispatch sometimes leaves
15 of 16 workers with a buffer).

| d | n | T | table delta | baseline (with input) | peak abs | peak delta | out MB | retained scratch MB | formula MB |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1e4 | 1 | 37.0 | 80.3 | 80.7 | 0.5 | 0.2 | 0.4 | 0.3 |
| 2 | 1e4 | 4 | 37.7 | 80.9 | 81.2 | 0.2 | 0.2 | 0.1 | 0.3 |
| 2 | 1e4 | 16 | 40.7 | 83.9 | 84.1 | 0.2 | 0.2 | 0.1 | 0.3 |
| 2 | 1e5 | 1 | 37.0 | 81.6 | 86.4 | 4.8 | 1.6 | 3.2 | 3.2 |
| 2 | 1e5 | 4 | 37.7 | 82.4 | 86.8 | 4.3 | 1.6 | 2.7 | 3.2 |
| 2 | 1e5 | 16 | 40.6 | 85.2 | 87.2 | 2.0 | 1.6 | 0.4 | 3.2 |
| 2 | 1e6 | 1 | 37.0 | 96.0 | 116.2 | 20.2 | 16.0 | 4.2 | 4.2 |
| 2 | 1e6 | 4 | 37.7 | 96.8 | 129.6 | 32.8 | 16.0 | 16.8 | 16.8 |
| 2 | 1e6 | 16 | 40.5 | 99.5 | 147.7 | 48.1 | 16.0 | 32.1 | 32.0 |
| 5 | 1e4 | 1 | 81.3 | 125.9 | 127.6 | 1.7 | 0.4 | 1.3 | 1.3 |
| 5 | 1e4 | 4 | 83.0 | 127.5 | 128.3 | 0.7 | 0.4 | 0.3 | 1.3 |
| 5 | 1e4 | 16 | 89.6 | 134.2 | 134.6 | 0.4 | 0.4 | 0.0 | 1.3 |
| 5 | 1e5 | 1 | 81.3 | 129.6 | 146.4 | 16.8 | 4.0 | 12.8 | 12.8 |
| 5 | 1e5 | 4 | 83.0 | 131.2 | 148.0 | 16.8 | 4.0 | 12.8 | 12.8 |
| 5 | 1e5 | 16 | 89.6 | 137.8 | 146.6 | 8.7 | 4.0 | 4.7 | 12.8 |
| 5 | 1e6 | 1 | 81.3 | 165.6 | 222.4 | 56.8 | 40.0 | 16.8 | 16.8 |
| 5 | 1e6 | 4 | 83.0 | 167.3 | 274.5 | 107.1 | 40.0 | 67.1 | 67.1 |
| 5 | 1e6 | 16 | 89.6 | 173.9 | 342.0 | 168.1 | 40.0 | 128.1 | 128.0 |
| 10 | 1e4 | 1 | 229.6 | 280.8 | 286.4 | 5.6 | 0.8 | 4.8 | 5.0 |
| 10 | 1e4 | 4 | 231.2 | 282.1 | 286.2 | 4.0 | 0.8 | 3.2 | 5.0 |
| 10 | 1e4 | 16 | 237.8 | 288.8 | 290.1 | 1.3 | 0.8 | 0.5 | 5.1 |
| 10 | 1e5 | 1 | 229.6 | 287.8 | 343.8 | 56.0 | 8.0 | 48.0 | 49.6 |
| 10 | 1e5 | 4 | 231.2 | 289.4 | 345.5 | 56.1 | 8.0 | 48.0 | 49.6 |
| 10 | 1e5 | 16 | 237.8 | 295.9 | 344.0 | 48.1 | 8.0 | 40.1 | 49.6 |
| 10 | 1e6 | 1 | 229.6 | 359.8 | 502.7 | 142.9 | 80.0 | 62.9 | 65.0 |
| 10 | 1e6 | 4 | 231.2 | 361.4 | 693.1 | 331.7 | 80.0 | 251.7 | 260.0 |
| 10 | 1e6 | 16 | 237.8 | 368.0 | 928.2 | 560.2 | 80.0 | 480.2 | 496.0 |
| 20 | 1e4 | 1 | 570.0 | 627.0 | 634.7 | 7.7 | 1.6 | 6.1 | 6.2 |
| 20 | 1e4 | 4 | 571.6 | 628.5 | 634.6 | 6.1 | 1.6 | 4.5 | 6.2 |
| 20 | 1e4 | 16 | 578.2 | 635.2 | 638.3 | 3.1 | 1.6 | 1.5 | 6.4 |
| 20 | 1e5 | 1 | 569.9 | 641.4 | 718.2 | 76.8 | 16.0 | 60.8 | 62.4 |
| 20 | 1e5 | 4 | 571.6 | 643.1 | 720.0 | 76.9 | 16.0 | 60.8 | 62.4 |
| 20 | 1e5 | 16 | 578.2 | 649.6 | 718.5 | 68.9 | 16.0 | 52.8 | 62.4 |
| 20 | 1e6 | 1 | 569.9 | 784.6 | 1010.1 | 225.4 | 160.0 | 65.4 | 67.1 |
| 20 | 1e6 | 4 | 571.6 | 787.0 | 1208.6 | 421.6 | 160.0 | 261.6 | 268.4 |
| 20 | 1e6 | 16 | 578.2 | 793.5 | 1561.7 | 768.1 | 160.0 | 608.1 | 624.0 |

Key observations:
- `block_rows` caps scratch at 64 MiB **per block/worker** (`sample.cpp:32-44`), not total. For
  n = 1e6, d = 20, inverse slots = 39: 1T is capped at 107,548 rows -> 65 MB retained scratch;
  16T gives each of 16 workers 62,500 rows -> 16 * 39 MB = **608 MB retained** (and starts at
  ~624 MB during the call). The cap can reach `min(logical CPUs, 64) * 64 MiB` (1 GiB at 16
  threads, 4 GiB at 64) for large n.
- `PlanScratch` is `thread_local` on the persistent `WorkerPool` workers and only grows
  (`sample.cpp:49-58, 100-102`). After a large call, RSS never shrinks; dropping the output or the
  model does not free it. This is the largest CPU retention issue.
- For n <= ~1e5, total scratch is ~`n * nslots * 16` independent of thread count (n = 1e5 d = 20:
  ~53–61 MB retained), because each thread handles `n/T` rows.
- Baseline RSS includes ~37–49 MB Python/numpy + model; returned output is `n*d*8` (160 MB at
  d = 20, n = 1e6), and the caller's input is another 160 MB.

## CPU `rosenblatt` and `simulate` (measured, MB)

`simulate` has no caller input, so its `peak delta` includes the temporary `rng.random((n,d))`
array created inside `Vinecop.simulate` (`_vinecop.py:384-385`):

| op | d | n | T | peak abs | peak delta | out MB | retained scratch MB |
|---|---|---|---|---|---|---|---|
| rosenblatt | 2 | 1e5 | 1 | 86.4 | 4.8 | 1.6 | 3.2 |
| rosenblatt | 2 | 1e5 | 16 | 86.8 | 3.1 | 1.6 | 1.5 |
| rosenblatt | 2 | 1e6 | 1 | 116.3 | 20.2 | 16.0 | 4.2 |
| rosenblatt | 2 | 1e6 | 16 | 146.8 | 48.1 | 16.0 | 32.1 |
| rosenblatt | 5 | 1e5 | 1 | 146.4 | 16.8 | 4.0 | 12.8 |
| rosenblatt | 5 | 1e5 | 16 | 146.6 | 8.6 | 4.0 | 4.6 |
| rosenblatt | 5 | 1e6 | 1 | 222.4 | 56.8 | 40.0 | 16.8 |
| rosenblatt | 5 | 1e6 | 16 | 342.0 | 168.1 | 40.0 | 128.1 |
| rosenblatt | 10 | 1e5 | 1 | 345.6 | 57.6 | 8.0 | 49.6 |
| rosenblatt | 10 | 1e5 | 16 | 345.7 | 49.7 | 8.0 | 41.7 |
| rosenblatt | 10 | 1e6 | 1 | 504.8 | 145.0 | 80.0 | 65.0 |
| rosenblatt | 10 | 1e6 | 16 | 944.2 | 576.2 | 80.0 | 496.2 |
| rosenblatt | 20 | 1e5 | 1 | 719.8 | 78.4 | 16.0 | 62.4 |
| rosenblatt | 20 | 1e5 | 16 | 720.2 | 70.6 | 16.0 | 54.6 |
| rosenblatt | 20 | 1e6 | 1 | 1009.2 | 223.9 | 160.0 | 63.9 |
| rosenblatt | 20 | 1e6 | 16 | 1577.1 | 784.3 | 160.0 | 624.3 |
| simulate | 2 | 1e5 | 1 | 85.8 | 12.4 | 1.6 | 9.9 |
| simulate | 2 | 1e5 | 16 | 86.6 | 9.7 | 1.6 | 7.7 |
| simulate | 2 | 1e6 | 1 | 115.7 | 42.4 | 16.0 | 10.9 |
| simulate | 2 | 1e6 | 16 | 145.4 | 69.9 | 16.0 | 38.8 |
| simulate | 5 | 1e5 | 1 | 145.5 | 26.3 | 4.0 | 19.2 |
| simulate | 5 | 1e5 | 16 | 145.4 | 18.0 | 4.0 | 11.2 |
| simulate | 5 | 1e6 | 1 | 222.0 | 102.8 | 40.0 | 23.2 |
| simulate | 5 | 1e6 | 16 | 340.5 | 213.1 | 40.0 | 134.5 |
| simulate | 10 | 1e5 | 1 | 343.1 | 69.8 | 8.0 | 54.4 |
| simulate | 10 | 1e5 | 16 | 343.0 | 61.4 | 8.0 | 46.5 |
| simulate | 10 | 1e6 | 1 | 502.0 | 228.6 | 80.0 | 69.3 |
| simulate | 10 | 1e6 | 16 | 926.9 | 645.3 | 80.0 | 486.6 |
| simulate | 20 | 1e5 | 1 | 717.2 | 98.5 | 16.0 | 67.5 |
| simulate | 20 | 1e5 | 16 | 717.0 | 90.1 | 16.0 | 59.5 |
| simulate | 20 | 1e6 | 1 | 1010.1 | 391.5 | 160.0 | 72.2 |
| simulate | 20 | 1e6 | 16 | 1560.6 | 933.8 | 160.0 | 614.8 |

`simulate` peak is consistently ~`n*d*8` higher than `inverse_rosenblatt` at the same (d, n, T):
d = 20, n = 1e6, T16: 933.8 MB vs 768.1 MB peak delta (+165.7 MB, the full RNG input);
d = 10: +85.1 MB (+80 MB); d = 5: +45.0 MB (+40 MB). The random array is a full duplicate of the
result size.

## Bicop paths (measured, d = 2, n = 1e6)

| op | T | peak abs MB | op peak delta MB | returned out MB | notes |
|---|---|---|---|---|---|
| hinv1 | 1 | 104.7 | 8.1 | 8.0 | output only + tiny scratch |
| hinv1 | 16 | 105.1 | 8.6 | 8.0 | `PairScratch` 3*4096*8 = 96 KB/worker |
| hfunc1 | 1 | 104.6 | 8.1 | 8.0 | same |
| hfunc1 | 16 | 104.8 | 8.6 | 8.0 | same |
| simulate | 1 | 103.9 | 29.9 | 16.0 | `w` (16 MB) + `hinv1` result `u2` (8 MB) + allocator |
| simulate | 16 | 103.9 | 31.1 | 16.0 | same |

Bicop table calls are already close to the minimum (`as_unit_array` is zero-copy for contiguous
float64, the C++ output vector is moved into the returned numpy array, no full-size Python copy).
`Bicop.simulate` allocates `w` (n x 2) plus `u2` (n) then assigns `w[:,1] = u2`
(`_bicop.py:573-576`); `PairScratch` is 96 KB per active thread and retained thread-local
(`_core.cpp:78-91,108`). The only notable extra is `_Swapped._sw` (`_vinecop.py:651-654`), which
always copies an n x 2 array for swapped pair-copula views.

## GPU / torch `VineSampler` accounting (exact byte formulas, no GPU needed)

### Persistent device tensors (single model)

`tables`: `[K, max(E,1), TSZ]` dtype `float64|float32`; `guides`: `[K, max(E,1), GK+1, NA]`
float32 (`_sampling.py:378-396`). Schedules/remap/indices/`_const` are < 20 KB. Runtime also holds
`U,Z` `[nslots, N]` each (`_run_chunk`, `_sampling.py:484-492`), where `N = K*m` rows per chunk.
`io_res_out` below is 3 full tensors (`x`, `res = U[out_idx]`, contiguous output copy,
`_sampling.py:476, 511-512`); `validation` is the 4 bool temporaries in `_as_input`
(`isfinite` + two comparisons + `&`, 4 * K*n*d bytes, `_sampling.py:451-453`). Triton uses no
device workspace beyond `U,Z` and the inputs/output (registers only, `_triton.py:303-360`); the
`torch` backend adds large temporary tensors (separate section below).

Single model, n = 1e6, inverse schedule (`nslots`: 3/9/25/50 for d = 2/5/10/20):

| d | dtype | tables MB | guides MB | U+Z MB | x+res+out MB | validation bool MB | estimated peak MB | levels device KB |
|---|---|---|---|---|---|---|---|---|
| 2 | fp64 | 2.4 | 0.1 | 48.0 | 48.0 | 8.0 | 106.5 | 0.1 |
| 2 | fp32 | 1.2 | 0.1 | 24.0 | 24.0 | 8.0 | 57.3 | 0.1 |
| 5 | fp64 | 31.4 | 1.3 | 144.0 | 120.0 | 20.0 | 316.7 | 1.1 |
| 5 | fp32 | 15.7 | 1.3 | 72.0 | 60.0 | 20.0 | 169.0 | 1.1 |
| 10 | fp64 | 149.9 | 6.2 | 400.0 | 240.0 | 40.0 | 836.1 | 5.9 |
| 10 | fp32 | 75.0 | 6.2 | 200.0 | 120.0 | 40.0 | 441.2 | 5.9 |
| 20 | fp64 | 452.1 | 18.7 | 800.0 | 480.0 | 80.0 | 1830.9 | 17.5 |
| 20 | fp32 | 226.1 | 18.7 | 400.0 | 240.0 | 80.0 | 964.8 | 17.5 |

(Estimates sum simultaneous buffers; allocator/PyTorch context/Triton runtime overhead is extra.
For n = 1e6 the default `chunk_rows = 1<<20` means one chunk in practice.)

### Batch K = 16 (same-structure models; exact scaling of tables/guides and row count)

The "chunked estimate" column is conservative: it keeps full input+output (2× `K*n*d`), sets total
rows `K*m <= 1 MiB` for `U+Z`, adds one chunk input/result pair (`2*K*m*d`), and removes the
validation bool temporaries; it does not yet include a full-`simulate` `w` (last column is that
buffer's size, which finding 4 removes).

| K, d, n | dtype | tables MB | guides MB | U+Z current MB | estimated peak current MB | chunked estimate MB | full `simulate` w buffer MB |
|---|---|---|---|---|---|---|---|
| 16, 10, 1e5 | fp64 | 2398.5 | 99.3 | 640.0 | 3585.8 | 3341.0 | 128.0 |
| 16, 10, 1e5 | fp32 | 1199.3 | 99.3 | 320.0 | 1874.6 | 1720.2 | 64.0 |
| 16, 10, 1e6 | fp64 | 2398.5 | 99.3 | 6400.0 | 13377.8 | 5645.0 | 1280.0 |
| 16, 10, 1e6 | fp32 | 1199.3 | 99.3 | 3200.0 | 7058.6 | 2872.2 | 640.0 |
| 16, 20, 1e6 | fp64 | 7234.2 | 299.5 | 12800.0 | 29293.7 | 13828.1 | 2560.0 |
| 16, 20, 1e6 | fp32 | 3617.1 | 299.5 | 6400.0 | 15436.6 | 7063.8 | 1280.0 |

`U+Z = 2 * nslots * K * m * itemsize` with `m = n` when `n <= chunk_rows` (per model!). The default
`chunk_rows = 1<<20` therefore allows `K * 1,048,576` total rows; the docstring's own bound
`K * chunk_rows * nslots * 16` is 8.3 GB for K = 16, d = 10, fp64 — already OOM on a 10 GB RTX 3080
before tables. Note `chunk_rows` does not bound `simulate`'s `w` even when it does chunk `_run`.

### Host-side setup for `VineSampler` (`_export` + `_build_guides`)

Measured with the pure-numpy export path (`export-child`), which performs the same allocations as
`_sampling.py:378-396`: `export_tables` builds tables for both directions of every edge and returns
a Python list of float64 copies; Python then fills a per-model staging buffer of E directions.
For d = 20 fp64 the host peak is **1,589 MB absolute (1,541 MB delta)** for one model:
527 MB C++ tables + 527 MB returned arrays + 452 MB staging buf + 32 MB Grid. In fp32 the arrays
are still float64 (527 MB) and the buffer is 226 MB -> **1,364 MB peak**. Deleting the model still
leaves **236 MB** (BlockPool 192 MiB + Grid 31.6 MB) resident.

For a batch of K models, `_export` keeps one `buf` (reused, good) but:
- retains both-direction C++ tables in every vine: `K * 2 * edges * 2.418 MB` (still fp64 even
  when `dtype=torch.float32`), and `VineSampler.vines` keeps the vines alive (`_sampling.py:307`);
- keeps the previous model's `arrs` alive while exporting the next model (`arrs = dict(...)` RHS
  before assignment, `_sampling.py:390`), so peak includes old+new array copies.

For K = 16, d = 10 (40 edges, 80 dirs = 193.4 MB/model):
- retained host after setup ≈ `16 * 193.4 = 3,094 MB` + Grid/base (~3.17 GB);
- peak host during the last model ≈ `(K+2)*193.4 + 149.9 (fp64 buf) + 32` =
  **3.66 GB delta (≈3.7 GB absolute)**; fp32 buffer 75 MB -> ≈3.59 GB delta.
For K = 16, d = 20 (109 edges, 218 dirs = 527.1 MB/model): retained ≈ **8.43 GB**, peak ≈
**9.97 GB delta (fp64)** / 9.75 GB (fp32) — before any device transfer staging overhead.
Device-side batch K = 16 d = 10 needs 2,398.5 MB (fp64) / 1,199.3 MB (fp32) tables + 99.3 MB guides;
d = 20 needs 7,234.2 / 3,617.1 MB tables + 299.5 MB guides.

`_build_guides` (`_sampling.py:398-430`) uses `chunk = 32` tables at a time; for E >= 32 the GPU
temporary peak is `H` `[32,385,257]` = 25.3 MB plus ~8 arrays of `[32,385,65]` = 6.4 MB each =
**~77 MB transient per chunk** (d = 20, and d = 10 with E = 62); for d = 5 (E = 13) ~31 MB. These
freed device blocks stay in PyTorch's caching allocator.

### Torch fallback (`backend="torch"`, any device) temporaries

`_levels_torch` (`_sampling.py:514-540`) sets `step = max(1, (1<<20)//(K*m))` to bound **ops per
call**, but the minimum points per call is still `K*m = N` rows. `_stencil` builds
`[P,8]` double temporaries (`diff`, `pre`, `suf`, `w`, ~6 of them) and `_Comb.__call__` builds
`[P,8]` int64 index + gathered value + product (~3 of them); roughly **~576 B/row fp64** (plus
model/rows/indices ~50 B/row), i.e. ~0.6 GB transient at N = 1e6 and ~9–10 GB at N = 16e6
(K=16, n=1e6). For N > 1 MiB, `step` is 1 and cannot split rows at all. The `model`
and `rows` vectors alone are `2*N*8 = 16 MB` at N = 1e6 and 256 MB at N = 16e6.

### Triton backend

Each kernel launch is one `(row_block=128, op)` grid for a level/step type; all per-row state is
in registers (`_triton.py:119-287`), no shared memory/workspace tensors are allocated by
`run_levels`; `T`/`G` are reshaped views (`_triton.py:325-326`), schedule arrays/constants are
created once in `VineSampler.__init__` (`_sampling.py:347-372`). Runtime device memory is therefore
just tables + guides + `U,Z` + input/output (plus PyTorch allocator slack and Triton JIT cache).
`_levels_dev` is 0.1–17.5 KB. The `U/Z` layout was not changed for Triton; in-place reuse across
levels is already optimal.

## Hot allocation map (file:line, owner, lifetime)

| allocation | file:line | lifetime / size |
|---|---|---|
| CPU plan op arrays, cached plans | `_vinecop.py:347-352, 902-942`; `_Sampler.program` 810-864 | per Vinecop, 5–8 KB at d=20 |
| C++ `Tables` h1/h2 (per direction) | `hfunc.cpp:552-567, 644-656`; `pair.hpp:420-431` | per PairCopula, 2.418 MB/direction, permanent until model deleted/released |
| table build scratch `eta/deta/rowsbuf` | `hfunc.cpp:682-685` | per build worker/chunk ~0.54 MB, freed per chunk but glibc arenas retain ~0.5 MB/worker |
| shared build grid `At/AtdB/etc` | `hfunc.cpp:114-127, 184-185` | process-wide 31.6 MB, never freed |
| `AlignedVector::BlockPool` | `pair.hpp:225-263` | process-wide cache of freed table blocks, up to 192 MiB, never freed |
| lazy CPU inverse guides `g1/g2` | `pair.hpp:429`; `hfunc.cpp:274-285, 594-604` | 100 KB/direction on first h-inverse |
| `run_plan` tables preparation | `sample.cpp:87-94` | both directions of every touched edge, permanent in model |
| `run_plan` output | `sample.cpp:95` | `n*d*8`, returned zero-copy via `to_numpy2` (`_core.cpp:27-39, 590-612`) |
| `run_plan` per-thread `PlanScratch U/Z` | `sample.cpp:49-58, 100-107` | `thread_local`, `2 * nslots * stride * 8`; never shrinks; up to 64 MiB/worker; retained 608 MB measured at d20 16T |
| `simulate` RNG array | `_vinecop.py:384-385` | `n*d*8` temporary in addition to output |
| Bicop `PairScratch` | `_core.cpp:78-91, 108` | `thread_local` 3*4096*8 = 96 KB/worker |
| Bicop `map_pairs_table` output | `_core.cpp:94-147` | `n*8` zero-copy returned |
| Bicop `simulate` `w` + `u2` | `_bicop.py:566-578` | `16n + 8n` bytes; output is `w` |
| `_Swapped._sw` copy | `_vinecop.py:651-654` | `16n` bytes for swapped Bicop views |
| `export_tables` per-direction copies | `_core.cpp:615-644` (esp. 640-642) | `2*edges*TSZ*8` temporary Python list of numpy arrays |
| `VineSampler` tables/guides | `_sampling.py:378-396` | `K*E*TSZ*itemsize` + `K*E*25025*4`; device/resident |
| `VineSampler` export host buffer | `_sampling.py:386-394` | `E*TSZ*itemsize` per model, reused across K, freed at end |
| `VineSampler` guide-build temporaries | `_sampling.py:407-430` | ~77 MB device peak per chunk for E≥32 (chunk=32) |
| `VineSampler` schedules/remap/levels | `_sampling.py:329-372` | < 20 KB device |
| `VineSampler._as_input` validation bools | `_sampling.py:441-455` | ~4 * K*n*d bytes transient |
| `simulate` RNG input `w` | `_sampling.py:465-470` | full `K*n*d*itemsize` temporary, independent of `chunk_rows` |
| `_run` output + `_run_chunk` res | `_sampling.py:472-512` | full `K*n*d` output; `U,Z` `2*nslots*K*m*itemsize`; `res` `d*K*m*itemsize` + contiguous copy |
| `torch` fallback temporaries | `_sampling.py:147-158, 160-171, 514-540` | `_stencil`/`_Comb` `[P,8]` tensors ~576 B/row fp64; `model`/`rows` 16 B/row |

## Ranked findings and proposals

Ordered by expected memory savings, with implementation risk called out. "Measured model" numbers
are d = 2/5/10/20 as above unless stated.

### 1. CPU `PlanScratch` is per-worker capped but globally unbounded and permanently retained (high savings, medium risk for peak / low risk for retention)

**What:** `sample.cpp:32-44, 49-58, 100-102`. `block_rows` caps scratch at 64 MiB *per block*
(`SCRATCH_CAP / (16 * slots)`), then each worker allocates its own `thread_local` `U` and `Z` arrays
and never releases them; the persistent `WorkerPool` (up to `min(hardware_concurrency,64)` threads,
`vine.cpp:78-84`) keeps them for the process lifetime. At d = 20, n = 1e6, inverse slots = 39:
1T retains 65 MB; 16T retains **608 MB** (16 × ~39 MB) after the call, and the call peak has the
same ~624 MB scratch on top of tables/output. With 64 cores the theoretical retention is 4 GiB.
Even n = 1e5, d = 20 retains ~53–61 MB at any thread count.

**Why:** scratch is `thread_local` with grow-only `ensure`, and the cap is per block not per process.

**Proposal (two layers, can land separately):**
- (a) Stop retaining large scratch: allocate scratch per call in a call-local pool (size = active
  workers, freed when `parallel_for` returns), or after the job shrink thread-local buffers above a
  small threshold (e.g., 1–4 MiB/worker). Expected saving: **up to 608 MB retained** (d20 n1e6
  T16; 480 MB at d10; 128 MB at d5; worst case 1 GiB at 16 threads, 4 GiB at 64). Does not change
  call peak; low risk; validate no allocation churn for repeated small calls by keeping a small
  cache.
- (b) Cap total scratch across workers (e.g., new `scratch_bytes` or default total 128–256 MiB):
  `memory_cap_rows = max(1024, total_budget / (16 * slots * nt))` instead of per-block cap.
  At d20 n1e6 T16, 256 MiB total reduces block rows from 62,500 to ~26,860 and peak/retained
  scratch from ~624 MB to ~256 MiB (saves ~370 MB; 128 MiB saves ~500 MB). Risk: more row blocks
  means repeated table passes; measure throughput before choosing a default (docs already note
  256-row blocks were 2.4x slower; 10–27k rows are far larger). Keep the per-block cap too.
- Validation: compare outputs bit-for-bit across threads (`tests/test_sampling.py`); benchmark
  d = 10/20 n = 1e5/1e6 at 1/4/16 threads for regression; measure retained RSS after a large call
  with `psutil` (script `retention`/`cpu-child` retained scratch).

### 2. `VineSampler` host setup duplicates tables 3–4x, wastes unused directions, and keeps CPU tables alive in batches (very high savings, medium risk)

**What:** `_core.cpp:615-644` (`export_tables` calls `prepare_many` with dir_mask 3, copies every
edge's h1 and h2 into new numpy arrays) + `_sampling.py:386-394` (Python copies only `keys`
directions again into a second buffer). Measured single model d = 20 fp64: host peak delta
**1,540.7 MB** = 527.1 C++ tables + 527.1 returned arrays + 452.1 staging buffer + 31.6 Grid;
fp32 still 527.1 returned float64 arrays -> **1,314.7 MB**. Directions built vs used: d = 2 wastes
1/2 dirs (50%), d = 5 7/20 (35%), d = 10 18/80 (22.5%, 43.5 MB), d = 20 31/218 (14.2%, 75 MB).
For batch K = 16 d = 10, the vines retain **3,094 MB** of C++ tables (still fp64 under fp32 dtype)
and host setup peak is ~**3.7 GB**; K = 16 d = 20 retains ~8.4 GB and peaks ~10 GB. Also
`VineSampler` keeps `self.vines` (`_sampling.py:307`), so this memory stays until the sampler and
the user's vines are deleted; `release_tables()` exists in C++ (`pair.hpp:418`, `hfunc.cpp:753`)
but is not exposed to Python. Deleting the model only leaves ~231 MB because of the BlockPool
(finding 5).

**Why:** no direction-filtered/destination-buffer export API, and tables are cached in the model by
`prepare_many` even when only exported to a device.

**Proposal:**
- Add a C++ binding `Vinecop.export_tables_into(edges, need1, need2, out, num_threads=0)` that
  takes a preallocated writable numpy buffer (float64 or float32) with shape `(E, TSZ)`, builds
  only requested directions via `PairCopula::prepare_many_dirs(..., with_guides=false)`
  (`pair.hpp:406-416`), and copies each requested table into its destination row directly (cast to
  float32 in C++ if requested). In `VineSampler._export`, allocate one `buf` (or a pinned torch CPU
  tensor viewed as numpy) and call this once per model; no Python list of arrays, no second copy.
  Expected: d20 fp64 host peak delta 1,541 MB -> ~904 MB (C++ 452 + buf 452; save ~640 MB, 42%);
  fp32 -> ~678 MB (save ~637 MB, 48%). Batch K=16 d10 peak drops by ~2×(80-62) dirs per model
  plus no array list (host retained 3.1 GB if CPU tables kept; ~0.3 GB if released).
- Release the core tables in `_export` after the model has been copied (call a new Python-visible
  `release_tables()` on each pair copula, or add `keep_cpu_tables=False` / `release_cpu_tables=True`
  with an opt-out; document that subsequent CPU transforms rebuild tables, ~0.09 s at d10 and
  ~0.23 s at d20 with 4 threads). This reduces batch K=16 d10 host retained from **3.1 GB to
  ~0.2 GB** (BlockPool) and K=16 d20 from **8.4 GB to ~0.2 GB**; peak to ~0.3–0.7 GB. Also stop
  keeping `self.vines` after `__init__` if the vines are not otherwise needed (only `K`, `d` are
  used after export; `_sampling.py:306-345`).
- Consider chunking/pinning the host-to-device copy (`buf` is pageable; PyTorch may stage a full
  copy internally). A pinned host buffer or copy in e.g. 64–128 MB slices bounds driver staging
  memory; validate peak with torch on CUDA.
- Risk: changes internal C++/Python API; test table equality bit-for-bit (fp64) / exact float32
  rounding; validate CPU methods after release; benchmark setup time (export currently 0.165 s d10
  / 0.444 s d20 for one model at 4T).

### 3. `VineSampler` `chunk_rows` is per model, not per batch; defaults let batch U/Z exceed GPU memory (high savings, low–medium risk)

**What:** `_sampling.py:472-482` only chunks when `n > chunk_rows` (per-model rows), while
`_run_chunk` allocates `U` and `Z` of shape `(nslots, K*m)` (`_sampling.py:484-492`). The docstring
bound `K * chunk_rows * nslots * 16` is 8.3 GB for K=16, d=10, fp64 with defaults. Accounting:
K=16 d=10 n=1e6 fp64 U+Z = **6.4 GB**, total estimated peak **13.4 GB** (>10 GB RTX 3080); fp32
U+Z 3.2 GB, peak ~7.1 GB. K=16 d=20 n=1e6 fp64 U+Z **12.8 GB**, peak ~29.3 GB (even tables alone
7.5 GB); fp32 U+Z 6.4 GB, peak ~15.4 GB.

**Proposal:** interpret `chunk_rows` as a total-rows budget across the batch (e.g.,
`m = max(1, min(n, chunk_rows // K))` or rename/add `max_rows_total` and default 1<<20 total), so
`K*m <= chunk_rows`. Then K=16 d10 n=1e6 fp64 U+Z becomes ~400 MB (16x lower) and estimated peak
~5.6 GB (fits 10 GB); fp32 ~2.9 GB. K=16 d20 n=1e6 fp64 peak ~13.8 GB (tables 7.5 + full input/
output 5.1 GB still >10 GB; fp32 ~7.1 GB fits). For n <= chunk_rows and K=1 nothing changes.
Risk: chunk boundaries change (results are row-independent, so outputs should be identical for
inverse/rosenblatt; tests compare GPU vs CPU and batch slice); update docstring and benchmark
batch rows.

### 4. `VineSampler.simulate` allocates the full RNG input regardless of `chunk_rows` (high savings, medium risk)

**What:** `_sampling.py:465-470`: `w = torch.rand((K, n, d))` before `_run`. This is a full
`K*n*d*itemsize` buffer in addition to output and chunk state; chunking `_run` does not bound it.
Measured sizes: K=1 d=20 n=1e6 fp64 **160 MB**; K=16 d=10 n=1e6 fp64 **1,280 MB**; K=16 d=20
n=1e6 fp64 **2,560 MB** (fp32 halves). It also makes the chunk_rows memory promise untrue for
`simulate`.

**Proposal:** when chunking (or at a new row chunk size), allocate output `[K,n,d]` (or `[n,d]`
unbatched) and draw `w_chunk = torch.rand((K,m,d), generator=generator, ...)` inside the chunk loop,
run `_run_chunk` on the chunk and write into the output chunk; keep the single-draw path when
`n <= chunk_rows` and `K*n <= chunk_rows` so existing n <= 1e6 behavior is unchanged. Expected
savings: full `w` buffer (bytes above; e.g., 2.56 GB K16 d20 n1e6 fp64, 1.28 GB d10, 160 MB K1
d20), and enables bounded-memory simulate when the chunk budget is set. Risk: RNG stream ordering
across chunks may differ from one big `torch.rand` (CPU torch generator is sequential; validate
with generators on CPU and CUDA; if bit-identical streams matter, only chunk when user opts in or
preserve offsets by drawing per-chunk with explicit offset/Philox handling). Validate shape/range
and existing `test_simulate_shape_and_range`.

### 5. C++ `AlignedVector::BlockPool` caches 192 MiB of freed tables indefinitely; `Grid` stays 31.6 MB (medium–high savings, low risk)

**What:** `pair.hpp:225-263`, `POOL_CAP = 192 << 20`. Every table block is 2,417,856 B; after
deleting a model, 83 blocks (~200.7 MB decimal) remain in the process-wide pool plus 31.6 MB Grid.
Measured RSS after deleting d = 10 model: **+231 MB** over baseline; d = 20: **+236.6 MB**; d = 2
also +42 MB (31.6 Grid + 4.8 cached + allocator). Rebuilding another model reuses the blocks (good
for repeated builds, but defeats `release_tables()` as a way to give memory back).

**Proposal:** lower `POOL_CAP` (e.g., 0–32 MiB) or add a Python/C++ `release_shared_buffers()`
clearing the pool and optionally `Grid` when memory matters; make it configurable via env/API. Or
cache only small blocks. Expected saving: up to **192 MiB host** per process after models are
dropped/released; also makes finding 2's release effective. Risk: extra mmap/page-fault cost for
repeated table builds (measure table build time; table fill/bandwidth likely dominates). Validate
with repeated model build/delete loop (script export-child already measures `after_del_v_delta`).

### 6. Direction-only table build in CPU `run_plan` and `export_tables` (medium savings, low risk)

**What:** `run_plan` calls `prepare_many(uniq, ..., dir_mask=3)` (`sample.cpp:93`), and
`export_tables` uses default `dir_mask=3` (`_core.cpp:631`). Plans use 1/13/62/187 of 2/20/80/218
directions; C++ builds both directions of every touched edge, wasting **14.2–50%** of table memory
and build work: d2 2.4 MB (50%), d5 16.9 MB (35%), d10 43.5 MB (22.5%), d20 75.0 MB (14.2%).
Guides are lazily built only for inverse directions, so this is purely h1/h2 tables.

**Proposal:** in `run_plan`, accumulate per-unique-copula `need1/need2` from op kinds (kind 0/2 ->
h1, 1/3 -> h2) and call `PairCopula::prepare_many_dirs(cops, need1, need2, n, num_threads, false)`
(`pair.hpp:406-416`); in `export_tables`/new `export_tables_into`, pass per-edge direction flags.
Expected: d20 CPU table footprint 527 -> 452 MB (save 75 MB), d10 193 -> 150 MB (save 43.5 MB),
d5 48.4 -> 31.4 MB, d2 4.8 -> 2.4 MB; also ~14–35% faster first table build. Risk: low; the
kernel/table layout is unchanged; validate outputs bit-for-bit and `test_sampling` table tests.

### 7. CPU `Vinecop.simulate` allocates a full RNG input array (medium savings, low risk)

**What:** `_vinecop.py:379-385`: `rng.random((n, self.dim))` then `inverse_rosenblatt`. Measured
extra peak versus inverse: **+165.7 MB** at d20 n1e6 T16 (933.8 vs 768.1 delta), +85.1 MB d10,
+45.0 MB d5; theory `n*d*8` (160 MB at d20 n1e6).

**Proposal:** allocate output `np.empty((n,d))`; loop over row chunks (e.g., 262144 rows, multiple
of 4) drawing `w_chunk = rng.random((m,d))` and calling the plan on the chunk into the output
slice; this also caps PlanScratch if combined with smaller chunks. Verified in this environment:
`np.random.default_rng(seed).random((n,d))` equals the concatenation of row-chunked
`rng.random((m,d))` calls exactly (PCG64 stream is shape-independent; tested n up to 1e6, chunks
4..262144). Choose chunk sizes multiple of 4 to keep AVX2 lanes/scalar tail behavior identical;
results should be bit-identical to current for same threads. Expected saving: up to `n*d*8`
(160 MB at d20 n1e6; 80 MB d10; 40 MB d5; 16 MB d2) in peak, plus possible scratch reduction.
Risk: low; validate `simulate` equality with existing outputs across seeds/dims and thread counts.

### 8. GPU `_as_input` validation allocates 4 full-size bool tensors (medium savings, low risk)

**What:** `_sampling.py:451-453`: `torch.isfinite(x).all()` plus `(x >= 0) & (x <= 1)` produces
~4 temporary bool tensors of `K*n*d` bytes (plus reduction temporaries). Sizes: K1 d20 n1e6 fp64
**80 MB**; K16 d10 n1e5 **64 MB**; K16 d20 n1e6 **1.28 GB**. NaN/inf values fail the range check
anyway (comparisons false).

**Proposal:** validate with scalar reductions and no bool tensor: e.g., `lo, hi = torch.aminmax(x)`
(or `min`/`max` which propagate NaN), check `lo >= 0 and hi <= 1`; if it fails, inspect scalar
finite-ness / run `torch.isfinite(x)` only on the error path to preserve the distinct error
message. Or validate inside the chunk loop over 1M-element slices. Expected saving: ~3–4 * K*n*d
bytes peak (80 MB single d20 n1e6 fp64; up to 1.28 GB K16 d20 n1e6). Risk: low; verify torch
NaN propagation and preserve `test_rejects_non_uniform_inputs` messages; also check non-contiguous
inputs behavior (no copy).

### 9. GPU output gather + `.contiguous()` duplicates the output buffer (medium–high savings, medium risk)

**What:** `_run_chunk` does `res = U[self._out_idx[which]]` (advanced indexing copy, shape
`[d,K,m]`) and `_run` does `.contiguous()` on the permuted view for single-chunk calls, so both
`res` (`d*K*m*itemsize`) and the contiguous output (`K*m*d*itemsize`) coexist
(`_sampling.py:511-512, 476-477`). At K1 d20 n1e6 fp64 that is **+160 MB** peak (res on top of
output); at K16 d20 n1e6 **+2.56 GB**; K16 d10 n1e6 **+1.28 GB**; fp32 halves. For chunked calls
`res` is still a `d*K*m` temporary per chunk.

**Proposal:** write the output directly without the intermediate gather: allocate/use the
`[K,m,d]` output slice and fill columns with `out[..., j] = U[out_slots[j]].view(K, m)` (d small
kernel launches, j = 0..d-1; or a custom gather-transpose kernel / Triton epilogue), or use
`torch.index_select(..., out=...)`-style fused copy if available. Removes the `res` temporary
(and for single-chunk returns the contiguous output directly). Expected saving: `d*K*m*itemsize`
peak (160 MB K1 d20 n1e6; 2.56 GB K16 d20 n1e6 fp64; 1.28 GB K16 d10). Risk: medium-low; adds up
to d launches per chunk (small vs plan cost); validate exact output values/shape/contiguity and
both torch/Triton backends; for chunked `_run`, keep writing into `out[:,lo:hi]` without res.

### 10. Torch fallback `_levels_torch` materializes `[points,8]` tensors and cannot bound rows (high savings on fallback, medium risk)

**What:** `_sampling.py:147-171, 514-540`. `step = max(1, (1<<20)//(K*m))` limits ops per call but
minimum points is `K*m = N`; `_stencil` builds ~6 `[P,8]` arrays and `_Comb.__call__` builds
`[P,8]` index/value/product arrays (~576 B/row fp64 + index/model vectors ~50 B/row). At N=1e6
this is ~0.6 GB transient; at N=16e6 ~9–10 GB (fp32 ~half). This affects `backend="torch"` on CPU
and CUDA (reference/fallback path; tests use it on CPU).

**Proposal:** loop over row chunks inside `_levels_torch` (e.g., 1<<16–1<<18 rows per pass,
writing into `U`/`Z` slices) so `P <= row_chunk * step`; reduce the op step budget accordingly.
Rewrite `_Comb.__call__` to accumulate the 8 stencil columns one at a time (`off = base+node*NS+m*MS`;
for k in range(8): sum += load(T+off+k)*w_k) avoiding `[P,8]` tensors (8x smaller transient), and
compute `_stencil` weights in a lean loop or preallocated buffers instead of six `[P,8]` temporaries.
Expected: transient ~576 B/row -> well under ~100 B/row (and bound by row chunk); caps at
~0.1 GB rather than ~10 GB for N=16e6, while preserving reference semantics. Risk: accumulation
order changes can flip last bits; tests compare 1e-10 to CPU; validate tolerance, torch CPU tests,
and NaN/clamp behavior.

### 11. GPU guide-build chunk temporaries (~77 MB) (low–medium savings, low risk)

**What:** `_build_guides` uses `chunk = 32` (`_sampling.py:409-430`): `H` copy (25.3 MB) + ~8
`[32,385,65]` temporaries (6.4 MB each) = ~77 MB transient per chunk for E >= 32 (d = 10/20);
d = 5 ~31 MB. PyTorch's caching allocator keeps the freed blocks.

**Proposal:** reduce `chunk` adaptively to e.g. 8 (or 4) or process one conditioning-block slice at
a time; chunk=8 gives ~19 MB peak (save ~58 MB at d = 10/20; ~14 MB at d = 5), ~4x. Also drop
the `q = ...expand(...).contiguous()` allocation if `torch.searchsorted` accepts the expanded
view (or reshape p once), and avoid a separate `pos.permute(...).to(float32)` copy by writing
`gde` with a transposed view/copy. Risk: low; guides are computed identically (validate equality
of `s.guides` before/after, and setup time; guide build is a few chunks/model and part of the
1.2–1.5 s batch setup in docs).

### 12. Minor/smaller opportunities

- **CPU Z-slot compaction:** only 2 slots (d = 10/20) or 0–2 (d = 5) never need a normal score;
  saving ~5–10% of scratch (d = 20 T16 ~30–60 MB of 624 MB) for moderate changes in `run_plan`
  and kernel signatures (`out_z` already exists; `_allocate` marks need_z). Low priority.
- **Bicop.simulate intermediate:** `u2 = self._c.hinv1(w)` 8 MB at n=1e6 then `w[:,1] = u2`
  (`_bicop.py:573-576`); write the inverse directly into the output column or chunked simulate
  (saves ≤8 MB, one copy). `_Swapped._sw` full copy (`_vinecop.py:651-654`) can be avoided by
  passing a swapped flag to the core; saves 16n bytes on swapped pair-copula calls.
- **Table-build scratch per worker:** `eta/deta/rowsbuf` allocated per chunk in `hfunc.cpp:682-685`
  (49 chunks at d = 20, ~0.54 MB per allocation); reusing a thread-local/per-worker scratch across
  chunks would remove allocator churn and the ~8.7 MB T16 RSS delta (measured table build delta
  569.9 MB T1 vs 578.2 MB T16 at d20). Low priority.
- **E=0 identity vine:** `VineSampler._export` allocates `[K, max(E,1), TSZ]` tables/guides even
  when `keys` is empty (`_sampling.py:379-396`); K=16 identity batches waste ~38.7 MB fp64 +
  1.6 MB guides. Use shape `(K,0,TSZ)` / skip when E==0 and short-circuit `_run_chunk` (no ops).
- **Host/output copies in host mode:** `inverse_rosenblatt(np_array)` validates/transfers host ->
  device and output `.cpu().numpy()` makes a host copy; unavoidable for API shape, but document
  device-input/output path (already in design doc). Pin host input/output if repeatedly transferring.
- **Bicop table-call validation/copy:** `as_unit_array` is already zero-copy for float64 C-order;
  only non-contiguous/non-float64 inputs copy (generic numpy behavior). Not worth changing.

## Things already near-optimal / not worth changing

- **Plan compilation/storage:** SSA op arrays are 5–8 KB at d = 20; `_plans` caches both directions
  per model; CUDA schedule constants/remaps/levels are < 20 KB. No meaningful memory to save.
- **Slot allocation & reuse:** linear-scan slots already keep nslots ~2d and reuse across levels
  (`_allocate`, `_schedule`); U/Z are reused by all ops. Z compaction only 5–10%.
- **CPU table layout + AVX2/generic kernels:** tables are one flat aligned array; no per-call
  scratch except the bounded plan scratch; kernel paths themselves allocate nothing.
- **CPU `to_numpy` / `as_unit_array`:** output vectors are moved, not copied, into numpy owners
  (`_core.cpp:27-39`); input validation uses two scalar reductions (`min/max`) not boolean arrays
  for contiguous float64 input (`_util.py:5-20`).
- **Bicop batch path:** `map_pairs_table` uses a thread-local 96 KB `PairScratch` and 4096-row
  blocks; measured peak above input is just the 8 MB output; no full-size temporary.
- **GPU tables/guides instead of recompute:** tables are the dominant cost for exact CPU-matching
  evaluation; guides add only 4.1% fp64 / 8.3% fp32 and are needed for fast inverse tails. fp32
  halves tables but has documented tail/round-trip accuracy limits (design doc), so it is a
  user-selected tradeoff, not a bug.
- **Triton runtime workspace:** no shared-memory buffers or temporary device tensors are allocated
  per launch; register-only 1-D kernels with 48/80 registers and no spills (design doc); `run_levels`
  only launches kernels and reshapes views. Near-optimal given the algorithm.
- **Single H2D copy per model in `_export`:** assembling the model's tables into one contiguous
  host buffer and copying once is the right pattern; the waste is the extra list copies/directions
  and retained CPU tables (findings 2/6), not the single-transfer design. Likewise host buffer
  reuse across K is good; only the `arrs` old-value lifetime needs fixing.
- **`Grid` one-time build:** 31.6 MB process-wide is large relative to a single d = 2 model (4.8 MB
  tables), but it is shared across all copulas and reused for every table build; clearing it when
  memory matters is a minor option (finding 5), not worth restructuring the build path for normal
  use.
- **Bench harnesses (`benchmarks/sampling.py`, `sampling_gpu.py`):** they measure time and reuse
  fitted models; their setup rows construct fresh models and delete them, which leaks into the
  BlockPool (192 MiB) and shows up as retained RSS between setup and timing rows, but the GPU
  `setup` numbers report `table_bytes`/`guide_bytes` only from the sampler properties and do not
  include host export peaks. If a benchmark adds memory columns, use the isolated subprocess and
  formulas in `benchmarks/memory/sampling-gpu.py`.
