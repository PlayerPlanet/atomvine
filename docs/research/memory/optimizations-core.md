# Core memory optimizations (ATOMS8 pair copulas, h-tables and evaluation)

Scope implemented in this pass: `cpp/include/atomvine/pair.hpp`, `cpp/src/pair.cpp`,
`cpp/src/hfunc.cpp`, `src/atomvine/_core.cpp` (ATOMS8/Bicop bindings only) and
`tests/test_core_optimizations.py`. No edits were made to `cpp/src/vine.cpp`,
`cpp/src/sample.cpp`, `cpp/src/sink4.cpp`, `cpp/src/table_avx2.cpp`,
`cpp/src/kernels_avx2.cpp`, `src/atomvine/_bicop.py` or any torch/GPU file.
`table_avx2.cpp` and `kernels_*.cpp` needed no changes because the grid reflection is
local to `hfunc.cpp` and reuses the existing atom-row kernel only in the non-default
fallback.

Environment and build (this worktree only):
`/tmp/boats/bf8dc1e4c/tmp/opencode/venv-opt-core`, `uv pip install -e '.[test]'`
(Release build, Linux x86-64, 16 logical CPUs, active `avx2` kernels, default table
layout `cond=384 run=256 corder=8 stride=392 cratio=1.0 quintic=1 guide=64 zclip=3.5`).
All memory measurements use `benchmarks/memory/core-fit-tables.py` in fresh subprocesses,
exactly as in `core-fit-tables.md`.

## Implemented changes

### 1. Bounded, evicting and trimmable aligned block pool (`pair.hpp`, `_core.cpp`)

`AlignedVector<...,64>::BlockPool` previously cached freed h-table/CDF blocks by exact
size until a fixed `POOL_CAP = 192 MiB`, never evicting and with no way to release them
from Python.

- Default cap reduced from **192 MiB to 32 MiB** (`AlignedVector::BlockPool::DEFAULT_CAP`).
- Releases are FIFO-evicted when the cap would be exceeded; `acquire()` still reuses
  exact-size blocks (preserving table-reuse speed and determinism). Blocks larger than
  the cap are deleted directly. Cached blocks are no longer swap-removed on acquire, so
  eviction age remains meaningful.
- Runtime controls: `ATOMVINE_POOL_CAP_MIB` environment variable (integer MiB, `0`
  disables caching) at pool init; thread-safe C++ statics `pool_bytes()`,
  `pool_blocks()`, `pool_cap()`, `set_pool_cap(cap_bytes)` and `trim_pool(keep_bytes)`.
- Python bindings on `_core`:
  - `_core.aligned_pool_stats()` -> `{"bytes", "blocks", "cap_bytes"}`
  - `_core.trim_memory_pool(max_bytes=0)` -> bytes released (oldest blocks evicted first)
  - `_core.set_aligned_pool_cap(cap_bytes)` -> previous cap, evicts excess immediately
  - `_core.PairCopula.release_tables()` bound to the existing C++ method, so a copula's
    h/CDF tables can be released from Python and then trimmed.
- Determinism/thread-safety: the mutex still guards all pool state; table values and
  table-build order are unchanged. A released/rebuild table was verified bitwise equal.

### 2. Bounded blocking for `logpdf` / `cdf` pair evaluation (`pair.cpp`, `hfunc.cpp`, `_core.cpp`)

Previously `PairCopula.logpdf` copied the interleaved input into `a(n), b(n)` (16n),
`PairCopula::logpdf_batch` allocated `zu(n), zv(n)` (another 16n), and `cdf` did the
same, giving 40n bytes peak for an 8n output. The C++ batch methods and Python bindings
now stream in bounded blocks:

- `PairCopula::logpdf_batch` and `PairCopula::cdf_batch` use a fixed 4096-row block
  (64 KiB scratch), multiple of the 4-lane SIMD width so results are bitwise identical.
- Added `PairCopula::cdf_z_batch(u, v, zu, zv, out, n)` so the binding can reuse its
  own score scratch instead of reallocating per block.
- `_core.cpp` uses `eval_interleaved_blocks`: one fixed scratch of four 4096-row buffers
  (~128 KiB) plus the 8n output, copying only one block of interleaved rows at a time
  and calling `score_batch` per block. `logpdf` and `cdf` bindings both use it.
- `map_pairs_table` (h-functions/inverses) now uses 1024-row blocks (still a multiple of
  4) so the persistent per-worker `PairScratch` is 24 KiB/worker instead of 96 KiB; its
  output is unchanged bitwise and thread-count independent.

### 3. Table-build scratch, CDF fill, eager Model validation and Hessian sharing

- `prepare_many_dirs` now allocates `eta`/`deta` for `tcap = min(TBLK, ntask)` tasks
  instead of always `TBLK = 6`; a single-direction/single-copula build allocates ~131 KiB
  of heap scratch per chunk callback instead of ~542 KiB (plus the 41 KiB stack scratch
  used to materialise reflected atom rows; see below). Larger batches still get the full
  `TBLK=6` batching.
- `CdfTable` uses `AlignedVector::resize(TABLE_SIZE)` instead of
  `assign(TABLE_SIZE, 0.0)`: every valid entry is written by the integration loop and
  padding is never read, removing a 2.42 MB write pass per first CDF table.
- `PairCopula(std::vector<double> theta, ...)` validates against the compile-time
  `NPARS = 52` instead of calling `Model::get().PF`. Constructing independence or stored
  copulas no longer builds the 1.7 MiB `Model` static (measured model delta 1,948 -> 64
  KiB). Error messages are unchanged.
- Removed the exact duplicate `Model::HqT = Model::HGrid`; `fit_eta` reads `M.HGrid`
  directly (saves 3,456 B). `Model::AtomT` was left as-is (needed by `fit_eta` layout).
- `PairCopula` stores the 52x52 Hessian as `std::shared_ptr<const std::vector<double>>`,
  so copying a fitted copula shares the immutable 21,632 B matrix instead of duplicating
  it; `hessian()` still returns `const std::vector<double>&` and `has_hessian()` still
  works. Fit outputs (parameters, Hessian, FitInfo, edf, iterations) are bitwise equal.

### 4. Grid atom reflection compression (`hfunc.cpp`)

`Grid` previously stored all 8 corner atoms for every one of the 385 conditioning nodes
at all 1025 running points (`At` 25,256,000 B) and their 257-node derivatives (`AtdB`
6,332,480 B): 31.73 MB total with small vectors. The conditioning grid is symmetric
(`node(NC-a) = -node(a)`), and the running grid is symmetric under `b -> NT-b` and
`(j,b) -> (NQT-1-j, NT-1-b)`; the six non-base atoms are reflections of Clayton(2) and
Gumbel(2) with exact index mappings and a derivative sign flip for `v`-reflected atoms.

- `Grid` now stores only the two base families (`NFAM = 2`: Clayton q=0, Gumbel q=4)
  for every conditioning node:
  - `At`: 25,256,000 -> **6,314,000 B**
  - `AtdB`: 6,332,480 -> **1,583,120 B**
  - total Grid source bytes: 31,729,040 -> **8,037,680 B** = 7,849 KiB / 7.67 MiB
    (**-23,691,360 B, -74.7%**, 23,136 KiB saved).
- `Grid::build` computes only the two base atoms per row with a scalar helper
  (`base_atom_grid_row`, mirroring `atom_values`/`atom_values_grad` formulas) instead of
  computing all 8 through the atom grid kernel; in the default path this also reduces
  grid-build work and removes the 65.6 KiB `side` scratch. Non-uniform
  `ATOMVINE_HT_CRATIO > 1` builds keep the full 8-atom layout via
  `if constexpr (Grid::REFLECT)` fallback (syntax-checked with
  `ATOMVINE_HT_CRATIO=1.2` and `ATOMVINE_HT_GL=4`).
- `fill_atom_rows` materialises the 4 reflected-in-`v` atom rows into a per-call stack
  scratch (`4*NR` values + `4*NB` derivatives = 41 KiB) and points the 4 unreflected rows
  directly into Grid; used by `build_row_into`, `build_row_pair_into` and
  `prepare_many_dirs`.

## Before/after memory metrics (KiB, fresh subprocess per row)

Reproducer commands used:
```bash
PY=/tmp/boats/bf8dc1e4c/tmp/opencode/venv-opt-core/bin/python
$PY benchmarks/memory/core-fit-tables.py --suite baseline --json
$PY benchmarks/memory/core-fit-tables.py --suite tables --json
$PY benchmarks/memory/core-fit-tables.py --suite pool --json
$PY benchmarks/memory/core-fit-tables.py --suite eval --json
```

### Aligned pool suite (`--suite pool`)

| Scenario | Before | After | Delta |
|---|---:|---:|---:|
| k=4, live KiB | 10,456 | 9,456 | -1,000 |
| k=4, retained after drop KiB | 10,456 | 9,456 | -1,000 |
| k=4, recreated live KiB | 10,468 | 9,456 | -1,012 |
| k=4, final retained KiB | 10,468 | 9,456 | -1,012 |
| k=90, live KiB | 214,356 | 212,792 | -1,564 |
| k=90, retained after drop KiB | **200,172** | **33,124** | **-167,048** |
| k=90, recreated live KiB | 214,340 | 212,580 | -1,760 |
| k=90, final retained KiB | **197,792** | **30,760** | **-167,032** |

The 90-table churn retains at most the 32 MiB cap (~13 blocks) instead of ~192 MiB;
recreated live RSS is unchanged (table blocks are reused; the cap allows reuse of 13
blocks and only the remainder allocates fresh). The reproducer's printed
`pool_cap_mib: 192` field is a hard-coded constant in the unchanged benchmark script; the
actual runtime cap is reported by `_core.aligned_pool_stats()["cap_bytes"] = 33,554,432`.

### Tables / Grid suite (`--suite tables`)

| Stage | Metric | Before | After | Delta |
|---|---|---:|---:|---:|
| `h1-cold` | peak KiB | **36,408** | **10,540** | **-25,868 (-71.0%)** |
| `h1-cold` | live trimmed KiB | 36,212 | 10,404 | -25,808 |
| `h1-cold` | retained after drop KiB | 36,212 | 10,404 | -25,808 |
| `h1` | peak KiB | 2,864 | 2,500 | -364 |
| `h1` | live trimmed KiB | 2,728 | 2,364 | -364 |
| `h1` | retained after drop KiB | 2,728 | 2,364 | -364 |
| `h2` | peak KiB | 2,504 | 2,500 | -4 |
| `h2` | live trimmed / retained KiB | 2,368 / 2,368 | 2,364 / 2,364 | -4 |
| `guide` | peak / live / retained KiB | 100 / 100 / 0 | 96 / 96 / 0 | -4 |
| `cdf` | peak KiB | 2,368 | 2,364 | -4 |
| `cdf` | live trimmed / retained KiB | 2,364 / 2,364 | 2,364 / 2,364 | 0 |
| `multi` (5 Bicops, n=10k) | after fit KiB | 3,200 | 3,148 | -52 |
| | after h1 KiB | 49,036 | 23,076 | -25,960 |
| | after h2 KiB | 60,992 | 34,896 | -26,096 |
| | after cdf KiB | 72,812 | 46,716 | -26,096 |
| | after drop KiB | 72,116 | 46,008 | -26,108 |

The first `hfunc1` growth now matches the compressed 7.67 MiB Grid + 2.31 MiB h1 table
plus small allocator overhead (10.3 MiB total vs 35.5 MiB before). Note the reproducer's
reported `grid_bytes` field (31,729,040) still uses the pre-change source formula and is
not updated (benchmark file was out of scope); the measured RSS drop reflects the actual
8,037,680 B Grid. `multi`'s after-drop reduction is 22.6 MiB Grid plus the pool cap
holding 13 of 15 released blocks (~30.7 MiB) instead of all 15 (~35.4 MiB).

### Pair evaluation suite (`--suite eval`)

| Operation (n, threads) | Metric | Before | After | Delta |
|---|---|---:|---:|---:|
| `logpdf` (100k) | peak KiB | **3,748** | **908** | **-2,840 (-75.8%)** |
| | live trimmed / retained KiB | 788 / 4 | 784 / 0 | -4 / -4 |
| `cdf` (100k) | peak KiB | **3,400** | **916** | **-2,484 (-73.1%)** |
| | live trimmed / retained KiB | 784 / 0 | 784 / 0 | 0 |
| `hfunc1` (100k, 1T) | peak / live trimmed / retained KiB | 884 / 880 / 96 | 804 / 804 / 20 | -80 / -76 / -76 |
| `hinv1` (100k, 1T) | peak / live trimmed / retained KiB | 884 / 880 / 96 | 800 / 800 / 16 | -84 / -80 / -80 |
| `logpdf` (1M) | peak KiB | **38,924** | **7,940** | **-30,984 (-79.6%)** |
| | live trimmed / retained KiB | 7,820 / 4 | 7,816 / 0 | -4 / -4 |
| `cdf` (1M) | peak KiB | **38,344** | **7,948** | **-30,396 (-79.3%)** |
| | live trimmed / retained KiB | 7,816 / 0 | 7,816 / 0 | 0 |
| `hfunc1` (1M, 1T) | peak KiB | 7,916 | 7,836 | -80 |
| | live trimmed / retained KiB | 7,912 / 96 | 7,836 / 20 | -76 / -76 |
| `hfunc1` (200k, 1T) | peak / live trimmed / retained KiB | 1,660 / 1,660 / 96 | 1,584 / 1,584 / 20 | -76 / -76 / -76 |
| `hfunc1` (200k, 16T) | peak / live trimmed / retained KiB | 1,972 / 1,972 / 408 | 1,848 / 1,844 / 280 | -124 / -128 / -128 |

At n=1M, `logpdf`/`cdf` peaks drop from ~38.9/38.3 MiB to ~7.9 MiB (essentially the
8n output plus fixed ~128 KiB scratch + allocator overhead), saving ~30 MiB each. The
per-worker `PairScratch` is reduced to 24 KiB (96 -> 20 KiB measured 1-thread retained;
16-thread retained 280 KiB vs 408 KiB before and 1.5 MiB ceiling).

### Import / model / fit suite (`--suite baseline`)

| Operation | Metric | Before | After | Delta |
|---|---|---:|---:|---:|
| Import numpy+atomvine | VmRSS KiB | 31,872 | 31,996 | +124 (run-to-run page layout) |
| First zero `PairCopula` constructor | delta KiB | **1,948** | **64** | **-1,884 (-96.7%)** |
| Fit warm core n=100 | peak / live trimmed KiB | 404 / 24 | 404 / 28 | 0 / +4 |
| Fit warm core n=1,000 | peak / live trimmed KiB | 392 / 24 | 396 / 28 | +4 / +4 |
| Fit warm core n=10,000 | peak / live trimmed KiB | 668 / 32 | 672 / 24 | +4 / -8 |
| Fit warm core n=100,000 | peak / live trimmed / retained KiB | 3,076 / 20 / 0 | 3,296 / 24 / 0 | +220 / +4 / 0 |
| Fit warm Python n=100,000 | peak / live trimmed / retained KiB | 3,152 / 1,588 / 4 | 3,360 / 1,592 / 4 | +208 / +4 / 0 |
| Fit cold core n=100,000 | peak / live trimmed / retained KiB | 5,392 / 2,212 / 2,188 | 5,320 / 2,200 / 2,176 | -72 / -12 / -12 |

Fit peaks are unchanged within allocator/heap-layout noise (the n=100k peak has also
been reported as 3,304 KiB in `core-fit-tables.md`) because the full-size fit input/score
copies (finding 4) were not changed in this pass; the lazy constructor and Hessian
sharing savings are reflected in the model delta and copy/sharing paths. Cold fit still
builds Model + static SubGrid as before (needed by fit). The Python fit live trimmed
~1,590 KiB is the unchanged `_FitState.data` copy (finding 5, owned by another agent).

## Correctness, bitwise and thread-determinism checks

- `pytest -q` (full default suite, `-m 'not slow'`): **303 passed, 16 skipped, 5
  deselected** (skips: missing optional pyvinecopulib/torch/pymc/jax packages; no
  failures).
- Focused core tests: `pytest -q tests/test_core_optimizations.py
  tests/test_hfunc.py` (38 passed after additions: 7 in core-optimization + 31 hfunc),
  `tests/test_bicop.py tests/test_laplace.py tests/test_structure.py` (47 passed, 2
  skipped: pyvinecopulib not installed).
- New tests in `tests/test_core_optimizations.py`:
  - `test_aligned_pool_is_bounded_trimmable_and_reusable` checks the 2-block cap, FIFO
    eviction bound, `release_tables()`, `trim_memory_pool()` keep/full trim counts,
    bitwise identical rebuild after trim, and cap=0 disabling cache.
  - `test_aligned_pool_cap_env_override` checks `ATOMVINE_POOL_CAP_MIB=3`.
  - `test_batch_logpdf_and_cdf_are_block_invariant` checks full-vs-split output at
    4096-row boundaries bitwise, sizes 0/1/3/5/4095/4097, determinism, and generic
    kernels.
- Numerical parity against pre-change build (same source commit `4a630b3`, outputs
  captured to `/tmp/.../core_baseline_outputs.npz`, compare on 70 arrays):
  - `logpdf` batch outputs are **bitwise identical** across sizes
    1/3/4/5/4095/4096/4097/8192/8193/100000 for random-theta and fitted copulas.
  - Fit parameters, Hessian, FitInfo (`mhat`, `grad`, `grad_max`, `status`), `edf`,
    `iterations` are **bitwise identical**.
  - h-function/CDF tables (exported h1/h2 for fitted 2D vine, compared to baseline):
    h1 max abs diff `3.32e-14` (relative to max `3.08e-14`), h2 max abs diff `4.56e-14`;
    no NaNs/infs. Dense hfunc1/hfunc2 outputs differ by <=`1.15e-14` absolute;
    cdf <=`8.9e-16`; h-inverse outputs <=`3.8e-9` where inverse conditioning amplifies
    the ~1e-14 table rounding. These differences are from the reflected grid's scalar
    base-atom rounding, not from blocking (full-vs-split batch calls at block boundaries
    are bitwise equal in the new build). All well inside the `2e-6` table accuracy budget.
  - Existing table-vs-exact (`<2e-6`), direction-order bitwise invariance, fit
    thread-invariance bitwise, generic-vs-AVX2, CDF and Laplace tests pass.
- Thread determinism: table build and evaluation blocking are row/element independent;
  new block-boundary tests pass bitwise for AVX2 and generic; existing fit/select
  deterministic thread tests pass.

## Performance sanity

- First table build in a fresh process (`hfunc1(..., num_threads=1)` on a tiny query):
  ~12 ms including compressed Grid build; second direction ~5 ms; warm 1M-point
  `hfunc1` single-thread ~31 ms. This is not slower than the pre-change ~64 ms first
  table / ~8 ms subsequent measurements in `core-fit-tables.md`; scalar base-atom grid
  construction replaced the 8-atom AVX2 grid fill, offsetting serial table build.
- `prepare_parallel` now honors the user's `num_threads` for `hfunc1/hfunc2/hinv1/hinv2`
  table builds (previously always passed 0 = all hardware threads even for
  `num_threads=1`); `Vinecop`/selection calls `prepare_many` with their configured
  thread count unchanged.
- Pool reuse remains exact-size and FIFO; k=4/k=90 recreated live RSS matches baseline
  (no table-build slowdown observed; table blocks within the 32 MiB cap are reused).
- CdfTable `resize` removes a 2.4 MB zero-fill pass per CDF table; no timing regression.
- Detailed wall-time benchmarking was not used as a gate because the host is shared;
  memory measurements are RSS deltas from fresh subprocesses.

## Skipped items, residual costs and follow-ups

- **Finding 4 (fit input/score copies, 32n peak, ~3.0 MiB at n=100k)** was not
  implemented in this pass. `_core.cpp` `fit` still copies the n x 2 input into
  `a(n), b(n)` and `PairCopula::fit` scores missing normal scores into `zu(n), zv(n)`.
  Follow-up: add a blocked chunk accessor/fit entry point (CH=2048, multiple of 4) so
  `fit_impl` calls `score_batch` per chunk and `_core.cpp` copies one interleaved block
  at a time; validate bitwise parameter/Hessian/FitInfo parity as captured above.
- **Finding 5 (`_FitState.data`, 16n per fitted Python `Bicop`, 1,588 KiB live at
  n=100k)** lives in `src/atomvine/_bicop.py`, owned by another agent; not edited.
  Options elsewhere: `keep_data=False` / `drop_fit_data()` with clear errors from
  covariance/bootstrap/symmetry helpers, or documented opt-in retention.
- **Grid static lifetime**: the compressed Grid is still a process static (7.67 MiB)
  built on first table and kept for process life; releasing it safely would need
  synchronization with concurrent table builds and is not exposed. The remaining
  persistent table/Grid footprint after deletion is bounded by 32 MiB pool + 7.67 MiB
  Grid, controllable with `_core.trim_memory_pool()`/`ATOMVINE_POOL_CAP_MIB`.
- **Pool cap tuning risk**: lowering the default to 32 MiB reduces single-selection
  retention substantially but very table-heavy searches that exceed 13 live/released
  blocks may allocate/fault more blocks than the old 192 MiB cache. The cap is
  configurable at startup (`ATOMVINE_POOL_CAP_MIB`) or at runtime
  (`_core.set_aligned_pool_cap`); selection benchmark wall-time should be checked if the
  default is tuned further.
- **Grid reflection precision**: compressed tables are not bitwise identical to the old
  all-8-atom AVX2 grid (differences ~1e-14 from scalar base logs and non-exact
  `norm_cdf(±z)` symmetry); they are bitwise deterministic in the new build and pass all
  accuracy tests. Non-uniform `HT_CRATIO > 1` builds fall back to full 8-atom storage
  (`Grid::REFLECT=false`), syntax-checked but not runtime-accuracy tested here.
- **Worker scratch**: for a single task `eta`/`deta` now scale to 1/6 of former size
  (~131 KiB heap + 41 KiB stack vs ~542 KiB heap); for batches of >=6 tasks the full
  `TBLK=6` scratch remains (the batch is intentional for L2 table-line reuse). Pool
  trim and pool cap hooks are on `_core`; public `atomvine` re-exports were not added
  because `__init__.py`/`_bicop.py` are outside this pass's file scope.
- **CdfTable padding** is still uninitialized by design (never read); a future reader of
  padded columns would see indeterminate values. `Model::AtomT` (72 KiB) remains for
  `fit_eta` layout; removing it would need a kernel layout change.
