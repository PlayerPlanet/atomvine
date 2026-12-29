# Memory optimizations: vine fitting/selection and structure search

Branch: `research/opt-vine-memory` (based on `research/memory-profile`; memory report commit
`e4bf740`, baseline worktree HEAD `4a630b3`). Scope: `fit_structures` group state and
candidate-vine retention, sink4 path in `fit_structures`, `BatchScratch` retention, table batch
size, and the structure-search binding. Measurements use the reproducer from the memory report,
`benchmarks/memory/selection-structure.py`, on the same host (`intercal`, shared with parallel
work; peak/clean RSS are interpreted, wall times are noisy). All figures are **MiB**. "clean"
below is `rss_after_cleanup - rss_data` as in the memory report.

## 1. Changes

### 1.1 `fit_structures`: candidate chunking, streamed validation, no retained `z`/loss

`cpp/src/vine.cpp` (`Vinecop::fit_structures_impl`, `Vinecop::fit_structures`,
`Vinecop::fit_structures_losses`), `cpp/include/atomvine/vine.hpp`:

- `fit_structures` now processes candidate structures in chunks. The chunk size is adaptive:
  16 candidates when the estimated worst-case two-level group state fits in 96 MiB, otherwise
  8 (bounded in the 8–16 range suggested by the report). Per-unique-group training ranks and
  validation columns, `prev_groups`/`groups`, and candidate vines now scale with the chunk size
  instead of all `M`. The output order, per-candidate fit order, losses and edge states are
  unchanged; chunk boundaries only trade cross-chunk dedup at tree ≥ 2 for memory. Tree-1 fits
  depend only on the variable pair and are cached across chunks (only when there is more than one
  chunk; the per-chunk transforms are still recomputed).
- `GroupState` no longer stores `z1`/`z2` normal-score columns or a `loss` column. Parent normal
  scores are recomputed on demand with `PairCopula::score_batch` (root columns are still
  precomputed once); validation losses are computed per row block (2048 rows, multiple of 4 so
  the AVX2 tail alignment matches the full-array call) and added to candidate `val_out` in
  candidate edge order. The shared `losses` matrix is allocated once upfront and filled per chunk
  instead of keeping all M `val_out` vectors alive until the final transpose.
- Added the additive `Vinecop::fit_structures_losses` C++ entry point and
  `_core.Vinecop.fit_structures_losses` Python binding returning only the `(n_val, M)` losses
  matrix and discarding every candidate vine after its chunk. The existing public
  `_core.Vinecop.fit_structures` API and return type are unchanged.
- `src/atomvine/_search.py` now uses `fit_structures_losses`. With the default `refit=True` no
  candidate vine is retained at all; with `refit=False` the winning structure is fitted once on
  the training split via public `fit_structures` (one candidate, bitwise identical to the
  discarded training fit), then returned.

### 1.2 Mixed-family sink4 path in `fit_structures`

`cpp/src/vine.cpp` (`fit_one_edge`): when `family_sink4` is enabled, feature edges are binned
through a shared `sink4::RankBins(n)` (`counts`) and fitted with `sink4::Copula::fit_counts`,
using `loglik_ranks(ra, rb, u_of, n)` for the exact log-likelihood, exactly like the `select`
sink4 path. The per-edge `u(n)`, `v(n)` materialization and the extra rank-transform buffers
inside `sink4::Copula::fit` are gone. `fit_fixed_plan` (currently unused dead path) also shares
one `RankBins` per call.

### 1.3 Table batch size and validation block

`cpp/src/vine.cpp`: `fit_structures` builds h-tables in batches of 16 unique edges instead of 64
(reusing the atom grid within each batch, as before). This bounds live h-table allocations to at
most ~`16 × 2 × 2.306 ≈ 73.8 MiB` (both directions) instead of up to ~295 MiB for a 64-edge
batch.

### 1.4 Bounded thread-local scratch

`cpp/src/vine.cpp`:

- `BatchScratch` now splits `ensure` (transform buffers `a,b,za,zb`) from `ensure_lp` (adds the
  `lp` log-density buffer only where needed), so transform-only paths do not allocate/retain the
  5th `n`-double vector. `BatchScratch::shrink()` releases all five buffers.
- Added a small per-thread `ValScratch` (`za,zb`) for on-demand parent validation scores, also
  released at the end of a top-level operation.
- The persistent worker pool gained `run_on_all`; `Vinecop::select` and `fit_structures_impl`
  call `release_thread_scratch()` at return to shrink `BatchScratch`, `ValScratch` and `lp` on the
  calling thread and all pool workers without spawning a pool if it was never started.
- The worker-pool dispatch was made race-free: job fields and generation changes are published
  under the waiter mutex, workers snapshot job fields under that mutex, and completion is counted
  under it. The previous pool had a lost-wakeup window and could mix job fields across
  generations when the active worker count grew; that latent race was exposed by the much
  higher frequency of small `parallel_for` calls in the streamed validation loop.

No changes were made to `cpp/include/atomvine/pair.hpp`, `cpp/src/pair.cpp`,
`cpp/src/hfunc.cpp`, `cpp/src/sink4.cpp`, `cpp/src/sample.cpp`, or `src/atomvine/_bicop.py`.

## 2. Before/after memory metrics

Baseline was measured on the same worktree before these edits (commit `4a630b3`) with the same
reproducer commands; final was measured after all edits. Each case is a fresh process. Numbers
differ slightly from the committed report because of host/allocation variance, so the table uses
same-session baseline/final pairs where available.

### 2.1 Main reproducer cases (fresh baseline vs final)

| Case | baseline peak | final peak | Δ peak | baseline peak−data | final peak−data | baseline clean | final clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| `core_d20_n100000_M10_t4_val` | 636.1 | 352.5 | **−283.6** | 579.9 | 296.3 | 155.1 | 79.4 |
| `core_d20_n100000_M10_t4_noval` | 441.8 | 310.5 | **−131.3** | 385.5 | 254.2 | 165.1 | 73.9 |
| `core_d10_n100000_M10_t4_val` | 413.2 | 249.8 | **−163.4** | 365.0 | 201.5 | 172.5 | 92.9 |
| `core_d10_n100000_M10_t4_noval` | 316.4 | 230.1 | −86.3 | 268.0 | 181.8 | 178.2 | 91.8 |
| `core_d20_n10000_M10_t4_val` | 214.6 | 146.9 | −67.7 | 172.6 | 104.9 | 123.6 | 69.9 |
| `core_d10_n10000_M20_t4_val` | 262.5 | 154.3 | −108.2 | 221.6 | 113.2 | 181.2 | 88.0 |
| `core_d10_n10000_M50_t4_val` | 330.8 | 173.8 | **−157.0** | 289.6 | 132.6 | 192.4 | 89.4 |
| `core_d10_n10000_M100_t4_trunc1` | 68.2 | 66.1 | −2.1 | 26.6 | 24.6 | 4.4 | 5.6 |
| `core_d4_n100000_M1_t4_sink4_loglik` | 71.1 | 66.5 | −4.7 | 26.6 | 22.7 | 9.0 | 8.9 |
| `core_d4_n100000_M1_t1_sink4_loglik` | 59.6 | 58.0 | −1.6 | 15.9 | 14.2 | 4.3 | 4.3 |
| `core_d8_n20000_M10_t4_sink4_loglik` | 115.4 | 108.6 | −6.8 | 74.0 | 67.1 | 9.9 | 9.9 |
| `mixed_search_d8_n2000_M20_t4_sink4_loglik` | 147.2 | 93.6 | **−53.6** | 107.5 | 53.8 | 10.8 | 10.7 |
| `mixed_search_d8_n2000_M20_t4_mixed_loglik` | 281.9 | 160.8 | **−121.1** | 242.2 | 121.0 | 226.8 | 114.2 |
| `search_d10_n10000_M100_t4` | 421.7 | 170.0 | **−251.7** | 381.3 | 129.6 | 192.0 | 106.8 |
| `search_d10_n10000_M20_t4_refitFalse` | 267.6 | 159.8 | −107.9 | 227.3 | 119.4 | 184.6 | 96.6 |
| `diss_d10_n100000_t4` | 170.7 | 166.4 | −4.3 | 122.8 | 118.5 | 91.7 | 75.5 |
| `diss_d10_n100000_t16` | 212.8 | 205.9 | −7.0 | 165.0 | 158.0 | 117.5 | 83.5 |

The `diss_*` rows show the `BatchScratch` release after `select` (retained clean RSS −16 MiB at
t=4 and −34 MiB at t=16 in this run). The public `core_d10_n10000_M100_t4_trunc1` row still
returns 100 fitted vines by API contract, so its candidate Hessian copies remain; the search path
(which uses `fit_structures_losses`) does not retain them.

### 2.2 Additional report cases (before values from `selection-structure.md`)

| Case | report baseline peak | final peak | report baseline peak−data | final peak−data | report baseline clean | final clean |
|---|---:|---:|---:|---:|---:|---:|
| `search_d20_n10000_M100_t4` | 716.1 | **238.2** | 674.8 | 196.9 | 216.9 | 137.0 |
| `search_d20_n100000_M10_t4` | 750.6 | **429.7** | 694.5 | 374.4 | 255.8 | 124.2 |
| `search_d10_n10000_M100_t4_loglik_equi` | 491.8 | 184.3 | 451.5 | 143.9 | 238.1 | 115.8 |
| `core_d10_n10000_M20_t4_loglik_equi` | 313.1 | 174.5 | 272.1 | 133.5 | 227.2 | 104.0 |
| `search_d10_n10000_M20_t4_trunc1` | 52.4 | 50.4 | 12.3 | 9.8 | 5.0 | 5.3 |

The dominant win is the M-scaling term: at `d=20, M=100, n=10k` peak drops 716.1 → 238.2 MiB
(−67%), and at `d=20, M=10, n=100k` validation `fit_structures` drops 636.1 → 352.5 MiB
(−44%), with the validation-only delta reduced from +194.3 MiB (val − noval in the baseline
run) to +42.0 MiB. The remaining retained `clean` RSS is still dominated by the shared h-table
block pool (up to 192 MiB cap, owned by the core-fit-tables work) and static ATOMS8
grid/Model; those are intentionally unchanged here.

## 3. Correctness evidence

- Focused tests (final tree):
  - `pytest -q tests/test_structure.py tests/test_core_optimizations.py` → **33 passed, 2 skipped**
    (skips only when optional `pyvinecopulib` is absent).
  - `pytest -q tests/test_vinecop.py tests/test_vinecop_sink4.py tests/test_sink4.py
    tests/test_laplace.py tests/test_vine_grad.py tests/test_hfunc.py tests/test_guarantees.py`
    → **211 passed, 2 skipped, 5 deselected**.
- New tests:
  - `tests/test_structure.py::test_batch_fit_losses_only_chunked_candidates_bitwise` checks
    `fit_structures_losses` and public `fit_structures` agree bitwise across thread counts 1/4
    with M=20 candidates (crossing chunk boundaries), and selected candidates match fixed
    `Vinecop.from_data` fits bitwise (`logpdf`, losses, `fit_stats`).
  - `tests/test_structure.py::test_batch_fit_sink4_matches_fixed_select` now also checks
    `fit_structures_losses == fit_structures` losses for the mixed ATOMS8+sink4 path.
  - `tests/test_structure.py::test_select_structure_refit_false_best_matches_validation_loss_column`
    checks that the `refit=False` winner's `logpdf` on the validation rows equals
    `-losses[:, best_idx]` bitwise.
  - `tests/test_core_optimizations.py::test_repeated_dispatch_and_scratch_release_are_deterministic`
    repeatedly alternates thread counts 1/2/4 through `from_data` + `fit_structures_losses` and
    checks bitwise identical `logpdf`/losses.
- Additional old-vs-new bitwise comparison: a reference script compared the baseline build
  (`4a630b3`) and final build on 24 artifacts covering:
  public `fit_structures` losses, every candidate's parameters/families/`fit_stats`/`logpdf`
  (d=4, M=12, t=1/4; d=6, M=12, trunc_lvl=3, t=1/4), sink4 and ATOMS8+sink4 mixed fits
  (t=1/2), and `select_structure` losses/best_index/MCS/structures/best `logpdf`/fit stats for
  `refit=True` and `refit=False` (t=1/4, M=12). All 24 files were **bitwise equal**.
- Thread-count and chunk-size independence: losses and selected structures are bitwise equal
  between `num_threads=1` and `4`; chunking only changes grouping boundaries (tree-1 fits are
  reused), and losses are accumulated in candidate edge order per validation row, so changing
  chunk size does not change results.
- Determinism/race stress: the earlier latent worker-pool race was reproduced by the higher
  `parallel_for` call count (intermittent hang/segfault in `search_d20_n100000_M10_t4`); after the
  mutex-published dispatch rewrite, repeated runs of that case (5/5 plus stress loop) complete
  cleanly and bitwise-match the reference.

## 4. Speed sanity

Measured with `/usr/bin/time -f "%U"` (process user CPU seconds) on the shared host; compare the
same case before/after (wall times on this host are noisy and ignored; `%U` is more stable but
still cache-contention sensitive):

| Case | baseline user s | final user s |
|---|---:|---:|
| `core_d20_n100000_M10_t4_val` | 14.84 | 12.12 |
| `core_d10_n10000_M20_t4_val` | 2.88 | 2.23 |
| `search_d10_n10000_M100_t4` | 10.26 | 9.41 |
| `core_d10_n10000_M50_t4_val` | 5.24 | 4.87 |
| `core_d4_n100000_M1_t4_sink4_loglik` | 0.86 | 0.72 |
| `core_d8_n20000_M10_t4_sink4_loglik` | 1.92 | 1.66 |

No slowdown was observed; the sink4 path is slightly faster because rank-binning replaces
materialization/re-ranking and `RankBins` lookup, and the adaptive chunk size (16 when small)
keeps enough candidates together to limit repeated work. In earlier noisier runs wall times
were dominated by host load; on a quiet run final wall times matched or improved on baseline.

## 5. Risks / skipped items / follow-ups

- **h-table block pool cap** (`POOL_CAP = 192 MiB` in `cpp/include/atomvine/pair.hpp`) was not
  changed: that file belongs to the core-fit-tables agent. Retained `clean` RSS in search cases
  still includes a large pool; lowering the cap to 16–32 MiB or trimming at top-level boundaries
  should be combined with this patch for the full retained-memory win.
- **PairCopula Hessian/FitInfo stripping** was not done in public `fit_structures` (it returns M
  full `Vinecop`s and callers may inspect `.hessian`/`.fit_info`); changing that requires
  `pair.cpp` ownership/API decisions. The search path already avoids retaining candidate vines
  entirely via `fit_structures_losses`. Tree-1 fits cached across chunks still hold their full
  `EdgeFitInfo` (including Hessian, and for sink4 the shared ~217 KiB `State`); the cache is
  bounded by the number of tree-1 variable pairs (`d(d-1)/2`; worst-case all-sink4 d=20 is ~41
  MiB) and is disabled when there is only one chunk.
- **sink4 `State::P` trimming / `Scratch` release** were not touched (`src/sink4.cpp` owned by
  another agent). The `fit_structures` mixed/sink4 peak still includes the shared sink4 edge
  state for active chunk groups and per-thread sink4 scratch (~1.3 MiB/thread that fits sink4).
- **Public `fit_structures` candidate vines** still retain copies for all M structures by API
  contract; `fit_structures_losses` is additive for search. `select_structure(refit=False)` now
  refits the single winner on the training split; that duplicates one candidate fit (small relative
  to M) and is bitwise identical to the discarded training fit.
- **Cross-chunk dedup** at tree ≥ 2 is lost when M exceeds the chunk size; tree-1 fits are cached.
  Adaptive chunking uses 16 candidates for small/medium problems and 8 for large `n` (threshold
  ~96 MiB estimated two-level group state). Chunking can increase fit counts for large M with
  shared deeper edges compared with the all-M baseline, but the measured CPU user times above
  improved due to the compact validation path and smaller batches/cache behavior; if a workload
  is CPU-bound on deep shared structures, chunk size can be tuned.
- **Table batch size** is fixed at 16. A batch of 8 would save roughly another 37 MiB peak in
  table-heavy cases but increases prepare-many dispatch/grid-reuse overhead; left at 16 pending
  profiling.
- **`Model::get()` lazy init for sink4-only fits** was not done (optional ~2 MiB static win; keep
  it with core-fit-tables changes).
- **`radix_rank` scratch** remains per-call allocated/freed; no persistent retention to trim.
