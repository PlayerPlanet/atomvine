# sink4 pair copula — memory optimization results (v0.3)

Implementation of the highest-value safe items from
[`docs/research/memory/sink4.md`](sink4.md) (P1, P2, P3, P4/P5, and the relevant part of
P10).  Measurements below were taken on the same 16-thread x86-64 host (AVX2 kernels) in
fresh subprocesses with the existing reproducer
[`benchmarks/memory/sink4.py`](../../../benchmarks/memory/sink4.py); the baseline build
is commit `4a630b3` (the commit that added the v0.3 sink4 memory report) in a separate
temporary venv.  Wall-clock times are noisy because other jobs were running; memory
figures are page/VmHWM/RSS deltas and are repeatable.  No public API or fit/selection
result changed; bit-parity evidence is listed below.

## Changed files

| file | changes |
|---|---|
| `cpp/src/sink4.cpp` | compact `State` (`Dt[1]`/`cum[1]` and retained `FitResult.P` removed, scalar `margin_err`, lazily built `Icum` and `Cum1`); overlaid `Scratch` + removed duplicate factor buffers + single atom product + column-wise `edf` inverse; `nu` no longer heap-allocated per fit; interleaved/rank-direct fit paths; vectorless `sum_logpdf`; batch `cdf`/`hinv2` helpers |
| `cpp/include/atomvine/sink4.hpp` | declarations for `Copula::fit_interleaved`, `sum_logpdf`, `cdf_batch`, `hinv2_batch` |
| `src/atomvine/_core.cpp` | `Sink4Copula.fit` passes interleaved data directly (no `a(n), b(n)` copy); added `sum_logpdf`; `cdf`/`hinv2` bindings call the batch helpers (all inside the Sink4Copula binding region) |
| `src/atomvine/experimental/_sink4.py` | `loglik` calls the C++ scalar reduction; `simulate` overwrites the second column of `w` in place |
| `tests/test_sink4.py` | added tests for interleaved/rank paths with ties/boundaries, vectorless `loglik`, concurrent lazy `cdf`, and in-place `simulate` semantics |
| `docs/research/memory/optimizations-sink4.md` | this note |

`benchmarks/memory/sink4.py` was deliberately not edited (out of scope).  Its `--case
sizes` still prints the old hand-written declaration arithmetic from the v0.3 report; the
actual compiler `sizeof` values are in the next section.

## 1. Persistent `State` (P1)

- Removed `Dt[1]` and `cum[1]` (each 31,752 B).  They are exact transposes/derived tables:
  `Dt1[i,j] = Dt0[j,i]` and `cum1[i,j] = Id[j,i]`, with identical arithmetic order.  `h(1,·)`,
  `hinv2`, and the `h2` branch of `eval_batch` use the forward tables with swapped indices
  (the `h2` hot path now reads contiguous rows).
- Removed `FitResult::P` (29,768 B per fit result).  `State::build` consumes the accepted
  `P` and stores only the scalar `margin_err`; `Fitter::fitted_P()` exposes the scratch
  matrix to `make_state` without retaining a copy, and `Copula::margin_error()` uses the
  stored scalar.
- `Icum` (31,752 B, needed only by `cdf`) and `Cum1` (31,752 B, transpose of `Id`, needed
  only by `hinv2`) are now lazy, thread-safe derived caches built on first use with an
  atomic fast path.  Fitting, `pdf`/`logpdf`, `eval_batch`, vine fitting/selection and
  loading never allocate them.  `cdf`/`hinv2` batch bindings fetch the table once per call.
- `FitResult` no longer carries `P`: 32,024 -> 2,256 B (-29,768 B).  Auto-penalty
  candidates are now six 2,256 B summaries (no heap `unique_ptr` per candidate); only the
  exact candidate-0 matrix and best verified matrix are held transiently (2 x 29,768 B).

| object (compiler `sizeof`) | baseline | optimized | saved |
|---|---:|---:|---:|
| `FitResult` | 32,024 | 2,256 | 29,768 B (-93.0%) |
| `State` | 222,544 | 97,568 | 125,000 B (-56.2%) |
| `Scratch` | 1,635,048 | 736,448 | 898,600 B (-55.0%) |

Measured `Sink4Bicop.from_dict` state cost (`--case states_from_dict --count 100`):
**226,263 B/state -> 98,673 B/state (-127,590 B, -56.4%)**.  Loading 28 sink4 edges of a
fitted d=8 vine (`--case vine_dict --d 8 --n 800 --family sink4`) drops from
**6,086,656 B -> 2,514,944 B** retained during the load (-3.57 MB, -58.7%).

## 2. Per-fitting-thread `Scratch` (P2)

- Replaced the 14 separate Hessian/model buffers with one overlaid `work` arena
  (41,952 doubles = 335,616 B): model/line-search scratch (`S`, `P`, `TE`, `SinkWork`,
  `a`, `b`, `nu`) and Hessian phases (`Y`/`G`/`C`, `Ysub`/`PF`/`PTR`/`Mm`/`ZT`,
  `PET`/`EP`/Schur `Tmp`) have disjoint lifetimes.  `Pacc`, `H`, `Lfac` (also the `edf`
  factor `Lc`) and `gr` stay dedicated.
- Removed `Linv` (184,832 B): the diagonal of `Linv^T Linv` is computed one column at a
  time into a 152-double stack buffer with the same arithmetic order.
- `Lc` is aliased onto the quasi factor buffer `Lfac`; the quasi path no longer copies the
  factor for `edf`.
- `PF` shrinks from `8 * 3721` to one 3,721-double product; `Haa` entries are filled while
  each `PF_k` is live using the same `ddot` data/kernel.
- `nu(MM)` (29,768 B heap per `Fitter::run`, 6–7 per auto fit) moved into the arena.
- `SinkWork` is now a pointer view over the arena buffer instead of an embedded struct.

Measured fitting peaks/retention (paired base/opt runs):

| case | metric | baseline | optimized | change |
|---|---|---:|---:|---:|
| `pair_fit --n 500000 --auto 0` | sampled Δpeak | 28,123,136 B | 8,105,984 B | -20,017,152 B (-71.2%) |
| `pair_fit --n 500000 --auto 1` | sampled Δpeak | 28,123,136 B | 8,105,984 B | -20,017,152 B (-71.2%) |
| `vine_select d=8 n=2000 sink4 threads=1` | sampled Δpeak | 11,161,600 B | 6,451,200 B | -4,710,400 B (-42.2%) |
| `vine_select d=8 n=2000 sink4 threads=16` | sampled Δpeak | 45,445,120 B | 23,887,872 B | -21,557,248 B (-47.4%) |
| `vine_select ... threads=16` | RSS after - before | 45,580,288 B | 24,027,136 B | -21,553,152 B (-47.3%) |

The 16-thread fit/select penalty above the single-thread case drops from ~34.3 MB to
~17.4 MB for the same returned vine (13 sink4 states, 56 candidate fits).  The remaining
extra is per-worker glibc arena/allocator state plus the smaller retained scratch; pool
idle trimming was left out (see risks/skipped).

## 3. Per-observation fit transients (P3)

- Added `Copula::fit_interleaved`; the Python `Sink4Copula.fit` binding validates and passes
  `CArray2.data()` straight through, removing the `a(n), b(n)` 16n B copy.
- Reworked pseudo-observation ranking into a direct rank -> binned-counts path.  Ranks are
  `uint32_t` per column (4n B each; fallback `size_t` for n near/above 2^32), the bucket
  prefix table is reused as the placement cursor (no separate `fill` vector), and the
  sorted ranks feed `Grid::quarters` directly (no `pu`/`pv` double arrays).  Rank semantics,
  bucket order, tie-breaking (stable index order) and exact pseudo-observation arithmetic
  `(rank + 1) / (n + 1)` are unchanged.
- `rank=False` bins the strided input directly; no column copies at all.
- Historical peak transient was 56n B (binding 16n + `pu/pv` 16n + `start/order/fill` 24n).
  Current rank path peaks at ~16n B for n < 2^32 (`ru/rv` 8n + `start/order` 8n), and
  `rank=False` allocates only the 29.8 KB count matrix plus the fit scratch.

| case (n=500,000) | baseline sampled Δpeak | optimized sampled Δpeak | change |
|---|---:|---:|---:|
| `pair_fit_core --rank 1` | 28,057,600 B | 8,040,448 B | -20,017,152 B (-71.3%) |
| `pair_fit_core --rank 0` | 17,539,072 B | 1,003,520 B | -16,535,552 B (-94.3%) |

## 4. `Sink4Bicop.simulate` in-place (P4/P5)

`simulate` now draws `w = rng.random((n, 2))` and writes the `hinv1` result into
`w[:, 1]`, dropping `u2` + `np.column_stack`.  Output is bit-identical (same RNG draws and
`hinv1` values), C-contiguous and writable.

| case | baseline sampled Δpeak | optimized sampled Δpeak | change |
|---|---:|---:|---:|
| `pair_simulate --n 1000000` | 40,050,688 B | 24,035,328 B | -16,015,360 B (-40.0%) |

## 5. Vectorless pair `loglik` (P5 extra)

`Sink4Bicop.loglik` calls `_core.Sink4Copula.sum_logpdf`, which sums `log(pdf)` in C++
without materializing the `n`-vector.

| case | baseline sampled Δpeak | optimized sampled Δpeak | change |
|---|---:|---:|---:|
| `pair_eval --n 1000000 --op loglik` | 8,110,080 B | 98,304 B | -8,011,776 B (-98.8%) |

The summation order is sequential C++ rather than NumPy's pairwise reduction, so the
returned scalar can differ in the last bits (max observed in the parity snapshot: 9.5e-11
absolute on totals of ~2e4–3.7e4, relative ~3e-15); existing tests compare with tolerances
and the new test checks `approx(..., rel=1e-12, abs=1e-9)` against `np.sum(logpdf)`.
`logpdf` itself retains the expected 8n B output vector peak.

## 6. Correctness evidence

- Focused pytest: `tests/test_sink4.py tests/test_vinecop_sink4.py -q`:
  **113 passed, 1 skipped** (the skip is `pyvinecopulib` not installed).  This includes
  fixed-penalty prototype parity (`lam=3/q=4`, `0.3/q=2`), auto-penalty parity and the
  bimodal near-tie test, JSON/`to_dict` bit-exact roundtrips, thread determinism
  (`test_threads_do_not_change_the_fit`, `test_threads_do_not_change_result`,
  `test_logpdf_num_threads_do_not_change_result`), generic-vs-AVX2 agreement, vine edge
  matching direct fits, and the new rank/interleaved/ties/concurrency/in-place tests.
- Pre/post parity snapshot (baseline binary vs optimized binary, same script): eight fits
  (`auto=False` lam/q variants, `atoms=False`, auto Gaussian/clusters, ties + exact 0/1
  boundaries, auto on ties, boundary rows) produced **identical `to_dict()` JSON** including
  parameters, scaling vectors, penalty, edf, iterations and loglik summary.  Evaluations on
  361 grid points and 20,000 random points were **bit-identical** for `pdf`, `logpdf`, `cdf`,
  `hfunc1`, `hfunc2`, `hinv1`, `hinv2`; `simulate(1000, seeds=(1,2))` and `margin_error`
  were bit-identical too.  Only `Sink4Bicop.loglik` showed the tiny reduction-order
  difference noted above.
- CPU-time microbenchmarks (min of 3–7 repetitions; host shared so indicative only):
  fixed fit n=2000 clusters 7.47 -> 5.68 ms, auto fit 30.89 -> 28.09 ms; 200k-row eval:
  `pdf` 2.04 -> 1.93 ms, `logpdf` 3.16 -> 3.18 ms, `cdf` 2.62 -> 2.46 ms, `hfunc1`
  2.35 -> 2.34 ms, `hfunc2` 2.37 -> 2.34 ms, `hinv1` 6.41 -> 6.29 ms, `hinv2`
  6.36 -> 6.04 ms; `loglik` 200k 3.38 -> 2.91 ms; `simulate` 300k 14.59 -> 10.46 ms;
  sink4-only vine selection d=8 n=1000 t=1 29.01 -> 26.10 ms.  No measured slowdown.

## 7. Risks / skipped items

- **Lazy derived tables**: `Icum` and `Cum1` allocate 31,752 B each on the first `cdf` /
  `hinv2` call for that state (thread-safe `call_once` with an atomic fast path); a state
  that uses both grows from 97,568 B to 161,072 B.  Benchmarks that load/fit/select/evaluate
  `logpdf` or `eval_batch` never trigger them, so the compact size is what is measured
  there.  `cdf`/`hinv2` Python bindings hoist the lookup per batch, keeping throughput at or
  above baseline; direct scalar C++ `cdf` calls pay one atomic pointer load per point.
- **`loglik` reduction order**: vectorless summation is sequential; last-bit differences
  from `np.sum(logpdf)` are documented and tested with tolerances.
- **Worker retention**: `Scratch` remains `thread_local` for the worker-thread lifetime;
  freeing/trimming it after each job was skipped to avoid allocation churn in the persistent
  worker pool.  Remaining multithread RSS overhead includes per-worker allocator arenas.
- **Auto P storage**: candidate 0's exact P and the current best verified P are still held
  transiently (2 x 29,768 B) because the exact path may need candidate 0's P after subsequent
  candidate fits overwrite the scratch; the six screening results themselves are P-free.
- **Large-n rank path**: n above ~2^32 uses the `size_t` rank/cursor fallback (not exercised
  at that scale due memory availability; same code path).
- **Out of scope / intentionally skipped**: `vine.cpp` fixed-plan rank reuse, mixed-family
  ATOMS8 table/`BlockPool` retention (P3 in the report), selection candidate lightweight
  states, `Vinecop::logpdf` block workspace, blockwise `_Sampler`, and `Vinecop.loglik`.
  `benchmarks/memory/sink4.py --case sizes` remains the old manual declaration arithmetic.

## Reproduce

```bash
PY=/tmp/boats/bf8dc1e4c/tmp/opencode/venv-opt-sink4/bin/python
$PY benchmarks/memory/sink4.py --case states_from_dict --count 100
$PY benchmarks/memory/sink4.py --case pair_fit --n 500000 --auto 0 --threads 1
$PY benchmarks/memory/sink4.py --case pair_fit_core --n 500000 --rank 1
$PY benchmarks/memory/sink4.py --case pair_fit_core --n 500000 --rank 0
$PY benchmarks/memory/sink4.py --case pair_eval --n 1000000 --op loglik
$PY benchmarks/memory/sink4.py --case pair_simulate --n 1000000
$PY benchmarks/memory/sink4.py --case vine_dict --d 8 --n 800 --family sink4
$PY benchmarks/memory/sink4.py --case vine_select --d 8 --n 2000 --family sink4 --threads 1
$PY benchmarks/memory/sink4.py --case vine_select --d 8 --n 2000 --family sink4 --threads 16
```
