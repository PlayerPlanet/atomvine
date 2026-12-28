# Core ATOMS8 pair-fit and vine-selection optimization

This note describes the CPU core optimizations on `v03/opt-core` (branch from `v0.3.0`,
commit `eb22f6b`) and the measured before/after results. The motivation is the new
vinecopulib PR #816 TLL timings: pair fits and Dissmann selection need to stay competitive
without changing the statistical model, public API, table accuracy or thread determinism.

## What changed

### Pair fit data pass and sufficient statistics

- `PairCopula::fit` computes normal scores with the existing AVX2 `score_batch` kernel instead
  of scalar `norm_quantile` per observation (the scalar path was a large part of the n = 10⁵
  fit).
- The chunked data pass uses new SIMD kernels: `hermite_features` (vector Hermite recurrence),
  `hermite_moments` (blocked 4-wide tensor cross-products over the 44 Hermite features) and
  `atom_sums` (four points at a time, sharing the Clayton/Gumbel side logs and inverse
  squares instead of recomputing 36 logs per point). Generic fallbacks are kept for
  non-AVX2 builds.

### Newton loop

- **Tensor-structured Hessian.** The 52-feature Hessian is the covariance of the feature vector
  on the 48 × 48 tensor quadrature grid. Instead of a 2304 × 52² `syrk` every iteration, the new
  `model_cov` kernel exploits the fact that the 44 Hermite features are products
  `He_j(z_a) He_k(z_b)`: it computes a 9 × 9 conditioned profile per `a` (tiled 2-D AVX2
  dots), combines them over `a`, and adds the 8 atom columns in double precision. This reduces
  the covariance cost by roughly 3–4× versus the previous float32 upper-triangular `syrk`,
  and the double accumulation also improves Hessian accuracy (some fits converge in fewer
  Newton iterations).
- `objective_weights` fuses the `PhiF · theta` row dot, max-shift, vector `exp`, weights and
  normalisation into one AVX2 pass, using a degree-10 range-reduced vector exp.
- `fit_mu` accumulates all 52 feature moments in a single pass over the 2304 grid rows
  (13 double AVX2 accumulators), replacing four passes and scalar loops.
- The old generic `syrk`/`rowdot`/`fit_scale` kernels remain for ABI/compatibility but are no
  longer on the ATOMS8 fit path.

### h-function tables, grid and evaluation

- **Grid atom basis.** `Grid::build` precomputes the running-coordinate logs, inverse squares
  and tail bases once (`atom_grid_prepare`) and fills each conditioning row with a vectorized
  `atom_grid_row` kernel (shared side logs, AVX2 `vlog_acc4` and square roots). `Model::build`
  likewise fills its 48 × 48 atom columns in one batched vector pass. The cold table + grid
  build drops from about 170 ms to 53 ms in the C++ microbenchmark (~3.2×).
- **Table rows.** The Hermite part plus `log φ` is represented as a degree-8 monomial
  polynomial in the running score, so each row is one `poly_atom` pass over the atom basis
  (rather than 15 separate `lincomb` sweeps over the 1025-point running grid and 257 nodes).
  A `poly_atom2` kernel builds both directions together from the same `s` and atom grid rows;
  `max_exp` uses a degree-7 range-reduced exp (table values are normalised, and the h-table
  accuracy tests remain below 2e-6) and `panel_sums` is vectorised. Row scaling is fused into
  the node-major scatter. Single-thread table build improves from ~10.4 ms to ~6.0 ms
  (~1.7×); the cold grid + table path improves ~3.2×.
- **Lazy direction tables and guides.** `hfunc1`/`hinv1`/`cdf` only build the `h1` table,
  `hfunc2`/`hinv2` only build `h2`, and `prepare_many` takes a direction mask; a shared
  two-direction build is used by selection and `Vinecop::logpdf`. Inverse guides are built
  lazily on the first `hinv` for each direction (forward h-functions never need them). This
  almost halves first-call latency and memory for one-direction evaluation.
- **Aligned buffer pool.** `AlignedVector` now allocates uninitialised aligned blocks (the
  tables, CDF tables and atom grid are fully written before reads) and recycles large blocks in
  a capped pool, avoiding repeated 2.4–4.8 MB page faults when selection builds and releases
  one tree's tables after another.
- **Pair evaluation.** `PairCopula::logpdf` is dispatched to a new AVX2 4-lane
  `logpdf_z_batch` kernel (Hermite tensor product plus the eight atoms with accurate log) and
  `score_batch`; `Bicop.logpdf` and `Vinecop.logpdf` use it. `cdf` gets a batch path that
  computes normal scores once per batch. Pair `logpdf` drops from ~305 ns to ~54 ns per point
  (~5.6×); vine `logpdf` uses the same batched kernels and improves ~5× in the vine
  microbenchmark.

### Vine selection

- **Persistent worker pool.** `parallel_for` used to spawn fresh `std::thread`s on every call
  (many per tree in selection). It now reuses a fork-safe persistent pool with atomically
  published job state, a short spin before sleeping, and serial fallback for nested calls.
- **Batched transforms.** Chosen-edge h-transforms in selection and validation gather the
  rank columns into contiguous buffers and call `hfunc1_z_batch`/`hfunc2_z_batch` (AVX2),
  instead of scalar table evaluation per point. `fit_fixed_plan` validation uses the same
  batch path and block alignment as `Vinecop::logpdf`, preserving bitwise consistency between
  batch validation losses and `Vinecop.logpdf`.
- **Small overheads.** Rank-grid normal scores use `score_batch`; tiny edge-bookkeeping is
  done on the calling thread; small-n rank sorts run serially; `Vinecop::logpdf` uses block
  sizes that are multiples of 4 so scalar tails depend only on `m % 4`, not on thread count.
- Selection still fits every admissible candidate exactly as before, builds h-tables only for
  chosen edges, and keeps the same MST/AIC/BIC/independence logic and deterministic results.

## Benchmark environment and commands

Machine: Intel Core i5-12600K (16 logical CPUs, AVX2), 31 GiB RAM, Linux, Python 3.12.3,
NumPy 2.6.0, SciPy 1.18.1. The host was shared with other jobs (load average about 4–11 during
the runs; individual round start loads are recorded in the JSON metadata). Pinned benchmarks
used `taskset -c 0-3` and `--threads 4`; pair fits/evals use process CPU time (median of 5
reps × 3 alternating rounds), table one-direction builds use wall time (min/median) and vine
selection uses wall time (median of 2 rounds × 2 reps). The baseline is the unmodified
`atomvine 0.1.0` wheel built from `eb22f6b` in a separate venv.

```bash
python benchmarks/core_opt.py --out benchmarks/results/core_opt_baseline.json \
    --threads 4 --pair-reps 5 --vine-reps 2
python benchmarks/core_opt.py --out benchmarks/results/core_opt_optimized.json \
    --threads 4 --pair-reps 5 --vine-reps 2
```

The committed JSON files are medians over 3 pair rounds and 2 vine rounds run alternately in
the two venvs. Raw per-round files were left in the work tree's scratch directory; the
`meta` block records the versions, kernels, thread count and load averages. Both point
statistics and the same stochastic pseudo-observations are identical across versions.

## Results

### Pair fits (median process CPU ms, 16 cells)

| copula | n | baseline | optimized | speedup |
|---|---:|---:|---:|---:|
| clayton | 500 | 4.22 | 1.67 | 2.5× |
| clayton | 2000 | 11.07 | 1.03 | 10.7× |
| clayton | 10000 | 9.92 | 3.61 | 2.8× |
| clayton | 100000 | 17.45 | 6.50 | 2.7× |
| gumbel | 500 | 4.44 | 0.75 | 5.9× |
| gumbel | 2000 | 2.40 | 0.73 | 3.3× |
| gumbel | 10000 | 5.11 | 1.45 | 3.5× |
| gumbel | 100000 | 17.66 | 8.35 | 2.1× |
| gaussian | 500 | 2.64 | 1.44 | 1.8× |
| gaussian | 2000 | 5.37 | 0.64 | 8.4× |
| gaussian | 10000 | 5.71 | 1.86 | 3.1× |
| gaussian | 100000 | 15.74 | 6.08 | 2.6× |
| t3 | 500 | 3.19 | 1.16 | 2.8× |
| t3 | 2000 | 3.51 | 0.87 | 4.0× |
| t3 | 10000 | 4.23 | 1.38 | 3.1× |
| t3 | 100000 | 15.64 | 6.31 | 2.5× |

Median speedup over the 16 cells is about 2.8×; the 10.7× / 8.4× cells are cases where the
more accurate Hessian also cut Newton iterations (e.g. 19→11), and shared-host noise makes
individual cells vary. On an earlier isolated single-thread C++ run (not pinned to a loaded
core) a 5000-row Clayton fit went from ~3.4 ms to ~1.0 ms (~3.4×).

### Pair evaluation (ns per point, 100k uniform points, single thread)

| operation | baseline | optimized | speedup |
|---|---:|---:|---:|
| `logpdf` | 304.1 | 54.0 | 5.6× |
| `hfunc1` | 24.9 | 25.2 | 1.0× |
| `hfunc2` | 24.9 | 25.3 | 1.0× |
| `hinv1` | 57.2 | 57.2 | 1.0× |
| `hinv2` | 57.4 | 58.1 | 1.0× |
| `cdf` | 143.2 | 82.7 | 1.7× |

`hfunc1`/`hfunc2`/`hinv1`/`hinv2` were already on AVX2 batch table kernels; their per-point
evaluation is unchanged. First-call h-table build for one direction drops from a median
3.1–4.1 ms to 1.4–1.5 ms (2.1–2.8×) across the four copulas (the baseline builds both
directions on the first h-function call; the optimized path builds only the requested
direction). A separate C++ single-thread table build (both directions together, as used by
selection) drops from 10.4 ms to 6.0 ms (~1.7×). The cold Grid + table build drops from
~170 ms to ~53 ms (~3.2×).

### Vine selection (`Vinecop.from_data`, Gaussian AR(1), 4 threads, wall ms)

| d | n | baseline | optimized | speedup | Newton iters b→o |
|---:|---:|---:|---:|---:|---:|
| 5 | 1000 | 38.0 | 17.1 | 2.2× | 95→105 |
| 5 | 10000 | 51.6 | 18.2 | 2.8× | 130→117 |
| 5 | 100000 | 137.6 | 79.6 | 1.7× | 126→135 |
| 10 | 1000 | 152.2 | 59.2 | 2.6× | 533→512 |
| 10 | 10000 | 152.1 | 67.7 | 2.3× | 554→535 |
| 10 | 100000 | 446.1 | 333.8 | 1.3× | 499→490 |
| 20 | 1000 | 431.2 | 229.8 | 1.9× | 2007→2069 |
| 20 | 10000 | 632.2 | 290.7 | 2.2× | 2209→2292 |
| 20 | 100000 | 1905.5 | 1223.4 | 1.6× | 2054→2072 |

Median speedup is ~2.2× (range 1.3–2.8×) on this contended 4-core pinned run; using the
minimum of the two rounds gives 1.7–3.1×. A separate single-thread C++ paired pass
(`corebench`, CPU time) gives 1.7–3.2× across the same 9 cells. With 10 threads on the
unpinned host earlier measurements were 2.7–5× faster than the baseline (d = 5, n = 10³:
33→11 ms; d = 10, n = 10³: 102→37 ms), reflecting both the core gains and the persistent
pool removing thread-creation overhead from every tree level.

Vine `logpdf` for a fitted d = 5 vine (20 000 points, single thread) drops from 41.4 ms to
8.1 ms (~5.1×) with the same batched kernels; `rosenblatt`/`inverse_rosenblatt`/`simulate`
were already using the compiled plan and are unchanged (3.2–7.4 ms).

## Accuracy and determinism

- All 31 `tests/test_hfunc.py` tests pass, including table-vs-exact `< 2e-6`, near-edge
  h-inverse round trips (~1e-11 score tolerance) and gradient checks. Table construction uses
  the same grid, panel masses and interpolation coefficients; only the way rows are
  evaluated (monomial polynomial + vector exp) and the lazy guide timing changed.
- Full pytest suite with `pyvinecopulib==1.0.1` installed: 312 passed, 6 skipped
  (optional torch/pymc/jax extras not installed), 5 deselected (slow). New
  `tests/test_core_optimizations.py` covers direction-order invariance of lazy tables,
  batch logpdf/CDF consistency and deterministic bitwise thread-invariance of fitted vines.
- C++ `atomvine_smoke` and `atomvine_sink4_smoke` pass in Release and under
  AddressSanitizer/UBSan (`detect_leaks=0`, since LSan cannot run under the container's
  ptrace isolation). The C++ smoke test file had a stray trailing brace in `eb22f6b`; this
  branch removes it so the target builds.
- Pair-fit parameters differ from the baseline by at most ~3.1e-4 (mean log-density
  difference ≤ 4.7e-6 nats) because the Hessian is now accumulated in double precision and
  some fits take a different number of damped Newton iterations. All selected vine matrices
  and structures agree exactly across the benchmark grid; train log-likelihoods differ by
  ≤ 2.2e-7 nats. The statistical tests, KL tolerances and Laplace Hessian checks pass.
- Results are deterministic across thread counts: `test_structure` batch fits, fixed
  structures, `Vinecop::logpdf` and the new tests pass bitwise comparisons; `Vinecop::logpdf`
  block sizes are multiples of 4 so SIMD tail handling is independent of thread splits.

## Remaining bottlenecks / gaps

- `model_cov` in the Newton loop is the largest single remaining fit cost (~20–25% of
  selection instructions); it is double-precision to preserve Hessian accuracy after a
  float32 tensor version degraded convergence on t₃ fits.
- Table building is still dominated by the atom-basis pass (`poly_atom2`, ~5 ms single-thread
  for both directions) and `max_exp`; float32 tables did not meet the 2e-6 accuracy budget
  without violating the documented h-function tolerances.
- Large-n selection (n = 10⁵) gains only ~1.3–1.7× on one thread because the data pass
  (atom log sums) and transform evaluation scale with n; these are SIMD but still log-heavy.
  Multi-threaded runs benefit more from the persistent pool and batching.
- `cdf` evaluation is still scalar table evaluation inside a batch wrapper (only normal
  scoring is vectorised); a vectorised CDF kernel could roughly halve its remaining ~83 ns.
- The Python `hfunc1` then `hfunc2` path builds the two lazy table directions in two
  separate parallel calls; when both directions are known to be needed, selection uses the
  shared two-direction `prepare_many` path instead.
- Shared-host load averages of 4–11 mean absolute wall timings vary between rounds; the
  committed JSON stores medians and load metadata, and the single-thread C++ numbers are the
  most stable comparison.
