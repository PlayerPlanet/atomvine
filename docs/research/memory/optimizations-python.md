# Python inference / autodiff / Laplace / GPU-model memory optimizations

Branch `research/opt-python-memory`, based on `research/memory-profile` (v0.3 memory report).
This implements the safe Python-level items from `docs/research/memory/python-torch-gpu.md`
(follow-up findings 6, 7, 9, 11, 13 and the Python fit-data part of `core-fit-tables.md`).
No C++ core files (`_core.cpp`, `_vinecop.py`, `_search.py`, `cpp/*`) and no `torch/*` files
were edited.

Environment: Python 3.12.3; local venv `/tmp/boats/bf8dc1e4c/tmp/opencode/venv-opt-python`
(NumPy 2.6.0, SciPy 1.18.1, no PyTorch). All memory numbers below are fresh-subprocess
`VmRSS`/`VmHWM` from `benchmarks/memory/python-torch-gpu.py`, MB = MiB, peak = HWM growth from
just before the operation. The host was shared with other agents, so wall-clock seconds from
the final full run are inflated/noisy; memory peaks were reproducible within ~0.2–0.5 MiB
except where allocator state changed. Where a timing is quoted it is from an isolated run.

## Changed files

- `src/atomvine/_inference.py`
  - `rank_corrected_scores` no longer allocates `f.copy()`, `d[order]`, cumsum, `cs[first]`,
    `d*x[:,None]` and `tail - mean` all at full `n x 52` size for every column. The rank
    correction now works in contiguous column blocks (`_RANK_COLS_CHUNK = 5`), with all full
    temporaries replaced by `O(n * 5)` buffers; only one subset copy per direction is made
    when `cols` is supplied (copying sequentially and dropping each full C++ array early).
  - Added private `_rank_corrected_psi(..., return_f_mean=...)` which computes rank-corrected
    scores only and reuses the feature buffer in place, avoiding the extra full `n x 52` copy
    in `Bicop.covariance` and `_symmetry_statistic`. `_symmetry_statistic` also uses only its
    selected columns end-to-end.
  - `_hermite_cols` can return the 52-feature mean before releasing the full feature array;
    `independence_test` passes it to the new `_one_step_gain_from_mhat`, so the features are
    computed once instead of twice between `_hermite_cols` and `one_step_gain`.
  - `exact_log_partition_grid` cache size reduced from 4 to 1 (`lru_cache(maxsize=1)`),
    capping retained feature grids at one node count.
- `src/atomvine/_bicop.py`
  - `covariance` (`margins="sandwich"`) uses the in-place internal rank-corrected helper and
    centres `psi` in place (`psi -= psi.mean(axis=0)`), removing a full `n x 52` temporary
    in both `"ranks"` and `"known"` modes.
  - `Bicop.logpdf_grad(u, *, wrt_theta=True)` adds backward-compatible skipping of the
    `n x 52` parameter gradient when `wrt_theta=False`: returns `(logpdf, grad_u)` and evaluates
    the existing C++ binding in 8192-row chunks so the discarded `gt` buffer is at most
    `8192 x 52` doubles (~3.4 MB) instead of `n x 52` (41.6 MB at n=100k). Values are bitwise
    identical to the default path.
  - `Bicop.fit`/`from_data` gained keyword-only `keep_data: bool = True`; `Bicop.drop_fit_data()`
    releases retained fitting data. The validated float64 C-contiguous array is no longer
    copied a second time (`_FitState.data = u`), sharing the caller's array when
    `as_unit_array` returned it unchanged. Data-dependent methods (`covariance`,
    symmetry tests, cross-fitted `mi_lower_bound`) call `_fit_data()` and raise a clear
    `ValueError` if data were not kept/dropped; `fit_diagnostics`/`refine` remain data-free.
- `src/atomvine/_autodiff.py`
  - Bicop branch calls `model.logpdf_grad(u, wrt_theta=False)` instead of discarding the
    third return value; PyMC/NumPyro wrappers inherit the saving through this shared helper.
- `src/atomvine/_laplace.py`
  - `logpdf_bands` evaluates points in blocks, preconstructs the `Bicop` draws once, reuses a
    single `n_draws x block` buffer, and calls `np.quantile(..., overwrite_input=True)`; peak
    value storage is bounded by a ~4 MiB target independently of the number of points.
  - `band` also passes `overwrite_input=True` to `np.quantile` for its fresh value array.
- `src/atomvine/gpu/_model.py`
  - Removed the eager `from scipy.special import erfc` import; `_erfc_array` always uses a
    module-level `np.vectorize(math.erfc, otypes=[float64])` (the previous minimal-install
    fallback). `norm_cdf` differs from SciPy's `erfc` by at most 2.2e-16 on the grid; no
    SciPy import is needed for `atomvine.gpu` or `atomvine.torch` imports.
- Tests: `tests/test_guarantees.py` (rank-correction subset consistency, covariance formula,
  symmetry statistic, fit-data retention options), `tests/test_bayes_ops.py`
  (`wrt_theta=False` chunked path + `_autodiff` exactness), `tests/test_laplace.py`
  (blocked `logpdf_bands` equals direct quantiles), `tests/test_gpu_model.py` (no eager SciPy
  import).

## Before / after memory metrics

Local baseline (same venv/worktree before edits) vs after final code:

| Scenario | Before peak delta | After peak delta | Change |
|---|---:|---:|---:|
| `inference --op cov_ranks --n 100000` | **322.6 MB** | **139.8 MB** | −56.7% |
| `inference --op cov_ranks --n 20000 --reps 2` (rep0 / rep1) | 65.58 / 55.16 MB | 29.50 / 26.42 MB | −55% / −52% |
| `inference --op cov_known --n 20000` | 17.79 MB | 10.85 MB | −39% |
| `inference --op standard_errors --n 20000` | 65.98 MB | 29.75 MB | −54.9% |
| `inference --op wald --n 20000` | 65.80 MB | 29.61 MB | −55.0% |
| `inference --op independence --n 20000` | 13.18 MB (retained 11.87) | 12.79 MB (retained 8.20) | peak −3%, retained −31% |
| `inference --op symmetry --n 5000` (n_boot=2) | 44.41 MB | 44.07 MB | dominated by C++ thread-pool/table init; stat-only `n=100k` proxy 137.18→131.04 MB |
| `laplace --op logpdf_bands --n-draws 1000 --n-points 2000` | **33.50 MB** (retained 3.74) | **7.39 MB** (retained 4.00) | **−77.9%** peak |
| `laplace --op band --n-draws 1000 --n-points 100` | 4.84 MB | 4.55 MB | −6% |
| `import --what gpu` (RSS after import) | 70.43 MB (delta 55.63; `scipy_special_loaded=true`) | 31.57 MB (delta 16.75; `scipy_special_loaded=false`) | **−38.9 MB RSS** |
| `import --what scipy_special` (reference) | 63.89 MB total | unchanged (not imported by atomvine.gpu) | — |
| `gpu_model` absolute RSS after / HWM | 71.45 MB / 71.45 MB | 37.48 MB / 37.48 MB | **−33.97 MB** absolute |
| `grid` `exact_log_partition_grid` cache 4 entries | 30.8 MB total since default (original report) | 20.64 MB total since default | −10.2 MB (one grid retained instead of four) |
| `fit --n 50000` retained over data | 3.97 MB | 3.98 MB (see note) | allocator-highwater masked; state array no longer copied |

Additional targeted measurements:

| Scenario | Before | After |
|---|---:|---:|
| `Bicop.logpdf_grad(u)` default, n=100k | 41.07 MB peak (`gt` 41.6 MB) | unchanged default; `wrt_theta=False` **3.12 MB** peak (−92%, exact values) |
| `copula_logpdf_grad_u(Bicop, u)` n=100k | 41.07 MB peak (discarded `gt`) | **3.12 MB** peak |
| `rank_corrected_scores` stat at n=100k, exchangeability cols (`_symmetry_statistic`, custom fresh process) | 137.18 MB peak | 131.04 MB peak; result 6.4190334086 vs 6.4190334087 |
| `fit --n 100000`, warmed Model, `malloc_trim`, caller keeps input: live delta | ~1.6 MB (`_state.data` copy) | **0.03 MB** (`keep_data=True`, shares input) / 0.03 MB (`keep_data=False`); when the caller later drops the input, `keep_data=False` releases the 1.6 MB buffer (measured −1.50 MB) while default sharing retains the 16n buffer for inference |

Note on `fit --n 50000`: the reproducer measures RSS without `malloc_trim`, so glibc keeps the
C++ fit temporaries' high-water pages resident (~32n bytes) and the 0.8 MB state copy removal is
hidden in the aggregate RSS. Object identity (`b._state.data is u`), `keep_data=False` / `drop_fit_data()`,
and warmed `malloc_trim` measurements confirm no duplicate `_state.data` allocation remains.

## Correctness evidence

- A fixed-seed pre/post snapshot of 31 outputs (full and subset `rank_corrected_scores`, all
  covariance estimators, `standard_errors`, `wald_test`, `one_step_gain`, independence tests,
  symmetry statistics/tests including bootstrap p-values, `logpdf_grad` triple, `logpdf`,
  Laplace posterior covariance, `logpdf_bands`, `band`) showed:
  - bitwise-identical (`np.array_equal`) for `f`, full `psi`, `cov_ranks`, `cov_known`,
    `cov_hessian`, `standard_errors`, `wald`, all independence outputs, all `logpdf`/`grad`
    outputs, `post_cov`, all `bands`/`band` outputs;
  - subset `rank_corrected_scores(u, cols)` and symmetry statistics differed only by chunked
    reduction rounding: max abs 1.16e-14 on subset `psi` (rel 1.5e-15), 3.8e-12 on radial
    degree-8 statistic (rel 2.2e-13), all well inside existing tolerances.
- `Bicop.logpdf_grad(..., wrt_theta=False)` with forced chunk size 61 on 257 rows matches the
  default path bitwise (`assert_array_equal`) for both `logpdf` and `grad_u`; the same is true
  through `_autodiff.copula_logpdf_grad_u`.
- `logpdf_bands` with forced multiple blocks matches direct per-column `np.quantile` within
  1e-14 (test); single-block pre/post snapshot was bitwise identical.
- Removed SciPy import changes `norm_cdf` by ≤2.2e-16; all `test_gpu_model.py` checks pass.
- Tests run with `/tmp/boats/bf8dc1e4c/tmp/opencode/venv-opt-python/bin/python -m pytest -q`:
  **305 passed, 16 skipped** (optional `torch`, `pymc`, `jax`, `pyvinecopulib` unavailable),
  **5 deselected** (slow). Focused files (`test_guarantees.py`, `test_laplace.py`,
  `test_bayes_ops.py`, `test_gpu_model.py`, `test_bicop.py`, `test_hfunc.py`) all pass.
- `ruff check` and `ruff format --check` pass on all modified Python files.

## Risks / behavioral notes

- `_FitState.data` now shares the caller's C-contiguous float64 input by default instead of
  making a defensive copy. Mutating that input array *after* fitting changes subsequent
  `covariance(margins=...)`, symmetry tests and cross-fitted `mi_lower_bound` results; this is
  documented in `Bicop.fit` / `from_data`. Callers needing snapshot semantics can pass
  `data.copy()`; callers not needing data-dependent inference can use `keep_data=False` or
  `drop_fit_data()`. `fit_diagnostics()`/`refine()` and all evaluation/simulation methods work
  without retained data.
- Chunked rank correction changes floating-point reduction shape only for subset `cols`
  outputs (≤2e-13 relative observed); full-matrix `covariance` and `rank_corrected_scores`
  matched the old snapshot bitwise. Wall time is comparable in isolated runs; the final full
  reproducer run was CPU-contended so its `seconds` are not comparable.
- `logpdf_grad(..., wrt_theta=False)` calls the C++ binding once per 8192-row chunk; each call
  recomputes `log_normalizer_grad` (~0.05s default vs ~0.07s chunked at n=100k in isolation,
  exact values). A true skip flag in `_core.cpp` (`dth == nullptr` path already exists in C++
  but is not exposed) would avoid the chunk loop and its 3.4 MB temporary entirely.
- `logpdf_bands` does one `Bicop.logpdf` call per draw per point block (4 blocks for 2000
  points) and preconstructs the `n_draws` `Bicop` objects: isolated time ~0.58s vs 0.34s
  before, while peak drops from 33.5 MB to 7.4 MB and stays bounded as `n_points` grows. The
  block target is `_BAND_BLOCK_BYTES = 4 MiB` (values buffer reused; `overwrite_input` mutates
  only internal temporaries).
- `exact_log_partition_grid` with multiple node counts recomputes when switching node counts
  (cache maxsize=1). Default `nodes=160` remains cached for `mi_lower_bound`; non-default
  calls cost ~0.2–0.4s each but no longer retain multiple 10 MB grids.

## Skipped / remaining items

- **C++ alternatives (out of scope, owned by core agent):**
  - Add a `cols`/subset argument to `_core.features_grad` so symmetry/rank-corrected subset
    paths do not allocate three full `n x 52` arrays at all (current after-peak is dominated by
    those 3×41.6 MB at n=100k; a subset binding would cut the remaining ~125 MB floor).
  - Add `wrt_theta`/`dth=nullptr` flag (or `logpdf_grad_data` binding) for `PairCopula` to skip
    the `gt` allocation without chunking; C++ `logpdf_grad` already checks `if (dth)`.
  - Avoid `features_grad` full arrays by chunked/streamed scoring in C++.
- **Torch/GPU static proposals (left as proposals; no torch installed for runtime
  verification and scope says avoid untested risky edits):**
  - `torch/_pair.py`: reduce default h-function quadrature chunk from 8192 to ~256–512
    (static ~1.76 GiB → ~55–110 MiB forward peak) and factor the 44 Hermite terms/checkpoint
    `_conditional_cdf` blocks; validate with `test_hfunc_chunking_is_exact`/gradcheck.
  - `torch/_sampling.py` / `_core.cpp export_tables`: direction-filtered, batched streaming
    export and optional `release_tables` after `VineSampler._export` (d=20 worst case removes
    ~1.4 GB host export peak and ~919 MB retained C++ tables); reduce default `chunk_rows` /
    scale by `K` and loop the 8 stencil taps instead of `[N,8]` gathers.
  - `gpu/_torch.py`: cap atom chunk by elements (and avoid full `tv=[6,2d,n]` gather; d=20,
    n=100k saves ~450–540 MB f32 / ~1.1 GB f64 peak) and accumulate Hermite Gram in column
    blocks (saves ~260–550 MB peak; dedupe duplicate level-0 columns).
  - `gpu/_selection.py`: drop stale per-level tensors/`cols0` before next level and chunk
    `table_eval` (~100–300 MB peak at d=20,n=100k); drop redundant `.clone()` and release GPU
    locals before CPU fallback.
  - `gpu/_torch.py` `_model_tensors`: build `psi` in row chunks cast to float32 (avoids 49.8 MB
    float64 temp per cache miss) and consider smaller/evicting caches.
- **Other Python items from the report intentionally not changed:**
  - `Bicop.to_dict()` still serializes the 52x52 Hessian (public format), and torch
    `from_vinecop` still retains the full dict; a compact/`include_hessian=False` serialization
    would be a separate API decision.
  - `score_statistic` still forms the `n x P` product temporary (smaller than the feature
    arrays); changing its reduction order would alter exact permutation-test arithmetic.
  - `LaplacePosterior._from_bicop` / `__init__` defensively copy 52x52 arrays (43 kB total;
    negligible). `band` still materializes arbitrary statistic outputs (only quantile copy
    removed).
