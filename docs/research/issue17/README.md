# Issue #17 research pass: ATOMS8 as a vinecopulib / pyvinecopulib family

Status: **working research prototype** (unreleased, opt-in family).  ATOMS8 is
implemented at the C++ `AbstractBicop` level in a local fork of vinecopulib,
bound through pyvinecopulib, and checked for parity against atomvine on fixed
datasets.  The prototype compiles, fits, evaluates, serializes, flips, and
participates in a pyvinecopulib `Vinecop`.  It is intentionally **opt-in**:
`BicopFamily.atoms8` exists and `pyvinecopulib.families.atoms8` is exported, but
`atoms8` is not in `bicop_families::all` or `bicop_families::nonparametric`
yet (see blockers below).

## Repositories and commits

| Location | Branch | Commit | Base |
| --- | --- | --- | --- |
| atomvine worktree `/tmp/boats/b3ec6633e/worktrees/pyvinecopulib` | `v03/pyvinecopulib` | see `git log -1` (report/artifacts commit) | `061bca2` |
| external pyvinecopulib clone `/tmp/boats/b3ec6633e/external/pyvinecopulib` | `v03/atoms8` | `14323bf` | `45808b1` |
| external vinecopulib submodule `/tmp/boats/b3ec6633e/external/pyvinecopulib/lib/vinecopulib` | `v03/atoms8` | `6a74f3d` | `4cec4ec` (v1.0.1) |

Nothing was merged or pushed.  The external clone is left in place for
reproduction; the patches and scripts are committed in the atomvine branch
under `docs/research/issue17/`.

### Patch files

- `patches/vinecopulib-atoms8.patch` — applies inside the vinecopulib
  submodule (`lib/vinecopulib` in a pyvinecopulib checkout).
- `patches/pyvinecopulib-atoms8.patch` — applies at the pyvinecopulib root
  (Python binding + family exports + smoke tests; excludes the submodule
  pointer).

Apply order:

```bash
cd /path/to/pyvinecopulib
git apply /path/to/vinecopulib-atoms8.patch     # inside lib/vinecopulib
git apply --exclude=lib/vinecopulib /path/to/pyvinecopulib-atoms8.patch
```

## What maps onto vinecopulib's `AbstractBicop`

The atomvine pair-copula core (`cpp/include/atomvine/pair.hpp`,
`cpp/src/{pair,hfunc,kernels_generic,dispatch,internal}.cpp/hpp`) is packaged
as a dependency-free, header-only file
`include/vinecopulib/bicop/atoms8_core.hpp` (namespace
`vinecopulib::atoms8_core`, generic scalar kernels, serial `parallel_for`, all
definitions `inline`).  `Atoms8Bicop` in `include/vinecopulib/bicop/atoms8.hpp`
and `implementation/atoms8.ipp` derives from `AbstractBicop`:

| `AbstractBicop` hook | ATOMS8 prototype implementation |
| --- | --- |
| family / name | `BicopFamily::atoms8`, name `"ATOMS8"`; rotationless; `bicop_families::rotationless` includes it |
| `fit(data, method, mult, grid_size, weights)` | Calls `atoms8_core::PairCopula::fit` with atomvine defaults (`max_iter=50`, `grad_tol=1e-6`, ridge penalty `3.0`, power `3.0`, atom weight `1.0`, marginal penalty `1.0`). Continuous `n x 2` only; non-empty `weights` and discrete layouts throw a clear error in this prototype. Ignored `method/mult/grid_size` (no `FitControlsBicop` fields exist for ATOMS8 options yet). |
| `pdf_raw` | `exp(PairCopula::logpdf(u1,u2))`, using the 52 natural parameters and the log-partition `A(theta)` recomputed from the parameters. Upstream `AbstractBicop::pdf` still applies its `DBL_MIN/DBL_MAX` trim. |
| `cdf` | `PairCopula::cdf` (cubic-Hermite cdf table built lazily; normal-score tail clipping as in atomvine). |
| `hfunc1_raw` / `hfunc2_raw` | `PairCopula::hfunc1` / `hfunc2` (normal-score quintic-Hermite h-tables with Lagrange conditioning interpolation, built lazily once per copula and shared thread-safely). |
| `hinv1_raw` / `hinv2_raw` | `PairCopula::hinv1` / `hinv2` (safeguarded Newton inversion of the h-tables). |
| `get_parameters` / `set_parameters` | 52 x 1 natural-parameter matrix (`1 x 52` also accepted on input). `A(theta)` is recomputed with `PairCopula::log_partition` when parameters are set/loaded; all-zero parameters are the independence copula. |
| parameter bounds | `±inf` in a 52 x 1 matrix (natural parameters are unconstrained). |
| `get_npars` / `set_npars` | Fit returns atomvine's effective degrees of freedom (`cop.edf()`), matching the nonparametric-family semantics of TLL; `set_parameters` falls back to 52 for a user-manufactured parameter vector. **Note:** atomvine's `Bicop.npars` reports 52 and its AIC/BIC use 52; this prototype uses edf for upstream AIC/BIC consistency. |
| `parameters_to_tau` | Deterministic 1000-point ghalton sample through `hinv1`, then `wdm` Kendall tau (same approach as `KernelBicop`). |
| `tau_to_parameters` | `no_tau_to_parameters` (not determined by tau). |
| `flip` | Swaps the Hermite coefficient matrix (`theta[j,k] <-> theta[k,j]`) and the eight atom weights via `ATOM_SWAP`, preserving `A`. |
| serialization | Uses upstream `Bicop::to_json` / `from_json` / `to_file` (JSON and CBOR) and pickle JSON state unchanged: family name `"ATOMS8"`, `par` = 52 x 1 theta, `rot=0`, `vt`, `nobs`, `ll`, `npars`. The log-normalizer is not stored separately; it is deterministically recomputed on load. |
| derivatives / taildep | Derivatives are not exposed (family is not in `parametric`; `Bicop` derivative methods reject nonparametric families). Tail dependence falls back to upstream NaN default; Blomqvist beta uses generic `cdf(0.5,0.5)`. |
| summary / inverse-Rosenblatt paths | Special-cased in `Bicop::str`, `Vinecop` summary, and the nonparametric parameter-free paths of `hfunc1_continuous` / `hinv2_continuous`. |

The atomvine exact paths (`hfunc1_exact`, `hfunc2_exact`, `logpdf_grad`,
`hfunc*_grad`, `log_normalizer_grad`) are present inside `atoms8_core.hpp` but
are not yet wired into a public pyvinecopulib method.

## Build and exact commands used

Environment: Linux, 16 logical CPUs (shared), system Python 3.12.3, Eigen
headers at `/usr/include/eigen3`, Boost headers at `/usr/include`.

```bash
VENV=/tmp/boats/b3ec6633e/tmp/opencode/venv-issue17
uv venv --python /usr/bin/python3 "$VENV"
uv pip install --python "$VENV/bin/python" \
  "scikit-build-core>=0.5.0" "nanobind>=2.7.0" "libclang>=18,<19" \
  "numpy>=2.0" "matplotlib>=3.0" "networkx>=3.0" "array_api_compat>=1.7" \
  ninja "cmake>=3.20" pytest scipy

cd /tmp/boats/b3ec6633e/external/pyvinecopulib
git submodule update --init --recursive
EIGEN3_INCLUDE_DIR=/usr/include/eigen3 Boost_INCLUDE_DIRS=/usr/include \
CMAKE_BUILD_PARALLEL_LEVEL=8 \
  uv pip install --python "$VENV/bin/python" -e . --no-build-isolation

# atomvine reference build (same source tree as this branch)
cd /tmp/boats/b3ec6633e/worktrees/pyvinecopulib
CMAKE_BUILD_PARALLEL_LEVEL=8 \
  uv pip install --python "$VENV/bin/python" -e . --no-build-isolation
```

The CMake docstring generator prints harmless libclang errors about GCC
intrinsic builtins; the extension still links (exit 0).  Rebuilds take ~3 min
because of doc extraction/LTO.

Run checks:

```bash
cd /tmp/boats/b3ec6633e/external/pyvinecopulib
"$VENV/bin/python" -m pytest tests/test_bicop.py tests/test_bicop_atoms8.py \
  tests/test_pickling.py -q -o addopts="" --disable-warnings
"$VENV/bin/python" \
  /tmp/boats/b3ec6633e/worktrees/pyvinecopulib/docs/research/issue17/parity_atoms8.py \
  --output /tmp/boats/b3ec6633e/worktrees/pyvinecopulib/docs/research/issue17/parity_results.json
"$VENV/bin/python" \
  /tmp/boats/b3ec6633e/worktrees/pyvinecopulib/docs/research/issue17/parity_atoms8.py \
  --generic-atomvine \
  --output /tmp/boats/b3ec6633e/worktrees/pyvinecopulib/docs/research/issue17/parity_results_generic.json
taskset -c 8 "$VENV/bin/python" \
  /tmp/boats/b3ec6633e/worktrees/pyvinecopulib/docs/research/issue17/benchmark_atoms8_vs_tll.py \
  --n-eval 100000 --fit-repeats 5 --eval-repeats 5 \
  --output /tmp/boats/b3ec6633e/worktrees/pyvinecopulib/docs/research/issue17/benchmark_results.json
```

`build_and_check.sh` in this directory wraps the same build/check sequence.
Regression tests: **62 passed, 4 skipped, 1 xfailed** in
`test_bicop.py + test_bicop_atoms8.py + test_pickling.py`; the previously
affected discrete-layout and discrete-vine tests also pass after making ATOMS8
opt-in.

## Parity against atomvine

Fixed datasets (`n = 1200`, seed 42): Gaussian rho=0.6, Student t(df=4)
rho=0.6, Clayton theta=2.  Evaluation grid: 2000 uniform points in
`[0.01, 0.99]^2`.  Numbers are maximum absolute differences over the grid.
"Same-parameter" evaluates both libraries on the same 52-vector (log-partition
recomputed by both), isolating evaluation code from fit-kernel/optimization
drift.

Default atomvine build (AVX2 kernels; pyvinecopulib generic scalar kernels):

| dataset | max param diff | loglik abs diff | pdf | cdf | hfunc1 | hfunc2 | hinv1 | hinv2 | same-param max | JSON roundtrip pdf | flip pdf vs swapped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian rho=0.6 | 9.60e-07 | 6.18e-05 | 1.43e-05 | 2.90e-07 | 3.66e-06 | 2.63e-06 | 1.88e-06 | 8.58e-07 | 1.61e-13 | 1.60e-07 | 1.71e-07 |
| Student t4 rho=0.6 | 6.08e-06 | 2.75e-04 | 2.71e-04 | 5.28e-07 | 9.43e-06 | 8.92e-06 | 1.39e-05 | 2.06e-05 | 1.49e-13 | 1.44e-07 | 1.60e-07 |
| Clayton theta=2 | 4.10e-08 | 4.83e-06 | 4.00e-06 | 3.29e-09 | 2.68e-08 | 2.19e-08 | 4.31e-08 | 3.55e-08 | 1.46e-13 | 6.61e-08 | 6.54e-08 |

Forcing atomvine to its generic scalar kernels (`--generic-atomvine`):
max parameter differences 1.53e-06 / 3.76e-08 / 3.62e-08, loglik differences
8.98e-05 / 1.37e-05 / 2.35e-06 for Gaussian / t4 / Clayton; maximum
same-parameter evaluation difference 3.55e-14.  Residual fit drift is from
FMA/vectorization differences between the two compilation flags/optimizers,
not from a model mismatch; evaluation on identical parameters agrees to ~1e-13.

Tolerance gates in `parity_atoms8.py` (parameters <1e-4, loglik <1e-3,
fit-induced evaluation max abs <1e-3, same-parameter evaluation <1e-9,
serialization/flip <1e-5, h-inverse round-trip <1e-8) pass in both modes.
`hinv1`/`hinv2` round-trip errors are ~8e-16.  A 3-d ATOMS8-only vine fit
(`n=600`) gives families `[[ATOMS8, ATOMS8], [ATOMS8]]`, loglik 152.6635, and
identical loglik/pdf after JSON round-trip.

## Benchmark inside pyvinecopulib (ATOMS8 vs TLL, identical overhead)

Both families go through the same `pyvinecopulib.Bicop` class, same controls
(`family_set=[family]`, `num_threads=1`), same `n=1500` data, same
`n_eval=100000` uniform evaluation grid, 5 repeats, pinned to CPU 8 on the
shared host.  TLL uses default `nonparametric_method="constant"`.  `npars` is
each family's `Bicop.npars` (ATOMS8 edf vs TLL edf); AIC/BIC are computed from
`loglik_fit`, `npars`, `n`.  Warm evaluation entries are minimum over repeats
(median was consistent on a quiet CPU; host load was 7–15 during runs).

| dataset | family | fit min ms | fit med ms | npars | loglik | AIC | BIC | pdf warm ms | cdf warm ms | hfunc1 ms | hfunc2 ms | hinv1 ms | hinv2 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian | ATOMS8 | 4.54 | 4.60 | 20.51 | 351.40 | -661.78 | -552.81 | 30.33 | 14.91 | 12.08 | 12.09 | 72.84 | 73.72 |
| Gaussian | TLL | 11.82 | 11.89 | 59.06 | 374.89 | -631.66 | -317.85 | 1.97 | 5.68 | 10.64 | 10.34 | 8.95 | 6.76 |
| Student t4 | ATOMS8 | 5.30 | 5.49 | 20.23 | 386.53 | -732.61 | -625.14 | 30.68 | 15.79 | 12.14 | 12.14 | 73.24 | 72.69 |
| Student t4 | TLL | 9.33 | 9.40 | 58.48 | 401.22 | -685.47 | -374.74 | 1.34 | 3.99 | 7.75 | 7.51 | 6.71 | 6.85 |
| Clayton | ATOMS8 | 6.55 | 6.69 | 17.45 | 639.12 | -1243.33 | -1150.60 | 30.36 | 14.89 | 12.01 | 11.97 | 70.42 | 71.34 |
| Clayton | TLL | 9.35 | 10.38 | 52.13 | 634.87 | -1165.48 | -888.53 | 1.66 | 4.76 | 9.09 | 9.54 | 8.61 | 8.75 |

Speedups (TLL time / ATOMS8 time; >1 means ATOMS8 faster, min timings):

| dataset | fit | pdf | cdf | hfunc1 | hfunc2 | hinv1 | hinv2 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Gaussian | 2.60x | 0.07x | 0.38x | 0.88x | 0.86x | 0.12x | 0.09x |
| Student t4 | 1.76x | 0.04x | 0.25x | 0.64x | 0.62x | 0.09x | 0.09x |
| Clayton | 1.43x | 0.05x | 0.32x | 0.76x | 0.80x | 0.12x | 0.12x |

Observations:

- ATOMS8 fit is ~1.4–2.6x faster than default TLL here, because the 48x48
  quadrature/Newton problem is tiny and data-independent after the 52 feature
  means.
- TLL's bilinear grid interpolation is much faster for `pdf` (~20x) and direct
  quadratic `hinv` (~8x); `hfunc` is comparable (ATOMS8 scalar table evaluation
  vs TLL grid integration), and ATOMS8 `cdf` is ~2.5–4x slower.
- `refit + first call` for ATOMS8 is ~22–29 ms for cdf/hfunc1 (generic serial
  table build per fitted copula) versus ~4–11 ms for TLL; the process-wide
  first ATOMS8 table-grid build is ~0.75 s in this serial generic port (not in
  the steady-state numbers above).  Re-enabling atomvine's AVX2 kernels and
  threaded grid/table preparation would remove most of that cold-start gap.
- Likelihood/AIC/BIC are not an apples-to-apples model-accuracy benchmark:
  ATOMS8 uses its penalized edf (~17–21) while TLL reports edf ~52–59 and
  ATOMS8 has higher likelihood on Clayton, TLL higher on Gaussian/t.  The
  timing comparison above is the fair-overhead comparison; an accuracy study on
  benchmark DGPs (KL/log-score) remains follow-up work.

## Licensing and upstream-friendliness

- atomvine and vinecopulib are both MIT.  The copied core carries a copyright
  header and `ATOMS8_LICENSE` with the full atomvine MIT notice; the patch is
  self-contained.
- All integration is in vinecopulib/pyvinecopulib headers/bindings; the
  atomvine tree is untouched.
- Caveats from issue #17: the issue body notes maintainers “have said they are
  open to it” but also “Scope (to agree with the maintainers first)”; the
  issue currently has **0 comments**, so no concrete API/scope agreement is
  recorded yet.  Before an upstream PR, agree on:
  - family enum/string name (`atoms8` / `"ATOMS8"`), whether it belongs in
    `bicop_families::all` by default, and how rotationless/inverse-normal
    assumptions are documented;
  - parameter representation (52 x 1 natural parameters, derived
    log-normalizer) and whether JSON should store the log-normalizer;
  - `npars` semantics for AIC/BIC (edf vs 52, and whether atomvine's
    `Bicop.npars`/AIC should align);
  - exposing fit controls for penalty/iteration options (or fixing defaults);
  - derivative API mapping (atomvine has analytic gradients in the core, while
    upstream marks nonparametric families as derivative-unsupported);
  - where the core lives (header-only vendored copy vs optional dependency) and
    how AVX2 dispatch/threading is integrated upstream.

## Remaining work / blockers for issue #17

1. **Discrete data**: `Atoms8Bicop::fit` rejects discrete layouts, so ATOMS8 is
   excluded from default `all`/`nonparametric` to avoid breaking existing
   discrete `Bicop`/`Vinecop` selection.  Needs TLL-style latent sampling or a
   documented continuous-only guard plus maintainer agreement.
2. **Weighted fitting**: `weights` are rejected; atomvine's sufficient-statistic
   data pass and penalty scaling need weighted support for parity with
   `Bicop.fit(weights=...)`.
3. **Fit controls**: penalty, penalty_power, atom_weight, marginal_penalty,
   uniform_marginal_targets, max_iter, grad_tol are hardcoded to atomvine
   defaults; needs a `FitControlsBicop`/vinecopulib API decision.
4. **Serialization exactness**: JSON stores only 52 theta; `A(theta)` is
   recomputed, giving ~1e-7 pdf round-trip differences (well within tolerance,
   but not bitwise).  Storing `log_normalizer` or accepting recomputation must
   be decided.
5. **Exact/derivative surface**: exact h-functions and `logpdf_grad` exist in
   `atoms8_core.hpp` but are not exposed through `Bicop`/`Vinecop`; upstream
   derivative API rejects nonparametric families.  Decide whether to add an
   ATOMS8-specific exact/gradient API or keep table-only.
6. **Performance/portability**: the prototype packages the core with generic
   scalar kernels and serial `parallel_for`, and omits the AVX2 dispatch; it
   also lacks pyvinecopulib's `prepare_many` exposure.  Upstream-quality work
   should preserve atomvine's portable AVX2 fallback, threading, and consider
   faster `pdf`/`hinv`/grid initialization.  Only Linux/g++ was tested.
7. **R bindings**: rvinecopulib was not modified in this pass; the C++
   `BicopFamily::atoms8` + `AbstractBicop` changes are reusable once the
   upstream C++ API is agreed, but R enum/serialization/binding exposure and
   tests remain.
8. **Python-only lanes**: torch/sklearn lanes were not extended (TLL remains
   the sklearn default; `TorchTllBicop` has no ATOMS8 counterpart) and no
   docs/tutorial additions were made beyond family docstrings/pyi generation.
9. **Maintainer agreement**: resolve the scope/API questions above with
   vinecopulib/pyvinecopulib maintainers before opening a PR; this branch is a
   research fork only.

## Artifacts in this directory

- `patches/vinecopulib-atoms8.patch`, `patches/pyvinecopulib-atoms8.patch`
- `parity_atoms8.py`, `parity_results.json`, `parity_results_generic.json`
- `benchmark_atoms8_vs_tll.py`, `benchmark_results.json`
- `build_and_check.sh`
- `README.md` (this report)
