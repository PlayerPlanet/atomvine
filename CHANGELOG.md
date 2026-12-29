# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- `Vinecop.from_data(..., matrix=M)` now preserves the requested R-vine matrix (its columns
  and edge order) instead of writing an equivalent but differently ordered matrix, and rejects
  matrices with non-zero entries below the anti-diagonal. Fixed structures with duplicate
  edges, repeated variables or inconsistent shared nodes/conditioning sets are rejected.
- `Vinecop.from_dict` validates the dictionary structure, dimensions, truncation level, edge
  links and pair-copula payloads and raises `ValueError` for malformed inputs (previously
  several malformed cases leaked `KeyError`/`TypeError` or could build an inconsistent vine).
- Format `atomvine.Vinecop/2` now stores and restores the fit summary (`edf` and training
  `mean_loglik`) of ATOMS8 edges as well as sink4 edges, so `Bicop.edf` and
  `Vinecop.fit_stats["train_mean_loglik"]` survive a round trip through `to_dict`/`from_dict`.
- `Sink4Bicop.from_dict` validates parameter, scaling and fit-info fields and reports
  `ValueError` for malformed dictionaries.
- h-function accuracy near the edges of the unit square. The tables behind `hfunc1`, `hfunc2`,
  `hinv1`, `hinv2` and `cdf` were off by up to 0.5–0.95 near the corners (and up to 4e-3 in the
  bulk) for steep copulas. They are now built in normal-score space with closed-form tails,
  Gauss–Legendre panel masses, quintic Hermite interpolation in the running argument and 8-point
  Lagrange interpolation in the conditioning argument: within 8e-7 of the exact h-function for
  fitted t, Clayton, Gumbel (all rotations), Frank, Gaussian, BB and Joe copulas, and within
  1.3e-6 for random parameters.
- `hfunc1` and `hfunc2` are the normalised conditional CDFs,
  ∫₀^v c(u, s) ds / ∫₀¹ c(u, s) ds, so every row ends at exactly 1; `hinv1` and `hinv2` invert
  them by safeguarded Newton.
- `cdf(u, v)` is ∫₀^u h(v | r) dr, the distribution `simulate` samples from.

### Changed

- Accelerated the ATOMS8 core fit, h-table construction, pair/vine evaluation and Dissmann
  vine selection without changing the model or public API. The fit data pass now uses batched
  normal scores and AVX2 Hermite/atom kernels, the Newton Hessian is built from the tensor
  structure of the Hermite quadrature grid (replacing the 2304 x 52² `syrk` every iteration)
  with a fused AVX2 objective and single-pass moment accumulation, h-table rows are built
  from a degree-8 monomial polynomial in the running score with shared dual-direction atom
  loads, vectorized grid/atom bases and lazy per-direction tables/guides, and the aligned
  table buffers are pooled and left uninitialised. `Vinecop` selection uses a persistent
  worker pool, batch h-transform kernels over gathered rank columns and batched validation
  scoring; `PairCopula.logpdf` and `Vinecop.logpdf` use a new AVX2 4-lane log-density kernel.
  On the i5-12600K benchmark host (shared load 4–11), pair fits improve ~2–4x (up to ~10x
  where Newton iterations also drop), pair `logpdf` ~5.6x, one-direction h-table build
  ~2.1–2.8x, cold grid+table build ~3.2x, vine `logpdf` ~5x and 4-thread vine selection
  ~1.3–2.8x (10-thread earlier runs ~2.7–5x). See
  `benchmarks/results/core_opt_report.md` and `benchmarks/core_opt.py`.
- `PairCopula::prepare_many` accepts an optional direction mask (default both directions);
  h-function/inverse tables are built lazily per direction and inverse guides on first use.
  Added `tests/test_core_optimizations.py` for lazy-direction, batch evaluation and bitwise
  thread-determinism checks, and fixed the stray trailing brace in `cpp/tests/smoke.cpp`.

### Added

- Paper benchmark rerun against vinecopulib PR #816 (optimized `tll` fits), with build and
  result provenance in `benchmarks/results/paper_pr816_comparison.md`: `benchmarks/tll_variants.py`
  verifies all TLL variants and `benchmarks/pr816_report.py` renders the comparison. `run.py`
  gained `--methods`/`--label` flags and records start load average in `.machine.json`.
  Secondary PR #816 reruns are recorded as `benchmarks/results/{suite_v2,odd_shapes,vine_odd_shapes,vine_standard}_pr816*`;
  with optimized TLL, TLL fit times drop by roughly 6–120x and several fit-time conclusions
  versus stock pyvinecopulib 1.0.1 change (see the comparison note).
- Random-search structure learning (`select_structure`, `RVineStructure`, `StructureSearchResult`):
  uniform R-vine sampling (Joe 2014, Algorithm 13), hold-out random search with an optional
  Dissmann candidate, the DA-MCS-marg model confidence set (`mcs_alpha`), optional truncation
  with candidate deduplication, and refitting the winner on all data. Candidate fits run in
  parallel across structures in C++, share a tree-1 pair-fit cache, and score validation rows
  while the per-tree h-tables are already built. `Vinecop.from_data(..., structure=...)` accepts
  an `RVineStructure` (or a `pyvinecopulib.RVineStructure`); `matrix=` remains available.
  Added `benchmarks/structure_search.py` and tests.
- Experimental `atomvine.gpu`: batched PyTorch selection of an R-vine's full tree sequence,
  with a CPU fallback and an optional `gpu` dependency extra. `max_trees` can truncate early;
  the remaining trees are completed with independence. Per-edge AIC/BIC/loglik independence is
  applied before each level's h-transform, matching the C++ selector, and results convert to an
  `atomvine.Vinecop` with `SelectionResult.to_vinecop()`. Degenerate numerically tied structures
  fall back to the C++ selector by default (`fallback="cpu"`).
- `atomvine-gpu` command line entry point and `python -m atomvine.gpu` for demo and benchmark
  runs, including an optional `--compare-cpu` check.
- NumPy float64 reference implementation of the pair-copula data pass and Newton solver in
  `atomvine.gpu._reference`, used by tests and debugging.
- Experimental `atomvine.torch`: differentiable pair-level ATOMS8 `logpdf`, `log_partition`,
  `hfunc1` and `hfunc2`, plus a small `Bicop` wrapper. Inputs, parameters and a recomputed
  log-partition all support autograd. The optional extra is `atomvine[torch]`.
- Differentiable `hinv1` and `hinv2` in `atomvine.torch`, solved by bracketed Newton with the
  gradient of the implicit function theorem (first derivatives only).
- Experimental `atomvine.torch.Vinecop`: a whole fitted vine as torch operations, with
  `logpdf` and `loglik` differentiable in the data and in every free edge parameter, optional
  per-edge checkpointing to bound memory, and `to_vinecop()` to hand the current parameters
  back to the CPU path.
- Differentiable `Vinecop.rosenblatt` and `Vinecop.inverse_rosenblatt` in `atomvine.torch`,
  following the CPU sampling order and supporting full and truncated vines; the inverse uses
  the implicit-function gradient of the h-function inverses (first derivatives only).
- One-way `torchvinecopulib` interoperability: `atomvine.torch.Vinecop.to_torchvinecopulib()`
  exports the fitted R-vine structure and ATOMS8 density/h-function grids as a
  `torchvinecopulib.VineCop`, with an optional `atomvine[interop]` extra and optional interop
  tests. The reverse conversion remains future work (documented in `docs/design/torch-autograd.md`).
- Reproducible GPU benchmark script `benchmarks/gpu_backend.py` covering selection against the
  C++ and torch-CPU paths, edge/parameter/log-density parity, and differentiable torch
  operations on CPU and CUDA, with results in `benchmarks/results/gpu_backend.jsonl`.
- CUDA validation and documented tolerances for both `atomvine.gpu` selection and
  `atomvine.torch`: CUDA runs match the CPU torch path to floating-point round-off (~1e-14;
  gradients ~1e-11) and match the CPU selector's edge sets and independence decisions across
  d ∈ {5, 10, 20}, n ∈ {10³, 10⁴, 10⁵}, with per-edge parameter differences ≤ ~2e-4 and
  per-row log-density differences ≤ ~1e-3 in the tested range. `atomvine.torch` also supports
  float32 parameters (with a dtype-aware h-function inverse tolerance) and rejects other dtypes.
- Faster sampling. `Vinecop.inverse_rosenblatt`, `rosenblatt`, `simulate` and `sample` run a
  compiled step plan in C++ over row blocks, with AVX2 batch kernels for the table h-function,
  its inverse and the normal quantile, and take `num_threads` (0 = all cores). `Bicop.hfunc1`,
  `hfunc2`, `hinv1`, `hinv2`, `simulate` and `sample` take `num_threads` (default 1) and now
  use the same batch table kernels (about 2.5–4× faster than the scalar per-row table path).
  The h-inverse starts from a per-column guide and a cubic inverse guess, polishes with two
  Newton steps, reads each lane's 8-column stencil with two vector loads instead of gathers,
  and converts its running score with a vectorised normal CDF (~2e-16 absolute error). Plan
  row blocks give each worker one large block (up to 131072 rows, bounded by 64 MiB of
  scratch) and reuse uninitialised per-worker scratch, reducing table reloads by 20–30% in
  large plans. Table construction writes 8-row chunks per copula direction so node-major
  stores stay in cache (d = 20 with 16 threads: 0.387 s → 0.311 s vs the old all-thread
  build). Results agree with the previous path to about 1e-11 (see
  `docs/design/fast-sampling.md`).
- `benchmarks/sampling.py`: CPU sampling benchmark against pyvinecopulib, results in
  `benchmarks/results/sampling.{jsonl,md}`. It reports `simulate`, both Rosenblatt transforms
  and `Bicop.simulate` through n = 1e6, accepts `--threads` for thread scaling, and records
  accuracy against the NumPy reference, round trips, thread-count determinism and AVX2 vs the
  portable kernels.
- `atomvine.torch.VineSampler`: batched (inverse) Rosenblatt transforms and simulation on a
  torch device, for one fitted ATOMS8 vine or a batch of same-structure vines, from the
  core-exported h-tables; fused Triton kernels on CUDA (one launch per dependency level and
  step type) and a pure-torch fallback, with float64 (matching the CPU core to ~1e-12) and
  float32 (moderate Monte Carlo accuracy, documented tail cost) evaluation. The C++ core adds
  `table_layout` and `Vinecop.export_tables` for the device tables; sink4 vines are rejected
  because they have no table export.
- `benchmarks/sampling_gpu.py`: reproducible CPU-vs-GPU (float64/float32) sampling benchmark
  with accuracy, device/host paths, setup and same-structure batch timings; results in
  `benchmarks/results/sampling_gpu.{jsonl,md}`. Design notes and measured numbers are in
  `docs/design/fast-sampling.md`.
- Experimental sink4 pair copula (`atomvine.experimental.Sink4Bicop`) — research preview.
- Experimental ATOMS-HS pair copula (`atomvine.experimental.AtomsHSBicop`,
  `FitControlsAtomsHS`) — pair-copula-only research preview of the mixed Hermite +
  localised cubic-spline grid minimum-information family in
  `docs/research/next-exponential-family.md`: parity-adapted orthonormal mixed basis,
  double-centred Clayton/Gumbel tail atoms, Sinkhorn-uniform margins, convex Sinkhorn-Newton
  dual fit with six-candidate AIC path and EDF diagnostics, closed-form bilinear
  pdf/cdf/h/h-inverses, exact D4 transforms (`rotated`/`reflected`/`transposed`) and
  `to_dict`/`from_dict`; grid/basis/atom dictionary configurable (`M/Z/q/d_herm/n_knots/atoms`).
  Includes `tests/test_atoms_hs.py`, `benchmarks/atoms_hs_pair.py`, results in
  `benchmarks/results/atoms_hs_pair*` and implementation/benchmark notes in
  `docs/research/atoms-hs-implementation.md`. Not yet integrated into vine selection.
- sink4 edges in vines (experimental): `FitControlsVinecop(family_set=...)` chooses each edge's
  family from ATOMS8 only (the default, unchanged), sink4 only, or both by `selection_criterion`
  (AIC/BIC on each fit's effective degrees of freedom, or log-likelihood); independence is still
  chosen by the same criterion. `FitControlsVinecop(sink4_controls=FitControlsSink4(...))` sets
  the sink4 penalty. Fitting, `logpdf`/`pdf`/`loglik`, `aic`/`bic` (sink4 edges count their
  effective degrees of freedom), `rosenblatt`, `inverse_rosenblatt` and `simulate` all support
  mixed-family vines; results do not depend on `num_threads`. Using sink4 emits the
  `ExperimentalWarning`.
- `Vinecop.from_data(..., matrix=M)` fits the pair copulas of a given R-vine structure
  (vinecopulib's matrix convention) instead of selecting one.
- `Vinecop.get_family(tree, edge)` and `Vinecop.families` (`"atoms8"`, `"sink4"` or `"indep"`).
- Vine dictionary format `atomvine.Vinecop/2`, written only when a vine has sink4 edges (it adds
  a `family` to every edge); ATOMS8-only vines are still written as `atomvine.Vinecop/1`, and
  both versions load. Round trips, including through JSON, are bit-exact.
- `benchmarks/vine_odd_shapes.py` (vine-level comparison on odd-shaped edges with the structure
  fixed) and `benchmarks/sink4_rank_step.py` (why h-outputs are re-ranked before sink4 fits).
- `benchmarks/suite_v2.py` (benchmark suite v2 for issue #16): fixed, random and Dissmann vine
  structures; TLL constant/quadratic and grid-size variants; one-/two-parameter parametric
  baselines fitted with `itau`; pair- and vine-level evaluation-path timings; and the six
  Gaussian-mixture odd shapes plus Mixture I--III from arXiv:1603.04229 (also available in
  `benchmarks/odd_shapes.py` via `--shape-set`). Results and report are in
  `benchmarks/results/suite_v2*`.
- `benchmarks/vine_standard.py` (standard-suite mixed-family comparison with full structure
  selection against ATOMS8-only, TLL and parametric) and `benchmarks/vine_mixed_threads.py`
  (thread scaling of mixed-family fitting and evaluation), with results and reports in
  `benchmarks/results/`.
- Statistical guarantees for the ATOMS8 pair copula (#23). Proofs, assumptions and
  verification tables are in `docs/theory.md`, and `benchmarks/guarantees.py` reproduces the
  tables. Fits are unchanged: single pair fits are bit-identical, and nothing below runs unless
  called.
  - `Bicop.fit_diagnostics()`: a convergence certificate built on the strict convexity of the
    fit's objective. It gives the float64 gradient, the minimum Hessian eigenvalue, and rigorous
    bounds on the distance to the unique minimiser and on the log-likelihood left on the table.
    `Bicop.refine()` polishes a fit with float64 Newton steps.
  - `Bicop.aic(u, df="edf")` and `Bicop.bic(u, df="edf")` charge the effective degrees of
    freedom `Bicop.edf` instead of the nominal 52. The default stays 52.
  - `Bicop.covariance()`, `Bicop.standard_errors()` and `Bicop.wald_test(L, r)`: a sandwich
    covariance with the Genest–Ghoudi–Rivest correction for pseudo-observations.
  - `Bicop.rotated(90 | 180 | 270)`, `Bicop.reflected("u1" | "u2")` and `Bicop.transposed()`:
    exact symmetries of the square, with no refit.
  - `atomvine.symmetry_test(u, "exchangeability" | "radial")`, also available as
    `Bicop.test_exchangeability()` and `Bicop.test_radial_symmetry()`: score tests of
    symmetry with parametric-bootstrap p-values.
  - `atomvine.independence_test(u)`: a score test of independence that needs no fit. It is
    centred and scaled by exact permutation moments, and reports a one-step estimate of the
    log-likelihood gain.
  - `Bicop.mi_lower_bound()`: a cross-fitted Donsker–Varadhan lower bound on the mutual
    information, with a confidence interval.
  - C++: `PairCopula::fit_info()` (`FitInfo`: data feature means, ridge, final gradient and
    exit status), and `features()` / `features_grad()`.

- Exact h-functions by adaptive Gauss–Kronrod quadrature: `Bicop.hfunc1(u, method="exact")` and
  `hfunc2(u, method="exact")`.
- Gradients: `Bicop.hfunc1_grad` and `hfunc2_grad` (h and its derivatives in u, v and the 52
  parameters, by quadrature), and `Bicop.logpdf_grad`.
- `Vinecop.loglik_grad(u, num_threads=0, wrt_data=False)`: reverse-mode gradient of the vine
  log-likelihood with respect to every pair copula's 52 parameters (one `(edges, 52)` array per
  tree, in `pair_copulas` order) and optionally the uniform inputs. Independent and truncated
  edges contribute zero rows. Currently uses the exact quadrature path for the h-functions and
  their gradients.
- `Vinecop.logpdf_grad(u, num_threads=0, method="exact", wrt_theta=True)`: row log-densities,
  gradients with respect to the uniform inputs and (exact path) the parameter gradient. The
  new `method="table"` differentiates the tabulated h-functions analytically, giving the fast
  O(E n) uniform-input gradient for HMC once the h-tables are built; independent and truncated
  edges pass adjoints through identity h-functions.
- Laplace approximation of the ATOMS8 parameter posterior: the fit retains the Newton Hessian
  at the MAP (`Bicop.hessian`, `Bicop.nobs`), and `Bicop.laplace()` returns an
  `atomvine.LaplacePosterior` with covariance/precision, marginal credible intervals,
  posterior sampling, credible bands for any copula statistic (`band`, `logpdf_bands`).
  `Bicop.log_normalizer_grad` and `Bicop.log_normalizer_hessian` expose the log-partition
  derivatives. Hessian and sample size are preserved by `Bicop.to_dict()`/`from_dict()` when
  available.
- Optional Bayesian integrations with lazy imports: `atomvine.pymc` (PyTensor/PyMC Op wrapping
  `Vinecop`/`Bicop` log-density and gradient, plus `vinecop_potential`) and
  `atomvine.numpyro` (JAX-differentiable `vine_logpdf`/`copula_logpdf` custom-VJP primitive and
  NumPyro factor helpers). Install with extras `atomvine[pymc]`, `atomvine[numpyro]` or
  `atomvine[bayes]`.
- Example `examples/bayesian/copula_regression.py` and its README: pseudo-observations of
  pilot regression residuals fitted with an ATOMS8 vine and sampled with PyMC NUTS.
- `Bicop(parameters)` without `log_normalizer` computes the normaliser.
- Design note `docs/design/differentiable-cpu.md` on a gradient of the vine log-likelihood.
- `FitControlsBicop(marginal_penalty=...)` (also on `FitControlsVinecop`): a multiplier on the
  penalty of the 16 pure-marginal Hermite terms (`He_j(z_u) He_k(z_v)` with `j = 0` or `k = 0`),
  whose moments keep the copula's margins uniform. The default `1.0` leaves the fit unchanged;
  `0.0` leaves those terms unpenalised.

### Changed

- Random-search structure learning is substantially faster without changing selection
  results on the benchmark grid: `fit_structures` deduplicates edges by recursive parent
  groups and sides (sharing fits, validation losses, transforms and tables beyond tree 1),
  builds only the h-table directions consumed by the next tree, caches validation normal
  scores, batches table-row kernels and table layouts, and the ATOMS8 fit uses a triangular
  AVX2 `syrk`, separable Hermite feature evaluation and a cheaper Newton Hessian
  preconditioner (exact objective/gradient and final Hessian/edf). On the shared i5-12600K
  host with 4 threads, `benchmarks/structure_search.py` rows are 1.5–2.8x faster than the
  v0.3.0 baseline interleaved on the same host (about 3x on single-thread CPU time, and
  8–16x versus the earlier committed report); MCS/best-candidate decisions match and
  held-out NLLs agree to 4e-5. Results and details are in
  `benchmarks/results/structure_search_optimization.md`.
- sink4 fitting is much faster (about 5× for automatic pair fits and 3.5–4× for single-thread
  mixed-family vine selection in `benchmarks/results/opt_sink4_*`): automatic fits now fit
  the smooth default penalty with the exact Newton path, warm-start the remaining penalties in
  a deterministic chain with lagged-Hessian (chord) steps, screen their effective df from the
  cached factor, and verify the winner (plus any near-tie within a 2 AIC margin) with an exact
  fit, so stored parameters/edf match the fixed-penalty path bit for bit. The variance and small
  dense kernels used by the fit (`dgemm`, Cholesky/TRSM, symmetric Gram, atom margin sums,
  AVX2/FMA and portable paths) were added to `Kernels`, the Hessian/training step no longer
  recomputes dense 61×61 products with scalar loops, and the grid-locate hot path was
  simplified. Sink4 vine `logpdf` and selection transforms share one grid locate for density
  and both h-functions per point (`Sink4 Copula::eval_batch`), about 1.4× faster mixed
  evaluation. `FitControlsSink4.num_threads` is kept for compatibility; automatic fits are
  deterministic and sequential on the calling thread, with parallelism across vine edges.
- sink4 stays an experimental research preview; its stability policy, what may change and the
  planned graduation/deprecation path are now documented in `atomvine.experimental` and the
  README. sink4 vines also serialise ATOMS8 fit summaries in format 2, as noted under Fixed.
- sink4 vine fitting is faster: candidate edges bin the existing ranks directly instead of
  re-ranking and re-binning pseudo-observations, the Hessian/Sinkhorn contractions use the
  AVX2/FMA `lincomb` kernel (same arithmetic order, differences only from FMA rounding), and
  fixed structures use spare threads inside automatic sink4 fits. `Vinecop.logpdf` and the
  selection transforms skip the normal-score transform for sink4 and independence edges and
  balance evaluation blocks across threads.
- GPU selector speed: eager atom-statistics chunks now evaluate their actual length instead of
  padding every tree to `chunk_pairs` (about sevenfold redundant atom work at d=20), the fixed
  model constants and rank-indexed tables are cached per device/n instead of being copied from
  NumPy at every level, per-level host transfers are batched, and the Newton line-search common
  path avoids per-row selects. On an RTX 3080 with torch 2.14.1+cu130, full-depth selection at
  d=20, n=100 000 takes about 0.38 s versus 1.52 s for `Vinecop.from_data` on 8 CPU threads
  (4.0×), and the torch CPU fallback takes about 11.3 s (29× slower than CUDA). `torch.compile`
  remains opt-in; compiled and eager selections agree within the documented tolerance.
- The `atomvine.torch` h-functions integrate the running normal score with a composite
  Gauss-Legendre rule and closed-form clipped tails, replacing the fixed 256-point uniform grid.
  They now agree with `Bicop.hfunc1(u, method="exact")` to 1e-13 for fitted copulas (was about
  1e-2 near the corners) and are cheaper per point. The `n_grid` argument is replaced by
  `n_panels` and `n_nodes`.
- Vine results change: the more accurate, normalised h-functions give different
  pseudo-observations for trees 2 and beyond, so refitting can select slightly different
  parameters (or structures) there, and `loglik`, `simulate` and the Rosenblatt transforms of a
  vine loaded with `from_dict` from 0.1.0 give slightly different values. Single pair-copula fits
  are unchanged.
- The more accurate tables cost more to build: about 10 ms for one pair copula on one thread
  (was about 1 ms). Vine selection builds the tables of a tree in one parallel batch; at d = 10
  with 10 threads `Vinecop.from_data` takes 0.32 s instead of 0.17 s at n = 1000 and 0.74 s
  instead of 0.48 s at n = 100 000.
- `Vinecop.npars` is a float when the vine has sink4 edges (an int otherwise, as before).
- sink4 h-functions are clamped to [0, 1] (rounding could leave them a few ulp outside).
- `to_pyvinecopulib` also converts sink4 pair copulas (to `tll` grids).

## [0.1.0] - 2026-12-05

First public release (alpha).

### Added

- `Bicop`: ATOMS8 pair copula, an exponential family built from Hermite tensor terms in normal
  scores up to total degree 8 plus 8 tail atoms (the log-densities of Clayton(2) and Gumbel(2)
  copulas reflected into each corner).
  - Fitting maximises a penalised likelihood: an n-scaled Gaussian prior, weighted by Hermite
    degree, keeps small samples from overfitting (`FitControlsBicop.penalty`).
  - `fit`, `pdf`, `cdf`, `hfunc1`, `hfunc2`, `hinv1`, `hinv2`.
  - `simulate` and `sample`.
  - `loglik`, `aic`, `bic`.
  - `to_dict` and `from_dict` for serialization.
- `Vinecop`: vine copula built from ATOMS8 pair copulas.
  - Structure selection with Dissmann's algorithm, with optional truncation.
  - Per-edge choice of the independence copula by AIC or BIC on the penalised fit's effective
    degrees of freedom (`FitControlsVinecop.selection_criterion`, `Bicop.edf`).
  - `logpdf`, `pdf`, `loglik`.
  - `rosenblatt` and `inverse_rosenblatt`.
  - `simulate` and `sample`.
  - R-vine matrix in the vinecopulib convention.
  - `get_pair_copula`.
  - `to_dict` and `from_dict` for serialization.
- `FitControlsBicop` and `FitControlsVinecop`, mirroring the pyvinecopulib API.
- Conversion to pyvinecopulib objects with `to_pyvinecopulib`.
- C++17 core with nanobind bindings, built with scikit-build-core.
- AVX2 kernels with runtime CPU dispatch and a portable fallback.
- Multithreaded vine structure selection.

[Unreleased]: https://github.com/PlayerPlanet/atomvine/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/PlayerPlanet/atomvine/releases/tag/v0.1.0
