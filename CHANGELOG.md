# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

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

### Added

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
- Experimental sink4 pair copula (`atomvine.experimental.Sink4Bicop`) — research preview.
- Exact h-functions by adaptive Gauss–Kronrod quadrature: `Bicop.hfunc1(u, method="exact")` and
  `hfunc2(u, method="exact")`.
- Gradients: `Bicop.hfunc1_grad` and `hfunc2_grad` (h and its derivatives in u, v and the 52
  parameters, by quadrature), and `Bicop.logpdf_grad`.
- `Bicop(parameters)` without `log_normalizer` computes the normaliser.
- Design note `docs/design/differentiable-cpu.md` on a gradient of the vine log-likelihood.
- `FitControlsBicop(marginal_penalty=...)` (also on `FitControlsVinecop`): a multiplier on the
  penalty of the 16 pure-marginal Hermite terms (`He_j(z_u) He_k(z_v)` with `j = 0` or `k = 0`),
  whose moments keep the copula's margins uniform. The default `1.0` leaves the fit unchanged;
  `0.0` leaves those terms unpenalised.

### Changed

- Vine results change: the more accurate, normalised h-functions give different
  pseudo-observations for trees 2 and beyond, so refitting can select slightly different
  parameters (or structures) there, and `loglik`, `simulate` and the Rosenblatt transforms of a
  vine loaded with `from_dict` from 0.1.0 give slightly different values. Single pair-copula fits
  are unchanged.
- The more accurate tables cost more to build: about 10 ms for one pair copula on one thread
  (was about 1 ms). Vine selection builds the tables of a tree in one parallel batch; at d = 10
  with 10 threads `Vinecop.from_data` takes 0.32 s instead of 0.17 s at n = 1000 and 0.74 s
  instead of 0.48 s at n = 100 000.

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
