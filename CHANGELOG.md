# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.2.0] - 2026-12-28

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

- Experimental sink4 pair copula (`atomvine.experimental.Sink4Bicop`) — research preview.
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

[Unreleased]: https://github.com/PlayerPlanet/atomvine/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/PlayerPlanet/atomvine/releases/tag/v0.2.0
[0.1.0]: https://github.com/PlayerPlanet/atomvine/releases/tag/v0.1.0
