# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Experimental sink4 pair copula (`atomvine.experimental.Sink4Bicop`) — research preview.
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

### Changed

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
