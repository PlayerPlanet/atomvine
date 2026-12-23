# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Experimental sink4 pair copula (`atomvine.experimental.Sink4Bicop`) — research preview.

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
