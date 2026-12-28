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
