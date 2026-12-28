# Roadmap

Milestones: [v0.2.0](https://github.com/PlayerPlanet/atomvine/milestone/1) ·
[v0.3.0](https://github.com/PlayerPlanet/atomvine/milestone/2) ·
Discussion: [#2](https://github.com/PlayerPlanet/atomvine/discussions/2)

## v0.2.0 (planned 2026-12-28): accuracy, a second pair copula, fairer benchmarks

Reviewers of v0.1.0 raised points about how atomvine is compared with other vine copula
libraries:

- comparisons that mix pair-copula quality with structure selection, rather than also fitting
  every library on the same fixed structures;
- `tll` run only with its quadratic (default) variant;
- timings that report fitting but not the evaluation paths (pdf, h-functions, Rosenblatt and
  inverse Rosenblatt, simulation);
- test copulas that are all smooth and unimodal, where a low-degree exponential family does well
  by construction.

v0.2.0 answers the ones that can be answered by the end of the year and plans the rest for
v0.3.0.

- **Accurate h-functions** ([#8](https://github.com/PlayerPlanet/atomvine/pull/8)). The
  h-function tables were off by up to 0.95 near the corners of the unit square for steep copulas.
  They are rebuilt in normal-score space (within about 1e-6 of the exact h-function). Also: exact
  h-functions by quadrature, gradients of `logpdf` and the h-functions in `u`, `v` and the
  parameters, and the `marginal_penalty` fit control.
- **sink4, an experimental research preview.** A grid minimum-information pair copula (Bedford,
  Daneshkhah and Wilson, arXiv:1210.7485) with exactly uniform margins and closed-form h-functions,
  shipped as a bivariate preview. Its API may change; it is not yet used inside vines.
- **Odd-shapes benchmark** (`benchmarks/odd_shapes.py`). Bivariate accuracy (KL from the true
  copula) on Gaussian-mixture copulas: X shapes, bimodal and anti-diagonal clusters, scale
  mixtures and unequal blobs, against `tll` (constant and quadratic) and parametric families, for
  ATOMS8 and sink4. These are the shapes where ATOMS8 is weakest, and the results say so.
- **Stretch: fitting a vine on a given structure.** `Vinecop.from_data(..., structure=...)`, so
  that libraries can be compared with selection held fixed. Ships in v0.2.0 if it is ready and
  reviewed in time, otherwise in v0.3.0.

Not in v0.2.0: the PyTorch/CUDA backend, random-search structure learning and
bitwise-reproducible numerics (see below).

## v0.3.0: GPU backend, structure search, sink4 in vines

Milestone: [v0.3.0](https://github.com/PlayerPlanet/atomvine/milestone/2).

- **PyTorch / CUDA backend** ([#4](https://github.com/PlayerPlanet/atomvine/issues/4); PRs
  [#5](https://github.com/PlayerPlanet/atomvine/pull/5),
  [#6](https://github.com/PlayerPlanet/atomvine/pull/6),
  [#7](https://github.com/PlayerPlanet/atomvine/pull/7), and the sampling work in
  [#12](https://github.com/PlayerPlanet/atomvine/pull/12)).
  ATOMS8 suits a GPU: every pair fit is the same small dense problem. Sufficient statistics are
  one feature map over the data. Each Newton step evaluates a fixed 48 × 48 quadrature grid and
  solves a 52 × 52 system. A tree's candidate pairs can therefore be fitted as one batch.
  - `atomvine.torch`: `Bicop` and `Vinecop` whose `logpdf`, h-functions and inverses are
    differentiable torch operations, so a fitted vine can sit inside a neural network or a
    variational model.
  - Batched selection of a whole tree on CUDA, with CPU fallback through the same code.
  - Interoperate with torchvinecopulib (Cheng, Vatter and Nagler), which already treats vines as
    differentiable computational graphs.
  - GPUs do not guarantee bitwise-identical results across devices; the GPU path documents a
    tolerance.
- **Fast sampling** ([#15](https://github.com/PlayerPlanet/atomvine/issues/15); research in
  [#12](https://github.com/PlayerPlanet/atomvine/pull/12)). A CPU inverse Rosenblatt and batched
  GPU sampling: in the research branch, `inverse_rosenblatt` at d = 10, n = 10⁶ went from 28.8 s
  to 1.2 s on 10 threads, and to 0.055 s on a GPU in float32.
- **Random-search structure learning**
  ([#13](https://github.com/PlayerPlanet/atomvine/issues/13); design in
  [#10](https://github.com/PlayerPlanet/atomvine/pull/10)). Hold-out random search over R-vine
  structures with a model confidence set, following Vatter and Nagler (arXiv:2510.20035). Needs
  fitting on a given structure first.
- **sink4 in vines and per-edge family choice**
  ([#14](https://github.com/PlayerPlanet/atomvine/issues/14)). Each edge chooses between ATOMS8,
  sink4 and independence.
- **Fair benchmark suite v2 and paper revision**
  ([#16](https://github.com/PlayerPlanet/atomvine/issues/16)). Fixed true structures, `tll`
  constant and quadratic, evaluation-path timings and unusual shapes, in one suite.
- **ATOMS8 as a family in pyvinecopulib / rvinecopulib**
  ([#17](https://github.com/PlayerPlanet/atomvine/issues/17)).
- **Examples:** factor stress testing with vine vs Gaussian copulas
  ([#18](https://github.com/PlayerPlanet/atomvine/issues/18)), and the Bayesian examples below
  ([#3](https://github.com/PlayerPlanet/atomvine/issues/3)).

### Next bridge: Bayesian models with a copula dependence term

Issue: [#3](https://github.com/PlayerPlanet/atomvine/issues/3).

The finance example (`examples/finance/`) shows atomvine inside a frequentist loop. The next set
of examples puts it inside Bayesian models, where a copula joins margins that carry their own
parameters and priors.

- **Copula likelihoods in a probabilistic programming language.** Write a model's joint density
  as c(F1(y1 | θ), ..., Fd(yd | θ)) · ∏ fi(yi | θ) and sample θ with HMC. This needs the gradient
  of log c with respect to its uniform inputs. ATOMS8 is built from Hermite polynomials and fixed
  tail atoms, so that gradient is analytic. `Bicop.logpdf_grad` arrives in v0.2.0 (#8); add it
  to `Vinecop`, then wrap it as a PyMC Op and a NumPyro or JAX primitive.
- **Uncertainty for the copula itself.** The penalised fit is a MAP estimate under a Gaussian
  prior, and the Newton solver already holds the Hessian at the optimum. A Laplace approximation
  gives a posterior over the 52 parameters almost for free. That gives credible bands for
  conditional quantiles like those in the finance example, without bootstrapping.
- **Copulas as priors.** Fit a vine to posterior draws from one analysis and use it as the joint
  prior of the next ("posterior passing"), keeping dependence between parameters that independent
  marginal priors would drop.
- **Examples to write:** a regression whose residual dependence is an ATOMS8 copula (PyMC);
  insurance claim frequency and severity joined by a copula; sequential updating with a vine
  prior.

## Later

### Bitwise-reproducible numerics

Tracking issue: [#1](https://github.com/PlayerPlanet/atomvine/issues/1).

This was the original v0.2.0 plan. It moves later because the accuracy and benchmarking work
above answers more pressing questions. Cheap parts may land earlier: a `NUMERICS_VERSION`
stored by `to_dict()`, and golden hashes of fitted parameters checked on one platform.

**Goal:** the same input gives bitwise-identical fitted parameters, densities, h-functions and
samples on every wheel platform (Linux x86-64 and aarch64, Windows, macOS arm64 and x86-64), with
AVX2 on or off and with any thread count. Across releases, changes to the numbers are versioned
and announced.

#### 1. A lane type for every kernel
- [ ] `Lanes<T, 8>` exposes only operations IEEE 754 rounds correctly: `+ - * /`, `sqrt`, `fma`.
- [ ] Backends: AVX2+FMA, and a portable one that emulates 8 lanes.
- [ ] Port `vexp`, `vlog`, `rowdot`, `syrk` and the data pass to kernels written once over
  `Lanes`.

#### 2. Fixed-order reductions
- [ ] A `FixedOrderSum` type: 8 lane accumulators and a fixed pairwise combine; leftover
  elements padded with zeros, with no scalar tail loops.
- [ ] Every reduction in `pair.cpp` and `vine.cpp` goes through it.

#### 3. Our own elementary functions
- [ ] Polynomial `exp`, `log` and `log1p` built only from the operations allowed by `Lanes`,
  shared by the scalar and SIMD code.
- [ ] Normal quantile (Acklam plus one Halley step) on top of them.
- [ ] No `std::exp`, `std::log` or `std::erfc` left in numerical code paths (a CI grep enforces
  this).

#### 4. Compiler settings
- [ ] `-ffp-contract=off` on GCC and Clang, `/fp:precise` on MSVC, `-ffast-math` banned.
- [ ] Every fused multiply-add written as `fma()`.

#### 5. Hessian precision
- [ ] Benchmark double against fixed-order float32 for the 2304 × 52 quadrature product; use the
  same choice on both paths.

#### 6. Optional: exact sufficient statistics
- [ ] Fixed-point 128-bit accumulation of the bounded features, which makes the sums independent
  of order and allows a parallel data pass.

#### 7. Release discipline
- [ ] A `NUMERICS_VERSION` constant, stored by `to_dict()`, with a warning on load if it doesn't
  match.
- [ ] Golden SHA-256 hashes of fitted parameters on fixed datasets, checked in CI on every wheel
  platform with AVX2 on and off and with 1 and N threads.
- [ ] `test_generic_kernels_match_avx2` checks exact equality.
- [ ] A CHANGELOG section, "Numerical changes", required whenever `NUMERICS_VERSION` changes.

#### 8. Measure and report
- [ ] Rerun `benchmarks/run.py` and report the speed cost, expected to be roughly 10–25% on the
  AVX2 path but not yet measured.
- [ ] Update the paper and README.

### Other

- An ARM NEON backend for `Lanes`.
- Bindings for R.
