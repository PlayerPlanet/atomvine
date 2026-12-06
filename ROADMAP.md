# Roadmap

## v0.2.0: bitwise-reproducible numerics

Tracking issue: [#1](https://github.com/PlayerPlanet/atomvine/issues/1) ·
Milestone: [v0.2.0](https://github.com/PlayerPlanet/atomvine/milestone/1) ·
Discussion: [#2](https://github.com/PlayerPlanet/atomvine/discussions/2)

**Goal:** the same input gives bitwise-identical fitted parameters, densities, h-functions and
samples on every wheel platform (Linux x86-64 and aarch64, Windows, macOS arm64 and x86-64), with
AVX2 on or off and with any thread count. Across releases, changes to the numbers are versioned
and announced.

Work happens on the `v0.2.0` branch and is merged to `main` for the release.

### 1. A lane type for every kernel
- [ ] `Lanes<T, 8>` exposes only operations IEEE 754 rounds correctly: `+ - * /`, `sqrt`, `fma`.
- [ ] Backends: AVX2+FMA, and a portable one that emulates 8 lanes.
- [ ] Port `vexp`, `vlog`, `rowdot`, `syrk` and the data pass to kernels written once over
  `Lanes`.

### 2. Fixed-order reductions
- [ ] A `FixedOrderSum` type: 8 lane accumulators and a fixed pairwise combine; leftover
  elements padded with zeros, with no scalar tail loops.
- [ ] Every reduction in `pair.cpp` and `vine.cpp` goes through it.

### 3. Our own elementary functions
- [ ] Polynomial `exp`, `log` and `log1p` built only from the operations allowed by `Lanes`,
  shared by the scalar and SIMD code.
- [ ] Normal quantile (Acklam plus one Halley step) on top of them.
- [ ] No `std::exp`, `std::log` or `std::erfc` left in numerical code paths (a CI grep enforces
  this).

### 4. Compiler settings
- [ ] `-ffp-contract=off` on GCC and Clang, `/fp:precise` on MSVC, `-ffast-math` banned.
- [ ] Every fused multiply-add written as `fma()`.

### 5. Hessian precision
- [ ] Benchmark double against fixed-order float32 for the 2304 × 52 quadrature product; use the
  same choice on both paths.

### 6. Optional: exact sufficient statistics
- [ ] Fixed-point 128-bit accumulation of the bounded features, which makes the sums independent
  of order and allows a parallel data pass.

### 7. Release discipline
- [ ] A `NUMERICS_VERSION` constant, stored by `to_dict()`, with a warning on load if it doesn't
  match.
- [ ] Golden SHA-256 hashes of fitted parameters on fixed datasets, checked in CI on every wheel
  platform with AVX2 on and off and with 1 and N threads.
- [ ] `test_generic_kernels_match_avx2` checks exact equality.
- [ ] A CHANGELOG section, "Numerical changes", required whenever `NUMERICS_VERSION` changes.

### 8. Measure and report
- [ ] Rerun `benchmarks/run.py` and report the speed cost, expected to be roughly 10–25% on the
  AVX2 path but not yet measured.
- [ ] Update the paper and README.

## Next bridge: Bayesian models with a copula dependence term

The finance example (`examples/finance/`) shows atomvine inside a frequentist loop. The next set
of examples puts it inside Bayesian models, where a copula joins margins that carry their own
parameters and priors.

- **Copula likelihoods in a probabilistic programming language.** Write a model's joint density
  as c(F1(y1 | θ), ..., Fd(yd | θ)) · ∏ fi(yi | θ) and sample θ with HMC. This needs the gradient
  of log c with respect to its uniform inputs. ATOMS8 is built from Hermite polynomials and fixed
  tail atoms, so that gradient is analytic. Add `logpdf_grad` to `Bicop` and `Vinecop`, then wrap
  it as a PyMC Op and a NumPyro or JAX primitive.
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

## Later: a PyTorch / CUDA backend

ATOMS8 suits a GPU: every pair fit is the same small dense problem. Sufficient statistics are one
feature map over the data. Each Newton step evaluates a fixed 48 × 48 quadrature grid and solves
a 52 × 52 system. A tree's candidate pairs can therefore be fitted as one batch: batched feature
means, batched grid evaluations, batched Cholesky factorisations.

- `atomvine.torch`: `Bicop` and `Vinecop` whose `logpdf`, h-functions and inverses are
  differentiable torch operations, so a fitted vine can sit inside a neural network or a
  variational model. This also serves the Bayesian bridge above.
- Batched selection of a whole tree on CUDA, with CPU fallback through the same code.
- Interoperate with torchvinecopulib (Cheng, Vatter and Nagler), which already treats vines as
  differentiable computational graphs. A GPU ATOMS8 family there may be the better place for it.
- GPUs do not guarantee bitwise-identical results across devices. The CPU path keeps the v0.2.0
  guarantee; the GPU path documents a tolerance instead.

## Later

- An ARM NEON backend for `Lanes`.
- Bindings for R.
