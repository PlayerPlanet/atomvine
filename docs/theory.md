# Statistical guarantees of the ATOMS8 pair copula

ATOMS8 is an exponential family, and that structure gives it guarantees most copula families
cannot offer:

1. a fit that is provably unique and comes with a convergence certificate;
2. an honest count of the parameters it uses;
3. standard errors;
4. exact symmetry operations and calibrated symmetry tests;
5. a score test of independence that needs no fit;
6. a lower bound on mutual information.

This page proves each guarantee in a few lines, states its assumptions, and shows how it was
checked numerically. Each claim was tested against the code before it shipped. Where a check
failed, the claim was narrowed or the method replaced, and the failure is reported here.

| | Claim | Status |
|---|---|---|
| 1 | Unique minimiser, convergence certificate | **Holds** (exact). The certificate shows that 15–30% of default fits stop short of `grad_tol`, and `penalty=0` fits often fail. |
| 2 | `edf` is the right parameter count | **Holds with a caveat.** It is a conservative charge: the observed optimism is about 0.45–0.65 × edf, against 52 nominal. |
| 3 | Sandwich standard errors with a rank correction | **Holds** per coefficient (SE ratio 0.99–1.10). Joint Wald tests of many constraints are **not** calibrated. |
| 4 | D4 symmetry: exact transforms, equivariant fit, symmetry tests | Transforms are exact. Equivariance is exact for the minimiser and holds to `≤ 2e-4` relative for the default fit. The Wald symmetry tests failed and were **replaced** by bootstrap score tests (size 0.015–0.078). |
| 5 | Score test of independence, `χ²_P` null | **Holds for degree ≤ 4.** `χ²₂₈` at degree 8 failed (size 0.07–0.105); use the permutation option for degree 8. |
| 6 | Donsker–Varadhan MI lower bound | **Holds.** The population bound is below the true I in every case, and the cross-fitted lower confidence bound covers I in 98–100% of runs. |

How the tables were produced:

- Every table comes from `benchmarks/guarantees.py`: run `python benchmarks/guarantees.py run
  [experiment]`, then `report`. The raw results are in `benchmarks/results/guarantees/`.
- The tests in `tests/test_guarantees.py` check every identity, and a small version of every
  calibration. The longer calibrations are marked `slow`.
- Tables marked *quick* come from the script's `--quick` mode, with fewer replicates.
- The full run was cut short on the development machine, so the *partial* symmetry table has the
  null copulas only.
- Rejection rates are out of the number of replicates shown, so the Monte Carlo standard error at
  5% is about `0.22/√reps`.

## Setting

For pseudo-observations `(u_i, v_i)`, `i = 1..n`, the density is

    log c_θ(u, v) = θ·φ(u, v) − A(θ),      A(θ) = log Σ_g W_g exp(θ·φ_g).

`φ` has 52 features:

- 44 Hermite products `He_j(z_u) He_k(z_v)` with `1 ≤ j + k ≤ 8`, where `z = Φ⁻¹(u)` is clamped
  to `[−3.5, 3.5]` and `He` are the orthonormal Hermite polynomials;
- 8 atoms: the standardised Clayton(2) and Gumbel(2) log-densities, each reflected into the four
  corners.

`A` is a log-sum-exp over a fixed 48 × 48 Gauss–Legendre grid in normal scores. The weights are
`W_g > 0`, and the features `φ_g` are stored in float32 (`Model::PhiF`). The fit minimises

    F(θ) = A(θ) − θ·m̂ + Σ_p r_p θ_p²,      m̂ = (1/n) Σ_i φ(u_i, v_i),

with ridge `r_p = 10⁻⁶ + (λ/n) w_p`. The weight is `w_p = (j + k)³` for Hermite terms and `1` for
atoms, and the default is `λ = 3`. The data enter only through `m̂`.

## 1. A unique fit, with a convergence certificate

**Claim.** `F` is strictly convex for every data set and every penalty, `λ = 0` included, so its
minimiser `θ*` is unique. At any returned `θ`, the gradient `g = ∇F(θ)` certifies the fit:

    ‖θ − θ*‖₂ ≤ ‖g‖₂ / m,      F(θ) − F(θ*) ≤ ‖g‖₂² / (2m),      m = 2 min_p r_p.

**Proof.** Write `p_g(θ) = W_g e^{θ·φ_g} / Σ_h W_h e^{θ·φ_h}`. Then

    ∇A = Σ_g p_g φ_g = μ_θ,      ∇²A = Σ_g p_g (φ_g − μ_θ)(φ_g − μ_θ)ᵀ = Cov_θ(φ) ⪰ 0.

The Hessian is a covariance because every `p_g > 0`. This holds exactly for the discrete
log-sum-exp, not just as an approximation of an integral. So `∇²F = Cov_θ(φ) + 2 diag(r) ⪰ m I`,
with `m ≥ 2·10⁻⁶`, at every `θ`. A strongly convex function is coercive and has exactly one
minimiser. The two bounds are the standard consequences of strong convexity. The features are
also linearly independent on the grid: `λ_min(Cov₀(φ)) = 8.3·10⁻⁶`. ∎

**Assumptions.** The proof assumes exact arithmetic on the stored grid features. The C++ fit
evaluates `F` in float32 features and parameters, so it cannot drive the gradient much below
`10⁻⁶`. The certificate therefore recomputes `g` in float64 at the returned parameters.

**API.** `Bicop.fit_diagnostics()` returns:

- `converged`, `grad_max` and `status`;
- `min_hessian_eigenvalue` and `min_fisher_eigenvalue`;
- `strong_convexity`;
- `theta_error_bound` and `loglik_gap_bound`. The second bound is `n` times the objective
  bound: the most penalised log-likelihood that an exact solver could still gain.

`Bicop.refine()` continues with float64 Newton steps on the same objective. It changes nothing
unless you call it.

**Verification** (`certificate`; 6 copulas × 10 seeds per row: independence, Gaussian 0.5/0.95,
Clayton 3/10, x-shape).

| n | penalty | converged | median grad | max grad | max θ-error bound | max loglik-gap bound | `refine()` converges |
|---|---|---|---|---|---|---|---|
| 50 | 3 | 78% | 5.6e-08 | 3.8e-04 | 8.3e-03 | 2.1e-04 | 100% |
| 200 | 3 | 70% | 1.0e-07 | 1.6e-04 | 1.4e-02 | 6.2e-04 | 100% |
| 1000 | 3 | 72% | 3.6e-07 | 2.1e-04 | 8.1e-02 | 1.9e-02 | 100% |
| 10000 | 3 | 73% | 2.6e-07 | 6.7e-05 | 2.6e-01 | 2.1e-01 | 100% |
| 100000 | 3 | 85% | 2.6e-07 | 2.0e-04 | 6.4e+00 | 1.3e+02 | 100% |
| 50 | 0 | 0% | 7.1e-03 | 6.5e+00 | 8.3e+06 | 3.4e+09 | 78% |
| 200 | 0 | 22% | 3.6e-06 | 9.8e+00 | 1.4e+07 | 4.1e+10 | 98% |
| 1000 | 0 | 33% | 3.6e-06 | 4.1e+01 | 5.2e+07 | 2.7e+12 | 100% |
| 10000 | 0 | 37% | 5.6e-06 | 1.3e-02 | 1.6e+04 | 2.7e+06 | 100% |
| 100000 | 0 | 45% | 1.7e-06 | 1.4e-01 | 1.8e+05 | 3.2e+09 | 100% |

What the table shows:

- **With the default penalty**, 70–85% of fits reach `grad_tol = 1e-6`. The rest stop where
  float32 evaluation stalls the line search, with gradients up to `4e-4`.
- **With `penalty=0`**, 99 of 300 fits stop because the float32 Hessian fails its Cholesky
  factorisation. That Hessian is positive definite in exact arithmetic but ill-conditioned
  (`λ_min ≈ 2e-6`). A further 69 hit `max_iter`. Unpenalised fits from `Bicop.from_data` are
  therefore often far from their optimum. The certificate reports this, and `refine()` fixes it.
- **The bounds are valid but loose.** On test fits the actual distance to `θ*` (found by
  `refine`) is 100–1000 times smaller than `theta_error_bound`. The bounds use the global
  constant `m`, which is the smallest eigenvalue in the worst direction.
  `test_certificate_bounds_hold` checks both bounds against the refined minimiser.

## 2. Effective degrees of freedom

**Claim.** The penalised fit uses `edf = tr(H (H + 2R)⁻¹)` effective parameters, where
`H = Cov_θ̂(φ)` is the Fisher information per observation and `R = diag(r)`. That is a far better
AIC/BIC charge than the nominal 52.

**Derivation.** The training log-likelihood at `θ̂` exceeds its out-of-sample expectation by
`θ̂·(m̂ − m)`, where `m = E φ`. Linearise `μ(θ) + 2Rθ = m̂` at the penalised pseudo-true `θ*`:
`θ̂ − θ* ≈ (H + 2R)⁻¹(m̂ − m)`. The expected optimism is then

    n E[θ̂·(m̂ − m)] ≈ tr((H + 2R)⁻¹ J),      J = n Var(m̂).

This is Takeuchi's correction (TIC). It equals `edf` when `J = H`, that is for a correctly
specified model with known margins.

**Why it matters.** The vine already uses `edf` to decide independence on each edge. But
`Bicop.aic`, `Vinecop.npars` and `Vinecop.aic` charge 52 per ATOMS8 pair. In PR #22's mixed
ATOMS8/sink4 vines, `npars` charges sink4 edges their edf but ATOMS8 edges 52. Every comparison
built on those numbers (across families, or against pyvinecopulib's AIC) penalises ATOMS8 for
about `52 − edf` parameters it does not use. That is 30–40 parameters at `n ≤ 1000`.

**API.** `Bicop.edf`, and `Bicop.aic(u, df="edf")` / `Bicop.bic(u, df="edf")`. The defaults
(`df="nominal"`) are unchanged.

**Verification** (`edf`, 300 replicates per row). The optimism `n(ℓ_train − ℓ_test)` is measured
on a fresh sample of 20 000, with the true copula's own train − test gap subtracted as a control
variate. Training uses pseudo-observations; testing uses the true uniforms.

| copula | n | mean edf | TIC, rank-corrected J | TIC, known-margin J | observed optimism (± 2 se) | nominal |
|---|---|---|---|---|---|---|
| independence | 200 | 11.2 | 4.0 | 9.1 | 4.9 ± 0.3 | 52 |
| independence | 1000 | 19.6 | 8.7 | 16.4 | 10.3 ± 0.4 | 52 |
| independence | 5000 | 30.3 | 16.8 | 27.5 | 19.1 ± 0.6 | 52 |
| Gaussian 0.5 | 200 | 11.0 | 3.7 | 8.8 | 5.4 ± 0.3 | 52 |
| Gaussian 0.5 | 1000 | 18.3 | 7.3 | 15.2 | 9.3 ± 0.5 | 52 |
| Gaussian 0.5 | 5000 | 26.8 | 13.9 | 24.8 | 15.4 ± 0.7 | 52 |
| Clayton 3 | 200 | 9.6 | 2.9 | 7.4 | 4.7 ± 0.5 | 52 |
| Clayton 3 | 1000 | 14.8 | 5.6 | 12.7 | 6.9 ± 0.6 | 52 |
| Clayton 3 | 5000 | 20.9 | 9.5 | 20.1 | 10.6 ± 0.8 | 52 |

**Caveat.** The observed optimism is 0.45–0.65 × edf. With pseudo-observations, the 16
pure-marginal feature means are fixed by the rank grid rather than random, so their share of the
optimism disappears (see §3). `edf` is therefore a conservative charge: about 2× the observed
optimism, compared with 3–10× for the nominal 52. The rank-corrected TIC is closest but slightly
low (0.8–0.9 × the optimism).

## 3. Standard errors and Wald tests

**Claim.** To first order, `θ̂ − θ* = (H + 2R)⁻¹(m̂ − E m̂)`, so

    Cov(θ̂) ≈ (H + 2R)⁻¹ J (H + 2R)⁻¹ / n.

With pseudo-observations, `m̂` is a rank statistic. Genest, Ghoudi and Rivest (1995) show that
`J = Var ψ` with

    ψ(U, V) = φ(U, V) + W₁(U) + W₂(V),      W₁(s) = E[∂_u φ(U, V)(1{s ≤ U} − U)].

`W₂` is defined the same way in `v`. `Bicop.covariance()` estimates `W₁` and `W₂` empirically,
with suffix sums over the observations sorted by `u` (respectively `v`).

There is an exact sanity check. For a pure-marginal feature `g(u)`, `g(U) + W₁(U) = E g` is
constant, because the marginal means of rank data are not random. The empirical correction
removes 98% of that variance; the rest is Riemann error.

`θ*` minimises the *penalised* population objective at this `n`. So the covariance describes the
noise around `θ*`, not the shrinkage bias towards 0.

**API.**

- `Bicop.covariance(margins="ranks" | "known", estimator="sandwich" | "hessian")`
- `Bicop.standard_errors()`
- `Bicop.wald_test(L, r=None)`, which tests `Lθ = r` against `χ²` with `rank(L V Lᵀ)` degrees of
  freedom.

**Verification** (`se`, *quick*, 60 replicates). The table gives the mean estimated SE divided by
the Monte Carlo SD of `θ̂`, as the median over the 28 dependence terms and 8 atoms, with
[10%, 90%] quantiles.

| copula | n | rank-corrected sandwich | known-margin sandwich | inverse Hessian |
|---|---|---|---|---|
| Gaussian 0.5 | 500 | 0.99 [0.87, 1.22] | 1.11 [0.92, 1.43] | 1.38 [1.14, 1.81] |
| Gaussian 0.5 | 5000 | 1.04 [0.90, 1.17] | 1.07 [0.91, 1.39] | 1.19 [0.98, 1.47] |
| Clayton 3 | 500 | 1.10 [1.00, 1.21] | 1.39 [1.05, 1.73] | 1.76 [1.14, 2.24] |
| Clayton 3 | 5000 | 0.99 [0.86, 1.15] | 1.14 [0.86, 1.62] | 1.18 [0.90, 1.64] |

Estimating the margins matters: ignoring it overstates SEs by up to 40%. The simple `H⁻¹/n` is not
adequate (up to 76% too large). The rank-corrected sandwich is calibrated per coefficient, and is
the default.

**What failed.** *Joint* Wald tests of many constraints are badly oversized. The 14-constraint
exchangeability test rejected 30–69% of null samples at the 5% level (table in §4). The covariance
of `Lθ̂` spans four orders of magnitude, and the noise in its smallest estimated eigenvalues
inflates the quadratic form. With the true covariance, the same statistic has size 0.06.
`wald_test` is fine for a single coefficient or a few well-conditioned ones; do not use it for
many constraints at once.

## 4. Symmetry: exact rotations and reflections, and tests of symmetry

**Claim.** The symmetries of the square act on the parameters as signed permutations:

- `u ↦ 1 − u` sends `θ_jk ↦ (−1)ʲ θ_jk`, because `He_j(−z) = (−1)ʲ He_j(z)` and the clamp is
  symmetric. The atoms trade corners.
- `u ↔ v` sends `θ_jk ↦ θ_kj`. Both atoms are exchangeable copulas, so the two off-diagonal
  corners swap.

So rotations and reflections of a fitted copula are exact and need no refit. The fit is also
**equivariant**: fitting transformed data gives the transformed fit.

**Checked against the code.**

- The identities hold to `1e-10` on the actual feature map, for random points, at the clamp and
  beyond it (`test_feature_signed_permutations`).
- The stored float32 grid is invariant bit for bit under the swap and both reflections.
- The weights are exactly swap-symmetric, and reflection-symmetric to `4·10⁻¹⁶` relative.
- The penalty depends only on `j + k` and is the same for every atom.

So `F_T(Sθ) = F(θ)` up to rounding, and by uniqueness (§1) the minimisers satisfy
`θ*(T data) = S θ*(data)`.

The default fit is equivariant only to its convergence tolerance: Newton paths diverge by rounding
and stop at different iterations. The certificates bound the gap, and `test_fit_equivariance`
checks that bound.

**API.** `Bicop.rotated(90 | 180 | 270)` (pyvinecopulib's convention, checked against
pyvinecopulib's Clayton), `Bicop.reflected("u1" | "u2")` and `Bicop.transposed()`.

**Verification** (`equivariance`; Clayton 3, three-cluster and Gaussian 0.5 × 5 seeds). The table
gives `max |θ̂(T data) − S θ̂(data)| / max |θ̂|`.

| map | n | default fit | after `refine(tol=1e-13)` |
|---|---|---|---|
| swap | 200 / 2000 / 20000 | 1.4e-04 / 1.4e-04 / 4.0e-05 | 6.7e-13 / 5.7e-12 / 2.3e-11 |
| reflect u | 200 / 2000 / 20000 | 7.8e-05 / 7.5e-05 / 1.2e-04 | 7.2e-13 / 6.8e-12 / 2.4e-11 |
| rotate 90 | 200 / 2000 / 20000 | 7.3e-05 / 1.3e-04 / 7.0e-05 | 5.2e-13 / 4.2e-12 / 1.3e-11 |
| rotate 180 | 200 / 2000 / 20000 | 7.9e-05 / 2.0e-04 / 9.6e-05 | 6.4e-13 / 5.7e-12 / 2.2e-11 |

**Tests of symmetry.** If `c` is exchangeable, the penalised population objective is
swap-invariant, so its unique minimiser is swap-fixed, whether or not `c` is in ATOMS8. Within
ATOMS8, the constrained fit is the fit to the symmetrised `m̂`. The score at that fit is the
antisymmetric part of `m̂`, `L m̂`, where `L` collects the rows of `I − S` that touch the
dependence terms (`j, k ≥ 1`) and the atoms. Under the null, `E[Lφ] = 0` exactly. Radial symmetry
is handled the same way with the 180° rotation: odd-degree dependence terms vanish and opposite
atoms are equal.

The statistic is `n (Lm̂)ᵀ V⁺ (Lm̂)`, with `V` from the rank-corrected scores of §3. Neither the
first design (a Wald test on `θ̂`) nor the `χ²` reference for this score statistic was calibrated.
The table shows the failures; sign-flip and spectral-truncation fixes were also tried and failed.
The shipped p-value therefore comes from a **parametric bootstrap**. It draws `n_boot` samples of
size `n` from the symmetry-constrained ATOMS8 fit, converts them to pseudo-observations, and
recomputes the same statistic. This captures the rank effects, the heavy tails and the
near-collinearity that break the asymptotics. It costs about `n_boot × 25 ms` at `n = 2000`.

The API is `atomvine.symmetry_test(u, "exchangeability" | "radial", max_degree=4, n_boot=199)`.
`Bicop.test_exchangeability()` and `Bicop.test_radial_symmetry()` apply it to the fitting data.
At degree 4 these are 4 constraints for exchangeability and 6 for radial symmetry. At degree 8
they are 14 and 16.

**Verification** (`wald`, *partial*: null copulas only, 200 replicates per cell, 180 for x-shape,
100 for the degree-8 bootstrap). Rejection rate at 5%. The bootstrap uses 99 samples.

| null copula | n | test | Wald (14/16) | score χ², degree 4 | score χ², degree 8 | **bootstrap, degree 4** | bootstrap, degree 8 |
|---|---|---|---|---|---|---|---|
| Gaussian 0.5 | 500 | exch. | 0.460 | 0.040 | 0.365 | **0.025** | 0.060 |
| Gaussian 0.5 | 2000 | exch. | 0.300 | 0.060 | 0.290 | **0.045** | |
| t₄ 0.5 | 500 | exch. | 0.565 | 0.065 | 0.340 | **0.055** | |
| t₄ 0.5 | 2000 | exch. | 0.530 | 0.060 | 0.270 | **0.045** | |
| x-shape | 500 | exch. | 0.689 | 0.150 | 0.633 | **0.044** | 0.030 |
| Gaussian 0.5 | 500 | radial | 0.355 | 0.025 | 0.305 | **0.015** | 0.030 |
| Gaussian 0.5 | 2000 | radial | 0.215 | 0.050 | 0.180 | **0.035** | |
| t₄ 0.5 | 500 | radial | 0.625 | 0.055 | 0.420 | **0.050** | |
| t₄ 0.5 | 2000 | radial | 0.565 | 0.060 | 0.350 | **0.035** | |
| x-shape | 500 | radial | 0.606 | 0.206 | 0.606 | **0.078** | 0.050 |

The bootstrap's size is 0.015–0.078. The one high cell (x-shape, radial, 0.078) is 1.8 Monte
Carlo standard errors above 5%. Like any parametric bootstrap, it relies on the constrained ATOMS8
fit being close to the true null copula.

**Power.** The full power table for Khoudraji–Gumbel, three-cluster, bimodal-diagonal and
unequal-blobs alternatives was not completed. The tests check single cases, where the p-value
reaches the bootstrap minimum:

- radial symmetry on Clayton(2), `n = 2000`;
- exchangeability on an asymmetric Khoudraji–Gumbel, `n = 3000`.

The pre-bootstrap statistics rejected every alternative at a rate of 1.000 at `n ≥ 500`, except
bimodal-diagonal for radial symmetry at `n = 500` (0.95).

## 5. Score test of independence, without a fit

**Claim.** The ATOMS8 score at `θ = 0` is `n(m̂ − m₀)`. Take the products with `j, k ≥ 1`,
`T_jk = (1/n) Σ_i He_j(z_ui) He_k(z_vi)`. Under independence, conditional on the two observed
margins, every pairing of the columns is equally likely. That gives the **exact** mean and
covariance:

    E₀ T_jk = ā_j b̄_k,      Cov₀(T_jk, T_lm) = S^a_jl S^b_km / (n − 1).

Here `ā` and `S^a` are the mean and covariance of `He_j(z_u)` over the observed `u`, and `b̄`,
`S^b` the same for `v` (Hoeffding 1951). `test_permutation_moments_exact` checks both by
enumerating all 720 permutations of `n = 6`.

The statistic `S = (T − E₀T)ᵀ Cov₀(T)⁻¹ (T − E₀T)` is exactly standardised for any margins:
ranks, ties, and the clamp all included. By Hoeffding's combinatorial CLT it is asymptotically
`χ²_P`. Conditioning on the margins removes any need for a margin correction.

**What failed.** Two parts of the original design failed.

- **Grid moments.** Using the grid's `m₀` and `Σ₀` for centring and scaling fails. Restricted to
  the products, `Σ₀` is far from `I` (`max |Σ₀ − I| = 0.54`, from the clamp), and it does not
  match rank data either. The table shows the result: size 0.000–0.065, conservative and without
  power.
- **`χ²₂₈` at degree 8.** Even with exact moments, degree-7 and degree-8 products are too
  heavy-tailed for the `χ²₂₈` approximation: size 0.07–0.105.

**Atoms** are left out of the test. Their features are not products, so the permutation moments
would cost `O(n²)`. Tail dependence still shows in the products: `He₂He₂` sees the t copula with
`ρ = 0`.

**API.**

- `atomvine.independence_test(u, max_degree=4, n_permutations=0)`. Degree 4 has 6 products, and
  `χ²₆` is calibrated from `n = 200`. For a higher degree, pass `n_permutations=B` to get the exact
  Monte Carlo permutation p-value.
- `IndependenceTest.loglik_gain`, the one-step estimate `n/2 (m̂ − m₀)ᵀ(Σ₀ + 2R)⁻¹(m̂ − m₀)` of the
  log-likelihood an ATOMS8 fit gains over independence. It uses all 52 features and the grid's
  `m₀` and `Σ₀`.

**Verification** (`score`, *quick*). Rejection rate at 5%. The independence rows give the number
of replicates in parentheses; the alternative rows use 100 replicates each. The permutation test
uses 199 permutations.

| copula | n | **χ², deg 4** | χ², deg 6 | χ², deg 8 | perm., deg 8 | grid Σ₀, deg 4 | grid Σ₀, deg 8 | Kendall τ | Spearman ρ |
|---|---|---|---|---|---|---|---|---|---|
| independence | 200 | **0.065** (400) | 0.083 | 0.105 | 0.050 (100) | 0.013 | 0.000 | 0.062 | 0.062 |
| independence | 1000 | **0.062** (400) | 0.070 | 0.092 | 0.040 (100) | 0.037 | 0.013 | 0.060 | 0.060 |
| independence | 10000 | **0.065** (200) | 0.050 | 0.070 | 0.030 (100) | 0.065 | 0.040 | 0.050 | 0.050 |
| Gaussian 0.15 | 100 | 0.21 | 0.18 | 0.21 | 0.08 | 0.04 | 0.00 | **0.38** | 0.37 |
| Gaussian 0.15 | 300 | 0.45 | 0.31 | 0.26 | 0.12 | 0.38 | 0.02 | **0.74** | 0.73 |
| Clayton 0.3 | 100 | 0.39 | 0.39 | 0.32 | 0.20 | 0.20 | 0.01 | 0.47 | **0.51** |
| Clayton 0.3 | 300 | **0.97** | 0.89 | 0.80 | 0.54 | 0.93 | 0.43 | 0.95 | 0.95 |
| x-shape (ρ = ±0.6) | 100 | **0.84** | 0.83 | 0.81 | 0.58 | 0.41 | 0.11 | 0.15 | 0.09 |
| x-shape (ρ = ±0.6) | 300 | **1.00** | 0.99 | 0.99 | 0.91 | 0.97 | 0.89 | 0.13 | 0.13 |
| t₃, ρ = 0 | 100 | **0.65** | 0.64 | 0.63 | 0.43 | 0.26 | 0.02 | 0.07 | 0.06 |
| t₃, ρ = 0 | 300 | **0.96** | 0.95 | 0.95 | 0.86 | 0.91 | 0.78 | 0.17 | 0.16 |
| scale mixture | 100 | **1.00** | 1.00 | 0.99 | 0.97 | 0.98 | 0.90 | 0.45 | 0.25 |
| scale mixture | 300 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.67 | 0.39 |

For the degree-4 `χ²` test under independence, the KS test of uniform p-values gives p = 0.65,
0.28 and 0.44, and the 1% sizes are 0.010–0.015. The 5% sizes of 0.062–0.065 come from 200–400
replicates (MC se ≈ 0.012). An earlier check with 4000 replicates gave 0.053 at `n = 200` and
0.054 at `n = 1000`. `test_independence_test_size_slow` repeats the check with 2000 replicates.

How it compares with rank correlation tests:

- **Non-monotone dependence.** The score test detects dependence that Kendall's τ and Spearman's
  ρ cannot see: 0.84 vs 0.15 on the x-shape and 0.65 vs 0.07 on the uncorrelated t at `n = 100`.
- **Clayton.** Comparable (0.39 vs 0.47 at `n = 100`; 0.97 vs 0.95 at `n = 300`).
- **Weak Gaussian.** Less powerful (0.21 vs 0.38; 0.45 vs 0.74), as expected for a 6-df test
  against a 1-df test aimed at monotone dependence.

**One-step gain** (`gain`, *quick*, 10 seeds; Gaussian `ρ`). Mean one-step estimate / mean fitted
penalised gain:

- `ρ ≤ 0.4`: 0.97–1.10;
- `ρ = 0.7`: 1.05 at `n = 500` and 1.28 at `n = 5000`.

It tracks weak dependence and overstates strong dependence.

**Not done: vine prescreen.** Skipping edges during vine selection would change the family
selection that PR #22 rewrites, so it is left for after that PR.

## 6. A lower bound on mutual information

**Claim.** For every `θ`, by the Donsker–Varadhan (Gibbs) variational inequality,

    I(U; V) = KL(c ‖ Π) ≥ θ·E_c[φ] − log E_Π[e^{θ·φ}].

The gap is exactly `KL(c ‖ c̃_θ)`, where `c̃_θ = e^{θ·φ}/E_Π e^{θ·φ}` is a proper density. The
features are bounded (clamped), so every term is finite.

**Estimator.** `Bicop.mi_lower_bound()` cross-fits:

1. Fit `θ_{−k}` without fold `k`, using the same controls.
2. Average `θ_{−k}·φ(u_i) − log E_Π e^{θ_{−k}·φ}` over fold `k`.

Given `θ_{−k}`, this is unbiased for a valid bound, so its expectation is at most `I`. The normal
interval uses the fold-wise variances. `mi_lower_bound(data)` scores the fitted `θ̂` on held-out
data instead. The in-sample plug-in (the mean training log-likelihood) is **not** a bound: it
exceeds `I` on Gaussian data (table).

**The grid is not `Π`.** The fit's `A(θ)` uses a 48-point grid on `z ∈ [−6, 6]` that ignores the
kink at the clamp. `mi_lower_bound` therefore computes `log E_Π e^{θ·φ}` with a quadrature that is
exact for the clamped features: Gauss–Legendre in `z` on `[−3.5, 3.5]`, plus point masses
`Φ(−3.5)` at the clamp ends, beyond which every feature is constant. With 160 nodes it agrees with
320 nodes to `1e-13`. The fit's grid misses it by `|A_grid − A_exact|` up to `0.023`
(anti-clusters). There the grid version of the bound is 0.751, against the exact 0.728. A larger
gap could push a grid-based "bound" above `I`.

**Verification.**

*Population* (`mi_population`). For each copula: a large-`n` fit with penalty 0, run through
`refine()` so the certificate shows convergence; then `E_c[φ]`.

Gaussian, with exact `E_c[φ]` by quadrature (`n = 200 000`, 2 seeds):

| ρ | I = −½ log(1 − ρ²) | bound | I − bound |
|---|---|---|---|
| 0.3 | 0.04716 | 0.04706 / 0.04705 | 9.6e-05 / 1.0e-04 |
| 0.7 | 0.33667 | 0.33656 / 0.33655 | 1.1e-04 / 1.3e-04 |
| 0.9 | 0.83037 | 0.83016 / 0.83014 | 2.1e-04 / 2.2e-04 |

Other copulas (*quick*: `n = 50 000`, `E_c[φ]` and `I` from 4·10⁵ draws, 2 seeds averaged; MC se
≈ 0.001):

| copula | I | DV bound | I − bound | A_grid − A_exact |
|---|---|---|---|---|
| Clayton 3 | 0.636 | 0.635 | 0.001 | 6e-04 |
| x-shape | 0.197 | 0.195 | 0.003 | −5e-05 |
| bimodal-diag | 0.450 | 0.432 | 0.019 | 2e-05 |
| anti-clusters | 0.797 | 0.731 | 0.065 | −2.2e-02 |
| three-cluster | 0.288 | 0.234 | 0.054 | 5e-06 |
| scale-mix | 0.273 | 0.264 | 0.009 | 6e-05 |
| unequal-blobs | 0.378 | 0.330 | 0.047 | 1.3e-03 |

The bound holds everywhere. Its gap `I − bound` is the ATOMS8 approximation error
`KL(c ‖ c̃_θ*)`: negligible for Gaussian and Clayton, and 0.05–0.07 nats for the clustered mixtures
that a degree-8 expansion cannot fully resolve.

*Coverage* (`mi_coverage`, *quick*, 50 replicates, 2 folds). The two-sided level is 0.9, so the
lower end is a 95% lower confidence bound.

| copula | n | I | mean estimate | P(lower ≤ I) | mean in-sample plug-in |
|---|---|---|---|---|---|
| Gaussian 0.5 | 500 | 0.1438 | 0.1171 | 0.98 | **0.1463** (> I) |
| Gaussian 0.5 | 5000 | 0.1438 | 0.1389 | 0.98 | **0.1461** (> I) |
| Clayton 3 | 500 | 0.6368 | 0.5848 | 1.00 | 0.6197 |
| Clayton 3 | 5000 | 0.6368 | 0.6281 | 1.00 | 0.6339 |
| x-shape | 500 | 0.1974 | 0.1216 | 1.00 | 0.1795 |
| x-shape | 5000 | 0.1974 | 0.1772 | 1.00 | 0.1887 |
| independence | 500 | 0 | −0.0221 | 1.00 | 0.0097 |
| independence | 5000 | 0 | −0.0048 | 1.00 | 0.0023 |

**Vine level.** For a vine whose simplified structure is correct, the total correlation is the sum
of the edges' conditional mutual informations, so the sum of per-edge bounds lower-bounds it. But
edges in trees ≥ 2 are fitted to pseudo-observations from estimated h-functions, and the
simplifying assumption may fail. A vine-level bound would need cross-fitting of the whole vine, so
it is not implemented.

## References

- Genest, C., Ghoudi, K. and Rivest, L.-P. (1995). A semiparametric estimation procedure of
  dependence parameters in multivariate families of distributions. *Biometrika* 82, 543–552.
- Hoeffding, W. (1951). A combinatorial central limit theorem. *Ann. Math. Statist.* 22, 558–566.
- Takeuchi, K. (1976). Distribution of information statistics and a criterion of model fitting.
  *Suri-Kagaku* 153, 12–18.
- Donsker, M. D. and Varadhan, S. R. S. (1983). Asymptotic evaluation of certain Markov process
  expectations for large time IV. *Comm. Pure Appl. Math.* 36, 183–212.
