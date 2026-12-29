# Next exponential family for pair copulas: ATOMS-HS

**Status:** research proposal. This document does not change the production library.
**Recommended family:** **ATOMS-HS**, a grid minimum-information (uniform-margin) exponential
family on a tensor product of **global Hermite modes and localised spline residuals**, with
double-centred tail atoms, Sinkhorn margin potentials, a strictly convex penalised dual fit, and
closed-form piecewise-bilinear evaluation.

The proposal is deliberately conservative about evidence:

- **Proven here:** convexity and identifiability conditions of the grid dual; exact uniform
  margins of every parameter vector; exact piecewise-polynomial h/cdf/h-inverse formulas; exact
  D4 symmetry when the 1-D basis is parity-adapted; parameter and complexity counts.
- **Literature-backed hypotheses:** localised splines improve accuracy per EDF on multimodal
  copulas (sink4, penalised-spline copulas); Hermite low-order modes make smooth/elliptic
  families cheap (ATOMS8, Hermite-expansion copulas); Sinkhorn-Newton is the right margin solver
  and is locally quadratic (Brauer et al., 2017); split-tail quadrature and margin projection
  matter (vinecopulib PR #821).
- **Speculative / to validate:** the exact default `q=8` dimension, extended tails and
  multi-strength atoms beyond the current ±3.5 clip, matrix-free Newton-CG speedups, and the
  accuracy predictions in Section 7. The toy results in Section 4.2 are single-seed evidence,
  not a production benchmark.

---

## 0. Executive summary

1. **What the two vinecopulib PRs are.** The PRs cited in the task are in
   [`vinecopulib/vinecopulib`](https://github.com/vinecopulib/vinecopulib), not in
   `pyvinecopulib`:
   - [#816](https://github.com/vinecopulib/vinecopulib/pull/816), *“perf(bicop): make tll fits
     several times faster”* (tvatter, Open at the time of writing, base `433c4b1`, head
     `61ac552d0a9495c9b37cd55392970b88b324a53d`).
   - [#821](https://github.com/vinecopulib/vinecopulib/pull/821), *“feat(bicop): add the
     nonparametric family atoms8”* (tvatter, Draft, stacked on #816, head
     `7f804d5adfb944b21fdc4f21db03d02beb63833e`; the `atoms8` commit is
     `c6fd48c9a56e461e48deb94b283c2cabb30465cd`).

   GitHub API queries to `vinecopulib/pyvinecopulib/pulls/816` and `/821` return 404: the
   numbers do not exist in pyvinecopulib. pyvinecopulib consumes vinecopulib as the
   `lib/vinecopulib` submodule, which is how the changes reach Python users (the repository’s
   `benchmarks/results/paper_pr816_comparison.md` builds pyvinecopulib 1.0.1 against the PR #816
   submodule head).

2. **What to take from #816.** The TLL speedups come from replacing pairwise exponentials with
   **tensor/matrix-product contractions**, exploiting the separable Gaussian kernel in whitened
   coordinates and the Hermite-sum form of the local-likelihood influence, making ACE linear
   time, and replacing repeated grid walks by stored cumulative integrals. In particular,
   the closed-form local-likelihood influence is
   `W_B(0) / (n f0) * {1, 1+t, 2+t^2/2}` for constant/linear/quadratic fits; the quadratic form
   is the sum of squared Hermite polynomials up to the local degree. This is the same
   Gram/log-sum-exp/Hessian algebra that makes a tensor exponential family fast.

3. **What to take from #821.** PR #821 packages ATOMS8 as a proper vinecopulib family with
   (i) **uniform-margin rescaling** of the fitted exponential density on an interpolation grid,
   (ii) **split-tail quadrature** (endpoint point masses where the clamped features are constant,
   plus Gauss–Legendre in the bulk), (iii) **EDF that projects out the 16 pure-marginal
   Hermite terms**, (iv) a quadratic penalty without a lower floor, (v) a rectangle likelihood
   for discrete variables, and (vi) a knot correction cancelling leading bilinear interpolation
   bias. It also fixes copies of kernel pair copulas to share an immutable interpolation grid and
   fixes `parameters_to_beta()` for TLL.

4. **Why neither existing family is the end point.**
   - ATOMS8 has a provably unique convex fit and very fast evaluation/fit, but its total-degree-8
     Hermite basis is global and oscillatory. On multimodal Gaussian-mixture copulas it is
     2–5× worse in KL than sink4 at large `n`; its fixed eight atoms are clipped at `±3.5`;
     its 16 pure-marginal terms are nuisance parameters in the copula; and its 48×48 Gauss–
     Legendre grid in `[-6,6]` has a kink at `±3.5` inside the interval (grid `A` can differ from
     the exact split-tail integral by up to 0.023 on anti-clusters).
   - sink4 has exact uniform margins, a very compact bilinear grid state (~0.1–0.2 MB) and
     ~10–30 ns point evaluations, and is much more accurate on multimodal shapes. But it carries
     **152** natural parameters in a dense 152×152 Hessian with a Schur-complement margin solve,
     uses linear-binned counts, has only fixed 12 Demmler–Reinsch spline modes per axis, and its
     Sinkhorn-Newton margin solve is called at every objective evaluation. Its grid/atoms clip at
     3.6/3.5, so it also has zero asymptotic tail dependence.
   - Neither family has a high-order Hermite mode that exactly maps to the Gaussian copula while
     retaining local spline modes. This is exactly what the mixed basis fixes: the Gaussian
     copula is a one-interaction exponential family (`He_1(z_1)He_1(z_2)`) once the margin
     potentials absorb the univariate quadratics; spline residuals only have to pay for
     **departures** from smooth/elliptic structure.

5. **Recommended family and expected gain.** ATOMS-HS with `M=65` (or 61), `q=8` per axis
   (`d=4` Hermite + `r=4` spline residuals), and `A=8` double-centred atoms has only
   **P = 8² + 8 = 72** parameters (versus 152 for sink4 and 52 nominal / 36 effective for
   ATOMS8), exact uniform margins for every parameter vector, a strictly convex penalised dual
   objective, closed-form bilinear h/cdf/h-inverse evaluation, and grid-state memory of
   O(M²) (~0.1 MB). In a pilot toy run (Section 4.2), `q=8` matched sink4’s KL on x-shape and
   improved it at lower EDF on several shapes, beat ATOMS8 and sink4 on three-cluster `n=500`
   and bimodal-diag `n=500`, and was much closer to ATOMS8 on a smooth Gaussian copula than
   sink4. The dense-Hessian dimension drops by 4.5× in entries and 9.4× in cubic solve cost;
   tensor Hessian assembly is cheaper because `q²=64` rather than `144`.

6. **Biggest open risk.** The grid family is still a discretised, linearly binned likelihood
   (like sink4) and still has a finite clip/outer-strip model. Binning bias, tail resolution,
   strong-dependence small-sample shrinkage, and whether 4 spline residuals per axis suffice for
   all odd shapes must be settled by the validation plan in Section 6. The finite clip means
   asymptotic tail dependence is zero; Section 3.4 specifies an optional tail-extended variant
   (ATOMS-X) for that purpose and labels its status honestly.

---

## 1. Synthesis of ATOMS8, sink4, and PR #816/#821

### 1.1 Verified PR #816 changes

PR #816 modifies the existing `tll` (transformation local likelihood) family in
`include/vinecopulib/bicop/implementation/kernel.ipp`, `tll.ipp`,
`tools_interpolation.ipp`, `tools_stats.ipp`, `tools_select.ipp`, plus tests and
`docs/tll/tll_and_interpolation.tex`. Its test-verified, numerically parity-checked changes
are:

| Area | Exact change | Why it matters for ATOMS-HS |
|---|---|---|
| Kernel sums | `fit_local_likelihood()` no longer evaluates two exponentials per observation/node pair. In whitened coordinates the Gaussian kernel splits as `exp(-‖v‖²/2) exp(-‖e‖²/2) exp(v₁e₁) exp(v₂e₂)`; observations are placed in square tiles a few bandwidths wide, and tile means/moments for constant/linear/quadratic fits are small **matrix products** (`E₂ᵀE₁`, three products for linear, six for quadratic), truncated at ten bandwidths (`exp(-50)`). | Tensor products and matrix contractions replace per-point loops. The same idea underlies fast feature-grid/Schur Hessian assembly in the grid exponential family. |
| Quadratic influence | The local-likelihood influence is `W(0)/(n f0) * (1 + mᵀC⁻¹m)`. The 5×5 covariance solve loses digits near singular local covariance; the exact closed form is `1+t` (linear) and `2+t²/2` (quadratic), `t=μᵀS⁻¹μ`, the sum of squared normalised Hermite polynomials up to local degree (`docs/tll/tll_and_interpolation.tex`, Appendix B). Degenerate cases return `+inf` (clamped to 1.3). | EDF must be computed from exact covariance/Hessian identities, not from an explicit inverse of a near-singular local matrix. ATOMS-HS uses the exact profiled Fisher/Schur trace. |
| h-functions and inverses | `InterpolationGrid` already stored cumulative integrals along lines; `hfunc1/2` and inverses now look up conditional integrals instead of walking knots. `cond_quantile` is a closed-form quadratic solve in the active cell (average over the two directions for symmetry). Inverse guides are lazy per direction. | Grid copulas can get exact piecewise-polynomial h and h⁻¹ with O(1) work and no extra h-table build. |
| ACE/maximal correlation | `tools_stats::ace()` computes moving averages by accurate running sums (Knuth two-sum) instead of two FFTs; stops at `n × eps` of its criterion; removes a redundant inner pass; sets transforms/maximal correlation to zero when a smoothed transform is constant. | Only indirectly relevant (bandwidth selection for TLL); it is a good model for robust stopping at rounding scale in custom kernels. |
| Ranking / selection | Precomputed rank grids skip sorting; `Bicop::select()` skips Kendall’s tau and quadrant statistics when the family set cannot use them; negative weights rejected for all family sets. | Keep data access as rank arrays, avoid unnecessary O(n) work in selection, and validate weights once. |
| Grid copy/reuse (via PR #821 commit `4a38b56`) | Kernel copies share an immutable `InterpolationGrid`; `set_parameters()` and `flip()` replace it instead of mutating; `parameters_to_beta()` works on a copy and uses supplied parameters. | Expensive immutable grid/table state should be shared by copies; rotations/flips must replace/transform immutably. |

Measured effect (PR #816 description, x86-64-v3, one thread, median over 8 copulas): TLL pair
fit at `n=500` drops from 4.56/4.80/7.06 ms to 0.36/0.48/0.74 ms (constant/linear/quadratic);
at `n=10⁵` from 1501/1499/1845 ms to 37.6/48.9/82.6 ms; at `n=10⁶` to 455/505/860 ms.
`tll/hfunc1/n=1000` drops 0.0872 → 0.0215 ms; `pairwise_mcor` is linear-time. The repository
comparison (`benchmarks/results/paper_pr816_comparison.md`) independently rebuilt pyvinecopulib
1.0.1 against the PR head and found TLL pair fits 6.6–62.8× faster on the local host with KL
unchanged to `1.1e-13`; at `n=10⁵`, TLL pair fit is ~30 ms versus ATOMS8 ~18 ms, and TLL is
faster at small/medium `n`.

### 1.2 Verified PR #821 changes

PR #821 is a draft family implementation, not a change to ATOMS8’s core estimator only. It adds
`BicopFamily::atoms8` with 52 parameters (44 Hermite products for `1 ≤ j+k ≤ 8` plus eight
Clayton(2)/Gumbel(2) corner atoms) and **is not** in `bicop_families::all` or `nonparametric`
by default, so defaults do not change. Its `docs/atoms8/atoms8.tex` documents:

- **Model and uniform margins.** `p_θ(u) = exp(θᵀs(u) − A(θ))` is not itself a copula density.
  The copula is `c_θ(u) = a(u₁)b(u₂)p_θ(u)`, where `a,b` are the unique positive functions (up
  to a common constant) making both margins uniform. Since `log(c_θ/p_θ)` is additive in
  functions of one argument, its mean is the same under every copula and
  `KL(c‖p_θ) − KL(c‖c_θ) = KL(c_θ‖p_θ) ≥ 0`: rescaling cannot hurt accuracy. Parameters
  `θ_{j0}, θ_{0k}` multiplying functions of one argument only are absorbed and do not affect
  `c_θ`.
- **Quadrature.** Beyond `±3.5` on the normal scale all shapes are constant (clamped), so the
  rule puts one point mass at each clipped end for the tail mass and Gauss–Legendre nodes on
  the analytic interior. The code starts at 32 nodes and refines to 64, then 128, while the
  objective changes by more than `1e-7`. This removes the kink inside the interval that the
  current ATOMS8 48-point rule in `[-6,6]` has.
- **Penalty.** Continuous-data objective
  `A(θ) − θᵀs̄ + ½ θᵀ R θ`, where `R = (6m/n) diag(r)`, `r_{jk}=(j+k)^3`, `r_atom=1`,
  `m = nonparametric_mult`. Unlike the current local ATOMS8 code, no `1e-6` floor is used.
  It is still a fixed-shape penalty, and PR #821 explicitly lists strong dependence in small
  samples (Gaussian 0.99, Clayton 10, Frank 20) as a limitation.
- **EDF / `get_npars()`.** Let `C = Cov_θ(s)`, `F` select the 16 pure-marginal shapes and `G`
  the other shapes; the tangent map is
  `T = Gᵀ − Fᵀ(F C Fᵀ)⁻¹ F C Gᵀ`, and
  `npars = tr{(Tᵀ I T + Tᵀ R T)⁻¹ Tᵀ I T}` with `I=C` for continuous data (observed conditional
  covariance for discrete). The pure-marginal fit is omitted because `c_θ` does not depend on it.
  This is closer to measured optimism than the nominal 52.
- **Discrete data.** An observation of a discrete variable is an interval; the pair likelihood
  is the probability of the rectangle, with Fisher identity
  `∇ℓ(θ) = n⁻¹∑ ω_i E_θ(s | B_i) − E_θ s`; intervals hold margin means at independence via
  `center_shapes()` (convex Newton); steps use the tangent space above and expected information
  `Cov_θ(E_θ(s | B_i))`. Repeated rectangle pairs are cached.
- **Stored grid.** The copula is stored as the TLL `InterpolationGrid`: knots
  `0, Φ(62 equally spaced x∈[-3.5,3.5]), 1`, bilinear in `u`. Knot values are corrected by
  Simpson averages over neighbouring midpoints (`f * (f / f̄)` cancels the `h² f''/12` leading
  bilinear bias, and stays positive), then margins are normalised (`normalize_margins`:
  geometric Sinkhorn passes then symmetric Newton on log scalings).
- **Family plumbing.** Shared grid on copy, `clone()`, `flip()`, `family` registration,
  `nonparametric_mult` scaling, discrete/mixed support, JSON serialization. Also fixes the
  `parameters_to_beta()` bug where a kernel family ignored supplied parameters (e.g. returned
  0.059 instead of 0.690 for a supplied grid).

PR #821’s own benchmark table (one thread, x86-64-v3, 200k fresh test points, mean over 20
samples, 13 copulas × 3 sample sizes) reports ATOMS8 lower KL than TLL in 32/39 cases and lower
KL than original atomvine in 39/39; examples: three-cluster `n=50 000` KL 0.30 vs TLL 1.93 mnat
with 18.6 vs 280 df; Gaussian(0.99) `n=50 000` KL 24.0 vs TLL 90.9 with 3.1 vs 423 df;
Frank(20) `n=50 000` KL 17.5 vs TLL 13.9 (TLL wins). Pair fit times are 1.1–3.1 ms at `n=500`,
8.9–11.1 ms at `n=50 000`; TLL is faster at small/medium `n` and slower at large `n` in that
comparison. The D-vine table shows atoms8 at 21 ms (`d=5,n=1000`) and 1095 ms
(`d=20,n=10 000`) versus TLL 9 ms and 1445 ms respectively. These numbers are cited as the
current benchmark baseline, not reproduced here.

### 1.3 Current ATOMS8 implementation in this repository

- **Model:** `cpp/include/atomvine/pair.hpp`, `cpp/src/pair.cpp`: `DEG=8`, `NH=9`,
  `NQ=48`, `NATOM=8`, `PF=52` = 44 Hermite products `He_j(z_u)He_k(z_v)` with
  `1 ≤ j+k ≤ 8` plus 8 atoms. Normal scores `z=Φ⁻¹(u)` are clamped to `ZCLIP=3.5`; atoms are
  Clayton(2)/Gumbel(2) log-densities in the four reflections, clipped at `Φ(±3.5)` and
  standardized to mean zero/variance one under the grid measure. The model grid is a 48×48
  Gauss–Legendre tensor rule in `z∈[-6,6]` weighted by `φ(z)`; this puts the clamp kink
  `±3.5` inside the interval. `docs/theory.md` notes the model’s own grid `A` differs from the
  exact split-tail `A` by up to `0.023` on anti-clusters.
- **Fit:** one pass computes 52 feature means `mhat`; objective
  `F(θ)=A(θ)−θᵀmhat+∑ r_p θ_p²`, `r_p=1e-6+(λ/n)w_p`, `w_p=(j+k)^3` for Hermite and `1`
  for atoms, `λ=3` default (`penalty=3`). `FitControlsBicop` also exposes `marginal_penalty`
  and `uniform_marginal_targets`. Newton uses a 24×24 subgrid Hessian preconditioner (objective
  and gradient on full 48×48), tensor-structured `model_cov`, float32 feature grid `PhiF`,
  float64 certificate in `fit_info`. `docs/theory.md` proves strict convexity (`H=Cov_θ(φ)+
  2 diag(r) ⪰ 2e-6 I`), uniqueness, per-coordinate sandwich SEs with Genest–Ghoudi–Rivest rank
  correction, exact D4 signed-permutation symmetry, a rank-based score independence test
  (degree ≤4 calibrated), and a cross-fitted Donsker–Varadhan MI lower bound.
- **Evaluation:** h-functions are normalized rows of the fitted density tables on a
  normal-score grid in `[-3.5,3.5]` (conditioning nodes on a tanh grid, running nodes plus
  Gauss–Legendre panels, cubic/quintic interpolation), built lazily per direction and cached in
  buffered aligned memory. The local implementation’s h-functions are **not** a rescaling of
  `p_θ` to exact uniform margins in both coordinates; `pair.hpp` documents that `cdf` has exact
  `u`-margin and `v`-margin only up to the quadrature error of `A`. PR #821’s uniform-margin
  grid is therefore a real correctness improvement to carry forward.
- **Known costs/limits from benchmarks:** optimized pair fit ~0.6–8.4 ms at `n≤10⁵` (median
  2.8× faster than baseline in `core_opt_report.md`), `logpdf` ~54 ns/point, `hfunc` ~25 ns,
  `hinv` ~57 ns, `cdf` ~83 ns; h-table memory 2.4–4.8 MB; first one-direction table build
  ~1.4–1.5 ms. Accuracy on multimodal mixture copulas at `n=10⁵` is substantially worse than
  TLL/sink4 (e.g. anti-clusters KL 0.104 vs TLL 0.062 and sink4-auto 0.020; three-cluster
  0.060 vs 0.0063 vs 0.0114 nats in `odd_shapes_sink4_report.txt`).

### 1.4 sink4 implementation and prototype

- **Model:** `cpp/include/atomvine/sink4.hpp`, `cpp/src/sink4.cpp`, and recovered prototype on
  `origin/research/sink4` (`research/sink4/README.md`, `fp4/`, `cpp/`). Grid `M=61` on
  uniform normal scores `z∈[-3.6,3.6]`, hat masses `m` (outer strips folded into the end
  masses), node probabilities
  `P_ab = exp(α_a + β_b + S_ab)` with
  `S = EᵀΘE + ∑_{k=1}^8 γ_k F_k`, subject to margins `P 1 = m` and `Pᵀ 1 = m`.
  `E` (12×61) is the Demmler–Reinsch eigenbasis of a binomial-bump spline space (32 bumps
  `[1,4,6,4,1]/8` on stride two), orthonormal under `m` with diagonal roughness eigenvalues
  `ρ≈1..25.8`; `F_k` are the eight ATOMS8 atoms standardized on the grid. Parameters:
  12×12 tensor `Θ` + 8 atoms = **152**. Density is the bilinear interpolant of
  `D=P/(mmᵀ)` on the `u=Φ(z)` knots; hence exact uniform margins, closed-form piecewise-quadratic
  h/h⁻¹ and exact bilinear cdf; a density table and cumulative integral tables per direction suffice (the prototype notes
  one `(M+2)²` table per direction is ~32 kB; the C++ state holds density + cumulative tables,
  ~0.1–0.2 MB total).
- **Fit:** penalized Sinkhorn–Newton on the dual with profiled margins, tensor Hessian with
  Schur complement of the `2M` margin potentials (`Fitter::hessian` in `sink4.cpp`); ridge
  `r_{ij}=10⁻⁶+(λ/n)(ρ_i+ρ_j)^q`, atoms `10⁻⁶+λ/n`; trust region on `max|ΔS|≤8`; six
  `(λ,q)` candidates `(3,4),(3,3),(1,3),(3,2),(1,2),(0.3,2)` selected by AIC with a
  deterministic warm-start chain, lagged-Hessian (chord) steps every 5 iterations and exact
  verification within 2 AIC units (`fit_auto`). `fit_auto` on the reproduction prototype selects
  `(0.3,2)` in 65/120 odd-shape fits, `(1,3)` in 34, `(3,4)` in 20, `(3,3)` in 1.
- **Data:** linear binning to integer counts in quarters (`RankBins`), exact for rank grids,
  so fit cost after binning is independent of `n`; the fit sees only an `M×M` count matrix.
- **Measured performance:** optimized C++ fixed fit 4.44 ms (`n=5000` Gaussian mixture), auto
  fit 16.0 ms; three-cluster fixed 8.68 ms, auto 36.0 ms; point eval at 100k rows:
  `logpdf` 1.54 ms (15 ns/point), `hfunc1` 1.15 ms, `hinv1` 3.07 ms, `cdf` 1.28 ms; mixed
  selection `d=8,n=5000` 0.92 s one thread (3.77× optimized from 3.47 s). On odd shapes
  sink4-auto is best/tied at `n=500,2000` and best on 5/6 shapes at `n=10⁴,10⁵`; on the
  standard mixed vine suite it improves on ATOMS8 for mixtures/param-vine by a few to tens of
  mnats but can be slightly worse than ATOMS8 on Gaussian AR(1) at small `n` due to automatic
  selection/shrinkage.
- **Citation correction.** The sink4 headers and README cite “Bedford, Daneshkhah and Wilson
  2016, arXiv:1210.7485”. Verified via litgraph and web fetch, **arXiv:1210.7485 is actually
  Daneshkhah, Parham, Chatrabgoun & Jokar (2012), “Approximation Multivariate Distribution with
  pair copula Using the Orthonormal Polynomial and Legendre Multiwavelets basis functions”**.
  The minimum-information copula foundations are Bedford & Meeuwissen (1997), Bedford & Wilson
  (2013, DOI `10.1007/s10463-013-0422-0`) and Bedford, Daneshkhah & Wilson (2015/2016, Risk
  Analysis, DOI `10.1111/risa.12471`). Both papers are relevant; the citation in the sink4
  comment conflates them.

---

## 2. Literature grounding (litgraph search)

The following are verified through the local litgraph corpora (`copulas-2021-2026`,
`copula-graphical-structure`, `martingale-mot`) and/or direct arXiv/GitHub metadata. They are
grouped by the design decision they support.

### 2.1 Minimum-information / maximum-entropy copulas

- **T. Bedford and K. J. Wilson (2013)**, *On the construction of minimum information bivariate
  copula families*, Annals of the Institute of Statistical Mathematics,
  DOI `10.1007/s10463-013-0422-0`. Given continuous functions `h_i(x,y)` and targets
  `E[h_i]=α_i`, the unique minimum-KL copula has density
  `f(x,y)=d₁(x)d₂(y) exp(∑ λ_i h_i(x,y))`, with uniform margins and `λ` non-linearly tied to
  `α`; its discrete version is the minimum-information checkerboard copula
  `p_ij=A_iB_j exp(∑ θ_k h_{k,ij})`. This is exactly the dual structure of ATOMS-HS, with the
  tensor/Hermite/spline features as the constraints and Sinkhorn potentials as
  `d₁,d₂`.
- **T. Bedford, A. Daneshkhah and K. J. Wilson (2015/2016)**, *Approximate Uncertainty Modeling
  in Risk Analysis with Vine Copulas*, Risk Analysis, DOI `10.1111/risa.12471`. States the
  `A(u,v)=exp(λ₁h₁+…+λ_kh_k)` kernel and the `d^(1)(u)d^(2)(v)A(u,v)` form; motivates vines as
  arbitrary copula approximations and the identifiability caveat that `h_i` must be linearly
  independent.
- **I. Kojadinovic and T. Martini (2025, v2 2026)**, *An iterated I-projection procedure for
  solving the generalized minimum information checkerboard copula problem*, arXiv:2509.02829.
  Proves existence/uniqueness under a natural condition for generalized MIC with additional
  higher-order margin constraints, reduces to a finite checkerboard `I`-projection problem,
  and gives an iterated projection algorithm with convergence guarantees. Supplying an
  alternative to Sinkhorn for the margin-constrained problem and clarifying the role of
  extra margin constraints.
- **I. Sukeda and T. Sei (2023)**, *On the minimum information checkerboard copulas under fixed
  Kendall’s rank correlation*, arXiv:2306.01604. Gives the checkerboard variational form
  `min ∑ p_ij log p_ij` subject to `p_ij≥0`, row/column margins `1/n`, and a moment
  constraint; unique solution `p_ij=A_iB_j exp(θ h_ij)`. Non-linear Kendall τ constraints are
  not convex in general and uniqueness needs small-correlation conditions — a warning not to
  replace linear feature moments by rank constraints inside the convex fit.
- **Y. Chen and T. Sei (2022/2023)**, *A proper scoring rule for minimum information
  copulas*, arXiv:2204.03118, Journal of Multivariate Analysis (2023),
  DOI `10.1016/j.jmva.2023.105271`. Treats minimum-information copulas with normalising
  functions like exponential families; proper scoring rules/log-likelihood are the natural
  selection scores.
- **I. Sukeda and T. Sei (2024)**, *Frank copula is minimum information copula under fixed
  Kendall’s τ*, arXiv:2406.14814. Characterises Frank as the MICK via a hyperbolic Liouville
  equation and proves uniqueness; a useful sanity check for tail/atom behaviour and why a
  one-parameter rank constraint can single out a parametric family.
- **S. Mukhopadhyay (2021/2022)**, *A Maximum Entropy Copula Model for Mixed Data:
  Representation, Estimation, and Applications*, arXiv:2108.09438, Journal of Nonparametric
  Statistics 34(4) (2022), DOI `10.1080/10485252.2022.2117914`. Introduces the **log-bilinear
  exponential copula**
  `cop_θ(u,v)=Z_θ⁻¹ exp(∑_{j,k>0} θ_jk S_j(u;X) S_k(v;Y))` using an LP-Fourier orthonormal
  basis, with `Z_θ = ∬ exp(∑ θ S S) dudv`; explicitly argues for modelling **log copula density**
  to accommodate unbounded corners and to guarantee nonnegativity/integration. This is the same
  exponential-family template as ATOMS8, but with a different 1-D basis (orthonormal
  polynomials/Fourier) and MaxEnt interpretation. Its mixed-data nonparametric estimation and
  consistency (via Barron–Sheu style log-density approximation) support our basis design.
- **MIND (2021)**, *MIND: Inductive Mutual Information Estimation, A Convex Maximum-Entropy
  Copula Approach*, arXiv:2102.13182. Convex maximum-entropy copula estimation on ordinal data;
  reinforces the convex-dual / feature-moment view.
- **A. Daneshkhah, G. A. Parham, O. Chatrabgoun, M. Jokar (2012)**, arXiv:1210.7485. Uses **orthonormal polynomial and Legendre
  multiwavelet** bases to approximate log-density series more accurately/cheaply than ordinary
  polynomials in a minimum-information pair-copula/vine construction. Directly supports a mixed
  orthogonal polynomial + localised wavelet/spline dictionary rather than raw total-degree
  Hermite alone.
- **L. Lin, R. Wang and R. Zhang (2024)**, *The checkerboard copula and dependence
  concepts*, arXiv:2404.15023. Shows the checkerboard copula has maximum Shannon entropy among
  copulas compatible with given regional information and preserves dependence; supports the
  bilinear/checkerboard grid as a principled finite-dimensional copula, not just an
  approximation artefact.

### 2.2 Local likelihood, TLL, penalised splines and B-splines

- **G. Geenens, A. Charpentier and D. Paindaveine (2014)**, *Probit transformation for
  nonparametric kernel estimation of the copula density*, arXiv:1404.4414. Probit/normal-score
  transform removes boundary bias and handles unbounded copula densities; local log-polynomial
  likelihood (`p=1,2`) in transformed coordinates. This is the theoretical basis of TLL.
- **T. Nagler (2016)**, *kdecopula: An R Package for the Kernel Estimation of Bivariate Copula
  Densities*, arXiv:1603.04229. Transformation estimator
  `c(u,v)=f(Φ⁻¹(u),Φ⁻¹(v))/(φ(Φ⁻¹(u))φ(Φ⁻¹(v)))`, local polynomial likelihood and
  `k`-step local likelihood; Gaussian-mixture copulas are the hard test cases used in our
  `odd_shapes.py` (`Mixture I–III`).
- **T. Nagler, C. Schellhase and C. Czado (2017)**, *Nonparametric estimation of simplified vine
  copula models: comparison of methods*, Dependence Modeling, DOI `10.1515/demo-2017-0007`
  / arXiv:1701.00845. Extensive comparison finds no uniformly best nonparametric estimator;
  penalty/bandwidth and basis choice matter. Motivates building a family with both global and
  local modes rather than one global polynomial degree.
- **C. Schellhase and F. Spanhel (2016)**, *Estimating Non-Simplified Vine Copulas Using
  Penalized Splines*, arXiv:1603.01424. Hierarchical B-spline basis with marginal-likelihood
  penalty for conditional copulas; supports hierarchical/local polynomial bases and explicit
  roughness penalties over raw tensor products.
- **X. Dou, D. Lin and D. Richards (2024)**, *EM Estimation of the B-Spline Copula with
  Penalized Pseudo-Likelihood Functions*, arXiv:2402.07569. B-spline copula is a linear
  combination of normalised B-spline basis elements; penalised pseudo-likelihood with SCAD
  penalty; discusses EM stability and tuning. Directly supports local spline copula bases and
  penalty/tuning by predictive criteria.
- **PR #816** (`docs/tll/tll_and_interpolation.tex`) is the operational reference for the
  local-likelihood formulas, closed-form influence `1+t`, `2+t²/2`, interpolation-grid
  normalisation, and h⁻¹ closed forms used in ATOMS-HS evaluation.

### 2.3 Hermite / orthogonal-polynomial expansions

- **K. Shiraya and T. Yamakami (2023)**, *Constructing Copulas Using Corrected Hermite
  Polynomial Expansion for Estimating Cross Foreign Exchange Volatility*, arXiv:2301.10044.
  A finite multivariate Hermite expansion of a joint density can go negative, so it is not a
  copula; they construct a copula by correcting the joint density / using log-density. Key
  lesson: **use the exponential (log-density) form** to guarantee positivity and integrability;
  Hermite modes are best for smooth/elliptic dependence but alone are not locally adaptive.
- **PR #821 / Kiirikki (2026), atomvine white paper** (`paper/main.tex`): ATOMS8 uses 44
  orthonormal Hermite products + 8 tail atoms and shows the convexity/EDF accuracy advantages;
  PR #821 documents the uniform-margin rescaling and the pure-marginal identifiability issue.
- **Gaussian copula exactness.** In normal scores, the Gaussian copula log density is
  `const + [ρ/(1−ρ²)] z₁z₂ + univariate quadratics in z₁,z₂`; univariate additions are
  absorbed by the margin potentials `α,β` in the grid model. Therefore **one interaction
  parameter `He₁(z₁)He₁(z₂)` plus margin potentials represents a Gaussian copula exactly at
  the grid nodes** (and up to the bilinear interpolation error between nodes). This is why the
  mixed basis should start with low-order Hermite modes; pure spline bases spend several
  modes/EDF approximating `z₁z₂`.

### 2.4 Tail dependence, atoms and checkerboard tails

- **M. Choudhury, D. Das and S. Ghosh (2026)**, *Asymptotic Theory of Tail Dependence and
  Bootstrap for Checkerboard Copulas*, arXiv:2601.10252. Gives tail copula estimators from
  checkerboard/bilinear copulas, almost-sure uniform consistency, weak convergence, asymptotic
  normality of tail-dependence coefficients under grid growth conditions `m_n→∞`, `k_n/n→0`;
  proposes multiplier bootstrap. Supports using a grid copula for tail estimation at finite
  thresholds, but also highlights that the grid resolution must grow for asymptotic tail theory.
- **L. S. Schmidt and U. Stadtmüller (2006)**, *Nonparametric estimation of tail dependence*,
  Scandinavian Journal of Statistics 33, 307–335. Defines tail copulae `Λ_L(x,y)` and lower/
  upper tail dependence coefficients `λ_L=Λ_L(1,1)`; standard target for tail validation.
- **E. S. Simpson, J. L. Wadsworth and J. A. Tawn (2021)**, *A geometric investigation into the
  tail dependence of vine copulas*, Journal of Multivariate Analysis 184, 104736,
  DOI `10.1016/j.jmva.2021.104736` / arXiv:2012.09623. Shows how pair-copula tail dependence
  propagates in vines; relevant to mixed-family vine tail edge cases.
- **M. C. Ausín and M. Kalli (2025)**, *Bayesian nonparametric copulas with tail dependence*,
  arXiv:2504.00138. Infinite mixture of products of beta
  densities with stick-breaking tail flexibility; supports explicit tail components rather than
  relying solely on a global polynomial basis.
- **PR #821 atoms**: eight fixed reflected Clayton(2)/Gumbel(2) log-densities; clipped at ±3.5.
  Their strengths are fixed by `θ` coefficients; strengths at the corner are model-dependent
  but the *shape* family is only two parametric families. This motivates our tail dictionary
  extension (Section 3.4) while retaining the proven finite-sample behaviour of the 8 standard
  atoms.

### 2.5 Sinkhorn, grid scaling and convex optimisation

- **C. Brauer, C. Clason, D. A. Lorenz and B. Wirth (2017)**, *A Sinkhorn–Newton method for
  entropic optimal transport*, arXiv:1710.06635. Logarithmic Newton iteration for the
  optimality conditions of entropic OT, local quadratic convergence when the optimal plan is
  bounded away from zero, and a matrix-free CG variant using kernel products. This is the
  algorithm used in sink4 and recommended for ATOMS-HS margin profiling.
- **G. Conforti, A. Durmus and G. Greco (2023)**, *Quantitative contraction rates for
  Sinkhorn’s algorithm: beyond bounded costs and compact marginals*, arXiv:2304.04451; and
  **A. Chiarini, G. Conforti, G. Greco and L. Tamanini (2024)**, *A semiconcavity approach to
  stability of entropic plans and exponential convergence of Sinkhorn’s algorithm*,
  arXiv:2412.09235. Give exponential convergence of Sinkhorn under log-concavity/semiconcavity
  and compact or controlled marginals; the discrete compact grid is the easiest case.
- **S. Eckstein (2023)**, *Hilbert’s projective metric for functions of bounded growth and
  exponential convergence of Sinkhorn’s algorithm*, arXiv:2311.04041. Birkhoff–Hilbert
  contraction for kernels with controlled decay; supports using Sinkhorn/Newton scaling on a
  finite grid.
- **R. Chhaibi, S. Gratton and S. Vaiter (2025)**, *Faster Computation of Entropic Optimal
  Transport via Stable Low Frequency Modes*, arXiv:2506.14780. Spectral warm-start of Sinkhorn
  using low-frequency Hessian modes; promising for warm-starting the margin potentials across
  the penalty path and across Newton steps in ATOMS-HS.
- **G. Mena, A. Nejatbakhsh, E. Varol and J. Niles-Weed (2020)**, *Sinkhorn EM: An
  Expectation-Maximization algorithm based on entropic optimal transport*, arXiv:2006.16548.
  Shows how OT/Sinkhorn responsibilities can be embedded in EM; relevant for discrete/mixed
  missing-data extensions.
- **P. J. Bickel / T. Takeuchi / Genest–Ghoudi–Rivest** (as used in `docs/theory.md` and
  `docs/tll/tll_and_interpolation.tex`): TIC/effective-df optimism
  `tr((H+2R)⁻¹J)` and rank-based pseudo-observation covariance `J = Var ψ` with
  `ψ(U,V)=φ(U,V)+W₁(U)+W₂(V)`. We reuse these for ATOMS-HS EDF/selection and uncertainty.

---

## 3. Candidate families

### 3.1 Common notation

Let `u=(u₁,u₂)∈(0,1)²`, `z=(z₁,z₂)=Φ⁻¹(u)` (clipped to `[-Z,Z]`), `φ(z)` standard normal.
On a grid `z₀<…<z_{M-1}` in `[-Z,Z]`, set `u_a=Φ(z_a)`, padded knots
`u_{-1}=0, u_M=1` and hat functions `h_a(u)` (piecewise linear in `u`, constant beyond outer
nodes). The hat masses are
`m_a = ∫₀¹ h_a(u) du = (w_{a-1}+w_a)/2` with `w_a=u_{a+1}-u_a` (one-sided at ends), so
`∑m_a=1`. The bilinear density on the grid is
`c(u,v)=∑_{a,b} D_ab h_a(u)h_b(v)`; its margins are
`∫₀¹ c(u,v)dv = ∑_a h_a(u)(Dm)_a = 1` iff `Dm=1`, and similarly `Dᵀm=1`. Its h-functions,
inverses and cdf are exact piecewise polynomials (Section 3.2.5).

For any feature matrix `Φ∈R^{M²×P}`, a **grid exponential family with fixed uniform margins**
is
```
D_ab = exp(α_a + β_b + Φ_ab·θ - A),   A = log ∑_{a,b} m_a m_b exp(α_a+β_b+Φ_ab·θ),
```
with margin potentials `α,β∈R^M` chosen so `D m = 1` and `Dᵀ m = 1`. The model is
well-defined for any `θ`; `α,β` exist and are unique modulo the additive gauge
`α→α+c, β→β-c`, because `exp(S)>0` on a finite connected grid (Sinkhorn scaling).

### 3.2 Candidate A (recommended): ATOMS-HS — mixed Hermite–spline grid MIC

#### 3.2.1 Grid and 1-D basis

- **Grid:** `M=65` (prototype fallback `M=61`), nodes uniform in normal score on `[-Z,Z]` with
  `Z=4.5` or `5.0` (recommended extended range; `Z=3.5/3.6` for parity with current families).
  Optional nonuniform nodes (e.g. quantile-spaced inside `[-Z,Z]`) are an experimental variant;
  uniform `z` is simple, symmetric, and keeps cell sizes in `u` small in tails (`du≈φ(z)dz`)
  while keeping `z` resolution uniform where the density features live. For `Z=5`, tail mass
  beyond the grid is `2.9×10⁻⁷`, so the constant outer strip matters only below `u~3×10⁻⁷`.
  Use a direct binary/quantile locate (or a z-space LUT with enough bins) rather than a
  uniform-u LUT with bin width `1/16384` when `Z≥4.5` (the latter cannot resolve outer nodes).
- **1-D mixed basis `{e_i}_{i=1}^q`:** recommended `q=8`, split `d=4` Hermite + `r=4` spline.
  1. **Global Hermite modes:** `h_j(z)=He_j(z)` (`j=1..d`), orthonormalised under the grid
     inner product `<f,g>_m=∑_a m_a f(z_a)g(z_a)` (or under continuous `φ(z)dz` with tail
     masses), so `e_i` has zero `m`-mean and `∑_a m_a e_i(z_a)e_k(z_a)=δ_ik`. Using exact
     orthonormal Hermite `He_j` under `N(0,1)` is nearly identical; re-orthonormalising under
     the actual grid measure avoids tiny `O(h²)` bias and keeps the Gaussian mode exact.
  2. **Localised spline residuals:** build a cubic B-spline (or hat) space on `K=12–16`
     quantile-spaced symmetric interior knots (for a prototype, piecewise-linear hats on 17
     knots were adequate; production should use cubic B-splines for smoother derivatives).
     Orthogonalise its `r` leading roughness modes against `{1,e_1..e_d}` under `<·,·>_m`
     using SVD/QR, and take the `r` largest singular directions (equivalently the lowest
     roughness modes in the quotient space). Order all `q` functions by a 1-D roughness score
     `ρ_i` (e.g. Rayleigh quotient of `∂_z` or `∂_z²` on the normal-score grid); for the
     Hermite block `ρ_j` increases with degree; spline residuals have larger `ρ`.
  - **Parity adaptation for exact D4:** split the spline residual space into even and odd
    subspaces under `z↦−z` and solve the SVD/orthogonalisation separately in each sector.
    Then reflection is exactly `e_i(−z)=s_i e_i(z)` (`s_i=±1`) and swap/reflections act as
    signed permutations on `θ`; atoms are closed under D4 and double-centring commutes with it.
  - `q=8` gives 64 tensor interactions; `q=10` (`d=4,r=6`) gives 100; `d=5` is an option if
    higher smooth parametric modes are needed. The toy in Section 4.2 uses `d=4,r=4`.
- **Double-centred tail atoms:** the eight ATOMS8 atoms `a_k(u,v)` are evaluated on the grid
  (clipped at `±Z` or at the ATOMS8 `±3.5`; with `Z=5` clipping at `±5` is preferable so atom
  shapes reach the extended grid), standardized to unit variance under `m⊗m`, then
  **double-centred**:
  ```
  ψ_k(a,b) ← ψ_k(a,b) − ∑_a' m_a' ψ_k(a',b) − ∑_b' m_b' ψ_k(a,b') + ∑_{a',b'} m_a'm_b' ψ_k(a',b'),
  ```
  and divided by its `m⊗m` norm (unless an atom is identically zero after centring, in which
  case it is excluded). Double-centring removes row/column additive parts that are otherwise
  non-identifiable with `α,β`. Optional `A=16` multi-strength tail dictionary (Clayton/Gumbel
  at e.g. strengths 0.5,2,8 in four corners) is discussed in Section 3.4.

  With `q=8`, `A=8`, the nominal parameter count is `P=q²+A=64+8=72` (vs 152 for sink4 and 52
  nominal/36 effective for ATOMS8).

#### 3.2.2 Density, parametrisation, margins

Write `Θ∈R^{q×q}` with `Θ_ij` the coefficient of `e_i(z₁)e_j(z₂)`, `γ∈R^A`,
`Φ_ab = vec(e(z_a)e(z_b)ᵀ)` concatenated with `(ψ_k(a,b))`. Then
```
η_ab = α_a + β_b + ∑_{i,j=1}^q Θ_ij e_i(z_a)e_j(z_b) + ∑_{k=1}^A γ_k ψ_k(a,b)
D_ab = exp(η_ab − A),   A = log ∑_{a,b} m_a m_b exp(η_ab)
```
and `D m=1`, `Dᵀ m=1` at the solved `α,β`. Every `(Θ,γ,α,β)` yields a valid copula density
with exact uniform margins. The gauge is fixed by `∑_a m_a α_a = ∑_b m_b β_b = 0`
(or by dropping one component of each and adding a small ridge). The `A` in `D=exp(η−A)` is
the log-normaliser; `η` contains `α+β`.

#### 3.2.3 Fitting objective and convexity

Let observations be `(u_i,v_i)`, `i=1..n`, weights `ω_i` (`∑ω_i=n`) mapped to linearly binned
counts `N_ab` (quarter weights, sum `16n`) and `ν=N/n`; alternatively use exact feature moments
`ŝ_θ = n⁻¹∑ω_i Φ(u_i,v_i)` (Section 3.2.6). With `s_ν · θ = ∑_{a,b} ν_ab Φ_ab·θ`, define

```
F(θ, α, β) = log ∑_{a,b} m_a m_b exp(α_a + β_b + Φ_ab·θ)
             − m·α − m·β − s_ν·θ + ½ θᵀ R θ.
```

**Theorem (joint convexity and exact margins).** `F` is convex in `(θ,α,β)` on the affine
gauge slice, because the first term is a log-sum-exp of affine functions of `(θ,α,β)`, the
next three terms are linear, and `R≽0`. The gradient is
```
∂F/∂α_a = m_a (∑_b m_b D_ab − 1),   ∂F/∂β_b = m_b (∑_a m_a D_ab − 1),
∂F/∂θ   = E_P[Φ] − s_ν + R θ,
```
where `D=exp(η−A)` and `P_ab=m_a m_b D_ab`. At any stationary point in `(α,β)`, the two
margin equations hold exactly: `Dm=1`, `Dᵀm=1`, hence `P` has margins `m` and sums to one.
Profiling `(α,β)` by minimizing `F` for fixed `θ` is Sinkhorn scaling; the profile
`F̃(θ)=min_{α,β}F(θ,α,β)` is convex (partial minimization of a jointly convex function), and
`∂F̃/∂θ=E_{P(θ)}[Φ]−s_ν+Rθ`, `∇²F̃=H_prof(θ)+R`, where `H_prof` is the Schur complement of
the joint feature covariance on the margin indicators:
```
H_prof = Cov_P(Φ) − Cov_P(Φ,M) Cov_P(M,M)⁺ Cov_P(M,Φ),
M = [row/column indicator features].
```
This is the exact Fisher information of `θ` after profiling the 2M margin potentials.
Writing objective penalty as `r_code θ²` (sink4 convention) corresponds to `R=2 diag(r_code)`.

**Identifiability and uniqueness.**
- Use feature columns `Φ` that are orthogonal to the additive subspace
  `{r(a)+s(b)}` under `m⊗m`: tensor products `e_i⊗e_j` with zero-mean `e_i` are already
  orthogonal; double-centring makes atoms orthogonal as well. Then no nonzero `θ` produces a
  pure margin change `r(a)+s(b)` that could be absorbed by `α,β`.
- On a finite grid with strictly positive masses, linear independence of the selected `P`
  feature columns after quotienting out the additive subspace is equivalent to the Gram
  matrix of centered features on `m⊗m` having positive smallest eigenvalue. Verify this once
  at basis construction (`λ_min(Φᵀ diag(m⊗m) Φ)>0`, e.g. expected `O(1e-3–1)` after
  orthonormalisation) and reject/reduce a dependent atom. With `R` positive definite (even
  `R=εI`), `F` is strictly convex in identifiable directions; the gauge is pinned; the
  minimiser is unique and admits a KKT/convexity certificate (gradient norm and minimum
  nonzero Hessian eigenvalue), mirroring `docs/theory.md` for ATOMS8.

**Penalty matrix.** In the orthonormal mixed basis choose a diagonal positive-definite matrix
```
R_{(ij),(ij)} = ε + (λ/n) r_ij,   r_ij = (ρ_i + ρ_j)^p,
R_{atom,k}    = ε + (λ/n) w_atom,   w_atom = 1,
```
with `p=4` default (matching sink4’s default on its roughness scale), `ε≈1e-6` floor only for
numerical conditioning (not a tuning floor; PR #821 explicitly dropped its `1e-6` penalty floor
and we agree), and `λ` either a tuned fixed default or selected from a small path
`{(3,4),(3,3),(1,3),(3,2),(1,2),(0.3,2)}` by AIC/BIC using `edf` (sink4 auto) or by
empirical-Bayes/REML from the Laplace evidence `½(log det R − log det(R+H_prof))`. For the
Hermite block one may alternatively use ATOMS8’s `(j+k)^3` weights; because the basis is
orthonormal and parity-adapted, `diag` penalties preserve D4 equivariance and convexity.
Strong-dependence small-sample over-shrinkage is a known ATOMS8 limitation (PR #821): a small
penalty on the `He₁He₁` mode, longer λ paths, or marginal-likelihood selection are the
recommended fixes; this is a key validation item (Section 6).

**EDF and model selection.** With `H_0=H_prof(θ̂)` (Fisher information after margin profiling),
the effective number of parameters is
```
edf = tr{(H_0 + R)⁻¹ H_0} = P_eff − tr{(H_0+R)⁻¹R},
```
where `P_eff` counts the identifiable θ dimensions (72 with `q=8,A=8`). For pseudo-observations
and linear-binned counts, `H_0` is conditional/model information; a rank-corrected TIC
`tr((H_0+R)⁻¹J)` with `J` estimated from the Genest–Ghoudi–Rivest score
`ψ(U,V)=Φ(U,V)+W₁(U)+W₂(V)` (and binned/multiplicity correction) should be compared against
out-of-sample optimism, as in `docs/theory.md` and PR #821. AIC/BIC use `edf` as `k` for
selection against `indep` and parametric families; `independence` is the exact `θ=0,α=β=0`
point.

#### 3.2.4 Quadrature and discrete/mixed data

- **Grid family:** no separate quadrature for fitting—`Φ_ab` on the grid defines the model.
  For continuous Variant B or for estimating exact continuous moments/diagnostics, use the
  split-tail rule of PR #821: endpoint point masses at `±Z` of total weight `Φ(−Z)` each, and
  composite Gauss–Legendre on `[-Z,Z]` split at spline knots (at least on `[-Z,0]` and `[0,Z]`);
  adaptive levels 32→64→128 while the objective changes by `>1e-7`. Because features are
  constant beyond `±Z`, the endpoint masses are exact and the interior integrand is analytic.
- **Observation binning:** linearly bin each observation to its two neighbouring grid nodes in
  each coordinate with quarter weights (exact integer counts as in sink4). For weights `ω_i`
  accumulate fractional counts; for exact rank grids precompute bin indices/weights (`RankBins`
  in sink4) once per `n` so vine selection reuses them.
- **Discrete/mixed:** because the fitted object is a bilinear grid copula, probabilities of
  intervals/rectangles are exact:
  `P((u₁⁻,u₁]×(u₂⁻,u₂]) = ω¹ᵀ D ω²` with nonnegative weight vectors integrating the hat
  functions over each interval (tll/PR821 formulas). For fitting discrete data, PR #821’s
  rectangle likelihood can be combined with the grid dual: replace `s_ν·θ` by the log
  rectangle probability computed from the bilinear grid (or use the latent-continuous
  augmentation of PR #816 for TLL). Note: the rectangle log-likelihood is a difference of
  convex log-partitions and is not globally convex in general; an EM/alternating scheme
  (treat latent uniform positions inside discrete intervals, update counts, fit convex grid
  step) is the recommended stable path. Continuous data remains the primary target.

#### 3.2.5 Closed-form evaluation on the bilinear grid

With `D_ab` stored as a `(M+2)×(M+2)` edge-padded table `Dᵗ` (repeated edge rows/columns),
for `u∈[u_i,u_{i+1}]`, `v∈[u_j,u_{j+1}]` with `s=(u−u_i)/w_i`, `t=(v−u_j)/w_j`:
```
log c(u,v) = log[(1−s)((1−t)D_ij+tD_i,j+1) + s((1−t)D_i+1,j+tD_i+1,j+1)]
```
(floor density at e.g. `1e-300` to avoid log 0).
Along fixed `u` the row is linear in `v`; cumulative trapezoid tables `C_k(i,j)=∫₀^{u_j} c(u_i,v)dv`
satisfy
```
h₁(v|u) = (1−s)[C(i,j)+w_j(d0 t + (d1−d0)t²/2)] + s[same at i+1],
```
clamped to `[0,1]`; `h₂` is the transpose with `Dᵗ, Cᵗ`. Inversion on a cell solves one quadratic
`d0 t + (d1−d0)t²/2 = rhs / w_j` in the cancellation-free form
`t = 2 rhs/(d0 + sqrt(d0² + 2(d1−d0)rhs))` after binary search over the interpolated cumulative
row (PR #816 `cond_quantile`); cells with zero mass return their left endpoint. `cdf` is the
exact double integral of the bilinear density (tll Appendix C / sink4 `State::cdf`), summing
rows first/columns first for symmetry. Build cost: one pass over `M²` per direction; memory
`O(M²)` (few × 10⁴ doubles; ~0.1–0.2 MB at `M=61–65`).

#### 3.2.6 Binned counts versus exact feature moments

Two data interfaces are possible and should be benchmarked:

1. **Linear-binned counts (default for grid speed):** `N_ab` from linear binning; fit cost
   after `O(n)` binning is independent of `n`; exact sink4-compatible data path. Binning bias
   is `O(h_u²)` in smooth cells; `M=65–81` or higher-order binning mitigates it.
2. **Unbinned feature moments:** `s_ν·θ = n⁻¹∑ω_i Φ(u_i,v_i)·θ` evaluated directly on the
   observations (chunked, `O(n(q²+A))`), while `A(θ)` and margins are still computed on the
   grid. This removes linear-binning bias of the sufficient statistics and is closer to
   ATOMS8’s one-pass sufficient-statistic fit; it also makes the fit objective exactly a
   generalized moment-matching/convex dual on the grid model. For `n` large, `O(n q²)` is
   cheap with BLAS (`q=8 → 64` features/point, cheaper than ATOMS8’s 44 Hermite+atom logs and
   far cheaper than TLL kernel sums); GPU batched selection can compute `E1ᵀE2` with batched
   GEMMs. Compare both on bias/variance and pick per API/n; the toy script uses the binned
   path.

#### 3.2.7 Tail handling and size

- **Default atoms:** same eight reflected Clayton(2)/Gumbel(2) log-densities as ATOMS8, but
  evaluated to `±Z` (recommended `Z=4.5–5`) and double-centred. They improve finite-sample
  corner flexibility up to `u~Φ(−Z)` (for `Z=5`, ~3×10⁻⁷) and remain bounded/integrable for
  all θ.
- **Honest tail-dependence caveat:** with any finite `Z`, features are constant for
  `u<Φ(−Z)` or `u>Φ(Z)`; the grid density is finite on the corner cell, so
  `C(t,t)=O(t²) → λ=0` as `t→0`. ATOMS8, PR #821 and sink4 have the same `λ=0` asymptotic
  property because they clip at 3.5/3.6. ATOMS-HS improves practical tails on observed ranges
  (`t≥1/n`) by extending `Z`, using tail-refined grid nodes, and multi-strength atoms; genuine
  asymptotic tail dependence needs Variant C (ATOMS-X, Section 3.4).
- **Optional `A=16` dictionary:** add Clayton/Gumbel atoms at a stronger/weaker strength
  (e.g. 0.5 and 8, or 4) in each corner; all double-centred, same convexity; `P=q²+16=80`.
  This is a cheap literature-backed extrapolation from PR #821’s strong-dependence failures
  (Gaussian .99, Clayton 10, Frank 20), but must be validated for overfitting/conditioning.

### 3.3 Candidate B: ATOMS-C — continuous mixed exponential family with post-Sinkhorn grid

This is the closest continuous analogue of ATOMS8/PR #821 and a simpler stepping stone without
Sinkhorn inside Newton.

- **Model:** `p_θ(u)=exp(θᵀΦ(u)−A(θ))` on the continuous square with `Φ` consisting of:
  (i) tensor interactions `e_i(z₁)e_j(z₂)` from the mixed Hermite+spline basis (`q=8/10`),
  (ii) optional pure-marginal terms `e_i(z₁)`, `e_i(z₂)` (or the full 16+ terms) as nuisance
  matching the margins, and (iii) eight clipped/double-centred atoms. `A(θ)` is computed with
  split-tail adaptive quadrature (PR #821). Fit minimizes the convex objective
  `F(θ)=A(θ)−θᵀmhat+½θᵀRθ` with `mhat=n⁻¹∑Φ(u_i,v_i)`, exactly as in ATOMS8/PR #821.
  Then define the copula `c_θ(u)=a_θ(u₁)b_θ(u₂)p_θ(u)` by Sinkhorn/Newton margin
  normalisation on the stored `InterpolationGrid`; PR #821 proves
  `KL(c‖c_θ) ≤ KL(c‖p_θ)`. Compute EDF by projecting out pure-marginal shapes as PR #821
  does (`T` tangent space), and use `get_npars` accordingly.
- **Pros:** exact continuous likelihood (no binning); data enter only through `mhat` one pass;
  strict convexity identical to ATOMS8; no Sinkhorn during fitting; easier migration from
  current `PairCopula` code; compatible with existing `InterpolationGrid` and knot-bias
  correction.
- **Cons:** `p_θ` is not itself the copula being evaluated; `c_θ` is obtained post hoc and
  fitting `p_θ` is not the same as fitting `c_θ` on finite samples. Our pilot experiment
  (not the committed toy) showed a centered-interactions-only continuous fit can have quite
  distorted `p_θ` margins; adding pure-marginal nuisance terms helped substantially (on
  x-shape `n=500`, KL improved from ~0.062 to ~0.038 versus ATOMS8 0.054, but direct grid
  fit/sink4 reached ~0.020). Data pass scales `O(nP)` vs grid's `O(n+M²P)`; evaluation still
  needs building/normalising a grid once. Natural fit for a backward-compatible upgrade path.

### 3.4 Candidate C: ATOMS-X — tail-extended / multi-strength atom family

Targets the one structural gap shared by ATOMS8, sink4 and ATOMS-C: clipped features imply
zero asymptotic tail dependence and limited extreme-tail shape flexibility.

- **C1: Multi-strength bounded dictionary (safe, convex).** Extend the atom vector to
  `A=16` or `24` by adding reflected Clayton(α_k) and Gumbel(β_k) log-densities at several
  fixed strengths (e.g. Clayton α∈{0.5,2,8}, Gumbel β∈{1.2,2,5}), all evaluated on the core
  grid and clipped at `Z`, standardized/double-centred. Dimension grows by 8–16; stays inside
  ATOMS-HS/C convexity and exact-margin framework. Expected to help strong dependence/tails
  (PR #821 limitations) at modest EDF cost; may be falsified if penalty/overfitting outweighs
  gain.
- **C2: Analytic outer-tail extension (speculative).** Keep the smooth core grid on
  `[u_Z,1−u_Z]` (inside `±Z`), and on the four corner strips `u<u_Z`/`v<u_Z` attach an
  unbounded tail component, e.g. a mixture of corner Clayton/Gumbel densities with mass
  `u_Z²` matched continuously to the boundary values/margins. In an exponential-family
  formulation, include a small number of **unclipped** corner features (e.g. `log u`,
  `log v`, `log(u^{-α}+v^{-α}−1)`-type atoms) whose natural parameter domain
  `Ω={θ:A(θ)<∞}` is an open convex subset of `R^P` (e.g. coefficient bounds ensuring
  integrability near corners); fit in `Ω` with barrier/log-domain safeguards and integrate
  tails by transformed Gauss–Laguerre/panel quadrature. Concretely, a corner feature can be a
  fixed unclipped log-density `φ_k(u,v)` (e.g. the Clayton(α) or Gumbel(β) log-density
  restricted to `u<u_Z` or `v<u_Z`, or a smooth splice of it to the core), with natural
  parameter domain `Ω={θ : ∫∫ exp(θ·φ(u,v)) du dv < ρ < ∞}` (a convex set containing 0);
  `A(θ)=log∫∫exp(θ·φ)` is convex on `Ω`, and `F(θ)=A(θ)−θᵀm̂+½θᵀRθ` is strictly convex on
  `Ω` with barrier/line-search controls keeping iterates inside `Ω`. Integrals use the
  substitution `u=e^{-s}` (uniform `du=e^{-s}ds`) and split panels/Gauss–Laguerre rules, with
  `h` and `h⁻¹` obtained by adaptive tail quadrature instead of bilinear tables. This variant
  could yield `λ>0` genuine tail dependence and model strong-tail copulas, but numerical
  stability, quadrature near singularities and domain constraints are genuine research risks;
  do not put it on the critical path before C1 and ATOMS-HS are validated.
- **C3: Wavelet/orthogonal-polynomial local dictionary (basis variant).** Replace the spline
  residual by **Legendre multiwavelets** or Daubechies/scaling-function residuals orthogonalised
  to the Hermite block, following Daneshkhah et al. (2012, arXiv:1210.7485). Same grid fit and
  convex dual; potentially sharper localisation/less ringing than cubic splines, but support
  boundary handling and conditioning must be compared.

### 3.5 Comparison summary

| | ATOMS8 (current) | sink4 | ATOMS-HS (recommended) | ATOMS-C | ATOMS-X |
|---|---:|---:|---:|---:|---:|
| natural params (nominal) | 52 (36 dep.) | 152 | **72** (`q=8,A=8`) | 72–128 incl. margins | 72–96 |
| basis | total-deg-8 Hermite + 8 clipped atoms | 12×12 Demmler–Reinsch bumps + 8 atoms | **4 Hermite + 4 local spline residuals per axis**, double-centred atoms | same mixed basis + pure marginals | + multi-strength / unbounded corner atoms |
| margins | not structurally exact; grid/table normalised | exact `Dm=Dᵀm=1` | **exact** | post-Sinkhorn rescale (PR821) | exact/rescaled depending form |
| fit convexity | strictly convex | jointly convex dual, profiled margins | **jointly convex; profiled margins; unique with ridge** | strictly convex continuous | convex on open tail domain |
| data pass | one pass, 52 means | O(n) bin → counts | O(n) bin or O(nq²) moments | O(nP) one pass | O(nP) / rectangle |
| fit cost | ~1–6 ms (n≤1e5), independent n approx | 4–36 ms, 152 Hessian/Schur | target ~2–10 ms, 72 Hessian, tensor | ATOMS8-like + grid build | slower/tail quadrature |
| eval | `logpdf` 54ns; h 25ns; hinv 57ns; cdf 83ns; h-tables ~2.4–4.8MB | `logpdf` 15ns; h 11ns; hinv 31ns; cdf 13ns; ~0.1–0.2MB | same bilinear grid as sink4: ~10–30ns; ~0.1–0.2MB | grid as PR821 (larger h tables) | analytic/tail special |
| tail | clipped ±3.5; λ_asymptotic=0 | clipped ±3.5/3.6; λ_asymptotic=0 | clipped ±Z (Z=4.5–5); λ_asymptotic=0; better finite tail | same | attempts λ>0 |
| symmetry | exact D4 | grid reflection/transpose | **exact if parity-adapted** | exact if parity-adapted | depends |
| main risk | global oscillations no local multimodal fit | 152-dim Hessian/Sinkhorn + binning | binning bias, penalty/tail tuning, basis dimension | pθ vs cθ mismatch | convergence/integrability |

---

## 4. Analysis against ATOMS8 and sink4

### 4.1 Accuracy per EDF (literature/benchmark evidence)

- **ATOMS8 vs sink4/TLL on odd shapes.** Published benchmarks in this repo
  (`odd_shapes_report.txt`, `odd_shapes_sink4_report.txt`, `vine_odd_shapes_report.txt`,
  `vine_standard_mixed_report.txt`) show:
  - sink4-auto substantially improves on ATOMS8 on all six Gaussian-mixture odd shapes at
    `n≥2000`: e.g. at `n=10⁵` mean KL over six shapes: sink4-auto 10.1 mnats vs ATOMS8 42.2
    mnats vs TLL-constant 18.1; on three-cluster at `n=10⁵`: sink4-auto 11.4 vs ATOMS8 60.7
    vs TLL-constant 6.9; on bimodal-diag: 2.2 vs 23.4 vs 8.2; on x-shape: 0.9 vs 4.2 vs 2.0.
  - On smooth/parametric data the picture is mixed: standard vine `gauss-ar1 d=5 n=10⁵`:
    ATOMS8 KL 0.6 mnats vs sink4/mixed 0.9 vs TLL 3.0; `gauss-mixture d=5 n=10⁵`: ATOMS8 446
    vs sink4/mixed 438.6 vs TLL 440; `param-vine d=5 n=10⁵`: ATOMS8 116.8 vs sink4/mixed 113.8
    vs TLL 173.9. At `n=1000`, ATOMS8 is better on gauss-ar1 (26.3 vs mixed 34.3), while
    mixed/sink4 is better on gauss-mixture (482.3 vs 501.3) and param-vine (164.5 vs 177.8);
    selection variance is high on parametric vines. Thus neither family dominates at small `n`;
    a good new family must combine ATOMS8-level smooth accuracy with sink4-level multimodal
    accuracy.
  - These benchmarks justify adding localised modes for multimodal accuracy while retaining
    low-order Hermite modes (which already make Gaussian/elliptic shapes cheap).
- **Why double-centering and mixed basis help.** Sink4 spends its first few spline modes
  approximating the low-order polynomial interaction `z₁z₂` and univariate margin shapes; with
  the Hermite block and explicit margin potentials those shapes are exact/cheap. Double-centering
  atoms removes row/column additive components that would otherwise be confounded with `α,β`
  and charged to EDF. PR #821’s EDF projection shows the same principle: pure-marginal shapes
  should not be charged as dependence parameters.

### 4.2 Pilot toy results (single seed; Python toy)

The script `benchmarks/research/next_exponential_family_toy.py` implements ATOMS-HS with
`M=61, Z=3.5`, `q=8` (`d=4` Hermite + `r=4` spline residuals), `A=8` double-centred atoms,
binned counts, six `(λ,p)` AIC candidates (sink4 candidates), and compares with the C++
baselines on the same pseudo-observations. Numbers are KL(true‖fit) in nats on 10,000 held-out
points, single seed (`seed=0`), `n=500` or `2000`; lower KL is better. ATOMS-HS is a slow Python
prototype; timings are not comparable.

| shape | n | ATOMS8 KL / EDF | sink4-auto KL / EDF | ATOMS-HS KL / EDF (P=72) |
|---|---:|---:|---:|---:|
| x-shape | 500 | 0.05386 / 18.20 | 0.02032 / 8.30 | 0.02593 / 7.24 |
| x-shape | 2000 | 0.01685 / 26.33 | 0.01144 / 13.43 | **0.01029 / 10.59** |
| bimodal-diag | 500 | 0.11746 / 13.18 | 0.05391 / 12.66 | **0.04453 / 4.13** |
| three-cluster | 500 | 0.16033 / 14.08 | 0.10075 / 5.36 | **0.07002 / 4.94** |
| three-cluster | 2000 | 0.11354 / 19.95 | **0.02727 / 100.61** | 0.03911 / 21.75 |
| gaussian-0.7 | 500 | 0.01166 / 14.64 | 0.01241 / 5.93 | **0.01021 / 5.37** |
| gaussian-0.7 | 2000 | **0.00405 / 20.39** | 0.00520 / 9.32 | 0.00473 / 7.63 |

Interpretation and honesty:

- With **half** the nominal parameters of sink4 (72 vs 152), ATOMS-HS matches or improves
  sink4 on x-shape (both `n`), bimodal-diag `n=500`, three-cluster `n=500`, and Gaussian-0.7
  (`n=500`, close at `n=2000`), often at lower EDF (e.g. bimodal 4.1 vs 12.7; x-shape n2000
  10.6 vs 13.4).
- On three-cluster `n=2000`, sink4-auto chose a very flexible penalty
  `(λ,q)=(0.3,2)` with EDF 100.6 and achieved lower KL 0.0273; ATOMS-HS at EDF 21.8 achieved
  0.0391. This is the main accuracy caveat: the `q=8` spline residual (4 modes/axis) may be
  too coarse for some 3-cluster shapes at large `n`, or the penalty path needs `q=10` / a
  lower penalty arm. It is a clear falsifiable prediction to test `q=10` and `(0.3,2)`-like
  candidates in C++ (Section 7).
- On smooth Gaussian-0.7 at `n=2000`, ATOMS8 is still slightly better (`0.00405` vs `0.00473`)
  because its continuous likelihood has no binning/grid error and a single `He₁He₁` + margin
  mode; ATOMS-HS should narrow this with exact unbinned feature moments (Section 3.2.6) and
  higher `M`.
- The four residuals per axis and the extreme poor `q=6` (not shown) suggest that at least
  `r≥3–4` local modes per axis are necessary for multimodal shapes; we do not claim `q=8` is
  optimal beyond this toy.

### 4.3 Speed and memory expectations

- **Fit data pass:** binned counts `O(n)` integer-ish work (4 corner updates per observation),
  same as sink4; for exact moments `O(nq²)` = 64–100 multiplies/point (vs 44 Hermite product
  terms + 8 atom log evaluations = 36 logs etc in ATOMS8; comparable/slightly cheaper for
  `q=8`, no logs for polynomial part). Reuse `RankBins` precomputation across vine selection.
- **Fit Newton work:** parameters `P=72` vs 152. Dense Hessian entries `P²=5184` vs 23,104
  (**4.5× smaller**); Cholesky/solve `P³=3.7×10⁵` vs 3.5×10⁶ (**9.4× fewer flops**).
  Tensor Hessian assembly `EE P EEᵀ` uses `q²=64` rows vs 144 (2.25× fewer rows, ~2× fewer
  outer entries); atom blocks 8 vs 8; margin Schur complement `2M×2M` is independent of `q`
  and is the shared cost (`O(M³)` for Cholesky ~2×10⁶ flops at `M=65`). Thus a C++/AVX2
  implementation should cut fixed-penalty fit time from sink4’s ~4–9 ms (n=5000) toward
  ~1.5–4 ms, and auto fits from ~16–36 ms toward ~5–15 ms (hypothesis; validate). At small
  `n<1000`, ATOMS8 (0.6–1.7 ms) may remain faster because its Hessian is only 52² and its
  data pass is simple; ATOMS-HS targets competitive fit/eval at all `n` and much better
  large-`n` accuracy per EDF.
- **Matrix-free option:** the profile Hessian apply can be done without forming `P×P`:
  `H_prof v` via tensor contractions `EE(P ⊙ (Φv))` etc plus margin Schur solve; matrix-free
  Newton-CG with a tensor/block-diagonal preconditioner (PR #816’s matrix-product lesson)
  could reduce per-iteration work from `O(P³)` to `O(P² M + M³)` and scale to `q=10–12` while
  keeping memory `O(M²+P)`. This is an implementation opportunity, not yet a proven win.
- **Evaluation:** bilinear grid state ~`(M+2)²` doubles for density + cumulative (about
  0.1–0.2 MB at M=61–65, 4–8× less than ATOMS8’s 2.4–4.8 MB h-tables); point eval ~10–20 ns
  for logpdf, ~10–15 ns h, ~30 ns hinv, ~15 ns cdf (sink4 measured values), with a single
  shared grid locate for logpdf+h1+h2 in batched vine evaluation (`eval_batch`). No h-table
  build: cumulative table construction is O(M²) (~microseconds–tens of microseconds), versus
  ATOMS8 1.4–1.5 ms one-direction table build. Memory per fitted copula and cache behaviour
  are much better for high-dimensional vines.
- **Large-n scaling:** after binning, fit cost is constant in n, whereas TLL local likelihood
  still has a data pass with atom/kernel logs; exact feature-moment mode scales `O(nq²)` but
  vectorised GEMM is fast. For vine selection with many candidate edges, O(1)-in-n grid fit
  plus shared rank bins is a major advantage, as PR #816 exploits for TLL.

### 4.4 Tail behavior

- **Finite thresholds:** extending grid to `Z=4.5–5` and clipping atoms there (instead of
  3.5/3.6) puts the outermost grid knots at `u≈3×10⁻⁶` or `3×10⁻⁷`, resolving corner
  densities close to sample extremes even at `n=10⁵–10⁶`; multi-strength atoms add corner
  shapes for strong Clayton/Gumbel/t dependence. This should improve strong-dependence
  accuracy relative to ATOMS8/PR #821 (Gaussian .99, Clayton 10, Frank 20), while smooth
  bulk accuracy stays controlled by the Hermite block.
- **Asymptotic tail dependence:** with finite clip every bounded-feature exponential family
  has `λ_L=λ_U=0`. This is a structural limitation, not a bug; report it clearly. ATOMS-X
  (unbounded corner features with natural-parameter domain constraints or glued parametric
  tails) is the only way to get `λ>0`; it trades the unconditional stability/convexity over
  all `R^P` for convexity on an open domain `Ω` and harder h/cdf evaluation. For many vine
  applications finite-range tail fit up to `1/n` may be sufficient; validation should measure
  both finite-threshold tail copula fit and asymptotic tail coefficients.

### 4.5 Edge cases and failure modes

- **Independence:** `θ=0,γ=0,α=β=0` gives `D≡1`, exact independence; atoms double-centred
  vanish in mean; EDF=0; score test at `θ=0` remains a feature-moment quadratic form (can
  reuse permutation moments for Hermite modes; spline/atoms would need permutation moments or
  bootstrap, as PR #821/docs theory note).
- **Near-boundary dependence / near-perfect rank dependence:** narrow diagonal ridge requires
  high `Θ` coefficients and enough grid resolution (`M`, `Z`) and a penalty that does not
  over-shrink low modes; sink4/ATOMS8 both struggle at `ρ=0.99` small n. Use warm-start from
  Gaussian correlation (`He₁He₁` coefficient) and an auto penalty path with small-λ arm;
  consider adaptive grid refinement or `q=10`.
- **Rotations/reflections/transposes:** exact D4 representation via signed permutation of
  parity-adapted mixed basis and atom dictionary; swapping transposes `Θ`, swaps/transposes
  grid and α↔β; fit is equivariant up to solver tolerance, with deterministic ordering (fit
  in sorted pair order like PR #816/#821 if breaking ties). Verify identities to `1e-12` and
  invariance of the grid/scaling.
- **Mixed-family vines:** all families expose `logpdf`, `hfunc1/2`, `hinv1/2`, `cdf`,
  `edf`, `npars`, serialization; AIC/BIC comparison against ATOMS8/indep uses `edf` (not
  nominal P). Mixed-family selection must avoid double-fitting both families when a cheap
  score bound can skip one (open; sink4 design note notes ATOMS8 still ~20% of mixed selection
  time). Include ATOMS-HS in family set only opt-in first (like PR #821 atoms8) to not change
  defaults.
- **Discrete/mixed data:** bilinear grid gives exact rectangle probabilities and h conditioned
  on discrete margins; fitting convexity is lost for raw rectangle likelihood; use EM/latent
  augmentation or PR #821 rectangle-likelihood machinery. Cost for one discrete+continuous
  variable grows with number of distinct pairs (PR #821 limitation); data-dependent grid
  resolution/quantisation needed.
- **Weights/ties/missing:** rank/shear bins with weights; PR #821 warns rank/bandwidth
  behaviour with few/tied observations; bin counts with fractional weights; reject negative/
  nonfinite weights; deterministic tie keys for exact symmetry.
- **Empty cells/underflow:** Sinkhorn log-domain / shift `S−max`; density floor for logpdf;
  empty cell h inverse returns left endpoint; zero tail atom after centering dropped; `A`
  computed with logsumexp double precision; check float32 vs float64 for feature/basis storage
  (keep basis and moments in float64 or verify convergence; ATOMS8 uses float32 features and
  needs `refine()` to fix unpenalised fits).
- **Model-selection bias / EDF mis-calibration:** binned counts and pseudo-observations make
  `edf` a conservative/approximate optimism charge; calibrate via out-of-sample train−test
  gain as in `benchmarks/guarantees.py`; compare AIC/BIC vs held-out selection on
  `odd_shapes`/vine standard suite. Auto penalty can underfit (sink4 three-cluster `n=500`
  EDF 5.36) or overfit (sink4 `n=2000` EDF 100) — tune candidate path.
- **Binning bias:** linear binning ignores within-cell variation; for sharp density ridges
  or narrow clusters smaller than cell size, bias can dominate. Mitigate with exact moments
  interface, smaller cells near bulk (quantile nodes), M=81, or PR #821 knot-correction idea
  (though knot correction is for interpolation of a continuous fitted density, not fit itself).
- **Numerical Sinkhorn stiffness:** extreme sharp `S` makes plain Sinkhorn slow; use
  Sinkhorn-Newton with damping/gauge pin and spectral warm-start (Brauer et al.; Chhaibi et
  al.), trust region on `max|ΔS|`, fallbacks to dual gradient step; check margin residual
  `<1e-12`.

---

## 5. Concrete implementation sketch

### 5.1 Data structures

- `Grid` singleton per `(M,Z)` (immutable, thread-safe): `z[M]`, `u[M]`, padded `ut[M+2]`,
  `w[M+1]`, hat masses `m[M]`, locate helper (binary search in `ut`/z-space LUT, SIMD batch),
  binning indices/weights, cumulative integration table layouts.
- `Basis1D`: `E` (`q×M`) orthonormal mixed basis at grid nodes, `rho[q]` roughness weights,
  `EE` (`q²×M`) products `e_i(a)e_j(a)` (row-major), parity/reflection sign vectors
  `refl_sign[q]`, optional spline knot metadata for continuous evaluation. Built once per
  `(q,d,r,Z,M)` and shared (PR #821 copy-sharing lesson).
- `Atoms`: `F[8][M²]` double-centred standardized atom values, D4 permutation table, clip
  parameter, optional multi-strength table; precompute flat `atoms_flat[8][M²]`.
- `FitState`: `Θ` (`q×q`) or flattened `θ`, `γ[A]`, scaling vectors `a,b` (or `α,β` plus
  `A`), `D[M²]`/padded tables `Dt[2]`, cumulative tables `cum[2]`, `Icum`, `Id` for cdf, fit
  summary (`edf`, `loglik`, `lam,q`, `grad_inf`, iterations, `nobs`), optional Hessian/Fisher
  for Laplace/SE. Immutable shared state for copies; `set_parameters/flip/rotate` replace
  rather than mutate.
- C++ API mirrors `Sink4Copula`/`PairCopula`; Python wrapper `AtomsHSBicop` (experimental first),
  serialization `{family, parameters, scaling or alpha/beta, grid M/Z, fit, ...}`.

### 5.2 Grids, quadrature, feature assembly

1. Build `E` (Hermite Gram + spline residual QR/SVD per parity) and `rho`; verify
   `E diag(m) Eᵀ=I`, zero `m`-mean, rank/identifiability `λ_min`.
2. Build atom table `F` on `u=Φ(z)` (and quadrature nodes if continuous mode); double-centre.
3. Precompute `EE` and optionally `EET` for Hessian; store `Φ_grid` only on demand (M²×P can
   be ~50k doubles for M=65,P=72; fine, or compute tensor contractions without materializing).
4. For continuous Variant B / exact moments / tail diagnostics: split-tail rule with point
   masses at `±Z`, composite Gauss–Legendre panels split at knots, adaptive 32/64/128; cache
   nodes/weights with Grid.
5. Data binning: for each `(u_i,v_i)` compute 2×2 quarter weights to `M×M` integer counts
   (`RankBins` precompute when n fixed); optional exact moments path computes
   `e_i(z_u)e_j(z_v)` and atoms in chunks of 2048 with AVX2/GEMM and accumulators in float64.

### 5.3 Objective, gradients, Hessian, Sinkhorn

- Given `θ, α, β`: compute `T = Eᵀ Θ E` (two small GEMMs `q×M`, `M×q`), add atom term
  `∑γ_k F_k`, add `α` row-broadcast + `β` column-broadcast, `A=logsumexp(m_i m_j exp(η))`,
  `D=exp(η−A)`, `P=m m D`. Return objective `A−m·α−m·β−s·θ+½θᵀRθ`.
- Gradients: `g_α = m ⊙ (Dm−1)`, `g_β = m ⊙ (Dᵀm−1)`, `g_θ = Φᵀ vec_with_m(P) − s + Rθ`
  (note expected features under `P`). For exact moment mode replace `s` by direct sample mean.
- Profile margins: Sinkhorn-Newton per Brauer et al., Section sink4 `sinkhorn_solve`; use warm
  `b` from previous Newton step/penalty candidate; gauge pin mean zero; stop at relative
  margin residual `1e-12`; safeguard nonfinite / line search in dual; fallback damped Sinkhorn.
  Exploit row/column sums with AVX2; M=65 tiny, cost microseconds.
- Hessian: joint feature covariance `Cov_P([Φ,M])`; compute tensor block `Htt` using
  `EE P EEᵀ` with permutation `(i,k,j,l)` and symmetry (sink4 C++ code), atom cross blocks
  using weighted atom tables, margin blocks using `P`; then Schur complement over margin
  blocks (`2M×2M` Cholesky solve with gauge rank-one pin or pseudo-inverse as in sink4).
  Add `R`. For matrix-free Newton-CG, implement `H_prof v` via feature-map products and a
  preconditioner from diagonal/tensor blocks; compare dense vs CG for q=8/10.
- Optimizer: damped Newton/trust-region on `F̃` (or joint Newton on `(θ,α,β)` alternating
  profile updates); line search Armijo on objective; trust radius on `max|ΔS|` (sink4 `8`);
  initialise `θ` from Gaussian correlation (`He₁He₁` coefficient `ρ/(1−ρ²)` with margin
  potentials solved) or previous penalty fit; convergence `max|grad_prof| < 1e-8` and KKT
  certificate; float64 features/Hessian; optional float32 model evaluation only after
  convergence verification.
- EDF/covariance: compute `H_0` exact Schur complement at optimum; `edf=tr((H_0+R)^-1 H_0)`;
  optional TIC/sandwich with rank correction; retain Hessian for spacing/Laplace analog.

### 5.4 Evaluation, kernels, GPU/AVX2

- Build `Dt` padded `(M+2)²` arrays and cumulative trapezoid `cum` once (lazy direction if
  one h-function only, like ATOMS8 optimization); batch `eval_batch` shares grid locate for
  logpdf+h1+h2 (sink4 already does this; extend to AVX2 4-lane with gather or precomputed LUT
  indices/s). Vectorise `logpf`/bilinear interpolation, row cumulative, quadratic solve for
  hinv, cdf accumulation. Use float64 for cumulative/margins; float32 only for output/log
  values if tolerances allow.
- For GPU/vine batch: precompute `E`, `EE`, atom tables, rank-bin indices once per device;
  for a batch of edges (different data counts and same basis/grid) run batched Sinkhorn
  sweeps (`einsum`/matmul), batched logsumexp, batched Newton solves (`torch.linalg.solve`
  on P×P or matrix-free CG), and batched penalty path; memory tiny; reuse existing
  `atomvine.gpu` selection patterns (chunked edge stats, cached basis, CPU/GPU parity tests).
  AVX2 kernels: `EᵀΘE` GEMMs, `EE P EEᵀ` tensor contractions, softmax/logsumexp, Sinkhorn
  row/col sums, atom dot blocks; portable generic fallback with bitwise/tolerance parity.
- Copy/serialization: immutable shared `Grid/Basis`; `flip()`/`rotate()` transform `Θ` by
  signed permutations & transpose and swap/rotate `D`/tables, `α/β`; `clone()` shares state.

### 5.5 Phased delivery

1. **Prototype (Python/NumPy):** extend toy script with `q=10`, exact-moment vs binned,
   `Z=4.5/5`, multi-strength atoms, and validation table on all 9 odd shapes + Gaussian/
   Clayton/Student/strong-dependence; compare KL/EDF Pareto curves.
2. **C++ core:** `AtomsHSBicop` sibling of `Sink4Copula` with basis/grid singleton, dense
   Newton + Sinkhorn-Newton, tensor Hessian, grid eval; parity with Python prototype; tests
   for convexity/margins/h/cdf/D4.
3. **Vine integration:** `BicopFamily::atoms_hs` opt-in, mixed-family selection, serialization,
   discrete/mixed support, selection-path warm starts and matrix-free option; benchmark
   standard suite/odd shapes/vines vs ATOMS8/sink4/TLL PR816.
4. **Tail extension / GPU / advanced penalties:** ATOMS-X C1/C2, GPU batched selection,
   empirical-Bayes penalty, rank-corrected TIC; decide graduation only on acceptance criteria
   below.

---

## 6. Experimental validation plan and acceptance criteria

Use existing benchmarks as the harness:
`benchmarks/odd_shapes.py` (9 Gaussian mixtures, held-out 20k/100k), `benchmarks/suite_v2.py`,
`benchmarks/vine_odd_shapes.py`, `benchmarks/vine_standard.py`, `benchmarks/structure_search.py`,
`benchmarks/guarantees.py`, `benchmarks/sink4_perf.py`, `benchmarks/core_opt.py`, plus
`benchmarks/research/next_exponential_family_toy.py` for the Python prototype.

### 6.1 Correctness/numerical tests (must pass before speed)

- Convexity/KKT: random data/fits, `H_0+R ≻ 0` on gauge slice, gradient certificate and
  duplicate-parameter path; penalised and `λ=0` fits converge/refine.
- Margins: `max|Dm−1|`, `max|Dᵀm−1| ≤ 1e-12` for all fitted/loaded models; cdf/h row integrals
  exactly 1 to rounding; uniform-margin test on grid points including tails.
- h/cdf/hinv: compare against exact quadrature on random and corner points, target max error
  `<2e-6` (matching ATOMS8 table tolerance) and h round trips `<1e-11` in score with density
  weights; inverse flat cells/empty cells.
- Symmetry: feature identities (`e_i` parity, atom swap/reflections, grid invariance) to
  `1e-12`; fit equivariance under swap/reflections/rotations to solver tolerance; exact
  parameter signed-permutation transforms without refit.
- Identifiability/basis: `λ_min` of centered feature Gram, rank checks, no atom collinear;
  independence `θ=0` gives exact `D≡1`, `edf=0`, logpdf=0; weights/ties/missing/one-observation
  edge cases; serialization round trip bit-exact.
- Determinism: thread-count/simd-kernel invariance; seed/tie determinism; float32 vs float64
  convergence checks.

### 6.2 Accuracy/EDF benchmarks

- **Pair level:** 9 odd shapes × `n∈{500,2000,10⁴,10⁵}` × ≥5 seeds, KL on fresh test data;
  compare ATOMS8, ATOMS8-mle, sink4 fixed/auto, TLL PR #816, ATOMS-HS fixed/auto, `q∈{8,10}`,
  binned vs exact moments, `Z∈{3.6,4.5,5}`, atoms `A=8/16`.
  - Acceptance target: ATOMS-HS KL ≤ sink4-auto KL on at least 6/9 odd shapes at `n≥2000`
    and not worse than 1.5× sink4 on any; on standard smooth/parametric suite (gauss-ar1,
    Gaussian .5/.7/.9/.99, t₄, Clayton/Gumbel/Frank) KL within ~20% or better than ATOMS8
    and at lower/equal EDF; no systematic degradation on independence.
  - Report Pareto curves KL vs EDF/mean optimism across λ grid, not just AIC winner; calibrate
    `edf` against `n(ll_train−ll_test)` with control variate (like `guarantees.py`) so selection
    charges honest parameters.
- **Tail study:** Gaussian .9/.99, Clayton 6/10, Gumbel 3/5, Frank 10/20, t₃ (.8/0),
  Khoudraji asymmetric, scale-mix; corner log-density error at thresholds `t=10⁻¹..10⁻⁵`;
  empirical tail-dependence/tail-copula estimates at `k/n` levels; compare Z/atom dictionary
  and ATOMS-X if implemented. Acceptance: improved strong-tail KL/corner error vs ATOMS8/sink4
  without losing bulk KL.
- **Vine level:** fixed/random/Dissmann structures on standard suite and odd-shape D-vines
  (`vine_odd_shapes`, `vine_standard_mixed`), mixed-family selection, held-out KL and
  structure recovery; acceptance: mixed/AIC selection never worse than ATOMS8-only or
  sink4-only on aggregate, mixed selection speed parity or faster than sink4/mixed baseline.

### 6.3 Performance/memory benchmarks

- Fit latency at `n=500,2000,10⁴,10⁵,10⁶`, fixed and auto, single-thread CPU (process CPU
  time) + GPUs; measure data pass, Newton iterations, Hessian/Schur, Sinkhorn sweeps, grid
  build separately.
  - Targets: fixed fit ≤ 2× ATOMS8 at small `n` and ≥2× faster than sink4 at `n≥5000`
    (provisional: ≤2 ms at n=5000?); auto fit ≤3× fixed; `n`-independence after binning;
    memory ≤0.25 MB per fitted copula; grid build ≤100 µs; no h-table build.
- Evaluation: ns/point for logpdf, hfunc1/2, hinv1/2, cdf on 100k rows, single and batch;
  target comparable to sink4 (≤20 ns logpdf/h, ≤40 ns hinv) and 2–5× faster than ATOMS8
  h-tables; vine logpdf/selection benchmarks; thread scaling/determinism.
- GPU: batched selection d=5..20 vs CPU; parity with CPU within documented tolerance.

### 6.4 Tail/dependence and calibration suite

- Score test at independence for mixed/atoms features (Hermite permutation moments available;
  spline/atom use permutation/bootstrap or score covariance empirical), symmetry tests with
  bootstrap, MI lower bound with exact feature quadrature, Laplace/SE calibration, effective
  df optimism; ensure no regressions in guarantees relative to ATOMS8 where shared.

---

## 7. Open questions and falsifiable predictions

### Falsifiable predictions

1. **Dimension/speed:** with `q=8,d=4,A=8` (`P=72`) and `M=65`, the Hessian assembly + factor
   cost will be ≥2× lower than sink4 and fixed-penalty pair fit ≥2× faster on `n≥5000`
   single thread, while auto fit with 6 candidate penalties is ≤15 ms at `n=5000` on
   AVX2 hardware; evaluation stays within 20% of sink4 (~15 ns logpdf).
2. **Accuracy per EDF:** at equal or lower `edf`, ATOMS-HS will beat ATOMS8 on all six
   Gaussian-mixture odd shapes at `n≥2000` and match/beat sink4 on at least 6/9 shapes at
   `n≥2000`, with Gaussian smooth accuracy within ~10–20% of ATOMS8 and EDF ≤ sink4.
3. **Penalty/EDF:** the pure-marginal nuisance removal + mixed basis will reduce nominal
   params 152→72 and observed optimism by ≥30% relative to sink4 at fixed accuracy; AIC/BIC
   selection with `edf` will choose ATOMS-HS over independence at least as reliably as
   ATOMS8 on nonzero dependence, and not inflate false dependence on independent samples.
4. **Strong dependence:** adding `He₁He₁` low penalty and a small-λ arm will reduce small-n
   KL on Gaussian(0.99)/Clayton(10)/Frank(20) relative to ATOMS8-PR821 by ≥20%, at the cost
   of slightly higher EDF; `A=16` multi-strength atoms will improve corner/tail KL at
   `t≤10⁻³` on tapered/strong-tail copulas without hurting bulk KL >5%.
5. **Symmetry/determinism:** parity-adapted basis + double-centred D4 atom dictionary will
   make fitted copulas exactly D4-equivariant without refit (parameter transform ≤1e-10 after
   refinement, grid transform bit/tolerance exact), and thread/SIMD results agree to ≤1e-10.
6. **Basis ablation:** `q=6` (2 spline residuals) will underfit multimodal shapes (as in the
   toy x-shape/bimodal), while `q=10` (6 residuals) will close the three-cluster `n=2000`
   gap to sink4 auto without exceeding ~1.5× sink4 EDF; if not, the `r≥4` hypothesis or
   penalty path is wrong.
7. **Binning:** exact feature moments will reduce smooth-copula KL by ~10–30% relative to
   linear binned counts at `n=500–2000` and cost ≤2× data-pass time at `n≤10⁵`, while binned
   counts remain better at `n=10⁶`/low memory. If exact moments do not help, binning bias is
   not the limiting error.

### Open questions

- **Grid resolution vs n:** should `M`/knots scale with `n` for large-n consistency and tail
  asymptotics (checkerboard tail theory requires `m_n→∞`), or is fixed `M=65` adequate for
  vine selection? What is the binning-bias/variance optimum as a function of n?
- **Tail dependence:** can C2 unclipped corner atoms be made numerically reliable and
  integrable while retaining convexity on a practical domain Ω? How to match them to the core
  grid while keeping exact uniform margins and closed-form h?
- **Penalty/selection:** empirical-Bayes/REML vs AIC path for strong dependence; can a
  score-based cheap bound avoid fitting both families on candidate edges (sink4 design note)?
- **EDF under binning/ranks:** how accurate is `tr((H_0+R)⁻¹H_0)` vs observed optimism for
  binned pseudo-observations, and what rank/bin-multiplicity correction is needed for
  sandwiches/Wald/Laplace in grid families?
- **Discrete/mixed data:** convex/EM fit for rectangle likelihood, cost management for many
  distinct value pairs, exactness of h conditioned on discrete margins.
- **Basis optimality:** cubic B-splines vs Legendre multiwavelets vs data-driven knots; optimal
  Hermite degree `d` and split `(d,r)` for Gaussian/t/Archimedean/multimodal Pareto frontier.
- **GPU/AVX2:** whether matrix-free Newton-CG and batched Sinkhorn-Newton preserve
  convergence/EDF accuracy and give expected 2–5× speedups; float32 vs float64 thresholds.
- **Vine tails:** propagation of finite-range vs asymptotic tail dependence in mixed-family
  vines; whether edge-specific tail dictionary selection is worth serialization complexity.

---

## 8. References

Locations verified through litgraph corpora, arXiv metadata, Crossref/web metadata, or GitHub
on 2026-12-29. PR links and local files are listed separately.

### Exponential-family / minimum-information / maximum-entropy copulas

1. A. Daneshkhah, G. A. Parham, O. Chatrabgoun, M. Jokar (2012). *Approximation Multivariate
   Distribution with pair copula Using the Orthonormal Polynomial and Legendre Multiwavelets
   basis functions.* arXiv:1210.7485.
2. T. Bedford, K. J. Wilson (2013). *On the construction of minimum information bivariate
   copula families.* Annals of the Institute of Statistical Mathematics.
   DOI: `10.1007/s10463-013-0422-0`.
3. T. Bedford, A. Daneshkhah, K. J. Wilson (2015/2016). *Approximate Uncertainty Modeling in
   Risk Analysis with Vine Copulas.* Risk Analysis. DOI: `10.1111/risa.12471`
   (PMC4989465).
4. I. Kojadinovic, T. Martini (2025/2026). *An iterated I-projection procedure for solving the
   generalized minimum information checkerboard copula problem.* arXiv:2509.02829.
5. I. Sukeda, T. Sei (2023). *On the minimum information checkerboard copulas under fixed
   Kendall’s rank correlation.* arXiv:2306.01604.
6. Y. Chen, T. Sei (2022/2023). *A proper scoring rule for minimum information copulas.*
   arXiv:2204.03118; Journal of Multivariate Analysis (2023), DOI `10.1016/j.jmva.2023.105271`.
7. I. Sukeda, T. Sei (2024). *Frank copula is minimum information copula under fixed Kendall’s
   τ.* arXiv:2406.14814.
8. S. Mukhopadhyay (2021/2022). *A Maximum Entropy Copula Model for Mixed Data:
   Representation, Estimation, and Applications.* arXiv:2108.09438; Journal of Nonparametric
   Statistics 34(4) (2022), DOI `10.1080/10485252.2022.2117914`.
9. *MIND: Inductive Mutual Information Estimation, A Convex Maximum-Entropy Copula
   Approach* (2021). arXiv:2102.13182.
10. C. Butucea, J.-F. Delmas, A. Dutfoy (2013). *Maximum entropy copula with given diagonal
    section.* arXiv:1312.5219.
11. L. Lin, R. Wang, R. Zhang (2024). *The checkerboard copula and dependence concepts.*
    arXiv:2404.15023.

### Local likelihood, TLL, splines, orthogonal/Hermite expansions

12. G. Geenens, A. Charpentier, D. Paindaveine (2014). *Probit transformation for
    nonparametric kernel estimation of the copula density.* arXiv:1404.4414.
13. T. Nagler (2016). *kdecopula: An R Package for the Kernel Estimation of Bivariate Copula
    Densities.* arXiv:1603.04229.
14. T. Nagler, C. Schellhase, C. Czado (2017). *Nonparametric estimation of simplified vine
    copula models: comparison of methods.* Dependence Modeling.
    DOI: `10.1515/demo-2017-0007`; arXiv:1701.00845.
15. C. Schellhase, F. Spanhel (2016). *Estimating Non-Simplified Vine Copulas Using Penalized
    Splines.* arXiv:1603.01424.
16. X. Dou, D. Lin, D. Richards (2024). *EM Estimation of the B-Spline Copula with Penalized
    Pseudo-Likelihood Functions.* arXiv:2402.07569.
17. K. Shiraya, T. Yamakami (2023). *Constructing Copulas Using Corrected Hermite Polynomial
    Expansion for Estimating Cross Foreign Exchange Volatility.* arXiv:2301.10044.
18. `docs/theory.md` in this repository: statistical guarantees of ATOMS8 (convexity,
    EDF/TIC, rank-corrected sandwich, exact D4 symmetry, independence score, MI bound).

### Tail dependence / checkerboard tails

19. M. Choudhury, D. Das, S. Ghosh (2026). *Asymptotic Theory of Tail Dependence and
    Bootstrap for Checkerboard Copulas.* arXiv:2601.10252.
20. R. Schmidt, U. Stadtmüller (2006). *Nonparametric estimation of tail dependence.*
    Scandinavian Journal of Statistics 33, 307–335.
21. E. S. Simpson, J. L. Wadsworth, J. A. Tawn (2021). *A geometric investigation into the
    tail dependence of vine copulas.* Journal of Multivariate Analysis 184, 104736.
    DOI: `10.1016/j.jmva.2021.104736`; arXiv:2012.09623.
22. M. C. Ausín, M. Kalli (2025). *Bayesian nonparametric copulas with tail dependence.*
    arXiv:2504.00138.

### Sinkhorn, grid scaling, convex optimisation

23. C. Brauer, C. Clason, D. A. Lorenz, B. Wirth (2017/2018). *A Sinkhorn–Newton method for
    entropic optimal transport.* arXiv:1710.06635.
24. G. Conforti, A. Durmus, G. Greco (2023). *Quantitative contraction rates for Sinkhorn’s
    algorithm: beyond bounded costs and compact marginals.* arXiv:2304.04451.
25. A. Chiarini, G. Conforti, G. Greco, L. Tamanini (2024). *A semiconcavity approach to
    stability of entropic plans and exponential convergence of Sinkhorn’s algorithm.*
    arXiv:2412.09235.
26. S. Eckstein (2023). *Hilbert’s projective metric for functions of bounded growth and
    exponential convergence of Sinkhorn’s algorithm.* arXiv:2311.04041.
27. R. Chhaibi, S. Gratton, S. Vaiter (2025). *Faster Computation of Entropic Optimal
    Transport via Stable Low Frequency Modes.* arXiv:2506.14780.
28. G. Mena, A. Nejatbakhsh, E. Varol, J. Niles-Weed (2020). *Sinkhorn EM: An
    Expectation-Maximization algorithm based on entropic optimal transport.* arXiv:2006.16548.

### Standard statistical references used by the repository theory

29. C. Genest, K. Ghoudi, L.-P. Rivest (1995). *A semiparametric estimation procedure of
    dependence parameters in multivariate families of distributions.* Biometrika 82, 543–552.
30. K. Takeuchi (1976). *Distribution of information statistics and a criterion of model
    fitting.* Suri-Kagaku 153, 12–18.
31. W. Hoeffding (1951). *A combinatorial central limit theorem.* Ann. Math. Statist. 22,
    558–566.
32. M. D. Donsker, S. R. S. Varadhan (1983). *Asymptotic evaluation of certain Markov process
    expectations for large time IV.* Comm. Pure Appl. Math. 36, 183–212.

### Pull requests, prototypes and local benchmark evidence

33. vinecopulib PR #816: *perf(bicop): make tll fits several times faster*, tvatter, base
    `433c4b1ec8bcdb036d9e270299bea2820d60282c`, head
    `61ac552d0a9495c9b37cd55392970b88b324a53d`,
    https://github.com/vinecopulib/vinecopulib/pull/816 (Open on 2026-12-29). Purpose TLL
    speedups, closed-form quadratic influence, ACE linear time, interpolation-grid lookups,
    selection-stat skipping.
34. vinecopulib PR #821: *feat(bicop): add the nonparametric family atoms8*, tvatter, Draft,
    stacked on #816, head `7f804d5adfb944b21fdc4f21db03d02beb63833e`;
    `atoms8` implementation commit `c6fd48c9a56e461e48deb94b283c2cabb30465cd`; grid-sharing
    and `parameters_to_beta` fix commit `4a38b5686a3fe38f8fd216cda0f825230ba8caab`.
    https://github.com/vinecopulib/vinecopulib/pull/821 (Draft on 2026-12-29).
    `vinecopulib/pyvinecopulib` PRs #816/#821 do not exist (API 404); pyvinecopulib uses the
    vinecopulib submodule.
35. Local repository evidence: `docs/theory.md`; `cpp/include/atomvine/pair.hpp`;
    `cpp/src/pair.cpp`; `cpp/src/hfunc.cpp`; `cpp/src/kernels_avx2.cpp`; `cpp/src/sink4.cpp`;
    `cpp/include/atomvine/sink4.hpp`; `src/atomvine/experimental/_sink4.py`;
    `docs/design/core-optimization.md`; `docs/design/sink4-performance.md`;
    `benchmarks/results/core_opt_report.md`; `benchmarks/results/opt_sink4_report.txt`;
    `benchmarks/results/odd_shapes_sink4_report.txt`;
    `benchmarks/results/vine_odd_shapes_report.txt`;
    `benchmarks/results/vine_standard_mixed_report.txt`;
    `benchmarks/results/suite_v2_report.txt`;
    `benchmarks/results/paper_pr816_comparison.md`;
    `benchmarks/results/guarantees/report.md`.
36. Preserved sink4 prototype on `origin/research/sink4`: `research/sink4/README.md`,
    `research/sink4/fp4/grid.py`, `research/sink4/fp4/sink4.py`,
    `research/sink4/cpp/src/*`. Read-only inspection for this proposal.
37. Atomvine white paper source: `paper/main.tex`, *atomvine: Fast Vine Copulas from
    Exponential-Family Pair Copulas with Tail Atoms*, Konsta Kiirikki (2026).
38. Toy/prototype script: `benchmarks/research/next_exponential_family_toy.py` (ATOMS-HS
    NumPy prototype and single-seed comparison reported in Section 4.2).
