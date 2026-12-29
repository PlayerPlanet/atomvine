# ATOMS-HS pair copula: implementation and pair-level benchmark

**Status:** experimental pair-copula research preview (not integrated into vine selection;
no release-graduation claim). This note documents the first real C++/Python implementation of
the ATOMS-HS family proposed in `docs/research/next-exponential-family.md`, its tests and an
honest pair-level comparison against ATOMS8 and sink4.

## 1. What was implemented

- **C++ core:** `cpp/include/atomvine/atomshs.hpp`, `cpp/src/atomshs.cpp`, dependency-free
  FP64, runtime-sized `Config` with per-config cached immutable grid/basis/atom state.
- **Grid and basis:**
  - `M` normal-score nodes on `[-Z, Z]` (default `M=65`, `Z=4.5`), symmetric `u = Phi(z)`
    nodes, hat masses `m` with the outer strips folded into the end masses, exact symmetry
    enforced for nodes/masses.
  - `q=8` 1-D modes per axis: `d_herm=4` Hermite modes, orthonormalised under the grid mass
    inner product, plus `r = q - d_herm = 4` low-roughness residual modes of a clamped cubic
    B-spline space on `n_knots=17` symmetric z-breakpoints. The B-spline space is
    orthogonalised against the constant and Hermite modes **separately in the even and odd
    parity sectors**; the residual quotient is diagonalised with the grid-mass-weighted
    first-derivative energy, the lowest-roughness `r` modes are selected, and all `q` modes
    are ordered by roughness with a deterministic sign convention (`e_i(Z) > 0`). Reflection
    obeys `e_i(-z) = s_i e_i(z)` exactly to rounding and the basis is orthonormal to ~1e-13.
  - Tail atoms: reflected Clayton/Gumbel log-densities evaluated on the grid, standardised
    and double-centred under `m (x) m`, normalised to unit norm, with collinear atoms
    dropped and a D4 closure check (`psi_k(h(u)) = sign * psi_dest(u)`). Default `atoms=8`
    reproduces the ATOMS8/sink4 ordering (Clayton(2) four corners, Gumbel(2) four corners);
    `atoms=16` adds stronger Clayton(8)/Gumbel(5) and `atoms=24` also adds weaker
    Clayton(0.5)/Gumbel(1.2); `atoms=0` disables atoms.
  - Nominal parameters: `P = q^2 + A` = **72** by default.
- **Statistical model and fit:**
  - Node density `D_ab = exp(alpha_a + beta_b + Theta . (e_i(z_a)e_j(z_b)) +
    gamma . psi(a,b) - A)`, with Sinkhorn potentials `alpha, beta` profiled by the
    Sinkhorn-Newton solver (same algorithm as sink4, runtime `M`) so margins are exact
    (`D m = 1`, `D^T m = 1`, relative margin error typically `~1e-13–1e-15`).
  - Convex dual objective in the sink4 sign convention, linear-binned quarter counts
    (`O(n)` data pass, rank transform to `(rank+1)/(n+1)` by default as in sink4), data
    moments `Theta` tensor and atom dot products, and a diagonal ridge
    `eps + (lam/n) (rho_i + rho_j)^power` for tensor coefficients and `eps + lam/n` for
    atoms (`eps = 1e-6`).
  - Dense Newton with the exact profiled Hessian: tensor block `EE P EE^T`, atom cross/atom
    blocks, and the `2M x 2M` margin Schur complement. Trust region on `max |dS|` is 300
    (not sink4's 8) because the extended `Z=4.5` orthonormal basis is large in the
    tiny-mass tails; with 8 the tail spikes throttle bulk Newton steps. Line search is
    Armijo; convergence tolerance `max |grad| < 1e-8`.
  - `auto=True` evaluates the six sink4 `(lam, power)` candidates
    `{(3,4),(3,3),(1,3),(3,2),(1,2),(0.3,2)}` with the exact fixed-penalty path and picks
    the largest `n * mean_loglik - 2 * edf`. Effective df is computed from the exact
    profiled Hessian as `edf = tr((H_0 + 2 diag(r))^{-1} H_0)`; fit diagnostics expose the
    gradient, objective, margins, iteration/Sinkhorn counts and binned fit log-likelihood.
  - `fit_counts` and `rank=False` exist in C++ for the sink4-compatible binned path.
- **Evaluation:** bilinear interpolant of `D = P/(m m^T)` on the uniform-scale grid; exact
  closed-form piecewise-polynomial `pdf/logpdf`, `cdf`, `hfunc1/2`, `hinv1/2`, one-pass
  `eval_batch` sharing grid lookups, and `loglik_ranks`. Grid location uses a 16384-bin
  bulk LUT with an exact binary-search fallback in the packed tails.
- **Symmetry/copy/serialization:** immutable shared `Basis`/`State` like sink4; exact D4
  parameter transforms (`reflected("u1"/"u2")`, `transposed()`, `rotated(90/180/270)`)
  by parity signs and atom permutations without refitting; `parameters`, `scaling_a/b`,
  `from_parameters`, `from_scaling`, `margin_error`, `is_independence`, `config`, basis/grid
  diagnostics; JSON `to_dict`/`from_dict` stores basis config, parameters, scaling vectors
  (bit-exact restoration) and fit summary.
- **Python API:** `atomvine.experimental.AtomsHSBicop` and `FitControlsAtomsHS` in
  `src/atomvine/experimental/_atoms_hs.py`, exported from `atomvine.experimental` (emits the
  existing `ExperimentalWarning` once per process). It mirrors the sink4 wrapper API:
  `from_data`/`fit`, `pdf`, `logpdf`, `cdf`, `hfunc1/2`, `hinv1/2`, `eval_batch`, `loglik`,
  `aic`, `bic`, `simulate`/`sample`, `rotated`/`reflected`/`transposed`, `to_dict`/`from_dict`,
  `fit_diagnostics`, plus properties `basis_config`, `M/Z/q/d_herm/r/n_knots/atoms`,
  `theta`, `gamma`, `edf`, `npars`, `penalty`, `objective`, `grad_inf`, `sinkhorn_sweeps`,
  `fit_loglik`, `margin_error`, `is_independence`, and basis/grid diagnostics.
  `FitControlsAtomsHS` fields: `auto`, `lam`, `power`, `M`, `Z`, `q`, `d_herm`, `r`
  (optional; must equal `q - d_herm`), `n_knots`, `atoms`, `num_threads` (reserved;
  deterministic calling-thread fits/evaluation).
- **C++ bindings:** `AtomsHSConfig`, `AtomsHSFitSettings`, `AtomsHSCopula` in
  `src/atomvine/_core.cpp` (fit, fit_counts, from_parameters, from_scaling, evaluators,
  eval_batch, transforms, metadata/diagnostics).

## 2. Defaults and deviations from the proposal

| item | implemented default |
|---|---|
| grid | `M=65`, `Z=4.5` (extended-tail recommendation); `Z=3.5`, `M=61` reproducible via controls |
| 1-D basis | `q=8`, `d_herm=4`, `r=4`; clamped cubic B-splines on 17 uniform-in-z symmetric breakpoints |
| atoms | `A=8` double-centred Clayton(2)/Gumbel(2) in four corners |
| penalty path | sink4 six `(lam, power)` candidates, `eps=1e-6`, `power=4` default fixed |
| trust region | `max |dS| <= 300` (sink4 uses 8; see tail-basis note above) |
| evaluation | `LUT_N=16384` bulk locate + binary tail fallback; no AVX2-specific kernel |

Deviations from the proposal worth noting: the spline breakpoints are uniform in normal score
(symmetric) rather than quantile-spaced; `atoms=16/24` use the per-family strength dictionary
above (proposal's C1 example); the auto path fits all six candidates exactly from zero (no
shrinkage/chord warm-start yet); there is no discrete/mixed rectangle likelihood, exact
unbinned feature-moment fit, vine integration, GPU path or tail-extension ATOMS-X.

## 3. Correctness tests

`tests/test_atoms_hs.py` has 69 focused tests (all pass in ~1.2 s; the existing sink4 suite
also passes unchanged):

- basis parity/orthonormality/zero-mean/top-sign, all configurable `M/Z/q/d_herm/n_knots/atoms`
  cases, exact output parity for the default basis;
- exact uniform margins, boundary values, independence (`theta=0`: `pdf=1`, `cdf=u*v`,
  `hfunc1=v`, `hfunc2=u`, `hinv=p`), `eval_batch` consistency;
- `hfunc1/2`, `cdf` against `scipy.integrate.quad` on random/corner points (observed errors
  `~1e-16` in the tested points; test tolerance `1e-8`), `hinv1/2` round trips, monotonicity
  for fixed conditioning values;
- fit convergence certificate (`grad_inf < 1e-6`, `margin_error < 1e-9`, `edf`, objective,
  AIC/BIC identity), penalty reduces EDF/norm, auto picks the exact fixed winner, deterministic
  `num_threads` and generic/AVX2 agreement;
- Gaussian accuracy/EDF sanity, x-shape held-out KL sanity, independent-data low complexity,
  Latin-hypercube uniform-margin fit;
- exact D4 parameter transforms and evaluation identities, fit equivariance under reflection/
  swap, serialization bit-for-bit round trip, tampered/missing scaling fallback, malformed
  input/control validation, parameter/copy semantics, reproducible simulation.

The C++ `fit_counts` path and the Python `fit` path agree to `1e-12` on the same binned
counts.

## 4. Pair-level benchmark

Protocol: fresh 10,000-row held-out samples per shape/seed; 3 seeds (`0,1,2`), training sizes
`n = 500, 2000, 10000`; six core Gaussian-mixture odd shapes from `benchmarks/odd_shapes.py`
plus 10 smooth/parametric shapes (Gaussian `rho = .5/.7/.9/.99`, Student-t `df=4, rho=.7`,
Clayton 3/10, Gumbel 3, Frank 5/20; the strong-dependence cases include Gaussian .99,
Clayton 10 and Frank 20). Methods: default ATOMS8, `sink4-auto`, `atoms_hs-auto`,
`atoms_hs-fixed` (`lam=3,power=4`). Metric is held-out `KL(true || fit)` in nats; timings are
wall-clock on a shared i5-12600K host (start load average 13.9) and are **approximate/noisy**.
Full per-shape numbers are in `benchmarks/results/atoms_hs_pair_report.md` and raw rows in
`benchmarks/results/atoms_hs_pair.jsonl`.

### 4.1 Accuracy and EDF

Mean held-out KL by `n`, averaged over all 16 shapes (lower is better):

| n | atoms8 | sink4-auto | atoms_hs-auto | atoms_hs-fixed |
|---:|---:|---:|---:|---:|
| 500 | 0.10629 | 0.05040 | 0.05360 | 0.07205 |
| 2000 | 0.06549 | 0.02133 | 0.03018 | 0.04394 |
| 10000 | 0.04180 | 0.01181 | 0.01899 | 0.02899 |

Overall (all shapes/n/seeds; 144 fits per method):

| method | mean KL | median KL | median EDF | median fit ms | median fit ms (n>=2000) |
|---|---:|---:|---:|---:|---:|
| atoms8 | 0.07119 | 0.02994 | 18.41 | 1.68 | 1.99 |
| sink4-auto | 0.02785 | 0.01499 | 20.38 | 23.02 | 23.39 |
| atoms_hs-auto | 0.03426 | 0.01472 | 13.70 | 80.38 | 84.31 |
| atoms_hs-fixed | 0.04832 | 0.01831 | 8.06 | 5.51 | 7.12 |

Odd shapes at `n=10000` (KL / median EDF across seeds):

| shape | atoms8 KL (EDF) | sink4-auto KL (EDF) | atoms_hs-auto KL (EDF) | atoms_hs-fixed KL (EDF) |
|---|---:|---:|---:|---:|
| x-shape | 0.00860 (35.7) | 0.00600 (23.8) | **0.00553 (28.7)** | 0.00553 (28.7) |
| bimodal-diag | 0.04021 (26.9) | **0.00884 (110.8)** | 0.01106 (35.8) | 0.01726 (13.4) |
| anti-clusters | 0.16784 (22.0) | **0.02894 (89.8)** | 0.05679 (51.5) | 0.12175 (6.6) |
| three-cluster | 0.07903 (29.6) | **0.01539 (116.2)** | 0.03095 (60.7) | 0.04204 (14.4) |
| scale-mix | 0.01998 (31.9) | **0.00630 (58.9)** | 0.00855 (49.6) | 0.02007 (20.3) |
| unequal-blobs | 0.06875 (31.1) | **0.02863 (123.1)** | 0.04524 (64.2) | 0.06165 (17.1) |

Strong/parametric shapes at `n=10000` (KL):

| shape | atoms8 | sink4-auto | atoms_hs-auto | atoms_hs-fixed |
|---|---:|---:|---:|---:|
| gaussian-0.5 | **0.00044** | 0.00058 | 0.00056 | 0.00056 |
| gaussian-0.7 | **0.00141** | 0.00209 | 0.00210 | 0.00210 |
| gaussian-0.9 | 0.00451 | **0.00340** | 0.00479 | 0.00485 |
| gaussian-0.99 (strong) | 0.12087 | **0.03558** | 0.05791 | 0.07893 |
| t4-0.7 | 0.00139 | **0.00134** | 0.00182 | 0.00182 |
| clayton-3 | 0.00210 | **0.00169** | 0.00229 | 0.00229 |
| clayton-10 (strong) | 0.09030 | **0.03439** | 0.05349 | 0.07187 |
| gumbel-3 | **0.00209** | 0.00275 | 0.00332 | 0.00332 |
| frank-5 | 0.00156 | 0.00177 | **0.00140** | 0.00140 |
| frank-20 (strong) | 0.05975 | **0.01123** | 0.01813 | 0.02835 |

Honest interpretation:

- **ATOMS-HS is a large gain over ATOMS8** on the multimodal odd shapes at moderate/large
  `n` (odd-shape mean KL 0.0464 vs 0.1024; wins 21/32 shape-n pairs at `n>=2000` overall)
  and uses fewer effective parameters (median EDF 13.7 vs 20.4 for sink4 and 18.4 for
  ATOMS8). On smooth Gaussian shapes it is close to ATOMS8 at small `rho`.
- **It still loses to sink4-auto on overall accuracy** (mean KL 0.0343 vs 0.0279; 8/32
  wins at `n>=2000`; only 2/12 odd-shape comparisons at `n>=2000`). The largest gaps are
  anti-clusters, three-cluster/bimodal at large `n`, and strong-dependence small-`n`
  (Gaussian .99, Clayton 10, Frank 20), where `q=8` (4 spline residuals/axis) and the
  six-candidate path underfit relative to sink4's 12-mode spline basis. ATOMS-HS-auto does
  beat sink4-auto on `frank-20 n=500`, `three-cluster n=500`, `bimodal-diag n=500`,
  `x-shape n>=2000`, and several Gaussian-0.5/0.7/0.9 cases.
- `atoms_hs-fixed` (`lam=3,power=4`) uses fewest EDF (median 8.1) and is fastest among
  ATOMS-HS, but underfits clusters/strong dependence; auto selected `(3,4)` for 80/144
  fits and the more flexible arms for the rest.

### 4.2 Timing and memory

Representative fitted `gaussian-0.7` pair, 100k uniform rows, ns/point (min of 3 reps;
shared host noisy):

| method | logpdf | hfunc1 | hfunc2 | hinv1 | hinv2 | cdf |
|---|---:|---:|---:|---:|---:|---:|
| atoms8 | 55.0 | 25.4 | 26.0 | 61.4 | 63.3 | 98.1 |
| sink4-auto | 17.0 | 12.0 | 12.2 | 53.1 | 35.5 | 24.3 |
| atoms_hs-auto | 20.3 | 14.9 | 16.0 | 37.4 | 36.7 | 16.9 |
| atoms_hs-fixed | 20.4 | 15.1 | 15.0 | 37.4 | 58.0 | 31.0 |

The two ATOMS-HS rows share the same evaluation code; the `hinv2`/`cdf` differences are
load noise. Approximate marginal memory per retained fitted copula (fresh child process,
RSS delta / k; includes Python wrapper + C++ state; shared per-config basis cache is amortised
across the k copies and not fully attributed):

| method | fit_state KiB | eval_ready KiB |
|---|---:|---:|
| atoms8 | 45.1 | 2410.3 |
| sink4-auto | 213.1 | 208.3 |
| atoms_hs-auto | 241.4 | 241.3 |
| atoms_hs-fixed | 240.2 | 236.5 |

Observations:

- **Fit:** fixed-penalty ATOMS-HS is fast (median 5.5 ms overall, 7 ms at `n>=2000`; binned
  counts make it `n`-independent after the O(n) data pass), comparable to/faster than sink4
  fixed and ~3–4× slower than ATOMS8. **Auto** is the main weakness: median ~80 ms
  (≈3.5× sink4-auto) because it runs all six exact Newton fits from zero; no warm-start/
  chord screening. (A lower-load quick run of the same code measured ~45 ms auto on 1500-row
  clusters.)
- **Evaluation:** after adding the 16384-bin bulk LUT, ATOMS-HS is within ~1.3–1.6× of
  sink4 for `logpdf`/`hfunc`/`cdf` (~20/15/17–30 ns vs ~17/12/24 ns) and comparable to or
  faster than ATOMS8 tables; `hinv` is ~37–58 ns (closed-form quadratic + binary search in
  the cumulative row) versus ~35–53 ns for sink4. No AVX2-specific kernels or SIMD batch
  path were added beyond the existing generic `Kernels` dot/GEMM/exp helpers.
- **Memory:** ATOMS-HS state is ~240 KiB/copula (a `P=72` dense state plus `(M+2)^2` padded
  density and cumulative tables), similar to sink4 (~210 KiB) and far below ATOMS8 once its
  lazy h-tables are built (~2.4 MiB); ATOMS8 before table build is only ~45 KiB.

## 5. Known limitations / failures

- Pair copula only: **no vine integration**, mixed-family selection, `FitControlsVinecop`
  family plumbing, serialization inside `Vinecop`, GPU/torch, or AVX2-specific kernels.
- No discrete/mixed rectangle likelihood, observation weights, exact unbinned feature-moment
  fit, Laplace/SE/sandwich covariance, score tests, or ATOMS-X tail extension; finite `Z`
  means asymptotic tail dependence is exactly zero.
- Strong-dependence small-`n` and anti-cluster/three-cluster accuracy at large `n` remain
  behind sink4-auto; `q=8` may be too coarse for some shapes (q=10, M/Z and atom-count
  configurations are implemented but not benchmarked here). `atoms=16/24` dictionaries are
  untuned.
- Auto penalty cost is ~3× sink4 auto; the six candidates are independent exact fits.
- Extended `Z=4.5` orthonormal basis modes have large amplitudes in the low-mass tails, which
  forced the trust region change; conditioning of high-`Z` fits deserves monitoring.
- Linear-binned counts introduce binning bias (visible on smooth Gaussian shapes where
  continuous ATOMS8 is slightly better at `n=10000`); no knot correction is applied.
- `num_threads` is accepted but ignored (fits/evaluation run deterministically on the calling
  thread); generic/AVX2 fits agree to test tolerance (~1e-7), not claimed bitwise across
  kernels.

## 6. Recommended next steps

1. Optimize `fit_auto`: warm-started chain + lagged-Hessian/chord screening and exact
   verification of the winner (as sink4 does), and/or matrix-free Newton-CG for `q=10–12`, to
   bring auto fit near sink4-auto latency.
2. Run the q/Z/atom/M ablation on the full odd-shape suite (`--methods atoms_hs-q10,
   atoms_hs-Z5, atoms_hs-atoms16` are already wired into `benchmarks/atoms_hs_pair.py`) and
   tune the penalty path/spline knot placement (quantile-spaced breakpoints, tail-refined grid)
   for anti-clusters and strong dependence.
3. Add exact unbinned feature moments / higher-order binning and compare binning bias on
   smooth parametric shapes.
4. Consider AVX2 4-lane evaluation and precomputed row-inverse guides for `hinv` to close the
   remaining gap to sink4; then integrate as opt-in `BicopFamily::atoms_hs` in mixed vine
   selection (`RankBins` already has a C++ API shape to reuse) with C++ smoke tests.
5. If vine/tail use is targeted, implement the bounded ATOMS-X/ATOMS-C variants or discrete
   rectangle EM fit separately; they are outside this pair-copula scope.

## 7. Reproduce

```bash
source /tmp/boats/bf8dc1e4c/tmp/opencode/venv/bin/activate
cd /tmp/boats/bf8dc1e4c/work
uv pip install -e '.[test]'

# focused ATOMS-HS tests (69 tests)
python -m pytest tests/test_atoms_hs.py -q

# existing sink4 regression tests (unchanged behavior)
python -m pytest tests/test_sink4.py tests/test_vinecop_sink4.py -q

# pair benchmark (about a few minutes on a shared host); results + markdown report
python benchmarks/atoms_hs_pair.py \
    --out benchmarks/results/atoms_hs_pair.jsonl
python benchmarks/atoms_hs_pair.py \
    --report benchmarks/results/atoms_hs_pair.jsonl \
    --report-out benchmarks/results/atoms_hs_pair_report.md

# optional ablations
python benchmarks/atoms_hs_pair.py --methods atoms8,sink4-auto,atoms_hs-auto,atoms_hs-q10,atoms_hs-Z5,atoms_hs-atoms16 --out benchmarks/results/atoms_hs_pair_ablation.jsonl
```

Files added/changed: `cpp/include/atomvine/atomshs.hpp`, `cpp/src/atomshs.cpp`,
`CMakeLists.txt`, `src/atomvine/_core.cpp`, `src/atomvine/experimental/_atoms_hs.py`,
`src/atomvine/experimental/__init__.py`, `src/atomvine/experimental/_sink4.py` (warning
message mention), `tests/test_atoms_hs.py`, `benchmarks/atoms_hs_pair.py`,
`benchmarks/results/atoms_hs_pair.jsonl`, `benchmarks/results/atoms_hs_pair_report.md`,
`docs/research/atoms-hs-implementation.md`, `CHANGELOG.md`.
