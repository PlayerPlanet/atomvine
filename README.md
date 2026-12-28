# atomvine

[![CI](https://github.com/PlayerPlanet/atomvine/actions/workflows/ci.yml/badge.svg)](https://github.com/PlayerPlanet/atomvine/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/atomvine.svg)](https://pypi.org/project/atomvine/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

atomvine fits vine copulas with one flexible pair-copula family, ATOMS8, instead of picking a
family for every edge. Each pair copula is an exponential family: Hermite polynomial terms up to
total degree 8 for the body of the distribution, plus eight tail "atoms" (Clayton and Gumbel
log-densities reflected into the four corners) for tail dependence. Fitting one pair is a
convex problem solved by a few Newton steps, so a whole vine fits in about the time
pyvinecopulib needs for a few edges.

The Python interface follows [pyvinecopulib](https://github.com/vinecopulib/pyvinecopulib),
and fitted models convert to pyvinecopulib objects.

Try it in the browser: the pair-copula fit runs as WebAssembly on
[kiirikki.fi/lab](https://kiirikki.fi/lab/).

## Install

```bash
pip install atomvine
```

Prebuilt wheels cover CPython 3.10–3.14 on Linux (x86-64, aarch64), macOS (Intel, Apple
silicon) and Windows (x86-64). On other platforms pip builds from source, which needs a C++17
compiler and CMake. The only runtime dependency is NumPy.

## Use

```python
import numpy as np
import atomvine as av

x = np.random.default_rng(0).standard_normal((10_000, 5)).cumsum(axis=1)  # any data
u = av.to_pseudo_obs(x)                       # ranks scaled into (0, 1)

vine = av.Vinecop.from_data(u)                # Dissmann selection, all threads
print(vine)                                   # <atomvine.Vinecop d=5, trunc_lvl=4, 208 parameters>

vine.loglik(u)                                # log-likelihood
vine.pdf(u[:5])                               # copula density
w = vine.rosenblatt(u)                        # to independent uniforms and back
u_new = vine.simulate(1_000, seeds=[1])       # sampling

vine.matrix                                   # R-vine matrix, vinecopulib convention
vine.get_pair_copula(0, 0)                    # an av.Bicop

pv_vine = av.to_pyvinecopulib(vine)           # a pyvinecopulib.Vinecop (needs pyvinecopulib)
```

Options go in `FitControlsVinecop`:

```python
ctl = av.FitControlsVinecop(trunc_lvl=2, num_threads=4)  # fit two trees, rest independent
vine = av.Vinecop.from_data(u, controls=ctl)
```

To fit a given R-vine structure instead of selecting one, pass an `RVineStructure` (or a
`pyvinecopulib.RVineStructure`) as `structure=`, or its matrix as `matrix=`:

```python
s = av.RVineStructure.from_matrix(vine.matrix)
vine_fixed = av.Vinecop.from_data(u, structure=s)
```

### Random-search structure learning

`av.select_structure` is an alternative to Dissmann's greedy structure selection, following
Vatter and Nagler (arXiv:2510.20035). It splits the data into training and validation parts,
draws uniform random R-vine structures (Joe 2014, Algorithm 13), fits the candidates in
parallel on the training part, scores them by held-out negative log-likelihood, and returns the
best one refitted on all rows together with the DA-MCS-marg model confidence set:

```python
res = av.select_structure(
    u,
    n_structures=100,       # M candidates, including the Dissmann one when included
    holdout=0.25,           # validation fraction
    mcs_alpha=0.05,         # confidence-set level; None skips the MCS
    include_dissmann=True,  # candidate 0 is the greedy Dissmann structure
    trunc_lvl=None,         # fit depth for every candidate
    refit=True,             # refit the winner on all of u
    controls=av.FitControlsVinecop(num_threads=8),
    seed=0,
)
res.best                    # winning Vinecop (refitted on all of u if refit=True)
res.mcs                     # candidate indices in the model confidence set
res.losses                  # (n_val, M) per-observation validation NLL
res.structures              # candidate RVineStructure objects
res.dissmann_in_mcs         # is greedy Dissmann in the confidence set?
```

Candidates are fitted in C++ with work parallelised over candidates, a shared tree-1 pair-fit
cache, and validation scoring that reuses the h-tables built while fitting each candidate.
`av.RVineStructure.sample(d, seeds=[...])` exposes the uniform sampler on its own. The first
version supports the uniform sampler only, does not build ensembles of the MCS members, and
uses a single hold-out split rather than cross-validation; uniform sampling is weak at high
`d`, so `include_dissmann=True` is a useful safety net. If `u` comes from `to_pseudo_obs` on the
full sample, ranking within the training split at the margin level avoids small validation
leakage.

Each pair copula is fitted by penalised maximum likelihood: a Gaussian prior on the 52
parameters, stronger on high-degree terms and fading as `1/n`, keeps small samples from
overfitting. `FitControlsBicop(penalty=0.0)` gives the plain maximum-likelihood fit; the default
`penalty=3.0` was tuned by [`benchmarks/tune_penalty.py`](benchmarks/tune_penalty.py) on copulas
and seeds separate from the benchmarks. `marginal_penalty` scales the penalty on the 16
pure-marginal Hermite terms, which keep the margins uniform (default `1.0`, unchanged; `0.0`
leaves them unpenalised).

After each tree is chosen, every edge decides between its fitted copula and the independence
copula by AIC, counting the penalised fit's effective degrees of freedom rather than all 52
parameters. In high dimensions most deep-tree pairs are close to independent, and this keeps their
small fitting errors from adding up: on a 50-dimensional Gaussian AR(1) vine it cuts the held-out
error from 1.98 to 0.05 nats. `FitControlsVinecop(selection_criterion="bic")` is stricter;
`"loglik"` keeps every fitted copula.

A single pair copula works the same way:

```python
b = av.Bicop.from_data(u[:, :2])
b.hfunc1(u[:, :2])          # h(v | u), as in pyvinecopulib
b.hinv1(u[:, :2])
b.to_dict()                 # JSON-serialisable; Bicop.from_dict reads it back
```

### Gradients, Laplace uncertainties and Bayesian models

`Vinecop.loglik_grad` differentiates the vine log-likelihood by reverse mode through the
pair-copula h-functions, and `Vinecop.logpdf_grad` gives the per-row density together with its
gradients in the uniforms and (on the exact path) in the parameters:

```python
lp, grad = vine.loglik_grad(u)                 # lp == vine.loglik(u)
lp, grad, grad_u = vine.loglik_grad(u, wrt_data=True)

lp_rows, grad_u, grad_theta = vine.logpdf_grad(u)
lp_rows, grad_u = vine.logpdf_grad(u, method="table", wrt_theta=False)
```

`grad` and `grad_theta` have one `(edges, 52)` array per tree, in the same edge order as
`pair_copulas` and `get_pair_copula`; independent edges and trees above `trunc_lvl` have zero
rows. `method="exact"` uses adaptive quadrature for the h-functions and is the reference path
for checking parameter gradients. `method="table"` evaluates and differentiates the tabulated
h-functions (the same forward pass as `logpdf`), giving the exact gradient of the tabulated
likelihood with O(E n) work once the tables are built; it is the fast path for HMC in the
uniform inputs. `Bicop.logpdf_grad`, `hfunc1_grad` and `hfunc2_grad` provide the corresponding
pair-level exact gradients.

Fitted pair copulas retain the Newton Hessian at the MAP, so a Laplace approximation of the
52-parameter posterior is available without bootstrapping:

```python
b = av.Bicop.from_data(av.to_pseudo_obs(u))
post = b.laplace()                       # av.LaplacePosterior
post.covariance, post.standard_error     # posterior covariance and marginal SDs
lo, hi = post.credible_interval(0.95)    # marginal parameter credible intervals
lo, hi = post.logpdf_bands(u_test, level=0.95, n_draws=1000)
lo, hi = post.band(lambda c: c.loglik(u_test), n_draws=1000)
```

For probabilistic programming, optional integrations wrap the copula log-density and its
uniform gradient with lazy imports (`pip install 'atomvine[pymc]'` or
`'atomvine[numpyro]'`):

```python
from atomvine.pymc import vinecop_potential   # inside `with pm.Model():`
vinecop_potential("copula", vine, u)          # u: n x d symbolic matrix of uniforms

from atomvine.numpyro import vine_logpdf      # JAX-differentiable scalar log-density
lp = vine_logpdf(vine, u)                     # works with jit, grad and NumPyro factors
```

See [`examples/bayesian/`](examples/bayesian/) for a copula-residual regression fitted with
PyMC and the smoke tests in [`tests/test_bayes_ops.py`](tests/test_bayes_ops.py).

### GPU-assisted selection (experimental)

The Dissmann loop can run as batched PyTorch kernels on CUDA (or CPU), all the
way to the last tree. This is optional and needs the `gpu` extra:

```bash
pip install "atomvine[gpu]"
atomvine-gpu --d 100 --n 100000 --compare-cpu
```

```python
from atomvine.gpu import GpuSelector

result = GpuSelector(device="cuda").select(u)   # all d-1 trees
print(result.summary())
vine = result.to_vinecop()          # AIC independence decisions from selection
```

`GpuSelector(max_trees=k)` truncates after `k` trees and completes the rest with
independence edges. `selection_criterion="aic"`, `"bic"` or `"loglik"` controls
the per-edge fit/independence decision. If numerically tied weights produce an
incomplete GPU structure, the default `fallback="cpu"` reruns the C++ selector
and sets `SelectionResult.fallback`; use `fallback="raise"` to fail instead.
The CPU core remains the reference implementation; GPU results are numerically
close, not bitwise identical. On an RTX 3080 with torch 2.14.1+cu130, full-depth
selection at `d=20, n=100 000` takes 0.38 s versus 1.52 s on 8 CPU threads
(4.0×), and at `d=10, n=100 000` 0.12 s versus 0.40 s (3.3×); the CUDA path is
within about 1.1–1.4× of the C++ core at `d=5–10, n=10³–10⁴` and the CPU torch
fallback is much slower than either. Selected edge sets and independence
decisions match the CPU reference across the benchmark grid; per-edge
parameters agree to ~2e-4 and per-row log-density to ~1e-3 (see the documented
tolerance and `stat_dtype="float64"` option in the design note). Reproduce the
numbers with `python benchmarks/gpu_backend.py --out benchmarks/out/gpu.jsonl`.
See [`docs/design/gpu-selection.md`](docs/design/gpu-selection.md) for the full
table, tolerance and stage breakdown.

### Differentiable torch primitives (experimental)

Pair-level ATOMS8 log-densities, h-functions and their inverses, and a whole
fitted vine are available as ordinary PyTorch operations, so autograd
differentiates them in the data and in every free edge parameter:

```bash
pip install "atomvine[torch]"
```

```python
import torch
from atomvine.torch import Bicop, Vinecop, hinv1, logpdf

theta = torch.tensor(fitted.parameters, dtype=torch.float64, requires_grad=True)
lp = logpdf(u[:, 0], u[:, 1], theta)      # recomputes A(theta)
lp.sum().backward()                        # theta.grad, grad wrt u/v

b = Bicop(theta, recompute_normalizer=True)
b.hfunc1(u[:, 0], u[:, 1])
hinv1(u[:, 0], u[:, 1], theta)

tv = Vinecop.from_vinecop(vine)            # structure and parameters of a fit
tv.parameters.requires_grad_(True)
tv.loglik(u).backward()                    # gradient in data and edge parameters
w = tv.rosenblatt(u)                       # independent uniforms, differentiable
u_back = tv.inverse_rosenblatt(w)          # differentiable in w and the parameters
vine2 = tv.to_vinecop()                    # hand current parameters to CPU path
```

The h-functions integrate the running normal score with composite Gauss–Legendre
quadrature and closed-form clipped tails, agreeing with the CPU exact path to
about 1e-13 on fitted copulas. The inverses use bracketed Newton with the
implicit-function-theorem gradient. `Vinecop` composes the pair primitives into
the vine recursion, with optional per-edge gradient checkpointing, differentiable
Rosenblatt and inverse Rosenblatt transforms, and `to_vinecop()` export.
Everything runs on CPU or CUDA (float64 default, float32 supported); CUDA and
CPU torch values agree to round-off (~1e-14, gradients ~1e-11) and the CUDA
h-functions are an order of magnitude faster in batch. A fitted vine can also
be exported to an optional `torchvinecopulib` object:

```python
vc = tv.to_torchvinecopulib(num_step_grid=128, n_obs=len(u))  # pip install "atomvine[interop]"
lp = vc.log_pdf(torch.tensor(u[:64]))
```
See [`docs/design/torch-autograd.md`](docs/design/torch-autograd.md) for
measured accuracy, CUDA timings and the interop limitations (export is
grid-approximate and one-way).

### Coming from pyvinecopulib

| pyvinecopulib | atomvine |
| --- | --- |
| `pv.Vinecop.from_data(u, controls=pv.FitControlsVinecop(...))` | `av.Vinecop.from_data(u, controls=av.FitControlsVinecop(...))` |
| `pdf`, `loglik`, `aic`, `bic`, `rosenblatt`, `inverse_rosenblatt`, `simulate`/`sample` | same names |
| `matrix`, `get_pair_copula(t, e)`, `trunc_lvl` | same names, same matrix convention |
| `RVineStructure.sample` / `from_matrix` | same names; `select_structure` adds random-search selection |
| `from_data(..., structure=...)` / `matrix=...` | fitting a given structure (`structure` takes an `RVineStructure` or `pyvinecopulib.RVineStructure`) |
| `family_set=...` | ATOMS8 or the experimental `sink4` family (`family_set=("atoms8", "sink4")`) |

atomvine does not do discrete margins. Convert a fitted model with `to_pyvinecopulib` when you
need those tools.

## How fast

Fitting a vine selects a structure tree by tree; each tree fits every admissible pair and keeps
a maximum spanning tree. atomvine makes each fit cheap:

- The log-partition function is integrated on a fixed 48 × 48 Gauss–Legendre grid in normal
  scores, so a Newton step costs the same whatever the sample size.
- Data enter only through sufficient statistics, computed once per pair from rank tables.
- Candidate pairs are fitted on all cores. The hot loops use AVX2/FMA kernels chosen at run
  time, with a portable fallback.
- h-functions come from 256 × 256 cumulative tables built once per pair copula.
- Random-search structure learning fits candidates in parallel across candidate structures,
  shares tree-1 pair fits, and scores validation data with the same h-tables used to fit each
  candidate (`benchmarks/structure_search.py`).

On a 10-core Intel Core Ultra 5 225 (Linux, AVX2, 10 threads for every method):

| d = 10, n = 100 000 (full selection and fit) | atomvine | pyvinecopulib `tll` | pyvinecopulib parametric |
| --- | --- | --- | --- |
| Gaussian AR(1) vine | **0.21 s** | 25 s | 218 s |
| random parametric R-vine | **0.27 s** | 21 s | 130 s |
| Gaussian mixture | **0.23 s** | 28 s | 197 s |

| one pair copula, median over 8 families | atomvine | `tll` | parametric |
| --- | --- | --- | --- |
| n = 100 000 | **16 ms** | 1.3 s | 12.8 s |

Across the 24 vine settings of the benchmark (d = 5, 10, 20; n = 10³, 10⁴, 10⁵; three models),
atomvine is 5× faster than `tll` in the median (up to 136×) and 113× faster than parametric
selection (8× to 1038×). At n = 1000 `tll` is as fast or up to 1.7× faster, because each
atomvine fit has a fixed Newton cost. A 100-dimensional vine at n = 10 000 takes 9.7 s.
The d = 10, n = 100 000 fit takes 0.85 s on one thread (4.2× slower than on 10), and the
AVX2 kernels are 1.6× faster than the portable ones.

These numbers are for stock pyvinecopulib 1.0.1. Upstream vinecopulib PR #816 speeds up `tll`
by roughly 6–63× on pair fits (more at n = 10⁵), 7–12× on vine fits and 9–12× at d = 25/50.
In the paper-grid rerun on a shared i5-12600K (see
[`benchmarks/results/paper_pr816_comparison.md`](benchmarks/results/paper_pr816_comparison.md)),
`tll` and atomvine swap order: `tll` is faster at n ≤ 10⁴ and in most vine settings (median
tll/atomvine fit-time ratio 0.77 vs 4.73 in the paper), while atomvine is still faster at the
largest samples (about 1.7× at pair n = 10⁵ and 3.2× at d = 10, n = 10⁵); parametric speed-up
is unaffected.

Raw results, the machine description and the scripts are in [`benchmarks/`](benchmarks/);
the white paper is in [`paper/`](paper/).

## Accuracy, and its limits

ATOMS8 is a smooth density with 52 parameters. In the benchmark's held-out log-likelihood it
beats pyvinecopulib's nonparametric `tll` fits in every vine setting and for every pair-copula
family tested. Against parametric selection it wins on a random parametric R-vine and on a
non-simplified Gaussian mixture once n ≥ 10 000, and loses on a Gaussian vine, whose pair
copulas are all in the parametric library.
[`examples/quickstart.py`](examples/quickstart.py) runs the comparison on a heavy-tailed
factor model, [`examples/factor_stress/`](examples/factor_stress/) compares crash stress
predictions from a vine and a Gaussian copula on a synthetic multi-factor market, and
[`examples/finance/`](examples/finance/) tests on market data whether credit spreads out more
after equity crashes than after rallies. Two limits worth knowing:

- Like every vine fitter, atomvine relies on the simplifying assumption. When conditional
  dependence changes with the conditioning value, the vine misses it.
- With one family, structure selection ranks edges by the ATOMS8 fit. On data with very strong
  tail dependence, a parametric fit with the right family can choose a better structure.

## Experimental: sink4

ATOMS8 has an approximation floor on multimodal shapes: a total Hermite degree of 8 cannot
separate tight clusters, so its error stops falling as n grows. `atomvine.experimental.Sink4Bicop`
targets that gap. It is a research preview: the API and the numerics may change in any release,
importing `atomvine.experimental` emits an `ExperimentalWarning` (a `FutureWarning`), and
`Vinecop` uses it only when asked to (see [sink4 in vines](#sink4-in-vines)).

**Status and stability.** sink4 is not graduated to the top-level `atomvine` namespace in this
release, and it is not deprecated. The common API (fitting, `pdf`/`logpdf`/`cdf`, h-functions
and inverses, sampling, `loglik`/`aic`/`bic`, dictionary round trips, and sink4 edges in
`Vinecop`) is covered by the tests, including thread- and kernel-determinism checks. The
numerics are still research code: the 61-node grid, the six automatic `(lam, q)` penalty
candidates, solver tolerances and therefore fitted parameters and log-likelihoods can change,
and `atomvine.Vinecop/2` is the experimental dictionary format for vines containing sink4
edges (vines without sink4 edges keep writing `atomvine.Vinecop/1`). Graduation will add
top-level names while keeping `atomvine.experimental` as a re-export shim with a deprecation
warning for at least one minor release, and will announce numerical changes in the changelog.
Until then, import sink4 from `atomvine.experimental` (or select it with
`FitControlsVinecop(family_set=...)`) and tolerate changes in saved parameters and warning
category. See the module docstring for details.

sink4 is a grid minimum-information copula (Bedford, Daneshkhah and Wilson 2016): a 12 × 12
tensor spline basis plus the eight ATOMS8 tail atoms on a 61 × 61 grid of normal scores, with
Sinkhorn potentials that keep both margins exactly uniform. The density is bilinear between the
nodes, so `cdf`, the h-functions and their inverses are exact and closed-form. By default the
fit tries six penalties and keeps the best by AIC.

```python
from atomvine.experimental import FitControlsSink4, Sink4Bicop

b = Sink4Bicop.from_data(u[:, :2])                       # penalty chosen by AIC
b = Sink4Bicop.from_data(u[:, :2], FitControlsSink4(auto=False, lam=3.0, q=4.0))
b.pdf(u[:, :2]), b.cdf(u[:, :2]), b.hinv1(u[:, :2]), b.simulate(1000, seeds=[1])
```

Six Gaussian-mixture copulas (an X shape, a bimodal diagonal, anti-diagonal clusters, three
clusters, a scale mixture and unequal blobs), 5 seeds each, scored on 10⁵ held-out points
against the exact density. Mean KL(true ‖ fit) in millinats (lower is better):

| n | atomvine | pyvinecopulib `tll` | sink4 (fixed penalty) | sink4 (auto) |
| --- | --- | --- | --- | --- |
| 10 000 | 63 | 35 | 44 | **16** |
| 100 000 | 42 | 18 | 28 | **10** |

With PR #816 optimized `tll`, a same-host rerun of all nine odd shapes
([`benchmarks/results/odd_shapes_pr816_report.txt`](benchmarks/results/odd_shapes_pr816_report.txt))
gives median n = 10⁵ fit times of 16.5 ms for sink4, 17.7 ms for atomvine, 26 ms for
`tll` constant (was 1.5 s with stock pyvinecopulib 1.0.1), 84 ms with the automatic sink4
penalty and 1.1 s for parametric itau; accuracy is unchanged. The benchmark script is
[`benchmarks/odd_shapes.py`](benchmarks/odd_shapes.py), with raw results and the combined
report in [`benchmarks/results/`](benchmarks/results/). The fair-comparison suite v2
(fixed/random/Dissmann vine structures, TLL variants, evaluation paths and the
arXiv:1603.04229 shapes) is in [`benchmarks/suite_v2.py`](benchmarks/suite_v2.py), with the
committed results in [`benchmarks/results/suite_v2_report.txt`](benchmarks/results/suite_v2_report.txt)
and the PR #816 rerun in [`benchmarks/results/suite_v2_pr816_report.txt`](benchmarks/results/suite_v2_pr816_report.txt)
(TLL fit times drop up to ~123× there with identical KL accuracy). The wheels are built for any x86-64 CPU
and the fit first rank-transforms the data, so on the same CPU the packaged fit takes 8 to
15 ms (n = 10³ to 10⁵) and the automatic penalty 80 to 95 ms on one thread, or about 25 ms
with `FitControlsSink4(num_threads=6)`.

### sink4 in vines

`FitControlsVinecop(family_set=...)` chooses each edge's family: `("atoms8",)` (the default,
unchanged), `("sink4",)`, or `("atoms8", "sink4")`, which fits both on every candidate edge and
keeps the one `selection_criterion` prefers (AIC or BIC on each fit's effective degrees of
freedom, or the log-likelihood). Independence is chosen by the same criterion, as before.
`matrix=` fits a given structure instead of selecting one.

```python
import atomvine as av
from atomvine.experimental import FitControlsSink4

ctl = av.FitControlsVinecop(family_set=("atoms8", "sink4"), num_threads=8)
vine = av.Vinecop.from_data(u, controls=ctl)               # or matrix=M for a fixed structure
vine.families                                              # [["sink4", "atoms8", ...], ...]
vine.loglik(u_test), vine.aic(u_test), vine.simulate(1000, seeds=[1])
av.Vinecop.from_dict(vine.to_dict())                       # bit-exact; format atomvine.Vinecop/2
```

Every pair copula, of either family, is fitted to re-ranked pseudo-observations, so sink4's own
rank step is the identity inside a vine (`benchmarks/sink4_rank_step.py`: re-ranking h-outputs
and ranking them inside the fit agree within 0.1 mnats per observation, while binning raw
h-outputs loses about 0.1 nats). sink4 edges count their effective degrees of freedom in
`npars`, `aic` and `bic`. Vines without sink4 edges are still written as `atomvine.Vinecop/1`.

An 8-dimensional D-vine whose first three trees hold the six mixture copulas above (three of
them twice) and parametric copulas (`benchmarks/vine_odd_shapes.py`). Every method fits the
true structure, so only the pair copulas differ. KL(true ‖ fit) of the whole vine in
millinats on 10⁵ held-out points and fit time on one thread (PR #816 rerun, shared Linux host):

| n | atomvine | sink4 | mixed (AIC) | `tll` | parametric (itau) |
| --- | --- | --- | --- | --- | --- |
| 2 000 | 1472 / 0.25 s | **571** / 1.7 s | **571** / 2.0 s | 1104 / 0.05 s | 3006 / 0.9 s |
| 10 000 | 992 / 0.20 s | **280** / 2.7 s | **280** / 3.8 s | 671 / 0.44 s | 2997 / 3.6 s |
| 100 000 | 654 / 0.68 s | **169** / 2.6 s | **169** / 2.4 s | 352 / 2.1 s | 2997 / 35 s |

On this suite the AIC choice picks sink4 on every non-independent edge, so the mixed vine is the
sink4 vine; fitting both families costs little over sink4 alone. The PR #816 rerun makes `tll`
faster than sink4/mixed at all three sample sizes, while sink4/mixed keep lower KL gaps;
stock-TLL timings in the older report were dominated by the old `tll` cost.

The standard-suite comparison (`benchmarks/vine_standard.py`; full Dissmann structure selection
on the Gaussian AR(1), Gaussian mixture and random parametric R-vine DGPs, d = 5 and 10) is in
`benchmarks/results/vine_standard_pr816_report.txt` (PR #816) and
`benchmarks/results/vine_standard_mixed_report.txt` (stock). Accuracy is unchanged; mixed-AIC
helps when the dependence is not Gaussian or has multimodal/mixture edges: on the Gaussian
mixture at d = 5 it improves the held-out KL from 456.4 to 452.6 mnats at n = 10 000 (446.0 to
438.6 at n = 100 000), and on the random parametric R-vine at d = 10, n = 1000 from 1050 to 858
mnats. On the Gaussian AR(1) vine it is slightly worse than ATOMS8-only at small n (AIC picks
sink4 on four edges, 6.5 vs 4.5 mnats at n = 10 000) because sink4 has more effective degrees
of freedom there. With PR #816 `tll` at n = 100 000 takes about 1.4–2.1 s at d = 5, faster than
mixed (2.5–5 s) and parametric (22–35 s) on the same host, so mixed is no longer faster than
TLL there; it remains faster than parametric and about 3–10× slower than ATOMS8-only depending
on the number of candidate edges. Thread scaling of mixed selection, fixed-structure fitting and evaluation is in
`benchmarks/results/vine_mixed_threads_report.txt`.

## Statistical guarantees

ATOMS8 is an exponential family, so a pair-copula fit comes with guarantees that most copula
families cannot offer. Each one is proved and checked numerically in
[`docs/theory.md`](docs/theory.md), which also reports where a first attempt failed:

```python
b = av.Bicop.from_data(u)
b.fit_diagnostics()        # unique optimum: gradient, Hessian eigenvalue, error bounds
b.aic(u, df="edf")         # charges the effective degrees of freedom, not the nominal 52
b.standard_errors()        # sandwich standard errors with a correction for ranks
b.rotated(90)              # exact rotations and reflections, no refit
b.test_radial_symmetry()   # bootstrap score test (also test_exchangeability)
av.independence_test(u)    # needs no fit; detects dependence that Kendall's tau misses
b.mi_lower_bound()         # cross-fitted lower bound on the mutual information
```

- **Certified fits.** The fitting objective is strictly convex, so the optimum is unique, and
  the final gradient bounds the distance to it. `refine()` polishes a fit to a gradient of 1e-10.
- **Honest model size.** `edf` is 10–30 effective parameters for n ≤ 5000. The observed
  overfitting is about half of `edf`, against the 52 that AIC charges by default.
- **Inference.** Standard errors include the Genest–Ghoudi–Rivest rank correction and are
  calibrated per coefficient. The symmetry tests use bootstrap p-values, with sizes between 0.015
  and 0.078 at the 5% level.
- **Independence test.** It is centred and scaled by exact permutation moments. The χ² test has
  the right size from n = 200, and a permutation option covers degree 8.
- **Mutual information.** The Donsker–Varadhan bound holds in population. Its 95% lower
  confidence bound covered the true value in 98–100% of runs.

## Development

```bash
git clone https://github.com/PlayerPlanet/atomvine.git
cd atomvine
uv venv && uv pip install -e ".[test,pyvinecopulib]"
uv run pytest
```

See [CONTRIBUTING.md](CONTRIBUTING.md). The C++ core lives in `cpp/` and has no Python
dependency; `src/atomvine/_core.cpp` binds it with nanobind.

## Citing

If you use atomvine in research, please cite it with the metadata in
[CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).

## License

MIT. See [LICENSE](LICENSE).
