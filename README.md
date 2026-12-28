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
| `family_set=...` | not needed: every edge uses ATOMS8 |

atomvine does not do family selection, discrete margins, or structures given in advance
(`from_structure`). Convert a fitted model with `to_pyvinecopulib` when you need those tools.

## How fast

Fitting a vine selects a structure tree by tree; each tree fits every admissible pair and keeps
a maximum spanning tree. atomvine makes each fit cheap:

- The log-partition function is integrated on a fixed 48 × 48 Gauss–Legendre grid in normal
  scores, so a Newton step costs the same whatever the sample size.
- Data enter only through sufficient statistics, computed once per pair from rank tables.
- Candidate pairs are fitted on all cores. The hot loops use AVX2/FMA kernels chosen at run
  time, with a portable fallback.
- h-functions come from 256 × 256 cumulative tables built once per pair copula.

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

Raw results, the machine description and the scripts are in [`benchmarks/`](benchmarks/);
the white paper is in [`paper/`](paper/).

## Accuracy, and its limits

ATOMS8 is a smooth density with 52 parameters. In the benchmark's held-out log-likelihood it
beats pyvinecopulib's nonparametric `tll` fits in every vine setting and for every pair-copula
family tested. Against parametric selection it wins on a random parametric R-vine and on a
non-simplified Gaussian mixture once n ≥ 10 000, and loses on a Gaussian vine, whose pair
copulas are all in the parametric library.
[`examples/quickstart.py`](examples/quickstart.py) runs the comparison on a heavy-tailed
factor model, and [`examples/finance/`](examples/finance/) tests on market data whether credit
spreads out more after equity crashes than after rallies. Two limits worth knowing:

- Like every vine fitter, atomvine relies on the simplifying assumption. When conditional
  dependence changes with the conditioning value, the vine misses it.
- With one family, structure selection ranks edges by the ATOMS8 fit. On data with very strong
  tail dependence, a parametric fit with the right family can choose a better structure.

## Experimental: sink4

ATOMS8 has an approximation floor on multimodal shapes: a total Hermite degree of 8 cannot
separate tight clusters, so its error stops falling as n grows. `atomvine.experimental.Sink4Bicop`
targets that gap. It is a research preview: the API and the numerics may change in any release,
importing `atomvine.experimental` emits an `ExperimentalWarning` (a `FutureWarning`), and it is
not used by `Vinecop`.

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

At n = 10⁵ the median fit takes 9.7 ms for sink4, 64 ms with the automatic penalty, 17 ms for
atomvine and 1.5 s for `tll` (sink4 timed on an i5-12600K, the others on the 16-core
benchmark host, so compare the times only roughly). The benchmark script is
[`benchmarks/odd_shapes.py`](benchmarks/odd_shapes.py), with raw results and the combined
report in [`benchmarks/results/`](benchmarks/results/). The wheels are built for any x86-64 CPU
and the fit first rank-transforms the data, so on the same CPU the packaged fit takes 8 to
15 ms (n = 10³ to 10⁵) and the automatic penalty 80 to 95 ms on one thread, or about 25 ms
with `FitControlsSink4(num_threads=6)`.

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
