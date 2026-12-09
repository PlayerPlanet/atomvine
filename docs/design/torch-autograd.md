# Differentiable torch primitives

Status: experimental pair-level slice of the future `atomvine.torch` backend.

## Goal

Make ATOMS8 usable inside PyTorch autograd:

- `logpdf(u, v, theta)` differentiable in the uniform inputs and the 52 natural parameters
- `log_partition(theta)` differentiable in the parameters
- `hfunc1` / `hfunc2` differentiable in both inputs and the parameters
- eventually a full vine graph, h-function inverses and torchvinecopulib interop

## What exists

`atomvine.torch` uses the same NumPy model constants as `atomvine.gpu` and
re-expresses the pair density as ordinary torch operations:

\[
\log c(u,v;\theta) = \theta\cdot f(u,v) - A(\theta),
\qquad
A(\theta) = \log \sum_q w_q e^{\theta\cdot \phi_q}.
\]

- `f(u,v)` is the 44-term Hermite tensor map in normal scores plus the 8
  standardised corner atoms.
- `A(theta)` is the 48×48 Gauss-Legendre quadrature, evaluated with
  `logsumexp`; omitting `log_normalizer` recomputes it and keeps the parameter
  gradient exact for the tabulated target.
- `hfunc1` / `hfunc2` integrate the density on a fixed uniform grid with
  `torch.cumulative_trapezoid`, then interpolate at the requested point.
  The grid default is 256 points; it is differentiable but slower than the
  table path.
- `torch.special.ndtri` supplies the normal score; the CPU model uses Acklam
  plus one Halley step, so the two agree to numerical precision rather than by
  construction.

## API

```python
from atomvine.torch import Bicop, log_partition, logpdf, hfunc1, hfunc2

theta = torch.tensor(parameters, dtype=torch.float64, requires_grad=True)
lp = logpdf(u, v, theta)          # A(theta) recomputed
lp.sum().backward()

A = log_partition(theta)
b = Bicop(theta, recompute_normalizer=True)
b.logpdf(u, v)
b.hfunc1(u, v)
```

`theta` may be `[52]` or `[P, 52]` for `logpdf`; the h-functions currently
support one parameter vector.

## Tests

`tests/test_torch_pair.py` checks:

- `logpdf` and `log_partition` against the CPU `Bicop`;
- `hfunc1` / `hfunc2` against the CPU table h-functions (2e-3 tolerance);
- `torch.autograd.gradcheck` for `logpdf` in `u`, `v` and `theta`;
- `gradcheck` for the `Bicop` wrapper and both h-functions.

## Limitations / next steps

- Pair-level only. The differentiable vine graph (h-function recursion,
  per-edge adjoints, Rosenblatt/inverse) is the next layer.
- The fixed-grid h-function integration is a reference implementation; the
  table-based reverse-mode design in `docs/design/differentiable-cpu.md`
  (on the `exact-hfunc` branch) is the faster path.
- No torchvinecopulib interop or differentiable sampling/inverses yet.
- The `atomvine[torch]` extra is separate from `atomvine[gpu]`, though both need
  PyTorch.
