# Differentiable torch primitives

Status: experimental pair-level and vine-level slices of the future `atomvine.torch` backend,
validated on CPU and CUDA, with one-way `torchvinecopulib` export.

## Goal

Make ATOMS8 usable inside PyTorch autograd:

- `logpdf(u, v, theta)` differentiable in the uniform inputs and the 52 natural parameters
- `log_partition(theta)` differentiable in the parameters
- `hfunc1` / `hfunc2` differentiable in both inputs and the parameters
- `hinv1` / `hinv2`, the inverses, differentiable in the same way
- a whole vine, differentiable in the data and in every edge parameter
- interop with torchvinecopulib (export implemented; see below)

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
- `torch.special.ndtri` supplies the normal score; the CPU model uses Acklam
  plus one Halley step, so the two agree to numerical precision rather than by
  construction.

### h-functions

`hfunc1` / `hfunc2` follow the C++ definition in `cpp/src/hfunc.cpp`: the model
clips everything at `|z| <= ZCLIP`, so for a fixed conditioning value the
density is constant in the running uniform outside `[Phi(-ZCLIP), Phi(ZCLIP)]`
and both tails are closed form. Inside the clip the integral runs over the
running normal score `s`, where `exp(eta(cond, s)) phi(s)` is smooth, and a
composite Gauss-Legendre rule (8 panels of 24 nodes by default) integrates it
to rounding. Everything is evaluated in log space, so steep copulas neither
overflow nor underflow.

An earlier version integrated a fixed 256-point uniform grid with
`cumulative_trapezoid` and linear interpolation. That was differentiable but
only accurate to about 1e-2 near the corners; the quadrature above is both more
accurate and cheaper per point.

### h-function inverses

`hinv1(u, q, theta)` returns the `v` with `hfunc1(u, v, theta) = q`; `hinv2(v, q,
theta)` returns the `u` with `hfunc2(u, v, theta) = q`. The forward pass is a
bracketed Newton solve without gradient tracking: the first steps use an 8-node
rule, which is four times cheaper and enough to reach the basin, and the
remaining steps polish with the requested rule. The backward pass applies the
implicit function theorem, `h_y dy = dq - h_cond dcond - h_theta dtheta`, using
the partial derivatives of the differentiable h-function at the solution, so it
costs one extra h evaluation rather than a graph over the Newton iterations.
Second derivatives are not available.

### The vine

`Vinecop` composes the pair primitives into the recursion of `cpp/src/vine.cpp`:
each tree evaluates its edges on the pseudo-observations produced by the previous
tree, and the log-density is the sum of the edge log-densities. Autograd
differentiates that composition, so the hand-written reverse mode of
`docs/design/differentiable-cpu.md` is not needed on the torch side.

Edges the fit called independent stay independent: they contribute nothing, pass
their arguments through, and are not part of `parameters`. Trees at or above the
truncation level are not evaluated. `checkpoint=True` (the default) recomputes
each edge's h-functions in the backward pass instead of keeping them, which
bounds memory at one edge's activations at the cost of a second forward pass.

`recompute_normalizer=True` (the default) evaluates `A(theta)` from the current
parameters, so the density stays normalised and the parameter gradient is exact
when the parameters move. `False` reuses the normalisers stored by the fit: that
reproduces the fitted CPU object to 1e-15, but freezes `A`, so
`refresh_normalizers()` is needed after any parameter change. The two differ by
about 4e-8 per edge, because the fit's stored normaliser is not exactly
`A(theta_fitted)`; the torch `log_partition` itself matches the C++
`PairCopula::log_partition` to 1e-14.

### Rosenblatt transform and its inverse

`Vinecop.rosenblatt(u)` and `Vinecop.inverse_rosenblatt(w)` follow the sampling
order and recursion of `atomvine.Vinecop` (`_Sampler` in
`src/atomvine/_vinecop.py`). The forward transform composes the differentiable
h-functions along the R-vine matrix order, memoising conditional CDFs per
conditioned set; the inverse peels conditioning variables from the highest tree
down, composing `hinv1` and `hinv2` along the same order. Independent edges pass
their conditional distribution through unchanged, and trees above the truncation
level are skipped, so truncated vines use exactly the fitted trees.

The forward transform is differentiable in `u` and in every free edge
parameter. The inverse is differentiable in `w` and in the edge parameters
through the implicit-function gradients of `hinv1` / `hinv2` (first
derivatives). On fitted vines the forward transform matches
`Vinecop.rosenblatt` to about `1e-10` (limited by the CPU table path) and the
inverse round-trips to about `1e-15`.

## API

```python
import atomvine as av
from atomvine.torch import Bicop, Vinecop, log_partition, logpdf, hfunc1, hfunc2, hinv1, hinv2

theta = torch.tensor(parameters, dtype=torch.float64, requires_grad=True)
lp = logpdf(u, v, theta)          # A(theta) recomputed
lp.sum().backward()

A = log_partition(theta)
b = Bicop(theta, recompute_normalizer=True)
b.logpdf(u, v)
b.hfunc1(u, v)
b.hinv1(u, q)

vine = av.Vinecop.from_data(u)
tv = Vinecop.from_vinecop(vine)          # structure and parameters of the fit
tv.parameters = tv.parameters.requires_grad_(True)
tv.loglik(u).backward()                  # gradient in the data and in every edge
tv.to_vinecop()                          # back to the CPU path, with these parameters

w = tv.rosenblatt(u)                     # independent uniforms, differentiable
u_back = tv.inverse_rosenblatt(w)        # differentiable in w and the parameters
```

`theta` may be `[52]` or `[P, 52]` for `logpdf`; the h-functions and their
inverses currently support one parameter vector.

All operations are device-agnostic through the device of `theta` / the
`Vinecop` object (`"cpu"` or `"cuda"`). Both `float64` (default, recommended)
and `float32` parameters are supported. The h-function inverse uses a
dtype-aware stopping tolerance (`max(tol, 8 * eps)`), so a `float32` inverse
stops near its ~1e-6 noise floor instead of running all 100 Newton iterations;
its round-trip error is about 3.6e-7. Other parameter dtypes (integers,
`float16`, `bfloat16`) are rejected with `ValueError`.

To export a differentiable vine to `torchvinecopulib` (optional dependency,
`pip install "atomvine[interop]"`):

```python
vc = tv.to_torchvinecopulib(num_step_grid=128, n_obs=len(u))
lp = vc.log_pdf(torch.tensor(u[:64]))   # torchvinecopulib.VineCop
samples = vc.sample(num_sample=512, seed=7)
```

## Measured accuracy

Against `Bicop.hfunc1(u, method="exact")` (adaptive Gauss-Kronrod), over 400
points of which 100 hug the corners of the unit square:

| parameters | CPU table | torch 8×16 | torch 8×24 (default) | torch 8×32 |
|---|---|---|---|---|
| fitted Gaussian | 1.0e-10 | 5.3e-14 | 1.0e-14 | 2.2e-15 |
| fitted t(3) | 9.9e-11 | 4.4e-14 | 1.9e-14 | 4.8e-15 |
| fitted Clayton(2) | 6.7e-10 | 2.8e-11 | 6.0e-14 | 4.4e-14 |
| fitted Gumbel(2) | 6.7e-10 | 1.2e-12 | 9.4e-15 | 1.8e-15 |
| `theta ~ N(0, 0.05)` | 7.4e-07 | 1.1e-07 | 6.9e-14 | 6.6e-14 |
| `theta ~ N(0, 0.1)` | 1.7e-05 | 3.7e-05 | 9.3e-09 | 1.2e-13 |
| `theta ~ N(0, 0.2)` | 2.0e-04 | 6.2e-04 | 8.8e-06 | 2.2e-08 |

The default rule is four orders of magnitude tighter than the CPU table on
fitted copulas and stays below 1e-8 for parameters as far from a fit as
`theta ~ N(0, 0.1)`, whose density spans 127 orders of magnitude. The inverse
round-trips to 1e-13 or better on fitted copulas; its error is the h-function
error divided by the slope, so it degrades with the h-function accuracy.

The torch `logpdf` agrees with the CPU `Bicop.logpdf` to 3.4e-8, and its
gradients with the CPU `logpdf_grad` to 1.8e-12 in `u` and 1.2e-12 in `theta`
(on a gradient of scale 300).

The vine log-density matches `Vinecop.logpdf` to 4e-15 on fitted vines of
dimension 3 to 8 when the fit's normalisers are reused, and to about 1e-7 when
they are recomputed. Its gradients agree with central finite differences to 1e-9
relative, in the data and in the parameters.

The forward Rosenblatt transform matches `Vinecop.rosenblatt` to about 1e-10,
and the inverse matches `Vinecop.inverse_rosenblatt` to about 1e-12; the
round-trip closes to 1e-15 in either direction. Gradients in `u` / `w` and in
the edge parameters agree with central finite differences, and `gradcheck`
passes for both transforms in their input argument.

### CUDA validation and tolerance

CUDA execution was validated on an RTX 3080 with torch 2.14.1+cu130 (CUDA
13.0); the CPU and CUDA test matrices both run in `tests/test_torch_pair.py`
and `tests/test_torch_vine.py`. Against the CPU torch implementation on the
benchmark (`benchmarks/gpu_backend.py`, d=5 fitted vine, same inputs):
- pair `logpdf` max abs difference 3.8e-15 in `u`; `logpdf` backward in `u` and
  `theta` max abs difference 1.2e-11 at n=10⁴ (4.6e-13 at n=10³);
- pair `hfunc1` ≤1.3e-15 (n=10³–10⁴) and `hinv1` 3.2e-15 at n=10³;
- vine `logpdf` 3.6e-15, vine log-likelihood backward 2.8e-14,
  `rosenblatt` 7.8e-16, `inverse_rosenblatt` 1.4e-15;
- against the CPU exact/adaptive paths, `hfunc1`/`hfunc2` agree to 3.6e-15,
  `logpdf` to 2e-14, and `hinv1`/`hinv2` round-trip to 4.4e-16;
- `torch.autograd.gradcheck` passes on CUDA for the h-functions, their
  inverses, the `Bicop` wrapper, and both vine transforms.

Thus CUDA and CPU torch agree to floating-point round-off for the default
float64 path; tolerance around 1e-12 is safe for forward values and 1e-10 for
implicit-function gradients on fitted copulas. CUDA does not promise bitwise
identity with CPU across devices; the CPU C++ bitwise guarantee remains
CPU-only.

## Cost

The torch h-functions are for differentiability and batched GPU execution, not
for replacing the CPU table path at a single point: the CPU table path evaluates
an h-function in 0.18 µs per point, while a torch point costs about 0.2–0.5 ms
on CPU (4 torch threads) or about 17–21 µs on CUDA at n=1000. The inverse costs
about 0.5–0.8 ms per point on CPU and about 70 µs on CUDA at n=1000. A fitted
vine costs one h-function pair per edge that feeds a later tree; at d=5,
`Vinecop.logpdf` takes about 1.4 s (CPU, 4 threads) vs 0.12 s (CUDA) for 1000
rows, and 0.75 s on CUDA for 10 000 rows.

Measured medians from `benchmarks/results/gpu_backend.jsonl` (d=5 fitted vine,
torch 2.14.1+cu130 on RTX 3080, 4 torch CPU threads; see
`benchmarks/gpu_backend.py` for the full table):

| operation | n | CPU | CUDA | CUDA speedup |
|---|---:|---:|---:|---:|
| pair `logpdf` | 1 000 | 0.0026 s | 0.0015 s | 1.7× |
| pair `logpdf` | 10 000 | 0.0064 s | 0.0014 s | 4.5× |
| pair `logpdf` | 100 000 | 0.0413 s | 0.0029 s | 14.3× |
| pair `logpdf` + backward | 1 000 | 0.0065 s | 0.0088 s | 0.7× |
| pair `logpdf` + backward | 10 000 | 0.0166 s | 0.0093 s | 1.8× |
| pair `hfunc1` | 1 000 | 0.199 s | 0.021 s | 9.4× |
| pair `hfunc1` | 10 000 | 2.31 s | 0.100 s | 23.1× |
| pair `hfunc1` | 100 000 | — | 0.933 s | — |
| pair `hinv1` | 1 000 | 0.454 s | 0.069 s | 6.5× |
| pair `hinv1` | 10 000 | — | 0.364 s | — |
| pair `hinv1` | 100 000 | — | 3.49 s | — |
| vine `logpdf` | 100 | 0.142 s | 0.073 s | 1.9× |
| vine `logpdf` | 1 000 | 1.41 s | 0.119 s | 11.9× |
| vine `logpdf` | 10 000 | — | 0.754 s | — |
| vine loglik + backward | 100 | 0.258 s | 0.099 s | 2.6× |
| vine `rosenblatt` | 100 | 0.184 s | 0.063 s | 2.9× |
| vine `inverse_rosenblatt` | 100 | 0.324 s | 0.271 s | 1.2× |

CPU torch operations scale per point and stay slow at large n; CUDA wins once
the batched work is large enough to amortise kernel launches (for the pair
`logpdf` at n≈10⁴, and much earlier for h-functions/inverses). Small batches
(n=100–1000) are dominated by launch overhead; CPU is comparable there.

## torchvinecopulib interop

`Vinecop.to_torchvinecopulib(num_step_grid=128, n_obs=...)` constructs a
`torchvinecopulib.VineCop` with the same R-vine structure (all `d-1` trees,
including independence edges and truncation), preserving its `.matrix` shape,
vertex sets and sampling order. Each fitted ATOMS8 pair copula is evaluated on
the uniform `num_step_grid × num_step_grid` grid in the ATOMS8 argument order
and written into the corresponding `torchvinecopulib.BiCop` density/CDF/h-
function buffers; h-function grids are cumulative integrals normalised row- or
column-wise. Because `torchvinecopulib` pair copulas are nonparametric grids,
the exported `log_pdf` is a bilinear interpolation of ATOMS8 density rather than
the exact formula: on a fitted d=5 vine at grid 128, interior-point log-density
differences are ≤1.6e-3 and mean ≤3e-4, while points near the corners can
differ by up to ~0.7 (mean over uniform data ~0.045); grid 256 reduces the
uniform-data mean to ~0.01. `sample` and the marginals work; the exported
object can be moved to CUDA with `.to("cuda")`.

This is intentionally a one-way export. The reverse direction is not
implemented: `torchvinecopulib.BiCop` stores TLL/fastKDE grid values and has no
ATOMS8 parameters to convert back. Its `.matrix` can be inspected, but mapping
it back into `atomvine` would require refitting ATOMS8 pair copulas to the
torchvinecopulib pseudo-observations, which is not part of this slice.
`torchvinecopulib` is imported lazily only inside `to_torchvinecopulib`, and is
available through the optional `interop` extra (`tests/test_torch_interop.py`
skips when it is not installed).

## Tests

`tests/test_torch_pair.py` checks:

- `logpdf` and `log_partition` against the CPU `Bicop`;
- `hfunc1` / `hfunc2` against the CPU exact h-functions, corner points included
  (1e-10 tolerance);
- the h-functions are normalised conditional CDFs (0 at 0, 1 at 1, increasing);
- `hinv1` / `hinv2` round-trip against both the torch and the CPU exact
  h-functions, and return 0 and 1 at the endpoints;
- `torch.autograd.gradcheck` for the h-functions and both inverses in their
  inputs and in `theta`, and for the `Bicop` wrapper;
- chunked evaluation matches unchunked;
- CUDA execution when a GPU is available, float32 parameters and the
  dtype-aware inverse tolerance, and rejection of unsupported parameter dtypes.

`tests/test_torch_vine.py` checks:

- the vine log-density against `Vinecop.logpdf`, for a full and a truncated
  vine, with stored and with recomputed normalisers;
- autograd against central finite differences, in the data and in the
  parameters;
- checkpointed and uncheckpointed evaluation agree in value and in gradient;
- independent edges hold no parameters, and an all-independent fit has zero
  density;
- `to_vinecop` keeps the parameters and the density;
- `rosenblatt` and `inverse_rosenblatt` against the CPU transforms for full and
  truncated vines, an all-independent identity check, and gradients against
  finite differences plus `torch.autograd.gradcheck`;
- CUDA execution of every above check when a GPU is available, float32 vines,
  and rejection of unsupported dtypes.

`tests/test_torch_interop.py` (optional, skipped without `torchvinecopulib`)
checks the `torchvinecopulib` export on CPU and CUDA, interior log-density
parity, sampling bounds and uniform margins, and truncated-vine export.

## Limitations / next steps

- `torchvinecopulib` interop is export-only and grid-approximate; reverse
  conversion/refitting is not implemented.
- Differentiable sampling is available through `inverse_rosenblatt`; there is
  no fused sampler kernel yet.
- The h-function inverses and `inverse_rosenblatt` support first derivatives
  only.
- The table-based reverse-mode design in `docs/design/differentiable-cpu.md`
  is the fast CPU path; it is not implemented, and on CPU the torch path is
  thousands of times slower than the tables.
- The `atomvine[torch]` extra is separate from `atomvine[gpu]`, though both need
  PyTorch.
