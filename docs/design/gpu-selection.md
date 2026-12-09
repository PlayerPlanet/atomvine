# GPU-assisted structure selection

Status: experimental, shipped as the optional `atomvine[gpu]` extra.

## Scope

`atomvine.gpu` moves the expensive part of Dissmann selection for the first one
or two trees to batched PyTorch kernels. The CPU core remains the reference
implementation and the default.

For each level the selector:

1. ranks each column with the same 32-bit quantised key as `cpp/src/vine.cpp`;
2. evaluates the 44 Hermite sufficient statistics as one GEMM over
   rank-gathered blocks of the shared feature table;
3. evaluates the 8 atom sufficient statistics with a chunked gather and 12
   joint logs per observation;
4. fits every candidate pair with a batched damped Newton solve, using one
   GEMM against a precomputed outer-product basis for the Hessian;
5. keeps a maximum spanning tree on the fitted mean log-likelihood;
6. builds the h-function tables of the chosen edges, interpolates them, and
   re-ranks the transformed columns for the next tree.

Trees above the fitted depth are completed with independence edges so the result
is a valid truncated `atomvine.Vinecop`. The completion is structural only; its
pair copulas are independence, as in the CPU path above `trunc_lvl`.

## API

```python
import atomvine as av
from atomvine.gpu import GpuSelector

u = av.to_pseudo_obs(x)
selector = GpuSelector(
    device="cuda",       # None: CUDA if available, else CPU
    stat_dtype="float32",# sufficient-statistics gathers
    max_trees=2,         # 1 or 2
    compile=False,       # opt in for repeated runs; see below
)
result = selector.select(u)
vine = result.to_vinecop("aic")
```

`result.trees` holds `dim - 1` trees of `GpuEdge`; `result.metrics` holds stage
timings, candidate-fit counts, Newton iterations and Cholesky failures.
`to_vinecop` applies the same AIC/BIC independence rule as the CPU selector
(`"loglik"` keeps every fitted edge).

The command line wrapper is `atomvine-gpu` or `python -m atomvine.gpu`:

```bash
atomvine-gpu --d 100 --n 100000 --compare-cpu
```

## Precision policy

The Newton objective and gradient are float64. The sufficient-statistics
gathers default to float32, the Hessian Gram matrix is evaluated in float32, and
the grid evaluation is float64. This mirrors the C++ path, which stores a
float32 feature grid and accumulates pair statistics in double. A float32
*objective* is deliberately not supported: its ~1e-6 noise floor equals the
default `grad_tol`, so Newton stalls. The `--stat-dtype fp64` switch is useful
for checking the effect of the data-pass precision.

## Compile policy

`torch.compile` is opt-in (`compile=True` / `--compile`). On the torch
2.11.0+cu128 and 2.14.1+cu130 installations used here, the first compiled call
in a fresh process costs about 3–6 s: roughly 2–3 s to create the
`torch.compile` wrapper and initialise Dynamo/Inductor, then a few seconds for
the first graph, even with a warm Inductor/Triton disk cache. The eager atom
pass at d=100, n=100 000 is only about 1.0 s, so compile is a net loss for a
single selection. Once warm, the compiled atom pass is about 64 ms.

The original prototype reported a 0.59 s compile stage on torch 2.15+cu132,
but it created the `torch.compile` wrapper at module import, outside the timed
stage, and used a different Triton version. That number is not comparable.
For repeated selection (bootstraps, model search), `compile=True` pays off
after a handful of calls.

`dynamic=False` is the best first-call configuration in the sweep;
`dynamic=True` was 2–4× slower, and `mode="reduce-overhead"` was slower still.
Keep the atom columns contiguous: the original strided column slices cost
8.5 s to compile on torch 2.11 and 21 s on 2.14, versus 4.0 s and 2.1 s for
contiguous chunks.

## Validation

The test suite compares the GPU selector with `Vinecop.from_data(...,
trunc_lvl=2)` on a Gaussian AR(1) sample: the selected edge sets must match and
the `logpdf` of the converted vine must agree with the CPU vine to a small
tolerance. The full-size prototype run at d=100, n=100 000 produced identical
tree-0/tree-1 edge sets and `max |dtheta| = 2.1e-4`, `max |dA| = 2.1e-5`,
`max |dll| = 1.0e-7` against the C++ core. The cleaned-up module reproduces the
same edge sets at that size; against `Vinecop.from_data(trunc_lvl=2)` the
per-row `logpdf` difference is at most 1.9e-4. Do not expect bitwise identity:
CUDA reductions and the fp32 data pass are allowed to differ. The v0.2.0
bitwise-reproducibility guarantee remains CPU-only.

## Limitations

- Only the first two trees are fitted on the GPU. Deeper trees are future work;
  they would need the transformed uniform columns carried through each level,
  not just their ranks.
- The selector needs at least 10 observations, like `Vinecop.from_data`.
- CUDA is recommended. The CPU fallback works and is useful for tests, but it
  is not faster than the C++ core.
- `torch.compile` is optional and lazily initialised. The atom kernel pads its
  last chunk to a fixed shape so a run compiles once, not once per tail size.
- `SelectionResult.to_vinecop` uses the whole selected structure, including
  the independence completion. `Vinecop.matrix` is therefore valid for the
  result.

## Provenance

This package is the cleaned-up form of the levels 0→1 prototype recovered from
the session log in commit `2337da7`; the raw recovered files remain in that
commit's history. The prototype itself was never committed at the time.
