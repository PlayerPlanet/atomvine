# GPU-assisted structure selection

Status: experimental, shipped as the optional `atomvine[gpu]` extra.

## Scope

`atomvine.gpu` moves the expensive part of Dissmann selection to batched
PyTorch kernels, all the way to the last tree by default. The CPU core remains
the reference implementation and the default.

For each level the selector:

1. ranks each column with the same 32-bit quantised key as `cpp/src/vine.cpp`;
2. evaluates the 44 Hermite sufficient statistics as one GEMM over
   rank-gathered blocks of the shared feature table;
3. evaluates the 8 atom sufficient statistics with a chunked gather and 12
   joint logs per observation;
4. fits every candidate pair with a batched damped Newton solve, using one
   GEMM against a precomputed outer-product basis for the Hessian;
5. keeps a maximum spanning tree on the fitted mean log-likelihood;
6. decides per edge between the fit and independence (AIC, BIC or loglik);
7. builds the h-function tables of the chosen edges, interpolates them, and
   re-ranks the transformed columns for the next tree.

The transformed columns are rank arrays, not the raw uniform values, exactly as
in `cpp/src/vine.cpp`: each level uses `u_of[rank]` as the h-function input and
re-ranks the two outputs. That keeps memory at two rank columns per node instead
of storing the full data through the sequence. Trees above an explicit
`max_trees` truncation are completed with independence edges so the result is a
valid `atomvine.Vinecop`.

## API

```python
import atomvine as av
from atomvine.gpu import GpuSelector

u = av.to_pseudo_obs(x)
selector = GpuSelector(
    device="cuda",       # None: CUDA if available, else CPU
    stat_dtype="float32",# sufficient-statistics gathers
    max_trees=None,      # None: all d-1 trees; or truncate
    selection_criterion="aic",
    fallback="cpu",      # or "raise" for strict GPU-only behaviour
    compile=False,       # opt in for repeated runs; see below
)
result = selector.select(u)
vine = result.to_vinecop()
```

`result.trees` holds `dim - 1` trees of `GpuEdge`; `result.metrics` holds stage
timings, candidate-fit counts, Newton iterations and Cholesky failures.
Independence is decided during selection, before the next tree is transformed,
so `to_vinecop()` uses the recorded decisions; passing a different criterion is
an error. `"loglik"` keeps every fitted edge.

The tree-by-tree greedy MST is not guaranteed to produce a valid R-vine when
candidate weights are numerically tied (typically among nearly independent
variables). The selector rejects such a continuation rather than emitting an
invalid vine; with the default `fallback="cpu"` it then reruns
`Vinecop.from_data` and marks `SelectionResult.fallback`. Use
`fallback="raise"` to see the structural error instead.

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

## Speed

Measured on the RTX 3080 / 10-core workstation, torch 2.11+cu128, `compile=False`
(the default), against `Vinecop.from_data(..., num_threads=8)`. Full-depth
selection, after a warm CUDA context:

| d | n | GPU | CPU | speedup |
|---:|---:|---:|---:|---:|
| 10 | 1 000 | 0.13 s | 0.10 s | 0.8× |
| 10 | 10 000 | 0.15 s | 0.09 s | 0.6× |
| 20 | 1 000 | 0.25 s | 0.28 s | 1.1× |
| 20 | 10 000 | 0.28 s | 0.37 s | 1.3× |
| 50 | 10 000 | 0.83 s | 2.34 s | 2.8× |
| 100 | 10 000 | 2.32 s | 9.28 s | 4.0× |
| 50 | 100 000 | 3.26 s | 5.07 s | 1.6× |
| 100 | 100 000 | 10.4 s | 20.4 s | 2.0× |

At `d=100, n=100 000` the full-depth stage split is atom stats 4.3 s, Hermite
stats 1.9 s, h interpolation 1.4 s, re-rank 1.4 s, Newton 1.3 s, with 9801
candidate fits. Truncating to two trees at the same size is 1.8 s GPU versus
8.6 s CPU, so the shallow-tree case benefits far more; deep levels have small
candidate batches and are dominated by per-level Python/kernel-launch overhead.
The GPU is not a win at small `d` (`d ≲ 20` at these sizes).

## Validation

The test suite compares the GPU selector with full-depth
`Vinecop.from_data(...)` on Gaussian AR(1) samples: the selected edge sets must
match at every tree and the `logpdf` of the converted vine must agree with the
CPU vine to a small tolerance. The prototype's full-size two-tree run at
d=100, n=100 000 produced identical edge sets and `max |dtheta| = 2.1e-4`,
`max |dA| = 2.1e-5`, `max |dll| = 1.0e-7` against the C++ core. The cleaned-up
module reproduces the same two-tree edge sets; against
`Vinecop.from_data(trunc_lvl=2)` the per-row `logpdf` difference is at most
1.9e-4. Do not expect bitwise identity: CUDA reductions and the fp32 data pass
are allowed to differ. The v0.2.0 bitwise-reproducibility guarantee remains
CPU-only.

## Limitations

- Selection still materialises `O(n d)` rank columns and `O(n)` statistics per
  candidate and level; there is no memory guard. Very large `n d` can exhaust
  device memory.
- Numerically tied candidate weights can lead to an incomplete structure; the
  default CPU fallback handles that case, at CPU cost.
- The selector needs at least 10 observations, like `Vinecop.from_data`.
- CUDA is recommended. The CPU fallback works and is useful for tests, but it
  is not faster than the C++ core.
- `torch.compile` is optional and lazily initialised. The atom kernel pads its
  last chunk to a fixed shape so a run compiles once, not once per tail size.
- `SelectionResult.to_vinecop` uses the whole selected structure, including
  any independence completion. `Vinecop.matrix` is therefore valid for the
  result.
- This is still a batched ATOMS8 selection backend, not the differentiable
  `atomvine.torch` logpdf/h-function API from issue #4.

## Provenance

This package started as the levels 0→1 prototype recovered from the session log
in commit `2337da7`; it is now generalized to the full tree sequence. The raw
recovered files remain in that commit's history. The prototype itself was never
committed at the time.
