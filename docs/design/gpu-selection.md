# GPU-assisted structure selection

Status: experimental, shipped as the optional `atomvine[gpu]` extra. CUDA is
validated against the C++ reference on the benchmark grid below; the CPU core
remains the reference implementation and the default.

## Scope

`atomvine.gpu` moves the expensive part of Dissmann selection to batched
PyTorch kernels, all the way to the last tree by default. For each level the
selector:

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

The fixed ATOMS8 model constants, the h-function grid constants and the
rank-indexed sufficient-statistics tables depend only on the model and `n`.
They are cached per device (and `n`/dtype) instead of being copied from NumPy
at every level or every selection. Eager atom chunks evaluate their actual
length; only the compiled path pads a tail chunk to a fixed shape. This removed
roughly sevenfold redundant atom work at `d=20` (where trees above the first
have far fewer candidate pairs than the default `chunk_pairs=128`).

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

## Precision and tolerance policy

The Newton objective and gradient are float64. The sufficient-statistics
gathers default to float32, the Hessian Gram matrix is evaluated in float32, and
the grid evaluation is float64. This mirrors the C++ path, which stores a
float32 feature grid and accumulates pair statistics in double. A float32
*objective* is deliberately not supported: its ~1e-6 noise floor equals the
default `grad_tol`, so Newton stalls. The `--stat-dtype fp64` switch is useful
for checking the effect of the data-pass precision.

The v0.2.0 bitwise-reproducibility guarantee remains CPU-only: CUDA reductions,
the float32 data pass and GPU ordering can differ from the C++ core and between
GPU architectures. On the RTX 3080 benchmark (d=5, 10, 20; n=10³, 10⁴, 10⁵)
the GPU selector matched the CPU edge sets and independence decisions in every
case. Observed differences against `Vinecop.from_data` with the default float32
data pass are bounded by the following tolerances (tests use the looser
bounds):

| quantity | observed maximum | documented tolerance |
|---|---:|---:|
| per-edge parameters, max abs | 1.6e-4 | 5e-4 |
| per-edge log-normalizer | 5.1e-6 | 1e-4 |
| per-edge mean log-likelihood | 4.2e-7 | 1e-5 |
| per-row vine `logpdf`, max abs | 1.8e-4 (benchmark), 1.1e-3 (corner-heavy probe at n=1000) | 5e-3 |
| per-row vine `logpdf`, mean abs | 1.2e-5 | 2e-5 |

`stat_dtype="float64"` reduces the parameter drift by roughly 2–3× and the
mean log-density drift by roughly 3–4× at about 2–2.5× the atom-pass cost; it
does not change the Hessian Gram precision and is not bitwise identical either.
Treat these bounds as GPU/version-specific measurements rather than a
cross-hardware guarantee.

## Compile policy

`torch.compile` is opt-in (`compile=True` / `--compile`). The atom kernel
gathers its pair columns outside the compiled function, so its input shape is
fixed by `(chunk, n)` and does not specialise on each tree's node count; with
`compile=True` the tail chunk is padded so a selection compiles once rather
than once per tail length.

Measured on the RTX 3080 with torch 2.14.1+cu130:
- A cold Triton/Inductor cache compiles the atom kernel in about 14.6–17.1 s at
  `d=20, n=100 000`.
- With a warm disk cache a fresh process still spends about 2.3–3.5 s in the
  compile stage before the first selection.
- Once warm, the compiled atom pass takes about 0.057 s versus 0.085 s eager at
  `d=20, n=100 000`, but the complete selection is 0.409 s versus 0.386 s eager:
  the atom pass is not yet the dominant cost at this size, so compile is a net
  loss for a single selection. It pays off for large `d`/large `n` repeated runs
  (bootstraps, model search), where the atom pass dominates.
- `dynamic=False` remains the default and fastest first-call choice;
  `dynamic=True` and `mode="reduce-overhead"` were slower in earlier sweeps.

Compiled and eager selections produced identical edge sets on the test and
benchmark data; the compiled atom kernel differs by round-off (`max |dtheta|`
about 6.5e-5 at `d=20, n=100 000`), inside the tolerance above.

## Speed

Reproduce with:

```bash
python benchmarks/gpu_backend.py --out benchmarks/results/gpu_backend.jsonl
python benchmarks/gpu_backend.py --report benchmarks/results/gpu_backend.jsonl
```

The table below is from `benchmarks/results/gpu_backend.jsonl` (3 repetitions
for CUDA and C++ on each case, median seconds): RTX 3080 / i5-12600K,
torch 2.14.1+cu130, CUDA 13.0, driver 580.196.11, 8 CPU threads for
`Vinecop.from_data`, 4 torch CPU threads. `torch CPU` is the same
`GpuSelector` code running on `device="cpu"`, timed with one repetition (the
CPU fallback is for correctness/debugging, not speed). The host was shared with
other jobs during the run; absolute CPU numbers vary slightly with load.

| d | n | CUDA | C++ CPU | CUDA speedup | torch CPU fallback |
|---:|---:|---:|---:|---:|---:|
| 5 | 1 000 | 0.032 s | 0.044 s | 1.35× | 0.091 s |
| 5 | 10 000 | 0.039 s | 0.042 s | 1.09× | 0.102 s |
| 5 | 100 000 | 0.039 s | 0.116 s | 2.98× | 0.421 s |
| 10 | 1 000 | 0.086 s | 0.107 s | 1.24× | 0.222 s |
| 10 | 10 000 | 0.088 s | 0.126 s | 1.43× | 0.341 s |
| 10 | 100 000 | 0.120 s | 0.404 s | 3.37× | 2.198 s |
| 20 | 1 000 | 0.212 s | 0.396 s | 1.87× | 0.819 s |
| 20 | 10 000 | 0.226 s | 0.525 s | 2.32× | 1.455 s |
| 20 | 100 000 | 0.382 s | 1.523 s | 3.99× | 11.253 s |

At `d=20, n=100 000` the CUDA stage split is: atom stats 0.085 s, Newton
0.129 s, h interpolation 0.061 s, re-rank 0.039 s, Hermite stats 0.030 s,
h tables 0.013 s, rank columns 0.005 s, host sync/MST 0.003 s. The GPU is not a
win at very small `d` or `n`; the crossover here is around `d=10–20` depending
on `n`. Before the padding and constant-copy fixes, a local probe of the same
`d=20, n=100 000` case took about 0.92 s (atom stats 0.53 s, h tables 0.037 s);
the optimized path is about 2.4× faster. The CPU torch fallback is most
sensitive to torch's CPU thread setting: too many intra-op threads can
oversubscribe a shared machine and make it much slower, so use about 4–8
threads (the benchmark script defaults to 4).

## Validation

The test suite compares the GPU selector with full-depth
`Vinecop.from_data(...)` on Gaussian AR(1) samples on both CPU-torch and CUDA:
selected edge sets and independence decisions must match at every tree and the
`logpdf` of the converted vine must agree with the CPU reference within the
tolerances above. `tests/test_gpu_selection.py` covers full-depth and truncated
selection, mixed independent/dependent data, the CPU fallback on numerically
tied structures, validation of unsupported devices/dtypes, float32/float64
stat-dtype tolerance on CUDA, and an optional compiled-kernel check
(`ATOMVINE_TEST_COMPILE=1`). The benchmark script additionally checks parity on
the full 3×3 grid of `d` and `n` above and records the raw differences in
`benchmarks/results/gpu_backend.jsonl`.

## Limitations

- Selection still materialises `O(n d)` rank columns and `O(n)` statistics per
  candidate and level; there is no memory guard. Very large `n d` can exhaust
  device memory.
- Numerically tied candidate weights can lead to an incomplete structure; the
  default CPU fallback handles that case, at CPU cost.
- The selector needs at least 10 observations, like `Vinecop.from_data`.
- CUDA is recommended. The CPU fallback through the same code works and is
  useful for tests and machines without a GPU, but it is not faster than the
  C++ core and is sensitive to torch intra-op thread count.
- `torch.compile` is optional and lazily initialised; its first-call cost is
  measured above. Eager execution does not pad atom chunks (the compiled path
  pads to keep one graph per selection).
- `SelectionResult.to_vinecop` uses the whole selected structure, including
  any independence completion. `Vinecop.matrix` is therefore valid for the
  result.
- This package is the batched selection backend; the differentiable
  `atomvine.torch` logpdf/h-function API lives in its own module.

## Provenance

This package started as the levels 0→1 prototype recovered from the session log
in commit `2337da7`; it is now generalized to the full tree sequence and
validated on CUDA. The raw recovered files remain in that commit's history. The
prototype itself was never committed at the time.
