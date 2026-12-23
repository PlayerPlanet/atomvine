# Fast sampling

Status: implemented on `research/fast-sampling` (CPU core and `atomvine.torch.VineSampler`).
Numbers below: Intel Core Ultra 5 225 (10 cores, 6P + 4E, AVX2), NVIDIA RTX 5070 12 GB,
Linux, Python 3.12, torch 2.11 + CUDA 12.8, Triton 3.6, pyvinecopulib 1.0.1. Full tables:
`benchmarks/results/sampling.md` (raw: `sampling.jsonl`); batch timings:
`benchmarks/results/sampling_batch.txt` (an ad hoc log, without a checked-in reproducer).
Model: a vine fitted by atomvine to 2000 draws of `dgp.parametric_vine(d)` (random R-vine,
mixed parametric families); pyvinecopulib fitted on the same data with `tll` and with its
parametric families.

## What was slow

The old `Vinecop.inverse_rosenblatt` walked the vine in Python, one NumPy call per edge and
direction, each calling the core's scalar h-functions on a whole column, single-threaded.
Per point (one fitted copula, before any change):

| op | ns |
|---|---|
| `norm_quantile` | 22 |
| table `hfunc` (from u) | 100 |
| table `hinv` | 593 |

`hinv` dominated: a bisection over the 257 running nodes of the h-table followed by a
Newton polish whose stopping rule (step < 1e-15) sat below the interpolant's rounding noise,
so it averaged 34 iterations. The table layout (row-major per conditioning node, values
interleaved) made each bisection probe touch 8 cache lines (the 8-point Lagrange stencil in
the conditioning direction). Every hfunc/hinv also recomputed `norm_quantile` of its inputs.
pv-tll at d = 10, n = 1e5 took 0.33 s single-threaded; the old atomvine path 2.9 s.

## What changed (CPU)

1. **Normal scores carried through the vine.** The plan keeps both u and its clamped
   normal score z per slot; hfunc/hinv take z directly. hinv returns its result as a score
   (outside the table's clip only the sign matters), so `norm_quantile` is computed only
   where a slot's score is not already known.
2. **Table layout** changed to node-major structure-of-arrays (`tix(a, b) = b * NS + a`,
   value m at `+ m * MS`): the 8 stencil columns of one running node are contiguous.
3. **h-inverse.** A per-column float32 guide (64 levels, as in guide-table inversion,
   Chen & Asau 1974; Hörmann & Leydold 2003) gives the starting node; a branch-free check
   of a 3-interval window around it, a cubic Hermite interpolant of the *inverse* as the
   start, and two unguarded Newton steps accepted only if |f| ≤ 1e-9 · f'. Otherwise the
   general path (galloping search, bisection, safeguarded Newton stopping at |f| ≤ 4e-16 or
   step/bracket < 1e-14). Scalar hinv: 593 → 105 ns.
4. **AVX2 batch kernels** (`cpp/src/table_avx2.cpp`, runtime dispatch as for the fit
   kernels; `set_kernels("generic")` falls back): 4-lane hinv, hfunc and normal quantile
   (Wichura's AS241 with a vectorised accurate log). Lanes that fail a check take the scalar
   path. Per point: hinv 103 → 53 ns, hfunc 42 → 15 ns, quantile 28.6 → 2.9 ns.
5. **Compiled plans.** The vine recursion is compiled once per model in Python into a
   straight-line SSA program (hfunc1/2, hinv1/2 steps), slots are reused by linear-scan
   allocation, and `Vinecop.run_plan` executes it in C++ over row blocks
   (`clamp(n / 2T, 1024, 16384)` rows, a multiple of 4) in parallel. Independence edges are
   aliased away. `rosenblatt`, `inverse_rosenblatt`, `simulate`, `sample` take
   `num_threads` (default 0 = all); `Bicop.hfunc*/hinv*/simulate` take `num_threads`
   (default 1, as before).

## What changed (GPU)

`atomvine.torch.VineSampler(vines, device, dtype, backend)` exports the core's h-tables
to the device, groups the plan's steps into dependency levels and runs one
fused Triton launch per step type and level; each program evaluates its step on 128 rows in
registers (stencil, bisection over the 256 panels, quintic panel, safeguarded Newton,
libdevice `normcdf`/`normcdfinv`). A list of vines with the same structure (different
parameters) is run as one batch: the launch grid covers every model. `backend="torch"` is a
pure-torch version of the same algorithm (CPU or GPU), used as the test reference and
fallback. float32 tables and arithmetic are optional.

## Measured speedups

`inverse_rosenblatt` (= `simulate` minus the RNG), seconds; old atomvine had no thread
option (single-threaded walk):

| d | n | old | new 1T | new 10T | pv-tll 1T | pv-tll 10T | pv-param 10T | GPU fp64 | GPU fp32 |
|---|---|---|---|---|---|---|---|---|---|
| 2 | 1e6 | 0.58 | 0.064 | 0.017 | 0.062 | 0.019 | 0.117 | 0.016 | 0.0013 |
| 5 | 1e6 | 6.6 | 0.90 | 0.24 | 0.68 | 0.20 | 5.85 | 0.18 | 0.013 |
| 10 | 1e5 | 2.89 | 0.42 | 0.127 | 0.33 | 0.077 | 1.94 | 0.089 | 0.0070 |
| 10 | 1e6 | 28.8 | 4.15 | 1.20 | 3.36 | 0.91 | 19.6 | 0.73 | 0.055 |
| 20 | 1e5 | 11.3 | 1.61 | 0.55 | 1.50 | 0.38 | 7.71 | 0.29 | 0.026 |
| 20 | 1e6 | (113 predicted) | 17.2 | 4.75 | 14.9 | 3.97 | - | 2.75 | 0.20 |

- CPU vs the old path: across the full `sampling.md` table the inverse is 5.5–9.8× faster
  single-threaded and 13.5–34× faster with 10 threads; the smallest rows (n = 1e4) are at the
  low end.
- CPU vs pyvinecopulib: at equal threads the inverse ranges from slightly faster than `tll`
  (e.g. d = 2, n = 1e4, 10T: 0.42 vs 0.46 ms) to about 2.8× slower (d = 10, n = 1e4, 10T:
  22.1 vs 7.99 ms; d = 20, n = 1e5, 10T: 0.545 vs 0.382 s). `tll` interpolates a coarse grid,
  which is cheaper per point; its accuracy was not compared here. Against pyvinecopulib's
  parametric families at 10 threads the inverse is 3.3–24× faster across the table: 3.3× at
  d = 2, n = 1e4, 8.9–16× for d = 10–20, and 24× at d = 5, n = 1e5–1e6. The forward
  `rosenblatt` is faster than `tll`: d = 20, n = 1e5: 0.70 s vs 1.69 s (1T), 0.24 s vs 0.41 s
  (10T).
- `Bicop.simulate`, n = 1e6: 0.58 s → 0.145 s (1T), 0.032 s (10T); pv-tll 0.069 s.
- GPU float64 (consumer GPU, fp64 at 1/64 rate): 1.6× the 10-thread CPU at d = 10, n = 1e6
  and 1.7× at d = 20. GPU float32 is 18–24× the 10-thread CPU at d = 10–20, n ≥ 1e5 and
  15–20× pv-tll at d = 5–20, n = 1e6; for small n or d the gap is smaller (e.g. d = 2,
  n = 1e4: 2.3× CPU and 2.6× pv-tll; d = 10, n = 1e4: 11.5× CPU and 4.2× pv-tll), but see
  accuracy.
- Many models at once (d = 10, n = 1e5 each, 16 same-structure vines with perturbed
  parameters): CPU 10T sequential 2.12–2.15 s in the raw batch log; GPU fp64 1.17 s
  (73 ms/model vs 86 ms alone); GPU fp32 0.087 s (5.4 ms/model). Device setup (table build +
  export) in that log is 2.44 s in fp64 and 9.06 s in fp32 for 16 models, and is not included
  in the transform times.
- Setup: the h-tables (≈ 2.4 MB per direction, built on the CPU, ≈ 6 ms per copula per
  thread) are built on the first transform of a model, as before; d = 10: 0.12 s with 10
  threads, 0.22 s with 1 (old code, all threads: ≈ 0.1 s; the guide build and the
  layout scatter add ≈ 20–30%). The GPU sampler additionally copies them (d = 20: 621 MB
  in fp64, 310 MB in fp32).

## Accuracy

- CPU, new vs old outputs on 20 000 rows (same model): max |Δx| 2.4e-15 (d = 2), 4.5e-13
  (d = 5), 9.6e-13 (d = 10), 6.9e-12 (d = 20). Round trip |R(R⁻¹(w)) − w| ≤ 5e-12.
  Differences come from flat (ill-conditioned) regions of h, where |Δx| ≈ |Δp| / h' with
  |Δp| ≈ 1e-16; single-copula hinv agrees with the old one to 1e-15, up to 5e-8 where the
  conditional CDF is flat to 1e-9.
- Against the exact (quadrature) h-function: |h_exact(hinv(p)) − p| ≤ 5e-11, the table's
  own accuracy, unchanged.
- AVX2 vs generic kernels: ≤ 1e-14 in u on the benchmark test data (tests use 1e-12). Crafted
  extreme-tail inputs (values at 0, 1, and the 1e-12 clamp boundaries) can amplify their
  composed inverse difference to about 3e-12 through flat regions; vector quantile 1.8e-15
  relative.
- Results do not depend on the thread count (blocks are multiples of 4 rows, so each row
  takes the same SIMD or scalar path).
- GPU float64 vs CPU: max 1.7e-12, median 3e-16 (d = 20). Tests: 1e-10.
- GPU float32 vs CPU: median 1.5e-7, 99.9% quantile 2e-5, max 5e-2 (d = 20). The tail is
  the upper tail of h (p near 1), where float32 cannot resolve 1 − p and adjacent table
  nodes coincide; errors compound through the trees. Good enough for Monte Carlo
  estimates of moderate quantities; not for tail-dependence work or for round trips.

## What did not work

- 256-row blocks for the plan: slower than whole columns, as each block cycles through
  every edge's 2.4 MB tables; adaptive 1–16k-row blocks fixed it.
- The first fast-path variant checked only the guide's own interval; it missed too often
  (bracket off by one node) and fell back. The 3-interval window fixed it.
- Mixed precision for the GPU fp64 inverse (float32 bisection, float64 bracket check and
  polish): no measurable gain (memory-bound gather, not fp64 arithmetic) and, as written,
  wrong results in the upper tail; removed.
- Triton turns Python float constants into fp32 literals: inexact constants (Lagrange
  denominators, Φ(−3.5), tolerances) silently lost 1e-5 accuracy until passed as a device
  tensor.
- The AVX2 `vlog4` already used by the fit kernels is not accurate enough for the quantile
  (1e-12); the sampler has its own accurate vector log.

## Open questions

- A vector `norm_cdf` (10–15 of the 53 ns per AVX2 hinv) would close most of the gap to
  pv-tll single-threaded.
- Thread scaling (3.5× on 10 threads, 6P+4E cores) is a little below pv-tll's (3.7×): table reads
  are the bottleneck; float32 tables on the CPU would halve them.
- Building only the table directions the plan uses (forward and inverse plans use ≈ 60% of
  2 × edges at d = 10–20) would cut setup by ~40%.
- Building tables on the GPU (for many models) instead of exporting them.
- fp32 with an fp64 final polish against fp64 tables only in the last tree.
- `benchmarks/sampling.py` times the CPU `rosenblatt` only up to n = 1e5 (the input is the
  n ≤ 1e5 inverse output); pyvinecopulib and the GPU up to 1e6.

## References

- K. Aas, C. Czado, A. Frigessi, H. Bakken (2009). Pair-copula constructions of multiple
  dependence. *Insurance: Mathematics and Economics* 44(2). (Sampling algorithms for C- and
  D-vines.)
- J. Dißmann, E. C. Brechmann, C. Czado, D. Kurowicka (2013). Selecting and estimating regular
  vine copulae and application to financial returns. *CSDA* 59.
- H. Joe (2014). *Dependence Modeling with Copulas*, ch. 6 (R-vine simulation via the vine
  array). C. Czado (2019). *Analyzing Dependent Data with Vine Copulas*, ch. 6.
- T. Nagler, T. Vatter: vinecopulib / pyvinecopulib (C++ R-vine library; inverse Rosenblatt
  with numerical h-inverses on interpolation grids for `tll`).
- T. Cheng et al. (2025). Vine copulas as differentiable computational graphs
  (torchvinecopulib). arXiv:2506.13318.
- M. J. Wichura (1988). Algorithm AS 241: the percentage points of the normal distribution.
  *Applied Statistics* 37(3).
- H. C. Chen, Y. Asau (1974). On generating random variates from an empirical distribution.
  *AIIE Transactions* 6(2). (Guide tables.)
- W. Hörmann, J. Leydold (2003). Continuous random variate generation by fast numerical
  inversion. *ACM TOMACS* 13(4). (Hermite interpolation of the inverse CDF.)
- P. Tillet, H. T. Kung, D. Cox (2019). Triton: an intermediate language and compiler for
  tiled neural network computations. *MAPL 2019*.
