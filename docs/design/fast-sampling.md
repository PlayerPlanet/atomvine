# Fast sampling (CPU and GPU)

Status: the CPU core is implemented on branch `v03/fast-sampling-cpu`; the batched GPU
sampler `atomvine.torch.VineSampler` is implemented on branch `v03/gpu-sampling` on top of
it and the v0.3.0 torch stack (#4).

CPU numbers below: Intel Core Ultra 5 225 (10 cores, 6P + 4E, AVX2), Linux, Python 3.12,
pyvinecopulib 1.0.1. Full tables: `benchmarks/results/sampling.md` (raw:
`sampling.jsonl`). Model: a vine fitted by atomvine to 2000 draws of
`dgp.parametric_vine(d)` (random R-vine, mixed parametric families); pyvinecopulib
fitted on the same data with `tll` and with its parametric families.

GPU numbers: NVIDIA GeForce RTX 3080 10 GB (68 SMs, fp64 at 1/64 fp32 rate), Intel Core
i5-12600K (16 logical CPUs), Linux, Python 3.12.3, torch 2.14.1+cu130, CUDA 13.0, Triton
3.8.0, driver 580.196.11. Full tables: `benchmarks/results/sampling_gpu.md` (raw:
`sampling_gpu.jsonl`). That run shared the host with concurrent CPU benchmarks (load
average ~10), so its CPU wall times are inflated and noisy; GPU device times are unaffected.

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
   (default 1, as before). The generic paths remain portable and work on all platforms.

## Measured speedups (CPU)

`inverse_rosenblatt` (= `simulate` minus the RNG), seconds; old atomvine had no thread
option (single-threaded walk):

| d | n | old | new 1T | new 10T | pv-tll 1T | pv-tll 10T | pv-param 1T | pv-param 10T |
|---|---|---|---|---|---|---|---|---|
| 2 | 1e6 | 0.58 | 0.064 | 0.017 | 0.062 | 0.019 | 0.49 | 0.12 |
| 5 | 1e6 | 6.6 | 0.90 | 0.24 | 0.68 | 0.20 | 25.1 | 5.85 |
| 10 | 1e5 | 2.89 | 0.42 | 0.127 | 0.33 | 0.077 | 8.39 | 1.94 |
| 10 | 1e6 | 28.8 | 4.15 | 1.20 | 3.36 | 0.91 | - | 19.6 |
| 20 | 1e5 | 11.3 | 1.61 | 0.55 | 1.50 | 0.38 | 31.8 | 7.71 |
| 20 | 1e6 | (113 predicted) | 17.2 | 4.75 | 14.9 | 3.97 | - | - |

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
- Setup: the h-tables (≈ 2.4 MB per direction, built on the CPU, ≈ 6 ms per copula per
  thread) are built on the first transform of a model, as before; d = 10: 0.12 s with 10
  threads, 0.22 s with 1 (old code, all threads: ≈ 0.1 s; the guide build and the
  layout scatter add ≈ 20–30%).

## Accuracy (CPU)

- CPU, new vs old outputs on 20 000 rows (same model): max |Δx| 2.4e-15 (d = 2), 4.5e-13
  (d = 5), 9.6e-13 (d = 10), 6.9e-12 (d = 20). Round trip |R(R⁻¹(w)) − w| ≤ 5e-12.
  Differences come from flat (ill-conditioned) regions of h, where |Δx| ≈ |Δp| / h' with
  |Δp| ≈ 1e-16; single-copula hinv agrees with the old one to 1e-15, up to 5e-8 where the
  conditional CDF is flat to 1e-9.
- Against the exact (quadrature) h-function: |h_exact(hinv(p)) − p| ≤ 5e-11, the table's
  own accuracy, unchanged.
- AVX2 vs generic kernels: ≤ 1e-14 in u on the benchmark test data; tests use 1e-11 to
  allow for MSVC/FMA rounding differences across platforms. Crafted extreme-tail inputs
  (values at 0, 1, and the 1e-12 clamp boundaries) can amplify their composed inverse
  difference to about 3e-12 through flat regions; vector quantile 1.8e-15 relative.
- Results do not depend on the thread count (blocks are multiples of 4 rows, so each row
  takes the same SIMD or scalar path).

## What changed (GPU)

`atomvine.torch.VineSampler(vines, device, dtype, backend)` exports the core's node-major
h-tables (`export_tables`, `table_layout`) to the device and runs the compiled SSA program of
`_Sampler.program` grouped by dependency level: each level is one Triton launch per step type,
each program evaluates one step on a block of rows in registers. A list of same-structure vines
runs as one batch (model `k` uses table slice `k`). `backend="torch"` is the reference/fallback;
`backend="auto"` picks Triton on CUDA. `dtype=torch.float64` evaluates the tables as the CPU
core does; `torch.float32` halves table storage and bandwidth. Sink4 vines are rejected (they
have no table export); ATOMS8-only vines are supported.

Optimisations that mattered on RTX 3080:

1. **1-D kernels with unrolled 8-node stencils.** Keeping stencil weights and table values as
   per-row 1-D vectors (one row per thread; two rows/thread in fp64) avoids Triton placing the
   8 Lagrange lanes across threads in a 2-D `[BLOCK, 8]` layout. That layout caused ~1000
   `SHFL` instructions, replicated per-row arithmetic and 255-register fp64 spills (272 B
   stack) in the inverse kernel. The 1-D rewrite uses 48 (fp32) / 80 (fp64) registers with no
   spills; at d = 10, n = 1e6 the inverse plan's kernel time fell from ~0.8 s (fp64) / ~55 ms
   (fp32, including its forward steps) to ~0.16 s / ~21 ms.
2. **Logit-spaced inverse guides.** A 64-level guide per table is built on the GPU from the
   exported h-table nodes at `p_j = sigmoid(-10 + 20 j / 64)`, interpolated in `logit(p)` and
   combined with the same Lagrange weights. A uniform-p guide missed ~3% of rows in the tails,
   so almost every 128-row block ran the bisection fallback; logit spacing cuts interior misses
   to ~4e-5–8e-5.
3. **Sparse guide check.** Load the two panel endpoints at the guide's floor; only rows outside
   them fetch a neighbouring node (masked loads, no branch). This covers the ±1-node guide
   error and cuts inverse 4-node window loads to ~2 stencils in the common case.
4. **Rare fallback and tails.** The fallback computes `p_L`, `p_R` only for flagged rows and runs
   the 8-step bisection only when an interior miss exists (tail rows skip it). The forward kernel
   masks the two closed-form tail stencils (~0.05% of rows); a dynamic block branch for them was
   slower than masked loads because of the barrier.
5. **Device-side reuse and launch geometry.** Schedule ops, remap indices, constants, input-score
   indices and output indices are cached on the device; model tables are copied from one
   contiguous host buffer instead of one transfer per edge. fp32 uses 4 warps x 128 rows; fp64
   uses 2 warps x 128 rows (two rows/thread for ILP, 166 registers, no spills).

## Measured speedups (GPU)

`inverse_rosenblatt`, seconds on the RTX 3080 host (device-to-device; full grid in
`benchmarks/results/sampling_gpu.md`). CPU is the 4-thread C++ plan on the shared host;
the saved CPU times are upper bounds (an earlier quieter measurement of d = 10, n = 1e6 4T was
1.9 s, giving 12x fp64 / 90x fp32 rather than the table's 30x / 231x).

| d | n | CPU 4T | GPU fp64 | GPU fp32 | speedup fp64 | speedup fp32 |
|---|---|---|---|---|---|---|
| 2 | 1e6 | 44.6 ms | 3.68 ms | 0.60 ms | 12x | 74x |
| 5 | 1e6 | 0.329 s | 37.1 ms | 4.82 ms | 8.9x | 68x |
| 10 | 1e6 | 4.90 s | 164 ms | 21.2 ms | 30x | 231x |
| 20 | 1e6 | 6.24 s | 583 ms | 78.9 ms | 10.7x | 79x |

- Throughput at d = 10, n = 1e6: GPU fp64 6.1 M rows/s, GPU fp32 47 M rows/s (fp32 is
  memory/L2-bandwidth limited near the table-gather limit; fp64 is limited by the RTX 3080's
  1/64 fp64 rate). Forward `rosenblatt`: 100 ms (fp64) / 15.1 ms (fp32) at d = 10, n = 1e6.
- `simulate` is the inverse plus device RNG (20.7 ms fp32, 149 ms fp64 at d = 10, n = 1e6).
- Host-in / host-out (`inverse_rosenblatt(w).cpu().numpy()`) adds transfer, validation and
  layout copies: at d = 10, n = 1e6, 84.8 ms fp32 and 196 ms fp64 in the shared-host run
  (device: 21.2 / 164 ms), so use device inputs/outputs for throughput.
- Batched same-structure models (K = 16, d = 10, n = 1e5 each, perturbed parameters):
  CPU 4T sequential 4.09 s (shared host; 3.5 s in an earlier run); GPU fp64 0.256 s
  (16 ms/model), GPU fp32 0.0343 s (2.1 ms/model). Batch setup (16 tables + guides) is
  1.52 s fp64 / 1.21 s fp32, which dominates if few samples per model are drawn.
- Setup on a fresh single model: d = 10, 0.29 s fp64 / 0.29 s fp32, table 154 / 77 MB and
  guide 6.5 MB; d = 20, 1.33 s fp64 / 2.87 s fp32 (noisy shared host), table 596 / 298 MB
  and guide 25.1 MB. The guides are built from the h-table nodes on the GPU.
- Mixed-precision cost: fp32 is 5.8–7.4x faster than fp64 at d = 10–20, n = 1e6 (78.9 vs
  583 ms at d = 20); its accuracy cost is quantified below and is not acceptable for tails or
  round trips.

## Accuracy (GPU)

- GPU fp64 vs CPU core, 50 000 rows: inverse max |Δx| 3.1e-15 (d = 2), 6.0e-13 (d = 5),
  1.4e-12 (d = 10), 3.5e-12 (d = 20); `rosenblatt` max 7.5e-12 and the round trip
  `R(R^{-1}(w)) - w` max 4.7e-12 (d = 20). The tests require 1e-10 on 3000 rows. Batch slice
  agreement is 6.9e-12 at d = 10.
- GPU fp32 vs CPU core, 50 000 rows: median 1.7e-8 (d = 2) to 1.5e-7 (d = 20), 99.9% quantile
  up to 4.1e-5, max 2.5e-5 (d = 2), 2.8e-4 (d = 5), 5.5e-4 (d = 10), 1.4e-3 (d = 20) on this
  draw. Rare upper-tail rows are much worse (0.01–0.05 in larger checks): float32 cannot
  resolve `1 - p` near 1, and flat table regions amplify it through trees. fp32 is suitable
  for Monte Carlo estimates of moderate quantities, not tail dependence or round trips.

## What did not work

- 256-row blocks for the plan: slower than whole columns, as each block cycles through
  every edge's 2.4 MB tables; adaptive 1–16k-row blocks fixed it.
- The first fast-path variant checked only the guide's own interval; it missed too often
  (bracket off by one node) and fell back. The 3-interval window fixed it.
- The AVX2 `vlog4` already used by the fit kernels is not accurate enough for the quantile
  (1e-12); the sampler has its own accurate vector log.
- On the GPU, a 2-D `[BLOCK, 8]` stencil layout, a uniform-p guide (3% row misses), a dynamic
  block branch for the eval tail stencils, and fp64 4-warp blocks with spills were all slower
  than the 1-D guided kernels above. An adaptive Newton loop was not faster than three fixed
  safeguarded steps, so the fixed count is kept for accuracy.

## Remaining work

- A vector `norm_cdf` (10–15 of the 53 ns per AVX2 hinv) would close most of the gap to
  pv-tll single-threaded on the CPU.
- CPU thread scaling (3.5× on 10 threads, 6P+4E cores) is a little below pv-tll's (3.7×):
  table reads are the bottleneck; float32 tables on the CPU would halve them.
- Building only the table directions the plan uses (forward and inverse plans use ≈ 60% of
  2 × edges at d = 10–20) would cut setup by ~40%.
- `benchmarks/sampling.py` times the CPU `rosenblatt` only up to n = 1e5 (the input is the
  n ≤ 1e5 inverse output); `benchmarks/sampling_gpu.py` times GPU device and host paths and
  batches.
- GPU: `VineSampler` supports ATOMS8-only vines; sink4 edges need a GPU table/kernel path (or
  a fallback that batches per model) before mixed-family vines can use it.
- GPU setup/build for large models and bootstrap batches is CPU table-build + host-to-device
  copy bound (1.2–1.5 s for K = 16 at d = 10, 1.3–2.9 s fresh at d = 20); building tables on
  the GPU or sharing tables across identical models would help small-n bootstrap runs.
- GPU fp64 is limited by the 1/64 fp64 rate; the tail/fallback branch still costs ~20 ms of
  the ~165 ms d = 10 inverse and could be compacted into a separate sparse kernel. Host paths
  add validation/transfer overhead for large n; fp32 tail accuracy remains a documented risk
  and a mixed precision polish was not added.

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
- M. J. Wichura (1988). Algorithm AS 241: the percentage points of the normal distribution.
  *Applied Statistics* 37(3).
- H. C. Chen, Y. Asau (1974). On generating random variates from an empirical distribution.
  *AIIE Transactions* 6(2). (Guide tables.)
- W. Hörmann, J. Leydold (2003). Continuous random variate generation by fast numerical
  inversion. *ACM TOMACS* 13(4). (Hermite interpolation of the inverse CDF.)
