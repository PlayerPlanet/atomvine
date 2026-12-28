# Fast sampling (CPU and GPU)

Status: the CPU core is implemented on branch `v03/fast-sampling-cpu`; the batched GPU
sampler `atomvine.torch.VineSampler` is implemented on branch `v03/gpu-sampling` on top of
it and the v0.3.0 torch stack (#4).

Numbers below: Intel Core i5-12600K (6 P-cores + 4 E-cores, 16 logical CPUs, AVX2), Linux,
Python 3.12, pyvinecopulib 1.0.1, measured on a shared host (other jobs active, so the
job-level timings are somewhat noisy and thread scaling conservative). Full tables:
`benchmarks/results/sampling.md` (raw: `sampling.jsonl`). Model: a vine fitted by atomvine
to 2000 draws of `dgp.parametric_vine(d)` (random R-vine, mixed parametric families);
pyvinecopulib fitted on the same data with `tll` and with its parametric families. The
per-point microbenchmarks and before/after ratios below were measured with repeated
interleaved runs, using process CPU time for single-threaded kernels.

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
   value m at `+ m * MS`): the 8 stencil columns of one running node are contiguous. The
   stride is padded to a 64-byte boundary and the table storage is 64-byte aligned, so row
   chunks built or read by different threads never share a cache line.
3. **h-inverse.** A per-column float32 guide (64 levels, as in guide-table inversion,
   Chen & Asau 1974; Hörmann & Leydold 2003) gives the starting node; a branch-free check
   of a 3-interval window around it, a cubic Hermite interpolant of the *inverse* as the
   start, and two unguarded Newton steps accepted only if |f| ≤ 1e-9 · f'. Otherwise the
   general path (galloping search, bisection, safeguarded Newton stopping at |f| ≤ 4e-16 or
   step/bracket < 1e-14). Scalar hinv: 593 → 105 ns.
4. **AVX2 batch kernels** (`cpp/src/table_avx2.cpp`, runtime dispatch as for the fit
   kernels; `set_kernels("generic")` falls back): 4-lane hinv, hfunc and normal quantile
   (Wichura's AS241 with a vectorised accurate log). Wichura's quantile gives the clamped
   normal scores; the inverse's running score is converted back with a vectorised normal
   CDF (Cephes rational approximations of erf/erfc, a degree-13 double-precision `exp`;
   ≤ 2.2e-16 absolute, ≤ 3e-15 relative error on the clip). Each lane reads its 8-column
   stencil with two contiguous vector loads instead of 8 gathers. Lanes that fail a check
   take the scalar path. Per point: hinv 103 → 50 ns, hfunc 42 → 14 ns, quantile 28.6 → 2.9 ns.
5. **Compiled plans.** The vine recursion is compiled once per model in Python into a
   straight-line SSA program (hfunc1/2, hinv1/2 steps), slots are reused by linear-scan
   allocation, and `Vinecop.run_plan` executes it in C++ over row blocks in parallel.
   Independence edges are aliased away. Each worker gets one block of about `n / threads`
   rows (at most 131072 rows, and at most 64 MiB of scratch per block), so the 2.4 MB tables
   are loaded once per worker pass instead of once per 1–16k-row block; worker scratch is a
   reusable uninitialised raw buffer. `rosenblatt`, `inverse_rosenblatt`, `simulate`,
   `sample` take `num_threads` (default 0 = all); `Bicop.hfunc*/hinv*/simulate` take
   `num_threads` (default 1, as before).
6. **Bicop table APIs use the batch kernels.** `Bicop.hfunc1/2`, `hinv1/2`, `simulate` and
   `sample` previously looped a scalar h-function over rows, recomputing `norm_quantile` per
   point. They now go through the same AVX2 batch kernels and 4096-row blocks (thread-safe
   tables, normal scores computed in-block), giving the documented `num_threads` control
   real effect and matching the vine plans' accuracy. The Python/C++ input validation does
   two numpy reductions instead of three. The generic paths remain portable and work on all
   platforms.

## Measured speedups (CPU)

`inverse_rosenblatt` (= `simulate` minus the RNG), seconds; the old atomvine had no thread
option (single-threaded walk). Baseline and new were measured with the same script on the
same host (shared with other jobs, so the 16-thread columns are conservative):

| d | n | old | new 1T | new 16T | pv-tll 1T | pv-tll 16T | pv-param 1T | pv-param 16T |
|---|---|---|---|---|---|---|---|---|
| 2 | 1e6 | 0.796 | 0.0688 | 0.0182 | 0.0765 | 0.0161 | 0.655 | 0.209 |
| 5 | 1e6 | 9.07 | 0.736 | 0.252 | 0.930 | 0.298 | 35.8 | 10.9 |
| 10 | 1e5 | 3.82 | 0.340 | 0.114 | 0.438 | 0.123 | 11.9 | 3.62 |
| 10 | 1e6 | - | 3.46 | 1.28 | 4.57 | 1.49 | - | 36.6 |
| 20 | 1e5 | 15.0 | 1.38 | 0.629 | 2.19 | 0.631 | 47.5 | 14.6 |
| 20 | 1e6 | - | 13.8 | 5.27 | 22.6 | 6.97 | - | - |

- CPU vs the old path over the measured rows: `inverse_rosenblatt` is 8.7–13× faster on one
  thread and 21–58× faster on 16 threads (the old path had no threads); `rosenblatt` is
  4.2–6.1× faster (1T) and 3.9–22× (16T); `simulate` follows the inverse. Cells marked `-`
  were skipped by the benchmark's budget on the old path.
- CPU vs pyvinecopulib: at equal threads the inverse is roughly at `tll` speed (from ~2.4×
  faster at d = 2, n = 1e4, 1T to ~2.7× slower at d = 20, n = 1e4, 16T), and as fast or
  faster than `tll` on the large rows (d = 20, n = 1e6: 13.8 vs 22.6 s at 1T, 5.27 vs 6.97 s
  at 16T; d = 5, n = 1e6: 0.736 vs 0.930 s at 1T). `tll` interpolates a coarse grid, which
  is cheaper per point; its accuracy was not compared here. Against pyvinecopulib's
  parametric families the inverse is 9.5–49× faster at 1T and 4.9–66× at 16T. The forward
  `rosenblatt` is 2.0–5.5× faster than `tll` at 1T and 1.45–4.3× at 16T.
- `Bicop.simulate`, n = 1e6: 0.802 s (old) → 0.0688 s (1T) / 0.0154 s (16T);
  pv-tll 0.0832 s (1T), pv-param 0.692 s (1T).
- Setup: the h-tables (≈ 2.4 MB per direction, built on the CPU) are built on the first
  transform of a model. Chunk-local row writes in `prepare_many` (8 conditioning rows per
  copula direction, so the scattered node-major writes hit hot cache lines) give d = 20:
  0.311 s with 16 threads vs 0.387 s for the old all-threads build, and d = 10: 0.102 vs
  0.110 s; the small d = 2/5 builds are ~1.4× slower because of the guide and layout.

### Incremental speedups of the last round

Measured against the branch immediately before this round (interleaved repeated runs,
CPU time for 1T):

| change | before | after | speedup |
|---|---|---|---|
| AVX2 `hinv` per point | 65.7 ns | 49.7 ns | 1.32× |
| AVX2 `hfunc` per point | 17.6 ns | 14.1 ns | 1.25× |
| `Bicop.hfunc1`, n = 1e6, 1T | 140 ms | 27 ms | 5.2× |
| `Bicop.hinv1`, n = 1e6, 1T | 194 ms | 59 ms | 3.3× |
| `Bicop.simulate`, n = 1e6, 1T | 188 ms | 62 ms | 3.0× |
| plan d = 10, n = 1e5, inv 1T | 0.449 s | 0.370 s | 1.21× |
| plan d = 20, n = 1e5, inv 1T | 1.70 s | 1.40 s | 1.22× |
| plan d = 20, n = 1e6, inv 1T | 16.9 s | 13.6 s | 1.24× |
| plan d = 20, n = 1e5, inv 16T | 0.813 s | 0.640 s | 1.27× |
| plan d = 20, n = 1e6, inv 16T | 6.08 s | 5.18 s | 1.17× |

The kernel rows come from the C++ batch kernels; the plan rows isolate the one-block-per-
worker / large-block / reusable-scratch change. The Bicop API rows include Python validation
and block deinterleaving.

## Accuracy (CPU)

- On the benchmark models (20 000 rows), the compiled plans agree with the Python reference:
  max |Δx| in the inverse 0 (d = 2), 1.8e-13 (d = 5), 1.1e-12 (d = 10), 2.6e-12 (d = 20);
  forward max |Δ| is 0. Round trip |R(R⁻¹(w)) − w| ≤ 3.1e-12 and
  |R⁻¹(R(x)) − x| ≤ 9.6e-12 on model samples (`x = simulate(...)`); the reverse round trip on
  an arbitrary independent `w` is not used because a forward conditional CDF can hit the
  1e-10 clamp in extreme regions.
- Against the exact (quadrature) h-function: |h_exact(hinv(p)) − p| ≤ 5.2e-11 (d = 2), the
  table's own accuracy, unchanged.
- Vector normal CDF (AVX2) matches `0.5 * erfc(-z / sqrt(2))` to ≤ 2.2e-16 absolute and
  ≤ 2.8e-15 relative over the clip; the vector normal quantile is within 1.8e-15 relative.
- AVX2 vs generic kernels on the benchmark data: inverse ≤ 4.4e-12 (up to d = 20),
  rosenblatt ≤ 6.6e-11 (d = 20; the forward chain amplifies flat-region score differences).
  Unit tests use 1e-11 on their t-copula fixtures to allow for MSVC/FMA rounding differences
  across platforms; crafted extreme-tail inputs (values at 0, 1, and the 1e-12 clamp
  boundaries) can amplify their composed inverse difference to about 3e-12 through flat
  regions. Against the previous branch outputs, the inverse differs by ≤ 1.4e-11 and the
  forward transform by ≤ 1.2e-10 (d = 20, 20 000 rows).
- Results do not depend on the thread count: blocks are multiples of 4 rows, so each row
  takes the same SIMD or scalar path; the benchmark records exactly 0 difference between 1T
  and all-threads for inverse, forward, `simulate` and `sample`.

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
  every edge's 2.4 MB tables; large per-worker blocks fixed it.
- The first fast-path variant checked only the guide's own interval; it missed too often
  (bracket off by one node) and fell back. The 3-interval window fixed it.
- The AVX2 `vlog4` already used by the fit kernels is not accurate enough for the quantile
  (1e-12); the sampler has its own accurate vector log.
- A level-major guide layout with a per-lane float dot product instead of the 16 guide
  gathers changed hinv time by under 2% (the stencil loads and polynomial work dominated).
- Enlarging plan blocks unconditionally would use O(nslots · n) scratch (hundreds of MB at
  d = 20, n = 1e6); the 64 MiB per-block cap retains most of the table-reuse win.

## Remaining work

- Thread scaling is limited by table reads and shared-host contention; persistent worker
  threads would also remove per-call thread creation for small n.
- Float32 CPU tables would halve table bandwidth, but change the table's ~1e-10 inversion
  accuracy; it needs an accuracy study.
- Building only the table directions a plan uses (plans at d = 10–20 touch 79–86% of the
  2 × non-independence edges) would only cut setup by ~15–20%.
- `Bicop` table calls still validate the full input in Python and again in C++, and
  deinterleave into block scratch; fusing validation with the block copy would shave a few
  ns per point at large n.
- A vector `norm_cdf` (10–15 of the 53 ns per AVX2 hinv) would close most of the gap to
  pv-tll single-threaded on the CPU.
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
