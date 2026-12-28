# Fast sampling (CPU)

Status: implemented in the CPU core (branch `v03/fast-sampling-cpu`). The batched GPU sampler
(`atomvine.torch.VineSampler`) is **not** part of this branch; it belongs to the torch stack
(#4 / #12) and is described at the end under "Remaining work".

Numbers below: Intel Core i5-12600K (6 P-cores + 4 E-cores, 16 logical CPUs, AVX2), Linux,
Python 3.12, pyvinecopulib 1.0.1, measured on a shared host (other jobs active, so the
job-level timings are somewhat noisy and thread scaling conservative). Full tables:
`benchmarks/results/sampling.md` (raw: `sampling.jsonl`). Model: a vine fitted by atomvine
to 2000 draws of `dgp.parametric_vine(d)` (random R-vine, mixed parametric families);
pyvinecopulib fitted on the same data with `tll` and with its parametric families. The
per-point microbenchmarks and before/after ratios below were measured with repeated
interleaved runs, using process CPU time for single-threaded kernels.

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

## Measured speedups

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

## Accuracy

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

- **Batched GPU sampling** (`atomvine.torch.VineSampler` with Triton kernels, float64/float32
  table export) remains on the torch stack / `research/fast-sampling` and is not included in
  this CPU branch. Porting it needs the differentiable torch stack first.
- Thread scaling is limited by table reads and shared-host contention; persistent worker
  threads would also remove per-call thread creation for small n.
- Float32 CPU tables would halve table bandwidth, but change the table's ~1e-10 inversion
  accuracy; it needs an accuracy study.
- Building only the table directions a plan uses (plans at d = 10–20 touch 79–86% of the
  2 × non-independence edges) would only cut setup by ~15–20%.
- `Bicop` table calls still validate the full input in Python and again in C++, and
  deinterleave into block scratch; fusing validation with the block copy would shave a few
  ns per point at large n.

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
