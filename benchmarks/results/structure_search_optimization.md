# Structure-search optimization (v0.3)

This note records the before/after benchmark for `select_structure` on commit `eb22f6b`
(v0.3.0) after the structure-search performance work. All rows were produced by
`benchmarks/structure_search.py --threads 4 --seeds 1 --dgps <dgp> --configs <d:n:M>`
on the i5-12600K host (`16` logical CPUs, `avx2` kernels, Python 3.12.3), alternating
the baseline and optimized builds per configuration back-to-back so both saw similar
host load (recorded load average 4.2–5.0; the host is shared). The committed JSONL and
report files are `structure_search_baseline.jsonl` / `_baseline_report.txt` and
`structure_search_opt.jsonl` / `_opt_report.txt`. The older `structure_search.jsonl` /
`.txt` are the original pre-optimization report from commit `257ed89`.

## Before / after

| dgp | d | n | M | baseline search s | optimized search s | speedup | baseline Dissmann s | optimized Dissmann s | max |Δ best test ll| | max |Δ val NLL| | MCS/best same |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| gauss-ar1 | 5 | 1000 | 20 | 0.47 | 0.17 | 2.76× | 0.06 | 0.04 | 1.7e-08 | 2.1e-06 | yes |
| gauss-ar1 | 10 | 1000 | 20 | 1.33 | 0.73 | 1.83× | 0.20 | 0.09 | 2.1e-07 | 3.0e-07 | yes |
| gauss-ar1 | 10 | 1000 | 50 | 3.66 | 1.53 | 2.39× | 0.22 | 0.14 | 2.1e-07 | 3.0e-07 | yes |
| gauss-ar1 | 10 | 10000 | 20 | 2.09 | 1.31 | 1.60× | 0.23 | 0.20 | 8.4e-08 | 4.2e-08 | yes |
| gauss-ar1 | 10 | 10000 | 50 | 4.78 | 2.53 | 1.89× | 0.25 | 0.18 | 8.4e-08 | 4.2e-08 | yes |
| gauss-ar1 | 20 | 1000 | 10 | 2.82 | 1.21 | 2.32× | 0.40 | 0.17 | 1.0e-06 | 1.7e-05 | yes |
| gauss-ar1 | 20 | 10000 | 10 | 3.56 | 2.21 | 1.61× | 0.53 | 0.36 | 9.7e-09 | 1.7e-06 | yes |
| gauss-mixture | 5 | 1000 | 20 | 0.47 | 0.22 | 2.11× | 0.07 | 0.05 | 2.1e-08 | 7.3e-07 | yes |
| gauss-mixture | 10 | 1000 | 20 | 1.60 | 0.92 | 1.75× | 0.22 | 0.16 | 7.6e-07 | 4.0e-05 | yes |
| gauss-mixture | 10 | 1000 | 50 | 3.44 | 1.73 | 1.99× | 0.23 | 0.17 | 2.0e-07 | 1.8e-06 | yes |
| gauss-mixture | 10 | 10000 | 20 | 2.13 | 1.40 | 1.52× | 0.27 | 0.21 | 6.0e-07 | 2.4e-06 | yes |
| gauss-mixture | 10 | 10000 | 50 | 4.59 | 2.78 | 1.65× | 0.28 | 0.20 | 5.4e-07 | 2.5e-06 | yes |
| gauss-mixture | 20 | 1000 | 10 | 2.95 | 1.55 | 1.90× | 0.50 | 0.29 | 5.8e-06 | 1.0e-05 | yes |
| gauss-mixture | 20 | 10000 | 10 | 4.35 | 2.72 | 1.60× | 0.64 | 0.44 | 2.4e-06 | 2.2e-06 | yes |

Maximum absolute changes across the 14 rows: best held-out test log-likelihood
`5.75e-06`, mean validation NLL `4.02e-05`. Candidate count, MCS size, Dissmann-in-MCS,
and `best_index` match on every row (MCS membership check on representative settings
also matches; all 14 best indices match).
The wall-time speedup is 1.5–2.8× on this shared host; the single-thread CPU-time
speedup is about 3× (e.g. d=10, n=1000, M=20: 4.65 s -> 1.55 s select_structure wall on
one thread). Against the older committed report (`structure_search_report.txt`), the
optimized rows are 8–16× faster (e.g. 5.88 s -> 0.73 s and 42.80 s -> 2.72 s).

## What changed

- **Unique recursive edge groups across candidates.** `Vinecop::fit_structures` now
  processes candidates level by level and deduplicates edges by their recursive parent
  edge groups and sides. Shared edges are fitted, validated, transformed and
  table-built once; tree-1 sharing is a special case. Fits run in parallel over unique
  edges, table builds over grid chunks, and transforms/validation over groups.
- **Validation and h-transform reuse.** Validation normal scores are computed once per
  column, validation losses are computed once per unique edge, and only the h-table
  directions actually consumed by the next tree are built (about 60% of both-direction
  builds) and with forward-only tables (no inverse guides). A uniform table-row
  transform is cached per edge and reused.
- **Faster shared tables and layouts.** Batched `lincomb_rows` AVX2 kernel evaluates
  several copula h-table rows together, table rows are built in task-major chunks so
  table cache lines stay hot, chunk scatter writes are transposed into contiguous
  64-byte stores, and tables are built in bounded batches over groups (max 64 copulas)
  so the shared atom grid is reused across edges.
- **Faster ATOMS8 pair fits.** The Newton Hessian uses a 24×24 subgrid of the fixed
  48×48 Gauss–Legendre grid (the objective and gradient remain exact full-grid, and
  the final Hessian/edf is computed exactly), `syrk` computes only the symmetric
  triangle with a 4×8 AVX2 microkernel, the separable Hermite structure evaluates
  `theta . Phi` without streaming the 52-feature grid, and the moment/weighted-softmax
  stages use AVX2 kernels. Fixed-structure fitting and Dissmann selection also pick up
  the pair-fit and kernel improvements.

Tradeoff: the approximate Newton preconditioner and double-precision separable eta
change fitted parameters at ~1e-7 and held-out NLLs at <=4e-5 (observed max) while
keeping the same optimum and tolerance; fixed-structure/fixed-select bitwise
consistency tests still pass because both paths use the same implementation.
