# sink4 fitting and mixed-family vine performance (v0.3)

This note records the optimizations behind `benchmarks/sink4_perf.py` and
`benchmarks/results/opt_sink4_*`. The fixed-penalty `sink4` fit keeps the exact
Sinkhorn–Newton path of the numpy prototype (`tests/test_sink4.py` parity tests), so stored
parameters, `edf` and Newton iteration counts for `Sink4Bicop.from_data(auto=False)` remain
compatible.

## Automatic penalty selection

`fit_auto` has to compare six `(lam, q)` candidates and previously ran all six Newton fits
independently (each with its own Hessian/Sinkhorn solves). The new path:

1. fits the smooth candidate `(3, 4)` from zero with the exact Newton path (this is also the
   result returned when it wins, so most Gaussian-like edges pay no extra refit);
2. warm-starts the remaining candidates along the deterministic chain, carrying the previous
   `phi` and Sinkhorn scaling, and using a lagged exact Hessian (chord steps refreshed every
   five iterations; the Hessian is the penalty-independent feature covariance, so the previous
   candidate's final covariance seeds the next factor);
3. reads an approximate `edf` from the last Cholesky factor for screening, and
4. verifies the winner with the exact fixed-penalty path. Every candidate within 2 AIC units
   of the approximate winner is also fitted exactly and compared, so near ties use the exact
   criterion and the smoother candidate wins ties.

The screening `edf` is only used for ranking; parameters/`edf`/`logpdf` of the returned fit
come from the exact verification and match the six-independent-fits reference to the floating
point tolerances in the test suite. Across the benchmark shapes the largest observed approximate
`edf` error was ~0.2 (AIC ~0.4), well inside the 2-unit fallback margin.

## Kernels and evaluation

- `Kernels` gained double-precision dense `dgemm`, blocked Cholesky/TRSM, symmetric Gram
  (`P^T diag(1/rs) P` lower triangle), row/column sum and diagonal-scaling kernels, each with
  portable and AVX2/FMA implementations selected by the existing dispatch. The Hessian
  contractions, Sinkhorn Newton metric, atom blocks and trust-region `S^T Theta S` products now
  use these kernels instead of scalar triply nested loops.
- Grid node lookup uses a branch-free one-step correction of the 16384-bin midpoint table
  (the bin width is below the smallest node spacing) and cached reciprocals.
- `Copula::eval_batch` locates each `(u, v)` once for `logpdf` and both h-functions; vine
  `logpdf` and selection h-transforms use it for sink4 edges.
- The Hessian `ztzt` Schur product, atoms and C rows use bounded row-block products and
  workspace reuse; static scratch buffers avoid repeated allocation/zeroing.

## Tradeoffs / remaining gaps

- Automatic candidate fits are sequential on the calling thread to stay deterministic across
  `num_threads`; parallelism comes from fitting candidate vine edges in parallel. Direct
  `Sink4Bicop.from_data(auto=True)` no longer parallelises the six candidates internally.
- The Hessian/Schur complement still forms the full 152-parameter second derivative each
  refresh; a matrix-free Newton–CG or low-rank update could reduce this further.
- Evaluation is still scalar per point inside `eval_batch`; SIMD gather-based locating is the
  next step. Mixed-selection still fits both families on every candidate edge (the exact AIC
  comparison needs both scores); a rigorous score bound could skip one family on obvious edges.

## Measured effect (`benchmarks/results/opt_sink4_report.txt`)

Both builds ran on the same i5-12600K (AVX2, single thread per fit, start load average 4.3):

| measurement | baseline | optimized | speedup |
|---|---:|---:|---:|
| Sink4 fixed fit, Gauss mixture n=5 000 | 7.15 ms | 4.44 ms | 1.61× |
| Sink4 automatic fit, Gauss mixture n=5 000 | 82.3 ms | 16.0 ms | 5.14× |
| Sink4 automatic fit, three clusters n=5 000 | 89.8 ms | 36.0 ms | 2.49× |
| mixed-family selection, d=8 n=5 000, 1 thread | 3.47 s | 0.92 s | 3.77× |
| sink4-only selection, d=8 n=5 000, 1 thread | 3.16 s | 0.74 s | 4.29× |
| fixed mixed vine fit, d=8 n=5 000, 1 thread | 1.60 s | 0.46 s | 3.51× |
| mixed vine logpdf, d=8 n=100 000, 1 thread | 50.8 ms | 33.1 ms | 1.54× |
| mixed vine logpdf, d=8 n=100 000, 16 threads | 11.5 ms | 6.49 ms | 1.77× |

Single-point Sink4 evaluation kernels (`logpdf`, `hfunc`, `cdf`, `hinv` on 100k rows) are
within a few percent of baseline; the gain in vine evaluation comes from sharing grid lookups
between density and h-functions. Fixed-penalty Sink4 parity tests and the automatic selection
reference tests pass bit-for-bit/tolerance as documented (`opt_sink4_accuracy_report.txt` also
shows identical KL/families on the quick standard suite); `test_auto_penalty_screen_matches_reference`
adds an intermediate-winner (bimodal) case, and `tests/test_sink4.py` still checks the numpy
reference on Gaussian and three-cluster data. Thread-count invariance tests pass (`to_dict`
equality across 1/2/4/16 threads).

### Remaining bottlenecks

- The exact Hessian at each Newton/chord refresh still dominates automatic fitting; the Schur
  contraction is O(152²·122) plus the 61² dense products, and a matrix-free/preconditioned
  Newton solve or rank-structured Hessian update is the main remaining opportunity.
- The automatic penalty screen still evaluates all six candidates; the smooth candidate is
  exact and the others use chord updates, so the expensive part is the model/Sinkhorn sweeps
  (~3–4 per evaluation) and the Hessian. A rigorous cheap bound for skipping a penalty (or
  one family in mixed selection) was not available without changing the AIC criterion.
- Mixed selection fits ATOMS8 on every candidate edge even when sink4 wins the edge; ATOMS8
  is now ~20% of mixed selection time.
- Sink4 point evaluation (`eval_batch`) is scalar per row; AVX2 gather/vectorized grid lookup
  and h-inverse could give another 2–3× on evaluation-dominated workloads.
