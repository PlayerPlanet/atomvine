# Core ATOMS8 optimization design notes

The implementation details, benchmark procedure and before/after numbers for the v0.3 core
optimization work are in [`benchmarks/results/core_opt_report.md`](../../benchmarks/results/core_opt_report.md).
The main code paths are:

- **Pair fit** (`cpp/src/pair.cpp`, `cpp/src/kernels_avx2.cpp`): batched normal scores,
  vector Hermite features and moments, shared-log atom sums, a tensor-structured
  double-precision Hessian (`model_cov`) over the 48 x 48 quadrature grid, a fused AVX2
  softmax objective (`objective_weights`) and a single-pass moment vector (`fit_mu`).
  Generic fallbacks live in `cpp/src/kernels_generic.cpp` and are selected by `kernels()`.
- **h-tables and evaluation** (`cpp/src/hfunc.cpp`, `cpp/src/table_avx2.cpp`): the Hermite
  part of a table row is evaluated as a monomial polynomial in the running score
  (`poly_atom`/`poly_atom2`), grid atom bases are precomputed/vectorised
  (`atom_grid_prepare`/`atom_grid_row`), tables and inverse guides are built lazily per
  direction, aligned table buffers are pooled and uninitialised, and
  `PairCopula::logpdf_z_batch` evaluates the ATOMS8 density four points at a time.
- **Vine selection** (`cpp/src/vine.cpp`): persistent atomically-driven worker pool, batched
  h-transform columns during selection transforms and validation, `score_batch` for the rank
  grid, and thread-count-independent block alignment for `Vinecop::logpdf`.

Determinism and accuracy are verified by the existing h-function, structure, guarantee and
Laplace tests plus `tests/test_core_optimizations.py`; the C++ smoke tests build and pass in
Release and under ASan/UBSan.
