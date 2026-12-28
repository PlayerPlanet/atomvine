// Hot numerical kernels with a portable implementation and an AVX2/FMA one.
// The library picks the fastest one the running CPU supports (see dispatch.cpp),
// so a single binary works on any x86-64 machine, on ARM and in WebAssembly.
#pragma once

#include <cstddef>

namespace atomvine {

/// Padded width of one feature row (52 used: 44 Hermite products + 8 atoms).
inline constexpr int PP = 64;

struct Kernels {
    /// out[i] = log(x[i]) for x[i] > 0.
    void (*vlog)(const double* x, double* out, int n);
    /// out[i] = exp(x[i]), argument clamped to [-700, 700]. In-place allowed.
    void (*vexp)(const double* x, double* out, int n);
    /// C (PP x PP, row-major) = A^T A for A with rows of PP floats; rows in [0, nrows).
    /// Only the leading nvalid x nvalid block is computed (the rest is left zero); the
    /// block is symmetric, so kernels may compute one triangle and mirror it.
    void (*syrk)(const float* A, int nrows, int nvalid, float* C);
    /// s[i] = dot(A row i, th) over PP floats, for i in [0, nrows).
    void (*rowdot)(const float* A, int nrows, const float* th, double* s);
    /// Double-precision dot product of a and b (length n); used by the sink4 fit.
    double (*ddot)(const double* a, const double* b, int n);
    /// out[j] = dot(a_j, b) for the four rows a0..a3 against one shared b (length n).
    void (*ddot4)(const double* a0, const double* a1, const double* a2, const double* a3, const double* b,
                  int n, double* out);
    /// out[i] = sum_{k < m} c[k] * rows[k][i] for i in [0, n) (h-table rows).
    void (*lincomb)(const double* const* rows, const double* c, int m, double* out, int n);
    // ---- ATOMS8 fit helpers (PhiF has rows of PP floats, pf <= PP used entries) ----
    /// mu[p] = sum_i e[i] * PhiF[i][p] for p in [0, pf).
    void (*fit_mu)(const float* PhiF, int ng, int pf, const double* e, double* mu);
    /// As[i][p] = sqrt(max(e[i], 0)) * PhiF[i][p] for p in [0, pf); the rest of each row is
    /// left untouched (callers keep the padding zero).
    void (*fit_as)(const float* PhiF, int ng, int pf, const double* e, float* As);
    /// Weighted softmax of s: e[i] = exp(s[i] - mx) * w[i] / Z, returns log(Z) + mx.
    double (*fit_softmax)(const double* s, const double* w, int n, double* e);
    /// out[t * out_stride + i] = sum_{k < nrows} coef[t * nrows + k] * rows[k][i] for i < n
    /// and t < ntasks. Batched over tasks so each grid row is loaded once for several tasks
    /// (h-table row construction); results are exact for every task.
    void (*lincomb_rows)(const double* const* rows, const double* coef, int nrows, int ntasks,
                         double* out, int out_stride, int n);
    /// Evaluate eta = theta . Phi on the nq x nq model quadrature grid exploiting the
    /// separability of the Hermite part:
    ///   Th[nh x nh]: Hermite coefficient matrix; HqT[j * nq + a]: He_j at node a;
    ///   AtomT[q * (nq*nq) + a*nq + b]: standardised atom q at grid point (a,b);
    ///   beta[natom]: atom coefficients. Writes s[a*nq + b].
    void (*fit_eta)(const double* Th, const double* HqT, const float* AtomT, const double* beta,
                    int nq, int nh, int natom, double* s);
    /// Row-major C(m x n) = A(m x k) * B(k x n) with leading dimensions ldc, lda, ldb.
    void (*dgemm)(double* C, int ldc, const double* A, int lda, const double* B, int ldb, int m,
                  int n, int k);
    /// In-place Cholesky of the lower triangle of a symmetric n x n matrix (row-major, leading
    /// and row stride n); returns false if it is not positive definite. The strict upper
    /// triangle is untouched.
    bool (*cholesky_lower)(double* L, int n);
    /// Solve L X = X in place for lower-triangular L (n x n, row-major) and the n x nrhs
    /// row-major right-hand side X.
    void (*trsm_lower)(const double* L, int n, double* X, int nrhs);
    /// P[i, j] = a[i] * K[i, j] * b[j] for an n x n row-major matrix.
    void (*scale_both)(double* P, const double* K, const double* a, const double* b, int n);
    /// r[i] = sum_j P[i, j] for an n x n row-major matrix.
    void (*row_sums)(const double* P, int n, double* r);
    /// c[j] = sum_i P[i, j] for an n x n row-major matrix.
    void (*col_sums)(const double* P, int n, double* c);
    /// Lower triangle of A = P^T diag(1/rs) P for an n x n row-major P (A symmetric).
    void (*sym_gram_lower)(const double* P, const double* rs, double* A, int n);
    const char* name;
};

/// Kernels selected for this CPU (computed once, thread-safe).
const Kernels& kernels();

/// Override the selection ("generic" or "avx2"); returns false if unavailable.
bool set_kernels(const char* name);

namespace detail {
const Kernels& generic_kernels();
const Kernels* avx2_kernels();  // nullptr when not compiled in
}  // namespace detail

}  // namespace atomvine
