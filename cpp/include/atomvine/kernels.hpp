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
    void (*syrk)(const float* A, int nrows, float* C);
    /// s[i] = dot(A row i, th) over PP floats, for i in [0, nrows).
    void (*rowdot)(const float* A, int nrows, const float* th, double* s);
    /// Double-precision dot product of a and b (length n); used by the sink4 fit.
    double (*ddot)(const double* a, const double* b, int n);
    /// out[j] = dot(a_j, b) for the four rows a0..a3 against one shared b (length n).
    void (*ddot4)(const double* a0, const double* a1, const double* a2, const double* a3, const double* b,
                  int n, double* out);
    /// out[i] = sum_{k < m} c[k] * rows[k][i] for i in [0, n) (h-table rows).
    void (*lincomb)(const double* const* rows, const double* c, int m, double* out, int n);
    /// Accumulate Mx[j*9 + k] += sum_i hu[j*stride + i] * hv[k*stride + i] for j + k <= 8,
    /// with hu and hv nine Hermite feature rows (used by the ATOMS8 fit data pass).
    void (*hermite_moments)(const double* hu, const double* hv, int n, int stride, double* Mx);
    /// Accumulate the sums of the eight raw atom log-densities over n points into asum[8].
    void (*atom_sums)(const double* u, const double* v, int n, double* asum);
    /// out[i] = log c(u[i], v[i]) with normal scores zu, zv given (ATOMS8 density).
    void (*logpdf_z_batch)(const double* theta, double log_norm, const double* u, const double* v,
                           const double* zu, const double* zv, double* out, int n);
    /// In place: x[i] = exp(x[i] - max_j x[j]) (clamped exp argument).
    void (*max_exp)(double* x, int n);
    /// out[i] = poly(s[i]) + sum_{q < m} beta[q] * rows[q][i], poly a degree-8 polynomial
    /// (coefficients increasing; the table row's eta / derivative evaluation).
    void (*poly_atom)(const double* s, int n, const double* poly, int m, const double* const* rows,
                      const double* beta, double* out);
    /// Same for both h-table directions sharing the s and atom rows.
    void (*poly_atom2)(const double* s, int n, const double* poly1, const double* poly2, int m,
                       const double* const* rows, const double* beta1, const double* beta2,
                       double* out1, double* out2);
    /// pm[b] = sum_{j < nqt} wq[j] * eta_start[j * nt + b] for b in [0, nt).
    void (*panel_sums)(const double* eta_start, int nt, int nqt, const double* wq, double* pm);
    /// mu[p] = sum_i e[i] * A[i*PP + p] over the PP padded columns (fit gradient/moments).
    void (*fit_mu)(const float* A, int nrows, const double* e, double* mu);
    /// out[i*PP + p] = sqrt(max(e[i], 0)) * A[i*PP + p] for p < 52 (padded columns stay 0).
    void (*fit_scale)(const float* A, int nrows, const double* e, float* out);
    /// out[i*NATOM + a] = atom_values(u[i], v[i])[a] for n points (density grid build).
    void (*atom_values_batch)(const double* u, const double* v, int n, double* out);
    /// Precompute the running-coordinate side of atom_grid_row for v[0..n): eight double
    /// arrays of stride n (clamped logs lv0/lv1, y0/y1 = -lv, ly0/ly1 = log(y), iv0/iv1 =
    /// 1/v^2) into side[field * n + i].
    void (*atom_grid_prepare)(const double* v, int n, double* side);
    /// One conditioning grid row of the h-table atom basis: for fixed uniform u and running
    /// uniforms v[0..n), write standardized values to out_vals[a*stride_vals + i] and/or
    /// derivative*phi to out_dv[a*stride_dv + i] (each pointer may be null). side has stride
    /// side_stride and was filled by atom_grid_prepare.
    void (*atom_grid_row)(double u, const double* v, int n, const double* side, int side_stride,
                          const double* amu, const double* asd, double* out_vals, int stride_vals,
                          double* out_dv, const double* phi, int stride_dv);
    /// Second-moment matrix C = sum_i e_i phi_i phi_i^T (PF x PF, row-major) on the tensor
    /// quadrature grid: H is NH x NQ (row major), atoms is NATOM x NG (atom major), ij/ik map
    /// the P0 Hermite features to their node indices.
    void (*model_cov)(const double* e, const double* H, const double* atoms, int nq, int ng,
                      const int* ij, const int* ik, int p0, int pf, double* C);
    /// Softmax weights of the fit objective: e[i] = W[i] exp(A row i . th) / Z, returns
    /// log(Z) with the max-shift (A(theta)); th has PP padded floats.
    double (*objective_weights)(const float* A, int nrows, const float* th, const double* W,
                                double* e);
    /// Orthonormal Hermite features hu/hv (NH rows of stride) at clamped normal scores.
    void (*hermite_features)(const double* zu, const double* zv, int n, int stride, double* hu,
                             double* hv);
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
