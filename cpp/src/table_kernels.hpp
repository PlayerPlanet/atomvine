// Batch evaluation of the h-function tables (not part of the public headers): a portable
// implementation in hfunc.cpp and an AVX2 one in table_avx2.cpp, chosen with kernels().
#pragma once

#include <cstddef>

namespace atomvine::detail {

// Outputs may alias inputs elementwise (out[i] and in[i] the same address): the plans of
// Vinecop::run_plan reuse a dying argument's slot for the result.
struct TableKernels {
    /// u[i], z[i] = table_inverse_z(T, guide, zc[i], p[i]) for i in [0, n).
    void (*inverse)(const double* T, const float* guide, const double* zc, const double* p, double* u,
                    double* z, std::size_t n);
    /// out[i] = table_eval_z(T, zc[i], x[i], r[i]) for i in [0, n).
    void (*eval)(const double* T, const double* zc, const double* x, const double* r, double* out,
                 std::size_t n);
    /// z[i] = clamp(norm_quantile(u[i]), -ZCLIP, ZCLIP) for i in [0, n) (to rounding).
    void (*score)(const double* u, double* z, std::size_t n);
};

TableKernels generic_table_kernels();
TableKernels avx2_table_kernels();  // only defined with ATOMVINE_HAVE_AVX2
/// The table kernels matching kernels(): AVX2 when kernels() is the AVX2 set.
const TableKernels& table_kernels();

}  // namespace atomvine::detail
