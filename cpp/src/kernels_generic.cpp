// Portable kernels: plain loops the compiler can auto-vectorise (SSE2, NEON, WASM SIMD).
#include <atomvine/kernels.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace atomvine::detail {
namespace {

void vlog_generic(const double* x, double* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = std::log(x[i]);
}

void vexp_generic(const double* x, double* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = std::exp(std::clamp(x[i], -700.0, 700.0));
}

void syrk_generic(const float* A, int nrows, float* C) {
    std::memset(C, 0, sizeof(float) * PP * PP);
    for (int k = 0; k < nrows; ++k) {
        const float* row = A + static_cast<std::size_t>(k) * PP;
        for (int i = 0; i < PP; ++i) {
            const float ai = row[i];
            if (ai == 0.0f) continue;
            float* Ci = C + static_cast<std::size_t>(i) * PP;
            for (int j = 0; j < PP; ++j) Ci[j] += ai * row[j];
        }
    }
}

void rowdot_generic(const float* A, int nrows, const float* th, double* s) {
    for (int i = 0; i < nrows; ++i) {
        const float* row = A + static_cast<std::size_t>(i) * PP;
        float acc = 0.0f;
        for (int p = 0; p < PP; ++p) acc += row[p] * th[p];
        s[i] = acc;
    }
}

void lincomb_generic(const double* const* rows, const double* c, int m, double* out, int n) {
    for (int i = 0; i < n; ++i) out[i] = 0.0;
    for (int k = 0; k < m; ++k) {
        const double ck = c[k];
        const double* r = rows[k];
        for (int i = 0; i < n; ++i) out[i] += ck * r[i];
    }
}

}  // namespace

const Kernels& generic_kernels() {
    static const Kernels k{vlog_generic, vexp_generic, syrk_generic, rowdot_generic, lincomb_generic,
                           "generic"};
    return k;
}

}  // namespace atomvine::detail
