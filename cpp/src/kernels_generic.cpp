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

// Four independent accumulators: without -ffast-math the compiler may not reorder a single
// reduction, so splitting it by hand gives the instruction-level parallelism (and lets SSE2/NEON
// vectorise the pairs).
double ddot_generic(const double* a, const double* b, int n) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        s0 += a[i] * b[i];
        s1 += a[i + 1] * b[i + 1];
        s2 += a[i + 2] * b[i + 2];
        s3 += a[i + 3] * b[i + 3];
    }
    for (; i < n; ++i) s0 += a[i] * b[i];
    return (s0 + s1) + (s2 + s3);
}

void ddot4_generic(const double* a0, const double* a1, const double* a2, const double* a3, const double* b,
                   int n, double* out) {
    double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
    for (int i = 0; i < n; ++i) {
        const double bi = b[i];
        s0 += a0[i] * bi;
        s1 += a1[i] * bi;
        s2 += a2[i] * bi;
        s3 += a3[i] * bi;
    }
    out[0] = s0;
    out[1] = s1;
    out[2] = s2;
    out[3] = s3;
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
    static const Kernels k{vlog_generic, vexp_generic, syrk_generic, rowdot_generic,
                           ddot_generic, ddot4_generic, lincomb_generic, "generic"};
    return k;
}

}  // namespace atomvine::detail
