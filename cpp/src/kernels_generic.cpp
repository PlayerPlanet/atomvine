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

void syrk_generic(const float* A, int nrows, int nvalid, float* C) {
    std::memset(C, 0, sizeof(float) * PP * PP);
    const int nv = std::min(nvalid, PP);
    for (int i = 0; i < nv; ++i) {
        for (int j = i; j < nv; ++j) {
            float acc = 0.0f;
            for (int k = 0; k < nrows; ++k) {
                const float* row = A + static_cast<std::size_t>(k) * PP;
                acc += row[i] * row[j];
            }
            C[static_cast<std::size_t>(i) * PP + j] = acc;
            C[static_cast<std::size_t>(j) * PP + i] = acc;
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

void fit_mu_generic(const float* PhiF, int ng, int pf, const double* e, double* mu) {
    for (int p = 0; p < pf; ++p) mu[p] = 0.0;
    for (int i = 0; i < ng; ++i) {
        const double ei = e[i];
        const float* row = PhiF + static_cast<std::size_t>(i) * PP;
        for (int p = 0; p < pf; ++p) mu[p] += ei * static_cast<double>(row[p]);
    }
}

void fit_as_generic(const float* PhiF, int ng, int pf, const double* e, float* As) {
    for (int i = 0; i < ng; ++i) {
        const float se = static_cast<float>(std::sqrt(std::max(e[i], 0.0)));
        const float* src = PhiF + static_cast<std::size_t>(i) * PP;
        float* dst = As + static_cast<std::size_t>(i) * PP;
        for (int p = 0; p < pf; ++p) dst[p] = se * src[p];
    }
}

double fit_softmax_generic(const double* s, const double* w, int n, double* e) {
    double mx = -1e300;
    for (int i = 0; i < n; ++i) mx = std::max(mx, s[i]);
    double Z = 0.0;
    for (int i = 0; i < n; ++i) {
        e[i] = std::exp(s[i] - mx) * w[i];
        Z += e[i];
    }
    for (int i = 0; i < n; ++i) e[i] /= Z;
    return std::log(Z) + mx;
}

void lincomb_rows_generic(const double* const* rows, const double* coef, int nrows, int ntasks,
                          double* out, int out_stride, int n) {
    for (int t = 0; t < ntasks; ++t) {
        double* o = out + static_cast<std::size_t>(t) * out_stride;
        for (int i = 0; i < n; ++i) o[i] = 0.0;
        for (int k = 0; k < nrows; ++k) {
            const double ck = coef[t * nrows + k];
            const double* r = rows[k];
            for (int i = 0; i < n; ++i) o[i] += ck * r[i];
        }
    }
}

void fit_eta_generic(const double* Th, const double* HqT, const float* AtomT, const double* beta,
                     int nq, int nh, int natom, double* s) {
    double Ca[16];
    const int NG = nq * nq;
    for (int a = 0; a < nq; ++a) {
        for (int k = 0; k < nh; ++k) {
            double acc = 0.0;
            for (int j = 0; j < nh; ++j) acc += HqT[j * nq + a] * Th[j * nh + k];
            Ca[k] = acc;
        }
        for (int b = 0; b < nq; ++b) {
            const int i = a * nq + b;
            double eta = 0.0;
            for (int k = 0; k < nh; ++k) eta += Ca[k] * HqT[k * nq + b];
            for (int q = 0; q < natom; ++q)
                eta += beta[q] * static_cast<double>(AtomT[q * NG + i]);
            s[i] = eta;
        }
    }
}

}  // namespace

const Kernels& generic_kernels() {
    static const Kernels k{vlog_generic, vexp_generic, syrk_generic, rowdot_generic,
                           ddot_generic, ddot4_generic, lincomb_generic, fit_mu_generic,
                           fit_as_generic, fit_softmax_generic, lincomb_rows_generic,
                           fit_eta_generic, "generic"};
    return k;
}

}  // namespace atomvine::detail
