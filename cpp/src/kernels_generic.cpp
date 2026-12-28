// Portable kernels: plain loops the compiler can auto-vectorise (SSE2, NEON, WASM SIMD).
#include <atomvine/kernels.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <memory>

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

void dgemm_generic(double* C, int ldc, const double* A, int lda, const double* B, int ldb, int m,
                   int n, int k) {
    for (int i = 0; i < m; ++i) {
        double* c = C + static_cast<std::size_t>(i) * ldc;
        const double* a = A + static_cast<std::size_t>(i) * lda;
        for (int j = 0; j < n; ++j) c[j] = 0.0;
        for (int p = 0; p < k; ++p) {
            const double ap = a[p];
            const double* b = B + static_cast<std::size_t>(p) * ldb;
            for (int j = 0; j < n; ++j) c[j] += ap * b[j];
        }
    }
}

void trsm_lower_generic(const double* L, int n, double* X, int nrhs);

bool cholesky_lower_generic(double* L, int n) {
    constexpr int BS = 16;
    static thread_local std::unique_ptr<double[]> buf;
    static thread_local std::size_t cap = 0;
    const std::size_t need = static_cast<std::size_t>(n) * n * 3 + static_cast<std::size_t>(n);
    if (need > cap) {
        buf.reset(new double[need]);
        cap = need;
    }
    double* P = buf.get();
    double* T = P + static_cast<std::size_t>(n) * n;
    double* Lb = T + static_cast<std::size_t>(n) * n;
    double* col = Lb + static_cast<std::size_t>(n) * n;
    for (int j0 = 0; j0 < n; j0 += BS) {
        const int j1 = std::min(j0 + BS, n);
        const int nb = j1 - j0;
        for (int j = j0; j < j1; ++j) {
            double* lj = L + static_cast<std::size_t>(j) * n;
            const double d = lj[j];
            if (!(d > 0.0)) return false;
            const double sd = std::sqrt(d);
            lj[j] = sd;
            const double inv = 1.0 / sd;
            for (int i = j + 1; i < j1; ++i) {
                const double v = L[static_cast<std::size_t>(i) * n + j] * inv;
                L[static_cast<std::size_t>(i) * n + j] = v;
                col[i] = v;
            }
            for (int i = j + 1; i < j1; ++i) {
                const double a = col[i];
                if (a == 0.0) continue;
                double* li = L + static_cast<std::size_t>(i) * n;
                for (int q = j + 1; q <= i; ++q) li[q] -= a * col[q];
            }
        }
        const int rest = n - j1;
        if (rest > 0) {
            // L21 * L11^T = A21  <=>  L11 * (L21^T) = A21^T
            for (int i = 0; i < rest; ++i)
                for (int k = 0; k < nb; ++k)
                    T[k * rest + i] = L[static_cast<std::size_t>(j1 + i) * n + j0 + k];
            for (int k = 0; k < nb; ++k)
                for (int c = 0; c <= k; ++c)
                    Lb[k * nb + c] = L[static_cast<std::size_t>(j0 + k) * n + j0 + c];
            trsm_lower_generic(Lb, nb, T, rest);
            for (int i = 0; i < rest; ++i)
                for (int k = 0; k < nb; ++k)
                    L[static_cast<std::size_t>(j1 + i) * n + j0 + k] = T[k * rest + i];
            constexpr int RB = 32;
            for (int i0 = 0; i0 < rest; i0 += RB) {
                const int rows = std::min(RB, rest - i0);
                const int ncols = std::min(rest, i0 + rows);
                dgemm_generic(P, ncols, L + static_cast<std::size_t>(j1 + i0) * n + j0, n, T, rest,
                       rows, ncols, nb);
                for (int r = 0; r < rows; ++r) {
                    const int i = i0 + r;
                    double* li = L + static_cast<std::size_t>(j1 + i) * n;
                    const double* pi = P + static_cast<std::size_t>(r) * ncols;
                    for (int k = 0; k <= i; ++k) li[j1 + k] -= pi[k];
                }
            }
        }
    }
    return true;
}

void trsm_lower_generic(const double* L, int n, double* X, int nrhs) {
    constexpr int BS = 16;
    static thread_local std::unique_ptr<double[]> tmp_buf;
    static thread_local std::size_t tmp_cap = 0;
    const std::size_t tmp_need = static_cast<std::size_t>(n) * nrhs;
    if (tmp_need > tmp_cap) {
        tmp_buf.reset(new double[tmp_need]);
        tmp_cap = tmp_need;
    }
    double* tmp = tmp_buf.get();
    for (int j0 = 0; j0 < n; j0 += BS) {
        const int nb = std::min(BS, n - j0);
        for (int ii = 0; ii < nb; ++ii) {
            const int i = j0 + ii;
            double* xi = X + static_cast<std::size_t>(i) * nrhs;
            const double* li = L + static_cast<std::size_t>(i) * n;
            for (int kk = 0; kk < ii; ++kk) {
                const double a = li[j0 + kk];
                const double* xk = X + static_cast<std::size_t>(j0 + kk) * nrhs;
                for (int j = 0; j < nrhs; ++j) xi[j] -= a * xk[j];
            }
            const double inv = 1.0 / li[i];
            for (int j = 0; j < nrhs; ++j) xi[j] *= inv;
        }
        const int rest = n - j0 - nb;
        if (rest > 0) {
            dgemm_generic(tmp, nrhs, L + static_cast<std::size_t>(j0 + nb) * n + j0, n,
                          X + static_cast<std::size_t>(j0) * nrhs, nrhs, rest, nrhs, nb);
            for (int ii = 0; ii < rest; ++ii) {
                double* xi = X + static_cast<std::size_t>(j0 + nb + ii) * nrhs;
                const double* ti = tmp + static_cast<std::size_t>(ii) * nrhs;
                for (int j = 0; j < nrhs; ++j) xi[j] -= ti[j];
            }
        }
    }
}

void scale_both_generic(double* P, const double* K, const double* a, const double* b, int n) {
    for (int i = 0; i < n; ++i) {
        const double ai = a[i];
        const double* ki = K + static_cast<std::size_t>(i) * n;
        double* pi = P + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < n; ++j) pi[j] = ai * ki[j] * b[j];
    }
}

void row_sums_generic(const double* P, int n, double* r) {
    for (int i = 0; i < n; ++i) {
        const double* pi = P + static_cast<std::size_t>(i) * n;
        double s = 0.0;
        for (int j = 0; j < n; ++j) s += pi[j];
        r[i] = s;
    }
}

void col_sums_generic(const double* P, int n, double* c) {
    for (int j = 0; j < n; ++j) c[j] = 0.0;
    for (int i = 0; i < n; ++i) {
        const double* pi = P + static_cast<std::size_t>(i) * n;
        for (int j = 0; j < n; ++j) c[j] += pi[j];
    }
}

void sym_gram_lower_generic(const double* P, const double* rs, double* A, int n) {
    for (int i = 0; i < n; ++i)
        for (int j = 0; j <= i; ++j) {
            double s = 0.0;
            for (int k = 0; k < n; ++k) s += P[static_cast<std::size_t>(k) * n + i] *
                                               P[static_cast<std::size_t>(k) * n + j] / rs[k];
            A[static_cast<std::size_t>(i) * n + j] = s;
        }
}

const Kernels& generic_kernels() {
    static const Kernels k{vlog_generic, vexp_generic, syrk_generic, rowdot_generic,
                           ddot_generic, ddot4_generic, lincomb_generic, fit_mu_generic,
                           fit_as_generic, fit_softmax_generic, lincomb_rows_generic,
                           fit_eta_generic, dgemm_generic, cholesky_lower_generic,
                           trsm_lower_generic, scale_both_generic, row_sums_generic,
                           col_sums_generic, sym_gram_lower_generic, "generic"};
    return k;
}

}  // namespace atomvine::detail
