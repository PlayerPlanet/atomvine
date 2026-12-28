// Portable kernels: plain loops the compiler can auto-vectorise (SSE2, NEON, WASM SIMD).
#include <atomvine/kernels.hpp>

#include "internal.hpp"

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

void hermite_moments_generic(const double* hu, const double* hv, int n, int stride, double* Mx) {
    for (int j = 0; j <= DEG; ++j) {
        const double* a = hu + static_cast<std::size_t>(j) * stride;
        for (int k = 0; k <= DEG - j; ++k) {
            const double* b = hv + static_cast<std::size_t>(k) * stride;
            double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
            int i = 0;
            for (; i + 4 <= n; i += 4) {
                s0 += a[i] * b[i];
                s1 += a[i + 1] * b[i + 1];
                s2 += a[i + 2] * b[i + 2];
                s3 += a[i + 3] * b[i + 3];
            }
            for (; i < n; ++i) s0 += a[i] * b[i];
            Mx[j * 9 + k] += (s0 + s1) + (s2 + s3);
        }
    }
}

void atom_sums_generic(const double* u, const double* v, int n, double* asum) {
    double av[NATOM];
    double acc[NATOM] = {};
    for (int i = 0; i < n; ++i) {
        atom_values(u[i], v[i], av);
        for (int a = 0; a < NATOM; ++a) acc[a] += av[a];
    }
    for (int a = 0; a < NATOM; ++a) asum[a] += acc[a];
}

void logpdf_z_batch_generic(const double* theta, double log_norm, const double* u, const double* v,
                            const double* zu, const double* zv, double* out, int n) {
    const Model& M = Model::get();
    double fu[NH], fv[NH], av[NATOM];
    for (int i = 0; i < n; ++i) {
        hermite(zu[i], fu);
        hermite(zv[i], fv);
        double acc = -log_norm;
        for (int p = 0; p < M.P0; ++p) acc += theta[p] * fu[M.ij[p]] * fv[M.ik[p]];
        atom_values(u[i], v[i], av);
        for (int a = 0; a < NATOM; ++a)
            acc += theta[M.P0 + a] * (av[a] - M.amu[a]) / M.asd[a];
        out[i] = acc;
    }
}

void max_exp_generic(double* x, int n) {
    double mx = -1e300;
    for (int i = 0; i < n; ++i) mx = std::max(mx, x[i]);
    for (int i = 0; i < n; ++i) x[i] = std::exp(std::clamp(x[i] - mx, -700.0, 700.0));
}

void poly_atom_generic(const double* s, int n, const double* poly, int m, const double* const* rows,
                       const double* beta, double* out) {
    for (int i = 0; i < n; ++i) {
        double v = poly[DEG];
        for (int k = DEG - 1; k >= 0; --k) v = v * s[i] + poly[k];
        for (int q = 0; q < m; ++q) v += beta[q] * rows[q][i];
        out[i] = v;
    }
}

void poly_atom2_generic(const double* s, int n, const double* poly1, const double* poly2, int m,
                        const double* const* rows, const double* beta1, const double* beta2,
                        double* out1, double* out2) {
    for (int i = 0; i < n; ++i) {
        double v1 = poly1[DEG], v2 = poly2[DEG];
        for (int k = DEG - 1; k >= 0; --k) {
            v1 = v1 * s[i] + poly1[k];
            v2 = v2 * s[i] + poly2[k];
        }
        for (int q = 0; q < m; ++q) {
            const double r = rows[q][i];
            v1 += beta1[q] * r;
            v2 += beta2[q] * r;
        }
        out1[i] = v1;
        out2[i] = v2;
    }
}

void panel_sums_generic(const double* eta_start, int nt, int nqt, const double* wq, double* pm) {
    for (int b = 0; b < nt; ++b) pm[b] = 0.0;
    for (int j = 0; j < nqt; ++j) {
        const double wj = wq[j];
        const double* g = eta_start + j * nt;
        for (int b = 0; b < nt; ++b) pm[b] += wj * g[b];
    }
}

void fit_scale_generic(const float* A, int nrows, const double* e, float* out) {
    for (int i = 0; i < nrows; ++i) {
        const float se = static_cast<float>(std::sqrt(std::max(e[i], 0.0)));
        const float* src = A + static_cast<std::size_t>(i) * PP;
        float* dst = out + static_cast<std::size_t>(i) * PP;
        for (int p = 0; p < 52; ++p) dst[p] = se * src[p];
    }
}

void atom_values_batch_generic(const double* u, const double* v, int n, double* out) {
    double av[NATOM];
    for (int i = 0; i < n; ++i) {
        atom_values(u[i], v[i], av);
        for (int a = 0; a < NATOM; ++a) out[i * NATOM + a] = av[a];
    }
}

void atom_grid_prepare_generic(const double* v, int n, double* side) {
    static const double lo = norm_cdf(-ZCLIP), hi = 1.0 - lo;
    for (int i = 0; i < n; ++i) {
        const double v0 = std::clamp(v[i], lo, hi);
        const double v1 = std::clamp(1.0 - v[i], lo, hi);
        const double lv0 = std::log(v0), lv1 = std::log(v1);
        const double y0 = -lv0, y1 = -lv1;
        side[0 * n + i] = lv0;
        side[1 * n + i] = lv1;
        side[2 * n + i] = y0;
        side[3 * n + i] = y1;
        side[4 * n + i] = std::log(y0);
        side[5 * n + i] = std::log(y1);
        side[6 * n + i] = 1.0 / (v0 * v0);
        side[7 * n + i] = 1.0 / (v1 * v1);
    }
}

void atom_grid_row_generic(double u, const double* v, int n, const double*, int,
                           const double* amu, const double* asd, double* out_vals,
                           int stride_vals, double* out_dv, const double* phi, int stride_dv) {
    double av[NATOM], du[NATOM], dv[NATOM];
    for (int i = 0; i < n; ++i) {
        if (out_vals) {
            atom_values(u, v[i], av);
            for (int a = 0; a < NATOM; ++a)
                out_vals[a * stride_vals + i] = (av[a] - amu[a]) / asd[a];
        }
        if (out_dv) {
            detail::atom_values_grad(u, v[i], av, du, dv, true);
            const double ph = phi ? phi[i] : 1.0;
            for (int a = 0; a < NATOM; ++a)
                out_dv[a * stride_dv + i] = dv[a] * ph / asd[a];
        }
    }
}

void model_cov_generic(const double* e, const double* H, const double* atoms, int nq, int ng,
                       const int* ij, const int* ik, int p0, int pf, double* C) {
    // S[pair][a] = sum_b e[a,b] H[k,b] H[k',b]; T[(q,k)][a] = sum_b e[a,b] H[k,b] atom_q(a,b)
    const int NP = NH * (NH + 1) / 2;
    int pair_idx[NH][NH];
    int pair_k[NP], pair_k2[NP], np = 0;
    for (int k = 0; k < NH; ++k)
        for (int k2 = k; k2 < NH; ++k2) {
            pair_idx[k][k2] = pair_idx[k2][k] = np;
            pair_k[np] = k;
            pair_k2[np++] = k2;
        }
    std::vector<double> S(static_cast<std::size_t>(NP) * nq, 0.0);
    std::vector<double> T(static_cast<std::size_t>(NATOM) * NH * nq, 0.0);
    for (int a = 0; a < nq; ++a) {
        const double* w = e + static_cast<std::size_t>(a) * nq;
        // S
        for (int p = 0; p < NP; ++p) {
            const double* hk = H + static_cast<std::size_t>(pair_k[p]) * nq;
            const double* hk2 = H + static_cast<std::size_t>(pair_k2[p]) * nq;
            double acc = 0.0;
            for (int b = 0; b < nq; ++b) acc += w[b] * hk[b] * hk2[b];
            S[static_cast<std::size_t>(p) * nq + a] = acc;
        }
        // T
        for (int q = 0; q < NATOM; ++q) {
            const double* at = atoms + static_cast<std::size_t>(q) * ng + static_cast<std::size_t>(a) * nq;
            for (int k = 0; k < NH; ++k) {
                const double* hk = H + static_cast<std::size_t>(k) * nq;
                double acc = 0.0;
                for (int b = 0; b < nq; ++b) acc += w[b] * hk[b] * at[b];
                T[(static_cast<std::size_t>(q) * NH + k) * nq + a] = acc;
            }
        }
    }
    auto Hpair_dot = [&](int j, int j2, int k, int k2) {
        const double* hj = H + static_cast<std::size_t>(j) * nq;
        const double* hj2 = H + static_cast<std::size_t>(j2) * nq;
        const double* s = S.data() + static_cast<std::size_t>(pair_idx[k][k2]) * nq;
        double acc = 0.0;
        for (int a = 0; a < nq; ++a) acc += hj[a] * hj2[a] * s[a];
        return acc;
    };
    for (int i = 0; i < pf; ++i)
        for (int j = 0; j < pf; ++j) C[static_cast<std::size_t>(i) * pf + j] = 0.0;
    for (int p = 0; p < p0; ++p)
        for (int p2 = p; p2 < p0; ++p2) {
            const double v = Hpair_dot(ij[p], ij[p2], ik[p], ik[p2]);
            C[static_cast<std::size_t>(p) * pf + p2] = v;
            C[static_cast<std::size_t>(p2) * pf + p] = v;
        }
    for (int p = 0; p < p0; ++p)
        for (int q = 0; q < NATOM; ++q) {
            const double* hj = H + static_cast<std::size_t>(ij[p]) * nq;
            const double* t = T.data() + (static_cast<std::size_t>(q) * NH + ik[p]) * nq;
            double acc = 0.0;
            for (int a = 0; a < nq; ++a) acc += hj[a] * t[a];
            C[static_cast<std::size_t>(p) * pf + p0 + q] = acc;
            C[static_cast<std::size_t>(p0 + q) * pf + p] = acc;
        }
    for (int q = 0; q < NATOM; ++q)
        for (int q2 = q; q2 < NATOM; ++q2) {
            const double* a1 = atoms + static_cast<std::size_t>(q) * ng;
            const double* a2 = atoms + static_cast<std::size_t>(q2) * ng;
            double acc = 0.0;
            for (int i = 0; i < ng; ++i) acc += e[i] * a1[i] * a2[i];
            C[static_cast<std::size_t>(p0 + q) * pf + p0 + q2] = acc;
            C[static_cast<std::size_t>(p0 + q2) * pf + p0 + q] = acc;
        }
}

double objective_weights_generic(const float* A, int nrows, const float* th, const double* W,
                                 double* e) {
    double mx = -1e300;
    for (int i = 0; i < nrows; ++i) {
        const float* row = A + static_cast<std::size_t>(i) * PP;
        float acc = 0.0f;
        for (int p = 0; p < 56; ++p) acc += row[p] * th[p];
        e[i] = static_cast<double>(acc);
        mx = std::max(mx, e[i]);
    }
    double Z = 0.0;
    for (int i = 0; i < nrows; ++i) {
        e[i] = W[i] * std::exp(std::clamp(e[i] - mx, -700.0, 700.0));
        Z += e[i];
    }
    const double inv = 1.0 / Z;
    for (int i = 0; i < nrows; ++i) e[i] *= inv;
    return std::log(Z) + mx;
}

void hermite_features_generic(const double* zu, const double* zv, int n, int stride, double* hu,
                              double* hv) {
    for (int i = 0; i < n; ++i) {
        hu[i] = hv[i] = 1.0;
        hu[stride + i] = zu[i];
        hv[stride + i] = zv[i];
    }
    for (int k = 1; k < DEG; ++k) {
        const double rk = std::sqrt(static_cast<double>(k)), rk1 = 1.0 / std::sqrt(k + 1.0);
        for (int i = 0; i < n; ++i)
            hu[(k + 1) * stride + i] = (zu[i] * hu[k * stride + i] - rk * hu[(k - 1) * stride + i]) * rk1;
        for (int i = 0; i < n; ++i)
            hv[(k + 1) * stride + i] = (zv[i] * hv[k * stride + i] - rk * hv[(k - 1) * stride + i]) * rk1;
    }
}


const Kernels& generic_kernels() {
    static const Kernels k{vlog_generic, vexp_generic, syrk_generic, rowdot_generic,
                           ddot_generic, ddot4_generic, lincomb_generic,
                           fit_mu_generic, fit_as_generic, fit_softmax_generic, lincomb_rows_generic,
                           fit_eta_generic, dgemm_generic, cholesky_lower_generic,
                           trsm_lower_generic, scale_both_generic, row_sums_generic,
                           col_sums_generic, sym_gram_lower_generic,
                           hermite_moments_generic, atom_sums_generic, logpdf_z_batch_generic,
                           max_exp_generic, poly_atom_generic, poly_atom2_generic,
                           panel_sums_generic, fit_scale_generic, atom_values_batch_generic,
                           atom_grid_prepare_generic, atom_grid_row_generic, model_cov_generic,
                           objective_weights_generic, hermite_features_generic, "generic"};
    return k;
}

}  // namespace atomvine::detail
