// sink4: a Sinkhorn-normalised minimum-information pair copula (Bedford-Daneshkhah-Wilson
// 2016), reimplemented in dependency-free C++17 from the numpy prototype research/fp4/sink4.py.
//
// The algorithm is identical to the prototype (FP64 throughout): Sinkhorn-Newton normalisation,
// penalised Newton on phi=(theta, gamma) with profiled margins and the tensor Hessian including
// the Schur complement, fit_auto over six (lam, q) penalties by AIC weight 2.

#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <thread>
#include <vector>

namespace sink4 {

constexpr int M = 61;
constexpr int M2 = M * M;           // 3721
constexpr int S = M + 2;            // 63 padded nodes
constexpr int S2 = S * S;           // 3969
constexpr int Ke = 12;
constexpr int Ke2 = Ke * Ke;        // 144
constexpr int NAT = 8;              // tail atoms
constexpr int NPARAM = Ke2 + NAT;   // 152
constexpr int NMARG = 2 * M;        // 122 margin features
constexpr double CLIP = 3.5;
constexpr double SQRT1_2 = 0.70710678118654752440084436210485;
constexpr double EPS_PEN = 1e-6;

inline double ndtr(double x) { return 0.5 * std::erfc(-x * SQRT1_2); }

// ---------------------------------------------------------------------------
// small dense linear algebra (dependency-free)
// ---------------------------------------------------------------------------

// Cholesky A = L L^T (L lower). Returns false if A is not positive definite.
inline bool chol(const double* A, int n, double* L) {
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double s = A[i * n + j];
            for (int k = 0; k < j; ++k) s -= L[i * n + k] * L[j * n + k];
            if (i == j) {
                if (!(s > 0.0)) return false;
                L[i * n + i] = std::sqrt(s);
            } else {
                L[i * n + j] = s / L[j * n + j];
            }
        }
    }
    return true;
}

// Solve L L^T x = b in place (x may alias b).
inline void chol_solve(const double* L, int n, const double* b, double* x) {
    double y[512];
    for (int i = 0; i < n; ++i) {
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= L[i * n + k] * y[k];
        y[i] = s / L[i * n + i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = y[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
}

// Symmetric eigen-decomposition by cyclic Jacobi. A = V diag(eval) V^T, eigenvalues returned
// ascending with eigenvectors in the columns of evec (n x n row-major).
inline void jacobi_eigh(const double* A, int n, double* eval, double* evec) {
    std::vector<double> a(A, A + n * n);
    std::vector<double> v(n * n, 0.0);
    for (int i = 0; i < n; ++i) v[i * n + i] = 1.0;
    for (int sweep = 0; sweep < 200; ++sweep) {
        double off = 0.0, diag = 0.0;
        for (int i = 0; i < n; ++i) {
            diag += a[i * n + i] * a[i * n + i];
            for (int j = i + 1; j < n; ++j) off += a[i * n + j] * a[i * n + j];
        }
        if (off <= diag * 1e-30) break;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                double apq = a[p * n + q];
                if (std::fabs(apq) <= off * 1e-30) continue;
                double app = a[p * n + p], aqq = a[q * n + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0 ? 1.0 : -1.0) / (std::fabs(tau) + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                for (int k = 0; k < n; ++k) {
                    double akp = a[k * n + p], akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for (int k = 0; k < n; ++k) {
                    double apk = a[p * n + k], aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for (int k = 0; k < n; ++k) {
                    double vkp = v[k * n + p], vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    // sort ascending
    std::vector<int> idx(n);
    for (int i = 0; i < n; ++i) idx[i] = i;
    std::sort(idx.begin(), idx.end(), [&](int x, int y) { return a[x * n + x] < a[y * n + y]; });
    for (int i = 0; i < n; ++i) {
        eval[i] = a[idx[i] * n + idx[i]];
        for (int j = 0; j < n; ++j) evec[j * n + i] = v[j * n + idx[i]];
    }
}

// ---------------------------------------------------------------------------
// Grid
// ---------------------------------------------------------------------------

struct Grid {
    double z[M], u[M], ut[S], w[M + 1], mt[S], m[M];

    Grid() { build(); }

    void build() {
        const double dz = 2.0 * 3.6 / (M - 1);
        for (int i = 0; i < M; ++i) {
            z[i] = -3.6 + i * dz;
            u[i] = ndtr(z[i]);
        }
        ut[0] = 0.0;
        for (int i = 0; i < M; ++i) ut[i + 1] = u[i];
        ut[M + 1] = 1.0;
        for (int i = 0; i <= M; ++i) w[i] = ut[i + 1] - ut[i];
        // trapezoid masses of the padded nodes
        std::memset(mt, 0, sizeof(mt));
        for (int i = 0; i <= M; ++i) {
            mt[i] += w[i] / 2.0;
            mt[i + 1] += w[i] / 2.0;
        }
        for (int i = 0; i < M; ++i) m[i] = mt[i + 1];
        m[0] += mt[0];
        m[M - 1] += mt[M + 1];
    }

    // interval index i in 0..M and position s in [0,1] for x clipped to [0,1]
    inline void locate(double x, int& i, double& s) const {
        x = x < 0.0 ? 0.0 : (x > 1.0 ? 1.0 : x);
        // searchsorted(ut, x, side="right") - 1, clipped to [0, M]
        int lo = 0, hi = M + 2;
        while (lo < hi) {
            int mid = (lo + hi) >> 1;
            if (ut[mid] <= x) lo = mid + 1; else hi = mid;
        }
        i = lo - 1;
        if (i < 0) i = 0;
        if (i > M) i = M;
        s = (x - ut[i]) / w[i];
    }

    // M x M matrix of linear-binning counts (integer, units of 1/16, sums to 16 n).
    void counts(const double* uu, const double* vv, size_t n, double* N) const {
        std::memset(N, 0, sizeof(double) * M2);
        for (size_t p = 0; p < n; ++p) {
            int iu, iv; double su, sv;
            locate(uu[p], iu, su);
            locate(vv[p], iv, sv);
            int ju = (int)std::nearbyint(4.0 * su);
            int jv = (int)std::nearbyint(4.0 * sv);
            int iu0 = iu - 1, iu1 = iu;
            if (iu0 < 0) iu0 = 0;
            if (iu1 > M - 1) iu1 = M - 1;
            int iv0 = iv - 1, iv1 = iv;
            if (iv0 < 0) iv0 = 0;
            if (iv1 > M - 1) iv1 = M - 1;
            double wu0 = (double)(4 - ju), wu1 = (double)ju;
            double wv0 = (double)(4 - jv), wv1 = (double)jv;
            N[iu0 * M + iv0] += wu0 * wv0;
            N[iu0 * M + iv1] += wu0 * wv1;
            N[iu1 * M + iv0] += wu1 * wv0;
            N[iu1 * M + iv1] += wu1 * wv1;
        }
    }
};

// ---------------------------------------------------------------------------
// Basis (Demmler-Reinsch basis of the bump space, tail atoms)
// ---------------------------------------------------------------------------

struct Basis {
    Grid g;
    double E[Ke * M];              // (Ke, M) row-major
    double rho[Ke];
    double atoms[NAT * M2];        // (8, M, M) row-major

    Basis() { build(); }

    void build() {
        const int K = 32;  // bump centres -1, 1, ..., 61
        // B (K, M): binomial bumps / 8
        static const double BUMP[5] = {1.0, 4.0, 6.0, 4.0, 1.0};
        double B[K * M];
        std::memset(B, 0, sizeof(B));
        for (int k = 0; k < K; ++k) {
            int c = -1 + 2 * k;
            for (int off = -2; off <= 2; ++off) {
                int a = c + off;
                if (a >= 0 && a < M) B[k * M + a] = BUMP[off + 2] / 8.0;
            }
        }
        const double dz = g.z[1] - g.z[0];
        // G0 = (B * m) @ B^T  (K, K)
        double G0[K * K];
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                double s = 0.0;
                for (int a = 0; a < M; ++a) s += B[i * M + a] * g.m[a] * B[j * M + a];
                G0[i * K + j] = s;
            }
        }
        // dB = diff(B)/dz (K, M-1), wmid = (m[:-1]+m[1:])/2
        double wmid[M - 1];
        for (int a = 0; a < M - 1; ++a) wmid[a] = (g.m[a] + g.m[a + 1]) / 2.0;
        double Om[K * K];
        for (int i = 0; i < K; ++i) {
            for (int j = 0; j < K; ++j) {
                double s = 0.0;
                for (int a = 0; a < M - 1; ++a) {
                    double dbi = (B[i * M + a + 1] - B[i * M + a]) / dz;
                    double dbj = (B[j * M + a + 1] - B[j * M + a]) / dz;
                    s += dbi * wmid[a] * dbj;
                }
                Om[i * K + j] = s;
            }
        }
        // generalised eigenproblem Om C = G0 C rho, C^T G0 C = I
        // G0 = L L^T; A = L^{-1} Om L^{-T}; Jacobi.
        double L[K * K];
        chol(G0, K, L);
        // Y = L^{-1} Om  (forward solve L Y = Om, K RHS)
        double Y[K * K];
        for (int j = 0; j < K; ++j) {
            for (int i = 0; i < K; ++i) {
                double s = Om[i * K + j];
                for (int k = 0; k < i; ++k) s -= L[i * K + k] * Y[k * K + j];
                Y[i * K + j] = s / L[i * K + i];
            }
        }
        // A = Y L^{-T}  =>  A L^T = Y  =>  L A^T = Y^T. Solve L Z = Y^T (Z = A^T).
        double A[K * K];
        {
            double Z[K * K];
            for (int j = 0; j < K; ++j) {  // column j of Z
                for (int i = 0; i < K; ++i) {
                    double s = Y[j * K + i];  // Y^T[i][j] = Y[j][i]
                    for (int k = 0; k < i; ++k) s -= L[i * K + k] * Z[k * K + j];
                    Z[i * K + j] = s / L[i * K + i];
                }
            }
            for (int i = 0; i < K; ++i)
                for (int j = 0; j < K; ++j) A[i * K + j] = Z[j * K + i];
        }
        // symmetrise (roundoff cleanup)
        for (int i = 0; i < K; ++i)
            for (int j = i + 1; j < K; ++j) {
                double s = 0.5 * (A[i * K + j] + A[j * K + i]);
                A[i * K + j] = A[j * K + i] = s;
            }
        double eval[K], Q[K * K];
        jacobi_eigh(A, K, eval, Q);
        // C = L^{-T} Q  (back-substitution L^T C = Q)
        double C[K * K];
        for (int k = 0; k < K; ++k) {
            for (int i = K - 1; i >= 0; --i) {
                double s = Q[i * K + k];
                for (int j = i + 1; j < K; ++j) s -= L[j * K + i] * C[j * K + k];
                C[i * K + k] = s / L[i * K + i];
            }
        }
        // eigenvalues ascending (eval already ascending); drop the constant (rho[0]=0)
        for (int i = 0; i < Ke; ++i) rho[i] = eval[i + 1];
        // E = C[:, 1:Ke+1]^T @ B  (Ke, M)
        for (int i = 0; i < Ke; ++i) {
            for (int a = 0; a < M; ++a) {
                double s = 0.0;
                for (int k = 0; k < K; ++k) s += C[k * K + (i + 1)] * B[k * M + a];
                E[i * M + a] = s;
            }
        }
        build_atoms();
    }

    void build_atoms() {
        double lo = ndtr(-CLIP), hi = ndtr(CLIP);
        double uc[M];
        for (int a = 0; a < M; ++a) {
            double x = g.u[a];
            if (x < lo) x = lo;
            if (x > hi) x = hi;
            uc[a] = x;
        }
        // 8 atoms: 2 functions x 4 flips, in the prototype order
        // (U,V), (1-U,1-V), (U,1-V), (1-U,V)
        static const int FLIPS[4][2] = {{0, 0}, {1, 1}, {0, 1}, {1, 0}};
        int idx = 0;
        for (int f = 0; f < 2; ++f) {
            for (int flip = 0; flip < 4; ++flip) {
                double x[M2];
                for (int a = 0; a < M; ++a) {
                    double ua = FLIPS[flip][0] ? 1.0 - uc[a] : uc[a];
                    for (int b = 0; b < M; ++b) {
                        double vb = FLIPS[flip][1] ? 1.0 - uc[b] : uc[b];
                        x[a * M + b] = (f == 0) ? clayton2_logpdf(ua, vb) : gumbel2_logpdf(ua, vb);
                    }
                }
                // mu = m @ x @ m ; sd = sqrt(m @ (x-mu)^2 @ m)
                double mu = 0.0;
                for (int a = 0; a < M; ++a)
                    for (int b = 0; b < M; ++b) mu += g.m[a] * x[a * M + b] * g.m[b];
                double var = 0.0;
                for (int a = 0; a < M; ++a)
                    for (int b = 0; b < M; ++b) {
                        double d = x[a * M + b] - mu;
                        var += g.m[a] * d * d * g.m[b];
                    }
                double sd = std::sqrt(var);
                for (int a = 0; a < M; ++a)
                    for (int b = 0; b < M; ++b)
                        atoms[idx * M2 + a * M + b] = (x[a * M + b] - mu) / sd;
                ++idx;
            }
        }
    }

    static double clayton2_logpdf(double u, double v) {
        return std::log(3.0) - 3.0 * std::log(u * v) -
               2.5 * std::log(std::pow(u, -2.0) + std::pow(v, -2.0) - 1.0);
    }
    static double gumbel2_logpdf(double u, double v) {
        double x = -std::log(u), y = -std::log(v);
        double t = x * x + y * y;
        double r = std::sqrt(t);
        return -r + x + y + std::log(x * y) - std::log(t) + std::log1p(1.0 / r);
    }
};

inline const Basis& get_basis() {
    static const Basis b;
    return b;
}

// ---------------------------------------------------------------------------
// Sinkhorn-Newton normalisation
// ---------------------------------------------------------------------------

struct SinkResult {
    double P[M2], a[M], b[M], shift;
    int it;
};

inline void sinkhorn(const double* S, const double* m, const double* b_init, SinkResult& out) {
    double shift = S[0];
    for (int i = 1; i < M2; ++i) if (S[i] > shift) shift = S[i];
    double Kmat[M2];
    for (int i = 0; i < M2; ++i) Kmat[i] = std::exp(S[i] - shift);
    double* a = out.a;
    double* b = out.b;
    if (b_init) std::memcpy(b, b_init, sizeof(double) * M);
    else for (int i = 0; i < M; ++i) b[i] = 1.0;
    // a = m / (Kmat @ b)
    for (int i = 0; i < M; ++i) {
        double s = 0.0;
        for (int j = 0; j < M; ++j) s += Kmat[i * M + j] * b[j];
        a[i] = m[i] / s;
    }
    out.it = 0;
    for (int it = 1; it <= 200; ++it) {
        out.it = it;
        // b = m / (Kmat^T @ a)
        for (int j = 0; j < M; ++j) {
            double s = 0.0;
            for (int i = 0; i < M; ++i) s += Kmat[i * M + j] * a[i];
            b[j] = m[j] / s;
        }
        // a = m / (Kmat @ b)
        for (int i = 0; i < M; ++i) {
            double s = 0.0;
            for (int j = 0; j < M; ++j) s += Kmat[i * M + j] * b[j];
            a[i] = m[i] / s;
        }
        // P = a Kmat b
        double* P = out.P;
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < M; ++j) P[i * M + j] = a[i] * Kmat[i * M + j] * b[j];
        // c = column sums
        double c[M];
        for (int j = 0; j < M; ++j) {
            double s = 0.0;
            for (int i = 0; i < M; ++i) s += P[i * M + j];
            c[j] = s;
        }
        bool finite = true;
        for (int j = 0; j < M; ++j) if (!std::isfinite(c[j])) { finite = false; break; }
        if (!finite) break;
        // relative margin error
        double gc[M];
        double rel = 0.0;
        for (int j = 0; j < M; ++j) {
            gc[j] = m[j] - c[j];
            double r = std::fabs(gc[j] / m[j]);
            if (r > rel) rel = r;
        }
        if (rel <= 1e-11) break;
        // Newton step: rows are at target; only the column residual drives it.
        double r[M];
        for (int i = 0; i < M; ++i) r[i] = m[i];  // exact row sums
        // A = diag(c) - P^T diag(1/r) P + c c^T / sum(c)
        double csum = 0.0;
        for (int j = 0; j < M; ++j) csum += c[j];
        // build A (M x M)
        double A[M * M];
        // A[j][l] = (j==l? c[j]:0) - sum_i P[i,j] P[i,l]/r[i] + c[j]*c[l]/csum
        for (int j = 0; j < M; ++j) {
            for (int l = 0; l < M; ++l) {
                double s = 0.0;
                for (int i = 0; i < M; ++i) s += P[i * M + j] * P[i * M + l] / r[i];
                A[j * M + l] = (j == l ? c[j] : 0.0) - s + c[j] * c[l] / csum;
            }
        }
        double L[M * M];
        if (!chol(A, M, L)) continue;
        double db[M];
        chol_solve(L, M, gc, db);
        // da = -(P @ db) / r
        double da[M];
        for (int i = 0; i < M; ++i) {
            double s = 0.0;
            for (int j = 0; j < M; ++j) s += P[i * M + j] * db[j];
            da[i] = -s / r[i];
        }
        // f0 = sum(P) - m.log(a) - m.log(b)
        double f0 = 0.0;
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < M; ++j) f0 += P[i * M + j];
        for (int i = 0; i < M; ++i) f0 -= m[i] * std::log(a[i]) + m[i] * std::log(b[i]);
        double t = 1.0;
        double a2[M], b2[M];
        while (t > 1e-3) {
            for (int i = 0; i < M; ++i) a2[i] = a[i] * std::exp(t * da[i]);
            for (int j = 0; j < M; ++j) b2[j] = b[j] * std::exp(t * db[j]);
            // f2 = a2 . (Kmat b2) - m.log(a2) - m.log(b2)
            double f2 = 0.0;
            for (int i = 0; i < M; ++i) {
                double s = 0.0;
                for (int j = 0; j < M; ++j) s += Kmat[i * M + j] * b2[j];
                f2 += a2[i] * s - m[i] * std::log(a2[i]) - m[i] * std::log(b2[i]);
            }
            if (std::isfinite(f2) && f2 <= f0) {
                std::memcpy(a, a2, sizeof(double) * M);
                std::memcpy(b, b2, sizeof(double) * M);
                break;
            }
            t /= 2.0;
        }
    }
    // if the loop exhausted (it == 200) without converging, recompute P from final a, b
    if (out.it == 200) {
        double* P = out.P;
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < M; ++j) P[i * M + j] = a[i] * Kmat[i * M + j] * b[j];
    }
    out.shift = shift;
}

// ---------------------------------------------------------------------------
// Model
// ---------------------------------------------------------------------------

struct Model {
    const Basis* bs;

    double theta[Ke2];
    double gamma[NAT];
    double P[M2];            // node probabilities (Sinkhorn-normalised)
    double alpha[M], beta[M];  // log Sinkhorn potentials
    double lam, q, loglik, aic;
    int newton_iters;
    double objective, grad_inf, edf, mean_loglik;
    int n;

    // evaluation tables
    double Dt[2][S2];
    double cum[2][S2];

    void build_tables() {
        const double* m = bs->g.m;
        double D[M2];
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) D[a * M + b] = P[a * M + b] / (m[a] * m[b]);
        for (int i = 0; i < S; ++i) {
            int r = i - 1;
            if (r < 0) r = 0;
            if (r > M - 1) r = M - 1;
            for (int j = 0; j < S; ++j) {
                int c = j - 1;
                if (c < 0) c = 0;
                if (c > M - 1) c = M - 1;
                Dt[0][i * S + j] = D[r * M + c];
                Dt[1][i * S + j] = D[c * M + r];
            }
        }
        const double* w = bs->g.w;
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < S; ++i) {
                cum[k][i * S + 0] = 0.0;
                for (int j = 1; j < S; ++j) {
                    cum[k][i * S + j] =
                        cum[k][i * S + j - 1] +
                        w[j - 1] * (Dt[k][i * S + j - 1] + Dt[k][i * S + j]) / 2.0;
                }
            }
        }
    }

    double margin_error() const {
        const double* m = bs->g.m;
        double D[M2];
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) D[a * M + b] = P[a * M + b] / (m[a] * m[b]);
        double e = 0.0;
        for (int a = 0; a < M; ++a) {
            double s = 0.0;
            for (int b = 0; b < M; ++b) s += D[a * M + b] * m[b];
            double d = std::fabs(s - 1.0);
            if (d > e) e = d;
        }
        for (int b = 0; b < M; ++b) {
            double s = 0.0;
            for (int a = 0; a < M; ++a) s += D[a * M + b] * m[a];
            double d = std::fabs(s - 1.0);
            if (d > e) e = d;
        }
        return e;
    }
};

// ---------------------------------------------------------------------------
// evaluation kernels
// ---------------------------------------------------------------------------

inline void pdf_kernel(const Model& mdl, const double* u, const double* v, size_t n, double* out) {
    const double* d = mdl.Dt[0];
    for (size_t p = 0; p < n; ++p) {
        int i, j; double s, t;
        mdl.bs->g.locate(u[p], i, s);
        mdl.bs->g.locate(v[p], j, t);
        double d00 = d[i * S + j], d01 = d[i * S + j + 1];
        double d10 = d[(i + 1) * S + j], d11 = d[(i + 1) * S + j + 1];
        out[p] = (1 - s) * ((1 - t) * d00 + t * d01) + s * ((1 - t) * d10 + t * d11);
    }
}

inline void hfunc1_kernel(const Model& mdl, const double* u, const double* v, size_t n, double* out) {
    const double* d = mdl.Dt[0];
    const double* c = mdl.cum[0];
    const double* w = mdl.bs->g.w;
    for (size_t p = 0; p < n; ++p) {
        int i, j; double s, t;
        mdl.bs->g.locate(u[p], i, s);
        mdl.bs->g.locate(v[p], j, t);
        double c0 = (1 - s) * c[i * S + j] + s * c[(i + 1) * S + j];
        double d0 = (1 - s) * d[i * S + j] + s * d[(i + 1) * S + j];
        double d1 = (1 - s) * d[i * S + j + 1] + s * d[(i + 1) * S + j + 1];
        out[p] = c0 + w[j] * (d0 * t + (d1 - d0) * t * t / 2.0);
    }
}

inline void hfunc2_kernel(const Model& mdl, const double* u, const double* v, size_t n, double* out) {
    const double* d = mdl.Dt[1];
    const double* c = mdl.cum[1];
    const double* w = mdl.bs->g.w;
    for (size_t p = 0; p < n; ++p) {
        int i, j; double s, t;
        mdl.bs->g.locate(v[p], i, s);  // conditioning on v
        mdl.bs->g.locate(u[p], j, t);
        double c0 = (1 - s) * c[i * S + j] + s * c[(i + 1) * S + j];
        double d0 = (1 - s) * d[i * S + j] + s * d[(i + 1) * S + j];
        double d1 = (1 - s) * d[i * S + j + 1] + s * d[(i + 1) * S + j + 1];
        out[p] = c0 + w[j] * (d0 * t + (d1 - d0) * t * t / 2.0);
    }
}

inline void hinv_kernel(const Model& mdl, int k, const double* x, const double* q, size_t n,
                        double* out) {
    const double* d = mdl.Dt[k];
    const double* c = mdl.cum[k];
    const double* w = mdl.bs->g.w;
    const double* ut = mdl.bs->g.ut;
    for (size_t p = 0; p < n; ++p) {
        int i; double s;
        mdl.bs->g.locate(x[p], i, s);
        double qq = q[p];
        if (qq < 0.0) qq = 0.0;
        if (qq > 1.0) qq = 1.0;
        // interpolated cumulative row, count entries <= qq
        int cnt = 0;
        double row_j = 0.0;
        for (int a = 0; a < S; ++a) {
            double rv = (1 - s) * c[i * S + a] + s * c[(i + 1) * S + a];
            if (rv <= qq) { ++cnt; row_j = rv; }
        }
        int j = cnt - 1;
        if (j < 0) j = 0;
        if (j > M) j = M;
        double d0 = (1 - s) * d[i * S + j] + s * d[(i + 1) * S + j];
        double d1 = (1 - s) * d[i * S + j + 1] + s * d[(i + 1) * S + j + 1];
        double rhs = (qq - row_j) / w[j];
        if (rhs < 0.0) rhs = 0.0;
        double disc = std::sqrt(std::fmax(d0 * d0 + 2.0 * (d1 - d0) * rhs, 0.0));
        double den = d0 + disc;
        double t = (den > 0.0) ? 2.0 * rhs / den : 0.0;
        if (t < 0.0) t = 0.0;
        if (t > 1.0) t = 1.0;
        out[p] = ut[j] + w[j] * t;
    }
}

// ---------------------------------------------------------------------------
// fit
// ---------------------------------------------------------------------------

// Returns H (NPARAM x NPARAM row-major) = the Hessian of <P, S> with the margin
// Schur complement subtracted.
inline void hessian(const Basis& bs, const double* P, double* H, bool schur = true) {
    const double* E = bs.E;
    const double* F = bs.atoms;
    // PE = P @ E^T (M, Ke) ; EP = E @ P (Ke, M)
    double PE[M * Ke], EP[Ke * M];
    for (int a = 0; a < M; ++a)
        for (int i = 0; i < Ke; ++i) {
            double s = 0.0;
            for (int b = 0; b < M; ++b) s += P[a * M + b] * E[i * M + b];
            PE[a * Ke + i] = s;
        }
    for (int i = 0; i < Ke; ++i)
        for (int b = 0; b < M; ++b) {
            double s = 0.0;
            for (int a = 0; a < M; ++a) s += E[i * M + a] * P[a * M + b];
            EP[i * M + b] = s;
        }
    // W[(i*Ke+k), a] = E[i,a] E[k,a] and G2[(j*Ke+l), a] = sum_b P[a,b] E[j,b] E[l,b],
    // both contiguous in a, so Htt = dot(W, G2) vectorises cleanly.
    double W[Ke2 * M], G2[Ke2 * M];
    for (int i = 0; i < Ke; ++i)
        for (int k = 0; k < Ke; ++k)
            for (int a = 0; a < M; ++a) W[(i * Ke + k) * M + a] = E[i * M + a] * E[k * M + a];
    for (int j = 0; j < Ke; ++j)
        for (int l = 0; l < Ke; ++l) {
            double* g = &G2[(j * Ke + l) * M];
            for (int a = 0; a < M; ++a) {
                double s = 0.0;
                for (int b = 0; b < M; ++b) s += P[a * M + b] * E[j * M + b] * E[l * M + b];
                g[a] = s;
            }
        }
    // Htt[(i,j),(k,l)] = sum_a E[i,a] E[k,a] G[a][j][l]
    for (int i = 0; i < Ke; ++i)
        for (int j = 0; j < Ke; ++j) {
            int r = i * Ke + j;
            for (int k = 0; k < Ke; ++k)
                for (int l = 0; l < Ke; ++l) {
                    const double* w = &W[(i * Ke + k) * M];
                    const double* g = &G2[(j * Ke + l) * M];
                    double s = 0.0;
                    for (int a = 0; a < M; ++a) s += w[a] * g[a];
                    H[r * NPARAM + k * Ke + l] = s;
                }
        }
    // Hta[(i,j),k] and Haa[k,l]; also PF margin sums for the Schur C blocks
    double PFrow[NAT][M], PFcol[NAT][M];
    for (int k = 0; k < NAT; ++k) {
        for (int a = 0; a < M; ++a) PFrow[k][a] = 0.0;
        for (int b = 0; b < M; ++b) PFcol[k][b] = 0.0;
        // Yk[i,b] = sum_a E[i,a] P[a,b] F[k,a,b]  (Ke x M), two-stage E (P . F_k) E^T
        double Yk[Ke * M];
        for (int i = 0; i < Ke; ++i)
            for (int b = 0; b < M; ++b) Yk[i * M + b] = 0.0;
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) {
                double pf = P[a * M + b] * F[k * M2 + a * M + b];
                PFrow[k][a] += pf;
                PFcol[k][b] += pf;
                for (int i = 0; i < Ke; ++i) Yk[i * M + b] += E[i * M + a] * pf;
            }
        for (int i = 0; i < Ke; ++i)
            for (int j = 0; j < Ke; ++j) {
                double s = 0.0;
                for (int b = 0; b < M; ++b) s += Yk[i * M + b] * E[j * M + b];
                int r = i * Ke + j;
                H[r * NPARAM + Ke2 + k] = s;
                H[(Ke2 + k) * NPARAM + r] = s;
            }
    }
    for (int k = 0; k < NAT; ++k)
        for (int l = 0; l < NAT; ++l) {
            double s = 0.0;
            for (int a = 0; a < M; ++a)
                for (int b = 0; b < M; ++b)
                    s += P[a * M + b] * F[k * M2 + a * M + b] * F[l * M2 + a * M + b];
            H[(Ke2 + k) * NPARAM + Ke2 + l] = s;
        }
    // Schur complement of the margin potentials (profiled out by Sinkhorn).
    if (!schur) {
        for (int r = 0; r < NPARAM; ++r)
            for (int srow = r + 1; srow < NPARAM; ++srow) {
                double v = 0.5 * (H[r * NPARAM + srow] + H[srow * NPARAM + r]);
                H[r * NPARAM + srow] = H[srow * NPARAM + r] = v;
            }
        return;
    }
    // Instead of the 2M x 2M pseudoinverse of Mm = [[diag(m), P],[P^T, diag(c)]], use the
    // block congruence Mm = L diag(diag(m), A) L^T with A = diag(c) - P^T diag(1/m) P. The
    // Schur complement C Mm^+ C^T then factorises as
    //   Cr diag(1/m) Cr^T + B^T A^+ B,   B = Cc - Cr diag(1/m) P,
    // and A^+ = (A + 11^T)^{-1} - 11^T / M^2 (A has null vector 1). Only one 61x61 Cholesky.
    const double* m = bs.g.m;
    double c[M];
    for (int b = 0; b < M; ++b) {
        double s = 0.0;
        for (int a = 0; a < M; ++a) s += P[a * M + b];
        c[b] = s;
    }
    // Cr (NPARAM x M) and Cc (NPARAM x M) cross-covariance blocks.
    double Cr[NPARAM * M], Cc[NPARAM * M];
    for (int i = 0; i < Ke; ++i)
        for (int j = 0; j < Ke; ++j) {
            int r = i * Ke + j;
            for (int a = 0; a < M; ++a) Cr[r * M + a] = E[i * M + a] * PE[a * Ke + j];
            for (int b = 0; b < M; ++b) Cc[r * M + b] = EP[i * M + b] * E[j * M + b];
        }
    for (int k = 0; k < NAT; ++k) {
        for (int a = 0; a < M; ++a) Cr[(Ke2 + k) * M + a] = PFrow[k][a];
        for (int b = 0; b < M; ++b) Cc[(Ke2 + k) * M + b] = PFcol[k][b];
    }
    // Schur1 = Cr diag(1/m) Cr^T
    for (int r = 0; r < NPARAM; ++r)
        for (int srow = 0; srow <= r; ++srow) {
            double v = 0.0;
            for (int a = 0; a < M; ++a) v += Cr[r * M + a] * Cr[srow * M + a] / m[a];
            H[r * NPARAM + srow] -= v;
            if (srow != r) H[srow * NPARAM + r] -= v;
        }
    // B = Cc - Cr W with W[a,b] = P[a,b]/m[a]  (NPARAM x M), axpy form for vectorisation
    double Wmat[M * M], B[NPARAM * M];
    for (int a = 0; a < M; ++a)
        for (int b = 0; b < M; ++b) Wmat[a * M + b] = P[a * M + b] / m[a];
    for (int r = 0; r < NPARAM; ++r)
        for (int b = 0; b < M; ++b) B[r * M + b] = Cc[r * M + b];
    for (int r = 0; r < NPARAM; ++r)
        for (int a = 0; a < M; ++a) {
            double cra = Cr[r * M + a];
            for (int b = 0; b < M; ++b) B[r * M + b] -= cra * Wmat[a * M + b];
        }
    // A = diag(c) - P^T diag(1/m) P ; N = A + 11^T (SPD)
    double N[M * M];
    for (int b = 0; b < M; ++b)
        for (int bp = 0; bp < M; ++bp) {
            double s = 0.0;
            for (int a = 0; a < M; ++a) s += Wmat[a * M + b] * P[a * M + bp];
            N[b * M + bp] = (b == bp ? c[b] : 0.0) - s + 1.0;
        }
    double L[M * M];
    if (chol(N, M, L)) {
        // X = N^{-1} B  (M x NPARAM, b-major); right-looking triangular solves across all RHS
        double Y[M * NPARAM], X[M * NPARAM];
        for (int b = 0; b < M; ++b)
            for (int r = 0; r < NPARAM; ++r) Y[b * NPARAM + r] = B[r * M + b];
        for (int k = 0; k < M; ++k) {
            double lkk = L[k * M + k];
            for (int r = 0; r < NPARAM; ++r) Y[k * NPARAM + r] /= lkk;
            for (int b = k + 1; b < M; ++b) {
                double lbk = L[b * M + k];
                if (lbk == 0.0) continue;
                for (int r = 0; r < NPARAM; ++r) Y[b * NPARAM + r] -= lbk * Y[k * NPARAM + r];
            }
        }
        for (int k = M - 1; k >= 0; --k) {
            double lkk = L[k * M + k];
            for (int r = 0; r < NPARAM; ++r) X[k * NPARAM + r] = Y[k * NPARAM + r] / lkk;
            for (int b = 0; b < k; ++b) {
                double lkb = L[k * M + b];
                if (lkb == 0.0) continue;
                for (int r = 0; r < NPARAM; ++r) Y[b * NPARAM + r] -= lkb * X[k * NPARAM + r];
            }
        }
        double u[NPARAM];
        for (int r = 0; r < NPARAM; ++r) {
            double s = 0.0;
            for (int b = 0; b < M; ++b) s += B[r * M + b];
            u[r] = s;
        }
        for (int r = 0; r < NPARAM; ++r)
            for (int srow = 0; srow <= r; ++srow) {
                double v = 0.0;
                for (int b = 0; b < M; ++b) v += B[r * M + b] * X[b * NPARAM + srow];
                v -= u[r] * u[srow] / (double)(M * M);
                H[r * NPARAM + srow] -= v;
                if (srow != r) H[srow * NPARAM + r] -= v;
            }
    }
    // symmetrise
    for (int r = 0; r < NPARAM; ++r)
        for (int srow = r + 1; srow < NPARAM; ++srow) {
            double v = 0.5 * (H[r * NPARAM + srow] + H[srow * NPARAM + r]);
            H[r * NPARAM + srow] = H[srow * NPARAM + r] = v;
        }
}

inline void gradient(const Basis& bs, const double* P, const double* phi, const double* lin,
                     const double* r, double* gr) {
    const double* E = bs.E;
    const double* F = bs.atoms;
    // gt = E P E^T
    for (int i = 0; i < Ke; ++i)
        for (int j = 0; j < Ke; ++j) {
            double s = 0.0;
            for (int a = 0; a < M; ++a)
                for (int b = 0; b < M; ++b) s += E[i * M + a] * P[a * M + b] * E[j * M + b];
            int idx = i * Ke + j;
            gr[idx] = lin[idx] - s - 2.0 * r[idx] * phi[idx];
        }
    for (int k = 0; k < NAT; ++k) {
        double s = 0.0;
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) s += F[k * M2 + a * M + b] * P[a * M + b];
        int idx = Ke2 + k;
        gr[idx] = lin[idx] - s - 2.0 * r[idx] * phi[idx];
    }
}

// model: S from phi, Sinkhorn-normalise, penalised objective. Returns P, b, obj.
inline void model_eval(const Basis& bs, const double* phi, const double* lin, const double* r,
                       const double* b_warm, bool have_warm, double* P, double* b_out,
                       double& obj) {
    const double* E = bs.E;
    const double* F = bs.atoms;
    double S[M2];
    // thetaE[i,b] = sum_j theta[i,j] E[j,b]
    double thetaE[Ke * M];
    for (int i = 0; i < Ke; ++i)
        for (int b = 0; b < M; ++b) {
            double s = 0.0;
            for (int j = 0; j < Ke; ++j) s += phi[i * Ke + j] * E[j * M + b];
            thetaE[i * M + b] = s;
        }
    for (int a = 0; a < M; ++a)
        for (int b = 0; b < M; ++b) {
            double s = 0.0;
            for (int i = 0; i < Ke; ++i) s += E[i * M + a] * thetaE[i * M + b];
            for (int k = 0; k < NAT; ++k) s += phi[Ke2 + k] * F[k * M2 + a * M + b];
            S[a * M + b] = s;
        }
    SinkResult sr;
    sinkhorn(S, bs.g.m, have_warm ? b_warm : nullptr, sr);
    std::memcpy(P, sr.P, sizeof(double) * M2);
    std::memcpy(b_out, sr.b, sizeof(double) * M);
    const double* m = bs.g.m;
    double objv = 0.0;
    for (int i = 0; i < NPARAM; ++i) objv += lin[i] * phi[i];
    for (int i = 0; i < M; ++i) objv += m[i] * (std::log(sr.a[i]) + std::log(sr.b[i]));
    objv -= sr.shift;
    for (int i = 0; i < NPARAM; ++i) objv -= r[i] * phi[i] * phi[i];
    obj = objv;
}

inline Model fit_impl(const double* u, const double* v, size_t n, double lam, double q,
                      bool atoms, int /*threads*/) {
    const Basis& bs = get_basis();
    const double* m = bs.g.m;
    const double* E = bs.E;
    const double* F = bs.atoms;

    double N[M2];
    bs.g.counts(u, v, n, N);
    double nsum = 0.0;
    for (int i = 0; i < M2; ++i) nsum += N[i];
    int nint = (int)std::round(nsum / 16.0);
    double nu[M2];
    for (int i = 0; i < M2; ++i) nu[i] = N[i] / nsum;

    double r[NPARAM];
    for (int i = 0; i < Ke; ++i)
        for (int j = 0; j < Ke; ++j)
            r[i * Ke + j] = EPS_PEN + (lam / nint) * std::pow(bs.rho[i] + bs.rho[j], q);
    for (int k = 0; k < NAT; ++k) r[Ke2 + k] = atoms ? (EPS_PEN + lam / nint) : 1e12;

    double lin[NPARAM];
    for (int i = 0; i < Ke; ++i)
        for (int j = 0; j < Ke; ++j) {
            double s = 0.0;
            for (int a = 0; a < M; ++a)
                for (int b = 0; b < M; ++b) s += E[i * M + a] * nu[a * M + b] * E[j * M + b];
            lin[i * Ke + j] = s;
        }
    for (int k = 0; k < NAT; ++k) {
        double s = 0.0;
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) s += F[k * M2 + a * M + b] * nu[a * M + b];
        lin[Ke2 + k] = s;
    }

    double phi[NPARAM];
    std::memset(phi, 0, sizeof(phi));
    double P[M2], b_warm[M], obj;
    bool have_warm = false;
    model_eval(bs, phi, lin, r, nullptr, false, P, b_warm, obj);
    have_warm = true;

    int its = 0;
    double gr[NPARAM];
    for (int iter = 0; iter < 60; ++iter) {
        gradient(bs, P, phi, lin, r, gr);
        double gmax = 0.0;
        for (int i = 0; i < NPARAM; ++i) gmax = std::fmax(gmax, std::fabs(gr[i]));
        if (gmax < 1e-7) break;
        ++its;
        double H[NPARAM * NPARAM];
        hessian(bs, P, H);
        // A = H + 2 diag(r)
        double A[NPARAM * NPARAM];
        std::memcpy(A, H, sizeof(A));
        for (int i = 0; i < NPARAM; ++i) A[i * NPARAM + i] += 2.0 * r[i];
        double step[NPARAM];
        double L[NPARAM * NPARAM];
        bool pd = chol(A, NPARAM, L);
        double gdotstep = 0.0;
        if (pd) {
            chol_solve(L, NPARAM, gr, step);
            for (int i = 0; i < NPARAM; ++i) gdotstep += gr[i] * step[i];
        } else {
            for (int i = 0; i < NPARAM; ++i) {
                double d = A[i * NPARAM + i];
                step[i] = gr[i] / (d > 1e-8 ? d : 1e-8);
            }
            for (int i = 0; i < NPARAM; ++i) gdotstep += gr[i] * step[i];
        }
        if (gdotstep <= 0.0) {
            for (int i = 0; i < NPARAM; ++i) {
                double d = A[i * NPARAM + i];
                step[i] = gr[i] / (d > 1e-8 ? d : 1e-8);
            }
            gdotstep = 0.0;
            for (int i = 0; i < NPARAM; ++i) gdotstep += gr[i] * step[i];
        }
        // dS = E^T step_theta E + sum step_gamma F
        double stepE[Ke * M];
        for (int i = 0; i < Ke; ++i)
            for (int b = 0; b < M; ++b) {
                double s = 0.0;
                for (int j = 0; j < Ke; ++j) s += step[i * Ke + j] * E[j * M + b];
                stepE[i * M + b] = s;
            }
        double dS[M2];
        double dmax = 0.0;
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) {
                double s = 0.0;
                for (int i = 0; i < Ke; ++i) s += E[i * M + a] * stepE[i * M + b];
                for (int k = 0; k < NAT; ++k) s += step[Ke2 + k] * F[k * M2 + a * M + b];
                dS[a * M + b] = s;
                double ad = std::fabs(s);
                if (ad > dmax) dmax = ad;
            }
        double t = 1.0;
        double tmax = 8.0 / (dmax > 1e-300 ? dmax : 1e-300);
        if (tmax < t) t = tmax;
        bool ok = false;
        double phi2[NPARAM], P2[M2], b2[M], obj2;
        for (int ls = 0; ls < 30; ++ls) {
            for (int i = 0; i < NPARAM; ++i) phi2[i] = phi[i] + t * step[i];
            model_eval(bs, phi2, lin, r, b_warm, true, P2, b2, obj2);
            if (std::isfinite(obj2) && obj2 >= obj + 1e-4 * t * gdotstep - 1e-13) {
                ok = true;
                break;
            }
            t /= 2.0;
        }
        if (!ok) break;
        std::memcpy(phi, phi2, sizeof(phi));
        std::memcpy(P, P2, sizeof(P));
        std::memcpy(b_warm, b2, sizeof(b2));
        obj = obj2;
    }

    // final gradient + hessian + edf
    gradient(bs, P, phi, lin, r, gr);
    double g64 = 0.0;
    for (int i = 0; i < NPARAM; ++i) g64 = std::fmax(g64, std::fabs(gr[i]));
    double H[NPARAM * NPARAM];
    hessian(bs, P, H);
    double Aedf[NPARAM * NPARAM];
    std::memcpy(Aedf, H, sizeof(Aedf));
    for (int i = 0; i < NPARAM; ++i) Aedf[i * NPARAM + i] += 2.0 * r[i];
    double Ledf[NPARAM * NPARAM];
    double edf = 0.0;
    if (chol(Aedf, NPARAM, Ledf)) {
        double x[NPARAM];
        for (int j = 0; j < NPARAM; ++j) {
            double col[NPARAM];
            for (int i = 0; i < NPARAM; ++i) col[i] = H[i * NPARAM + j];
            chol_solve(Ledf, NPARAM, col, x);
            edf += x[j];
        }
    } else {
        for (int i = 0; i < NPARAM; ++i) {
            double d = Aedf[i * NPARAM + i];
            if (d > 1e-12) edf += H[i * NPARAM + i] / d;
        }
    }

    double rphi2 = 0.0;
    for (int i = 0; i < NPARAM; ++i) rphi2 += r[i] * phi[i] * phi[i];
    double mlogm = 0.0;
    for (int i = 0; i < M; ++i) mlogm += m[i] * std::log(m[i]);
    double mean_loglik = obj + rphi2 - 2.0 * mlogm;

    Model mdl;
    mdl.bs = &bs;
    for (int i = 0; i < Ke2; ++i) mdl.theta[i] = phi[i];
    for (int k = 0; k < NAT; ++k) mdl.gamma[k] = phi[Ke2 + k];
    std::memcpy(mdl.P, P, sizeof(P));
    // alpha/beta: log potentials (recover from a final sinkhorn at the accepted phi)
    {
        double S[M2], thetaE[Ke * M];
        for (int i = 0; i < Ke; ++i)
            for (int b = 0; b < M; ++b) {
                double s = 0.0;
                for (int j = 0; j < Ke; ++j) s += phi[i * Ke + j] * E[j * M + b];
                thetaE[i * M + b] = s;
            }
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) {
                double s = 0.0;
                for (int i = 0; i < Ke; ++i) s += E[i * M + a] * thetaE[i * M + b];
                for (int k = 0; k < NAT; ++k) s += phi[Ke2 + k] * F[k * M2 + a * M + b];
                S[a * M + b] = s;
            }
        SinkResult sr;
        sinkhorn(S, m, b_warm, sr);
        for (int i = 0; i < M; ++i) mdl.alpha[i] = std::log(sr.a[i]);
        for (int i = 0; i < M; ++i) mdl.beta[i] = std::log(sr.b[i]);
        // P from the fresh sinkhorn for exact consistency of tables
        std::memcpy(mdl.P, sr.P, sizeof(sr.P));
    }
    mdl.lam = lam;
    mdl.q = q;
    mdl.n = nint;
    mdl.newton_iters = its;
    mdl.objective = obj;
    mdl.grad_inf = g64;
    mdl.edf = edf;
    mdl.mean_loglik = mean_loglik;
    mdl.loglik = (double)nint * mean_loglik;
    mdl.aic = (double)nint * mean_loglik - 2.0 * edf;
    mdl.build_tables();
    return mdl;
}

constexpr int NCAND = 6;
inline const double* candidates_lam() {
    static const double l[NCAND] = {3.0, 3.0, 1.0, 3.0, 1.0, 0.3};
    return l;
}
inline const double* candidates_q() {
    static const double q[NCAND] = {4.0, 3.0, 3.0, 2.0, 2.0, 2.0};
    return q;
}

inline Model fit_auto_impl(const double* u, const double* v, size_t n, int threads) {
    const double* lam = candidates_lam();
    const double* q = candidates_q();
    if (threads <= 1) {
        Model best;
        bool have = false;
        for (int c = 0; c < NCAND; ++c) {
            Model f = fit_impl(u, v, n, lam[c], q[c], true, 1);
            if (!have || f.aic > best.aic) {
                best = std::move(f);
                have = true;
            }
        }
        return best;
    }
    // parallelise the six candidate fits
    int nthreads = std::min(threads, NCAND);
    std::vector<Model> fits(NCAND);
    std::vector<std::thread> pool;
    std::atomic<int> next{0};
    for (int t = 0; t < nthreads; ++t) {
        pool.emplace_back([&]() {
            while (true) {
                int c = next.fetch_add(1);
                if (c >= NCAND) break;
                fits[c] = fit_impl(u, v, n, lam[c], q[c], true, 1);
            }
        });
    }
    for (auto& th : pool) th.join();
    int besti = 0;
    for (int c = 1; c < NCAND; ++c)
        if (fits[c].aic > fits[besti].aic) besti = c;
    return std::move(fits[besti]);
}

inline Model from_params_impl(const double* theta, const double* gamma) {
    const Basis& bs = get_basis();
    const double* m = bs.g.m;
    const double* E = bs.E;
    const double* F = bs.atoms;
    double S[M2];
    for (int a = 0; a < M; ++a)
        for (int b = 0; b < M; ++b) {
            double s = 0.0;
            for (int i = 0; i < Ke; ++i) {
                double te = 0.0;
                for (int j = 0; j < Ke; ++j) te += theta[i * Ke + j] * E[j * M + b];
                s += E[i * M + a] * te;
            }
            for (int k = 0; k < NAT; ++k) s += gamma[k] * F[k * M2 + a * M + b];
            S[a * M + b] = s;
        }
    SinkResult sr;
    sinkhorn(S, m, nullptr, sr);
    Model mdl;
    mdl.bs = &bs;
    for (int i = 0; i < Ke2; ++i) mdl.theta[i] = theta[i];
    for (int k = 0; k < NAT; ++k) mdl.gamma[k] = gamma[k];
    std::memcpy(mdl.P, sr.P, sizeof(sr.P));
    for (int i = 0; i < M; ++i) mdl.alpha[i] = std::log(sr.a[i]);
    for (int i = 0; i < M; ++i) mdl.beta[i] = std::log(sr.b[i]);
    mdl.lam = std::nan("");
    mdl.q = std::nan("");
    mdl.n = 0;
    mdl.newton_iters = 0;
    mdl.objective = mdl.grad_inf = mdl.edf = mdl.mean_loglik = std::nan("");
    mdl.loglik = mdl.aic = std::nan("");
    mdl.build_tables();
    return mdl;
}

}  // namespace sink4
