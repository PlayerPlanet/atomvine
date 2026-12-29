// sink4 pair copula: grid, basis, Sinkhorn-Newton fit and closed-form evaluation.
//
// A dependency-free FP64 port of the numpy prototype research/sink4/fp4/{grid,sink4}.py (see
// sink4.hpp). Every formula follows the prototype; only the fixed basis is cached. The dot
// products that dominate the fit go through the dispatched kernels (kernels.hpp), so the
// AVX2/FMA path and the portable path are chosen at run time like the rest of atomvine.
#include <algorithm>
#include <atomic>
#include <atomvine/kernels.hpp>
#include <atomvine/sink4.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace atomvine::sink4 {

struct State;

namespace {

constexpr int NBUMP = (M + 3) / 2;  // binomial bumps on a stride of two nodes (32)
constexpr int MM = M * M;           // 3721
constexpr int MP = M + 2;           // padded tables (63)
constexpr int MPM = MP * MP;
constexpr int NEE = KE * KE;  // 144
constexpr int NMM = 2 * M;    // margin potentials (122)

constexpr double CLIP_ATOM = 3.5;
constexpr double SINK_TOL = 1e-11;
constexpr int SINK_MAXIT = 200;
constexpr double GRAD_TOL = 1e-7;
constexpr int FIT_MAXIT = 60;
constexpr double TRUST_LOG = 8.0;  // no node log-density moves by more than this per step
constexpr double PEN_EPS = 1e-6;
constexpr double ARM_EPS = 1e-13;  // the prototype's -1e-13 slack in the Armijo test
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();

static_assert(M % 2 == 1, "the bump basis needs an odd number of nodes");
static_assert(KE % 4 == 0 && NATOMS % 4 == 0, "dot4 blocking");

// ---- small dense linear algebra (row major) ---------------------------------------------------
// ---- small dense linear algebra (row major) ---------------------------------------------------
double ndtr(double z) { return 0.5 * std::erfc(-z * 0.70710678118654752440084436210485); }

// in-place Cholesky, lower triangle of the n x n matrix
bool chol_factor(const Kernels& kn, double* A, int n) {
    return kn.cholesky_lower(A, n);
}

// solve L L^T x = b
void chol_solve(const double* L, int n, const double* b, double* x) {
    for (int i = 0; i < n; ++i) {
        const double* li = L + i * n;
        double s = b[i];
        for (int k = 0; k < i; ++k) s -= li[k] * x[k];
        x[i] = s / li[i];
    }
    for (int i = n - 1; i >= 0; --i) {
        double s = x[i];
        for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
        x[i] = s / L[i * n + i];
    }
}

// ---- grid -----------------------------------------------------------------------------------
struct Grid {
    double z[M], u[M], ut[MP], w[M + 1], invw[M + 1], m[M];
    std::uint16_t lut[16384];

    Grid() {
        const double step = (ZMAX - (-ZMAX)) / (M - 1);
        for (int i = 0; i < M; ++i) z[i] = -ZMAX + i * step;
        z[M - 1] = ZMAX;
        for (int i = 0; i < M; ++i) u[i] = ndtr(z[i]);
        ut[0] = 0.0;
        for (int i = 0; i < M; ++i) ut[i + 1] = u[i];
        ut[M + 1] = 1.0;
        for (int i = 0; i <= M; ++i) {
            w[i] = ut[i + 1] - ut[i];
            invw[i] = 1.0 / w[i];
        }
        double mt[MP] = {};
        for (int i = 0; i <= M; ++i) {
            mt[i] += w[i] / 2;
            mt[i + 1] += w[i] / 2;
        }
        for (int i = 0; i < M; ++i) m[i] = mt[i + 1];
        m[0] += mt[0];
        m[M - 1] += mt[M + 1];
        for (int k = 0; k < 16384; ++k) {
            const double x = (k + 0.5) / 16384.0;
            int i = 0;
            while (i < M && ut[i + 1] <= x) ++i;
            lut[k] = static_cast<std::uint16_t>(i);
        }
    }

    // Interval index i (0..M) of the padded nodes and position s in [0, 1] inside it, as
    // np.searchsorted(side="right"). x must not be NaN (callers check); it is clipped to [0, 1].
    void locate(double x, int& i, double& s) const {
        x = std::min(std::max(x, 0.0), 1.0);
        int k = static_cast<int>(x * 16384.0);
        if (k > 16383) k = 16383;
        i = lut[k];
        // The bin width (1/16384) is below the smallest node spacing, so the midpoint table
        // is off by at most one node; one correction step suffices.
        if (i < M && ut[i + 1] <= x)
            ++i;
        else if (i > 0 && ut[i] > x)
            --i;
        s = (x - ut[i]) * invw[i];
    }

    // linear binning in quarters: node indices and integer weights that sum to 4
    void quarters(double x, int idx[2], int wt[2]) const {
        int i;
        double s;
        locate(x, i, s);
        const int j = static_cast<int>(std::nearbyint(4.0 * s));
        idx[0] = std::min(std::max(i - 1, 0), M - 1);
        idx[1] = std::min(std::max(i, 0), M - 1);
        wt[0] = 4 - j;
        wt[1] = j;
    }
};

// ---- basis ----------------------------------------------------------------------------------
struct Basis {
    Grid g;
    double B[NBUMP][M];
    double rho[KE];
    double T[KE][NBUMP];
    double E[KE][M];
    double ET[M][KE];
    double EE[NEE][M];
    double EET[M][NEE];
    double atoms[NATOMS][MM];

    Basis() { build(); }

   private:
    static void jacobi_eigh(int n, double* A, double* d, double* V) {
        for (int i = 0; i < n; ++i)
            for (int j = 0; j < n; ++j) V[i * n + j] = (i == j) ? 1.0 : 0.0;
        for (int sweep = 0; sweep < 100; ++sweep) {
            double off = 0.0, tr = 0.0;
            for (int p = 0; p < n; ++p) {
                tr += A[p * n + p] * A[p * n + p];
                for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
            }
            if (off <= 1e-32 * tr || off == 0.0) break;
            for (int p = 0; p < n - 1; ++p) {
                for (int q = p + 1; q < n; ++q) {
                    const double apq = A[p * n + q];
                    if (apq == 0.0) continue;
                    const double app = A[p * n + p], aqq = A[q * n + q];
                    const double theta = (aqq - app) / (2.0 * apq);
                    const double t =
                        (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
                    const double c = 1.0 / std::sqrt(t * t + 1.0);
                    const double s = t * c;
                    for (int k = 0; k < n; ++k) {
                        const double akp = A[k * n + p], akq = A[k * n + q];
                        A[k * n + p] = c * akp - s * akq;
                        A[k * n + q] = s * akp + c * akq;
                    }
                    for (int k = 0; k < n; ++k) {
                        const double apk = A[p * n + k], aqk = A[q * n + k];
                        A[p * n + k] = c * apk - s * aqk;
                        A[q * n + k] = s * apk + c * aqk;
                    }
                    A[p * n + p] = app - t * apq;
                    A[q * n + q] = aqq + t * apq;
                    A[p * n + q] = 0.0;
                    A[q * n + p] = 0.0;
                    for (int k = 0; k < n; ++k) {
                        const double vkp = V[k * n + p], vkq = V[k * n + q];
                        V[k * n + p] = c * vkp - s * vkq;
                        V[k * n + q] = s * vkp + c * vkq;
                    }
                }
            }
        }
        for (int i = 0; i < n; ++i) d[i] = A[i * n + i];
        for (int i = 0; i < n - 1; ++i) {
            int b = i;
            for (int j = i + 1; j < n; ++j)
                if (d[j] < d[b]) b = j;
            if (b != i) {
                std::swap(d[i], d[b]);
                for (int k = 0; k < n; ++k) std::swap(V[k * n + i], V[k * n + b]);
            }
        }
    }

    // Demmler-Reinsch basis of the bump space: G0-orthonormal with diagonal roughness Om.
    void build() {
        const Kernels& kn = generic_kernels_for_basis();
        const double bump[5] = {1.0, 4.0, 6.0, 4.0, 1.0};
        std::memset(B, 0, sizeof(B));
        for (int k = 0; k < NBUMP; ++k) {
            const int c = -1 + 2 * k;
            for (int o = -2; o <= 2; ++o) {
                const int a = c + o;
                if (a >= 0 && a < M) B[k][a] = bump[o + 2] / 8.0;
            }
        }
        std::vector<double> G0(NBUMP * NBUMP), Om(NBUMP * NBUMP), L(NBUMP * NBUMP);
        for (int k = 0; k < NBUMP; ++k)
            for (int l = 0; l < NBUMP; ++l) {
                double s = 0.0;
                for (int a = 0; a < M; ++a) s += B[k][a] * g.m[a] * B[l][a];
                G0[k * NBUMP + l] = s;
            }
        const double dz = g.z[1] - g.z[0];
        std::vector<double> dB(NBUMP * M);
        for (int k = 0; k < NBUMP; ++k)
            for (int a = 0; a < M - 1; ++a) dB[k * M + a] = (B[k][a + 1] - B[k][a]) / dz;
        for (int k = 0; k < NBUMP; ++k)
            for (int l = 0; l < NBUMP; ++l) {
                double s = 0.0;
                for (int a = 0; a < M - 1; ++a)
                    s += dB[k * M + a] * ((g.m[a] + g.m[a + 1]) / 2) * dB[l * M + a];
                Om[k * NBUMP + l] = s;
            }
        L = G0;
        if (!chol_factor(kn, L.data(), NBUMP))
            throw std::runtime_error("sink4: bump Gram matrix is singular");
        // C = L^{-1} Om L^{-T}
        std::vector<double> X(NBUMP * NBUMP), Y(NBUMP * NBUMP), C(NBUMP * NBUMP);
        for (int col = 0; col < NBUMP; ++col)
            for (int i = 0; i < NBUMP; ++i) {
                double s = Om[i * NBUMP + col];
                for (int k = 0; k < i; ++k) s -= L[i * NBUMP + k] * X[k * NBUMP + col];
                X[i * NBUMP + col] = s / L[i * NBUMP + i];
            }
        for (int row = 0; row < NBUMP; ++row)
            for (int i = 0; i < NBUMP; ++i) {
                double s = X[row * NBUMP + i];
                for (int k = 0; k < i; ++k) s -= L[i * NBUMP + k] * Y[k * NBUMP + row];
                Y[i * NBUMP + row] = s / L[i * NBUMP + i];
            }
        for (int i = 0; i < NBUMP; ++i)
            for (int j = 0; j < NBUMP; ++j) C[i * NBUMP + j] = 0.5 * (Y[j * NBUMP + i] + Y[i * NBUMP + j]);
        std::vector<double> lam(NBUMP), V(NBUMP * NBUMP);
        jacobi_eigh(NBUMP, C.data(), lam.data(), V.data());
        for (int i = 0; i < KE; ++i) rho[i] = lam[i + 1];  // drop the constant
        for (int i = 0; i < KE; ++i) {
            double x[NBUMP];
            for (int k = 0; k < NBUMP; ++k) x[k] = V[k * NBUMP + (i + 1)];
            for (int k = NBUMP - 1; k >= 0; --k) {
                double s = x[k];
                for (int l = k + 1; l < NBUMP; ++l) s -= L[l * NBUMP + k] * x[l];
                x[k] = s / L[k * NBUMP + k];
            }
            // Eigenvectors have arbitrary signs; fix them so that stored parameters mean the same
            // on every platform: each basis function is positive at the top node (|E| > 3 there).
            double top = 0.0;
            for (int k = 0; k < NBUMP; ++k) top += x[k] * B[k][M - 1];
            const double sign = top < 0.0 ? -1.0 : 1.0;
            for (int k = 0; k < NBUMP; ++k) T[i][k] = sign * x[k];
        }
        for (int i = 0; i < KE; ++i)
            for (int a = 0; a < M; ++a) {
                double s = 0.0;
                for (int k = 0; k < NBUMP; ++k) s += T[i][k] * B[k][a];
                E[i][a] = s;
            }
        for (int i = 0; i < KE; ++i)
            for (int k = 0; k < KE; ++k)
                for (int a = 0; a < M; ++a) EE[i * KE + k][a] = E[i][a] * E[k][a];
        for (int a = 0; a < M; ++a) {
            for (int i = 0; i < KE; ++i) ET[a][i] = E[i][a];
            for (int r = 0; r < NEE; ++r) EET[a][r] = EE[r][a];
        }
        build_atoms();
    }

    // The basis is built once per process; build it with the portable kernels so that it does
    // not depend on the CPU (fits then differ between kernels only in the Newton iterations).
    static const Kernels& generic_kernels_for_basis() { return detail::generic_kernels(); }

    static double clayton(double a, double b) {
        return std::log(3.0) - 3.0 * std::log(a * b) - 2.5 * std::log(1.0 / (a * a) + 1.0 / (b * b) - 1.0);
    }
    static double gumbel(double a, double b) {
        const double x = -std::log(a), y = -std::log(b);
        const double t = x * x + y * y;
        const double r = std::sqrt(t);
        return -r + x + y + std::log(x * y) - std::log(t) + std::log1p(1.0 / r);
    }

    // Clayton(2) and Gumbel(2) log-densities in the four corners, standardised to mean 0 and
    // variance 1 under independence (on the grid masses).
    void build_atoms() {
        const double lo = ndtr(-CLIP_ATOM), hi = ndtr(CLIP_ATOM);
        double xc[M];
        for (int a = 0; a < M; ++a) xc[a] = std::min(std::max(g.u[a], lo), hi);
        std::vector<double> x(MM);
        for (int k = 0; k < NATOMS; ++k) {
            const int fkind = k / 4;   // 0 Clayton, 1 Gumbel
            const int corner = k % 4;  // (U,V) (1-U,1-V) (U,1-V) (1-U,V)
            for (int a = 0; a < M; ++a) {
                const double ua = (corner == 1 || corner == 3) ? 1.0 - xc[a] : xc[a];
                for (int b = 0; b < M; ++b) {
                    const bool flip = (corner == 1 || corner == 2);
                    const double vb = flip ? 1.0 - xc[b] : xc[b];
                    x[a * M + b] = (fkind == 0) ? clayton(ua, vb) : gumbel(ua, vb);
                }
            }
            double mu = 0.0;
            for (int a = 0; a < M; ++a) {
                double s = 0.0;
                for (int b = 0; b < M; ++b) s += x[a * M + b] * g.m[b];
                mu += g.m[a] * s;
            }
            double var = 0.0;
            for (int a = 0; a < M; ++a) {
                double s = 0.0;
                for (int b = 0; b < M; ++b) {
                    const double d = x[a * M + b] - mu;
                    s += d * d * g.m[b];
                }
                var += g.m[a] * s;
            }
            const double sd = std::sqrt(var);
            for (int i = 0; i < MM; ++i) atoms[k][i] = (x[i] - mu) / sd;
        }
    }
};

const Basis& basis() {
    static const std::unique_ptr<const Basis> b(new Basis());  // thread-safe static init
    return *b;
}

// ---- model pieces ---------------------------------------------------------------------------
// S = E^T Theta E + sum_k gamma_k F_k
void compute_S(const Basis& bs, const double* phi, double* TE, double* S) {
    const Kernels& kn = kernels();
    kn.dgemm(TE, M, phi, KE, &bs.E[0][0], M, KE, M, KE);
    kn.dgemm(S, M, &bs.ET[0][0], KE, TE, M, M, M, KE);
    const double* ga = phi + KE * KE;
    for (int k = 0; k < NATOMS; ++k) {
        const double c = ga[k];
        if (c == 0.0) continue;
        const double* at = bs.atoms[k];
        for (int i = 0; i < MM; ++i) S[i] += c * at[i];
    }
}

// K = exp(S - max S); returns the shift
double exp_kernel(const double* S, double* K) {
    double shift = S[0];
    for (int i = 1; i < MM; ++i)
        if (S[i] > shift) shift = S[i];
    for (int i = 0; i < MM; ++i) K[i] = S[i] - shift;
    kernels().vexp(K, K, MM);
    return shift;
}

// P = diag(a) K diag(b)
void scale_kernel(const double* K, const double* a, const double* b, double* P) {
    kernels().scale_both(P, K, a, b, M);
}

constexpr int SINKWORK_DOUBLES = 2 * MM + 6 * M;

// Views a caller-owned buffer, so the fitting scratch can overlay it with other phases.
struct SinkWork {
    double *K, *A;
    double *c, *rs, *gc, *da, *db, *Kb;
};

SinkWork make_sinkwork(double* p) {
    SinkWork w;
    w.K = p; p += MM;
    w.A = p; p += MM;
    w.c = p; p += M;
    w.rs = p; p += M;
    w.gc = p; p += M;
    w.da = p; p += M;
    w.db = p; p += M;
    w.Kb = p;
    return w;
}

// Sinkhorn-Newton scaling of exp(S) to the margins m (prototype sink4.sinkhorn): one Sinkhorn
// sweep and one damped Newton step on the dual potentials per iteration. Returns the shift;
// P, a, b are outputs and iters the number of iterations.
double sinkhorn_solve(const Kernels& kn, const Grid& g, const double* S, const double* b_in, SinkWork& wk,
                      double* P, double* a, double* b, int& iters) {
    const double* m = g.m;
    double* K = wk.K;
    double* c = wk.c;
    double* rs = wk.rs;
    double* gc = wk.gc;
    double* db = wk.db;
    double* da = wk.da;
    double* Kb = wk.Kb;

    const double shift = exp_kernel(S, K);
    const double* rowsK[M];
    for (int i = 0; i < M; ++i) rowsK[i] = K + i * M;
    std::memcpy(b, b_in, sizeof(double) * M);
    for (int i = 0; i < M; ++i) a[i] = m[i] / kn.ddot(K + i * M, b, M);
    int it = 0;
    for (it = 1; it <= SINK_MAXIT; ++it) {
        kn.lincomb(rowsK, a, M, Kb, M);
        for (int j = 0; j < M; ++j) b[j] = m[j] / Kb[j];
        for (int i = 0; i < M; ++i) a[i] = m[i] / kn.ddot(K + i * M, b, M);
        scale_kernel(K, a, b, P);
        kn.col_sums(P, M, c);
        bool finite = true;
        for (int j = 0; j < M; ++j)
            if (!std::isfinite(c[j])) finite = false;
        for (int j = 0; j < M; ++j) gc[j] = m[j] - c[j];
        if (!finite) break;  // overflow: the caller's line search rejects this point
        double err = 0.0;
        for (int j = 0; j < M; ++j) err = std::max(err, std::fabs(gc[j] / m[j]));
        if (err <= SINK_TOL) break;
        kn.row_sums(P, M, rs);
        // A = diag(c) - P^T (P / r) + outer(c, c) / sum(c); the last term fixes the gauge
        double* A = wk.A;
        double sumc = 0.0;
        for (int j = 0; j < M; ++j) sumc += c[j];
        // A = P^T diag(1/rs) P (lower triangle only is read by the Cholesky factor).
        kn.sym_gram_lower(P, rs, A, M);
        for (int i = 0; i < M; ++i) {
            double* Ar = A + i * M;
            for (int j = 0; j < M; ++j) Ar[j] = c[i] * c[j] / sumc - Ar[j];
            Ar[i] += c[i];
        }
        if (!chol_factor(kn, A, M)) continue;
        chol_solve(A, M, gc, db);
        for (int i = 0; i < M; ++i) da[i] = -kn.ddot(P + i * M, db, M) / rs[i];
        double f0 = 0.0;
        for (int i = 0; i < MM; ++i) f0 += P[i];
        for (int i = 0; i < M; ++i) f0 -= m[i] * (std::log(a[i]) + std::log(b[i]));
        double t = 1.0;
        while (t > 1e-3) {
            double a2[M], b2[M];
            for (int i = 0; i < M; ++i) {
                a2[i] = a[i] * std::exp(t * da[i]);
                b2[i] = b[i] * std::exp(t * db[i]);
            }
            for (int i = 0; i < M; ++i) Kb[i] = kn.ddot(K + i * M, b2, M);
            double f2 = 0.0;
            for (int i = 0; i < M; ++i) f2 += a2[i] * Kb[i];
            for (int i = 0; i < M; ++i) f2 -= m[i] * (std::log(a2[i]) + std::log(b2[i]));
            if (std::isfinite(f2) && f2 <= f0) {
                std::memcpy(a, a2, sizeof(double) * M);
                std::memcpy(b, b2, sizeof(double) * M);
                break;
            }
            t /= 2.0;
        }
    }
    if (it > SINK_MAXIT) {
        it = SINK_MAXIT;
        scale_kernel(K, a, b, P);  // as the prototype's for-else: P of the final a, b
    }
    iters = it;
    return shift;
}

// Ranks of x in [0, 1], ties ranked by index (as atomvine.to_pseudo_obs), stored as the
// 0-based sorted position of each observation: pseudo-observation = (rank + 1) / (n + 1).
// The profiled objective of the fit is the likelihood only when the binned data have the grid
// masses as margins; raw uniforms with sampling noise in their margins let weakly penalised
// fits run off along margin directions. Pseudo-observations pass through bit for bit. A bucket
// sort keeps this O(n) for spread-out data; reusing the prefix table as the placement cursor
// avoids a third n-sized buffer.
template <class Index>
void pseudo_obs_ranks(const double* x, std::size_t stride, std::size_t n, Index* ranks) {
    std::vector<Index> start(n + 1, 0), order(n);
    auto bucket = [n](double v) {
        return std::min(n - 1, static_cast<std::size_t>(v * static_cast<double>(n)));
    };
    for (std::size_t i = 0; i < n; ++i) ++start[bucket(x[i * stride]) + 1];
    for (std::size_t k = 0; k < n; ++k) start[k + 1] += start[k];
    for (std::size_t i = 0; i < n; ++i)
        order[start[bucket(x[i * stride])]++] = static_cast<Index>(i);  // index order in a bucket
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t lo = (k == 0) ? 0 : start[k - 1], hi = start[k];
        if (hi - lo > 1)
            std::stable_sort(order.begin() + lo, order.begin() + hi,
                             [x, stride](Index a, Index b) {
                                 return x[static_cast<std::size_t>(a) * stride] <
                                        x[static_cast<std::size_t>(b) * stride];
                             });
    }
    for (std::size_t r = 0; r < n; ++r) ranks[order[r]] = static_cast<Index>(r);
}

// binned counts in units of 1/16 (sums to 16 n); input already validated
void binned_counts_strided(const Grid& g, const double* u, std::size_t ustride, const double* v,
                           std::size_t vstride, std::size_t n, std::int64_t* N) {
    std::memset(N, 0, sizeof(std::int64_t) * MM);
    for (std::size_t i = 0; i < n; ++i) {
        int ia[2], ib[2], wa[2], wb[2];
        g.quarters(u[i * ustride], ia, wa);
        g.quarters(v[i * vstride], ib, wb);
        N[ia[0] * M + ib[0]] += static_cast<std::int64_t>(wa[0]) * wb[0];
        N[ia[0] * M + ib[1]] += static_cast<std::int64_t>(wa[0]) * wb[1];
        N[ia[1] * M + ib[0]] += static_cast<std::int64_t>(wa[1]) * wb[0];
        N[ia[1] * M + ib[1]] += static_cast<std::int64_t>(wa[1]) * wb[1];
    }
}

template <class Index>
void binned_counts_ranks(const Grid& g, const Index* ru, const Index* rv, std::size_t n,
                         std::int64_t* N) {
    const double denom = static_cast<double>(n) + 1.0;
    std::memset(N, 0, sizeof(std::int64_t) * MM);
    for (std::size_t i = 0; i < n; ++i) {
        int ia[2], ib[2], wa[2], wb[2];
        g.quarters((static_cast<double>(ru[i]) + 1.0) / denom, ia, wa);
        g.quarters((static_cast<double>(rv[i]) + 1.0) / denom, ib, wb);
        N[ia[0] * M + ib[0]] += static_cast<std::int64_t>(wa[0]) * wb[0];
        N[ia[0] * M + ib[1]] += static_cast<std::int64_t>(wa[0]) * wb[1];
        N[ia[1] * M + ib[0]] += static_cast<std::int64_t>(wa[1]) * wb[0];
        N[ia[1] * M + ib[1]] += static_cast<std::int64_t>(wa[1]) * wb[1];
    }
}

// ---- fit ------------------------------------------------------------------------------------
struct FitResult {
    double phi[NPHI];
    double a[M], b[M];
    double objective = NaN, grad_inf = NaN, edf = NaN, mean_loglik = NaN;
    int iterations = 0, sweeps = 0, n = 0;
    double lam = NaN, q = NaN;
};

// Overlaid fitting workspace. The accepted density Pacc, the Hessian H (kept across the
// deterministic auto-penalty chain) and the Cholesky factor Lfac (also reused for the edf
// factor) persist across phases; model(), trust-region and Hessian temporaries share `work`
// because their lifetimes do not overlap.
constexpr int MODEL_S = 0;
constexpr int MODEL_P = MODEL_S + MM;
constexpr int MODEL_TE = MODEL_P + MM;
constexpr int MODEL_SW = MODEL_TE + KE * M;
constexpr int MODEL_A = MODEL_SW + SINKWORK_DOUBLES;
constexpr int MODEL_B = MODEL_A + M;
constexpr int MODEL_NU = MODEL_B + M;
constexpr int MODEL_DOUBLES = MODEL_NU + MM;
constexpr int HESS_BIG = NPHI * NMM;  // 18544 doubles for C / ZT
constexpr int HESS_TMP = 32 * NPHI;  // one Schur block product
constexpr int WORK_DOUBLES = 2 * HESS_BIG + HESS_TMP;
static_assert(MODEL_DOUBLES <= WORK_DOUBLES, "model scratch fits in the overlay arena");
static_assert(HESS_BIG >= NEE * M, "Htt Y fits in a big region");
static_assert(NMM * NMM <= HESS_BIG, "Schur margin matrix fits in a big region");

struct Scratch {
    double Pacc[MM];  // P of the accepted parameters (P is overwritten by line-search trials)
    double H[NPHI * NPHI];
    double Lfac[NPHI * NPHI];  // quasi Cholesky factor; reused as edf factor Lc
    double gr[NPHI];
    alignas(64) double work[WORK_DOUBLES];
    // Model/line-search view inside `work` (dead whenever the Hessian workspace is active).
    double *S, *P, *TE, *a, *b, *nu;
    SinkWork sw;

    Scratch() {
        S = work + MODEL_S;
        P = work + MODEL_P;
        TE = work + MODEL_TE;
        a = work + MODEL_A;
        b = work + MODEL_B;
        nu = work + MODEL_NU;
        sw = make_sinkwork(work + MODEL_SW);
    }
};

Scratch& scratch() {
    // shared per fitting thread; reused across fits on the same thread
    static thread_local std::unique_ptr<Scratch> s(new Scratch);
    return *s;
}

class Fitter {
   public:
    Fitter(double lam, double q, bool atoms)
        : bs_(basis()), kn_(kernels()), lam_(lam), q_(q), atoms_(atoms), w_(scratch()) {}

    // N: M x M binned counts in units of 1/16
    FitResult run(const std::int64_t* N, const double* phi_init = nullptr,
                  const double* b_init = nullptr, bool quasi = false,
                  bool reuse_factor = false, bool exact_final = true);
    // Accepted node-probability matrix of the finished fit (valid until the next fit on this
    // thread). The State::build step consumes it without keeping a copy in the fit result.
    const double* fitted_P() const { return w_.Pacc; }

   private:
    const Basis& bs_;
    const Kernels& kn_;
    double lam_, q_;
    bool atoms_;
    Scratch& w_;
    double lin_[NPHI], r_[NPHI], phi_[NPHI], bstate_[M];
    int sweeps_ = 0;

    double model(const double* phi, const double* b_in);
    void gradient(const double* P, const double* phi, double* g);
    void hessian(const double* P, double* H);
};

// profiled objective at phi; leaves P, a, b of phi in the scratch
double Fitter::model(const double* phi, const double* b_in) {
    const double* m = bs_.g.m;
    compute_S(bs_, phi, w_.TE, w_.S);
    int iters = 0;
    const double shift = sinkhorn_solve(kn_, bs_.g, w_.S, b_in, w_.sw, w_.P, w_.a, w_.b, iters);
    sweeps_ += iters;
    double obj = 0.0;
    for (int i = 0; i < NPHI; ++i) obj += lin_[i] * phi[i];
    for (int i = 0; i < M; ++i) obj += m[i] * (std::log(w_.a[i]) + std::log(w_.b[i]));
    obj -= shift;
    for (int i = 0; i < NPHI; ++i) obj -= r_[i] * phi[i] * phi[i];
    return obj;
}

void Fitter::gradient(const double* P, const double* phi, double* g) {
    const Basis& bs = bs_;
    double* TE = w_.TE;
    kn_.dgemm(TE, M, &bs.E[0][0], M, P, M, KE, M, M);
    double gt[KE * KE], ga[NATOMS];
    kn_.dgemm(gt, KE, TE, M, &bs.ET[0][0], KE, KE, KE, M);
    for (int k = 0; k < NATOMS; k += 4)
        kn_.ddot4(bs.atoms[k], bs.atoms[k + 1], bs.atoms[k + 2], bs.atoms[k + 3], P, MM, ga + k);
    for (int i = 0; i < KE * KE; ++i) g[i] = lin_[i] - gt[i] - 2.0 * r_[i] * phi[i];
    for (int k = 0; k < NATOMS; ++k) {
        const int i = KE * KE + k;
        g[i] = lin_[i] - ga[k] - 2.0 * r_[i] * phi[i];
    }
}

// Hessian of the profiled objective (without the penalty): the tensor second-moment matrix of
// the features under P minus its Schur complement on the margin potentials.
void Fitter::hessian(const double* P, double* H) {
    const Basis& bs = bs_;
    const Kernels& kn = kn_;
    // Overlay layout (all scratch temporaries are dead outside this call):
    //   big0 (HESS_BIG): Htt Y / Htt G / C (NMM x NPHI)
    //   big1 (HESS_BIG): Ysub / atom PF / PTR / Mm / ZT
    //   small (HESS_TMP): PET, EP, then the Schur block product Tmp
    double* big0 = w_.work;
    double* big1 = w_.work + HESS_BIG;
    double* small = w_.work + 2 * HESS_BIG;
    double* Y = big0;
    // Y = EE P (144 x 61), a dense product of fixed basis rows with P.
    kn.dgemm(Y, M, &bs.EE[0][0], M, P, M, NEE, M, M);
    // Htt[(i,j)][(k,l)] = Y[(i,k)] . EE[(j,l)]: the upper triangle only needs the 78 rows
    // (i,k) with k >= i; compact them and do one dgemm against EET.
    {
        double* Ysub = big1;
        int rr = 0;
        for (int i = 0; i < KE; ++i)
            for (int k = i; k < KE; ++k, ++rr)
                std::memcpy(Ysub + rr * M, Y + (i * KE + k) * M, sizeof(double) * M);
        double* G = big0;  // 78 x NEE fits in a big region; Y is dead after compaction
        kn.dgemm(G, NEE, Ysub, M, &bs.EET[0][0], NEE, (KE * (KE + 1)) / 2, NEE, M);
        rr = 0;
        for (int i = 0; i < KE; ++i)
            for (int k = i; k < KE; ++k, ++rr) {
                const double* grow = G + rr * NEE;
                for (int j = 0; j < KE; ++j)
                    for (int l = 0; l < KE; ++l) {
                        if (k == i && l < j) continue;
                        const int r1 = i * KE + j;
                        const int r2 = k * KE + l;
                        const double val = grow[j * KE + l];
                        H[r1 * NPHI + r2] = val;
                        if (r2 != r1) H[r2 * NPHI + r1] = val;
                    }
            }
    }
    // Hta (144 x 8), Haa (8 x 8) and the atom margin rows of C.
    double* C = big0;  // (NMM x NPHI) transposed layout for the triangular solve
    double* Catom = C;
    double* PF = big1;
    double ht[KE * KE];
    double row[M], col[M];
    double te[KE * M];
    for (int k = 0; k < NATOMS; ++k) {
        const double* at = bs.atoms[k];
        double* pf = PF;  // one atom product at a time
        for (int idx = 0; idx < MM; ++idx) pf[idx] = P[idx] * at[idx];
        kn.row_sums(pf, M, row);
        kn.col_sums(pf, M, col);
        const int cf = NEE + k;
        for (int a = 0; a < M; ++a) {
            Catom[a * NPHI + cf] = row[a];
            Catom[(M + a) * NPHI + cf] = col[a];
        }
        // T = E * PF_k (12 x 61), then T * E^T (12 x 12)
        kn.dgemm(te, M, &bs.E[0][0], M, pf, M, KE, M, M);
        kn.dgemm(ht, KE, te, M, &bs.ET[0][0], KE, KE, KE, M);
        for (int i = 0; i < KE; ++i)
            for (int j = 0; j < KE; ++j) {
                const int r = i * KE + j;
                const double val = ht[r];
                H[r * NPHI + NEE + k] = val;
                H[(NEE + k) * NPHI + r] = val;
            }
        // Atom-atom block rows are complete for l >= k while PF_k is live.
        for (int l = k; l < NATOMS; ++l) {
            const double val = kn.ddot(pf, bs.atoms[l], MM);
            H[(NEE + k) * NPHI + NEE + l] = val;
            H[(NEE + l) * NPHI + NEE + k] = val;
        }
    }
    // Schur complement of the margin potentials
    double* PTR = big1;  // (M x M) transpose of P
    for (int a = 0; a < M; ++a)
        for (int b = 0; b < M; ++b) PTR[b * M + a] = P[a * M + b];
    // P E^T stored transposed as (KE x M): PET[j, a] = sum_b P[a,b] E[j,b]
    double* PET = small;  // (KE x M), 732 doubles
    kn.dgemm(PET, M, &bs.E[0][0], M, PTR, M, KE, M, M);
    // EP = E P (KE x M)
    double* EP = small + KE * M;
    kn.dgemm(EP, M, &bs.E[0][0], M, P, M, KE, M, M);
    for (int i = 0; i < KE; ++i) {
        const double* Ei = bs.E[i];
        for (int j = 0; j < KE; ++j) {
            const int f = i * KE + j;
            const double* Ej = bs.E[j];
            const double* PEj = PET + j * M;
            const double* EPi = EP + i * M;
            for (int a = 0; a < M; ++a) {
                C[a * NPHI + f] = Ei[a] * PEj[a];
                C[(M + a) * NPHI + f] = EPi[a] * Ej[a];
            }
        }
    }
    // margins of the current P (the prototype uses P.sum(axis=1) / P.sum(axis=0))
    double* Mm = big1;  // reuses PTR's region
    for (int i = 0; i < NMM * NMM; ++i) Mm[i] = 0.0;
    for (int i = 0; i < M; ++i) {
        double* mi = Mm + i * NMM;
        double* mj = Mm + (M + i) * NMM;
        double rsum = 0.0, csum = 0.0;
        for (int j = 0; j < M; ++j) {
            mi[M + j] = P[i * M + j];
            mj[j] = P[j * M + i];
            rsum += P[i * M + j];
            csum += P[j * M + i];
        }
        mi[i] = rsum;
        mj[M + i] = csum;
    }
    // Mm is PSD with the exact null vector [1; -1]; a rank-one shift fixes the gauge (the
    // prototype uses a pseudo-inverse, which gives the same Schur complement).
    {
        double scale = 0.0;
        for (int i = 0; i < NMM; ++i) scale += Mm[i * NMM + i];
        const double al = scale / NMM / NMM;
        for (int i = 0; i < NMM; ++i)
            for (int j = 0; j < NMM; ++j) Mm[i * NMM + j] += al * ((i < M) == (j < M) ? 1.0 : -1.0);
    }
    if (chol_factor(kn, Mm, NMM)) {
        // Solve L X = C (X = ZT^T), then H -= ZT ZT^T = X^T X, upper blocks only.
        kn.trsm_lower(Mm, NMM, C, NPHI);
        double* ZT = big1;  // reuses Mm's region after the triangular solve
        for (int a = 0; a < NMM; ++a)
            for (int f = 0; f < NPHI; ++f) ZT[f * NMM + a] = C[a * NPHI + f];
        double* Tmp = small;  // reuses PET/EP after C is built
        constexpr int BLK = 32;
        for (int f0 = 0; f0 < NPHI; f0 += BLK) {
            const int rows = std::min(BLK, NPHI - f0);
            const int ncols = NPHI - f0;
            kn.dgemm(Tmp, ncols, ZT + f0 * NMM, NMM, C + f0, NPHI, rows, ncols, NMM);
            for (int ii = 0; ii < rows; ++ii) {
                const int f = f0 + ii;
                const double* trow = Tmp + static_cast<std::size_t>(ii) * ncols;
                for (int jj = 0; jj < ncols; ++jj) {
                    const int g = f0 + jj;
                    if (g < f) continue;
                    const double val = trow[jj];
                    H[f * NPHI + g] -= val;
                    if (g != f) H[g * NPHI + f] -= val;
                }
            }
        }
    }
    // (H + H^T) / 2
    for (int f = 0; f < NPHI; ++f)
        for (int g = f + 1; g < NPHI; ++g) {
            const double s = 0.5 * (H[f * NPHI + g] + H[g * NPHI + f]);
            H[f * NPHI + g] = s;
            H[g * NPHI + f] = s;
        }
}

FitResult Fitter::run(const std::int64_t* N, const double* phi_init,
                      const double* b_init, bool quasi, bool reuse_factor,
                      bool exact_final) {
    const Basis& bs = bs_;
    const double* m = bs.g.m;
    double total = 0.0;
    for (int i = 0; i < MM; ++i) total += static_cast<double>(N[i]);
    const double nobs = std::round(total / 16.0);
    double* nu = w_.nu;
    for (int i = 0; i < MM; ++i) nu[i] = N[i] / total;
    for (int i = 0; i < KE; ++i)
        for (int j = 0; j < KE; ++j)
            r_[i * KE + j] = PEN_EPS + (lam_ / nobs) * std::pow(bs.rho[i] + bs.rho[j], q_);
    const double rg = atoms_ ? (PEN_EPS + lam_ / nobs) : 1e12;  // 1e12 pins gamma at zero
    for (int k = 0; k < NATOMS; ++k) r_[KE * KE + k] = rg;
    // data part of the gradient
    double* TE = w_.TE;
    const double* rowsN[M];
    for (int a = 0; a < M; ++a) rowsN[a] = nu + a * M;
    for (int i = 0; i < KE; ++i) kn_.lincomb(rowsN, bs.E[i], M, TE + i * M, M);
    for (int i = 0; i < KE; ++i)
        for (int j = 0; j < KE; ++j) lin_[i * KE + j] = kn_.ddot(TE + i * M, bs.E[j], M);
    for (int k = 0; k < NATOMS; ++k) lin_[KE * KE + k] = kn_.ddot(bs.atoms[k], nu, MM);

    if (phi_init)
        std::memcpy(phi_, phi_init, sizeof(phi_));
    else
        std::memset(phi_, 0, sizeof(phi_));
    if (b_init)
        std::memcpy(bstate_, b_init, sizeof(bstate_));
    else
        for (int i = 0; i < M; ++i) bstate_[i] = 1.0;
    sweeps_ = 0;
    double obj = model(phi_, bstate_);
    double aacc[M];
    std::memcpy(bstate_, w_.b, sizeof(double) * M);
    std::memcpy(aacc, w_.a, sizeof(double) * M);
    std::memcpy(w_.Pacc, w_.P, sizeof(double) * MM);
    int its = 0;
    bool grad_current = false;
    double* gr = w_.gr;
    double* S = w_.S;
    double* A = w_.H;
    double* Lfac = w_.Lfac;
    bool have_factor = false;
    bool factor_pd = false;
    constexpr int refresh = 5;
    if (quasi) {
        const double* cov = reuse_factor ? w_.H : nullptr;
        if (cov) {
            std::memcpy(Lfac, cov, sizeof(double) * NPHI * NPHI);
            for (int i = 0; i < NPHI; ++i) Lfac[i * NPHI + i] += 2.0 * r_[i];
            factor_pd = chol_factor(kn_, Lfac, NPHI);
            have_factor = true;
        }
    }
    for (int iter = 0; iter < FIT_MAXIT; ++iter) {
        if (!grad_current) {
            gradient(w_.Pacc, phi_, gr);
            grad_current = true;
        }
        double gmax = 0.0;
        for (int i = 0; i < NPHI; ++i) gmax = std::max(gmax, std::fabs(gr[i]));
        if (gmax < GRAD_TOL) break;
        ++its;
        double step[NPHI], diagA[NPHI];
        double gs = 0.0;
        if (quasi) {
            if (!have_factor || !factor_pd || ((its - 1) % refresh == 0 && its > 1)) {
                hessian(w_.Pacc, w_.H);
                for (int i = 0; i < NPHI; ++i) w_.H[i * NPHI + i] += 2.0 * r_[i];
                for (int i = 0; i < NPHI; ++i) diagA[i] = w_.H[i * NPHI + i];
                std::memcpy(Lfac, w_.H, sizeof(double) * NPHI * NPHI);
                factor_pd = chol_factor(kn_, Lfac, NPHI);
                have_factor = true;
            }
            if (factor_pd) {
                chol_solve(Lfac, NPHI, gr, step);
                gs = kn_.ddot(gr, step, NPHI);
            } else {
                gs = -1.0;
            }
            if (!(std::isfinite(gs) && gs > 0.0)) {
                // Refresh the factor once if the cached one is unusable.
                hessian(w_.Pacc, w_.H);
                for (int i = 0; i < NPHI; ++i) w_.H[i * NPHI + i] += 2.0 * r_[i];
                for (int i = 0; i < NPHI; ++i) diagA[i] = w_.H[i * NPHI + i];
                std::memcpy(Lfac, w_.H, sizeof(double) * NPHI * NPHI);
                factor_pd = chol_factor(kn_, Lfac, NPHI);
                if (factor_pd) {
                    chol_solve(Lfac, NPHI, gr, step);
                    gs = kn_.ddot(gr, step, NPHI);
                } else {
                    for (int i = 0; i < NPHI; ++i) step[i] = gr[i] / std::max(diagA[i], 1e-8);
                    gs = kn_.ddot(gr, step, NPHI);
                }
            }
        } else {
            hessian(w_.Pacc, w_.H);
            for (int i = 0; i < NPHI; ++i) A[i * NPHI + i] += 2.0 * r_[i];
            for (int i = 0; i < NPHI; ++i) diagA[i] = A[i * NPHI + i];
            bool solved = chol_factor(kn_, A, NPHI);
            if (solved) {
                chol_solve(A, NPHI, gr, step);
                if (!(kn_.ddot(gr, step, NPHI) > 0.0)) solved = false;
            }
            if (!solved)
                for (int i = 0; i < NPHI; ++i) step[i] = gr[i] / std::max(diagA[i], 1e-8);
            gs = kn_.ddot(gr, step, NPHI);
        }
        // trust region on the log-density: max |dS| over the nodes
        kn_.dgemm(TE, M, step, KE, &bs.E[0][0], M, KE, M, KE);
        kn_.dgemm(S, M, &bs.ET[0][0], KE, TE, M, M, M, KE);
        for (int k = 0; k < NATOMS; ++k) {
            const double c = step[KE * KE + k];
            if (c == 0.0) continue;
            const double* at = bs.atoms[k];
            for (int i = 0; i < MM; ++i) S[i] += c * at[i];
        }
        double mx = 0.0;
        for (int i = 0; i < MM; ++i) mx = std::max(mx, std::fabs(S[i]));
        double t = std::min(1.0, TRUST_LOG / std::max(mx, 1e-300));
        bool ok = false;
        double tstep[NPHI];
        for (int ls = 0; ls < 30; ++ls) {
            for (int i = 0; i < NPHI; ++i) tstep[i] = phi_[i] + t * step[i];
            const double obj2 = model(tstep, bstate_);
            if (std::isfinite(obj2) && obj2 >= obj + 1e-4 * t * gs - ARM_EPS) {
                ok = true;
                if (quasi) {
                    std::memcpy(phi_, tstep, sizeof(double) * NPHI);
                    std::memcpy(bstate_, w_.b, sizeof(double) * M);
                    std::memcpy(aacc, w_.a, sizeof(double) * M);
                    std::memcpy(w_.Pacc, w_.P, sizeof(double) * MM);
                    obj = obj2;
                    grad_current = false;
                } else {
                    std::memcpy(phi_, tstep, sizeof(double) * NPHI);
                    std::memcpy(bstate_, w_.b, sizeof(double) * M);
                    std::memcpy(aacc, w_.a, sizeof(double) * M);
                    std::memcpy(w_.Pacc, w_.P, sizeof(double) * MM);
                    obj = obj2;
                    grad_current = false;
                }
                break;
            }
            t /= 2.0;
        }
        if (!ok) break;
    }
    if (!grad_current) gradient(w_.Pacc, phi_, gr);
    double gmax = 0.0;
    for (int i = 0; i < NPHI; ++i) gmax = std::max(gmax, std::fabs(gr[i]));
    bool use_exact = !quasi || exact_final || !factor_pd;
    if (use_exact) {
        hessian(w_.Pacc, w_.H);  // also kept as the exact covariance for the next candidate
    }
    double edf = NaN;
    {
        // trace((H + R)^{-1} H) = NPHI - 2 sum_i r_i ((H + R)^{-1})_ii, from the Cholesky factor.
        // Lc shares the quasi factor buffer: when the existing factor is reused no copy is needed.
        double* Lc = Lfac;
        bool pd = false;
        if (use_exact) {
            std::memcpy(Lc, w_.H, sizeof(double) * NPHI * NPHI);
            for (int i = 0; i < NPHI; ++i) Lc[i * NPHI + i] += 2.0 * r_[i];
            pd = chol_factor(kn_, Lc, NPHI);
            if (!pd) {
                double dmax = 0.0;
                for (int i = 0; i < NPHI; ++i)
                    dmax = std::max(dmax, std::fabs(w_.H[i * NPHI + i] + 2.0 * r_[i]));
                std::memcpy(Lc, w_.H, sizeof(double) * NPHI * NPHI);
                for (int i = 0; i < NPHI; ++i) Lc[i * NPHI + i] += 2.0 * r_[i] + 1e-10 * dmax;
                pd = chol_factor(kn_, Lc, NPHI);
            }
        } else {
            pd = true;
        }
        if (pd) {
            // Only the diagonal of Linv^T Linv is needed: form one column of Linv at a time.
            double col[NPHI];
            edf = static_cast<double>(NPHI);
            for (int i = 0; i < NPHI; ++i) {
                col[i] = 1.0 / Lc[i * NPHI + i];
                for (int k = i + 1; k < NPHI; ++k) {
                    const double* lk = Lc + k * NPHI;
                    double s = 0.0;
                    for (int m = i; m < k; ++m) s += lk[m] * col[m];
                    col[k] = (-s) * (1.0 / lk[k]);
                }
                double d = 0.0;
                for (int k = i; k < NPHI; ++k) d += col[k] * col[k];
                edf -= 2.0 * r_[i] * d;
            }
        }
    }
    FitResult res;
    std::memcpy(res.phi, phi_, sizeof(phi_));
    std::memcpy(res.a, aacc, sizeof(double) * M);
    std::memcpy(res.b, bstate_, sizeof(double) * M);
    res.objective = obj;
    res.grad_inf = gmax;
    res.edf = edf;
    res.iterations = its;
    res.sweeps = sweeps_;
    res.n = static_cast<int>(std::min(nobs, 2147483647.0));
    res.lam = lam_;
    res.q = q_;
    double mean_ll = obj;
    for (int i = 0; i < NPHI; ++i) mean_ll += r_[i] * phi_[i] * phi_[i];
    for (int i = 0; i < M; ++i) mean_ll -= 2.0 * m[i] * std::log(m[i]);
    res.mean_loglik = mean_ll;
    return res;
}

}  // namespace

RankBins::RankBins(std::size_t n) : idx0_(n), idx1_(n), wt0_(n), wt1_(n) {
    const Grid& g = basis().g;
    const double denom = static_cast<double>(n) + 1.0;
    for (std::size_t r = 0; r < n; ++r) {
        int idx[2], wt[2];
        g.quarters((static_cast<double>(r) + 1.0) / denom, idx, wt);
        idx0_[r] = static_cast<std::uint8_t>(idx[0]);
        idx1_[r] = static_cast<std::uint8_t>(idx[1]);
        wt0_[r] = static_cast<std::uint8_t>(wt[0]);
        wt1_[r] = static_cast<std::uint8_t>(wt[1]);
    }
}

void RankBins::counts(const int* ra, const int* rb, std::size_t n, std::int64_t* out) const {
    std::memset(out, 0, sizeof(std::int64_t) * MM);
    for (std::size_t i = 0; i < n; ++i) {
        const std::size_t a = static_cast<std::size_t>(ra[i]);
        const std::size_t b = static_cast<std::size_t>(rb[i]);
        const int ia0 = idx0_[a], ia1 = idx1_[a], ib0 = idx0_[b], ib1 = idx1_[b];
        const int wa0 = wt0_[a], wa1 = wt1_[a], wb0 = wt0_[b], wb1 = wt1_[b];
        out[ia0 * M + ib0] += static_cast<std::int64_t>(wa0) * wb0;
        out[ia0 * M + ib1] += static_cast<std::int64_t>(wa0) * wb1;
        out[ia1 * M + ib0] += static_cast<std::int64_t>(wa1) * wb0;
        out[ia1 * M + ib1] += static_cast<std::int64_t>(wa1) * wb1;
    }
}

// ---- fitted state and evaluation --------------------------------------------------------------
double margin_error_of(const double* P) {
    const double* m = basis().g.m;
    double err = 0.0;
    for (int i = 0; i < M; ++i) {
        double rs = 0.0, cs = 0.0;
        for (int j = 0; j < M; ++j) {
            rs += P[i * M + j];
            cs += P[j * M + i];
        }
        err = std::max(err, std::max(std::fabs(rs - m[i]), std::fabs(cs - m[i])) / m[i]);
    }
    return std::isfinite(err) ? err : std::numeric_limits<double>::infinity();
}

// The reverse-direction tables are exact transposes of the forward ones:
//   Dt1[i,j] = P[jj,ii] / (m_jj m_ii) = Dt0[j,i]
//   cum1[i,j] = trapezoid_j(Dt1[i,:]) = Id[j,i]
// (identical arithmetic order), so only the forward tables are stored. The double cumulative
// needed by cdf() and the contiguous reversed cumulative needed by hinv2() are built lazily
// on first use, keeping the persistent state compact for the fitting/evaluation/vine paths
// (which use Dt/cum/Id/eval_batch directly). The node-density matrix P is consumed while
// building and not retained.
struct State {
    FitResult r;
    bool fitted = false;
    double margin_err = NaN;
    double Dt[MPM];  // padded node densities
    double cum[MPM]; // cumulative trapezoid of Dt along the second argument
    double Id[MPM];  // cumulative trapezoid of Dt along the first argument
    mutable std::once_flag icum_once, cum1_once;
    mutable std::unique_ptr<double[]> Icum;  // cumulative trapezoid of cum along the first argument
    mutable std::unique_ptr<double[]> Cum1;  // transpose layout of Id: Cum1[i,j] = Id[j,i]
    mutable std::atomic<const double*> Icum_fast{nullptr};
    mutable std::atomic<const double*> Cum1_fast{nullptr};

    void build(const double* P) {
        const Grid& g = basis().g;
        const double* m = g.m;
        margin_err = margin_error_of(P);
        for (int i = 0; i < MP; ++i) {
            const int ii = std::min(std::max(i - 1, 0), M - 1);
            for (int j = 0; j < MP; ++j) {
                const int jj = std::min(std::max(j - 1, 0), M - 1);
                Dt[i * MP + j] = P[ii * M + jj] / (m[ii] * m[jj]);
            }
        }
        for (int i = 0; i < MP; ++i) {
            double* cc = cum + i * MP;
            const double* dd = Dt + i * MP;
            cc[0] = 0.0;
            for (int j = 0; j < MP - 1; ++j) cc[j + 1] = cc[j] + g.w[j] * (dd[j] + dd[j + 1]) / 2;
        }
        for (int j = 0; j < MP; ++j) Id[j] = 0.0;
        for (int i = 0; i < MP - 1; ++i)
            for (int j = 0; j < MP; ++j) {
                const int a = i * MP + j, b = (i + 1) * MP + j;
                Id[b] = Id[a] + g.w[i] * (Dt[a] + Dt[b]) / 2;
            }
    }

    const double* icum() const {
        if (const double* p = Icum_fast.load(std::memory_order_acquire)) return p;
        std::call_once(icum_once, [this] {
            const Grid& g = basis().g;
            std::unique_ptr<double[]> t(new double[MPM]);
            for (int j = 0; j < MP; ++j) t[j] = 0.0;
            for (int i = 0; i < MP - 1; ++i)
                for (int j = 0; j < MP; ++j) {
                    const int a = i * MP + j, b = (i + 1) * MP + j;
                    t[b] = t[a] + g.w[i] * (cum[a] + cum[b]) / 2;
                }
            Icum = std::move(t);
            Icum_fast.store(Icum.get(), std::memory_order_release);
        });
        return Icum_fast.load(std::memory_order_acquire);
    }

    const double* cum1() const {
        if (const double* p = Cum1_fast.load(std::memory_order_acquire)) return p;
        std::call_once(cum1_once, [this] {
            std::unique_ptr<double[]> t(new double[MPM]);
            for (int i = 0; i < MP; ++i)
                for (int j = 0; j < MP; ++j) t[i * MP + j] = Id[j * MP + i];
            Cum1 = std::move(t);
            Cum1_fast.store(Cum1.get(), std::memory_order_release);
        });
        return Cum1_fast.load(std::memory_order_acquire);
    }

    double pdf(double u, double v) const {
        if (std::isnan(u) || std::isnan(v)) return NaN;
        const Grid& g = basis().g;
        int i, j;
        double s, t;
        g.locate(u, i, s);
        g.locate(v, j, t);
        const double* d = Dt + i * MP + j;
        return (1 - s) * ((1 - t) * d[0] + t * d[1]) + s * ((1 - t) * d[MP] + t * d[MP + 1]);
    }

    // int_0^y c(x, t) dt, conditioning on the first argument for k = 0 and the second for k = 1
    double h(int k, double x, double y) const {
        if (std::isnan(x) || std::isnan(y)) return NaN;
        const Grid& g = basis().g;
        int i, j;
        double s, t;
        g.locate(x, i, s);
        g.locate(y, j, t);
        double c0, d0, d1;
        if (k == 0) {
            const double* d = Dt;
            const double* cm = cum;
            c0 = (1 - s) * cm[i * MP + j] + s * cm[(i + 1) * MP + j];
            d0 = (1 - s) * d[i * MP + j] + s * d[(i + 1) * MP + j];
            d1 = (1 - s) * d[i * MP + j + 1] + s * d[(i + 1) * MP + j + 1];
        } else {
            // Dt1[i,j] = Dt[j,i], cum1[i,j] = Id[j,i]
            const double* idj = Id + j * MP;
            const double* dj = Dt + j * MP;
            const double* dj1 = Dt + (j + 1) * MP;
            c0 = (1 - s) * idj[i] + s * idj[i + 1];
            d0 = (1 - s) * dj[i] + s * dj[i + 1];
            d1 = (1 - s) * dj1[i] + s * dj1[i + 1];
        }
        // Clamped to [0, 1]: rounding can leave the row total a few ulp off 1, and vine
        // recursions feed h-values back in as arguments (NaN passes through).
        const double hv = c0 + g.w[j] * (d0 * t + (d1 - d0) * t * t / 2);
        return std::min(std::max(hv, 0.0), 1.0);
    }

    // y with h(k, x, y) = q: binary search on the interpolated cumulative row, then the root of
    // one quadratic in the form that stays stable as the density slope vanishes
    double hinv(int k, double x, double q) const {
        if (std::isnan(x) || std::isnan(q)) return NaN;
        const Grid& g = basis().g;
        int i;
        double s;
        g.locate(x, i, s);
        q = std::min(std::max(q, 0.0), 1.0);
        int lo = 0, hi = MP;  // last index with the interpolated row <= q
        if (k == 0) {
            const double* c0 = cum + i * MP;
            const double* c1 = cum + (i + 1) * MP;
            while (hi - lo > 1) {
                const int mid = (lo + hi) >> 1;
                if ((1 - s) * c0[mid] + s * c1[mid] <= q)
                    lo = mid;
                else
                    hi = mid;
            }
            const int j = std::min(lo, M);
            const double rowj = (1 - s) * c0[j] + s * c1[j];
            const double* d = Dt;
            const double d0 = (1 - s) * d[i * MP + j] + s * d[(i + 1) * MP + j];
            const double d1 = (1 - s) * d[i * MP + j + 1] + s * d[(i + 1) * MP + j + 1];
            const double rhs = std::max(q - rowj, 0.0) / g.w[j];
            const double disc = std::sqrt(std::max(d0 * d0 + 2.0 * (d1 - d0) * rhs, 0.0));
            const double den = d0 + disc;
            double t = (den > 0.0) ? 2.0 * rhs / den : 0.0;
            t = std::min(std::max(t, 0.0), 1.0);
            return g.ut[j] + g.w[j] * t;
        }
        return hinv1_with(x, q, cum1());
    }

    double hinv1_with(double x, double q, const double* cm) const {
        if (std::isnan(x) || std::isnan(q)) return NaN;
        const Grid& g = basis().g;
        int i;
        double s;
        g.locate(x, i, s);
        q = std::min(std::max(q, 0.0), 1.0);
        const double* c0 = cm + i * MP;
        const double* c1 = cm + (i + 1) * MP;
        int lo = 0, hi = MP;  // last index with the interpolated row <= q
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if ((1 - s) * c0[mid] + s * c1[mid] <= q)
                lo = mid;
            else
                hi = mid;
        }
        const int j = std::min(lo, M);
        const double rowj = (1 - s) * c0[j] + s * c1[j];
        const double* dj = Dt + j * MP;
        const double* dj1 = Dt + (j + 1) * MP;
        const double d0 = (1 - s) * dj[i] + s * dj[i + 1];
        const double d1 = (1 - s) * dj1[i] + s * dj1[i + 1];
        const double rhs = std::max(q - rowj, 0.0) / g.w[j];
        const double disc = std::sqrt(std::max(d0 * d0 + 2.0 * (d1 - d0) * rhs, 0.0));
        const double den = d0 + disc;
        double t = (den > 0.0) ? 2.0 * rhs / den : 0.0;
        t = std::min(std::max(t, 0.0), 1.0);
        return g.ut[j] + g.w[j] * t;
    }

    void hinv2_batch(const double* pv, double* out, std::size_t n) const {
        if (n == 0) return;
        const double* cm = cum1();
        for (std::size_t k = 0; k < n; ++k)
            out[k] = hinv1_with(pv[2 * k + 1], pv[2 * k], cm);
    }

    // C(u, v) = int_0^u int_0^v c: the density is bilinear on every cell, so the double
    // integral is exact. With G_l(v) = int_0^v of padded row l,
    //   C = sum_{l<i} w_l (G_l + G_{l+1}) / 2 + w_i ((s - s^2/2) G_i + s^2/2 G_{i+1}),
    // and the first sum is read from the tables Icum and Id.
    double cdf_with(double u, double v, const double* ic) const {
        if (std::isnan(u) || std::isnan(v)) return NaN;
        const Grid& g = basis().g;
        int i, j;
        double s, t;
        g.locate(u, i, s);
        g.locate(v, j, t);
        const double ct0 = t - t * t / 2, ct1 = t * t / 2;
        const double wj = g.w[j];
        auto G = [&](int l) {
            const double* d = Dt + l * MP + j;
            return cum[l * MP + j] + wj * (ct0 * d[0] + ct1 * d[1]);
        };
        const int ij = i * MP + j;
        const double below = ic[ij] + wj * (ct0 * Id[ij] + ct1 * Id[ij + 1]);
        const double c = below + g.w[i] * ((s - s * s / 2) * G(i) + (s * s / 2) * G(i + 1));
        return std::min(std::max(c, 0.0), 1.0);
    }

    double cdf(double u, double v) const {
        if (std::isnan(u) || std::isnan(v)) return NaN;
        return cdf_with(u, v, icum());
    }

    void cdf_batch(const double* uv, double* out, std::size_t n) const {
        if (n == 0) return;
        const double* ic = icum();
        for (std::size_t k = 0; k < n; ++k) out[k] = cdf_with(uv[2 * k], uv[2 * k + 1], ic);
    }

    void eval_batch(const double* u, const double* v, double* lp, double* h1, double* h2,
                    std::size_t n, bool add_logpdf) const {
        const Grid& g = basis().g;
        const double* d0 = Dt;
        const double* cm0 = cum;
        for (std::size_t k = 0; k < n; ++k) {
            const double x = u[k], y = v[k];
            if (std::isnan(x) || std::isnan(y)) {
                if (lp) lp[k] = add_logpdf ? lp[k] : NaN;
                if (h1) h1[k] = NaN;
                if (h2) h2[k] = NaN;
                continue;
            }
            int i, j;
            double s, t;
            g.locate(x, i, s);
            g.locate(y, j, t);
            if (lp) {
                const double* d = d0 + i * MP + j;
                const double pdfv =
                    (1 - s) * ((1 - t) * d[0] + t * d[1]) +
                    s * ((1 - t) * d[MP] + t * d[MP + 1]);
                const double lv = std::log(pdfv);
                if (add_logpdf) lp[k] += lv; else lp[k] = lv;
            }
            if (h1) {
                const double c0 = (1 - s) * cm0[i * MP + j] + s * cm0[(i + 1) * MP + j];
                const double dd0 = (1 - s) * d0[i * MP + j] + s * d0[(i + 1) * MP + j];
                const double dd1 = (1 - s) * d0[i * MP + j + 1] + s * d0[(i + 1) * MP + j + 1];
                const double hv = c0 + g.w[j] * (dd0 * t + (dd1 - dd0) * t * t / 2);
                h1[k] = std::min(std::max(hv, 0.0), 1.0);
            }
            if (h2) {
                // Dt1[j,i] = Dt[i,j], cum1[j,i] = Id[i,j]
                const double c0 = (1 - t) * Id[i * MP + j] + t * Id[i * MP + j + 1];
                const double dd0 = (1 - t) * d0[i * MP + j] + t * d0[i * MP + j + 1];
                const double dd1 = (1 - t) * d0[(i + 1) * MP + j] + t * d0[(i + 1) * MP + j + 1];
                const double hv = c0 + g.w[i] * (dd0 * s + (dd1 - dd0) * s * s / 2);
                h2[k] = std::min(std::max(hv, 0.0), 1.0);
            }
        }
    }
};

namespace {

std::shared_ptr<const State> make_state(const FitResult& r, const double* P, bool fitted) {
    auto st = std::make_shared<State>();
    st->r = r;
    st->fitted = fitted;
    st->build(P);
    return st;
}

void check_phi(const std::vector<double>& phi) {
    if (phi.size() != static_cast<std::size_t>(NPHI))
        throw std::invalid_argument("sink4: expected 152 parameters (144 basis terms, then 8 atom weights)");
    for (double x : phi)
        if (!std::isfinite(x)) throw std::invalid_argument("sink4: parameters must be finite");
}

FitResult unfitted_result(const std::vector<double>& phi) {
    FitResult r;
    std::copy(phi.begin(), phi.end(), r.phi);
    return r;
}

std::shared_ptr<const State> from_sinkhorn(const std::vector<double>& phi) {
    FitResult r = unfitted_result(phi);
    std::vector<double> TE(KE * M), S(MM), P(MM);
    compute_S(basis(), r.phi, TE.data(), S.data());
    std::vector<double> ones(M, 1.0);
    std::vector<double> swmem(SINKWORK_DOUBLES);
    SinkWork wk = make_sinkwork(swmem.data());
    int iters = 0;
    sinkhorn_solve(kernels(), basis().g, S.data(), ones.data(), wk, P.data(), r.a, r.b, iters);
    r.sweeps = iters;
    if (!(margin_error_of(P.data()) <= 1e-8))
        throw std::invalid_argument("sink4: Sinkhorn did not converge for these parameters (too extreme)");
    return make_state(r, P.data(), false);
}

void validate_settings(const FitSettings& settings) {
    if (!settings.automatic && !(std::isfinite(settings.lam) && settings.lam >= 0.0 &&
                                 std::isfinite(settings.q) && settings.q >= 0.0))
        throw std::invalid_argument("sink4: lam and q must be finite and non-negative");
}

std::shared_ptr<const State> fit_state_from_counts(const std::int64_t* N, const FitSettings& settings) {
    validate_settings(settings);
    if (!settings.automatic) {
        Fitter f(settings.lam, settings.q, settings.atoms);
        FitResult r = f.run(N);
        return make_state(r, f.fitted_P(), true);
    }
    // The smooth default candidate (lam=3, q=4) is fitted with the exact Newton path, the
    // same path as a fixed-penalty fit, so if it wins it is returned without a second fit.
    // The other penalties warm-start from the previous candidate with lagged exact Hessian
    // (chord) steps refreshed every few iterations, and read an approximate effective df off
    // the last factor. The winner (and any candidate within a small AIC margin) is then
    // verified with an exact fit, so stored outputs match the fixed-penalty path bit for bit.
    constexpr int NC = 6;
    FitResult res[NC];
    std::vector<double> res0_P(MM);
    {
        Fitter f(CANDIDATES[0][0], CANDIDATES[0][1], settings.atoms);
        res[0] = f.run(N);
        std::memcpy(res0_P.data(), f.fitted_P(), sizeof(double) * MM);
    }
    for (int c = 1; c < NC; ++c) {
        Fitter f(CANDIDATES[c][0], CANDIDATES[c][1], settings.atoms);
        res[c] = f.run(N, res[c - 1].phi, res[c - 1].b, true, true, false);
    }
    double score[NC];
    int approx_best = 0;
    for (int c = 0; c < NC; ++c) {
        score[c] = res[c].n * res[c].mean_loglik - 2.0 * res[c].edf;
        if (score[c] > score[approx_best]) approx_best = c;
    }
    // Exact verification bit for bit; the threshold is wide compared with the observed edf
    // approximation error (< 0.3), so only near ties pay for extra exact fits.
    constexpr double kFallbackMargin = 2.0;  // AIC units
    const double threshold = score[approx_best] - kFallbackMargin;
    int best = -1;
    double best_aic = -std::numeric_limits<double>::infinity();
    FitResult best_res;
    std::vector<double> best_P(MM);
    for (int c = 0; c < NC; ++c) {
        if (score[c] < threshold) continue;
        FitResult exact;
        const double* exact_P = nullptr;
        if (c == 0) {
            exact = res[0];
            exact_P = res0_P.data();
        } else {
            Fitter f(CANDIDATES[c][0], CANDIDATES[c][1], settings.atoms);
            exact = f.run(N);
            exact_P = f.fitted_P();
        }
        const double aic = exact.n * exact.mean_loglik - 2.0 * exact.edf;
        if (aic > best_aic) {  // NaN never wins; ties keep the smoother candidate
            best_aic = aic;
            best = c;
            best_res = exact;
            std::memcpy(best_P.data(), exact_P, sizeof(double) * MM);
        }
    }
    (void)best;
    return make_state(best_res, best_P.data(), true);
}

std::shared_ptr<const State> fit_from_columns(const double* u, std::size_t ustride, const double* v,
                                              std::size_t vstride, std::size_t n,
                                              const FitSettings& settings) {
    std::vector<std::int64_t> N(MM);
    if (!settings.rank) {
        binned_counts_strided(basis().g, u, ustride, v, vstride, n, N.data());
        return fit_state_from_counts(N.data(), settings);
    }
    constexpr std::size_t kMax32 =
        static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()) - 1;
    if (n <= kMax32) {
        std::vector<std::uint32_t> ru(n), rv(n);
        pseudo_obs_ranks(u, ustride, n, ru.data());
        pseudo_obs_ranks(v, vstride, n, rv.data());
        binned_counts_ranks(basis().g, ru.data(), rv.data(), n, N.data());
    } else {
        std::vector<std::size_t> ru(n), rv(n);
        pseudo_obs_ranks(u, ustride, n, ru.data());
        pseudo_obs_ranks(v, vstride, n, rv.data());
        binned_counts_ranks(basis().g, ru.data(), rv.data(), n, N.data());
    }
    return fit_state_from_counts(N.data(), settings);
}

}  // namespace

Copula::Copula() {
    static const std::shared_ptr<const State> independence = from_sinkhorn(std::vector<double>(NPHI, 0.0));
    s_ = independence;
}

Copula Copula::fit(const double* u, const double* v, std::size_t n, const FitSettings& settings) {
    if (n < 2) throw std::invalid_argument("sink4: need at least 2 observations");
    for (std::size_t i = 0; i < n; ++i)
        if (!(u[i] >= 0.0 && u[i] <= 1.0 && v[i] >= 0.0 && v[i] <= 1.0))
            throw std::invalid_argument("sink4: data must be finite pseudo-observations in [0, 1]");
    validate_settings(settings);
    return Copula(fit_from_columns(u, 1, v, 1, n, settings));
}

Copula Copula::fit_interleaved(const double* uv, std::size_t n, const FitSettings& settings) {
    if (n < 2) throw std::invalid_argument("sink4: need at least 2 observations");
    for (std::size_t i = 0; i < n; ++i)
        if (!(uv[2 * i] >= 0.0 && uv[2 * i] <= 1.0 && uv[2 * i + 1] >= 0.0 && uv[2 * i + 1] <= 1.0))
            throw std::invalid_argument("sink4: data must be finite pseudo-observations in [0, 1]");
    validate_settings(settings);
    return Copula(fit_from_columns(uv, 2, uv + 1, 2, n, settings));
}

Copula Copula::fit_counts(const std::int64_t* counts, const FitSettings& settings) {
    std::int64_t total = 0;
    for (int i = 0; i < MM; ++i) {
        if (counts[i] < 0) throw std::invalid_argument("sink4: binned counts must be non-negative");
        total += counts[i];
    }
    if (total <= 0 || total % 16 != 0 || total / 16 < 2)
        throw std::invalid_argument("sink4: binned counts must sum to 16 * n with n >= 2");
    return Copula(fit_state_from_counts(counts, settings));
}

Copula Copula::from_parameters(const std::vector<double>& phi) {
    check_phi(phi);
    return Copula(from_sinkhorn(phi));
}

Copula Copula::from_scaling(const std::vector<double>& phi, const std::vector<double>& a,
                            const std::vector<double>& b) {
    check_phi(phi);
    if (a.size() != static_cast<std::size_t>(M) || b.size() != static_cast<std::size_t>(M))
        throw std::invalid_argument("sink4: scaling vectors must have 61 entries");
    FitResult r = unfitted_result(phi);
    std::vector<double> TE(KE * M), S(MM), K(MM), P(MM);
    compute_S(basis(), r.phi, TE.data(), S.data());
    exp_kernel(S.data(), K.data());
    std::copy(a.begin(), a.end(), r.a);
    std::copy(b.begin(), b.end(), r.b);
    scale_kernel(K.data(), r.a, r.b, P.data());
    if (!(margin_error_of(P.data()) <= 1e-8)) return from_parameters(phi);
    return Copula(make_state(r, P.data(), false));
}

double Copula::pdf(double u, double v) const { return s_->pdf(u, v); }
double Copula::logpdf(double u, double v) const { return std::log(s_->pdf(u, v)); }
void Copula::eval_batch(const double* u, const double* v, double* lp, double* h1, double* h2,
                        std::size_t n, bool add_logpdf) const {
    s_->eval_batch(u, v, lp, h1, h2, n, add_logpdf);
}
double Copula::loglik_ranks(const int* ra, const int* rb, const double* u_of, std::size_t n) const {
    const State& s = *s_;
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) total += std::log(s.pdf(u_of[ra[i]], u_of[rb[i]]));
    return total;
}
double Copula::sum_logpdf(const double* uv, std::size_t n) const {
    const State& s = *s_;
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) total += std::log(s.pdf(uv[2 * i], uv[2 * i + 1]));
    return total;
}
double Copula::cdf(double u, double v) const { return s_->cdf(u, v); }
void Copula::cdf_batch(const double* uv, double* out, std::size_t n) const {
    s_->cdf_batch(uv, out, n);
}
void Copula::hinv2_batch(const double* pv, double* out, std::size_t n) const {
    s_->hinv2_batch(pv, out, n);
}
double Copula::hfunc1(double u, double v) const { return s_->h(0, u, v); }
double Copula::hfunc2(double u, double v) const { return s_->h(1, v, u); }
double Copula::hinv1(double u, double p) const { return s_->hinv(0, u, p); }
double Copula::hinv2(double p, double v) const { return s_->hinv(1, v, p); }

std::vector<double> Copula::parameters() const { return {s_->r.phi, s_->r.phi + NPHI}; }
std::vector<double> Copula::scaling_a() const { return {s_->r.a, s_->r.a + M}; }
std::vector<double> Copula::scaling_b() const { return {s_->r.b, s_->r.b + M}; }
double Copula::margin_error() const { return s_->margin_err; }

bool Copula::fitted() const { return s_->fitted; }
double Copula::lam() const { return s_->r.lam; }
double Copula::q() const { return s_->r.q; }
double Copula::edf() const { return s_->r.edf; }
double Copula::loglik() const { return s_->fitted ? s_->r.n * s_->r.mean_loglik : NaN; }
double Copula::objective() const { return s_->r.objective; }
double Copula::grad_inf() const { return s_->r.grad_inf; }
int Copula::nobs() const { return s_->r.n; }
int Copula::iterations() const { return s_->r.iterations; }
int Copula::sinkhorn_sweeps() const { return s_->r.sweeps; }

}  // namespace atomvine::sink4
