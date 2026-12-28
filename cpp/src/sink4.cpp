// sink4 pair copula: grid, basis, Sinkhorn-Newton fit and closed-form evaluation.
//
// A dependency-free FP64 port of the numpy prototype research/sink4/fp4/{grid,sink4}.py (see
// sink4.hpp). Every formula follows the prototype; only the fixed basis is cached. The dot
// products that dominate the fit go through the dispatched kernels (kernels.hpp), so the
// AVX2/FMA path and the portable path are chosen at run time like the rest of atomvine.
#include <algorithm>
#include <atomvine/kernels.hpp>
#include <atomvine/sink4.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#if !defined(ATOMVINE_NO_THREADS)
#include <condition_variable>
#include <mutex>
#include <thread>
#endif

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

// ---- threads --------------------------------------------------------------------------------
int resolve_threads(int n) {
#if defined(ATOMVINE_NO_THREADS)
    (void)n;
    return 1;
#else
    if (n > 0) return n;
    const unsigned hw = std::thread::hardware_concurrency();
    return hw ? static_cast<int>(hw) : 1;
#endif
}

// fn(lo, hi) over [0, nchunks), split into contiguous ranges on short-lived threads.
template <class F>
void parallel_ranges(int nchunks, int nthreads, F&& fn) {
#if !defined(ATOMVINE_NO_THREADS)
    if (nthreads > 1 && nchunks > 1) {
        const int nt = std::min(nthreads, nchunks);
        const int chunk = (nchunks + nt - 1) / nt;
        std::vector<std::thread> pool;
        pool.reserve(nt - 1);
        for (int t = 1; t < nt; ++t) {
            const int lo = t * chunk, hi = std::min(nchunks, lo + chunk);
            if (lo >= hi) break;
            pool.emplace_back([&fn, lo, hi] { fn(lo, hi); });
        }
        fn(0, std::min(nchunks, chunk));
        for (auto& th : pool) th.join();
        return;
    }
#endif
    (void)nthreads;
    fn(0, nchunks);
}

// Worker pool owned by one fit: a Newton step runs a few small parallel regions, so creating
// threads per region would cost more than the regions. With one thread it runs inline.
class Pool {
   public:
    explicit Pool(int nthreads) {
#if !defined(ATOMVINE_NO_THREADS)
        n_ = std::max(1, nthreads);
        for (int i = 1; i < n_; ++i) workers_.emplace_back([this, i] { loop(i); });
#else
        (void)nthreads;
#endif
    }
    ~Pool() {
#if !defined(ATOMVINE_NO_THREADS)
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++gen_;
        }
        cv_.notify_all();
        for (auto& t : workers_) t.join();
#endif
    }
    Pool(const Pool&) = delete;
    Pool& operator=(const Pool&) = delete;

    void run(int nchunks, const std::function<void(int, int)>& fn) {
#if !defined(ATOMVINE_NO_THREADS)
        if (n_ > 1 && nchunks > 1) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                job_ = &fn;
                nchunks_ = nchunks;
                chunk_ = (nchunks + n_ - 1) / n_;
                pending_ = n_ - 1;
                ++gen_;
            }
            cv_.notify_all();
            fn(0, std::min(nchunks, chunk_));
            std::unique_lock<std::mutex> lk(mu_);
            done_.wait(lk, [this] { return pending_ == 0; });
            return;
        }
#endif
        fn(0, nchunks);
    }

   private:
#if !defined(ATOMVINE_NO_THREADS)
    void loop(int id) {
        int seen = 0;
        for (;;) {
            const std::function<void(int, int)>* fn;
            int lo, hi;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this, seen] { return gen_ != seen; });
                seen = gen_;
                if (stop_) return;
                fn = job_;
                lo = id * chunk_;
                hi = std::min(nchunks_, lo + chunk_);
            }
            if (lo < hi) (*fn)(lo, hi);
            {
                std::lock_guard<std::mutex> lk(mu_);
                --pending_;
            }
            done_.notify_one();
        }
    }

    int n_ = 1;
    std::mutex mu_;
    std::condition_variable cv_, done_;
    const std::function<void(int, int)>* job_ = nullptr;
    int nchunks_ = 0, chunk_ = 0, pending_ = 0, gen_ = 0;
    bool stop_ = false;
    std::vector<std::thread> workers_;
#endif
};

// ---- small dense linear algebra (row major) ---------------------------------------------------
double ndtr(double z) { return 0.5 * std::erfc(-z * 0.70710678118654752440084436210485); }

// in-place Cholesky, lower triangle of the n x n matrix
bool chol_factor(const Kernels& kn, double* A, int n) {
    for (int i = 0; i < n; ++i) {
        double* ai = A + i * n;
        for (int j = 0; j <= i; ++j) {
            const double* aj = A + j * n;
            const double s = ai[j] - kn.ddot(ai, aj, j);
            if (i == j) {
                if (!(s > 0.0)) return false;
                ai[j] = std::sqrt(s);
            } else {
                ai[j] = s / aj[j];
            }
        }
    }
    return true;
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
    double z[M], u[M], ut[MP], w[M + 1], m[M];
    std::uint16_t lut[16384];

    Grid() {
        const double step = (ZMAX - (-ZMAX)) / (M - 1);
        for (int i = 0; i < M; ++i) z[i] = -ZMAX + i * step;
        z[M - 1] = ZMAX;
        for (int i = 0; i < M; ++i) u[i] = ndtr(z[i]);
        ut[0] = 0.0;
        for (int i = 0; i < M; ++i) ut[i + 1] = u[i];
        ut[M + 1] = 1.0;
        for (int i = 0; i <= M; ++i) w[i] = ut[i + 1] - ut[i];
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
        while (i < M && ut[i + 1] <= x) ++i;
        while (i > 0 && ut[i] > x) --i;
        s = (x - ut[i]) / w[i];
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
    double EE[NEE][M];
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
    const double* rowsE[KE];
    for (int j = 0; j < KE; ++j) rowsE[j] = bs.E[j];
    for (int i = 0; i < KE; ++i) kn.lincomb(rowsE, phi + i * KE, KE, TE + i * M, M);
    const double* rowsTE[KE];
    for (int i = 0; i < KE; ++i) rowsTE[i] = TE + i * M;
    for (int a = 0; a < M; ++a) {
        double c[KE];
        for (int i = 0; i < KE; ++i) c[i] = bs.E[i][a];
        kn.lincomb(rowsTE, c, KE, S + a * M, M);
    }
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
    for (int i = 0; i < MM; ++i) K[i] = std::exp(S[i] - shift);
    return shift;
}

// P = diag(a) K diag(b)
void scale_kernel(const double* K, const double* a, const double* b, double* P) {
    for (int i = 0; i < M; ++i) {
        const double av = a[i];
        const double* ki = K + i * M;
        double* pi = P + i * M;
        for (int j = 0; j < M; ++j) pi[j] = av * ki[j] * b[j];
    }
}

struct SinkWork {
    double K[MM], Pw[MM], A[MM], L[MM];
    double c[M], rs[M], gc[M], da[M], db[M], Kb[M];
};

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
        for (int j = 0; j < M; ++j) c[j] = 0.0;
        for (int i = 0; i < M; ++i) {
            const double* pi = P + i * M;
            for (int j = 0; j < M; ++j) c[j] += pi[j];
        }
        bool finite = true;
        for (int j = 0; j < M; ++j)
            if (!std::isfinite(c[j])) finite = false;
        for (int j = 0; j < M; ++j) gc[j] = m[j] - c[j];
        if (!finite) break;  // overflow: the caller's line search rejects this point
        double err = 0.0;
        for (int j = 0; j < M; ++j) err = std::max(err, std::fabs(gc[j] / m[j]));
        if (err <= SINK_TOL) break;
        for (int i = 0; i < M; ++i) {
            const double* pi = P + i * M;
            double s = 0.0;
            for (int j = 0; j < M; ++j) s += pi[j];
            rs[i] = s;
        }
        // A = diag(c) - P^T (P / r) + outer(c, c) / sum(c); the last term fixes the gauge
        double* A = wk.A;
        double sumc = 0.0;
        for (int j = 0; j < M; ++j) sumc += c[j];
        const double* rowsPw[M];
        for (int i = 0; i < M; ++i) {
            const double* __restrict pi = P + i * M;
            double* __restrict pwi = wk.Pw + i * M;
            const double ir = 1.0 / rs[i];
            for (int j = 0; j < M; ++j) pwi[j] = pi[j] * ir;
            rowsPw[i] = pwi;
        }
        // A = sum_i P[i, aa] * P[i, j] / rs[i], accumulating over i in increasing order.
        double col[M];
        for (int aa = 0; aa < M; ++aa) {
            for (int i = 0; i < M; ++i) col[i] = P[i * M + aa];
            kn.lincomb(rowsPw, col, M, A + aa * M, M);
        }
        for (int i = 0; i < M; ++i) {
            double* Ar = A + i * M;
            for (int j = 0; j < M; ++j) Ar[j] = c[i] * c[j] / sumc - Ar[j];
            Ar[i] += c[i];
        }
        std::memcpy(wk.L, A, sizeof(double) * MM);
        if (!chol_factor(kn, wk.L, M)) continue;
        chol_solve(wk.L, M, gc, db);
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

// Pseudo-observations (rank + 1) / (n + 1) of x in [0, 1], ties ranked by index (as
// atomvine.to_pseudo_obs). The profiled objective of the fit is the likelihood only when the
// binned data have the grid masses as margins; raw uniforms with sampling noise in their
// margins let weakly penalised fits run off along margin directions. Pseudo-observations pass
// through bit for bit. A bucket sort keeps this O(n) for spread-out data.
void pseudo_obs(const double* x, std::size_t n, double* out) {
    std::vector<std::size_t> start(n + 1, 0), order(n);
    auto bucket = [n](double v) {
        return std::min(n - 1, static_cast<std::size_t>(v * static_cast<double>(n)));
    };
    for (std::size_t i = 0; i < n; ++i) ++start[bucket(x[i]) + 1];
    for (std::size_t k = 0; k < n; ++k) start[k + 1] += start[k];
    std::vector<std::size_t> fill(start.begin(), start.end() - 1);
    for (std::size_t i = 0; i < n; ++i) order[fill[bucket(x[i])]++] = i;  // index order within a bucket
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t lo = start[k], hi = start[k + 1];
        if (hi - lo > 1)
            std::stable_sort(order.begin() + lo, order.begin() + hi,
                             [x](std::size_t a, std::size_t b) { return x[a] < x[b]; });
    }
    const double denom = static_cast<double>(n) + 1.0;
    for (std::size_t r = 0; r < n; ++r) out[order[r]] = (static_cast<double>(r) + 1.0) / denom;
}

// binned counts in units of 1/16 (sums to 16 n); input already validated
void binned_counts(const Grid& g, const double* u, const double* v, std::size_t n, std::int64_t* N) {
    std::memset(N, 0, sizeof(std::int64_t) * MM);
    for (std::size_t i = 0; i < n; ++i) {
        int ia[2], ib[2], wa[2], wb[2];
        g.quarters(u[i], ia, wa);
        g.quarters(v[i], ib, wb);
        N[ia[0] * M + ib[0]] += static_cast<std::int64_t>(wa[0]) * wb[0];
        N[ia[0] * M + ib[1]] += static_cast<std::int64_t>(wa[0]) * wb[1];
        N[ia[1] * M + ib[0]] += static_cast<std::int64_t>(wa[1]) * wb[0];
        N[ia[1] * M + ib[1]] += static_cast<std::int64_t>(wa[1]) * wb[1];
    }
}

// ---- fit ------------------------------------------------------------------------------------
struct FitResult {
    double phi[NPHI];
    double P[MM];
    double a[M], b[M];
    double objective = NaN, grad_inf = NaN, edf = NaN, mean_loglik = NaN;
    int iterations = 0, sweeps = 0, n = 0;
    double lam = NaN, q = NaN;
};

struct Scratch {
    double S[MM], P[MM], TE[KE * M];
    SinkWork sw;
    double a[M], b[M];
    double Pacc[MM];  // P of the accepted parameters (P is overwritten by line-search trials)
    double Y[NEE * M];
    double H[NPHI * NPHI];
    double PF[NATOMS * MM];
    double PE[M * KE], EP[KE * M], C[NPHI * NMM];
    double Mm[NMM * NMM], ZT[NPHI * NMM];
    double Lc[NPHI * NPHI], Linv[NPHI * NPHI];
    double gr[NPHI];
};

Scratch& scratch() {
    // about 1.3 MB per thread that fits; reused across fits on the same thread
    static thread_local std::unique_ptr<Scratch> s(new Scratch);
    return *s;
}

class Fitter {
   public:
    Fitter(double lam, double q, bool atoms, int threads)
        : bs_(basis()),
          kn_(kernels()),
          lam_(lam),
          q_(q),
          atoms_(atoms),
          // A Newton step has two wide parallel regions; beyond four threads synchronisation
          // costs more than it saves (fit_auto parallelises over candidates instead).
          pool_(std::min(std::max(1, threads), 4)),
          w_(scratch()) {}

    // N: M x M binned counts in units of 1/16
    FitResult run(const std::int64_t* N);

   private:
    const Basis& bs_;
    const Kernels& kn_;
    double lam_, q_;
    bool atoms_;
    Pool pool_;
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
    const double* rowsP[M];
    for (int a = 0; a < M; ++a) rowsP[a] = P + a * M;
    for (int i = 0; i < KE; ++i) kn_.lincomb(rowsP, bs.E[i], M, TE + i * M, M);
    double gt[KE * KE], ga[NATOMS];
    for (int i = 0; i < KE; ++i)
        for (int j = 0; j < KE; j += 4)
            kn_.ddot4(bs.E[j], bs.E[j + 1], bs.E[j + 2], bs.E[j + 3], TE + i * M, M, gt + i * KE + j);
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
    double* Y = w_.Y;
    // Y = EE P (144 x 61): each row is a linear combination of the rows of P.
    const double* rowsP[M];
    for (int a = 0; a < M; ++a) rowsP[a] = P + a * M;
    for (int r = 0; r < NEE; ++r) kn.lincomb(rowsP, bs.EE[r], M, Y + r * M, M);
    // Htt[(i,j)][(k,l)] = Y[(i,k)] . EE[(j,l)], upper triangle only
    auto htt_rows = [&](int c0, int c1) {
        for (int c = c0; c < c1; ++c) {
            const int i = c / KE, k = c % KE;
            const double* y = Y + (i * KE + k) * M;
            for (int j = 0; j < KE; ++j) {
                const int r1 = i * KE + j;
                const double* ee = bs.EE[j * KE];
                const int l0 = std::max(0, r1 - k * KE);
                int l = l0;
                for (; l + 4 <= KE; l += 4) {
                    double s[4];
                    kn.ddot4(ee + l * M, ee + (l + 1) * M, ee + (l + 2) * M, ee + (l + 3) * M, y, M, s);
                    const int r2 = k * KE + l;
                    for (int q = 0; q < 4; ++q) {
                        H[r1 * NPHI + r2 + q] = s[q];
                        H[(r2 + q) * NPHI + r1] = s[q];
                    }
                }
                for (; l < KE; ++l) {
                    const double s = kn.ddot(y, ee + l * M, M);
                    H[r1 * NPHI + k * KE + l] = s;
                    H[(k * KE + l) * NPHI + r1] = s;
                }
            }
        }
    };
    pool_.run(KE * KE, htt_rows);
    // Hta (144 x 8) and Haa (8 x 8)
    double* PF = w_.PF;
    for (int k = 0; k < NATOMS; ++k) {
        const double* at = bs.atoms[k];
        double* pf = PF + k * MM;
        for (int i = 0; i < MM; ++i) pf[i] = P[i] * at[i];
    }
    for (int k = 0; k < NATOMS; ++k) {
        const double* pf = PF + k * MM;
        const double* rowsPF[M];
        for (int a = 0; a < M; ++a) rowsPF[a] = pf + a * M;
        for (int i = 0; i < KE; ++i) kn.lincomb(rowsPF, bs.E[i], M, w_.TE + i * M, M);
        for (int i = 0; i < KE; ++i)
            for (int j = 0; j < KE; j += 4) {
                double s[4];
                kn.ddot4(bs.E[j], bs.E[j + 1], bs.E[j + 2], bs.E[j + 3], w_.TE + i * M, M, s);
                for (int q = 0; q < 4; ++q) {
                    H[(i * KE + j + q) * NPHI + NEE + k] = s[q];
                    H[(NEE + k) * NPHI + (i * KE + j + q)] = s[q];
                }
            }
    }
    for (int k = 0; k < NATOMS; ++k)
        for (int l = k; l < NATOMS; ++l) {
            const double s = kn.ddot(PF + k * MM, bs.atoms[l], MM);
            H[(NEE + k) * NPHI + NEE + l] = s;
            H[(NEE + l) * NPHI + NEE + k] = s;
        }
    // Schur complement of the margin potentials
    double* PE = w_.PE;
    double* EP = w_.EP;
    for (int a = 0; a < M; ++a)
        for (int i = 0; i < KE; i += 4)
            kn.ddot4(bs.E[i], bs.E[i + 1], bs.E[i + 2], bs.E[i + 3], P + a * M, M, PE + a * KE + i);
    for (int i = 0; i < KE; ++i) kn.lincomb(rowsP, bs.E[i], M, EP + i * M, M);
    double* C = w_.C;
    for (int i = 0; i < KE; ++i)
        for (int j = 0; j < KE; ++j) {
            double* crow = C + (i * KE + j) * NMM;
            for (int a = 0; a < M; ++a) {
                crow[a] = bs.E[i][a] * PE[a * KE + j];
                crow[M + a] = EP[i * M + a] * bs.E[j][a];
            }
        }
    for (int k = 0; k < NATOMS; ++k) {
        double* crow = C + (NEE + k) * NMM;
        const double* pf = PF + k * MM;
        for (int a = 0; a < M; ++a) {
            double sr = 0.0, sc = 0.0;
            for (int b = 0; b < M; ++b) {
                sr += pf[a * M + b];
                sc += pf[b * M + a];
            }
            crow[a] = sr;
            crow[M + a] = sc;
        }
    }
    // margins of the current P (the prototype uses P.sum(axis=1) / P.sum(axis=0))
    double* Mm = w_.Mm;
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
        // ZT = (L^{-1} C^T)^T (152 x 122); H -= ZT ZT^T
        double* ZT = w_.ZT;
        for (int i = 0; i < NMM; ++i) {
            const double* li = Mm + i * NMM;
            const double inv = 1.0 / li[i];
            int f = 0;
            for (; f + 4 <= NPHI; f += 4) {
                double s[4];
                kn.ddot4(ZT + f * NMM, ZT + (f + 1) * NMM, ZT + (f + 2) * NMM, ZT + (f + 3) * NMM, li, i, s);
                for (int q = 0; q < 4; ++q) ZT[(f + q) * NMM + i] = (C[(f + q) * NMM + i] - s[q]) * inv;
            }
            for (; f < NPHI; ++f) ZT[f * NMM + i] = (C[f * NMM + i] - kn.ddot(li, ZT + f * NMM, i)) * inv;
        }
        auto w_rows = [&](int g0, int g1) {
            for (int g = g0; g < g1; ++g) {
                const double* zg = ZT + g * NMM;
                H[g * NPHI + g] -= kn.ddot(zg, zg, NMM);
                int f = g + 1;
                for (; f + 4 <= NPHI; f += 4) {
                    double s[4];
                    kn.ddot4(ZT + f * NMM, ZT + (f + 1) * NMM, ZT + (f + 2) * NMM, ZT + (f + 3) * NMM, zg,
                             NMM, s);
                    for (int q = 0; q < 4; ++q) {
                        H[(f + q) * NPHI + g] -= s[q];
                        H[g * NPHI + (f + q)] -= s[q];
                    }
                }
                for (; f < NPHI; ++f) {
                    const double s = kn.ddot(ZT + f * NMM, zg, NMM);
                    H[f * NPHI + g] -= s;
                    H[g * NPHI + f] -= s;
                }
            }
        };
        pool_.run(NPHI, w_rows);
    }
    // (H + H^T) / 2
    for (int f = 0; f < NPHI; ++f)
        for (int g = f + 1; g < NPHI; ++g) {
            const double s = 0.5 * (H[f * NPHI + g] + H[g * NPHI + f]);
            H[f * NPHI + g] = s;
            H[g * NPHI + f] = s;
        }
}

FitResult Fitter::run(const std::int64_t* N) {
    const Basis& bs = bs_;
    const double* m = bs.g.m;
    double total = 0.0;
    for (int i = 0; i < MM; ++i) total += static_cast<double>(N[i]);
    const double nobs = std::round(total / 16.0);
    std::vector<double> nu(MM);
    for (int i = 0; i < MM; ++i) nu[i] = N[i] / total;
    for (int i = 0; i < KE; ++i)
        for (int j = 0; j < KE; ++j)
            r_[i * KE + j] = PEN_EPS + (lam_ / nobs) * std::pow(bs.rho[i] + bs.rho[j], q_);
    const double rg = atoms_ ? (PEN_EPS + lam_ / nobs) : 1e12;  // 1e12 pins gamma at zero
    for (int k = 0; k < NATOMS; ++k) r_[KE * KE + k] = rg;
    // data part of the gradient
    double* TE = w_.TE;
    const double* rowsN[M];
    for (int a = 0; a < M; ++a) rowsN[a] = nu.data() + a * M;
    for (int i = 0; i < KE; ++i) kn_.lincomb(rowsN, bs.E[i], M, TE + i * M, M);
    for (int i = 0; i < KE; ++i)
        for (int j = 0; j < KE; ++j) lin_[i * KE + j] = kn_.ddot(TE + i * M, bs.E[j], M);
    for (int k = 0; k < NATOMS; ++k) lin_[KE * KE + k] = kn_.ddot(bs.atoms[k], nu.data(), MM);

    std::memset(phi_, 0, sizeof(phi_));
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
    for (int iter = 0; iter < FIT_MAXIT; ++iter) {
        gradient(w_.Pacc, phi_, gr);
        grad_current = true;
        double gmax = 0.0;
        for (int i = 0; i < NPHI; ++i) gmax = std::max(gmax, std::fabs(gr[i]));
        if (gmax < GRAD_TOL) break;
        ++its;
        hessian(w_.Pacc, w_.H);
        for (int i = 0; i < NPHI; ++i) A[i * NPHI + i] += 2.0 * r_[i];
        double step[NPHI], diagA[NPHI];
        for (int i = 0; i < NPHI; ++i) diagA[i] = A[i * NPHI + i];
        bool solved = chol_factor(kn_, A, NPHI);
        if (solved) {
            chol_solve(A, NPHI, gr, step);
            if (!(kn_.ddot(gr, step, NPHI) > 0.0)) solved = false;
        }
        if (!solved)
            for (int i = 0; i < NPHI; ++i) step[i] = gr[i] / std::max(diagA[i], 1e-8);
        const double gs = kn_.ddot(gr, step, NPHI);
        // trust region on the log-density: max |dS| over the nodes
        for (int i = 0; i < KE * M; ++i) TE[i] = 0.0;
        for (int i = 0; i < KE; ++i) {
            const double* ti = step + i * KE;
            double* o = TE + i * M;
            for (int j = 0; j < KE; ++j) {
                const double c = ti[j];
                const double* ej = bs.E[j];
                for (int b = 0; b < M; ++b) o[b] += c * ej[b];
            }
        }
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) {
                double s = 0.0;
                for (int i = 0; i < KE; ++i) s += bs.E[i][a] * TE[i * M + b];
                S[a * M + b] = s;
            }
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
                std::memcpy(phi_, tstep, sizeof(double) * NPHI);
                std::memcpy(bstate_, w_.b, sizeof(double) * M);
                std::memcpy(aacc, w_.a, sizeof(double) * M);
                std::memcpy(w_.Pacc, w_.P, sizeof(double) * MM);
                obj = obj2;
                grad_current = false;
                break;
            }
            t /= 2.0;
        }
        if (!ok) break;
    }
    if (!grad_current) gradient(w_.Pacc, phi_, gr);
    double gmax = 0.0;
    for (int i = 0; i < NPHI; ++i) gmax = std::max(gmax, std::fabs(gr[i]));
    hessian(w_.Pacc, w_.H);
    for (int i = 0; i < NPHI; ++i) A[i * NPHI + i] += 2.0 * r_[i];
    double edf = NaN;
    {
        // trace((H + R)^{-1} H) = NPHI - 2 sum_i r_i ((H + R)^{-1})_ii, from the Cholesky factor
        double* Lc = w_.Lc;
        double* Linv = w_.Linv;
        std::memcpy(Lc, A, sizeof(double) * NPHI * NPHI);
        bool pd = chol_factor(kn_, Lc, NPHI);
        if (!pd) {
            double dmax = 0.0;
            for (int i = 0; i < NPHI; ++i) dmax = std::max(dmax, std::fabs(A[i * NPHI + i]));
            std::memcpy(Lc, A, sizeof(double) * NPHI * NPHI);
            for (int i = 0; i < NPHI; ++i) Lc[i * NPHI + i] += 1e-10 * dmax;
            pd = chol_factor(kn_, Lc, NPHI);
        }
        if (pd) {
            for (int i = 0; i < NPHI; ++i) {
                double* out = Linv + i * NPHI;
                const double* li = Lc + i * NPHI;
                for (int j = 0; j < i; ++j) out[j] = 0.0;
                for (int k = 0; k < i; ++k) {
                    const double c = li[k];
                    const double* lk = Linv + k * NPHI;
                    for (int j = 0; j <= k; ++j) out[j] += c * lk[j];
                }
                const double inv = 1.0 / li[i];
                for (int j = 0; j < i; ++j) out[j] = -out[j] * inv;
                out[i] = inv;
            }
            edf = static_cast<double>(NPHI);
            for (int i = 0; i < NPHI; ++i) {
                double d = 0.0;
                for (int k = i; k < NPHI; ++k) d += Linv[k * NPHI + i] * Linv[k * NPHI + i];
                edf -= 2.0 * r_[i] * d;
            }
        }
    }
    FitResult res;
    std::memcpy(res.phi, phi_, sizeof(phi_));
    std::memcpy(res.P, w_.Pacc, sizeof(double) * MM);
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
struct State {
    FitResult r;
    bool fitted = false;
    double Dt[2][MPM];   // padded node densities, one table per conditioning direction
    double cum[2][MPM];  // cumulative trapezoid along the second argument
    double Icum[MPM];    // cumulative trapezoid of cum[0] along the first argument (for the cdf)
    double Id[MPM];      // cumulative trapezoid of Dt[0] along the first argument

    void build() {
        const Grid& g = basis().g;
        const double* m = g.m;
        const double* P = r.P;
        for (int i = 0; i < MP; ++i) {
            const int ii = std::min(std::max(i - 1, 0), M - 1);
            for (int j = 0; j < MP; ++j) {
                const int jj = std::min(std::max(j - 1, 0), M - 1);
                Dt[0][i * MP + j] = P[ii * M + jj] / (m[ii] * m[jj]);
                Dt[1][i * MP + j] = P[jj * M + ii] / (m[jj] * m[ii]);
            }
        }
        for (int k = 0; k < 2; ++k) {
            for (int i = 0; i < MP; ++i) {
                double* cc = cum[k] + i * MP;
                const double* dd = Dt[k] + i * MP;
                cc[0] = 0.0;
                for (int j = 0; j < MP - 1; ++j) cc[j + 1] = cc[j] + g.w[j] * (dd[j] + dd[j + 1]) / 2;
            }
        }
        for (int j = 0; j < MP; ++j) {
            Icum[j] = 0.0;
            Id[j] = 0.0;
        }
        for (int i = 0; i < MP - 1; ++i)
            for (int j = 0; j < MP; ++j) {
                const int a = i * MP + j, b = (i + 1) * MP + j;
                Icum[b] = Icum[a] + g.w[i] * (cum[0][a] + cum[0][b]) / 2;
                Id[b] = Id[a] + g.w[i] * (Dt[0][a] + Dt[0][b]) / 2;
            }
    }

    double pdf(double u, double v) const {
        if (std::isnan(u) || std::isnan(v)) return NaN;
        const Grid& g = basis().g;
        int i, j;
        double s, t;
        g.locate(u, i, s);
        g.locate(v, j, t);
        const double* d = Dt[0] + i * MP + j;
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
        const double* d = Dt[k];
        const double* cm = cum[k];
        const double c0 = (1 - s) * cm[i * MP + j] + s * cm[(i + 1) * MP + j];
        const double d0 = (1 - s) * d[i * MP + j] + s * d[(i + 1) * MP + j];
        const double d1 = (1 - s) * d[i * MP + j + 1] + s * d[(i + 1) * MP + j + 1];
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
        const double* d = Dt[k];
        const double* c0 = cum[k] + i * MP;
        const double* c1 = cum[k] + (i + 1) * MP;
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
        const double d0 = (1 - s) * d[i * MP + j] + s * d[(i + 1) * MP + j];
        const double d1 = (1 - s) * d[i * MP + j + 1] + s * d[(i + 1) * MP + j + 1];
        const double rhs = std::max(q - rowj, 0.0) / g.w[j];
        const double disc = std::sqrt(std::max(d0 * d0 + 2.0 * (d1 - d0) * rhs, 0.0));
        const double den = d0 + disc;
        double t = (den > 0.0) ? 2.0 * rhs / den : 0.0;
        t = std::min(std::max(t, 0.0), 1.0);
        return g.ut[j] + g.w[j] * t;
    }

    // C(u, v) = int_0^u int_0^v c: the density is bilinear on every cell, so the double
    // integral is exact. With G_l(v) = int_0^v of padded row l,
    //   C = sum_{l<i} w_l (G_l + G_{l+1}) / 2 + w_i ((s - s^2/2) G_i + s^2/2 G_{i+1}),
    // and the first sum is read from the tables Icum and Id.
    double cdf(double u, double v) const {
        if (std::isnan(u) || std::isnan(v)) return NaN;
        const Grid& g = basis().g;
        int i, j;
        double s, t;
        g.locate(u, i, s);
        g.locate(v, j, t);
        const double ct0 = t - t * t / 2, ct1 = t * t / 2;
        const double wj = g.w[j];
        auto G = [&](int l) {
            const double* d = Dt[0] + l * MP + j;
            return cum[0][l * MP + j] + wj * (ct0 * d[0] + ct1 * d[1]);
        };
        const int ij = i * MP + j;
        const double below = Icum[ij] + wj * (ct0 * Id[ij] + ct1 * Id[ij + 1]);
        const double c = below + g.w[i] * ((s - s * s / 2) * G(i) + (s * s / 2) * G(i + 1));
        return std::min(std::max(c, 0.0), 1.0);
    }
};

namespace {

std::shared_ptr<const State> make_state(const FitResult& r, bool fitted) {
    auto st = std::make_shared<State>();
    st->r = r;
    st->fitted = fitted;
    st->build();
    return st;
}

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
    std::vector<double> TE(KE * M), S(MM);
    compute_S(basis(), r.phi, TE.data(), S.data());
    std::vector<double> ones(M, 1.0);
    auto wk = std::make_unique<SinkWork>();
    int iters = 0;
    sinkhorn_solve(kernels(), basis().g, S.data(), ones.data(), *wk, r.P, r.a, r.b, iters);
    r.sweeps = iters;
    if (!(margin_error_of(r.P) <= 1e-8))
        throw std::invalid_argument("sink4: Sinkhorn did not converge for these parameters (too extreme)");
    return make_state(r, false);
}

void validate_settings(const FitSettings& settings) {
    if (!settings.automatic && !(std::isfinite(settings.lam) && settings.lam >= 0.0 &&
                                 std::isfinite(settings.q) && settings.q >= 0.0))
        throw std::invalid_argument("sink4: lam and q must be finite and non-negative");
}

std::shared_ptr<const State> fit_state_from_counts(const std::int64_t* N, const FitSettings& settings) {
    validate_settings(settings);
    const int threads = resolve_threads(settings.num_threads);
    if (!settings.automatic) {
        Fitter f(settings.lam, settings.q, settings.atoms, threads);
        return make_state(f.run(N), true);
    }
    // every candidate penalty, in parallel; keep the best AIC = n * mean_loglik - 2 edf
    constexpr int NC = 6;
    std::vector<std::unique_ptr<FitResult>> res(NC);
    parallel_ranges(NC, threads, [&](int lo, int hi) {
        for (int c = lo; c < hi; ++c) {
            Fitter f(CANDIDATES[c][0], CANDIDATES[c][1], settings.atoms, 1);
            res[c] = std::make_unique<FitResult>(f.run(N));
        }
    });
    int best = 0;
    double best_aic = -std::numeric_limits<double>::infinity();
    for (int c = 0; c < NC; ++c) {
        const double aic = res[c]->n * res[c]->mean_loglik - 2.0 * res[c]->edf;
        if (aic > best_aic) {  // NaN never wins; ties keep the smoother candidate
            best_aic = aic;
            best = c;
        }
    }
    return make_state(*res[best], true);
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
    std::vector<double> pu(n), pv(n);
    if (settings.rank) {
        pseudo_obs(u, n, pu.data());
        pseudo_obs(v, n, pv.data());
    } else {
        std::copy(u, u + n, pu.begin());
        std::copy(v, v + n, pv.begin());
    }
    std::vector<std::int64_t> N(MM);
    binned_counts(basis().g, pu.data(), pv.data(), n, N.data());
    return Copula(fit_state_from_counts(N.data(), settings));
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
    std::vector<double> TE(KE * M), S(MM), K(MM);
    compute_S(basis(), r.phi, TE.data(), S.data());
    exp_kernel(S.data(), K.data());
    std::copy(a.begin(), a.end(), r.a);
    std::copy(b.begin(), b.end(), r.b);
    scale_kernel(K.data(), r.a, r.b, r.P);
    if (!(margin_error_of(r.P) <= 1e-8)) return from_parameters(phi);
    return Copula(make_state(r, false));
}

double Copula::pdf(double u, double v) const { return s_->pdf(u, v); }
double Copula::logpdf(double u, double v) const { return std::log(s_->pdf(u, v)); }
double Copula::loglik_ranks(const int* ra, const int* rb, const double* u_of, std::size_t n) const {
    const State& s = *s_;
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i) total += std::log(s.pdf(u_of[ra[i]], u_of[rb[i]]));
    return total;
}
double Copula::cdf(double u, double v) const { return s_->cdf(u, v); }
double Copula::hfunc1(double u, double v) const { return s_->h(0, u, v); }
double Copula::hfunc2(double u, double v) const { return s_->h(1, v, u); }
double Copula::hinv1(double u, double p) const { return s_->hinv(0, u, p); }
double Copula::hinv2(double p, double v) const { return s_->hinv(1, v, p); }

std::vector<double> Copula::parameters() const { return {s_->r.phi, s_->r.phi + NPHI}; }
std::vector<double> Copula::scaling_a() const { return {s_->r.a, s_->r.a + M}; }
std::vector<double> Copula::scaling_b() const { return {s_->r.b, s_->r.b + M}; }
double Copula::margin_error() const { return margin_error_of(s_->r.P); }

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
