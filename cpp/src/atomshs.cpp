// ATOMS-HS pair copula: grid, mixed Hermite/spline basis, double-centred atoms,
// Sinkhorn-Newton fit and closed-form bilinear-grid evaluation.
//
// Dependency-free FP64 C++ implementation of the family proposed in
// docs/research/next-exponential-family.md (Sections 3.2, 5 and 6). The grid/basis/atom
// cache is built once per Config and shared by all copulas; the mass/basis formulas follow
// the Python prototype benchmarks/research/next_exponential_family_toy.py, with the spline
// residual space built from clamped cubic B-splines and parity-adapted as proposed.
#include <algorithm>
#include <atomvine/atomshs.hpp>
#include <atomvine/kernels.hpp>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace atomvine::atomshs {

struct State;

namespace {

constexpr double SINK_TOL = 1e-11;
constexpr int SINK_MAXIT = 200;
constexpr double GRAD_TOL = 1e-8;
constexpr int FIT_MAXIT = 80;
// Trust radius on max |dS| over grid nodes. Extended-Z grids (Z=4.5-5) make the
// orthonormal basis functions large in the tiny-mass tails, so the sink4 value 8 would
// restrict ordinary Newton steps in the bulk; 300 still keeps exp(S - max S) safely away
// from overflow and the line search enforces monotone objective increase.
constexpr double TRUST_LOG = 300.0;
constexpr double PEN_EPS = 1e-6;
constexpr double ARM_EPS = 1e-13;
constexpr double NaN = std::numeric_limits<double>::quiet_NaN();
constexpr double LOG_FLOOR = std::log(1e-300);

double ndtr(double z) {
    return 0.5 * std::erfc(-z * 0.70710678118654752440084436210485);
}

// ---- small dense linear algebra (row major) ---------------------------------------------------
bool chol_factor(const Kernels& kn, double* A, int n) { return kn.cholesky_lower(A, n); }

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

// Symmetric Jacobi eigen-decomposition A = V diag(d) V^T, sorted ascending eigenvalues.
void jacobi_eigh(int n, std::vector<double> A, std::vector<double>& d, std::vector<double>& V) {
    d.assign(n, 0.0);
    V.assign(static_cast<std::size_t>(n) * n, 0.0);
    if (n == 0) return;
    for (int i = 0; i < n; ++i) V[i * n + i] = 1.0;
    if (n == 1) {
        d[0] = A[0];
        return;
    }
    for (int sweep = 0; sweep < 120; ++sweep) {
        double off = 0.0, tr = 0.0;
        for (int p = 0; p < n; ++p) {
            tr += A[p * n + p] * A[p * n + p];
            for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
        }
        if (off <= 1e-28 * std::max(tr, 1e-300) || off == 0.0) break;
        for (int p = 0; p < n - 1; ++p) {
            for (int q = p + 1; q < n; ++q) {
                const double apq = A[p * n + q];
                if (apq == 0.0) continue;
                const double app = A[p * n + p], aqq = A[q * n + q];
                const double theta = (aqq - app) / (2.0 * apq);
                const double t =
                    (theta >= 0.0 ? 1.0 : -1.0) /
                    (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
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

// ---- configuration validation ----------------------------------------------------------------
Config checked_config(const Config& c) {
    if (c.M < 5 || c.M > 401)
        throw std::invalid_argument("atoms_hs: M must be between 5 and 401");
    if (!(std::isfinite(c.zmax) && c.zmax > 0.0 && c.zmax <= 10.0))
        throw std::invalid_argument("atoms_hs: zmax must be finite and in (0, 10]");
    if (c.q < 1 || c.q > 32) throw std::invalid_argument("atoms_hs: q must be in [1, 32]");
    if (c.d_herm < 0 || c.d_herm > c.q)
        throw std::invalid_argument("atoms_hs: d_herm must be in [0, q]");
    if (c.n_knots < 4 || c.n_knots > 201)
        throw std::invalid_argument("atoms_hs: n_knots must be between 4 and 201");
    if (c.atoms != 0 && c.atoms != 8 && c.atoms != 16 && c.atoms != 24)
        throw std::invalid_argument("atoms_hs: atoms must be 0, 8, 16 or 24");
    if (c.q > c.M - 1)
        throw std::invalid_argument("atoms_hs: q must be smaller than M");
    if (c.q - c.d_herm > c.n_knots + 1)
        throw std::invalid_argument(
            "atoms_hs: too many spline residual modes; increase n_knots or q/d_herm");
    return c;
}

// ---- grid -----------------------------------------------------------------------------------
struct Grid {
    static constexpr int LUT_N = 16384;
    int M = 0;
    double zmax = 0.0, dz = 0.0;
    std::vector<double> z, u, ut, w, invw, m;
    std::vector<std::uint16_t> lut;  // bin -> interval index hint
    int safe_lo = 1;                 // fast LUT region ut[safe_lo]..ut[M+1-safe_lo]

    explicit Grid(const Config& c) : M(c.M), zmax(c.zmax) {
        dz = (2.0 * zmax) / static_cast<double>(M - 1);
        z.resize(M);
        for (int a = 0; a < M; ++a) z[a] = -zmax + a * dz;
        // Enforce exact symmetry around zero.
        for (int a = 0; a < M / 2; ++a) z[M - 1 - a] = -z[a];
        if (M % 2 == 1) z[M / 2] = 0.0;
        z[0] = -zmax;
        z[M - 1] = zmax;
        u.resize(M);
        for (int a = 0; a < M; ++a) u[a] = ndtr(z[a]);
        for (int a = 0; a < M / 2; ++a) u[M - 1 - a] = 1.0 - u[a];
        if (M % 2 == 1) u[M / 2] = 0.5;
        ut.resize(M + 2);
        ut[0] = 0.0;
        for (int a = 0; a < M; ++a) ut[a + 1] = u[a];
        ut[M + 1] = 1.0;
        w.resize(M + 1);
        invw.resize(M + 1);
        for (int k = 0; k <= M; ++k) {
            w[k] = ut[k + 1] - ut[k];
            invw[k] = 1.0 / w[k];
        }
        std::vector<double> mt(M + 2, 0.0);
        for (int k = 0; k <= M; ++k) {
            mt[k] += w[k] / 2.0;
            mt[k + 1] += w[k] / 2.0;
        }
        m.resize(M);
        for (int a = 0; a < M; ++a) m[a] = mt[a + 1];
        m[0] += mt[0];
        m[M - 1] += mt[M + 1];
        // Enforce exact symmetry of the hat masses (the differences of symmetric
        // complement nodes can differ by an ulp).
        for (int a = 0; a < M / 2; ++a) {
            const double avg = 0.5 * (m[a] + m[M - 1 - a]);
            m[a] = avg;
            m[M - 1 - a] = avg;
        }

        // Coarse lookup table for fast interval location in the bulk; the tails where
        // consecutive nodes are closer than one LUT bin use an exact binary search.
        auto binary_index = [this](double x) {
            int lo = 0, hi = M + 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (ut[mid] <= x)
                    lo = mid;
                else
                    hi = mid - 1;
            }
            return std::min(lo, M);
        };
        lut.resize(LUT_N);
        for (int k = 0; k < LUT_N; ++k) {
            const double x = (k + 0.5) / static_cast<double>(LUT_N);
            lut[k] = static_cast<std::uint16_t>(binary_index(x));
        }
        const double invbin = 1.0 / static_cast<double>(LUT_N);
        safe_lo = 1;
        while (safe_lo < M / 2) {
            bool ok = true;
            for (int k = safe_lo; k <= M - safe_lo; ++k)
                if (!(w[k] >= invbin)) {
                    ok = false;
                    break;
                }
            if (ok) break;
            ++safe_lo;
        }
        if (safe_lo >= M / 2) safe_lo = M;  // no safe interior: always binary search
    }

    // Interval index i in [0, M] and position s in [0, 1] inside [ut[i], ut[i+1]],
    // matching np.searchsorted(ut, x, side="right") - 1 clipped to [0, M].
    void locate(double x, int& i, double& s) const {
        if (!(x >= 0.0)) x = 0.0;
        if (x > 1.0) x = 1.0;
        if (safe_lo < M && x >= ut[safe_lo] && x <= ut[M + 1 - safe_lo]) {
            int k = static_cast<int>(x * LUT_N);
            if (k < 0) k = 0;
            if (k >= LUT_N) k = LUT_N - 1;
            i = lut[k];
            // A bin is narrower than every interval in the safe region, so this is off
            // by at most one node, but keep exact correction loops for robustness.
            while (i > 0 && ut[i] > x) --i;
            while (i < M && ut[i + 1] <= x) ++i;
        } else {
            int lo = 0, hi = M + 1;
            while (lo < hi) {
                const int mid = (lo + hi + 1) >> 1;
                if (ut[mid] <= x)
                    lo = mid;
                else
                    hi = mid - 1;
            }
            i = std::min(lo, M);
        }
        s = (x - ut[i]) * invw[i];
        if (s < 0.0) s = 0.0;
        if (s > 1.0) s = 1.0;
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

// ---- cubic B-spline basis --------------------------------------------------------------------
// Clamped cubic B-spline knot vector from breakpoints t[0..n_knots-1].
std::vector<double> spline_knots(const Config& cfg) {
    const int n = cfg.n_knots;
    std::vector<double> bk(n);
    const double step = (cfg.zmax - (-cfg.zmax)) / static_cast<double>(n - 1);
    for (int k = 0; k < n; ++k) bk[k] = -cfg.zmax + k * step;
    bk[0] = -cfg.zmax;
    bk[n - 1] = cfg.zmax;
    for (int k = 0; k < n / 2; ++k) bk[n - 1 - k] = -bk[k];
    if (n % 2 == 1) bk[n / 2] = 0.0;
    std::vector<double> knots;
    knots.reserve(n + 6);
    for (int r = 0; r < 4; ++r) knots.push_back(bk[0]);
    for (int k = 1; k <= n - 2; ++k) knots.push_back(bk[k]);
    for (int r = 0; r < 4; ++r) knots.push_back(bk[n - 1]);
    return knots;
}

// Evaluate all degree-3 clamped B-splines at z; out has length knots.size()-4.
void bspline_basis3(const std::vector<double>& knots, double z, double* out) {
    const int p = 3;
    const int n_basis = static_cast<int>(knots.size()) - p - 1;
    std::fill(out, out + n_basis, 0.0);
    int span;
    if (z <= knots[p])
        span = p;
    else if (z >= knots[n_basis])
        span = n_basis - 1;
    else {
        int lo = p, hi = n_basis;
        while (lo + 1 < hi) {
            const int mid = (lo + hi) >> 1;
            if (knots[mid] <= z)
                lo = mid;
            else
                hi = mid;
        }
        span = lo;
    }
    double N[4] = {1.0, 0.0, 0.0, 0.0};
    double left[4] = {0.0, 0.0, 0.0, 0.0};
    double right[4] = {0.0, 0.0, 0.0, 0.0};
    for (int j = 1; j <= p; ++j) {
        left[j] = z - knots[span + 1 - j];
        right[j] = knots[span + j] - z;
        double saved = 0.0;
        for (int r = 0; r < j; ++r) {
            const double den = right[r + 1] + left[j - r];
            const double temp = (den != 0.0) ? N[r] / den : 0.0;
            N[r] = saved + right[r + 1] * temp;
            saved = left[j - r] * temp;
        }
        N[j] = saved;
    }
    for (int r = 0; r <= p; ++r) {
        const int idx = span - p + r;
        if (idx >= 0 && idx < n_basis) out[idx] = N[r];
    }
}

// ---- basis and atom dictionary -----------------------------------------------------------------
struct Basis {
    Config cfg;
    Grid g;
    int M = 0, q = 0, d_herm = 0, A = 0;
    std::vector<double> E;       // q x M
    std::vector<double> ET;      // M x q
    std::vector<double> EE;      // q^2 x M, EE[(i*q+j)*M + a] = E_i(a) E_j(a)
    std::vector<double> EET;     // M x q^2
    std::vector<double> rho;     // q
    std::vector<double> parity;  // q entries +1 (even) / -1 (odd)
    std::vector<double> atoms;   // A x M^2, row-major in (a, b)
    std::vector<int> atom_dest[3];       // reflect_u1, reflect_u2, swap
    std::vector<double> atom_sign[3];    // matching signs

    explicit Basis(const Config& c)
        : cfg(checked_config(c)), g(cfg), M(cfg.M), q(cfg.q), d_herm(cfg.d_herm) {
        build_modes();
        build_atoms();
        build_products();
    }

    int P() const { return q * q + A; }

    void enforce_parity(std::vector<double>& v, double s) const {
        for (int a = 0; a < M / 2; ++a) {
            const int b = M - 1 - a;
            if (s > 0.0) {
                const double x = 0.5 * (v[a] + v[b]);
                v[a] = x;
                v[b] = x;
            } else {
                const double x = 0.5 * (v[a] - v[b]);
                v[a] = x;
                v[b] = -x;
            }
        }
        if (M % 2 == 1 && s < 0.0) v[M / 2] = 0.0;
    }

    double inner(const std::vector<double>& a, const std::vector<double>& b) const {
        double s = 0.0;
        for (int i = 0; i < M; ++i) s += g.m[i] * a[i] * b[i];
        return s;
    }

    double roughness(const std::vector<double>& v) const {
        double s = 0.0;
        for (int a = 0; a < M - 1; ++a) {
            const double d = (v[a + 1] - v[a]) / g.dz;
            s += d * d * 0.5 * (g.m[a] + g.m[a + 1]);
        }
        return s;
    }

    double roughness_bilinear(const std::vector<double>& a, const std::vector<double>& b) const {
        double s = 0.0;
        for (int i = 0; i < M - 1; ++i) {
            const double da = (a[i + 1] - a[i]) / g.dz;
            const double db = (b[i + 1] - b[i]) / g.dz;
            s += da * db * 0.5 * (g.m[i] + g.m[i + 1]);
        }
        return s;
    }

    void fix_sign_top(std::vector<double>& v) const {
        double val = v[M - 1];
        if (val == 0.0) {
            for (int a = M - 1; a >= 0; --a)
                if (v[a] != 0.0) {
                    val = v[a];
                    break;
                }
        }
        if (val < 0.0)
            for (double& x : v) x = -x;
    }

    // Two-pass modified Gram-Schmidt against an orthonormal basis, keeping parity s.
    bool orthonormalize(std::vector<double>& v, double s,
                        const std::vector<std::vector<double>>& against) const {
        enforce_parity(v, s);
        for (int pass = 0; pass < 2; ++pass) {
            for (const auto& c : against) {
                const double alpha = inner(v, c);
                for (int a = 0; a < M; ++a) v[a] -= alpha * c[a];
            }
            enforce_parity(v, s);
        }
        const double nrm = std::sqrt(std::max(inner(v, v), 0.0));
        if (nrm < 1e-9) return false;
        const double inv = 1.0 / nrm;
        for (double& x : v) x *= inv;
        enforce_parity(v, s);
        const double nrm2 = std::sqrt(std::max(inner(v, v), 0.0));
        if (nrm2 > 0.0) {
            const double inv2 = 1.0 / nrm2;
            for (double& x : v) x *= inv2;
        }
        return true;
    }

    struct Mode {
        std::vector<double> v;
        double sign = 1.0;
        double rho = 0.0;
        int tag = 0;
    };

    void build_modes() {
        std::vector<Mode> hermite;
        std::vector<double> const_vec(M, 1.0);
        {
            const double nrm = std::sqrt(std::max(inner(const_vec, const_vec), 0.0));
            for (double& x : const_vec) x /= nrm;
        }
        std::vector<std::vector<double>> even_existing{const_vec};
        std::vector<std::vector<double>> odd_existing;

        // Hermite recurrence He_{j+1}(z) = z He_j(z) - j He_{j-1}(z).
        std::vector<double> prev(M, 1.0), curr(M);
        for (int a = 0; a < M; ++a) curr[a] = g.z[a];
        for (int j = 1; j <= d_herm; ++j) {
            const double s = (j % 2 == 1) ? -1.0 : 1.0;
            std::vector<double> v = curr;
            const auto& against = (s > 0.0) ? even_existing : odd_existing;
            if (!orthonormalize(v, s, against))
                throw std::runtime_error("atoms_hs: Hermite basis became dependent");
            fix_sign_top(v);
            hermite.push_back(Mode{v, s, roughness(v), j - 1});
            if (s > 0.0)
                even_existing.push_back(v);
            else
                odd_existing.push_back(v);
            std::vector<double> next(M);
            for (int a = 0; a < M; ++a) next[a] = g.z[a] * curr[a] - j * prev[a];
            prev = curr;
            curr = next;
        }

        const int r_total = q - d_herm;
        std::vector<Mode> selected_spline;
        if (r_total > 0) {
            const std::vector<double> knots = spline_knots(cfg);
            const int n_basis = static_cast<int>(knots.size()) - 4;
            std::vector<std::vector<double>> raw(n_basis, std::vector<double>(M));
            for (int a = 0; a < M; ++a) {
                std::vector<double> vals(n_basis, 0.0);
                bspline_basis3(knots, g.z[a], vals.data());
                for (int b = 0; b < n_basis; ++b) raw[b][a] = vals[b];
            }
            // For each parity sector, orthogonalise the projected B-splines against the
            // constant/Hermite modes and against earlier residuals.
            std::vector<Mode> candidates;
            int tag_counter = 0;
            for (int sector = 0; sector < 2; ++sector) {
                const double s = (sector == 0) ? 1.0 : -1.0;
                std::vector<std::vector<double>> orth =
                    (s > 0.0) ? even_existing : odd_existing;
                std::vector<std::vector<double>> residuals;
                for (int b = 0; b < n_basis; ++b) {
                    std::vector<double> v = raw[b];
                    enforce_parity(v, s);
                    if (inner(v, v) < 1e-20) continue;
                    std::vector<std::vector<double>> against = orth;
                    if (!orthonormalize(v, s, against)) continue;
                    // Orthonormalise again against all residual modes already in sector
                    // (orth includes them), then append.
                    orth.push_back(v);
                    residuals.push_back(v);
                }
                const int k = static_cast<int>(residuals.size());
                if (k == 0) continue;
                std::vector<double> A_mat(static_cast<std::size_t>(k) * k, 0.0);
                for (int p = 0; p < k; ++p)
                    for (int r = 0; r < k; ++r)
                        A_mat[p * k + r] = roughness_bilinear(residuals[p], residuals[r]);
                std::vector<double> eig, V;
                jacobi_eigh(k, A_mat, eig, V);
                std::vector<std::vector<double>> eig_modes;
                for (int c = 0; c < k; ++c) {
                    std::vector<double> v(M, 0.0);
                    for (int p = 0; p < k; ++p) {
                        const double coef = V[p * k + c];
                        for (int a = 0; a < M; ++a) v[a] += coef * residuals[p][a];
                    }
                    // Clean numerics: parity, orthogonality to earlier modes in this sector.
                    if (!orthonormalize(v, s, eig_modes)) continue;
                    fix_sign_top(v);
                    const double rr = roughness(v);
                    candidates.push_back(Mode{v, s, rr, tag_counter++});
                    eig_modes.push_back(v);
                }
            }
            if (static_cast<int>(candidates.size()) < r_total)
                throw std::invalid_argument(
                    "atoms_hs: spline space provides too few residual modes for q - d_herm");
            std::sort(candidates.begin(), candidates.end(), [](const Mode& a, const Mode& b) {
                if (a.rho != b.rho) return a.rho < b.rho;
                return a.tag < b.tag;
            });
            for (int i = 0; i < r_total; ++i) selected_spline.push_back(candidates[i]);
        }

        std::vector<Mode> all;
        all.reserve(q);
        for (auto& m : hermite) all.push_back(std::move(m));
        for (auto& m : selected_spline) {
            m.tag += 100000;
            all.push_back(std::move(m));
        }
        if (static_cast<int>(all.size()) != q)
            throw std::runtime_error("atoms_hs: basis construction produced the wrong size");
        std::stable_sort(all.begin(), all.end(), [](const Mode& a, const Mode& b) {
            if (a.rho != b.rho) return a.rho < b.rho;
            return a.tag < b.tag;
        });
        E.assign(static_cast<std::size_t>(q) * M, 0.0);
        rho.assign(q, 0.0);
        parity.assign(q, 1.0);
        for (int i = 0; i < q; ++i) {
            fix_sign_top(all[i].v);
            rho[i] = roughness(all[i].v);
            parity[i] = all[i].sign;
            for (int a = 0; a < M; ++a) E[i * M + a] = all[i].v[a];
        }
    }

    static double clayton_logpdf(double u, double v, double alpha) {
        const double lu = -alpha * std::log(u), lv = -alpha * std::log(v);
        const double mx = std::max(lu, lv);
        const double s = std::exp(lu - mx) + std::exp(lv - mx) - std::exp(-mx);
        const double logterm = mx + std::log(std::max(s, 1e-300));
        return std::log(alpha + 1.0) - (alpha + 1.0) * (std::log(u) + std::log(v)) -
               (2.0 + 1.0 / alpha) * logterm;
    }

    static double gumbel_logpdf(double u, double v, double beta) {
        const double x = -std::log(u), y = -std::log(v);
        const double xb = std::pow(x, beta), yb = std::pow(y, beta);
        const double r = std::pow(xb + yb, 1.0 / beta);
        return -r + x + y + (beta - 1.0) * (std::log(x) + std::log(y)) +
               (2.0 - 2.0 * beta) * std::log(r) + std::log1p((beta - 1.0) / r);
    }

    double weighted_dot_mm(const std::vector<double>& a, const std::vector<double>& b) const {
        double s = 0.0;
        for (int i = 0; i < M; ++i)
            for (int j = 0; j < M; ++j)
                s += g.m[i] * g.m[j] * a[i * M + j] * b[i * M + j];
        return s;
    }

    void build_atoms() {
        // (family, strength): 0 = Clayton, 1 = Gumbel. The first eight entries reproduce
        // the ATOMS8/sink4 ordering (Clayton(2) four corners, then Gumbel(2) four corners).
        std::vector<std::pair<int, double>> dictionary;
        if (cfg.atoms >= 8) {
            dictionary.push_back({0, 2.0});
            dictionary.push_back({1, 2.0});
        }
        if (cfg.atoms >= 16) {
            dictionary.push_back({0, 8.0});
            dictionary.push_back({1, 5.0});
        }
        if (cfg.atoms >= 24) {
            dictionary.push_back({0, 0.5});
            dictionary.push_back({1, 1.2});
        }

        std::vector<std::vector<double>> kept_atoms;
        std::vector<std::vector<double>> kept_residuals;  // orthonormal, tensor-orthogonal
        const int MM = M * M;
        for (const auto& [fkind, strength] : dictionary) {
            {
                for (int corner = 0; corner < 4; ++corner) {
                    std::vector<double> x(MM);
                    for (int a = 0; a < M; ++a) {
                        const double ua =
                            (corner == 1 || corner == 3) ? 1.0 - g.u[a] : g.u[a];
                        for (int b = 0; b < M; ++b) {
                            const bool flip = (corner == 1 || corner == 2);
                            const double vb = flip ? 1.0 - g.u[b] : g.u[b];
                            x[a * M + b] = (fkind == 0)
                                               ? clayton_logpdf(ua, vb, strength)
                                               : gumbel_logpdf(ua, vb, strength);
                        }
                    }
                    // Standardise under m (x) m then double-centre.
                    double mu = 0.0;
                    for (int a = 0; a < M; ++a)
                        for (int b = 0; b < M; ++b) mu += g.m[a] * g.m[b] * x[a * M + b];
                    double var = 0.0;
                    for (int a = 0; a < M; ++a)
                        for (int b = 0; b < M; ++b) {
                            const double d = x[a * M + b] - mu;
                            var += g.m[a] * g.m[b] * d * d;
                        }
                    if (!(var > 1e-24)) continue;
                    const double sd = std::sqrt(var);
                    for (double& v : x) v = (v - mu) / sd;
                    std::vector<double> row_mean(M, 0.0), col_mean(M, 0.0);
                    double grand = 0.0;
                    for (int a = 0; a < M; ++a)
                        for (int b = 0; b < M; ++b) {
                            const double w = g.m[a] * g.m[b] * x[a * M + b];
                            row_mean[a] += g.m[b] * x[a * M + b];
                            col_mean[b] += g.m[a] * x[a * M + b];
                            grand += w;
                        }
                    for (int a = 0; a < M; ++a)
                        for (int b = 0; b < M; ++b)
                            x[a * M + b] =
                                x[a * M + b] - row_mean[a] - col_mean[b] + grand;
                    double nrm2 = 0.0;
                    for (int a = 0; a < M; ++a)
                        for (int b = 0; b < M; ++b)
                            nrm2 += g.m[a] * g.m[b] * x[a * M + b] * x[a * M + b];
                    if (!(nrm2 > 1e-24)) continue;  // zero after centring: drop
                    const double invn = 1.0 / std::sqrt(nrm2);
                    for (double& v : x) v *= invn;
                    kept_atoms.push_back(std::move(x));
                }
            }
        }

        if (!kept_atoms.empty()) {
            // Drop atoms that are collinear with the tensor feature space or with previously
            // kept atoms (double-centring already removes additive margin directions).
            std::vector<double> y;
            std::vector<std::vector<double>> final_atoms;
            for (auto& atom : kept_atoms) {
                y = atom;
                // Subtract projection onto orthonormal tensor features e_i (x) e_j.
                std::vector<double> coef(static_cast<std::size_t>(q) * q, 0.0);
                std::vector<double> Yb(static_cast<std::size_t>(M) * q, 0.0);
                for (int a = 0; a < M; ++a)
                    for (int j = 0; j < q; ++j) {
                        double s = 0.0;
                        for (int b = 0; b < M; ++b)
                            s += atom[a * M + b] * g.m[b] * E[j * M + b];
                        Yb[a * q + j] = s;
                    }
                for (int i = 0; i < q; ++i)
                    for (int j = 0; j < q; ++j) {
                        double s = 0.0;
                        for (int a = 0; a < M; ++a)
                            s += E[i * M + a] * g.m[a] * Yb[a * q + j];
                        coef[i * q + j] = s;
                    }
                for (int i = 0; i < q; ++i)
                    for (int j = 0; j < q; ++j) {
                        const double c = coef[i * q + j];
                        if (c == 0.0) continue;
                        for (int a = 0; a < M; ++a)
                            for (int b = 0; b < M; ++b)
                                y[a * M + b] -= c * E[i * M + a] * E[j * M + b];
                    }
                // Subtract projections on previously kept residual directions.
                for (const auto& rvec : kept_residuals) {
                    const double c = weighted_dot_mm(y, rvec);
                    for (int k = 0; k < MM; ++k) y[k] -= c * rvec[k];
                }
                const double residual = weighted_dot_mm(y, y);
                if (!(residual > 1e-16)) continue;  // dependent atom: exclude
                const double inv = 1.0 / std::sqrt(residual);
                for (double& v : y) v *= inv;
                kept_residuals.push_back(y);
                final_atoms.push_back(atom);
            }
            kept_atoms = std::move(final_atoms);
        }

        A = static_cast<int>(kept_atoms.size());
        atoms.assign(static_cast<std::size_t>(A) * MM, 0.0);
        for (int k = 0; k < A; ++k)
            std::copy(kept_atoms[k].begin(), kept_atoms[k].end(), atoms.begin() + k * MM);

        // D4 action on the atom dictionary: for each transform, T(psi_k) = sign * psi_dest.
        for (int op = 0; op < 3; ++op) {
            atom_dest[op].assign(A, 0);
            atom_sign[op].assign(A, 1.0);
        }
        std::vector<double> y(MM);
        for (int op = 0; op < 3; ++op) {
            for (int k = 0; k < A; ++k) {
                const double* src = atoms.data() + k * MM;
                if (op == 0) {  // reflect u1
                    for (int a = 0; a < M; ++a)
                        for (int b = 0; b < M; ++b)
                            y[a * M + b] = src[(M - 1 - a) * M + b];
                } else if (op == 1) {  // reflect u2
                    for (int a = 0; a < M; ++a)
                        for (int b = 0; b < M; ++b)
                            y[a * M + b] = src[a * M + (M - 1 - b)];
                } else {  // swap
                    for (int a = 0; a < M; ++a)
                        for (int b = 0; b < M; ++b) y[a * M + b] = src[b * M + a];
                }
                int best_l = -1;
                double best_sign = 1.0, best_err = std::numeric_limits<double>::infinity();
                for (int l = 0; l < A; ++l) {
                    const double* cand = atoms.data() + l * MM;
                    double dot = 0.0;
                    for (int i = 0; i < MM; ++i) dot += y[i] * cand[i];
                    const double sg = (dot >= 0.0) ? 1.0 : -1.0;
                    double err = 0.0;
                    for (int i = 0; i < MM; ++i)
                        err = std::max(err, std::fabs(y[i] - sg * cand[i]));
                    if (err < best_err) {
                        best_err = err;
                        best_l = l;
                        best_sign = sg;
                    }
                }
                if (best_l < 0 || best_err > 1e-7)
                    throw std::runtime_error(
                        "atoms_hs: atom dictionary is not closed under D4 symmetry");
                atom_dest[op][k] = best_l;
                atom_sign[op][k] = best_sign;
            }
        }
    }

    void build_products() {
        const int MM = M * M;
        ET.assign(static_cast<std::size_t>(M) * q, 0.0);
        for (int i = 0; i < q; ++i)
            for (int a = 0; a < M; ++a) ET[a * q + i] = E[i * M + a];
        const int q2 = q * q;
        EE.assign(static_cast<std::size_t>(q2) * M, 0.0);
        for (int i = 0; i < q; ++i)
            for (int j = 0; j < q; ++j)
                for (int a = 0; a < M; ++a)
                    EE[(i * q + j) * M + a] = E[i * M + a] * E[j * M + a];
        EET.assign(static_cast<std::size_t>(M) * q2, 0.0);
        for (int a = 0; a < M; ++a)
            for (int f = 0; f < q2; ++f) EET[a * q2 + f] = EE[f * M + a];
        (void)MM;
    }
};

struct ConfigLess {
    bool operator()(const Config& a, const Config& b) const {
        return std::make_tuple(a.M, a.zmax, a.q, a.d_herm, a.n_knots, a.atoms) <
               std::make_tuple(b.M, b.zmax, b.q, b.d_herm, b.n_knots, b.atoms);
    }
};

std::shared_ptr<const Basis> get_basis(const Config& cfg) {
    static std::mutex mu;
    static std::map<Config, std::shared_ptr<const Basis>, ConfigLess> cache;
    const Config checked = checked_config(cfg);
    std::lock_guard<std::mutex> lock(mu);
    auto it = cache.find(checked);
    if (it != cache.end()) return it->second;
    auto b = std::make_shared<Basis>(checked);
    cache.emplace(checked, b);
    return b;
}

// ---- model pieces -----------------------------------------------------------------------------
void compute_S(const Basis& bs, const double* phi, double* TE, double* S) {
    const Kernels& kn = kernels();
    const int M = bs.M, q = bs.q, MM = M * M;
    kn.dgemm(TE, M, phi, q, bs.E.data(), M, q, M, q);       // TE = Theta E (q x M)
    kn.dgemm(S, M, bs.ET.data(), q, TE, M, M, M, q);        // S = E^T TE (M x M)
    for (int k = 0; k < bs.A; ++k) {
        const double c = phi[q * q + k];
        if (c == 0.0) continue;
        const double* at = bs.atoms.data() + static_cast<std::size_t>(k) * MM;
        for (int i = 0; i < MM; ++i) S[i] += c * at[i];
    }
}

double exp_kernel(const double* S, int n, double* K) {
    double shift = S[0];
    for (int i = 1; i < n; ++i)
        if (S[i] > shift) shift = S[i];
    for (int i = 0; i < n; ++i) K[i] = S[i] - shift;
    kernels().vexp(K, K, n);
    return shift;
}

struct SinkWork {
    int M = 0;
    std::vector<double> K, A, c, rs, gc, da, db, Kb;
    std::vector<const double*> rowsK;
    void init(int m) {
        if (M == m) return;
        M = m;
        const std::size_t mm = static_cast<std::size_t>(m) * m;
        K.resize(mm);
        A.resize(mm);
        c.resize(m);
        rs.resize(m);
        gc.resize(m);
        da.resize(m);
        db.resize(m);
        Kb.resize(m);
        rowsK.resize(m);
        for (int i = 0; i < m; ++i) rowsK[i] = K.data() + static_cast<std::size_t>(i) * m;
    }
};

// Sinkhorn-Newton scaling of exp(S) to margins m (sink4 algorithm, runtime M).
double sinkhorn_solve(const Kernels& kn, const Grid& g, const double* S, const double* b_in,
                      SinkWork& wk, double* P, double* a, double* b, int& iters) {
    const int M = g.M;
    const int MM = M * M;
    const double* m = g.m.data();
    double* K = wk.K.data();
    double* c = wk.c.data();
    double* rs = wk.rs.data();
    double* gc = wk.gc.data();
    double* db = wk.db.data();
    double* da = wk.da.data();
    double* Kb = wk.Kb.data();
    const double shift = exp_kernel(S, MM, K);
    std::memcpy(b, b_in, sizeof(double) * M);
    for (int i = 0; i < M; ++i)
        a[i] = m[i] / kn.ddot(K + static_cast<std::size_t>(i) * M, b, M);
    int it = 0;
    for (it = 1; it <= SINK_MAXIT; ++it) {
        kn.lincomb(wk.rowsK.data(), a, M, Kb, M);
        for (int j = 0; j < M; ++j) b[j] = m[j] / Kb[j];
        for (int i = 0; i < M; ++i)
            a[i] = m[i] / kn.ddot(K + static_cast<std::size_t>(i) * M, b, M);
        kn.scale_both(P, K, a, b, M);
        kn.col_sums(P, M, c);
        bool finite = true;
        for (int j = 0; j < M; ++j)
            if (!std::isfinite(c[j])) finite = false;
        for (int j = 0; j < M; ++j) gc[j] = m[j] - c[j];
        if (!finite) break;
        double err = 0.0;
        for (int j = 0; j < M; ++j) err = std::max(err, std::fabs(gc[j] / m[j]));
        if (err <= SINK_TOL) break;
        kn.row_sums(P, M, rs);
        double* A = wk.A.data();
        double sumc = 0.0;
        for (int j = 0; j < M; ++j) sumc += c[j];
        kn.sym_gram_lower(P, rs, A, M);
        for (int i = 0; i < M; ++i) {
            double* Ar = A + static_cast<std::size_t>(i) * M;
            for (int j = 0; j <= i; ++j)
                Ar[j] = c[i] * c[j] / sumc - Ar[j];
            Ar[i] += c[i];
            // Mirror the lower triangle; the Cholesky factor only reads the lower one.
            for (int j = 0; j < i; ++j) A[j * M + i] = Ar[j];
        }
        if (!chol_factor(kn, A, M)) continue;
        chol_solve(A, M, gc, db);
        for (int i = 0; i < M; ++i)
            da[i] = -kn.ddot(P + static_cast<std::size_t>(i) * M, db, M) / rs[i];
        double f0 = 0.0;
        for (int i = 0; i < MM; ++i) f0 += P[i];
        for (int i = 0; i < M; ++i) f0 -= m[i] * (std::log(a[i]) + std::log(b[i]));
        double t = 1.0;
        std::vector<double> a2v(M), b2v(M);
        while (t > 1e-3) {
            for (int i = 0; i < M; ++i) {
                a2v[i] = a[i] * std::exp(t * da[i]);
                b2v[i] = b[i] * std::exp(t * db[i]);
            }
            for (int i = 0; i < M; ++i)
                Kb[i] = kn.ddot(K + static_cast<std::size_t>(i) * M, b2v.data(), M);
            double f2 = 0.0;
            for (int i = 0; i < M; ++i) f2 += a2v[i] * Kb[i];
            for (int i = 0; i < M; ++i)
                f2 -= m[i] * (std::log(a2v[i]) + std::log(b2v[i]));
            if (std::isfinite(f2) && f2 <= f0) {
                std::memcpy(a, a2v.data(), sizeof(double) * M);
                std::memcpy(b, b2v.data(), sizeof(double) * M);
                break;
            }
            t /= 2.0;
        }
    }
    if (it > SINK_MAXIT) {
        it = SINK_MAXIT;
        kn.scale_both(P, K, a, b, M);
    }
    iters = it;
    return shift;
}

// Pseudo-observations (rank + 1) / (n + 1), ties ranked by index (as atomvine.to_pseudo_obs).
void pseudo_obs(const double* x, std::size_t n, double* out) {
    std::vector<std::size_t> start(n + 1, 0), order(n);
    auto bucket = [n](double v) {
        return std::min(n - 1, static_cast<std::size_t>(v * static_cast<double>(n)));
    };
    for (std::size_t i = 0; i < n; ++i) ++start[bucket(x[i]) + 1];
    for (std::size_t k = 0; k < n; ++k) start[k + 1] += start[k];
    std::vector<std::size_t> fill(start.begin(), start.end() - 1);
    for (std::size_t i = 0; i < n; ++i) order[fill[bucket(x[i])]++] = i;
    for (std::size_t k = 0; k < n; ++k) {
        const std::size_t lo = start[k], hi = start[k + 1];
        if (hi - lo > 1)
            std::stable_sort(order.begin() + lo, order.begin() + hi,
                             [x](std::size_t a, std::size_t b) { return x[a] < x[b]; });
    }
    const double denom = static_cast<double>(n) + 1.0;
    for (std::size_t r = 0; r < n; ++r) out[order[r]] = (static_cast<double>(r) + 1.0) / denom;
}

void binned_counts(const Grid& g, const double* u, const double* v, std::size_t n,
                   std::int64_t* N) {
    const int M = g.M;
    std::memset(N, 0, sizeof(std::int64_t) * static_cast<std::size_t>(M) * M);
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

// ---- fit -------------------------------------------------------------------------------------
struct FitResult {
    std::vector<double> phi, P, a, b;
    double objective = NaN, grad_inf = NaN, edf = NaN, mean_loglik = NaN;
    int iterations = 0, sweeps = 0, n = 0;
    double lam = NaN, power = NaN;
};

struct Workspace {
    int M = 0, q = 0, A = 0, P = 0, NMM = 0;
    std::vector<double> lin, r, phi, bstate, aacc, bacc, Pacc;
    std::vector<double> S, Pwork, a, b, TE, Y, G, G2, PF, PE, EP, C, Mm, H, Lfac, Linv;
    std::vector<double> gr, step, diagA, tstep;
    SinkWork sw;

    void init(const Basis& bs) {
        const int m = bs.M, qq = bs.q, aa = bs.A;
        const int p = bs.P();
        const int nmm = 2 * m;
        if (M == m && q == qq && A == aa) return;
        M = m;
        q = qq;
        A = aa;
        P = p;
        NMM = nmm;
        const std::size_t MM = static_cast<std::size_t>(m) * m;
        const int q2 = qq * qq;
        lin.resize(P);
        r.resize(P);
        phi.resize(P);
        bstate.resize(m);
        aacc.resize(m);
        bacc.resize(m);
        Pacc.resize(MM);
        S.resize(MM);
        Pwork.resize(MM);
        a.resize(m);
        b.resize(m);
        TE.resize(static_cast<std::size_t>(qq) * m);
        Y.resize(static_cast<std::size_t>(q2) * m);
        G.resize(static_cast<std::size_t>(q2) * q2);
        G2.resize(q2);
        PF.resize(static_cast<std::size_t>(aa) * MM);
        PE.resize(static_cast<std::size_t>(m) * qq);
        EP.resize(static_cast<std::size_t>(qq) * m);
        C.resize(static_cast<std::size_t>(nmm) * P);
        Mm.resize(static_cast<std::size_t>(nmm) * nmm);
        H.resize(static_cast<std::size_t>(P) * P);
        Lfac.resize(static_cast<std::size_t>(P) * P);
        Linv.resize(static_cast<std::size_t>(P) * P);
        gr.resize(P);
        step.resize(P);
        diagA.resize(P);
        tstep.resize(P);
        sw.init(m);
    }
};

class Fitter {
   public:
    explicit Fitter(const Basis& bs) : bs_(bs), kn_(kernels()) { w_.init(bs); }

    FitResult run(const std::int64_t* N, double lam, double power);

   private:
    const Basis& bs_;
    const Kernels& kn_;
    Workspace w_;
    int sweeps_ = 0;

    double model(const double* phi, const double* b_in);
    void gradient(const double* P, const double* phi, double* g);
    void hessian(const double* P, double* H);
};

double Fitter::model(const double* phi, const double* b_in) {
    const Basis& bs = bs_;
    const int M = bs.M, q = bs.q, MM = M * M, Pdim = bs.P();
    compute_S(bs, phi, w_.TE.data(), w_.S.data());
    int iters = 0;
    const double shift = sinkhorn_solve(kn_, bs.g, w_.S.data(), b_in, w_.sw, w_.Pwork.data(),
                                        w_.a.data(), w_.b.data(), iters);
    sweeps_ += iters;
    double obj = 0.0;
    for (int i = 0; i < Pdim; ++i) obj += w_.lin[i] * phi[i];
    for (int i = 0; i < M; ++i)
        obj += bs.g.m[i] * (std::log(w_.a[i]) + std::log(w_.b[i]));
    obj -= shift;
    for (int i = 0; i < Pdim; ++i) obj -= w_.r[i] * phi[i] * phi[i];
    (void)q;
    return obj;
}

void Fitter::gradient(const double* P, const double* phi, double* g) {
    const Basis& bs = bs_;
    const int M = bs.M, q = bs.q, A = bs.A, MM = M * M, Pdim = bs.P();
    // EPE = E P E^T (q x q)
    kn_.dgemm(w_.EP.data(), M, bs.E.data(), M, P, M, q, M, M);      // EP = E P
    kn_.dgemm(w_.G2.data(), q, w_.EP.data(), M, bs.ET.data(), q, q, q, M);
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            const int f = i * q + j;
            g[f] = w_.lin[f] - w_.G2[f] - 2.0 * w_.r[f] * phi[f];
        }
    for (int k = 0; k < A; ++k) {
        const int f = q * q + k;
        const double dot = kn_.ddot(bs.atoms.data() + static_cast<std::size_t>(k) * MM, P, MM);
        g[f] = w_.lin[f] - dot - 2.0 * w_.r[f] * phi[f];
    }
    (void)Pdim;
}

void Fitter::hessian(const double* P, double* H) {
    const Basis& bs = bs_;
    const Kernels& kn = kn_;
    const int M = bs.M, q = bs.q, A = bs.A, MM = M * M;
    const int q2 = q * q, Pdim = bs.P(), NMM = 2 * M;

    // Htt[(i,j),(k,l)] = sum P E_i(a)E_k(a) E_j(b)E_l(b)
    kn.dgemm(w_.Y.data(), M, bs.EE.data(), M, P, M, q2, M, M);
    kn.dgemm(w_.G.data(), q2, w_.Y.data(), M, bs.EET.data(), q2, q2, q2, M);
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            const int f = i * q + j;
            for (int k = 0; k < q; ++k)
                for (int l = 0; l < q; ++l) {
                    const int g = k * q + l;
                    H[f * Pdim + g] = w_.G[(i * q + k) * q2 + (j * q + l)];
                }
        }

    // Cross atom blocks and their margin covariance rows.
    double* C = w_.C.data();
    for (int k = 0; k < A; ++k) {
        const double* at = bs.atoms.data() + static_cast<std::size_t>(k) * MM;
        double* pf = w_.PF.data() + static_cast<std::size_t>(k) * MM;
        for (int idx = 0; idx < MM; ++idx) pf[idx] = P[idx] * at[idx];
        const int cf = q2 + k;
        for (int a = 0; a < M; ++a) {
            double rsum = 0.0, csum = 0.0;
            for (int b = 0; b < M; ++b) {
                rsum += pf[a * M + b];
                csum += pf[b * M + a];
            }
            C[a * Pdim + cf] = rsum;
            C[(M + a) * Pdim + cf] = csum;
        }
        // ht = E * PF_k * E^T
        kn.dgemm(w_.TE.data(), M, bs.E.data(), M, pf, M, q, M, M);
        kn.dgemm(w_.G2.data(), q, w_.TE.data(), M, bs.ET.data(), q, q, q, M);
        for (int i = 0; i < q; ++i)
            for (int j = 0; j < q; ++j) {
                const int f = i * q + j;
                const double val = w_.G2[f];
                H[f * Pdim + cf] = val;
                H[cf * Pdim + f] = val;
            }
    }
    for (int k = 0; k < A; ++k)
        for (int l = k; l < A; ++l) {
            const double val = kn.ddot(w_.PF.data() + static_cast<std::size_t>(k) * MM,
                                       bs.atoms.data() + static_cast<std::size_t>(l) * MM, MM);
            H[(q2 + k) * Pdim + q2 + l] = val;
            H[(q2 + l) * Pdim + q2 + k] = val;
        }

    // Theta rows of C and margin covariance matrix Mm.
    kn.dgemm(w_.PE.data(), q, P, M, bs.ET.data(), q, M, q, M);  // PE = P E^T (M x q)
    kn.dgemm(w_.EP.data(), M, bs.E.data(), M, P, M, q, M, M);   // EP = E P (q x M)
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            const int f = i * q + j;
            for (int a = 0; a < M; ++a) {
                C[a * Pdim + f] = bs.E[i * M + a] * w_.PE[a * q + j];
                C[(M + a) * Pdim + f] = w_.EP[i * M + a] * bs.E[j * M + a];
            }
        }

    // Mm = E[M M^T] for the 2M row/column indicator features, plus a rank-one gauge fix.
    double* Mm = w_.Mm.data();
    std::fill(Mm, Mm + static_cast<std::size_t>(NMM) * NMM, 0.0);
    for (int a = 0; a < M; ++a) {
        double rsum = 0.0, csum = 0.0;
        for (int b = 0; b < M; ++b) {
            rsum += P[a * M + b];
            csum += P[b * M + a];
        }
        Mm[a * NMM + a] = rsum;
        Mm[(M + a) * NMM + (M + a)] = csum;
    }
    for (int a = 0; a < M; ++a)
        for (int b = 0; b < M; ++b) {
            const double val = P[a * M + b];
            Mm[a * NMM + (M + b)] = val;
            Mm[(M + b) * NMM + a] = val;
        }
    {
        double scale = 0.0;
        for (int i = 0; i < NMM; ++i) scale += Mm[i * NMM + i];
        const double al = scale / static_cast<double>(NMM) / static_cast<double>(NMM);
        for (int i = 0; i < NMM; ++i)
            for (int j = 0; j < NMM; ++j)
                Mm[i * NMM + j] += al * (((i < M) == (j < M)) ? 1.0 : -1.0);
    }
    bool ok = chol_factor(kn, Mm, NMM);
    if (!ok) {
        // Rebuild with a small diagonal jitter (should only be needed near-degenerate P).
        std::fill(Mm, Mm + static_cast<std::size_t>(NMM) * NMM, 0.0);
        for (int a = 0; a < M; ++a) {
            double rsum = 0.0, csum = 0.0;
            for (int b = 0; b < M; ++b) {
                rsum += P[a * M + b];
                csum += P[b * M + a];
            }
            Mm[a * NMM + a] = rsum;
            Mm[(M + a) * NMM + (M + a)] = csum;
        }
        for (int a = 0; a < M; ++a)
            for (int b = 0; b < M; ++b) {
                const double val = P[a * M + b];
                Mm[a * NMM + (M + b)] = val;
                Mm[(M + b) * NMM + a] = val;
            }
        double scale = 0.0;
        for (int i = 0; i < NMM; ++i) scale += Mm[i * NMM + i];
        const double al = scale / static_cast<double>(NMM) / static_cast<double>(NMM);
        const double jit = std::max(1e-12 * (scale / NMM), 1e-15);
        for (int i = 0; i < NMM; ++i)
            for (int j = 0; j < NMM; ++j)
                Mm[i * NMM + j] += al * (((i < M) == (j < M)) ? 1.0 : -1.0);
        for (int i = 0; i < NMM; ++i) Mm[i * NMM + i] += jit;
        ok = chol_factor(kn, Mm, NMM);
    }
    if (ok) {
        // Solve L Y = C, then H -= Y^T Y = C^T Mm^{-1} C (symmetric upper triangle).
        kn.trsm_lower(Mm, NMM, C, Pdim);
        for (int f = 0; f < Pdim; ++f) {
            for (int g = f; g < Pdim; ++g) {
                double s = 0.0;
                for (int a = 0; a < NMM; ++a) s += C[a * Pdim + f] * C[a * Pdim + g];
                H[f * Pdim + g] -= s;
                if (g != f) H[g * Pdim + f] -= s;
            }
        }
    }
    // Symmetrise.
    for (int f = 0; f < Pdim; ++f)
        for (int g = f + 1; g < Pdim; ++g) {
            const double s = 0.5 * (H[f * Pdim + g] + H[g * Pdim + f]);
            H[f * Pdim + g] = s;
            H[g * Pdim + f] = s;
        }
}

FitResult Fitter::run(const std::int64_t* N, double lam, double power) {
    const Basis& bs = bs_;
    const Kernels& kn = kn_;
    const int M = bs.M, q = bs.q, A = bs.A, MM = M * M;
    const int q2 = q * q, Pdim = bs.P();
    double total = 0.0;
    for (int i = 0; i < MM; ++i) total += static_cast<double>(N[i]);
    const double nobs = std::round(total / 16.0);
    if (nobs < 2.0) throw std::invalid_argument("atoms_hs: need at least 2 observations");
    std::vector<double> nu(MM);
    for (int i = 0; i < MM; ++i) nu[i] = static_cast<double>(N[i]) / total;

    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            const int f = i * q + j;
            w_.r[f] = PEN_EPS + (lam / nobs) * std::pow(bs.rho[i] + bs.rho[j], power);
        }
    for (int k = 0; k < A; ++k) w_.r[q2 + k] = PEN_EPS + lam / nobs;

    // lin: feature means under the binned data nu.
    kn.dgemm(w_.TE.data(), M, bs.E.data(), M, nu.data(), M, q, M, M);
    kn.dgemm(w_.G2.data(), q, w_.TE.data(), M, bs.ET.data(), q, q, q, M);
    for (int f = 0; f < q2; ++f) w_.lin[f] = w_.G2[f];
    for (int k = 0; k < A; ++k)
        w_.lin[q2 + k] =
            kn.ddot(bs.atoms.data() + static_cast<std::size_t>(k) * MM, nu.data(), MM);

    std::fill(w_.phi.begin(), w_.phi.end(), 0.0);
    for (int i = 0; i < M; ++i) w_.bstate[i] = 1.0;
    sweeps_ = 0;
    double obj = model(w_.phi.data(), w_.bstate.data());
    std::memcpy(w_.bstate.data(), w_.b.data(), sizeof(double) * M);
    std::memcpy(w_.aacc.data(), w_.a.data(), sizeof(double) * M);
    std::memcpy(w_.Pacc.data(), w_.Pwork.data(), sizeof(double) * MM);
    int its = 0;
    bool grad_current = false;
    for (int iter = 0; iter < FIT_MAXIT; ++iter) {
        if (!grad_current) {
            gradient(w_.Pacc.data(), w_.phi.data(), w_.gr.data());
            grad_current = true;
        }
        double gmax = 0.0;
        for (int i = 0; i < Pdim; ++i) gmax = std::max(gmax, std::fabs(w_.gr[i]));
        if (gmax < GRAD_TOL) break;
        ++its;
        hessian(w_.Pacc.data(), w_.H.data());
        double* A_mat = w_.H.data();
        for (int i = 0; i < Pdim; ++i) {
            A_mat[i * Pdim + i] += 2.0 * w_.r[i];
            w_.diagA[i] = A_mat[i * Pdim + i];
        }
        bool solved = chol_factor(kn, A_mat, Pdim);
        if (solved) {
            chol_solve(A_mat, Pdim, w_.gr.data(), w_.step.data());
            if (!(kn.ddot(w_.gr.data(), w_.step.data(), Pdim) > 0.0)) solved = false;
        }
        if (!solved) {
            for (int i = 0; i < Pdim; ++i)
                w_.step[i] = w_.gr[i] / std::max(w_.diagA[i], 1e-8);
        }
        const double gs = kn.ddot(w_.gr.data(), w_.step.data(), Pdim);
        // trust region on the log-density: max |dS| over the nodes
        compute_S(bs, w_.step.data(), w_.TE.data(), w_.S.data());
        double mx = 0.0;
        for (int i = 0; i < MM; ++i) mx = std::max(mx, std::fabs(w_.S[i]));
        double t = std::min(1.0, TRUST_LOG / std::max(mx, 1e-300));
        bool ok = false;
        for (int ls = 0; ls < 30; ++ls) {
            for (int i = 0; i < Pdim; ++i)
                w_.tstep[i] = w_.phi[i] + t * w_.step[i];
            const double obj2 = model(w_.tstep.data(), w_.bstate.data());
            if (std::isfinite(obj2) && obj2 >= obj + 1e-4 * t * gs - ARM_EPS) {
                ok = true;
                std::memcpy(w_.phi.data(), w_.tstep.data(), sizeof(double) * Pdim);
                std::memcpy(w_.bstate.data(), w_.b.data(), sizeof(double) * M);
                std::memcpy(w_.aacc.data(), w_.a.data(), sizeof(double) * M);
                std::memcpy(w_.Pacc.data(), w_.Pwork.data(), sizeof(double) * MM);
                obj = obj2;
                grad_current = false;
                break;
            }
            t /= 2.0;
        }
        if (!ok) break;
    }
    if (!grad_current) gradient(w_.Pacc.data(), w_.phi.data(), w_.gr.data());
    double gmax = 0.0;
    for (int i = 0; i < Pdim; ++i) gmax = std::max(gmax, std::fabs(w_.gr[i]));

    // Exact Hessian at the accepted parameters and EDF = tr((H + R)^-1 H).
    hessian(w_.Pacc.data(), w_.H.data());
    double edf = NaN;
    {
        double* Lc = w_.Lfac.data();
        std::memcpy(Lc, w_.H.data(), sizeof(double) * Pdim * Pdim);
        for (int i = 0; i < Pdim; ++i) Lc[i * Pdim + i] += 2.0 * w_.r[i];
        bool pd = chol_factor(kn, Lc, Pdim);
        if (!pd) {
            double dmax = 0.0;
            for (int i = 0; i < Pdim; ++i)
                dmax = std::max(dmax, std::fabs(w_.H[i * Pdim + i] + 2.0 * w_.r[i]));
            std::memcpy(Lc, w_.H.data(), sizeof(double) * Pdim * Pdim);
            for (int i = 0; i < Pdim; ++i)
                Lc[i * Pdim + i] += 2.0 * w_.r[i] + 1e-10 * std::max(dmax, 1.0);
            pd = chol_factor(kn, Lc, Pdim);
        }
        if (pd) {
            double* Linv = w_.Linv.data();
            std::fill(Linv, Linv + static_cast<std::size_t>(Pdim) * Pdim, 0.0);
            for (int i = 0; i < Pdim; ++i) {
                double* out = Linv + i * Pdim;
                const double* li = Lc + i * Pdim;
                for (int k = 0; k < i; ++k) {
                    const double c = li[k];
                    const double* lk = Linv + k * Pdim;
                    for (int j = 0; j <= k; ++j) out[j] += c * lk[j];
                }
                const double inv = 1.0 / li[i];
                for (int j = 0; j < i; ++j) out[j] = -out[j] * inv;
                out[i] = inv;
            }
            edf = static_cast<double>(Pdim);
            for (int i = 0; i < Pdim; ++i) {
                double d = 0.0;
                for (int k = i; k < Pdim; ++k)
                    d += Linv[k * Pdim + i] * Linv[k * Pdim + i];
                edf -= 2.0 * w_.r[i] * d;
            }
        }
    }

    FitResult res;
    res.phi = w_.phi;
    res.P = w_.Pacc;
    res.a = w_.aacc;
    res.b.assign(w_.bstate.begin(), w_.bstate.end());
    res.objective = obj;
    res.grad_inf = gmax;
    res.edf = edf;
    res.iterations = its;
    res.sweeps = sweeps_;
    res.n = static_cast<int>(std::min(nobs, 2147483647.0));
    res.lam = lam;
    res.power = power;
    double mean_ll = obj;
    for (int i = 0; i < Pdim; ++i) mean_ll += w_.r[i] * w_.phi[i] * w_.phi[i];
    for (int i = 0; i < M; ++i) mean_ll -= 2.0 * bs.g.m[i] * std::log(bs.g.m[i]);
    res.mean_loglik = mean_ll;
    return res;
}

}  // namespace

// ---- fitted state and evaluation --------------------------------------------------------------
struct State {
    std::shared_ptr<const Basis> bs;
    FitResult r;
    bool fitted = false;
    std::vector<double> Dt[2];
    std::vector<double> cum[2];
    std::vector<double> Icum, Id;

    void build() {
        const Basis& basis = *bs;
        const Grid& g = basis.g;
        const int M = basis.M, MP = M + 2, MPM = MP * MP;
        const double* m = g.m.data();
        const double* P = r.P.data();
        for (int k = 0; k < 2; ++k) {
            Dt[k].assign(MPM, 0.0);
            cum[k].assign(MPM, 0.0);
        }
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
                double* cc = cum[k].data() + i * MP;
                const double* dd = Dt[k].data() + i * MP;
                cc[0] = 0.0;
                for (int j = 0; j < MP - 1; ++j)
                    cc[j + 1] = cc[j] + g.w[j] * (dd[j] + dd[j + 1]) / 2.0;
            }
        }
        Icum.assign(MPM, 0.0);
        Id.assign(MPM, 0.0);
        for (int i = 0; i < MP - 1; ++i)
            for (int j = 0; j < MP; ++j) {
                const int a = i * MP + j, b = (i + 1) * MP + j;
                Icum[b] = Icum[a] + g.w[i] * (cum[0][a] + cum[0][b]) / 2.0;
                Id[b] = Id[a] + g.w[i] * (Dt[0][a] + Dt[0][b]) / 2.0;
            }
    }

    double pdf(double u, double v) const {
        if (std::isnan(u) || std::isnan(v)) return NaN;
        const Grid& g = bs->g;
        const int MP = bs->M + 2;
        int i, j;
        double s, t;
        g.locate(u, i, s);
        g.locate(v, j, t);
        const double* d = Dt[0].data() + i * MP + j;
        return (1 - s) * ((1 - t) * d[0] + t * d[1]) +
               s * ((1 - t) * d[MP] + t * d[MP + 1]);
    }

    double h(int k, double x, double y) const {
        if (std::isnan(x) || std::isnan(y)) return NaN;
        const Grid& g = bs->g;
        const int MP = bs->M + 2;
        int i, j;
        double s, t;
        g.locate(x, i, s);
        g.locate(y, j, t);
        const double* d = Dt[k].data();
        const double* cm = cum[k].data();
        const double c0 = (1 - s) * cm[i * MP + j] + s * cm[(i + 1) * MP + j];
        const double d0 = (1 - s) * d[i * MP + j] + s * d[(i + 1) * MP + j];
        const double d1 = (1 - s) * d[i * MP + j + 1] + s * d[(i + 1) * MP + j + 1];
        const double hv = c0 + g.w[j] * (d0 * t + (d1 - d0) * t * t / 2.0);
        return std::min(std::max(hv, 0.0), 1.0);
    }

    double hinv(int k, double x, double qv) const {
        if (std::isnan(x) || std::isnan(qv)) return NaN;
        const Grid& g = bs->g;
        const int M = bs->M, MP = M + 2;
        int i;
        double s;
        g.locate(x, i, s);
        qv = std::min(std::max(qv, 0.0), 1.0);
        const double* d = Dt[k].data();
        const double* c0 = cum[k].data() + i * MP;
        const double* c1 = cum[k].data() + (i + 1) * MP;
        int lo = 0, hi = MP;
        while (hi - lo > 1) {
            const int mid = (lo + hi) >> 1;
            if ((1 - s) * c0[mid] + s * c1[mid] <= qv)
                lo = mid;
            else
                hi = mid;
        }
        const int j = std::min(lo, M);
        const double rowj = (1 - s) * c0[j] + s * c1[j];
        const double d0 = (1 - s) * d[i * MP + j] + s * d[(i + 1) * MP + j];
        const double d1 = (1 - s) * d[i * MP + j + 1] + s * d[(i + 1) * MP + j + 1];
        const double rhs = std::max(qv - rowj, 0.0) / g.w[j];
        const double disc = std::sqrt(std::max(d0 * d0 + 2.0 * (d1 - d0) * rhs, 0.0));
        const double den = d0 + disc;
        double t = (den > 0.0) ? 2.0 * rhs / den : 0.0;
        t = std::min(std::max(t, 0.0), 1.0);
        return g.ut[j] + g.w[j] * t;
    }

    double cdf(double u, double v) const {
        if (std::isnan(u) || std::isnan(v)) return NaN;
        const Grid& g = bs->g;
        const int MP = bs->M + 2;
        int i, j;
        double s, t;
        g.locate(u, i, s);
        g.locate(v, j, t);
        const double ct0 = t - t * t / 2.0, ct1 = t * t / 2.0;
        const double wj = g.w[j];
        auto G = [&](int l) {
            const double* d = Dt[0].data() + l * MP + j;
            return cum[0][l * MP + j] + wj * (ct0 * d[0] + ct1 * d[1]);
        };
        const int ij = i * MP + j;
        const double below = Icum[ij] + wj * (ct0 * Id[ij] + ct1 * Id[ij + 1]);
        const double c = below + g.w[i] * ((s - s * s / 2.0) * G(i) + (s * s / 2.0) * G(i + 1));
        return std::min(std::max(c, 0.0), 1.0);
    }

    void eval_batch(const double* u, const double* v, double* lp, double* h1, double* h2,
                    std::size_t n, bool add_logpdf) const {
        const Grid& g = bs->g;
        const int MP = bs->M + 2;
        const double* d0 = Dt[0].data();
        const double* d1 = Dt[1].data();
        const double* cm0 = cum[0].data();
        const double* cm1 = cum[1].data();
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
                const double pdfv = (1 - s) * ((1 - t) * d[0] + t * d[1]) +
                                    s * ((1 - t) * d[MP] + t * d[MP + 1]);
                const double lv = std::log(std::max(pdfv, 1e-300));
                if (add_logpdf)
                    lp[k] += lv;
                else
                    lp[k] = lv;
            }
            if (h1) {
                const double c0 = (1 - s) * cm0[i * MP + j] + s * cm0[(i + 1) * MP + j];
                const double dd0 = (1 - s) * d0[i * MP + j] + s * d0[(i + 1) * MP + j];
                const double dd1 =
                    (1 - s) * d0[i * MP + j + 1] + s * d0[(i + 1) * MP + j + 1];
                const double hv = c0 + g.w[j] * (dd0 * t + (dd1 - dd0) * t * t / 2.0);
                h1[k] = std::min(std::max(hv, 0.0), 1.0);
            }
            if (h2) {
                const double c0 = (1 - t) * cm1[j * MP + i] + t * cm1[(j + 1) * MP + i];
                const double dd0 = (1 - t) * d1[j * MP + i] + t * d1[(j + 1) * MP + i];
                const double dd1 =
                    (1 - t) * d1[j * MP + i + 1] + t * d1[(j + 1) * MP + i + 1];
                const double hv = c0 + g.w[i] * (dd0 * s + (dd1 - dd0) * s * s / 2.0);
                h2[k] = std::min(std::max(hv, 0.0), 1.0);
            }
        }
    }
};

namespace {

std::shared_ptr<const State> make_state(const std::shared_ptr<const Basis>& bs,
                                        const FitResult& r, bool fitted) {
    auto st = std::make_shared<State>();
    st->bs = bs;
    st->r = r;
    st->fitted = fitted;
    st->build();
    return st;
}

double margin_error_of(const std::vector<double>& P, const Basis& bs) {
    const Grid& g = bs.g;
    const int M = bs.M;
    double err = 0.0;
    for (int i = 0; i < M; ++i) {
        double rs = 0.0, cs = 0.0;
        for (int j = 0; j < M; ++j) {
            rs += P[i * M + j];
            cs += P[j * M + i];
        }
        err = std::max(err, std::max(std::fabs(rs - g.m[i]), std::fabs(cs - g.m[i])) / g.m[i]);
    }
    return std::isfinite(err) ? err : std::numeric_limits<double>::infinity();
}

void check_phi(const Basis& bs, const std::vector<double>& phi) {
    const int Pdim = bs.P();
    if (static_cast<int>(phi.size()) != Pdim) {
        throw std::invalid_argument("atoms_hs: expected " + std::to_string(Pdim) +
                                    " parameters (q*q basis terms, then atom weights)");
    }
    for (double x : phi)
        if (!std::isfinite(x)) throw std::invalid_argument("atoms_hs: parameters must be finite");
}

FitResult unfitted_result(const std::vector<double>& phi) {
    FitResult r;
    r.phi = phi;
    return r;
}

std::shared_ptr<const State> from_sinkhorn(const std::shared_ptr<const Basis>& bs,
                                           const std::vector<double>& phi) {
    const Basis& basis = *bs;
    const int M = basis.M, MM = M * M;
    FitResult r = unfitted_result(phi);
    std::vector<double> TE(static_cast<std::size_t>(basis.q) * M), S(MM);
    compute_S(basis, r.phi.data(), TE.data(), S.data());
    std::vector<double> ones(M, 1.0);
    auto wk = std::make_unique<SinkWork>();
    wk->init(M);
    // rowsK pointers were set in init; K will be written by sinkhorn_solve.
    r.P.assign(MM, 0.0);
    r.a.assign(M, 0.0);
    r.b.assign(M, 0.0);
    int iters = 0;
    sinkhorn_solve(kernels(), basis.g, S.data(), ones.data(), *wk, r.P.data(), r.a.data(),
                   r.b.data(), iters);
    r.sweeps = iters;
    if (!(margin_error_of(r.P, basis) <= 1e-8))
        throw std::invalid_argument(
            "atoms_hs: Sinkhorn did not converge for these parameters (too extreme)");
    return make_state(bs, r, false);
}

void validate_settings(const FitSettings& settings) {
    checked_config(settings.config);
    if (!settings.automatic &&
        !(std::isfinite(settings.lam) && settings.lam >= 0.0 && std::isfinite(settings.power) &&
          settings.power >= 0.0))
        throw std::invalid_argument("atoms_hs: lam and power must be finite and non-negative");
}

std::shared_ptr<const State> fit_state_from_counts(const std::shared_ptr<const Basis>& bs,
                                                   const std::int64_t* N,
                                                   const FitSettings& settings) {
    validate_settings(settings);
    if (!settings.automatic) {
        Fitter f(*bs);
        return make_state(bs, f.run(N, settings.lam, settings.power), true);
    }
    FitResult best;
    double best_score = -std::numeric_limits<double>::infinity();
    bool have = false;
    for (int c = 0; c < 6; ++c) {
        Fitter f(*bs);
        FitResult r = f.run(N, CANDIDATES[c][0], CANDIDATES[c][1]);
        const double score = r.n * r.mean_loglik - 2.0 * r.edf;
        if (std::isfinite(score) && (!have || score > best_score)) {
            best_score = score;
            best = std::move(r);
            have = true;
        }
    }
    if (!have)
        throw std::runtime_error("atoms_hs: all automatic penalty fits failed");
    return make_state(bs, best, true);
}

void transform_phi(const Basis& bs, const std::vector<double>& in, int op,
                   std::vector<double>& out) {
    const int q = bs.q, A = bs.A;
    const int q2 = q * q;
    out.assign(bs.P(), 0.0);
    for (int i = 0; i < q; ++i)
        for (int j = 0; j < q; ++j) {
            const double v = in[i * q + j];
            if (op == 0)
                out[i * q + j] = bs.parity[i] * v;
            else if (op == 1)
                out[i * q + j] = bs.parity[j] * v;
            else
                out[j * q + i] = v;
        }
    for (int k = 0; k < A; ++k) {
        const int dest = bs.atom_dest[op][k];
        const double sg = bs.atom_sign[op][k];
        out[q2 + dest] += sg * in[q2 + k];
    }
}

std::shared_ptr<const State> transform_state(const std::shared_ptr<const State>& s, int op) {
    const Basis& bs = *s->bs;
    const int M = bs.M, MM = M * M;
    auto st = std::make_shared<State>();
    st->bs = s->bs;
    st->fitted = s->fitted;
    st->r = s->r;
    std::vector<double> phinew;
    transform_phi(bs, s->r.phi, op, phinew);
    st->r.phi = std::move(phinew);
    std::vector<double> Pnew(MM), anew(M), bnew(M);
    for (int a = 0; a < M; ++a) {
        for (int b = 0; b < M; ++b) {
            if (op == 0)
                Pnew[a * M + b] = s->r.P[(M - 1 - a) * M + b];
            else if (op == 1)
                Pnew[a * M + b] = s->r.P[a * M + (M - 1 - b)];
            else
                Pnew[a * M + b] = s->r.P[b * M + a];
        }
    }
    if (op == 0) {
        for (int a = 0; a < M; ++a) {
            anew[a] = s->r.a[M - 1 - a];
            bnew[a] = s->r.b[a];
        }
    } else if (op == 1) {
        for (int a = 0; a < M; ++a) {
            anew[a] = s->r.a[a];
            bnew[a] = s->r.b[M - 1 - a];
        }
    } else {
        for (int a = 0; a < M; ++a) {
            anew[a] = s->r.b[a];
            bnew[a] = s->r.a[a];
        }
    }
    st->r.P = std::move(Pnew);
    st->r.a = std::move(anew);
    st->r.b = std::move(bnew);
    st->build();
    return st;
}

}  // namespace

Copula::Copula() {
    static const std::shared_ptr<const State> independence = [] {
        auto bs = get_basis(Config{});
        std::vector<double> phi(bs->P(), 0.0);
        return from_sinkhorn(bs, phi);
    }();
    s_ = independence;
}

Copula Copula::fit(const double* u, const double* v, std::size_t n, const FitSettings& settings) {
    if (n < 2) throw std::invalid_argument("atoms_hs: need at least 2 observations");
    for (std::size_t i = 0; i < n; ++i)
        if (!(u[i] >= 0.0 && u[i] <= 1.0 && v[i] >= 0.0 && v[i] <= 1.0))
            throw std::invalid_argument(
                "atoms_hs: data must be finite pseudo-observations in [0, 1]");
    validate_settings(settings);
    auto bs = get_basis(settings.config);
    std::vector<double> pu(n), pv(n);
    if (settings.rank) {
        pseudo_obs(u, n, pu.data());
        pseudo_obs(v, n, pv.data());
    } else {
        std::copy(u, u + n, pu.begin());
        std::copy(v, v + n, pv.begin());
    }
    const int M = bs->M;
    std::vector<std::int64_t> N(static_cast<std::size_t>(M) * M);
    binned_counts(bs->g, pu.data(), pv.data(), n, N.data());
    return Copula(fit_state_from_counts(bs, N.data(), settings));
}

Copula Copula::fit_counts(const std::int64_t* counts, const FitSettings& settings) {
    validate_settings(settings);
    auto bs = get_basis(settings.config);
    const int M = bs->M, MM = M * M;
    std::int64_t total = 0;
    for (int i = 0; i < MM; ++i) {
        if (counts[i] < 0) throw std::invalid_argument("atoms_hs: binned counts must be non-negative");
        total += counts[i];
    }
    if (total <= 0 || total % 16 != 0 || total / 16 < 2)
        throw std::invalid_argument("atoms_hs: binned counts must sum to 16 * n with n >= 2");
    return Copula(fit_state_from_counts(bs, counts, settings));
}

Copula Copula::from_parameters(const std::vector<double>& phi, const Config& config) {
    auto bs = get_basis(config);
    check_phi(*bs, phi);
    return Copula(from_sinkhorn(bs, phi));
}

Copula Copula::from_scaling(const std::vector<double>& phi, const std::vector<double>& a,
                            const std::vector<double>& b, const Config& config) {
    auto bs = get_basis(config);
    check_phi(*bs, phi);
    const int M = bs->M, MM = M * M;
    if (static_cast<int>(a.size()) != M || static_cast<int>(b.size()) != M)
        throw std::invalid_argument("atoms_hs: scaling vectors must have M entries");
    for (int i = 0; i < M; ++i)
        if (!(std::isfinite(a[i]) && std::isfinite(b[i])))
            throw std::invalid_argument("atoms_hs: scaling entries must be finite");
    FitResult r = unfitted_result(phi);
    std::vector<double> TE(static_cast<std::size_t>(bs->q) * M), S(MM), K(MM);
    compute_S(*bs, r.phi.data(), TE.data(), S.data());
    exp_kernel(S.data(), MM, K.data());
    r.a = a;
    r.b = b;
    r.P.assign(MM, 0.0);
    kernels().scale_both(r.P.data(), K.data(), r.a.data(), r.b.data(), M);
    if (!(margin_error_of(r.P, *bs) <= 1e-8)) return from_parameters(phi, config);
    return Copula(make_state(bs, r, false));
}

double Copula::pdf(double u, double v) const { return s_->pdf(u, v); }
double Copula::logpdf(double u, double v) const {
    const double p = s_->pdf(u, v);
    if (std::isnan(p)) return NaN;
    return std::log(std::max(p, 1e-300));
}
void Copula::eval_batch(const double* u, const double* v, double* lp, double* h1, double* h2,
                        std::size_t n, bool add_logpdf) const {
    s_->eval_batch(u, v, lp, h1, h2, n, add_logpdf);
}
double Copula::loglik_ranks(const int* ra, const int* rb, const double* u_of, std::size_t n) const {
    const State& s = *s_;
    double total = 0.0;
    for (std::size_t i = 0; i < n; ++i)
        total += std::log(std::max(s.pdf(u_of[ra[i]], u_of[rb[i]]), 1e-300));
    return total;
}
double Copula::cdf(double u, double v) const { return s_->cdf(u, v); }
double Copula::hfunc1(double u, double v) const { return s_->h(0, u, v); }
double Copula::hfunc2(double u, double v) const { return s_->h(1, v, u); }
double Copula::hinv1(double u, double p) const { return s_->hinv(0, u, p); }
double Copula::hinv2(double p, double v) const { return s_->hinv(1, v, p); }

Copula Copula::reflected(int axis) const {
    if (axis != 0 && axis != 1)
        throw std::invalid_argument("atoms_hs: reflection axis must be 0 (u1) or 1 (u2)");
    return Copula(transform_state(s_, axis));
}
Copula Copula::transposed() const { return Copula(transform_state(s_, 2)); }

std::vector<double> Copula::parameters() const { return s_->r.phi; }
std::vector<double> Copula::scaling_a() const { return s_->r.a; }
std::vector<double> Copula::scaling_b() const { return s_->r.b; }
double Copula::margin_error() const { return margin_error_of(s_->r.P, *s_->bs); }
bool Copula::fitted() const { return s_->fitted; }
bool Copula::is_independence() const {
    for (double x : s_->r.phi)
        if (x != 0.0) return false;
    return true;
}
int Copula::npars() const { return s_->bs->P(); }
Config Copula::config() const { return s_->bs->cfg; }
double Copula::lam() const { return s_->r.lam; }
double Copula::power() const { return s_->r.power; }
double Copula::edf() const { return s_->r.edf; }
double Copula::loglik() const { return s_->fitted ? s_->r.n * s_->r.mean_loglik : NaN; }
double Copula::objective() const { return s_->r.objective; }
double Copula::grad_inf() const { return s_->r.grad_inf; }
int Copula::nobs() const { return s_->r.n; }
int Copula::iterations() const { return s_->r.iterations; }
int Copula::sinkhorn_sweeps() const { return s_->r.sweeps; }
std::vector<double> Copula::basis_rho() const { return s_->bs->rho; }
std::vector<double> Copula::reflection_signs() const { return s_->bs->parity; }
std::vector<double> Copula::basis_E() const { return s_->bs->E; }
std::vector<double> Copula::grid_z() const { return s_->bs->g.z; }
std::vector<double> Copula::grid_u() const { return s_->bs->g.u; }
std::vector<double> Copula::grid_m() const { return s_->bs->g.m; }

}  // namespace atomvine::atomshs
