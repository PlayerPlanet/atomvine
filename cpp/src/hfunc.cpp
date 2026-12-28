// h-functions of the ATOMS8 pair copula: tables (fast path), quadrature (exact path) and
// gradients.
//
// Everything in the model is clipped at |z| <= ZCLIP: the Hermite terms clamp the normal score
// and the atoms clamp u and v to [Phi(-ZCLIP), Phi(ZCLIP)]. Hence, for fixed conditioning
// value, the density is constant in the running *uniform* coordinate outside the clip, the tails
// of every conditional integral are closed form, and the conditional distribution for
// u < Phi(-ZCLIP) equals the one at u = Phi(-ZCLIP). In the running normal score s the integrand
// g(s) = exp(eta(z_c, s)) phi(s) on [-ZCLIP, ZCLIP] is smooth, so both paths work in normal-score
// space:
//
//   h(r | c) = [e_L Phi(-ZCLIP) + int_{-ZCLIP}^{x} g(s) ds] / N,   x = Phi^{-1}(r) inside the clip,
//   N        = e_L Phi(-ZCLIP) + int_{-ZCLIP}^{ZCLIP} g(s) ds + e_R Phi(-ZCLIP),
//
// with e_L, e_R the (constant) density beyond either end. h is normalised by N, not by
// exp(A(theta)): A comes from a finite quadrature, so rows of c integrate to 1 only roughly.
//
// Tables: for each of HT_COND + 1 conditioning nodes z_a (uniform on the clip), the normalised
// cumulative H(s_b) and density g(s_b) / N at HT_RUN + 1 uniform running nodes s_b, with panel
// masses from HT_GL-point Gauss-Legendre rules, and g' = dg/ds. Evaluation is quintic Hermite
// in s (H, dH/ds = g and d^2H/ds^2 = g' are stored) and HT_CORDER-point Lagrange in z_c.
#include <algorithm>
#include <atomvine/kernels.hpp>
#include <atomvine/pair.hpp>
#include <atomvine/vine.hpp>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "internal.hpp"

#define HT_QUINTIC_ON ATOMVINE_HT_QUINTIC

namespace atomvine {
namespace {

using detail::ATOM_SWAP;
using detail::hermite;
using detail::hermite_d;
using detail::norm_pdf;

constexpr int NC = HT_COND, NT = HT_RUN, NQT = HT_GL;
// Running points per row: the NB nodes s_b first, then the Gauss-Legendre points, grouped by GL
// index: point j of panel b is at NB + j * NT + b (so panel sums vectorise over panels).
constexpr int NR = NT * (NQT + 1) + 1;
constexpr int NB = NT + 1;     // running nodes per row
constexpr int TS = 3;          // stored per node: H, dH/ds = g, d^2H/ds^2 = g'
constexpr int CO = HT_CORDER;  // Lagrange stencil size in the conditioning score
constexpr double DS = 2.0 * ZCLIP / NT;

/// Conditioning grid: uniform in tau, z = A tanh(tau) on [-ZCLIP, ZCLIP], so the spacing in z
/// shrinks by the factor HT_CRATIO from the centre to the clip ends, where the conditional
/// distributions of tail-dependent copulas narrow (their width in z falls like 1 / |z|).
/// HT_CRATIO = 1 is a uniform grid. Positions p in [0, NC] index the nodes.
struct CondMap {
    double tm = 0.0, A = 1.0, dp = 1.0;  // tau range [-tm, tm], scale A, tau per node
    bool uniform = true;
    CondMap() {
        const double R = HT_CRATIO;
        uniform = !(R > 1.0);
        if (uniform) {
            dp = 2.0 * ZCLIP / NC;
        } else {
            tm = std::acosh(std::sqrt(R));
            A = ZCLIP / std::tanh(tm);
            dp = 2.0 * tm / NC;
        }
    }
    double pos(double z) const {  // z (clamped) -> p
        z = std::clamp(z, -ZCLIP, ZCLIP);
        return uniform ? (z + ZCLIP) / dp : (std::atanh(z / A) + tm) / dp;
    }
    double node(int a) const {
        if (a <= 0) return -ZCLIP;
        if (a >= NC) return ZCLIP;
        return uniform ? -ZCLIP + a * dp : A * std::tanh(-tm + a * dp);
    }
    double dzdp(int a) const {  // dz / dp at node a
        if (uniform) return dp;
        const double c = std::cosh(-tm + a * dp);
        return A * dp / (c * c);
    }
    double dposdz(double z) const {  // dp / dz, 0 outside the clip
        if (!(z > -ZCLIP && z < ZCLIP)) return 0.0;
        if (uniform) return 1.0 / dp;
        const double c = std::cosh(std::atanh(z / A));
        return 1.0 / (A * dp * c * c);
    }
};
const CondMap& cmap() {
    static const CondMap m;
    return m;
}
static_assert(NC >= CO - 1, "too few conditioning nodes for the stencil");
static_assert(CO >= 2 && CO <= 8, "unsupported stencil size");

inline std::size_t tix(int a, int b) { return (static_cast<std::size_t>(a) * NB + b) * TS; }

/// Constants of the table grid, shared by all copulas (built on first use).
struct Grid {
    double tail = 0.0;           // Phi(-ZCLIP) = 1 - Phi(ZCLIP)
    std::vector<double> Hr;      // NH x NR Hermite features at the running points
    std::vector<double> lphi;    // NR log phi(s)
    std::vector<double> wq;      // NQT Gauss-Legendre weights times the panel width
    std::vector<double> sB;      // NB running nodes
    std::vector<double> HdB;     // NH x NB d/ds of the Hermite features at the nodes (inner limit)
    std::vector<double> dlphiB;  // NB d log phi / ds = -s at the nodes
    std::vector<double> Hc;      // (NC + 1) x NH Hermite features at the conditioning nodes
    std::vector<double> At;      // (NC + 1) x NATOM x NR standardised atoms at (u = z_a, v = s)
    std::vector<double> AtdB;    // (NC + 1) x NATOM x NB their d/ds at the nodes (inner limit)

    static const Grid& get() {
        static const Grid g = build();
        return g;
    }

    static Grid build() {
        const Model& M = Model::get();
        Grid G;
        G.tail = norm_cdf(-ZCLIP);
        std::vector<double> q, qw;
        detail::gauss_legendre01(NQT, q, qw);
        std::vector<double> s(NR), us(NR);
        G.wq.resize(NQT);
        for (int j = 0; j < NQT; ++j) G.wq[j] = qw[j] * DS;
        for (int b = 0; b <= NT; ++b) s[b] = -ZCLIP + b * DS;
        for (int b = 0; b < NT; ++b)
            for (int j = 0; j < NQT; ++j) {
                const int f = NB + j * NT + b;
                s[f] = -ZCLIP + (b + q[j]) * DS;
            }
        G.Hr.resize(static_cast<std::size_t>(NH) * NR);
        G.lphi.resize(NR);
        double h[NH];
        for (int f = 0; f < NR; ++f) {
            hermite(s[f], h);
            for (int k = 0; k < NH; ++k) G.Hr[static_cast<std::size_t>(k) * NR + f] = h[k];
            G.lphi[f] = -0.5 * s[f] * s[f] - 0.5 * std::log(2.0 * detail::PI);
            us[f] = norm_cdf(s[f]);
        }
        G.sB.resize(NB);
        G.dlphiB.resize(NB);
        G.HdB.resize(static_cast<std::size_t>(NH) * NB);
        for (int b = 0; b < NB; ++b) {
            G.sB[b] = s[b];
            G.dlphiB[b] = -G.sB[b];
            hermite(G.sB[b], h);
            G.HdB[b] = 0.0;
            for (int k = 1; k < NH; ++k)
                G.HdB[static_cast<std::size_t>(k) * NB + b] = std::sqrt(static_cast<double>(k)) * h[k - 1];
        }
        G.Hc.resize(static_cast<std::size_t>(NC + 1) * NH);
        G.At.resize(static_cast<std::size_t>(NC + 1) * NATOM * NR);
        G.AtdB.resize(static_cast<std::size_t>(NC + 1) * NATOM * NB);
        parallel_for(NC + 1, 0, [&](int a) {
            double av[NATOM], du[NATOM], dv[NATOM];
            const double z = cmap().node(a), u = norm_cdf(z);
            hermite(z, &G.Hc[static_cast<std::size_t>(a) * NH]);
            for (int f = 0; f < NR; ++f) {
                atom_values(u, us[f], av);
                for (int q8 = 0; q8 < NATOM; ++q8)
                    G.At[(static_cast<std::size_t>(a) * NATOM + q8) * NR + f] =
                        (av[q8] - M.amu[q8]) / M.asd[q8];
            }
            for (int b = 0; b < NB; ++b) {
                const double sb = G.sB[b];
                detail::atom_values_grad(u, us[b], av, du, dv, true);
                for (int q8 = 0; q8 < NATOM; ++q8)
                    G.AtdB[(static_cast<std::size_t>(a) * NATOM + q8) * NB + b] =
                        dv[q8] * norm_pdf(sb) / M.asd[q8];
            }
        });
        return G;
    }
};

/// Coefficients of one direction of a copula's h-table. dir 1: h(v | u), rows indexed by u's
/// score. dir 2: h(u | v); by the symmetry of the atoms, atom q at (s, z_a) is atom
/// ATOM_SWAP[q] at (z_a, s), and the Hermite matrix is transposed.
struct DirCoef {
    double Th[NH][NH] = {};  // Th[k][j]: coefficient of He_k(z_a) He_j(s)
    double beta[NATOM] = {};
};
DirCoef make_coef(const std::vector<double>& theta, int dir) {
    const Model& M = Model::get();
    DirCoef C;
    for (int p = 0; p < M.P0; ++p) {
        if (dir == 1)
            C.Th[M.ij[p]][M.ik[p]] = theta[p];
        else
            C.Th[M.ik[p]][M.ij[p]] = theta[p];
    }
    for (int q = 0; q < NATOM; ++q) C.beta[q] = theta[M.P0 + (dir == 1 ? q : ATOM_SWAP[q])];
    return C;
}

/// Fill table row a (NB x TS values). eta (NR) and deta (NB) are scratch.
void build_row(const DirCoef& C, int a, double* row, double* eta, double* deta) {
    const Grid& G = Grid::get();
    const double* hc = &G.Hc[static_cast<std::size_t>(a) * NH];
    double coef[NH];
    for (int j = 0; j < NH; ++j) {
        double acc = 0.0;
        for (int k = 0; k < NH; ++k) acc += hc[k] * C.Th[k][j];
        coef[j] = acc;
    }
    // eta = log phi + coef . He(s) + beta . atoms, and its s-derivative at the nodes, as one
    // linear combination of grid rows each (SIMD kernel).
    const double* rows[1 + NH + NATOM];
    const double* drows[1 + NH + NATOM];
    double c[1 + NH + NATOM];
    int m = 0;
    rows[m] = G.lphi.data();
    drows[m] = G.dlphiB.data();
    c[m++] = 1.0;
    for (int j = 0; j < NH; ++j) {
        rows[m] = &G.Hr[static_cast<std::size_t>(j) * NR];
        drows[m] = &G.HdB[static_cast<std::size_t>(j) * NB];
        c[m++] = coef[j];
    }
    for (int q = 0; q < NATOM; ++q) {
        if (C.beta[q] == 0.0) continue;
        rows[m] = &G.At[(static_cast<std::size_t>(a) * NATOM + q) * NR];
        drows[m] = &G.AtdB[(static_cast<std::size_t>(a) * NATOM + q) * NB];
        c[m++] = C.beta[q];
    }
    const Kernels& K = kernels();
    K.lincomb(rows, c, m, eta, NR);
    K.lincomb(drows, c, m, deta, NB);
    // Stabilise by the row maximum (8 independent lanes: a single running max is a serial
    // dependency chain).
    constexpr int L8 = 8;
    double m8[L8];
    for (double& x : m8) x = -1e300;
    int f = 0;
    for (; f + L8 <= NR; f += L8)
        for (int k = 0; k < L8; ++k) m8[k] = eta[f + k] > m8[k] ? eta[f + k] : m8[k];
    for (; f < NR; ++f) m8[0] = std::max(m8[0], eta[f]);
    double mx = m8[0];
    for (double x : m8) mx = std::max(mx, x);
    for (int i = 0; i < NR; ++i) eta[i] -= mx;
    kernels().vexp(eta, eta, NR);  // now g(s) / exp(mx)
    // Panel masses (vectorised over panels), then the cumulative sum over panels.
    double pm[NT];
    for (int b = 0; b < NT; ++b) pm[b] = 0.0;
    for (int j = 0; j < NQT; ++j) {
        const double wj = G.wq[j];
        const double* gj = eta + NB + j * NT;
        for (int b = 0; b < NT; ++b) pm[b] += wj * gj[b];
    }
    const double eL = std::exp(-G.lphi[0]), eR = std::exp(-G.lphi[NT]);
    double cum = eta[0] * eL * G.tail;
    for (int b = 0; b < NB; ++b) {
        if (b > 0) cum += pm[b - 1];
        row[b * TS] = cum;
        row[b * TS + 1] = eta[b];
        row[b * TS + 2] = eta[b] * deta[b];
    }
    const double inv = 1.0 / (cum + eta[NT] * eR * G.tail);
    for (int k = 0; k < NB * TS; ++k) row[k] *= inv;
}

constexpr std::size_t TABLE_SIZE = static_cast<std::size_t>(NC + 1) * NB * TS;

/// Position of the running coordinate: tail (kind -1 / +1, with the uniform r) or panel b at
/// local t in [0, 1].
struct RunPos {
    int kind = 0, b = 0;
    double t = 0.0, r = 0.0;
};
inline RunPos run_pos(double x, double r) {
    RunPos P;
    P.r = r;
    if (x <= -ZCLIP) {
        P.kind = -1;
    } else if (x >= ZCLIP) {
        P.kind = 1;
    } else {
        const double p = (x + ZCLIP) / DS;
        P.b = std::min(static_cast<int>(p), NT - 1);
        P.t = p - P.b;
    }
    return P;
}

/// Value of table column a at P, and (if ds) its derivative in the running score (0 in tails).
/// Quintic Hermite interpolation from H, g = dH/ds and g' at the panel ends (cubic if
/// ATOMVINE_HT_QUINTIC is 0).
inline double col_eval(const double* T, int a, const RunPos& P, double tail, double* ds = nullptr) {
    if (P.kind < 0) {
        if (ds) *ds = 0.0;
        return T[tix(a, 0)] * P.r / tail;
    }
    if (P.kind > 0) {
        if (ds) *ds = 0.0;
        return 1.0 - (1.0 - T[tix(a, NT)]) * (1.0 - P.r) / tail;
    }
    const double* p0 = T + tix(a, P.b);
    const double H0 = p0[0], m0 = p0[1] * DS, H1 = p0[TS], m1 = p0[TS + 1] * DS;
    const double t = P.t, t2 = t * t, t3 = t2 * t;
#if HT_QUINTIC_ON
    const double a0 = p0[2] * DS * DS, a1 = p0[TS + 2] * DS * DS;
    const double t4 = t3 * t, t5 = t4 * t;
    if (ds)
        *ds = ((-30.0 * t2 + 60.0 * t3 - 30.0 * t4) * (H0 - H1) +
               (1.0 - 18.0 * t2 + 32.0 * t3 - 15.0 * t4) * m0 + (t - 4.5 * t2 + 6.0 * t3 - 2.5 * t4) * a0 +
               (1.5 * t2 - 4.0 * t3 + 2.5 * t4) * a1 + (-12.0 * t2 + 28.0 * t3 - 15.0 * t4) * m1) /
              DS;
    return H0 + (-10.0 * t3 + 15.0 * t4 - 6.0 * t5) * (H0 - H1) + (t - 6.0 * t3 + 8.0 * t4 - 3.0 * t5) * m0 +
           (0.5 * t2 - 1.5 * t3 + 1.5 * t4 - 0.5 * t5) * a0 + (0.5 * t3 - t4 + 0.5 * t5) * a1 +
           (-4.0 * t3 + 7.0 * t4 - 3.0 * t5) * m1;
#else
    if (ds)
        *ds =
            ((6.0 * t2 - 6.0 * t) * (H0 - H1) + (3.0 * t2 - 4.0 * t + 1.0) * m0 + (3.0 * t2 - 2.0 * t) * m1) /
            DS;
    return (2.0 * t3 - 3.0 * t2 + 1.0) * H0 + (t3 - 2.0 * t2 + t) * m0 + (-2.0 * t3 + 3.0 * t2) * H1 +
           (t3 - t2) * m1;
#endif
}

/// CO-point Lagrange stencil in the conditioning score.
struct Stencil {
    int a0 = 0;
    double w[CO]{};
    double dw[CO]{};  // d w / d p
};
struct InvDen {  // 1 / prod_{j != k} (k - j)
    double v[CO]{};
    constexpr InvDen() {
        for (int k = 0; k < CO; ++k) {
            double d = 1.0;
            for (int j = 0; j < CO; ++j)
                if (j != k) d *= k - j;
            v[k] = 1.0 / d;
        }
    }
};
constexpr InvDen INV_DEN{};
inline Stencil stencil(double zc) {
    Stencil S;
    const double p = cmap().pos(zc);
    S.a0 = std::clamp(static_cast<int>(std::floor(p)) - (CO / 2 - 1), 0, NC + 1 - CO);
    const double t = p - S.a0;
    double pre[CO + 1], suf[CO + 1], dpre[CO + 1], dsuf[CO + 1];
    pre[0] = suf[CO] = 1.0;
    dpre[0] = dsuf[CO] = 0.0;
    for (int k = 0; k < CO; ++k) {
        pre[k + 1] = pre[k] * (t - k);
        dpre[k + 1] = dpre[k] * (t - k) + pre[k];
    }
    for (int k = CO - 1; k >= 0; --k) {
        suf[k] = suf[k + 1] * (t - k);
        dsuf[k] = dsuf[k + 1] * (t - k) + suf[k + 1];
    }
    for (int k = 0; k < CO; ++k) {
        S.w[k] = pre[k] * suf[k + 1] * INV_DEN.v[k];
        S.dw[k] = (dpre[k] * suf[k + 1] + pre[k] * dsuf[k + 1]) * INV_DEN.v[k];
    }
    return S;
}

inline double stencil_eval(const double* T, const Stencil& S, const RunPos& P, double tail,
                           double* ds = nullptr) {
    double h = 0.0, d = 0.0;
    for (int k = 0; k < CO; ++k) {
        double dk;
        h += S.w[k] * col_eval(T, S.a0 + k, P, tail, ds ? &dk : nullptr);
        if (ds) d += S.w[k] * dk;
    }
    if (ds) *ds = d;
    return h;
}

inline double stencil_node(const double* T, const Stencil& S, int b) {
    double h = 0.0;
    for (int k = 0; k < CO; ++k) h += S.w[k] * T[tix(S.a0 + k, b)];
    return h;
}

}  // namespace

// ---- tables ------------------------------------------------------------------------------

namespace {
std::mutex& install_mutex() {
    static std::mutex m;
    return m;
}
}  // namespace

const PairCopula::Tables& PairCopula::install_tables(std::shared_ptr<Tables> T) const {
    // If another thread installed tables for this copula first, keep theirs (identical).
    std::lock_guard<std::mutex> lock(install_mutex());
    if (const Tables* t = tables_ptr_.load(std::memory_order_acquire)) return *t;
    tables_ = std::move(T);
    tables_ptr_.store(tables_.get(), std::memory_order_release);
    return *tables_;
}

const PairCopula::Tables& PairCopula::tables() const {
    if (const Tables* t = tables_ptr_.load(std::memory_order_acquire)) return *t;
    // Build without holding a lock, so different copulas build their tables in parallel.
    auto T = std::make_shared<Tables>();
    std::vector<double> eta(NR), deta(NB);
    for (int dir = 1; dir <= 2; ++dir) {
        auto& out = dir == 1 ? T->h1 : T->h2;
        out.resize(TABLE_SIZE);
        const DirCoef C = make_coef(theta_, dir);
        for (int a = 0; a <= NC; ++a) build_row(C, a, &out[tix(a, 0)], eta.data(), deta.data());
    }
    return install_tables(std::move(T));
}

void PairCopula::prepare_many(const PairCopula* const* cops, std::size_t n, int num_threads) {
    // Copulas that still need tables; their coefficients for both directions.
    std::vector<const PairCopula*> todo;
    for (std::size_t i = 0; i < n; ++i)
        if (!cops[i]->indep_ && !cops[i]->tables_ptr_.load(std::memory_order_acquire))
            todo.push_back(cops[i]);
    if (todo.empty()) return;
    Grid::get();
    std::vector<std::shared_ptr<Tables>> T(todo.size());
    std::vector<DirCoef> C(2 * todo.size());
    for (std::size_t i = 0; i < todo.size(); ++i) {
        T[i] = std::make_shared<Tables>();
        T[i]->h1.resize(TABLE_SIZE);
        T[i]->h2.resize(TABLE_SIZE);
        C[2 * i] = make_coef(todo[i]->theta_, 1);
        C[2 * i + 1] = make_coef(todo[i]->theta_, 2);
    }
    // Chunks of grid rows: each row of the atom grid is read once per chunk for all copulas.
    constexpr int CH = 8;
    const int nchunks = (NC + 1 + CH - 1) / CH;
    parallel_for(nchunks, num_threads, [&](int k) {
        std::vector<double> eta(NR), deta(NB);
        for (int a = k * CH; a < std::min(NC + 1, (k + 1) * CH); ++a)
            for (std::size_t i = 0; i < todo.size(); ++i) {
                build_row(C[2 * i], a, &T[i]->h1[tix(a, 0)], eta.data(), deta.data());
                build_row(C[2 * i + 1], a, &T[i]->h2[tix(a, 0)], eta.data(), deta.data());
            }
    });
    for (std::size_t i = 0; i < todo.size(); ++i) todo[i]->install_tables(std::move(T[i]));
}

void PairCopula::release_tables() const {
    tables_ptr_.store(nullptr, std::memory_order_release);
    cdf_ptr_.store(nullptr, std::memory_order_release);
    tables_.reset();
    cdf_.reset();
}

namespace {

// Table h-function with its derivatives in the conditioning score (dzc) and running uniform
// (dr). Derivatives here are for the unclamped interpolation value; callers clamp.
double table_eval_grad_raw(const std::vector<double>& Tv, double zc, double x, double r,
                           double* dh_dzc, double* dh_dr) {
    const double tail = Grid::get().tail;
    const double* T = Tv.data();
    const Stencil S = stencil(zc);
    const RunPos P = run_pos(x, r);
    const double h = stencil_eval(T, S, P, tail);
    if (dh_dr) {
        if (P.kind < 0) {
            *dh_dr = stencil_node(T, S, 0) / tail;
        } else if (P.kind > 0) {
            *dh_dr = (1.0 - stencil_node(T, S, NT)) / tail;
        } else {
            double ds = 0.0;
            stencil_eval(T, S, P, tail, &ds);
            *dh_dr = ds / norm_pdf(x);
        }
    }
    if (dh_dzc) {
        double dp = 0.0;
        for (int k = 0; k < CO; ++k)
            dp += S.dw[k] * col_eval(T, S.a0 + k, P, tail);
        *dh_dzc = dp * cmap().dposdz(zc);
    }
    return h;
}

}  // namespace

double table_eval(const std::vector<double>& T, double zc, double x, double r) {
    const double tail = Grid::get().tail;
    const double h = stencil_eval(T.data(), stencil(zc), run_pos(x, r), tail);
    return std::clamp(h, 1e-10, 1.0 - 1e-10);
}

double table_inverse(const std::vector<double>& Tv, double zc, double p) {
    const double tail = Grid::get().tail;
    const double* T = Tv.data();
    const Stencil S = stencil(zc);
    p = std::clamp(p, 0.0, 1.0);
    const double pL = stencil_node(T, S, 0), pR = stencil_node(T, S, NT);
    if (p <= pL) return pL > 0.0 ? std::clamp(tail * p / pL, 0.0, tail) : 0.0;
    if (p >= pR) return pR < 1.0 ? std::clamp(1.0 - tail * (1.0 - p) / (1.0 - pR), 1.0 - tail, 1.0) : 1.0;
    // Bracket the node interval, then safeguarded Newton on the panel's cubic.
    int lo = 0, hi = NT;  // value(lo) < p <= value(hi)
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        (stencil_node(T, S, mid) < p ? lo : hi) = mid;
    }
    RunPos P;
    P.b = lo;
    double tl = 0.0, th = 1.0;
    const double fl = stencil_node(T, S, lo), fh = stencil_node(T, S, hi);
    P.t = fh > fl ? std::clamp((p - fl) / (fh - fl), 0.0, 1.0) : 0.5;
    for (int it = 0; it < 60; ++it) {
        double d;
        const double f = stencil_eval(T, S, P, tail, &d) - p;
        if (f < 0.0)
            tl = P.t;
        else
            th = P.t;
        double tn = d > 0.0 ? P.t - f / (d * DS) : -1.0;
        if (!(tn > tl && tn < th)) tn = 0.5 * (tl + th);
        const double step = std::fabs(tn - P.t);
        P.t = tn;
        if (step < 1e-15 || th - tl < 1e-15) break;
    }
    return norm_cdf(-ZCLIP + (lo + P.t) * DS);
}

double PairCopula::hfunc1_z(double u, double v, double zu, double zv) const {
    if (indep_) return std::clamp(v, 0.0, 1.0);
    return table_eval(tables().h1, zu, zv, v);
}
double PairCopula::hfunc2_z(double u, double v, double zu, double zv) const {
    if (indep_) return std::clamp(u, 0.0, 1.0);
    return table_eval(tables().h2, zv, zu, u);
}
double PairCopula::hfunc1_z_grad(double u, double v, double zu, double zv, double* du,
                                 double* dv) const {
    if (indep_) {
        if (du) *du = 0.0;
        if (dv) *dv = 1.0;
        return std::clamp(v, 0.0, 1.0);
    }
    double dzc = 0.0, dr = 0.0;
    const double h = table_eval_grad_raw(tables().h1, zu, zv, v, &dzc, &dr);
    const double hc = std::clamp(h, 1e-10, 1.0 - 1e-10);
    if (hc != h) {
        if (du) *du = 0.0;
        if (dv) *dv = 0.0;
        return hc;
    }
    const double dzdu = (zu > -ZCLIP && zu < ZCLIP) ? 1.0 / norm_pdf(zu) : 0.0;
    if (du) *du = dzc * dzdu;
    if (dv) *dv = dr;
    return hc;
}
double PairCopula::hfunc2_z_grad(double u, double v, double zu, double zv, double* du,
                                 double* dv) const {
    if (indep_) {
        if (du) *du = 1.0;
        if (dv) *dv = 0.0;
        return std::clamp(u, 0.0, 1.0);
    }
    double dzc = 0.0, dr = 0.0;
    const double h = table_eval_grad_raw(tables().h2, zv, zu, u, &dzc, &dr);
    const double hc = std::clamp(h, 1e-10, 1.0 - 1e-10);
    if (hc != h) {
        if (du) *du = 0.0;
        if (dv) *dv = 0.0;
        return hc;
    }
    const double dzdv = (zv > -ZCLIP && zv < ZCLIP) ? 1.0 / norm_pdf(zv) : 0.0;
    if (du) *du = dr;
    if (dv) *dv = dzc * dzdv;
    return hc;
}
double PairCopula::hfunc1(double u, double v) const {
    if (indep_) return std::clamp(v, 0.0, 1.0);
    return table_eval(tables().h1, norm_quantile(u), norm_quantile(v), v);
}
double PairCopula::hfunc2(double u, double v) const {
    if (indep_) return std::clamp(u, 0.0, 1.0);
    return table_eval(tables().h2, norm_quantile(v), norm_quantile(u), u);
}
double PairCopula::hinv1(double u, double p) const {
    if (indep_) return std::clamp(p, 0.0, 1.0);
    return table_inverse(tables().h1, norm_quantile(u), p);
}
double PairCopula::hinv2(double p, double v) const {
    if (indep_) return std::clamp(p, 0.0, 1.0);
    return table_inverse(tables().h2, norm_quantile(v), p);
}

// ---- distribution function ---------------------------------------------------------------
//
// C(u, v) = int_0^u h(v | r) dr. Tabulated as C_ab = int_{-inf}^{z_a} h(s_b | r) phi(r) dr with
// its derivative in s, integrated across conditioning nodes with the 4-point rule that matches
// the Lagrange interpolation; evaluated by cubic Hermite interpolation in s and then in z_u
// (where dC/dz = h(v | z) phi(z) is known from the h-table column).

const PairCopula::CdfTable& PairCopula::cdf_table() const {
    if (const CdfTable* t = cdf_ptr_.load(std::memory_order_acquire)) return *t;
    const double* T = tables().h1.data();
    const double tail = Grid::get().tail;
    auto C = std::make_shared<CdfTable>();
    C->c.assign(static_cast<std::size_t>(NC + 1) * NB * TS, 0.0);
    std::vector<double> phi(NC + 1);
    // Integrate in the grid position p: dr = (dz / dp) dp.
    for (int a = 0; a <= NC; ++a) phi[a] = norm_pdf(cmap().node(a)) * cmap().dzdp(a);
    for (int b = 0; b < NB; ++b)
        for (int m = 0; m < TS; ++m) {
            auto F = [&](int a) { return T[tix(a, b) + m] * phi[a]; };
            double acc = T[tix(0, b) + m] * tail;
            C->c[tix(0, b) + m] = acc;
            for (int a = 0; a < NC; ++a) {
                double inc;
                if (a == 0)
                    inc = 9.0 * F(0) + 19.0 * F(1) - 5.0 * F(2) + F(3);
                else if (a == NC - 1)
                    inc = F(NC - 3) - 5.0 * F(NC - 2) + 19.0 * F(NC - 1) + 9.0 * F(NC);
                else
                    inc = -F(a - 1) + 13.0 * F(a) + 13.0 * F(a + 1) - F(a + 2);
                acc += inc / 24.0;
                C->c[tix(a + 1, b) + m] = acc;
            }
        }
    std::lock_guard<std::mutex> lock(install_mutex());
    if (const CdfTable* t = cdf_ptr_.load(std::memory_order_acquire)) return *t;
    cdf_ = std::move(C);
    cdf_ptr_.store(cdf_.get(), std::memory_order_release);
    return *cdf_;
}

double PairCopula::cdf(double u, double v) const {
    u = std::clamp(u, 0.0, 1.0);
    v = std::clamp(v, 0.0, 1.0);
    if (indep_) return u * v;
    const double tail = Grid::get().tail;
    const double* T = tables().h1.data();
    const double* C = cdf_table().c.data();
    const RunPos P = run_pos(norm_quantile(v), v);
    // C(z_a, v) at conditioning node a: cubic Hermite in s, linear in v in the tails.
    auto cnode = [&](int a) {
        if (P.kind < 0) return C[tix(a, 0)] * v / tail;
        const double Fa = norm_cdf(cmap().node(a));  // C(z_a, 1)
        if (P.kind > 0) return Fa - (Fa - C[tix(a, NT)]) * (1.0 - v) / tail;
        return col_eval(C, a, P, tail);
    };
    const double zu = norm_quantile(u);
    double out;
    if (zu <= -ZCLIP) {
        out = col_eval(T, 0, P, tail) * u;
    } else if (zu >= ZCLIP) {
        out = cnode(NC) + col_eval(T, NC, P, tail) * (u - (1.0 - tail));
    } else {
        const double p = cmap().pos(zu);
        const int a = std::min(static_cast<int>(p), NC - 1);
        const double t = p - a, t2 = t * t, t3 = t2 * t;
        const double c0 = cnode(a), c1 = cnode(a + 1);
        // dC/dp = h(v | z) phi(z) dz/dp at the nodes; cubic Hermite in p.
        const double d0 = col_eval(T, a, P, tail) * norm_pdf(cmap().node(a)) * cmap().dzdp(a);
        const double d1 = col_eval(T, a + 1, P, tail) * norm_pdf(cmap().node(a + 1)) * cmap().dzdp(a + 1);
        out = (2.0 * t3 - 3.0 * t2 + 1.0) * c0 + (t3 - 2.0 * t2 + t) * d0 + (-2.0 * t3 + 3.0 * t2) * c1 +
              (t3 - t2) * d1;
    }
    return std::clamp(out, 0.0, std::min(u, 1.0));
}

std::vector<double> PairCopula::density_grid() const {
    std::vector<double> z(MH), uu(MH), out(static_cast<std::size_t>(MH) * MH);
    for (int a = 0; a < MH; ++a) {
        uu[a] = (a + 0.5) / MH;
        z[a] = norm_quantile(uu[a]);
    }
    for (int a = 0; a < MH; ++a)
        for (int b = 0; b < MH; ++b)
            out[static_cast<std::size_t>(a) * MH + b] = std::exp(logpdf_z(uu[a], uu[b], z[a], z[b]));
    return out;
}

// ---- exact path and gradients ------------------------------------------------------------
//
// Adaptive Gauss-Kronrod (7-15) in the running score on [-ZCLIP, x] and [x, ZCLIP] (one shared
// panel list, so numerator and normaliser use the same nodes), refined until the summed
// Kronrod-Gauss differences (a pessimistic bound on the Kronrod error, which is typically
// smaller by orders of magnitude) fall below 1e-10 of the total mass; the tails beyond the clip
// are closed form. With g = exp(eta) phi and f_p the features, A(theta) cancels in the ratio:
//   dh/dtheta_p = [int^x g f_p - h int g f_p] / N,
//   dh/dc       = [int^x g d_c eta - h int g d_c eta] / N   (c the conditioning uniform),
//   dh/dr       = exp(eta(z_c, clamp(x))) / N               (r the running uniform).
// The gradients differentiate the quadrature rule at its final nodes.

namespace {

// Gauss-Kronrod 7-15 on [-1, 1]: Kronrod nodes +-XGK[0..6] and 0; Gauss nodes are the odd ones.
constexpr double XGK[8] = {0.991455371120812639206854697526329, 0.949107912342758524526189684047851,
                           0.864864423359769072789712788640926, 0.741531185599394439863864773280788,
                           0.586087235467691130294144845693013, 0.405845151377397166906606412076961,
                           0.207784955007898467600689403773245, 0.0};
constexpr double WGK[8] = {0.022935322010529224963732008058970, 0.063092092629978553290700663189204,
                           0.104790010322250183839876322541518, 0.140653259715525918745189590510238,
                           0.169004726639267902826583426598550, 0.190350578064785409913256402421014,
                           0.204432940075298892414161999234649, 0.209482141084727828012999174891714};
constexpr double WG7[8] = {
    0.0, 0.129484966168869693270611432679082, 0.0, 0.279705391489276667901467771423780,
    0.0, 0.381830050505118944950369775488975, 0.0, 0.417959183673469387755102040816327};
constexpr int NK = 15, MAX_PANELS = 256;
constexpr double PANEL0 = 0.875;  // initial panel width in the running score

inline double kx(int i) { return i < 7 ? -XGK[i] : (i == 7 ? 0.0 : XGK[14 - i]); }
inline double kw(int i) { return WGK[i < 8 ? i : 14 - i]; }
inline double gw(int i) { return WG7[i < 8 ? i : 14 - i]; }

struct Panel {
    double a, b, val, err;
    bool num;  // inside [-ZCLIP, x]
    double eta[NK];
};

}  // namespace

double PairCopula::hfunc_exact(int which, double u, double v, double* dth, double* du, double* dv) const {
    const Model& M = Model::get();
    const int P0 = M.P0, PF = M.PF;
    const double tail = norm_cdf(-ZCLIP);
    const double c = which == 1 ? u : v, r = which == 1 ? v : u;
    const double zc = norm_quantile(c), x = norm_quantile(r), xc = std::clamp(x, -ZCLIP, ZCLIP);
    double hc[NH], dhc[NH];
    hermite(zc, hc);
    hermite_d(zc, hc, dhc);
    const double dzdc = (zc > -ZCLIP && zc < ZCLIP) ? 1.0 / norm_pdf(zc) : 0.0;
    // Hermite part of eta as a polynomial in He(s), and of d eta / dc.
    double coef[NH] = {}, dcoef[NH] = {};
    for (int p = 0; p < P0; ++p) {
        const int jc = which == 1 ? M.ij[p] : M.ik[p], js = which == 1 ? M.ik[p] : M.ij[p];
        coef[js] += theta_[p] * hc[jc];
        dcoef[js] += theta_[p] * dhc[jc] * dzdc;
    }
    const double* beta = theta_.data() + P0;

    // eta at running score s (end = -1 / +1: the clip ends, where the running uniform is the
    // clamp value itself); optionally the features and d eta / dc.
    auto node = [&](double s, int end, double* feat, double* deta) {
        double hs[NH], f8[NATOM], du8[NATOM], dv8[NATOM];
        hermite(s, hs);
        double e = 0.0, de = 0.0;
        for (int k = 0; k < NH; ++k) e += coef[k] * hs[k];
        const double us = end < 0 ? tail : (end > 0 ? 1.0 - tail : norm_cdf(s));
        const double un = which == 1 ? c : us, vn = which == 1 ? us : c;
        if (!deta) {
            atom_values(un, vn, f8);
        } else {
            detail::atom_values_grad(un, vn, f8, du8, dv8);
            for (int k = 0; k < NH; ++k) de += dcoef[k] * hs[k];
        }
        for (int q = 0; q < NATOM; ++q) {
            const double fs = (f8[q] - M.amu[q]) / M.asd[q];
            e += beta[q] * fs;
            if (deta) de += beta[q] * (which == 1 ? du8[q] : dv8[q]) / M.asd[q];
            if (feat) feat[P0 + q] = fs;
        }
        if (feat)
            for (int p = 0; p < P0; ++p)
                feat[p] = which == 1 ? hc[M.ij[p]] * hs[M.ik[p]] : hs[M.ij[p]] * hc[M.ik[p]];
        if (deta) *deta = de;
        return e;
    };

    // Closed-form pieces: masses beyond the clip in the running-uniform measure.
    const double etaL = node(-ZCLIP, -1, nullptr, nullptr), etaR = node(ZCLIP, 1, nullptr, nullptr);
    const double wL_den = tail, wL_num = x <= -ZCLIP ? r : tail;
    const double wR_den = tail, wR_num = x >= ZCLIP ? r - (1.0 - tail) : 0.0;
    double ref = std::max(etaL, etaR);

    static thread_local std::vector<Panel> panels;
    panels.clear();
    auto eval_panel = [&](Panel& P) {
        const double mid = 0.5 * (P.a + P.b), half = 0.5 * (P.b - P.a);
        for (int i = 0; i < NK; ++i) P.eta[i] = node(mid + half * kx(i), 0, nullptr, nullptr);
    };
    auto sum_panel = [&](Panel& P) {
        const double mid = 0.5 * (P.a + P.b), half = 0.5 * (P.b - P.a);
        double K = 0.0, G = 0.0;
        for (int i = 0; i < NK; ++i) {
            const double s = mid + half * kx(i);
            const double g = std::exp(P.eta[i] - ref) * norm_pdf(s);
            K += kw(i) * g;
            G += gw(i) * g;
        }
        P.val = K * half;
        P.err = std::fabs(K - G) * half;
    };
    for (int side = 0; side < 2; ++side) {
        const double a = side == 0 ? -ZCLIP : xc, b = side == 0 ? xc : ZCLIP;
        if (!(b > a)) continue;
        const int np = std::max(1, static_cast<int>(std::ceil((b - a) / PANEL0)));
        for (int k = 0; k < np; ++k) {
            Panel P;
            P.a = a + (b - a) * k / np;
            P.b = a + (b - a) * (k + 1) / np;
            P.num = side == 0;
            eval_panel(P);
            for (double e : P.eta) ref = std::max(ref, e);
            panels.push_back(P);
        }
    }
    for (auto& P : panels) sum_panel(P);
    const double gL = std::exp(etaL - ref), gR = std::exp(etaR - ref);
    for (;;) {
        double tot = gL * wL_den + gR * wR_den, err = 0.0;
        std::size_t worst = 0;
        for (std::size_t i = 0; i < panels.size(); ++i) {
            tot += panels[i].val;
            err += panels[i].err;
            if (panels[i].err > panels[worst].err) worst = i;
        }
        if (err <= 1e-10 * tot || static_cast<int>(panels.size()) >= MAX_PANELS) break;
        Panel L = panels[worst], R = panels[worst];
        L.b = R.a = 0.5 * (L.a + L.b);
        eval_panel(L);
        eval_panel(R);
        sum_panel(L);
        sum_panel(R);
        panels[worst] = L;
        panels.push_back(R);
    }
    double N = gL * wL_den + gR * wR_den, Num = gL * wL_num + gR * wR_num;
    for (const auto& P : panels) {
        N += P.val;
        if (P.num) Num += P.val;
    }
    const double h = Num / N;
    if (!dth && !du && !dv) return h;

    // Gradients: integrate features and d_c eta with the final rule.
    std::vector<double> fa(PF, 0.0), fb(PF, 0.0), feat(PF);
    double ca = 0.0, cb = 0.0;
    auto accumulate = [&](double s, int end, double wnum, double wden, double scale_phi) {
        double de;
        const double e = node(s, end, dth ? feat.data() : nullptr, &de);
        const double g = std::exp(e - ref) * scale_phi;
        ca += wnum * g * de;
        cb += wden * g * de;
        if (dth)
            for (int p = 0; p < PF; ++p) {
                fa[p] += wnum * g * feat[p];
                fb[p] += wden * g * feat[p];
            }
    };
    accumulate(-ZCLIP, -1, wL_num, wL_den, 1.0);
    accumulate(ZCLIP, 1, wR_num, wR_den, 1.0);
    for (const auto& P : panels) {
        const double mid = 0.5 * (P.a + P.b), half = 0.5 * (P.b - P.a);
        for (int i = 0; i < NK; ++i) {
            const double s = mid + half * kx(i), w = kw(i) * half;
            accumulate(s, 0, P.num ? w : 0.0, w, norm_pdf(s));
        }
    }
    if (dth)
        for (int p = 0; p < PF; ++p) dth[p] = (fa[p] - h * fb[p]) / N;
    const double dc = (ca - h * cb) / N;
    const int endx = x <= -ZCLIP ? -1 : (x >= ZCLIP ? 1 : 0);
    const double dr = std::exp(node(xc, endx, nullptr, nullptr) - ref) / N;
    if (du) *du = which == 1 ? dc : dr;
    if (dv) *dv = which == 1 ? dr : dc;
    return h;
}

double PairCopula::hfunc1_exact(double u, double v, double* dth, double* du, double* dv) const {
    return hfunc_exact(1, u, v, dth, du, dv);
}
double PairCopula::hfunc2_exact(double u, double v, double* dth, double* du, double* dv) const {
    return hfunc_exact(2, u, v, dth, du, dv);
}

namespace {
// Normalised quadrature weights e_i of exp(theta . Phi_i) on the model grid; returns A(theta).
double partition_weights(const std::vector<double>& theta, std::vector<double>& e) {
    const Model& M = Model::get();
    const int PF = M.PF, NG = M.NG;
    if (static_cast<int>(theta.size()) != PF)
        throw std::invalid_argument("ATOMS8 pair copula needs 52 parameters");
    e.resize(NG);
    double mx = -1e300;
    for (int i = 0; i < NG; ++i) {
        double acc = 0.0;
        for (int p = 0; p < PF; ++p) acc += M.PhiD[static_cast<std::size_t>(i) * PF + p] * theta[p];
        e[i] = acc;
        mx = std::max(mx, acc);
    }
    double Z = 0.0;
    for (int i = 0; i < NG; ++i) {
        e[i] = M.W[i] * std::exp(e[i] - mx);
        Z += e[i];
    }
    for (int i = 0; i < NG; ++i) e[i] /= Z;
    return std::log(Z) + mx;
}
}  // namespace

double PairCopula::log_partition(const std::vector<double>& theta) {
    std::vector<double> e;
    return partition_weights(theta, e);
}

std::vector<double> PairCopula::log_normalizer_grad() const {
    const Model& M = Model::get();
    const int PF = M.PF, NG = M.NG;
    std::vector<double> e, mu(PF, 0.0);
    partition_weights(theta_, e);
    for (int i = 0; i < NG; ++i)
        for (int p = 0; p < PF; ++p) mu[p] += e[i] * M.PhiD[static_cast<std::size_t>(i) * PF + p];
    return mu;
}

std::vector<double> PairCopula::log_normalizer_hessian() const {
    const Model& M = Model::get();
    const int PF = M.PF, NG = M.NG;
    std::vector<double> e, mu(PF, 0.0), H(static_cast<std::size_t>(PF) * PF, 0.0);
    partition_weights(theta_, e);
    for (int i = 0; i < NG; ++i) {
        const double ei = e[i];
        const double* row = &M.PhiD[static_cast<std::size_t>(i) * PF];
        for (int p = 0; p < PF; ++p) {
            const double eip = ei * row[p];
            mu[p] += eip;
            double* Hrow = &H[static_cast<std::size_t>(p) * PF];
            for (int q = 0; q < PF; ++q) Hrow[q] += eip * row[q];
        }
    }
    for (int p = 0; p < PF; ++p)
        for (int q = 0; q < PF; ++q)
            H[static_cast<std::size_t>(p) * PF + q] -= mu[p] * mu[q];
    return H;
}

double PairCopula::logpdf_grad(double u, double v, const double* dA, double* dth, double* du,
                               double* dv) const {
    const Model& M = Model::get();
    const int P0 = M.P0;
    const double zu = norm_quantile(u), zv = norm_quantile(v);
    double hu[NH], hv[NH], dhu[NH], dhv[NH], f8[NATOM], du8[NATOM], dv8[NATOM];
    hermite(zu, hu);
    hermite(zv, hv);
    hermite_d(zu, hu, dhu);
    hermite_d(zv, hv, dhv);
    const double dzu = (zu > -ZCLIP && zu < ZCLIP) ? 1.0 / norm_pdf(zu) : 0.0;
    const double dzv = (zv > -ZCLIP && zv < ZCLIP) ? 1.0 / norm_pdf(zv) : 0.0;
    detail::atom_values_grad(u, v, f8, du8, dv8);
    double lp = -A_, gu = 0.0, gv = 0.0;
    for (int p = 0; p < P0; ++p) {
        const int j = M.ij[p], k = M.ik[p];
        const double f = hu[j] * hv[k];
        lp += theta_[p] * f;
        gu += theta_[p] * dhu[j] * hv[k];
        gv += theta_[p] * hu[j] * dhv[k];
        if (dth) dth[p] = f - dA[p];
    }
    gu *= dzu;
    gv *= dzv;
    for (int q = 0; q < NATOM; ++q) {
        const double b = theta_[P0 + q], fs = (f8[q] - M.amu[q]) / M.asd[q];
        lp += b * fs;
        gu += b * du8[q] / M.asd[q];
        gv += b * dv8[q] / M.asd[q];
        if (dth) dth[P0 + q] = fs - dA[P0 + q];
    }
    if (du) *du = gu;
    if (dv) *dv = gv;
    return lp;
}

}  // namespace atomvine
