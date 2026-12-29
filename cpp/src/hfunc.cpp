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
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "internal.hpp"
#include "table_kernels.hpp"

#define HT_QUINTIC_ON ATOMVINE_HT_QUINTIC

namespace atomvine {
namespace {

using detail::ATOM_SWAP;
using detail::REFL;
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
constexpr int GK = HT_GUIDE;   // levels of the h-inverse starting guide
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

// Tables are stored node-major, structure of arrays: running node b holds H at all NC + 1
// conditioning nodes, then g, then g'. Value m of entry (a, b) is at tix(a, b) + m * MS. The CO
// columns of a Lagrange stencil are then contiguous for each stored quantity, which is what the
// forward evaluation and the inverse's bisection read. Columns are padded to 64 bytes
// (HT_MS) so parallel row chunks do not share cache lines.
constexpr int MS = HT_MS;  // stride between H, g and g'
constexpr int NS = HT_NS;  // stride between running nodes
inline std::size_t tix(int a, int b) {
    return static_cast<std::size_t>(b) * NS + static_cast<std::size_t>(a);
}

/// Base atom grid row: only the unreflected families q=0 (Clayton(2)) and q=4 (Gumbel(2)).
/// The other six atoms are their reflections; storing just these two rows per conditioning
/// node cuts the persistent Grid from 31.7 MB to 8.0 MB (see fill_atom_rows).
void base_atom_grid_row(double u, const double* v, int n, const double* amu, const double* asd,
                        double* out_vals, int stride_vals, double* out_dv, const double* phi,
                        int stride_dv) {
    const double lo = norm_cdf(-ZCLIP), hi = 1.0 - lo;
    const double sl = 1e-15;
    const double uu = std::clamp(u, lo, hi);
    const double lu = std::log(uu), iuu2 = 1.0 / (uu * uu);
    const double xu = -lu;
    const double l3 = std::log(3.0);
    const double inv0 = 1.0 / asd[0], inv4 = 1.0 / asd[4];
    for (int i = 0; i < n; ++i) {
        const double vraw = v[i];
        const double vv = std::clamp(vraw, lo, hi);
        const double S = iuu2 + 1.0 / (vv * vv) - 1.0;
        const double y = -std::log(vv);
        const double A2 = xu * xu + y * y, A = std::sqrt(A2);
        if (out_vals) {
            const double f0 = l3 - 3.0 * (lu + std::log(vv)) - 2.5 * std::log(S);
            const double f4 =
                -A + xu + y - 1.5 * std::log(A2) + std::log(xu) + std::log(y) + std::log(A + 1.0);
            out_vals[0 * stride_vals + i] = (f0 - amu[0]) * inv0;
            out_vals[1 * stride_vals + i] = (f4 - amu[4]) * inv4;
        }
        if (out_dv) {
            const bool inside = vraw >= lo - sl && vraw <= hi + sl;
            double d0 = 0.0, d4 = 0.0;
            if (inside) {
                const double fv0 = -3.0 / vv + 5.0 / (vv * vv * vv * S);
                const double fy =
                    -y / A + 1.0 - 3.0 * y / A2 + 1.0 / y + y / (A * (A + 1.0));
                const double fv4 = -fy / vv;
                d0 = fv0 * phi[i] * inv0;
                d4 = fv4 * phi[i] * inv4;
            }
            out_dv[0 * stride_dv + i] = d0;
            out_dv[1 * stride_dv + i] = d4;
        }
    }
}

/// Constants of the table grid, shared by all copulas (built on first use).
struct Grid {
    // Atoms are reflections of two base families (Clayton(2), Gumbel(2)) across the symmetric
    // conditioning/running grids: storing 2 families instead of all 8 saves 74.7% of Grid.
    // Non-uniform conditioning grids (HT_CRATIO > 1) keep the full 8-atom layout.
    static constexpr bool REFLECT = !(HT_CRATIO > 1.0);
    static constexpr int NFAM = REFLECT ? 2 : NATOM;

    double tail = 0.0;           // Phi(-ZCLIP) = 1 - Phi(ZCLIP)
    double eL = 0.0, eR = 0.0;   // exp(-log phi(-ZCLIP)), exp(-log phi(ZCLIP))
    std::vector<double> Hr;      // NH x NR Hermite features at the running points
    std::vector<double> lphi;    // NR log phi(s)
    std::vector<double> wq;      // NQT Gauss-Legendre weights times the panel width
    std::vector<double> s;       // NR running nodes (including Gauss-Legendre points)
    std::vector<double> sB;      // NB running nodes
    double HePoly[NH][NH] = {};  // monomial coefficients of He_j(s), HePoly[j][k] * s^k
    std::vector<double> HdB;     // NH x NB d/ds of the Hermite features at the nodes (inner limit)
    std::vector<double> dlphiB;  // NB d log phi / ds = -s at the nodes
    std::vector<double> Hc;      // (NC + 1) x NH Hermite features at the conditioning nodes
    // (NC + 1) x NFAM x NR standardised atoms at (u = z_a, v = s); when REFLECT holds only
    // families 0 (Clayton, q=0) and 1 (Gumbel, q=4) are stored.
    AlignedVector<double, 64> At;
    // (NC + 1) x NFAM x NB their d/ds at the nodes (inner limit).
    AlignedVector<double, 64> AtdB;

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
        G.s = s;
        G.HePoly[0][0] = 1.0;
        G.HePoly[1][1] = 1.0;
        for (int j = 1; j < DEG; ++j) {
            const double inv = 1.0 / std::sqrt(static_cast<double>(j + 1));
            const double rk = std::sqrt(static_cast<double>(j));
            for (int k = 0; k <= j + 1; ++k) {
                double v = 0.0;
                if (k >= 1) v += G.HePoly[j][k - 1] * inv;
                if (k <= j - 1) v -= rk * G.HePoly[j - 1][k] * inv;
                G.HePoly[j + 1][k] = v;
            }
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
        G.eL = std::exp(-G.lphi[0]);
        G.eR = std::exp(-G.lphi[NT]);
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
        std::vector<double> phiB(NB);
        for (int b = 0; b < NB; ++b) phiB[b] = norm_pdf(G.sB[b]);
        if constexpr (Grid::REFLECT) {
            G.At.resize(static_cast<std::size_t>(NC + 1) * NFAM * NR);
            G.AtdB.resize(static_cast<std::size_t>(NC + 1) * NFAM * NB);
            parallel_for(NC + 1, 0, [&](int a) {
                const double z = cmap().node(a), u = norm_cdf(z);
                hermite(z, &G.Hc[static_cast<std::size_t>(a) * NH]);
                const std::size_t off = static_cast<std::size_t>(a) * NFAM;
                base_atom_grid_row(u, us.data(), NR, M.amu, M.asd, &G.At[off * NR], NR,
                                   nullptr, nullptr, 0);
                base_atom_grid_row(u, us.data(), NB, M.amu, M.asd, nullptr, 0,
                                   &G.AtdB[off * NB], phiB.data(), NB);
            });
        } else {
            G.At.resize(static_cast<std::size_t>(NC + 1) * NATOM * NR);
            G.AtdB.resize(static_cast<std::size_t>(NC + 1) * NATOM * NB);
            const Kernels& K = kernels();
            std::vector<double> side(static_cast<std::size_t>(8) * NR);
            K.atom_grid_prepare(us.data(), NR, side.data());
            parallel_for(NC + 1, 0, [&](int a) {
                const double z = cmap().node(a), u = norm_cdf(z);
                hermite(z, &G.Hc[static_cast<std::size_t>(a) * NH]);
                K.atom_grid_row(u, us.data(), NR, side.data(), NR, M.amu, M.asd,
                                &G.At[static_cast<std::size_t>(a) * NATOM * NR], NR, nullptr,
                                nullptr, 0);
                K.atom_grid_row(u, us.data(), NB, side.data(), NR, M.amu, M.asd, nullptr, 0,
                                &G.AtdB[static_cast<std::size_t>(a) * NATOM * NB], phiB.data(),
                                NB);
            });
        }
        return G;
    }
};

/// Running-index reflection for the symmetric running grid: nodes b -> NT-b, panel GL points
/// (j, b) -> (NQT-1-j, NT-1-b), because q_{NQT-1-j} = 1 - q_j and the grid is antisymmetric.
inline int refl_run_index(int f) {
    if (f <= NT) return NT - f;
    const int k = f - NB, b = k % NT, j = k / NT;
    return NB + (NQT - 1 - j) * NT + (NT - 1 - b);
}

/// Provide the 8 atom row pointers (values and d/ds at the nodes) for conditioning node a.
/// With the compressed Grid, four reflected atoms are materialised into the caller's scratch
/// (vbuf: 4*NR doubles, dbuf: 4*NB doubles); the other four point directly into Grid.
void fill_atom_rows(const Grid& G, int a, double* vbuf, double* dbuf, const double** rows,
                    const double** drows) {
    if constexpr (!Grid::REFLECT) {
        for (int q = 0; q < NATOM; ++q) {
            rows[q] = &G.At[(static_cast<std::size_t>(a) * NATOM + q) * NR];
            drows[q] = &G.AtdB[(static_cast<std::size_t>(a) * NATOM + q) * NB];
        }
    } else {
        int slot = 0;
        for (int q = 0; q < NATOM; ++q) {
            const int rq = q % 4;
            const int ru = REFL[rq][0], rv = REFL[rq][1];
            const int as = ru ? NC - a : a;
            const int fam = q < 4 ? 0 : 1;
            const double* sv = &G.At[(static_cast<std::size_t>(as) * Grid::NFAM + fam) * NR];
            const double* sd = &G.AtdB[(static_cast<std::size_t>(as) * Grid::NFAM + fam) * NB];
            if (!rv) {
                rows[q] = sv;
                drows[q] = sd;
            } else {
                double* rvrow = vbuf + static_cast<std::size_t>(slot) * NR;
                double* rdrow = dbuf + static_cast<std::size_t>(slot) * NB;
                for (int f = 0; f < NR; ++f) rvrow[f] = sv[refl_run_index(f)];
                for (int b = 0; b < NB; ++b) rdrow[b] = -sd[NT - b];
                rows[q] = rvrow;
                drows[q] = rdrow;
                ++slot;
            }
        }
    }
}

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

struct RowPoly {
    double poly[NH] = {};
    double dphi[NH] = {};
};

void make_row_poly(const DirCoef& C, int a, RowPoly& R) {
    const Grid& G = Grid::get();
    const double* hc = &G.Hc[static_cast<std::size_t>(a) * NH];
    double coef[NH];
    for (int j = 0; j < NH; ++j) {
        double acc = 0.0;
        for (int k = 0; k < NH; ++k) acc += hc[k] * C.Th[k][j];
        coef[j] = acc;
    }
    for (int j = 0; j < NH; ++j) R.poly[j] = 0.0;
    for (int j = 0; j < NH; ++j) {
        const double cj = coef[j];
        for (int k = 0; k <= j; ++k) R.poly[k] += cj * G.HePoly[j][k];
    }
    R.poly[0] -= 0.5 * std::log(2.0 * detail::PI);
    R.poly[2] -= 0.5;
    for (int k = 0; k < NH; ++k) R.dphi[k] = 0.0;
    for (int k = 1; k < NH; ++k) R.dphi[k - 1] = k * R.poly[k];
}

/// Turn an eta (NR) and deta (NB) row into the unscaled stored triples; returns 1 / total
/// mass (so the scatter scales).
double finish_row(const double* eta, const double* deta, double* row) {
    const Grid& G = Grid::get();
    const Kernels& K = kernels();
    double pm[NT];
    K.panel_sums(eta + NB, NT, NQT, G.wq.data(), pm);
    double cum = eta[0] * G.eL * G.tail;
    double* rp = row;
    rp[0] = cum;
    rp[1] = eta[0];
    rp[2] = eta[0] * deta[0];
    rp += TS;
    for (int b = 1; b < NB; ++b) {
        cum += pm[b - 1];
        rp[0] = cum;
        rp[1] = eta[b];
        rp[2] = eta[b] * deta[b];
        rp += TS;
    }
    const double total = cum + eta[NT] * G.eR * G.tail;
    return 1.0 / total;
}

/// Inverse guide of a table: for each conditioning node a and level j = 0..GK, the running
/// position (in node units, fractional) where column a crosses p = j / GK.
void build_guide(const double* T, std::vector<float>& guide) {
    guide.resize(static_cast<std::size_t>(NC + 1) * (GK + 1));
    for (int a = 0; a <= NC; ++a) {
        float* g = &guide[static_cast<std::size_t>(a) * (GK + 1)];
        int b = 0;
        for (int j = 0; j <= GK; ++j) {
            const double p = static_cast<double>(j) / GK;
            while (b < NT && T[tix(a, b + 1)] < p) ++b;
            const double h0 = T[tix(a, b)], h1 = b < NT ? T[tix(a, b + 1)] : h0;
            double pos = b;
            if (b < NT && h1 > h0) pos += std::clamp((p - h0) / (h1 - h0), 0.0, 1.0);
            g[j] = static_cast<float>(pos);
        }
    }
}

void scatter_row(double* table, int a, const double* row, double inv) {
    double* dst = table + a;
    const double* src = row;
    for (int b = 0; b < NB; ++b) {
        dst[0] = src[0] * inv;
        dst[MS] = src[1] * inv;
        dst[2 * MS] = src[2] * inv;
        dst += NS;
        src += TS;
    }
}

constexpr std::size_t TABLE_SIZE = static_cast<std::size_t>(NB) * NS;

/// Build one table row (single direction).
void build_row_into(const DirCoef& C, int a, double* table, double* row, double* eta, double* deta) {
    const Grid& G = Grid::get();
    const Kernels& K = kernels();
    RowPoly P;
    make_row_poly(C, a, P);
    const double* all_rows[NATOM];
    const double* all_drows[NATOM];
    double vbuf[4 * NR], dbuf[4 * NB];
    fill_atom_rows(G, a, vbuf, dbuf, all_rows, all_drows);
    const double* rows[NATOM];
    const double* drows[NATOM];
    double beta[NATOM];
    int m = 0;
    for (int q = 0; q < NATOM; ++q) {
        if (C.beta[q] == 0.0) continue;
        rows[m] = all_rows[q];
        drows[m] = all_drows[q];
        beta[m++] = C.beta[q];
    }
    K.poly_atom(G.s.data(), NR, P.poly, m, rows, beta, eta);
    K.poly_atom(G.sB.data(), NB, P.dphi, m, drows, beta, deta);
    K.max_exp(eta, NR);
    const double inv = finish_row(eta, deta, row);
    scatter_row(table, a, row, inv);
}

/// Build both directions' row a together, sharing the s / atom grid loads.
void build_row_pair_into(const DirCoef& C1, const DirCoef& C2, int a, double* table1,
                         double* table2, double* row1, double* row2, double* eta1, double* eta2,
                         double* deta1, double* deta2) {
    const Grid& G = Grid::get();
    const Kernels& K = kernels();
    RowPoly P1, P2;
    make_row_poly(C1, a, P1);
    make_row_poly(C2, a, P2);
    const double* all_rows[NATOM];
    const double* all_drows[NATOM];
    double vbuf[4 * NR], dbuf[4 * NB];
    fill_atom_rows(G, a, vbuf, dbuf, all_rows, all_drows);
    const double* rows[NATOM];
    const double* drows[NATOM];
    double beta1[NATOM], beta2[NATOM];
    int m = 0;
    for (int q = 0; q < NATOM; ++q) {
        if (C1.beta[q] == 0.0 && C2.beta[q] == 0.0) continue;
        rows[m] = all_rows[q];
        drows[m] = all_drows[q];
        beta1[m] = C1.beta[q];
        beta2[m++] = C2.beta[q];
    }
    K.poly_atom2(G.s.data(), NR, P1.poly, P2.poly, m, rows, beta1, beta2, eta1, eta2);
    K.poly_atom2(G.sB.data(), NB, P1.dphi, P2.dphi, m, drows, beta1, beta2, deta1, deta2);
    K.max_exp(eta1, NR);
    K.max_exp(eta2, NR);
    const double inv1 = finish_row(eta1, deta1, row1);
    const double inv2 = finish_row(eta2, deta2, row2);
    scatter_row(table1, a, row1, inv1);
    scatter_row(table2, a, row2, inv2);
}

/// Coefficients of row a's linear combination in the fixed 18-row layout used by the batched
/// table builder: shared rows [lphi, He_0..He_8] followed by the 8 atom rows at this a.
inline void row_coefs18(const DirCoef& C, int a, double* c18) {
    const Grid& G = Grid::get();
    const double* hc = &G.Hc[static_cast<std::size_t>(a) * NH];
    c18[0] = 1.0;
    for (int j = 0; j < NH; ++j) {
        double acc = 0.0;
        for (int k = 0; k < NH; ++k) acc += hc[k] * C.Th[k][j];
        c18[1 + j] = acc;
    }
    for (int q = 0; q < NATOM; ++q) c18[1 + NH + q] = C.beta[q];
}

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
    const double H0 = p0[0], m0 = p0[MS] * DS, H1 = p0[NS], m1 = p0[NS + MS] * DS;
    const double t = P.t, t2 = t * t, t3 = t2 * t;
#if HT_QUINTIC_ON
    const double a0 = p0[2 * MS] * DS * DS, a1 = p0[NS + 2 * MS] * DS * DS;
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
    // The default uniform grid skips the (static-guarded) map.
    const double p =
        HT_CRATIO > 1.0 ? cmap().pos(zc) : (std::clamp(zc, -ZCLIP, ZCLIP) + ZCLIP) / (2.0 * ZCLIP / NC);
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

/// Stencil-weighted combination of the TS stored values at running node b: the values of the
/// column interpolated to the conditioning score. Every interpolant below is linear in the
/// table entries, so interpolating this one combined column equals combining the CO
/// interpolated columns.
inline void stencil_combine(const double* T, const Stencil& S, int b, double* out) {
    const double* q = T + tix(S.a0, b);
    double h = 0.0, g = 0.0, gp = 0.0;
    for (int k = 0; k < CO; ++k) {
        h += S.w[k] * q[k];
        g += S.w[k] * q[MS + k];
        gp += S.w[k] * q[2 * MS + k];
    }
    out[0] = h;
    out[1] = g;
    out[2] = gp;
}

inline double stencil_node(const double* T, const Stencil& S, int b) {
    const double* q = T + tix(S.a0, b);
    // Two partial sums: a single accumulator is a serial chain of CO dependent FMAs.
    double h0 = 0.0, h1 = 0.0;
    for (int k = 0; k < CO; k += 2) {
        h0 += S.w[k] * q[k];
        if (k + 1 < CO) h1 += S.w[k + 1] * q[k + 1];
    }
    return h0 + h1;
}

/// Monomial coefficients c[0..5] in the panel-local t of the interpolant through the combined
/// node values n0 = (H, g, g') at node b and n1 at node b + 1 (quintic Hermite, or cubic).
inline void panel_poly(const double* n0, const double* n1, double* c) {
    const double H0 = n0[0], m0 = n0[1] * DS, H1 = n1[0], m1 = n1[1] * DS, D = H0 - H1;
#if HT_QUINTIC_ON
    const double a0 = n0[2] * DS * DS, a1 = n1[2] * DS * DS;
    c[0] = H0;
    c[1] = m0;
    c[2] = 0.5 * a0;
    c[3] = -10.0 * D - 6.0 * m0 - 1.5 * a0 + 0.5 * a1 - 4.0 * m1;
    c[4] = 15.0 * D + 8.0 * m0 + 1.5 * a0 - a1 + 7.0 * m1;
    c[5] = -6.0 * D - 3.0 * m0 - 0.5 * a0 + 0.5 * a1 - 3.0 * m1;
#else
    c[0] = H0;
    c[1] = m0;
    c[2] = -3.0 * D - 2.0 * m0 - m1;
    c[3] = 2.0 * D + m0 + m1;
    c[4] = c[5] = 0.0;
#endif
}
inline double poly_eval(const double* c, double t, double* dt) {
    *dt = c[1] + t * (2.0 * c[2] + t * (3.0 * c[3] + t * (4.0 * c[4] + t * 5.0 * c[5])));
    return c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))));
}

inline double stencil_eval(const double* T, const Stencil& S, const RunPos& P, double tail,
                           double* ds = nullptr) {
    if (P.kind != 0) {
        double h = 0.0;
        for (int k = 0; k < CO; ++k) h += S.w[k] * col_eval(T, S.a0 + k, P, tail);
        if (ds) *ds = 0.0;
        return h;
    }
    double n0[TS], n1[TS], c[6], dt;
    stencil_combine(T, S, P.b, n0);
    stencil_combine(T, S, P.b + 1, n1);
    panel_poly(n0, n1, c);
    const double h = poly_eval(c, P.t, &dt);
    if (ds) *ds = dt / DS;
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

std::shared_ptr<PairCopula::Tables> build_tables(const std::vector<double>& theta, int dir_mask) {
    auto T = std::make_shared<PairCopula::Tables>();
    std::vector<double> eta1(NR), eta2(NR), deta1(NB), deta2(NB),
        row1(static_cast<std::size_t>(NB) * TS), row2(static_cast<std::size_t>(NB) * TS);
    if (dir_mask & 1) T->h1.resize(TABLE_SIZE);
    if (dir_mask & 2) T->h2.resize(TABLE_SIZE);
    if (dir_mask == 3) {
        const DirCoef C1 = make_coef(theta, 1), C2 = make_coef(theta, 2);
        for (int a = 0; a <= NC; ++a)
            build_row_pair_into(C1, C2, a, T->h1.data(), T->h2.data(), row1.data(), row2.data(),
                                eta1.data(), eta2.data(), deta1.data(), deta2.data());
        return T;
    }
    const int dir = (dir_mask & 1) ? 1 : 2;
    auto& out = dir == 1 ? T->h1 : T->h2;
    const DirCoef C = make_coef(theta, dir);
    for (int a = 0; a <= NC; ++a)
        build_row_into(C, a, out.data(), row1.data(), eta1.data(), deta1.data());
    return T;
}

const PairCopula::Tables& PairCopula::install_tables(std::shared_ptr<Tables> T) const {
    // If another thread installed tables for this copula first, keep theirs (identical).
    std::lock_guard<std::mutex> lock(install_mutex());
    if (const Tables* t = tables_ptr_.load(std::memory_order_acquire)) return *t;
    tables_ = std::move(T);
    tables_ptr_.store(tables_.get(), std::memory_order_release);
    return *tables_;
}

const PairCopula::Tables& PairCopula::install_dir_tables(int dir, std::shared_ptr<Tables> T) const {
    std::lock_guard<std::mutex> lock(install_mutex());
    if (const Tables* t = tables_ptr_.load(std::memory_order_acquire)) return *t;
    auto& sp = dir == 1 ? tab1_ : tab2_;
    auto& ptr = dir == 1 ? tab1_ptr_ : tab2_ptr_;
    if (const Tables* t = ptr.load(std::memory_order_acquire)) return *t;
    sp = std::move(T);
    ptr.store(sp.get(), std::memory_order_release);
    return *sp;
}

namespace {
const float* ensure_guide(const PairCopula::Tables& T, int dir) {
    auto& flag = dir == 1 ? T.g1_ready : T.g2_ready;
    auto& guide = dir == 1 ? T.g1 : T.g2;
    if (flag.load(std::memory_order_acquire)) return guide.data();
    std::lock_guard<std::mutex> lock(install_mutex());
    if (!flag.load(std::memory_order_relaxed)) {
        build_guide((dir == 1 ? T.h1 : T.h2).data(), guide);
        flag.store(true, std::memory_order_release);
    }
    return guide.data();
}
}  // namespace

const PairCopula::Tables& PairCopula::tables() const {
    if (const Tables* t = tables_ptr_.load(std::memory_order_acquire)) return *t;
    // Build without holding a lock, so different copulas build their tables in parallel.
    return install_tables(build_tables(theta_, 3));
}

const PairCopula::Tables& PairCopula::tables_dir(int dir) const {
    if (const Tables* t = tables_ptr_.load(std::memory_order_acquire)) return *t;
    const auto& ptr = dir == 1 ? tab1_ptr_ : tab2_ptr_;
    if (const Tables* t = ptr.load(std::memory_order_acquire)) return *t;
    return install_dir_tables(dir, build_tables(theta_, dir == 1 ? 1 : 2));
}

void PairCopula::prepare_many(const PairCopula* const* cops, std::size_t n, int num_threads,
                              int dir_mask) {
    std::vector<unsigned char> need1(n, (dir_mask & 1) ? 1 : 0);
    std::vector<unsigned char> need2(n, (dir_mask & 2) ? 1 : 0);
    prepare_many_dirs(cops, need1.data(), need2.data(), n, num_threads, false);
}

void PairCopula::prepare_many_dirs(const PairCopula* const* cops, const unsigned char* need1,
                                   const unsigned char* need2, std::size_t n, int num_threads,
                                   bool with_guides) {
    struct Task {
        const PairCopula* cop;
        bool n1, n2;
        bool full;
        std::shared_ptr<Tables> T;
    };
    std::vector<Task> todo;
    for (std::size_t i = 0; i < n; ++i) {
        if (cops[i]->indep_) continue;
        bool n1 = need1[i] != 0, n2 = need2[i] != 0;
        if (!n1 && !n2) continue;
        if (cops[i]->tables_ptr_.load(std::memory_order_acquire)) continue;
        const bool have1 = cops[i]->tab1_ptr_.load(std::memory_order_acquire) != nullptr;
        const bool have2 = cops[i]->tab2_ptr_.load(std::memory_order_acquire) != nullptr;
        const bool b1 = n1 && !have1;
        const bool b2 = n2 && !have2;
        if (!b1 && !b2) continue;
        const bool full = b1 && b2;  // build both directions together into one full table
        todo.push_back({cops[i], b1, b2, full, nullptr});
    }
    if (todo.empty()) return;
    Grid::get();
    for (auto& t : todo) {
        t.T = std::make_shared<Tables>();
        if (t.n1) t.T->h1.resize(TABLE_SIZE);
        if (t.n2) t.T->h2.resize(TABLE_SIZE);
    }
    // Flatten the (copula, direction) tasks: coefficient arrays indexed by task index.
    struct DirTask { int ti; int dir; };  // dir 0 = h1, 1 = h2
    std::vector<DirTask> tasks;
    for (int i = 0; i < static_cast<int>(todo.size()); ++i) {
        if (todo[i].n1) tasks.push_back({i, 0});
        if (todo[i].n2) tasks.push_back({i, 1});
    }
    std::vector<DirCoef> C(tasks.size());
    for (std::size_t k = 0; k < tasks.size(); ++k)
        C[k] = make_coef(todo[tasks[k].ti].cop->theta_, tasks[k].dir == 0 ? 1 : 2);
    // Chunks of 8 grid rows (one 64-byte table line of conditioning columns): for each task
    // build all rows of the chunk consecutively so the scattered node-major writes hit the
    // same cache lines while they are hot, and the shared atom grid rows stay in L2 across all
    // tables in the batch.
    constexpr int CH = 8;
    const int nchunks = (NC + 1 + CH - 1) / CH;
    const int ntask = static_cast<int>(tasks.size());
    const Kernels& K = kernels();
    const Grid& G = Grid::get();
    constexpr int TBLK = 6;  // tasks finished together over one chunk so table lines stay in L2
    const int tcap = std::min(TBLK, ntask);  // do not over-allocate scratch for tiny batches
    parallel_for(nchunks, num_threads, [&](int k) {
        const int a0 = k * CH, a1 = std::min(NC + 1, a0 + CH);
        const int na = a1 - a0;
        // Scratch layout is task-major [task][chunk row][running node] so a task finishes and
        // scatters all rows of the chunk consecutively while its table cache lines are hot.
        std::unique_ptr<double[]> eta(new double[static_cast<std::size_t>(tcap) * na * NR]);
        std::unique_ptr<double[]> deta(new double[static_cast<std::size_t>(tcap) * na * NB]);
        double coefs[TBLK * (1 + NH + NATOM)];
        std::unique_ptr<double[]> rowsbuf(new double[static_cast<std::size_t>(na) * NB * TS]);
        double atom_vbuf[4 * NR], atom_dbuf[4 * NB];
        const double* rows[1 + NH + NATOM];
        const double* drows[1 + NH + NATOM];
        rows[0] = G.lphi.data();
        drows[0] = G.dlphiB.data();
        for (int j = 0; j < NH; ++j) {
            rows[1 + j] = &G.Hr[static_cast<std::size_t>(j) * NR];
            drows[1 + j] = &G.HdB[static_cast<std::size_t>(j) * NB];
        }
        for (int t0 = 0; t0 < ntask; t0 += TBLK) {
            const int blk = std::min(TBLK, ntask - t0);
            for (int al = 0; al < na; ++al) {
                const int a = a0 + al;
                fill_atom_rows(G, a, atom_vbuf, atom_dbuf, &rows[1 + NH], &drows[1 + NH]);
                for (int ti = 0; ti < blk; ++ti)
                    row_coefs18(C[t0 + ti], a, &coefs[ti * (1 + NH + NATOM)]);
                K.lincomb_rows(rows, coefs, 1 + NH + NATOM, blk, eta.get() + al * NR, na * NR,
                               NR);
                K.lincomb_rows(drows, coefs, 1 + NH + NATOM, blk, deta.get() + al * NB, na * NB,
                               NB);
            }
            for (int ti = 0; ti < blk; ++ti) {
                Tables& t = *todo[tasks[t0 + ti].ti].T;
                double* table = tasks[t0 + ti].dir == 0 ? t.h1.data() : t.h2.data();
                for (int al = 0; al < na; ++al) {
                    double* eptr = eta.get() + (static_cast<std::size_t>(ti) * na + al) * NR;
                    const double* dptr = deta.get() + (static_cast<std::size_t>(ti) * na + al) * NB;
                    K.max_exp(eptr, NR);
                    double* rp = &rowsbuf[static_cast<std::size_t>(al) * NB * TS];
                    const double inv = finish_row(eptr, dptr, rp);
                    for (int z = 0; z < NB * TS; ++z) rp[z] *= inv;
                }
                // The 8 conditioning nodes of a chunk are contiguous in each table line.
                // Copy them with contiguous stores so each cache line is written once.
                for (int b = 0; b < NB; ++b)
                    for (int m = 0; m < TS; ++m) {
                        double* dst = table + static_cast<std::size_t>(b) * NS + a0 + m * MS;
                        for (int al = 0; al < na; ++al)
                            dst[al] = rowsbuf[(static_cast<std::size_t>(al) * NB + b) * TS + m];
                    }
            }
        }
    });
    if (with_guides) {
        parallel_for(static_cast<int>(tasks.size()), num_threads, [&](int k) {
            Tables& t = *todo[tasks[k].ti].T;
            if (tasks[k].dir == 0) {
                build_guide(t.h1.data(), t.g1);
                t.g1_ready.store(true, std::memory_order_release);
            } else {
                build_guide(t.h2.data(), t.g2);
                t.g2_ready.store(true, std::memory_order_release);
            }
        });
    }
    for (auto& t : todo) {
        if (t.full)
            t.cop->install_tables(std::move(t.T));
        else if (t.n1)
            t.cop->install_dir_tables(1, std::move(t.T));
        else if (t.n2)
            t.cop->install_dir_tables(2, std::move(t.T));
    }
}

void PairCopula::release_tables() const {
    tables_ptr_.store(nullptr, std::memory_order_release);
    tab1_ptr_.store(nullptr, std::memory_order_release);
    tab2_ptr_.store(nullptr, std::memory_order_release);
    cdf_ptr_.store(nullptr, std::memory_order_release);
    tables_.reset();
    tab1_.reset();
    tab2_.reset();
    cdf_.reset();
}

namespace {

// Table h-function with its derivatives in the conditioning score (dzc) and running uniform
// (dr). Derivatives here are for the unclamped interpolation value; callers clamp.
double table_eval_grad_raw(const AlignedVector<double, 64>& Tv, double zc, double x, double r,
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

double table_eval_z(const double* T, double zc, double x, double r) {
    const double tail = Grid::get().tail;
    const double h = stencil_eval(T, stencil(zc), run_pos(x, r), tail);
    return std::clamp(h, 1e-10, 1.0 - 1e-10);
}
double table_eval(const std::vector<double>& T, double zc, double x, double r) {
    return table_eval_z(T.data(), zc, x, r);
}

namespace detail {
namespace {
void table_inverse_generic(const double* T, const float* guide, const double* zc, const double* p, double* u,
                           double* z, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) u[i] = table_inverse_z(T, guide, zc[i], p[i], &z[i]);
}
void table_eval_generic(const double* T, const double* zc, const double* x, const double* r, double* out,
                        std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) out[i] = table_eval_z(T, zc[i], x[i], r[i]);
}

void score_generic(const double* u, double* z, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i) z[i] = std::clamp(norm_quantile(u[i]), -ZCLIP, ZCLIP);
}
}  // namespace

TableKernels generic_table_kernels() { return {table_inverse_generic, table_eval_generic, score_generic}; }

const TableKernels& table_kernels() {
    static const TableKernels generic = generic_table_kernels();
#if defined(ATOMVINE_HAVE_AVX2)
    static const TableKernels avx2 = avx2_table_kernels();
    if (std::strcmp(kernels().name, "avx2") == 0) return avx2;
#endif
    return generic;
}
}  // namespace detail

void PairCopula::hinv1_z_batch(const double* zu, const double* p, double* v, double* zv,
                               std::size_t n) const {
    if (indep_) {
        for (std::size_t i = 0; i < n; ++i) v[i] = hinv1_z(zu[i], p[i], &zv[i]);
        return;
    }
    const Tables& T = tables_dir(1);
    detail::table_kernels().inverse(T.h1.data(), ensure_guide(T, 1), zu, p, v, zv, n);
}
void PairCopula::hinv2_z_batch(const double* p, const double* zv, double* u, double* zu,
                               std::size_t n) const {
    if (indep_) {
        for (std::size_t i = 0; i < n; ++i) u[i] = hinv2_z(p[i], zv[i], &zu[i]);
        return;
    }
    const Tables& T = tables_dir(2);
    detail::table_kernels().inverse(T.h2.data(), ensure_guide(T, 2), zv, p, u, zu, n);
}
void PairCopula::hfunc1_z_batch(const double* u, const double* v, const double* zu, const double* zv,
                                double* out, std::size_t n) const {
    if (indep_) {
        for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp(v[i], 0.0, 1.0);
        return;
    }
    (void)u;
    detail::table_kernels().eval(tables_dir(1).h1.data(), zu, zv, v, out, n);
}
void PairCopula::score_batch(const double* u, double* z, std::size_t n) {
    detail::table_kernels().score(u, z, n);
}
void PairCopula::hfunc2_z_batch(const double* u, const double* v, const double* zu, const double* zv,
                                double* out, std::size_t n) const {
    if (indep_) {
        for (std::size_t i = 0; i < n; ++i) out[i] = std::clamp(u[i], 0.0, 1.0);
        return;
    }
    (void)v;
    detail::table_kernels().eval(tables_dir(2).h2.data(), zv, zu, u, out, n);
}

namespace {

/// Guide estimate of the node interval of p in the stencil-combined column: the guide's
/// crossings of the stencil columns, interpolated in p and combined with the stencil weights.
inline int guide_node(const float* guide, const Stencil& S, double p) {
    const double pj = p * GK;
    const int j = std::clamp(static_cast<int>(pj), 0, GK - 1);
    const double fj = pj - j;
    const float* g = guide + static_cast<std::size_t>(S.a0) * (GK + 1) + j;
    double pos0 = 0.0, pos1 = 0.0;
    for (int k = 0; k < CO; ++k) {
        const float* gk = g + static_cast<std::size_t>(k) * (GK + 1);
        pos0 += S.w[k] * gk[0];
        pos1 += S.w[k] * gk[1];
    }
    return std::clamp(static_cast<int>(pos0 + fj * (pos1 - pos0)), 0, NT - 1);
}

/// Starting point in [0, 1] for the root of the panel interpolant with node values fl < p <= fh
/// and slopes (in t) m0, m1: cubic Hermite interpolation of the inverse function, whose slopes
/// are the reciprocals; the slopes are capped so a near-flat end cannot throw it off.
inline double inverse_guess(double fl, double fh, double m0, double m1, double p) {
    const double D = fh - fl, u = std::clamp((p - fl) / D, 0.0, 1.0);
    const double s0 = m0 > D / 3.0 ? D / m0 : 3.0, s1 = m1 > D / 3.0 ? D / m1 : 3.0;
    const double u2 = u * u, u3 = u2 * u;
    return std::clamp(-2.0 * u3 + 3.0 * u2 + (u3 - 2.0 * u2 + u) * s0 + (u3 - u2) * s1, 0.0, 1.0);
}

/// Safeguarded Newton for the root in [0, 1] of the panel polynomial c minus p, from t.
inline double panel_root(const double* c, double p, double t) {
    double tl = 0.0, th = 1.0;
    for (int it = 0; it < 60; ++it) {
        double d;
        const double f = poly_eval(c, t, &d) - p;
        // The interpolant is known to about one ulp of h, so |f| below a few ulp is converged:
        // a tighter test on the step alone stalls where the density is small (step ~ ulp / d)
        // and falls back to bisection.
        if (std::fabs(f) <= 4e-16) break;
        if (f < 0.0)
            tl = t;
        else
            th = t;
        double tn = d > 0.0 ? t - f / d : -1.0;
        if (!(tn > tl && tn < th)) tn = 0.5 * (tl + th);
        const double step = std::fabs(tn - t);
        t = tn;
        if (step < 1e-14 || th - tl < 1e-14) break;
    }
    return t;
}

}  // namespace

double table_inverse_z(const double* T, const float* guide, double zc, double p, double* zout) {
    const Stencil S = stencil(zc);
    p = std::clamp(p, 0.0, 1.0);
    double n0[TS], n1[TS], c[6];
    if (guide) {
        // Fast path, with no data-dependent branches in the common case (so the CPU can overlap
        // consecutive points): the node interval chosen without branches among the three around
        // the guide's estimate, checked; a cubic starting point; two unguarded Newton steps,
        // checked. Anything unusual takes the general path below. The check also covers the
        // tails: a bracket inside the column means p is not beyond them.
        const int b = std::clamp(guide_node(guide, S, p), 1, NT - 2);
        const double v0 = stencil_node(T, S, b - 1), v1 = stencil_node(T, S, b);
        const double v2 = stencil_node(T, S, b + 1), v3 = stencil_node(T, S, b + 2);
        if (v0 < p && p <= v3) {
            const int lo = b - 1 + (v1 < p) + (v2 < p);
            stencil_combine(T, S, lo, n0);
            stencil_combine(T, S, lo + 1, n1);
            panel_poly(n0, n1, c);
            double t = inverse_guess(n0[0], n1[0], c[1], n1[1] * DS, p), d = 0.0, f = 0.0;
            for (int it = 0; it < 2; ++it) {
                f = poly_eval(c, t, &d) - p;
                t = std::clamp(t - f / d, 0.0, 1.0);
            }
            if (d > 0.0 && std::fabs(f) <= 1e-9 * d) {  // the last step was below 1e-9 in t
                const double x = -ZCLIP + (lo + t) * DS;
                *zout = x;
                return norm_cdf(x);
            }
        }
    }
    const double tail = Grid::get().tail;
    const double pL = stencil_node(T, S, 0), pR = stencil_node(T, S, NT);
    if (p <= pL) {
        *zout = -ZCLIP;
        return pL > 0.0 ? std::clamp(tail * p / pL, 0.0, tail) : 0.0;
    }
    if (p >= pR) {
        *zout = ZCLIP;
        return pR < 1.0 ? std::clamp(1.0 - tail * (1.0 - p) / (1.0 - pR), 1.0 - tail, 1.0) : 1.0;
    }
    // Bracket the node interval: a galloping search from the guide's estimate, or a bisection
    // over the whole column without a guide.
    int lo = 0, hi = NT;  // value(lo) < p <= value(hi)
    if (guide) {
        const int b = guide_node(guide, S, p);
        if (stencil_node(T, S, b) < p) {
            lo = b;
            for (int step = 1;; step *= 2) {
                const int q = std::min(NT, b + step);
                if (stencil_node(T, S, q) >= p) {
                    hi = q;
                    break;
                }
                lo = q;
            }
        } else {
            hi = b;
            for (int step = 1;; step *= 2) {
                const int q = std::max(0, b - step);
                if (stencil_node(T, S, q) < p) {
                    lo = q;
                    break;
                }
                hi = q;
            }
        }
    }
    while (hi - lo > 1) {
        const int mid = (lo + hi) / 2;
        (stencil_node(T, S, mid) < p ? lo : hi) = mid;
    }
    // One interpolant for the panel (the stencil combined first), then safeguarded Newton on it.
    stencil_combine(T, S, lo, n0);
    stencil_combine(T, S, lo + 1, n1);
    panel_poly(n0, n1, c);
    const double t = panel_root(c, p, inverse_guess(n0[0], n1[0], c[1], n1[1] * DS, p));
    const double x = -ZCLIP + (lo + t) * DS;
    *zout = x;
    return norm_cdf(x);
}

double table_inverse(const std::vector<double>& T, double zc, double p) {
    double z;
    return table_inverse_z(T.data(), nullptr, zc, p, &z);
}

double PairCopula::hfunc1_z(double u, double v, double zu, double zv) const {
    if (indep_) return std::clamp(v, 0.0, 1.0);
    (void)u;
    return table_eval_z(tables_dir(1).h1.data(), zu, zv, v);
}
double PairCopula::hfunc2_z(double u, double v, double zu, double zv) const {
    if (indep_) return std::clamp(u, 0.0, 1.0);
    (void)v;
    return table_eval_z(tables_dir(2).h2.data(), zv, zu, u);
}
double PairCopula::hfunc1_z_grad(double u, double v, double zu, double zv, double* du,
                                 double* dv) const {
    if (indep_) {
        if (du) *du = 0.0;
        if (dv) *dv = 1.0;
        return std::clamp(v, 0.0, 1.0);
    }
    double dzc = 0.0, dr = 0.0;
    const double h = table_eval_grad_raw(tables_dir(1).h1, zu, zv, v, &dzc, &dr);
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
    const double h = table_eval_grad_raw(tables_dir(2).h2, zv, zu, u, &dzc, &dr);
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
    return table_eval_z(tables_dir(1).h1.data(), norm_quantile(u), norm_quantile(v), v);
}
double PairCopula::hfunc2(double u, double v) const {
    if (indep_) return std::clamp(u, 0.0, 1.0);
    return table_eval_z(tables_dir(2).h2.data(), norm_quantile(v), norm_quantile(u), u);
}
double PairCopula::hinv1_z(double zu, double p, double* zv) const {
    if (indep_) {
        const double v = std::clamp(p, 0.0, 1.0);
        *zv = std::clamp(norm_quantile(v), -ZCLIP, ZCLIP);
        return v;
    }
    const Tables& T = tables_dir(1);
    return table_inverse_z(T.h1.data(), ensure_guide(T, 1), zu, p, zv);
}
double PairCopula::hinv2_z(double p, double zv, double* zu) const {
    if (indep_) {
        const double u = std::clamp(p, 0.0, 1.0);
        *zu = std::clamp(norm_quantile(u), -ZCLIP, ZCLIP);
        return u;
    }
    const Tables& T = tables_dir(2);
    return table_inverse_z(T.h2.data(), ensure_guide(T, 2), zv, p, zu);
}
double PairCopula::hinv1(double u, double p) const {
    if (indep_) return std::clamp(p, 0.0, 1.0);
    double z;
    return hinv1_z(norm_quantile(u), p, &z);
}
double PairCopula::hinv2(double p, double v) const {
    if (indep_) return std::clamp(p, 0.0, 1.0);
    double z;
    return hinv2_z(p, norm_quantile(v), &z);
}

// ---- distribution function ---------------------------------------------------------------
//
// C(u, v) = int_0^u h(v | r) dr. Tabulated as C_ab = int_{-inf}^{z_a} h(s_b | r) phi(r) dr with
// its derivative in s, integrated across conditioning nodes with the 4-point rule that matches
// the Lagrange interpolation; evaluated by cubic Hermite interpolation in s and then in z_u
// (where dC/dz = h(v | z) phi(z) is known from the h-table column).

const PairCopula::CdfTable& PairCopula::cdf_table() const {
    if (const CdfTable* t = cdf_ptr_.load(std::memory_order_acquire)) return *t;
    const double* T = tables_dir(1).h1.data();
    const double tail = Grid::get().tail;
    auto C = std::make_shared<CdfTable>();
    C->c.resize(TABLE_SIZE);  // every valid entry is written below; padding is never read
    std::vector<double> phi(NC + 1);
    // Integrate in the grid position p: dr = (dz / dp) dp.
    for (int a = 0; a <= NC; ++a) phi[a] = norm_pdf(cmap().node(a)) * cmap().dzdp(a);
    for (int b = 0; b < NB; ++b)
        for (int m = 0; m < TS; ++m) {
            const std::size_t mo = m * MS;
            auto F = [&](int a) { return T[tix(a, b) + mo] * phi[a]; };
            double acc = T[tix(0, b) + mo] * tail;
            C->c[tix(0, b) + mo] = acc;
            for (int a = 0; a < NC; ++a) {
                double inc;
                if (a == 0)
                    inc = 9.0 * F(0) + 19.0 * F(1) - 5.0 * F(2) + F(3);
                else if (a == NC - 1)
                    inc = F(NC - 3) - 5.0 * F(NC - 2) + 19.0 * F(NC - 1) + 9.0 * F(NC);
                else
                    inc = -F(a - 1) + 13.0 * F(a) + 13.0 * F(a + 1) - F(a + 2);
                acc += inc / 24.0;
                C->c[tix(a + 1, b) + mo] = acc;
            }
        }
    std::lock_guard<std::mutex> lock(install_mutex());
    if (const CdfTable* t = cdf_ptr_.load(std::memory_order_acquire)) return *t;
    cdf_ = std::move(C);
    cdf_ptr_.store(cdf_.get(), std::memory_order_release);
    return *cdf_;
}

namespace {
double cdf_z_eval(const PairCopula::Tables& TB, const PairCopula::CdfTable& CT, double u, double v,
                  double zu, double zv) {
    u = std::clamp(u, 0.0, 1.0);
    v = std::clamp(v, 0.0, 1.0);
    const double tail = Grid::get().tail;
    const double* T = TB.h1.data();
    const double* C = CT.c.data();
    const RunPos P = run_pos(zv, v);
    // C(z_a, v) at conditioning node a: cubic Hermite in s, linear in v in the tails.
    auto cnode = [&](int a) {
        if (P.kind < 0) return C[tix(a, 0)] * v / tail;
        const double Fa = norm_cdf(cmap().node(a));  // C(z_a, 1)
        if (P.kind > 0) return Fa - (Fa - C[tix(a, NT)]) * (1.0 - v) / tail;
        return col_eval(C, a, P, tail);
    };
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
}  // namespace

double PairCopula::cdf(double u, double v) const {
    if (indep_) return std::clamp(u, 0.0, 1.0) * std::clamp(v, 0.0, 1.0);
    return cdf_z_eval(tables_dir(1), cdf_table(), u, v, norm_quantile(u), norm_quantile(v));
}

void PairCopula::cdf_z_batch(const double* u, const double* v, const double* zu,
                             const double* zv, double* out, std::size_t n) const {
    if (n == 0) return;
    if (indep_) {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = std::clamp(u[i], 0.0, 1.0) * std::clamp(v[i], 0.0, 1.0);
        return;
    }
    const Tables& TB = tables_dir(1);
    const CdfTable& CT = cdf_table();
    for (std::size_t i = 0; i < n; ++i) out[i] = cdf_z_eval(TB, CT, u[i], v[i], zu[i], zv[i]);
}

void PairCopula::cdf_batch(const double* u, const double* v, double* out, std::size_t n) const {
    if (n == 0) return;
    if (indep_) {
        for (std::size_t i = 0; i < n; ++i)
            out[i] = std::clamp(u[i], 0.0, 1.0) * std::clamp(v[i], 0.0, 1.0);
        return;
    }
    // Bounded 4096-row scratch (multiple of the 4-lane SIMD width for bitwise-identical
    // scoring) instead of full-size zu/zv arrays.
    constexpr std::size_t B = 4096;
    const std::size_t bs = std::min(n, B);
    std::vector<double> zu(bs), zv(bs);
    for (std::size_t lo = 0; lo < n; lo += B) {
        const std::size_t k = std::min(B, n - lo);
        PairCopula::score_batch(u + lo, zu.data(), k);
        PairCopula::score_batch(v + lo, zv.data(), k);
        cdf_z_batch(u + lo, v + lo, zu.data(), zv.data(), out + lo, k);
    }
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
