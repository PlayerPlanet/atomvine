#include <atomvine/kernels.hpp>
#include <atomvine/pair.hpp>

#include "internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace atomvine {

void detail::gauss_legendre01(int n, std::vector<double>& q, std::vector<double>& w) {
    q.resize(n);
    w.resize(n);
    for (int i = 0; i < (n + 1) / 2; ++i) {
        double x = std::cos(PI * (i + 0.75) / (n + 0.5)), pp = 0.0;
        for (int it = 0; it < 100; ++it) {
            double p0 = 1.0, p1 = x;
            for (int k = 2; k <= n; ++k) {
                double p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k;
                p0 = p1;
                p1 = p2;
            }
            pp = n * (x * p1 - p0) / (x * x - 1.0);
            double dx = p1 / pp;
            x -= dx;
            if (std::fabs(dx) < 1e-15) break;
        }
        double wt = 2.0 / ((1.0 - x * x) * pp * pp);
        q[i] = (1.0 - x) / 2.0;
        w[i] = wt / 2.0;
        q[n - 1 - i] = (1.0 + x) / 2.0;
        w[n - 1 - i] = wt / 2.0;
    }
}

namespace {

using detail::gauss_legendre01;
using detail::hermite;
using detail::PI;
using detail::REFL;

Model build_model() {
    Model M;
    for (int j = 0; j <= DEG; ++j)
        for (int k = 0; k <= DEG; ++k)
            if (j + k > 0 && j + k <= DEG) {
                M.ij.push_back(j);
                M.ik.push_back(k);
            }
    M.P0 = static_cast<int>(M.ij.size());
    M.PF = M.P0 + NATOM;
    M.ulo = norm_cdf(-ZCLIP);
    M.uhi = norm_cdf(ZCLIP);

    // Gauss-Legendre in z on [-BQ, BQ], weighted by the normal density: integrates over the
    // copula's uniform measure in normal-score coordinates.
    std::vector<double> qn, qw;
    gauss_legendre01(NQ, qn, qw);
    std::vector<double> uq(NQ), Fq(static_cast<std::size_t>(NQ) * NH);
    for (int a = 0; a < NQ; ++a) {
        double z = -BQ + 2.0 * BQ * qn[a];
        qw[a] *= 2.0 * BQ * std::exp(-0.5 * z * z) / std::sqrt(2.0 * PI);
        uq[a] = norm_cdf(z);
        hermite(z, &Fq[static_cast<std::size_t>(a) * NH]);
    }
    M.W.resize(M.NG);
    M.PhiD.resize(static_cast<std::size_t>(M.NG) * M.PF);
    for (int a = 0; a < NQ; ++a)
        for (int b = 0; b < NQ; ++b) {
            std::size_t r = static_cast<std::size_t>(a) * NQ + b;
            M.W[r] = qw[a] * qw[b];
            for (int p = 0; p < M.P0; ++p)
                M.PhiD[r * M.PF + p] = Fq[a * NH + M.ij[p]] * Fq[b * NH + M.ik[p]];
            atom_values(uq[a], uq[b], &M.PhiD[r * M.PF + M.P0]);
        }
    double ws = 0.0;
    for (double w : M.W) ws += w;
    for (int a = 0; a < NATOM; ++a) {
        double mu = 0.0, s2 = 0.0;
        for (int i = 0; i < M.NG; ++i) mu += M.W[i] * M.PhiD[static_cast<std::size_t>(i) * M.PF + M.P0 + a];
        mu /= ws;
        for (int i = 0; i < M.NG; ++i) {
            double d = M.PhiD[static_cast<std::size_t>(i) * M.PF + M.P0 + a] - mu;
            s2 += M.W[i] * d * d;
        }
        M.amu[a] = mu;
        M.asd[a] = std::sqrt(s2 / ws);
        for (int i = 0; i < M.NG; ++i) {
            double& x = M.PhiD[static_cast<std::size_t>(i) * M.PF + M.P0 + a];
            x = (x - mu) / M.asd[a];
        }
    }
    M.PhiF.assign(static_cast<std::size_t>(M.NG) * PP, 0.0f);
    for (int i = 0; i < M.NG; ++i)
        for (int p = 0; p < M.PF; ++p)
            M.PhiF[static_cast<std::size_t>(i) * PP + p] =
                static_cast<float>(M.PhiD[static_cast<std::size_t>(i) * M.PF + p]);
    M.HqT.assign(static_cast<std::size_t>(NH) * NQ, 0.0);
    for (int a = 0; a < NQ; ++a)
        for (int j = 0; j < NH; ++j)
            M.HqT[static_cast<std::size_t>(j) * NQ + a] = Fq[static_cast<std::size_t>(a) * NH + j];
    M.AtomT.assign(static_cast<std::size_t>(NATOM) * M.NG, 0.0f);
    for (int i = 0; i < M.NG; ++i)
        for (int q = 0; q < NATOM; ++q)
            M.AtomT[static_cast<std::size_t>(q) * M.NG + i] =
                M.PhiF[static_cast<std::size_t>(i) * PP + M.P0 + q];

    return M;
}

}  // namespace

double norm_cdf(double z) { return 0.5 * std::erfc(-z / std::sqrt(2.0)); }

// Acklam's rational approximation (relative error ~1e-7) refined by one Halley step on
// norm_cdf, which brings it to about 1e-15. The upper half uses the symmetry
// Phi^{-1}(u) = -Phi^{-1}(1 - u), so the Halley residual never suffers cancellation near 1.
double norm_quantile(double u) {
    u = std::clamp(u, 1e-12, 1.0 - 1e-12);
    const bool upper = u > 0.5;
    const double p = upper ? 1.0 - u : u;
    double x;
    if (p < 0.02425) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((-7.784894002430293e-03 * q - 3.223964580411365e-01) * q - 2.400758277161838e+00) * q -
               2.549732539343734e+00) * q + 4.374664141464968e+00) * q + 2.938163982698783e+00) /
            ((((7.784695709041462e-03 * q + 3.224671290700398e-01) * q + 2.445134137142996e+00) * q +
              3.754408661907416e+00) * q + 1.0);
    } else {
        const double q = p - 0.5, r = q * q;
        x = (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r - 2.759285104469687e+02) * r +
               1.383577518672690e+02) * r - 3.066479806614716e+01) * r + 2.506628277459239e+00) * q /
            (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r - 1.556989798598866e+02) * r +
               6.680131188771972e+01) * r - 1.328068155111930e+01) * r + 1.0);
    }
    const double e = norm_cdf(x) - p;
    const double w = e * std::sqrt(2.0 * PI) * std::exp(0.5 * x * x);
    x -= w / (1.0 + 0.5 * x * w);
    return upper ? -x : x;
}

const Model& Model::get() {
    static const Model m = build_model();
    return m;
}

void atom_values(double u, double v, double* out) {
    static const double lo = norm_cdf(-ZCLIP), hi = 1.0 - norm_cdf(-ZCLIP);
    for (int a = 0; a < NATOM; ++a) {
        double uu = REFL[a % 4][0] ? 1.0 - u : u;
        double vv = REFL[a % 4][1] ? 1.0 - v : v;
        uu = std::clamp(uu, lo, hi);
        vv = std::clamp(vv, lo, hi);
        if (a < 4) {  // Clayton(2)
            out[a] = std::log(3.0) - 3.0 * (std::log(uu) + std::log(vv)) -
                     2.5 * std::log(1.0 / (uu * uu) + 1.0 / (vv * vv) - 1.0);
        } else {  // Gumbel(2)
            double x = -std::log(uu), y = -std::log(vv);
            double A2 = x * x + y * y, A = std::sqrt(A2);
            out[a] = -A + x + y - 1.5 * std::log(A2) + std::log(x) + std::log(y) + std::log(A + 1.0);
        }
    }
}

void detail::atom_values_grad(double u, double v, double* f, double* du, double* dv, bool closed) {
    static const double lo = norm_cdf(-ZCLIP), hi = 1.0 - norm_cdf(-ZCLIP);
    for (int a = 0; a < NATOM; ++a) {
        const int ru = REFL[a % 4][0], rv = REFL[a % 4][1];
        const double u0 = ru ? 1.0 - u : u, v0 = rv ? 1.0 - v : v;
        const double uu = std::clamp(u0, lo, hi), vv = std::clamp(v0, lo, hi);
        // d(uu)/du: -1 under reflection, 0 where clamped.
        // closed: the clip ends (up to rounding of 1 - x) count as inside.
        const double sl = closed ? 1e-15 : 0.0;
        const bool iu = closed ? (u0 >= lo - sl && u0 <= hi + sl) : (u0 > lo && u0 < hi);
        const bool iv = closed ? (v0 >= lo - sl && v0 <= hi + sl) : (v0 > lo && v0 < hi);
        const double su = iu ? (ru ? -1.0 : 1.0) : 0.0;
        const double sv = iv ? (rv ? -1.0 : 1.0) : 0.0;
        double fu, fv;  // partials in uu and vv
        if (a < 4) {    // Clayton(2)
            const double S = 1.0 / (uu * uu) + 1.0 / (vv * vv) - 1.0;
            f[a] = std::log(3.0) - 3.0 * (std::log(uu) + std::log(vv)) - 2.5 * std::log(S);
            fu = -3.0 / uu + 5.0 / (uu * uu * uu * S);
            fv = -3.0 / vv + 5.0 / (vv * vv * vv * S);
        } else {  // Gumbel(2)
            const double x = -std::log(uu), y = -std::log(vv);
            const double A2 = x * x + y * y, A = std::sqrt(A2);
            f[a] = -A + x + y - 1.5 * std::log(A2) + std::log(x) + std::log(y) + std::log(A + 1.0);
            const double fx = -x / A + 1.0 - 3.0 * x / A2 + 1.0 / x + x / (A * (A + 1.0));
            const double fy = -y / A + 1.0 - 3.0 * y / A2 + 1.0 / y + y / (A * (A + 1.0));
            fu = -fx / uu;
            fv = -fy / vv;
        }
        du[a] = su * fu;
        dv[a] = sv * fv;
    }
}

PairCopula::PairCopula(std::vector<double> theta, double log_normalizer,
                       std::vector<double> hessian, int nobs)
    : theta_(std::move(theta)), A_(log_normalizer), nobs_(nobs), hessian_(std::move(hessian)) {
    const int PF = Model::get().PF;
    if (static_cast<int>(theta_.size()) != PF)
        throw std::invalid_argument("ATOMS8 pair copula needs 52 parameters");
    if (!hessian_.empty() && static_cast<int>(hessian_.size()) != PF * PF)
        throw std::invalid_argument("hessian must be a 52 x 52 matrix");
    if (hessian_.empty()) nobs_ = 0;
    indep_ = A_ == 0.0 && std::all_of(theta_.begin(), theta_.end(), [](double t) { return t == 0.0; });
}

// Data accessor for fit_impl: fills u, v and their normal scores for observation i.
struct ArrayAccess {
    const double *u, *v, *zu, *zv;
    void operator()(std::size_t i, double& ui, double& vi, double& zui, double& zvi) const {
        ui = u[i];
        vi = v[i];
        zui = zu ? zu[i] : norm_quantile(ui);
        zvi = zv ? zv[i] : norm_quantile(vi);
    }
};
struct RankAccess {
    const int *ra, *rb;
    const double *u_of, *z_of;
    void operator()(std::size_t i, double& ui, double& vi, double& zui, double& zvi) const {
        const int a = ra[i], b = rb[i];
        ui = u_of[a];
        vi = u_of[b];
        zui = z_of[a];
        zvi = z_of[b];
    }
};

PairCopula PairCopula::fit(const double* u, const double* v, std::size_t n, const double* zu_in,
                           const double* zv_in, const FitOptions& opts) {
    return fit_impl(n, ArrayAccess{u, v, zu_in, zv_in}, opts);
}

PairCopula PairCopula::fit_ranks(const int* ra, const int* rb, std::size_t n, const double* u_of,
                                 const double* z_of, const FitOptions& opts) {
    return fit_impl(n, RankAccess{ra, rb, u_of, z_of}, opts);
}

template <class Access>
PairCopula PairCopula::fit_impl(std::size_t n, const Access& get, const FitOptions& opts) {
    const Model& M = Model::get();
    const Kernels& K = kernels();
    const int PF = M.PF, P0 = M.P0, NG = M.NG;
    if (n < 2) throw std::invalid_argument("need at least 2 observations");

    // ---- data pass: feature means (the sufficient statistic) ----
    std::vector<double> mhat(PF, 0.0);
    {
        const int CH = 2048;
        double Mx[NH][NH] = {};
        std::vector<double> zu(CH), zv(CH), luu(CH), luv(CH), l1u(CH), l1v(CH);
        std::vector<double> cu0(CH), cu1(CH), cv0(CH), cv1(CH);
        std::vector<double> llu0(CH), llu1(CH), llv0(CH), llv1(CH), tmp(CH);
        std::vector<double> hu(static_cast<std::size_t>(NH) * CH), hv(static_cast<std::size_t>(NH) * CH);
        std::vector<double> arg(CH), lg(CH), lg2(CH);
        double asum[NATOM] = {};
        for (std::size_t lo = 0; lo < n; lo += CH) {
            const int c = static_cast<int>(std::min<std::size_t>(CH, n - lo));
            for (int i = 0; i < c; ++i) {
                double ui, vi, zui, zvi;
                get(lo + i, ui, vi, zui, zvi);
                zu[i] = std::clamp(zui, -ZCLIP, ZCLIP);
                zv[i] = std::clamp(zvi, -ZCLIP, ZCLIP);
                cu0[i] = std::clamp(ui, M.ulo, M.uhi);
                cu1[i] = std::clamp(1.0 - ui, M.ulo, M.uhi);
                cv0[i] = std::clamp(vi, M.ulo, M.uhi);
                cv1[i] = std::clamp(1.0 - vi, M.ulo, M.uhi);
            }
            K.vlog(cu0.data(), luu.data(), c);
            K.vlog(cu1.data(), l1u.data(), c);
            K.vlog(cv0.data(), luv.data(), c);
            K.vlog(cv1.data(), l1v.data(), c);
            for (int i = 0; i < c; ++i) tmp[i] = -luu[i];
            K.vlog(tmp.data(), llu0.data(), c);
            for (int i = 0; i < c; ++i) tmp[i] = -l1u[i];
            K.vlog(tmp.data(), llu1.data(), c);
            for (int i = 0; i < c; ++i) tmp[i] = -luv[i];
            K.vlog(tmp.data(), llv0.data(), c);
            for (int i = 0; i < c; ++i) tmp[i] = -l1v[i];
            K.vlog(tmp.data(), llv1.data(), c);
            for (int i = 0; i < c; ++i) {
                hu[i] = hv[i] = 1.0;
                hu[CH + i] = zu[i];
                hv[CH + i] = zv[i];
            }
            for (int k = 1; k < DEG; ++k) {
                const double rk = std::sqrt(static_cast<double>(k)), rk1 = 1.0 / std::sqrt(k + 1.0);
                for (int i = 0; i < c; ++i)
                    hu[(k + 1) * CH + i] = (zu[i] * hu[k * CH + i] - rk * hu[(k - 1) * CH + i]) * rk1;
                for (int i = 0; i < c; ++i)
                    hv[(k + 1) * CH + i] = (zv[i] * hv[k * CH + i] - rk * hv[(k - 1) * CH + i]) * rk1;
            }
            for (int j = 0; j < NH; ++j)
                for (int k = 0; k < NH; ++k) {
                    if (j + k > DEG) continue;
                    double acc = 0.0;
                    const double* a = &hu[static_cast<std::size_t>(j) * CH];
                    const double* b = &hv[static_cast<std::size_t>(k) * CH];
                    for (int i = 0; i < c; ++i) acc += a[i] * b[i];
                    Mx[j][k] += acc;
                }
            for (int a8 = 0; a8 < NATOM; ++a8) {
                const int rr = REFL[a8 % 4][0], rc = REFL[a8 % 4][1];
                const double* lu_ = rr ? l1u.data() : luu.data();
                const double* lv_ = rc ? l1v.data() : luv.data();
                double acc = 0.0;
                if (a8 < 4) {
                    const double* cu_ = rr ? cu1.data() : cu0.data();
                    const double* cv_ = rc ? cv1.data() : cv0.data();
                    for (int i = 0; i < c; ++i) arg[i] = 1.0 / (cu_[i] * cu_[i]) + 1.0 / (cv_[i] * cv_[i]) - 1.0;
                    K.vlog(arg.data(), lg.data(), c);
                    for (int i = 0; i < c; ++i) acc += std::log(3.0) - 3.0 * (lu_[i] + lv_[i]) - 2.5 * lg[i];
                } else {
                    const double* lx_ = rr ? llu1.data() : llu0.data();
                    const double* ly_ = rc ? llv1.data() : llv0.data();
                    for (int i = 0; i < c; ++i) {
                        const double x = -lu_[i], y = -lv_[i];
                        arg[i] = x * x + y * y;
                    }
                    K.vlog(arg.data(), lg.data(), c);
                    for (int i = 0; i < c; ++i) {
                        arg[i] = std::sqrt(arg[i]);
                        lg2[i] = arg[i] + 1.0;
                    }
                    K.vlog(lg2.data(), lg2.data(), c);
                    for (int i = 0; i < c; ++i)
                        acc += -arg[i] - lu_[i] - lv_[i] - 1.5 * lg[i] + lx_[i] + ly_[i] + lg2[i];
                }
                asum[a8] += acc;
            }
        }
        for (int p = 0; p < P0; ++p) mhat[p] = Mx[M.ij[p]][M.ik[p]] / static_cast<double>(n);
        for (int a8 = 0; a8 < NATOM; ++a8)
            mhat[P0 + a8] = (asum[a8] / static_cast<double>(n) - M.amu[a8]) / M.asd[a8];
    }
    if (opts.uniform_marginal_targets) {
        // Independence-model means of the pure-marginal terms under the model's quadrature.
        double wsum = 0.0;
        for (int i = 0; i < NG; ++i) wsum += M.W[i];
        for (int p = 0; p < P0; ++p) {
            if (M.ij[p] != 0 && M.ik[p] != 0) continue;
            double acc = 0.0;
            for (int i = 0; i < NG; ++i) acc += M.W[i] * M.PhiD[static_cast<std::size_t>(i) * PF + p];
            mhat[p] = acc / wsum;
        }
    }

    // ---- damped Newton on the concave log-likelihood ----
    // Per-parameter ridge: a tiny fixed floor plus the n-scaled Gaussian-prior penalty.
    std::vector<double> ridge(PF, RIDGE);
    if (opts.penalty > 0.0) {
        const double scale = opts.penalty / static_cast<double>(n);
        for (int p = 0; p < P0; ++p) {
            const double w = std::pow(static_cast<double>(M.ij[p] + M.ik[p]), opts.penalty_power);
            const bool marginal = M.ij[p] == 0 || M.ik[p] == 0;
            ridge[p] += scale * w * (marginal ? opts.marginal_penalty : 1.0);
        }
        for (int p = P0; p < PF; ++p) ridge[p] += scale * opts.atom_weight;
    }
    std::vector<double> theta(PF, 0.0), grad(PF), mu(PF), step(PF), th_new(PF);
    std::vector<double> s(NG), e(NG), H(static_cast<std::size_t>(PF) * PF), L(static_cast<std::size_t>(PF) * PF);
    std::vector<float> As(static_cast<std::size_t>(NG) * PP), Cf(static_cast<std::size_t>(PP) * PP);
    // Newton Hessian on a 24 x 24 subgrid (every second Gauss-Legendre node per axis): the
    // exact objective and gradient still use the full 48 x 48 model grid, so the fit converges
    // to the same optimum (within the gradient tolerance); only the Newton preconditioner is
    // coarser. The final effective degrees of freedom use the exact full-grid Hessian below.
    constexpr int NQS = NQ / 2;
    constexpr int NGS = NQS * NQS;
    static const struct SubGrid {
        std::vector<int> idx;
        std::vector<float> Phi;
        SubGrid() {
            const Model& M = Model::get();
            idx.reserve(NGS);
            Phi.resize(static_cast<std::size_t>(NGS) * PP, 0.0f);
            int k = 0;
            for (int a = 0; a < NQ; a += 2)
                for (int b = 0; b < NQ; b += 2) {
                    const int i = a * NQ + b;
                    idx.push_back(i);
                    for (int p = 0; p < M.PF; ++p)
                        Phi[static_cast<std::size_t>(k) * PP + p] =
                            M.PhiF[static_cast<std::size_t>(i) * PP + p];
                    ++k;
                }
        }
    } sub;
    std::vector<double> esub(NGS), musub(PF), mucov(PF);
    std::vector<float> Assub(static_cast<std::size_t>(NGS) * PP, 0.0f);
    double A = 0.0;
    // Objective: A(theta) - theta . mhat + ridge |theta|^2; leaves normalised weights in e.
    std::vector<double> Th(static_cast<std::size_t>(NH) * NH);
    auto objective = [&](const std::vector<double>& th, double& Aout) {
        std::fill(Th.begin(), Th.end(), 0.0);
        for (int p = 0; p < P0; ++p)
            Th[static_cast<std::size_t>(M.ij[p]) * NH + M.ik[p]] = th[p];
        K.fit_eta(Th.data(), M.HqT.data(), M.AtomT.data(), th.data() + P0, NQ, NH, NATOM,
                  s.data());
        Aout = K.fit_softmax(s.data(), M.W.data(), NG, e.data());
        double rr = 0.0, dot = 0.0;
        for (int p = 0; p < PF; ++p) {
            rr += ridge[p] * th[p] * th[p];
            dot += th[p] * mhat[p];
        }
        return Aout - dot + rr;
    };
    double f0 = objective(theta, A);
    int iters = 0;
    int status = FIT_MAX_ITER;
    for (int it = 0; it < opts.max_iter; ++it) {
        K.fit_mu(M.PhiF.data(), NG, PF, e.data(), mu.data());
        double gmax = 0.0;
        for (int p = 0; p < PF; ++p) {
            grad[p] = mu[p] - mhat[p] + 2.0 * ridge[p] * theta[p];
            gmax = std::max(gmax, std::fabs(grad[p]));
        }
        if (gmax < opts.grad_tol) {
            status = FIT_GRAD_TOL;
            break;
        }
        double zsub = 0.0;
        for (int k = 0; k < NGS; ++k) {
            esub[k] = e[sub.idx[k]];
            zsub += esub[k];
        }
        if (!(zsub > 0.0)) zsub = 1.0;
        const double iz = 1.0 / zsub;
        for (int k = 0; k < NGS; ++k) esub[k] *= iz;
        K.fit_mu(sub.Phi.data(), NGS, PF, esub.data(), mucov.data());
        K.fit_as(sub.Phi.data(), NGS, PF, esub.data(), Assub.data());
        K.syrk(Assub.data(), NGS, PF, Cf.data());
        for (int i = 0; i < PF; ++i)
            for (int j = 0; j < PF; ++j)
                H[static_cast<std::size_t>(i) * PF + j] =
                    static_cast<double>(Cf[static_cast<std::size_t>(i) * PP + j]) -
                    mucov[i] * mucov[j];
        for (int p = 0; p < PF; ++p) H[static_cast<std::size_t>(p) * PF + p] += 2.0 * ridge[p] + 1e-10;
        std::memcpy(L.data(), H.data(), sizeof(double) * PF * PF);
        bool ok = true;
        for (int j = 0; j < PF && ok; ++j) {  // Cholesky, lower triangle
            double dd = L[static_cast<std::size_t>(j) * PF + j];
            for (int k = 0; k < j; ++k) dd -= L[static_cast<std::size_t>(j) * PF + k] * L[static_cast<std::size_t>(j) * PF + k];
            if (dd <= 0.0) {
                ok = false;
                break;
            }
            dd = std::sqrt(dd);
            L[static_cast<std::size_t>(j) * PF + j] = dd;
            for (int i = j + 1; i < PF; ++i) {
                double acc = L[static_cast<std::size_t>(i) * PF + j];
                for (int k = 0; k < j; ++k) acc -= L[static_cast<std::size_t>(i) * PF + k] * L[static_cast<std::size_t>(j) * PF + k];
                L[static_cast<std::size_t>(i) * PF + j] = acc / dd;
            }
        }
        if (!ok) {
            status = FIT_CHOLESKY;
            break;
        }
        for (int i = 0; i < PF; ++i) {
            double acc = grad[i];
            for (int k = 0; k < i; ++k) acc -= L[static_cast<std::size_t>(i) * PF + k] * step[k];
            step[i] = acc / L[static_cast<std::size_t>(i) * PF + i];
        }
        for (int i = PF - 1; i >= 0; --i) {
            double acc = step[i];
            for (int k = i + 1; k < PF; ++k) acc -= L[static_cast<std::size_t>(k) * PF + i] * step[k];
            step[i] = acc / L[static_cast<std::size_t>(i) * PF + i];
        }
        double tls = 1.0, f_prev = f0;
        bool improved = false;
        for (int ls = 0; ls < 30; ++ls) {
            for (int p = 0; p < PF; ++p) th_new[p] = theta[p] - tls * step[p];
            double A1, f1 = objective(th_new, A1);
            if (f1 <= f0) {
                f0 = f1;
                A = A1;
                improved = true;
                break;
            }
            tls *= 0.5;
        }
        if (!improved) {  // restore weights for the current theta and stop
            objective(theta, A);
            status = FIT_LINE_SEARCH;
            break;
        }
        theta = th_new;
        ++iters;
        if (f_prev - f0 < 1e-14 * (1.0 + std::fabs(f0))) {
            status = FIT_STALLED;
            break;
        }
    }
    // Effective degrees of freedom at the optimum: tr((H + 2R)^{-1} H) = sum_p (1 - 2 r_p [(H + 2R)^{-1}]_pp),
    // with H the Hessian of A (the Fisher information). The weights e belong to the final theta.
    double edf = 0.0;
    std::vector<double> hess_out(static_cast<std::size_t>(PF) * PF, 0.0);
    auto info = std::make_shared<FitInfo>();
    {
        K.fit_mu(M.PhiF.data(), NG, PF, e.data(), mu.data());
        // Gradient of the objective at the returned theta (the convergence certificate).
        info->grad.resize(PF);
        for (int p = 0; p < PF; ++p) {
            info->grad[p] = mu[p] - mhat[p] + 2.0 * ridge[p] * theta[p];
            info->grad_max = std::max(info->grad_max, std::fabs(info->grad[p]));
        }
        K.fit_as(M.PhiF.data(), NG, PF, e.data(), As.data());
        K.syrk(As.data(), NG, PF, Cf.data());
        for (int i = 0; i < PF; ++i)
            for (int j = 0; j < PF; ++j) {
                const double h = static_cast<double>(Cf[static_cast<std::size_t>(i) * PP + j]) - mu[i] * mu[j];
                hess_out[static_cast<std::size_t>(i) * PF + j] =
                    h + (i == j ? 2.0 * ridge[i] : 0.0);
                L[static_cast<std::size_t>(i) * PF + j] = hess_out[static_cast<std::size_t>(i) * PF + j];
            }
        for (int p = 0; p < PF; ++p) L[static_cast<std::size_t>(p) * PF + p] += 1e-10;
        bool ok = true;
        for (int j = 0; j < PF && ok; ++j) {
            double dd = L[static_cast<std::size_t>(j) * PF + j];
            for (int k = 0; k < j; ++k) dd -= L[static_cast<std::size_t>(j) * PF + k] * L[static_cast<std::size_t>(j) * PF + k];
            if (dd <= 0.0) { ok = false; break; }
            dd = std::sqrt(dd);
            L[static_cast<std::size_t>(j) * PF + j] = dd;
            for (int i = j + 1; i < PF; ++i) {
                double acc = L[static_cast<std::size_t>(i) * PF + j];
                for (int k = 0; k < j; ++k) acc -= L[static_cast<std::size_t>(i) * PF + k] * L[static_cast<std::size_t>(j) * PF + k];
                L[static_cast<std::size_t>(i) * PF + j] = acc / dd;
            }
        }
        if (ok) {
            // [M^{-1}]_pp = ||L^{-1} e_p||^2: solve L x = e_p by forward substitution.
            std::vector<double> x(PF);
            for (int p = 0; p < PF; ++p) {
                double sq = 0.0;
                for (int i = 0; i < PF; ++i) {
                    if (i < p) { x[i] = 0.0; continue; }
                    double acc = i == p ? 1.0 : 0.0;
                    for (int k = p; k < i; ++k) acc -= L[static_cast<std::size_t>(i) * PF + k] * x[k];
                    x[i] = acc / L[static_cast<std::size_t>(i) * PF + i];
                    sq += x[i] * x[i];
                }
                edf += 1.0 - 2.0 * ridge[p] * sq;
            }
        } else {
            edf = static_cast<double>(PF);
        }
    }
    PairCopula pc;
    pc.edf_ = edf;
    double dot = 0.0;
    for (int p = 0; p < PF; ++p) dot += theta[p] * mhat[p];
    pc.theta_ = std::move(theta);
    pc.A_ = A;
    pc.ll_ = dot - A;
    pc.iters_ = iters;
    pc.nobs_ = static_cast<int>(n);
    pc.hessian_ = std::move(hess_out);
    info->n = n;
    info->mhat = std::move(mhat);
    info->ridge = std::move(ridge);
    info->grad_tol = opts.grad_tol;
    info->status = status;
    pc.info_ = std::move(info);
    return pc;
}

double PairCopula::logpdf_z(double u, double v, double zu, double zv) const {
    if (indep_) return 0.0;
    const Model& M = Model::get();
    double fu[NH], fv[NH], av[NATOM];
    hermite(zu, fu);
    hermite(zv, fv);
    double acc = 0.0;
    for (int p = 0; p < M.P0; ++p) acc += theta_[p] * fu[M.ij[p]] * fv[M.ik[p]];
    atom_values(u, v, av);
    for (int a = 0; a < NATOM; ++a) acc += theta_[M.P0 + a] * (av[a] - M.amu[a]) / M.asd[a];
    return acc - A_;
}

double PairCopula::logpdf(double u, double v) const {
    return logpdf_z(u, v, norm_quantile(u), norm_quantile(v));
}

PairCopula::PairCopula(const PairCopula& o)
    : theta_(o.theta_), A_(o.A_), ll_(o.ll_), edf_(o.edf_), iters_(o.iters_), nobs_(o.nobs_),
      indep_(o.indep_), hessian_(o.hessian_), info_(o.info_) {
    if (o.tables_ptr_.load(std::memory_order_acquire)) {
        tables_ = o.tables_;
        tables_ptr_.store(tables_.get(), std::memory_order_release);
    }
    if (o.cdf_ptr_.load(std::memory_order_acquire)) {
        cdf_ = o.cdf_;
        cdf_ptr_.store(cdf_.get(), std::memory_order_release);
    }
}

PairCopula::PairCopula(PairCopula&& o) noexcept
    : theta_(std::move(o.theta_)), A_(o.A_), ll_(o.ll_), edf_(o.edf_), iters_(o.iters_),
      nobs_(o.nobs_), indep_(o.indep_), hessian_(std::move(o.hessian_)),
      info_(std::move(o.info_)), tables_(std::move(o.tables_)), cdf_(std::move(o.cdf_)) {
    tables_ptr_.store(tables_.get(), std::memory_order_release);
    o.tables_ptr_.store(nullptr, std::memory_order_release);
    cdf_ptr_.store(cdf_.get(), std::memory_order_release);
    o.cdf_ptr_.store(nullptr, std::memory_order_release);
}

PairCopula& PairCopula::operator=(const PairCopula& o) {
    if (this != &o) {
        PairCopula tmp(o);
        *this = std::move(tmp);
    }
    return *this;
}

PairCopula& PairCopula::operator=(PairCopula&& o) noexcept {
    if (this != &o) {
        theta_ = std::move(o.theta_);
        A_ = o.A_;
        ll_ = o.ll_;
        edf_ = o.edf_;
        iters_ = o.iters_;
        nobs_ = o.nobs_;
        hessian_ = std::move(o.hessian_);
        indep_ = o.indep_;
        info_ = std::move(o.info_);
        tables_ = std::move(o.tables_);
        tables_ptr_.store(tables_.get(), std::memory_order_release);
        o.tables_ptr_.store(nullptr, std::memory_order_release);
        cdf_ = std::move(o.cdf_);
        cdf_ptr_.store(cdf_.get(), std::memory_order_release);
        o.cdf_ptr_.store(nullptr, std::memory_order_release);
    }
    return *this;
}

}  // namespace atomvine
