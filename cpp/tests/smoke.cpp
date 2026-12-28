// Minimal C++ check: fit a pair copula and a small vine on dependent data.
#include <atomvine/kernels.hpp>
#include <atomvine/pair.hpp>
#include <atomvine/vine.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <vector>

int main() {
    using namespace atomvine;
    std::mt19937_64 rng(42);
    std::normal_distribution<double> N;
    const std::size_t n = 5000;
    const int d = 4;
    std::vector<double> u(n * d);
    for (std::size_t i = 0; i < n; ++i) {
        double z = N(rng);
        for (int j = 0; j < d; ++j) {
            z = 0.7 * z + std::sqrt(1 - 0.49) * N(rng);
            u[i * d + j] = norm_cdf(z);
        }
    }
    auto V = Vinecop::select(u.data(), n, d);
    auto lp = V.logpdf(u.data(), n);
    double mean = 0;
    for (double x : lp) mean += x / n;
    std::printf("kernels=%s fits=%d train_ll=%.4f eval_ll=%.4f\n", kernels().name, V.candidate_fits(),
                V.train_loglik(), mean);
    // AR(1) with rho = 0.7 over 3 edges: true mean log-density ~ 3 * 0.337 = 1.01
    int fail = (mean > 0.8 && mean < 1.2) ? 0 : 1;

    // Mixed families (experimental sink4 edges), a fixed D-vine structure, thread invariance.
    VineControls mix;
    mix.family_sink4 = true;
    mix.num_threads = 1;
    const VineStructure dvine = {{{0, 1}, {1, 2}, {2, 3}}, {{0, 2, 1}, {1, 3, 2}}, {{0, 3, 1, 2}}};
    const auto A = Vinecop::select(u.data(), n, d, mix, &dvine);
    mix.num_threads = 3;
    const auto B = Vinecop::select(u.data(), n, d, mix, &dvine);
    const auto la = A.logpdf(u.data(), n), lb = B.logpdf(u.data(), n, 2);
    double mean_mix = 0;
    int sink4_edges = 0;
    for (std::size_t i = 0; i < n; ++i) {
        mean_mix += la[i] / n;
        if (la[i] != lb[i]) fail |= 2;
    }
    for (const auto& tree : A.trees())
        for (const auto& e : tree) sink4_edges += e.family == FAMILY_SINK4;
    const auto& e0 = A.trees()[0][0];
    const double h = e0.hfunc1(0.3, 0.6);
    if (!(std::fabs(e0.hinv1(0.3, h) - 0.6) < 1e-9)) fail |= 4;
    if (!(mean_mix > 0.8 && mean_mix < 1.2)) fail |= 8;
    std::printf("mixed: sink4 edges=%d npars=%.1f eval_ll=%.4f\n", sink4_edges, A.npars(), mean_mix);
    VineControls s4only;
    s4only.family_atoms8 = false;
    s4only.family_sink4 = true;
    const auto S = Vinecop::select(u.data(), n, d, s4only);
    for (const auto& e : S.trees()[0])
        if (e.family != FAMILY_SINK4) fail |= 16;
    bool threw = false;
    try {
        const VineStructure bad = {{{0, 1}, {0, 2}, {2, 3}}, {{0, 3, 1}, {1, 3, 2}}, {{0, 3, 1, 2}}};
        Vinecop::select(u.data(), n, d, s4only, &bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    if (!threw) fail |= 32;

    // Vine-gradient smoke check on a few interior points: the sum of the data gradient
    // should match a central finite difference of logpdf.
    const std::size_t m = 4;
    std::vector<double> x(m * d);
    for (std::size_t i = 0; i < m; ++i)
        for (int j = 0; j < d; ++j) x[i * d + j] = norm_cdf(-0.7 + 0.4 * j + 0.1 * i);
    auto gr = V.logpdf_grad(x.data(), m, 1, true);
    if (gr.logpdf.size() != m || gr.grad_u.size() != m * d || gr.grad_theta.empty()) {
        std::printf("vine gradient returned wrong shape\n");
        return 2;
    }
    double max_err = 0.0;
    for (int j = 0; j < d; ++j) {
        std::vector<double> xp = x, xm = x;
        const double eps = 1e-6;
        xp[j] += eps;
        xm[j] -= eps;
        auto vp = V.logpdf(xp.data(), m), vm = V.logpdf(xm.data(), m);
        double fd = 0.0;
        for (std::size_t i = 0; i < m; ++i) fd += (vp[i] - vm[i]) / (2.0 * eps);
        max_err = std::max(max_err, std::fabs(fd - gr.grad_u[j]));
    }
    std::printf("vine gradient data fd error=%.2e\n", max_err);
    if (max_err >= 1e-4) fail |= 64;

    // The tabulated path differentiates the same forward pass and must agree on fitted data.
    auto gr_table = V.logpdf_grad_table(x.data(), m, 1, true);
    double table_err = 0.0;
    for (std::size_t i = 0; i < gr_table.grad_u.size(); ++i)
        table_err = std::max(table_err, std::fabs(gr_table.grad_u[i] - gr.grad_u[i]));
    std::printf("vine table-gradient difference=%.2e\n", table_err);
    if (table_err >= 1e-4) fail |= 128;

    // The fit retains the MAP Hessian for the Laplace approximation.
    const PairCopula& pc = V.trees()[0][0].pc;
    const std::vector<double> H = pc.log_normalizer_hessian();
    bool hess_ok = H.size() == 52u * 52u && pc.nobs() == static_cast<int>(n);
    if (pc.has_hessian()) {
        const auto& Hmap = pc.hessian();
        hess_ok = hess_ok && Hmap.size() == 52u * 52u;
    }
    std::printf("pair Hessian hooks ok=%d\n", hess_ok ? 1 : 0);
    if (!hess_ok) fail |= 256;

    // The constructor validates the edge links, variable sets and conditioning sets.
    {
        auto bad_trees = A.trees();
        bad_trees[1][0].conditioning.clear();
        bool rejected = false;
        try {
            Vinecop broken(d, bad_trees);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) fail |= 512;
        auto valid = Vinecop(d, A.trees(), A.trunc_lvl());
        if (!(valid.logpdf(u.data(), n, 2) == la)) fail |= 1024;
    }
    // Pair fit: the fit info (inference) and the point features agree with the density.
    std::vector<double> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = u[i * d];
        b[i] = u[i * d + 1];
    }
    const PairCopula pc_fit = PairCopula::fit(a.data(), b.data(), n);
    const FitInfo* fi = pc_fit.fit_info();
    if (!fi || fi->n != n || fi->mhat.size() != 52 || fi->grad.size() != 52) {
        fail |= 2048;
    } else {
        if (!(std::isfinite(fi->grad_max) && fi->grad_max < 1e-3)) fail |= 4096;
        double f[52], du[52], dv[52];
        features_grad(0.3, 0.8, f, du, dv);
        double lpf = -pc_fit.log_normalizer();
        for (int p = 0; p < 52; ++p) lpf += pc_fit.parameters()[p] * f[p];
        const double err = std::fabs(lpf - pc_fit.logpdf(0.3, 0.8));
        std::printf("pair: status=%d grad_max=%.2e logpdf check=%.2e\n", fi->status, fi->grad_max,
                    err);
        if (!(err < 1e-10)) fail |= 8192;
    }
    if (fail) std::printf("FAIL code %d\n", fail);
    return fail;
}
}
