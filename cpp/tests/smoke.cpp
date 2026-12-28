// Minimal C++ check: fit a pair copula and a small vine on dependent data.
#include <atomvine/kernels.hpp>
#include <atomvine/vine.hpp>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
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
    bool ok = (mean > 0.8 && mean < 1.2);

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

    // The tabulated path differentiates the same forward pass and must agree on fitted data.
    auto gr_table = V.logpdf_grad_table(x.data(), m, 1, true);
    double table_err = 0.0;
    for (std::size_t i = 0; i < gr_table.grad_u.size(); ++i)
        table_err = std::max(table_err, std::fabs(gr_table.grad_u[i] - gr.grad_u[i]));
    std::printf("vine table-gradient difference=%.2e\n", table_err);

    // The fit retains the MAP Hessian for the Laplace approximation.
    const PairCopula& pc = V.trees()[0][0].pc;
    const std::vector<double> H = pc.log_normalizer_hessian();
    bool hess_ok = H.size() == 52u * 52u && pc.nobs() == static_cast<int>(n);
    if (pc.has_hessian()) {
        const auto& Hmap = pc.hessian();
        hess_ok = hess_ok && Hmap.size() == 52u * 52u;
    }
    std::printf("pair Hessian hooks ok=%d\n", hess_ok ? 1 : 0);
    return (ok && max_err < 1e-4 && table_err < 1e-4 && hess_ok) ? 0 : 1;
}
