// Minimal C++ check: fit a pair copula and a small vine on dependent data.
#include <atomvine/kernels.hpp>
#include <atomvine/pair.hpp>
#include <atomvine/vine.hpp>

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
    if (!(mean > 0.8 && mean < 1.2)) return 1;

    // Pair fit: the fit info (inference) and the point features agree with the density.
    std::vector<double> a(n), b(n);
    for (std::size_t i = 0; i < n; ++i) {
        a[i] = u[i * d];
        b[i] = u[i * d + 1];
    }
    const PairCopula pc = PairCopula::fit(a.data(), b.data(), n);
    const FitInfo* fi = pc.fit_info();
    if (!fi || fi->n != n || fi->mhat.size() != 52 || fi->grad.size() != 52) return 2;
    if (!(std::isfinite(fi->grad_max) && fi->grad_max < 1e-3)) return 3;
    double f[52], du[52], dv[52];
    features_grad(0.3, 0.8, f, du, dv);
    double lpf = -pc.log_normalizer();
    for (int p = 0; p < 52; ++p) lpf += pc.parameters()[p] * f[p];
    const double err = std::fabs(lpf - pc.logpdf(0.3, 0.8));
    std::printf("pair: status=%d grad_max=%.2e logpdf check=%.2e\n", fi->status, fi->grad_max, err);
    return err < 1e-10 ? 0 : 4;
}
