// Minimal C++ check: fit a pair copula and a small vine on dependent data.
#include <atomvine/kernels.hpp>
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
    return (mean > 0.8 && mean < 1.2) ? 0 : 1;
}
