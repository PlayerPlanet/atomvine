// Minimal C++ check of the sink4 copula: fit, uniform margins, h/hinv round trip, input contract,
// and agreement of the portable and AVX2 kernels.
#include <atomvine/kernels.hpp>
#include <atomvine/pair.hpp>
#include <atomvine/sink4.hpp>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

}  // namespace

int main() {
    using namespace atomvine;
    std::mt19937_64 rng(7);
    std::normal_distribution<double> N;
    const std::size_t n = 4000;
    std::vector<double> u(n), v(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double z1 = N(rng), z2 = 0.6 * z1 + 0.8 * N(rng);
        u[i] = norm_cdf(z1);
        v[i] = norm_cdf(z2);
    }
    sink4::FitSettings fixed;
    fixed.automatic = false;
    const auto c = sink4::Copula::fit(u.data(), v.data(), n, fixed);
    double ll = 0.0;
    for (std::size_t i = 0; i < n; ++i) ll += c.logpdf(u[i], v[i]) / n;
    std::printf("kernels=%s iters=%d edf=%.2f mean_ll=%.4f margin_err=%.2e\n", kernels().name, c.iterations(),
                c.edf(), ll, c.margin_error());
    // Gaussian copula with rho = 0.6: mean log-density -0.5 log(1 - 0.36) = 0.223
    check(ll > 0.18 && ll < 0.27, "mean log-likelihood");
    check(c.margin_error() < 1e-8, "margins uniform");
    double worst = 0.0;
    for (double x : {0.0, 0.001, 0.2, 0.5, 0.77, 0.999, 1.0}) {
        worst = std::fmax(worst, std::fabs(c.cdf(x, 1.0) - x));
        worst = std::fmax(worst, std::fabs(c.cdf(1.0, x) - x));
        worst = std::fmax(worst, std::fabs(c.hfunc1(x, 1.0) - 1.0));
        for (double p : {0.01, 0.3, 0.9}) {
            worst = std::fmax(worst, std::fabs(c.hfunc1(x, c.hinv1(x, p)) - p));
            worst = std::fmax(worst, std::fabs(c.hfunc2(c.hinv2(p, x), x) - p));
        }
    }
    check(worst < 1e-8, "cdf margins and h/hinv round trip");

    const double nan = std::numeric_limits<double>::quiet_NaN();
    check(std::isnan(c.pdf(nan, 0.5)) && std::isnan(c.hfunc1(0.5, nan)) && std::isnan(c.hinv2(nan, 0.5)) &&
              std::isnan(c.cdf(0.5, nan)),
          "NaN propagates");
    u[3] = nan;
    bool threw = false;
    try {
        sink4::Copula::fit(u.data(), v.data(), n, fixed);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    check(threw, "fit rejects NaN");
    u[3] = 0.5;

    // Binning from ranks (RankBins) must reproduce fit() on the same pseudo-observations,
    // and fit_counts must reproduce the fit from binned counts.
    {
        const std::size_t nr = 500;
        std::vector<double> ur(nr), vr(nr);
        for (std::size_t i = 0; i < nr; ++i) {
            ur[i] = static_cast<double>(i + 1) / static_cast<double>(nr + 1);
            vr[i] = static_cast<double>((i * 37) % nr + 1) / static_cast<double>(nr + 1);
        }
        std::vector<int> ra(nr), rb(nr);
        std::vector<double> su(ur), sv(vr);
        std::vector<std::size_t> oi(nr);
        for (std::size_t i = 0; i < nr; ++i) oi[i] = i;
        std::sort(oi.begin(), oi.end(), [&](std::size_t a, std::size_t b) { return ur[a] < ur[b]; });
        for (std::size_t r = 0; r < nr; ++r) ra[oi[r]] = static_cast<int>(r);
        std::sort(oi.begin(), oi.end(), [&](std::size_t a, std::size_t b) { return vr[a] < vr[b]; });
        for (std::size_t r = 0; r < nr; ++r) rb[oi[r]] = static_cast<int>(r);
        // Rebuild sorted pseudo-observations from the ranks.
        for (std::size_t i = 0; i < nr; ++i) {
            su[i] = static_cast<double>(ra[i] + 1) / static_cast<double>(nr + 1);
            sv[i] = static_cast<double>(rb[i] + 1) / static_cast<double>(nr + 1);
        }
        const auto direct = sink4::Copula::fit(su.data(), sv.data(), nr, fixed);
        sink4::RankBins bins(nr);
        std::vector<std::int64_t> counts(sink4::M * sink4::M);
        bins.counts(ra.data(), rb.data(), nr, counts.data());
        const auto binned = sink4::Copula::fit_counts(counts.data(), fixed);
        check(direct.edf() == binned.edf(), "RankBins/fit_counts edf matches direct fit");
        double diff = 0.0;
        for (double x : {0.05, 0.3, 0.7, 0.95})
            for (double y : {0.05, 0.3, 0.7, 0.95})
                diff = std::fmax(diff, std::fabs(direct.logpdf(x, y) - binned.logpdf(x, y)));
        check(diff == 0.0, "RankBins/fit_counts logpdf matches direct fit");
        counts[0] = 1;  // total no longer a multiple of 16
        bool bad = false;
        try {
            sink4::Copula::fit_counts(counts.data(), fixed);
        } catch (const std::invalid_argument&) {
            bad = true;
        }
        check(bad, "fit_counts rejects malformed counts");
    }

    if (set_kernels("avx2")) {
        const auto a = sink4::Copula::fit(u.data(), v.data(), n, fixed);
        set_kernels("generic");
        const auto g = sink4::Copula::fit(u.data(), v.data(), n, fixed);
        double d = 0.0;
        for (double x : {0.05, 0.5, 0.95})
            for (double y : {0.05, 0.5, 0.95}) d = std::fmax(d, std::fabs(a.logpdf(x, y) - g.logpdf(x, y)));
        std::printf("avx2 vs generic: max |dlogpdf| = %.2e\n", d);
        check(d < 1e-6, "avx2 and generic kernels agree");
    }
    return failures == 0 ? 0 : 1;
}
