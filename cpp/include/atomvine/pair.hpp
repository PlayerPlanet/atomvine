// The ATOMS8 pair copula: an exponential family on the unit square,
//
//   log c(u, v) = sum_{1 <= j+k <= 8} theta_jk He_j(z_u) He_k(z_v)
//               + sum_{a=1..8} beta_a f_a(u, v)  -  A(theta),
//
// where z = Phi^{-1}(u), He are orthonormal Hermite polynomials, and f_a are the
// standardised log-densities of Clayton(2) and Gumbel(2) copulas reflected into all four
// corners ("atoms"). Fitting is a concave maximum-likelihood problem: the data enter only
// through 52 feature means, and damped Newton steps use a 48 x 48 Gauss-Legendre grid in
// normal-score space for A(theta) and its derivatives.
#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <vector>

namespace atomvine {

inline constexpr int DEG = 8;     // total Hermite degree
inline constexpr int NH = 9;      // Hermite polynomials He_0..He_8
inline constexpr int NQ = 48;     // quadrature nodes per axis
inline constexpr int NATOM = 8;   // corner atoms
inline constexpr int MH = 256;    // h-function table resolution per axis
inline constexpr double ZCLIP = 3.5;
inline constexpr double RIDGE = 1e-6;
inline constexpr double BQ = 6.0;  // quadrature on z in [-BQ, BQ]

double norm_cdf(double z);
double norm_quantile(double u);  // inverse of norm_cdf, input clamped to [1e-12, 1 - 1e-12]

/// Model constants shared by every fit (built once; read-only and thread-safe afterwards).
struct Model {
    int P0 = 0;  // Hermite tensor features (44)
    int PF = 0;  // all features (52)
    int NG = NQ * NQ;
    std::vector<int> ij, ik;
    std::vector<double> W;      // quadrature weights
    std::vector<double> PhiD;   // NG x PF feature grid
    std::vector<float> PhiF;    // NG x PP padded float copy
    double amu[NATOM]{}, asd[NATOM]{};
    double ulo = 0, uhi = 1;
    std::vector<double> gz, gHg;  // h-table grid: z values and Hermite features (MH x NH)
    std::vector<float> gAtom;     // MH*MH x NATOM standardised atoms on the h-table grid

    static const Model& get();
};

/// Raw (unstandardised) atom log-densities at (u, v).
void atom_values(double u, double v, double* out);

struct FitOptions {
    int max_iter = 50;
    double grad_tol = 1e-6;
    /// Gaussian-prior penalty: parameter p gets (penalty / n) * w_p * theta_p^2 added to the
    /// mean negative log-likelihood, with w_p = (j + k)^penalty_power for the Hermite term
    /// He_j He_k and w_p = atom_weight for a tail atom. The penalty fades as n grows.
    /// Defaults chosen by benchmarks/tune_penalty.py on copulas and seeds disjoint from the
    /// benchmark suite.
    double penalty = 3.0;
    double penalty_power = 3.0;
    double atom_weight = 1.0;
};

class PairCopula {
public:
    PairCopula() = default;
    /// Rebuild from stored parameters (52 natural parameters and the log-normaliser).
    PairCopula(std::vector<double> theta, double log_normalizer);
    PairCopula(const PairCopula& o);
    PairCopula(PairCopula&& o) noexcept;
    PairCopula& operator=(const PairCopula& o);
    PairCopula& operator=(PairCopula&& o) noexcept;

    /// Fit to n pseudo-observations. z arrays are Phi^{-1} of u and v; pass nullptr to compute.
    static PairCopula fit(const double* u, const double* v, std::size_t n,
                          const double* zu = nullptr, const double* zv = nullptr,
                          const FitOptions& opts = {});

    /// Fit from ranks: observation i has u = u_of[ra[i]], z_u = z_of[ra[i]] (likewise v).
    /// Used by the vine, where every column lives on the same rank grid.
    static PairCopula fit_ranks(const int* ra, const int* rb, std::size_t n, const double* u_of,
                                const double* z_of, const FitOptions& opts = {});

    double logpdf(double u, double v) const;
    double logpdf_z(double u, double v, double zu, double zv) const;
    /// h(v | u) = P(V <= v | U = u)  (pyvinecopulib's hfunc1).
    double hfunc1(double u, double v) const;
    /// h(u | v) = P(U <= u | V = v)  (pyvinecopulib's hfunc2).
    double hfunc2(double u, double v) const;
    /// Inverse of hfunc1 in v: returns v with hfunc1(u, v) = p.
    double hinv1(double u, double p) const;
    /// Inverse of hfunc2 in u: returns u with hfunc2(u, v) = p.
    double hinv2(double p, double v) const;
    /// C(u, v), from the tabulated density.
    double cdf(double u, double v) const;

    const std::vector<double>& parameters() const { return theta_; }
    double log_normalizer() const { return A_; }
    /// Mean log-likelihood on the fitting data (0 if not fitted here).
    double mean_loglik() const { return ll_; }
    int iterations() const { return iters_; }
    /// Effective degrees of freedom of the penalised fit, tr((H + 2R)^{-1} H) with H the
    /// Fisher information and R the ridge (0 if not fitted here). Used by AIC and BIC.
    double edf() const { return edf_; }
    /// True for the independence copula (all parameters zero).
    bool is_independence() const { return indep_; }
    int npars() const { return indep_ ? 0 : static_cast<int>(theta_.size()); }

    /// Density tabulated on the MH x MH midpoint grid (row = u index, column = v index).
    const std::vector<double>& density_grid() const;

    /// Build the h-function tables now (otherwise built on first use; safe from any thread).
    void prepare() const { tables(); }

private:
    struct Tables {
        std::vector<double> dens, hv_given_u, hu_given_v, cdf;
    };
    const Tables& tables() const;
    template <class Access>
    static PairCopula fit_impl(std::size_t n, const Access& get, const FitOptions& opts);

    std::vector<double> theta_;
    double A_ = 0.0, ll_ = 0.0, edf_ = 0.0;
    int iters_ = 0;
    bool indep_ = false;
    // h-function tables, built once on first use and read-only afterwards. tables_ owns them;
    // tables_ptr_ is what readers load, because loading an atomic raw pointer is free, while
    // std::atomic_load on a shared_ptr takes a lock and contends across threads.
    mutable std::shared_ptr<const Tables> tables_;
    mutable std::atomic<const Tables*> tables_ptr_{nullptr};
};

/// Linear interpolation of a cumulative table along `run`, across neighbouring `cond` columns.
double table_eval(const std::vector<double>& H, double run, double cond);

}  // namespace atomvine
