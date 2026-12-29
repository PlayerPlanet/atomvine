// sink4: a grid minimum-information pair copula (experimental research preview).
//
// On an M = 61 node grid in normal scores (z in [-3.6, 3.6]) the node probabilities are
//
//   P_ab = exp(alpha_a + beta_b + S_ab),   S = E^T Theta E + sum_k gamma_k F_k,
//
// where E holds Ke = 12 Demmler-Reinsch basis functions of a binomial-bump spline space, F_k
// are the eight tail atoms of ATOMS8 at the nodes, and alpha, beta are the Sinkhorn potentials
// that make both margins exactly uniform (Bedford, Daneshkhah and Wilson 2016,
// arXiv:1210.7485). The density is the bilinear interpolant of D = P / (m m^T), so pdf, cdf,
// the h-functions and their inverses are closed-form piecewise polynomials.
//
// The fit is penalised Sinkhorn-Newton with profiled margins: it sees the data only through
// the M x M matrix of linearly binned counts. A fixed-penalty fit follows the recovered numpy
// prototype (research/sink4 on the research/sink4 branch) operation by operation. fit_auto
// evaluates six (lam, q) penalties: the smooth candidate follows the exact Newton path, the
// others warm-start in a deterministic chain with lagged-Hessian (chord) steps and a cheap
// effective-df screen, and the winner (and anything within a small AIC margin) is verified by
// an exact fit, so stored results agree with the fixed-penalty path bit for bit.
//
// Input contract: the fitting and evaluation entry points take pseudo-observations in [0, 1].
// fit() throws std::invalid_argument for NaN, infinite or out-of-range input and for fewer
// than two observations. It fits the copula of the column ranks: pseudo-observations
// (rank + 1) / (n + 1) pass through unchanged, other data are rank-transformed first. The point-wise
// evaluators return NaN for a NaN argument and clip finite arguments to [0, 1]; the Python bindings reject
// such input before it gets here.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace atomvine::sink4 {

inline constexpr int M = 61;                   // grid nodes per axis
inline constexpr double ZMAX = 3.6;            // normal-score range of the grid
inline constexpr int KE = 12;                  // Demmler-Reinsch basis functions
inline constexpr int NATOMS = 8;               // tail atoms
inline constexpr int NPHI = KE * KE + NATOMS;  // 152 natural parameters

/// The six (lam, q) penalties fit_auto chooses from, from smooth to flexible.
inline constexpr double CANDIDATES[6][2] = {{3.0, 4.0}, {3.0, 3.0}, {1.0, 3.0},
                                            {3.0, 2.0}, {1.0, 2.0}, {0.3, 2.0}};

struct FitSettings {
    bool automatic = true;  // screen all candidate penalties and keep the best AIC
    double lam = 3.0;       // penalty strength (ignored when automatic)
    double q = 4.0;         // penalty power (ignored when automatic)
    bool atoms = true;      // false pins the tail-atom weights at zero
    int num_threads = 1;    // reserved (deterministic fits run on the calling thread)
    /// Rank-transform each column before binning (the default; see the input contract above).
    /// false bins the data as given. That is only correct for data whose margins are exactly
    /// uniform on the grid; it exists to measure the effect of the rank step
    /// (benchmarks/sink4_rank_step.py) and is not exposed in the Python API.
    bool rank = true;
};

struct State;  // fitted tables, defined in sink4.cpp

/// Precomputed linear-binning lookup for pseudo-observations (r + 1) / (n + 1),
/// r = 0..n-1. The vine builder bins many rank pairs with the same n; this avoids a rank
/// transform and per-observation grid lookup for every candidate edge.
class RankBins {
   public:
    explicit RankBins(std::size_t n);
    /// Build M x M counts in units of 1/16 from ranks ra[i], rb[i] in [0, n).
    void counts(const int* ra, const int* rb, std::size_t n, std::int64_t* out) const;

   private:
    std::vector<std::uint8_t> idx0_, idx1_, wt0_, wt1_;
};

/// A sink4 copula. Cheap to copy (shared immutable state) and safe to evaluate from many
/// threads at once.
class Copula {
   public:
    /// The independence copula (shares one immutable state, so it is cheap to construct).
    Copula();

    /// Fit to n pairs (u[i], v[i]) (their ranks, see above).
    static Copula fit(const double* u, const double* v, std::size_t n, const FitSettings& settings);

    /// Fit to n interleaved pairs (u[2i], v[2i]); same as fit() on separate columns.
    static Copula fit_interleaved(const double* uv, std::size_t n, const FitSettings& settings);

    /// Fit from binned counts (M x M, units of 1/16, sum = 16 * n with n >= 2), as built by
    /// RankBins. Equivalent to fit() on the same pseudo-observations.
    static Copula fit_counts(const std::int64_t* counts, const FitSettings& settings);

    /// The copula of given parameters (KE * KE row-major Theta, then the NATOMS atom weights).
    /// Any parameters give a valid copula: Sinkhorn restores the uniform margins.
    static Copula from_parameters(const std::vector<double>& phi);

    /// Restore a stored copula exactly: P = diag(a) exp(S - max S) diag(b) with the stored
    /// scaling vectors (each of length M). Falls back to Sinkhorn if they do not give uniform
    /// margins to 1e-8.
    static Copula from_scaling(const std::vector<double>& phi, const std::vector<double>& a,
                               const std::vector<double>& b);

    double pdf(double u, double v) const;
    double logpdf(double u, double v) const;
    /// Batch evaluation: for each row i, adds logpdf(u[i], v[i]) to lp[i] (or sets it when
    /// add_logpdf is false) and writes hfunc1/hfunc2 to h1/h2 when non-null. One shared grid
    /// locate for all three quantities.
    void eval_batch(const double* u, const double* v, double* lp, double* h1, double* h2,
                    std::size_t n, bool add_logpdf = false) const;
    /// Sum of logpdf(u_of[ra[i]], u_of[rb[i]]) over i in order (for a vine's rank columns).
    double loglik_ranks(const int* ra, const int* rb, const double* u_of, std::size_t n) const;
    /// Sum of logpdf(uv[2i], uv[2i + 1]) over interleaved pairs, without materializing a vector.
    double sum_logpdf(const double* uv, std::size_t n) const;
    double cdf(double u, double v) const;
    /// Batch cdf / h-inverse over interleaved pairs, fetching lazily built tables once.
    void cdf_batch(const double* uv, double* out, std::size_t n) const;
    void hinv2_batch(const double* pv, double* out, std::size_t n) const;
    double hfunc1(double u, double v) const;  // P(V <= v | U = u)
    double hfunc2(double u, double v) const;  // P(U <= u | V = v)
    double hinv1(double u, double p) const;   // v with hfunc1(u, v) = p
    double hinv2(double p, double v) const;   // u with hfunc2(u, v) = p

    std::vector<double> parameters() const;  // NPHI values
    std::vector<double> scaling_a() const;   // M values
    std::vector<double> scaling_b() const;   // M values
    /// max |row or column sum of P - m| / m: how far the margins are from exactly uniform.
    double margin_error() const;

    bool fitted() const;
    double lam() const;           // chosen penalty (NaN if not fitted)
    double q() const;             // chosen penalty power (NaN if not fitted)
    double edf() const;           // effective degrees of freedom (NaN if not fitted)
    double loglik() const;        // n * mean log-likelihood of the binned data (NaN if not fitted)
    double objective() const;     // penalised objective at the optimum (NaN if not fitted)
    double grad_inf() const;      // max |gradient| at the optimum (NaN if not fitted)
    int nobs() const;             // observations of the fit (0 if not fitted)
    int iterations() const;       // Newton iterations
    int sinkhorn_sweeps() const;  // Sinkhorn sweeps over all Newton iterations

   private:
    explicit Copula(std::shared_ptr<const State> s) : s_(std::move(s)) {}
    std::shared_ptr<const State> s_;
};

}  // namespace atomvine::sink4
