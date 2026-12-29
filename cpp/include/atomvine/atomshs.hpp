// ATOMS-HS: a mixed Hermite + localised-spline grid minimum-information pair copula
// (experimental research preview; see docs/research/next-exponential-family.md).
//
// On an M-node normal-score grid z in [-Z, Z] with hat masses m, the node density is
//
//   D_ab = exp(alpha_a + beta_b + sum_{ij} Theta_ij e_i(z_a) e_j(z_b)
//              + sum_k gamma_k psi_k(z_a, z_b) - A),
//
// where e_1..e_q is an orthonormal parity-adapted mixed basis (the first d_herm Hermite
// modes plus q - d_herm low-roughness residuals of a cubic B-spline space, orthogonalised
// under the grid inner product), psi_k are double-centred reflected Clayton/Gumbel tail
// atoms, and alpha, beta are the Sinkhorn potentials making both margins exactly uniform:
// D m = 1 and D^T m = 1. The copula density is the bilinear interpolant of D on the
// uniform-scale grid u_a = Phi(z_a), so pdf, cdf, the h-functions and their inverses are
// closed-form piecewise polynomials (exactly as in sink4).
//
// Fitting minimises the strictly convex (after the two gauge constraints and a positive
// ridge) dual objective
//
//   F(theta) = A(theta) - m.alpha - m.beta - theta . s_nu + theta^T diag(r) theta
//
// over theta = (Theta, gamma), profiling (alpha, beta) with Sinkhorn-Newton. The data enter
// through linearly binned counts in quarters (the sink4 data path); fit_auto evaluates the
// same six (lam, power) penalty candidates as sink4 and chooses the largest
// n * mean_loglik - 2 * edf.
//
// Input contract: fit()/fit_counts() take pseudo-observations in [0, 1] (n >= 2).
// fit() rank-transforms each column to (rank + 1) / (n + 1) unless settings.rank is false,
// matching sink4; pseudo-observations pass through unchanged. Point evaluators return NaN
// for NaN arguments and clip finite arguments to [0, 1]. The Python bindings validate input
// before it reaches C++.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace atomvine::atomshs {

inline constexpr int DEFAULT_M = 65;
inline constexpr double DEFAULT_ZMAX = 4.5;
inline constexpr int DEFAULT_Q = 8;
inline constexpr int DEFAULT_D_HERM = 4;
inline constexpr int DEFAULT_NKNOTS = 17;
inline constexpr int DEFAULT_ATOMS = 8;

/// Grid, 1-D basis and tail-atom dictionary configuration (part of a copula's identity).
struct Config {
    int M = DEFAULT_M;          // grid nodes per axis (>= 5)
    double zmax = DEFAULT_ZMAX; // normal-score range [-zmax, zmax]
    int q = DEFAULT_Q;          // 1-D basis functions per axis (d_herm Hermite + r splines)
    int d_herm = DEFAULT_D_HERM; // Hermite modes (0 <= d_herm <= q)
    int n_knots = DEFAULT_NKNOTS; // breakpoints of the clamped cubic B-spline space
    int atoms = DEFAULT_ATOMS;  // tail atoms: 0, 8 (Clayton/Gumbel 2), 16 (+stronger
                                // Clayton 8 / Gumbel 5) or 24 (+weak Clayton 0.5 / Gumbel 1.2)
};

/// The six (lam, power) penalties fit_auto chooses from, from smooth to flexible.
inline constexpr double CANDIDATES[6][2] = {{3.0, 4.0}, {3.0, 3.0}, {1.0, 3.0},
                                            {3.0, 2.0}, {1.0, 2.0}, {0.3, 2.0}};

struct FitSettings {
    bool automatic = true;  // screen all candidate penalties and keep the best AIC
    double lam = 3.0;       // penalty strength (ignored when automatic)
    double power = 4.0;     // penalty power (ignored when automatic)
    Config config;
    int num_threads = 1;    // reserved (fits are deterministic on the calling thread)
    /// Rank-transform each column before binning (default); false bins as given.
    bool rank = true;
};

struct State;

/// A fitted or parameter-built ATOMS-HS pair copula. Cheap to copy (shared immutable
/// state) and safe to evaluate from many threads at once.
class Copula {
   public:
    /// The independence copula with the default basis configuration.
    Copula();

    /// Fit to n pairs (u[i], v[i]); their column ranks are used by default (see header).
    static Copula fit(const double* u, const double* v, std::size_t n, const FitSettings& settings);

    /// Fit from binned counts (M x M row-major in units of 1/16, sum = 16 * n with n >= 2;
    /// M is settings.config.M). Equivalent to fit() on the same pseudo-observations.
    static Copula fit_counts(const std::int64_t* counts, const FitSettings& settings);

    /// The copula of given parameters: q * q row-major Theta coefficients by ordered basis
    /// functions, then the A atom weights. Any parameters give a valid copula (Sinkhorn
    /// restores the exact uniform margins).
    static Copula from_parameters(const std::vector<double>& phi, const Config& config = Config{});

    /// Restore a stored copula exactly: P = diag(a) exp(S - max S) diag(b), with scaling
    /// vectors of length M. Falls back to from_parameters if the margins are not uniform
    /// to 1e-8.
    static Copula from_scaling(const std::vector<double>& phi, const std::vector<double>& a,
                               const std::vector<double>& b, const Config& config = Config{});

    double pdf(double u, double v) const;
    double logpdf(double u, double v) const;
    /// Batch evaluation: for each row i, adds/sets logpdf to lp and writes hfunc1/hfunc2
    /// to h1/h2 when non-null. One shared grid locate for all three quantities.
    void eval_batch(const double* u, const double* v, double* lp, double* h1, double* h2,
                    std::size_t n, bool add_logpdf = false) const;
    double loglik_ranks(const int* ra, const int* rb, const double* u_of, std::size_t n) const;
    double cdf(double u, double v) const;
    double hfunc1(double u, double v) const;  // P(V <= v | U = u)
    double hfunc2(double u, double v) const;  // P(U <= u | V = v)
    double hinv1(double u, double p) const;   // v with hfunc1(u, v) = p
    double hinv2(double p, double v) const;   // u with hfunc2(u, v) = p

    /// Exact D4 symmetry transforms without refitting (u1/u2 reflections and swap).
    /// axis = 0 reflects u1, axis = 1 reflects u2.
    Copula reflected(int axis) const;
    Copula transposed() const;

    std::vector<double> parameters() const;  // q*q + A values
    std::vector<double> scaling_a() const;   // M values
    std::vector<double> scaling_b() const;   // M values
    /// max |row or column sum of P - m| / m: distance of the grid margins from uniform.
    double margin_error() const;

    bool fitted() const;
    bool is_independence() const;  // parameters are all exactly zero
    int npars() const;             // q*q + effective atom count
    Config config() const;
    double lam() const;            // chosen penalty (NaN if not fitted)
    double power() const;          // chosen penalty power (NaN if not fitted)
    double edf() const;            // effective degrees of freedom (NaN if not fitted)
    double loglik() const;         // n * binned mean log-likelihood (NaN if not fitted)
    double objective() const;      // penalised dual objective at the optimum
    double grad_inf() const;       // max |gradient| at the optimum
    int nobs() const;              // observations of the fit (0 if not fitted)
    int iterations() const;        // Newton iterations
    int sinkhorn_sweeps() const;   // Sinkhorn sweeps over all Newton iterations

    // Basis/grid diagnostics (mainly for tests and ablation).
    std::vector<double> basis_rho() const;        // q roughness scores in ordered basis
    std::vector<double> reflection_signs() const; // q entries +1 (even) / -1 (odd)
    std::vector<double> basis_E() const;          // q x M row-major values at grid nodes
    std::vector<double> grid_z() const;
    std::vector<double> grid_u() const;
    std::vector<double> grid_m() const;

   private:
    explicit Copula(std::shared_ptr<const State> s) : s_(std::move(s)) {}
    std::shared_ptr<const State> s_;
};

}  // namespace atomvine::atomshs
