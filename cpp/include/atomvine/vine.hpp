// Regular vine copulas built from ATOMS8 pair copulas.
//
// Structure selection follows Dissmann et al. (2013): tree by tree, every admissible pair
// (proximity condition) is fitted and a maximum spanning tree is chosen with the fitted
// log-likelihood as edge weight. Pseudo-observations are re-ranked after every
// h-transform, so all columns stay on the grid i / (n + 1).
#pragma once

#include <atomvine/pair.hpp>

#include <cstddef>
#include <functional>
#include <vector>

namespace atomvine {

struct VineControls {
    int trunc_lvl = -1;   // number of trees to fit; -1 = all (d - 1)
    int num_threads = 0;  // 0 = all hardware threads
    // Per-edge choice between the fitted copula and independence: 0 = always keep the fit,
    // 1 = AIC (independence if n * loglik <= edf), 2 = BIC (n * loglik <= edf * log(n) / 2).
    int indep_criterion = 1;
    FitOptions fit;
};

struct VineEdge {
    int a = 0, b = 0;   // nodes joined, as indices into the previous tree's edges (or variables)
    int s = -1;         // index of the node shared by a and b in the tree before that; -1 in tree 0
    int var_a = 0;      // conditioned variable on the a side: the pair copula's first argument
    int var_b = 0;      // conditioned variable on the b side: the pair copula's second argument
    std::vector<int> conditioning;  // conditioning set (0-based variables), sorted
    PairCopula pc;
};

/// Result of Vinecop::logpdf_grad: row log-densities, parameter gradients per edge and,
/// when requested, the gradient with respect to the uniform inputs.
struct VineGradResult {
    std::vector<double> logpdf;      // m values
    // Concatenated tree by tree in trees() order, each edge contributes Model::get().PF = 52
    // values. Independent and truncated edges keep zeros.
    std::vector<double> grad_theta;
    std::vector<double> grad_u;      // m x d row-major, empty unless wrt_data
};

class Vinecop {
public:
    Vinecop() = default;
    /// Rebuild from stored trees (e.g. after deserialisation). Validates the edge links.
    /// Trees at index >= trunc_lvl are treated as independence (-1 = none truncated).
    Vinecop(int dim, std::vector<std::vector<VineEdge>> trees, int trunc_lvl = -1);

    /// Select structure and fit all pair copulas. data: n x d row-major pseudo-observations.
    static Vinecop select(const double* data, std::size_t n, int d, const VineControls& controls = {});

    /// Log-density of each row of an m x d row-major array.
    std::vector<double> logpdf(const double* data, std::size_t m, int num_threads = 0) const;

    /// Log-density of each row and its gradient with respect to the pair-copula parameters
    /// (per edge, in trees() order) and optionally the uniform inputs. Uses the exact
    /// (quadrature) h-function gradients for the reverse pass, so the cost per edge and point
    /// is two exact h-gradient evaluations.
    VineGradResult logpdf_grad(const double* data, std::size_t m, int num_threads = 0,
                               bool wrt_data = false) const;

    /// Fast path for the gradient with respect to the uniform inputs only: evaluates and
    /// differentiates the tabulated h-functions (as Vinecop::logpdf does), so it is O(E n)
    /// per evaluation once the tables are built. grad_theta is left empty.
    VineGradResult logpdf_grad_table(const double* data, std::size_t m, int num_threads = 0,
                                     bool wrt_data = true) const;

    int dim() const { return d_; }
    /// Number of fitted trees; the remaining trees hold independence copulas.
    int trunc_lvl() const { return trunc_lvl_; }
    const std::vector<std::vector<VineEdge>>& trees() const { return trees_; }
    /// Mean training log-likelihood (sum over edges of each edge's mean log-likelihood).
    double train_loglik() const { return train_ll_; }
    int candidate_fits() const { return fits_; }
    int newton_iterations() const { return iters_; }
    int npars() const;

private:
    int d_ = 0;
    int trunc_lvl_ = 0;
    std::vector<std::vector<VineEdge>> trees_;
    double train_ll_ = 0.0;
    int fits_ = 0, iters_ = 0;
};

/// Run fn(i) for i in [0, n) on up to num_threads threads (0 = hardware concurrency).
void parallel_for(int n, int num_threads, const std::function<void(int)>& fn);

}  // namespace atomvine
