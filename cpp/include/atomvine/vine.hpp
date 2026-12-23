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
    int a = 0, b = 0;  // nodes joined, as indices into the previous tree's edges (or variables)
    int s = -1;        // index of the node shared by a and b in the tree before that; -1 in tree 0
    int var_a = 0;     // conditioned variable on the a side: the pair copula's first argument
    int var_b = 0;     // conditioned variable on the b side: the pair copula's second argument
    std::vector<int> conditioning;  // conditioning set (0-based variables), sorted
    PairCopula pc;
};

/// One step of a compiled transform plan (see Vinecop::run_plan). Slots are columns of a
/// per-block scratch array; a plan is a straight-line program over them.
struct PlanOp {
    int kind = 0;            // 0: hfunc1, 1: hfunc2, 2: hinv1, 3: hinv2
    int tree = 0, edge = 0;  // the pair copula: trees()[tree][edge].pc
    int in0 = 0, in1 = 0;    // slots of the copula's first and second argument
    int out = 0;             // slot of the result
    int out_z = 0;           // nonzero if a later step needs the result's normal score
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

    /// Run a compiled plan of h-functions and h-inverses on every row of an n x d row-major
    /// array; returns the n x d row-major result. Input column j starts in slot j (its normal
    /// score is computed if in_z[j] is nonzero); output column j is read from out_slots[j].
    /// Arguments of the four kinds, as the pair copula methods take them:
    ///   hfunc1: (u, v) -> h(v | u)   hfunc2: (u, v) -> h(u | v)
    ///   hinv1:  (u, p) -> v          hinv2:  (p, v) -> u
    /// Rows are processed in blocks on up to num_threads threads (0 = all). The plans for the
    /// (inverse) Rosenblatt transform are built in Python from the R-vine matrix.
    std::vector<double> run_plan(const std::vector<PlanOp>& ops, int nslots, const std::vector<int>& in_z,
                                 const std::vector<int>& out_slots, const double* data, std::size_t n,
                                 int num_threads = 0) const;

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
