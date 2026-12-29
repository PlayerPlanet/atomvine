// Regular vine copulas built from ATOMS8 pair copulas, optionally mixed with sink4 pair
// copulas (experimental).
//
// Structure selection follows Dissmann et al. (2013): tree by tree, every admissible pair
// (proximity condition) is fitted and a maximum spanning tree is chosen with the fitted
// log-likelihood as edge weight. Pseudo-observations are re-ranked after every
// h-transform, so all columns stay on the grid i / (n + 1). Every pair-copula fit, of
// either family, therefore sees exact pseudo-observations.
#pragma once

#include <atomvine/pair.hpp>
#include <atomvine/sink4.hpp>

#include <cstddef>
#include <functional>
#include <vector>

namespace atomvine {

/// Pair-copula families a vine edge can hold. The independence copula is the ATOMS8 copula
/// with all parameters zero.
enum Family : int { FAMILY_ATOMS8 = 0, FAMILY_SINK4 = 1 };

struct VineControls {
    int trunc_lvl = -1;   // number of trees to fit; -1 = all (d - 1)
    int num_threads = 0;  // 0 = all hardware threads
    // Per-edge selection criterion. It chooses between the candidate families (when more than
    // one is allowed) and then between the chosen fit and independence: 0 = log-likelihood
    // (never independence), 1 = AIC (independence if n * loglik <= edf), 2 = BIC
    // (n * loglik <= edf * log(n) / 2), with edf each fit's effective degrees of freedom.
    int indep_criterion = 1;
    FitOptions fit;
    // Families each edge may use; at least one must be set. The default is ATOMS8 only.
    bool family_atoms8 = true;
    bool family_sink4 = false;
    // Settings of sink4 edge fits. num_threads is ignored: edges are fitted in parallel instead,
    // one thread each, so results do not depend on the thread count.
    sink4::FitSettings sink4;
};

/// A fixed vine structure: for each tree, its edges as {x, y, conditioning...} (0-based
/// variables, conditioning in any order). Trees must be listed from the first; select() fits
/// exactly these edges instead of choosing spanning trees.
using VineStructure = std::vector<std::vector<std::vector<int>>>;

struct VineEdge {
    int a = 0, b = 0;  // nodes joined, as indices into the previous tree's edges (or variables)
    int s = -1;        // index of the node shared by a and b in the tree before that; -1 in tree 0
    int var_a = 0;     // conditioned variable on the a side: the pair copula's first argument
    int var_b = 0;     // conditioned variable on the b side: the pair copula's second argument
    std::vector<int> conditioning;  // conditioning set (0-based variables), sorted
    int family = FAMILY_ATOMS8;     // which of pc / s4 is the edge's copula
    PairCopula pc;                  // the copula if family == FAMILY_ATOMS8
    sink4::Copula s4;               // the copula if family == FAMILY_SINK4
    double s4_edf = 0.0;            // sink4: effective degrees of freedom of the fit
    double s4_mean_loglik = 0.0;    // sink4: mean log-likelihood at the training pseudo-observations

    double logpdf(double u, double v) const {
        return family == FAMILY_SINK4 ? s4.logpdf(u, v) : pc.logpdf(u, v);
    }
    double logpdf_z(double u, double v, double zu, double zv) const {
        return family == FAMILY_SINK4 ? s4.logpdf(u, v) : pc.logpdf_z(u, v, zu, zv);
    }
    double hfunc1(double u, double v) const {  // h(v | u)
        return family == FAMILY_SINK4 ? s4.hfunc1(u, v) : pc.hfunc1(u, v);
    }
    double hfunc1_z(double u, double v, double zu, double zv) const {  // h(v | u)
        return family == FAMILY_SINK4 ? s4.hfunc1(u, v) : pc.hfunc1_z(u, v, zu, zv);
    }
    double hfunc2(double u, double v) const {  // h(u | v)
        return family == FAMILY_SINK4 ? s4.hfunc2(u, v) : pc.hfunc2(u, v);
    }
    double hfunc2_z(double u, double v, double zu, double zv) const {  // h(u | v)
        return family == FAMILY_SINK4 ? s4.hfunc2(u, v) : pc.hfunc2_z(u, v, zu, zv);
    }
    double hinv1(double u, double p) const {
        return family == FAMILY_SINK4 ? s4.hinv1(u, p) : pc.hinv1(u, p);
    }
    double hinv2(double p, double v) const {
        return family == FAMILY_SINK4 ? s4.hinv2(p, v) : pc.hinv2(p, v);
    }
    /// Build lazily built evaluation tables now (ATOMS8 h-tables; sink4 needs none).
    void prepare() const {
        if (family != FAMILY_SINK4) pc.prepare();
    }
    double mean_loglik() const { return family == FAMILY_SINK4 ? s4_mean_loglik : pc.mean_loglik(); }
    double edf() const { return family == FAMILY_SINK4 ? s4_edf : pc.edf(); }
    bool is_independence() const { return family != FAMILY_SINK4 && pc.is_independence(); }
    /// Parameters counted by the vine's AIC/BIC: 52 for a non-independence ATOMS8 copula (as
    /// before), the effective degrees of freedom for sink4.
    double npars() const { return family == FAMILY_SINK4 ? s4_edf : static_cast<double>(pc.npars()); }
};

struct StructureFitBatch;
/// Result of Vinecop::logpdf_grad: row log-densities, parameter gradients per edge and,
/// when requested, the gradient with respect to the uniform inputs.
struct VineGradResult {
    std::vector<double> logpdf;      // m values
    // Concatenated tree by tree in trees() order, each edge contributes Model::get().PF = 52
    // values. Independent and truncated edges keep zeros.
    std::vector<double> grad_theta;
    std::vector<double> grad_u;      // m x d row-major, empty unless wrt_data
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
    /// With a structure, fit the pair copulas of that structure instead of selecting one.
    static Vinecop select(const double* data, std::size_t n, int d, const VineControls& controls = {},
                          const VineStructure* structure = nullptr);

    /// Fit several fixed structures on the same training data in parallel (across structures).
    /// Tree-1 pair fits are shared through a cache (only pairs used by a candidate are fitted)
    /// and each structure is fitted single-threaded. If validation is non-null, losses holds the
    /// n_val x M matrix of per-observation negative log-densities (row-major, losses[i * M + m])
    /// of the training fits on validation data. Results do not depend on controls.num_threads.
    static StructureFitBatch fit_structures(const double* data, std::size_t n, int d,
                                            const std::vector<VineStructure>& structures,
                                            const VineControls& controls,
                                            const double* validation = nullptr,
                                            std::size_t n_val = 0);

    /// Loss-only variant of fit_structures: fits every candidate structure on the training
    /// data and returns only the n_val x M validation NLL matrix (row-major, losses[i * M + m]
    /// = -logpdf of validation row i under candidate m). Candidate vines are discarded as soon
    /// as their losses are accumulated, so search callers do not retain M fitted vines.
    static std::vector<double> fit_structures_losses(const double* data, std::size_t n, int d,
                                                     const std::vector<VineStructure>& structures,
                                                     const VineControls& controls,
                                                     const double* validation = nullptr,
                                                     std::size_t n_val = 0);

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
    /// Parameters for AIC/BIC: the sum of VineEdge::npars over the fitted trees.
    double npars() const;

   private:
    static StructureFitBatch fit_structures_impl(const double* data, std::size_t n, int d,
                                                 const std::vector<VineStructure>& structures,
                                                 const VineControls& controls,
                                                 const double* validation, std::size_t n_val,
                                                 bool keep_vines);

    int d_ = 0;
    int trunc_lvl_ = 0;
    std::vector<std::vector<VineEdge>> trees_;
    double train_ll_ = 0.0;
    int fits_ = 0, iters_ = 0;
};

/// Output of Vinecop::fit_structures: one fitted vine per structure, plus the optional
/// validation NLL matrix (n_val x structures.size(), row-major).
struct StructureFitBatch {
    std::vector<Vinecop> vines;
    std::vector<double> losses;
};

/// Run fn(i) for i in [0, n) on up to num_threads threads (0 = hardware concurrency).
void parallel_for(int n, int num_threads, const std::function<void(int)>& fn);

}  // namespace atomvine
