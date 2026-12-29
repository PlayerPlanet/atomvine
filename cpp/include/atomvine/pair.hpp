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

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

namespace atomvine {

inline constexpr int DEG = 8;    // total Hermite degree
inline constexpr int NH = 9;     // Hermite polynomials He_0..He_8
inline constexpr int NQ = 48;    // quadrature nodes per axis
inline constexpr int NATOM = 8;  // corner atoms
inline constexpr int NPARS = 52; // Hermite tensor terms (44) plus corner atoms (8)
inline constexpr int MH = 256;   // density_grid() resolution per axis (cell midpoints)
// h-function tables live on a grid in normal-score space over [-ZCLIP, ZCLIP] on both axes:
// HT_COND intervals in the conditioning score, HT_RUN panels in the running score, each with
// HT_GL Gauss-Legendre points for the panel masses. Overridable at build time for experiments
// (benchmarks/hfunc_accuracy.py measures the resulting accuracy against the exact path).
#ifndef ATOMVINE_HT_COND
#define ATOMVINE_HT_COND 384
#endif
#ifndef ATOMVINE_HT_RUN
#define ATOMVINE_HT_RUN 256
#endif
#ifndef ATOMVINE_HT_GL
#define ATOMVINE_HT_GL 3
#endif
#ifndef ATOMVINE_HT_CORDER  // Lagrange stencil size in the conditioning score
#define ATOMVINE_HT_CORDER 8
#endif
#ifndef ATOMVINE_HT_CRATIO  // conditioning-grid spacing, centre / clip ends (1 = uniform)
#define ATOMVINE_HT_CRATIO 1.0
#endif
#ifndef ATOMVINE_HT_QUINTIC  // quintic (1) or cubic (0) Hermite in the running score
#define ATOMVINE_HT_QUINTIC 1
#endif
inline constexpr int HT_COND = ATOMVINE_HT_COND;
inline constexpr int HT_RUN = ATOMVINE_HT_RUN;
inline constexpr int HT_GL = ATOMVINE_HT_GL;
inline constexpr int HT_CORDER = ATOMVINE_HT_CORDER;
inline constexpr double HT_CRATIO = ATOMVINE_HT_CRATIO;
inline constexpr double ZCLIP = 3.5;
inline constexpr int HT_GUIDE = 64;  // levels of the h-inverse's starting guide (see hfunc.cpp)
// h-table storage stride: HT_COND + 1 columns padded to a 64-byte (8 double) boundary so a
// row chunk written by one thread never shares a cache line with another thread's chunk.
inline constexpr int HT_MS = (HT_COND + 1 + 7) / 8 * 8;
inline constexpr int HT_NS = HT_MS * 3;  // H, g and g' triples per running node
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
    std::vector<double> W;     // quadrature weights
    std::vector<double> PhiD;  // NG x PF feature grid
    std::vector<float> PhiF;   // NG x PP padded float copy
    // Compact separable pieces of the same grid for fast theta . Phi evaluation and moments:
    // Hermite values per quadrature node by degree (NH x NQ) and standardised atoms by atom
    // (NATOM x NG), both contiguous over the 48 x 48 grid rows.
    std::vector<float> AtomT;  // NATOM x NG (fit_eta)
    // Same tensor pieces in double precision for the tensor-structured covariance kernel.
    std::vector<double> HGrid;    // NH x NQ Hermite features over the quadrature nodes (fit_eta
                                  // uses it too; the old HqT duplicate was removed)
    std::vector<double> AtomGrid;  // NATOM x NG standardised atoms, atom-major
    double amu[NATOM]{}, asd[NATOM]{};
    double ulo = 0, uhi = 1;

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
    /// Multiplier on w_p for the 16 pure-marginal Hermite terms He_j(z_u) (k = 0) and
    /// He_k(z_v) (j = 0). Their moment matching is what keeps the margins uniform, so a
    /// smaller value lets the fit correct the margin distortion of the other terms. 1 keeps
    /// the plain (j + k)^penalty_power weight.
    double marginal_penalty = 1.0;
    /// Experimental: replace the data's pure-marginal Hermite means (which, on the rank grid
    /// (i + 1) / (n + 1), are those of a discrete, slightly under-dispersed margin) by their
    /// values under exactly uniform margins.
    bool uniform_marginal_targets = false;
};

/// How a fit's Newton loop ended. The certificate in FitInfo does not rely on this: it
/// recomputes the gradient at the returned parameters.
enum FitStatus : int {
    FIT_GRAD_TOL = 0,       // largest gradient entry fell below grad_tol
    FIT_STALLED = 1,        // a Newton step changed the objective by less than 1e-14 (relative)
    FIT_LINE_SEARCH = 2,    // 30 step halvings found no decrease
    FIT_MAX_ITER = 3,       // max_iter Newton steps taken
    FIT_CHOLESKY = 4,       // the penalised Hessian failed to factor (not expected: it is SPD)
};

/// What a fit leaves behind for inference (docs/theory.md). The fit minimises the strictly
/// convex objective  F(theta) = A(theta) - theta . mhat + sum_p ridge_p theta_p^2,  where A is
/// the log-sum-exp over the model grid (Model::W, Model::PhiF).
struct FitInfo {
    std::size_t n = 0;
    std::vector<double> mhat;   // data feature means (the sufficient statistic)
    std::vector<double> ridge;  // ridge_p: RIDGE floor plus (penalty / n) w_p
    std::vector<double> grad;   // gradient of F at the returned parameters
    double grad_max = 0.0;      // max_p |grad_p|
    double grad_tol = 0.0;      // FitOptions::grad_tol used
    int status = FIT_MAX_ITER;  // FitStatus
};

/// The 52 features f(u, v) of the density, log c = theta . f - A: 44 Hermite products of the
/// clamped normal scores, then the 8 standardised atoms.
void features(double u, double v, double* out);
/// features() with their partial derivatives in u and v (0 where a clamp is active).
void features_grad(double u, double v, double* f, double* du, double* dv);
/// 64-byte aligned allocator for the h-tables (so parallel row chunks never false-share
/// cache lines). Uses C++17 aligned new/delete, portable across compilers.
template <class T, std::size_t Align>
struct AlignedAllocator {
    using value_type = T;
    AlignedAllocator() noexcept = default;
    template <class U>
    AlignedAllocator(const AlignedAllocator<U, Align>&) noexcept {}
    T* allocate(std::size_t n) {
        if (n > std::numeric_limits<std::size_t>::max() / sizeof(T)) throw std::bad_alloc();
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t(Align)));
    }
    void deallocate(T* p, std::size_t) noexcept { ::operator delete(p, std::align_val_t(Align)); }
    template <class U>
    struct rebind {
        using other = AlignedAllocator<U, Align>;
    };
    template <class U>
    bool operator==(const AlignedAllocator<U, Align>&) const noexcept {
        return true;
    }
    template <class U>
    bool operator!=(const AlignedAllocator<U, Align>&) const noexcept {
        return false;
    }
};
/// Minimal 64-byte aligned array. resize() leaves trivial elements uninitialised: the h-tables
/// and inverse guides are filled row by row and the padded columns are never read, so zeroing
/// several megabytes before writing them was wasted memory bandwidth.
template <class T, std::size_t Align>
class AlignedVector {
   public:
    using value_type = T;
    AlignedVector() = default;
    ~AlignedVector() { release(); }
    AlignedVector(const AlignedVector& o) { *this = o; }
    AlignedVector(AlignedVector&& o) noexcept : p_(o.p_), n_(o.n_) {
        o.p_ = nullptr;
        o.n_ = 0;
    }
    AlignedVector& operator=(const AlignedVector& o) {
        if (this != &o) {
            resize(o.size());
            for (std::size_t i = 0; i < n_; ++i) p_[i] = o.p_[i];
        }
        return *this;
    }
    AlignedVector& operator=(AlignedVector&& o) noexcept {
        if (this != &o) {
            release();
            p_ = o.p_;
            n_ = o.n_;
            o.p_ = nullptr;
            o.n_ = 0;
        }
        return *this;
    }
    void resize(std::size_t n) {
        if (n == n_) return;
        T* q = acquire(n * sizeof(T));
        const std::size_t keep = std::min(n, n_);
        for (std::size_t i = 0; i < keep; ++i) q[i] = std::move(p_[i]);
        release();
        p_ = q;
        n_ = n;
    }
    void assign(std::size_t n, const T& v) {
        resize(n);
        for (std::size_t i = 0; i < n; ++i) p_[i] = v;
    }
    T* data() { return p_; }
    const T* data() const { return p_; }
    T* begin() { return p_; }
    T* end() { return p_ + n_; }
    const T* begin() const { return p_; }
    const T* end() const { return p_ + n_; }
    std::size_t size() const { return n_; }
    T& operator[](std::size_t i) { return p_[i]; }
    const T& operator[](std::size_t i) const { return p_[i]; }

    /// Process-wide cache of released blocks of this AlignedVector type. It is bounded (32 MiB
    /// by default, configurable with ATOMVINE_POOL_CAP_MIB or set_pool_cap()) and evicts the
    /// oldest cached blocks when full, so table churn cannot retain hundreds of MiB forever.
    static std::size_t pool_bytes() {
        BlockPool& p = pool();
        std::lock_guard<std::mutex> lock(p.mu);
        return p.bytes;
    }
    static std::size_t pool_blocks() {
        BlockPool& p = pool();
        std::lock_guard<std::mutex> lock(p.mu);
        return p.free.size();
    }
    static std::size_t pool_cap() {
        BlockPool& p = pool();
        std::lock_guard<std::mutex> lock(p.mu);
        return p.cap;
    }
    /// Change the retained-bytes cap and immediately evict excess cached blocks; returns the
    /// previous cap. A cap of 0 disables caching (all future releases go straight to delete).
    static std::size_t set_pool_cap(std::size_t cap_bytes) {
        BlockPool& p = pool();
        std::lock_guard<std::mutex> lock(p.mu);
        const std::size_t old = p.cap;
        p.cap = cap_bytes;
        while (!p.free.empty() && p.bytes > p.cap) {
            void* q = p.free.front().second;
            p.bytes -= p.free.front().first;
            p.free.erase(p.free.begin());
            ::operator delete(q, std::align_val_t(Align));
        }
        return old;
    }
    /// Evict cached blocks (oldest first) until at most keep_bytes remain; returns bytes freed.
    static std::size_t trim_pool(std::size_t keep_bytes = 0) {
        BlockPool& p = pool();
        std::lock_guard<std::mutex> lock(p.mu);
        std::size_t freed = 0;
        while (!p.free.empty() && p.bytes > keep_bytes) {
            void* q = p.free.front().second;
            const std::size_t bytes = p.free.front().first;
            p.free.erase(p.free.begin());
            p.bytes -= bytes;
            ::operator delete(q, std::align_val_t(Align));
            freed += bytes;
        }
        return freed;
    }

   private:
    struct BlockPool {
        static constexpr std::size_t DEFAULT_CAP = std::size_t{32} << 20;
        std::mutex mu;
        std::vector<std::pair<std::size_t, void*>> free;
        std::size_t bytes = 0;
        std::size_t cap = DEFAULT_CAP;
        BlockPool() {
            if (const char* s = std::getenv("ATOMVINE_POOL_CAP_MIB")) {
                char* end = nullptr;
                const unsigned long long mib = std::strtoull(s, &end, 10);
                if (end != s && *end == '\0')
                    cap = mib > (std::numeric_limits<std::size_t>::max() >> 20)
                              ? std::numeric_limits<std::size_t>::max()
                              : static_cast<std::size_t>(mib) << 20;
            }
        }
        ~BlockPool() {
            for (auto& b : free) ::operator delete(b.second, std::align_val_t(Align));
        }
    };
    static BlockPool& pool() {
        static BlockPool p;
        return p;
    }
    static constexpr std::size_t MIN_POOL = 4096;
    static T* acquire(std::size_t bytes) {
        if (bytes >= MIN_POOL) {
            BlockPool& p = pool();
            std::lock_guard<std::mutex> lock(p.mu);
            for (std::size_t i = 0; i < p.free.size(); ++i)
                if (p.free[i].first == bytes) {
                    void* q = p.free[i].second;
                    p.free.erase(p.free.begin() + static_cast<std::ptrdiff_t>(i));
                    p.bytes -= bytes;
                    return static_cast<T*>(q);
                }
        }
        return static_cast<T*>(::operator new(bytes, std::align_val_t(Align)));
    }
    void release() {
        if (p_) {
            const std::size_t bytes = n_ * sizeof(T);
            bool cached = false;
            if (bytes >= MIN_POOL) {
                BlockPool& p = pool();
                std::lock_guard<std::mutex> lock(p.mu);
                if (bytes <= p.cap) {
                    while (!p.free.empty() && p.bytes > p.cap - bytes) {
                        void* q = p.free.front().second;
                        p.bytes -= p.free.front().first;
                        p.free.erase(p.free.begin());
                        ::operator delete(q, std::align_val_t(Align));
                    }
                    p.free.emplace_back(bytes, p_);
                    p.bytes += bytes;
                    cached = true;
                }
            }
            if (!cached) ::operator delete(p_, std::align_val_t(Align));
        }
        p_ = nullptr;
        n_ = 0;
    }
    T* p_ = nullptr;
    std::size_t n_ = 0;
};

class PairCopula {
   public:
    PairCopula() = default;
    /// Rebuild from stored parameters (52 natural parameters and the log-normaliser),
    /// optionally with the MAP Hessian and sample size for the Laplace approximation.
    PairCopula(std::vector<double> theta, double log_normalizer,
               std::vector<double> hessian = {}, int nobs = 0);
    PairCopula(const PairCopula& o);
    PairCopula(PairCopula&& o) noexcept;
    PairCopula& operator=(const PairCopula& o);
    PairCopula& operator=(PairCopula&& o) noexcept;

    /// Fit to n pseudo-observations. z arrays are Phi^{-1} of u and v; pass nullptr to compute.
    static PairCopula fit(const double* u, const double* v, std::size_t n, const double* zu = nullptr,
                          const double* zv = nullptr, const FitOptions& opts = {});

    /// Fit from ranks: observation i has u = u_of[ra[i]], z_u = z_of[ra[i]] (likewise v).
    /// Used by the vine, where every column lives on the same rank grid.
    static PairCopula fit_ranks(const int* ra, const int* rb, std::size_t n, const double* u_of,
                                const double* z_of, const FitOptions& opts = {});

    double logpdf(double u, double v) const;
    double logpdf_z(double u, double v, double zu, double zv) const;

    // h-functions are the *normalised* conditional distribution functions
    //   h(v | u) = int_0^v c(u, t) dt / int_0^1 c(u, t) dt,
    // because the log-partition A(theta) comes from a finite quadrature, so a row of c does not
    // integrate to exactly 1. The plain versions evaluate tables (built once per copula, on
    // first use); the *_exact versions integrate each point by quadrature (see hfunc.cpp).

    /// h(v | u) = P(V <= v | U = u)  (pyvinecopulib's hfunc1).
    double hfunc1(double u, double v) const;
    /// h(u | v) = P(U <= u | V = v)  (pyvinecopulib's hfunc2).
    double hfunc2(double u, double v) const;
    /// As hfunc1 / hfunc2, with the normal scores zu = Phi^{-1}(u), zv = Phi^{-1}(v) given
    /// (they may be clamped to [-ZCLIP, ZCLIP]).
    double hfunc1_z(double u, double v, double zu, double zv) const;
    double hfunc2_z(double u, double v, double zu, double zv) const;
    /// Table-based h-functions together with their derivatives in the uniform arguments.
    /// du and dv may be null. The gradients differentiate the tabulated h-functions, including
    /// the output clamp to [1e-10, 1 - 1e-10].
    double hfunc1_z_grad(double u, double v, double zu, double zv, double* du, double* dv) const;
    double hfunc2_z_grad(double u, double v, double zu, double zv, double* du, double* dv) const;
    /// As hinv1 / hinv2, with the conditioning normal score given (it may be clamped to
    /// [-ZCLIP, ZCLIP]); the normal score of the result, clamped to [-ZCLIP, ZCLIP], is written
    /// to the last argument. Sampling chains these without recomputing normal quantiles.
    double hinv1_z(double zu, double p, double* zv) const;
    double hinv2_z(double p, double zv, double* zu) const;
    /// Batch versions of hinv1_z / hinv2_z / hfunc1_z / hfunc2_z over n points (vectorised
    /// with AVX2 where the CPU supports it; equal to the scalar ones up to rounding).
    void hinv1_z_batch(const double* zu, const double* p, double* v, double* zv, std::size_t n) const;
    void hinv2_z_batch(const double* p, const double* zv, double* u, double* zu, std::size_t n) const;
    void hfunc1_z_batch(const double* u, const double* v, const double* zu, const double* zv, double* out,
                        std::size_t n) const;
    void hfunc2_z_batch(const double* u, const double* v, const double* zu, const double* zv, double* out,
                        std::size_t n) const;
    /// Batch log-density with normal scores given, and from the uniforms alone (the latter
    /// computes the scores with score_batch). Equal to logpdf_z / logpdf up to rounding.
    void logpdf_z_batch(const double* u, const double* v, const double* zu, const double* zv,
                        double* out, std::size_t n) const;
    void logpdf_batch(const double* u, const double* v, double* out, std::size_t n) const;
    /// Batch copula CDF C(u, v), normal scores computed with score_batch once.
    void cdf_batch(const double* u, const double* v, double* out, std::size_t n) const;
    /// Batch CDF with normal scores already computed (in blocks to bound scratch memory).
    void cdf_z_batch(const double* u, const double* v, const double* zu, const double* zv,
                     double* out, std::size_t n) const;
    /// Clamped normal scores z[i] = clamp(norm_quantile(u[i]), -ZCLIP, ZCLIP) over n points
    /// (vectorised where available; equal to the scalar expression up to rounding).
    static void score_batch(const double* u, double* z, std::size_t n);
    /// Inverse of hfunc1 in v: returns v with hfunc1(u, v) = p.
    double hinv1(double u, double p) const;
    /// Inverse of hfunc2 in u: returns u with hfunc2(u, v) = p.
    double hinv2(double p, double v) const;
    /// C(u, v) = int_0^u h(v | r) dr: the distribution function of (U, hinv1(U, W)), i.e. of
    /// what simulation draws. Its u-margin is exact; its v-margin is uniform up to the
    /// normalisation error of A(theta).
    double cdf(double u, double v) const;

    /// h(v | u) by quadrature, optionally with its gradient: dtheta (52 values), du, dv
    /// (pointers may be null).
    double hfunc1_exact(double u, double v, double* dtheta = nullptr, double* du = nullptr,
                        double* dv = nullptr) const;
    /// h(u | v) by quadrature, optionally with its gradient.
    double hfunc2_exact(double u, double v, double* dtheta = nullptr, double* du = nullptr,
                        double* dv = nullptr) const;
    /// log c(u, v) with its gradient. dA is the gradient of the log-partition A(theta)
    /// (from log_normalizer_grad()); dtheta[p] = f_p(u, v) - dA[p].
    double logpdf_grad(double u, double v, const double* dA, double* dtheta, double* du, double* dv) const;
    /// Gradient of the log-partition A(theta) (the model's quadrature), i.e. the model's
    /// feature means.
    std::vector<double> log_normalizer_grad() const;
    /// Hessian of the log-partition A(theta) (the feature covariance of the model quadrature)
    /// at this copula's parameters, 52 x 52 row-major.
    std::vector<double> log_normalizer_hessian() const;
    /// The model's log-partition A(theta) for 52 natural parameters (what a fit stores).
    static double log_partition(const std::vector<double>& theta);

    const std::vector<double>& parameters() const { return theta_; }
    double log_normalizer() const { return A_; }
    /// Mean log-likelihood on the fitting data (0 if not fitted here).
    double mean_loglik() const { return ll_; }
    int iterations() const { return iters_; }
    /// Number of observations used by the last fit (0 if not fitted here).
    int nobs() const { return nobs_; }
    /// Hessian at the fitted MAP of the penalised mean negative log-likelihood,
    /// H_A(theta) + 2 diag(ridge), 52 x 52 row-major (empty if not fitted here). Its
    /// product with nobs() is the posterior precision of the total negative log-posterior
    /// under the fit's Gaussian prior, for the Laplace approximation.
    const std::vector<double>& hessian() const {
        static const std::vector<double> empty;
        return hessian_ ? *hessian_ : empty;
    }
    bool has_hessian() const { return hessian_ && !hessian_->empty(); }
    /// Effective degrees of freedom of the penalised fit, tr((H + 2R)^{-1} H) with H the
    /// Fisher information and R the ridge (0 if not fitted here). Used by AIC and BIC.
    double edf() const { return edf_; }
    /// Restore the fit summary (means/edf) when loading a stored copula.
    void restore_fit_stats(double mean_loglik, double edf) {
        ll_ = mean_loglik;
        edf_ = edf;
    }
    /// Fit diagnostics and the data's sufficient statistic (nullptr if not fitted here).
    const FitInfo* fit_info() const { return info_.get(); }
    /// True for the independence copula (all parameters zero).
    bool is_independence() const { return indep_; }
    int npars() const { return indep_ ? 0 : static_cast<int>(theta_.size()); }

    /// Density on the MH x MH midpoint grid of the unit square (row = u index, column = v).
    std::vector<double> density_grid() const;

    /// Build the h-function tables now (otherwise built on first use; safe from any thread).
    void prepare() const { tables(); }
    /// Build the tables of many copulas at once on up to num_threads threads (0 = all): the
    /// work is split over grid rows, and each row of the shared atom grid is read once for all
    /// of them. dir_mask selects directions (1 = h1, 2 = h2, 3 = both); copulas that already
    /// have the requested tables are skipped.
    static void prepare_many(const PairCopula* const* cops, std::size_t n, int num_threads = 0,
                             int dir_mask = 3);
    /// As prepare_many, but build only the requested directions per copula: need1[i] requests
    /// the h1 table (hfunc1), need2[i] the h2 table (hfunc2). Used by the structure search,
    /// where a tree only feeds one side of most edges into the next tree. With with_guides
    /// false the inverse guides are skipped (only the forward tables are needed; the normal
    /// lazy table path builds guides on first h-inverse anyway).
    static void prepare_many_dirs(const PairCopula* const* cops, const unsigned char* need1,
                                  const unsigned char* need2, std::size_t n, int num_threads = 0,
                                  bool with_guides = true);
    /// Free the tables (rebuilt on next use). Not safe while another thread evaluates this
    /// copula's h-functions or cdf.
    void release_tables() const;

    struct Tables {
        // For each direction, (HT_COND + 1) x (HT_RUN + 1) triples (h, dh/ds, d^2h/ds^2): the
        // normalised conditional CDF and its first two derivatives in the running normal score
        // s, at conditioning score node a and running node b. h1: h(v | u); h2: h(u | v).
        // Stored node-major as structure of arrays (see tix in hfunc.cpp), columns padded to
        // a 64-byte boundary (HT_MS / HT_NS).
        AlignedVector<double, 64> h1, h2;
        // Inverse guides (see hfunc.cpp): where each column crosses p = j / 64, j = 0..64.
        // Built lazily on the first h-inverse (forward h-functions do not need them).
        mutable std::vector<float> g1, g2;
        mutable std::atomic<bool> g1_ready{false}, g2_ready{false};
    };
    struct CdfTable {
        // (HT_COND + 1) x (HT_RUN + 1) triples (C, dC/ds, d^2C/ds^2), with
        // C = int_{-inf}^{z_a} h(s_b | r) phi(r) dr.
        AlignedVector<double, 64> c;
    };

    /// The h-tables, built on first use (layout in hfunc.cpp); for exporting them, e.g. to a GPU.
    const Tables& table_data() const { return tables(); }

   private:
    const Tables& tables() const;
    const Tables& tables_dir(int dir) const;
    const Tables& install_tables(std::shared_ptr<Tables> T) const;
    const Tables& install_dir_tables(int dir, std::shared_ptr<Tables> T) const;
    const CdfTable& cdf_table() const;
    double hfunc_exact(int which, double u, double v, double* dtheta, double* du, double* dv) const;
    template <class Access>
    static PairCopula fit_impl(std::size_t n, const Access& get, const FitOptions& opts);

    std::vector<double> theta_;
    double A_ = 0.0, ll_ = 0.0, edf_ = 0.0;
    int iters_ = 0;
    int nobs_ = 0;
    bool indep_ = false;
    // PF x PF penalised objective Hessian at the MAP. Shared immutably so copying a fitted
    // copula (e.g. candidate selection) does not duplicate the 21.6 KiB matrix.
    std::shared_ptr<const std::vector<double>> hessian_;
    std::shared_ptr<const FitInfo> info_;
    // h-function tables, built once on first use and read-only afterwards. tables_ owns them;
    // tables_ptr_ is what readers load, because loading an atomic raw pointer is free, while
    // std::atomic_load on a shared_ptr takes a lock and contends across threads.
    mutable std::shared_ptr<const Tables> tables_, tab1_, tab2_;
    mutable std::atomic<const Tables*> tables_ptr_{nullptr};
    mutable std::atomic<const Tables*> tab1_ptr_{nullptr}, tab2_ptr_{nullptr};
    mutable std::shared_ptr<const CdfTable> cdf_;
    mutable std::atomic<const CdfTable*> cdf_ptr_{nullptr};
};

/// Evaluate one direction of the h-tables (PairCopula::Tables::h1 or h2) at conditioning
/// score zc, running normal score x and running uniform r = Phi(x).
double table_eval(const std::vector<double>& T, double zc, double x, double r);
/// As table_eval on a raw table.
double table_eval_z(const double* T, double zc, double x, double r);
/// Inverse of table_eval in the running coordinate: the r with table_eval(T, zc, x(r), r) = p.
double table_inverse(const std::vector<double>& T, double zc, double p);
/// As table_inverse on a raw table, also returning the running normal score of the result
/// (clamped to [-ZCLIP, ZCLIP]).
/// guide may be null (bisection over the whole column).
double table_inverse_z(const double* T, const float* guide, double zc, double p, double* zout);

}  // namespace atomvine
