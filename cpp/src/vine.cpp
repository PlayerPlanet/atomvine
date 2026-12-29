#include <atomvine/vine.hpp>

#include <algorithm>
#include <array>
#include <map>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#if !defined(ATOMVINE_NO_THREADS)
#include <condition_variable>
#include <mutex>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif
#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif
#endif

namespace atomvine {

#if !defined(ATOMVINE_NO_THREADS)
namespace {

// Persistent worker pool for parallel_for. Spawning a fresh thread per call was a sizeable
// share of small vine selections (one call per tree and per candidate batch); the pool keeps
// workers parked between jobs and lets the calling thread take part too. Nested calls run
// serially on the calling thread (the task loops never need nested parallelism), so a job
// cannot deadlock on itself.
class WorkerPool {
   public:
    static WorkerPool& instance() {
#if defined(__unix__) || defined(__APPLE__)
        // A fork leaves the inherited threads behind; give the child a fresh pool.
        static const pid_t owner = getpid();
        static WorkerPool* pool = nullptr;
        if (getpid() != owner || !pool) {
            pool = new WorkerPool();
        }
        return *pool;
#else
        static WorkerPool p;
        return p;
#endif
    }

    void run(int n, int active, const std::function<void(int)>& fn) {
        // active includes the calling thread.
        const int workers = std::min(active - 1, static_cast<int>(threads_.size()));
        if (workers <= 0 || n <= 1) {
            for (int i = 0; i < n; ++i) fn(i);
            return;
        }
        {
            // Publish the job and advance the generation under the waiter mutex so a worker
            // cannot see a mix of two jobs or miss a wakeup between its predicate check and
            // cv_work_.wait.
            std::lock_guard<std::mutex> lock(mu_);
            fn_ptr_ = &fn;
            broadcast_ = false;
            n_ = n;
            next_.store(0, std::memory_order_relaxed);
            done_ = 0;
            active_ = workers;
            generation_.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_work_.notify_all();
        for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < n;) fn(i);
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [&] { return done_ >= workers; });
        fn_ptr_ = nullptr;
    }

    // Run fn once on the calling thread and once on every pool worker. Used to release
    // per-thread scratch after a top-level operation without spawning threads if the pool
    // has never been started.
    void run_on_all(const std::function<void(int)>& fn) {
        if (threads_.empty()) {
            fn(0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mu_);
            fn_ptr_ = &fn;
            broadcast_ = true;
            done_ = 0;
            active_ = static_cast<int>(threads_.size());
            generation_.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_work_.notify_all();
        fn(0);
        std::unique_lock<std::mutex> lock(mu_);
        cv_done_.wait(lock, [&] {
            return done_ >= static_cast<int>(threads_.size());
        });
        fn_ptr_ = nullptr;
        broadcast_ = false;
    }

   private:
    WorkerPool() {
        unsigned hw = std::thread::hardware_concurrency();
        if (hw == 0) hw = 1;
        const int nthreads = std::min<int>(static_cast<int>(hw), 64);
        threads_.reserve(static_cast<std::size_t>(std::max(0, nthreads - 1)));
        for (int id = 1; id < nthreads; ++id)
            threads_.emplace_back([this, id] { loop(id); });
    }
    ~WorkerPool() {
        {
            std::lock_guard<std::mutex> lock(mu_);
            stop_ = true;
            generation_.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_work_.notify_all();
        for (auto& t : threads_) t.join();
    }

    void loop(int id) {
        int seen = 0;
        bool spin_ok = true;
        for (;;) {
            int gen = generation_.load(std::memory_order_acquire);
            if (gen == seen) {
                if (spin_ok) {
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
                    for (int s = 0; s < 400 && generation_.load(std::memory_order_acquire) == seen; ++s)
                        _mm_pause();
#else
                    for (int s = 0; s < 100 && generation_.load(std::memory_order_acquire) == seen; ++s)
                        std::this_thread::yield();
#endif
                }
                if (generation_.load(std::memory_order_acquire) == seen) {
                    std::unique_lock<std::mutex> lock(mu_);
                    cv_work_.wait(lock,
                                  [&] { return generation_.load(std::memory_order_acquire) != seen; });
                }
            }
            const std::function<void(int)>* fn = nullptr;
            int act = 0, n = 0;
            bool bcast = false;
            {
                std::lock_guard<std::mutex> lock(mu_);
                gen = generation_.load(std::memory_order_acquire);
                if (gen == seen) continue;
                seen = gen;
                if (stop_) return;
                act = active_;
                if (id > act) {
                    spin_ok = false;
                    continue;
                }
                bcast = broadcast_;
                fn = fn_ptr_;
                n = n_;
            }
            spin_ok = true;
            if (bcast) {
                (*fn)(id);
            } else {
                for (int i; (i = next_.fetch_add(1, std::memory_order_relaxed)) < n;) (*fn)(i);
            }
            {
                std::lock_guard<std::mutex> lock(mu_);
                ++done_;
                if (done_ >= act) cv_done_.notify_all();
            }
        }
    }

    std::vector<std::thread> threads_;
    std::mutex mu_;
    std::condition_variable cv_work_, cv_done_;
    const std::function<void(int)>* fn_ptr_ = nullptr;
    int n_ = 0, active_ = 0, done_ = 0;
    bool broadcast_ = false, stop_ = false;
    std::atomic<int> next_{0};
    std::atomic<int> generation_{0};
};
thread_local int tl_parallel_depth = 0;
std::atomic<bool> worker_pool_started{false};

}  // namespace
#endif

void parallel_for(int n, int num_threads, const std::function<void(int)>& fn) {
    if (n <= 0) return;
#if defined(ATOMVINE_NO_THREADS)
    (void)num_threads;
    for (int i = 0; i < n; ++i) fn(i);
#else
    int nt = num_threads > 0 ? num_threads : static_cast<int>(std::thread::hardware_concurrency());
    nt = std::max(1, std::min(nt, n));
    if (nt <= 1) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    if (tl_parallel_depth > 0) {
        for (int i = 0; i < n; ++i) fn(i);
        return;
    }
    struct DepthGuard {
        int& d;
        explicit DepthGuard(int& x) : d(x) { ++d; }
        ~DepthGuard() { --d; }
    } guard(tl_parallel_depth);
    worker_pool_started.store(true, std::memory_order_release);
    WorkerPool::instance().run(n, nt, fn);
#endif
}

namespace {

// Ranks of values in [0, 1] (ties broken by position) by LSD radix sort on 64-bit keys:
// 32 bits of value, 32 bits of index.
void radix_rank(const std::vector<double>& vals, std::vector<int>& rank) {
    const std::size_t n = vals.size();
    std::vector<std::uint64_t> key(n), buf(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double x = std::clamp(vals[i], 0.0, 1.0 - 1e-12);
        key[i] = (static_cast<std::uint64_t>(x * 4294967296.0) << 32) | static_cast<std::uint64_t>(i);
    }
    for (int pass = 4; pass < 8; ++pass) {  // the low 32 bits (index) are already unique per value
        std::size_t cnt[256] = {};
        const int sh = pass * 8;
        for (std::size_t i = 0; i < n; ++i) ++cnt[(key[i] >> sh) & 255];
        std::size_t pos = 0;
        for (auto& c : cnt) {
            const std::size_t k = c;
            c = pos;
            pos += k;
        }
        for (std::size_t i = 0; i < n; ++i) buf[cnt[(key[i] >> sh) & 255]++] = key[i];
        key.swap(buf);
    }
    rank.resize(n);
    for (std::size_t i = 0; i < n; ++i) rank[key[i] & 0xFFFFFFFFu] = static_cast<int>(i);
}

struct BatchScratch {
    std::vector<double> a, b, za, zb, lp;
    void ensure(std::size_t n) {
        if (a.size() < n) {
            a.resize(n);
            b.resize(n);
            za.resize(n);
            zb.resize(n);
        }
    }
    void ensure_lp(std::size_t n) {
        ensure(n);
        if (lp.size() < n) lp.resize(n);
    }
    void shrink() {
        std::vector<double>().swap(a);
        std::vector<double>().swap(b);
        std::vector<double>().swap(za);
        std::vector<double>().swap(zb);
        std::vector<double>().swap(lp);
    }
};
BatchScratch& batch_scratch() {
    static thread_local BatchScratch s;
    return s;
}

// Per-thread workspace for recomputing normal scores of parent validation columns on demand
// (the per-group z columns are not retained).
struct ValScratch {
    std::vector<double> za, zb;
};
ValScratch& val_scratch() {
    static thread_local ValScratch s;
    return s;
}

// Release per-thread scratch retained by the worker pool after a top-level operation.
void release_thread_scratch() {
    auto clear = [](int) {
        batch_scratch().shrink();
        ValScratch& v = val_scratch();
        std::vector<double>().swap(v.za);
        std::vector<double>().swap(v.zb);
    };
#if !defined(ATOMVINE_NO_THREADS)
    if (worker_pool_started.load(std::memory_order_acquire)) {
        WorkerPool::instance().run_on_all(clear);
        return;
    }
#endif
    clear(0);
}

// Transform the rank columns ra, rb through an ATOMS8 pair copula on the shared rank grid:
// out_h2 = h(b | a), out_h1 = h(a | b) (gathered contiguous columns feed the batch kernels).
void transform_ranks_batch(const PairCopula& pc, const int* ra, const int* rb, std::size_t n,
                           const std::vector<double>& u_of, const std::vector<double>& z_of,
                           std::vector<double>& out_h2, std::vector<double>& out_h1,
                           bool need1 = true, bool need2 = true) {
    BatchScratch& S = batch_scratch();
    S.ensure(n);
    for (std::size_t i = 0; i < n; ++i) {
        const int a = ra[i], b = rb[i];
        S.a[i] = u_of[a];
        S.b[i] = u_of[b];
        S.za[i] = z_of[a];
        S.zb[i] = z_of[b];
    }
    // need2 = side 2 consumes hfunc2 (h1 = h(a|b)); need1 = side 1 consumes hfunc1
    // (h2 = h(b|a)).
    if (need2) pc.hfunc2_z_batch(S.a.data(), S.b.data(), S.za.data(), S.zb.data(), out_h1.data(), n);
    if (need1) pc.hfunc1_z_batch(S.a.data(), S.b.data(), S.za.data(), S.zb.data(), out_h2.data(), n);
}

struct Node {
    std::pair<int, int> ends;     // previous-tree nodes joined (variable j: {j, j})
    std::vector<int> vars;        // all variables in the node (conditioned + conditioning), sorted
    std::vector<int> rk1, rk2;    // training ranks of the two transformed columns
};

std::vector<int> set_diff(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> out;
    std::set_difference(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}
std::vector<int> set_inter(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> out;
    std::set_intersection(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}
std::vector<int> set_union(const std::vector<int>& a, const std::vector<int>& b) {
    std::vector<int> out;
    std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
}

// Column convention: side 1 is the column used when the shared node is ends.first,
// side 2 when it is ends.second. For an edge (a, b): sharing a conditions a away, giving
// h(b | a) on side 1; sharing b gives h(a | b) on side 2.
inline bool use_side1(const std::pair<int, int>& ends, int s) { return s < 0 || s == ends.first; }

// ---- fixed-structure plans and batched fitting ---------------------------------------------

struct PlanEdge {
    int a = 0, b = 0, s = -1;  // parent nodes in the previous tree (variable indices in tree 0)
    int var_a = 0, var_b = 0;  // conditioned variables (the pair copula's first/second argument)
    std::vector<int> conditioning;
};

struct FixedPlan {
    std::vector<std::vector<PlanEdge>> trees;
};

FixedPlan build_fixed_plan(const VineStructure& structure, int d) {
    if (static_cast<int>(structure.size()) != d - 1)
        throw std::invalid_argument("structure must list d - 1 trees");
    struct Label {
        std::pair<int, int> pair;
        std::vector<int> cond;
        bool used = false;
    };
    std::vector<std::vector<Label>> labels(d - 1);
    for (int t = 0; t < d - 1; ++t) {
        const auto& tree = structure[t];
        if (static_cast<int>(tree.size()) != d - 1 - t)
            throw std::invalid_argument("structure: tree has wrong number of edges");
        auto& out = labels[t];
        for (const auto& e : tree) {
            if (static_cast<int>(e.size()) != t + 2)  // tree t edges have t + 2 variables
                throw std::invalid_argument("structure: edge has wrong size");
            std::vector<int> all = e;
            for (int x : all)
                if (x < 0 || x >= d) throw std::invalid_argument("structure: variable out of range");
            std::sort(all.begin(), all.end());
            if (std::adjacent_find(all.begin(), all.end()) != all.end())
                throw std::invalid_argument("structure: edge repeats a variable");
            std::vector<int> cond(e.begin() + 2, e.end());
            std::sort(cond.begin(), cond.end());
            out.push_back({{std::min(e[0], e[1]), std::max(e[0], e[1])}, std::move(cond), false});
        }
        // Duplicate edge labels cannot belong to a valid R-vine.
        for (std::size_t i = 0; i < out.size(); ++i)
            for (std::size_t j = i + 1; j < out.size(); ++j)
                if (out[i].pair == out[j].pair && out[i].cond == out[j].cond)
                    throw std::invalid_argument("structure: duplicate edge");
    }

    FixedPlan plan;
    plan.trees.resize(d - 1);
    struct PlanNode {
        std::pair<int, int> ends;
        std::vector<int> vars;
    };
    std::vector<PlanNode> nodes(d);
    for (int j = 0; j < d; ++j) nodes[j] = {{j, j}, {j}};
    for (int lvl = 0; lvl < d - 1; ++lvl) {
        const int m = static_cast<int>(nodes.size());
        auto& lab = labels[lvl];
        std::vector<PlanNode> next;
        next.reserve(m - 1);
        auto& out = plan.trees[lvl];
        out.reserve(m - 1);
        std::vector<PlanEdge> matched(m - 1);
        std::vector<PlanNode> matched_nodes(m - 1);
        std::vector<bool> matched_ok(m - 1, false);
        for (int a = 0; a < m; ++a)
            for (int b = a + 1; b < m; ++b) {
                int s = -1;
                if (lvl > 0) {
                    const auto& ea = nodes[a].ends;
                    const auto& eb = nodes[b].ends;
                    int cnt = 0;
                    for (int x : {ea.first, ea.second})
                        for (int y : {eb.first, eb.second})
                            if (x == y) {
                                s = x;
                                ++cnt;
                            }
                    if (cnt != 1) continue;
                }
                const auto& A = nodes[a].vars;
                const auto& B = nodes[b].vars;
                const auto da = set_diff(A, B), db = set_diff(B, A);
                if (da.size() != 1 || db.size() != 1) continue;
                const std::pair<int, int> cp{std::min(da[0], db[0]), std::max(da[0], db[0])};
                const auto cond = set_inter(A, B);
                int match = -1;
                for (std::size_t k = 0; k < lab.size(); ++k) {
                    if (!lab[k].used && lab[k].pair == cp && lab[k].cond == cond) {
                        match = static_cast<int>(k);
                        break;
                    }
                }
                if (match < 0) continue;
                lab[match].used = true;
                matched[match] = {a, b, s, da[0], db[0], cond};
                matched_nodes[match] = {{a, b}, set_union(A, B)};
                matched_ok[match] = true;
            }
        // Keep the edges in the requested structure order, and keep the next-tree nodes in
        // the same order so later levels refer to the same edge indices.
        for (int k = 0; k < m - 1; ++k)
            if (matched_ok[k]) {
                out.push_back(std::move(matched[k]));
                next.push_back(std::move(matched_nodes[k]));
            }
        if (static_cast<int>(out.size()) != m - 1)
            throw std::invalid_argument("structure is not a valid R-vine (tree " + std::to_string(lvl + 1) +
                                        ")");
        // The chosen parent edges must span all m nodes of this tree.
        std::vector<int> par(m);
        std::iota(par.begin(), par.end(), 0);
        auto find = [&](int x) {
            while (par[x] != x) x = par[x] = par[par[x]];
            return x;
        };
        for (const auto& pe : out) {
            const int ra = find(pe.a), rb = find(pe.b);
            if (ra == rb)
                throw std::invalid_argument("structure is not a valid R-vine (tree " +
                                            std::to_string(lvl + 1) + ")");
            par[ra] = rb;
        }
        nodes = std::move(next);
    }
    return plan;
}

struct EdgeFitInfo {
    VineEdge edge;
    int iterations = 0;
    int fits = 0;
};

EdgeFitInfo fit_one_edge(const int* ra, const int* rb, std::size_t n, const double* u_of,
                         const double* z_of, const VineControls& ctl, const sink4::FitSettings& s4set,
                         double nn, double pen, const sink4::RankBins* sink4_bins) {
    EdgeFitInfo out;
    out.edge.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
    double best = -std::numeric_limits<double>::infinity();
    if (ctl.family_atoms8) {
        out.edge.pc = PairCopula::fit_ranks(ra, rb, n, u_of, z_of, ctl.fit);
        out.iterations += out.edge.pc.iterations();
        out.fits += 1;
        best = nn * out.edge.pc.mean_loglik() - pen * out.edge.pc.edf();
    }
    if (ctl.family_sink4) {
        // The columns are exact pseudo-observations on the grid (i + 1) / (n + 1): bin the
        // ranks directly with the shared RankBins lookup instead of materializing/re-ranking
        // u, v buffers (same path as Vinecop::select).
        std::vector<std::int64_t> N(sink4::M * sink4::M);
        sink4_bins->counts(ra, rb, n, N.data());
        sink4::Copula s4 = sink4::Copula::fit_counts(N.data(), s4set);
        out.iterations += s4.iterations();
        out.fits += 1;
        double ll = s4.loglik_ranks(ra, rb, u_of, n) / nn;
        const double edf = s4.edf();
        if (!ctl.family_atoms8 || nn * ll - pen * edf > best) {
            out.edge.family = FAMILY_SINK4;
            out.edge.s4 = std::move(s4);
            out.edge.s4_edf = edf;
            out.edge.s4_mean_loglik = ll;
            out.edge.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
        }
    }
    return out;
}

struct FittedPlan {
    std::vector<std::vector<VineEdge>> trees;
    std::vector<double> losses;
    double train_ll = 0.0;
    int fits = 0, iters = 0;
};

FittedPlan fit_fixed_plan(const FixedPlan& plan, int d, std::size_t n,
                          const std::vector<std::vector<int>>& init_ranks,
                          const std::vector<double>& u_of, const std::vector<double>& z_of,
                          const VineControls& ctl, const sink4::FitSettings& s4set, double nn,
                          double pen, const std::vector<EdgeFitInfo>& cache,
                          const std::vector<int>& key_to_cache, const double* validation,
                          std::size_t n_val) {
    const int max_trees = ctl.trunc_lvl < 0 ? d - 1 : std::min(ctl.trunc_lvl, d - 1);
    const bool score = validation != nullptr && n_val > 0;
    std::unique_ptr<sink4::RankBins> sink4_bins;
    if (ctl.family_sink4) sink4_bins = std::make_unique<sink4::RankBins>(n);
    FittedPlan out;
    out.trees.reserve(d - 1);
    struct FitNode {
        std::pair<int, int> ends;
        const int* rk1 = nullptr;
        const int* rk2 = nullptr;
        std::vector<int> own1, own2;
    };
    std::vector<FitNode> nodes;
    if (max_trees > 0) {
        nodes.resize(d);
        for (int j = 0; j < d; ++j) {
            nodes[j].ends = {j, j};
            nodes[j].rk1 = init_ranks[j].data();
            nodes[j].rk2 = nodes[j].rk1;
        }
    }
    // Validation columns are carried along with the training transforms so the h-tables built
    // for a tree are reused for scoring that candidate; no second table build is needed.
    struct ValCol {
        std::pair<int, int> ends;
        std::vector<double> v1, v2;
    };
    std::vector<ValCol> vcols;
    std::vector<double> val_out;
    if (score) {
        vcols.resize(d);
        for (int j = 0; j < d; ++j) {
            vcols[j].ends = {j, j};
            vcols[j].v1.resize(n_val);
            for (std::size_t i = 0; i < n_val; ++i) vcols[j].v1[i] = validation[i * d + j];
            vcols[j].v2 = vcols[j].v1;
        }
        val_out.assign(n_val, 0.0);
    }
    for (int lvl = 0; lvl < d - 1; ++lvl) {
        const auto& pedges = plan.trees[lvl];
        const bool fit_level = lvl < max_trees;
        std::vector<VineEdge> tree(pedges.size());
        if (fit_level) {
            for (std::size_t e = 0; e < pedges.size(); ++e) {
                const PlanEdge& pe = pedges[e];
                const int* ra = nullptr;
                const int* rb = nullptr;
                if (lvl == 0) {
                    ra = init_ranks[pe.a].data();
                    rb = init_ranks[pe.b].data();
                } else {
                    const auto& na = nodes[pe.a];
                    const auto& nb = nodes[pe.b];
                    ra = use_side1(na.ends, pe.s) ? na.rk1 : na.rk2;
                    rb = use_side1(nb.ends, pe.s) ? nb.rk1 : nb.rk2;
                }
                EdgeFitInfo info;
                if (lvl == 0) {
                    const int key = pe.var_a * d + pe.var_b;
                    const int ci = key_to_cache[key];
                    info = cache[ci];
                } else {
                    info = fit_one_edge(ra, rb, n, u_of.data(), z_of.data(), ctl, s4set, nn, pen,
                                        sink4_bins.get());
                }
                out.fits += info.fits;
                out.iters += info.iterations;
                VineEdge& E = tree[e];
                E = std::move(info.edge);
                E.a = pe.a;
                E.b = pe.b;
                E.s = pe.s;
                E.var_a = pe.var_a;
                E.var_b = pe.var_b;
                E.conditioning = pe.conditioning;
                if (ctl.indep_criterion > 0) {
                    const double gain = nn * E.mean_loglik();
                    const double cost = ctl.indep_criterion == 2 ? 0.5 * E.edf() * std::log(nn) : E.edf();
                    if (gain <= cost) {
                        E.family = FAMILY_ATOMS8;
                        E.s4 = sink4::Copula();
                        E.s4_edf = E.s4_mean_loglik = 0.0;
                        E.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
                    }
                }
            }
        } else {
            for (auto& E : tree) {
                E.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
            }
            for (std::size_t e = 0; e < pedges.size(); ++e) {
                const PlanEdge& pe = pedges[e];
                VineEdge& E = tree[e];
                E.a = pe.a;
                E.b = pe.b;
                E.s = pe.s;
                E.var_a = pe.var_a;
                E.var_b = pe.var_b;
                E.conditioning = pe.conditioning;
            }
        }
        std::vector<FitNode> next;
        std::vector<ValCol> vnext;
        const bool val_this = score && lvl < max_trees;
        const bool need_transform = lvl + 1 < max_trees;
        if (need_transform || val_this) {
            if (need_transform) {
                next.resize(tree.size());
                vnext.resize(tree.size());
            }
            // Directions of the next tree's transform that are actually consumed: an output
            // column of an edge is only needed when some child edge in the next tree uses its
            // side, so the table of the other h-function is never built or evaluated.
            std::vector<unsigned char> need_t1(tree.size(), 0), need_t2(tree.size(), 0);
            if (need_transform) {
                for (const PlanEdge& ce : plan.trees[lvl + 1]) {
                    for (int side : {0, 1}) {
                        const int node = side == 0 ? ce.a : ce.b;
                        const PlanEdge& pe = pedges[node];
                        if (ce.s == pe.a)
                            need_t1[node] = 1;  // side 1 uses rk1 = hfunc1 (table h1)
                        else
                            need_t2[node] = 1;  // side 2 uses rk2 = hfunc2 (table h2)
                    }
                }
                std::vector<const PairCopula*> pcs;
                std::vector<unsigned char> n1, n2;
                for (std::size_t e = 0; e < tree.size(); ++e) {
                    const VineEdge& E = tree[e];
                    if (E.family != FAMILY_ATOMS8 || E.pc.is_independence()) continue;
                    if (!need_t1[e] && !need_t2[e]) continue;
                    pcs.push_back(&E.pc);
                    n1.push_back(need_t1[e]);
                    n2.push_back(need_t2[e]);
                }
                if (!pcs.empty())
                    PairCopula::prepare_many_dirs(pcs.data(), n1.data(), n2.data(), pcs.size(), 1,
                                                  false);
            }
            std::vector<double> h1(n), h2(n);
            for (std::size_t e = 0; e < tree.size(); ++e) {
                const PlanEdge& pe = pedges[e];
                const VineEdge& E = tree[e];
                const bool need1 = need_transform && need_t1[e] != 0;
                const bool need2 = need_transform && need_t2[e] != 0;
                if (need_transform) {
                    const int* ra = nullptr;
                    const int* rb = nullptr;
                    if (lvl == 0) {
                        ra = init_ranks[pe.a].data();
                        rb = init_ranks[pe.b].data();
                    } else {
                        const auto& na = nodes[pe.a];
                        const auto& nb = nodes[pe.b];
                        ra = use_side1(na.ends, pe.s) ? na.rk1 : na.rk2;
                        rb = use_side1(nb.ends, pe.s) ? nb.rk1 : nb.rk2;
                    }
                    if (E.family == FAMILY_ATOMS8 && E.pc.is_independence()) {
                        for (std::size_t i = 0; i < n; ++i) {
                            if (need2) h1[i] = u_of[ra[i]];  // h(a | b) = u_a
                            if (need1) h2[i] = u_of[rb[i]];  // h(b | a) = u_b
                        }
                    } else if (E.family == FAMILY_ATOMS8) {
                        transform_ranks_batch(E.pc, ra, rb, n, u_of, z_of, h2, h1, need1, need2);
                    } else {
                        for (std::size_t i = 0; i < n; ++i) {
                            const double u = u_of[ra[i]], v = u_of[rb[i]];
                            if (need2) h1[i] = E.s4.hfunc2(u, v);  // h(a | b)
                            if (need1) h2[i] = E.s4.hfunc1(u, v);  // h(b | a)
                        }
                    }
                }
                if (val_this) {
                    const ValCol& A = vcols[E.a];
                    const ValCol& B = vcols[E.b];
                    const auto& ua = use_side1(A.ends, E.s) ? A.v1 : A.v2;
                    const auto& vb = use_side1(B.ends, E.s) ? B.v1 : B.v2;
                    ValCol* C = nullptr;
                    if (need_transform) {
                        C = &vnext[e];
                        C->ends = {E.a, E.b};
                        if (need1) C->v1.resize(n_val);
                        if (need2) C->v2.resize(n_val);
                    }
                    if (E.family == FAMILY_SINK4) {
                        for (std::size_t i = 0; i < n_val; ++i) {
                            const double u = ua[i], v = vb[i];
                            val_out[i] += E.s4.logpdf(u, v);
                            if (need_transform) {
                                if (need1) C->v1[i] = E.s4.hfunc1(u, v);
                                if (need2) C->v2[i] = E.s4.hfunc2(u, v);
                            }
                        }
                    } else if (E.pc.is_independence()) {
                        if (need_transform)
                            for (std::size_t i = 0; i < n_val; ++i) {
                                if (need1) C->v1[i] = vb[i];
                                if (need2) C->v2[i] = ua[i];
                            }
                    } else {
                        // Same batch path as Vinecop::logpdf, so validation losses are
                        // bitwise equal to that evaluation.
                        BatchScratch& S = batch_scratch();
                        S.ensure_lp(n_val);
                        PairCopula::score_batch(ua.data(), S.za.data(), n_val);
                        PairCopula::score_batch(vb.data(), S.zb.data(), n_val);
                        E.pc.logpdf_z_batch(ua.data(), vb.data(), S.za.data(), S.zb.data(),
                                            S.lp.data(), n_val);
                        for (std::size_t i = 0; i < n_val; ++i) val_out[i] += S.lp[i];
                        if (need_transform) {
                            if (need1)
                                E.pc.hfunc1_z_batch(ua.data(), vb.data(), S.za.data(), S.zb.data(),
                                                    C->v1.data(), n_val);
                            if (need2)
                                E.pc.hfunc2_z_batch(ua.data(), vb.data(), S.za.data(), S.zb.data(),
                                                    C->v2.data(), n_val);
                        }
                    }
                }
                if (need_transform) {
                    if (E.family == FAMILY_ATOMS8) E.pc.release_tables();
                    FitNode& nd = next[e];
                    nd.ends = {pe.a, pe.b};
                    if (need1) {
                        nd.own1.resize(n);
                        radix_rank(h2, nd.own1);
                        nd.rk1 = nd.own1.data();
                    }
                    if (need2) {
                        nd.own2.resize(n);
                        radix_rank(h1, nd.own2);
                        nd.rk2 = nd.own2.data();
                    }
                }
            }
        }
        for (const auto& E : tree) out.train_ll += E.mean_loglik();
        out.trees.push_back(std::move(tree));
        if (need_transform) {
            nodes = std::move(next);
            for (auto& nd : nodes) {
                if (!nd.own1.empty()) nd.rk1 = nd.own1.data();
                if (!nd.own2.empty()) nd.rk2 = nd.own2.data();
            }
            if (score) vcols = std::move(vnext);
        }
    }
    if (score) {
        out.losses.resize(n_val);
        for (std::size_t i = 0; i < n_val; ++i) out.losses[i] = -val_out[i];
    }
    return out;
}

}  // namespace

Vinecop::Vinecop(int dim, std::vector<std::vector<VineEdge>> trees, int trunc_lvl)
    : d_(dim), trees_(std::move(trees)) {
    if (d_ < 2) throw std::invalid_argument("dimension must be at least 2");
    if (static_cast<int>(trees_.size()) > d_ - 1) throw std::invalid_argument("too many trees");
    int m = d_;
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        const auto& tree = trees_[t];
        if (static_cast<int>(tree.size()) != m - 1) throw std::invalid_argument("tree has wrong number of edges");
        std::vector<int> parent(m);
        std::iota(parent.begin(), parent.end(), 0);
        auto find = [&](int x) {
            while (parent[x] != x) x = parent[x] = parent[parent[x]];
            return x;
        };
        for (const auto& e : tree) {
            if (e.a < 0 || e.a >= m || e.b < 0 || e.b >= m)
                throw std::invalid_argument("edge refers to missing node");
            if (e.a == e.b) throw std::invalid_argument("edge joins a node to itself");
            const int ra = find(e.a), rb = find(e.b);
            if (ra == rb) throw std::invalid_argument("edges do not form a tree");
            parent[ra] = rb;
            if (e.family != FAMILY_ATOMS8 && e.family != FAMILY_SINK4)
                throw std::invalid_argument("unknown pair-copula family");
        }
        m -= 1;
    }
    // Check that the stored variable sets, orientations and shared nodes follow the links
    // a/b between consecutive trees (as produced by select() and to_dict()).
    std::vector<std::vector<int>> vars_prev(d_);
    for (int j = 0; j < d_; ++j) vars_prev[j] = {j};
    for (std::size_t t = 0; t < trees_.size(); ++t) {
        const auto& tree = trees_[t];
        std::vector<std::vector<int>> vars_cur;
        vars_cur.reserve(tree.size());
        for (const auto& e : tree) {
            if (e.var_a < 0 || e.var_a >= d_ || e.var_b < 0 || e.var_b >= d_)
                throw std::invalid_argument("edge variable out of range");
            if (!std::is_sorted(e.conditioning.begin(), e.conditioning.end()) ||
                std::adjacent_find(e.conditioning.begin(), e.conditioning.end()) != e.conditioning.end())
                throw std::invalid_argument("conditioning set must be sorted and distinct");
            for (int x : e.conditioning)
                if (x < 0 || x >= d_) throw std::invalid_argument("conditioning variable out of range");
            const auto& A = vars_prev.at(e.a);
            const auto& B = vars_prev.at(e.b);
            const auto da = set_diff(A, B), db = set_diff(B, A), inter = set_inter(A, B);
            if (da.size() != 1 || db.size() != 1 || static_cast<int>(inter.size()) != static_cast<int>(t))
                throw std::invalid_argument("edge links do not match a vine tree");
            if (da[0] != e.var_a || db[0] != e.var_b || inter != e.conditioning)
                throw std::invalid_argument("edge variables or conditioning set do not match its links");
            if (t == 0) {
                if (e.s != -1) throw std::invalid_argument("tree 0 edge has a shared node");
            } else {
                const auto& pa = trees_[t - 1].at(e.a);
                const auto& pb = trees_[t - 1].at(e.b);
                const std::pair<int, int> ea{pa.a, pa.b}, eb{pb.a, pb.b};
                int shared = -1, count = 0;
                for (int x : {ea.first, ea.second})
                    for (int y : {eb.first, eb.second})
                        if (x == y) {
                            shared = x;
                            ++count;
                        }
                if (count != 1 || e.s != shared)
                    throw std::invalid_argument("edge shared node does not match its links");
            }
            vars_cur.push_back(set_union(A, B));
        }
        vars_prev = std::move(vars_cur);
    }
    trunc_lvl_ = trunc_lvl < 0 ? static_cast<int>(trees_.size())
                               : std::min(trunc_lvl, static_cast<int>(trees_.size()));
    for (const auto& tree : trees_)
        for (const auto& e : tree) train_ll_ += e.mean_loglik();
}

double Vinecop::npars() const {
    double k = 0.0;
    for (int t = 0; t < trunc_lvl_; ++t)
        for (const auto& e : trees_[t]) k += e.npars();
    return k;
}

Vinecop Vinecop::select(const double* data, std::size_t n, int d, const VineControls& ctl,
                        const VineStructure* structure) {
    if (d < 2) throw std::invalid_argument("dimension must be at least 2");
    if (n < 10) throw std::invalid_argument("need at least 10 observations");
    if (n >= (std::size_t{1} << 31)) throw std::invalid_argument("too many observations");
    if (!ctl.family_atoms8 && !ctl.family_sink4) throw std::invalid_argument("no pair-copula family allowed");
    const int max_trees = ctl.trunc_lvl < 0 ? d - 1 : std::min(ctl.trunc_lvl, d - 1);
    // Fixed structure: per tree, the edges as (sorted conditioned pair, sorted conditioning set).
    std::vector<std::vector<std::pair<std::pair<int, int>, std::vector<int>>>> fixed;
    if (structure) {
        if (static_cast<int>(structure->size()) != d - 1)
            throw std::invalid_argument("structure must list d - 1 trees");
        for (int t = 0; t < d - 1; ++t) {
            const auto& tree = (*structure)[t];
            if (static_cast<int>(tree.size()) != d - 1 - t)
                throw std::invalid_argument("structure: tree has wrong number of edges");
            auto& out = fixed.emplace_back();
            for (const auto& e : tree) {
                if (static_cast<int>(e.size()) != t + 2) throw std::invalid_argument("structure: edge has wrong size");
                for (int x : e)
                    if (x < 0 || x >= d) throw std::invalid_argument("structure: variable out of range");
                if (e[0] == e[1]) throw std::invalid_argument("structure: edge repeats a variable");
                std::vector<int> cond(e.begin() + 2, e.end());
                std::sort(cond.begin(), cond.end());
                if (std::adjacent_find(cond.begin(), cond.end()) != cond.end())
                    throw std::invalid_argument("structure: conditioning set repeats a variable");
                if (std::binary_search(cond.begin(), cond.end(), e[0]) ||
                    std::binary_search(cond.begin(), cond.end(), e[1]))
                    throw std::invalid_argument("structure: conditioned variable in conditioning set");
                const std::pair<std::pair<int, int>, std::vector<int>> edge{
                    {std::min(e[0], e[1]), std::max(e[0], e[1])}, std::move(cond)};
                for (const auto& prev : out)
                    if (prev.first == edge.first && prev.second == edge.second)
                        throw std::invalid_argument("structure: duplicate edge in tree " + std::to_string(t + 1));
                out.push_back(edge);
            }
        }
    }
    const double nn = static_cast<double>(n);
    // Penalty per effective degree of freedom on the n * mean log-likelihood scale.
    const double pen = ctl.indep_criterion == 2 ? 0.5 * std::log(nn) : (ctl.indep_criterion == 1 ? 1.0 : 0.0);
    sink4::FitSettings s4set = ctl.sink4;
    s4set.num_threads = 1;

    // Shared lookup: u and z for every rank 0..n-1 on the grid (i + 1) / (n + 1).
    std::vector<double> u_of(n), z_of(n);
    for (std::size_t i = 0; i < n; ++i) u_of[i] = static_cast<double>(i + 1) / static_cast<double>(n + 1);
    PairCopula::score_batch(u_of.data(), z_of.data(), n);
    std::unique_ptr<sink4::RankBins> sink4_bins;
    if (ctl.family_sink4) sink4_bins = std::make_unique<sink4::RankBins>(n);

    Vinecop V;
    V.d_ = d;
    std::vector<Node> nodes(d);
    auto init_rank_column = [&](int j) {
        std::vector<double> col(n);
        for (std::size_t i = 0; i < n; ++i) col[i] = data[i * d + j];
        radix_rank(col, nodes[j].rk1);
        nodes[j].rk2 = nodes[j].rk1;
        nodes[j].ends = {j, j};
        nodes[j].vars = {j};
    };
    if (n < 4096)
        for (int j = 0; j < d; ++j) init_rank_column(j);
    else
        parallel_for(d, ctl.num_threads, init_rank_column);

    // Trees above the truncation level are completed with independence copulas, so the vine
    // always has d - 1 trees and a full R-vine matrix (as in vinecopulib).
    for (int lvl = 0; lvl < d - 1; ++lvl) {
        const int m = static_cast<int>(nodes.size());
        const bool fit_level = lvl < max_trees;
        struct Cand { int a, b, s; };
        std::vector<Cand> cand;
        for (int a = 0; a < m; ++a)
            for (int b = a + 1; b < m; ++b) {
                if (lvl == 0) {
                    cand.push_back({a, b, -1});
                    continue;
                }
                // Proximity condition: the two edges share exactly one node.
                const auto& ea = nodes[a].ends;
                const auto& eb = nodes[b].ends;
                int s = -1, cnt = 0;
                for (int x : {ea.first, ea.second})
                    for (int y : {eb.first, eb.second})
                        if (x == y) {
                            s = x;
                            ++cnt;
                        }
                if (cnt == 1) cand.push_back({a, b, s});
            }
        if (structure) {  // keep only the edges of the given tree, in the given order
            std::vector<Cand> keep;
            keep.reserve(fixed[lvl].size());
            for (const auto& f : fixed[lvl]) {
                bool found = false;
                for (const Cand& c : cand) {
                    const auto& A = nodes[c.a].vars;
                    const auto& B = nodes[c.b].vars;
                    const auto da = set_diff(A, B), db = set_diff(B, A);
                    if (da.size() != 1 || db.size() != 1) continue;
                    const std::pair<int, int> cp{std::min(da[0], db[0]), std::max(da[0], db[0])};
                    const auto cond = set_inter(A, B);
                    if (f.first == cp && f.second == cond) {
                        keep.push_back(c);
                        found = true;
                        break;
                    }
                }
                if (!found)
                    throw std::invalid_argument("structure is not a valid R-vine (tree " +
                                                std::to_string(lvl + 1) + ")");
            }
            if (static_cast<int>(keep.size()) != m - 1)
                throw std::invalid_argument("structure is not a valid R-vine (tree " + std::to_string(lvl + 1) +
                                            ")");
            cand = std::move(keep);
        }
        auto ranks = [&](const Node& nd, int s) -> const std::vector<int>& {
            return use_side1(nd.ends, s) ? nd.rk1 : nd.rk2;
        };
        // Every candidate is fitted with each allowed family; the criterion picks the family
        // (ties keep ATOMS8). The chosen fit's log-likelihood is the spanning-tree weight.
        std::vector<VineEdge> fitted(cand.size());
        for (auto& f : fitted) f.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
        std::vector<int> iters(cand.size(), 0);
        int pool_threads = ctl.num_threads;
#if !defined(ATOMVINE_NO_THREADS)
        if (pool_threads <= 0) {
            const unsigned hw = std::thread::hardware_concurrency();
            pool_threads = hw ? static_cast<int>(hw) : 1;
        }
#else
        pool_threads = 1;
#endif
        if (pool_threads < 1) pool_threads = 1;
        const int active_edges = std::min(pool_threads, std::max(1, static_cast<int>(cand.size())));
        const int sink4_threads = std::max(1, pool_threads / active_edges);
        if (fit_level) parallel_for(static_cast<int>(cand.size()), ctl.num_threads, [&](int c) {
            const auto& ra = ranks(nodes[cand[c].a], cand[c].s);
            const auto& rb = ranks(nodes[cand[c].b], cand[c].s);
            VineEdge& F = fitted[c];
            double best = -std::numeric_limits<double>::infinity();
            if (ctl.family_atoms8) {
                F.pc = PairCopula::fit_ranks(ra.data(), rb.data(), n, u_of.data(), z_of.data(), ctl.fit);
                iters[c] += F.pc.iterations();
                best = nn * F.pc.mean_loglik() - pen * F.pc.edf();
            }
            if (ctl.family_sink4) {
                // The columns are exact pseudo-observations (ranks on the grid i / (n + 1)), so
                // bin them straight from the ranks; sink4's rank step is the identity on them.
                std::vector<std::int64_t> N(sink4::M * sink4::M);
                sink4_bins->counts(ra.data(), rb.data(), n, N.data());
                sink4::FitSettings edge_s4 = s4set;
                edge_s4.num_threads = sink4_threads;
                sink4::Copula s4 = sink4::Copula::fit_counts(N.data(), edge_s4);
                iters[c] += s4.iterations();
                // Exact log-likelihood at the data (the fit reports the binned one), so that it
                // is comparable with ATOMS8's in the family choice and the spanning tree.
                const double ll = s4.loglik_ranks(ra.data(), rb.data(), u_of.data(), n) / nn;
                const double edf = s4.edf();
                if (!ctl.family_atoms8 || nn * ll - pen * edf > best) {
                    F.family = FAMILY_SINK4;
                    F.s4 = std::move(s4);
                    F.s4_edf = edf;
                    F.s4_mean_loglik = ll;
                    F.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
                }
            }
        });
        if (fit_level)
            for (std::size_t c = 0; c < cand.size(); ++c) {
                V.fits_ += static_cast<int>(ctl.family_atoms8) + static_cast<int>(ctl.family_sink4);
                V.iters_ += iters[c];
            }

        // Maximum spanning tree on fitted log-likelihood (Kruskal).
        std::vector<std::size_t> order(cand.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        std::stable_sort(order.begin(), order.end(), [&](std::size_t x, std::size_t y) {
            return fitted[x].mean_loglik() > fitted[y].mean_loglik();
        });
        std::vector<int> comp(m);
        std::iota(comp.begin(), comp.end(), 0);
        auto find = [&](int x) {
            while (comp[x] != x) x = comp[x] = comp[comp[x]];
            return x;
        };
        std::vector<std::size_t> chosen;
        for (std::size_t oi : order) {
            const int ra = find(cand[oi].a), rb = find(cand[oi].b);
            if (ra != rb) {
                comp[ra] = rb;
                chosen.push_back(oi);
            }
            if (static_cast<int>(chosen.size()) == m - 1) break;
        }
        if (static_cast<int>(chosen.size()) != m - 1) throw std::runtime_error("could not span the tree");
        std::sort(chosen.begin(), chosen.end());

        // Kept edges: record them and transform their columns for the next tree.
        std::vector<Node> next(chosen.size());
        std::vector<VineEdge> tree(chosen.size());
        // Edge bookkeeping is tiny; doing it on the calling thread avoids waking workers.
        for (std::size_t e = 0; e < chosen.size(); ++e) {
            const Cand& cd = cand[chosen[e]];
            VineEdge& E = tree[e];
            E = std::move(fitted[chosen[e]]);
            E.a = cd.a;
            E.b = cd.b;
            E.s = cd.s;
            if (fit_level && ctl.indep_criterion > 0) {
                const double gain = nn * E.mean_loglik();
                const double cost = ctl.indep_criterion == 2 ? 0.5 * E.edf() * std::log(nn) : E.edf();
                if (gain <= cost) {
                    E.family = FAMILY_ATOMS8;
                    E.s4 = sink4::Copula();
                    E.s4_edf = E.s4_mean_loglik = 0.0;
                    E.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
                }
            }
            const auto& A = nodes[cd.a].vars;
            const auto& B = nodes[cd.b].vars;
            E.var_a = set_diff(A, B).at(0);
            E.var_b = set_diff(B, A).at(0);
            E.conditioning = set_inter(A, B);
            next[e].ends = {cd.a, cd.b};
            next[e].vars = set_union(A, B);
        }
        if (lvl + 1 < max_trees) {  // only fitted trees need transformed columns
            // Build this tree's ATOMS8 h-tables together (parallel over grid rows), then transform.
            std::vector<const PairCopula*> pcs;
            for (const auto& E : tree)
                if (E.family == FAMILY_ATOMS8) pcs.push_back(&E.pc);
            if (!pcs.empty()) PairCopula::prepare_many(pcs.data(), pcs.size(), ctl.num_threads);
            parallel_for(static_cast<int>(chosen.size()), ctl.num_threads, [&](int e) {
                const Cand& cd = cand[chosen[e]];
                const VineEdge& E = tree[e];
                const auto& ra = ranks(nodes[cd.a], cd.s);
                const auto& rb = ranks(nodes[cd.b], cd.s);
                std::vector<double> h1(n), h2(n);
                if (E.family == FAMILY_SINK4) {
                    // h1 = h(a | b) = hfunc2, h2 = h(b | a) = hfunc1
                    std::vector<double> u(n), v(n);
                    for (std::size_t i = 0; i < n; ++i) {
                        u[i] = u_of[ra[i]];
                        v[i] = u_of[rb[i]];
                    }
                    E.s4.eval_batch(u.data(), v.data(), nullptr, h2.data(), h1.data(), n);
                } else if (E.pc.is_independence()) {
                    for (std::size_t i = 0; i < n; ++i) {
                        h1[i] = u_of[ra[i]];  // h(a | b) = u_a
                        h2[i] = u_of[rb[i]];  // h(b | a) = u_b
                    }
                } else {
                    transform_ranks_batch(E.pc, ra.data(), rb.data(), n, u_of, z_of, h2, h1);
                }
                // Later uses rebuild the tables on demand; dropping them here bounds the
                // memory of selection to one tree's tables.
                if (E.family == FAMILY_ATOMS8) E.pc.release_tables();
                Node& nd = next[e];
                radix_rank(h2, nd.rk1);
                radix_rank(h1, nd.rk2);
            });
        }
        for (const auto& E : tree) V.train_ll_ += E.mean_loglik();
        V.trees_.push_back(std::move(tree));
        nodes = std::move(next);
    }
    V.trunc_lvl_ = max_trees;
    release_thread_scratch();
    return V;
}

StructureFitBatch Vinecop::fit_structures_impl(const double* data, std::size_t n, int d,
                                               const std::vector<VineStructure>& structures,
                                               const VineControls& ctl, const double* validation,
                                               std::size_t n_val, bool keep_vines) {
    if (d < 2) throw std::invalid_argument("dimension must be at least 2");
    if (n < 10) throw std::invalid_argument("need at least 10 observations");
    if (n >= (std::size_t{1} << 31)) throw std::invalid_argument("too many observations");
    if (!ctl.family_atoms8 && !ctl.family_sink4)
        throw std::invalid_argument("no pair-copula family allowed");
    const int M = static_cast<int>(structures.size());
    StructureFitBatch result;
    if (M == 0) return result;

    // Validate and plan every structure before starting the fits.
    std::vector<FixedPlan> plans;
    plans.reserve(M);
    for (const auto& s : structures) plans.push_back(build_fixed_plan(s, d));

    const double nn = static_cast<double>(n);
    const double pen =
        ctl.indep_criterion == 2 ? 0.5 * std::log(nn) : (ctl.indep_criterion == 1 ? 1.0 : 0.0);
    sink4::FitSettings s4set = ctl.sink4;
    s4set.num_threads = 1;
    const int max_trees = ctl.trunc_lvl < 0 ? d - 1 : std::min(ctl.trunc_lvl, d - 1);

    // Shared rank grid and training ranks of the raw variables.
    std::vector<double> u_of(n), z_of(n);
    for (std::size_t i = 0; i < n; ++i) u_of[i] = static_cast<double>(i + 1) / static_cast<double>(n + 1);
    PairCopula::score_batch(u_of.data(), z_of.data(), n);
    std::unique_ptr<sink4::RankBins> sink4_bins;
    if (ctl.family_sink4) sink4_bins = std::make_unique<sink4::RankBins>(n);
    std::vector<std::vector<int>> init_ranks(d);
    parallel_for(d, ctl.num_threads, [&](int j) {
        std::vector<double> col(n);
        for (std::size_t i = 0; i < n; ++i) col[i] = data[i * d + j];
        radix_rank(col, init_ranks[j]);
    });

    const bool score = validation != nullptr && n_val > 0;
    // Raw validation columns and their normal scores (computed once per variable).
    std::vector<std::vector<double>> root_v, root_z;
    if (score) {
        root_v.resize(d);
        root_z.resize(d);
        for (int j = 0; j < d; ++j) {
            root_v[j].resize(n_val);
            root_z[j].resize(n_val);
            for (std::size_t i = 0; i < n_val; ++i) root_v[j][i] = validation[i * d + j];
            PairCopula::score_batch(root_v[j].data(), root_z[j].data(), n_val);
        }
    }

    if (keep_vines) result.vines.resize(M);
    if (score) result.losses.assign(static_cast<std::size_t>(n_val) * M, 0.0);

    // Fitted edge state shared by all candidate occurrences in the current chunk with the same
    // recursive edge identity (same pair of parent edge groups and sides, hence the same
    // transformed data). Normal scores of validation columns and per-edge losses are not
    // retained: scores are recomputed from the parent columns on demand and losses are streamed
    // into the candidates per row block.
    struct GroupState {
        EdgeFitInfo fit;
        bool need1 = false, need2 = false;  // forward table h1 / h2 directions needed
        std::vector<int> rk1, rk2;          // training ranks of side 1 / side 2
        std::vector<double> v1, v2;         // validation columns
    };
    struct Occ {
        int cand = 0, edge = 0;
        int ga = 0, gb = 0;  // parent group ids (t > 0) or raw variable indices (t == 0)
        int sa = 0, sb = 0;  // parent sides: 1 or 2 (0 for raw variables)
        int gid = 0;
    };
    struct Candidate {
        std::vector<std::vector<VineEdge>> trees;
        std::vector<double> val_out;
        double train_ll = 0.0;
        int fits = 0, iters = 0;
    };

    auto apply_indep = [&](EdgeFitInfo& info) {
        if (ctl.indep_criterion > 0) {
            const double gain = nn * info.edge.mean_loglik();
            const double cost =
                ctl.indep_criterion == 2 ? 0.5 * info.edge.edf() * std::log(nn) : info.edge.edf();
            if (gain <= cost) {
                info.edge.family = FAMILY_ATOMS8;
                info.edge.s4 = sink4::Copula();
                info.edge.s4_edf = info.edge.s4_mean_loglik = 0.0;
                info.edge.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
            }
        }
    };

    // Tree-1 pair fits depend only on the variable pair, so share them across candidate
    // chunks (only the fitted edge metadata; transforms are recomputed per chunk).
    std::vector<std::unique_ptr<EdgeFitInfo>> tree1_cache(static_cast<std::size_t>(d) * d);

    // Chunk candidate structures to bound per-unique-group training/validation state
    // (O(chunk * d * (n_train + n_val)) instead of O(M * d * ...)). Losses are accumulated in
    // candidate edge order per row, so results are independent of the chunk size. Use 16
    // candidates when the worst-case two-level group state stays under ~96 MiB, else 8.
    const double bytes_per_candidate =
        2.0 * static_cast<double>(d - 1) *
        (2.0 * static_cast<double>(n) * sizeof(int) +
         (score ? 2.0 * static_cast<double>(n_val) * sizeof(double) : 0.0));
    const int candidate_chunk =
        bytes_per_candidate * 16.0 <= 96.0 * 1024.0 * 1024.0 ? 16 : 8;
    const int table_batch = 16;
    const bool use_tree1_cache = M > candidate_chunk;
    const std::size_t val_block = 2048;  // multiple of 4: SIMD tail alignment is preserved

    for (int m0 = 0; m0 < M; m0 += candidate_chunk) {
        const int C = std::min(candidate_chunk, M - m0);
        std::vector<Candidate> cands(C);
        for (int c = 0; c < C; ++c) {
            if (keep_vines) cands[c].trees.resize(d - 1);
            if (score) cands[c].val_out.assign(n_val, 0.0);
        }
        std::vector<GroupState> prev_groups;
        std::vector<std::vector<int>> prev_occ;

        for (int lvl = 0; lvl < max_trees; ++lvl) {
            const int m_edges = d - 1 - lvl;
            const bool need_transform = lvl + 1 < max_trees;
            // Per-candidate edge directions needed by the next tree.
            std::vector<std::vector<unsigned char>> need1_c(C), need2_c(C);
            if (need_transform) {
                for (int c = 0; c < C; ++c) {
                    need1_c[c].assign(m_edges, 0);
                    need2_c[c].assign(m_edges, 0);
                    const auto& pedges = plans[m0 + c].trees[lvl];
                    for (const PlanEdge& ce : plans[m0 + c].trees[lvl + 1]) {
                        for (int side = 0; side < 2; ++side) {
                            const int node = side == 0 ? ce.a : ce.b;
                            const PlanEdge& pe = pedges[node];
                            if (ce.s == pe.a)
                                need1_c[c][node] = 1;
                            else
                                need2_c[c][node] = 1;
                        }
                    }
                }
            }

            std::vector<GroupState> groups;
            std::vector<int> rep_idx, occ_count;
            std::vector<Occ> occs;
            std::vector<std::vector<int>> cur_occ(C);
            using Key = std::array<long long, 5>;
            std::map<Key, int> key_to_gid;
            for (int c = 0; c < C; ++c) {
                cur_occ[c].resize(m_edges);
                const auto& pedges = plans[m0 + c].trees[lvl];
                for (int e = 0; e < m_edges; ++e) {
                    const PlanEdge& pe = pedges[e];
                    int ga, gb, sa, sb;
                    if (lvl == 0) {
                        ga = pe.var_a;
                        gb = pe.var_b;
                        sa = sb = 0;
                    } else {
                        ga = prev_occ[c][pe.a];
                        gb = prev_occ[c][pe.b];
                        const auto& prev_pedges = plans[m0 + c].trees[lvl - 1];
                        sa = (pe.s == prev_pedges[pe.a].a) ? 1 : 2;
                        sb = (pe.s == prev_pedges[pe.b].a) ? 1 : 2;
                    }
                    const Key key{lvl == 0 ? 0LL : 1LL, ga, sa, gb, sb};
                    auto it = key_to_gid.find(key);
                    int gid;
                    if (it == key_to_gid.end()) {
                        gid = static_cast<int>(groups.size());
                        key_to_gid.emplace(key, gid);
                        groups.emplace_back();
                        rep_idx.push_back(static_cast<int>(occs.size()));
                        occ_count.push_back(0);
                    } else {
                        gid = it->second;
                    }
                    cur_occ[c][e] = gid;
                    ++occ_count[gid];
                    Occ o{c, e, ga, gb, sa, sb, gid};
                    occs.push_back(o);
                    if (need_transform) {
                        if (need1_c[c][e]) groups[gid].need1 = true;
                        if (need2_c[c][e]) groups[gid].need2 = true;
                    }
                }
            }
            const int G = static_cast<int>(groups.size());

            // Fit each unique edge once (parallel across unique edges).
            parallel_for(G, ctl.num_threads, [&](int g) {
                GroupState& gs = groups[g];
                const Occ* rep = &occs[rep_idx[g]];
                const int* ra = nullptr;
                const int* rb = nullptr;
                if (lvl == 0) {
                    ra = init_ranks[rep->ga].data();
                    rb = init_ranks[rep->gb].data();
                    const std::size_t key = static_cast<std::size_t>(rep->ga) * d + rep->gb;
                    if (use_tree1_cache && tree1_cache[key]) {
                        gs.fit = *tree1_cache[key];
                        return;
                    }
                    EdgeFitInfo info = fit_one_edge(ra, rb, n, u_of.data(), z_of.data(), ctl, s4set,
                                                    nn, pen, sink4_bins.get());
                    apply_indep(info);
                    gs.fit = std::move(info);
                    if (use_tree1_cache)
                        tree1_cache[key] = std::make_unique<EdgeFitInfo>(gs.fit);
                } else {
                    const GroupState& PA = prev_groups[rep->ga];
                    const GroupState& PB = prev_groups[rep->gb];
                    ra = (rep->sa == 1 ? PA.rk1 : PA.rk2).data();
                    rb = (rep->sb == 1 ? PB.rk1 : PB.rk2).data();
                    EdgeFitInfo info = fit_one_edge(ra, rb, n, u_of.data(), z_of.data(), ctl, s4set,
                                                    nn, pen, sink4_bins.get());
                    apply_indep(info);
                    gs.fit = std::move(info);
                }
            });

            // Validation losses streamed per row block into the candidates in edge order. The
            // per-group z columns are not stored; parent normal scores are recomputed per
            // block (ATOMS8 only; sink4 and independence edges need none).
            if (score) {
                const std::size_t max_block = std::min<std::size_t>(val_block, n_val);
                const int Gprev = lvl == 0 ? 0 : static_cast<int>(prev_groups.size());
                std::vector<unsigned char> pz_need1(Gprev, 0), pz_need2(Gprev, 0);
                bool any_pz1 = false, any_pz2 = false;
                if (lvl > 0) {
                    for (int g = 0; g < G; ++g) {
                        const VineEdge& E = groups[g].fit.edge;
                        if (E.family != FAMILY_ATOMS8 || E.pc.is_independence()) continue;
                        const Occ* rep = &occs[rep_idx[g]];
                        if (rep->sa == 1) {
                            pz_need1[rep->ga] = 1;
                            any_pz1 = true;
                        } else {
                            pz_need2[rep->ga] = 1;
                            any_pz2 = true;
                        }
                        if (rep->sb == 1) {
                            pz_need1[rep->gb] = 1;
                            any_pz1 = true;
                        } else {
                            pz_need2[rep->gb] = 1;
                            any_pz2 = true;
                        }
                    }
                }
                std::vector<double> pz1, pz2;
                if (any_pz1) pz1.assign(static_cast<std::size_t>(Gprev) * max_block, 0.0);
                if (any_pz2) pz2.assign(static_cast<std::size_t>(Gprev) * max_block, 0.0);
                std::vector<double> block_loss(static_cast<std::size_t>(G) * max_block);
                for (std::size_t b0 = 0; b0 < n_val; b0 += val_block) {
                    const std::size_t nb = std::min(val_block, n_val - b0);
                    if (lvl > 0 && (any_pz1 || any_pz2)) {
                        parallel_for(Gprev, ctl.num_threads, [&](int p) {
                            if (pz_need1[p])
                                PairCopula::score_batch(
                                    prev_groups[p].v1.data() + b0,
                                    pz1.data() + static_cast<std::size_t>(p) * max_block, nb);
                            if (pz_need2[p])
                                PairCopula::score_batch(
                                    prev_groups[p].v2.data() + b0,
                                    pz2.data() + static_cast<std::size_t>(p) * max_block, nb);
                        });
                    }
                    parallel_for(G, ctl.num_threads, [&](int g) {
                        const GroupState& gs = groups[g];
                        const Occ* rep = &occs[rep_idx[g]];
                        double* out = block_loss.data() + static_cast<std::size_t>(g) * max_block;
                        const VineEdge& E = gs.fit.edge;
                        if (E.family == FAMILY_ATOMS8 && E.pc.is_independence()) {
                            std::fill(out, out + nb, 0.0);
                            return;
                        }
                        const double *ua = nullptr, *za = nullptr, *ub = nullptr, *zb = nullptr;
                        if (lvl == 0) {
                            ua = root_v[rep->ga].data() + b0;
                            ub = root_v[rep->gb].data() + b0;
                            if (E.family == FAMILY_ATOMS8) {
                                za = root_z[rep->ga].data() + b0;
                                zb = root_z[rep->gb].data() + b0;
                            }
                        } else {
                            const GroupState& PA = prev_groups[rep->ga];
                            const GroupState& PB = prev_groups[rep->gb];
                            ua = (rep->sa == 1 ? PA.v1 : PA.v2).data() + b0;
                            ub = (rep->sb == 1 ? PB.v1 : PB.v2).data() + b0;
                            if (E.family == FAMILY_ATOMS8) {
                                za = (rep->sa == 1 ? pz1 : pz2).data() +
                                     static_cast<std::size_t>(rep->ga) * max_block;
                                zb = (rep->sb == 1 ? pz1 : pz2).data() +
                                     static_cast<std::size_t>(rep->gb) * max_block;
                            }
                        }
                        if (E.family == FAMILY_SINK4) {
                            for (std::size_t i = 0; i < nb; ++i) out[i] = E.s4.logpdf(ua[i], ub[i]);
                        } else {
                            E.pc.logpdf_z_batch(ua, ub, za, zb, out, nb);
                        }
                    });
                    parallel_for(C, ctl.num_threads, [&](int c) {
                        std::vector<double>& vo = cands[c].val_out;
                        for (int e = 0; e < m_edges; ++e) {
                            const int gid = cur_occ[c][e];
                            const double* gl =
                                block_loss.data() + static_cast<std::size_t>(gid) * max_block;
                            for (std::size_t i = 0; i < nb; ++i) vo[b0 + i] += gl[i];
                        }
                    });
                }
            }

            // Build tables per batch of unique edges (reusing the atom grid across the batch),
            // then compute the next-tree training ranks and validation columns of every edge.
            if (need_transform) {
                for (int b0 = 0; b0 < G; b0 += table_batch) {
                    const int b1 = std::min(G, b0 + table_batch);
                    std::vector<const PairCopula*> pcs;
                    std::vector<unsigned char> n1, n2;
                    std::vector<int> gids;
                    for (int g = b0; g < b1; ++g) {
                        GroupState& gs = groups[g];
                        const VineEdge& E = gs.fit.edge;
                        if (E.family != FAMILY_ATOMS8 || E.pc.is_independence()) continue;
                        if (!gs.need1 && !gs.need2) continue;
                        pcs.push_back(&E.pc);
                        n1.push_back(gs.need1 ? 1 : 0);
                        n2.push_back(gs.need2 ? 1 : 0);
                        gids.push_back(g);
                    }
                    if (!pcs.empty())
                        PairCopula::prepare_many_dirs(pcs.data(), n1.data(), n2.data(), pcs.size(),
                                                      ctl.num_threads, false);
                    parallel_for(b1 - b0, ctl.num_threads, [&](int gi) {
                        const int g = b0 + gi;
                        GroupState& gs = groups[g];
                        const Occ* rep = &occs[rep_idx[g]];
                        const int* ra = nullptr;
                        const int* rb = nullptr;
                        const double *ua = nullptr, *ub = nullptr;
                        if (lvl == 0) {
                            ra = init_ranks[rep->ga].data();
                            rb = init_ranks[rep->gb].data();
                            if (score) {
                                ua = root_v[rep->ga].data();
                                ub = root_v[rep->gb].data();
                            }
                        } else {
                            const GroupState& PA = prev_groups[rep->ga];
                            const GroupState& PB = prev_groups[rep->gb];
                            ra = (rep->sa == 1 ? PA.rk1 : PA.rk2).data();
                            rb = (rep->sb == 1 ? PB.rk1 : PB.rk2).data();
                            if (score) {
                                ua = (rep->sa == 1 ? PA.v1 : PA.v2).data();
                                ub = (rep->sb == 1 ? PB.v1 : PB.v2).data();
                            }
                        }
                        const VineEdge& E = gs.fit.edge;
                        if (E.family == FAMILY_ATOMS8 && E.pc.is_independence()) {
                            if (gs.need1) {
                                std::vector<double> h(n);
                                for (std::size_t i = 0; i < n; ++i) h[i] = u_of[rb[i]];
                                radix_rank(h, gs.rk1);
                            }
                            if (gs.need2) {
                                std::vector<double> h(n);
                                for (std::size_t i = 0; i < n; ++i) h[i] = u_of[ra[i]];
                                radix_rank(h, gs.rk2);
                            }
                            if (score) {
                                if (gs.need1) gs.v1.assign(ub, ub + n_val);
                                if (gs.need2) gs.v2.assign(ua, ua + n_val);
                            }
                        } else if (E.family == FAMILY_ATOMS8) {
                            if (gs.need1 || gs.need2) {
                                std::vector<double> h1, h2;
                                if (gs.need2) h1.resize(n);
                                if (gs.need1) h2.resize(n);
                                transform_ranks_batch(E.pc, ra, rb, n, u_of, z_of, h2, h1,
                                                      gs.need1, gs.need2);
                                if (gs.need1) radix_rank(h2, gs.rk1);
                                if (gs.need2) radix_rank(h1, gs.rk2);
                                if (score) {
                                    const double* pza = nullptr;
                                    const double* pzb = nullptr;
                                    if (lvl == 0) {
                                        pza = root_z[rep->ga].data();
                                        pzb = root_z[rep->gb].data();
                                    } else {
                                        ValScratch& VS = val_scratch();
                                        if (VS.za.size() < n_val) VS.za.resize(n_val);
                                        if (VS.zb.size() < n_val) VS.zb.resize(n_val);
                                        const GroupState& PA = prev_groups[rep->ga];
                                        const GroupState& PB = prev_groups[rep->gb];
                                        const double* va =
                                            (rep->sa == 1 ? PA.v1 : PA.v2).data();
                                        const double* vb =
                                            (rep->sb == 1 ? PB.v1 : PB.v2).data();
                                        PairCopula::score_batch(va, VS.za.data(), n_val);
                                        PairCopula::score_batch(vb, VS.zb.data(), n_val);
                                        pza = VS.za.data();
                                        pzb = VS.zb.data();
                                    }
                                    if (gs.need1) {
                                        gs.v1.resize(n_val);
                                        E.pc.hfunc1_z_batch(ua, ub, pza, pzb, gs.v1.data(), n_val);
                                    }
                                    if (gs.need2) {
                                        gs.v2.resize(n_val);
                                        E.pc.hfunc2_z_batch(ua, ub, pza, pzb, gs.v2.data(), n_val);
                                    }
                                }
                            }
                        } else {
                            if (gs.need1) {
                                std::vector<double> h(n);
                                for (std::size_t i = 0; i < n; ++i)
                                    h[i] = E.s4.hfunc1(u_of[ra[i]], u_of[rb[i]]);
                                radix_rank(h, gs.rk1);
                            }
                            if (gs.need2) {
                                std::vector<double> h(n);
                                for (std::size_t i = 0; i < n; ++i)
                                    h[i] = E.s4.hfunc2(u_of[ra[i]], u_of[rb[i]]);
                                radix_rank(h, gs.rk2);
                            }
                            if (score) {
                                if (gs.need1) {
                                    gs.v1.resize(n_val);
                                    for (std::size_t i = 0; i < n_val; ++i)
                                        gs.v1[i] = E.s4.hfunc1(ua[i], ub[i]);
                                }
                                if (gs.need2) {
                                    gs.v2.resize(n_val);
                                    for (std::size_t i = 0; i < n_val; ++i)
                                        gs.v2[i] = E.s4.hfunc2(ua[i], ub[i]);
                                }
                            }
                        }
                    });
                    for (int g : gids) groups[g].fit.edge.pc.release_tables();
                }
            }

            // Attach edge fits to the candidate trees, accumulate train loglik / counts.
            if (keep_vines) {
                std::vector<int> remaining = occ_count;
                for (int c = 0; c < C; ++c) {
                    auto& tree = cands[c].trees[lvl];
                    tree.resize(m_edges);
                    const auto& pedges = plans[m0 + c].trees[lvl];
                    for (int e = 0; e < m_edges; ++e) {
                        const int gid = cur_occ[c][e];
                        GroupState& gs = groups[gid];
                        const PlanEdge& pe = pedges[e];
                        const bool last_occ = (--remaining[gid] == 0);
                        VineEdge E = last_occ ? std::move(gs.fit.edge) : gs.fit.edge;
                        E.a = pe.a;
                        E.b = pe.b;
                        E.s = pe.s;
                        E.var_a = pe.var_a;
                        E.var_b = pe.var_b;
                        E.conditioning = pe.conditioning;
                        cands[c].fits += gs.fit.fits;
                        cands[c].iters += gs.fit.iterations;
                        cands[c].train_ll += E.mean_loglik();
                        tree[e] = std::move(E);
                    }
                }
            }
            prev_groups = std::move(groups);
            prev_occ = std::move(cur_occ);
        }

        // Finalize this chunk: keep vines if requested, and write the loss columns into the
        // shared n_val x M matrix.
        for (int c = 0; c < C; ++c) {
            const int m = m0 + c;
            if (keep_vines) {
                // Trees above the truncation level are filled with independence edges.
                for (int lvl = max_trees; lvl < d - 1; ++lvl) {
                    const auto& pedges = plans[m].trees[lvl];
                    auto& tree = cands[c].trees[lvl];
                    tree.resize(pedges.size());
                    for (std::size_t e = 0; e < pedges.size(); ++e) {
                        const PlanEdge& pe = pedges[e];
                        VineEdge E;
                        E.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
                        E.a = pe.a;
                        E.b = pe.b;
                        E.s = pe.s;
                        E.var_a = pe.var_a;
                        E.var_b = pe.var_b;
                        E.conditioning = pe.conditioning;
                        cands[c].train_ll += E.mean_loglik();
                        tree[e] = std::move(E);
                    }
                }
                Vinecop v;
                v.d_ = d;
                v.trunc_lvl_ = max_trees;
                v.trees_ = std::move(cands[c].trees);
                v.train_ll_ = cands[c].train_ll;
                v.fits_ = cands[c].fits;
                v.iters_ = cands[c].iters;
                result.vines[m] = std::move(v);
            }
            if (score)
                for (std::size_t i = 0; i < n_val; ++i)
                    result.losses[i * static_cast<std::size_t>(M) + m] = -cands[c].val_out[i];
        }
    }
    release_thread_scratch();
    return result;
}

StructureFitBatch Vinecop::fit_structures(const double* data, std::size_t n, int d,
                                          const std::vector<VineStructure>& structures,
                                          const VineControls& ctl, const double* validation,
                                          std::size_t n_val) {
    return fit_structures_impl(data, n, d, structures, ctl, validation, n_val, true);
}

std::vector<double> Vinecop::fit_structures_losses(const double* data, std::size_t n, int d,
                                                   const std::vector<VineStructure>& structures,
                                                   const VineControls& ctl, const double* validation,
                                                   std::size_t n_val) {
    return fit_structures_impl(data, n, d, structures, ctl, validation, n_val, false).losses;
}

std::vector<double> Vinecop::logpdf(const double* data, std::size_t m, int num_threads) const {
    const int d = d_;
    std::vector<double> out(m, 0.0);
    {  // h-tables of every tree whose outputs feed a later tree, built together up front
        const std::size_t nt = std::min<std::size_t>(trees_.size(), static_cast<std::size_t>(trunc_lvl_));
        std::vector<const PairCopula*> pcs;
        for (std::size_t t = 0; t + 1 < nt; ++t)
            for (const auto& E : trees_[t])
                if (E.family == FAMILY_ATOMS8) pcs.push_back(&E.pc);
        if (!pcs.empty()) PairCopula::prepare_many(pcs.data(), pcs.size(), num_threads);
    }
    // Rows are independent: split them into blocks and propagate each block through the vine.
    // Use enough blocks per thread to balance the work (and keep the per-block overhead small).
    int nt_hint = num_threads;
#if !defined(ATOMVINE_NO_THREADS)
    if (nt_hint <= 0) {
        const unsigned hw = std::thread::hardware_concurrency();
        nt_hint = hw ? static_cast<int>(hw) : 1;
    }
#else
    nt_hint = 1;
#endif
    if (nt_hint < 1) nt_hint = 1;
    const std::size_t target = static_cast<std::size_t>(nt_hint) * 4;
    std::size_t block =
        std::max<std::size_t>(256, std::min<std::size_t>(4096, (m + target - 1) / target));
    // Multiples of 4 keep the SIMD/masked tail of every table kernel at the end of the input,
    // independent of the number of threads/block boundaries (bitwise thread-invariance).
    block = std::min<std::size_t>(4096, (block + 3) / 4 * 4);
    const int nblocks = static_cast<int>((m + block - 1) / block);
    parallel_for(nblocks, num_threads, [&](int bi) {
        const std::size_t lo = bi * block, hi = std::min(m, lo + block), k = hi - lo;
        struct Col {
            std::pair<int, int> ends;
            std::vector<double> v1, v2;
        };
        std::vector<Col> cols(d);
        for (int j = 0; j < d; ++j) {
            cols[j].ends = {j, j};
            cols[j].v1.resize(k);
            for (std::size_t i = 0; i < k; ++i) cols[j].v1[i] = data[(lo + i) * d + j];
            cols[j].v2 = cols[j].v1;
        }
        const std::size_t ntrees = std::min<std::size_t>(trees_.size(), static_cast<std::size_t>(trunc_lvl_));
        for (std::size_t t = 0; t < ntrees; ++t) {
            const auto& tree = trees_[t];
            const bool last = t + 1 == ntrees;
            std::vector<Col> next(tree.size());
            for (std::size_t e = 0; e < tree.size(); ++e) {
                const VineEdge& E = tree[e];
                const Col& A = cols[E.a];
                const Col& B = cols[E.b];
                const auto& ua = use_side1(A.ends, E.s) ? A.v1 : A.v2;
                const auto& vb = use_side1(B.ends, E.s) ? B.v1 : B.v2;
                Col& C = next[e];
                C.ends = {E.a, E.b};
                if (!last) {
                    C.v1.resize(k);
                    C.v2.resize(k);
                }
                if (E.family == FAMILY_SINK4) {
                    E.s4.eval_batch(ua.data(), vb.data(), out.data() + lo,
                                    last ? nullptr : C.v1.data(),
                                    last ? nullptr : C.v2.data(), k, true);
                } else if (E.pc.is_independence()) {
                    if (!last) {
                        for (std::size_t i = 0; i < k; ++i) {
                            C.v1[i] = vb[i];  // h(b | a) = v
                            C.v2[i] = ua[i];  // h(a | b) = u
                        }
                    }
                } else {
                    BatchScratch& S = batch_scratch();
                    S.ensure_lp(k);
                    PairCopula::score_batch(ua.data(), S.za.data(), k);
                    PairCopula::score_batch(vb.data(), S.zb.data(), k);
                    E.pc.logpdf_z_batch(ua.data(), vb.data(), S.za.data(), S.zb.data(),
                                        S.lp.data(), k);
                    for (std::size_t i = 0; i < k; ++i) out[lo + i] += S.lp[i];
                    if (!last) {
                        E.pc.hfunc1_z_batch(ua.data(), vb.data(), S.za.data(), S.zb.data(),
                                            C.v1.data(), k);  // h(b | a)
                        E.pc.hfunc2_z_batch(ua.data(), vb.data(), S.za.data(), S.zb.data(),
                                            C.v2.data(), k);  // h(a | b)
                    }
                }
            }
            cols = std::move(next);
        }
    });
    return out;
}

VineGradResult Vinecop::logpdf_grad(const double* data, std::size_t m, int num_threads,
                                    bool wrt_data) const {
    const int PF = Model::get().PF;
    std::vector<std::size_t> tree_off(trees_.size() + 1, 0);
    for (std::size_t t = 0; t < trees_.size(); ++t)
        tree_off[t + 1] = tree_off[t] + trees_[t].size();
    const std::size_t total_edges = tree_off.back();

    VineGradResult res;
    res.logpdf.assign(m, 0.0);
    res.grad_theta.assign(total_edges * static_cast<std::size_t>(PF), 0.0);
    if (wrt_data) res.grad_u.assign(m * static_cast<std::size_t>(d_), 0.0);

    const std::size_t ntrees =
        std::min(trees_.size(), static_cast<std::size_t>(std::max(0, trunc_lvl_)));
    if (ntrees == 0 || m == 0) return res;

    // Node wiring of each level: level 0 holds the d variables, level t+1 the edges of tree t.
    // The side choices (use_side1) depend only on this wiring, not on the points.
    std::vector<std::vector<std::pair<int, int>>> level_ends(ntrees + 1);
    level_ends[0].resize(static_cast<std::size_t>(d_));
    for (int j = 0; j < d_; ++j) level_ends[0][j] = {j, j};
    for (std::size_t t = 0; t < ntrees; ++t) {
        level_ends[t + 1].resize(trees_[t].size());
        for (std::size_t e = 0; e < trees_[t].size(); ++e)
            level_ends[t + 1][e] = {trees_[t][e].a, trees_[t][e].b};
    }

    // Gradient of the log-partition A(theta) is per edge, not per point: compute it once.
    std::vector<double> dA_all(total_edges * static_cast<std::size_t>(PF), 0.0);
    std::vector<char> indep(total_edges, 1);
    for (std::size_t t = 0; t < ntrees; ++t) {
        for (std::size_t e = 0; e < trees_[t].size(); ++e) {
            const PairCopula& pc = trees_[t][e].pc;
            const std::size_t gi = tree_off[t] + e;
            indep[gi] = pc.is_independence() ? 1 : 0;
            if (!indep[gi]) {
                const std::vector<double> dA = pc.log_normalizer_grad();
                std::copy(dA.begin(), dA.end(), dA_all.begin() + gi * PF);
            }
        }
    }

    struct BlockCol {
        std::vector<double> v1, v2;
    };
    struct BlockInput {
        std::vector<double> u, v;
    };

    const std::size_t block = 128;
    const std::size_t nblocks = (m + block - 1) / block;
    std::vector<std::vector<double>> partial_grad(
        nblocks, std::vector<double>(total_edges * static_cast<std::size_t>(PF), 0.0));

    parallel_for(static_cast<int>(nblocks), num_threads, [&](int bi) {
        const std::size_t lo = static_cast<std::size_t>(bi) * block;
        const std::size_t hi = std::min(m, lo + block);
        const int k = static_cast<int>(hi - lo);

        // ---- forward pass: propagate h-outputs and store each edge's (u, v) inputs ----
        std::vector<BlockCol> cols(static_cast<std::size_t>(d_));
        for (int j = 0; j < d_; ++j) {
            cols[j].v1.resize(k);
            cols[j].v2.resize(k);
            for (int i = 0; i < k; ++i) {
                const double x = data[(lo + static_cast<std::size_t>(i)) * d_ + j];
                cols[j].v1[i] = x;
                cols[j].v2[i] = x;
            }
        }
        std::vector<std::vector<BlockInput>> inputs(ntrees);
        for (std::size_t t = 0; t < ntrees; ++t) {
            const auto& tree = trees_[t];
            const bool last = (t + 1 == ntrees);
            inputs[t].resize(tree.size());
            std::vector<BlockCol> next(tree.size());
            if (!last)
                for (auto& C : next) {
                    C.v1.resize(k);
                    C.v2.resize(k);
                }
            for (std::size_t e = 0; e < tree.size(); ++e) {
                const VineEdge& E = tree[e];
                const bool sa1 = use_side1(level_ends[t][E.a], E.s);
                const bool sb1 = use_side1(level_ends[t][E.b], E.s);
                const auto& ua = sa1 ? cols[E.a].v1 : cols[E.a].v2;
                const auto& vb = sb1 ? cols[E.b].v1 : cols[E.b].v2;
                BlockInput& inp = inputs[t][e];
                inp.u = ua;
                inp.v = vb;
                const PairCopula& pc = E.pc;
                const bool is_indep = indep[tree_off[t] + e] != 0;
                for (int i = 0; i < k; ++i) {
                    const double u = inp.u[i], v = inp.v[i];
                    if (!is_indep) res.logpdf[lo + static_cast<std::size_t>(i)] += pc.logpdf(u, v);
                    if (!last) {
                        if (is_indep) {
                            next[e].v1[i] = v;  // h(v | u) = v
                            next[e].v2[i] = u;  // h(u | v) = u
                        } else {
                            next[e].v1[i] = pc.hfunc1_exact(u, v);
                            next[e].v2[i] = pc.hfunc2_exact(u, v);
                        }
                    }
                }
            }
            cols = std::move(next);
        }

        // ---- backward pass: reverse-mode through the exact pair gradients ----
        std::vector<BlockCol> adj_next(trees_[ntrees - 1].size());
        for (auto& C : adj_next) {
            C.v1.assign(k, 0.0);
            C.v2.assign(k, 0.0);
        }
        std::vector<double> dth_lp(PF), dth_h(PF);
        std::vector<double>& lgrad = partial_grad[static_cast<std::size_t>(bi)];

        for (std::size_t tt = ntrees; tt-- > 0;) {
            const std::size_t t = tt;
            const auto& tree = trees_[t];
            const bool need_adj = (t > 0 || wrt_data);
            const bool need_h = (t + 1 < ntrees);
            const std::size_t ncur =
                (t == 0) ? static_cast<std::size_t>(d_) : trees_[t - 1].size();
            std::vector<BlockCol> adj_cur;
            if (need_adj) {
                adj_cur.resize(ncur);
                for (auto& C : adj_cur) {
                    C.v1.assign(k, 0.0);
                    C.v2.assign(k, 0.0);
                }
            }
            for (std::size_t e = 0; e < tree.size(); ++e) {
                const VineEdge& E = tree[e];
                const std::size_t gi = tree_off[t] + e;
                const BlockInput& inp = inputs[t][e];
                const auto& w1 = adj_next[e].v1;  // adjoint of h1 = h(v | u)
                const auto& w2 = adj_next[e].v2;  // adjoint of h2 = h(u | v)
                const bool sa1 = use_side1(level_ends[t][E.a], E.s);
                const bool sb1 = use_side1(level_ends[t][E.b], E.s);
                if (indep[gi]) {
                    if (need_adj)
                        for (int i = 0; i < k; ++i) {
                            if (sa1)
                                adj_cur[E.a].v1[i] += w2[i];
                            else
                                adj_cur[E.a].v2[i] += w2[i];
                            if (sb1)
                                adj_cur[E.b].v1[i] += w1[i];
                            else
                                adj_cur[E.b].v2[i] += w1[i];
                        }
                    continue;
                }
                double* g = lgrad.data() + gi * PF;
                const double* dA = dA_all.data() + gi * PF;
                for (int i = 0; i < k; ++i) {
                    const double u = inp.u[i], v = inp.v[i];
                    double du = 0.0, dv = 0.0;
                    E.pc.logpdf_grad(u, v, dA, dth_lp.data(), &du, &dv);
                    for (int p = 0; p < PF; ++p) g[p] += dth_lp[p];
                    if (need_h) {
                        const double W1 = w1[i], W2 = w2[i];
                        if (W1 != 0.0) {
                            double hu, hv;
                            E.pc.hfunc1_exact(u, v, dth_h.data(), &hu, &hv);
                            for (int p = 0; p < PF; ++p) g[p] += W1 * dth_h[p];
                            du += W1 * hu;
                            dv += W1 * hv;
                        }
                        if (W2 != 0.0) {
                            double hu, hv;
                            E.pc.hfunc2_exact(u, v, dth_h.data(), &hu, &hv);
                            for (int p = 0; p < PF; ++p) g[p] += W2 * dth_h[p];
                            du += W2 * hu;
                            dv += W2 * hv;
                        }
                    }
                    if (need_adj) {
                        if (sa1)
                            adj_cur[E.a].v1[i] += du;
                        else
                            adj_cur[E.a].v2[i] += du;
                        if (sb1)
                            adj_cur[E.b].v1[i] += dv;
                        else
                            adj_cur[E.b].v2[i] += dv;
                    }
                }
            }
            if (t == 0 && wrt_data)
                for (int j = 0; j < d_; ++j)
                    for (int i = 0; i < k; ++i)
                        res.grad_u[(lo + static_cast<std::size_t>(i)) * d_ + j] =
                            adj_cur[j].v1[i] + adj_cur[j].v2[i];
            adj_next = std::move(adj_cur);
        }
    });

    for (const auto& pg : partial_grad)
        for (std::size_t idx = 0; idx < res.grad_theta.size(); ++idx)
            res.grad_theta[idx] += pg[idx];
    return res;
}

VineGradResult Vinecop::logpdf_grad_table(const double* data, std::size_t m, int num_threads,
                                          bool wrt_data) const {
    VineGradResult res;
    res.logpdf.assign(m, 0.0);
    if (wrt_data) res.grad_u.assign(m * static_cast<std::size_t>(d_), 0.0);

    const std::size_t ntrees =
        std::min(trees_.size(), static_cast<std::size_t>(std::max(0, trunc_lvl_)));
    if (ntrees == 0 || m == 0) return res;

    // Tables are needed for every tree whose h-outputs feed a later tree.
    {
        std::vector<const PairCopula*> pcs;
        for (std::size_t t = 0; t + 1 < ntrees; ++t)
            for (const auto& E : trees_[t])
                if (!E.pc.is_independence()) pcs.push_back(&E.pc);
        PairCopula::prepare_many(pcs.data(), pcs.size(), num_threads);
    }

    std::vector<std::vector<std::pair<int, int>>> level_ends(ntrees + 1);
    level_ends[0].resize(static_cast<std::size_t>(d_));
    for (int j = 0; j < d_; ++j) level_ends[0][j] = {j, j};
    for (std::size_t t = 0; t < ntrees; ++t) {
        level_ends[t + 1].resize(trees_[t].size());
        for (std::size_t e = 0; e < trees_[t].size(); ++e)
            level_ends[t + 1][e] = {trees_[t][e].a, trees_[t][e].b};
    }

    struct BlockCol {
        std::vector<double> v1, v2;
    };
    struct BlockInput {
        std::vector<double> u, v;
    };

    const std::size_t block = 2048;
    const std::size_t nblocks = (m + block - 1) / block;
    parallel_for(static_cast<int>(nblocks), num_threads, [&](int bi) {
        const std::size_t lo = static_cast<std::size_t>(bi) * block;
        const std::size_t hi = std::min(m, lo + block);
        const int k = static_cast<int>(hi - lo);

        std::vector<BlockCol> cols(static_cast<std::size_t>(d_));
        for (int j = 0; j < d_; ++j) {
            cols[j].v1.resize(k);
            cols[j].v2.resize(k);
            for (int i = 0; i < k; ++i) {
                const double x = data[(lo + static_cast<std::size_t>(i)) * d_ + j];
                cols[j].v1[i] = x;
                cols[j].v2[i] = x;
            }
        }
        std::vector<std::vector<BlockInput>> inputs(ntrees);
        for (std::size_t t = 0; t < ntrees; ++t) {
            const auto& tree = trees_[t];
            const bool last = (t + 1 == ntrees);
            inputs[t].resize(tree.size());
            std::vector<BlockCol> next(tree.size());
            if (!last)
                for (auto& C : next) {
                    C.v1.resize(k);
                    C.v2.resize(k);
                }
            for (std::size_t e = 0; e < tree.size(); ++e) {
                const VineEdge& E = tree[e];
                const bool sa1 = use_side1(level_ends[t][E.a], E.s);
                const bool sb1 = use_side1(level_ends[t][E.b], E.s);
                const auto& ua = sa1 ? cols[E.a].v1 : cols[E.a].v2;
                const auto& vb = sb1 ? cols[E.b].v1 : cols[E.b].v2;
                BlockInput& inp = inputs[t][e];
                inp.u = ua;
                inp.v = vb;
                const PairCopula& pc = E.pc;
                const bool is_indep = pc.is_independence();
                for (int i = 0; i < k; ++i) {
                    const double u = inp.u[i], v = inp.v[i];
                    const double zu = norm_quantile(u), zv = norm_quantile(v);
                    if (!is_indep) res.logpdf[lo + static_cast<std::size_t>(i)] += pc.logpdf_z(u, v, zu, zv);
                    if (!last) {
                        if (is_indep) {
                            next[e].v1[i] = v;
                            next[e].v2[i] = u;
                        } else {
                            next[e].v1[i] = pc.hfunc1_z(u, v, zu, zv);
                            next[e].v2[i] = pc.hfunc2_z(u, v, zu, zv);
                        }
                    }
                }
            }
            cols = std::move(next);
        }
        if (!wrt_data) return;

        std::vector<BlockCol> adj_next(trees_[ntrees - 1].size());
        for (auto& C : adj_next) {
            C.v1.assign(k, 0.0);
            C.v2.assign(k, 0.0);
        }
        for (std::size_t tt = ntrees; tt-- > 0;) {
            const std::size_t t = tt;
            const auto& tree = trees_[t];
            const bool need_adj = (t > 0 || wrt_data);
            const bool need_h = (t + 1 < ntrees);
            const std::size_t ncur =
                (t == 0) ? static_cast<std::size_t>(d_) : trees_[t - 1].size();
            std::vector<BlockCol> adj_cur;
            if (need_adj) {
                adj_cur.resize(ncur);
                for (auto& C : adj_cur) {
                    C.v1.assign(k, 0.0);
                    C.v2.assign(k, 0.0);
                }
            }
            for (std::size_t e = 0; e < tree.size(); ++e) {
                const VineEdge& E = tree[e];
                const BlockInput& inp = inputs[t][e];
                const auto& w1 = adj_next[e].v1;
                const auto& w2 = adj_next[e].v2;
                const bool sa1 = use_side1(level_ends[t][E.a], E.s);
                const bool sb1 = use_side1(level_ends[t][E.b], E.s);
                if (E.pc.is_independence()) {
                    if (need_adj)
                        for (int i = 0; i < k; ++i) {
                            if (sa1)
                                adj_cur[E.a].v1[i] += w2[i];
                            else
                                adj_cur[E.a].v2[i] += w2[i];
                            if (sb1)
                                adj_cur[E.b].v1[i] += w1[i];
                            else
                                adj_cur[E.b].v2[i] += w1[i];
                        }
                    continue;
                }
                for (int i = 0; i < k; ++i) {
                    const double u = inp.u[i], v = inp.v[i];
                    double du = 0.0, dv = 0.0;
                    E.pc.logpdf_grad(u, v, nullptr, nullptr, &du, &dv);
                    if (need_h) {
                        const double W1 = w1[i], W2 = w2[i];
                        if (W1 != 0.0 || W2 != 0.0) {
                            const double zu = norm_quantile(u), zv = norm_quantile(v);
                            double hu, hv;
                            if (W1 != 0.0) {
                                E.pc.hfunc1_z_grad(u, v, zu, zv, &hu, &hv);
                                du += W1 * hu;
                                dv += W1 * hv;
                            }
                            if (W2 != 0.0) {
                                E.pc.hfunc2_z_grad(u, v, zu, zv, &hu, &hv);
                                du += W2 * hu;
                                dv += W2 * hv;
                            }
                        }
                    }
                    if (need_adj) {
                        if (sa1)
                            adj_cur[E.a].v1[i] += du;
                        else
                            adj_cur[E.a].v2[i] += du;
                        if (sb1)
                            adj_cur[E.b].v1[i] += dv;
                        else
                            adj_cur[E.b].v2[i] += dv;
                    }
                }
            }
            if (t == 0 && wrt_data)
                for (int j = 0; j < d_; ++j)
                    for (int i = 0; i < k; ++i)
                        res.grad_u[(lo + static_cast<std::size_t>(i)) * d_ + j] =
                            adj_cur[j].v1[i] + adj_cur[j].v2[i];
            adj_next = std::move(adj_cur);
        }
    });
    return res;
}

}  // namespace atomvine
