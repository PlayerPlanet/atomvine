#include <atomvine/vine.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#if !defined(ATOMVINE_NO_THREADS)
#include <thread>
#endif

namespace atomvine {

void parallel_for(int n, int num_threads, const std::function<void(int)>& fn) {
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
    std::atomic<int> next(0);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (int t = 0; t < nt; ++t)
        pool.emplace_back([&] {
            for (int i; (i = next.fetch_add(1)) < n;) fn(i);
        });
    for (auto& t : pool) t.join();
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
    for (std::size_t i = 0; i < n; ++i) {
        u_of[i] = static_cast<double>(i + 1) / static_cast<double>(n + 1);
        z_of[i] = std::clamp(norm_quantile(u_of[i]), -ZCLIP, ZCLIP);
    }
    std::unique_ptr<sink4::RankBins> sink4_bins;
    if (ctl.family_sink4) sink4_bins = std::make_unique<sink4::RankBins>(n);

    Vinecop V;
    V.d_ = d;
    std::vector<Node> nodes(d);
    parallel_for(d, ctl.num_threads, [&](int j) {
        std::vector<double> col(n);
        for (std::size_t i = 0; i < n; ++i) col[i] = data[i * d + j];
        radix_rank(col, nodes[j].rk1);
        nodes[j].rk2 = nodes[j].rk1;
        nodes[j].ends = {j, j};
        nodes[j].vars = {j};
    });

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
        parallel_for(static_cast<int>(chosen.size()), ctl.num_threads, [&](int e) {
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
        });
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
                    for (std::size_t i = 0; i < n; ++i) {
                        const double u = u_of[ra[i]], v = u_of[rb[i]];
                        h1[i] = E.s4.hfunc2(u, v);  // h(a | b)
                        h2[i] = E.s4.hfunc1(u, v);  // h(b | a)
                    }
                } else if (E.pc.is_independence()) {
                    for (std::size_t i = 0; i < n; ++i) {
                        h1[i] = u_of[ra[i]];  // h(a | b) = u_a
                        h2[i] = u_of[rb[i]];  // h(b | a) = u_b
                    }
                } else {
                    for (std::size_t i = 0; i < n; ++i) {
                        const double u = u_of[ra[i]], v = u_of[rb[i]];
                        const double zu = z_of[ra[i]], zv = z_of[rb[i]];
                        h1[i] = E.pc.hfunc2_z(u, v, zu, zv);  // h(a | b)
                        h2[i] = E.pc.hfunc1_z(u, v, zu, zv);  // h(b | a)
                    }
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
    return V;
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
    const std::size_t block =
        std::max<std::size_t>(256, std::min<std::size_t>(4096, (m + target - 1) / target));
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
                    for (std::size_t i = 0; i < k; ++i) {
                        const double u = ua[i], v = vb[i];
                        out[lo + i] += E.s4.logpdf(u, v);
                        if (!last) {
                            C.v1[i] = E.s4.hfunc1(u, v);  // h(b | a)
                            C.v2[i] = E.s4.hfunc2(u, v);  // h(a | b)
                        }
                    }
                } else if (E.pc.is_independence()) {
                    if (!last) {
                        for (std::size_t i = 0; i < k; ++i) {
                            C.v1[i] = vb[i];  // h(b | a) = v
                            C.v2[i] = ua[i];  // h(a | b) = u
                        }
                    }
                } else {
                    for (std::size_t i = 0; i < k; ++i) {
                        const double u = ua[i], v = vb[i];
                        const double zu = norm_quantile(u), zv = norm_quantile(v);
                        out[lo + i] += E.pc.logpdf_z(u, v, zu, zv);
                        if (!last) {
                            C.v1[i] = E.pc.hfunc1_z(u, v, zu, zv);  // h(b | a)
                            C.v2[i] = E.pc.hfunc2_z(u, v, zu, zv);  // h(a | b)
                        }
                    }
                }
            }
            cols = std::move(next);
        }
    });
    return out;
}

}  // namespace atomvine
