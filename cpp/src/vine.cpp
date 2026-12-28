#include <atomvine/vine.hpp>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <numeric>
#include <stdexcept>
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
    for (const auto& tree : trees_) {
        if (static_cast<int>(tree.size()) != m - 1) throw std::invalid_argument("tree has wrong number of edges");
        for (const auto& e : tree)
            if (e.a < 0 || e.a >= m || e.b < 0 || e.b >= m) throw std::invalid_argument("edge refers to missing node");
        m -= 1;
    }
    trunc_lvl_ = trunc_lvl < 0 ? static_cast<int>(trees_.size())
                               : std::min(trunc_lvl, static_cast<int>(trees_.size()));
    for (const auto& tree : trees_)
        for (const auto& e : tree) train_ll_ += e.pc.mean_loglik();
}

int Vinecop::npars() const {
    int k = 0;
    for (int t = 0; t < trunc_lvl_; ++t)
        for (const auto& e : trees_[t]) k += e.pc.npars();
    return k;
}

Vinecop Vinecop::select(const double* data, std::size_t n, int d, const VineControls& ctl) {
    if (d < 2) throw std::invalid_argument("dimension must be at least 2");
    if (n < 10) throw std::invalid_argument("need at least 10 observations");
    if (n >= (std::size_t{1} << 31)) throw std::invalid_argument("too many observations");
    const int max_trees = ctl.trunc_lvl < 0 ? d - 1 : std::min(ctl.trunc_lvl, d - 1);

    // Shared lookup: u and z for every rank 0..n-1 on the grid (i + 1) / (n + 1).
    std::vector<double> u_of(n), z_of(n);
    for (std::size_t i = 0; i < n; ++i) {
        u_of[i] = static_cast<double>(i + 1) / static_cast<double>(n + 1);
        z_of[i] = std::clamp(norm_quantile(u_of[i]), -ZCLIP, ZCLIP);
    }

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
        auto ranks = [&](const Node& nd, int s) -> const std::vector<int>& {
            return use_side1(nd.ends, s) ? nd.rk1 : nd.rk2;
        };
        std::vector<PairCopula> fitted(cand.size(), PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0));
        if (fit_level) parallel_for(static_cast<int>(cand.size()), ctl.num_threads, [&](int c) {
            const auto& ra = ranks(nodes[cand[c].a], cand[c].s);
            const auto& rb = ranks(nodes[cand[c].b], cand[c].s);
            fitted[c] = PairCopula::fit_ranks(ra.data(), rb.data(), n, u_of.data(), z_of.data(), ctl.fit);
        });
        if (fit_level)
            for (const auto& f : fitted) {
                ++V.fits_;
                V.iters_ += f.iterations();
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
            E.a = cd.a;
            E.b = cd.b;
            E.s = cd.s;
            E.pc = std::move(fitted[chosen[e]]);
            if (fit_level && ctl.indep_criterion > 0) {
                const double gain = static_cast<double>(n) * E.pc.mean_loglik();
                const double cost = ctl.indep_criterion == 2
                                        ? 0.5 * E.pc.edf() * std::log(static_cast<double>(n))
                                        : E.pc.edf();
                if (gain <= cost) E.pc = PairCopula(std::vector<double>(Model::get().PF, 0.0), 0.0);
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
            // Build this tree's h-tables together (parallel over grid rows), then transform.
            std::vector<const PairCopula*> pcs;
            for (const auto& E : tree) pcs.push_back(&E.pc);
            PairCopula::prepare_many(pcs.data(), pcs.size(), ctl.num_threads);
            parallel_for(static_cast<int>(chosen.size()), ctl.num_threads, [&](int e) {
                const Cand& cd = cand[chosen[e]];
                const VineEdge& E = tree[e];
                const auto& ra = ranks(nodes[cd.a], cd.s);
                const auto& rb = ranks(nodes[cd.b], cd.s);
                std::vector<double> h1(n), h2(n);
                for (std::size_t i = 0; i < n; ++i) {
                    const double u = u_of[ra[i]], v = u_of[rb[i]], zu = z_of[ra[i]], zv = z_of[rb[i]];
                    h1[i] = E.pc.hfunc2_z(u, v, zu, zv);  // h(a | b)
                    h2[i] = E.pc.hfunc1_z(u, v, zu, zv);  // h(b | a)
                }
                // Later uses rebuild the tables on demand; dropping them here bounds the
                // memory of selection to one tree's tables.
                E.pc.release_tables();
                Node& nd = next[e];
                radix_rank(h2, nd.rk1);
                radix_rank(h1, nd.rk2);
            });
        }
        for (const auto& E : tree) V.train_ll_ += E.pc.mean_loglik();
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
            for (const auto& E : trees_[t]) pcs.push_back(&E.pc);
        PairCopula::prepare_many(pcs.data(), pcs.size(), num_threads);
    }
    // Rows are independent: split them into blocks and propagate each block through the vine.
    const std::size_t block = 4096;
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
