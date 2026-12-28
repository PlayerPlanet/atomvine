// Batched (inverse) Rosenblatt transforms: a straight-line plan of h-functions and h-inverses,
// compiled in Python from the R-vine matrix, run here over blocks of rows.
//
// Each slot carries a uniform value and, when a later step needs it, its normal score clamped
// to [-ZCLIP, ZCLIP]. The table h-functions only use the clamped score (outside the clip the
// running uniform itself is used), and an h-inverse finds its result as a normal score, so
// a sampled value never goes back through norm_quantile: only the input columns and the
// outputs of h-functions that feed later steps do.
#include <algorithm>
#include <atomvine/vine.hpp>
#include <memory>
#include <stdexcept>
#include <vector>

#include "table_kernels.hpp"

#if !defined(ATOMVINE_NO_THREADS)
#include <thread>
#endif

namespace atomvine {

namespace {
// Rows per block. Each step sweeps a whole block through one pair copula's table (about 2.4 MB
// per direction), so every block reloads the tables from memory. Small blocks therefore scale
// poorly: at d = 10, 256-row blocks were 2.4x slower on one thread than whole-column steps.
// Give each worker one block (n / threads rows, at most 131072) so a table is loaded once per
// pass over that worker's rows, bounded by 64 MiB of scratch per block (slots * rows * 16 bytes
// for the uniform and score arrays). Blocks stay multiples of 4 (the AVX2 lane count): the
// batch kernels handle a block's last n % 4 rows with scalar code, so every row takes the same
// path whatever the thread count and the results do not depend on it.
std::size_t block_rows(std::size_t n, int nslots, int num_threads) {
    int nt = num_threads;
#if !defined(ATOMVINE_NO_THREADS)
    if (nt <= 0) nt = static_cast<int>(std::thread::hardware_concurrency());
#endif
    nt = std::max(1, nt);
    const std::size_t per_thread = (n + static_cast<std::size_t>(nt) - 1) / static_cast<std::size_t>(nt);
    constexpr std::size_t SCRATCH_CAP = std::size_t{64} << 20;
    const std::size_t slots = static_cast<std::size_t>(std::max(1, nslots));
    const std::size_t memory_cap = std::max<std::size_t>(1024, SCRATCH_CAP / (16 * slots));
    const std::size_t rows = std::min({per_thread, memory_cap, std::size_t{131072}});
    return std::max<std::size_t>(1024, (rows + 3) / 4 * 4);
}

// Per-thread plan scratch, reused across the blocks a worker handles (and across calls on the
// calling thread). Raw arrays are default-initialised, not zeroed: every live slot is written
// before it is read, and zeroing tens of MB per block cost a measurable part of small plans.
struct PlanScratch {
    std::unique_ptr<double[]> U, Z;
    std::size_t cap = 0;
    void ensure(std::size_t n) {
        if (n > cap) {
            U.reset(new double[n]);
            Z.reset(new double[n]);
            cap = n;
        }
    }
};

}  // namespace

std::vector<double> Vinecop::run_plan(const std::vector<PlanOp>& ops, int nslots,
                                      const std::vector<int>& in_z, const std::vector<int>& out_slots,
                                      const double* data, std::size_t n, int num_threads) const {
    const int d = d_;
    if (static_cast<int>(in_z.size()) != d || static_cast<int>(out_slots.size()) != d)
        throw std::invalid_argument("plan: in_z and out_slots need one entry per column");
    if (nslots < d) throw std::invalid_argument("plan: fewer slots than columns");
    std::vector<const VineEdge*> edges;
    std::vector<const PairCopula*> cops;
    edges.reserve(ops.size());
    cops.reserve(ops.size());
    for (const PlanOp& op : ops) {
        if (op.kind < 0 || op.kind > 3) throw std::invalid_argument("plan: bad step kind");
        if (op.tree < 0 || op.tree >= static_cast<int>(trees_.size()) || op.edge < 0 ||
            op.edge >= static_cast<int>(trees_[op.tree].size()))
            throw std::invalid_argument("plan: edge out of range");
        for (int s : {op.in0, op.in1, op.out})
            if (s < 0 || s >= nslots) throw std::invalid_argument("plan: slot out of range");
        const VineEdge& E = trees_[op.tree][op.edge];
        edges.push_back(&E);
        if (E.family != FAMILY_SINK4) cops.push_back(&E.pc);
    }
    for (int s : out_slots)
        if (s < 0 || s >= nslots) throw std::invalid_argument("plan: slot out of range");
    // Every ATOMS8 table the plan touches, built together up front on all threads.
    // sink4 edges evaluate their closed-form h-functions and inverses directly.
    {
        std::vector<const PairCopula*> uniq(cops);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        if (!uniq.empty()) PairCopula::prepare_many(uniq.data(), uniq.size(), num_threads);
    }
    std::vector<double> out(n * static_cast<std::size_t>(d));
    const auto score = detail::table_kernels().score;
    const std::size_t BLOCK = block_rows(n, nslots, num_threads);
    const std::size_t stride = std::min(BLOCK, std::max<std::size_t>(1, n));
    const int nblocks = static_cast<int>((n + BLOCK - 1) / BLOCK);
    parallel_for(nblocks, num_threads, [&](int bi) {
        thread_local PlanScratch scratch;
        scratch.ensure(static_cast<std::size_t>(nslots) * stride);
        double* const U = scratch.U.get();
        double* const Z = scratch.Z.get();
        const std::size_t lo = static_cast<std::size_t>(bi) * BLOCK, k = std::min(n, lo + BLOCK) - lo;
        auto u = [&](int s) { return U + static_cast<std::size_t>(s) * stride; };
        auto z = [&](int s) { return Z + static_cast<std::size_t>(s) * stride; };
        for (int j = 0; j < d; ++j) {
            double* uj = u(j);
            for (std::size_t i = 0; i < k; ++i) uj[i] = data[(lo + i) * d + j];
            if (in_z[j]) score(uj, z(j), k);
        }
        for (std::size_t o = 0; o < ops.size(); ++o) {
            const PlanOp& op = ops[o];
            const VineEdge& E = *edges[o];
            const double *a = u(op.in0), *b = u(op.in1), *za = z(op.in0), *zb = z(op.in1);
            double *r = u(op.out), *zr = z(op.out);
            if (E.family == FAMILY_SINK4) {
                switch (op.kind) {
                    case 0:
                        for (std::size_t i = 0; i < k; ++i) r[i] = E.s4.hfunc1(a[i], b[i]);
                        break;
                    case 1:
                        for (std::size_t i = 0; i < k; ++i) r[i] = E.s4.hfunc2(a[i], b[i]);
                        break;
                    case 2:
                        for (std::size_t i = 0; i < k; ++i) r[i] = E.s4.hinv1(a[i], b[i]);
                        break;
                    default:
                        for (std::size_t i = 0; i < k; ++i) r[i] = E.s4.hinv2(a[i], b[i]);
                        break;
                }
                if (op.out_z) score(r, zr, k);
                continue;
            }
            const PairCopula& pc = E.pc;
            switch (op.kind) {
                case 0:
                    pc.hfunc1_z_batch(a, b, za, zb, r, k);
                    break;
                case 1:
                    pc.hfunc2_z_batch(a, b, za, zb, r, k);
                    break;
                case 2:
                    pc.hinv1_z_batch(za, b, r, zr, k);
                    break;
                default:
                    pc.hinv2_z_batch(a, zb, r, zr, k);
                    break;
            }
            if (op.out_z && op.kind < 2) score(r, zr, k);
        }
        for (int j = 0; j < d; ++j) {
            const double* uj = u(out_slots[j]);
            for (std::size_t i = 0; i < k; ++i) out[(lo + i) * d + j] = std::clamp(uj[i], 0.0, 1.0);
        }
    });
    return out;
}

}  // namespace atomvine
