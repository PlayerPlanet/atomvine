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
#include <stdexcept>
#include <vector>

#if !defined(ATOMVINE_NO_THREADS)
#include <thread>
#endif

namespace atomvine {

namespace {
// Rows per block. Each step sweeps a whole block through one pair copula's table (2.4 MB per
// direction), so small blocks evict the table between steps: at d = 10, 256-row blocks were 2.4x
// slower on one thread than whole-column steps. Blocks of n / (2 threads) rows, clamped to
// [1024, 16384], keep several blocks per thread for balance and bound the scratch at
// slots * 16384 * 16 bytes per thread.
std::size_t block_rows(std::size_t n, int num_threads) {
    int nt = num_threads;
#if !defined(ATOMVINE_NO_THREADS)
    if (nt <= 0) nt = static_cast<int>(std::thread::hardware_concurrency());
#endif
    nt = std::max(1, nt);
    return std::clamp<std::size_t>((n + 2 * nt - 1) / (2 * nt), 1024, 16384);
}

inline double clamped_score(double u) { return std::clamp(norm_quantile(u), -ZCLIP, ZCLIP); }
}  // namespace

std::vector<double> Vinecop::run_plan(const std::vector<PlanOp>& ops, int nslots,
                                      const std::vector<int>& in_z, const std::vector<int>& out_slots,
                                      const double* data, std::size_t n, int num_threads) const {
    const int d = d_;
    if (static_cast<int>(in_z.size()) != d || static_cast<int>(out_slots.size()) != d)
        throw std::invalid_argument("plan: in_z and out_slots need one entry per column");
    if (nslots < d) throw std::invalid_argument("plan: fewer slots than columns");
    std::vector<const PairCopula*> cops;
    cops.reserve(ops.size());
    for (const PlanOp& op : ops) {
        if (op.kind < 0 || op.kind > 3) throw std::invalid_argument("plan: bad step kind");
        if (op.tree < 0 || op.tree >= static_cast<int>(trees_.size()) || op.edge < 0 ||
            op.edge >= static_cast<int>(trees_[op.tree].size()))
            throw std::invalid_argument("plan: edge out of range");
        for (int s : {op.in0, op.in1, op.out})
            if (s < 0 || s >= nslots) throw std::invalid_argument("plan: slot out of range");
        cops.push_back(&trees_[op.tree][op.edge].pc);
    }
    for (int s : out_slots)
        if (s < 0 || s >= nslots) throw std::invalid_argument("plan: slot out of range");
    // Every table the plan touches, built together up front on all threads.
    {
        std::vector<const PairCopula*> uniq(cops);
        std::sort(uniq.begin(), uniq.end());
        uniq.erase(std::unique(uniq.begin(), uniq.end()), uniq.end());
        PairCopula::prepare_many(uniq.data(), uniq.size(), num_threads);
    }
    std::vector<double> out(n * static_cast<std::size_t>(d));
    const std::size_t BLOCK = block_rows(n, num_threads);
    const int nblocks = static_cast<int>((n + BLOCK - 1) / BLOCK);
    parallel_for(nblocks, num_threads, [&](int bi) {
        const std::size_t lo = static_cast<std::size_t>(bi) * BLOCK, k = std::min(n, lo + BLOCK) - lo;
        std::vector<double> U(static_cast<std::size_t>(nslots) * BLOCK),
            Z(static_cast<std::size_t>(nslots) * BLOCK);
        auto u = [&](int s) { return U.data() + static_cast<std::size_t>(s) * BLOCK; };
        auto z = [&](int s) { return Z.data() + static_cast<std::size_t>(s) * BLOCK; };
        for (int j = 0; j < d; ++j) {
            double* uj = u(j);
            for (std::size_t i = 0; i < k; ++i) uj[i] = data[(lo + i) * d + j];
            if (in_z[j]) {
                double* zj = z(j);
                for (std::size_t i = 0; i < k; ++i) zj[i] = clamped_score(uj[i]);
            }
        }
        for (std::size_t o = 0; o < ops.size(); ++o) {
            const PlanOp& op = ops[o];
            const PairCopula& pc = *cops[o];
            const double *a = u(op.in0), *b = u(op.in1), *za = z(op.in0), *zb = z(op.in1);
            double *r = u(op.out), *zr = z(op.out);
            switch (op.kind) {
                case 0:
                    for (std::size_t i = 0; i < k; ++i) r[i] = pc.hfunc1_z(a[i], b[i], za[i], zb[i]);
                    break;
                case 1:
                    for (std::size_t i = 0; i < k; ++i) r[i] = pc.hfunc2_z(a[i], b[i], za[i], zb[i]);
                    break;
                case 2:
                    for (std::size_t i = 0; i < k; ++i) r[i] = pc.hinv1_z(za[i], b[i], &zr[i]);
                    break;
                default:
                    for (std::size_t i = 0; i < k; ++i) r[i] = pc.hinv2_z(a[i], zb[i], &zr[i]);
                    break;
            }
            if (op.out_z && op.kind < 2)
                for (std::size_t i = 0; i < k; ++i) zr[i] = clamped_score(r[i]);
        }
        for (int j = 0; j < d; ++j) {
            const double* uj = u(out_slots[j]);
            for (std::size_t i = 0; i < k; ++i) out[(lo + i) * d + j] = std::clamp(uj[i], 0.0, 1.0);
        }
    });
    return out;
}

}  // namespace atomvine
