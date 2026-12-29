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
#include <mutex>
#include <new>
#include <stdexcept>
#include <vector>

#include "table_kernels.hpp"

#if !defined(ATOMVINE_NO_THREADS)
#include <thread>
#endif
#if defined(_WIN32)
#if !defined(NOMINMAX)
#define NOMINMAX
#endif
#include <windows.h>
#elif (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
#include <sys/mman.h>
#if !defined(MAP_ANONYMOUS) && defined(MAP_ANON)
#define MAP_ANONYMOUS MAP_ANON
#endif
#endif

namespace atomvine {

namespace {
// Rows per block. Each step sweeps a whole block through one pair copula's table (about 2.4 MB
// per direction), so every block reloads the tables from memory. Small blocks therefore scale
// poorly: at d = 10, 256-row blocks were 2.4x slower on one thread than whole-column steps.
// Give each worker one block (n / threads rows, at most 131072) so a table is loaded once per
// pass over that worker's rows, bounded by 64 MiB of scratch per block and by 256 MiB of
// scratch in total across all workers (slots * rows * 16 bytes for the uniform and score
// arrays). Blocks stay multiples of 4 (the AVX2 lane count): the batch kernels handle a block's
// last n % 4 rows with scalar code, so every row takes the same path whatever the thread count
// and the results do not depend on it.
std::size_t block_rows(std::size_t n, int nslots, int num_threads) {
    int nt = num_threads;
#if !defined(ATOMVINE_NO_THREADS)
    if (nt <= 0) nt = static_cast<int>(std::thread::hardware_concurrency());
#endif
    nt = std::max(1, nt);
    const std::size_t per_thread = (n + static_cast<std::size_t>(nt) - 1) / static_cast<std::size_t>(nt);
    constexpr std::size_t SCRATCH_CAP = std::size_t{64} << 20;
    constexpr std::size_t SCRATCH_TOTAL_CAP = std::size_t{256} << 20;
    const std::size_t slots = static_cast<std::size_t>(std::max(1, nslots));
    const std::size_t memory_cap = std::max<std::size_t>(1024, SCRATCH_CAP / (16 * slots));
    const std::size_t total_cap = std::max<std::size_t>(
        1024, SCRATCH_TOTAL_CAP / (16 * slots * static_cast<std::size_t>(nt)));
    const std::size_t rows =
        std::min({per_thread, memory_cap, total_cap, std::size_t{131072}});
    return std::max<std::size_t>(1024, (rows + 3) / 4 * 4);
}

// Per-block plan scratch. Raw arrays are default-initialised, not zeroed: every live slot is
// written before it is read, and zeroing tens of MB per block cost a measurable part of small
// plans. The scratch is allocated per run_plan call (see ScratchPool) and mapped directly so
// releasing it on return returns the pages to the OS instead of leaving them in malloc arenas
// (table builds raise glibc's dynamic mmap threshold, so large scratch would otherwise be
// cached in per-thread heaps and stay resident after the plan returns).
struct PlanScratch {
    // Small scratch stays on the heap (avoiding an mmap/munmap per tiny plan); large scratch
    // is mapped directly so its release returns the pages to the OS immediately.
    static constexpr std::size_t kMapThreshold = std::size_t{64} << 10;
    void* raw = nullptr;
    std::size_t bytes = 0;
    bool mapped = false;
    double* U = nullptr;
    double* Z = nullptr;

    explicit PlanScratch(std::size_t n) {
        const std::size_t u_len = (n + 3) / 4 * 4;  // keep Z 32-byte aligned like a fresh array
        bytes = (u_len + n) * sizeof(double);
        if (bytes >= kMapThreshold) {
#if defined(_WIN32)
            raw = VirtualAlloc(nullptr, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
            if (!raw) throw std::bad_alloc();
            mapped = true;
#elif (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
            void* p =
                mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED) throw std::bad_alloc();
            raw = p;
            mapped = true;
#endif
        }
        if (!raw) raw = ::operator new(bytes);
        U = static_cast<double*>(raw);
        Z = U + u_len;
    }
    ~PlanScratch() {
        if (mapped) {
#if defined(_WIN32)
            VirtualFree(raw, 0, MEM_RELEASE);
#elif (defined(__unix__) || defined(__APPLE__)) && !defined(__EMSCRIPTEN__)
            munmap(raw, bytes);
#endif
        } else {
            ::operator delete(raw);
        }
    }
    PlanScratch(const PlanScratch&) = delete;
    PlanScratch& operator=(const PlanScratch&) = delete;
};

// Call-local reusable scratch slots. The plan's blocks acquire a slot for their duration, so at
// most one slot per concurrently running worker is allocated, and everything is freed when the
// call returns. Slots are all the same size (nslots * stride).
class ScratchPool {
   public:
    explicit ScratchPool(std::size_t per_slot) : per_slot_(per_slot) {}

    PlanScratch* acquire() {
        std::lock_guard<std::mutex> lock(mu_);
        if (!free_.empty()) {
            PlanScratch* s = free_.back();
            free_.pop_back();
            return s;
        }
        slots_.push_back(std::make_unique<PlanScratch>(per_slot_));
        return slots_.back().get();
    }

    void release(PlanScratch* s) {
        std::lock_guard<std::mutex> lock(mu_);
        free_.push_back(s);
    }

   private:
    std::size_t per_slot_;
    std::mutex mu_;
    std::vector<std::unique_ptr<PlanScratch>> slots_;
    std::vector<PlanScratch*> free_;
};

struct ScratchLease {
    ScratchPool& pool;
    PlanScratch* scratch;
    ~ScratchLease() { pool.release(scratch); }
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
    ScratchPool pool(static_cast<std::size_t>(nslots) * stride);
    parallel_for(nblocks, num_threads, [&](int bi) {
        ScratchLease lease{pool, pool.acquire()};
        double* const U = lease.scratch->U;
        double* const Z = lease.scratch->Z;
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
