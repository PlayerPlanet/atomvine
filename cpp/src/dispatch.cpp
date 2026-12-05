// Runtime kernel selection: AVX2/FMA when the CPU and OS support it, portable otherwise.
#include <atomvine/kernels.hpp>

#include <atomic>
#include <cstring>

#if defined(ATOMVINE_HAVE_AVX2) && (defined(_MSC_VER) && !defined(__clang__))
#include <intrin.h>
#endif

namespace atomvine {
namespace {

bool cpu_has_avx2_fma() {
#if !defined(ATOMVINE_HAVE_AVX2)
    return false;
#elif defined(_MSC_VER) && !defined(__clang__)
    int r[4];
    __cpuid(r, 1);
    const bool fma = (r[2] >> 12) & 1, osxsave = (r[2] >> 27) & 1, avx = (r[2] >> 28) & 1;
    if (!(fma && osxsave && avx)) return false;
    if ((_xgetbv(0) & 0x6) != 0x6) return false;  // OS saves YMM state
    __cpuidex(r, 7, 0);
    return (r[1] >> 5) & 1;  // AVX2
#else
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
}

const Kernels* pick() {
    if (cpu_has_avx2_fma())
        if (const Kernels* k = detail::avx2_kernels()) return k;
    return &detail::generic_kernels();
}

std::atomic<const Kernels*> g_kernels{nullptr};

}  // namespace

#if !defined(ATOMVINE_HAVE_AVX2)
const Kernels* detail::avx2_kernels() { return nullptr; }
#endif

const Kernels& kernels() {
    const Kernels* k = g_kernels.load(std::memory_order_acquire);
    if (!k) {
        k = pick();
        g_kernels.store(k, std::memory_order_release);
    }
    return *k;
}

bool set_kernels(const char* name) {
    if (std::strcmp(name, "generic") == 0) {
        g_kernels.store(&detail::generic_kernels());
        return true;
    }
    if (std::strcmp(name, "avx2") == 0 && cpu_has_avx2_fma()) {
        if (const Kernels* k = detail::avx2_kernels()) {
            g_kernels.store(k);
            return true;
        }
    }
    return false;
}

}  // namespace atomvine
