// AVX2 + FMA kernels. This file alone is compiled with -mavx2 -mfma (/arch:AVX2 on MSVC);
// dispatch.cpp only calls into it after checking the CPU supports both.
#include <atomvine/kernels.hpp>

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>

namespace atomvine::detail {
namespace {

// log(x) for x > 0: exponent split + atanh series on the mantissa, ~1e-15 relative error.
inline __m256d vlog4(__m256d x) {
    const __m256d one = _mm256_set1_pd(1.0);
    __m256i xi = _mm256_castpd_si256(x);
    __m256i eb = _mm256_srli_epi64(xi, 52);
    __m256d ed = _mm256_sub_pd(
        _mm256_castsi256_pd(_mm256_or_si256(eb, _mm256_set1_epi64x(0x4330000000000000LL))),
        _mm256_set1_pd(4503599627370496.0));
    ed = _mm256_sub_pd(ed, _mm256_set1_pd(1023.0));
    __m256i mi = _mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
                                 _mm256_set1_epi64x(0x3FF0000000000000LL));
    __m256d m = _mm256_castsi256_pd(mi);
    __m256d big = _mm256_cmp_pd(m, _mm256_set1_pd(1.4142135623730951), _CMP_GT_OQ);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), big);
    ed = _mm256_add_pd(ed, _mm256_and_pd(big, one));
    __m256d s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    __m256d s2 = _mm256_mul_pd(s, s);
    __m256d p = _mm256_set1_pd(1.0 / 11.0);
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(1.0 / 9.0));
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(1.0 / 7.0));
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(1.0 / 5.0));
    p = _mm256_fmadd_pd(p, s2, _mm256_set1_pd(1.0 / 3.0));
    p = _mm256_fmadd_pd(p, s2, one);
    __m256d lm = _mm256_mul_pd(_mm256_add_pd(s, s), p);
    return _mm256_fmadd_pd(ed, _mm256_set1_pd(0.6931471805599453), lm);
}

// exp(x) for |x| <= 700: range reduction by ln 2 + degree-10 Taylor, ~1e-13 relative error.
inline __m256d vexp4(__m256d x) {
    x = _mm256_max_pd(_mm256_set1_pd(-700.0), _mm256_min_pd(_mm256_set1_pd(700.0), x));
    __m256d nf = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634)),
                                 _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(nf, _mm256_set1_pd(0.6931471803691238), x);
    r = _mm256_fnmadd_pd(nf, _mm256_set1_pd(1.9082149292705877e-10), r);
    __m256d p = _mm256_set1_pd(1.0 / 362880.0);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    __m128i ni = _mm256_cvtpd_epi32(nf);
    __m256i eb =
        _mm256_slli_epi64(_mm256_add_epi64(_mm256_cvtepi32_epi64(ni), _mm256_set1_epi64x(1023)), 52);
    return _mm256_mul_pd(p, _mm256_castsi256_pd(eb));
}

void vlog_avx2(const double* x, double* out, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(out + i, vlog4(_mm256_loadu_pd(x + i)));
    for (; i < n; ++i) out[i] = std::log(x[i]);
}

void vexp_avx2(const double* x, double* out, int n) {
    int i = 0;
    for (; i + 4 <= n; i += 4) _mm256_storeu_pd(out + i, vexp4(_mm256_loadu_pd(x + i)));
    for (; i < n; ++i) out[i] = std::exp(std::clamp(x[i], -700.0, 700.0));
}

// C = A^T A, register-blocked 4 x 16 microkernel over 256-row panels.
void syrk_avx2(const float* A, int nrows, float* C) {
    std::memset(C, 0, sizeof(float) * PP * PP);
    const int KB = 256;
    for (int k0 = 0; k0 < nrows; k0 += KB) {
        const int k1 = std::min(k0 + KB, nrows);
        for (int i0 = 0; i0 < PP; i0 += 4)
            for (int j0 = 0; j0 < PP; j0 += 16) {
                float* c0 = C + static_cast<std::size_t>(i0) * PP + j0;
                __m256 a00 = _mm256_loadu_ps(c0), a01 = _mm256_loadu_ps(c0 + 8);
                __m256 a10 = _mm256_loadu_ps(c0 + PP), a11 = _mm256_loadu_ps(c0 + PP + 8);
                __m256 a20 = _mm256_loadu_ps(c0 + 2 * PP), a21 = _mm256_loadu_ps(c0 + 2 * PP + 8);
                __m256 a30 = _mm256_loadu_ps(c0 + 3 * PP), a31 = _mm256_loadu_ps(c0 + 3 * PP + 8);
                for (int k = k0; k < k1; ++k) {
                    const float* row = A + static_cast<std::size_t>(k) * PP;
                    __m256 v0 = _mm256_loadu_ps(row + j0), v1 = _mm256_loadu_ps(row + j0 + 8);
                    __m256 b0 = _mm256_broadcast_ss(row + i0), b1 = _mm256_broadcast_ss(row + i0 + 1);
                    __m256 b2 = _mm256_broadcast_ss(row + i0 + 2), b3 = _mm256_broadcast_ss(row + i0 + 3);
                    a00 = _mm256_fmadd_ps(b0, v0, a00); a01 = _mm256_fmadd_ps(b0, v1, a01);
                    a10 = _mm256_fmadd_ps(b1, v0, a10); a11 = _mm256_fmadd_ps(b1, v1, a11);
                    a20 = _mm256_fmadd_ps(b2, v0, a20); a21 = _mm256_fmadd_ps(b2, v1, a21);
                    a30 = _mm256_fmadd_ps(b3, v0, a30); a31 = _mm256_fmadd_ps(b3, v1, a31);
                }
                _mm256_storeu_ps(c0, a00); _mm256_storeu_ps(c0 + 8, a01);
                _mm256_storeu_ps(c0 + PP, a10); _mm256_storeu_ps(c0 + PP + 8, a11);
                _mm256_storeu_ps(c0 + 2 * PP, a20); _mm256_storeu_ps(c0 + 2 * PP + 8, a21);
                _mm256_storeu_ps(c0 + 3 * PP, a30); _mm256_storeu_ps(c0 + 3 * PP + 8, a31);
            }
    }
}

void rowdot_avx2(const float* A, int nrows, const float* th, double* s) {
    for (int i = 0; i < nrows; ++i) {
        const float* row = A + static_cast<std::size_t>(i) * PP;
        __m256 acc = _mm256_setzero_ps();
        for (int p = 0; p < PP; p += 8)
            acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + p), _mm256_loadu_ps(th + p), acc);
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        s[i] = static_cast<double>(_mm_cvtss_f32(lo));
    }
}

inline double hsum(__m256d s) {
    const __m128d t = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
    return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
}

double ddot_avx2(const double* a, const double* b, int n) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 8), _mm256_loadu_pd(b + i + 8), s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12), s3);
    }
    for (; i + 4 <= n; i += 4) s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    double r = hsum(_mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3)));
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

// Four dot products against one shared b: b stays in registers and the horizontal sums are
// amortised over four rows.
void ddot4_avx2(const double* a0, const double* a1, const double* a2, const double* a3, const double* b,
                int n, double* out) {
    __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
    __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d bb = _mm256_loadu_pd(b + i);
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a0 + i), bb, s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a1 + i), bb, s1);
        s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a2 + i), bb, s2);
        s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a3 + i), bb, s3);
    }
    double r0 = hsum(s0), r1 = hsum(s1), r2 = hsum(s2), r3 = hsum(s3);
    for (; i < n; ++i) {
        const double bb = b[i];
        r0 += a0[i] * bb;
        r1 += a1[i] * bb;
        r2 += a2[i] * bb;
        r3 += a3[i] * bb;
    }
    out[0] = r0;
    out[1] = r1;
    out[2] = r2;
    out[3] = r3;
}

void lincomb_avx2(const double* const* rows, const double* c, int m, double* out, int n) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0;
        for (int k = 0; k < m; ++k) {
            const __m256d ck = _mm256_set1_pd(c[k]);
            const double* r = rows[k] + i;
            a0 = _mm256_fmadd_pd(ck, _mm256_loadu_pd(r), a0);
            a1 = _mm256_fmadd_pd(ck, _mm256_loadu_pd(r + 4), a1);
            a2 = _mm256_fmadd_pd(ck, _mm256_loadu_pd(r + 8), a2);
            a3 = _mm256_fmadd_pd(ck, _mm256_loadu_pd(r + 12), a3);
        }
        _mm256_storeu_pd(out + i, a0);
        _mm256_storeu_pd(out + i + 4, a1);
        _mm256_storeu_pd(out + i + 8, a2);
        _mm256_storeu_pd(out + i + 12, a3);
    }
    if (i + 8 <= n) {
        __m256d a0 = _mm256_setzero_pd(), a1 = a0;
        for (int k = 0; k < m; ++k) {
            const __m256d ck = _mm256_set1_pd(c[k]);
            const double* r = rows[k] + i;
            a0 = _mm256_fmadd_pd(ck, _mm256_loadu_pd(r), a0);
            a1 = _mm256_fmadd_pd(ck, _mm256_loadu_pd(r + 4), a1);
        }
        _mm256_storeu_pd(out + i, a0);
        _mm256_storeu_pd(out + i + 4, a1);
        i += 8;
    }
    if (i + 4 <= n) {
        __m256d a0 = _mm256_setzero_pd();
        for (int k = 0; k < m; ++k)
            a0 = _mm256_fmadd_pd(_mm256_set1_pd(c[k]), _mm256_loadu_pd(rows[k] + i), a0);
        _mm256_storeu_pd(out + i, a0);
        i += 4;
    }
    for (; i < n; ++i) {
        double acc = 0.0;
        for (int k = 0; k < m; ++k) acc += c[k] * rows[k][i];
        out[i] = acc;
    }
}

}  // namespace

const Kernels* avx2_kernels() {
    static const Kernels k{vlog_avx2, vexp_avx2, syrk_avx2, rowdot_avx2,
                           ddot_avx2, ddot4_avx2, lincomb_avx2, "avx2"};
    return &k;
}

}  // namespace atomvine::detail
