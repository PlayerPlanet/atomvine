// AVX2 + FMA kernels. This file alone is compiled with -mavx2 -mfma (/arch:AVX2 on MSVC);
// dispatch.cpp only calls into it after checking the CPU supports both.
#include <atomvine/kernels.hpp>

#include "internal.hpp"

#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>
#include <memory>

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

// C = A^T A for the leading nvalid x nvalid block, symmetric. Register-blocked 4 x 8
// microkernel over 256-row panels, computing only the upper triangle (j0 >= i0 rounded down
// to a multiple of 8) and mirroring it. Every entry is accumulated over k in the same order
// with the same FMA as the full product, so the values match the unblocked product exactly.
void syrk_avx2(const float* A, int nrows, int nvalid, float* C) {
    std::memset(C, 0, sizeof(float) * PP * PP);
    const int nv = std::min(nvalid, PP);
    const int KB = 256;
    for (int i0 = 0; i0 < nv; i0 += 4) {
        const int i1 = std::min(i0 + 4, nv);
        const int jstart = (i0 / 8) * 8;
        for (int j0 = jstart; j0 < nv; j0 += 8) {
            __m256 c0 = _mm256_setzero_ps(), c1 = c0, c2 = c0, c3 = c0;
            for (int k0 = 0; k0 < nrows; k0 += KB) {
                const int k1 = std::min(k0 + KB, nrows);
                for (int k = k0; k < k1; ++k) {
                    const float* row = A + static_cast<std::size_t>(k) * PP;
                    const __m256 v = _mm256_loadu_ps(row + j0);
                    c0 = _mm256_fmadd_ps(_mm256_broadcast_ss(row + i0), v, c0);
                    if (i1 > i0 + 1) c1 = _mm256_fmadd_ps(_mm256_broadcast_ss(row + i0 + 1), v, c1);
                    if (i1 > i0 + 2) c2 = _mm256_fmadd_ps(_mm256_broadcast_ss(row + i0 + 2), v, c2);
                    if (i1 > i0 + 3) c3 = _mm256_fmadd_ps(_mm256_broadcast_ss(row + i0 + 3), v, c3);
                }
            }
            alignas(32) float vals[4][8];
            _mm256_store_ps(vals[0], c0);
            _mm256_store_ps(vals[1], c1);
            _mm256_store_ps(vals[2], c2);
            _mm256_store_ps(vals[3], c3);
            const int j1 = std::min(j0 + 8, nv);
            for (int i = i0; i < i1; ++i) {
                float* Ci = C + static_cast<std::size_t>(i) * PP;
                const int jb = std::max(j0, i);
                for (int j = jb; j < j1; ++j) {
                    const float v = vals[i - i0][j - j0];
                    Ci[j] = v;
                    C[static_cast<std::size_t>(j) * PP + i] = v;
                }
            }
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

void fit_mu_avx2(const float* PhiF, int ng, int pf, const double* e, double* mu) {
    if (pf == 52) {
        __m256d a0 = _mm256_setzero_pd(), a1 = a0, a2 = a0, a3 = a0, a4 = a0, a5 = a0, a6 = a0;
        __m256d a7 = a0, a8 = a0, a9 = a0, a10 = a0, a11 = a0, a12 = a0;
        for (int i = 0; i < ng; ++i) {
            const float* row = PhiF + static_cast<std::size_t>(i) * PP;
            const __m256d ei = _mm256_set1_pd(e[i]);
            a0 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row)), a0);
            a1 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 4)), a1);
            a2 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 8)), a2);
            a3 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 12)), a3);
            a4 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 16)), a4);
            a5 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 20)), a5);
            a6 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 24)), a6);
            a7 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 28)), a7);
            a8 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 32)), a8);
            a9 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 36)), a9);
            a10 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 40)), a10);
            a11 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 44)), a11);
            a12 = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 48)), a12);
        }
        _mm256_storeu_pd(mu, a0);
        _mm256_storeu_pd(mu + 4, a1);
        _mm256_storeu_pd(mu + 8, a2);
        _mm256_storeu_pd(mu + 12, a3);
        _mm256_storeu_pd(mu + 16, a4);
        _mm256_storeu_pd(mu + 20, a5);
        _mm256_storeu_pd(mu + 24, a6);
        _mm256_storeu_pd(mu + 28, a7);
        _mm256_storeu_pd(mu + 32, a8);
        _mm256_storeu_pd(mu + 36, a9);
        _mm256_storeu_pd(mu + 40, a10);
        _mm256_storeu_pd(mu + 44, a11);
        _mm256_storeu_pd(mu + 48, a12);
        return;
    }
    for (int p = 0; p < pf; ++p) mu[p] = 0.0;
    for (int p0 = 0; p0 < pf; p0 += 16) {
        const int p1 = std::min(p0 + 16, pf);
        const int nb = (p1 - p0 + 3) / 4;
        __m256d acc[4];
        for (int b = 0; b < nb; ++b) acc[b] = _mm256_setzero_pd();
        for (int i = 0; i < ng; ++i) {
            const __m256d ei = _mm256_set1_pd(e[i]);
            const float* row = PhiF + static_cast<std::size_t>(i) * PP + p0;
            for (int b = 0; b < nb; ++b)
                acc[b] = _mm256_fmadd_pd(ei, _mm256_cvtps_pd(_mm_loadu_ps(row + 4 * b)), acc[b]);
        }
        for (int b = 0; b < nb; ++b) {
            alignas(32) double t[4];
            _mm256_store_pd(t, acc[b]);
            for (int k = 0; k < 4 && p0 + 4 * b + k < p1; ++k) mu[p0 + 4 * b + k] = t[k];
        }
    }
}
void fit_as_avx2(const float* PhiF, int ng, int pf, const double* e, float* As) {
    for (int i = 0; i < ng; ++i) {
        const float se = static_cast<float>(std::sqrt(std::max(e[i], 0.0)));
        const __m256 sv = _mm256_set1_ps(se);
        const float* src = PhiF + static_cast<std::size_t>(i) * PP;
        float* dst = As + static_cast<std::size_t>(i) * PP;
        int p = 0;
        for (; p + 8 <= pf; p += 8)
            _mm256_storeu_ps(dst + p, _mm256_mul_ps(sv, _mm256_loadu_ps(src + p)));
        if (p < pf) {
            alignas(32) float tmp[8] = {};
            for (int k = 0; p + k < pf; ++k) tmp[k] = src[p + k];
            __m256 v = _mm256_load_ps(tmp);
            v = _mm256_mul_ps(sv, v);
            _mm256_store_ps(tmp, v);
            for (int k = 0; p + k < pf; ++k) dst[p + k] = tmp[k];
        }
    }
}

double fit_softmax_avx2(const double* s, const double* w, int n, double* e) {
    // Vector max, shift, exp (same vexp4 as vexp_avx2), weighted sum and normalisation.
    __m256d vmax = _mm256_set1_pd(-1e300);
    int i = 0;
    for (; i + 4 <= n; i += 4) vmax = _mm256_max_pd(vmax, _mm256_loadu_pd(s + i));
    alignas(32) double tm[4];
    _mm256_store_pd(tm, vmax);
    double mx = std::max(std::max(tm[0], tm[1]), std::max(tm[2], tm[3]));
    for (; i < n; ++i) mx = std::max(mx, s[i]);
    const __m256d vmx = _mm256_set1_pd(mx);
    __m256d vZ = _mm256_setzero_pd();
    i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d x = _mm256_sub_pd(_mm256_loadu_pd(s + i), vmx);
        __m256d ex = vexp4(x);
        __m256d ev = _mm256_mul_pd(ex, _mm256_loadu_pd(w + i));
        _mm256_storeu_pd(e + i, ev);
        vZ = _mm256_add_pd(vZ, ev);
    }
    alignas(32) double tz[4];
    _mm256_store_pd(tz, vZ);
    double Z = (tz[0] + tz[1]) + (tz[2] + tz[3]);
    for (; i < n; ++i) {
        e[i] = std::exp(s[i] - mx) * w[i];
        Z += e[i];
    }
    const double inv = 1.0 / Z;
    const __m256d vinv = _mm256_set1_pd(inv);
    for (int j = 0; j < n; j += 4) {
        if (j + 4 <= n) _mm256_storeu_pd(e + j, _mm256_mul_pd(_mm256_loadu_pd(e + j), vinv));
        else for (int k = j; k < n; ++k) e[k] *= inv;
    }
    return std::log(Z) + mx;
}

template <int ACT>
void lincomb_block(const double* const* rows, const double* coef, int nrows, int ntasks,
                   double* out, int out_stride, int n) {
    (void)ntasks;
    for (int i = 0; i + 4 <= n; i += 4) {
        __m256d a[ACT];
        for (int t = 0; t < ACT; ++t) a[t] = _mm256_setzero_pd();
        for (int k = 0; k < nrows; ++k) {
            const __m256d v = _mm256_loadu_pd(rows[k] + i);
            for (int t = 0; t < ACT; ++t)
                a[t] = _mm256_fmadd_pd(_mm256_set1_pd(coef[t * nrows + k]), v, a[t]);
        }
        for (int t = 0; t < ACT; ++t)
            _mm256_storeu_pd(out + static_cast<std::size_t>(t) * out_stride + i, a[t]);
    }
    for (int t = 0; t < ACT; ++t) {
        double* o = out + static_cast<std::size_t>(t) * out_stride;
        for (int i = (n / 4) * 4; i < n; ++i) {
            double acc = 0.0;
            for (int k = 0; k < nrows; ++k) acc += coef[t * nrows + k] * rows[k][i];
            o[i] = acc;
        }
    }
}

void lincomb_rows_avx2(const double* const* rows, const double* coef, int nrows, int ntasks,
                       double* out, int out_stride, int n) {
    int t = 0;
    for (; t + 6 <= ntasks; t += 6)
        lincomb_block<6>(rows, coef + static_cast<std::size_t>(t) * nrows, nrows, 6,
                         out + static_cast<std::size_t>(t) * out_stride, out_stride, n);
    switch (ntasks - t) {
        case 5:
            lincomb_block<5>(rows, coef + static_cast<std::size_t>(t) * nrows, nrows, 5,
                             out + static_cast<std::size_t>(t) * out_stride, out_stride, n);
            break;
        case 4:
            lincomb_block<4>(rows, coef + static_cast<std::size_t>(t) * nrows, nrows, 4,
                             out + static_cast<std::size_t>(t) * out_stride, out_stride, n);
            break;
        case 3:
            lincomb_block<3>(rows, coef + static_cast<std::size_t>(t) * nrows, nrows, 3,
                             out + static_cast<std::size_t>(t) * out_stride, out_stride, n);
            break;
        case 2:
            lincomb_block<2>(rows, coef + static_cast<std::size_t>(t) * nrows, nrows, 2,
                             out + static_cast<std::size_t>(t) * out_stride, out_stride, n);
            break;
        case 1:
            lincomb_block<1>(rows, coef + static_cast<std::size_t>(t) * nrows, nrows, 1,
                             out + static_cast<std::size_t>(t) * out_stride, out_stride, n);
            break;
        default:
            break;
    }
}

void fit_eta_avx2(const double* Th, const double* HqT, const float* AtomT, const double* beta,
                  int nq, int nh, int natom, double* s) {
    double Ca[16];
    const int NG = nq * nq;
    for (int a = 0; a < nq; ++a) {
        for (int k = 0; k < nh; ++k) {
            double acc = 0.0;
            for (int j = 0; j < nh; ++j) acc += HqT[j * nq + a] * Th[j * nh + k];
            Ca[k] = acc;
        }
        int b = 0;
        for (; b + 4 <= nq; b += 4) {
            __m256d eta = _mm256_setzero_pd();
            for (int k = 0; k < nh; ++k)
                eta = _mm256_fmadd_pd(_mm256_set1_pd(Ca[k]),
                                      _mm256_loadu_pd(HqT + k * nq + b), eta);
            const int i = a * nq + b;
            for (int q = 0; q < natom; ++q) {
                const __m128 at = _mm_loadu_ps(AtomT + q * NG + i);
                eta = _mm256_fmadd_pd(_mm256_set1_pd(beta[q]), _mm256_cvtps_pd(at), eta);
            }
            _mm256_storeu_pd(s + i, eta);
        }
        for (; b < nq; ++b) {
            const int i = a * nq + b;
            double eta = 0.0;
            for (int k = 0; k < nh; ++k) eta += Ca[k] * HqT[k * nq + b];
            for (int q = 0; q < natom; ++q)
                eta += beta[q] * static_cast<double>(AtomT[q * NG + i]);
            s[i] = eta;
        }
    }
}

// 4 x 8 register tile of C = A * B, with vectorised 4-column and single-row tails so small
// matrices (61 x 61 Sinkhorn systems, block updates) do not fall back to scalar loops.
void dgemm_avx2(double* C, int ldc, const double* A, int lda, const double* B, int ldb, int m,
                int n, int k) {
    int i = 0;
    for (; i + 4 <= m; i += 4) {
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
            __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
            __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
            __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
            for (int p = 0; p < k; ++p) {
                const double* bp = B + static_cast<std::size_t>(p) * ldb + j;
                const __m256d b0 = _mm256_loadu_pd(bp);
                const __m256d b1 = _mm256_loadu_pd(bp + 4);
                const __m256d a0 = _mm256_set1_pd(A[static_cast<std::size_t>(i) * lda + p]);
                const __m256d a1 = _mm256_set1_pd(A[static_cast<std::size_t>(i + 1) * lda + p]);
                const __m256d a2 = _mm256_set1_pd(A[static_cast<std::size_t>(i + 2) * lda + p]);
                const __m256d a3 = _mm256_set1_pd(A[static_cast<std::size_t>(i + 3) * lda + p]);
                c00 = _mm256_fmadd_pd(a0, b0, c00);
                c01 = _mm256_fmadd_pd(a0, b1, c01);
                c10 = _mm256_fmadd_pd(a1, b0, c10);
                c11 = _mm256_fmadd_pd(a1, b1, c11);
                c20 = _mm256_fmadd_pd(a2, b0, c20);
                c21 = _mm256_fmadd_pd(a2, b1, c21);
                c30 = _mm256_fmadd_pd(a3, b0, c30);
                c31 = _mm256_fmadd_pd(a3, b1, c31);
            }
            _mm256_storeu_pd(C + static_cast<std::size_t>(i) * ldc + j, c00);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i) * ldc + j + 4, c01);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 1) * ldc + j, c10);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 1) * ldc + j + 4, c11);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 2) * ldc + j, c20);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 2) * ldc + j + 4, c21);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 3) * ldc + j, c30);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 3) * ldc + j + 4, c31);
        }
        if (j + 4 <= n) {
            __m256d c0 = _mm256_setzero_pd(), c1 = c0, c2 = c0, c3 = c0;
            for (int p = 0; p < k; ++p) {
                const __m256d b0 = _mm256_loadu_pd(B + static_cast<std::size_t>(p) * ldb + j);
                c0 = _mm256_fmadd_pd(_mm256_set1_pd(A[static_cast<std::size_t>(i) * lda + p]), b0, c0);
                c1 = _mm256_fmadd_pd(_mm256_set1_pd(A[static_cast<std::size_t>(i + 1) * lda + p]), b0, c1);
                c2 = _mm256_fmadd_pd(_mm256_set1_pd(A[static_cast<std::size_t>(i + 2) * lda + p]), b0, c2);
                c3 = _mm256_fmadd_pd(_mm256_set1_pd(A[static_cast<std::size_t>(i + 3) * lda + p]), b0, c3);
            }
            _mm256_storeu_pd(C + static_cast<std::size_t>(i) * ldc + j, c0);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 1) * ldc + j, c1);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 2) * ldc + j, c2);
            _mm256_storeu_pd(C + static_cast<std::size_t>(i + 3) * ldc + j, c3);
            j += 4;
        }
        for (; j < n; ++j) {
            for (int r = 0; r < 4; ++r) {
                double s = 0.0;
                const double* a = A + static_cast<std::size_t>(i + r) * lda;
                for (int p = 0; p < k; ++p)
                    s += a[p] * B[static_cast<std::size_t>(p) * ldb + j];
                C[static_cast<std::size_t>(i + r) * ldc + j] = s;
            }
        }
    }
    for (int r = i; r < m; ++r) {
        const double* a = A + static_cast<std::size_t>(r) * lda;
        double* c = C + static_cast<std::size_t>(r) * ldc;
        int j = 0;
        for (; j + 8 <= n; j += 8) {
            __m256d c0 = _mm256_setzero_pd(), c1 = _mm256_setzero_pd();
            for (int p = 0; p < k; ++p) {
                const double* bp = B + static_cast<std::size_t>(p) * ldb + j;
                const __m256d ap = _mm256_set1_pd(a[p]);
                c0 = _mm256_fmadd_pd(ap, _mm256_loadu_pd(bp), c0);
                c1 = _mm256_fmadd_pd(ap, _mm256_loadu_pd(bp + 4), c1);
            }
            _mm256_storeu_pd(c + j, c0);
            _mm256_storeu_pd(c + j + 4, c1);
        }
        if (j + 4 <= n) {
            __m256d c0 = _mm256_setzero_pd();
            for (int p = 0; p < k; ++p) {
                const __m256d ap = _mm256_set1_pd(a[p]);
                c0 = _mm256_fmadd_pd(ap, _mm256_loadu_pd(B + static_cast<std::size_t>(p) * ldb + j), c0);
            }
            _mm256_storeu_pd(c + j, c0);
            j += 4;
        }
        for (; j < n; ++j) {
            double s = 0.0;
            for (int p = 0; p < k; ++p) s += a[p] * B[static_cast<std::size_t>(p) * ldb + j];
            c[j] = s;
        }
    }
}

void trsm_lower_avx2(const double* L, int n, double* X, int nrhs);

bool cholesky_lower_avx2(double* L, int n) {
    constexpr int BS = 16;
    static thread_local std::unique_ptr<double[]> buf;
    static thread_local std::size_t cap = 0;
    const std::size_t need = static_cast<std::size_t>(n) * n * 3 + static_cast<std::size_t>(n);
    if (need > cap) {
        buf.reset(new double[need]);
        cap = need;
    }
    double* P = buf.get();
    double* T = P + static_cast<std::size_t>(n) * n;
    double* Lb = T + static_cast<std::size_t>(n) * n;
    double* col = Lb + static_cast<std::size_t>(n) * n;
    for (int j0 = 0; j0 < n; j0 += BS) {
        const int j1 = std::min(j0 + BS, n);
        const int nb = j1 - j0;
        for (int j = j0; j < j1; ++j) {
            double* lj = L + static_cast<std::size_t>(j) * n;
            const double d = lj[j];
            if (!(d > 0.0)) return false;
            const double sd = std::sqrt(d);
            lj[j] = sd;
            const double inv = 1.0 / sd;
            for (int i = j + 1; i < j1; ++i) {
                const double v = L[static_cast<std::size_t>(i) * n + j] * inv;
                L[static_cast<std::size_t>(i) * n + j] = v;
                col[i] = v;
            }
            for (int i = j + 1; i < j1; ++i) {
                const double a = col[i];
                if (a == 0.0) continue;
                double* li = L + static_cast<std::size_t>(i) * n;
                for (int q = j + 1; q <= i; ++q) li[q] -= a * col[q];
            }
        }
        const int rest = n - j1;
        if (rest > 0) {
            // L21 * L11^T = A21  <=>  L11 * (L21^T) = A21^T
            for (int i = 0; i < rest; ++i)
                for (int k = 0; k < nb; ++k)
                    T[k * rest + i] = L[static_cast<std::size_t>(j1 + i) * n + j0 + k];
            for (int k = 0; k < nb; ++k)
                for (int c = 0; c <= k; ++c)
                    Lb[k * nb + c] = L[static_cast<std::size_t>(j0 + k) * n + j0 + c];
            trsm_lower_avx2(Lb, nb, T, rest);
            for (int i = 0; i < rest; ++i)
                for (int k = 0; k < nb; ++k)
                    L[static_cast<std::size_t>(j1 + i) * n + j0 + k] = T[k * rest + i];
            constexpr int RB = 32;
            for (int i0 = 0; i0 < rest; i0 += RB) {
                const int rows = std::min(RB, rest - i0);
                const int ncols = std::min(rest, i0 + rows);
                dgemm_avx2(P, ncols, L + static_cast<std::size_t>(j1 + i0) * n + j0, n, T, rest,
                       rows, ncols, nb);
                for (int r = 0; r < rows; ++r) {
                    const int i = i0 + r;
                    double* li = L + static_cast<std::size_t>(j1 + i) * n;
                    const double* pi = P + static_cast<std::size_t>(r) * ncols;
                    for (int k = 0; k <= i; ++k) li[j1 + k] -= pi[k];
                }
            }
        }
    }
    return true;
}

void trsm_lower_avx2(const double* L, int n, double* X, int nrhs) {
    constexpr int BS = 16;
    static thread_local std::unique_ptr<double[]> tmp_buf;
    static thread_local std::size_t tmp_cap = 0;
    const std::size_t tmp_need = static_cast<std::size_t>(n) * nrhs;
    if (tmp_need > tmp_cap) {
        tmp_buf.reset(new double[tmp_need]);
        tmp_cap = tmp_need;
    }
    double* tmp = tmp_buf.get();
    for (int j0 = 0; j0 < n; j0 += BS) {
        const int nb = std::min(BS, n - j0);
        for (int ii = 0; ii < nb; ++ii) {
            const int i = j0 + ii;
            double* __restrict xi = X + static_cast<std::size_t>(i) * nrhs;
            const double* li = L + static_cast<std::size_t>(i) * n;
            for (int kk = 0; kk < ii; ++kk) {
                const double a = li[j0 + kk];
                if (a == 0.0) continue;
                const double* __restrict xk = X + static_cast<std::size_t>(j0 + kk) * nrhs;
                const __m256d va = _mm256_set1_pd(a);
                int j = 0;
                for (; j + 4 <= nrhs; j += 4) {
                    const __m256d v = _mm256_loadu_pd(xi + j);
                    const __m256d w = _mm256_loadu_pd(xk + j);
                    _mm256_storeu_pd(xi + j, _mm256_fnmadd_pd(va, w, v));
                }
                for (; j < nrhs; ++j) xi[j] -= a * xk[j];
            }
            const double inv = 1.0 / li[i];
            const __m256d vinv = _mm256_set1_pd(inv);
            int j = 0;
            for (; j + 4 <= nrhs; j += 4)
                _mm256_storeu_pd(xi + j, _mm256_mul_pd(_mm256_loadu_pd(xi + j), vinv));
            for (; j < nrhs; ++j) xi[j] *= inv;
        }
        const int rest = n - j0 - nb;
        if (rest > 0) {
            dgemm_avx2(tmp, nrhs, L + static_cast<std::size_t>(j0 + nb) * n + j0, n,
                       X + static_cast<std::size_t>(j0) * nrhs, nrhs, rest, nrhs, nb);
            for (int ii = 0; ii < rest; ++ii) {
                double* xi = X + static_cast<std::size_t>(j0 + nb + ii) * nrhs;
                const double* ti = tmp + static_cast<std::size_t>(ii) * nrhs;
                int j = 0;
                for (; j + 4 <= nrhs; j += 4) {
                    const __m256d v = _mm256_loadu_pd(xi + j);
                    const __m256d w = _mm256_loadu_pd(ti + j);
                    _mm256_storeu_pd(xi + j, _mm256_sub_pd(v, w));
                }
                for (; j < nrhs; ++j) xi[j] -= ti[j];
            }
        }
    }
}

void scale_both_avx2(double* P, const double* K, const double* a, const double* b, int n) {
    for (int i = 0; i < n; ++i) {
        const __m256d va = _mm256_set1_pd(a[i]);
        const double* ki = K + static_cast<std::size_t>(i) * n;
        double* pi = P + static_cast<std::size_t>(i) * n;
        int j = 0;
        for (; j + 16 <= n; j += 16) {
            _mm256_storeu_pd(pi + j,
                _mm256_mul_pd(_mm256_mul_pd(va, _mm256_loadu_pd(ki + j)), _mm256_loadu_pd(b + j)));
            _mm256_storeu_pd(pi + j + 4,
                _mm256_mul_pd(_mm256_mul_pd(va, _mm256_loadu_pd(ki + j + 4)),
                              _mm256_loadu_pd(b + j + 4)));
            _mm256_storeu_pd(pi + j + 8,
                _mm256_mul_pd(_mm256_mul_pd(va, _mm256_loadu_pd(ki + j + 8)),
                              _mm256_loadu_pd(b + j + 8)));
            _mm256_storeu_pd(pi + j + 12,
                _mm256_mul_pd(_mm256_mul_pd(va, _mm256_loadu_pd(ki + j + 12)),
                              _mm256_loadu_pd(b + j + 12)));
        }
        for (; j + 4 <= n; j += 4)
            _mm256_storeu_pd(pi + j,
                _mm256_mul_pd(_mm256_mul_pd(va, _mm256_loadu_pd(ki + j)), _mm256_loadu_pd(b + j)));
        for (; j < n; ++j) pi[j] = a[i] * ki[j] * b[j];
    }
}

void row_sums_avx2(const double* P, int n, double* r) {
    for (int i = 0; i < n; ++i) {
        const double* pi = P + static_cast<std::size_t>(i) * n;
        __m256d s0 = _mm256_setzero_pd(), s1 = s0, s2 = s0, s3 = s0;
        int j = 0;
        for (; j + 16 <= n; j += 16) {
            s0 = _mm256_add_pd(s0, _mm256_loadu_pd(pi + j));
            s1 = _mm256_add_pd(s1, _mm256_loadu_pd(pi + j + 4));
            s2 = _mm256_add_pd(s2, _mm256_loadu_pd(pi + j + 8));
            s3 = _mm256_add_pd(s3, _mm256_loadu_pd(pi + j + 12));
        }
        for (; j + 4 <= n; j += 4) s0 = _mm256_add_pd(s0, _mm256_loadu_pd(pi + j));
        __m256d total = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
        double acc = hsum(total);
        for (; j < n; ++j) acc += pi[j];
        r[i] = acc;
    }
}

void col_sums_avx2(const double* P, int n, double* c) {
    __m256d acc[4];
    for (int k = 0; k < 4; ++k) acc[k] = _mm256_setzero_pd();
    int j = 0;
    for (; j + 4 <= n; j += 4) {
        __m256d v = _mm256_setzero_pd();
        for (int i = 0; i < n; ++i) v = _mm256_add_pd(v, _mm256_loadu_pd(P + static_cast<std::size_t>(i) * n + j));
        _mm256_storeu_pd(c + j, v);
    }
    for (; j < n; ++j) {
        double s = 0.0;
        for (int i = 0; i < n; ++i) s += P[static_cast<std::size_t>(i) * n + j];
        c[j] = s;
    }
    (void)acc;
}

// Lower triangle of A = P^T diag(1/rs) P; 4 x 8 and 4 x 4 register tiles over grid columns.
void sym_gram_lower_avx2(const double* P, const double* rs, double* A, int n) {
    for (int i0 = 0; i0 < n; i0 += 4) {
        const int rows = std::min(4, n - i0);
        const int imax = i0 + rows - 1;
        if (rows == 4) {
            for (int j0 = 0; j0 <= imax; j0 += 8) {
                const int cols = std::min(8, imax - j0 + 1);
                if (cols == 8) {
                    __m256d c00 = _mm256_setzero_pd(), c01 = _mm256_setzero_pd();
                    __m256d c10 = _mm256_setzero_pd(), c11 = _mm256_setzero_pd();
                    __m256d c20 = _mm256_setzero_pd(), c21 = _mm256_setzero_pd();
                    __m256d c30 = _mm256_setzero_pd(), c31 = _mm256_setzero_pd();
                    for (int k = 0; k < n; ++k) {
                        const double invs = 1.0 / rs[k];
                        const double* pk = P + static_cast<std::size_t>(k) * n;
                        const __m256d b0 = _mm256_loadu_pd(pk + j0);
                        const __m256d b1 = _mm256_loadu_pd(pk + j0 + 4);
                        const __m256d a0 = _mm256_set1_pd(pk[i0] * invs);
                        const __m256d a1 = _mm256_set1_pd(pk[i0 + 1] * invs);
                        const __m256d a2 = _mm256_set1_pd(pk[i0 + 2] * invs);
                        const __m256d a3 = _mm256_set1_pd(pk[i0 + 3] * invs);
                        c00 = _mm256_fmadd_pd(a0, b0, c00);
                        c01 = _mm256_fmadd_pd(a0, b1, c01);
                        c10 = _mm256_fmadd_pd(a1, b0, c10);
                        c11 = _mm256_fmadd_pd(a1, b1, c11);
                        c20 = _mm256_fmadd_pd(a2, b0, c20);
                        c21 = _mm256_fmadd_pd(a2, b1, c21);
                        c30 = _mm256_fmadd_pd(a3, b0, c30);
                        c31 = _mm256_fmadd_pd(a3, b1, c31);
                    }
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0) * n + j0, c00);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0) * n + j0 + 4, c01);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 1) * n + j0, c10);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 1) * n + j0 + 4, c11);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 2) * n + j0, c20);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 2) * n + j0 + 4, c21);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 3) * n + j0, c30);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 3) * n + j0 + 4, c31);
                } else if (cols == 4) {
                    __m256d c0 = _mm256_setzero_pd(), c1 = c0, c2 = c0, c3 = c0;
                    for (int k = 0; k < n; ++k) {
                        const double invs = 1.0 / rs[k];
                        const double* pk = P + static_cast<std::size_t>(k) * n;
                        const __m256d b0 = _mm256_loadu_pd(pk + j0);
                        c0 = _mm256_fmadd_pd(_mm256_set1_pd(pk[i0] * invs), b0, c0);
                        c1 = _mm256_fmadd_pd(_mm256_set1_pd(pk[i0 + 1] * invs), b0, c1);
                        c2 = _mm256_fmadd_pd(_mm256_set1_pd(pk[i0 + 2] * invs), b0, c2);
                        c3 = _mm256_fmadd_pd(_mm256_set1_pd(pk[i0 + 3] * invs), b0, c3);
                    }
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0) * n + j0, c0);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 1) * n + j0, c1);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 2) * n + j0, c2);
                    _mm256_storeu_pd(A + static_cast<std::size_t>(i0 + 3) * n + j0, c3);
                } else {
                    for (int r = 0; r < 4; ++r) {
                        const int i = i0 + r;
                        double* ar = A + static_cast<std::size_t>(i) * n;
                        for (int c = 0; c < cols; ++c) {
                            const int j = j0 + c;
                            double acc = 0.0;
                            for (int k = 0; k < n; ++k)
                                acc += P[static_cast<std::size_t>(k) * n + i] *
                                       P[static_cast<std::size_t>(k) * n + j] / rs[k];
                            ar[j] = acc;
                        }
                    }
                }
            }
        } else {
            for (int r = 0; r < rows; ++r) {
                const int i = i0 + r;
                double* ar = A + static_cast<std::size_t>(i) * n;
                for (int j = 0; j <= i; ++j) {
                    double acc = 0.0;
                    for (int k = 0; k < n; ++k)
                        acc += P[static_cast<std::size_t>(k) * n + i] *
                               P[static_cast<std::size_t>(k) * n + j] / rs[k];
                    ar[j] = acc;
                }
            }
        }
    }
}

inline __m256d vlog_acc4(__m256d x) {
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256i xi = _mm256_castpd_si256(x);
    const __m256i eb = _mm256_srli_epi64(xi, 52);
    __m256d ed =
        _mm256_sub_pd(_mm256_castsi256_pd(_mm256_or_si256(eb, _mm256_set1_epi64x(0x4330000000000000LL))),
                      _mm256_set1_pd(4503599627370496.0 + 1023.0));
    __m256d m =
        _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi64x(0x000FFFFFFFFFFFFFLL)),
                                            _mm256_set1_epi64x(0x3FF0000000000000LL)));
    const __m256d big = _mm256_cmp_pd(m, _mm256_set1_pd(1.4142135623730951), _CMP_GT_OQ);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, _mm256_set1_pd(0.5)), big);
    ed = _mm256_add_pd(ed, _mm256_and_pd(big, one));
    const __m256d s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    const __m256d s2 = _mm256_mul_pd(s, s);
    __m256d q = _mm256_set1_pd(1.0 / 21.0);
    for (int k = 19; k >= 3; k -= 2) q = _mm256_fmadd_pd(q, s2, _mm256_set1_pd(1.0 / k));
    q = _mm256_mul_pd(q, s2);
    const __m256d two_s = _mm256_add_pd(s, s);
    const __m256d lm = _mm256_fmadd_pd(two_s, q, two_s);
    return _mm256_add_pd(_mm256_fmadd_pd(ed, _mm256_set1_pd(1.4286068203094172321e-6), lm),
                         _mm256_mul_pd(ed, _mm256_set1_pd(0.69314575195312500000)));
}

inline __m256d vclamp4(__m256d x, double lo, double hi) {
    return _mm256_min_pd(_mm256_set1_pd(hi), _mm256_max_pd(_mm256_set1_pd(lo), x));
}

template <bool Acc>
inline __m256d vlog_t(__m256d x) {
    return Acc ? vlog_acc4(x) : vlog4(x);
}

/// The eight raw atom log-densities for four points at once (same formulas as atom_values).
template <bool Acc>
inline void atom_values4(__m256d u, __m256d v, __m256d out[NATOM]) {
    static const double lo = norm_cdf(-ZCLIP), hi = 1.0 - lo;
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d u0 = vclamp4(u, lo, hi), u1 = vclamp4(_mm256_sub_pd(one, u), lo, hi);
    const __m256d v0 = vclamp4(v, lo, hi), v1 = vclamp4(_mm256_sub_pd(one, v), lo, hi);
    const __m256d lu0 = vlog_t<Acc>(u0), lu1 = vlog_t<Acc>(u1);
    const __m256d lv0 = vlog_t<Acc>(v0), lv1 = vlog_t<Acc>(v1);
    const __m256d iu0 = _mm256_div_pd(one, _mm256_mul_pd(u0, u0));
    const __m256d iu1 = _mm256_div_pd(one, _mm256_mul_pd(u1, u1));
    const __m256d iv0 = _mm256_div_pd(one, _mm256_mul_pd(v0, v0));
    const __m256d iv1 = _mm256_div_pd(one, _mm256_mul_pd(v1, v1));
    const __m256d l3 = _mm256_set1_pd(std::log(3.0));
    const __m256d c25 = _mm256_set1_pd(-2.5), c3 = _mm256_set1_pd(-3.0);
    constexpr int RU[4] = {0, 1, 0, 1};
    constexpr int RV[4] = {0, 1, 1, 0};
    for (int q = 0; q < 4; ++q) {
        const __m256d lu = RU[q] ? lu1 : lu0, lv = RV[q] ? lv1 : lv0;
        const __m256d iu = RU[q] ? iu1 : iu0, iv = RV[q] ? iv1 : iv0;
        const __m256d S = _mm256_sub_pd(_mm256_add_pd(iu, iv), one);
        const __m256d lS = vlog_t<Acc>(S);
        out[q] = _mm256_fmadd_pd(c25, lS, _mm256_add_pd(_mm256_fmadd_pd(c3, _mm256_add_pd(lu, lv), l3), _mm256_setzero_pd()));
    }
    const __m256d x0 = _mm256_sub_pd(_mm256_setzero_pd(), lu0);
    const __m256d x1 = _mm256_sub_pd(_mm256_setzero_pd(), lu1);
    const __m256d y0 = _mm256_sub_pd(_mm256_setzero_pd(), lv0);
    const __m256d y1 = _mm256_sub_pd(_mm256_setzero_pd(), lv1);
    const __m256d lx0 = vlog_t<Acc>(x0), lx1 = vlog_t<Acc>(x1);
    const __m256d ly0 = vlog_t<Acc>(y0), ly1 = vlog_t<Acc>(y1);
    for (int q = 0; q < 4; ++q) {
        const __m256d x = RU[q] ? x1 : x0, y = RV[q] ? y1 : y0;
        const __m256d lx = RU[q] ? lx1 : lx0, ly = RV[q] ? ly1 : ly0;
        const __m256d A2 = _mm256_add_pd(_mm256_mul_pd(x, x), _mm256_mul_pd(y, y));
        const __m256d A = _mm256_sqrt_pd(A2);
        const __m256d lA2 = vlog_t<Acc>(A2);
        const __m256d lAp1 = vlog_t<Acc>(_mm256_add_pd(A, one));
        __m256d f = _mm256_sub_pd(_mm256_add_pd(x, y), A);
        f = _mm256_fmadd_pd(_mm256_set1_pd(-1.5), lA2, f);
        f = _mm256_add_pd(f, _mm256_add_pd(lx, ly));
        out[4 + q] = _mm256_add_pd(f, lAp1);
    }
}

void hermite_moments_avx2(const double* hu, const double* hv, int n, int stride, double* Mx) {
    for (int j = 0; j <= DEG; ++j) {
        const double* a = hu + static_cast<std::size_t>(j) * stride;
        __m256d s[NH];
        for (int k = 0; k < NH; ++k) s[k] = _mm256_setzero_pd();
        int i = 0;
        for (; i + 4 <= n; i += 4) {
            const __m256d av = _mm256_loadu_pd(a + i);
            for (int k = 0; k <= DEG - j; ++k)
                s[k] = _mm256_fmadd_pd(av, _mm256_loadu_pd(hv + static_cast<std::size_t>(k) * stride + i), s[k]);
        }
        for (int k = 0; k <= DEG - j; ++k) {
            double r = hsum(s[k]);
            const double* b = hv + static_cast<std::size_t>(k) * stride;
            for (int t = i; t < n; ++t) r += a[t] * b[t];
            Mx[j * 9 + k] += r;
        }
    }
}

void atom_sums_avx2(const double* u, const double* v, int n, double* asum) {
    __m256d acc[NATOM];
    for (int a = 0; a < NATOM; ++a) acc[a] = _mm256_setzero_pd();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vals[NATOM];
        atom_values4<false>(_mm256_loadu_pd(u + i), _mm256_loadu_pd(v + i), vals);
        for (int a = 0; a < NATOM; ++a) acc[a] = _mm256_add_pd(acc[a], vals[a]);
    }
    for (int a = 0; a < NATOM; ++a) asum[a] += hsum(acc[a]);
    for (; i < n; ++i) {
        double av[NATOM];
        atom_values(u[i], v[i], av);
        for (int a = 0; a < NATOM; ++a) asum[a] += av[a];
    }
}

void logpdf_z_batch_avx2(const double* theta, double log_norm, const double* u, const double* v,
                         const double* zu, const double* zv, double* out, int n) {
    static const double lo = norm_cdf(-ZCLIP);
    const Model& M = Model::get();
    const int P0 = M.P0;
    double alpha[NATOM];
    double tail0 = -log_norm;
    for (int a = 0; a < NATOM; ++a) {
        alpha[a] = theta[P0 + a] / M.asd[a];
        tail0 -= theta[P0 + a] * M.amu[a] / M.asd[a];
    }
    static const double sqr[NH] = {0.0, 1.0, 1.4142135623730950488, 1.7320508075688772935,
                                   2.0, 2.2360679774997896964, 2.4494897427831780982,
                                   2.6457513110645905905, 2.8284271247461900976};
    static const double invsq[NH] = {1.0, 1.0, 0.7071067811865475244, 0.5773502691896257645,
                                     0.5, 0.4472135954999579393, 0.4082482904638630164,
                                     0.3779644730092272272, 0.3535533905932737622};
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d zua = vclamp4(_mm256_loadu_pd(zu + i), -ZCLIP, ZCLIP);
        const __m256d zva = vclamp4(_mm256_loadu_pd(zv + i), -ZCLIP, ZCLIP);
        __m256d hu[NH], hv[NH];
        hu[0] = _mm256_set1_pd(1.0);
        hu[1] = zua;
        hv[0] = _mm256_set1_pd(1.0);
        hv[1] = zva;
        for (int k = 1; k < DEG; ++k) {
            hu[k + 1] = _mm256_mul_pd(
                _mm256_fmsub_pd(zua, hu[k], _mm256_mul_pd(_mm256_set1_pd(sqr[k]), hu[k - 1])),
                _mm256_set1_pd(invsq[k + 1]));
            hv[k + 1] = _mm256_mul_pd(
                _mm256_fmsub_pd(zva, hv[k], _mm256_mul_pd(_mm256_set1_pd(sqr[k]), hv[k - 1])),
                _mm256_set1_pd(invsq[k + 1]));
        }
        __m256d acc = _mm256_set1_pd(tail0);
        for (int p = 0; p < P0; ++p)
            acc = _mm256_fmadd_pd(_mm256_set1_pd(theta[p]),
                                  _mm256_mul_pd(hu[M.ij[p]], hv[M.ik[p]]), acc);
        __m256d vals[NATOM];
        atom_values4<true>(_mm256_loadu_pd(u + i), _mm256_loadu_pd(v + i), vals);
        for (int a = 0; a < NATOM; ++a)
            acc = _mm256_fmadd_pd(_mm256_set1_pd(alpha[a]), vals[a], acc);
        _mm256_storeu_pd(out + i, acc);
    }
    for (; i < n; ++i) {
        double hu[NH], hv[NH], av[NATOM];
        hermite(zu[i], hu);
        hermite(zv[i], hv);
        double acc = -log_norm;
        for (int p = 0; p < P0; ++p) acc += theta[p] * hu[M.ij[p]] * hv[M.ik[p]];
        atom_values(u[i], v[i], av);
        for (int a = 0; a < NATOM; ++a) acc += alpha[a] * (av[a] - M.amu[a]);
        out[i] = acc;
    }
}

// exp for the h-table row scaling: degree-7 Taylor after range reduction (~1e-8 relative,
// well below the 1e-6 table interpolation accuracy). The fit kernels keep vexp4's degree 10.
inline __m256d vexp7(__m256d x) {
    x = _mm256_max_pd(_mm256_set1_pd(-700.0), _mm256_min_pd(_mm256_set1_pd(700.0), x));
    const __m256d nf = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634)),
                                       _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(nf, _mm256_set1_pd(0.6931471803691238), x);
    r = _mm256_fnmadd_pd(nf, _mm256_set1_pd(1.9082149292705877e-10), r);
    __m256d p = _mm256_set1_pd(1.0 / 5040.0);
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 720.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 120.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 24.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 6.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(0.5));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0));
    const __m128i ni = _mm256_cvtpd_epi32(nf);
    const __m256i eb = _mm256_slli_epi64(
        _mm256_add_epi64(_mm256_cvtepi32_epi64(ni), _mm256_set1_epi64x(1023)), 52);
    return _mm256_mul_pd(p, _mm256_castsi256_pd(eb));
}

void max_exp_avx2(double* x, int n) {
    __m256d m0 = _mm256_set1_pd(-1e300), m1 = m0, m2 = m0, m3 = m0;
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        m0 = _mm256_max_pd(m0, _mm256_loadu_pd(x + i));
        m1 = _mm256_max_pd(m1, _mm256_loadu_pd(x + i + 4));
        m2 = _mm256_max_pd(m2, _mm256_loadu_pd(x + i + 8));
        m3 = _mm256_max_pd(m3, _mm256_loadu_pd(x + i + 12));
    }
    for (; i + 4 <= n; i += 4) m0 = _mm256_max_pd(m0, _mm256_loadu_pd(x + i));
    __m256d m = _mm256_max_pd(_mm256_max_pd(m0, m1), _mm256_max_pd(m2, m3));
    __m128d lo = _mm256_castpd256_pd128(m), hi = _mm256_extractf128_pd(m, 1);
    lo = _mm_max_pd(lo, hi);
    double mx = std::max(_mm_cvtsd_f64(lo), _mm_cvtsd_f64(_mm_unpackhi_pd(lo, lo)));
    for (; i < n; ++i) mx = std::max(mx, x[i]);
    const __m256d mv = _mm256_set1_pd(mx);
    i = 0;
    for (; i + 4 <= n; i += 4)
        _mm256_storeu_pd(x + i, vexp7(_mm256_sub_pd(_mm256_loadu_pd(x + i), mv)));
    for (; i < n; ++i) x[i] = std::exp(std::clamp(x[i] - mx, -700.0, 700.0));
}

void poly_atom_avx2(const double* s, int n, const double* poly, int m, const double* const* rows,
                    const double* beta, double* out) {
    const __m256d c8 = _mm256_set1_pd(poly[8]), c7 = _mm256_set1_pd(poly[7]);
    const __m256d c6 = _mm256_set1_pd(poly[6]), c5 = _mm256_set1_pd(poly[5]);
    const __m256d c4 = _mm256_set1_pd(poly[4]), c3 = _mm256_set1_pd(poly[3]);
    const __m256d c2 = _mm256_set1_pd(poly[2]), c1 = _mm256_set1_pd(poly[1]);
    const __m256d c0 = _mm256_set1_pd(poly[0]);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256d s0 = _mm256_loadu_pd(s + i), s1 = _mm256_loadu_pd(s + i + 4);
        const __m256d s2 = _mm256_loadu_pd(s + i + 8), s3 = _mm256_loadu_pd(s + i + 12);
        __m256d a0 = _mm256_fmadd_pd(c8, s0, c7), a1 = _mm256_fmadd_pd(c8, s1, c7);
        __m256d a2 = _mm256_fmadd_pd(c8, s2, c7), a3 = _mm256_fmadd_pd(c8, s3, c7);
        a0 = _mm256_fmadd_pd(a0, s0, c6); a1 = _mm256_fmadd_pd(a1, s1, c6);
        a2 = _mm256_fmadd_pd(a2, s2, c6); a3 = _mm256_fmadd_pd(a3, s3, c6);
        a0 = _mm256_fmadd_pd(a0, s0, c5); a1 = _mm256_fmadd_pd(a1, s1, c5);
        a2 = _mm256_fmadd_pd(a2, s2, c5); a3 = _mm256_fmadd_pd(a3, s3, c5);
        a0 = _mm256_fmadd_pd(a0, s0, c4); a1 = _mm256_fmadd_pd(a1, s1, c4);
        a2 = _mm256_fmadd_pd(a2, s2, c4); a3 = _mm256_fmadd_pd(a3, s3, c4);
        a0 = _mm256_fmadd_pd(a0, s0, c3); a1 = _mm256_fmadd_pd(a1, s1, c3);
        a2 = _mm256_fmadd_pd(a2, s2, c3); a3 = _mm256_fmadd_pd(a3, s3, c3);
        a0 = _mm256_fmadd_pd(a0, s0, c2); a1 = _mm256_fmadd_pd(a1, s1, c2);
        a2 = _mm256_fmadd_pd(a2, s2, c2); a3 = _mm256_fmadd_pd(a3, s3, c2);
        a0 = _mm256_fmadd_pd(a0, s0, c1); a1 = _mm256_fmadd_pd(a1, s1, c1);
        a2 = _mm256_fmadd_pd(a2, s2, c1); a3 = _mm256_fmadd_pd(a3, s3, c1);
        a0 = _mm256_fmadd_pd(a0, s0, c0); a1 = _mm256_fmadd_pd(a1, s1, c0);
        a2 = _mm256_fmadd_pd(a2, s2, c0); a3 = _mm256_fmadd_pd(a3, s3, c0);
        for (int q = 0; q < m; ++q) {
            const __m256d bq = _mm256_set1_pd(beta[q]);
            const double* r = rows[q] + i;
            a0 = _mm256_fmadd_pd(bq, _mm256_loadu_pd(r), a0);
            a1 = _mm256_fmadd_pd(bq, _mm256_loadu_pd(r + 4), a1);
            a2 = _mm256_fmadd_pd(bq, _mm256_loadu_pd(r + 8), a2);
            a3 = _mm256_fmadd_pd(bq, _mm256_loadu_pd(r + 12), a3);
        }
        _mm256_storeu_pd(out + i, a0);
        _mm256_storeu_pd(out + i + 4, a1);
        _mm256_storeu_pd(out + i + 8, a2);
        _mm256_storeu_pd(out + i + 12, a3);
    }
    for (; i < n; ++i) {
        double v = poly[8];
        for (int k = 7; k >= 0; --k) v = v * s[i] + poly[k];
        for (int q = 0; q < m; ++q) v += beta[q] * rows[q][i];
        out[i] = v;
    }
}

void poly_atom2_avx2(const double* s, int n, const double* poly1, const double* poly2, int m,
                     const double* const* rows, const double* beta1, const double* beta2,
                     double* out1, double* out2) {
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m256d s0 = _mm256_loadu_pd(s + i), s1 = _mm256_loadu_pd(s + i + 4);
        const __m256d s2 = _mm256_loadu_pd(s + i + 8), s3 = _mm256_loadu_pd(s + i + 12);
        __m256d a0 = _mm256_set1_pd(poly1[8]), a1 = a0, a2 = a0, a3 = a0;
        __m256d b0 = _mm256_set1_pd(poly2[8]), b1 = b0, b2 = b0, b3 = b0;
        for (int k = 7; k >= 0; --k) {
            const __m256d c1 = _mm256_set1_pd(poly1[k]), c2 = _mm256_set1_pd(poly2[k]);
            a0 = _mm256_fmadd_pd(a0, s0, c1); a1 = _mm256_fmadd_pd(a1, s1, c1);
            a2 = _mm256_fmadd_pd(a2, s2, c1); a3 = _mm256_fmadd_pd(a3, s3, c1);
            b0 = _mm256_fmadd_pd(b0, s0, c2); b1 = _mm256_fmadd_pd(b1, s1, c2);
            b2 = _mm256_fmadd_pd(b2, s2, c2); b3 = _mm256_fmadd_pd(b3, s3, c2);
        }
        for (int q = 0; q < m; ++q) {
            const __m256d u1 = _mm256_set1_pd(beta1[q]), u2 = _mm256_set1_pd(beta2[q]);
            const double* r = rows[q] + i;
            __m256d rv = _mm256_loadu_pd(r);
            a0 = _mm256_fmadd_pd(u1, rv, a0); b0 = _mm256_fmadd_pd(u2, rv, b0);
            rv = _mm256_loadu_pd(r + 4);
            a1 = _mm256_fmadd_pd(u1, rv, a1); b1 = _mm256_fmadd_pd(u2, rv, b1);
            rv = _mm256_loadu_pd(r + 8);
            a2 = _mm256_fmadd_pd(u1, rv, a2); b2 = _mm256_fmadd_pd(u2, rv, b2);
            rv = _mm256_loadu_pd(r + 12);
            a3 = _mm256_fmadd_pd(u1, rv, a3); b3 = _mm256_fmadd_pd(u2, rv, b3);
        }
        _mm256_storeu_pd(out1 + i, a0); _mm256_storeu_pd(out1 + i + 4, a1);
        _mm256_storeu_pd(out1 + i + 8, a2); _mm256_storeu_pd(out1 + i + 12, a3);
        _mm256_storeu_pd(out2 + i, b0); _mm256_storeu_pd(out2 + i + 4, b1);
        _mm256_storeu_pd(out2 + i + 8, b2); _mm256_storeu_pd(out2 + i + 12, b3);
    }
    for (; i < n; ++i) {
        double v1 = poly1[8], v2 = poly2[8];
        for (int k = 7; k >= 0; --k) {
            v1 = v1 * s[i] + poly1[k];
            v2 = v2 * s[i] + poly2[k];
        }
        for (int q = 0; q < m; ++q) {
            v1 += beta1[q] * rows[q][i];
            v2 += beta2[q] * rows[q][i];
        }
        out1[i] = v1;
        out2[i] = v2;
    }
}

void panel_sums_avx2(const double* eta_start, int nt, int nqt, const double* wq, double* pm) {
    for (int b = 0; b < nt; ++b) pm[b] = 0.0;
    for (int j = 0; j < nqt; ++j) {
        const __m256d wj = _mm256_set1_pd(wq[j]);
        const double* g = eta_start + j * nt;
        int b = 0;
        for (; b + 4 <= nt; b += 4) {
            const __m256d acc = _mm256_fmadd_pd(wj, _mm256_loadu_pd(g + b), _mm256_loadu_pd(pm + b));
            _mm256_storeu_pd(pm + b, acc);
        }
        for (; b < nt; ++b) pm[b] += wq[j] * g[b];
    }
}

void fit_scale_avx2(const float* A, int nrows, const double* e, float* out) {
    for (int i = 0; i < nrows; ++i) {
        const float se = static_cast<float>(std::sqrt(std::max(e[i], 0.0)));
        const __m256 sv = _mm256_set1_ps(se);
        const float* src = A + static_cast<std::size_t>(i) * PP;
        float* dst = out + static_cast<std::size_t>(i) * PP;
        for (int p = 0; p < 48; p += 8)
            _mm256_storeu_ps(dst + p, _mm256_mul_ps(sv, _mm256_loadu_ps(src + p)));
        _mm_storeu_ps(dst + 48, _mm_mul_ps(_mm_set1_ps(se), _mm_loadu_ps(src + 48)));
    }
}

void atom_values_batch_avx2(const double* u, const double* v, int n, double* out) {
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        __m256d vals[NATOM];
        atom_values4<true>(_mm256_loadu_pd(u + i), _mm256_loadu_pd(v + i), vals);
        alignas(32) double buf[NATOM][4];
        for (int a = 0; a < NATOM; ++a) _mm256_store_pd(buf[a], vals[a]);
        for (int l = 0; l < 4; ++l)
            for (int a = 0; a < NATOM; ++a) out[(i + l) * NATOM + a] = buf[a][l];
    }
    for (; i < n; ++i) atom_values(u[i], v[i], out + i * NATOM);
}

void atom_grid_prepare_avx2(const double* v, int n, double* side) {
    static const double lo = norm_cdf(-ZCLIP), hi = 1.0 - lo;
    const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d vraw = _mm256_loadu_pd(v + i);
        const __m256d v0 = vclamp4(vraw, lo, hi);
        const __m256d v1 = vclamp4(_mm256_sub_pd(one, vraw), lo, hi);
        const __m256d lv0 = vlog_acc4(v0), lv1 = vlog_acc4(v1);
        const __m256d y0 = _mm256_sub_pd(zero, lv0), y1 = _mm256_sub_pd(zero, lv1);
        _mm256_storeu_pd(side + 0 * n + i, lv0);
        _mm256_storeu_pd(side + 1 * n + i, lv1);
        _mm256_storeu_pd(side + 2 * n + i, y0);
        _mm256_storeu_pd(side + 3 * n + i, y1);
        _mm256_storeu_pd(side + 4 * n + i, vlog_acc4(y0));
        _mm256_storeu_pd(side + 5 * n + i, vlog_acc4(y1));
        _mm256_storeu_pd(side + 6 * n + i, _mm256_div_pd(one, _mm256_mul_pd(v0, v0)));
        _mm256_storeu_pd(side + 7 * n + i, _mm256_div_pd(one, _mm256_mul_pd(v1, v1)));
    }
    for (; i < n; ++i) {
        const double v0 = std::clamp(v[i], lo, hi), v1 = std::clamp(1.0 - v[i], lo, hi);
        const double lv0 = std::log(v0), lv1 = std::log(v1), y0 = -lv0, y1 = -lv1;
        side[0 * n + i] = lv0;
        side[1 * n + i] = lv1;
        side[2 * n + i] = y0;
        side[3 * n + i] = y1;
        side[4 * n + i] = std::log(y0);
        side[5 * n + i] = std::log(y1);
        side[6 * n + i] = 1.0 / (v0 * v0);
        side[7 * n + i] = 1.0 / (v1 * v1);
    }
}

void atom_grid_row_avx2(double u, const double* v, int n, const double* side, int side_stride,
                        const double* amu, const double* asd, double* out_vals, int stride_vals,
                        double* out_dv, const double* phi, int stride_dv) {
    static const double lo = norm_cdf(-ZCLIP), hi = 1.0 - lo;
    const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
    const __m256d lo_v = _mm256_set1_pd(lo), hi_v = _mm256_set1_pd(hi);
    const double* slv0 = side + 0 * side_stride;
    const double* slv1 = side + 1 * side_stride;
    const double* sy0 = side + 2 * side_stride;
    const double* sy1 = side + 3 * side_stride;
    const double* sly0 = side + 4 * side_stride;
    const double* sly1 = side + 5 * side_stride;
    const double* siv0 = side + 6 * side_stride;
    const double* siv1 = side + 7 * side_stride;
    const __m256d u0s = vclamp4(_mm256_set1_pd(u), lo, hi);
    const __m256d u1s = vclamp4(_mm256_sub_pd(one, _mm256_set1_pd(u)), lo, hi);
    const __m256d lu_s[2] = {vlog_acc4(u0s), vlog_acc4(u1s)};
    const __m256d x_s[2] = {_mm256_sub_pd(zero, lu_s[0]), _mm256_sub_pd(zero, lu_s[1])};
    const __m256d lx_s[2] = {vlog_acc4(x_s[0]), vlog_acc4(x_s[1])};
    const __m256d iu_s[2] = {_mm256_div_pd(one, _mm256_mul_pd(u0s, u0s)),
                             _mm256_div_pd(one, _mm256_mul_pd(u1s, u1s))};
    const __m256d lus[2] = {lu_s[0], lu_s[1]};
    const __m256d lxs[2] = {lx_s[0], lx_s[1]};
    (void)lus;
    (void)lxs;
    const __m256d l3 = _mm256_set1_pd(std::log(3.0));
    double invasd[NATOM];
    for (int a = 0; a < NATOM; ++a) invasd[a] = 1.0 / asd[a];
    constexpr int RU[4] = {0, 1, 0, 1};
    constexpr int RV[4] = {0, 1, 1, 0};
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d vraw = _mm256_loadu_pd(v + i);
        const __m256d v0 = vclamp4(vraw, lo, hi);
        const __m256d v1 = vclamp4(_mm256_sub_pd(one, vraw), lo, hi);
        const __m256d lv0 = _mm256_loadu_pd(slv0 + i), lv1 = _mm256_loadu_pd(slv1 + i);
        const __m256d y0 = _mm256_loadu_pd(sy0 + i), y1 = _mm256_loadu_pd(sy1 + i);
        const __m256d ly0 = _mm256_loadu_pd(sly0 + i), ly1 = _mm256_loadu_pd(sly1 + i);
        const __m256d iv0 = _mm256_loadu_pd(siv0 + i), iv1 = _mm256_loadu_pd(siv1 + i);
        const __m256d vside[2] = {v0, v1};
        const __m256d lvside[2] = {lv0, lv1};
        const __m256d ivside[2] = {iv0, iv1};
        const __m256d yside[2] = {y0, y1};
        const __m256d lyside[2] = {ly0, ly1};
        const __m256d vraw_refl[2] = {vraw, _mm256_sub_pd(one, vraw)};
        const __m256d eps_sl = _mm256_set1_pd(1e-15);
        const __m256d sv0 = _mm256_and_pd(
            _mm256_and_pd(_mm256_cmp_pd(vraw, _mm256_sub_pd(lo_v, eps_sl), _CMP_GE_OQ),
                          _mm256_cmp_pd(vraw, _mm256_add_pd(hi_v, eps_sl), _CMP_LE_OQ)),
            one);
        const __m256d sv1 = _mm256_and_pd(
            _mm256_and_pd(_mm256_cmp_pd(vraw_refl[1], _mm256_sub_pd(lo_v, eps_sl), _CMP_GE_OQ),
                          _mm256_cmp_pd(vraw_refl[1], _mm256_add_pd(hi_v, eps_sl), _CMP_LE_OQ)),
            _mm256_set1_pd(-1.0));
        const __m256d sside[2] = {sv0, sv1};
        const __m256d c3 = _mm256_set1_pd(-3.0), c25 = _mm256_set1_pd(-2.5);
        const double* phi_ptr = phi ? phi + i : nullptr;
        for (int q = 0; q < 4; ++q) {
            const __m256d lu = lu_s[RU[q]], lv = lvside[RV[q]];
            const __m256d S = _mm256_sub_pd(_mm256_add_pd(iu_s[RU[q]], ivside[RV[q]]), one);
            const __m256d lS = vlog_acc4(S);
            if (out_vals) {
                __m256d f = _mm256_fmadd_pd(c3, _mm256_add_pd(lu, lv), l3);
                f = _mm256_fmadd_pd(c25, lS, f);
                f = _mm256_mul_pd(_mm256_sub_pd(f, _mm256_set1_pd(amu[q])),
                                  _mm256_set1_pd(invasd[q]));
                _mm256_storeu_pd(out_vals + q * stride_vals + i, f);
            }
            if (out_dv) {
                const __m256d vv = vside[RV[q]];
                __m256d fv = _mm256_fnmadd_pd(_mm256_set1_pd(3.0), _mm256_div_pd(one, vv),
                                              _mm256_div_pd(_mm256_set1_pd(5.0),
                                                            _mm256_mul_pd(_mm256_mul_pd(vv, _mm256_mul_pd(vv, vv)), S)));
                // fv = -3/vv + 5/(vv^3 S)
                __m256d dv = _mm256_mul_pd(sside[RV[q]], fv);
                dv = _mm256_mul_pd(dv, _mm256_set1_pd(invasd[q]));
                if (phi_ptr) dv = _mm256_mul_pd(dv, _mm256_loadu_pd(phi_ptr));
                _mm256_storeu_pd(out_dv + q * stride_dv + i, dv);
            }
        }
        for (int p = 0; p < 4; ++p) {
            const __m256d x = x_s[RU[p]], y = yside[RV[p]];
            const __m256d lx = lxs[RU[p]], ly = lyside[RV[p]];
            const __m256d A2 = _mm256_add_pd(_mm256_mul_pd(x, x), _mm256_mul_pd(y, y));
            const __m256d A = _mm256_sqrt_pd(A2);
            const __m256d lA2 = vlog_acc4(A2);
            const __m256d lAp1 = vlog_acc4(_mm256_add_pd(A, one));
            if (out_vals) {
                __m256d f = _mm256_sub_pd(_mm256_add_pd(x, y), A);
                f = _mm256_fmadd_pd(_mm256_set1_pd(-1.5), lA2, f);
                f = _mm256_add_pd(f, _mm256_add_pd(lx, ly));
                f = _mm256_add_pd(f, lAp1);
                f = _mm256_mul_pd(_mm256_sub_pd(f, _mm256_set1_pd(amu[4 + p])),
                                  _mm256_set1_pd(invasd[4 + p]));
                _mm256_storeu_pd(out_vals + (4 + p) * stride_vals + i, f);
            }
            if (out_dv) {
                const __m256d vv = vside[RV[p]];
                // fy = -y/A + 1 - 3 y/A2 + 1/y + y/(A(A+1))
                __m256d fy = _mm256_sub_pd(one, _mm256_div_pd(y, A));
                fy = _mm256_fnmadd_pd(_mm256_set1_pd(3.0), _mm256_div_pd(y, A2), fy);
                fy = _mm256_add_pd(fy, _mm256_div_pd(one, y));
                fy = _mm256_fmadd_pd(y, _mm256_div_pd(one, _mm256_mul_pd(A, _mm256_add_pd(A, one))), fy);
                const __m256d fv = _mm256_div_pd(_mm256_sub_pd(zero, fy), vv);
                __m256d dv = _mm256_mul_pd(sside[RV[p]], fv);
                dv = _mm256_mul_pd(dv, _mm256_set1_pd(invasd[4 + p]));
                if (phi_ptr) dv = _mm256_mul_pd(dv, _mm256_loadu_pd(phi_ptr));
                _mm256_storeu_pd(out_dv + (4 + p) * stride_dv + i, dv);
            }
        }
    }
    for (; i < n; ++i) {
        double av[NATOM], du[NATOM], dv[NATOM];
        if (out_vals) {
            atom_values(u, v[i], av);
            for (int a = 0; a < NATOM; ++a)
                out_vals[a * stride_vals + i] = (av[a] - amu[a]) / asd[a];
        }
        if (out_dv) {
            detail::atom_values_grad(u, v[i], av, du, dv, true);
            const double ph = phi ? phi[i] : 1.0;
            for (int a = 0; a < NATOM; ++a)
                out_dv[a * stride_dv + i] = dv[a] * ph / asd[a];
        }
    }
}

inline double dot_avx(const double* a, const double* b, int n) {
    __m256d s0 = _mm256_setzero_pd(), s1 = s0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
        s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
    }
    for (; i + 4 <= n; i += 4)
        s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    double r = hsum(_mm256_add_pd(s0, s1));
    for (; i < n; ++i) r += a[i] * b[i];
    return r;
}

inline double dot3_avx(const double* w, const double* a, const double* b, int n) {
    __m256d s0 = _mm256_setzero_pd(), s1 = s0;
    int i = 0;
    for (; i + 8 <= n; i += 8) {
        s0 = _mm256_fmadd_pd(_mm256_mul_pd(_mm256_loadu_pd(w + i), _mm256_loadu_pd(a + i)),
                             _mm256_loadu_pd(b + i), s0);
        s1 = _mm256_fmadd_pd(_mm256_mul_pd(_mm256_loadu_pd(w + i + 4), _mm256_loadu_pd(a + i + 4)),
                             _mm256_loadu_pd(b + i + 4), s1);
    }
    for (; i + 4 <= n; i += 4)
        s0 = _mm256_fmadd_pd(_mm256_mul_pd(_mm256_loadu_pd(w + i), _mm256_loadu_pd(a + i)),
                             _mm256_loadu_pd(b + i), s0);
    double r = hsum(_mm256_add_pd(s0, s1));
    for (; i < n; ++i) r += w[i] * a[i] * b[i];
    return r;
}

void model_cov_avx2(const double* e, const double* H, const double* atoms, int nq, int ng,
                    const int* ij, const int* ik, int p0, int pf, double* C) {
    constexpr int NP = NH * (NH + 1) / 2;
    int pair_idx[NH][NH];
    int pair_k[NP], pair_k2[NP], np = 0;
    for (int k = 0; k < NH; ++k)
        for (int k2 = k; k2 < NH; ++k2) {
            pair_idx[k][k2] = pair_idx[k2][k] = np;
            pair_k[np] = k;
            pair_k2[np++] = k2;
        }
    alignas(32) double S[NP][NQ];
    alignas(32) double T[NATOM][NH][NQ];
    alignas(32) double wh[NH][NQ];
    auto hsum2 = [](__m256d s) {
        const __m128d t = _mm_add_pd(_mm256_castpd256_pd128(s), _mm256_extractf128_pd(s, 1));
        return _mm_cvtsd_f64(_mm_add_sd(t, _mm_unpackhi_pd(t, t)));
    };
    for (int a = 0; a < nq; ++a) {
        const double* w = e + static_cast<std::size_t>(a) * nq;
        int b = 0;
        for (; b + 4 <= nq; b += 4) {
            const __m256d wv = _mm256_loadu_pd(w + b);
            for (int k = 0; k < NH; ++k)
                _mm256_store_pd(&wh[k][b], _mm256_mul_pd(wv, _mm256_loadu_pd(H + static_cast<std::size_t>(k) * nq + b)));
        }
        for (; b < nq; ++b)
            for (int k = 0; k < NH; ++k) wh[k][b] = w[b] * H[static_cast<std::size_t>(k) * nq + b];
        // S_a = H diag(w_a) H^T, 3 x 3 tiles over the upper triangle.
        for (int bi = 0; bi < 3; ++bi) {
            for (int bj = bi; bj < 3; ++bj) {
                const int k0 = bi * 3, k1 = bj * 3;
                __m256d acc[3][3];
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) acc[r][c] = _mm256_setzero_pd();
                for (int bb = 0; bb + 4 <= nq; bb += 4) {
                    __m256d h[3], q[3];
                    for (int r = 0; r < 3; ++r)
                        h[r] = _mm256_loadu_pd(H + static_cast<std::size_t>(k0 + r) * nq + bb);
                    for (int c = 0; c < 3; ++c)
                        q[c] = _mm256_loadu_pd(&wh[k1 + c][bb]);
                    for (int r = 0; r < 3; ++r)
                        for (int c = 0; c < 3; ++c) acc[r][c] = _mm256_fmadd_pd(h[r], q[c], acc[r][c]);
                }
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) {
                        const int k = k0 + r, k2 = k1 + c;
                        if (k > k2) continue;
                        double v = hsum2(acc[r][c]);
                        for (int bb = (nq / 4) * 4; bb < nq; ++bb)
                            v += H[static_cast<std::size_t>(k) * nq + bb] * wh[k2][bb];
                        S[pair_idx[k][k2]][a] = v;
                    }
            }
        }
        // T_a = Atoms_a * diag(w_a) * H^T, 2 x 3 tiles.
        for (int q0 = 0; q0 < NATOM; q0 += 2) {
            const double* at0 = atoms + static_cast<std::size_t>(q0) * ng + static_cast<std::size_t>(a) * nq;
            const double* at1 = at0 + static_cast<std::size_t>(ng);
            for (int k0 = 0; k0 < NH; k0 += 3) {
                __m256d acc[2][3];
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 3; ++c) acc[r][c] = _mm256_setzero_pd();
                for (int bb = 0; bb + 4 <= nq; bb += 4) {
                    const __m256d a0 = _mm256_loadu_pd(at0 + bb), a1 = _mm256_loadu_pd(at1 + bb);
                    for (int c = 0; c < 3; ++c) {
                        const __m256d q = _mm256_loadu_pd(&wh[k0 + c][bb]);
                        acc[0][c] = _mm256_fmadd_pd(a0, q, acc[0][c]);
                        acc[1][c] = _mm256_fmadd_pd(a1, q, acc[1][c]);
                    }
                }
                for (int r = 0; r < 2; ++r)
                    for (int c = 0; c < 3; ++c) {
                        const int q = q0 + r, k = k0 + c;
                        double v = hsum2(acc[r][c]);
                        for (int bb = (nq / 4) * 4; bb < nq; ++bb)
                            v += atoms[static_cast<std::size_t>(q) * ng + static_cast<std::size_t>(a) * nq + bb] *
                                 wh[k][bb];
                        T[q][k][a] = v;
                    }
            }
        }
    }
    alignas(32) double Hpair[NP][NQ];
    for (int p = 0; p < NP; ++p) {
        const double* h1 = H + static_cast<std::size_t>(pair_k[p]) * nq;
        const double* h2 = H + static_cast<std::size_t>(pair_k2[p]) * nq;
        int a = 0;
        for (; a + 4 <= nq; a += 4)
            _mm256_store_pd(&Hpair[p][a], _mm256_mul_pd(_mm256_loadu_pd(h1 + a), _mm256_loadu_pd(h2 + a)));
        for (; a < nq; ++a) Hpair[p][a] = h1[a] * h2[a];
    }
    for (int p = 0; p < p0; ++p)
        for (int p2 = p; p2 < p0; ++p2) {
            const double v = dot_avx(Hpair[pair_idx[ij[p]][ij[p2]]],
                                     S[pair_idx[ik[p]][ik[p2]]], nq);
            C[static_cast<std::size_t>(p) * pf + p2] = v;
            C[static_cast<std::size_t>(p2) * pf + p] = v;
        }
    for (int p = 0; p < p0; ++p) {
        const double* hj = H + static_cast<std::size_t>(ij[p]) * nq;
        for (int q = 0; q < NATOM; ++q) {
            const double v = dot_avx(hj, T[q][ik[p]], nq);
            C[static_cast<std::size_t>(p) * pf + p0 + q] = v;
            C[static_cast<std::size_t>(p0 + q) * pf + p] = v;
        }
    }
    for (int q = 0; q < NATOM; ++q)
        for (int q2 = q; q2 < NATOM; ++q2) {
            const double v = dot3_avx(e, atoms + static_cast<std::size_t>(q) * ng,
                                      atoms + static_cast<std::size_t>(q2) * ng, ng);
            C[static_cast<std::size_t>(p0 + q) * pf + p0 + q2] = v;
            C[static_cast<std::size_t>(p0 + q2) * pf + p0 + q] = v;
        }
}

double objective_weights_avx2(const float* A, int nrows, const float* th, const double* W,
                              double* e) {
    const __m256 th0 = _mm256_loadu_ps(th), th1 = _mm256_loadu_ps(th + 8);
    const __m256 th2 = _mm256_loadu_ps(th + 16), th3 = _mm256_loadu_ps(th + 24);
    const __m256 th4 = _mm256_loadu_ps(th + 32), th5 = _mm256_loadu_ps(th + 40);
    const __m256 th6 = _mm256_loadu_ps(th + 48);
    for (int i = 0; i < nrows; ++i) {
        const float* row = A + static_cast<std::size_t>(i) * PP;
        __m256 acc = _mm256_mul_ps(_mm256_loadu_ps(row), th0);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + 8), th1, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + 16), th2, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + 24), th3, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + 32), th4, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + 40), th5, acc);
        acc = _mm256_fmadd_ps(_mm256_loadu_ps(row + 48), th6, acc);
        __m128 lo = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        lo = _mm_hadd_ps(lo, lo);
        lo = _mm_hadd_ps(lo, lo);
        e[i] = static_cast<double>(_mm_cvtss_f32(lo));
    }
    __m256d m0 = _mm256_set1_pd(-1e300), m1 = m0, m2 = m0, m3 = m0;
    int i = 0;
    for (; i + 16 <= nrows; i += 16) {
        m0 = _mm256_max_pd(m0, _mm256_loadu_pd(e + i));
        m1 = _mm256_max_pd(m1, _mm256_loadu_pd(e + i + 4));
        m2 = _mm256_max_pd(m2, _mm256_loadu_pd(e + i + 8));
        m3 = _mm256_max_pd(m3, _mm256_loadu_pd(e + i + 12));
    }
    for (; i + 4 <= nrows; i += 4) m0 = _mm256_max_pd(m0, _mm256_loadu_pd(e + i));
    __m256d mm = _mm256_max_pd(_mm256_max_pd(m0, m1), _mm256_max_pd(m2, m3));
    double mx = hsum(mm);
    for (; i < nrows; ++i) mx = std::max(mx, e[i]);
    const __m256d mv = _mm256_set1_pd(mx);
    __m256d Zv = _mm256_setzero_pd();
    i = 0;
    for (; i + 4 <= nrows; i += 4) {
        const __m256d ev = vexp4(_mm256_sub_pd(_mm256_loadu_pd(e + i), mv));
        const __m256d wv = _mm256_mul_pd(ev, _mm256_loadu_pd(W + i));
        _mm256_storeu_pd(e + i, wv);
        Zv = _mm256_add_pd(Zv, wv);
    }
    double Z = hsum(Zv);
    for (; i < nrows; ++i) {
        e[i] = W[i] * std::exp(std::clamp(e[i] - mx, -700.0, 700.0));
        Z += e[i];
    }
    const double inv = 1.0 / Z;
    const __m256d invv = _mm256_set1_pd(inv);
    i = 0;
    for (; i + 4 <= nrows; i += 4)
        _mm256_storeu_pd(e + i, _mm256_mul_pd(_mm256_loadu_pd(e + i), invv));
    for (; i < nrows; ++i) e[i] *= inv;
    return std::log(Z) + mx;
}

void hermite_features_avx2(const double* zu, const double* zv, int n, int stride, double* hu,
                           double* hv) {
    static const double sqr[NH] = {0.0, 1.0, 1.4142135623730950488, 1.7320508075688772935,
                                   2.0, 2.2360679774997896964, 2.4494897427831780982,
                                   2.6457513110645905905, 2.8284271247461900976};
    static const double invsq[NH] = {1.0, 1.0, 0.7071067811865475244, 0.5773502691896257645,
                                     0.5, 0.4472135954999579393, 0.4082482904638630164,
                                     0.3779644730092272272, 0.3535533905932737622};
    int i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d zua = vclamp4(_mm256_loadu_pd(zu + i), -ZCLIP, ZCLIP);
        const __m256d zva = vclamp4(_mm256_loadu_pd(zv + i), -ZCLIP, ZCLIP);
        __m256d a[NH], b[NH];
        a[0] = _mm256_set1_pd(1.0);
        a[1] = zua;
        b[0] = _mm256_set1_pd(1.0);
        b[1] = zva;
        for (int k = 1; k < DEG; ++k) {
            a[k + 1] = _mm256_mul_pd(
                _mm256_fmsub_pd(zua, a[k], _mm256_mul_pd(_mm256_set1_pd(sqr[k]), a[k - 1])),
                _mm256_set1_pd(invsq[k + 1]));
            b[k + 1] = _mm256_mul_pd(
                _mm256_fmsub_pd(zva, b[k], _mm256_mul_pd(_mm256_set1_pd(sqr[k]), b[k - 1])),
                _mm256_set1_pd(invsq[k + 1]));
        }
        for (int k = 0; k < NH; ++k) {
            _mm256_storeu_pd(hu + static_cast<std::size_t>(k) * stride + i, a[k]);
            _mm256_storeu_pd(hv + static_cast<std::size_t>(k) * stride + i, b[k]);
        }
    }
    if (i < n) {
        for (int t = i; t < n; ++t) {
            hu[t] = hv[t] = 1.0;
            hu[stride + t] = std::clamp(zu[t], -ZCLIP, ZCLIP);
            hv[stride + t] = std::clamp(zv[t], -ZCLIP, ZCLIP);
        }
        for (int k = 1; k < DEG; ++k) {
            const double rk = sqr[k], rk1 = invsq[k + 1];
            for (int t = i; t < n; ++t) {
                hu[(k + 1) * stride + t] =
                    (hu[stride + t] * hu[k * stride + t] - rk * hu[(k - 1) * stride + t]) * rk1;
                hv[(k + 1) * stride + t] =
                    (hv[stride + t] * hv[k * stride + t] - rk * hv[(k - 1) * stride + t]) * rk1;
            }
        }
    }
}

}  // namespace

const Kernels* avx2_kernels() {
    static const Kernels k{vlog_avx2, vexp_avx2, syrk_avx2, rowdot_avx2,
                           ddot_avx2, ddot4_avx2, lincomb_avx2,
                           fit_mu_avx2, fit_as_avx2, fit_softmax_avx2, lincomb_rows_avx2,
                           fit_eta_avx2, dgemm_avx2, cholesky_lower_avx2, trsm_lower_avx2,
                           scale_both_avx2, row_sums_avx2, col_sums_avx2,
                           sym_gram_lower_avx2,
                           hermite_moments_avx2, atom_sums_avx2, logpdf_z_batch_avx2,
                           max_exp_avx2, poly_atom_avx2, poly_atom2_avx2, panel_sums_avx2,
                           fit_scale_avx2, atom_values_batch_avx2, atom_grid_prepare_avx2,
                           atom_grid_row_avx2, model_cov_avx2, objective_weights_avx2,
                           hermite_features_avx2, "avx2"};
    return &k;
}

}  // namespace atomvine::detail
