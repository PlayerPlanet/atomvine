// AVX2 + FMA kernels. This file alone is compiled with -mavx2 -mfma (/arch:AVX2 on MSVC);
// dispatch.cpp only calls into it after checking the CPU supports both.
#include <atomvine/kernels.hpp>
#include <atomvine/pair.hpp>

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
    for (int p = 0; p < pf; ++p) mu[p] = 0.0;
    // Accumulate 4 parameters per vector; the table rows stay in L2 between parameter blocks.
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

}  // namespace

const Kernels* avx2_kernels() {
    static const Kernels k{vlog_avx2, vexp_avx2, syrk_avx2, rowdot_avx2,
                           ddot_avx2, ddot4_avx2, lincomb_avx2,
                           fit_mu_avx2, fit_as_avx2, fit_softmax_avx2, lincomb_rows_avx2,
                           fit_eta_avx2, dgemm_avx2, cholesky_lower_avx2, trsm_lower_avx2,
                           scale_both_avx2, row_sums_avx2, col_sums_avx2,
                           sym_gram_lower_avx2, "avx2"};
    return &k;
}

}  // namespace atomvine::detail
