// AVX2 + FMA batch evaluation of the h-function tables: the h-inverse and the h-function of
// four points at a time. Compiled with -mavx2 -mfma; reached through kernels() only on CPUs
// with both. The scalar reference is table_inverse_z / table_eval_z in hfunc.cpp, and this
// file mirrors its table layout (node-major structure of arrays, see tix there).
//
// Each lane follows the scalar fast path: Lagrange stencil in the conditioning score, guide
// estimate of the node interval, a branch-free choice among the three intervals around it,
// one quintic for the panel, a cubic starting point and two Newton steps. Each lane reads its
// contiguous 8-column stencil with two vector loads (faster than gathers for this layout).
// A lane whose bracket or convergence check fails, or that lies beyond the clip, is redone by
// the scalar code, so the results are those of the scalar path up to rounding.
#include <immintrin.h>

#include <atomvine/pair.hpp>
#include <cmath>
#include <cstddef>

#include "table_kernels.hpp"

namespace atomvine::detail {
namespace {

constexpr int NC = HT_COND, NT = HT_RUN, CO = HT_CORDER, GK = HT_GUIDE;
constexpr int MS = HT_MS;  // stride between H, g and g' (as hfunc.cpp)
constexpr int NS = HT_NS;  // stride between running nodes
constexpr double DS = 2.0 * ZCLIP / NT;
// The vector code is written for the default table: an 8-point stencil on a uniform
// conditioning grid and quintic interpolation in the running score. Other builds use the
// scalar kernels (see avx2_table_kernels_usable).
constexpr bool SUPPORTED = CO == 8 && !(HT_CRATIO > 1.0) && ATOMVINE_HT_QUINTIC;
static_assert(static_cast<long long>(NT + 1) * NS < (1LL << 31), "table too large for 32-bit gathers");

struct InvDen {
    double v[8]{};
    constexpr InvDen() {
        for (int k = 0; k < 8; ++k) {
            double d = 1.0;
            for (int j = 0; j < 8; ++j)
                if (j != k) d *= k - j;
            v[k] = 1.0 / d;
        }
    }
};
constexpr InvDen INV_DEN{};

inline __m256d vclamp(__m256d x, double lo, double hi) {
    return _mm256_min_pd(_mm256_max_pd(x, _mm256_set1_pd(lo)), _mm256_set1_pd(hi));
}
inline __m128i iclamp(__m128i x, int lo, int hi) {
    return _mm_min_epi32(_mm_max_epi32(x, _mm_set1_epi32(lo)), _mm_set1_epi32(hi));
}

struct Stencil4 {
    __m128i a0;       // first conditioning node of each lane's stencil
    __m256d w[8];     // Lagrange weights (vector across lanes; also used by the guide)
    double wl[4][8];  // the same weights per lane, for contiguous stencil loads in node4
    int a0s[4];       // S.a0 per lane
};

inline Stencil4 stencil4(__m256d zc) {
    Stencil4 S;
    const __m256d pos = _mm256_div_pd(_mm256_add_pd(vclamp(zc, -ZCLIP, ZCLIP), _mm256_set1_pd(ZCLIP)),
                                      _mm256_set1_pd(2.0 * ZCLIP / NC));
    const __m256d fl = _mm256_floor_pd(pos);
    const __m256d a0 = vclamp(_mm256_sub_pd(fl, _mm256_set1_pd(CO / 2 - 1)), 0.0, NC + 1 - CO);
    S.a0 = _mm256_cvttpd_epi32(a0);
    const __m256d t = _mm256_sub_pd(pos, a0);
    __m256d pre[9], suf[9];
    pre[0] = suf[8] = _mm256_set1_pd(1.0);
    for (int k = 0; k < 8; ++k) pre[k + 1] = _mm256_mul_pd(pre[k], _mm256_sub_pd(t, _mm256_set1_pd(k)));
    for (int k = 7; k >= 0; --k) suf[k] = _mm256_mul_pd(suf[k + 1], _mm256_sub_pd(t, _mm256_set1_pd(k)));
    alignas(32) double wt[8][4];
    for (int k = 0; k < 8; ++k) {
        S.w[k] = _mm256_mul_pd(_mm256_mul_pd(pre[k], suf[k + 1]), _mm256_set1_pd(INV_DEN.v[k]));
        _mm256_store_pd(wt[k], S.w[k]);
    }
    for (int l = 0; l < 4; ++l)
        for (int k = 0; k < 8; ++k) S.wl[l][k] = wt[k][l];
    alignas(16) int a0v[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(a0v), S.a0);
    for (int l = 0; l < 4; ++l) S.a0s[l] = a0v[l];
    return S;
}

/// Stencil-combined value of the table quantity at T (H, or g / g' with T offset by MS / 2 MS) at
/// running node `node` of each lane.
inline __m256d node4(const double* T, const Stencil4& S, __m128i node) {
    alignas(16) int ns[4];
    _mm_store_si128(reinterpret_cast<__m128i*>(ns), node);
    alignas(32) double vals[4];
    for (int l = 0; l < 4; ++l) {
        const double* base = T + static_cast<std::size_t>(ns[l]) * NS + S.a0s[l];
        const __m256d v0 = _mm256_loadu_pd(base);
        const __m256d v1 = _mm256_loadu_pd(base + 4);
        const __m256d w0 = _mm256_loadu_pd(S.wl[l]);
        const __m256d w1 = _mm256_loadu_pd(S.wl[l] + 4);
        const __m256d p = _mm256_fmadd_pd(v1, w1, _mm256_mul_pd(v0, w0));
        __m128d lo = _mm256_castpd256_pd128(p);
        lo = _mm_add_pd(lo, _mm256_extractf128_pd(p, 1));
        vals[l] = _mm_cvtsd_f64(_mm_add_sd(lo, _mm_unpackhi_pd(lo, lo)));
    }
    return _mm256_load_pd(vals);
}

/// Quintic in the panel-local t from combined node values (as panel_poly in hfunc.cpp).
struct Poly4 {
    __m256d c[6];
};
inline Poly4 panel_poly4(__m256d H0, __m256d g0, __m256d gp0, __m256d H1, __m256d g1, __m256d gp1) {
    const __m256d ds = _mm256_set1_pd(DS), ds2 = _mm256_set1_pd(DS * DS);
    const __m256d m0 = _mm256_mul_pd(g0, ds), m1 = _mm256_mul_pd(g1, ds);
    const __m256d a0 = _mm256_mul_pd(gp0, ds2), a1 = _mm256_mul_pd(gp1, ds2);
    const __m256d D = _mm256_sub_pd(H0, H1);
    auto lin = [](double cD, __m256d D, double cm0, __m256d m0, double ca0, __m256d a0, double ca1,
                  __m256d a1, double cm1, __m256d m1) {
        __m256d r = _mm256_mul_pd(_mm256_set1_pd(cD), D);
        r = _mm256_fmadd_pd(_mm256_set1_pd(cm0), m0, r);
        r = _mm256_fmadd_pd(_mm256_set1_pd(ca0), a0, r);
        r = _mm256_fmadd_pd(_mm256_set1_pd(ca1), a1, r);
        return _mm256_fmadd_pd(_mm256_set1_pd(cm1), m1, r);
    };
    Poly4 P;
    P.c[0] = H0;
    P.c[1] = m0;
    P.c[2] = _mm256_mul_pd(_mm256_set1_pd(0.5), a0);
    P.c[3] = lin(-10.0, D, -6.0, m0, -1.5, a0, 0.5, a1, -4.0, m1);
    P.c[4] = lin(15.0, D, 8.0, m0, 1.5, a0, -1.0, a1, 7.0, m1);
    P.c[5] = lin(-6.0, D, -3.0, m0, -0.5, a0, 0.5, a1, -3.0, m1);
    return P;
}
inline __m256d poly4(const Poly4& P, __m256d t, __m256d* dt) {
    __m256d v = P.c[5], d = _mm256_mul_pd(_mm256_set1_pd(5.0), P.c[5]);
    v = _mm256_fmadd_pd(v, t, P.c[4]);
    d = _mm256_fmadd_pd(d, t, _mm256_mul_pd(_mm256_set1_pd(4.0), P.c[4]));
    v = _mm256_fmadd_pd(v, t, P.c[3]);
    d = _mm256_fmadd_pd(d, t, _mm256_mul_pd(_mm256_set1_pd(3.0), P.c[3]));
    v = _mm256_fmadd_pd(v, t, P.c[2]);
    d = _mm256_fmadd_pd(d, t, _mm256_mul_pd(_mm256_set1_pd(2.0), P.c[2]));
    v = _mm256_fmadd_pd(v, t, P.c[1]);
    d = _mm256_fmadd_pd(d, t, P.c[1]);
    *dt = d;
    return _mm256_fmadd_pd(v, t, P.c[0]);
}

// log(x) for normal x > 0: exponent split and the atanh series of the mantissa to s^21
// (|s| <= 0.172, truncation below 1e-19), about 2 ulp. More terms than vlog4 in
// kernels_avx2.cpp, whose 1e-11 is fine for density tables but not for quantiles.
inline __m256d vlog_acc(__m256d x) {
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
    const __m256d s = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one)), s2 = _mm256_mul_pd(s, s);
    __m256d q = _mm256_set1_pd(1.0 / 21.0);
    for (int k = 19; k >= 3; k -= 2) q = _mm256_fmadd_pd(q, s2, _mm256_set1_pd(1.0 / k));
    q = _mm256_mul_pd(q, s2);  // atanh(s) / s - 1
    const __m256d two_s = _mm256_add_pd(s, s);
    const __m256d lm = _mm256_fmadd_pd(two_s, q, two_s);
    // ed * ln 2 in two parts, so the sum keeps the mantissa's accuracy.
    return _mm256_add_pd(_mm256_fmadd_pd(ed, _mm256_set1_pd(1.4286068203094172321e-6), lm),
                         _mm256_mul_pd(ed, _mm256_set1_pd(0.69314575195312500000)));
}

template <int N>
inline __m256d horner(const double (&c)[N], __m256d x) {
    __m256d v = _mm256_set1_pd(c[N - 1]);
    for (int k = N - 2; k >= 0; --k) v = _mm256_fmadd_pd(v, x, _mm256_set1_pd(c[k]));
    return v;
}

// exp(x) with a double-precision range reduction and degree-13 Taylor polynomial (~1e-16
// relative error on [-700, 700]). The fit kernels' vexp4 (1e-13) is not accurate enough for
// the normal CDF of an h-inverse result, which feeds later conditional distributions.
inline __m256d vexp_acc(__m256d x) {
    x = _mm256_max_pd(_mm256_set1_pd(-700.0), _mm256_min_pd(_mm256_set1_pd(700.0), x));
    const __m256d nf = _mm256_round_pd(_mm256_mul_pd(x, _mm256_set1_pd(1.4426950408889634074)),
                                        _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(nf, _mm256_set1_pd(0.693147180369123816490), x);
    r = _mm256_fnmadd_pd(nf, _mm256_set1_pd(1.90821492927058770002e-10), r);
    __m256d p = _mm256_set1_pd(1.0 / 6227020800.0);  // 1 / 13!
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 479001600.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 39916800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 3628800.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 362880.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 40320.0));
    p = _mm256_fmadd_pd(p, r, _mm256_set1_pd(1.0 / 5040.0));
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

// Cephes's double-precision rational approximations of erf (|x| < 1) and erfc (|x| < 8),
// coefficients highest degree first. In the h-table range |z| <= ZCLIP = 3.5, so
// |z| / sqrt(2) <= 2.48 and the |x| >= 8 branch of erfc is never needed.
constexpr double ERF_T[5] = {9.60497373987051638749e0, 9.00260197203842689217e1,
                             2.23200534594684319226e3, 7.00332514112805075473e3,
                             5.55923013010394962768e4};
constexpr double ERF_U[6] = {1.0,
                             3.35617141647503099647e1,
                             5.21357949780152679795e2,
                             4.59432382970980127987e3,
                             2.26290000613890934246e4,
                             4.92673942608635921086e4};
constexpr double ERFC_P[9] = {2.46196981473530512524e-10,
                              5.64189564831068821977e-1,
                              7.46321056442269912687e0,
                              4.86371970985681366614e1,
                              1.96520832956077098242e2,
                              5.26445194995477358631e2,
                              9.34528527171957607540e2,
                              1.02755188689515710272e3,
                              5.57535335369399327526e2};
constexpr double ERFC_Q[9] = {1.0,
                              1.32281951154744992508e1,
                              8.67072140885989742329e1,
                              3.54937778887819891062e2,
                              9.75708501743205489753e2,
                              1.82390916687909736289e3,
                              2.24633760818710981792e3,
                              1.65666309194161350182e3,
                              5.57535340817727675546e2};

template <int N>
inline __m256d horner_desc(const double (&c)[N], __m256d x) {
    __m256d v = _mm256_set1_pd(c[0]);
    for (int k = 1; k < N; ++k) v = _mm256_fmadd_pd(v, x, _mm256_set1_pd(c[k]));
    return v;
}

// Phi(z) for four lanes, matching 0.5 * erfc(-z / sqrt(2)) to ~2e-16 absolute (~3e-15
// relative near the clip ends).
inline __m256d vnorm_cdf4(__m256d z) {
    const __m256d zero = _mm256_setzero_pd(), one = _mm256_set1_pd(1.0),
                  half = _mm256_set1_pd(0.5);
    const __m256d az = _mm256_andnot_pd(_mm256_set1_pd(-0.0), z);
    const __m256d a = _mm256_mul_pd(az, _mm256_set1_pd(0.707106781186547524400844362104849039));
    const __m256d a2 = _mm256_mul_pd(a, a);
    const __m256d erfv = _mm256_mul_pd(_mm256_mul_pd(a, horner_desc(ERF_T, a2)),
                                       _mm256_div_pd(one, horner_desc(ERF_U, a2)));
    const __m256d erfcv = _mm256_mul_pd(
        vexp_acc(_mm256_sub_pd(zero, a2)),
        _mm256_div_pd(horner_desc(ERFC_P, a), horner_desc(ERFC_Q, a)));
    const __m256d small = _mm256_cmp_pd(a, one, _CMP_LT_OQ);
    const __m256d phi_pos = _mm256_blendv_pd(
        _mm256_sub_pd(one, _mm256_mul_pd(half, erfcv)), _mm256_fmadd_pd(half, erfv, half), small);
    const __m256d phi_neg = _mm256_blendv_pd(
        _mm256_mul_pd(half, erfcv), _mm256_fnmadd_pd(half, erfv, half), small);
    return _mm256_blendv_pd(phi_pos, phi_neg, _mm256_cmp_pd(z, zero, _CMP_LT_OQ));
}

// Wichura (1988), Algorithm AS 241 (PPND16): rational approximations of the normal quantile,
// relative accuracy about 1e-16. Coefficients in increasing powers.
constexpr double AS_A[8] = {3.3871328727963666080e0,  1.3314166789178437745e+2, 1.9715909503065514427e+3,
                            1.3731693765509461125e+4, 4.5921953931549871457e+4, 6.7265770927008700853e+4,
                            3.3430575583588128105e+4, 2.5090809287301226727e+3};
constexpr double AS_B[8] = {1.0,
                            4.2313330701600911252e+1,
                            6.8718700749205790830e+2,
                            5.3941960214247511077e+3,
                            2.1213794301586595867e+4,
                            3.9307895800092710610e+4,
                            2.8729085735721942674e+4,
                            5.2264952788528545610e+3};
constexpr double AS_C[8] = {1.42343711074968357734e0,  4.63033784615654529590e0, 5.76949722146069140550e0,
                            3.64784832476320460504e0,  1.27045825245236838258e0, 2.41780725177450611770e-1,
                            2.27238449892691845833e-2, 7.74545014278341407640e-4};
constexpr double AS_D[8] = {1.0,
                            2.05319162663775882187e0,
                            1.67638483018380384940e0,
                            6.89767334985100004550e-1,
                            1.48103976427480074590e-1,
                            1.51986665636164571966e-2,
                            5.47593808499534494600e-4,
                            1.05075007164441684324e-9};

/// Normal score clamped to [-ZCLIP, ZCLIP], as clamp(norm_quantile(u)) (to about 1e-16 relative;
/// the scalar path refines Acklam's approximation by a Halley step instead). The third range
/// of AS 241 (r > 5, u < 1e-11) lies beyond the clip and is not needed.
void score_avx2(const double* u, double* z, std::size_t n) {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m256d p = vclamp(_mm256_loadu_pd(u + i), 1e-12, 1.0 - 1e-12);
        const __m256d q = _mm256_sub_pd(p, _mm256_set1_pd(0.5));
        const __m256d aq = _mm256_andnot_pd(_mm256_set1_pd(-0.0), q);
        const __m256d central = _mm256_cmp_pd(aq, _mm256_set1_pd(0.425), _CMP_LE_OQ);
        __m256d zz;
        const __m256d rc = _mm256_fnmadd_pd(q, q, _mm256_set1_pd(0.180625));
        const __m256d zc = _mm256_div_pd(_mm256_mul_pd(q, horner(AS_A, rc)), horner(AS_B, rc));
        if (_mm256_movemask_pd(central) == 15) {
            zz = zc;
        } else {
            const __m256d pt = _mm256_min_pd(p, _mm256_sub_pd(_mm256_set1_pd(1.0), p));
            const __m256d r = _mm256_sub_pd(_mm256_sqrt_pd(_mm256_sub_pd(_mm256_setzero_pd(), vlog_acc(pt))),
                                            _mm256_set1_pd(1.6));
            __m256d zt = _mm256_div_pd(horner(AS_C, r), horner(AS_D, r));
            zt = _mm256_or_pd(zt, _mm256_and_pd(q, _mm256_set1_pd(-0.0)));  // sign of q
            zz = _mm256_blendv_pd(zt, zc, central);
        }
        _mm256_storeu_pd(z + i, vclamp(zz, -ZCLIP, ZCLIP));
    }
    for (; i < n; ++i) z[i] = std::fmin(std::fmax(norm_quantile(u[i]), -ZCLIP), ZCLIP);
}

void table_inverse_avx2(const double* T, const float* guide, const double* zc, const double* p, double* u,
                        double* z, std::size_t n) {
    std::size_t i = 0;
    if (SUPPORTED && guide) {
        const __m256d one = _mm256_set1_pd(1.0), zero = _mm256_setzero_pd();
        for (; i + 4 <= n; i += 4) {
            const __m256d pv = vclamp(_mm256_loadu_pd(p + i), 0.0, 1.0);
            const Stencil4 S = stencil4(_mm256_loadu_pd(zc + i));
            // Guide estimate of the node interval.
            const __m256d pj = _mm256_mul_pd(pv, _mm256_set1_pd(GK));
            const __m256d jd = vclamp(_mm256_floor_pd(pj), 0.0, GK - 1);
            const __m256d fj = _mm256_sub_pd(pj, jd);
            const __m128i gi =
                _mm_add_epi32(_mm_mullo_epi32(S.a0, _mm_set1_epi32(GK + 1)), _mm256_cvttpd_epi32(jd));
            __m256d pos0 = zero, pos1 = zero;
            for (int k = 0; k < 8; ++k) {
                const __m128i ik = _mm_add_epi32(gi, _mm_set1_epi32(k * (GK + 1)));
                pos0 = _mm256_fmadd_pd(S.w[k], _mm256_cvtps_pd(_mm_i32gather_ps(guide, ik, 4)), pos0);
                pos1 = _mm256_fmadd_pd(
                    S.w[k], _mm256_cvtps_pd(_mm_i32gather_ps(guide, _mm_add_epi32(ik, _mm_set1_epi32(1)), 4)),
                    pos1);
            }
            const __m256d posg = _mm256_fmadd_pd(fj, _mm256_sub_pd(pos1, pos0), pos0);
            const __m128i b = iclamp(_mm256_cvttpd_epi32(posg), 1, NT - 2);
            // The three intervals around it: values at b - 1 .. b + 2.
            const __m256d v0 = node4(T, S, _mm_sub_epi32(b, _mm_set1_epi32(1)));
            const __m256d v1 = node4(T, S, b);
            const __m256d v2 = node4(T, S, _mm_add_epi32(b, _mm_set1_epi32(1)));
            const __m256d v3 = node4(T, S, _mm_add_epi32(b, _mm_set1_epi32(2)));
            __m256d ok = _mm256_and_pd(_mm256_cmp_pd(v0, pv, _CMP_LT_OQ), _mm256_cmp_pd(pv, v3, _CMP_LE_OQ));
            const __m256d m1 = _mm256_cmp_pd(v1, pv, _CMP_LT_OQ), m2 = _mm256_cmp_pd(v2, pv, _CMP_LT_OQ);
            const __m128i step =
                _mm256_cvttpd_epi32(_mm256_add_pd(_mm256_and_pd(m1, one), _mm256_and_pd(m2, one)));
            const __m128i lo = _mm_add_epi32(_mm_sub_epi32(b, _mm_set1_epi32(1)), step);
            const __m128i hi = _mm_add_epi32(lo, _mm_set1_epi32(1));
            const __m256d H0 = _mm256_blendv_pd(_mm256_blendv_pd(v0, v1, m1), v2, m2);
            const __m256d H1 = _mm256_blendv_pd(_mm256_blendv_pd(v1, v2, m1), v3, m2);
            const __m256d g1 = node4(T + MS, S, hi);
            const Poly4 P = panel_poly4(H0, node4(T + MS, S, lo), node4(T + 2 * MS, S, lo), H1, g1,
                                        node4(T + 2 * MS, S, hi));
            // Cubic Hermite start for the inverse (inverse_guess in hfunc.cpp).
            const __m256d D = _mm256_sub_pd(H1, H0), D3 = _mm256_div_pd(D, _mm256_set1_pd(3.0));
            const __m256d uu = vclamp(_mm256_div_pd(_mm256_sub_pd(pv, H0), D), 0.0, 1.0);
            const __m256d m1s = _mm256_mul_pd(g1, _mm256_set1_pd(DS));
            const __m256d s0 = _mm256_blendv_pd(_mm256_set1_pd(3.0), _mm256_div_pd(D, P.c[1]),
                                                _mm256_cmp_pd(P.c[1], D3, _CMP_GT_OQ));
            const __m256d s1 = _mm256_blendv_pd(_mm256_set1_pd(3.0), _mm256_div_pd(D, m1s),
                                                _mm256_cmp_pd(m1s, D3, _CMP_GT_OQ));
            const __m256d u2 = _mm256_mul_pd(uu, uu), u3 = _mm256_mul_pd(u2, uu);
            __m256d t = _mm256_add_pd(_mm256_mul_pd(_mm256_set1_pd(-2.0), u3),
                                      _mm256_mul_pd(_mm256_set1_pd(3.0), u2));
            t = _mm256_fmadd_pd(_mm256_add_pd(_mm256_sub_pd(u3, _mm256_mul_pd(_mm256_set1_pd(2.0), u2)), uu),
                                s0, t);
            t = vclamp(_mm256_fmadd_pd(_mm256_sub_pd(u3, u2), s1, t), 0.0, 1.0);
            __m256d d = zero, f = zero;
            for (int it = 0; it < 2; ++it) {
                f = _mm256_sub_pd(poly4(P, t, &d), pv);
                t = vclamp(_mm256_sub_pd(t, _mm256_div_pd(f, d)), 0.0, 1.0);
            }
            const __m256d absf = _mm256_andnot_pd(_mm256_set1_pd(-0.0), f);
            ok = _mm256_and_pd(ok, _mm256_cmp_pd(d, zero, _CMP_GT_OQ));
            ok = _mm256_and_pd(ok, _mm256_cmp_pd(absf, _mm256_mul_pd(_mm256_set1_pd(1e-9), d), _CMP_LE_OQ));
            const __m256d x = _mm256_fmadd_pd(_mm256_add_pd(_mm256_cvtepi32_pd(lo), t), _mm256_set1_pd(DS),
                                              _mm256_set1_pd(-ZCLIP));
            alignas(32) double xs[4];
            alignas(32) double us[4];
            _mm256_store_pd(xs, x);
            _mm256_store_pd(us, vnorm_cdf4(x));
            const int okm = _mm256_movemask_pd(ok);
            for (int l = 0; l < 4; ++l) {
                if (okm >> l & 1) {
                    z[i + l] = xs[l];
                    u[i + l] = us[l];
                } else {
                    u[i + l] = table_inverse_z(T, guide, zc[i + l], p[i + l], &z[i + l]);
                }
            }
        }
    }
    for (; i < n; ++i) u[i] = table_inverse_z(T, guide, zc[i], p[i], &z[i]);
}

void table_eval_avx2(const double* T, const double* zc, const double* x, const double* r, double* out,
                     std::size_t n) {
    std::size_t i = 0;
    if (SUPPORTED) {
        for (; i + 4 <= n; i += 4) {
            const __m256d xv = _mm256_loadu_pd(x + i);
            const __m256d inside = _mm256_and_pd(_mm256_cmp_pd(xv, _mm256_set1_pd(-ZCLIP), _CMP_GT_OQ),
                                                 _mm256_cmp_pd(xv, _mm256_set1_pd(ZCLIP), _CMP_LT_OQ));
            const Stencil4 S = stencil4(_mm256_loadu_pd(zc + i));
            const __m256d pp = _mm256_div_pd(_mm256_add_pd(vclamp(xv, -ZCLIP, ZCLIP), _mm256_set1_pd(ZCLIP)),
                                             _mm256_set1_pd(DS));
            const __m128i b = iclamp(_mm256_cvttpd_epi32(pp), 0, NT - 1),
                          b1 = _mm_add_epi32(b, _mm_set1_epi32(1));
            const __m256d t = _mm256_sub_pd(pp, _mm256_cvtepi32_pd(b));
            const Poly4 P = panel_poly4(node4(T, S, b), node4(T + MS, S, b), node4(T + 2 * MS, S, b),
                                        node4(T, S, b1), node4(T + MS, S, b1), node4(T + 2 * MS, S, b1));
            __m256d d;
            const __m256d h = vclamp(poly4(P, t, &d), 1e-10, 1.0 - 1e-10);
            const int in = _mm256_movemask_pd(inside);
            if (in == 15) {
                _mm256_storeu_pd(out + i, h);
            } else {  // out may alias an input (elementwise): each lane reads before it writes
                alignas(32) double hs[4];
                _mm256_store_pd(hs, h);
                for (int l = 0; l < 4; ++l)
                    out[i + l] = in >> l & 1 ? hs[l] : table_eval_z(T, zc[i + l], x[i + l], r[i + l]);
            }
        }
    }
    for (; i < n; ++i) out[i] = table_eval_z(T, zc[i], x[i], r[i]);
}

}  // namespace

TableKernels avx2_table_kernels() { return {table_inverse_avx2, table_eval_avx2, score_avx2}; }

}  // namespace atomvine::detail
