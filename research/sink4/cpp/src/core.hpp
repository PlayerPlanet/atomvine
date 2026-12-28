// sink4: grid minimum-information pair copula (Bedford-Daneshkhah-Wilson 2016).
//
// Dependency-free FP64 reimplementation of research/fp4/{grid,sink4}.py.  Same algorithm:
// bilinear grid copula on normal scores, Demmler-Reinsch bump basis, eight tail atoms,
// Sinkhorn-Newton with profiled margins (Schur complement of the margin potentials) and a
// trust region on the log-density.  Only the fixed basis is cached; all linear algebra is
// hand written and every formula follows the prototype's.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX2__) || (defined(_MSC_VER) && defined(_M_X64))
#define SINK4_SIMD 1
#include <immintrin.h>
#endif

namespace sink4 {

// ---- fixed model shape (prototype defaults) ------------------------------------------------
constexpr int M = 61;                    // grid nodes
constexpr double ZMAX = 3.6;             // normal-score range
constexpr int KE = 12;                   // Demmler-Reinsch basis functions
constexpr int NBUMP = 32;                // binomial bumps ((M+3)/2 for odd M)
constexpr int NATOM = 8;                 // tail atoms
constexpr int NPHI = KE * KE + NATOM;    // 152 parameters
constexpr int MM = M * M;                // 3721
constexpr int MP = M + 2;                // padded tables
constexpr int MPM = MP * MP;             // 3969
constexpr int NEE = KE * KE;             // 144
constexpr int NMM = 2 * M;               // 122 margin potentials

constexpr double CLIP_ATOM = 3.5;
constexpr double SINK_TOL = 1e-11;
constexpr int SINK_MAXIT = 200;
constexpr double GRAD_TOL = 1e-7;
constexpr int FIT_MAXIT = 60;
constexpr double TRUST_LOG = 8.0;
constexpr double PEN_EPS = 1e-6;
constexpr double ARM_EPS = 1e-13;        // prototype's -1e-13 in the Armijo test

// ---- threading ------------------------------------------------------------------------------
template <class F>
inline void parallel_ranges(int nchunks, int nthreads, F&& fn) {
  if (nthreads <= 1 || nchunks <= 1) {
    fn(0, nchunks);
    return;
  }
  const int nt = std::min(nthreads, nchunks);
  const int chunk = (nchunks + nt - 1) / nt;
  std::vector<std::thread> pool;
  pool.reserve(nt - 1);
  for (int t = 1; t < nt; ++t) {
    const int lo = t * chunk, hi = std::min(nchunks, lo + chunk);
    if (lo >= hi) break;
    pool.emplace_back([&fn, lo, hi] { fn(lo, hi); });
  }
  fn(0, std::min(nchunks, chunk));
  for (auto& th : pool) th.join();
}

// Persistent worker pool: the fit calls a handful of small parallel regions per Newton step,
// so per-region thread creation would cost more than the regions themselves.
class Pool {
 public:
  explicit Pool(int nthreads) : n_(std::max(1, nthreads)) {
    for (int i = 1; i < n_; ++i) workers_.emplace_back([this, i] { loop(i); });
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      ++gen_;
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
  }
  Pool(const Pool&) = delete;
  Pool& operator=(const Pool&) = delete;

  int size() const { return n_; }

  // fn(lo, hi) over nchunks contiguous chunks, split across the workers
  void run(int nchunks, const std::function<void(int, int)>& fn) {
    if (n_ <= 1 || nchunks <= 1) {
      fn(0, nchunks);
      return;
    }
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = &fn;
      nchunks_ = nchunks;
      chunk_ = (nchunks + n_ - 1) / n_;
      pending_ = n_ - 1;
      ++gen_;
    }
    cv_.notify_all();
    fn(0, std::min(nchunks, chunk_));
    std::unique_lock<std::mutex> lk(mu_);
    done_.wait(lk, [this] { return pending_ == 0; });
  }

 private:
  void loop(int id) {
    int seen = 0;
    for (;;) {
      const std::function<void(int, int)>* fn;
      int lo, hi;
      {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [this, seen] { return gen_ != seen; });
        seen = gen_;
        if (stop_) return;
        fn = job_;
        lo = id * chunk_;
        hi = std::min(nchunks_, lo + chunk_);
      }
      if (lo < hi) (*fn)(lo, hi);
      {
        std::lock_guard<std::mutex> lk(mu_);
        --pending_;
      }
      done_.notify_one();
    }
  }

  int n_;
  std::mutex mu_;
  std::condition_variable cv_, done_;
  const std::function<void(int, int)>* job_ = nullptr;
  int nchunks_ = 0, chunk_ = 0, pending_ = 0, gen_ = 0;
  bool stop_ = false;
  std::vector<std::thread> workers_;
};

// ---- normal CDF -----------------------------------------------------------------------------
inline double ndtr(double z) { return 0.5 * std::erfc(-z * 0.70710678118654752440084436210485); }

// ---- dense kernels (row major) --------------------------------------------------------------
#if defined(__AVX2__) || (defined(_MSC_VER) && defined(_M_X64))
inline double dot(const double* __restrict a, const double* __restrict b, int n) {
  __m256d s0 = _mm256_setzero_pd(), s1 = _mm256_setzero_pd();
  __m256d s2 = _mm256_setzero_pd(), s3 = _mm256_setzero_pd();
  int i = 0;
  for (; i + 16 <= n; i += 16) {
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
    s1 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 4), _mm256_loadu_pd(b + i + 4), s1);
    s2 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 8), _mm256_loadu_pd(b + i + 8), s2);
    s3 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i + 12), _mm256_loadu_pd(b + i + 12), s3);
  }
  for (; i + 4 <= n; i += 4)
    s0 = _mm256_fmadd_pd(_mm256_loadu_pd(a + i), _mm256_loadu_pd(b + i), s0);
  const __m256d s = _mm256_add_pd(_mm256_add_pd(s0, s1), _mm256_add_pd(s2, s3));
  const __m128d lo = _mm256_castpd256_pd128(s);
  const __m128d hi = _mm256_extractf128_pd(s, 1);
  const __m128d t = _mm_add_pd(lo, hi);
  double r = _mm_cvtsd_f64(t) + _mm_cvtsd_f64(_mm_unpackhi_pd(t, t));
  for (; i < n; ++i) r += a[i] * b[i];
  return r;
}
#else
inline double dot(const double* __restrict a, const double* __restrict b, int n) {
  double s = 0.0;
  for (int i = 0; i < n; ++i) s += a[i] * b[i];
  return s;
}
#endif

inline void horiz4(__m256d s0, __m256d s1, __m256d s2, __m256d s3, double& r0, double& r1,
                   double& r2, double& r3) {
  const __m128d a0 =
      _mm_add_pd(_mm256_castpd256_pd128(s0), _mm256_extractf128_pd(s0, 1));
  const __m128d a1 =
      _mm_add_pd(_mm256_castpd256_pd128(s1), _mm256_extractf128_pd(s1, 1));
  const __m128d a2 =
      _mm_add_pd(_mm256_castpd256_pd128(s2), _mm256_extractf128_pd(s2, 1));
  const __m128d a3 =
      _mm_add_pd(_mm256_castpd256_pd128(s3), _mm256_extractf128_pd(s3, 1));
  r0 = _mm_cvtsd_f64(_mm_add_sd(a0, _mm_unpackhi_pd(a0, a0)));
  r1 = _mm_cvtsd_f64(_mm_add_sd(a1, _mm_unpackhi_pd(a1, a1)));
  r2 = _mm_cvtsd_f64(_mm_add_sd(a2, _mm_unpackhi_pd(a2, a2)));
  r3 = _mm_cvtsd_f64(_mm_add_sd(a3, _mm_unpackhi_pd(a3, a3)));
}

// Four dot products that share the vector b: out[j] = a_j . b.  Keeps b in registers and
// amortises the horizontal sums; used where four consecutive rows face the same operand.
inline void dot4(const double* __restrict a0, const double* __restrict a1,
                 const double* __restrict a2, const double* __restrict a3,
                 const double* __restrict b, int n, double* __restrict out) {
#if defined(SINK4_SIMD)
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
  double r0, r1, r2, r3;
  horiz4(s0, s1, s2, s3, r0, r1, r2, r3);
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
#else
  for (int j = 0; j < 4; ++j) {
    const double* a = j == 0 ? a0 : (j == 1 ? a1 : (j == 2 ? a2 : a3));
    double s = 0.0;
    for (int i = 0; i < n; ++i) s += a[i] * b[i];
    out[j] = s;
  }
#endif
}

// in-place Cholesky, lower triangle of the row-major n x n matrix
inline bool chol_factor(double* A, int n) {
  for (int i = 0; i < n; ++i) {
    double* __restrict ai = A + i * n;
    for (int j = 0; j <= i; ++j) {
      const double* __restrict aj = A + j * n;
      double s = ai[j] - dot(ai, aj, j);
      if (i == j) {
        if (!(s > 0.0)) return false;
        ai[j] = std::sqrt(s);
      } else {
        ai[j] = s / aj[j];
      }
    }
  }
  return true;
}

// solve L L^T x = b for one right-hand side
inline void chol_solve(const double* L, int n, const double* b, double* x) {
  for (int i = 0; i < n; ++i) {
    const double* li = L + i * n;
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= li[k] * x[k];
    x[i] = s / li[i];
  }
  for (int i = n - 1; i >= 0; --i) {
    double s = x[i];
    for (int k = i + 1; k < n; ++k) s -= L[k * n + i] * x[k];
    x[i] = s / L[i * n + i];
  }
}

// dense LU with partial pivoting (fallback for the edf trace only)
inline bool lu_solve(double* A, int n, const double* b, double* x) {
  int piv[NPHI];
  for (int i = 0; i < n; ++i) piv[i] = i;
  for (int c = 0; c < n; ++c) {
    int p = c;
    double best = std::fabs(A[c * n + c]);
    for (int r = c + 1; r < n; ++r) {
      const double v = std::fabs(A[r * n + c]);
      if (v > best) {
        best = v;
        p = r;
      }
    }
    if (!(best > 0.0)) return false;
    if (p != c) {
      for (int k = 0; k < n; ++k) std::swap(A[c * n + k], A[p * n + k]);
      std::swap(piv[c], piv[p]);
    }
    const double inv = 1.0 / A[c * n + c];
    for (int r = c + 1; r < n; ++r) {
      const double f = A[r * n + c] * inv;
      A[r * n + c] = f;
      for (int k = c + 1; k < n; ++k) A[r * n + k] -= f * A[c * n + k];
    }
  }
  for (int i = 0; i < n; ++i) x[i] = b[piv[i]];
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < i; ++k) x[i] -= A[i * n + k] * x[k];
  for (int i = n - 1; i >= 0; --i) {
    for (int k = i + 1; k < n; ++k) x[i] -= A[i * n + k] * x[k];
    x[i] /= A[i * n + i];
  }
  return true;
}

// ---- grid -----------------------------------------------------------------------------------
struct Grid {
  double z[M], u[M], ut[MP], w[M + 1], m[M];
  std::uint16_t lut[16384];

  Grid() {
    const double step = (ZMAX - (-ZMAX)) / (M - 1);
    for (int i = 0; i < M; ++i) z[i] = -ZMAX + i * step;
    z[M - 1] = ZMAX;
    for (int i = 0; i < M; ++i) u[i] = ndtr(z[i]);
    ut[0] = 0.0;
    for (int i = 0; i < M; ++i) ut[i + 1] = u[i];
    ut[M + 1] = 1.0;
    for (int i = 0; i <= M; ++i) w[i] = ut[i + 1] - ut[i];
    double mt[MP];
    for (int i = 0; i < MP; ++i) mt[i] = 0.0;
    for (int i = 0; i <= M; ++i) {
      mt[i] += w[i] / 2;
      mt[i + 1] += w[i] / 2;
    }
    for (int i = 0; i < M; ++i) m[i] = mt[i + 1];
    m[0] += mt[0];
    m[M - 1] += mt[M + 1];
    for (int k = 0; k < 16384; ++k) {
      const double x = (k + 0.5) / 16384.0;
      int i = 0;
      while (i < M && ut[i + 1] <= x) ++i;
      lut[k] = static_cast<std::uint16_t>(i);
    }
  }

  // interval index i (0..M) of the padded nodes and position s in [0,1] (np.searchsorted right)
  inline void locate(double x, int& i, double& s) const {
    if (x < 0.0) x = 0.0;
    if (x > 1.0) x = 1.0;
    int k = static_cast<int>(x * 16384.0);
    if (k > 16383) k = 16383;
    i = lut[k];
    while (i < M && ut[i + 1] <= x) ++i;
    while (i > 0 && ut[i] > x) --i;
    s = (x - ut[i]) / w[i];
  }

  // linear binning in quarters: node indices and integer weights summing to 4
  inline void quarters(double x, int idx[2], int wt[2]) const {
    int i;
    double s;
    locate(x, i, s);
    const int j = static_cast<int>(std::nearbyint(4.0 * s));
    int i0 = i - 1, i1 = i;
    if (i0 < 0) i0 = 0;
    if (i0 > M - 1) i0 = M - 1;
    if (i1 < 0) i1 = 0;
    if (i1 > M - 1) i1 = M - 1;
    idx[0] = i0;
    idx[1] = i1;
    wt[0] = 4 - j;
    wt[1] = j;
  }
};

// ---- basis ----------------------------------------------------------------------------------
struct Basis {
  Grid g;
  double B[NBUMP][M];
  double rho[KE];
  double T[KE][NBUMP];
  double E[KE][M];
  double EE[NEE][M];
  double atoms[NATOM][MM];
  bool ok = true;

  Basis() { build(); }

 private:
  static void jacobi_eigh(int n, double* A, double* d, double* V) {
    for (int i = 0; i < n; ++i)
      for (int j = 0; j < n; ++j) V[i * n + j] = (i == j) ? 1.0 : 0.0;
    for (int sweep = 0; sweep < 100; ++sweep) {
      double off = 0.0, tr = 0.0;
      for (int p = 0; p < n; ++p) {
        tr += A[p * n + p] * A[p * n + p];
        for (int q = p + 1; q < n; ++q) off += A[p * n + q] * A[p * n + q];
      }
      if (off <= 1e-32 * tr || off == 0.0) break;
      for (int p = 0; p < n - 1; ++p) {
        for (int q = p + 1; q < n; ++q) {
          const double apq = A[p * n + q];
          if (apq == 0.0) continue;
          const double app = A[p * n + p], aqq = A[q * n + q];
          const double theta = (aqq - app) / (2.0 * apq);
          const double t =
              (theta >= 0.0 ? 1.0 : -1.0) / (std::fabs(theta) + std::sqrt(theta * theta + 1.0));
          const double c = 1.0 / std::sqrt(t * t + 1.0);
          const double s = t * c;
          for (int k = 0; k < n; ++k) {
            const double akp = A[k * n + p], akq = A[k * n + q];
            A[k * n + p] = c * akp - s * akq;
            A[k * n + q] = s * akp + c * akq;
          }
          for (int k = 0; k < n; ++k) {
            const double apk = A[p * n + k], aqk = A[q * n + k];
            A[p * n + k] = c * apk - s * aqk;
            A[q * n + k] = s * apk + c * aqk;
          }
          A[p * n + p] = app - t * apq;
          A[q * n + q] = aqq + t * apq;
          A[p * n + q] = 0.0;
          A[q * n + p] = 0.0;
          for (int k = 0; k < n; ++k) {
            const double vkp = V[k * n + p], vkq = V[k * n + q];
            V[k * n + p] = c * vkp - s * vkq;
            V[k * n + q] = s * vkp + c * vkq;
          }
        }
      }
    }
    for (int i = 0; i < n; ++i) d[i] = A[i * n + i];
    for (int i = 0; i < n - 1; ++i) {
      int b = i;
      for (int j = i + 1; j < n; ++j)
        if (d[j] < d[b]) b = j;
      if (b != i) {
        std::swap(d[i], d[b]);
        for (int k = 0; k < n; ++k) std::swap(V[k * n + i], V[k * n + b]);
      }
    }
  }

  void build() {
    const double bump[5] = {1.0, 4.0, 6.0, 4.0, 1.0};
    std::memset(B, 0, sizeof(B));
    for (int k = 0; k < NBUMP; ++k) {
      const int c = -1 + 2 * k;
      for (int o = -2; o <= 2; ++o) {
        const int a = c + o;
        if (a >= 0 && a < M) B[k][a] = bump[o + 2] / 8.0;
      }
    }
    double G0[NBUMP * NBUMP], Om[NBUMP * NBUMP], L[NBUMP * NBUMP];
    for (int k = 0; k < NBUMP * NBUMP; ++k) G0[k] = Om[k] = 0.0;
    for (int k = 0; k < NBUMP; ++k)
      for (int l = 0; l < NBUMP; ++l) {
        double s = 0.0;
        for (int a = 0; a < M; ++a) s += B[k][a] * g.m[a] * B[l][a];
        G0[k * NBUMP + l] = s;
      }
    const double dz = g.z[1] - g.z[0];
    double dB[NBUMP][M];
    for (int k = 0; k < NBUMP; ++k)
      for (int a = 0; a < M - 1; ++a) dB[k][a] = (B[k][a + 1] - B[k][a]) / dz;
    for (int k = 0; k < NBUMP; ++k)
      for (int l = 0; l < NBUMP; ++l) {
        double s = 0.0;
        for (int a = 0; a < M - 1; ++a) s += dB[k][a] * ((g.m[a] + g.m[a + 1]) / 2) * dB[l][a];
        Om[k * NBUMP + l] = s;
      }
    std::memcpy(L, G0, sizeof(G0));
    if (!chol_factor(L, NBUMP)) {
      ok = false;
      return;
    }
    // C = L^{-1} Om L^{-T}
    double X[NBUMP * NBUMP], Y[NBUMP * NBUMP], C[NBUMP * NBUMP];
    for (int col = 0; col < NBUMP; ++col)
      for (int i = 0; i < NBUMP; ++i) {
        double s = Om[i * NBUMP + col];
        for (int k = 0; k < i; ++k) s -= L[i * NBUMP + k] * X[k * NBUMP + col];
        X[i * NBUMP + col] = s / L[i * NBUMP + i];
      }
    for (int row = 0; row < NBUMP; ++row)
      for (int i = 0; i < NBUMP; ++i) {
        double s = X[row * NBUMP + i];
        for (int k = 0; k < i; ++k) s -= L[i * NBUMP + k] * Y[k * NBUMP + row];
        Y[i * NBUMP + row] = s / L[i * NBUMP + i];
      }
    for (int i = 0; i < NBUMP; ++i)
      for (int j = 0; j < NBUMP; ++j)
        C[i * NBUMP + j] = 0.5 * (Y[j * NBUMP + i] + Y[i * NBUMP + j]);
    double lam[NBUMP], V[NBUMP * NBUMP];
    jacobi_eigh(NBUMP, C, lam, V);
    for (int i = 0; i < KE; ++i) rho[i] = lam[i + 1];
    double Tt[NBUMP * KE];  // Tt[k][i] = T[i][k]
    for (int i = 0; i < KE; ++i) {
      double x[NBUMP];
      for (int k = 0; k < NBUMP; ++k) x[k] = V[k * NBUMP + (i + 1)];
      for (int k = NBUMP - 1; k >= 0; --k) {
        double s = x[k];
        for (int l = k + 1; l < NBUMP; ++l) s -= L[l * NBUMP + k] * x[l];
        x[k] = s / L[k * NBUMP + k];
      }
      for (int k = 0; k < NBUMP; ++k) Tt[k * KE + i] = x[k];
    }
    for (int i = 0; i < KE; ++i)
      for (int k = 0; k < NBUMP; ++k) T[i][k] = Tt[k * KE + i];
    for (int i = 0; i < KE; ++i)
      for (int a = 0; a < M; ++a) {
        double s = 0.0;
        for (int k = 0; k < NBUMP; ++k) s += T[i][k] * B[k][a];
        E[i][a] = s;
      }
    for (int i = 0; i < KE; ++i)
      for (int k = 0; k < KE; ++k)
        for (int a = 0; a < M; ++a) EE[i * KE + k][a] = E[i][a] * E[k][a];
    build_atoms();
  }

  static double clayton(double a, double b) {
    return std::log(3.0) - 3.0 * std::log(a * b) -
           2.5 * std::log(1.0 / (a * a) + 1.0 / (b * b) - 1.0);
  }
  static double gumbel(double a, double b) {
    const double x = -std::log(a), y = -std::log(b);
    const double t = x * x + y * y;
    const double r = std::sqrt(t);
    return -r + x + y + std::log(x * y) - std::log(t) + std::log1p(1.0 / r);
  }

  void build_atoms() {
    const double lo = ndtr(-CLIP_ATOM), hi = ndtr(CLIP_ATOM);
    double xc[M];
    for (int a = 0; a < M; ++a) xc[a] = std::min(std::max(g.u[a], lo), hi);
    double x[MM];
    for (int k = 0; k < NATOM; ++k) {
      const int fkind = k / 4;   // 0 clayton, 1 gumbel
      const int corner = k % 4;  // (U,V) (1-U,1-V) (U,1-V) (1-U,V)
      for (int a = 0; a < M; ++a) {
        const double ua = (corner == 1 || corner == 3) ? 1.0 - xc[a] : xc[a];
        for (int b = 0; b < M; ++b) {
          const bool flip = (corner == 1 || corner == 2);
          const double vb = flip ? 1.0 - xc[b] : xc[b];
          x[a * M + b] = (fkind == 0) ? clayton(ua, vb) : gumbel(ua, vb);
        }
      }
      double mu = 0.0;
      for (int a = 0; a < M; ++a) {
        double s = 0.0;
        for (int b = 0; b < M; ++b) s += x[a * M + b] * g.m[b];
        mu += g.m[a] * s;
      }
      double var = 0.0;
      for (int a = 0; a < M; ++a) {
        double s = 0.0;
        for (int b = 0; b < M; ++b) {
          const double d = x[a * M + b] - mu;
          s += d * d * g.m[b];
        }
        var += g.m[a] * s;
      }
      const double sd = std::sqrt(var);
      for (int i = 0; i < MM; ++i) atoms[k][i] = (x[i] - mu) / sd;
    }
  }
};

inline std::shared_ptr<const Basis> default_basis() {
  static std::shared_ptr<const Basis> b = std::make_shared<Basis>();
  return b;
}

// ---- fit ------------------------------------------------------------------------------------
struct FitResult {
  double theta[KE][KE];
  double gamma[NATOM];
  double P[MM];
  double alpha[M], beta[M];
  double objective = 0.0;
  double grad_inf = 0.0;
  double edf = 0.0;
  double mean_loglik = 0.0;
  int iterations = 0;
  int sweeps = 0;
  int n = 0;
  double lam = 3.0, q = 4.0;
};

// S = E^T theta E + sum_k gamma_k F_k
inline void compute_S(const Basis& bs, const double* phi, double* TE, double* S) {
  for (int i = 0; i < KE; ++i) {
    const double* __restrict ti = phi + i * KE;
    double* __restrict o = TE + i * M;
    for (int b = 0; b < M; ++b) o[b] = 0.0;
    for (int j = 0; j < KE; ++j) {
      const double c = ti[j];
      const double* __restrict ej = bs.E[j];
      for (int b = 0; b < M; ++b) o[b] += c * ej[b];
    }
  }
  for (int a = 0; a < M; ++a) {
    double* __restrict sa = S + a * M;
    for (int b = 0; b < M; ++b) sa[b] = 0.0;
    for (int i = 0; i < KE; ++i) {
      const double c = bs.E[i][a];
      const double* __restrict t = TE + i * M;
      for (int b = 0; b < M; ++b) sa[b] += c * t[b];
    }
  }
  const double* ga = phi + KE * KE;
  for (int k = 0; k < NATOM; ++k) {
    const double c = ga[k];
    if (c == 0.0) continue;
    const double* __restrict at = bs.atoms[k];
    for (int i = 0; i < MM; ++i) S[i] += c * at[i];
  }
}

struct SinkWork {
  double K[MM], Pw[MM], A[MM], L[MM];
  double c[M], rs[M], gc[M], da[M], db[M], Kb[M];
};

// Sinkhorn-Newton scaling of exp(S) to the margins m (prototype sink4.sinkhorn).
// Returns the exponent shift; P/a/b are outputs, iters the number of sweeps taken.
inline double sinkhorn_solve(const Grid& g, const double* __restrict S, const double* b_in,
                             SinkWork& wk, double* __restrict P, double* __restrict a,
                             double* __restrict b, int& iters) {
  const double* __restrict m = g.m;
  double* __restrict K = wk.K;
  double* __restrict c = wk.c;
  double* __restrict rs = wk.rs;
  double* __restrict gc = wk.gc;
  double* __restrict db = wk.db;
  double* __restrict da = wk.da;
  double* __restrict Kb = wk.Kb;

  double shift = S[0];
  for (int i = 1; i < MM; ++i)
    if (S[i] > shift) shift = S[i];
  for (int i = 0; i < MM; ++i) K[i] = std::exp(S[i] - shift);
  std::memcpy(b, b_in, sizeof(double) * M);
  for (int i = 0; i < M; ++i) a[i] = m[i] / dot(K + i * M, b, M);
  int it = 0;
  for (it = 1; it <= SINK_MAXIT; ++it) {
    for (int j = 0; j < M; ++j) {
      double s = 0.0;
      for (int i = 0; i < M; ++i) s += K[i * M + j] * a[i];
      b[j] = m[j] / s;
    }
    for (int i = 0; i < M; ++i) a[i] = m[i] / dot(K + i * M, b, M);
    for (int i = 0; i < M; ++i) {
      const double av = a[i];
      const double* __restrict ki = K + i * M;
      double* __restrict pi = P + i * M;
      for (int j = 0; j < M; ++j) pi[j] = av * ki[j] * b[j];
    }
    for (int j = 0; j < M; ++j) c[j] = 0.0;
    for (int i = 0; i < M; ++i) {
      const double* __restrict pi = P + i * M;
      for (int j = 0; j < M; ++j) c[j] += pi[j];
    }
    bool finite = true;
    for (int j = 0; j < M; ++j)
      if (!std::isfinite(c[j])) finite = false;
    for (int j = 0; j < M; ++j) gc[j] = m[j] - c[j];
    if (!finite) break;
    double err = 0.0;
    for (int j = 0; j < M; ++j) err = std::max(err, std::fabs(gc[j] / m[j]));
    if (err <= SINK_TOL) break;
    for (int i = 0; i < M; ++i) {
      const double* __restrict pi = P + i * M;
      double s = 0.0;
      for (int j = 0; j < M; ++j) s += pi[j];
      rs[i] = s;
    }
    // A = diag(c) - P^T (P / r) + outer(c, c) / sum(c)
    double* __restrict A = wk.A;
    double sumc = 0.0;
    for (int j = 0; j < M; ++j) sumc += c[j];
    for (int i = 0; i < MM; ++i) A[i] = 0.0;
    for (int i = 0; i < M; ++i) {
      const double* __restrict pi = P + i * M;
      double* __restrict pwi = wk.Pw + i * M;
      const double ir = 1.0 / rs[i];
      for (int j = 0; j < M; ++j) pwi[j] = pi[j] * ir;
      for (int aa = 0; aa < M; ++aa) {
        const double cv = pi[aa];
        double* __restrict Ar = A + aa * M;
        for (int j = 0; j < M; ++j) Ar[j] += cv * pwi[j];
      }
    }
    for (int i = 0; i < M; ++i) {
      double* __restrict Ar = A + i * M;
      for (int j = 0; j < M; ++j) Ar[j] = c[i] * c[j] / sumc - Ar[j];
      Ar[i] += c[i];
    }
    std::memcpy(wk.L, A, sizeof(double) * MM);
    if (!chol_factor(wk.L, M)) {
      if (std::getenv("SINK4_TRACE")) std::fprintf(stderr, "   [chol fail at sweep %d]\n", it);
      continue;
    }
    chol_solve(wk.L, M, gc, db);
    for (int i = 0; i < M; ++i) da[i] = -dot(P + i * M, db, M) / rs[i];
    double f0 = 0.0;
    for (int i = 0; i < MM; ++i) f0 += P[i];
    for (int i = 0; i < M; ++i) f0 -= m[i] * (std::log(a[i]) + std::log(b[i]));
    double t = 1.0;
    while (t > 1e-3) {
      double a2[M], b2[M];
      for (int i = 0; i < M; ++i) {
        a2[i] = a[i] * std::exp(t * da[i]);
        b2[i] = b[i] * std::exp(t * db[i]);
      }
      for (int i = 0; i < M; ++i) Kb[i] = dot(K + i * M, b2, M);  // K b2
      double f2 = 0.0;
      for (int i = 0; i < M; ++i) f2 += a2[i] * Kb[i];
      for (int i = 0; i < M; ++i) f2 -= m[i] * (std::log(a2[i]) + std::log(b2[i]));
      if (std::isfinite(f2) && f2 <= f0) {
        std::memcpy(a, a2, sizeof(double) * M);
        std::memcpy(b, b2, sizeof(double) * M);
        break;
      }
      t /= 2.0;
      if (t <= 1e-3 && std::getenv("SINK4_TRACE"))
        std::fprintf(stderr, "   [ls fail at sweep %d]\n", it);
    }
  }
  iters = it;
  return shift;
}

// binned counts (units of 1/16) of the pseudo-observations
inline void binned_counts(const Grid& g, const double* u, const double* v, int npts, int64_t* N) {
  std::memset(N, 0, sizeof(int64_t) * MM);
  for (int i = 0; i < npts; ++i) {
    int ia[2], ib[2], wa[2], wb[2];
    g.quarters(u[i], ia, wa);
    g.quarters(v[i], ib, wb);
    N[ia[0] * M + ib[0]] += static_cast<int64_t>(wa[0]) * wb[0];
    N[ia[0] * M + ib[1]] += static_cast<int64_t>(wa[0]) * wb[1];
    N[ia[1] * M + ib[0]] += static_cast<int64_t>(wa[1]) * wb[0];
    N[ia[1] * M + ib[1]] += static_cast<int64_t>(wa[1]) * wb[1];
  }
}

}  // namespace sink4
