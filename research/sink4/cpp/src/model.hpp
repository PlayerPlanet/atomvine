// Bilinear grid copula tables and evaluation (prototype grid.GridCopula).
#pragma once

#include "core.hpp"

namespace sink4 {

struct Copula {
  double Dt[2][MPM];
  double cum[2][MPM];

  void build(const double* P, const Grid& g) {
    const double* m = g.m;
    double D[MM];
    for (int a = 0; a < M; ++a)
      for (int b = 0; b < M; ++b) D[a * M + b] = P[a * M + b] / (m[a] * m[b]);
    for (int i = 0; i < MP; ++i) {
      const int ii = std::min(std::max(i - 1, 0), M - 1);
      for (int j = 0; j < MP; ++j) {
        const int jj = std::min(std::max(j - 1, 0), M - 1);
        Dt[0][i * MP + j] = D[ii * M + jj];
        Dt[1][i * MP + j] = D[jj * M + ii];
      }
    }
    for (int k = 0; k < 2; ++k) {
      const double* d = Dt[k];
      for (int i = 0; i < MP; ++i) {
        double* cc = cum[k] + i * MP;
        const double* dd = d + i * MP;
        cc[0] = 0.0;
        for (int j = 0; j < MP - 1; ++j) cc[j + 1] = cc[j] + g.w[j] * (dd[j] + dd[j + 1]) / 2;
      }
    }
  }

  inline double pdf1(double u, double v, const Grid& g) const {
    int i, j;
    double s, t;
    g.locate(u, i, s);
    g.locate(v, j, t);
    const double* d = Dt[0] + i * MP + j;
    return (1 - s) * ((1 - t) * d[0] + t * d[1]) +
           s * ((1 - t) * d[MP] + t * d[MP + 1]);
  }

  inline double h1(int k, double x, double y, const Grid& g) const {
    int i, j;
    double s, t;
    g.locate(x, i, s);
    g.locate(y, j, t);
    const double* d = Dt[k];
    const double* cm = cum[k];
    const double c0 = (1 - s) * cm[i * MP + j] + s * cm[(i + 1) * MP + j];
    const double d0 = (1 - s) * d[i * MP + j] + s * d[(i + 1) * MP + j];
    const double d1 = (1 - s) * d[i * MP + j + 1] + s * d[(i + 1) * MP + j + 1];
    return c0 + g.w[j] * (d0 * t + (d1 - d0) * t * t / 2);
  }

  inline double hinv1(int k, double x, double q, const Grid& g) const {
    int i;
    double s;
    g.locate(x, i, s);
    if (q < 0.0) q = 0.0;
    if (q > 1.0) q = 1.0;
    const double* d = Dt[k];
    const double* cm = cum[k];
    const double* c0 = cm + i * MP;
    const double* c1 = cm + (i + 1) * MP;
    // Last index with the interpolated cumulative row <= q: binary search on the monotone row.
    int lo = 0, hi = MP;
    while (hi - lo > 1) {
      const int mid = (lo + hi) >> 1;
      const double r = (1 - s) * c0[mid] + s * c1[mid];
      if (r <= q)
        lo = mid;
      else
        hi = mid;
    }
    int j = lo;
    if (j > M) j = M;
    const double rowj = (1 - s) * c0[j] + s * c1[j];
    const double d0 = (1 - s) * d[i * MP + j] + s * d[(i + 1) * MP + j];
    const double d1 = (1 - s) * d[i * MP + j + 1] + s * d[(i + 1) * MP + j + 1];
    const double rhs = std::max(q - rowj, 0.0) / g.w[j];
    const double disc = std::sqrt(std::max(d0 * d0 + 2.0 * (d1 - d0) * rhs, 0.0));
    const double den = d0 + disc;
    double t = (den > 0.0) ? 2.0 * rhs / den : 0.0;
    t = std::min(std::max(t, 0.0), 1.0);
    return g.ut[j] + g.w[j] * t;
  }
};

struct ModelData {
  FitResult r;
  Copula cop;
  std::shared_ptr<const Basis> basis;
  double loglik = 0.0;
  double aic = 0.0;
  bool has_fit = true;
};

inline std::shared_ptr<ModelData> make_model(const FitResult& r,
                                             std::shared_ptr<const Basis> bs) {
  auto md = std::make_shared<ModelData>();
  md->r = r;
  md->basis = bs;
  md->cop.build(r.P, bs->g);
  md->loglik = r.n * r.mean_loglik;
  md->aic = md->loglik - 2.0 * r.edf;
  return md;
}

}  // namespace sink4
