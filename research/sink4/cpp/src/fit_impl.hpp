// Sinkhorn-Newton fit; included at the end of core.hpp.
namespace sink4 {

struct Scratch {
  double S[MM], P[MM], TE[KE * M];
  SinkWork sw;
  double a[M], b[M];
  double Y[NEE * M];
  double H[NPHI * NPHI];
  double PF[NATOM * MM];
  double PE[M * KE], EP[KE * M], C[NPHI * NMM];
  double Mm[NMM * NMM], ZT[NPHI * NMM];
  double Lc[NPHI * NPHI], Linv[NPHI * NPHI];
  double gr[NPHI];
};

class Fitter {
 public:
  Fitter(std::shared_ptr<const Basis> bs, double lam, double q, bool atoms, int threads = 1)
      : bs_(std::move(bs)), lam_(lam), q_(q), atoms_(atoms), pool_(pool_for(threads)) {
    w_ = scratch();
  }
  ~Fitter() = default;
  Fitter(const Fitter&) = delete;
  Fitter& operator=(const Fitter&) = delete;

  // N: M x M binned counts in units of 1/16
  FitResult run(const int64_t* N);

 private:
  std::shared_ptr<const Basis> bs_;
  double lam_, q_;
  bool atoms_;
  Pool* pool_;
  Scratch* w_;

  static Scratch* scratch() {
    static thread_local std::unique_ptr<Scratch> s(new Scratch);  // no value initialisation
    return s.get();
  }
  // A single Newton step has only two wide parallel regions (the Htt block and the Schur
  // product); beyond four threads the synchronisation costs more than they save.  fit_auto
  // parallelises the six candidates instead, which scales to any thread count.
  static Pool* pool_for(int nthreads) {
    static thread_local std::unique_ptr<Pool> p;
    const int n = std::min(std::max(1, nthreads), 4);
    if (!p || p->size() != n) p.reset(new Pool(n));
    return p.get();
  }
  double lin_[NPHI], r_[NPHI];
  double phi_[NPHI];
  double bstate_[M];
  int sweeps_ = 0;

  double model(const double* phi, const double* b_in);
  void gradient(const double* P, const double* phi, double* g);
  void hessian(const double* P, double* H);
};

inline double Fitter::model(const double* phi, const double* b_in) {
  const Grid& g = bs_->g;
  const double* m = g.m;
  compute_S(*bs_, phi, w_->TE, w_->S);
  int iters = 0;
  const double shift = sinkhorn_solve(g, w_->S, b_in, w_->sw, w_->P, w_->a, w_->b, iters);
  sweeps_ += iters;
  double obj = 0.0;
  for (int i = 0; i < NPHI; ++i) obj += lin_[i] * phi[i];
  for (int i = 0; i < M; ++i) obj += m[i] * (std::log(w_->a[i]) + std::log(w_->b[i]));
  obj -= shift;
  for (int i = 0; i < NPHI; ++i) obj -= r_[i] * phi[i] * phi[i];
  return obj;
}

inline void Fitter::gradient(const double* P, const double* phi, double* g) {
  const Basis& bs = *bs_;
  double* __restrict TE = w_->TE;
  for (int i = 0; i < KE * M; ++i) TE[i] = 0.0;
  for (int a = 0; a < M; ++a) {
    const double* __restrict pa = P + a * M;
    for (int i = 0; i < KE; ++i) {
      const double c = bs.E[i][a];
      double* __restrict t = TE + i * M;
      for (int b = 0; b < M; ++b) t[b] += c * pa[b];
    }
  }
  double gt[KE * KE], ga[NATOM];
  for (int i = 0; i < KE; ++i)
    for (int j = 0; j < KE; j += 4)
      dot4(bs.E[j], bs.E[j + 1], bs.E[j + 2], bs.E[j + 3], TE + i * M, M, gt + i * KE + j);
  for (int k = 0; k < NATOM; k += 4)
    dot4(bs.atoms[k], bs.atoms[k + 1], bs.atoms[k + 2], bs.atoms[k + 3], P, MM, ga + k);
  for (int i = 0; i < KE * KE; ++i) g[i] = lin_[i] - gt[i] - 2.0 * r_[i] * phi[i];
  for (int k = 0; k < NATOM; ++k) {
    const int i = KE * KE + k;
    g[i] = lin_[i] - ga[k] - 2.0 * r_[i] * phi[i];
  }
}

inline void Fitter::hessian(const double* P, double* H) {
  const Basis& bs = *bs_;
  double* __restrict Y = w_->Y;
  // Y = EE P  (144 x 61)
  for (int i = 0; i < NEE * M; ++i) Y[i] = 0.0;
  for (int a = 0; a < M; ++a) {
    const double* __restrict pa = P + a * M;
    for (int r = 0; r < NEE; ++r) {
      const double c = bs.EE[r][a];
      double* __restrict y = Y + r * M;
      for (int b = 0; b < M; ++b) y[b] += c * pa[b];
    }
  }
  // Htt[(i,j)][(k,l)] = X[(i,k)][(j,l)] = Y[(i,k)] . EE[(j,l)], upper triangle only
  const int nrow_chunks = KE * KE;
  auto htt_rows = [&](int c0, int c1) {
    for (int c = c0; c < c1; ++c) {
      const int i = c / KE, k = c % KE;
      const double* __restrict y = Y + (i * KE + k) * M;
      for (int j = 0; j < KE; ++j) {
        const int r1 = i * KE + j;
        const double* __restrict ee = bs.EE[j * KE];
        const int l0 = std::max(0, r1 - k * KE);
        int l = l0;
        for (; l + 4 <= KE; l += 4) {
          double s[4];
          dot4(ee + l * M, ee + (l + 1) * M, ee + (l + 2) * M, ee + (l + 3) * M, y, M, s);
          const int r2 = k * KE + l;
          for (int q = 0; q < 4; ++q) {
            H[r1 * NPHI + r2 + q] = s[q];
            H[(r2 + q) * NPHI + r1] = s[q];
          }
        }
        for (; l < KE; ++l) {
          const double s = dot(y, ee + l * M, M);
          H[r1 * NPHI + k * KE + l] = s;
          H[(k * KE + l) * NPHI + r1] = s;
        }
      }
    }
  };
  pool_->run(nrow_chunks, htt_rows);
  // Hta (144 x 8) and Haa (8 x 8)
  double* __restrict PF = w_->PF;
  for (int k = 0; k < NATOM; ++k) {
    const double* __restrict at = bs.atoms[k];
    double* __restrict pf = PF + k * MM;
    for (int i = 0; i < MM; ++i) pf[i] = P[i] * at[i];
  }
  for (int k = 0; k < NATOM; ++k) {
    const double* __restrict pf = PF + k * MM;
    for (int i = 0; i < KE * M; ++i) w_->TE[i] = 0.0;
    for (int a = 0; a < M; ++a) {
      const double* __restrict pfa = pf + a * M;
      for (int i = 0; i < KE; ++i) {
        const double c = bs.E[i][a];
        double* __restrict t = w_->TE + i * M;
        for (int b = 0; b < M; ++b) t[b] += c * pfa[b];
      }
    }
    for (int i = 0; i < KE; ++i)
      for (int j = 0; j < KE; ++j) {
        const double s = dot(w_->TE + i * M, bs.E[j], M);
        H[(i * KE + j) * NPHI + NEE + k] = s;
        H[(NEE + k) * NPHI + (i * KE + j)] = s;
      }
  }
  for (int k = 0; k < NATOM; ++k)
    for (int l = k; l < NATOM; ++l) {
      const double s = dot(PF + k * MM, bs.atoms[l], MM);
      H[(NEE + k) * NPHI + NEE + l] = s;
      H[(NEE + l) * NPHI + NEE + k] = s;
    }
  // Schur complement of the margin potentials
  double* __restrict PE = w_->PE;
  double* __restrict EP = w_->EP;
  for (int a = 0; a < M; ++a)
    for (int i = 0; i < KE; i += 4)
      dot4(bs.E[i], bs.E[i + 1], bs.E[i + 2], bs.E[i + 3], P + a * M, M, PE + a * KE + i);
  for (int i = 0; i < KE * M; ++i) EP[i] = 0.0;
  for (int a = 0; a < M; ++a) {
    const double* __restrict pa = P + a * M;
    for (int i = 0; i < KE; ++i) {
      const double c = bs.E[i][a];
      double* __restrict t = EP + i * M;
      for (int b = 0; b < M; ++b) t[b] += c * pa[b];
    }
  }
  double* __restrict C = w_->C;
  for (int i = 0; i < KE; ++i)
    for (int j = 0; j < KE; ++j) {
      double* __restrict crow = C + (i * KE + j) * NMM;
      for (int a = 0; a < M; ++a) {
        crow[a] = bs.E[i][a] * PE[a * KE + j];
        crow[M + a] = EP[i * M + a] * bs.E[j][a];
      }
    }
  for (int k = 0; k < NATOM; ++k) {
    double* __restrict crow = C + (NEE + k) * NMM;
    const double* __restrict pf = PF + k * MM;
    for (int a = 0; a < M; ++a) {
      double sr = 0.0, sc = 0.0;
      for (int b = 0; b < M; ++b) {
        sr += pf[a * M + b];
        sc += pf[b * M + a];
      }
      crow[a] = sr;
      crow[M + a] = sc;
    }
  }
  // margins of the current P (the prototype uses P.sum(axis=1) / P.sum(axis=0))
  double* __restrict Mm = w_->Mm;
  for (int i = 0; i < NMM * NMM; ++i) Mm[i] = 0.0;
  for (int i = 0; i < M; ++i) {
    double* __restrict mi = Mm + i * NMM;
    double* __restrict mj = Mm + (M + i) * NMM;
    double rsum = 0.0, csum = 0.0;
    for (int j = 0; j < M; ++j) {
      mi[M + j] = P[i * M + j];
      mj[j] = P[j * M + i];
      rsum += P[i * M + j];
      csum += P[j * M + i];
    }
    mi[i] = rsum;
    mj[M + i] = csum;
  }
  // Mm is PSD with the exact null vector [1; -1]; the gauge is fixed by a rank-one shift.
  {
    double scale = 0.0;
    for (int i = 0; i < NMM; ++i) scale += Mm[i * NMM + i];
    const double al = scale / NMM / NMM;
    for (int i = 0; i < NMM; ++i)
      for (int j = 0; j < NMM; ++j)
        Mm[i * NMM + j] += al * ((i < M) == (j < M) ? 1.0 : -1.0);
  }
  if (chol_factor(Mm, NMM)) {
    // ZT = (L^{-1} C^T)^T (152 x 122), W = ZT ZT^T subtracted from H
    double* __restrict ZT = w_->ZT;
    for (int i = 0; i < NMM; ++i) {
      const double* __restrict li = Mm + i * NMM;
      const double inv = 1.0 / li[i];
      int f = 0;
      for (; f + 4 <= NPHI; f += 4) {
        double s[4];
        dot4(ZT + f * NMM, ZT + (f + 1) * NMM, ZT + (f + 2) * NMM, ZT + (f + 3) * NMM, li, i,
             s);
        for (int q = 0; q < 4; ++q) ZT[(f + q) * NMM + i] = (C[(f + q) * NMM + i] - s[q]) * inv;
      }
      for (; f < NPHI; ++f)
        ZT[f * NMM + i] = (C[f * NMM + i] - dot(li, ZT + f * NMM, i)) * inv;
    }
    // W = ZT ZT^T, upper triangle, four rows at a time against the shared row g
    auto w_rows = [&](int g0, int g1) {
    for (int g = g0; g < g1; ++g) {
      const double* __restrict zg = ZT + g * NMM;
      H[g * NPHI + g] -= dot(zg, zg, NMM);
      int f = g + 1;
      for (; f + 4 <= NPHI; f += 4) {
        double s[4];
        dot4(ZT + f * NMM, ZT + (f + 1) * NMM, ZT + (f + 2) * NMM, ZT + (f + 3) * NMM, zg, NMM,
             s);
        for (int q = 0; q < 4; ++q) {
          H[(f + q) * NPHI + g] -= s[q];
          H[g * NPHI + (f + q)] -= s[q];
        }
      }
      for (; f < NPHI; ++f) {
        const double s = dot(ZT + f * NMM, zg, NMM);
        H[f * NPHI + g] -= s;
        H[g * NPHI + f] -= s;
      }
    }
    };
    pool_->run(NPHI, w_rows);
  }
  // (H + H^T) / 2
  for (int f = 0; f < NPHI; ++f)
    for (int g = f + 1; g < NPHI; ++g) {
      const double s = 0.5 * (H[f * NPHI + g] + H[g * NPHI + f]);
      H[f * NPHI + g] = s;
      H[g * NPHI + f] = s;
    }
}

inline FitResult Fitter::run(const int64_t* N) {
  const Basis& bs = *bs_;
  const Grid& g = bs.g;
  const double* m = g.m;
  double total = 0.0;
  for (int i = 0; i < MM; ++i) total += static_cast<double>(N[i]);
  const int n = static_cast<int>(std::llround(total / 16.0));
  double nu[MM];
  for (int i = 0; i < MM; ++i) nu[i] = N[i] / total;
  for (int i = 0; i < KE; ++i)
    for (int j = 0; j < KE; ++j)
      r_[i * KE + j] = PEN_EPS + (lam_ / n) * std::pow(bs.rho[i] + bs.rho[j], q_);
  const double rg = atoms_ ? (PEN_EPS + lam_ / n) : 1e12;
  for (int k = 0; k < NATOM; ++k) r_[KE * KE + k] = rg;
  // data part of the gradient
  double* __restrict TE = w_->TE;
  for (int i = 0; i < KE * M; ++i) TE[i] = 0.0;
  for (int a = 0; a < M; ++a) {
    const double* __restrict na = nu + a * M;
    for (int i = 0; i < KE; ++i) {
      const double c = bs.E[i][a];
      double* __restrict t = TE + i * M;
      for (int b = 0; b < M; ++b) t[b] += c * na[b];
    }
  }
  for (int i = 0; i < KE; ++i)
    for (int j = 0; j < KE; ++j) lin_[i * KE + j] = dot(TE + i * M, bs.E[j], M);
  for (int k = 0; k < NATOM; ++k) lin_[KE * KE + k] = dot(bs.atoms[k], nu, MM);

  std::memset(phi_, 0, sizeof(phi_));
  for (int i = 0; i < M; ++i) bstate_[i] = 1.0;
  sweeps_ = 0;
  double obj = model(phi_, bstate_);
  std::memcpy(bstate_, w_->b, sizeof(double) * M);
  int its = 0;
  double* __restrict gr = w_->gr;
  double* __restrict S = w_->S;
  double* __restrict A = w_->H;
  for (int iter = 0; iter < FIT_MAXIT; ++iter) {
    gradient(w_->P, phi_, gr);
    double gmax = 0.0;
    for (int i = 0; i < NPHI; ++i) gmax = std::max(gmax, std::fabs(gr[i]));
    if (gmax < GRAD_TOL) break;
    ++its;
    hessian(w_->P, w_->H);
    for (int i = 0; i < NPHI; ++i) w_->H[i * NPHI + i] += 2.0 * r_[i];
    double step[NPHI], diagA[NPHI];
    for (int i = 0; i < NPHI; ++i) diagA[i] = A[i * NPHI + i];
    bool solved = chol_factor(A, NPHI);
    if (solved) {
      chol_solve(A, NPHI, gr, step);
      if (!(dot(gr, step, NPHI) > 0.0)) solved = false;
    }
    if (!solved) {
      for (int i = 0; i < NPHI; ++i) step[i] = gr[i] / std::max(diagA[i], 1e-8);
    }
    const double gs = dot(gr, step, NPHI);
    // trust region on the log density
    for (int i = 0; i < KE * M; ++i) TE[i] = 0.0;
    for (int i = 0; i < KE; ++i) {
      const double* __restrict ti = step + i * KE;
      double* __restrict o = TE + i * M;
      for (int j = 0; j < KE; ++j) {
        const double c = ti[j];
        const double* __restrict ej = bs.E[j];
        for (int b = 0; b < M; ++b) o[b] += c * ej[b];
      }
    }
    for (int a = 0; a < M; ++a)
      for (int b = 0; b < M; ++b) {
        double s = 0.0;
        for (int i = 0; i < KE; ++i) s += bs.E[i][a] * TE[i * M + b];
        S[a * M + b] = s;
      }
    for (int k = 0; k < NATOM; ++k) {
      const double c = step[KE * KE + k];
      if (c == 0.0) continue;
      const double* __restrict at = bs.atoms[k];
      for (int i = 0; i < MM; ++i) S[i] += c * at[i];
    }
    double mx = 0.0;
    for (int i = 0; i < MM; ++i) mx = std::max(mx, std::fabs(S[i]));
    double t = std::min(1.0, TRUST_LOG / std::max(mx, 1e-300));
    bool ok = false;
    double tstep[NPHI];
    for (int ls = 0; ls < 30; ++ls) {
      for (int i = 0; i < NPHI; ++i) tstep[i] = phi_[i] + t * step[i];
      const double obj2 = model(tstep, bstate_);
      if (std::isfinite(obj2) && obj2 >= obj + 1e-4 * t * gs - ARM_EPS) {
        ok = true;
        std::memcpy(phi_, tstep, sizeof(double) * NPHI);
        std::memcpy(bstate_, w_->b, sizeof(double) * M);
        obj = obj2;
        break;
      }
      t /= 2.0;
    }
    if (!ok) break;
  }
  gradient(w_->P, phi_, gr);
  double gmax = 0.0;
  for (int i = 0; i < NPHI; ++i) gmax = std::max(gmax, std::fabs(gr[i]));
  hessian(w_->P, w_->H);
  for (int i = 0; i < NPHI; ++i) A[i * NPHI + i] += 2.0 * r_[i];
  double edf = 0.0;
  {
    // trace(A^{-1} H) = NPHI - 2 sum_i r_i (A^{-1})_ii, and (A^{-1})_ii = sum_k Linv[k][i]^2
    double* __restrict Lc = w_->Lc;
    double* __restrict Linv = w_->Linv;
    std::memcpy(Lc, A, sizeof(double) * NPHI * NPHI);
    bool pd = chol_factor(Lc, NPHI);
    if (!pd) {
      double mx = 0.0;
      for (int i = 0; i < NPHI; ++i) mx = std::max(mx, std::fabs(A[i * NPHI + i]));
      std::memcpy(Lc, A, sizeof(double) * NPHI * NPHI);
      for (int i = 0; i < NPHI; ++i) Lc[i * NPHI + i] += 1e-10 * mx;
      pd = chol_factor(Lc, NPHI);
    }
    if (pd) {
      for (int i = 0; i < NPHI; ++i) {
        double* out = Linv + i * NPHI;
        const double* li = Lc + i * NPHI;
        for (int j = 0; j < i; ++j) out[j] = 0.0;
        for (int k = 0; k < i; ++k) {
          const double c = li[k];
          const double* lk = Linv + k * NPHI;
          for (int j = 0; j <= k; ++j) out[j] += c * lk[j];
        }
        const double inv = 1.0 / li[i];
        for (int j = 0; j < i; ++j) out[j] = -out[j] * inv;
        out[i] = inv;
      }
      edf = static_cast<double>(NPHI);
      for (int i = 0; i < NPHI; ++i) {
        double d = 0.0;
        for (int k = i; k < NPHI; ++k) d += Linv[k * NPHI + i] * Linv[k * NPHI + i];
        edf -= 2.0 * r_[i] * d;
      }
    }
  }
  FitResult res;
  for (int i = 0; i < KE; ++i)
    for (int j = 0; j < KE; ++j) res.theta[i][j] = phi_[i * KE + j];
  for (int k = 0; k < NATOM; ++k) res.gamma[k] = phi_[KE * KE + k];
  std::memcpy(res.P, w_->P, sizeof(double) * MM);
  std::memcpy(res.alpha, w_->a, sizeof(double) * M);
  std::memcpy(res.beta, w_->b, sizeof(double) * M);
  res.objective = obj;
  res.grad_inf = gmax;
  res.edf = edf;
  res.iterations = its;
  res.sweeps = sweeps_;
  res.n = n;
  res.lam = lam_;
  res.q = q_;
  double mean_ll = obj;
  for (int i = 0; i < NPHI; ++i) mean_ll += r_[i] * phi_[i] * phi_[i];
  for (int i = 0; i < M; ++i) mean_ll -= 2.0 * m[i] * std::log(m[i]);
  res.mean_loglik = mean_ll;
  return res;
}

}  // namespace sink4
