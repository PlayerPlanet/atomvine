// Python bindings for the sink4 C++ library.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>

#include <limits>

#include "core.hpp"
#include "fit_impl.hpp"
#include "model.hpp"

namespace py = pybind11;
using namespace sink4;

namespace {

using arr1 = py::array_t<double, py::array::c_style | py::array::forcecast>;

constexpr double CAND[6][2] = {{3.0, 4.0}, {3.0, 3.0}, {1.0, 3.0},
                               {3.0, 2.0}, {1.0, 2.0}, {0.3, 2.0}};

template <class F>
void run_indexed(int64_t n, int threads, F&& f) {
  if (threads <= 1 || n < 4096) {
    f(int64_t(0), n);
    return;
  }
  const int nb = static_cast<int>(std::min<int64_t>(8LL * threads, n));
  parallel_ranges(nb, threads, [&](int c0, int c1) {
    for (int c = c0; c < c1; ++c) f(n * c / nb, n * (c + 1) / nb);
  });
}

std::shared_ptr<ModelData> fit_impl(const arr1& u, const arr1& v, double lam, double q,
                                    bool atoms, int threads) {
  auto bs = default_basis();
  const int64_t n = u.size();
  std::vector<int64_t> N(MM);
  {
    py::gil_scoped_release rel;
    binned_counts(bs->g, u.data(), v.data(), static_cast<int>(n), N.data());
  }
  FitResult r;
  {
    py::gil_scoped_release rel;
    Fitter f(bs, lam, q, atoms, threads);
    r = f.run(N.data());
  }
  return make_model(r, bs);
}

std::shared_ptr<ModelData> fit_auto_impl(const arr1& u, const arr1& v, int threads) {
  auto bs = default_basis();
  std::vector<int64_t> N(MM);
  binned_counts(bs->g, u.data(), v.data(), static_cast<int>(u.size()), N.data());
  FitResult best;
  double best_aic = -std::numeric_limits<double>::infinity();
  {
    py::gil_scoped_release rel;
    FitResult res[6];
    parallel_ranges(6, threads, [&](int lo, int hi) {
      for (int c = lo; c < hi; ++c) {
        Fitter f(bs, CAND[c][0], CAND[c][1], true);
        res[c] = f.run(N.data());
      }
    });
    for (int c = 0; c < 6; ++c) {
      const double aic = res[c].n * res[c].mean_loglik - 2.0 * res[c].edf;
      if (aic > best_aic) {
        best_aic = aic;
        best = res[c];
      }
    }
  }
  return make_model(best, bs);
}

std::shared_ptr<ModelData> from_params_impl(const arr1& theta, const arr1& gamma) {
  if (theta.size() != KE * KE) throw std::runtime_error("theta must have 144 entries");
  if (gamma.size() != NATOM) throw std::runtime_error("gamma must have 8 entries");
  auto bs = default_basis();
  const Grid& g = bs->g;
  double phi[NPHI];
  for (int i = 0; i < KE * KE; ++i) phi[i] = theta.data()[i];
  for (int k = 0; k < NATOM; ++k) phi[KE * KE + k] = gamma.data()[k];
  double TE[KE * M], S[MM], P[MM], a[M], b[M];
  compute_S(*bs, phi, TE, S);
  double ones[M];
  for (int i = 0; i < M; ++i) ones[i] = 1.0;
  SinkWork wk;
  int iters = 0;
  double shift = 0.0;
  {
    py::gil_scoped_release rel;
    shift = sinkhorn_solve(g, S, ones, wk, P, a, b, iters);
  }
  (void)shift;
  FitResult r;
  for (int i = 0; i < KE; ++i)
    for (int j = 0; j < KE; ++j) r.theta[i][j] = phi[i * KE + j];
  for (int k = 0; k < NATOM; ++k) r.gamma[k] = phi[KE * KE + k];
  std::memcpy(r.P, P, sizeof(P));
  std::memcpy(r.alpha, a, sizeof(a));
  std::memcpy(r.beta, b, sizeof(b));
  r.objective = std::numeric_limits<double>::quiet_NaN();
  r.grad_inf = std::numeric_limits<double>::quiet_NaN();
  r.edf = std::numeric_limits<double>::quiet_NaN();
  r.mean_loglik = std::numeric_limits<double>::quiet_NaN();
  r.iterations = 0;
  r.sweeps = iters;
  r.n = 0;
  r.lam = std::numeric_limits<double>::quiet_NaN();
  r.q = std::numeric_limits<double>::quiet_NaN();
  auto md = make_model(r, bs);
  md->loglik = std::numeric_limits<double>::quiet_NaN();
  md->aic = std::numeric_limits<double>::quiet_NaN();
  md->has_fit = false;
  return md;
}

py::array_t<double> vec(const double* p, int n) {
  py::array_t<double> a(n);
  std::memcpy(a.mutable_data(), p, sizeof(double) * n);
  return a;
}

py::array_t<double> mat(const double* p, int r, int c) {
  py::array_t<double> a({r, c});
  std::memcpy(a.mutable_data(), p, sizeof(double) * r * c);
  return a;
}

struct EvalFns {
  const Copula* cop;
  const Grid* g;

  void pdf(int64_t lo, int64_t hi, const double* u, const double* v, double* out) const {
    for (int64_t i = lo; i < hi; ++i) out[i] = cop->pdf1(u[i], v[i], *g);
  }
  void logpdf(int64_t lo, int64_t hi, const double* u, const double* v, double* out) const {
    for (int64_t i = lo; i < hi; ++i) out[i] = std::log(cop->pdf1(u[i], v[i], *g));
  }
  void hfunc1(int64_t lo, int64_t hi, const double* u, const double* v, double* out) const {
    for (int64_t i = lo; i < hi; ++i) out[i] = cop->h1(0, u[i], v[i], *g);
  }
  void hfunc2(int64_t lo, int64_t hi, const double* u, const double* v, double* out) const {
    for (int64_t i = lo; i < hi; ++i) out[i] = cop->h1(1, v[i], u[i], *g);
  }
  void hinv1(int64_t lo, int64_t hi, const double* u, const double* v, double* out) const {
    for (int64_t i = lo; i < hi; ++i) out[i] = cop->hinv1(0, u[i], v[i], *g);
  }
  void hinv2(int64_t lo, int64_t hi, const double* u, const double* v, double* out) const {
    for (int64_t i = lo; i < hi; ++i) out[i] = cop->hinv1(1, v[i], u[i], *g);
  }
};

py::array_t<double> eval_impl(const ModelData& md, const arr1& a, const arr1& b, int threads,
                              int kind) {
  const int64_t n = a.size();
  py::array_t<double> out(n);
  if (n == 0) return out;
  EvalFns f{&md.cop, &md.basis->g};
  const double* pa = a.data();
  const double* pb = b.data();
  double* po = out.mutable_data();
  py::gil_scoped_release rel;
  run_indexed(n, threads, [&](int64_t lo, int64_t hi) {
    switch (kind) {
      case 0: f.pdf(lo, hi, pa, pb, po); break;
      case 1: f.logpdf(lo, hi, pa, pb, po); break;
      case 2: f.hfunc1(lo, hi, pa, pb, po); break;
      case 3: f.hfunc2(lo, hi, pa, pb, po); break;
      case 4: f.hinv1(lo, hi, pa, pb, po); break;
      default: f.hinv2(lo, hi, pa, pb, po); break;
    }
  });
  return out;
}

}  // namespace

PYBIND11_MODULE(sink4_cpp, mod) {
  mod.doc() = "grid minimum-information pair copula (sink4), FP64 C++17";

  py::class_<ModelData, std::shared_ptr<ModelData>>(mod, "Model")
      .def_property_readonly("theta", [](const ModelData& d) { return mat(&d.r.theta[0][0], KE, KE); })
      .def_property_readonly("gamma", [](const ModelData& d) { return vec(d.r.gamma, NATOM); })
      .def_property_readonly("alpha", [](const ModelData& d) { return vec(d.r.alpha, M); })
      .def_property_readonly("beta", [](const ModelData& d) { return vec(d.r.beta, M); })
      .def_property_readonly("lam", [](const ModelData& d) { return d.r.lam; })
      .def_property_readonly("q", [](const ModelData& d) { return d.r.q; })
      .def_property_readonly("loglik", [](const ModelData& d) { return d.loglik; })
      .def_property_readonly("aic", [](const ModelData& d) { return d.aic; })
      .def_property_readonly("newton_iters", [](const ModelData& d) { return d.r.iterations; })
      .def_property_readonly("sinkhorn_sweeps", [](const ModelData& d) { return d.r.sweeps; })
      .def_property_readonly("edf", [](const ModelData& d) { return d.r.edf; })
      .def_property_readonly("objective", [](const ModelData& d) { return d.r.objective; })
      .def_property_readonly("grad_inf", [](const ModelData& d) { return d.r.grad_inf; })
      .def("pdf",
           [](const ModelData& d, const arr1& u, const arr1& v, int threads) {
             return eval_impl(d, u, v, threads, 0);
           },
           py::arg("u"), py::arg("v"), py::arg("threads") = 1)
      .def("logpdf",
           [](const ModelData& d, const arr1& u, const arr1& v, int threads) {
             return eval_impl(d, u, v, threads, 1);
           },
           py::arg("u"), py::arg("v"), py::arg("threads") = 1)
      .def("hfunc1",
           [](const ModelData& d, const arr1& u, const arr1& v, int threads) {
             return eval_impl(d, u, v, threads, 2);
           },
           py::arg("u"), py::arg("v"), py::arg("threads") = 1)
      .def("hfunc2",
           [](const ModelData& d, const arr1& u, const arr1& v, int threads) {
             return eval_impl(d, u, v, threads, 3);
           },
           py::arg("u"), py::arg("v"), py::arg("threads") = 1)
      .def("hinv1",
           [](const ModelData& d, const arr1& u, const arr1& q, int threads) {
             return eval_impl(d, u, q, threads, 4);
           },
           py::arg("u"), py::arg("q"), py::arg("threads") = 1)
      .def("hinv2",
           [](const ModelData& d, const arr1& q, const arr1& v, int threads) {
             return eval_impl(d, q, v, threads, 5);
           },
           py::arg("q"), py::arg("v"), py::arg("threads") = 1);

  mod.def("fit", &fit_impl, py::arg("u"), py::arg("v"), py::arg("lam") = 3.0, py::arg("q") = 4.0,
          py::arg("atoms") = true, py::arg("threads") = 1);
  mod.def("fit_auto", &fit_auto_impl, py::arg("u"), py::arg("v"), py::arg("threads") = 1);
  mod.def("from_params", &from_params_impl, py::arg("theta"), py::arg("gamma"));
}
