// pybind11 bindings for sink4.
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "sink4.hpp"

namespace py = pybind11;
using namespace sink4;

namespace {

// copy a 1-D float64 array to a vector
std::vector<double> to_vec1d(const py::array_t<double, py::array::c_style | py::array::forcecast>& a,
                             size_t expected, const char* name) {
    auto buf = a.request();
    if (buf.ndim != 1 || (size_t)buf.shape[0] != expected)
        throw std::runtime_error(std::string(name) + " must be 1-D of length " +
                                 std::to_string(expected));
    const double* p = static_cast<const double*>(buf.ptr);
    return std::vector<double>(p, p + expected);
}

void check_same_len(const py::buffer_info& a, const py::buffer_info& b, const char* n1,
                    const char* n2, size_t& n) {
    if (a.ndim != 1 || b.ndim != 1) throw std::runtime_error("inputs must be 1-D");
    if (a.shape[0] != b.shape[0])
        throw std::runtime_error(std::string(n1) + " and " + n2 + " must have equal length");
    n = (size_t)a.shape[0];
}

struct ModelWrap {
    Model m;
};

template <typename F>
py::array_t<double> run_eval(const py::array_t<double, py::array::c_style | py::array::forcecast>& a,
                             const py::array_t<double, py::array::c_style | py::array::forcecast>& b,
                             int threads, F fn, const char* n1, const char* n2) {
    auto ba = a.request();
    auto bb = b.request();
    size_t n;
    check_same_len(ba, bb, n1, n2, n);
    const double* pa = static_cast<const double*>(ba.ptr);
    const double* pb = static_cast<const double*>(bb.ptr);
    py::array_t<double> out(n);
    double* po = out.mutable_data();
    if (threads <= 1) {
        fn(pa, pb, n, po);
    } else {
        int nt = std::min(threads, (int)n);
        if (nt <= 1) {
            fn(pa, pb, n, po);
        } else {
            std::vector<std::thread> pool;
            size_t chunk = (n + nt - 1) / nt;
            for (int t = 0; t < nt; ++t) {
                size_t lo = (size_t)t * chunk;
                size_t hi = std::min(lo + chunk, n);
                if (lo >= hi) break;
                pool.emplace_back([&, lo, hi]() { fn(pa + lo, pb + lo, hi - lo, po + lo); });
            }
            for (auto& th : pool) th.join();
        }
    }
    return out;
}

}  // namespace

PYBIND11_MODULE(sink4_cpp, m) {
    m.doc() = "sink4 grid minimum-information pair copula (C++17)";

    py::class_<ModelWrap>(m, "Model")
        .def("pdf",
             [](ModelWrap& w,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& u,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& v,
                int threads) {
                 return run_eval(u, v, threads,
                                 [&](const double* a, const double* b, size_t n, double* o) {
                                     pdf_kernel(w.m, a, b, n, o);
                                 },
                                 "u", "v");
             },
             py::arg("u"), py::arg("v"), py::arg("threads") = 1)
        .def("logpdf",
             [](ModelWrap& w,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& u,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& v,
                int threads) {
                 return run_eval(u, v, threads,
                                 [&](const double* a, const double* b, size_t n, double* o) {
                                     pdf_kernel(w.m, a, b, n, o);
                                     for (size_t i = 0; i < n; ++i) o[i] = std::log(o[i]);
                                 },
                                 "u", "v");
             },
             py::arg("u"), py::arg("v"), py::arg("threads") = 1)
        .def("hfunc1",
             [](ModelWrap& w,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& u,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& v,
                int threads) {
                 return run_eval(u, v, threads,
                                 [&](const double* a, const double* b, size_t n, double* o) {
                                     hfunc1_kernel(w.m, a, b, n, o);
                                 },
                                 "u", "v");
             },
             py::arg("u"), py::arg("v"), py::arg("threads") = 1)
        .def("hfunc2",
             [](ModelWrap& w,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& u,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& v,
                int threads) {
                 return run_eval(u, v, threads,
                                 [&](const double* a, const double* b, size_t n, double* o) {
                                     hfunc2_kernel(w.m, a, b, n, o);
                                 },
                                 "u", "v");
             },
             py::arg("u"), py::arg("v"), py::arg("threads") = 1)
        .def("hinv1",
             [](ModelWrap& w,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& u,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& q,
                int threads) {
                 return run_eval(u, q, threads,
                                 [&](const double* a, const double* b, size_t n, double* o) {
                                     hinv_kernel(w.m, 0, a, b, n, o);
                                 },
                                 "u", "q");
             },
             py::arg("u"), py::arg("q"), py::arg("threads") = 1)
        .def("hinv2",
             [](ModelWrap& w,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& q,
                const py::array_t<double, py::array::c_style | py::array::forcecast>& v,
                int threads) {
                 return run_eval(q, v, threads,
                                 [&](const double* a, const double* b, size_t n, double* o) {
                                     hinv_kernel(w.m, 1, b, a, n, o);
                                 },
                                 "q", "v");
             },
             py::arg("q"), py::arg("v"), py::arg("threads") = 1)
        .def_property_readonly("theta", [](const ModelWrap& w) {
            py::array_t<double> out({Ke, Ke});
            double* p = out.mutable_data();
            for (int i = 0; i < Ke2; ++i) p[i] = w.m.theta[i];
            return out;
        })
        .def_property_readonly("gamma", [](const ModelWrap& w) {
            py::array_t<double> out(NAT);
            double* p = out.mutable_data();
            for (int i = 0; i < NAT; ++i) p[i] = w.m.gamma[i];
            return out;
        })
        .def_property_readonly("alpha", [](const ModelWrap& w) {
            py::array_t<double> out(M);
            double* p = out.mutable_data();
            for (int i = 0; i < M; ++i) p[i] = w.m.alpha[i];
            return out;
        })
        .def_property_readonly("beta", [](const ModelWrap& w) {
            py::array_t<double> out(M);
            double* p = out.mutable_data();
            for (int i = 0; i < M; ++i) p[i] = w.m.beta[i];
            return out;
        })
        .def_property_readonly("lam", [](const ModelWrap& w) { return w.m.lam; })
        .def_property_readonly("q", [](const ModelWrap& w) { return w.m.q; })
        .def_property_readonly("loglik", [](const ModelWrap& w) { return w.m.loglik; })
        .def_property_readonly("aic", [](const ModelWrap& w) { return w.m.aic; })
        .def_property_readonly("newton_iters",
                               [](const ModelWrap& w) { return w.m.newton_iters; })
        .def_property_readonly("margin_error",
                               [](const ModelWrap& w) { return w.m.margin_error(); });

    m.def("fit",
          [](const py::array_t<double, py::array::c_style | py::array::forcecast>& u,
             const py::array_t<double, py::array::c_style | py::array::forcecast>& v, double lam,
             double q, bool atoms, int threads) {
              auto bu = u.request();
              auto bv = v.request();
              size_t n;
              check_same_len(bu, bv, "u", "v", n);
              ModelWrap w;
              w.m = fit_impl(static_cast<const double*>(bu.ptr),
                             static_cast<const double*>(bv.ptr), n, lam, q, atoms, threads);
              return w;
          },
          py::arg("u"), py::arg("v"), py::arg("lam") = 3.0, py::arg("q") = 4.0,
          py::arg("atoms") = true, py::arg("threads") = 1);

    m.def("fit_auto",
          [](const py::array_t<double, py::array::c_style | py::array::forcecast>& u,
             const py::array_t<double, py::array::c_style | py::array::forcecast>& v,
             int threads) {
              auto bu = u.request();
              auto bv = v.request();
              size_t n;
              check_same_len(bu, bv, "u", "v", n);
              ModelWrap w;
              w.m = fit_auto_impl(static_cast<const double*>(bu.ptr),
                                  static_cast<const double*>(bv.ptr), n, threads);
              return w;
          },
          py::arg("u"), py::arg("v"), py::arg("threads") = 1);

    m.def("_hessian",
          [](const py::array_t<double, py::array::c_style | py::array::forcecast>& P,
             bool schur) {
              auto bp = P.request();
              if (bp.ndim != 2 || bp.shape[0] != M || bp.shape[1] != M)
                  throw std::runtime_error("P must be (61, 61)");
              const Basis& bs = get_basis();
              double H[NPARAM * NPARAM];
              hessian(bs, static_cast<const double*>(bp.ptr), H, schur);
              py::array_t<double> out({NPARAM, NPARAM});
              double* po = out.mutable_data();
              for (int i = 0; i < NPARAM * NPARAM; ++i) po[i] = H[i];
              return out;
          },
          py::arg("P"), py::arg("schur") = true);

    m.def("_mm_eig",
          [](const py::array_t<double, py::array::c_style | py::array::forcecast>& P) {
              auto bp = P.request();
              if (bp.ndim != 2 || bp.shape[0] != M || bp.shape[1] != M)
                  throw std::runtime_error("P must be (61, 61)");
              const Basis& bs = get_basis();
              const double* p = static_cast<const double*>(bp.ptr);
              const double* m = bs.g.m;
              double c[M];
              for (int b = 0; b < M; ++b) { double s=0; for (int a=0;a<M;++a) s+=p[a*M+b]; c[b]=s; }
              double Mm[NMARG*NMARG];
              for (int a = 0; a < M; ++a) {
                  for (int ap=0; ap<M; ++ap) Mm[a*NMARG+ap] = (a==ap?m[a]:0.0);
                  for (int b=0; b<M; ++b) Mm[a*NMARG+M+b] = p[a*M+b];
              }
              for (int b = 0; b < M; ++b) {
                  for (int a=0;a<M;++a) Mm[(M+b)*NMARG+a] = p[a*M+b];
                  for (int bp=0; bp<M; ++bp) Mm[(M+b)*NMARG+M+bp] = (b==bp?c[b]:0.0);
              }
              double eval[NMARG], V[NMARG*NMARG];
              jacobi_eigh(Mm, NMARG, eval, V);
              py::array_t<double> out(NMARG);
              double* po = out.mutable_data();
              for (int i=0;i<NMARG;++i) po[i]=eval[i];
              return out;
          },
          py::arg("P"));

    m.def("_schur",
          [](const py::array_t<double, py::array::c_style | py::array::forcecast>& P) {
              auto bp = P.request();
              if (bp.ndim != 2 || bp.shape[0] != M || bp.shape[1] != M)
                  throw std::runtime_error("P must be (61, 61)");
              const Basis& bs = get_basis();
              double Hraw[NPARAM * NPARAM];
              hessian(bs, static_cast<const double*>(bp.ptr), Hraw, false);
              double Hschur[NPARAM * NPARAM];
              hessian(bs, static_cast<const double*>(bp.ptr), Hschur, true);
              py::array_t<double> out({NPARAM, NPARAM});
              double* po = out.mutable_data();
              for (int i = 0; i < NPARAM * NPARAM; ++i) po[i] = Hraw[i] - Hschur[i];
              return out;
          },
          py::arg("P"));

    m.def("from_params",
          [](const py::array_t<double, py::array::c_style | py::array::forcecast>& theta,
             const py::array_t<double, py::array::c_style | py::array::forcecast>& gamma) {
              auto bt = theta.request();
              auto bg = gamma.request();
              if (bt.ndim != 2 || bt.shape[0] != Ke || bt.shape[1] != Ke)
                  throw std::runtime_error("theta must be (12, 12)");
              if (bg.ndim != 1 || (size_t)bg.shape[0] != NAT)
                  throw std::runtime_error("gamma must be length 8");
              ModelWrap w;
              w.m = from_params_impl(static_cast<const double*>(bt.ptr),
                                     static_cast<const double*>(bg.ptr));
              return w;
          },
          py::arg("theta"), py::arg("gamma"));
}
