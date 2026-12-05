// nanobind bindings for the atomvine C++ core. The public Python API lives in atomvine/*.py.
#include <atomvine/kernels.hpp>
#include <atomvine/pair.hpp>
#include <atomvine/vine.hpp>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include <cmath>
#include <stdexcept>

namespace nb = nanobind;
using namespace atomvine;

using CArray2 = nb::ndarray<const double, nb::ndim<2>, nb::c_contig, nb::device::cpu>;
using CArray1 = nb::ndarray<const double, nb::ndim<1>, nb::c_contig, nb::device::cpu>;

namespace {

nb::ndarray<nb::numpy, double, nb::ndim<1>> to_numpy(std::vector<double>&& v) {
    auto* data = new std::vector<double>(std::move(v));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<double>*>(p); });
    return nb::ndarray<nb::numpy, double, nb::ndim<1>>(data->data(), {data->size()}, owner);
}

void check_unit(const double* x, std::size_t n) {
    for (std::size_t i = 0; i < n; ++i)
        if (!(x[i] >= 0.0 && x[i] <= 1.0)) throw std::invalid_argument("data must lie in [0, 1]");
}

template <class F>
nb::ndarray<nb::numpy, double, nb::ndim<1>> map_pairs(const CArray2& u, F f) {
    if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
    const std::size_t n = u.shape(0);
    const double* p = u.data();
    check_unit(p, 2 * n);
    std::vector<double> out(n);
    {
        nb::gil_scoped_release release;
        for (std::size_t i = 0; i < n; ++i) out[i] = f(p[2 * i], p[2 * i + 1]);
    }
    return to_numpy(std::move(out));
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "atomvine C++ core";
    m.def("kernel_name", [] { return std::string(kernels().name); }, "Name of the active SIMD kernels.");
    m.def("set_kernels", [](const std::string& name) { return set_kernels(name.c_str()); },
          "Select 'generic' or 'avx2' kernels; returns False if unavailable.");

    nb::class_<FitOptions>(m, "FitOptions")
        .def(nb::init<>())
        .def_rw("max_iter", &FitOptions::max_iter)
        .def_rw("grad_tol", &FitOptions::grad_tol)
        .def_rw("penalty", &FitOptions::penalty)
        .def_rw("penalty_power", &FitOptions::penalty_power)
        .def_rw("atom_weight", &FitOptions::atom_weight);

    nb::class_<PairCopula>(m, "PairCopula")
        .def(nb::init<std::vector<double>, double>(), nb::arg("parameters"), nb::arg("log_normalizer"))
        .def_static(
            "fit",
            [](const CArray2& u, const FitOptions& opts) {
                if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
                const std::size_t n = u.shape(0);
                check_unit(u.data(), 2 * n);
                std::vector<double> a(n), b(n);
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = u.data()[2 * i];
                    b[i] = u.data()[2 * i + 1];
                }
                nb::gil_scoped_release release;
                return PairCopula::fit(a.data(), b.data(), n, nullptr, nullptr, opts);
            },
            nb::arg("u"), nb::arg("options") = FitOptions{})
        .def("logpdf", [](const PairCopula& c, const CArray2& u) {
            return map_pairs(u, [&](double a, double b) { return c.logpdf(a, b); });
        })
        .def("hfunc1", [](const PairCopula& c, const CArray2& u) {
            c.prepare();
            return map_pairs(u, [&](double a, double b) { return c.hfunc1(a, b); });
        })
        .def("hfunc2", [](const PairCopula& c, const CArray2& u) {
            c.prepare();
            return map_pairs(u, [&](double a, double b) { return c.hfunc2(a, b); });
        })
        .def("hinv1", [](const PairCopula& c, const CArray2& u) {
            c.prepare();
            return map_pairs(u, [&](double a, double p) { return c.hinv1(a, p); });
        })
        .def("hinv2", [](const PairCopula& c, const CArray2& u) {
            c.prepare();
            return map_pairs(u, [&](double p, double b) { return c.hinv2(p, b); });
        })
        .def("cdf", [](const PairCopula& c, const CArray2& u) {
            c.prepare();
            return map_pairs(u, [&](double a, double b) { return c.cdf(a, b); });
        })
        .def_prop_ro("parameters", [](const PairCopula& c) { return c.parameters(); })
        .def_prop_ro("log_normalizer", &PairCopula::log_normalizer)
        .def_prop_ro("mean_loglik", &PairCopula::mean_loglik)
        .def_prop_ro("iterations", &PairCopula::iterations)
        .def_prop_ro("npars", &PairCopula::npars)
        .def_prop_ro("edf", &PairCopula::edf)
        .def_prop_ro("is_independence", &PairCopula::is_independence)
        .def("density_grid", [](const PairCopula& c) {
            std::vector<double> g = c.density_grid();
            return to_numpy(std::move(g));
        });

    nb::class_<VineControls>(m, "VineControls")
        .def(nb::init<>())
        .def_rw("trunc_lvl", &VineControls::trunc_lvl)
        .def_rw("num_threads", &VineControls::num_threads)
        .def_rw("indep_criterion", &VineControls::indep_criterion)
        .def_rw("fit", &VineControls::fit);

    nb::class_<VineEdge>(m, "VineEdge")
        .def(nb::init<>())
        .def_rw("a", &VineEdge::a)
        .def_rw("b", &VineEdge::b)
        .def_rw("s", &VineEdge::s)
        .def_rw("var_a", &VineEdge::var_a)
        .def_rw("var_b", &VineEdge::var_b)
        .def_rw("conditioning", &VineEdge::conditioning)
        .def_rw("pair_copula", &VineEdge::pc);

    nb::class_<Vinecop>(m, "Vinecop")
        .def(nb::init<int, std::vector<std::vector<VineEdge>>, int>(), nb::arg("dim"), nb::arg("trees"),
             nb::arg("trunc_lvl") = -1)
        .def_static(
            "select",
            [](const CArray2& u, const VineControls& ctl) {
                const std::size_t n = u.shape(0);
                const int d = static_cast<int>(u.shape(1));
                check_unit(u.data(), n * d);
                nb::gil_scoped_release release;
                return Vinecop::select(u.data(), n, d, ctl);
            },
            nb::arg("u"), nb::arg("controls") = VineControls{})
        .def(
            "logpdf",
            [](const Vinecop& v, const CArray2& u, int num_threads) {
                if (static_cast<int>(u.shape(1)) != v.dim()) throw std::invalid_argument("wrong number of columns");
                check_unit(u.data(), u.shape(0) * u.shape(1));
                std::vector<double> out;
                {
                    nb::gil_scoped_release release;
                    out = v.logpdf(u.data(), u.shape(0), num_threads);
                }
                return to_numpy(std::move(out));
            },
            nb::arg("u"), nb::arg("num_threads") = 0)
        .def_prop_ro("dim", &Vinecop::dim)
        .def_prop_ro("trunc_lvl", &Vinecop::trunc_lvl)
        .def_prop_ro("trees", &Vinecop::trees)
        .def_prop_ro("train_loglik", &Vinecop::train_loglik)
        .def_prop_ro("candidate_fits", &Vinecop::candidate_fits)
        .def_prop_ro("newton_iterations", &Vinecop::newton_iterations)
        .def_prop_ro("npars", &Vinecop::npars);
}
