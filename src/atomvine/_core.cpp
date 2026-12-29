// nanobind bindings for the atomvine C++ core. The public Python API lives in atomvine/*.py.
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <atomvine/atomshs.hpp>
#include <atomvine/kernels.hpp>
#include <atomvine/pair.hpp>
#include <atomvine/sink4.hpp>
#include <atomvine/vine.hpp>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <tuple>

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

nb::ndarray<nb::numpy, double, nb::ndim<2>> to_numpy2(std::vector<double>&& v, std::size_t rows,
                                                      std::size_t cols) {
    auto* data = new std::vector<double>(std::move(v));
    nb::capsule owner(data, [](void* p) noexcept { delete static_cast<std::vector<double>*>(p); });
    return nb::ndarray<nb::numpy, double, nb::ndim<2>>(data->data(), {rows, cols}, owner);
}

using Arr1 = nb::ndarray<nb::numpy, double, nb::ndim<1>>;
using Arr2 = nb::ndarray<nb::numpy, double, nb::ndim<2>>;

// Build a copula's h-tables on all threads (a single build is split over grid rows).
void prepare_parallel(const PairCopula& c, int dir_mask) {
    const PairCopula* p = &c;
    nb::gil_scoped_release release;
    PairCopula::prepare_many(&p, 1, 0, dir_mask);
}

void check_unit(const double* x, std::size_t n) {
    bool bad = false;
    for (std::size_t i = 0; i < n; ++i) bad |= !(x[i] >= 0.0 && x[i] <= 1.0);
    if (bad) throw std::invalid_argument("data must lie in [0, 1]");
}

// f(u, v) for every row, on up to num_threads threads (blocks of 4096 rows, so small inputs stay
// on the calling thread). f must be safe to call concurrently.
template <class F>
nb::ndarray<nb::numpy, double, nb::ndim<1>> map_pairs(const CArray2& u, F f, int num_threads = 1) {
    if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
    const std::size_t n = u.shape(0);
    const double* p = u.data();
    check_unit(p, 2 * n);
    std::vector<double> out(n);
    {
        nb::gil_scoped_release release;
        constexpr std::size_t B = 4096;
        parallel_for(static_cast<int>((n + B - 1) / B), num_threads, [&](int bi) {
            const std::size_t lo = static_cast<std::size_t>(bi) * B, hi = std::min(n, lo + B);
            for (std::size_t i = lo; i < hi; ++i) out[i] = f(p[2 * i], p[2 * i + 1]);
        });
    }
    return to_numpy(std::move(out));
}

enum class PairOp { Hfunc1, Hfunc2, Hinv1, Hinv2 };

struct PairScratch {
    // Three buffers per worker: one column is only needed as its normal score (scored in
    // place), so an h-function/inverse needs at most two columns plus one score/scratch.
    std::unique_ptr<double[]> a, b, z;
    std::size_t cap = 0;
    void ensure(std::size_t n) {
        if (n > cap) {
            a.reset(new double[n]);
            b.reset(new double[n]);
            z.reset(new double[n]);
            cap = n;
        }
    }
};

// Table h-functions and their inverses on an interleaved n x 2 array, using the batch table
// kernels (AVX2 when available) and the same 4096-row blocks as map_pairs: results do not
// depend on num_threads. Normal scores are computed in blocks and discarded.
template <PairOp Op>
nb::ndarray<nb::numpy, double, nb::ndim<1>> map_pairs_table(const PairCopula& c, const CArray2& u,
                                                            int num_threads) {
    if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
    const std::size_t n = u.shape(0);
    const double* p = u.data();
    check_unit(p, 2 * n);
    std::vector<double> out(n);
    {
        nb::gil_scoped_release release;
        constexpr std::size_t B = 4096;
        parallel_for(static_cast<int>((n + B - 1) / B), num_threads, [&](int bi) {
            thread_local PairScratch s;
            const std::size_t lo = static_cast<std::size_t>(bi) * B, hi = std::min(n, lo + B),
                              k = hi - lo;
            s.ensure(k);
            double* a = s.a.get();
            double* b = s.b.get();
            double* z = s.z.get();
            const double* src = p + 2 * lo;
            for (std::size_t i = 0; i < k; ++i) {
                a[i] = src[2 * i];
                b[i] = src[2 * i + 1];
            }
            switch (Op) {
                case PairOp::Hfunc1:
                    // hfunc1 uses original v and both scores; score u in place (unused by
                    // the kernel), keep v original and its score in z.
                    PairCopula::score_batch(a, a, k);
                    PairCopula::score_batch(b, z, k);
                    c.hfunc1_z_batch(a, b, a, z, out.data() + lo, k);
                    break;
                case PairOp::Hfunc2:
                    // hfunc2 uses original u and both scores; score v in place.
                    PairCopula::score_batch(a, z, k);
                    PairCopula::score_batch(b, b, k);
                    c.hfunc2_z_batch(a, b, z, b, out.data() + lo, k);
                    break;
                case PairOp::Hinv1:
                    // hinv1 uses score(u) and p; z is the returned score of v (discarded).
                    PairCopula::score_batch(a, a, k);
                    c.hinv1_z_batch(a, b, out.data() + lo, z, k);
                    break;
                case PairOp::Hinv2:
                    // hinv2 uses p and score(v); z is the returned score of u (discarded).
                    PairCopula::score_batch(b, b, k);
                    c.hinv2_z_batch(a, b, out.data() + lo, z, k);
                    break;
            }
        });
    }
    return to_numpy(std::move(out));
}

// f(u, v, dtheta, du, dv) -> value, for every row; returns (value, d/du n x 2, d/dtheta n x 52).
template <class F>
std::tuple<Arr1, Arr2, Arr2> map_pairs_grad(const CArray2& u, F f) {
    if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
    const std::size_t n = u.shape(0);
    const std::size_t pf = static_cast<std::size_t>(Model::get().PF);
    const double* p = u.data();
    check_unit(p, 2 * n);
    std::vector<double> val(n), gu(2 * n), gt(n * pf);
    {
        nb::gil_scoped_release release;
        for (std::size_t i = 0; i < n; ++i)
            val[i] = f(p[2 * i], p[2 * i + 1], &gt[i * pf], &gu[2 * i], &gu[2 * i + 1]);
    }
    return {to_numpy(std::move(val)), to_numpy2(std::move(gu), n, 2), to_numpy2(std::move(gt), n, pf)};
}

}  // namespace

NB_MODULE(_core, m) {
    m.doc() = "atomvine C++ core";
    m.def(
        "table_layout",
        [] {
            nb::dict d;
            d["cond"] = HT_COND;
            d["run"] = HT_RUN;
            d["corder"] = HT_CORDER;
            d["stride"] = HT_MS;
            d["cratio"] = HT_CRATIO;
            d["quintic"] = ATOMVINE_HT_QUINTIC;
            d["guide"] = HT_GUIDE;
            d["zclip"] = ZCLIP;
            return d;
        },
        "Constants of the h-table layout (see cpp/src/hfunc.cpp).");
    m.def("kernel_name", [] { return std::string(kernels().name); }, "Name of the active SIMD kernels.");
    m.def(
        "set_kernels", [](const std::string& name) { return set_kernels(name.c_str()); },
        "Select 'generic' or 'avx2' kernels; returns False if unavailable.");

    m.def(
        "features",
        [](const CArray2& u) {
            if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
            const std::size_t n = u.shape(0), pf = static_cast<std::size_t>(Model::get().PF);
            const double* p = u.data();
            check_unit(p, 2 * n);
            std::vector<double> f(n * pf);
            {
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i) features(p[2 * i], p[2 * i + 1], &f[i * pf]);
            }
            return to_numpy2(std::move(f), n, pf);
        },
        nb::arg("u"), "The 52 features f(u, v) at each row (n x 52).");
    m.def(
        "features_grad",
        [](const CArray2& u) {
            if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
            const std::size_t n = u.shape(0), pf = static_cast<std::size_t>(Model::get().PF);
            const double* p = u.data();
            check_unit(p, 2 * n);
            std::vector<double> f(n * pf), du(n * pf), dv(n * pf);
            {
                nb::gil_scoped_release release;
                for (std::size_t i = 0; i < n; ++i)
                    features_grad(p[2 * i], p[2 * i + 1], &f[i * pf], &du[i * pf], &dv[i * pf]);
            }
            return std::make_tuple(to_numpy2(std::move(f), n, pf), to_numpy2(std::move(du), n, pf),
                                   to_numpy2(std::move(dv), n, pf));
        },
        nb::arg("u"), "Features and their partial derivatives in u and v: (f, df/du, df/dv).");
    m.def(
        "model_grid",
        [] {
            const Model& M = Model::get();
            const std::size_t ng = static_cast<std::size_t>(M.NG), pf = static_cast<std::size_t>(M.PF);
            std::vector<double> phid(M.PhiD), phif(ng * pf), w(M.W);
            for (std::size_t i = 0; i < ng; ++i)
                for (std::size_t p = 0; p < pf; ++p) phif[i * pf + p] = M.PhiF[i * PP + p];
            std::vector<double> amu(M.amu, M.amu + NATOM), asd(M.asd, M.asd + NATOM);
            return std::make_tuple(to_numpy2(std::move(phid), ng, pf), to_numpy2(std::move(phif), ng, pf),
                                   to_numpy(std::move(w)), M.ij, M.ik, to_numpy(std::move(amu)),
                                   to_numpy(std::move(asd)));
        },
        "The model grid: (PhiD, PhiF as float64, W, ij, ik, atom means, atom sds).");

    nb::class_<FitInfo>(m, "FitInfo")
        .def_ro("n", &FitInfo::n)
        .def_prop_ro("mhat", [](const FitInfo& f) { return f.mhat; })
        .def_prop_ro("ridge", [](const FitInfo& f) { return f.ridge; })
        .def_prop_ro("grad", [](const FitInfo& f) { return f.grad; })
        .def_ro("grad_max", &FitInfo::grad_max)
        .def_ro("grad_tol", &FitInfo::grad_tol)
        .def_ro("status", &FitInfo::status);

    nb::class_<FitOptions>(m, "FitOptions")
        .def(nb::init<>())
        .def_rw("max_iter", &FitOptions::max_iter)
        .def_rw("grad_tol", &FitOptions::grad_tol)
        .def_rw("penalty", &FitOptions::penalty)
        .def_rw("penalty_power", &FitOptions::penalty_power)
        .def_rw("atom_weight", &FitOptions::atom_weight)
        .def_rw("marginal_penalty", &FitOptions::marginal_penalty)
        .def_rw("uniform_marginal_targets", &FitOptions::uniform_marginal_targets);

    nb::class_<PairCopula>(m, "PairCopula")
        .def(nb::init<std::vector<double>, double, std::vector<double>, int>(),
             nb::arg("parameters"), nb::arg("log_normalizer"),
             nb::arg("hessian") = std::vector<double>{}, nb::arg("nobs") = 0)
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
        .def("logpdf",
             [](const PairCopula& c, const CArray2& u) {
                 if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
                 const std::size_t n = u.shape(0);
                 check_unit(u.data(), 2 * n);
                 std::vector<double> out(n), a(n), b(n);
                 for (std::size_t i = 0; i < n; ++i) {
                     a[i] = u.data()[2 * i];
                     b[i] = u.data()[2 * i + 1];
                 }
                 {
                     nb::gil_scoped_release release;
                     c.logpdf_batch(a.data(), b.data(), out.data(), n);
                 }
                 return to_numpy(std::move(out));
             })
        .def(
            "hfunc1",
            [](const PairCopula& c, const CArray2& u, int num_threads) {
                prepare_parallel(c, 1);
                return map_pairs_table<PairOp::Hfunc1>(c, u, num_threads);
            },
            nb::arg("u"), nb::arg("num_threads") = 1)
        .def(
            "hfunc2",
            [](const PairCopula& c, const CArray2& u, int num_threads) {
                prepare_parallel(c, 2);
                return map_pairs_table<PairOp::Hfunc2>(c, u, num_threads);
            },
            nb::arg("u"), nb::arg("num_threads") = 1)
        .def(
            "hinv1",
            [](const PairCopula& c, const CArray2& u, int num_threads) {
                prepare_parallel(c, 1);
                return map_pairs_table<PairOp::Hinv1>(c, u, num_threads);
            },
            nb::arg("u"), nb::arg("num_threads") = 1)
        .def(
            "hinv2",
            [](const PairCopula& c, const CArray2& u, int num_threads) {
                prepare_parallel(c, 2);
                return map_pairs_table<PairOp::Hinv2>(c, u, num_threads);
            },
            nb::arg("u"), nb::arg("num_threads") = 1)
        .def("cdf",
             [](const PairCopula& c, const CArray2& u) {
                 if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
                 const std::size_t n = u.shape(0);
                 check_unit(u.data(), 2 * n);
                 prepare_parallel(c, 1);
                 std::vector<double> out(n), a(n), b(n);
                 for (std::size_t i = 0; i < n; ++i) {
                     a[i] = u.data()[2 * i];
                     b[i] = u.data()[2 * i + 1];
                 }
                 {
                     nb::gil_scoped_release release;
                     c.cdf_batch(a.data(), b.data(), out.data(), n);
                 }
                 return to_numpy(std::move(out));
             })
        .def("hfunc1_exact",
             [](const PairCopula& c, const CArray2& u) {
                 return map_pairs(u, [&](double a, double b) { return c.hfunc1_exact(a, b); });
             })
        .def("hfunc2_exact",
             [](const PairCopula& c, const CArray2& u) {
                 return map_pairs(u, [&](double a, double b) { return c.hfunc2_exact(a, b); });
             })
        .def("hfunc1_grad",
             [](const PairCopula& c, const CArray2& u) {
                 return map_pairs_grad(u, [&](double a, double b, double* dt, double* da, double* db) {
                     return c.hfunc1_exact(a, b, dt, da, db);
                 });
             })
        .def("hfunc2_grad",
             [](const PairCopula& c, const CArray2& u) {
                 return map_pairs_grad(u, [&](double a, double b, double* dt, double* da, double* db) {
                     return c.hfunc2_exact(a, b, dt, da, db);
                 });
             })
        .def("logpdf_grad",
             [](const PairCopula& c, const CArray2& u) {
                 const std::vector<double> dA = c.log_normalizer_grad();
                 return map_pairs_grad(u, [&](double a, double b, double* dt, double* da, double* db) {
                     return c.logpdf_grad(a, b, dA.data(), dt, da, db);
                 });
             })
        .def("log_normalizer_grad", &PairCopula::log_normalizer_grad)
        .def("log_normalizer_hessian", [](const PairCopula& c) {
            const std::size_t pf = static_cast<std::size_t>(Model::get().PF);
            return to_numpy2(c.log_normalizer_hessian(), pf, pf);
        })
        .def_static("log_partition", &PairCopula::log_partition, nb::arg("parameters"))
        .def_prop_ro("parameters", [](const PairCopula& c) { return c.parameters(); })
        .def_prop_ro("log_normalizer", &PairCopula::log_normalizer)
        .def_prop_ro("mean_loglik", &PairCopula::mean_loglik)
        .def_prop_ro("iterations", &PairCopula::iterations)
        .def_prop_ro("npars", &PairCopula::npars)
        .def_prop_ro("edf", &PairCopula::edf)
        .def_prop_ro("nobs", &PairCopula::nobs)
        .def_prop_ro("has_hessian", &PairCopula::has_hessian)
        .def_prop_ro(
            "hessian",
            [](const PairCopula& c) {
                const std::size_t pf = static_cast<std::size_t>(Model::get().PF);
                const std::size_t n = c.has_hessian() ? pf : 0;
                return to_numpy2(std::vector<double>(c.hessian()), n, n);
            },
            nb::rv_policy::move)
        .def_prop_ro("is_independence", &PairCopula::is_independence)
        .def("restore_fit_stats", &PairCopula::restore_fit_stats, nb::arg("mean_loglik"),
             nb::arg("edf"))
        .def_prop_ro("fit_info",
                     [](const PairCopula& c) -> nb::object {
                         const FitInfo* f = c.fit_info();
                         return f ? nb::cast(*f) : nb::none();
                     })
        .def("density_grid", [](const PairCopula& c) { return to_numpy(c.density_grid()); });

    // ---- sink4 (experimental; Python API in atomvine/experimental) ----
    nb::class_<sink4::FitSettings>(m, "Sink4FitSettings")
        .def(nb::init<>())
        .def_rw("automatic", &sink4::FitSettings::automatic)
        .def_rw("lam", &sink4::FitSettings::lam)
        .def_rw("q", &sink4::FitSettings::q)
        .def_rw("atoms", &sink4::FitSettings::atoms)
        .def_rw("num_threads", &sink4::FitSettings::num_threads)
        .def_rw("rank", &sink4::FitSettings::rank);

    nb::class_<sink4::Copula>(m, "Sink4Copula")
        .def(nb::init<>())
        .def_static(
            "fit",
            [](const CArray2& u, const sink4::FitSettings& settings) {
                if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
                const std::size_t n = u.shape(0);
                check_unit(u.data(), 2 * n);
                std::vector<double> a(n), b(n);
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = u.data()[2 * i];
                    b[i] = u.data()[2 * i + 1];
                }
                nb::gil_scoped_release release;
                return sink4::Copula::fit(a.data(), b.data(), n, settings);
            },
            nb::arg("u"), nb::arg("settings") = sink4::FitSettings{})
        .def_static("from_parameters", &sink4::Copula::from_parameters, nb::arg("parameters"))
        .def_static("from_scaling", &sink4::Copula::from_scaling, nb::arg("parameters"), nb::arg("a"),
                    nb::arg("b"))
        .def("pdf", [](const sink4::Copula& c, const CArray2& u) {
            return map_pairs(u, [&](double a, double b) { return c.pdf(a, b); });
        })
        .def("logpdf", [](const sink4::Copula& c, const CArray2& u) {
            return map_pairs(u, [&](double a, double b) { return c.logpdf(a, b); });
        })
        .def("cdf", [](const sink4::Copula& c, const CArray2& u) {
            return map_pairs(u, [&](double a, double b) { return c.cdf(a, b); });
        })
        .def("hfunc1", [](const sink4::Copula& c, const CArray2& u) {
            return map_pairs(u, [&](double a, double b) { return c.hfunc1(a, b); });
        })
        .def("hfunc2", [](const sink4::Copula& c, const CArray2& u) {
            return map_pairs(u, [&](double a, double b) { return c.hfunc2(a, b); });
        })
        .def("hinv1", [](const sink4::Copula& c, const CArray2& u) {
            return map_pairs(u, [&](double a, double p) { return c.hinv1(a, p); });
        })
        .def("hinv2", [](const sink4::Copula& c, const CArray2& u) {
            return map_pairs(u, [&](double p, double b) { return c.hinv2(p, b); });
        })
        .def_prop_ro("parameters", &sink4::Copula::parameters)
        .def_prop_ro("scaling_a", &sink4::Copula::scaling_a)
        .def_prop_ro("scaling_b", &sink4::Copula::scaling_b)
        .def_prop_ro("margin_error", &sink4::Copula::margin_error)
        .def_prop_ro("fitted", &sink4::Copula::fitted)
        .def_prop_ro("lam", &sink4::Copula::lam)
        .def_prop_ro("q", &sink4::Copula::q)
        .def_prop_ro("edf", &sink4::Copula::edf)
        .def_prop_ro("loglik", &sink4::Copula::loglik)
        .def_prop_ro("objective", &sink4::Copula::objective)
        .def_prop_ro("grad_inf", &sink4::Copula::grad_inf)
        .def_prop_ro("nobs", &sink4::Copula::nobs)
        .def_prop_ro("iterations", &sink4::Copula::iterations)
        .def_prop_ro("sinkhorn_sweeps", &sink4::Copula::sinkhorn_sweeps);

    // ---- ATOMS-HS (experimental; Python API in atomvine/experimental) ----
    using atomshs::Config;
    using atomshs::Copula;
    using atomshs::FitSettings;
    nb::class_<Config>(m, "AtomsHSConfig")
        .def(nb::init<>())
        .def_rw("M", &Config::M)
        .def_rw("zmax", &Config::zmax)
        .def_rw("q", &Config::q)
        .def_rw("d_herm", &Config::d_herm)
        .def_rw("n_knots", &Config::n_knots)
        .def_rw("atoms", &Config::atoms);

    nb::class_<FitSettings>(m, "AtomsHSFitSettings")
        .def(nb::init<>())
        .def_rw("automatic", &FitSettings::automatic)
        .def_rw("lam", &FitSettings::lam)
        .def_rw("power", &FitSettings::power)
        .def_rw("config", &FitSettings::config)
        .def_rw("num_threads", &FitSettings::num_threads)
        .def_rw("rank", &FitSettings::rank);

    nb::class_<Copula>(m, "AtomsHSCopula")
        .def(nb::init<>())
        .def_static(
            "fit",
            [](const CArray2& u, const FitSettings& settings) {
                if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
                const std::size_t n = u.shape(0);
                check_unit(u.data(), 2 * n);
                std::vector<double> a(n), b(n);
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = u.data()[2 * i];
                    b[i] = u.data()[2 * i + 1];
                }
                nb::gil_scoped_release release;
                return Copula::fit(a.data(), b.data(), n, settings);
            },
            nb::arg("u"), nb::arg("settings") = FitSettings{})
        .def_static(
            "fit_counts",
            [](const nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig,
                                 nb::device::cpu>& counts,
               const FitSettings& settings) {
                const int M = settings.config.M;
                if (M < 1 || counts.shape(0) != static_cast<std::size_t>(M) * M)
                    throw std::invalid_argument("atoms_hs: counts must be a flat M x M array");
                std::vector<std::int64_t> c(counts.data(), counts.data() + counts.shape(0));
                nb::gil_scoped_release release;
                return Copula::fit_counts(c.data(), settings);
            },
            nb::arg("counts"), nb::arg("settings") = FitSettings{})
        .def_static("from_parameters", &Copula::from_parameters, nb::arg("parameters"),
                    nb::arg("config") = Config{})
        .def_static("from_scaling", &Copula::from_scaling, nb::arg("parameters"), nb::arg("a"),
                    nb::arg("b"), nb::arg("config") = Config{})
        .def("pdf",
             [](const Copula& c, const CArray2& u) {
                 return map_pairs(u, [&](double a, double b) { return c.pdf(a, b); });
             })
        .def("logpdf",
             [](const Copula& c, const CArray2& u) {
                 return map_pairs(u, [&](double a, double b) { return c.logpdf(a, b); });
             })
        .def("cdf",
             [](const Copula& c, const CArray2& u) {
                 return map_pairs(u, [&](double a, double b) { return c.cdf(a, b); });
             })
        .def("hfunc1",
             [](const Copula& c, const CArray2& u) {
                 return map_pairs(u, [&](double a, double b) { return c.hfunc1(a, b); });
             })
        .def("hfunc2",
             [](const Copula& c, const CArray2& u) {
                 return map_pairs(u, [&](double a, double b) { return c.hfunc2(a, b); });
             })
        .def("hinv1",
             [](const Copula& c, const CArray2& u) {
                 return map_pairs(u, [&](double a, double p) { return c.hinv1(a, p); });
             })
        .def("hinv2",
             [](const Copula& c, const CArray2& u) {
                 return map_pairs(u, [&](double p, double b) { return c.hinv2(p, b); });
             })
        .def(
            "eval_batch",
            [](const Copula& c, const CArray2& u) {
                if (u.shape(1) != 2) throw std::invalid_argument("expected an n x 2 array");
                const std::size_t n = u.shape(0);
                check_unit(u.data(), 2 * n);
                std::vector<double> a(n), b(n), lp(n), h1(n), h2(n);
                for (std::size_t i = 0; i < n; ++i) {
                    a[i] = u.data()[2 * i];
                    b[i] = u.data()[2 * i + 1];
                }
                {
                    nb::gil_scoped_release release;
                    c.eval_batch(a.data(), b.data(), lp.data(), h1.data(), h2.data(), n);
                }
                return nb::make_tuple(to_numpy(std::move(lp)), to_numpy(std::move(h1)),
                                      to_numpy(std::move(h2)));
            },
            nb::arg("u"))
        .def("reflected", &Copula::reflected, nb::arg("axis"))
        .def("transposed", &Copula::transposed)
        .def_prop_ro("parameters", &Copula::parameters)
        .def_prop_ro("scaling_a", &Copula::scaling_a)
        .def_prop_ro("scaling_b", &Copula::scaling_b)
        .def_prop_ro("margin_error", &Copula::margin_error)
        .def_prop_ro("fitted", &Copula::fitted)
        .def_prop_ro("is_independence", &Copula::is_independence)
        .def_prop_ro("npars", &Copula::npars)
        .def_prop_ro("config", &Copula::config)
        .def_prop_ro("lam", &Copula::lam)
        .def_prop_ro("power", &Copula::power)
        .def_prop_ro("edf", &Copula::edf)
        .def_prop_ro("loglik", &Copula::loglik)
        .def_prop_ro("objective", &Copula::objective)
        .def_prop_ro("grad_inf", &Copula::grad_inf)
        .def_prop_ro("nobs", &Copula::nobs)
        .def_prop_ro("iterations", &Copula::iterations)
        .def_prop_ro("sinkhorn_sweeps", &Copula::sinkhorn_sweeps)
        .def_prop_ro("basis_rho", &Copula::basis_rho)
        .def_prop_ro("reflection_signs", &Copula::reflection_signs)
        .def_prop_ro(
            "basis_E",
            [](const Copula& c) {
                const Config cfg = c.config();
                return to_numpy2(c.basis_E(), cfg.q, cfg.M);
            },
            nb::rv_policy::move)
        .def_prop_ro("grid_z", &Copula::grid_z)
        .def_prop_ro("grid_u", &Copula::grid_u)
        .def_prop_ro("grid_m", &Copula::grid_m);

    nb::class_<VineControls>(m, "VineControls")
        .def(nb::init<>())
        .def_rw("trunc_lvl", &VineControls::trunc_lvl)
        .def_rw("num_threads", &VineControls::num_threads)
        .def_rw("indep_criterion", &VineControls::indep_criterion)
        .def_rw("fit", &VineControls::fit)
        .def_rw("family_atoms8", &VineControls::family_atoms8)
        .def_rw("family_sink4", &VineControls::family_sink4)
        .def_rw("sink4", &VineControls::sink4);

    nb::class_<VineEdge>(m, "VineEdge")
        .def(nb::init<>())
        .def_rw("a", &VineEdge::a)
        .def_rw("b", &VineEdge::b)
        .def_rw("s", &VineEdge::s)
        .def_rw("var_a", &VineEdge::var_a)
        .def_rw("var_b", &VineEdge::var_b)
        .def_rw("conditioning", &VineEdge::conditioning)
        .def_rw("family", &VineEdge::family)
        .def_rw("pair_copula", &VineEdge::pc)
        .def_rw("sink4", &VineEdge::s4)
        .def_rw("sink4_edf", &VineEdge::s4_edf)
        .def_rw("sink4_mean_loglik", &VineEdge::s4_mean_loglik)
        .def_prop_ro("mean_loglik", &VineEdge::mean_loglik)
        .def_prop_ro("edf", &VineEdge::edf)
        .def_prop_ro("npars", &VineEdge::npars)
        .def_prop_ro("is_independence", &VineEdge::is_independence);

    nb::class_<Vinecop>(m, "Vinecop")
        .def(nb::init<int, std::vector<std::vector<VineEdge>>, int>(), nb::arg("dim"), nb::arg("trees"),
             nb::arg("trunc_lvl") = -1)
        .def_static(
            "select",
            [](const CArray2& u, const VineControls& ctl, const VineStructure& structure) {
                const std::size_t n = u.shape(0);
                const int d = static_cast<int>(u.shape(1));
                check_unit(u.data(), n * d);
                nb::gil_scoped_release release;
                return Vinecop::select(u.data(), n, d, ctl, structure.empty() ? nullptr : &structure);
            },
            nb::arg("u"), nb::arg("controls") = VineControls{}, nb::arg("structure") = VineStructure{})
        .def_static(
            "fit_structures",
            [](const CArray2& u, const std::vector<VineStructure>& structures,
               const VineControls& ctl, const CArray2& validation) {
                if (u.shape(1) < 2) throw std::invalid_argument("need at least 2 columns");
                if (validation.shape(1) != u.shape(1))
                    throw std::invalid_argument("wrong number of columns in validation");
                check_unit(u.data(), u.shape(0) * u.shape(1));
                check_unit(validation.data(), validation.shape(0) * validation.shape(1));
                StructureFitBatch res;
                {
                    nb::gil_scoped_release release;
                    res = Vinecop::fit_structures(u.data(), u.shape(0),
                                                  static_cast<int>(u.shape(1)), structures, ctl,
                                                  validation.data(), validation.shape(0));
                }
                nb::list vines;
                for (auto& v : res.vines) vines.append(nb::cast(std::move(v)));
                auto losses = to_numpy2(std::move(res.losses), validation.shape(0), structures.size());
                return nb::make_tuple(std::move(vines), std::move(losses));
            },
            nb::arg("u"), nb::arg("structures"), nb::arg("controls") = VineControls{},
            nb::arg("validation"))
        .def(
            "logpdf",
            [](const Vinecop& v, const CArray2& u, int num_threads) {
                if (static_cast<int>(u.shape(1)) != v.dim())
                    throw std::invalid_argument("wrong number of columns");
                check_unit(u.data(), u.shape(0) * u.shape(1));
                std::vector<double> out;
                {
                    nb::gil_scoped_release release;
                    out = v.logpdf(u.data(), u.shape(0), num_threads);
                }
                return to_numpy(std::move(out));
            },
            nb::arg("u"), nb::arg("num_threads") = 0)
        .def(
            "logpdf_grad",
            [](const Vinecop& v, const CArray2& u, int num_threads, bool wrt_data) {
                if (static_cast<int>(u.shape(1)) != v.dim())
                    throw std::invalid_argument("wrong number of columns");
                check_unit(u.data(), u.shape(0) * u.shape(1));
                VineGradResult res;
                {
                    nb::gil_scoped_release release;
                    res = v.logpdf_grad(u.data(), u.shape(0), num_threads, wrt_data);
                }
                auto lp = to_numpy(std::move(res.logpdf));
                const std::size_t pf = static_cast<std::size_t>(Model::get().PF);
                nb::list grads;
                std::size_t pos = 0;
                for (const auto& tree : v.trees()) {
                    const std::size_t rows = tree.size();
                    std::vector<double> chunk(res.grad_theta.begin() + pos,
                                              res.grad_theta.begin() + pos + rows * pf);
                    pos += rows * pf;
                    grads.append(to_numpy2(std::move(chunk), rows, pf));
                }
                nb::object py_grads = grads;
                if (wrt_data) {
                    auto gu = to_numpy2(std::move(res.grad_u), u.shape(0),
                                        static_cast<std::size_t>(v.dim()));
                    return nb::make_tuple(lp, py_grads, gu);
                }
                return nb::make_tuple(lp, py_grads);
            },
            nb::arg("u"), nb::arg("num_threads") = 0, nb::arg("wrt_data") = false)
        .def(
            "logpdf_grad_table",
            [](const Vinecop& v, const CArray2& u, int num_threads, bool wrt_data) {
                if (static_cast<int>(u.shape(1)) != v.dim())
                    throw std::invalid_argument("wrong number of columns");
                check_unit(u.data(), u.shape(0) * u.shape(1));
                VineGradResult res;
                {
                    nb::gil_scoped_release release;
                    res = v.logpdf_grad_table(u.data(), u.shape(0), num_threads, wrt_data);
                }
                auto lp = to_numpy(std::move(res.logpdf));
                if (!wrt_data) return nb::make_tuple(lp);
                auto gu = to_numpy2(std::move(res.grad_u), u.shape(0),
                                    static_cast<std::size_t>(v.dim()));
                return nb::make_tuple(lp, gu);
            },
            nb::arg("u"), nb::arg("num_threads") = 0, nb::arg("wrt_data") = true)
        .def(
            "run_plan",
            [](const Vinecop& v,
               const nb::ndarray<const int, nb::ndim<2>, nb::c_contig, nb::device::cpu>& ops, int nslots,
               const std::vector<int>& in_z, const std::vector<int>& out_slots, const CArray2& u,
               int num_threads) {
                if (ops.shape(1) != 7) throw std::invalid_argument("plan: expected k x 7 steps");
                if (static_cast<int>(u.shape(1)) != v.dim())
                    throw std::invalid_argument("wrong number of columns");
                const std::size_t n = u.shape(0);
                check_unit(u.data(), n * u.shape(1));
                std::vector<PlanOp> steps(ops.shape(0));
                for (std::size_t i = 0; i < steps.size(); ++i) {
                    const int* r = ops.data() + 7 * i;
                    steps[i] = PlanOp{r[0], r[1], r[2], r[3], r[4], r[5], r[6]};
                }
                std::vector<double> out;
                {
                    nb::gil_scoped_release release;
                    out = v.run_plan(steps, nslots, in_z, out_slots, u.data(), n, num_threads);
                }
                return to_numpy2(std::move(out), n, static_cast<std::size_t>(v.dim()));
            },
            nb::arg("ops"), nb::arg("nslots"), nb::arg("in_z"), nb::arg("out_slots"), nb::arg("u"),
            nb::arg("num_threads") = 0)
        .def(
            "export_tables",
            [](const Vinecop& v, const std::vector<std::pair<int, int>>& edges, int num_threads) {
                // h-tables h1, h2 (float64) of the given (tree, edge) pair copulas, built
                // together first. Layout: see cpp/src/hfunc.cpp.
                std::vector<const PairCopula*> pcs;
                pcs.reserve(edges.size());
                for (const auto& [t, e] : edges) {
                    if (t < 0 || t >= static_cast<int>(v.trees().size()) || e < 0 ||
                        e >= static_cast<int>(v.trees()[t].size()))
                        throw std::invalid_argument("edge out of range");
                    if (v.trees()[t][e].family != FAMILY_ATOMS8)
                        throw std::invalid_argument("export_tables supports ATOMS8 edges only");
                    pcs.push_back(&v.trees()[t][e].pc);
                }
                {
                    nb::gil_scoped_release release;
                    PairCopula::prepare_many(pcs.data(), pcs.size(), num_threads);
                }
                nb::list out;
                for (const PairCopula* pc : pcs) {
                    if (pc->is_independence()) {
                        out.append(nb::none());
                        continue;
                    }
                    const auto& T = pc->table_data();
                    out.append(nb::make_tuple(
                        to_numpy(std::vector<double>(T.h1.begin(), T.h1.end())),
                        to_numpy(std::vector<double>(T.h2.begin(), T.h2.end()))));
                }
                return out;
            },
            nb::arg("edges"), nb::arg("num_threads") = 0)
        .def_prop_ro("dim", &Vinecop::dim)
        .def_prop_ro("trunc_lvl", &Vinecop::trunc_lvl)
        .def_prop_ro("trees", &Vinecop::trees)
        .def_prop_ro("train_loglik", &Vinecop::train_loglik)
        .def_prop_ro("candidate_fits", &Vinecop::candidate_fits)
        .def_prop_ro("newton_iterations", &Vinecop::newton_iterations)
        .def_prop_ro("npars", &Vinecop::npars);
}
