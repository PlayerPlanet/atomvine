// Point evaluation of the ATOMS8 features, for inference (docs/theory.md): the sandwich
// covariance and its rank correction need f(u, v) and its partial derivatives per observation.
#include <atomvine/pair.hpp>

#include "internal.hpp"

namespace atomvine {

using detail::hermite;
using detail::hermite_d;
using detail::norm_pdf;

void features(double u, double v, double* out) {
    const Model& M = Model::get();
    double hu[NH], hv[NH], av[NATOM];
    hermite(norm_quantile(u), hu);
    hermite(norm_quantile(v), hv);
    for (int p = 0; p < M.P0; ++p) out[p] = hu[M.ij[p]] * hv[M.ik[p]];
    atom_values(u, v, av);
    for (int a = 0; a < NATOM; ++a) out[M.P0 + a] = (av[a] - M.amu[a]) / M.asd[a];
}

void features_grad(double u, double v, double* f, double* du, double* dv) {
    const Model& M = Model::get();
    const double zu = norm_quantile(u), zv = norm_quantile(v);
    double hu[NH], hv[NH], dhu[NH], dhv[NH], f8[NATOM], du8[NATOM], dv8[NATOM];
    hermite(zu, hu);
    hermite(zv, hv);
    hermite_d(zu, hu, dhu);
    hermite_d(zv, hv, dhv);
    // dz/du = 1 / phi(z) inside the clamp, 0 outside (hermite_d is already 0 there).
    const double dzu = (zu > -ZCLIP && zu < ZCLIP) ? 1.0 / norm_pdf(zu) : 0.0;
    const double dzv = (zv > -ZCLIP && zv < ZCLIP) ? 1.0 / norm_pdf(zv) : 0.0;
    for (int p = 0; p < M.P0; ++p) {
        const int j = M.ij[p], k = M.ik[p];
        f[p] = hu[j] * hv[k];
        du[p] = dhu[j] * hv[k] * dzu;
        dv[p] = hu[j] * dhv[k] * dzv;
    }
    detail::atom_values_grad(u, v, f8, du8, dv8);
    for (int a = 0; a < NATOM; ++a) {
        f[M.P0 + a] = (f8[a] - M.amu[a]) / M.asd[a];
        du[M.P0 + a] = du8[a] / M.asd[a];
        dv[M.P0 + a] = dv8[a] / M.asd[a];
    }
}

}  // namespace atomvine
