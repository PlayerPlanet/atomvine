// Helpers shared by pair.cpp and hfunc.cpp (not part of the public headers).
#pragma once

#include <algorithm>
#include <atomvine/pair.hpp>
#include <cmath>
#include <vector>

namespace atomvine::detail {

inline constexpr double PI = 3.14159265358979323846;
inline constexpr double INV_SQRT_2PI = 0.39894228040143267794;

/// Reflections of the atoms: atom a uses (1 - u if REFL[a % 4][0]) and (1 - v if REFL[a % 4][1]).
inline constexpr int REFL[4][2] = {{0, 0}, {1, 1}, {0, 1}, {1, 0}};
/// Swapping u and v maps atom a to atom ATOM_SWAP[a] (the atoms are symmetric copulas).
inline constexpr int ATOM_SWAP[NATOM] = {0, 1, 3, 2, 4, 5, 7, 6};

/// Gauss-Legendre nodes q and weights w on [0, 1].
void gauss_legendre01(int n, std::vector<double>& q, std::vector<double>& w);

/// Orthonormal Hermite polynomials He_0..He_8 at z clamped to [-ZCLIP, ZCLIP].
inline void hermite(double z, double* h) {
    z = std::clamp(z, -ZCLIP, ZCLIP);
    h[0] = 1.0;
    h[1] = z;
    for (int k = 1; k < DEG; ++k)
        h[k + 1] = (z * h[k] - std::sqrt(static_cast<double>(k)) * h[k - 1]) / std::sqrt(k + 1.0);
}

/// d/dz of the clamped orthonormal Hermite polynomials, given h from hermite(z): sqrt(k) He_{k-1},
/// and 0 where the clamp is active.
inline void hermite_d(double z, const double* h, double* dh) {
    const bool inside = z > -ZCLIP && z < ZCLIP;
    dh[0] = 0.0;
    for (int k = 1; k < NH; ++k) dh[k] = inside ? std::sqrt(static_cast<double>(k)) * h[k - 1] : 0.0;
}

inline double norm_pdf(double z) { return INV_SQRT_2PI * std::exp(-0.5 * z * z); }

/// Raw atom log-densities at (u, v), like atom_values, and their partial derivatives in u and v
/// (0 where the clamp to [Phi(-ZCLIP), Phi(ZCLIP)] is active; with closed = true the clip
/// ends count as inside, giving the one-sided derivative from within).
void atom_values_grad(double u, double v, double* f, double* du, double* dv, bool closed = false);

}  // namespace atomvine::detail
