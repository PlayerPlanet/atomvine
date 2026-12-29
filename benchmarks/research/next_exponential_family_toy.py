"""Toy prototype for the recommended ATOMS-HS pair copula (research only).

This script compares a *mixed Hermite + localized spline* grid minimum-information
copula with the current ATOMS8 and sink4 families on a few bivariate copulas.

ATOMS-HS model (grid version)
-----------------------------
On an M-node normal-score grid z_a = Phi^{-1}(u_a), with hat masses m (sum m = 1),
the node density is

    D_ab = exp(alpha_a + beta_b + sum_{ij} Theta_ij e_i(z_a) e_j(z_b)
               + sum_k gamma_k psi_k(z_a, z_b) - A),

where {e_i}_{i=1..q} is a 1-D orthonormal basis built from the first d Hermite
polynomials plus r localized spline residuals orthogonal to them, psi_k are the
eight ATOMS8 atoms double-centred on the grid, and alpha, beta are Sinkhorn
potentials giving exact uniform margins:

    sum_b m_b D_ab = 1,    sum_a m_a D_ab = 1,    all a, b.

Fitting is the convex (strictly convex after fixing the two gauges and adding a
positive ridge) dual

    F(theta, alpha, beta) = log sum_ab m_a m_b exp(alpha_a + beta_b + Phi_ab theta)
                            - m . alpha - m . beta - <s_nu, theta>
                            + 0.5 theta^T R theta,

profiled over (alpha, beta) by Sinkhorn-Newton.  The data enter through linear
binned counts (as in sink4); after the fit the bilinear interpolant of D is a
copula density with closed-form h-functions, inverses and cdf.

The implementation below is deliberately small and readable, not fast.  It is
adapted from the sink4 reference/test code to allow arbitrary 1-D bases; see
``benchmarks/research/next_exponential_family_toy.py --quick``.

Usage
-----
    python benchmarks/research/next_exponential_family_toy.py --quick
    python benchmarks/research/next_exponential_family_toy.py --n 500 --shape x-shape
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
from scipy import linalg as sla
from scipy import stats
from scipy.special import logsumexp, ndtr

sys.path.insert(0, "src")
sys.path.insert(0, ".")
import atomvine as av  # noqa: E402
from benchmarks.odd_shapes import CORE_SHAPES  # noqa: E402

# --------------------------------------------------------------------------- grid


class Grid:
    """Normal-score grid with linear (hat-function) masses and linear binning."""

    def __init__(self, M: int = 61, zmax: float = 3.5):
        self.M = M
        self.zmax = zmax
        self.z = np.linspace(-zmax, zmax, M)
        self.u = ndtr(self.z)
        self.ut = np.concatenate([[0.0], self.u, [1.0]])
        self.w = np.diff(self.ut)
        mt = np.zeros(M + 2)
        mt[:-1] += self.w / 2
        mt[1:] += self.w / 2
        self.m = mt[1:-1].copy()
        self.m[0] += mt[0]
        self.m[-1] += mt[-1]

    def locate(self, x: np.ndarray):
        x = np.clip(np.asarray(x, float), 0.0, 1.0)
        i = np.clip(np.searchsorted(self.ut, x, side="right") - 1, 0, self.M)
        s = (x - self.ut[i]) / self.w[i]
        return i, s

    def counts(self, uv: np.ndarray) -> np.ndarray:
        """Linear-binned counts in units of 1/16 (sum = 16 n), as in sink4."""
        i, s = self.locate(uv[:, 0])
        j = np.rint(4 * s).astype(np.int64)
        idx = np.stack([i - 1, i], axis=1)
        idx = np.clip(idx, 0, self.M - 1)
        wt = np.stack([4 - j, j], axis=1)
        i2, s2 = self.locate(uv[:, 1])
        j2 = np.rint(4 * s2).astype(np.int64)
        idx2 = np.stack([i2 - 1, i2], axis=1)
        idx2 = np.clip(idx2, 0, self.M - 1)
        wt2 = np.stack([4 - j2, j2], axis=1)
        flat = (idx[:, :, None] * self.M + idx2[:, None, :]).ravel()
        weights = (wt[:, :, None] * wt2[:, None, :]).ravel()
        return np.bincount(flat, weights=weights, minlength=self.M * self.M).reshape(self.M, self.M)


# --------------------------------------------------------------------------- atoms


_REFL = ((0, 0), (1, 1), (0, 1), (1, 0))
_CLIP = 3.5


def _clayton2_logpdf(u, v):
    return np.log(3.0) - 3.0 * np.log(u * v) - 2.5 * np.log(u**-2 + v**-2 - 1.0)


def _gumbel2_logpdf(u, v):
    x, y = -np.log(u), -np.log(v)
    t = x * x + y * y
    r = np.sqrt(t)
    return -r + x + y + np.log(x * y) - np.log(t) + np.log1p(1.0 / r)


# --------------------------------------------------------------------------- basis


def _hat_matrix(knots: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Hat functions on `knots` evaluated at z; rows are knots, columns are z."""
    z = np.clip(z, knots[0], knots[-1])
    out = np.zeros((len(knots), len(z)))
    idx = np.clip(np.searchsorted(knots, z, side="right") - 1, 0, len(knots) - 2)
    s = (z - knots[idx]) / (knots[idx + 1] - knots[idx])
    for a in range(len(z)):
        out[idx[a], a] = 1.0 - s[a]
        out[idx[a] + 1, a] = s[a]
    return out


class MixedBasis:
    """First d Hermite modes + r localized spline modes orthogonal to them."""

    def __init__(self, q: int = 8, d_herm: int = 4, n_knots: int = 17, zmax: float = 3.5):
        if q <= d_herm:
            raise ValueError("q must exceed d_herm")
        self.grid = Grid(M=61, zmax=zmax)
        self.Ke = q
        g = self.grid
        z, m, sm = g.z, g.m, np.sqrt(g.m)

        # Hermite He_1..He_d, orthonormalized under the grid masses.
        H = np.polynomial.hermite_e.hermevander(z, d_herm)[:, 1 : d_herm + 1].T  # (d, M)
        G = H @ (m[:, None] * H.T)
        L = np.linalg.cholesky(G)
        E_h = np.linalg.solve(L, H)  # E_h diag(m) E_h^T = I

        # Localized spline (hat) residual space, orthogonal to {1, E_h}.
        knots = np.linspace(-zmax, zmax, n_knots)
        B = _hat_matrix(knots, z)
        _, _, Vt = np.linalg.svd(B * sm[None, :], full_matrices=False)
        F_spl = Vt / sm[None, :]
        Q = np.vstack([sm[None, :], E_h * sm[None, :]])
        Q, _ = np.linalg.qr(Q.T)
        Fw = F_spl * sm[None, :]
        R = Fw - (Fw @ Q) @ Q.T
        _, _, Vt2 = np.linalg.svd(R, full_matrices=False)
        E_s = Vt2[: q - d_herm] / sm[None, :]

        E = np.vstack([E_h, E_s])
        # sign convention: positive at the top node
        E = E * np.where(E[:, -1] < 0, -1.0, 1.0)[:, None]
        # derivative roughness (Rayleigh quotient), used only for the penalty ordering
        dz = z[1] - z[0]
        md = (m[:-1] + m[1:]) / 2
        dE = np.diff(E, axis=1) / dz
        rho = np.sum((dE**2) * md[None, :], axis=1)
        order = np.argsort(rho)
        self.E = E[order]
        self.rho = rho[order]
        self.EE = (self.E[:, None, :] * self.E[None, :, :]).reshape(q * q, -1)

        # Eight ATOMS8 atoms, standardized and double-centred on the grid.
        lo, hi = ndtr(-_CLIP), ndtr(_CLIP)
        uc = np.clip(g.u, lo, hi)
        U, V = np.meshgrid(uc, uc, indexing="ij")
        out = []
        for f in (_clayton2_logpdf, _gumbel2_logpdf):
            for a, b in ((U, V), (1 - U, 1 - V), (U, 1 - V), (1 - U, V)):
                x = f(a, b)
                mu = m @ x @ m
                sd = np.sqrt(m @ (x - mu) ** 2 @ m)
                x = (x - mu) / sd
                # double centering removes any row/column additive part (absorbed by margins)
                x = x - (m @ x)[None, :] - (x @ m)[:, None] + m @ x @ m
                sd2 = np.sqrt(m @ (x**2) @ m)
                out.append(x / sd2)
        self.atoms = np.array(out)
        self.atoms_flat = self.atoms.reshape(8, -1)


# --------------------------------------------------------------------------- fit


def sinkhorn(S: np.ndarray, m: np.ndarray, b: np.ndarray | None = None, tol=1e-11, maxit=200):
    """Sinkhorn-Newton scaling of exp(S) to target margins m (sink4 algorithm)."""
    shift = S.max()
    K = np.exp(S - shift)
    b = np.ones_like(m) if b is None else b
    a = m / (K @ b)
    for it in range(1, maxit + 1):
        b = m / (K.T @ a)
        a = m / (K @ b)
        P = a[:, None] * K * b[None, :]
        c = P.sum(axis=0)
        gc = m - c
        if not np.all(np.isfinite(c)):
            break
        if np.abs(gc / m).max() <= tol:
            break
        r = P.sum(axis=1)
        A = np.diag(c) - P.T @ (P / r[:, None])
        A += np.outer(c, c) / c.sum()
        try:
            db = sla.solve(A, gc, assume_a="pos")
        except (sla.LinAlgError, ValueError):
            continue
        da = -(P @ db) / r
        f0 = P.sum() - m @ np.log(a) - m @ np.log(b)
        t = 1.0
        while t > 1e-3:
            a2, b2 = a * np.exp(t * da), b * np.exp(t * db)
            f2 = a2 @ (K @ b2) - m @ np.log(a2) - m @ np.log(b2)
            if np.isfinite(f2) and f2 <= f0:
                a, b = a2, b2
                break
            t /= 2
    else:
        P = a[:, None] * K * b[None, :]
    return P, a, b, shift, it


CANDIDATES = ((3.0, 4.0), (3.0, 3.0), (1.0, 3.0), (3.0, 2.0), (1.0, 2.0), (0.3, 2.0))


@dataclass
class Fit:
    basis: MixedBasis
    theta: np.ndarray
    gamma: np.ndarray
    P: np.ndarray
    edf: float
    mean_loglik: float
    penalty: tuple
    grad_inf: float
    aic: float = float("nan")


def fit_fixed(N: np.ndarray, bs: MixedBasis, lam: float = 3.0, power: float = 4.0,
              tol: float = 1e-7, maxit: int = 60) -> Fit:
    g, m, E, Ke = bs.grid, bs.grid.m, bs.E, bs.Ke
    Fk = bs.atoms
    n = int(round(N.sum() / 16))
    nu = N / N.sum()
    r_theta = 1e-6 + (lam / n) * (bs.rho[:, None] + bs.rho[None, :]) ** power
    r_gamma = np.full(8, 1e-6 + lam / n)
    r = np.concatenate([r_theta.ravel(), r_gamma])

    t_data = E @ nu @ E.T
    a_data = bs.atoms_flat @ nu.ravel()
    lin = np.concatenate([t_data.ravel(), a_data])
    phi = np.zeros(Ke * Ke + 8)
    state = {"b": None}

    def model(ph):
        theta, gamma = ph[: Ke * Ke].reshape(Ke, Ke), ph[Ke * Ke :]
        S = E.T @ theta @ E + np.tensordot(gamma, Fk, axes=1)
        P, a, b, shift, _ = sinkhorn(S, m, state["b"])
        obj = lin @ ph + m @ np.log(a) + m @ np.log(b) - shift - r @ ph**2
        return P, b, obj

    def gradient(P, ph):
        gt = E @ P @ E.T
        ga = bs.atoms_flat @ P.ravel()
        return lin - np.concatenate([gt.ravel(), ga]) - 2 * r * ph

    def hessian(P):
        EE = bs.EE
        X = EE @ P @ EE.T
        Htt = X.reshape(Ke, Ke, Ke, Ke).transpose(0, 2, 1, 3).reshape(Ke * Ke, Ke * Ke)
        PF = P[None] * Fk
        Hta = np.einsum("ia,kab,jb->ijk", E, PF, E).reshape(Ke * Ke, 8)
        Haa = PF.reshape(8, -1) @ bs.atoms_flat.T
        H = np.block([[Htt, Hta], [Hta.T, Haa]])
        PE, EP = P @ E.T, E @ P
        c_row = (E[:, None, :] * PE.T[None, :, :]).reshape(Ke * Ke, -1)
        c_col = (EP[:, None, :] * E[None, :, :]).reshape(Ke * Ke, -1)
        C = np.block([[c_row, c_col], [PF.sum(axis=2), PF.sum(axis=1)]])
        Mm = np.block([[np.diag(P.sum(axis=1)), P], [P.T, np.diag(P.sum(axis=0))]])
        H = H - C @ np.linalg.pinv(Mm, hermitian=True) @ C.T
        return (H + H.T) / 2

    P, b, obj = model(phi)
    state["b"] = b
    for _ in range(maxit):
        gr = gradient(P, phi)
        if np.abs(gr).max() < tol:
            break
        H = hessian(P)
        A = H + 2 * np.diag(r)
        try:
            step = sla.cho_solve(sla.cho_factor(A), gr)
        except sla.LinAlgError:
            step = gr / np.maximum(np.diag(A), 1e-8)
        if gr @ step <= 0:
            step = gr / np.maximum(np.diag(A), 1e-8)
        dS = E.T @ step[: Ke * Ke].reshape(Ke, Ke) @ E + np.tensordot(step[Ke * Ke :], Fk, 1)
        t, ok = min(1.0, 8.0 / max(np.abs(dS).max(), 1e-300)), False
        for _ in range(30):
            P2, b2, obj2 = model(phi + t * step)
            if np.isfinite(obj2) and obj2 >= obj + 1e-4 * t * (gr @ step) - 1e-13:
                ok = True
                break
            t /= 2
        if not ok:
            break
        phi, P, obj, state["b"] = phi + t * step, P2, obj2, b2
    gr = gradient(P, phi)
    H = hessian(P)
    edf = float(np.trace(np.linalg.solve(H + 2 * np.diag(r), H)))
    mean_ll = float(obj + r @ phi**2 - 2 * m @ np.log(m))
    return Fit(
        bs, phi[: Ke * Ke].reshape(Ke, Ke), phi[Ke * Ke :], P, edf,
        mean_ll, (lam, power), float(np.abs(gr).max()),
    )


def fit_auto(N: np.ndarray, bs: MixedBasis) -> Fit:
    best = None
    for lam, power in CANDIDATES:
        f = fit_fixed(N, bs, lam=lam, power=power)
        f.aic = int(round(N.sum() / 16)) * f.mean_loglik - 2.0 * f.edf
        if best is None or f.aic > best.aic:
            best = f
    return best


# --------------------------------------------------------------------------- eval


class GridCopula:
    def __init__(self, grid: Grid, D: np.ndarray):
        self.grid = grid
        self.D = np.asarray(D, float)
        Dt = np.pad(self.D, 1, mode="edge")
        self.Dt = Dt

    def logpdf(self, uv: np.ndarray) -> np.ndarray:
        g = self.grid
        i, s = g.locate(uv[:, 0])
        j, t = g.locate(uv[:, 1])
        d = self.Dt
        val = (
            (1 - s) * ((1 - t) * d[i, j] + t * d[i, j + 1])
            + s * ((1 - t) * d[i + 1, j] + t * d[i + 1, j + 1])
        )
        return np.log(np.maximum(val, 1e-300))


def copula_from_fit(f: Fit) -> GridCopula:
    m = f.basis.grid.m
    return GridCopula(f.basis.grid, f.P / np.outer(m, m))


# --------------------------------------------------------------------------- run


class GaussianCopula:
    name = "gaussian-0.7"

    def sample(self, n, seed):
        rho = 0.7
        z = np.random.default_rng(seed).standard_normal((n, 2))
        z[:, 1] = rho * z[:, 0] + np.sqrt(1 - rho * rho) * z[:, 1]
        u = stats.norm.cdf(z)
        lc = (
            stats.multivariate_normal.logpdf(z, mean=[0, 0], cov=[[1, rho], [rho, 1]])
            - stats.norm.logpdf(z).sum(axis=1)
        )
        return np.clip(u, 1e-12, 1 - 1e-12), lc


def run(quick: bool = True, n: int = 500, q: int = 8, d_herm: int = 4,
        shape_names: list[str] | None = None):
    available = {s.name: s for s in CORE_SHAPES}
    available["gaussian-0.7"] = GaussianCopula()
    if shape_names:
        shapes = [available[name] for name in shape_names]
    else:
        shapes = CORE_SHAPES[:1] + [GaussianCopula()] if quick else CORE_SHAPES + [GaussianCopula()]
    rows = []
    for shape in shapes:
        ut, lt = shape.sample(10000, 10_000)
        u, _ = shape.sample(n, 1)
        up = av.to_pseudo_obs(u)
        row = {"shape": shape.name, "n": n}
        t0 = time.perf_counter()
        b = av.Bicop.from_data(up)
        row["atoms8"] = dict(
            kl=float(np.mean(lt - b.logpdf(ut))), edf=float(b.edf),
            fit_s=time.perf_counter() - t0,
        )
        from atomvine.experimental import FitControlsSink4, Sink4Bicop
        t0 = time.perf_counter()
        s = Sink4Bicop.from_data(up, FitControlsSink4(auto=True))
        row["sink4-auto"] = dict(
            kl=float(np.mean(lt - s.logpdf(ut))), edf=float(s.edf),
            penalty=s.penalty, fit_s=time.perf_counter() - t0,
        )
        bs = MixedBasis(q=q, d_herm=d_herm)
        N = bs.grid.counts(up)
        t0 = time.perf_counter()
        f = fit_auto(N, bs)
        dt = time.perf_counter() - t0
        kl = float(np.mean(lt - copula_from_fit(f).logpdf(ut)))
        row["atoms-hs"] = dict(
            kl=kl, edf=f.edf, penalty=f.penalty, grad_inf=f.grad_inf,
            nominal_params=bs.Ke * bs.Ke + 8, fit_s=dt,
        )
        rows.append(row)
        print(json.dumps(row), flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--q", type=int, default=8)
    ap.add_argument("--d-herm", type=int, default=4)
    ap.add_argument("--shapes", default="",
                    help="comma-separated names from the core shapes or gaussian-0.7")
    args = ap.parse_args()
    names = [x.strip() for x in args.shapes.split(",") if x.strip()] or None
    run(quick=args.quick, n=args.n, q=args.q, d_herm=args.d_herm, shape_names=names)
