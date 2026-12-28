"""Data-generating processes with known copula log-densities, for benchmarks.

Each generator returns (sample(n, seed) -> u, true_logpdf(u) -> array, description).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import logsumexp


@dataclass
class DGP:
    name: str
    d: int
    sample: Callable[[int, int], np.ndarray]
    logpdf: Callable[[np.ndarray], np.ndarray]
    note: str
    #: R-vine matrix (vinecopulib convention) of the generating / natural structure, when known.
    matrix: np.ndarray | None = None


def dvine_matrix(d: int) -> np.ndarray:
    """vinecopulib-convention R-vine matrix of the D-vine on the order 1..d."""
    M = np.zeros((d, d), dtype=np.int64)
    for e in range(d - 1):
        M[d - 1 - e, e] = e + 1
        for t in range(d - 1 - e):
            M[t, e] = e + 2 + t
    M[0, d - 1] = d
    return M


def _gauss_copula_logpdf(u: np.ndarray, R: np.ndarray) -> np.ndarray:
    z = stats.norm.ppf(np.clip(u, 1e-15, 1 - 1e-15))
    L = np.linalg.cholesky(R)
    sol = np.linalg.solve(L, z.T)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    return -0.5 * logdet - 0.5 * np.sum(sol**2, axis=0) + 0.5 * np.sum(z**2, axis=1)


def ar1_corr(d: int, rho: float) -> np.ndarray:
    i = np.arange(d)
    return rho ** np.abs(i[:, None] - i[None, :])


def gaussian_ar1(d: int, rho: float = 0.6) -> DGP:
    """Gaussian copula with AR(1) correlation: a simplified D-vine, the easy case."""
    R = ar1_corr(d, rho)
    L = np.linalg.cholesky(R)

    def sample(n, seed):
        z = np.random.default_rng(seed).standard_normal((n, d)) @ L.T
        return stats.norm.cdf(z)

    return DGP(
        "gauss-ar1",
        d,
        sample,
        lambda u: _gauss_copula_logpdf(u, R),
        f"Gaussian copula, AR(1) correlation rho={rho}",
        matrix=dvine_matrix(d),
    )


def gaussian_mixture(d: int, rho: float = 0.8, w: float = 0.5) -> DGP:
    """Mixture of two Gaussian copulas, AR(rho) and AR(-rho), with unit-variance components.

    Margins of both components are N(0, 1), so the latent vector has N(0, 1) margins and the
    copula density is f(z) / prod phi(z_j). Conditional copulas depend on the conditioning
    values, so this violates the simplifying assumption that every vine makes.
    """
    Rs = [ar1_corr(d, rho), ar1_corr(d, -rho)]
    Ls = [np.linalg.cholesky(R) for R in Rs]
    ws = np.array([w, 1 - w])

    def sample(n, seed):
        rng = np.random.default_rng(seed)
        comp = rng.random(n) < w
        z = rng.standard_normal((n, d))
        z = np.where(comp[:, None], z @ Ls[0].T, z @ Ls[1].T)
        return stats.norm.cdf(z)

    def logpdf(u):
        z = stats.norm.ppf(np.clip(u, 1e-15, 1 - 1e-15))
        comps = [stats.multivariate_normal(mean=np.zeros(d), cov=R).logpdf(z) for R in Rs]
        lf = logsumexp(np.column_stack(comps), axis=1, b=ws)
        return lf - np.sum(stats.norm.logpdf(z), axis=1)

    return DGP(
        "gauss-mixture",
        d,
        sample,
        logpdf,
        f"Mixture of AR({rho}) and AR(-{rho}) Gaussian copulas, weights {w}/{1 - w}",
        matrix=dvine_matrix(d),
    )


def parametric_vine(d: int, seed: int = 0) -> DGP:
    """Random R-vine with mixed parametric pair copulas (Clayton, Gumbel, Frank, Student-t,
    Joe, BB1) in random rotations, Kendall's tau in [0.2, 0.6] in tree 1 and decaying
    with the tree level. The vine is simplified, but its structure is random."""
    import pyvinecopulib as pv

    rng = np.random.default_rng(10_000 + seed)
    structure = pv.RVineStructure.sample(d, natural_order=False, seeds=[int(rng.integers(1 << 30))])
    fams = [
        pv.BicopFamily.clayton,
        pv.BicopFamily.gumbel,
        pv.BicopFamily.frank,
        pv.BicopFamily.student,
        pv.BicopFamily.joe,
        pv.BicopFamily.bb1,
    ]
    pcs = []
    for t in range(d - 1):
        row = []
        for _ in range(d - 1 - t):
            fam = fams[int(rng.integers(len(fams)))]
            tau = rng.uniform(0.2, 0.6) * 0.8**t
            rot = (
                int(rng.choice([0, 90, 180, 270]))
                if fam not in (pv.BicopFamily.frank, pv.BicopFamily.student)
                else 0
            )
            sign = -1.0 if rot in (90, 270) else 1.0
            if fam == pv.BicopFamily.student:
                b = pv.Bicop(family=fam, parameters=np.array([[np.sin(np.pi * tau / 2)], [5.0]]))
            elif fam == pv.BicopFamily.bb1:
                # BB1: tau = 1 - 2 / (delta (theta + 2)); fix delta = 1.5 and solve for theta
                delta = 1.5
                theta = max(0.05, 2.0 / (delta * (1.0 - tau)) - 2.0)
                b = pv.Bicop(family=fam, rotation=rot, parameters=np.array([[theta], [delta]]))
            else:
                b0 = pv.Bicop(family=fam)
                par = b0.tau_to_parameters(sign * tau if fam == pv.BicopFamily.frank else tau)
                b = pv.Bicop(family=fam, rotation=rot, parameters=par)
            row.append(b)
        pcs.append(row)
    vine = pv.Vinecop.from_structure(structure=structure, pair_copulas=pcs)

    def sample(n, s):
        return vine.sample(n, seeds=[int(s) + 1])

    return DGP(
        "param-vine",
        d,
        sample,
        lambda u: np.log(vine.pdf(u)),
        "Random R-vine, mixed parametric families and rotations",
        matrix=np.asarray(structure.matrix, dtype=np.int64),
    )


REGISTRY = {
    "gauss-ar1": gaussian_ar1,
    "gauss-mixture": gaussian_mixture,
    "param-vine": parametric_vine,
}
