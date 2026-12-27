"""Data-generating copulas for benchmarks/guarantees.py.

The Gaussian-mixture copulas are those of benchmarks/odd_shapes.py (PR #20), whose exact
log-densities give the mutual information by Monte Carlo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats
from scipy.special import logsumexp


class DGP:
    name = ""

    def sample(self, n: int, seed: int) -> np.ndarray:
        return self.sample_with_logpdf(n, seed)[0]

    def sample_with_logpdf(self, n: int, seed: int):
        raise NotImplementedError


def _clip(u):
    return np.clip(u, 1e-12, 1 - 1e-12)


class Indep(DGP):
    def sample_with_logpdf(self, n, seed):
        return np.random.default_rng(seed).random((n, 2)), np.zeros(n)

    def logpdf(self, u):
        return np.zeros(len(u))


@dataclass
class Gauss(DGP):
    rho: float

    def sample_with_logpdf(self, n, seed):
        z = np.random.default_rng(seed).standard_normal((n, 2))
        z[:, 1] = self.rho * z[:, 0] + np.sqrt(1 - self.rho**2) * z[:, 1]
        r = self.rho
        lc = -0.5 * np.log(1 - r * r) - (r * r * (z**2).sum(1) - 2 * r * z[:, 0] * z[:, 1]) / (
            2 * (1 - r * r)
        )
        return _clip(stats.norm.cdf(z)), lc

    def logpdf(self, u):
        return self.logpdf_z(stats.norm.ppf(u))

    def logpdf_z(self, z):
        r = self.rho
        return -0.5 * np.log(1 - r * r) - (r * r * (z**2).sum(1) - 2 * r * z[:, 0] * z[:, 1]) / (
            2 * (1 - r * r)
        )


def gaussian_mi(dgp: Gauss) -> float:
    return -0.5 * np.log(1 - dgp.rho**2)


def gaussian_feature_means(dgp: Gauss, features, nodes: int = 96) -> np.ndarray:
    """E_c[phi] for the Gaussian copula by piecewise Gauss-Legendre in normal scores, with
    breakpoints at the clamp (+-3.5) so that the integrand is smooth on every panel."""
    x, w = np.polynomial.legendre.leggauss(nodes)
    zs, ws = [], []
    for a, b in ((-9.0, -3.5), (-3.5, 3.5), (3.5, 9.0)):
        zs.append(0.5 * (b - a) * x + 0.5 * (a + b))
        ws.append(0.5 * (b - a) * w)
    z, w = np.concatenate(zs), np.concatenate(ws)
    Z1, Z2 = np.meshgrid(z, z, indexing="ij")
    zz = np.column_stack([Z1.ravel(), Z2.ravel()])
    dens = np.exp(dgp.logpdf_z(zz)) * stats.norm.pdf(zz).prod(1) * np.outer(w, w).ravel()
    u = np.clip(stats.norm.cdf(zz), 1e-300, 1.0)
    return dens @ features(np.ascontiguousarray(u)) / dens.sum()


@dataclass
class StudentT(DGP):
    nu: float
    rho: float

    def sample_with_logpdf(self, n, seed):
        rng = np.random.default_rng(seed)
        z = rng.standard_normal((n, 2))
        z[:, 1] = self.rho * z[:, 0] + np.sqrt(1 - self.rho**2) * z[:, 1]
        w = rng.chisquare(self.nu, n) / self.nu
        x = z / np.sqrt(w)[:, None]
        R = np.array([[1, self.rho], [self.rho, 1]])
        lc = stats.multivariate_t(np.zeros(2), R, df=self.nu).logpdf(x) - stats.t.logpdf(
            x, self.nu
        ).sum(1)
        return _clip(stats.t.cdf(x, self.nu)), lc


@dataclass
class Clayton(DGP):
    theta: float

    def sample_with_logpdf(self, n, seed):
        rng = np.random.default_rng(seed)
        u, w = rng.random(n), rng.random(n)
        t = self.theta
        v = ((w ** (-t / (1 + t)) - 1) * u ** (-t) + 1) ** (-1 / t)
        x = np.column_stack([_clip(u), _clip(v)])
        return x, self.logpdf(x)

    def logpdf(self, x):
        t, u, v = self.theta, x[:, 0], x[:, 1]
        return (
            np.log1p(t)
            - (1 + t) * (np.log(u) + np.log(v))
            - (2 + 1 / t) * np.log(u ** (-t) + v ** (-t) - 1)
        )


def _gumbel_pair(n, theta, rng):
    """Marshall-Olkin sampling with a positive stable frailty (Kanter's representation)."""
    a = 1.0 / theta
    U = rng.uniform(0, np.pi, n)
    E = rng.exponential(size=n)
    S = (np.sin(a * U) / np.sin(U) ** (1 / a)) * (np.sin((1 - a) * U) / E) ** ((1 - a) / a)
    e = rng.exponential(size=(n, 2))
    return np.exp(-((e / S[:, None]) ** a))


@dataclass
class Gumbel(DGP):
    theta: float

    def sample_with_logpdf(self, n, seed):
        return _clip(_gumbel_pair(n, self.theta, np.random.default_rng(seed))), None


@dataclass
class Khoudraji(DGP):
    """Asymmetric Gumbel C(u, v) = u^(1 - a) C_G(u^a, v): not exchangeable."""

    theta: float
    a: float

    def sample_with_logpdf(self, n, seed):
        rng = np.random.default_rng(seed)
        xy = _gumbel_pair(n, self.theta, rng)
        w = rng.random(n)
        u = np.maximum(xy[:, 0] ** (1 / self.a), w ** (1 / (1 - self.a)))
        return _clip(np.column_stack([u, xy[:, 1]])), None


@dataclass
class Mixture2(DGP):
    """Copula of a bivariate Gaussian mixture: weights (K,), means (K, 2), covariances (K, 2, 2)."""

    w: np.ndarray
    mu: np.ndarray
    cov: np.ndarray

    def _marg_logpdf(self, x, j):
        sd = np.sqrt(self.cov[:, j, j])
        lp = stats.norm.logpdf(x[:, None], self.mu[None, :, j], sd[None, :])
        return logsumexp(lp + np.log(self.w)[None, :], axis=1)

    def _marg_cdf(self, x, j):
        sd = np.sqrt(self.cov[:, j, j])
        return stats.norm.cdf(x[:, None], self.mu[None, :, j], sd[None, :]) @ self.w

    def sample_with_logpdf(self, n, seed):
        rng = np.random.default_rng(seed)
        k = rng.choice(len(self.w), size=n, p=self.w)
        L = np.linalg.cholesky(self.cov)
        xy = self.mu[k] + np.einsum("nij,nj->ni", L[k], rng.standard_normal((n, 2)))
        lp = np.stack(
            [
                stats.multivariate_normal(self.mu[i], self.cov[i]).logpdf(xy)
                for i in range(len(self.w))
            ],
            axis=1,
        )
        lj = logsumexp(lp + np.log(self.w)[None, :], axis=1)
        lc = lj - self._marg_logpdf(xy[:, 0], 0) - self._marg_logpdf(xy[:, 1], 1)
        u = np.column_stack([self._marg_cdf(xy[:, 0], 0), self._marg_cdf(xy[:, 1], 1)])
        return _clip(u), lc


def _cov(s1, s2, rho):
    return np.array([[s1 * s1, rho * s1 * s2], [rho * s1 * s2, s2 * s2]])


def _mix(comps, scale=1.0):
    w = np.array([c[0] for c in comps], float)
    return Mixture2(
        w / w.sum(),
        scale * np.array([c[1] for c in comps], float),
        np.array([_cov(*c[2]) for c in comps], float),
    )


DGPS: dict[str, DGP] = {
    "indep": Indep(),
    "t4-0.5": StudentT(4, 0.5),
    "t3-0": StudentT(3, 0.0),
    "gumbel2": Gumbel(2.0),
    "khoudraji": Khoudraji(5.0, 0.4),
    # benchmarks/odd_shapes.py (PR #20)
    "x-shape": _mix([(0.5, (0, 0), (1, 1, 0.8)), (0.5, (0, 0), (1, 1, -0.8))]),
    "bimodal-diag": _mix([(0.5, (-1.5, -1.5), (1, 1, 0.3)), (0.5, (1.5, 1.5), (1, 1, -0.3))]),
    "anti-clusters": _mix([(0.5, (-2, 2), (1, 1, 0.6)), (0.5, (2, -2), (1, 1, 0.6))]),
    "three-cluster": _mix(
        [
            (1 / 3, (-2.5, -1.5), (1, 1, 0.0)),
            (1 / 3, (2.5, -1.5), (1, 1, 0.0)),
            (1 / 3, (0, 2.5), (1, 1, 0.0)),
        ]
    ),
    "scale-mix": _mix([(0.7, (0, 0), (1, 1, 0.7)), (0.3, (0, 0), (3, 3, -0.5))]),
    "unequal-blobs": _mix([(0.85, (0, 0), (1, 1, 0.2)), (0.15, (2.2, 2.2), (0.3, 0.3, 0.9))]),
    # weaker versions for power comparisons at small n
    "x-shape-weak": _mix([(0.5, (0, 0), (1, 1, 0.6)), (0.5, (0, 0), (1, 1, -0.6))]),
    "three-cluster-weak": _mix(
        [
            (1 / 3, (-2.5, -1.5), (1, 1, 0.0)),
            (1 / 3, (2.5, -1.5), (1, 1, 0.0)),
            (1 / 3, (0, 2.5), (1, 1, 0.0)),
        ],
        scale=0.4,
    ),
}
for _r in ("0", "0.05", "0.1", "0.15", "0.2", "0.3", "0.4", "0.5", "0.7", "0.9", "0.95"):
    DGPS[f"gauss{_r}"] = Gauss(float(_r))
for _t in ("0.3", "2", "3", "10"):
    DGPS[f"clayton{_t}"] = Clayton(float(_t))
