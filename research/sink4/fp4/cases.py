"""True copulas for the sink4 experiments.

Benchmark cases: the eight parametric pair copulas of benchmarks/run.py and the three
Gaussian-mixture copulas of Nagler (arXiv:1603.04229, Sec. 5.1), with the parameters used in
the atomvine-hfunc benchmark set. Tuning cases: the nine copulas of benchmarks/tune_penalty.py
and two mixture copulas that are not in the benchmark.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "benchmarks"))
from run import PAIR_CASES  # noqa: E402
from tune_penalty import TRUTHS  # noqa: E402


@dataclass
class MixtureCopula:
    """Copula of a bivariate Gaussian mixture (weights, means, (var1, var2, rho) per component)."""

    name: str
    weights: np.ndarray
    means: np.ndarray
    covs: np.ndarray

    @classmethod
    def make(cls, name, weights, means, var_rho):
        covs = []
        for v1, v2, rho in var_rho:
            s12 = np.sqrt(v1 * v2) * rho
            covs.append([[v1, s12], [s12, v2]])
        return cls(name, np.array(weights, float), np.array(means, float), np.array(covs, float))

    @property
    def sds(self):
        return np.sqrt(np.stack([self.covs[:, 0, 0], self.covs[:, 1, 1]], axis=1))

    def marg_cdf(self, x, j):
        z = (x[..., None] - self.means[:, j]) / self.sds[:, j]
        return np.sum(self.weights * stats.norm.cdf(z), axis=-1)

    def marg_logpdf(self, x, j):
        z = (x[..., None] - self.means[:, j]) / self.sds[:, j]
        lp = stats.norm.logpdf(z) - np.log(self.sds[:, j]) + np.log(self.weights)
        return np.logaddexp.reduce(lp, axis=-1)

    def joint_logpdf(self, x):
        comps = [
            np.log(w) + stats.multivariate_normal(mean=mu, cov=S).logpdf(x)
            for w, mu, S in zip(self.weights, self.means, self.covs, strict=True)
        ]
        return np.logaddexp.reduce(np.column_stack(comps), axis=1)

    def sample_with_truth(self, n, seed):
        """(u, true log copula density at u)."""
        rng = np.random.default_rng(seed)
        comp = rng.choice(len(self.weights), size=n, p=self.weights)
        L = np.linalg.cholesky(self.covs)
        x = self.means[comp] + np.einsum("nij,nj->ni", L[comp], rng.standard_normal((n, 2)))
        u = np.column_stack([self.marg_cdf(x[:, 0], 0), self.marg_cdf(x[:, 1], 1)])
        lt = self.joint_logpdf(x) - self.marg_logpdf(x[:, 0], 0) - self.marg_logpdf(x[:, 1], 1)
        return np.clip(u, 1e-12, 1 - 1e-12), lt


class Parametric:
    def __init__(self, name, bicop):
        self.name, self.b = name, bicop

    def sample_with_truth(self, n, seed):
        u = self.b.sample(n, seeds=[int(seed)])
        return u, np.log(self.b.pdf(u))


# parameters as in atomvine-hfunc/benchmarks/nagler/common.py (gist tnagler/bd194a71...)
MIXTURES = {
    "mixture-I": MixtureCopula.make(
        "mixture-I", [0.5, 0.5], [[0, -1.5], [1, 1]], [(0.5, 0.5, 0.3), (0.5, 0.5, 0.8)]
    ),
    "mixture-II": MixtureCopula.make(
        "mixture-II",
        [0.4, 0.4, 0.2],
        [[0, -1], [0, 1], [2, 1]],
        [(0.5, 0.5, -0.8), (0.5, 0.5, 0.2), (0.5, 0.5, 0.8)],
    ),
    "mixture-III": MixtureCopula.make(
        "mixture-III", [0.5, 0.5], [[1, -1], [-1, 1]], [(0.5, 0.5, 0.6), (0.5, 0.5, 0.6)]
    ),
}

TUNING_MIXTURES = {
    "tune-mix-A": MixtureCopula.make(
        "tune-mix-A", [0.6, 0.4], [[-1, -0.5], [1.5, 0.5]], [(0.6, 0.4, -0.5), (0.4, 0.6, 0.5)]
    ),
    "tune-mix-B": MixtureCopula.make(
        "tune-mix-B",
        [0.3, 0.3, 0.4],
        [[-1.5, 1], [0, -1], [1.5, 1.2]],
        [(0.3, 0.5, 0.0), (0.5, 0.3, 0.7), (0.4, 0.4, -0.6)],
    ),
}


def benchmark_cases() -> dict:
    out = {name: Parametric(name, make()) for name, make in PAIR_CASES}
    out.update(MIXTURES)
    return out


def tuning_cases() -> dict:
    out = {name: Parametric(name, make()) for name, make in TRUTHS.items()}
    out.update(TUNING_MIXTURES)
    return out
