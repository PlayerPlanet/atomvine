"""kde4: a binomial-kernel copula estimator with Sinkhorn margins (candidate C).

The binned counts N (exact in FP4, see sink4.gram_counts) are smoothed in normal-score space
by s passes of the binomial kernel [1, 2, 1] / 4 along each axis (a Gaussian kernel of
bandwidth sqrt(s / 2) node spacings; every kernel entry is an E2M1 number), and the result is
scaled to the margins m by Sinkhorn. The number of passes is chosen by leave-one-out
likelihood of the unscaled estimate. The result is a grid copula with the same evaluator as
sink4. This is the transformation kernel estimator (Geenens, Charpentier, Paindaveine 2017)
on a grid, with iterative proportional fitting for the margins.
"""

from __future__ import annotations

import numpy as np

from .grid import Grid, GridCopula
from .sink4 import sinkhorn

PASSES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48)
SELF = (2 / 3) ** 2  # mean share of an observation's own mass on a node it was binned to


def smoother(M: int, s: int) -> np.ndarray:
    """(M, M) matrix of s passes of [1, 2, 1] / 4 with reflecting ends (columns sum to 1)."""
    K1 = np.zeros((M, M))
    i = np.arange(M)
    K1[i, i] = 0.5
    K1[i[:-1], i[1:]] = 0.25
    K1[i[1:], i[:-1]] = 0.25
    K1[0, 0] += 0.25
    K1[-1, -1] += 0.25
    return np.linalg.matrix_power(K1, s)


def fit(N: np.ndarray, grid: Grid | None = None, passes=PASSES) -> tuple[GridCopula, int]:
    grid = grid or Grid()
    m = grid.m
    n16 = N.sum()
    best = (-np.inf, None, None)
    for s in passes:
        K = smoother(grid.M, s)
        sm = K @ N @ K.T
        k0 = np.outer(np.diag(K), np.diag(K))
        loo = (sm - 16 * SELF * k0) / (n16 - 16)
        ok = N > 0
        if np.any(loo[ok] <= 0):
            continue
        cv = float(np.sum(N[ok] * np.log(loo[ok] / np.outer(m, m)[ok])) / n16)
        if cv > best[0]:
            best = (cv, s, sm)
    _, s, sm = best
    sm = sm / n16 + 1e-12 * np.outer(m, m)  # keeps every node positive
    P = sinkhorn(np.log(sm), m)[0]
    return GridCopula(grid, P / np.outer(m, m)), s


def fit_data(uv: np.ndarray, grid: Grid | None = None) -> tuple[GridCopula, int]:
    grid = grid or Grid()
    return fit(grid.counts(uv), grid)
