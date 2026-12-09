"""NumPy float64 reference implementation used by tests and debugging.

This is the CPU twin of the batched Torch path in :mod:`atomvine.gpu._torch`.
It intentionally uses simple loops and full float64 precision; it is not on the
fast path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._model import (
    NATOM,
    P0,
    PF,
    REFL,
    RIDGE,
    ZCLIP,
    Model,
    default_model,
    hermite,
    norm_quantile,
)
from ._types import PairFitOptions


@dataclass(frozen=True)
class ReferenceFit:
    parameters: np.ndarray
    log_normalizer: float
    mean_loglik: float
    edf: float
    iterations: int
    failed: bool
    ridge: np.ndarray


def rank_columns(u: np.ndarray) -> np.ndarray:
    """Rank columns with the same 32-bit quantised key as the C++ ``radix_rank``."""
    u = np.asarray(u, dtype=np.float64)
    q = (np.clip(u, 0.0, 1.0 - 1e-12) * 4294967296.0).astype(np.int64)
    perm = np.argsort(q, axis=0, kind="stable")
    ranks = np.empty_like(perm)
    np.put_along_axis(ranks, perm, np.arange(u.shape[0])[:, None], axis=0)
    return ranks.T.copy()


def pseudo_values(n: int) -> tuple[np.ndarray, np.ndarray]:
    """The shared ``u = (i + 1) / (n + 1)`` and clipped normal-score grid."""
    u_of = (np.arange(n) + 1.0) / (n + 1.0)
    z_of = np.clip(norm_quantile(u_of), -ZCLIP, ZCLIP)
    return u_of, z_of


def statistics_from_ranks(
    ranks: np.ndarray,
    u: int,
    v: int,
    model: Model | None = None,
    n: int | None = None,
    u_of: np.ndarray | None = None,
    z_of: np.ndarray | None = None,
) -> np.ndarray:
    """Sufficient statistics ``mhat`` of one pair, in float64."""
    model = model or default_model()
    n = int(n if n is not None else ranks.shape[1])
    if u_of is None or z_of is None:
        u_of, z_of = pseudo_values(n)

    ra, rb = ranks[u], ranks[v]
    zu = np.clip(z_of[ra], -ZCLIP, ZCLIP)
    zv = np.clip(z_of[rb], -ZCLIP, ZCLIP)
    ui = u_of[ra]
    vi = u_of[rb]

    hu = hermite(zu)
    hv = hermite(zv)
    gram = hu.T @ hv
    mhat = np.zeros(PF)
    for p in range(P0):
        mhat[p] = gram[model.ij[p], model.ik[p]] / n

    cu0 = np.clip(ui, model.ulo, model.uhi)
    cu1 = np.clip(1.0 - ui, model.ulo, model.uhi)
    cv0 = np.clip(vi, model.ulo, model.uhi)
    cv1 = np.clip(1.0 - vi, model.ulo, model.uhi)
    luu, l1u = np.log(cu0), np.log(cu1)
    luv, l1v = np.log(cv0), np.log(cv1)
    llu0, llu1 = np.log(-luu), np.log(-l1u)
    llv0, llv1 = np.log(-luv), np.log(-l1v)

    for a8 in range(NATOM):
        rr, rc = REFL[a8 % 4]
        lu_ = l1u if rr else luu
        lv_ = l1v if rc else luv
        if a8 < 4:
            cu_ = cu1 if rr else cu0
            cv_ = cv1 if rc else cv0
            arg = 1.0 / (cu_ * cu_) + 1.0 / (cv_ * cv_) - 1.0
            acc = np.sum(math.log(3.0) - 3.0 * (lu_ + lv_) - 2.5 * np.log(arg))
        else:
            lx_ = llu1 if rr else llu0
            ly_ = llv1 if rc else llv0
            xx, yy = -lu_, -lv_
            a2 = xx * xx + yy * yy
            aa = np.sqrt(a2)
            acc = np.sum(-aa - lu_ - lv_ - 1.5 * np.log(a2) + lx_ + ly_ + np.log(aa + 1.0))
        mhat[P0 + a8] = (acc / n - model.amu[a8]) / model.asd[a8]
    return mhat


def statistics(
    u: np.ndarray,
    a: int,
    b: int,
    model: Model | None = None,
) -> np.ndarray:
    """Sufficient statistics of columns ``a`` and ``b`` of ``u``."""
    u = np.asarray(u, dtype=np.float64)
    return statistics_from_ranks(rank_columns(u), a, b, model, n=u.shape[0])


def fit(
    mhat: np.ndarray,
    n: int,
    model: Model | None = None,
    options: PairFitOptions | None = None,
    *,
    max_line_search: int = 30,
) -> ReferenceFit:
    """Penalised Newton fit from sufficient statistics, mirroring ``pair.cpp``."""
    model = model or default_model()
    options = options or PairFitOptions()
    mhat = np.asarray(mhat, dtype=np.float64)
    if mhat.shape != (PF,):
        raise ValueError(f"mhat must have shape ({PF},), got {mhat.shape}")

    ridge = np.full(PF, RIDGE)
    if options.penalty > 0.0:
        scale = options.penalty / n
        ridge[:P0] += scale * (model.ij + model.ik).astype(np.float64) ** options.penalty_power
        ridge[P0:] += scale * options.atom_weight

    phi, weights = model.Phi, model.W

    def objective(theta: np.ndarray) -> tuple[float, float, np.ndarray]:
        s = phi @ theta
        mx = float(s.max())
        e = np.exp(s - mx) * weights
        z = float(e.sum())
        a = math.log(z) + mx
        f = a - float(theta @ mhat) + float((ridge * theta * theta).sum())
        return f, a, e / z

    theta = np.zeros(PF)
    f0, a, e = objective(theta)
    iterations = 0
    failed = False
    for _ in range(options.max_iter):
        mu = phi.T @ e
        grad = mu - mhat + 2.0 * ridge * theta
        if np.abs(grad).max() < options.grad_tol:
            break
        as_ = np.sqrt(np.maximum(e, 0.0))[:, None] * phi
        hess = as_.T @ as_ - np.outer(mu, mu)
        hess[np.diag_indices(PF)] += 2.0 * ridge + 1e-10
        try:
            chol = np.linalg.cholesky(hess)
        except np.linalg.LinAlgError:
            failed = True
            break
        step = np.linalg.solve(chol.T, np.linalg.solve(chol, grad))
        tls = 1.0
        f_prev = f0
        improved = False
        for _ in range(max_line_search):
            theta_new = theta - tls * step
            f1, a1, e1 = objective(theta_new)
            if f1 <= f0:
                f0, a, e = f1, a1, e1
                improved = True
                break
            tls *= 0.5
        if not improved:
            f0, a, e = objective(theta)
            break
        theta = theta_new
        iterations += 1
        if f_prev - f0 < 1e-14 * (1.0 + abs(f0)):
            break

    mu = phi.T @ e
    as_ = np.sqrt(np.maximum(e, 0.0))[:, None] * phi
    hess = as_.T @ as_ - np.outer(mu, mu)
    hess[np.diag_indices(PF)] += 2.0 * ridge + 1e-10
    try:
        inv_diag = np.diag(np.linalg.inv(hess))
        edf = float(np.sum(1.0 - 2.0 * ridge * inv_diag))
    except np.linalg.LinAlgError:
        edf = float(PF)
        failed = True

    mean_loglik = float(theta @ mhat - a)
    return ReferenceFit(theta, a, mean_loglik, edf, iterations, failed, ridge)


__all__ = [
    "ReferenceFit",
    "fit",
    "pseudo_values",
    "rank_columns",
    "statistics",
    "statistics_from_ranks",
]
