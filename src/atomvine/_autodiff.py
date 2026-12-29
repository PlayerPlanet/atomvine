"""Shared evaluation of copula log-densities and their gradients for PPL integrations."""

from __future__ import annotations

import numpy as np

from ._bicop import Bicop
from ._vinecop import Vinecop


def copula_logpdf_grad_u(
    model: Bicop | Vinecop,
    u: np.ndarray,
    *,
    method: str = "table",
    num_threads: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Row log-densities and their gradients with respect to ``u``.

    ``Bicop`` uses its analytic pair-copula gradient; ``Vinecop`` supports the fast
    ``method="table"`` reverse pass (default) and the exact reference path
    ``method="exact"``. Returns ``(logpdf, grad_u)`` with shapes ``(n,)`` and ``(n, d)``.
    """
    if method not in ("table", "exact"):
        raise ValueError("method must be 'table' or 'exact'")
    if num_threads < 0:
        raise ValueError("num_threads must be non-negative")
    u = np.ascontiguousarray(u, dtype=np.float64)
    if isinstance(model, Bicop):
        lp, gu = model.logpdf_grad(u, wrt_theta=False)
        return np.asarray(lp, dtype=np.float64), np.asarray(gu, dtype=np.float64)
    if isinstance(model, Vinecop):
        lp, gu = model.logpdf_grad(u, num_threads=int(num_threads), method=method, wrt_theta=False)
        return np.asarray(lp, dtype=np.float64), np.asarray(gu, dtype=np.float64)
    raise TypeError("model must be an atomvine Bicop or Vinecop")
