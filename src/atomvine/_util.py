from __future__ import annotations

import numpy as np


def as_unit_array(data: np.ndarray, ncols: int | None = None) -> np.ndarray:
    """Validate and return a C-contiguous float64 2-D array with entries in [0, 1]."""
    u = np.ascontiguousarray(data, dtype=np.float64)
    if u.ndim == 1 and ncols is not None and u.shape[0] == ncols:
        u = u.reshape(1, ncols)
    if u.ndim != 2:
        raise ValueError(f"expected a 2-D array, got {u.ndim} dimension(s)")
    if ncols is not None and u.shape[1] != ncols:
        raise ValueError(f"expected {ncols} columns, got {u.shape[1]}")
    if u.size:
        lo, hi = float(u.min()), float(u.max())
        if not (lo >= 0.0 and hi <= 1.0):  # also catches NaN (comparisons are false)
            if not (np.isfinite(lo) and np.isfinite(hi)):
                raise ValueError("data contains NaN or infinite values")
            raise ValueError("data must be pseudo-observations in [0, 1]")
    return u


def to_pseudo_obs(x: np.ndarray) -> np.ndarray:
    """Column-wise ranks scaled to (0, 1): rank / (n + 1). Ties get distinct ranks."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 1:
        x = x[:, None]
    n = x.shape[0]
    ranks = np.argsort(np.argsort(x, axis=0, kind="stable"), axis=0, kind="stable")
    return (ranks + 1.0) / (n + 1.0)
