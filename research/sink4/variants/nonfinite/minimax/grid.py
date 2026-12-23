"""Grid copulas: a bilinear density on a normal-score grid with exactly uniform margins.

Nodes sit at u_a = Phi(z_a) for equispaced z_a in [-zmax, zmax]. The density is the bilinear
interpolant (in u) of a matrix D of node values, continued as a constant on the two strips
outside the outermost nodes. With hat functions hat_a (partition of unity on [0, 1]) and their
masses m_a = int hat_a,

    c(u, v) = sum_ab D_ab hat_a(u) hat_b(v),    int c dv = sum_a hat_a(u) (D m)_a,

so the margins are exactly uniform if and only if D m = 1 and D^T m = 1, that is, if
P = diag(m) D diag(m) has row and column sums m. The h-functions are piecewise quadratic in
their argument and are inverted in closed form; one (M+2) x (M+2) table per direction is all
the state (M = 61: 32 kB in float64, against about 2.4 MB of tables for ATOMS8).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy.special import ndtr


def _finite(x: np.ndarray, what: str) -> np.ndarray:
    """x as float64, or ValueError if any entry is NaN or infinite.

    Binning cannot absorb a non-finite point: NaN sorts last in searchsorted and rint(NaN)
    casts to INT64_MIN, so the point would silently take enormous weights (and an infinite
    one is only clipped onto the outermost node). Fail loudly instead.
    """
    x = np.asarray(x, dtype=np.float64)
    bad = ~np.isfinite(x)
    if bad.any():
        kinds = [name for name, m in (("NaN", np.isnan(x)), ("inf", np.isinf(x))) if m.any()]
        raise ValueError(
            f"{what}: {int(bad.sum())} of {x.size} values are not finite ({' and '.join(kinds)}), "
            f"first at index {int(np.flatnonzero(bad)[0])}; binning them would give garbage weights"
        )
    return x


@dataclass(frozen=True)
class Grid:
    M: int = 61
    zmax: float = 3.6

    @cached_property
    def z(self) -> np.ndarray:
        return np.linspace(-self.zmax, self.zmax, self.M)

    @cached_property
    def u(self) -> np.ndarray:
        return ndtr(self.z)

    @cached_property
    def ut(self) -> np.ndarray:
        """Nodes padded with 0 and 1 (the padded nodes repeat the outermost density values)."""
        return np.concatenate([[0.0], self.u, [1.0]])

    @cached_property
    def w(self) -> np.ndarray:
        return np.diff(self.ut)

    @cached_property
    def mt(self) -> np.ndarray:
        """Trapezoid masses of the padded nodes."""
        mt = np.zeros(self.M + 2)
        mt[:-1] += self.w / 2
        mt[1:] += self.w / 2
        return mt

    @cached_property
    def m(self) -> np.ndarray:
        """Masses of the M hat functions (the outermost ones include their constant strip)."""
        m = self.mt[1:-1].copy()
        m[0] += self.mt[0]
        m[-1] += self.mt[-1]
        return m

    def locate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Interval index i (0..M) in the padded nodes and position s in [0, 1] inside it.

        Values outside [0, 1] are clipped onto the outermost strips; NaN gives NaN positions,
        which the density and the h-functions propagate.
        """
        x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
        i = np.clip(np.searchsorted(self.ut, x, side="right") - 1, 0, self.M)
        return i, (x - self.ut[i]) / self.w[i]

    def bin_quarters(
        self, x: np.ndarray, what: str = "bin_quarters"
    ) -> tuple[np.ndarray, np.ndarray]:
        """Linear binning with weights rounded to quarters.

        Returns node indices (n, 2) in 0..M-1 and integer weights (n, 2) from {0, 1, 2, 3, 4}
        that sum to 4. All weights are E2M1 numbers, so the weight matrix is exact in FP4.
        Raises ValueError on NaN or infinite x; `what` names the caller in that message.
        """
        i, s = self.locate(_finite(x, what))
        j = np.rint(4 * s).astype(np.int64)
        idx = np.stack([i - 1, i], axis=1)  # padded -> unpadded node index
        idx = np.clip(idx, 0, self.M - 1)  # the padded nodes fold onto the outermost nodes
        return idx, np.stack([4 - j, j], axis=1)

    def soft_onehot(self, x: np.ndarray) -> np.ndarray:
        """(n, M) matrix of quarter weights: two nonzeros per row, entries in {0, 1, 2, 3, 4}."""
        idx, wt = self.bin_quarters(x, what="soft_onehot")
        out = np.zeros((len(idx), self.M))
        np.add.at(out, (np.arange(len(idx))[:, None], idx), wt)
        return out

    def counts(self, uv: np.ndarray) -> np.ndarray:
        """M x M matrix of linear-binning counts in units of 1/16 (sums to 16 n). Integer.

        Raises ValueError if uv holds NaN or infinite values.
        """
        ia, wa = self.bin_quarters(uv[:, 0], what="counts")
        ib, wb = self.bin_quarters(uv[:, 1], what="counts")
        flat = (ia[:, :, None] * self.M + ib[:, None, :]).ravel()
        wt = (wa[:, :, None] * wb[:, None, :]).ravel()
        return np.bincount(flat, weights=wt, minlength=self.M * self.M).reshape(self.M, self.M)


class GridCopula:
    """Bilinear grid copula with node densities D (M x M) on `grid`."""

    def __init__(self, grid: Grid, D: np.ndarray):
        self.grid = grid
        self.D = np.asarray(D, dtype=np.float64)
        Dt = np.pad(self.D, 1, mode="edge")
        self._Dt = (Dt, Dt.T.copy())
        w = grid.w
        # cumulative trapezoid along the second argument, one table per direction
        self._cum = tuple(
            np.concatenate(
                [np.zeros((grid.M + 2, 1)), np.cumsum(w * (d[:, :-1] + d[:, 1:]) / 2, axis=1)],
                axis=1,
            )
            for d in self._Dt
        )

    # ---- checks ------------------------------------------------------------------------------
    def margin_error(self) -> float:
        m = self.grid.m
        return float(max(np.abs(self.D @ m - 1).max(), np.abs(self.D.T @ m - 1).max()))

    # ---- density -----------------------------------------------------------------------------
    def pdf(self, uv: np.ndarray) -> np.ndarray:
        g = self.grid
        i, s = g.locate(uv[:, 0])
        j, t = g.locate(uv[:, 1])
        d = self._Dt[0]
        return (1 - s) * ((1 - t) * d[i, j] + t * d[i, j + 1]) + s * (
            (1 - t) * d[i + 1, j] + t * d[i + 1, j + 1]
        )

    def logpdf(self, uv: np.ndarray) -> np.ndarray:
        return np.log(self.pdf(uv))

    # ---- h-functions -------------------------------------------------------------------------
    def _h(self, k: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        """int_0^y c(x, t) dt for k = 0 (conditioning on the first argument), swapped for k = 1."""
        g = self.grid
        d, cum = self._Dt[k], self._cum[k]
        i, s = g.locate(x)
        j, t = g.locate(y)
        c0 = (1 - s) * cum[i, j] + s * cum[i + 1, j]
        d0 = (1 - s) * d[i, j] + s * d[i + 1, j]
        d1 = (1 - s) * d[i, j + 1] + s * d[i + 1, j + 1]
        return c0 + g.w[j] * (d0 * t + (d1 - d0) * t * t / 2)

    def _hinv(self, k: int, x: np.ndarray, q: np.ndarray) -> np.ndarray:
        """y with _h(k, x, y) = q: search the interpolated cumulative row, then one quadratic.

        A NaN in x or q gives NaN: the row search of such a row compares against nothing and
        lands on the first interval, which would silently return y = 0.
        """
        g = self.grid
        d, cum = self._Dt[k], self._cum[k]
        x = np.asarray(x, dtype=np.float64)
        q = np.asarray(q, dtype=np.float64)
        nan = np.isnan(x) | np.isnan(q)
        i, s = g.locate(x)
        q = np.clip(q, 0.0, 1.0)
        row = (1 - s)[:, None] * cum[i] + s[:, None] * cum[i + 1]
        j = np.clip((row <= q[:, None]).sum(axis=1) - 1, 0, g.M)
        n = np.arange(len(j))
        d0 = (1 - s) * d[i, j] + s * d[i + 1, j]
        d1 = (1 - s) * d[i, j + 1] + s * d[i + 1, j + 1]
        rhs = np.maximum(q - row[n, j], 0.0) / g.w[j]
        # root of d0 t + (d1 - d0) t^2 / 2 = rhs in the form that stays stable as d1 -> d0
        disc = np.sqrt(np.maximum(d0 * d0 + 2 * (d1 - d0) * rhs, 0.0))
        den = d0 + disc
        t = np.where(den > 0, 2 * rhs / np.where(den > 0, den, 1.0), 0.0)
        # the finite rows are the untouched arithmetic above, only the NaN rows are replaced
        return np.where(nan, np.nan, g.ut[j] + g.w[j] * np.clip(t, 0.0, 1.0))

    def hfunc1(self, uv: np.ndarray) -> np.ndarray:
        """P(V <= v | U = u)."""
        return self._h(0, uv[:, 0], uv[:, 1])

    def hfunc2(self, uv: np.ndarray) -> np.ndarray:
        """P(U <= u | V = v)."""
        return self._h(1, uv[:, 1], uv[:, 0])

    def hinv1(self, uq: np.ndarray) -> np.ndarray:
        """v with hfunc1(u, v) = q for rows (u, q)."""
        return self._hinv(0, uq[:, 0], uq[:, 1])

    def hinv2(self, qv: np.ndarray) -> np.ndarray:
        """u with hfunc2(u, v) = q for rows (q, v)."""
        return self._hinv(1, qv[:, 1], qv[:, 0])

    def sample(self, n: int, seed: int = 0) -> np.ndarray:
        r = np.random.default_rng(seed).random((n, 2))
        return np.column_stack([r[:, 0], self.hinv1(r)])
