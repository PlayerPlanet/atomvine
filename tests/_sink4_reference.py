"""Reference numpy implementation of sink4 for the parity tests (test-only helper).

A verbatim excerpt of the recovered research prototype, branch ``research/sink4``
(commit 61cc5b9), files ``research/sink4/fp4/grid.py`` and ``research/sink4/fp4/sink4.py``:
the FP64 code path only. Removed: the FP4 emulation (``Arith``, ``_mm3``,
``_FeedbackGradient``, ``gram_counts``, ``soft_onehot``) and the branches that use it. Every
line kept is unchanged apart from formatting, and on the test data it reproduces the full
prototype bit for bit. Needs scipy (a test dependency).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
import scipy.linalg as sla
from scipy.special import ndtr

BUMP = np.array([1.0, 4.0, 6.0, 4.0, 1.0])
CLIP = 3.5
CANDIDATES = ((3.0, 4.0), (3.0, 3.0), (1.0, 3.0), (3.0, 2.0), (1.0, 2.0), (0.3, 2.0))


# ---- grid.py ----------------------------------------------------------------------------------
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
        return np.concatenate([[0.0], self.u, [1.0]])

    @cached_property
    def w(self) -> np.ndarray:
        return np.diff(self.ut)

    @cached_property
    def mt(self) -> np.ndarray:
        mt = np.zeros(self.M + 2)
        mt[:-1] += self.w / 2
        mt[1:] += self.w / 2
        return mt

    @cached_property
    def m(self) -> np.ndarray:
        m = self.mt[1:-1].copy()
        m[0] += self.mt[0]
        m[-1] += self.mt[-1]
        return m

    def locate(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
        i = np.clip(np.searchsorted(self.ut, x, side="right") - 1, 0, self.M)
        return i, (x - self.ut[i]) / self.w[i]

    def bin_quarters(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        i, s = self.locate(x)
        j = np.rint(4 * s).astype(np.int64)
        idx = np.stack([i - 1, i], axis=1)
        idx = np.clip(idx, 0, self.M - 1)
        return idx, np.stack([4 - j, j], axis=1)

    def counts(self, uv: np.ndarray) -> np.ndarray:
        ia, wa = self.bin_quarters(uv[:, 0])
        ib, wb = self.bin_quarters(uv[:, 1])
        flat = (ia[:, :, None] * self.M + ib[:, None, :]).ravel()
        wt = (wa[:, :, None] * wb[:, None, :]).ravel()
        return np.bincount(flat, weights=wt, minlength=self.M * self.M).reshape(self.M, self.M)


class GridCopula:
    def __init__(self, grid: Grid, D: np.ndarray):
        self.grid = grid
        self.D = np.asarray(D, dtype=np.float64)
        Dt = np.pad(self.D, 1, mode="edge")
        self._Dt = (Dt, Dt.T.copy())
        w = grid.w
        self._cum = tuple(
            np.concatenate(
                [np.zeros((grid.M + 2, 1)), np.cumsum(w * (d[:, :-1] + d[:, 1:]) / 2, axis=1)],
                axis=1,
            )
            for d in self._Dt
        )

    def pdf(self, uv: np.ndarray) -> np.ndarray:
        g = self.grid
        i, s = g.locate(uv[:, 0])
        j, t = g.locate(uv[:, 1])
        d = self._Dt[0]
        return (1 - s) * ((1 - t) * d[i, j] + t * d[i, j + 1]) + s * (
            (1 - t) * d[i + 1, j] + t * d[i + 1, j + 1]
        )

    def _h(self, k: int, x: np.ndarray, y: np.ndarray) -> np.ndarray:
        g = self.grid
        d, cum = self._Dt[k], self._cum[k]
        i, s = g.locate(x)
        j, t = g.locate(y)
        c0 = (1 - s) * cum[i, j] + s * cum[i + 1, j]
        d0 = (1 - s) * d[i, j] + s * d[i + 1, j]
        d1 = (1 - s) * d[i, j + 1] + s * d[i + 1, j + 1]
        return c0 + g.w[j] * (d0 * t + (d1 - d0) * t * t / 2)

    def _hinv(self, k: int, x: np.ndarray, q: np.ndarray) -> np.ndarray:
        g = self.grid
        d, cum = self._Dt[k], self._cum[k]
        i, s = g.locate(x)
        q = np.clip(np.asarray(q, dtype=np.float64), 0.0, 1.0)
        row = (1 - s)[:, None] * cum[i] + s[:, None] * cum[i + 1]
        j = np.clip((row <= q[:, None]).sum(axis=1) - 1, 0, g.M)
        n = np.arange(len(j))
        d0 = (1 - s) * d[i, j] + s * d[i + 1, j]
        d1 = (1 - s) * d[i, j + 1] + s * d[i + 1, j + 1]
        rhs = np.maximum(q - row[n, j], 0.0) / g.w[j]
        disc = np.sqrt(np.maximum(d0 * d0 + 2 * (d1 - d0) * rhs, 0.0))
        den = d0 + disc
        t = np.where(den > 0, 2 * rhs / np.where(den > 0, den, 1.0), 0.0)
        return g.ut[j] + g.w[j] * np.clip(t, 0.0, 1.0)

    def hfunc1(self, uv: np.ndarray) -> np.ndarray:
        return self._h(0, uv[:, 0], uv[:, 1])

    def hfunc2(self, uv: np.ndarray) -> np.ndarray:
        return self._h(1, uv[:, 1], uv[:, 0])

    def hinv1(self, uq: np.ndarray) -> np.ndarray:
        return self._hinv(0, uq[:, 0], uq[:, 1])

    def hinv2(self, qv: np.ndarray) -> np.ndarray:
        return self._hinv(1, qv[:, 1], qv[:, 0])


# ---- sink4.py ---------------------------------------------------------------------------------
def bump_matrix(M: int) -> np.ndarray:
    assert M % 2 == 1
    centres = np.arange(-1, M + 1, 2)
    B = np.zeros((len(centres), M))
    for k, c in enumerate(centres):
        for off, val in zip(range(-2, 3), BUMP, strict=True):
            if 0 <= c + off < M:
                B[k, c + off] = val
    return B


def _clayton2_logpdf(u, v):
    return np.log(3.0) - 3.0 * np.log(u * v) - 2.5 * np.log(u**-2 + v**-2 - 1.0)


def _gumbel2_logpdf(u, v):
    x, y = -np.log(u), -np.log(v)
    t = x * x + y * y
    r = np.sqrt(t)
    return -r + x + y + np.log(x * y) - np.log(t) + np.log1p(1.0 / r)


@dataclass(frozen=True)
class Basis:
    grid: Grid
    Ke: int = 12

    @cached_property
    def B(self) -> np.ndarray:
        return bump_matrix(self.grid.M) / 8.0

    @cached_property
    def _dr(self) -> tuple[np.ndarray, np.ndarray]:
        g, B = self.grid, self.B
        G0 = (B * g.m) @ B.T
        dz = g.z[1] - g.z[0]
        dB = np.diff(B, axis=1) / dz
        wmid = (g.m[:-1] + g.m[1:]) / 2
        Om = (dB * wmid) @ dB.T
        rho, C = sla.eigh(Om, G0)
        return rho, C

    @cached_property
    def rho(self) -> np.ndarray:
        return self._dr[0][1 : self.Ke + 1]

    @cached_property
    def T(self) -> np.ndarray:
        return self._dr[1][:, 1 : self.Ke + 1].T.copy()

    @cached_property
    def E(self) -> np.ndarray:
        return self.T @ self.B

    @cached_property
    def EE(self) -> np.ndarray:
        E = self.E
        return (E[:, None, :] * E[None, :, :]).reshape(self.Ke * self.Ke, -1)

    @cached_property
    def atoms(self) -> np.ndarray:
        g = self.grid
        lo, hi = ndtr(-CLIP), ndtr(CLIP)
        uc = np.clip(g.u, lo, hi)
        U, V = np.meshgrid(uc, uc, indexing="ij")
        out = []
        for f in (_clayton2_logpdf, _gumbel2_logpdf):
            for a, b in ((U, V), (1 - U, 1 - V), (U, 1 - V), (1 - U, V)):
                x = f(a, b)
                mu = g.m @ x @ g.m
                sd = np.sqrt(g.m @ (x - mu) ** 2 @ g.m)
                out.append((x - mu) / sd)
        return np.array(out)

    @cached_property
    def atoms_flat(self) -> np.ndarray:
        return self.atoms.reshape(8, -1)


@lru_cache(maxsize=8)
def basis(M: int = 61, zmax: float = 3.6, Ke: int = 12) -> Basis:
    return Basis(Grid(M, zmax), Ke)


@dataclass
class Fit:
    basis: Basis
    theta: np.ndarray
    gamma: np.ndarray
    P: np.ndarray
    objective: float
    grad_inf: float
    iterations: int
    sinkhorn_sweeps: int
    edf: float
    n: int
    mean_loglik: float
    penalty: tuple = ()
    aic: float = float("nan")

    @property
    def copula(self) -> GridCopula:
        m = self.basis.grid.m
        return GridCopula(self.basis.grid, self.P / np.outer(m, m))


def sinkhorn(S: np.ndarray, m: np.ndarray, b: np.ndarray | None = None, tol=1e-11, maxit=200):
    shift = S.max()
    Kmat = np.exp(S - shift)
    b = np.ones_like(m) if b is None else b
    a = m / (Kmat @ b)
    for it in range(1, maxit + 1):  # noqa: B007
        b = m / (Kmat.T @ a)
        a = m / (Kmat @ b)
        P = a[:, None] * Kmat * b[None, :]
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
            f2 = a2 @ (Kmat @ b2) - m @ np.log(a2) - m @ np.log(b2)
            if np.isfinite(f2) and f2 <= f0:
                a, b = a2, b2
                break
            t /= 2
    else:
        P = a[:, None] * Kmat * b[None, :]
    return P, a, b, shift, it


def penalty(bs: Basis, n: int, lam: float, q: float, eps: float = 1e-6):
    r_theta = eps + (lam / n) * (bs.rho[:, None] + bs.rho[None, :]) ** q
    r_gamma = np.full(8, eps + lam / n)
    return r_theta, r_gamma


def fit(
    N: np.ndarray,
    bs: Basis | None = None,
    lam: float = 3.0,
    q: float = 4.0,
    atoms: bool = True,
    tol: float = 1e-7,
    maxit: int = 60,
) -> Fit:
    bs = bs or basis()
    g = bs.grid
    m, E, Ke = g.m, bs.E, bs.Ke
    Fk = bs.atoms
    n = int(round(N.sum() / 16))
    nu = N / N.sum()
    r_theta, r_gamma = penalty(bs, n, lam, q)
    if not atoms:
        r_gamma = np.full(8, 1e12)
    r = np.concatenate([r_theta.ravel(), r_gamma])

    t_data = E @ nu @ E.T
    a_data = bs.atoms_flat @ nu.ravel()
    lin = np.concatenate([t_data.ravel(), a_data])

    phi = np.zeros(Ke * Ke + 8)
    state = {"b": None, "sweeps": 0}

    def model(phi):
        theta, gamma = phi[: Ke * Ke].reshape(Ke, Ke), phi[Ke * Ke :]
        S = E.T @ theta @ E + np.tensordot(gamma, Fk, axes=1)
        P, a, b, shift, it = sinkhorn(S, m, state["b"])
        state["sweeps"] += it
        obj = lin @ phi + m @ np.log(a) + m @ np.log(b) - shift - r @ phi**2
        return P, b, obj

    def gradient(P, phi):
        gt = E @ P @ E.T
        ga = bs.atoms_flat @ P.ravel()
        return lin - np.concatenate([gt.ravel(), ga]) - 2 * r * phi

    def hessian(P):
        EE = bs.EE
        X = EE @ P @ EE.T
        Htt = X.reshape(Ke, Ke, Ke, Ke).transpose(0, 2, 1, 3).reshape(Ke * Ke, Ke * Ke)
        PF = P[None] * Fk
        Hta = np.einsum("ia,kab,jb->ijk", E, PF, E).reshape(Ke * Ke, 8)
        Haa = PF.reshape(8, -1) @ bs.atoms_flat.T
        H = np.block([[Htt, Hta], [Hta.T, Haa]])
        PE = P @ E.T
        EP = E @ P
        c_row = (E[:, None, :] * PE.T[None, :, :]).reshape(Ke * Ke, -1)
        c_col = (EP[:, None, :] * E[None, :, :]).reshape(Ke * Ke, -1)
        C = np.block([[c_row, c_col], [PF.sum(axis=2), PF.sum(axis=1)]])
        Mm = np.block([[np.diag(P.sum(axis=1)), P], [P.T, np.diag(P.sum(axis=0))]])
        H = H - C @ np.linalg.pinv(Mm, hermitian=True) @ C.T
        return (H + H.T) / 2

    P, b, obj = model(phi)
    state["b"] = b
    its = 0
    for _ in range(maxit):
        gr = gradient(P, phi)
        if np.abs(gr).max() < tol:
            break
        its += 1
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
        phi, P, obj = phi + t * step, P2, obj2
        state["b"] = b2

    g64 = gradient(P, phi)
    H = hessian(P)
    edf = float(np.trace(np.linalg.solve(H + 2 * np.diag(r), H)))
    return Fit(
        bs, phi[: Ke * Ke].reshape(Ke, Ke), phi[Ke * Ke :], P, float(obj),
        float(np.abs(g64).max()), its, state["sweeps"], edf, n,
        float(obj + r @ phi**2 - 2 * m @ np.log(m)),
    )  # fmt: skip


def fit_auto(N: np.ndarray, bs: Basis | None = None, aic_weight: float = 2.0, **kw) -> Fit:
    best = None
    for lam, q in CANDIDATES:
        f = fit(N, bs, lam=lam, q=q, **kw)
        f.penalty = (lam, q)
        f.aic = f.n * f.mean_loglik - aic_weight * f.edf
        if best is None or f.aic > best.aic:
            best = f
    return best
