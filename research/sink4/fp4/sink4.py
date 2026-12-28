"""sink4: a Sinkhorn-normalised minimum-information pair copula on an FP4-exact substrate.

Model. On the grid of `grid.py` (M nodes, hat masses m), the node probabilities are

    P_ab = exp(alpha_a + beta_b + S_ab),    S = E^T Theta E + sum_k gamma_k F_k,

where E (Ke x M) is a smoothness-ordered orthonormal basis of a spline space, F_k are the eight
tail atoms of ATOMS8 evaluated at the nodes, and alpha, beta are the Sinkhorn potentials that
give P the row and column sums m. The density is the bilinear interpolant of
D = P / (m m^T), a grid copula with exactly uniform margins and closed-form h-functions.
This is the minimum-information copula (Bedford, Daneshkhah, Wilson 2016) for the
interaction moments E[e_i(U) e_j(V)] and E[F_k], discretised on the grid.

FP4 substrate.
  * The spline space is spanned by K binomial bumps [1, 4, 6, 4, 1] / 8 on a stride of two
    nodes. Their values and the quarter weights of linear binning are E2M1 numbers, so the
    sufficient statistics of every pair of columns come from one FP4 Gram GEMM whose FP32
    accumulation is exact (integers below 2^24).
  * The fit sees the data only through N (M x M binned counts). The gradient is
    E (N/n - P) E^T, and the Hessian is a pair of small GEMMs EE P EE^T (tensor structure)
    minus a margin correction. Measured in `bench.py fp4`:
      - the Hessian only preconditions Newton's method, so FP4 curvature does not move the
        optimum, but it needs 2-3 split planes per operand to keep Newton's rate;
      - an FP4 gradient with one plane is biased (about 1e-3 nats of objective); FP32, a
        few FP64 polish steps, or error feedback (`_FeedbackGradient`, one plane per
        iteration) recover the FP64 optimum;
      - any parameters, including ones rounded to FP4, give exactly uniform margins.

Fitting. Penalised Newton on phi = (Theta, gamma) with the Sinkhorn potentials profiled out:

    F(phi) = <N/n, S> + <m, alpha + beta> - sum_p r_p phi_p^2,
    r_ij = eps + (lam / n) (rho_i + rho_j)^q,   r_atom = eps + lam / n,

where rho_i is the roughness eigenvalue of basis function i (rho_i ~ i, as the degree of a
Hermite polynomial), mirroring the degree-weighted prior of ATOMS8. F is concave.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property, lru_cache

import numpy as np
import scipy.linalg as sla
from scipy.special import ndtr

from . import fp4
from .grid import Grid, GridCopula

BUMP = np.array([1.0, 4.0, 6.0, 4.0, 1.0])  # binomial kernel; every entry is an E2M1 number
CLIP = 3.5


def bump_matrix(M: int) -> np.ndarray:
    """(K, M) integer matrix of binomial bumps centred on the odd positions -1, 1, ..., M.

    M must be odd. Every column sums to 8 (partition of unity) and every entry is in
    {0, 1, 4, 6}.
    """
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
    """Everything that is fixed for a grid: computed once per process."""

    grid: Grid
    Ke: int = 12

    @cached_property
    def B(self) -> np.ndarray:
        return bump_matrix(self.grid.M) / 8.0

    @cached_property
    def _dr(self) -> tuple[np.ndarray, np.ndarray]:
        """Demmler-Reinsch basis of the bump space: G-orthonormal, diagonal roughness."""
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
        """(Ke, K) coefficients of the basis functions in the bumps (the constant is dropped)."""
        return self._dr[1][:, 1 : self.Ke + 1].T.copy()

    @cached_property
    def E(self) -> np.ndarray:
        """(Ke, M): E diag(m) E^T = I and E m = 0."""
        return self.T @ self.B

    @cached_property
    def EE(self) -> np.ndarray:
        """(Ke^2, M) products e_i(a) e_k(a), row index i * Ke + k."""
        E = self.E
        return (E[:, None, :] * E[None, :, :]).reshape(self.Ke * self.Ke, -1)

    @cached_property
    def atoms(self) -> np.ndarray:
        """(8, M, M) tail atoms at the nodes, mean 0 and variance 1 under independence."""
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


@dataclass(frozen=True)
class Arith:
    """Arithmetic of the two GEMM families of a fit.

    grad / hess: "fp64", "fp32", "nvfp4" or "mxfp4" for the operands of the model part of the
    gradient (B P B^T) and of the Hessian (EE P EE^T). planes: residual split planes of every
    inexact operand. stochastic: unbiased stochastic rounding instead of round-to-nearest.
    polish: Newton iterations with an fp64 gradient after the main loop (refinement).
    feedback: quantise what the FP4 running copy of P still misses instead of P itself, so the
    gradient error contracts from one Newton iteration to the next (one plane per iteration).
    schur: the exact Hessian of the profiled objective subtracts the part of the feature
    covariance explained by the margins (a Schur complement, computed in fp64 from P). Without
    it the Hessian is the plain second-moment matrix, which is larger in the Loewner order.
    """

    grad: str = "fp64"
    hess: str = "fp64"
    grad_planes: int = 1
    hess_planes: int = 1
    stochastic: bool = False
    polish: int = 0
    seed: int = 0
    feedback: bool = False  # error feedback for the FP4 gradient (see _FeedbackGradient)
    schur: bool = True  # False: skip the margin correction of the Hessian (a majoriser)


@dataclass
class Fit:
    basis: Basis
    theta: np.ndarray  # (Ke, Ke)
    gamma: np.ndarray  # (8,)
    P: np.ndarray  # (M, M)
    objective: float
    grad_inf: float  # max |gradient| in fp64 at the returned parameters
    iterations: int
    sinkhorn_sweeps: int
    edf: float
    n: int
    mean_loglik: float  # mean log-probability of the binned data relative to independence
    penalty: tuple = ()
    aic: float = float("nan")

    @property
    def copula(self) -> GridCopula:
        m = self.basis.grid.m
        return GridCopula(self.basis.grid, self.P / np.outer(m, m))


def sinkhorn(S: np.ndarray, m: np.ndarray, b: np.ndarray | None = None, tol=1e-11, maxit=200):
    """Scale exp(S) to row and column sums m. Returns (P, a, b, shift, iterations).

    P = a exp(S - shift) b. Each iteration is one Sinkhorn sweep followed by one damped Newton
    step on the dual potentials (Sinkhorn-Newton, arXiv:1710.06635): plain sweeps converge
    linearly and need thousands of iterations for sharp kernels, Newton converges
    quadratically. The Newton system is reduced to an M x M solve. The loop stops when both
    margins are within a relative `tol` of m.
    """
    shift = S.max()
    Kmat = np.exp(S - shift)
    b = np.ones_like(m) if b is None else b
    a = m / (Kmat @ b)
    for it in range(1, maxit + 1):  # noqa: B007
        b = m / (Kmat.T @ a)
        a = m / (Kmat @ b)
        P = a[:, None] * Kmat * b[None, :]
        c = P.sum(axis=0)  # rows are exact after the half-sweep for a
        gc = m - c
        if not np.all(np.isfinite(c)):
            break  # overflow: the caller's line search rejects this point
        if np.abs(gc / m).max() <= tol:
            break
        # Newton step for min sum(P) - <m, alpha + beta>; rows are at their target, so only
        # the column residual drives it. Schur complement on the row block:
        r = P.sum(axis=1)
        A = np.diag(c) - P.T @ (P / r[:, None])
        A += np.outer(c, c) / c.sum()  # fixes the gauge direction (alpha + t, beta - t)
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


def _mm3(A, X, Bt, fmt, planes, rng, a_exact=False, b_exact=False):
    """A @ X @ Bt as two emulated GEMMs with FP32 accumulation; the intermediate is requantised.

    a_exact / b_exact mark fixed operands that are FP4 numbers by construction (the bump
    matrix) and are therefore passed through unquantised.
    """
    if fmt == "fp64":
        return A @ X @ Bt
    if fmt == "fp32":
        f = np.float32
        return (A.astype(f) @ X.astype(f) @ Bt.astype(f)).astype(np.float64)

    def planes_of(x, axis, exact):
        if exact:
            return [x.astype(np.float32)]
        return fp4.split(x, planes, fmt, axis, rng)

    Y = np.zeros((A.shape[0], X.shape[1]), dtype=np.float32)
    for qa in planes_of(A, -1, a_exact):
        for qx in planes_of(X, -2, False):
            Y += qa @ qx
    Z = np.zeros((A.shape[0], Bt.shape[1]), dtype=np.float32)
    for qy in planes_of(Y.astype(np.float64), -1, False):
        for qb in planes_of(Bt, -2, b_exact):
            Z += qy @ qb
    return Z.astype(np.float64)


class _FeedbackGradient:
    """B P B^T by FP4 GEMMs with error feedback across Newton iterations.

    A running FP32 copy P_hat of P is kept. Each call quantises only the residual P - P_hat
    to one FP4 plane, adds it to P_hat and adds its GEMM to an FP32 accumulator. The same is
    done for the intermediate Y = B P_hat of the second GEMM. The error of the accumulated
    product is the rounding error of the last residual, about 1/6 of (the change of P in this
    iteration + the previous error), so it vanishes at a linear rate as Newton converges: a
    split representation whose planes are spread over the iterations, at the price of one
    FP4 GEMM pair per iteration (cf. error feedback for compressed gradients and
    sigma-delta quantisation).
    """

    def __init__(self, B: np.ndarray, fmt: str, rng):
        self.B32, self.fmt, self.rng = B.astype(np.float32), fmt, rng
        K, M = B.shape
        self.P_hat = np.zeros((M, M), dtype=np.float32)
        self.Y = np.zeros((K, M), dtype=np.float32)  # B @ P_hat, accumulated in FP32
        self.Y_hat = np.zeros((K, M), dtype=np.float32)
        self.G = np.zeros((K, K), dtype=np.float32)  # Y_hat @ B^T, accumulated in FP32

    def __call__(self, P: np.ndarray) -> np.ndarray:
        dP = fp4.roundtrip(P - self.P_hat.astype(np.float64), self.fmt, -2, self.rng)
        self.P_hat += dP
        self.Y += self.B32 @ dP
        dY = fp4.roundtrip((self.Y - self.Y_hat).astype(np.float64), self.fmt, -1, self.rng)
        self.Y_hat += dY
        self.G += dY @ self.B32.T
        return self.G.astype(np.float64)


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
    arith: Arith = Arith(),  # noqa: B008
    tol: float = 1e-7,
    maxit: int = 60,
) -> Fit:
    """Fit sink4 to an M x M matrix of binned counts (any positive scale; see Grid.counts)."""
    bs = bs or basis()
    g = bs.grid
    m, E, Ke, B, T = g.m, bs.E, bs.Ke, bs.B, bs.T
    Fk = bs.atoms
    n = int(round(N.sum() / 16))
    nu = N / N.sum()
    rng = np.random.default_rng(arith.seed) if arith.stochastic else None
    r_theta, r_gamma = penalty(bs, n, lam, q)
    if not atoms:
        r_gamma = np.full(8, 1e12)  # pins gamma at zero
    r = np.concatenate([r_theta.ravel(), r_gamma])

    # data part of the gradient: fixed for the whole fit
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

    fb = _FeedbackGradient(B, arith.grad, rng) if arith.feedback else None

    def gradient(P, phi, fmt, planes):
        if fmt == "fp64":
            gt = E @ P @ E.T
        elif fb is not None:
            gt = T @ fb(P) @ T.T
        else:
            # B is exact in FP4; P and the intermediate are quantised
            gt = T @ _mm3(B, P, B.T, fmt, planes, rng, a_exact=True, b_exact=True) @ T.T
        ga = bs.atoms_flat @ P.ravel()
        return lin - np.concatenate([gt.ravel(), ga]) - 2 * r * phi

    def hessian(P, fmt, planes):
        EE = bs.EE
        X = _mm3(EE, P, EE.T, fmt, planes, rng)
        Htt = X.reshape(Ke, Ke, Ke, Ke).transpose(0, 2, 1, 3).reshape(Ke * Ke, Ke * Ke)
        PF = P[None] * Fk
        Hta = np.einsum("ia,kab,jb->ijk", E, PF, E).reshape(Ke * Ke, 8)
        Haa = PF.reshape(8, -1) @ bs.atoms_flat.T
        H = np.block([[Htt, Hta], [Hta.T, Haa]])
        if not arith.schur:
            return (H + H.T) / 2
        # Schur complement of the margin potentials (profiled out by Sinkhorn)
        PE = P @ E.T  # (M, Ke)
        EP = E @ P  # (Ke, M)
        c_row = (E[:, None, :] * PE.T[None, :, :]).reshape(Ke * Ke, -1)
        c_col = (EP[:, None, :] * E[None, :, :]).reshape(Ke * Ke, -1)
        C = np.block([[c_row, c_col], [PF.sum(axis=2), PF.sum(axis=1)]])
        Mm = np.block([[np.diag(P.sum(axis=1)), P], [P.T, np.diag(P.sum(axis=0))]])
        H = H - C @ np.linalg.pinv(Mm, hermitian=True) @ C.T
        return (H + H.T) / 2

    P, b, obj = model(phi)
    state["b"] = b
    its = 0
    budget = maxit if arith.grad in ("fp64", "fp32") or arith.feedback else min(maxit, 25)
    phases = [(arith.grad, arith.grad_planes, budget)]
    if arith.polish:
        phases.append(("fp64", 1, arith.polish))
    for gfmt, gplanes, nit in phases:
        for _ in range(nit):
            gr = gradient(P, phi, gfmt, gplanes)
            if np.abs(gr).max() < tol:
                break
            its += 1
            H = hessian(P, arith.hess, arith.hess_planes)
            A = H + 2 * np.diag(r)
            try:
                step = sla.cho_solve(sla.cho_factor(A), gr)
            except sla.LinAlgError:
                # an FP4 Hessian can lose positive definiteness: fall back to its diagonal
                step = gr / np.maximum(np.diag(A), 1e-8)
            if gr @ step <= 0:
                step = gr / np.maximum(np.diag(A), 1e-8)
            # trust region on the log-density: no node may move by more than 8 nats per step
            dS = E.T @ step[: Ke * Ke].reshape(Ke, Ke) @ E + np.tensordot(step[Ke * Ke :], Fk, 1)
            t, ok = min(1.0, 8.0 / max(np.abs(dS).max(), 1e-300)), False
            for _ in range(30):
                P2, b2, obj2 = model(phi + t * step)
                if np.isfinite(obj2) and obj2 >= obj + 1e-4 * t * (gr @ step) - 1e-13:
                    ok = True
                    break
                t /= 2
            if not ok:
                if fb is None:
                    break  # an inexact gradient is no ascent direction any more
                continue  # with feedback the next gradient is more accurate: try again
            phi, P, obj = phi + t * step, P2, obj2
            state["b"] = b2

    g64 = gradient(P, phi, "fp64", 1)
    H = hessian(P, "fp64", 1)
    edf = float(np.trace(np.linalg.solve(H + 2 * np.diag(r), H)))
    return Fit(
        bs, phi[: Ke * Ke].reshape(Ke, Ke), phi[Ke * Ke :], P, float(obj),
        float(np.abs(g64).max()), its, state["sweeps"], edf, n, float(obj + r @ phi**2 - 2 * m @ np.log(m)),
    )  # fmt: skip


# Penalty candidates of fit_auto, from smooth to flexible. The first is the fixed default.
CANDIDATES = ((3.0, 4.0), (3.0, 3.0), (1.0, 3.0), (3.0, 2.0), (1.0, 2.0), (0.3, 2.0))


def fit_auto(N: np.ndarray, bs: Basis | None = None, aic_weight: float = 2.0, **kw) -> Fit:
    """Fit every penalty in CANDIDATES and keep the one with the best AIC,
    n * mean_loglik - aic_weight * edf. The weight 2 and the fixed default (3, 4) were chosen on
    the tuning copulas (tune.py, results/tune_candidates.csv). A fit depends on the data only through N, so the extra
    fits cost no further pass over the data."""
    best = None
    for lam, q in CANDIDATES:
        f = fit(N, bs, lam=lam, q=q, **kw)
        f.penalty = (lam, q)
        f.aic = f.n * f.mean_loglik - aic_weight * f.edf
        if best is None or f.aic > best.aic:
            best = f
    return best


def from_theta(bs: Basis, theta: np.ndarray, gamma: np.ndarray) -> GridCopula:
    """The copula of given parameters. Any (theta, gamma) is a valid copula: Sinkhorn restores
    the margins, so parameters stored in low precision still give exactly uniform margins."""
    g = bs.grid
    S = bs.E.T @ theta @ bs.E + np.tensordot(gamma, bs.atoms, axes=1)
    P = sinkhorn(S, g.m)[0]
    return GridCopula(g, P / np.outer(g.m, g.m))


def fit_data(uv: np.ndarray, bs: Basis | None = None, **kw) -> Fit:
    bs = bs or basis()
    return fit(bs.grid.counts(uv), bs, **kw)


def gram_counts(us: np.ndarray, grid: Grid, fmt: str = "mxfp4") -> np.ndarray:
    """Binned count matrices of every pair of columns from one emulated FP4 Gram GEMM.

    us: (n, d) pseudo-observations. Returns (d, d, M, M) with [i, j] = Grid.counts of columns
    (i, j). The operand is the (d M, n) stack of soft one-hot matrices, whose entries
    {0, 1, 2, 3, 4} are E2M1 numbers; products are at most 16, so FP32 accumulation is exact
    for n <= 2^24 / 16 = 1 048 576 rows per GEMM (chunk beyond that).
    """
    n, d = us.shape
    W = np.concatenate([grid.soft_onehot(us[:, j]) for j in range(d)], axis=1)  # (n, d M)
    assert n <= fp4.exact_bound(4, 4)
    if fmt == "mxfp4":
        Gm = fp4.gemm(W.T, W, "mxfp4")
    elif fmt == "nvfp4":
        qa = fp4.quantise_with_scale(W.T, 1.0, axis=-1).dequantise()
        qb = fp4.quantise_with_scale(W, 1.0, axis=-2).dequantise()
        Gm = (qa @ qb).astype(np.float64)
    else:
        Gm = W.T @ W
    return Gm.reshape(d, grid.M, d, grid.M).transpose(0, 2, 1, 3)
