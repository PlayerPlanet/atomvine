"""Inference for the ATOMS8 pair copula: fit certificates, Wald tests, symmetry, independence
score test and a mutual-information lower bound. The derivations and their numerical checks are
in ``docs/theory.md``; the tests in ``tests/test_guarantees.py`` back every claim made here.

Everything works on the mean scale of the fit's objective

    F(theta) = A(theta) - theta . mhat + sum_p r_p theta_p**2,
    A(theta) = log sum_i W_i exp(theta . phi_i),

where ``phi_i`` are the model grid's features (``Model::PhiF``: float32 values, used here as
exact float64 numbers so that ``F`` is the function the C++ fit minimises), ``mhat`` the data's
feature means and ``r`` the per-parameter ridge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from . import _core

PF = 52  # all features
P0 = 44  # Hermite tensor features
NATOM = 8

STATUS_NAMES = {
    0: "gradient below grad_tol",
    1: "stalled (objective change below 1e-14)",
    2: "line search found no decrease",
    3: "max_iter reached",
    4: "penalised Hessian failed to factor in float32",
}


# ----------------------------------------------------------------------------- the model grid


@dataclass(frozen=True)
class _Grid:
    phi: np.ndarray  # NG x 52, float32 grid features as float64 (what the fit uses)
    phid: np.ndarray  # NG x 52, the same features in float64
    w: np.ndarray  # NG quadrature weights
    ij: np.ndarray  # Hermite degree in u of feature p (p < 44)
    ik: np.ndarray  # Hermite degree in v


@lru_cache(maxsize=1)
def grid() -> _Grid:
    phid, phif, w, ij, ik, _, _ = _core.model_grid()
    for a in (phid, phif, w):
        a.setflags(write=False)
    return _Grid(phif, phid, w, np.asarray(ij), np.asarray(ik))


def model_moments(theta: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """``A(theta)``, its gradient (the model's feature means) and Hessian (their covariance),
    in float64 on the fit's grid."""
    g = grid()
    s = g.phi @ theta
    mx = s.max()
    e = g.w * np.exp(s - mx)
    z = e.sum()
    p = e / z
    mu = p @ g.phi
    d = g.phi - mu
    cov = (d * p[:, None]).T @ d
    return float(np.log(z) + mx), mu, cov


def ridge_vector(
    n: int, penalty: float, penalty_power: float, marginal_penalty: float, atom_weight: float = 1.0
) -> np.ndarray:
    """The fit's per-parameter ridge ``r_p`` (mirrors ``PairCopula::fit``)."""
    g = grid()
    r = np.full(PF, 1e-6)
    if penalty > 0:
        deg = (g.ij + g.ik).astype(float)
        w = deg**penalty_power
        w = np.where((g.ij == 0) | (g.ik == 0), w * marginal_penalty, w)
        r[:P0] += penalty / n * w
        r[P0:] += penalty / n * atom_weight
    return r


# ----------------------------------------------------------------------------- chi-square


def chi2_sf(x: float, df: float) -> float:
    """Upper tail ``P(chi2_df > x)``: the regularised upper incomplete gamma ``Q(df/2, x/2)``."""
    if df <= 0:
        return float("nan")
    if x <= 0:
        return 1.0
    a, y = 0.5 * df, 0.5 * x
    lg = a * math.log(y) - y - math.lgamma(a)
    if y < a + 1.0:  # series for P, then Q = 1 - P
        term = total = 1.0 / a
        k = a
        for _ in range(10_000):
            k += 1.0
            term *= y / k
            total += term
            if abs(term) < abs(total) * 1e-16:
                break
        return max(0.0, 1.0 - total * math.exp(lg))
    # Lentz continued fraction for Q
    tiny = 1e-300
    b = y + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 10_000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        d = tiny if abs(d) < tiny else d
        c = b + an / c
        c = tiny if abs(c) < tiny else c
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-16:
            break
    return min(1.0, math.exp(lg) * h)


def norm_ppf(p: float) -> float:
    """Standard normal quantile (Acklam's approximation refined by one Newton step)."""
    if not 0.0 < p < 1.0:
        raise ValueError("p must lie in (0, 1)")
    q = min(p, 1.0 - p)
    t = math.sqrt(-2.0 * math.log(q))
    x = t - (2.515517 + 0.802853 * t + 0.010328 * t * t) / (
        1.0 + 1.432788 * t + 0.189269 * t * t + 0.001308 * t**3
    )
    x = -x  # quantile of q <= 0.5
    for _ in range(3):  # Newton on Phi(x) = q
        err = 0.5 * math.erfc(-x / math.sqrt(2.0)) - q
        x -= err / (math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi))
    return x if p <= 0.5 else -x


# ----------------------------------------------------------------------------- results


@dataclass(frozen=True)
class TestResult:
    """Result of a chi-square test.

    Attributes
    ----------
    statistic:
        The test statistic.
    df:
        Degrees of freedom of its chi-square reference distribution.
    pvalue:
        ``P(chi2_df >= statistic)``, or the permutation p-value when ``method`` says so.
    method:
        Short description of the test.
    """

    statistic: float
    df: int
    pvalue: float
    method: str

    __test__ = False  # not a pytest test class


@dataclass(frozen=True)
class IndependenceTest(TestResult):
    """:func:`independence_test` result: a :class:`TestResult` plus

    Attributes
    ----------
    loglik_gain:
        One-step (Newton from independence) approximation of the total log-likelihood gain of
        an ATOMS8 fit over independence, ``n/2 (mhat - m0)' (Sigma0 + 2R)^{-1} (mhat - m0)``
        on all 52 features, with ``R`` the default fit's ridge.
    n:
        Number of observations.
    """

    loglik_gain: float = float("nan")
    n: int = 0


@dataclass(frozen=True)
class FitDiagnostics:
    """Convergence certificate of an ATOMS8 fit (:meth:`Bicop.fit_diagnostics`).

    The fit minimises the strictly convex ``F(theta) = A(theta) - theta . mhat + sum_p r_p
    theta_p**2``, which has a unique minimiser ``theta*``. Its Hessian is at least ``2 min r_p``
    everywhere, so from the gradient ``g`` at the returned parameters

        |theta - theta*|_2 <= |g|_2 / (2 min r_p),
        F(theta) - F(theta*) <= |g|_2**2 / (4 min r_p).

    Attributes
    ----------
    converged:
        ``grad_max <= grad_tol``.
    grad_max:
        Largest absolute entry of the gradient of ``F``, recomputed in float64.
    grad_tol:
        The fit's tolerance.
    status:
        How the Newton loop ended (informational; ``converged`` does not use it).
    iterations:
        Newton iterations.
    min_hessian_eigenvalue:
        Smallest eigenvalue of the penalised Hessian ``Cov_theta(phi) + 2 diag(r)`` at the
        returned parameters (strictly positive: the solution is a strict minimum).
    min_fisher_eigenvalue:
        Smallest eigenvalue of the unpenalised Hessian ``Cov_theta(phi)`` (the Fisher
        information per observation).
    strong_convexity:
        ``2 min r_p``, a global lower bound on the Hessian's eigenvalues.
    theta_error_bound:
        Rigorous bound on ``|theta - theta*|_2``.
    loglik_gap_bound:
        Rigorous bound on ``n (F(theta) - F(theta*))``: how much penalised log-likelihood an exact
        solver could still gain.
    n:
        Number of observations.
    """

    converged: bool
    grad_max: float
    grad_tol: float
    status: str
    iterations: int
    min_hessian_eigenvalue: float
    min_fisher_eigenvalue: float
    strong_convexity: float
    theta_error_bound: float
    loglik_gap_bound: float
    n: int


@dataclass(frozen=True)
class MIBound:
    """Donsker-Varadhan lower bound on the mutual information (:meth:`Bicop.mi_lower_bound`).

    Attributes
    ----------
    estimate:
        Estimate of the bound ``theta . E_c[phi] - log E_Pi[exp(theta . phi)]`` (nats). Its
        expectation is at most the mutual information ``I(U; V)``.
    lower, upper:
        Two-sided normal confidence interval for the bound at level ``level``; ``lower`` is
        also an asymptotic lower confidence bound for ``I(U; V)`` at level ``(1 + level) / 2``.
    se:
        Standard error of ``estimate``.
    level:
        Confidence level.
    method:
        ``"crossfit"`` (parameters and evaluation on disjoint folds) or ``"holdout"``.
    """

    estimate: float
    lower: float
    upper: float
    se: float
    level: float
    method: str


# ----------------------------------------------------------------------------- D4 symmetry


def _swap_perm() -> np.ndarray:
    g = grid()
    idx = [int(np.flatnonzero((g.ij == g.ik[p]) & (g.ik == g.ij[p]))[0]) for p in range(P0)]
    return np.array(idx + [P0 + a for a in (0, 1, 3, 2, 4, 5, 7, 6)])


# Atom a reflects (u if REFL[a % 4][0]) and (v if REFL[a % 4][1]), REFL = 00, 11, 01, 10.
_ATOM_REFLECT_U = (3, 2, 1, 0, 7, 6, 5, 4)
_ATOM_REFLECT_V = (2, 3, 0, 1, 6, 7, 4, 5)


def transform_theta(theta: np.ndarray, op: str) -> np.ndarray:
    """Parameters of ``c'(u, v) = c(h(u, v))`` for a generator ``h`` of the square's symmetries:
    ``"swap"`` (v, u), ``"reflect_u"`` (1 - u, v), ``"reflect_v"`` (u, 1 - v). The features obey
    ``phi(h(x)) = S phi(x)`` for a signed permutation ``S``, so ``theta' = S' theta``."""
    g = grid()
    theta = np.asarray(theta, dtype=float)
    if op == "swap":
        return theta[_swap_perm()]
    if op == "reflect_u":
        sign = np.concatenate([(-1.0) ** g.ij, np.ones(NATOM)])
        perm = np.concatenate([np.arange(P0), P0 + np.array(_ATOM_REFLECT_U)])
        return sign * theta[perm]
    if op == "reflect_v":
        sign = np.concatenate([(-1.0) ** g.ik, np.ones(NATOM)])
        perm = np.concatenate([np.arange(P0), P0 + np.array(_ATOM_REFLECT_V)])
        return sign * theta[perm]
    raise ValueError(op)


def symmetry_constraints(op_chain: tuple[str, ...]) -> np.ndarray:
    """Rows of ``L`` such that ``L theta = 0`` iff the dependence part of theta is fixed by the
    transformation ``op_chain``: independent rows of ``I - S`` that involve no pure-marginal
    Hermite term (those are nuisance parameters that keep the margins uniform)."""
    g = grid()
    S = np.column_stack([apply_chain(np.eye(PF)[:, p], op_chain) for p in range(PF)])
    D = np.eye(PF) - S
    marginal = np.concatenate([(g.ij == 0) | (g.ik == 0), np.zeros(NATOM, bool)])
    rows, seen = [], set()
    for p in range(PF):
        support = tuple(int(q) for q in np.flatnonzero(D[p]))
        if not support or support in seen or marginal[list(support)].any():
            continue
        seen.add(support)
        rows.append(D[p] / np.abs(D[p]).max())
    return np.array(rows)


def apply_chain(theta: np.ndarray, op_chain: tuple[str, ...]) -> np.ndarray:
    for op in op_chain:
        theta = transform_theta(theta, op)
    return theta


# ----------------------------------------------------------------------------- covariance


#: Columns processed together in the rank correction; bounds the chunk temporaries to
#: ``O(n * _RANK_COLS_CHUNK)`` instead of several full ``n x 52`` arrays.
_RANK_COLS_CHUNK = 5


def _features_grad_subset(
    u: np.ndarray, cols: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``_core.features_grad(u)``, optionally restricted to ``cols``.

    The C++ binding always returns the three full ``n x 52`` arrays. When only a subset
    of columns is needed, copy one subset at a time and drop each full array immediately,
    so the full arrays and their subsets do not coexist longer than one copy.
    """
    f_full, du_full, dv_full = _core.features_grad(np.ascontiguousarray(u, dtype=float))
    if cols is None:
        return f_full, du_full, dv_full
    if not isinstance(cols, slice):
        cols = np.asarray(cols, dtype=np.intp)
    f = np.ascontiguousarray(f_full[:, cols])
    del f_full
    du = np.ascontiguousarray(du_full[:, cols])
    del du_full
    dv = np.ascontiguousarray(dv_full[:, cols])
    del dv_full
    return f, du, dv


def _rank_correction_direction(psi: np.ndarray, x: np.ndarray, d: np.ndarray, n: int) -> None:
    """Add one marginal rank correction (``W1`` or ``W2``) to ``psi`` in place."""
    order = np.argsort(x, kind="stable")
    # suffix sums over observations with x_k >= x_i (ties: all tied ones count)
    xs = x[order]
    first = np.searchsorted(xs, xs, side="left")
    m = psi.shape[1]
    for start in range(0, m, _RANK_COLS_CHUNK):
        sl = slice(start, min(start + _RANK_COLS_CHUNK, m))
        # A compact contiguous column block keeps sorting and reductions fast; working
        # directly on the strided column view of the full array is ~3x slower.
        dc = np.ascontiguousarray(d[:, sl])
        mean = (dc * x[:, None]).sum(axis=0) / n
        cs = np.cumsum(dc[order][::-1], axis=0)[::-1] / n
        tail = np.empty_like(cs)
        tail[order] = cs[first]
        psi[:, sl] += tail - mean


def _rank_correct_core(psi: np.ndarray, u: np.ndarray, du: np.ndarray, dv: np.ndarray) -> None:
    n = u.shape[0]
    _rank_correction_direction(psi, u[:, 0], du, n)
    del du
    _rank_correction_direction(psi, u[:, 1], dv, n)


def _rank_corrected_psi(
    u: np.ndarray, cols: np.ndarray | None = None, *, return_f_mean: bool = False
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Rank-corrected scores only, reusing the feature buffer in place (private helper)."""
    f, du, dv = _features_grad_subset(u, cols)
    f_mean = f.mean(axis=0) if return_f_mean else None
    _rank_correct_core(f, u, du, dv)
    if return_f_mean:
        return f, f_mean
    return f


def rank_corrected_scores(
    u: np.ndarray, cols: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Per-observation features ``phi_i`` and their rank-corrected versions
    ``psi_i = phi_i + W1(U_i) + W2(V_i)`` (Genest, Ghoudi and Rivest, 1995): with
    pseudo-observations, ``sqrt(n)(mhat - E phi)`` has covariance ``Cov(psi)``, where

        W1(s) = E[ d phi / du (U, V) (1{s <= U} - U) ],

    estimated by its empirical version (likewise ``W2`` in ``v``). ``cols`` restricts the
    output to those features."""
    f, du, dv = _features_grad_subset(u, cols)
    psi = f.copy()
    _rank_correct_core(psi, u, du, dv)
    return f, psi


# ----------------------------------------------------------------------------- independence


def _hermite_cols(
    u: np.ndarray, *, return_mean: bool = False
) -> (
    tuple[np.ndarray, np.ndarray, np.ndarray]
    | tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
):
    """Clamped orthonormal Hermite values He_1..He_7 of both columns and the (j, k) index list
    of the 28 product features with j, k >= 1, j + k <= 8.

    With ``return_mean=True`` also returns the mean of all 52 features before the full
    feature array is released, so callers needing both do not compute the features twice.
    """
    f = _core.features(np.ascontiguousarray(u, dtype=float))
    g = grid()
    idx_a = [int(np.flatnonzero((g.ij == j) & (g.ik == 0))[0]) for j in range(1, 8)]
    idx_b = [int(np.flatnonzero((g.ij == 0) & (g.ik == k))[0]) for k in range(1, 8)]
    a = np.ascontiguousarray(f[:, idx_a])
    b = np.ascontiguousarray(f[:, idx_b])
    mhat = f.mean(axis=0) if return_mean else None
    del f
    pairs = [(j, k) for j in range(1, 8) for k in range(1, 8) if j + k <= 8]
    if return_mean:
        return a, b, np.array(pairs), mhat
    return a, b, np.array(pairs)


def score_statistic(a: np.ndarray, b: np.ndarray, pairs: np.ndarray) -> tuple[float, int]:
    """Quadratic form of the product means, centred and scaled by their exact permutation
    moments given the observed margins."""
    n = a.shape[0]
    ja, kb = pairs[:, 0] - 1, pairs[:, 1] - 1
    t = (a[:, ja] * b[:, kb]).mean(axis=0)
    abar, bbar = a.mean(axis=0), b.mean(axis=0)
    ac, bc = a - abar, b - bbar
    ac[np.abs(ac) < 1e-12] = 0.0  # a constant margin gives exactly zero variance
    bc[np.abs(bc) < 1e-12] = 0.0
    sa, sb = ac.T @ ac / n, bc.T @ bc / n
    cov = sa[np.ix_(ja, ja)] * sb[np.ix_(kb, kb)] / (n - 1)
    d = t - abar[ja] * bbar[kb]
    stat, rank = _quadratic_form(d, cov)
    return stat, rank


def _quadratic_form(d: np.ndarray, cov: np.ndarray, rtol: float = 1e-10) -> tuple[float, int]:
    """``d' cov^+ d`` with the pseudo-inverse on the numerical range, and the rank used."""
    w, V = np.linalg.eigh(0.5 * (cov + cov.T))
    keep = w > rtol * max(w.max(), 0.0)
    if not np.any(keep):
        return 0.0, 0
    y = V[:, keep].T @ d
    return float(np.sum(y * y / w[keep])), int(keep.sum())


def independence_test(
    data: np.ndarray,
    max_degree: int = 4,
    n_permutations: int = 0,
    seed: int | None = None,
) -> IndependenceTest:
    """Score (Rao) test of independence of the two columns, without fitting.

    The statistic is the score test of ``theta = 0`` in the ATOMS8 family restricted to the
    Hermite products ``He_j(z_u) He_k(z_v)`` with ``j, k >= 1`` and ``j + k <= max_degree``:

        S = (T - E0 T)' Cov0(T)^{-1} (T - E0 T),     T_jk = mean_i He_j(z_ui) He_k(z_vi).

    ``E0`` and ``Cov0`` are the exact mean and covariance of ``T`` under independence given the
    observed margins (every pairing of the two columns equally likely), so ranks, ties and the
    clamp at ``|z| = 3.5`` need no correction. Under independence ``S`` is asymptotically
    chi-square with ``P`` degrees of freedom, ``P`` the number of products (6 for degree 4, 28 for
    degree 8). ``docs/theory.md`` shows the chi-square p-value is accurate for ``max_degree <=
    4`` from ``n = 200`` and too liberal for degree 8 (size 0.07-0.09 at the 5% level), so for
    ``max_degree > 4`` pass ``n_permutations`` to get a Monte Carlo permutation p-value, which is
    exact in finite samples.

    Parameters
    ----------
    data:
        ``n x 2`` array of observations in ``[0, 1]`` (pseudo-observations or known uniforms).
    max_degree:
        Largest total degree ``j + k`` (2 to 8).
    n_permutations:
        ``0`` for the chi-square p-value; otherwise the number of random re-pairings for a
        permutation p-value ``(1 + #{S_b >= S}) / (1 + n_permutations)``.
    seed:
        Seed for the permutations.

    Returns
    -------
    IndependenceTest
        Statistic, degrees of freedom, p-value, and the one-step log-likelihood gain.
    """
    from ._util import as_unit_array

    u = as_unit_array(data, 2)
    n = u.shape[0]
    if n < 3:
        raise ValueError("need at least 3 observations")
    if not 2 <= max_degree <= 8:
        raise ValueError("max_degree must be between 2 and 8")
    if n_permutations < 0:
        raise ValueError("n_permutations must be non-negative")
    a, b, pairs, mhat = _hermite_cols(u, return_mean=True)
    pairs = pairs[pairs.sum(axis=1) <= max_degree]
    stat, df = score_statistic(a, b, pairs)
    if n_permutations and df:
        rng = np.random.default_rng(seed)
        exceed = 0
        for _ in range(n_permutations):
            sb, _ = score_statistic(a, b[rng.permutation(n)], pairs)
            exceed += sb >= stat * (1 - 1e-12)
        p = (1 + exceed) / (1 + n_permutations)
        method = (
            f"score test of independence, degree <= {max_degree}, {n_permutations} permutations"
        )
    else:
        p = chi2_sf(stat, df) if df else 1.0
        method = f"score test of independence, degree <= {max_degree}, chi-square"
    gain = _one_step_gain_from_mhat(n, mhat)
    return IndependenceTest(stat, df, p, method, loglik_gain=gain, n=n)


def _one_step_gain_from_mhat(
    n: int,
    mhat: np.ndarray,
    penalty: float = 3.0,
    penalty_power: float = 3.0,
    marginal_penalty: float = 1.0,
) -> float:
    _, m0, s0 = _independence_moments()
    r = ridge_vector(n, penalty, penalty_power, marginal_penalty)
    d = mhat - m0
    return float(0.5 * n * d @ np.linalg.solve(s0 + np.diag(2 * r), d))


def one_step_gain(
    u: np.ndarray, penalty: float = 3.0, penalty_power: float = 3.0, marginal_penalty: float = 1.0
) -> float:
    """``n/2 (mhat - m0)' (Sigma0 + 2R)^{-1} (mhat - m0)``: the decrease of ``n F`` predicted by
    one Newton step from ``theta = 0``, with ``m0``, ``Sigma0`` the grid's feature mean and
    covariance at independence."""
    n = u.shape[0]
    mhat = _core.features(np.ascontiguousarray(u)).mean(axis=0)
    return _one_step_gain_from_mhat(n, mhat, penalty, penalty_power, marginal_penalty)


@lru_cache(maxsize=1)
def _independence_moments() -> tuple[float, np.ndarray, np.ndarray]:
    return model_moments(np.zeros(PF))


@lru_cache(maxsize=1)
def exact_log_partition_grid(nodes: int = 160) -> tuple[np.ndarray, np.ndarray]:
    """Features and weights of a quadrature that integrates the clamped features over the
    uniform measure on the unit square to near machine precision: Gauss-Legendre in the normal
    score on ``[-3.5, 3.5]`` (where the features are smooth) plus point masses
    ``Phi(-3.5)`` at both clamp ends (beyond which every feature is constant)."""
    zc = 3.5
    x, w = np.polynomial.legendre.leggauss(nodes)
    z = zc * x
    w = w * zc * np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
    tail = 0.5 * math.erfc(zc / math.sqrt(2.0))
    lo = 0.5 * math.erfc(zc / math.sqrt(2.0))
    uq = np.concatenate([[lo], 0.5 * np.vectorize(math.erfc)(-z / math.sqrt(2.0)), [1.0 - lo]])
    wq = np.concatenate([[tail], w, [tail]])
    uu, vv = np.meshgrid(uq, uq, indexing="ij")
    pts = np.column_stack([uu.ravel(), vv.ravel()])
    f = _core.features(np.ascontiguousarray(pts))
    ww = np.outer(wq, wq).ravel()
    f.setflags(write=False)
    ww.setflags(write=False)
    return f, ww


def exact_log_partition(theta: np.ndarray, nodes: int = 160) -> float:
    """``log E_Pi[exp(theta . phi)]`` under the exact uniform measure (see
    :func:`exact_log_partition_grid`), as opposed to the fit's 48 x 48 grid."""
    f, w = exact_log_partition_grid(nodes)
    s = f @ np.asarray(theta, dtype=float)
    mx = s.max()
    return float(np.log(np.sum(w * np.exp(s - mx))) + mx)


_SYMMETRIES = {"exchangeability": ("swap",), "radial": ("reflect_u", "reflect_v")}
_DATA_MAPS = {
    "exchangeability": lambda x: x[:, ::-1],
    "radial": lambda x: 1.0 - x,
}


def _symmetry_rows(symmetry: str, max_degree: int) -> np.ndarray:
    g = grid()
    deg = np.concatenate([g.ij + g.ik, np.zeros(NATOM, int)])
    L = symmetry_constraints(_SYMMETRIES[symmetry])
    return L[[i for i, r in enumerate(L) if (deg[np.flatnonzero(r)] <= max_degree).all()]]


def _symmetry_statistic(u: np.ndarray, L: np.ndarray) -> tuple[float, int]:
    """``n gbar' V^+ gbar`` with ``gbar = L mhat`` and ``V`` the second moment of the
    rank-corrected scores ``L psi_i``."""
    n = u.shape[0]
    cols = np.flatnonzero(np.any(L != 0, axis=0))
    psi, f_mean = _rank_corrected_psi(u, cols, return_f_mean=True)
    X = psi @ L[:, cols].T
    return _quadratic_form(L[:, cols] @ f_mean, X.T @ X / n / n)


def symmetry_test(
    data: np.ndarray,
    symmetry: str = "exchangeability",
    max_degree: int = 4,
    n_boot: int = 199,
    seed: int | None = 0,
) -> TestResult:
    """Moment (score) test of a symmetry of the copula.

    ``symmetry="exchangeability"`` tests ``c(u, v) = c(v, u)``; ``"radial"`` tests
    ``c(u, v) = c(1 - u, 1 - v)``. With ``S`` the signed permutation of the transformation, the
    symmetry implies ``E[L phi] = 0`` for the rows of ``L = I - S`` that involve the dependence
    features (``He_j He_k``, ``j, k >= 1``, ``j + k <= max_degree``) and the atoms. Within ATOMS8
    this is the score test of the symmetry constraint: the constrained fit is the fit to the
    symmetrised feature means, and the score there is the antisymmetric part of ``mhat``.

    The statistic is ``n gbar' V^+ gbar``, ``gbar = L mhat``, with ``V`` from the
    rank-corrected scores (Genest-Ghoudi-Rivest). Its chi-square approximation is unreliable
    with pseudo-observations (docs/theory.md), so by default the p-value comes from a
    parametric bootstrap: ``n_boot`` samples of size ``n`` from the symmetry-constrained ATOMS8
    fit, converted to pseudo-observations, give the null distribution of the same statistic.
    ``n_boot=0`` returns the chi-square p-value instead.
    """
    from ._bicop import Bicop
    from ._util import as_unit_array, to_pseudo_obs

    if symmetry not in _SYMMETRIES:
        raise ValueError("symmetry must be 'exchangeability' or 'radial'")
    if not 3 <= max_degree <= 8:
        raise ValueError("max_degree must be between 3 and 8")
    if n_boot < 0:
        raise ValueError("n_boot must be non-negative")
    u = as_unit_array(data, 2)
    n = u.shape[0]
    if n < 10:
        raise ValueError("need at least 10 observations")
    L = _symmetry_rows(symmetry, max_degree)
    stat, df = _symmetry_statistic(u, L)
    if df == 0:
        return TestResult(0.0, 0, 1.0, f"{symmetry} score test, degree <= {max_degree}")
    if not n_boot:
        return TestResult(
            stat,
            df,
            chi2_sf(stat, df),
            f"{symmetry} score test, degree <= {max_degree}, chi-square",
        )
    # Symmetry-constrained fit: fit to the data and its image, then project onto the fixed
    # subspace (the exact minimiser of the symmetrised objective is already in it).
    both = np.ascontiguousarray(np.vstack([u, _DATA_MAPS[symmetry](u)]))
    fit = Bicop.from_data(both)
    theta = 0.5 * (fit.parameters + apply_chain(fit.parameters, _SYMMETRIES[symmetry]))
    null = Bicop(theta)
    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_boot):
        ub = to_pseudo_obs(null.simulate(n, seeds=[int(x) for x in rng.integers(0, 2**31, 2)]))
        exceed += _symmetry_statistic(ub, L)[0] >= stat * (1 - 1e-12)
    p = (1 + exceed) / (1 + n_boot)
    return TestResult(
        stat, df, p, f"{symmetry} score test, degree <= {max_degree}, {n_boot} bootstrap samples"
    )
