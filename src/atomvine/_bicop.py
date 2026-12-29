"""Bivariate ATOMS8 copula with a pyvinecopulib-style interface."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from . import _core
from . import _inference as _inf
from ._controls import FitControlsBicop
from ._inference import FitDiagnostics, MIBound, TestResult
from ._util import as_unit_array

#: Number of natural parameters of an ATOMS8 pair copula.
NPARS = 52

#: Rows per chunk when evaluating only the data gradient of ``logpdf_grad``. The C++ binding
#: always allocates the ``n x 52`` parameter gradient; chunking bounds that temporary to
#: ``chunk * 52`` doubles instead of ``n * 52``.
_LOGPDF_GRAD_CHUNK = 8192


def _method(method: str) -> bool:
    """True for the exact (quadrature) path, False for tables."""
    if method not in ("table", "exact"):
        raise ValueError(f"method must be 'table' or 'exact', got {method!r}")
    return method == "exact"


@dataclass
class _FitState:
    """What a fit keeps for inference: the data, the controls and the fit's sufficient
    statistic (copied out of the C++ FitInfo).

    ``data`` is the validated contiguous float64 array (shared with the input when it was
    already in that form, unless ``keep_data=False``); it may be ``None`` when fit data were
    not kept or were dropped with :meth:`Bicop.drop_fit_data`.
    """

    data: np.ndarray | None
    controls: FitControlsBicop
    n: int
    mhat: np.ndarray
    ridge: np.ndarray
    grad_tol: float
    status: int
    iterations: int
    edf: float


class Bicop:
    """An ATOMS8 pair copula.

    The log-density is an exponential family on the unit square: Hermite tensor terms in
    normal scores up to total degree 8, plus eight "atoms", the log-densities of Clayton(2)
    and Gumbel(2) copulas reflected into each corner, which capture tail dependence.

    Create one with :meth:`from_data`, or from stored parameters with
    ``Bicop(parameters=..., log_normalizer=...)``; if ``log_normalizer`` is omitted it is
    computed from the parameters. With no arguments it is the independence copula.
    """

    family = "atoms8"

    def __init__(
        self,
        parameters: Sequence[float] | np.ndarray | None = None,
        log_normalizer: float | None = None,
        *,
        hessian: Sequence[Sequence[float]] | np.ndarray | None = None,
        nobs: int = 0,
        _core_obj: _core.PairCopula | None = None,
    ) -> None:
        self._state: _FitState | None = None
        if _core_obj is not None:
            self._c = _core_obj
        else:
            theta = np.zeros(NPARS) if parameters is None else np.asarray(parameters, dtype=float)
            if theta.shape != (NPARS,):
                raise ValueError(f"expected {NPARS} parameters, got shape {theta.shape}")
            if log_normalizer is None:
                # All-zero parameters are the independence copula, whose normaliser is 0.
                zero = not np.any(theta)
                log_normalizer = 0.0 if zero else _core.PairCopula.log_partition(theta.tolist())
            h = [] if hessian is None else np.asarray(hessian, dtype=float).ravel().tolist()
            if h and len(h) != NPARS * NPARS:
                raise ValueError(f"hessian must have shape ({NPARS}, {NPARS})")
            self._c = _core.PairCopula(theta.tolist(), float(log_normalizer), h, int(nobs))

    # ---- construction ----------------------------------------------------------------
    @classmethod
    def from_data(
        cls,
        data: np.ndarray,
        controls: FitControlsBicop | None = None,
        *,
        keep_data: bool = True,
    ) -> Bicop:
        """Fit to an ``n x 2`` array of pseudo-observations in ``[0, 1]``.

        ``keep_data=False`` does not retain the fitting data for the inference helpers that
        need it (:meth:`covariance`, symmetry tests, cross-fitted :meth:`mi_lower_bound`);
        calling them then raises a clear ``ValueError``.
        """
        b = cls()
        b.fit(data, controls, keep_data=keep_data)
        return b

    def fit(
        self,
        data: np.ndarray,
        controls: FitControlsBicop | None = None,
        *,
        keep_data: bool = True,
    ) -> None:
        """Fit in place to an ``n x 2`` array of pseudo-observations.

        With ``keep_data=True`` (default) the validated data array is kept for the inference
        helpers and is shared with the caller's array when it is already a C-contiguous
        float64 array; callers that mutate that array after fitting should pass a copy or
        use ``keep_data=False``. ``keep_data=False`` frees that memory; :meth:`fit_diagnostics`
        and :meth:`refine` still work, while data-dependent inference methods raise.
        """
        u = as_unit_array(data, 2)
        if u.shape[0] < 2:
            raise ValueError("need at least 2 observations")
        controls = controls or FitControlsBicop()
        self._c = _core.PairCopula.fit(u, controls._to_core())
        info = self._c.fit_info
        self._state = _FitState(
            data=u if keep_data else None,
            controls=controls,
            n=int(info.n),
            mhat=np.asarray(info.mhat),
            ridge=np.asarray(info.ridge),
            grad_tol=float(info.grad_tol),
            status=int(info.status),
            iterations=int(self._c.iterations),
            edf=float(self._c.edf),
        )

    def drop_fit_data(self) -> None:
        """Release the fitting data kept for inference, without changing the fitted copula.

        Afterwards the methods that need per-observation fitting data raise ``ValueError``;
        :meth:`fit_diagnostics`, :meth:`refine` and all evaluation/simulation methods keep
        working.
        """
        self._fitted().data = None

    # ---- properties --------------------------------------------------------------------
    @property
    def parameters(self) -> np.ndarray:
        """The 52 natural parameters: 44 Hermite tensor terms, then 8 atom weights."""
        return np.asarray(self._c.parameters)

    @property
    def log_normalizer(self) -> float:
        return self._c.log_normalizer

    @property
    def npars(self) -> int:
        return self._c.npars

    @property
    def edf(self) -> float:
        """Effective degrees of freedom of the penalised fit, ``tr(H (H + 2R)^{-1})`` with ``H``
        the Fisher information and ``R`` the ridge, both at the solution (0 before fitting).

        It lies between 0 and 52 and is what :meth:`aic` and :meth:`bic` charge with
        ``df="edf"``; see ``docs/theory.md`` for why it, not the nominal 52, is the right count.
        """
        return self._state.edf if self._state is not None else self._c.edf

    @property
    def is_independence(self) -> bool:
        """True if this is the independence copula (all parameters zero)."""
        return self._c.is_independence

    @property
    def rotation(self) -> int:
        """Always 0: the atoms already cover all four corners."""
        return 0

    @property
    def fit_iterations(self) -> int:
        """Newton iterations used by the last fit."""
        return self._c.iterations

    @property
    def nobs(self) -> int:
        """Number of observations used by the last fit (0 if not fitted here)."""
        return self._c.nobs

    @property
    def hessian(self) -> np.ndarray:
        """MAP Hessian of the penalised mean negative log-likelihood, shape ``(52, 52)``.

        The Hessian is of ``A(theta) - theta . mhat + sum_p ridge_p theta_p**2`` at the
        fitted parameters (the Newton Hessian retained by the fit, including the Gaussian
        prior term). Multiply by :attr:`nobs` for the precision of the Laplace posterior.
        """
        if not self._c.has_hessian:
            raise ValueError("hessian is available only for a fitted Bicop")
        return np.asarray(self._c.hessian)

    def log_normalizer_grad(self) -> np.ndarray:
        """Gradient of the log-partition ``A(theta)`` at these parameters, shape ``(52,)``.

        This is the model's feature mean vector under its quadrature grid.
        """
        return np.asarray(self._c.log_normalizer_grad())

    def log_normalizer_hessian(self) -> np.ndarray:
        """Hessian of the log-partition ``A(theta)`` at these parameters, shape ``(52, 52)``.

        This is the feature covariance under the model's quadrature grid.
        """
        return np.asarray(self._c.log_normalizer_hessian())

    def laplace(self):
        """Laplace approximation of the parameter posterior at the fitted MAP.

        Returns a :class:`LaplacePosterior` whose covariance is the inverse of the total
        negative log-posterior Hessian ``nobs * hessian``. Available for a fitted copula.
        """
        from ._laplace import LaplacePosterior

        return LaplacePosterior._from_bicop(self)

    @property
    def posterior_covariance(self) -> np.ndarray:
        """Laplace posterior covariance of the 52 parameters (requires a fitted copula)."""
        return self.laplace().covariance

    def credible_interval(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """Marginal Laplace credible intervals for the 52 parameters."""
        return self.laplace().credible_interval(level)

    # ---- evaluation (all take an n x 2 array) ------------------------------------------
    def pdf(self, u: np.ndarray) -> np.ndarray:
        """Copula density."""
        return np.exp(self._c.logpdf(as_unit_array(u, 2)))

    def logpdf(self, u: np.ndarray) -> np.ndarray:
        """Log of the copula density."""
        return self._c.logpdf(as_unit_array(u, 2))

    def cdf(self, u: np.ndarray) -> np.ndarray:
        """Copula distribution function C(u1, u2)."""
        return self._c.cdf(as_unit_array(u, 2))

    def hfunc1(self, u: np.ndarray, method: str = "table", num_threads: int = 1) -> np.ndarray:
        """h(u2 | u1) = P(U2 <= u2 | U1 = u1).

        h-functions are the normalised conditional distribution functions,
        ``int_0^u2 c(u1, t) dt / int_0^1 c(u1, t) dt``. ``method="table"`` (default) evaluates
        tables built once per copula, accurate to about 1e-7; ``method="exact"`` integrates
        each point by quadrature (about 1e-12, roughly 100 times slower). ``num_threads``
        (table method; 0 = all hardware threads) splits large inputs over threads.
        """
        u = as_unit_array(u, 2)
        return self._c.hfunc1_exact(u) if _method(method) else self._c.hfunc1(u, num_threads)

    def hfunc2(self, u: np.ndarray, method: str = "table", num_threads: int = 1) -> np.ndarray:
        """h(u1 | u2) = P(U1 <= u1 | U2 = u2); see :meth:`hfunc1` for the arguments."""
        u = as_unit_array(u, 2)
        return self._c.hfunc2_exact(u) if _method(method) else self._c.hfunc2(u, num_threads)

    # ---- gradients (exact path) --------------------------------------------------------
    def hfunc1_grad(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`hfunc1` by quadrature with its gradient.

        Returns ``(h, grad_u, grad_theta)``: ``h`` has shape ``(n,)``, ``grad_u`` ``(n, 2)``
        holds the derivatives in ``u1`` and ``u2``, and ``grad_theta`` ``(n, 52)`` those in
        :attr:`parameters` (the log-normaliser cancels from the normalised h-function).
        """
        return self._c.hfunc1_grad(as_unit_array(u, 2))

    def hfunc2_grad(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`hfunc2` by quadrature with its gradient; see :meth:`hfunc1_grad`."""
        return self._c.hfunc2_grad(as_unit_array(u, 2))

    def logpdf_grad(
        self, u: np.ndarray, *, wrt_theta: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray]:
        """:meth:`logpdf` with its gradient ``(logpdf, grad_u, grad_theta)``, shaped as in
        :meth:`hfunc1_grad`.

        ``grad_theta`` differentiates ``theta . f(u) - A(theta)``, with ``A`` the model's
        log-partition (equal to :attr:`log_normalizer` for a fitted copula), so its mean over
        the fitting data is the gradient of the mean log-likelihood.

        With ``wrt_theta=False`` returns only ``(logpdf, grad_u)`` and skips the large
        ``n x 52`` parameter-gradient output, evaluating in chunks to bound the temporary
        allocation (the interface matches :meth:`Vinecop.logpdf_grad`).
        """
        u = as_unit_array(u, 2)
        if wrt_theta:
            return self._c.logpdf_grad(u)
        n = u.shape[0]
        lp = np.empty(n, dtype=np.float64)
        gu = np.empty((n, 2), dtype=np.float64)
        for start in range(0, n, _LOGPDF_GRAD_CHUNK):
            stop = min(start + _LOGPDF_GRAD_CHUNK, n)
            # Row slices of the C-contiguous array are contiguous views; each call's
            # discarded n x 52 parameter gradient is bounded by the chunk size.
            lpc, guc, gtc = self._c.logpdf_grad(u[start:stop])
            lp[start:stop] = lpc
            gu[start:stop] = guc
            del gtc
        return lp, gu

    def hinv1(self, u: np.ndarray, num_threads: int = 1) -> np.ndarray:
        """Inverse of :meth:`hfunc1` in the second argument (``num_threads``: 0 = all)."""
        return self._c.hinv1(as_unit_array(u, 2), num_threads)

    def hinv2(self, u: np.ndarray, num_threads: int = 1) -> np.ndarray:
        """Inverse of :meth:`hfunc2` in the first argument (``num_threads``: 0 = all)."""
        return self._c.hinv2(as_unit_array(u, 2), num_threads)

    def loglik(self, u: np.ndarray) -> float:
        """Total log-likelihood of the data."""
        return float(np.sum(self.logpdf(u)))

    def _df(self, df: str) -> float:
        if df == "nominal":
            return float(NPARS)
        if df == "edf":
            if self._state is None:
                raise ValueError("df='edf' needs a copula fitted with Bicop.fit / from_data")
            return self._state.edf
        raise ValueError(f"df must be 'nominal' or 'edf', got {df!r}")

    def aic(self, u: np.ndarray, df: Literal["nominal", "edf"] = "nominal") -> float:
        """Akaike criterion ``-2 loglik + 2 k``. ``df="nominal"`` (default) charges ``k = 52``;
        ``df="edf"`` charges the effective degrees of freedom :attr:`edf` of the penalised fit.
        """
        return -2.0 * self.loglik(u) + 2.0 * self._df(df)

    def bic(self, u: np.ndarray, df: Literal["nominal", "edf"] = "nominal") -> float:
        """Bayesian criterion ``-2 loglik + log(n) k``, with ``k`` as in :meth:`aic`."""
        n = np.asarray(u).shape[0]
        return -2.0 * self.loglik(u) + np.log(n) * self._df(df)

    # ---- fit certificate -----------------------------------------------------------------
    def _fitted(self) -> _FitState:
        if self._state is None:
            raise ValueError(
                "this needs a copula fitted with Bicop.fit / Bicop.from_data "
                "(copulas built from parameters, transformed or loaded carry no fit data)"
            )
        return self._state

    def _fit_data(self) -> np.ndarray:
        st = self._fitted()
        if st.data is None:
            raise ValueError(
                "the fitting data were not kept (fit with keep_data=False or "
                "drop_fit_data() was called); refit to use data-dependent inference"
            )
        return st.data

    def fit_diagnostics(self) -> FitDiagnostics:
        """Convergence certificate of the fit.

        The objective ``F(theta) = A(theta) - theta . mhat + sum_p r_p theta_p**2`` is strictly
        convex (its Hessian ``Cov_theta(phi) + 2 diag(r)`` is positive definite for every theta,
        exactly, with ``A`` the log-sum-exp over the fit's grid), so it has one minimiser
        ``theta*``. The gradient at the returned parameters, recomputed in float64, bounds the
        distance to it and the log-likelihood left on the table; see :class:`FitDiagnostics`.
        """
        st = self._fitted()
        theta = self.parameters
        _, mu, cov = _inf.model_moments(theta)
        g = mu - st.mhat + 2.0 * st.ridge * theta
        m = 2.0 * float(st.ridge.min())
        gn = float(np.linalg.norm(g))
        return FitDiagnostics(
            converged=bool(np.abs(g).max() <= st.grad_tol),
            grad_max=float(np.abs(g).max()),
            grad_tol=st.grad_tol,
            status=_inf.STATUS_NAMES.get(st.status, str(st.status)),
            iterations=st.iterations,
            min_hessian_eigenvalue=float(np.linalg.eigvalsh(cov + np.diag(2.0 * st.ridge))[0]),
            min_fisher_eigenvalue=float(np.linalg.eigvalsh(cov)[0]),
            strong_convexity=m,
            theta_error_bound=gn / m,
            loglik_gap_bound=st.n * gn * gn / (2.0 * m),
            n=st.n,
        )

    def refine(self, max_iter: int = 50, tol: float = 1e-10) -> FitDiagnostics:
        """Polish the fit in place with float64 Newton steps on the same objective.

        The default fit evaluates the objective with float32 features and parameters, which
        limits how far it can drive the gradient down (see :meth:`fit_diagnostics`). This
        continues from its solution until the largest gradient entry is below ``tol`` (or no
        step decreases the objective) and returns the new diagnostics. The result differs from
        the default fit by at most the ``theta_error_bound`` reported before refining. Nothing
        changes unless you call it.
        """
        st = self._fitted()
        theta = self.parameters.copy()

        def evaluate(t: np.ndarray) -> tuple[float, float, np.ndarray, np.ndarray]:
            a, mu, cov = _inf.model_moments(t)
            f = a - t @ st.mhat + float(np.sum(st.ridge * t * t))
            return f, a, mu - st.mhat + 2.0 * st.ridge * t, cov + np.diag(2.0 * st.ridge)

        f, a, g, h = evaluate(theta)
        steps = 0
        while steps < max_iter and np.abs(g).max() > tol:
            step = np.linalg.solve(h, g)
            t, accepted = 1.0, False
            while t > 1e-12:
                cand = evaluate(theta - t * step)
                if cand[0] <= f or np.abs(cand[2]).max() < np.abs(g).max():
                    accepted = True
                    break
                t *= 0.5
            if not accepted:
                break
            theta = theta - t * step
            f, a, g, h = cand
            steps += 1
        self._c = _core.PairCopula(theta.tolist(), float(a))
        st.iterations += steps
        st.status = 0 if np.abs(g).max() <= st.grad_tol else 1
        cov = h - np.diag(2.0 * st.ridge)
        st.edf = float(np.trace(np.linalg.solve(h, cov)))
        return self.fit_diagnostics()

    # ---- inference ----------------------------------------------------------------------
    def covariance(
        self,
        margins: Literal["ranks", "known"] = "ranks",
        estimator: Literal["sandwich", "hessian"] = "sandwich",
    ) -> np.ndarray:
        """Estimated covariance of the fitted parameters (52 x 52).

        The fit solves ``mu(theta) + 2 R theta = mhat``, so to first order
        ``theta_hat - theta* = H^{-1} (mhat - E mhat)`` with ``H = Cov_theta(phi) + 2R`` the
        penalised Hessian, and

            Cov(theta_hat) = H^{-1} J H^{-1} / n,

        ``J`` the covariance of the per-observation scores. ``margins="ranks"`` (default) adds
        the Genest-Ghoudi-Rivest correction for pseudo-observations to the scores;
        ``margins="known"`` treats the data as exact uniforms. ``estimator="hessian"`` uses
        ``H^{-1} Cov_theta(phi) H^{-1} / n``, which equals the sandwich only for a correctly
        specified model with known margins. ``docs/theory.md`` compares their calibration.

        ``theta*`` minimises the *penalised* population objective at this ``n``: the covariance
        describes sampling noise around it, not the shrinkage bias towards 0.
        """
        st = self._fitted()
        _, _, cov = _inf.model_moments(self.parameters)
        H = cov + np.diag(2.0 * st.ridge)
        if estimator == "hessian":
            J = cov
        elif estimator == "sandwich":
            data = self._fit_data()
            if margins == "ranks":
                psi = _inf._rank_corrected_psi(data)
            elif margins == "known":
                psi = _core.features(data)
            else:
                raise ValueError(f"margins must be 'ranks' or 'known', got {margins!r}")
            psi -= psi.mean(axis=0)
            J = psi.T @ psi / st.n
        else:
            raise ValueError(f"estimator must be 'sandwich' or 'hessian', got {estimator!r}")
        Hi = np.linalg.inv(H)
        V = Hi @ J @ Hi / st.n
        return 0.5 * (V + V.T)

    def standard_errors(
        self,
        margins: Literal["ranks", "known"] = "ranks",
        estimator: Literal["sandwich", "hessian"] = "sandwich",
    ) -> np.ndarray:
        """Square roots of the diagonal of :meth:`covariance`."""
        return np.sqrt(np.diag(self.covariance(margins=margins, estimator=estimator)))

    def wald_test(
        self,
        L: np.ndarray,
        r: np.ndarray | None = None,
        margins: Literal["ranks", "known"] = "ranks",
        estimator: Literal["sandwich", "hessian"] = "sandwich",
    ) -> TestResult:
        """Wald test of the linear hypothesis ``L theta = r`` (default ``r = 0``).

        ``W = (L theta_hat - r)' (L V L')^+ (L theta_hat - r)`` with ``V`` from
        :meth:`covariance`, referred to chi-square with ``rank(L V L')`` degrees of freedom.
        ``L`` has 52 columns (one row per constraint).

        The standard errors are calibrated per coefficient, but joint tests of many constraints
        are not: the covariance of ``L theta_hat`` is ill-conditioned and its estimate noisy, and
        a 14-constraint test rejected 30-69% of null samples at the 5% level
        (docs/theory.md, section 3). Use it for one or a few constraints; for symmetry use
        :func:`atomvine.symmetry_test`.
        """
        L = np.atleast_2d(np.asarray(L, dtype=float))
        if L.shape[1] != NPARS:
            raise ValueError(f"L must have {NPARS} columns, got {L.shape[1]}")
        r = np.zeros(L.shape[0]) if r is None else np.asarray(r, dtype=float).reshape(-1)
        if r.shape != (L.shape[0],):
            raise ValueError("r must have one entry per row of L")
        V = self.covariance(margins=margins, estimator=estimator)
        d = L @ self.parameters - r
        stat, df = _inf._quadratic_form(d, L @ V @ L.T)
        p = _inf.chi2_sf(stat, df) if df else 1.0
        return TestResult(stat, df, p, f"Wald test ({estimator}, margins {margins})")

    def test_exchangeability(
        self, max_degree: int = 4, n_boot: int = 199, seed: int | None = 0
    ) -> TestResult:
        """Test ``c(u, v) = c(v, u)`` on the fitting data.

        A score test of the symmetry constraint (``theta_jk = theta_kj`` for the dependence
        terms, equal weights for the atoms that swap) with a parametric-bootstrap p-value from
        the symmetry-constrained fit. See :func:`atomvine.symmetry_test` for the arguments.
        """
        return _inf.symmetry_test(self._fit_data(), "exchangeability", max_degree, n_boot, seed)

    def test_radial_symmetry(
        self, max_degree: int = 4, n_boot: int = 199, seed: int | None = 0
    ) -> TestResult:
        """Test ``c(u, v) = c(1 - u, 1 - v)`` on the fitting data (odd-degree dependence terms
        vanish, opposite atoms equal); see :meth:`test_exchangeability`."""
        return _inf.symmetry_test(self._fit_data(), "radial", max_degree, n_boot, seed)

    # ---- symmetries of the square ---------------------------------------------------------
    def _transformed(self, ops: tuple[str, ...]) -> Bicop:
        return Bicop(_inf.apply_chain(self.parameters, ops), self.log_normalizer)

    def rotated(self, degrees: int) -> Bicop:
        """The copula rotated counter-clockwise by ``degrees`` (0, 90, 180 or 270), in
        pyvinecopulib's convention: 90 gives density ``c(u2, 1 - u1)``, 180 ``c(1 - u1, 1 - u2)``
        and 270 ``c(1 - u2, u1)``.

        Exact and without refitting: the features obey ``phi(h(u)) = S phi(u)`` for a signed
        permutation ``S`` (Hermite terms change sign with odd degree, atoms trade corners), so the
        parameters are permuted and sign-flipped and the normaliser is kept. The result carries
        no fit data.
        """
        ops = {
            0: (),
            90: ("reflect_v", "swap"),
            180: ("reflect_u", "reflect_v"),
            270: ("reflect_u", "swap"),
        }
        if degrees not in ops:
            raise ValueError("degrees must be 0, 90, 180 or 270")
        return self._transformed(ops[degrees])

    def reflected(self, axis: Literal["u1", "u2"]) -> Bicop:
        """The copula of ``(1 - U1, U2)`` (``axis="u1"``, density ``c(1 - u1, u2)``) or of
        ``(U1, 1 - U2)`` (``axis="u2"``). Exact, no refit (see :meth:`rotated`)."""
        if axis not in ("u1", "u2"):
            raise ValueError("axis must be 'u1' or 'u2'")
        return self._transformed(("reflect_u",) if axis == "u1" else ("reflect_v",))

    def transposed(self) -> Bicop:
        """The copula of ``(U2, U1)``: density ``c(u2, u1)``. Exact, no refit."""
        return self._transformed(("swap",))

    # ---- mutual information ---------------------------------------------------------------
    def mi_lower_bound(
        self,
        data: np.ndarray | None = None,
        level: float = 0.95,
        folds: int = 2,
        seed: int = 0,
    ) -> MIBound:
        """Lower bound on the mutual information ``I(U1; U2)`` in nats, with a confidence
        interval.

        For any parameters theta, the Donsker-Varadhan inequality gives

            I(U1; U2) = KL(c || Pi) >= theta . E_c[phi] - log E_Pi[exp(theta . phi)],

        with ``Pi`` the independence copula. ``E_c[phi]`` is estimated on data that did not
        choose theta, so the estimate is unbiased for a quantity that is at most the mutual
        information, and the normal interval covers that quantity. ``log E_Pi`` uses a
        quadrature that is exact for the model's clamped features, not the fit's grid.

        Parameters
        ----------
        data:
            Held-out observations, independent of the fitting data, scored with this copula's
            parameters. If ``None`` (default), the fitting data are split into ``folds`` folds
            and each fold is scored with parameters fitted (same controls) on the others.
        level:
            Confidence level of the two-sided interval; its lower end is a one-sided lower
            confidence bound at level ``(1 + level) / 2``.
        folds:
            Number of cross-fitting folds (at least 2).
        seed:
            Seed for the fold assignment.
        """
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie in (0, 1)")
        if data is not None:
            u = as_unit_array(data, 2)
            if u.shape[0] < 2:
                raise ValueError("need at least 2 held-out observations")
            groups = [self._dv_terms(u)]
            method = "holdout"
        else:
            st = self._fitted()
            data = self._fit_data()
            if folds < 2:
                raise ValueError("folds must be at least 2")
            fold = np.random.default_rng(seed).permutation(st.n) % folds
            if np.bincount(fold, minlength=folds).min() < 2:
                raise ValueError("too few observations for this many folds")
            groups = []
            for k in range(folds):
                bk = Bicop.from_data(data[fold != k], st.controls)
                groups.append(bk._dv_terms(data[fold == k]))
            method = "crossfit"
        n = sum(len(g) for g in groups)
        est = float(sum(g.sum() for g in groups) / n)
        se = float(np.sqrt(sum((len(g) / n) ** 2 * g.var(ddof=1) / len(g) for g in groups)))
        z = _inf.norm_ppf(0.5 + 0.5 * level)
        return MIBound(est, est - z * se, est + z * se, se, level, method)

    def _dv_terms(self, u: np.ndarray) -> np.ndarray:
        """Per-observation terms ``theta . phi(u_i) - log E_Pi[exp(theta . phi)]``."""
        return self.logpdf(u) + self.log_normalizer - _inf.exact_log_partition(self.parameters)

    def simulate(self, n: int, seeds: Sequence[int] = (), num_threads: int = 1) -> np.ndarray:
        """Draw ``n`` samples by inverting the conditional distribution.

        ``num_threads`` (0 = all hardware threads) splits the inversion over threads; the
        samples do not depend on it.
        """
        rng = np.random.default_rng(list(seeds) if seeds else None)
        w = rng.random((n, 2))
        u2 = self._c.hinv1(w, num_threads)
        w[:, 1] = u2
        return w

    def sample(self, n: int, seeds: Sequence[int] = (), num_threads: int = 1) -> np.ndarray:
        """Alias of :meth:`simulate` (pyvinecopulib >= 1.0 name)."""
        return self.simulate(n, seeds, num_threads)

    def density_grid(self) -> np.ndarray:
        """Density on the 256 x 256 midpoint grid (row = u1 cell, column = u2 cell)."""
        return np.asarray(self._c.density_grid()).reshape(256, 256)

    # ---- (de)serialisation -------------------------------------------------------------
    def to_dict(self) -> dict:
        out = {
            "family": self.family,
            "parameters": self.parameters.tolist(),
            "log_normalizer": self.log_normalizer,
        }
        if self._c.has_hessian:
            out["hessian"] = self.hessian.tolist()
            out["nobs"] = int(self.nobs)
        return out

    @classmethod
    def from_dict(cls, d: dict) -> Bicop:
        if d.get("family", "atoms8") != "atoms8":
            raise ValueError(f"unsupported family {d.get('family')!r}")
        return cls(
            d["parameters"],
            d["log_normalizer"],
            hessian=d.get("hessian"),
            nobs=int(d.get("nobs", 0)),
        )

    def __repr__(self) -> str:
        return f"<atomvine.Bicop atoms8, {NPARS} parameters>"
