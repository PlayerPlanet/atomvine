"""Bivariate ATOMS8 copula with a pyvinecopulib-style interface."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from . import _core
from ._controls import FitControlsBicop
from ._util import as_unit_array

#: Number of natural parameters of an ATOMS8 pair copula.
NPARS = 52


def _method(method: str) -> bool:
    """True for the exact (quadrature) path, False for tables."""
    if method not in ("table", "exact"):
        raise ValueError(f"method must be 'table' or 'exact', got {method!r}")
    return method == "exact"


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
    def from_data(cls, data: np.ndarray, controls: FitControlsBicop | None = None) -> Bicop:
        """Fit to an ``n x 2`` array of pseudo-observations in ``[0, 1]``."""
        b = cls()
        b.fit(data, controls)
        return b

    def fit(self, data: np.ndarray, controls: FitControlsBicop | None = None) -> None:
        """Fit in place to an ``n x 2`` array of pseudo-observations."""
        u = as_unit_array(data, 2)
        if u.shape[0] < 2:
            raise ValueError("need at least 2 observations")
        self._c = _core.PairCopula.fit(u, (controls or FitControlsBicop())._to_core())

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
        """Effective degrees of freedom of the penalised fit (0 before fitting)."""
        return self._c.edf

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

    def hfunc1(self, u: np.ndarray, method: str = "table") -> np.ndarray:
        """h(u2 | u1) = P(U2 <= u2 | U1 = u1).

        h-functions are the normalised conditional distribution functions,
        ``int_0^u2 c(u1, t) dt / int_0^1 c(u1, t) dt``. ``method="table"`` (default) evaluates
        tables built once per copula, accurate to about 1e-7; ``method="exact"`` integrates
        each point by quadrature (about 1e-12, roughly 100 times slower).
        """
        u = as_unit_array(u, 2)
        return self._c.hfunc1_exact(u) if _method(method) else self._c.hfunc1(u)

    def hfunc2(self, u: np.ndarray, method: str = "table") -> np.ndarray:
        """h(u1 | u2) = P(U1 <= u1 | U2 = u2); see :meth:`hfunc1` for ``method``."""
        u = as_unit_array(u, 2)
        return self._c.hfunc2_exact(u) if _method(method) else self._c.hfunc2(u)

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

    def logpdf_grad(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """:meth:`logpdf` with its gradient ``(logpdf, grad_u, grad_theta)``, shaped as in
        :meth:`hfunc1_grad`.

        ``grad_theta`` differentiates ``theta . f(u) - A(theta)``, with ``A`` the model's
        log-partition (equal to :attr:`log_normalizer` for a fitted copula), so its mean over
        the fitting data is the gradient of the mean log-likelihood.
        """
        return self._c.logpdf_grad(as_unit_array(u, 2))

    def hinv1(self, u: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`hfunc1` in the second argument."""
        return self._c.hinv1(as_unit_array(u, 2))

    def hinv2(self, u: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`hfunc2` in the first argument."""
        return self._c.hinv2(as_unit_array(u, 2))

    def loglik(self, u: np.ndarray) -> float:
        """Total log-likelihood of the data."""
        return float(np.sum(self.logpdf(u)))

    def aic(self, u: np.ndarray) -> float:
        return -2.0 * self.loglik(u) + 2.0 * NPARS

    def bic(self, u: np.ndarray) -> float:
        n = np.asarray(u).shape[0]
        return -2.0 * self.loglik(u) + np.log(n) * NPARS

    def simulate(self, n: int, seeds: Sequence[int] = ()) -> np.ndarray:
        """Draw ``n`` samples by inverting the conditional distribution."""
        rng = np.random.default_rng(list(seeds) if seeds else None)
        w = rng.random((n, 2))
        u2 = self._c.hinv1(np.ascontiguousarray(w))
        return np.column_stack([w[:, 0], u2])

    def sample(self, n: int, seeds: Sequence[int] = ()) -> np.ndarray:
        """Alias of :meth:`simulate` (pyvinecopulib >= 1.0 name)."""
        return self.simulate(n, seeds)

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
