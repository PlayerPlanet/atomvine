"""Laplace approximation of the ATOMS8 parameter posterior.

The penalised fit maximises a Gaussian-prior log-posterior and its Newton solver ends with
the Hessian at the MAP, so the Laplace approximation is essentially free: with ``theta_hat``
the fitted parameters and ``H = nobs * hessian()`` the Hessian of the total negative
log-posterior, the posterior is ``N(theta_hat, H^{-1})``. Credible bands for parameters or
for any smooth functional of the copula (density, Kendall's tau, conditional quantiles) are
then obtained by sampling this Gaussian and evaluating the functional.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from statistics import NormalDist

import numpy as np

from ._util import as_unit_array

__all__ = ["LaplacePosterior"]

#: Target size of the draw-by-points value block in :meth:`LaplacePosterior.logpdf_bands`.
#: Rows of ``u`` are processed in blocks so peak memory stays bounded independently of the
#: number of points.
_BAND_BLOCK_BYTES = 4 * 1024 * 1024


class LaplacePosterior:
    """Gaussian Laplace approximation of a fitted ATOMS8 pair copula's posterior.

    Create with :meth:`Bicop.laplace`. Attributes
    ---------------------------------------------
    mean:
        The MAP parameters, shape ``(52,)``.
    covariance:
        Posterior covariance, shape ``(52, 52)``.
    precision:
        Posterior precision (inverse covariance), shape ``(52, 52)``.
    nobs:
        Number of observations in the fit, or ``None`` if not tracked.
    """

    def __init__(
        self,
        mean: np.ndarray,
        covariance: np.ndarray,
        precision: np.ndarray,
        *,
        nobs: int | None = None,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.covariance = np.asarray(covariance, dtype=np.float64).copy()
        self.precision = np.asarray(precision, dtype=np.float64).copy()
        self.nobs = None if nobs is None else int(nobs)

    @classmethod
    def _from_bicop(cls, bicop) -> LaplacePosterior:
        if not bicop._c.has_hessian or bicop.nobs <= 0:
            raise ValueError(
                "the Laplace posterior needs a fitted Bicop with its MAP Hessian; "
                "use Bicop.from_data or pass hessian and nobs to Bicop(...)"
            )
        precision = bicop.nobs * np.asarray(bicop.hessian, dtype=np.float64)
        precision = 0.5 * (precision + precision.T)
        if not np.all(np.isfinite(precision)):
            raise ValueError("MAP Hessian contains non-finite values")
        try:
            np.linalg.cholesky(precision)
        except np.linalg.LinAlgError as e:
            raise ValueError("MAP Hessian is not positive definite") from e
        covariance = np.linalg.inv(precision)
        covariance = 0.5 * (covariance + covariance.T)
        return cls(bicop.parameters, covariance, precision, nobs=bicop.nobs)

    @property
    def standard_error(self) -> np.ndarray:
        """Marginal posterior standard deviations of the 52 parameters."""
        return np.sqrt(np.maximum(np.diag(self.covariance), 0.0))

    @property
    def correlation(self) -> np.ndarray:
        """Posterior correlation matrix of the 52 parameters."""
        sd = self.standard_error
        denom = np.outer(sd, sd)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(denom > 0, self.covariance / denom, 0.0)
        np.fill_diagonal(corr, 1.0)
        return corr

    def credible_interval(self, level: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
        """Marginal normal credible intervals for the 52 parameters.

        Returns ``(low, high)`` arrays of shape ``(52,)`` at the given two-sided ``level``.
        """
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie strictly between 0 and 1")
        z = NormalDist().inv_cdf(0.5 + 0.5 * level)
        half = z * self.standard_error
        return self.mean - half, self.mean + half

    def sample(self, n_draws: int = 1, seeds: Sequence[int] = ()) -> np.ndarray:
        """Draw ``n_draws`` parameter vectors from the Gaussian posterior, shape ``(n, 52)``."""
        if n_draws < 1:
            raise ValueError("n_draws must be at least 1")
        rng = np.random.default_rng(list(seeds) if seeds else None)
        return rng.multivariate_normal(self.mean, self.covariance, size=int(n_draws))

    def draw_bicops(self, n_draws: int = 1, seeds: Sequence[int] = ()) -> list:
        """Draw ``n_draws`` :class:`Bicop` objects from the posterior."""
        from ._bicop import Bicop

        return [Bicop(theta) for theta in self.sample(n_draws, seeds)]

    def band(
        self,
        statistic: Callable,
        level: float = 0.95,
        n_draws: int = 1000,
        seeds: Sequence[int] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Credible band for any statistic of the copula by posterior sampling.

        ``statistic`` receives a :class:`Bicop` constructed at a posterior draw and returns
        a scalar or array. Returns the lower and upper quantiles of the draws.
        """
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie strictly between 0 and 1")
        from ._bicop import Bicop

        draws = self.sample(n_draws, seeds)
        values = np.asarray([statistic(Bicop(theta)) for theta in draws], dtype=np.float64)
        q = [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0]
        lo, hi = np.quantile(values, q, axis=0, overwrite_input=True)
        return lo, hi

    def logpdf_bands(
        self,
        u: np.ndarray,
        level: float = 0.95,
        n_draws: int = 1000,
        seeds: Sequence[int] = (),
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pointwise credible band for ``logpdf(u)`` from posterior draws."""
        from ._bicop import Bicop

        u = as_unit_array(u, 2)
        if not 0.0 < level < 1.0:
            raise ValueError("level must lie strictly between 0 and 1")
        draws = self.sample(n_draws, seeds)
        bicops = [Bicop(theta) for theta in draws]
        del draws
        n_points = len(u)
        q = [(1.0 - level) / 2.0, 1.0 - (1.0 - level) / 2.0]
        lo = np.empty(n_points, dtype=np.float64)
        hi = np.empty(n_points, dtype=np.float64)
        block = max(1, _BAND_BLOCK_BYTES // (max(1, n_draws) * 8))
        if n_points:
            # One reusable block buffer: allocating a fresh matrix per block would keep two
            # blocks live during the assignment and grow the process heap high-water mark.
            values = np.empty((n_draws, min(block, n_points)), dtype=np.float64)
            for start in range(0, n_points, block):
                stop = min(start + block, n_points)
                width = stop - start
                ub = u[start:stop]
                vb = values if width == values.shape[1] else values[:, :width]
                for k, bicop in enumerate(bicops):
                    vb[k] = bicop.logpdf(ub)
                lo_b, hi_b = np.quantile(vb, q, axis=0, overwrite_input=True)
                lo[start:stop] = lo_b
                hi[start:stop] = hi_b
        return lo, hi

    def __repr__(self) -> str:
        return f"<atomvine.LaplacePosterior nobs={self.nobs}, dimension={len(self.mean)}>"
