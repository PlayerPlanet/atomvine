"""sink4: a grid minimum-information pair copula (experimental research preview)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .. import _core
from .._util import as_unit_array

#: Natural parameters of a sink4 copula: a 12 x 12 basis-coefficient matrix and 8 atom weights.
NPARS_SINK4 = 152
_KE = 12
_NATOMS = 8
_M = 61

#: The (lam, q) penalties that ``FitControlsSink4(auto=True)`` chooses from.
CANDIDATES = ((3.0, 4.0), (3.0, 3.0), (1.0, 3.0), (3.0, 2.0), (1.0, 2.0), (0.3, 2.0))


class ExperimentalWarning(FutureWarning):
    """Emitted once per process when an experimental feature of atomvine is first used."""


_warned = False


def _warn_experimental(stacklevel: int = 2) -> None:
    global _warned
    if _warned:
        return
    _warned = True
    warnings.warn(
        "atomvine.experimental (sink4, atoms_hs) is an experimental research preview; "
        "its API and numerics may change in any release",
        ExperimentalWarning,
        stacklevel=stacklevel + 1,
    )


@dataclass
class FitControlsSink4:
    """Options for fitting a :class:`Sink4Bicop` (experimental; see :mod:`atomvine.experimental`).

    Parameters
    ----------
    auto:
        Fit all six penalties in :data:`CANDIDATES` and keep the one with the best AIC (the
        binned log-likelihood minus twice the effective degrees of freedom). The smooth
        candidate is fitted with the exact Newton path; the others warm-start along the
        chain with lagged-Hessian (chord) steps and an approximate effective df for screening,
        and the winner (plus any candidate within a small AIC margin) is verified with an
        exact fit. Leave ``lam`` and ``q`` unset.
    lam:
        Penalty strength for ``auto=False`` (default 3.0). Basis coefficient ``Theta_ij`` gets
        the ridge weight ``(lam / n) * (rho_i + rho_j) ** q``, where ``rho_i`` is the roughness
        of basis function ``i``; atom weights get ``lam / n``.
    q:
        Penalty power for ``auto=False`` (default 4.0).
    atoms:
        Include the eight tail atoms. ``False`` pins their weights at zero.
    num_threads:
        Kept for API compatibility. Automatic fits now evaluate the penalty candidates in one
        deterministic warm-started chain on the calling thread (only the final exact
        verification uses extra workers when available), so the result does not depend on
        this setting; vine fitting parallelises across candidate edges instead.
    """

    auto: bool = True
    lam: float | None = None
    q: float | None = None
    atoms: bool = True
    num_threads: int = 1

    def _to_core(self) -> _core.Sink4FitSettings:
        if self.auto and (self.lam is not None or self.q is not None):
            raise ValueError("lam and q are chosen by auto=True; set auto=False to fix them")
        if self.num_threads < 0:
            raise ValueError("num_threads must be non-negative")
        s = _core.Sink4FitSettings()
        s.automatic = bool(self.auto)
        s.lam = 3.0 if self.lam is None else float(self.lam)
        s.q = 4.0 if self.q is None else float(self.q)
        if not (math.isfinite(s.lam) and s.lam >= 0 and math.isfinite(s.q) and s.q >= 0):
            raise ValueError("lam and q must be finite and non-negative")
        s.atoms = bool(self.atoms)
        s.num_threads = int(self.num_threads)
        return s


class Sink4Bicop:
    """A sink4 pair copula (experimental research preview; see :mod:`atomvine.experimental`).

    The API and numerics may change in any release; importing :mod:`atomvine.experimental`
    emits :class:`ExperimentalWarning`. The grid and penalty candidates are documented here
    for reproducibility of the current release, not as a stability guarantee.

    A grid minimum-information copula (Bedford, Daneshkhah and Wilson 2016): on a 61 x 61
    grid of normal scores the node probabilities are ``exp(alpha_a + beta_b + S_ab)`` with
    ``S = E^T Theta E + sum_k gamma_k F_k``, a 12-term Demmler-Reinsch spline basis ``E`` plus
    the eight tail atoms of ATOMS8. The Sinkhorn potentials ``alpha``, ``beta`` make both
    margins exactly uniform for any parameters. The density is bilinear between the nodes, so
    :meth:`cdf`, the h-functions and their inverses are exact and closed-form.

    The fit is penalised Sinkhorn-Newton on the binned data; see :class:`FitControlsSink4`.
    Compared with :class:`atomvine.Bicop` (ATOMS8, total Hermite degree 8) it trades a coarser
    resolution near the corners (the outermost nodes sit at ``z = +-3.6``) for much more
    flexibility in the body, which is what multimodal shapes need.

    Create one with :meth:`from_data`, or from stored parameters with
    ``Sink4Bicop(parameters=...)``. With no arguments it is the independence copula. Input
    arrays are ``n x 2`` pseudo-observations in ``[0, 1]``; NaN, infinite or out-of-range
    values raise ``ValueError``, as in :class:`atomvine.Bicop`.
    """

    family = "sink4"

    def __init__(
        self,
        parameters: Sequence[float] | np.ndarray | None = None,
        *,
        _core_obj: _core.Sink4Copula | None = None,
        _info: dict | None = None,
    ) -> None:
        _warn_experimental()
        self._info = _info
        if _core_obj is not None:
            self._c = _core_obj
        elif parameters is None:
            self._c = _core.Sink4Copula()
        else:
            self._c = _core.Sink4Copula.from_parameters(_as_parameters(parameters).tolist())

    # ---- construction ----------------------------------------------------------------
    @classmethod
    def from_data(cls, data: np.ndarray, controls: FitControlsSink4 | None = None) -> Sink4Bicop:
        """Fit to an ``n x 2`` array of pseudo-observations in ``[0, 1]``."""
        b = cls()
        b.fit(data, controls)
        return b

    def fit(self, data: np.ndarray, controls: FitControlsSink4 | None = None) -> None:
        """Fit in place to an ``n x 2`` array of pseudo-observations.

        The fit uses the column ranks, ``(rank + 1) / (n + 1)``: pseudo-observations from
        :func:`atomvine.to_pseudo_obs` pass through unchanged, other data in ``[0, 1]`` are
        rank-transformed first. (The fit matches the binned data to exactly uniform margins,
        so it needs data whose margins are exactly uniform too.)
        """
        u = as_unit_array(data, 2)
        if u.shape[0] < 2:
            raise ValueError("need at least 2 observations")
        c = _core.Sink4Copula.fit(u, (controls or FitControlsSink4())._to_core())
        self._c = c
        self._info = {
            "lam": c.lam,
            "q": c.q,
            "edf": c.edf,
            "nobs": c.nobs,
            "loglik": c.loglik,
            "iterations": c.iterations,
        }

    # ---- properties --------------------------------------------------------------------
    @property
    def parameters(self) -> np.ndarray:
        """The 152 natural parameters: ``Theta`` (12 x 12, row-major), then 8 atom weights."""
        return np.asarray(self._c.parameters)

    @property
    def theta(self) -> np.ndarray:
        """Coefficients of the tensor spline basis, a 12 x 12 matrix."""
        return self.parameters[: _KE * _KE].reshape(_KE, _KE)

    @property
    def gamma(self) -> np.ndarray:
        """Weights of the eight tail atoms (Clayton(2), then Gumbel(2), in four corners each)."""
        return self.parameters[_KE * _KE :]

    @property
    def edf(self) -> float:
        """Effective degrees of freedom of the penalised fit (NaN if not fitted)."""
        return float(self._info["edf"]) if self._info else math.nan

    @property
    def npars(self) -> float:
        """Number of parameters used by :meth:`aic` and :meth:`bic`.

        The effective degrees of freedom of the fit, as pyvinecopulib reports for its
        nonparametric families; 152 if the copula was not fitted.
        """
        return self.edf if self._info else float(NPARS_SINK4)

    @property
    def penalty(self) -> tuple[float, float] | None:
        """The ``(lam, q)`` penalty of the fit (chosen by AIC when ``auto=True``)."""
        return (float(self._info["lam"]), float(self._info["q"])) if self._info else None

    @property
    def nobs(self) -> int:
        """Number of observations of the fit (0 if not fitted)."""
        return int(self._info["nobs"]) if self._info else 0

    @property
    def fit_iterations(self) -> int:
        """Newton iterations used by the last fit."""
        return int(self._info["iterations"]) if self._info else 0

    @property
    def margin_error(self) -> float:
        """Largest relative deviation of the grid margins from uniform (about 1e-12)."""
        return float(self._c.margin_error)

    # ---- evaluation (all take an n x 2 array) ------------------------------------------
    def pdf(self, u: np.ndarray) -> np.ndarray:
        """Copula density."""
        return self._c.pdf(as_unit_array(u, 2))

    def logpdf(self, u: np.ndarray) -> np.ndarray:
        """Log of the copula density."""
        return self._c.logpdf(as_unit_array(u, 2))

    def cdf(self, u: np.ndarray) -> np.ndarray:
        """Copula distribution function ``C(u1, u2)``, exact for the bilinear grid density."""
        return self._c.cdf(as_unit_array(u, 2))

    def hfunc1(self, u: np.ndarray) -> np.ndarray:
        """h(u2 | u1) = P(U2 <= u2 | U1 = u1)."""
        return self._c.hfunc1(as_unit_array(u, 2))

    def hfunc2(self, u: np.ndarray) -> np.ndarray:
        """h(u1 | u2) = P(U1 <= u1 | U2 = u2)."""
        return self._c.hfunc2(as_unit_array(u, 2))

    def hinv1(self, u: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`hfunc1` in the second argument (closed form)."""
        return self._c.hinv1(as_unit_array(u, 2))

    def hinv2(self, u: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`hfunc2` in the first argument (closed form)."""
        return self._c.hinv2(as_unit_array(u, 2))

    def loglik(self, u: np.ndarray) -> float:
        """Total log-likelihood of the data."""
        return float(np.sum(self.logpdf(u)))

    def aic(self, u: np.ndarray) -> float:
        """``-2 loglik + 2 npars`` with :attr:`npars` the effective degrees of freedom."""
        return -2.0 * self.loglik(u) + 2.0 * self.npars

    def bic(self, u: np.ndarray) -> float:
        """``-2 loglik + log(n) npars`` with :attr:`npars` the effective degrees of freedom."""
        n = np.asarray(u).shape[0]
        return -2.0 * self.loglik(u) + np.log(n) * self.npars

    def simulate(self, n: int, seeds: Sequence[int] = ()) -> np.ndarray:
        """Draw ``n`` samples by inverting the conditional distribution."""
        if n < 0:
            raise ValueError("n must be non-negative")
        rng = np.random.default_rng(list(seeds) if seeds else None)
        w = rng.random((n, 2))
        u2 = self._c.hinv1(np.ascontiguousarray(w))
        return np.column_stack([w[:, 0], u2])

    def sample(self, n: int, seeds: Sequence[int] = ()) -> np.ndarray:
        """Alias of :meth:`simulate`."""
        return self.simulate(n, seeds)

    # ---- (de)serialisation -------------------------------------------------------------
    def to_dict(self) -> dict:
        """JSON-serialisable state. :meth:`from_dict` restores the copula bit for bit.

        Besides the parameters it stores the Sinkhorn scaling vectors, so the margins need not
        be solved again, and the fit summary (penalty, edf, number of observations).
        """
        return {
            "family": self.family,
            "parameters": self.parameters.tolist(),
            "scaling": [list(self._c.scaling_a), list(self._c.scaling_b)],
            "fit": None if self._info is None else {k: _plain(v) for k, v in self._info.items()},
        }

    @classmethod
    def from_dict(cls, d: dict) -> Sink4Bicop:
        if not isinstance(d, dict):
            raise ValueError("a sink4 copula dictionary must be a JSON object")
        if d.get("family") != "sink4":
            raise ValueError(f"unsupported family {d.get('family')!r}")
        if "parameters" not in d:
            raise ValueError("sink4 dictionary is missing 'parameters'")
        phi = _as_parameters(d["parameters"]).tolist()
        sc = d.get("scaling")
        if sc is not None:
            if not isinstance(sc, (list, tuple)) or len(sc) != 2:
                raise ValueError(f"scaling must be two vectors of {_M} entries")
            try:
                a, b = (np.asarray(x, dtype=float) for x in sc)
            except (TypeError, ValueError):
                raise ValueError(f"scaling must be two vectors of {_M} entries") from None
            if a.shape != (_M,) or b.shape != (_M,):
                raise ValueError(f"scaling must be two vectors of {_M} entries")
            if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
                raise ValueError("scaling entries must be finite")
            core = _core.Sink4Copula.from_scaling(phi, a.tolist(), b.tolist())
        else:
            core = _core.Sink4Copula.from_parameters(phi)
        info = d.get("fit")
        if info is not None and not isinstance(info, dict):
            raise ValueError("sink4 'fit' must be a dictionary or null")
        return cls(_core_obj=core, _info=dict(info) if info else None)

    def __repr__(self) -> str:
        if not self._info:
            return "<atomvine.experimental.Sink4Bicop sink4, not fitted>"
        lam, q = self.penalty
        return f"<atomvine.experimental.Sink4Bicop sink4, edf={self.edf:.1f}, lam={lam:g}, q={q:g}>"


def _as_parameters(parameters: Sequence[float] | np.ndarray) -> np.ndarray:
    phi = np.asarray(parameters, dtype=float).ravel()
    if phi.shape != (NPARS_SINK4,):
        raise ValueError(f"expected {NPARS_SINK4} parameters, got {np.asarray(parameters).size}")
    if not np.all(np.isfinite(phi)):
        raise ValueError("parameters must be finite")
    return phi


def _plain(x):
    """A JSON-safe Python scalar (NaN becomes None)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
