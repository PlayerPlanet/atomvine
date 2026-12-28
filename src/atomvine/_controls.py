"""Fit controls, named after pyvinecopulib's ``FitControlsBicop`` / ``FitControlsVinecop``."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

from . import _core

if TYPE_CHECKING:  # importing atomvine.experimental emits its ExperimentalWarning
    from .experimental import FitControlsSink4

#: Pair-copula families a vine edge can use.
FAMILIES = ("atoms8", "sink4")


@dataclass
class FitControlsBicop:
    """Options for fitting one pair copula.

    Parameters
    ----------
    max_iter:
        Maximum number of damped Newton iterations.
    grad_tol:
        Stop when the largest gradient entry falls below this value.
    penalty:
        Strength ``lambda`` of the small-sample penalty. The fit maximises the mean
        log-likelihood minus ``(lambda / n) * sum_p w_p * theta_p**2``, a Gaussian prior on the
        natural parameters, so the penalty fades as ``n`` grows. ``0`` gives the plain
        maximum-likelihood fit, which overfits below a few thousand observations.
    penalty_power:
        The Hermite term ``He_j(z_u) He_k(z_v)`` gets weight ``w = (j + k) ** penalty_power``,
        so rougher terms are shrunk harder. Tail atoms get weight 1.
    marginal_penalty:
        Multiplier on ``w`` for the 16 pure-marginal Hermite terms (``j = 0`` or ``k = 0``).
        Matching their moments is what keeps the copula's margins uniform, so shrinking them
        distorts the margins; ``1`` applies the plain weight, ``0`` leaves them unpenalised.
    """

    max_iter: int = 50
    grad_tol: float = 1e-6
    penalty: float = 3.0
    penalty_power: float = 3.0
    marginal_penalty: float = 1.0

    def _to_core(self) -> _core.FitOptions:
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if not self.grad_tol > 0:
            raise ValueError("grad_tol must be positive")
        o = _core.FitOptions()
        o.max_iter = int(self.max_iter)
        o.grad_tol = float(self.grad_tol)
        if self.penalty < 0 or self.penalty_power < 0 or self.marginal_penalty < 0:
            raise ValueError("penalty, penalty_power and marginal_penalty must be non-negative")
        o.penalty = float(self.penalty)
        o.penalty_power = float(self.penalty_power)
        o.marginal_penalty = float(self.marginal_penalty)
        return o


@dataclass
class FitControlsVinecop(FitControlsBicop):
    """Options for selecting and fitting a vine copula.

    Parameters
    ----------
    trunc_lvl:
        Number of trees to fit; ``None`` fits all ``d - 1`` trees. Pair copulas above the
        truncation level are independence copulas.
    num_threads:
        Worker threads for fitting candidate pairs; ``0`` uses every hardware thread.
    selection_criterion:
        How each edge chooses its pair copula: ``"aic"`` (default) or ``"bic"`` score every
        fit by its log-likelihood penalised by its effective degrees of freedom, pick the best
        family in ``family_set`` and then keep it only if it beats the independence copula;
        ``"loglik"`` picks the family with the highest log-likelihood and never chooses
        independence.
    family_set:
        Pair-copula families each edge may use: ``("atoms8",)`` (default), ``("sink4",)`` or
        ``("atoms8", "sink4")``, which fits both on every candidate edge and keeps the one
        ``selection_criterion`` prefers. The independence copula is governed by
        ``selection_criterion``, as for ATOMS8-only vines. ``"sink4"`` is an experimental
        research preview (see :mod:`atomvine.experimental`); using it emits an
        ``ExperimentalWarning`` once per process.
    sink4_controls:
        :class:`atomvine.experimental.FitControlsSink4` for the sink4 fits (default: automatic
        penalty choice by AIC). Its ``num_threads`` is ignored: edges are fitted in parallel
        with ``num_threads`` threads, one edge per thread.
    max_iter, grad_tol, penalty, penalty_power, marginal_penalty:
        Passed to every ATOMS8 pair-copula fit (see :class:`FitControlsBicop`).
    """

    trunc_lvl: int | None = None
    num_threads: int = 0
    selection_criterion: str = "aic"
    family_set: Sequence[str] = ("atoms8",)
    sink4_controls: FitControlsSink4 | None = None

    def _to_core_vine(self) -> _core.VineControls:
        if self.trunc_lvl is not None and self.trunc_lvl < 0:
            raise ValueError("trunc_lvl must be non-negative or None")
        if self.num_threads < 0:
            raise ValueError("num_threads must be non-negative")
        c = _core.VineControls()
        c.trunc_lvl = -1 if self.trunc_lvl is None else int(self.trunc_lvl)
        c.num_threads = int(self.num_threads)
        crit = {"loglik": 0, "aic": 1, "bic": 2}
        if self.selection_criterion not in crit:
            raise ValueError("selection_criterion must be 'aic', 'bic' or 'loglik'")
        c.indep_criterion = crit[self.selection_criterion]
        c.fit = self._to_core()
        fams = (self.family_set,) if isinstance(self.family_set, str) else tuple(self.family_set)
        bad = [f for f in fams if f not in FAMILIES]
        if bad or not fams:
            raise ValueError(
                f"family_set must be a non-empty subset of {FAMILIES}, got {self.family_set!r}"
            )
        c.family_atoms8 = "atoms8" in fams
        c.family_sink4 = "sink4" in fams
        if c.family_sink4:
            from .experimental._sink4 import FitControlsSink4, _warn_experimental

            _warn_experimental(stacklevel=3)
            c.sink4 = (self.sink4_controls or FitControlsSink4())._to_core()
        elif self.sink4_controls is not None:
            raise ValueError("sink4_controls is set but 'sink4' is not in family_set")
        return c
