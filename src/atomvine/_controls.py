"""Fit controls, named after pyvinecopulib's ``FitControlsBicop`` / ``FitControlsVinecop``."""

from __future__ import annotations

from dataclasses import dataclass

from . import _core


@dataclass
class FitControlsBicop:
    """Options for fitting one pair copula.

    Parameters
    ----------
    max_iter:
        Maximum number of damped Newton iterations.
    grad_tol:
        Stop when the largest gradient entry falls below this value.
    """

    max_iter: int = 50
    grad_tol: float = 1e-6

    def _to_core(self) -> _core.FitOptions:
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if not self.grad_tol > 0:
            raise ValueError("grad_tol must be positive")
        o = _core.FitOptions()
        o.max_iter = int(self.max_iter)
        o.grad_tol = float(self.grad_tol)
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
    max_iter, grad_tol:
        Passed to every pair-copula fit (see :class:`FitControlsBicop`).
    """

    trunc_lvl: int | None = None
    num_threads: int = 0

    def _to_core_vine(self) -> _core.VineControls:
        if self.trunc_lvl is not None and self.trunc_lvl < 0:
            raise ValueError("trunc_lvl must be non-negative or None")
        if self.num_threads < 0:
            raise ValueError("num_threads must be non-negative")
        c = _core.VineControls()
        c.trunc_lvl = -1 if self.trunc_lvl is None else int(self.trunc_lvl)
        c.num_threads = int(self.num_threads)
        c.fit = self._to_core()
        return c
