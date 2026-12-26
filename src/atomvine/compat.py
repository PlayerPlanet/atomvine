"""Conversion to pyvinecopulib objects.

A fitted atomvine model can be handed to pyvinecopulib, for example to use its plotting,
model diagnostics or other tooling. Each ATOMS8 (or sink4) pair copula becomes a pyvinecopulib
nonparametric (``tll``) pair copula whose interpolation grid holds its density, and the vine
keeps exactly the same structure. The grid has 30 x 30 points, so the converted
densities are close to, but not identical with, the originals, mostly in the extreme tails.

Requires the optional dependency: ``pip install atomvine[pyvinecopulib]``.
"""

from __future__ import annotations

import math

import numpy as np

from ._bicop import Bicop
from ._vinecop import Vinecop

# vinecopulib's kernel copulas interpolate the density on Phi(z) for 30 equally spaced z.
_TLL_Z = np.linspace(-3.25, 3.25, 30)


def _pv():
    try:
        import pyvinecopulib as pv
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError("this needs pyvinecopulib: pip install 'atomvine[pyvinecopulib]'") from e
    return pv


def _tll_grid_points() -> np.ndarray:
    return np.array([0.5 * math.erfc(-z / math.sqrt(2.0)) for z in _TLL_Z])


def bicop_to_pyvinecopulib(b: Bicop):
    """Return a ``pyvinecopulib.Bicop`` (family ``tll``) approximating ``b``.

    ``b`` is an ATOMS8 :class:`Bicop` or an :class:`atomvine.experimental.Sink4Bicop`.
    """
    pv = _pv()
    if getattr(b, "is_independence", False):
        return pv.Bicop()
    g = _tll_grid_points()
    uu, vv = np.meshgrid(g, g, indexing="ij")
    dens = b.pdf(np.column_stack([uu.ravel(), vv.ravel()])).reshape(30, 30)
    return pv.Bicop(family=pv.BicopFamily.tll, parameters=dens)


def vinecop_to_pyvinecopulib(v: Vinecop):
    """Return a ``pyvinecopulib.Vinecop`` with the same structure as ``v``.

    Pair copulas in the fitted trees become ``tll`` copulas holding their densities;
    trees above ``v.trunc_lvl`` are independence copulas, and the result is truncated at
    the same level.
    """
    pv = _pv()
    d = v.dim
    pcs = []
    for t in range(v.trunc_lvl):
        pcs.append([bicop_to_pyvinecopulib(v.get_pair_copula(t, e)) for e in range(d - 1 - t)])
    structure = pv.RVineStructure.from_matrix(v.matrix.astype(np.uint64))
    if v.trunc_lvl < d - 1:
        structure.truncate(v.trunc_lvl)
    return pv.Vinecop.from_structure(structure=structure, pair_copulas=pcs)


def to_pyvinecopulib(model: Bicop | Vinecop):
    """Convert an atomvine ``Bicop`` or ``Vinecop`` to its pyvinecopulib counterpart."""
    if isinstance(model, Vinecop):
        return vinecop_to_pyvinecopulib(model)
    if isinstance(model, Bicop) or getattr(model, "family", None) == "sink4":
        return bicop_to_pyvinecopulib(model)
    raise TypeError(f"cannot convert {type(model).__name__}")
