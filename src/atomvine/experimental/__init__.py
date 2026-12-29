"""Experimental research previews. The API and the numerics may change in any release.

Importing this module emits an :class:`ExperimentalWarning` (a ``FutureWarning``) once per
process. Silence it with::

    import warnings
    from atomvine.experimental import ExperimentalWarning
    warnings.simplefilter("ignore", ExperimentalWarning)

Contents
--------
:class:`Sink4Bicop`
    A grid minimum-information pair copula (sink4), fitted by penalised Sinkhorn-Newton.
:class:`FitControlsSink4`
    Its fit options.
:class:`AtomsHSBicop`
    A mixed Hermite + localised-spline grid minimum-information pair copula (ATOMS-HS),
    with double-centred tail atoms, exact uniform margins and configurable grid/basis.
:class:`FitControlsAtomsHS`
    Its fit and basis/grid configuration options.

sink4 edges in vines are enabled with ``atomvine.FitControlsVinecop(family_set=("sink4",))``
or ``family_set=("atoms8", "sink4")`` (per-edge choice by ``selection_criterion``); vine edges
of that family are returned by ``Vinecop.get_pair_copula`` as :class:`Sink4Bicop`. ATOMS-HS is
currently a pair-copula-only research preview (not yet integrated into vine selection).

Status and stability
--------------------
sink4 is **not graduated** to the top-level :mod:`atomvine` API in this release. It remains an
experimental research preview: its API and numerics may change in any release, which is what
the ``ExperimentalWarning`` (a ``FutureWarning``) announces. In particular:

- The Python names and signatures under ``atomvine.experimental`` (``Sink4Bicop``,
  ``FitControlsSink4``) and the ``"sink4"`` entry in ``FitControlsVinecop.family_set`` are
  intended to stay usable, and their common behaviour is covered by the test suite:
  fitting, ``pdf``/``logpdf``/``cdf``, ``hfunc1``/``hfunc2``, ``hinv1``/``hinv2``,
  ``simulate``/``sample``, ``loglik``/``aic``/``bic``, ``to_dict``/``from_dict``, and evaluation
  inside a :class:`atomvine.Vinecop`.
- The numerics are still research code and may be revised: the 61-node normal-score grid
  (``[-3.6, 3.6]``), the 12-term spline basis, the six automatic ``(lam, q)`` penalty
  candidates, the Sinkhorn/Newton tolerances and therefore fitted parameters and
  log-likelihoods can change between releases. Results are deterministic for a given build
  and input across thread counts and (within floating-point tolerances) across SIMD kernels.
- ``Vinecop`` dictionary format ``atomvine.Vinecop/2`` is the experimental save format for
  vines containing sink4 edges; its schema may change with sink4. Vines without sink4 edges
  keep writing the stable ``atomvine.Vinecop/1`` format.

Before graduation, a release will provide a compatibility plan: the top-level names will be
added, ``atomvine.experimental`` will remain as a re-export shim for at least one minor
release (emitting a deprecation warning), and numerical changes will be called out in the
changelog. Until then, downstream code should import sink4 from ``atomvine.experimental`` (or
use ``atomvine.FitControlsVinecop(family_set=...)`` for vine edges) and tolerate changes in
the warning category and saved parameters.
"""

from __future__ import annotations

from ._atoms_hs import AtomsHSBicop, FitControlsAtomsHS
from ._sink4 import ExperimentalWarning, FitControlsSink4, Sink4Bicop, _warn_experimental

__all__ = [
    "ExperimentalWarning",
    "FitControlsSink4",
    "Sink4Bicop",
    "FitControlsAtomsHS",
    "AtomsHSBicop",
]

_warn_experimental(stacklevel=2)
