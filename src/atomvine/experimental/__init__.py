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

sink4 edges in vines are enabled with ``atomvine.FitControlsVinecop(family_set=("sink4",))``
or ``family_set=("atoms8", "sink4")`` (per-edge choice by ``selection_criterion``); vine edges
of that family are returned by ``Vinecop.get_pair_copula`` as :class:`Sink4Bicop`.
"""

from __future__ import annotations

from ._sink4 import ExperimentalWarning, FitControlsSink4, Sink4Bicop, _warn_experimental

__all__ = ["ExperimentalWarning", "FitControlsSink4", "Sink4Bicop"]

_warn_experimental(stacklevel=2)
