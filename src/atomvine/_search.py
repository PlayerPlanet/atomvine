"""Random-search structure learning with a model confidence set.

Follows Vatter and Nagler, *Throwing Vines at the Wall* (arXiv:2510.20035): draw candidate
R-vine structures uniformly, fit them on a training split, score them by their held-out
negative log-likelihood, and test them with the discrete-argmin model confidence set
(DA-MCS-marg, Algorithm 2 / Appendix A.3 of the paper).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from statistics import NormalDist

import numpy as np

from . import _core
from ._controls import FitControlsVinecop
from ._structure import RVineStructure, _edges_from_matrix, _sampling_key
from ._util import as_unit_array
from ._vinecop import Vinecop


def _da_mcs_marg(losses: np.ndarray, alpha: float) -> np.ndarray:
    """DA-MCS-marg confidence set indices for per-observation losses ``(n_val, M)``.

    Implements Algorithm 2 / Appendix A.1 of Vatter and Nagler (arXiv:2510.20035).
    Lower loss is better; the set keeps candidate ``r`` when the one-sided Student
    statistic against its strongest competitor on the first half of the validation rows,
    evaluated on the second half, is at most ``Phi^{-1}(1 - alpha)``.
    """
    L = np.asarray(losses, dtype=np.float64)
    if L.ndim != 2:
        raise ValueError("losses must be a 2-D array")
    if not (isinstance(alpha, (int, float, np.floating, np.integer)) and 0.0 < alpha < 1.0):
        raise ValueError("mcs_alpha must lie strictly between 0 and 1")
    if not np.all(np.isfinite(L)):
        raise ValueError("losses contain non-finite values")
    n_val, M = L.shape
    if M == 0:
        return np.empty(0, dtype=np.int64)
    if M == 1:
        return np.array([0], dtype=np.int64)
    if n_val < 3:
        raise ValueError("need at least 3 validation observations for the MCS test")

    # I_1 = rows 0..h-1, I_2 = rows h..N-1 (Appendix A.3 splits the validation indices in order).
    h = n_val // 2
    L1 = L[:h]
    L2 = L[h:]
    n2 = L2.shape[0]
    cost1 = L1.sum(axis=0)
    # Stable sort makes ties break by the smallest candidate index, as required.
    order = np.argsort(cost1, kind="stable")
    s0, s1 = int(order[0]), int(order[1])
    z = NormalDist().inv_cdf(1.0 - float(alpha))

    survivors = []
    for r in range(M):
        mhat = s0 if r != s0 else s1
        delta = L2[:, r] - L2[:, mhat]
        mean = float(np.mean(delta))
        var = float(np.sum((delta - mean) ** 2) / (n2 - 1))
        if var <= 0.0:
            stat = 0.0 if mean <= 0.0 else np.inf
        else:
            stat = np.sqrt(n2) * mean / np.sqrt(var)
        if stat <= z:
            survivors.append(r)
    return np.asarray(survivors, dtype=np.int64)


@dataclass
class StructureSearchResult:
    """Result of :func:`select_structure`.

    Attributes
    ----------
    best:
        The winning vine: refitted on all of ``u`` when ``refit=True``, otherwise the
        training-split fit of candidate :attr:`best_index`.
    mcs:
        Indices of the model confidence set, or ``None`` when ``mcs_alpha=None``.
    losses:
        ``(n_val, M)`` array of per-observation validation negative log-likelihoods
        (``-logpdf``) on the hold-out rows.
    structures:
        Candidate R-vine structures, in candidate order.
    dissmann_in_mcs:
        Whether the Dissmann structure (candidate 0) is in the MCS. ``False`` if
        Dissmann was not included or the MCS was skipped.
    best_index:
        Index of the candidate with the smallest mean validation loss.
    """

    best: Vinecop
    mcs: np.ndarray | None
    losses: np.ndarray
    structures: list[RVineStructure]
    dissmann_in_mcs: bool
    best_index: int


def select_structure(
    u: np.ndarray,
    n_structures: int = 100,
    sampler: str = "uniform",
    holdout: float = 0.25,
    mcs_alpha: float | None = 0.05,
    include_dissmann: bool = True,
    trunc_lvl: int | None = None,
    refit: bool = True,
    controls: FitControlsVinecop | None = None,
    seed: int = 0,
) -> StructureSearchResult:
    """Select an R-vine structure by random search on a hold-out split.

    Parameters
    ----------
    u:
        ``n x d`` array of pseudo-observations in ``[0, 1]``. Rows are split randomly
        (reproducibly from ``seed``) into training and validation parts.
    n_structures:
        Total number of candidate structures ``M`` fitted and compared, including the
        Dissmann candidate when ``include_dissmann=True`` (so ``M - 1`` random
        structures in that case). If ``trunc_lvl`` is set, candidates with identical
        first-tree truncations are deduplicated, so fewer than ``n_structures`` may
        be returned when the truncated candidate space is exhausted.
    sampler:
        ``"uniform"`` (default): uniform R-vine structures via
        :meth:`RVineStructure.sample` (Joe 2014, Algorithm 13). Other samplers are
        not implemented yet and raise ``ValueError``.
    holdout:
        Fraction of the rows held out for validation, in ``(0, 1)`` (default ``0.25``).
    mcs_alpha:
        Significance level of the DA-MCS test, in ``(0, 1)`` (default ``0.05``).
        ``None`` skips the confidence set (``result.mcs`` is then ``None``).
    include_dissmann:
        If ``True`` (default), candidate 0 is the greedy Dissmann structure fitted
        on the training split.
    trunc_lvl:
        Number of trees to fit for every candidate. ``None`` (default) uses
        ``controls.trunc_lvl`` (all ``d - 1`` trees unless that is set). This argument
        overrides ``controls.trunc_lvl`` when both are given.
    refit:
        If ``True`` (default), refit the winning structure on all of ``u``. Otherwise
        return its training-split fit.
    controls:
        :class:`FitControlsVinecop` for the pair-copula fits and search. Its
        ``num_threads`` sets the number of candidates fitted concurrently (the Dissmann
        candidate and the final refit also use it); results do not depend on it.
    seed:
        Non-negative integer seed. The split and candidate ``m`` are generated from
        it deterministically, independent of thread scheduling.

    Returns
    -------
    StructureSearchResult
        With ``best``, ``mcs``, ``losses``, ``structures``, ``dissmann_in_mcs`` and
        ``best_index``.

    Notes
    -----
    The validation losses are negative log-densities on rows ranked by their supplied
    values. If ``u`` is obtained from :func:`to_pseudo_obs` on the full sample, compute
    pseudo-observations on the training split instead when leakage matters (or pass
    already uniform copula data, as in synthetic experiments).
    """
    if not isinstance(sampler, str) or sampler != "uniform":
        raise ValueError(
            "sampler must be 'uniform' (random-weight/tree samplers are not implemented), "
            f"got {sampler!r}"
        )
    if isinstance(n_structures, bool) or not isinstance(n_structures, (int, np.integer)):
        raise TypeError("n_structures must be an integer")
    n_structures = int(n_structures)
    if n_structures < 1:
        raise ValueError("n_structures must be at least 1")
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
        raise TypeError("seed must be an integer")
    seed = int(seed)
    if seed < 0:
        raise ValueError("seed must be non-negative")
    if not isinstance(holdout, (int, float, np.floating, np.integer)) or not (
        0.0 < float(holdout) < 1.0
    ):
        raise ValueError("holdout must lie strictly between 0 and 1")
    holdout = float(holdout)
    if mcs_alpha is not None and (
        isinstance(mcs_alpha, bool)
        or not isinstance(mcs_alpha, (int, float, np.floating, np.integer))
        or not (0.0 < float(mcs_alpha) < 1.0)
    ):
        raise ValueError("mcs_alpha must lie strictly between 0 and 1 or be None")
    if isinstance(trunc_lvl, bool) or (
        trunc_lvl is not None and not isinstance(trunc_lvl, (int, np.integer))
    ):
        raise TypeError("trunc_lvl must be a non-negative integer or None")
    if trunc_lvl is not None and int(trunc_lvl) < 0:
        raise ValueError("trunc_lvl must be non-negative or None")
    if not isinstance(include_dissmann, (bool, np.bool_)):
        raise TypeError("include_dissmann must be a boolean")
    if not isinstance(refit, (bool, np.bool_)):
        raise TypeError("refit must be a boolean")
    if controls is not None and not isinstance(controls, FitControlsVinecop):
        raise TypeError("controls must be a FitControlsVinecop or None")

    u = as_unit_array(u)
    n, d = u.shape
    if d < 2:
        raise ValueError("need at least 2 columns")
    base_controls = controls or FitControlsVinecop()
    eff_trunc: int | None
    if trunc_lvl is not None:
        eff_trunc = int(trunc_lvl)
    else:
        eff_trunc = None if base_controls.trunc_lvl is None else int(base_controls.trunc_lvl)
    if eff_trunc is not None and eff_trunc < 0:
        raise ValueError("trunc_lvl must be non-negative or None")
    search_controls = replace(base_controls, trunc_lvl=eff_trunc)
    depth = d - 1 if eff_trunc is None else min(eff_trunc, d - 1)

    n_val = int(np.floor(holdout * n))
    n_train = n - n_val
    if n_val < 1:
        raise ValueError(f"holdout={holdout} leaves no validation observations")
    if n_train < 10:
        raise ValueError(
            f"holdout={holdout} leaves {n_train} training observations; need at least 10"
        )

    split_rng = np.random.default_rng(np.random.SeedSequence([seed, 0x5EED]))
    perm = split_rng.permutation(n)
    u_train = np.ascontiguousarray(u[perm[:n_train]])
    u_val = np.ascontiguousarray(u[perm[n_train:]])

    candidates: list[RVineStructure] = []
    keys: set[tuple] = set()
    if include_dissmann:
        dissmann_vine = Vinecop.from_data(u_train, controls=search_controls)
        diss_struct = RVineStructure.from_matrix(dissmann_vine.matrix)
        candidates.append(diss_struct)
        keys.add(_sampling_key(diss_struct.matrix, d, depth))

    max_attempts = max(100, 20 * n_structures)
    attempt = 0
    random_index = 0
    while len(candidates) < n_structures and attempt < max_attempts:
        attempt += 1
        s = RVineStructure.sample(d, natural_order=False, seeds=[seed, random_index])
        random_index += 1
        key = _sampling_key(s.matrix, d, depth)
        if key in keys:
            continue
        keys.add(key)
        candidates.append(s)

    if mcs_alpha is not None and len(candidates) > 1 and n_val < 3:
        raise ValueError("need at least 3 validation observations for the MCS test")

    plans = [_edges_from_matrix(s.matrix, d, validate=False) for s in candidates]
    ctl_core = search_controls._to_core_vine()
    losses = _core.Vinecop.fit_structures_losses(u_train, plans, ctl_core, u_val)
    losses = np.ascontiguousarray(losses, dtype=np.float64)
    best_idx = int(np.argmin(losses.mean(axis=0)))
    mcs = None
    if mcs_alpha is not None:
        mcs = _da_mcs_marg(losses, float(mcs_alpha))
    dissmann_in_mcs = bool(include_dissmann and mcs is not None and 0 in mcs)

    if refit:
        best = Vinecop.from_data(u, controls=search_controls, structure=candidates[best_idx])
    else:
        # The loss-only batch fit discards candidate vines; refit just the winner on the
        # training split (deterministic and identical to the discarded candidate fit).
        best_core, _ = _core.Vinecop.fit_structures(
            u_train, [plans[best_idx]], ctl_core, u_val
        )
        best = Vinecop(best_core[0])

    return StructureSearchResult(
        best=best,
        mcs=mcs,
        losses=losses,
        structures=candidates,
        dissmann_in_mcs=dissmann_in_mcs,
        best_index=best_idx,
    )
