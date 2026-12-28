"""GPU-accelerated selection of an R-vine's tree sequence.

The selector mirrors the Dissmann loop in ``cpp/src/vine.cpp``: fit every
admissible pair, keep a maximum spanning tree, apply the per-edge independence
decision, transform the chosen columns with the fitted h-functions, and repeat.
By default it fits all ``d - 1`` trees; ``max_trees`` truncates and completes
the remaining trees with independence edges.
"""

from __future__ import annotations

import math
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from .._util import as_unit_array
from ._model import PF, default_model
from ._types import GpuEdge, PairFitOptions, SelectionResult


@dataclass(frozen=True)
class _Node:
    """A node of the current tree: two ends and the variables they contain."""

    ends: tuple[int, int]
    vars: frozenset[int]


def mst_kruskal(
    loglik: np.ndarray,
    node_pairs: np.ndarray,
    m: int,
    *,
    labels: list[object] | None = None,
) -> list[int]:
    """Maximum spanning tree on fitted log-likelihood, with the CPU's tie-break.

    ``labels`` optionally restricts the tree to one edge per label.  At tree
    level ``k`` the label is the union of the two nodes' variable sets; two
    chosen edges with the same union would collapse two vertices of
    ``V_{k+1}`` into one and produce an invalid vine.
    """
    loglik = np.asarray(loglik, dtype=np.float64)
    node_pairs = np.asarray(node_pairs, dtype=np.int64)
    if loglik.ndim != 1 or node_pairs.shape != (loglik.shape[0], 2):
        raise ValueError("loglik and node_pairs have incompatible shapes")
    if labels is not None and len(labels) != loglik.shape[0]:
        raise ValueError("labels must have one entry per candidate")
    if m < 1:
        raise ValueError("m must be positive")

    order = np.argsort(-loglik, kind="stable")
    comp = list(range(m))
    used: set[object] = set()

    def find(x: int) -> int:
        while comp[x] != x:
            x = comp[x] = comp[comp[x]]
        return x

    chosen: list[int] = []
    for oi in order:
        if labels is not None and labels[oi] in used:
            continue
        ra = find(int(node_pairs[oi, 0]))
        rb = find(int(node_pairs[oi, 1]))
        if ra != rb:
            comp[ra] = rb
            chosen.append(int(oi))
            if labels is not None:
                used.add(labels[oi])
        if len(chosen) == m - 1:
            break
    if len(chosen) != m - 1:
        raise RuntimeError("could not span the tree with distinct vertex sets")
    return sorted(chosen)


def enumerate_candidates(nodes: list[_Node]) -> list[tuple[int, int, int]]:
    """Proximity condition: two nodes are candidates iff they share exactly one end."""
    candidates = []
    for a in range(len(nodes)):
        for b in range(a + 1, len(nodes)):
            shared = -1
            count = 0
            for x in nodes[a].ends:
                for y in nodes[b].ends:
                    if x == y:
                        shared = x
                        count += 1
            if count == 1:
                candidates.append((a, b, shared))
    return candidates


def _node_vars(edge: GpuEdge) -> frozenset[int]:
    return frozenset((edge.var_a, edge.var_b, *edge.conditioning))


def _valid_candidate(nodes: list[_Node], a: int, b: int) -> bool:
    """A graph-adjacent pair is a valid vine edge only if it adds one variable each."""
    va, vb = nodes[a].vars, nodes[b].vars
    return len(va - vb) == 1 and len(vb - va) == 1


def is_independent(mean_loglik: float, edf: float, n_obs: int, criterion: str) -> bool:
    """Whether an edge is replaced by the independence copula."""
    if criterion == "loglik":
        return False
    gain = n_obs * mean_loglik
    cost = edf if criterion == "aic" else 0.5 * edf * math.log(n_obs)
    return gain <= cost


def _make_edge(
    tree: int,
    index: int,
    candidate: tuple[int, int, int],
    nodes: list[_Node],
    parameters: np.ndarray,
    log_normalizer: float,
    mean_loglik: float,
    edf: float,
    iterations: int,
    failed: bool,
    *,
    fitted: bool = True,
    independent: bool = False,
) -> GpuEdge:
    a, b, shared = candidate
    va = nodes[a].vars
    vb = nodes[b].vars
    only_a = va - vb
    only_b = vb - va
    if len(only_a) != 1 or len(only_b) != 1:
        raise RuntimeError(
            f"candidate ({a}, {b}, s={shared}) at tree {tree} violates the proximity "
            f"condition: vars {sorted(va)} vs {sorted(vb)}"
        )
    return GpuEdge(
        tree=tree,
        index=index,
        a=a,
        b=b,
        s=shared,
        var_a=next(iter(only_a)),
        var_b=next(iter(only_b)),
        conditioning=tuple(sorted(va & vb)),
        parameters=parameters,
        log_normalizer=float(log_normalizer),
        mean_loglik=float(mean_loglik),
        edf=float(edf),
        iterations=int(iterations),
        failed=bool(failed),
        fitted=fitted,
        independent=independent,
    )


def _complete_independence(
    nodes: list[_Node], tree: int
) -> tuple[tuple[GpuEdge, ...], list[_Node]]:
    """Add one independence tree using an arbitrary valid spanning tree.

    The higher trees of a truncated vine do not affect the density, but the
    links must still form a valid R-vine so that ``Vinecop.matrix`` and
    ``Vinecop.logpdf`` accept the result.
    """
    if len(nodes) <= 1:
        return (), list(nodes)
    candidates = [
        candidate
        for candidate in enumerate_candidates(nodes)
        if _valid_candidate(nodes, candidate[0], candidate[1])
    ]
    if len(candidates) < len(nodes) - 1:
        raise RuntimeError("not enough valid candidates to span the tree")
    pairs = np.asarray([(a, b) for a, b, _ in candidates], dtype=np.int64)
    labels = [frozenset(nodes[a].vars | nodes[b].vars) for a, b, _ in candidates]
    chosen = mst_kruskal(np.zeros(len(candidates)), pairs, len(nodes), labels=labels)
    edges = []
    for index, ci in enumerate(chosen):
        edge = _make_edge(
            tree,
            index,
            candidates[ci],
            nodes,
            np.zeros(PF),
            0.0,
            0.0,
            0.0,
            0,
            False,
            fitted=False,
            independent=True,
        )
        edges.append(edge)
    next_nodes = [_Node((e.a, e.b), _node_vars(e)) for e in edges]
    return tuple(edges), next_nodes


@dataclass
class GpuSelector:
    """Batched GPU selector for an R-vine's tree sequence.

    Parameters
    ----------
    device:
        Torch device string. ``None`` selects CUDA when available, else CPU.
    stat_dtype:
        Precision of the sufficient-statistics gathers (``"float32"`` or
        ``"float64"``). The objective and gradient stay in float64.
    chunk_pairs:
        Number of candidate pairs per atom-kernel chunk.
    compile:
        Use ``torch.compile`` for the atom kernel. Off by default: on the
        tested torch 2.11/2.14 builds the one-time Dynamo/Inductor startup is
        several seconds, which is more than the whole eager atom pass for a
        single selection. Enable it when the selector will be called many
        times or when the atom pass dominates.
    max_trees:
        Number of trees to fit. ``None`` fits all ``d - 1`` trees; a smaller
        positive integer truncates and completes the remaining trees with
        independence edges.
    selection_criterion:
        ``"aic"``, ``"bic"`` or ``"loglik"``. The choice is applied during
        selection, before the h-transformed columns for the next tree are
        built, so the structure above an independence edge matches the CPU
        selector.
    fallback:
        ``"cpu"`` (default) falls back to ``Vinecop.from_data`` if the greedy
        GPU structure cannot be completed into a valid R-vine; ``"raise"``
        surfaces the structural error instead.
    fit:
        Pair-copula fitting options.
    """

    device: str | None = None
    stat_dtype: str = "float32"
    chunk_pairs: int = 128
    compile: bool = False
    max_trees: int | None = None
    selection_criterion: str = "aic"
    fallback: str = "cpu"
    fit: PairFitOptions = field(default_factory=PairFitOptions)

    def __post_init__(self) -> None:
        if self.stat_dtype not in {"float32", "float64"}:
            raise ValueError("stat_dtype must be 'float32' or 'float64'")
        if self.chunk_pairs < 1:
            raise ValueError("chunk_pairs must be at least 1")
        if self.max_trees is not None and self.max_trees < 1:
            raise ValueError("max_trees must be positive or None")
        if self.selection_criterion not in {"aic", "bic", "loglik"}:
            raise ValueError("selection_criterion must be 'aic', 'bic' or 'loglik'")
        if self.fallback not in {"cpu", "raise"}:
            raise ValueError("fallback must be 'cpu' or 'raise'")

    def _cpu_fallback(self, u: np.ndarray, max_trees: int, device, watch) -> SelectionResult:
        from .._controls import FitControlsVinecop
        from .._vinecop import Vinecop

        start = time.perf_counter()
        controls = FitControlsVinecop(
            trunc_lvl=max_trees, selection_criterion=self.selection_criterion
        )
        vine = Vinecop.from_data(u, controls=controls)
        elapsed = time.perf_counter() - start

        trees = []
        for level, tree in enumerate(vine._edges):
            edges = []
            for index, edge in enumerate(tree):
                pc = edge["core"].pair_copula
                edges.append(
                    GpuEdge(
                        level,
                        index,
                        edge["core"].a,
                        edge["core"].b,
                        edge["core"].s,
                        edge["core"].var_a,
                        edge["core"].var_b,
                        tuple(edge["core"].conditioning),
                        np.asarray(pc.parameters),
                        pc.log_normalizer,
                        pc.mean_loglik,
                        pc.edf,
                        pc.iterations,
                        False,
                        fitted=level < max_trees,
                        independent=pc.is_independence,
                    )
                )
            trees.append(tuple(edges))

        metrics = watch.as_dict()
        metrics["fallback"] = 1.0
        metrics["fallback_seconds"] = elapsed
        metrics["candidate_fits"] = float(vine.fit_stats["candidate_fits"])
        metrics["newton_iterations"] = float(vine.fit_stats["newton_iterations"])
        metrics["cholesky_failures"] = 0.0
        metrics["fitted_trees"] = float(max_trees)
        return SelectionResult(
            dim=u.shape[1],
            n_obs=u.shape[0],
            trees=tuple(trees),
            device=str(device),
            metrics=metrics,
            selection_criterion=self.selection_criterion,
            fallback=True,
        )

    def select(self, data: np.ndarray) -> SelectionResult:
        """Select the structure and fit the requested trees."""
        u = as_unit_array(data)
        n, d = u.shape
        if d < 2:
            raise ValueError("need at least 2 columns")
        if n < 10:
            raise ValueError("need at least 10 observations")

        from . import _torch

        torch = _torch.torch
        device = _torch.resolve_device(self.device)
        compile_atoms = self.compile
        dtype = torch.float32 if self.stat_dtype == "float32" else torch.float64
        model = default_model()
        watch = _torch.Stopwatch(device)
        max_trees = d - 1 if self.max_trees is None else min(self.max_trees, d - 1)

        with watch.stage("rank columns"):
            cols0 = _torch.rank_columns(u, device)
        with watch.stage("level tables"):
            tables = _torch.StatTables(n, model, device, dtype)

        newton = _torch.Newton(model, device, self.fit, n)
        nodes = [_Node((j, j), frozenset({j})) for j in range(d)]
        ranks1 = cols0
        ranks2 = cols0
        trees: list[tuple[GpuEdge, ...]] = []
        candidate_fits = 0
        newton_iterations = 0
        cholesky_failures = 0

        try:
            for level in range(max_trees):
                m = len(nodes)
                if level == 0:
                    candidates = [(a, b, -1) for a in range(m) for b in range(a + 1, m)]
                else:
                    candidates = enumerate_candidates(nodes)
                candidates = [
                    candidate
                    for candidate in candidates
                    if _valid_candidate(nodes, candidate[0], candidate[1])
                ]
                if len(candidates) < m - 1:
                    raise RuntimeError(
                        f"tree {level} has only {len(candidates)} valid candidates, needs {m - 1}"
                    )

                cols = torch.stack((ranks1, ranks2), dim=1).reshape(-1, n)
                pairs_np = np.asarray(
                    [
                        (
                            2 * a + (0 if shared < 0 or shared == nodes[a].ends[0] else 1),
                            2 * b + (0 if shared < 0 or shared == nodes[b].ends[0] else 1),
                        )
                        for a, b, shared in candidates
                    ],
                    dtype=np.int64,
                )
                pairs = torch.as_tensor(pairs_np, device=device)

                with watch.stage("hermite stats"):
                    mh = _torch.hermite_stats(cols, pairs, tables.G, model.ij, model.ik, n)
                if compile_atoms:
                    with watch.stage("atom kernel compile"):
                        _torch.atom_stats(
                            cols,
                            pairs[: self.chunk_pairs],
                            tables,
                            model,
                            n,
                            self.chunk_pairs,
                            device,
                            compile=True,
                        )
                with watch.stage("atom stats"):
                    ma = _torch.atom_stats(
                        cols,
                        pairs,
                        tables,
                        model,
                        n,
                        self.chunk_pairs,
                        device,
                        compile=compile_atoms,
                    )
                with watch.stage("newton"):
                    fit = newton.fit(torch.cat([mh, ma], dim=1))
                with watch.stage("host sync + mst"):
                    node_pairs = np.asarray([(a, b) for a, b, _ in candidates], dtype=np.int64)
                    labels = [frozenset(nodes[a].vars | nodes[b].vars) for a, b, _ in candidates]
                    p = len(candidates)
                    host_fit = (
                        torch.cat(
                            (
                                fit.mean_loglik,
                                fit.iterations.to(torch.float64),
                                fit.failed.to(torch.float64),
                            )
                        )
                        .cpu()
                        .numpy()
                    )
                    chosen = mst_kruskal(host_fit[:p], node_pairs, m, labels=labels)
                    newton_iterations += int(host_fit[p : 2 * p].sum())
                    cholesky_failures += int(host_fit[2 * p :].sum())

                chosen_t = torch.as_tensor(chosen, device=device)
                n_chosen = len(chosen)
                host_chosen = (
                    torch.cat(
                        (
                            fit.parameters[chosen_t].reshape(-1),
                            fit.log_normalizer[chosen_t],
                            fit.mean_loglik[chosen_t],
                            fit.edf[chosen_t],
                            fit.iterations[chosen_t].to(torch.float64),
                            fit.failed[chosen_t].to(torch.float64),
                        )
                    )
                    .cpu()
                    .numpy()
                )
                fit_params = host_chosen[: n_chosen * PF].reshape(n_chosen, PF)
                offset = n_chosen * PF
                fit_norms = host_chosen[offset : offset + n_chosen]
                fit_lls = host_chosen[offset + n_chosen : offset + 2 * n_chosen]
                fit_edfs = host_chosen[offset + 2 * n_chosen : offset + 3 * n_chosen]
                fit_iters = host_chosen[offset + 3 * n_chosen : offset + 4 * n_chosen]
                fit_failed = host_chosen[offset + 4 * n_chosen :] > 0.5

                tree = []
                for index, ci in enumerate(chosen):
                    mean_loglik = float(fit_lls[index])
                    edf = float(fit_edfs[index])
                    independent = is_independent(mean_loglik, edf, n, self.selection_criterion)
                    tree.append(
                        _make_edge(
                            level,
                            index,
                            candidates[ci],
                            nodes,
                            fit_params[index],
                            float(fit_norms[index]),
                            mean_loglik,
                            edf,
                            int(fit_iters[index]),
                            bool(fit_failed[index]),
                            independent=independent,
                        )
                    )
                trees.append(tuple(tree))
                candidate_fits += len(candidates)
                nodes = [_Node((e.a, e.b), _node_vars(e)) for e in tree]

                if level + 1 == max_trees:
                    break

                theta = fit.parameters[chosen_t].clone()
                norm = fit.log_normalizer[chosen_t].clone()
                independent_mask = torch.as_tensor(
                    [edge.independent for edge in tree], device=device, dtype=torch.bool
                )
                theta[independent_mask] = 0.0
                norm[independent_mask] = 0.0
                with watch.stage("h tables"):
                    hu, hv = _torch.h_tables(theta, norm, model, device)
                with watch.stage("h interp"):
                    edge_index = torch.arange(len(chosen), device=device).unsqueeze(1).expand(-1, n)
                    col_a = torch.as_tensor(pairs_np[chosen, 0], device=device)
                    col_b = torch.as_tensor(pairs_np[chosen, 1], device=device)
                    ua = tables.u_of[cols[col_a]]
                    ub = tables.u_of[cols[col_b]]
                    h2 = _torch.table_eval(hv, ub, ua, edge_index)
                    h1 = _torch.table_eval(hu, ua, ub, edge_index)
                    h2 = torch.where(independent_mask.unsqueeze(1), ub, h2)
                    h1 = torch.where(independent_mask.unsqueeze(1), ua, h1)
                with watch.stage("re-rank"):
                    next_ranks = _torch.rank_columns(
                        torch.stack([h2, h1], dim=1).reshape(-1, n).T.contiguous(), device
                    )
                    ranks1 = next_ranks[0::2]
                    ranks2 = next_ranks[1::2]

            while len(trees) < d - 1:
                edges, nodes = _complete_independence(nodes, len(trees))
                trees.append(edges)

        except RuntimeError as exc:
            if self.fallback != "cpu":
                raise
            warnings.warn(
                f"GPU structure could not be completed ({exc}); falling back to CPU",
                RuntimeWarning,
                stacklevel=2,
            )
            return self._cpu_fallback(u, max_trees, device, watch)
        metrics = watch.as_dict()
        metrics["candidate_fits"] = float(candidate_fits)
        metrics["newton_iterations"] = float(newton_iterations)
        metrics["cholesky_failures"] = float(cholesky_failures)
        metrics["fitted_trees"] = float(max_trees)
        return SelectionResult(
            dim=d,
            n_obs=n,
            trees=tuple(trees),
            device=str(device),
            metrics=metrics,
            selection_criterion=self.selection_criterion,
        )


def select(data: np.ndarray, **kwargs) -> SelectionResult:
    """Select a vine structure on the GPU.

    This is a convenience wrapper around :class:`GpuSelector`; see its
    docstring for the keyword arguments. By default all ``d - 1`` trees are
    fitted.
    """
    return GpuSelector(**kwargs).select(data)


def select_two_trees(data: np.ndarray, **kwargs) -> SelectionResult:
    """Truncated alias for ``select(data, max_trees=2, **kwargs)``."""
    kwargs.setdefault("max_trees", 2)
    return select(data, **kwargs)


__all__ = [
    "GpuSelector",
    "enumerate_candidates",
    "mst_kruskal",
    "select",
    "select_two_trees",
]
