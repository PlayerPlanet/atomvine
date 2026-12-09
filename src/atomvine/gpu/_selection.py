"""GPU-accelerated selection of the first two trees of an R-vine.

The selector mirrors the Dissmann loop in ``cpp/src/vine.cpp`` for tree 0 and
tree 1: fit every admissible pair, keep a maximum spanning tree, transform the
chosen columns with the fitted h-functions, and repeat.  Deeper trees are not
fitted yet; they are completed with independence edges so that the result is a
valid (truncated) :class:`atomvine.Vinecop`.
"""

from __future__ import annotations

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


def mst_kruskal(loglik: np.ndarray, node_pairs: np.ndarray, m: int) -> list[int]:
    """Maximum spanning tree on fitted log-likelihood, with the CPU's tie-break."""
    loglik = np.asarray(loglik, dtype=np.float64)
    node_pairs = np.asarray(node_pairs, dtype=np.int64)
    if loglik.ndim != 1 or node_pairs.shape != (loglik.shape[0], 2):
        raise ValueError("loglik and node_pairs have incompatible shapes")
    if m < 1:
        raise ValueError("m must be positive")

    order = np.argsort(-loglik, kind="stable")
    comp = list(range(m))

    def find(x: int) -> int:
        while comp[x] != x:
            x = comp[x] = comp[comp[x]]
        return x

    chosen: list[int] = []
    for oi in order:
        ra = find(int(node_pairs[oi, 0]))
        rb = find(int(node_pairs[oi, 1]))
        if ra != rb:
            comp[ra] = rb
            chosen.append(int(oi))
        if len(chosen) == m - 1:
            break
    if len(chosen) != m - 1:
        raise RuntimeError("could not span the tree")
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
        raise RuntimeError(f"candidate ({a}, {b}) violates the proximity condition")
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
    candidates = enumerate_candidates(nodes)
    if len(candidates) < len(nodes) - 1:
        raise RuntimeError("not enough candidates to span the tree")
    pairs = np.asarray([(a, b) for a, b, _ in candidates], dtype=np.int64)
    chosen = mst_kruskal(np.zeros(len(candidates)), pairs, len(nodes))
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
    """Batched GPU selector for the first one or two trees of a vine.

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
        Number of trees to fit: ``1`` or ``2``. Deeper trees are completed with
        independence edges.
    fit:
        Pair-copula fitting options.
    """

    device: str | None = None
    stat_dtype: str = "float32"
    chunk_pairs: int = 128
    compile: bool = False
    max_trees: int = 2
    fit: PairFitOptions = field(default_factory=PairFitOptions)

    def __post_init__(self) -> None:
        if self.stat_dtype not in {"float32", "float64"}:
            raise ValueError("stat_dtype must be 'float32' or 'float64'")
        if self.chunk_pairs < 1:
            raise ValueError("chunk_pairs must be at least 1")
        if self.max_trees not in {1, 2}:
            raise NotImplementedError("max_trees must be 1 or 2")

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

        with watch.stage("rank columns"):
            cols0 = _torch.rank_columns(u, device)
        with watch.stage("level tables"):
            tables = _torch.StatTables(n, model, device, dtype)

        pairs0_np = np.asarray([(a, b) for a in range(d) for b in range(a + 1, d)], dtype=np.int64)
        pairs0 = torch.as_tensor(pairs0_np, device=device)
        with watch.stage("hermite stats"):
            mh0 = _torch.hermite_stats(cols0, pairs0, tables.G, model.ij, model.ik, n)
        if compile_atoms:
            with watch.stage("atom kernel compile"):
                _torch.atom_stats(
                    cols0,
                    pairs0[: self.chunk_pairs],
                    tables,
                    model,
                    n,
                    self.chunk_pairs,
                    device,
                    compile=True,
                )
        with watch.stage("atom stats"):
            ma0 = _torch.atom_stats(
                cols0, pairs0, tables, model, n, self.chunk_pairs, device, compile=compile_atoms
            )
        newton = _torch.Newton(model, device, self.fit, n)
        with watch.stage("newton"):
            fit0 = newton.fit(torch.cat([mh0, ma0], dim=1))
        with watch.stage("host sync + mst"):
            chosen0 = mst_kruskal(fit0.mean_loglik.cpu().numpy(), pairs0_np, d)

        nodes0 = [_Node((j, j), frozenset({j})) for j in range(d)]
        tree0 = []
        for index, ci in enumerate(chosen0):
            candidate = (int(pairs0_np[ci, 0]), int(pairs0_np[ci, 1]), -1)
            tree0.append(
                _make_edge(
                    0,
                    index,
                    candidate,
                    nodes0,
                    fit0.parameters[ci].cpu().numpy(),
                    fit0.log_normalizer[ci].item(),
                    fit0.mean_loglik[ci].item(),
                    fit0.edf[ci].item(),
                    fit0.iterations[ci].item(),
                    bool(fit0.failed[ci].item()),
                )
            )
        trees = [tuple(tree0)]
        nodes = [_Node((e.a, e.b), _node_vars(e)) for e in tree0]

        candidate_fits = len(pairs0_np)
        newton_iterations = int(fit0.iterations.sum().item())
        cholesky_failures = int(fit0.failed.sum().item())

        if self.max_trees >= 2 and d > 2:
            candidates = enumerate_candidates(nodes)
            if not candidates:
                raise RuntimeError("no admissible candidates in tree 1")

            chosen0_t = torch.as_tensor(chosen0, device=device)
            theta0 = fit0.parameters[chosen0_t]
            norm0 = fit0.log_normalizer[chosen0_t]
            with watch.stage("h tables"):
                hu, hv = _torch.h_tables(theta0, norm0, model, device)

            with watch.stage("h interp"):
                edge_index = torch.arange(len(chosen0), device=device).unsqueeze(1).expand(-1, n)
                vars_a = torch.as_tensor([e.var_a for e in tree0], device=device)
                vars_b = torch.as_tensor([e.var_b for e in tree0], device=device)
                ua = tables.u_of[cols0[vars_a]]
                ub = tables.u_of[cols0[vars_b]]
                h2 = _torch.table_eval(hv, ub, ua, edge_index)
                h1 = _torch.table_eval(hu, ua, ub, edge_index)

            with watch.stage("re-rank"):
                cols1 = _torch.rank_columns(
                    torch.stack([h2, h1], dim=1).reshape(-1, n).T.contiguous(), device
                )

            pairs1_np = np.asarray(
                [
                    (
                        2 * a + (0 if shared == nodes[a].ends[0] else 1),
                        2 * b + (0 if shared == nodes[b].ends[0] else 1),
                    )
                    for a, b, shared in candidates
                ],
                dtype=np.int64,
            )
            pairs1 = torch.as_tensor(pairs1_np, device=device)
            with watch.stage("hermite stats"):
                mh1 = _torch.hermite_stats(cols1, pairs1, tables.G, model.ij, model.ik, n)
            if compile_atoms:
                with watch.stage("atom kernel compile"):
                    _torch.atom_stats(
                        cols1,
                        pairs1[: self.chunk_pairs],
                        tables,
                        model,
                        n,
                        self.chunk_pairs,
                        device,
                        compile=True,
                    )
            with watch.stage("atom stats"):
                ma1 = _torch.atom_stats(
                    cols1,
                    pairs1,
                    tables,
                    model,
                    n,
                    self.chunk_pairs,
                    device,
                    compile=compile_atoms,
                )
            with watch.stage("newton"):
                fit1 = newton.fit(torch.cat([mh1, ma1], dim=1))
            with watch.stage("host sync + mst"):
                node_pairs = np.asarray([(a, b) for a, b, _ in candidates], dtype=np.int64)
                chosen1 = mst_kruskal(fit1.mean_loglik.cpu().numpy(), node_pairs, len(nodes))

            tree1 = []
            for index, ci in enumerate(chosen1):
                tree1.append(
                    _make_edge(
                        1,
                        index,
                        candidates[ci],
                        nodes,
                        fit1.parameters[ci].cpu().numpy(),
                        fit1.log_normalizer[ci].item(),
                        fit1.mean_loglik[ci].item(),
                        fit1.edf[ci].item(),
                        fit1.iterations[ci].item(),
                        bool(fit1.failed[ci].item()),
                    )
                )
            trees.append(tuple(tree1))
            nodes = [_Node((e.a, e.b), _node_vars(e)) for e in tree1]
            candidate_fits += len(candidates)
            newton_iterations += int(fit1.iterations.sum().item())
            cholesky_failures += int(fit1.failed.sum().item())

        while len(trees) < d - 1:
            edges, nodes = _complete_independence(nodes, len(trees))
            trees.append(edges)

        metrics = watch.as_dict()
        metrics["candidate_fits"] = float(candidate_fits)
        metrics["newton_iterations"] = float(newton_iterations)
        metrics["cholesky_failures"] = float(cholesky_failures)
        metrics["fitted_trees"] = float(min(self.max_trees, d - 1))
        return SelectionResult(
            dim=d,
            n_obs=n,
            trees=tuple(trees),
            device=str(device),
            metrics=metrics,
        )


def select(data: np.ndarray, **kwargs) -> SelectionResult:
    """Select the first one or two trees of a vine on the GPU.

    This is a convenience wrapper around :class:`GpuSelector`; see its
    docstring for the keyword arguments.
    """
    return GpuSelector(**kwargs).select(data)


def select_two_trees(data: np.ndarray, **kwargs) -> SelectionResult:
    """Alias for ``select(data, max_trees=2, **kwargs)``."""
    kwargs.setdefault("max_trees", 2)
    return select(data, **kwargs)


__all__ = [
    "GpuSelector",
    "enumerate_candidates",
    "mst_kruskal",
    "select",
    "select_two_trees",
]
