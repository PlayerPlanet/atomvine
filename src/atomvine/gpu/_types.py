"""Result and option types for :mod:`atomvine.gpu`."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np

from ._model import PF


@dataclass(frozen=True)
class PairFitOptions:
    """Options for the batched penalised-Newton pair-copula fit."""

    max_iter: int = 50
    grad_tol: float = 1e-6
    penalty: float = 3.0
    penalty_power: float = 3.0
    atom_weight: float = 1.0

    def __post_init__(self) -> None:
        if self.max_iter < 1:
            raise ValueError("max_iter must be at least 1")
        if not self.grad_tol > 0:
            raise ValueError("grad_tol must be positive")
        for name in ("penalty", "penalty_power", "atom_weight"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be non-negative")


@dataclass(frozen=True, eq=False)
class GpuEdge:
    """One edge of a selected vine.

    ``a`` and ``b`` index the nodes of the previous tree (variables at tree 0).
    ``s`` is the node shared by the two edges in the tree before that, or ``-1``
    at tree 0.  ``var_a`` and ``var_b`` are the conditioned variables, in the
    pair copula's argument order.
    """

    tree: int
    index: int
    a: int
    b: int
    s: int
    var_a: int
    var_b: int
    conditioning: tuple[int, ...]
    parameters: np.ndarray
    log_normalizer: float = 0.0
    mean_loglik: float = 0.0
    edf: float = 0.0
    iterations: int = 0
    failed: bool = False
    fitted: bool = True
    independent: bool = False

    def __post_init__(self) -> None:
        theta = np.array(self.parameters, dtype=np.float64, copy=True)
        if theta.shape != (PF,):
            raise ValueError(f"parameters must have shape ({PF},), got {theta.shape}")
        if not np.all(np.isfinite(theta)):
            raise ValueError("parameters contain NaN or infinite values")
        if self.var_a == self.var_b:
            raise ValueError("var_a and var_b must differ")
        if not np.isfinite(self.log_normalizer):
            raise ValueError("log_normalizer must be finite")
        theta.setflags(write=False)
        object.__setattr__(self, "parameters", theta)
        object.__setattr__(self, "conditioning", tuple(sorted(self.conditioning)))

    def __repr__(self) -> str:
        return (
            f"GpuEdge(tree={self.tree}, index={self.index}, var_a={self.var_a}, "
            f"var_b={self.var_b}, conditioning={self.conditioning}, "
            f"mean_loglik={self.mean_loglik:.6g}, fitted={self.fitted})"
        )


@dataclass(frozen=True, eq=False)
class SelectionResult:
    """The selected structure and fitted pair copulas.

    ``trees`` always contains ``dim - 1`` trees.  Trees at and above the
    requested fitting depth are completed with independence edges so that the
    result can be turned into a valid :class:`atomvine.Vinecop`.
    """

    dim: int
    n_obs: int
    trees: tuple[tuple[GpuEdge, ...], ...]
    device: str
    metrics: Mapping[str, float]
    selection_criterion: str = "aic"
    fallback: bool = False

    def __post_init__(self) -> None:
        if self.dim < 2:
            raise ValueError("dim must be at least 2")
        if self.selection_criterion not in {"aic", "bic", "loglik"}:
            raise ValueError("selection_criterion must be 'aic', 'bic' or 'loglik'")
        if len(self.trees) != self.dim - 1:
            raise ValueError(f"expected {self.dim - 1} trees, got {len(self.trees)}")
        for t, tree in enumerate(self.trees):
            if len(tree) != self.dim - 1 - t:
                raise ValueError(f"tree {t} has {len(tree)} edges, expected {self.dim - 1 - t}")
            for e in tree:
                if e.tree != t:
                    raise ValueError("edge tree index does not match its tree")
        object.__setattr__(self, "metrics", MappingProxyType(dict(self.metrics)))

    @property
    def edges(self) -> tuple[GpuEdge, ...]:
        return tuple(e for tree in self.trees for e in tree)

    @property
    def n_fitted(self) -> int:
        return sum(e.fitted for e in self.edges)

    @property
    def parameters(self) -> np.ndarray:
        edges = self.edges
        if not edges:
            return np.empty((0, PF))
        return np.stack([e.parameters for e in edges])

    @property
    def log_normalizers(self) -> np.ndarray:
        return np.asarray([e.log_normalizer for e in self.edges], dtype=np.float64)

    @property
    def mean_loglik(self) -> np.ndarray:
        return np.asarray([e.mean_loglik for e in self.edges], dtype=np.float64)

    @property
    def edf(self) -> np.ndarray:
        return np.asarray([e.edf for e in self.edges], dtype=np.float64)

    @property
    def iterations(self) -> np.ndarray:
        return np.asarray([e.iterations for e in self.edges], dtype=np.int64)

    @property
    def failed(self) -> np.ndarray:
        return np.asarray([e.failed for e in self.edges], dtype=bool)

    @property
    def independent(self) -> np.ndarray:
        return np.asarray([e.independent for e in self.edges], dtype=bool)

    def to_vinecop(self, selection_criterion: str | None = None):
        """Build an :class:`atomvine.Vinecop` from the selected edges.

        Independence decisions were already made during selection, because the
        transformed columns for the next tree depend on them.  Passing a
        different criterion here would silently produce a vine whose higher
        trees were fitted under another criterion, so it is rejected.
        """
        from .. import _core
        from .._bicop import Bicop
        from .._vinecop import Vinecop

        if selection_criterion is not None and selection_criterion != self.selection_criterion:
            raise ValueError(
                f"selection_criterion was fixed during selection ({self.selection_criterion!r})"
            )

        trees = []
        for tree in self.trees:
            edges = []
            for edge in tree:
                independent = edge.independent
                theta = np.zeros(PF) if independent else edge.parameters
                log_normalizer = 0.0 if independent else edge.log_normalizer
                core_edge = _core.VineEdge()
                core_edge.a = edge.a
                core_edge.b = edge.b
                core_edge.s = edge.s
                core_edge.var_a = edge.var_a
                core_edge.var_b = edge.var_b
                core_edge.conditioning = list(edge.conditioning)
                core_edge.pair_copula = Bicop(theta, log_normalizer)._c
                edges.append(core_edge)
            trees.append(edges)
        fitted_trees = int(self.metrics.get("fitted_trees", len(trees)))
        return Vinecop(_core.Vinecop(self.dim, trees, fitted_trees))

    def __repr__(self) -> str:
        return self.summary()

    def summary(self) -> str:
        lines = [
            f"<atomvine.gpu.SelectionResult d={self.dim}, n={self.n_obs}, "
            f"device={self.device}, criterion={self.selection_criterion}>"
        ]
        for t, tree in enumerate(self.trees):
            kept = sum(e.fitted and not e.independent for e in tree)
            independent = sum(e.independent for e in tree)
            completed = sum(not e.fitted for e in tree)
            suffix = f", {completed} completed" if completed else ""
            lines.append(
                f"  tree {t}: {len(tree)} edges, {kept} fitted, {independent} independence{suffix}"
            )
        total = self.metrics.get("total")
        if total is not None:
            lines.append(f"  total: {total * 1e3:.1f} ms")
        if self.fallback:
            lines.append("  cpu fallback: yes")
        return "\n".join(lines)


__all__ = ["GpuEdge", "PairFitOptions", "SelectionResult"]
