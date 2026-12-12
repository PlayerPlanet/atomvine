"""Differentiable vine copula in PyTorch.

The pair primitives in :mod:`atomvine.torch._pair` compose into the vine recursion of
``cpp/src/vine.cpp``: every tree evaluates its edges on the pseudo-observations produced by
the previous tree, and the total log-density is the sum of the edge log-densities.  Autograd
differentiates that composition with respect to the data and to every free edge parameter, so
the hand-written reverse mode of ``docs/design/differentiable-cpu.md`` is not needed here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

try:
    import torch
    from torch.utils.checkpoint import checkpoint as _checkpoint
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "atomvine.torch requires PyTorch. Install it with: pip install 'atomvine[torch]'"
    ) from exc

from ._pair import hfunc1, hfunc2, log_partition, logpdf


def _use_side1(ends: tuple[int, int], s: int) -> bool:
    """The C++ column convention: side 1 holds when the shared node is ``ends.first``.

    For an edge (a, b), sharing a conditions a away and leaves h(b | a) on side 1; sharing b
    leaves h(a | b) on side 2.
    """
    return s < 0 or s == ends[0]


@dataclass(frozen=True)
class _Edge:
    """One vine edge: its node links, and where its parameters live."""

    a: int
    b: int
    s: int
    index: int  # row of the parameter tensor, or -1 for an independence edge


class Vinecop:
    """A differentiable R-vine copula whose pair copulas are ATOMS8.

    Build one from a fitted :class:`atomvine.Vinecop` with :meth:`from_vinecop`.  Edges the
    fit decided to be independent stay independent: they contribute nothing to the log-density
    and pass their arguments through, and they are not part of :attr:`parameters`.  Trees at
    or above the truncation level are not evaluated.

    ``recompute_normalizer=True`` (the default) evaluates each edge's log-partition ``A(theta)``
    from the current parameters, so the density stays normalised and the parameter gradient is
    exact when the parameters change.  ``False`` reuses the normalisers stored by the fit,
    which reproduces the fitted CPU object to 1e-15 but freezes ``A``: call
    :meth:`refresh_normalizers` after any change to :attr:`parameters`.
    """

    def __init__(
        self,
        dim: int,
        trees: list[list[dict]],
        trunc_lvl: int,
        *,
        dtype: torch.dtype = torch.float64,
        device: torch.device | str | None = None,
        requires_grad: bool = False,
        recompute_normalizer: bool = True,
    ) -> None:
        if dim < 2:
            raise ValueError("dimension must be at least 2")
        self.dim = int(dim)
        self._source_trees = trees
        self.trunc_lvl = max(0, min(int(trunc_lvl), len(trees)))
        self.recompute_normalizer = bool(recompute_normalizer)

        params: list[list[float]] = []
        normalizers: list[float] = []
        self._trees: list[list[_Edge]] = []
        self._index_of: dict[tuple[int, int], int] = {}
        for t, tree in enumerate(trees[: self.trunc_lvl]):
            edges: list[_Edge] = []
            for position, e in enumerate(tree):
                theta = np.asarray(e["pair_copula"]["parameters"], dtype=np.float64)
                if not np.any(theta):  # independence, as flagged by the C++ core
                    edges.append(_Edge(int(e["a"]), int(e["b"]), int(e["s"]), -1))
                    continue
                index = len(params)
                params.append(theta.tolist())
                normalizers.append(float(e["pair_copula"]["log_normalizer"]))
                self._index_of[(t, position)] = index
                edges.append(_Edge(int(e["a"]), int(e["b"]), int(e["s"]), index))
            self._trees.append(edges)

        self._dtype = dtype
        self._device = torch.device(device) if device is not None else torch.device("cpu")
        width = len(params[0]) if params else 52
        self.parameters = torch.tensor(
            params, dtype=dtype, device=self._device, requires_grad=requires_grad
        ).reshape(len(params), width)
        self._log_normalizers = torch.tensor(normalizers, dtype=dtype, device=self._device)

    # ---- construction ------------------------------------------------------------------
    @classmethod
    def from_vinecop(cls, vine, **kwargs) -> Vinecop:
        """Wrap a fitted :class:`atomvine.Vinecop`: its structure and its parameters."""
        d = vine.to_dict()
        return cls(d["dim"], d["trees"], d["trunc_lvl"], **kwargs)

    # ---- properties --------------------------------------------------------------------
    @property
    def n_edges(self) -> int:
        """Edges with free parameters, over the fitted trees."""
        return int(self.parameters.shape[0])

    @property
    def npars(self) -> int:
        return 52 * self.n_edges

    def __repr__(self) -> str:
        return (
            f"<atomvine.torch.Vinecop d={self.dim}, trunc_lvl={self.trunc_lvl}, "
            f"{self.n_edges} fitted edges, {self.npars} parameters>"
        )

    def refresh_normalizers(self) -> None:
        """Recompute the stored log-normalisers after the parameters changed."""
        with torch.no_grad():
            self._log_normalizers = log_partition(self.parameters.detach())

    # ---- evaluation --------------------------------------------------------------------
    def _normalizer(self, index: int) -> torch.Tensor | None:
        return None if self.recompute_normalizer else self._log_normalizers[index]

    def logpdf(
        self,
        u: torch.Tensor,
        *,
        n_panels: int = 8,
        n_nodes: int = 24,
        chunk: int = 8192,
        checkpoint: bool = True,
    ) -> torch.Tensor:
        """Log-density of each row of ``u`` (``[n, d]``).

        Differentiable in ``u`` and in every free edge parameter.

        ``checkpoint=True`` recomputes each edge's h-functions during the backward pass
        instead of keeping them, which bounds memory at one edge's activations at the cost of
        a second forward pass.  Turn it off when memory allows, or when no gradient is needed.
        """
        u = torch.as_tensor(u, dtype=self._dtype, device=self._device)
        if u.ndim == 1:
            u = u.unsqueeze(0)
        if u.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim} columns, got {u.shape[1]}")

        total = torch.zeros(u.shape[0], dtype=self._dtype, device=self._device)
        cols = [(u[:, j], u[:, j], (j, j)) for j in range(self.dim)]
        ntrees = len(self._trees)
        for t, tree in enumerate(self._trees):
            last = t + 1 == ntrees
            next_cols = []
            for edge in tree:
                ca, cb = cols[edge.a], cols[edge.b]
                ua = ca[0] if _use_side1(ca[2], edge.s) else ca[1]
                vb = cb[0] if _use_side1(cb[2], edge.s) else cb[1]
                ends = (edge.a, edge.b)
                if edge.index < 0:  # independence: h(b | a) = b and h(a | b) = a
                    next_cols.append((vb, ua, ends))
                    continue
                theta = self.parameters[edge.index]
                lognorm = self._normalizer(edge.index)
                if last:
                    total = total + logpdf(ua, vb, theta, lognorm)
                    next_cols.append((vb, ua, ends))
                    continue

                def step(a, b, th, ln):  # noqa: E731 - a closure, for checkpointing
                    return (
                        logpdf(a, b, th, ln),
                        hfunc1(a, b, th, ln, n_panels=n_panels, n_nodes=n_nodes, chunk=chunk),
                        hfunc2(a, b, th, ln, n_panels=n_panels, n_nodes=n_nodes, chunk=chunk),
                    )

                if checkpoint and torch.is_grad_enabled():
                    lp, h1, h2 = _checkpoint(step, ua, vb, theta, lognorm, use_reentrant=False)
                else:
                    lp, h1, h2 = step(ua, vb, theta, lognorm)
                total = total + lp
                next_cols.append((h1, h2, ends))
            cols = next_cols
        return total

    def loglik(self, u: torch.Tensor, **kwargs) -> torch.Tensor:
        """Total log-likelihood of ``u``, differentiable in ``u`` and the parameters."""
        return self.logpdf(u, **kwargs).sum()

    # ---- export ------------------------------------------------------------------------
    def to_vinecop(self):
        """An :class:`atomvine.Vinecop` with the current parameters, for the CPU path.

        The normalisers are recomputed from the parameters, so the result stays valid after an
        optimisation step.  Trees above the truncation level are dropped: they are independent
        in the fitted model and never contribute.
        """
        import atomvine as av

        trees = []
        for t, tree in enumerate(self._source_trees[: self.trunc_lvl]):
            edges = []
            for position, e in enumerate(tree):
                out = dict(e)
                index = self._index_of.get((t, position))
                if index is not None:
                    theta = self.parameters[index].detach()
                    out["pair_copula"] = {
                        "family": "atoms8",
                        "parameters": theta.cpu().numpy().tolist(),
                        "log_normalizer": float(log_partition(theta)),
                    }
                edges.append(out)
            trees.append(edges)
        return av.Vinecop.from_dict(
            {
                "format": "atomvine.Vinecop/1",
                "dim": self.dim,
                "trees": trees,
                "trunc_lvl": self.trunc_lvl,
            }
        )
