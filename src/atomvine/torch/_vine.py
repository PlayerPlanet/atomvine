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

from ._pair import hfunc1, hfunc2, hinv1, hinv2, log_partition, logpdf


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


def _sampling_order(dim: int, trees: list[list[dict]]) -> list[tuple[int, list[int]]]:
    """Variable order and partners for Rosenblatt traversals, from the R-vine matrix.

    This mirrors ``_build_matrix`` / ``_Sampler.order`` in :mod:`atomvine._vinecop`, but
    works on the serialized edge dictionaries stored by :class:`Vinecop`.
    """
    if len(trees) < dim - 1:
        raise ValueError("Rosenblatt transforms need the full sequence of trees")
    remaining = [
        [
            {
                "var_a": int(e["var_a"]),
                "var_b": int(e["var_b"]),
                "conditioning": tuple(int(x) for x in e["conditioning"]),
            }
            for e in tree
        ]
        for tree in trees
    ]
    matrix = np.zeros((dim, dim), dtype=np.int64)
    for col in range(dim - 1):
        top = dim - 2 - col
        x = remaining[top][0]["var_a"]
        partners: list[int] = []
        for t in range(top + 1):
            cond = set(partners)
            match = None
            for k, e in enumerate(remaining[t]):
                if x in (e["var_a"], e["var_b"]) and set(e["conditioning"]) == cond:
                    match = k
                    break
            if match is None:
                raise RuntimeError("could not build the R-vine matrix (inconsistent edge sets)")
            e = remaining[t].pop(match)
            a, b = e["var_a"], e["var_b"]
            y = b if a == x else a
            partners.append(y)
            matrix[t, col] = y + 1
        matrix[dim - 1 - col, col] = x + 1
    used = {int(matrix[dim - 1 - c, c]) - 1 for c in range(dim - 1)}
    (last,) = set(range(dim)) - used
    matrix[0, dim - 1] = last + 1
    order = [(int(matrix[0, dim - 1]) - 1, [])]
    for col in range(dim - 2, -1, -1):
        x = int(matrix[dim - 1 - col, col]) - 1
        partners = [int(matrix[t, col]) - 1 for t in range(dim - 1 - col)]
        order.append((x, partners))
    return order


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

        # (conditioned variable, conditioning set) -> edge giving F(var | D).
        self._by_nodeset: dict[
            tuple[int, frozenset[int]], tuple[_Edge, int, int, frozenset[int]]
        ] = {}
        for t, tree in enumerate(self._trees):
            for position, edge in enumerate(tree):
                e = self._source_trees[t][position]
                a, b = int(e["var_a"]), int(e["var_b"])
                Dlow = frozenset(int(x) for x in e["conditioning"])
                self._by_nodeset[(a, Dlow | {b})] = (edge, a, b, Dlow)
                self._by_nodeset[(b, Dlow | {a})] = (edge, a, b, Dlow)
        self._order: list[tuple[int, list[int]]] | None = None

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

    # ---- Rosenblatt transform ----------------------------------------------------------
    def _rosenblatt_order(self) -> list[tuple[int, list[int]]]:
        if self._order is None:
            self._order = _sampling_order(self.dim, self._source_trees)
        return self._order

    def _conditional(
        self,
        var: int,
        D: frozenset[int],
        U: dict[int, torch.Tensor],
        memo: dict[tuple[int, frozenset[int]], torch.Tensor],
        *,
        n_panels: int,
        n_nodes: int,
        chunk: int,
    ) -> torch.Tensor:
        """``F(var | D)`` at the data, via the recursive pair-copula decomposition."""
        if not D:
            return U[var]
        key = (var, D)
        if key in memo:
            return memo[key]
        edge, a, b, Dlow = self._by_nodeset[key]
        ua = self._conditional(a, Dlow, U, memo, n_panels=n_panels, n_nodes=n_nodes, chunk=chunk)
        ub = self._conditional(b, Dlow, U, memo, n_panels=n_panels, n_nodes=n_nodes, chunk=chunk)
        if edge.index < 0:  # independence: h(a | b) = a and h(b | a) = b
            out = ua if var == a else ub
        else:
            theta = self.parameters[edge.index]
            log_norm = self._normalizer(edge.index)
            hfunc = hfunc2 if var == a else hfunc1
            out = hfunc(ua, ub, theta, log_norm, n_panels=n_panels, n_nodes=n_nodes, chunk=chunk)
        memo[key] = out
        return out

    def rosenblatt(
        self,
        u: torch.Tensor,
        *,
        n_panels: int = 8,
        n_nodes: int = 24,
        chunk: int = 8192,
    ) -> torch.Tensor:
        """Rosenblatt transform: map copula samples to independent uniforms.

        Differentiable in ``u`` and in every free edge parameter. Follows the sampling order
        and recursion of :meth:`atomvine.Vinecop.rosenblatt`, using the differentiable torch
        h-functions.
        """
        u = torch.as_tensor(u, dtype=self._dtype, device=self._device)
        if u.ndim == 1:
            u = u.unsqueeze(0)
        if u.ndim != 2 or u.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim} columns, got {u.shape[1]}")
        U = {j: u[:, j] for j in range(self.dim)}
        memo: dict[tuple[int, frozenset[int]], torch.Tensor] = {}
        W: list[torch.Tensor] = [u[:, j] for j in range(self.dim)]
        for x, partners in self._rosenblatt_order():
            depth = min(len(partners), self.trunc_lvl)
            D = frozenset(partners[:depth])
            if D:
                W[x] = self._conditional(
                    x, D, U, memo, n_panels=n_panels, n_nodes=n_nodes, chunk=chunk
                )
        return torch.stack(W, dim=1)

    def inverse_rosenblatt(
        self,
        w: torch.Tensor,
        *,
        n_panels: int = 8,
        n_nodes: int = 24,
        chunk: int = 8192,
        max_iter: int = 100,
        tol: float = 1e-12,
        coarse_iters: int = 6,
    ) -> torch.Tensor:
        """Inverse Rosenblatt transform: independent uniforms to copula samples.

        Composes the differentiable :func:`hinv1` / :func:`hinv2` along the sampling order.
        Differentiable in ``w`` and in every free edge parameter (first derivatives, through
        the implicit-function gradient of the h-function inverses).
        """
        w = torch.as_tensor(w, dtype=self._dtype, device=self._device)
        if w.ndim == 1:
            w = w.unsqueeze(0)
        if w.ndim != 2 or w.shape[1] != self.dim:
            raise ValueError(f"expected {self.dim} columns, got {w.shape[1]}")
        U: dict[int, torch.Tensor] = {}
        memo: dict[tuple[int, frozenset[int]], torch.Tensor] = {}
        for x, partners in self._rosenblatt_order():
            p = w[:, x]
            depth = min(len(partners), self.trunc_lvl)
            for t in range(depth - 1, -1, -1):
                y = partners[t]
                D = frozenset(partners[:t])
                edge, a, b, _ = self._by_nodeset[(x, D | {y})]
                q = self._conditional(
                    y, D, U, memo, n_panels=n_panels, n_nodes=n_nodes, chunk=chunk
                )
                if edge.index < 0:  # independence leaves F(x | D) unchanged
                    continue
                theta = self.parameters[edge.index]
                log_norm = self._normalizer(edge.index)
                if x == a:
                    p = hinv2(
                        q,
                        p,
                        theta,
                        log_norm,
                        n_panels=n_panels,
                        n_nodes=n_nodes,
                        max_iter=max_iter,
                        tol=tol,
                        coarse_iters=coarse_iters,
                        chunk=chunk,
                    )
                else:
                    p = hinv1(
                        q,
                        p,
                        theta,
                        log_norm,
                        n_panels=n_panels,
                        n_nodes=n_nodes,
                        max_iter=max_iter,
                        tol=tol,
                        coarse_iters=coarse_iters,
                        chunk=chunk,
                    )
            U[x] = p.clamp(0.0, 1.0)
        return torch.stack([U[j] for j in range(self.dim)], dim=1)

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
