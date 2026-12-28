"""Regular vine copula built from ATOMS8 pair copulas, with a pyvinecopulib-style interface."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np

from . import _core
from ._bicop import NPARS, Bicop
from ._controls import FitControlsVinecop
from ._util import as_unit_array


class Vinecop:
    """A regular (R-)vine copula whose pair copulas are ATOMS8 copulas.

    Fit with :meth:`from_data`. Structure selection follows Dissmann et al. (2013): tree by
    tree, every admissible pair is fitted and a maximum spanning tree on the fitted
    log-likelihood is kept.

    Edges are stored like vinecopulib does: ``get_pair_copula(t, e)`` is the copula of the
    edge with conditioned variables ``(matrix[d-1-e, e], matrix[t, e])`` (1-based) given
    ``matrix[0:t, e]``, with the diagonal variable as its first argument.
    """

    def __init__(self, _core_obj: _core.Vinecop) -> None:
        self._v = _core_obj

    # ---- construction ----------------------------------------------------------------
    @classmethod
    def from_data(cls, data: np.ndarray, controls: FitControlsVinecop | None = None) -> Vinecop:
        """Select the structure and fit all pair copulas to ``n x d`` pseudo-observations."""
        u = as_unit_array(data)
        if u.shape[1] < 2:
            raise ValueError("need at least 2 columns")
        if u.shape[0] < 10:
            raise ValueError("need at least 10 observations")
        ctl = (controls or FitControlsVinecop())._to_core_vine()
        return cls(_core.Vinecop.select(u, ctl))

    # ---- properties --------------------------------------------------------------------
    @property
    def dim(self) -> int:
        return self._v.dim

    d = dim

    @property
    def trunc_lvl(self) -> int:
        """Number of fitted trees; higher trees hold independence copulas."""
        return self._v.trunc_lvl

    @property
    def npars(self) -> int:
        return self._v.npars

    @property
    def fit_stats(self) -> dict:
        """Candidate pair fits and total Newton iterations used during selection."""
        return {
            "candidate_fits": self._v.candidate_fits,
            "newton_iterations": self._v.newton_iterations,
            "train_mean_loglik": self._v.train_loglik,
        }

    @cached_property
    def _edges(self) -> list[list[dict]]:
        out = []
        for tree in self._v.trees:
            out.append(
                [
                    {
                        "conditioned": (e.var_a, e.var_b),
                        "conditioning": tuple(e.conditioning),
                        "core": e,
                    }
                    for e in tree
                ]
            )
        return out

    @cached_property
    def _matrix_and_map(self) -> tuple[np.ndarray, dict]:
        return _build_matrix(self.dim, self._edges)

    @property
    def matrix(self) -> np.ndarray:
        """R-vine matrix in vinecopulib's convention (1-based, zeros below the anti-diagonal)."""
        return self._matrix_and_map[0].copy()

    def get_pair_copula(self, tree: int, edge: int) -> Bicop:
        """Pair copula of ``edge`` in ``tree`` (both 0-based), in matrix order.

        Its first argument is the column's diagonal variable ``matrix[d-1-edge, edge]``.
        """
        core_edge, swapped = self._matrix_and_map[1][(tree, edge)]
        b = Bicop(_core_obj=core_edge.pair_copula)
        return _Swapped(b) if swapped else b

    @property
    def pair_copulas(self) -> list[list[Bicop]]:
        d = self.dim
        return [[self.get_pair_copula(t, e) for e in range(d - 1 - t)] for t in range(d - 1)]

    # ---- evaluation --------------------------------------------------------------------
    def logpdf(self, u: np.ndarray, num_threads: int = 0) -> np.ndarray:
        u = as_unit_array(u, self.dim)
        return np.asarray(self._v.logpdf(u, num_threads))

    def pdf(self, u: np.ndarray, num_threads: int = 0) -> np.ndarray:
        return np.exp(self.logpdf(u, num_threads))

    def loglik(self, u: np.ndarray, num_threads: int = 0) -> float:
        return float(np.sum(self.logpdf(u, num_threads)))

    def loglik_grad(
        self,
        u: np.ndarray,
        num_threads: int = 0,
        wrt_data: bool = False,
        method: str = "exact",
    ) -> tuple[float, list[np.ndarray]] | tuple[float, list[np.ndarray], np.ndarray]:
        """Log-likelihood and its gradient with respect to the pair-copula parameters.

        Parameters
        ----------
        u:
            ``n x d`` pseudo-observations in ``[0, 1]``.
        num_threads:
            Worker threads for the forward and reverse passes; ``0`` uses all hardware
            threads.
        wrt_data:
            Also return ``grad_u``, the ``n x d`` gradient of the total log-likelihood with
            respect to the uniform inputs.
        method:
            Only ``"exact"`` is implemented: h-functions and their gradients use exact
            adaptive quadrature.

        Returns
        -------
        lp:
            Total log-likelihood, as in :meth:`loglik`.
        grad:
            One ``(edges, 52)`` array per tree, in the same edge order as
            :attr:`pair_copulas` / :meth:`get_pair_copula`, holding the derivative with
            respect to that edge's :attr:`Bicop.parameters`. Independent edges and trees
            above :attr:`trunc_lvl` have zero rows.
        grad_u:
            Only when ``wrt_data=True``: derivative of ``lp`` with respect to each input.

        Notes
        -----
        The forward and reverse passes use the exact pair-copula h-functions and their exact
        gradients: each edge that feeds a later tree costs two exact h-gradients per point in
        the backward pass, plus the forward h-functions. This is the reference path for
        verification and small models; a table-based reverse pass is still to come for HMC at
        larger ``d``.
        """
        if method != "exact":
            raise ValueError("method must be 'exact' (the table reverse pass is not implemented)")
        if num_threads < 0:
            raise ValueError("num_threads must be non-negative")
        u = as_unit_array(u, self.dim)
        out = self._v.logpdf_grad(u, int(num_threads), bool(wrt_data))
        grads = self._grads_in_matrix_order(out[1])
        lp = float(np.sum(out[0]))
        if wrt_data:
            return lp, grads, np.asarray(out[2])
        return lp, grads

    def _grads_in_matrix_order(self, core_grads) -> list[np.ndarray]:
        """Per-tree parameter gradients reordered from core tree order to matrix order."""
        by_id = [{id(e["core"]): k for k, e in enumerate(tree)} for tree in self._edges]
        where = self._matrix_and_map[1]
        grads: list[np.ndarray] = []
        for t in range(self.dim - 1):
            n_edges = self.dim - 1 - t
            g = np.zeros((n_edges, NPARS), dtype=np.float64)
            core_t = core_grads[t]
            for col in range(n_edges):
                core_edge, _ = where[(t, col)]
                g[col] = core_t[by_id[t][id(core_edge)]]
            grads.append(g)
        return grads

    def logpdf_grad(
        self,
        u: np.ndarray,
        num_threads: int = 0,
        method: str = "exact",
        wrt_theta: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]] | tuple[np.ndarray, np.ndarray]:
        """Row log-densities and their gradients with respect to the uniforms and parameters.

        Parameters
        ----------
        u:
            ``n x d`` pseudo-observations in ``[0, 1]``.
        num_threads:
            Worker threads for the forward and reverse passes; ``0`` uses all hardware
            threads.
        method:
            ``"exact"`` (default) uses exact quadrature h-functions and their exact
            gradients. ``"table"`` evaluates and differentiates the tabulated h-functions
            (the same forward pass as :meth:`logpdf`); it is the fast path for HMC and
            currently supports only ``wrt_theta=False``.
        wrt_theta:
            When true (only with ``method="exact"``), also return the parameter gradient of
            the total log-density ``sum(logpdf)``, shaped like the gradient of
            :meth:`loglik_grad`.

        Returns
        -------
        logpdf:
            ``(n,)`` per-row log-densities, as in :meth:`logpdf`.
        grad_u:
            ``(n, d)`` derivative of each row's log-density with respect to the uniform
            inputs of that row.
        grad_theta:
            Only when ``wrt_theta=True`` and ``method="exact"``: one ``(edges, 52)`` array per
            tree in :attr:`pair_copulas` order, holding the derivative of the total
            log-density with respect to each edge's :attr:`Bicop.parameters`. Independent
            edges and trees above :attr:`trunc_lvl` have zero rows.
        """
        if method not in ("exact", "table"):
            raise ValueError("method must be 'exact' or 'table'")
        if num_threads < 0:
            raise ValueError("num_threads must be non-negative")
        u = as_unit_array(u, self.dim)
        if method == "table":
            if wrt_theta:
                raise ValueError(
                    "method='table' computes only gradients with respect to u; "
                    "use method='exact' or wrt_theta=False"
                )
            lp_rows, gu = self._v.logpdf_grad_table(u, int(num_threads), True)
            return np.asarray(lp_rows), np.asarray(gu)
        out = self._v.logpdf_grad(u, int(num_threads), True)
        lp_rows, gu = np.asarray(out[0]), np.asarray(out[2])
        if not wrt_theta:
            return lp_rows, gu
        return lp_rows, gu, self._grads_in_matrix_order(out[1])

    def aic(self, u: np.ndarray) -> float:
        return -2.0 * self.loglik(u) + 2.0 * self.npars

    def bic(self, u: np.ndarray) -> float:
        return -2.0 * self.loglik(u) + np.log(np.asarray(u).shape[0]) * self.npars

    def rosenblatt(self, u: np.ndarray) -> np.ndarray:
        """Rosenblatt transform: maps the copula to independent uniforms (sampling order)."""
        u = as_unit_array(u, self.dim)
        return _Sampler(self).forward(u)

    def inverse_rosenblatt(self, w: np.ndarray) -> np.ndarray:
        """Inverse Rosenblatt transform: independent uniforms to copula samples."""
        w = as_unit_array(w, self.dim)
        return _Sampler(self).inverse(w)

    def simulate(self, n: int, seeds: Sequence[int] = ()) -> np.ndarray:
        """Draw ``n`` samples via the inverse Rosenblatt transform."""
        rng = np.random.default_rng(list(seeds) if seeds else None)
        return self.inverse_rosenblatt(rng.random((n, self.dim)))

    def sample(self, n: int, seeds: Sequence[int] = ()) -> np.ndarray:
        """Alias of :meth:`simulate` (pyvinecopulib >= 1.0 name)."""
        return self.simulate(n, seeds)

    # ---- (de)serialisation -------------------------------------------------------------
    def to_dict(self) -> dict:
        trees = []
        for tree in self._v.trees:
            trees.append(
                [
                    {
                        "a": e.a,
                        "b": e.b,
                        "s": e.s,
                        "var_a": e.var_a,
                        "var_b": e.var_b,
                        "conditioning": list(e.conditioning),
                        "pair_copula": Bicop(_core_obj=e.pair_copula).to_dict(),
                    }
                    for e in tree
                ]
            )
        return {
            "format": "atomvine.Vinecop/1",
            "dim": self.dim,
            "trunc_lvl": self.trunc_lvl,
            "trees": trees,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Vinecop:
        if d.get("format") != "atomvine.Vinecop/1":
            raise ValueError("not an atomvine Vinecop dictionary")
        trees = []
        for tree in d["trees"]:
            edges = []
            for e in tree:
                E = _core.VineEdge()
                E.a, E.b, E.s = int(e["a"]), int(e["b"]), int(e["s"])
                E.var_a, E.var_b = int(e["var_a"]), int(e["var_b"])
                E.conditioning = [int(x) for x in e["conditioning"]]
                E.pair_copula = Bicop.from_dict(e["pair_copula"])._c
                edges.append(E)
            trees.append(edges)
        return cls(_core.Vinecop(int(d["dim"]), trees, int(d["trunc_lvl"])))

    def __repr__(self) -> str:
        return (
            f"<atomvine.Vinecop d={self.dim}, trunc_lvl={self.trunc_lvl}, {self.npars} parameters>"
        )


class _Swapped(Bicop):
    """View of a pair copula with its arguments exchanged: c'(u1, u2) = c(u2, u1)."""

    def __init__(self, inner: Bicop) -> None:
        self._c = inner._c
        self._inner = inner

    @staticmethod
    def _sw(u: np.ndarray) -> np.ndarray:
        u = as_unit_array(u, 2)
        return np.ascontiguousarray(u[:, ::-1])

    def pdf(self, u):
        return self._inner.pdf(self._sw(u))

    def logpdf(self, u):
        return self._inner.logpdf(self._sw(u))

    def cdf(self, u):
        return self._inner.cdf(self._sw(u))

    def hfunc1(self, u, method="table"):
        return self._inner.hfunc2(self._sw(u), method)

    def hfunc2(self, u, method="table"):
        return self._inner.hfunc1(self._sw(u), method)

    # Gradients in u come back in the inner copula's argument order: swap the columns.
    # Gradients in theta refer to the inner copula's parameters, which `parameters` returns.
    def hfunc1_grad(self, u):
        h, gu, gt = self._inner.hfunc2_grad(self._sw(u))
        return h, np.ascontiguousarray(gu[:, ::-1]), gt

    def hfunc2_grad(self, u):
        h, gu, gt = self._inner.hfunc1_grad(self._sw(u))
        return h, np.ascontiguousarray(gu[:, ::-1]), gt

    def logpdf_grad(self, u):
        lp, gu, gt = self._inner.logpdf_grad(self._sw(u))
        return lp, np.ascontiguousarray(gu[:, ::-1]), gt

    def hinv1(self, u):
        return self._inner.hinv2(self._sw(u))

    def hinv2(self, u):
        return self._inner.hinv1(self._sw(u))

    def simulate(self, n, seeds=()):
        return self._inner.simulate(n, seeds)[:, ::-1]

    def density_grid(self):
        return self._inner.density_grid().T

    def to_dict(self):
        raise NotImplementedError("serialise the Vinecop instead")

    def __repr__(self) -> str:
        return "<atomvine.Bicop atoms8 (arguments swapped), 52 parameters>"


def _build_matrix(d: int, edges: list[list[dict]]) -> tuple[np.ndarray, dict]:
    """R-vine matrix (vinecopulib convention, 1-based) from the vine's edge sets.

    Column e holds one variable x on the anti-diagonal and, in row t, its partner in tree t;
    x is chosen as a conditioned variable of an edge in the highest remaining tree, which
    makes it a leaf of the remaining vine. Returns the matrix and a map
    (tree, column) -> (core edge, swapped), where swapped means x is the edge's second
    argument.
    """
    remaining = [list(tree) for tree in edges]
    M = np.zeros((d, d), dtype=np.int64)
    where: dict = {}
    for col in range(d - 1):
        top = d - 2 - col  # highest tree that still has edges in this column
        x = remaining[top][0]["conditioned"][0]
        partners: list[int] = []
        for t in range(top + 1):
            cond = set(partners)
            match = None
            for k, e in enumerate(remaining[t]):
                if x in e["conditioned"] and set(e["conditioning"]) == cond:
                    match = k
                    break
            if match is None:
                raise RuntimeError("could not build the R-vine matrix (inconsistent edge sets)")
            e = remaining[t].pop(match)
            a, b = e["conditioned"]
            y = b if a == x else a
            partners.append(y)
            M[t, col] = y + 1
            where[(t, col)] = (e["core"], a != x)
        M[d - 1 - col, col] = x + 1
    # The last column holds the one remaining variable.
    used = {int(M[d - 1 - c, c]) - 1 for c in range(d - 1)}
    (last,) = set(range(d)) - used
    M[0, d - 1] = last + 1
    return M, where


class _Sampler:
    """Rosenblatt transform and its inverse from the R-vine matrix.

    Variables are processed from the last matrix column to the first. Conditional
    distributions F(y | D) needed along the way are computed recursively from the
    pair copulas of lower trees and memoised.
    """

    def __init__(self, vine: Vinecop) -> None:
        self.v = vine
        self.d = vine.dim
        self.M, self.where = vine._matrix_and_map
        # (var, frozenset conditioning) -> edge giving F(var | D) via the partner in D.
        self.by_nodeset: dict = {}
        for tree in vine._edges:
            for e in tree:
                a, b = e["conditioned"]
                D = frozenset(e["conditioning"])
                self.by_nodeset[(a, D | {b})] = (e["core"], a, b, D)
                self.by_nodeset[(b, D | {a})] = (e["core"], a, b, D)

    def _cond(self, var: int, D: frozenset, U: dict, memo: dict) -> np.ndarray:
        """F(var | D) at the data, computed from lower trees."""
        if not D:
            return U[var]
        key = (var, D)
        if key in memo:
            return memo[key]
        core_edge, a, b, Dlow = self.by_nodeset[key]
        pc = core_edge.pair_copula
        other = b if var == a else a
        ua = self._cond(a, Dlow, U, memo)
        ub = self._cond(b, Dlow, U, memo)
        X = np.ascontiguousarray(np.column_stack([ua, ub]))
        out = np.asarray(pc.hfunc2(X) if var == a else pc.hfunc1(X))  # h(a|b) or h(b|a)
        del other
        memo[key] = out
        return out

    def order(self) -> list[tuple[int, list[int]]]:
        """Sampling order: (variable, partners by tree) from the last column to the first."""
        d = self.d
        seq = [(int(self.M[0, d - 1]) - 1, [])]
        for col in range(d - 2, -1, -1):
            x = int(self.M[d - 1 - col, col]) - 1
            partners = [int(self.M[t, col]) - 1 for t in range(d - 1 - col)]
            seq.append((x, partners))
        return seq

    def forward(self, u: np.ndarray) -> np.ndarray:
        U = {j: u[:, j] for j in range(self.d)}
        memo: dict = {}
        W = np.empty_like(u)
        T = self.v.trunc_lvl
        for x, partners in self.order():
            D = frozenset(partners[: min(len(partners), T)])
            W[:, x] = self._cond(x, D, U, memo) if D else U[x]
        return W

    def inverse(self, w: np.ndarray) -> np.ndarray:
        n = w.shape[0]
        U: dict = {}
        memo: dict = {}
        T = self.v.trunc_lvl
        for x, partners in self.order():
            p = w[:, x].copy()
            depth = min(len(partners), T)
            # Peel conditioning variables from the highest tree down: p = F(x | partners[:t+1]).
            for t in range(depth - 1, -1, -1):
                y = partners[t]
                D = frozenset(partners[:t])
                core_edge, a, b, _ = self.by_nodeset[(x, D | {y})]
                pc = core_edge.pair_copula
                q = self._cond(y, D, U, memo)
                if x == a:  # p = h(x | y) = hfunc2(x, y)  ->  x = hinv2(p, y)
                    p = np.asarray(pc.hinv2(np.ascontiguousarray(np.column_stack([p, q]))))
                else:  # p = h(x | y) = hfunc1(y, x)  ->  x = hinv1(y, p)
                    p = np.asarray(pc.hinv1(np.ascontiguousarray(np.column_stack([q, p]))))
            U[x] = np.clip(p, 0.0, 1.0)
        del n
        return np.column_stack([U[j] for j in range(self.d)])
