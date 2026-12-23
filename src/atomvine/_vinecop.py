"""Regular vine copula built from ATOMS8 pair copulas, with a pyvinecopulib-style interface."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np

from . import _core
from ._bicop import Bicop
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
        for t, tree in enumerate(self._v.trees):
            out.append(
                [
                    {
                        "conditioned": (e.var_a, e.var_b),
                        "conditioning": tuple(e.conditioning),
                        "core": e,
                        "index": (t, k),
                    }
                    for k, e in enumerate(tree)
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

    def aic(self, u: np.ndarray) -> float:
        return -2.0 * self.loglik(u) + 2.0 * self.npars

    def bic(self, u: np.ndarray) -> float:
        return -2.0 * self.loglik(u) + np.log(np.asarray(u).shape[0]) * self.npars

    @cached_property
    def _plans(self) -> dict:
        sampler = _Sampler(self)
        return {"forward": sampler.plan(inverse=False), "inverse": sampler.plan(inverse=True)}

    def _run_plan(self, which: str, u: np.ndarray, num_threads: int) -> np.ndarray:
        ops, nslots, in_z, out_slots = self._plans[which]
        return np.asarray(self._v.run_plan(ops, nslots, in_z, out_slots, u, num_threads))

    def rosenblatt(self, u: np.ndarray, num_threads: int = 0) -> np.ndarray:
        """Rosenblatt transform: maps the copula to independent uniforms (sampling order).

        Runs in the C++ core over blocks of rows on ``num_threads`` threads (0 = all hardware
        threads); the result does not depend on the number of threads.
        """
        u = as_unit_array(u, self.dim)
        return self._run_plan("forward", u, num_threads)

    def inverse_rosenblatt(self, w: np.ndarray, num_threads: int = 0) -> np.ndarray:
        """Inverse Rosenblatt transform: independent uniforms to copula samples.

        See :meth:`rosenblatt` for ``num_threads``.
        """
        w = as_unit_array(w, self.dim)
        return self._run_plan("inverse", w, num_threads)

    def simulate(self, n: int, seeds: Sequence[int] = (), num_threads: int = 0) -> np.ndarray:
        """Draw ``n`` samples via the inverse Rosenblatt transform.

        The samples depend on ``seeds`` only, not on ``num_threads`` (0 = all threads).
        """
        rng = np.random.default_rng(list(seeds) if seeds else None)
        return self.inverse_rosenblatt(rng.random((n, self.dim)), num_threads)

    def sample(self, n: int, seeds: Sequence[int] = (), num_threads: int = 0) -> np.ndarray:
        """Alias of :meth:`simulate` (pyvinecopulib >= 1.0 name)."""
        return self.simulate(n, seeds, num_threads)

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

    def hfunc1(self, u, method="table", num_threads=1):
        return self._inner.hfunc2(self._sw(u), method, num_threads)

    def hfunc2(self, u, method="table", num_threads=1):
        return self._inner.hfunc1(self._sw(u), method, num_threads)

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

    def hinv1(self, u, num_threads=1):
        return self._inner.hinv2(self._sw(u), num_threads)

    def hinv2(self, u, num_threads=1):
        return self._inner.hinv1(self._sw(u), num_threads)

    def simulate(self, n, seeds=(), num_threads=1):
        return self._inner.simulate(n, seeds, num_threads)[:, ::-1]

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
        self.index: dict = {}  # id(core edge) -> (tree, edge) in the core vine
        for tree in vine._edges:
            for e in tree:
                a, b = e["conditioned"]
                D = frozenset(e["conditioning"])
                self.by_nodeset[(a, D | {b})] = (e["core"], a, b, D)
                self.by_nodeset[(b, D | {a})] = (e["core"], a, b, D)
                self.index[id(e["core"])] = e["index"]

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

    def plan(self, inverse: bool) -> tuple[np.ndarray, int, list[int], list[int]]:
        """:meth:`program` on reusable slots, for ``_core.Vinecop.run_plan``.

        Returns ``(ops, nslots, in_z, out_slots)``; ops are rows ``(kind, tree, edge, in0, in1,
        out, out_z)``.
        """
        return _allocate(self.d, *self.program(inverse))

    def program(self, inverse: bool) -> tuple[list[list[int]], list[int]]:
        """Compile :meth:`forward` (or :meth:`inverse`) into a straight-line program.

        Values are numbered as produced: input column j is value j, step i produces value
        ``d + i``. A step is ``[kind, tree, edge, in0, in1]`` with kind 0 = hfunc1(in0, in1),
        1 = hfunc2(in0, in1), 2 = hinv1(in0, p=in1), 3 = hinv2(p=in0, in1), the pair copula
        being ``trees[tree][edge]`` of the core vine. Independence edges produce no step: their
        output is one of their inputs. Returns ``(steps, out)``, ``out[j]`` the value of output
        column j.
        """
        d = self.d
        steps: list[list[int]] = []  # kind, tree, edge, in0, in1 (values); out value = d + i
        memo: dict = {}

        def emit(kind: int, core_edge, a: int, b: int) -> int:
            steps.append([kind, *self.index[id(core_edge)], a, b])
            return d + len(steps) - 1

        def cond(var: int, D: frozenset, U: dict) -> int:
            if not D:
                return U[var]
            key = (var, D)
            if key not in memo:
                core_edge, a, b, Dlow = self.by_nodeset[key]
                ua, ub = cond(a, Dlow, U), cond(b, Dlow, U)
                if core_edge.pair_copula.is_independence:
                    memo[key] = ua if var == a else ub
                else:  # h(a | b) = hfunc2(ua, ub), h(b | a) = hfunc1(ua, ub)
                    memo[key] = emit(1 if var == a else 0, core_edge, ua, ub)
            return memo[key]

        T = self.v.trunc_lvl
        out = [0] * d
        if inverse:
            U: dict = {}
            for x, partners in self.order():
                p = x
                for t in range(min(len(partners), T) - 1, -1, -1):
                    y = partners[t]
                    D = frozenset(partners[:t])
                    core_edge, a, b, _ = self.by_nodeset[(x, D | {y})]
                    q = cond(y, D, U)
                    if core_edge.pair_copula.is_independence:
                        continue
                    p = emit(3, core_edge, p, q) if x == a else emit(2, core_edge, q, p)
                U[x] = p
            out = [U[j] for j in range(d)]
        else:
            U = {j: j for j in range(d)}
            for x, partners in self.order():
                D = frozenset(partners[: min(len(partners), T)])
                out[x] = cond(x, D, U) if D else x
        return steps, out

    def forward(self, u: np.ndarray) -> np.ndarray:
        """Reference implementation (NumPy over whole columns); see :meth:`plan`."""
        U = {j: u[:, j] for j in range(self.d)}
        memo: dict = {}
        W = np.empty_like(u)
        T = self.v.trunc_lvl
        for x, partners in self.order():
            D = frozenset(partners[: min(len(partners), T)])
            W[:, x] = self._cond(x, D, U, memo) if D else U[x]
        return W

    def inverse(self, w: np.ndarray) -> np.ndarray:
        """Reference implementation (NumPy over whole columns); see :meth:`plan`."""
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


def _allocate(
    d: int, steps: list[list[int]], out: list[int]
) -> tuple[np.ndarray, int, list[int], list[int]]:
    """Map the values of a plan onto reusable slots (linear scan over last uses).

    Also marks which values need their normal score: both arguments of an h-function, the
    conditioning argument of an inverse (``in0`` of hinv1, ``in1`` of hinv2).
    """
    nval = d + len(steps)
    need_z = [False] * nval
    last = [-1] * nval
    for i, (kind, _, _, a, b) in enumerate(steps):
        last[a] = last[b] = i
        if kind < 2:
            need_z[a] = need_z[b] = True
        else:
            need_z[a if kind == 2 else b] = True
    for v in out:
        last[v] = len(steps)  # live to the end
    slot = list(range(d)) + [-1] * len(steps)
    free: list[int] = []
    nslots = d
    for j in range(d):
        if last[j] < 0:
            free.append(j)
    ops = np.zeros((len(steps), 7), dtype=np.int32)
    for i, (kind, tree, edge, a, b) in enumerate(steps):
        for v in {a, b}:
            if last[v] == i:  # dies here: its slot can take this step's result (row by row)
                free.append(slot[v])
        if free:
            s = free.pop()
        else:
            s = nslots
            nslots += 1
        v = d + i
        slot[v] = s
        ops[i] = (kind, tree, edge, slot[a], slot[b], s, int(need_z[v]))
        if last[v] < 0:  # never used (cannot happen for a well-formed plan)
            free.append(s)
    return ops, nslots, [int(need_z[j]) for j in range(d)], [slot[v] for v in out]
