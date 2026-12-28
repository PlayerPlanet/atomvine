"""R-vine structures and uniform random sampling (Joe 2014, Algorithm 13)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def _check_tree_edges(d: int, edges: list[tuple[int, int, tuple[int, ...]]], t: int) -> None:
    """Validate one tree of normalized edges ``(a, b, cond)`` (0-based)."""
    expected = d - 1 - t
    if len(edges) != expected:
        raise ValueError(f"tree {t + 1} has {len(edges)} edges, expected {expected}")
    for a, b, cond in edges:
        if not (0 <= a < d and 0 <= b < d) or a == b:
            raise ValueError(f"invalid conditioned pair in tree {t + 1}")
        if len(cond) != t or len(set(cond)) != t or a in cond or b in cond:
            raise ValueError(f"invalid conditioning set in tree {t + 1}")


def _is_connected(n_nodes: int, edges: list[tuple[int, int]]) -> bool:
    if n_nodes <= 1:
        return True
    parent = list(range(n_nodes))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in edges:
        ra, rb = find(a), find(b)
        if ra == rb:
            return False
        parent[ra] = rb
    root = find(0)
    return all(find(i) == root for i in range(n_nodes))


def _edges_from_matrix(matrix: np.ndarray, d: int, *, validate: bool = True):
    """Edges ``[x, y, conditioning...]`` (0-based) of a vinecopulib R-vine matrix."""
    M = np.asarray(matrix)
    if M.ndim != 2 or M.shape != (d, d):
        raise ValueError(f"matrix must be {d} x {d}, got shape {M.shape}")
    if not np.all(np.isfinite(M)) or not np.all(M == np.round(M)):
        raise ValueError("matrix must hold integers")
    M = M.astype(np.int64)
    diag = [int(M[d - 1 - e, e]) for e in range(d)]
    if sorted(diag) != list(range(1, d + 1)):
        raise ValueError("the anti-diagonal of matrix must be a permutation of 1..d")
    for e in range(d):
        col = M[: d - e, e]
        if np.any(col < 1) or np.any(col > d):
            raise ValueError("matrix entries above the anti-diagonal must lie in 1..d")
        if len(set(col.tolist())) != len(col):
            raise ValueError(f"matrix column {e} repeats a variable")
        if np.any(M[d - e :, e] != 0):
            raise ValueError("matrix entries below the anti-diagonal must be zero")

    trees = [
        [
            [int(M[d - 1 - e, e]) - 1, int(M[t, e]) - 1] + [int(x) - 1 for x in M[:t, e]]
            for e in range(d - 1 - t)
        ]
        for t in range(d - 1)
    ]
    if validate:
        prev_sets: set[frozenset[int]] = set()
        for t, tree in enumerate(trees):
            norm = []
            for e in tree:
                a, b = int(e[0]), int(e[1])
                cond = tuple(sorted(int(x) for x in e[2:]))
                if a == b or a in cond or b in cond:
                    raise ValueError(f"invalid edge in tree {t + 1}")
                norm.append((min(a, b), max(a, b), cond))
            _check_tree_edges(d, norm, t)
            varsets = [frozenset((a, b, *cond)) for a, b, cond in norm]
            if len(set(varsets)) != len(varsets):
                raise ValueError(f"tree {t + 1} has two edges on the same variable set")
            if t == 0:
                if not _is_connected(d, [(a, b) for a, b, _ in norm]):
                    raise ValueError("the first tree must be a spanning tree")
            else:
                nodes = sorted(prev_sets, key=lambda s: tuple(sorted(s)))
                index = {s: i for i, s in enumerate(nodes)}
                parent_edges = []
                for a, b, cond in norm:
                    dset = frozenset(cond)
                    sa = frozenset({a}) | dset
                    sb = frozenset({b}) | dset
                    if sa not in prev_sets or sb not in prev_sets:
                        raise ValueError(
                            f"structure violates the proximity condition in tree {t + 1}"
                        )
                    parent_edges.append((index[sa], index[sb]))
                if not _is_connected(len(nodes), parent_edges):
                    raise ValueError(f"tree {t + 1} must be a spanning tree of the previous tree")
            prev_sets = set(varsets)
    return trees


def _sample_matrix(d: int, natural_order: bool, seeds: Sequence[int]) -> np.ndarray:
    """Run Joe's Algorithm 13 and return the R-vine matrix (1-based, vinecopulib layout)."""
    rng = np.random.default_rng(list(seeds) if len(seeds) else None)
    U = rng.random((d, d))
    A = np.zeros((d, d), dtype=np.int64)
    B = (U > 0.5).astype(np.int64)
    for i in range(d):
        A[i, i] = i + 1
        B[i, i] = 1
        if i > 0:
            A[i - 1, i] = i
            B[0, i] = 1
            B[i - 1, i] = 1
    if d > 2:
        A[0, 2] = 1
    for j in range(3, d):
        ac = j - 2
        to_assign = list(range(1, j))
        for k in range(j - 2, -1, -1):
            if B[k, j] == 1:
                A[k, j] = ac + 1
                to_assign.remove(int(A[k, j]))
                if k > 0:
                    ac = max(to_assign) - 1
            else:
                A[k, j] = A[k - 1, ac]
                to_assign.remove(int(A[k, j]))
    rev = A[:, ::-1]
    M0 = np.where(rev > 0, d + 1 - rev, 0)
    if natural_order:
        return M0.astype(np.int64)
    order = np.argsort(U[:, 0], kind="stable") + 1
    M = np.where(M0 > 0, order[np.maximum(M0 - 1, 0)], 0)
    return M.astype(np.int64)


class RVineStructure:
    """A regular-vine structure in vinecopulib's R-vine matrix convention.

    The ``d x d`` matrix has 1-based variable labels, zeros below the anti-diagonal, and
    a permutation of ``1..d`` on the anti-diagonal. Use :meth:`from_matrix` to build one,
    or :meth:`sample` to draw a uniform random R-vine (Joe 2014, Algorithm 13).
    """

    def __init__(self, matrix: np.ndarray, *, check: bool = True) -> None:
        M = np.asarray(matrix)
        if M.ndim != 2 or M.shape[0] != M.shape[1]:
            raise ValueError(f"matrix must be square, got shape {M.shape}")
        if M.shape[0] < 2:
            raise ValueError("dimension must be at least 2")
        if check:
            _edges_from_matrix(M, M.shape[0], validate=True)
        elif not np.all(np.isfinite(M)) or not np.all(M == np.round(M)):
            raise ValueError("matrix must hold integers")
        self._matrix = np.ascontiguousarray(M, dtype=np.int64)

    @classmethod
    def from_matrix(cls, matrix: np.ndarray, check: bool = True) -> RVineStructure:
        """Build a structure from a vinecopulib-convention R-vine matrix."""
        return cls(matrix, check=check)

    @classmethod
    def sample(
        cls,
        d: int,
        natural_order: bool = False,
        seeds: Sequence[int] = (),
    ) -> RVineStructure:
        """Draw a uniform random R-vine structure on ``d`` variables.

        Implements Algorithm 13 of Joe (2014, p. 288), matching pyvinecopulib's
        ``RVineStructure.sample`` (including its fix for the typo in line 6 of the book).
        ``natural_order=True`` fixes the variable order on the anti-diagonal to
        ``1, ..., d``; otherwise the order is a uniformly random permutation.
        ``seeds`` seeds NumPy's ``default_rng``; the empty default draws fresh randomness.
        """
        if isinstance(d, bool) or not isinstance(d, (int, np.integer)):
            raise TypeError("d must be an integer")
        d = int(d)
        if d < 2:
            raise ValueError("dimension must be at least 2")
        if isinstance(seeds, (int, np.integer)):
            seeds = [int(seeds)]
        else:
            seeds = list(seeds)
        if any(isinstance(s, bool) or not isinstance(s, (int, np.integer)) for s in seeds):
            raise TypeError("seeds must be a sequence of integers")
        if any(int(s) < 0 for s in seeds):
            raise ValueError("seeds must be non-negative")
        M = _sample_matrix(d, bool(natural_order), [int(s) for s in seeds])
        # Algorithm 13 constructs a valid R-vine by construction; skip the O(d^3) topology
        # validation on this hot path (from_matrix validates user-supplied matrices).
        return cls(M, check=False)

    @classmethod
    def simulate(
        cls,
        d: int,
        natural_order: bool = False,
        seeds: Sequence[int] = (),
    ) -> RVineStructure:
        """Deprecated alias of :meth:`sample` (kept for pyvinecopulib parity)."""
        return cls.sample(d, natural_order=natural_order, seeds=seeds)

    @property
    def matrix(self) -> np.ndarray:
        """R-vine matrix in vinecopulib's convention (1-based, zeros below the anti-diagonal)."""
        return self._matrix.copy()

    @property
    def dim(self) -> int:
        """Number of variables."""
        return int(self._matrix.shape[0])

    @property
    def trunc_lvl(self) -> int:
        """Truncation level of the structure (``dim - 1`` for full structures)."""
        return self.dim - 1

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RVineStructure):
            return NotImplemented
        return self._matrix.shape == other._matrix.shape and bool(
            np.array_equal(self._matrix, other._matrix)
        )

    def __repr__(self) -> str:
        return f"<atomvine.RVineStructure d={self.dim}>"


def _sampling_key(matrix: np.ndarray, d: int, depth: int) -> tuple:
    """Canonical key of the first ``depth`` trees as sets of labelled edges."""
    M = np.asarray(matrix)
    key = []
    for t in range(min(depth, d - 1)):
        tree = []
        for e in range(d - 1 - t):
            a = int(M[d - 1 - e, e]) - 1
            b = int(M[t, e]) - 1
            cond = tuple(sorted(int(x) - 1 for x in M[:t, e]))
            tree.append((min(a, b), max(a, b), cond))
        key.append(frozenset(tree))
    return tuple(key)
