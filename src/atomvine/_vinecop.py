"""Regular vine copula built from ATOMS8 (and optionally sink4) pair copulas, with a
pyvinecopulib-style interface."""

from __future__ import annotations

from collections.abc import Sequence
from functools import cached_property

import numpy as np

from . import _core
from ._bicop import NPARS, Bicop
from ._controls import FitControlsVinecop
from ._util import as_unit_array

#: Format tags of :meth:`Vinecop.to_dict`. Version 1 (atomvine 0.1 and 0.2) holds ATOMS8 edges
#: only; version 2 adds a ``family`` per edge and sink4 edges. ``to_dict`` writes version 1
#: whenever the vine has no sink4 edge, so such dictionaries stay readable by older releases.
_FORMAT_V1 = "atomvine.Vinecop/1"
_FORMAT_V2 = "atomvine.Vinecop/2"
_SINK4 = 1  # _core VineEdge.family of a sink4 edge (0 = ATOMS8, including independence)


class Vinecop:
    """A regular (R-)vine copula whose pair copulas are ATOMS8 copulas, or with
    ``FitControlsVinecop(family_set=...)`` a mix of ATOMS8 and sink4 copulas.

    Fit with :meth:`from_data`. Structure selection follows Dissmann et al. (2013): tree by
    tree, every admissible pair is fitted and a maximum spanning tree on the fitted
    log-likelihood is kept. Pass ``structure=`` (an :class:`RVineStructure`) or ``matrix=`` to
    fit a given structure instead; use :func:`select_structure` for random-search selection
    with a hold-out split and model confidence set.

    Pseudo-observations are re-ranked after every h-transform, so each pair copula of either
    family is fitted to exact pseudo-observations ``rank / (n + 1)``. sink4 edges (an
    experimental research preview, see :mod:`atomvine.experimental`) are fitted only when
    ``"sink4"`` is in ``family_set``.

    Edges are stored like vinecopulib does: ``get_pair_copula(t, e)`` is the copula of the
    edge with conditioned variables ``(matrix[d-1-e, e], matrix[t, e])`` (1-based) given
    ``matrix[0:t, e]``, with the diagonal variable as its first argument.
    """

    def __init__(self, _core_obj: _core.Vinecop, _sink4_info: dict | None = None) -> None:
        self._v = _core_obj
        # Fit summaries of sink4 edges restored by from_dict, keyed by (tree, core edge index);
        # freshly fitted edges carry theirs in the core object.
        self._sink4_info = _sink4_info or {}

    # ---- construction ----------------------------------------------------------------
    @classmethod
    def from_data(
        cls,
        data: np.ndarray,
        controls: FitControlsVinecop | None = None,
        *,
        structure=None,
        matrix: np.ndarray | None = None,
    ) -> Vinecop:
        """Fit to ``n x d`` pseudo-observations.

        Without ``structure`` or ``matrix`` the structure is selected (Dissmann et al. 2013).
        With ``matrix``, a ``d x d`` R-vine matrix in vinecopulib's convention (1-based, zeros
        below the anti-diagonal, as returned by :attr:`matrix` or by pyvinecopulib), the pair
        copulas of that structure are fitted; ``controls.trunc_lvl`` still truncates it.
        ``structure`` accepts an :class:`RVineStructure` (or any object exposing a ``.matrix``
        attribute, such as ``pyvinecopulib.RVineStructure``); it cannot be combined with
        ``matrix``.
        """
        u = as_unit_array(data)
        if u.shape[1] < 2:
            raise ValueError("need at least 2 columns")
        if u.shape[0] < 10:
            raise ValueError("need at least 10 observations")
        if structure is not None and matrix is not None:
            raise ValueError("pass either structure or matrix, not both")
        if structure is not None:
            if hasattr(structure, "matrix"):
                matrix = structure.matrix
            else:
                raise TypeError("structure must expose a .matrix attribute (e.g. RVineStructure)")
        ctl = (controls or FitControlsVinecop())._to_core_vine()
        fixed = [] if matrix is None else _structure_from_matrix(matrix, u.shape[1])
        return cls(_core.Vinecop.select(u, ctl, fixed))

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
    def npars(self) -> int | float:
        """Parameters counted by :meth:`aic` and :meth:`bic`.

        52 per ATOMS8 edge that is not the independence copula; for a sink4 edge its effective
        degrees of freedom, as pyvinecopulib counts nonparametric families. An ``int`` unless
        the vine has sink4 edges.
        """
        k = self._v.npars
        return k if self._has_sink4 else int(round(k))

    @cached_property
    def _has_sink4(self) -> bool:
        return any(e.family == _SINK4 for tree in self._v.trees for e in tree)

    def get_family(self, tree: int, edge: int) -> str:
        """Family of ``edge`` in ``tree`` (matrix order): ``"atoms8"``, ``"sink4"``, ``"indep"``."""
        return _family_name(self._matrix_and_map[1][(tree, edge)][0])

    @property
    def families(self) -> list[list[str]]:
        """:meth:`get_family` of every edge, tree by tree in matrix order."""
        d = self.dim
        return [[self.get_family(t, e) for e in range(d - 1 - t)] for t in range(d - 1)]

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
                        "key": (t, k),
                        "index": (t, k),
                    }
                    for k, e in enumerate(tree)
                ]
            )
        return out

    def _sink4_summary(self, key: tuple[int, int], core_edge) -> dict | None:
        """Fit summary (penalty, edf, ...) of a sink4 edge, as Sink4Bicop keeps it."""
        c = core_edge.sink4
        if c.fitted:
            return {
                "lam": c.lam,
                "q": c.q,
                "edf": c.edf,
                "nobs": c.nobs,
                "loglik": c.loglik,
                "iterations": c.iterations,
            }
        return self._sink4_info.get(key)

    @cached_property
    def _matrix_and_map(self) -> tuple[np.ndarray, dict]:
        return _build_matrix(self.dim, self._edges)

    @property
    def matrix(self) -> np.ndarray:
        """R-vine matrix in vinecopulib's convention (1-based, zeros below the anti-diagonal)."""
        return self._matrix_and_map[0].copy()

    def get_pair_copula(self, tree: int, edge: int):
        """Pair copula of ``edge`` in ``tree`` (both 0-based), in matrix order.

        Its first argument is the column's diagonal variable ``matrix[d-1-edge, edge]``. A
        :class:`~atomvine.Bicop` for ATOMS8 and independence edges, an
        :class:`atomvine.experimental.Sink4Bicop` for sink4 edges.
        """
        core_edge, swapped = self._matrix_and_map[1][(tree, edge)]
        if core_edge.family == _SINK4:
            from .experimental._sink4 import Sink4Bicop

            key = self._edge_key(core_edge)
            s = Sink4Bicop(_core_obj=core_edge.sink4, _info=self._sink4_summary(key, core_edge))
            return _swapped_sink4(s) if swapped else s
        b = Bicop(_core_obj=core_edge.pair_copula)
        return _Swapped(b) if swapped else b

    def _edge_key(self, core_edge) -> tuple[int, int]:
        for tree in self._edges:
            for e in tree:
                if e["core"] is core_edge:
                    return e["key"]
        raise KeyError("edge not in this vine")

    @property
    def pair_copulas(self) -> list[list]:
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

    @cached_property
    def _plans(self) -> dict | None:
        if self._has_sink4:
            return None  # the C++ plan evaluates ATOMS8 tables; sink4 uses the reference walk
        sampler = _Sampler(self)
        return {"forward": sampler.plan(inverse=False), "inverse": sampler.plan(inverse=True)}

    def _run_plan(self, which: str, u: np.ndarray, num_threads: int) -> np.ndarray:
        plans = self._plans
        if plans is None:
            sampler = _Sampler(self)
            return sampler.forward(u) if which == "forward" else sampler.inverse(u)
        ops, nslots, in_z, out_slots = plans[which]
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
        """JSON-serialisable state; :meth:`from_dict` restores the vine bit for bit.

        Format ``"atomvine.Vinecop/1"`` (as written by atomvine 0.1 and 0.2) when every edge is
        ATOMS8 or independence, ``"atomvine.Vinecop/2"`` when there are sink4 edges. Version 2
        adds ``"family"``, ``"edf"`` and training ``"mean_loglik"`` to every edge, and for sink4
        edges the Sink4Bicop dictionary (with its Sinkhorn scaling vectors).
        """
        v2 = self._has_sink4
        trees = []
        for t, tree in enumerate(self._v.trees):
            out = []
            for k, e in enumerate(tree):
                rec = {
                    "a": e.a,
                    "b": e.b,
                    "s": e.s,
                    "var_a": e.var_a,
                    "var_b": e.var_b,
                    "conditioning": list(e.conditioning),
                }
                if e.family == _SINK4:
                    from .experimental._sink4 import Sink4Bicop

                    info = self._sink4_summary((t, k), e)
                    rec["family"] = "sink4"
                    rec["pair_copula"] = Sink4Bicop(_core_obj=e.sink4, _info=info).to_dict()
                    rec["edf"] = float(e.sink4_edf)
                    rec["mean_loglik"] = float(e.sink4_mean_loglik)
                else:
                    if v2:
                        rec["family"] = "atoms8"
                        rec["edf"] = float(e.pair_copula.edf)
                        rec["mean_loglik"] = float(e.pair_copula.mean_loglik)
                    rec["pair_copula"] = Bicop(_core_obj=e.pair_copula).to_dict()
                out.append(rec)
            trees.append(out)
        return {
            "format": _FORMAT_V2 if v2 else _FORMAT_V1,
            "dim": self.dim,
            "trunc_lvl": self.trunc_lvl,
            "trees": trees,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Vinecop:
        """Restore a vine from :meth:`to_dict` output (format version 1 or 2)."""
        if not isinstance(d, dict):
            raise ValueError("a vine dictionary must be a JSON object")
        fmt = d.get("format")
        if fmt not in (_FORMAT_V1, _FORMAT_V2):
            raise ValueError(
                f"not an atomvine Vinecop dictionary (format {fmt!r}; "
                f"this release reads {_FORMAT_V1!r} and {_FORMAT_V2!r})"
            )
        for key in ("dim", "trunc_lvl", "trees"):
            if key not in d:
                raise ValueError(f"vine dictionary is missing {key!r}")
        dim = _int_value(d["dim"], "dim")
        trunc_lvl = _int_value(d["trunc_lvl"], "trunc_lvl")
        raw_trees = d["trees"]
        if dim < 2:
            raise ValueError("dim must be at least 2")
        if not isinstance(raw_trees, list) or len(raw_trees) != dim - 1:
            raise ValueError(f"a {dim}-dimensional vine dictionary needs {dim - 1} trees")
        if not 0 <= trunc_lvl <= dim - 1:
            raise ValueError(f"trunc_lvl must lie in 0..{dim - 1}")
        trees = []
        info: dict = {}
        for t, tree in enumerate(raw_trees):
            if not isinstance(tree, list) or len(tree) != dim - 1 - t:
                raise ValueError(f"tree {t} must hold {dim - 1 - t} edges")
            edges = []
            for k, e in enumerate(tree):
                if not isinstance(e, dict):
                    raise ValueError(f"edge {k} of tree {t} must be a dictionary")
                where = f"edge {k} of tree {t}"
                for key in ("a", "b", "s", "var_a", "var_b", "conditioning", "pair_copula"):
                    if key not in e:
                        raise ValueError(f"{where} is missing {key!r}")
                E = _core.VineEdge()
                E.a = _int_value(e["a"], f"{where}: a")
                E.b = _int_value(e["b"], f"{where}: b")
                E.s = _int_value(e["s"], f"{where}: s")
                E.var_a = _int_value(e["var_a"], f"{where}: var_a")
                E.var_b = _int_value(e["var_b"], f"{where}: var_b")
                cond = e["conditioning"]
                if not isinstance(cond, list):
                    raise ValueError(f"{where}: conditioning must be a list")
                E.conditioning = [_int_value(x, f"{where}: conditioning entry") for x in cond]
                if fmt == _FORMAT_V2:
                    if "family" not in e:
                        raise ValueError(f"{where} is missing 'family'")
                    family = e["family"]
                else:
                    family = "atoms8"
                    if e.get("family", "atoms8") != "atoms8":
                        raise ValueError(f"{where}: format 1 cannot hold sink4 edges")
                if family == "sink4":
                    if fmt != _FORMAT_V2:
                        raise ValueError(f"{where}: format 1 cannot hold sink4 edges")
                    for key in ("edf", "mean_loglik"):
                        if key not in e:
                            raise ValueError(f"{where} is missing {key!r}")
                    edf = _float_value(e["edf"], f"{where}: edf")
                    mean_ll = _float_value(e["mean_loglik"], f"{where}: mean_loglik")
                    if edf < 0:
                        raise ValueError(f"{where}: edf must be non-negative")
                    from .experimental._sink4 import Sink4Bicop

                    if not isinstance(e["pair_copula"], dict):
                        raise ValueError(f"{where}: sink4 pair_copula must be a dictionary")
                    try:
                        s = Sink4Bicop.from_dict(e["pair_copula"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"{where}: bad sink4 pair copula ({exc})") from None
                    E.family = _SINK4
                    E.sink4 = s._c
                    E.sink4_edf = edf
                    E.sink4_mean_loglik = mean_ll
                    if s._info:
                        info[(t, k)] = s._info
                elif family == "atoms8":
                    if not isinstance(e["pair_copula"], dict):
                        raise ValueError(f"{where}: atoms8 pair_copula must be a dictionary")
                    try:
                        atom = Bicop.from_dict(e["pair_copula"])
                    except (KeyError, TypeError, ValueError) as exc:
                        raise ValueError(f"{where}: bad atoms8 pair copula ({exc})") from None
                    if fmt == _FORMAT_V2 and ("edf" in e or "mean_loglik" in e):
                        if "edf" not in e or "mean_loglik" not in e:
                            raise ValueError(f"{where}: edf and mean_loglik must be given together")
                        edf = _float_value(e["edf"], f"{where}: edf")
                        mean_ll = _float_value(e["mean_loglik"], f"{where}: mean_loglik")
                        if edf < 0:
                            raise ValueError(f"{where}: edf must be non-negative")
                        atom._c.restore_fit_stats(mean_ll, edf)
                    E.pair_copula = atom._c
                else:
                    raise ValueError(f"{where}: unsupported pair-copula family {family!r}")
                edges.append(E)
            trees.append(edges)
        try:
            core = _core.Vinecop(dim, trees, trunc_lvl)
        except (TypeError, ValueError, RuntimeError) as exc:
            raise ValueError(f"invalid vine structure: {exc}") from None
        return cls(core, _sink4_info=info)

    def __repr__(self) -> str:
        if self._has_sink4:
            n4 = sum(e.family == _SINK4 for tree in self._v.trees for e in tree)
            return (
                f"<atomvine.Vinecop d={self.dim}, trunc_lvl={self.trunc_lvl}, "
                f"{n4} sink4 edges, {self.npars:.1f} parameters>"
            )
        return (
            f"<atomvine.Vinecop d={self.dim}, trunc_lvl={self.trunc_lvl}, {self.npars} parameters>"
        )


def _int_value(value, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{what} must be an integer")
    return value


def _float_value(value, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number")
    out = float(value)
    if not np.isfinite(out):
        raise ValueError(f"{what} must be finite")
    return out


def _family_name(core_edge) -> str:
    if core_edge.family == _SINK4:
        return "sink4"
    return "indep" if core_edge.pair_copula.is_independence else "atoms8"


def _edge_copula(core_edge):
    """The core pair copula of an edge (both families take n x 2 arrays in h/hinv)."""
    return core_edge.sink4 if core_edge.family == _SINK4 else core_edge.pair_copula


def _structure_from_matrix(matrix: np.ndarray, d: int) -> list[list[list[int]]]:
    """Edges {x, y, conditioning...} (0-based) of a vinecopulib-convention R-vine matrix."""
    M = np.asarray(matrix)
    if M.shape != (d, d):
        raise ValueError(f"matrix must be {d} x {d}, got shape {M.shape}")
    if not np.all(np.isfinite(M)) or not np.all(M == np.round(M)):
        raise ValueError("matrix must hold integers")
    M = M.astype(np.int64)
    diag = sorted(int(M[d - 1 - e, e]) for e in range(d))
    if diag != list(range(1, d + 1)):
        raise ValueError("the anti-diagonal of matrix must be a permutation of 1..d")
    for e in range(d):
        col = M[: d - e, e]
        if np.any(col < 1) or np.any(col > d):
            raise ValueError("matrix entries above the anti-diagonal must lie in 1..d")
        if len(set(col.tolist())) != len(col):
            raise ValueError(f"matrix column {e} repeats a variable")
        if np.any(M[d - e :, e] != 0):
            raise ValueError("matrix entries below the anti-diagonal must be zero")
    return [
        [
            [int(M[d - 1 - e, e]) - 1, int(M[t, e]) - 1] + [int(x) - 1 for x in M[:t, e]]
            for e in range(d - 1 - t)
        ]
        for t in range(d - 1)
    ]


_SWAPPED_SINK4 = None


def _swapped_sink4(inner):
    """A Sink4Bicop view with its arguments exchanged (class built on first use, because
    importing atomvine.experimental emits its ExperimentalWarning)."""
    global _SWAPPED_SINK4
    if _SWAPPED_SINK4 is None:
        from .experimental._sink4 import Sink4Bicop

        class _SwappedSink4(_SwapMixin, Sink4Bicop):
            def __init__(self, inner) -> None:
                self._c = inner._c
                self._info = inner._info
                self._inner = inner

            def hfunc1(self, u, method="table", num_threads=1):
                if method not in ("table", None):
                    raise ValueError("sink4 h-functions are closed-form; method must be 'table'")
                return self._inner.hfunc2(self._sw(u))

            def hfunc2(self, u, method="table", num_threads=1):
                if method not in ("table", None):
                    raise ValueError("sink4 h-functions are closed-form; method must be 'table'")
                return self._inner.hfunc1(self._sw(u))

            def hinv1(self, u, num_threads=1):
                return self._inner.hinv2(self._sw(u))

            def hinv2(self, u, num_threads=1):
                return self._inner.hinv1(self._sw(u))

            def simulate(self, n, seeds=(), num_threads=1):
                return self._inner.simulate(n, seeds)[:, ::-1]

            def __repr__(self) -> str:
                return repr(self._inner)[:-1] + " (arguments swapped)>"

        _SWAPPED_SINK4 = _SwappedSink4
    return _SWAPPED_SINK4(inner)


class _SwapMixin:
    """Evaluation of a pair copula with its arguments exchanged: c'(u1, u2) = c(u2, u1)."""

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

    def to_dict(self):
        raise NotImplementedError("serialise the Vinecop instead")


class _Swapped(_SwapMixin, Bicop):
    """View of an ATOMS8 pair copula with its arguments exchanged."""

    def __init__(self, inner: Bicop) -> None:
        self._c = inner._c
        self._inner = inner

    def density_grid(self):
        return self._inner.density_grid().T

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
                self.index[id(e["core"])] = e["key"]

    def _cond(self, var: int, D: frozenset, U: dict, memo: dict) -> np.ndarray:
        """F(var | D) at the data, computed from lower trees."""
        if not D:
            return U[var]
        key = (var, D)
        if key in memo:
            return memo[key]
        core_edge, a, b, Dlow = self.by_nodeset[key]
        pc = _edge_copula(core_edge)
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
            if core_edge.family != 0:
                raise ValueError("compiled sampling plans support ATOMS8 edges only")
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
                pc = _edge_copula(core_edge)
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
