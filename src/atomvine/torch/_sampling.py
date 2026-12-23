"""Batched sampling of fitted vines on a torch device (CUDA or CPU).

:class:`VineSampler` runs the (inverse) Rosenblatt transform of one fitted
:class:`atomvine.Vinecop`, or of many fitted vines with the same structure at once
(bootstrap replicates, scenario sets), on the same h-function tables as the C++ core:

* the tables and inverse guides are exported from the core (``Vinecop.export_tables``) and
  kept on the device, so the device evaluates the same interpolants as the CPU;
* the vine recursion is the straight-line program of ``_Sampler.program``, scheduled by
  dependency level: every step of a level runs in one launch per step type (h-function or
  h-inverse), and the slot storage is reused across levels;
* on CUDA with Triton, each launch is one fused kernel (``_triton.py``); elsewhere a chunked
  pure-torch implementation of the same algorithm is used.

Not differentiable: this is a sampler. ``atomvine.torch.Vinecop`` is the differentiable path.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch

from .. import _core

_L = _core.table_layout()
NC, NT, CO, GK = int(_L["cond"]), int(_L["run"]), int(_L["corder"]), int(_L["guide"])
ZCLIP = float(_L["zclip"])
NA, NB = NC + 1, NT + 1
MS, NS = NA, 3 * NA  # strides: between H, g, g' at a node; between running nodes
TSZ = NB * NS  # doubles per table (one direction of one pair copula)
DS = 2.0 * ZCLIP / NT
TAIL = 0.5 * math.erfc(ZCLIP / math.sqrt(2.0))  # Phi(-ZCLIP)
#: The device code is written for the default table layout.
SUPPORTED = (
    CO == 8 and float(_L["cratio"]) <= 1.0 and int(_L["quintic"]) == 1 and NT & (NT - 1) == 0
)
_INV_DEN = [1.0 / math.prod(k - j for j in range(CO) if j != k) for k in range(CO)]

EVAL, INV = 0, 1


# ---- scheduling -------------------------------------------------------------------------


@dataclass
class _Schedule:
    """A program on device slots, grouped by dependency level."""

    d: int
    nslots: int
    in_z: list[int]  # input columns whose normal score is needed
    out_slots: list[int]
    table_keys: list[tuple[int, int, int]]  # (tree, edge, direction) of each table used
    # per level: (eval ops [m, 5] = table, cond, run, out, out_z; inv ops [m, 4] = table, cond,
    # p, out), as int64 numpy arrays
    levels: list[tuple[np.ndarray, np.ndarray]]


def _schedule(d: int, steps: list[list[int]], out: list[int]) -> _Schedule:
    nval = d + len(steps)
    level = [0] * nval
    norm = []  # (type, table key, cond value, run / p value)
    for i, (kind, tree, edge, a, b) in enumerate(steps):
        level[d + i] = 1 + max(level[a], level[b])
        if kind == 0:  # hfunc1(u=a, v=b) = h(v | u): table h1, conditioning a, running b
            norm.append((EVAL, (tree, edge, 1), a, b))
        elif kind == 1:  # hfunc2(u=a, v=b) = h(u | v): table h2, conditioning b, running a
            norm.append((EVAL, (tree, edge, 2), b, a))
        elif kind == 2:  # hinv1(u=a, p=b): table h1, conditioning a
            norm.append((INV, (tree, edge, 1), a, b))
        else:  # hinv2(p=a, v=b): table h2, conditioning b
            norm.append((INV, (tree, edge, 2), b, a))
    need_z = [False] * nval
    last = [-1] * nval
    for i, (typ, _, c, x) in enumerate(norm):
        lv = level[d + i]
        need_z[c] = True
        if typ == EVAL:
            need_z[x] = True
        last[c] = max(last[c], lv)
        last[x] = max(last[x], lv)
    big = 1 << 30
    for v in out:
        last[v] = big
    keys: dict = {}
    nlev = max(level[d:], default=0)
    by_level: list[list[int]] = [[] for _ in range(nlev + 1)]
    for i in range(len(steps)):
        by_level[level[d + i]].append(i)
    slot = list(range(d)) + [-1] * len(steps)
    free = [j for j in range(d) if last[j] < 0]
    nslots = d
    levels = []
    for lv in range(1, nlev + 1):
        ev, iv = [], []
        for i in by_level[lv]:
            typ, key, c, x = norm[i]
            if free:
                s = free.pop()
            else:
                s = nslots
                nslots += 1
            slot[d + i] = s
            t = keys.setdefault(key, len(keys))
            if typ == EVAL:
                ev.append((t, slot[c], slot[x], s, int(need_z[d + i])))
            else:
                iv.append((t, slot[c], slot[x], s))
        for i in by_level[lv]:  # values whose last use is this level free their slots after it
            for v in (norm[i][2], norm[i][3], d + i):
                if last[v] == lv:
                    free.append(slot[v])
                    last[v] = -2  # freed
        levels.append(
            (
                np.array(ev, dtype=np.int64).reshape(-1, 5),
                np.array(iv, dtype=np.int64).reshape(-1, 4),
            )
        )
    return _Schedule(
        d=d,
        nslots=nslots,
        in_z=[j for j in range(d) if need_z[j]],
        out_slots=[slot[v] for v in out],
        table_keys=list(keys),
        levels=levels,
    )


# ---- pure-torch kernels (reference and fallback) ----------------------------------------


def _stencil(zc: torch.Tensor):
    pos = (zc.clamp(-ZCLIP, ZCLIP) + ZCLIP) / (2.0 * ZCLIP / NC)
    a0 = (torch.floor(pos) - (CO // 2 - 1)).clamp(0, NC + 1 - CO)
    t = pos - a0
    k = torch.arange(CO, device=zc.device, dtype=zc.dtype)
    diff = t[:, None] - k[None, :]
    one = torch.ones_like(diff[:, :1])
    pre = torch.cumprod(torch.cat([one, diff[:, :-1]], 1), 1)
    suf = torch.flip(torch.cumprod(torch.cat([one, torch.flip(diff[:, 1:], [1])], 1), 1), [1])
    w = pre * suf * torch.tensor(_INV_DEN, device=zc.device, dtype=zc.dtype)
    return a0.long(), w


class _Comb:
    """Stencil-combined table values: sum_k w_k T[table, node, m, a0 + k]."""

    def __init__(self, T: torch.Tensor, tid: torch.Tensor, zc: torch.Tensor) -> None:
        a0, self.w = _stencil(zc)
        self.T = T
        self.base = tid * TSZ + a0
        self.k = torch.arange(CO, device=zc.device)

    def __call__(self, node, m: int = 0) -> torch.Tensor:
        idx = (self.base + node * NS + m * MS)[:, None] + self.k
        return (self.T[idx].to(self.w.dtype) * self.w).sum(1)


def _poly(H0, g0, gp0, H1, g1, gp1):
    m0, m1, a0, a1 = g0 * DS, g1 * DS, gp0 * (DS * DS), gp1 * (DS * DS)
    D = H0 - H1
    return (
        H0,
        m0,
        0.5 * a0,
        -10.0 * D - 6.0 * m0 - 1.5 * a0 + 0.5 * a1 - 4.0 * m1,
        15.0 * D + 8.0 * m0 + 1.5 * a0 - a1 + 7.0 * m1,
        -6.0 * D - 3.0 * m0 - 0.5 * a0 + 0.5 * a1 - 3.0 * m1,
    )


def _poly_eval(c, t):
    v = c[0] + t * (c[1] + t * (c[2] + t * (c[3] + t * (c[4] + t * c[5]))))
    d = c[1] + t * (2.0 * c[2] + t * (3.0 * c[3] + t * (4.0 * c[4] + t * 5.0 * c[5])))
    return v, d


def eval_torch(T: torch.Tensor, tid: torch.Tensor, zc, x, r) -> torch.Tensor:
    """Table h-function: conditioning score zc, running score x (clamped), running uniform r."""
    C = _Comb(T, tid, zc)
    pp = (x.clamp(-ZCLIP, ZCLIP) + ZCLIP) / DS
    b = pp.long().clamp(0, NT - 1)
    t = pp - b
    c = _poly(C(b), C(b, 1), C(b, 2), C(b + 1), C(b + 1, 1), C(b + 1, 2))
    h, _ = _poly_eval(c, t)
    h = torch.where(x <= -ZCLIP, C(0) * r / TAIL, h)
    h = torch.where(x >= ZCLIP, 1.0 - (1.0 - C(NT)) * (1.0 - r) / TAIL, h)
    return h.clamp(1e-10, 1.0 - 1e-10)


def inverse_torch(T: torch.Tensor, tid: torch.Tensor, zc, p, newton: int = 8):
    """Table h-inverse: (u, z) with h(u | zc) = p, z the clamped normal score of u."""
    C = _Comb(T, tid, zc)
    p = p.clamp(0.0, 1.0)
    pL, pR = C(0), C(NT)
    lo = torch.zeros_like(tid)
    half = NT // 2
    while half >= 1:  # branch-free bisection for the node interval
        mid = lo + half
        lo = torch.where(C(mid) < p, mid, lo)
        half //= 2
    H0, H1 = C(lo), C(lo + 1)
    c = _poly(H0, C(lo, 1), C(lo, 2), H1, C(lo + 1, 1), C(lo + 1, 2))
    D = H1 - H0
    u = ((p - H0) / D).clamp(0.0, 1.0)
    s0 = torch.where(c[1] > D / 3.0, D / c[1], torch.full_like(D, 3.0))
    m1 = c[1] + 2.0 * c[2] + 3.0 * c[3] + 4.0 * c[4] + 5.0 * c[5]  # slope at t = 1
    s1 = torch.where(m1 > D / 3.0, D / m1, torch.full_like(D, 3.0))
    u2, u3 = u * u, u * u * u
    t = (-2.0 * u3 + 3.0 * u2 + (u3 - 2.0 * u2 + u) * s0 + (u3 - u2) * s1).clamp(0.0, 1.0)
    tl, th = torch.zeros_like(t), torch.ones_like(t)
    for _ in range(newton):  # safeguarded Newton, fixed number of steps
        f, d = _poly_eval(c, t)
        f = f - p
        done = f.abs() <= 4e-16
        neg = f < 0
        tl = torch.where(neg, t, tl)
        th = torch.where(neg, th, t)
        tn = t - f / d
        tn = torch.where((d > 0) & (tn > tl) & (tn < th), tn, 0.5 * (tl + th))
        t = torch.where(done, t, tn)
    x = -ZCLIP + (lo + t) * DS
    out = torch.special.ndtr(x)
    left, right = p <= pL, p >= pR
    out = torch.where(
        left, torch.where(pL > 0, (TAIL * p / pL).clamp(0.0, TAIL), torch.zeros_like(p)), out
    )
    out = torch.where(
        right,
        torch.where(
            pR < 1, (1.0 - TAIL * (1.0 - p) / (1.0 - pR)).clamp(1.0 - TAIL, 1.0), 1.0 + 0 * p
        ),
        out,
    )
    z = torch.where(
        left, torch.full_like(x, -ZCLIP), torch.where(right, torch.full_like(x, ZCLIP), x)
    )
    return out, z


def score_torch(u: torch.Tensor) -> torch.Tensor:
    """Normal score clamped to [-ZCLIP, ZCLIP], as clamp(norm_quantile(u))."""
    return torch.special.ndtri(u.clamp(1e-12, 1.0 - 1e-12)).clamp(-ZCLIP, ZCLIP)


# ---- the sampler -------------------------------------------------------------------------


def _resolve_device(device) -> torch.device:
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


class VineSampler:
    """(Inverse) Rosenblatt transforms and simulation of fitted vines on a torch device.

    Parameters
    ----------
    vines:
        A fitted :class:`atomvine.Vinecop`, or a sequence of them with the same structure
        (same R-vine and the same independence edges, e.g. parameter replicates); a batch of
        ``K`` vines transforms ``[K, n, d]`` inputs, model ``k`` on slice ``k``.
    device:
        Torch device; ``None`` picks CUDA when available.
    dtype:
        ``torch.float64`` (default) evaluates the tables exactly as the CPU core does;
        ``torch.float32`` stores and evaluates them in single precision (about 1e-6 in the
        uniforms; see ``docs/design/fast-sampling.md``).
    backend:
        ``"triton"`` (fused CUDA kernels), ``"torch"`` (chunked torch operations, any device) or
        ``"auto"`` (Triton on CUDA when importable).
    chunk_rows:
        Rows per pass (per model); bounds device memory at about
        ``K * chunk_rows * nslots * 16`` bytes plus the tables.
    num_threads:
        CPU threads for building the tables in the core (0 = all).
    """

    def __init__(
        self,
        vines,
        device=None,
        dtype: torch.dtype = torch.float64,
        backend: str = "auto",
        chunk_rows: int = 1 << 20,
        num_threads: int = 0,
    ) -> None:
        if not SUPPORTED:  # pragma: no cover - only non-default builds
            raise RuntimeError("VineSampler needs the default h-table layout")
        self.batched = isinstance(vines, Sequence)
        self.vines = list(vines) if self.batched else [vines]
        if not self.vines:
            raise ValueError("need at least one vine")
        self.device = _resolve_device(device)
        if dtype not in (torch.float64, torch.float32):
            raise ValueError("dtype must be torch.float64 or torch.float32")
        self.dtype = dtype
        if backend == "auto":
            backend = "triton" if self.device.type == "cuda" and _triton_available() else "torch"
        if backend not in ("triton", "torch"):
            raise ValueError("backend must be 'auto', 'triton' or 'torch'")
        if backend == "triton" and self.device.type != "cuda":
            raise ValueError("the triton backend needs a CUDA device")
        self.backend = backend
        self.chunk_rows = int(chunk_rows)
        v0 = self.vines[0]
        self.d = v0.dim
        programs = {}
        for which, inverse in (("inverse", True), ("forward", False)):
            progs = [_program(v, inverse) for v in self.vines]
            if any(p != progs[0] for p in progs[1:]):
                raise ValueError("the vines of a batch must have the same structure")
            programs[which] = _schedule(self.d, *progs[0])
        self.schedules = programs
        # One table set for both directions of the transform: the union of the keys.
        keys: dict = {}
        for s in programs.values():
            for k in s.table_keys:
                keys.setdefault(k, len(keys))
        self.keys = list(keys)
        self.remap = {
            w: torch.tensor([keys[k] for k in s.table_keys] or [0], dtype=torch.long)
            for w, s in programs.items()
        }
        self.tables, self.guides = self._export(num_threads)

    # ---- tables ---------------------------------------------------------------------------
    def _export(self, num_threads: int):
        K, E = len(self.vines), len(self.keys)
        tab = torch.empty((K, max(E, 1), TSZ), dtype=self.dtype, device=self.device)
        gde = torch.empty((K, max(E, 1), NA * (GK + 1)), dtype=torch.float32, device=self.device)
        edges = sorted({(t, e) for t, e, _ in self.keys})
        for k, v in enumerate(self.vines):
            arrs = dict(zip(edges, v._v.export_tables(edges, num_threads), strict=True))
            for i, (t, e, direction) in enumerate(self.keys):
                h1, h2, g1, g2 = arrs[(t, e)]
                h, g = (h1, g1) if direction == 1 else (h2, g2)
                tab[k, i] = torch.from_numpy(np.asarray(h)).to(self.device, self.dtype)
                gde[k, i] = torch.from_numpy(np.asarray(g)).to(self.device)
        return tab, gde

    @property
    def table_bytes(self) -> int:
        return self.tables.numel() * self.tables.element_size() + self.guides.numel() * 4

    # ---- transforms -------------------------------------------------------------------------
    def _as_input(self, x) -> torch.Tensor:
        x = torch.as_tensor(x, dtype=self.dtype, device=self.device)
        K = len(self.vines)
        if self.batched:
            if x.dim() != 3 or x.shape[0] != K or x.shape[2] != self.d:
                raise ValueError(f"expected a [{K}, n, {self.d}] input")
        else:
            if x.dim() != 2 or x.shape[1] != self.d:
                raise ValueError(f"expected an [n, {self.d}] input")
            x = x[None]
        return x

    def inverse_rosenblatt(self, w) -> torch.Tensor:
        """Independent uniforms ``[n, d]`` (``[K, n, d]`` for a batch) to copula samples."""
        return self._run("inverse", self._as_input(w))

    def rosenblatt(self, u) -> torch.Tensor:
        """Copula data to independent uniforms (the core's sampling order)."""
        return self._run("forward", self._as_input(u))

    def simulate(self, n: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """``n`` samples (per vine of a batch) from uniforms drawn on the device."""
        K = len(self.vines)
        w = torch.rand((K, n, self.d), generator=generator, device=self.device, dtype=self.dtype)
        x = self._run("inverse", w)
        return x if self.batched else x

    def _run(self, which: str, x: torch.Tensor) -> torch.Tensor:
        S = self.schedules[which]
        K, n, d = x.shape
        out = torch.empty_like(x)
        remap = self.remap[which].to(self.device)
        E = self.tables.shape[1]
        for lo in range(0, n, self.chunk_rows):
            hi = min(n, lo + self.chunk_rows)
            res = self._run_chunk(S, x[:, lo:hi], remap, E)
            out[:, lo:hi] = res
        return out if self.batched else out[0]

    def _run_chunk(
        self, S: _Schedule, x: torch.Tensor, remap: torch.Tensor, E: int
    ) -> torch.Tensor:
        K, m, d = x.shape
        N = K * m
        U = torch.empty((S.nslots, N), dtype=self.dtype, device=self.device)
        Z = torch.empty_like(U)
        U[:d] = x.permute(2, 0, 1).reshape(d, N)
        if S.in_z:
            iz = torch.tensor(S.in_z, device=self.device)
            Z[iz] = score_torch(U[iz])
        if self.backend == "triton":
            from ._triton import run_levels

            run_levels(S, U, Z, self.tables, self.guides, remap, K, m, E)
        else:
            self._levels_torch(S, U, Z, remap, K, m, E)
        res = U[torch.tensor(S.out_slots, device=self.device)]
        return res.reshape(d, K, m).permute(1, 2, 0)

    def _levels_torch(self, S, U, Z, remap, K, m, E) -> None:
        T = self.tables.reshape(-1)
        dev = self.device
        model = torch.arange(K, device=dev).repeat_interleave(m)  # model of each row
        rows = torch.arange(K * m, device=dev)
        # Points per torch call: the gathers materialise [points, 8] index and value tensors.
        step = max(1, (1 << 20) // max(1, K * m))
        for ev, iv in S.levels:
            for ops, typ in ((ev, EVAL), (iv, INV)):
                for o0 in range(0, len(ops), step):
                    blk = torch.as_tensor(ops[o0 : o0 + step], device=dev)
                    nb = blk.shape[0]
                    tid = (model[None, :] * E + remap[blk[:, 0]][:, None]).reshape(-1)
                    c = (blk[:, 1][:, None] * (K * m) + rows[None, :]).reshape(-1)
                    a = (blk[:, 2][:, None] * (K * m) + rows[None, :]).reshape(-1)
                    o = blk[:, 3]
                    zc = Z.view(-1)[c]
                    if typ == EVAL:
                        h = eval_torch(T, tid, zc, Z.view(-1)[a], U.view(-1)[a]).view(nb, -1)
                        U[o] = h.to(U.dtype)
                        oz = blk[:, 4].bool()
                        if bool(oz.any()):
                            Z[o[oz]] = score_torch(h[oz])
                    else:
                        u, z = inverse_torch(T, tid, zc, U.view(-1)[a])
                        U[o] = u.view(nb, -1).to(U.dtype)
                        Z[o] = z.view(nb, -1).to(Z.dtype)


def _program(vine, inverse: bool):
    from .._vinecop import _Sampler

    return _Sampler(vine).program(inverse)


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True
