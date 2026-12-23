"""Fused Triton kernels for :class:`atomvine.torch.VineSampler` (CUDA only).

One launch per step type and dependency level: program (i, j) evaluates step j of the level
on a block of rows, entirely in registers (stencil weights, bisection for the node interval,
the panel quintic, safeguarded Newton, the normal CDF and quantile), reading the tables with
gathers that the GPU's caches serve. The algorithm is that of ``eval_torch`` /
``inverse_torch`` in ``_sampling.py``, the reference.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._sampling import CO, DS, MS, NC, NS, NT, TAIL, TSZ, ZCLIP

_LOG2NT = int(math.log2(NT))
_INV_DEN = [1.0 / math.prod(k - j for j in range(CO) if j != k) for k in range(CO)]


@triton.jit
def _stencil(zc, k, C, NC: tl.constexpr, ZCLIP: tl.constexpr):
    zcc = tl.minimum(tl.maximum(zc, -ZCLIP), ZCLIP)
    pos = (zcc + ZCLIP) / tl.load(C + 9)
    a0f = tl.minimum(tl.maximum(tl.floor(pos) - 3.0, 0.0), NC - 7.0)
    t = (pos - a0f)[:, None]
    kf = k.to(zc.dtype)[None, :]
    w = tl.full(t.shape, 1.0, zc.dtype) * tl.full(kf.shape, 1.0, zc.dtype)
    for j in tl.static_range(8):
        w = w * tl.where(kf == j, 1.0, t - j)
    inv = tl.load(C + k)[None, :]  # Lagrange denominators
    return a0f.to(tl.int64), w * inv


@triton.jit
def _comb(T, base, node, m: tl.constexpr, w, k, mask, NS: tl.constexpr, MS: tl.constexpr):
    idx = (base + node * NS + m * MS)[:, None] + k[None, :]
    v = tl.load(T + idx, mask=mask[:, None], other=0.0).to(w.dtype)
    return tl.sum(v * w, axis=1)


@triton.jit
def _poly(H0, g0, gp0, H1, g1, gp1, DS: tl.constexpr):
    m0 = g0 * DS
    m1 = g1 * DS
    a0 = gp0 * (DS * DS)
    a1 = gp1 * (DS * DS)
    D = H0 - H1
    c2 = 0.5 * a0
    c3 = -10.0 * D - 6.0 * m0 - 1.5 * a0 + 0.5 * a1 - 4.0 * m1
    c4 = 15.0 * D + 8.0 * m0 + 1.5 * a0 - a1 + 7.0 * m1
    c5 = -6.0 * D - 3.0 * m0 - 0.5 * a0 + 0.5 * a1 - 3.0 * m1
    return m0, c2, c3, c4, c5


@triton.jit
def _eval_kernel(
    U, Z, T, C, OPS, REMAP, N, M, E,
    NC: tl.constexpr, NT: tl.constexpr, NS: tl.constexpr, MS: tl.constexpr, TSZ: tl.constexpr,
    DS: tl.constexpr, ZCLIP: tl.constexpr, BLOCK: tl.constexpr,
):  # fmt: skip
    op = tl.program_id(1)
    tab = tl.load(REMAP + tl.load(OPS + op * 5))
    cs = tl.load(OPS + op * 5 + 1)
    rs = tl.load(OPS + op * 5 + 2)
    os = tl.load(OPS + op * 5 + 3)
    oz = tl.load(OPS + op * 5 + 4)
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < N
    k = tl.arange(0, 8)
    zc = tl.load(Z + cs * N + rows, mask=mask, other=0.0)
    x = tl.load(Z + rs * N + rows, mask=mask, other=0.0)
    r = tl.load(U + rs * N + rows, mask=mask, other=0.5)
    a0, w = _stencil(zc, k, C, NC, ZCLIP)
    base = ((rows // M) * E + tab) * TSZ + a0
    pp = (tl.minimum(tl.maximum(x, -ZCLIP), ZCLIP) + ZCLIP) / DS
    b = tl.minimum(pp.to(tl.int64), NT - 1)
    t = pp - b.to(pp.dtype)
    H0 = _comb(T, base, b, 0, w, k, mask, NS, MS)
    H1 = _comb(T, base, b + 1, 0, w, k, mask, NS, MS)
    m0, c2, c3, c4, c5 = _poly(
        H0,
        _comb(T, base, b, 1, w, k, mask, NS, MS),
        _comb(T, base, b, 2, w, k, mask, NS, MS),
        H1,
        _comb(T, base, b + 1, 1, w, k, mask, NS, MS),
        _comb(T, base, b + 1, 2, w, k, mask, NS, MS),
        DS,
    )
    h = H0 + t * (m0 + t * (c2 + t * (c3 + t * (c4 + t * c5))))
    TAIL = tl.load(C + 8)
    hl = _comb(T, base, 0, 0, w, k, mask, NS, MS) * r / TAIL
    hr = 1.0 - (1.0 - _comb(T, base, NT, 0, w, k, mask, NS, MS)) * (1.0 - r) / TAIL
    h = tl.where(x <= -ZCLIP, hl, tl.where(x >= ZCLIP, hr, h))
    h = tl.minimum(tl.maximum(h, tl.load(C + 10)), tl.load(C + 11))
    tl.store(U + os * N + rows, h, mask=mask)
    if oz != 0:
        q = libdevice.normcdfinv(tl.minimum(tl.maximum(h, tl.load(C + 12)), tl.load(C + 13)))
        tl.store(Z + os * N + rows, tl.minimum(tl.maximum(q, -ZCLIP), ZCLIP), mask=mask)


@triton.jit
def _inverse_kernel(
    U, Z, T, C, OPS, REMAP, N, M, E,
    NC: tl.constexpr, NT: tl.constexpr, LOG2NT: tl.constexpr, NS: tl.constexpr, MS: tl.constexpr,
    TSZ: tl.constexpr, DS: tl.constexpr, ZCLIP: tl.constexpr, NEWTON: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    op = tl.program_id(1)
    tab = tl.load(REMAP + tl.load(OPS + op * 4))
    cs = tl.load(OPS + op * 4 + 1)
    ps = tl.load(OPS + op * 4 + 2)
    os = tl.load(OPS + op * 4 + 3)
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < N
    k = tl.arange(0, 8)
    zc = tl.load(Z + cs * N + rows, mask=mask, other=0.0)
    p = tl.load(U + ps * N + rows, mask=mask, other=0.5)
    p = tl.minimum(tl.maximum(p, 0.0), 1.0)
    TAIL = tl.load(C + 8)
    TOL = tl.load(C + 14)
    a0, w = _stencil(zc, k, C, NC, ZCLIP)
    base = ((rows // M) * E + tab) * TSZ + a0
    pL = _comb(T, base, 0, 0, w, k, mask, NS, MS)
    pR = _comb(T, base, NT, 0, w, k, mask, NS, MS)
    lo = tl.zeros([BLOCK], dtype=tl.int64)
    for s in tl.static_range(LOG2NT):  # branch-free bisection for the node interval
        mid = lo + (NT >> (s + 1))
        lo = tl.where(_comb(T, base, mid, 0, w, k, mask, NS, MS) < p, mid, lo)
    H0 = _comb(T, base, lo, 0, w, k, mask, NS, MS)
    H1 = _comb(T, base, lo + 1, 0, w, k, mask, NS, MS)
    m0, c2, c3, c4, c5 = _poly(
        H0,
        _comb(T, base, lo, 1, w, k, mask, NS, MS),
        _comb(T, base, lo, 2, w, k, mask, NS, MS),
        H1,
        _comb(T, base, lo + 1, 1, w, k, mask, NS, MS),
        _comb(T, base, lo + 1, 2, w, k, mask, NS, MS),
        DS,
    )
    # Cubic Hermite start for the inverse, then safeguarded Newton (fixed step count).
    D = H1 - H0
    uu = tl.minimum(tl.maximum((p - H0) / D, 0.0), 1.0)
    m1 = m0 + 2.0 * c2 + 3.0 * c3 + 4.0 * c4 + 5.0 * c5
    s0 = tl.where(m0 > D / 3.0, D / m0, 3.0)
    s1 = tl.where(m1 > D / 3.0, D / m1, 3.0)
    u2 = uu * uu
    u3 = u2 * uu
    t = -2.0 * u3 + 3.0 * u2 + (u3 - 2.0 * u2 + uu) * s0 + (u3 - u2) * s1
    t = tl.minimum(tl.maximum(t, 0.0), 1.0)
    tlo = tl.zeros_like(t)
    thi = tl.zeros_like(t) + 1.0
    # NEWTON safeguarded steps; blocks with an unconverged lane continue up to 4 * NEWTON
    # (the cubic start makes 2-3 steps enough almost everywhere).
    it = 0
    pending = 1
    while (it < 4 * NEWTON) & (pending > 0):
        f = H0 + t * (m0 + t * (c2 + t * (c3 + t * (c4 + t * c5)))) - p
        d = m0 + t * (2.0 * c2 + t * (3.0 * c3 + t * (4.0 * c4 + t * 5.0 * c5)))
        done = tl.abs(f) <= TOL
        neg = f < 0.0
        tlo = tl.where(neg, t, tlo)
        thi = tl.where(neg, thi, t)
        tn = t - f / d
        tn = tl.where((d > 0.0) & (tn > tlo) & (tn < thi), tn, 0.5 * (tlo + thi))
        step = tl.abs(tn - t)
        t = tl.where(done, t, tn)
        it += 1
        if it >= NEWTON:
            live = mask & (p > pL) & (p < pR) & ~done & (step > 1e-14) & (thi - tlo > 1e-14)
            pending = tl.max(live.to(tl.int32), axis=0)
    x = -ZCLIP + (lo.to(t.dtype) + t) * DS
    u = libdevice.normcdf(x)
    left = p <= pL
    right = p >= pR
    ul = tl.where(pL > 0.0, tl.minimum(tl.maximum(TAIL * p / pL, 0.0), TAIL), 0.0)
    ur = tl.where(
        pR < 1.0, tl.minimum(tl.maximum(1.0 - TAIL * (1.0 - p) / (1.0 - pR), 1.0 - TAIL), 1.0), 1.0
    )
    u = tl.where(left, ul, tl.where(right, ur, u))
    z = tl.where(left, -ZCLIP, tl.where(right, ZCLIP, x))
    tl.store(U + os * N + rows, u, mask=mask)
    tl.store(Z + os * N + rows, z, mask=mask)


# Triton turns Python float constants into float32 literals, so the inexact ones are read
# from memory in the table dtype: Lagrange denominators 0-7, TAIL, conditioning step,
# h clamp, quantile clamp, Newton tolerance. (Exact ones, e.g. DS = 7 / 256, stay literal.)
def _const_tensor(dtype: torch.dtype, device) -> torch.Tensor:
    tol = 4e-16 if dtype == torch.float64 else 2e-7
    vals = [*_INV_DEN, TAIL, 2.0 * ZCLIP / NC, 1e-10, 1.0 - 1e-10, 1e-12, 1.0 - 1e-12, tol]
    return torch.tensor(vals, dtype=dtype, device=device)


_STATIC = dict(NC=NC, NT=NT, NS=NS, MS=MS, TSZ=TSZ, DS=DS, ZCLIP=ZCLIP)


def run_levels(S, U, Z, tables, guides, remap, K: int, m: int, E: int, block: int = 128) -> None:
    """Run the levels of schedule S on slot storage U, Z ([nslots, K * m])."""
    del guides  # the kernels bisect; the guide pays off on CPUs, not on GPUs
    N = K * m
    T = tables.reshape(-1)
    C = _const_tensor(U.dtype, U.device)
    grid_rows = triton.cdiv(N, block)
    for ev, iv in S.levels:
        if len(ev):
            ops = torch.as_tensor(ev, device=U.device)
            _eval_kernel[(grid_rows, len(ev))](
                U, Z, T, C, ops, remap, N, m, E, BLOCK=block, **_STATIC
            )
        if len(iv):
            ops = torch.as_tensor(iv, device=U.device)
            _inverse_kernel[(grid_rows, len(iv))](
                U,
                Z,
                T,
                C,
                ops,
                remap,
                N,
                m,
                E,
                LOG2NT=_LOG2NT,
                NEWTON=3,
                BLOCK=block,
                **_STATIC,
            )
