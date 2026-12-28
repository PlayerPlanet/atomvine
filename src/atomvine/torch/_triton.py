"""Fused Triton kernels for :class:`atomvine.torch.VineSampler` (CUDA only).

One launch per step type and dependency level: program (i, j) evaluates step j of the level
on a block of rows, entirely in registers (stencil weights, the inverse guide, the panel
quintic, safeguarded Newton, the normal CDF and quantile). All per-row state is kept as 1-D
vectors, one row per thread: the stencil and guide sums are unrolled over their 8 nodes so
the compiler neither shuffles across lanes nor replicates per-row arithmetic. The algorithm
is that of ``eval_torch`` / ``inverse_torch`` in ``_sampling.py``, the reference.
"""

from __future__ import annotations

import math

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from ._sampling import CO, DS, GK, GUIDE_SIZE, LOGIT_L, MS, NA, NC, NS, NT, TAIL, TSZ, ZCLIP

_INV_DEN = [1.0 / math.prod(k - j for j in range(CO) if j != k) for k in range(CO)]


@triton.jit
def _stencil8(zc, C, NC: tl.constexpr, ZCLIP: tl.constexpr):
    """Clamped conditioning stencil: (a0, weights w0..w7) as 1-D vectors."""
    zcc = tl.minimum(tl.maximum(zc, -ZCLIP), ZCLIP)
    pos = (zcc + ZCLIP) / tl.load(C + 9)
    a0f = tl.minimum(tl.maximum(tl.floor(pos) - 3.0, 0.0), NC - 7.0)
    t = pos - a0f
    m1 = t - 1.0
    m2 = t - 2.0
    m3 = t - 3.0
    m4 = t - 4.0
    m5 = t - 5.0
    m6 = t - 6.0
    m7 = t - 7.0
    s7 = m7
    s6 = m6 * s7
    s5 = m5 * s6
    s4 = m4 * s5
    s3 = m3 * s4
    s2 = m2 * s3
    s1 = m1 * s2
    p1 = t
    p2 = p1 * m1
    p3 = p2 * m2
    p4 = p3 * m3
    p5 = p4 * m4
    p6 = p5 * m5
    p7 = p6 * m6
    w0 = s1 * tl.load(C + 0)
    w1 = p1 * s2 * tl.load(C + 1)
    w2 = p2 * s3 * tl.load(C + 2)
    w3 = p3 * s4 * tl.load(C + 3)
    w4 = p4 * s5 * tl.load(C + 4)
    w5 = p5 * s6 * tl.load(C + 5)
    w6 = p6 * s7 * tl.load(C + 6)
    w7 = p7 * tl.load(C + 7)
    return a0f.to(tl.int64), w0, w1, w2, w3, w4, w5, w6, w7


@triton.jit
def _comb8(
    T, base, node, m: tl.constexpr, mask, NS: tl.constexpr, MS: tl.constexpr,
    w0, w1, w2, w3, w4, w5, w6, w7,
):  # fmt: skip
    off = base + node * NS + m * MS
    v0 = tl.load(T + off + 0, mask=mask, other=0.0)
    v1 = tl.load(T + off + 1, mask=mask, other=0.0)
    v2 = tl.load(T + off + 2, mask=mask, other=0.0)
    v3 = tl.load(T + off + 3, mask=mask, other=0.0)
    v4 = tl.load(T + off + 4, mask=mask, other=0.0)
    v5 = tl.load(T + off + 5, mask=mask, other=0.0)
    v6 = tl.load(T + off + 6, mask=mask, other=0.0)
    v7 = tl.load(T + off + 7, mask=mask, other=0.0)
    return ((v0 * w0 + v1 * w1) + (v2 * w2 + v3 * w3)) + ((v4 * w4 + v5 * w5) + (v6 * w6 + v7 * w7))


@triton.jit
def _guide_pos8(
    G, base, level, mask, NA: tl.constexpr,
    w0, w1, w2, w3, w4, w5, w6, w7,
):  # fmt: skip
    off = base + level * NA
    g0 = tl.load(G + off + 0, mask=mask, other=0.0).to(tl.float32)
    g1 = tl.load(G + off + 1, mask=mask, other=0.0).to(tl.float32)
    g2 = tl.load(G + off + 2, mask=mask, other=0.0).to(tl.float32)
    g3 = tl.load(G + off + 3, mask=mask, other=0.0).to(tl.float32)
    g4 = tl.load(G + off + 4, mask=mask, other=0.0).to(tl.float32)
    g5 = tl.load(G + off + 5, mask=mask, other=0.0).to(tl.float32)
    g6 = tl.load(G + off + 6, mask=mask, other=0.0).to(tl.float32)
    g7 = tl.load(G + off + 7, mask=mask, other=0.0).to(tl.float32)
    return (
        (g0 * w0.to(tl.float32) + g1 * w1.to(tl.float32))
        + (g2 * w2.to(tl.float32) + g3 * w3.to(tl.float32))
    ) + (
        (g4 * w4.to(tl.float32) + g5 * w5.to(tl.float32))
        + (g6 * w6.to(tl.float32) + g7 * w7.to(tl.float32))
    )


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
    zc = tl.load(Z + cs * N + rows, mask=mask, other=0.0)
    x = tl.load(Z + rs * N + rows, mask=mask, other=0.0)
    r = tl.load(U + rs * N + rows, mask=mask, other=0.5)
    a0, w0, w1, w2, w3, w4, w5, w6, w7 = _stencil8(zc, C, NC, ZCLIP)
    base = ((rows // M) * E + tab) * TSZ + a0
    pp = (tl.minimum(tl.maximum(x, -ZCLIP), ZCLIP) + ZCLIP) / DS
    b = tl.minimum(pp.to(tl.int64), NT - 1)
    t = pp - b.to(pp.dtype)
    H0 = _comb8(T, base, b, 0, mask, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    H1 = _comb8(T, base, b + 1, 0, mask, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    m0, c2, c3, c4, c5 = _poly(
        H0,
        _comb8(T, base, b, 1, mask, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7),
        _comb8(T, base, b, 2, mask, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7),
        H1,
        _comb8(T, base, b + 1, 1, mask, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7),
        _comb8(T, base, b + 1, 2, mask, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7),
        DS,
    )
    h = H0 + t * (m0 + t * (c2 + t * (c3 + t * (c4 + t * c5))))
    TAIL = tl.load(C + 8)
    # Closed-form tails are only needed when the running score is outside the table clip
    # (about 0.05% of uniform inputs); skip their two stencil loads for interior blocks.
    tail = mask & ((x <= -ZCLIP) | (x >= ZCLIP))
    hL = _comb8(T, base, 0, 0, tail, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    hR = _comb8(T, base, NT, 0, tail, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    ht = tl.where(x <= -ZCLIP, hL * r / TAIL, 1.0 - (1.0 - hR) * (1.0 - r) / TAIL)
    h = tl.where(tail, ht, h)
    h = tl.minimum(tl.maximum(h, tl.load(C + 10)), tl.load(C + 11))
    tl.store(U + os * N + rows, h, mask=mask)
    if oz != 0:
        q = libdevice.normcdfinv(tl.minimum(tl.maximum(h, tl.load(C + 12)), tl.load(C + 13)))
        tl.store(Z + os * N + rows, tl.minimum(tl.maximum(q, -ZCLIP), ZCLIP), mask=mask)


@triton.jit
def _inverse_kernel(
    U, Z, T, G, C, OPS, REMAP, N, M, E,
    NC: tl.constexpr, NT: tl.constexpr, LOG2NT: tl.constexpr, NS: tl.constexpr, MS: tl.constexpr,
    TSZ: tl.constexpr, DS: tl.constexpr, ZCLIP: tl.constexpr, NEWTON: tl.constexpr,
    GK: tl.constexpr, NA: tl.constexpr, GUIDE_SIZE: tl.constexpr, LOGIT_L: tl.constexpr,
    BLOCK: tl.constexpr,
):  # fmt: skip
    op = tl.program_id(1)
    tab = tl.load(REMAP + tl.load(OPS + op * 4))
    cs = tl.load(OPS + op * 4 + 1)
    ps = tl.load(OPS + op * 4 + 2)
    os = tl.load(OPS + op * 4 + 3)
    rows = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = rows < N
    zc = tl.load(Z + cs * N + rows, mask=mask, other=0.0)
    p = tl.load(U + ps * N + rows, mask=mask, other=0.5)
    p = tl.minimum(tl.maximum(p, 0.0), 1.0)
    TAIL = tl.load(C + 8)
    TOL = tl.load(C + 14)
    a0, w0, w1, w2, w3, w4, w5, w6, w7 = _stencil8(zc, C, NC, ZCLIP)
    base = ((rows // M) * E + tab) * TSZ + a0

    # Guided node interval: combine the per-conditioning-node inverse guide with the same
    # Lagrange weights, then check the 3-interval window around the estimate. Only rare
    # misses and tail rows take the fallback below. Guide levels are uniform in logit(p),
    # so their interpolation is accurate in the tails as well as in the bulk.
    pf = tl.minimum(tl.maximum(p.to(tl.float32), 1e-7), 1.0 - 1e-7)
    tt = tl.log(pf) - tl.log(1.0 - pf)
    tt = tl.minimum(tl.maximum(tt, -LOGIT_L), LOGIT_L)
    jf = (tt + LOGIT_L) * (GK / (2.0 * LOGIT_L))
    j = tl.minimum(tl.maximum(tl.floor(jf), 0.0).to(tl.int64), GK - 1)
    fj = jf - j.to(tl.float32)
    gbase = ((rows // M) * E + tab) * GUIDE_SIZE + a0
    pos0 = _guide_pos8(G, gbase, j, mask, NA, w0, w1, w2, w3, w4, w5, w6, w7)
    pos1 = _guide_pos8(G, gbase, j + 1, mask, NA, w0, w1, w2, w3, w4, w5, w6, w7)
    pos = pos0 + fj * (pos1 - pos0)
    b = tl.minimum(tl.maximum(pos.to(tl.int64), 1), NT - 2)

    # Usually the guide's floor is the right panel: load its two endpoints, and only for
    # rows where p lies outside [Hb, Hb1] fetch the neighbour (masked loads, no branch).
    Hb = _comb8(T, base, b, 0, mask, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    Hb1 = _comb8(T, base, b + 1, 0, mask, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    m_lo = mask & (p <= Hb)
    m_hi = mask & ~m_lo & (p > Hb1)
    Hbm1 = _comb8(T, base, b - 1, 0, m_lo, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    Hbp2 = _comb8(T, base, b + 2, 0, m_hi, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    ok_mid = mask & (Hb < p) & (p <= Hb1)
    ok_lo = m_lo & (Hbm1 < p)
    ok_hi = m_hi & (p <= Hbp2)
    lo = tl.where(ok_mid, b, tl.where(ok_lo, b - 1, b + 1))
    H0 = tl.where(ok_mid, Hb, tl.where(ok_lo, Hbm1, Hb1))
    H1 = tl.where(ok_mid, Hb1, tl.where(ok_lo, Hb, Hbp2))
    pL = tl.zeros_like(p) - 1.0
    pR = tl.zeros_like(p) + 2.0
    bad = mask & ~(ok_mid | ok_lo | ok_hi)
    if tl.max(bad.to(tl.int32), axis=0) > 0:
        pLb = _comb8(T, base, 0, 0, bad, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
        pRb = _comb8(T, base, NT, 0, bad, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
        pL = tl.where(bad, pLb, pL)
        pR = tl.where(bad, pRb, pR)
        sbad = bad & (p > pLb) & (p < pRb)
        # Tail rows keep dummy values; their u, z are overwritten by the tail formulas.
        lo = tl.where(bad & ~sbad, 0, lo)
        H0 = tl.where(bad & ~sbad, 0.0, H0)
        H1 = tl.where(bad & ~sbad, 1.0, H1)
        if tl.max(sbad.to(tl.int32), axis=0) > 0:
            lob = tl.zeros([BLOCK], dtype=tl.int64)
            for s in tl.static_range(LOG2NT):
                mid = lob + (NT >> (s + 1))
                lob = tl.where(
                    _comb8(T, base, mid, 0, sbad, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7) < p,
                    mid,
                    lob,
                )
            H0b = _comb8(T, base, lob, 0, sbad, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
            H1b = _comb8(T, base, lob + 1, 0, sbad, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
            lo = tl.where(sbad, lob, lo)
            H0 = tl.where(sbad, H0b, H0)
            H1 = tl.where(sbad, H1b, H1)

    inner = mask & (p > pL) & (p < pR)
    g0 = _comb8(T, base, lo, 1, inner, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    gp0 = _comb8(T, base, lo, 2, inner, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    g1 = _comb8(T, base, lo + 1, 1, inner, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    gp1 = _comb8(T, base, lo + 1, 2, inner, NS, MS, w0, w1, w2, w3, w4, w5, w6, w7)
    m0, c2, c3, c4, c5 = _poly(H0, g0, gp0, H1, g1, gp1, DS)
    # Cubic Hermite start for the inverse, then safeguarded Newton.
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
    for _ in tl.static_range(NEWTON):
        f = H0 + t * (m0 + t * (c2 + t * (c3 + t * (c4 + t * c5)))) - p
        d = m0 + t * (2.0 * c2 + t * (3.0 * c3 + t * (4.0 * c4 + t * 5.0 * c5)))
        done = tl.abs(f) <= TOL
        neg = f < 0.0
        tlo = tl.where(neg, t, tlo)
        thi = tl.where(neg, thi, t)
        tn = t - f / d
        tn = tl.where((d > 0.0) & (tn > tlo) & (tn < thi), tn, 0.5 * (tlo + thi))
        t = tl.where(done, t, tn)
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
_STATIC_INV = dict(_STATIC, GK=GK, NA=NA, GUIDE_SIZE=GUIDE_SIZE, LOGIT_L=LOGIT_L)


def run_levels(
    S,
    U,
    Z,
    tables,
    guides,
    remap,
    K: int,
    m: int,
    E: int,
    *,
    levels=None,
    C=None,
    block: int = 128,
    num_warps: int | None = None,
) -> None:
    """Run the levels of schedule S on slot storage U, Z ([nslots, K * m])."""
    if num_warps is None:
        # Consumer GPUs run fp64 at 1/64 rate; two rows per thread (64 threads/block)
        # gives the compiler two independent rows to interleave without spilling.
        num_warps = 2 if U.dtype == torch.float64 else 4
    N = K * m
    T = tables.reshape(-1)
    G = guides.reshape(-1)
    if C is None:
        C = _const_tensor(U.dtype, U.device)
    if levels is None:
        levels = [
            (
                torch.as_tensor(ev, dtype=torch.int64, device=U.device),
                torch.as_tensor(iv, dtype=torch.int64, device=U.device),
            )
            for ev, iv in S.levels
        ]
    grid_rows = triton.cdiv(N, block)
    for ev, iv in levels:
        if len(ev):
            _eval_kernel[(grid_rows, len(ev))](
                U, Z, T, C, ev, remap, N, m, E, BLOCK=block, num_warps=num_warps, **_STATIC
            )
        if len(iv):
            _inverse_kernel[(grid_rows, len(iv))](
                U,
                Z,
                T,
                G,
                C,
                iv,
                remap,
                N,
                m,
                E,
                LOG2NT=int(math.log2(NT)),
                NEWTON=3,
                BLOCK=block,
                num_warps=num_warps,
                **_STATIC_INV,
            )
