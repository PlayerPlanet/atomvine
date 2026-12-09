#!/usr/bin/env python3
"""Prototype: ATOMS8 tree selection on the GPU, checked against atomvine's C++ CPU path.

Ports the level-0 and level-1 work of cpp/src/pair.cpp and cpp/src/vine.cpp to torch:

  * rank columns by quantised stable sort (matching radix_rank's 32-bit value key)
  * Hermite sufficient statistics as one GEMM over rank-gathered blocks of a shared table
  * atom sufficient statistics as chunked gathers with 12 joint logs per observation
  * batched damped Newton with the Hessian as one GEMM against a precomputed outer-product
    basis, per-slot active/converged/failed masks and a masked backtracking line search
  * h-function tables, bilinear interpolation and the re-rank that feeds the next tree

Everything is compared against atomvine on the CPU: the selected trees, and per edge the
parameters, log-normaliser, edf, iteration count and mean log-likelihood.
"""
from __future__ import annotations

import argparse
import math
import time

import numpy as np
import torch

try:
    from scipy.special import erfc as _erfc

    def _erfc_np(z):
        return _erfc(z)

except ImportError:  # pragma: no cover

    def _erfc_np(z):
        return np.vectorize(math.erfc)(z)


DEG, NH, NQ, NATOM, MH = 8, 9, 48, 8, 256
P0, PF = 44, 52
NG = NQ * NQ
ZCLIP, RIDGE, BQ = 3.5, 1e-6, 6.0
REFL = [(0, 0), (1, 1), (0, 1), (1, 0)]
SQRT2PI = math.sqrt(2.0 * math.pi)


# ------------------------------------------------------------------ model constants
def norm_cdf_np(z):
    return 0.5 * _erfc_np(-np.asarray(z, dtype=np.float64) / math.sqrt(2.0))


def norm_quantile_np(u):
    """Acklam + one Halley step, ported from atomvine::norm_quantile."""
    u = np.clip(np.asarray(u, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    upper = u > 0.5
    p = np.where(upper, 1.0 - u, u)
    q1 = np.sqrt(-2.0 * np.log(p))
    x1 = (
        (((((-7.784894002430293e-03 * q1 - 3.223964580411365e-01) * q1 - 2.400758277161838e+00) * q1
           - 2.549732539343734e+00) * q1 + 4.374664141464968e+00) * q1 + 2.938163982698783e+00)
        / ((((7.784695709041462e-03 * q1 + 3.224671290700398e-01) * q1 + 2.445134137142996e+00) * q1
            + 3.754408661907416e+00) * q1 + 1.0)
    )
    q2 = p - 0.5
    r = q2 * q2
    x2 = (
        (((((-3.969683028665376e+01 * r + 2.209460984245205e+02) * r - 2.759285104469687e+02) * r
           + 1.383577518672690e+02) * r - 3.066479806614716e+01) * r + 2.506628277459239e+00) * q2
        / (((((-5.447609879822406e+01 * r + 1.615858368580409e+02) * r - 1.556989798598866e+02) * r
             + 6.680131188771972e+01) * r - 1.328068155111930e+01) * r + 1.0)
    )
    x = np.where(p < 0.02425, x1, x2)
    e = norm_cdf_np(x) - p
    w = e * SQRT2PI * np.exp(0.5 * x * x)
    x = x - w / (1.0 + 0.5 * x * w)
    return np.where(upper, -x, x)


def hermite_np(z):
    """Orthonormal Hermite He_0..He_8 (atomvine::hermite)."""
    z = np.clip(np.asarray(z, dtype=np.float64), -ZCLIP, ZCLIP)
    h = np.zeros(z.shape + (NH,), dtype=np.float64)
    h[..., 0] = 1.0
    h[..., 1] = z
    for k in range(1, DEG):
        h[..., k + 1] = (z * h[..., k] - math.sqrt(k) * h[..., k - 1]) / math.sqrt(k + 1.0)
    return h


def atom_values_np(u, v):
    """Standardised Clayton(2)/Gumbel(2) corner atoms (atomvine::atom_values)."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    lo = float(norm_cdf_np(-ZCLIP))
    hi = 1.0 - lo
    out = np.zeros(u.shape + (NATOM,), dtype=np.float64)
    for a in range(NATOM):
        uu = (1.0 - u) if REFL[a % 4][0] else u
        vv = (1.0 - v) if REFL[a % 4][1] else v
        uu = np.clip(uu, lo, hi)
        vv = np.clip(vv, lo, hi)
        if a < 4:  # Clayton(2)
            out[..., a] = (math.log(3.0) - 3.0 * (np.log(uu) + np.log(vv))
                           - 2.5 * np.log(1.0 / (uu * uu) + 1.0 / (vv * vv) - 1.0))
        else:  # Gumbel(2)
            x, y = -np.log(uu), -np.log(vv)
            a2 = x * x + y * y
            aa = np.sqrt(a2)
            out[..., a] = (-aa + x + y - 1.5 * np.log(a2) + np.log(x) + np.log(y)
                           + np.log(aa + 1.0))
    return out


def gauss_legendre01(n):
    q = np.zeros(n)
    w = np.zeros(n)
    for i in range((n + 1) // 2):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        pp = 0.0
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                p0, p1 = p1, p2
            pp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / pp
            x -= dx
            if abs(dx) < 1e-15:
                break
        wt = 2.0 / ((1.0 - x * x) * pp * pp)
        q[i], w[i] = (1.0 - x) / 2.0, wt / 2.0
        q[n - 1 - i], w[n - 1 - i] = (1.0 + x) / 2.0, wt / 2.0
    return q, w


class Model:
    """Mirror of atomvine::Model (build_model), in numpy float64."""

    def __init__(self):
        ij, ik = [], []
        for j in range(DEG + 1):
            for k in range(DEG + 1):
                if 0 < j + k <= DEG:
                    ij.append(j)
                    ik.append(k)
        self.ij = np.array(ij)
        self.ik = np.array(ik)
        assert len(ij) == P0
        self.ulo = float(norm_cdf_np(-ZCLIP))
        self.uhi = float(norm_cdf_np(ZCLIP))

        qn, qw = gauss_legendre01(NQ)
        Fq = np.zeros((NQ, NH))
        uq = np.zeros(NQ)
        for a in range(NQ):
            z = -BQ + 2.0 * BQ * qn[a]
            qw[a] *= 2.0 * BQ * math.exp(-0.5 * z * z) / SQRT2PI
            uq[a] = float(norm_cdf_np(z))
            Fq[a] = hermite_np(z)

        self.W = np.zeros(NG)
        self.Phi = np.zeros((NG, PF))
        for a in range(NQ):
            for b in range(NQ):
                r = a * NQ + b
                self.W[r] = qw[a] * qw[b]
                self.Phi[r, :P0] = Fq[a, self.ij] * Fq[b, self.ik]
                self.Phi[r, P0:] = atom_values_np(uq[a], uq[b])
        ws = self.W.sum()
        self.amu = np.zeros(NATOM)
        self.asd = np.zeros(NATOM)
        for a in range(NATOM):
            col = self.Phi[:, P0 + a]
            mu = float((self.W * col).sum() / ws)
            s2 = float((self.W * (col - mu) ** 2).sum() / ws)
            self.amu[a], self.asd[a] = mu, math.sqrt(s2)
            self.Phi[:, P0 + a] = (col - mu) / self.asd[a]

        # h-function table grid: midpoints of an MH x MH partition of the unit square.
        self.gz = norm_quantile_np((np.arange(MH) + 0.5) / MH)
        self.gHg = hermite_np(self.gz)                       # [MH, NH]
        mid = (np.arange(MH) + 0.5) / MH
        gu, gv = np.meshgrid(mid, mid, indexing="ij")
        self.gAtom = (atom_values_np(gu, gv) - self.amu) / self.asd   # [MH, MH, NATOM]


# ------------------------------------------------------------------ device helpers
def rank_columns(x, device):
    """Rank each column the way atomvine::radix_rank does: 32-bit quantised value key,
    ties broken by observation index. Returns [d, n] int64."""
    x = torch.as_tensor(x, device=device, dtype=torch.float64)
    q = (x.clamp(0.0, 1.0 - 1e-12) * 4294967296.0).to(torch.int64)
    perm = torch.argsort(q, dim=0, stable=True)                 # [n, d]
    ranks = torch.empty_like(perm)
    ar = torch.arange(perm.shape[0], device=device).unsqueeze(1).expand_as(perm)
    ranks.scatter_(0, perm, ar)
    return ranks.T.contiguous()                                  # [d, n]


class Stage:
    def __init__(self, device):
        self.device = device
        self.acc = {}

    def __call__(self, name):
        torch.cuda.synchronize(self.device)
        self._t = time.perf_counter()
        return name

    def done(self, name):
        torch.cuda.synchronize(self.device)
        dt = time.perf_counter() - self._t
        self.acc[name] = self.acc.get(name, 0.0) + dt
        return dt

    def report(self):
        total = sum(self.acc.values())
        print(f"\n{'stage':<34}{'ms':>10}{'share':>9}")
        for k, v in self.acc.items():
            print(f"{k:<34}{v * 1e3:>10.1f}{100 * v / total:>8.1f}%")
        print(f"{'total':<34}{total * 1e3:>10.1f}")


# ------------------------------------------------------------------ data pass
class StatTables:
    """Per-rank tables shared by every column at a level."""

    def __init__(self, n, model, device, dtype):
        u_of = (np.arange(n) + 1.0) / (n + 1.0)
        z_of = np.clip(norm_quantile_np(u_of), -ZCLIP, ZCLIP)
        self.u_of = torch.as_tensor(u_of, device=device, dtype=torch.float64)
        self.G = torch.as_tensor(hermite_np(z_of).T.copy(), device=device, dtype=dtype)  # [NH, n]
        cu0 = np.clip(u_of, model.ulo, model.uhi)
        cu1 = np.clip(1.0 - u_of, model.ulo, model.uhi)
        lu0, lu1 = np.log(cu0), np.log(cu1)
        t = np.stack([cu0, cu1, lu0, lu1, np.log(-lu0), np.log(-lu1)])   # [6, n]
        self.T = torch.as_tensor(t, device=device, dtype=dtype)


def hermite_stats(cols, pairs, G, ij, ik, n):
    """mhat[:, :P0] for candidate pairs, as one GEMM over rank-gathered blocks.

    cols: [nc, n] int64 rank columns; pairs: [P, 2] int64 indices into cols.
    """
    nc = cols.shape[0]
    Pg = G[:, cols]                                     # [NH, nc, n]
    Pg = Pg.permute(1, 0, 2).reshape(nc * NH, n)        # [nc*NH, n]
    gram = (Pg @ Pg.T).to(torch.float64)                 # [nc*NH, nc*NH]
    dev = gram.device
    ij = torch.as_tensor(ij, device=dev)
    ik = torch.as_tensor(ik, device=dev)
    flat = (pairs[:, 0].unsqueeze(1) * NH + ij.unsqueeze(0)) * (nc * NH) + \
           (pairs[:, 1].unsqueeze(1) * NH + ik.unsqueeze(0))
    return gram.reshape(-1)[flat] / n                    # [P, P0]


def _atom_chunk(TV, ia, ib, log3):
    """All 8 atom sums for one chunk of candidate pairs. Compiled: the eager version spends
    15x longer materialising [6, C, n] gathers and per-atom temporaries."""
    Ta, Tb = TV[:, ia], TV[:, ib]
    ca0, ca1, la0, la1, lla0, lla1 = (Ta[i] for i in range(6))
    cb0, cb1, lb0, lb1, llb0, llb1 = (Tb[i] for i in range(6))
    acc = torch.zeros(ia.shape[0], NATOM, dtype=torch.float64, device=TV.device)
    for a8 in range(NATOM):
        rr, rc = REFL[a8 % 4]
        lu_ = la1 if rr else la0
        lv_ = lb1 if rc else lb0
        if a8 < 4:
            cu_ = ca1 if rr else ca0
            cv_ = cb1 if rc else cb0
            arg = 1.0 / (cu_ * cu_) + 1.0 / (cv_ * cv_) - 1.0
            term = log3 - 3.0 * (lu_ + lv_) - 2.5 * torch.log(arg)
        else:
            lx_ = lla1 if rr else lla0
            ly_ = llb1 if rc else llb0
            x, y = -lu_, -lv_
            a2 = x * x + y * y
            aa = torch.sqrt(a2)
            term = (-aa - lu_ - lv_ - 1.5 * torch.log(a2) + lx_ + ly_
                    + torch.log(aa + 1.0))
        acc[:, a8] = term.sum(dim=1, dtype=torch.float64)
    return acc


_atom_chunk_compiled = torch.compile(_atom_chunk, dynamic=False)


def atom_stats(cols, pairs, T, model, n, chunk, dtype, device, compiled=True):
    """mhat[:, P0:] for candidate pairs: 12 joint logs per observation, fp64 accumulation."""
    P = pairs.shape[0]
    out = torch.zeros(P, NATOM, dtype=torch.float64, device=device)
    TV = T[:, cols]                                      # [6, nc, n]
    log3 = math.log(3.0)
    fn = _atom_chunk_compiled if compiled else _atom_chunk
    for lo in range(0, P, chunk):
        hi = min(lo + chunk, P)
        out[lo:hi] = fn(TV, pairs[lo:hi, 0], pairs[lo:hi, 1], log3)
    amu = torch.as_tensor(model.amu, device=device, dtype=torch.float64)
    asd = torch.as_tensor(model.asd, device=device, dtype=torch.float64)
    return (out / n - amu) / asd


# ------------------------------------------------------------------ batched Newton
class Newton:
    def __init__(self, model, device, opts, n):
        self.dev = device
        self.Phi = torch.as_tensor(model.Phi, device=device, dtype=torch.float64)       # [NG, PF]
        self.Phi32 = torch.as_tensor(model.Phi, device=device, dtype=torch.float32)     # grid GEMM
        self.W = torch.as_tensor(model.W, device=device, dtype=torch.float64)           # [NG]
        self.W32 = torch.as_tensor(model.W, device=device, dtype=torch.float32)
        self.Psi = torch.as_tensor(
            (model.Phi[:, :, None] * model.Phi[:, None, :]).reshape(NG, PF * PF),
            device=device, dtype=torch.float32)                                         # [NG, PF*PF]
        ridge = np.full(PF, RIDGE)
        if opts["penalty"] > 0.0:
            scale = opts["penalty"] / n
            deg = model.ij + model.ik
            ridge[:P0] += scale * deg.astype(np.float64) ** opts["penalty_power"]
            ridge[P0:] += scale * opts["atom_weight"]
        self.ridge = torch.as_tensor(ridge, device=device, dtype=torch.float64)
        self.opts = opts
        self.n = n

    def objective(self, th, mhat, fast=False):
        """A(theta) - theta.mhat + ridge|theta|^2.

        fast=True evaluates the grid in fp32 (line-search trials only): the fp32 grid puts a
        noise floor of about 1e-6 on the gradient, which is exactly grad_tol, so the gradient
        and the accepted iterate must come from the fp64 path.
        """
        if fast:
            s = th.to(torch.float32) @ self.Phi32.T           # [P, NG] fp32
            mx = s.max(dim=1, keepdim=True).values
            e = torch.exp(s - mx) * self.W32
            Z = e.sum(dim=1, dtype=torch.float64)
            A = torch.log(Z) + mx.squeeze(1).to(torch.float64)
            e = e / Z.to(torch.float32).unsqueeze(1)
            f = A - (th * mhat).sum(dim=1) + (self.ridge * th * th).sum(dim=1)
            return f, A, e
        s = th @ self.Phi.T                                   # [P, NG] fp64
        mx = s.max(dim=1, keepdim=True).values
        e = torch.exp(s - mx) * self.W
        Z = e.sum(dim=1)
        A = torch.log(Z) + mx.squeeze(1)
        e = e / Z.unsqueeze(1)
        f = A - (th * mhat).sum(dim=1) + (self.ridge * th * th).sum(dim=1)
        return f, A, e

    def hessian(self, e, mu):
        gram = (e.to(torch.float32) @ self.Psi).to(torch.float64).reshape(-1, PF, PF)
        H = gram - mu.unsqueeze(2) * mu.unsqueeze(1)
        H = H + torch.diag(2.0 * self.ridge + 1e-10)
        return H

    def fit(self, mhat, n_halve=8, verbose=False, fast_ls=False):
        self.fast_ls = fast_ls
        P = mhat.shape[0]
        dev = self.dev
        theta = torch.zeros(P, PF, dtype=torch.float64, device=dev)
        f0, A, e = self.objective(theta, mhat)
        active = torch.ones(P, dtype=torch.bool, device=dev)
        failed = torch.zeros(P, dtype=torch.bool, device=dev)
        iters = torch.zeros(P, dtype=torch.int32, device=dev)
        for it in range(self.opts["max_iter"]):
            mu = e.to(torch.float64) @ self.Phi                    # [P, PF]
            grad = mu - mhat + 2.0 * self.ridge * theta
            gmax = grad.abs().max(dim=1).values
            active &= ~(gmax < self.opts["grad_tol"])
            if not bool(active.any()):
                break
            H = self.hessian(e, mu)
            L, info = torch.linalg.cholesky_ex(H)
            ok = (info == 0) & active
            step = torch.where(ok.unsqueeze(1),
                               torch.cholesky_solve(grad.unsqueeze(2), L).squeeze(2),
                               torch.zeros_like(grad))
            failed |= active & (info != 0)
            active &= ok
            # masked backtracking: frozen slots keep their tls, the rest halve
            tls = torch.ones(P, dtype=torch.float64, device=dev)
            improved = ~active                                    # inactive slots count as done
            for _ in range(n_halve):
                th_new = theta - tls.unsqueeze(1) * step
                f1, A1, e1 = self.objective(th_new, mhat, fast=self.fast_ls)
                take = (f1 <= f0) & ~improved
                theta = torch.where(take.unsqueeze(1), th_new, theta)
                f0 = torch.where(take, f1, f0)
                A = torch.where(take, A1, A)
                e = torch.where(take.unsqueeze(1), e1, e)
                improved |= take
                tls = torch.where(improved, tls, tls * 0.5)
                if bool(improved.all()):
                    break
            # re-evaluate exactly at the accepted iterate: the gradient must be fp64
            if self.fast_ls:
                f0, A, e = self.objective(theta, mhat)
            iters += active.to(torch.int32)
            if verbose:
                print(f"    newton it {it}: active={int(active.sum())} "
                      f"failed={int(failed.sum())}")
        mu = e.to(torch.float64) @ self.Phi
        ll = (theta * mhat).sum(dim=1) - A
        H = self.hessian(e, mu)
        L, info = torch.linalg.cholesky_ex(H)
        Minv = torch.cholesky_inverse(L)
        edf = (1.0 - 2.0 * self.ridge * Minv.diagonal(dim1=1, dim2=2)).sum(dim=1)
        edf = torch.where(info == 0, edf, torch.full_like(edf, float(PF)))
        return theta, A, ll, edf, iters, failed


# ------------------------------------------------------------------ h-functions
def h_tables(theta, A, model, device):
    """Density and the two conditional-CDF tables on the MH x MH grid, batched over edges."""
    E = theta.shape[0]
    Th = torch.zeros(E, NH, NH, dtype=torch.float64, device=device)
    ij = torch.as_tensor(model.ij, device=device)
    ik = torch.as_tensor(model.ik, device=device)
    Th[:, ij, ik] = theta[:, :P0]
    gHg = torch.as_tensor(model.gHg, device=device, dtype=torch.float64)          # [MH, NH]
    gAtom = torch.as_tensor(model.gAtom.reshape(MH * MH, NATOM), device=device,
                            dtype=torch.float64)
    T1 = gHg.unsqueeze(0) @ Th                                                    # [E, MH, NH]
    dens = T1 @ gHg.T.unsqueeze(0)                                                # [E, MH, MH]
    dens = dens + (theta[:, P0:] @ gAtom.T).reshape(E, MH, MH) - A.reshape(E, 1, 1)
    dens = torch.exp(dens)
    hu_given_v = dens.cumsum(dim=1).transpose(1, 2)      # [E, b, a] cumulative in u
    hu_given_v = hu_given_v / hu_given_v[:, :, -1:].clamp_min(1e-300)
    hv_given_u = dens.cumsum(dim=2)                      # [E, a, b] cumulative in v
    hv_given_u = hv_given_u / hv_given_u[:, :, -1:].clamp_min(1e-300)
    return hu_given_v, hv_given_u


def table_eval(H, run, cond, eidx):
    """atomvine::table_eval, batched. H: [E, MH, MH] indexed [cond, run]."""
    dev = H.device
    ap = run.clamp(0.0, 1.0) * MH
    k = ap.long().clamp(max=MH - 1)
    fr = ap - k
    bp = cond * MH - 0.5
    b0 = torch.floor(bp)
    fb = bp - b0
    bl = b0.long().clamp(0, MH - 1)
    bh = (b0 + 1).long().clamp(0, MH - 1)

    def col(b):
        hi = H[eidx, b, k]
        lo = torch.where(k == 0, torch.zeros_like(hi), H[eidx, b, (k - 1).clamp_min(0)])
        return (1.0 - fr) * lo + fr * hi

    out = (1.0 - fb) * col(bl) + fb * col(bh)
    return out.clamp(1e-10, 1.0 - 1e-10)


# ------------------------------------------------------------------ host selection
def mst_kruskal(ll, node_pairs, m):
    """Maximum spanning tree on fitted log-likelihood, atomvine's tie-break.

    node_pairs: [P, 2] node ids per candidate (column indices are not node ids).
    """
    order = np.argsort(-ll, kind="stable")
    comp = list(range(m))

    def find(x):
        while comp[x] != x:
            x = comp[x] = comp[comp[x]]
        return x

    chosen = []
    for oi in order:
        ra, rb = find(int(node_pairs[oi, 0])), find(int(node_pairs[oi, 1]))
        if ra != rb:
            comp[ra] = rb
            chosen.append(int(oi))
        if len(chosen) == m - 1:
            break
    if len(chosen) != m - 1:
        raise RuntimeError("could not span the tree")
    return sorted(chosen)


def enumerate_candidates(nodes):
    """Proximity condition: two nodes are candidates iff they share exactly one end."""
    m = len(nodes)
    cands = []
    for a in range(m):
        for b in range(a + 1, m):
            ea, eb = nodes[a]["ends"], nodes[b]["ends"]
            s, cnt = -1, 0
            for x in ea:
                for y in eb:
                    if x == y:
                        s, cnt = x, cnt + 1
            if cnt == 1:
                cands.append((a, b, s))
    return cands


# ------------------------------------------------------------------ main
def _selftest():
    """Guards the hand-ported constants against transcription errors."""
    from scipy.special import eval_hermitenorm
    from scipy.stats import norm

    z = np.linspace(-ZCLIP, ZCLIP, 4001)
    assert np.abs(norm_quantile_np(norm_cdf_np(z)) - z).max() < 1e-12, "norm_quantile mismatch"
    assert np.abs(norm_quantile_np(norm.cdf(z)) - z).max() < 1e-12, "norm_quantile vs scipy"
    zt = np.linspace(-6.0, 6.0, 4001)
    assert np.abs(norm_quantile_np(norm.cdf(zt)) - zt).max() < 1e-7, "norm_quantile tail"
    h = hermite_np(np.array([2.0]))[0]
    for k in range(NH):
        want = eval_hermitenorm(k, 2.0) / math.sqrt(math.factorial(k))
        assert abs(h[k] - want) < 1e-12, f"He_{k} mismatch"
    m = Model()
    assert abs(m.W.sum() - 1.0) < 1e-6, "quadrature weights do not integrate to 1"
    assert len(m.ij) == P0 and m.Phi.shape == (NG, PF)
    print("selftest ok: norm_quantile, Hermite recurrence, quadrature weights")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--d", type=int, default=100)
    ap.add_argument("--n", type=int, default=100_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rho", type=float, default=0.5)
    ap.add_argument("--chunk-pairs", type=int, default=128)
    ap.add_argument("--stat-dtype", default="fp32", choices=["fp32", "fp64"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--skip-cpu", action="store_true")
    ap.add_argument("--no-compile", action="store_true", help="eager atom pass")
    ap.add_argument("--fast-ls", action="store_true",
                    help="fp32 line-search objective (stalls: see notes)")
    args = ap.parse_args()
    _selftest()

    dev = torch.device("cuda")
    print(f"device: {torch.cuda.get_device_name(0)}  torch {torch.__version__} "
          f"cuda {torch.version.cuda}")

    rng = np.random.default_rng(args.seed)
    z = rng.standard_normal((args.n, args.d))
    x = np.empty_like(z)
    x[:, 0] = z[:, 0]
    for j in range(1, args.d):
        x[:, j] = args.rho * x[:, j - 1] + math.sqrt(1 - args.rho ** 2) * z[:, j]
    u = norm_cdf_np(x)
    n, d = args.n, args.d

    t0 = time.perf_counter()
    model = Model()
    print(f"model constants built in {time.perf_counter() - t0:.2f}s")

    sdt = torch.float32 if args.stat_dtype == "fp32" else torch.float64
    st = Stage(dev)
    opts = dict(max_iter=50, grad_tol=1e-6, penalty=3.0, penalty_power=3.0, atom_weight=1.0)
    newton = Newton(model, dev, opts, n)

    # ---------------- level 0
    st("rank columns")
    cols0 = rank_columns(u, dev)                                  # [d, n]
    st.done("rank columns")

    st("level tables")
    tabs = StatTables(n, model, dev, sdt)
    st.done("level tables")

    pairs0 = torch.as_tensor(
        np.array([(a, b) for a in range(d) for b in range(a + 1, d)]), device=dev)
    print(f"\nlevel 0: {pairs0.shape[0]} candidates")

    st("hermite stats")
    mh0 = hermite_stats(cols0, pairs0, tabs.G, model.ij, model.ik, n)
    st.done("hermite stats")

    st("atom kernel compile")
    atom_stats(cols0, pairs0[:args.chunk_pairs], tabs.T, model, n, args.chunk_pairs, sdt, dev,
               compiled=not args.no_compile)
    st.done("atom kernel compile")

    st("atom stats")
    ma0 = atom_stats(cols0, pairs0, tabs.T, model, n, args.chunk_pairs, sdt, dev, compiled=not args.no_compile)
    st.done("atom stats")

    mhat0 = torch.cat([mh0, ma0], dim=1)
    st("newton")
    th0, A0, ll0, edf0, it0, fail0 = newton.fit(mhat0, fast_ls=args.fast_ls)
    st.done("newton")

    st("host sync + mst")
    ll0_np = ll0.cpu().numpy()
    pairs0_np = pairs0.cpu().numpy()
    chosen0 = mst_kruskal(ll0_np, pairs0_np, d)
    st.done("host sync + mst")
    print(f"  chosen {len(chosen0)} edges, newton iters {int(it0.sum())} "
          f"(max {int(it0.max())}), cholesky failures {int(fail0.sum())}")

    # ---------------- level 1
    nodes1 = []
    for e, ci in enumerate(chosen0):
        a, b = int(pairs0_np[ci, 0]), int(pairs0_np[ci, 1])
        nodes1.append({"ends": (a, b), "vars": {a, b}})
    cands1 = enumerate_candidates(nodes1)
    print(f"level 1: {len(cands1)} candidates")

    st("h tables")
    hu, hv = h_tables(th0[chosen0], A0[chosen0], model, dev)
    st.done("h tables")

    st("h interp")
    eidx = torch.arange(len(chosen0), device=dev).unsqueeze(1).expand(-1, n)
    ca = torch.as_tensor([pairs0_np[c, 0] for c in chosen0], device=dev)
    cb = torch.as_tensor([pairs0_np[c, 1] for c in chosen0], device=dev)
    ua = tabs.u_of[cols0[ca]]                                    # [E, n]
    ub = tabs.u_of[cols0[cb]]
    h2 = table_eval(hv, ub, ua, eidx)     # hfunc1(u, v) = h(v | u)  -> rk1
    h1 = table_eval(hu, ua, ub, eidx)     # hfunc2(u, v) = h(u | v)  -> rk2
    st.done("h interp")

    st("re-rank")
    cols1 = rank_columns(torch.stack([h2, h1], dim=1).reshape(-1, n).T.contiguous(), dev)
    cols1 = cols1.reshape(len(chosen0), 2, n).reshape(-1, n)      # [2m, n], rk1 then rk2
    st.done("re-rank")

    def colidx(node, side):
        return 2 * node + (0 if side == 1 else 1)

    pairs1_np = np.array([(colidx(a, 1 if s == nodes1[a]["ends"][0] else 2),
                           colidx(b, 1 if s == nodes1[b]["ends"][0] else 2))
                          for a, b, s in cands1])
    pairs1 = torch.as_tensor(pairs1_np, device=dev)

    st("hermite stats")
    mh1 = hermite_stats(cols1, pairs1, tabs.G, model.ij, model.ik, n)
    st.done("hermite stats")

    st("atom stats")
    ma1 = atom_stats(cols1, pairs1, tabs.T, model, n, args.chunk_pairs, sdt, dev, compiled=not args.no_compile)
    st.done("atom stats")

    st("newton")
    th1, A1, ll1, edf1, it1, fail1 = newton.fit(torch.cat([mh1, ma1], dim=1), fast_ls=args.fast_ls)
    st.done("newton")

    node_pairs1 = np.array([(a, b) for a, b, _ in cands1])
    st("host sync + mst")
    chosen1 = mst_kruskal(ll1.cpu().numpy(), node_pairs1, len(nodes1))
    st.done("host sync + mst")
    print(f"  chosen {len(chosen1)} edges, newton iters {int(it1.sum())} "
          f"(max {int(it1.max())}), cholesky failures {int(fail1.sum())}")

    st.report()

    if args.skip_cpu:
        return

    # ---------------- CPU baseline
    import atomvine as av

    print("\n--- CPU baseline (atomvine C++) ---")
    ctl = av.FitControlsVinecop(trunc_lvl=2, num_threads=args.threads)
    t0 = time.perf_counter()
    vine = av.Vinecop.from_data(u, controls=ctl)
    t_cpu = time.perf_counter() - t0
    print(f"  from_data(trunc_lvl=2) in {t_cpu:.2f}s  fit_stats={vine.fit_stats}")

    cpu0 = {tuple(sorted(e["conditioned"])): e["core"].pair_copula for e in vine._edges[0]}
    gpu0 = {tuple(sorted((int(pairs0_np[c, 0]), int(pairs0_np[c, 1])))): c for c in chosen0}
    print(f"  tree 0: cpu {len(cpu0)} edges, gpu {len(gpu0)} edges, "
          f"identical set: {set(cpu0) == set(gpu0)}")

    cpu1 = {tuple(sorted(e["conditioned"])): e["core"].pair_copula for e in vine._edges[1]}
    print(f"  tree 1: cpu {len(cpu1)} edges")

    def node_key(na, nb):
        A, B = nodes1[na]["vars"], nodes1[nb]["vars"]
        va, vb = next(iter(A - B)), next(iter(B - A))
        return (tuple(sorted((va, vb))), tuple(sorted(A & B)))

    cpu1k = {(tuple(sorted(e["conditioned"])), tuple(e["conditioning"])): e["core"].pair_copula
             for e in vine._edges[1]}
    gpu1k = {node_key(int(node_pairs1[c, 0]), int(node_pairs1[c, 1])): c for c in chosen1}
    print(f"  tree 1: gpu {len(gpu1k)} edges, identical set: {set(cpu1k) == set(gpu1k)}")
    rows1 = []
    for key, ci in gpu1k.items():
        pc = cpu1k.get(key)
        if pc is None or pc.is_independence:
            continue
        rows1.append(cmp_edge("t1", pc, ci, th1, A1, ll1, edf1, it1))
    if rows1:
        r1 = np.array([x[:4] for x in rows1])
        print(f"  tree 1 fitted edges compared: {len(rows1)}")
        print(f"    max |dtheta|   {r1[:, 0].max():.3e}   median {np.median(r1[:, 0]):.3e}")
        print(f"    max |dA|       {r1[:, 1].max():.3e}")
        print(f"    max |dll|      {r1[:, 2].max():.3e}")
        print(f"    max |dedf|     {r1[:, 3].max():.3e}")

    # per-edge agreement on tree 0
    def cmp_edge(tag, pc, ci, th, A, ll, edf, it):
        gth = th[ci].cpu().numpy()
        cth = np.asarray(pc.parameters)
        dth = np.abs(gth - cth).max()
        dA = abs(float(A[ci]) - float(pc.log_normalizer))
        dll = abs(float(ll[ci]) - float(pc.mean_loglik))
        dedf = abs(float(edf[ci]) - float(pc.edf))
        return dth, dA, dll, dedf, int(it[ci]), int(pc.iterations)

    rows = []
    for key, ci in gpu0.items():
        if key not in cpu0:
            continue
        pc = cpu0[key]
        if pc.is_independence:
            continue
        rows.append(cmp_edge("t0", pc, ci, th0, A0, ll0, edf0, it0))
    if rows:
        r = np.array([x[:4] for x in rows])
        print(f"  tree 0 fitted edges compared: {len(rows)}")
        print(f"    max |dtheta|   {r[:, 0].max():.3e}   median {np.median(r[:, 0]):.3e}")
        print(f"    max |dA|       {r[:, 1].max():.3e}")
        print(f"    max |dll|      {r[:, 2].max():.3e}")
        print(f"    max |dedf|     {r[:, 3].max():.3e}")
        its = np.array([x[4] for x in rows])
        cits = np.array([x[5] for x in rows])
        print(f"    newton iters gpu {its.tolist()[:12]} ... cpu {cits.tolist()[:12]} ...")
        print(f"    iters identical: {bool((its == cits).all())}")


if __name__ == "__main__":
    main()
