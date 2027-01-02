"""Torch kernels for batched ATOMS8 tree selection.

Only :func:`atomvine.gpu.select` imports this module, so ``import atomvine.gpu``
still works on machines without PyTorch.
"""

from __future__ import annotations

import functools
import math
import time
import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

try:  # pragma: no cover - depends on the installation
    import torch
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "atomvine.gpu requires PyTorch. Install it with: pip install 'atomvine[gpu]'"
    ) from exc

from ._model import MH, NATOM, NH, P0, PF, REFL, RIDGE, ZCLIP, hermite, norm_quantile
from ._types import PairFitOptions


def resolve_device(device: str | torch.device | None) -> torch.device:
    """Resolve ``device``; ``None`` picks CUDA when available, else CPU."""
    if device is None:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = torch.device(device)
    if resolved.type not in {"cpu", "cuda"}:
        raise ValueError("atomvine.gpu supports only CPU and CUDA devices")
    if resolved.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")
    return resolved


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _tensor(
    array: np.ndarray | torch.Tensor, device: torch.device, dtype: torch.dtype
) -> torch.Tensor:
    """Copy a (possibly read-only) array into a Torch tensor on ``device``."""
    if isinstance(array, torch.Tensor):
        return array.to(device=device, dtype=dtype)
    return torch.as_tensor(np.array(array, copy=True), device=device, dtype=dtype)


class Stopwatch:
    """Small stage timer that is safe on both CUDA and CPU devices."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self._acc: dict[str, float] = {}
        self._t0 = 0.0

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        synchronize(self.device)
        start = time.perf_counter()
        try:
            yield
        finally:
            synchronize(self.device)
            self._acc[name] = self._acc.get(name, 0.0) + time.perf_counter() - start

    def as_dict(self) -> dict[str, float]:
        out = dict(self._acc)
        out["total"] = sum(self._acc.values())
        return out


def rank_columns(u: np.ndarray | torch.Tensor, device: torch.device) -> torch.Tensor:
    """Rank columns the way ``atomvine::radix_rank`` does.

    Values are quantised to a 32-bit key and ties are broken by observation
    index; returns an ``int64`` tensor of shape ``[d, n]``.
    """
    x = _tensor(u, device, torch.float64)
    q = (x.clamp(0.0, 1.0 - 1e-12) * 4294967296.0).to(torch.int64)
    perm = torch.argsort(q, dim=0, stable=True)
    ranks = torch.empty_like(perm)
    ar = torch.arange(perm.shape[0], device=device).unsqueeze(1).expand_as(perm)
    ranks.scatter_(0, perm, ar)
    return ranks.T.contiguous()


class StatTables:
    """Per-rank tables shared by every candidate at a level."""

    def __init__(self, n: int, model, device: torch.device, dtype: torch.dtype) -> None:
        u_of = (np.arange(n) + 1.0) / (n + 1.0)
        z_of = np.clip(norm_quantile(u_of), -ZCLIP, ZCLIP)
        self.u_of = torch.as_tensor(u_of, device=device, dtype=torch.float64)
        self.G = torch.as_tensor(hermite(z_of).T.copy(), device=device, dtype=dtype)
        cu0 = np.clip(u_of, model.ulo, model.uhi)
        cu1 = np.clip(1.0 - u_of, model.ulo, model.uhi)
        lu0, lu1 = np.log(cu0), np.log(cu1)
        t = np.stack([cu0, cu1, lu0, lu1, np.log(-lu0), np.log(-lu1)])
        self.T = torch.as_tensor(t, device=device, dtype=dtype)


def hermite_stats(
    cols: torch.Tensor,
    pairs: torch.Tensor,
    g: torch.Tensor,
    ij: np.ndarray,
    ik: np.ndarray,
    n: int,
) -> torch.Tensor:
    """``mhat[:, :P0]`` for candidate pairs, as one GEMM over rank-gathered blocks."""
    nc = cols.shape[0]
    pg = g[:, cols]
    pg = pg.permute(1, 0, 2).reshape(nc * NH, n)
    gram = (pg @ pg.T).to(torch.float64)
    dev = gram.device
    ij_t = _tensor(ij, dev, torch.int64)
    ik_t = _tensor(ik, dev, torch.int64)
    flat = (pairs[:, 0].unsqueeze(1) * NH + ij_t.unsqueeze(0)) * (nc * NH) + (
        pairs[:, 1].unsqueeze(1) * NH + ik_t.unsqueeze(0)
    )
    return gram.reshape(-1)[flat] / n


def _atom_chunk_impl(
    tv: torch.Tensor, ia: torch.Tensor, ib: torch.Tensor, log3: float
) -> torch.Tensor:
    """All eight atom sums for one chunk of candidate pairs."""
    ta, tb = tv[:, ia], tv[:, ib]
    ca0, ca1, la0, la1, lla0, lla1 = (ta[i] for i in range(6))
    cb0, cb1, lb0, lb1, llb0, llb1 = (tb[i] for i in range(6))
    acc = torch.zeros(ia.shape[0], NATOM, dtype=torch.float64, device=tv.device)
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
            term = -aa - lu_ - lv_ - 1.5 * torch.log(a2) + lx_ + ly_ + torch.log(aa + 1.0)
        acc[:, a8] = term.sum(dim=1, dtype=torch.float64)
    return acc


_COMPILE_FAILED = False


@functools.lru_cache(maxsize=1)
def _compiled_atom_chunk():
    if not hasattr(torch, "compile"):
        return _atom_chunk_impl
    try:
        return torch.compile(_atom_chunk_impl, dynamic=False)
    except Exception as exc:  # pragma: no cover - backend/version dependent
        warnings.warn(
            f"torch.compile unavailable; using the eager atom kernel ({exc})",
            RuntimeWarning,
            stacklevel=2,
        )
        return _atom_chunk_impl


def atom_stats(
    cols: torch.Tensor,
    pairs: torch.Tensor,
    tables: StatTables,
    model,
    n: int,
    chunk: int,
    device: torch.device,
    *,
    compile: bool = True,
) -> torch.Tensor:
    """``mhat[:, P0:]`` for candidate pairs: 12 joint logs per observation.

    Chunks are padded to a fixed size so ``torch.compile`` recompiles once, not
    once per distinct tail length.
    """
    global _COMPILE_FAILED
    p = pairs.shape[0]
    out = torch.zeros(p, NATOM, dtype=torch.float64, device=device)
    if p == 0:
        return out
    tv = tables.T[:, cols]
    log3 = math.log(3.0)
    fn = _compiled_atom_chunk() if compile and not _COMPILE_FAILED else _atom_chunk_impl
    pairs_a = pairs[:, 0].contiguous()
    pairs_b = pairs[:, 1].contiguous()
    for lo in range(0, p, chunk):
        hi = min(lo + chunk, p)
        ia = pairs_a[lo:hi]
        ib = pairs_b[lo:hi]
        pad = chunk - (hi - lo)
        if pad:
            ia = torch.cat((ia, ia.new_zeros(pad)))
            ib = torch.cat((ib, ib.new_zeros(pad)))
        try:
            vals = fn(tv, ia, ib, log3)
        except Exception as exc:  # pragma: no cover - backend/version dependent
            if fn is _atom_chunk_impl:
                raise
            warnings.warn(
                f"torch.compile failed at run time; using the eager atom kernel ({exc})",
                RuntimeWarning,
                stacklevel=2,
            )
            _COMPILE_FAILED = True
            fn = _atom_chunk_impl
            vals = fn(tv, ia, ib, log3)
        out[lo:hi] = vals[: hi - lo]
    amu = _tensor(model.amu, device, torch.float64)
    asd = _tensor(model.asd, device, torch.float64)
    return (out / n - amu) / asd


@dataclass(frozen=True)
class NewtonResult:
    parameters: torch.Tensor
    log_normalizer: torch.Tensor
    mean_loglik: torch.Tensor
    edf: torch.Tensor
    iterations: torch.Tensor
    failed: torch.Tensor


class Newton:
    """Batched damped Newton for all candidate pairs at one level."""

    def __init__(
        self,
        model,
        device: torch.device,
        options: PairFitOptions,
        n: int,
    ) -> None:
        self.device = device
        self.options = options
        self.n = n
        self.Phi = _tensor(model.Phi, device, torch.float64)
        self.Phi32 = _tensor(model.Phi, device, torch.float32)
        self.W = _tensor(model.W, device, torch.float64)
        self.W32 = _tensor(model.W, device, torch.float32)
        self.Psi = _tensor(
            (model.Phi[:, :, None] * model.Phi[:, None, :]).reshape(model.Phi.shape[0], PF * PF),
            device,
            torch.float32,
        )
        ridge = np.full(PF, RIDGE)
        if options.penalty > 0.0:
            scale = options.penalty / n
            ridge[:P0] += scale * (model.ij + model.ik).astype(np.float64) ** options.penalty_power
            ridge[P0:] += scale * options.atom_weight
        self.ridge = torch.as_tensor(ridge, device=device, dtype=torch.float64)

    def objective(
        self, theta: torch.Tensor, mhat: torch.Tensor, *, fast: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if fast:
            s = theta.to(torch.float32) @ self.Phi32.T
            mx = s.max(dim=1, keepdim=True).values
            e = torch.exp(s - mx) * self.W32
            z = e.sum(dim=1, dtype=torch.float64)
            a = torch.log(z) + mx.squeeze(1).to(torch.float64)
            e = e / z.to(torch.float32).unsqueeze(1)
        else:
            s = theta @ self.Phi.T
            mx = s.max(dim=1, keepdim=True).values
            e = torch.exp(s - mx) * self.W
            z = e.sum(dim=1)
            a = torch.log(z) + mx.squeeze(1)
            e = e / z.unsqueeze(1)
        f = a - (theta * mhat).sum(dim=1) + (self.ridge * theta * theta).sum(dim=1)
        return f, a, e

    def hessian(self, e: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        gram = (e.to(torch.float32) @ self.Psi).to(torch.float64).reshape(-1, PF, PF)
        hess = gram - mu.unsqueeze(2) * mu.unsqueeze(1)
        return hess + torch.diag(2.0 * self.ridge + 1e-10)

    def fit(self, mhat: torch.Tensor, *, fast_ls: bool = False) -> NewtonResult:
        p = mhat.shape[0]
        dev = self.device
        opts = self.options
        with torch.no_grad():
            theta = torch.zeros(p, PF, dtype=torch.float64, device=dev)
            f0, a, e = self.objective(theta, mhat)
            active = torch.ones(p, dtype=torch.bool, device=dev)
            failed = torch.zeros(p, dtype=torch.bool, device=dev)
            iterations = torch.zeros(p, dtype=torch.int32, device=dev)

            for _ in range(opts.max_iter):
                mu = e.to(torch.float64) @ self.Phi
                grad = mu - mhat + 2.0 * self.ridge * theta
                gmax = grad.abs().max(dim=1).values
                active &= ~(gmax < opts.grad_tol)
                if not bool(active.any()):
                    break

                hess = self.hessian(e, mu)
                chol, info = torch.linalg.cholesky_ex(hess)
                ok = (info == 0) & active
                step = torch.where(
                    ok.unsqueeze(1),
                    torch.cholesky_solve(grad.unsqueeze(2), chol).squeeze(2),
                    torch.zeros_like(grad),
                )
                failed |= active & (info != 0)
                active &= ok

                tls = torch.ones(p, dtype=torch.float64, device=dev)
                improved = ~active
                for _ in range(8):
                    theta_new = theta - tls.unsqueeze(1) * step
                    f1, a1, e1 = self.objective(theta_new, mhat, fast=fast_ls)
                    take = (f1 <= f0) & ~improved
                    theta = torch.where(take.unsqueeze(1), theta_new, theta)
                    f0 = torch.where(take, f1, f0)
                    a = torch.where(take, a1, a)
                    e = torch.where(take.unsqueeze(1), e1, e)
                    improved |= take
                    tls = torch.where(improved, tls, tls * 0.5)
                    if bool(improved.all()):
                        break
                if fast_ls:
                    f0, a, e = self.objective(theta, mhat)
                iterations += active.to(torch.int32)

            mu = e.to(torch.float64) @ self.Phi
            mean_loglik = (theta * mhat).sum(dim=1) - a
            hess = self.hessian(e, mu)
            chol, info = torch.linalg.cholesky_ex(hess)
            try:
                minv = torch.cholesky_inverse(chol)
                edf = (1.0 - 2.0 * self.ridge * minv.diagonal(dim1=1, dim2=2)).sum(dim=1)
                edf = torch.where(info == 0, edf, torch.full_like(edf, float(PF)))
            except Exception:  # pragma: no cover - defensive
                edf = torch.full((p,), float(PF), dtype=torch.float64, device=dev)

        return NewtonResult(theta, a, mean_loglik, edf, iterations, failed)


def h_tables(
    theta: torch.Tensor, log_normalizer: torch.Tensor, model, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Density and the two conditional-CDF tables on the ``MH x MH`` grid."""
    e = theta.shape[0]
    th = torch.zeros(e, NH, NH, dtype=torch.float64, device=device)
    ij = _tensor(model.ij, device, torch.int64)
    ik = _tensor(model.ik, device, torch.int64)
    th[:, ij, ik] = theta[:, :P0]

    g_hg = _tensor(model.gHg, device, torch.float64)
    g_atom = _tensor(model.gAtom.reshape(MH * MH, NATOM), device, torch.float64)
    t1 = g_hg.unsqueeze(0) @ th
    dens = t1 @ g_hg.T.unsqueeze(0)
    dens = dens + (theta[:, P0:] @ g_atom.T).reshape(e, MH, MH) - log_normalizer.reshape(e, 1, 1)
    dens = torch.exp(dens)
    hu_given_v = dens.cumsum(dim=1).transpose(1, 2)
    hu_given_v = hu_given_v / hu_given_v[:, :, -1:].clamp_min(1e-300)
    hv_given_u = dens.cumsum(dim=2)
    hv_given_u = hv_given_u / hv_given_u[:, :, -1:].clamp_min(1e-300)
    return hu_given_v, hv_given_u


def table_eval(
    table: torch.Tensor, run: torch.Tensor, cond: torch.Tensor, edge_index: torch.Tensor
) -> torch.Tensor:
    """Evaluate a table indexed ``[edge, cond, run]`` at points, batched over edges."""
    ap = run.clamp(0.0, 1.0) * MH
    k = ap.long().clamp(max=MH - 1)
    fr = ap - k
    bp = cond * MH - 0.5
    b0 = torch.floor(bp)
    fb = bp - b0
    bl = b0.long().clamp(0, MH - 1)
    bh = (b0 + 1).long().clamp(0, MH - 1)

    def col(b: torch.Tensor) -> torch.Tensor:
        hi = table[edge_index, b, k]
        lo = torch.where(k == 0, torch.zeros_like(hi), table[edge_index, b, (k - 1).clamp_min(0)])
        return (1.0 - fr) * lo + fr * hi

    out = (1.0 - fb) * col(bl) + fb * col(bh)
    return out.clamp(1e-10, 1.0 - 1e-10)


__all__ = [
    "Newton",
    "NewtonResult",
    "StatTables",
    "Stopwatch",
    "atom_stats",
    "h_tables",
    "hermite_stats",
    "rank_columns",
    "resolve_device",
    "synchronize",
    "table_eval",
]
