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

from ._model import (
    MH,
    NATOM,
    NH,
    P0,
    PF,
    REFL,
    RIDGE,
    ZCLIP,
    default_model,
    hermite,
    norm_quantile,
)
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


@dataclass(frozen=True, eq=False)
class _ModelTensors:
    """Fixed model constants resident on one device, shared across selections."""

    ij: torch.Tensor
    ik: torch.Tensor
    ijik: torch.Tensor
    phi: torch.Tensor
    phi32: torch.Tensor
    w: torch.Tensor
    log_w: torch.Tensor
    w32: torch.Tensor
    psi: torch.Tensor
    amu: torch.Tensor
    asd: torch.Tensor
    g_hg: torch.Tensor
    g_atom: torch.Tensor


@functools.lru_cache(maxsize=4)
def _model_tensors(model, device: torch.device) -> _ModelTensors:
    """Copy the NumPy model once per device instead of once per candidate level."""
    m = model

    def copy(array: np.ndarray, dtype: torch.dtype) -> torch.Tensor:
        return torch.as_tensor(np.array(array, copy=True), device=device, dtype=dtype)

    psi = (m.Phi[:, :, None] * m.Phi[:, None, :]).reshape(m.Phi.shape[0], PF * PF)
    return _ModelTensors(
        ij=copy(m.ij, torch.int64),
        ik=copy(m.ik, torch.int64),
        ijik=copy((m.ij + m.ik).astype(np.float64), torch.float64),
        phi=copy(m.Phi, torch.float64),
        phi32=copy(m.Phi, torch.float32),
        w=copy(m.W, torch.float64),
        log_w=copy(np.log(m.W), torch.float64),
        w32=copy(m.W, torch.float32),
        psi=copy(psi, torch.float32),
        amu=copy(m.amu, torch.float64),
        asd=copy(m.asd, torch.float64),
        g_hg=copy(m.gHg, torch.float64),
        g_atom=copy(m.gAtom.reshape(MH * MH, NATOM), torch.float64),
    )


@functools.lru_cache(maxsize=4)
def _ridge(model, device: torch.device, options: PairFitOptions, n: int) -> torch.Tensor:
    """Penalty diagonal shared by every pair fit of one selection."""
    constants = _model_tensors(model, device)
    ridge = torch.full((PF,), float(RIDGE), dtype=torch.float64, device=device)
    if options.penalty > 0.0:
        scale = options.penalty / n
        ridge[:P0] += scale * constants.ijik.pow(options.penalty_power)
        ridge[P0:] += scale * options.atom_weight
    return ridge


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


@functools.lru_cache(maxsize=4)
def _stat_table_tensors(
    n: int, model, device: torch.device, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Rank-indexed tables depending only on ``n``, the model, device and dtype."""
    u_of = (np.arange(n) + 1.0) / (n + 1.0)
    z_of = np.clip(norm_quantile(u_of), -ZCLIP, ZCLIP)
    cu0 = np.clip(u_of, model.ulo, model.uhi)
    cu1 = np.clip(1.0 - u_of, model.ulo, model.uhi)
    lu0, lu1 = np.log(cu0), np.log(cu1)
    t = np.stack([cu0, cu1, lu0, lu1, np.log(-lu0), np.log(-lu1)])
    return (
        torch.as_tensor(u_of, device=device, dtype=torch.float64),
        torch.as_tensor(hermite(z_of).T.copy(), device=device, dtype=dtype),
        torch.as_tensor(t, device=device, dtype=dtype),
    )


class StatTables:
    """Per-rank tables shared by every candidate at a level.

    The tables depend only on ``n``, the device and the fixed ATOMS8 model, so
    repeated selections on the same machine reuse them instead of rebuilding
    and re-uploading them.
    """

    def __init__(self, n: int, model, device: torch.device, dtype: torch.dtype) -> None:
        self.u_of, self.G, self.T = _stat_table_tensors(n, model, device, dtype)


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
    constants = _model_tensors(default_model(), dev)
    ij_t, ik_t = constants.ij, constants.ik
    flat = (pairs[:, 0].unsqueeze(1) * NH + ij_t.unsqueeze(0)) * (nc * NH) + (
        pairs[:, 1].unsqueeze(1) * NH + ik_t.unsqueeze(0)
    )
    return gram.reshape(-1)[flat] / n


def _atom_chunk_impl(ta: torch.Tensor, tb: torch.Tensor, log3: float) -> torch.Tensor:
    """All eight atom sums for one chunk of candidate pairs.

    ``ta`` and ``tb`` hold the six rank-indexed transforms for the two sides of
    each pair, shaped ``[6, chunk, n]``.  Keeping the gathers outside this
    function keeps its input shape independent of the number of tree nodes,
    so ``torch.compile`` does not specialise on the tree level.
    """
    ca0, ca1, la0, la1, lla0, lla1 = (ta[i] for i in range(6))
    cb0, cb1, lb0, lb1, llb0, llb1 = (tb[i] for i in range(6))
    acc = torch.zeros(ta.shape[1], NATOM, dtype=torch.float64, device=ta.device)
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

    Eager chunks use their actual length; a padded zero pair used to be evaluated
    for every short higher tree, which at d = 20 roughly multiplied the atom work
    by seven.  With ``compile=True`` chunks are still padded to a fixed size so
    ``torch.compile`` recompiles once per selection rather than once per tail
    length.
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
        if compile:
            pad = chunk - (hi - lo)
            if pad:
                ia = torch.cat((ia, ia.new_zeros(pad)))
                ib = torch.cat((ib, ib.new_zeros(pad)))
        try:
            vals = fn(tv[:, ia], tv[:, ib], log3)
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
            vals = fn(tv[:, ia], tv[:, ib], log3)
        out[lo:hi] = vals[: hi - lo]
    constants = _model_tensors(model, device)
    return (out / n - constants.amu) / constants.asd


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
        constants = _model_tensors(model, device)
        self.Phi = constants.phi
        self.Phi32 = constants.phi32
        self.W = constants.w
        self.log_w = constants.log_w
        self.W32 = constants.w32
        self.Psi = constants.psi
        self.ridge = _ridge(model, device, options, n)
        self.ridge2 = 2.0 * self.ridge
        self.hess_diag = torch.diag(self.ridge2 + 1e-10)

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
            t = theta @ self.Phi.T + self.log_w
            a = torch.logsumexp(t, dim=1)
            e = torch.softmax(t, dim=1)
        f = a - (theta * (mhat - self.ridge * theta)).sum(dim=1)
        return f, a, e

    def hessian(self, e: torch.Tensor, mu: torch.Tensor) -> torch.Tensor:
        gram = (e.to(torch.float32) @ self.Psi).to(torch.float64).reshape(-1, PF, PF)
        return gram - mu.unsqueeze(2) * mu.unsqueeze(1) + self.hess_diag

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
                grad = mu - mhat
                grad.addcmul_(self.ridge2, theta)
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
                inactive = ~active

                # Full Newton step first; converged or failed rows have step 0,
                # so accepting all rows needs no per-row selects on the common path.
                theta_new = theta - step
                f1, a1, e1 = self.objective(theta_new, mhat, fast=fast_ls)
                accept = (f1 <= f0) | inactive
                if bool(accept.all()):
                    theta, f0, a, e = theta_new, f1, a1, e1
                else:
                    tls = torch.ones(p, dtype=torch.float64, device=dev)
                    improved = inactive.clone()
                    take = accept & ~improved
                    theta = torch.where(take.unsqueeze(1), theta_new, theta)
                    f0 = torch.where(take, f1, f0)
                    a = torch.where(take, a1, a)
                    e = torch.where(take.unsqueeze(1), e1, e)
                    improved |= take
                    tls = torch.where(improved, tls, tls * 0.5)
                    for _ in range(7):
                        if bool(improved.all()):
                            break
                        theta_new = theta - tls.unsqueeze(1) * step
                        f1, a1, e1 = self.objective(theta_new, mhat, fast=fast_ls)
                        take = (f1 <= f0) & ~improved
                        theta = torch.where(take.unsqueeze(1), theta_new, theta)
                        f0 = torch.where(take, f1, f0)
                        a = torch.where(take, a1, a)
                        e = torch.where(take.unsqueeze(1), e1, e)
                        improved |= take
                        tls = torch.where(improved, tls, tls * 0.5)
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
    constants = _model_tensors(model, device)
    th = torch.zeros(e, NH, NH, dtype=torch.float64, device=device)
    th[:, constants.ij, constants.ik] = theta[:, :P0]

    g_hg = constants.g_hg
    g_atom = constants.g_atom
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

    flat = table.reshape(-1)
    edge_base = edge_index * (MH * MH)

    def col(b: torch.Tensor) -> torch.Tensor:
        base = edge_base + b * MH
        hi = flat[base + k]
        lo = torch.where(k == 0, torch.zeros_like(hi), flat[base + (k - 1).clamp_min(0)])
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
