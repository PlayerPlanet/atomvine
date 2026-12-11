"""Differentiable ATOMS8 pair-copula log-density and h-functions in PyTorch.

Pair-level prototype for the future ``atomvine.torch`` backend.  It reuses the
NumPy model constants from :mod:`atomvine.gpu` (no CUDA required) and lets
autograd differentiate the exponential-family log-density with respect to the
uniform inputs, the 52 natural parameters, and a recomputed log-partition.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass

import numpy as np

try:
    import torch
except ImportError as exc:  # pragma: no cover - depends on the environment
    raise ImportError(
        "atomvine.torch requires PyTorch. Install it with: pip install 'atomvine[torch]'"
    ) from exc

from ..gpu._model import (
    DEG,
    NATOM,
    PF,
    REFL,
    ZCLIP,
    default_model,
)


@dataclass(frozen=True)
class _TorchModel:
    phi: torch.Tensor
    log_w: torch.Tensor
    ij: torch.Tensor
    ik: torch.Tensor
    amu: torch.Tensor
    asd: torch.Tensor
    ulo: float
    uhi: float

    @property
    def device(self) -> torch.device:
        return self.phi.device

    @property
    def dtype(self) -> torch.dtype:
        return self.phi.dtype


@functools.lru_cache(maxsize=4)
def _model(device: torch.device, dtype: torch.dtype) -> _TorchModel:
    m = default_model()
    phi = torch.as_tensor(np.array(m.Phi, copy=True), device=device, dtype=dtype)
    w = torch.as_tensor(np.array(m.W, copy=True), device=device, dtype=dtype)
    ij = torch.as_tensor(np.array(m.ij, copy=True), device=device, dtype=torch.long)
    ik = torch.as_tensor(np.array(m.ik, copy=True), device=device, dtype=torch.long)
    amu = torch.as_tensor(np.array(m.amu, copy=True), device=device, dtype=dtype)
    asd = torch.as_tensor(np.array(m.asd, copy=True), device=device, dtype=dtype)
    return _TorchModel(phi, torch.log(w), ij, ik, amu, asd, m.ulo, m.uhi)


def _as_tensor(x, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(device=device, dtype=dtype)
    return torch.as_tensor(np.asarray(x), device=device, dtype=dtype)


def _hermite(z: torch.Tensor) -> torch.Tensor:
    terms = [torch.ones_like(z), z]
    for k in range(1, DEG):
        terms.append((z * terms[k] - float(np.sqrt(k)) * terms[k - 1]) / float(np.sqrt(k + 1.0)))
    return torch.stack(terms, dim=-1)


def _atom_values(u: torch.Tensor, v: torch.Tensor, model: _TorchModel) -> torch.Tensor:
    uu = u.clamp(model.ulo, model.uhi)
    vv = v.clamp(model.ulo, model.uhi)
    out = []
    for a in range(NATOM):
        reflect_u, reflect_v = REFL[a % 4]
        cu = (1.0 - uu) if reflect_u else uu
        cv = (1.0 - vv) if reflect_v else vv
        if a < 4:
            arg = 1.0 / (cu * cu) + 1.0 / (cv * cv) - 1.0
            out.append(
                float(np.log(3.0))
                - 3.0 * (torch.log(cu) + torch.log(cv))
                - 2.5 * torch.log(arg.clamp_min(1e-300))
            )
        else:
            x = -torch.log(cu)
            y = -torch.log(cv)
            a2 = x * x + y * y
            aa = torch.sqrt(a2)
            out.append(
                -aa
                - torch.log(cu)
                - torch.log(cv)
                - 1.5 * torch.log(a2.clamp_min(1e-300))
                + torch.log(x.clamp_min(1e-300))
                + torch.log(y.clamp_min(1e-300))
                + torch.log((aa + 1.0).clamp_min(1e-300))
            )
    return torch.stack(out, dim=-1)


def _features(u: torch.Tensor, v: torch.Tensor, model: _TorchModel) -> torch.Tensor:
    u = u.clamp(1e-12, 1.0 - 1e-12)
    v = v.clamp(1e-12, 1.0 - 1e-12)
    zu = torch.special.ndtri(u).clamp(-ZCLIP, ZCLIP)
    zv = torch.special.ndtri(v).clamp(-ZCLIP, ZCLIP)
    hu = _hermite(zu)
    hv = _hermite(zv)
    hermite = hu[..., model.ij] * hv[..., model.ik]
    atoms = (_atom_values(u, v, model) - model.amu) / model.asd
    return torch.cat([hermite, atoms], dim=-1)


def log_partition(theta: torch.Tensor) -> torch.Tensor:
    """ATOMS8 log-partition ``log sum_q w_q exp(theta . phi_q)``.

    ``theta`` may have shape ``[52]`` or ``[P, 52]``; the result is a scalar or
    ``[P]``.  Differentiable with respect to ``theta``.
    """
    if theta.shape[-1] != PF:
        raise ValueError(f"theta must have last dimension {PF}, got {theta.shape}")
    model = _model(theta.device, theta.dtype)
    return torch.logsumexp(theta @ model.phi.T + model.log_w, dim=-1)


def logpdf(
    u: torch.Tensor,
    v: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None = None,
) -> torch.Tensor:
    """ATOMS8 pair-copula log-density.

    ``u`` and ``v`` are broadcastable; ``theta`` is ``[52]`` or ``[P, 52]``.
    If ``log_normalizer`` is omitted it is recomputed from ``theta``, which makes
    the result differentiable with respect to the parameters.
    """
    dtype = theta.dtype if isinstance(theta, torch.Tensor) else torch.float64
    device = theta.device if isinstance(theta, torch.Tensor) else torch.device("cpu")
    u = _as_tensor(u, dtype=dtype, device=device)
    v = _as_tensor(v, dtype=dtype, device=device)
    u, v = torch.broadcast_tensors(u, v)
    model = _model(device, dtype)
    phi = _features(u, v, model)

    if theta.ndim == 1:
        value = phi @ theta
        a = log_partition(theta) if log_normalizer is None else log_normalizer
        return value - a
    if theta.ndim == 2:
        value = torch.einsum("...f,pf->p...", phi, theta)
        if log_normalizer is None:
            a = log_partition(theta)
        else:
            a = _as_tensor(log_normalizer, dtype=dtype, device=device)
        return value - a.reshape(a.shape + (1,) * u.ndim)
    raise ValueError(f"theta must have shape [{PF}] or [P, {PF}], got {theta.shape}")


def _conditional_cdf(
    run: torch.Tensor,
    cond: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None,
    *,
    n_grid: int,
    integrate_second: bool,
) -> torch.Tensor:
    if theta.ndim != 1:
        raise ValueError("h-functions currently support a single parameter vector")
    dtype, device = theta.dtype, theta.device
    run = _as_tensor(run, dtype=dtype, device=device)
    cond = _as_tensor(cond, dtype=dtype, device=device)
    run, cond = torch.broadcast_tensors(run, cond)

    grid = torch.linspace(0.0, 1.0, n_grid + 1, dtype=dtype, device=device)
    s = grid.view(1, 1, -1).expand(run.shape[0], 1, -1)
    c = cond.reshape(-1, 1, 1).expand(-1, 1, n_grid + 1)
    # logpdf broadcasts [n,1,G] and returns [n,1,G]
    if integrate_second:
        lp = logpdf(c, s, theta, log_normalizer)
    else:
        lp = logpdf(s, c, theta, log_normalizer)
    dens = torch.exp(lp).reshape(run.shape[0], -1)
    cum = torch.cumulative_trapezoid(dens, x=grid, dim=-1)
    cdf = torch.cat([torch.zeros_like(cum[:, :1]), cum], dim=-1)
    total = cdf[:, -1].clamp_min(1e-300)
    cdf = cdf / total.unsqueeze(1)

    idx = torch.searchsorted(grid, run.clamp(0.0, 1.0)).clamp(1, n_grid)
    x1 = grid[idx]
    x0 = grid[idx - 1]
    y1 = cdf.gather(1, idx.unsqueeze(1)).squeeze(1)
    y0 = cdf.gather(1, (idx - 1).unsqueeze(1)).squeeze(1)
    frac = ((run.clamp(0.0, 1.0) - x0) / (x1 - x0).clamp_min(1e-300)).clamp(0.0, 1.0)
    return ((1.0 - frac) * y0 + frac * y1).clamp(1e-10, 1.0 - 1e-10)


def hfunc1(
    u: torch.Tensor,
    v: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None = None,
    *,
    n_grid: int = 256,
) -> torch.Tensor:
    """``h(v | u)``, differentiable, by fixed-grid quadrature."""
    return _conditional_cdf(v, u, theta, log_normalizer, n_grid=n_grid, integrate_second=True)


def hfunc2(
    u: torch.Tensor,
    v: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None = None,
    *,
    n_grid: int = 256,
) -> torch.Tensor:
    """``h(u | v)``, differentiable, by fixed-grid quadrature."""
    return _conditional_cdf(u, v, theta, log_normalizer, n_grid=n_grid, integrate_second=False)


class Bicop:
    """A differentiable ATOMS8 pair copula backed by a torch parameter tensor."""

    def __init__(
        self,
        parameters: torch.Tensor | np.ndarray,
        log_normalizer: torch.Tensor | float | None = None,
        *,
        recompute_normalizer: bool = False,
    ) -> None:
        if isinstance(parameters, torch.Tensor):
            self.parameters = parameters
        else:
            self.parameters = torch.as_tensor(np.asarray(parameters), dtype=torch.float64)
        if self.parameters.shape != (PF,):
            raise ValueError(f"parameters must have shape ({PF},)")
        self._log_normalizer = log_normalizer
        self.recompute_normalizer = recompute_normalizer

    @property
    def log_normalizer(self) -> torch.Tensor:
        if self._log_normalizer is None or self.recompute_normalizer:
            return log_partition(self.parameters)
        return _as_tensor(
            self._log_normalizer, dtype=self.parameters.dtype, device=self.parameters.device
        )

    def logpdf(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return logpdf(u, v, self.parameters, self.log_normalizer)

    def hfunc1(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return hfunc1(u, v, self.parameters, self.log_normalizer)

    def hfunc2(self, u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return hfunc2(u, v, self.parameters, self.log_normalizer)


__all__ = ["Bicop", "hfunc1", "hfunc2", "log_partition", "logpdf"]
