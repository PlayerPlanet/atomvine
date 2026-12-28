"""Differentiable ATOMS8 pair-copula log-density, h-functions and inverses in PyTorch.

Pair-level prototype for the future ``atomvine.torch`` backend.  It reuses the
NumPy model constants from :mod:`atomvine.gpu` (no CUDA required) and lets
autograd differentiate the exponential-family log-density with respect to the
uniform inputs, the 52 natural parameters, and a recomputed log-partition.
"""

from __future__ import annotations

import functools
import math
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
    gauss_legendre01,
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


_SUPPORTED_DTYPES = (torch.float32, torch.float64)


def _check_theta(theta: torch.Tensor) -> torch.Tensor:
    if not isinstance(theta, torch.Tensor):
        raise TypeError("theta must be a torch.Tensor")
    if theta.dtype not in _SUPPORTED_DTYPES:
        raise ValueError(
            f"atomvine.torch supports float32 and float64 parameters, got {theta.dtype}"
        )
    return theta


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
    _check_theta(theta)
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
    _check_theta(theta)
    dtype = theta.dtype
    device = theta.device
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


# ---- h-functions ---------------------------------------------------------------------
#
# h(r | c) = int_0^r c(c, t) dt / int_0^1 c(c, t) dt, with the model's clipping: the density is
# constant in the running uniform outside [Phi(-ZCLIP), Phi(ZCLIP)], so both tails are closed
# form.  Inside the clip the integral runs over the running normal score s, where the integrand
# exp(eta(c, s)) phi(s) is smooth, and a composite Gauss-Legendre rule is accurate to rounding.
# Everything is evaluated in log space, so steep copulas neither overflow nor underflow.

_LOG_2PI = math.log(2.0 * math.pi)
_TINY = 1e-300


@functools.lru_cache(maxsize=8)
def _composite_rule(
    panels: int, nodes: int, dtype: torch.dtype, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    """Composite Gauss-Legendre nodes and log-weights on ``[0, 1]``."""
    q, w = gauss_legendre01(nodes)
    s = (q[None, :] + np.arange(panels, dtype=np.float64)[:, None]) / panels
    ww = np.broadcast_to(w[None, :], s.shape) / panels
    s_t = torch.as_tensor(np.ascontiguousarray(s.reshape(-1)), dtype=dtype, device=device)
    w_t = torch.as_tensor(np.ascontiguousarray(ww.reshape(-1)), dtype=dtype, device=device)
    return s_t, torch.log(w_t)


def _log_density(
    cond: torch.Tensor,
    run: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None,
    integrate_second: bool,
) -> torch.Tensor:
    """``log c`` with the two arguments in the model's order."""
    if integrate_second:
        return logpdf(cond, run, theta, log_normalizer)
    return logpdf(run, cond, theta, log_normalizer)


def _clip_densities(
    cond: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None,
    integrate_second: bool,
    model: _TorchModel,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``log c`` at the two ends of the clip, where the density stops varying."""
    lower = torch.full_like(cond, model.ulo)
    upper = torch.full_like(cond, model.uhi)
    return (
        _log_density(cond, lower, theta, log_normalizer, integrate_second),
        _log_density(cond, upper, theta, log_normalizer, integrate_second),
    )


def _log_total(
    cond: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None,
    integrate_second: bool,
    s_nodes: torch.Tensor,
    log_w: torch.Tensor,
    model: _TorchModel,
) -> torch.Tensor:
    """``log int_0^1 c(cond, t) dt`` for each conditioning value."""
    s = (-ZCLIP + 2.0 * ZCLIP * s_nodes).unsqueeze(0).expand(cond.shape[0], -1)
    eta = _log_density(
        cond.unsqueeze(1), torch.special.ndtr(s), theta, log_normalizer, integrate_second
    )
    log_phi = -0.5 * s * s - 0.5 * _LOG_2PI
    mid = math.log(2.0 * ZCLIP) + torch.logsumexp(log_w + eta + log_phi, dim=-1)
    eta_l, eta_r = _clip_densities(cond, theta, log_normalizer, integrate_second, model)
    log_tail = math.log(model.ulo)
    return torch.logsumexp(torch.stack([eta_l + log_tail, mid, eta_r + log_tail]), dim=0)


def _log_partial(
    cond: torch.Tensor,
    run: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None,
    integrate_second: bool,
    s_nodes: torch.Tensor,
    log_w: torch.Tensor,
    model: _TorchModel,
) -> torch.Tensor:
    """``log int_0^run c(cond, t) dt`` for each point."""
    x = torch.special.ndtri(run.clamp(1e-12, 1.0 - 1e-12)).clamp(-ZCLIP, ZCLIP)
    width = (x + ZCLIP).clamp_min(_TINY)
    s = -ZCLIP + width.unsqueeze(1) * s_nodes.unsqueeze(0)
    eta = _log_density(
        cond.unsqueeze(1), torch.special.ndtr(s), theta, log_normalizer, integrate_second
    )
    log_phi = -0.5 * s * s - 0.5 * _LOG_2PI
    mid = torch.log(width) + torch.logsumexp(log_w + eta + log_phi, dim=-1)
    eta_l, eta_r = _clip_densities(cond, theta, log_normalizer, integrate_second, model)
    w_l = torch.where(x <= -ZCLIP, run, torch.full_like(run, model.ulo)).clamp_min(_TINY)
    w_r = torch.where(x >= ZCLIP, run - model.uhi, torch.zeros_like(run)).clamp_min(_TINY)
    return torch.logsumexp(
        torch.stack([eta_l + torch.log(w_l), mid, eta_r + torch.log(w_r)]), dim=0
    )


def _conditional_cdf(
    run: torch.Tensor,
    cond: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None,
    *,
    integrate_second: bool,
    n_panels: int,
    n_nodes: int,
    chunk: int,
) -> torch.Tensor:
    _check_theta(theta)
    if theta.ndim != 1:
        raise ValueError("h-functions currently support a single parameter vector")
    dtype, device = theta.dtype, theta.device
    run = _as_tensor(run, dtype=dtype, device=device)
    cond = _as_tensor(cond, dtype=dtype, device=device)
    run, cond = torch.broadcast_tensors(run, cond)
    shape = run.shape
    run, cond = run.reshape(-1), cond.reshape(-1)
    model = _model(device, dtype)
    s_nodes, log_w = _composite_rule(n_panels, n_nodes, dtype, device)

    def block(lo: int, hi: int) -> torch.Tensor:
        c, r = cond[lo:hi], run[lo:hi]
        total = _log_total(c, theta, log_normalizer, integrate_second, s_nodes, log_w, model)
        part = _log_partial(c, r, theta, log_normalizer, integrate_second, s_nodes, log_w, model)
        return torch.exp(part - total).clamp(0.0, 1.0)

    n = run.shape[0]
    if chunk is None or chunk <= 0 or n <= chunk:
        out = block(0, n)
    else:
        out = torch.cat([block(lo, min(lo + chunk, n)) for lo in range(0, n, chunk)], dim=0)
    return out.reshape(shape)


def hfunc1(
    u: torch.Tensor,
    v: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None = None,
    *,
    n_panels: int = 8,
    n_nodes: int = 24,
    chunk: int = 8192,
) -> torch.Tensor:
    """``h(v | u)``, differentiable, by composite Gauss-Legendre quadrature.

    ``n_panels`` panels of ``n_nodes`` Gauss-Legendre nodes integrate the running normal score
    from the clip to ``Phi^-1(v)``; the masses outside the clip are closed form.  The default
    8 x 24 rule agrees with the CPU exact path to within 1e-13 for fitted copulas, and to
    within 1e-8 for parameters as far from a fit as ``theta ~ N(0, 0.1)``.
    """
    return _conditional_cdf(
        v,
        u,
        theta,
        log_normalizer,
        integrate_second=True,
        n_panels=n_panels,
        n_nodes=n_nodes,
        chunk=chunk,
    )


def hfunc2(
    u: torch.Tensor,
    v: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None = None,
    *,
    n_panels: int = 8,
    n_nodes: int = 24,
    chunk: int = 8192,
) -> torch.Tensor:
    """``h(u | v)``, differentiable; see :func:`hfunc1` for the quadrature settings."""
    return _conditional_cdf(
        u,
        v,
        theta,
        log_normalizer,
        integrate_second=False,
        n_panels=n_panels,
        n_nodes=n_nodes,
        chunk=chunk,
    )


# ---- h-function inverses --------------------------------------------------------------


def _hinv_solve(
    cond: torch.Tensor,
    target: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None,
    *,
    integrate_second: bool,
    n_panels: int,
    n_nodes: int,
    max_iter: int,
    tol: float,
    coarse_iters: int,
) -> torch.Tensor:
    """Bracketed Newton for ``h(run | cond) = target``; no gradient is tracked here.

    The first ``coarse_iters`` steps use an 8-node rule, which is four times cheaper per step
    and enough to get near the root; the remaining steps polish with the requested rule.  Newton
    converges quadratically once inside the basin, so two or three fine steps finish the job.
    """
    dtype, device = theta.dtype, theta.device
    # A float32 step cannot reach a float64-sized tolerance; stop at the dtype noise floor.
    tol = max(float(tol), 8.0 * float(torch.finfo(dtype).eps))
    model = _model(device, dtype)
    fine = _composite_rule(n_panels, n_nodes, dtype, device)
    coarse = _composite_rule(n_panels, min(8, n_nodes), dtype, device)
    total = _log_total(cond, theta, log_normalizer, integrate_second, *fine, model)
    lo, hi = torch.zeros_like(target), torch.ones_like(target)
    y = target.clamp(0.0, 1.0).clone()
    for step_index in range(max_iter):
        if step_index == coarse_iters:
            # The coarse rule's bracket can exclude the root it approximates; start over.
            lo, hi = torch.zeros_like(target), torch.ones_like(target)
        s_nodes, log_w = coarse if step_index < coarse_iters else fine
        part = _log_partial(cond, y, theta, log_normalizer, integrate_second, s_nodes, log_w, model)
        gap = torch.exp(part - total).clamp(0.0, 1.0) - target
        lo = torch.where(gap < 0.0, torch.maximum(lo, y), lo)
        hi = torch.where(gap > 0.0, torch.minimum(hi, y), hi)
        slope = torch.exp(
            _log_density(cond, y, theta, log_normalizer, integrate_second) - total
        ).clamp_min(_TINY)
        step = y - gap / slope
        moved = torch.where((step < lo) | (step > hi), 0.5 * (lo + hi), step)
        delta = float((moved - y).abs().max())
        y = moved
        if step_index >= coarse_iters and delta <= tol:
            break
    return y.clamp(0.0, 1.0)


class _Hinv(torch.autograd.Function):
    """Inverse h-function with the gradient of the implicit function theorem.

    The forward pass solves ``h(y | cond) = target`` without tracking gradients.  At the
    solution ``h_y dy + h_cond dcond + h_theta dtheta = dtarget``, so the backward pass needs
    only the partial derivatives of :func:`hfunc1` at ``y``, which autograd supplies.
    """

    @staticmethod
    def forward(  # type: ignore[override]
        ctx,
        cond: torch.Tensor,
        target: torch.Tensor,
        theta: torch.Tensor,
        log_normalizer: torch.Tensor | float | None,
        integrate_second: bool,
        n_panels: int,
        n_nodes: int,
        max_iter: int,
        tol: float,
        coarse_iters: int,
        chunk: int,
    ) -> torch.Tensor:
        with torch.no_grad():
            out = []
            n = cond.shape[0]
            step = n if (chunk is None or chunk <= 0 or n <= chunk) else chunk
            for lo in range(0, n, step):
                hi = min(lo + step, n)
                out.append(
                    _hinv_solve(
                        cond[lo:hi],
                        target[lo:hi],
                        theta,
                        log_normalizer,
                        integrate_second=integrate_second,
                        n_panels=n_panels,
                        n_nodes=n_nodes,
                        max_iter=max_iter,
                        tol=tol,
                        coarse_iters=coarse_iters,
                    )
                )
            y = out[0] if len(out) == 1 else torch.cat(out, dim=0)
        ctx.save_for_backward(cond, y, theta)
        ctx.settings = (integrate_second, n_panels, n_nodes, chunk)
        return y

    @staticmethod
    def backward(ctx, grad_y):  # type: ignore[override]
        cond, y, theta = ctx.saved_tensors
        integrate_second, n_panels, n_nodes, chunk = ctx.settings
        with torch.enable_grad():
            c = cond.detach().requires_grad_(ctx.needs_input_grad[0])
            r = y.detach().requires_grad_(True)
            t = theta.detach().requires_grad_(ctx.needs_input_grad[2])
            h = _conditional_cdf(
                r,
                c,
                t,
                None,
                integrate_second=integrate_second,
                n_panels=n_panels,
                n_nodes=n_nodes,
                chunk=chunk,
            )
            slope = torch.autograd.grad(h, r, torch.ones_like(h), retain_graph=True)[0].clamp_min(
                _TINY
            )
            weight = grad_y / slope
            inputs = {"cond": c, "theta": t}
            wanted = [
                name for name, index in (("cond", 0), ("theta", 2)) if ctx.needs_input_grad[index]
            ]
            grads = torch.autograd.grad(h, [inputs[k] for k in wanted], weight) if wanted else ()
            found = dict(zip(wanted, grads, strict=True))
        grad_cond = -found["cond"] if "cond" in found else None
        grad_theta = -found["theta"] if "theta" in found else None
        return grad_cond, weight, grad_theta, None, None, None, None, None, None, None, None


def _hinv(
    cond: torch.Tensor,
    target: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None,
    *,
    integrate_second: bool,
    n_panels: int,
    n_nodes: int,
    max_iter: int,
    tol: float,
    coarse_iters: int,
    chunk: int,
) -> torch.Tensor:
    _check_theta(theta)
    if theta.ndim != 1:
        raise ValueError("h-function inverses currently support a single parameter vector")
    dtype, device = theta.dtype, theta.device
    target = _as_tensor(target, dtype=dtype, device=device)
    cond = _as_tensor(cond, dtype=dtype, device=device)
    target, cond = torch.broadcast_tensors(target, cond)
    shape = target.shape
    return _Hinv.apply(
        cond.reshape(-1),
        target.reshape(-1),
        theta,
        log_normalizer,
        integrate_second,
        n_panels,
        n_nodes,
        max_iter,
        tol,
        coarse_iters,
        chunk,
    ).reshape(shape)


def hinv1(
    u: torch.Tensor,
    q: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None = None,
    *,
    n_panels: int = 8,
    n_nodes: int = 24,
    max_iter: int = 100,
    tol: float = 1e-12,
    coarse_iters: int = 6,
    chunk: int = 8192,
) -> torch.Tensor:
    """The ``v`` with ``hfunc1(u, v, theta) = q``, differentiable in ``u``, ``q`` and ``theta``.

    Solved by bracketed Newton, with the gradient of the implicit function theorem.  ``tol``
    is a step tolerance in the solved coordinate; second derivatives are not available.
    """
    return _hinv(
        u,
        q,
        theta,
        log_normalizer,
        integrate_second=True,
        n_panels=n_panels,
        n_nodes=n_nodes,
        max_iter=max_iter,
        tol=tol,
        coarse_iters=coarse_iters,
        chunk=chunk,
    )


def hinv2(
    v: torch.Tensor,
    q: torch.Tensor,
    theta: torch.Tensor,
    log_normalizer: torch.Tensor | float | None = None,
    *,
    n_panels: int = 8,
    n_nodes: int = 24,
    max_iter: int = 100,
    tol: float = 1e-12,
    coarse_iters: int = 6,
    chunk: int = 8192,
) -> torch.Tensor:
    """The ``u`` with ``hfunc2(u, v, theta) = q``; see :func:`hinv1` for the settings."""
    return _hinv(
        v,
        q,
        theta,
        log_normalizer,
        integrate_second=False,
        n_panels=n_panels,
        n_nodes=n_nodes,
        max_iter=max_iter,
        tol=tol,
        coarse_iters=coarse_iters,
        chunk=chunk,
    )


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
        _check_theta(self.parameters)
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

    def hfunc1(self, u: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
        return hfunc1(u, v, self.parameters, self.log_normalizer, **kwargs)

    def hfunc2(self, u: torch.Tensor, v: torch.Tensor, **kwargs) -> torch.Tensor:
        return hfunc2(u, v, self.parameters, self.log_normalizer, **kwargs)

    def hinv1(self, u: torch.Tensor, q: torch.Tensor, **kwargs) -> torch.Tensor:
        return hinv1(u, q, self.parameters, self.log_normalizer, **kwargs)

    def hinv2(self, v: torch.Tensor, q: torch.Tensor, **kwargs) -> torch.Tensor:
        return hinv2(v, q, self.parameters, self.log_normalizer, **kwargs)


__all__ = ["Bicop", "hfunc1", "hfunc2", "hinv1", "hinv2", "log_partition", "logpdf"]
