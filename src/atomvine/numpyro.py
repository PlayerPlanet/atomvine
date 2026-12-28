"""NumPyro/JAX integration: a differentiable JAX wrapper around the copula log-density.

The integration is optional and imported lazily: ``import atomvine`` does not load JAX or
NumPyro. Install with ``pip install 'atomvine[numpyro]'``. Example::

    import jax.numpy as jnp
    import numpyro
    from atomvine.numpyro import vine_logpdf

    def model(u_obs):
        # ... priors and marginal transforms producing u ...
        numpyro.factor("copula", vine_logpdf(vine, jnp.stack([u1, u2, u3], axis=1)))

For HMC/NUTS enable 64-bit arithmetic first (``jax.config.update("jax_enable_x64", True)``);
the C++ copula evaluates in double precision.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ._autodiff import copula_logpdf_grad_u

__all__ = [
    "copula_factor",
    "copula_logpdf",
    "logpdf",
    "vine_factor",
    "vine_logpdf",
    "vinecop_factor",
    "vinecop_logpdf",
]


def _require_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError("atomvine.numpyro requires JAX: pip install 'atomvine[numpyro]'") from e
    return jax, jnp


def _make_logpdf(model, *, method: str, num_threads: int):
    jax, jnp = _require_jax()

    def host(u_np):
        u_np = np.asarray(u_np, dtype=np.float64)
        lp, gu = copula_logpdf_grad_u(model, u_np, method=method, num_threads=num_threads)
        total = np.asarray(lp.sum(), dtype=np.float64)
        return total, np.asarray(gu, dtype=np.float64)

    def out_dtype(u):
        return u.dtype if jnp.issubdtype(u.dtype, jnp.floating) else jnp.float64

    def callback(u):
        dtype = out_dtype(u)
        shape_gu = jax.ShapeDtypeStruct(tuple(u.shape), dtype)
        shape_lp = jax.ShapeDtypeStruct((), dtype)
        if dtype == jnp.float64:

            def host_cast(u_np):
                total, gu = host(u_np)
                return total, gu

        else:

            def host_cast(u_np):
                total, gu = host(u_np)
                return (
                    np.asarray(total, dtype=np.float32),
                    np.asarray(gu, dtype=np.float32),
                )

        return jax.pure_callback(host_cast, (shape_lp, shape_gu), u, vmap_method="sequential")

    @jax.custom_vjp
    def _fn(u):
        lp, _ = callback(u)
        return lp

    def _fwd(u):
        return callback(u)

    def _bwd(gu, g):
        return (g * gu,)

    _fn.defvjp(_fwd, _bwd)
    return _fn


def copula_logpdf(
    model: Any,
    u: Any,
    *,
    method: str = "table",
    num_threads: int = 0,
):
    """JAX-differentiable scalar total copula log-density ``sum(logpdf(u))``.

    ``model`` is an atomvine :class:`~atomvine.Vinecop` (``method="table"`` fast path by
    default, or ``"exact"``) or :class:`~atomvine.Bicop`. Returns a JAX scalar; its gradient
    in ``u`` is supplied by the analytic copula gradient through a ``custom_vjp`` around a
    host callback, so it composes with ``jax.jit``, ``jax.grad`` and NumPyro's HMC/NUTS.
    """
    jax, jnp = _require_jax()
    if method not in ("table", "exact"):
        raise ValueError("method must be 'table' or 'exact'")
    if num_threads < 0:
        raise ValueError("num_threads must be non-negative")
    u = jnp.asarray(u)
    if u.ndim != 2:
        raise TypeError("the copula input must be a 2D matrix (observations x variables)")
    if not jnp.issubdtype(u.dtype, jnp.floating):
        u = u.astype(jnp.float64)
    return _make_logpdf(model, method=method, num_threads=num_threads)(u)


def vine_logpdf(vine: Any, u: Any, *, method: str = "table", num_threads: int = 0):
    """JAX-differentiable scalar total log-density of a :class:`~atomvine.Vinecop`."""
    from ._vinecop import Vinecop

    if not isinstance(vine, Vinecop):
        raise TypeError("vine_logpdf expects an atomvine.Vinecop")
    return copula_logpdf(vine, u, method=method, num_threads=num_threads)


def copula_factor(name: str, model: Any, u: Any, *, method: str = "table", num_threads: int = 0):
    """Record a NumPyro factor for a copula log-density term."""
    try:
        import numpyro
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "atomvine.numpyro requires NumPyro: pip install 'atomvine[numpyro]'"
        ) from e
    numpyro.factor(name, copula_logpdf(model, u, method=method, num_threads=num_threads))


def vinecop_factor(name: str, vine: Any, u: Any, *, method: str = "table", num_threads: int = 0):
    """Record a NumPyro factor for a :class:`~atomvine.Vinecop` log-density term."""
    try:
        import numpyro
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "atomvine.numpyro requires NumPyro: pip install 'atomvine[numpyro]'"
        ) from e
    numpyro.factor(name, vine_logpdf(vine, u, method=method, num_threads=num_threads))


# Accept both spellings used in docs/examples.
vine_factor = vinecop_factor
vinecop_logpdf = vine_logpdf
logpdf = copula_logpdf
