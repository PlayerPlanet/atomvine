"""PyMC integration: a PyTensor Op wrapping the atomvine log-density and its gradient.

The integration is optional and imported lazily: ``import atomvine`` does not load PyMC or
PyTensor. Install with ``pip install 'atomvine[pymc]'``. Example::

    import pymc as pm
    import pytensor.tensor as pt
    from atomvine.pymc import vinecop_potential

    with pm.Model() as model:
        u = pt.stack([u1, u2, u3], axis=1)
        vinecop_potential("copula", vine, u)
"""

from __future__ import annotations

import atexit
import gc
import weakref

import numpy as np

from ._autodiff import copula_logpdf_grad_u

__all__ = [
    "BicopLogpOp",  # noqa: F822
    "CopulaGradOp",  # noqa: F822
    "CopulaLogpOp",  # noqa: F822
    "VinecopLogpOp",  # noqa: F822
    "copula_logp",
    "copula_potential",
    "vinecop_logp",
    "vinecop_potential",
]

_OP_CLASSES: dict[str, type] | None = None


def _build_ops() -> dict[str, type]:
    global _OP_CLASSES
    if _OP_CLASSES is not None:
        return _OP_CLASSES
    try:
        import pytensor.tensor as pt
        from pytensor.graph.basic import Apply
        from pytensor.graph.op import Op
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "atomvine.pymc requires PyMC/PyTensor: pip install 'atomvine[pymc]'"
        ) from e

    def _as_matrix(u):
        u = pt.as_tensor_variable(u)
        if u.type.ndim != 2:
            raise TypeError("the copula input must be a 2D matrix (observations x variables)")
        if u.type.dtype != "float64":
            u = pt.cast(u, "float64")
        return u

    # Compiled PyTensor/Numba caches can outlive the Python interpreter's module teardown
    # and keep Op instances (and their nanobind-backed copulas) alive. Drop those references
    # at exit so atomvine's C++ objects are released before the extension module unloads.
    live_ops: weakref.WeakSet = weakref.WeakSet()

    def _release_models():
        for op in list(live_ops):
            op.model = None
        gc.collect()

    atexit.register(_release_models)

    class CopulaGradOp(Op):
        """Returns the row-wise gradient of the copula log-density with respect to ``u``."""

        def __init__(self, model, *, method: str = "table", num_threads: int = 0):
            self.model = model
            self.method = method
            self.num_threads = int(num_threads)
            live_ops.add(self)

        def make_node(self, u):
            u = _as_matrix(u)
            return Apply(self, [u], [pt.matrix(dtype="float64")])

        def perform(self, node, inputs, outputs):
            (u,) = inputs
            _, gu = copula_logpdf_grad_u(
                self.model,
                u,
                method=self.method,
                num_threads=self.num_threads,
            )
            outputs[0][0] = gu

        def __str__(self):
            return f"AtomvineCopulaGradOp({type(self.model).__name__})"

    class CopulaLogpOp(Op):
        """Total copula log-density ``sum(logpdf(u))`` and its gradient in ``u``."""

        def __init__(self, model, *, method: str = "table", num_threads: int = 0):
            self.model = model
            self.method = method
            self.num_threads = int(num_threads)
            live_ops.add(self)

        def make_node(self, u):
            u = _as_matrix(u)
            return Apply(self, [u], [pt.scalar(dtype="float64")])

        def perform(self, node, inputs, outputs):
            (u,) = inputs
            lp, _ = copula_logpdf_grad_u(
                self.model,
                u,
                method=self.method,
                num_threads=self.num_threads,
            )
            outputs[0][0] = np.asarray(lp.sum(), dtype=np.float64)

        def pullback(self, inputs, outputs, cotangents):
            (u,) = inputs
            (gz,) = cotangents
            gu = CopulaGradOp(self.model, method=self.method, num_threads=self.num_threads)(u)
            return [gz * gu]

        def grad(self, inputs, output_grads):
            (u,) = inputs
            (gz,) = output_grads
            gu = CopulaGradOp(self.model, method=self.method, num_threads=self.num_threads)(u)
            return [gz * gu]

        def __str__(self):
            return f"AtomvineCopulaLogpOp({type(self.model).__name__})"

    class VinecopLogpOp(CopulaLogpOp):
        """PyTensor Op for the log-density of a :class:`~atomvine.Vinecop`."""

        def __init__(self, vine, *, method: str = "table", num_threads: int = 0):
            from ._vinecop import Vinecop

            if not isinstance(vine, Vinecop):
                raise TypeError("VinecopLogpOp expects an atomvine.Vinecop")
            super().__init__(vine, method=method, num_threads=num_threads)

    class BicopLogpOp(CopulaLogpOp):
        """PyTensor Op for the log-density of a :class:`~atomvine.Bicop`."""

        def __init__(self, bicop, *, method: str = "exact", num_threads: int = 0):
            from ._bicop import Bicop

            if not isinstance(bicop, Bicop):
                raise TypeError("BicopLogpOp expects an atomvine.Bicop")
            super().__init__(bicop, method=method, num_threads=num_threads)

    _OP_CLASSES = {
        "CopulaGradOp": CopulaGradOp,
        "CopulaLogpOp": CopulaLogpOp,
        "VinecopLogpOp": VinecopLogpOp,
        "BicopLogpOp": BicopLogpOp,
    }
    for name, cls in _OP_CLASSES.items():
        globals()[name] = cls
    return _OP_CLASSES


def __getattr__(name: str):
    if name in (
        "CopulaGradOp",
        "CopulaLogpOp",
        "VinecopLogpOp",
        "BicopLogpOp",
    ):
        return _build_ops()[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def copula_logp(model, u, *, method: str = "table", num_threads: int = 0):
    """Symbolic scalar total copula log-density ``sum(logpdf(u))``.

    Works for :class:`~atomvine.Vinecop` (``method="table"`` fast path by default, or
    ``"exact"``) and :class:`~atomvine.Bicop`. Its symbolic gradient in ``u`` is supplied
    analytically by the copula, so HMC/NUTS only needs one copula evaluation per leapfrog.
    """
    OpCls = _build_ops()["CopulaLogpOp"]
    return OpCls(model, method=method, num_threads=num_threads)(u)


def vinecop_logp(vine, u, *, method: str = "table", num_threads: int = 0):
    """Symbolic scalar total log-density of a :class:`~atomvine.Vinecop`."""
    OpCls = _build_ops()["VinecopLogpOp"]
    return OpCls(vine, method=method, num_threads=num_threads)(u)


def copula_potential(name, model, u, *, method: str = "table", num_threads: int = 0):
    """Add a PyMC :class:`pymc.Potential` for a copula log-density term.

    Call inside ``with pm.Model():``. ``u`` is a symbolic ``n x d`` matrix of uniforms
    (typically the marginal CDFs of the observations).
    """
    try:
        import pymc as pm
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError("atomvine.pymc requires PyMC: pip install 'atomvine[pymc]'") from e
    return pm.Potential(name, copula_logp(model, u, method=method, num_threads=num_threads))


def vinecop_potential(name, vine, u, *, method: str = "table", num_threads: int = 0):
    """Add a PyMC :class:`pymc.Potential` for a vine copula log-density term."""
    try:
        import pymc as pm
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise ImportError("atomvine.pymc requires PyMC: pip install 'atomvine[pymc]'") from e
    return pm.Potential(name, vinecop_logp(vine, u, method=method, num_threads=num_threads))
