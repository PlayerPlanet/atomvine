"""GPU-accelerated ATOMS8 structure selection (experimental).

The module mirrors the C++ Dissmann loop with batched PyTorch kernels, fitting
all ``d - 1`` trees by default.  It is deliberately optional: install it with
``pip install "atomvine[gpu]"`` and use it as::

    import atomvine as av
    from atomvine.gpu import select

    result = select(av.to_pseudo_obs(x))
    vine = result.to_vinecop()

The implementation is validated against the CPU selector but is not bitwise
identical to it: the sufficient statistics use float32 by default and the
atom kernel is compiled for CUDA.  Treat the CPU path as the reference.
"""

from __future__ import annotations

import importlib.util

from ._model import Model, default_model
from ._selection import GpuSelector, select, select_two_trees
from ._types import GpuEdge, PairFitOptions, SelectionResult


def torch_available() -> bool:
    """Whether PyTorch is importable in this environment."""
    return importlib.util.find_spec("torch") is not None


def cuda_available() -> bool:
    """Whether PyTorch can see a CUDA device."""
    if not torch_available():
        return False
    import torch

    return torch.cuda.is_available()


__all__ = [
    "GpuEdge",
    "GpuSelector",
    "Model",
    "PairFitOptions",
    "SelectionResult",
    "cuda_available",
    "default_model",
    "select",
    "select_two_trees",
    "torch_available",
]
