"""Differentiable ATOMS8 primitives for PyTorch.

The pair-level slice (``logpdf``, ``log_partition``, the two h-functions and
their inverses) and the vine-level slice (``Vinecop``, including ``logpdf`` and
the Rosenblatt / inverse Rosenblatt transforms) are ordinary torch operations,
so autograd differentiates them with respect to the inputs and to every free
edge parameter.

``VineSampler`` (not differentiable) runs the (inverse) Rosenblatt transform of
fitted vines, or of a batch of same-structure vines, on a torch device, with
fused Triton kernels on CUDA.

Install PyTorch with ``pip install "atomvine[torch]"``.  torchvinecopulib
interoperability is still future work.
"""

from ._pair import Bicop, hfunc1, hfunc2, hinv1, hinv2, log_partition, logpdf
from ._sampling import VineSampler
from ._vine import Vinecop

__all__ = [
    "Bicop",
    "VineSampler",
    "Vinecop",
    "hfunc1",
    "hfunc2",
    "hinv1",
    "hinv2",
    "log_partition",
    "logpdf",
]
