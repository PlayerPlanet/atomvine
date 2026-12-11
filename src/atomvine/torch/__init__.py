"""Differentiable ATOMS8 primitives for PyTorch.

This is the first pair-level slice of the future ``atomvine.torch`` backend:
``logpdf``, ``log_partition``, the two h-functions and their inverses are
ordinary torch operations, so autograd differentiates them with respect to
``u``, ``v`` and the 52 natural parameters.

Install PyTorch with ``pip install "atomvine[torch]"``.  The full vine-level
differentiable graph and torchvinecopulib interoperability are still future
work.
"""

from ._pair import Bicop, hfunc1, hfunc2, hinv1, hinv2, log_partition, logpdf

__all__ = ["Bicop", "hfunc1", "hfunc2", "hinv1", "hinv2", "log_partition", "logpdf"]
