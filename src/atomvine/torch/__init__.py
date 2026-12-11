"""Differentiable ATOMS8 primitives for PyTorch.

This is the first pair-level slice of the future ``atomvine.torch`` backend:
``logpdf``, ``log_partition`` and the two h-functions are ordinary torch
operations, so autograd differentiates them with respect to ``u``, ``v`` and
the 52 natural parameters.

Install PyTorch with ``pip install "atomvine[torch]"``.  The full vine-level
differentiable graph, inverses and torchvinecopulib interoperability are still
future work.
"""

from ._pair import Bicop, hfunc1, hfunc2, log_partition, logpdf

__all__ = ["Bicop", "hfunc1", "hfunc2", "log_partition", "logpdf"]
