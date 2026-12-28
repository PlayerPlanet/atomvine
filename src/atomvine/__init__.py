"""atomvine: fast vine copulas from exponential-family pair copulas with tail atoms.

The interface mirrors pyvinecopulib, so most code works by changing the import::

    import atomvine as av
    vine = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=8))
    vine.loglik(u_test)
    samples = vine.simulate(1000)
"""

from . import _core
from ._bicop import NPARS, Bicop
from ._controls import FitControlsBicop, FitControlsVinecop
from ._inference import (
    FitDiagnostics,
    IndependenceTest,
    MIBound,
    TestResult,
    independence_test,
    symmetry_test,
)
from ._laplace import LaplacePosterior
from ._search import StructureSearchResult, select_structure
from ._structure import RVineStructure
from ._util import to_pseudo_obs
from ._vinecop import Vinecop
from .compat import to_pyvinecopulib

__version__ = "0.1.0"
__all__ = [
    "NPARS",
    "Bicop",
    "FitControlsBicop",
    "FitControlsVinecop",
    "FitDiagnostics",
    "IndependenceTest",
    "LaplacePosterior",
    "MIBound",
    "RVineStructure",
    "StructureSearchResult",
    "TestResult",
    "Vinecop",
    "independence_test",
    "symmetry_test",
    "kernel_name",
    "select_structure",
    "to_pseudo_obs",
    "to_pyvinecopulib",
]


def kernel_name() -> str:
    """Name of the SIMD kernels in use on this CPU ("avx2" or "generic")."""
    return _core.kernel_name()
