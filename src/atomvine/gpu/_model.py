"""Fixed numerical model shared by the GPU selector and its reference implementation.

The constants and formulas mirror the C++ core (``cpp/src/pair.cpp`` and
``cpp/src/hfunc.cpp``).  Everything here is NumPy-only so that the model can be
inspected and tested without PyTorch or a CUDA device.
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass

import numpy as np

# ATOMS8 dimensions.  The names match the C++ model closely enough to make
# cross-checking the two implementations straightforward.
DEG = 8  # maximum total Hermite degree
NH = 9  # Hermite terms per direction (degree 0..8)
NQ = 48  # Gauss-Legendre nodes per direction
NATOM = 8  # tail atoms
MH = 256  # h-function table side
P0 = 44  # Hermite features with 0 < j + k <= DEG
PF = 52  # P0 + NATOM
NG = NQ * NQ  # quadrature grid size

ZCLIP = 3.5
RIDGE = 1e-6
BQ = 6.0
REFL = ((0, 0), (1, 1), (0, 1), (1, 0))
SQRT2 = math.sqrt(2.0)
SQRT2PI = math.sqrt(2.0 * math.pi)


# SciPy is a test-only dependency: keep atomvine.gpu importable with the NumPy-only
# standard library path.  The model construction only evaluates erfc a few hundred times,
# so libm's math.erfc (vectorised) is plenty fast and avoids importing scipy.special (~34 MB).
_erfc_vec = np.vectorize(math.erfc, otypes=[np.float64])


def _erfc_array(z: np.ndarray) -> np.ndarray:
    return _erfc_vec(z)


def norm_cdf(z: np.ndarray | float) -> np.ndarray:
    """Standard normal CDF, matching ``atomvine::norm_cdf``."""
    z = np.asarray(z, dtype=np.float64)
    return 0.5 * _erfc_array(-z / SQRT2)


def norm_quantile(u: np.ndarray | float) -> np.ndarray:
    """Standard normal quantile: Acklam's rational approximation + one Halley step.

    This is the same routine as ``atomvine::norm_quantile``.  Over the model's
    clipping range the round trip through :func:`norm_cdf` is accurate to about
    1e-12; farther into the tails it is still accurate to about 1e-7.
    """
    u = np.clip(np.asarray(u, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    upper = u > 0.5
    p = np.where(upper, 1.0 - u, u)

    q1 = np.sqrt(-2.0 * np.log(p))
    x1 = (
        (
            (
                ((-7.784894002430293e-03 * q1 - 3.223964580411365e-01) * q1 - 2.400758277161838e00)
                * q1
                - 2.549732539343734e00
            )
            * q1
            + 4.374664141464968e00
        )
        * q1
        + 2.938163982698783e00
    ) / (
        (
            ((7.784695709041462e-03 * q1 + 3.224671290700398e-01) * q1 + 2.445134137142996e00) * q1
            + 3.754408661907416e00
        )
        * q1
        + 1.0
    )

    q2 = p - 0.5
    r = q2 * q2
    num2 = (
        (
            (
                ((-3.969683028665376e01 * r + 2.209460984245205e02) * r - 2.759285104469687e02) * r
                + 1.383577518672690e02
            )
            * r
            - 3.066479806614716e01
        )
        * r
        + 2.506628277459239e00
    ) * q2
    den2 = (
        (
            ((-5.447609879822406e01 * r + 1.615858368580409e02) * r - 1.556989798598866e02) * r
            + 6.680131188771972e01
        )
        * r
        - 1.328068155111930e01
    ) * r + 1.0
    x2 = num2 / den2

    x = np.where(p < 0.02425, x1, x2)
    e = norm_cdf(x) - p
    w = e * SQRT2PI * np.exp(0.5 * x * x)
    x = x - w / (1.0 + 0.5 * x * w)
    return np.where(upper, -x, x)


def hermite(z: np.ndarray | float) -> np.ndarray:
    """Orthonormal probabilists' Hermite polynomials ``He_0 .. He_8``.

    ``hermite(z)[..., k] = He_k(z) / sqrt(k!)``, clipped to ``[-ZCLIP, ZCLIP]``.
    """
    z = np.clip(np.asarray(z, dtype=np.float64), -ZCLIP, ZCLIP)
    h = np.zeros(z.shape + (NH,), dtype=np.float64)
    h[..., 0] = 1.0
    h[..., 1] = z
    for k in range(1, DEG):
        h[..., k + 1] = (z * h[..., k] - math.sqrt(k) * h[..., k - 1]) / math.sqrt(k + 1.0)
    return h


def atom_values(u: np.ndarray | float, v: np.ndarray | float) -> np.ndarray:
    """Standardised Clayton(2)/Gumbel(2) corner atoms, as in ``atomvine::atom_values``."""
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    lo = float(norm_cdf(-ZCLIP))
    hi = 1.0 - lo
    out = np.zeros(u.shape + (NATOM,), dtype=np.float64)
    for a in range(NATOM):
        uu = (1.0 - u) if REFL[a % 4][0] else u
        vv = (1.0 - v) if REFL[a % 4][1] else v
        uu = np.clip(uu, lo, hi)
        vv = np.clip(vv, lo, hi)
        if a < 4:  # Clayton(2)
            out[..., a] = (
                math.log(3.0)
                - 3.0 * (np.log(uu) + np.log(vv))
                - 2.5 * np.log(1.0 / (uu * uu) + 1.0 / (vv * vv) - 1.0)
            )
        else:  # Gumbel(2)
            x, y = -np.log(uu), -np.log(vv)
            a2 = x * x + y * y
            aa = np.sqrt(a2)
            out[..., a] = -aa + x + y - 1.5 * np.log(a2) + np.log(x) + np.log(y) + np.log(aa + 1.0)
    return out


def gauss_legendre01(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre nodes and weights on ``[0, 1]``."""
    if n < 1:
        raise ValueError("n must be positive")
    q = np.zeros(n)
    w = np.zeros(n)
    for i in range((n + 1) // 2):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        pp = 0.0
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p2 = ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
                p0, p1 = p1, p2
            pp = n * (x * p1 - p0) / (x * x - 1.0)
            dx = p1 / pp
            x -= dx
            if abs(dx) < 1e-15:
                break
        wt = 2.0 / ((1.0 - x * x) * pp * pp)
        q[i], w[i] = (1.0 - x) / 2.0, wt / 2.0
        q[n - 1 - i], w[n - 1 - i] = (1.0 + x) / 2.0, wt / 2.0
    return q, w


@dataclass(frozen=True, eq=False, repr=False)
class Model:
    """The fixed ATOMS8 quadrature grid, feature map and h-function lookup grid."""

    ij: np.ndarray
    ik: np.ndarray
    ulo: float
    uhi: float
    W: np.ndarray
    Phi: np.ndarray
    amu: np.ndarray
    asd: np.ndarray
    gz: np.ndarray
    gHg: np.ndarray
    gAtom: np.ndarray

    def __init__(self) -> None:
        ij: list[int] = []
        ik: list[int] = []
        for j in range(DEG + 1):
            for k in range(DEG + 1):
                if 0 < j + k <= DEG:
                    ij.append(j)
                    ik.append(k)
        if len(ij) != P0:  # pragma: no cover - a guard against constant edits
            raise AssertionError(f"expected {P0} Hermite terms, built {len(ij)}")

        ij_arr = np.asarray(ij, dtype=np.int64)
        ik_arr = np.asarray(ik, dtype=np.int64)
        ulo = float(norm_cdf(-ZCLIP))
        uhi = float(norm_cdf(ZCLIP))

        qn, qw = gauss_legendre01(NQ)
        fq = np.zeros((NQ, NH))
        uq = np.zeros(NQ)
        for a in range(NQ):
            z = -BQ + 2.0 * BQ * qn[a]
            qw[a] *= 2.0 * BQ * math.exp(-0.5 * z * z) / SQRT2PI
            uq[a] = float(norm_cdf(z))
            fq[a] = hermite(z)

        weights = np.zeros(NG)
        phi = np.zeros((NG, PF))
        for a in range(NQ):
            for b in range(NQ):
                r = a * NQ + b
                weights[r] = qw[a] * qw[b]
                phi[r, :P0] = fq[a, ij_arr] * fq[b, ik_arr]
                phi[r, P0:] = atom_values(uq[a], uq[b])

        ws = float(weights.sum())
        amu = np.zeros(NATOM)
        asd = np.zeros(NATOM)
        for a in range(NATOM):
            col = phi[:, P0 + a]
            mu = float((weights * col).sum() / ws)
            var = float((weights * (col - mu) ** 2).sum() / ws)
            amu[a] = mu
            asd[a] = math.sqrt(var)
            phi[:, P0 + a] = (col - mu) / asd[a]

        gz = norm_quantile((np.arange(MH) + 0.5) / MH)
        g_hg = hermite(gz)
        mid = (np.arange(MH) + 0.5) / MH
        gu, gv = np.meshgrid(mid, mid, indexing="ij")
        g_atom = (atom_values(gu, gv) - amu) / asd

        arrays = (ij_arr, ik_arr, weights, phi, amu, asd, gz, g_hg, g_atom)
        for arr in arrays:
            arr.setflags(write=False)

        object.__setattr__(self, "ij", ij_arr)
        object.__setattr__(self, "ik", ik_arr)
        object.__setattr__(self, "ulo", ulo)
        object.__setattr__(self, "uhi", uhi)
        object.__setattr__(self, "W", weights)
        object.__setattr__(self, "Phi", phi)
        object.__setattr__(self, "amu", amu)
        object.__setattr__(self, "asd", asd)
        object.__setattr__(self, "gz", gz)
        object.__setattr__(self, "gHg", g_hg)
        object.__setattr__(self, "gAtom", g_atom)


@functools.lru_cache(maxsize=1)
def default_model() -> Model:
    """The process-wide model.  Its arrays are read-only."""
    return Model()


__all__ = [
    "BQ",
    "DEG",
    "MH",
    "NATOM",
    "NG",
    "NH",
    "NQ",
    "P0",
    "PF",
    "REFL",
    "RIDGE",
    "SQRT2",
    "SQRT2PI",
    "ZCLIP",
    "Model",
    "atom_values",
    "default_model",
    "gauss_legendre01",
    "hermite",
    "norm_cdf",
    "norm_quantile",
]
