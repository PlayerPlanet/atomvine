"""Bit-exact emulation of FP4 (E2M1) with NVFP4 and MXFP4 block scaling.

E2M1 has one sign bit, two exponent bits (bias 1) and one mantissa bit, and no infinities or
NaNs. Its magnitudes are {0, 0.5, 1, 1.5, 2, 3, 4, 6}.

NVFP4 (NVIDIA Blackwell; arXiv:2509.25149, appendix on the quantisation recipe): blocks of 16
elements along the contraction dimension, one FP8 E4M3 scale per block and one FP32 scale per
tensor. MXFP4 (OCP Microscaling v1.0; arXiv:2310.10537): blocks of 32 elements and one
power-of-two (E8M0) scale per block.

A GEMM on FP4 tensor cores multiplies the element codes, applies the block scales and
accumulates in FP32. `gemm` emulates that: operands are quantised, dequantised to float32 and
multiplied in float32. The summation order of real hardware is unspecified, so results agree
bit for bit only where every partial sum is exactly representable (see `exact_bound`).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

E2M1 = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
E2M1_MAX = 6.0
_MID = (E2M1[1:] + E2M1[:-1]) / 2  # ties between neighbours
# Round-to-nearest-even: at a tie pick the neighbour whose mantissa bit is 0 (even index).
_TIE_UP = np.array([(i + 1) % 2 == 0 for i in range(7)])

E4M3_MAX = 448.0


def e2m1_round_index(a: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """Index (0..7) of the E2M1 magnitude for a >= 0. Saturates at 6.

    rng=None rounds to nearest, ties to even. With a generator the rounding is stochastic and
    unbiased inside [0, 6]: the upper neighbour is taken with probability equal to the
    fractional position between the two neighbours.
    """
    a = np.minimum(np.asarray(a, dtype=np.float64), E2M1_MAX)
    if rng is None:
        lo = np.searchsorted(_MID, a, side="left")  # a == mid -> index of the lower neighbour
        tie = (lo < 7) & (a == _MID[np.minimum(lo, 6)])
        return np.where(tie & _TIE_UP[np.minimum(lo, 6)], lo + 1, lo).astype(np.int8)
    lo = np.clip(np.searchsorted(E2M1, a, side="right") - 1, 0, 7)
    hi = np.minimum(lo + 1, 7)
    span = np.where(hi > lo, E2M1[hi] - E2M1[lo], 1.0)
    p = (a - E2M1[lo]) / span
    return np.where(rng.random(a.shape) < p, hi, lo).astype(np.int8)


def e2m1_encode(x: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    """4-bit codes (uint8, sign << 3 | exponent << 1 | mantissa) of x rounded to E2M1."""
    x = np.asarray(x, dtype=np.float64)
    idx = e2m1_round_index(np.abs(x), rng)
    return (np.signbit(x).astype(np.uint8) << 3) | idx.astype(np.uint8)


def e2m1_decode(code: np.ndarray) -> np.ndarray:
    code = np.asarray(code, dtype=np.uint8)
    mag = E2M1[code & 7]
    return np.where(code & 8, -mag, mag)


def e4m3_round(x: np.ndarray) -> np.ndarray:
    """Round x >= 0 to FP8 E4M3 (no infinities, max 448, subnormals down to 2^-9), ties to even."""
    x = np.asarray(x, dtype=np.float64)
    out = np.zeros_like(x)
    pos = x > 0
    e = np.floor(np.log2(np.where(pos, x, 1.0)))
    e = np.clip(e, -6, 8)  # normal exponents -6..8; below that the spacing stays 2^-9
    step = 2.0 ** (e - 3)
    out = np.where(pos, np.rint(x / step) * step, 0.0)  # np.rint rounds ties to even
    return np.minimum(out, E4M3_MAX)


@dataclass
class Quantised:
    """A block-scaled FP4 tensor. `codes` are E2M1 codes with the block axis last."""

    codes: np.ndarray  # uint8, shape (..., n_blocks, block)
    scales: np.ndarray  # float64 holding the decode scale of each block, shape (..., n_blocks)
    tensor_scale: float  # FP32 per-tensor decode factor (1.0 for MXFP4)
    shape: tuple  # shape of the original tensor with the block axis moved last
    axis: int
    fmt: str

    def dequantise(self) -> np.ndarray:
        v = e2m1_decode(self.codes) * self.scales[..., None]
        v = v.reshape(*v.shape[:-2], -1)[..., : self.shape[-1]]
        v = (v * self.tensor_scale).astype(np.float32)
        return np.moveaxis(v, -1, self.axis)

    @property
    def bits_per_element(self) -> float:
        block = self.codes.shape[-1]
        return 4.0 + 8.0 / block


def _blocks(x: np.ndarray, axis: int, block: int) -> tuple[np.ndarray, tuple]:
    x = np.moveaxis(np.asarray(x, dtype=np.float64), axis, -1)
    shape = x.shape
    pad = (-shape[-1]) % block
    if pad:
        x = np.concatenate([x, np.zeros((*shape[:-1], pad))], axis=-1)
    return x.reshape(*shape[:-1], -1, block), shape


def quantise_nvfp4(
    x: np.ndarray, axis: int = -1, rng: np.random.Generator | None = None
) -> Quantised:
    """NVFP4: 16-element blocks, E4M3 block scales, one FP32 tensor scale.

    Follows the two-level recipe of arXiv:2509.25149: the tensor scale maps the largest
    magnitude to 6 * 448, each block's decode scale amax_block / 6 is stored in E4M3 after that
    mapping, and elements are divided by the stored (rounded) scale before E2M1 rounding.
    Elements pushed above 6 by the rounding of the scale saturate.
    """
    xb, shape = _blocks(x, axis, 16)
    amax = float(np.max(np.abs(xb))) if xb.size else 0.0
    if amax == 0.0:
        codes = np.zeros(xb.shape, dtype=np.uint8)
        return Quantised(codes, np.zeros(xb.shape[:-1]), 1.0, shape, axis, "nvfp4")
    s_enc = np.float32((E2M1_MAX * E4M3_MAX) / amax)
    bmax = np.max(np.abs(xb), axis=-1)
    stored = e4m3_round((bmax / E2M1_MAX) * float(s_enc))  # E4M3 block decode scale
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(stored[..., None] > 0, xb * float(s_enc) / stored[..., None], 0.0)
    codes = e2m1_encode(scaled, rng)
    return Quantised(codes, stored, float(np.float32(1.0) / s_enc), shape, axis, "nvfp4")


def quantise_mxfp4(
    x: np.ndarray, axis: int = -1, rng: np.random.Generator | None = None
) -> Quantised:
    """MXFP4: 32-element blocks with a shared power-of-two scale (OCP MX v1.0).

    shared exponent = floor(log2(amax_block)) - 2, where 2 is the largest E2M1 exponent, so
    elements in (6, 8) * 2^e saturate at 6.
    """
    xb, shape = _blocks(x, axis, 32)
    bmax = np.max(np.abs(xb), axis=-1)
    with np.errstate(divide="ignore"):
        e = np.where(bmax > 0, np.floor(np.log2(np.where(bmax > 0, bmax, 1.0))) - 2, 0)
    e = np.clip(e, -127, 127)
    scales = np.where(bmax > 0, 2.0**e, 0.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        scaled = np.where(scales[..., None] > 0, xb / scales[..., None], 0.0)
    return Quantised(e2m1_encode(scaled, rng), scales, 1.0, shape, axis, "mxfp4")


def quantise_with_scale(x: np.ndarray, scale: float, axis: int = -1, block: int = 16) -> Quantised:
    """Block-scaled FP4 with one caller-chosen decode scale for every block.

    The formats let the caller supply the scales. The amax / 6 recipe of `quantise_nvfp4` is
    right for real-valued tensors but not for integer ones (a block {1, 2, 3, 4} gets the scale
    2/3 and 3 becomes 4.5, which E2M1 lacks). With scale 1 that block is exact. `scale` must be
    representable in the block-scale format (E4M3 for 16-element blocks, a power of two for 32).
    """
    if block == 16:
        assert float(e4m3_round(np.array(scale))) == scale, "scale is not an E4M3 number"
    else:
        assert np.log2(scale) == np.round(np.log2(scale)), "scale is not a power of two"
    xb, shape = _blocks(x, axis, block)
    codes = e2m1_encode(xb / scale)
    fmt = "nvfp4" if block == 16 else "mxfp4"
    return Quantised(codes, np.full(xb.shape[:-1], float(scale)), 1.0, shape, axis, fmt)


QUANTISERS = {"nvfp4": quantise_nvfp4, "mxfp4": quantise_mxfp4}


def roundtrip(x: np.ndarray, fmt: str = "nvfp4", axis: int = -1, rng=None) -> np.ndarray:
    """x quantised to the format and decoded again (float32)."""
    return QUANTISERS[fmt](x, axis, rng).dequantise()


def split(x: np.ndarray, planes: int, fmt: str = "nvfp4", axis: int = -1, rng=None) -> list:
    """Residual split x ~ sum of `planes` FP4 tensors, each quantising what the previous ones
    left over. Every plane has its own block scales, so each one adds about 2.5 bits of
    accuracy; the GEMM cost is `planes` FP4 GEMMs (the split-representation idea of the Ozaki
    scheme, without its error-free guarantee)."""
    out = []
    rest = np.asarray(x, dtype=np.float64)
    for _ in range(planes):
        q = roundtrip(rest, fmt, axis, rng)
        out.append(q)
        rest = rest - q
    return out


def gemm(
    a: np.ndarray,
    b: np.ndarray,
    fmt: str = "nvfp4",
    planes_a: int = 1,
    planes_b: int = 1,
    rng: np.random.Generator | None = None,
) -> np.ndarray:
    """Emulated FP4 GEMM a @ b with FP32 accumulation.

    Both operands are quantised with blocks along the contraction dimension (the last axis of
    a, the first of b). planes > 1 uses a residual split and planes_a * planes_b FP4 GEMMs.
    fmt="fp32" and fmt="fp64" are the unquantised references.
    """
    if fmt == "fp64":
        return np.asarray(a, np.float64) @ np.asarray(b, np.float64)
    if fmt == "fp32":
        return (np.asarray(a, np.float32) @ np.asarray(b, np.float32)).astype(np.float64)
    pa = split(a, planes_a, fmt, -1, rng)
    pb = split(b, planes_b, fmt, -2, rng)
    out = np.zeros((*np.shape(a)[:-1], np.shape(b)[-1]), dtype=np.float32)
    for qa in pa:
        for qb in pb:
            out += qa @ qb
    return out.astype(np.float64)


def is_exact(x: np.ndarray, fmt: str = "nvfp4", axis: int = -1) -> bool:
    """True if every element of x survives the round trip unchanged."""
    x = np.asarray(x, dtype=np.float64)
    return bool(np.array_equal(roundtrip(x, fmt, axis).astype(np.float64), x))


def exact_bound(max_a: float, max_b: float, unit: float = 1.0) -> int:
    """Largest contraction length for which a GEMM of operands that are multiples of `unit`
    (products multiples of unit^2) is exact in FP32 for any summation order: every partial sum
    stays an integer multiple of unit^2 below 2^24 * unit^2."""
    return int((2**24) * unit * unit // (max_a * max_b))
