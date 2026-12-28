"""FP4 emulation: E2M1 codec, NVFP4 and MXFP4 block scaling, emulated GEMM."""

import numpy as np
import pytest

from research.sink4.fp4 import fp4


def test_e2m1_value_set_and_codes():
    codes = np.arange(16, dtype=np.uint8)
    vals = fp4.e2m1_decode(codes)
    assert sorted(set(np.abs(vals))) == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    assert np.array_equal(vals[8:], -vals[:8])
    # every representable value round-trips to its own code (the two zeros keep their sign)
    assert np.array_equal(fp4.e2m1_encode(vals), codes)


def test_e2m1_round_to_nearest_even_and_saturation():
    x = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 0.24, 0.26, 5.01, 6.5, 100.0, -5.0])
    want = np.array([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 0.0, 0.5, 6.0, 6.0, 6.0, -4.0])
    assert np.array_equal(fp4.e2m1_decode(fp4.e2m1_encode(x)), want)


def test_e2m1_stochastic_rounding_is_unbiased():
    rng = np.random.default_rng(0)
    x = np.full(200_000, 2.3)
    got = fp4.e2m1_decode(fp4.e2m1_encode(x, rng))
    assert set(np.unique(got)) == {2.0, 3.0}
    assert abs(got.mean() - 2.3) < 5e-3


def test_e4m3_round():
    assert float(fp4.e4m3_round(np.array(448.0))) == 448.0
    assert float(fp4.e4m3_round(np.array(1e6))) == 448.0
    assert float(fp4.e4m3_round(np.array(1.0625))) == 1.0  # tie to even mantissa
    assert float(fp4.e4m3_round(np.array(1.1875))) == 1.25
    assert float(fp4.e4m3_round(np.array(2.0**-9))) == 2.0**-9
    assert float(fp4.e4m3_round(np.array(2.0**-11))) == 0.0


@pytest.mark.parametrize("fmt,block", [("nvfp4", 16), ("mxfp4", 32)])
def test_block_roundtrip_error_bound(fmt, block):
    rng = np.random.default_rng(1)
    x = rng.standard_normal((7, 3 * block + 5)) * np.exp(rng.standard_normal((7, 1)) * 3)
    q = fp4.QUANTISERS[fmt](x, axis=-1)
    assert q.codes.shape == (7, 4, block)  # padded to whole blocks
    y = q.dequantise().astype(np.float64)
    assert y.shape == x.shape
    xb, _ = fp4._blocks(x, -1, block)
    bmax = np.repeat(np.abs(xb).max(-1), block, axis=-1)[:, : x.shape[1]]
    # E2M1 spacing is at most 2 on a 0..6 scale, so the error is at most 1/6 of the block
    # maximum for NVFP4; MXFP4's power-of-two scale can also clip the top of (6, 8) to 6.
    bound = (1 / 6 + 0.04) if fmt == "nvfp4" else 0.26
    assert np.all(np.abs(y - x) <= bound * bmax + 1e-12)
    # quantising twice changes nothing (codes and scales are a fixed point)
    assert np.array_equal(fp4.roundtrip(y, fmt), y.astype(np.float32))


def test_blocks_follow_the_requested_axis():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((40, 5))
    y0 = fp4.roundtrip(x, "nvfp4", axis=0)
    y1 = fp4.roundtrip(x.T, "nvfp4", axis=-1).T
    assert np.array_equal(y0, y1)


def test_nvfp4_block_scales_are_e4m3_and_local():
    x = np.concatenate([np.full(16, 0.05), np.full(16, 50.0)])[None, :]
    q = fp4.quantise_nvfp4(x)
    assert np.array_equal(fp4.e4m3_round(q.scales), q.scales)
    y = q.dequantise().astype(np.float64)
    # each block keeps its own scale: the small block is not flushed to zero by the large one
    assert np.allclose(y, x, rtol=0.07)
    # but E4M3 scales span only 2^-9 .. 448 below the tensor maximum: a block 1e7 times
    # smaller than the largest element is lost
    x[0, :16] = 5e-6
    assert np.all(fp4.roundtrip(x, "nvfp4")[0, :16] == 0.0)


def test_integers_are_exact_with_a_chosen_scale_but_not_with_amax_scaling():
    x = np.tile(np.array([0.0, 1, 2, 3, 4, 0, 0, 0]), 4)[None, :]
    assert not fp4.is_exact(x, "nvfp4")  # amax / 6 = 2/3 has no exact 3
    q = fp4.quantise_with_scale(x, 1.0)
    assert np.array_equal(q.dequantise(), x.astype(np.float32))
    assert fp4.is_exact(x, "mxfp4")  # power-of-two scales keep small integers


def test_gemm_of_exact_operands_is_exact():
    """Soft one-hot (linear binning in quarters) Gram matrix: integer operands, exact FP32 sums."""
    rng = np.random.default_rng(3)
    n, m = 4096, 24
    w = np.zeros((2, n, m))
    for c in range(2):
        j = rng.integers(0, m - 1, n)
        t = rng.integers(0, 5, n)
        w[c, np.arange(n), j] = 4 - t
        w[c, np.arange(n), j + 1] += t
    ref = w[0].T @ w[1]
    assert n <= fp4.exact_bound(4, 4)
    for fmt in ("mxfp4",):
        got = fp4.gemm(w[0].T, w[1], fmt)
        assert np.array_equal(got, ref)
    qa = fp4.quantise_with_scale(w[0].T, 1.0, axis=-1).dequantise()
    qb = fp4.quantise_with_scale(w[1], 1.0, axis=-2).dequantise()
    assert np.array_equal((qa @ qb).astype(np.float64), ref)


def test_gemm_error_shrinks_with_split_planes():
    rng = np.random.default_rng(4)
    a = rng.standard_normal((32, 64))
    b = rng.standard_normal((64, 48))
    ref = a @ b
    errs = [
        np.linalg.norm(fp4.gemm(a, b, "nvfp4", p, p) - ref) / np.linalg.norm(ref)
        for p in (1, 2, 3)
    ]
    assert errs[0] < 0.25
    assert errs[1] < errs[0] / 4 and errs[2] < errs[1] / 4
    assert np.allclose(fp4.gemm(a, b, "fp32"), ref, rtol=1e-4, atol=1e-4)
