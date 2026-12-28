"""Non-finite input handling for grid binning and the grid copula."""

import numpy as np
import pytest

from research.sink4.variants.nonfinite.dsflash.grid import Grid, GridCopula


@pytest.fixture(scope="module")
def copula():
    g = Grid()
    return GridCopula(g, np.ones((g.M, g.M)))


@pytest.mark.parametrize("bad, kind", [(np.nan, "NaN"), (np.inf, "inf"), (-np.inf, "inf")])
def test_binning_rejects_non_finite(bad, kind):
    g = Grid()
    with pytest.raises(ValueError, match=kind):
        g.bin_quarters(np.array([0.25, bad]))
    with pytest.raises(ValueError, match=kind):
        g.soft_onehot(np.array([0.25, bad]))
    for col in range(2):
        uv = np.array([[0.25, 0.5], [0.75, 0.125]])
        uv[1, col] = bad
        with pytest.raises(ValueError, match=kind):
            g.counts(uv)


def test_hinverses_return_nan_for_nan_rows(copula):
    c = copula
    uq = np.array([[0.2, 0.3], [np.nan, 0.4], [0.5, np.nan], [0.6, 0.7], [np.nan, np.nan]])
    bad = [1, 2, 4]
    good = [0, 3]

    got1 = c.hinv1(uq)
    assert np.isnan(got1[bad]).all()
    assert np.array_equal(got1[good], c.hinv1(uq[good]))

    qv = uq[:, ::-1]  # hinv2 takes (q, v)
    got2 = c.hinv2(qv)
    assert np.isnan(got2[bad]).all()
    assert np.array_equal(got2[good], c.hinv2(qv[good]))


def test_density_and_hfunctions_return_nan_for_nan_rows(copula):
    c = copula
    uv = np.array([[0.2, 0.3], [np.nan, 0.4], [0.5, np.nan], [0.6, 0.7], [np.nan, np.nan]])
    bad = [1, 2, 4]
    good = [0, 3]

    for fn in (c.pdf, c.logpdf, c.hfunc1, c.hfunc2):
        got = fn(uv)
        assert np.isnan(got[bad]).all()
        assert np.array_equal(got[good], fn(uv[good]))
