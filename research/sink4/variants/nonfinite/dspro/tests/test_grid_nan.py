"""Non-finite handling for the grid copula: reject in binning, propagate NaN in h-functions."""

import numpy as np
import pytest

from research.sink4.variants.nonfinite.dspro.grid import Grid, GridCopula


@pytest.fixture(scope="module")
def copula():
    g = Grid()
    return GridCopula(g, np.ones((g.M, g.M)))


def test_counts_rejects_nonfinite():
    g = Grid()
    for bad in (np.nan, np.inf, -np.inf):
        uv = np.array([[0.5, 0.5], [bad, 0.3], [0.7, bad]])
        with pytest.raises(ValueError, match="finite|NaN|inf"):
            g.counts(uv)


def test_bin_quarters_rejects_nonfinite():
    g = Grid()
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite|NaN|inf"):
            g.bin_quarters(np.array([0.5, bad, 0.2]))


def test_soft_onehot_rejects_nonfinite():
    g = Grid()
    for bad in (np.nan, np.inf, -np.inf):
        with pytest.raises(ValueError, match="finite|NaN|inf"):
            g.soft_onehot(np.array([0.5, bad]))


def test_hinv_returns_nan_for_nan_rows(copula):
    c = copula
    uq = np.array([[0.5, 0.5], [np.nan, 0.5], [0.5, np.nan], [0.25, 0.75]])
    out1 = c.hinv1(uq)
    assert np.isnan(out1[[1, 2]]).all()
    assert np.isfinite(out1[[0, 3]]).all()
    # valid rows are unaffected by the NaN rows next to them
    assert np.allclose(out1[[0, 3]], c.hinv1(uq[[0, 3]]))

    qv = np.array([[0.5, 0.5], [np.nan, 0.5], [0.5, np.nan], [0.25, 0.75]])
    out2 = c.hinv2(qv)
    assert np.isnan(out2[[1, 2]]).all()
    assert np.isfinite(out2[[0, 3]]).all()
    assert np.allclose(out2[[0, 3]], c.hinv2(qv[[0, 3]]))


def test_pdf_and_hfunc_return_nan_for_nan_rows(copula):
    c = copula
    uv = np.array([[0.5, 0.5], [np.nan, 0.5], [0.5, np.nan], [0.25, 0.75]])
    for fn in (c.pdf, c.hfunc1, c.hfunc2):
        out = fn(uv)
        assert np.isnan(out[[1, 2]]).all()
        assert np.isfinite(out[[0, 3]]).all()
        assert np.allclose(out[[0, 3]], fn(uv[[0, 3]]))
