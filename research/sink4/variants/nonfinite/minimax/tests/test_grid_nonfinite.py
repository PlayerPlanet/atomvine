"""Non-finite input: binning refuses NaN/inf, and the copula maps NaN rows to NaN."""

import warnings

import numpy as np
import pytest

from research.sink4.variants.nonfinite.minimax.grid import Grid, GridCopula

BAD = [np.nan, np.inf, -np.inf]


@pytest.fixture(scope="module")
def grid():
    return Grid()


@pytest.fixture(scope="module")
def copula(grid):
    # 1 + rho z_a z_b / zmax^2 has exactly uniform margins (the grid is symmetric, so z is
    # centred against the masses) and stays positive for rho < 1
    zz = np.outer(grid.z, grid.z) / grid.zmax**2
    return GridCopula(grid, 1.0 + 0.5 * zz)


def test_fixture_is_a_dependent_copula(copula):
    assert copula.margin_error() < 1e-13
    assert np.all(copula.D > 0)
    assert np.abs(copula.D - 1).max() > 0.1


def _bin(grid, what, x):
    if what == "counts":
        return grid.counts(x)
    if what == "soft_onehot":
        return grid.soft_onehot(x)
    return grid.bin_quarters(x)


@pytest.mark.parametrize("what", ["counts", "bin_quarters", "soft_onehot"])
@pytest.mark.parametrize("bad", BAD)
@pytest.mark.parametrize("col", [0, 1])
def test_binning_rejects_non_finite_input(grid, what, bad, col):
    x = np.full((4, 2), 0.5)
    x[2, col] = bad
    if what != "counts":
        x = x[:, col]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the check comes first: no cast warning on the way out
        with pytest.raises(ValueError) as err:
            _bin(grid, what, x)
    msg = str(err.value)
    assert what in msg  # names the entry point ...
    assert "not finite" in msg and ("NaN" if np.isnan(bad) else "inf") in msg  # ... and the problem
    assert "index 2" in msg


@pytest.mark.parametrize("what", ["counts", "bin_quarters", "soft_onehot"])
def test_binning_still_accepts_finite_input(grid, what):
    rng = np.random.default_rng(0)
    x = rng.random((200, 2))
    n = len(x)
    if what == "counts":
        assert grid.counts(x).sum() == 16 * n
    elif what == "soft_onehot":
        assert np.array_equal(grid.soft_onehot(x[:, 0]).sum(axis=1), np.full(n, 4.0))
    else:
        _, wt = grid.bin_quarters(x[:, 0])
        assert np.array_equal(wt.sum(axis=1), np.full(n, 4))
        assert wt.min() >= 0 and wt.max() <= 4


@pytest.mark.parametrize("name", ["hinv1", "hinv2"])
def test_hinv_gives_nan_for_nan_rows(copula, name):
    fn = getattr(copula, name)
    rng = np.random.default_rng(1)
    x = rng.random((50, 2))
    ref = fn(x)
    assert np.isfinite(ref).all()
    for col in (0, 1):  # hinv1 takes (u, q), hinv2 takes (q, v): one column is each of the two
        y = x.copy()
        y[[3, 11, 49], col] = np.nan
        y[25] = np.nan  # both arguments
        bad = np.isnan(y).any(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = fn(y)
        assert np.isnan(got[bad]).all()
        # the surviving rows are the untouched arithmetic of the clean call, bit for bit
        assert np.array_equal(got[~bad], ref[~bad])
    assert np.isnan(fn(np.full((3, 2), np.nan))).all()


@pytest.mark.parametrize("name", ["pdf", "logpdf", "hfunc1", "hfunc2"])
def test_density_and_h_functions_give_nan_for_nan_rows(copula, name):
    fn = getattr(copula, name)
    rng = np.random.default_rng(2)
    uv = rng.random((50, 2))
    ref = fn(uv)
    assert np.isfinite(ref).all()
    for col in (0, 1):
        y = uv.copy()
        y[[1, 7, 30], col] = np.nan
        y[20] = np.nan
        bad = np.isnan(y).any(axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            got = fn(y)
        assert np.isnan(got[bad]).all()
        assert np.array_equal(got[~bad], ref[~bad])


def test_hinv_roundtrip_still_holds_with_nan_rows_in_the_batch(copula):
    rng = np.random.default_rng(3)
    uv = rng.random((200, 2))
    uv[0] = np.nan
    uv[1, 1] = np.nan
    h1 = copula.hfunc1(uv)
    back = copula.hinv1(np.column_stack([uv[:, 0], h1]))
    keep = np.isfinite(uv).all(axis=1)
    assert np.isnan(back[~keep]).all()
    assert np.abs(back[keep] - uv[keep, 1]).max() < 1e-9
