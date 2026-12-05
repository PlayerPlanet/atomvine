import numpy as np
import pytest
from scipy import stats

import atomvine as av


def ar1(n, d, rho, seed):
    rng = np.random.default_rng(seed)
    z = np.empty((n, d))
    z[:, 0] = rng.standard_normal(n)
    for j in range(1, d):
        z[:, j] = rho * z[:, j - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(n)
    return stats.norm.cdf(z)


D, RHO = 5, 0.6
TRUE_LL = (D - 1) * -0.5 * np.log(1 - RHO**2)  # mean log copula density of Gaussian AR(1)


@pytest.fixture(scope="module")
def vine():
    u = ar1(20_000, D, RHO, seed=0)
    return av.Vinecop.from_data(av.to_pseudo_obs(u), controls=av.FitControlsVinecop(num_threads=2))


@pytest.fixture(scope="module")
def test_data():
    return ar1(20_000, D, RHO, seed=1)


def test_fit_quality(vine, test_data):
    gap = TRUE_LL - np.mean(vine.logpdf(test_data))
    assert -0.02 < gap < 0.05


def test_dimensions(vine):
    assert vine.dim == D
    assert vine.trunc_lvl == D - 1
    edges = [e for tree in vine.pair_copulas for e in tree]
    assert vine.npars == 52 * sum(not e.is_independence for e in edges)
    assert len(vine.pair_copulas) == D - 1


def test_matrix_is_valid(vine):
    M = vine.matrix
    d = vine.dim
    diag = [M[d - 1 - e, e] for e in range(d)]
    assert sorted(diag) == list(range(1, d + 1))
    for e in range(d):
        col = M[: d - e, e]
        assert len(set(col.tolist())) == len(col)  # no repeats within a column
        assert np.all(M[d - e :, e] == 0)


def test_rosenblatt_roundtrip(vine):
    w = np.random.default_rng(2).random((1000, D))
    np.testing.assert_allclose(vine.rosenblatt(vine.inverse_rosenblatt(w)), w, atol=1e-8)


def test_simulation_recovers_dependence(vine):
    s = vine.simulate(20_000, seeds=[3])
    z = stats.norm.ppf(np.clip(s, 1e-12, 1 - 1e-12))
    for j in range(D - 1):
        assert abs(np.corrcoef(z[:, j], z[:, j + 1])[0, 1] - RHO) < 0.03


def test_simulation_has_uniform_margins(vine):
    s = vine.simulate(20_000, seeds=[4])
    for j in range(D):
        assert stats.kstest(s[:, j], "uniform").pvalue > 1e-3


def test_truncation():
    u = av.to_pseudo_obs(ar1(5000, D, RHO, seed=5))
    v = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(trunc_lvl=1))
    assert v.trunc_lvl == 1
    assert v.npars == 52 * (D - 1)
    # A Markov chain is captured by the first tree alone.
    ut = ar1(20_000, D, RHO, seed=6)
    assert TRUE_LL - np.mean(v.logpdf(ut)) < 0.05
    w = np.random.default_rng(7).random((200, D))
    np.testing.assert_allclose(v.rosenblatt(v.inverse_rosenblatt(w)), w, atol=1e-8)


def test_serialisation_roundtrip(vine, test_data):
    v2 = av.Vinecop.from_dict(vine.to_dict())
    np.testing.assert_allclose(v2.logpdf(test_data[:100]), vine.logpdf(test_data[:100]))
    np.testing.assert_array_equal(v2.matrix, vine.matrix)


def test_threads_do_not_change_result():
    u = av.to_pseudo_obs(ar1(3000, 4, RHO, seed=8))
    a = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=1))
    b = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=4))
    x = u[:200]
    np.testing.assert_allclose(a.logpdf(x), b.logpdf(x))


def test_generic_kernels_match_avx2():
    if not av._core.set_kernels("avx2"):
        pytest.skip("AVX2 not available")
    u = av.to_pseudo_obs(ar1(3000, 3, RHO, seed=9))
    x = u[:200]
    fast = av.Vinecop.from_data(u).logpdf(x)
    assert av._core.set_kernels("generic")
    slow = av.Vinecop.from_data(u).logpdf(x)
    av._core.set_kernels("avx2")
    # float32 Hessian and polynomial exp/log differ slightly from libm; fits agree closely.
    np.testing.assert_allclose(fast, slow, atol=5e-3)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        av.Vinecop.from_data(np.random.default_rng(0).random((5, 3)))
    with pytest.raises(ValueError):
        av.Vinecop.from_data(np.random.default_rng(0).random((100, 1)))
    with pytest.raises(ValueError):
        av.FitControlsVinecop(trunc_lvl=-2)._to_core_vine()


def test_independence_selection():
    """Pairs that are truly independent become independence copulas; 'loglik' keeps every fit."""
    rng = np.random.default_rng(7)
    n, d = 3000, 6
    z = rng.standard_normal((n, d))
    z[:, 1] = 0.7 * z[:, 0] + np.sqrt(1 - 0.49) * z[:, 1]  # one dependent pair, rest independent
    u = (z.argsort(0).argsort(0) + 1) / (n + 1)
    v = av.Vinecop.from_data(u, controls=av.FitControlsVinecop(num_threads=2))
    edges = [e for tree in v.pair_copulas for e in tree]
    n_indep = sum(e.is_independence for e in edges)
    assert any(not e.is_independence for e in v.pair_copulas[0])
    assert n_indep >= len(edges) - 3
    full = av.Vinecop.from_data(
        u, controls=av.FitControlsVinecop(num_threads=2, selection_criterion="loglik")
    )
    assert all(not e.is_independence for tree in full.pair_copulas for e in tree)
    with pytest.raises(ValueError):
        av.FitControlsVinecop(selection_criterion="mbic")._to_core_vine()
