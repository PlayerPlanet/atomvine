"""Fast sampling: the compiled (inverse) Rosenblatt plans and the table h-inverse."""

import numpy as np
import pytest
from scipy import stats

import atomvine as av
from atomvine._vinecop import _Sampler


def t_copula_data(n, d, rho, nu, seed):
    """Student-t copula with exchangeable correlation: tail dependence in every pair."""
    rng = np.random.default_rng(seed)
    R = np.full((d, d), rho) + (1 - rho) * np.eye(d)
    z = rng.standard_normal((n, d)) @ np.linalg.cholesky(R).T
    w = np.sqrt(nu / rng.chisquare(nu, size=(n, 1)))
    return stats.t.cdf(z * w, nu)


@pytest.fixture(scope="module", params=[(2, None), (4, None), (6, None), (6, 2)], ids=str)
def vine(request):
    d, trunc = request.param
    u = av.to_pseudo_obs(t_copula_data(3000, d, 0.6, 4, seed=d))
    ctl = av.FitControlsVinecop(num_threads=2, trunc_lvl=trunc)
    return av.Vinecop.from_data(u, controls=ctl)


def test_plan_matches_reference(vine):
    """The compiled plans agree with the NumPy reference that composes Bicop calls."""
    w = np.random.default_rng(1).random((3000, vine.dim))
    ref = _Sampler(vine)
    x = vine.inverse_rosenblatt(w, num_threads=1)
    # Carried normal scores replace norm_quantile(norm_cdf(z)): rounding-level differences.
    np.testing.assert_allclose(x, ref.inverse(w), rtol=0, atol=1e-10)
    fwd = vine.rosenblatt(x, num_threads=1)
    np.testing.assert_allclose(fwd, ref.forward(x), rtol=0, atol=1e-11)


def test_roundtrip(vine):
    w = np.random.default_rng(2).random((5000, vine.dim))
    np.testing.assert_allclose(vine.rosenblatt(vine.inverse_rosenblatt(w)), w, rtol=0, atol=1e-8)


def test_threads_do_not_change_results(vine):
    w = np.random.default_rng(3).random((40_000, vine.dim))
    a = vine.inverse_rosenblatt(w, num_threads=1)
    b = vine.inverse_rosenblatt(w, num_threads=4)
    np.testing.assert_array_equal(a, b)
    r1, r3 = vine.rosenblatt(a, num_threads=1), vine.rosenblatt(a, num_threads=3)
    np.testing.assert_array_equal(r1, r3)
    np.testing.assert_array_equal(
        vine.simulate(5000, seeds=[7], num_threads=1), vine.simulate(5000, seeds=[7], num_threads=2)
    )
    # Many more blocks than active workers: block boundaries and reuse of the call-local scratch
    # pool must not change any row, and a repeated call must agree with the first one.
    np.testing.assert_array_equal(a, vine.inverse_rosenblatt(w, num_threads=64))
    np.testing.assert_array_equal(r1, vine.rosenblatt(a, num_threads=64))
    np.testing.assert_array_equal(a, vine.inverse_rosenblatt(w, num_threads=64))


def test_plan_reuses_slots(vine):
    ops, nslots, in_z, out_slots = vine._plans["inverse"]
    d = vine.dim
    assert ops.shape[1] == 7
    assert nslots <= d + max(1, ops.shape[0])
    assert sorted(out_slots) == sorted(set(out_slots))  # outputs never share a slot
    assert len(in_z) == d


def test_independence_vine_is_identity():
    rng = np.random.default_rng(4)
    u = av.to_pseudo_obs(rng.random((500, 4)))
    v = av.Vinecop.from_data(u)
    assert all(e.is_independence for tree in v.pair_copulas for e in tree)
    w = rng.random((100, 4))
    np.testing.assert_array_equal(v.inverse_rosenblatt(w), w)
    np.testing.assert_array_equal(v.rosenblatt(w), w)
    assert v._plans["inverse"][0].shape[0] == 0


@pytest.fixture(scope="module")
def bicop():
    return av.Bicop.from_data(av.to_pseudo_obs(t_copula_data(4000, 2, 0.8, 3, seed=5)))


def _test_points(n, seed):
    rng = np.random.default_rng(seed)
    c, p = rng.random(n), rng.random(n)
    k = n // 8
    c[:k] = 10.0 ** -rng.uniform(0, 12, k)  # conditioning value near 0
    c[k : 2 * k] = 1 - 10.0 ** -rng.uniform(0, 12, k)
    p[2 * k : 3 * k] = 10.0 ** -rng.uniform(0, 12, k)  # deep in the tails
    p[3 * k : 4 * k] = 1 - 10.0 ** -rng.uniform(0, 12, k)
    return c, p


def test_hinv_inverts_table_hfunc(bicop):
    c, p = _test_points(20_000, 6)
    v = bicop.hinv1(np.column_stack([c, p]))
    h = bicop.hfunc1(np.column_stack([c, v]))
    inside = (p > 1e-9) & (p < 1 - 1e-9)  # the table h-function is clamped to [1e-10, 1 - 1e-10]
    np.testing.assert_allclose(h[inside], p[inside], rtol=0, atol=1e-12)
    u = bicop.hinv2(np.column_stack([p, c]))
    h = bicop.hfunc2(np.column_stack([u, c]))
    np.testing.assert_allclose(h[inside], p[inside], rtol=0, atol=1e-12)


def test_hinv_against_exact_hfunc(bicop):
    """The table inverse is the inverse of the exact h-function to table accuracy."""
    c, p = _test_points(2000, 7)
    v = bicop.hinv1(np.column_stack([c, p]))
    h = bicop.hfunc1(np.column_stack([c, v]), method="exact")
    np.testing.assert_allclose(h, p, rtol=0, atol=2e-6)


def test_bicop_threads(bicop):
    w = np.random.default_rng(8).random((50_003, 2))  # odd n: a scalar tail row
    for f in (bicop.hfunc1, bicop.hfunc2, bicop.hinv1, bicop.hinv2):
        np.testing.assert_array_equal(f(w, num_threads=1), f(w, num_threads=4))
    s1 = bicop.simulate(10_000, seeds=[1], num_threads=1)
    np.testing.assert_array_equal(s1, bicop.simulate(10_000, seeds=[1], num_threads=3))
    np.testing.assert_array_equal(s1, bicop.sample(10_000, seeds=[1], num_threads=3))
    tau = stats.kendalltau(s1[:, 0], s1[:, 1])[0]
    assert tau > 0.45  # t(3) copula with rho = 0.8: tau = 2 asin(0.8) / pi = 0.59


def test_swapped_bicop_threads_and_sample(bicop):
    from atomvine._vinecop import _Swapped

    swapped = _Swapped(bicop)
    u = np.random.default_rng(10).random((500, 2))
    rev = u[:, ::-1].copy()
    np.testing.assert_array_equal(
        swapped.hfunc1(u, num_threads=2), bicop.hfunc2(rev, num_threads=2)
    )
    np.testing.assert_array_equal(
        swapped.hfunc2(u, num_threads=2), bicop.hfunc1(rev, num_threads=2)
    )
    np.testing.assert_array_equal(swapped.hinv1(u, num_threads=2), bicop.hinv2(rev, num_threads=2))
    np.testing.assert_array_equal(swapped.hinv2(u, num_threads=2), bicop.hinv1(rev, num_threads=2))
    np.testing.assert_array_equal(
        swapped.simulate(200, seeds=[11], num_threads=2),
        bicop.simulate(200, seeds=[11], num_threads=2)[:, ::-1],
    )
    np.testing.assert_array_equal(
        swapped.sample(200, seeds=[11], num_threads=2),
        bicop.sample(200, seeds=[11], num_threads=2)[:, ::-1],
    )


@pytest.fixture
def generic_and_avx2():
    """Yields a function running f under both kernel sets; restores the default afterwards."""
    from atomvine import _core

    default = _core.kernel_name()
    if not _core.set_kernels("avx2"):
        pytest.skip("AVX2/FMA kernels not available on this CPU")

    def both(f):
        _core.set_kernels("generic")
        a = f()
        _core.set_kernels("avx2")
        return a, f()

    yield both
    _core.set_kernels(default)


def test_avx2_kernels_match_scalar(vine, generic_and_avx2):
    w = np.random.default_rng(9).random((20_003, vine.dim))  # odd n: scalar tail rows too
    a, b = generic_and_avx2(lambda: vine.inverse_rosenblatt(w, num_threads=2))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
    a, b = generic_and_avx2(lambda: vine.rosenblatt(w, num_threads=2))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)


def test_bicop_avx2_kernels_match_scalar(bicop, generic_and_avx2):
    w = np.random.default_rng(13).random((20_003, 2))  # odd n: scalar tail row too
    for f in (bicop.hfunc1, bicop.hfunc2, bicop.hinv1, bicop.hinv2):
        a, b = generic_and_avx2(lambda f=f: f(w, num_threads=2))
        np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
    a, b = generic_and_avx2(lambda: bicop.simulate(5001, seeds=[5], num_threads=2))
    np.testing.assert_allclose(a, b, rtol=0, atol=1e-11)
